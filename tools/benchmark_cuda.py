#!/usr/bin/env python3
"""Reproducible, isolated CUDA training benchmark for Windows and Linux/Colab.

Builds the selected Rust profile in a temporary working directory, copies the
five required corpora, optionally runs --cuda-self-test, then trains a fresh
temporary checkpoint for 1..50 optimizer steps. It never touches the user's
existing checkpoint or corpus files.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


CORPORA = (
    "rus_corpus.txt",
    "rust_corpus.txt",
    "agent_corpus.txt",
    "math_corpus.txt",
    "eng_corpus.txt",
)


def run_checked(command: list[str], cwd: Path, env: dict[str, str], log: Path | None = None) -> None:
    print("+", subprocess.list2cmdline(command) if os.name == "nt" else " ".join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    else:
        with log.open("w", encoding="utf-8", errors="replace") as stream:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding="utf-8", errors="replace")[-12000:])
            raise subprocess.CalledProcessError(result.returncode, command)


def read_process_rss_mb(pid: int) -> float | None:
    if os.name == "nt":
        command = [
            "powershell", "-NoProfile", "-Command",
            f"$p=Get-Process -Id {pid} -ErrorAction SilentlyContinue; if ($p) {{ [Console]::Write($p.WorkingSet64) }}",
        ]
        try:
            raw = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
            return int(raw) / (1024 * 1024) if raw else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    status = Path(f"/proc/{pid}/status")
    try:
        for line in status.read_text(encoding="ascii").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def read_gpu_sample() -> dict[str, Any] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        line = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).splitlines()[0]
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            return None
        return {
            "gpu_name": parts[0],
            "gpu_util_percent": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "vram_total_mb": float(parts[3]),
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None

def read_host_memory_total_mb() -> float | None:
    if os.name == "nt":
        command = [
            "powershell", "-NoProfile", "-Command",
            "[Console]::Write((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory)",
        ]
        try:
            raw = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
            return int(raw) / (1024 * 1024) if raw else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        return None


def parse_training_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    step_re = re.compile(
        r"step\s+(\d+)/(\d+)\s+\(global\s+(\d+)\)\s+loss\s+([0-9.eE+-]+)"
        r".*?([0-9]+(?:\.[0-9]+)?)\s+с/шаг\s+([0-9]+(?:\.[0-9]+)?)\s+токенов/с"
    )
    steps = []
    for match in step_re.finditer(text):
        steps.append({
            "local_step": int(match.group(1)),
            "global_step": int(match.group(3)),
            "loss": float(match.group(4)),
            "seconds_per_step": float(match.group(5)),
            "tokens_per_second": float(match.group(6)),
        })
    gpu_io = re.findall(
        r"GPU_IO: H2D ([0-9.]+) MiB \| D2H ([0-9.]+) MiB \| stream_sync (\d+)",
        text,
    )
    return {
        "steps_logged": len(steps),
        "steps": steps,
        "mean_tokens_per_second": statistics.mean(s["tokens_per_second"] for s in steps) if steps else None,
        "median_tokens_per_second": statistics.median(s["tokens_per_second"] for s in steps) if steps else None,
        "last_loss": steps[-1]["loss"] if steps else None,
        "last_gpu_io": {
            "h2d_mib": float(gpu_io[-1][0]),
            "d2h_mib": float(gpu_io[-1][1]),
            "stream_syncs": int(gpu_io[-1][2]),
        } if gpu_io else None,
        "cpu_fallback_log_lines": [line for line in text.splitlines() if "linear_CPU_fallbacks" in line],
        "domain_sampling_log_lines": [line for line in text.splitlines() if "DOMAIN_WINDOWS" in line],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--profile", choices=("pocket", "full50", "full100"), default="full100")
    parser.add_argument("--steps", type=int, default=30, help="optimizer steps to execute (1..50)")
    parser.add_argument("--skip-cuda-self-test", action="store_true",
                        help="diagnostic-only; bypasses the self-test gate and marks the report unverified")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    if not 1 <= args.steps <= 50:
        parser.error("--steps must be between 1 and 50")
    required = [root / name for name in ("gpt_v3_cuda.rs", "cuda_kernels.cu", *CORPORA)]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        print("Missing required files:\n" + "\n".join(missing), file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "profile": args.profile,
        "steps_requested": args.steps,
        "self_test": "skipped" if args.skip_cuda_self_test else "not_run",
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "host_ram_total_mb": read_host_memory_total_mb(),
        },
        "measurements": {},
        "limitations": [
            "A real NVIDIA GPU is required; compilation alone is not a GPU benchmark.",
            "Peak RAM/VRAM are sampled at one-second intervals and may miss shorter spikes.",
            "No checkpoint from the source directory is copied or overwritten.",
        ],
    }

    work_context = tempfile.TemporaryDirectory(prefix="vertyshka-cuda-benchmark-")
    work = Path(work_context.name)
    try:
        for name in ("gpt_v3_cuda.rs", "cuda_kernels.cu", *CORPORA):
            shutil.copy2(root / name, work / name)
        for name in ("tokens_v6.txt", "vocab_v6.txt"):
            if (root / name).is_file():
                shutil.copy2(root / name, work / name)

        env = os.environ.copy()
        env["VERTYSHKA_REQUIRE_CUDA_KERNELS"] = "1"
        env["VERTYSHKA_DIAGNOSTICS_EVERY"] = "1"
        env["VERTYSHKA_CUDA_KERNELS"] = str(
            work / ("vert_cuda_kernels.dll" if os.name == "nt" else "libvert_cuda_kernels.so")
        )
        gpu_before = read_gpu_sample()
        result["hardware"]["gpu_before"] = gpu_before
        if gpu_before is None:
            raise RuntimeError("nvidia-smi could not query a GPU; refusing to label this a CUDA benchmark")

        binary = work / ("gpt_cuda_benchmark.exe" if os.name == "nt" else "gpt_cuda_benchmark")
        rust_args = ["rustc", "-O", "--edition", "2021", "--cfg", "cuda"]
        if args.profile in ("full50", "full100"):
            rust_args += ["--cfg", "full"]
        if args.profile == "full100":
            rust_args += ["--cfg", "model_100m"]
        rust_args += [str(work / "gpt_v3_cuda.rs"), "-o", str(binary)]
        run_checked(rust_args, work, env)

        kernel = Path(env["VERTYSHKA_CUDA_KERNELS"])
        if os.name == "nt":
            nvcc_args = [
                "nvcc", "-O3", "-std=c++14", "-arch=sm_75", "--shared", "-cudart", "static",
                "-Xcompiler", "/MD", str(work / "cuda_kernels.cu"), "-o", str(kernel),
            ]
        else:
            nvcc_args = [
                "nvcc", "-O3", "-std=c++14", "-arch=sm_75", "--shared", "-Xcompiler", "-fPIC",
                str(work / "cuda_kernels.cu"), "-o", str(kernel),
            ]
        run_checked(nvcc_args, work, env)

        if not (work / "tokens_v6.txt").is_file() or not (work / "vocab_v6.txt").is_file():
            run_checked([str(binary), "--build-tokenizer"], work, env)

        if not args.skip_cuda_self_test:
            test_log = output_dir / f"{args.profile}-cuda-self-test.log"
            try:
                run_checked([str(binary), "--cuda-self-test"], work, env, test_log)
                result["self_test"] = "passed"
            except subprocess.CalledProcessError:
                result["self_test"] = "failed"
                result["self_test_log"] = str(test_log)
                (output_dir / f"{args.profile}-benchmark.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"CUDA self-test failed; benchmark was not run. See {test_log}", file=sys.stderr)
                return 3
        else:
            result["self_test"] = "skipped_by_user"

        training_log = output_dir / f"{args.profile}-training.log"
        samples: list[dict[str, Any]] = []
        benchmark_started = time.monotonic()
        with training_log.open("w", encoding="utf-8") as training_stream:
            process = subprocess.Popen(
                [str(binary), "--train-to", str(args.steps)],
                cwd=work, env=env, stdout=training_stream,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                sample: dict[str, Any] = {
                    "elapsed_seconds": round(time.monotonic() - benchmark_started, 3)
                }
                rss = read_process_rss_mb(process.pid)
                if rss is not None:
                    sample["process_rss_mb"] = rss
                gpu = read_gpu_sample()
                if gpu is not None:
                    sample.update(gpu)
                samples.append(sample)
                time.sleep(1.0)
            return_code = process.wait()
        if return_code != 0:
            print(training_log.read_text(encoding="utf-8", errors="replace")[-12000:])
            result["training_exit_code"] = return_code
            result["training_log"] = str(training_log)
            (output_dir / f"{args.profile}-benchmark.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return return_code

        parsed = parse_training_log(training_log)
        vram = [s["vram_used_mb"] for s in samples if "vram_used_mb" in s]
        ram = [s["process_rss_mb"] for s in samples if "process_rss_mb" in s]
        util = [s["gpu_util_percent"] for s in samples if "gpu_util_percent" in s]
        result["measurements"] = {
            **parsed,
            "sample_count": len(samples),
            "peak_process_rss_mb_sampled": max(ram) if ram else None,
            "peak_vram_used_mb_sampled": max(vram) if vram else None,
            "mean_gpu_util_percent_sampled": statistics.mean(util) if util else None,
            "gpu_samples": samples,
        }
        result["training_exit_code"] = 0
        result["training_log"] = str(training_log)
        result["checkpoint_created_in_temp_dir"] = any(work.glob("brain_*.bin"))
        out_json = output_dir / f"{args.profile}-benchmark.json"
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "measurements"}, indent=2, ensure_ascii=False))
        print(json.dumps({k: v for k, v in result["measurements"].items() if k != "gpu_samples"}, indent=2, ensure_ascii=False))
        print(f"Full logs and report: {output_dir}")
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"BENCHMARK_FAILED: {exc}", file=sys.stderr)
        return 2
    finally:
        work_context.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
