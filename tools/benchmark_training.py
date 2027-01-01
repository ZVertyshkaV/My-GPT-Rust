#!/usr/bin/env python3
"""Measure a short training run on an isolated copy of a checkpoint.

Requires: Python 3.10+ and psutil (pip install psutil).
Run from the project root so corpora and MorphBPE files are found.
The source checkpoint is copied to a temporary directory and is never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

try:
    import psutil
except ImportError as exc:
    raise SystemExit("Install psutil first: python -m pip install psutil") from exc

CORPORA = (
    "rust_corpus.txt",
    "rus_corpus.txt",
    "agent_corpus.txt",
    "math_corpus.txt",
    "eng_corpus.txt",
)
TOKENIZER_FILES = ("tokens_v6.txt", "vocab_v6.txt")
PROFILE_FILES = {
    "pocket": ("v6p", "brain_v6.bin"),
    "full50": ("v6f", "brain_v6_full.bin"),
    "full100": ("v7f100", "brain_v7_100m.bin"),
}


def checkpoint_header(path: Path) -> tuple[str, int, int, float, str]:
    with path.open("rb") as stream:
        raw = stream.readline(4096)
    try:
        fields = raw.decode("utf-8").strip().split()
        if len(fields) != 5:
            raise ValueError("expected VERSION TOTAL step loss fingerprint")
        version, total_text, step_text, loss_text, fingerprint = fields
        return version, int(total_text), int(step_text), float(loss_text), fingerprint
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint header in {path}: {exc}") from exc


def gpu_snapshot() -> tuple[float | None, float | None]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        first = result.stdout.splitlines()[0].split(",")
        return float(first[0].strip()), float(first[1].strip())
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path, help="compiled Rust engine for the selected profile")
    parser.add_argument("--profile", required=True, choices=tuple(PROFILE_FILES))
    parser.add_argument("--checkpoint", type=Path, help="defaults to the profile's standard checkpoint filename")
    parser.add_argument("--steps", type=int, default=30, help="number of additional optimizer steps (20–50 recommended)")
    parser.add_argument("--interval", type=float, default=0.5, help="telemetry sampling interval in seconds")
    parser.add_argument("--output", type=Path, help="CSV output path; default benchmark_<profile>.csv")
    parser.add_argument("--run-cuda-self-test", action="store_true", help="run --cuda-self-test before training")
    args = parser.parse_args()

    if args.steps < 1 or args.steps > 50:
        parser.error("--steps must be between 1 and 50")
    if args.interval < 0.1:
        parser.error("--interval must be at least 0.1 seconds")

    root = Path.cwd()
    engine = args.engine.resolve()
    expected_version, checkpoint_name = PROFILE_FILES[args.profile]
    checkpoint = (args.checkpoint or (root / checkpoint_name)).resolve()
    if not engine.is_file():
        parser.error(f"engine not found: {engine}")
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")

    version, total, start_step, start_loss, fingerprint = checkpoint_header(checkpoint)
    if version != expected_version:
        parser.error(f"profile mismatch: {args.profile} expects {expected_version}, checkpoint has {version}")
    if not fingerprint:
        parser.error("checkpoint has no tokenizer fingerprint; refusing to benchmark a potentially incompatible model")

    missing = [name for name in (*CORPORA, *TOKENIZER_FILES) if not (root / name).is_file()]
    if missing:
        parser.error("missing required corpus/tokenizer files: " + ", ".join(missing))

    output_csv = (args.output or Path(f"benchmark_{args.profile}.csv")).resolve()
    output_log = output_csv.with_suffix(".log")
    report: dict[str, object] = {
        "profile": args.profile,
        "checkpoint": str(checkpoint),
        "checkpoint_version": version,
        "parameters": total,
        "start_step": start_step,
        "steps_requested": args.steps,
        "source_checkpoint_modified": False,
        "gpu_telemetry_available": False,
    }
    samples: list[dict[str, float | int | None]] = []
    output_lines: list[str] = []
    token_rates: list[float] = []
    step_seconds: list[float] = []

    with tempfile.TemporaryDirectory(prefix="vertyshka-bench-") as temp_name:
        work = Path(temp_name)
        shutil.copy2(engine, work / engine.name)
        shutil.copy2(checkpoint, work / checkpoint_name)
        for name in (*CORPORA, *TOKENIZER_FILES):
            shutil.copy2(root / name, work / name)
        if (root / "memory.txt").is_file():
            shutil.copy2(root / "memory.txt", work / "memory.txt")

        executable = work / engine.name
        if args.run_cuda_self_test:
            test = subprocess.run(
                [str(executable), "--cuda-self-test"],
                cwd=work,
                capture_output=True,
                text=True,
                errors="replace",
            )
            test_output = test.stdout + test.stderr
            output_lines.append("=== CUDA SELF TEST ===\n" + test_output)
            if test.returncode != 0:
                output_log.write_text("\n".join(output_lines), encoding="utf-8")
                report["cuda_self_test"] = {"exit_code": test.returncode, "output": test_output[-4000:]}
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return test.returncode

        target_step = start_step + args.steps
        command = [str(executable), "--require-checkpoint", "--train-to", str(target_step)]
        env = os.environ.copy()
        env["VERTYSHKA_DIAGNOSTICS_EVERY"] = "1"

        proc = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        lines: queue.Queue[str | None] = queue.Queue()
        reader_done = threading.Event()

        def read_output() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.put(line.rstrip("\n"))
            finally:
                reader_done.set()

        threading.Thread(target=read_output, daemon=True).start()
        process = psutil.Process(proc.pid)
        started = time.monotonic()
        last_sample = 0.0

        while proc.poll() is None or not reader_done.is_set() or not lines.empty():
            try:
                line = lines.get(timeout=args.interval)
                if line is None:
                    continue
                output_lines.append(line)
                print(line, flush=True)
                rate = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+токенов/с", line)
                duration = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+с/шаг", line)
                if rate:
                    token_rates.append(float(rate.group(1)))
                if duration:
                    step_seconds.append(float(duration.group(1)))
            except queue.Empty:
                pass

            now = time.monotonic()
            if now - last_sample >= args.interval and proc.poll() is None:
                last_sample = now
                try:
                    rss_mib = process.memory_info().rss / (1024 * 1024)
                    cpu_percent = process.cpu_percent(interval=None)
                except (psutil.Error, OSError):
                    rss_mib = None
                    cpu_percent = None
                gpu_mib, gpu_util = gpu_snapshot()
                samples.append({
                    "elapsed_seconds": now - started,
                    "process_rss_mib": rss_mib,
                    "process_cpu_percent": cpu_percent,
                    "gpu_memory_used_mib": gpu_mib,
                    "gpu_utilization_percent": gpu_util,
                })

        exit_code = proc.wait()
        log_text = "\n".join(output_lines) + "\n"
        output_log.write_text(log_text, encoding="utf-8")
        with output_csv.open("w", newline="", encoding="utf-8") as stream:
            fields = [
                "elapsed_seconds",
                "process_rss_mib",
                "process_cpu_percent",
                "gpu_memory_used_mib",
                "gpu_utilization_percent",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(samples)

        report.update({
            "exit_code": exit_code,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "end_step": checkpoint_header(work / checkpoint_name)[2] if (work / checkpoint_name).is_file() else None,
            "average_tok_s": round(sum(token_rates) / len(token_rates), 2) if token_rates else None,
            "median_step_seconds": round(sorted(step_seconds)[len(step_seconds) // 2], 2) if step_seconds else None,
            "peak_process_rss_mib": round(max((s["process_rss_mib"] or 0) for s in samples), 1) if samples else None,
            "peak_gpu_memory_used_mib": round(max((s["gpu_memory_used_mib"] or 0) for s in samples), 1) if samples and any(s["gpu_memory_used_mib"] is not None for s in samples) else None,
            "max_gpu_utilization_percent": max((s["gpu_utilization_percent"] or 0) for s in samples) if samples and any(s["gpu_utilization_percent"] is not None for s in samples) else None,
            "average_process_cpu_percent": round(sum((s["process_cpu_percent"] or 0) for s in samples) / len(samples), 1) if samples else None,
            "gpu_telemetry_available": any(s["gpu_memory_used_mib"] is not None for s in samples),
            "csv": str(output_csv),
            "log": str(output_log),
        })

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report["exit_code"] or 0)


if __name__ == "__main__":
    raise SystemExit(main())
