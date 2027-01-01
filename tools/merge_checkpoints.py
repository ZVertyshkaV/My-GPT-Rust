#!/usr/bin/env python3
"""Fork or validation-gated average of two Vertyshka checkpoints.

A sidecar <child>.parent.sha256 records the exact common checkpoint hash.
The merge command refuses to proceed unless both branches name the same base,
have identical model/tokenizer metadata, and reached the same global step.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CORPORA = (
    "rust_corpus.txt",
    "rus_corpus.txt",
    "agent_corpus.txt",
    "math_corpus.txt",
    "eng_corpus.txt",
)
TOKENIZER_FILES = ("tokens_v6.txt", "vocab_v6.txt")
PROFILE_CHECKPOINTS = {
    "v6p": "brain_v6.bin",
    "v6f": "brain_v6_full.bin",
    "v7f100": "brain_v7_100m.bin",
}
CHUNK_FLOATS = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_header(path: Path) -> tuple[str, int, int, float, str, int]:
    with path.open("rb") as stream:
        header = stream.readline(4096)
        offset = stream.tell()
    fields = header.decode("utf-8").strip().split()
    if len(fields) != 5:
        raise ValueError(f"{path}: expected VERSION TOTAL step loss fingerprint header")
    version, total_text, step_text, loss_text, fingerprint = fields
    total, step, loss = int(total_text), int(step_text), float(loss_text)
    if total <= 0 or step < 0 or not math.isfinite(loss) or not fingerprint:
        raise ValueError(f"{path}: invalid checkpoint header values")
    expected = total * 12
    if path.stat().st_size - offset != expected:
        raise ValueError(f"{path}: payload length mismatch; expected {expected} bytes")
    return version, total, step, loss, fingerprint, offset


def fork_checkpoint(base: Path, output: Path) -> None:
    base = base.resolve()
    output = output.resolve()
    read_header(base)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base, output)
    parent_manifest = Path(str(output) + ".parent.sha256")
    parent_manifest.write_text(sha256_file(base) + "\n", encoding="ascii")
    print(f"FORK_CREATED: {output}")
    print(f"COMMON_PARENT_SHA256: {sha256_file(base)}")
    print("Train this copy independently; keep its .parent.sha256 sidecar next to the checkpoint.")


def average_payload(left: Path, right: Path, output: Path, header: tuple[str, int, int, float, str, int]) -> None:
    version, total, step, loss, fingerprint, left_offset = header
    left_meta = read_header(left)
    right_meta = read_header(right)
    right_offset = right_meta[5]
    floats_remaining = total * 3

    if sys.byteorder != "little":
        raise RuntimeError("This checkpoint format is little-endian; run the merge tool on a little-endian host.")

    with left.open("rb") as left_stream, right.open("rb") as right_stream, output.open("wb") as out:
        out.write(f"{version} {total} {step} {loss:.9f} {fingerprint}\n".encode("utf-8"))
        left_stream.seek(left_offset)
        right_stream.seek(right_offset)
        while floats_remaining:
            count = min(CHUNK_FLOATS, floats_remaining)
            byte_count = count * 4
            left_raw = left_stream.read(byte_count)
            right_raw = right_stream.read(byte_count)
            if len(left_raw) != byte_count or len(right_raw) != byte_count:
                raise ValueError("unexpected end of checkpoint while averaging")
            left_values = array.array("f")
            right_values = array.array("f")
            left_values.frombytes(left_raw)
            right_values.frombytes(right_raw)
            averaged = array.array("f")
            for a, b in zip(left_values, right_values):
                if not math.isfinite(a) or not math.isfinite(b):
                    raise ValueError("NaN/Inf found in checkpoint payload")
                value = (a + b) * 0.5
                if not math.isfinite(value):
                    raise ValueError("averaging produced NaN/Inf")
                averaged.append(value)
            averaged.tofile(out)
            floats_remaining -= count
        out.flush()
        os.fsync(out.fileno())


def validate_checkpoint(
    checkpoint: Path,
    engine: Path,
    corpus_dir: Path,
    scratch_root: Path,
    label: str,
    version: str,
) -> float:
    expected_name = PROFILE_CHECKPOINTS[version]
    work = scratch_root / label
    work.mkdir(parents=True)
    shutil.copy2(engine, work / engine.name)
    shutil.copy2(checkpoint, work / expected_name)
    for name in (*CORPORA, *TOKENIZER_FILES):
        source = corpus_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"missing validation input: {source}")
        shutil.copy2(source, work / name)

    env = os.environ.copy()
    # The validator may be a CPU build. CUDA-enabled builds still use CUDA when available.
    env["VERTYSHKA_REQUIRE_CUDA_KERNELS"] = "0"
    result = subprocess.run(
        [str(work / engine.name), "--require-checkpoint", "--validate-only"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    combined = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"{label} validation failed (exit {result.returncode}):\n{combined[-5000:]}")
    domains = None
    metric = None
    for line in combined.splitlines():
        if line.startswith("VALIDATION_DOMAINS:"):
            domains = int(line.split(":", 1)[1].strip())
        elif line.startswith("VALIDATION_LOSS:"):
            metric = float(line.split(":", 1)[1].strip())
    if domains != 5 or metric is None or not math.isfinite(metric):
        raise RuntimeError(f"{label}: expected five validation domains and a finite metric:\n{combined[-5000:]}")
    return metric


def merge_checkpoints(base: Path, left: Path, right: Path, output: Path,
                      engine: Path, corpus_dir: Path) -> None:
    base, left, right, output = (p.resolve() for p in (base, left, right, output))
    engine, corpus_dir = engine.resolve(), corpus_dir.resolve()

    base_meta = read_header(base)
    left_meta = read_header(left)
    right_meta = read_header(right)
    version, total, base_step, _, fingerprint, _ = base_meta

    if version not in PROFILE_CHECKPOINTS:
        raise ValueError(f"unsupported model version: {version}")
    for label, meta in (("left", left_meta), ("right", right_meta)):
        if meta[0] != version or meta[1] != total or meta[4] != fingerprint:
            raise ValueError(f"{label} branch architecture/tokenizer does not match the common parent")
        if meta[2] <= base_step:
            raise ValueError(f"{label} branch has not advanced beyond the common parent")
    if left_meta[2] != right_meta[2]:
        raise ValueError("branches have different global steps; do not average unequal training durations")

    base_hash = sha256_file(base)
    for branch in (left, right):
        sidecar = Path(str(branch) + ".parent.sha256")
        if not sidecar.is_file() or sidecar.read_text(encoding="ascii").strip() != base_hash:
            raise ValueError(f"{branch}: missing/mismatched common-parent sidecar {sidecar}")

    if not engine.is_file():
        raise FileNotFoundError(f"validation engine not found: {engine}")
    for name in (*CORPORA, *TOKENIZER_FILES):
        if not (corpus_dir / name).is_file():
            raise FileNotFoundError(f"missing validation input: {corpus_dir / name}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")

    merged_step = left_meta[2]
    merged_loss = (left_meta[3] + right_meta[3]) * 0.5
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vertyshka-merge-") as temp_name:
        temp = Path(temp_name)
        candidate = temp / PROFILE_CHECKPOINTS[version]
        # Average payloads in bounded chunks; never load three 100M tensors into RAM.
        average_payload(left, right, candidate, (version, total, merged_step, merged_loss, fingerprint, left_meta[5]))

        left_metric = validate_checkpoint(left, engine, corpus_dir, temp, "validate-left", version)
        right_metric = validate_checkpoint(right, engine, corpus_dir, temp, "validate-right", version)
        merged_metric = validate_checkpoint(candidate, engine, corpus_dir, temp, "validate-merged", version)

        print(f"VALIDATION_LEFT: {left_metric:.8f}")
        print(f"VALIDATION_RIGHT: {right_metric:.8f}")
        print(f"VALIDATION_MERGED: {merged_metric:.8f}")
        print(f"VALIDATION_BEST_BRANCH: {min(left_metric, right_metric):.8f}")
        if merged_metric > min(left_metric, right_metric):
            print("WARNING: averaged checkpoint is worse than the better individual branch; do not replace the sequential-resume checkpoint without review.")

        final_tmp = output.with_name(output.name + ".tmp")
        shutil.copy2(candidate, final_tmp)
        os.replace(final_tmp, output)
        Path(str(output) + ".parent.sha256").write_text(base_hash + "\n", encoding="ascii")
        print(f"MERGE_DONE: {output}")
        print(f"GLOBAL_STEP: {merged_step}")
        print("Optimizer moments m/v were averaged with p; this is an experimental merge, not equivalent to sequential resume.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fork = commands.add_parser("fork", help="copy one checkpoint and record its SHA256 as the common parent")
    fork.add_argument("--base", required=True, type=Path)
    fork.add_argument("--output", required=True, type=Path)

    merge = commands.add_parser("merge", help="average two equal-step branches and validate all three checkpoints")
    merge.add_argument("--base", required=True, type=Path)
    merge.add_argument("--left", required=True, type=Path)
    merge.add_argument("--right", required=True, type=Path)
    merge.add_argument("--output", required=True, type=Path)
    merge.add_argument("--engine", required=True, type=Path, help="CPU or CUDA engine matching checkpoint profile")
    merge.add_argument("--corpus-dir", type=Path, default=Path.cwd())

    args = parser.parse_args()
    try:
        if args.command == "fork":
            fork_checkpoint(args.base, args.output)
        else:
            merge_checkpoints(args.base, args.left, args.right, args.output, args.engine, args.corpus_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"CHECKPOINT_TOOL_FAILED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
