#!/usr/bin/env python3
"""Average two Vertyshka checkpoints only after explicit common-ancestor review.

Checkpoint format: ASCII header
  VERSION TOTAL step loss tokenizer_fingerprint
followed by three contiguous little-endian float32 arrays: p, m, v.

Default mode averages model parameters and resets Adam moments/step. This creates
a new optimization trajectory; it is NOT an exact sequential resume. Optional
--optimizer-state average averages m/v too and is allowed only at equal steps.
The checkpoint format contains no parent commit/hash, so ancestry cannot be
cryptographically proven; --confirm-common-ancestor is an explicit operator
assertion backed by the supplied ancestor checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Header:
    version: str
    total: int
    step: int
    loss: float
    fingerprint: str
    body_offset: int
    path: Path


def read_header(path: Path) -> Header:
    with path.open("rb") as stream:
        raw = stream.readline(4096)
        if not raw.endswith(b"\n"):
            raise ValueError(f"{path}: missing newline-terminated checkpoint header")
        try:
            fields = raw.decode("ascii").strip().split()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: header is not ASCII") from exc
        if len(fields) != 5:
            raise ValueError(f"{path}: expected VERSION TOTAL step loss fingerprint (5 fields)")
        version, total_raw, step_raw, loss_raw, fingerprint = fields
        try:
            total = int(total_raw)
            step = int(step_raw)
            loss = float(loss_raw)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid TOTAL/step/loss field") from exc
        if total <= 0 or step < 0 or not math.isfinite(loss) or not fingerprint:
            raise ValueError(f"{path}: invalid header values")
        expected_bytes = total * 12
        actual_bytes = path.stat().st_size - len(raw)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"{path}: payload length {actual_bytes} != expected {expected_bytes} bytes "
                f"for p,m,v float32 arrays"
            )
        return Header(version, total, step, loss, fingerprint, len(raw), path)


def verify_compatible(reference: Header, candidate: Header, label: str) -> None:
    fields = ("version", "total", "fingerprint")
    mismatch = [name for name in fields if getattr(reference, name) != getattr(candidate, name)]
    if mismatch:
        raise ValueError(f"{label} checkpoint incompatible: {', '.join(mismatch)} mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ancestor", type=Path, required=True)
    parser.add_argument("--left", type=Path, required=True, help="first branch checkpoint")
    parser.add_argument("--right", type=Path, required=True, help="second branch checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-common-ancestor", action="store_true",
                        help="assert that both branches descend from the supplied ancestor")
    parser.add_argument("--optimizer-state", choices=("reset", "average"), default="reset")
    parser.add_argument("--validation-loss", type=float, required=True,
                        help="validation loss measured on the same held-out set after averaging")
    args = parser.parse_args()

    if not args.confirm_common_ancestor:
        parser.error("pass --confirm-common-ancestor only after confirming the actual branch history")
    if not math.isfinite(args.validation_loss):
        parser.error("--validation-loss must be finite")

    ancestor = read_header(args.ancestor.resolve())
    left = read_header(args.left.resolve())
    right = read_header(args.right.resolve())
    verify_compatible(ancestor, left, "left")
    verify_compatible(ancestor, right, "right")
    if left.step < ancestor.step or right.step < ancestor.step:
        raise ValueError("branch checkpoint step is older than the supplied ancestor")
    if args.optimizer_state == "average" and left.step != right.step:
        raise ValueError("averaging Adam moments requires exactly equal branch optimizer steps")
    if args.left.resolve() == args.right.resolve():
        raise ValueError("left and right checkpoints must be different files")

    output = args.output.resolve()
    for source in (ancestor.path.resolve(), left.path.resolve(), right.path.resolve()):
        if output == source:
            raise ValueError("output must not overwrite an input checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {output}")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required: python -m pip install numpy") from exc

    total = left.total
    left_map = np.memmap(left.path, dtype="<f4", mode="r", offset=left.body_offset, shape=(3, total))
    right_map = np.memmap(right.path, dtype="<f4", mode="r", offset=right.body_offset, shape=(3, total))
    # Verify inputs incrementally so a NaN/Inf cannot silently enter the output.
    chunk = 1_000_000
    for array_index, label in enumerate(("p", "m", "v")):
        for start in range(0, total, chunk):
            end = min(start + chunk, total)
            if not np.isfinite(left_map[array_index, start:end]).all():
                raise ValueError(f"left checkpoint contains NaN/Inf in {label}")
            if not np.isfinite(right_map[array_index, start:end]).all():
                raise ValueError(f"right checkpoint contains NaN/Inf in {label}")

    if args.optimizer_state == "average":
        output_step = left.step
    else:
        output_step = 0

    header = f"{left.version} {total} {output_step} {args.validation_loss:.9g} {left.fingerprint}\n"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=output.parent, prefix=output.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(header.encode("ascii"))
            for array_index, array_name in enumerate(("p", "m", "v")):
                for start in range(0, total, chunk):
                    end = min(start + chunk, total)
                    if array_index == 0 or args.optimizer_state == "average":
                        values = (left_map[array_index, start:end] + right_map[array_index, start:end]) * 0.5
                    else:
                        values = np.zeros(end - start, dtype="<f4")
                    stream.write(np.asarray(values, dtype="<f4").tobytes(order="C"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, output)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
        del left_map
        del right_map

    summary: dict[str, Any] = {
        "output": str(output),
        "version": left.version,
        "total_parameters": total,
        "output_global_step": output_step,
        "validation_loss_header": args.validation_loss,
        "optimizer_state": args.optimizer_state,
        "left_step": left.step,
        "right_step": right.step,
        "ancestor_step": ancestor.step,
        "tokenizer_fingerprint": left.fingerprint,
        "ancestry_verification": "operator_assertion_only; checkpoint format stores no parent hash",
        "warning": (
            "Default mode averages p and resets m/v and step. Run validation before using this checkpoint."
            if args.optimizer_state == "reset"
            else "m/v were averaged at equal step, but optimizer histories may still differ; validate before resume."
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
