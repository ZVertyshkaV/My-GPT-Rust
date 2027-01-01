from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.audit_corpora import audit_license_manifest, audit_one, normalize_line
from tools.average_checkpoints import read_header
from tools.benchmark_cuda import parse_training_log


class CorpusAuditTests(unittest.TestCase):
    def test_normalization_detects_case_and_whitespace_duplicates(self) -> None:
        self.assertEqual(normalize_line("  Rust\t CUDA  "), "rust cuda")
        self.assertEqual(normalize_line("RUST   cuda"), "rust cuda")

    def test_audit_writes_separate_deduplicated_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "math_corpus.txt"
            output = root / "clean" / source.name
            source.write_text("alpha beta\nALPHA   BETA\ngamma\n\n", encoding="utf-8")
            report = audit_one(source, output)
            self.assertTrue(report["utf8_valid"])
            self.assertEqual(report["normalized_duplicate_lines"], 1)
            self.assertEqual(source.read_text(encoding="utf-8"), "alpha beta\nALPHA   BETA\ngamma\n\n")
            self.assertEqual(output.read_text(encoding="utf-8"), "alpha beta\ngamma\n\n")

    def test_audit_rejects_overwriting_clean_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "eng_corpus.txt"
            output = root / "out" / source.name
            source.write_text("one\n", encoding="utf-8")
            output.parent.mkdir()
            output.write_text("keep\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                audit_one(source, output)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep\n")

    def test_license_audit_requires_real_local_file_and_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "LICENSE.txt").write_text("MIT", encoding="utf-8")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "eng_corpus.txt": [{
                    "source": "example",
                    "source_url": "https://example.com/data",
                    "spdx": "MIT",
                    "license_file": "LICENSE.txt",
                }]
            }), encoding="utf-8")
            result = audit_license_manifest(manifest, root)
            self.assertTrue(result["all_metadata_present"])

    def test_license_audit_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "math_corpus.txt": [{
                    "source": "example",
                    "source_url": "https://example.com/data",
                    "spdx": "MIT",
                    "license_file": "../outside-license.txt",
                }]
            }), encoding="utf-8")
            result = audit_license_manifest(manifest, root)
            self.assertFalse(result["all_metadata_present"])


class CheckpointAndBenchmarkTests(unittest.TestCase):
    def test_checkpoint_average_parameters_and_reset_optimizer_state(self) -> None:
        import struct
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ancestor = root / "ancestor.bin"
            left = root / "left.bin"
            right = root / "right.bin"
            output = root / "averaged.bin"

            def write_checkpoint(path: Path, step: int, p, m, v, loss: float) -> None:
                header = f"v7f100 2 {step} {loss} fingerprint-test" + chr(10)
                payload = b"".join(struct.pack("<f", value) for array in (p, m, v) for value in array)
                path.write_bytes(header.encode("ascii") + payload)

            write_checkpoint(ancestor, 0, [0, 0], [0, 0], [0, 0], 5.0)
            write_checkpoint(left, 10, [2, 4], [1, 2], [3, 4], 2.0)
            write_checkpoint(right, 20, [4, 8], [5, 6], [7, 8], 1.8)
            script = Path(__file__).resolve().parents[1] / "tools" / "average_checkpoints.py"
            subprocess.run([
                sys.executable, str(script), "--ancestor", str(ancestor),
                "--left", str(left), "--right", str(right), "--output", str(output),
                "--confirm-common-ancestor", "--validation-loss", "1.25",
            ], check=True, capture_output=True, text=True)
            parsed = read_header(output)
            self.assertEqual(parsed.step, 0)
            self.assertEqual(parsed.loss, 1.25)
            raw = output.read_bytes()[parsed.body_offset:]
            values = struct.unpack("<6f", raw)
            self.assertEqual(values, (3.0, 6.0, 0.0, 0.0, 0.0, 0.0))

    def test_checkpoint_average_refuses_optimizer_moment_average_at_different_steps(self) -> None:
        import struct
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ancestor, left, right, output = (root / name for name in
                ("ancestor.bin", "left.bin", "right.bin", "output.bin"))

            def write_checkpoint(path: Path, step: int) -> None:
                header = f"v7f100 1 {step} 1.0 fp" + chr(10)
                path.write_bytes(header.encode("ascii") + struct.pack("<3f", 0.5, 0.1, 0.01))

            write_checkpoint(ancestor, 0)
            write_checkpoint(left, 10)
            write_checkpoint(right, 11)
            script = Path(__file__).resolve().parents[1] / "tools" / "average_checkpoints.py"
            result = subprocess.run([
                sys.executable, str(script), "--ancestor", str(ancestor),
                "--left", str(left), "--right", str(right), "--output", str(output),
                "--confirm-common-ancestor", "--optimizer-state", "average",
                "--validation-loss", "1.0",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exactly equal", result.stderr)
            self.assertFalse(output.exists())

    def test_checkpoint_header_and_payload_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "brain.bin"
            header = "v7f100 2 17 1.25 morphbpe-v6:test\n"
            path.write_bytes(header.encode("ascii") + bytes(2 * 12))
            parsed = read_header(path)
            self.assertEqual(parsed.version, "v7f100")
            self.assertEqual(parsed.total, 2)
            self.assertEqual(parsed.step, 17)
            self.assertEqual(parsed.fingerprint, "morphbpe-v6:test")

    def test_checkpoint_rejects_wrong_payload_length(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "brain.bin"
            path.write_bytes(b"v7f100 2 17 1.25 fp\n" + bytes(8))
            with self.assertRaises(ValueError):
                read_header(path)

    def test_training_log_parser_extracts_step_and_gpu_io(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.log"
            path.write_text(
                "step 1/5 (global 76) loss 2.5000 grad_norm 0.3 2.0 с/шаг 8192 токенов/с\n"
                "GPU_IO: H2D 10.5 MiB | D2H 4.0 MiB | stream_sync 12 | weight_uploads 1 | linear_CPU_fallbacks fwd=3 bwd=7\n"
                "DOMAIN_WINDOWS global_step=76 Rust=1 windows/2048 tokens (weight 20)\n",
                encoding="utf-8",
            )
            parsed = parse_training_log(path)
            self.assertEqual(parsed["steps_logged"], 1)
            self.assertEqual(parsed["steps"][0]["global_step"], 76)
            self.assertEqual(parsed["steps"][0]["tokens_per_second"], 8192)
            self.assertEqual(parsed["last_gpu_io"]["stream_syncs"], 12)
            self.assertEqual(len(parsed["cpu_fallback_log_lines"]), 1)
            self.assertEqual(len(parsed["domain_sampling_log_lines"]), 1)


if __name__ == "__main__":
    unittest.main()
