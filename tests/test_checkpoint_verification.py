import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from train_torch import save


class CheckpointVerificationTest(unittest.TestCase):
    def test_saved_step_and_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "brain.bin"
            state = [{"x": torch.tensor([1., 2.])} for _ in range(3)]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                save(path, ["v7f100", "2", "0", "0", "fingerprint"],
                     [("x", (2,), True)], state, 17, 1.25)
            line = next(s for s in output.getvalue().splitlines() if s.startswith("CHECKPOINT_VERIFIED "))
            info = json.loads(line.split(" ", 1)[1])
            self.assertEqual(info["step"], 17)
            self.assertEqual(info["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(info["bytes"], path.stat().st_size)
