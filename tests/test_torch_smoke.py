import json
import math
import sys
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_torch as T


class TorchSmokeTests(unittest.TestCase):
    def test_sft_mask(self):
        class FakeTokenizer:
            def __init__(self, *args):
                pass
            def encode(self, text):
                return [10 + ord(c) % 100 for c in text]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sft.jsonl"
            path.write_text(json.dumps({"messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"}]}) + "\n", encoding="utf-8")
            with patch("train.Tokenizer", FakeTokenizer):
                tokens, mask = T.sft_corpus(path)
            self.assertEqual(len(tokens), T.BLOCK + 1)
            self.assertEqual(int(mask.sum()), len("answer") + 1)

    def test_notebooks_compile(self):
        for name in ("TRAIN_PyTorch.ipynb", "Vertyshka_AI_Colab.ipynb"):
            notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), name, "exec")

    def test_schedule(self):
        plan = T.schedule([20, 20, 8, 8, 8])
        self.assertEqual([plan.count(i) for i in range(5)], [20, 20, 8, 8, 8])
        self.assertTrue(math.isfinite(T.lr_at(1000)))

    def test_adam_against_torch(self):
        segs = [("matrix", (2, 3), True), ("norm", (3,), False)]
        p = {"matrix": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 5,
             "norm": torch.ones(3)}
        reference = {k: v.clone().requires_grad_() for k, v in p.items()}
        state = [p, {k: torch.zeros_like(v) for k, v in p.items()},
                 {k: torch.zeros_like(v) for k, v in p.items()}]
        opt = torch.optim.Adam(reference.values(), lr=T.LR, betas=(T.B1, T.B2), eps=T.EPS)
        for step in (1, 2, 3):
            grads = {k: torch.full_like(v, step * 0.7) for k, v in p.items()}
            for k, v in reference.items():
                v.grad = grads[k].clone()
            torch.nn.utils.clip_grad_norm_(list(reference.values()), 1.0)
            opt.step()
            with torch.no_grad():
                reference["matrix"].mul_(1 - T.LR * T.WD)
            T.adam(segs, state, grads, step, T.LR)
            for k in p:
                torch.testing.assert_close(p[k], reference[k], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
