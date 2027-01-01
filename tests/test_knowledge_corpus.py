import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class KnowledgeCorpusTest(unittest.TestCase):
    def test_manifest_and_documents(self):
        manifest = json.loads((ROOT / "knowledge_sources.json").read_text(encoding="utf-8"))
        raw = (ROOT / manifest["file"]).read_bytes()
        self.assertEqual(len(raw), manifest["bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["sha256"])
        text = raw.decode("utf-8")
        offset, ids = 0, set()
        for doc in manifest["documents"]:
            self.assertNotIn(doc["page_id"], ids)
            ids.add(doc["page_id"])
            body = text[offset:offset + doc["characters"]]
            self.assertTrue(body.startswith(doc["title"] + "\n\n"))
            self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), doc["sha256"])
            offset += doc["characters"]
            separator = "\n" if offset == len(text) - 1 else "\n\n"
            self.assertEqual(text[offset:offset + len(separator)], separator)
            offset += len(separator)
        self.assertEqual(offset, len(text))
        self.assertGreater(len(ids), 0)

    def test_optional_knowledge_is_used(self):
        import train_torch

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in train_torch.CORPORA:
                src = folder / (name + "_corpus.txt")
                src.write_text("test", encoding="utf-8")
                Path(str(src) + ".tok").write_bytes(b"header\n" + np.zeros(3000, dtype="<u2").tobytes())
            (folder / "knowledge_corpus.txt").write_text("test", encoding="utf-8")
            with patch("train.Tokenizer"), patch("train.load_tokens", return_value=np.zeros(15000, dtype="<u2")):
                data, _, weights, names = train_torch.corpora(tmp)
            self.assertEqual(names[-1], "knowledge")
            self.assertEqual(weights[-1], 12)
            self.assertEqual(len(data[-1]), 15000)


if __name__ == "__main__":
    unittest.main()
