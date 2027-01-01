import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from knowledge_live import download, LiveKnowledge


class LiveTest(unittest.TestCase):
    def test_download_and_deduplicate(self):
        page = {"pageid": 42, "title": "Test", "extract": "Text " * 400,
                "revisions": [{"revid": 99, "timestamp": "2027-01-01"}]}
        def fake(**kw):
            if "list" in kw:
                return {"categorymembers": [{"pageid": 42}]}
            return {"pages": [page]}
        with tempfile.TemporaryDirectory() as folder, patch("knowledge_live.query", side_effect=fake):
            path = download(folder, "math")
            self.assertEqual(LiveKnowledge.read(path)["revision_id"], 99)
            self.assertIsNone(download(folder, "physics"))
            self.assertTrue(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
