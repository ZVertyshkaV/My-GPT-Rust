import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_data


class CloneSafetyTests(unittest.TestCase):
    def fake_clone(self, args, **kwargs):
        staging = Path(args[-1])
        staging.mkdir(parents=True, exist_ok=True)
        (staging / ".git").mkdir()
        (staging / "README.md").write_text("clean clone", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def test_existing_non_git_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            work_dir = Path(temp)
            existing = work_dir / "Example_Repo"
            existing.mkdir()
            sentinel = existing / "user-data.txt"
            sentinel.write_text("keep me", encoding="utf-8")

            with patch.object(prepare_data.subprocess, "run", side_effect=self.fake_clone):
                cloned = prepare_data.clone("Example/Repo", work_dir)

            self.assertIsNotNone(cloned)
            self.assertNotEqual(cloned, existing)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")
            self.assertEqual((cloned / "README.md").read_text(encoding="utf-8"), "clean clone")

    def test_dirty_git_checkout_is_preserved_and_not_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            work_dir = Path(temp)
            existing = work_dir / "Example_Repo"
            (existing / ".git").mkdir(parents=True)
            sentinel = existing / "local-change.rs"
            sentinel.write_text("user change", encoding="utf-8")

            def fake_run(args, **kwargs):
                if "status" in args:
                    return subprocess.CompletedProcess(args, 0, stdout=" M local-change.rs\n", stderr="")
                return self.fake_clone(args, **kwargs)

            with patch.object(prepare_data.subprocess, "run", side_effect=fake_run):
                cloned = prepare_data.clone("Example/Repo", work_dir)

            self.assertIsNotNone(cloned)
            self.assertNotEqual(cloned, existing)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "user change")
            self.assertEqual((cloned / "README.md").read_text(encoding="utf-8"), "clean clone")

    def test_clean_git_checkout_is_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            work_dir = Path(temp)
            existing = work_dir / "Example_Repo"
            (existing / ".git").mkdir(parents=True)
            (existing / "README.md").write_text("already here", encoding="utf-8")

            def clean_status(args, **kwargs):
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            with patch.object(prepare_data.subprocess, "run", side_effect=clean_status) as mocked:
                cloned = prepare_data.clone("Example/Repo", work_dir)

            self.assertEqual(cloned, existing)
            self.assertEqual(mocked.call_count, 1)


if __name__ == "__main__":
    unittest.main()
