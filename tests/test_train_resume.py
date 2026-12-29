import os
import tempfile
import unittest

os.environ.setdefault("TINY", "1")

import torch
import train as trainer


class TrainResumeTests(unittest.TestCase):
    def make_model_and_optimizer(self):
        model = torch.nn.Linear(4, 3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return model, optimizer

    def test_resume_restores_best_metric_and_patience(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "brain50.pt")
            model, optimizer = self.make_model_and_optimizer()
            trainer.save(model, optimizer, 123, checkpoint, 0.7345, 6)

            resumed_model, resumed_optimizer = self.make_model_and_optimizer()
            step, metric, stale = trainer.load_checkpoint(
                resumed_model, resumed_optimizer, checkpoint
            )

            self.assertEqual(step, 123)
            self.assertAlmostEqual(metric, 0.7345, places=5)
            self.assertEqual(stale, 6)

    def test_early_stop_restore_keeps_latest_checkpoint_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            latest = os.path.join(directory, "brain50.pt")
            best_path = os.path.join(directory, "brain50.best.pt")

            current_model, current_optimizer = self.make_model_and_optimizer()
            with torch.no_grad():
                for parameter in current_model.parameters():
                    parameter.fill_(9.0)
            trainer.save(current_model, current_optimizer, 12, latest, 0.8, 7)

            best_model, best_optimizer = self.make_model_and_optimizer()
            with torch.no_grad():
                for parameter in best_model.parameters():
                    parameter.fill_(2.0)
            trainer.save(best_model, best_optimizer, 5, best_path, 0.6, 0)

            step, metric, stale = trainer.restore_best_checkpoint(
                current_model, current_optimizer, best_path, latest
            )

            self.assertEqual(step, 5)
            self.assertAlmostEqual(metric, 0.6, places=5)
            self.assertEqual(stale, 0)
            self.assertTrue(all(torch.all(p == 2.0) for p in current_model.parameters()))

            restored = torch.load(latest, map_location="cpu", weights_only=True)
            self.assertEqual(int(restored["step"]), 5)
            backup = latest + ".before_early_stop.0"
            self.assertTrue(os.path.isfile(backup))
            previous = torch.load(backup, map_location="cpu", weights_only=True)
            self.assertEqual(int(previous["step"]), 12)


    def test_legacy_best_checkpoint_is_measured_before_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            latest = os.path.join(directory, "brain50.pt")
            best_path = os.path.join(directory, "brain50.best.pt")

            current_model, current_optimizer = self.make_model_and_optimizer()
            with torch.no_grad():
                for parameter in current_model.parameters():
                    parameter.fill_(9.0)
            trainer.save(current_model, current_optimizer, 12, latest, None, 0)

            legacy_best, legacy_optimizer = self.make_model_and_optimizer()
            with torch.no_grad():
                for parameter in legacy_best.parameters():
                    parameter.fill_(2.0)
            trainer.save(legacy_best, legacy_optimizer, 5, best_path)

            original_check = trainer.check
            trainer.check = lambda model, names, val_sets: {"synthetic": 0.4321}
            try:
                metric = trainer.migrate_legacy_best_checkpoint(
                    current_model, best_path, ["synthetic"], []
                )
            finally:
                trainer.check = original_check

            self.assertAlmostEqual(metric, 0.4321, places=4)
            self.assertTrue(all(torch.all(p == 9.0) for p in current_model.parameters()))
            migrated = torch.load(best_path, map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(migrated["best_metric"]), 0.4321, places=4)
            self.assertTrue(all(torch.all(p == 2.0) for p in migrated["model"].values()))
            self.assertTrue(os.path.isfile(best_path + ".legacy_without_metric.0"))

    def test_checkpoint_backups_are_unique_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "brain50.pt")
            with open(checkpoint, "wb") as file:
                file.write(b"old")
            first = trainer.backup_checkpoint(checkpoint, "test")
            with open(checkpoint, "wb") as file:
                file.write(b"new")
            second = trainer.backup_checkpoint(checkpoint, "test")

            self.assertNotEqual(first, second)
            with open(first, "rb") as file:
                self.assertEqual(file.read(), b"old")
            with open(second, "rb") as file:
                self.assertEqual(file.read(), b"new")


if __name__ == "__main__":
    unittest.main()
