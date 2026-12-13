"""Image-presence metric regression check. Run from report_eval with unittest."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import train_compare
from train_compare import scores, stopping_target


class MetricsTest(unittest.TestCase):
    def test_presence_confusion_counts(self):
        result = scores([{"Cavity"}, {"Cavity"}, set(), set()],
                        [{"Cavity"}, set(), {"Cavity"}, set()])["Cavity"]
        self.assertEqual(result, dict(tp=1, fp=1, fn=1, tn=1,
                                      precision=0.5, recall=0.5, f1=0.5))

    def test_absent_class(self):
        result = scores([set()], [set()])["Cavity"]
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["f1"], 0)

    def test_close_target(self):
        self.assertAlmostEqual(stopping_target(0.60, 0.05), 0.55)
        self.assertEqual(stopping_target(0.02, 0.05), 0)

    def test_callback_stops_and_preserves_checkpoint(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            weights = output / "run/weights"
            weights.mkdir(parents=True)
            checkpoint = weights / "last.pt"
            checkpoint.write_bytes(b"checkpoint")
            trainer = SimpleNamespace(last=checkpoint, epoch=2, stop=False)
            measurements = [dict(mean_f1=0.60), dict(mean_f1=0.56, classes={})]
            with patch.object(train_compare, "OUT", output), patch.object(train_compare, "YOLO"), \
                    patch.object(train_compare, "evaluate", side_effect=measurements):
                callback = train_compare.close_to_pretrained("cpu", 0.05)
                callback(trainer)
            self.assertTrue(trainer.stop)
            self.assertEqual((weights / "best_presence.pt").read_bytes(), b"checkpoint")


if __name__ == "__main__":
    unittest.main()
