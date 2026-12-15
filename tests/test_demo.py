"""Tests for inference/predict.py and app/demo.py; no real checkpoint is needed."""
import json
import tempfile
import unittest
from pathlib import Path

import app.demo as demo
from inference import predict
from train.data import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def fake_checkpoint(folder, experiment="E2", content=b"weights"):
    path = predict.checkpoint_path(experiment, folder)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


class PredictTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_only_models_with_a_checkpoint_are_listed(self):
        self.assertEqual(predict.available_models(self.dir), [])
        fake_checkpoint(self.dir, "E2")
        self.assertEqual(predict.available_models(self.dir), ["E2"])

    def test_checkpoint_must_match_the_evaluated_one(self):
        path = fake_checkpoint(self.dir)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            predict.verify_checkpoint("E2", self.dir, ROOT)
        record = self.dir / "results/test/E2/seed1/provenance.json"
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"checkpoint_sha256": sha256_file(path)}), encoding="utf-8")
        predict.verify_checkpoint("E2", self.dir, self.dir)

    def test_demo_needs_a_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            demo.build_demo(self.dir, ROOT)

    def test_demo_compares_all_models_and_handles_empty_text(self):
        fake_checkpoint(self.dir, "E1")
        fake_checkpoint(self.dir, "E2")
        probs = {"E1": {"bearish": 0.8, "neutral": 0.1, "bullish": 0.1},
                 "E2": {"bearish": 0.1, "neutral": 0.2, "bullish": 0.7}}
        app = demo.build_demo(self.dir, ROOT, lambda e, *_: lambda text: (probs[e], [e, *text.split()]))
        classify = next(f.fn for f in app.fns.values() if getattr(f.fn, "__name__", "") == "classify")
        summary, *rest = classify("stock up")
        self.assertIn("TextCNN → bearish, BiLSTM-Attention → bullish", summary)
        self.assertEqual(rest, [probs["E1"], probs["E2"], "E1 stock up", "E2 stock up"])
        self.assertEqual(classify("   "), ["", None, None, "", ""])

    def test_agreement_line(self):
        self.assertIn("Cả 2 mô hình cùng dự đoán: bullish", demo.agreement({"E1": "bullish", "E2": "bullish"}))
        self.assertEqual(demo.agreement({"E2": "bullish"}), "")

    def test_scores_table_uses_the_stored_test_scores(self):
        self.assertIn("| BiLSTM-Attention (E2) | 0,744 | 0,561 |", demo.scores_table(["E2"], demo.test_scores(ROOT)))


if __name__ == "__main__":
    unittest.main()
