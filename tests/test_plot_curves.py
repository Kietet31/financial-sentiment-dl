"""Test for scripts/plot_curves.py using a synthetic run.json (no real results needed)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import plot_curves as pc  # noqa: E402


def fake_run(n_epochs: int) -> dict:
    hist = [
        {"epoch": e, "train_loss": 1.0 / e, "val_loss": 1.1 / e, "val_macro_f1": 0.5 + 0.02 * e}
        for e in range(1, n_epochs + 1)
    ]
    return {"history": hist, "best_epoch": n_epochs}


class PlotCurvesTest(unittest.TestCase):
    def test_writes_png_for_two_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "EX"
            for seed, n in (("seed1", 5), ("seed2", 7)):
                (exp / seed).mkdir(parents=True)
                (exp / seed / "run.json").write_text(json.dumps(fake_run(n)), encoding="utf-8")
            png = pc.plot_experiment(exp, Path(tmp) / "out")
            self.assertTrue(png.exists())
            self.assertGreater(png.stat().st_size, 1000)

    def test_skips_folder_without_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(pc.plot_experiment(Path(tmp), Path(tmp) / "out"))


if __name__ == "__main__":
    unittest.main()
