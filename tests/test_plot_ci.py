"""Tests for scripts/plot_ci.py: every saved comparison is drawn, and T1 - T2 is flipped correctly."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plot_ci  # noqa: E402


class PlotCiTest(unittest.TestCase):
    def test_every_saved_comparison_is_in_the_report_figure(self):
        data = plot_ci.load(ROOT / "results/test/test_scores.json")
        self.assertEqual({k for _, rows in plot_ci.SMALL + plot_ci.LARGE for k, _ in rows}, set(data))
        self.assertTrue(all(len(v) == 3 for v in data.values()))

    def test_drop_is_flipped_with_its_interval(self):
        row = {"comparison": "E2 (T1 − T2)", "difference_a_minus_b": 0.2, "bootstrap": {"ci95_percentile": [0.1, 0.35]}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.json"
            path.write_text(json.dumps({"comparisons": [row]}), encoding="utf-8")
            self.assertEqual(plot_ci.load(path), {"E2 (T1 − T2)": [(-0.2, -0.35, -0.1)]})


if __name__ == "__main__":
    unittest.main()
