"""Tests for scripts/plot_confusion.py: pooled matrices and the two summary numbers quoted in the report."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import plot_confusion  # noqa: E402

SCORES = ROOT / "results/test/test_scores.json"


class PlotConfusionTest(unittest.TestCase):
    def test_summary_on_a_small_matrix(self):
        recall, directional = plot_confusion.summary([[6, 4, 0], [1, 8, 1], [0, 5, 5]])
        self.assertEqual([round(r, 1) for r in recall], [60.0, 80.0, 50.0])
        self.assertAlmostEqual(directional, 100 * 9 / 20)  # 4 + 5 neutral predictions out of 10 + 10 headlines

    def test_e5_pooled_matrices_match_the_report(self):
        t2, seeds = plot_confusion.pooled(SCORES, "E5", "T2")
        self.assertEqual(seeds, 3)
        self.assertEqual(t2, [[101, 105, 7], [17, 396, 16], [31, 117, 110]])
        recall, directional = plot_confusion.summary(t2)
        self.assertEqual([round(r, 2) for r in recall], [47.42, 92.31, 42.64])
        self.assertEqual(round(directional, 2), 47.13)
        t1, _ = plot_confusion.pooled(SCORES, "E5", "T1")
        self.assertEqual(round(plot_confusion.summary(t1)[1], 2), 13.35)

    def test_unknown_experiment_is_an_error(self):
        with self.assertRaises(ValueError):
            plot_confusion.pooled(SCORES, "E99", "T2")


if __name__ == "__main__":
    unittest.main()
