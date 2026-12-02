"""Tests for scripts/gold_agreement.py with values computed by hand."""
import unittest

from scripts.gold_agreement import agreement


class GoldAgreementTest(unittest.TestCase):
    def test_hand_computed_kappa(self):
        # 4 shared IDs, 3 agree. p_o = 0.75.
        # A: bearish, bearish, neutral, neutral   B: bearish, neutral, neutral, neutral
        # p_e = P(A=bear)P(B=bear) + P(A=neu)P(B=neu) = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa = 0.25/0.5 = 0.5
        a = {"1": "bearish", "2": "bearish", "3": "neutral", "4": "neutral", "only_a": "bullish"}
        b = {"1": "bearish", "2": "neutral", "3": "neutral", "4": "neutral", "only_b": "bullish"}
        r = agreement(a, b)
        self.assertEqual(r["shared_ids"], 4)
        self.assertAlmostEqual(r["agreement"], 0.75)
        self.assertAlmostEqual(r["cohen_kappa"], 0.5)
        self.assertEqual(r["confusion_rows_a_cols_b"]["bearish"]["neutral"], 1)

    def test_no_shared_ids_raises(self):
        with self.assertRaises(ValueError):
            agreement({"1": "bearish"}, {"2": "bearish"})


if __name__ == "__main__":
    unittest.main()
