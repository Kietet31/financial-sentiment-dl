"""Tests for evaluate/robustness.py: seeded perturbations, report numbers, and a run on a tiny trained model."""
import unittest

import yaml

from evaluate.robustness import (KINDS, add_typos, misspell, perturb, perturb_text, rng_for,
                                 robustness_report, run_rnn, swap_tickers)
from models.tokenizer import LARGE_CAPS
from tests import test_train_e2e                     # registers the tiny "mean_pool_test" model
from train.run import run_experiment

TEXT = "Shares of Apple surged after strong quarterly earnings, see https://x.co/abc and $AAPL"


class PerturbationTest(unittest.TestCase):
    def test_same_seed_same_output_and_other_seed_differs(self):
        texts = {f"id{i}": TEXT for i in range(20)}
        for kind in KINDS:
            self.assertEqual(perturb(texts, kind, 1), perturb(texts, kind, 1))
        self.assertNotEqual(perturb(texts, "typo", 1), perturb(texts, "typo", 2))

    def test_result_does_not_depend_on_order_of_data(self):
        a = {"x": TEXT, "y": TEXT + " again"}
        b = {"y": a["y"], "x": a["x"]}
        for kind in KINDS:
            self.assertEqual(perturb(a, kind, 3)["x"], perturb(b, kind, 3)["x"])

    def test_typo_rate_zero_changes_nothing(self):
        self.assertEqual(add_typos(TEXT, rng_for(1, "typo", "a"), rate=0.0), TEXT)

    def test_typo_keeps_urls_tickers_acronyms_and_short_words(self):
        text = "The CEO of $TSLA saw www.example.com/up and https://a.b/c go up on the day"
        for seed in range(30):
            out = add_typos(text, rng_for(seed, "typo", "a"), rate=1.0)
            for kept in ("CEO", "$TSLA", "www.example.com/up", "https://a.b/c", "The", "saw", "and", "the", "day"):
                self.assertIn(kept, out)

    def test_misspell_keeps_first_and_last_letter_and_changes_length_by_at_most_one(self):
        for seed in range(200):
            for word in ("surged", "gain", "earnings"):
                new = misspell(word, rng_for(seed, "typo", word))
                self.assertEqual((new[0], new[-1]), (word[0], word[-1]))
                self.assertLessEqual(abs(len(new) - len(word)), 1)

    def test_typo_changes_some_words_at_default_rate(self):
        texts = {f"id{i}": TEXT for i in range(50)}
        self.assertTrue(any(v != TEXT for v in perturb(texts, "typo", 1).values()))

    def test_ticker_swap_replaces_every_symbol_consistently(self):
        out = swap_tickers("$AAPL beats while TSLA falls; AAPL up", rng_for(1, "ticker", "a"))
        self.assertNotIn("AAPL", out)
        self.assertNotIn("TSLA", out)
        words = out.replace(";", " ").split()
        new_dollar = words[0][1:]
        self.assertIn(new_dollar, LARGE_CAPS)
        self.assertEqual(words[-2], new_dollar)           # "$AAPL" and bare "AAPL" get the same new symbol
        self.assertIn(words[words.index("while") + 1], LARGE_CAPS)

    def test_ticker_swap_leaves_acronyms_and_plain_text_alone(self):
        text = "AI and IT firms in the US: CEO says GDP is up ON ALL fronts"
        self.assertEqual(swap_tickers(text, rng_for(1, "ticker", "a")), text)

    def test_case_perturbations(self):
        self.assertEqual(perturb_text("Shares RISE", "upper", rng_for(1, "upper", "a")), "SHARES RISE")
        self.assertEqual(perturb_text("Shares RISE", "lower", rng_for(1, "lower", "a")), "shares rise")

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            perturb_text("x", "emoji", rng_for(1, "emoji", "a"))


class ReportTest(unittest.TestCase):
    def setUp(self):
        rows = [("Shares RISE", 2), ("Shares fall", 0), ("Shares flat", 1)]
        self.examples = [(f"id{k}_{j}", t, y) for k, (t, y) in enumerate(rows) for j in range(10)]

    @staticmethod
    def one_hot(c):
        return [1.0 if k == c else 0.0 for k in range(3)]

    def case_sensitive_model(self, texts):
        """Bullish only for the exact upper-case word RISE; bearish for 'fall' in any case; else neutral."""
        return {i: self.one_hot(2 if "RISE" in t else 0 if "fall" in t.lower() else 1) for i, t in texts.items()}

    def test_case_insensitive_change_has_zero_drop_and_no_flips(self):
        report = robustness_report(lambda texts: self.case_sensitive_model(texts), self.examples,
                                   kinds=("upper", "ticker"), repetitions=50)
        for kind in ("upper", "ticker"):
            r = report["kinds"][kind]
            self.assertEqual(r["stats"]["difference_b_minus_a"], 0.0)
            self.assertEqual(r["share_prediction_changed"], 0.0)
        self.assertEqual(report["kinds"]["ticker"]["share_text_changed"], 0.0)   # no tickers in the toy text
        self.assertEqual(report["kinds"]["upper"]["share_text_changed"], 1.0)    # every toy headline has lower-case letters

    def test_case_sensitive_model_drops_under_lower(self):
        report = robustness_report(self.case_sensitive_model, self.examples, kinds=("lower",), repetitions=50)
        r = report["kinds"]["lower"]
        self.assertLess(r["stats"]["difference_b_minus_a"], 0)
        self.assertAlmostEqual(r["share_prediction_changed"], 10 / 30, places=3)         # the 10 RISE rows lose their label
        self.assertEqual(report["n"], 30)
        self.assertEqual(report["clean_macro_f1"], 1.0)                          # the toy model is perfect on clean text


class RunRnnTest(unittest.TestCase):
    """End to end on the tiny model from test_train_e2e: validation only, real checkpoint, fake data."""

    def setUp(self):
        self.case = test_train_e2e.EndToEndTest("test_trains_and_writes_contract_files")
        self.case.setUp()
        self.root = self.case.root
        (self.root / "configs").mkdir()
        (self.root / "configs" / "E_test.yaml").write_text(yaml.safe_dump(self.case.cfg), encoding="utf-8")
        run_experiment(self.case.cfg, root=self.root, results_dir=self.root / "results",
                       checkpoint_dir=self.root / "checkpoints", device="cpu")

    def tearDown(self):
        self.case.tearDown()

    def test_report_has_every_kind_and_is_repeatable(self):
        first = run_rnn("E_test", [1], root=self.root, repetitions=20)
        again = run_rnn("E_test", [1], root=self.root, repetitions=20)
        self.assertEqual(first, again)
        report = first["seeds"]["1"]
        self.assertEqual(set(report["kinds"]), set(KINDS))
        self.assertEqual(first["split"], "validation")
        self.assertGreater(report["n"], 0)
        # The tokenizer lowercases and maps tickers to <ticker>, so swapping tickers cannot change a prediction.
        self.assertEqual(report["kinds"]["ticker"]["share_prediction_changed"], 0.0)


if __name__ == "__main__":
    unittest.main()
