"""Tests for evaluate/robustness.py: seeded perturbations, report numbers, and a run on a tiny trained model."""
import unittest

import yaml

import json
import tempfile
from pathlib import Path

from evaluate.metrics import read_preds
from evaluate.robustness import (KINDS, add_typos, compare_drops, compare_runs, misspell, perturb, perturb_text,
                                 rng_for, robustness_report, run_rnn, swap_tickers, write_preds)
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

    def test_writes_per_id_predictions_without_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            robustness_report(self.case_sensitive_model, self.examples, kinds=("lower",), repetitions=5, preds_dir=tmp)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["preds_clean.jsonl", "preds_lower.jsonl"])
            lower = read_preds(Path(tmp) / "preds_lower.jsonl")
            self.assertEqual(set(lower), {i for i, _, _ in self.examples})
            self.assertEqual(lower["id0_0"], [0.0, 1.0, 0.0])                     # RISE lost -> neutral
            row = json.loads((Path(tmp) / "preds_clean.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(row), {"id", "probs"})


class CompareDropsTest(unittest.TestCase):
    """drop(B) - drop(A) on hand-made predictions where the answer is known."""

    def setUp(self):
        self.gold = {f"x{k}": k % 3 for k in range(30)}
        self.right = {i: [1.0 if c == y else 0.0 for c in range(3)] for i, y in self.gold.items()}
        # Wrong on the 10 bullish rows (predicts neutral there).
        self.hurt = {i: ([0.0, 1.0, 0.0] if y == 2 else p) for (i, y), p in zip(self.gold.items(), self.right.values())}

    def test_same_drop_gives_zero(self):
        r = compare_drops(self.right, self.hurt, self.right, self.hurt, self.gold, repetitions=50)
        self.assertEqual(r["difference_b_minus_a"], 0.0)
        self.assertEqual(r["bootstrap"]["ci95_percentile"], [0.0, 0.0])

    def test_model_that_drops_more_is_negative(self):
        r = compare_drops(self.right, self.right, self.right, self.hurt, self.gold, repetitions=200)
        self.assertEqual(r["drop_a"], 0.0)
        self.assertLess(r["drop_b"], 0)
        self.assertAlmostEqual(r["difference_b_minus_a"], r["drop_b"])
        self.assertLess(r["bootstrap"]["ci95_percentile"][1], 0)

    def test_id_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare_drops(self.right, self.right, self.right, {"x0": [1, 0, 0]}, self.gold)

    def write_model(self, root, name, seeds, pert):
        for s in seeds:
            write_preds(Path(root) / name / f"seed{s}" / "preds_clean.jsonl", self.right)
            write_preds(Path(root) / name / f"seed{s}" / "preds_typo.jsonl", pert)

    def test_compare_runs_pairs_seed_k_with_seed_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_model(tmp, "A", (1, 2, 3), self.right)
            self.write_model(tmp, "B", (1, 2, 3), self.hurt)
            r = compare_runs("A", "B", "typo", self.gold, preds_root=tmp, repetitions=100)
            self.assertEqual([(p["seed_a"], p["seed_b"]) for p in r["pairs"]], [(1, 1), (2, 2), (3, 3)])
            self.assertTrue(r["all_seeds_exclude_zero"])

    def test_single_run_model_pairs_with_every_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_model(tmp, "E5", (1, 2, 3), self.hurt)
            self.write_model(tmp, "E11", (1,), self.hurt)
            r = compare_runs("E5", "E11", "typo", self.gold, preds_root=tmp, repetitions=20)
            self.assertEqual([(p["seed_a"], p["seed_b"]) for p in r["pairs"]], [(1, 1), (2, 1), (3, 1)])
            self.assertFalse(r["all_seeds_exclude_zero"])                       # same drop -> CI [0, 0]

    def test_missing_predictions_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_model(tmp, "A", (1,), self.right)
            with self.assertRaises(FileNotFoundError):
                compare_runs("A", "B", "typo", self.gold, preds_root=tmp)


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
        first = run_rnn("E_test", [1], root=self.root, repetitions=20, preds_root=self.root / "rob")
        self.assertEqual(len(list((self.root / "rob" / "E_test" / "seed1").glob("preds_*.jsonl"))), 1 + len(KINDS))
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
