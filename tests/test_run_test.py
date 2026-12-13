"""Exercise the manual scorer using only synthetic sources and predictions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evaluate.run_test import main, prediction_paths, run_test, unpaired_difference
from evaluate.test_sets import (
    CLUSTER, DEFAULT_RAW, GOLD, HEADLINES, PHRASEBANK, TEST300_IDS, load_test_set, load_test_texts,
)
from train.data import LABELS, sha256_file


class TestRunTest(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "results/test"
        self.ids = {name: [f"{name}-{i}" for i in range(3)] for name in ("T1", "T2", "T3")}
        self.write_rows(CLUSTER, [{"id": i, "split": "test"} for i in self.ids["T1"]])
        self.write_rows(DEFAULT_RAW[0], self.labeled("T1"))
        self.write_rows(DEFAULT_RAW[1], [])
        self.write(GOLD, "id,label\n" + "".join(f"{i},{label}\n" for i, label in zip(self.ids["T2"], LABELS)))
        self.write_rows(HEADLINES, [{"id": i, "title": "Fake title"} for i in self.ids["T2"]])
        self.write_rows(PHRASEBANK, self.labeled("T3"))
        self.options = {
            "root": self.root,
            "expected_hashes": {p: sha256_file(self.root / p) for p in
                                (CLUSTER, *DEFAULT_RAW, GOLD, HEADLINES, PHRASEBANK)},
            "expected_counts": {"T1": 3, "T2": 3},
        }

    def labeled(self, name):
        return [{"id": i, "text": "Fake text", "label": label} for i, label in zip(self.ids[name], LABELS)]

    def write(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    def write_rows(self, name, rows):
        self.write(name, "".join(json.dumps(row) + "\n" for row in rows))

    def predictions(self):
        paths = prediction_paths()
        self.assertEqual(len(paths), 75)
        for (_, _, name), path in paths.items():
            self.write_rows(path, [{"id": i, "probs": [int(j == k) for k in range(3)]}
                                   for j, i in enumerate(self.ids[name])])
        return paths

    def test_sources(self):
        for name, ids in self.ids.items():
            self.assertEqual({i: y for i, (_, y) in load_test_set(name, **self.options).items()},
                             dict(zip(ids, range(3))))
        self.write(HEADLINES, "not json\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_test_set("T2", **self.options)
        self.options["expected_counts"]["T1"] = 4
        with self.assertRaisesRegex(ValueError, "Wrong sample count"):
            load_test_set("T1", **self.options)

    def test_stage_a_uses_frozen_ids_and_text_without_gold_or_label_fields(self):
        (self.root / GOLD).unlink()
        self.write(TEST300_IDS, "id\n" + "\n".join(reversed(self.ids["T2"])) + "\n")
        for source, name in ((DEFAULT_RAW[0], "T1"), (PHRASEBANK, "T3")):
            self.write_rows(source, [{"id": i, "text": f"text {i}"} for i in self.ids[name]])
            self.options["expected_hashes"][source] = sha256_file(self.root / source)
        self.options["expected_hashes"][TEST300_IDS] = sha256_file(self.root / TEST300_IDS)
        self.options["expected_counts"]["T3"] = 3
        for name in ("T1", "T3"):
            expected = [(i, f"text {i}") for i in self.ids[name]]
            self.assertEqual(list(load_test_texts(name, **self.options).items()), expected)
        self.assertEqual(
            list(load_test_texts("T2", **self.options).items()),
            [(i, "Fake title") for i in reversed(self.ids["T2"])],
        )
        self.write(TEST300_IDS, "id\nforeign-id\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_test_texts("T2", **self.options)

    def test_guards(self):
        with patch("sys.argv", ["evaluate.run_test"]), patch("evaluate.run_test.run_test") as score_run:
            with self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
            score_run.assert_not_called()
        with self.assertRaisesRegex(ValueError, "--final-run"):
            run_test(**self.options)
        self.write("results/test/RUN_ONCE.json", "{}")
        with self.assertRaisesRegex(ValueError, "already started or completed"):
            run_test(final_run=True, **self.options)

    def test_preflight(self):
        paths = self.predictions()
        last = next(reversed(paths.values()))
        (self.root / last).unlink()
        with patch("evaluate.run_test.score") as score_one:
            with self.assertRaisesRegex(ValueError, last.as_posix()):
                run_test(final_run=True, **self.options)
            self.write_rows(last, [{"id": "wrong", "probs": [1, 0, 0]}])
            with self.assertRaisesRegex(ValueError, "3 missing, 1 extra"):
                run_test(final_run=True, **self.options)
            score_one.assert_not_called()
        self.assertEqual({p.name for p in self.output.iterdir()}, {key[0] for key in paths})

    def test_unpaired(self):
        result = unpaired_difference({"a": [1, 0, 0]}, {"a": 0}, {"b": [1, 0, 0]}, {"b": 1}, repetitions=10)
        self.assertEqual(result["difference_a_minus_b"], 1 / 3)
        self.assertEqual(result["bootstrap"]["ci95_percentile"], [1 / 3, 1 / 3])
        # Resampling two perfect predictions from different classes gives 1/3 or 2/3.
        # Independent draws have a nonzero difference interval even for identical inputs.
        preds = {"a": [1, 0, 0], "b": [0, 1, 0]}
        gold = {"a": 0, "b": 1}
        result = unpaired_difference(preds, gold, preds, gold)
        self.assertEqual(result["bootstrap"]["ci95_percentile"], [-1 / 3, 1 / 3])

    def test_full_run(self):
        paths = self.predictions()
        with patch("evaluate.run_test.run_metadata",
                   return_value={"commit": "fake", "working_tree_dirty": False, "libraries": {}}):
            run_test(final_run=True, **self.options)
        scores = json.loads((self.output / "test_scores.json").read_text(encoding="utf-8"))
        self.assertEqual(len(scores["scores"]), 75)
        self.assertTrue(all(row["macro_f1"] == 1.0 for row in scores["scores"]))
        self.assertEqual(len(scores["comparisons"]), 48)
        self.assertIn("E6 − E12 (T2)", (self.output / "test_results.md").read_text(encoding="utf-8"))
        marker = json.loads((self.output / "RUN_ONCE.json").read_text(encoding="utf-8"))
        self.assertEqual(marker["test_source_sha256"], self.options["expected_hashes"])
        self.assertEqual(marker["prediction_sha256"], {p.as_posix(): sha256_file(self.root / p) for p in paths.values()})
        self.assertFalse((self.output / ".scoring").exists())
