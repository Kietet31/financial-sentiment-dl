"""Tests for scripts/predict_test_rnn.py on a tiny trained model and a FAKE test set (no real test data)."""
import json
import unittest

import yaml

from scripts.predict_test_rnn import check_validation, final_run
from tests import test_train_e2e                     # registers the tiny "mean_pool_test" model
from train.run import run_experiment


class PredictTestRnnTest(unittest.TestCase):
    def setUp(self):
        self.case = test_train_e2e.EndToEndTest("test_trains_and_writes_contract_files")
        self.case.setUp()                             # toy raw data + split in a temp folder
        self.root = self.case.root
        cfg = self.case.cfg
        (self.root / "configs").mkdir()
        (self.root / "configs" / "E_test.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run_experiment(cfg, root=self.root, results_dir=self.root / "results",
                       checkpoint_dir=self.root / "checkpoints", device="cpu")
        # A fake test set: invented IDs and texts, never the real ones.
        self.fake = {"T1": {"f1": ("Company rises today", 2), "f2": ("Company falls today", 0)},
                     "T2": {"g1": ("Company holds today", 1)}}

    def tearDown(self):
        self.case.tearDown()

    def fake_loader(self, labels_offset=0):
        def load(name, root="."):
            return {i: (t, (y + labels_offset) % 3) for i, (t, y) in self.fake[name].items()}
        return load

    def run_final(self, **kw):
        return final_run(root=self.root, experiments=("E_test",), seeds=(1,), test_sets=("T1", "T2"), **kw)

    def test_checkpoint_reproduces_validation_predictions(self):
        self.assertLess(check_validation("E_test", 1, root=self.root), 1e-6)

    def test_writes_predictions_and_provenance(self):
        records = self.run_final(load_test_set=self.fake_loader())
        out = self.root / "results/test/E_test/seed1"
        for name, ids in (("T1", {"f1", "f2"}), ("T2", {"g1"})):
            rows = [json.loads(l) for l in (out / f"preds_{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({r["id"] for r in rows}, ids)
            self.assertTrue(all(len(r["probs"]) == 3 and abs(sum(r["probs"]) - 1) < 1e-4 for r in rows))
        prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(prov["test_sets"], {"T1": 2, "T2": 1})
        self.assertEqual(len(prov["checkpoint_sha256"]), 64)
        self.assertEqual(records[0]["experiment"], "E_test")
        self.assertTrue((self.root / "results/test/tv2_predictions_run.json").is_file())

    def test_labels_are_never_used(self):
        self.run_final(load_test_set=self.fake_loader())
        first = (self.root / "results/test/E_test/seed1/preds_T1.jsonl").read_text(encoding="utf-8")
        for p in (self.root / "results/test").rglob("*"):
            if p.is_file():
                p.unlink()
        self.run_final(load_test_set=self.fake_loader(labels_offset=1))     # different labels, same texts
        self.assertEqual((self.root / "results/test/E_test/seed1/preds_T1.jsonl").read_text(encoding="utf-8"), first)

    def test_refuses_to_overwrite(self):
        self.run_final(load_test_set=self.fake_loader())
        with self.assertRaises(FileExistsError):
            self.run_final(load_test_set=self.fake_loader())


if __name__ == "__main__":
    unittest.main()
