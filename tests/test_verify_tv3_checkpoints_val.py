"""Unit and safety tests for Week 6 Phase A validation-only checkpoint verification."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.verify_tv3_checkpoints_val import (
    MAX_PROB_DIFF_TOL,
    REQUIRED_SAME_CLASS_SHARE,
    SEEDS,
    TV3_EXPS,
    compare_validation_preds,
    inspect_checkpoint_archive,
)
from train.data import sha256_file

ROOT = Path(__file__).resolve().parents[1]


class VerifyTv3CheckpointsValTests(unittest.TestCase):
    def test_compare_validation_preds_thresholds(self):
        stored = {
            "id1": [0.1, 0.7, 0.2],
            "id2": [0.8, 0.1, 0.1],
            "id3": [0.2, 0.2, 0.6],
        }
        exact = {k: list(v) for k, v in stored.items()}
        res_ok = compare_validation_preds(exact, stored)
        self.assertTrue(res_ok["passed"])
        self.assertTrue(res_ok["id_set_match"])
        self.assertTrue(res_ok["id_order_match"])
        self.assertEqual(res_ok["max_prob_diff"], 0.0)
        self.assertEqual(res_ok["same_class_share"], REQUIRED_SAME_CLASS_SHARE)

        near = {
            "id1": [0.1005, 0.6995, 0.2],
            "id2": [0.8, 0.1, 0.1],
            "id3": [0.2, 0.2, 0.6],
        }
        res_near = compare_validation_preds(near, stored)
        self.assertTrue(res_near["passed"])
        self.assertLessEqual(res_near["max_prob_diff"], MAX_PROB_DIFF_TOL)

        too_far = {
            "id1": [0.102, 0.698, 0.2],
            "id2": [0.8, 0.1, 0.1],
            "id3": [0.2, 0.2, 0.6],
        }
        res_far = compare_validation_preds(too_far, stored)
        self.assertFalse(res_far["passed"])
        self.assertGreater(res_far["max_prob_diff"], MAX_PROB_DIFF_TOL)

        flipped = {
            "id1": [0.4998, 0.5002, 0.0],
            "id2": [0.8, 0.1, 0.1],
            "id3": [0.2, 0.2, 0.6],
        }
        stored_boundary = {
            "id1": [0.5002, 0.4998, 0.0],
            "id2": [0.8, 0.1, 0.1],
            "id3": [0.2, 0.2, 0.6],
        }
        res_flip = compare_validation_preds(flipped, stored_boundary)
        self.assertFalse(res_flip["passed"])
        self.assertLess(res_flip["same_class_share"], REQUIRED_SAME_CLASS_SHARE)
        self.assertEqual(res_flip["mismatch_count"], 1)

        reordered = {"id2": stored["id2"], "id1": stored["id1"], "id3": stored["id3"]}
        res_order = compare_validation_preds(reordered, stored)
        self.assertTrue(res_order["id_set_match"])
        self.assertFalse(res_order["id_order_match"])

        missing = {"id1": stored["id1"], "id2": stored["id2"]}
        res_missing = compare_validation_preds(missing, stored)
        self.assertFalse(res_missing["passed"])
        self.assertFalse(res_missing["id_set_match"])
        self.assertEqual(res_missing["missing_ids"], ["id3"])

    def test_inspect_checkpoint_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing = inspect_checkpoint_archive(tmp_dir / "missing.pt")
            self.assertFalse(missing["exists"])
            self.assertFalse(missing["zip_valid"])

            bad_file = tmp_dir / "bad.pt"
            bad_file.write_bytes(b"not a zip archive")
            bad_res = inspect_checkpoint_archive(bad_file)
            self.assertTrue(bad_res["exists"])
            self.assertFalse(bad_res["zip_magic_ok"])
            self.assertFalse(bad_res["zip_valid"])

            good_file = tmp_dir / "good.pt"
            with zipfile.ZipFile(good_file, "w") as zf:
                zf.writestr("archive/data.pkl", b"pickle-placeholder")
                zf.writestr("archive/data/0", b"1234")
            good_res = inspect_checkpoint_archive(good_file, compute_sha256=True)
            self.assertTrue(good_res["exists"])
            self.assertTrue(good_res["zip_magic_ok"])
            self.assertTrue(good_res["zip_valid"])
            self.assertTrue(good_res["has_data_pkl"])
            self.assertEqual(good_res["tensor_entries"], 1)
            self.assertIsNotNone(good_res["sha256"])

    def test_validation_only_safety_guard(self):
        script_text = (ROOT / "scripts" / "verify_tv3_checkpoints_val.py").read_text(encoding="utf-8")
        nb_text = (ROOT / "notebooks" / "week6_tv3_checkpoint_check.ipynb").read_text(encoding="utf-8")
        for forbidden in ("gold_final", "load_test_set", "preds_T1"):
            self.assertNotIn(forbidden, script_text)
            self.assertNotIn(forbidden, nb_text)

    def test_integrated_week6_checkpoint_audit_manifest(self):
        manifest_path = ROOT / "results" / "week6_tv3_checkpoint_audit.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["split"], "validation")
        self.assertEqual(manifest["summary"]["total_checkpoints"], len(TV3_EXPS) * len(SEEDS))
        self.assertEqual(manifest["summary"]["checkpoint_readability_passed"], 15)
        self.assertEqual(manifest["summary"]["validation_artifacts_verified"], 15)
        seen = set()
        for entry in manifest["entries"]:
            seen.add((entry["experiment"], entry["seed"]))
            self.assertTrue(entry["checkpoint"]["zip_valid"])
            self.assertEqual(entry["stored_validation"]["n_validation"], 1791)
            self.assertTrue(entry["stored_validation"]["macro_f1_matches_run"])
            self.assertTrue(entry["stored_validation"]["id_order_matches_split"])
            self.assertFalse(entry["stored_validation"]["working_tree_dirty"])
            self.assertEqual(entry["stored_validation"]["gpu"], "Tesla T4")
            self.assertNotIn("text", json.dumps(entry))
        self.assertEqual(len(seen), 15)

    def test_integrated_week6_val_repro_manifest(self):
        manifest_path = ROOT / "results" / "week6_tv3_val_repro_manifest.json"
        self.assertTrue(manifest_path.exists())
        raw_text = manifest_path.read_text(encoding="utf-8")
        lower_text = raw_text.lower()
        for forbidden in ("gold_final", "preds_t1", "preds_t2", "preds_t3", "headline"):
            self.assertNotIn(forbidden, lower_text)
        manifest = json.loads(raw_text)
        self.assertEqual(manifest["split"], "validation")
        self.assertEqual(manifest["mode"], "run-inference")
        summary = manifest["summary"]
        self.assertTrue(summary["all_passed"])
        self.assertEqual(summary["inference_reproducibility_status"], "PASS")
        self.assertEqual(summary["total_checkpoints"], len(TV3_EXPS) * len(SEEDS))
        self.assertEqual(summary["checkpoint_readability_passed"], 15)
        self.assertEqual(summary["validation_artifacts_verified"], 15)
        self.assertEqual(summary["inference_reproducibility_passed"], 15)
        seen = set()
        for entry in manifest["entries"]:
            seen.add((entry["experiment"], entry["seed"]))
            self.assertEqual(entry["status"], "PASS")
            ckpt = entry["checkpoint"]
            self.assertTrue(ckpt["zip_valid"])
            self.assertEqual(len(ckpt["sha256"]), 64)
            stored = entry["stored_validation"]
            self.assertEqual(stored["preds_sha256"], sha256_file(ROOT / stored["preds_path"]))
            repro = entry["reproduction"]
            self.assertTrue(repro["passed"])
            self.assertTrue(repro["id_set_match"])
            self.assertTrue(repro["id_order_match"])
            self.assertLessEqual(repro["max_prob_diff"], MAX_PROB_DIFF_TOL)
            self.assertEqual(repro["same_class_share"], REQUIRED_SAME_CLASS_SHARE)
            self.assertEqual(repro["mismatch_count"], 0)
            self.assertEqual(repro["reproduced_val_macro_f1"], stored["recomputed_val_macro_f1"])
        self.assertEqual(len(seen), 15)


if __name__ == "__main__":
    unittest.main()
