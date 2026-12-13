"""Unit and packaging integrity tests for scripts/predict_test_tv3.py (never touches test labels)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from evaluate.test_sets import CLUSTER, EXPECTED_HASHES
from scripts.predict_test_tv3 import (
    EXPECTED_TV3_FILE_COUNT,
    SEEDS,
    TV3_EXPS,
    TV3_MATRIX,
    expected_tv3_matrix,
    package_and_checksum,
    verify_tv3_test_zip,
    write_preds_once,
)
from train.data import load_split

ROOT = Path(__file__).resolve().parents[1]


class PredictTestTv3Tests(unittest.TestCase):
    def test_expected_tv3_matrix_has_45_files_and_forbids_e8_t3(self):
        matrix = expected_tv3_matrix()
        self.assertEqual(len(matrix), EXPECTED_TV3_FILE_COUNT)
        self.assertEqual(len(matrix), 45)
        e8_sets = {name for exp, _seed, name in matrix if exp == "E8"}
        self.assertEqual(e8_sets, {"T1", "T2"})
        e11_seeds = {seed for exp, seed, _name in matrix if exp == "E11"}
        self.assertEqual(e11_seeds, {1})

    def test_write_preds_once_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preds_T1.jsonl"
            write_preds_once(path, {"a": [0.1, 0.7, 0.2]})
            self.assertTrue(path.is_file())
            with self.assertRaises(FileExistsError):
                write_preds_once(path, {"a": [0.2, 0.6, 0.2]})

    def test_package_and_verify_zip_end_to_end_synthetic(self):
        t1_ids = load_split(ROOT / CLUSTER, EXPECTED_HASHES[CLUSTER])["test"]
        with open(ROOT / "labeling" / "test300_ids.csv", encoding="utf-8", newline="") as f:
            t2_ids = [row["id"].strip() for row in csv.DictReader(f) if (row.get("id") or "").strip()]
        t3_ids = [f"pb_{i:04d}" for i in range(2264)]
        texts_by_set = {
            "T1": {i: f"txt {i}" for i in t1_ids},
            "T2": {i: f"txt {i}" for i in t2_ids},
            "T3": {i: f"txt {i}" for i in t3_ids},
        }
        phase_a = json.loads((ROOT / "results" / "week6_tv3_val_repro_manifest.json").read_text(encoding="utf-8"))
        phase_a_sha = {(e["experiment"], e["seed"]): e["checkpoint"]["sha256"] for e in phase_a["entries"]}

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "fsdl_test_preds"
            out_dir = stage / "results" / "test"
            for exp, seed, name in expected_tv3_matrix():
                preds = {i: [0.2, 0.5, 0.3] for i in texts_by_set[name]}
                write_preds_once(out_dir / exp / f"seed{seed}" / f"preds_{name}.jsonl", preds)

            for exp in TV3_EXPS:
                for seed in SEEDS:
                    prov = {
                        "experiment": exp,
                        "seed": seed,
                        "checkpoint_sha256": phase_a_sha[(exp, seed)],
                        "test_sets": {name: len(texts_by_set[name]) for name in TV3_MATRIX[exp]},
                        "prediction_commit": "0" * 40,
                        "written_at_utc": "2026-12-13T10:00:00+00:00",
                        "group_freeze": "synthetic unit test",
                    }
                    (out_dir / exp / f"seed{seed}" / "provenance.json").write_text(
                        json.dumps(prov), encoding="utf-8"
                    )
            (out_dir / "E11" / "seed1" / "provenance.json").write_text(
                json.dumps(
                    {
                        "experiment": "E11",
                        "seed": 1,
                        "model": "Qwen/Qwen2.5-7B-Instruct",
                        "prompt": "P2",
                        "test_sets": {name: len(texts_by_set[name]) for name in TV3_MATRIX["E11"]},
                        "prediction_commit": "0" * 40,
                        "written_at_utc": "2026-12-13T10:00:00+00:00",
                        "group_freeze": "synthetic unit test",
                    }
                ),
                encoding="utf-8",
            )

            zip_path = Path(tmp) / "tv3_test_preds.zip"
            pkg = package_and_checksum(out_dir, zip_path, texts_by_set=texts_by_set)
            self.assertEqual(pkg["file_count"], 45)
            self.assertEqual(pkg["provenance_count"], 16)

            verified = verify_tv3_test_zip(zip_path, root=ROOT)
            self.assertEqual(verified["status"], "PASS")
            self.assertEqual(verified["verified_files"], 45)
            self.assertEqual(verified["verified_provenance"], 16)

            # Reject if forbidden E8 T3 is created
            e8_t3 = out_dir / "E8" / "seed1" / "preds_T3.jsonl"
            write_preds_once(e8_t3, {"x": [0.3, 0.4, 0.3]})
            with self.assertRaises(AssertionError):
                package_and_checksum(out_dir, zip_path, texts_by_set=texts_by_set)
            e8_t3.unlink()

            # Reject if text field is injected
            t2_file = out_dir / "E5" / "seed1" / "preds_T2.jsonl"
            t2_file.write_text(json.dumps({"id": t2_ids[0], "probs": [0.2, 0.5, 0.3], "text": "leak"}) + "\n")
            with self.assertRaises(ValueError):
                package_and_checksum(out_dir, zip_path, texts_by_set=texts_by_set)

    def test_results_test_has_no_tv3_test_files_yet(self):
        self.assertFalse((ROOT / "results" / "test" / "TV3_SHA256SUMS").exists())
        for exp in (*TV3_EXPS, "E11"):
            self.assertFalse((ROOT / "results" / "test" / exp).exists())


if __name__ == "__main__":
    unittest.main()
