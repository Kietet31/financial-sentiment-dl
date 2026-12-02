"""Tests for train.data.apply_leak_manifest (E10 option A) on small synthetic files."""
import json
import tempfile
import unittest
from pathlib import Path

from train.data import apply_leak_manifest, sha256_file

TRAIN = [("t1", "Apple rises", 2), ("t2", "Oil falls", 0)]
VALID = [("v1", "Fed meets", 1), ("v2", "Gold drops", 0), ("v3", "Bank beats", 2)]


class LeakManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = {"train": list(TRAIN), "validation": list(VALID)}

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, donors=("v2",), evaluation=("v1", "v2", "v3"), split_sha="splitsha", name="m.json"):
        path = self.root / name
        path.write_text(json.dumps({
            "seed": 1, "train_add_validation_ids": list(donors),
            "validation_evaluation_ids": list(evaluation),
            "validation_exact_ids": list(donors), "validation_near_only_ids": ["v3"],
            "validation_exposed_ids": list(donors) + ["v3"], "n_exposed": len(donors) + 1,
            "input_sha256": {"split": split_sha, "pairs": "p", "clusters": "c"}}), encoding="utf-8")
        return path, sha256_file(path)

    def test_adds_donors_to_train_and_keeps_validation(self):
        path, sha = self.manifest()
        out = apply_leak_manifest(self.data, path, sha, "splitsha")
        self.assertEqual(out["train"], TRAIN + [("v2", "Gold drops", 0)])   # same text and label
        self.assertEqual(out["validation"], VALID)                         # full validation kept
        self.assertEqual(out["leak"], {"manifest_sha256": sha, "n_donors": 1, "n_exposed": 2})
        self.assertEqual(self.data["train"], TRAIN)                        # input not modified

    def test_refuses_wrong_hash_or_missing_hash(self):
        path, _ = self.manifest()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            apply_leak_manifest(self.data, path, "0" * 64, "splitsha")
        with self.assertRaisesRegex(ValueError, "No leak_manifest_sha256"):
            apply_leak_manifest(self.data, path, None, "splitsha")

    def test_refuses_other_split_bad_donors_or_partial_validation(self):
        cases = [(dict(split_sha="other"), "different split"),
                 (dict(donors=("t1",)), "validation IDs"),
                 (dict(donors=("v2", "v2")), "validation IDs"),
                 (dict(evaluation=("v1", "v2")), "full validation")]
        for i, (kwargs, message) in enumerate(cases):
            with self.subTest(message=message):
                path, sha = self.manifest(name=f"m{i}.json", **kwargs)
                with self.assertRaisesRegex(ValueError, message):
                    apply_leak_manifest(self.data, path, sha, "splitsha")


if __name__ == "__main__":
    unittest.main()
