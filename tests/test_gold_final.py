"""Lock check for the final 2026 test gold labels (decision 04/12/2026).

labeling/gold_final.csv must keep the SHA-256 recorded at the lock: any edit fails this test. It must also
equal the documented recipe: TV2 round 1 + TV2 missing120 + group-approved labels, with the 34 adjudicated
IDs replaced by labeling/adjudication.csv.
"""
import csv
import hashlib
import unittest
from pathlib import Path

LOCKED_SHA256 = "637c98279cd30ff88acf2d2d19eadf543e5ca98ac3b01c987156f4901a3b3510"
FINAL = Path("labeling/gold_final.csv")
ADJUDICATION = Path("labeling/adjudication.csv")
LABELS = {"bearish", "neutral", "bullish"}


def labels(path, column="label"):
    """Return {id: label} from a CSV with an id column and the given label column."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return {r["id"]: r[column] for r in csv.DictReader(stream)}


class GoldFinalTest(unittest.TestCase):
    def test_file_is_unchanged_since_lock(self):
        self.assertEqual(hashlib.sha256(FINAL.read_bytes()).hexdigest(), LOCKED_SHA256,
                         "labeling/gold_final.csv changed after the 04/12 lock")

    def test_covers_the_300_test_ids_in_assignment_order(self):
        with open("labeling/assignment.csv", encoding="utf-8-sig", newline="") as stream:
            order = list(dict.fromkeys(r["id"] for r in csv.DictReader(stream)))
        with open(FINAL, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["id"] for r in rows], order)
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(r["label"] in LABELS for r in rows))

    def test_matches_the_documented_recipe(self):
        gold = {**labels("labeling/gold/tv2_round1.csv"), **labels("labeling/gold/tv2_missing120.csv"),
                **labels("labeling/gold/group_approved_week4.csv")}
        adjudicated = labels(ADJUDICATION, "final_label")
        self.assertEqual(len(adjudicated), 34)
        self.assertTrue(set(adjudicated) <= set(labels("labeling/gold/group_approved_week4.csv")))
        gold.update(adjudicated)
        self.assertEqual(labels(FINAL), gold)

    def test_adjudication_rows_have_reasons(self):
        with open(ADJUDICATION, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(r["final_label"] in LABELS and r["reason"].strip() for r in rows))


if __name__ == "__main__":
    unittest.main()
