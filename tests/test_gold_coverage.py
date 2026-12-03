"""Checks for TV2's gold labels outside the round files and for second-annotator labels.

labeling/gold/tv2_missing120.csv  : TV2 hand labels for the test IDs no other gold file covers (gold).
labeling/second/tv2_on_group112.csv: TV2 hand labels on the IDs the group-approved file covers (not gold;
                                     used for agreement / kappa, decision 02/12).
"""
import csv
import unittest
from pathlib import Path

ASSIGNMENT = Path("labeling/assignment.csv")
GOLD_DIR = Path("labeling/gold")
MISSING = GOLD_DIR / "tv2_missing120.csv"
ROUND1 = GOLD_DIR / "tv2_round1.csv"
GROUP = GOLD_DIR / "group_approved_week4.csv"
SECOND = Path("labeling/second/tv2_on_group112.csv")
LABELS = {"bearish", "neutral", "bullish"}


def read(path):
    """Return (fieldnames, rows) of a CSV file."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def test_ids():
    """Return the set of the 300 test IDs in labeling/assignment.csv."""
    return {r["id"] for r in read(ASSIGNMENT)[1]}


class GoldCoverageTest(unittest.TestCase):
    def check_hand_file(self, path, count):
        fields, rows = read(path)
        self.assertEqual(fields, ["id", "label", "reason"])
        ids = [r["id"] for r in rows]
        self.assertEqual(len(ids), count)
        self.assertEqual(len(set(ids)), count, "duplicate IDs")
        self.assertTrue(set(ids) <= test_ids(), "IDs outside the 300 test IDs")
        for r in rows:
            self.assertIn(r["label"], LABELS)
            self.assertTrue(r["reason"].strip(), f"Empty reason for {r['id']}")
        return set(ids)

    def test_missing120_is_disjoint_gold(self):
        missing = self.check_hand_file(MISSING, 120)
        round1 = {r["id"] for r in read(ROUND1)[1]}
        self.assertFalse(missing & round1)
        second = {r["id"] for r in read(SECOND)[1]}
        self.assertFalse(missing & second)
        # The three TV2 files together cover all 300 test IDs exactly once.
        self.assertEqual(missing | round1 | second, test_ids())
        self.assertEqual(len(missing) + len(round1) + len(second), 300)

    def test_second_annotator_file(self):
        self.check_hand_file(SECOND, 112)

    @unittest.skipUnless(GROUP.is_file(), "group-approved gold file not merged yet (PR #25)")
    def test_gold_covers_300_once(self):
        group = {r["id"] for r in read(GROUP)[1]}
        self.assertEqual(group, {r["id"] for r in read(SECOND)[1]})
        gold = [MISSING, ROUND1]
        ids = [r["id"] for path in gold for r in read(path)[1]] + sorted(group)
        self.assertEqual(len(ids), 300)
        self.assertEqual(set(ids), test_ids())


if __name__ == "__main__":
    unittest.main()
