"""Tests for scripts/make_submission.py (name rule and the never-share filter)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_submission as ms  # noqa: E402


class ZipNameTest(unittest.TestCase):
    def test_follows_course_example(self):
        self.assertEqual(
            ms.zip_name(3, "Phân loại bệnh lá cây", "Nguyễn Văn A", "3124123456"),
            "Nhom03_PhanLoaiBenhLaCay_NguyenVanA_3124123456.zip",
        )

    def test_d_with_stroke(self):
        self.assertEqual(ms.ascii_word("Đinh Thiên Ân"), "DinhThienAn")

    def test_bad_student_id(self):
        with self.assertRaises(ValueError):
            ms.zip_name(1, "x", "y", "abc")

    def test_empty_title(self):
        with self.assertRaises(ValueError):
            ms.zip_name(1, "!!!", "Nguyen A", "3124123456")


class SelectFilesTest(unittest.TestCase):
    def test_refuses_secrets_data_and_weights(self):
        tracked = [
            "README.md",
            "results/E2/seed1/run.json",
            "data/splits/cluster_split.jsonl",
            ".env",
            "data/raw/headlines_2026/headlines.jsonl",
            "checkpoints/E2/seed1/best.pt",
            "inference/model.onnx",
            "CLAUDE.local.md",
            ".claude/settings.json",
        ]
        kept, refused = ms.select_files(tracked)
        self.assertEqual(
            kept, ["README.md", "results/E2/seed1/run.json", "data/splits/cluster_split.jsonl"]
        )
        self.assertEqual(len(refused), 6)

    def test_windows_separators(self):
        self.assertTrue(ms.is_forbidden("data\\raw\\x.jsonl"))


if __name__ == "__main__":
    unittest.main()
