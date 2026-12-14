"""Tests for scripts/build_report.py: formulas survive Markdown, every chapter file exists."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import markdown  # noqa: E402

import build_report as br  # noqa: E402


class MathProtectionTest(unittest.TestCase):
    def roundtrip(self, text):
        safe, spans = br.protect_math(text)
        body = markdown.markdown(safe, extensions=["tables"])
        return br.restore_math(body, spans)

    def test_underscores_and_stars_inside_formula_are_kept(self):
        out = self.roundtrip(r"Giá trị $x_{i}^* + y_j$ và $$a_1 * b_2$$ xong")
        self.assertIn(r"$x_{i}^* + y_j$", out)
        self.assertIn(r"$$a_1 * b_2$$", out)
        self.assertNotIn("<em>", out)

    def test_less_than_in_formula_is_escaped(self):
        self.assertIn("$a &lt; b$", self.roundtrip("so sánh $a < b$ nhé"))

    def test_money_like_text_without_closing_dollar_is_untouched(self):
        self.assertIn("giá $AAPL tăng", self.roundtrip("giá $AAPL tăng"))


class ChaptersTest(unittest.TestCase):
    def test_all_chapter_files_exist(self):
        for c in br.CHAPTERS:
            self.assertTrue((br.ROOT / "report" / c).exists(), c)


class CoverTest(unittest.TestCase):
    def test_final_cover_is_default_and_note_is_escaped(self):
        html = br.cover("3", "A · B", note="chờ <test>")
        self.assertIn("CUỐI KỲ", html)
        self.assertIn("chờ &lt;test&gt;", html)

    def test_midterm_cover_still_available(self):
        self.assertIn("GIỮA KỲ", br.cover("3", "A", stage="midterm"))


if __name__ == "__main__":
    unittest.main()
