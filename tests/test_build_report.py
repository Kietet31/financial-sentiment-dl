"""Tests for scripts/build_report.py: formulas survive Markdown, every chapter file exists."""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import markdown  # noqa: E402

import build_report as br  # noqa: E402


class LinkRewriteTest(unittest.TestCase):
    def test_repo_file_link_shows_path_and_chapter_link_becomes_text(self):
        base = br.ROOT / "report"
        page = ('<a href="../data/splits/summary.json">Thống kê split</a> · '
                '<a href="ch4_results.md#48-kết-quả">Mục 4.8</a> · '
                '<a href="https://example.org/x">web</a> · <a href="#sec3">mục</a>')
        out = br.rewrite_links(page, base)
        self.assertIn("Thống kê split (<code>data/splits/summary.json</code>)", out)
        self.assertIn(" Mục 4.8 ", out)
        self.assertNotIn("ch4_results.md", out)
        self.assertIn('<a href="https://example.org/x">web</a>', out)
        self.assertIn('<a href="#sec3">mục</a>', out)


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


class ContentsTest(unittest.TestCase):
    def test_headings_get_ids_and_pages(self):
        body, headings = br.number_headings("<h1>A</h1><p>x</p><h2>B <code>E5</code></h2><h3>C</h3>")
        self.assertEqual(headings, [("sec0", 1, "A"), ("sec1", 2, "B <code>E5</code>")])
        self.assertIn('<h2 id="sec1">', body)
        toc = br.contents(headings, {"sec1": 7})
        self.assertIn('href="#sec1"><span>B <code>E5</code></span><i></i><b>7</b>', toc)


class ReferencesTest(unittest.TestCase):
    def test_references_and_citations_match(self):
        read = lambda name: (br.ROOT / "report" / name).read_text(encoding="utf-8")  # noqa: E731
        listed = set(re.findall(r"^- (?:(Qwen) Team|([^\W\d_]+),).*?\((\d{4})\)", read("tai_lieu_tham_khao.md"), re.M))
        listed = {(a or b, year) for a, b, year in listed}
        text = "\n".join(read(c) for c in br.CHAPTERS if c != "tai_lieu_tham_khao.md")
        name = r"([A-Z][A-Za-z]+)(?: Team| và cộng sự| và [A-Z][A-Za-z]+)?(?:, | \()((?:19|20)\d{2})\b"
        self.assertEqual(listed, set(re.findall(name, text)))


class CoverTest(unittest.TestCase):
    def test_final_cover_is_default_and_note_is_escaped(self):
        html = br.cover("3", "A · B", note="chờ <test>")
        self.assertIn("CUỐI KỲ", html)
        self.assertIn("chờ &lt;test&gt;", html)

    def test_midterm_cover_still_available(self):
        self.assertIn("GIỮA KỲ", br.cover("3", "A", stage="midterm"))


if __name__ == "__main__":
    unittest.main()
