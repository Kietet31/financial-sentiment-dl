"""Merge the report chapters (report/*.md) into one HTML file and, if Edge or Chrome is found, a PDF.

Usage:
    python scripts/build_report.py --out submission/build --group 3 --members "Tên 1 · Tên 2 · Tên 3"

Images are embedded, so the HTML is a single file. Formulas ($...$ and $$...$$) are rendered by
MathJax loaded from a CDN, so building the PDF needs internet access. Order of chapters is CHAPTERS.
The table of contents follows the abstract. The PDF is printed twice: the first pass finds the page of each heading.
"""

from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = [
    "tom_tat.md",
    "ch1_intro.md",
    "ch2_rnn_cnn.md",
    "ch2_transformer.md",
    "ch3_data.md",
    "ch4_results.md",
    "ch5_conclusion.md",
    "tai_lieu_tham_khao.md",
    "phu_luc.md",
]
MATH = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$)", re.S)
HEADING = re.compile(r"<h([12])>(.*?)</h\1>", re.S)
IMG = re.compile(r'src="([^"]+\.png)"')
LINK = re.compile(r'<a href="([^"]*)">(.*?)</a>', re.S)

CSS = """
@page{size:A4;margin:2cm 2cm 2cm 2.5cm;@bottom-center{content:counter(page);font:11pt "Times New Roman",serif}}
@page:first{@bottom-center{content:none}}
body{font-family:"Times New Roman",serif;font-size:12pt;line-height:1.45;max-width:17cm;margin:auto;color:#111}
@media screen{body{padding:1cm}}
h1{font-size:18pt;margin-top:1.2em;page-break-before:always}
h1:first-of-type{page-break-before:auto}
h2{font-size:14pt} h3{font-size:12.5pt} h1,h2,h3{break-after:avoid}
table{border-collapse:collapse;margin:.6em 0;font-size:9.5pt;width:100%;page-break-inside:auto}
th,td{border:1px solid #888;padding:3px 5px;vertical-align:top} td code,th code{overflow-wrap:anywhere} th{background:#eee}
tr{page-break-inside:avoid}
blockquote{border-left:3px solid #aaa;margin:.6em 0;padding:.1em .8em;color:#444;background:#f6f6f6}
code{font-family:Consolas,monospace;font-size:9.5pt} pre{background:#f3f3f3;padding:6px;white-space:pre-wrap;overflow-wrap:anywhere}
p:has(>img){break-after:avoid}
img{max-width:100%} .toc a{display:flex;align-items:baseline;gap:6px;color:inherit;text-decoration:none;margin:.18em 0}
.toc a.l1{font-weight:bold;margin-top:.55em} .toc a.l2{padding-left:1.2em}
.toc i{flex:1;border-bottom:1px dotted #777} .toc b{font-weight:inherit;min-width:1.5em;text-align:right}
h1+ul{font-size:11pt}
.cover{text-align:center;margin-top:5cm;page-break-after:always}
"""


def protect_math(text: str) -> tuple[str, list[str]]:
    """Swap formulas for placeholders so Markdown does not mangle `_`, `\\` or `*` inside them."""
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"MATHSPAN{len(spans) - 1}END"

    return MATH.sub(keep, text), spans


def restore_math(text: str, spans: list[str]) -> str:
    for i, s in enumerate(spans):
        text = text.replace(f"MATHSPAN{i}END", html.escape(s, quote=False))
    return text


def embed_images(page: str, base: Path) -> str:
    def sub(m: re.Match) -> str:
        path = (base / m.group(1)).resolve()
        if not path.exists():
            return m.group(0)
        data = base64.b64encode(path.read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    return IMG.sub(sub, page)


def rewrite_links(page: str, base: Path) -> str:
    """Make relative links readable in a PDF: a repo file keeps its text plus its path from the
    repo root in <code>; a link to another chapter becomes plain text. Web and #anchor links stay."""

    def sub(m: re.Match) -> str:
        href, text = m.group(1), m.group(2)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return m.group(0)
        target = (base / href.split("#")[0]).resolve()
        if target.suffix == ".md" and target.parent == base.resolve():
            return text
        try:
            rel = target.relative_to(ROOT).as_posix()
        except ValueError:
            return text
        return f"{text} (<code>{html.escape(rel)}</code>)"

    return LINK.sub(sub, page)


def render_chapter(path: Path) -> str:
    text, spans = protect_math(path.read_text(encoding="utf-8"))
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    return rewrite_links(embed_images(restore_math(body, spans), path.parent), path.parent)


STAGES = {
    # stage: (cover title, HTML title, output file stem)
    "final": ("BÁO CÁO CUỐI KỲ — HỌC SÂU", "Báo cáo cuối kỳ", "BaoCao_cuoiky"),
    "midterm": ("BÁO CÁO GIỮA KỲ — HỌC SÂU", "Báo cáo giữa kỳ", "BaoCao_giuaky"),
}


def cover(group: str, members: str, stage: str = "final", note: str = "") -> str:
    """Cover page HTML for `stage` ("final" or "midterm"); `note` is a status line under the names."""
    title = STAGES[stage][0]
    return (
        f'<div class="cover"><h1 style="page-break-before:auto">{title}</h1>'
        "<h2>Phân tích cảm xúc tiêu đề tin tài chính có kiểm soát rò rỉ dữ liệu</h2>"
        f"<p>Nhóm {html.escape(group)}</p><p>{html.escape(members)}</p>"
        + (f"<p>{html.escape(note)}</p>" if note else "")
        + "</div>"
    )


def number_headings(body: str) -> tuple[str, list[tuple[str, int, str]]]:
    """Give every h1/h2 an id. Return (new HTML, [(id, level, heading HTML), ...]) in reading order."""
    found: list[tuple[str, int, str]] = []

    def tag(m: re.Match) -> str:
        found.append((f"sec{len(found)}", int(m.group(1)), m.group(2)))
        return f'<h{m.group(1)} id="{found[-1][0]}">{m.group(2)}</h{m.group(1)}>'

    return HEADING.sub(tag, body), found


def contents(headings: list[tuple[str, int, str]], pages: dict[str, int]) -> str:
    """Table of contents; a heading without a known page gets an empty number."""
    rows = "".join(f'<a class="l{level}" href="#{i}"><span>{text}</span><i></i><b>{pages.get(i, "")}</b></a>'
                   for i, level, text in headings)
    return f'<h1>Mục lục</h1><nav class="toc">{rows}</nav>'


def heading_pages(pdf: Path) -> dict[str, int]:
    """Return {heading id: page number} from the link targets the browser stores in the PDF."""
    reader = PdfReader(pdf)
    return {name.lstrip("/"): reader.get_destination_page_number(dest) + 1
            for name, dest in reader.named_destinations.items()}


def build_html(group: str, members: str, stage: str = "final", note: str = "",
               pages: dict[str, int] | None = None) -> str:
    """Whole report as one HTML string: cover, abstract, table of contents, then the chapters in CHAPTERS."""
    first, *rest = (render_chapter(ROOT / "report" / c) for c in CHAPTERS)
    body, headings = number_headings("".join(rest))
    parts = [cover(group, members, stage, note), first, contents(headings, pages or {}), body]
    return (
        f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>{STAGES[stage][1]}</title>'
        f"<style>{CSS}</style>"
        "<script>window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']]}}</script>"
        '<script async src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>'
        f"</head><body>{''.join(parts)}</body></html>"
    )


def find_browser() -> str | None:
    for name in ("msedge", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if Path(p).exists():
            return p
    return None


def print_pdf(browser: str, html_path: Path, pdf: Path) -> None:
    """Print one HTML file to PDF with headless Edge or Chrome."""
    subprocess.run(
        [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
         "--virtual-time-budget=30000", f"--print-to-pdf={pdf}", html_path.as_uri()],
        check=True, capture_output=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("submission/build"))
    ap.add_argument("--group", default="[số nhóm]")
    ap.add_argument("--members", default="[Họ tên các thành viên]", help="names shown on the cover")
    ap.add_argument("--stage", choices=sorted(STAGES), default="final")
    ap.add_argument("--note", default="", help="status line on the cover, e.g. a date or 'chờ kết quả test'")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    html_path = (a.out / f"{STAGES[a.stage][2]}.html").resolve()
    html_path.write_text(build_html(a.group, a.members, a.stage, a.note), encoding="utf-8")
    print(f"wrote {html_path}")
    browser = None if a.no_pdf else find_browser()
    if browser:
        pdf = html_path.with_suffix(".pdf")
        print_pdf(browser, html_path, pdf)
        pages = heading_pages(pdf)
        html_path.write_text(build_html(a.group, a.members, a.stage, a.note, pages), encoding="utf-8")
        print_pdf(browser, html_path, pdf)
        if not pages or heading_pages(pdf) != pages:
            raise RuntimeError("Page numbers in the table of contents do not match the final PDF")
        print(f"wrote {pdf}")
    elif not a.no_pdf:
        print("no Edge/Chrome found: open the HTML and print to PDF")


if __name__ == "__main__":
    main()
