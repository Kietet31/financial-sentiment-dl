"""Build an Excel training log from every `run.json` under `results/`.

Usage:
    python scripts/build_training_log_xlsx.py --results results --out results/training_log.xlsx

Sheets:
    Summary  — one row per experiment folder: runs, mean/std validation Macro-F1, mean minutes
               (Excel formulas over the Runs sheet), plus a bar chart of mean Macro-F1.
    Runs     — one row per run (same fields as `results/training_log.md`).
    Epochs   — one row per run and epoch: train loss, val loss, val Macro-F1, seconds.
    About    — how the file was made and what it does not contain.
Validation numbers and provenance only: no text, no test labels, no test scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_runs import find_runs  # noqa: E402

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="305496")

RUN_COLS = ["group", "run", "experiment", "seed", "commit", "clean_tree", "device",
            "started_utc", "minutes", "epochs_run", "best_epoch", "val_macro_f1"]
EPOCH_COLS = ["run", "epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"]


def group_of(rel: str) -> str:
    """Experiment folder of a run: `gpu/E2/seed1` -> `gpu/E2`, `E0/seed1` -> `E0`."""
    parts = rel.split("/")
    return "/".join(parts[:-1]) if parts[-1].startswith("seed") else rel


def run_row(run: dict, rel: str) -> list:
    """One Runs-sheet row (typed values, not strings) from a `run.json` dict."""
    hist = run.get("history") or []
    dirty = run.get("working_tree_dirty")
    secs = run.get("elapsed_seconds")
    return [
        group_of(rel), rel, (run.get("config") or {}).get("experiment", ""), run.get("seed"),
        (run.get("commit") or "")[:7],
        None if dirty is None else ("no" if dirty else "yes"),
        run.get("gpu") or "CPU",
        (run.get("started_at_utc") or "")[:16].replace("T", " "),
        None if secs is None else round(secs / 60, 2),
        len(hist) or None, run.get("best_epoch"), run.get("val_macro_f1"),
    ]


def epoch_rows(run: dict, rel: str) -> list[list]:
    """Epochs-sheet rows for one run (empty when the run has no history)."""
    return [[rel, h.get("epoch"), h.get("train_loss"), h.get("val_loss"),
             h.get("val_macro_f1"), h.get("seconds")] for h in run.get("history") or []]


def write_table(ws, cols: list[str], rows: list[list], formats: dict[str, str]) -> None:
    """Write a header + rows, style the header, set number formats and widths, freeze row 1."""
    ws.append(cols)
    for c in ws[1]:
        c.font, c.fill, c.alignment = BOLD, HEAD_FILL, Alignment(horizontal="center")
    for r in rows:
        ws.append(r)
    for i, name in enumerate(cols, 1):
        letter = get_column_letter(i)
        values = [r[i - 1] for r in rows if r[i - 1] is not None and not str(r[i - 1]).startswith("=")]
        width = max([len(name)] + [len(f"{v:.4f}" if isinstance(v, float) else str(v)) for v in values])
        ws.column_dimensions[letter].width = min(width + 2, 40)
        for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
            row[0].font = FONT
            if name in formats:
                row[0].number_format = formats[name]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_summary(ws, groups: list[str], n_runs: int) -> None:
    """Summary sheet: per-group formulas over the Runs sheet, and a bar chart."""
    cols = ["group", "runs", "mean_val_macro_f1", "std_val_macro_f1", "mean_minutes"]
    last = n_runs + 1
    g = f"Runs!$A$2:$A${last}"
    f1 = f"Runs!$L$2:$L${last}"
    mins = f"Runs!$I$2:$I${last}"
    rows = []
    for i, grp in enumerate(groups, start=2):
        rows.append([
            grp,
            f"=COUNTIF({g},A{i})",
            f"=AVERAGEIF({g},A{i},{f1})",
            f"=IF(B{i}>1,SQRT(SUMPRODUCT(({g}=A{i})*({f1}-C{i})^2)/(B{i}-1)),\"\")",
            f"=AVERAGEIF({g},A{i},{mins})",
        ])
    write_table(ws, cols, rows, {"mean_val_macro_f1": "0.0000", "std_val_macro_f1": "0.0000",
                                 "mean_minutes": "0.0"})
    ws.column_dimensions["A"].width = 24
    for col in "BCDE":
        ws.column_dimensions[col].width = 20
    note = len(groups) + 3
    ws.cell(note, 1, "std = sample standard deviation across seeds (n−1). "
                     "Formulas read the Runs sheet; edit Runs and Summary updates.").font = FONT
    ws.cell(note + 1, 1, "E6/grid rows: one-seed tuning runs for T and alpha (validation); "
                         "kept out of the chart.").font = FONT
    n_main = sum(1 for grp in groups if "/grid/" not in grp)

    chart = BarChart()
    chart.type = "bar"
    chart.title = "Mean validation Macro-F1 by experiment"
    chart.x_axis.title = "Experiment"
    chart.y_axis.title = "Macro-F1"
    chart.add_data(Reference(ws, min_col=3, min_row=1, max_row=n_main + 1), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n_main + 1))
    chart.varyColors = False
    chart.gapWidth = 40
    chart.x_axis.scaling.orientation = "maxMin"  # first experiment at the top
    chart.x_axis.tickLblSkip = 1
    chart.y_axis.crosses = "max"  # keep the value axis at the bottom after flipping
    chart.series[0].graphicalProperties.solidFill = "305496"
    chart.y_axis.scaling.min = 0.5
    chart.y_axis.scaling.max = 0.85
    chart.y_axis.numFmt = "0.00"
    chart.legend = None
    chart.roundedCorners = False
    chart.title.overlay = False
    chart.x_axis.title.overlay = False
    chart.y_axis.title.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.height, chart.width = 16, 18
    ws.add_chart(chart, "G2")


def write_about(ws, n_runs: int, n_epochs: int) -> None:
    """About sheet: provenance and limits, one line per row."""
    lines = [
        "Training log — financial headline sentiment (validation only)",
        "",
        "Built by scripts/build_training_log_xlsx.py from every results/**/run.json "
        "(skips archive, feasibility, power, llm_soft_labels, test).",
        f"Runs: {n_runs}. Epoch rows: {n_epochs}.",
        "clean_tree = 'yes' means the git working tree had no uncommitted changes when the run started.",
        "Runs under gpu/ are the Tesla T4 reruns of E2, E9_E2 and E10_E2; the folders without gpu/ for E1-E4, E13 ran on CPU.",
        "E0 (TF-IDF + logistic regression) has no epochs. E11 (LLM prompting) is not training and has no run.json.",
        "Contains no headline text, no test labels and no test scores (test is run once, in week 6).",
        "Training curves: results/figures/curves_<E>.png.",
    ]
    for i, line in enumerate(lines, 1):
        ws.cell(i, 1, line).font = Font(name="Arial", size=12 if i == 1 else 10, bold=i == 1)
    ws.column_dimensions["A"].width = 120


def build(results: Path, out: Path) -> tuple[int, int]:
    """Read all runs, write the workbook, return (number of runs, number of epoch rows)."""
    runs, epochs = [], []
    for f in find_runs(results):
        run = json.loads(f.read_text(encoding="utf-8"))
        rel = f.parent.relative_to(results).as_posix()
        runs.append(run_row(run, rel))
        epochs.extend(epoch_rows(run, rel))
    groups = list(dict.fromkeys(r[0] for r in runs))
    groups.sort(key=lambda grp: "/grid/" in grp)  # main experiments first, E6 grid last

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    write_table(wb.create_sheet("Runs"), RUN_COLS, runs,
                {"minutes": "0.00", "val_macro_f1": "0.0000"})
    write_table(wb.create_sheet("Epochs"), EPOCH_COLS, epochs,
                {"train_loss": "0.0000", "val_loss": "0.0000", "val_macro_f1": "0.0000", "seconds": "0.0"})
    write_summary(summary, groups, len(runs))
    write_about(wb.create_sheet("About"), len(runs), len(epochs))
    wb.save(out)
    return len(runs), len(epochs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/training_log.xlsx")
    args = ap.parse_args()
    n, e = build(Path(args.results), Path(args.out))
    print(f"wrote {n} runs and {e} epoch rows to {args.out}")


if __name__ == "__main__":
    main()
