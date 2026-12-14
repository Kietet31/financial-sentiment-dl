import json
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_training_log_xlsx as bx  # noqa: E402


def test_group_of():
    assert bx.group_of("gpu/E2/seed1") == "gpu/E2"
    assert bx.group_of("E6/grid/T1p0_alpha0p3/seed1") == "E6/grid/T1p0_alpha0p3"


def test_build_writes_runs_epochs_and_summary(tmp_path):
    for seed, f1 in [(1, 0.7), (2, 0.8)]:
        d = tmp_path / "E2" / f"seed{seed}"
        d.mkdir(parents=True)
        run = {"config": {"experiment": "E2"}, "seed": seed, "commit": "abcdef1234",
               "working_tree_dirty": False, "elapsed_seconds": 60, "best_epoch": 2,
               "val_macro_f1": f1, "history": [{"epoch": 1}, {"epoch": 2}]}
        (d / "run.json").write_text(json.dumps(run), encoding="utf-8")
    out = tmp_path / "log.xlsx"
    assert bx.build(tmp_path, out) == (2, 4)
    wb = load_workbook(out)
    assert wb.sheetnames == ["Summary", "Runs", "Epochs", "About"]
    assert wb["Runs"]["A2"].value == "E2"
    assert wb["Runs"]["L3"].value == 0.8
    assert wb["Summary"]["A2"].value == "E2"
    assert wb["Summary"]["C2"].value.startswith("=AVERAGEIF(")
