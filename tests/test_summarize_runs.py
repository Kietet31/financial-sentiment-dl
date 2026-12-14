import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_runs as sr  # noqa: E402


def test_summarize_trained_run():
    run = {"config": {"experiment": "E2"}, "seed": 1, "commit": "abcdef123", "working_tree_dirty": False,
           "gpu": "Tesla T4", "started_at_utc": "2026-12-03T18:23:47+00:00", "elapsed_seconds": 120,
           "history": [{"epoch": 1}, {"epoch": 2}], "best_epoch": 2, "val_macro_f1": 0.75}
    row = sr.summarize(run, "gpu/E2/seed1")
    assert row["commit"] == "abcdef1"
    assert row["clean"] == "yes"
    assert row["minutes"] == "2.0"
    assert row["epochs"] == "2"
    assert row["val_macro_f1"] == "0.7500"
    assert row["started_utc"] == "2026-12-03 18:23"


def test_summarize_run_without_history_or_gpu():
    row = sr.summarize({"config": {"experiment": "E0"}, "val_macro_f1": 0.7}, "E0/seed1")
    assert row["device"] == "CPU"
    assert row["epochs"] == "—"
    assert row["best_epoch"] == "—"
    assert row["clean"] == "—"


def test_find_runs_skips_non_training(tmp_path):
    for p in ["E1/seed1", "archive/E1/seed1", "power", "test/E1/seed1"]:
        d = tmp_path / p
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({}), encoding="utf-8")
    found = [f.relative_to(tmp_path).as_posix() for f in sr.find_runs(tmp_path)]
    assert found == ["E1/seed1/run.json"]
