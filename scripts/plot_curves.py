"""Plot training curves (loss and validation Macro-F1 per epoch) from `run.json` files.

Usage:
    python scripts/plot_curves.py results/gpu/E2 results/E5 --out results/figures

Each argument is an experiment folder holding `seed*/run.json`. One PNG per experiment is
written as `<out>/curves_<name>.png`; the dashed line marks each seed's best epoch.
Reads numbers only (no text data, no test labels).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_histories(exp_dir: Path) -> dict[str, dict]:
    """Return {seed folder name: run.json dict} for every `seed*/run.json` that has a history."""
    runs = {}
    for f in sorted(exp_dir.glob("seed*/run.json")):
        run = json.loads(f.read_text(encoding="utf-8"))
        if run.get("history"):
            runs[f.parent.name] = run
    return runs


def plot_experiment(exp_dir: Path, out_dir: Path) -> Path | None:
    """Draw train/val loss (left) and validation Macro-F1 (right) for all seeds; return the PNG path."""
    runs = load_histories(exp_dir)
    if not runs:
        return None
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (seed, run) in enumerate(runs.items()):
        color = f"C{i}"
        h = run["history"]
        ep = [r["epoch"] for r in h]
        ax_loss.plot(ep, [r["train_loss"] for r in h], color=color, label=f"{seed} train")
        ax_loss.plot(ep, [r["val_loss"] for r in h], color=color, linestyle=":", label=f"{seed} val")
        ax_f1.plot(ep, [r["val_macro_f1"] for r in h], color=color, label=seed)
        for ax in (ax_loss, ax_f1):
            ax.axvline(run["best_epoch"], color=color, linestyle="--", alpha=0.4)
    ax_loss.set(xlabel="epoch", ylabel="loss", title=f"{exp_dir.name}: loss")
    ax_f1.set(xlabel="epoch", ylabel="Macro-F1 (validation)", title=f"{exp_dir.name}: validation Macro-F1")
    ax_loss.legend(fontsize=7)
    ax_f1.legend(fontsize=7)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"curves_{exp_dir.name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("experiments", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args(argv)
    for exp in a.experiments:
        path = plot_experiment(exp, a.out)
        print(f"{exp}: {path if path else 'no history found, skipped'}")


if __name__ == "__main__":
    main()
