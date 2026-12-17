"""Draw the pooled confusion matrix of one model on the tweet test (T1) and the 2026 headlines (T2).

    python scripts/plot_confusion.py --experiment E5 --out report/figures/confusion_E5.png

Reads results/test/test_scores.json (the single scoring run); nothing is rescored and no test file is opened.
Rows are the true label, columns the prediction. Each cell shows the share of its row (recall on the diagonal)
and the count pooled over the three seeds. This is a description of the locked results, not a new test.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED = "#1a1a1a", "#595959"
LABELS = ["bearish", "neutral", "bullish"]
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#0b4f8a"])
PANELS = [("T1", "Tweet (T1)"), ("T2", "Tiêu đề báo 2026 (T2)")]


def pooled(path, experiment, test_set):
    """Return (3x3 confusion summed over seeds, number of seeds) for one experiment and test set."""
    rows = [r for r in json.loads(Path(path).read_text(encoding="utf-8"))["scores"]
            if r["experiment"] == experiment and r["test_set"] == test_set]
    if not rows:
        raise ValueError(f"no scores for {experiment} on {test_set}")
    total = [[sum(r["confusion"][i][j] for r in rows) for j in range(3)] for i in range(3)]
    return total, len(rows)


def summary(cm):
    """Return (recall per class in %, share of bearish and bullish rows predicted neutral in %)."""
    recall = [100 * cm[i][i] / sum(cm[i]) for i in range(3)]
    directional = 100 * (cm[0][1] + cm[2][1]) / (sum(cm[0]) + sum(cm[2]))
    return recall, directional


def draw(ax, cm, title, seeds):
    ax.imshow([[100 * v / sum(row) for v in row] for row in cm], cmap=CMAP, vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            share = 100 * cm[i][j] / sum(cm[i])
            color = "white" if share > 55 else INK
            ax.text(j, i - 0.12, f"{share:.1f}%".replace(".", ","), ha="center", va="center", fontsize=17,
                    fontweight="bold", color=color)
            ax.text(j, i + 0.22, f"{cm[i][j]:,}".replace(",", "."), ha="center", va="center", fontsize=13, color=color)
    ax.set_xticks(range(3), LABELS, fontsize=15)
    ax.set_yticks(range(3), [f"{n}\n(n = {sum(cm[i]):,})".replace(",", ".") for i, n in enumerate(LABELS)], fontsize=14)
    ax.tick_params(length=0)
    ax.set_xlabel("Dự đoán", fontsize=15, color=MUTED, labelpad=12)
    ax.set_title(f"{title}, {seeds} seed gộp", fontsize=16, color=INK, pad=10)
    for side in ax.spines.values():
        side.set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="results/test/test_scores.json")
    ap.add_argument("--experiment", default="E5")
    ap.add_argument("--out", default="report/figures/confusion_E5.png")
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=200)
    for ax, (test_set, title) in zip(axes, PANELS):
        cm, seeds = pooled(a.scores, a.experiment, test_set)
        draw(ax, cm, title, seeds)
        recall, directional = summary(cm)
        print(f"{a.experiment} {test_set}: recall {[round(r, 2) for r in recall]}, bearish/bullish -> neutral {directional:.2f}%")
    axes[0].set_ylabel("Nhãn thật", fontsize=15, color=MUTED)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
