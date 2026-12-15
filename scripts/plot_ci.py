"""Plot every pre-registered test comparison with its 95% CI per seed, from results/test/test_scores.json.

    python scripts/plot_ci.py --out report/figures/test_ci.png
    python scripts/plot_ci.py --out slide.png --slide       # seven main comparisons, large text

Reads the saved differences and intervals; nothing is rescored. T1 - T2 is drawn as T2 - T1, so a drop on the
2026 headlines points left like every other loss.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, HIT, MISS = "#1a1a1a", "#595959", "#dedede", "#0b4f8a", "#8a8a8a"
SMALL = [
    ("RQ2: kiến trúc (tweet, T1)", [("E1 − E2 (T1)", "TextCNN thay BiLSTM"), ("E3 − E2 (T1)", "Bỏ attention"),
                                    ("E4 − E2 (T1)", "Bỏ GloVe"), ("E13 − E2 (T1)", "Focal loss")]),
    ("RQ3: DistilBERT (tweet, T1)", [("E6 − E12 (T1)", "Nhãn mềm so với nhãn cứng"), ("E6 − E5 (T1)", "Thêm nhãn mềm"),
                                     ("E12 − E5 (T1)", "Thêm nhãn cứng"), ("E8 − E5 (T1)", "FinBERT so với DistilBERT")]),
    ("RQ3: DistilBERT (tiêu đề 2026, T2)", [("E6 − E12 (T2)", "Nhãn mềm so với nhãn cứng"), ("E6 − E5 (T2)", "Thêm nhãn mềm"),
                                           ("E12 − E5 (T2)", "Thêm nhãn cứng"), ("E8 − E5 (T2)", "FinBERT so với DistilBERT")]),
]
LARGE = [
    ("RQ3: đóng băng encoder", [("E7 − E5 (T1)", "Trên tweet (T1)"), ("E7 − E5 (T2)", "Trên tiêu đề 2026 (T2)")]),
    ("RQ3: từ tweet sang tiêu đề 2026", [("E2 (T1 − T2)", "BiLSTM: T2 − T1"), ("E5 (T1 − T2)", "DistilBERT: T2 − T1")]),
]

SLIDE = [
    ("RQ2: BiLSTM (trên tweet)", [("E3 − E2 (T1)", "Bỏ attention"), ("E4 − E2 (T1)", "Bỏ GloVe"),
                                  ("E13 − E2 (T1)", "Focal loss")]),
    ("RQ3: DistilBERT", [("E8 − E5 (T1)", "FinBERT thay DistilBERT"), ("E6 − E12 (T2)", "Nhãn mềm so với nhãn cứng")]),
    ("RQ3: tweet → tiêu đề 2026", [("E2 (T1 − T2)", "BiLSTM"), ("E5 (T1 − T2)", "DistilBERT")]),
]
LEGEND = ("Chênh lệch Macro-F1 và CI 95%, mỗi vạch một seed.  ● CI loại trừ 0   ○ CI chứa 0.  "
          "Xanh: đạt cả 3 seed.")


def load(path):
    """Return {comparison: [(difference, low, high) for seeds 1, 2, 3]}."""
    out = {}
    for r in json.loads(Path(path).read_text(encoding="utf-8"))["comparisons"]:
        low, high = r["bootstrap"]["ci95_percentile"]
        if "difference_a_minus_b" in r:
            row = (-r["difference_a_minus_b"], -high, -low)
        else:
            row = (r["difference_b_minus_a"], low, high)
        out.setdefault(r["comparison"], []).append(row)
    return out


def draw(ax, groups, data, xlim, ticks, size):
    """Draw one panel: a block of rows per group, three seeds per row, and the count of seeds whose CI excludes 0."""
    y, labels = 0.0, []
    right = xlim[1] + 0.02 * (xlim[1] - xlim[0])
    ax.axvline(0, color=INK, lw=1.2, zorder=1)
    for title, rows in groups:
        ax.text(-0.01, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=size,
                fontweight="bold", color=INK)
        y += 1
        for key, name in rows:
            hits = [low > 0 or high < 0 for _, low, high in data[key]]
            color = HIT if all(hits) else MISS
            for k, ((diff, low, high), hit) in enumerate(zip(data[key], hits)):
                yy = y + (k - 1) * 0.24
                ax.plot([low, high], [yy, yy], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(diff, yy, "o", ms=size * 0.55, mfc=color if hit else "white", mec=color, mew=1.6, zorder=3)
            ax.text(right, y, f"{sum(hits)}/3", ha="left", va="center", fontsize=size, color=INK,
                    fontweight="bold" if all(hits) else "normal")
            labels.append((y, name))
            y += 1
        y += 0.35
    ax.set_yticks([p for p, _ in labels], [n for _, n in labels], fontsize=size, color=INK)
    ax.set_ylim(y - 0.6, -0.7)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks, [("0" if t == 0 else f"{t:+.2f}".replace("-", "−").replace(".", ",")) for t in ticks],
                  fontsize=size - 1, color=MUTED)
    ax.text(right, -0.02, "Đạt", ha="left", va="center", fontsize=size, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def figure(data):
    """Report figure: all comparisons in two panels, because the large effects are about five times the small ones."""
    size = 11
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 9.6), height_ratios=[16, 7.2])
    fig.subplots_adjust(left=0.345, right=0.935, top=0.965, bottom=0.085, hspace=0.2)
    draw(a, SMALL, data, (-0.09, 0.07), [-0.08, -0.04, 0, 0.04], size)
    draw(b, LARGE, data, (-0.30, 0.02), [-0.3, -0.2, -0.1, 0], size)
    a.set_title("Chênh lệch nhỏ", fontsize=size + 1, fontweight="bold", loc="left", color=INK)
    b.set_title("Chênh lệch lớn (thang đo khác)", fontsize=size + 1, fontweight="bold", loc="left", color=INK)
    fig.text(0.5, 0.022, LEGEND, ha="center", fontsize=size - 0.5, color=MUTED)
    return fig


def slide_figure(data):
    """Slide figure: the main comparison of each question, on one scale."""
    size = 15
    fig, ax = plt.subplots(figsize=(12.1, 5.2))
    fig.subplots_adjust(left=0.34, right=0.94, top=0.99, bottom=0.17)
    draw(ax, SLIDE, data, (-0.30, 0.07), [-0.3, -0.2, -0.1, 0], size)
    fig.text(0.5, 0.025, LEGEND, ha="center", fontsize=size - 2, color=MUTED)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", default="results/test/test_scores.json")
    parser.add_argument("--out", type=Path, default=Path("report/figures/test_ci.png"))
    parser.add_argument("--slide", action="store_true")
    args = parser.parse_args(argv)
    data = load(args.scores)
    plotted = {key for _, rows in SMALL + LARGE for key, _ in rows}
    if plotted != set(data):
        raise ValueError(f"Comparisons not plotted or unknown: {sorted(plotted ^ set(data))}")
    fig = slide_figure(data) if args.slide else figure(data)
    fig.savefig(args.out, dpi=200, facecolor="white", metadata={"Software": None})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
