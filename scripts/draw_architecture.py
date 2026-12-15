"""Draw the architecture diagrams of the report as PNG files.

    python scripts/draw_architecture.py --out report/figures

Writes pipeline.png, code.png (chapter 1), textcnn.png, bilstm_attention.png, distilbert.png and
distillation.png (chapter 2). Sizes and layer counts are fixed text that follows configs/E*.yaml and results/*/run.json.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FILLS = {"data": "#DCEBF7", "model": "#E3F1E4", "lock": "#FCE8D5", "out": "#EFE6F5", "plain": "#F2F2F2"}
INK = "#222222"


def canvas(width, height):
    """Return (figure, axes) where one data unit is one inch."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", kind="plain", size=12.5):
    """Draw a rounded box with its lower-left corner at (x, y): bold title, normal body under it."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=FILLS[kind], ec=INK, lw=1.1))
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK,
                linespacing=1.3)
        return
    lines = title.count("\n") + 1 + (body.count("\n") + 1)
    step = size * 1.32 / 72
    top = y + h / 2 + lines * step / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=size, fontweight="bold", color=INK, linespacing=1.3)
    ax.text(x + w / 2, top - (title.count("\n") + 1) * step, body, ha="center", va="top", fontsize=size - 1,
            color=INK, linespacing=1.32)


def arrow(ax, points, label="", at=None):
    """Draw an arrow through `points` (straight segments); optional label at position `at`."""
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.4, solid_capstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4,
                                                                      shrinkA=0, shrinkB=0, mutation_scale=15))
    if label:
        ax.text(*at, label, fontsize=11, style="italic", color=INK, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.5))


def pipeline():
    """Research pipeline: data, training, selection, one-time test, statistics."""
    fig, ax = canvas(10, 7.7)
    w, h, xs, ys = 2.8, 1.25, (0.15, 3.6, 7.05), (6.3, 4.35, 2.4, 0.3)
    box(ax, xs[0], ys[0], w, h, "Twitter FNS", "11.931 tweet\n3 nhãn", "data")
    box(ax, xs[1], ys[0], w, h, "Tìm cụm gần trùng", "Jaccard ≥ 0,75 hoặc\ncosine MiniLM ≥ 0,92", "data")
    box(ax, xs[2], ys[0], w, h, "Split theo cụm", "8.349 / 1.791 / 1.791\nkhóa bằng SHA-256", "lock")
    box(ax, xs[0], ys[1], w, h, "Kho GDELT 2026", "1.409 tiêu đề không nhãn\nQwen2.5-7B tạo nhãn", "data")
    box(ax, xs[1], ys[1], w, h, "Huấn luyện", "E0–E8, E12, E13\n3 seed (E0: 1 lần)", "model")
    box(ax, xs[2], ys[1], w, h, "Chọn trên validation", "epoch tốt nhất\n(T, α) của E6", "model")
    box(ax, xs[0], ys[2], w, h, "Hai tập test ngoài", "T2: 300 tiêu đề RSS, gán tay\nT3: PhraseBank, 2.264 câu", "data")
    box(ax, xs[1], ys[2], w, h, "Chấm test một lần", "T1 (từ split), T2, T3", "lock")
    box(ax, xs[2], ys[2], w, h, "Chốt trước khi test", "cấu hình, checkpoint,\ncác phép so sánh", "lock")
    box(ax, xs[0], ys[3], w, h, "RQ1: rò rỉ có kiểm soát", "E9, E10\nchỉ đo trên validation", "model")
    box(ax, xs[1], ys[3], w, h, "Thống kê ghép cặp", "bootstrap, CI 95%\nMcNemar, theo từng seed", "out")
    box(ax, xs[2], ys[3], w, h, "Trả lời RQ1–RQ3", "báo cáo và demo", "out")
    mid = [y + h / 2 for y in ys]
    for r in (0, 1, 3):
        arrow(ax, [(xs[0] + w, mid[r]), (xs[1], mid[r])])
        arrow(ax, [(xs[1] + w, mid[r]), (xs[2], mid[r])])
    arrow(ax, [(xs[0] + w, mid[2]), (xs[1], mid[2])])
    arrow(ax, [(xs[2], mid[2]), (xs[1] + w, mid[2])])
    gap = (ys[0] + ys[1] + h) / 2
    arrow(ax, [(xs[2] + 0.7, ys[0]), (xs[2] + 0.7, gap), (xs[1] + w / 2, gap), (xs[1] + w / 2, ys[1] + h)],
          "train", (6.7, gap))
    arrow(ax, [(xs[2] + 1.9, ys[0]), (xs[2] + 1.9, ys[1] + h)], "validation", (xs[2] + 1.9, gap))
    arrow(ax, [(xs[2] + w / 2, ys[1]), (xs[2] + w / 2, ys[2] + h)])
    arrow(ax, [(xs[1] + w / 2, ys[2]), (xs[1] + w / 2, ys[3] + h)])
    return fig


def code():
    """Source-code architecture: which folder uses which."""
    fig, ax = canvas(10, 7.6)
    w, xs = 2.95, (0.15, 3.525, 6.9)
    box(ax, xs[0], 6.1, w, 1.3, "data/", "tải dữ liệu, split (chỉ ID)\nSHA256SUMS", "data")
    box(ax, xs[1], 6.1, w, 1.3, "configs/", "mỗi thí nghiệm\nmột file YAML", "data")
    box(ax, xs[2], 6.1, w, 1.3, "models/", "tokenizer, TextCNN, BiLSTM,\nTransformer, nhãn LLM", "model")
    box(ax, xs[0], 4.3, xs[2] + w - xs[0], 1.15, "train/",
        "kiểm SHA-256, nạp dữ liệu, seed, vòng huấn luyện, early stopping, ghi nhật ký", "model")
    box(ax, xs[0], 2.5, w, 1.15, "results/", "run.json, dự đoán theo ID\ncho từng seed", "out")
    box(ax, xs[2], 2.5, w, 1.15, "checkpoints/", "trọng số tốt nhất\n(không nằm trong Git)", "out")
    box(ax, xs[0], 0.75, w, 1.15, "evaluate/", "Macro-F1, bootstrap, McNemar\nrobustness, chấm test", "lock")
    box(ax, xs[1], 0.75, w, 1.15, "scripts/, report/", "hình, bảng,\nghép báo cáo PDF", "out")
    box(ax, xs[2], 0.75, w, 1.15, "inference/, app/", "dự đoán một tiêu đề\ndemo Gradio", "model")
    for x in xs:
        arrow(ax, [(x + w / 2, 6.1), (x + w / 2, 5.45)])
    arrow(ax, [(xs[0] + w / 2, 4.3), (xs[0] + w / 2, 3.65)])
    arrow(ax, [(xs[2] + w / 2, 4.3), (xs[2] + w / 2, 3.65)])
    arrow(ax, [(xs[0] + w / 2, 2.5), (xs[0] + w / 2, 1.9)])
    arrow(ax, [(xs[2] + w / 2, 2.5), (xs[2] + w / 2, 1.9)])
    arrow(ax, [(xs[0] + w, 1.325), (xs[1], 1.325)])
    arrow(ax, [(xs[0] + w, 3.075), (xs[1] + w / 2, 3.075), (xs[1] + w / 2, 1.9)])
    ax.text(5, 0.32, "tests/: hơn 200 kiểm thử tự động cho các phần trên", ha="center", va="center", fontsize=12, color=INK)
    return fig


def textcnn():
    """TextCNN (E1)."""
    fig, ax = canvas(10, 3.9)
    box(ax, 0.1, 1.35, 1.35, 1.2, "Tiêu đề", "dãy token", "data")
    box(ax, 1.85, 1.35, 1.5, 1.2, "Embedding", "GloVe\n100 chiều", "data")
    for y, k in ((2.75, 3), (1.45, 4), (0.15, 5)):
        box(ax, 3.95, y, 1.85, 1.0, f"Tích chập k = {k}", "100 bộ lọc, ReLU", "model", 11.5)
        box(ax, 6.15, y, 1.35, 1.0, "Max theo\nthời gian", "", "model", 11.5)
        arrow(ax, [(3.35, 1.95), (3.65, 1.95), (3.65, y + 0.5), (3.95, y + 0.5)])
        arrow(ax, [(5.8, y + 0.5), (6.15, y + 0.5)])
        arrow(ax, [(7.5, y + 0.5), (7.75, y + 0.5), (7.75, 1.95), (8.0, 1.95)])
    box(ax, 8.0, 1.2, 1.9, 1.5, "Nối: 300 chiều", "dropout 0,3\ntuyến tính, softmax\n3 lớp", "out", 11.5)
    arrow(ax, [(1.45, 1.95), (1.85, 1.95)])
    return fig


def bilstm_attention():
    """BiLSTM with additive attention (E2)."""
    fig, ax = canvas(10, 5.6)
    xs = (1.75, 3.45, 5.15, 6.85)
    rows = ((0.1, "từ"), (1.1, "Embedding"), (2.1, "BiLSTM"), (3.3, "Attention"))
    for y, name in rows:
        ax.text(0.1, y + 0.32, name, fontsize=12, fontweight="bold", va="center", color=INK)
    for i, x in enumerate(xs):
        t = ("1", "2", "…", "n")[i]
        dots = t == "…"
        for y, text, kind in ((0.1, f"$w_{{{t}}}$", "data"), (1.1, f"$x_{{{t}}}$", "data"), (2.1, f"$h_{{{t}}}$", "model"),
                              (3.3, f"$a_{{{t}}}$", "lock")):
            box(ax, x, y, 1.1, 0.65, "…" if dots else text, "", kind, 14)
        for y0, y1 in ((0.75, 1.1), (1.75, 2.1), (2.75, 3.3)):
            arrow(ax, [(x + 0.55, y0), (x + 0.55, y1)])
        ax.plot([x + 0.55, x + 0.55], [3.95, 4.2], color=INK, lw=1.4)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, [(a + 1.1, 2.55), (b, 2.55)])
        arrow(ax, [(b, 2.3), (a + 1.1, 2.3)])
    ax.plot([xs[0] + 0.55, xs[-1] + 0.55], [4.2, 4.2], color=INK, lw=1.4)
    arrow(ax, [(4.85, 4.2), (4.85, 4.55)])
    box(ax, 2.2, 4.55, 5.3, 0.9, r"Vector câu  $s = \sum_t a_t h_t$", "256 chiều", "out")
    box(ax, 8.25, 4.4, 1.65, 1.1, "3 lớp", "dropout 0,3\ntuyến tính, softmax", "out", 11)
    arrow(ax, [(7.5, 5.0), (8.25, 5.0)])
    ax.text(8.15, 2.42, "2 tầng,\n128 chiều mỗi hướng", fontsize=11, va="center", color=INK)
    ax.text(8.15, 3.62, "tổng $a_t$ = 1, bỏ qua\nvị trí đệm", fontsize=11, va="center", color=INK)
    ax.text(8.15, 1.42, "GloVe 100 chiều", fontsize=11, va="center", color=INK)
    return fig


def distilbert():
    """DistilBERT classifier (E5) and the part frozen in E7."""
    fig, ax = canvas(10, 3.3)
    y, h = 0.95, 1.5
    ax.add_patch(FancyBboxPatch((1.62, 0.5), 4.93, 2.6, boxstyle="round,pad=0,rounding_size=0.1", fc="none", ec="#B4502E",
                                lw=1.6, ls="--"))
    ax.text(4.08, 2.78, "đóng băng ở E7, huấn luyện ở E5", ha="center", va="center", fontsize=11.5, color="#B4502E")
    box(ax, 0.1, y, 1.3, h, "WordPiece", "[CLS] …\n[SEP]", "data", 11.5)
    box(ax, 1.8, y, 1.5, h, "Embedding", "token + vị trí\n768 chiều", "data", 11.5)
    box(ax, 3.65, y, 2.7, h, "6 tầng encoder", "self-attention 12 đầu\nFFN 3.072 chiều, GELU", "model", 11.5)
    box(ax, 6.85, y, 1.4, h, "Lớp ẩn", "vector [CLS]\n768 × 768\nReLU", "out", 11.5)
    box(ax, 8.6, y, 1.3, h, "3 lớp", "dropout 0,3\n768 × 3\nsoftmax", "out", 11.5)
    for a, b in ((1.4, 1.8), (3.3, 3.65), (6.35, 6.85), (8.25, 8.6)):
        arrow(ax, [(a, y + h / 2), (b, y + h / 2)])
    return fig


def distillation():
    """Soft-label distillation (E6) next to hard pseudo-labels (E12)."""
    fig, ax = canvas(10, 4.9)
    box(ax, 0.1, 3.45, 2.2, 1.2, "Twitter FNS", "8.349 tweet\nnhãn thật", "data")
    box(ax, 0.1, 0.9, 2.2, 1.2, "Tiêu đề 2026", "1.409 tiêu đề\nkhông nhãn", "data")
    box(ax, 2.8, 0.25, 2.2, 1.2, "Thầy: Qwen2.5-7B", "xác suất A / B / C\n(prompt P2)", "model", 11.5)
    box(ax, 2.8, 2.35, 2.2, 1.2, "Trò: DistilBERT", "tinh chỉnh toàn bộ", "model", 11.5)
    box(ax, 5.6, 3.45, 2.2, 1.2, "Weighted CE", "so với nhãn thật", "lock")
    box(ax, 5.6, 0.9, 2.2, 1.2, "E6:  α · T² · KL", "so với nhãn mềm\nT = 2, α = 0,7", "lock")
    box(ax, 8.35, 2.2, 1.55, 1.2, "Tổng\nmất mát", "", "out")
    arrow(ax, [(2.3, 4.05), (3.9, 4.05), (3.9, 3.55)])
    arrow(ax, [(1.2, 2.1), (1.2, 2.95), (2.8, 2.95)])
    arrow(ax, [(2.3, 1.2), (2.8, 1.2)])
    arrow(ax, [(5.0, 3.2), (5.3, 3.2), (5.3, 4.05), (5.6, 4.05)])
    arrow(ax, [(5.0, 2.7), (5.3, 2.7), (5.3, 1.8), (5.6, 1.8)])
    arrow(ax, [(5.0, 1.1), (5.6, 1.1)])
    arrow(ax, [(7.8, 4.05), (9.12, 4.05), (9.12, 3.4)])
    arrow(ax, [(7.8, 1.5), (9.12, 1.5), (9.12, 2.2)])
    ax.text(7.55, 0.4, "E12: nhãn cứng (argmax) với weighted CE", ha="center", va="center", fontsize=11, color=INK)
    return fig


FIGURES = {"pipeline": pipeline, "code": code, "textcnn": textcnn, "bilstm_attention": bilstm_attention,
           "distilbert": distilbert, "distillation": distillation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("report/figures"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw()
        fig.savefig(args.out / f"{name}.png", dpi=200, facecolor="white", metadata={"Software": None})
        plt.close(fig)
        print(f"wrote {args.out / name}.png")


if __name__ == "__main__":
    main()
