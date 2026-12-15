"""Gradio demo: type an English financial headline and compare every model's bearish / neutral / bullish answer.

    python -m app.demo --checkpoints checkpoints

Runs on CPU at http://127.0.0.1:7860. Shows every model whose checkpoint is present (E1, E2, E5, E8) side by side;
their predictions are never combined, because a combined model was not part of the test run.
Typed text stays on this computer: nothing is logged, and the app is not shared unless --share is given.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import gradio as gr

from inference.predict import NAMES, available_models, load_predictor

# Written for the demo; not taken from any train, validation or test set.
EXAMPLES = [
    "$AAPL beats quarterly earnings estimates and raises its full-year outlook",
    "Retailer cuts profit forecast as holiday sales slump, shares tumble",
    "Central bank to publish minutes of its latest meeting on Thursday",
    "Oil prices steady as traders weigh supply cuts against weak demand",     # E1 and E2 disagree here
]

def test_scores(root="."):
    """Return {(experiment, test set): mean Macro-F1 over seeds} from the one-time test run."""
    rows = json.loads((Path(root) / "results/test/test_scores.json").read_text(encoding="utf-8"))["scores"]
    grouped = {}
    for r in rows:
        grouped.setdefault((r["experiment"], r["test_set"]), []).append(r["macro_f1"])
    return {k: mean(v) for k, v in grouped.items()}


def vn(x):
    """Format a score with 3 decimals and a Vietnamese decimal comma."""
    return f"{x:.3f}".replace(".", ",")


def scores_table(models, scores):
    """Markdown table of each model's test Macro-F1 (mean over seeds)."""
    rows = [f"| {NAMES[e]} ({e}) | {vn(scores[e, 'T1'])} | {vn(scores[e, 'T2'])} |" for e in models]
    return "\n".join(["| Macro-F1 trên test (trung bình 3 seed) | Tweet | Tiêu đề báo 2026 |", "| --- | --- | --- |", *rows])


def agreement(predictions):
    """One sentence on whether the models agree. Input: {experiment: predicted label}."""
    if len(predictions) < 2:
        return ""
    if len(set(predictions.values())) == 1:
        return f"### Cả {len(predictions)} mô hình cùng dự đoán: {next(iter(predictions.values()))}"
    return "### Các mô hình không thống nhất: " + ", ".join(f"{NAMES[e]} → {y}" for e, y in predictions.items())


def build_demo(checkpoints="checkpoints", root=".", loader=load_predictor):
    """Build the Gradio app. Raises FileNotFoundError when no checkpoint is present."""
    models = available_models(checkpoints)
    if not models:
        raise FileNotFoundError(f"No checkpoint found in {checkpoints}/<E>/seed1/best.pt (see README.md)")
    predictors = {e: loader(e, checkpoints, root) for e in models}      # load now, so the first click is fast
    empty = ["", *[None] * len(models), *[""] * len(models)]

    def classify(text):
        """Return the agreement line, then each model's probabilities, then the tokens each model reads."""
        if not text or not text.strip():
            gr.Warning("Hãy nhập một tiêu đề trước.")
            return empty
        results = [predictors[e](text) for e in models]
        top = {e: max(probs, key=probs.get) for e, (probs, _) in zip(models, results)}
        return [agreement(top), *[probs for probs, _ in results], *[" ".join(tokens) for _, tokens in results]]

    with gr.Blocks(title="Cảm xúc tiêu đề tin tài chính", analytics_enabled=False) as demo:
        gr.Markdown("# Cảm xúc tiêu đề tin tài chính\n"
                    "Nhập một tiêu đề **tiếng Anh**. Các mô hình cùng dự đoán tin xấu (bearish), trung tính (neutral) "
                    "hay tin tốt (bullish) cho giá.")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Tiêu đề", lines=3, max_length=500, placeholder=EXAMPLES[0])
                button = gr.Button("Phân loại", variant="primary")
            with gr.Column():
                gr.Markdown("Hoặc bấm một ví dụ:")
                examples = [gr.Button(e, size="sm") for e in EXAMPLES]
        summary = gr.Markdown()
        with gr.Row():
            labels = [gr.Label(label=f"{NAMES[e]} ({e})", num_top_classes=3) for e in models]
        with gr.Accordion("Mỗi mô hình đọc tiêu đề thành gì?", open=False):
            gr.Markdown("TextCNN và BiLSTM đổi mã cổ phiếu, số thành `<ticker>`, `<num>`; `[?]` là từ chưa gặp khi huấn luyện.")
            tokens = [gr.Textbox(label=f"{NAMES[e]} ({e})", interactive=False) for e in models]
        gr.Markdown(scores_table(models, test_scores(root)))
        gr.Markdown("Điểm trên tin báo thấp hơn nhiều so với tweet, nên hãy coi kết quả là tham khảo. "
                    "Xác suất chưa được hiệu chỉnh. Không phải lời khuyên đầu tư. Đồ án môn Học sâu, Nhóm 3.")
        outputs = [summary, *labels, *tokens]
        gr.on([button.click, text.submit], classify, text, outputs)
        for example, headline in zip(examples, EXAMPLES):
            # fill the box first, then classify: one click, no race between the two
            example.click(lambda h=headline: h, None, text).then(classify, text, outputs)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoints", default="checkpoints", help="folder holding <E>/seed1/best.pt")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary PUBLIC link through Gradio's servers")
    args = parser.parse_args()
    try:
        demo = build_demo(args.checkpoints)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
