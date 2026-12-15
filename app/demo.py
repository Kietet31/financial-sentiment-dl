"""Gradio demo: type an English financial headline, get bearish / neutral / bullish with probabilities.

    python -m app.demo --checkpoints checkpoints

Runs on CPU at http://127.0.0.1:7860. Lists every model whose checkpoint is present (E1, E2, E5, E8).
Typed text stays on this computer: nothing is logged, and the app is not shared unless --share is given.
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean

import gradio as gr

from inference.predict import NAMES, available_models, load_predictor

# Written for the demo; not taken from any train, validation or test set.
EXAMPLES = [
    "$AAPL beats quarterly earnings estimates and raises its full-year outlook",
    "Retailer cuts profit forecast as holiday sales slump, shares tumble",
    "Central bank to publish minutes of its latest meeting on Thursday",
    "Airline stock jumps after upgrade to buy from hold",
]
DEFAULT_ORDER = ("E5", "E2", "E8", "E1")


def test_scores(root="."):
    """Return {(experiment, test set): mean Macro-F1 over seeds} from the one-time test run."""
    rows = json.loads((Path(root) / "results/test/test_scores.json").read_text(encoding="utf-8"))["scores"]
    grouped = {}
    for r in rows:
        grouped.setdefault((r["experiment"], r["test_set"]), []).append(r["macro_f1"])
    return {k: mean(v) for k, v in grouped.items()}


def model_note(experiment, scores):
    """One Vietnamese sentence with the model's test scores."""
    t1, t2 = (f"{scores[experiment, t]:.3f}".replace(".", ",") for t in ("T1", "T2"))
    return (f"**{NAMES[experiment]} ({experiment})**: Macro-F1 trên test (trung bình 3 seed) là **{t1}** với tweet "
            f"và **{t2}** với tiêu đề báo 2026. Với tin báo, hãy coi kết quả là tham khảo.")


def build_demo(checkpoints="checkpoints", root=".", loader=load_predictor):
    """Build the Gradio app. Raises FileNotFoundError when no checkpoint is present."""
    models = available_models(checkpoints)
    if not models:
        raise FileNotFoundError(f"No checkpoint found in {checkpoints}/<E>/seed1/best.pt (see README.md)")
    scores = test_scores(root)
    default = next(e for e in DEFAULT_ORDER if e in models)
    get = lru_cache(maxsize=None)(lambda experiment: loader(experiment, checkpoints, root))
    get(default)                                         # load now, so the first click is fast

    def classify(text, experiment):
        """Return (label probabilities, tokens the model reads) for one headline."""
        if not text or not text.strip():
            gr.Warning("Hãy nhập một tiêu đề trước.")
            return None, ""
        probs, tokens = get(experiment)(text)
        return probs, " ".join(tokens)

    with gr.Blocks(title="Cảm xúc tiêu đề tin tài chính", analytics_enabled=False) as demo:
        gr.Markdown("# Cảm xúc tiêu đề tin tài chính\n"
                    "Nhập một tiêu đề **tiếng Anh**. Mô hình dự đoán tin xấu (bearish), trung tính (neutral) "
                    "hay tin tốt (bullish) cho giá.")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Tiêu đề", lines=3, max_length=500, placeholder=EXAMPLES[0])
                model = gr.Dropdown([(f"{NAMES[e]} ({e})", e) for e in models], value=default, label="Mô hình")
                button = gr.Button("Phân loại", variant="primary")
                gr.Markdown("Hoặc bấm một ví dụ:")
                examples = [gr.Button(e, size="sm") for e in EXAMPLES]
            with gr.Column():
                label = gr.Label(label="Dự đoán", num_top_classes=3)
                tokens = gr.Textbox(label="Mô hình đọc tiêu đề thành", lines=2, interactive=False,
                                    info="Mã cổ phiếu và số có thể thành <ticker>, <num>; [?] là từ chưa gặp khi huấn luyện.")
                note = gr.Markdown(model_note(default, scores))
        gr.Markdown("Đồ án môn Học sâu, Nhóm 3. Xác suất chưa được hiệu chỉnh. Không phải lời khuyên đầu tư.")
        gr.on([button.click, text.submit], classify, [text, model], [label, tokens])
        for example, headline in zip(examples, EXAMPLES):
            # fill the box first, then classify: one click, no race between the two
            example.click(lambda h=headline: h, None, text).then(classify, [text, model], [label, tokens])
        model.change(lambda e: (model_note(e, scores), None, ""), model, [note, label, tokens])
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
