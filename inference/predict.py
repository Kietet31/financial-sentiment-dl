"""Predict the sentiment of one headline with a trained model (CPU). Used by app/demo.py and from the terminal:

    python -m inference.predict "Apple beats earnings estimates" --model E2 --checkpoints checkpoints

Checkpoints are not in the repo; put them at <checkpoints>/<E>/seed1/best.pt. Each file must have the SHA-256
recorded in results/test/<E>/seed1/provenance.json, so the demo runs the same models the report evaluates.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

from models.embeddings import UNK_ID
from models.tokenizer import tokenize
from scripts.predict_test_rnn import load_model, predict
from train.data import LABELS, sha256_file

SEED = 1        # fixed in advance, not the best seed
RNN = {"E1": "TextCNN", "E2": "BiLSTM-Attention"}
TRANSFORMER = {"E5": "DistilBERT", "E8": "FinBERT"}
NAMES = {**RNN, **TRANSFORMER}


def checkpoint_path(experiment, checkpoints):
    """Return the checkpoint file of one model."""
    return Path(checkpoints) / experiment / f"seed{SEED}" / "best.pt"


def available_models(checkpoints="checkpoints"):
    """Return the model IDs whose checkpoint file exists, in NAMES order."""
    return [e for e in NAMES if checkpoint_path(e, checkpoints).is_file()]


def verify_checkpoint(experiment, checkpoints, root="."):
    """Raise ValueError unless the checkpoint is the one used for the test predictions."""
    record = Path(root) / "results" / "test" / experiment / f"seed{SEED}" / "provenance.json"
    expected = json.loads(record.read_text(encoding="utf-8"))["checkpoint_sha256"]
    path = checkpoint_path(experiment, checkpoints)
    if sha256_file(path) != expected:
        raise ValueError(f"{path} is not the evaluated {experiment} checkpoint (SHA-256 mismatch)")


class RNNPredictor:
    """TextCNN or BiLSTM-Attention. Call with a text; returns ({label: probability}, tokens the model reads)."""

    def __init__(self, experiment, checkpoints, root="."):
        self.model, self.vocab, self.cfg, _ = load_model(experiment, SEED, root, ckpt_root=checkpoints)

    def __call__(self, text):
        ids = self.vocab.encode(text, self.cfg["data"]["max_len"])
        tokens = [f"{t} [?]" if i == UNK_ID else t for t, i in zip(tokenize(text), ids)]
        probs = predict(self.model, self.vocab, self.cfg, {"input": text})["input"]
        return dict(zip(LABELS, probs)), tokens


class TransformerPredictor:
    """DistilBERT or FinBERT. Same call and output as RNNPredictor.

    Only the small config and tokenizer files come from Hugging Face (first use); every weight is in the checkpoint.
    """

    def __init__(self, experiment, checkpoints, root="."):
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        from models.transformer import build_transformer_model

        cfg = yaml.safe_load((Path(root) / "configs" / f"{experiment}.yaml").read_text(encoding="utf-8"))
        self.max_len = cfg["data"]["max_len"]
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
        config = AutoConfig.from_pretrained(cfg["model"]["pretrained_name"], num_labels=len(LABELS))
        self.model, _ = build_transformer_model(
            cfg["model"], model_loader=lambda _: AutoModelForSequenceClassification.from_config(config))
        self.model.load_state_dict(torch.load(checkpoint_path(experiment, checkpoints), map_location="cpu",
                                              weights_only=True))
        self.model.eval()

    def __call__(self, text):
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[0].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        return dict(zip(LABELS, probs)), [t for t in tokens if t not in self.tokenizer.all_special_tokens]


def load_predictor(experiment, checkpoints="checkpoints", root="."):
    """Check the checkpoint's SHA-256 and return a ready predictor for one model ID."""
    verify_checkpoint(experiment, checkpoints, root)
    return (RNNPredictor if experiment in RNN else TransformerPredictor)(experiment, checkpoints, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text")
    parser.add_argument("--model", choices=list(NAMES), default="E2")
    parser.add_argument("--checkpoints", default="checkpoints")
    args = parser.parse_args()
    if not args.text.strip():
        sys.exit("The headline is empty")
    if args.model not in available_models(args.checkpoints):
        sys.exit(f"Missing checkpoint {checkpoint_path(args.model, args.checkpoints)}")
    probs, _ = load_predictor(args.model, args.checkpoints)(args.text)
    for label, p in sorted(probs.items(), key=lambda x: -x[1]):
        print(f"{label:8s} {p:.3f}")


if __name__ == "__main__":
    main()
