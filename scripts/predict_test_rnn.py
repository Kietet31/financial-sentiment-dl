"""Write test-set predictions for TV2's RNN/CNN models (E1-E4, E13) from their saved checkpoints.

Stage A of the one-time test run (docs/guides/TV1-tuan5.md). Two modes:

  python -m scripts.predict_test_rnn --check-validation
      Re-predicts VALIDATION with every checkpoint and compares with the stored preds_validation.jsonl.
      Touches no test data; run it any time to prove each checkpoint is the one that was evaluated.

  python -m scripts.predict_test_rnn --final-run
      Week 6 only, by hand. Reads the test texts through evaluate.test_sets.load_test_set (TV1, SHA-256
      checked), never uses the test labels, and writes results/test/<E>/seed<k>/preds_T{1,2,3}.jsonl plus a
      provenance file. Refuses to overwrite existing prediction files.

Each model is rebuilt from its config and the saved vocabulary, then loaded from
checkpoints/<E>/seed<k>/best.pt; the embedding weights come from the checkpoint, so GloVe is not needed.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from models.embeddings import Vocab
from train.data import DEFAULT_RAW, load_split_data
from train.loop import evaluate, make_loader
from train.run import MODELS
from train.runlog import run_metadata

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E13")
SEEDS = (1, 2, 3)
TEST_SETS = ("T1", "T2", "T3")


def sha256(path):
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(experiment, seed, root=".", device="cpu", ckpt_root=None):
    """Rebuild one trained model; checkpoints are read from ckpt_root (default <root>/checkpoints).

    Output: (model in eval mode, vocab, config, provenance dict).
    """
    root = Path(root)
    cfg = yaml.safe_load((root / "configs" / f"{experiment}.yaml").read_text(encoding="utf-8"))
    run_dir = root / "results" / experiment / f"seed{seed}"
    ckpt = Path(ckpt_root or root / "checkpoints") / experiment / f"seed{seed}" / "best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint {ckpt}")
    vocab = Vocab.load(run_dir / "vocab.json")
    state = torch.load(ckpt, map_location=device, weights_only=True)
    weight = next(v for k, v in state.items() if k.endswith("embedding.weight") or k.endswith("emb.weight"))
    if weight.shape[0] != len(vocab):
        raise ValueError(f"{experiment} seed {seed}: checkpoint vocab {weight.shape[0]} != saved vocab {len(vocab)}")
    model = MODELS[cfg["model"]["name"]](cfg["model"], np.zeros(tuple(weight.shape), dtype=np.float32))
    model.load_state_dict(state)
    model.to(device).eval()
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    provenance = {"experiment": experiment, "seed": seed, "checkpoint_sha256": sha256(ckpt),
                  "vocab_sha256": sha256(run_dir / "vocab.json"), "validation_run_commit": run.get("commit"),
                  "validation_run_dirty": run.get("working_tree_dirty"), "val_macro_f1": run.get("val_macro_f1")}
    return model, vocab, cfg, provenance


def predict(model, vocab, cfg, texts, device="cpu"):
    """Predict class probabilities for {id: text}. Output: {id: [p_bearish, p_neutral, p_bullish]}.

    No labels are needed or read: a placeholder 0 fills the loader's label slot.
    """
    encode = partial(vocab.encode, max_len=cfg["data"]["max_len"])
    examples = [(i, t, 0) for i, t in texts.items()]
    loader = make_loader(examples, encode, cfg["train"]["batch_size"], shuffle=False, seed=0)
    ids, probs, _, _ = evaluate(model, loader, torch.device(device))
    return {i: [round(float(x), 6) for x in p] for i, p in zip(ids, probs)}


def write_preds(path, preds):
    """Write {"id", "probs"} lines; refuse to overwrite an existing file (the test run happens once)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; test predictions are written once")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, p in preds.items():
            f.write(json.dumps({"id": i, "probs": p}) + "\n")


def check_validation(experiment, seed, root=".", device="cpu"):
    """Re-predict validation with the checkpoint; return the largest |probability difference| vs the stored file."""
    root = Path(root)
    model, vocab, cfg, _ = load_model(experiment, seed, root, device)
    data = load_split_data(root / cfg["data"]["split_file"], cfg["data"]["split_sha256"],
                           [root / p for p in cfg["data"].get("raw_files", DEFAULT_RAW)], splits=("validation",))
    preds = predict(model, vocab, cfg, {i: t for i, t, _ in data["validation"]}, device)
    stored = {}
    with open(root / "results" / experiment / f"seed{seed}" / "preds_validation.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            stored[row["id"]] = row["probs"]
    if set(stored) != set(preds):
        raise ValueError(f"{experiment} seed {seed}: validation IDs differ from the stored predictions")
    return max(abs(a - b) for i in preds for a, b in zip(preds[i], stored[i]))


def final_run(root=".", experiments=EXPERIMENTS, seeds=SEEDS, test_sets=TEST_SETS, load_test_set=None, device="cpu"):
    """Write test predictions for every experiment, seed and test set. Returns the provenance records."""
    root = Path(root)
    if load_test_set is None:
        from evaluate.test_sets import load_test_set     # TV1, task 1.25; checks SHA-256 of every test set
    texts = {name: {i: text for i, (text, _label) in load_test_set(name, root=root).items()} for name in test_sets}
    records = []
    for experiment in experiments:
        for seed in seeds:
            model, vocab, cfg, prov = load_model(experiment, seed, root, device)
            out_dir = root / "results" / "test" / experiment / f"seed{seed}"
            for name in test_sets:
                write_preds(out_dir / f"preds_{name}.jsonl", predict(model, vocab, cfg, texts[name], device))
            prov["test_sets"] = {name: len(texts[name]) for name in test_sets}
            (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
            records.append(prov)
    meta = run_metadata({"experiments": list(experiments), "seeds": list(seeds), "test_sets": list(test_sets)},
                        None, datetime.now(timezone.utc), cwd=root)
    (root / "results" / "test" / "tv2_predictions_run.json").write_text(
        json.dumps({**meta, "runs": records}, indent=2, default=str) + "\n", encoding="utf-8")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-validation", action="store_true", help="re-predict validation; no test data")
    mode.add_argument("--final-run", action="store_true", help="week 6 only: write test predictions once")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    args = parser.parse_args()
    if args.check_validation:
        for experiment in args.experiments:
            for seed in SEEDS:
                diff = check_validation(experiment, seed)
                print(f"{experiment} seed{seed}: max |diff| vs stored validation predictions = {diff:.2e}")
    else:
        for record in final_run(experiments=args.experiments):
            print(record["experiment"], record["seed"], record["test_sets"])


if __name__ == "__main__":
    main()
