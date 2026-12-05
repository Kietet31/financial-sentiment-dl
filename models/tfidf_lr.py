"""E0 baseline: TF-IDF + logistic regression, fit on train only, scored on validation only.

Usage:
    python -m models.tfidf_lr --config configs/E0.yaml
Writes results/E0/seed1/preds_validation.jsonl ({"id", "probs"} in LABELS order) and run.json.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from evaluate.test_sets import EXPECTED_HASHES, SOURCES, load_test_set
from train.data import DEFAULT_RAW, LABELS, load_split_data, sha256_file
from train.runlog import run_metadata, write_json


def fit(cfg, train):
    """Fit TF-IDF and logistic regression from the supplied training examples."""
    mcfg = cfg["model"]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=tuple(mcfg["ngram_range"]),
                                 min_df=mcfg["min_df"], sublinear_tf=True)
    x_train = vectorizer.fit_transform([t for _, t, _ in train])
    clf = LogisticRegression(C=mcfg["C"], class_weight="balanced", max_iter=2000, random_state=cfg["seeds"][0])
    clf.fit(x_train, [y for _, _, y in train])
    assert list(clf.classes_) == [0, 1, 2], "classes must follow LABELS order"
    return vectorizer, clf


def run(cfg, root="."):
    """Fit on train, predict validation, write the contract files; return validation Macro-F1."""
    started = datetime.now(timezone.utc)
    root, dcfg = Path(root), cfg["data"]
    data = load_split_data(root / dcfg["split_file"], dcfg["split_sha256"],
                           [root / p for p in dcfg.get("raw_files", DEFAULT_RAW)])
    train, val = data["train"], data["validation"]
    vectorizer, clf = fit(cfg, train)
    probs = clf.predict_proba(vectorizer.transform([t for _, t, _ in val]))
    f1 = f1_score([y for _, _, y in val], probs.argmax(1), average="macro")
    run_info = run_metadata(cfg, cfg["seeds"][0], started, cwd=root)
    out = root / "results" / cfg["experiment"] / f"seed{cfg['seeds'][0]}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "preds_validation.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for (i, _, _), p in zip(val, probs):
            f.write(json.dumps({"id": i, "probs": [round(float(x), 6) for x in p]}) + "\n")
    run_info.update({"label_order": list(LABELS), "val_macro_f1": float(f1),
                     "vocab_size": len(vectorizer.vocabulary_)})
    write_json(out / "run.json", run_info)
    return f1


def predict_test(root=".", *, load_set=load_test_set, expected_hashes=EXPECTED_HASHES):
    """Refit the frozen E0 on train and publish week 6 predictions without scoring them."""
    started = datetime.now(timezone.utc)
    root = Path(root)
    test_dir = root / "results/test"
    out = test_dir / "E0/seed1"
    if out.exists() or (test_dir / "RUN_ONCE.json").exists() or (test_dir / ".scoring").exists():
        raise FileExistsError("E0 predictions already exist or final scoring has started")
    cfg = yaml.safe_load((root / "configs/E0.yaml").read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    if dcfg["split_sha256"] != expected_hashes[dcfg["split_file"]]:
        raise ValueError("E0 config must use the locked split SHA-256")
    raw = [root / p for p in DEFAULT_RAW]
    for path, relative in zip(raw, DEFAULT_RAW):
        if sha256_file(path) != expected_hashes[relative]:
            raise ValueError(f"SHA-256 mismatch for {relative}")
    train = load_split_data(root / dcfg["split_file"], dcfg["split_sha256"],
                            raw, splits=("train",))["train"]
    vectorizer, clf = fit(cfg, train)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary) / out.name
        staging.mkdir()
        hashes = {}
        for name in SOURCES:
            rows = load_set(name, root=root, expected_hashes=expected_hashes)
            probs = clf.predict_proba(vectorizer.transform([text for text, _ in rows.values()]))
            filename = f"preds_{name}.jsonl"
            with (staging / filename).open("w", encoding="utf-8", newline="\n") as stream:
                for identifier, values in zip(rows, probs):
                    stream.write(json.dumps({"id": identifier, "probs": values.tolist()}) + "\n")
            hashes[filename] = sha256_file(staging / filename)
        metadata = run_metadata(cfg, 1, started, cwd=root)
        metadata.update(label_order=list(LABELS), prediction_sha256=hashes, source_sha256=expected_hashes)
        write_json(staging / "provenance.json", metadata)
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config")
    mode.add_argument("--predict-test", action="store_true", help="week 6 only: predict T1–T3 without scoring")
    args = parser.parse_args()
    if args.predict_test:
        predict_test()
        return
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    print(f"E0 validation Macro-F1: {run(cfg):.4f}")


if __name__ == "__main__":
    main()
