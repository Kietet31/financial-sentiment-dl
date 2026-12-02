"""Agreement between two label files on their shared IDs: raw agreement, Cohen's kappa, confusion counts.

Inputs: two CSV files with at least `id,label` columns (labels bearish/neutral/bullish). Output: JSON with
the number of shared IDs, agreement, kappa and a 3x3 confusion table (rows = file A, columns = file B).
Only aggregate numbers are printed; no per-ID labels.
"""
import argparse
import csv
import json

from sklearn.metrics import cohen_kappa_score

LABELS = ("bearish", "neutral", "bullish")


def read_labels(path):
    """Return {id: label} from a CSV with id,label columns; reject duplicates and unknown labels."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {}
    for row in rows:
        identifier, label = row["id"].strip(), row["label"].strip().lower()
        if identifier in labels:
            raise ValueError(f"{path}: duplicate ID {identifier}")
        if label not in LABELS:
            raise ValueError(f"{path}: unknown label {label!r}")
        labels[identifier] = label
    return labels


def agreement(a, b):
    """Compare two {id: label} maps on their shared IDs; return a summary dict."""
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("No shared IDs")
    x, y = [a[i] for i in shared], [b[i] for i in shared]
    kappa = None if len(set(x + y)) == 1 else float(cohen_kappa_score(x, y, labels=list(LABELS)))
    confusion = {ra: {cb: sum(1 for p, q in zip(x, y) if p == ra and q == cb) for cb in LABELS} for ra in LABELS}
    return {"shared_ids": len(shared), "agreement": sum(p == q for p, q in zip(x, y)) / len(shared),
            "cohen_kappa": kappa, "confusion_rows_a_cols_b": confusion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="first label file (rows of the confusion table)")
    parser.add_argument("--b", required=True, help="second label file (columns)")
    args = parser.parse_args()
    result = agreement(read_labels(args.a), read_labels(args.b))
    result.update({"file_a": args.a, "file_b": args.b})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
