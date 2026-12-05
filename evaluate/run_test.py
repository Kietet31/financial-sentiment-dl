"""Score the frozen week 6 predictions once. Invoke manually with --final-run."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from evaluate.metrics import read_preds, score
from evaluate.stats import compare, macro_f1
from evaluate.test_sets import EXPECTED_COUNTS, EXPECTED_HASHES, SOURCES, load_test_set
from train.data import LABELS, sha256_file
from train.runlog import run_metadata, write_json

# Frozen prediction matrix and comparisons from results/final_configs.md.
SEEDS = (1, 2, 3)
MATRIX = {
    "E0": ("T1", "T2", "T3"), "E1": ("T1", "T2", "T3"), "E2": ("T1", "T2", "T3"),
    "E3": ("T1",), "E4": ("T1",), "E13": ("T1",),
    "E5": ("T1", "T2", "T3"), "E6": ("T1", "T2", "T3"), "E7": ("T1", "T2", "T3"),
    "E8": ("T1", "T2"), "E11": ("T1", "T2", "T3"), "E12": ("T1", "T2", "T3"),
}
RQ2 = (("E1", "E2"), ("E3", "E2"), ("E4", "E2"), ("E13", "E2"))
RQ3 = (("E12", "E5"), ("E6", "E5"), ("E6", "E12"), ("E7", "E5"), ("E8", "E5"))


def prediction_paths():
    """Return {(experiment, seed, test_set): relative prediction path} for the frozen matrix."""
    return {
        (exp, seed, name): Path("results/test") / exp / f"seed{seed}" / f"preds_{name}.jsonl"
        for exp, names in MATRIX.items()
        for seed in ((1,) if exp in ("E0", "E11") else SEEDS)
        for name in names
    }


def unpaired_difference(preds_a, gold_a, preds_b, gold_b, repetitions=1000, seed=1):
    """Return Macro-F1 A minus B and independent percentile CIs for A, B and the difference."""
    rng = np.random.default_rng(seed)
    points, samples = [], []
    for preds, gold in ((preds_a, gold_a), (preds_b, gold_b)):
        if not gold or set(preds) != set(gold) or repetitions < 1:
            raise ValueError("Need matching nonempty IDs within each set and positive repetitions")
        ids = sorted(gold)
        truth = np.asarray([gold[i] for i in ids])
        predicted = np.asarray([np.argmax(preds[i]) for i in ids])
        points.append(macro_f1(truth, predicted))
        draws = []
        for _ in range(repetitions):
            ix = rng.integers(len(ids), size=len(ids))
            draws.append(macro_f1(truth[ix], predicted[ix]))
        samples.append(np.asarray(draws))
    return {
        "macro_f1_a": points[0], "macro_f1_b": points[1],
        "difference_a_minus_b": points[0] - points[1],
        "bootstrap": {
            "repetitions": repetitions, "seed": seed,
            "ci95_a": np.percentile(samples[0], [2.5, 97.5]).tolist(),
            "ci95_b": np.percentile(samples[1], [2.5, 97.5]).tolist(),
            "ci95_percentile": np.percentile(samples[0] - samples[1], [2.5, 97.5]).tolist(),
        },
    }


def _comparison_rows(preds, gold, scores):
    """Yield the preregistered per-seed comparisons and their results."""
    for name, pairs in (("T1", RQ2 + RQ3), ("T2", RQ3)):
        for exp, baseline in pairs:
            for seed in SEEDS:
                a, b = (baseline, seed, name), (exp, seed, name)
                result = compare(preds[a], preds[b], gold[name])
                if exp == "E13":
                    fa, fb = scores[a]["f1"]["bearish"], scores[b]["f1"]["bearish"]
                    result["bearish_f1"] = {baseline: fa, exp: fb, "difference": round(fb - fa, 4)}
                yield {"comparison": f"{exp} − {baseline} ({name})", "seed": seed, **result}
    for exp in ("E2", "E5"):
        for seed in SEEDS:
            result = unpaired_difference(preds[exp, seed, "T1"], gold["T1"],
                                         preds[exp, seed, "T2"], gold["T2"])
            yield {"comparison": f"{exp} (T1 − T2)", "seed": seed, **result}


def _interval(bounds):
    """Format a lower and upper confidence bound for the report."""
    return f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]"


def _report(scores, comparisons, datasets):
    """Render the Vietnamese test report from the numerical results."""
    lines = ["# Kết quả test tuần 6", "",
             "| Tập | n | Bearish | Neutral | Bullish |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, info in datasets.items():
        counts = " | ".join(str(info["labels"][label]) for label in LABELS)
        lines.append(f"| {name} | {info['n']} | {counts} |")
    lines += ["", "Mức chênh nhỏ nhất phát hiện được ước tính khoảng 0,006 cho T1 và 0,024 cho T2 "
              "([mô phỏng](../power/README.md)).", "",
              "## Macro-F1", "",
              "| Mô hình | Tập | Seed 1 | Seed 2 | Seed 3 | Trung bình ± độ lệch chuẩn mẫu |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for exp, names in MATRIX.items():
        for name in names:
            points = [scores[exp, seed, name]["macro_f1"] for seed in SEEDS if (exp, seed, name) in scores]
            cells = " | ".join([f"{p:.4f}" for p in points] + ["—"] * (3 - len(points)))
            summary = f"{mean(points):.4f} ± {stdev(points):.4f}" if len(points) > 1 else f"{points[0]:.4f}"
            lines.append(f"| {exp} | {name} | {cells} | {summary} |")
    lines += ["", "## So sánh đã chốt", "",
              "| So sánh | Seed | Hiệu Macro-F1 | CI 95% của hiệu | McNemar p | Chi tiết |",
              "| --- | ---: | ---: | --- | ---: | --- |"]
    intervals = {}
    for row in comparisons:
        bootstrap = row["bootstrap"]
        bounds = bootstrap["ci95_percentile"]
        label = row["comparison"]
        intervals.setdefault(label, []).append(bounds)
        if "mcnemar_exact" in row:
            diff = row["difference_b_minus_a"]
            p_value = f"{row['mcnemar_exact']['p_value']:.4g}"
            f1 = row.get("bearish_f1")
            details = (f"F1 bearish E13 {f1['E13']:.4f}, E2 {f1['E2']:.4f}, hiệu {f1['difference']:+.4f}"
                       if f1 else "—")
        else:
            diff = row["difference_a_minus_b"]
            p_value = "—"
            details = f"CI T1 {_interval(bootstrap['ci95_a'])}, CI T2 {_interval(bootstrap['ci95_b'])}"
        lines.append(f"| {label} | {row['seed']} | {diff:+.4f} | {_interval(bounds)} | {p_value} | {details} |")
    lines += ["", "Có khác biệt khi CI 95% của cả ba seed đều loại 0.", ""]
    for label, bounds in intervals.items():
        conclusion = ("có khác biệt" if all(lo > 0 or hi < 0 for lo, hi in bounds)
                      else "chưa đủ bằng chứng về khác biệt")
        lines.append(f"- {label} — {conclusion}.")
    return "\n".join(lines) + "\n"


def run_test(*, final_run=False, root=".", expected_hashes=EXPECTED_HASHES, expected_counts=EXPECTED_COUNTS):
    """Validate all inputs, score the fixed matrix once, and publish the three requested artifacts."""
    if not final_run:
        raise ValueError("Manual scoring requires --final-run")
    started = datetime.now(timezone.utc)
    root = Path(root)
    output = root / "results/test"
    marker = output / "RUN_ONCE.json"
    pending = output / ".scoring"
    if marker.exists() or pending.exists():
        raise ValueError("Test scoring already started or completed (RUN_ONCE.json or .scoring)")

    paths = prediction_paths()
    missing = [path.as_posix() for path in paths.values() if not (root / path).is_file()]
    if missing:
        raise ValueError("Missing predictions:\n" + "\n".join(missing))
    gold = {}
    for name in SOURCES:
        rows = load_test_set(name, root, expected_hashes=expected_hashes, expected_counts=expected_counts)
        gold[name] = {i: label for i, (_, label) in rows.items()}
    preds, hashes = {}, {}
    for key, path in paths.items():
        digest = sha256_file(root / path)
        preds[key] = read_preds(root / path)
        missing_ids = gold[key[2]].keys() - preds[key].keys()
        extra_ids = preds[key].keys() - gold[key[2]].keys()
        if missing_ids or extra_ids:
            raise ValueError(f"{path}: IDs differ ({len(missing_ids)} missing, {len(extra_ids)} extra)")
        if sha256_file(root / path) != digest:
            raise ValueError(f"{path}: file changed while loading predictions")
        hashes[path.as_posix()] = digest

    config = {"protocol": "results/final_configs.md", "matrix": MATRIX, "seeds": SEEDS,
              "bootstrap_repetitions": 1000}
    metadata = run_metadata(config, 1, started, cwd=root)
    if metadata["commit"] is None or metadata["working_tree_dirty"] is None:
        raise ValueError("Scoring requires a Git worktree to record provenance")
    # Hold the claim on failure after scoring starts so an interrupted run cannot be repeated blindly.
    pending.mkdir()
    if marker.exists():
        pending.rmdir()
        raise ValueError("Test scoring already completed (RUN_ONCE.json)")
    scores = {key: score(pred, gold[key[2]]) for key, pred in preds.items()}
    comparisons = list(_comparison_rows(preds, gold, scores))
    datasets = {}
    for name, labels in gold.items():
        counts = Counter(labels.values())
        datasets[name] = {"n": len(labels), "labels": {label: counts[i] for i, label in enumerate(LABELS)}}
    write_json(pending / "test_scores.json", {
        "datasets": datasets, "comparisons": comparisons,
        "scores": [{"experiment": exp, "seed": seed, "test_set": name, **result}
                   for (exp, seed, name), result in scores.items()],
    })
    (pending / "test_results.md").write_text(_report(scores, comparisons, datasets), encoding="utf-8")
    finished = datetime.now(timezone.utc)
    metadata.update(finished_at_utc=finished.isoformat(), elapsed_seconds=(finished - started).total_seconds(),
                    gpu=None, test_source_sha256={p: expected_hashes[p] for paths in SOURCES.values() for p in paths},
                    prediction_sha256=hashes)
    metadata["libraries"]["scipy"] = version("scipy")
    write_json(pending / marker.name, metadata)
    for filename in ("test_scores.json", "test_results.md", marker.name):
        (pending / filename).replace(output / filename)
    pending.rmdir()


def main():
    """Require explicit manual confirmation before invoking the scorer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-run", action="store_true", required=True)
    args = parser.parse_args()
    try:
        run_test(final_run=args.final_run)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
