"""Robustness perturbations and report: how much does Macro-F1 fall when the headline text is changed?

Four seeded perturbations, one change each (AGENTS.md rule 4):
  typo    - misspell some words (swap two inner letters, drop one, or double one); first letter kept;
            URLs, $tickers and all-caps words are never touched;
  ticker  - replace every ticker ($AAPL or a bare symbol in LARGE_CAPS) with a different ticker;
  upper   - the whole headline in UPPER CASE;
  lower   - the whole headline in lower case.
Every change depends only on (seed, kind, id), so it does not depend on the order of the data.
Models that map tickers to <ticker> (the RNN/CNN tokenizer) should not react to `ticker`;
a Transformer can. That difference is part of what this set measures.

Validation only before week 6 (AGENTS.md rule 1): the CLI reads texts through train.data.load_split_data,
which refuses the test split. Usage (RNN/CNN models, checkpoints from checkpoints/<E>/seed<k>/best.pt):

    python -m evaluate.robustness --experiment E2 --seeds 1 2 3 --out results/robustness/E2_validation.json

This also writes per-ID predictions to results/robustness/<E>/seed<k>/preds_{clean,<kind>}.jsonl. Compare the
drops of two models (only the comparisons pre-registered in context/decisions.md, 10/12):

    python -m evaluate.robustness --compare E2 E5 --kinds typo ticker --out results/robustness/compare_E5_E2.json

Other models (TV3) call robustness_report(predict_fn, examples, ...) with their own predict function.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import yaml

from evaluate.metrics import read_preds, score, validation_gold
from evaluate.stats import compare, macro_f1
from models.tokenizer import BARE_CAPS_RE, DOLLAR_TICKER_RE, LARGE_CAPS

KINDS = ("typo", "ticker", "upper", "lower")
TICKER_POOL = sorted(LARGE_CAPS)
# One pass over the text: group 1 = URL, group 2 = $ticker (both left alone), group 3 = word of 4+ letters.
TYPO_RE = re.compile(r"(https?://\S+|www\.\S+)|(\$[A-Za-z]{1,6}(?:\.[A-Za-z]{1,2})?)|([A-Za-z]{4,})")


def rng_for(seed, kind, item_id):
    """Return a random generator that depends only on seed, kind and id (same result in any order)."""
    return random.Random(f"{seed}|{kind}|{item_id}")


def misspell(word, rng):
    """Return `word` with one inner edit (swap two neighbouring letters, drop one, or double one).

    The first and last letters stay, so the edit is a plausible typing slip.
    """
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap":
        i = rng.randrange(1, len(word) - 2)             # swaps word[i], word[i+1]; last letter stays
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + word[i + 1:] if op == "drop" else word[:i + 1] + word[i:]


def add_typos(text, rng, rate=0.15):
    """Misspell each plain word (4+ letters, not all caps) with probability `rate`; keep URLs and tickers."""
    def edit(match):
        word = match.group(3)
        if word is None or word.isupper() or rng.random() >= rate:
            return match.group(0)
        return misspell(word, rng)
    return TYPO_RE.sub(edit, text)


def swap_tickers(text, rng):
    """Replace each distinct ticker in the text with a different symbol from TICKER_POOL.

    The same symbol maps to the same new symbol inside one headline; text without tickers is unchanged.
    """
    mapping = {}

    def new_symbol(old):
        if old not in mapping:
            mapping[old] = rng.choice([s for s in TICKER_POOL if s != old])
        return mapping[old]

    text = DOLLAR_TICKER_RE.sub(lambda m: "$" + new_symbol(m.group()[1:].upper()), text)
    return BARE_CAPS_RE.sub(lambda m: new_symbol(m.group()) if m.group() in LARGE_CAPS else m.group(), text)


def perturb_text(text, kind, rng):
    """Apply one perturbation `kind` (see KINDS) to a headline."""
    if kind == "typo":
        return add_typos(text, rng)
    if kind == "ticker":
        return swap_tickers(text, rng)
    if kind == "upper":
        return text.upper()
    if kind == "lower":
        return text.lower()
    raise ValueError(f"Unknown perturbation {kind!r}; use one of {KINDS}")


def perturb(texts, kind, seed):
    """Perturb a dict id -> text. Output: dict id -> new text, same ids, same order."""
    return {i: perturb_text(t, kind, rng_for(seed, kind, i)) for i, t in texts.items()}


def flip_rate(clean, perturbed):
    """Share of ids whose predicted class differs between two {id: probs} maps."""
    pick = lambda p: max(range(len(p)), key=p.__getitem__)
    return sum(pick(clean[i]) != pick(perturbed[i]) for i in clean) / len(clean)


def write_preds(path, preds):
    """Write {"id", "probs"} lines (ids and numbers only, never text); probs rounded to 6 decimals."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, p in preds.items():
            f.write(json.dumps({"id": i, "probs": [round(float(x), 6) for x in p]}) + "\n")


def robustness_report(predict_fn, examples, kinds=KINDS, seed=1, repetitions=1000, preds_dir=None):
    """Compare predictions on clean and perturbed text.

    Input: predict_fn({id: text}) -> {id: probs}; examples = [(id, text, label index), ...] from
    validation; kinds to run; seed for the perturbations and the bootstrap; optional preds_dir.
    Output: {"n", "clean_macro_f1", "kinds": {kind: {...}}}. For each kind: share of headlines whose text
    changed, Macro-F1 on perturbed text, drop = perturbed - clean (negative = worse) with its paired
    bootstrap 95% CI, and the share of predictions that changed class.
    With preds_dir, also writes preds_clean.jsonl and preds_<kind>.jsonl there (needed by compare_drops).
    """
    texts = {i: t for i, t, _ in examples}
    gold = {i: y for i, _, y in examples}
    clean = predict_fn(texts)
    if preds_dir is not None:
        write_preds(Path(preds_dir) / "preds_clean.jsonl", clean)
    report = {"n": len(examples), "seed": seed, "clean_macro_f1": score(clean, gold)["macro_f1"], "kinds": {}}
    for kind in kinds:
        new_texts = perturb(texts, kind, seed)
        pert = predict_fn(new_texts)
        if preds_dir is not None:
            write_preds(Path(preds_dir) / f"preds_{kind}.jsonl", pert)
        stats = compare(clean, pert, gold, repetitions=repetitions, seed=seed)
        report["kinds"][kind] = {
            "share_text_changed": round(sum(new_texts[i] != texts[i] for i in texts) / len(texts), 4),
            "share_prediction_changed": round(flip_rate(clean, pert), 4),
            "stats": stats,
        }
    return report


def compare_drops(a_clean, a_pert, b_clean, b_pert, gold, repetitions=1000, seed=1):
    """Paired bootstrap of the difference in robustness drops between models A and B.

    drop(m) = Macro-F1(m, perturbed) - Macro-F1(m, clean); result = drop(B) - drop(A) (negative = B drops more).
    Each replicate resamples one set of ids and applies it to all four prediction maps (context/decisions.md 10/12).
    Output: {"n", "drop_a", "drop_b", "difference_b_minus_a", "bootstrap": {"repetitions", "seed", "ci95_percentile"}}.
    """
    maps = (a_clean, a_pert, b_clean, b_pert)
    if not gold or any(set(m) != set(gold) for m in maps):
        raise ValueError("Gold and all four prediction maps must have the same nonempty ID set")
    ids = sorted(gold)
    y = np.asarray([gold[i] for i in ids])
    ac, ap, bc, bp = (np.asarray([int(np.argmax(m[i])) for i in ids]) for m in maps)

    def diff(ix):
        return (macro_f1(y[ix], bp[ix]) - macro_f1(y[ix], bc[ix])) - (macro_f1(y[ix], ap[ix]) - macro_f1(y[ix], ac[ix]))

    full = np.arange(len(ids))
    rng = np.random.default_rng(seed)
    samples = [diff(rng.integers(0, len(ids), size=len(ids))) for _ in range(repetitions)]
    return {"n": len(ids),
            "drop_a": macro_f1(y, ap) - macro_f1(y, ac),
            "drop_b": macro_f1(y, bp) - macro_f1(y, bc),
            "difference_b_minus_a": diff(full),
            "bootstrap": {"repetitions": repetitions, "seed": seed,
                          "ci95_percentile": np.percentile(samples, [2.5, 97.5]).tolist()}}


def seed_dirs(preds_root, experiment):
    """Return {seed: folder} for results/robustness/<E>/seed<k>/; empty dict if none."""
    base = Path(preds_root) / experiment
    return {int(d.name[4:]): d for d in sorted(base.glob("seed*")) if d.is_dir()} if base.is_dir() else {}


def compare_runs(a, b, kind, gold, preds_root="results/robustness", repetitions=1000, seed=1):
    """Compare drop(B) - drop(A) for one perturbation kind, seed k with seed k.

    A model with a single run (E11) is paired with every seed of the other model.
    Output: {"a", "b", "kind", "pairs": [{"seed_a", "seed_b", ...compare_drops...}], "all_seeds_exclude_zero"}.
    """
    dirs = {m: seed_dirs(preds_root, m) for m in (a, b)}
    for m, d in dirs.items():
        if not d:
            raise FileNotFoundError(f"No per-ID robustness predictions for {m} under {preds_root}")
    if len(dirs[a]) == 1 or len(dirs[b]) == 1:
        many = dirs[b] if len(dirs[a]) == 1 else dirs[a]
        pairs = [(next(iter(dirs[a])) if len(dirs[a]) == 1 else k, next(iter(dirs[b])) if len(dirs[b]) == 1 else k)
                 for k in many]
    else:
        if set(dirs[a]) != set(dirs[b]):
            raise ValueError(f"Seeds differ: {a} {sorted(dirs[a])}, {b} {sorted(dirs[b])}")
        pairs = [(k, k) for k in dirs[a]]
    out = {"a": a, "b": b, "kind": kind, "pairs": []}
    for sa, sb in pairs:
        da, db = dirs[a][sa], dirs[b][sb]
        res = compare_drops(read_preds(da / "preds_clean.jsonl"), read_preds(da / f"preds_{kind}.jsonl"),
                            read_preds(db / "preds_clean.jsonl"), read_preds(db / f"preds_{kind}.jsonl"),
                            gold, repetitions, seed)
        out["pairs"].append({"seed_a": sa, "seed_b": sb, **res})
    out["all_seeds_exclude_zero"] = all(lo > 0 or hi < 0 for lo, hi in
                                        (p["bootstrap"]["ci95_percentile"] for p in out["pairs"]))
    return out


def run_rnn(experiment, seeds, root=".", kinds=KINDS, perturb_seed=1, repetitions=1000, device="cpu",
            preds_root=None):
    """Run the report for one RNN/CNN experiment over its training seeds (validation only).

    With preds_root, per-ID predictions go to <preds_root>/<experiment>/seed<k>/preds_<kind>.jsonl.
    """
    from scripts.predict_test_rnn import load_model, predict
    from train.data import DEFAULT_RAW, load_split_data
    root = Path(root)
    out = {"experiment": experiment, "split": "validation", "seeds": {}}
    for seed in seeds:
        model, vocab, cfg, prov = load_model(experiment, seed, root, device)
        data = load_split_data(root / cfg["data"]["split_file"], cfg["data"]["split_sha256"],
                               [root / p for p in cfg["data"].get("raw_files", DEFAULT_RAW)],
                               splits=("validation",))
        preds_dir = Path(preds_root) / experiment / f"seed{seed}" if preds_root else None
        report = robustness_report(lambda texts: predict(model, vocab, cfg, texts, device),
                                   data["validation"], kinds, perturb_seed, repetitions, preds_dir)
        out["seeds"][str(seed)] = {"provenance": prov, **report}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", help="E1, E2, E3, E4 or E13 (run mode)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="training seeds")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--perturb-seed", type=int, default=1)
    parser.add_argument("--root", default=".", help="folder holding configs/, results/, checkpoints/, data/")
    parser.add_argument("--preds-root", default="results/robustness", help="where per-ID predictions are written/read")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare mode: drop(B) - drop(A)")
    parser.add_argument("--gold-config", default="configs/E2.yaml", help="config whose validation split gives gold")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.compare:
        cfg = yaml.safe_load((Path(args.root) / args.gold_config).read_text(encoding="utf-8"))
        gold = validation_gold(cfg, args.root)
        out = [compare_runs(*args.compare, kind, gold, args.preds_root) for kind in args.kinds]
    elif args.experiment:
        out = run_rnn(args.experiment, args.seeds, args.root, args.kinds, args.perturb_seed,
                      preds_root=args.preds_root)
    else:
        parser.error("give --experiment (run) or --compare A B")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
