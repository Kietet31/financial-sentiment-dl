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

Other models (TV3) call robustness_report(predict_fn, examples, ...) with their own predict function.
"""
import argparse
import json
import random
import re
from pathlib import Path

from evaluate.metrics import score
from evaluate.stats import compare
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


def robustness_report(predict_fn, examples, kinds=KINDS, seed=1, repetitions=1000):
    """Compare predictions on clean and perturbed text.

    Input: predict_fn({id: text}) -> {id: probs}; examples = [(id, text, label index), ...] from
    validation; kinds to run; seed for the perturbations and the bootstrap.
    Output: {"n", "clean_macro_f1", "kinds": {kind: {...}}}. For each kind: share of headlines whose text
    changed, Macro-F1 on perturbed text, drop = perturbed - clean (negative = worse) with its paired
    bootstrap 95% CI, and the share of predictions that changed class.
    """
    texts = {i: t for i, t, _ in examples}
    gold = {i: y for i, _, y in examples}
    clean = predict_fn(texts)
    report = {"n": len(examples), "seed": seed, "clean_macro_f1": score(clean, gold)["macro_f1"], "kinds": {}}
    for kind in kinds:
        new_texts = perturb(texts, kind, seed)
        pert = predict_fn(new_texts)
        stats = compare(clean, pert, gold, repetitions=repetitions, seed=seed)
        report["kinds"][kind] = {
            "share_text_changed": round(sum(new_texts[i] != texts[i] for i in texts) / len(texts), 4),
            "share_prediction_changed": round(flip_rate(clean, pert), 4),
            "stats": stats,
        }
    return report


def run_rnn(experiment, seeds, root=".", kinds=KINDS, perturb_seed=1, repetitions=1000, device="cpu"):
    """Run the report for one RNN/CNN experiment over its training seeds (validation only)."""
    from scripts.predict_test_rnn import load_model, predict
    from train.data import DEFAULT_RAW, load_split_data
    root = Path(root)
    out = {"experiment": experiment, "split": "validation", "seeds": {}}
    for seed in seeds:
        model, vocab, cfg, prov = load_model(experiment, seed, root, device)
        data = load_split_data(root / cfg["data"]["split_file"], cfg["data"]["split_sha256"],
                               [root / p for p in cfg["data"].get("raw_files", DEFAULT_RAW)],
                               splits=("validation",))
        report = robustness_report(lambda texts: predict(model, vocab, cfg, texts, device),
                                   data["validation"], kinds, perturb_seed, repetitions)
        out["seeds"][str(seed)] = {"provenance": prov, **report}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", required=True, help="E1, E2, E3, E4 or E13")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="training seeds")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--perturb-seed", type=int, default=1)
    parser.add_argument("--root", default=".", help="folder holding configs/, results/, checkpoints/, data/")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = run_rnn(args.experiment, args.seeds, args.root, args.kinds, args.perturb_seed)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
