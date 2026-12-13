"""Validation-only robustness runner and artifact validator for TV3 (Week 6 Phase C).

Follows docs/guides/TV3-tuan6.md using evaluate/robustness.py (PR #48) on the frozen
validation split (`cluster_split.jsonl`, n=1,791) with perturbation seed=1 so every
perturbed headline is identical to TV2's E1-E4/E13 runs.

Modes:
  - run-transformer: runs robustness_report on E5, E6, E7, E8, E12 (seeds 1-3) on GPU,
    writes `<out-dir>/<E>_validation.json` and per-ID `<out-dir>/<E>/seed<k>/preds_<kind>.jsonl`.
  - run-e11: optional Qwen2.5-7B P2 robustness run (single run, seed1).
  - validate: pure-Python/NumPy check verifying `<E>_validation.json`, per-ID JSONL files,
    share_text_changed parity vs E2_validation.json, clean_macro_f1 parity vs run.json,
    and zero text leakage.

Strictly validation-only: never touches test splits or test labels.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

from evaluate.metrics import read_preds
from evaluate.robustness import KINDS, robustness_report
from train.data import DEFAULT_RAW, load_split_data, sha256_file

TV3_TRANSFORMER_EXPS = ("E5", "E6", "E7", "E8", "E12")
SEEDS = (1, 2, 3)
CLEAN_F1_TOL = 0.002
E11_STORED_VAL_F1 = 0.7934


def make_predict_fn(model, tokenizer, max_len: int, device, batch_size: int = 64):
    """Build {id: text} -> {id: [p_bearish, p_neutral, p_bullish]} predictor using dummy label 0."""
    from models.transformer import evaluate_transformer, make_transformer_loader

    def predict(texts):
        examples = [(item_id, text, 0) for item_id, text in texts.items()]
        loader = make_transformer_loader(
            examples,
            tokenizer,
            int(max_len),
            batch_size=int(batch_size),
            shuffle=False,
            seed=0,
        )
        ids, probs, _, _ = evaluate_transformer(model, loader, device)
        return {item_id: [float(x) for x in prob_row] for item_id, prob_row in zip(ids, probs)}

    return predict


def _git_clean_commit(root: Path, require_clean_git: bool = True) -> str:
    """Return current HEAD commit SHA after optionally checking clean tracked tree."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if require_clean_git:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            text=True,
        ).strip()
        if dirty:
            raise RuntimeError(f"Tracked working tree is dirty; refusing GPU robustness run:\n{dirty}")
    return commit


def run_transformer_robustness(
    exp: str,
    seeds=SEEDS,
    ckpt_root: Path = Path("/content/drive/MyDrive/fsdl_checkpoints"),
    out_dir: Path = Path("/content/robustness_out"),
    root: Path = Path("."),
    *,
    perturb_seed: int = 1,
    repetitions: int = 1000,
    device_str: str = "cuda",
    batch_size: int = 64,
    require_clean_git: bool = True,
) -> Path:
    """Run validation robustness for one Transformer experiment across its seeds (docs/guides/TV3-tuan6.md)."""
    import torch
    from transformers import AutoTokenizer

    from models.transformer import build_transformer_model

    root = Path(root)
    ckpt_root = Path(ckpt_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    commit = _git_clean_commit(root, require_clean_git=require_clean_git)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    cfg = yaml.safe_load((root / "configs" / f"{exp}.yaml").read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    val = load_split_data(
        root / dcfg["split_file"],
        dcfg["split_sha256"],
        [root / p for p in dcfg.get("raw_files", DEFAULT_RAW)],
        splits=("validation",),
    )["validation"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])

    out = {
        "experiment": exp,
        "split": "validation",
        "commit": commit,
        "gpu": gpu_name,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": {},
    }
    for seed in seeds:
        ckpt = ckpt_root / exp / f"seed{seed}" / "best.pt"
        model, _ = build_transformer_model(cfg["model"])
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(device).eval()

        report = robustness_report(
            make_predict_fn(model, tokenizer, int(dcfg["max_len"]), device, batch_size=batch_size),
            val,
            kinds=KINDS,
            seed=perturb_seed,
            repetitions=repetitions,
            preds_dir=out_dir / exp / f"seed{seed}",
        )
        run = json.loads((root / "results" / exp / f"seed{seed}" / "run.json").read_text(encoding="utf-8"))
        stored = round(float(run["val_macro_f1"]), 4)
        diff = abs(float(report["clean_macro_f1"]) - stored)
        print(f"{exp} seed{seed}: clean {report['clean_macro_f1']:.4f} vs stored {stored:.4f} (diff={diff:.4f})")
        if diff > CLEAN_F1_TOL:
            raise RuntimeError(
                f"{exp} seed{seed}: clean_macro_f1 {report['clean_macro_f1']} differs from stored {stored} by {diff:.4f} > {CLEAN_F1_TOL}"
            )
        out["seeds"][str(seed)] = {
            "provenance": {
                "experiment": exp,
                "seed": int(seed),
                "checkpoint_sha256": sha256_file(ckpt),
                "validation_run_commit": run.get("commit"),
                "validation_run_dirty": run.get("working_tree_dirty"),
                "val_macro_f1": run["val_macro_f1"],
            },
            **report,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    out_path = out_dir / f"{exp}_validation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def run_e11_robustness(
    out_dir: Path = Path("/content/robustness_out"),
    root: Path = Path("."),
    *,
    kinds=KINDS,
    perturb_seed: int = 1,
    repetitions: int = 1000,
    require_clean_git: bool = True,
) -> Path:
    """Optional Qwen2.5-7B P2 validation robustness runner (Section 3 of docs/guides/TV3-tuan6.md)."""
    import torch
    from models.llm_soft_labels import build_qwen_scorer, load_p2_prompt_template

    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_clean_commit(root, require_clean_git=require_clean_git)

    template, llm_cfg = load_p2_prompt_template()
    score_prompt = build_qwen_scorer(llm_cfg["model"])
    labels = ("bearish", "neutral", "bullish")

    def qwen_predict(texts):
        preds = {}
        for item_id, text in texts.items():
            probs, _mass, _top10, _logp = score_prompt(template.format(text=text))
            preds[item_id] = [float(probs[label]) for label in labels]
        return preds

    dcfg = yaml.safe_load((root / "configs" / "E5.yaml").read_text(encoding="utf-8"))["data"]
    val = load_split_data(
        root / dcfg["split_file"],
        dcfg["split_sha256"],
        [root / p for p in dcfg.get("raw_files", DEFAULT_RAW)],
        splits=("validation",),
    )["validation"]
    started_at = datetime.now(timezone.utc).isoformat()
    report = robustness_report(
        qwen_predict,
        val,
        kinds=kinds,
        seed=perturb_seed,
        repetitions=repetitions,
        preds_dir=out_dir / "E11" / "seed1",
    )
    diff = abs(float(report["clean_macro_f1"]) - E11_STORED_VAL_F1)
    if diff > CLEAN_F1_TOL:
        raise RuntimeError(
            f"E11 clean_macro_f1 {report['clean_macro_f1']} differs from stored {E11_STORED_VAL_F1} by {diff:.4f} > {CLEAN_F1_TOL}"
        )

    out = {
        "experiment": "E11",
        "split": "validation",
        "commit": commit,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": {
            "1": {
                "provenance": {
                    "experiment": "E11",
                    "seed": 1,
                    "model": llm_cfg["model"]["name"],
                    "quantization": llm_cfg["model"]["quantization"],
                    "prompt": "P2",
                    "prompt_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
                    "val_macro_f1": E11_STORED_VAL_F1,
                },
                **report,
            }
        },
    }
    out_path = out_dir / "E11_validation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return out_path


def _contains_forbidden_text_key(obj) -> bool:
    """Return True if any nested dict contains 'text' or 'headline' keys."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in ("text", "headline", "title", "url"):
                return True
            if _contains_forbidden_text_key(v):
                return True
    elif isinstance(obj, list):
        return any(_contains_forbidden_text_key(item) for item in obj)
    return False


def _validate_preds_jsonl_file(path: Path, expected_ids: set) -> dict:
    """Validate one per-ID robustness JSONL file has valid probs, matching IDs, and no text fields."""
    if not path.exists():
        raise FileNotFoundError(f"Missing per-ID robustness predictions: {path}")
    preds = read_preds(path)
    if set(preds) != expected_ids:
        raise ValueError(
            f"{path}: expected {len(expected_ids)} IDs, got {len(preds)} "
            f"(missing={len(expected_ids - set(preds))}, extra={len(set(preds) - expected_ids)})"
        )
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row.keys()) != {"id", "probs"}:
                raise ValueError(f"{path}: row keys must be exactly {{'id', 'probs'}}, got {sorted(row.keys())}")
    return preds


def validate_robustness_outputs(
    experiments=TV3_TRANSFORMER_EXPS,
    robustness_root: Path = Path("results/robustness"),
    *,
    results_root: Path = Path("results"),
    reference_json: Path = Path("results/robustness/E2_validation.json"),
    expected_seeds=SEEDS,
    expected_n: int = 1791,
    perturb_seed: int = 1,
) -> dict:
    """Independently validate TV3 robustness JSON reports and per-ID JSONL prediction files."""
    robustness_root = Path(robustness_root)
    results_root = Path(results_root)
    ref_data = json.loads(Path(reference_json).read_text(encoding="utf-8"))
    ref_seed1 = next(iter(ref_data["seeds"].values()))
    expected_share_changed = {k: ref_seed1["kinds"][k]["share_text_changed"] for k in KINDS}

    summary = {
        "experiments": list(experiments),
        "expected_share_text_changed": expected_share_changed,
        "verified_runs": 0,
        "verified_jsonl_files": 0,
        "results": {},
    }

    for exp in experiments:
        report_path = robustness_root / f"{exp}_validation.json"
        if not report_path.exists():
            raise FileNotFoundError(f"Missing robustness report: {report_path}")
        data = json.loads(report_path.read_text(encoding="utf-8"))
        if _contains_forbidden_text_key(data):
            raise ValueError(f"{report_path}: contains forbidden text/headline/url field")
        if data.get("split") != "validation":
            raise ValueError(f"{report_path}: expected split='validation', got {data.get('split')!r}")

        seeds_to_check = (1,) if exp == "E11" else tuple(expected_seeds)
        exp_drops = {k: [] for k in KINDS}
        for seed in seeds_to_check:
            s_key = str(seed)
            if s_key not in data.get("seeds", {}):
                raise ValueError(f"{report_path}: missing seed {s_key}")
            s_entry = data["seeds"][s_key]
            if int(s_entry.get("n", -1)) != expected_n:
                raise ValueError(f"{report_path} seed {seed}: expected n={expected_n}, got {s_entry.get('n')}")
            if int(s_entry.get("seed", -1)) != perturb_seed:
                raise ValueError(
                    f"{report_path} seed {seed}: expected perturb_seed={perturb_seed}, got {s_entry.get('seed')}"
                )

            if exp == "E11":
                stored_f1 = E11_STORED_VAL_F1
                expected_preds_path = results_root / "E11" / "P2" / "preds_validation.jsonl"
            else:
                run = json.loads((results_root / exp / f"seed{seed}" / "run.json").read_text(encoding="utf-8"))
                stored_f1 = round(float(run["val_macro_f1"]), 4)
                expected_preds_path = results_root / exp / f"seed{seed}" / "preds_validation.jsonl"

            clean_f1 = float(s_entry["clean_macro_f1"])
            if abs(clean_f1 - stored_f1) > CLEAN_F1_TOL:
                raise ValueError(
                    f"{report_path} seed {seed}: clean_macro_f1={clean_f1} differs from stored={stored_f1} > {CLEAN_F1_TOL}"
                )

            expected_ids = set(read_preds(expected_preds_path))
            seed_dir = robustness_root / exp / f"seed{seed}"
            _validate_preds_jsonl_file(seed_dir / "preds_clean.jsonl", expected_ids)
            summary["verified_jsonl_files"] += 1

            for kind in KINDS:
                if kind not in s_entry.get("kinds", {}):
                    raise ValueError(f"{report_path} seed {seed}: missing kind {kind!r}")
                k_entry = s_entry["kinds"][kind]
                if k_entry["share_text_changed"] != expected_share_changed[kind]:
                    raise ValueError(
                        f"{report_path} seed {seed} {kind}: share_text_changed={k_entry['share_text_changed']} "
                        f"!= expected {expected_share_changed[kind]}"
                    )
                _validate_preds_jsonl_file(seed_dir / f"preds_{kind}.jsonl", expected_ids)
                summary["verified_jsonl_files"] += 1
                exp_drops[kind].append(float(k_entry["stats"]["difference_b_minus_a"]))

            summary["verified_runs"] += 1

        summary["results"][exp] = {
            kind: round(sum(vals) / len(vals), 4) for kind, vals in exp_drops.items()
        }

    return summary


def main(argv=None) -> int:
    """CLI entrypoint for TV3 Week 6 Phase C validation robustness execution and validation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("run-transformer", "run-e11", "validate"),
        required=True,
    )
    parser.add_argument("--experiments", nargs="+", default=list(TV3_TRANSFORMER_EXPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--ckpt-root", default="/content/drive/MyDrive/fsdl_checkpoints")
    parser.add_argument("--out-dir", default="/content/robustness_out")
    parser.add_argument("--robustness-root", default="results/robustness")
    parser.add_argument("--root", default=".")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--perturb-seed", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1000)
    args = parser.parse_args(argv)

    if args.mode == "run-transformer":
        for exp in args.experiments:
            run_transformer_robustness(
                exp,
                seeds=tuple(args.seeds),
                ckpt_root=Path(args.ckpt_root),
                out_dir=Path(args.out_dir),
                root=Path(args.root),
                perturb_seed=args.perturb_seed,
                repetitions=args.repetitions,
                device_str=args.device,
                batch_size=args.batch_size,
            )
    elif args.mode == "run-e11":
        run_e11_robustness(
            out_dir=Path(args.out_dir),
            root=Path(args.root),
            perturb_seed=args.perturb_seed,
            repetitions=args.repetitions,
        )
    elif args.mode == "validate":
        res = validate_robustness_outputs(
            experiments=tuple(args.experiments),
            robustness_root=Path(args.robustness_root),
            results_root=Path(args.root) / "results",
            reference_json=Path(args.root) / "results" / "robustness" / "E2_validation.json",
            expected_seeds=tuple(args.seeds),
            perturb_seed=args.perturb_seed,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
