"""Validation-only checkpoint integrity and reproducibility verification for TV3 (Phase A).

Verifies all 15 Google Drive checkpoints (E5, E6, E7, E8, E12 x seeds 1-3) strictly on the
frozen validation split (`cluster_split.jsonl`, n=1,791). Supports two modes:
  - audit-only: local ZIP/header readability check on Drive checkpoints plus SHA-256 and
    Macro-F1 verification of stored `results/<E>/seed<k>/preds_validation.jsonl` artifacts.
  - run-inference: full PyTorch forward-pass check on validation (T4 Colab / GPU) comparing
    reproduced probabilities and predicted classes against stored `preds_validation.jsonl`
    using tolerance max_prob_diff <= 1e-3 and same_class_share == 1.0.

This module is strictly validation-only and never touches test splits or test labels.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import yaml

from evaluate.metrics import read_preds, score
from train.data import DEFAULT_RAW, load_split_data, sha256_file

TV3_EXPS = ("E5", "E6", "E7", "E8", "E12")
SEEDS = (1, 2, 3)
MAX_PROB_DIFF_TOL = 1e-3
REQUIRED_SAME_CLASS_SHARE = 1.0


def default_ckpt_root() -> str:
    """Return the platform-appropriate Google Drive checkpoint folder."""
    if os.name == "nt":
        return r"G:\My Drive\fsdl_checkpoints"
    return "/content/drive/MyDrive/fsdl_checkpoints"


def inspect_checkpoint_archive(ckpt_path: Path, compute_sha256: bool = False) -> dict:
    """Inspect a PyTorch checkpoint file as a readable ZIP archive without mutating it.

    Input: checkpoint path, optional full-file SHA-256 flag.
    Output: metadata dict with existence, size, ZIP magic, data.pkl presence, and tensor count.
    """
    ckpt_path = Path(ckpt_path)
    out = {
        "path": str(ckpt_path),
        "exists": False,
        "size_bytes": None,
        "size_mib": None,
        "zip_magic_ok": False,
        "zip_valid": False,
        "entry_count": 0,
        "has_data_pkl": False,
        "tensor_entries": 0,
        "sha256": None,
        "error": None,
    }
    if not ckpt_path.exists() or not ckpt_path.is_file():
        out["error"] = f"Missing checkpoint file: {ckpt_path}"
        return out

    out["exists"] = True
    try:
        size_bytes = ckpt_path.stat().st_size
        out["size_bytes"] = int(size_bytes)
        out["size_mib"] = round(size_bytes / (1024.0 * 1024.0), 2)
        with open(ckpt_path, "rb") as f:
            magic = f.read(4)
        out["zip_magic_ok"] = magic == b"PK\x03\x04"

        with zipfile.ZipFile(ckpt_path, "r") as zf:
            names = zf.namelist()
        out["entry_count"] = len(names)
        out["has_data_pkl"] = any(n == "data.pkl" or n.endswith("/data.pkl") for n in names)
        out["tensor_entries"] = sum(1 for n in names if "/data/" in n or n.startswith("data/"))
        out["zip_valid"] = bool(out["zip_magic_ok"] and out["has_data_pkl"] and out["tensor_entries"] > 0)
        if not out["zip_valid"]:
            out["error"] = "Archive missing PyTorch ZIP magic, data.pkl, or tensor storage entries"
        if compute_sha256:
            out["sha256"] = sha256_file(ckpt_path)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def compare_validation_preds(
    new_preds: dict,
    stored_preds: dict,
    tol: float = MAX_PROB_DIFF_TOL,
    min_same_class: float = REQUIRED_SAME_CLASS_SHARE,
) -> dict:
    """Compare newly computed validation predictions against stored preds_validation.jsonl.

    Input: new_preds and stored_preds mapping id -> [p_bearish, p_neutral, p_bullish],
           probability difference tolerance, and minimum class-agreement share.
    Output: dict containing ID-set/order checks, max_prob_diff, same_class_share, and pass flag.
    """
    new_keys = list(new_preds.keys())
    stored_keys = list(stored_preds.keys())
    missing_ids = sorted(set(stored_preds) - set(new_preds))
    extra_ids = sorted(set(new_preds) - set(stored_preds))
    id_set_match = bool(stored_keys) and not missing_ids and not extra_ids
    id_order_match = id_set_match and (new_keys == stored_keys)

    if not id_set_match:
        return {
            "n_stored": len(stored_keys),
            "n_new": len(new_keys),
            "id_set_match": False,
            "id_order_match": False,
            "missing_ids": missing_ids[:10],
            "extra_ids": extra_ids[:10],
            "max_prob_diff": None,
            "mean_prob_diff": None,
            "same_class_share": 0.0,
            "mismatch_count": len(stored_keys),
            "tol": float(tol),
            "min_same_class": float(min_same_class),
            "passed": False,
        }

    abs_diffs = [
        abs(float(a) - float(b))
        for item_id in stored_keys
        for a, b in zip(new_preds[item_id], stored_preds[item_id])
    ]
    class_matches = [
        int(np.argmax(new_preds[item_id])) == int(np.argmax(stored_preds[item_id]))
        for item_id in stored_keys
    ]
    max_prob_diff = float(max(abs_diffs))
    mean_prob_diff = float(np.mean(abs_diffs))
    same_class_share = float(np.mean(class_matches))
    mismatch_count = int(sum(not matched for matched in class_matches))
    passed = bool(id_set_match and max_prob_diff <= tol and same_class_share >= min_same_class)

    return {
        "n_stored": len(stored_keys),
        "n_new": len(new_keys),
        "id_set_match": True,
        "id_order_match": id_order_match,
        "missing_ids": [],
        "extra_ids": [],
        "max_prob_diff": max_prob_diff,
        "mean_prob_diff": mean_prob_diff,
        "same_class_share": same_class_share,
        "mismatch_count": mismatch_count,
        "tol": float(tol),
        "min_same_class": float(min_same_class),
        "passed": passed,
    }


def _load_validation_split(cfg: dict, root: Path) -> list:
    """Load validation examples [(id, text, label)] strictly refusing test splits."""
    dcfg = cfg["data"]
    raw_files = [root / p for p in dcfg.get("raw_files", DEFAULT_RAW)]
    data = load_split_data(
        root / dcfg["split_file"],
        dcfg["split_sha256"],
        raw_files,
        splits=("validation",),
    )
    return data["validation"]


def audit_stored_validation_artifacts(exp: str, seed: int, root: Path, val_cache: dict = None) -> dict:
    """Verify stored validation predictions and run.json metadata for one (exp, seed)."""
    root = Path(root)
    cfg_path = root / "configs" / f"{exp}.yaml"
    run_path = root / "results" / exp / f"seed{seed}" / "run.json"
    preds_path = root / "results" / exp / f"seed{seed}" / "preds_validation.jsonl"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    stored_preds = read_preds(preds_path)

    split_key = (cfg["data"]["split_file"], cfg["data"]["split_sha256"])
    if val_cache is not None and split_key in val_cache:
        val_examples = val_cache[split_key]
    else:
        val_examples = _load_validation_split(cfg, root)
        if val_cache is not None:
            val_cache[split_key] = val_examples

    val_ids = [item_id for item_id, _, _ in val_examples]
    val_gold = {item_id: label for item_id, _, label in val_examples}
    scored = score(stored_preds, val_gold)
    stored_macro = float(run["val_macro_f1"])
    macro_matches = abs(float(scored["macro_f1"]) - round(stored_macro, 4)) <= 1e-4
    id_order_matches_split = list(stored_preds.keys()) == val_ids

    return {
        "config_path": cfg_path.relative_to(root).as_posix(),
        "run_path": run_path.relative_to(root).as_posix(),
        "preds_path": preds_path.relative_to(root).as_posix(),
        "preds_sha256": sha256_file(preds_path),
        "split_file": cfg["data"]["split_file"],
        "split_sha256": cfg["data"]["split_sha256"],
        "n_validation": len(val_ids),
        "id_order_matches_split": id_order_matches_split,
        "stored_val_macro_f1": stored_macro,
        "recomputed_val_macro_f1": scored["macro_f1"],
        "macro_f1_matches_run": macro_matches,
        "run_commit": run.get("commit"),
        "working_tree_dirty": run.get("working_tree_dirty"),
        "gpu": run.get("gpu"),
    }


def run_validation_inference_check(
    exp: str,
    seed: int,
    ckpt_root: Path,
    root: Path,
    device_str: str = "cuda",
    batch_size: int = 64,
    val_cache: dict = None,
) -> dict:
    """Load one Drive checkpoint and check exact validation prediction reproducibility."""
    import torch
    from transformers import AutoTokenizer

    from models.transformer import build_transformer_model, evaluate_transformer, make_transformer_loader

    root = Path(root)
    ckpt_path = Path(ckpt_root) / exp / f"seed{seed}" / "best.pt"
    archive_info = inspect_checkpoint_archive(ckpt_path, compute_sha256=True)
    artifact_info = audit_stored_validation_artifacts(exp, seed, root, val_cache=val_cache)

    if not archive_info["zip_valid"]:
        return {
            "experiment": exp,
            "seed": seed,
            "checkpoint": archive_info,
            "stored_validation": artifact_info,
            "reproduction": None,
            "status": "FAIL",
            "reason": archive_info["error"] or "Unreadable checkpoint archive",
        }

    cfg = yaml.safe_load((root / "configs" / f"{exp}.yaml").read_text(encoding="utf-8"))
    split_key = (cfg["data"]["split_file"], cfg["data"]["split_sha256"])
    val_examples = val_cache[split_key] if val_cache and split_key in val_cache else _load_validation_split(cfg, root)

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    model, _ = build_transformer_model(cfg["model"])
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
    # Dummy label 0 ensures evaluate_transformer never depends on ground-truth labels during forward pass.
    inference_examples = [(item_id, text, 0) for item_id, text, _ in val_examples]
    loader = make_transformer_loader(
        inference_examples,
        tokenizer,
        int(cfg["data"]["max_len"]),
        batch_size=int(batch_size),
        shuffle=False,
        seed=0,
    )
    ids, probs, _, _ = evaluate_transformer(model, loader, device)
    new_preds = {item_id: [round(float(x), 6) for x in prob_row] for item_id, prob_row in zip(ids, probs)}

    stored_preds = read_preds(root / "results" / exp / f"seed{seed}" / "preds_validation.jsonl")
    comparison = compare_validation_preds(new_preds, stored_preds)
    val_gold = {item_id: label for item_id, _, label in val_examples}
    repro_macro_f1 = score(new_preds, val_gold)["macro_f1"]

    del model, state
    if device.type == "cuda":
        torch.cuda.empty_cache()

    status = "PASS" if comparison["passed"] else "FAIL"
    return {
        "experiment": exp,
        "seed": seed,
        "checkpoint": archive_info,
        "stored_validation": artifact_info,
        "reproduction": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "batch_size": int(batch_size),
            "reproduced_val_macro_f1": repro_macro_f1,
            **comparison,
        },
        "status": status,
        "reason": None if status == "PASS" else "Prediction diff > 1e-3 or same_class_share < 1.0",
    }


def _missing_inference_reason() -> str:
    """Return a concise explanation of why local PyTorch inference did not run."""
    missing = []
    for mod in ("torch", "transformers"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        return f"Local environment lacks {', '.join(missing)} (and CUDA GPU); run Colab T4 notebook for O 1-3 inference."
    return "Executed in audit-only mode; run with --mode run-inference on Colab T4 to verify forward-pass parity."


def verify_tv3_checkpoints_validation(
    mode: str,
    ckpt_root: Path,
    root: Path,
    *,
    hash_checkpoints: bool = False,
    device_str: str = "cuda",
    batch_size: int = 64,
) -> dict:
    """Run audit-only or full forward-pass validation verification for all 15 checkpoints."""
    root = Path(root)
    ckpt_root = Path(ckpt_root)
    val_cache = {}
    entries = []
    started_at = datetime.now(timezone.utc).isoformat()

    for exp in TV3_EXPS:
        for seed in SEEDS:
            if mode == "audit-only":
                ckpt_path = ckpt_root / exp / f"seed{seed}" / "best.pt"
                archive_info = inspect_checkpoint_archive(ckpt_path, compute_sha256=hash_checkpoints)
                artifact_info = audit_stored_validation_artifacts(exp, seed, root, val_cache=val_cache)
                entries.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "checkpoint": archive_info,
                        "stored_validation": artifact_info,
                        "reproduction": None,
                        "status": "PENDING_COLAB_T4" if archive_info["zip_valid"] else "FAIL",
                        "reason": _missing_inference_reason() if archive_info["zip_valid"] else archive_info["error"],
                    }
                )
            elif mode == "run-inference":
                entries.append(
                    run_validation_inference_check(
                        exp,
                        seed,
                        ckpt_root,
                        root,
                        device_str=device_str,
                        batch_size=batch_size,
                        val_cache=val_cache,
                    )
                )
            else:
                raise ValueError(f"Unsupported mode {mode!r}; expected 'audit-only' or 'run-inference'")

    readable_count = sum(1 for e in entries if e["checkpoint"]["zip_valid"])
    artifacts_ok_count = sum(
        1
        for e in entries
        if e["stored_validation"]["n_validation"] == 1791
        and e["stored_validation"]["macro_f1_matches_run"]
        and e["stored_validation"]["id_order_matches_split"]
    )
    repro_pass_count = sum(1 for e in entries if e["status"] == "PASS")

    if mode == "audit-only":
        inference_status = "PENDING_COLAB_T4"
        all_passed = False
    else:
        inference_status = "PASS" if repro_pass_count == len(entries) else "FAIL"
        all_passed = repro_pass_count == len(entries)

    return {
        "phase": "Week 6 Phase A (O 1-3 Validation-Only)",
        "split": "validation",
        "mode": mode,
        "ckpt_root": str(ckpt_root),
        "tolerance": {
            "max_prob_diff_lte": MAX_PROB_DIFF_TOL,
            "same_class_share_gte": REQUIRED_SAME_CLASS_SHARE,
        },
        "summary": {
            "total_checkpoints": len(entries),
            "checkpoint_readability_passed": readable_count,
            "validation_artifacts_verified": artifacts_ok_count,
            "inference_reproducibility_passed": repro_pass_count,
            "inference_reproducibility_status": inference_status,
            "all_passed": all_passed,
            "reason": _missing_inference_reason() if mode == "audit-only" else None,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_at,
        "entries": entries,
    }


def main(argv=None) -> int:
    """CLI entrypoint for TV3 Week 6 Phase A validation checkpoint verification."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("audit-only", "run-inference"),
        default="audit-only",
        help="audit-only checks Drive ZIP readability + stored validation artifacts; run-inference runs PyTorch inference",
    )
    parser.add_argument("--ckpt-root", default=default_ckpt_root(), help="Folder containing <E>/seed<k>/best.pt")
    parser.add_argument("--root", default=".", help="Repository root containing configs/, results/, data/")
    parser.add_argument("--out", required=True, help="Output JSON manifest path")
    parser.add_argument("--hash-checkpoints", action="store_true", help="Compute SHA-256 of each best.pt in audit-only")
    parser.add_argument("--batch-size", type=int, default=64, help="Validation inference batch size (guide default: 64)")
    parser.add_argument("--device", default="cuda", help="PyTorch device for run-inference mode")
    args = parser.parse_args(argv)

    manifest = verify_tv3_checkpoints_validation(
        args.mode,
        Path(args.ckpt_root),
        Path(args.root),
        hash_checkpoints=args.hash_checkpoints,
        device_str=args.device,
        batch_size=args.batch_size,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = manifest["summary"]
    print(
        f"wrote {out_path} | readable={summary['checkpoint_readability_passed']}/15 "
        f"artifacts={summary['validation_artifacts_verified']}/15 "
        f"repro={summary['inference_reproducibility_passed']}/15 "
        f"status={summary['inference_reproducibility_status']}"
    )
    if args.mode == "run-inference" and not summary["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
