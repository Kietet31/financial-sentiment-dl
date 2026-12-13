"""Official Stage A test-prediction runner, packager, and ZIP verifier for TV3 (docs/guides/TV3-tuan6-test.md).

Implements Cells 1-6 for TV3 test deliverables:
  - 42 Transformer files: E5, E6, E7, E12 x seeds 1..3 x {T1, T2, T3}; E8 x seeds 1..3 x {T1, T2} (never T3).
  - 3 LLM files: E11 (Qwen/Qwen2.5-7B-Instruct, P2, NF4 4-bit) x seed1 x {T1, T2, T3}.
  - 16 provenance.json files + results/test/TV3_SHA256SUMS + tv3_test_preds.zip.

Strict safeguards:
  - Never reads, prints, scores, or saves test labels (drops _label immediately on load_test_set).
  - Enforces RUN_ONCE semantics via write_preds_once (refuses to overwrite existing prediction files).
  - Never stores headline texts, titles, URLs, or LLM top10 tokens.
  - Supports safe Colab resume (--resume) only for missing files/seeds without altering completed files.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import yaml

from evaluate.metrics import read_preds
from evaluate.test_sets import CLUSTER, EXPECTED_HASHES, load_test_set
from scripts.verify_tv3_checkpoints_val import run_validation_inference_check
from train.data import LABELS, load_split, sha256_file

TV3_EXPS = ("E5", "E6", "E7", "E8", "E12")
SEEDS = (1, 2, 3)
TV3_MATRIX = {
    "E5": ("T1", "T2", "T3"),
    "E6": ("T1", "T2", "T3"),
    "E7": ("T1", "T2", "T3"),
    "E8": ("T1", "T2"),
    "E11": ("T1", "T2", "T3"),
    "E12": ("T1", "T2", "T3"),
}
EXPECTED_TV3_FILE_COUNT = 45
EXPECTED_PROVENANCE_COUNT = 16
EXPECTED_SET_COUNTS = {"T1": 1791, "T2": 300, "T3": 2264}


def expected_tv3_matrix() -> list:
    """Return ordered [(exp, seed, test_set), ...] of length 45 matching evaluate.run_test.MATRIX."""
    items = [
        (exp, int(seed), name)
        for exp in TV3_EXPS
        for seed in SEEDS
        for name in TV3_MATRIX[exp]
    ]
    items.extend([("E11", 1, name) for name in TV3_MATRIX["E11"]])
    if any(exp == "E8" and name == "T3" for exp, _seed, name in items):
        raise AssertionError("E8 must never evaluate on T3 (PhraseBank)")
    if len(items) != EXPECTED_TV3_FILE_COUNT:
        raise AssertionError(f"Expected {EXPECTED_TV3_FILE_COUNT} TV3 files, got {len(items)}")
    return items


def write_preds_once(path: Path, preds: dict) -> None:
    """Write {"id", "probs"} JSONL once; refuse if target file already exists."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; Stage A test predictions are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for item_id, probs in preds.items():
            f.write(json.dumps({"id": item_id, "probs": [round(float(x), 6) for x in probs]}) + "\n")


def load_test_texts_only(names=("T1", "T2", "T3"), root: Path = Path(".")) -> dict:
    """Load test texts via evaluate.test_sets.load_test_set and drop labels immediately."""
    texts = {}
    for name in names:
        rows = load_test_set(name, Path(root))
        texts[name] = {item_id: text for item_id, (text, _label) in rows.items()}
    return texts


def _git_clean_commit(root: Path, require_clean_git: bool = True) -> str:
    """Return current HEAD SHA after verifying clean tracked git tree."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if require_clean_git:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            text=True,
        ).strip()
        if dirty:
            raise RuntimeError(f"Tracked working tree is dirty; refusing Stage A test run:\n{dirty}")
    return commit


def _assert_out_dir_layout(out_dir: Path) -> Path:
    """Ensure out_dir ends with results/test so relative paths match TV3_SHA256SUMS."""
    out_dir = Path(out_dir)
    if out_dir.parts[-2:] != ("results", "test"):
        raise ValueError(f"out_dir must end with 'results/test', got: {out_dir}")
    return out_dir.parent.parent


def run_check_validation(
    ckpt_root: Path,
    root: Path = Path("."),
    *,
    device_str: str = "cuda",
    batch_size: int = 64,
) -> dict:
    """Execute Cell 3 validation reproducibility checks for all 15 TV3 checkpoints."""
    checks = {}
    val_cache = {}
    failed = []
    for exp in TV3_EXPS:
        for seed in SEEDS:
            res = run_validation_inference_check(
                exp,
                seed,
                Path(ckpt_root),
                Path(root),
                device_str=device_str,
                batch_size=batch_size,
                val_cache=val_cache,
            )
            repro = res.get("reproduction") or {}
            checks[(exp, seed)] = {
                "max_prob_diff": repro.get("max_prob_diff"),
                "same_class_share": repro.get("same_class_share"),
                "checkpoint_sha256": res["checkpoint"].get("sha256"),
            }
            if res["status"] != "PASS":
                failed.append((exp, seed, repro.get("max_prob_diff"), repro.get("same_class_share")))
    if failed:
        raise RuntimeError(f"Validation reproducibility failed for: {failed}")
    return checks


def run_transformer_test_predictions(
    *,
    group_freeze: str,
    ckpt_root: Path,
    out_dir: Path,
    root: Path = Path("."),
    device_str: str = "cuda",
    batch_size: int = 64,
    resume: bool = False,
    require_clean_git: bool = True,
) -> list:
    """Execute Cell 3 check + Cell 4 Transformer test predictions (42 files + 15 provenance.json)."""
    if not group_freeze or not group_freeze.strip():
        raise ValueError("GROUP_FREEZE confirmation string must be non-empty before writing test predictions")

    import torch
    import transformers
    from transformers import AutoTokenizer

    from evaluate.run_test import MATRIX as RUN_TEST_MATRIX
    from models.transformer import build_transformer_model, evaluate_transformer, make_transformer_loader

    for exp in TV3_EXPS:
        assert RUN_TEST_MATRIX[exp] == TV3_MATRIX[exp], f"MATRIX drift for {exp}"

    root = Path(root)
    _assert_out_dir_layout(out_dir)
    commit = _git_clean_commit(root, require_clean_git=require_clean_git)
    checks = run_check_validation(ckpt_root, root, device_str=device_str, batch_size=batch_size)

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    texts_by_set = load_test_texts_only(("T1", "T2", "T3"), root=root)
    print({name: len(rows) for name, rows in texts_by_set.items()})

    records = []
    for exp in TV3_EXPS:
        cfg = yaml.safe_load((root / "configs" / f"{exp}.yaml").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_name"])
        for seed in SEEDS:
            seed_dir = Path(out_dir) / exp / f"seed{seed}"
            prov_path = seed_dir / "provenance.json"
            existing = {name: (seed_dir / f"preds_{name}.jsonl").exists() for name in TV3_MATRIX[exp]}
            if all(existing.values()) and prov_path.exists():
                if not resume:
                    raise FileExistsError(f"{seed_dir} already has completed test predictions (write-once)")
                records.append(json.loads(prov_path.read_text(encoding="utf-8")))
                continue
            if any(existing.values()) and not resume:
                raise FileExistsError(f"Partial test files already exist under {seed_dir}; pass --resume to continue")

            ckpt = Path(ckpt_root) / exp / f"seed{seed}" / "best.pt"
            model, _ = build_transformer_model(cfg["model"])
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.to(device).eval()

            resumed_any = any(existing.values())
            for name in TV3_MATRIX[exp]:
                out_file = seed_dir / f"preds_{name}.jsonl"
                if resume and out_file.exists():
                    continue
                examples = [(item_id, text, 0) for item_id, text in texts_by_set[name].items()]
                loader = make_transformer_loader(
                    examples,
                    tokenizer,
                    int(cfg["data"]["max_len"]),
                    batch_size=int(batch_size),
                    shuffle=False,
                    seed=0,
                )
                ids, probs, _, _ = evaluate_transformer(model, loader, device)
                preds = {item_id: [round(float(x), 6) for x in prob_row] for item_id, prob_row in zip(ids, probs)}
                write_preds_once(out_file, preds)

            run = json.loads((root / "results" / exp / f"seed{seed}" / "run.json").read_text(encoding="utf-8"))
            prov = {
                "experiment": exp,
                "seed": int(seed),
                "checkpoint_sha256": sha256_file(ckpt),
                "validation_run_commit": run.get("commit"),
                "validation_run_dirty": run.get("working_tree_dirty"),
                "val_macro_f1": run.get("val_macro_f1"),
                "validation_check": checks[(exp, seed)],
                "test_sets": {name: len(texts_by_set[name]) for name in TV3_MATRIX[exp]},
                "prediction_commit": commit,
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "written_at_utc": datetime.now(timezone.utc).isoformat(),
                "group_freeze": group_freeze.strip(),
            }
            if resumed_any:
                prov["resumed"] = True
            prov_path.parent.mkdir(parents=True, exist_ok=True)
            prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
            records.append(prov)
            print("done", exp, seed)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return records


def run_e11_test_predictions(
    *,
    group_freeze: str,
    out_dir: Path,
    root: Path = Path("."),
    resume: bool = False,
    require_clean_git: bool = True,
) -> dict:
    """Execute Cell 5 E11 Qwen2.5-7B P2 test predictions (3 files + E11 provenance.json)."""
    if not group_freeze or not group_freeze.strip():
        raise ValueError("GROUP_FREEZE confirmation string must be non-empty before running E11 test inference")

    import torch
    import transformers
    from models.llm_soft_labels import build_qwen_scorer, load_p2_prompt_template

    root = Path(root)
    _assert_out_dir_layout(out_dir)
    commit = _git_clean_commit(root, require_clean_git=require_clean_git)

    e11_dir = Path(out_dir) / "E11" / "seed1"
    prov_path = e11_dir / "provenance.json"
    existing = {name: (e11_dir / f"preds_{name}.jsonl").exists() for name in TV3_MATRIX["E11"]}
    if all(existing.values()) and prov_path.exists():
        if not resume:
            raise FileExistsError(f"{e11_dir} already has completed E11 test predictions")
        return json.loads(prov_path.read_text(encoding="utf-8"))
    if any(existing.values()) and not resume:
        raise FileExistsError(f"Partial E11 files exist under {e11_dir}; pass --resume to continue")

    texts_by_set = load_test_texts_only(("T1", "T2", "T3"), root=root)
    template, llm_cfg = load_p2_prompt_template(root / "configs" / "llm_prompts.yaml")
    score_prompt = build_qwen_scorer(llm_cfg["model"])

    resumed_any = any(existing.values())
    for name in TV3_MATRIX["E11"]:
        out_file = e11_dir / f"preds_{name}.jsonl"
        if resume and out_file.exists():
            continue
        preds = {}
        for item_id, text in texts_by_set[name].items():
            probs, _mass, _top10, _logp = score_prompt(template.format(text=text))
            preds[item_id] = [round(float(probs[label]), 6) for label in LABELS]
        write_preds_once(out_file, preds)
        print("done E11", name)

    prov = {
        "experiment": "E11",
        "seed": 1,
        "model": llm_cfg["model"]["name"],
        "quantization": llm_cfg["model"]["quantization"],
        "prompt": "P2",
        "prompt_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "validation_macro_f1": 0.7934,
        "test_sets": {name: len(texts_by_set[name]) for name in TV3_MATRIX["E11"]},
        "prediction_commit": commit,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "transformers": transformers.__version__,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "group_freeze": group_freeze.strip(),
    }
    if resumed_any:
        prov["resumed"] = True
    e11_dir.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def _check_jsonl_row_keys(path: Path) -> None:
    """Ensure every JSONL row strictly contains only 'id' and 'probs' (no text, title, or label)."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row.keys()) != {"id", "probs"}:
                raise ValueError(f"{path}:{line_no}: expected only keys {{'id', 'probs'}}, got {sorted(row.keys())}")


def package_and_checksum(
    out_dir: Path,
    zip_path: Path,
    *,
    texts_by_set: dict = None,
    expected_counts: dict = None,
) -> dict:
    """Execute Cell 6: verify all 45 files + 16 provenance.json, write TV3_SHA256SUMS, and build ZIP."""
    out_dir = Path(out_dir)
    zip_path = Path(zip_path)
    stage_root = _assert_out_dir_layout(out_dir)
    counts = expected_counts or EXPECTED_SET_COUNTS

    for seed in SEEDS:
        forbidden_e8 = out_dir / "E8" / f"seed{seed}" / "preds_T3.jsonl"
        if forbidden_e8.exists():
            raise AssertionError(f"E8 must never have T3 predictions: {forbidden_e8}")

    lines = []
    for exp, seed, name in expected_tv3_matrix():
        path = out_dir / exp / f"seed{seed}" / f"preds_{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required prediction file: {path}")
        _check_jsonl_row_keys(path)
        preds = read_preds(path)
        if texts_by_set is not None:
            expected_ids = set(texts_by_set[name])
            if set(preds) != expected_ids:
                raise ValueError(f"{path}: IDs mismatch set {name} ({len(preds)} vs {len(expected_ids)})")
        elif name in counts and len(preds) != counts[name]:
            raise ValueError(f"{path}: expected {counts[name]} rows for {name}, got {len(preds)}")
        rel_path = path.relative_to(stage_root).as_posix()
        lines.append(f"{sha256_file(path)}  {rel_path}")

    prov_paths = [out_dir / exp / f"seed{seed}" / "provenance.json" for exp in TV3_EXPS for seed in SEEDS]
    prov_paths.append(out_dir / "E11" / "seed1" / "provenance.json")
    for p_path in prov_paths:
        if not p_path.is_file():
            raise FileNotFoundError(f"Missing provenance file: {p_path}")
        prov = json.loads(p_path.read_text(encoding="utf-8"))
        if not str(prov.get("group_freeze") or "").strip():
            raise ValueError(f"Provenance {p_path} missing non-empty group_freeze")

    sums_path = out_dir / "TV3_SHA256SUMS"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.suffix == ".zip":
        archive_base = str(zip_path.with_suffix(""))
    else:
        archive_base = str(zip_path)
    created = Path(shutil.make_archive(archive_base, "zip", str(stage_root), "results"))
    if created != zip_path and zip_path.suffix == ".zip":
        shutil.move(str(created), str(zip_path))

    return {
        "file_count": len(lines),
        "provenance_count": len(prov_paths),
        "sums_path": str(sums_path),
        "zip_path": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size,
        "zip_sha256": sha256_file(zip_path),
    }


def _load_expected_t1_t2_ids_without_labels(root: Path) -> dict:
    """Load exact T1 (split file) and T2 (ID-only CSV) test IDs without touching any test labels."""
    root = Path(root)
    t1_ids = set(load_split(root / CLUSTER, EXPECTED_HASHES[CLUSTER])["test"])
    with open(root / "labeling" / "test300_ids.csv", encoding="utf-8", newline="") as f:
        t2_ids = {row["id"].strip() for row in csv.DictReader(f) if (row.get("id") or "").strip()}
    return {"T1": t1_ids, "T2": t2_ids}


def verify_tv3_test_zip(zip_path: Path, root: Path = Path("."), *, check_phase_a_sha: bool = True) -> dict:
    """Independently extract tv3_test_preds.zip into temp dir and verify all 45 predictions, checksums, and provenance."""
    zip_path = Path(zip_path)
    root = Path(root)
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")

    id_sets = _load_expected_t1_t2_ids_without_labels(root)
    phase_a_sha = {}
    phase_a_path = root / "results" / "week6_tv3_val_repro_manifest.json"
    if check_phase_a_sha and phase_a_path.is_file():
        manifest = json.loads(phase_a_path.read_text(encoding="utf-8"))
        phase_a_sha = {(e["experiment"], e["seed"]): e["checkpoint"]["sha256"] for e in manifest["entries"]}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_root)

        out_dir = tmp_root / "results" / "test"
        sums_path = out_dir / "TV3_SHA256SUMS"
        if not sums_path.is_file():
            raise FileNotFoundError("Missing results/test/TV3_SHA256SUMS inside ZIP")

        for seed in SEEDS:
            if (out_dir / "E8" / f"seed{seed}" / "preds_T3.jsonl").exists():
                raise AssertionError(f"Forbidden E8 seed{seed} T3 prediction found in ZIP")

        expected_rel = {
            f"results/test/{exp}/seed{seed}/preds_{name}.jsonl": (exp, seed, name)
            for exp, seed, name in expected_tv3_matrix()
        }
        sum_lines = [line.strip() for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(sum_lines) != EXPECTED_TV3_FILE_COUNT:
            raise ValueError(f"Expected {EXPECTED_TV3_FILE_COUNT} checksum lines, got {len(sum_lines)}")

        seen_paths = set()
        for line in sum_lines:
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Malformed TV3_SHA256SUMS line: {line!r}")
            digest, rel = parts
            if rel not in expected_rel:
                raise ValueError(f"Unexpected prediction path in TV3_SHA256SUMS: {rel}")
            if rel in seen_paths:
                raise ValueError(f"Duplicate path in TV3_SHA256SUMS: {rel}")
            seen_paths.add(rel)

            fpath = tmp_root / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"Checksum targets missing file inside ZIP: {rel}")
            actual = sha256_file(fpath)
            if actual != digest:
                raise ValueError(f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}")

            _check_jsonl_row_keys(fpath)
            preds = read_preds(fpath)
            _exp, _seed, name = expected_rel[rel]
            if len(preds) != EXPECTED_SET_COUNTS[name]:
                raise ValueError(f"{rel}: expected {EXPECTED_SET_COUNTS[name]} rows, got {len(preds)}")
            if name in id_sets and set(preds) != id_sets[name]:
                raise ValueError(f"{rel}: IDs do not match frozen {name} ID set")

        if seen_paths != set(expected_rel):
            raise ValueError(f"Missing files in TV3_SHA256SUMS: {sorted(set(expected_rel) - seen_paths)}")

        prov_checked = 0
        for exp in TV3_EXPS:
            for seed in SEEDS:
                p_path = out_dir / exp / f"seed{seed}" / "provenance.json"
                prov = json.loads(p_path.read_text(encoding="utf-8"))
                if not str(prov.get("group_freeze") or "").strip():
                    raise ValueError(f"{p_path.name} missing group_freeze")
                if (exp, seed) in phase_a_sha and prov.get("checkpoint_sha256") != phase_a_sha[(exp, seed)]:
                    raise ValueError(f"{exp} seed{seed}: checkpoint_sha256 mismatch vs Phase A manifest")
                prov_checked += 1
        e11_prov = json.loads((out_dir / "E11" / "seed1" / "provenance.json").read_text(encoding="utf-8"))
        if not str(e11_prov.get("group_freeze") or "").strip():
            raise ValueError("E11 provenance missing group_freeze")
        prov_checked += 1

    return {
        "zip_path": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size,
        "zip_sha256": sha256_file(zip_path),
        "verified_files": len(seen_paths),
        "verified_provenance": prov_checked,
        "status": "PASS",
    }


def main(argv=None) -> int:
    """CLI entrypoint for TV3 Week 6 Stage A test workflows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("check-val", "run-transformers", "run-e11", "package", "verify-zip"),
        required=True,
    )
    parser.add_argument("--ckpt-root", default="/content/drive/MyDrive/fsdl_checkpoints")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/fsdl_test_preds/results/test")
    parser.add_argument("--zip-path", default="/content/tv3_test_preds.zip")
    parser.add_argument("--root", default=".")
    parser.add_argument("--group-freeze", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "check-val":
        checks = run_check_validation(
            Path(args.ckpt_root),
            Path(args.root),
            device_str=args.device,
            batch_size=args.batch_size,
        )
        print(json.dumps({"checked": len(checks), "status": "PASS"}, indent=2))
    elif args.mode == "run-transformers":
        run_transformer_test_predictions(
            group_freeze=args.group_freeze,
            ckpt_root=Path(args.ckpt_root),
            out_dir=Path(args.out_dir),
            root=Path(args.root),
            device_str=args.device,
            batch_size=args.batch_size,
            resume=args.resume,
        )
    elif args.mode == "run-e11":
        run_e11_test_predictions(
            group_freeze=args.group_freeze,
            out_dir=Path(args.out_dir),
            root=Path(args.root),
            resume=args.resume,
        )
    elif args.mode == "package":
        texts_by_set = load_test_texts_only(("T1", "T2", "T3"), root=Path(args.root))
        res = package_and_checksum(Path(args.out_dir), Path(args.zip_path), texts_by_set=texts_by_set)
        print(json.dumps(res, indent=2))
    elif args.mode == "verify-zip":
        res = verify_tv3_test_zip(Path(args.zip_path), root=Path(args.root))
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
