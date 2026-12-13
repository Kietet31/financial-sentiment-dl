"""Unit and safety tests for scripts/run_transformer_robustness.py (validation-only)."""
import json
from pathlib import Path
import tempfile
import unittest

from evaluate.metrics import read_preds
from evaluate.robustness import KINDS, compare_drops, compare_runs, perturb, robustness_report, write_preds
from scripts.run_transformer_robustness import (
    TV3_TRANSFORMER_EXPS,
    validate_robustness_outputs,
)

ROOT = Path(__file__).resolve().parents[1]


class TransformerRobustnessValidatorTests(unittest.TestCase):
    def test_validate_robustness_outputs_synthetic_pass_and_guards(self):
        ref = json.loads((ROOT / "results" / "robustness" / "E2_validation.json").read_text(encoding="utf-8"))
        ref_share = {k: ref["seeds"]["1"]["kinds"][k]["share_text_changed"] for k in KINDS}

        stored_ids = list(read_preds(ROOT / "results" / "E5" / "seed1" / "preds_validation.jsonl").keys())
        self.assertEqual(len(stored_ids), 1791)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res_root = tmp_dir / "results"
            rob_root = tmp_dir / "robustness"
            preds_example = {i: [0.1, 0.8, 0.1] for i in stored_ids}

            e5_report = {"experiment": "E5", "split": "validation", "seeds": {}}
            for seed in (1, 2, 3):
                run_src = json.loads((ROOT / "results" / "E5" / f"seed{seed}" / "run.json").read_text(encoding="utf-8"))
                exp_dir = res_root / "E5" / f"seed{seed}"
                exp_dir.mkdir(parents=True, exist_ok=True)
                (exp_dir / "run.json").write_text(json.dumps(run_src), encoding="utf-8")
                write_preds(exp_dir / "preds_validation.jsonl", preds_example)

                seed_rob = rob_root / "E5" / f"seed{seed}"
                write_preds(seed_rob / "preds_clean.jsonl", preds_example)
                kinds_block = {}
                for k in KINDS:
                    write_preds(seed_rob / f"preds_{k}.jsonl", preds_example)
                    kinds_block[k] = {
                        "share_text_changed": ref_share[k],
                        "share_prediction_changed": 0.0,
                        "stats": {"difference_b_minus_a": -0.01},
                    }
                e5_report["seeds"][str(seed)] = {
                    "n": 1791,
                    "seed": 1,
                    "clean_macro_f1": round(float(run_src["val_macro_f1"]), 4),
                    "kinds": kinds_block,
                }
            (rob_root / "E5_validation.json").write_text(json.dumps(e5_report), encoding="utf-8")

            summary = validate_robustness_outputs(
                experiments=("E5",),
                robustness_root=rob_root,
                results_root=res_root,
                reference_json=ROOT / "results" / "robustness" / "E2_validation.json",
                expected_seeds=(1, 2, 3),
                expected_n=1791,
            )
            self.assertEqual(summary["verified_runs"], 3)
            self.assertEqual(summary["verified_jsonl_files"], 15)

            # Reject drift in share_text_changed
            bad_share = json.loads((rob_root / "E5_validation.json").read_text(encoding="utf-8"))
            bad_share["seeds"]["1"]["kinds"]["typo"]["share_text_changed"] = 0.5
            (rob_root / "E5_validation.json").write_text(json.dumps(bad_share), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_robustness_outputs(
                    experiments=("E5",),
                    robustness_root=rob_root,
                    results_root=res_root,
                    reference_json=ROOT / "results" / "robustness" / "E2_validation.json",
                )

            # Restore valid report, inject text field into per-ID JSONL -> must fail
            (rob_root / "E5_validation.json").write_text(json.dumps(e5_report), encoding="utf-8")
            typo_file = rob_root / "E5" / "seed1" / "preds_typo.jsonl"
            lines = typo_file.read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            first["text"] = "leaked headline"
            lines[0] = json.dumps(first)
            typo_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_robustness_outputs(
                    experiments=("E5",),
                    robustness_root=rob_root,
                    results_root=res_root,
                    reference_json=ROOT / "results" / "robustness" / "E2_validation.json",
                )

    def test_pr48_e2_reference_files_present_and_compare_runs_contract(self):
        self.assertTrue((ROOT / "results" / "robustness" / "E2_validation.json").exists())
        for seed in (1, 2, 3):
            for suffix in ("clean", *KINDS):
                self.assertTrue((ROOT / "results" / "robustness" / "E2" / f"seed{seed}" / f"preds_{suffix}.jsonl").exists())

        # Exercise evaluate.robustness pure-Python/NumPy helpers cleanly without torch
        sample_examples = [(f"id{k}", f"Company $AAPL beat expectations #{k}", k % 3) for k in range(12)]
        rep = robustness_report(lambda t: {i: [0.1, 0.8, 0.1] for i in t}, sample_examples, kinds=("typo",), repetitions=20)
        self.assertEqual(rep["n"], 12)
        self.assertIn("typo", rep["kinds"])
        self.assertEqual(set(perturb({"id0": "Shares RISE"}, "upper", 1)), {"id0"})

        with tempfile.TemporaryDirectory() as tmp:
            preds_root = Path(tmp)
            gold = {f"id{k}": k % 3 for k in range(9)}
            p = {f"id{k}": ([0.8, 0.1, 0.1] if k % 3 == 0 else [0.1, 0.8, 0.1]) for k in range(9)}
            for exp in ("E2", "E5"):
                for seed in (1, 2, 3):
                    write_preds(preds_root / exp / f"seed{seed}" / "preds_clean.jsonl", p)
                    write_preds(preds_root / exp / f"seed{seed}" / "preds_typo.jsonl", p)
            cmp_res = compare_runs("E2", "E5", "typo", gold, preds_root=str(preds_root), repetitions=20)
            self.assertEqual(len(cmp_res["pairs"]), 3)
            self.assertFalse(cmp_res["all_seeds_exclude_zero"])
            self.assertEqual(compare_drops(p, p, p, p, gold, repetitions=10)["difference_b_minus_a"], 0.0)

    def test_validation_only_safety_guard(self):
        script_text = (ROOT / "scripts" / "run_transformer_robustness.py").read_text(encoding="utf-8")
        nb_text = (ROOT / "notebooks" / "week6_tv3_robustness.ipynb").read_text(encoding="utf-8")
        for forbidden in ("gold_final", "load_test_set", "preds_T1"):
            self.assertNotIn(forbidden, script_text)
            self.assertNotIn(forbidden, nb_text)
        self.assertEqual(TV3_TRANSFORMER_EXPS, ("E5", "E6", "E7", "E8", "E12"))


if __name__ == "__main__":
    unittest.main()
