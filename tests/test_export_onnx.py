"""Unit tests for scripts/export_onnx.py (Task 3.22 validation-only guard, parity & latency helpers)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.export_onnx import (
    benchmark_cpu_latency,
    check_parity,
    default_onnx_output_dir,
    default_report_path,
    onnx_artifact_size_mb,
    recommend_deployment_format,
    softmax_np,
    validate_split_name,
)


class ExportOnnxTests(unittest.TestCase):
    def test_validate_split_name_allows_only_validation(self):
        self.assertEqual(validate_split_name("validation"), "validation")
        for forbidden in ("test", "train", "all", ""):
            with self.assertRaises(ValueError):
                validate_split_name(forbidden)

    def test_default_output_paths_isolate_onnx_binaries_from_results(self):
        onnx_dir = default_onnx_output_dir("E5", 1)
        self.assertEqual(onnx_dir, Path("checkpoints/onnx/E5/seed1"))
        self.assertNotIn("results", onnx_dir.parts)
        self.assertEqual(
            default_report_path("E5", 1),
            Path("results/onnx/E5_seed1_benchmark.json"),
        )

    def test_check_parity_passes_on_close_logits_and_rejects_divergence(self):
        torch_logits = np.array([[2.5, -1.0, 0.2], [-0.4, 1.8, 0.3], [0.1, 0.2, 1.9]])
        close_onnx = torch_logits + np.array([[1e-5, -2e-5, 1e-5], [0.0, 1e-5, -1e-5], [2e-5, 0.0, -2e-5]])
        ok = check_parity(torch_logits, close_onnx, atol_logits=1e-3, atol_probs=1e-3)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["n_samples"], 3)
        self.assertEqual(ok["argmax_agreement"], 1.0)
        self.assertLess(ok["max_abs_logit_diff"], 1e-4)

        probs = softmax_np(torch_logits)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))

        divergent = torch_logits.copy()
        divergent[0, 0] = -5.0  # flips argmax and violates logit/prob tolerance
        bad = check_parity(torch_logits, divergent, atol_logits=1e-3, atol_probs=1e-3, min_argmax_agreement=0.995)
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["argmax_agreement"], 2.0 / 3.0, places=5)

    def test_benchmark_cpu_latency_runs_warmup_and_measured_calls(self):
        seen = []

        def fake_infer(sample):
            seen.append(sample["id"])
            return sample["x"] * 2.0

        inputs = [{"id": i, "x": float(i)} for i in range(5)]
        stats = benchmark_cpu_latency(fake_infer, inputs, warmup=4, num_samples=12)
        self.assertEqual(len(seen), 16)
        self.assertEqual(stats["warmup"], 4)
        self.assertEqual(stats["num_samples"], 12)
        for key in ("median_ms", "p95_ms", "mean_ms", "min_ms", "max_ms"):
            self.assertIn(key, stats)
            self.assertGreaterEqual(stats[key], 0.0)
        self.assertLessEqual(stats["min_ms"], stats["median_ms"])
        self.assertLessEqual(stats["median_ms"], stats["p95_ms"])
        self.assertLessEqual(stats["p95_ms"], stats["max_ms"])

    def test_onnx_artifact_size_mb_includes_external_data_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_file = Path(tmp) / "model_fp32.onnx"
            onnx_file.write_bytes(b"a" * (1024 * 1024))
            self.assertEqual(onnx_artifact_size_mb(onnx_file), 1.0)
            sidecar = Path(f"{onnx_file}.data")
            sidecar.write_bytes(b"b" * (2 * 1024 * 1024))
            self.assertEqual(onnx_artifact_size_mb(onnx_file), 3.0)

    def test_recommend_deployment_format_never_prefers_failing_int8(self):
        self.assertEqual(recommend_deployment_format({"passed": True}, {"passed": False}), "onnx_fp32")
        self.assertEqual(recommend_deployment_format({"passed": True}, {"passed": True}), "onnx_int8")
        self.assertEqual(recommend_deployment_format({"passed": True}, None), "onnx_fp32")
        self.assertEqual(recommend_deployment_format({"passed": False}, {"passed": False}), "pytorch_fp32")

    def test_integrated_onnx_benchmark_artifact(self):
        import json

        bench_path = Path("results/onnx/E5_seed1_benchmark.json")
        self.assertTrue(bench_path.is_file(), f"Missing {bench_path}")
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertEqual(bench["split_evaluated"], "validation")
        self.assertFalse(bench["working_tree_dirty"])
        self.assertEqual(
            bench["validation_macro_f1"],
            {"pytorch_fp32": 0.7968, "onnx_fp32": 0.7968, "onnx_int8": 0.7986},
        )
        self.assertTrue(bench["parity"]["onnx_fp32_vs_pytorch"]["passed"])
        self.assertFalse(bench["parity"]["onnx_int8_vs_pytorch"]["passed"])
        self.assertEqual(bench["parity"]["onnx_int8_vs_pytorch"]["argmax_agreement"], 0.94919)
        self.assertEqual(bench["cpu_latency_ms"]["onnx_fp32"]["num_samples"], 200)
        self.assertEqual(bench["cpu_latency_ms"]["onnx_int8"]["warmup"], 20)


if __name__ == "__main__":
    unittest.main()
