"""Export a trained Transformer checkpoint to ONNX FP32 / dynamic INT8 and benchmark CPU latency.

Validates numerical parity and Macro-F1 strictly on the frozen validation split (never test,
per AGENTS.md rule 1). Writes binary `.onnx` weights into gitignored `checkpoints/onnx/` and
writes text-free numeric benchmark metadata to `results/onnx/<experiment>_seed<k>_benchmark.json`.

Usage:
    python -m scripts.export_onnx --config configs/E5.yaml --checkpoint checkpoints/E5/seed1/best.pt --seed 1
"""
import argparse
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from evaluate.metrics import score
from models.transformer import build_transformer_model, validate_transformer_config
from train.data import DEFAULT_RAW, LABELS, load_split_data

DEFAULT_OPSET = 17


def validate_split_name(split: str) -> str:
    """Enforce AGENTS.md rule 1: ONNX export parity & latency benchmarking only uses validation."""
    if split != "validation":
        raise ValueError(
            f"Only 'validation' split is allowed for Week 5 ONNX checks (got {split!r}; never evaluate test)"
        )
    return split


def default_onnx_output_dir(experiment: str, seed: int, checkpoint_dir="checkpoints") -> Path:
    """Return the gitignored checkpoints/onnx/<experiment>/seed<k> directory for .onnx binaries."""
    return Path(checkpoint_dir) / "onnx" / str(experiment) / f"seed{int(seed)}"


def default_report_path(experiment: str, seed: int, results_dir="results") -> Path:
    """Return the tracked results/onnx/<experiment>_seed<k>_benchmark.json summary path."""
    return Path(results_dir) / "onnx" / f"{experiment}_seed{int(seed)}_benchmark.json"


def onnx_artifact_size_mb(onnx_path) -> float:
    """Return total serialized ONNX size in MiB, including external `.onnx.data` weights if present."""
    path = Path(onnx_path)
    total_bytes = path.stat().st_size if path.is_file() else 0
    sidecar = Path(f"{path}.data")
    if sidecar.is_file():
        total_bytes += sidecar.stat().st_size
    return round(total_bytes / (1024 * 1024), 3)


def recommend_deployment_format(fp32_parity: dict, int8_parity: dict = None) -> str:
    """Return fastest ONNX format passing parity checks, or fall back to onnx_fp32 / pytorch_fp32."""
    if int8_parity is not None and bool(int8_parity.get("passed")):
        return "onnx_int8"
    if fp32_parity is not None and bool(fp32_parity.get("passed")):
        return "onnx_fp32"
    return "pytorch_fp32"


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax on a 2-D float array."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D logits array, got shape {arr.shape}")
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def check_parity(
    torch_logits,
    onnx_logits,
    *,
    atol_logits: float = 1e-3,
    atol_probs: float = 1e-3,
    min_argmax_agreement: float = 0.995,
) -> dict:
    """Compare PyTorch vs ONNX logits/probabilities and return numerical parity diagnostics."""
    t_arr = np.asarray(torch_logits, dtype=np.float64)
    o_arr = np.asarray(onnx_logits, dtype=np.float64)
    if t_arr.ndim != 2 or t_arr.shape != o_arr.shape or t_arr.shape[0] == 0:
        raise ValueError(f"Parity check requires matching non-empty 2-D arrays, got {t_arr.shape} vs {o_arr.shape}")

    logit_diff = np.abs(t_arr - o_arr)
    t_probs = softmax_np(t_arr)
    o_probs = softmax_np(o_arr)
    prob_diff = np.abs(t_probs - o_probs)

    max_abs_logit_diff = float(np.max(logit_diff))
    mean_abs_logit_diff = float(np.mean(logit_diff))
    max_abs_prob_diff = float(np.max(prob_diff))
    argmax_agreement = float(np.mean(np.argmax(t_arr, axis=1) == np.argmax(o_arr, axis=1)))
    passed = bool(
        max_abs_logit_diff <= float(atol_logits)
        and max_abs_prob_diff <= float(atol_probs)
        and argmax_agreement >= float(min_argmax_agreement)
    )
    return {
        "n_samples": int(t_arr.shape[0]),
        "atol_logits": float(atol_logits),
        "atol_probs": float(atol_probs),
        "min_argmax_agreement": float(min_argmax_agreement),
        "max_abs_logit_diff": round(max_abs_logit_diff, 8),
        "mean_abs_logit_diff": round(mean_abs_logit_diff, 8),
        "max_abs_prob_diff": round(max_abs_prob_diff, 8),
        "argmax_agreement": round(argmax_agreement, 6),
        "passed": passed,
    }


def benchmark_cpu_latency(run_fn, inputs, *, warmup: int = 20, num_samples: int = 200) -> dict:
    """Measure single-sentence (batch=1) CPU inference latency after unmeasured warmups."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    samples = list(inputs)
    if not samples:
        raise ValueError("benchmark_cpu_latency requires at least one input sample")

    for i in range(warmup):
        run_fn(samples[i % len(samples)])

    latencies_ms = []
    for i in range(num_samples):
        item = samples[i % len(samples)]
        t0 = time.perf_counter()
        run_fn(item)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "warmup": int(warmup),
        "num_samples": int(num_samples),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _pkg_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_ort_session(ort_session, encodings_list, input_names: list) -> np.ndarray:
    outputs = []
    for enc in encodings_list:
        feed = {k: enc[k] for k in input_names}
        logits = ort_session.run(["logits"], feed)[0]
        outputs.append(logits)
    return np.concatenate(outputs, axis=0)


def export_transformer_to_onnx(
    cfg: dict,
    checkpoint_path,
    output_dir=None,
    *,
    report_path=None,
    seed: int = 1,
    opset: int = DEFAULT_OPSET,
    quantize_int8: bool = True,
    preprocess_int8: bool = False,
    int8_op_types=None,
    max_len: int = None,
    batch_size: int = 32,
    benchmark_samples: int = 200,
    warmup: int = 20,
    num_threads: int = 1,
    split: str = "validation",
    root=".",
) -> dict:
    """Export PyTorch Transformer checkpoint to ONNX FP32 (+ optional dynamic INT8) and benchmark on CPU."""
    import onnxruntime as ort
    import torch
    from transformers import AutoTokenizer

    from train.runlog import run_metadata, write_json

    validate_transformer_config(cfg)
    validate_split_name(split)
    root = Path(root)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    started = datetime.now(timezone.utc)
    dcfg, mcfg = cfg["data"], cfg["model"]
    resolved_max_len = int(max_len or dcfg.get("max_len", 64))
    out_dir = Path(output_dir) if output_dir else default_onnx_output_dir(cfg["experiment"], seed, root / "checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_report = (
        Path(report_path) if report_path else default_report_path(cfg["experiment"], seed, root / "results")
    )

    val_data = load_split_data(
        root / dcfg["split_file"],
        dcfg["split_sha256"],
        [root / p for p in dcfg.get("raw_files", DEFAULT_RAW)],
        splits=("validation",),
    )["validation"]
    val_ids = [hid for hid, _, _ in val_data]
    val_texts = [text for _, text, _ in val_data]
    val_gold = {hid: int(y) for hid, _, y in val_data}

    tokenizer = AutoTokenizer.from_pretrained(mcfg["pretrained_name"])
    model, param_stats = build_transformer_model(mcfg)
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(int(num_threads))
    try:
        sample_enc = tokenizer(
            [val_texts[0]],
            truncation=True,
            max_length=resolved_max_len,
            padding=True,
            return_tensors="pt",
        )
        input_names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in sample_enc]

        class _LogitsWrapper(torch.nn.Module):
            def __init__(self, inner, names):
                super().__init__()
                self.inner = inner
                self.names = names

            def forward(self, input_ids, attention_mask=None, token_type_ids=None):
                kwargs = {"input_ids": input_ids}
                if attention_mask is not None and "attention_mask" in self.names:
                    kwargs["attention_mask"] = attention_mask
                if token_type_ids is not None and "token_type_ids" in self.names:
                    kwargs["token_type_ids"] = token_type_ids
                out = self.inner(**kwargs)
                return out.logits if hasattr(out, "logits") else out[0]

        wrapper = _LogitsWrapper(model, input_names).eval()
        dummy_inputs = tuple(sample_enc[name] for name in input_names)
        dynamic_axes = {name: {0: "batch_size", 1: "seq_len"} for name in input_names}
        dynamic_axes["logits"] = {0: "batch_size"}

        fp32_path = out_dir / "model_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(fp32_path),
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=dynamic_axes,
                opset_version=int(opset),
                do_constant_folding=True,
            )

        int8_path = out_dir / "model_int8.onnx"
        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quant_src = fp32_path
            if preprocess_int8:
                from onnxruntime.quantization.shape_inference import quant_pre_process

                preproc_path = out_dir / "model_fp32_preproc.onnx"
                quant_pre_process(str(fp32_path), str(preproc_path))
                quant_src = preproc_path
            quant_kwargs = {"weight_type": QuantType.QInt8}
            if int8_op_types:
                quant_kwargs["op_types_to_quantize"] = list(int8_op_types)
            quantize_dynamic(str(quant_src), str(int8_path), **quant_kwargs)

        # Prepare batched validation tensors/arrays once for parity evaluation
        torch_batches = []
        np_batches = []
        for start in range(0, len(val_texts), batch_size):
            batch_texts = val_texts[start : start + batch_size]
            pt_enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=resolved_max_len,
                padding=True,
                return_tensors="pt",
            )
            torch_batches.append({k: pt_enc[k] for k in input_names})
            np_batches.append({k: pt_enc[k].numpy().astype(np.int64) for k in input_names})

        with torch.no_grad():
            torch_logits = np.concatenate(
                [model(**b).logits.cpu().numpy() for b in torch_batches],
                axis=0,
            )
        torch_probs = softmax_np(torch_logits)
        torch_score = score(dict(zip(val_ids, torch_probs.tolist())), val_gold)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(num_threads)
        sess_opts.inter_op_num_threads = 1
        fp32_sess = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        onnx_fp32_logits = _run_ort_session(fp32_sess, np_batches, input_names)
        onnx_fp32_probs = softmax_np(onnx_fp32_logits)
        onnx_fp32_score = score(dict(zip(val_ids, onnx_fp32_probs.tolist())), val_gold)
        fp32_parity = check_parity(torch_logits, onnx_fp32_logits)

        int8_parity = None
        onnx_int8_score = None
        int8_sess = None
        if quantize_int8 and int8_path.is_file():
            int8_sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            onnx_int8_logits = _run_ort_session(int8_sess, np_batches, input_names)
            onnx_int8_probs = softmax_np(onnx_int8_logits)
            onnx_int8_score = score(dict(zip(val_ids, onnx_int8_probs.tolist())), val_gold)
            int8_parity = check_parity(
                torch_logits,
                onnx_int8_logits,
                atol_logits=0.25,
                atol_probs=0.10,
                min_argmax_agreement=0.98,
            )

        # Single-sentence (batch=1) CPU latency benchmark on the first validation headlines
        bench_n = min(len(val_texts), max(warmup, benchmark_samples))
        pt_single_inputs = []
        np_single_inputs = []
        for text in val_texts[:bench_n]:
            pt_one = tokenizer(
                [text],
                truncation=True,
                max_length=resolved_max_len,
                padding=False,
                return_tensors="pt",
            )
            pt_single_inputs.append({k: pt_one[k] for k in input_names})
            np_single_inputs.append({k: pt_one[k].numpy().astype(np.int64) for k in input_names})

        with torch.no_grad():
            pt_latency = benchmark_cpu_latency(
                lambda x: model(**x),
                pt_single_inputs,
                warmup=warmup,
                num_samples=benchmark_samples,
            )
        fp32_latency = benchmark_cpu_latency(
            lambda x: fp32_sess.run(["logits"], x),
            np_single_inputs,
            warmup=warmup,
            num_samples=benchmark_samples,
        )
        int8_latency = (
            benchmark_cpu_latency(
                lambda x: int8_sess.run(["logits"], x),
                np_single_inputs,
                warmup=warmup,
                num_samples=benchmark_samples,
            )
            if int8_sess is not None
            else None
        )
    finally:
        torch.set_num_threads(prev_threads)

    meta = run_metadata(cfg, seed, started, cwd=root)
    meta["libraries"]["transformers"] = _pkg_version("transformers")
    meta["libraries"]["onnx"] = _pkg_version("onnx")
    meta["libraries"]["onnxruntime"] = _pkg_version("onnxruntime")

    report = {
        **meta,
        "split_evaluated": split,
        "label_order": list(LABELS),
        "opset": int(opset),
        "num_threads": int(num_threads),
        "max_len": resolved_max_len,
        "model_stats": param_stats,
        "artifacts": {
            "onnx_fp32_path": str(fp32_path),
            "onnx_fp32_size_mb": onnx_artifact_size_mb(fp32_path),
            "onnx_int8_path": str(int8_path) if quantize_int8 and int8_path.is_file() else None,
            "onnx_int8_size_mb": onnx_artifact_size_mb(int8_path)
            if quantize_int8 and int8_path.is_file()
            else None,
        },
        "validation_macro_f1": {
            "pytorch_fp32": torch_score["macro_f1"],
            "onnx_fp32": onnx_fp32_score["macro_f1"],
            "onnx_int8": onnx_int8_score["macro_f1"] if onnx_int8_score is not None else None,
        },
        "parity": {
            "onnx_fp32_vs_pytorch": fp32_parity,
            "onnx_int8_vs_pytorch": int8_parity,
        },
        "recommended_deployment_format": recommend_deployment_format(fp32_parity, int8_parity),
        "cpu_latency_ms": {
            "pytorch_fp32": pt_latency,
            "onnx_fp32": fp32_latency,
            "onnx_int8": int8_latency,
        },
    }
    write_json(resolved_report, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to Transformer experiment YAML config (e.g. configs/E5.yaml)")
    parser.add_argument("--checkpoint", required=True, help="Path to trained PyTorch best.pt checkpoint")
    parser.add_argument("--seed", type=int, default=1, help="Seed label for provenance/output filenames")
    parser.add_argument("--output-dir", help="Optional override for .onnx directory (defaults to checkpoints/onnx/...)")
    parser.add_argument("--report-out", help="Optional override for JSON benchmark report path")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--no-int8", action="store_true", help="Skip dynamic INT8 quantization")
    parser.add_argument(
        "--preprocess-int8",
        action="store_true",
        help="Run onnxruntime.quantization.shape_inference.quant_pre_process before dynamic INT8 quantization",
    )
    parser.add_argument(
        "--int8-op-types",
        nargs="+",
        help="Optional ONNX op types for dynamic INT8 quantization (e.g. MatMul)",
    )
    parser.add_argument("--split", default="validation", help="Must be 'validation' (AGENTS.md rule 1)")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = export_transformer_to_onnx(
        cfg,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        report_path=args.report_out,
        seed=args.seed,
        opset=args.opset,
        quantize_int8=not args.no_int8,
        preprocess_int8=args.preprocess_int8,
        int8_op_types=args.int8_op_types,
        benchmark_samples=args.num_samples,
        warmup=args.warmup,
        num_threads=args.num_threads,
        split=args.split,
    )
    int8_parity = report["parity"].get("onnx_int8_vs_pytorch")
    print(json.dumps({
        "experiment": report["config"]["experiment"],
        "validation_macro_f1": report["validation_macro_f1"],
        "fp32_parity_passed": report["parity"]["onnx_fp32_vs_pytorch"]["passed"],
        "int8_parity_passed": int8_parity["passed"] if int8_parity else None,
        "int8_argmax_agreement": int8_parity["argmax_agreement"] if int8_parity else None,
        "recommended_deployment_format": report["recommended_deployment_format"],
        "cpu_latency_ms": {k: v["median_ms"] if v else None for k, v in report["cpu_latency_ms"].items()},
    }))


if __name__ == "__main__":
    main()
