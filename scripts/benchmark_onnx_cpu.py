"""CP 10 / Phase 3 Benchmark: PyTorch CPU vs ONNX FP32 vs ONNX INT8 Size, Latency & AUROC."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from sentinel.data.mvtec import MVTecDataset
from sentinel.export.onnx_export import (
    OnnxPatchExtractor,
    export_extractor_fp32,
    quantize_extractor_int8,
)
from sentinel.features.extractor import PatchCoreExtractor, preprocess_rgb_batch
from sentinel.index.faiss_scorer import FaissPatchScorer
from sentinel.metrics.evaluation import roc_auc_score


def _bench_latencies_ms(
    fn, sample_nchw: np.ndarray, scorer: FaissPatchScorer, runs: int = 30
) -> tuple[float, float]:
    for _ in range(3):
        scorer.score_patches(fn(sample_nchw)[0])
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        patches = fn(sample_nchw)[0]
        scorer.score_patches(patches)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    root = Path(cfg["dataset"]["root"])
    seed = int(cfg["dataset"].get("seed", 42))

    out_dir = Path("artifacts/phase3")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "extractor_fp32.onnx"
    int8_path = out_dir / "extractor_int8.onnx"

    print("[Phase 3] Exporting WideResNet-50-2 -> ONNX FP32...")
    export_extractor_fp32(fp32_path, pretrained=True)

    fit_bottle = MVTecDataset(root, "bottle", split="fit_good", seed=seed)
    calib_batches = [preprocess_rgb_batch(fit_bottle[i][0]) for i in range(16)]
    print("[Phase 3] Quantizing ONNX FP32 -> Static Conv INT8 (calibrated on fit_good)...")
    quantize_extractor_int8(fp32_path, int8_path, calib_batches)

    torch.set_num_threads(4)
    pt_cpu = PatchCoreExtractor(pretrained=True).cpu().eval()
    ort_fp32 = OnnxPatchExtractor(fp32_path, intra_threads=4)
    ort_int8 = OnnxPatchExtractor(int8_path, intra_threads=4)

    # Parity check on real bottle frame
    sample_x = calib_batches[0]
    with torch.no_grad():
        ref_pt = pt_cpu(torch.from_numpy(sample_x)).numpy()
    fp32_max_err = float(np.max(np.abs(ref_pt - ort_fp32(sample_x))))
    print(f"  Numerical Parity | max|PyTorch - ONNX_FP32| = {fp32_max_err:.2e}")

    pt_mb = round(sum(p.numel() * 4 for p in pt_cpu.parameters()) / (1024**2), 2)
    fp32_mb = round(fp32_path.stat().st_size / (1024**2), 2)
    int8_mb = round(int8_path.stat().st_size / (1024**2), 2)

    engines = [
        ("pytorch_fp32_cpu", pt_mb, lambda x: pt_cpu(torch.from_numpy(x)).detach().numpy()),
        ("onnx_fp32_cpu", fp32_mb, ort_fp32),
        ("onnx_int8_cpu", int8_mb, ort_int8),
    ]

    results: list[dict[str, str | float]] = []
    for cat in ("bottle", "tile"):
        scorer = FaissPatchScorer.load(Path("artifacts/phase2/models") / cat)
        test_ds = MVTecDataset(root, cat, split="test", seed=seed)
        labels = np.array([test_ds[i][2] for i in range(len(test_ds))], dtype=np.int32)
        test_xs = [preprocess_rgb_batch(test_ds[i][0]) for i in range(len(test_ds))]

        for name, size_mb, fn in engines:
            p50, p95 = _bench_latencies_ms(fn, test_xs[0], scorer, runs=25)
            scores = np.array(
                [scorer.score_patches(fn(x)[0])[0] for x in test_xs], dtype=np.float64
            )
            auroc = float(roc_auc_score(labels, scores))
            row: dict[str, str | float] = {
                "category": cat,
                "engine": name,
                "backbone_mb": size_mb,
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "image_auroc": round(auroc, 4),
                "fp32_max_abs_err": fp32_max_err,
            }
            results.append(row)
            print(
                f"  {cat:6s} | {name:17s} | Size={size_mb:5.2f}MB | "
                f"p50={p50:6.2f}ms | p95={p95:6.2f}ms | AUROC={auroc:.4f}"
            )

    (out_dir / "phase3_onnx_benchmark.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Saved ONNX models & CPU benchmark -> {out_dir}")


if __name__ == "__main__":
    main()
