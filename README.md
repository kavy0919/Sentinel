# SENTINEL: Edge MLOps & PatchCore Industrial Anomaly Inspection

[![Sentinel CI](https://github.com/kavy0919/Sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/kavy0919/Sentinel/actions)

**SENTINEL** is a from-scratch industrial visual inspection system reproducing **PatchCore (Roth et al., CVPR 2022)** on **MVTec AD**, benchmarked against a classical computer vision baseline and optimized into a **PyTorch-free `ONNX INT8 + FAISS` CPU microservice**.

- **+34.0 AUROC pts over Classical CV:** Lifts 5-category mean Image AUROC from `0.6566` (`LAB-CLAHE + SSIM`) to **`0.9963`** (`0.9040` Pixel AUPRO@0.3) using **zero defective training images**.
- **100x Memory Bank Compression:** Johnson-Lindenstrauss (`1536 -> 128`) projection + Greedy k-Center `1%` coreset shrinks mean memory bank size from `986.7 MB` to **`9.9 MB`** per category with `< 0.001` AUROC drop.
- **4x Smaller, 2x Faster PyTorch-Free Edge Serving:** Static `INT8` QDQ ONNX quantization compresses the truncated `WideResNet-50-2` extractor from `94.84 MB` to **`23.86 MB`**, achieving **`~45-50 ms` p50 CPU latency** (`max|PyTorch - ONNX_FP32| = 4.30e-06`).

![Benchmark Overview](docs/benchmark_overview.png)

---

## Architecture & Leak-Free Calibration Pipeline

```text
Raw RGB Frame -> Resize(256) + CenterCrop(224) -> ImageNet Norm (Pure NumPy)
   -> Truncated WideResNet-50-2 (layer2 28x28 + layer3 14x14, 3x3 AvgPool) [ONNX INT8, 23.9 MB]
   -> 784 x 1536 Locally-Aware Patch Vectors
   -> FAISS Exact L2 k-NN (1% Greedy Coreset Bank, k=9 Density Re-Weighting) [~9.9 MB]
   -> Calibrated PASS/FAIL Verdict (98th-percentile val_good threshold) + 224x224 Defect Heatmap
```

### Strict Zero-Leakage Protocol
Normal `train/good` samples are split deterministically (`seed=42`) into **`85% fit_good`** (used exclusively for memory bank construction and `INT8` quantization calibration) and **`15% val_good`** (used exclusively to freeze the `q=0.98` PASS/FAIL threshold). `test/` images are never touched prior to final evaluation.

---

## Phase 1 & Phase 2 Benchmark Results (5 MVTec AD Categories)

| Category | Classical SSIM AUROC | Classical AUPRO@0.3 | PatchCore 100% AUROC (Bank) | PatchCore 1% AUROC | PatchCore 1% AUPRO@0.3 | PatchCore 1% F1 (`val q98`) | 1% Bank Size |
|---|---|---|---|---|---|---|---|
| `bottle` | 0.5484 | 0.5588 | 1.0000 (817.7 MB) | **1.0000** | **0.9305** | **0.9921** | **8.18 MB** |
| `metal_nut` | 0.5342 | 0.3757 | 0.9980 (859.0 MB) | **0.9971** | **0.9119** | **0.9894** | **8.59 MB** |
| `transistor` | 0.5504 | 0.4035 | 0.9996 (831.5 MB) | **0.9987** | **0.9454** | **0.9512** | **8.31 MB** |
| `hazelnut` | 0.8589 | 0.9093 | 1.0000 (1525.1 MB) | **1.0000** | **0.9336** | **0.9929** | **15.25 MB** |
| `tile` | 0.7911 | 0.3497 | 0.9870 (900.4 MB) | **0.9859** | **0.7989** | **0.9820** | **9.01 MB** |
| **Mean** | `0.6566` | `0.5194` | `0.9969` (`986.7 MB`) | **`0.9963`** | **`0.9040`** | **`0.9815`** | **`9.87 MB`** |

---

## Phase 3 Edge CPU Runtime Benchmark (1% FAISS Scorer Included)

| Category | Engine | Backbone Size | p50 CPU Latency | p95 CPU Latency | Image AUROC |
|---|---|---|---|---|---|
| `bottle` | `pytorch_fp32_cpu` | 94.84 MB | 94.62 ms | 98.05 ms | **1.0000** |
| `bottle` | `onnx_fp32_cpu` | 94.79 MB | 56.79 ms | 59.93 ms | **1.0000** |
| `bottle` | `onnx_int8_cpu` | 23.86 MB | 45.14 ms | 47.05 ms | **1.0000** |
| `tile` | `pytorch_fp32_cpu` | 94.84 MB | 95.61 ms | 99.90 ms | **0.9859** |
| `tile` | `onnx_fp32_cpu` | 94.79 MB | 64.64 ms | 69.92 ms | **0.9859** |
| `tile` | `onnx_int8_cpu` | 23.86 MB | 50.40 ms | 53.76 ms | **0.9874** |

---

## Quickstart

### 1. Train & Reproduce All 3 Benchmark Phases
```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install --upgrade "setuptools>=68.0" wheel
pip install -r requirements-train.txt && pip install --no-build-isolation --no-deps -e .

python scripts/run_phase1_baseline.py
python scripts/run_phase2_patchcore.py
python scripts/benchmark_onnx_cpu.py
pytest -v && ruff check .
```

### 2. Run PyTorch-Free Edge Container (`FastAPI + ONNX Runtime + FAISS`)
```bash
docker build -t sentinel-edge:latest .
docker run --rm -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts:ro" sentinel-edge:latest

curl http://127.0.0.1:8000/health
curl -X POST "http://127.0.0.1:8000/inspect?category=bottle&include_heatmap=false" \
  -F "file=@data/mvtec_ad/bottle/test/broken_large/000.png"
```

---

## References & License Notes
- **Method:** K. Roth et al., *"Towards Total Recall in Industrial Anomaly Detection"*, CVPR 2022.
- **Dataset:** MVTec Anomaly Detection Dataset (**CC BY-NC-SA 4.0** — non-commercial research benchmark; raw dataset images and derived weights are excluded from Git via `.gitignore`).
