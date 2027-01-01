"""CP 11: PyTorch-free FastAPI edge inspection microservice (ONNX Runtime + FAISS)."""

import base64
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from sentinel.export.onnx_export import OnnxPatchExtractor
from sentinel.index.faiss_scorer import FaissPatchScorer

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class _RuntimeState:
    def __init__(self) -> None:
        self.extractor: OnnxPatchExtractor | None = None
        self.onnx_model: str = "unloaded"
        self.scorers: dict[str, FaissPatchScorer] = {}


STATE = _RuntimeState()


def decode_and_preprocess(
    raw_bytes: bytes, resize: int = 256, crop: int = 224
) -> tuple[np.ndarray, np.ndarray]:
    """Decode image bytes into (224, 224, 3) uint8 RGB and (1, 3, 224, 224) float32 NCHW."""
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Uploaded file could not be decoded as an image.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (resize, resize), interpolation=cv2.INTER_AREA)
    top = (resize - crop) // 2
    left = (resize - crop) // 2
    cropped = resized[top : top + crop, left : left + crop]
    nchw = np.transpose(cropped.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    norm = np.ascontiguousarray((nchw - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)
    return cropped, norm


def encode_heatmap_b64(rgb_224: np.ndarray, anomaly_map: np.ndarray) -> str:
    """Blend (224, 224) anomaly map over RGB crop and encode as base64 PNG."""
    lo, hi = float(anomaly_map.min()), float(anomaly_map.max())
    norm_u8 = np.zeros_like(anomaly_map, dtype=np.uint8)
    if hi - lo > 1e-8:
        scaled = ((anomaly_map - lo) / (hi - lo)) * 255.0
        norm_u8 = np.clip(scaled, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    crop_bgr = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(crop_bgr, 0.55, heat_bgr, 0.45, 0.0)
    ok, png_buf = cv2.imencode(".png", blended)
    if not ok:
        raise RuntimeError("Failed to encode heatmap PNG.")
    return base64.b64encode(png_buf.tobytes()).decode("ascii")


def load_runtime() -> None:
    """Load ONNX extractor and all persisted 1% FAISS category banks."""
    default_int8 = Path("artifacts/phase3/extractor_int8.onnx")
    default_fp32 = Path("artifacts/phase3/extractor_fp32.onnx")
    env_onnx = os.environ.get("SENTINEL_ONNX_PATH")
    onnx_path = (
        Path(env_onnx)
        if env_onnx
        else (default_int8 if default_int8.exists() else default_fp32)
    )
    models_dir = Path(os.environ.get("SENTINEL_MODELS_DIR", "artifacts/phase2/models"))
    threads = int(os.environ.get("SENTINEL_ORT_THREADS", "4"))

    STATE.scorers = {}
    if onnx_path.exists():
        STATE.extractor = OnnxPatchExtractor(onnx_path, intra_threads=threads)
        STATE.onnx_model = onnx_path.name
    else:
        STATE.extractor = None
        STATE.onnx_model = "missing"

    if models_dir.exists():
        for faiss_file in sorted(models_dir.glob("*/memory_bank.faiss")):
            STATE.scorers[faiss_file.parent.name] = FaissPatchScorer.load(faiss_file.parent)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    load_runtime()
    yield


app = FastAPI(
    title="SENTINEL Edge Anomaly Inspection API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if STATE.extractor is not None else "degraded",
        "runtime": "onnxruntime-cpu",
        "onnx_model": STATE.onnx_model,
        "categories": sorted(STATE.scorers.keys()),
    }


@app.post("/inspect")
async def inspect_part(
    file: Annotated[UploadFile, File(...)],
    category: Annotated[str, Query(description="MVTec AD category name")] = "bottle",
    include_heatmap: Annotated[bool, Query(description="Attach base64 overlay PNG")] = False,
) -> dict[str, Any]:
    if STATE.extractor is None:
        raise HTTPException(status_code=503, detail="ONNX extractor is not loaded.")
    scorer = STATE.scorers.get(category)
    if scorer is None:
        raise HTTPException(status_code=404, detail=f"Unknown category '{category}'.")

    raw_bytes = await file.read()
    try:
        rgb_224, batch_nchw = decode_and_preprocess(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t0 = time.perf_counter()
    patches = STATE.extractor(batch_nchw)[0]
    score, amap = scorer.score_patches(patches)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    is_defect = bool(score >= scorer.threshold)
    payload: dict[str, Any] = {
        "category": category,
        "decision": "FAIL" if is_defect else "PASS",
        "is_anomalous": is_defect,
        "anomaly_score": round(score, 4),
        "threshold": round(scorer.threshold, 4),
        "latency_ms": round(latency_ms, 2),
    }
    if include_heatmap:
        payload["heatmap_png_b64"] = encode_heatmap_b64(rgb_224, amap)
    return payload
