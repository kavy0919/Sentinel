"""CP 10-11: Unit tests for coreset, FAISS persistence, ONNX parity, and FastAPI serving."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from sentinel.export.onnx_export import OnnxPatchExtractor, export_extractor_fp32
from sentinel.features.extractor import PatchCoreExtractor
from sentinel.index.coreset import build_coreset_memory_bank
from sentinel.index.faiss_scorer import FaissPatchScorer
from sentinel.serve.app import app


def test_coreset_and_faiss_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    fit_patches = rng.standard_normal((6, 784, 1536), dtype=np.float32)
    bank, idx, _ = build_coreset_memory_bank(fit_patches, ratio=0.05, proj_dim=64, seed=42)

    assert bank.shape == (round(6 * 784 * 0.05), 1536)
    assert len(np.unique(idx)) == bank.shape[0]

    scorer = FaissPatchScorer(bank, threshold=2.5)
    s1, m1 = scorer.score_patches(fit_patches[0])
    assert m1.shape == (224, 224) and m1.dtype == np.float32

    scorer.save(tmp_path / "bundle")
    loaded = FaissPatchScorer.load(tmp_path / "bundle")
    s2, m2 = loaded.score_patches(fit_patches[0])
    assert np.isclose(s1, s2) and np.allclose(m1, m2)


def test_onnx_fp32_matches_pytorch_numerically(tmp_path: Path) -> None:
    torch.manual_seed(0)
    onnx_file = export_extractor_fp32(tmp_path / "tiny_test.onnx", pretrained=False)
    assert onnx_file.exists()

    ort_ext = OnnxPatchExtractor(onnx_file, intra_threads=2)
    torch.manual_seed(0)
    pt_ext = PatchCoreExtractor(pretrained=False).cpu().eval()

    x_np = np.random.default_rng(1).standard_normal((2, 3, 224, 224), dtype=np.float32)
    with torch.no_grad():
        y_pt = pt_ext(torch.from_numpy(x_np)).numpy()
    y_ort = ort_ext(x_np)

    assert y_ort.shape == (2, 784, 1536)
    max_diff = float(np.max(np.abs(y_pt - y_ort)))
    assert max_diff < 1e-4, f"Expected ONNX parity < 1e-4, got {max_diff}"


def test_fastapi_health_and_inspect_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_file = export_extractor_fp32(tmp_path / "serve.onnx", pretrained=False)
    rng = np.random.default_rng(3)
    scorer = FaissPatchScorer(
        rng.standard_normal((32, 1536), dtype=np.float32), threshold=1.5
    )
    scorer.save(tmp_path / "models" / "bottle")

    monkeypatch.setenv("SENTINEL_ONNX_PATH", str(onnx_file))
    monkeypatch.setenv("SENTINEL_MODELS_DIR", str(tmp_path / "models"))

    synth_img = rng.integers(0, 255, size=(260, 260, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", synth_img)
    assert ok

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["categories"] == ["bottle"]

        resp = client.post(
            "/inspect?category=bottle&include_heatmap=true",
            files={"file": ("part.png", buf.tobytes(), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] in {"PASS", "FAIL"}
        assert len(body["heatmap_png_b64"]) > 100

        miss = client.post(
            "/inspect?category=unknown",
            files={"file": ("part.png", buf.tobytes(), "image/png")},
        )
        assert miss.status_code == 404
