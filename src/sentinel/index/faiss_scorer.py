"""CP 8: PyTorch-free FAISS L2 nearest-neighbor scorer & Eq. 6 re-weighting (PatchCore Sec 3.3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import faiss
import numpy as np


class FaissPatchScorer:
    """Exact L2 k-NN anomaly scorer over a coreset memory bank with save/load support."""

    def __init__(
        self,
        memory_bank: np.ndarray,
        n_neighbors: int = 9,
        image_size: int = 224,
        gaussian_sigma: float = 4.0,
        threshold: float = 0.0,
        proj_weight: np.ndarray | None = None,
    ) -> None:
        bank = np.ascontiguousarray(memory_bank, dtype=np.float32)  # Shape: (M, D) float32
        if bank.ndim != 2 or bank.shape[0] == 0:
            raise ValueError(f"memory_bank must be non-empty 2D array, got {bank.shape}")

        self.n_neighbors = n_neighbors
        self.image_size = image_size
        self.gaussian_sigma = gaussian_sigma
        self.threshold = float(threshold)
        self.proj_weight = (
            np.ascontiguousarray(proj_weight, dtype=np.float32)
            if proj_weight is not None
            else None
        )

        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        self.index = faiss.IndexFlatL2(bank.shape[1])
        self.index.add(bank)

    def _prepare_queries(self, patches: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(patches, dtype=np.float32)  # Shape: (784, D_in) float32
        if self.proj_weight is not None and q.shape[1] == self.proj_weight.shape[0]:
            q = np.ascontiguousarray(q @ self.proj_weight, dtype=np.float32)
        return q

    def score_patches(self, patches: np.ndarray) -> tuple[float, np.ndarray]:
        """Score one image's (784, D) patches -> (reweighted_score, (224, 224) float32 map)."""
        q = self._prepare_queries(patches)  # Shape: (784, D) float32
        grid_side = int(np.sqrt(q.shape[0]))
        k = max(1, min(self.n_neighbors, self.index.ntotal))

        sq_dists, _ = self.index.search(q, k)  # Shape: (784, k) float32
        dists = np.sqrt(np.maximum(sq_dists, 0.0), dtype=np.float32)  # Shape: (784, k) float32

        nn1 = dists[:, 0]  # Shape: (784,) float32 nearest distance per patch
        max_idx = int(np.argmax(nn1))
        s_star = float(nn1[max_idx])

        if k > 1 and s_star > 0.0:
            k_dists = dists[max_idx].astype(np.float64)  # Shape: (k,) float64
            d_max = float(np.max(k_dists))
            denom = float(np.sum(np.exp(k_dists - d_max)))
            weight = 1.0 - (float(np.exp(s_star - d_max)) / max(denom, 1e-12))
            image_score = float(weight * s_star)
        else:
            image_score = s_star

        patch_map = nn1.reshape(grid_side, grid_side)  # Shape: (28, 28) float32
        up_map = cv2.resize(
            patch_map,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )  # Shape: (224, 224) float32
        smooth_map = cv2.GaussianBlur(
            up_map, (0, 0), sigmaX=self.gaussian_sigma, sigmaY=self.gaussian_sigma
        )  # Shape: (224, 224) float32
        return image_score, smooth_map.astype(np.float32, copy=False)

    def score_batch(self, batch_patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score (N, 784, D) patches -> ((N,) float64 scores, (N, 224, 224) float32 maps)."""
        scores = np.empty(batch_patches.shape[0], dtype=np.float64)
        maps = np.empty(
            (batch_patches.shape[0], self.image_size, self.image_size), dtype=np.float32
        )
        for i in range(batch_patches.shape[0]):
            scores[i], maps[i] = self.score_patches(batch_patches[i])
        return scores, maps

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index, optional projection matrix, and calibration metadata."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "memory_bank.faiss"))
        if self.proj_weight is not None:
            np.save(out / "projector.npy", self.proj_weight)
        meta = {
            "n_neighbors": self.n_neighbors,
            "image_size": self.image_size,
            "gaussian_sigma": self.gaussian_sigma,
            "threshold": self.threshold,
            "has_projector": self.proj_weight is not None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> FaissPatchScorer:
        """Reload persisted FAISS index and metadata without needing raw fit_good images."""
        src = Path(directory)
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        index = faiss.read_index(str(src / "memory_bank.faiss"))
        proj = np.load(src / "projector.npy") if meta.get("has_projector") else None

        obj = cls.__new__(cls)
        obj.n_neighbors = int(meta["n_neighbors"])
        obj.image_size = int(meta["image_size"])
        obj.gaussian_sigma = float(meta["gaussian_sigma"])
        obj.threshold = float(meta["threshold"])
        obj.proj_weight = proj
        obj.index = index
        return obj
