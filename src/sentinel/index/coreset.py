"""CP 7: Johnson-Lindenstrauss Random Projection (1536->128) & Greedy k-Center Coreset (PatchCore Sec 3.2)."""

from __future__ import annotations

import numpy as np


class RandomLinearProjector:
    """Deterministic distance-preserving linear projection from in_dim (1536) to out_dim (128)."""

    def __init__(self, in_dim: int = 1536, out_dim: int = 128, seed: int = 42) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.seed = seed
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(float(out_dim))
        self.weight: np.ndarray = (rng.standard_normal((in_dim, out_dim)) * scale).astype(
            np.float32
        )  # Shape: (1536, 128) float32

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Project (..., 1536) float32 features into (..., 128) float32 space."""
        arr = np.asarray(features, dtype=np.float32)
        return np.ascontiguousarray(arr @ self.weight, dtype=np.float32)


def greedy_kcenter_coreset(
    features_proj: np.ndarray,
    ratio: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """Select representative coreset indices via O(N * M * d) farthest-first k-center traversal."""
    n_total = features_proj.shape[0]
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    if ratio >= 1.0:
        return np.arange(n_total, dtype=np.int64)

    m_target = max(1, min(round(n_total * ratio), n_total))
    pts = np.ascontiguousarray(features_proj, dtype=np.float32)  # Shape: (N, 128) float32
    rng = np.random.default_rng(seed)

    selected = np.empty(m_target, dtype=np.int64)  # Shape: (M,) int64
    first_idx = int(rng.integers(0, n_total))
    selected[0] = first_idx

    diff = pts - pts[first_idx]  # Shape: (N, 128) float32
    min_sq_dists = np.einsum("ij,ij->i", diff, diff)  # Shape: (N,) float32

    for i in range(1, m_target):
        next_idx = int(np.argmax(min_sq_dists))
        selected[i] = next_idx
        diff = pts - pts[next_idx]
        sq_dists = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_sq_dists, sq_dists, out=min_sq_dists)

    return selected


def build_coreset_memory_bank(
    fit_patches: np.ndarray,
    ratio: float = 0.10,
    proj_dim: int = 128,
    seed: int = 42,
    store_projected: bool = False,
) -> tuple[np.ndarray, np.ndarray, RandomLinearProjector]:
    """Flatten (N_fit, 784, 1536) patches, run greedy coreset in 128-d, and return memory bank."""
    flat = np.asarray(fit_patches, dtype=np.float32).reshape(
        -1, fit_patches.shape[-1]
    )  # (N_patches, 1536)
    projector = RandomLinearProjector(in_dim=flat.shape[1], out_dim=proj_dim, seed=seed)
    projected = projector.transform(flat)  # Shape: (N_patches, 128) float32
    indices = greedy_kcenter_coreset(projected, ratio=ratio, seed=seed)  # Shape: (M,) int64
    bank = projected[indices] if store_projected else flat[indices]
    return np.ascontiguousarray(bank, dtype=np.float32), indices, projector
