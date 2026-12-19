"""Classical Computer Vision Baseline: LAB-CLAHE + Golden-Template SSIM Residual Map.

Establishes an honest non-deep-learning industrial inspection baseline showing:
  1. Where pixel-aligned template comparison performs reasonably (e.g., centered rigid `bottle`).
  2. Where template comparison breaks down due to unaligned rotation (`hazelnut`, `metal_nut`)
     or stochastic surface texture (`tile`) — motivating PatchCore (Roth et al., CVPR 2022).
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np


class ClassicalSSIMBaseline:
    """Golden-template anomaly detector using LAB-CLAHE normalization and Gaussian SSIM."""

    def __init__(
        self,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: int = 8,
        template_aggregation: Literal["median", "mean"] = "median",
        ssim_sigma: float = 1.5,
        image_score_quantile: float = 0.995,
    ) -> None:
        if template_aggregation not in ("median", "mean"):
            raise ValueError("template_aggregation must be 'median' or 'mean'.")
        if not (0.5 <= image_score_quantile <= 1.0):
            raise ValueError("image_score_quantile must lie in [0.5, 1.0].")

        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.template_aggregation = template_aggregation
        self.ssim_sigma = ssim_sigma
        self.image_score_quantile = image_score_quantile

        self.golden_template_: np.ndarray | None = None

    def _preprocess_lab_clahe(self, image_rgb: np.ndarray) -> np.ndarray:
        """Convert uint8 RGB -> LAB, apply CLAHE to L-channel, return float32 in [0, 255]."""
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected uint8 RGB image (H, W, 3), got dtype={image_rgb.dtype}, shape={image_rgb.shape}"
            )
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_grid_size, self.clahe_tile_grid_size),
        )
        l_eq = clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        return merged.astype(np.float32)

    def fit(self, fit_good_images_rgb: list[np.ndarray] | np.ndarray) -> ClassicalSSIMBaseline:
        """Build the golden reference template exclusively from `fit_good` images."""
        if len(fit_good_images_rgb) == 0:
            raise ValueError("Cannot fit ClassicalSSIMBaseline on an empty image collection.")

        processed = np.stack(
            [self._preprocess_lab_clahe(img) for img in fit_good_images_rgb], axis=0
        )
        if self.template_aggregation == "median":
            self.golden_template_ = np.median(processed, axis=0).astype(np.float32)
        else:
            self.golden_template_ = np.mean(processed, axis=0).astype(np.float32)
        return self

    def _gaussian_ssim_map(self, img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
        """Compute Wang et al. (2004) Gaussian-windowed SSIM map averaged over channels."""
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        ksize = (11, 11)
        sigma = self.ssim_sigma

        mu1 = cv2.GaussianBlur(img_a, ksize, sigma, borderType=cv2.BORDER_REFLECT)
        mu2 = cv2.GaussianBlur(img_b, ksize, sigma, borderType=cv2.BORDER_REFLECT)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (
            cv2.GaussianBlur(img_a * img_a, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu1_sq
        )
        sigma2_sq = (
            cv2.GaussianBlur(img_b * img_b, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu2_sq
        )
        sigma12 = (
            cv2.GaussianBlur(img_a * img_b, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu1_mu2
        )

        sigma1_sq = np.maximum(sigma1_sq, 0.0)
        sigma2_sq = np.maximum(sigma2_sq, 0.0)

        numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

        ssim_per_channel = numerator / denominator
        return np.mean(ssim_per_channel, axis=2).astype(np.float32)

    def predict_one(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        """Return `(image_anomaly_score, pixel_anomaly_map)` for one uint8 RGB image."""
        if self.golden_template_ is None:
            raise RuntimeError("ClassicalSSIMBaseline must be called with .fit() before prediction.")

        proc = self._preprocess_lab_clahe(image_rgb)
        ssim_map = self._gaussian_ssim_map(proc, self.golden_template_)

        residual_map = np.clip((1.0 - ssim_map) * 0.5, 0.0, 1.0).astype(np.float32)
        anomaly_map = cv2.GaussianBlur(residual_map, (5, 5), 1.0)

        if self.image_score_quantile >= 1.0:
            image_score = float(np.max(anomaly_map))
        else:
            image_score = float(np.quantile(anomaly_map, self.image_score_quantile))

        return image_score, anomaly_map

    def predict_batch(
        self, images_rgb: list[np.ndarray] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict image scores `(N,)` and pixel anomaly maps `(N, H, W)` for a batch."""
        scores: list[float] = []
        maps: list[np.ndarray] = []
        for img in images_rgb:
            s, m = self.predict_one(img)
            scores.append(s)
            maps.append(m)
        return np.asarray(scores, dtype=np.float64), np.stack(maps, axis=0).astype(np.float32)
