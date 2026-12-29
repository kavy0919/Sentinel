"""Classical CV Baseline: LAB-CLAHE + Golden-Template SSIM (MVTec AD CC BY-NC-SA 4.0)."""

from __future__ import annotations

import cv2
import numpy as np


def apply_lab_clahe(
    image_rgb: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8
) -> np.ndarray:
    """Normalize illumination on L-channel in CIE-LAB space while preserving A/B color."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)  # Shape: (224, 224, 3) uint8
    l_ch, a_ch, b_ch = cv2.split(lab)  # Shape: 3 x (224, 224) uint8
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_eq = clahe.apply(l_ch)  # Shape: (224, 224) uint8
    merged = cv2.merge((l_eq, a_ch, b_ch))  # Shape: (224, 224, 3) uint8
    return merged.astype(np.float32)  # Shape: (224, 224, 3) float32


def build_golden_template(
    fit_images_rgb: list[np.ndarray], clip_limit: float = 2.0, grid_size: int = 8
) -> np.ndarray:
    """Compute pixel-wise median LAB-CLAHE reference template strictly from fit_good."""
    if not fit_images_rgb:
        raise ValueError("fit_images_rgb cannot be empty.")
    stack = np.stack(
        [apply_lab_clahe(img, clip_limit, grid_size) for img in fit_images_rgb], axis=0
    )  # Shape: (N_fit, 224, 224, 3) float32
    return np.median(stack, axis=0).astype(np.float32)  # Shape: (224, 224, 3) float32


def compute_ssim_anomaly(
    image_rgb: np.ndarray,
    template_lab: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: int = 8,
    sigma: float = 1.5,
    score_quantile: float = 0.995,
) -> tuple[float, np.ndarray]:
    """Compute Wang et al. (2004) Gaussian SSIM residual heatmap and quantile image score."""
    img = apply_lab_clahe(image_rgb, clip_limit, grid_size)  # Shape: (224, 224, 3) float32
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img, (11, 11), sigma)  # Shape: (224, 224, 3) float32
    mu2 = cv2.GaussianBlur(template_lab, (11, 11), sigma)  # Shape: (224, 224, 3) float32
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2  # Shape: (224, 224, 3)

    sig1_sq = np.maximum(
        cv2.GaussianBlur(img * img, (11, 11), sigma) - mu1_sq, 0.0
    )  # Shape: (224, 224, 3) float32
    sig2_sq = np.maximum(
        cv2.GaussianBlur(template_lab * template_lab, (11, 11), sigma) - mu2_sq, 0.0
    )  # Shape: (224, 224, 3) float32
    sig12 = cv2.GaussianBlur(img * template_lab, (11, 11), sigma) - mu1_mu2  # Shape: (224, 224, 3)

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)  # Shape: (224, 224, 3) float32
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)  # Shape: (224, 224, 3) float32
    ssim_map = np.mean(num / den, axis=2)  # Shape: (224, 224) float32 in [-1, 1]

    residual = np.clip((1.0 - ssim_map) * 0.5, 0.0, 1.0).astype(np.float32)  # Shape: (224, 224)
    anomaly_map = cv2.GaussianBlur(residual, (5, 5), 1.0)  # Shape: (224, 224) float32
    image_score = float(np.quantile(anomaly_map, score_quantile))  # Scalar float
    return image_score, anomaly_map
