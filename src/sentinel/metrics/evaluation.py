"""Evaluation metrics: Image/Pixel AUROC, Connected-Component AUPRO@0.3 & val_good calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


@dataclass(frozen=True)
class MetricsResult:
    category: str
    method: str
    threshold: float
    image_auroc: float
    pixel_auroc: float
    pixel_aupro: float
    false_alarm_rate: float
    f1: float

    def to_dict(self) -> dict[str, str | float]:
        return asdict(self)


def calibrate_threshold(val_good_scores: np.ndarray, quantile: float = 0.98) -> float:
    scores = np.asarray(val_good_scores, dtype=np.float64).ravel()  # Shape: (N_val,)
    return float(np.quantile(scores, quantile))


def compute_aupro(
    masks: np.ndarray, anomaly_maps: np.ndarray, max_fpr: float = 0.30, num_thresh: int = 200
) -> float:
    bin_masks = (np.asarray(masks) > 0).astype(np.uint8)  # Shape: (N, 224, 224) uint8 {0, 1}
    amaps = np.asarray(anomaly_maps, dtype=np.float64)  # Shape: (N, 224, 224) float64
    if np.isclose(amaps.max(), amaps.min()):
        return 0.0

    region_scores: list[np.ndarray] = []
    bg_chunks: list[np.ndarray] = []
    for mask_i, amap_i in zip(bin_masks, amaps, strict=True):
        bg_chunks.append(amap_i[mask_i == 0])  # Shape: (N_bg_i,) normal pixels
        if np.any(mask_i):
            n_comp, comp_map = cv2.connectedComponents(mask_i, connectivity=8)  # Shape: (224, 224)
            for comp_id in range(1, n_comp):
                region_scores.append(amap_i[comp_map == comp_id])  # Shape: (N_region_px,)

    bg_sorted = np.sort(np.concatenate(bg_chunks))  # Shape: (Total_BG_Pixels,)
    q_grid = np.linspace(max(0.0, 1.0 - max_fpr * 1.15), 1.0, num_thresh - 25)  # Shape: (175,)
    thresholds = np.unique(
        np.concatenate([np.linspace(amaps.min(), amaps.max(), 25), np.quantile(bg_sorted, q_grid)])
    )[::-1]  # Shape: (T,) descending

    fprs = (bg_sorted.size - np.searchsorted(bg_sorted, thresholds, side="left")) / float(
        bg_sorted.size
    )  # Shape: (T,)
    pros = np.zeros_like(thresholds, dtype=np.float64)  # Shape: (T,)
    for reg in region_scores:
        reg_s = np.sort(reg)  # Shape: (N_region_px,)
        pros += (reg_s.size - np.searchsorted(reg_s, thresholds, side="left")) / float(reg_s.size)
    pros /= float(len(region_scores))  # Shape: (T,) equal weight per defect region

    order = np.argsort(fprs, kind="mergesort")
    fprs, pros = fprs[order], pros[order]
    valid = fprs <= max_fpr
    fpr_c, pro_c = fprs[valid], pros[valid]
    if fpr_c.size == 0 or fpr_c[0] > 0.0:
        fpr_c, pro_c = np.r_[0.0, fpr_c], np.r_[0.0, pro_c]
    if fpr_c[-1] < max_fpr:
        fpr_c = np.r_[fpr_c, max_fpr]
        pro_c = np.r_[pro_c, float(np.interp(max_fpr, fprs, pros))]

    area = float(np.sum(0.5 * (pro_c[1:] + pro_c[:-1]) * np.diff(fpr_c)))
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def evaluate_category(
    category: str,
    method: str,
    val_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    test_masks: np.ndarray,
    test_maps: np.ndarray,
    quantile: float = 0.98,
) -> MetricsResult:
    tau = calibrate_threshold(val_scores, quantile=quantile)
    y_true = np.asarray(test_labels, dtype=np.int32).ravel()  # Shape: (N_test,)
    y_score = np.asarray(test_scores, dtype=np.float64).ravel()  # Shape: (N_test,)
    y_pred = (y_score >= tau).astype(np.int32)  # Shape: (N_test,) {0, 1}
    far = float(np.mean(y_pred[y_true == 0] == 1))

    return MetricsResult(
        category=category,
        method=method,
        threshold=tau,
        image_auroc=float(roc_auc_score(y_true, y_score)),
        pixel_auroc=float(roc_auc_score((test_masks > 0).ravel(), test_maps.ravel())),
        pixel_aupro=compute_aupro(test_masks, test_maps),
        false_alarm_rate=far,
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )
