"""Anomaly detection evaluation metrics and leak-free threshold calibration.

References:
    - AUPRO (Per-Region Overlap integrated up to 0.3 FPR):
      Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
      Anomaly Detection", CVPR 2019 (CC BY-NC-SA 4.0).
    - PatchCore evaluation protocol:
      Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


@dataclass(frozen=True)
class CategoryEvaluationResult:
    """Complete empirical evaluation record for one MVTec AD category."""

    category: str
    method: str
    n_fit_good: int
    n_val_good: int
    n_test_good: int
    n_test_anomalous: int
    val_quantile: float
    calibrated_threshold: float
    image_auroc: float
    pixel_auroc: float
    pixel_aupro_03: float
    test_false_alarm_rate: float
    test_f1: float
    test_precision: float
    test_recall: float

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def calibrate_threshold_from_val_good(
    val_good_scores: np.ndarray,
    quantile: float = 0.98,
) -> float:
    """Compute leak-free PASS/FAIL cutoff strictly from normal `val_good` scores.

    Never pass `test/` scores or labels into this function.
    """
    scores = np.asarray(val_good_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError("val_good_scores cannot be empty.")
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be strictly between 0 and 1, got {quantile}.")
    return float(np.quantile(scores, quantile))


def compute_image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute image-level AUROC."""
    y_true = np.asarray(labels, dtype=np.int32).ravel()
    y_score = np.asarray(scores, dtype=np.float64).ravel()
    if np.unique(y_true).size < 2:
        raise ValueError("Image AUROC requires both normal (0) and anomalous (1) test samples.")
    return float(roc_auc_score(y_true, y_score))


def compute_pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Compute pixel-level AUROC across all test pixels."""
    y_true = (np.asarray(masks) > 0).astype(np.uint8).ravel()
    y_score = np.asarray(anomaly_maps, dtype=np.float32).ravel()
    if np.unique(y_true).size < 2:
        raise ValueError(
            "Pixel AUROC requires both normal (0) and defective (1) ground-truth pixels."
        )
    return float(roc_auc_score(y_true, y_score))


def compute_pixel_aupro(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    max_fpr: float = 0.30,
    num_thresholds: int = 250,
) -> float:
    """Compute normalized Per-Region Overlap (AUPRO) integrated from FPR=0.0 to `max_fpr`.

    Each connected defect component in `masks` receives equal weight regardless of pixel area.
    """
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    if num_thresholds < 20:
        raise ValueError("num_thresholds must be >= 20 for accurate numerical integration.")

    bin_masks = (np.asarray(masks) > 0).astype(np.uint8)
    amaps = np.asarray(anomaly_maps, dtype=np.float64)
    if bin_masks.shape != amaps.shape or bin_masks.ndim != 3:
        raise ValueError(
            f"Expected matching (N, H, W) shapes for masks and anomaly_maps, got {bin_masks.shape} vs {amaps.shape}"
        )

    min_score = float(np.min(amaps))
    max_score = float(np.max(amaps))
    if np.isclose(max_score, min_score):
        return 0.0

    region_score_arrays: list[np.ndarray] = []
    bg_chunks: list[np.ndarray] = []

    for idx in range(bin_masks.shape[0]):
        mask_i = bin_masks[idx]
        amap_i = amaps[idx]
        bg_chunks.append(amap_i[mask_i == 0])

        if np.any(mask_i):
            num_labels, comp_map = cv2.connectedComponents(mask_i, connectivity=8)
            for comp_id in range(1, num_labels):
                comp_scores = amap_i[comp_map == comp_id]
                if comp_scores.size > 0:
                    region_score_arrays.append(comp_scores)

    if not region_score_arrays:
        raise ValueError("Pixel AUPRO requires at least one connected anomalous region in masks.")

    bg_scores = np.concatenate(bg_chunks)
    total_bg = float(bg_scores.size)
    if total_bg == 0:
        raise ValueError("Pixel AUPRO requires background (normal) pixels.")

    q_grid = np.linspace(max(0.0, 1.0 - max_fpr * 1.15), 1.0, num_thresholds - 30)
    bg_thresholds = np.quantile(bg_scores, q_grid)
    full_thresholds = np.linspace(min_score, max_score, 30)
    thresholds = np.unique(np.concatenate([full_thresholds, bg_thresholds]))[::-1]

    bg_sorted = np.sort(bg_scores)
    fp_counts = bg_sorted.size - np.searchsorted(bg_sorted, thresholds, side="left")
    fprs = fp_counts.astype(np.float64) / total_bg

    region_recalls = np.zeros_like(thresholds, dtype=np.float64)
    for comp_scores in region_score_arrays:
        comp_sorted = np.sort(comp_scores)
        tp_counts = comp_sorted.size - np.searchsorted(comp_sorted, thresholds, side="left")
        region_recalls += tp_counts.astype(np.float64) / float(comp_sorted.size)
    pros = region_recalls / float(len(region_score_arrays))

    order = np.argsort(fprs, kind="mergesort")
    fprs = fprs[order]
    pros = pros[order]

    valid = fprs <= max_fpr
    fpr_curve = fprs[valid]
    pro_curve = pros[valid]

    if fpr_curve.size == 0 or fpr_curve[0] > 0.0:
        fpr_curve = np.concatenate(([0.0], fpr_curve))
        pro_curve = np.concatenate(([0.0], pro_curve))

    if fpr_curve[-1] < max_fpr:
        pro_at_limit = float(np.interp(max_fpr, fprs, pros))
        fpr_curve = np.concatenate((fpr_curve, [max_fpr]))
        pro_curve = np.concatenate((pro_curve, [pro_at_limit]))

    # NumPy 1.x / 2.x compatible trapezoidal integration
    area = float(np.sum(0.5 * (pro_curve[1:] + pro_curve[:-1]) * np.diff(fpr_curve)))
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def evaluate_predictions(
    *,
    category: str,
    method: str,
    n_fit_good: int,
    val_good_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    test_masks: np.ndarray,
    test_anomaly_maps: np.ndarray,
    val_quantile: float = 0.98,
    aupro_max_fpr: float = 0.30,
    aupro_num_thresholds: int = 250,
) -> CategoryEvaluationResult:
    """Calibrate threshold on `val_good_scores` and compute full test metrics."""
    threshold = calibrate_threshold_from_val_good(val_good_scores, quantile=val_quantile)

    y_true = np.asarray(test_labels, dtype=np.int32).ravel()
    y_score = np.asarray(test_scores, dtype=np.float64).ravel()
    y_pred = (y_score >= threshold).astype(np.int32)

    normal_mask = y_true == 0
    n_test_good = int(np.sum(normal_mask))
    n_test_anomalous = int(np.sum(y_true == 1))
    false_alarm_rate = (
        float(np.mean(y_pred[normal_mask] == 1)) if n_test_good > 0 else float("nan")
    )

    return CategoryEvaluationResult(
        category=category,
        method=method,
        n_fit_good=n_fit_good,
        n_val_good=int(np.asarray(val_good_scores).size),
        n_test_good=n_test_good,
        n_test_anomalous=n_test_anomalous,
        val_quantile=val_quantile,
        calibrated_threshold=threshold,
        image_auroc=compute_image_auroc(y_true, y_score),
        pixel_auroc=compute_pixel_auroc(test_masks, test_anomaly_maps),
        pixel_aupro_03=compute_pixel_aupro(
            test_masks,
            test_anomaly_maps,
            max_fpr=aupro_max_fpr,
            num_thresholds=aupro_num_thresholds,
        ),
        test_false_alarm_rate=false_alarm_rate,
        test_f1=float(f1_score(y_true, y_pred, zero_division=0)),
        test_precision=float(precision_score(y_true, y_pred, zero_division=0)),
        test_recall=float(recall_score(y_true, y_pred, zero_division=0)),
    )
