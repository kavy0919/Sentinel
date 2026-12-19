"""Phase 1 unit and data-leakage verification tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sentinel.baselines.classical_ssim import ClassicalSSIMBaseline
from sentinel.data.mvtec import MVTecDataset, build_category_splits
from sentinel.metrics.evaluation import (
    calibrate_threshold_from_val_good,
    compute_pixel_aupro,
    compute_pixel_auroc,
    evaluate_predictions,
)


def _make_synthetic_bottle(
    size: int = 256,
    rng: np.random.Generator | None = None,
    defect: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a centered synthetic rigid object with optional localized defect."""
    if rng is None:
        rng = np.random.default_rng(0)

    img = np.full((size, size, 3), 210, dtype=np.uint8)
    noise = rng.integers(-3, 4, size=(size, size, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    center = (size // 2, size // 2)
    cv2.circle(img, center, 70, (60, 90, 140), thickness=-1)
    cv2.circle(img, center, 35, (180, 180, 190), thickness=4)

    mask = np.zeros((size, size), dtype=np.uint8)
    if defect:
        cv2.rectangle(img, (118, 118), (145, 142), (250, 20, 20), thickness=-1)
        cv2.rectangle(mask, (118, 118), (145, 142), 255, thickness=-1)

    return img, mask


@pytest.fixture
def synthetic_mvtec_root(tmp_path: Path) -> Path:
    """Create a realistic MVTec AD directory tree (`train/good`, `test/*`, `ground_truth/*`)."""
    rng = np.random.default_rng(123)
    cat_dir = tmp_path / "bottle"

    train_good = cat_dir / "train" / "good"
    test_good = cat_dir / "test" / "good"
    test_broken = cat_dir / "test" / "broken_large"
    gt_broken = cat_dir / "ground_truth" / "broken_large"

    for d in (train_good, test_good, test_broken, gt_broken):
        d.mkdir(parents=True, exist_ok=True)

    for i in range(20):
        img, _ = _make_synthetic_bottle(rng=rng, defect=False)
        cv2.imwrite(str(train_good / f"{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    for i in range(6):
        img, _ = _make_synthetic_bottle(rng=rng, defect=False)
        cv2.imwrite(str(test_good / f"{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    for i in range(6):
        img, mask = _make_synthetic_bottle(rng=rng, defect=True)
        cv2.imwrite(str(test_broken / f"{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(gt_broken / f"{i:03d}_mask.png"), mask)

    return tmp_path


def test_zero_path_overlap_and_deterministic_85_15_split(synthetic_mvtec_root: Path) -> None:
    """Prove zero file overlap across fit_good, val_good, and test, plus deterministic repeatability."""
    fit_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="fit_good", fit_ratio=0.85, seed=42)
    val_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="val_good", fit_ratio=0.85, seed=42)
    test_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="test", fit_ratio=0.85, seed=42)

    fit_paths = set(fit_ds.image_paths)
    val_paths = set(val_ds.image_paths)
    test_paths = set(test_ds.image_paths)

    assert len(fit_ds) == 17
    assert len(val_ds) == 3
    assert len(test_ds) == 12

    assert fit_paths.isdisjoint(val_paths), "Leak detected between fit_good and val_good!"
    assert fit_paths.isdisjoint(test_paths), "Leak detected between fit_good and test!"
    assert val_paths.isdisjoint(test_paths), "Leak detected between val_good and test!"

    fit_ds_repeat = MVTecDataset(
        synthetic_mvtec_root, "bottle", split="fit_good", fit_ratio=0.85, seed=42
    )
    assert fit_ds.image_paths == fit_ds_repeat.image_paths

    splits = build_category_splits(synthetic_mvtec_root, "bottle", fit_ratio=0.85, seed=42)
    assert all(s.label == 0 and s.mask_path is None for s in splits["fit_good"])
    assert all(s.label == 0 and s.mask_path is None for s in splits["val_good"])


def test_aupro_connected_component_equal_weighting() -> None:
    """Verify AUPRO weights a tiny 4px defect equally to a large 400px defect (unlike Pixel AUROC)."""
    rng = np.random.default_rng(7)
    masks = np.zeros((2, 64, 64), dtype=np.uint8)
    masks[0, 10:30, 10:30] = 1  # Large 400-pixel defect
    masks[1, 40:42, 40:42] = 1  # Tiny 4-pixel defect

    # Continuous low-level background noise in [0.05, 0.25] avoids degenerate zero-ties
    base_bg = rng.uniform(0.05, 0.25, size=(2, 64, 64)).astype(np.float32)

    # Case A: Both regions detected cleanly -> AUPRO@0.3 near 1.0
    perfect_maps = base_bg.copy()
    perfect_maps[masks == 1] = 1.0
    aupro_perfect = compute_pixel_aupro(masks, perfect_maps, max_fpr=0.30)
    assert aupro_perfect > 0.99

    # Case B: Detector catches ONLY the 400px region (1.0) and completely misses the 4px region (0.0).
    # Pixel AUROC stays ~0.99 because 400/404 defect pixels rank highest,
    # whereas per-region AUPRO@0.3 drops right to ~0.50!
    missed_small_maps = base_bg.copy()
    missed_small_maps[0, 10:30, 10:30] = 1.0
    missed_small_maps[1, 40:42, 40:42] = 0.0

    pix_auroc = compute_pixel_auroc(masks, missed_small_maps)
    aupro_half = compute_pixel_aupro(masks, missed_small_maps, max_fpr=0.30)

    assert pix_auroc > 0.98
    assert 0.49 <= aupro_half <= 0.51


def test_classical_ssim_end_to_end_and_leak_free_calibration(synthetic_mvtec_root: Path) -> None:
    """Verify ClassicalSSIMBaseline detects defects on aligned synthetic objects using val_good calibration."""
    fit_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="fit_good", seed=42)
    val_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="val_good", seed=42)
    test_ds = MVTecDataset(synthetic_mvtec_root, "bottle", split="test", seed=42)

    baseline = ClassicalSSIMBaseline().fit([fit_ds[i].image_rgb for i in range(len(fit_ds))])
    val_scores, _ = baseline.predict_batch([val_ds[i].image_rgb for i in range(len(val_ds))])

    test_samples = [test_ds[i] for i in range(len(test_ds))]
    test_scores, test_maps = baseline.predict_batch([s.image_rgb for s in test_samples])
    test_labels = np.asarray([s.label for s in test_samples], dtype=np.int32)
    test_masks = np.stack([s.mask for s in test_samples], axis=0)

    expected_tau = calibrate_threshold_from_val_good(val_scores, quantile=0.98)
    res = evaluate_predictions(
        category="bottle",
        method="classical_ssim",
        n_fit_good=len(fit_ds),
        val_good_scores=val_scores,
        test_labels=test_labels,
        test_scores=test_scores,
        test_masks=test_masks,
        test_anomaly_maps=test_maps,
        val_quantile=0.98,
    )

    assert np.isclose(res.calibrated_threshold, expected_tau)
    assert res.image_auroc > 0.99
    # 11x11 Gaussian SSIM window + 5x5 blur creates a ~6px border halo around step-edge masks (~0.984)
    assert res.pixel_auroc > 0.97
    assert res.pixel_aupro_03 > 0.93
