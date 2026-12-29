"""CP 3: Unit tests proving zero split leakage, seed determinism, and exact 224x224 shapes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sentinel.data.mvtec import MVTecDataset


@pytest.fixture
def synthetic_mvtec(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    cat = tmp_path / "bottle"
    for sub in ("train/good", "test/good", "test/crack", "ground_truth/crack"):
        (cat / sub).mkdir(parents=True, exist_ok=True)

    for i in range(20):
        img = rng.integers(40, 200, size=(300, 300, 3), dtype=np.uint8)  # Shape: (300, 300, 3)
        cv2.imwrite(str(cat / "train/good" / f"{i:03d}.png"), img)

    for i in range(4):
        good = rng.integers(40, 200, size=(300, 300, 3), dtype=np.uint8)  # Shape: (300, 300, 3)
        cv2.imwrite(str(cat / "test/good" / f"{i:03d}.png"), good)

        bad = rng.integers(40, 200, size=(300, 300, 3), dtype=np.uint8)  # Shape: (300, 300, 3)
        mask = np.zeros((300, 300), dtype=np.uint8)  # Shape: (300, 300) uint8 {0}
        mask[120:180, 120:180] = 255  # Shape: (60, 60) centered defect region
        cv2.imwrite(str(cat / "test/crack" / f"{i:03d}.png"), bad)
        cv2.imwrite(str(cat / "ground_truth/crack" / f"{i:03d}_mask.png"), mask)

    return tmp_path


def test_zero_path_leakage_and_seed_determinism(synthetic_mvtec: Path) -> None:
    fit_ds = MVTecDataset(synthetic_mvtec, "bottle", split="fit_good", fit_ratio=0.85, seed=42)
    val_ds = MVTecDataset(synthetic_mvtec, "bottle", split="val_good", fit_ratio=0.85, seed=42)
    test_ds = MVTecDataset(synthetic_mvtec, "bottle", split="test", fit_ratio=0.85, seed=42)

    fit_paths = {s.image_path for s in fit_ds.samples}
    val_paths = {s.image_path for s in val_ds.samples}
    test_paths = {s.image_path for s in test_ds.samples}

    assert len(fit_ds) == 17 and len(val_ds) == 3 and len(test_ds) == 8
    assert fit_paths.isdisjoint(val_paths)
    assert fit_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    fit_repeat = MVTecDataset(synthetic_mvtec, "bottle", split="fit_good", fit_ratio=0.85, seed=42)
    fit_other_seed = MVTecDataset(
        synthetic_mvtec, "bottle", split="fit_good", fit_ratio=0.85, seed=99
    )
    assert [s.image_path for s in fit_ds.samples] == [s.image_path for s in fit_repeat.samples]
    assert {s.image_path for s in fit_ds.samples} != {s.image_path for s in fit_other_seed.samples}


def test_shapes_dtypes_and_binary_mask_alignment(synthetic_mvtec: Path) -> None:
    fit_ds = MVTecDataset(synthetic_mvtec, "bottle", split="fit_good")
    test_ds = MVTecDataset(synthetic_mvtec, "bottle", split="test")

    norm_img, norm_mask, norm_lbl, _ = fit_ds[0]  # Shapes: (224, 224, 3), (224, 224)
    assert norm_img.shape == (224, 224, 3) and norm_img.dtype == np.uint8
    assert norm_mask.shape == (224, 224) and norm_mask.dtype == np.uint8
    assert norm_lbl == 0 and int( norm_mask.sum() ) == 0

    bad_idx = next(i for i, s in enumerate(test_ds.samples) if s.label == 1)
    bad_img, bad_mask, bad_lbl, defect = test_ds[bad_idx]  # Shapes: (224, 224, 3), (224, 224)
    assert bad_img.shape == (224, 224, 3) and bad_lbl == 1 and defect == "crack"
    assert set(np.unique(bad_mask).tolist()) == {0, 1}
    assert int(bad_mask[112, 112]) == 1
