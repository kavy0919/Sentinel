"""Deterministic leak-free MVTec AD loader (CC BY-NC-SA 4.0 | Roth et al., CVPR 2022)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CATEGORIES: tuple[str, ...] = ("bottle", "metal_nut", "transistor", "hazelnut", "tile")


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path | None
    label: int  # 0 = normal ("good"), 1 = anomalous
    defect_type: str


def center_crop(arr: np.ndarray, crop_size: int = 224) -> np.ndarray:
    h, w = arr.shape[:2]  # Shape: (H, W, ...) -> spatial height and width
    top, left = (h - crop_size) // 2, (w - crop_size) // 2
    return arr[top : top + crop_size, left : left + crop_size]  # Shape: (crop_size, crop_size, ...)


def load_image_rgb(path: Path, resize: int = 256, crop_size: int = 224) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)  # Shape: (H_raw, W_raw, 3) uint8 BGR
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # Shape: (H_raw, W_raw, 3) uint8 RGB
    resized = cv2.resize(
        rgb, (resize, resize), interpolation=cv2.INTER_AREA
    )  # Shape: (256, 256, 3)
    return center_crop(resized, crop_size)  # Shape: (224, 224, 3) uint8 RGB


def load_mask(path: Path | None, resize: int = 256, crop_size: int = 224) -> np.ndarray:
    if path is None:
        return np.zeros((crop_size, crop_size), dtype=np.uint8)  # Shape: (224, 224) uint8 {0}
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # Shape: (H_raw, W_raw) uint8 {0, 255}
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    resized = cv2.resize(
        raw, (resize, resize), interpolation=cv2.INTER_NEAREST
    )  # Shape: (256, 256)
    cropped = center_crop(resized, crop_size)  # Shape: (224, 224) uint8
    return (cropped > 127).astype(np.uint8)  # Shape: (224, 224) uint8 {0, 1}


def build_splits(
    root: str | Path, category: str, fit_ratio: float = 0.85, seed: int = 42
) -> dict[str, list[Sample]]:
    cat_dir = Path(root).expanduser().resolve() / category
    good_paths = sorted((cat_dir / "train" / "good").glob("*.png"))
    if len(good_paths) < 2:
        raise FileNotFoundError(f"Need >=2 normal train images in {cat_dir / 'train' / 'good'}")

    perm = np.random.default_rng(seed).permutation(len(good_paths))  # Shape: (N_train,) int64
    n_fit = min(max(1, round(len(good_paths) * fit_ratio)), len(good_paths) - 1)
    fit_idx = sorted(perm[:n_fit].tolist())
    val_idx = sorted(perm[n_fit:].tolist())

    fit_good = [Sample(good_paths[i].resolve(), None, 0, "good") for i in fit_idx]
    val_good = [Sample(good_paths[i].resolve(), None, 0, "good") for i in val_idx]

    test_samples: list[Sample] = []
    for defect_dir in sorted(d for d in (cat_dir / "test").iterdir() if d.is_dir()):
        is_good = defect_dir.name == "good"
        for img_p in sorted(defect_dir.glob("*.png")):
            mask_p = (
                None
                if is_good
                else (
                    cat_dir / "ground_truth" / defect_dir.name / f"{img_p.stem}_mask.png"
                ).resolve()
            )
            if mask_p is not None and not mask_p.exists():
                raise FileNotFoundError(f"Missing ground-truth mask: {mask_p}")
            test_samples.append(
                Sample(img_p.resolve(), mask_p, 0 if is_good else 1, defect_dir.name)
            )

    return {"fit_good": fit_good, "val_good": val_good, "test": test_samples}


@dataclass
class MVTecDataset:
    root: str | Path
    category: str
    split: str
    resize: int = 256
    crop_size: int = 224
    fit_ratio: float = 0.85
    seed: int = 42

    def __post_init__(self) -> None:
        self.samples: list[Sample] = build_splits(
            self.root, self.category, self.fit_ratio, self.seed
        )[self.split]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, int, str]:
        s = self.samples[idx]
        img = load_image_rgb(
            s.image_path, self.resize, self.crop_size
        )  # Shape: (224, 224, 3) uint8
        mask = load_mask(s.mask_path, self.resize, self.crop_size)  # Shape: (224, 224) uint8 {0, 1}
        return img, mask, s.label, s.defect_type
