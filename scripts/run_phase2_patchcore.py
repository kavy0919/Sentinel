"""CP 9 / Phase 2 Benchmark: PatchCore (100%, 10%, 1% Coreset) on MVTec AD."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from sentinel.data.mvtec import MVTecDataset
from sentinel.features.extractor import (
    PatchCoreExtractor,
    extract_dataset_patches,
    select_device,
)
from sentinel.index.coreset import build_coreset_memory_bank
from sentinel.index.faiss_scorer import FaissPatchScorer
from sentinel.metrics.evaluation import calibrate_threshold, evaluate_category


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    root = Path(cfg["dataset"]["root"])
    categories: list[str] = cfg["dataset"]["categories"]
    seed = int(cfg["dataset"].get("seed", 42))
    pc_cfg = cfg.get("patchcore", {})
    ratios: list[float] = pc_cfg.get("coreset_ratios", [1.0, 0.10, 0.01])
    n_neighbors = int(pc_cfg.get("n_neighbors", 9))
    proj_dim = int(pc_cfg.get("proj_dim", 128))
    quantile = float(cfg.get("calibration", {}).get("quantile", 0.98))

    out_dir = Path("artifacts/phase2")
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = select_device()
    extractor = PatchCoreExtractor(pretrained=True).to(device)
    rows: list[dict[str, str | float | int]] = []
    print(f"[Phase 2] PatchCore on {categories} | device={device} | ratios={ratios}")

    for cat in categories:
        fit_ds = MVTecDataset(root, cat, split="fit_good", seed=seed)
        val_ds = MVTecDataset(root, cat, split="val_good", seed=seed)
        test_ds = MVTecDataset(root, cat, split="test", seed=seed)

        fit_imgs = [fit_ds[i][0] for i in range(len(fit_ds))]
        val_imgs = [val_ds[i][0] for i in range(len(val_ds))]
        test_items = [test_ds[i] for i in range(len(test_ds))]
        test_imgs = [it[0] for it in test_items]
        labels = np.array([it[2] for it in test_items], dtype=np.int32)
        masks = np.stack([it[1] for it in test_items], axis=0)

        fit_patches = extract_dataset_patches(fit_imgs, extractor, device, 16)
        val_patches = extract_dataset_patches(val_imgs, extractor, device, 16)
        t_ext = time.perf_counter()
        test_patches = extract_dataset_patches(test_imgs, extractor, device, 16)
        ext_ms = ((time.perf_counter() - t_ext) / len(test_imgs)) * 1000.0

        for ratio in ratios:
            method = f"patchcore_{round(ratio * 100)}pct"
            bank, _, _ = build_coreset_memory_bank(
                fit_patches, ratio=ratio, proj_dim=proj_dim, seed=seed
            )
            val_scorer = FaissPatchScorer(bank, n_neighbors=n_neighbors)
            val_scores, _ = val_scorer.score_batch(val_patches)
            tau = calibrate_threshold(val_scores, quantile=quantile)

            scorer = FaissPatchScorer(bank, n_neighbors=n_neighbors, threshold=tau)
            t_knn = time.perf_counter()
            test_scores, test_maps = scorer.score_batch(test_patches)
            knn_ms = ((time.perf_counter() - t_knn) / len(test_imgs)) * 1000.0

            if np.isclose(ratio, 0.01):
                scorer.save(models_dir / cat)

            res = evaluate_category(
                cat,
                method,
                val_scores,
                labels,
                test_scores,
                masks,
                test_maps,
                quantile=quantile,
            )
            bank_mb = round(bank.nbytes / (1024.0 * 1024.0), 2)
            row: dict[str, str | float | int] = {
                **res.to_dict(),
                "coreset_ratio": ratio,
                "num_patches": int(bank.shape[0]),
                "bank_mb": bank_mb,
                "knn_ms_per_frame": round(knn_ms, 3),
                "extract_ms_per_frame": round(ext_ms, 3),
            }
            rows.append(row)
            print(
                f"  {cat:10s} [{method:14s}] | ImgAUROC={res.image_auroc:.4f} | "
                f"AUPRO={res.pixel_aupro:.4f} | F1={res.f1:.4f} | "
                f"Bank={bank_mb:6.2f}MB ({knn_ms:.2f} ms kNN)"
            )

    csv_path = out_dir / "phase2_patchcore.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / "phase2_patchcore.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved Phase 2 results & 1% edge banks -> {out_dir}")


if __name__ == "__main__":
    main()
