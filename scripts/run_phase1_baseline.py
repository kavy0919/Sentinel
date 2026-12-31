"""CP 5 / Phase 1 Complete Benchmark: Classical LAB-CLAHE + SSIM across MVTec AD."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from sentinel.baseline.ssim_baseline import build_golden_template, compute_ssim_anomaly
from sentinel.data.mvtec import MVTecDataset
from sentinel.metrics.evaluation import evaluate_category


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    root = Path(cfg["dataset"]["root"])
    categories: list[str] = cfg["dataset"]["categories"]
    out_dir = Path("artifacts/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | float]] = []
    print(f"[Phase 1] Running Classical LAB-CLAHE + SSIM on {categories}")

    for cat in categories:
        fit_ds = MVTecDataset(root, cat, split="fit_good")
        val_ds = MVTecDataset(root, cat, split="val_good")
        test_ds = MVTecDataset(root, cat, split="test")

        template = build_golden_template([fit_ds[i][0] for i in range(len(fit_ds))])  # (224,224,3)
        val_scores = np.array(
            [compute_ssim_anomaly(val_ds[i][0], template)[0] for i in range(len(val_ds))]
        )  # Shape: (N_val,)

        test_items = [test_ds[i] for i in range(len(test_ds))]
        labels = np.array([it[2] for it in test_items], dtype=np.int32)  # Shape: (N_test,)
        masks = np.stack([it[1] for it in test_items], axis=0)  # Shape: (N_test, 224, 224)

        t0 = time.perf_counter()
        preds = [compute_ssim_anomaly(it[0], template) for it in test_items]
        ms_per_frame = ((time.perf_counter() - t0) / len(test_items)) * 1000.0

        scores = np.array([p[0] for p in preds], dtype=np.float64)  # Shape: (N_test,)
        maps = np.stack([p[1] for p in preds], axis=0)  # Shape: (N_test, 224, 224)

        res = evaluate_category(cat, "classical_ssim", val_scores, labels, scores, masks, maps)
        row = {**res.to_dict(), "ms_per_frame": round(ms_per_frame, 3)}
        rows.append(row)
        print(
            f"  {cat:10s} | ImgAUROC={res.image_auroc:.4f} | PixAUROC={res.pixel_auroc:.4f} | "
            f"AUPRO@0.3={res.pixel_aupro:.4f} | FAR={res.false_alarm_rate:.4f} | "
            f"F1={res.f1:.4f} ({ms_per_frame:.2f} ms)"
        )

    with (out_dir / "phase1_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "phase1_baseline.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved Phase 1 results -> {out_dir}")


if __name__ == "__main__":
    main()
