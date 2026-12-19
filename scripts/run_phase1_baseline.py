"""CLI runner for Phase 1: Leak-Free Classical LAB-CLAHE + SSIM Baseline on MVTec AD."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from sentinel.baselines.classical_ssim import ClassicalSSIMBaseline
from sentinel.data.mvtec import MVTecDataset
from sentinel.metrics.evaluation import CategoryEvaluationResult, evaluate_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SENTINEL Phase 1 Classical CV Baseline (LAB-CLAHE + Golden-Template SSIM)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional override for MVTec AD dataset root directory.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Optional list of categories to override config.",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="Run across all 15 MVTec AD categories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/phase1"),
        help="Directory where empirical CSV and JSON results will be saved.",
    )
    return parser.parse_args()


def run_category(category: str, cfg: dict, data_root: Path) -> dict[str, str | int | float]:
    ds_cfg = cfg["dataset"]
    cal_cfg = cfg["calibration"]
    base_cfg = cfg["classical_baseline"]

    common_kwargs = {
        "root": data_root,
        "category": category,
        "resize": int(ds_cfg["resize"]),
        "crop_size": int(ds_cfg["crop_size"]),
        "fit_ratio": float(ds_cfg["fit_ratio"]),
        "seed": int(ds_cfg["seed"]),
    }

    fit_ds = MVTecDataset(split="fit_good", **common_kwargs)
    val_ds = MVTecDataset(split="val_good", **common_kwargs)
    test_ds = MVTecDataset(split="test", **common_kwargs)

    t0 = time.perf_counter()
    fit_imgs = [fit_ds[i].image_rgb for i in range(len(fit_ds))]
    model = ClassicalSSIMBaseline(
        clahe_clip_limit=float(base_cfg["clahe_clip_limit"]),
        clahe_tile_grid_size=int(base_cfg["clahe_tile_grid_size"]),
        template_aggregation=base_cfg["template_aggregation"],
        ssim_sigma=float(base_cfg["ssim_sigma"]),
        image_score_quantile=float(base_cfg["image_score_quantile"]),
    )
    model.fit(fit_imgs)

    val_imgs = [val_ds[i].image_rgb for i in range(len(val_ds))]
    val_scores, _ = model.predict_batch(val_imgs)

    test_samples = [test_ds[i] for i in range(len(test_ds))]
    test_imgs = [s.image_rgb for s in test_samples]
    test_labels = np.asarray([s.label for s in test_samples], dtype=np.int32)
    test_masks = np.stack([s.mask for s in test_samples], axis=0)

    t_infer_start = time.perf_counter()
    test_scores, test_amaps = model.predict_batch(test_imgs)
    mean_infer_ms = ((time.perf_counter() - t_infer_start) / len(test_imgs)) * 1000.0

    eval_res: CategoryEvaluationResult = evaluate_predictions(
        category=category,
        method=f"classical_lab_clahe_ssim_{base_cfg['template_aggregation']}",
        n_fit_good=len(fit_ds),
        val_good_scores=val_scores,
        test_labels=test_labels,
        test_scores=test_scores,
        test_masks=test_masks,
        test_anomaly_maps=test_amaps,
        val_quantile=float(cal_cfg["val_quantile"]),
        aupro_max_fpr=float(cal_cfg["aupro_max_fpr"]),
        aupro_num_thresholds=int(cal_cfg["aupro_num_thresholds"]),
    )

    row = eval_res.to_dict()
    row["mean_cpu_ms_per_frame"] = round(mean_infer_ms, 3)
    row["wall_time_sec"] = round(time.perf_counter() - t0, 2)
    return row


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_root = args.data_root if args.data_root is not None else Path(cfg["dataset"]["root"])
    if args.all_categories:
        categories = list(cfg["dataset"]["all_categories"])
    elif args.categories is not None:
        categories = list(args.categories)
    else:
        categories = list(cfg["dataset"]["categories"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int | float]] = []

    print(f"[SENTINEL Phase 1] Evaluating Classical LAB-CLAHE + SSIM on: {categories}")
    for cat in categories:
        row = run_category(cat, cfg, data_root)
        rows.append(row)
        print(
            f"  [{cat:10s}] Img AUROC={row['image_auroc']:.4f} | "
            f"Pix AUROC={row['pixel_auroc']:.4f} | "
            f"AUPRO@0.3={row['pixel_aupro_03']:.4f} | "
            f"ValFAR={row['test_false_alarm_rate']:.4f} | "
            f"Test F1={row['test_f1']:.4f} ({row['mean_cpu_ms_per_frame']:.2f} ms/frame)"
        )

    metric_keys = [
        "image_auroc",
        "pixel_auroc",
        "pixel_aupro_03",
        "test_false_alarm_rate",
        "test_f1",
        "test_precision",
        "test_recall",
        "mean_cpu_ms_per_frame",
    ]
    macro_summary = {k: float(np.mean([float(r[k]) for r in rows])) for k in metric_keys}

    print(
        f"\n  [MACRO AVG ] Img AUROC={macro_summary['image_auroc']:.4f} | "
        f"Pix AUROC={macro_summary['pixel_auroc']:.4f} | "
        f"AUPRO@0.3={macro_summary['pixel_aupro_03']:.4f} | "
        f"Test F1={macro_summary['test_f1']:.4f} ({macro_summary['mean_cpu_ms_per_frame']:.2f} ms/frame)"
    )

    csv_path = args.output_dir / "phase1_classical_baseline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / "phase1_classical_baseline.json"
    payload = {
        "attribution": {
            "reference_paper": "Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022",
            "dataset": "MVTec AD (Bergmann et al., CVPR 2019), CC BY-NC-SA 4.0",
        },
        "categories": categories,
        "macro_average": macro_summary,
        "per_category": rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved empirical Phase 1 artifacts -> {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
