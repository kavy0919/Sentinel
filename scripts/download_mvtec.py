"""Selective MVTec AD downloader for non-commercial research (CC BY-NC-SA 4.0).

Dataset Attribution:
    Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
    Anomaly Detection", CVPR 2019 / IJCV 2021.
    Official source: https://www.mvtec.com/company/research/datasets/mvtec-ad
    License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download selected MVTec AD categories into data/mvtec_ad."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override target directory (defaults to dataset.root in YAML).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Specific categories to download (defaults to 5-category subset in YAML).",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="Download all 15 MVTec AD categories (~4.9 GB).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="foersben/mvtec-ad",
        help="Hugging Face dataset mirror preserving native MVTec AD folder layout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    target_dir = (
        args.output_dir if args.output_dir is not None else Path(cfg["dataset"]["root"])
    ).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    if args.all_categories:
        categories = list(cfg["dataset"]["all_categories"])
    elif args.categories is not None:
        categories = list(args.categories)
    else:
        categories = list(cfg["dataset"]["categories"])

    allow_patterns = ["license.txt", "readme.txt", "README.md"]
    for cat in categories:
        allow_patterns.append(f"{cat}/**")

    print("MVTec AD is licensed strictly for NON-COMMERCIAL research under CC BY-NC-SA 4.0.")
    print(f"Downloading categories {categories} -> {target_dir} ...")

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
    )

    print("\nVerifying directory layout:")
    for cat in categories:
        cat_dir = target_dir / cat
        ok = (cat_dir / "train" / "good").exists() and (cat_dir / "test").exists()
        status = "OK" if ok else "MISSING"
        print(f"  - {cat:12s}: {status}")


if __name__ == "__main__":
    main()
