#!/usr/bin/env python3
"""Utility to convert the pas-gtuft dataset layout into the CSV format
expected by train_EfficientSAM_HATs.py."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Sequence

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate train/val CSV files for the pas-gtuft dataset."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Path that contains the pas-gtuft PNG pairs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/pas_gtuft"),
        help="Directory where train/val folders with CSVs will be written.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of samples reserved for validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed that controls the train/val shuffling.",
    )
    parser.add_argument(
        "--layer-id",
        type=int,
        default=1,
        help="Layer id assigned to every sample (1 corresponds to the functional-unit layer).",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=3,
        help="Task id inside the selected layer (3 -> tuft, yielding the global task index 8).",
    )
    parser.add_argument(
        "--scale-id",
        type=int,
        default=0,
        help="Scale id stored in the CSV. Keep 0 when the dataset does not provide multi-scale crops.",
    )
    parser.add_argument(
        "--mask-filter",
        type=str,
        default="tuft",
        help="Substring that must appear in the mask filename. Leave empty to accept the first *_mask* file.",
    )
    return parser.parse_args()


def discover_pairs(
    images_dir: Path, mask_filter: str, layer_id: int, task_id: int, scale_id: int
) -> List[dict]:
    if not images_dir.exists():
        raise FileNotFoundError(f"{images_dir} does not exist")

    allowed_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    records: List[dict] = []
    for image_path in sorted(p for p in images_dir.rglob("*") if p.is_file()):
        if image_path.suffix.lower() not in allowed_ext:
            continue
        if "mask" in image_path.name.lower():
            continue
        if image_path.name.startswith("."):
            continue

        candidates = sorted(
            image_path.parent.glob(f"{image_path.stem}_mask*")
        )
        if mask_filter:
            candidates = [
                c for c in candidates if mask_filter.lower() in c.name.lower()
            ]
        candidates = [c for c in candidates if c.suffix.lower() in allowed_ext]

        if not candidates:
            raise FileNotFoundError(
                f"Could not locate a mask that matches {image_path.name}"
            )

        mask_path = candidates[0]
        records.append(
            {
                "image_path": str(image_path.resolve()),
                "label_path": str(mask_path.resolve()),
                "name": image_path.stem,
                "layer_id": layer_id,
                "task_id": task_id,
                "scale_id": scale_id,
            }
        )
    if not records:
        raise RuntimeError(f"No image/mask pairs were discovered in {images_dir}")
    return records


def split_records(
    records: Sequence[dict], val_ratio: float, seed: int
) -> tuple[List[dict], List[dict]]:
    rng = list(records)
    if seed is not None:
        import random

        random.Random(seed).shuffle(rng)
    total = len(rng)
    val_len = int(total * val_ratio)
    if val_len >= total:
        val_len = max(0, total - 1)
    train_records = rng[val_len:]
    val_records = rng[:val_len]
    if not train_records:
        raise RuntimeError("Train split would be empty; reduce --val-ratio.")
    return train_records, val_records


def write_split(records: Sequence[dict], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_records(records)
    df.to_csv(destination, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    args = parse_args()
    records = discover_pairs(
        args.images_dir, args.mask_filter, args.layer_id, args.task_id, args.scale_id
    )
    train_records, val_records = split_records(records, args.val_ratio, args.seed)

    train_csv = args.output_root / "train" / "data_list.csv"
    val_csv = args.output_root / "val" / "data_list.csv"
    write_split(train_records, train_csv)
    if val_records:
        write_split(val_records, val_csv)
    else:
        val_csv.parent.mkdir(parents=True, exist_ok=True)
        val_csv.write_text("image_path,label_path,name,layer_id,task_id,scale_id\n")

    print(f"Wrote {len(train_records)} training samples to {train_csv}")
    print(f"Wrote {len(val_records)} validation samples to {val_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[prepare_pas_gtuft_csv] {exc}", file=sys.stderr)
        raise
