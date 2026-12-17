"""Prepare a 5-10 row VisA image-ingestion smoke-test Parquet dataset.

Reads VisA samples read-only via Hugging Face `datasets` streaming (`BrachioLab/visa`),
never modifying the official VisA splits. Selects an equal balance of normal
(`*.train`, label=0) and anomalous (`*.test`, label=1) samples across multiple
categories, encodes images as RGB PNG bytes inside the documented Hugging Face
`Image()` Parquet representation (`{bytes, path}`), and writes:
    - outputs/visa_smoke_test.parquet
    - outputs/visa_smoke_test_manifest.json
    - outputs/prepare_visa_smoke_parquet.log
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset, Features, Image as HfImage, Value, load_dataset
from PIL import Image


DATASET_REPO = "BrachioLab/visa"
DEFAULT_CATEGORIES = ["candle", "capsules", "cashew", "pcb1"]
OUTPUTS_DIR = Path("outputs")
PARQUET_PATH = OUTPUTS_DIR / "visa_smoke_test.parquet"
MANIFEST_PATH = OUTPUTS_DIR / "visa_smoke_test_manifest.json"
LOG_PATH = OUTPUTS_DIR / "prepare_visa_smoke_parquet.log"


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prepare_visa_smoke_parquet")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def pil_to_rgb_png_bytes(img: Image.Image) -> tuple[bytes, tuple[int, int]]:
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue(), rgb.size


def summarize_mask_region(mask: Image.Image | None) -> str:
    if mask is None:
        return "a localized irregular region"
    arr = np.asarray(mask.convert("L"))
    ys, xs = np.where(arr > 0)
    if len(xs) == 0:
        return "a subtle localized irregularity"

    h, w = arr.shape
    cx = float(xs.mean()) / max(w, 1)
    cy = float(ys.mean()) / max(h, 1)
    area_pct = (len(xs) / max(h * w, 1)) * 100.0

    vert = "upper" if cy < 0.33 else ("lower" if cy > 0.67 else "central")
    horiz = "left" if cx < 0.33 else ("right" if cx > 0.67 else "center")
    quadrant = "center" if (vert == "central" and horiz == "center") else f"{vert}-{horiz}"
    return f"the {quadrant} region (~{area_pct:.2f}% of image area)"


def build_prompt(category: str) -> str:
    return (
        f"Inspect this {category} product image for manufacturing or surface anomalies. "
        "Determine whether the item is normal or anomalous, describe the visual evidence, "
        "and state your final reasoning verdict."
    )


def build_completion(category: str, label: int, mask: Image.Image | None) -> str:
    if label == 0:
        return (
            f"Assessment: Normal. Visual inspection of the {category} shows uniform surface "
            "texture and intact geometry with no cracks, contamination, missing parts, or "
            "structural defects. Verdict: Normal (no anomaly detected)."
        )
    region_desc = summarize_mask_region(mask)
    return (
        f"Assessment: Anomalous. Visual inspection of the {category} reveals a localized "
        f"surface or structural defect concentrated in {region_desc}, deviating from "
        "defect-free reference appearance. Verdict: Anomalous (defect detected)."
    )


def load_streaming_with_retry(
    repo: str, split: str | None = None, attempts: int = 4
) -> Any:
    for attempt in range(1, attempts + 1):
        try:
            if split is None:
                return load_dataset(repo, streaming=True)
            return load_dataset(repo, split=split, streaming=True)
        except Exception as exc:
            if attempt == attempts:
                raise
            wait_s = 2 * attempt
            logging.getLogger("prepare_visa_smoke_parquet").warning(
                "HF Hub request failed (attempt %d/%d): %s. Retrying in %ds...",
                attempt,
                attempts,
                exc,
                wait_s,
            )
            time.sleep(wait_s)


def sample_rows(categories: list[str], per_class_per_cat: int, logger: logging.Logger) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    logger.info("Loading streaming dataset dictionary once from %s...", DATASET_REPO)
    ds_dict = load_streaming_with_retry(DATASET_REPO)

    for cat in categories:
        train_split = f"{cat}.train"
        test_split = f"{cat}.test"

        logger.info("Streaming %d normal sample(s) from %s (%s)...", per_class_per_cat, DATASET_REPO, train_split)
        ds_train = ds_dict[train_split]
        normal_count = 0
        for idx, row in enumerate(ds_train):
            if int(row["label"]) != 0:
                continue
            png_bytes, (w, h) = pil_to_rgb_png_bytes(row["image"])
            filename = f"{cat}_normal_{idx:03d}.png"
            records.append(
                {
                    "prompt": build_prompt(cat),
                    "completion": build_completion(cat, 0, None),
                    "image": {"bytes": png_bytes, "path": filename},
                    "_meta": {
                        "category": cat,
                        "source_split": train_split,
                        "label": 0,
                        "status": "normal",
                        "width": w,
                        "height": h,
                        "png_bytes": len(png_bytes),
                        "filename": filename,
                    },
                }
            )
            normal_count += 1
            if normal_count >= per_class_per_cat:
                break

        logger.info("Streaming %d anomalous sample(s) read-only from %s (%s)...", per_class_per_cat, DATASET_REPO, test_split)
        ds_test = ds_dict[test_split]
        anom_count = 0
        for idx, row in enumerate(ds_test):
            if int(row["label"]) != 1:
                continue
            png_bytes, (w, h) = pil_to_rgb_png_bytes(row["image"])
            filename = f"{cat}_anomaly_{idx:03d}.png"
            records.append(
                {
                    "prompt": build_prompt(cat),
                    "completion": build_completion(cat, 1, row.get("mask")),
                    "image": {"bytes": png_bytes, "path": filename},
                    "_meta": {
                        "category": cat,
                        "source_split": test_split,
                        "label": 1,
                        "status": "anomaly",
                        "width": w,
                        "height": h,
                        "png_bytes": len(png_bytes),
                        "filename": filename,
                    },
                }
            )
            anom_count += 1
            if anom_count >= per_class_per_cat:
                break

    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VisA 5-10 row Parquet smoke-test file.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="VisA categories to sample (default: candle capsules cashew pcb1 -> 8 rows).",
    )
    parser.add_argument(
        "--per-class-per-category",
        type=int,
        default=1,
        help="Normal and anomaly samples per category (default: 1 -> 2 rows/category).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = configure_logging()

    records = sample_rows(args.categories, args.per_class_per_category, logger)
    total = len(records)
    if not (5 <= total <= 10):
        logger.warning("Sampled %d rows (requested range is 5-10).", total)

    features = Features(
        {
            "prompt": Value("string"),
            "completion": Value("string"),
            "image": HfImage(),
        }
    )

    dataset_dict = {
        "prompt": [r["prompt"] for r in records],
        "completion": [r["completion"] for r in records],
        "image": [r["image"] for r in records],
    }

    hf_ds = Dataset.from_dict(dataset_dict, features=features)
    hf_ds.to_parquet(str(PARQUET_PATH))

    pf = pq.ParquetFile(PARQUET_PATH)
    schema_str = str(pf.schema_arrow)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": DATASET_REPO,
        "official_test_split_modified": False,
        "parquet_path": str(PARQUET_PATH),
        "parquet_file_bytes": PARQUET_PATH.stat().st_size,
        "row_count": total,
        "normal_count": sum(1 for r in records if r["_meta"]["label"] == 0),
        "anomaly_count": sum(1 for r in records if r["_meta"]["label"] == 1),
        "columns": hf_ds.column_names,
        "arrow_schema": schema_str,
        "samples": [
            {
                **r["_meta"],
                "prompt": r["prompt"],
                "completion": r["completion"],
            }
            for r in records
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("Wrote %s (%d rows, %d bytes)", PARQUET_PATH, total, PARQUET_PATH.stat().st_size)
    logger.info("Arrow schema:\n%s", schema_str)
    logger.info("Saved sample manifest to %s", MANIFEST_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
