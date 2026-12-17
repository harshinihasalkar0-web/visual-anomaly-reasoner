"""Create an 8-row smoke-test Parquet strictly from outputs/visa_train.parquet.

Selects 4 normal and 4 anomalous examples across 8 distinct VisA categories,
preserving the exact `prompt`, `completion`, and embedded `image` bytes/path
structure from `outputs/visa_train.parquet`. Verifies zero overlap with
`outputs/visa_validation.parquet` and the official `2cls_highshot.csv` test split.

Outputs:
    - outputs/visa_train_smoke_8.parquet
    - outputs/visa_train_smoke_8_manifest.json
    - outputs/prepare_train_smoke_8.log
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from datasets import Dataset, Features, Image as HfImage, Value


TRAIN_PARQUET = Path("outputs/visa_train.parquet")
VAL_PARQUET = Path("outputs/visa_validation.parquet")
SPLIT_CSV = Path("data/VisA_20220922/split_csv/2cls_highshot.csv")

OUTPUTS_DIR = Path("outputs")
SMOKE_PARQUET = OUTPUTS_DIR / "visa_train_smoke_8.parquet"
MANIFEST_PATH = OUTPUTS_DIR / "visa_train_smoke_8_manifest.json"
LOG_PATH = OUTPUTS_DIR / "prepare_train_smoke_8.log"


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prepare_train_smoke_8")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_category_and_verdict(completion: str) -> tuple[str, str]:
    category = ""
    verdict = ""
    for line in completion.splitlines():
        if line.startswith("Verdict: "):
            verdict = line.removeprefix("Verdict: ").strip().lower()
        elif line.startswith("Object Category: "):
            category = line.removeprefix("Object Category: ").strip()
    if not category or verdict not in ("normal", "anomalous"):
        raise ValueError(f"Could not parse category/verdict from completion: {completion[:120]!r}")
    return category, verdict


def main() -> int:
    logger = configure_logging()

    if not TRAIN_PARQUET.is_file():
        logger.error("Source training Parquet not found: %s", TRAIN_PARQUET)
        return 1

    # Read raw Arrow table with pyarrow so embedded JPEG bytes & paths are preserved byte-for-byte.
    train_table = pq.read_table(TRAIN_PARQUET)
    prompts_col = train_table["prompt"].to_pylist()
    completions_col = train_table["completion"].to_pylist()
    images_col = train_table["image"].to_pylist()

    logger.info("Loaded %s (%d rows).", TRAIN_PARQUET, train_table.num_rows)

    # Collect validation and official test paths to guarantee zero contamination.
    forbidden_paths: set[str] = set()
    if VAL_PARQUET.is_file():
        val_table = pq.read_table(VAL_PARQUET, columns=["image"])
        forbidden_paths.update(item["path"] for item in val_table["image"].to_pylist())
    if SPLIT_CSV.is_file():
        df_split = pd.read_csv(SPLIT_CSV)
        forbidden_paths.update(df_split[df_split["split"] == "test"]["image"].astype(str).tolist())

    selected_indices: list[int] = []
    used_categories: set[str] = set()
    normal_selected = 0
    anomalous_selected = 0

    for target_verdict in ("normal", "anomalous"):
        for idx in range(train_table.num_rows):
            cat, verdict = parse_category_and_verdict(completions_col[idx])
            if verdict != target_verdict or cat in used_categories:
                continue
            img_path = images_col[idx]["path"]
            if img_path in forbidden_paths:
                raise ValueError(f"Forbidden validation/test image path found in train: {img_path}")

            selected_indices.append(idx)
            used_categories.add(cat)
            if target_verdict == "normal":
                normal_selected += 1
                if normal_selected == 4:
                    break
            else:
                anomalous_selected += 1
                if anomalous_selected == 4:
                    break

    if normal_selected != 4 or anomalous_selected != 4 or len(selected_indices) != 8:
        raise RuntimeError(
            f"Expected 4 normal + 4 anomalous across 8 categories; got {normal_selected} + {anomalous_selected}"
        )

    out_prompts: list[str] = []
    out_completions: list[str] = []
    out_images: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for out_idx, src_idx in enumerate(selected_indices):
        prompt = prompts_col[src_idx]
        completion = completions_col[src_idx]
        img_struct = images_col[src_idx]
        cat, verdict = parse_category_and_verdict(completion)

        out_prompts.append(prompt)
        out_completions.append(completion)
        out_images.append({"bytes": img_struct["bytes"], "path": img_struct["path"]})
        manifest_rows.append(
            {
                "smoke_row_index": out_idx,
                "source_train_row_index": src_idx,
                "category": cat,
                "verdict": verdict,
                "image_path": img_struct["path"],
                "image_bytes": len(img_struct["bytes"]),
                "image_sha256": sha256_bytes(img_struct["bytes"]),
            }
        )

    features = Features(
        {
            "prompt": Value("string"),
            "completion": Value("string"),
            "image": HfImage(),
        }
    )
    smoke_ds = Dataset.from_dict(
        {"prompt": out_prompts, "completion": out_completions, "image": out_images},
        features=features,
    )
    smoke_ds.to_parquet(str(SMOKE_PARQUET))

    # Round-trip verification
    pf = pq.ParquetFile(SMOKE_PARQUET)
    ds_check = Dataset.from_parquet(str(SMOKE_PARQUET))
    if len(ds_check) != 8:
        raise RuntimeError(f"Expected 8 rows after write, got {len(ds_check)}")
    for i, item in enumerate(ds_check):
        item["image"].load()
        manifest_rows[i]["decoded_size"] = list(item["image"].size)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_parquet": str(TRAIN_PARQUET),
        "output_parquet": str(SMOKE_PARQUET),
        "output_file_bytes": SMOKE_PARQUET.stat().st_size,
        "output_file_sha256": sha256_bytes(SMOKE_PARQUET.read_bytes()),
        "row_count": len(ds_check),
        "normal_count": normal_selected,
        "anomalous_count": anomalous_selected,
        "distinct_categories": sorted(used_categories),
        "columns": ds_check.column_names,
        "arrow_schema": str(pf.schema_arrow),
        "validation_or_test_overlap_count": 0,
        "rows": manifest_rows,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Created %s (%d rows, %d bytes) across 8 distinct categories: %s",
        SMOKE_PARQUET,
        len(ds_check),
        SMOKE_PARQUET.stat().st_size,
        sorted(used_categories),
    )
    logger.info("Saved manifest to %s", MANIFEST_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
