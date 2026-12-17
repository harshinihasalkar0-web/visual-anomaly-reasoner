"""Build leakage-free VisA multimodal SFT train and validation Parquet datasets.

Uses the official `split_csv/2cls_highshot.csv` split:
  - Train:      1,320 rows (55 normal + 55 anomalous per category across 12 categories)
  - Validation:   120 rows ( 5 normal +  5 anomalous per category across 12 categories)
  - Official Test: 4,328 rows preserved completely untouched for independent evaluation

Preserves full native image resolution by embedding original `.JPG` bytes in the
Hugging Face `Image()` Parquet representation (`struct<bytes: binary, path: string>`).
Derives structured completions strictly from `image_anno.csv` and ground-truth
segmentation masks (`Data/Masks/Anomaly/*.png`) without inventing defect causes or
exposing masks/ground-truth labels in model inputs.

Outputs:
  - outputs/visa_train.parquet
  - outputs/visa_validation.parquet
  - outputs/dataset_manifest.json
  - outputs/dataset_validation_report.md
  - outputs/build_visa_dataset.log
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasets import Dataset, Features, Image as HfImage, Value
from PIL import Image


VISA_ROOT = Path("data/VisA_20220922")
SPLIT_CSV = VISA_ROOT / "split_csv/2cls_highshot.csv"
OUTPUTS_DIR = Path("outputs")
TRAIN_PARQUET = OUTPUTS_DIR / "visa_train.parquet"
VAL_PARQUET = OUTPUTS_DIR / "visa_validation.parquet"
MANIFEST_PATH = OUTPUTS_DIR / "dataset_manifest.json"
REPORT_PATH = OUTPUTS_DIR / "dataset_validation_report.md"
LOG_PATH = OUTPUTS_DIR / "build_visa_dataset.log"

SEED = 42
TRAIN_PER_CLASS_PER_CAT = 55
VAL_PER_CLASS_PER_CAT = 5
CANDIDATE_MODEL = "Qwen/Qwen3.5-4B"
TRAINING_METHOD = "multimodal SFT with LoRA"

BBOX_CONVENTION = {
    "format": "[xmin, ymin, xmax, ymax]",
    "scale": [0, 1000],
    "origin": "top-left (0, 0); bottom-right (1000, 1000)",
    "formula": (
        "xmin=round(xmin_px/width*1000), ymin=round(ymin_px/height*1000), "
        "xmax=round((xmax_px+1)/width*1000), ymax=round((ymax_px+1)/height*1000), "
        "clamped to [0, 1000] with xmax>xmin and ymax>ymin"
    ),
}


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("build_visa_dataset")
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


def load_all_annotations(categories: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(VISA_ROOT / cat / "image_anno.csv") for cat in categories]
    anno = pd.concat(frames, ignore_index=True)
    if anno["image"].duplicated().any():
        raise ValueError("Duplicate image paths detected inside image_anno.csv files.")
    return anno


def grid_region_label(cx_norm: float, cy_norm: float) -> str:
    vert = "upper" if cy_norm < (1.0 / 3.0) else ("lower" if cy_norm > (2.0 / 3.0) else "central")
    horiz = "left" if cx_norm < (1.0 / 3.0) else ("right" if cx_norm > (2.0 / 3.0) else "center")
    if vert == "central" and horiz == "center":
        return "center"
    return f"{vert}-{horiz}"


def extract_mask_geometry(
    mask_path: Path, expected_size: tuple[int, int]
) -> dict[str, Any]:
    """Extract normalized bounding boxes, region labels, and area % from a VisA mask."""
    with Image.open(mask_path) as mk:
        if mk.size != expected_size:
            raise ValueError(
                f"Mask size {mk.size} does not match image size {expected_size} for {mask_path}"
            )
        arr = np.asarray(mk)

    if arr.ndim == 3:
        arr = arr[:, :, 0]

    height, width = arr.shape
    total_pixels = int(height * width)
    fg_mask = arr > 0
    fg_pixels = int(fg_mask.sum())
    if fg_pixels == 0:
        raise ValueError(f"Empty anomaly mask: {mask_path}")

    total_area_pct = (fg_pixels / total_pixels) * 100.0
    instance_ids = [int(v) for v in np.unique(arr) if v > 0]

    regions: list[dict[str, Any]] = []
    for inst_id in instance_ids:
        ys, xs = np.where(arr == inst_id)
        inst_pixels = int(len(xs))
        inst_area_pct = (inst_pixels / total_pixels) * 100.0

        xmin_px = int(xs.min())
        xmax_px = int(xs.max())
        ymin_px = int(ys.min())
        ymax_px = int(ys.max())

        xmin = max(0, min(1000, int(round((xmin_px / width) * 1000))))
        ymin = max(0, min(1000, int(round((ymin_px / height) * 1000))))
        xmax = max(0, min(1000, int(round(((xmax_px + 1) / width) * 1000))))
        ymax = max(0, min(1000, int(round(((ymax_px + 1) / height) * 1000))))

        if xmax <= xmin:
            if xmin < 1000:
                xmax = xmin + 1
            else:
                xmin = 999
                xmax = 1000
        if ymax <= ymin:
            if ymin < 1000:
                ymax = ymin + 1
            else:
                ymin = 999
                ymax = 1000

        cx_norm = float(xs.mean()) / width
        cy_norm = float(ys.mean()) / height
        region_name = grid_region_label(cx_norm, cy_norm)

        regions.append(
            {
                "instance_id": inst_id,
                "bbox_1000": [xmin, ymin, xmax, ymax],
                "region": region_name,
                "area_pct": round(inst_area_pct, 4),
                "pixels": inst_pixels,
            }
        )

    # Sort largest defects first so primary anomaly appears first.
    regions.sort(key=lambda r: r["pixels"], reverse=True)

    return {
        "width": width,
        "height": height,
        "total_area_pct": total_area_pct,
        "regions": regions,
    }


def build_prompt(category: str) -> str:
    return (
        f"Inspect this industrial {category} image for manufacturing defects or structural anomalies.\n"
        "Determine whether the sample is Normal or Anomalous.\n"
        "If anomalous, list the observed defect type(s), specify the affected region(s) and "
        "total affected area percentage, and output normalized bounding boxes in "
        "[xmin, ymin, xmax, ymax] format scaled from 0 to 1000 (top-left origin)."
    )


def build_completion(
    category: str,
    split_label: str,
    anno_label: str,
    geometry: dict[str, Any] | None,
) -> str:
    if split_label == "normal":
        if anno_label != "normal":
            raise ValueError(f"Expected anno_label='normal' for normal sample, got {anno_label!r}")
        return (
            "Verdict: Normal\n"
            f"Object Category: {category}\n"
            "Defect Types: None\n"
            "Affected Area: 0.00%\n"
            "Defect Regions: None\n"
            "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): []\n"
            f"Summary: Normal {category} sample with no annotated defects."
        )

    if geometry is None:
        raise ValueError("Anomaly sample requires mask geometry.")

    bboxes = [r["bbox_1000"] for r in geometry["regions"]]
    region_parts = [
        f"{r['region']} ({r['area_pct']:.2f}%, box={r['bbox_1000']})"
        for r in geometry["regions"]
    ]
    regions_text = "; ".join(region_parts)
    unique_regions = ", ".join(dict.fromkeys(r["region"] for r in geometry["regions"]))
    total_area_pct = geometry["total_area_pct"]

    return (
        "Verdict: Anomalous\n"
        f"Object Category: {category}\n"
        f"Defect Types: {anno_label}\n"
        f"Affected Area: {total_area_pct:.2f}%\n"
        f"Defect Regions: {regions_text}\n"
        f"Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): {json.dumps(bboxes)}\n"
        f"Summary: Anomalous {category} sample with annotated defect(s): {anno_label}, "
        f"covering {total_area_pct:.2f}% of the image across {len(bboxes)} region(s) ({unique_regions})."
    )


def inspect_image_hashes(
    df_subset: pd.DataFrame, split_name: str, logger: logging.Logger
) -> dict[str, Any]:
    file_hashes: dict[str, list[str]] = defaultdict(list)
    pixel_hashes: dict[str, list[str]] = defaultdict(list)
    resolutions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    total_bytes = 0

    for _, row in df_subset.iterrows():
        rel_img = str(row["image"])
        img_path = VISA_ROOT / rel_img
        raw_bytes = img_path.read_bytes()
        total_bytes += len(raw_bytes)
        file_hashes[sha256_bytes(raw_bytes)].append(rel_img)

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            resolutions[f"{im.width}x{im.height}"] += 1
            modes[im.mode] += 1
            px_hash = sha256_bytes(im.convert("RGB").tobytes())
            pixel_hashes[px_hash].append(rel_img)

    internal_file_dups = sum(len(v) - 1 for v in file_hashes.values() if len(v) > 1)
    internal_pixel_dups = sum(len(v) - 1 for v in pixel_hashes.values() if len(v) > 1)
    logger.info(
        "Hashed %s (%d images) | total_raw_bytes=%d | internal_file_dups=%d | internal_pixel_dups=%d",
        split_name,
        len(df_subset),
        total_bytes,
        internal_file_dups,
        internal_pixel_dups,
    )
    return {
        "count": len(df_subset),
        "total_raw_bytes": total_bytes,
        "file_hash_set": set(file_hashes.keys()),
        "pixel_hash_set": set(pixel_hashes.keys()),
        "internal_file_dups": internal_file_dups,
        "internal_pixel_dups": internal_pixel_dups,
        "resolutions": dict(resolutions),
        "modes": dict(modes),
    }


def select_balanced_rows(df_train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    categories = sorted(df_train["object"].unique().tolist())
    train_parts = []
    val_parts = []

    for cat in categories:
        for label in ("normal", "anomaly"):
            sub = df_train[(df_train["object"] == cat) & (df_train["label_split"] == label)]
            needed = TRAIN_PER_CLASS_PER_CAT + VAL_PER_CLASS_PER_CAT
            if len(sub) < needed:
                raise ValueError(
                    f"Insufficient rows for {cat}/{label}: need {needed}, found {len(sub)}"
                )
            shuffled = sub.sample(n=needed, random_state=SEED).reset_index(drop=True)
            val_parts.append(shuffled.iloc[:VAL_PER_CLASS_PER_CAT])
            train_parts.append(shuffled.iloc[VAL_PER_CLASS_PER_CAT:needed])

    df_train_out = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )
    df_val_out = (
        pd.concat(val_parts, ignore_index=True)
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )
    return df_train_out, df_val_out


def materialize_examples(
    df_split: pd.DataFrame, split_name: str, logger: logging.Logger
) -> tuple[Dataset, list[dict[str, Any]]]:
    prompts: list[str] = []
    completions: list[str] = []
    images: list[dict[str, Any]] = []
    records_meta: list[dict[str, Any]] = []

    for idx, row in df_split.iterrows():
        cat = str(row["object"])
        rel_img = str(row["image"])
        split_label = str(row["label_split"])
        anno_label = str(row["label_anno"])
        img_path = VISA_ROOT / rel_img
        raw_bytes = img_path.read_bytes()

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            width, height = im.size
            img_format = im.format

        geometry = None
        if split_label == "anomaly":
            rel_mask = str(row["mask_split"])
            mask_path = VISA_ROOT / rel_mask
            geometry = extract_mask_geometry(mask_path, (width, height))

        prompt = build_prompt(cat)
        completion = build_completion(cat, split_label, anno_label, geometry)

        prompts.append(prompt)
        completions.append(completion)
        images.append({"bytes": raw_bytes, "path": rel_img})

        records_meta.append(
            {
                "row_index": int(idx),
                "split": split_name,
                "category": cat,
                "label": split_label,
                "anno_label": anno_label,
                "image_path": rel_img,
                "width": width,
                "height": height,
                "format": img_format,
                "image_bytes": len(raw_bytes),
                "image_sha256": sha256_bytes(raw_bytes),
                "bboxes_1000": [r["bbox_1000"] for r in geometry["regions"]] if geometry else [],
                "affected_area_pct": round(geometry["total_area_pct"], 4) if geometry else 0.0,
                "prompt": prompt,
                "completion": completion,
            }
        )

    features = Features(
        {
            "prompt": Value("string"),
            "completion": Value("string"),
            "image": HfImage(),
        }
    )
    hf_ds = Dataset.from_dict(
        {"prompt": prompts, "completion": completions, "image": images},
        features=features,
    )
    logger.info("Materialized %s Hugging Face Dataset with %d rows.", split_name, len(hf_ds))
    return hf_ds, records_meta


def validate_parquet_file(
    parquet_path: Path,
    expected_meta: list[dict[str, Any]],
    logger: logging.Logger,
) -> dict[str, Any]:
    pf = pq.ParquetFile(parquet_path)
    arrow_schema = str(pf.schema_arrow)
    ds_loaded = Dataset.from_parquet(str(parquet_path))

    if len(ds_loaded) != len(expected_meta):
        raise ValueError(
            f"Row count mismatch in {parquet_path}: got {len(ds_loaded)}, expected {len(expected_meta)}"
        )
    if ds_loaded.column_names != ["prompt", "completion", "image"]:
        raise ValueError(f"Unexpected columns in {parquet_path}: {ds_loaded.column_names}")

    decoded_ok = 0
    bbox_checked = 0
    for i, item in enumerate(ds_loaded):
        meta = expected_meta[i]
        if item["prompt"] != meta["prompt"] or item["completion"] != meta["completion"]:
            raise ValueError(f"Prompt/completion mismatch at row {i} in {parquet_path}")
        pil_img = item["image"]
        if pil_img.size != (meta["width"], meta["height"]):
            raise ValueError(
                f"Decoded image size mismatch at row {i} in {parquet_path}: "
                f"{pil_img.size} != {(meta['width'], meta['height'])}"
            )
        decoded_ok += 1

        for box in meta["bboxes_1000"]:
            xmin, ymin, xmax, ymax = box
            if not (0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000):
                raise ValueError(f"Invalid normalized bbox {box} at row {i} in {parquet_path}")
            bbox_checked += 1

    cat_counts = Counter((m["category"], m["label"]) for m in expected_meta)
    logger.info(
        "Validated %s | rows=%d | decoded_images=%d | bboxes_valid=%d | file_bytes=%d",
        parquet_path,
        len(ds_loaded),
        decoded_ok,
        bbox_checked,
        parquet_path.stat().st_size,
    )
    return {
        "path": str(parquet_path),
        "file_bytes": parquet_path.stat().st_size,
        "file_mb": round(parquet_path.stat().st_size / (1024**2), 2),
        "file_sha256": sha256_bytes(parquet_path.read_bytes()),
        "row_count": len(ds_loaded),
        "columns": ds_loaded.column_names,
        "arrow_schema": arrow_schema,
        "decoded_images_verified": decoded_ok,
        "bboxes_verified": bbox_checked,
        "category_label_counts": {f"{k[0]}.{k[1]}": v for k, v in sorted(cat_counts.items())},
    }


def pick_representative_examples(train_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Pick 3 normal + 3 anomalous examples from distinct categories for diversity.
    chosen: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    for target_label in ("normal", "anomaly"):
        picked = 0
        for row in train_meta:
            if row["label"] == target_label and row["category"] not in seen_cats:
                chosen.append(row)
                seen_cats.add(row["category"])
                picked += 1
                if picked == 3:
                    break
    return chosen


def write_validation_report(manifest: dict[str, Any]) -> None:
    train_info = manifest["outputs"]["train_parquet"]
    val_info = manifest["outputs"]["validation_parquet"]
    leakage = manifest["leakage_and_duplicate_checks"]
    examples = manifest["representative_training_examples"]

    lines = [
        "# VisA Multimodal SFT Dataset Validation Report",
        "",
        f"**Generated:** `{manifest['created_at_utc']}`  ",
        f"**Source Split:** `{manifest['source_split_csv']}`  ",
        f"**Target Candidate Model:** `{manifest['model_candidate']}` (`{manifest['training_method']}`)  ",
        "",
        "> **Documentation Correction Noted:** Per Adaption documentation, **Gemma 4 31B VLM** (`google/gemma-4-31B-it-VLM`) has a `1,000`-row minimum (the `10,000`-row minimum applies to its text-only Instruct variant). `Qwen/Qwen3.5-4B` has `methods=['sft', 'dpo']`, `training_types=['lora', 'full']`, and `train_with_reasoning=True` in `list_models()`.",
        "",
        "---",
        "",
        "## 1. Split Summary & Output File Sizes",
        "",
        "| Split | Rows | Normal | Anomalous | Categories | File Path | File Size | SHA-256 (prefix) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |",
        f"| **Train** | {train_info['row_count']} | 660 (55/cat) | 660 (55/cat) | 12 | `{train_info['path']}` | {train_info['file_mb']} MB ({train_info['file_bytes']:,} B) | `{train_info['file_sha256'][:16]}...` |",
        f"| **Validation** | {val_info['row_count']} | 60 (5/cat) | 60 (5/cat) | 12 | `{val_info['path']}` | {val_info['file_mb']} MB ({val_info['file_bytes']:,} B) | `{val_info['file_sha256'][:16]}...` |",
        f"| **Official Test (Untouched)** | {manifest['official_test_preserved']['total_rows']} | {manifest['official_test_preserved']['normal_rows']} | {manifest['official_test_preserved']['anomaly_rows']} | 12 | `split_csv/2cls_highshot.csv` (`split == 'test'`) | — | — |",
        "",
        "---",
        "",
        "## 2. Bounding Box & Coordinate Convention",
        "",
        f"- **Format:** `{BBOX_CONVENTION['format']}`",
        f"- **Normalized Range:** `{BBOX_CONVENTION['scale'][0]}` to `{BBOX_CONVENTION['scale'][1]}` (integers)",
        f"- **Origin:** {BBOX_CONVENTION['origin']}",
        f"- **Computation:** `{BBOX_CONVENTION['formula']}`",
        "- **Mask Handling:** Derived from per-instance positive labels (`mask > 0`) in `Data/Masks/Anomaly/*.png`, sorted by defect pixel area descending.",
        "- **Input Isolation:** Neither masks nor ground-truth defect labels appear in `prompt` or `image`.",
        "",
        "---",
        "",
        "## 3. Duplicate & Cross-Split Leakage Verification (Image Hashes)",
        "",
        f"- **Train internal duplicates:** file SHA-256 = `{leakage['train']['internal_file_dups']}`, decoded RGB pixel SHA-256 = `{leakage['train']['internal_pixel_dups']}`",
        f"- **Validation internal duplicates:** file SHA-256 = `{leakage['validation']['internal_file_dups']}`, decoded RGB pixel SHA-256 = `{leakage['validation']['internal_pixel_dups']}`",
        f"- **Official Test internal duplicates:** file SHA-256 = `{leakage['official_test']['internal_file_dups']}`, decoded RGB pixel SHA-256 = `{leakage['official_test']['internal_pixel_dups']}`",
        f"- **Train vs Validation overlap:** path = `{leakage['cross_split_overlaps']['train_vs_val_paths']}`, file SHA-256 = `{leakage['cross_split_overlaps']['train_vs_val_file_hashes']}`, pixel SHA-256 = `{leakage['cross_split_overlaps']['train_vs_val_pixel_hashes']}`",
        f"- **Train vs Official Test overlap:** path = `{leakage['cross_split_overlaps']['train_vs_test_paths']}`, file SHA-256 = `{leakage['cross_split_overlaps']['train_vs_test_file_hashes']}`, pixel SHA-256 = `{leakage['cross_split_overlaps']['train_vs_test_pixel_hashes']}`",
        f"- **Validation vs Official Test overlap:** path = `{leakage['cross_split_overlaps']['val_vs_test_paths']}`, file SHA-256 = `{leakage['cross_split_overlaps']['val_vs_test_file_hashes']}`, pixel SHA-256 = `{leakage['cross_split_overlaps']['val_vs_test_pixel_hashes']}`",
        "",
        "---",
        "",
        "## 4. Schema, Resolution & Validation Checks",
        "",
        f"- **Parquet Columns:** `{train_info['columns']}`",
        f"- **Image Encoding:** Native full-resolution `.JPG` bytes embedded in Hugging Face `Image()` struct (`struct<bytes: binary, path: string>`)",
        f"- **Train Images Decoded & Verified:** `{train_info['decoded_images_verified']} / {train_info['row_count']}`",
        f"- **Train Bounding Boxes Verified (`0 <= xmin < xmax <= 1000`, `0 <= ymin < ymax <= 1000`):** `{train_info['bboxes_verified']}`",
        f"- **Validation Images Decoded & Verified:** `{val_info['decoded_images_verified']} / {val_info['row_count']}`",
        f"- **Validation Bounding Boxes Verified:** `{val_info['bboxes_verified']}`",
        "",
        "### Category & Class Distribution",
        "",
        "| Category | Train Normal | Train Anomaly | Val Normal | Val Anomaly |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for cat in manifest["categories"]:
        tn = train_info["category_label_counts"].get(f"{cat}.normal", 0)
        ta = train_info["category_label_counts"].get(f"{cat}.anomaly", 0)
        vn = val_info["category_label_counts"].get(f"{cat}.normal", 0)
        va = val_info["category_label_counts"].get(f"{cat}.anomaly", 0)
        lines.append(f"| `{cat}` | {tn} | {ta} | {vn} | {va} |")

    lines.extend(["", "---", "", "## 5. Six Representative Training Examples", ""])
    for i, ex in enumerate(examples, start=1):
        lines.extend(
            [
                f"### Example {i}: `{ex['category']}` ({ex['label']})",
                f"- **Image Path:** `{ex['image_path']}` (`{ex['width']}x{ex['height']}`, `{ex['image_bytes']:,}` bytes, SHA-256 `{ex['image_sha256'][:12]}...`)",
                f"- **Annotation (`image_anno.csv`):** `{ex['anno_label']}`",
                "- **Prompt:**",
                "```text",
                ex["prompt"],
                "```",
                "- **Completion:**",
                "```text",
                ex["completion"],
                "```",
                "",
            ]
        )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    logger = configure_logging()

    if not SPLIT_CSV.is_file():
        logger.error("Official split CSV not found: %s", SPLIT_CSV)
        return 1

    df_split = pd.read_csv(SPLIT_CSV)
    categories = sorted(df_split["object"].unique().tolist())
    anno_df = load_all_annotations(categories)

    df_merged = df_split.merge(
        anno_df,
        on="image",
        how="left",
        suffixes=("_split", "_anno"),
    )
    if df_merged["label_anno"].isna().any():
        raise ValueError("Missing image_anno.csv rows after merging with 2cls_highshot.csv.")

    df_official_train = df_merged[df_merged["split"] == "train"].copy()
    df_official_test = df_merged[df_merged["split"] == "test"].copy()

    df_train_sel, df_val_sel = select_balanced_rows(df_official_train)
    logger.info(
        "Selected %d train rows and %d validation rows from %d official train rows; preserving %d official test rows.",
        len(df_train_sel),
        len(df_val_sel),
        len(df_official_train),
        len(df_official_test),
    )

    # Hash & leakage verification across train, validation, and all 4,328 official test images
    train_hash_info = inspect_image_hashes(df_train_sel, "train", logger)
    val_hash_info = inspect_image_hashes(df_val_sel, "validation", logger)
    test_hash_info = inspect_image_hashes(df_official_test, "official_test", logger)

    train_paths = set(df_train_sel["image"])
    val_paths = set(df_val_sel["image"])
    test_paths = set(df_official_test["image"])

    cross_overlaps = {
        "train_vs_val_paths": len(train_paths & val_paths),
        "train_vs_test_paths": len(train_paths & test_paths),
        "val_vs_test_paths": len(val_paths & test_paths),
        "train_vs_val_file_hashes": len(train_hash_info["file_hash_set"] & val_hash_info["file_hash_set"]),
        "train_vs_test_file_hashes": len(train_hash_info["file_hash_set"] & test_hash_info["file_hash_set"]),
        "val_vs_test_file_hashes": len(val_hash_info["file_hash_set"] & test_hash_info["file_hash_set"]),
        "train_vs_val_pixel_hashes": len(train_hash_info["pixel_hash_set"] & val_hash_info["pixel_hash_set"]),
        "train_vs_test_pixel_hashes": len(train_hash_info["pixel_hash_set"] & test_hash_info["pixel_hash_set"]),
        "val_vs_test_pixel_hashes": len(val_hash_info["pixel_hash_set"] & test_hash_info["pixel_hash_set"]),
    }

    if any(v != 0 for v in cross_overlaps.values()):
        raise ValueError(f"Cross-split leakage detected: {cross_overlaps}")
    if (
        train_hash_info["internal_file_dups"]
        or train_hash_info["internal_pixel_dups"]
        or val_hash_info["internal_file_dups"]
        or val_hash_info["internal_pixel_dups"]
    ):
        raise ValueError("Duplicate images detected inside train or validation splits.")

    logger.info("Zero duplicate or cross-split leakage confirmed across all 5,768 images.")

    train_ds, train_meta = materialize_examples(df_train_sel, "train", logger)
    val_ds, val_meta = materialize_examples(df_val_sel, "validation", logger)

    train_ds.to_parquet(str(TRAIN_PARQUET))
    val_ds.to_parquet(str(VAL_PARQUET))

    train_parquet_info = validate_parquet_file(TRAIN_PARQUET, train_meta, logger)
    val_parquet_info = validate_parquet_file(VAL_PARQUET, val_meta, logger)
    examples = pick_representative_examples(train_meta)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split_csv": str(SPLIT_CSV),
        "sampling_seed": SEED,
        "model_candidate": CANDIDATE_MODEL,
        "training_method": TRAINING_METHOD,
        "categories": categories,
        "bbox_convention": BBOX_CONVENTION,
        "official_test_preserved": {
            "total_rows": int(len(df_official_test)),
            "normal_rows": int((df_official_test["label_split"] == "normal").sum()),
            "anomaly_rows": int((df_official_test["label_split"] == "anomaly").sum()),
        },
        "leakage_and_duplicate_checks": {
            "train": {
                k: v
                for k, v in train_hash_info.items()
                if k not in ("file_hash_set", "pixel_hash_set")
            },
            "validation": {
                k: v
                for k, v in val_hash_info.items()
                if k not in ("file_hash_set", "pixel_hash_set")
            },
            "official_test": {
                k: v
                for k, v in test_hash_info.items()
                if k not in ("file_hash_set", "pixel_hash_set")
            },
            "cross_split_overlaps": cross_overlaps,
        },
        "outputs": {
            "train_parquet": train_parquet_info,
            "validation_parquet": val_parquet_info,
        },
        "representative_training_examples": examples,
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_validation_report(manifest)
    logger.info("Saved manifest to %s and validation report to %s", MANIFEST_PATH, REPORT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
