"""Dataset loading helpers for evaluation splits with strict GT isolation.

Reuses prompt/completion/mask logic from `scripts/build_visa_dataset.py` when
preparing the untouched official `2cls_highshot.csv` test split, and loads
`outputs/visa_validation.parquet` directly for the 120-image validation split.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image


VAL_PARQUET_DEFAULT = Path("outputs/visa_validation.parquet")
VISA_ROOT_DEFAULT = Path("data/VisA_20220922")
SPLIT_CSV_DEFAULT = VISA_ROOT_DEFAULT / "split_csv/2cls_highshot.csv"


def _parse_category_from_path(image_path: str) -> str:
    return image_path.replace("\\", "/").split("/", 1)[0]


def load_validation_parquet(
    parquet_path: Path = VAL_PARQUET_DEFAULT,
    *,
    decode_images: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `outputs/visa_validation.parquet` into isolated (inputs, ground_truth) lists.

    `inputs` contains ONLY example_id, category, image_path, prompt, and (optionally)
    the PIL image — NEVER `completion`, labels, or masks.
    """
    table = pq.read_table(parquet_path)
    prompts = table["prompt"].to_pylist()
    completions = table["completion"].to_pylist()
    images = table["image"].to_pylist()

    inputs: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []

    for idx in range(table.num_rows):
        img_struct = images[idx]
        rel_path = str(img_struct["path"])
        category = _parse_category_from_path(rel_path)
        ex_id = f"val_{idx:04d}_{rel_path}"

        pil_img = None
        if decode_images:
            pil_img = Image.open(io.BytesIO(img_struct["bytes"])).convert("RGB")

        inputs.append(
            {
                "example_id": ex_id,
                "category": category,
                "image_path": rel_path,
                "prompt": str(prompts[idx]),
                "image": pil_img,
            }
        )
        ground_truth.append(
            {
                "example_id": ex_id,
                "category": category,
                "image_path": rel_path,
                "prompt": str(prompts[idx]),
                "completion": str(completions[idx]),
            }
        )

    return inputs, ground_truth


def load_official_test_split(
    visa_root: Path = VISA_ROOT_DEFAULT,
    split_csv: Path = SPLIT_CSV_DEFAULT,
    *,
    decode_images: bool = True,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load the untouched `2cls_highshot.csv` (`split == 'test'`) examples cleanly.

    Reuses `build_prompt`, `extract_mask_geometry`, `build_completion`, and
    `load_all_annotations` from `scripts/build_visa_dataset.py` without modifying it.
    """
    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_visa_dataset as bvd  # noqa: PLC0415

    df_split = pd.read_csv(split_csv)
    categories = sorted(df_split["object"].unique().tolist())
    anno_df = bvd.load_all_annotations(categories)
    df_merged = df_split.merge(anno_df, on="image", how="left", suffixes=("_split", "_anno"))
    df_test = df_merged[df_merged["split"] == "test"].reset_index(drop=True)
    if max_rows is not None:
        df_test = df_test.iloc[:max_rows].reset_index(drop=True)

    inputs: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []

    for idx, row in df_test.iterrows():
        cat = str(row["object"])
        rel_img = str(row["image"])
        split_label = str(row["label_split"])
        anno_label = str(row["label_anno"])
        img_path = visa_root / rel_img
        ex_id = f"test_{idx:04d}_{rel_img}"

        with Image.open(img_path) as im:
            im.load()
            width, height = im.size
            pil_img = im.convert("RGB") if decode_images else None

        geometry = None
        if split_label == "anomaly":
            mask_path = visa_root / str(row["mask_split"])
            geometry = bvd.extract_mask_geometry(mask_path, (width, height))

        prompt = bvd.build_prompt(cat)
        completion = bvd.build_completion(cat, split_label, anno_label, geometry)

        inputs.append(
            {
                "example_id": ex_id,
                "category": cat,
                "image_path": rel_img,
                "prompt": prompt,
                "image": pil_img,
            }
        )
        ground_truth.append(
            {
                "example_id": ex_id,
                "category": cat,
                "image_path": rel_img,
                "prompt": prompt,
                "completion": completion,
            }
        )

    return inputs, ground_truth
