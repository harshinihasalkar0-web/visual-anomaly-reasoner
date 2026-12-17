"""Load held-out validation example images for the Gradio UI without exposing GT."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.data_loader import load_validation_parquet  # noqa: E402


EXAMPLES_CACHE_DIR = ROOT / "outputs" / "app_examples"


def prepare_validation_examples(
    max_examples: int = 12,
) -> list[list[Any]]:
    """Extract up to `max_examples` diverse held-out validation images into outputs/app_examples/.

    Returns Gradio Examples pairs `[image_filepath, category]` — NEVER exposing
    ground-truth labels, verdicts, or masks to the UI prompt or example metadata.
    """
    parquet_path = ROOT / "outputs" / "visa_validation.parquet"
    if not parquet_path.is_file():
        return []

    EXAMPLES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    inputs, gt = load_validation_parquet(parquet_path=parquet_path, decode_images=True)

    chosen: list[list[Any]] = []
    seen_categories: set[str] = set()
    normal_picked = 0
    anom_picked = 0
    half = max_examples // 2

    # Balanced selection across distinct categories without exposing GT labels in filenames/UI
    for target_verdict in ("Verdict: Normal", "Verdict: Anomalous"):
        for item, gt_item in zip(inputs, gt):
            cat = item["category"]
            if cat in seen_categories or target_verdict not in gt_item["completion"]:
                continue
            if target_verdict == "Verdict: Normal" and normal_picked >= half:
                continue
            if target_verdict == "Verdict: Anomalous" and anom_picked >= (max_examples - half):
                continue
            seen_categories.add(cat)
            if target_verdict == "Verdict: Normal":
                normal_picked += 1
            else:
                anom_picked += 1
            out_path = EXAMPLES_CACHE_DIR / f"val_example_{len(chosen):02d}_{cat}.jpg"
            if not out_path.is_file():
                item["image"].save(out_path, format="JPEG", quality=92)
            chosen.append([str(out_path), cat])
            if len(chosen) >= max_examples:
                break

    return chosen
