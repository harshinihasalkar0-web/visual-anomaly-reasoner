"""Verify outputs/visa_train.parquet, upload in adapt mode, and get exact credit estimate.

STRICT SAFETY GUARDS:
- Does NOT regenerate outputs/visa_train.parquet.
- Uploads with processing_mode="adapt" (stops at `awaiting_input`, 0 credits).
- Calls client.datasets.adapt(..., estimate=True) ONLY (no paid run launched).
- Disables prompt_rephrase, deduplication, reasoning_traces, and language_expansion.
- Never calls autoscientist.create() and never logs ADAPTION_API_KEY.

Outputs:
    outputs/full_train_adapt_estimate.json
    outputs/full_train_adapt_estimate.log
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from dotenv import load_dotenv
from PIL import Image
from adaption import Adaption, APIConnectionError, APIStatusError, DatasetTimeout


PARQUET_PATH = Path("outputs/visa_train.parquet")
MANIFEST_PATH = Path("outputs/dataset_manifest.json")
DATASET_NAME = "visa-anomaly-reasoner-train-1320"
TARGET_MODEL = "Qwen/Qwen3.5-9B"
MIN_REQUIRED_ROWS_MULTIMODAL_SFT = 1001  # >1,000 rows documented for multimodal AutoScientist
MAX_UPLOAD_BYTES = 2_147_483_648

OUTPUTS_DIR = Path("outputs")
RESULT_JSON = OUTPUTS_DIR / "full_train_adapt_estimate.json"
LOG_PATH = OUTPUTS_DIR / "full_train_adapt_estimate.log"

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "image": "image",
}

RECIPE_SPEC = {
    "recipes": {
        "prompt_rephrase": False,
        "deduplication": False,
        "reasoning_traces": False,
    }
}


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prepare_full_adapt_estimate")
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


def serialize_model(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_local_parquet(logger: logging.Logger) -> dict[str, Any]:
    if not PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Missing {PARQUET_PATH}")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_info = manifest["outputs"]["train_parquet"]

    actual_bytes = PARQUET_PATH.stat().st_size
    if actual_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(f"File size {actual_bytes} exceeds 2 GB limit ({MAX_UPLOAD_BYTES})")
    actual_sha256 = sha256_file(PARQUET_PATH)
    if actual_sha256 != expected_info["file_sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {PARQUET_PATH}: {actual_sha256} != {expected_info['file_sha256']}"
        )

    table = pq.read_table(PARQUET_PATH)
    if table.num_rows != 1320:
        raise ValueError(f"Expected 1,320 rows, found {table.num_rows}")
    if table.column_names != ["prompt", "completion", "image"]:
        raise ValueError(f"Unexpected columns: {table.column_names}")

    prompts = table["prompt"].to_pylist()
    completions = table["completion"].to_pylist()
    images = table["image"].to_pylist()

    verdicts: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    decoded_ok = 0
    for i in range(table.num_rows):
        if not prompts[i] or not completions[i]:
            raise ValueError(f"Empty prompt/completion at row {i}")
        img_obj = images[i]
        if not isinstance(img_obj, dict) or not img_obj.get("bytes"):
            raise ValueError(f"Missing embedded image bytes at row {i}")
        with Image.open(io.BytesIO(img_obj["bytes"])) as im:
            im.verify()
        decoded_ok += 1

        for line in completions[i].splitlines():
            if line.startswith("Verdict: "):
                verdicts[line.removeprefix("Verdict: ").strip()] += 1
            elif line.startswith("Object Category: "):
                categories[line.removeprefix("Object Category: ").strip()] += 1

    if verdicts["Normal"] != 660 or verdicts["Anomalous"] != 660 or len(categories) != 12:
        raise ValueError(f"Unexpected class/category counts: verdicts={dict(verdicts)}, cats={len(categories)}")

    info = {
        "parquet_path": str(PARQUET_PATH),
        "file_bytes": actual_bytes,
        "file_mb": round(actual_bytes / (1024**2), 2),
        "file_sha256": actual_sha256,
        "matches_manifest_sha256": True,
        "row_count": table.num_rows,
        "columns": table.column_names,
        "arrow_schema": str(table.schema),
        "verdict_counts": dict(verdicts),
        "category_counts": dict(sorted(categories.items())),
        "images_verified": decoded_ok,
    }
    logger.info(
        "Verified local %s | rows=%d | bytes=%d (%.2f MB) | sha256=%s... | verdicts=%s | images_verified=%d",
        PARQUET_PATH,
        table.num_rows,
        actual_bytes,
        info["file_mb"],
        actual_sha256[:16],
        dict(verdicts),
        decoded_ok,
    )
    return info


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not os.getenv("ADAPTION_API_KEY"):
        logger.error("ADAPTION_API_KEY is not set.")
        return 1
    logger.info("ADAPTION_API_KEY present (value never logged).")

    local_info = verify_local_parquet(logger)

    client = Adaption()
    result_payload: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_integrity": local_info,
        "dataset_name": DATASET_NAME,
        "processing_mode": "adapt",
        "column_mapping": COLUMN_MAPPING,
        "recipe_specification": RECIPE_SPEC,
        "language_expansion": None,
        "target_model": TARGET_MODEL,
    }

    try:
        # 1. Verify Qwen/Qwen3.5-9B capabilities and minimum row requirement
        models_resp = client.autoscientist.list_models()
        target_model_obj = next((m for m in models_resp.models if m.id == TARGET_MODEL), None)
        if target_model_obj is None:
            logger.error("Target model %s not found in list_models().", TARGET_MODEL)
            return 1

        model_check = {
            "id": target_model_obj.id,
            "display_name": target_model_obj.display_name,
            "model_size": target_model_obj.api_model_size,
            "context_length": target_model_obj.context_length,
            "methods": list(target_model_obj.methods),
            "training_types": list(target_model_obj.training_types),
            "train_with_reasoning": target_model_obj.train_with_reasoning,
            "dataset_rows": local_info["row_count"],
            "min_required_rows_multimodal_sft": MIN_REQUIRED_ROWS_MULTIMODAL_SFT,
            "meets_minimum_rows": local_info["row_count"] >= MIN_REQUIRED_ROWS_MULTIMODAL_SFT,
            "supports_sft": "sft" in target_model_obj.methods,
            "supports_lora": "lora" in target_model_obj.training_types,
        }
        result_payload["model_requirement_check"] = model_check
        logger.info("Verified model %s: %s", TARGET_MODEL, model_check)

        # 2. Upload full 1,320-row Parquet with processing_mode='adapt' (stops at awaiting_input, 0 credits)
        logger.info("Uploading %s (%s MB) with processing_mode='adapt'...", PARQUET_PATH, local_info["file_mb"])
        upload_resp = client.datasets.upload_file(
            PARQUET_PATH,
            name=DATASET_NAME,
            processing_mode="adapt",
        )
        result_payload["upload_response"] = serialize_model(upload_resp)
        logger.info("Upload complete | dataset_id=%s | initial_status=%s", upload_resp.dataset_id, upload_resp.status)

        logger.info("Waiting for ingestion status on %s...", upload_resp.dataset_id)
        status_resp = client.datasets.wait_for_completion(upload_resp.dataset_id)
        result_payload["status_response"] = serialize_model(status_resp)
        logger.info("Ingestion status=%s | row_count=%s", status_resp.status, status_resp.row_count)

        dataset_meta = client.datasets.get(upload_resp.dataset_id)
        result_payload["dataset_before_estimate"] = serialize_model(dataset_meta)
        logger.info(
            "Dataset metadata | row_count=%s | configured_column_mapping=%s | image_column_formats=%s",
            dataset_meta.row_count,
            dataset_meta.configured_column_mapping,
            dataset_meta.image_column_formats,
        )

        # 3. Request exact adaptation credit estimate (estimate=True ONLY; 0 credits)
        logger.info("Requesting adaptation credit estimate (estimate=True)...")
        est_resp = client.datasets.adapt(
            upload_resp.dataset_id,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            recipe_specification=RECIPE_SPEC,  # type: ignore[arg-type]
            training_type="instruction_dataset",
            language_expansion=None,
            estimate=True,
        )
        result_payload["estimate_response"] = serialize_model(est_resp)
        logger.info(
            "Exact Estimate | estimate=%s | run_id=%s | estimated_credits_consumed=%s | "
            "estimated_minutes=%s | multimodal_pricing_applied=%s | credit_multiplier=%s",
            est_resp.estimate,
            est_resp.run_id,
            est_resp.estimated_credits_consumed,
            est_resp.estimated_minutes,
            est_resp.multimodal_pricing_applied,
            est_resp.credit_multiplier,
        )

        dataset_after = client.datasets.get(upload_resp.dataset_id)
        result_payload["dataset_after_estimate"] = serialize_model(dataset_after)
        logger.info(
            "After estimate | status=%s | configured_column_mapping=%s | image_column_formats=%s",
            dataset_after.status,
            dataset_after.configured_column_mapping,
            dataset_after.image_column_formats,
        )

    except DatasetTimeout as exc:
        logger.error("Timed out waiting for upload ingestion: %s", exc)
        result_payload["error"] = {"type": "DatasetTimeout", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIStatusError as exc:
        try:
            body = exc.response.json()
        except Exception:
            body = exc.response.text
        logger.error("Adaption API returned HTTP %s: %s | body=%s", exc.status_code, exc.message, body)
        result_payload["error"] = {"type": "APIStatusError", "status_code": exc.status_code, "message": exc.message, "body": body}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error: %s", exc)
        result_payload["error"] = {"type": "APIConnectionError", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    logger.info("Saved full estimate report to %s", RESULT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
