"""Test processing_mode='adapt' upload + estimate=True multimodal mapping on 8-row smoke Parquet.

STRICT SAFETY GUARDS:
- Uploads outputs/visa_train_smoke_8.parquet with processing_mode="adapt".
- Waits only until `awaiting_input` (no adaptation run started).
- Calls client.datasets.adapt(..., column_mapping={"prompt": "prompt", "completion": "completion", "image": "image"}, estimate=True).
- NEVER calls adapt/run without estimate=True, NEVER calls autoscientist.create().
- NEVER prints or logs ADAPTION_API_KEY.

Outputs:
    outputs/train_smoke_8_adapt_estimate.json
    outputs/train_smoke_8_adapt_estimate.log
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from adaption import Adaption, APIConnectionError, APIStatusError, DatasetTimeout
from adaption.resources.datasets.datasets import DatasetsResource


PARQUET_PATH = Path("outputs/visa_train_smoke_8.parquet")
DATASET_NAME = "visa-anomaly-reasoner-smoke-8-adapt-est"
OUTPUTS_DIR = Path("outputs")
JSON_PATH = OUTPUTS_DIR / "train_smoke_8_adapt_estimate.json"
LOG_PATH = OUTPUTS_DIR / "train_smoke_8_adapt_estimate.log"

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "image": "image",
}


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("test_adapt_estimate_smoke_8")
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


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not PARQUET_PATH.is_file():
        logger.error("Parquet file not found: %s", PARQUET_PATH)
        return 1

    if not os.getenv("ADAPTION_API_KEY"):
        logger.error("ADAPTION_API_KEY is missing from environment / .env.")
        return 1

    logger.info("ADAPTION_API_KEY present (value never logged).")
    logger.info("Verified upload_file signature: %s", inspect.signature(DatasetsResource.upload_file))
    logger.info("Verified adapt signature: %s", inspect.signature(DatasetsResource.adapt))

    client = Adaption()
    upload_resp = None
    status_resp = None
    dataset_before_estimate = None
    estimate_resp = None
    dataset_after_estimate = None

    try:
        logger.info("Uploading %s with processing_mode='adapt'...", PARQUET_PATH)
        upload_resp = client.datasets.upload_file(
            PARQUET_PATH,
            name=DATASET_NAME,
            processing_mode="adapt",
        )
        logger.info(
            "Upload completed | dataset_id=%s | initial_status=%s",
            upload_resp.dataset_id,
            upload_resp.status,
        )

        logger.info("Polling status via client.datasets.wait_for_completion()...")
        status_resp = client.datasets.wait_for_completion(upload_resp.dataset_id)
        logger.info(
            "Reached status=%s | row_count=%s",
            status_resp.status,
            status_resp.row_count,
        )

        dataset_before_estimate = client.datasets.get(upload_resp.dataset_id)
        logger.info(
            "Before estimate | configured_column_mapping=%s | image_column_formats=%s",
            dataset_before_estimate.configured_column_mapping,
            dataset_before_estimate.image_column_formats,
        )

        if status_resp.status != "awaiting_input":
            logger.warning(
                "Expected 'awaiting_input' before adapt(estimate=True), got %s",
                status_resp.status,
            )

        logger.info(
            "Calling client.datasets.adapt(%s, column_mapping=%s, estimate=True)...",
            upload_resp.dataset_id,
            COLUMN_MAPPING,
        )
        estimate_resp = client.datasets.adapt(
            upload_resp.dataset_id,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            estimate=True,
        )
        logger.info(
            "Estimate response | estimate=%s | run_id=%s | estimated_minutes=%s | "
            "estimated_credits_consumed=%s | multimodal_pricing_applied=%s | credit_multiplier=%s",
            estimate_resp.estimate,
            estimate_resp.run_id,
            estimate_resp.estimated_minutes,
            estimate_resp.estimated_credits_consumed,
            estimate_resp.multimodal_pricing_applied,
            estimate_resp.credit_multiplier,
        )

        dataset_after_estimate = client.datasets.get(upload_resp.dataset_id)
        logger.info(
            "After estimate | status=%s | row_count=%s | configured_column_mapping=%s | image_column_formats=%s",
            dataset_after_estimate.status,
            dataset_after_estimate.row_count,
            dataset_after_estimate.configured_column_mapping,
            dataset_after_estimate.image_column_formats,
        )

    except DatasetTimeout as exc:
        logger.error("Timed out waiting for upload status: %s", exc)
        return 1
    except APIStatusError as exc:
        logger.error("Adaption API returned HTTP %s: %s", exc.status_code, exc.message)
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error during Adaption API call: %s", exc)
        return 1

    payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_path": str(PARQUET_PATH),
        "dataset_name": DATASET_NAME,
        "processing_mode": "adapt",
        "column_mapping_sent": COLUMN_MAPPING,
        "estimate_flag": True,
        "upload_response": serialize_model(upload_resp),
        "status_response": serialize_model(status_resp),
        "dataset_before_estimate": serialize_model(dataset_before_estimate),
        "estimate_response": serialize_model(estimate_resp),
        "dataset_after_estimate": serialize_model(dataset_after_estimate),
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved detailed output to %s", JSON_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
