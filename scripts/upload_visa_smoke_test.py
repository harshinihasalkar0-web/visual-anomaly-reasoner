"""Upload the VisA smoke-test Parquet dataset to Adaption using raw ingestion.

STRICT SAFETY GUARDS:
- Requires explicit `--confirm-upload` flag so no upload runs accidentally.
- Uses `processing_mode="raw"` only.
- Never calls `datasets.run`, `datasets.adapt`, or `autoscientist.create`.
- Never prints or logs `ADAPTION_API_KEY`.

Outputs:
    outputs/ingestion_result.json
    outputs/ingestion_smoke_test.log
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from dotenv import load_dotenv
from adaption import Adaption, APIConnectionError, APIStatusError, DatasetTimeout


OUTPUTS_DIR = Path("outputs")
DEFAULT_PARQUET = OUTPUTS_DIR / "visa_smoke_test.parquet"
LOG_PATH = OUTPUTS_DIR / "ingestion_smoke_test.log"
RESULT_PATH = OUTPUTS_DIR / "ingestion_result.json"

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "image": "image",
}


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("upload_visa_smoke_test")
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


def serialize_model(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload VisA smoke-test Parquet dataset with processing_mode='raw'."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to the smoke-test Parquet file (default: outputs/visa_smoke_test.parquet).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="visa-anomaly-smoke-test",
        help="Dataset name in Adaption.",
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Required flag to actually perform the upload. Without it, runs a local dry-run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    logger = configure_logging()

    if not args.parquet.exists():
        logger.error("Parquet file not found: %s", args.parquet)
        return 1

    table = pq.read_table(args.parquet)
    logger.info(
        "Validated local Parquet %s | rows=%d | columns=%s | size_bytes=%d",
        args.parquet,
        table.num_rows,
        table.column_names,
        args.parquet.stat().st_size,
    )

    if not args.confirm_upload:
        logger.info(
            "DRY RUN ONLY (--confirm-upload not passed). Planned call: "
            "client.datasets.upload_file(%s, name=%r, processing_mode='raw', column_mapping=%s)",
            args.parquet,
            args.name,
            COLUMN_MAPPING,
        )
        return 0

    if not os.getenv("ADAPTION_API_KEY"):
        logger.error(
            "ADAPTION_API_KEY is not set in the environment or .env file. "
            "Cannot authenticate upload."
        )
        return 1

    logger.info("ADAPTION_API_KEY detected (value redacted). Starting raw dataset upload...")
    client = Adaption()

    try:
        upload_resp = client.datasets.upload_file(
            args.parquet,
            name=args.name,
            processing_mode="raw",
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
        )
        logger.info(
            "Upload completed | dataset_id=%s | initial_status=%s",
            upload_resp.dataset_id,
            upload_resp.status,
        )

        logger.info("Polling raw materialization status via client.datasets.wait_for_completion()...")
        status_resp = client.datasets.wait_for_completion(upload_resp.dataset_id)
        logger.info(
            "Terminal status reached | status=%s | row_count=%s",
            status_resp.status,
            status_resp.row_count,
        )

        if status_resp.status == "awaiting_input":
            logger.warning(
                "Dataset entered 'awaiting_input'. Stopping here without calling datasets.adapt() "
                "or datasets.run() so no Adaptive Data processing or credits are triggered."
            )

        dataset_meta = client.datasets.get(upload_resp.dataset_id)
    except DatasetTimeout as exc:
        logger.error("Timed out waiting for dataset materialization: %s", exc)
        return 1
    except APIStatusError as exc:
        logger.error("Adaption API returned HTTP %s: %s", exc.status_code, exc.message)
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error during Adaption upload: %s", exc)
        return 1

    result_payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_path": str(args.parquet),
        "dataset_name": args.name,
        "processing_mode": "raw",
        "column_mapping_sent": COLUMN_MAPPING,
        "upload_response": serialize_model(upload_resp),
        "status_response": serialize_model(status_resp),
        "dataset_metadata": serialize_model(dataset_meta),
        "image_column_formats": dataset_meta.image_column_formats,
    }

    RESULT_PATH.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    logger.info("Dataset row_count: %s", dataset_meta.row_count)
    logger.info("Configured column mapping: %s", dataset_meta.configured_column_mapping)
    logger.info("Detected image_column_formats: %s", dataset_meta.image_column_formats)
    if dataset_meta.error_data is not None:
        logger.warning("Dataset error_data: %s", dataset_meta.error_data)
    logger.info("Saved full ingestion metadata to %s", RESULT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
