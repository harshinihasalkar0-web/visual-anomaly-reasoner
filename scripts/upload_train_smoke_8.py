"""Dry-run and approval-gated upload script for outputs/visa_train_smoke_8.parquet.

Defaults to DRY RUN (no network call, no upload, no credits).
Requires explicit `--confirm-upload` to execute `client.datasets.upload_file(...)`.
Never calls `datasets.adapt`, `datasets.run`, or `autoscientist.create`.
Never prints or logs `ADAPTION_API_KEY`.

Outputs:
    - outputs/train_smoke_8_dry_run.json
    - outputs/train_smoke_8_upload.log
"""

from __future__ import annotations

import argparse
import inspect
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
from adaption.lib.upload import SUPPORTED_FORMATS, TABULAR_FORMATS
from adaption.resources.datasets.datasets import DatasetsResource
from adaption.types.dataset_create_params import SourceColumnMapping


OUTPUTS_DIR = Path("outputs")
DEFAULT_PARQUET = OUTPUTS_DIR / "visa_train_smoke_8.parquet"
LOG_PATH = OUTPUTS_DIR / "train_smoke_8_upload.log"
DRY_RUN_JSON = OUTPUTS_DIR / "train_smoke_8_dry_run.json"
RESULT_JSON = OUTPUTS_DIR / "train_smoke_8_ingestion_result.json"

MAX_UPLOAD_BYTES_DOCS = 2_147_483_648  # 2 GB documented file_size_bytes limit


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("upload_train_smoke_8")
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dry-run / approval-gated raw upload for outputs/visa_train_smoke_8.parquet."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to the 8-row smoke-test Parquet file.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="visa-anomaly-reasoner-smoke-8",
        help="Dataset name in Adaption.",
    )
    parser.add_argument(
        "--mapping-style",
        choices=("context", "image"),
        default="context",
        help=(
            "Column mapping format for processing_mode='raw': "
            "'context' uses SourceColumnMapping-typed {'prompt':'prompt','completion':'completion','context':['image']}; "
            "'image' uses {'prompt':'prompt','completion':'completion','image':'image'}."
        ),
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Execute the upload. Without this flag, only a local dry run is performed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    logger = configure_logging()

    if not args.parquet.is_file():
        logger.error("Parquet file not found: %s", args.parquet)
        return 1

    file_bytes = args.parquet.stat().st_size
    if file_bytes > MAX_UPLOAD_BYTES_DOCS:
        logger.error("File size %d exceeds documented 2 GB limit (%d).", file_bytes, MAX_UPLOAD_BYTES_DOCS)
        return 1

    table = pq.read_table(args.parquet)
    if args.mapping_style == "context":
        column_mapping: dict[str, Any] = {
            "prompt": "prompt",
            "completion": "completion",
            "context": ["image"],
        }
    else:
        column_mapping = {
            "prompt": "prompt",
            "completion": "completion",
            "image": "image",
        }

    upload_sig = str(inspect.signature(DatasetsResource.upload_file))
    source_mapping_keys = list(SourceColumnMapping.__annotations__.keys())
    api_key_present = bool(os.getenv("ADAPTION_API_KEY"))

    dry_run_payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "upload" if args.confirm_upload else "dry_run",
        "api_key_present": api_key_present,
        "parquet_path": str(args.parquet),
        "parquet_size_bytes": file_bytes,
        "documented_max_upload_bytes": MAX_UPLOAD_BYTES_DOCS,
        "row_count": table.num_rows,
        "columns": table.column_names,
        "arrow_schema": str(table.schema),
        "sdk_upload_file_signature": upload_sig,
        "sdk_supported_formats": sorted(SUPPORTED_FORMATS.keys()),
        "sdk_raw_tabular_formats": sorted(TABULAR_FORMATS),
        "sdk_source_column_mapping_keys": source_mapping_keys,
        "planned_call": {
            "method": "client.datasets.upload_file",
            "args": [str(args.parquet)],
            "kwargs": {
                "name": args.name,
                "processing_mode": "raw",
                "column_mapping": column_mapping,
            },
            "follow_up_readonly_calls": [
                "client.datasets.wait_for_completion(dataset_id)",
                "client.datasets.get(dataset_id)",
            ],
        },
        "credits_note": (
            "processing_mode='raw' skips Adaptive Data adaptation/augmentation and AutoScientist training; "
            "neither datasets.adapt/run nor autoscientist.create will be called."
        ),
    }
    DRY_RUN_JSON.write_text(json.dumps(dry_run_payload, indent=2), encoding="utf-8")

    logger.info("Validated %s | rows=%d | bytes=%d (max=%d)", args.parquet, table.num_rows, file_bytes, MAX_UPLOAD_BYTES_DOCS)
    logger.info("ADAPTION_API_KEY present: %s (value never logged)", api_key_present)
    logger.info("Verified upload_file signature: %s", upload_sig)
    logger.info("SourceColumnMapping typed keys: %s", source_mapping_keys)
    logger.info("Planned upload call: client.datasets.upload_file(%r, name=%r, processing_mode='raw', column_mapping=%s)", str(args.parquet), args.name, column_mapping)

    if not args.confirm_upload:
        logger.info("DRY RUN COMPLETE. Pass --confirm-upload after approval to execute.")
        return 0

    if not api_key_present:
        logger.error("ADAPTION_API_KEY is missing; cannot execute upload.")
        return 1

    client = Adaption()
    try:
        upload_resp = client.datasets.upload_file(
            args.parquet,
            name=args.name,
            processing_mode="raw",
            column_mapping=column_mapping,  # type: ignore[arg-type]
        )
        logger.info("Upload complete | dataset_id=%s | status=%s", upload_resp.dataset_id, upload_resp.status)

        status_resp = client.datasets.wait_for_completion(upload_resp.dataset_id)
        logger.info("Terminal status=%s | row_count=%s", status_resp.status, status_resp.row_count)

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
        "uploaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run_plan": dry_run_payload,
        "upload_response": serialize_model(upload_resp),
        "status_response": serialize_model(status_resp),
        "dataset_metadata": serialize_model(dataset_meta),
        "image_column_formats": dataset_meta.image_column_formats,
    }
    RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    logger.info("Saved ingestion result to %s | image_column_formats=%s", RESULT_JSON, dataset_meta.image_column_formats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
