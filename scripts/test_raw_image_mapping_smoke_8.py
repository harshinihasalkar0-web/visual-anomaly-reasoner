"""Test processing_mode='raw' with explicit {'prompt','completion','image'} mapping.

STRICT SAFETY GUARDS:
- Only uses processing_mode="raw" on outputs/visa_train_smoke_8.parquet.
- If upload fails, reports the exact error and stops (no automatic mapping retries).
- Uses only free read/check endpoints afterward:
    - client.datasets.wait_for_completion()
    - client.datasets.get()
    - client.datasets.download(..., file_format="jsonl")
    - client.autoscientist.recommend_hyperparams(...)
- Never calls datasets.adapt(), datasets.run(), or autoscientist.create().
- Never prints or logs ADAPTION_API_KEY.

Outputs:
    outputs/train_smoke_8_raw_img_result.json
    outputs/train_smoke_8_raw_img.log
    outputs/train_smoke_8_raw_img_downloaded.jsonl (if upload succeeds)
"""

from __future__ import annotations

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


PARQUET_PATH = Path("outputs/visa_train_smoke_8.parquet")
DATASET_NAME = "visa-anomaly-reasoner-smoke-8-raw-img"
CANDIDATE_MODEL = "Qwen/Qwen3.5-4B"
OUTPUTS_DIR = Path("outputs")
RESULT_JSON = OUTPUTS_DIR / "train_smoke_8_raw_img_result.json"
DOWNLOADED_JSONL = OUTPUTS_DIR / "train_smoke_8_raw_img_downloaded.jsonl"
LOG_PATH = OUTPUTS_DIR / "train_smoke_8_raw_img.log"

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "image": "image",
}


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("test_raw_image_mapping_smoke_8")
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


def try_recommend_hyperparams(
    client: Adaption, dataset_id: str, model: str | None, logger: logging.Logger
) -> dict[str, Any]:
    label = model or "<auto>"
    try:
        if model is None:
            resp = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id)
        else:
            resp = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=model)
        logger.info("recommend_hyperparams(%s) succeeded: %s", label, serialize_model(resp))
        return {"ok": True, "response": serialize_model(resp)}
    except APIStatusError as exc:
        err_body = None
        try:
            err_body = exc.response.json()
        except Exception:
            err_body = exc.response.text
        logger.warning(
            "recommend_hyperparams(%s) HTTP %s: %s | body=%s",
            label,
            exc.status_code,
            exc.message,
            err_body,
        )
        return {
            "ok": False,
            "status_code": exc.status_code,
            "message": exc.message,
            "body": err_body,
        }
    except APIConnectionError as exc:
        logger.warning("recommend_hyperparams(%s) connection error: %s", label, exc)
        return {"ok": False, "error": str(exc)}


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not PARQUET_PATH.is_file():
        logger.error("Parquet file not found: %s", PARQUET_PATH)
        return 1
    if not os.getenv("ADAPTION_API_KEY"):
        logger.error("ADAPTION_API_KEY is not set.")
        return 1

    src_table = pq.read_table(PARQUET_PATH)
    src_prompts = src_table["prompt"].to_pylist()
    src_completions = src_table["completion"].to_pylist()
    logger.info(
        "Validated local Parquet %s (%d rows, %d bytes). ADAPTION_API_KEY present (redacted).",
        PARQUET_PATH,
        src_table.num_rows,
        PARQUET_PATH.stat().st_size,
    )

    client = Adaption()
    result_payload: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_path": str(PARQUET_PATH),
        "dataset_name": DATASET_NAME,
        "processing_mode": "raw",
        "column_mapping_sent": COLUMN_MAPPING,
        "candidate_model": CANDIDATE_MODEL,
    }

    try:
        logger.info(
            "Calling client.datasets.upload_file(%s, name=%r, processing_mode='raw', column_mapping=%s)...",
            PARQUET_PATH,
            DATASET_NAME,
            COLUMN_MAPPING,
        )
        upload_resp = client.datasets.upload_file(
            PARQUET_PATH,
            name=DATASET_NAME,
            processing_mode="raw",
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
        )
        result_payload["upload_response"] = serialize_model(upload_resp)
        logger.info("Upload initiated | dataset_id=%s | status=%s", upload_resp.dataset_id, upload_resp.status)

        status_resp = client.datasets.wait_for_completion(upload_resp.dataset_id)
        result_payload["status_response"] = serialize_model(status_resp)
        logger.info("Terminal status=%s | row_count=%s", status_resp.status, status_resp.row_count)

        dataset_meta = client.datasets.get(upload_resp.dataset_id)
        result_payload["dataset_metadata"] = serialize_model(dataset_meta)
        logger.info(
            "Metadata | status=%s | row_count=%s | configured_column_mapping=%s | image_column_formats=%s | error_data=%s",
            dataset_meta.status,
            dataset_meta.row_count,
            dataset_meta.configured_column_mapping,
            dataset_meta.image_column_formats,
            dataset_meta.error_data,
        )

    except DatasetTimeout as exc:
        logger.error("Upload status polling timed out: %s", exc)
        result_payload["error"] = {"type": "DatasetTimeout", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIStatusError as exc:
        err_body = None
        try:
            err_body = exc.response.json()
        except Exception:
            err_body = exc.response.text
        logger.error("Upload failed with HTTP %s: %s | body=%s", exc.status_code, exc.message, err_body)
        result_payload["error"] = {
            "type": "APIStatusError",
            "status_code": exc.status_code,
            "message": exc.message,
            "body": err_body,
        }
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error during upload: %s", exc)
        result_payload["error"] = {"type": "APIConnectionError", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    # Verify downloaded rows only if materialization succeeded
    if dataset_meta.status == "succeeded":
        try:
            dl_resp = client.datasets.download(upload_resp.dataset_id, file_format="jsonl")
            DOWNLOADED_JSONL.write_bytes(dl_resp.read())
            dl_rows = [
                json.loads(line)
                for line in DOWNLOADED_JSONL.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            row_keys = list(dl_rows[0].keys()) if dl_rows else []
            prompts_match = [r.get("original_prompt") for r in dl_rows] == src_prompts
            completions_match = [r.get("original_completion") for r in dl_rows] == src_completions
            has_original_image = any("original_image" in r and r["original_image"] is not None for r in dl_rows)
            prompt_lengths = [len(str(r.get("original_prompt", ""))) for r in dl_rows]

            row0_preview = {}
            if dl_rows:
                for k, v in dl_rows[0].items():
                    if isinstance(v, dict):
                        row0_preview[k] = {
                            dk: (f"<str len={len(dv)}>" if isinstance(dv, str) and len(dv) > 120 else dv)
                            for dk, dv in v.items()
                        }
                    elif isinstance(v, str) and len(v) > 200:
                        row0_preview[k] = f"<str len={len(v)}> {v[:160]!r} ... {v[-120:]!r}"
                    else:
                        row0_preview[k] = v

            result_payload["download_verification"] = {
                "downloaded_rows": len(dl_rows),
                "row_keys": row_keys,
                "prompts_exact_match": prompts_match,
                "completions_exact_match": completions_match,
                "has_original_image_field": has_original_image,
                "prompt_lengths": prompt_lengths,
                "row0_preview": row0_preview,
            }
            logger.info(
                "Downloaded %d rows | keys=%s | prompts_exact_match=%s | completions_exact_match=%s | has_original_image=%s",
                len(dl_rows),
                row_keys,
                prompts_match,
                completions_match,
                has_original_image,
            )
        except Exception as exc:
            logger.warning("Failed to download/verify rows: %s", exc)
            result_payload["download_verification"] = {"error": str(exc)}

        logger.info("Running free AutoScientist recommend_hyperparams compatibility checks...")
        result_payload["autoscientist_checks"] = {
            "candidate_model": try_recommend_hyperparams(client, upload_resp.dataset_id, CANDIDATE_MODEL, logger),
            "auto_selected_model": try_recommend_hyperparams(client, upload_resp.dataset_id, None, logger),
        }
    else:
        logger.warning(
            "Dataset terminal status is %s (not 'succeeded'); skipping download and recommend_hyperparams.",
            dataset_meta.status,
        )

    RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    logger.info("Saved full verification report to %s", RESULT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
