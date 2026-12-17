"""Run Option 2 (<= 10 credits) Adaptive Data validation on 8-row smoke dataset.

Dataset ID: 14bf19c3-0a87-49c6-a482-ac9215c60c10 (already uploaded in adapt mode).

STRICT SAFETY GUARDS:
- Verifies estimate=True returns estimated_credits_consumed <= 10.0 before launching.
- Disables prompt_rephrase, deduplication, reasoning_traces, and language_expansion.
- Executes at most ONE paid adapt() call (uses idempotency_key; never retries on failure).
- Uses only free read/check endpoints afterward (get, download, recommend_hyperparams).
- Never calls autoscientist.create(), never uploads full dataset, never logs API keys.

Outputs:
    outputs/train_smoke_8_adapt_run_result.json
    outputs/train_smoke_8_adapt_run.log
    outputs/train_smoke_8_adapted_downloaded.jsonl
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from dotenv import load_dotenv
from PIL import Image
from adaption import Adaption, APIConnectionError, APIStatusError, DatasetTimeout


DATASET_ID = "14bf19c3-0a87-49c6-a482-ac9215c60c10"
PARQUET_PATH = Path("outputs/visa_train_smoke_8.parquet")
MAX_APPROVED_CREDITS = 10.0

OUTPUTS_DIR = Path("outputs")
RESULT_JSON = OUTPUTS_DIR / "train_smoke_8_adapt_run_result.json"
DOWNLOADED_JSONL = OUTPUTS_DIR / "train_smoke_8_adapted_downloaded.jsonl"
LOG_PATH = OUTPUTS_DIR / "train_smoke_8_adapt_run.log"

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
    logger = logging.getLogger("run_adapt_option2_smoke_8")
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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_api_error(exc: APIStatusError) -> dict[str, Any]:
    try:
        body = exc.response.json()
    except Exception:
        body = exc.response.text
    return {
        "status_code": exc.status_code,
        "message": exc.message,
        "body": body,
    }


def extract_verdict_and_bboxes(text: str | None) -> dict[str, Any]:
    if not text:
        return {"present": False}
    verdict_m = re.search(r"Verdict:\s*(Normal|Anomalous)", text)
    defect_m = re.search(r"Defect Types:\s*(.+)", text)
    bbox_m = re.search(r"Bounding Boxes \([^)]+\):\s*(\[.*\])", text)
    return {
        "present": True,
        "verdict": verdict_m.group(1) if verdict_m else None,
        "defect_types": defect_m.group(1).strip() if defect_m else None,
        "bboxes_raw": bbox_m.group(1).strip() if bbox_m else None,
    }


def try_recommend_hyperparams(
    client: Adaption, dataset_id: str, model: str | None, logger: logging.Logger
) -> dict[str, Any]:
    label = model or "<auto>"
    try:
        if model is None:
            resp = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id)
        else:
            resp = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=model)
        data = serialize_model(resp)
        logger.info("recommend_hyperparams(%s) succeeded: %s", label, data)
        return {"ok": True, "response": data}
    except APIStatusError as exc:
        err = extract_api_error(exc)
        logger.warning("recommend_hyperparams(%s) failed: %s", label, err)
        return {"ok": False, **err}
    except APIConnectionError as exc:
        logger.warning("recommend_hyperparams(%s) connection error: %s", label, exc)
        return {"ok": False, "error": str(exc)}


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not PARQUET_PATH.is_file():
        logger.error("Source Parquet not found: %s", PARQUET_PATH)
        return 1
    if not os.getenv("ADAPTION_API_KEY"):
        logger.error("ADAPTION_API_KEY is not set.")
        return 1

    src_table = pq.read_table(PARQUET_PATH)
    src_prompts = src_table["prompt"].to_pylist()
    src_completions = src_table["completion"].to_pylist()
    src_images = src_table["image"].to_pylist()
    src_img_hashes = {sha256_bytes(img["bytes"]): img["path"] for img in src_images}

    client = Adaption()
    result_payload: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_id": DATASET_ID,
        "max_approved_credits": MAX_APPROVED_CREDITS,
        "column_mapping": COLUMN_MAPPING,
        "recipe_specification": RECIPE_SPEC,
        "language_expansion": None,
    }

    # Step 1: Pre-launch estimate guard (0 credits)
    try:
        logger.info("Running pre-launch estimate=True check with exact recipe configuration...")
        est_resp = client.datasets.adapt(
            DATASET_ID,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            recipe_specification=RECIPE_SPEC,  # type: ignore[arg-type]
            training_type="instruction_dataset",
            language_expansion=None,
            estimate=True,
        )
        result_payload["prelaunch_estimate"] = serialize_model(est_resp)
        logger.info(
            "Pre-launch estimate | credits=%s | minutes=%s | multimodal_pricing=%s | multiplier=%s",
            est_resp.estimated_credits_consumed,
            est_resp.estimated_minutes,
            est_resp.multimodal_pricing_applied,
            est_resp.credit_multiplier,
        )
        if est_resp.estimated_credits_consumed > MAX_APPROVED_CREDITS:
            logger.error(
                "Estimated credits (%s) exceed approved max (%s). Aborting without running adapt.",
                est_resp.estimated_credits_consumed,
                MAX_APPROVED_CREDITS,
            )
            RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
            return 1
    except APIStatusError as exc:
        err = extract_api_error(exc)
        logger.error("Estimate failed: %s", err)
        result_payload["error"] = {"stage": "prelaunch_estimate", **err}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error during estimate: %s", exc)
        result_payload["error"] = {"stage": "prelaunch_estimate", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    # Step 2: Launch single approved adapt() run (<= 10 credits, no retries on failure)
    try:
        logger.info("Launching approved Adaptive Data run on %s...", DATASET_ID)
        adapt_resp = client.datasets.adapt(
            DATASET_ID,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            recipe_specification=RECIPE_SPEC,  # type: ignore[arg-type]
            job_specification={"idempotency_key": "visa-smoke-8-adapt-option2-v1"},
            training_type="instruction_dataset",
            language_expansion=None,
            estimate=False,
        )
        result_payload["adapt_response"] = serialize_model(adapt_resp)
        target_dataset_id = adapt_resp.dataset_id or DATASET_ID
        logger.info(
            "Adapt launched | run_id=%s | target_dataset_id=%s | estimated_credits=%s",
            adapt_resp.run_id,
            target_dataset_id,
            adapt_resp.estimated_credits_consumed,
        )

        logger.info("Waiting for Adaptive Data completion on %s...", target_dataset_id)
        status_resp = client.datasets.wait_for_completion(target_dataset_id)
        result_payload["status_response"] = serialize_model(status_resp)
        logger.info("Terminal status=%s | row_count=%s", status_resp.status, status_resp.row_count)

        dataset_meta = client.datasets.get(target_dataset_id)
        result_payload["adapted_dataset_metadata"] = serialize_model(dataset_meta)
        logger.info(
            "Dataset metadata | kind=%s | status=%s | row_count=%s | image_column_formats=%s | error_data=%s",
            dataset_meta.kind,
            dataset_meta.status,
            dataset_meta.row_count,
            dataset_meta.image_column_formats,
            dataset_meta.error_data,
        )
    except DatasetTimeout as exc:
        logger.error("Timed out waiting for Adaptive Data completion: %s", exc)
        result_payload["error"] = {"stage": "adapt_wait", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIStatusError as exc:
        err = extract_api_error(exc)
        logger.error("Adaptive Data failed: %s", err)
        result_payload["error"] = {"stage": "adapt_launch", **err}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except APIConnectionError as exc:
        logger.error("Connection error during Adaptive Data run: %s", exc)
        result_payload["error"] = {"stage": "adapt_launch", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    # Step 3: Download adapted rows and verify images, prompts, completions, labels, and bounding boxes
    if dataset_meta.status == "succeeded":
        try:
            dl_resp = client.datasets.download(target_dataset_id, file_format="jsonl")
            DOWNLOADED_JSONL.write_bytes(dl_resp.read())
            dl_rows = [
                json.loads(line)
                for line in DOWNLOADED_JSONL.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            row_keys = list(dl_rows[0].keys()) if dl_rows else []
            orig_prompts_set_match = set(src_prompts) == {r.get("original_prompt") for r in dl_rows}
            orig_completions_set_match = set(src_completions) == {r.get("original_completion") for r in dl_rows}

            img_checks = []
            completion_checks = []
            for idx, r in enumerate(dl_rows):
                orig_img = r.get("original_image")
                img_status: dict[str, Any] = {"row": idx, "has_original_image": orig_img is not None}
                if isinstance(orig_img, dict) and orig_img.get("bytes"):
                    raw = base64.b64decode(orig_img["bytes"])
                    h = sha256_bytes(raw)
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        size = list(im.size)
                    img_status.update(
                        {
                            "encoding": "embedded_bytes",
                            "decoded_size": size,
                            "byte_len": len(raw),
                            "sha256_matches_source": h in src_img_hashes,
                            "matched_source_path": src_img_hashes.get(h),
                        }
                    )
                elif isinstance(orig_img, str):
                    img_status.update({"encoding": "url_or_string", "preview": orig_img[:120]})
                img_checks.append(img_status)

                orig_parsed = extract_verdict_and_bboxes(r.get("original_completion"))
                enh_parsed = extract_verdict_and_bboxes(r.get("enhanced_completion"))
                completion_checks.append(
                    {
                        "row": idx,
                        "original_prompt_len": len(str(r.get("original_prompt") or "")),
                        "enhanced_prompt_len": len(str(r.get("enhanced_prompt") or "")),
                        "original_completion_parsed": orig_parsed,
                        "enhanced_completion_parsed": enh_parsed,
                        "verdict_preserved_in_enhanced": orig_parsed.get("verdict") == enh_parsed.get("verdict"),
                        "defect_types_preserved_in_enhanced": orig_parsed.get("defect_types") == enh_parsed.get("defect_types"),
                        "bboxes_preserved_in_enhanced": orig_parsed.get("bboxes_raw") == enh_parsed.get("bboxes_raw"),
                    }
                )

            result_payload["download_verification"] = {
                "downloaded_rows": len(dl_rows),
                "row_keys": row_keys,
                "original_prompts_set_exact_match": orig_prompts_set_match,
                "original_completions_set_exact_match": orig_completions_set_match,
                "image_checks": img_checks,
                "completion_checks": completion_checks,
            }
            logger.info(
                "Downloaded %d rows | keys=%s | orig_prompts_match=%s | orig_completions_match=%s",
                len(dl_rows),
                row_keys,
                orig_prompts_set_match,
                orig_completions_set_match,
            )
        except Exception as exc:
            logger.warning("Download/verification error: %s", exc)
            result_payload["download_verification"] = {"error": str(exc)}

        # Step 4: Free AutoScientist compatibility checks (recommend_hyperparams only; no create())
        logger.info("Running free AutoScientist recommend_hyperparams compatibility checks...")
        result_payload["autoscientist_checks"] = {
            "qwen3_5_4b": try_recommend_hyperparams(client, target_dataset_id, "Qwen/Qwen3.5-4B", logger),
            "gemma4_31b_vlm": try_recommend_hyperparams(client, target_dataset_id, "google/gemma-4-31B-it-VLM", logger),
            "auto_selected": try_recommend_hyperparams(client, target_dataset_id, None, logger),
            "training_cost_estimation_endpoint": "Not available in adaption==0.21.0 AutoscientistResource (recommend_hyperparams does not return credit cost; create() has no estimate flag).",
        }

    RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    logger.info("Saved complete report to %s", RESULT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
