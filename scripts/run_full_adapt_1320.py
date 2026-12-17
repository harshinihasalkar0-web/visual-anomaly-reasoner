"""Run approved 140-credit Adaptive Data job on dataset 03509f75-c214-4ec1-8229-d0430d363342.

STRICT SAFETY GUARDS:
- Verifies pre-launch estimate <= 140.0 credits before launching.
- Disables prompt_rephrase, deduplication, reasoning_traces, and language_expansion.
- Launches at most ONE paid adapt() call (idempotent; no retries on failure).
- Uses only free read/check endpoints afterward (get_status, get, download, recommend_hyperparams).
- NEVER calls autoscientist.create() and NEVER logs ADAPTION_API_KEY.

Outputs:
    outputs/full_train_adapt_run_result.json
    outputs/full_train_adapt_run.log
    outputs/visa_train_adapted_downloaded.jsonl
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from dotenv import load_dotenv
from PIL import Image
from adaption import Adaption, APIConnectionError, APIStatusError


SOURCE_DATASET_ID = "03509f75-c214-4ec1-8229-d0430d363342"
PARQUET_PATH = Path("outputs/visa_train.parquet")
MAX_APPROVED_CREDITS = 140.0
TARGET_MODEL = "Qwen/Qwen3.5-9B"
POLL_INTERVAL_SECONDS = 30.0
MAX_WAIT_SECONDS = 5400.0

OUTPUTS_DIR = Path("outputs")
RESULT_JSON = OUTPUTS_DIR / "full_train_adapt_run_result.json"
DOWNLOADED_JSONL = OUTPUTS_DIR / "visa_train_adapted_downloaded.jsonl"
LOG_PATH = OUTPUTS_DIR / "full_train_adapt_run.log"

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
    logger = logging.getLogger("run_full_adapt_1320")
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


def extract_api_error(exc: APIStatusError) -> dict[str, Any]:
    try:
        body = exc.response.json()
    except Exception:
        body = exc.response.text
    return {"status_code": exc.status_code, "message": exc.message, "body": body}


def parse_completion_fields(text: str) -> dict[str, Any]:
    verdict_m = re.search(r"Verdict:\s*(Normal|Anomalous)", text)
    cat_m = re.search(r"Object Category:\s*(.+)", text)
    defect_m = re.search(r"Defect Types:\s*(.+)", text)
    bbox_m = re.search(r"Bounding Boxes \([^)]+\):\s*(\[.*\])", text)
    bboxes = json.loads(bbox_m.group(1)) if bbox_m else []
    return {
        "verdict": verdict_m.group(1) if verdict_m else None,
        "category": cat_m.group(1).strip() if cat_m else None,
        "defect_types": defect_m.group(1).strip() if defect_m else None,
        "bboxes": bboxes,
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


def poll_until_done(client: Adaption, dataset_id: str, logger: logging.Logger) -> Any:
    start = time.monotonic()
    while True:
        status_resp = client.datasets.get_status(dataset_id)
        prog = status_resp.progress
        pct = prog.percent if prog else None
        proc = prog.processed_rows if prog else None
        tot = prog.total_rows if prog else None
        logger.info(
            "Poll status=%s | row_count=%s | percent=%s | processed=%s/%s | elapsed=%.0fs",
            status_resp.status,
            status_resp.row_count,
            pct,
            proc,
            tot,
            time.monotonic() - start,
        )
        if status_resp.status in ("succeeded", "failed", "awaiting_input"):
            return status_resp
        if time.monotonic() - start >= MAX_WAIT_SECONDS:
            raise TimeoutError(f"Timed out after {MAX_WAIT_SECONDS}s waiting for {dataset_id}")
        time.sleep(POLL_INTERVAL_SECONDS)


def verify_downloaded_jsonl(logger: logging.Logger) -> dict[str, Any]:
    src_table = pq.read_table(PARQUET_PATH, columns=["prompt", "completion"])
    src_prompts = src_table["prompt"].to_pylist()
    src_completions = src_table["completion"].to_pylist()

    src_prompt_counts = Counter(src_prompts)
    src_completion_counts = Counter(src_completions)

    dl_prompt_counts: Counter[str] = Counter()
    dl_completion_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    widths: set[int] = set()
    heights: list[int] = []
    byte_lengths: list[int] = []

    row_keys: list[str] = []
    total_rows = 0
    images_decoded = 0
    images_missing = 0
    bboxes_valid = 0
    enhanced_empty_prompts = 0
    enhanced_present_completions = 0

    with DOWNLOADED_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if total_rows == 0:
                row_keys = list(row.keys())
            total_rows += 1

            p = row.get("prompt")
            c = row.get("completion")
            if p is not None:
                dl_prompt_counts[p] += 1
            if c is not None:
                dl_completion_counts[c] += 1
                parsed = parse_completion_fields(c)
                if parsed["verdict"]:
                    verdict_counts[parsed["verdict"]] += 1
                if parsed["category"]:
                    category_counts[parsed["category"]] += 1
                for box in parsed["bboxes"]:
                    xmin, ymin, xmax, ymax = box
                    if 0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000:
                        bboxes_valid += 1
                    else:
                        raise ValueError(f"Invalid bbox {box} in downloaded row {total_rows - 1}")

            if not (row.get("enhanced_prompt") or ""):
                enhanced_empty_prompts += 1
            if row.get("enhanced_completion"):
                enhanced_present_completions += 1

            oi = row.get("original_image")
            if isinstance(oi, dict) and oi.get("bytes"):
                raw = base64.b64decode(oi["bytes"])
                byte_lengths.append(len(raw))
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    widths.add(im.width)
                    heights.append(im.height)
                images_decoded += 1
            else:
                images_missing += 1

    prompts_exact = dl_prompt_counts == src_prompt_counts
    completions_exact = dl_completion_counts == src_completion_counts

    summary = {
        "downloaded_rows": total_rows,
        "row_keys": row_keys,
        "images_decoded_ok": images_decoded,
        "images_missing": images_missing,
        "decoded_widths": sorted(widths),
        "decoded_height_min_max": [min(heights), max(heights)] if heights else [],
        "image_bytes_min_max": [min(byte_lengths), max(byte_lengths)] if byte_lengths else [],
        "original_prompts_exact_multiset_match": prompts_exact,
        "original_completions_exact_multiset_match": completions_exact,
        "verdict_counts": dict(verdict_counts),
        "category_counts": dict(sorted(category_counts.items())),
        "valid_bboxes_verified": bboxes_valid,
        "enhanced_prompt_empty_count": enhanced_empty_prompts,
        "enhanced_completion_nonempty_count": enhanced_present_completions,
    }
    logger.info(
        "Verification | rows=%d | images_ok=%d | images_missing=%d | prompts_match=%s | "
        "completions_match=%s | verdicts=%s | bboxes_valid=%d",
        total_rows,
        images_decoded,
        images_missing,
        prompts_exact,
        completions_exact,
        dict(verdict_counts),
        bboxes_valid,
    )
    return summary


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not PARQUET_PATH.is_file():
        logger.error("Source Parquet not found: %s", PARQUET_PATH)
        return 1
    if not os.getenv("ADAPTION_API_KEY"):
        logger.error("ADAPTION_API_KEY is missing.")
        return 1

    client = Adaption()
    result_payload: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_id": SOURCE_DATASET_ID,
        "max_approved_credits": MAX_APPROVED_CREDITS,
        "target_model": TARGET_MODEL,
        "column_mapping": COLUMN_MAPPING,
        "recipe_specification": RECIPE_SPEC,
        "language_expansion": None,
    }

    # 1. Pre-launch estimate guard (0 credits)
    try:
        logger.info("Verifying pre-launch estimate=True on %s...", SOURCE_DATASET_ID)
        est_resp = client.datasets.adapt(
            SOURCE_DATASET_ID,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            recipe_specification=RECIPE_SPEC,  # type: ignore[arg-type]
            training_type="instruction_dataset",
            language_expansion=None,
            estimate=True,
        )
        result_payload["prelaunch_estimate"] = serialize_model(est_resp)
        if est_resp.estimated_credits_consumed > MAX_APPROVED_CREDITS:
            logger.error(
                "Estimated credits %s exceeds approved %s; aborting.",
                est_resp.estimated_credits_consumed,
                MAX_APPROVED_CREDITS,
            )
            RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
            return 1
    except Exception as exc:
        logger.error("Pre-launch estimate check failed: %s", exc)
        result_payload["error"] = {"stage": "prelaunch_estimate", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    # 2. Launch single approved adapt() run (NO retries on failure)
    try:
        logger.info("Launching approved 140-credit Adaptive Data run on %s...", SOURCE_DATASET_ID)
        adapt_resp = client.datasets.adapt(
            SOURCE_DATASET_ID,
            column_mapping=COLUMN_MAPPING,  # type: ignore[arg-type]
            recipe_specification=RECIPE_SPEC,  # type: ignore[arg-type]
            job_specification={"idempotency_key": "visa-train-1320-adapt-v1"},
            training_type="instruction_dataset",
            language_expansion=None,
            estimate=False,
        )
        result_payload["adapt_response"] = serialize_model(adapt_resp)
        target_dataset_id = adapt_resp.dataset_id or SOURCE_DATASET_ID
        logger.info(
            "Adapt launched | run_id=%s | target_dataset_id=%s | estimated_credits=%s | estimated_minutes=%s",
            adapt_resp.run_id,
            target_dataset_id,
            adapt_resp.estimated_credits_consumed,
            adapt_resp.estimated_minutes,
        )

        status_resp = poll_until_done(client, target_dataset_id, logger)
        result_payload["status_response"] = serialize_model(status_resp)

        dataset_meta = client.datasets.get(target_dataset_id)
        result_payload["adapted_dataset_metadata"] = serialize_model(dataset_meta)
        logger.info(
            "Metadata | dataset_id=%s | status=%s | row_count=%s | image_column_formats=%s | evaluation_summary=%s",
            dataset_meta.dataset_id,
            dataset_meta.status,
            dataset_meta.row_count,
            dataset_meta.image_column_formats,
            dataset_meta.evaluation_summary,
        )
    except APIStatusError as exc:
        err = extract_api_error(exc)
        logger.error("Adaptive Data API error: %s", err)
        result_payload["error"] = {"stage": "adapt_run", **err}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1
    except Exception as exc:
        logger.error("Adaptive Data error: %s", exc)
        result_payload["error"] = {"stage": "adapt_run", "message": str(exc)}
        RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return 1

    # 3. Stream download and verify all 1,320 rows
    if dataset_meta.status == "succeeded":
        logger.info("Streaming adapted JSONL from %s to %s...", target_dataset_id, DOWNLOADED_JSONL)
        with client.datasets.with_streaming_response.download(
            target_dataset_id, file_format="jsonl"
        ) as dl_resp:
            dl_resp.stream_to_file(DOWNLOADED_JSONL)
        logger.info("Downloaded %s (%d bytes).", DOWNLOADED_JSONL, DOWNLOADED_JSONL.stat().st_size)

        result_payload["download_verification"] = verify_downloaded_jsonl(logger)

        # 4. Free AutoScientist compatibility + recommend_hyperparams checks
        logger.info("Running free recommend_hyperparams checks for %s...", TARGET_MODEL)
        qwen_rec = try_recommend_hyperparams(client, target_dataset_id, TARGET_MODEL, logger)
        auto_rec = try_recommend_hyperparams(client, target_dataset_id, None, logger)

        eligible = bool(
            dataset_meta.status == "succeeded"
            and (dataset_meta.row_count or 0) >= 1001
            and (dataset_meta.image_column_formats or {}).get("image") is not None
            and result_payload["download_verification"]["images_decoded_ok"] == 1320
            and result_payload["download_verification"]["original_completions_exact_multiset_match"]
            and qwen_rec.get("ok") is True
        )

        result_payload["autoscientist_readiness"] = {
            "multimodal_training_eligible": eligible,
            "qwen3_5_9b_recommend_hyperparams": qwen_rec,
            "auto_selected_recommend_hyperparams": auto_rec,
            "recommended_autoscientist_create_payload_not_executed": {
                "dataset_id": target_dataset_id,
                "model": TARGET_MODEL,
                "training_method": "instruction",
                "column_mapping": {
                    "prompt": "prompt",
                    "completion": "completion",
                },
                "notes": (
                    "Explicitly maps original 'prompt' and 'completion' (NOT 'enhanced_completion'); "
                    "omits 'reasoning_trace' because train_with_reasoning=False; omits augmentation; "
                    "AutoScientist binds 'original_image' automatically as Image Context."
                ),
            },
        }
    else:
        logger.error("Adaptation ended with status=%s; error_data=%s", dataset_meta.status, dataset_meta.error_data)

    RESULT_JSON.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    logger.info("Saved full result report to %s", RESULT_JSON)
    return 0 if dataset_meta.status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
