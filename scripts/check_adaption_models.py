"""Verify Adaption API authentication and list available AutoScientist models.

Zero-credit read-only check using the verified SDK method:
    client.autoscientist.list_models()

Outputs:
    outputs/models_check.json
    outputs/models_check.log
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from adaption import Adaption, APIConnectionError, APIStatusError


OUTPUTS_DIR = Path("outputs")
LOG_PATH = OUTPUTS_DIR / "models_check.log"
JSON_PATH = OUTPUTS_DIR / "models_check.json"
TARGET_MODEL_ID = "google/gemma-3-4b-it-VLM"


def configure_logging() -> logging.Logger:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("check_adaption_models")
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


def main() -> int:
    load_dotenv()
    logger = configure_logging()

    if not os.getenv("ADAPTION_API_KEY"):
        logger.error(
            "ADAPTION_API_KEY is not set in the environment or .env file. "
            "Set ADAPTION_API_KEY before running authentication checks."
        )
        return 1

    logger.info("ADAPTION_API_KEY detected in environment (value redacted).")
    logger.info("Initializing Adaption client and calling client.autoscientist.list_models()...")

    try:
        client = Adaption()
        response = client.autoscientist.list_models()
    except APIStatusError as exc:
        logger.error("Adaption API returned HTTP %s: %s", exc.status_code, exc.message)
        return 1
    except APIConnectionError as exc:
        logger.error("Failed to connect to Adaption API: %s", exc)
        return 1

    models_data = []
    vlm_models = []
    target_found = None

    for model in response.models:
        entry = {
            "id": model.id,
            "display_name": model.display_name,
            "model_size": model.api_model_size,
            "context_length": model.context_length,
            "methods": list(model.methods),
            "training_types": list(model.training_types),
            "train_with_reasoning": model.train_with_reasoning,
        }
        models_data.append(entry)

        if "vlm" in model.id.lower() or "vlm" in model.display_name.lower():
            vlm_models.append(entry)
        if model.id == TARGET_MODEL_ID:
            target_found = entry

    payload = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_models": len(models_data),
        "target_model_id": TARGET_MODEL_ID,
        "target_model_available": target_found is not None,
        "target_model": target_found,
        "vlm_models": vlm_models,
        "all_models": models_data,
    }

    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info("Retrieved %d AutoScientist models:", len(models_data))
    for entry in models_data:
        logger.info(
            "  * %s (%s) | size=%s | context_length=%s | methods=%s | training_types=%s | train_with_reasoning=%s",
            entry["id"],
            entry["display_name"],
            entry["model_size"],
            entry["context_length"],
            entry["methods"],
            entry["training_types"],
            entry["train_with_reasoning"],
        )

    logger.info("Found %d VLM model(s):", len(vlm_models))
    for vlm in vlm_models:
        logger.info(
            "  - %s (%s) | size=%s | methods=%s | training_types=%s | train_with_reasoning=%s",
            vlm["id"],
            vlm["display_name"],
            vlm["model_size"],
            vlm["methods"],
            vlm["training_types"],
            vlm["train_with_reasoning"],
        )

    if target_found is None:
        logger.warning("Target model %s was NOT found in list_models().", TARGET_MODEL_ID)
    else:
        logger.info("Confirmed target model %s is available.", TARGET_MODEL_ID)

    logger.info("Saved full model report to %s", JSON_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
