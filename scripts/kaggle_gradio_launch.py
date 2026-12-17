"""Kaggle notebook launcher for Visual Anomaly Reasoner Gradio UI.

Reuses the already-loaded `finetuned_model` (`PeftModel`) and `processor` without
downloading or loading a second 9B model. Baseline comparisons run inside
`finetuned_model.disable_adapter()` with `enable_thinking=False`,
`do_sample=False`, and `max_new_tokens=512`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gradio_app import CUSTOM_CSS, create_demo  # noqa: E402
from app.model_backend import ModelManager  # noqa: E402
from eval_pipeline.inference import DEFAULT_BASE_MODEL, DEFAULT_GENERATION_CONFIG  # noqa: E402


def build_kaggle_manager_and_demo(
    *,
    finetuned_model: Any,
    processor: Any,
    val_parquet: str | Path | None = None,
    adapter_dir: str | Path | None = None,
    base_model_id: str = DEFAULT_BASE_MODEL,
    precision: str = "4bit",
):
    """Attach loaded PeftModel + processor and build Gradio Blocks without reloading weights."""
    manager = ModelManager(allow_model_load=True)
    manager.attach_loaded_models(
        finetuned_model=finetuned_model,
        processor=processor,
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        precision=precision,
        use_disable_adapter_for_baseline=True,
    )
    demo, _ = create_demo(manager=manager, examples_parquet_path=val_parquet)
    return demo, manager


def launch_kaggle_gradio(
    *,
    finetuned_model: Any,
    processor: Any,
    val_parquet: str | Path | None = None,
    adapter_dir: str | Path | None = None,
    base_model_id: str = DEFAULT_BASE_MODEL,
    precision: str = "4bit",
    share: bool = True,
    inline: bool = False,
    debug: bool = False,
):
    """Launch live Gradio dashboard on Kaggle reusing existing GPU-loaded model & processor."""
    demo, manager = build_kaggle_manager_and_demo(
        finetuned_model=finetuned_model,
        processor=processor,
        val_parquet=val_parquet,
        adapter_dir=adapter_dir,
        base_model_id=base_model_id,
        precision=precision,
    )
    print(
        "Launching Kaggle Gradio UI with reused model+processor | "
        f"enable_thinking={DEFAULT_GENERATION_CONFIG['enable_thinking']}, "
        f"do_sample={DEFAULT_GENERATION_CONFIG['do_sample']}, "
        f"max_new_tokens={DEFAULT_GENERATION_CONFIG['max_new_tokens']}, "
        f"baseline_mode=disable_adapter()"
    )
    return demo.launch(share=share, inline=inline, debug=debug, css=CUSTOM_CSS)
