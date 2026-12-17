"""Decoupled model lifecycle and deterministic VLM inference backend.

- Initializes with ZERO model weights loaded (`Model not connected`).
- Never downloads weights automatically or locally unless explicitly enabled.
- Reuses `eval_pipeline.inference`, `eval_pipeline.parser`, and `scripts/build_visa_dataset.py`
  prompt formatting without modifying any existing scripts or datasets.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.inference import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    DEFAULT_GENERATION_CONFIG,
    build_vlm_messages,
    format_chat_prompt,
    verify_checkpoint_dir,
    verify_runtime_base_model_compatibility,
)
from eval_pipeline.parser import ParsedPrediction, parse_prediction  # noqa: E402
from app.visualization import draw_bounding_boxes  # noqa: E402


VISA_CATEGORIES = [
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
]


def build_inspection_prompt(category: str) -> str:
    """Reuse exact training/evaluation prompt from scripts/build_visa_dataset.py."""
    scripts_dir = str((ROOT / "scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_visa_dataset as bvd  # noqa: PLC0415

    return bvd.build_prompt(category)


@dataclass
class LoadedModelSlot:
    role: str  # "baseline" | "finetuned"
    connected: bool = False
    model_id: str = DEFAULT_BASE_MODEL
    adapter_dir: str | None = None
    precision: str | None = None
    status_message: str = "Model not connected"
    processor: Any = None
    model: Any = None
    checkpoint_info: dict[str, Any] | None = None
    use_disable_adapter: bool = False


@dataclass
class InspectionResult:
    role: str
    connected: bool
    status: str  # "ok" | "model_not_connected" | "inference_error" | "input_error"
    category: str
    prompt_used: str = ""
    raw_output: str = ""
    parsed: ParsedPrediction | None = None
    annotated_image: Image.Image | None = None
    box_details: list[dict[str, Any]] = field(default_factory=list)
    latency_seconds: float | None = None
    error_message: str | None = None
    is_synthetic_test: bool = False


class ModelManager:
    """Manages optional Baseline and Fine-Tuned Qwen/Qwen3.5-9B inference slots."""

    def __init__(self, *, allow_model_load: bool = False) -> None:
        self.allow_model_load = allow_model_load
        self.baseline = LoadedModelSlot(role="baseline")
        self.finetuned = LoadedModelSlot(role="finetuned")

    def get_status_summary(self) -> dict[str, Any]:
        return {
            "allow_model_load": self.allow_model_load,
            "baseline": {
                "connected": self.baseline.connected,
                "model_id": self.baseline.model_id,
                "precision": self.baseline.precision,
                "status_message": self.baseline.status_message,
            },
            "finetuned": {
                "connected": self.finetuned.connected,
                "model_id": self.finetuned.model_id,
                "adapter_dir": self.finetuned.adapter_dir,
                "precision": self.finetuned.precision,
                "status_message": self.finetuned.status_message,
                "checkpoint_info": self.finetuned.checkpoint_info,
            },
        }

    def _load_hf_model(
        self,
        *,
        base_model_id: str,
        precision: str,
        adapter_dir: Path | None,
    ) -> tuple[Any, Any, dict[str, Any] | None]:
        if not self.allow_model_load:
            raise RuntimeError(
                "Model loading is disabled in local CPU mode. Launch with --allow-model-load on a GPU host (Colab/Kaggle)."
            )

        ckpt_info: dict[str, Any] | None = None
        if adapter_dir is not None:
            meta = verify_checkpoint_dir(adapter_dir, expected_base_model=base_model_id)
            ckpt_info = {
                "peft_type": meta.peft_type,
                "base_model_name_or_path": meta.base_model_name_or_path,
                "resolved_base_model": meta.resolved_base_model,
                "revision": meta.revision,
                "transformers_version": meta.transformers_version,
                "lora_r": meta.lora_r,
                "lora_alpha": meta.lora_alpha,
                "target_modules": meta.target_modules,
                "files_present": meta.files_present,
                "tensor_count": meta.tensor_count,
                "safetensors_exact_byte_match": meta.safetensors_exact_byte_match,
                "architecture_verified": meta.architecture_verified,
                "dimensions_verified": meta.dimensions_verified,
                "alias_used": meta.alias_used,
                "alias_warning": meta.alias_warning,
            }

        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if precision == "bf16":
            load_kwargs["torch_dtype"] = torch.bfloat16
        elif precision == "fp16":
            load_kwargs["torch_dtype"] = torch.float16
        elif precision == "4bit":
            from transformers import BitsAndBytesConfig  # noqa: PLC0415

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            raise ValueError(f"Unsupported precision={precision!r}; choose 'bf16', 'fp16', or '4bit'")

        processor = AutoProcessor.from_pretrained(base_model_id)
        model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
        if adapter_dir is not None:
            verify_runtime_base_model_compatibility(model.config, adapter_dir)
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        return processor, model, ckpt_info

    def connect_baseline(
        self,
        *,
        base_model_id: str = DEFAULT_BASE_MODEL,
        precision: str = "bf16",
    ) -> LoadedModelSlot:
        try:
            proc, mod, _ = self._load_hf_model(
                base_model_id=base_model_id, precision=precision, adapter_dir=None
            )
            self.baseline = LoadedModelSlot(
                role="baseline",
                connected=True,
                model_id=base_model_id,
                precision=precision,
                status_message=f"Connected ({base_model_id}, {precision})",
                processor=proc,
                model=mod,
            )
        except Exception as exc:
            self.baseline = LoadedModelSlot(
                role="baseline",
                connected=False,
                model_id=base_model_id,
                precision=precision,
                status_message=f"Model not connected ({exc})",
            )
        return self.baseline

    def connect_finetuned(
        self,
        *,
        adapter_dir: str | Path,
        base_model_id: str = DEFAULT_BASE_MODEL,
        precision: str = "bf16",
    ) -> LoadedModelSlot:
        adapter_path = Path(adapter_dir)
        try:
            proc, mod, ckpt_info = self._load_hf_model(
                base_model_id=base_model_id, precision=precision, adapter_dir=adapter_path
            )
            alias_note = (
                f" [alias: {ckpt_info['base_model_name_or_path']}]"
                if ckpt_info and ckpt_info.get("alias_used")
                else ""
            )
            self.finetuned = LoadedModelSlot(
                role="finetuned",
                connected=True,
                model_id=base_model_id,
                adapter_dir=str(adapter_path),
                precision=precision,
                status_message=f"Connected ({base_model_id} + LoRA{alias_note}, {precision})",
                processor=proc,
                model=mod,
                checkpoint_info=ckpt_info,
            )
        except Exception as exc:
            self.finetuned = LoadedModelSlot(
                role="finetuned",
                connected=False,
                model_id=base_model_id,
                adapter_dir=str(adapter_path),
                precision=precision,
                status_message=f"Model not connected ({exc})",
            )
        return self.finetuned

    def attach_loaded_models(
        self,
        *,
        finetuned_model: Any,
        processor: Any,
        base_model_id: str = DEFAULT_BASE_MODEL,
        adapter_dir: str | Path | None = None,
        precision: str = "4bit",
        use_disable_adapter_for_baseline: bool = True,
    ) -> tuple[LoadedModelSlot, LoadedModelSlot]:
        """Reuse an already-loaded PeftModel and processor (e.g., on Kaggle T4 x2).

        When `use_disable_adapter_for_baseline=True`, Baseline predictions run using
        `finetuned_model.disable_adapter()` instead of loading a second 9B model.
        """
        if finetuned_model is None or processor is None:
            raise ValueError("finetuned_model and processor must both be non-None")

        ckpt_info: dict[str, Any] | None = None
        adapter_str = str(adapter_dir) if adapter_dir is not None else None
        if adapter_dir is not None and Path(adapter_dir).is_dir():
            try:
                meta = verify_checkpoint_dir(Path(adapter_dir), expected_base_model=base_model_id)
                ckpt_info = {
                    "peft_type": meta.peft_type,
                    "base_model_name_or_path": meta.base_model_name_or_path,
                    "resolved_base_model": meta.resolved_base_model,
                    "revision": meta.revision,
                    "transformers_version": meta.transformers_version,
                    "lora_r": meta.lora_r,
                    "lora_alpha": meta.lora_alpha,
                    "target_modules": meta.target_modules,
                    "files_present": meta.files_present,
                    "tensor_count": meta.tensor_count,
                    "safetensors_exact_byte_match": meta.safetensors_exact_byte_match,
                    "architecture_verified": meta.architecture_verified,
                    "dimensions_verified": meta.dimensions_verified,
                    "alias_used": meta.alias_used,
                    "alias_warning": meta.alias_warning,
                }
            except Exception:
                ckpt_info = None

        alias_note = (
            f" [alias: {ckpt_info['base_model_name_or_path']}]"
            if ckpt_info and ckpt_info.get("alias_used")
            else ""
        )
        self.finetuned = LoadedModelSlot(
            role="finetuned",
            connected=True,
            model_id=base_model_id,
            adapter_dir=adapter_str,
            precision=precision,
            status_message=f"Connected (reused loaded {base_model_id} + LoRA{alias_note}, {precision})",
            processor=processor,
            model=finetuned_model,
            checkpoint_info=ckpt_info,
            use_disable_adapter=False,
        )

        if use_disable_adapter_for_baseline:
            if not hasattr(finetuned_model, "disable_adapter"):
                raise ValueError(
                    "finetuned_model does not expose .disable_adapter() required for single-model baseline comparison"
                )
            self.baseline = LoadedModelSlot(
                role="baseline",
                connected=True,
                model_id=base_model_id,
                adapter_dir=adapter_str,
                precision=precision,
                status_message=f"Connected ({base_model_id}, {precision} via disable_adapter())",
                processor=processor,
                model=finetuned_model,
                use_disable_adapter=True,
            )

        return self.baseline, self.finetuned

    def _run_slot_inference(
        self,
        slot: LoadedModelSlot,
        pil_image: Image.Image,
        category: str,
        max_new_tokens: int = int(DEFAULT_GENERATION_CONFIG["max_new_tokens"]),
        enable_thinking: bool = bool(DEFAULT_GENERATION_CONFIG["enable_thinking"]),
    ) -> InspectionResult:
        prompt = build_inspection_prompt(category)
        if not slot.connected or slot.model is None or slot.processor is None:
            return InspectionResult(
                role=slot.role,
                connected=False,
                status="model_not_connected",
                category=category,
                prompt_used=prompt,
                annotated_image=pil_image.convert("RGB"),
                error_message="Model not connected",
            )

        t0 = time.perf_counter()
        try:
            import torch  # noqa: PLC0415

            rgb = pil_image.convert("RGB")
            messages = build_vlm_messages(prompt, rgb)
            text_prompt = format_chat_prompt(
                slot.processor,
                messages,
                enable_thinking=enable_thinking,
            )
            try:
                target_device = slot.model.device
            except AttributeError:
                target_device = next(slot.model.parameters()).device

            model_inputs = slot.processor(
                text=[text_prompt],
                images=[rgb],
                padding=True,
                return_tensors="pt",
            ).to(target_device)

            adapter_ctx = (
                slot.model.disable_adapter()
                if slot.use_disable_adapter
                else contextlib.nullcontext()
            )
            with adapter_ctx, torch.inference_mode():
                generated_ids = slot.model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=bool(DEFAULT_GENERATION_CONFIG["do_sample"]),
                )

            prompt_len = model_inputs["input_ids"].shape[1]
            trimmed_ids = generated_ids[:, prompt_len:]
            raw_output = slot.processor.batch_decode(
                trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            parsed = parse_prediction(raw_output, inference_ok=True)
            annotated, box_details = draw_bounding_boxes(
                rgb, parsed.bboxes, parsed.defect_types, parsed.verdict
            )
            return InspectionResult(
                role=slot.role,
                connected=True,
                status="ok",
                category=category,
                prompt_used=prompt,
                raw_output=raw_output,
                parsed=parsed,
                annotated_image=annotated,
                box_details=box_details,
                latency_seconds=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            parsed = parse_prediction("", inference_ok=False, inference_error=err_msg)
            return InspectionResult(
                role=slot.role,
                connected=True,
                status="inference_error",
                category=category,
                prompt_used=prompt,
                parsed=parsed,
                annotated_image=pil_image.convert("RGB"),
                latency_seconds=round(time.perf_counter() - t0, 3),
                error_message=err_msg,
            )

    def inspect_finetuned(self, pil_image: Image.Image | None, category: str) -> InspectionResult:
        if pil_image is None:
            return InspectionResult(
                role="finetuned",
                connected=self.finetuned.connected,
                status="input_error",
                category=category,
                error_message="Please upload or select a product image first.",
            )
        if category not in VISA_CATEGORIES:
            return InspectionResult(
                role="finetuned",
                connected=self.finetuned.connected,
                status="input_error",
                category=category,
                error_message=f"Unsupported product category: {category!r}",
            )
        return self._run_slot_inference(self.finetuned, pil_image, category)

    def compare_both(
        self, pil_image: Image.Image | None, category: str
    ) -> tuple[InspectionResult, InspectionResult]:
        if pil_image is None or category not in VISA_CATEGORIES:
            err = (
                "Please upload or select a product image first."
                if pil_image is None
                else f"Unsupported product category: {category!r}"
            )
            return (
                InspectionResult(
                    role="baseline",
                    connected=self.baseline.connected,
                    status="input_error",
                    category=category,
                    error_message=err,
                ),
                InspectionResult(
                    role="finetuned",
                    connected=self.finetuned.connected,
                    status="input_error",
                    category=category,
                    error_message=err,
                ),
            )
        base_res = self._run_slot_inference(self.baseline, pil_image, category)
        fine_res = self._run_slot_inference(self.finetuned, pil_image, category)
        return base_res, fine_res


def build_synthetic_ui_result(
    pil_image: Image.Image, category: str, raw_completion: str, role: str = "finetuned"
) -> InspectionResult:
    """Explicitly labelled synthetic helper ONLY for unit/UI testing (never called in normal mode)."""
    parsed = parse_prediction(raw_completion, inference_ok=True)
    annotated, box_details = draw_bounding_boxes(
        pil_image, parsed.bboxes, parsed.defect_types, parsed.verdict
    )
    return InspectionResult(
        role=role,
        connected=False,
        status="ok",
        category=category,
        prompt_used=build_inspection_prompt(category),
        raw_output=raw_completion,
        parsed=parsed,
        annotated_image=annotated,
        box_details=box_details,
        latency_seconds=0.0,
        is_synthetic_test=True,
    )
