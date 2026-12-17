"""Identical, deterministic inference harness for Baseline vs. Fine-Tuned Qwen/Qwen3.5-9B.

Designed to run on approved GPU environments (e.g., Google Colab L4/A100 or Kaggle T4x2)
after verifying the downloaded Adaption LoRA checkpoint. Never runs automatically and
never accesses ground-truth completions or masks.
"""

from __future__ import annotations

import json
import struct
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"

# Verified aliases for Qwen/Qwen3.5-9B. Any alias MUST still pass config.json
# architecture verification and adapter_model.safetensors tensor dimension checks.
BASE_MODEL_ALIASES: dict[str, set[str]] = {
    "Qwen/Qwen3.5-9B": {
        "Qwen/Qwen3.5-9B",
        "togethercomputer/Qwen3.5-9B",
    },
}

DEFAULT_GENERATION_CONFIG = {
    "do_sample": False,
    "temperature": 0.0,
    "top_p": 1.0,
    "max_new_tokens": 512,
    "enable_thinking": False,
    "seed": 42,
}


@dataclass
class CheckpointMetadata:
    adapter_dir: Path
    files_present: list[str]
    adapter_config: dict[str, Any]
    base_model_name_or_path: str | None
    resolved_base_model: str
    revision: str | None
    transformers_version: str | None
    peft_type: str | None
    lora_r: int | None
    lora_alpha: int | float | None
    target_modules: Any
    has_safetensors: bool
    tensor_count: int
    safetensors_exact_byte_match: bool
    architecture_verified: bool
    dimensions_verified: bool
    alias_used: bool
    alias_warning: str | None


def inspect_safetensors_header(safetensors_path: Path) -> dict[str, Any]:
    """Read and validate a .safetensors header without loading tensor payloads."""
    file_size = safetensors_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Corrupted safetensors file (too small: {file_size} bytes): {safetensors_path}")

    with safetensors_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(
                f"Invalid safetensors header_len={header_len} for file_size={file_size}: {safetensors_path}"
            )
        header_bytes = f.read(header_len)

    header = json.loads(header_bytes.decode("utf-8"))
    metadata = header.pop("__metadata__", {})

    dtypes: Counter[str] = Counter()
    tensor_shapes: dict[str, list[int]] = {}
    max_end = 0
    payload_bytes = file_size - 8 - header_len

    for name, info in header.items():
        if not isinstance(info, dict) or "dtype" not in info or "shape" not in info or "data_offsets" not in info:
            raise ValueError(f"Malformed tensor entry {name!r} in {safetensors_path}")
        start, end = info["data_offsets"]
        if start < 0 or end < start or end > payload_bytes:
            raise ValueError(
                f"Out-of-bounds data_offsets {[start, end]} (payload={payload_bytes}) for {name!r}"
            )
        max_end = max(max_end, int(end))
        dtypes[str(info["dtype"])] += 1
        tensor_shapes[name] = [int(d) for d in info["shape"]]

    exact_match = max_end == payload_bytes
    if not exact_match:
        raise ValueError(
            f"Safetensors payload mismatch: max_data_offset={max_end} != payload_bytes={payload_bytes}"
        )

    return {
        "file_bytes": file_size,
        "header_bytes": header_len,
        "payload_bytes": payload_bytes,
        "exact_byte_match": exact_match,
        "metadata": metadata,
        "tensor_count": len(tensor_shapes),
        "dtypes": dict(dtypes),
        "tensor_shapes": tensor_shapes,
    }


def _expected_qwen35_projection_dims(model_cfg: dict[str, Any]) -> dict[str, tuple[int, int]]:
    tc = model_cfg.get("text_config")
    if not isinstance(tc, dict):
        raise ValueError("Missing text_config in checkpoint config.json")

    hidden_size = int(tc["hidden_size"])
    intermediate_size = int(tc["intermediate_size"])
    num_heads = int(tc["num_attention_heads"])
    num_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    q_mult = 2 if tc.get("attn_output_gate", False) else 1

    return {
        "q_proj": (hidden_size, q_mult * num_heads * head_dim),
        "k_proj": (hidden_size, num_kv_heads * head_dim),
        "v_proj": (hidden_size, num_kv_heads * head_dim),
        "o_proj": (num_heads * head_dim, hidden_size),
        "gate_proj": (hidden_size, intermediate_size),
        "up_proj": (hidden_size, intermediate_size),
        "down_proj": (intermediate_size, hidden_size),
    }


def _verify_model_config_and_tensors(
    *,
    adapter_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    tensor_shapes: dict[str, list[int]],
    expected_base_model: str,
) -> tuple[bool, bool]:
    if expected_base_model == "Qwen/Qwen3.5-9B":
        archs = model_cfg.get("architectures") or []
        if "Qwen3_5ForConditionalGeneration" not in archs:
            raise ValueError(f"Unexpected architectures in config.json: {archs!r}")
        if model_cfg.get("model_type") != "qwen3_5":
            raise ValueError(f"Unexpected model_type in config.json: {model_cfg.get('model_type')!r}")

        tc = model_cfg.get("text_config") or {}
        vc = model_cfg.get("vision_config") or {}
        if tc.get("hidden_size") != 4096 or tc.get("intermediate_size") != 12288:
            raise ValueError(
                f"text_config dims mismatch for Qwen3.5-9B: hidden={tc.get('hidden_size')}, "
                f"intermediate={tc.get('intermediate_size')}"
            )
        if tc.get("num_hidden_layers") != 32 or tc.get("vocab_size") != 248320:
            raise ValueError(
                f"text_config layer/vocab mismatch for Qwen3.5-9B: layers={tc.get('num_hidden_layers')}, "
                f"vocab={tc.get('vocab_size')}"
            )
        if vc.get("model_type") != "qwen3_5_vision" or vc.get("out_hidden_size") != 4096:
            raise ValueError(
                f"vision_config mismatch for Qwen3.5-9B: type={vc.get('model_type')}, "
                f"out_hidden={vc.get('out_hidden_size')}"
            )

    lora_r = adapter_cfg.get("r")
    if not isinstance(lora_r, int) or lora_r <= 0:
        raise ValueError(f"Invalid LoRA rank r={lora_r!r} in adapter_config.json")
    if not tensor_shapes:
        raise ValueError("adapter_model.safetensors contains zero tensors")

    expected_proj_dims = _expected_qwen35_projection_dims(model_cfg)
    for t_name, shape in tensor_shapes.items():
        if len(shape) != 2:
            raise ValueError(f"Expected 2D LoRA tensor for {t_name!r}, got shape={shape}")
        parts = t_name.split(".")
        if len(parts) < 3:
            raise ValueError(f"Unexpected LoRA tensor name format: {t_name!r}")
        proj_name, lora_kind = parts[-3], parts[-2]
        if proj_name not in expected_proj_dims:
            raise ValueError(f"Unexpected LoRA target projection {proj_name!r} in {t_name!r}")
        in_dim, out_dim = expected_proj_dims[proj_name]
        if lora_kind == "lora_A" and shape != [lora_r, in_dim]:
            raise ValueError(f"Shape mismatch for {t_name}: got {shape}, expected {[lora_r, in_dim]}")
        if lora_kind == "lora_B" and shape != [out_dim, lora_r]:
            raise ValueError(f"Shape mismatch for {t_name}: got {shape}, expected {[out_dim, lora_r]}")

    return True, True


def verify_checkpoint_dir(
    adapter_dir: Path,
    expected_base_model: str = DEFAULT_BASE_MODEL,
) -> CheckpointMetadata:
    """Inspect extracted Adaption checkpoint files, architecture, and tensor dims before loading."""
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {adapter_dir}")

    files_present = sorted(p.name for p in adapter_dir.iterdir() if p.is_file())
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing adapter_config.json in {adapter_dir}. Found files: {files_present}"
        )

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    has_safetensors = safetensors_path.is_file()
    if not has_safetensors:
        raise FileNotFoundError(
            f"Missing adapter_model.safetensors in {adapter_dir}. Found: {files_present}"
        )

    sf_info = inspect_safetensors_header(safetensors_path)

    base_ref = adapter_cfg.get("base_model_name_or_path")
    revision = adapter_cfg.get("revision")
    allowed_refs = BASE_MODEL_ALIASES.get(expected_base_model, {expected_base_model})
    alias_used = bool(base_ref and base_ref != expected_base_model and base_ref in allowed_refs)

    if base_ref and base_ref not in allowed_refs:
        raise ValueError(
            f"Adapter base_model_name_or_path={base_ref!r} does not match expected "
            f"{expected_base_model!r} or verified aliases {sorted(allowed_refs)}"
        )

    model_cfg_path = adapter_dir / "config.json"
    transformers_version = None
    architecture_verified = False
    dimensions_verified = False

    if model_cfg_path.is_file():
        model_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
        transformers_version = model_cfg.get("transformers_version")
        architecture_verified, dimensions_verified = _verify_model_config_and_tensors(
            adapter_cfg=adapter_cfg,
            model_cfg=model_cfg,
            tensor_shapes=sf_info["tensor_shapes"],
            expected_base_model=expected_base_model,
        )
    elif alias_used:
        raise FileNotFoundError(
            f"Alias {base_ref!r} -> {expected_base_model!r} requires config.json in {adapter_dir} "
            "to verify architecture and tensor dimensions before acceptance."
        )

    alias_warning = None
    if alias_used:
        alias_warning = (
            f"Alias accepted: adapter base_model_name_or_path={base_ref!r} (revision={revision!r}) "
            f"mapped to {expected_base_model!r} after verifying architecture and tensor dimensions. "
            "Identical architecture does not guarantee identical pretrained weights; verify outputs empirically."
        )

    return CheckpointMetadata(
        adapter_dir=adapter_dir,
        files_present=files_present,
        adapter_config=adapter_cfg,
        base_model_name_or_path=base_ref,
        resolved_base_model=expected_base_model,
        revision=revision,
        transformers_version=transformers_version,
        peft_type=adapter_cfg.get("peft_type"),
        lora_r=adapter_cfg.get("r"),
        lora_alpha=adapter_cfg.get("lora_alpha"),
        target_modules=adapter_cfg.get("target_modules"),
        has_safetensors=has_safetensors,
        tensor_count=sf_info["tensor_count"],
        safetensors_exact_byte_match=sf_info["exact_byte_match"],
        architecture_verified=architecture_verified,
        dimensions_verified=dimensions_verified,
        alias_used=alias_used,
        alias_warning=alias_warning,
    )


def verify_runtime_base_model_compatibility(base_model_config: Any, adapter_dir: Path) -> None:
    """Verify the loaded HF base model's runtime config matches checkpoint config.json."""
    cfg_path = adapter_dir / "config.json"
    if not cfg_path.is_file():
        return
    ckpt_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt_tc = ckpt_cfg.get("text_config") or {}

    runtime_dict = (
        base_model_config
        if isinstance(base_model_config, dict)
        else (base_model_config.to_dict() if hasattr(base_model_config, "to_dict") else {})
    )
    rt_tc = runtime_dict.get("text_config") or {}

    if runtime_dict.get("model_type") != ckpt_cfg.get("model_type"):
        raise ValueError(
            f"Loaded model_type={runtime_dict.get('model_type')!r} != checkpoint {ckpt_cfg.get('model_type')!r}"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
    ):
        if rt_tc.get(key) != ckpt_tc.get(key):
            raise ValueError(
                f"Loaded text_config.{key}={rt_tc.get(key)!r} != checkpoint {ckpt_tc.get(key)!r}"
            )
    if bool(rt_tc.get("attn_output_gate", False)) != bool(ckpt_tc.get("attn_output_gate", False)):
        raise ValueError(
            f"Loaded text_config.attn_output_gate={rt_tc.get('attn_output_gate')!r} "
            f"!= checkpoint {ckpt_tc.get('attn_output_gate')!r}"
        )


def build_vlm_messages(prompt_text: str, pil_image: Any) -> list[dict[str, Any]]:
    """Construct identical multimodal chat input containing ONLY image + prompt (no GT)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def format_chat_prompt(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = bool(DEFAULT_GENERATION_CONFIG["enable_thinking"]),
) -> str:
    """Format multimodal messages with Qwen chat template and explicit enable_thinking flag."""
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def run_hf_inference(
    *,
    inputs: list[dict[str, Any]],
    output_jsonl: Path,
    model_role: str,  # "baseline" | "customized"
    base_model_id: str = DEFAULT_BASE_MODEL,
    adapter_dir: Path | None = None,
    precision: str = "bf16",  # "bf16" | "fp16" | "4bit"
    max_new_tokens: int = 512,
    confirm_inference: bool = False,
) -> Path:
    """Run deterministic inference for Baseline or Customized (LoRA) Qwen/Qwen3.5-9B.

    Supports resumable writes to `output_jsonl` by skipping already-recorded `example_id`s.
    """
    if not confirm_inference:
        raise RuntimeError(
            "Refusing to download weights or run inference without confirm_inference=True."
        )
    if model_role not in ("baseline", "customized"):
        raise ValueError(f"model_role must be 'baseline' or 'customized', got {model_role!r}")

    ckpt_meta: CheckpointMetadata | None = None
    if model_role == "customized":
        if adapter_dir is None:
            raise ValueError("adapter_dir is required when model_role='customized'")
        ckpt_meta = verify_checkpoint_dir(adapter_dir, expected_base_model=base_model_id)
        if ckpt_meta.alias_warning:
            print(f"[WARNING] {ckpt_meta.alias_warning}")

    # Lazy imports so local scoring/unit tests never require torch/transformers.
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    torch.manual_seed(DEFAULT_GENERATION_CONFIG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DEFAULT_GENERATION_CONFIG["seed"])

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
        raise ValueError(f"Unsupported precision={precision!r}; expected 'bf16', 'fp16', or '4bit'")

    processor = AutoProcessor.from_pretrained(base_model_id)
    model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
    if model_role == "customized" and adapter_dir is not None:
        verify_runtime_base_model_compatibility(model.config, adapter_dir)
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_ids: set[str] = set()
    if output_jsonl.is_file():
        with output_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    completed_ids.add(str(json.loads(line)["example_id"]))

    with output_jsonl.open("a", encoding="utf-8") as out_f:
        for item in inputs:
            ex_id = str(item["example_id"])
            if ex_id in completed_ids:
                continue

            t0 = time.perf_counter()
            try:
                messages = build_vlm_messages(item["prompt"], item["image"])
                text_prompt = format_chat_prompt(
                    processor,
                    messages,
                    enable_thinking=bool(DEFAULT_GENERATION_CONFIG["enable_thinking"]),
                )
                model_inputs = processor(
                    text=[text_prompt],
                    images=[item["image"]],
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

                with torch.inference_mode():
                    generated_ids = model.generate(
                        **model_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )

                prompt_len = model_inputs["input_ids"].shape[1]
                trimmed_ids = generated_ids[:, prompt_len:]
                raw_output = processor.batch_decode(
                    trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
                record = {
                    "example_id": ex_id,
                    "category": item["category"],
                    "image_path": item["image_path"],
                    "model_role": model_role,
                    "base_model_id": base_model_id,
                    "adapter_base_model_ref": ckpt_meta.base_model_name_or_path if ckpt_meta else None,
                    "precision": precision,
                    "inference_ok": True,
                    "inference_error": None,
                    "latency_seconds": round(time.perf_counter() - t0, 4),
                    "raw_output": raw_output,
                }
            except Exception as exc:
                record = {
                    "example_id": ex_id,
                    "category": item["category"],
                    "image_path": item["image_path"],
                    "model_role": model_role,
                    "base_model_id": base_model_id,
                    "adapter_base_model_ref": ckpt_meta.base_model_name_or_path if ckpt_meta else None,
                    "precision": precision,
                    "inference_ok": False,
                    "inference_error": f"{type(exc).__name__}: {exc}",
                    "latency_seconds": round(time.perf_counter() - t0, 4),
                    "raw_output": "",
                }

            out_f.write(json.dumps(record) + "\n")
            out_f.flush()

    return output_jsonl
