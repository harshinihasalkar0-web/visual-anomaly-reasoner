# Inference Infrastructure & Evaluation Execution Plan

## 1. Feasibility Comparison: Adaption vs. Kaggle vs. Google Colab

| Option | `Qwen/Qwen3.5-9B` + LoRA Support | Hardware / Precision | Estimated Cost | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Adaption Hosted Inference (`POST /api/v1/responses`)** | **Not feasible** — live `client.models.list()` does not list `Qwen/Qwen3.5-9B`, and `StacksResource` only serves hosted models from `GET /models?type=hosted` (no custom LoRA adapter serving endpoint). | Managed | Credits / 1M tokens | **Not viable for our Baseline vs. Fine-Tuned `Qwen/Qwen3.5-9B` eval** |
| **Google Colab Pro (`L4 24 GB`, Ada SM 8.9)** *(Recommended)* | **Yes** — `transformers` + `peft` loads `Qwen/Qwen3.5-9B` in **native `bfloat16`** (~19–21 GB weights + single-image KV cache fits inside 24 GB VRAM) and merges/attaches Adaption's LoRA adapter identically. | 24 GB VRAM (`bfloat16` native) | ~\$0.15–\$0.17/hr (~1.5–2 hrs for 240 val inferences = **< \$0.50**; ~\$0.54/hr on `A100 40 GB`) | **Recommended primary option** (exact BF16 parity with Adaption LoRA training) |
| **Kaggle Free GPU (`T4 × 2`, `2 × 16 GB VRAM`)** | **Yes (with caveats)** — 32 GB split across 2 GPUs (`device_map="auto"`) or 4-bit NF4 (`~7–8 GB` on 1× T4). `T4` (Turing SM 7.5) lacks native `bfloat16` and FlashAttention-2, requiring `float16` or 4-bit NF4. | 2 × 16 GB VRAM, 30 hrs/week quota, 12 hr max session | **\$0 (Free)** | **Best zero-cost fallback** (good for `visa_validation.parquet` 120 rows; tight for 4,328 test rows in 1 session) |
| **Google Colab Free (`T4 16 GB`)** | **Only via 4-bit NF4 quantization** (`bitsandbytes` `load_in_4bit=True`, ~7–8 GB VRAM); BF16/FP16 ~19–21 GB OOMs on single 16 GB VRAM. | 16 GB VRAM | **\$0 (Free)** | **Viable $0 fallback**, but 4-bit quantization introduces numerical drift vs. BF16 training |

---

## 2. Model Compatibility, VRAM & Unresolved Technical Dependencies

1. **Checkpoint Format Not Verified Until Training Completes:**
   * Adaption's active AutoScientist run (`708539dc-416e-4c23-b204-e3e61cd4018a`) is still `running` (`download_available=False`).
   * Before running inference, inspect the downloaded `best-checkpoint.tgz` using `scripts/inspect_checkpoint.py` to confirm `adapter_config.json` (`base_model_name_or_path`, `r`, `lora_alpha`, `target_modules`), `adapter_model.safetensors`, and tokenizer files.
2. **Exact `transformers` Version for `Qwen/Qwen3.5-9B`:**
   * `Qwen/Qwen3.5-9B` uses a hybrid Gated DeltaNet + attention multimodal architecture (`AutoModelForImageTextToText` / `AutoProcessor`) requiring a recent `transformers` release (`>= 4.50+` / Hugging Face model-card-pinned version) plus `peft` and `accelerate` (and `bitsandbytes` if using 4-bit).
3. **Full 4,328-Image Official Test Set Runtime:**
   * At ~10–25 seconds per high-res (`1500×1000`) image in autoregressive decoding (`max_new_tokens=512`), `4,328` images × 2 models (`8,656` generations) takes ~24–60 GPU-hours serially (`~12–30` hrs per model) unless batched or accelerated (e.g., vLLM with `--enable-lora` on an A100/L4).
   * Start with the **120-image `visa_validation.parquet`** (~30–60 min total for both models on Colab L4) before deciding whether to run all `4,328` official test images on an `A100` or vLLM.
4. **Identical Preprocessing & Generation Contract (`eval_pipeline/inference.py`):**
   * Both Baseline and Customized (`Qwen/Qwen3.5-9B` + LoRA) receive identical `prompt` + `image` inputs, identical `AutoProcessor.apply_chat_template(...)`, identical precision (`bf16` recommended), and deterministic decoding (`do_sample=False`, `max_new_tokens=512`, `seed=42`).
   * Ground-truth `completion` and `mask` are never passed into inference.

---

## 3. Exact Commands Once Training Completes

### Step 1 — Download & Inspect the Trained Checkpoint (on local machine or GPU VM)
```powershell
# 1. Check run status & download best-checkpoint.tgz once run.status == 'succeeded' and download_available == True
# 2. Verify archive contents and adapter_config.json BEFORE loading weights:
.venv\Scripts\python.exe scripts\inspect_checkpoint.py best-checkpoint.tgz --extract-to artifacts\qwen35_9b_lora
```

### Step 2 — Run Identical Inference on Approved GPU Environment (e.g. Colab L4 / Kaggle)
```bash
# Install GPU inference dependencies on Colab/Kaggle:
pip install -U "transformers>=4.50.0" accelerate peft pillow pyarrow pandas matplotlib

# Baseline (pretrained Qwen/Qwen3.5-9B, BF16):
python scripts/run_eval.py --mode infer --split validation --model-role baseline --precision bf16 --pred-output-jsonl outputs/eval_validation/baseline_predictions.jsonl --confirm-inference

# Customized (pretrained Qwen/Qwen3.5-9B + Adaption LoRA adapter, BF16):
python scripts/run_eval.py --mode infer --split validation --model-role customized --adapter-dir artifacts/qwen35_9b_lora --precision bf16 --pred-output-jsonl outputs/eval_validation/finetuned_predictions.jsonl --confirm-inference
```
*(If using 4-bit NF4 on a 16 GB T4, pass `--precision 4bit` identically to BOTH commands and add `bitsandbytes`.)*

### Step 3 — Score Predictions & Generate All Reports and Plots Locally (0 credits)
```powershell
.venv\Scripts\python.exe scripts\run_eval.py --mode score --split validation --baseline-jsonl outputs\eval_validation\baseline_predictions.jsonl --finetuned-jsonl outputs\eval_validation\finetuned_predictions.jsonl --output-dir outputs\eval_validation
```

### Step 4 — Final Evaluation on Untouched 4,328-Image Official Test Set (after validation passes)
```bash
# Run --mode infer with --split official_test for baseline and customized, then:
python scripts/run_eval.py --mode score --split official_test --baseline-jsonl outputs/eval_official_test/baseline_predictions.jsonl --finetuned-jsonl outputs/eval_official_test/finetuned_predictions.jsonl --output-dir outputs/eval_official_test
```
