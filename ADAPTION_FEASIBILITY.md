# Adaption AI Feasibility Investigation — Visual Anomaly Reasoner

**Date:** 2026-12-15  
**Scope:** Documentation-backed technical feasibility assessment of image-based multimodal dataset ingestion, Adaptive Data preprocessing, AutoScientist training, and checkpoint retrieval on Adaption AI (`adaption` Python SDK / `docs.adaptionlabs.ai`).  
**Constraints Observed:** Investigation only — no training jobs started, no credits consumed, no API keys exposed, no existing project files modified.

---

## Executive Summary

**Yes, Adaption supports image-based multimodal SFT**, including **Gemma 3 (4B) VLM** (`google/gemma-3-4b-it-VLM`) via AutoScientist LoRA fine-tuning. However, there are **critical constraints** for a Visual Anomaly Reasoner hackathon project:

1. **No Multimodal Augmentation in AutoScientist:** Unlike text datasets, multimodal datasets **cannot currently be augmented** in AutoScientist (`augmentation_domain_rows` / `augmentation_general_rows` do not apply to multimodal runs). You must supply **> 1,000 rows natively** (docs state `1,000` minimum on Supported Models and `more than 1,000 rows` on the AutoScientist App Walkthrough).
2. **Reasoning Training Flag Is Disabled on All VLMs:** `Supports Reasoning Training` is `No` for `google/gemma-3-4b-it-VLM` (and all other listed VLMs). Visual anomaly reasoning must therefore be taught via **SFT `completion` targets** (e.g., structured reasoning + verdict in the completion text) rather than AutoScientist's dedicated reasoning training mode.
3. **LoRA-Only Output:** Gemma 3 (4B) VLM supports **LoRA** training only (no full fine-tuning, no warm start). Downloaded checkpoints (`.tgz`) contain LoRA adapter artifacts (`adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `trainer_state.json`), which require the base model at inference/serving time.
4. **Image Format & Local File Packaging Gaps:** The docs verify image column representations (`url`, `bytes`, `hf_struct`, `path`, `list`), but do **not** publish an explicit image MIME/extension whitelist (e.g., PNG vs. JPEG vs. WebP), max image resolution/byte limits, or a verified local imagefolder-to-ZIP upload recipe for `upload_file`.

---

## Direct Answers to Feasibility Questions

| Question | Answer | Evidence / Nuance |
| :--- | :--- | :--- |
| **Can datasets contain image URLs?** | **Yes** | The `image` column role accepts absolute HTTP(S) URLs (`url`). Presigned HTTPS URLs are also returned on export for `url` / `file_reference` columns. |
| **Can datasets contain actual image files?** | **Yes (embedded/structured), with packaging caveats** | Supported `image` column representations include raw `bytes`, `hf_struct` (Hugging Face `Image()` `{bytes, path}`), `path` (relative path, e.g. imagefolder entry), and `list` (array of image bytes). Local tabular uploads accept `.parquet`, `.jsonl`, `.json`, `.csv`. Using `.parquet` with embedded image bytes (or HF `Image` structs) is the cleanest self-contained local format. Uploading raw standalone `.png`/`.jpg` files or `.zip` imagefolder bundles for tabular VLM training is **not explicitly documented** (`.zip` is documented under document preprocessing/extraction). |
| **What should `prompt` and `completion` columns contain?** | **Text instruction/query + expected text answer/reasoning** | `prompt` holds the per-row question/instruction (e.g., anomaly inspection instruction); `completion` holds the expected response/label/reasoning explanation. The `image` column is mapped separately via `column_mapping` (shown as a read-only `Image Context` column in AutoScientist) and **cannot be the only mapping**—text framing must be present. For DPO (`alignment`), `prompt`, `chosen`, and `rejected` are required instead. |
| **Which image formats are supported?** | **Partially documented (Unknown exhaustive list)** | The Responses API documentation explicitly demonstrates `data:image/png;base64,...` (`image/png`) and HTTP(S) image URLs. Dataset ingestion docs describe column encodings (`url`, `bytes`, `hf_struct`, `path`, `list`, `embedded_bytes`, `file_reference`) rather than an explicit codec/extension list (PNG, JPEG, WebP, GIF, etc.). |
| **Does Gemma 3 4B VLM support image-based SFT?** | **Yes** | **Gemma 3 (4B) VLM** (`google/gemma-3-4b-it-VLM`) is listed under **SFT / Alignment Models (Multimodal / VLMs)** with methods `SFT, DPO`, training type `lora` only, `Supports Reasoning Training: No`, `Warm Start: No`, `Min. Rows: 1,000`. |
| **Is there a minimum row requirement?** | **Yes: 1,000+ rows (SFT)** | `google/gemma-3-4b-it-VLM` lists `Min. Rows: 1,000` for SFT; the AutoScientist App Walkthrough states **more than 1,000 rows** for multimodal AutoScientist jobs. DPO requires **12,000 rows**; Gemma 4 (31B) VLM requires **10,000 rows**. AutoScientist's quality target is 20,000 rows, and **multimodal datasets cannot be augmented in AutoScientist**. |
| **Can we use Adaptive Data before AutoScientist?** | **Yes** | Adaptive Data for Vision supports VQA, image captioning, visual reasoning, image classification, and document QA. You can import data, map `prompt` / `completion` / `image`, run `client.datasets.run(...)`, wait for completion, and pass the resulting `dataset_id` to `client.autoscientist.create(dataset_id=...)`. Multimodal pricing rules apply to Adaptive Data output rows. |

---

## Verified Capabilities

### 1. Creating Datasets & Uploading Local Datasets
* **SDK Package & Auth:** Requires `adaption>=0.7.0` for AutoScientist (`from adaption import Adaption`, reading `ADAPTION_API_KEY` from the environment).
* **Local File Upload:** `client.datasets.upload_file(...)` handles upload initiation (presigned S3 `PUT`), transfer, and completion in a single call.
  * **Supported Tabular Formats:** `.csv`, `.json`, `.jsonl`, `.parquet`.
  * **Supported Document / Archive Formats (require preprocessing/extraction):** `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.html`, `.txt`, `.zip`.
  * **Raw Passthrough Mode:** Passing `processing_mode="raw"` with `column_mapping={...}` skips Adaptive Data optimization for local tabular files that are already training-ready.
* **Remote Dataset Import:** `client.datasets.create(source={"url": ..., "files": [...]})` imports from Hugging Face, Kaggle (requires Kaggle credentials in Adaption settings), Google Sheets, or public S3/Cloud Storage URLs.
* **REST Upload Endpoints:** `POST /api/v1/datasets`, `POST /api/v1/datasets/upload/initiate`, `POST /api/v1/datasets/upload/complete`, `POST /api/v1/datasets/{dataset_id}/upload/complete`.

### 2. Image & Multimodal Dataset Formats
* **Supported `image` Column Representations** (per *Select columns to adapt*):
  * `url`: Absolute HTTP(S) URL.
  * `bytes`: Raw image bytes.
  * `hf_struct`: Hugging Face `Image()` feature (`{bytes, path}`).
  * `path`: Relative path (e.g., an imagefolder entry).
  * `list`: An array of image bytes.
* **Column Mapping Rules:**
  * `column_mapping` supports `"prompt"`, `"completion"`, `"context"`, `"chat"`, and `"image"` (for DPO: `"prompt"`, `"chosen"`, `"rejected"`).
  * The `image` column can accompany `prompt`, `universal_prompt`, or `chat` modes, **cannot be the sole mapping** (text framing is required), and is automatically folded into multimodal context.
  * Opting a dataset into multimodal image context disqualifies it from standard text-only fine-tuning routes.
* **Processed Dataset Export (`GET /api/v1/datasets/{dataset_id}/download` / `client.datasets.download(...)`):**
  * Inspect `image_column_formats` on `GET /api/v1/datasets/{dataset_id}`.
  * `embedded_bytes` exports as `{ "bytes": "<base64>", "path": null }` in JSON/JSONL (or JSON string cells in CSV/Parquet).
  * `url` / `file_reference` exports as presigned HTTPS URLs (internal `s3://` URIs are never exposed).
  * Parquet downloads return a `.tar.gz` archive of Parquet shards.

### 3. Supported Multimodal Models (AutoScientist)
Per `Supported Models`, the multimodal VLM models available for AutoScientist are:

| Model Name | Model ID | Size | Methods | Training Type | Reasoning Training | Min. Rows | Warm Start |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma 3 (4B) VLM** | `google/gemma-3-4b-it-VLM` | 4B | SFT, DPO | `lora` | No | 1,000 | No |
| **Gemma 3 (27B) VLM** | `google/gemma-3-27b-it-VLM` | 27B | SFT, DPO | `lora` | No | 1,000 | No |
| **Gemma 4 (31B) VLM** | `google/gemma-4-31B-it-VLM` | 31B | SFT, DPO | `lora` | No | 10,000 | No |

*Note: Live model availability and per-model constraints can be checked at zero credit cost via `client.autoscientist.list_models()`.*

### 4. Running AutoScientist on Multimodal Data
* **Workflow:**
  1. Prepare dataset via Adaptive Data (`client.datasets.run(...)` + `client.datasets.wait_for_completion(dataset_id)`) or local `processing_mode="raw"`.
  2. Launch AutoScientist via `client.autoscientist.create(dataset_id=..., model="google/gemma-3-4b-it-VLM", training_method="instruction", ...)` (optional parameters documented include `max_iterations`, `target_win_rate`, `hyperparams`, and omitting `model` lets AutoScientist auto-select).
  3. Poll status via `client.autoscientist.get(run.id)`.
* **Column Mapping in AutoScientist:** In the AutoScientist UI walkthrough, the `Image Context` column appears automatically as a read-only mapping alongside `Prompt` and `Completion` (including original vs. enhanced columns if Adaptive Data was run).
* **Hyperparameter Notes:** Leaving `batch_size` at its default (`"max"`) is recommended; `lora_r` supports `1`–`64` with `lora_alpha` equal to `1x` or `2x` `lora_r`.

### 5. Downloading Trained Models
* Once `run.status == "succeeded"` and `run.download_available` is `True`:
  * Streaming SDK download (recommended for large checkpoints):
    ```python
    with client.autoscientist.with_streaming_response.download(run.id) as response:
        response.stream_to_file("best-checkpoint.tgz")
    ```
  * Direct download helper / REST endpoint: `client.autoscientist.download(...)` / `GET /api/v1/autoscientist/{experiment_id}/download`.
* **Checkpoint Contents:** Extracting `best-checkpoint.tgz` yields the best iteration's LoRA adapter artifacts, such as `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, and `trainer_state.json`.

---

## Documentation Links

* **Overview & Introduction:** https://docs.adaptionlabs.ai/getting-started/introduction
* **Adaptive Data Quickstart:** https://docs.adaptionlabs.ai/getting-started/adaptive-data-quickstart
* **AutoScientist Quickstart:** https://docs.adaptionlabs.ai/getting-started/autoscientist-quickstart
* **Adaptive Data Overview:** https://docs.adaptionlabs.ai/adaptive-data/overview
* **Create a Dataset:** https://docs.adaptionlabs.ai/adaptive-data/create-a-dataset
* **Select Columns to Adapt:** https://docs.adaptionlabs.ai/adaptive-data/select-columns
* **Invent a Dataset:** https://docs.adaptionlabs.ai/adaptive-data/invent-a-dataset
* **AutoScientist Overview:** https://docs.adaptionlabs.ai/autoscientist/overview
* **Running AutoScientist:** https://docs.adaptionlabs.ai/autoscientist/running-autoscientist
* **Supported Models:** https://docs.adaptionlabs.ai/autoscientist/supported-models
* **AutoScientist App Walkthrough:** https://docs.adaptionlabs.ai/tutorials/autoscientist-app-walkthrough
* **Download the Model:** https://docs.adaptionlabs.ai/auto-scientist/download-the-model
* **AutoScientist Download API Reference:** https://docs.adaptionlabs.ai/reference/autoscientist/download

---

## Technical Limitations

1. **No Multimodal Augmentation in AutoScientist:** Text datasets can use `augmentation_domain_rows` and `augmentation_general_rows` to meet the 1,000-row minimum, but **multimodal datasets cannot currently be augmented** in AutoScientist. Your dataset must already contain sufficient rows natively.
2. **Row Count Thresholds:**
   * SFT on `google/gemma-3-4b-it-VLM`: `1,000` minimum listed in `supported-models`, and **more than 1,000 rows** stated in `autoscientist-app-walkthrough` for multimodal jobs. (Plan for **>= 1,001 rows** to avoid boundary rejections.)
   * SFT on `google/gemma-4-31B-it-VLM`: `10,000` minimum.
   * DPO (`alignment`): `12,000` preference-pair rows minimum.
3. **No Dedicated Reasoning Training on VLMs:** `Supports Reasoning Training` is `No` for all three VLM models. Reasoning behavior must be supervised directly inside the `completion` text.
4. **LoRA-Only Training & No Warm Start for VLMs:** Only `lora` is supported for VLMs (no `full` fine-tuning, no `warm_start`). You will need the `google/gemma-3-4b-it` / VLM base weights at inference time alongside the downloaded LoRA adapter.
5. **Text Framing Required & No Text-Only Fallback:** Mapping an `image` column requires accompanying text columns and disqualifies the dataset from standard text-only fine-tuning routes.
6. **Token Truncation:** Rows exceeding per-model training sequence length limits are truncated rather than rejected; overly long reasoning completions or excessive context may lose tail tokens silently.
7. **Multimodal Credit Costs:** Multimodal Adaptive Data runs carry multimodal pricing rates (docs reference `10 credits per 100 output rows` under multimodal pricing).

---

## Unknowns & Unverified Details

Before committing the full Visual Anomaly Reasoner dataset, the following items are not explicitly specified in the documentation and should be verified empirically on a minimal check:

1. **Exact Supported Image Formats / Codecs:** Docs confirm `image/png` in Responses API examples and generic `bytes`/`url`/`hf_struct`/`path` in datasets, but do not publish an explicit whitelist (e.g., JPEG/JPG, WebP, GIF, BMP, TIFF) or transparency/color-mode rules (RGB vs. RGBA/grayscale).
2. **Image Size, Resolution, and Multi-Image Limits:** Max byte size per image, max image dimensions, max total upload size for `upload_file` with embedded Parquet bytes, and whether `list` (multiple images per row, e.g., reference + test image for anomaly comparison) is supported by `google/gemma-3-4b-it-VLM` in AutoScientist.
3. **Exact `>` vs. `>=` 1,000-Row Enforcement:** `supported-models` lists `Min. Rows: 1,000`, whereas `autoscientist-app-walkthrough` states `more than 1,000 rows`.
4. **Local `.zip` Imagefolder Pairing Behavior:** Whether uploading a `.zip` containing local `.png`/`.jpg` files plus a CSV/JSONL with relative `path` strings automatically binds images into an `image` column, or whether `.parquet` with embedded bytes / HF `Image()` structs is required for local file uploads.
5. **Adaptive Data Row Multiplication on Image Datasets:** Whether Adaptive Data's recipes (e.g., prompt rephrasing, reasoning trace generation, translation/localization) preserve or replicate `original_image` across derived rows to help reach 1,001+ rows, or whether Adaptive Data only transforms text columns 1:1 on existing image rows.
6. **Direct `processing_mode="raw"` + `image` in `column_mapping`:** Quickstart examples show `processing_mode="raw"` with `"prompt"` and `"completion"`; whether `upload_file(..., processing_mode="raw", column_mapping={"prompt": ..., "completion": ..., "image": ...})` works identically for VLM datasets without an intermediate `client.datasets.run(...)` call is not explicitly shown in a code snippet.

---

## Recommended Next Experiment

Design a **low-cost, non-training-first validation ladder** before launching any full AutoScientist run:

### Step 0 — Zero-Credit SDK & Model Verification (0 credits)
1. Install `adaption>=0.7.0` in a Python environment and verify `ADAPTION_API_KEY` authentication.
2. Call `client.autoscientist.list_models()` to confirm `google/gemma-3-4b-it-VLM` is active in your workspace tier and inspect its exact live limits (`methods`, `training_types`, min rows, max sequence length).

### Step 1 — Minimal Dataset Ingestion Dry-Run (0 or minimal credits)
1. Build a **5–10 row test `.parquet` file** (using standard RGB PNG/JPEG anomaly samples) with columns:
   * `prompt`: Clear anomaly inspection question (e.g., *"Inspect this image for manufacturing defects. Identify whether an anomaly is present, describe its location and type, and explain your reasoning."*)
   * `completion`: Structured reasoning + final label (matching your target inference format).
   * `image`: Embedded image bytes (Hugging Face `datasets.Image()` struct `{bytes, path}` or raw PNG/JPEG bytes).
2. Test `client.datasets.upload_file("smoke_test.parquet", processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion", "image": "image"})` followed by `client.datasets.wait_for_completion(dataset_id)` and `client.datasets.get(dataset_id)` to verify:
   * `image_column_formats` detects the image column cleanly (`embedded_bytes` or `hf_struct`).
   * Row count and schema pass validation without errors.
3. *(Optional, if testing Adaptive Data)* Use `estimate=True` (where supported) before running `client.datasets.run(...)` on those 5–10 rows to confirm credit cost and verify whether reasoning trace generation / prompt enhancement preserves `original_image`.

### Step 2 — Full Multimodal Dataset Prep (>= 1,001 rows) & Single-Iteration AutoScientist Run
1. Only after Step 1 confirms clean `image` ingestion, assemble **at least 1,001–1,200+ native multimodal rows** (e.g., MVTec AD / VisA / domain anomaly images paired with inspection prompts and step-by-step anomaly reasoning completions; avoid relying on AutoScientist augmentation).
2. Prefer **single-image-per-row `.parquet` with embedded RGB PNG/JPEG bytes** (or a side-by-side stitched reference+query composite image if doing comparative anomaly detection, so each row remains a single image).
3. Launch AutoScientist on `google/gemma-3-4b-it-VLM` with `training_method="instruction"` and a small `max_iterations` budget first, then verify checkpoint download (`best-checkpoint.tgz`) and local LoRA inference before scaling iterations.
