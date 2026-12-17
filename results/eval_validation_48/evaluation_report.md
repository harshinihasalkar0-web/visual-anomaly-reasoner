# Visual Anomaly Reasoner Evaluation Report

**Dataset Split:** `visa_validation.parquet (120 rows) — 48-image matched subset`  
**Positive Class:** `Anomalous`  
**Subset Coverage:** `48 / 120` examples matched by `example_id`  

## 1. Baseline vs. Fine-Tuned Summary

| Metric | Baseline (`Qwen/Qwen3.5-9B`) | Fine-Tuned (LoRA) | Delta |
| :--- | :---: | :---: | :---: |
| Evaluated Examples | 48 | 48 | 0 |
| Accuracy (end-to-end) | 81.25% | 83.33% | +2.08 pp |
| Precision (Anomalous) | 100.00% | 94.44% | -5.56 pp |
| Recall (Anomalous) | 62.50% | 70.83% | +8.33 pp |
| F1-Score (Anomalous) | 76.92% | 80.95% | +4.03 pp |
| Balanced Accuracy | 81.25% | 83.33% | +2.08 pp |
| Defect-Type Exact Match | 0.00% | 29.17% | +29.17 pp |
| Defect-Type Mean Jaccard | 0.000 | 0.302 | +0.302 |
| Localization Precision @ IoU>=0.5 | 33.33% | 27.78% | -5.56 pp |
| Localization Recall @ IoU>=0.5 | 20.69% | 17.24% | -3.45 pp |
| Mean IoU (all GT anomalous images) | 0.274 | 0.205 | -0.069 |
| Invalid Bounding Boxes | 0 | 0 | +0 |
| Affected Area MAE (pct points) | 0.526 | 0.429 | -0.097 |
| Affected Area RMSE (pct points) | 1.089 | 2.064 | +0.975 |
| Structured Schema Compliance | 0.00% | 100.00% | +100.00 pp |
| Mean Inference Latency (s) | 66.96 | 73.65 | +6.690 |
| Median Inference Latency (s) | 66.17 | 70.47 | +4.301 |
| P95 Inference Latency (s) | 74.56 | 82.46 | +7.897 |
| Inference Failures | 0 | 0 | +0 |
| Verdict Parse Failures | 0 | 0 | +0 |

## 2. Per-Category Breakdown

| Category | Base Acc | Fine Acc | Base F1 | Fine F1 | Base Mean IoU | Fine Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `candle` | 100.00% | 100.00% | 100.00% | 100.00% | 0.113 | 0.147 |
| `capsules` | 50.00% | 50.00% | N/A | N/A | 0.000 | 0.000 |
| `cashew` | 75.00% | 75.00% | 66.67% | 66.67% | 0.485 | 0.034 |
| `chewinggum` | 100.00% | 100.00% | 100.00% | 100.00% | 0.892 | 0.885 |
| `fryum` | 100.00% | 100.00% | 100.00% | 100.00% | 0.381 | 0.209 |
| `macaroni1` | 100.00% | 100.00% | 100.00% | 100.00% | 0.072 | 0.012 |
| `macaroni2` | 75.00% | 75.00% | 66.67% | 66.67% | 0.015 | 0.015 |
| `pcb1` | 75.00% | 75.00% | 66.67% | 66.67% | 0.168 | 0.298 |
| `pcb2` | 75.00% | 50.00% | 66.67% | 50.00% | 0.376 | 0.148 |
| `pcb3` | 75.00% | 75.00% | 66.67% | 66.67% | 0.429 | 0.465 |
| `pcb4` | 50.00% | 100.00% | N/A | 100.00% | 0.000 | 0.229 |
| `pipe_fryum` | 100.00% | 100.00% | 100.00% | 100.00% | 0.362 | 0.020 |

## 3. Visualizations

- Overall metrics comparison: `metrics_comparison.png`
- Per-category F1 comparison: `per_category_f1_comparison.png`
- Inference latency & format compliance: `latency_and_format_comparison.png`
- Baseline confusion matrix: `confusion_matrix_baseline.png`
- Fine-tuned confusion matrix: `confusion_matrix_finetuned.png`

## 4. Failure & Format Analysis

See [failure_analysis.md](failure_analysis.md) and [per_image_comparison.csv](per_image_comparison.csv).
