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