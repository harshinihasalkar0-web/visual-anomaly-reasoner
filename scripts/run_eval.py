"""CLI entrypoint for Baseline vs. Fine-Tuned Visual Anomaly Reasoner evaluation.

Modes:
  --mode synthetic-demo : Runs full pipeline on clearly labelled synthetic fixtures
                          into outputs/eval_synthetic_test/ (0 credits, local only).
  --mode score          : Scores existing baseline + finetuned prediction JSONL files
                          against visa_validation.parquet or official_test split.
  --mode infer          : Runs GPU inference (requires --confirm-inference). Intended
                          for approved Colab L4 / Kaggle T4x2 execution only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.data_loader import load_official_test_split, load_validation_parquet  # noqa: E402
from eval_pipeline.inference import DEFAULT_BASE_MODEL, run_hf_inference  # noqa: E402
from eval_pipeline.metrics import evaluate_predictions  # noqa: E402
from eval_pipeline.reporting import generate_all_reports  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_synthetic_fixtures(
    ground_truth: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate clearly synthetic baseline/finetuned outputs on real validation GT schema.

    Used strictly for software verification / unit-testing of parsing, metrics, and plots.
    """
    base_preds: list[dict[str, Any]] = []
    fine_preds: list[dict[str, Any]] = []

    for idx, gt in enumerate(ground_truth):
        ex_id = gt["example_id"]
        cat = gt["category"]
        comp = gt["completion"]
        is_anom = "Verdict: Anomalous" in comp

        # Synthetic baseline: misses some anomalies, produces 2 malformed/inference errors, shifts boxes
        if idx == 0:
            raw_b = "I think this looks fine overall, maybe a small mark."  # malformed output
            b_ok, b_err = True, None
        elif idx == 1:
            raw_b = ""
            b_ok, b_err = False, "SYNTHETIC_TIMEOUT_TEST"
        elif is_anom and idx % 3 == 0:
            # False negative
            raw_b = (
                f"Verdict: Normal\nObject Category: {cat}\nDefect Types: None\n"
                "Affected Area: 0.00%\nDefect Regions: None\n"
                "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): []\n"
                f"Summary: Synthetic baseline false negative on {cat}."
            )
            b_ok, b_err = True, None
        elif not is_anom and idx % 5 == 0:
            # False positive with out-of-range coordinate test case
            raw_b = (
                f"Verdict: Anomalous\nObject Category: {cat}\nDefect Types: scratch\n"
                "Affected Area: 1.50%\nDefect Regions: center\n"
                "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[100, 100, 250, 250]]\n"
                f"Summary: Synthetic baseline false positive on {cat}."
            )
            b_ok, b_err = True, None
        else:
            raw_b = comp
            b_ok, b_err = True, None

        base_preds.append(
            {
                "example_id": ex_id,
                "inference_ok": b_ok,
                "inference_error": b_err,
                "latency_seconds": 1.2,
                "raw_output": raw_b,
            }
        )

        # Synthetic fine-tuned: mostly accurate with 1 intentional FN to exercise failure analysis
        if idx == 7 and is_anom:
            raw_f = (
                f"Verdict: Normal\nObject Category: {cat}\nDefect Types: None\n"
                "Affected Area: 0.00%\nDefect Regions: None\n"
                "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): []\n"
                f"Summary: Synthetic fine-tuned FN test case on {cat}."
            )
        else:
            raw_f = comp

        fine_preds.append(
            {
                "example_id": ex_id,
                "inference_ok": True,
                "inference_error": None,
                "latency_seconds": 1.1,
                "raw_output": raw_f,
            }
        )

    return base_preds, fine_preds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visual Anomaly Reasoner evaluation pipeline.")
    parser.add_argument(
        "--mode",
        choices=("synthetic-demo", "score", "infer"),
        required=True,
    )
    parser.add_argument(
        "--split",
        choices=("validation", "official_test"),
        default="validation",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval_validation"))

    # --mode score arguments
    parser.add_argument("--baseline-jsonl", type=Path, default=None)
    parser.add_argument("--finetuned-jsonl", type=Path, default=None)

    # --mode infer arguments
    parser.add_argument("--model-role", choices=("baseline", "customized"), default="baseline")
    parser.add_argument("--base-model-id", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16", "4bit"), default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--pred-output-jsonl", type=Path, default=None)
    parser.add_argument("--confirm-inference", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.mode == "synthetic-demo":
        _, ground_truth = load_validation_parquet(decode_images=False)
        base_preds, fine_preds = build_synthetic_fixtures(ground_truth)
        base_sum, base_eval = evaluate_predictions(
            ground_truth, base_preds, iou_threshold=args.iou_threshold
        )
        fine_sum, fine_eval = evaluate_predictions(
            ground_truth, fine_preds, iou_threshold=args.iou_threshold
        )
        out_dir = Path("outputs/eval_synthetic_test")
        artifacts = generate_all_reports(
            output_dir=out_dir,
            dataset_label="SYNTHETIC_DEMO_OVER_VISA_VALIDATION_120",
            baseline_summary=base_sum,
            baseline_evaluated=base_eval,
            finetuned_summary=fine_sum,
            finetuned_evaluated=fine_eval,
            is_synthetic=True,
        )
        print("Synthetic demo artifacts generated:", json.dumps(artifacts, indent=2))
        return 0

    if args.mode == "score":
        if args.baseline_jsonl is None or args.finetuned_jsonl is None:
            raise ValueError("--baseline-jsonl and --finetuned-jsonl are required in score mode")
        if args.split == "validation":
            _, ground_truth = load_validation_parquet(decode_images=False)
            label = "visa_validation.parquet (120 rows)"
        else:
            _, ground_truth = load_official_test_split(decode_images=False)
            label = "2cls_highshot.csv official test split (4,328 rows)"

        base_preds = _load_jsonl(args.baseline_jsonl)
        fine_preds = _load_jsonl(args.finetuned_jsonl)
        base_sum, base_eval = evaluate_predictions(
            ground_truth, base_preds, iou_threshold=args.iou_threshold
        )
        fine_sum, fine_eval = evaluate_predictions(
            ground_truth, fine_preds, iou_threshold=args.iou_threshold
        )
        artifacts = generate_all_reports(
            output_dir=args.output_dir,
            dataset_label=label,
            baseline_summary=base_sum,
            baseline_evaluated=base_eval,
            finetuned_summary=fine_sum,
            finetuned_evaluated=fine_eval,
            is_synthetic=False,
        )
        print("Evaluation artifacts generated:", json.dumps(artifacts, indent=2))
        return 0

    if args.mode == "infer":
        if args.pred_output_jsonl is None:
            raise ValueError("--pred-output-jsonl is required in infer mode")
        if args.split == "validation":
            inputs, _ = load_validation_parquet(decode_images=True)
        else:
            inputs, _ = load_official_test_split(decode_images=True)

        out_path = run_hf_inference(
            inputs=inputs,
            output_jsonl=args.pred_output_jsonl,
            model_role=args.model_role,
            base_model_id=args.base_model_id,
            adapter_dir=args.adapter_dir,
            precision=args.precision,
            max_new_tokens=args.max_new_tokens,
            confirm_inference=args.confirm_inference,
        )
        print(f"Inference predictions saved to: {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
