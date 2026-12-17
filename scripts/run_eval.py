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
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.data_loader import VAL_PARQUET_DEFAULT, load_official_test_split, load_validation_parquet  # noqa: E402
from eval_pipeline.inference import DEFAULT_BASE_MODEL, run_hf_inference  # noqa: E402
from eval_pipeline.metrics import evaluate_predictions  # noqa: E402
from eval_pipeline.reporting import generate_all_reports  # noqa: E402


def _safe_extract_prediction_zip(
    zip_path: Path,
    extract_dir: Path,
    *,
    baseline_hint: str | None = None,
    finetuned_hint: str | None = None,
) -> tuple[Path, Path]:
    """Safely extract evaluation_results.zip and locate baseline + fine-tuned prediction JSONLs."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Evaluation zip archive not found: {zip_path}")

    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive entry path in {zip_path}: {info.filename!r}")
            dest = (extract_dir / rel).resolve()
            if root_resolved not in dest.parents and dest != root_resolved:
                raise ValueError(f"Path traversal blocked in {zip_path}: {info.filename!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                dst.write(src.read())
            extracted_files.append(dest)

    jsonl_files = [p for p in extracted_files if p.suffix.lower() in (".jsonl", ".json")]
    base_candidates = sorted(
        [p for p in jsonl_files if "baseline" in p.name.lower() and (not baseline_hint or baseline_hint.lower() in p.name.lower())],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    fine_candidates = sorted(
        [
            p
            for p in jsonl_files
            if ("finetuned" in p.name.lower() or "customized" in p.name.lower() or "lora" in p.name.lower())
            and (not finetuned_hint or finetuned_hint.lower() in p.name.lower())
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not base_candidates or not fine_candidates:
        raise FileNotFoundError(
            f"Could not locate both baseline and finetuned prediction files in {zip_path}. "
            f"Found JSON/JSONL files: {[str(p.name) for p in jsonl_files]}"
        )
    return base_candidates[0], fine_candidates[0]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected list of prediction objects in {path}")
        return data
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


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
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional evaluation_results.zip archive containing baseline + finetuned JSONLs.")
    parser.add_argument("--baseline-jsonl", type=Path, default=None)
    parser.add_argument("--finetuned-jsonl", type=Path, default=None)
    parser.add_argument(
        "--val-parquet",
        type=Path,
        default=VAL_PARQUET_DEFAULT,
        help="Path to validation Parquet file (default: outputs/visa_validation.parquet).",
    )
    parser.add_argument(
        "--require-full-split",
        action="store_true",
        help="Require predictions for every row in the split (disable automatic 48-image subset alignment).",
    )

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
        baseline_jsonl = args.baseline_jsonl
        finetuned_jsonl = args.finetuned_jsonl
        if args.zip_path is not None:
            baseline_jsonl, finetuned_jsonl = _safe_extract_prediction_zip(
                args.zip_path, args.output_dir / "extracted_predictions"
            )
            print(f"Extracted predictions from {args.zip_path}: baseline={baseline_jsonl}, finetuned={finetuned_jsonl}")

        if baseline_jsonl is None or finetuned_jsonl is None:
            raise ValueError("--baseline-jsonl and --finetuned-jsonl (or --zip-path) are required in score mode")
        if args.split == "validation":
            _, ground_truth = load_validation_parquet(parquet_path=args.val_parquet, decode_images=False)
            label = f"{args.val_parquet.name} ({len(ground_truth)} rows)"
        else:
            _, ground_truth = load_official_test_split(decode_images=False)
            label = "2cls_highshot.csv official test split (4,328 rows)"

        base_preds = _load_jsonl(baseline_jsonl)
        fine_preds = _load_jsonl(finetuned_jsonl)

        gt_ids = {str(g["example_id"]) for g in ground_truth}
        gt_by_path = {
            str(g.get("image_path", "")).replace("\\", "/").strip(): str(g["example_id"])
            for g in ground_truth
        }

        def _matched_gt_ids(preds: list[dict[str, Any]]) -> set[str]:
            found: set[str] = set()
            for r in preds:
                ex = str(r.get("example_id")) if r.get("example_id") is not None else None
                if ex and ex in gt_ids:
                    found.add(ex)
                else:
                    ip = str(r.get("image_path", "")).replace("\\", "/").strip()
                    if ip in gt_by_path:
                        found.add(gt_by_path[ip])
            return found

        base_matched = _matched_gt_ids(base_preds)
        fine_matched = _matched_gt_ids(fine_preds)
        aligned_ids = base_matched | fine_matched
        allow_subset = not args.require_full_split
        target_ids = None if (args.require_full_split or not aligned_ids or len(aligned_ids) == len(ground_truth)) else aligned_ids
        if target_ids is not None:
            print(
                f"Scoring matched subset of {len(target_ids)} / {len(ground_truth)} examples "
                f"(baseline matched={len(base_matched)}, finetuned matched={len(fine_matched)})."
            )

        base_sum, base_eval = evaluate_predictions(
            ground_truth,
            base_preds,
            iou_threshold=args.iou_threshold,
            allow_subset=allow_subset,
            target_example_ids=target_ids,
        )
        fine_sum, fine_eval = evaluate_predictions(
            ground_truth,
            fine_preds,
            iou_threshold=args.iou_threshold,
            allow_subset=allow_subset,
            target_example_ids=target_ids,
        )
        eval_label = (
            f"{label} — {len(target_ids)}-image matched subset"
            if target_ids is not None
            else label
        )
        artifacts = generate_all_reports(
            output_dir=args.output_dir,
            dataset_label=eval_label,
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
            inputs, _ = load_validation_parquet(parquet_path=args.val_parquet, decode_images=True)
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
