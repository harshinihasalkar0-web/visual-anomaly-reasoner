"""Reporting, CSV/JSONL exports, failure-case analysis, and matplotlib plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def _fmt_num(val: float | None, decimals: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_delta(base: float | None, fine: float | None, as_pct: bool = True) -> str:
    if base is None or fine is None:
        return "N/A"
    d = fine - base
    if as_pct:
        return f"{d * 100:+.2f} pp"
    return f"{d:+.3f}"


def _write_per_image_jsonl(path: Path, evaluated: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in evaluated:
            parsed_dict = rec["parsed"].to_dict()
            out = {
                "example_id": rec["example_id"],
                "category": rec["category"],
                "image_path": rec["image_path"],
                "gt_verdict": rec["gt_verdict"],
                "gt_defect_types": rec["gt_defect_types"],
                "gt_affected_area_pct": rec["gt_affected_area_pct"],
                "gt_bboxes": rec["gt_bboxes"],
                "verdict_correct": rec["verdict_correct"],
                "mean_iou_over_gt": rec["mean_iou_over_gt"],
                "loc_tp": rec["loc_tp"],
                "loc_fp": rec["loc_fp"],
                "loc_fn": rec["loc_fn"],
                "area_error_pct": rec["area_error_pct"],
                "latency_seconds": rec["latency_seconds"],
                **parsed_dict,
                "raw_text": rec["parsed"].raw_text,
            }
            f.write(json.dumps(out) + "\n")


def _write_side_by_side_csv(
    path: Path,
    base_eval: list[dict[str, Any]],
    fine_eval: list[dict[str, Any]],
) -> None:
    fine_by_id = {r["example_id"]: r for r in fine_eval}
    fieldnames = [
        "example_id",
        "category",
        "image_path",
        "gt_verdict",
        "gt_defect_types",
        "gt_affected_area_pct",
        "gt_bboxes",
        "base_verdict",
        "base_verdict_correct",
        "base_parse_status",
        "base_inference_ok",
        "base_defect_types",
        "base_area_pct",
        "base_bboxes",
        "base_mean_iou",
        "fine_verdict",
        "fine_verdict_correct",
        "fine_parse_status",
        "fine_inference_ok",
        "fine_defect_types",
        "fine_area_pct",
        "fine_bboxes",
        "fine_mean_iou",
        "flip_status",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in base_eval:
            fn = fine_by_id[b["example_id"]]
            bp = b["parsed"]
            fp = fn["parsed"]
            if not b["verdict_correct"] and fn["verdict_correct"]:
                flip = "fixed_by_finetuning"
            elif b["verdict_correct"] and not fn["verdict_correct"]:
                flip = "regressed_by_finetuning"
            elif b["verdict_correct"] and fn["verdict_correct"]:
                flip = "both_correct"
            else:
                flip = "both_wrong"
            writer.writerow(
                {
                    "example_id": b["example_id"],
                    "category": b["category"],
                    "image_path": b["image_path"],
                    "gt_verdict": b["gt_verdict"],
                    "gt_defect_types": "|".join(b["gt_defect_types"]),
                    "gt_affected_area_pct": b["gt_affected_area_pct"],
                    "gt_bboxes": json.dumps(b["gt_bboxes"]),
                    "base_verdict": bp.verdict,
                    "base_verdict_correct": b["verdict_correct"],
                    "base_parse_status": bp.parse_status,
                    "base_inference_ok": bp.inference_ok,
                    "base_defect_types": "|".join(bp.defect_types),
                    "base_area_pct": bp.affected_area_pct,
                    "base_bboxes": json.dumps(bp.bboxes),
                    "base_mean_iou": b["mean_iou_over_gt"],
                    "fine_verdict": fp.verdict,
                    "fine_verdict_correct": fn["verdict_correct"],
                    "fine_parse_status": fp.parse_status,
                    "fine_inference_ok": fp.inference_ok,
                    "fine_defect_types": "|".join(fp.defect_types),
                    "fine_area_pct": fp.affected_area_pct,
                    "fine_bboxes": json.dumps(fp.bboxes),
                    "fine_mean_iou": fn["mean_iou_over_gt"],
                    "flip_status": flip,
                }
            )


def _plot_single_confusion_matrix(
    cm: dict[str, Any], title: str, out_path: Path
) -> None:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Pred Normal", "Pred Anomalous"]
    gt_labels = ["GT Normal", "GT Anomalous"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=gt_labels)

    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cell_names[i][j]}\n{matrix[i, j]}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    failed_total = cm["failed_or_unparsed_anomalous"] + cm["failed_or_unparsed_normal"]
    subtitle = (
        f"Unparsed/Failed: {failed_total} "
        f"(GT Anom={cm['failed_or_unparsed_anomalous']}, GT Norm={cm['failed_or_unparsed_normal']})"
    )
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_metrics_comparison(
    base_overall: dict[str, Any],
    fine_overall: dict[str, Any],
    out_path: Path,
    title_prefix: str = "",
) -> None:
    b_cls = base_overall["classification_end_to_end"]
    f_cls = fine_overall["classification_end_to_end"]
    b_loc = base_overall["localization"]
    f_loc = fine_overall["localization"]
    b_def = base_overall["defect_type_identification"]
    f_def = fine_overall["defect_type_identification"]
    b_comp = base_overall["structured_output_compliance"]
    f_comp = fine_overall["structured_output_compliance"]

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Balanced Acc",
        "Defect Jaccard",
        "Loc F1@0.5",
        "Mean IoU",
        "Schema Compl.",
    ]
    base_vals = [
        b_cls["accuracy"] or 0.0,
        b_cls["precision"] or 0.0,
        b_cls["recall"] or 0.0,
        b_cls["f1_score"] or 0.0,
        b_cls["balanced_accuracy"] or 0.0,
        b_def["mean_jaccard_similarity"] or 0.0,
        b_loc["localization_f1"] or 0.0,
        b_loc["mean_iou_over_anomalous_images"] or 0.0,
        b_comp["full_schema_compliance_rate"] or 0.0,
    ]
    fine_vals = [
        f_cls["accuracy"] or 0.0,
        f_cls["precision"] or 0.0,
        f_cls["recall"] or 0.0,
        f_cls["f1_score"] or 0.0,
        f_cls["balanced_accuracy"] or 0.0,
        f_def["mean_jaccard_similarity"] or 0.0,
        f_loc["localization_f1"] or 0.0,
        f_loc["mean_iou_over_anomalous_images"] or 0.0,
        f_comp["full_schema_compliance_rate"] or 0.0,
    ]

    x = np.arange(len(metric_names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (Qwen/Qwen3.5-9B)", color="#6c757d")
    bars2 = ax.bar(x + width / 2, fine_vals, width, label="Fine-Tuned (LoRA)", color="#1f77b4")

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title(f"{title_prefix}Baseline vs. Fine-Tuned Overall Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=22, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_category_f1(
    base_per_cat: dict[str, Any],
    fine_per_cat: dict[str, Any],
    out_path: Path,
    title_prefix: str = "",
) -> None:
    cats = sorted(set(base_per_cat.keys()) | set(fine_per_cat.keys()))
    base_f1 = [
        ((base_per_cat.get(c, {}).get("classification_end_to_end") or {}).get("f1_score") or 0.0)
        for c in cats
    ]
    fine_f1 = [
        ((fine_per_cat.get(c, {}).get("classification_end_to_end") or {}).get("f1_score") or 0.0)
        for c in cats
    ]

    x = np.arange(len(cats))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.2))
    bars1 = ax.bar(x - width / 2, base_f1, width, label="Baseline F1", color="#8c969e")
    bars2 = ax.bar(x + width / 2, fine_f1, width, label="Fine-Tuned F1", color="#2ca02c")

    ax.set_ylim(0, 1.14)
    ax.set_ylabel("F1-Score (Anomalous = Positive)")
    ax.set_title(f"{title_prefix}Per-Category Anomaly Detection F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_latency_and_compliance(
    base_overall: dict[str, Any],
    fine_overall: dict[str, Any],
    out_path: Path,
    title_prefix: str = "",
) -> None:
    b_lat = base_overall.get("inference_latency") or {}
    f_lat = fine_overall.get("inference_latency") or {}
    b_comp = base_overall["structured_output_compliance"]
    f_comp = fine_overall["structured_output_compliance"]
    b_fail = base_overall["failures"]
    f_fail = fine_overall["failures"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))

    # Subplot 1: Inference latency stats (seconds)
    lat_labels = ["Mean", "Median", "P95"]
    b_lvals = [b_lat.get("mean_seconds") or 0.0, b_lat.get("median_seconds") or 0.0, b_lat.get("p95_seconds") or 0.0]
    f_lvals = [f_lat.get("mean_seconds") or 0.0, f_lat.get("median_seconds") or 0.0, f_lat.get("p95_seconds") or 0.0]
    x1 = np.arange(len(lat_labels))
    w = 0.36
    lb1 = ax1.bar(x1 - w / 2, b_lvals, w, label="Baseline", color="#6c757d")
    lb2 = ax1.bar(x1 + w / 2, f_lvals, w, label="Fine-Tuned (LoRA)", color="#1f77b4")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lat_labels)
    ax1.set_ylabel("Seconds / Image")
    ax1.set_title(f"{title_prefix}Inference Latency Distribution")
    max_lat = max(b_lvals + f_lvals + [1.0])
    ax1.set_ylim(0, max_lat * 1.18)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (lb1, lb2):
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.2f}s", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    # Subplot 2: Format compliance & invalid predictions (%)
    b_n = max(1, b_fail["total_examples"])
    f_n = max(1, f_fail["total_examples"])
    b_parsed_ok = (b_n - b_fail["total_failed_or_unparsed"]) / b_n * 100.0
    f_parsed_ok = (f_n - f_fail["total_failed_or_unparsed"]) / f_n * 100.0
    b_comp_pct = (b_comp["full_schema_compliance_rate"] or 0.0) * 100.0
    f_comp_pct = (f_comp["full_schema_compliance_rate"] or 0.0) * 100.0
    b_inv_pct = (b_fail["total_failed_or_unparsed"] / b_n) * 100.0
    f_inv_pct = (f_fail["total_failed_or_unparsed"] / f_n) * 100.0

    comp_labels = ["Verdict Extracted", "Full Schema Valid", "Failed / Unparsed"]
    x2 = np.arange(len(comp_labels))
    cb1 = ax2.bar(x2 - w / 2, [b_parsed_ok, b_comp_pct, b_inv_pct], w, label="Baseline", color="#6c757d")
    cb2 = ax2.bar(x2 + w / 2, [f_parsed_ok, f_comp_pct, f_inv_pct], w, label="Fine-Tuned (LoRA)", color="#2ca02c")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_labels, rotation=15, ha="right")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title(f"{title_prefix}Format Compliance & Invalid Predictions")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (cb1, cb2):
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_comparison_table_md(
    base_overall: dict[str, Any], fine_overall: dict[str, Any]
) -> str:
    b_cls = base_overall["classification_end_to_end"]
    f_cls = fine_overall["classification_end_to_end"]
    b_fail = base_overall["failures"]
    f_fail = fine_overall["failures"]
    b_def = base_overall["defect_type_identification"]
    f_def = fine_overall["defect_type_identification"]
    b_loc = base_overall["localization"]
    f_loc = fine_overall["localization"]
    b_area = base_overall["affected_area_error"]
    f_area = fine_overall["affected_area_error"]
    b_comp = base_overall["structured_output_compliance"]
    f_comp = fine_overall["structured_output_compliance"]
    b_lat = base_overall.get("inference_latency") or {}
    f_lat = fine_overall.get("inference_latency") or {}

    rows = [
        ("Evaluated Examples", str(b_cls["total_examples"]), str(f_cls["total_examples"]), "0"),
        ("Accuracy (end-to-end)", _fmt_pct(b_cls["accuracy"]), _fmt_pct(f_cls["accuracy"]), _fmt_delta(b_cls["accuracy"], f_cls["accuracy"], True)),
        ("Precision (Anomalous)", _fmt_pct(b_cls["precision"]), _fmt_pct(f_cls["precision"]), _fmt_delta(b_cls["precision"], f_cls["precision"], True)),
        ("Recall (Anomalous)", _fmt_pct(b_cls["recall"]), _fmt_pct(f_cls["recall"]), _fmt_delta(b_cls["recall"], f_cls["recall"], True)),
        ("F1-Score (Anomalous)", _fmt_pct(b_cls["f1_score"]), _fmt_pct(f_cls["f1_score"]), _fmt_delta(b_cls["f1_score"], f_cls["f1_score"], True)),
        ("Balanced Accuracy", _fmt_pct(b_cls["balanced_accuracy"]), _fmt_pct(f_cls["balanced_accuracy"]), _fmt_delta(b_cls["balanced_accuracy"], f_cls["balanced_accuracy"], True)),
        ("Defect-Type Exact Match", _fmt_pct(b_def["exact_match_accuracy"]), _fmt_pct(f_def["exact_match_accuracy"]), _fmt_delta(b_def["exact_match_accuracy"], f_def["exact_match_accuracy"], True)),
        ("Defect-Type Mean Jaccard", _fmt_num(b_def["mean_jaccard_similarity"]), _fmt_num(f_def["mean_jaccard_similarity"]), _fmt_delta(b_def["mean_jaccard_similarity"], f_def["mean_jaccard_similarity"], False)),
        ("Localization Precision @ IoU>=0.5", _fmt_pct(b_loc["localization_precision"]), _fmt_pct(f_loc["localization_precision"]), _fmt_delta(b_loc["localization_precision"], f_loc["localization_precision"], True)),
        ("Localization Recall @ IoU>=0.5", _fmt_pct(b_loc["localization_recall"]), _fmt_pct(f_loc["localization_recall"]), _fmt_delta(b_loc["localization_recall"], f_loc["localization_recall"], True)),
        ("Mean IoU (all GT anomalous images)", _fmt_num(b_loc["mean_iou_over_anomalous_images"]), _fmt_num(f_loc["mean_iou_over_anomalous_images"]), _fmt_delta(b_loc["mean_iou_over_anomalous_images"], f_loc["mean_iou_over_anomalous_images"], False)),
        ("Invalid Bounding Boxes", str(b_loc["pred_invalid_boxes_total"]), str(f_loc["pred_invalid_boxes_total"]), f"{f_loc['pred_invalid_boxes_total'] - b_loc['pred_invalid_boxes_total']:+d}"),
        ("Affected Area MAE (pct points)", _fmt_num(b_area["mae_pct_points"]), _fmt_num(f_area["mae_pct_points"]), _fmt_delta(b_area["mae_pct_points"], f_area["mae_pct_points"], False)),
        ("Affected Area RMSE (pct points)", _fmt_num(b_area["rmse_pct_points"]), _fmt_num(f_area["rmse_pct_points"]), _fmt_delta(b_area["rmse_pct_points"], f_area["rmse_pct_points"], False)),
        ("Structured Schema Compliance", _fmt_pct(b_comp["full_schema_compliance_rate"]), _fmt_pct(f_comp["full_schema_compliance_rate"]), _fmt_delta(b_comp["full_schema_compliance_rate"], f_comp["full_schema_compliance_rate"], True)),
        ("Mean Inference Latency (s)", _fmt_num(b_lat.get("mean_seconds"), 2), _fmt_num(f_lat.get("mean_seconds"), 2), _fmt_delta(b_lat.get("mean_seconds"), f_lat.get("mean_seconds"), False)),
        ("Median Inference Latency (s)", _fmt_num(b_lat.get("median_seconds"), 2), _fmt_num(f_lat.get("median_seconds"), 2), _fmt_delta(b_lat.get("median_seconds"), f_lat.get("median_seconds"), False)),
        ("P95 Inference Latency (s)", _fmt_num(b_lat.get("p95_seconds"), 2), _fmt_num(f_lat.get("p95_seconds"), 2), _fmt_delta(b_lat.get("p95_seconds"), f_lat.get("p95_seconds"), False)),
        ("Inference Failures", str(b_fail["inference_failures"]), str(f_fail["inference_failures"]), f"{f_fail['inference_failures'] - b_fail['inference_failures']:+d}"),
        ("Verdict Parse Failures", str(b_fail["verdict_parse_failures"]), str(f_fail["verdict_parse_failures"]), f"{f_fail['verdict_parse_failures'] - b_fail['verdict_parse_failures']:+d}"),
    ]

    lines = [
        "| Metric | Baseline (`Qwen/Qwen3.5-9B`) | Fine-Tuned (LoRA) | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, b_s, f_s, d_s in rows:
        lines.append(f"| {name} | {b_s} | {f_s} | {d_s} |")
    return "\n".join(lines)


def _write_failure_analysis(
    path: Path,
    base_eval: list[dict[str, Any]],
    fine_eval: list[dict[str, Any]],
    banner: str,
    base_summary: dict[str, Any] | None = None,
    fine_summary: dict[str, Any] | None = None,
) -> None:
    fine_by_id = {r["example_id"]: r for r in fine_eval}
    fixed = []
    regressed = []
    base_parse_or_inf_fail = []
    fine_fp = []
    fine_fn = []
    fine_parse_or_inf_fail = []
    worst_iou = []

    for b in base_eval:
        fn = fine_by_id[b["example_id"]]
        if not b["verdict_correct"] and fn["verdict_correct"]:
            fixed.append((b, fn))
        elif b["verdict_correct"] and not fn["verdict_correct"]:
            regressed.append((b, fn))

        bp = b["parsed"]
        if not bp.inference_ok or bp.verdict is None or bp.invalid_bboxes:
            base_parse_or_inf_fail.append(b)

        fp = fn["parsed"]
        if not fp.inference_ok or fp.verdict is None:
            fine_parse_or_inf_fail.append(fn)
        elif fn["gt_verdict"] == "Normal" and fp.verdict == "Anomalous":
            fine_fp.append(fn)
        elif fn["gt_verdict"] == "Anomalous" and fp.verdict == "Normal":
            fine_fn.append(fn)

        if fn["gt_verdict"] == "Anomalous" and fn["mean_iou_over_gt"] is not None:
            worst_iou.append(fn)

    worst_iou.sort(key=lambda r: r["mean_iou_over_gt"])

    b_ov = (base_summary or {}).get("overall") or {}
    f_ov = (fine_summary or {}).get("overall") or {}
    b_comp = b_ov.get("structured_output_compliance") or {}
    f_comp = f_ov.get("structured_output_compliance") or {}

    lines = ["# Failure-Case Analysis", ""]
    if banner:
        lines.extend([banner, ""])
    lines.extend(
        [
            f"- **Fixed by fine-tuning (Baseline wrong -> Fine-Tuned right):** `{len(fixed)}`",
            f"- **Regressed by fine-tuning (Baseline right -> Fine-Tuned wrong):** `{len(regressed)}`",
            f"- **Fine-tuned False Positives:** `{len(fine_fp)}`",
            f"- **Fine-tuned False Negatives:** `{len(fine_fn)}`",
            f"- **Fine-tuned Parse/Inference Failures:** `{len(fine_parse_or_inf_fail)}`",
            f"- **Baseline Parse/Inference/BBox Failures:** `{len(base_parse_or_inf_fail)}`",
            f"- **Baseline Response Formats:** `{b_comp.get('response_format_counts', {})}` | **Parse Statuses:** `{b_comp.get('parse_status_counts', {})}`",
            f"- **Fine-Tuned Response Formats:** `{f_comp.get('response_format_counts', {})}` | **Parse Statuses:** `{f_comp.get('parse_status_counts', {})}`",
            "",
            "## Baseline Invalid / Unparsed / Partial Outputs (Sample up to 10)",
            "",
        ]
    )

    if not base_parse_or_inf_fail:
        lines.append("No baseline invalid/unparsed predictions observed.")
    else:
        for r in base_parse_or_inf_fail[:10]:
            p = r["parsed"]
            lines.append(
                f"- **`{r['example_id']}` (`{r['category']}`):** format=`{p.response_format}` | status=`{p.parse_status}` | verdict=`{p.verdict}` | invalid_bboxes=`{len(p.invalid_bboxes)}` | errors=`{p.errors}`"
            )

    lines.extend(
        [
            "",
            "## Top Fine-Tuned Failure Cases (False Negatives, False Positives, Parse/Inference Failures)",
            "",
        ]
    )

    sample_failures = (fine_parse_or_inf_fail[:5] + fine_fn[:5] + fine_fp[:5])
    if not sample_failures:
        lines.append("No fine-tuned verdict/parse/inference failures observed.")
    else:
        for r in sample_failures:
            p = r["parsed"]
            lines.extend(
                [
                    f"- **`{r['example_id']}` (`{r['category']}`):** GT=`{r['gt_verdict']}` | Pred=`{p.verdict}` | status=`{p.parse_status}` | errors=`{p.errors}` | image=`{r['image_path']}`"
                ]
            )

    lines.extend(["", "## Worst Fine-Tuned Localization IoU Cases (Anomalous GT)", ""])
    for r in worst_iou[:5]:
        p = r["parsed"]
        lines.append(
            f"- **`{r['example_id']}` (`{r['category']}`):** mean_IoU=`{r['mean_iou_over_gt']:.3f}` | GT boxes=`{r['gt_bboxes']}` | Pred boxes=`{p.bboxes}` | GT defects=`{r['gt_defect_types']}` | Pred defects=`{p.defect_types}`"
        )

    lines.extend(["", "## Cases Fixed by Fine-Tuning (Sample up to 10)", ""])
    for b, fn in fixed[:10]:
        lines.append(
            f"- **`{fn['example_id']}` (`{fn['category']}`):** GT=`{fn['gt_verdict']}` | Baseline=`{b['parsed'].verdict}` (`{b['parsed'].parse_status}`) -> Fine-Tuned=`{fn['parsed'].verdict}`"
        )

    lines.extend(["", "## Regressions Introduced by Fine-Tuning (All)", ""])
    if not regressed:
        lines.append("None.")
    else:
        for b, fn in regressed[:15]:
            lines.append(
                f"- **`{fn['example_id']}` (`{fn['category']}`):** GT=`{fn['gt_verdict']}` | Baseline=`{b['parsed'].verdict}` -> Fine-Tuned=`{fn['parsed'].verdict}` (`{fn['parsed'].parse_status}`)"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def generate_all_reports(
    *,
    output_dir: Path,
    dataset_label: str,
    baseline_summary: dict[str, Any],
    baseline_evaluated: list[dict[str, Any]],
    finetuned_summary: dict[str, Any],
    finetuned_evaluated: list[dict[str, Any]],
    is_synthetic: bool = False,
) -> dict[str, str]:
    """Write all evaluation JSON/CSV/JSONL/Markdown/PNG artifacts into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    banner = (
        "> **[SYNTHETIC UNIT-TEST OUTPUT — NOT REAL MODEL PERFORMANCE]** "
        "Generated solely from synthetic test fixtures to verify parsing, metrics, and reporting."
        if is_synthetic
        else ""
    )
    title_prefix = "[SYNTHETIC TEST] " if is_synthetic else ""

    base_jsonl = output_dir / "baseline_per_image.jsonl"
    fine_jsonl = output_dir / "finetuned_per_image.jsonl"
    comp_csv = output_dir / "per_image_comparison.csv"
    metrics_json = output_dir / "metrics_summary.json"
    comp_table_md = output_dir / "comparison_table.md"
    cm_base_png = output_dir / "confusion_matrix_baseline.png"
    cm_fine_png = output_dir / "confusion_matrix_finetuned.png"
    metrics_png = output_dir / "metrics_comparison.png"
    per_cat_png = output_dir / "per_category_f1_comparison.png"
    latency_comp_png = output_dir / "latency_and_format_comparison.png"
    failure_md = output_dir / "failure_analysis.md"
    report_md = output_dir / "evaluation_report.md"

    _write_per_image_jsonl(base_jsonl, baseline_evaluated)
    _write_per_image_jsonl(fine_jsonl, finetuned_evaluated)
    _write_side_by_side_csv(comp_csv, baseline_evaluated, finetuned_evaluated)

    summary_payload = {
        "is_synthetic_test": is_synthetic,
        "dataset_label": dataset_label,
        "baseline": baseline_summary,
        "finetuned": finetuned_summary,
    }
    metrics_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    table_md_str = _build_comparison_table_md(baseline_summary["overall"], finetuned_summary["overall"])
    comp_table_md.write_text((f"{banner}\n\n{table_md_str}" if banner else table_md_str), encoding="utf-8")

    _plot_single_confusion_matrix(
        baseline_summary["overall"]["classification_end_to_end"]["confusion_matrix"],
        f"{title_prefix}Baseline (Qwen/Qwen3.5-9B)",
        cm_base_png,
    )
    _plot_single_confusion_matrix(
        finetuned_summary["overall"]["classification_end_to_end"]["confusion_matrix"],
        f"{title_prefix}Fine-Tuned (LoRA)",
        cm_fine_png,
    )
    _plot_metrics_comparison(
        baseline_summary["overall"],
        finetuned_summary["overall"],
        metrics_png,
        title_prefix=title_prefix,
    )
    _plot_per_category_f1(
        baseline_summary["per_category"],
        finetuned_summary["per_category"],
        per_cat_png,
        title_prefix=title_prefix,
    )
    _plot_latency_and_compliance(
        baseline_summary["overall"],
        finetuned_summary["overall"],
        latency_comp_png,
        title_prefix=title_prefix,
    )
    _write_failure_analysis(
        failure_md,
        baseline_evaluated,
        finetuned_evaluated,
        banner,
        base_summary=baseline_summary,
        fine_summary=finetuned_summary,
    )

    # Per-category table
    all_cats = sorted(set(baseline_summary["per_category"].keys()) | set(finetuned_summary["per_category"].keys()))
    cat_lines = [
        "| Category | Base Acc | Fine Acc | Base F1 | Fine F1 | Base Mean IoU | Fine Mean IoU |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in all_cats:
        bc = baseline_summary["per_category"].get(cat, {})
        fc = finetuned_summary["per_category"].get(cat, {})
        cat_lines.append(
            f"| `{cat}` | {_fmt_pct((bc.get('classification_end_to_end') or {}).get('accuracy'))} | "
            f"{_fmt_pct((fc.get('classification_end_to_end') or {}).get('accuracy'))} | "
            f"{_fmt_pct((bc.get('classification_end_to_end') or {}).get('f1_score'))} | "
            f"{_fmt_pct((fc.get('classification_end_to_end') or {}).get('f1_score'))} | "
            f"{_fmt_num((bc.get('localization') or {}).get('mean_iou_over_anomalous_images'))} | "
            f"{_fmt_num((fc.get('localization') or {}).get('mean_iou_over_anomalous_images'))} |"
        )

    subset_info = baseline_summary.get("subset_info") or {}
    subset_line = (
        f"**Subset Coverage:** `{subset_info.get('evaluated_examples')} / {subset_info.get('total_ground_truth_available')}` examples matched by `example_id`  "
        if subset_info
        else ""
    )

    report_lines = [
        f"# {title_prefix}Visual Anomaly Reasoner Evaluation Report",
        "",
        f"**Dataset Split:** `{dataset_label}`  ",
        "**Positive Class:** `Anomalous`  ",
    ]
    if subset_line:
        report_lines.append(subset_line)
    report_lines.append("")
    if banner:
        report_lines.extend([banner, ""])
    report_lines.extend(
        [
            "## 1. Baseline vs. Fine-Tuned Summary",
            "",
            table_md_str,
            "",
            "## 2. Per-Category Breakdown",
            "",
            "\n".join(cat_lines),
            "",
            "## 3. Visualizations",
            "",
            f"- Overall metrics comparison: `{metrics_png.name}`",
            f"- Per-category F1 comparison: `{per_cat_png.name}`",
            f"- Inference latency & format compliance: `{latency_comp_png.name}`",
            f"- Baseline confusion matrix: `{cm_base_png.name}`",
            f"- Fine-tuned confusion matrix: `{cm_fine_png.name}`",
            "",
            "## 4. Failure & Format Analysis",
            "",
            f"See [{failure_md.name}]({failure_md.name}) and [{comp_csv.name}]({comp_csv.name}).",
            "",
        ]
    )
    report_md.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "baseline_per_image_jsonl": str(base_jsonl),
        "finetuned_per_image_jsonl": str(fine_jsonl),
        "per_image_comparison_csv": str(comp_csv),
        "metrics_summary_json": str(metrics_json),
        "comparison_table_md": str(comp_table_md),
        "confusion_matrix_baseline_png": str(cm_base_png),
        "confusion_matrix_finetuned_png": str(cm_fine_png),
        "metrics_comparison_png": str(metrics_png),
        "per_category_f1_comparison_png": str(per_cat_png),
        "latency_and_format_comparison_png": str(latency_comp_png),
        "failure_analysis_md": str(failure_md),
        "evaluation_report_md": str(report_md),
    }
