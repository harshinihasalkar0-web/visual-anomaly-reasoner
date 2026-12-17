"""Evaluation metrics and optimal 1-to-1 bounding box matching for Visual Anomaly Reasoner.

Treats `Anomalous` as the positive class (1) and `Normal` as the negative class (0).
Explicitly tracks and reports inference failures and parsing failures rather than
silently dropping failed predictions.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .parser import EXPECTED_FIELDS, ParsedPrediction, parse_prediction


def compute_box_iou(box_a: list[int] | list[float], box_b: list[int] | list[float]) -> float:
    """Compute Intersection-over-Union for two [xmin, ymin, xmax, ymax] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, float(ix2 - ix1))
    ih = max(0.0, float(iy2 - iy1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(ax2 - ax1)) * max(0.0, float(ay2 - ay1))
    area_b = max(0.0, float(bx2 - bx1)) * max(0.0, float(by2 - by1))
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def _hungarian_max_weight(weights: np.ndarray) -> list[tuple[int, int]]:
    """Exact Kuhn-Munkres (Hungarian) maximum-weight assignment for a rectangular matrix.

    Pure NumPy/Python implementation (O(N^3)) so scipy is not required.
    Returns list of (row_idx, col_idx) pairs.
    """
    n_rows, n_cols = weights.shape
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    mat = weights.astype(np.float64, copy=True)
    if n_rows > n_cols:
        mat = mat.T
        n_rows, n_cols = mat.shape
        transposed = True

    # Convert maximization to minimization: cost = max_val - mat
    max_val = float(mat.max()) if mat.size else 0.0
    cost = max_val - mat

    # Classic 1-indexed O(n^2 * m) shortest augmenting path Hungarian algorithm
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(row_cost[j - 1]) - float(u[i0]) - float(v[j])
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r_idx = int(p[j]) - 1
            c_idx = j - 1
            pairs.append((c_idx, r_idx) if transposed else (r_idx, c_idx))
    return pairs


def match_boxes_one_to_one(
    gt_boxes: list[list[int]],
    pred_boxes: list[list[int]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Perform optimal 1-to-1 bipartite matching between GT and predicted boxes."""
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    if n_gt == 0 or n_pred == 0:
        return {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "tp": 0,
            "fp": n_pred,
            "fn": n_gt,
            "all_matched_ious": [],
            "tp_matched_ious": [],
            "mean_iou_over_gt": 0.0 if n_gt > 0 else None,
        }

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, gb in enumerate(gt_boxes):
        for j, pb in enumerate(pred_boxes):
            iou_mat[i, j] = compute_box_iou(gb, pb)

    # First compute optimal 1-to-1 IoU matching (for continuous IoU reporting)
    assignment = _hungarian_max_weight(iou_mat)
    all_matched_ious = [float(iou_mat[i, j]) for i, j in assignment if iou_mat[i, j] > 0.0]

    # For thresholded localization P/R, zero out pairs below iou_threshold before assignment
    thresh_mat = np.where(iou_mat >= iou_threshold, iou_mat, 0.0)
    thresh_assignment = _hungarian_max_weight(thresh_mat)
    tp_ious = [float(iou_mat[i, j]) for i, j in thresh_assignment if iou_mat[i, j] >= iou_threshold]

    tp = len(tp_ious)
    fp = n_pred - tp
    fn = n_gt - tp

    # Sum of best 1-to-1 IoUs divided by n_gt (unmatched GT boxes contribute 0.0)
    matched_sum = sum(float(iou_mat[i, j]) for i, j in assignment)
    mean_iou_over_gt = matched_sum / n_gt

    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "all_matched_ious": all_matched_ious,
        "tp_matched_ious": tp_ious,
        "mean_iou_over_gt": mean_iou_over_gt,
    }


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return float(num / den)


def _compute_classification_from_counts(
    tp: int, fp: int, tn: int, fn: int, failed_pos: int, failed_neg: int
) -> dict[str, Any]:
    total_gt_pos = tp + fn + failed_pos
    total_gt_neg = tn + fp + failed_neg
    total = total_gt_pos + total_gt_neg

    accuracy = _safe_div(tp + tn, total)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, total_gt_pos)
    specificity = _safe_div(tn, total_gt_neg)

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if (total_gt_pos > 0 and (tp + fp) > 0) else None

    if recall is not None and specificity is not None:
        balanced_acc = 0.5 * (recall + specificity)
    else:
        balanced_acc = None

    return {
        "confusion_matrix": {
            "positive_class": "Anomalous",
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "failed_or_unparsed_anomalous": failed_pos,
            "failed_or_unparsed_normal": failed_neg,
        },
        "total_examples": total,
        "total_gt_anomalous": total_gt_pos,
        "total_gt_normal": total_gt_neg,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
    }


def compute_subset_metrics(
    evaluated_records: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute all metrics over a list of evaluated per-image records."""
    n = len(evaluated_records)
    if n == 0:
        return {"total_examples": 0}

    tp = fp = tn = fn = failed_pos = failed_neg = 0
    valid_tp = valid_fp = valid_tn = valid_fn = 0

    inference_failures = 0
    verdict_parse_failures = 0
    structured_compliant_count = 0
    field_present_counts: Counter[str] = Counter()
    parse_status_counts: Counter[str] = Counter()
    response_format_counts: Counter[str] = Counter()
    latencies: list[float] = []

    total_pred_valid_boxes = 0
    total_pred_invalid_boxes = 0

    # Localization accumulators (on GT Anomalous rows)
    loc_tp = loc_fp = loc_fn = 0
    per_image_gt_ious: list[float] = []
    matched_tp_ious: list[float] = []
    # Also track FP boxes predicted on Normal images
    normal_fp_boxes = 0

    # Defect-type identification (on GT Anomalous rows)
    defect_exact_matches = 0
    defect_any_hits = 0
    defect_jaccards: list[float] = []
    gt_anom_count = 0

    # Affected area error
    area_abs_errors: list[float] = []
    area_sq_errors: list[float] = []
    area_signed_errors: list[float] = []
    anom_area_abs_errors: list[float] = []

    for rec in evaluated_records:
        gt_verdict = rec["gt_verdict"]
        gt_defects = set(rec["gt_defect_types"])
        gt_area = rec["gt_affected_area_pct"]
        gt_boxes = rec["gt_bboxes"]
        pred: ParsedPrediction = rec["parsed"]

        parse_status_counts[pred.parse_status] += 1
        response_format_counts[pred.response_format] += 1
        lat_val = rec.get("latency_seconds")
        if isinstance(lat_val, (int, float)) and not isinstance(lat_val, bool) and lat_val == lat_val and lat_val >= 0.0:
            latencies.append(float(lat_val))
        if pred.structured_compliant:
            structured_compliant_count += 1
        for k in EXPECTED_FIELDS:
            if pred.present_fields.get(k, False):
                field_present_counts[k] += 1

        total_pred_valid_boxes += len(pred.bboxes)
        total_pred_invalid_boxes += len(pred.invalid_bboxes)

        if not pred.inference_ok:
            inference_failures += 1
        elif pred.verdict is None:
            verdict_parse_failures += 1

        # Classification tallies (Anomalous = positive)
        if gt_verdict == "Anomalous":
            gt_anom_count += 1
            if pred.verdict == "Anomalous":
                tp += 1
                valid_tp += 1
            elif pred.verdict == "Normal":
                fn += 1
                valid_fn += 1
            else:
                failed_pos += 1
        else:  # GT == Normal
            if pred.verdict == "Normal":
                tn += 1
                valid_tn += 1
            elif pred.verdict == "Anomalous":
                fp += 1
                valid_fp += 1
            else:
                failed_neg += 1

        # Localization (boxes evaluated across ALL rows for FP, and GT Anomalous for IoU/recall)
        if gt_verdict == "Anomalous":
            loc = match_boxes_one_to_one(gt_boxes, pred.bboxes, iou_threshold=iou_threshold)
            loc_tp += loc["tp"]
            loc_fp += loc["fp"]
            loc_fn += loc["fn"]
            if loc["mean_iou_over_gt"] is not None:
                per_image_gt_ious.append(loc["mean_iou_over_gt"])
            matched_tp_ious.extend(loc["tp_matched_ious"])

            # Defect-type identification
            pred_defects = set(pred.defect_types)
            if pred_defects == gt_defects:
                defect_exact_matches += 1
            if gt_defects and (pred_defects & gt_defects):
                defect_any_hits += 1
            union_d = pred_defects | gt_defects
            jacc = len(pred_defects & gt_defects) / len(union_d) if union_d else 1.0
            defect_jaccards.append(jacc)
        else:
            # Normal image should predict 0 boxes; any valid box is a localization FP
            loc_fp += len(pred.bboxes)
            normal_fp_boxes += len(pred.bboxes)

        # Affected area estimation error
        if pred.affected_area_pct is not None and gt_area is not None:
            err = pred.affected_area_pct - gt_area
            area_signed_errors.append(err)
            area_abs_errors.append(abs(err))
            area_sq_errors.append(err * err)
            if gt_verdict == "Anomalous":
                anom_area_abs_errors.append(abs(err))

    end_to_end_cls = _compute_classification_from_counts(tp, fp, tn, fn, failed_pos, failed_neg)
    valid_only_cls = _compute_classification_from_counts(valid_tp, valid_fp, valid_tn, valid_fn, 0, 0)

    loc_prec = _safe_div(loc_tp, loc_tp + loc_fp)
    loc_rec = _safe_div(loc_tp, loc_tp + loc_fn)
    loc_f1 = (
        (2.0 * loc_prec * loc_rec / (loc_prec + loc_rec))
        if (loc_prec is not None and loc_rec is not None and (loc_prec + loc_rec) > 0)
        else (0.0 if (loc_tp + loc_fn > 0 and loc_tp + loc_fp > 0) else None)
    )

    total_boxes_seen = total_pred_valid_boxes + total_pred_invalid_boxes

    return {
        "classification_end_to_end": end_to_end_cls,
        "classification_valid_parsed_only": valid_only_cls,
        "failures": {
            "total_examples": n,
            "inference_failures": inference_failures,
            "inference_failure_rate": inference_failures / n,
            "verdict_parse_failures": verdict_parse_failures,
            "verdict_parse_failure_rate": verdict_parse_failures / n,
            "total_failed_or_unparsed": inference_failures + verdict_parse_failures,
        },
        "defect_type_identification": {
            "gt_anomalous_examples": gt_anom_count,
            "exact_match_accuracy": _safe_div(defect_exact_matches, gt_anom_count),
            "any_token_hit_rate": _safe_div(defect_any_hits, gt_anom_count),
            "mean_jaccard_similarity": float(np.mean(defect_jaccards)) if defect_jaccards else None,
        },
        "localization": {
            "iou_threshold": iou_threshold,
            "gt_boxes_total": loc_tp + loc_fn,
            "pred_valid_boxes_total": total_pred_valid_boxes,
            "pred_invalid_boxes_total": total_pred_invalid_boxes,
            "tp_boxes": loc_tp,
            "fp_boxes": loc_fp,
            "fp_boxes_on_normal_images": normal_fp_boxes,
            "fn_boxes": loc_fn,
            "localization_precision": loc_prec,
            "localization_recall": loc_rec,
            "localization_f1": loc_f1,
            "mean_iou_over_anomalous_images": float(np.mean(per_image_gt_ious)) if per_image_gt_ious else None,
            "mean_iou_matched_tp_boxes": float(np.mean(matched_tp_ious)) if matched_tp_ious else None,
        },
        "affected_area_error": {
            "area_parsed_count": len(area_abs_errors),
            "area_parsed_rate": len(area_abs_errors) / n,
            "mae_pct_points": float(np.mean(area_abs_errors)) if area_abs_errors else None,
            "rmse_pct_points": float(math.sqrt(float(np.mean(area_sq_errors)))) if area_sq_errors else None,
            "mean_signed_error_pct_points": float(np.mean(area_signed_errors)) if area_signed_errors else None,
            "anomalous_only_mae_pct_points": float(np.mean(anom_area_abs_errors)) if anom_area_abs_errors else None,
        },
        "structured_output_compliance": {
            "full_schema_compliance_count": structured_compliant_count,
            "full_schema_compliance_rate": structured_compliant_count / n,
            "parse_status_counts": dict(parse_status_counts),
            "response_format_counts": dict(response_format_counts),
            "per_field_presence_rates": {k: field_present_counts[k] / n for k in EXPECTED_FIELDS},
            "coordinate_validity_rate": _safe_div(total_pred_valid_boxes, total_boxes_seen),
        },
        "inference_latency": {
            "measured_count": len(latencies),
            "total_seconds": float(sum(latencies)) if latencies else None,
            "mean_seconds": float(np.mean(latencies)) if latencies else None,
            "median_seconds": float(np.median(latencies)) if latencies else None,
            "p95_seconds": float(np.percentile(latencies, 95)) if latencies else None,
            "min_seconds": float(min(latencies)) if latencies else None,
            "max_seconds": float(max(latencies)) if latencies else None,
        },
    }


def _norm_rel_path(p: str | None) -> str:
    return (p or "").replace("\\", "/").strip()


def evaluate_predictions(
    ground_truth_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    allow_subset: bool = True,
    target_example_ids: set[str] | list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Align predictions to ground-truth rows by example_id and compute overall + per-category metrics.

    Supports partial/balanced evaluation subsets (e.g. 48 of 120 validation images) by
    matching predictions by `example_id` (with unique normalized `image_path` fallback).
    """
    pred_by_id: dict[str, dict[str, Any]] = {}
    pred_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in prediction_rows:
        if "example_id" in r and r["example_id"] is not None:
            pred_by_id[str(r["example_id"])] = r
        img_p = _norm_rel_path(r.get("image_path"))
        if img_p:
            pred_by_path[img_p].append(r)

    gt_ids = {str(gt["example_id"]) for gt in ground_truth_rows}
    matched_gt_ids: set[str] = set()
    resolved_pred_for_gt: dict[str, dict[str, Any]] = {}

    for gt in ground_truth_rows:
        ex_id = str(gt["example_id"])
        if ex_id in pred_by_id:
            resolved_pred_for_gt[ex_id] = pred_by_id[ex_id]
            matched_gt_ids.add(ex_id)
        else:
            norm_p = _norm_rel_path(gt.get("image_path"))
            cands = pred_by_path.get(norm_p, [])
            if len(cands) == 1:
                resolved_pred_for_gt[ex_id] = cands[0]
                matched_gt_ids.add(ex_id)

    matched_raw_pred_keys = set(resolved_pred_for_gt.keys())
    unmatched_prediction_ids = sorted(
        str(r.get("example_id"))
        for r in prediction_rows
        if str(r.get("example_id")) not in gt_ids and _norm_rel_path(r.get("image_path")) not in {_norm_rel_path(g.get("image_path")) for g in ground_truth_rows}
    )

    if target_example_ids is not None:
        target_set = {str(x) for x in target_example_ids}
        active_gt_rows = [gt for gt in ground_truth_rows if str(gt["example_id"]) in target_set]
    elif allow_subset and 0 < len(matched_raw_pred_keys) < len(ground_truth_rows):
        active_gt_rows = [gt for gt in ground_truth_rows if str(gt["example_id"]) in matched_raw_pred_keys]
    else:
        active_gt_rows = list(ground_truth_rows)

    evaluated: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for gt in active_gt_rows:
        ex_id = str(gt["example_id"])
        gt_parsed = parse_prediction(gt["completion"])
        if gt_parsed.verdict is None:
            raise ValueError(f"Ground truth completion failed to parse for {ex_id}")

        pred_rec = resolved_pred_for_gt.get(ex_id)
        if pred_rec is None:
            parsed = parse_prediction(
                None,
                inference_ok=False,
                inference_error="missing prediction record for example_id",
            )
            latency_s = None
        else:
            parsed = parse_prediction(
                pred_rec.get("raw_output"),
                inference_ok=bool(pred_rec.get("inference_ok", True)),
                inference_error=pred_rec.get("inference_error"),
            )
            latency_s = pred_rec.get("latency_seconds")

        loc_info = (
            match_boxes_one_to_one(gt_parsed.bboxes, parsed.bboxes, iou_threshold=iou_threshold)
            if gt_parsed.verdict == "Anomalous"
            else {
                "n_gt": 0,
                "n_pred": len(parsed.bboxes),
                "tp": 0,
                "fp": len(parsed.bboxes),
                "fn": 0,
                "mean_iou_over_gt": None,
            }
        )

        area_err = (
            (parsed.affected_area_pct - gt_parsed.affected_area_pct)
            if (parsed.affected_area_pct is not None and gt_parsed.affected_area_pct is not None)
            else None
        )

        correct_verdict = parsed.verdict == gt_parsed.verdict

        record = {
            "example_id": ex_id,
            "category": gt["category"],
            "image_path": gt.get("image_path", ex_id),
            "gt_verdict": gt_parsed.verdict,
            "gt_defect_types": gt_parsed.defect_types,
            "gt_defect_types_raw": gt_parsed.defect_types_raw,
            "gt_affected_area_pct": gt_parsed.affected_area_pct,
            "gt_bboxes": gt_parsed.bboxes,
            "parsed": parsed,
            "verdict_correct": correct_verdict,
            "mean_iou_over_gt": loc_info["mean_iou_over_gt"],
            "loc_tp": loc_info["tp"],
            "loc_fp": loc_info["fp"],
            "loc_fn": loc_info["fn"],
            "area_error_pct": area_err,
            "latency_seconds": latency_s,
        }
        evaluated.append(record)
        by_category[gt["category"]].append(record)

    overall = compute_subset_metrics(evaluated, iou_threshold=iou_threshold)
    per_category = {
        cat: compute_subset_metrics(cat_rows, iou_threshold=iou_threshold)
        for cat, cat_rows in sorted(by_category.items())
    }

    summary = {
        "subset_info": {
            "total_ground_truth_available": len(ground_truth_rows),
            "evaluated_examples": len(active_gt_rows),
            "is_subset": len(active_gt_rows) < len(ground_truth_rows),
            "matched_prediction_count": len(matched_raw_pred_keys),
            "unmatched_prediction_ids": unmatched_prediction_ids,
        },
        "overall": overall,
        "per_category": per_category,
    }
    return summary, evaluated
