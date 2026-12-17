"""Strict prediction parser and validator for Visual Anomaly Reasoner outputs.

Supports:
1. Fine-tuned SFT structured reports (including `Verdict` and `Object Category` or `Category`).
2. Structured key-value variants (`Affected Area`, `Total Affected Area`,
   `affected_area_percentage`, `total_affected_area_percentage`,
   `Defect Regions`, `Affected Regions`).
3. Baseline JSON responses (including raw/fenced JSON dicts with nested bounding boxes
   inside `affected_regions` / `defect_regions` and either `affected_area_percentage`
   or `total_affected_area_percentage`).
4. Baseline plain-text responses (unambiguous natural-language Normal/Anomalous
   classification fallback, explicitly marked non-compliant with structured schema).

Handles malformed outputs, missing fields, truncated JSON, out-of-range/inverted
coordinates, and explicit inference errors without silently discarding failures.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


EXPECTED_FIELDS = (
    "verdict",
    "object_category",
    "defect_types",
    "affected_area_pct",
    "defect_regions",
    "bboxes",
    "summary",
)


@dataclass
class ParsedPrediction:
    raw_text: str
    inference_ok: bool = True
    inference_error: str | None = None

    verdict: str | None = None  # "Normal" | "Anomalous" | None
    object_category: str | None = None
    defect_types_raw: str | None = None
    defect_types: list[str] = field(default_factory=list)
    affected_area_pct: float | None = None
    defect_regions_raw: str | None = None
    bboxes: list[list[int]] = field(default_factory=list)
    bboxes_field_present: bool = False
    invalid_bboxes: list[Any] = field(default_factory=list)
    summary: str | None = None

    present_fields: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    parse_status: str = "valid"  # "valid" | "partial" | "malformed" | "inference_error"
    structured_compliant: bool = False
    response_format: str = "structured_text"  # "structured_text" | "json" | "plain_text" | "malformed" | "inference_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "inference_ok": self.inference_ok,
            "inference_error": self.inference_error,
            "verdict": self.verdict,
            "object_category": self.object_category,
            "defect_types_raw": self.defect_types_raw,
            "defect_types": self.defect_types,
            "affected_area_pct": self.affected_area_pct,
            "defect_regions_raw": self.defect_regions_raw,
            "bboxes": self.bboxes,
            "invalid_bboxes": self.invalid_bboxes,
            "summary": self.summary,
            "present_fields": self.present_fields,
            "errors": self.errors,
            "parse_status": self.parse_status,
            "structured_compliant": self.structured_compliant,
            "response_format": self.response_format,
        }


def normalize_defect_tokens(raw: str | None) -> list[str]:
    if raw is None:
        return []
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("none", "n/a", "na", "null", "[]", "no defects"):
        return []
    tokens = [part.strip().lower() for part in cleaned.split(",")]
    return [t for t in tokens if t and t not in ("none", "n/a", "null")]


def _validate_bbox(candidate: Any) -> tuple[bool, list[int] | None, str | None]:
    if isinstance(candidate, dict):
        lowered = {str(k).lower(): v for k, v in candidate.items()}
        if all(k in lowered for k in ("xmin", "ymin", "xmax", "ymax")):
            candidate = [lowered["xmin"], lowered["ymin"], lowered["xmax"], lowered["ymax"]]
        elif all(k in lowered for k in ("x1", "y1", "x2", "y2")):
            candidate = [lowered["x1"], lowered["y1"], lowered["x2"], lowered["y2"]]
    if not isinstance(candidate, (list, tuple)) or len(candidate) != 4:
        return False, None, f"bbox must have 4 elements, got {candidate!r}"
    coords: list[int] = []
    for val in candidate:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, None, f"non-numeric bbox coordinate in {candidate!r}"
        if val != val:  # NaN check
            return False, None, f"NaN bbox coordinate in {candidate!r}"
        coords.append(int(round(val)))
    xmin, ymin, xmax, ymax = coords
    if not (0 <= xmin <= 1000 and 0 <= ymin <= 1000 and 0 <= xmax <= 1000 and 0 <= ymax <= 1000):
        return False, None, f"bbox out of [0, 1000] bounds: {coords}"
    if xmin >= xmax or ymin >= ymax:
        return False, None, f"degenerate/inverted bbox (xmin>=xmax or ymin>=ymax): {coords}"
    return True, coords, None


def _collect_bbox_candidates(
    obj: Any,
    valid_boxes: list[list[int]],
    invalid_boxes: list[Any],
    errors: list[str],
    *,
    allow_flat_flag: bool = False,
) -> None:
    """Validate a single box, dict box, or list of boxes into valid/invalid accumulators."""
    if obj is None:
        return
    if isinstance(obj, dict):
        ok, box, err = _validate_bbox(obj)
        if ok and box is not None:
            valid_boxes.append(box)
        else:
            invalid_boxes.append(obj)
            if err:
                errors.append(err)
        return
    if not isinstance(obj, list):
        invalid_boxes.append(obj)
        errors.append(f"bounding boxes must be a list or box dict, got {type(obj).__name__}")
        return
    if len(obj) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
        if allow_flat_flag:
            errors.append("bounding boxes provided as flat 4-element list instead of list-of-lists")
        ok, box, err = _validate_bbox(obj)
        if ok and box is not None:
            valid_boxes.append(box)
        else:
            invalid_boxes.append(obj)
            if err:
                errors.append(err)
        return
    for item in obj:
        ok, box, err = _validate_bbox(item)
        if ok and box is not None:
            valid_boxes.append(box)
        else:
            invalid_boxes.append(item)
            if err:
                errors.append(err)


def _dedup_boxes(boxes: list[list[int]]) -> list[list[int]]:
    seen: set[tuple[int, int, int, int]] = set()
    out: list[list[int]] = []
    for b in boxes:
        key = (b[0], b[1], b[2], b[3])
        if key not in seen:
            seen.add(key)
            out.append(b)
    return out


def _parse_bboxes_value(raw_val: str) -> tuple[list[list[int]], list[Any], list[str]]:
    errors: list[str] = []
    valid_boxes: list[list[int]] = []
    invalid_boxes: list[Any] = []

    text = raw_val.strip()
    if not text:
        return [], [], ["empty bounding boxes field"]
    if text.lower() in ("none", "n/a", "null", "no boxes"):
        return [], [], []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        errors.append(f"malformed bounding boxes JSON: {exc.msg}")
        matches = re.findall(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            text,
        )
        for m in matches:
            cand = [float(x) for x in m]
            ok, box, err = _validate_bbox(cand)
            if ok and box is not None:
                valid_boxes.append(box)
            else:
                invalid_boxes.append(cand)
                if err:
                    errors.append(err)
        return _dedup_boxes(valid_boxes), invalid_boxes, errors

    _collect_bbox_candidates(parsed, valid_boxes, invalid_boxes, errors, allow_flat_flag=True)
    return _dedup_boxes(valid_boxes), invalid_boxes, errors


def _strip_thinking_blocks(text: str) -> str:
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", text)
    return cleaned.strip()


def _normalize_verdict_value(val: Any) -> str | None:
    if isinstance(val, bool):
        return "Anomalous" if val else "Normal"
    if not isinstance(val, str):
        return None
    low = re.sub(r"[^a-z0-9\s_-]+", " ", val.strip().lower()).strip()
    if low in ("normal", "ok", "pass", "good", "no defect", "no defects", "no anomaly", "no anomalies", "defect free", "defect-free", "none"):
        return "Normal"
    if low in ("anomalous", "anomaly", "defect", "defective", "abnormal", "fail", "failed"):
        return "Anomalous"
    if re.search(r"\banomalous\b", low) and not re.search(r"\bnot\s+anomalous\b", low):
        return "Anomalous"
    if re.search(r"\bnormal\b", low) and not re.search(r"\b(?:not\s+normal|abnormal)\b", low):
        return "Normal"
    return None


def _parse_area_value(raw_val: Any) -> tuple[float | None, str | None]:
    if raw_val is None or isinstance(raw_val, bool):
        return None, "missing/invalid area percentage value"
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
    elif isinstance(raw_val, str):
        num_m = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", raw_val.strip())
        if not num_m:
            return None, f"unparseable Affected Area value: {raw_val!r}"
        val = float(num_m.group(1))
    else:
        return None, f"unparseable Affected Area value: {raw_val!r}"
    if val != val or not (0.0 <= val <= 100.0):
        return None, f"Affected Area out of [0, 100] range: {val}"
    return val, None


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    candidates: list[str] = [text.strip()]
    for fence_m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE):
        candidates.append(fence_m.group(1).strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1].strip())

    for cand in candidates:
        if not cand or not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _get_ci(d: dict[str, Any], *keys: str) -> tuple[bool, Any]:
    lowered = {str(k).strip().lower().replace(" ", "_"): v for k, v in d.items()}
    for k in keys:
        lk = k.lower().replace(" ", "_")
        if lk in lowered:
            return True, lowered[lk]
    return False, None


def _extract_nested_region_info(
    regions_val: Any,
    valid_boxes: list[list[int]],
    invalid_boxes: list[Any],
    errors: list[str],
    discovered_defects: list[str],
) -> tuple[str | None, bool, bool]:
    """Extract region summary text and nested bounding boxes from `affected_regions`/`defect_regions`."""
    if regions_val is None:
        return None, False, False

    if isinstance(regions_val, str):
        s = regions_val.strip()
        if not s:
            return None, False, False
        # Also extract inline box=[a, b, c, d] or bbox=[a, b, c, d] from structured region strings
        found_nested = False
        for m in re.finditer(
            r"(?:b?box|coordinates)\s*[:=]\s*(\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3}\s*\])",
            s,
            flags=re.IGNORECASE,
        ):
            found_nested = True
            try:
                cand = json.loads(m.group(1))
                _collect_bbox_candidates(cand, valid_boxes, invalid_boxes, errors, allow_flat_flag=False)
            except json.JSONDecodeError:
                vb, ib, b_errs = _parse_bboxes_value(m.group(1))
                valid_boxes.extend(vb)
                invalid_boxes.extend(ib)
                errors.extend(b_errs)
        return s, True, found_nested

    if isinstance(regions_val, dict):
        regions_list: list[Any] = [regions_val]
    elif isinstance(regions_val, list):
        regions_list = regions_val
    else:
        return str(regions_val), True, False

    if not regions_list:
        return "None", True, False

    parts: list[str] = []
    found_nested_box_key = False
    for entry in regions_list:
        if isinstance(entry, str):
            parts.append(entry.strip())
            continue
        if not isinstance(entry, dict):
            parts.append(str(entry))
            continue

        loc = None
        for k in ("region", "location", "region_name", "name", "area", "position"):
            ok, v = _get_ci(entry, k)
            if ok and v not in (None, ""):
                loc = str(v).strip()
                break
        dtype = None
        for k in ("defect_type", "type", "defect", "label", "anomaly_type"):
            ok, v = _get_ci(entry, k)
            if ok and v not in (None, ""):
                dtype = str(v).strip()
                discovered_defects.extend(normalize_defect_tokens(dtype))
                break
        area_s = None
        for k in ("affected_area_percentage", "area_percentage", "area_pct", "percentage", "area"):
            ok, v = _get_ci(entry, k)
            if ok and isinstance(v, (int, float, str)) and str(v).strip():
                area_s = str(v).strip()
                break

        region_boxes: list[list[int]] = []
        for bk in (
            "bounding_boxes",
            "bboxes",
            "boxes",
            "bbox",
            "bounding_box",
            "box",
            "box_2d",
            "bbox_2d",
            "coordinates",
            "coords",
        ):
            ok, bval = _get_ci(entry, bk)
            if ok and bval is not None:
                found_nested_box_key = True
                _collect_bbox_candidates(bval, region_boxes, invalid_boxes, errors, allow_flat_flag=False)

        valid_boxes.extend(region_boxes)
        desc = loc or dtype or "region"
        if dtype and loc:
            desc = f"{loc}:{dtype}"
        meta_bits: list[str] = []
        if area_s:
            meta_bits.append(area_s if "%" in area_s else f"{area_s}%")
        if region_boxes:
            meta_bits.append(f"box={region_boxes[0] if len(region_boxes) == 1 else region_boxes}")
        parts.append(f"{desc} ({', '.join(meta_bits)})" if meta_bits else desc)

    return "; ".join(p for p in parts if p) or "None", True, found_nested_box_key


def _parse_json_prediction(raw_text: str, data: dict[str, Any]) -> ParsedPrediction:
    errors: list[str] = []
    present = {k: False for k in EXPECTED_FIELDS}

    # 1. Verdict
    verdict: str | None = None
    found_v, raw_v = _get_ci(
        data,
        "verdict",
        "status",
        "classification",
        "label",
        "prediction",
        "result",
        "defect_class",
    )
    if not found_v:
        found_v, raw_v = _get_ci(data, "is_anomalous", "anomaly_detected", "has_defect", "defective")
    if found_v:
        verdict = _normalize_verdict_value(raw_v)
        if verdict is not None:
            present["verdict"] = True
        else:
            errors.append(f"unrecognized verdict value: {raw_v!r}")
    else:
        errors.append("missing Verdict field")

    # 2. Category / Object Category
    object_category: str | None = None
    found_cat, raw_cat = _get_ci(data, "object_category", "category", "product_category", "object", "class_name", "class")
    if found_cat and raw_cat is not None and str(raw_cat).strip():
        object_category = str(raw_cat).strip()
        present["object_category"] = True
    elif found_cat:
        errors.append("empty Category/Object Category field")
    else:
        errors.append("missing Object Category / Category field")

    # 3. Defect Types
    defect_types_raw: str | None = None
    defect_types: list[str] = []
    found_def, raw_def = _get_ci(data, "defect_types", "defect_type", "defects", "anomaly_types", "anomalies")
    if found_def:
        if raw_def is None:
            defect_types_raw = "None"
            defect_types = []
        elif isinstance(raw_def, list):
            tokens: list[str] = []
            for item in raw_def:
                if isinstance(item, dict):
                    t = item.get("type") or item.get("defect_type") or item.get("label") or item.get("name")
                    if t:
                        tokens.extend(normalize_defect_tokens(str(t)))
                elif item is not None:
                    tokens.extend(normalize_defect_tokens(str(item)))
            defect_types = list(dict.fromkeys(tokens))
            defect_types_raw = ", ".join(defect_types) if defect_types else "None"
        else:
            defect_types_raw = str(raw_def).strip()
            defect_types = normalize_defect_tokens(defect_types_raw)
        present["defect_types"] = True
    else:
        errors.append("missing Defect Types field")

    # 4. Affected Area Percentage (supports both total_affected_area_percentage & affected_area_percentage)
    affected_area_pct: float | None = None
    found_area, raw_area = _get_ci(
        data,
        "total_affected_area_percentage",
        "affected_area_percentage",
        "affected_area_pct",
        "total_affected_area_pct",
        "total_affected_area",
        "affected_area",
        "area_percentage",
    )
    if found_area:
        val, area_err = _parse_area_value(raw_area)
        if val is not None:
            affected_area_pct = val
            present["affected_area_pct"] = True
        elif area_err:
            errors.append(area_err)
    else:
        errors.append("missing Affected Area field")

    # 5 & 6. Affected / Defect Regions + Nested & Top-Level Bounding Boxes
    valid_boxes: list[list[int]] = []
    invalid_boxes: list[Any] = []
    nested_defects: list[str] = []

    found_reg, raw_reg = _get_ci(data, "affected_regions", "defect_regions", "regions", "anomaly_regions", "defects_detail")
    defect_regions_raw: str | None = None
    nested_boxes_present = False
    if found_reg:
        defect_regions_raw, reg_ok, nested_boxes_present = _extract_nested_region_info(
            raw_reg, valid_boxes, invalid_boxes, errors, nested_defects
        )
        if reg_ok:
            present["defect_regions"] = True
        else:
            errors.append("empty Defect/Affected Regions field")
    else:
        errors.append("missing Defect/Affected Regions field")

    if not found_def and nested_defects:
        defect_types = list(dict.fromkeys(nested_defects))
        defect_types_raw = ", ".join(defect_types) if defect_types else None

    found_bbox, raw_bbox = _get_ci(
        data,
        "bounding_boxes",
        "bboxes",
        "boxes",
        "bbox",
        "bounding_box",
        "box_2d",
        "bbox_2d",
        "coordinates",
    )
    bboxes_field_present = found_bbox or nested_boxes_present
    if found_bbox:
        _collect_bbox_candidates(raw_bbox, valid_boxes, invalid_boxes, errors, allow_flat_flag=True)
    elif not nested_boxes_present:
        errors.append("missing Bounding Boxes field")

    bboxes = _dedup_boxes(valid_boxes)
    if bboxes_field_present and not invalid_boxes and not any("bbox" in e or "bounding boxes" in e for e in errors):
        present["bboxes"] = True

    # 7. Summary
    summary: str | None = None
    found_sum, raw_sum = _get_ci(
        data,
        "summary",
        "inspection_summary",
        "explanation",
        "description",
        "reason",
        "reasoning",
        "conclusion",
        "notes",
    )
    if found_sum and raw_sum is not None and str(raw_sum).strip():
        summary = str(raw_sum).strip()
        present["summary"] = True
    elif found_sum:
        errors.append("empty Summary field")
    else:
        errors.append("missing Summary field")

    # Infer verdict from baseline JSON defect_type/regions when explicit verdict key is omitted
    if verdict is None and not found_v:
        if present["defect_types"] and not defect_types and not bboxes and (affected_area_pct is None or affected_area_pct == 0.0):
            verdict = "Normal"
            errors.append("verdict inferred from JSON defect_type=None/empty regions (non-structured)")
        elif defect_types or (bboxes and (affected_area_pct or 0.0) > 0.0):
            verdict = "Anomalous"
            errors.append("verdict inferred from JSON defect_type/affected_regions (non-structured)")

    if verdict == "Normal" and bboxes:
        errors.append("consistency warning: Normal verdict with non-empty bounding boxes")
    if verdict == "Anomalous" and present["defect_types"] and not defect_types:
        errors.append("consistency warning: Anomalous verdict with empty/None Defect Types")

    all_fields_ok = all(present.values())
    structured_compliant = all_fields_ok and not errors
    if structured_compliant:
        parse_status = "valid"
    elif verdict is not None:
        parse_status = "partial"
    else:
        parse_status = "malformed"

    return ParsedPrediction(
        raw_text=raw_text,
        inference_ok=True,
        verdict=verdict,
        object_category=object_category,
        defect_types_raw=defect_types_raw,
        defect_types=defect_types,
        affected_area_pct=affected_area_pct,
        defect_regions_raw=defect_regions_raw,
        bboxes=bboxes,
        bboxes_field_present=bboxes_field_present,
        invalid_bboxes=invalid_boxes,
        summary=summary,
        present_fields=present,
        errors=errors,
        parse_status=parse_status,
        structured_compliant=structured_compliant,
        response_format="json",
    )


def _infer_plain_text_verdict(text: str) -> tuple[str | None, list[str]]:
    """Conservative plain-text fallback verdict extractor for unstructured baseline responses."""
    # Evaluate sentence-by-sentence so "no signs of cracks ... present" does not false-trigger anomalous cues.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    norm_patterns = [
        r"\bno\s+(?:visible\s+|obvious\s+|apparent\s+|signs?\s+of\s+)?(?:anomal(?:y|ies)|defects?|damage|flaws?|issues?)\b",
        r"\bdefect[- ]free\b",
        r"\banomaly[- ]free\b",
        r"\b(?:product|item|object|sample|surface|image|[a-z0-9_]+)\s+(?:is|appears|looks|seems)\s+(?:to\s+be\s+)?(?:in\s+)?normal(?:\s+condition)?\b",
        r"\bverdict\s*(?:is|=|:)\s*\**\s*normal\b",
        r"\bclassified\s+as\s*:?\s*\**\s*normal\b",
        r"^\s*\**normal\**\s*[.!]?\s*$",
    ]
    explicit_anom_patterns = [
        r"\b(?:product|item|object|sample|surface|image|[a-z0-9_]+)\s+(?:is|appears|looks|seems)\s+(?:to\s+be\s+)?anomalous\b",
        r"\banomalous\s+(?:product|item|object|sample|condition|region|area)\b",
        r"\bverdict\s*(?:is|=|:)\s*\**\s*anomalous\b",
        r"\bclassified\s+as\s*:?\s*\**\s*anomalous\b",
        r"^\s*\**anomalous\**\s*[.!]?\s*$",
    ]
    defect_present_patterns = [
        r"\b(?:anomal(?:y|ies)|defects?|damage|cracks?|scratches?|dents?|stains?|contamination|missing\s+parts?|broken\s+parts?)\s+(?:is|are|were|was)?\s*(?:detected|found|present|visible|observed|identified)\b",
        r"\bcontains\s+(?:an?\s+)?(?:anomaly|anomalies|defect|defects|crack|scratch|dent|stain)\b",
    ]

    is_norm = False
    is_anom = False

    # Check multi-line "classified as:\n**Normal**" header directly on full text too
    if re.search(r"(?is)\bclassified\s+as\s*:?\s*\**\s*normal\b", text):
        is_norm = True
    if re.search(r"(?is)\bclassified\s+as\s*:?\s*\**\s*anomalous\b", text):
        is_anom = True

    for sent in sentences:
        low_s = sent.lower()
        sent_negated = bool(
            re.search(
                r"(?:^\s*no\b|\bno\s+(?:[a-z-]+\s+){0,4}(?:signs?\s+of\b|defects?|anomal(?:y|ies)|cracks?|damage|issues?|flaws?|irregularit(?:y|ies))|free\s+of|without\s+any)",
                low_s,
            )
        )
        if any(re.search(p, sent, flags=re.IGNORECASE) for p in norm_patterns):
            if not re.search(r"\bnot\s+normal\b", low_s):
                is_norm = True
        if any(re.search(p, sent, flags=re.IGNORECASE) for p in explicit_anom_patterns):
            if not re.search(r"\bnot\s+anomalous\b", low_s):
                is_anom = True
        elif not sent_negated and any(re.search(p, sent, flags=re.IGNORECASE) for p in defect_present_patterns):
            is_anom = True

    if is_norm and is_anom:
        return None, ["conflicting plain-text normal/anomalous cues"]
    if is_anom:
        return "Anomalous", []
    if is_norm:
        return "Normal", []
    return None, []


def _extract_field_line(text: str, field_pattern: str) -> re.Match[str] | None:
    pattern = rf"(?im)^\s*(?:[-*•]\s*|\d+\.\s*)?(?:\*\*)?(?:{field_pattern})(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.*)$"
    return re.search(pattern, text)


def parse_prediction(
    raw_text: str | None,
    *,
    inference_ok: bool = True,
    inference_error: str | None = None,
) -> ParsedPrediction:
    """Parse a model completion string (or failed inference record) into structured fields."""
    if not inference_ok:
        err_msg = inference_error or "inference failed"
        return ParsedPrediction(
            raw_text=raw_text or "",
            inference_ok=False,
            inference_error=err_msg,
            present_fields={k: False for k in EXPECTED_FIELDS},
            errors=[f"inference_error: {err_msg}"],
            parse_status="inference_error",
            structured_compliant=False,
            response_format="inference_error",
        )

    raw_orig = raw_text or ""
    text = _strip_thinking_blocks(raw_orig)
    if not text:
        return ParsedPrediction(
            raw_text=raw_orig,
            present_fields={k: False for k in EXPECTED_FIELDS},
            errors=["empty model output"],
            parse_status="malformed",
            structured_compliant=False,
            response_format="malformed",
        )

    # Try structured JSON first (common in un-finetuned baseline outputs)
    json_dict = _extract_json_dict(text)
    if json_dict is not None:
        return _parse_json_prediction(raw_orig, json_dict)

    errors: list[str] = []
    present = {k: False for k in EXPECTED_FIELDS}
    used_plain_text_fallback = False

    # 1. Verdict
    verdict: str | None = None
    verdict_matches = re.findall(
        r"(?im)^\s*(?:[-*•]\s*|\d+\.\s*)?(?:\*\*)?Verdict(?:\*\*)?\s*:\s*(?:\*\*)?\s*(Normal|Anomalous)\b",
        text,
    )
    if verdict_matches:
        unique_verdicts = {v.capitalize() for v in verdict_matches}
        if len(unique_verdicts) > 1:
            errors.append(f"conflicting verdicts found: {sorted(unique_verdicts)}")
        else:
            verdict = verdict_matches[0].capitalize()
            present["verdict"] = True
    else:
        raw_v = _extract_field_line(text, r"Verdict|Status|Classification")
        if raw_v:
            norm_v = _normalize_verdict_value(raw_v.group(1).strip().strip("*"))
            if norm_v is not None:
                verdict = norm_v
                present["verdict"] = True
            else:
                errors.append(f"unrecognized verdict value: {raw_v.group(1).strip()!r}")
        else:
            errors.append("missing Verdict field")

    # 2. Object Category / Category
    object_category: str | None = None
    cat_m = _extract_field_line(text, r"Object\s+Category|Product\s+Category|Category")
    if cat_m:
        val = cat_m.group(1).strip().strip("*")
        if val:
            object_category = val
            present["object_category"] = True
        else:
            errors.append("empty Object Category field")
    else:
        errors.append("missing Object Category / Category field")

    # 3. Defect Types
    defect_types_raw: str | None = None
    defect_types: list[str] = []
    def_m = _extract_field_line(text, r"Defect\s+Types?|Anomaly\s+Types?|Defects")
    if def_m:
        defect_types_raw = def_m.group(1).strip().strip("*")
        defect_types = normalize_defect_tokens(defect_types_raw)
        present["defect_types"] = True
    else:
        errors.append("missing Defect Types field")

    # 4. Affected Area (supports Affected Area, Affected Area Percentage, Total Affected Area Percentage)
    affected_area_pct: float | None = None
    area_m = _extract_field_line(
        text,
        r"(?:Total\s+)?Affected\s+Area(?:\s+Percentage)?",
    )
    if area_m:
        val, area_err = _parse_area_value(area_m.group(1))
        if val is not None:
            affected_area_pct = val
            present["affected_area_pct"] = True
        elif area_err:
            errors.append(area_err)
    else:
        errors.append("missing Affected Area field")

    # 5. Defect Regions / Affected Regions (and nested bounding boxes if present)
    defect_regions_raw: str | None = None
    nested_valid_boxes: list[list[int]] = []
    nested_invalid_boxes: list[Any] = []
    nested_defects: list[str] = []
    nested_boxes_found = False

    reg_m = _extract_field_line(text, r"(?:Defect|Affected)\s+Regions?")
    if reg_m:
        reg_val = reg_m.group(1).strip().strip("*")
        # Check if region field is inline JSON list/dict
        parsed_reg_obj: Any = reg_val
        if reg_val.startswith("[") or reg_val.startswith("{"):
            try:
                parsed_reg_obj = json.loads(reg_val)
            except json.JSONDecodeError:
                parsed_reg_obj = reg_val
        defect_regions_raw, reg_ok, nested_boxes_found = _extract_nested_region_info(
            parsed_reg_obj, nested_valid_boxes, nested_invalid_boxes, errors, nested_defects
        )
        if reg_ok:
            present["defect_regions"] = True
        else:
            errors.append("empty Defect/Affected Regions field")
    else:
        errors.append("missing Defect/Affected Regions field")

    # 6. Bounding Boxes
    bboxes: list[list[int]] = list(nested_valid_boxes)
    invalid_bboxes: list[Any] = list(nested_invalid_boxes)
    bboxes_field_present = nested_boxes_found
    bbox_m = re.search(
        r"(?im)^\s*(?:[-*•]\s*|\d+\.\s*)?(?:\*\*)?(?:Normalized\s+)?Bounding\s+Boxes(?:\s*\([^)]*\))?(?:\*\*)?\s*:\s*(?:\*\*)?\s*(?:\r?\n\s*)?(.+)$",
        text,
    )
    if bbox_m:
        bboxes_field_present = True
        valid_b, invalid_b, b_errs = _parse_bboxes_value(bbox_m.group(1))
        bboxes = _dedup_boxes(bboxes + valid_b)
        invalid_bboxes.extend(invalid_b)
        errors.extend(b_errs)
        if not b_errs and not invalid_bboxes:
            present["bboxes"] = True
    elif nested_boxes_found:
        bboxes = _dedup_boxes(bboxes)
        if not invalid_bboxes and not any("bbox" in e or "bounding boxes" in e for e in errors):
            present["bboxes"] = True
    else:
        errors.append("missing Bounding Boxes field")

    # 7. Summary
    summary: str | None = None
    sum_m = _extract_field_line(text, r"(?:Inspection\s+)?Summary")
    if sum_m:
        val = sum_m.group(1).strip()
        if val:
            summary = val
            present["summary"] = True
        else:
            errors.append("empty Summary field")
    else:
        errors.append("missing Summary field")

    # Plain-text baseline fallback if labeled fields did not produce a verdict
    if verdict is None:
        pt_verdict, pt_errs = _infer_plain_text_verdict(text)
        errors.extend(pt_errs)
        if pt_verdict is not None:
            verdict = pt_verdict
            used_plain_text_fallback = True
            summary = summary or text
            errors.append("plain-text response fallback (non-structured)")
            # Extract inline [x1, y1, x2, y2] boxes from plain text if any appear
            for m in re.finditer(
                r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
                text,
            ):
                ok, box, b_err = _validate_bbox([float(x) for x in m.groups()])
                if ok and box is not None:
                    bboxes.append(box)
                else:
                    invalid_bboxes.append(list(m.groups()))
                    if b_err:
                        errors.append(b_err)
            bboxes = _dedup_boxes(bboxes)

    # Logical consistency checks
    if verdict == "Normal" and bboxes:
        errors.append("consistency warning: Normal verdict with non-empty bounding boxes")
    if verdict == "Anomalous" and present["defect_types"] and not defect_types:
        errors.append("consistency warning: Anomalous verdict with empty/None Defect Types")

    all_fields_ok = all(present.values())
    structured_compliant = all_fields_ok and not errors and not used_plain_text_fallback

    if structured_compliant:
        parse_status = "valid"
        response_format = "structured_text"
    elif verdict is not None:
        parse_status = "partial"
        response_format = "plain_text" if used_plain_text_fallback else "structured_text"
    else:
        parse_status = "malformed"
        response_format = "malformed"

    return ParsedPrediction(
        raw_text=raw_orig,
        inference_ok=True,
        verdict=verdict,
        object_category=object_category,
        defect_types_raw=defect_types_raw,
        defect_types=defect_types,
        affected_area_pct=affected_area_pct,
        defect_regions_raw=defect_regions_raw,
        bboxes=bboxes,
        bboxes_field_present=bboxes_field_present,
        invalid_bboxes=invalid_bboxes,
        summary=summary,
        present_fields=present,
        errors=errors,
        parse_status=parse_status,
        structured_compliant=structured_compliant,
        response_format=response_format,
    )
