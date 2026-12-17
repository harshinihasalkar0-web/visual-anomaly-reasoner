"""Strict prediction parser and validator for Visual Anomaly Reasoner outputs.

Parses structured completions matching the VisA SFT schema:
    Verdict: Normal | Anomalous
    Object Category: <category>
    Defect Types: <comma-separated defect types or None>
    Affected Area: <float>%
    Defect Regions: <text or None>
    Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[...], ...]
    Summary: <text>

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
        }


def normalize_defect_tokens(raw: str | None) -> list[str]:
    if raw is None:
        return []
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("none", "n/a", "na", "null", "[]"):
        return []
    tokens = [part.strip().lower() for part in cleaned.split(",")]
    return [t for t in tokens if t and t not in ("none", "n/a")]


def _validate_bbox(candidate: Any) -> tuple[bool, list[int] | None, str | None]:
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


def _parse_bboxes_value(raw_val: str) -> tuple[list[list[int]], list[Any], list[str]]:
    errors: list[str] = []
    valid_boxes: list[list[int]] = []
    invalid_boxes: list[Any] = []

    text = raw_val.strip()
    if not text:
        return [], [], ["empty bounding boxes field"]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        # Attempt fallback regex extraction of [a, b, c, d] tuples while recording parse error
        errors.append(f"malformed bounding boxes JSON: {exc.msg}")
        matches = re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
        for m in matches:
            cand = [float(x) for x in m]
            ok, box, err = _validate_bbox(cand)
            if ok and box is not None:
                valid_boxes.append(box)
            else:
                invalid_boxes.append(cand)
                if err:
                    errors.append(err)
        return valid_boxes, invalid_boxes, errors

    if not isinstance(parsed, list):
        return [], [parsed], [f"bounding boxes must be a JSON list, got {type(parsed).__name__}"]

    # Handle accidental single flat box [xmin, ymin, xmax, ymax]
    if len(parsed) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in parsed):
        errors.append("bounding boxes provided as flat 4-element list instead of list-of-lists")
        ok, box, err = _validate_bbox(parsed)
        if ok and box is not None:
            valid_boxes.append(box)
        else:
            invalid_boxes.append(parsed)
            if err:
                errors.append(err)
        return valid_boxes, invalid_boxes, errors

    for item in parsed:
        ok, box, err = _validate_bbox(item)
        if ok and box is not None:
            valid_boxes.append(box)
        else:
            invalid_boxes.append(item)
            if err:
                errors.append(err)

    return valid_boxes, invalid_boxes, errors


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
        )

    text = (raw_text or "").strip()
    if not text:
        return ParsedPrediction(
            raw_text="",
            present_fields={k: False for k in EXPECTED_FIELDS},
            errors=["empty model output"],
            parse_status="malformed",
            structured_compliant=False,
        )

    errors: list[str] = []
    present = {k: False for k in EXPECTED_FIELDS}

    # 1. Verdict
    verdict: str | None = None
    verdict_matches = re.findall(r"(?im)^\s*(?:\*\*)?Verdict(?:\*\*)?\s*:\s*\**\s*(Normal|Anomalous)\b", text)
    if verdict_matches:
        unique_verdicts = {v.capitalize() for v in verdict_matches}
        if len(unique_verdicts) > 1:
            errors.append(f"conflicting verdicts found: {sorted(unique_verdicts)}")
        else:
            verdict = verdict_matches[0].capitalize()
            present["verdict"] = True
    else:
        # Check if verdict line exists with invalid value
        raw_v = re.search(r"(?im)^\s*(?:\*\*)?Verdict(?:\*\*)?\s*:\s*(.+)$", text)
        if raw_v:
            errors.append(f"unrecognized verdict value: {raw_v.group(1).strip()!r}")
        else:
            errors.append("missing Verdict field")

    # 2. Object Category
    object_category: str | None = None
    cat_m = re.search(r"(?im)^\s*(?:\*\*)?Object Category(?:\*\*)?\s*:\s*(.+)$", text)
    if cat_m:
        val = cat_m.group(1).strip().strip("*")
        if val:
            object_category = val
            present["object_category"] = True
        else:
            errors.append("empty Object Category field")
    else:
        errors.append("missing Object Category field")

    # 3. Defect Types
    defect_types_raw: str | None = None
    defect_types: list[str] = []
    def_m = re.search(r"(?im)^\s*(?:\*\*)?Defect Types?(?:\*\*)?\s*:\s*(.+)$", text)
    if def_m:
        defect_types_raw = def_m.group(1).strip().strip("*")
        defect_types = normalize_defect_tokens(defect_types_raw)
        present["defect_types"] = True
    else:
        errors.append("missing Defect Types field")

    # 4. Affected Area
    affected_area_pct: float | None = None
    area_m = re.search(r"(?im)^\s*(?:\*\*)?Affected Area(?:\*\*)?\s*:\s*(.+)$", text)
    if area_m:
        area_str = area_m.group(1).strip()
        num_m = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", area_str)
        if num_m:
            val = float(num_m.group(1))
            if 0.0 <= val <= 100.0:
                affected_area_pct = val
                present["affected_area_pct"] = True
            else:
                errors.append(f"Affected Area out of [0, 100] range: {val}")
        else:
            errors.append(f"unparseable Affected Area value: {area_str!r}")
    else:
        errors.append("missing Affected Area field")

    # 5. Defect Regions
    defect_regions_raw: str | None = None
    reg_m = re.search(r"(?im)^\s*(?:\*\*)?Defect Regions?(?:\*\*)?\s*:\s*(.+)$", text)
    if reg_m:
        defect_regions_raw = reg_m.group(1).strip()
        if defect_regions_raw:
            present["defect_regions"] = True
        else:
            errors.append("empty Defect Regions field")
    else:
        errors.append("missing Defect Regions field")

    # 6. Bounding Boxes
    bboxes: list[list[int]] = []
    invalid_bboxes: list[Any] = []
    bboxes_field_present = False
    bbox_m = re.search(
        r"(?im)^\s*(?:\*\*)?Bounding Boxes(?:\s*\([^)]*\))?(?:\*\*)?\s*:\s*(.+)$",
        text,
    )
    if bbox_m:
        bboxes_field_present = True
        valid_b, invalid_b, b_errs = _parse_bboxes_value(bbox_m.group(1))
        bboxes = valid_b
        invalid_bboxes = invalid_b
        errors.extend(b_errs)
        if not b_errs and not invalid_b:
            present["bboxes"] = True
    else:
        errors.append("missing Bounding Boxes field")

    # 7. Summary
    summary: str | None = None
    sum_m = re.search(r"(?im)^\s*(?:\*\*)?Summary(?:\*\*)?\s*:\s*(.+)$", text)
    if sum_m:
        val = sum_m.group(1).strip()
        if val:
            summary = val
            present["summary"] = True
        else:
            errors.append("empty Summary field")
    else:
        errors.append("missing Summary field")

    # Logical consistency checks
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
        raw_text=raw_text or "",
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
    )
