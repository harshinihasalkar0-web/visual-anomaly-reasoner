"""Bounding-box coordinate conversion and visual overlay utilities."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw, ImageFont


def normalized_to_pixel_box(
    bbox_1000: list[int] | list[float],
    width: int,
    height: int,
) -> list[int]:
    """Convert normalized [xmin, ymin, xmax, ymax] (0-1000) to pixel [x1, y1, x2, y2]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    xmin_n, ymin_n, xmax_n, ymax_n = bbox_1000
    x1 = max(0, min(width - 1, int(round((xmin_n / 1000.0) * width))))
    y1 = max(0, min(height - 1, int(round((ymin_n / 1000.0) * height))))
    x2 = max(x1 + 1, min(width, int(round((xmax_n / 1000.0) * width))))
    y2 = max(y1 + 1, min(height, int(round((ymax_n / 1000.0) * height))))
    return [x1, y1, x2, y2]


def describe_box_region(bbox_1000: list[int] | list[float]) -> str:
    xmin, ymin, xmax, ymax = bbox_1000
    cx = (xmin + xmax) / 2000.0
    cy = (ymin + ymax) / 2000.0
    vert = "upper" if cy < (1.0 / 3.0) else ("lower" if cy > (2.0 / 3.0) else "central")
    horiz = "left" if cx < (1.0 / 3.0) else ("right" if cx > (2.0 / 3.0) else "center")
    if vert == "central" and horiz == "center":
        return "center"
    return f"{vert}-{horiz}"


def draw_bounding_boxes(
    pil_image: Image.Image,
    bboxes_1000: list[list[int]],
    defect_types: list[str] | None = None,
    verdict: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Overlay normalized bounding boxes onto a copy of `pil_image` in pixel coordinates."""
    canvas = pil_image.convert("RGB").copy()
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    line_w = max(3, min(width, height) // 180)
    box_color = "#dc2626" if verdict == "Anomalous" else "#d97706"

    box_details: list[dict[str, Any]] = []
    defect_label = ", ".join(defect_types) if defect_types else "Defect"

    for idx, norm_box in enumerate(bboxes_1000, start=1):
        px_box = normalized_to_pixel_box(norm_box, width, height)
        x1, y1, x2, y2 = px_box
        region = describe_box_region(norm_box)
        area_pct = ((x2 - x1) * (y2 - y1) / max(width * height, 1)) * 100.0

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_w)

        tag = f"#{idx} {defect_label}"
        text_bbox = draw.textbbox((x1, y1), tag, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad = 4
        ty1 = max(0, y1 - th - 2 * pad)
        ty2 = ty1 + th + 2 * pad
        tx2 = min(width, x1 + tw + 2 * pad)
        draw.rectangle([x1, ty1, tx2, ty2], fill=box_color)
        draw.text((x1 + pad, ty1 + pad), tag, fill="#ffffff", font=font)

        box_details.append(
            {
                "box_id": idx,
                "region": region,
                "normalized_0_1000": list(norm_box),
                "pixel_xyxy": px_box,
                "box_area_pct": round(area_pct, 2),
            }
        )

    return canvas, box_details
