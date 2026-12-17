"""Gradio industrial quality inspection dashboard for Visual Anomaly Reasoner."""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.examples_loader import prepare_validation_examples  # noqa: E402
from app.model_backend import (  # noqa: E402
    VISA_CATEGORIES,
    InspectionResult,
    ModelManager,
)
from eval_pipeline.inference import DEFAULT_BASE_MODEL  # noqa: E402


APP_TITLE = "Visual Anomaly Reasoner — AI-Powered Industrial Quality Inspection"
REPORTS_DIR = ROOT / "outputs" / "app_reports"

CUSTOM_CSS = """
.var-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 18px 24px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 12px;
}
.var-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.55rem;
    font-weight: 700;
    color: #ffffff;
}
.var-header p {
    margin: 0;
    font-size: 0.94rem;
    color: #cbd5e1;
}
.var-status-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 12px;
}
.var-pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.var-pill-ok { background: #14532d; color: #bbf7d0; border: 1px solid #22c55e; }
.var-pill-off { background: #334155; color: #e2e8f0; border: 1px solid #64748b; }
.verdict-card {
    padding: 14px 18px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 1.15rem;
    margin-bottom: 10px;
}
.verdict-normal {
    background: #dcfce7;
    color: #14532d;
    border: 2px solid #16a34a;
}
.verdict-anomalous {
    background: #fee2e2;
    color: #7f1d1d;
    border: 2px solid #dc2626;
}
.verdict-disconnected {
    background: #f1f5f9;
    color: #334155;
    border: 2px solid #64748b;
}
.verdict-error {
    background: #fef3c7;
    color: #78350f;
    border: 2px solid #d97706;
}
"""


def render_connection_header(manager: ModelManager) -> str:
    summary = manager.get_status_summary()
    base = summary["baseline"]
    fine = summary["finetuned"]

    base_cls = "var-pill-ok" if base["connected"] else "var-pill-off"
    fine_cls = "var-pill-ok" if fine["connected"] else "var-pill-off"
    mode_label = "GPU Loading Enabled" if summary["allow_model_load"] else "Local UI Mode (No Weights Loaded)"

    return (
        "<div class='var-header'>"
        f"<h1>{html.escape(APP_TITLE)}</h1>"
        "<p>Automated surface &amp; structural defect inspection powered by Qwen/Qwen3.5-9B + Adaption AutoScientist LoRA</p>"
        "<div class='var-status-strip'>"
        f"<span class='var-pill {fine_cls}'>Fine-Tuned Model: {html.escape(fine['status_message'])}</span>"
        f"<span class='var-pill {base_cls}'>Baseline Model: {html.escape(base['status_message'])}</span>"
        f"<span class='var-pill var-pill-off'>Runtime: {html.escape(mode_label)}</span>"
        "</div></div>"
    )


def render_verdict_badge(res: InspectionResult, label_prefix: str = "") -> str:
    prefix = f"{html.escape(label_prefix)}: " if label_prefix else ""
    synth_tag = " [SYNTHETIC TEST]" if res.is_synthetic_test else ""

    if res.status == "model_not_connected":
        return (
            f"<div class='verdict-card verdict-disconnected'>"
            f"{prefix}Model not connected — load Qwen/Qwen3.5-9B on a GPU runtime (Colab/Kaggle) to run live inspection."
            "</div>"
        )
    if res.status in ("input_error", "inference_error"):
        msg = html.escape(res.error_message or "Inspection error")
        return f"<div class='verdict-card verdict-error'>{prefix}Error — {msg}</div>"

    verdict = res.parsed.verdict if res.parsed else None
    if verdict == "Normal":
        return f"<div class='verdict-card verdict-normal'>{prefix}VERDICT: NORMAL{synth_tag} — No Manufacturing Defects Detected</div>"
    if verdict == "Anomalous":
        return f"<div class='verdict-card verdict-anomalous'>{prefix}VERDICT: ANOMALOUS{synth_tag} — Defect(s) Detected</div>"
    return (
        f"<div class='verdict-card verdict-error'>{prefix}UNPARSED OUTPUT{synth_tag} — "
        "Model output did not contain a valid Normal/Anomalous verdict.</div>"
    )


def format_result_details(res: InspectionResult) -> tuple[str, str, str, pd.DataFrame, str]:
    """Return (defect_types_str, area_str, location_md, box_df, report_md) for an InspectionResult."""
    empty_df = pd.DataFrame(
        columns=["Box #", "Region", "Normalized [xmin,ymin,xmax,ymax]", "Pixel [x1,y1,x2,y2]", "Box Area (%)"]
    )
    if res.status == "model_not_connected":
        msg = (
            "### Inspection Report\n"
            "- **Model Status:** `Model not connected`\n"
            f"- **Selected Category:** `{res.category}`\n"
            "- **Action Required:** Launch this dashboard on Google Colab (`L4 24GB`) or Kaggle (`T4 x2`) "
            "with `--allow-model-load` and your downloaded Adaption LoRA adapter (`--adapter-dir`), "
            "then run inspection."
        )
        return "Model not connected", "Model not connected", "Model not connected", empty_df, msg

    if res.status in ("input_error", "inference_error") or res.parsed is None:
        err = res.error_message or "Unknown error"
        msg = f"### Inspection Report\n- **Status:** `{res.status}`\n- **Error:** `{err}`"
        return "Error", "N/A", err, empty_df, msg

    p = res.parsed
    defects_str = ", ".join(p.defect_types) if p.defect_types else ("None" if p.verdict == "Normal" else "Unparsed / None")
    area_str = f"{p.affected_area_pct:.2f}%" if p.affected_area_pct is not None else "Unparsed"
    loc_str = p.defect_regions_raw or ("None" if p.verdict == "Normal" else "Unparsed")

    rows = [
        {
            "Box #": b["box_id"],
            "Region": b["region"],
            "Normalized [xmin,ymin,xmax,ymax]": str(b["normalized_0_1000"]),
            "Pixel [x1,y1,x2,y2]": str(b["pixel_xyxy"]),
            "Box Area (%)": b["box_area_pct"],
        }
        for b in res.box_details
    ]
    box_df = pd.DataFrame(rows) if rows else empty_df

    synth_banner = (
        "> **[SYNTHETIC TEST OUTPUT — NOT REAL MODEL OUTPUT]**\n\n" if res.is_synthetic_test else ""
    )
    report_md = (
        f"{synth_banner}"
        "### Structured Inspection Report\n"
        f"- **Model Role:** `{res.role}`\n"
        f"- **Verdict:** `{p.verdict or 'Unparsed'}`\n"
        f"- **Object Category:** `{p.object_category or res.category}`\n"
        f"- **Defect Types:** `{defects_str}`\n"
        f"- **Affected Area:** `{area_str}`\n"
        f"- **Defect Regions:** {loc_str}\n"
        f"- **Valid Bounding Boxes (`0–1000`):** `{json.dumps(p.bboxes)}`\n"
        f"- **Schema Compliance:** `{p.parse_status}` (`format={p.response_format}`, `structured_compliant={p.structured_compliant}`)\n"
        f"- **Latency:** `{res.latency_seconds}s`\n"
        f"- **Summary:** {p.summary or 'N/A'}\n"
    )
    if p.errors:
        report_md += f"- **Parser Warnings / Errors:** `{p.errors}`\n"
    return defects_str, area_str, loc_str, box_df, report_md


def export_inspection_report(
    res: InspectionResult,
    base_res: InspectionResult | None = None,
) -> str:
    """Write a downloadable JSON + Markdown inspection bundle to outputs/app_reports/."""
    reports_dir = REPORTS_DIR
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        reports_dir = Path("/tmp/var_app_reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = reports_dir / f"inspection_report_{res.category}_{ts}.json"

    def _serialize_res(r: InspectionResult) -> dict[str, Any]:
        return {
            "role": r.role,
            "connected": r.connected,
            "status": r.status,
            "is_synthetic_test": r.is_synthetic_test,
            "category": r.category,
            "latency_seconds": r.latency_seconds,
            "error_message": r.error_message,
            "parsed": r.parsed.to_dict() if r.parsed else None,
            "pixel_bounding_boxes": r.box_details,
            "raw_output": r.raw_output,
        }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "application": APP_TITLE,
        "primary_inspection": _serialize_res(res),
    }
    if base_res is not None:
        payload["baseline_comparison"] = _serialize_res(base_res)

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(out_path)


def create_demo(
    manager: ModelManager | None = None,
    examples_parquet_path: str | Path | None = None,
) -> tuple[gr.Blocks, ModelManager]:
    """Build the Gradio Blocks application with decoupled ModelManager."""
    if manager is None:
        manager = ModelManager(allow_model_load=False)

    examples_data = prepare_validation_examples(
        max_examples=12,
        parquet_path=examples_parquet_path,
    )

    with gr.Blocks(title=APP_TITLE) as demo:
        last_primary_state = gr.State(None)
        last_baseline_state = gr.State(None)

        header_html = gr.HTML(render_connection_header(manager))

        with gr.Row():
            with gr.Column(scale=5):
                image_input = gr.Image(
                    type="pil",
                    sources=["upload", "clipboard"],
                    label="Product Image Upload & Preview",
                    height=340,
                )
                category_input = gr.Dropdown(
                    choices=VISA_CATEGORIES,
                    value="pcb1",
                    label="Product Category",
                )
                with gr.Row():
                    inspect_btn = gr.Button("Inspect Product", variant="primary")
                    compare_btn = gr.Button("Compare Baseline vs Fine-Tuned", variant="secondary")

                if examples_data:
                    gr.Examples(
                        examples=examples_data,
                        inputs=[image_input, category_input],
                        label="Held-Out Validation Dataset Examples (outputs/visa_validation.parquet)",
                        examples_per_page=6,
                    )

                with gr.Accordion("Model Connection & GPU Deployment Settings", open=False):
                    gr.Markdown(
                        "Model loading is separated from UI startup. In local CPU mode, models remain "
                        "`Model not connected`. On Google Colab (`L4 24GB`) or Kaggle (`T4 x2`), launch with "
                        "`--allow-model-load` to connect models."
                    )
                    adapter_dir_input = gr.Textbox(
                        value="artifacts/qwen35_9b_lora",
                        label="LoRA Adapter Directory (extracted from Adaption best-checkpoint.tgz)",
                    )
                    precision_input = gr.Dropdown(
                        choices=["bf16", "4bit", "fp16"],
                        value="bf16",
                        label="Precision (bf16 recommended for Colab L4/A100; 4bit for 16GB T4)",
                    )
                    with gr.Row():
                        connect_ft_btn = gr.Button("Connect Fine-Tuned Model")
                        connect_base_btn = gr.Button("Connect Baseline Model")
                    model_conn_status = gr.Markdown("")

            with gr.Column(scale=7):
                with gr.Tabs():
                    with gr.Tab("Quality Inspection Dashboard"):
                        verdict_html = gr.HTML(
                            "<div class='verdict-card verdict-disconnected'>"
                            "Ready — Upload or select a product image, then click <b>Inspect Product</b>."
                            "</div>"
                        )
                        annotated_output = gr.Image(
                            type="pil",
                            label="Inspection Output (Original Image + Pixel Bounding Boxes)",
                            height=340,
                        )
                        with gr.Row():
                            defect_types_box = gr.Textbox(label="Identified Defect Types", interactive=False)
                            area_pct_box = gr.Textbox(label="Affected Area (%)", interactive=False)
                            regions_box = gr.Textbox(label="Defect Location / Regions", interactive=False)

                        bbox_table = gr.Dataframe(
                            headers=[
                                "Box #",
                                "Region",
                                "Normalized [xmin,ymin,xmax,ymax]",
                                "Pixel [x1,y1,x2,y2]",
                                "Box Area (%)",
                            ],
                            label="Detected Defect Locations & Pixel Coordinates",
                            interactive=False,
                        )
                        report_md = gr.Markdown("### Structured Inspection Report\nAwaiting inspection.")
                        download_btn = gr.DownloadButton(
                            label="Download Inspection Report (JSON)",
                            variant="secondary",
                            interactive=False,
                        )

                    with gr.Tab("Side-by-Side Comparison (Baseline vs Fine-Tuned)"):
                        gr.Markdown(
                            "Runs identical image, prompt, preprocessing, and deterministic generation "
                            "(`enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`) on both **Baseline `Qwen/Qwen3.5-9B`** "
                            "and **Fine-Tuned `Qwen/Qwen3.5-9B` + LoRA**."
                        )
                        with gr.Row():
                            with gr.Column():
                                base_verdict_html = gr.HTML(
                                    "<div class='verdict-card verdict-disconnected'>Baseline: Model not connected</div>"
                                )
                                base_image_out = gr.Image(type="pil", label="Baseline Annotated Output", height=280)
                                base_report_md = gr.Markdown("Baseline report will appear here.")
                            with gr.Column():
                                fine_verdict_html = gr.HTML(
                                    "<div class='verdict-card verdict-disconnected'>Fine-Tuned: Model not connected</div>"
                                )
                                fine_image_out = gr.Image(type="pil", label="Fine-Tuned Annotated Output", height=280)
                                fine_report_md = gr.Markdown("Fine-tuned report will appear here.")

        def on_inspect(img: Image.Image | None, cat: str):
            res = manager.inspect_finetuned(img, cat)
            v_html = render_verdict_badge(res)
            defects_s, area_s, loc_s, df_boxes, rep_md = format_result_details(res)
            dl_update = (
                gr.update(value=export_inspection_report(res), interactive=True)
                if res.status == "ok"
                else gr.update(value=None, interactive=False)
            )
            return (
                v_html,
                res.annotated_image,
                defects_s,
                area_s,
                loc_s,
                df_boxes,
                rep_md,
                dl_update,
                res,
            )

        def on_compare(img: Image.Image | None, cat: str):
            base_res, fine_res = manager.compare_both(img, cat)
            b_html = render_verdict_badge(base_res, "Baseline")
            f_html = render_verdict_badge(fine_res, "Fine-Tuned")
            _, _, _, _, b_rep = format_result_details(base_res)
            f_def, f_area, f_loc, f_df, f_rep = format_result_details(fine_res)
            dl_update = (
                gr.update(value=export_inspection_report(fine_res, base_res), interactive=True)
                if (fine_res.status == "ok" or base_res.status == "ok")
                else gr.update(value=None, interactive=False)
            )
            return (
                b_html,
                base_res.annotated_image,
                b_rep,
                f_html,
                fine_res.annotated_image,
                f_rep,
                render_verdict_badge(fine_res),
                fine_res.annotated_image,
                f_def,
                f_area,
                f_loc,
                f_df,
                f_rep,
                dl_update,
                fine_res,
                base_res,
            )

        def on_connect_finetuned(adapter_dir: str, precision: str):
            slot = manager.connect_finetuned(adapter_dir=adapter_dir, precision=precision)
            info = slot.checkpoint_info or {}
            lines = [f"Fine-tuned slot status: `{slot.status_message}`"]
            if info:
                lines.append(
                    "- Verification: "
                    f"arch={info.get('architecture_verified')}, "
                    f"dims={info.get('dimensions_verified')}, "
                    f"tensors={info.get('tensor_count')}, "
                    f"revision={info.get('revision')!r}, "
                    f"transformers={info.get('transformers_version')}"
                )
                if info.get("alias_warning"):
                    lines.append(f"- **Alias Note:** {info['alias_warning']}")
            return render_connection_header(manager), "\n".join(lines)

        def on_connect_baseline(precision: str):
            slot = manager.connect_baseline(base_model_id=DEFAULT_BASE_MODEL, precision=precision)
            return render_connection_header(manager), f"Baseline slot status: `{slot.status_message}`"

        inspect_btn.click(
            fn=on_inspect,
            inputs=[image_input, category_input],
            outputs=[
                verdict_html,
                annotated_output,
                defect_types_box,
                area_pct_box,
                regions_box,
                bbox_table,
                report_md,
                download_btn,
                last_primary_state,
            ],
        )

        compare_btn.click(
            fn=on_compare,
            inputs=[image_input, category_input],
            outputs=[
                base_verdict_html,
                base_image_out,
                base_report_md,
                fine_verdict_html,
                fine_image_out,
                fine_report_md,
                verdict_html,
                annotated_output,
                defect_types_box,
                area_pct_box,
                regions_box,
                bbox_table,
                report_md,
                download_btn,
                last_primary_state,
                last_baseline_state,
            ],
        )

        connect_ft_btn.click(
            fn=on_connect_finetuned,
            inputs=[adapter_dir_input, precision_input],
            outputs=[header_html, model_conn_status],
        )
        connect_base_btn.click(
            fn=on_connect_baseline,
            inputs=[precision_input],
            outputs=[header_html, model_conn_status],
        )

    return demo, manager
