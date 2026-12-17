"""Unit and headless UI tests for the Visual Anomaly Reasoner Gradio app."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.examples_loader import prepare_validation_examples  # noqa: E402
from app.gradio_app import (  # noqa: E402
    APP_TITLE,
    create_demo,
    export_inspection_report,
    format_result_details,
    render_connection_header,
    render_verdict_badge,
)
from app.model_backend import (  # noqa: E402
    VISA_CATEGORIES,
    ModelManager,
    build_inspection_prompt,
    build_synthetic_ui_result,
)
from app.visualization import draw_bounding_boxes, normalized_to_pixel_box  # noqa: E402


class TestVisualization(unittest.TestCase):
    def test_normalized_to_pixel_box_and_overlay(self) -> None:
        px = normalized_to_pixel_box([100, 200, 500, 800], width=1500, height=1000)
        self.assertEqual(px, [150, 200, 750, 800])

        img = Image.new("RGB", (1500, 1000), color=(220, 220, 220))
        annotated, details = draw_bounding_boxes(
            img,
            [[100, 200, 500, 800], [600, 100, 900, 300]],
            defect_types=["scratch"],
            verdict="Anomalous",
        )
        self.assertEqual(annotated.size, (1500, 1000))
        self.assertEqual(len(details), 2)
        self.assertEqual(details[0]["pixel_xyxy"], [150, 200, 750, 800])
        self.assertEqual(details[1]["pixel_xyxy"], [900, 100, 1350, 300])


class TestModelManagerAndSafety(unittest.TestCase):
    def test_disconnected_state_never_fabricates_predictions(self) -> None:
        mgr = ModelManager(allow_model_load=False)
        self.assertFalse(mgr.baseline.connected)
        self.assertFalse(mgr.finetuned.connected)
        self.assertIn("Model not connected", render_connection_header(mgr))

        # Refuses weight loading when allow_model_load=False
        slot = mgr.connect_baseline()
        self.assertFalse(slot.connected)
        self.assertIn("Model not connected", slot.status_message)

        slot_ft = mgr.connect_finetuned(adapter_dir="artifacts/qwen35_9b_lora")
        self.assertFalse(slot_ft.connected)
        self.assertIn("Model not connected", slot_ft.status_message)

        # Even with allow_model_load=True, invalid/corrupt adapter dir fails checkpoint validation offline
        with tempfile.TemporaryDirectory() as tmp:
            mgr_live = ModelManager(allow_model_load=True)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}):
                bad_slot = mgr_live.connect_finetuned(adapter_dir=tmp)
            self.assertFalse(bad_slot.connected)
            self.assertIn("Model not connected", bad_slot.status_message)
            self.assertIn("Missing adapter_config.json", bad_slot.status_message)

        img = Image.new("RGB", (640, 480), color=(180, 180, 180))
        res = mgr.inspect_finetuned(img, "pcb1")
        self.assertEqual(res.status, "model_not_connected")
        self.assertIsNone(res.parsed)
        self.assertIn("Model not connected", render_verdict_badge(res))

        base_res, fine_res = mgr.compare_both(img, "pcb1")
        self.assertEqual(base_res.status, "model_not_connected")
        self.assertEqual(fine_res.status, "model_not_connected")

    def test_prompt_reused_without_ground_truth_leakage(self) -> None:
        p = build_inspection_prompt("pcb1")
        self.assertIn("pcb1", p)
        self.assertNotIn("Verdict:", p)
        self.assertNotIn("Bounding Boxes (normalized", p)
        self.assertEqual(len(VISA_CATEGORIES), 12)


class TestGradioDashboardAndSyntheticUI(unittest.TestCase):
    def test_validation_examples_and_create_demo(self) -> None:
        examples = prepare_validation_examples(max_examples=12)
        self.assertEqual(len(examples), 12)
        for path_str, cat in examples:
            self.assertTrue(Path(path_str).is_file())
            self.assertIn(cat, VISA_CATEGORIES)
            self.assertNotIn("normal", Path(path_str).name.lower())
            self.assertNotIn("anomal", Path(path_str).name.lower())

        demo, mgr = create_demo(ModelManager(allow_model_load=False))
        self.assertEqual(demo.title, APP_TITLE)
        self.assertFalse(mgr.finetuned.connected)

    def test_synthetic_ui_rendering_and_report_export(self) -> None:
        img = Image.new("RGB", (1000, 1000), color=(200, 200, 200))

        # Clearly labelled SYNTHETIC normal UI test
        raw_norm = (
            "Verdict: Normal\nObject Category: candle\nDefect Types: None\n"
            "Affected Area: 0.00%\nDefect Regions: None\n"
            "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): []\n"
            "Summary: Synthetic normal UI test."
        )
        res_norm = build_synthetic_ui_result(img, "candle", raw_norm)
        badge_norm = render_verdict_badge(res_norm)
        self.assertIn("verdict-normal", badge_norm)
        self.assertIn("SYNTHETIC TEST", badge_norm)

        # Clearly labelled SYNTHETIC anomalous UI test
        raw_anom = (
            "Verdict: Anomalous\nObject Category: pcb1\nDefect Types: scratch\n"
            "Affected Area: 2.00%\nDefect Regions: center (2.00%, box=[100, 200, 300, 400])\n"
            "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[100, 200, 300, 400]]\n"
            "Summary: Synthetic anomalous UI test."
        )
        res_anom = build_synthetic_ui_result(img, "pcb1", raw_anom)
        badge_anom = render_verdict_badge(res_anom)
        self.assertIn("verdict-anomalous", badge_anom)
        self.assertIn("SYNTHETIC TEST", badge_anom)

        defects_s, area_s, loc_s, df_boxes, rep_md = format_result_details(res_anom)
        self.assertEqual(defects_s, "scratch")
        self.assertEqual(area_s, "2.00%")
        self.assertEqual(len(df_boxes), 1)
        self.assertIn("SYNTHETIC TEST OUTPUT", rep_md)

        report_path = Path(export_inspection_report(res_anom, res_norm))
        self.assertTrue(report_path.is_file())
        data = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(data["primary_inspection"]["is_synthetic_test"])
        # Clean up test export file
        report_path.unlink(missing_ok=True)

    def test_reused_peft_model_disable_adapter_and_enable_thinking_false(self) -> None:
        # Pure in-memory mock test verifying single-model reuse, disable_adapter(),
        # enable_thinking=False, do_sample=False, and max_new_tokens=512 (no 9B download).
        class _DummyTensor:
            def __init__(self, shape=(1, 4)):
                self.shape = shape

            def to(self, _device):
                return self

            def __getitem__(self, item):
                return self

        class _DummyInputs(dict):
            def to(self, _device):
                return self

        class _DummyProcessor:
            def __init__(self):
                self.calls = []

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append(kwargs)
                return "formatted_prompt"

            def __call__(self, text, images, padding, return_tensors):
                return _DummyInputs({"input_ids": _DummyTensor((1, 4))})

            def batch_decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
                return [
                    "Verdict: Anomalous\nObject Category: pcb1\nDefect Types: scratch\n"
                    "Affected Area: 1.50%\nDefect Regions: center\n"
                    "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[100, 100, 250, 250]]\n"
                    "Summary: Mock inference response."
                ]

        class _DummyPeftModel:
            def __init__(self):
                self.device = "cpu"
                self.adapter_disabled = False
                self.generate_calls = []

            @contextlib.contextmanager
            def disable_adapter(self):
                self.adapter_disabled = True
                try:
                    yield
                finally:
                    self.adapter_disabled = False

            def generate(self, **kwargs):
                self.generate_calls.append(
                    {
                        "adapter_disabled": self.adapter_disabled,
                        "do_sample": kwargs.get("do_sample"),
                        "max_new_tokens": kwargs.get("max_new_tokens"),
                    }
                )
                return _DummyTensor((1, 10))

        dummy_torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        dummy_proc = _DummyProcessor()
        dummy_model = _DummyPeftModel()
        _ = build_inspection_prompt("pcb1")  # Pre-import datasets before mocking torch in sys.modules

        mgr = ModelManager(allow_model_load=True)
        mgr.attach_loaded_models(
            finetuned_model=dummy_model,
            processor=dummy_proc,
            precision="4bit",
            use_disable_adapter_for_baseline=True,
        )
        self.assertTrue(mgr.baseline.connected)
        self.assertTrue(mgr.finetuned.connected)
        self.assertIs(mgr.baseline.model, mgr.finetuned.model)
        self.assertTrue(mgr.baseline.use_disable_adapter)
        self.assertFalse(mgr.finetuned.use_disable_adapter)

        img = Image.new("RGB", (640, 480), color=(210, 210, 210))
        with patch.dict(sys.modules, {"torch": dummy_torch}):
            base_res, fine_res = mgr.compare_both(img, "pcb1")

        self.assertEqual(base_res.status, "ok")
        self.assertEqual(fine_res.status, "ok")
        self.assertEqual(len(dummy_proc.calls), 2)
        for c in dummy_proc.calls:
            self.assertIs(c.get("enable_thinking"), False)
        self.assertEqual(len(dummy_model.generate_calls), 2)
        self.assertTrue(dummy_model.generate_calls[0]["adapter_disabled"])   # Baseline ran inside disable_adapter()
        self.assertFalse(dummy_model.generate_calls[1]["adapter_disabled"])  # Fine-Tuned ran with LoRA active
        for gc in dummy_model.generate_calls:
            self.assertIs(gc["do_sample"], False)
            self.assertEqual(gc["max_new_tokens"], 512)

        # Ensure Gradio UI can render comparison results cleanly
        demo, _ = create_demo(mgr)
        self.assertEqual(demo.title, APP_TITLE)
        self.assertIn("disable_adapter()", render_connection_header(mgr))

        # Verify scripts/kaggle_gradio_launch wrapper builds demo + manager cleanly
        from scripts.kaggle_gradio_launch import build_kaggle_manager_and_demo

        k_demo, k_mgr = build_kaggle_manager_and_demo(
            finetuned_model=dummy_model,
            processor=dummy_proc,
            precision="4bit",
        )
        self.assertEqual(k_demo.title, APP_TITLE)
        self.assertTrue(k_mgr.baseline.use_disable_adapter)
        self.assertIs(k_mgr.baseline.model, k_mgr.finetuned.model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
