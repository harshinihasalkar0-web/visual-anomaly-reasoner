"""Unit tests for Visual Anomaly Reasoner evaluation pipeline (synthetic data only)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.data_loader import load_validation_parquet  # noqa: E402
from eval_pipeline.inference import (  # noqa: E402
    build_vlm_messages,
    run_hf_inference,
    verify_checkpoint_dir,
    verify_runtime_base_model_compatibility,
)
from eval_pipeline.metrics import compute_box_iou, evaluate_predictions, match_boxes_one_to_one  # noqa: E402
from eval_pipeline.parser import parse_prediction  # noqa: E402
from eval_pipeline.reporting import generate_all_reports  # noqa: E402


VALID_ANOM_TEXT = (
    "Verdict: Anomalous\n"
    "Object Category: pcb1\n"
    "Defect Types: scratch, missing\n"
    "Affected Area: 2.50%\n"
    "Defect Regions: center (2.50%, box=[100, 200, 300, 400])\n"
    "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[100, 200, 300, 400], [500, 500, 600, 600]]\n"
    "Summary: Synthetic anomalous sample for unit test."
)

VALID_NORM_TEXT = (
    "Verdict: Normal\n"
    "Object Category: candle\n"
    "Defect Types: None\n"
    "Affected Area: 0.00%\n"
    "Defect Regions: None\n"
    "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): []\n"
    "Summary: Synthetic normal sample for unit test."
)


class TestParser(unittest.TestCase):
    def test_valid_anomalous_and_normal(self) -> None:
        pa = parse_prediction(VALID_ANOM_TEXT)
        self.assertTrue(pa.structured_compliant)
        self.assertEqual(pa.parse_status, "valid")
        self.assertEqual(pa.verdict, "Anomalous")
        self.assertEqual(pa.object_category, "pcb1")
        self.assertEqual(pa.defect_types, ["scratch", "missing"])
        self.assertAlmostEqual(pa.affected_area_pct or -1, 2.50)
        self.assertEqual(pa.bboxes, [[100, 200, 300, 400], [500, 500, 600, 600]])
        self.assertEqual(pa.errors, [])

        pn = parse_prediction(VALID_NORM_TEXT)
        self.assertTrue(pn.structured_compliant)
        self.assertEqual(pn.verdict, "Normal")
        self.assertEqual(pn.defect_types, [])
        self.assertEqual(pn.bboxes, [])

    def test_invalid_coordinates_and_malformed_json(self) -> None:
        bad = (
            "Verdict: Anomalous\n"
            "Object Category: pcb2\n"
            "Defect Types: scratch\n"
            "Affected Area: 150.0%\n"
            "Defect Regions: center\n"
            "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[100, 200, 1200, 400], [300, 300, 200, 400], [10, 20, 50, 60]]\n"
            "Summary: Bad coords test."
        )
        p = parse_prediction(bad)
        self.assertFalse(p.structured_compliant)
        self.assertEqual(p.parse_status, "partial")
        self.assertEqual(p.verdict, "Anomalous")
        self.assertIsNone(p.affected_area_pct)  # >100% rejected
        self.assertEqual(p.bboxes, [[10, 20, 50, 60]])
        self.assertEqual(len(p.invalid_bboxes), 2)

        trunc = (
            "Verdict: Anomalous\n"
            "Bounding Boxes ([xmin, ymin, xmax, ymax], 0-1000): [[10, 20, 50, 60], [100, 100"
        )
        pt = parse_prediction(trunc)
        self.assertEqual(pt.parse_status, "partial")
        self.assertEqual(pt.bboxes, [[10, 20, 50, 60]])
        self.assertTrue(any("malformed" in e for e in pt.errors))

    def test_inference_error_and_empty_output(self) -> None:
        pe = parse_prediction("", inference_ok=False, inference_error="CUDA OOM")
        self.assertFalse(pe.inference_ok)
        self.assertEqual(pe.parse_status, "inference_error")
        self.assertIsNone(pe.verdict)

        pm = parse_prediction("Unstructured free text without fields")
        self.assertEqual(pm.parse_status, "malformed")
        self.assertIsNone(pm.verdict)


class TestMatchingAndMetrics(unittest.TestCase):
    def test_box_iou_and_one_to_one_matching(self) -> None:
        self.assertAlmostEqual(compute_box_iou([0, 0, 100, 100], [0, 0, 100, 100]), 1.0)
        self.assertAlmostEqual(compute_box_iou([0, 0, 100, 100], [200, 200, 300, 300]), 0.0)

        # Multi-defect 1-to-1 matching: ensure duplicate predictions can't double-count 1 GT box
        gt = [[100, 100, 200, 200], [500, 500, 600, 600]]
        pred = [[100, 100, 200, 200], [105, 105, 200, 200]]  # both match GT[0], GT[1] missed
        m = match_boxes_one_to_one(gt, pred, iou_threshold=0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertAlmostEqual(m["mean_iou_over_gt"], 0.5)

    def test_end_to_end_metrics_and_failure_accounting(self) -> None:
        gt_rows = [
            {"example_id": "1", "category": "pcb1", "image_path": "pcb1/1.jpg", "completion": VALID_ANOM_TEXT},
            {"example_id": "2", "category": "pcb1", "image_path": "pcb1/2.jpg", "completion": VALID_NORM_TEXT},
            {"example_id": "3", "category": "candle", "image_path": "candle/3.jpg", "completion": VALID_ANOM_TEXT},
            {"example_id": "4", "category": "candle", "image_path": "candle/4.jpg", "completion": VALID_NORM_TEXT},
        ]
        preds = [
            {"example_id": "1", "inference_ok": True, "raw_output": VALID_ANOM_TEXT},  # TP
            {"example_id": "2", "inference_ok": True, "raw_output": VALID_ANOM_TEXT},  # FP
            {"example_id": "3", "inference_ok": False, "inference_error": "timeout", "raw_output": ""},  # Inf fail on GT Anom
            {"example_id": "4", "inference_ok": True, "raw_output": "garbage"},  # Parse fail on GT Norm
        ]
        summary, evaluated = evaluate_predictions(gt_rows, preds, iou_threshold=0.5)
        ov = summary["overall"]
        cls_e2e = ov["classification_end_to_end"]
        cm = cls_e2e["confusion_matrix"]
        self.assertEqual(cm["tp"], 1)
        self.assertEqual(cm["fp"], 1)
        self.assertEqual(cm["tn"], 0)
        self.assertEqual(cm["fn"], 0)
        self.assertEqual(cm["failed_or_unparsed_anomalous"], 1)
        self.assertEqual(cm["failed_or_unparsed_normal"], 1)
        self.assertAlmostEqual(cls_e2e["accuracy"], 0.25)
        self.assertAlmostEqual(cls_e2e["recall"], 0.5)
        self.assertAlmostEqual(cls_e2e["precision"], 0.5)
        self.assertEqual(ov["failures"]["inference_failures"], 1)
        self.assertEqual(ov["failures"]["verdict_parse_failures"], 1)
        self.assertEqual(len(evaluated), 4)

    def test_ground_truth_isolation_and_inference_guard(self) -> None:
        inputs, gt = load_validation_parquet(decode_images=False)
        self.assertEqual(len(inputs), 120)
        self.assertEqual(len(gt), 120)
        for item in inputs:
            self.assertNotIn("completion", item)
            self.assertNotIn("mask", item)
            self.assertNotIn("label", item)

        msgs = build_vlm_messages(inputs[0]["prompt"], None)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")

        with self.assertRaises(RuntimeError):
            run_hf_inference(
                inputs=inputs[:1],
                output_jsonl=Path("outputs/should_not_exist.jsonl"),
                model_role="baseline",
                confirm_inference=False,
            )

    def test_checkpoint_verifier_and_synthetic_reporting(self) -> None:
        def _write_minimal_safetensors(path: Path, shapes: dict[str, list[int]]) -> None:
            header: dict[str, object] = {}
            offset = 0
            for name, shape in shapes.items():
                numel = 1
                for dim in shape:
                    numel *= dim
                byte_len = numel * 4
                header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + byte_len]}
                offset += byte_len
            header_bytes = json.dumps(header).encode("utf-8")
            with path.open("wb") as f:
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(b"\x00" * offset)

        def _minimal_qwen35_config(hidden_size: int = 4096, attn_output_gate: bool = True) -> dict[str, object]:
            return {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "transformers_version": "5.13.0",
                "text_config": {
                    "hidden_size": hidden_size,
                    "intermediate_size": 12288,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "vocab_size": 248320,
                    "attn_output_gate": attn_output_gate,
                },
                "vision_config": {
                    "model_type": "qwen3_5_vision",
                    "out_hidden_size": 4096,
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_dir = tmp_path / "ckpt"
            ckpt_dir.mkdir()
            (ckpt_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": "Qwen/Qwen3.5-9B",
                        "r": 16,
                        "lora_alpha": 32,
                        "revision": None,
                    }
                ),
                encoding="utf-8",
            )
            (ckpt_dir / "config.json").write_text(json.dumps(_minimal_qwen35_config()), encoding="utf-8")
            _write_minimal_safetensors(
                ckpt_dir / "adapter_model.safetensors",
                {
                    "base_model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": [16, 4096],
                    "base_model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": [8192, 16],
                },
            )
            meta = verify_checkpoint_dir(ckpt_dir, expected_base_model="Qwen/Qwen3.5-9B")
            self.assertEqual(meta.lora_r, 16)
            self.assertFalse(meta.alias_used)
            self.assertTrue(meta.safetensors_exact_byte_match)
            self.assertTrue(meta.architecture_verified)
            self.assertTrue(meta.dimensions_verified)

            # Generate synthetic report artifacts into temp dir
            gt_rows = [
                {"example_id": "1", "category": "pcb1", "image_path": "pcb1/1.jpg", "completion": VALID_ANOM_TEXT},
                {"example_id": "2", "category": "candle", "image_path": "candle/2.jpg", "completion": VALID_NORM_TEXT},
            ]
            b_preds = [
                {"example_id": "1", "inference_ok": True, "raw_output": VALID_NORM_TEXT},
                {"example_id": "2", "inference_ok": True, "raw_output": VALID_NORM_TEXT},
            ]
            f_preds = [
                {"example_id": "1", "inference_ok": True, "raw_output": VALID_ANOM_TEXT},
                {"example_id": "2", "inference_ok": True, "raw_output": VALID_NORM_TEXT},
            ]
            b_sum, b_eval = evaluate_predictions(gt_rows, b_preds)
            f_sum, f_eval = evaluate_predictions(gt_rows, f_preds)
            artifacts = generate_all_reports(
                output_dir=tmp_path / "reports",
                dataset_label="UNIT_TEST_SYNTHETIC",
                baseline_summary=b_sum,
                baseline_evaluated=b_eval,
                finetuned_summary=f_sum,
                finetuned_evaluated=f_eval,
                is_synthetic=True,
            )
            for p_str in artifacts.values():
                self.assertTrue(Path(p_str).is_file(), f"Missing artifact: {p_str}")

    def test_alias_verification_rejects_mismatches_and_corrupt_safetensors(self) -> None:
        def _write_minimal_safetensors(path: Path, shapes: dict[str, list[int]], truncate_by: int = 0) -> None:
            header: dict[str, object] = {}
            offset = 0
            for name, shape in shapes.items():
                numel = 1
                for dim in shape:
                    numel *= dim
                byte_len = numel * 4
                header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + byte_len]}
                offset += byte_len
            header_bytes = json.dumps(header).encode("utf-8")
            with path.open("wb") as f:
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(b"\x00" * max(0, offset - truncate_by))

        base_cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "transformers_version": "5.13.0",
            "text_config": {
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 248320,
                "attn_output_gate": True,
            },
            "vision_config": {
                "model_type": "qwen3_5_vision",
                "out_hidden_size": 4096,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "alias_ckpt"
            ckpt.mkdir()
            (ckpt / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": "togethercomputer/Qwen3.5-9B",
                        "r": 16,
                        "lora_alpha": 32,
                        "revision": None,
                    }
                ),
                encoding="utf-8",
            )
            st_shapes = {
                "base_model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": [16, 4096],
                "base_model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": [8192, 16],
            }
            _write_minimal_safetensors(ckpt / "adapter_model.safetensors", st_shapes)

            # 1) Missing config.json must fail for alias
            with self.assertRaises((FileNotFoundError, ValueError)):
                verify_checkpoint_dir(ckpt, expected_base_model="Qwen/Qwen3.5-9B")

            # 2) Valid config.json passes with alias_used and alias_warning
            (ckpt / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
            meta = verify_checkpoint_dir(ckpt, expected_base_model="Qwen/Qwen3.5-9B")
            self.assertTrue(meta.alias_used)
            self.assertIsNotNone(meta.alias_warning)
            self.assertIn("pretrained weights", meta.alias_warning or "")
            self.assertEqual(meta.resolved_base_model, "Qwen/Qwen3.5-9B")
            self.assertTrue(meta.architecture_verified)
            self.assertTrue(meta.dimensions_verified)

            # 3) Runtime base model compatibility check (match vs mismatch)
            good_rt = SimpleNamespace(
                to_dict=lambda: {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": dict(base_cfg["text_config"]),
                    "vision_config": dict(base_cfg["vision_config"]),
                }
            )
            verify_runtime_base_model_compatibility(good_rt, ckpt)

            bad_rt = SimpleNamespace(
                to_dict=lambda: {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": {**base_cfg["text_config"], "attn_output_gate": False},
                    "vision_config": dict(base_cfg["vision_config"]),
                }
            )
            with self.assertRaises(ValueError):
                verify_runtime_base_model_compatibility(bad_rt, ckpt)

            # 4) Tensor dimension mismatch (wrong lora_B output dim) must fail
            _write_minimal_safetensors(
                ckpt / "adapter_model.safetensors",
                {"base_model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": [4096, 16]},
            )
            with self.assertRaises(ValueError):
                verify_checkpoint_dir(ckpt, expected_base_model="Qwen/Qwen3.5-9B")

            # 5) Truncated safetensors must fail
            _write_minimal_safetensors(ckpt / "adapter_model.safetensors", st_shapes, truncate_by=16)
            with self.assertRaises(ValueError):
                verify_checkpoint_dir(ckpt, expected_base_model="Qwen/Qwen3.5-9B")

    def test_real_extracted_checkpoint_verification(self) -> None:
        real_ckpt = ROOT / "artifacts" / "qwen35_9b_lora"
        if not (real_ckpt / "adapter_config.json").is_file():
            self.skipTest("Extracted checkpoint directory not present.")
        meta = verify_checkpoint_dir(real_ckpt, expected_base_model="Qwen/Qwen3.5-9B")
        self.assertEqual(meta.base_model_name_or_path, "togethercomputer/Qwen3.5-9B")
        self.assertEqual(meta.resolved_base_model, "Qwen/Qwen3.5-9B")
        self.assertTrue(meta.alias_used)
        self.assertIsNotNone(meta.alias_warning)
        self.assertEqual(meta.tensor_count, 256)
        self.assertTrue(meta.safetensors_exact_byte_match)
        self.assertTrue(meta.architecture_verified)
        self.assertTrue(meta.dimensions_verified)
        self.assertEqual(meta.transformers_version, "5.13.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
