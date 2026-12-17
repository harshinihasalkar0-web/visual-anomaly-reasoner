"""CLI launcher for the Visual Anomaly Reasoner Gradio application.

Local CPU usage (no model weights downloaded or loaded):
    .venv\\Scripts\\python.exe scripts\\launch_app.py

GPU deployment on Google Colab / Kaggle (after downloading & inspecting checkpoint):
    python scripts/launch_app.py --share --allow-model-load --load-finetuned --adapter-dir artifacts/qwen35_9b_lora --precision bf16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gradio_app import CUSTOM_CSS, create_demo  # noqa: E402
from app.model_backend import ModelManager  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Visual Anomaly Reasoner Gradio UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio URL (Colab/Kaggle).")
    parser.add_argument(
        "--allow-model-load",
        action="store_true",
        help="Allow downloading/loading Qwen/Qwen3.5-9B weights (use on GPU hosts only).",
    )
    parser.add_argument("--load-baseline", action="store_true")
    parser.add_argument("--load-finetuned", action="store_true")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/qwen35_9b_lora"))
    parser.add_argument("--precision", choices=("bf16", "4bit", "fp16"), default="bf16")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manager = ModelManager(allow_model_load=args.allow_model_load)

    if args.allow_model_load:
        if args.load_finetuned:
            manager.connect_finetuned(adapter_dir=args.adapter_dir, precision=args.precision)
        if args.load_baseline:
            manager.connect_baseline(precision=args.precision)

    demo, _ = create_demo(manager=manager)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
