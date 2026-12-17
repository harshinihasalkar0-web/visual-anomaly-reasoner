"""Inspect a downloaded Adaption AutoScientist checkpoint (.tgz or extracted dir).

Validates archive integrity, checks for unsafe tar paths, inspects adapter_config.json,
tokenizer files, and safetensors weights BEFORE any inference or Hugging Face release.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_pipeline.inference import verify_checkpoint_dir  # noqa: E402

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


@contextlib.contextmanager
def open_checkpoint_tar(archive_path: Path) -> Iterator[tarfile.TarFile]:
    with archive_path.open("rb") as raw_f:
        magic = raw_f.read(4)
    if magic == ZSTD_MAGIC:
        import zstandard as zstd  # noqa: PLC0415

        dctx = zstd.ZstdDecompressor()
        with archive_path.open("rb") as raw_f, dctx.stream_reader(raw_f) as zstream:
            with tarfile.open(fileobj=zstream, mode="r|") as tf:
                yield tf
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            yield tf


def _print_metadata(meta) -> None:
    summary = {
        "base_model_name_or_path": meta.base_model_name_or_path,
        "resolved_base_model": meta.resolved_base_model,
        "revision": meta.revision,
        "transformers_version": meta.transformers_version,
        "peft_type": meta.peft_type,
        "lora_r": meta.lora_r,
        "lora_alpha": meta.lora_alpha,
        "target_modules": meta.target_modules,
        "tensor_count": meta.tensor_count,
        "safetensors_exact_byte_match": meta.safetensors_exact_byte_match,
        "architecture_verified": meta.architecture_verified,
        "dimensions_verified": meta.dimensions_verified,
        "alias_used": meta.alias_used,
        "alias_warning": meta.alias_warning,
    }
    print("Checkpoint verification:", json.dumps(summary, indent=2))


def inspect_tgz(tgz_path: Path, extract_to: Path | None) -> int:
    with open_checkpoint_tar(tgz_path) as tf:
        members: list[tarfile.TarInfo] = []
        print(f"Archive: {tgz_path} ({tgz_path.stat().st_size:,} bytes)")
        for m in tf:
            norm_parts = Path(m.name).parts
            if m.name.startswith("/") or ".." in norm_parts or m.issym() or m.islnk():
                raise ValueError(f"Unsafe archive path detected: {m.name!r}")
            members.append(m)
            print(f"  - {m.name} ({m.size:,} bytes)")
        print(f"Total members: {len(members)}")

    if extract_to is not None:
        extract_to.mkdir(parents=True, exist_ok=True)
        with open_checkpoint_tar(tgz_path) as tf:
            tf.extractall(path=extract_to, filter="data")
        print(f"Extracted safely to: {extract_to}")
        meta = verify_checkpoint_dir(extract_to)
        _print_metadata(meta)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Adaption checkpoint .tgz or directory.")
    parser.add_argument("path", type=Path, help="Path to best-checkpoint.tgz or extracted directory.")
    parser.add_argument(
        "--extract-to",
        type=Path,
        default=None,
        help="Optional directory to safely extract a .tgz archive and verify adapter_config.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.path.exists():
        print(f"Path not found: {args.path}", file=sys.stderr)
        return 1
    if args.path.is_dir():
        meta = verify_checkpoint_dir(args.path)
        print("Files:", meta.files_present)
        _print_metadata(meta)
        return 0
    return inspect_tgz(args.path, args.extract_to)


if __name__ == "__main__":
    raise SystemExit(main())
