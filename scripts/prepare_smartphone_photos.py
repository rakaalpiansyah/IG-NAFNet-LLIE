from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def strip_exif_and_resize(src_path: Path, dst_path: Path, max_side: int = 1024) -> tuple[int, int]:
    """Re-encodes RGB pixels without EXIF/GPS metadata and caps the longest side."""
    src = Path(src_path)
    dst = Path(dst_path)
    with Image.open(src) as opened:
        oriented = ImageOps.exif_transpose(opened).convert("RGB")
        # Recreate from raw array so PIL drops all EXIF/ICC/APP markers reliably.
        clean = Image.fromarray(np.asarray(oriented, dtype=np.uint8), mode="RGB")

    w, h = clean.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        clean = clean.resize((new_w, new_h), Image.Resampling.LANCZOS)

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_fmt = "PNG" if dst.suffix.lower() == ".png" else "JPEG"
    save_kwargs = {"quality": 95} if save_fmt == "JPEG" else {}
    clean.save(dst, format=save_fmt, **save_kwargs)
    return clean.size


def validate_smartphone_folder(input_dir: Path, expected_count: int = 40) -> dict[str, Any]:
    """Audits smartphone night photos for readability and target quota completeness."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Smartphone photo folder not found: {root}")

    valid_files: list[str] = []
    corrupt_files: list[str] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            with Image.open(path) as img:
                img.verify()
            valid_files.append(path.name)
        except Exception:
            corrupt_files.append(path.name)

    return {
        "total_valid": len(valid_files),
        "valid_files": valid_files,
        "corrupt_files": corrupt_files,
        "meets_quota": len(valid_files) >= expected_count and len(corrupt_files) == 0,
    }


def prepare_batch(input_dir: Path, output_dir: Path, max_side: int = 1024) -> list[dict[str, Any]]:
    """Strips EXIF and resizes all valid images into output_dir, writing manifest.json."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    audit = validate_smartphone_folder(in_root, expected_count=1)
    manifest: list[dict[str, Any]] = []
    for name in audit["valid_files"]:
        src = in_root / name
        dst_name = Path(name).stem + ".jpg"
        dst = out_root / dst_name
        w, h = strip_exif_and_resize(src, dst, max_side=max_side)
        manifest.append({"filename": dst_name, "source": name, "width": w, "height": h})

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strip EXIF and resize real smartphone night images.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/smartphone_night"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/smartphone_night"))
    parser.add_argument("--max-side", type=int, default=1024)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    entries = prepare_batch(args.input_dir, args.output_dir, max_side=args.max_side)
    print(f"Prepared {len(entries)} clean smartphone images into {args.output_dir}")


if __name__ == "__main__":
    main()
