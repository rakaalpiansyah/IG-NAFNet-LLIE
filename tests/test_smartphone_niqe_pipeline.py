import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_smartphone_photos import (
    prepare_batch,
    strip_exif_and_resize,
    validate_smartphone_folder,
)
from scripts.run_niqe_benchmark import (
    format_niqe_markdown_table,
    run_niqe_suite,
)


def _make_jpeg_with_exif(path: Path, width: int = 600, height: int = 400) -> None:
    arr = np.full((height, width, 3), 40, dtype=np.uint8)
    arr[50:150, 80:220] = [180, 120, 60]
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[271] = "TestPhone"
    exif[272] = "NightCam"
    img.save(path, "JPEG", exif=exif.tobytes(), quality=95)


def test_strip_exif_removes_metadata_and_preserves_aspect_ratio(tmp_path: Path):
    src = tmp_path / "raw_photo.jpg"
    dst = tmp_path / "clean_photo.jpg"
    _make_jpeg_with_exif(src, width=600, height=400)

    assert len(Image.open(src).getexif()) >= 2

    w, h = strip_exif_and_resize(src, dst, max_side=256)
    assert (w, h) == (256, 171)
    assert max(w, h) <= 256

    cleaned = Image.open(dst)
    assert cleaned.mode == "RGB"
    assert cleaned.size == (256, 171)
    assert len(cleaned.getexif()) == 0


def test_validate_smartphone_folder_flags_corrupt_image(tmp_path: Path):
    _make_jpeg_with_exif(tmp_path / "m1_indoor_01.jpg", width=120, height=90)
    _make_jpeg_with_exif(tmp_path / "m1_outdoor_02.jpg", width=120, height=90)
    (tmp_path / "m1_broken_03.jpg").write_bytes(b"not-a-valid-jpeg-stream")

    report = validate_smartphone_folder(tmp_path, expected_count=40)
    assert report["total_valid"] == 2
    assert report["corrupt_files"] == ["m1_broken_03.jpg"]
    assert report["meets_quota"] is False


def test_prepare_batch_creates_manifest(tmp_path: Path):
    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    in_dir.mkdir()
    _make_jpeg_with_exif(in_dir / "sample_01.jpg", width=400, height=300)
    _make_jpeg_with_exif(in_dir / "sample_02.jpg", width=300, height=400)
    (in_dir / "corrupt.jpg").write_bytes(b"broken")

    entries = prepare_batch(in_dir, out_dir, max_side=200)
    assert len(entries) == 2
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 2
    for row in manifest:
        out_img = Image.open(out_dir / row["filename"])
        assert max(out_img.size) <= 200
        assert len(out_img.getexif()) == 0


def test_run_niqe_benchmark_formats_markdown_without_nan(tmp_path: Path):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    _make_jpeg_with_exif(data_dir / "p1.jpg", width=128, height=128)
    ckpt_root = tmp_path / "ckpts"
    for exp_dir in ("e1_zero_dce", "e2_nafnet_l1", "e3_retinexformer", "e4_ig_nafnet_chb", "e5_ig_nafnet"):
        d = ckpt_root / exp_dir
        d.mkdir(parents=True)
        (d / "best.pth").write_bytes(b"stub")

    fake_scores = {
        "e1_zero_dce": 4.91,
        "e2_nafnet_l1": 3.85,
        "e3_retinexformer_l1": 3.72,
        "e4_ig_nafnet_charb": 3.68,
        "e5_ig_nafnet_ycbcr": 3.41,
    }

    def fake_runner(args):
        exp = Path(args.config).stem
        # Map config filename stem to experiment name returned by metrics.json
        stem_to_exp = {
            "e1_zero_dce": "e1_zero_dce",
            "e2_nafnet_l1": "e2_nafnet_l1",
            "e3_retinexformer_l1": "e3_retinexformer_l1",
            "e4_ig_nafnet_charb": "e4_ig_nafnet_charb",
            "e5_ig_nafnet_ycbcr": "e5_ig_nafnet_ycbcr",
        }
        name = stem_to_exp[exp]
        return {
            "experiment": name,
            "split": "unpaired",
            "num_images": 40,
            "latency_ms": 35.2,
            "niqe": fake_scores[name],
        }

    summary = run_niqe_suite(
        data_dir=data_dir,
        ckpt_root=ckpt_root,
        out_root=tmp_path / "out",
        eval_fn=fake_runner,
    )
    assert len(summary) == 5
    summary_file = tmp_path / "out" / "niqe_summary.json"
    assert summary_file.is_file()
    md = format_niqe_markdown_table(summary)
    assert "e5_ig_nafnet_ycbcr" in md
    assert "3.4100" in md

    def nan_runner(_args):
        return {"experiment": "e1_zero_dce", "split": "unpaired", "num_images": 1, "latency_ms": 10.0, "niqe": math.nan}

    with pytest.raises(ValueError, match="NIQE"):
        run_niqe_suite(data_dir=data_dir, ckpt_root=ckpt_root, out_root=tmp_path / "out_nan", eval_fn=nan_runner)
