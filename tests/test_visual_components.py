import json
from pathlib import Path
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.compare_components import (
    build_before_after_blend,
    build_multi_model_strip,
    make_zoom_crop,
)
from scripts.generate_niqe_figures import (
    generate_smartphone_comparison_strip,
    plot_niqe_bar_chart,
)


def test_build_before_after_blend_respects_split_and_bounds():
    before = Image.new("RGB", (100, 60), (220, 20, 20))
    after = Image.new("RGB", (100, 60), (20, 60, 230))

    blended = build_before_after_blend(before, after, split_ratio=0.5)
    assert blended.size == (100, 60)
    assert blended.getpixel((10, 30))[0] > 180
    assert blended.getpixel((90, 30))[2] > 180

    # Clamp extreme ratios safely and handle mismatched after size
    clamped_low = build_before_after_blend(before, Image.new("RGB", (80, 40), (0, 200, 0)), split_ratio=-0.5)
    clamped_high = build_before_after_blend(before, after, split_ratio=1.5)
    assert clamped_low.size == (100, 60)
    assert clamped_high.size == (100, 60)


def test_make_zoom_crop_clamps_corners_and_upscales():
    low = Image.new("RGB", (200, 150), (30, 30, 30))
    restored = Image.new("RGB", (200, 150), (180, 180, 180))

    for cx, cy in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)):
        c_low, c_res = make_zoom_crop(low, restored, center_x=cx, center_y=cy, crop_ratio=0.25, scale=3)
        assert c_low.size == c_res.size
        assert c_low.size[0] >= 120
        assert c_low.size[1] >= 90


def test_build_multi_model_strip_grid_layout():
    with pytest.raises(ValueError):
        build_multi_model_strip([])

    for count in (1, 3, 5):
        items = [(f"M{i}", Image.new("RGB", (120, 80), (20 * i, 40, 80))) for i in range(count)]
        strip = build_multi_model_strip(items, max_cols=3)
        assert strip.mode == "RGB"
        assert strip.size[0] >= 120
        assert strip.size[1] >= 80


def test_generate_niqe_figures_saves_pngs(tmp_path: Path):
    summary = [
        {"experiment": "e1_zero_dce", "niqe": 4.91},
        {"experiment": "e2_nafnet_l1", "niqe": 3.85},
        {"experiment": "e3_retinexformer_l1", "niqe": 3.72},
        {"experiment": "e4_ig_nafnet_charb", "niqe": 3.68},
        {"experiment": "e5_ig_nafnet_ycbcr", "niqe": 3.41},
    ]
    summary_path = tmp_path / "niqe_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    bar_out = tmp_path / "niqe_bar_smartphone.png"
    res_bar = plot_niqe_bar_chart(summary_path, bar_out, baseline_niqe=4.209)
    assert res_bar.is_file()
    assert res_bar.read_bytes()[:4] == b"\x89PNG"

    sample_dirs = []
    for idx, (label, dirname, shade) in enumerate([
        ("Input", "input", 20),
        ("E1 ZeroDCE", "e1", 90),
        ("E3 Retinexformer", "e3", 140),
        ("E5 IG-NAFNet", "e5", 180),
    ]):
        d = tmp_path / dirname
        d.mkdir()
        ext = ".jpg" if idx == 0 else ".png"
        Image.new("RGB", (160, 120), (shade, shade, shade)).save(d / f"sample_01{ext}")
        sample_dirs.append((label, d))

    strip_out = tmp_path / "smartphone_night_comparison.png"
    res_strip = generate_smartphone_comparison_strip(sample_dirs, "sample_01.jpg", strip_out)
    assert res_strip.is_file()
    assert res_strip.read_bytes()[:4] == b"\x89PNG"
