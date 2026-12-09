from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.optical_viewer import (
    build_optical_comparator_html,
    image_to_base64_png,
)
from demo.project_scenarios import (
    PROJECT_COMPARISON_SCENARIOS,
    load_niqe_summary_if_ready,
    load_official_eval15_metrics,
)


def test_load_official_eval15_metrics_returns_all_five_scenarios():
    rows = load_official_eval15_metrics(eval_root=ROOT / "outputs" / "minggu14")
    assert len(rows) == 5
    by_code = {r["code"]: r for r in rows}
    assert list(by_code.keys()) == ["E1", "E2", "E3", "E4", "E5"]

    e3 = by_code["E3"]
    e5 = by_code["E5"]
    assert abs(e5["psnr"] - 20.7185) < 1e-4
    assert abs(e5["ssim"] - 0.7921) < 1e-4
    assert abs(e5["lpips"] - 0.2167) < 1e-4
    assert abs(e5["flops_g"] - 9.6263) < 1e-4

    reduction_pct = (e3["flops_g"] - e5["flops_g"]) / e3["flops_g"] * 100.0
    assert 22.0 < reduction_pct < 23.5


def test_project_comparison_presets_cover_all_ablation_stories():
    ids = [s["id"] for s in PROJECT_COMPARISON_SCENARIOS]
    assert ids == ["input_vs_e5", "e1_vs_e5", "e2_vs_e4", "e4_vs_e5", "e3_vs_e5"]
    for item in PROJECT_COMPARISON_SCENARIOS:
        assert item["right_key"] in {"e1", "e2", "e3", "e4", "e5"}
        assert item["title"]
        assert item["hypothesis"]


def test_load_niqe_summary_if_ready_returns_none_when_missing(tmp_path: Path):
    assert load_niqe_summary_if_ready(out_root=tmp_path) is None

    fb_file = tmp_path / "committed_summary.json"
    fb_file.write_text('[{"experiment": "e4_ig_nafnet_charb", "num_images": 40, "niqe": 3.6855}]', encoding="utf-8")
    loaded = load_niqe_summary_if_ready(out_root=tmp_path / "empty_out", fallback_path=fb_file)
    assert loaded is not None
    assert loaded[0]["experiment"] == "e4_ig_nafnet_charb"


def test_build_optical_comparator_html_is_offline_accessible_and_escaped():
    left = Image.new("RGB", (120, 80), (15, 18, 22))
    right = Image.new("RGB", (120, 80), (200, 195, 180))

    b64 = image_to_base64_png(left)
    assert len(b64) > 20

    html = build_optical_comparator_html(
        left_img=left,
        right_img=right,
        left_label="Input <script>alert(1)</script>",
        right_label="E5 IG-NAFNet <img src=x onerror=alert(2)>",
        right_highlight=True,
        height_px=520,
    )
    assert "<script>alert(1)</script>" not in html
    assert "<img src=x onerror=alert(2)>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html
    assert 'role="slider"' in html
    assert "ArrowLeft" in html and "ArrowRight" in html
    assert "pixelated" in html
    assert "rgba(0, 0, 0, 0.82)" in html or "rgba(0,0,0,0.82)" in html
