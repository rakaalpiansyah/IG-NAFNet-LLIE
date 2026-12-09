from pathlib import Path
import sys

from PIL import Image
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference_service import (
    list_demo_presets,
    run_restoration,
    validate_and_resize_pil,
)
from demo.model_registry import (
    clear_model_cache,
    get_cached_model,
    list_available_models,
)
from models import build_model


def _save_tiny_e5_ckpt(ckpt_root: Path) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / "e5_ig_nafnet_ycbcr.yaml").read_text(encoding="utf-8"))
    model = build_model(cfg)
    target = ckpt_root / "e5_ig_nafnet" / "best.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, target)
    return target


def test_list_available_models_marks_missing_checkpoints(tmp_path: Path):
    specs = list_available_models(ckpt_root=tmp_path, config_root=ROOT / "configs")
    assert [s.key for s in specs] == ["e1", "e2", "e3", "e4", "e5"]
    assert all(not s.available for s in specs)

    _save_tiny_e5_ckpt(tmp_path)
    specs_after = list_available_models(ckpt_root=tmp_path, config_root=ROOT / "configs")
    by_key = {s.key: s for s in specs_after}
    assert by_key["e5"].available is True
    assert by_key["e1"].available is False


def test_get_cached_model_hits_cache_and_raises_on_missing(tmp_path: Path):
    clear_model_cache()
    _save_tiny_e5_ckpt(tmp_path)
    specs = {s.key: s for s in list_available_models(ckpt_root=tmp_path, config_root=ROOT / "configs")}

    m1 = get_cached_model(specs["e5"], device="cpu")
    m2 = get_cached_model(specs["e5"], device="cpu")
    assert m1 is m2

    with pytest.raises(FileNotFoundError):
        get_cached_model(specs["e1"], device="cpu")


def test_validate_and_resize_pil_caps_max_side():
    big = Image.new("RGBA", (2560, 1440), (40, 60, 80, 255))
    resized = validate_and_resize_pil(big, max_side=1280)
    assert resized.mode == "RGB"
    assert resized.size == (1280, 720)

    with pytest.raises(ValueError):
        validate_and_resize_pil(Image.new("RGB", (0, 100)))


def test_run_restoration_end_to_end_with_synthetic_ckpt(tmp_path: Path):
    clear_model_cache()
    _save_tiny_e5_ckpt(tmp_path)

    low = Image.new("RGB", (131, 197), (25, 30, 35))
    gt = Image.new("RGB", (131, 197), (180, 185, 190))

    res_no_gt = run_restoration(
        low,
        model_key="e5",
        gt_image=None,
        ckpt_root=tmp_path,
        config_root=ROOT / "configs",
    )
    assert isinstance(res_no_gt["restored"], Image.Image)
    assert res_no_gt["restored"].size == (131, 197)
    assert res_no_gt["latency_ms"] > 0.0
    assert (res_no_gt["width"], res_no_gt["height"]) == (131, 197)
    assert res_no_gt["psnr"] is None
    assert res_no_gt["ssim"] is None

    res_with_gt = run_restoration(
        low,
        model_key="e5",
        gt_image=gt,
        ckpt_root=tmp_path,
        config_root=ROOT / "configs",
    )
    assert isinstance(res_with_gt["psnr"], float)
    assert 0.0 <= res_with_gt["ssim"] <= 1.0


def test_list_demo_presets_loads_real_offline_presets(tmp_path: Path):
    presets = list_demo_presets(preset_root=ROOT / "assets" / "demo_presets")
    assert len(presets) >= 2
    for p in presets:
        assert Path(p["low_path"]).is_file()
        assert Image.open(p["low_path"]).size[0] > 0
        if p["gt_path"] is not None:
            assert Path(p["gt_path"]).is_file()
            assert Image.open(p["gt_path"]).size == Image.open(p["low_path"]).size

    # Verify curated real unpaired preset is present and has no GT
    assert any(item["id"] == "unpaired_real" and item["gt_path"] is None for item in presets)

    # Also verify optional smartphone sample discovery when provided
    Image.new("RGB", (64, 64), (10, 15, 20)).save(tmp_path / "smartphone_night_sample.jpg")
    presets_phone = list_demo_presets(preset_root=tmp_path)
    assert any(item["id"] == "smartphone_night" and item["gt_path"] is None for item in presets_phone)

    Image.new("RGB", (64, 64), (12, 16, 22)).save(tmp_path / "unpaired_real_sample.jpg")
    presets_unpaired = list_demo_presets(preset_root=tmp_path)
    assert any(item["id"] == "unpaired_real" and item["gt_path"] is None for item in presets_unpaired)
