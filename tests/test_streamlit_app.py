from pathlib import Path
import sys

from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo.inference_service as inference_service
import demo.model_registry as model_registry


def _fake_specs(e5_available: bool = True):
    return [
        model_registry.ModelSpec(
            key="e1",
            label="E1 - Zero-DCE (Non-Ref Baseline)",
            config_path=ROOT / "configs" / "e1_zero_dce.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e1_zero_dce" / "best.pth",
            available=False,
        ),
        model_registry.ModelSpec(
            key="e5",
            label="E5 - IG-NAFNet (YCbCr Decoupled)",
            config_path=ROOT / "configs" / "e5_ig_nafnet_ycbcr.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e5_ig_nafnet" / "best.pth",
            available=e5_available,
        ),
    ]


def test_app_renders_empty_state_without_exception(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs(e5_available=False))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()

    assert not at.exception
    rendered_text = "\n".join(el.value for el in at.markdown)
    assert "Unggah foto malam" in rendered_text or "preset" in rendered_text.lower()


def test_app_preset_click_runs_restoration(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs(e5_available=True))

    def fake_restore(image, model_key, gt_image=None, **_kw):
        w, h = image.size
        return {
            "model_key": model_key,
            "model_label": "E5 - IG-NAFNet (YCbCr Decoupled)",
            "restored": Image.new("RGB", (w, h), (190, 190, 190)),
            "input_resized": image.convert("RGB"),
            "latency_ms": 12.5,
            "width": w,
            "height": h,
            "psnr": 20.72 if gt_image is not None else None,
            "ssim": 0.7921 if gt_image is not None else None,
        }

    monkeypatch.setattr(inference_service, "run_restoration", fake_restore)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.sidebar.button) >= 1

    at.sidebar.button[0].click().run()
    assert not at.exception

    metric_values = [m.value for m in at.metric]
    assert any("12.50 ms" in v for v in metric_values)
    assert any("20.72 dB" in v for v in metric_values)


def test_app_displays_friendly_error_when_model_missing(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs(e5_available=False))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    at.sidebar.button[0].click().run()

    assert not at.exception
    rendered_html = "\n".join(el.value for el in at.markdown)
    assert "Bobot" in rendered_html or "belum ditemukan" in rendered_html
