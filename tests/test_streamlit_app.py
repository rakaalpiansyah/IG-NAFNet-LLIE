from pathlib import Path
import sys

from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo.inference_service as inference_service
import demo.model_registry as model_registry


def _fake_specs(available_keys: set[str]):
    return [
        model_registry.ModelSpec(
            key="e1",
            label="E1 - Zero-DCE (Non-Ref Baseline)",
            config_path=ROOT / "configs" / "e1_zero_dce.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e1_zero_dce" / "best.pth",
            available=("e1" in available_keys),
        ),
        model_registry.ModelSpec(
            key="e2",
            label="E2 - NAFNet-w32 (L1 RGB)",
            config_path=ROOT / "configs" / "e2_nafnet_l1.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e2_nafnet_l1" / "best.pth",
            available=("e2" in available_keys),
        ),
        model_registry.ModelSpec(
            key="e3",
            label="E3 - Retinexformer (L1 RGB)",
            config_path=ROOT / "configs" / "e3_retinexformer_l1.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e3_retinexformer" / "best.pth",
            available=("e3" in available_keys),
        ),
        model_registry.ModelSpec(
            key="e4",
            label="E4 - IG-NAFNet (Charbonnier RGB)",
            config_path=ROOT / "configs" / "e4_ig_nafnet_charb.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e4_ig_nafnet_chb" / "best.pth",
            available=("e4" in available_keys),
        ),
        model_registry.ModelSpec(
            key="e5",
            label="E5 - IG-NAFNet (YCbCr Decoupled)",
            config_path=ROOT / "configs" / "e5_ig_nafnet_ycbcr.yaml",
            ckpt_path=ROOT / "outputs" / "minggu14" / "e5_ig_nafnet" / "best.pth",
            available=("e5" in available_keys),
        ),
    ]


def test_app_renders_empty_state_and_ablation_tab_without_exception(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs(set()))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()

    assert not at.exception
    rendered_html = "\n".join(el.value for el in at.markdown)
    assert "Restorasi Simultan" in rendered_html
    assert "20.7185" in "\n".join(str(t.value) for t in at.table)


def test_app_preset_click_renders_telemetry_and_optical_viewer(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs({"e3", "e5"}))

    def fake_restore(image, model_key, gt_image=None, **_kw):
        w, h = image.size
        psnr_val = 25.89 if model_key == "e5" else 24.00
        ssim_val = 0.9009 if model_key == "e5" else 0.8689
        return {
            "model_key": model_key,
            "model_label": f"Mock {model_key}",
            "restored": Image.new("RGB", (w, h), (190, 190, 190)),
            "input_resized": image.convert("RGB"),
            "latency_ms": 12.5,
            "width": w,
            "height": h,
            "psnr": psnr_val if gt_image is not None else None,
            "ssim": ssim_val if gt_image is not None else None,
        }

    monkeypatch.setattr(inference_service, "run_restoration", fake_restore)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    at.sidebar.button[0].click().run()
    assert not at.exception

    rendered_html = "\n".join(el.value for el in at.markdown)
    assert "12.5 ms" in rendered_html
    assert "25.89 dB" in rendered_html
    assert "0.9009" in rendered_html
    assert "3.23M / 9.63G" in rendered_html

    # Switch to Head-to-Head scenario 5 (E3 vs E5) and verify delta PSNR renders
    e3_vs_e5_choice = at.sidebar.selectbox[0].options[4]
    at.sidebar.selectbox[0].select(e3_vs_e5_choice).run()
    assert not at.exception
    rendered_after = "\n".join(el.value for el in at.markdown)
    assert "+1.89 dB vs Kiri" in rendered_after


def test_app_displays_friendly_error_when_model_missing(monkeypatch):
    monkeypatch.setattr(model_registry, "list_available_models", lambda **_kw: _fake_specs(set()))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
    at.run()
    at.sidebar.button[0].click().run()

    assert not at.exception
    rendered_html = "\n".join(el.value for el in at.markdown)
    assert "Bobot lokal" in rendered_html or "belum ditemukan" in rendered_html
