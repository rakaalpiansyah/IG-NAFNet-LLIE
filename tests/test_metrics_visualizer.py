from pathlib import Path
import torch

from models.ig_nafnet import IG_NAFNet
from utils.metrics import (
    compute_lpips,
    compute_niqe,
    compute_psnr,
    compute_ssim,
    profile_model,
)
from utils.visualizer import plot_training_curves, save_zoom_comparison_grid


def test_psnr_ssim_and_injected_perceptual_metrics():
    target = torch.rand(1, 3, 48, 48)
    close = (target + 0.01).clamp(0.0, 1.0)
    far = (1.0 - target).clamp(0.0, 1.0)

    assert compute_psnr(close, target) > compute_psnr(far, target)
    assert 0.90 < compute_ssim(close, target) <= 1.0
    assert compute_ssim(close, target) > compute_ssim(far, target)

    fake_lpips = lambda p, t: torch.abs(p - t).mean()
    assert compute_lpips(close, target, lpips_fn=fake_lpips) >= 0.0

    fake_niqe = lambda img: img.std() * 5.0
    assert compute_niqe(target, niqe_fn=fake_niqe) > 0.0


def test_profile_model_outputs():
    model = IG_NAFNet()
    stats = profile_model(model, input_hw=(64, 64), device="cpu", warmup=1, runs=2)
    assert stats["params_m"] > 0.0
    assert stats["flops_g"] > 0.0
    assert stats["latency_ms"] > 0.0


def test_plot_training_curves_and_zoom_grid(tmp_path: Path):
    csv_path = tmp_path / "history.csv"
    csv_path.write_text(
        "epoch,train_loss,val_loss,val_psnr\n1,0.50,0.45,16.2\n2,0.32,0.29,19.4\n",
        encoding="utf-8",
    )
    curve_png = plot_training_curves(csv_path, tmp_path / "curves.png")
    assert curve_png.is_file() and curve_png.stat().st_size > 1000

    samples = [
        {"label": "Input", "image": torch.rand(3, 64, 64)},
        {"label": "NAFNet", "image": torch.rand(3, 64, 64)},
        {"label": "IG-NAFNet", "image": torch.rand(3, 64, 64), "highlight": True},
        {"label": "GT", "image": torch.rand(3, 64, 64)},
    ]
    grid_png = save_zoom_comparison_grid(samples, tmp_path / "zoom.png", zoom_factor=3)
    assert grid_png.is_file() and grid_png.stat().st_size > 1000
