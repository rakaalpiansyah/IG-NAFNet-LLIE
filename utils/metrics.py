from __future__ import annotations

import copy
import math
import time
from typing import Any

import torch
import torch.nn as nn
from thop import profile

from utils.losses import SSIMLossY

_SSIM_EVAL = SSIMLossY(window_size=11, sigma=1.5)


def _ensure_4d(t: torch.Tensor) -> torch.Tensor:
    return t.unsqueeze(0) if t.ndim == 3 else t


@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = _ensure_4d(pred).detach().double().clamp(0.0, 1.0)
    t = _ensure_4d(target).detach().double().clamp(0.0, 1.0)
    mse = float(((p - t) ** 2).mean().item())
    if mse < 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


@torch.no_grad()
def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = _ensure_4d(pred).detach().float().clamp(0.0, 1.0)
    t = _ensure_4d(target).detach().float().clamp(0.0, 1.0)
    b, c, h, w = p.shape
    loss_val = _SSIM_EVAL(p.reshape(b * c, 1, h, w), t.reshape(b * c, 1, h, w))
    return float(max(0.0, min(1.0, 1.0 - float(loss_val.item()))))


@torch.no_grad()
def compute_lpips(pred: torch.Tensor, target: torch.Tensor, lpips_fn: Any = None) -> float:
    p = _ensure_4d(pred).detach().float().clamp(0.0, 1.0)
    t = _ensure_4d(target).detach().float().clamp(0.0, 1.0)
    if lpips_fn is None:
        import lpips

        fn = lpips.LPIPS(net="alex").to(p.device).eval()
        val = fn(p * 2.0 - 1.0, t * 2.0 - 1.0)
    else:
        val = lpips_fn(p * 2.0 - 1.0, t * 2.0 - 1.0)
    return float(val.mean().item())


@torch.no_grad()
def compute_niqe(image: torch.Tensor, niqe_fn: Any = None) -> float:
    img = _ensure_4d(image).detach().float().clamp(0.0, 1.0)
    if niqe_fn is None:
        try:
            import pyiqa
        except ImportError as exc:
            raise RuntimeError(
                "pyiqa is required for NIQE evaluation (install via `pip install pyiqa` or pass --no-niqe)."
            ) from exc
        fn = pyiqa.create_metric("niqe", device=img.device)
        val = fn(img)
    else:
        val = niqe_fn(img)
    return float(val.mean().item()) if isinstance(val, torch.Tensor) else float(val)


@torch.no_grad()
def profile_model(
    model: nn.Module,
    input_hw: tuple[int, int] = (256, 256),
    device: str = "cpu",
    warmup: int = 2,
    runs: int = 5,
) -> dict[str, float]:
    # Deepcopy avoids leaving thop total_ops buffers attached to the live model state_dict.
    clone = copy.deepcopy(model).to(device).eval()
    dummy = torch.randn(1, 3, input_hw[0], input_hw[1], device=device)
    macs, _ = profile(clone, inputs=(dummy,), verbose=False)
    params_m = sum(p.numel() for p in clone.parameters()) / 1e6

    for _ in range(warmup):
        _ = clone(dummy)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = clone(dummy)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, runs)

    return {
        "params_m": float(params_m),
        "flops_g": float(macs / 1e9),
        "latency_ms": float(elapsed_ms),
    }
