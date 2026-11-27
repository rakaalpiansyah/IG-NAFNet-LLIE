from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.color_ops import rgb_to_ycbcr


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()


def _gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size)


class SSIMLossY(nn.Module):
    """Luminance structural dissimilarity loss computed in float32 for AMP safety."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5) -> None:
        super().__init__()
        self.window_size = window_size
        self.register_buffer("window", _gaussian_window(window_size, sigma))

    def forward(self, pred_y: torch.Tensor, target_y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_y.device.type, enabled=False):
            p = pred_y.float()
            t = target_y.float()
            win = self.window.to(device=p.device, dtype=torch.float32)
            pad = self.window_size // 2

            mu1 = F.conv2d(p, win, padding=pad)
            mu2 = F.conv2d(t, win, padding=pad)
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = torch.clamp(F.conv2d(p * p, win, padding=pad) - mu1_sq, min=0.0)
            sigma2_sq = torch.clamp(F.conv2d(t * t, win, padding=pad) - mu2_sq, min=0.0)
            sigma12 = F.conv2d(p * t, win, padding=pad) - mu1_mu2

            c1 = 0.01 ** 2
            c2 = 0.03 ** 2
            num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
            den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
            ssim_map = num / torch.clamp(den, min=1e-8)
            return 1.0 - ssim_map.mean()


def _finite_grad_l1(pred_c: torch.Tensor, target_c: torch.Tensor) -> torch.Tensor:
    dx_p = pred_c[:, :, :, 1:] - pred_c[:, :, :, :-1]
    dx_t = target_c[:, :, :, 1:] - target_c[:, :, :, :-1]
    dy_p = pred_c[:, :, 1:, :] - pred_c[:, :, :-1, :]
    dy_t = target_c[:, :, 1:, :] - target_c[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


class ChromaGradientLoss(nn.Module):
    def forward(
        self, pred_cb: torch.Tensor, pred_cr: torch.Tensor, target_cb: torch.Tensor, target_cr: torch.Tensor
    ) -> torch.Tensor:
        return _finite_grad_l1(pred_cb.float(), target_cb.float()) + _finite_grad_l1(
            pred_cr.float(), target_cr.float()
        )


class YCbCrDecoupledLoss(nn.Module):
    """Combines RGB Charbonnier, luminance SSIM, and chrominance gradient L1."""

    def __init__(
        self, w_charb: float = 1.0, alpha_y: float = 0.1, beta_cbcr: float = 0.05, eps: float = 1e-3
    ) -> None:
        super().__init__()
        self.w_charb = w_charb
        self.alpha_y = alpha_y
        self.beta_cbcr = beta_cbcr
        self.charb = CharbonnierLoss(eps=eps)
        self.ssim_y = SSIMLossY()
        self.chroma_grad = ChromaGradientLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        y_p, cb_p, cr_p = rgb_to_ycbcr(p)
        y_t, cb_t, cr_t = rgb_to_ycbcr(t)
        return (
            self.w_charb * self.charb(p, t)
            + self.alpha_y * self.ssim_y(y_p, y_t)
            + self.beta_cbcr * self.chroma_grad(cb_p, cr_p, cb_t, cr_t)
        )


class _SpatialConsistencyLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kernels = [
            torch.tensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]], dtype=torch.float32),
            torch.tensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]], dtype=torch.float32),
            torch.tensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32),
            torch.tensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=torch.float32),
        ]
        self.register_buffer("kernels", torch.stack(kernels, dim=0).unsqueeze(1))

    def forward(self, org: torch.Tensor, enh: torch.Tensor) -> torch.Tensor:
        k = self.kernels.to(device=org.device, dtype=torch.float32)
        org_mean = org.float().mean(dim=1, keepdim=True)
        enh_mean = enh.float().mean(dim=1, keepdim=True)
        pool_k = max(1, min(4, org_mean.shape[-2], org_mean.shape[-1]))
        d_org = F.conv2d(F.avg_pool2d(org_mean, pool_k), k, padding=1)
        d_enh = F.conv2d(F.avg_pool2d(enh_mean, pool_k), k, padding=1)
        return ((d_org - d_enh) ** 2).mean()


class ZeroDCELoss(nn.Module):
    """Four non-reference losses from Zero-DCE (Guo et al., CVPR 2020)."""

    def __init__(
        self,
        w_spa: float = 1.0,
        w_exp: float = 10.0,
        patch_size: int = 16,
        mean_val: float = 0.6,
        w_col: float = 5.0,
        w_tva: float = 200.0,
    ) -> None:
        super().__init__()
        self.w_spa = w_spa
        self.w_exp = w_exp
        self.patch_size = patch_size
        self.mean_val = mean_val
        self.w_col = w_col
        self.w_tva = w_tva
        self.spa = _SpatialConsistencyLoss()

    def forward(self, low: torch.Tensor, enhanced: torch.Tensor, curves: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=enhanced.device.type, enabled=False):
            enh = enhanced.float()
            lo = low.float()
            crv = curves.float()

            l_spa = self.spa(lo, enh)

            y_mean = enh.mean(dim=1, keepdim=True)
            eff_ps = max(1, min(self.patch_size, y_mean.shape[-2], y_mean.shape[-1]))
            pooled = F.avg_pool2d(y_mean, eff_ps)
            l_exp = ((pooled - self.mean_val) ** 2).mean()

            mean_rgb = enh.mean(dim=(-2, -1))
            drg = (mean_rgb[:, 0] - mean_rgb[:, 1]) ** 2
            drb = (mean_rgb[:, 0] - mean_rgb[:, 2]) ** 2
            dgb = (mean_rgb[:, 1] - mean_rgb[:, 2]) ** 2
            l_col = torch.sqrt(drg + drb + dgb + 1e-6).mean()

            b, c, h, w = crv.shape
            h_tv = ((crv[:, :, 1:, :] - crv[:, :, :-1, :]) ** 2).sum() / max(1, (h - 1) * w)
            w_tv = ((crv[:, :, :, 1:] - crv[:, :, :, :-1]) ** 2).sum() / max(1, h * (w - 1))
            l_tva = 2.0 * (h_tv + w_tv) / max(1, b * c)

            return self.w_spa * l_spa + self.w_exp * l_exp + self.w_col * l_col + self.w_tva * l_tva


def build_loss(cfg: dict[str, Any]) -> nn.Module:
    lcfg = cfg.get("loss", cfg)
    ltype = lcfg["type"].lower()
    if ltype == "ycbcr_decoupled":
        return YCbCrDecoupledLoss(
            w_charb=lcfg.get("w_charb", 1.0),
            alpha_y=lcfg.get("alpha_y", 0.1),
            beta_cbcr=lcfg.get("beta_cbcr", 0.05),
            eps=lcfg.get("eps", 1e-3),
        )
    if ltype == "charbonnier":
        return CharbonnierLoss(eps=lcfg.get("eps", 1e-3))
    if ltype == "l1":
        return nn.L1Loss()
    if ltype == "zero_dce":
        return ZeroDCELoss(
            w_spa=lcfg.get("w_spa", 1.0),
            w_exp=lcfg.get("w_exp", 10.0),
            patch_size=lcfg.get("patch_size_exp", 16),
            mean_val=lcfg.get("mean_val", 0.6),
            w_col=lcfg.get("w_col", 5.0),
            w_tva=lcfg.get("w_tva", 200.0),
        )
    raise ValueError(f"Unsupported loss type: {ltype}")
