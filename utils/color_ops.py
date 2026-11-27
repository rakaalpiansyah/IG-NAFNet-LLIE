from __future__ import annotations

import torch


def rgb_to_ycbcr(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable BT.601 conversion from normalized RGB [0, 1] to (Y, Cb, Cr)."""
    r = rgb[:, 0:1, :, :]
    g = rgb[:, 1:2, :, :]
    b = rgb[:, 2:3, :, :]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500 * b + 0.5
    cr = 0.500 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr
