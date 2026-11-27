from __future__ import annotations

import torch
import torch.nn as nn


class ZeroDCE(nn.Module):
    """DCE-Net 7-layer symmetric CNN predicting pixel-wise LE curves (Guo et al., CVPR 2020)."""

    def __init__(self, in_channels: int = 3, num_filters: int = 32, iterations: int = 8) -> None:
        super().__init__()
        self.iterations = iterations
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(in_channels, num_filters, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(num_filters * 2, num_filters, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(num_filters * 2, num_filters, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(num_filters * 2, in_channels * iterations, 3, 1, 1, bias=True)

    def forward(
        self, x: torch.Tensor, return_curves: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        out = x
        for r in curves.split(x.shape[1], dim=1):
            out = out + r * (out * out - out)

        if return_curves:
            return out, curves
        return out
