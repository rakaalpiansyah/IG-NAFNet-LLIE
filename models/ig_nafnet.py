from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm over 2D feature maps [B, C, H, W]."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SCA(nn.Module):
    """Simplified Channel Attention without heavy non-linearities."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv(self.pool(x))


class IlluminationEstimator(nn.Module):
    """Estimates light-up features I_lu and multi-channel spatial prior L_prior."""

    def __init__(self, prior_channels: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(4, prior_channels, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(
            prior_channels, prior_channels, kernel_size=5, padding=2, groups=prior_channels, bias=True
        )
        self.conv2 = nn.Conv2d(prior_channels, 3, kernel_size=1, bias=True)

    def forward(self, x_low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean_c = x_low.mean(dim=1, keepdim=True)
        feat = self.conv1(torch.cat([x_low, mean_c], dim=1))
        l_prior = self.depth_conv(feat)
        gain_map = self.conv2(l_prior)
        i_lu = x_low * gain_map + x_low
        return i_lu, l_prior


class IlluminationGate(nn.Module):
    """Modulates features via zero-initialized spatial scale and shift from L_prior."""

    def __init__(self, channels: int, prior_channels: int = 32) -> None:
        super().__init__()
        self.proj = nn.Conv2d(prior_channels, channels * 2, kernel_size=1, bias=True)
        # Start as identity so early training tracks standard NAFNet stability.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, l_prior: torch.Tensor) -> torch.Tensor:
        if l_prior.shape[-2:] != feat.shape[-2:]:
            l_prior = F.adaptive_avg_pool2d(l_prior, feat.shape[-2:])
        gamma, beta = self.proj(l_prior).chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class IG_NAFBlock(nn.Module):
    def __init__(self, channels: int, prior_channels: int = 32, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_ch = channels * dw_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.illum_gate = IlluminationGate(dw_ch // 2, prior_channels=prior_channels)
        self.sca = SCA(dw_ch // 2)
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, bias=True)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        ffn_ch = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, l_prior: torch.Tensor) -> torch.Tensor:
        y = self.sg(self.conv2(self.conv1(self.norm1(x))))
        y = self.illum_gate(y, l_prior)
        y = self.conv3(self.sca(y))
        x = x + y * self.beta
        ffn = self.conv5(self.sg(self.conv4(self.norm2(x))))
        return x + ffn * self.gamma


class IG_NAFNet(nn.Module):
    """Illumination-Guided 3-scale U-Net with SimpleGate and SCA blocks."""

    def __init__(
        self,
        img_channel: int = 3,
        width: int = 32,
        middle_blk_num: int = 4,
        enc_blk_nums: tuple[int, ...] = (2, 2, 4),
        dec_blk_nums: tuple[int, ...] = (2, 2, 2),
        prior_channels: int = 32,
    ) -> None:
        super().__init__()
        self.estimator = IlluminationEstimator(prior_channels=prior_channels)
        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.ModuleList([IG_NAFBlock(chan, prior_channels) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2

        self.middle_blks = nn.ModuleList([IG_NAFBlock(chan, prior_channels) for _ in range(middle_blk_num)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.ModuleList([IG_NAFBlock(chan, prior_channels) for _ in range(num)]))

    def forward(self, x_low: torch.Tensor) -> torch.Tensor:
        i_lu, l_prior = self.estimator(x_low)
        x = self.intro(i_lu)

        encs: list[torch.Tensor] = []
        for blocks, down in zip(self.encoders, self.downs):
            for blk in blocks:
                x = blk(x, l_prior)
            encs.append(x)
            x = down(x)

        for blk in self.middle_blks:
            x = blk(x, l_prior)

        for up, blocks, enc_skip in zip(self.ups, self.decoders, reversed(encs)):
            x = up(x) + enc_skip
            for blk in blocks:
                x = blk(x, l_prior)

        return self.ending(x) + x_low
