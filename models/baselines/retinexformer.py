from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ig_nafnet import IlluminationEstimator, LayerNorm2d


class IGMSA(nn.Module):
    """Illumination-Guided Multi-head Self-Attention across channels (Cai et al., ICCV 2023)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim_head = max(1, dim // num_heads)
        inner = self.dim_head * num_heads
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.rescale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.proj = nn.Linear(inner, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(inner, inner, kernel_size=3, padding=1, groups=inner, bias=True),
            nn.GELU(),
            nn.Conv2d(inner, dim, kernel_size=3, padding=1, groups=1, bias=True),
        )

    def forward(self, x_in: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_in.shape
        n = h * w
        x = x_in.flatten(2).transpose(1, 2)
        illu = illu_fea.flatten(2).transpose(1, 2)

        q = self.to_q(x).view(b, n, self.num_heads, self.dim_head).permute(0, 2, 3, 1)
        k = self.to_k(x).view(b, n, self.num_heads, self.dim_head).permute(0, 2, 3, 1)
        v_raw = self.to_v(x) * illu
        v = v_raw.view(b, n, self.num_heads, self.dim_head).permute(0, 2, 3, 1)

        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.rescale
        attn = attn.softmax(dim=-1)
        out_heads = torch.matmul(attn, v).permute(0, 1, 3, 2).reshape(b, n, -1)
        out_spatial = self.proj(out_heads).transpose(1, 2).view(b, c, h, w)
        out_pos = self.pos_emb(v_raw.transpose(1, 2).view(b, -1, h, w))
        return out_spatial + out_pos


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        hidden = dim * mult
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IGAB(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        LayerNorm2d(dim),
                        IGMSA(dim, num_heads=num_heads),
                        LayerNorm2d(dim),
                        FeedForward(dim, mult=4),
                    ]
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        for norm1, attn, norm2, ffn in self.blocks:
            x = x + attn(norm1(x), illu_fea)
            x = x + ffn(norm2(x))
        return x


class DenoiserUNet(nn.Module):
    def __init__(
        self, in_dim: int = 3, out_dim: int = 3, dim: int = 32, num_blocks: tuple[int, ...] = (1, 1, 2)
    ) -> None:
        super().__init__()
        self.embedding = nn.Conv2d(in_dim, dim, 3, padding=1, bias=False)
        self.enc1 = IGAB(dim, num_heads=1, num_blocks=num_blocks[0])
        self.down1 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1, bias=False)
        self.illu_down1 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1, bias=False)

        self.enc2 = IGAB(dim * 2, num_heads=2, num_blocks=num_blocks[1])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1, bias=False)
        self.illu_down2 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1, bias=False)

        self.bottleneck = IGAB(dim * 4, num_heads=4, num_blocks=num_blocks[2])

        self.up2 = nn.ConvTranspose2d(dim * 4, dim * 2, stride=2, kernel_size=2)
        self.fuse2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.dec2 = IGAB(dim * 2, num_heads=2, num_blocks=num_blocks[1])

        self.up1 = nn.ConvTranspose2d(dim * 2, dim, stride=2, kernel_size=2)
        self.fuse1 = nn.Conv2d(dim * 2, dim, 1, bias=False)
        self.dec1 = IGAB(dim, num_heads=1, num_blocks=num_blocks[0])

        self.mapping = nn.Conv2d(dim, out_dim, 3, padding=1, bias=False)

    def forward(self, x_lu: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        f1 = self.enc1(self.embedding(x_lu), illu_fea)
        illu2 = self.illu_down1(illu_fea)
        f2 = self.enc2(self.down1(f1), illu2)
        illu3 = self.illu_down2(illu2)
        fb = self.bottleneck(self.down2(f2), illu3)

        d2 = self.dec2(self.fuse2(torch.cat([self.up2(fb), f2], dim=1)), illu2)
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(d2), f1], dim=1)), illu_fea)
        return self.mapping(d1) + x_lu


class Retinexformer(nn.Module):
    """Self-contained One-stage Retinex-based Transformer (Cai et al., ICCV 2023)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 32,
        stage: int = 1,
        num_blocks: tuple[int, ...] = (1, 1, 2),
    ) -> None:
        super().__init__()
        self.stage = stage
        self.estimator = IlluminationEstimator(prior_channels=n_feat)
        self.denoiser = DenoiserUNet(
            in_dim=in_channels, out_dim=out_channels, dim=n_feat, num_blocks=num_blocks
        )

    def forward(self, x_low: torch.Tensor) -> torch.Tensor:
        out = x_low
        for _ in range(self.stage):
            i_lu, illu_fea = self.estimator(out)
            out = self.denoiser(i_lu, illu_fea)
        return out
