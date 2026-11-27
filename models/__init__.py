from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from data.lol_dataset import pad_to_multiple, unpad_tensor
from models.baselines.nafnet import NAFNet
from models.ig_nafnet import IG_NAFNet


def build_model(cfg: dict[str, Any]) -> nn.Module:
    mcfg = cfg.get("model", cfg)
    mtype = mcfg["type"].lower()
    if mtype == "ig_nafnet":
        return IG_NAFNet(
            img_channel=mcfg.get("in_channels", 3),
            width=mcfg.get("width", 32),
            middle_blk_num=mcfg.get("middle_blk_num", 4),
            enc_blk_nums=tuple(mcfg.get("enc_blk_nums", (2, 2, 4))),
            dec_blk_nums=tuple(mcfg.get("dec_blk_nums", (2, 2, 2))),
            prior_channels=mcfg.get("prior_channels", 32),
        )
    if mtype == "nafnet":
        return NAFNet(
            img_channel=mcfg.get("in_channels", 3),
            width=mcfg.get("width", 32),
            middle_blk_num=mcfg.get("middle_blk_num", 4),
            enc_blk_nums=tuple(mcfg.get("enc_blk_nums", (2, 2, 4))),
            dec_blk_nums=tuple(mcfg.get("dec_blk_nums", (2, 2, 2))),
        )
    raise ValueError(f"Unsupported model type: {mtype}")


def load_model(cfg: dict[str, Any], ckpt_path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("model") or payload.get("state_dict") or payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def enhance_image(model: nn.Module, tensor: torch.Tensor, pad_mod: int = 8) -> torch.Tensor:
    model.eval()
    was_3d = tensor.ndim == 3
    x = tensor.unsqueeze(0) if was_3d else tensor
    padded, orig_hw = pad_to_multiple(x, multiple=pad_mod)
    out = model(padded)
    if isinstance(out, tuple):
        out = out[0]
    restored = unpad_tensor(out, orig_hw).clamp(0.0, 1.0)
    return restored.squeeze(0) if was_3d else restored


__all__ = ["IG_NAFNet", "NAFNet", "build_model", "load_model", "enhance_image"]
