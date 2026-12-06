from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch.nn as nn
import yaml

from models import load_model


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    config_path: Path
    ckpt_path: Path
    available: bool


DEFAULT_MODEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("e1", "E1 - Zero-DCE (Non-Ref Baseline)", "e1_zero_dce.yaml", "e1_zero_dce"),
    ("e2", "E2 - NAFNet-w32 (L1 RGB)", "e2_nafnet_l1.yaml", "e2_nafnet_l1"),
    ("e3", "E3 - Retinexformer (L1 RGB)", "e3_retinexformer_l1.yaml", "e3_retinexformer"),
    ("e4", "E4 - IG-NAFNet (Charbonnier RGB)", "e4_ig_nafnet_charb.yaml", "e4_ig_nafnet_chb"),
    ("e5", "E5 - IG-NAFNet (YCbCr Decoupled)", "e5_ig_nafnet_ycbcr.yaml", "e5_ig_nafnet"),
)

_MODEL_CACHE: dict[tuple[str, str, str], nn.Module] = {}


def clear_model_cache() -> None:
    """Clears loaded weights cache (useful across unit tests and checkpoint swaps)."""
    _MODEL_CACHE.clear()


def list_available_models(
    ckpt_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
) -> list[ModelSpec]:
    """Maps E1-E5 configs and checks whether local best.pth checkpoints exist."""
    ckpt_base = Path(ckpt_root)
    cfg_base = Path(config_root)
    specs: list[ModelSpec] = []
    for key, label, cfg_name, ckpt_dir in DEFAULT_MODEL_SPECS:
        cfg_path = cfg_base / cfg_name
        ckpt_path = ckpt_base / ckpt_dir / "best.pth"
        specs.append(
            ModelSpec(
                key=key,
                label=label,
                config_path=cfg_path,
                ckpt_path=ckpt_path,
                available=cfg_path.is_file() and ckpt_path.is_file(),
            )
        )
    return specs


def get_cached_model(spec: ModelSpec, device: str = "cpu") -> nn.Module:
    """Loads a checkpoint once per (key, resolved ckpt_path, device) tuple."""
    if not spec.ckpt_path.is_file():
        raise FileNotFoundError(f"Bobot model {spec.label} belum ditemukan di: {spec.ckpt_path}")
    if not spec.config_path.is_file():
        raise FileNotFoundError(f"Konfigurasi model {spec.label} tidak ditemukan di: {spec.config_path}")

    cache_key = (spec.key, str(spec.ckpt_path.resolve()), str(device))
    if cache_key not in _MODEL_CACHE:
        cfg = yaml.safe_load(spec.config_path.read_text(encoding="utf-8"))
        _MODEL_CACHE[cache_key] = load_model(cfg, spec.ckpt_path, device=device)
    return _MODEL_CACHE[cache_key]
