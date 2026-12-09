from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

from demo.model_registry import get_cached_model, list_available_models
from models import enhance_image
from utils.metrics import compute_psnr, compute_ssim


def validate_and_resize_pil(image: Image.Image, max_side: int = 1280) -> Image.Image:
    """Normalizes input PIL image to RGB and caps dimensions for interactive speed."""
    if not isinstance(image, Image.Image):
        raise ValueError("Masukan harus berupa objek citra PIL yang sah.")
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensi citra tidak valid: {w} x {h}.")

    rgb = image.convert("RGB")
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return rgb


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    t = tensor.detach().cpu().float().clamp(0.0, 1.0)
    if t.ndim == 4:
        t = t[0]
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def run_restoration(
    image: Image.Image,
    model_key: str,
    gt_image: Image.Image | None = None,
    ckpt_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
    max_side: int = 1280,
    device: str = "cpu",
) -> dict[str, Any]:
    """Runs single-image restoration via shared contracts and computes real metrics."""
    specs = {s.key: s for s in list_available_models(ckpt_root=ckpt_root, config_root=config_root)}
    if model_key not in specs:
        raise ValueError(f"Kunci skenario model tidak dikenal: {model_key}.")

    spec = specs[model_key]
    model = get_cached_model(spec, device=device)

    input_rgb = validate_and_resize_pil(image, max_side=max_side)
    inp_tensor = pil_to_tensor(input_rgb).to(device)

    t0 = time.perf_counter()
    out_tensor = enhance_image(model, inp_tensor, pad_mod=8)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    restored_pil = tensor_to_pil(out_tensor)
    psnr_val: float | None = None
    ssim_val: float | None = None
    if gt_image is not None:
        gt_rgb = gt_image.convert("RGB")
        if gt_rgb.size != input_rgb.size:
            gt_rgb = gt_rgb.resize(input_rgb.size, Image.Resampling.LANCZOS)
        gt_tensor = pil_to_tensor(gt_rgb).to(device)
        psnr_val = round(compute_psnr(out_tensor, gt_tensor), 4)
        ssim_val = round(compute_ssim(out_tensor, gt_tensor), 4)

    w, h = restored_pil.size
    return {
        "model_key": spec.key,
        "model_label": spec.label,
        "restored": restored_pil,
        "input_resized": input_rgb,
        "latency_ms": round(float(latency_ms), 2),
        "width": w,
        "height": h,
        "psnr": psnr_val,
        "ssim": ssim_val,
    }


def list_demo_presets(preset_root: Path = Path("assets/demo_presets")) -> list[dict[str, Any]]:
    """Discovers offline preset test images paired with optional ground-truth frames."""
    root = Path(preset_root)
    if not root.is_dir():
        return []

    candidates = [
        (
            "lol_bookshelf",
            "LOL-v1 Bookshelf (eval15 Indoor)",
            "Pasangan uji resmi LOL-v1 eval15 dengan tekstur detail & warna netral.",
            "lol_bookshelf_low.png",
            "lol_bookshelf_gt.png",
        ),
        (
            "lol_kitchen",
            "LOL-v1 Kitchen (Val Gelap Ekstrem)",
            "Adegan dapur minim cahaya pekat dengan refleksi pintu kaca.",
            "lol_kitchen_low.png",
            "lol_kitchen_gt.png",
        ),
        (
            "highlight_780",
            "Kasus Batas Highlight (eval15 780)",
            "Adegan aula dengan sorotan jendela terang dan teks kecil di bayangan.",
            "highlight_780_low.png",
            "highlight_780_gt.png",
        ),
    ]

    presets: list[dict[str, Any]] = []
    for pid, name, desc, low_file, gt_file in candidates:
        low_path = root / low_file
        if low_path.is_file():
            gt_path = root / gt_file
            presets.append(
                {
                    "id": pid,
                    "name": name,
                    "description": desc,
                    "low_path": low_path,
                    "gt_path": gt_path if gt_path.is_file() else None,
                }
            )

    for ext in (".jpg", ".jpeg", ".png"):
        unpaired_path = root / f"unpaired_real_sample{ext}"
        if unpaired_path.is_file():
            presets.append(
                {
                    "id": "unpaired_real",
                    "name": "Uji Dunia Nyata Unpaired (LIME/DICM)",
                    "description": "Sampel gelap dunia nyata tanpa ground-truth dari benchmark unpaired publik.",
                    "low_path": unpaired_path,
                    "gt_path": None,
                }
            )
            break

    for ext in (".jpg", ".jpeg", ".png"):
        phone_path = root / f"smartphone_night_sample{ext}"
        if phone_path.is_file():
            presets.append(
                {
                    "id": "smartphone_night",
                    "name": "Foto Malam Smartphone Tim",
                    "description": "Sampel uji lapangan kamera smartphone tanpa ground-truth.",
                    "low_path": phone_path,
                    "gt_path": None,
                }
            )
            break

    return presets
