from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_training_curves(history_csv: str | Path, out_path: str | Path) -> Path:
    """Plots dark-optics training/validation loss and PSNR curves from history CSV."""
    csv_path = Path(history_csv)
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    val_psnr = [float(r["val_psnr"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor="#000000")
    for ax in axes:
        ax.set_facecolor("#000000")
        ax.tick_params(colors="#CCCCCC", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#2A2F3A")
        ax.grid(color="#1C2029", linestyle="--", linewidth=0.6)

    axes[0].plot(epochs, train_loss, color="#7CC4FA", linewidth=2.0, label="Train Loss")
    axes[0].plot(epochs, val_loss, color="#FFFFFF", linewidth=1.8, linestyle="--", label="Val Loss")
    axes[0].set_title("Loss Konvergensi", color="#FFFFFF", fontsize=11, pad=10)
    axes[0].set_xlabel("Epoch", color="#AAAAAA")
    axes[0].legend(facecolor="#0A0C10", edgecolor="#2A2F3A", labelcolor="#FFFFFF")

    axes[1].plot(epochs, val_psnr, color="#F5C451", linewidth=2.2, label="Val PSNR (dB)")
    axes[1].set_title("PSNR Validasi (50 Citra)", color="#FFFFFF", fontsize=11, pad=10)
    axes[1].set_xlabel("Epoch", color="#AAAAAA")
    axes[1].legend(facecolor="#0A0C10", edgecolor="#2A2F3A", labelcolor="#FFFFFF")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.5)
    fig.savefig(out, dpi=180, facecolor="#000000")
    plt.close(fig)
    return out


def _to_hwc_uint8(tensor: torch.Tensor) -> np.ndarray:
    t = tensor.detach().cpu().float().clamp(0.0, 1.0)
    if t.ndim == 4:
        t = t[0]
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def save_zoom_comparison_grid(
    samples: list[dict[str, Any]],
    out_path: str | Path,
    crop_box: tuple[int, int, int, int] | None = None,
    zoom_factor: int = 3,
) -> Path:
    """Renders side-by-side full frame + zoomed crop inspection strip on #000000 canvas."""
    n = len(samples)
    if n == 0:
        raise ValueError("samples must not be empty")

    first = _to_hwc_uint8(samples[0]["image"])
    h, w, _ = first.shape
    if crop_box is None:
        ch = max(8, h // max(2, zoom_factor))
        cw = max(8, w // max(2, zoom_factor))
        y0 = max(0, (h - ch) // 2)
        x0 = max(0, (w - cw) // 2)
        crop_box = (y0, x0, y0 + ch, x0 + cw)
    y0, x0, y1, x1 = crop_box

    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.4), facecolor="#000000")
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for idx, item in enumerate(samples):
        arr = _to_hwc_uint8(item["image"])
        crop = arr[y0:y1, x0:x1]
        is_hi = bool(item.get("highlight", False))
        edge_col = "#F5C451" if is_hi else "#2A2F3A"

        for row, img_view in enumerate((arr, crop)):
            ax = axes[row, idx]
            ax.imshow(img_view)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(edge_col)
                spine.set_linewidth(2.0 if is_hi else 1.0)
            if row == 0:
                ax.set_title(
                    str(item["label"]),
                    color="#F5C451" if is_hi else "#FFFFFF",
                    fontsize=10,
                    fontweight="bold" if is_hi else "normal",
                    pad=8,
                )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.0)
    fig.savefig(out, dpi=180, facecolor="#000000")
    plt.close(fig)
    return out
