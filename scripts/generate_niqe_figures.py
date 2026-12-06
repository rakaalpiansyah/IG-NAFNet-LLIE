from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from demo.compare_components import build_multi_model_strip, make_zoom_crop

_LABELS = {
    "e1_zero_dce": "E1 Zero-DCE",
    "e2_nafnet_l1": "E2 NAFNet (L1)",
    "e3_retinexformer_l1": "E3 Retinexformer",
    "e4_ig_nafnet_charb": "E4 IG-NAFNet (Charb)",
    "e5_ig_nafnet_ycbcr": "E5 IG-NAFNet (YCbCr)",
}


def plot_niqe_bar_chart(summary_json: Path, out_path: Path) -> Path:
    """Generates a 300-DPI #000000 horizontal bar chart comparing E1-E5 NIQE scores."""
    rows = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("niqe_summary.json kosong.")

    names = [_LABELS.get(r["experiment"], r["experiment"]) for r in rows]
    scores = [float(r["niqe"]) for r in rows]
    colors = [
        "#71717A" if "e1" in r["experiment"] else ("#FDE68A" if "e5" in r["experiment"] else "#93C5FD")
        for r in rows
    ]

    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=300, facecolor="#000000")
    ax.set_facecolor("#000000")
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, scores, height=0.56, color=colors, edgecolor="none", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2, fontweight="bold", color="#FFFFFF")
    ax.tick_params(axis="x", colors="#D4D4D8", labelsize=8.5)
    ax.tick_params(axis="y", length=0, pad=8)

    max_s = max(scores) if scores else 5.0
    ax.set_xlim(0.0, max_s * 1.24)
    ax.grid(axis="x", color="#27272A", linestyle=":", linewidth=0.8, zorder=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#71717A")
    ax.spines["bottom"].set_color("#71717A")

    for idx, (bar, val) in enumerate(zip(bars, scores)):
        is_e5 = "e5" in rows[idx]["experiment"]
        ax.text(
            val + max_s * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold" if is_e5 else "normal",
            color="#FDE68A" if is_e5 else "#D4D4D8",
        )

    ax.set_title(
        "Evaluasi Lapangan 40 Foto Malam Smartphone (NIQE, makin rendah makin baik)",
        fontsize=10.5,
        fontweight="bold",
        color="#FFFFFF",
        loc="left",
        pad=10,
    )
    ax.set_xlabel("Skor NIQE Rata-rata", fontsize=9.5, color="#D4D4D8")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.0)
    fig.savefig(out, dpi=300, facecolor="#000000")
    plt.close(fig)
    return out


def generate_smartphone_comparison_strip(
    sample_folders: list[tuple[str, Path]],
    sample_name: str,
    out_path: Path,
) -> Path:
    """Renders qualitative full-frame plus 3x zoom comparison across smartphone outputs."""
    if not sample_folders:
        raise ValueError("sample_folders tidak boleh kosong.")

    loaded: list[tuple[str, Image.Image]] = []
    for label, folder in sample_folders:
        img_path = Path(folder) / sample_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Citra sampel tidak ditemukan: {img_path}")
        with Image.open(img_path) as im:
            loaded.append((label, im.convert("RGB")))

    full_strip = build_multi_model_strip(loaded, max_cols=len(loaded))
    ref_img = loaded[0][1]
    zoomed_items: list[tuple[str, Image.Image]] = []
    for label, img in loaded:
        _, z_img = make_zoom_crop(ref_img, img, center_x=0.5, center_y=0.5, crop_ratio=0.3, scale=3)
        zoomed_items.append((f"{label} (Zoom 3x)", z_img))
    zoom_strip = build_multi_model_strip(zoomed_items, max_cols=len(zoomed_items))

    combined = Image.new("RGB", (max(full_strip.width, zoom_strip.width), full_strip.height + zoom_strip.height), (0, 0, 0))
    combined.paste(full_strip, (0, 0))
    combined.paste(zoom_strip, (0, full_strip.height))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out, "PNG")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate dark-optics NIQE bar chart and comparison strip.")
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/minggu14/niqe_summary.json"))
    parser.add_argument("--bar-out", type=Path, default=Path("assets/week14/niqe_bar_smartphone.png"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out = plot_niqe_bar_chart(args.summary_json, args.bar_out)
    print(f"Saved NIQE chart to {out}")


if __name__ == "__main__":
    main()
