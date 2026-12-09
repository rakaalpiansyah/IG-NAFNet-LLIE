from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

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

_DEFAULT_TITLE = "Evaluasi Unpaired Dunia Nyata 40 Citra (DICM/LIME/ExDark/NPE, NIQE)"


def _resolve_sample_path(folder: Path, sample_name: str) -> Path:
    root = Path(folder)
    exact = root / sample_name
    if exact.is_file():
        return exact
    stem = Path(sample_name).stem
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        cand = root / f"{stem}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Citra sampel tidak ditemukan: {exact}")


def plot_niqe_bar_chart(
    summary_json: Path,
    out_path: Path,
    title: str | None = None,
    baseline_niqe: float | None = None,
) -> Path:
    """Generates a 300-DPI #000000 horizontal bar chart comparing E1-E5 NIQE scores."""
    rows = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("niqe_summary.json kosong.")

    names = [_LABELS.get(r["experiment"], r["experiment"]) for r in rows]
    scores = [float(r["niqe"]) for r in rows]
    best_score = min(scores)
    colors = []
    for r, sc in zip(rows, scores):
        if "e1" in r["experiment"]:
            colors.append("#71717A")
        elif "e5" in r["experiment"]:
            colors.append("#FDE68A")
        elif abs(sc - best_score) < 1e-6:
            colors.append("#60A5FA")
        else:
            colors.append("#93C5FD")

    fig, ax = plt.subplots(figsize=(8.0, 4.1), dpi=300, facecolor="#000000")
    ax.set_facecolor("#000000")
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, scores, height=0.56, color=colors, edgecolor="none", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2, fontweight="bold", color="#FFFFFF")
    ax.tick_params(axis="x", colors="#D4D4D8", labelsize=8.5)
    ax.tick_params(axis="y", length=0, pad=8)

    max_ref = max(scores + ([float(baseline_niqe)] if baseline_niqe is not None else []))
    ax.set_xlim(0.0, max_ref * 1.32)
    ax.set_ylim(-0.55, len(names) - 0.15 if baseline_niqe is not None else len(names) - 0.45)
    ax.grid(axis="x", color="#27272A", linestyle=":", linewidth=0.8, zorder=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#71717A")
    ax.spines["bottom"].set_color("#71717A")

    if baseline_niqe is not None:
        base_val = float(baseline_niqe)
        ax.axvline(base_val, color="#FCA5A5", linestyle="--", linewidth=1.2, zorder=2)
        ax.text(
            base_val,
            len(names) - 0.28,
            f"Input Mentah ({base_val:.2f})",
            color="#FCA5A5",
            fontsize=8.3,
            fontweight="bold",
            va="center",
            ha="center",
            zorder=5,
            bbox={"boxstyle": "square,pad=0.22", "facecolor": "#000000", "edgecolor": "none"},
        )

    for idx, (bar, val) in enumerate(zip(bars, scores)):
        is_e5 = "e5" in rows[idx]["experiment"]
        is_best = abs(val - best_score) < 1e-6
        suffix = " (Terbaik)" if is_best and not is_e5 else ""
        ax.text(
            val + max_ref * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}{suffix}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if (is_e5 or is_best) else "normal",
            color="#FDE68A" if is_e5 else ("#93C5FD" if is_best else "#D4D4D8"),
            zorder=5,
            bbox={"boxstyle": "square,pad=0.16", "facecolor": "#000000", "edgecolor": "none"},
        )

    ax.set_title(
        title or _DEFAULT_TITLE,
        fontsize=10.2,
        fontweight="bold",
        color="#FFFFFF",
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Skor NIQE Rata-rata (makin rendah makin alami)", fontsize=9.2, color="#D4D4D8")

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
    """Renders qualitative full-frame plus 3x zoom comparison across unpaired outputs."""
    if not sample_folders:
        raise ValueError("sample_folders tidak boleh kosong.")

    loaded: list[tuple[str, Image.Image]] = []
    for label, folder in sample_folders:
        img_path = _resolve_sample_path(Path(folder), sample_name)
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
    parser.add_argument("--bar-out", type=Path, default=Path("assets/week14/niqe_bar_unpaired.png"))
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--baseline-niqe", type=float, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out = plot_niqe_bar_chart(
        args.summary_json,
        args.bar_out,
        title=args.title,
        baseline_niqe=args.baseline_niqe,
    )
    print(f"Saved NIQE chart to {out}")


if __name__ == "__main__":
    main()
