from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from utils.visualizer import save_zoom_comparison_grid

_SHORT_LABELS = {
    "e1_zero_dce": "E1\nZeroDCE",
    "e2_nafnet_l1": "E2\nNAFNet",
    "e3_retinexformer_l1": "E3\nRetinexf.",
    "e4_ig_nafnet_charb": "E4\nIG-Charb",
    "e5_ig_nafnet_ycbcr": "E5\nIG-YCbCr",
}


def _style_dark_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#000000")
    ax.tick_params(colors="#D1D5DB", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2A2F3A")
    ax.grid(axis="y", color="#1C2029", linestyle="--", linewidth=0.6)


def plot_eval15_ablation_bars(metrics_list: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Plots dark-optics 3-panel bar chart comparing E1-E5 on LOL-v1 eval15."""
    labels = [_SHORT_LABELS.get(m["experiment"], m["experiment"]) for m in metrics_list]
    colors = [
        "#525866" if "e1" in m["experiment"] else ("#F5C451" if "e5" in m["experiment"] else "#7CC4FA")
        for m in metrics_list
    ]
    specs = [
        ("psnr", "PSNR eval15 (dB) [tinggi lebih baik]", "{:.2f}"),
        ("ssim", "SSIM eval15 [tinggi lebih baik]", "{:.4f}"),
        ("lpips", "LPIPS eval15 [rendah lebih baik]", "{:.4f}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor="#000000")
    x = np.arange(len(labels))
    for ax, (key, title, fmt) in zip(axes, specs):
        _style_dark_axis(ax)
        vals = [float(m[key]) for m in metrics_list]
        bars = ax.bar(x, vals, color=colors, width=0.58)
        top_lim = max(vals) * 1.18 if vals else 1.0
        ax.set_ylim(0.0, top_lim)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, color="#FFFFFF")
        ax.set_title(title, color="#FFFFFF", fontsize=10.5, pad=12)

        for idx, (bar, v) in enumerate(zip(bars, vals)):
            is_e5 = "e5" in metrics_list[idx]["experiment"]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + top_lim * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if is_e5 else "normal",
                color="#F5C451" if is_e5 else "#E5E7EB",
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.6)
    fig.savefig(out, dpi=180, facecolor="#000000")
    plt.close(fig)
    return out


def plot_150ep_convergence(
    history_map: dict[str, str | Path], out_path: str | Path, e1_ref_psnr: float | None = 13.3858
) -> Path:
    """Overlays 150-epoch internal validation PSNR trajectories on dark canvas."""
    palette = [
        ("#94A3B8", "--", 1.7),
        ("#7CC4FA", "-", 1.8),
        ("#38BDF8", "-", 1.9),
        ("#F5C451", "-", 2.4),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 4.8), facecolor="#000000")
    _style_dark_axis(ax)
    ax.grid(axis="x", color="#1C2029", linestyle="--", linewidth=0.6)

    for (label, csv_file), (col, ls, lw) in zip(history_map.items(), palette):
        rows = list(csv.DictReader(Path(csv_file).read_text(encoding="utf-8").splitlines()))
        epochs = [int(r["epoch"]) for r in rows]
        psnrs = [float(r["val_psnr"]) for r in rows]
        ax.plot(epochs, psnrs, label=label, color=col, linestyle=ls, linewidth=lw)

    if e1_ref_psnr is not None:
        ax.axhline(
            e1_ref_psnr,
            color="#64748B",
            linestyle=":",
            linewidth=1.5,
            label=f"E1 Zero-DCE eval15 ({e1_ref_psnr:.2f} dB)",
        )

    ax.set_title("Konvergensi PSNR Validasi Internal (50 Citra LOL-v1, 150 Epoch)", color="#FFFFFF", fontsize=11.5, pad=12)
    ax.set_xlabel("Epoch", color="#D1D5DB", fontsize=10)
    ax.set_ylabel("Val PSNR (dB)", color="#D1D5DB", fontsize=10)
    ax.set_ylim(12.5, 22.0)
    ax.legend(loc="lower right", facecolor="#0A0C10", edgecolor="#2A2F3A", labelcolor="#FFFFFF", fontsize=8.8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.4)
    fig.savefig(out, dpi=180, facecolor="#000000")
    plt.close(fig)
    return out


def _load_png_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def build_5model_qualitative_strip(
    items: list[dict[str, Any]],
    out_path: str | Path,
    crop_box: tuple[int, int, int, int] | None = None,
    zoom_factor: int = 3,
) -> Path:
    samples = [
        {"label": it["label"], "image": _load_png_tensor(Path(it["path"])), "highlight": bool(it.get("highlight", False))}
        for it in items
    ]
    return save_zoom_comparison_grid(samples, out_path, crop_box=crop_box, zoom_factor=zoom_factor)


def _pick_highlight_case(restored_dir: Path) -> str:
    best_name = ""
    best_ratio = -1.0
    for p in sorted(restored_dir.glob("*.png")):
        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        sat_ratio = float((arr.min(axis=2) > 0.95).mean())
        if sat_ratio > best_ratio:
            best_ratio = sat_ratio
            best_name = p.name
    return best_name or "1.png"


def generate_all_week14_figures(outputs_dir: str | Path, assets_dir: str | Path) -> list[Path]:
    out_root = Path(outputs_dir)
    assets = Path(assets_dir)
    assets.mkdir(parents=True, exist_ok=True)

    run_order = [
        "eval_test_e1_zero_dce",
        "eval_test_e2_nafnet_l1",
        "eval_test_e3_retinexformer",
        "eval_test_e4_ig_nafnet_chb",
        "eval_test_e5_ig_nafnet",
    ]
    metrics_list = [json.loads((out_root / r / "metrics.json").read_text(encoding="utf-8")) for r in run_order]

    p_bar = plot_eval15_ablation_bars(metrics_list, assets / "ablation_bar_eval15.png")

    hist_map = {
        "E2 NAFNet (L1 RGB)": out_root / "e2_nafnet_l1" / "history.csv",
        "E3 Retinexformer (L1 RGB)": out_root / "e3_retinexformer" / "history.csv",
        "E4 IG-NAFNet (Charb RGB)": out_root / "e4_ig_nafnet_chb" / "history.csv",
        "E5 IG-NAFNet (YCbCr Decoupled)": out_root / "e5_ig_nafnet" / "history.csv",
    }
    p_conv = plot_150ep_convergence(hist_map, assets / "convergence_150ep_all.png", e1_ref_psnr=metrics_list[0]["psnr"])

    strip_items = [
        {"label": "E1 Zero-DCE", "path": out_root / "eval_test_e1_zero_dce" / "restored" / "1.png", "highlight": False},
        {"label": "E2 NAFNet", "path": out_root / "eval_test_e2_nafnet_l1" / "restored" / "1.png", "highlight": False},
        {"label": "E3 Retinexformer", "path": out_root / "eval_test_e3_retinexformer" / "restored" / "1.png", "highlight": False},
        {"label": "E4 IG-NAFNet Charb", "path": out_root / "eval_test_e4_ig_nafnet_chb" / "restored" / "1.png", "highlight": False},
        {"label": "E5 IG-NAFNet YCbCr", "path": out_root / "eval_test_e5_ig_nafnet" / "restored" / "1.png", "highlight": True},
    ]
    p_qual = build_5model_qualitative_strip(strip_items, assets / "qualitative_e1_to_e5_bookshelf.png", zoom_factor=3)

    hi_name = _pick_highlight_case(out_root / "eval_test_e5_ig_nafnet" / "restored")
    fail_items = [
        {"label": f"E2 NAFNet ({hi_name})", "path": out_root / "eval_test_e2_nafnet_l1" / "restored" / hi_name, "highlight": False},
        {"label": f"E3 Retinexformer ({hi_name})", "path": out_root / "eval_test_e3_retinexformer" / "restored" / hi_name, "highlight": False},
        {"label": f"E5 IG-NAFNet ({hi_name})", "path": out_root / "eval_test_e5_ig_nafnet" / "restored" / hi_name, "highlight": True},
    ]
    p_fail = build_5model_qualitative_strip(fail_items, assets / "failure_case_highlight.png", zoom_factor=3)

    e5_zoom_dst = assets / "e5_vs_gt_eval15_zoom.png"
    shutil.copy2(out_root / "eval_test_e5_ig_nafnet" / "zoom_comparison.png", e5_zoom_dst)
    return [p_bar, p_conv, p_qual, p_fail, e5_zoom_dst]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Week 14 dark-optics evaluation figures.")
    parser.add_argument("--outputs-dir", default="outputs/minggu14")
    parser.add_argument("--assets-dir", default="assets/week14")
    args = parser.parse_args()
    paths = generate_all_week14_figures(args.outputs_dir, args.assets_dir)
    for p in paths:
        print("Generated:", p)


if __name__ == "__main__":
    main()
