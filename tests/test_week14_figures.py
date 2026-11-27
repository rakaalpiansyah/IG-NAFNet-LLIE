from pathlib import Path
import numpy as np
from PIL import Image

from scripts.generate_week14_figures import (
    build_5model_qualitative_strip,
    plot_150ep_convergence,
    plot_eval15_ablation_bars,
)


def test_plot_eval15_ablation_bars_and_convergence(tmp_path: Path):
    metrics_list = [
        {"experiment": "e1_zero_dce", "psnr": 13.3858, "ssim": 0.4612, "lpips": 0.5824},
        {"experiment": "e2_nafnet_l1", "psnr": 20.5158, "ssim": 0.7670, "lpips": 0.2454},
        {"experiment": "e3_retinexformer_l1", "psnr": 20.6750, "ssim": 0.7687, "lpips": 0.2293},
        {"experiment": "e4_ig_nafnet_charb", "psnr": 20.5731, "ssim": 0.7671, "lpips": 0.2450},
        {"experiment": "e5_ig_nafnet_ycbcr", "psnr": 20.7185, "ssim": 0.7921, "lpips": 0.2167},
    ]
    bar_png = plot_eval15_ablation_bars(metrics_list, tmp_path / "ablation.png")
    assert bar_png.is_file() and bar_png.stat().st_size > 2000

    history_map = {}
    for label in ("E2 NAFNet", "E3 Retinexformer", "E4 IG-NAFNet Charb", "E5 IG-NAFNet YCbCr"):
        p = tmp_path / f"{label.replace(' ', '_')}.csv"
        lines = ["epoch,train_loss,val_loss,val_psnr,lr"] + [
            f"{ep},0.10,0.09,{16.5 + ep * 0.03:.4f},1e-4" for ep in range(1, 151)
        ]
        p.write_text("\n".join(lines), encoding="utf-8")
        history_map[label] = p

    conv_png = plot_150ep_convergence(history_map, tmp_path / "conv.png", e1_ref_psnr=13.3858)
    assert conv_png.is_file() and conv_png.stat().st_size > 2000


def test_build_5model_qualitative_strip(tmp_path: Path):
    items = []
    for idx, label in enumerate(("E1 Zero-DCE", "E2 NAFNet", "E3 Retinexformer", "E4 IG-NAFNet Charb", "E5 IG-NAFNet YCbCr")):
        img_p = tmp_path / f"m_{idx}.png"
        arr = np.full((96, 128, 3), 40 * (idx + 1) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(img_p)
        items.append({"label": label, "path": img_p, "highlight": idx == 4})

    strip_png = build_5model_qualitative_strip(items, tmp_path / "strip.png", zoom_factor=3)
    assert strip_png.is_file() and strip_png.stat().st_size > 2000
