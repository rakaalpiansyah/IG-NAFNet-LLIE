from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import yaml

from data.lol_dataset import LOLDataset
from data.sidd_dataset import SIDDDataset, UnpairedImageDataset
from models import enhance_image, load_model
from utils.metrics import (
    compute_lpips,
    compute_niqe,
    compute_psnr,
    compute_ssim,
    profile_model,
)
from utils.visualizer import save_zoom_comparison_grid


def _save_tensor_png(tensor: torch.Tensor, path: Path) -> None:
    arr = (tensor.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def evaluate_run(args: argparse.Namespace) -> dict[str, Any]:
    if args.split == "test" and not getattr(args, "confirm_final_test", False):
        raise SystemExit("Refusing eval15 test split without --confirm-final-test flag.")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    restored_dir = out_dir / "restored"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg, args.ckpt, device=device)
    pad_mod = int(cfg.get("data", {}).get("pad_mod", 8))
    prof = profile_model(model, input_hw=(256, 256), device=str(device), warmup=1, runs=3)

    results: dict[str, Any] = {
        "experiment": cfg.get("experiment_name", "unknown"),
        "split": args.split,
        "params_m": round(prof["params_m"], 4),
        "flops_g": round(prof["flops_g"], 4),
        "latency_ms": round(prof["latency_ms"], 3),
    }

    if args.split in ("val", "test"):
        ds: Any = LOLDataset(
            args.data_dir,
            split=args.split,
            split_file=getattr(args, "split_file", None),
            patch_size=int(cfg["data"]["patch_size"]),
            seed=int(cfg["training"]["seed"]),
            allow_test=(args.split == "test"),
        )
    elif args.split == "sidd":
        ds = SIDDDataset(args.data_dir)
        results["warning"] = (
            "SIDD contains normal-light noisy images; weights trained only on dark-to-bright LOL-v1 "
            "induce brightness shift unless evaluated with a dedicated denoising checkpoint."
        )
    elif args.split == "unpaired":
        ds = UnpairedImageDataset(args.data_dir)
    else:
        raise ValueError(f"Unsupported evaluation split: {args.split}")

    lpips_fn = None
    if args.split in ("val", "test", "sidd") and not getattr(args, "no_lpips", False):
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    niqe_fn = None
    if args.split == "unpaired" and not getattr(args, "no_niqe", False):
        import pyiqa

        niqe_fn = pyiqa.create_metric("niqe", device=device)

    psnrs: list[float] = []
    ssims: list[float] = []
    lpipss: list[float] = []
    niqes: list[float] = []
    first_samples: list[dict[str, Any]] | None = None

    for item in ds:
        inp = (item["low"] if "low" in item else item["noisy"]).to(device)
        out = enhance_image(model, inp, pad_mod=pad_mod)
        stem = Path(item["name"]).stem
        _save_tensor_png(out, restored_dir / f"{stem}.png")

        if "high" in item or "gt" in item:
            target = (item["high"] if "high" in item else item["gt"]).to(device)
            psnrs.append(compute_psnr(out, target))
            ssims.append(compute_ssim(out, target))
            if lpips_fn is not None:
                lpipss.append(compute_lpips(out, target, lpips_fn=lpips_fn))
            if first_samples is None:
                first_samples = [
                    {"label": "Input", "image": inp},
                    {"label": cfg.get("experiment_name", "Model"), "image": out, "highlight": True},
                    {"label": "Ground Truth", "image": target},
                ]
        else:
            if niqe_fn is not None:
                niqes.append(compute_niqe(out, niqe_fn=niqe_fn))
            if first_samples is None:
                first_samples = [
                    {"label": "Input", "image": inp},
                    {"label": cfg.get("experiment_name", "Model"), "image": out, "highlight": True},
                ]

    results["num_images"] = len(ds)
    if psnrs:
        results["psnr"] = round(float(np.mean(psnrs)), 4)
        results["ssim"] = round(float(np.mean(ssims)), 4)
    if lpipss:
        results["lpips"] = round(float(np.mean(lpipss)), 4)
    if niqes:
        results["niqe"] = round(float(np.mean(niqes)), 4)

    if first_samples is not None:
        save_zoom_comparison_grid(first_samples, out_dir / "zoom_comparison.png", zoom_factor=3)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        f"# Evaluation Summary: {results['experiment']} ({results['split']})",
        "",
        "| Experiment | Split | Params (M) | FLOPs (G) | Latency (ms) | PSNR | SSIM | LPIPS | NIQE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| {experiment} | {split} | {params_m:.3f} | {flops_g:.3f} | {latency_ms:.2f} | {psnr} | {ssim} | {lpips} | {niqe} |".format(
            experiment=results["experiment"],
            split=results["split"],
            params_m=results["params_m"],
            flops_g=results["flops_g"],
            latency_ms=results["latency_ms"],
            psnr=results.get("psnr", "-"),
            ssim=results.get("ssim", "-"),
            lpips=results.get("lpips", "-"),
            niqe=results.get("niqe", "-"),
        ),
    ]
    if "warning" in results:
        md_lines.extend(["", f"Note: {results['warning']}"])
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Leak-guarded evaluator for IG-NAFNet experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test", "sidd", "unpaired"])
    parser.add_argument("--split-file", default="splits/lol_v1_split.json")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--no-niqe", action="store_true")
    return parser


if __name__ == "__main__":
    evaluate_run(build_parser().parse_args())
