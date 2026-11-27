from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from data.lol_dataset import LOLDataset, pad_to_multiple, unpad_tensor
from models import build_model
from utils.losses import build_loss
from utils.metrics import compute_psnr
from utils.visualizer import plot_training_curves


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_and_scheduler(
    model: nn.Module, cfg: dict[str, Any]
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    ocfg = cfg["optimizer"]
    otype = ocfg["type"].lower()
    lr = float(ocfg["lr"])
    wd = float(ocfg.get("weight_decay", 0.0))
    betas = tuple(float(b) for b in ocfg.get("betas", (0.9, 0.999)))

    if otype == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    elif otype == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    else:
        raise ValueError(f"Unsupported optimizer type: {otype}")

    scfg = cfg.get("scheduler", {"type": "none"})
    stype = scfg["type"].lower()
    if stype == "cosine":
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(scfg.get("T_max", cfg["training"]["epochs"])),
            eta_min=float(scfg.get("eta_min", 1e-6)),
        )
    elif stype == "none":
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler type: {stype}")
    return optimizer, scheduler


def _is_better(val: float, best: float, mode: str) -> bool:
    return val < best if mode == "min" else val > best


def _append_history(csv_path: Path, row: dict[str, Any]) -> None:
    write_header = not csv_path.is_file()
    fieldnames = ["epoch", "train_loss", "val_loss", "val_psnr", "lr"]
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(int(cfg["training"].get("seed", 42)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    dcfg = cfg["data"]
    tcfg = cfg["training"]
    total_epochs = int(args.epochs) if getattr(args, "epochs", None) is not None else int(tcfg["epochs"])
    stop_epoch = (
        int(args.stop_after_epoch) if getattr(args, "stop_after_epoch", None) is not None else total_epochs
    )
    stop_epoch = min(stop_epoch, total_epochs)
    grad_accum = max(
        1, int(args.grad_accum) if getattr(args, "grad_accum", None) is not None else int(dcfg.get("grad_accum", 1))
    )
    split_file = getattr(args, "split_file", None)

    train_ds = LOLDataset(
        args.data_dir,
        split="train",
        split_file=split_file,
        patch_size=int(dcfg["patch_size"]),
        seed=int(tcfg["seed"]),
    )
    val_ds = LOLDataset(
        args.data_dir,
        split="val",
        split_file=split_file,
        patch_size=int(dcfg["patch_size"]),
        seed=int(tcfg["seed"]),
    )
    num_workers = int(dcfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(dcfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metric_name = tcfg.get("checkpoint_metric", "val_psnr")
    metric_mode = tcfg.get("checkpoint_mode", "max")
    best_metric = float("inf") if metric_mode == "min" else float("-inf")
    start_epoch = 1

    resume_arg = getattr(args, "resume", "none")
    ckpt_to_load: Path | None = None
    if resume_arg == "auto":
        if (out_dir / "last.pth").is_file():
            ckpt_to_load = out_dir / "last.pth"
    elif resume_arg not in ("none", None, ""):
        candidate = Path(resume_arg)
        if not candidate.is_file():
            raise FileNotFoundError(f"Explicit --resume checkpoint not found: {candidate}")
        ckpt_to_load = candidate

    if ckpt_to_load is not None:
        ckpt = torch.load(ckpt_to_load, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if use_amp and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", best_metric))

    is_zero_dce = cfg["model"]["type"].lower() == "zero_dce"
    pad_mod = int(dcfg.get("pad_mod", 8))
    clip_grad = float(tcfg.get("clip_grad", 1.0))
    save_every = int(tcfg.get("save_every", 5))
    max_steps = getattr(args, "max_steps", None)
    print(
        f"Training {cfg.get('experiment_name')} on {device} (AMP={use_amp}) "
        f"| epochs {start_epoch}->{stop_epoch} | train={len(train_ds)}, val={len(val_ds)}",
        flush=True,
    )

    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, stop_epoch + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_steps = 0
        eff_total_steps = min(len(train_loader), int(max_steps)) if max_steps is not None else len(train_loader)

        for step_idx, batch in enumerate(train_loader):
            if max_steps is not None and step_idx >= int(max_steps):
                break
            low = batch["low"].to(device)
            high = batch["high"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if is_zero_dce:
                    enh, curves = model(low, return_curves=True)
                    loss = criterion(low, enh, curves)
                else:
                    pred = model(low)
                    loss = criterion(pred, high)

            scaler.scale(loss / grad_accum).backward()
            train_loss_sum += float(loss.detach().item())
            train_steps += 1

            is_step_boundary = (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == eff_total_steps
            if is_step_boundary:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        avg_train_loss = train_loss_sum / max(1, train_steps)

        model.eval()
        val_loss_sum = 0.0
        val_psnr_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                low = batch["low"].to(device)
                high = batch["high"].to(device)
                padded, orig_hw = pad_to_multiple(low, multiple=pad_mod)
                if is_zero_dce:
                    enh_pad, crv_pad = model(padded, return_curves=True)
                    restored = unpad_tensor(enh_pad, orig_hw).clamp(0.0, 1.0)
                    crv = unpad_tensor(crv_pad, orig_hw)
                    v_loss = criterion(low, restored, crv)
                else:
                    out_pad = model(padded)
                    restored = unpad_tensor(out_pad, orig_hw).clamp(0.0, 1.0)
                    v_loss = criterion(restored, high)
                val_loss_sum += float(v_loss.item())
                val_psnr_sum += compute_psnr(restored, high)
                val_steps += 1

        avg_val_loss = val_loss_sum / max(1, val_steps)
        avg_val_psnr = val_psnr_sum / max(1, val_steps)
        if scheduler is not None:
            scheduler.step()
        curr_lr = float(optimizer.param_groups[0]["lr"])

        _append_history(
            out_dir / "history.csv",
            {
                "epoch": epoch,
                "train_loss": f"{avg_train_loss:.6f}",
                "val_loss": f"{avg_val_loss:.6f}",
                "val_psnr": f"{avg_val_psnr:.4f}",
                "lr": f"{curr_lr:.8e}",
            },
        )

        curr_metric = avg_val_loss if metric_name == "val_loss" else avg_val_psnr
        if _is_better(curr_metric, best_metric, metric_mode):
            best_metric = curr_metric
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "best_metric": best_metric, "config": cfg},
                out_dir / "best.pth",
            )

        if epoch % save_every == 0 or epoch == stop_epoch:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "scaler": scaler.state_dict() if use_amp else None,
                    "best_metric": best_metric,
                    "config": cfg,
                },
                out_dir / "last.pth",
            )
        print(
            f"Epoch {epoch:03d}/{stop_epoch:03d} | train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | val_psnr={avg_val_psnr:.2f} dB | "
            f"lr={curr_lr:.2e} | best={best_metric:.4f}",
            flush=True,
        )
        last_epoch = epoch

    if (out_dir / "history.csv").is_file():
        plot_training_curves(out_dir / "history.csv", out_dir / "curves.png")

    return {"best_metric": best_metric, "last_epoch": last_epoch, "out_dir": str(out_dir)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified training runner for IG-NAFNet experiments E1-E5.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split-file", default="splits/lol_v1_split.json")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    return parser


if __name__ == "__main__":
    run_training(build_parser().parse_args())
