import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import yaml

from train import run_training


def _make_tiny_lol(root: Path, n_train: int = 6, n_val: int = 2) -> Path:
    for kind in ("low", "high"):
        d = root / "our485" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_train + n_val):
            arr = np.full((160, 160, 3), 30 if kind == "low" else 180, dtype=np.uint8)
            Image.fromarray(arr).save(d / f"s_{i:02d}.png")
        dt = root / "eval15" / kind
        dt.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((160, 160, 3), dtype=np.uint8)).save(dt / "t_01.png")
    return root


def _write_temp_cfg(src_cfg: Path, dst_cfg: Path, batch_size: int = 2, grad_accum: int = 4) -> Path:
    cfg = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
    cfg["data"]["batch_size"] = batch_size
    cfg["data"]["grad_accum"] = grad_accum
    cfg["data"]["num_workers"] = 0
    cfg["model"]["width"] = 16
    cfg["model"]["enc_blk_nums"] = [1, 1, 1]
    cfg["model"]["middle_blk_num"] = 1
    cfg["model"]["dec_blk_nums"] = [1, 1, 1]
    cfg["model"]["prior_channels"] = 16
    dst_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return dst_cfg


def test_resume_preserves_tmax_and_flushes_grad_accum(tmp_path: Path):
    data_dir = _make_tiny_lol(tmp_path / "lol_tiny")
    out_dir = tmp_path / "out_e5"
    root = Path(__file__).resolve().parents[1]
    cfg_path = _write_temp_cfg(root / "configs" / "e5_ig_nafnet_ycbcr.yaml", tmp_path / "e5_tiny.yaml")

    args1 = argparse.Namespace(
        config=str(cfg_path),
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        resume="none",
        epochs=None,
        stop_after_epoch=1,
        grad_accum=4,
        max_steps=None,
    )
    run_training(args1)

    last_ckpt = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=False)
    assert last_ckpt["epoch"] == 1
    assert last_ckpt["scheduler"]["T_max"] == 150
    assert (out_dir / "best.pth").is_file()
    assert (out_dir / "history.csv").is_file()

    args2 = argparse.Namespace(
        config=str(cfg_path),
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        resume="auto",
        epochs=None,
        stop_after_epoch=2,
        grad_accum=4,
        max_steps=None,
    )
    run_training(args2)

    resumed_ckpt = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=False)
    assert resumed_ckpt["epoch"] == 2
    assert resumed_ckpt["scheduler"]["T_max"] == 150
    lr_epoch2 = resumed_ckpt["optimizer"]["param_groups"][0]["lr"]
    assert lr_epoch2 > 1.0e-4

    rows = list(csv.DictReader((out_dir / "history.csv").read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 2


def test_zero_dce_smoke_val_loss_checkpoint(tmp_path: Path):
    data_dir = _make_tiny_lol(tmp_path / "lol_zdce")
    out_dir = tmp_path / "out_e1"
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "e1_zero_dce.yaml").read_text(encoding="utf-8"))
    cfg["data"]["batch_size"] = 2
    cfg["data"]["num_workers"] = 0
    cfg_path = tmp_path / "e1_tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    args = argparse.Namespace(
        config=str(cfg_path),
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        resume="none",
        epochs=None,
        stop_after_epoch=1,
        grad_accum=None,
        max_steps=1,
    )
    res = run_training(args)
    assert (out_dir / "best.pth").is_file()
    assert np.isfinite(res["best_metric"])


def test_explicit_missing_resume_raises(tmp_path: Path):
    import pytest

    data_dir = _make_tiny_lol(tmp_path / "lol_missing")
    root = Path(__file__).resolve().parents[1]
    cfg_path = _write_temp_cfg(root / "configs" / "e5_ig_nafnet_ycbcr.yaml", tmp_path / "e5_miss.yaml")
    args = argparse.Namespace(
        config=str(cfg_path),
        data_dir=str(data_dir),
        out_dir=str(tmp_path / "out_miss"),
        resume=str(tmp_path / "does_not_exist.pth"),
        epochs=None,
        stop_after_epoch=1,
        grad_accum=1,
        max_steps=1,
    )
    with pytest.raises(FileNotFoundError):
        run_training(args)
