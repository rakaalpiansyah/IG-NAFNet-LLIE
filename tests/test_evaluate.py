import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import torch
import yaml

from evaluate import evaluate_run
from models import build_model


def _make_dummy_lol(root: Path) -> Path:
    for sub, count in [("our485", 8), ("eval15", 2)]:
        for kind in ("low", "high"):
            d = root / sub / kind
            d.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                arr = np.full((64, 64, 3), 30 if kind == "low" else 190, dtype=np.uint8)
                Image.fromarray(arr).save(d / f"img_{i:02d}.png")
    return root


def _save_tiny_ckpt(cfg_path: Path, ckpt_path: Path) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["model"]["width"] = 16
    cfg["model"]["enc_blk_nums"] = [1, 1, 1]
    cfg["model"]["middle_blk_num"] = 1
    cfg["model"]["dec_blk_nums"] = [1, 1, 1]
    cfg["model"]["prior_channels"] = 16
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    model = build_model(cfg)
    torch.save({"model": model.state_dict()}, ckpt_path)
    return cfg_path


def test_evaluate_blocks_test_without_confirm(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text((root / "configs" / "e5_ig_nafnet_ycbcr.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.pth"
    _save_tiny_ckpt(cfg_path, ckpt_path)
    data_dir = _make_dummy_lol(tmp_path / "lol")

    proc = subprocess.run(
        [
            sys.executable,
            str(root / "evaluate.py"),
            "--config",
            str(cfg_path),
            "--ckpt",
            str(ckpt_path),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "eval_blocked"),
            "--split",
            "test",
            "--no-lpips",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "confirm-final-test" in (proc.stderr + proc.stdout)


def test_evaluate_val_and_confirmed_test_outputs(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text((root / "configs" / "e5_ig_nafnet_ycbcr.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.pth"
    _save_tiny_ckpt(cfg_path, ckpt_path)
    data_dir = _make_dummy_lol(tmp_path / "lol")

    for split_name, confirm in [("val", False), ("test", True)]:
        out_dir = tmp_path / f"out_{split_name}"
        args = argparse.Namespace(
            config=str(cfg_path),
            ckpt=str(ckpt_path),
            data_dir=str(data_dir),
            out_dir=str(out_dir),
            split=split_name,
            split_file=None,
            confirm_final_test=confirm,
            no_lpips=True,
            no_niqe=True,
        )
        res = evaluate_run(args)
        assert (out_dir / "metrics.json").is_file()
        assert (out_dir / "summary.md").is_file()
        assert (out_dir / "zoom_comparison.png").is_file()
        assert len(list((out_dir / "restored").glob("*.png"))) >= 1
        parsed = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        assert "psnr" in parsed and "ssim" in parsed and res["psnr"] == parsed["psnr"]


def test_evaluate_sidd_and_unpaired_modes(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text((root / "configs" / "e5_ig_nafnet_ycbcr.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.pth"
    _save_tiny_ckpt(cfg_path, ckpt_path)

    sidd_dir = tmp_path / "sidd"
    for sub in ("noisy", "gt"):
        (sidd_dir / sub).mkdir(parents=True)
        Image.fromarray(np.full((48, 48, 3), 120, dtype=np.uint8)).save(sidd_dir / sub / "01.png")

    out_sidd = tmp_path / "out_sidd"
    res_sidd = evaluate_run(
        argparse.Namespace(
            config=str(cfg_path),
            ckpt=str(ckpt_path),
            data_dir=str(sidd_dir),
            out_dir=str(out_sidd),
            split="sidd",
            split_file=None,
            confirm_final_test=False,
            no_lpips=True,
            no_niqe=True,
        )
    )
    assert "warning" in res_sidd

    phone_dir = tmp_path / "phone"
    phone_dir.mkdir()
    Image.fromarray(np.full((48, 48, 3), 25, dtype=np.uint8)).save(phone_dir / "night.jpg")
    out_phone = tmp_path / "out_phone"
    res_phone = evaluate_run(
        argparse.Namespace(
            config=str(cfg_path),
            ckpt=str(ckpt_path),
            data_dir=str(phone_dir),
            out_dir=str(out_phone),
            split="unpaired",
            split_file=None,
            confirm_final_test=False,
            no_lpips=True,
            no_niqe=True,
        )
    )
    assert res_phone["num_images"] == 1
    assert len(list((out_phone / "restored").glob("*.png"))) == 1
