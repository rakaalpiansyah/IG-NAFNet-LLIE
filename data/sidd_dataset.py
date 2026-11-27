from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image
import scipy.io as sio
import torch
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _load_mat_array(mat_path: Path, key: str) -> np.ndarray:
    try:
        mat = sio.loadmat(mat_path)
        arr = mat[key]
    except NotImplementedError:
        # MATLAB v7.3 files store arrays transposed in HDF5 column-major layout.
        with h5py.File(mat_path, "r") as f:
            arr = np.array(f[key])
            if arr.ndim == 5:
                arr = np.transpose(arr, (4, 3, 2, 1, 0))
    arr = np.asarray(arr)
    if arr.ndim == 5:
        n_img, n_blk, h, w, c = arr.shape
        arr = arr.reshape(n_img * n_blk, h, w, c)
    return arr


def _image_to_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class SIDDDataset(Dataset):
    """Supports official SIDD Validation .mat blocks or unpacked noisy/gt PNG folders."""

    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir)
        noisy_mat = self.root / "ValidationNoisyBlocksSrgb.mat"
        gt_mat = self.root / "ValidationGtBlocksSrgb.mat"
        self.mode: str
        self.filenames: list[str] = []

        if noisy_mat.is_file() and gt_mat.is_file():
            self.mode = "mat"
            self.noisy_blocks = _load_mat_array(noisy_mat, "ValidationNoisyBlocksSrgb")
            self.gt_blocks = _load_mat_array(gt_mat, "ValidationGtBlocksSrgb")
            if self.noisy_blocks.shape != self.gt_blocks.shape:
                raise ValueError(f"SIDD mat shape mismatch: {self.noisy_blocks.shape} vs {self.gt_blocks.shape}")
            self.filenames = [f"sidd_block_{i:04d}.png" for i in range(self.noisy_blocks.shape[0])]
        elif (self.root / "noisy").is_dir() and (self.root / "gt").is_dir():
            self.mode = "png"
            noisy_files = sorted(p.name for p in (self.root / "noisy").iterdir() if p.suffix.lower() in IMAGE_EXTS)
            gt_files = sorted(p.name for p in (self.root / "gt").iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if set(noisy_files) != set(gt_files) or not noisy_files:
                raise ValueError(f"Mismatched or empty SIDD noisy/gt folders under {self.root}")
            self.filenames = noisy_files
        else:
            raise FileNotFoundError(
                f"SIDD Validation data (.mat files or noisy/gt PNG folders) not found under {self.root}"
            )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        fname = self.filenames[idx]
        if self.mode == "mat":
            noisy = torch.from_numpy(self.noisy_blocks[idx].astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
            gt = torch.from_numpy(self.gt_blocks[idx].astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        else:
            noisy = _image_to_tensor(self.root / "noisy" / fname)
            gt = _image_to_tensor(self.root / "gt" / fname)
        return {"noisy": noisy, "gt": gt, "name": fname}


class UnpairedImageDataset(Dataset):
    """Loads unpaired real-world night smartphone images for no-reference evaluation."""

    def __init__(self, folder_dir: str | Path) -> None:
        self.root = Path(folder_dir)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Unpaired image folder not found: {self.root}")
        self.paths = sorted(p for p in self.root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not self.paths:
            raise ValueError(f"No supported images found in {self.root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        p = self.paths[idx]
        return {"low": _image_to_tensor(p), "name": p.name}
