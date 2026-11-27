from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _list_images(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _validate_pair_dir(split_root: Path) -> list[str]:
    low_dir = split_root / "low"
    high_dir = split_root / "high"
    low_names = _list_images(low_dir)
    high_names = _list_images(high_dir)
    low_set, high_set = set(low_names), set(high_names)
    if low_set != high_set:
        missing_high = sorted(low_set - high_set)
        missing_low = sorted(high_set - low_set)
        raise ValueError(
            f"Mismatched low/high pairs in {split_root}: missing_high={missing_high[:5]}, missing_low={missing_low[:5]}"
        )
    if not low_names:
        raise ValueError(f"No image pairs found in {split_root}")
    return low_names


def _has_lol_layout(candidate: Path) -> bool:
    return all((candidate / sub / kind).is_dir() for sub in ("our485", "eval15") for kind in ("low", "high"))


def resolve_lol_root(data_dir: str | Path) -> Path:
    root = Path(data_dir)
    for candidate in (root, root / "lol_dataset"):
        if _has_lol_layout(candidate):
            return candidate
    found = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    raise FileNotFoundError(
        f"LOL-v1 directory structure (our485/eval15 with low/high) not found under {root}. Found subdirs: {found}"
    )


def build_lol_split(our485_low_dir: str | Path, seed: int = 42, val_count: int = 50) -> dict[str, list[str]]:
    low_dir = Path(our485_low_dir)
    names = _validate_pair_dir(low_dir.parent)
    if val_count >= len(names):
        raise ValueError(f"val_count ({val_count}) must be smaller than dataset size ({len(names)})")
    shuffled = list(names)
    random.Random(seed).shuffle(shuffled)
    val_names = sorted(shuffled[:val_count])
    train_names = sorted(shuffled[val_count:])
    return {"train": train_names, "val": val_names}


def save_lol_split(split_dict: dict[str, list[str]], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_dict, indent=2), encoding="utf-8")
    return path


def load_lol_split(split_path: str | Path) -> dict[str, list[str]]:
    return json.loads(Path(split_path).read_text(encoding="utf-8"))


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)
    # PyTorch reflect padding fails when padding exceeds edge length minus one.
    mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    was_3d = tensor.ndim == 3
    inp = tensor.unsqueeze(0) if was_3d else tensor
    padded = F.pad(inp, (0, pad_w, 0, pad_h), mode=mode)
    return (padded.squeeze(0) if was_3d else padded), (h, w)


def unpad_tensor(tensor: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
    h, w = orig_hw
    return tensor[..., :h, :w]


def _pil_to_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class LOLDataset(Dataset):
    """Anti-leakage LOL-v1 dataset loader enforcing locked test split access."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        split_file: str | Path | None = None,
        patch_size: int = 128,
        seed: int = 42,
        allow_test: bool = False,
        val_count: int | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")
        if split == "test" and not allow_test:
            raise PermissionError("LOL-v1 eval15 test split is locked; pass allow_test=True only for final evaluation.")

        self.root = resolve_lol_root(data_dir)
        self.split = split
        self.patch_size = patch_size
        self.seed = seed

        if split == "test":
            self.pair_dir = self.root / "eval15"
            self.filenames = _validate_pair_dir(self.pair_dir)
        else:
            self.pair_dir = self.root / "our485"
            all_names = _validate_pair_dir(self.pair_dir)
            if split_file is not None and Path(split_file).is_file():
                split_map = load_lol_split(split_file)
            else:
                # Guarantee exact 435/50 split on the 485-pair LOL-v1 dataset even before --save-split.
                eff_val = val_count if val_count is not None else (50 if len(all_names) >= 100 else max(1, len(all_names) // 4))
                split_map = build_lol_split(self.pair_dir / "low", seed=seed, val_count=eff_val)
            self.filenames = split_map[split]

    def __len__(self) -> int:
        return len(self.filenames)

    def _sync_augment(self, low: torch.Tensor, high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ps = self.patch_size
        _, h, w = low.shape
        if h < ps or w < ps:
            pad_h, pad_w = max(0, ps - h), max(0, ps - w)
            low = F.pad(low.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
            high = F.pad(high.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
            _, h, w = low.shape

        # Use PyTorch RNG so spawned DataLoader workers diverge cleanly per worker and epoch.
        top = int(torch.randint(0, h - ps + 1, (1,)).item()) if h > ps else 0
        left = int(torch.randint(0, w - ps + 1, (1,)).item()) if w > ps else 0
        low = low[:, top : top + ps, left : left + ps]
        high = high[:, top : top + ps, left : left + ps]

        if bool(torch.rand(1).item() < 0.5):
            low, high = low.flip(-1), high.flip(-1)
        if bool(torch.rand(1).item() < 0.5):
            low, high = low.flip(-2), high.flip(-2)
        rot_k = int(torch.randint(0, 4, (1,)).item())
        if rot_k:
            low = torch.rot90(low, rot_k, dims=(-2, -1))
            high = torch.rot90(high, rot_k, dims=(-2, -1))
        return low.contiguous(), high.contiguous()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        fname = self.filenames[idx]
        low = _pil_to_tensor(self.pair_dir / "low" / fname)
        high = _pil_to_tensor(self.pair_dir / "high" / fname)
        if self.split == "train":
            low, high = self._sync_augment(low, high)
        return {"low": low, "high": high, "name": fname}


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze deterministic LOL-v1 train/val split.")
    parser.add_argument("--data-dir", required=True, help="Path containing our485/ and eval15/.")
    parser.add_argument("--save-split", default="splits/lol_v1_split.json", help="Output JSON split path.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-count", type=int, default=50)
    args = parser.parse_args()

    root = resolve_lol_root(args.data_dir)
    split_dict = build_lol_split(root / "our485" / "low", seed=args.seed, val_count=args.val_count)
    out = save_lol_split(split_dict, args.save_split)
    print(f"Saved split train={len(split_dict['train'])}, val={len(split_dict['val'])} -> {out}")


if __name__ == "__main__":
    main()
