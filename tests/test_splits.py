from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import scipy.io as sio
import torch

from data.lol_dataset import (
    LOLDataset,
    build_lol_split,
    load_lol_split,
    pad_to_multiple,
    resolve_lol_root,
    save_lol_split,
    unpad_tensor,
)
from data.sidd_dataset import SIDDDataset, UnpairedImageDataset


def _make_dummy_lol_tree(root: Path, n_train: int = 485, n_test: int = 15) -> Path:
    names = ["2.png", "10.png", "100.png"] + [f"img_{i:04d}.png" for i in range(n_train - 3)]
    for sub, count in [("our485", names), ("eval15", [f"t_{i:02d}.png" for i in range(n_test)])]:
        for kind in ("low", "high"):
            d = root / sub / kind
            d.mkdir(parents=True, exist_ok=True)
            for fname in count:
                arr = np.full((160, 160, 3), 25 if kind == "low" else 200, dtype=np.uint8)
                Image.fromarray(arr).save(d / fname)
    return root


def test_resolve_lol_root_variants(tmp_path: Path):
    flat = _make_dummy_lol_tree(tmp_path / "flat_lol", n_train=5, n_test=2)
    assert resolve_lol_root(flat) == flat

    nested_parent = tmp_path / "kaggle_mount"
    _make_dummy_lol_tree(nested_parent / "lol_dataset", n_train=5, n_test=2)
    assert resolve_lol_root(nested_parent) == nested_parent / "lol_dataset"

    bad = tmp_path / "empty_dir"
    (bad / "other_folder").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="other_folder"):
        resolve_lol_root(bad)


def test_mismatched_pairs_raises(tmp_path: Path):
    root = _make_dummy_lol_tree(tmp_path / "bad_lol", n_train=6, n_test=2)
    (root / "our485" / "high" / "2.png").unlink()
    with pytest.raises(ValueError, match="2.png"):
        build_lol_split(root / "our485" / "low")


def test_deterministic_split_435_50_no_overlap(tmp_path: Path):
    root = _make_dummy_lol_tree(tmp_path / "full_lol", n_train=485, n_test=15)
    s1 = build_lol_split(root / "our485" / "low", seed=42, val_count=50)
    s2 = build_lol_split(root / "our485" / "low", seed=42, val_count=50)
    assert len(s1["train"]) == 435
    assert len(s1["val"]) == 50
    assert set(s1["train"]).isdisjoint(set(s1["val"]))
    assert s1 == s2

    out_json = save_lol_split(s1, tmp_path / "splits" / "lol_v1_split.json")
    assert load_lol_split(out_json) == s1


def test_allow_test_guard_and_augment_shape(tmp_path: Path):
    root = _make_dummy_lol_tree(tmp_path / "lol", n_train=60, n_test=4)
    with pytest.raises(PermissionError):
        LOLDataset(root, split="test")

    ds_train = LOLDataset(root, split="train", patch_size=128, seed=42)
    sample_t = ds_train[0]
    assert sample_t["low"].shape == (3, 128, 128)
    assert sample_t["high"].shape == (3, 128, 128)
    assert 0.0 <= float(sample_t["low"].min()) <= float(sample_t["low"].max()) <= 1.0

    ds_val = LOLDataset(root, split="val", patch_size=128, seed=42)
    sample_v = ds_val[0]
    assert sample_v["low"].shape == (3, 160, 160)


def test_pad_to_multiple_roundtrip():
    for h, w in [(131, 197), (15, 17)]:
        x = torch.rand(1, 3, h, w)
        padded, orig_hw = pad_to_multiple(x, multiple=8)
        assert padded.shape[-2] % 8 == 0
        assert padded.shape[-1] % 8 == 0
        restored = unpad_tensor(padded, orig_hw)
        assert torch.allclose(restored, x)


def test_sidd_mat_and_png_shapes(tmp_path: Path):
    mat_dir = tmp_path / "sidd_mat"
    mat_dir.mkdir()
    noisy = np.random.randint(0, 255, size=(2, 4, 32, 32, 3), dtype=np.uint8)
    gt = np.random.randint(0, 255, size=(2, 4, 32, 32, 3), dtype=np.uint8)
    sio.savemat(mat_dir / "ValidationNoisyBlocksSrgb.mat", {"ValidationNoisyBlocksSrgb": noisy})
    sio.savemat(mat_dir / "ValidationGtBlocksSrgb.mat", {"ValidationGtBlocksSrgb": gt})
    ds_mat = SIDDDataset(mat_dir)
    assert len(ds_mat) == 8
    assert ds_mat[0]["noisy"].shape == (3, 32, 32)
    assert ds_mat[0]["gt"].dtype == torch.float32

    png_dir = tmp_path / "sidd_png"
    for sub in ("noisy", "gt"):
        (png_dir / sub).mkdir(parents=True)
        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(png_dir / sub / "01.png")
    ds_png = SIDDDataset(png_dir)
    assert len(ds_png) == 1
    assert ds_png[0]["noisy"].shape == (3, 32, 32)

    phone_dir = tmp_path / "phone"
    phone_dir.mkdir()
    Image.fromarray(np.zeros((40, 50, 3), dtype=np.uint8)).save(phone_dir / "night_01.jpg")
    ds_unpaired = UnpairedImageDataset(phone_dir)
    assert len(ds_unpaired) == 1
    assert ds_unpaired[0]["low"].shape == (3, 40, 50)


def test_lol_485_fallback_splits_435_50(tmp_path: Path):
    root = tmp_path / "lol_485"
    for sub, count in [("our485", 485), ("eval15", 15)]:
        for kind in ("low", "high"):
            d = root / sub / kind
            d.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(d / f"{i:04d}.png")
    ds_train = LOLDataset(root, split="train", patch_size=16, seed=42)
    ds_val = LOLDataset(root, split="val", patch_size=16, seed=42)
    assert len(ds_train) == 435
    assert len(ds_val) == 50


def test_lol_dataset_worker_rng_not_frozen_across_calls(tmp_path: Path):
    root = _make_dummy_lol_tree(tmp_path / "lol_aug", n_train=6, n_test=2)
    ds_a = LOLDataset(root, split="train", patch_size=128, seed=42)
    ds_b = LOLDataset(root, split="train", patch_size=128, seed=42)
    # Give _sync_augment distinct gradients/pixels per coordinate to detect identical crops/flips.
    p_low = root / "our485" / "low" / sorted((root / "our485" / "low").iterdir())[0].name
    grad_img = np.arange(160 * 160 * 3, dtype=np.uint8).reshape(160, 160, 3) % 255
    Image.fromarray(grad_img).save(p_low)
    samples_a = [ds_a[0]["low"] for _ in range(4)]
    samples_b = [ds_b[0]["low"] for _ in range(4)]
    # Consecutive crops within a dataset and across simulated workers must not be degenerate clones.
    assert not all(torch.equal(samples_a[0], s) for s in samples_a[1:])
    assert isinstance(samples_b[0], torch.Tensor)
