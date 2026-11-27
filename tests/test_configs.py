from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    "e1_zero_dce.yaml",
    "e2_nafnet_l1.yaml",
    "e3_retinexformer_l1.yaml",
    "e4_ig_nafnet_charb.yaml",
    "e5_ig_nafnet_ycbcr.yaml",
]


def test_configs_locked_hyperparameters():
    for name in CONFIGS:
        cfg = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert cfg["training"]["seed"] == 42
        assert cfg["data"]["patch_size"] == 128
        assert cfg["data"]["batch_size"] == 8

    e1 = yaml.safe_load((ROOT / "configs" / "e1_zero_dce.yaml").read_text(encoding="utf-8"))
    assert e1["optimizer"]["type"] == "adam"
    assert e1["optimizer"]["lr"] == 1e-4
    assert e1["training"]["epochs"] == 50
    assert e1["training"]["checkpoint_metric"] == "val_loss"
    assert e1["loss"]["w_tva"] == 200.0

    e5 = yaml.safe_load((ROOT / "configs" / "e5_ig_nafnet_ycbcr.yaml").read_text(encoding="utf-8"))
    assert e5["scheduler"]["T_max"] == 150
    assert e5["training"]["epochs"] == 150
    assert e5["loss"]["alpha_y"] == 0.1
    assert e5["loss"]["beta_cbcr"] == 0.05
