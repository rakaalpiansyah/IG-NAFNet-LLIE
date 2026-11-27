from pathlib import Path
import torch

from models import build_model, enhance_image, load_model
from models.baselines.nafnet import NAFNet
from models.ig_nafnet import IG_NAFNet, IlluminationGate


def test_ig_nafnet_zero_init_illumination_gate():
    gate = IlluminationGate(channels=32, prior_channels=32)
    f = torch.randn(2, 32, 16, 16)
    l_prior = torch.randn(2, 32, 32, 32)
    out = gate(f, l_prior)
    assert torch.allclose(out, f, atol=1e-6)


def test_ig_nafnet_and_nafnet_shapes_and_backward():
    for cls in (IG_NAFNet, NAFNet):
        model = cls()
        x = torch.rand(2, 3, 128, 128)
        y = model(x)
        assert y.shape == (2, 3, 128, 128)
        y.sum().backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_models_odd_and_tiny_sizes_via_enhance_image():
    model = IG_NAFNet()
    for h, w in [(131, 197), (15, 17)]:
        x = torch.rand(1, 3, h, w)
        y = enhance_image(model, x, pad_mod=8)
        assert y.shape == (1, 3, h, w)
        assert 0.0 <= float(y.min()) <= float(y.max()) <= 1.0


def test_load_model_roundtrip(tmp_path: Path):
    cfg = {
        "model": {
            "type": "ig_nafnet",
            "in_channels": 3,
            "width": 32,
            "enc_blk_nums": [2, 2, 4],
            "middle_blk_num": 4,
            "dec_blk_nums": [2, 2, 2],
            "prior_channels": 32,
        }
    }
    model = build_model(cfg)
    ckpt_path = tmp_path / "ckpt.pth"
    torch.save({"model": model.state_dict()}, ckpt_path)

    loaded = load_model(cfg, ckpt_path, device="cpu")
    x = torch.rand(1, 3, 64, 64)
    assert torch.allclose(enhance_image(model, x), enhance_image(loaded, x), atol=1e-6)
