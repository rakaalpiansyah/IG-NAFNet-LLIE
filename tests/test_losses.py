import torch

from utils.color_ops import rgb_to_ycbcr
from utils.losses import (
    CharbonnierLoss,
    YCbCrDecoupledLoss,
    ZeroDCELoss,
    build_loss,
)


def test_bt601_conversion_black_white_and_gradient():
    black = torch.zeros(1, 3, 8, 8, requires_grad=True)
    yb, cbb, crb = rgb_to_ycbcr(black)
    assert torch.allclose(yb, torch.zeros_like(yb), atol=1e-5)
    assert torch.allclose(cbb, torch.full_like(cbb, 0.5), atol=1e-5)
    assert torch.allclose(crb, torch.full_like(crb, 0.5), atol=1e-5)
    (yb.sum() + cbb.sum() + crb.sum()).backward()
    assert black.grad is not None and torch.isfinite(black.grad).all()

    white = torch.ones(1, 3, 8, 8)
    yw, cbw, crw = rgb_to_ycbcr(white)
    assert torch.allclose(yw, torch.ones_like(yw), atol=1e-5)
    assert torch.allclose(cbw, torch.full_like(cbw, 0.5), atol=1e-5)
    assert torch.allclose(crw, torch.full_like(crw, 0.5), atol=1e-5)


def test_losses_extreme_inputs_finite():
    decoupled = YCbCrDecoupledLoss(w_charb=1.0, alpha_y=0.1, beta_cbcr=0.05)
    charb = CharbonnierLoss(eps=1e-3)
    zdce_loss = ZeroDCELoss(w_spa=1.0, w_exp=10.0, patch_size=16, mean_val=0.6, w_col=5.0, w_tva=200.0)

    for val in (0.0, 1.0):
        pred = torch.full((2, 3, 32, 32), val, requires_grad=True)
        target = torch.full((2, 3, 32, 32), 1.0 - val)
        curves = torch.zeros(2, 24, 32, 32, requires_grad=True)

        l_dec = decoupled(pred, target)
        l_ch = charb(pred, target)
        l_z = zdce_loss(target, pred, curves)
        for loss_val in (l_dec, l_ch, l_z):
            assert torch.isfinite(loss_val)

        total = l_dec + l_ch + l_z
        total.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
        assert curves.grad is not None and torch.isfinite(curves.grad).all()


def test_ycbcr_loss_decreases_one_opt_step():
    criterion = build_loss(
        {"loss": {"type": "ycbcr_decoupled", "eps": 1e-3, "w_charb": 1.0, "alpha_y": 0.1, "beta_cbcr": 0.05}}
    )
    target = torch.rand(1, 3, 32, 32)
    assert float(criterion(target, target)) < 2e-3

    pred = torch.nn.Parameter(torch.rand(1, 3, 32, 32))
    opt = torch.optim.AdamW([pred], lr=5e-2)
    before = float(criterion(pred, target))
    opt.zero_grad()
    criterion(pred, target).backward()
    opt.step()
    after = float(criterion(pred, target))
    assert after < before


def test_zero_dce_loss_tiny_spatial_input_safe():
    zdce = ZeroDCELoss(w_spa=1.0, w_exp=10.0, patch_size=16, mean_val=0.6, w_col=5.0, w_tva=200.0)
    low = torch.rand(1, 3, 8, 8)
    enh = torch.rand(1, 3, 8, 8, requires_grad=True)
    curves = torch.zeros(1, 24, 8, 8, requires_grad=True)
    loss = zdce(low, enh, curves)
    assert torch.isfinite(loss)
    loss.backward()
