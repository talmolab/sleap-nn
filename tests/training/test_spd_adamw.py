"""``SPDAdamW``: AdamW with Selective Projection Decay toward pretrained weights."""

import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.config.trainer_config import OptimizerConfig, TrainerConfig
from sleap_nn.training.optim import SPDAdamW


def _params(seed=0, n=2):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(4, 3, generator=g)) for _ in range(n)]


def _step(opt, params, grads):
    for p, g in zip(params, grads):
        p.grad = g.clone()
    opt.step()


def test_groups_without_spd_match_adamw_exactly():
    a, b = _params(), _params()
    grads = [torch.randn(4, 3) for _ in a]
    spd = SPDAdamW([{"params": a, "spd": False}], lr=1e-2, weight_decay=0.1)
    ref = torch.optim.AdamW(b, lr=1e-2, weight_decay=0.1)
    for _ in range(3):
        _step(spd, a, grads)
        _step(ref, b, grads)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_selective_radial_contraction_outward_only_and_cold_start():
    anchor = torch.zeros(4, 3)
    g = torch.ones(4, 3)

    def run(grad, init_val=2.0, lam=0.5):
        p = torch.nn.Parameter(torch.full((4, 3), init_val))
        q = torch.nn.Parameter(torch.full((4, 3), init_val))
        spd = SPDAdamW(
            [{"params": [p], "spd": True}],
            lr=0.1,
            spd_lambda=lam,
            spd_anchors={id(p): anchor},
        )
        ref = torch.optim.AdamW([q], lr=0.1, weight_decay=0.0)
        _step(spd, [p], [grad])
        _step(ref, [q], [grad])
        return p.detach(), q.detach()

    # Moving AWAY from anchor (p=+2, grad=-1 => -g=+1 => d_new > d_old):
    # exact geometric identity ||p - anchor|| == d_old + (1 - lam) * (d_new - d_old).
    p_out, q_out = run(-g, init_val=2.0, lam=0.5)
    d_old = torch.full((4, 3), 2.0).norm()
    d_new = (q_out - anchor).norm()
    expected_d = d_old + 0.5 * (d_new - d_old)
    assert torch.allclose((p_out - anchor).norm(), expected_d, atol=1e-5)

    # Moving TOWARD anchor (p=+2, grad=+1 => -g=-1 => d_new < d_old):
    # inward step passes through unchanged (exact match to pure AdamW with wd=0).
    p_in, q_in = run(g, init_val=2.0, lam=0.5)
    assert torch.allclose(p_in, q_in, atol=1e-6)

    # Starting right at the anchor, steady gradients still move the weights.
    p_cold = torch.nn.Parameter(anchor.clone())
    q_cold = torch.nn.Parameter(anchor.clone())
    spd = SPDAdamW(
        [{"params": [p_cold], "spd": True}],
        lr=0.05,
        spd_lambda=0.25,
        spd_anchors={id(p_cold): anchor},
    )
    ref = torch.optim.AdamW([q_cold], lr=0.05, weight_decay=0.0)
    for _ in range(10):
        _step(spd, [p_cold], [-g])
        _step(ref, [q_cold], [-g])
    assert (p_cold - anchor).norm() > 0.65 * (q_cold - anchor).norm()

    # spd_lambda=1 never lets the distance grow: from the anchor, nothing moves.
    frozen, _ = run(-g, init_val=0.0, lam=1.0)
    assert torch.allclose(frozen, anchor, atol=1e-6)


def test_spd_lambda_zero_and_validation():
    a, b = _params(), _params()
    grads = [torch.randn(4, 3) for _ in a]
    spd = SPDAdamW(
        [{"params": a, "spd": True}], lr=1e-2, weight_decay=0.1, spd_lambda=0.0
    )
    ref = torch.optim.AdamW(b, lr=1e-2, weight_decay=0.1)
    for _ in range(2):
        _step(spd, a, grads)
        _step(ref, b, grads)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    with pytest.raises(ValueError, match="spd_lambda"):
        SPDAdamW(_params(), spd_lambda=1.5)


def test_state_dict_round_trip_and_anchor_rebinding():
    params = _params()
    opt = SPDAdamW([{"params": params, "spd": True}], lr=1e-2)
    _step(opt, params, [torch.randn(4, 3) for _ in params])
    state = opt.state_dict()
    fresh = SPDAdamW([{"params": params, "spd": True}], lr=1e-2)
    fresh.load_state_dict(state)
    assert fresh.param_groups[0]["spd"] is True
    anchors = {id(p): torch.zeros_like(p) for p in params}
    fresh.set_spd_anchors(anchors)
    assert all(torch.equal(fresh._anchors[id(p)], torch.zeros_like(p)) for p in params)


def test_config_accepts_spdadamw_and_bounds_lambda():
    assert OptimizerConfig().spd_lambda == 0.75
    TrainerConfig(optimizer_name="SPDAdamW")
    with pytest.raises(ValueError, match="SPDAdamW"):
        TrainerConfig(optimizer_name="SGD")
    with pytest.raises(ValueError):
        OptimizerConfig(spd_lambda=1.5)
    # Schema round trip of the new key.
    cfg = OmegaConf.structured(OptimizerConfig(spd_lambda=0.25))
    assert cfg.spd_lambda == 0.25


def test_a_model_without_a_pretrained_encoder_trains_as_adamw(config):
    from loguru import logger

    from sleap_nn.training.lightning_modules import LightningModel

    cfg = config.copy()
    cfg.trainer_config.optimizer_name = "SPDAdamW"
    cfg.trainer_config.optimizer.weight_decay = 1e-4
    module = LightningModel.get_lightning_model_from_config(cfg)
    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        opt = module._build_optimizer()
    finally:
        logger.remove(handler)
    assert isinstance(opt, SPDAdamW)
    assert not any(g["spd"] for g in opt.param_groups)
    assert "no pretrained encoder weights" in "".join(messages)
