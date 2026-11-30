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


def test_projection_only_when_the_loss_does_not_support_the_deviation():
    anchor = torch.zeros(4, 3)
    g = torch.ones(4, 3)

    def run(grad):
        p = torch.nn.Parameter(torch.full((4, 3), 2.0))
        q = torch.nn.Parameter(torch.full((4, 3), 2.0))
        spd = SPDAdamW(
            [{"params": [p], "spd": True}],
            lr=0.1,
            spd_lambda=0.5,
            spd_anchors={id(p): anchor},
        )
        ref = torch.optim.AdamW([q], lr=0.1, weight_decay=0.0)
        _step(spd, [p], [grad])
        _step(ref, [q], [grad])
        return p.detach(), q.detach()

    # -g^T (theta - theta_0) < 0: the loss pulls toward the anchor, the
    # deviation is unsupported, so SPD projects it back even further.
    p, q = run(g)
    assert (p - anchor).norm() < (q - anchor).norm()
    # The loss asks to move further away: plain AdamW (no decay, no projection).
    p, q = run(-g)
    assert torch.allclose(p, q)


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
