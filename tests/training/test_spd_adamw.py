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


def _spd_and_adamw(init, lam, anchor):
    """The same parameter under SPDAdamW and under AdamW without decay."""
    p, q = (torch.nn.Parameter(init.clone()) for _ in range(2))
    spd = SPDAdamW(
        [{"params": [p], "spd": True}],
        lr=0.1,
        spd_lambda=lam,
        spd_anchors={id(p): anchor},
    )
    return p, q, spd, torch.optim.AdamW([q], lr=0.1, weight_decay=0.0)


@pytest.mark.parametrize("lam", [0.5, 1.0])
def test_steps_the_gradient_supports_pass_through(lam):
    anchor = torch.zeros(4, 3)
    outward, inward = -torch.ones(4, 3), torch.ones(4, 3)
    # (start, gradients): away from the anchor along the descent direction, from
    # the anchor itself, and back toward the anchor.
    for start, grads in (
        (2.0, [outward] * 5),
        (0.0, [outward] * 5),
        (2.0, [inward] * 5),
    ):
        p, q, spd, ref = _spd_and_adamw(torch.full((4, 3), start), lam, anchor)
        for grad in grads:
            _step(spd, [p], [grad])
            _step(ref, [q], [grad])
        assert torch.equal(p, q)
        assert not torch.equal(p, torch.full((4, 3), start))


@pytest.mark.parametrize("lam", [0.5, 0.75, 1.0])
def test_unsupported_outward_steps_are_contracted(lam):
    anchor = torch.zeros(4, 3)
    p, q, spd, ref = _spd_and_adamw(torch.full((4, 3), 2.0), lam, anchor)
    # A supported step builds up outward momentum ...
    for opt, param in ((spd, p), (ref, q)):
        _step(opt, [param], [-torch.ones(4, 3)])
    assert torch.equal(p, q)
    d_old = (p.detach() - anchor).norm()
    # ... which carries the next step outward, against its gradient.
    for opt, param in ((spd, p), (ref, q)):
        _step(opt, [param], [torch.full((4, 3), 0.1)])
    d_new = (q.detach() - anchor).norm()
    assert d_new > d_old + 1e-2
    expected = d_old + (1.0 - lam) * (d_new - d_old)
    assert torch.allclose((p.detach() - anchor).norm(), expected, atol=1e-5)
    # Only the distance changes, not the direction from the anchor.
    scale = expected / d_new
    assert torch.allclose(p - anchor, scale * (q - anchor), atol=1e-5)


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
