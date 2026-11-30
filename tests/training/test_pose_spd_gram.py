"""``SPDAdamW`` and Gram anchoring on a pretrained-ViT ``centered_instance`` model.

The shipped pose configuration trains with ``SPDAdamW`` (``weight_decay``,
``layer_decay``, ``encoder_lr_scale`` 0.75 or 1.0) and Gram anchoring against
the backbone's own pretrained timm model (``teacher_weights: true``,
``scale_factor: 2``, ``gram_anchor_psc_k: 16``), with the backbone either warm
started from an earlier model (``pretrained.weights: false`` + ``init_from``) or
loaded pretrained (``weights: true``). Offline: a tiny timm ViT config is written
locally and "pretrained" weights are faked with values that differ from the
warm-start ones, so the tests can tell which values every part holds.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("transformers")
if importlib.util.find_spec("timm") is None:
    pytest.skip("needs the `timm` package", allow_module_level=True)

from sleap_nn.training.lightning_modules import LightningModel  # noqa: E402
from sleap_nn.training.optim import split_weight_decay  # noqa: E402
from tests.architectures.detr.test_pretrained_detr import _write_config  # noqa: E402

PRETRAINED_VALUE = 0.25  # every "pretrained" parameter (offset per tensor below)
WARM_VALUE = -0.5  # every warm-start parameter


def _fake_pretrained(module):
    with torch.no_grad():
        for i, (_, p) in enumerate(module.named_parameters()):
            p.fill_(PRETRAINED_VALUE + 1e-3 * i)
    return module


@pytest.fixture
def fake_hub(monkeypatch):
    """`TimmWrapperModel.from_pretrained` without a download (fake weights)."""
    from transformers import TimmWrapperModel

    def from_pretrained(name, config=None, **kwargs):
        return _fake_pretrained(TimmWrapperModel(config))

    monkeypatch.setattr(TimmWrapperModel, "from_pretrained", from_pretrained)


def _config(config, model_dir, weights, lr_scale, init_from=None):
    cfg = config.copy()
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = {
        "model_name": model_dir,
        "weights": weights,
        "in_channels": 3,
        "mode": "decoder",
        "vit_decoder": "classic",
        "output_stride": 4,
        "max_stride": 32,
    }
    cfg.model_config.head_configs.centered_instance.confmaps.output_stride = 4
    cfg.model_config.init_from = init_from
    cfg.trainer_config.optimizer_name = "SPDAdamW"
    cfg.trainer_config.optimizer = {
        "lr": 1e-4,
        "weight_decay": 0.1,
        "layer_decay": 0.75,
        "encoder_lr_scale": lr_scale,
        "spd_lambda": 0.75,
    }
    cfg.trainer_config.gram_anchoring = {
        "enabled": True,
        "teacher_weights": True,
        "weight": 0.05,
        "scale_factor": 2,
        "gram_anchor_psc_k": 16,
    }
    from sleap_nn.config.training_job_config import verify_training_cfg

    return verify_training_cfg(cfg)


def _warm_start_dir(tmp_path, config, model_dir):
    """A model directory whose weights are all WARM_VALUE (an "earlier" model)."""
    cfg = _config(config, model_dir, weights=False, lr_scale=1.0)
    cfg.trainer_config.gram_anchoring = None
    src = LightningModel.get_lightning_model_from_config(cfg)
    with torch.no_grad():
        for p in src.parameters():
            p.fill_(WARM_VALUE)
    out = tmp_path / "warm"
    out.mkdir()
    torch.save({"state_dict": src.state_dict()}, out / "best.ckpt")
    OmegaConf.save(cfg, out / "training_config.yaml")
    return out


def _pose_rule_spd_ids(module, weight_decay):
    """The expected SPD marking, as param ids.

    The encoder's decay groups, plus any decaying group made only of encoder
    parameters.
    """
    groups = split_weight_decay(module._trainable_param_groups(), module, weight_decay)
    enc = module.model.backbone.enc
    enc_ids = {id(p) for p in enc.parameters()}
    marked = set()
    for g in groups:
        name = str(g.get("name", ""))
        if name.startswith("encoder") and not name.endswith("/no_decay"):
            marked |= {id(p) for p in g["params"]}
        elif g.get("weight_decay", 0.0) > 0 and all(
            id(p) in enc_ids for p in g["params"]
        ):
            marked |= {id(p) for p in g["params"]}
    return marked


def _is_pretrained(t: torch.Tensor) -> bool:
    return bool((t >= PRETRAINED_VALUE - 1e-6).all())


@pytest.mark.parametrize("lr_scale", [0.75, 1.0])
@pytest.mark.parametrize("variant", ["warm_start", "pretrained"])
def test_shipped_pose_spd_and_gram(tmp_path, config, fake_hub, variant, lr_scale):
    model_dir = _write_config(tmp_path, "timm")
    if variant == "warm_start":
        warm = _warm_start_dir(tmp_path, config, model_dir)
        cfg = _config(config, model_dir, False, lr_scale, init_from={"path": str(warm)})
    else:
        cfg = _config(config, model_dir, True, lr_scale)
    module = LightningModel.get_lightning_model_from_config(cfg)
    backbone = module.model.backbone
    enc_named = dict(backbone.enc.named_parameters())

    if variant == "warm_start":
        # The backbone holds the warm-start weights and has no pretrained snapshot.
        assert backbone._pretrained_sd is None
        assert all(bool((p == WARM_VALUE).all()) for p in enc_named.values())
    else:
        assert all(_is_pretrained(p) for p in enc_named.values())

    # The Gram teacher is the PRETRAINED model in both variants (never a copy of
    # the warm-started encoder).
    anchor = module.gram_anchor
    assert anchor is not None and anchor.pretrained
    teacher_sd = anchor.pretrained_encoder_state_dict()
    assert all(_is_pretrained(v) for v in teacher_sd.values() if v.is_floating_point())

    # Per-depth encoder groups exist even at encoder_lr_scale 1.0 (layer_decay).
    groups = module._trainable_param_groups()
    assert any(str(g.get("name", "")).startswith("encoder/") for g in groups)

    opt = module._build_optimizer()
    projected = {id(p) for g in opt.param_groups if g["spd"] for p in g["params"]}
    assert projected == _pose_rule_spd_ids(module, 0.1)
    name_of = {id(p): n for n, p in enc_named.items()}
    assert projected and projected <= set(name_of)
    for pid in projected:
        assert enc_named[name_of[pid]].dim() >= 2, name_of[pid]
    # Anchors are the pretrained values, not the warm start.
    assert set(opt._anchors) == projected
    for pid, value in opt._anchors.items():
        assert _is_pretrained(value), name_of[pid]


def test_snapshot_survives_later_checkpoint_loads(tmp_path, config, fake_hub):
    """The pretrained snapshot is a copy: neither init_from nor a later load changes it."""
    model_dir = _write_config(tmp_path, "timm")
    warm = _warm_start_dir(tmp_path, config, model_dir)
    cfg = _config(config, model_dir, True, 0.75, init_from={"path": str(warm)})
    module = LightningModel.get_lightning_model_from_config(cfg)
    backbone = module.model.backbone
    # init_from ran after the snapshot: the encoder is warm, the snapshot pretrained.
    assert all(bool((p == WARM_VALUE).all()) for p in backbone.enc.parameters())
    assert all(
        _is_pretrained(v)
        for v in backbone._pretrained_sd.values()
        if v.is_floating_point()
    )
    # A checkpoint load afterwards does not touch the snapshot either.
    sd = {
        k: torch.full_like(v, 7.0) if v.is_floating_point() else v
        for k, v in module.state_dict().items()
    }
    module.load_state_dict(sd)
    assert all(
        _is_pretrained(v)
        for v in backbone._pretrained_sd.values()
        if v.is_floating_point()
    )
    opt = module._build_optimizer()
    assert opt._anchors and all(_is_pretrained(v) for v in opt._anchors.values())
    # The teacher (built from the snapshot here) is pretrained too.
    assert all(
        _is_pretrained(v)
        for v in module.gram_anchor.pretrained_encoder_state_dict().values()
        if v.is_floating_point()
    )


def test_gram_loss_in_a_centered_instance_training_step(tmp_path, config, fake_hub):
    model_dir = _write_config(tmp_path, "timm")
    module = LightningModel.get_lightning_model_from_config(
        _config(config, model_dir, True, 0.75)
    ).train()
    logged = {}
    module.log = lambda k, v, **kw: logged.__setitem__(k, v)
    batch = {
        "instance_image": torch.randint(0, 255, (2, 1, 3, 64, 64), dtype=torch.uint8),
        "instance": torch.rand(2, 1, 2, 2) * 60,
        "confidence_maps": torch.rand(2, 1, 2, 16, 16),
    }
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss) and {"train/gram_loss", "train/gram_raw"} <= set(logged)
    loss.backward()
    missing = [
        n for n, p in module.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing, missing[:5]
