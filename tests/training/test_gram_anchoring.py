"""Gram anchoring of a pretrained ViT encoder (``trainer_config.gram_anchoring``).

Tiny random timm ViTs only (``weights: false``), so nothing is downloaded: the
loss and its white-noise subspace, the factory (training only, teacher outside
the state dict, no Hub access when the teacher is the backbone's own model), the
``bbox_detr`` training step, and ``SPDAdamW`` anchored on the teacher.
"""

import importlib.util

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("transformers")
if importlib.util.find_spec("timm") is None:
    pytest.skip("needs the `timm` package", allow_module_level=True)

import timm  # noqa: E402

from sleap_nn.config.trainer_config import GramAnchoringConfig  # noqa: E402
from sleap_nn.training.gram_anchoring import DINOv3GramAnchor  # noqa: E402
from tests.architectures.detr.test_pretrained_detr import (  # noqa: E402
    _module,
    _training_cfg,
    _write_config,
)


def _vit():
    torch.manual_seed(0)
    return timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        img_size=64,
        embed_dim=32,
        depth=2,
        num_heads=2,
        dynamic_img_size=True,
    ).eval()


def _tokens(vit, x):
    anchor = DINOv3GramAnchor(teacher_enc=vit)
    return anchor._teacher_last_tokens(anchor._imagenet_normalize(x))


def test_loss_is_zero_against_itself_and_trains_the_student_only():
    vit = _vit()
    anchor = DINOv3GramAnchor(teacher_enc=vit, sub_batch_size=8)
    x = torch.rand(3, 3, 64, 64)
    own = _tokens(_vit(), x)
    assert float(anchor.compute_loss(own, x)) < 1e-10
    student = torch.randn_like(own, requires_grad=True)
    loss = anchor.compute_loss(student, x)
    assert float(loss) > 0
    loss.backward()
    assert student.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in vit.parameters())
    # Sub-batching: a random subset of the batch, still a scalar.
    sub = DINOv3GramAnchor(teacher_enc=_vit(), sub_batch_size=2)
    assert sub.compute_loss(student.detach(), x).shape == ()


def test_two_x_teacher_is_resized_to_the_student_grid():
    anchor = DINOv3GramAnchor(teacher_enc=_vit(), scale_factor=2)
    x = torch.rand(2, 3, 64, 64)
    student = torch.randn(2, 32, 4, 4)
    assert torch.isfinite(anchor.compute_loss(student, x))
    # Grayscale inputs are replicated to the teacher's 3 channels.
    assert torch.isfinite(anchor.compute_loss(student, x[:, :1]))
    with pytest.raises(ValueError, match="scale_factor"):
        DINOv3GramAnchor(teacher_enc=_vit(), scale_factor=3)


def test_white_noise_subspace_is_orthonormal_cached_and_used():
    anchor = DINOv3GramAnchor(
        teacher_enc=_vit(), gram_anchor_psc_k=3, psc_noise_hw=(64, 64)
    )
    basis = anchor.get_psc_basis(torch.device("cpu"))
    assert basis.shape == (32, 3)
    torch.testing.assert_close(basis.T @ basis, torch.eye(3), atol=1e-5, rtol=0)
    assert anchor.get_psc_basis(torch.device("cpu")) is basis
    x = torch.rand(2, 3, 64, 64)
    student = torch.randn(2, 32, 4, 4)
    plain = DINOv3GramAnchor(teacher_enc=_vit())
    assert not torch.isclose(
        anchor.compute_loss(student, x), plain.compute_loss(student, x)
    )
    with pytest.raises(ValueError, match="gram_anchor_psc_k"):
        DINOv3GramAnchor(teacher_enc=_vit(), gram_anchor_psc_k=-1)


def test_config_defaults_and_validation():
    cfg = GramAnchoringConfig()
    assert not cfg.enabled and cfg.scale_factor == 1 and cfg.gram_anchor_psc_k == 0
    with pytest.raises(ValueError):
        GramAnchoringConfig(scale_factor=3)
    with pytest.raises(ValueError):
        GramAnchoringConfig(sub_batch_size=0)


def _gram_module(tmp_path, monkeypatch, **gram):
    cfg = _training_cfg(_write_config(tmp_path, "timm"), tmp_path)
    cfg.trainer_config.gram_anchoring = OmegaConf.structured(
        GramAnchoringConfig(enabled=True, **gram)
    )
    # The teacher is the backbone's own model: it must not touch the Hub.
    import os

    import transformers

    local = transformers.AutoConfig.from_pretrained

    def no_hub(name, *args, **kwargs):
        # The backbone reads its local config directory; a Hub id would mean a
        # second (downloaded) teacher.
        if not os.path.isdir(str(name)):
            raise AssertionError("the Gram teacher must not be loaded from the Hub")
        return local(name, *args, **kwargs)

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", no_hub)
    return _module(cfg), cfg


def test_factory_builds_a_frozen_copy_outside_the_state_dict(tmp_path, monkeypatch):
    plain = _module(_training_cfg(_write_config(tmp_path, "timm"), tmp_path))
    assert plain.gram_anchor is None
    module, _ = _gram_module(tmp_path, monkeypatch, teacher_weights=False)
    anchor = module.gram_anchor
    assert isinstance(anchor, DINOv3GramAnchor)
    assert set(module.state_dict()) == set(plain.state_dict())
    assert not any(p.requires_grad for p in anchor.teacher.parameters())
    enc_sd = module.model.backbone.enc.state_dict()
    for name, value in anchor.teacher.state_dict().items():
        assert torch.equal(value, enc_sd[name]), name
    assert anchor.teacher is not module.model.backbone.enc


def test_bbox_detr_training_step_adds_the_gram_loss(tmp_path, monkeypatch):
    from sleap_nn.data.bboxes import SetTargetEncoder

    module, _ = _gram_module(tmp_path, monkeypatch, teacher_weights=False, weight=0.5)
    module.train()
    logged = {}
    monkeypatch.setattr(module, "log", lambda k, v, **kw: logged.__setitem__(k, v))
    encoder = SetTargetEncoder(max_targets=2)
    batch = torch.utils.data.default_collate(
        [
            encoder(torch.tensor([[4.0, 6.0, 40.0, 60.0]]), torch.tensor([0]), (64, 64))
            | {"image": torch.randint(0, 255, (1, 3, 64, 64), dtype=torch.uint8)}
            for _ in range(2)
        ]
    )
    total = module.training_step(batch, 0)
    assert torch.isfinite(total)
    assert {"train/gram_loss", "train/gram_raw"} <= set(logged)
    torch.testing.assert_close(
        logged["train/gram_loss"], 0.5 * logged["train/gram_raw"]
    )
    total.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in module.model.backbone.enc.parameters()
    )


def _spd_module(tmp_path, monkeypatch, pretrained_snapshot=True, **gram):
    module, _ = _gram_module(tmp_path, monkeypatch, teacher_weights=False, **gram)
    module.optimizer = "SPDAdamW"
    module.spd_lambda = 0.5
    backbone = module.model.backbone
    # The tiny backbone is random (weights: false); a snapshot stands in for the
    # weights a real pretrained load records.
    backbone._pretrained_sd = (
        {k: v.clone() for k, v in backbone.enc.state_dict().items()}
        if pretrained_snapshot
        else None
    )
    return module


def _warnings_of(fn):
    from loguru import logger

    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        result = fn()
    finally:
        logger.remove(handler)
    return result, "".join(messages)


def test_spdadamw_projects_only_decayed_pretrained_encoder_weights(
    tmp_path, monkeypatch
):
    import re

    module = _spd_module(tmp_path, monkeypatch)
    module.weight_decay = 1e-4
    opt = module._build_optimizer()
    enc = module.model.backbone.enc
    name_of = {id(p): n for n, p in enc.named_parameters()}
    marked = {id(p) for g in opt.param_groups if g["spd"] for p in g["params"]}
    assert marked and marked <= set(name_of)
    for pid in marked:
        name = name_of[pid]
        assert not re.search(
            r"bias|norm|pos_embed|cls_token|reg_token|gamma", name
        ), name
    for group in opt.param_groups:
        if group["spd"]:
            assert group["weight_decay"] > 0 and not group["name"].endswith("no_decay")
    # Anchors are the pretrained snapshot.
    snap = module.model.backbone._pretrained_sd
    assert set(opt._anchors) == marked
    for pid, anchor in opt._anchors.items():
        assert torch.equal(anchor, snap[name_of[pid]])


def test_spdadamw_without_weight_decay_projects_nothing(tmp_path, monkeypatch):
    module = _spd_module(tmp_path, monkeypatch)
    module.weight_decay = None
    opt, text = _warnings_of(module._build_optimizer)
    assert not any(g["spd"] for g in opt.param_groups)
    assert "weight_decay is unset" in text


def test_spdadamw_without_pretrained_weights_projects_nothing(tmp_path, monkeypatch):
    # Random backbone and a random (teacher_weights: false) Gram teacher.
    module = _spd_module(tmp_path, monkeypatch, pretrained_snapshot=False)
    module.weight_decay = 1e-4
    assert module.gram_anchor is not None and not module.gram_anchor.pretrained
    opt, text = _warnings_of(module._build_optimizer)
    assert not any(g["spd"] for g in opt.param_groups)
    assert "no pretrained encoder weights" in text


def test_gram_anchoring_is_refused_for_other_model_types(config):
    from sleap_nn.training.lightning_modules import LightningModel

    cfg = config.copy()
    cfg.trainer_config.gram_anchoring = OmegaConf.structured(
        GramAnchoringConfig(enabled=True)
    )
    # The fixture is a centered_instance model, which is a supported type: swap
    # its head for a single_instance one, which is not.
    heads = cfg.model_config.head_configs
    confmaps = OmegaConf.to_container(heads.centered_instance.confmaps)
    confmaps.pop("anchor_part")
    heads.single_instance = {"confmaps": confmaps}
    heads.centered_instance = None
    with pytest.raises(ValueError, match="gram_anchoring is supported for"):
        LightningModel.get_lightning_model_from_config(cfg)


def test_gram_anchoring_on_centered_instance_needs_a_timm_vit(config):
    from sleap_nn.training.lightning_modules import LightningModel

    # centered_instance passes the model-type check; its UNet backbone does not.
    cfg = config.copy()
    cfg.trainer_config.gram_anchoring = OmegaConf.structured(
        GramAnchoringConfig(enabled=True)
    )
    with pytest.raises(ValueError, match="built from a timm ViT"):
        LightningModel.get_lightning_model_from_config(cfg)
