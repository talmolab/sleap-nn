"""Tests for DWPose-style distillation (`trainer_config.distillation`)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sleap_nn.config.trainer_config import DistillationConfig, TrainerConfig
from sleap_nn.config.training_job_config import verify_training_cfg
from sleap_nn.training.distillation import (
    CHECKPOINT_KEY,
    TEACHER_IMAGE_KEY,
    Distiller,
    attach_distillation,
    load_teacher_model,
    node_group_weights,
    shared_node_channels,
)
from sleap_nn.training.losses import compute_weighted_mse_loss
from sleap_nn.training.lightning_modules import LightningModel

requires_transformers = pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None,
    reason="needs the `transformers` package (the `backbones` extra)",
)

HEAD = "CenteredInstanceConfmapsHead"


def _ci_config(ckpt_dir, part_names=None, filters=None):
    cfg = OmegaConf.load(Path(ckpt_dir) / "training_config.yaml")
    if part_names is not None:
        cfg.model_config.head_configs.centered_instance.confmaps.part_names = list(
            part_names
        )
    if filters is not None:
        cfg.model_config.backbone_config.unet.filters = filters
    return cfg


def _student(ckpt_dir, part_names=None, filters=8, seed=0):
    torch.manual_seed(seed)
    cfg = _ci_config(ckpt_dir, part_names=part_names, filters=filters)
    return LightningModel.get_lightning_model_from_config(cfg)


def _batch(n_nodes, b=2, size=96, node_weights=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    batch = {
        "instance_image": torch.rand(b, 1, 1, size, size, generator=g),
        "confidence_maps": torch.rand(b, 1, n_nodes, size // 2, size // 2, generator=g),
    }
    if node_weights is not None:
        batch["node_weights"] = torch.as_tensor(node_weights, dtype=torch.float32)
    return batch


def _supervised(student, batch):
    """The student's own training step with distillation switched off."""
    distiller, student.distiller = student.distiller, None
    try:
        return student.training_step(batch, 0)
    finally:
        student.distiller = distiller


# ------------------------------------------------------------------ config


def test_config_defaults_off():
    assert TrainerConfig().distillation is None
    cfg = DistillationConfig(teacher="t")
    assert (cfg.stage, cfg.alpha, cfg.beta, cfg.gamma) == (1, 1.0, 1.0, 1.0)
    assert cfg.supervised_weight is None and cfg.decay is None
    assert cfg.mask_unlabeled_nodes and cfg.teacher_input_scale == 1.0
    with pytest.raises(ValueError, match="needs a `teacher`"):
        DistillationConfig()
    DistillationConfig(stage=2)  # self-distillation needs no teacher
    with pytest.raises(ValueError):
        DistillationConfig(teacher="t", stage=3)


def test_config_teacher_crop_size():
    assert DistillationConfig(teacher="t").teacher_crop_size is None
    assert DistillationConfig(teacher="t", teacher_crop_size=384).teacher_crop_size
    cfg = DistillationConfig(teacher="t", teacher_crop_size=[384, 288])
    assert list(cfg.teacher_crop_size) == [384, 288]
    for bad in ([384], [384, 0], "big", [1.5, 2], 383.5, True, "384"):
        with pytest.raises(ValueError, match="int or"):
            DistillationConfig(teacher="t", teacher_crop_size=bad)
    with pytest.raises(ValueError, match="stage-1 option"):
        DistillationConfig(stage=2, teacher_crop_size=[384, 288])
    with pytest.raises(ValueError, match="not both"):
        DistillationConfig(
            teacher="t", teacher_crop_size=[384, 288], teacher_input_scale=1.5
        )
    # Also when either is assigned later.
    with pytest.raises(ValueError, match="not both"):
        cfg.teacher_input_scale = 1.5
    later = DistillationConfig(teacher="t", teacher_input_scale=1.5)
    with pytest.raises(ValueError, match="not both"):
        later.teacher_crop_size = [384, 288]


def test_config_key_validates(config):
    cfg = config.copy()
    cfg.trainer_config.distillation = {"teacher": "x", "alpha": 0.5}
    out = verify_training_cfg(cfg)
    assert out.trainer_config.distillation.alpha == 0.5
    assert out.trainer_config.distillation.trainable is None
    cfg.trainer_config.distillation = {"stage": 1}
    with pytest.raises(ValueError, match="needs a `teacher`"):
        verify_training_cfg(cfg)


# ------------------------------------------------------------------ pieces


def test_model_returns_backbone_outputs(minimal_instance_centered_instance_ckpt):
    model = _student(minimal_instance_centered_instance_ckpt).model.eval()
    x = torch.rand(2, 1, 96, 96)
    plain = model(x)
    out, bb = model(x, return_backbone_outputs=True)
    assert torch.equal(plain[HEAD], out[HEAD])
    assert {"outputs", "strides", "middle_output"} <= set(bb)
    assert torch.equal(model.forward_heads(bb)[HEAD], plain[HEAD])


def test_shared_node_channels_by_name():
    assert shared_node_channels(["B", "C", "A"], ["A", "B"]) == ([0, 2], [1, 0])
    with pytest.raises(ValueError, match="share no node"):
        shared_node_channels(["x"], ["A", "B"])


def test_load_teacher_is_frozen_and_exact(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    teacher, cfg = load_teacher_model(str(ckpt))
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    sd = torch.load(ckpt / "best.ckpt", map_location="cpu", weights_only=False)
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, sd["state_dict"][f"model.{k}"]), k
    # A `.ckpt` path works too.
    load_teacher_model(str(ckpt / "best.ckpt"))
    with pytest.raises(FileNotFoundError):
        load_teacher_model(str(ckpt / "nope.ckpt"))


# ------------------------------------------------------------------ stage 1


def test_stage1_teacher_outside_module_tree(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    n_params = sum(1 for _ in student.parameters())
    d = attach_distillation(student, {"teacher": str(ckpt)})
    assert student.distiller is d
    assert (d.student_idx, d.teacher_idx) == ([0, 2], [1, 0])
    # Only the projector joins the student; the teacher stays out of
    # parameters / state_dict / modules.
    assert sum(1 for _ in student.parameters()) == n_params + 2
    keys = [k for k in student.state_dict() if k.startswith("distiller.")]
    assert keys == ["distiller.projector.weight", "distiller.projector.bias"]
    teacher_params = {id(p) for p in d.teacher.parameters()}
    assert not teacher_params & {id(p) for p in student.parameters()}
    assert all(m is not d.teacher for m in student.modules())
    # Mode and device/dtype follow the student, but eval/frozen stays.
    student.train()
    assert not d.teacher.training
    student.to(torch.float64)
    assert next(d.teacher.parameters()).dtype == torch.float64


def test_stage1_loss_and_gradients(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    d = attach_distillation(student, {"teacher": str(ckpt), "alpha": 0.5})
    batch = _batch(3)
    supervised = _supervised(student, batch)
    total = student.training_step(batch, 0)

    x = torch.squeeze(batch["instance_image"], dim=1)
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, batch, None)
    t_out, t_bb = d.teacher(x, return_backbone_outputs=True)
    expected_hm = F.mse_loss(out[HEAD][:, [0, 2]], t_out[HEAD][:, [1, 0]])
    torch.testing.assert_close(terms["heatmap"], expected_hm)
    expected_feat = F.mse_loss(d.projector(bb["middle_output"]), t_bb["middle_output"])
    torch.testing.assert_close(terms["feat"], expected_feat)
    torch.testing.assert_close(
        total, supervised + 0.5 * terms["feat"] + 1.0 * terms["heatmap"]
    )

    total.backward()
    assert d.projector.weight.grad is not None
    assert d.projector.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in d.teacher.parameters())


def test_stage1_identical_teacher_gives_zero_heatmap_term(
    minimal_instance_centered_instance_ckpt,
):
    """A student that IS the teacher (same weights, same nodes) matches exactly."""
    ckpt = minimal_instance_centered_instance_ckpt
    student = LightningModel.get_lightning_model_from_config(_ci_config(ckpt))
    sd = torch.load(ckpt / "best.ckpt", map_location="cpu", weights_only=False)
    student.load_state_dict(sd["state_dict"])
    d = attach_distillation(student, {"teacher": str(ckpt), "alpha": 0.0})
    assert d.projector is None
    student.eval()
    x = torch.rand(2, 1, 96, 96)
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, {}, None)
    assert set(terms) == {"heatmap"}
    assert terms["heatmap"].item() == pytest.approx(0.0, abs=1e-12)


def test_heatmap_term_respects_node_weights(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    d = attach_distillation(student, {"teacher": str(ckpt), "alpha": 0.0})
    x = torch.rand(2, 1, 96, 96)
    out, bb = student.model(x, return_backbone_outputs=True)
    t = d.teacher(x)[HEAD][:, [1, 0]]
    s = out[HEAD][:, [0, 2]]
    # Node "A" (student channel 2) is unlabeled in sample 0.
    w = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    masked = d.loss_terms(x, out, bb, {}, w)["heatmap"]
    per = ((s - t) ** 2).mean(dim=(2, 3))  # (B, shared)
    expected = (per[0, 0] + per[1, 0] + per[1, 1]) / 3
    torch.testing.assert_close(masked, expected)
    d.mask_unlabeled_nodes = False
    torch.testing.assert_close(d.loss_terms(x, out, bb, {}, w)["heatmap"], per.mean())
    # Through the training step, from the batch's `node_weights`.
    d.mask_unlabeled_nodes = True
    student.training_step(_batch(3, node_weights=w[:, None, :]), 0)


def test_teacher_input_scale_and_teacher_image(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt)
    d = attach_distillation(student, {"teacher": str(ckpt), "teacher_input_scale": 1.5})
    x = torch.rand(2, 1, 96, 96)
    xt = d.teacher_input(x, {})
    assert xt.shape[-2:] == (144, 144)  # 96 * 1.5, a multiple of max_stride 8
    d.teacher_input_scale = 1.4
    assert d.teacher_input(x, {}).shape[-2:] == (136, 136)  # rounded to stride
    # A dual-resolution crop in the batch wins over resampling.
    image = torch.full((2, 1, 1, 128, 128), 255, dtype=torch.uint8)
    xt = d.teacher_input(x, {TEACHER_IMAGE_KEY: image})
    assert xt.shape == (2, 1, 128, 128) and xt.max() == 1.0
    # Outputs on the teacher's bigger grid are resized back to the student's.
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, {}, None)
    assert terms["heatmap"].ndim == 0 and terms["feat"].ndim == 0


def test_teacher_crop_size_uses_the_dual_resolution_crop(
    minimal_instance_centered_instance_ckpt,
):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt)
    d = attach_distillation(
        student, {"teacher": str(ckpt), "teacher_crop_size": [144, 136]}, 96
    )
    assert d.teacher_crop_size == (144, 136) and d.teacher_input_scale == 1.0
    x = torch.rand(2, 1, 96, 96)
    image = torch.full((2, 1, 1, 144, 136), 51, dtype=torch.uint8)
    xt = d.teacher_input(x, {TEACHER_IMAGE_KEY: image})
    assert xt.shape == (2, 1, 144, 136)
    assert torch.allclose(xt, torch.full_like(xt, 0.2))
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, {TEACHER_IMAGE_KEY: image}, None)
    assert terms["heatmap"].ndim == 0 and terms["feat"].ndim == 0
    # Never a silent fallback to the student's crop at the wrong resolution.
    with pytest.raises(ValueError, match="no `teacher_image`"):
        d.teacher_input(x, {})
    with pytest.raises(ValueError, match="not distillation.teacher_crop_size"):
        d.teacher_input(x, {TEACHER_IMAGE_KEY: image[..., :128, :128]})
    # A raw config that skipped validation cannot combine the two either.
    with pytest.raises(ValueError, match="not both"):
        attach_distillation(
            _student(ckpt),
            {
                "teacher": str(ckpt),
                "teacher_crop_size": [144, 136],
                "teacher_input_scale": 1.5,
            },
        )
    # The teacher crop must fit the teacher's stride.
    with pytest.raises(ValueError, match="multiple of the teacher's max_stride 8"):
        attach_distillation(
            _student(ckpt), {"teacher": str(ckpt), "teacher_crop_size": 140}
        )


def test_decay_schedule(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    d = attach_distillation(_student(ckpt), {"teacher": str(ckpt)})
    assert d.decay == "linear"
    assert d.weight(0, 100) == 1.0
    assert d.weight(25, 100) == pytest.approx(0.75)
    assert d.weight(150, 100) == 0.0
    assert d.weight(10, None) == 1.0  # no trainer: no schedule
    d.decay = "none"
    assert d.weight(50, 100) == 1.0


def test_unsupported_model_type(minimal_instance_centroid_ckpt):
    cfg = OmegaConf.load(Path(minimal_instance_centroid_ckpt) / "training_config.yaml")
    model = LightningModel.get_lightning_model_from_config(cfg)
    with pytest.raises(ValueError, match="Distillation supports"):
        attach_distillation(model, {"teacher": str(minimal_instance_centroid_ckpt)})


# -------------------------------------------------------------- checkpoints


def test_checkpoint_strips_projector_and_resume_restores(
    minimal_instance_centered_instance_ckpt,
):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt)
    d = attach_distillation(student, {"teacher": str(ckpt)})
    with torch.no_grad():
        d.projector.weight.fill_(0.25)
    checkpoint = {"state_dict": student.state_dict()}
    student.on_save_checkpoint(checkpoint)
    assert not any(k.startswith("distiller.") for k in checkpoint["state_dict"])
    saved = checkpoint[CHECKPOINT_KEY]["state_dict"]
    assert torch.all(saved["distiller.projector.weight"] == 0.25)
    # A plain model loads the checkpoint strictly.
    plain = _student(ckpt)
    plain.on_load_checkpoint(checkpoint)
    plain.load_state_dict(checkpoint["state_dict"], strict=True)

    # Resuming with distillation puts the trained projector back.
    resumed = _student(ckpt, seed=1)
    attach_distillation(resumed, {"teacher": str(ckpt)})
    ck = {
        "state_dict": dict(checkpoint["state_dict"]),
        **{CHECKPOINT_KEY: checkpoint[CHECKPOINT_KEY]},
    }
    resumed.on_load_checkpoint(ck)
    resumed.load_state_dict(ck["state_dict"], strict=True)
    assert torch.all(resumed.distiller.projector.weight == 0.25)

    # Starting distillation from a plain checkpoint keeps the fresh projector.
    fresh = _student(ckpt, seed=2)
    attach_distillation(fresh, {"teacher": str(ckpt)})
    w0 = fresh.distiller.projector.weight.clone()
    ck = {"state_dict": plain.state_dict()}
    fresh.on_load_checkpoint(ck)
    fresh.load_state_dict(ck["state_dict"], strict=True)
    assert torch.equal(fresh.distiller.projector.weight, w0)


# ------------------------------------------------------------------ stage 2


def test_stage2_head_self_distillation(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    student = LightningModel.get_lightning_model_from_config(_ci_config(ckpt))
    x = torch.rand(2, 1, 96, 96)
    sd = torch.load(ckpt / "best.ckpt", map_location="cpu", weights_only=False)
    student.load_state_dict(sd["state_dict"])
    student.eval()
    with torch.no_grad():
        before = student.model(x)[HEAD]

    d = attach_distillation(student, {"stage": 2, "teacher": str(ckpt)})
    assert d.stage == 2 and d.shared_features and d.frozen_backbone
    assert d.supervised_weight == 0.0 and d.projector is None
    assert d.decay == "none"  # the KD term is the whole loss
    trainable = [n for n, p in student.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("model.head_layers.") for n in trainable)
    # The head was re-initialized; the teacher keeps the old head.
    student.eval()
    with torch.no_grad():
        out, bb = student.model(x, return_backbone_outputs=True)
    assert not torch.allclose(out[HEAD], before)
    terms = d.loss_terms(x, out, bb, {}, None)
    torch.testing.assert_close(terms["heatmap"], F.mse_loss(out[HEAD], before))
    # The frozen backbone stays in eval mode through `.train()`.
    student.train()
    assert student.model.head_layers.training
    assert not any(m.training for m in student.model.backbone.modules())
    # Loss = gamma * heatmap (no supervised loss by default).
    batch = _batch(2)
    total = student.training_step(batch, 0)
    out = student.model(torch.squeeze(batch["instance_image"], dim=1))
    t = student.distiller.teacher.forward_heads(
        student.model(torch.squeeze(batch["instance_image"], 1), True)[1]
    )
    torch.testing.assert_close(total, F.mse_loss(out[HEAD], t[HEAD]))


def test_stage2_trainable_backbone_runs_full_teacher(
    minimal_instance_centered_instance_ckpt,
):
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, filters=None)
    d = attach_distillation(
        student,
        {
            "stage": 2,
            "trainable": ["head", "backbone.decoders.*"],
            "supervised_weight": 0.5,
        },
    )
    assert not d.shared_features and not d.frozen_backbone
    assert d.supervised_weight == 0.5
    names = [n for n, p in student.named_parameters() if p.requires_grad]
    assert any(n.startswith("model.backbone.decoders.") for n in names)
    assert not any(n.startswith("model.backbone.encoders.") for n in names)
    batch = _batch(2)
    loss = student.training_step(batch, 0)
    loss.backward()
    with pytest.raises(ValueError, match="match no parameter"):
        attach_distillation(_student(ckpt), {"stage": 2, "trainable": ["nothing.*"]})


def test_stage2_teacher_must_match(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    with pytest.raises(ValueError, match="does not match the student"):
        attach_distillation(
            _student(ckpt, filters=8), {"stage": 2, "teacher": str(ckpt)}
        )


# ------------------------------------------------------------------ ViT path


@requires_transformers
def test_vit_last_tap_is_the_distilled_feature():
    """A plain ViT exposes its last tapped token map; the projector maps it."""
    from sleap_nn.architectures.model import Model

    pretrained = dict(
        source="hf",
        model_name="facebook/dinov2-with-registers-small",
        weights=False,
        mode="decoder",
        in_channels=3,
        output_stride=4,
        max_stride=32,
        vit_decoder="classic",
    )
    head = OmegaConf.create(
        {"confmaps": {"part_names": ["a", "b"], "sigma": 2.0, "output_stride": 4}}
    )
    model = Model(
        backbone_type="pretrained",
        backbone_config=OmegaConf.create(pretrained),
        head_configs=head,
        model_type="centered_instance",
    ).eval()
    _, bb = model(torch.rand(1, 3, 64, 64), return_backbone_outputs=True)
    assert bb["last_tap"].shape == (1, 384, 4, 4)
    assert bb["last_tap"] is bb["middle_output"]  # direct decoder: same map


# ---------------------------------------------------------------- end to end


def _e2e_config(config, tmp_path, ckpt):
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_size = 96
    cfg.model_config.head_configs.centered_instance = OmegaConf.create(
        OmegaConf.to_container(
            _ci_config(ckpt).model_config.head_configs.centered_instance
        )
    )
    cfg.model_config.head_configs.single_instance = None
    cfg.model_config.backbone_config.unet.filters = 8
    cfg.model_config.backbone_config.unet.max_stride = 8
    cfg.model_config.backbone_config.unet.output_stride = 2
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.min_train_steps_per_epoch = 2
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "kd"
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.distillation = {"teacher": str(ckpt), "alpha": 0.5}
    return cfg


def _warp_teacher_crop_config(config, tmp_path, ckpt):
    """`_e2e_config` on the warp crop path, the teacher on its own [96, 72] crop."""
    cfg = _e2e_config(config, tmp_path, ckpt)
    pre = cfg.data_config.preprocessing
    pre.crop_mode = "bbox"
    pre.crop_pipeline = "warp"
    pre.crop_size = [64, 48]
    pre.gpu_confmaps = True
    head = cfg.model_config.head_configs.centered_instance.confmaps
    head.anchor_part = None
    head.centroid_method = "bbox_center"
    cfg.trainer_config.distillation = {
        "teacher": str(ckpt),
        "alpha": 0.5,
        "teacher_crop_size": [96, 72],
    }
    return cfg


def _spy_on_teacher_input(monkeypatch):
    """Per distilled step: the student's input size and the teacher crops' shape."""
    seen = []
    teacher_input = Distiller.teacher_input

    def spy(self, x, batch):
        seen.append((tuple(x.shape[-2:]), tuple(batch[TEACHER_IMAGE_KEY].shape)))
        return teacher_input(self, x, batch)

    monkeypatch.setattr(Distiller, "teacher_input", spy)
    return seen


def test_model_trainer_trains_with_distillation(
    config, tmp_path, minimal_instance_centered_instance_ckpt
):
    """`trainer_config.distillation` alone drives a run; checkpoints stay plain."""
    from sleap_nn.training.model_trainer import ModelTrainer

    ckpt = minimal_instance_centered_instance_ckpt
    cfg = _e2e_config(config, tmp_path, ckpt)
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    lm = trainer.lightning_model
    assert isinstance(lm.distiller, Distiller)
    metrics = trainer.trainer.callback_metrics
    assert {"train/distill_heatmap", "train/distill_feat"} <= set(metrics)
    best = torch.load(
        tmp_path / "kd" / "best.ckpt", map_location="cpu", weights_only=False
    )
    assert not any(k.startswith("distiller.") for k in best["state_dict"])
    assert CHECKPOINT_KEY in best
    # The run's checkpoint loads into a plain model.
    plain = LightningModel.get_lightning_model_from_config(_ci_config(tmp_path / "kd"))
    plain.load_state_dict(best["state_dict"], strict=True)


def test_model_trainer_warp_dual_resolution_teacher(
    config, tmp_path, minimal_instance_centered_instance_ckpt, monkeypatch
):
    """A warp run with `teacher_crop_size` feeds the teacher its own crop in every
    training step; validation batches carry none."""
    from sleap_nn.training.model_trainer import ModelTrainer

    ckpt = minimal_instance_centered_instance_ckpt
    cfg = _warp_teacher_crop_config(config, tmp_path, ckpt)
    seen = _spy_on_teacher_input(monkeypatch)
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    assert trainer.lightning_model.distiller.teacher_crop_size == (96, 72)
    assert seen and all(
        xs == (64, 48) and ts[0] > 0 and ts[1:] == (1, 1, 96, 72) for xs, ts in seen
    )
    assert "train/distill_heatmap" in trainer.trainer.callback_metrics
    assert TEACHER_IMAGE_KEY not in trainer.trainer.val_dataloaders.dataset[0]
    # The visualization datasets cut no teacher crops either.
    assert all(ds.teacher_hw is None for ds in trainer._setup_viz_datasets())


def test_dry_run_with_distillation(
    config, tmp_path, minimal_instance_centered_instance_ckpt
):
    """A dry run loads the teacher, takes one distilled training step and writes
    nothing."""
    from tests.utils.dry_run import dry_run

    cfg = _e2e_config(config, tmp_path, minimal_instance_centered_instance_ckpt)
    trainer = dry_run(cfg, tmp_path)
    assert isinstance(trainer.lightning_model.distiller, Distiller)
    metrics = trainer.trainer.callback_metrics
    assert {"train/distill_heatmap", "train/distill_feat"} <= set(metrics)


def test_dry_run_with_teacher_crop_size(
    config, tmp_path, minimal_instance_centered_instance_ckpt, monkeypatch
):
    """With `teacher_crop_size`, the dry run's training batch carries the teacher's
    own crop (the datasets its sample counts come from cut none)."""
    from tests.utils.dry_run import dry_run

    cfg = _warp_teacher_crop_config(
        config, tmp_path, minimal_instance_centered_instance_ckpt
    )
    seen = _spy_on_teacher_input(monkeypatch)
    trainer = dry_run(cfg, tmp_path)
    assert trainer.lightning_model.distiller.teacher_crop_size == (96, 72)
    ((student_hw, teacher_shape),) = seen
    assert student_hw == (64, 48) and teacher_shape[1:] == (1, 1, 96, 72)
    assert "train/distill_heatmap" in trainer.trainer.callback_metrics
    assert trainer.trainer.train_dataloader.dataset.teacher_hw == (96, 72)
    assert trainer.trainer.val_dataloaders.dataset.teacher_hw is None


# ---------------------------------------------------------------------- DDP

_WORKER = Path(__file__).parent / "ddp_distillation_worker.py"


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="gloo DDP smoke test runs on Linux"
)
def test_distillation_under_ddp(tmp_path, minimal_instance_centered_instance_ckpt):
    """2 gloo ranks: each holds its own frozen teacher outside DDP; the student and
    projector stay in sync; the teacher is unchanged."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_", "SLURM"))
    }
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", WANDB_MODE="disabled")
    proc = subprocess.run(
        [
            sys.executable,
            _WORKER.as_posix(),
            tmp_path.as_posix(),
            Path(minimal_instance_centered_instance_ckpt).as_posix(),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r0, r1 = (json.loads((tmp_path / f"rank{k}.json").read_text()) for k in (0, 1))
    assert (r0["rank"], r1["rank"], r0["world_size"]) == (0, 1, 2)
    for r in (r0, r1):
        assert r["strategy_wraps_teacher"] is False
        assert r["teacher_in_ddp_params"] is False
        assert r["teacher_unchanged"] is True
        assert r["teacher_training"] is False
        assert r["steps"] == 4
    # DDP all-reduced the projector's (and the student's) gradients.
    assert r0["projector_sum"] == pytest.approx(r1["projector_sum"], rel=0, abs=0)
    assert r0["student_sum"] == pytest.approx(r1["student_sum"], rel=0, abs=0)
    assert r0["projector_changed"] and r1["projector_changed"]


def test_model_trainer_guards(minimal_instance_centered_instance_ckpt):
    """Stage 2 refuses a freeze schedule, and a resume without its teacher."""
    from types import SimpleNamespace

    from sleap_nn.training.model_trainer import ModelTrainer

    ckpt = minimal_instance_centered_instance_ckpt

    def setup(**trainer_config):
        cfg = OmegaConf.create({"trainer_config": trainer_config})
        host = SimpleNamespace(config=cfg, lightning_model=_student(ckpt))
        ModelTrainer._setup_distillation(host)
        return host.lightning_model

    assert setup(distillation=None).distiller is None
    with pytest.raises(ValueError, match="remove trainer_config.freeze_schedule"):
        setup(distillation={"stage": 2}, freeze_schedule={"targets": ["encoder"]})
    with pytest.raises(ValueError, match="Resuming distillation stage 2"):
        setup(distillation={"stage": 2}, resume_ckpt_path="last.ckpt")
    assert setup(distillation={"teacher": str(ckpt)}).distiller.stage == 1


# ------------------------------------------------------------ node weighting

GROUPS_HALF = {"shared/": 0.5, "*": 0.5}


def test_node_group_weights():
    names = ["shared/a", "shared/b"] + [f"set_a/n{i}" for i in range(8)]
    w = node_group_weights(names, GROUPS_HALF)
    assert w == pytest.approx([2.5, 2.5] + [0.625] * 8)
    assert sum(w[:2]) == pytest.approx(sum(w[2:]))  # half each
    assert sum(w) == pytest.approx(len(names))  # mean 1
    # The longest matching prefix wins; "*" takes the rest.
    w = node_group_weights(
        ["a/x", "a/y", "b/x", "c/x"], {"*": 1.0, "a/": 1.0, "a/x": 1.0, "b/": 1.0}
    )
    # Groups: "*" {c/x}, "a/" {a/y}, "a/x" {a/x}, "b/" {b/x}: one node each.
    assert w == pytest.approx([1.0, 1.0, 1.0, 1.0])
    w = node_group_weights(["a/x", "a/y", "b/x", "c/x"], {"*": 1.0, "a/": 2.0})
    assert w == pytest.approx([4 / 3, 4 / 3, 2 / 3, 2 / 3])  # 2/3 vs 1/3 of it
    # Shares of groups with no distilled node are dropped.
    w = node_group_weights(["a/x", "b/x"], {"a/": 0.2, "z/": 0.6, "*": 0.2})
    assert w == pytest.approx([1.0, 1.0])
    # Shares proportional to the group sizes = every node weighs 1.
    w = node_group_weights(names, {"shared/": 2, "*": 8})
    assert w == pytest.approx([1.0] * 10)
    # Every node must match a group.
    with pytest.raises(ValueError, match="match no node group"):
        node_group_weights(["b/x"], {"a/": 1.0})
    with pytest.raises(ValueError, match="> 0"):
        node_group_weights(["a/x"], {"a/": 0.0})


@pytest.mark.parametrize(
    "groups, match",
    [
        ([{"prefixes": ["a/"], "share": 1.0}], "must map"),
        ("shared/", "must map"),
        ({}, "at least one"),
        ({"a/": -1}, "> 0"),
        ({"a/": 0}, "> 0"),
        ({"a/": float("nan")}, "> 0"),
        ({"a/": "x"}, "node_groups"),
    ],
)
def test_node_groups_validation(groups, match):
    with pytest.raises(ValueError, match=match):
        DistillationConfig(teacher="t", node_groups=groups)


def test_node_groups_config(config):
    cfg = DistillationConfig(teacher="t")
    assert cfg.node_groups is None and cfg.probpose_node_weights is False
    cfg = DistillationConfig(teacher="t", node_groups=GROUPS_HALF)
    assert cfg.node_groups == GROUPS_HALF
    job = config.copy()
    job.trainer_config.distillation = {
        "teacher": "x",
        "mask_unlabeled_nodes": False,
        "node_groups": GROUPS_HALF,
        "probpose_node_weights": True,
    }
    out = verify_training_cfg(job)
    assert OmegaConf.to_container(out.trainer_config.distillation.node_groups) == (
        GROUPS_HALF
    )
    assert out.trainer_config.distillation.probpose_node_weights is True
    job.trainer_config.distillation = {"teacher": "x", "node_groups": {"*": -1.0}}
    with pytest.raises(ValueError, match="> 0"):
        verify_training_cfg(job)


class _FakeTeacher(torch.nn.Module):
    """Returns fixed confmaps and ProbPose logits, whatever the input."""

    def __init__(self, cms, pp):
        super().__init__()
        self.cms, self.pp = cms, pp

    def forward(self, x, return_backbone_outputs=False, **kwargs):
        out = {HEAD: self.cms, "ProbPoseHead": self.pp}
        return out, {"middle_output": torch.zeros(1)}


def _fake_kd(n_nodes=4, b=2, seed=0, **kwargs):
    """A distiller over a fake teacher, the student's outputs and the expectations."""
    g = torch.Generator().manual_seed(seed)
    t_cms = torch.rand(b, n_nodes, 8, 8, generator=g)
    t_pp = torch.randn(b, n_nodes, 3, generator=g)
    s_out = {
        HEAD: torch.rand(b, n_nodes, 8, 8, generator=g),
        "ProbPoseHead": torch.randn(b, n_nodes, 3, generator=g),
    }
    d = Distiller(
        _FakeTeacher(t_cms, t_pp),
        stage=1,
        student_head=HEAD,
        teacher_head=HEAD,
        student_idx=list(range(n_nodes)),
        teacher_idx=list(range(n_nodes)),
        alpha=0.0,
        probpose_kd_weight=1.0,
        **kwargs,
    )
    hm = ((s_out[HEAD] - t_cms) ** 2).mean(dim=(2, 3))  # (B, K)
    pp = ((torch.sigmoid(s_out["ProbPoseHead"]) - torch.sigmoid(t_pp)) ** 2).mean(
        dim=-1
    )
    return d, s_out, hm, pp


def _terms(d, s_out, node_weights):
    return d.loss_terms(torch.zeros(2, 1, 16, 16), s_out, {}, {}, node_weights)


def _wmean(per, w):
    w = w.expand_as(per)
    return (per * w).sum() / w.sum()


# Node 3 is unlabeled in sample 0, node 1 in sample 1.
MASK = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0]])
NAMES = ["shared/a", "shared/b", "set_a/c", "set_a/d"]


def test_probpose_term_default_unweighted():
    """Default: the ProbPose term ignores the mask (as before this option)."""
    d, s_out, hm, pp = _fake_kd()
    terms = _terms(d, s_out, MASK)
    torch.testing.assert_close(terms["heatmap"], _wmean(hm, MASK))
    torch.testing.assert_close(terms["probpose"], pp.mean())


def test_probpose_term_weighted_by_mask():
    d, s_out, hm, pp = _fake_kd(probpose_node_weights=True)
    terms = _terms(d, s_out, MASK)
    torch.testing.assert_close(terms["heatmap"], _wmean(hm, MASK))
    torch.testing.assert_close(terms["probpose"], _wmean(pp, MASK))
    # The unlabeled (sample, node) pairs get no gradient through the term.
    s_pp = s_out["ProbPoseHead"].clone().requires_grad_(True)
    out = dict(s_out, ProbPoseHead=s_pp)
    _terms(d, out, MASK)["probpose"].backward()
    assert s_pp.grad[0, 3].abs().sum() == 0 and s_pp.grad[1, 1].abs().sum() == 0
    assert s_pp.grad[0, 1].abs().sum() > 0
    # Mask off: nothing to follow, every node counts.
    d.mask_unlabeled_nodes = False
    terms = _terms(d, s_out, MASK)
    torch.testing.assert_close(terms["heatmap"], hm.mean())
    torch.testing.assert_close(terms["probpose"], pp.mean())
    # Without node_weights in the batch.
    d.mask_unlabeled_nodes = True
    torch.testing.assert_close(_terms(d, s_out, None)["probpose"], pp.mean())


@pytest.mark.parametrize("probpose_node_weights", [False, True])
@pytest.mark.parametrize("mask_on", [False, True])
def test_group_weights_with_and_without_mask(mask_on, probpose_node_weights):
    gw = torch.tensor(node_group_weights(NAMES, GROUPS_HALF))
    assert gw.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])  # 2 + 2 nodes
    # 1 shared node and 3 others: the shared node carries half on its own.
    names = ["shared/a", "set_a/b", "set_a/c", "set_b/d"]
    gw = torch.tensor(node_group_weights(names, GROUPS_HALF))
    assert gw.tolist() == pytest.approx([2.0, 2 / 3, 2 / 3, 2 / 3])
    d, s_out, hm, pp = _fake_kd(
        mask_unlabeled_nodes=mask_on,
        node_group_weights=gw.tolist(),
        probpose_node_weights=probpose_node_weights,
    )
    terms = _terms(d, s_out, MASK)
    hm_w = MASK * gw if mask_on else gw
    pp_w = MASK * gw if (mask_on and probpose_node_weights) else gw
    torch.testing.assert_close(terms["heatmap"], _wmean(hm, hm_w))
    torch.testing.assert_close(terms["probpose"], _wmean(pp, pp_w))
    if not mask_on:
        # Every channel distilled: the shared node gets half of each term.
        share = (hm[:, 0] * gw[0]).sum() / (hm * gw).sum()
        torch.testing.assert_close(
            share, hm[:, 0].sum() / (hm[:, 0].sum() + hm[:, 1:].sum() / 3)
        )


def test_group_weights_with_kept_indices():
    """``canonical_node_indices`` keeps nodes in the mask; group weights still apply."""
    gw = node_group_weights(NAMES, {"shared/": 3, "*": 1})
    d, s_out, hm, pp = _fake_kd(node_group_weights=gw, canonical_node_indices=[1])
    kept = MASK.clone()
    kept[:, 1] = 1.0
    w = kept * torch.tensor(gw)
    torch.testing.assert_close(_terms(d, s_out, MASK)["heatmap"], _wmean(hm, w))


def test_group_weights_follow_device_and_dtype():
    d, *_ = _fake_kd(node_group_weights=[1.0, 1.0, 1.0, 1.0])
    d.to(torch.float64)
    assert d.node_group_weights.dtype == torch.float64
    assert "node_group_weights" not in "".join(d.state_dict())
    with pytest.raises(ValueError, match="4 distilled nodes"):
        _fake_kd(node_group_weights=[1.0, 1.0])


def _release_terms(d, x, out, bb, batch, node_weights):
    """The heatmap / feature / ProbPose terms as computed before ``node_groups``."""
    t_out, t_feat = d.run_teacher(x, batch, bb)
    t_cms = t_out[d.teacher_head][:, d.teacher_idx].float()
    s_cms = out[d.student_head][:, d.student_idx]
    w = None
    if d.mask_unlabeled_nodes and node_weights is not None:
        w = node_weights[:, d.student_idx]
    terms = {"heatmap": compute_weighted_mse_loss(s_cms.float(), t_cms, w)}
    if d.projector is not None:
        terms["feat"] = F.mse_loss(d.projector(bb["middle_output"]).float(), t_feat)
    if "ProbPoseHead" in out and "ProbPoseHead" in t_out:
        terms["probpose"] = F.mse_loss(
            torch.sigmoid(out["ProbPoseHead"][:, d.student_idx].float()),
            torch.sigmoid(t_out["ProbPoseHead"][:, d.teacher_idx].float()),
        )
    return terms


@pytest.mark.parametrize("mask", [True, False])
def test_default_loss_is_bit_identical(minimal_instance_centered_instance_ckpt, mask):
    """Without the new options the loss on a fixed batch is exactly as before."""
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    d = attach_distillation(
        student, {"teacher": str(ckpt), "alpha": 0.5, "mask_unlabeled_nodes": mask}
    )
    assert d.node_group_weights is None and d.probpose_node_weights is False
    w = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    batch = _batch(3, node_weights=w[:, None, :])
    x = torch.squeeze(batch["instance_image"], dim=1)
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, batch, w)
    ref = _release_terms(d, x, out, bb, batch, w)
    assert set(terms) == set(ref)
    for k in ref:
        assert torch.equal(terms[k], ref[k]), k
    # And the ProbPose term, on fixed outputs.
    fd, s_out, _, _ = _fake_kd(mask_unlabeled_nodes=mask)
    xs = torch.zeros(2, 1, 16, 16)
    new = fd.loss_terms(xs, s_out, {}, {}, MASK)
    ref = _release_terms(fd, xs, s_out, {}, {}, MASK)
    for k in ("heatmap", "probpose"):
        assert torch.equal(new[k], ref[k]), k


def test_attach_node_groups(minimal_instance_centered_instance_ckpt):
    ckpt = minimal_instance_centered_instance_ckpt
    groups = {"A": 0.5, "*": 0.5}
    student = _student(ckpt, part_names=["B", "C", "A"])
    d = attach_distillation(
        student,
        {
            "teacher": str(ckpt),
            "alpha": 0.0,
            "node_groups": groups,
            "probpose_node_weights": True,
        },
    )
    # Distilled (shared) student nodes: B (channel 0) and A (channel 2).
    assert d.node_group_weights.tolist() == pytest.approx([1.0, 1.0])
    assert d.probpose_node_weights is True
    student = _student(ckpt, part_names=["B", "C", "A"])
    d2 = attach_distillation(
        student, OmegaConf.create({"stage": 2, "node_groups": groups})
    )
    # Stage 2 distills all three student nodes: A half, B and C a quarter each.
    assert d2.node_group_weights.tolist() == pytest.approx([0.75, 0.75, 1.5])


def test_supervised_loss_keeps_node_mask(minimal_instance_centered_instance_ckpt):
    """The student's own loss masks unlabeled nodes whatever the distiller does."""
    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    d = attach_distillation(
        student,
        {
            "teacher": str(ckpt),
            "alpha": 0.0,
            "decay": "none",
            "mask_unlabeled_nodes": False,
            "node_groups": GROUPS_HALF,
        },
    )
    w = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    batch = _batch(3, node_weights=w[:, None, :])
    student.log = lambda *a, **k: None
    supervised = _supervised(student, batch)
    x = torch.squeeze(batch["instance_image"], dim=1)
    y = torch.squeeze(batch["confidence_maps"], dim=1)
    out = student.model(x)
    torch.testing.assert_close(supervised, compute_weighted_mse_loss(out[HEAD], y, w))
    out, bb = student.model(x, return_backbone_outputs=True)
    terms = d.loss_terms(x, out, bb, batch, w)
    total = student.training_step(batch, 0)
    torch.testing.assert_close(total, supervised + terms["heatmap"])
    # The batch's node weights are untouched by the distiller.
    assert torch.equal(batch["node_weights"][:, 0], w)


def test_warns_when_only_the_student_is_view_factored(
    minimal_instance_centered_instance_ckpt,
):
    from loguru import logger

    ckpt = minimal_instance_centered_instance_ckpt
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        student = _student(ckpt, part_names=["B", "C", "A"])
        attach_distillation(student, {"teacher": str(ckpt), "alpha": 0.0})
        assert not any("chirality_view_factored" in m for m in messages)
        student.model.chirality_view_factored = True
        attach_distillation(student, {"teacher": str(ckpt), "alpha": 0.0})
    finally:
        logger.remove(sink)
    assert any("chirality_view_factored" in m for m in messages)


def test_data_group_weights_do_not_reach_the_distiller(
    minimal_instance_centered_instance_ckpt,
):
    """With both group options and the mask on, the distillation terms are weighted
    by the labeled mask times ``distillation.node_groups`` only."""
    from sleap_nn.data.node_weights import NodeGroupWeighting

    ckpt = minimal_instance_centered_instance_ckpt
    student = _student(ckpt, part_names=["B", "C", "A"])
    # data_config.node_group_weights: B x4, the rest x1 (supervised loss only).
    student.node_group_weighting = NodeGroupWeighting(
        ["B", "C", "A"], {"B": 4.0, "*": 1.0}, "fixed"
    )
    d = attach_distillation(
        student,
        {
            "teacher": str(ckpt),
            "alpha": 0.0,
            "decay": "none",
            "node_groups": {"A": 0.75, "*": 0.25},
        },
    )
    # Distilled student nodes: B (channel 0), A (channel 2): A 1.5, B 0.5.
    gw = torch.tensor([0.5, 1.5])
    assert d.node_group_weights.tolist() == pytest.approx(gw.tolist())
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    batch = _batch(3, node_weights=mask[:, None, :])
    seen = {}
    orig = d.loss_terms

    def spy(*args, **kwargs):
        seen["node_weights"] = args[4]
        seen["terms"] = orig(*args, **kwargs)
        return seen["terms"]

    d.loss_terms = spy
    student.log = lambda *a, **k: None
    total = student.training_step(batch, 0)
    # The distiller got the plain mask, not the data group weights.
    assert torch.equal(seen["node_weights"], mask)
    x = torch.squeeze(batch["instance_image"], dim=1)
    out = student.model(x)
    t = d.teacher(x)[HEAD][:, [1, 0]]
    per = ((out[HEAD][:, [0, 2]] - t) ** 2).mean(dim=(2, 3))
    w = mask[:, [0, 2]] * gw
    expected = (per * w).sum() / w.sum()
    torch.testing.assert_close(seen["terms"]["heatmap"], expected)
    # The supervised loss still carries the data group weights.
    y = torch.squeeze(batch["confidence_maps"], dim=1)
    sup_w = mask * torch.tensor([4.0, 1.0, 1.0])
    supervised = compute_weighted_mse_loss(out[HEAD], y, sup_w)
    torch.testing.assert_close(total, supervised + expected)
