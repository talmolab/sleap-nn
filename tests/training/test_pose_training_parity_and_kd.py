"""Tests for pose training parity features and multi-head dual-resolution KD.

Covers:
1. Training-only ``DatasetResidualHead`` (forward, L2 penalty, gradient flow,
   ``bake_to_conv``, ``slice_nodes``, auto-sizing from ``train_labels_path``,
   checkpoint save/load, and safetensors stripping).
2. ``ImCorr`` Smooth-L1 loss + ``ChiralityHead`` BCE loss + view-factored
   target swapping in ``TopDownCenteredInstanceLightningModule.training_step``
   and ``validation_step``.
3. ``DiagonalFisherBlockSplit`` EMA updates, loss computation, gradient flow,
   standalone activation without ``keypoint_chains``, and default-off
   invariance.
4. Active multi-head dual-resolution Pose KD extensions (``min_weight`` floor
   with cosine/linear decay, dual-resolution ``teacher_crop_size``, prompt
   forwarding, ``chirality_prior="negative"`` teacher alignment, Gram KD,
   ProbPose KD, EOKS KD, Chirality KD, and default-off invariance).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

transformers = pytest.importorskip("transformers")

from sleap_nn.architectures.heads import DatasetResidualHead  # noqa: E402
from sleap_nn.checkpoints import (  # noqa: E402
    prepare_state_dict_for_safetensors,
    save_safetensors,
)
from sleap_nn.config.trainer_config import (  # noqa: E402
    ChainLossesConfig,
    DistillationConfig,
    TrainerConfig,
)
from sleap_nn.config.training_job_config import verify_training_cfg  # noqa: E402
from sleap_nn.data.topdown_warp import TEACHER_IMAGE_KEY, render_confmaps  # noqa: E402
from sleap_nn.training.chain_losses import (  # noqa: E402
    ChainLossSuite,
    DiagonalFisherBlockSplit,
)
from sleap_nn.training.distillation import (  # noqa: E402
    Distiller,
    attach_distillation,
    distillation_csv_log_keys,
)
from sleap_nn.training.lightning_modules import LightningModel  # noqa: E402
from sleap_nn.training.losses import compute_imcorr_loss  # noqa: E402

PARTS = ["n_front", "n_left", "n_right", "n_back"]
CROP = 64


def _clip_dir(tmp_path, name: str = "clip", num_layers: int = 2, hidden_size: int = 32):
    cfg = transformers.CLIPVisionConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        intermediate_size=hidden_size * 2,
        patch_size=16,
        image_size=224,
    )
    path = tmp_path / name
    cfg.save_pretrained(path)
    return path.as_posix()


def _make_pose_cfg(
    base_config,
    model_dir: str,
    *,
    crop_size=CROP,
    decoder_channels: int = 16,
    train_labels_path=None,
    dataset_residual_rank: int = 0,
    dataset_residual_l2: float = 0.0,
    imcorr: bool = False,
    chirality: bool = False,
    view_factored: bool = False,
    probpose: bool = False,
    eoks: bool = False,
    prompt_channels: int = 0,
    fisher_split: bool = False,
    fisher_weight: float = 0.001,
):
    cfg = base_config.copy()
    cfg.data_config.preprocessing.crop_size = crop_size
    cfg.data_config.preprocessing.ensure_rgb = True
    if train_labels_path is not None:
        cfg.data_config.train_labels_path = train_labels_path
    if prompt_channels > 0:
        cfg.data_config.preprocessing.crop_mode = "bbox"
        cfg.data_config.preprocessing.crop_pipeline = "warp"
        cfg.data_config.preprocessing.prompt_mode = "keypoints"
        cfg.data_config.preprocessing.prompt_nodes = list(PARTS)
    cfg.model_config.backbone_config.unet = None
    pretrained = {
        "model_name": model_dir,
        "weights": False,
        "in_channels": 3,
        "mode": "decoder",
        "vit_decoder": "classic",
        "vit_decoder_channels": decoder_channels,
        "vit_decoder_norm": "batch",
        "vit_detail_skip": bool(imcorr),
        "vit_detail_skip_channels": 16,
        "vit_detail_skip_norm": "batch",
        "output_stride": 4,
        "max_stride": 32,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.25, 0.25, 0.25],
        "prompt_channels": prompt_channels,
    }
    cfg.model_config.backbone_config.pretrained = pretrained
    cm = cfg.model_config.head_configs.centered_instance.confmaps
    cm.part_names = list(PARTS)
    cm.output_stride = 4
    cm.sigma = 2.0
    cm.probpose_head = probpose
    cm.probpose_eoks_head = eoks
    cm.imcorr_head = imcorr
    cm.imcorr_loss_weight = 0.05
    cm.chirality_head = chirality
    cm.chirality_view_factored = view_factored
    cm.chirality_loss_weight = 0.02
    if chirality:
        cm.chirality_anterior_node = "n_front"
        cm.chirality_posterior_node = "n_back"
        cm.chirality_bilateral_pairs = [["n_left", "n_right"]]
    cfg.trainer_config.dataset_residual_rank = dataset_residual_rank
    cfg.trainer_config.dataset_residual_l2 = dataset_residual_l2
    if fisher_split:
        cfg.trainer_config.chain_losses = {
            "fisher_split_enabled": True,
            "fisher_split_weight": fisher_weight,
            "fisher_split_blocks": 2,
            "fisher_split_ema": 0.9,
        }
    return verify_training_cfg(cfg)


def _handed_keypoints(crop_hw=(CROP, CROP)):
    """Build a 2-sample batch: sample 0 negative-handed, sample 1 positive-handed."""
    H, W = crop_hw
    cx, cy = W * 0.5, H * 0.5
    # u = p_front - p_back = (0, -20) pointing up (-y).
    # Sample 0: p_left - p_right = (-16, 0) => u x v = 0*0 - (-20)*(-16) = -320 < 0.
    s0 = [
        [cx, cy - 10.0],  # n_front
        [cx - 8.0, cy],  # n_left
        [cx + 8.0, cy],  # n_right
        [cx, cy + 10.0],  # n_back
    ]
    # Sample 1: p_left - p_right = (+16, 0) => u x v = 0*0 - (-20)*(+16) = +320 > 0.
    s1 = [
        [cx, cy - 10.0],  # n_front
        [cx + 8.0, cy],  # n_left
        [cx - 8.0, cy],  # n_right
        [cx, cy + 10.0],  # n_back
    ]
    return torch.tensor([[s0], [s1]], dtype=torch.float32)  # (2, 1, 4, 2)


# ---------------------------------------------------------------------------
# 1. DatasetResidualHead
# ---------------------------------------------------------------------------


def test_dataset_residual_head_math_l2_slice_and_bake():
    head = DatasetResidualHead(in_channels=16, num_nodes=4, num_datasets=3, rank=6)
    feat = torch.randn(2, 16, 8, 8, requires_grad=True)

    # Zero-initialized: exact zero output at init and when dataset_id is None.
    assert torch.equal(head(feat, None), torch.zeros(2, 4, 8, 8))
    did = torch.tensor([0, 2], dtype=torch.long)
    assert torch.equal(head(feat, did), torch.zeros(2, 4, 8, 8))

    # Populate weights and verify non-zero per-dataset residuals + OOB masking.
    with torch.no_grad():
        head.dataset_weight.normal_(std=0.2)
        head.dataset_bias.normal_(std=0.1)

    out = head(feat, torch.tensor([1, 99], dtype=torch.long))
    assert out[0].abs().sum() > 0
    assert torch.equal(out[1], torch.zeros(4, 8, 8))

    # Algebraic bake_to_conv parity with canonical conv + residual.
    canonical = nn.Conv2d(16, 4, kernel_size=1, bias=True)
    baked = head.bake_to_conv(canonical, dataset_id=1)
    with torch.no_grad():
        expected = canonical(feat[:1]) + head(feat[:1], torch.tensor([1]))
        torch.testing.assert_close(baked(feat[:1]), expected, atol=1e-5, rtol=1e-5)

    # L2 loss + gradients flow to proj, dataset_weight, dataset_bias, and feat.
    loss = out.pow(2).mean() + 0.01 * head.residual_l2_loss()
    loss.backward()
    assert torch.isfinite(loss)
    assert feat.grad is not None and feat.grad.abs().sum() > 0
    assert head.proj.weight.grad is not None and head.proj.weight.grad.abs().sum() > 0
    assert head.dataset_weight.grad is not None
    assert head.dataset_bias.grad is not None

    # slice_nodes restricts node dimension in-place identically.
    sub_idx = [3, 1]
    with torch.no_grad():
        ref = head(feat.detach(), torch.tensor([0, 2]))[:, sub_idx]
    head.slice_nodes(sub_idx)
    assert head.num_nodes == 2
    with torch.no_grad():
        sliced = head(feat.detach(), torch.tensor([0, 2]))
    torch.testing.assert_close(sliced, ref)


def test_dataset_residual_head_autosize_training_and_safetensors_strip(
    tmp_path, config
):
    model_dir = _clip_dir(tmp_path)
    cfg = _make_pose_cfg(
        config,
        model_dir,
        train_labels_path=["a.slp", "b.slp", "c.slp"],
        dataset_residual_rank=6,
        dataset_residual_l2=0.01,
    )
    module = LightningModel.get_lightning_model_from_config(cfg).train()
    assert module.dataset_residual_head is not None
    assert module.dataset_residual_head.num_datasets == 3
    assert module.dataset_residual_head.rank == 6
    assert not hasattr(module.model, "dataset_residual_head")

    # Single-step training with labels_idx logs L2 and trains residual head.
    kpts = _handed_keypoints()
    batch = {
        "instance_image": torch.randint(
            0, 255, (2, 1, 3, CROP, CROP), dtype=torch.uint8
        ),
        "instance": kpts,
        "confidence_maps": render_confmaps(kpts, CROP, 2.0, 4).unsqueeze(1),
        "node_weights": torch.ones(2, 1, 4),
        "labels_idx": torch.tensor([0, 2], dtype=torch.long),
    }
    logged = {}
    module.log = lambda k, v, **kw: logged.__setitem__(k, v)
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss)
    assert "train/dataset_residual_l2" in logged
    loss.backward()
    for name, p in module.dataset_residual_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # Stripped cleanly on safetensors export.
    raw_sd = module.state_dict()
    assert any(k.startswith("dataset_residual_head.") for k in raw_sd)
    cleaned = prepare_state_dict_for_safetensors(raw_sd)
    assert not any("dataset_residual_head" in k for k in cleaned)
    st_path = save_safetensors(tmp_path / "model.safetensors", raw_sd)
    assert st_path.is_file()

    # Checkpoint save pops dataset_residual_head out of state_dict; resume restores it.
    with torch.no_grad():
        module.dataset_residual_head.dataset_bias.fill_(0.25)
    ckpt = {"state_dict": {k: v.clone() for k, v in module.state_dict().items()}}
    module.on_save_checkpoint(ckpt)
    assert not any("dataset_residual_head" in k for k in ckpt["state_dict"])
    assert "dataset_residual_head" in ckpt

    resumed = LightningModel.get_lightning_model_from_config(cfg)
    resumed.on_load_checkpoint(ckpt)
    resumed.load_state_dict(ckpt["state_dict"], strict=True)
    assert torch.allclose(
        resumed.dataset_residual_head.dataset_bias,
        torch.full((3, 4), 0.25),
    )

    # Inference / disabled config loads checkpoint strictly with zero residual keys.
    cfg_off = _make_pose_cfg(config, model_dir)
    plain = LightningModel.get_lightning_model_from_config(cfg_off)
    assert plain.dataset_residual_head is None
    ckpt_plain = {"state_dict": {k: v.clone() for k, v in module.state_dict().items()}}
    plain.on_load_checkpoint(ckpt_plain)
    plain.load_state_dict(ckpt_plain["state_dict"], strict=True)


# ---------------------------------------------------------------------------
# 2. ImCorr Smooth-L1 + ChiralityHead BCE + View-Factored Target Swap
# ---------------------------------------------------------------------------


def test_imcorr_loss_and_chirality_view_factored_training(tmp_path, config):
    # Direct compute_imcorr_loss check (normal + empty degenerate DDP safety).
    pred = torch.tensor(
        [[[10.0, 12.0], [20.0, 22.0]]], dtype=torch.float32, requires_grad=True
    )
    gt = torch.tensor([[[11.0, 12.0], [float("nan"), float("nan")]]])
    loss_ic, m_ic = compute_imcorr_loss(pred, gt, None, (64, 64))
    assert torch.isfinite(loss_ic) and loss_ic.item() > 0
    assert m_ic["imcorr_px_err"].item() == pytest.approx(1.0, abs=1e-5)
    loss_ic.backward()
    assert pred.grad is not None and pred.grad[0, 0].abs().sum() > 0

    pred2 = torch.randn(1, 2, 2, requires_grad=True)
    loss_empty, _ = compute_imcorr_loss(
        pred2, torch.full((1, 2, 2), float("nan")), None, (64, 64)
    )
    assert loss_empty.item() == 0.0
    loss_empty.backward()
    assert pred2.grad is not None  # DDP-safe zero grad

    # Full training + validation step with ImCorr + Chirality + View-Factored swap.
    model_dir = _clip_dir(tmp_path)
    cfg = _make_pose_cfg(
        config,
        model_dir,
        imcorr=True,
        chirality=True,
        view_factored=True,
        probpose=True,
        eoks=True,
    )
    module = LightningModel.get_lightning_model_from_config(cfg).train()
    kpts = _handed_keypoints()  # sample 0 negative, sample 1 positive
    y_raw = render_confmaps(kpts, CROP, 2.0, 4)
    nw_raw = torch.tensor([[[1.0, 0.8, 0.2, 1.0]], [[1.0, 0.9, 0.1, 1.0]]])
    pp_targets = torch.tensor(
        [
            [[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 1, 0]],
            [[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 1, 0]],
        ],
        dtype=torch.float32,
    )
    pp_mask = torch.tensor([[1.0, 0.8, 0.2, 1.0], [1.0, 0.9, 0.1, 1.0]])
    batch = {
        "instance_image": torch.randint(
            0, 255, (2, 1, 3, CROP, CROP), dtype=torch.uint8
        ),
        "instance": kpts,
        "confidence_maps": y_raw.unsqueeze(1),
        "node_weights": nw_raw,
        "probpose_targets": pp_targets,
        "probpose_mask": pp_mask,
    }

    # Verify view-factored target swap algebraically on sample 1 (positive) only.
    ch_signed = torch.tensor([-1.0, 1.0])
    y_sw, b_sw = module._apply_view_factored_targets(
        y_raw, batch, ch_signed, torch.device("cpu")
    )
    # Sample 0 unchanged
    assert torch.equal(y_sw[0], y_raw[0])
    assert torch.equal(b_sw["instance"][0], kpts[0])
    assert torch.equal(b_sw["node_weights"][0], nw_raw[0])
    assert torch.equal(b_sw["probpose_targets"][0], pp_targets[0])
    assert torch.equal(b_sw["probpose_mask"][0], pp_mask[0])
    # Sample 1 bilateral pair (1 <-> 2) swapped everywhere
    assert torch.equal(y_sw[1, 1], y_raw[1, 2])
    assert torch.equal(y_sw[1, 2], y_raw[1, 1])
    assert torch.equal(b_sw["instance"][1, 0, 1], kpts[1, 0, 2])
    assert torch.equal(b_sw["instance"][1, 0, 2], kpts[1, 0, 1])
    assert torch.equal(b_sw["node_weights"][1, 0, 1], nw_raw[1, 0, 2])
    assert torch.equal(b_sw["probpose_targets"][1, :, 1], pp_targets[1, :, 2])
    assert torch.equal(b_sw["probpose_mask"][1, 1], pp_mask[1, 2])

    # Run training_step and confirm finite gradients flow to imcorr_head & chirality_head.
    logged = {}
    module.log = lambda k, v, **kw: logged.__setitem__(k, v)
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss)
    for k in (
        "train/imcorr_loss",
        "train/imcorr_px_err",
        "train/chirality_loss",
        "train/chirality_acc",
    ):
        assert k in logged, (k, sorted(logged))
    loss.backward()
    for name, p in module.model.imcorr_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert any(p.grad.abs().sum() > 0 for p in module.model.imcorr_head.parameters())
    for name, p in module.model.chirality_head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert any(p.grad.abs().sum() > 0 for p in module.model.chirality_head.parameters())

    # Validation step logs val/imcorr_px_err and val/chirality_acc cleanly.
    val_logged = {}
    module.eval()
    module.log = lambda k, v, **kw: val_logged.__setitem__(k, v)
    with torch.no_grad():
        module.validation_step(batch, 0)
    assert "val/imcorr_px_err" in val_logged
    assert "val/chirality_acc" in val_logged


# ---------------------------------------------------------------------------
# 3. DiagonalFisherBlockSplit
# ---------------------------------------------------------------------------


def test_diagonal_fisher_block_split_ema_loss_and_default_off(tmp_path, config):
    # Config defaults off.
    assert ChainLossesConfig().fisher_split_enabled is False
    assert ChainLossesConfig().fisher_split_weight == 0.0
    assert ChainLossesConfig().any_enabled is False
    assert ChainLossesConfig(fisher_split_enabled=True).any_enabled is True

    # Works standalone without keypoint_chains!
    model_dir = _clip_dir(tmp_path)
    cfg = _make_pose_cfg(config, model_dir, fisher_split=True, fisher_weight=0.01)
    module = LightningModel.get_lightning_model_from_config(cfg).train()
    assert module.chain_losses is not None
    assert module.chain_losses.fisher_split is not None
    assert module.chain_losses.trace_head is None

    kpts = _handed_keypoints()
    batch = {
        "instance_image": torch.randint(
            0, 255, (2, 1, 3, CROP, CROP), dtype=torch.uint8
        ),
        "instance": kpts,
        "confidence_maps": render_confmaps(kpts, CROP, 2.0, 4).unsqueeze(1),
        "node_weights": torch.ones(2, 1, 4),
    }
    logged1 = {}
    module.log = lambda k, v, **kw: logged1.__setitem__(k, v)
    loss1 = module.training_step(batch, 0)
    assert torch.isfinite(loss1)
    assert "train/fisher_split_loss" in logged1
    assert "train/fisher_decorr" in logged1
    assert logged1["train/fisher_block"].item() == 0.0  # before first EMA update
    loss1.backward()

    # Hook updates diagonal Fisher EMA + parameter anchors on last-N ViT blocks.
    module.on_before_optimizer_step(None)
    fs = module.chain_losses.fisher_split
    assert fs._updates == 1
    assert len(fs._block_fisher) > 0
    assert len(fs._block_anchor) == len(fs._block_fisher)

    # Perturb tracked projection weights so step 2 produces non-zero fisher_block penalty.
    projs = DiagonalFisherBlockSplit._last_block_projections(
        module.model, fs.num_blocks
    )
    assert len(projs) > 0
    with torch.no_grad():
        for _, p in projs:
            p.add_(0.05)

    module.zero_grad(set_to_none=True)
    logged2 = {}
    module.log = lambda k, v, **kw: logged2.__setitem__(k, v)
    loss2 = module.training_step(batch, 1)
    assert torch.isfinite(loss2)
    assert logged2["train/fisher_block"].item() > 0.0
    loss2.backward()
    for _, p in projs:
        assert p.grad is not None and p.grad.abs().sum() > 0

    # Default-off invariance: fisher_split_enabled=False leaves chain_losses None.
    cfg_off = _make_pose_cfg(config, model_dir, fisher_split=False)
    plain = LightningModel.get_lightning_model_from_config(cfg_off)
    assert plain.chain_losses is None


# ---------------------------------------------------------------------------
# 4. Active Multi-Head Dual-Resolution Pose KD
# ---------------------------------------------------------------------------


def test_distillation_schedule_min_weight_and_defaults():
    cfg = DistillationConfig(teacher="t")
    assert cfg.min_weight == 0.0
    assert cfg.gram_kd_weight == 0.0
    assert cfg.gram_spatial_weight == 1.0
    assert cfg.gram_channel_weight == 1.0
    assert cfg.gram_max_tokens == 768
    assert cfg.probpose_kd_weight == 0.0
    assert cfg.eoks_kd_weight == 0.0
    assert cfg.chirality_kd_weight == 0.0

    # Default CSV log keys unchanged when all new KD weights are 0.
    base_keys = distillation_csv_log_keys("centered_instance")
    assert distillation_csv_log_keys("centered_instance", cfg) == base_keys

    # Active weights append their corresponding CSV columns.
    cfg_active = DistillationConfig(
        teacher="t",
        decay="cosine",
        min_weight=0.15,
        gram_kd_weight=0.005,
        probpose_kd_weight=0.002,
        eoks_kd_weight=0.002,
        chirality_kd_weight=0.0005,
    )
    active_keys = distillation_csv_log_keys("centered_instance", cfg_active)
    for k in (
        "train/distill_gram_loss",
        "train/distill_probpose_loss",
        "train/distill_eoks_loss",
        "train/distill_chirality_loss",
    ):
        assert k in active_keys

    # Cosine and linear schedule with min_weight floor.
    dummy = nn.Identity()
    d_cos = Distiller(dummy, 1, "H", "H", [0], [0], decay="cosine", min_weight=0.15)
    assert d_cos.weight(0, 100) == pytest.approx(1.0)
    assert d_cos.weight(50, 100) == pytest.approx(
        0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * 0.5))
    )
    assert d_cos.weight(100, 100) == pytest.approx(0.15)
    assert d_cos.weight(150, 100) == pytest.approx(0.15)

    d_lin = Distiller(dummy, 1, "H", "H", [0], [0], decay="linear", min_weight=0.2)
    assert d_lin.weight(0, 100) == pytest.approx(1.0)
    assert d_lin.weight(50, 100) == pytest.approx(0.5)
    assert d_lin.weight(90, 100) == pytest.approx(0.2)

    d_default = Distiller(dummy, 1, "H", "H", [0], [0], decay="linear", min_weight=0.0)
    assert d_default.weight(100, 100) == pytest.approx(0.0)


def test_multihead_dual_resolution_pose_kd_end_to_end(tmp_path, config):
    # Save a synthetic offline CLIP teacher (96x64 crop, 3 layers, prompt + all pose heads).
    t_dir = tmp_path / "teacher"
    t_dir.mkdir()
    t_clip = _clip_dir(tmp_path, name="clip_teacher", num_layers=3, hidden_size=32)
    t_cfg = _make_pose_cfg(
        config,
        t_clip,
        crop_size=[96, 64],
        decoder_channels=16,
        imcorr=True,
        chirality=True,
        view_factored=True,
        probpose=True,
        eoks=True,
        prompt_channels=len(PARTS),
    )
    torch.manual_seed(11)
    teacher_lm = LightningModel.get_lightning_model_from_config(t_cfg).eval()
    OmegaConf.save(t_cfg, t_dir / "training_config.yaml")
    torch.save({"state_dict": teacher_lm.state_dict()}, t_dir / "best.ckpt")

    # Build smaller student (64x64 crop, 2 layers, same heads + prompts).
    s_clip = _clip_dir(tmp_path, name="clip_student", num_layers=2, hidden_size=32)
    s_cfg = _make_pose_cfg(
        config,
        s_clip,
        crop_size=[64, 64],
        decoder_channels=16,
        imcorr=True,
        chirality=True,
        view_factored=True,
        probpose=True,
        eoks=True,
        prompt_channels=len(PARTS),
    )
    torch.manual_seed(22)
    student = LightningModel.get_lightning_model_from_config(s_cfg).train()

    # 1) Default-off invariance: all new KD weights 0 => only heatmap + feat terms.
    d_plain = attach_distillation(
        student,
        {
            "teacher": str(t_dir),
            "alpha": 0.1,
            "beta": 1.0,
            "teacher_crop_size": [96, 64],
        },
        student_crop_size=[64, 64],
    )
    kpts = _handed_keypoints((64, 64))
    batch = {
        "instance_image": torch.randint(0, 255, (2, 1, 3, 64, 64), dtype=torch.uint8),
        TEACHER_IMAGE_KEY: torch.randint(0, 255, (2, 1, 3, 96, 64), dtype=torch.uint8),
        "instance": kpts,
        "confidence_maps": render_confmaps(kpts, (64, 64), 2.0, 4).unsqueeze(1),
        "node_weights": torch.ones(2, 1, 4),
        "prompt_kpts": kpts[:, 0].clone(),
        "prompt_vis": torch.ones(2, 4),
        "probpose_targets": torch.ones(2, 3, 4),
        "probpose_mask": torch.ones(2, 4),
    }
    x = batch["instance_image"][:, 0].float() / 255.0
    prompt = student._prompt_from_batch(batch, x)
    out, bb = student.model(x, return_backbone_outputs=True, prompt=prompt)
    plain_terms = d_plain.loss_terms(
        x, out, bb, batch, None, prompt=prompt, chirality_prior="negative"
    )
    assert set(plain_terms.keys()) == {"heatmap", "feat"}

    # 2) Full active multi-head dual-res Pose KD.
    d_full = attach_distillation(
        student,
        {
            "teacher": str(t_dir),
            "alpha": 0.05,
            "beta": 1.5,
            "decay": "cosine",
            "min_weight": 0.15,
            "teacher_crop_size": [96, 64],
            "mask_unlabeled_nodes": False,
            "gram_kd_weight": 0.05,
            "gram_spatial_weight": 1.0,
            "gram_channel_weight": 0.5,
            "gram_max_tokens": 12,
            "probpose_kd_weight": 0.02,
            "eoks_kd_weight": 0.02,
            "chirality_kd_weight": 0.01,
        },
        student_crop_size=[64, 64],
    )
    assert d_full.min_weight == 0.15
    assert d_full.teacher_crop_size == (96, 64)
    assert d_full.gram_kd_weight == 0.05
    assert d_full.probpose_kd_weight == 0.02
    assert d_full.eoks_kd_weight == 0.02
    assert d_full.chirality_kd_weight == 0.01

    # Verify view-factored training step forwards chirality_prior="negative" to teacher.
    seen_prior = []
    orig_loss_terms = d_full.loss_terms

    def _spy_loss_terms(*args, **kwargs):
        seen_prior.append(kwargs.get("chirality_prior"))
        return orig_loss_terms(*args, **kwargs)

    d_full.loss_terms = _spy_loss_terms

    student.zero_grad(set_to_none=True)
    logged = {}
    student.log = lambda k, v, **kw: logged.__setitem__(k, v)
    total = student.training_step(batch, 0)
    assert torch.isfinite(total)
    assert seen_prior == ["negative"]
    for key in (
        "train/distill_heatmap",
        "train/distill_feat",
        "train/distill_gram",
        "train/distill_probpose",
        "train/distill_eoks",
        "train/distill_chirality",
        "train/distill_weight",
    ):
        assert key in logged, (key, sorted(logged))
        assert torch.isfinite(torch.as_tensor(logged[key])), key

    total.backward()
    assert d_full.projector.weight.grad is not None
    assert d_full.projector.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in d_full.teacher.parameters())
    for mod in (
        student.model.probpose_head,
        student.model.imcorr_head,
        student.model.chirality_head,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters()
        )
