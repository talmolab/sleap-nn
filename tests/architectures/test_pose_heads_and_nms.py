"""Synthetic tests for ImCorr refinement, ChiralityHead, prompt parity, checkpoint stripping, and Pose-NMS."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.model import Model, chirality_prior_context
from sleap_nn.architectures.probpose import (
    ChiralityHead,
    apply_view_factored_chirality_swap,
    compute_chirality_loss,
    compute_chirality_targets,
    window_soft_argmax_static,
)
from sleap_nn.architectures.prompt_adapter import (
    PromptSpec,
    render_frame_neighbor_prompts,
    render_spatial_prompt,
    render_spatial_prompt_with_neighbors,
)
from sleap_nn.architectures.vit_neck import ImCorrRefinementHead
from sleap_nn.checkpoints import (
    is_dataset_residual_key,
    load_lightning_module_from_weights,
    prepare_state_dict_for_safetensors,
    save_safetensors,
)
from sleap_nn.config.model_config import (
    BackboneConfig,
    CenteredInstanceConfMapsConfig,
    CenteredInstanceConfig,
    HeadConfig,
    ModelConfig,
    PretrainedConfig,
    UNetConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig, verify_training_cfg
from sleap_nn.data.oriented_crop import OrientedCropSpec
from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.layers.topdown import TopDownLayer
from sleap_nn.inference.node_filter import filter_training_config, slice_model_nodes
from sleap_nn.inference.ops.filters import (
    apply_pose_oks_nms_to_outputs,
    pose_oks_duplicate_nms,
)
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.predictor import _attach_keypoint_crop_options
from sleap_nn.inference.postprocessing import (
    apply_pose_oks_nms_to_outputs as postproc_apply_nms,
    pose_oks_duplicate_nms as postproc_pose_nms,
)
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)

PARTS = ["front", "side_a", "side_b", "back"]


def _unet_centered_cfg(
    *,
    imcorr_head: bool = False,
    chirality_head: bool = False,
    chirality_view_factored: bool = False,
    chirality_bilateral_pairs=None,
    probpose_head: bool = False,
    probpose_eoks_head: bool = False,
    init_weights: str = "xavier",
):
    cfg = TrainingJobConfig(
        model_config=ModelConfig(
            init_weights=init_weights,
            backbone_config=BackboneConfig(
                unet=UNetConfig(
                    in_channels=3,
                    filters=16,
                    filters_rate=1.5,
                    max_stride=8,
                    output_stride=4,
                    up_interpolate=True,
                )
            ),
            head_configs=HeadConfig(
                centered_instance=CenteredInstanceConfig(
                    confmaps=CenteredInstanceConfMapsConfig(
                        part_names=list(PARTS),
                        sigma=2.0,
                        output_stride=4,
                        probpose_head=probpose_head,
                        probpose_eoks_head=probpose_eoks_head,
                        imcorr_head=imcorr_head,
                        chirality_head=chirality_head,
                        chirality_view_factored=chirality_view_factored,
                        chirality_anterior_node="front" if chirality_head else None,
                        chirality_posterior_node="back" if chirality_head else None,
                        chirality_bilateral_pairs=chirality_bilateral_pairs,
                    )
                )
            ),
        )
    ).to_sleap_nn_cfg()
    cfg.data_config.preprocessing.crop_size = 64
    cfg.data_config.preprocessing.ensure_rgb = True
    return verify_training_cfg(cfg)


# ---------------------------------------------------------------------------
# 1. ImCorrRefinementHead
# ---------------------------------------------------------------------------


def test_imcorr_head_state_dict_keys_zero_init_and_refinement():
    head = ImCorrRefinementHead(
        in_channels=32,
        num_nodes=4,
        proj_channels=16,
        window=5,
        hidden_dim=32,
        max_offset=4.0,
        feature_stride=2,
    )
    assert set(head.state_dict().keys()) == {
        "feat_proj.weight",
        "feat_proj.bias",
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
    }
    assert "patch_offsets" not in head.state_dict()
    assert tuple(head.patch_offsets.shape) == (1, 1, 25, 2)

    feat_s2 = torch.randn(2, 32, 32, 32)
    coarse_xy = torch.tensor(
        [
            [[10.5, 12.2], [20.0, 30.0], [45.3, 18.7], [55.1, 50.9]],
            [[8.0, 9.0], [15.5, 25.5], [33.0, 41.0], [48.2, 11.4]],
        ],
        dtype=torch.float32,
    )
    refined0, delta0 = head(feat_s2, coarse_xy)
    assert refined0.shape == (2, 4, 2)
    assert delta0.shape == (2, 4, 2)
    torch.testing.assert_close(delta0, torch.zeros_like(delta0))
    torch.testing.assert_close(refined0, coarse_xy)

    # Non-zero final layer yields bounded sub-pixel offsets within [-max_offset, max_offset].
    with torch.no_grad():
        head.mlp[-1].weight.fill_(0.5)
        head.mlp[-1].bias.copy_(torch.tensor([0.25, -0.5]))
        refined1, delta1 = head(feat_s2, coarse_xy)
    assert float(delta1.abs().max()) > 1e-3
    assert float(delta1.abs().max()) <= head.max_offset + 1e-6
    torch.testing.assert_close(refined1, coarse_xy + delta1)

    # slice_nodes updates metadata and stays node-count agnostic.
    head.slice_nodes([0, 2])
    assert head.num_nodes == 2
    with torch.no_grad():
        refined_sub, delta_sub = head(feat_s2, coarse_xy[:, [0, 2]])
    torch.testing.assert_close(refined_sub, refined1[:, [0, 2]])
    torch.testing.assert_close(delta_sub, delta1[:, [0, 2]])

    with pytest.raises(ValueError, match="odd"):
        ImCorrRefinementHead(in_channels=32, num_nodes=4, window=4)


def test_imcorr_zero_init_preserved_after_xavier_and_detail_s2(tmp_path):
    transformers = pytest.importorskip("transformers")
    clip_cfg = transformers.CLIPVisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=224,
    )
    clip_dir = tmp_path / "clip"
    clip_cfg.save_pretrained(clip_dir)

    cfg = _unet_centered_cfg(imcorr_head=True, init_weights="xavier")
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = PretrainedConfig(
        model_name=clip_dir.as_posix(),
        weights=False,
        in_channels=3,
        mode="decoder",
        vit_decoder="classic",
        vit_decoder_channels=16,
        vit_detail_skip=True,
        vit_detail_skip_channels=64,
        output_stride=4,
        max_stride=32,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.25, 0.25, 0.25],
    )
    cfg = verify_training_cfg(cfg)

    module = LightningModel.get_lightning_model_from_config(cfg).eval()
    sd_keys = {k for k in module.state_dict() if "imcorr_head" in k}
    assert sd_keys == {
        "model.imcorr_head.feat_proj.weight",
        "model.imcorr_head.feat_proj.bias",
        "model.imcorr_head.mlp.0.weight",
        "model.imcorr_head.mlp.0.bias",
        "model.imcorr_head.mlp.2.weight",
        "model.imcorr_head.mlp.2.bias",
    }
    assert module.model.imcorr_head.in_channels == 32
    assert module.model.imcorr_head.feature_stride == 2
    assert float(module.model.imcorr_head.mlp[-1].weight.detach().abs().max()) == 0.0
    assert float(module.model.imcorr_head.mlp[-1].bias.detach().abs().max()) == 0.0

    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        out = module.model(x)
    assert out["ImCorrCoords"].shape == (2, 4, 2)
    assert out["ImCorrDelta"].shape == (2, 4, 2)
    torch.testing.assert_close(out["ImCorrDelta"], torch.zeros(2, 4, 2))
    expected_coarse = window_soft_argmax_static(
        out["CenteredInstanceConfmapsHead"], output_stride=4
    )
    torch.testing.assert_close(out["ImCorrCoords"], expected_coarse, atol=1e-5, rtol=0)

    # Slicing preserves ImCorr outputs on kept channels.
    with torch.no_grad():
        module.model.imcorr_head.mlp[-1].weight.fill_(0.05)
        module.model.imcorr_head.mlp[-1].bias.copy_(torch.tensor([0.3, -0.2]))
        full_out = module.model(x)
    slice_model_nodes(module.model, "centered_instance", [0, 3])
    with torch.no_grad():
        sliced_out = module.model(x)
    assert sliced_out["ImCorrCoords"].shape == (2, 2, 2)
    torch.testing.assert_close(
        sliced_out["ImCorrCoords"],
        full_out["ImCorrCoords"][:, [0, 3]],
        atol=1e-5,
        rtol=0,
    )


def test_centered_instance_layer_uses_imcorr_coords_as_refined_peaks():
    cfg = _unet_centered_cfg(imcorr_head=True, init_weights="default")
    module = LightningModel.get_lightning_model_from_config(cfg).eval()

    # Give ImCorr a known non-zero bias offset so ImCorrCoords clearly differs from
    # confmap argmax/DARK peaks.
    with torch.no_grad():
        module.model.imcorr_head.mlp[-1].weight.zero_()
        module.model.imcorr_head.mlp[-1].bias.copy_(torch.tensor([0.5, -0.5]))

    layer = CenteredInstanceLayer(
        backend=TorchBackend(model=module, device="cpu"),
        output_stride=4,
        max_stride=8,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(peak_threshold=-10.0),
    )
    crops = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
    out = layer.predict(crops)

    with torch.no_grad():
        raw = module(crops.unsqueeze(1))
    assert isinstance(raw, dict) and "ImCorrCoords" in raw
    torch.testing.assert_close(
        out.pred_keypoints[:, 0], raw["ImCorrCoords"], atol=1e-5, rtol=0
    )

    # Peaks below peak_threshold still become NaN with zero peak value.
    layer_hi = CenteredInstanceLayer(
        backend=TorchBackend(model=module, device="cpu"),
        output_stride=4,
        max_stride=8,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(peak_threshold=1e6),
    )
    out_hi = layer_hi.predict(crops)
    assert torch.isnan(out_hi.pred_keypoints).all()
    assert float(out_hi.pred_peak_values.abs().max()) == 0.0


# ---------------------------------------------------------------------------
# 2. ChiralityHead & View-Factored Chirality
# ---------------------------------------------------------------------------


def test_chirality_head_keys_targets_and_loss():
    head = ChiralityHead(in_channels=256, hidden_dim=64)
    assert set(head.state_dict().keys()) == {
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.1.weight",
        "mlp.1.bias",
        "mlp.3.weight",
        "mlp.3.bias",
    }
    feat = torch.randn(3, 256, 8, 8)
    logits = head(feat)
    assert logits.shape == (3, 1)

    # Sample 0: front=(10, 0), back=(10, 20) => u=(0, -20).
    # side_a=(0, 10), side_b=(20, 10) => v=(-20, 0).
    # cross = u_x*v_y - u_y*v_x = 0 - (-20)*(-20) = -400 < 0 => negative (target 0).
    # Sample 1 swaps side_a and side_b => cross = +400 > 0 => positive (target 1).
    # Sample 2 has missing bilateral nodes => falls back to metadata_sign=-1.
    gt = torch.tensor(
        [
            [[10.0, 0.0], [0.0, 10.0], [20.0, 10.0], [10.0, 20.0]],
            [[10.0, 0.0], [20.0, 10.0], [0.0, 10.0], [10.0, 20.0]],
            [[10.0, 0.0], [float("nan"), float("nan")], [20.0, 10.0], [10.0, 20.0]],
        ]
    )
    targets, valid, signed = compute_chirality_targets(
        gt,
        node_weights=None,
        anterior_idx=0,
        posterior_idx=3,
        bilateral_pairs=[(1, 2)],
        metadata_sign=torch.tensor([0.0, 0.0, -1.0]),
    )
    assert valid.tolist() == [True, True, True]
    assert targets.tolist() == [0.0, 1.0, 0.0]
    assert signed.tolist() == [-1.0, 1.0, -1.0]

    loss, metrics = compute_chirality_loss(logits, targets, valid)
    assert torch.isfinite(loss) and loss.item() >= 0.0
    assert "chirality_acc" in metrics

    # All-invalid mask yields zero loss tied to logits graph.
    zero_loss, _ = compute_chirality_loss(
        logits, targets, torch.zeros(3, dtype=torch.bool)
    )
    assert zero_loss.item() == 0.0


def test_view_factored_chirality_swap_all_modes_and_layers():
    cfg = _unet_centered_cfg(
        imcorr_head=True,
        probpose_head=True,
        probpose_eoks_head=True,
        chirality_head=True,
        chirality_view_factored=True,
        chirality_bilateral_pairs=[["side_a", "side_b"]],
        init_weights="default",
    )
    module = LightningModel.get_lightning_model_from_config(cfg).eval()
    ch_keys = {k for k in module.state_dict() if "chirality_head" in k}
    assert ch_keys == {
        "model.chirality_head.mlp.0.weight",
        "model.chirality_head.mlp.0.bias",
        "model.chirality_head.mlp.1.weight",
        "model.chirality_head.mlp.1.bias",
        "model.chirality_head.mlp.3.weight",
        "model.chirality_head.mlp.3.bias",
    }
    assert module.model.chirality_flip_idx.tolist() == [0, 2, 1, 3]

    # Force sample 0 logit < 0 (negative) and sample 1 logit > 0 (positive).
    with torch.no_grad():
        module.model.chirality_head.mlp[-1].weight.zero_()
        module.model.chirality_head.mlp[-1].bias.zero_()
        module.model.imcorr_head.mlp[-1].weight.fill_(0.05)

    x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        raw_noswap = module.model(x, apply_chirality_swap=False)
        out_neg = module.model(x, chirality_prior="negative")
        out_pos = module.model(x, chirality_prior="positive")

    flip = [0, 2, 1, 3]
    for key in (
        "CenteredInstanceConfmapsHead",
        "ImCorrCoords",
        "ImCorrDelta",
        "ProbPoseHead",
    ):
        torch.testing.assert_close(out_neg[key], raw_noswap[key])
        torch.testing.assert_close(out_pos[key], raw_noswap[key][:, flip])
    # Scalar heads are never swapped.
    torch.testing.assert_close(out_pos["ProbPoseEOKS"], raw_noswap["ProbPoseEOKS"])
    torch.testing.assert_close(out_pos["ChiralityHead"], raw_noswap["ChiralityHead"])

    # Training mode skips swap even with chirality_prior="positive".
    module.model.train()
    with torch.no_grad():
        out_train = module.model(x, chirality_prior="positive")
        out_train_noswap = module.model(x, apply_chirality_swap=False)
    module.model.eval()
    torch.testing.assert_close(
        out_train["CenteredInstanceConfmapsHead"],
        out_train_noswap["CenteredInstanceConfmapsHead"],
    )

    # Per-sample "auto" swap with mixed ChiralityHead signs via helper + model context.
    mixed = dict(raw_noswap)
    mixed["ChiralityHead"] = torch.tensor([[-2.0], [3.0]])
    auto_out = apply_view_factored_chirality_swap(
        mixed, module.model.chirality_flip_idx, chirality_prior="auto"
    )
    for key in (
        "CenteredInstanceConfmapsHead",
        "ImCorrCoords",
        "ImCorrDelta",
        "ProbPoseHead",
    ):
        torch.testing.assert_close(auto_out[key][0], raw_noswap[key][0])
        torch.testing.assert_close(auto_out[key][1], raw_noswap[key][1, flip])

    # Exported-style probability swap (no logits, probs > 0.5).
    prob_out = apply_view_factored_chirality_swap(
        {k: raw_noswap[k] for k in ("ImCorrCoords", "ProbPoseHead")},
        module.model.chirality_flip_idx,
        chirality_prior="auto",
        chirality_probs=torch.tensor([[0.1], [0.9]]),
        keys=("ImCorrCoords", "ProbPoseHead"),
    )
    torch.testing.assert_close(
        prob_out["ImCorrCoords"][0], raw_noswap["ImCorrCoords"][0]
    )
    torch.testing.assert_close(
        prob_out["ImCorrCoords"][1], raw_noswap["ImCorrCoords"][1, flip]
    )

    # CenteredInstanceLayer respects PostprocessConfig.chirality_prior & emits pred_chirality.
    with torch.no_grad():
        module.model.chirality_head.mlp[-1].bias.fill_(
            2.0
        )  # sigmoid ~ 0.88 -> positive
    crops = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
    layer_neg = CenteredInstanceLayer(
        backend=TorchBackend(model=module, device="cpu"),
        output_stride=4,
        max_stride=8,
        postprocess_config=PostprocessConfig(
            peak_threshold=-10.0, chirality_prior="negative"
        ),
    )
    layer_pos = CenteredInstanceLayer(
        backend=TorchBackend(model=module, device="cpu"),
        output_stride=4,
        max_stride=8,
        postprocess_config=PostprocessConfig(
            peak_threshold=-10.0, chirality_prior="positive"
        ),
    )
    layer_auto = CenteredInstanceLayer(
        backend=TorchBackend(model=module, device="cpu"),
        output_stride=4,
        max_stride=8,
        postprocess_config=PostprocessConfig(
            peak_threshold=-10.0, chirality_prior="auto"
        ),
    )
    o_neg = layer_neg.predict(crops)
    o_pos = layer_pos.predict(crops)
    o_auto = layer_auto.predict(crops)

    assert o_auto.pred_chirality is not None and o_auto.pred_chirality.shape == (
        2,
        1,
        1,
    )
    assert (
        o_auto.pred_probpose_eoks is not None
        and o_auto.pred_probpose_eoks.shape == (2, 1, 1)
    )
    torch.testing.assert_close(
        o_auto.pred_chirality,
        torch.full((2, 1, 1), torch.sigmoid(torch.tensor(2.0)).item()),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        o_pos.pred_keypoints[:, 0], o_neg.pred_keypoints[:, 0, flip]
    )
    torch.testing.assert_close(o_auto.pred_keypoints, o_pos.pred_keypoints)
    torch.testing.assert_close(
        o_pos.pred_probpose[:, 0], o_neg.pred_probpose[:, 0, flip]
    )

    # Context manager restores cleanly and does not leak.
    with chirality_prior_context("positive"):
        o_ctx = layer_neg.predict(crops, chirality_prior="negative")
    torch.testing.assert_close(o_ctx.pred_keypoints, o_neg.pred_keypoints)

    # Validation errors on misconfigured view-factored chirality.
    with pytest.raises(ValueError, match="chirality_head=True"):
        cfg_bad = _unet_centered_cfg(
            chirality_head=False,
            chirality_view_factored=True,
            chirality_bilateral_pairs=[["side_a", "side_b"]],
        )
        LightningModel.get_lightning_model_from_config(cfg_bad)
    with pytest.raises(ValueError, match="chirality_bilateral_pairs"):
        cfg_bad2 = _unet_centered_cfg(
            chirality_head=True,
            chirality_view_factored=True,
            chirality_bilateral_pairs=None,
        )
        LightningModel.get_lightning_model_from_config(cfg_bad2)
    with pytest.raises(ValueError, match="matching part_names"):
        cfg_unmatched = _unet_centered_cfg(
            chirality_head=True,
            chirality_view_factored=True,
            chirality_bilateral_pairs=[["missing_a", "missing_b"]],
        )
        LightningModel.get_lightning_model_from_config(cfg_unmatched)
    with pytest.raises(ValueError, match="disjoint"):
        cfg_overlap = _unet_centered_cfg(
            chirality_head=True,
            chirality_view_factored=True,
            chirality_bilateral_pairs=[["front", "side_a"], ["side_a", "side_b"]],
        )
        LightningModel.get_lightning_model_from_config(cfg_overlap)

    # slice_model_nodes refuses dropping one half of a bilateral pair (atomically).
    with pytest.raises(ValueError, match="unpaired"):
        slice_model_nodes(module.model, "centered_instance", [0, 1, 3])
    assert module.model.chirality_flip_idx.tolist() == [0, 2, 1, 3]

    # slice_model_nodes updates chirality_flip_idx consistently when pairs stay intact.
    slice_model_nodes(module.model, "centered_instance", [1, 2, 3])
    assert module.model.chirality_flip_idx.tolist() == [1, 0, 2]


def test_filter_training_config_rewrites_chirality_and_prompt_symmetrize_indices():
    cfg = _unet_centered_cfg(
        chirality_head=True,
        chirality_view_factored=True,
        chirality_bilateral_pairs=[[1, 2]],
    )
    cfg.model_config.head_configs.centered_instance.confmaps.chirality_anterior_node = 0
    cfg.model_config.head_configs.centered_instance.confmaps.chirality_posterior_node = (
        3
    )
    cfg.data_config.preprocessing.prompt_symmetrize_pairs = [[1, 2]]
    cfg.data_config.skeletons = [
        {
            "name": "sk",
            "nodes": [{"name": n} for n in PARTS],
            "edges": [],
            "symmetries": [],
        }
    ]
    filtered, idx = filter_training_config(
        cfg, "centered_instance", ["side_a", "side_b", "back"]
    )
    assert idx == [1, 2, 3]
    cm = filtered.model_config.head_configs.centered_instance.confmaps
    assert cm.chirality_anterior_node is None
    assert cm.chirality_posterior_node == "back"
    assert list(cm.chirality_bilateral_pairs) == [["side_a", "side_b"]]
    assert cm.chirality_view_factored is True
    assert list(filtered.data_config.preprocessing.prompt_symmetrize_pairs) == [
        ["side_a", "side_b"]
    ]

    # Dropping one half of a bilateral pair on a view-factored model raises ValueError.
    with pytest.raises(ValueError, match="unpaired"):
        filter_training_config(cfg, "centered_instance", ["front", "side_a", "back"])

    # Midline-only filtering clears pairs AND disables chirality_view_factored so
    # the filtered config reloads cleanly into a Model.
    midline_cfg, mid_idx = filter_training_config(
        cfg, "centered_instance", ["front", "back"]
    )
    assert mid_idx == [0, 3]
    mid_cm = midline_cfg.model_config.head_configs.centered_instance.confmaps
    assert mid_cm.chirality_bilateral_pairs is None
    assert mid_cm.chirality_view_factored is False
    reloaded_mid = LightningModel.get_lightning_model_from_config(midline_cfg)
    assert reloaded_mid.model.chirality_view_factored is False

    # Unambiguous "view/node" short-name resolution in filter_training_config.
    view_parts = [f"cam/{n}" for n in PARTS]
    cfg_view = _unet_centered_cfg(
        chirality_head=True,
        chirality_view_factored=True,
        chirality_bilateral_pairs=[["side_a", "side_b"]],
    )
    cfg_view.model_config.head_configs.centered_instance.confmaps.part_names = (
        view_parts
    )
    cfg_view.data_config.skeletons = [
        {
            "name": "sk",
            "nodes": [{"name": n} for n in view_parts],
            "edges": [],
            "symmetries": [],
        }
    ]
    filt_view, _ = filter_training_config(
        cfg_view, "centered_instance", "cam/", strip_prefix=True
    )
    v_cm = filt_view.model_config.head_configs.centered_instance.confmaps
    assert v_cm.chirality_anterior_node == "front"
    assert v_cm.chirality_posterior_node == "back"
    assert list(v_cm.chirality_bilateral_pairs) == [["side_a", "side_b"]]
    assert v_cm.chirality_view_factored is True
    with pytest.raises(ValueError, match="unpaired"):
        filter_training_config(
            cfg_view, "centered_instance", ["cam/front", "cam/side_a", "cam/back"]
        )


# ---------------------------------------------------------------------------
# 3. Prompt Symmetrization & Target-Only Fallback Zeroing
# ---------------------------------------------------------------------------


def test_prompt_symmetrize_pairs_and_invariance(tmp_path):
    edge = [["front", ["side_a", "side_b"]], "back"]
    spec_names = PromptSpec.build(
        PARTS, [edge], neighbors=True, symmetrize_pairs=[["side_a", "side_b"]]
    )
    spec_idx = PromptSpec.build(
        PARTS,
        [edge],
        neighbors=True,
        part_names=PARTS,
        symmetrize_pairs=[[1, 2]],
    )
    spec_idx_only = PromptSpec.build(
        [0, 1, 2, 3],
        [[[0, [1, 2]], 3]],
        neighbors=True,
        symmetrize_pairs=[[1, 2]],
    ).bind(PARTS)
    spec_pre = PromptSpec.from_preprocessing(
        {
            "prompt_mode": "keypoints_neighbors",
            "prompt_nodes": PARTS,
            "prompt_edges": [edge],
            "prompt_symmetrize_pairs": [["side_a", "side_b"]],
        },
        part_names=PARTS,
    )
    assert spec_names.symmetrize_pairs == ((1, 2),)
    assert spec_idx.symmetrize_pairs == ((1, 2),)
    assert spec_idx_only == spec_names
    assert spec_pre == spec_names
    assert spec_names.channels == 10

    # Mixing string prompt_nodes with integer symmetrize_pairs without part_names
    # must fail (exact same contract as prompt_edges).
    with pytest.raises(ValueError, match="not in prompt_nodes"):
        PromptSpec.build(PARTS, [edge], symmetrize_pairs=[[1, 2]])

    # Regression: len(part_names) > len(prompt_nodes); integers index part_names,
    # NOT prompt_nodes positions!
    six_parts = ["n0", "n1", "n2", "n3", "n4", "n5"]
    subset_spec = PromptSpec.from_preprocessing(
        {
            "prompt_mode": "keypoints_neighbors",
            "prompt_nodes": ["n0", "n2", "n4", "n5"],
            "prompt_edges": [[["n0", ["n2", "n4"]], "n5"]],
            "prompt_symmetrize_pairs": [[2, 4]],
        },
        part_names=six_parts,
    )
    assert subset_spec.symmetrize_pairs == ((1, 2),)

    # Training warp dataset factory passes part_names into PromptSpec.from_preprocessing.
    import cv2
    from sleap_nn.data.custom_datasets import _get_warp_centered_instance_datasets

    img_path = tmp_path / "f0.png"
    cv2.imwrite(str(img_path), np.full((128, 128, 3), 80, dtype=np.uint8))
    sk6 = sio.Skeleton(nodes=six_parts)
    pts6 = np.array(
        [[60, 30], [60, 40], [50, 45], [60, 60], [70, 45], [60, 90]], dtype=np.float32
    )
    vid = sio.Video.from_filename([str(img_path)])
    lf = sio.LabeledFrame(
        video=vid,
        frame_idx=0,
        instances=[sio.Instance.from_numpy(pts6, skeleton=sk6)],
    )
    labels = sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[sk6])
    warp_cfg = _unet_centered_cfg()
    warp_cfg.model_config.head_configs.centered_instance.confmaps.part_names = six_parts
    warp_cfg.data_config.preprocessing.crop_pipeline = "warp"
    warp_cfg.data_config.preprocessing.crop_mode = "bbox"
    warp_cfg.data_config.preprocessing.crop_size = 64
    warp_cfg.data_config.preprocessing.prompt_mode = "keypoints"
    warp_cfg.data_config.preprocessing.prompt_nodes = ["n0", "n2", "n4", "n5"]
    warp_cfg.data_config.preprocessing.prompt_symmetrize_pairs = [[2, 4]]
    train_ds, val_ds = _get_warp_centered_instance_datasets(
        [labels], [labels], warp_cfg, "unet", {}
    )
    assert train_ds.prompt_spec.symmetrize_pairs == ((1, 2),)
    assert val_ds.prompt_spec.symmetrize_pairs == ((1, 2),)

    kpts = torch.tensor([[[16.0, 12.0], [10.0, 24.0], [34.0, 28.0], [20.0, 50.0]]])
    vis = torch.tensor([[1.0, 0.9, 0.5, 0.8]])
    nbr_kpts = torch.tensor(
        [[[[40.0, 14.0], [30.0, 20.0], [52.0, 26.0], [44.0, 48.0]]]]
    )
    nbr_vis = torch.tensor([[[0.8, 0.7, 0.4, 0.9]]])

    raw = render_spatial_prompt_with_neighbors(
        kpts, vis, nbr_kpts, nbr_vis, (64, 64), sigma=6.0, edges=spec_names.edges
    )
    sym = render_spatial_prompt_with_neighbors(
        kpts,
        vis,
        nbr_kpts,
        nbr_vis,
        (64, 64),
        sigma=6.0,
        edges=spec_names.edges,
        symmetrize_pairs=spec_names.symmetrize_pairs,
    )
    assert sym.shape == (1, 10, 64, 64)
    # Channels 1 & 2 (target) and 6 & 7 (neighbor) equal element-wise max.
    torch.testing.assert_close(sym[:, 1], torch.maximum(raw[:, 1], raw[:, 2]))
    torch.testing.assert_close(sym[:, 2], sym[:, 1])
    torch.testing.assert_close(sym[:, 6], torch.maximum(raw[:, 6], raw[:, 7]))
    torch.testing.assert_close(sym[:, 7], sym[:, 6])
    # Unpaired channels and edge channels are unchanged.
    torch.testing.assert_close(sym[:, 0], raw[:, 0])
    torch.testing.assert_close(sym[:, 3], raw[:, 3])
    torch.testing.assert_close(sym[:, 4], raw[:, 4])
    torch.testing.assert_close(sym[:, 5], raw[:, 5])
    torch.testing.assert_close(sym[:, 8], raw[:, 8])
    torch.testing.assert_close(sym[:, 9], raw[:, 9])

    # Exact invariance to swapping channels 1 & 2 on both target and neighbor.
    swap = [0, 2, 1, 3]
    sym_swapped = render_spatial_prompt_with_neighbors(
        kpts[:, swap],
        vis[:, swap],
        nbr_kpts[:, :, swap],
        nbr_vis[:, :, swap],
        (64, 64),
        sigma=6.0,
        edges=spec_names.edges,
        symmetrize_pairs=spec_names.symmetrize_pairs,
    )
    torch.testing.assert_close(sym_swapped, sym, atol=1e-6, rtol=0)

    with pytest.raises(ValueError, match="same node"):
        PromptSpec.build(PARTS, symmetrize_pairs=[["side_a", "side_a"]])


class _FakeBBoxStage:
    use_gt_centroids = False
    use_given_boxes = False
    preprocess_config = PreprocessConfig()

    def __init__(self, boxes, scores, kpts, vis):
        self.boxes = boxes
        self.scores = scores
        self.kpts = kpts
        self.vis = vis

    def _to_4d_tensor(self, image):
        return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

    def predict(self, image):
        centers = 0.5 * (self.boxes[..., :2] + self.boxes[..., 2:])
        return Outputs(
            pred_centroids=centers,
            pred_centroid_values=self.scores,
            pred_bboxes=self.boxes,
            pred_bbox_scores=self.scores,
            pred_bbox_classes=torch.zeros_like(self.scores, dtype=torch.long),
            pred_bbox_keypoints=self.kpts,
            pred_bbox_keypoint_vis=self.vis,
        )


def test_target_only_fallback_prompt_zeroing_in_topdown():
    class _DummyPromptBackend:
        device = "cpu"
        does_baked_postproc = False

        def __init__(self):
            self.model = SimpleNamespace(
                prompt_channels=10, prompt_sigma=6.0, prompt_vis_power=1.0
            )

        def warmup(self, input_shape):
            pass

        def __call__(self, x):
            b = x.shape[0]
            cm = torch.zeros(b, 4, 16, 16)
            cm[:, :, 8, 8] = 1.0
            return {"CenteredInstanceConfmapsHead": cm}

    ci = CenteredInstanceLayer(
        backend=_DummyPromptBackend(),
        output_stride=4,
        max_stride=1,
        postprocess_config=PostprocessConfig(peak_threshold=0.1, refinement="none"),
    )
    boxes = torch.tensor([[[20.0, 20.0, 120.0, 90.0], [60.0, 40.0, 160.0, 110.0]]])
    scores = torch.tensor([[0.9, 0.8]])
    kpts = torch.tensor(
        [
            [
                [[110.0, 55.0], [95.0, 45.0], [95.0, 65.0], [30.0, 55.0]],
                [
                    [150.0, 75.0],
                    [135.0, 65.0],
                    [135.0, 85.0],
                    [float("nan"), float("nan")],
                ],
            ]
        ]
    )
    vis = torch.ones(1, 2, 4)
    edge = [["front", ["side_a", "side_b"]], "back"]
    cfg = OmegaConf.create(
        {
            "data_config": {
                "preprocessing": {
                    "prompt_mode": "keypoints_neighbors",
                    "prompt_nodes": PARTS,
                    "prompt_edges": [edge],
                    "prompt_symmetrize_pairs": [["side_a", "side_b"]],
                    "oriented_crop": True,
                    "oriented_crop_anterior_indices": ["front", ["side_a", "side_b"]],
                    "oriented_crop_anterior_scales": [1.0, 1.3],
                    "oriented_crop_posterior_indices": ["back"],
                    "oriented_crop_zero_target_prompt_on_fallback": True,
                }
            }
        }
    )
    oriented = OrientedCropSpec.from_config(cfg)
    assert oriented is not None and oriented.zero_target_prompt_on_fallback is True

    td = TopDownLayer(
        centroid_layer=_FakeBBoxStage(boxes, scores, kpts, vis),
        centered_instance_layer=ci,
        crop_size=(64, 64),
    )
    detector = SimpleNamespace(skeletons=[sio.Skeleton(nodes=PARTS)])
    _attach_keypoint_crop_options(td, cfg, detector)

    captured = {}
    orig_predict_crops = td._predict_crops

    def _spy(crops, valid_mask, prompts=None):
        captured["prompts"] = prompts
        return orig_predict_crops(crops, valid_mask, prompts=prompts)

    td._predict_crops = _spy
    img = np.zeros((180, 200, 3), dtype=np.uint8)
    td.predict(img)

    p = captured["prompts"]
    assert p.shape == (2, 10, 64, 64)
    # Instance 0 is oriented (not fallback): target and neighbor channels non-zero.
    assert float(p[0, :5].max()) > 0.5
    assert float(p[0, 5:].max()) > 0.1
    # Instance 1 fell back: target channels [:5] zeroed, neighbor channels [5:] preserved!
    assert float(p[1, :5].abs().max()) == 0.0
    assert float(p[1, 5:].max()) > 0.1
    # Symmetrization holds on both target (inst 0) and neighbor (inst 0 & 1).
    torch.testing.assert_close(p[0, 1], p[0, 2])
    torch.testing.assert_close(p[0, 6], p[0, 7])
    torch.testing.assert_close(p[1, 6], p[1, 7])

    # Default False preserves full-prompt zeroing on fallback.
    td.zero_target_prompt_on_fallback = False
    td.predict(img)
    p_full = captured["prompts"]
    assert float(p_full[1].abs().max()) == 0.0

    # Direct render_frame_neighbor_prompts target_fallback_mask parity.
    M_id = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
    )
    rf = render_frame_neighbor_prompts(
        boxes[0],
        kpts[0],
        vis[0],
        M_id,
        (64, 64),
        sigma=6.0,
        edges=td.prompt_spec.edges,
        symmetrize_pairs=((1, 2),),
        target_fallback_mask=torch.tensor([False, True]),
    )
    assert float(rf[1, :5].abs().max()) == 0.0
    assert float(rf[1, 5:].max()) > 0.0


# ---------------------------------------------------------------------------
# 4. Checkpoint Stripping of *.dataset_residual_head.*
# ---------------------------------------------------------------------------


def test_strip_dataset_residual_head_in_checkpoints_and_loaders(tmp_path):
    assert is_dataset_residual_key("model.dataset_residual_head.proj.weight")
    assert is_dataset_residual_key("dataset_residual_head.dataset_bias")
    assert not is_dataset_residual_key("model.imcorr_head.feat_proj.weight")

    cfg = _unet_centered_cfg(
        imcorr_head=True,
        chirality_head=True,
        chirality_view_factored=True,
        chirality_bilateral_pairs=[["side_a", "side_b"]],
        init_weights="default",
    )
    module = LightningModel.get_lightning_model_from_config(cfg).eval()
    raw_sd = {k: v.clone() for k, v in module.state_dict().items()}
    raw_sd["model.dataset_residual_head.proj.weight"] = torch.randn(16, 16, 1, 1)
    raw_sd["model.dataset_residual_head.dataset_weight"] = torch.randn(4, 4, 16)
    raw_sd["model.dataset_residual_head.dataset_bias"] = torch.randn(4, 4)
    raw_sd["dataset_residual_head.proj.weight"] = torch.randn(16, 16, 1, 1)
    raw_sd["legacy_losses.trace_head.conv.weight"] = torch.randn(1, 16, 1, 1)

    cleaned = prepare_state_dict_for_safetensors(raw_sd)
    assert not any("dataset_residual_head" in k for k in cleaned)
    assert not any("trace_head" in k for k in cleaned)
    assert set(cleaned.keys()) == set(module.state_dict().keys())

    # Lightning on_load_checkpoint drops dataset_residual_head keys for strict load.
    ckpt_dict = {"state_dict": {k: v.clone() for k, v in raw_sd.items()}}
    fresh = LightningModel.get_lightning_model_from_config(cfg).eval()
    fresh.on_load_checkpoint(ckpt_dict)
    assert not any("dataset_residual_head" in k for k in ckpt_dict["state_dict"])
    incompatible = fresh.load_state_dict(ckpt_dict["state_dict"], strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    # Direct Model.load_state_dict pre-hook also ignores dataset_residual_head.* strictly.
    model_sd = {k: v.clone() for k, v in fresh.model.state_dict().items()}
    model_sd["dataset_residual_head.proj.weight"] = torch.randn(16, 16, 1, 1)
    incompatible_m = fresh.model.load_state_dict(model_sd, strict=True)
    assert not incompatible_m.missing_keys and not incompatible_m.unexpected_keys

    # load_lightning_module_from_weights handles safetensors containing stray residual keys.
    from safetensors.torch import save_file

    st_path = tmp_path / "with_residual.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in raw_sd.items()},
        st_path.as_posix(),
    )
    loaded = load_lightning_module_from_weights(
        TopDownCenteredInstanceLightningModule,
        st_path,
        map_location="cpu",
        model_type="centered_instance",
        backbone_type="unet",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    for k, v in module.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)

    # save_safetensors strips them automatically.
    clean_st = tmp_path / "clean.safetensors"
    save_safetensors(clean_st, raw_sd)
    from safetensors import safe_open

    with safe_open(clean_st.as_posix(), framework="pt", device="cpu") as f:
        assert not any("dataset_residual_head" in k for k in f.keys())


# ---------------------------------------------------------------------------
# 5. pose_oks_duplicate_nms & PostprocessConfig
# ---------------------------------------------------------------------------


def test_pose_oks_duplicate_nms_unit_and_reexport():
    assert postproc_pose_nms is pose_oks_duplicate_nms
    assert postproc_apply_nms is apply_pose_oks_nms_to_outputs

    # 3 detections:
    # - 0 (score 0.95): kept
    # - 1 (score 0.85): moderate box overlap (IoU ~ 0.35), nearly identical pose -> suppressed by OKS!
    # - 2 (score 0.80): same box as 1 (IoU ~ 0.35 with 0), far-apart pose -> KEPT!
    boxes = np.array(
        [
            [0.0, 0.0, 100.0, 100.0],
            [30.0, 10.0, 130.0, 110.0],
            [30.0, 10.0, 130.0, 110.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.85, 0.80], dtype=np.float32)
    kpts = np.array(
        [
            [[20.0, 20.0], [50.0, 50.0], [80.0, 80.0], [40.0, 70.0]],
            [[21.0, 20.5], [50.5, 49.5], [79.0, 80.5], [41.0, 70.0]],
            [[110.0, 20.0], [120.0, 50.0], [125.0, 90.0], [115.0, 100.0]],
        ],
        dtype=np.float32,
    )
    pvals = np.full((3, 4), 0.9, dtype=np.float32)

    kept = pose_oks_duplicate_nms(
        boxes,
        scores,
        kpts,
        pvals,
        box_iou_thr=0.60,
        pose_oks_thr=0.65,
        min_box_iou_for_pose_nms=0.20,
        min_kpt_conf=0.25,
        min_shared_kpts=3,
        oks_sigma=0.10,
    )
    # 0 is kept; 1 is suppressed by 0 via Pose-OKS; 2 is distinct from 0 so kept.
    assert kept.tolist() == [0, 2]

    # When fewer than min_shared_kpts pass min_kpt_conf, Pose-OKS does NOT suppress 1
    # (and 2 shares box IoU=1.0 with 1 so 2 gets suppressed by box_iou_thr against 1!).
    low_conf = pvals.copy()
    low_conf[1, 2:] = 0.1
    kept_low = pose_oks_duplicate_nms(
        boxes,
        scores,
        kpts,
        low_conf,
        box_iou_thr=0.60,
        pose_oks_thr=0.65,
        min_box_iou_for_pose_nms=0.20,
        min_kpt_conf=0.25,
        min_shared_kpts=3,
        oks_sigma=0.10,
    )
    assert kept_low.tolist() == [0, 1]

    # Unconditional high box-IoU suppresses even with distinct poses.
    high_iou_boxes = np.array(
        [[0.0, 0.0, 100.0, 100.0], [5.0, 5.0, 100.0, 100.0]], dtype=np.float32
    )
    kept_box = pose_oks_duplicate_nms(
        high_iou_boxes,
        np.array([0.9, 0.8]),
        kpts[[0, 2]],
        pvals[[0, 2]],
        box_iou_thr=0.60,
        pose_oks_thr=0.65,
    )
    assert kept_box.tolist() == [0]

    # Validation errors on PostprocessConfig.
    with pytest.raises(ValueError, match="chirality_prior"):
        PostprocessConfig(chirality_prior="invalid")
    with pytest.raises(ValueError, match="pose_nms_oks_threshold"):
        PostprocessConfig(pose_nms_oks_threshold=1.5)
    with pytest.raises(ValueError, match="pose_nms_oks_sigma"):
        PostprocessConfig(pose_nms_oks_sigma=0.0)


def test_pose_oks_nms_default_off_and_topdown_wiring():
    cfg_default = PostprocessConfig()
    assert cfg_default.pose_nms_oks_threshold is None
    assert cfg_default.chirality_prior == "auto"

    # Build a 2-instance Outputs where instance 1 duplicates instance 0.
    outputs = Outputs(
        pred_keypoints=torch.tensor(
            [
                [
                    [[20.0, 20.0], [50.0, 50.0], [80.0, 80.0], [40.0, 70.0]],
                    [[20.5, 20.5], [50.0, 49.5], [79.5, 80.0], [40.5, 70.0]],
                ]
            ]
        ),
        pred_peak_values=torch.full((1, 2, 4), 0.9),
        pred_bboxes=torch.tensor(
            [[[0.0, 0.0, 100.0, 100.0], [30.0, 10.0, 130.0, 110.0]]]
        ),
        pred_bbox_scores=torch.tensor([[0.95, 0.70]]),
        pred_bbox_classes=torch.tensor([[0, 0]], dtype=torch.long),
        pred_probpose=torch.full((1, 2, 4, 3), 0.8),
        pred_chirality=torch.tensor([[[0.2], [0.8]]]),
        instance_scores=torch.tensor([[0.95, 0.70]]),
    )
    # Default OFF returns exact same object untouched.
    assert apply_pose_oks_nms_to_outputs(outputs, cfg_default) is outputs

    # Enabled suppresses slot 1 and masks all per-instance fields consistently.
    cfg_on = PostprocessConfig(pose_nms_oks_threshold=0.65)
    filtered = apply_pose_oks_nms_to_outputs(outputs, cfg_on)
    assert torch.isfinite(filtered.pred_keypoints[0, 0]).all()
    assert torch.isnan(filtered.pred_keypoints[0, 1]).all()
    assert torch.isnan(filtered.pred_peak_values[0, 1]).all()
    assert torch.isnan(filtered.pred_bboxes[0, 1]).all()
    assert torch.isnan(filtered.pred_bbox_scores[0, 1]).all()
    assert int(filtered.pred_bbox_classes[0, 1]) == -1
    assert torch.isnan(filtered.pred_probpose[0, 1]).all()
    assert torch.isnan(filtered.pred_chirality[0, 1]).all()
    assert torch.isnan(filtered.instance_scores[0, 1]).all()

    # End-to-end TopDownLayer wiring with Pose-NMS on vs off.
    class _ConstantPoseBackend:
        device = "cpu"
        does_baked_postproc = False

        def warmup(self, input_shape):
            pass

        def __call__(self, x):
            b = x.shape[0]
            cm = torch.zeros(b, 4, 16, 16)
            coords = [(4, 4), (8, 8), (12, 12), (6, 11)]
            for k, (cx, cy) in enumerate(coords):
                cm[:, k, cy, cx] = 0.95
            return {
                "CenteredInstanceConfmapsHead": cm,
                "ChiralityHead": torch.full((b, 1), 1.5),
            }

    boxes = torch.tensor([[[10.0, 10.0, 110.0, 110.0], [15.0, 15.0, 115.0, 115.0]]])
    scores = torch.tensor([[0.95, 0.75]])
    kpts = torch.full((1, 2, 4, 2), float("nan"))
    vis = torch.zeros(1, 2, 4)

    img = np.zeros((160, 160, 3), dtype=np.uint8)
    td_off = TopDownLayer(
        centroid_layer=_FakeBBoxStage(boxes, scores, kpts, vis),
        centered_instance_layer=CenteredInstanceLayer(
            backend=_ConstantPoseBackend(),
            output_stride=4,
            max_stride=1,
            postprocess_config=PostprocessConfig(peak_threshold=0.1, refinement="none"),
        ),
        crop_size=(64, 64),
    )
    out_off = td_off.predict(img)
    assert out_off.pred_chirality is not None and out_off.pred_chirality.shape == (
        1,
        2,
        1,
    )
    assert torch.isfinite(out_off.pred_keypoints[0, 0]).all()
    assert torch.isfinite(out_off.pred_keypoints[0, 1]).all()

    td_on = TopDownLayer(
        centroid_layer=_FakeBBoxStage(boxes, scores, kpts, vis),
        centered_instance_layer=CenteredInstanceLayer(
            backend=_ConstantPoseBackend(),
            output_stride=4,
            max_stride=1,
            postprocess_config=PostprocessConfig(
                peak_threshold=0.1,
                refinement="none",
                pose_nms_oks_threshold=0.65,
            ),
        ),
        crop_size=(64, 64),
    )
    out_on = td_on.predict(img)
    assert torch.isfinite(out_on.pred_keypoints[0, 0]).all()
    assert torch.isnan(out_on.pred_keypoints[0, 1]).all()
    assert torch.isnan(out_on.pred_chirality[0, 1]).all()
