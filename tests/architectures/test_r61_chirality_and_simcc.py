"""Round 6.1 unit tests: encoder-tapped class-balanced ChiralityHead (E2) and
SimCC-1D pose head + LightningModule + CenteredInstanceLayer inference (E3).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.model import Model
from sleap_nn.architectures.probpose import compute_chirality_loss
from sleap_nn.architectures.prompt_adapter import TokenSpacePromptAdapter
from sleap_nn.architectures.simcc_head import (
    ProbPoseSimCCHead,
    SimCC1DHead,
    SimCCDecodeStatic,
    parse_simcc_decoder_spec,
)
from sleap_nn.config.model_config import (
    BackboneConfig,
    CenteredInstanceConfig,
    CenteredInstanceConfMapsConfig,
    HeadConfig,
    ModelConfig,
    PretrainedConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.training.lightning_modules import LightningModel

pytest.importorskip("transformers")
pytest.importorskip("timm")

PARTS = ["nose", "left_ear", "right_ear", "tail_base"]
BILATERAL = [["left_ear", "right_ear"]]


def _tiny_dinov3_dir(tmp_path: Path) -> str:
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    return _tiny_dinov3_dir(tmp_path)


def _make_pose_model(
    model_dir: str,
    *,
    vit_decoder: str = "pixshuf_s4",
    output_stride: int = 4,
    chirality_feature_source: str = "encoder",
    chirality_pos_weight: float = 8.0,
    chirality_view_factored: bool = True,
    probpose_head: bool = True,
    probpose_eoks_head: bool = True,
    prompt_channels: int = 5,
) -> Model:
    bb_cfg = PretrainedConfig(
        source="hf",
        model_name=model_dir,
        weights=False,
        mode="decoder",
        output_stride=output_stride,
        max_stride=16,
        vit_decoder=vit_decoder,
        vit_decoder_channels=64,
        vit_detail_skip_channels=16,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        prompt_channels=prompt_channels,
    )
    head_cfg = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(
            part_names=PARTS,
            sigma=3.0,
            output_stride=output_stride,
            probpose_head=probpose_head,
            probpose_eoks_head=probpose_eoks_head,
            chirality_head=True,
            chirality_view_factored=chirality_view_factored,
            chirality_bilateral_pairs=BILATERAL,
            chirality_feature_source=chirality_feature_source,
            chirality_pos_weight=chirality_pos_weight,
            chirality_loss_weight=0.02,
        )
    )
    return Model(
        backbone_type="pretrained",
        backbone_config=OmegaConf.structured(bb_cfg),
        head_configs=OmegaConf.structured(head_cfg),
        model_type="centered_instance",
    )


def test_chirality_config_validation():
    cfg = CenteredInstanceConfMapsConfig(
        part_names=PARTS,
        chirality_head=True,
        chirality_feature_source="encoder",
        chirality_pos_weight=8.0,
    )
    assert cfg.chirality_feature_source == "encoder"
    assert cfg.chirality_pos_weight == 8.0

    with pytest.raises(ValueError, match="chirality_feature_source"):
        CenteredInstanceConfMapsConfig(
            part_names=PARTS, chirality_feature_source="invalid"
        )
    with pytest.raises(ValueError, match="chirality_pos_weight"):
        CenteredInstanceConfMapsConfig(part_names=PARTS, chirality_pos_weight=0.0)


def test_compute_chirality_loss_pos_weight_and_metrics():
    # 1 positive (bottom) and 1 negative (top), both with equal raw BCE (logit=0)
    logits = torch.tensor([[0.0], [0.0]], requires_grad=True)
    targets = torch.tensor([1.0, 0.0])
    valid = torch.tensor([1.0, 1.0])

    loss_w8, m = compute_chirality_loss(logits, targets, valid, pos_weight=8.0)
    # Effective weights [8, 1] normalized by sum=9 -> weighted mean of equal log(2) is still log(2)
    assert math.isclose(float(loss_w8.item()), math.log(2.0), rel_tol=1e-5)
    # Gradient magnitude on positive sample must be exactly 8x negative sample!
    loss_w8.backward()
    g_pos = abs(float(logits.grad[0, 0].item()))
    g_neg = abs(float(logits.grad[1, 0].item()))
    assert math.isclose(g_pos / g_neg, 8.0, rel_tol=1e-5)

    # Check per-class accuracy metrics when positive is predicted correctly and negative wrong
    logits2 = torch.tensor([[2.0], [2.0], [-2.0]])
    targets2 = torch.tensor([1.0, 0.0, 0.0])
    valid2 = torch.tensor([1.0, 1.0, 1.0])
    _, m2 = compute_chirality_loss(logits2, targets2, valid2, pos_weight=8.0)
    assert math.isclose(float(m2["chirality_pos_acc"].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(m2["chirality_neg_acc"].item()), 0.5, abs_tol=1e-6)
    assert math.isclose(float(m2["chirality_acc"].item()), 2.0 / 3.0, abs_tol=1e-6)

    # All-negative batch -> chirality_pos_acc is NaN, chirality_neg_acc is finite
    _, m3 = compute_chirality_loss(
        torch.tensor([[-1.0], [-1.0]]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, 1.0]),
        pos_weight=8.0,
    )
    assert math.isnan(float(m3["chirality_pos_acc"].item()))
    assert math.isclose(float(m3["chirality_neg_acc"].item()), 1.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    "vit_decoder,output_stride",
    [
        ("pixshuf_s4", 4),
        ("simcc_b:128x64", 8),
    ],
)
def test_chirality_encoder_tapping_and_view_factored_swap(
    tmp_path: Path, vit_decoder: str, output_stride: int
):
    model_dir = _tiny_dinov3_dir(tmp_path)
    model = _make_pose_model(
        model_dir,
        vit_decoder=vit_decoder,
        output_stride=output_stride,
        chirality_feature_source="encoder",
    )
    # ChiralityHead must tap encoder hidden_size (32), NOT decoder width!
    hidden = int(model.backbone.hidden_size)
    assert model.chirality_head.mlp[0].in_features == 2 * hidden

    # Prove ChiralityHead reads encoder tokens (not decoder) AND detaches them
    # so chirality BCE never distorts spatial pose gradients on the ViT encoder.
    x = torch.randn(2, 3, 128, 64)
    p = torch.zeros(2, 5, 128, 64)
    model.train()
    outs_tr, bb_out = model(x, prompt=p, return_backbone_outputs=True)
    bb_out["last_tap"].retain_grad()
    outs_tr["ChiralityHead"].sum().backward()
    assert model.chirality_head.mlp[0].weight.grad is not None
    assert model.chirality_head.mlp[0].weight.grad.abs().sum() > 0.0
    assert bb_out["last_tap"].grad is None

    bb_zero_dec = dict(bb_out)
    bb_zero_dec["outputs"] = [torch.zeros_like(t) for t in bb_out["outputs"]]

    model.eval()
    with torch.no_grad():
        out_real = model.forward_heads(bb_out, chirality_prior="negative")
        out_zero_dec = model.forward_heads(bb_zero_dec, chirality_prior="negative")
        assert torch.allclose(
            out_real["ChiralityHead"], out_zero_dec["ChiralityHead"], atol=1e-6
        )

        # Positive chirality_prior must swap bilateral indices [1 <-> 2] exactly
        out_pos = model.forward_heads(bb_out, chirality_prior="positive")
        key = "SimCCCoords" if "SimCCCoords" in out_real else "CenteredInstanceConfmapsHead"
        assert torch.allclose(out_pos[key][:, 1], out_real[key][:, 2], atol=1e-6)
        assert torch.allclose(out_pos[key][:, 2], out_real[key][:, 1], atol=1e-6)
        assert torch.allclose(out_pos[key][:, 0], out_real[key][:, 0], atol=1e-6)
        assert torch.allclose(
            out_pos["ProbPoseHead"][:, 1], out_real["ProbPoseHead"][:, 2], atol=1e-6
        )


def test_simcc_spec_and_bn_folding(tmp_path: Path):
    spec = parse_simcc_decoder_spec("simcc_b:288x192")
    assert spec.variant == "simcc_b"
    assert spec.img_hw == (288, 192)
    assert spec.expected_output_stride == 8
    assert spec.feat_hw(16) == (36, 24)
    assert spec.num_bins_x == 384
    assert spec.num_bins_y == 576

    model_dir = _tiny_dinov3_dir(tmp_path)
    model = _make_pose_model(
        model_dir, vit_decoder="simcc_b:128x64", output_stride=8, prompt_channels=5
    )
    assert isinstance(model.simcc_head, SimCC1DHead)
    assert isinstance(model.simcc_decode, SimCCDecodeStatic)
    assert isinstance(model.probpose_head, ProbPoseSimCCHead)
    assert isinstance(model.backbone.prompt_adapter, TokenSpacePromptAdapter)

    # Randomize BN stats before testing folding parity
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.2)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
    model.eval()
    x = torch.randn(2, 3, 128, 64)
    p = torch.randn(2, 5, 128, 64)
    with torch.no_grad():
        before = model(x, prompt=p, chirality_prior="negative")
    n_folded = model.fuse_bn_for_export()
    assert n_folded == 3
    with torch.no_grad():
        after = model(x, prompt=p, chirality_prior="negative")
    assert torch.allclose(before["SimCCCoords"], after["SimCCCoords"], atol=1e-4)
    assert torch.allclose(before["ChiralityHead"], after["ChiralityHead"], atol=1e-4)


def test_simcc_lightning_train_val_and_inference_layer(tmp_path: Path):
    model_dir = _tiny_dinov3_dir(tmp_path)
    cfg = TrainingJobConfig(
        model_config=ModelConfig(
            backbone_config=BackboneConfig(
                pretrained=PretrainedConfig(
                    source="hf",
                    model_name=model_dir,
                    weights=False,
                    mode="decoder",
                    output_stride=8,
                    max_stride=16,
                    vit_decoder="simcc_b:128x64",
                    vit_decoder_channels=64,
                    vit_detail_skip_channels=16,
                    image_mean=[0.485, 0.456, 0.406],
                    image_std=[0.229, 0.224, 0.225],
                    prompt_channels=0,
                )
            ),
            head_configs=HeadConfig(
                centered_instance=CenteredInstanceConfig(
                    confmaps=CenteredInstanceConfMapsConfig(
                        part_names=PARTS,
                        sigma=3.0,
                        output_stride=8,
                        probpose_head=True,
                        probpose_eoks_head=True,
                        chirality_head=True,
                        chirality_view_factored=True,
                        chirality_bilateral_pairs=BILATERAL,
                        chirality_feature_source="encoder",
                        chirality_pos_weight=8.0,
                        chirality_loss_weight=0.02,
                    )
                )
            ),
        )
    )
    lm = LightningModel.get_lightning_model_from_config(
        config=OmegaConf.structured(cfg)
    )
    assert lm._is_simcc is True
    assert math.isclose(lm._simcc_sigma_bins, 6.0)
    assert math.isclose(lm._chirality_pos_weight, 8.0)

    # Synthetic batch (1 top sample + 1 bottom sample)
    B = 2
    img = torch.randint(0, 255, (B, 1, 3, 128, 64), dtype=torch.uint8)
    # Top view: nose(32, 20), left_ear(22, 35), right_ear(42, 35), tail_base(32, 100)
    # Bottom view: mirror L/R ears
    inst = torch.tensor(
        [
            [[[32.0, 20.0], [22.0, 35.0], [42.0, 35.0], [32.0, 100.0]]],
            [[[32.0, 20.0], [42.0, 35.0], [22.0, 35.0], [32.0, 100.0]]],
        ],
        dtype=torch.float32,
    )
    batch = {
        "instance_image": img,
        "instance": inst,
        "probpose_targets": torch.ones(B, 3, 4, dtype=torch.float32),
        "probpose_mask": torch.ones(B, 4, dtype=torch.float32),
        "video_idx": torch.tensor([0, 0]),
        "frame_idx": torch.tensor([0, 1]),
        "eff_scale": torch.ones(B, dtype=torch.float32),
        "instance_bbox": torch.zeros(B, 1, 4, 2, dtype=torch.float32),
    }

    # Train step + backward: verify finite loss and zero unused parameters
    lm.train()
    loss = lm.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert lm.model.simcc_head.fc_x.weight.grad is not None
    assert lm.model.probpose_head.mlp[0].weight.grad is not None
    assert lm.model.chirality_head.mlp[0].weight.grad is not None

    # Val step
    lm.eval()
    with torch.no_grad():
        lm.validation_step(batch, 0)

    # Native CenteredInstanceLayer inference path (sleap-nn predict)
    layer = CenteredInstanceLayer(
        backend=TorchBackend(lm),
        output_stride=8,
        max_stride=16,
        preprocess_config=PreprocessConfig(ensure_rgb=True),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            dark_blur_sigma=3.0,
            chirality_prior="auto",
        ),
    )
    out = layer.predict(img[:, 0])
    assert out.pred_keypoints.shape == (B, 1, 4, 2)
    assert out.pred_peak_values.shape == (B, 1, 4)
    assert out.pred_probpose is not None and out.pred_probpose.shape == (B, 1, 4, 3)
    assert out.pred_probpose_eoks is not None and out.pred_probpose_eoks.shape == (B, 1, 1)
    assert out.pred_chirality is not None and out.pred_chirality.shape == (B, 1, 1)
    assert torch.isfinite(out.pred_keypoints).all()

    # Check SimCC peak normalization maps a sharp target Gaussian (peak ~ 1/(sqrt(2pi)*6)) -> ~1.0
    # and flat distribution (peak ~ 1/256) -> ~0.06 (< 0.2 threshold -> NaN).
    fake_raw = {
        "SimCCCoords": torch.tensor([[[10.0, 20.0], [30.0, 40.0]]]),
        "SimCCPeakVals": torch.tensor([[1.0 / (math.sqrt(2.0 * math.pi) * 6.0), 0.004]]),
    }
    layer_thr = CenteredInstanceLayer(
        backend=TorchBackend(lm),
        output_stride=8,
        max_stride=16,
        postprocess_config=PostprocessConfig(peak_threshold=0.2, dark_blur_sigma=3.0),
    )
    _, info = layer_thr.preprocess(img[:1, 0])
    decoded = layer_thr.postprocess(fake_raw, info)
    assert torch.isfinite(decoded.pred_keypoints[0, 0, 0]).all()
    assert math.isclose(float(decoded.pred_peak_values[0, 0, 0].item()), 1.0, abs_tol=1e-4)
    assert torch.isnan(decoded.pred_keypoints[0, 0, 1]).all()
    assert float(decoded.pred_peak_values[0, 0, 1].item()) == 0.0
