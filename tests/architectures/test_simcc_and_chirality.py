"""The encoder-fed, class-weighted ChiralityHead and the SimCC-1D pose head.

The tests that build a ViT need the `backbones` extra (they skip without it) and run
in CI's pretrained-backbones job.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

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
    make_simcc_gaussian_targets,
    parse_simcc_decoder_spec,
    simcc_confmaps,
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
from sleap_nn.inference.node_filter import slice_model_nodes
from sleap_nn.training.distillation import attach_distillation
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)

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


def _simcc_module(tmp_path: Path, **trainer_options):
    """A tiny SimCC training module for 128x64 crops."""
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
    cfg = OmegaConf.structured(cfg)
    for key, value in trainer_options.items():
        OmegaConf.update(cfg, f"trainer_config.{key}", value)
    return LightningModel.get_lightning_model_from_config(config=cfg)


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
    # 1 positive and 1 negative sample, both with equal raw BCE (logit=0)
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
        key = (
            "SimCCCoords"
            if "SimCCCoords" in out_real
            else "CenteredInstanceConfmapsHead"
        )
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
    lm = _simcc_module(tmp_path)
    assert lm._is_simcc is True
    assert math.isclose(lm._simcc_sigma_bins, 6.0)
    # The decoder is told the sigma, so it undoes the truncation at the borders.
    assert lm.model.simcc_decode.border_shift_x is not None
    assert not any("border_shift" in key for key in lm.state_dict())
    assert math.isclose(lm._chirality_pos_weight, 8.0)

    # Synthetic batch (1 sample of each handedness)
    B = 2
    img = torch.randint(0, 255, (B, 1, 3, 128, 64), dtype=torch.uint8)
    # First sample: nose(32, 20), left_ear(22, 35), right_ear(42, 35), tail_base(32, 100)
    # Second sample: L/R ears mirrored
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

    # Val step, collecting predictions for the epoch-end evaluation: scored and
    # thresholded as at inference (an untrained model's flat peaks are dropped).
    lm.eval()
    lm._collect_val_predictions = True
    with torch.no_grad():
        lm.validation_step(batch, 0)
    assert len(lm.val_predictions) == len(lm.val_ground_truth) == B
    for pred in lm.val_predictions:
        kept = ~torch.isnan(torch.as_tensor(pred["pred_peaks"])).any(-1)
        scores = torch.as_tensor(pred["pred_scores"])
        assert (scores[kept] >= 0.2).all() and (scores[~kept] == 0).all()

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
    assert out.pred_probpose_eoks is not None and out.pred_probpose_eoks.shape == (
        B,
        1,
        1,
    )
    assert out.pred_chirality is not None and out.pred_chirality.shape == (B, 1, 1)
    assert torch.isfinite(out.pred_keypoints).all()

    # Check SimCC peak normalization maps a sharp target Gaussian (peak ~ 1/(sqrt(2pi)*6)) -> ~1.0
    # and flat distribution (peak ~ 1/256) -> ~0.06 (< 0.2 threshold -> NaN).
    fake_raw = {
        "SimCCCoords": torch.tensor([[[10.0, 20.0], [30.0, 40.0]]]),
        "SimCCPeakVals": torch.tensor(
            [[1.0 / (math.sqrt(2.0 * math.pi) * 6.0), 0.004]]
        ),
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
    assert math.isclose(
        float(decoded.pred_peak_values[0, 0, 0].item()), 1.0, abs_tol=1e-4
    )
    assert torch.isnan(decoded.pred_keypoints[0, 0, 1]).all()
    assert float(decoded.pred_peak_values[0, 0, 1].item()) == 0.0


def test_simcc_confmaps_match_the_training_gaussian():
    sigma_bins, split = 6.0, 2.0
    x, y = 20.0, 48.0
    logits_x = -((torch.arange(128.0) - x * split) ** 2) / (2 * sigma_bins**2)
    logits_y = -((torch.arange(256.0) - y * split) ** 2) / (2 * sigma_bins**2)
    cms = simcc_confmaps(
        logits_x[None, None], logits_y[None, None], split, sigma_bins, stride=2
    )
    assert cms.shape == (1, 1, 64, 32)
    assert math.isclose(float(cms.max()), 1.0, rel_tol=1e-3)
    row, col = divmod(int(cms.argmax()), 32)
    assert (col * 2, row * 2) == (x, y)


@pytest.mark.parametrize("sigma", [1.0, 5.0, 12.0])
@pytest.mark.parametrize("split", [1.0, 2.0, 3.0])
def test_simcc_decodes_the_training_target_everywhere(sigma, split):
    """A model that predicts its target exactly is exact up to the crop borders."""
    h, w = 320, 192
    fracs = torch.cat([torch.linspace(0, 1, 401)[:-1], torch.tensor([0.9999])])
    gt = torch.stack([fracs * w, fracs * h], dim=-1)[None]
    tx, ty = make_simcc_gaussian_targets(
        gt, img_hw=(h, w), split_ratio=split, sigma_bins=sigma * split
    )
    logits = tx.clamp_min(1e-30).log(), ty.clamp_min(1e-30).log()
    decode = SimCCDecodeStatic(img_hw=(h, w), split_ratio=split)
    plain = decode(*logits)[0]
    decode.set_target_sigma(sigma * split)
    coords, _, prob_x, _ = decode(*logits)
    assert float((coords - gt).abs().max()) < 0.1
    # Far from the borders the correction changes nothing.
    middle = (gt > 5 * sigma) & (gt < torch.tensor([w, h]) - 5 * sigma)
    assert torch.allclose(coords[middle], plain[middle], atol=1e-3)
    assert torch.allclose(prob_x, tx, atol=1e-5)

    # Predictions past the targets' range are clipped to the crop; NaN stays NaN.
    logits = torch.zeros(1, 2, round(w * split)), torch.zeros(1, 2, round(h * split))
    logits[0][0, 0, 0] = logits[1][0, 0, -1] = 100.0
    logits[0][0, 1] = float("nan")
    coords = decode(*logits)[0]
    assert torch.allclose(coords[0, 0], torch.tensor([0.0, float(h)]), atol=1e-3)
    assert torch.isnan(coords[0, 1, 0]) and torch.isfinite(coords[0, 1, 1])


def test_bare_model_decodes_simcc_keypoints_at_the_borders(tmp_path: Path):
    """The border correction needs no training module around the model."""
    h, w = 128, 64
    model = _make_pose_model(
        _tiny_dinov3_dir(tmp_path),
        vit_decoder=f"simcc_b:{h}x{w}",
        output_stride=8,
        prompt_channels=0,
        chirality_view_factored=False,  # no left/right swap by the untrained head
    ).eval()
    gt = torch.tensor([[[0.0, 0.0], [w - 1.0, h - 1.0], [2.0, h - 3.0], [30.0, 60.0]]])
    target = make_simcc_gaussian_targets(
        gt, img_hw=(h, w), split_ratio=2.0, sigma_bins=6.0
    )
    # A head that predicts its training target (sigma 3 px) exactly.
    logits = tuple(t.clamp_min(1e-30).log() for t in target)
    model.simcc_head.forward = lambda feat: logits
    with torch.no_grad():
        coords = model(torch.zeros(1, 3, h, w))["SimCCCoords"]
    assert torch.allclose(coords, gt, atol=0.1)


@pytest.mark.parametrize("sigma_bins", [0.0, 0.1, 0.4, 0.5, 0.6])
def test_simcc_narrow_targets_are_not_bent(sigma_bins):
    """A target narrower than a bin has no invertible mean: no made-up shifts."""
    h, w = 64, 48
    logits = torch.randn(1, 50, 2 * w) * 8, torch.randn(1, 50, 2 * h) * 8
    decode = SimCCDecodeStatic(img_hw=(h, w), split_ratio=2.0)
    plain = decode(*logits)[0]
    decode.set_target_sigma(sigma_bins)
    coords = decode(*logits)[0]
    size = torch.tensor([w, h])
    middle = (plain > 5) & (plain < size - 5)
    assert middle.any()
    assert torch.allclose(coords[middle], plain[middle], atol=0.02)
    if sigma_bins < 0.5:
        assert torch.equal(coords, plain)


def _chirality_logger():
    """A stand-in for the module with its chirality logging; returns it and the log."""
    logged = {}
    module = SimpleNamespace(
        model=SimpleNamespace(chirality_head=object()),
        device=torch.device("cpu"),
        trainer=SimpleNamespace(world_size=1),
        _epoch_chirality={},
        _log_epoch=lambda key, value: None,
        log=lambda key, value, **kw: logged.__setitem__(key, value),
    )
    for name in ("_log_chirality_metrics", "_log_epoch_chirality"):
        method = getattr(TopDownCenteredInstanceLightningModule, name)
        setattr(module, name, method.__get__(module))
    return module, logged


def test_chirality_class_accuracies_are_pooled_over_the_epoch():
    module, logged = _chirality_logger()
    # Logits > 0 predict positive; the last batch has no valid sample.
    for logits, targets, valid in (
        ([1.0, 1.0, -1.0], [1.0, 0.0, 0.0], [1, 1, 1]),
        ([-1.0, -1.0, -1.0], [0.0, 0.0, 1.0], [1, 1, 0]),
        ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0, 0, 0]),
    ):
        _, metrics = compute_chirality_loss(
            torch.tensor(logits), torch.tensor(targets), torch.tensor(valid)
        )
        module._log_chirality_metrics("val", metrics)
    module._log_epoch_chirality("val")
    assert logged == {"val/chirality_pos_acc": 1.0, "val/chirality_neg_acc": 0.75}

    # The next epoch starts from zero, and a class it does not have is not logged.
    logged.clear()
    _, metrics = compute_chirality_loss(
        torch.ones(2), torch.zeros(2), torch.ones(2, dtype=torch.bool)
    )
    module._log_chirality_metrics("val", metrics)
    module._log_epoch_chirality("val")
    assert logged == {"val/chirality_neg_acc": 0.0}


def test_chirality_logging_is_the_same_on_every_rank():
    """A rank without samples still joins the reduction and logs the same keys."""
    module, logged = _chirality_logger()
    other_rank = torch.tensor([[3.0, 0.0], [4.0, 0.0]])
    module.trainer = SimpleNamespace(
        world_size=2,
        strategy=SimpleNamespace(reduce=lambda x, reduce_op: x + other_rank),
    )
    module._log_epoch_chirality("train")
    assert logged == {"train/chirality_pos_acc": 0.75}


def test_simcc_visualization(tmp_path: Path):
    lm = _simcc_module(tmp_path).eval()
    sample = {
        "instance_image": torch.randint(0, 255, (1, 3, 128, 64), dtype=torch.uint8),
        "instance": torch.rand(1, 1, 4, 2) * 60,
        "instance_bbox": torch.zeros(1, 1, 4, 2),
    }
    with torch.no_grad():
        data = lm.get_visualization_data(sample)
    assert data.pred_confmaps.shape == (64, 32, 4)
    assert data.output_scale == 0.5


def test_simcc_rejects_what_it_does_not_support(tmp_path: Path):
    lm = _simcc_module(tmp_path).eval()
    # Another crop size would decode to coordinates of the wrong crop.
    with pytest.raises(ValueError, match="128x64 .* got 256x128"):
        lm.model(torch.rand(1, 3, 256, 128))
    # Options that need confidence maps.
    with pytest.raises(ValueError, match="SimCC"):
        attach_distillation(lm, {"stage": 2, "teacher": None})
    with pytest.raises(ValueError, match="SimCC"):
        slice_model_nodes(lm.model, "centered_instance", [0, 1])
    layer = CenteredInstanceLayer(
        backend=TorchBackend(lm), output_stride=8, max_stride=16, flip_test=True
    )
    with pytest.raises(ValueError, match="SimCC"):
        layer.predict(torch.randint(0, 255, (1, 3, 128, 64), dtype=torch.uint8))
    with pytest.raises(ValueError, match="dataset_residual_rank"):
        _simcc_module(tmp_path, dataset_residual_rank=2)


@pytest.mark.parametrize(
    "vit_decoder,output_stride,match",
    [("simcc_b:128x64", 4, "output_stride=8"), ("simcc_b:120x64", 8, "multiple")],
)
def test_simcc_geometry_checks(tmp_path: Path, vit_decoder, output_stride, match):
    with pytest.raises(ValueError, match=match):
        _make_pose_model(
            _tiny_dinov3_dir(tmp_path),
            vit_decoder=vit_decoder,
            output_stride=output_stride,
        )


def test_simcc_trains_and_reloads(config, tmp_path: Path):
    """The real trainer, with pictures and epoch-end evaluation, then the loaders."""
    import click

    from sleap_nn.export.cli import _load_lightning_model
    from sleap_nn.inference.loaders import _load_lightning_module
    from sleap_nn.training.model_trainer import ModelTrainer

    cfg = config.copy()
    pre = cfg.data_config.preprocessing
    pre.ensure_rgb = True
    pre.crop_size = 64
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = {
        "model_name": _tiny_dinov3_dir(tmp_path),
        "weights": False,
        "mode": "decoder",
        "output_stride": 8,
        "max_stride": 16,
        "vit_decoder": "simcc_b:64x64",
        "vit_decoder_channels": 32,
        "vit_detail_skip_channels": 16,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.25, 0.25, 0.25],
    }
    head = cfg.model_config.head_configs.centered_instance.confmaps
    head.output_stride = 8
    tc = cfg.trainer_config
    tc.trainer_accelerator = "cpu"
    tc.max_epochs = 1
    tc.min_train_steps_per_epoch = 2
    tc.train_steps_per_epoch = 2
    tc.train_data_loader.batch_size = 2
    tc.optimizer = {"lr": 1e-3}
    tc.save_ckpt = True
    tc.ckpt_dir = str(tmp_path)
    tc.run_name = "simcc"
    tc.visualize_preds_during_training = True
    tc.eval = {"enabled": True, "frequency": 1}

    ModelTrainer.get_model_trainer_from_config(cfg).train()
    run = tmp_path / "simcc"
    assert (run / "best.ckpt").exists()
    assert list((run / "viz").glob("*.png"))

    module, saved, _ = _load_lightning_module(
        TopDownCenteredInstanceLightningModule,
        str(run),
        model_type="centered_instance",
        device="cpu",
    )
    with torch.no_grad():
        out = module.model.eval()(torch.rand(2, 3, 64, 64))
    assert out["SimCCCoords"].shape == (2, 2, 2)
    assert "CenteredInstanceConfmapsHead" not in out
    with pytest.raises(click.ClickException, match="SimCC"):
        _load_lightning_model(
            model_type="centered_instance",
            backbone_type="pretrained",
            cfg=saved,
            ckpt_path=run / "best.ckpt",
            device="cpu",
        )
