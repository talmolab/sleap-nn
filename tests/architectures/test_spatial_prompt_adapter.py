"""Unit tests for the zero-initialized spatial prompt adapter (points + edge lines)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.model import Model
from sleap_nn.architectures.prompt_adapter import (
    PromptAugConfig,
    PromptSpec,
    SpatialPromptAdapter,
    augment_prompt_keypoints,
    render_spatial_prompt,
)
from sleap_nn.config.model_config import (
    CenteredInstanceConfMapsConfig,
    CenteredInstanceConfig,
    HeadConfig,
    PretrainedConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.data.instance_cropping import BBoxCropSpec
from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset
from sleap_nn.export.metadata import ExportMetadata, build_base_metadata
from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
from sleap_nn.inference.layers.base import InferenceLayer
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.layers.topdown import TopDownLayer
from sleap_nn.inference.outputs import Outputs
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)

#: Four prompted nodes and one line from p0 (else the p1-p2 midpoint) to p3.
PART_NAMES = ["p0", "p1", "p2", "p3"]
SPEC = PromptSpec.build(PART_NAMES, [[["p0", ["p1", "p2"]], "p3"]])
EDGES = SPEC.edges
PROMPT_PRE = {
    "prompt_mode": "keypoints",
    "prompt_nodes": PART_NAMES,
    "prompt_edges": [[["p0", ["p1", "p2"]], "p3"]],
}


def _tiny_dinov3_dir(tmp_path: Path) -> str:
    """Save a tiny offline RoPE ViT config so tests run fast without Hub access."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("timm")
    cfg = transformers.TimmWrapperConfig(
        architecture="vit_base_patch16_dinov3",
        model_args={
            "dynamic_img_size": True,
            "embed_dim": 32,
            "depth": 2,
            "num_heads": 2,
        },
    )
    out_dir = tmp_path / "tiny_dinov3"
    cfg.save_pretrained(out_dir)
    return out_dir.as_posix()


def _pretrained_cfg(
    model_dir: str,
    *,
    prompt_channels: int = 5,
    prompt_sigma: float = 16.0,
    prompt_vis_power: float = 1.0,
) -> PretrainedConfig:
    return PretrainedConfig(
        source="hf",
        model_name=model_dir,
        weights=False,
        mode="decoder",
        output_stride=4,
        max_stride=32,
        vit_decoder="classic",
        vit_decoder_channels=32,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        prompt_channels=prompt_channels,
        prompt_sigma=prompt_sigma,
        prompt_vis_power=prompt_vis_power,
    )


def _make_prompted_model(
    model_dir: str,
    *,
    prompt_channels: int = 5,
    prompt_vis_power: float = 1.0,
    n_parts: int = 4,
) -> Model:
    bcfg = OmegaConf.structured(
        _pretrained_cfg(
            model_dir,
            prompt_channels=prompt_channels,
            prompt_vis_power=prompt_vis_power,
        )
    )
    hcfg = OmegaConf.structured(
        CenteredInstanceConfig(
            confmaps=CenteredInstanceConfMapsConfig(
                part_names=[f"p{i}" for i in range(n_parts)],
                sigma=2.0,
                output_stride=4,
            )
        )
    )
    return Model(
        backbone_type="pretrained",
        backbone_config=bcfg,
        head_configs=hcfg,
        model_type="centered_instance",
    )


def _make_prompted_lm(
    model_dir: str,
    *,
    prompt_channels: int = 5,
    prompt_vis_power: float = 1.0,
    init_weights: str = "default",
) -> TopDownCenteredInstanceLightningModule:
    bcfg = OmegaConf.structured(
        {
            "pretrained": _pretrained_cfg(
                model_dir,
                prompt_channels=prompt_channels,
                prompt_vis_power=prompt_vis_power,
            )
        }
    )
    hcfg = OmegaConf.structured(
        HeadConfig(
            centered_instance=CenteredInstanceConfig(
                confmaps=CenteredInstanceConfMapsConfig(
                    part_names=PART_NAMES,
                    sigma=2.0,
                    output_stride=4,
                )
            )
        )
    )
    lm = TopDownCenteredInstanceLightningModule(
        model_type="centered_instance",
        backbone_type="pretrained",
        backbone_config=bcfg,
        head_configs=hcfg,
        init_weights=init_weights,
    )
    lm.prompt_spec = SPEC
    return lm


def test_render_spatial_prompt_geometry_and_fallback():
    """Peak locations, visibility scaling, the edge line, its midpoint fallback, NaN safety."""
    kpts = torch.tensor(
        [
            [[64.0, 64.0], [80.0, 50.0], [80.0, 78.0], [192.0, 64.0]],
            [[float("nan"), float("nan")], [80.0, 50.0], [80.0, 78.0], [192.0, 64.0]],
            [[64.0, 64.0], [80.0, 50.0], [80.0, 78.0], [float("nan"), float("nan")]],
        ],
        dtype=torch.float32,
    )
    vis = torch.tensor(
        [
            [0.8, 0.5, 0.9, 0.5],
            [0.0, 0.64, 0.81, 0.25],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    pmap = render_spatial_prompt(kpts, vis, (256, 256), sigma=12.0, edges=EDGES)
    assert pmap.shape == (3, 5, 256, 256)
    assert torch.isfinite(pmap).all()
    assert float(pmap.min()) >= 0.0
    assert float(pmap.max()) <= 1.0 + 1e-6

    # Sample 0: peaks match exact coordinates and visibility weights.
    assert pytest.approx(float(pmap[0, 0, 64, 64]), abs=1e-5) == 0.8
    assert pytest.approx(float(pmap[0, 1, 50, 80]), abs=1e-5) == 0.5
    assert pytest.approx(float(pmap[0, 2, 78, 80]), abs=1e-5) == 0.9
    assert pytest.approx(float(pmap[0, 3, 64, 192]), abs=1e-5) == 0.5
    # Midpoint of the line (128, 64) peaks at sqrt(0.8 * 0.5).
    expected_line0 = float(np.sqrt(0.8 * 0.5))
    assert pytest.approx(float(pmap[0, 4, 64, 128]), abs=1e-5) == expected_line0
    assert float(pmap[0, 4, 200, 128]) < 1e-4

    # Sample 1: p0 missing -> channel 0 is zero, the line starts at the p1-p2 midpoint.
    assert float(pmap[1, 0].abs().max()) == 0.0
    expected_line1 = float(np.sqrt(min(0.64, 0.81) * 0.25))
    assert pytest.approx(float(pmap[1, 4, 64, 136]), abs=1e-5) == expected_line1

    # Sample 2: p3 missing -> channel 3 and the line channel 4 are zero.
    assert float(pmap[2, 3].abs().max()) == 0.0
    assert float(pmap[2, 4].abs().max()) == 0.0

    # Empty batch works without error.
    empty = render_spatial_prompt(
        torch.zeros((0, 4, 2)), torch.zeros((0, 4)), (256, 256), edges=EDGES
    )
    assert empty.shape == (0, 5, 256, 256)


def test_zero_init_identity_parity_square_and_rectangular(tmp_path: Path):
    """Zero-initialized SpatialPromptAdapter guarantees exact identity parity at init."""
    torch.manual_seed(0)
    model = _make_prompted_model(_tiny_dinov3_dir(tmp_path), prompt_channels=5).eval()
    assert model.backbone.prompt_adapter is not None
    assert float(model.backbone.prompt_adapter.proj.weight.detach().abs().max()) == 0.0
    assert float(model.backbone.prompt_adapter.proj.bias.detach().abs().max()) == 0.0

    for hw in ((128, 128), (128, 160)):
        x = torch.rand(2, 3, hw[0], hw[1])
        prompt = torch.rand(2, 5, hw[0], hw[1])
        with torch.no_grad():
            y_no_prompt = model(x)["CenteredInstanceConfmapsHead"]
            y_with_prompt = model(x, prompt=prompt)["CenteredInstanceConfmapsHead"]
            y_packed = model(torch.cat([x, prompt], dim=1))[
                "CenteredInstanceConfmapsHead"
            ]

        assert torch.equal(y_no_prompt, y_with_prompt), f"Zero-init drift on {hw}"
        assert torch.equal(y_no_prompt, y_packed), f"Packed-input drift on {hw}"


def test_prompt_none_equals_zeros_after_training_bias(tmp_path: Path):
    """After training moves proj.bias off zero, prompt=None still equals prompt=zeros."""
    torch.manual_seed(3)
    model = _make_prompted_model(_tiny_dinov3_dir(tmp_path), prompt_channels=5).eval()
    with torch.no_grad():
        model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.15)
        model.backbone.prompt_adapter.proj.bias.normal_(0.0, 0.25)

    x = torch.rand(2, 3, 128, 128)
    zeros = torch.zeros(2, 5, 128, 128)
    nonzero = torch.rand(2, 5, 128, 128)
    with torch.no_grad():
        y_none = model(x)["CenteredInstanceConfmapsHead"]
        y_zeros = model(x, prompt=zeros)["CenteredInstanceConfmapsHead"]
        y_nonzero = model(x, prompt=nonzero)["CenteredInstanceConfmapsHead"]

    torch.testing.assert_close(y_none, y_zeros, atol=1e-6, rtol=0)
    assert float((y_none - y_nonzero).abs().max()) > 1e-3


def test_zero_init_preserved_under_xavier_and_gradients_flow(tmp_path: Path):
    """LightningModel xavier init preserves prompt_adapter zero-init and gradients flow."""
    lm = _make_prompted_lm(
        _tiny_dinov3_dir(tmp_path), prompt_channels=5, init_weights="xavier"
    )
    adapter = lm.model.backbone.prompt_adapter
    assert adapter is not None
    assert float(adapter.proj.weight.detach().abs().max()) == 0.0
    assert float(adapter.proj.bias.detach().abs().max()) == 0.0

    x = torch.rand(2, 3, 128, 128)
    p = torch.rand(2, 5, 128, 128)
    out = lm.model(x, prompt=p)["CenteredInstanceConfmapsHead"]
    loss = out.pow(2).mean()
    loss.backward()
    assert adapter.proj.weight.grad is not None
    assert torch.isfinite(adapter.proj.weight.grad).all()
    assert float(adapter.proj.weight.grad.abs().max()) > 0.0
    assert adapter.proj.bias.grad is not None
    assert float(adapter.proj.bias.grad.abs().max()) > 0.0


def test_prompt_augmentation_dropout_jitter_and_neighbor_swap():
    """Verify dropout rate, jitter spread, neighbor swap, and validation determinism."""
    base = np.array(
        [[60.0, 128.0], [90.0, 100.0], [90.0, 156.0], [200.0, 128.0]],
        dtype=np.float32,
    )
    neighbor = np.array(
        [[[20.0, 30.0], [40.0, 20.0], [40.0, 40.0], [80.0, 30.0]]],
        dtype=np.float32,
    )
    rng = np.random.default_rng(42)

    # Validation mode: exact clean keypoints, vis=1.
    vk, vv = augment_prompt_keypoints(base, (256, 256), rng, apply_aug=False)
    np.testing.assert_allclose(vk, base)
    np.testing.assert_allclose(vv, np.ones(4, dtype=np.float32))

    # Training mode: empirical dropout rate near 0.30 and non-zero jitter.
    cfg = PromptAugConfig(
        dropout_p=0.30, kpt_drop_p=0.0, jitter_sigma=0.06, single_corrupt_p=0.0
    )
    n_trials = 1000
    n_dropped = 0
    dists = []
    for _ in range(n_trials):
        ak, av = augment_prompt_keypoints(
            base, (256, 256), rng, apply_aug=True, aug_cfg=cfg
        )
        if av.sum() == 0:
            n_dropped += 1
            assert np.isnan(ak).all()
        else:
            assert (av > 0).all() and (av <= 1.0).all()
            dists.append(np.hypot(ak[:, 0] - base[:, 0], ak[:, 1] - base[:, 1]))
    drop_frac = n_dropped / n_trials
    assert 0.24 <= drop_frac <= 0.36, f"Expected ~0.30 dropout, got {drop_frac:.3f}"
    median_shift = float(np.median(np.concatenate(dists)))
    assert (
        10.0 <= median_shift <= 30.0
    ), f"Unexpected median jitter shift: {median_shift:.2f} px"

    # Forced single-point neighbor swap lands close to neighbor keypoint.
    cfg_swap = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_p=0.0,
        single_corrupt_p=1.0,
    )
    hits_neighbor = 0
    for _ in range(100):
        ak, _av = augment_prompt_keypoints(
            base,
            (256, 256),
            rng,
            apply_aug=True,
            aug_cfg=cfg_swap,
            neighbor_kpts_crop=neighbor,
        )
        d_nbr = np.hypot(ak[:, 0] - neighbor[0, :, 0], ak[:, 1] - neighbor[0, :, 1])
        if (d_nbr < 25.0).any():
            hits_neighbor += 1
    assert (
        hits_neighbor >= 40
    ), f"Expected frequent neighbor swaps, got {hits_neighbor}/100"


def test_warp_dataset_emits_flipped_prompts_and_schema_merge(tmp_path: Path):
    """WarpCenteredInstanceDataset emits prompt points and swaps mirror partners on flip."""
    import cv2

    # Synthetic 2-instance RGB frame and labels.
    img_path = tmp_path / "frame0.png"
    img = np.full((300, 300, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)

    sk = sio.Skeleton(
        nodes=["view/p0", "view/p1", "view/p2", "view/p3"],
        symmetries=[("view/p1", "view/p2")],
    )
    inst_a = sio.Instance.from_numpy(
        np.array(
            [[100.0, 120.0], [120.0, 100.0], [120.0, 140.0], [180.0, 120.0]],
            dtype=np.float32,
        ),
        skeleton=sk,
    )
    inst_b = sio.Instance.from_numpy(
        np.array(
            [[130.0, 160.0], [150.0, 150.0], [150.0, 175.0], [210.0, 160.0]],
            dtype=np.float32,
        ),
        skeleton=sk,
    )
    vid = sio.Video.from_filename([str(img_path)])
    lf = sio.LabeledFrame(
        video=vid,
        frame_idx=0,
        instances=[inst_a, inst_b],
        bboxes=[
            sio.UserBoundingBox.from_xyxy(
                90, 90, 190, 150, category=sio.Category("body"), instance=inst_a
            ),
            sio.UserBoundingBox.from_xyxy(
                120, 140, 220, 185, category=sio.Category("body"), instance=inst_b
            ),
        ],
    )
    labels = sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[sk])

    # Prompt names match a skeleton's "view/<name>" nodes by their short name.
    assert SPEC.node_index(sk.node_names).tolist() == [0, 1, 2, 3]

    head_cfg = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )
    ds_flip = WarpCenteredInstanceDataset(
        labels=[labels],
        crop_size=256,
        confmap_head_config=head_cfg,
        max_stride=16,
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
        geometric_aug={
            "flip_p": 1.0,
            "rotation_p": 0.0,
            "scale_p": 0.0,
            "translate_p": 0.0,
        },
        apply_aug=True,
        gpu_confmaps=True,
        return_flip=True,
        prompt_spec=SPEC,
        prompt_aug=PromptAugConfig(
            dropout_p=0.0,
            kpt_drop_p=0.0,
            jitter_sigma=0.0,
            jitter_tail_p=0.0,
            single_corrupt_p=0.0,
        ),
    )
    sample = ds_flip[0]
    assert sample["flipped"] is True
    assert sample["prompt_kpts"].shape == (4, 2)
    assert sample["prompt_vis"].shape == (4,)
    np.testing.assert_allclose(
        sample["prompt_kpts"].numpy(),
        sample["instance"].squeeze(0).numpy(),
        atol=1e-4,
    )

    # Verify OmegaConf structured TrainingJobConfig accepts all prompt fields.
    base_cfg = OmegaConf.structured(TrainingJobConfig())
    merged = OmegaConf.merge(
        base_cfg,
        {
            "data_config": {
                "preprocessing": {
                    **PROMPT_PRE,
                    "prompt_sigma": 16.0,
                    "prompt_dropout_p": 0.30,
                    "prompt_vis_power": 2.0,
                }
            },
            "model_config": {
                "backbone_config": {
                    "pretrained": {
                        "prompt_channels": 5,
                        "prompt_sigma": 16.0,
                        "prompt_vis_power": 2.0,
                    }
                }
            },
        },
    )
    assert merged.data_config.preprocessing.prompt_mode == "keypoints"
    assert PromptSpec.from_preprocessing(merged.data_config.preprocessing) == SPEC
    assert merged.data_config.preprocessing.prompt_vis_power == pytest.approx(2.0)
    assert merged.model_config.backbone_config.pretrained.prompt_channels == 5
    assert (
        merged.model_config.backbone_config.pretrained.prompt_vis_power
        == pytest.approx(2.0)
    )


class _FakeBBoxStage1:
    """Stub stage-1 box detector emitting optional keypoints."""

    use_gt_centroids = False
    use_gt_boxes = False
    use_given_boxes = False
    preprocess_config = PreprocessConfig()

    def __init__(
        self,
        kpts: Optional[torch.Tensor],
        vis: Optional[torch.Tensor],
        boxes: Optional[torch.Tensor] = None,
    ):
        self._kpts = kpts
        self._vis = vis
        self._boxes = boxes

    def _to_4d_tensor(self, image):
        return InferenceLayer._to_4d_tensor(image)

    def predict(self, image):
        if self._boxes is None:
            boxes = torch.tensor([[[50.0, 50.0, 210.0, 210.0]]], dtype=torch.float32)
        else:
            boxes = self._boxes
        n = boxes.shape[1]
        centroids = torch.stack(
            [
                0.5 * (boxes[..., 0] + boxes[..., 2]),
                0.5 * (boxes[..., 1] + boxes[..., 3]),
            ],
            dim=-1,
        )
        scores = torch.full((boxes.shape[0], n), 0.95, dtype=torch.float32)
        classes = torch.zeros((boxes.shape[0], n), dtype=torch.long)
        return Outputs(
            pred_centroids=centroids,
            pred_centroid_values=scores,
            pred_bboxes=boxes,
            pred_bbox_scores=scores,
            pred_bbox_classes=classes,
            pred_bbox_keypoints=self._kpts,
            pred_bbox_keypoint_vis=self._vis,
        )


def test_topdown_layer_stage1_to_stage2_prompt_wiring(tmp_path: Path):
    """End-to-end stage-1 -> stage-2 wiring in TopDownLayer passes prompts into stage 2."""
    torch.manual_seed(7)
    lm = _make_prompted_lm(_tiny_dinov3_dir(tmp_path), prompt_channels=5).eval()

    ci_layer = CenteredInstanceLayer(
        backend=TorchBackend(model=lm, device="cpu"),
        output_stride=4,
        max_stride=16,
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(peak_threshold=-1e9, return_confmaps=True),
    )
    assert ci_layer.prompt_channels == 5

    kpts_a = torch.tensor([[[[70.0, 80.0], [90.0, 70.0], [90.0, 95.0], [160.0, 80.0]]]])
    kpts_b = torch.tensor(
        [[[[190.0, 180.0], [170.0, 170.0], [170.0, 195.0], [100.0, 180.0]]]]
    )
    vis_ok = torch.tensor([[[0.9, 0.9, 0.9, 0.9]]])

    img = np.random.default_rng(1).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)

    # 1. At zero-init: prompted Stage 2 matches box-only Stage 2 identically.
    td_box_only = TopDownLayer(
        centroid_layer=_FakeBBoxStage1(None, None),
        centered_instance_layer=ci_layer,
        crop_size=(128, 128),
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
        prompt_spec=SPEC,
    )
    td_prompt_a = TopDownLayer(
        centroid_layer=_FakeBBoxStage1(kpts_a, vis_ok),
        centered_instance_layer=ci_layer,
        crop_size=(128, 128),
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
        prompt_spec=SPEC,
    )
    out_box = td_box_only.predict(img)
    out_pa_zero = td_prompt_a.predict(img)
    torch.testing.assert_close(
        out_box.pred_keypoints, out_pa_zero.pred_keypoints, atol=1e-5, rtol=0
    )
    assert out_pa_zero.pred_bbox_keypoints is not None

    # 2. With non-zero prompt adapter weights: prompting Instance A vs Instance B in the same box
    # produces distinct Stage-2 predictions.
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.3)
    td_prompt_b = TopDownLayer(
        centroid_layer=_FakeBBoxStage1(kpts_b, vis_ok),
        centered_instance_layer=ci_layer,
        crop_size=(128, 128),
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
        prompt_spec=SPEC,
    )
    out_pa = td_prompt_a.predict(img)
    out_pb = td_prompt_b.predict(img)
    diff = float((out_pa.pred_keypoints - out_pb.pred_keypoints).abs().max())
    assert (
        diff > 1e-2
    ), f"Expected distinct predictions for prompt A vs B, got diff={diff}"


def test_prompt_vis_power_train_eval_parity(tmp_path: Path):
    """Train (_prompt_from_batch) and eval (TopDownLayer) apply identical prompt_vis_power."""
    model_dir = _tiny_dinov3_dir(tmp_path)
    kpts = torch.tensor(
        [[[64.0, 64.0], [80.0, 50.0], [80.0, 78.0], [192.0, 64.0]]],
        dtype=torch.float32,
    )
    vis = torch.tensor([[0.5, 0.25, 0.8, 0.4]], dtype=torch.float32)
    X = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    batch = {"prompt_kpts": kpts, "prompt_vis": vis}

    expected_p2 = render_spatial_prompt(
        kpts, vis.clamp(0.0, 1.0).pow(2.0), (128, 128), sigma=16.0, edges=EDGES
    )
    expected_p1 = render_spatial_prompt(kpts, vis, (128, 128), sigma=16.0, edges=EDGES)
    assert float((expected_p2 - expected_p1).abs().max()) > 0.1

    for source_where in ("preprocessing", "backbone"):
        cfg = OmegaConf.structured(TrainingJobConfig())
        cfg.model_config.backbone_config.unet = None
        cfg.model_config.backbone_config.pretrained = _pretrained_cfg(
            model_dir,
            prompt_channels=5,
            prompt_sigma=16.0,
            prompt_vis_power=2.0 if source_where == "backbone" else 1.0,
        )
        cfg.model_config.head_configs.centered_instance = CenteredInstanceConfig(
            confmaps=CenteredInstanceConfMapsConfig(
                part_names=PART_NAMES,
                sigma=2.0,
                output_stride=4,
            )
        )
        for k, v in PROMPT_PRE.items():
            cfg.data_config.preprocessing[k] = v
        cfg.data_config.preprocessing.prompt_vis_power = (
            2.0 if source_where == "preprocessing" else 1.0
        )

        lm = LightningModel.get_lightning_model_from_config(cfg).eval()
        assert lm._prompt_vis_power == pytest.approx(2.0)
        got = lm._prompt_from_batch(batch, X)
        assert got is not None
        torch.testing.assert_close(got, expected_p2, atol=1e-6, rtol=0)

        if source_where == "backbone":
            ci = CenteredInstanceLayer(
                backend=TorchBackend(model=lm, device="cpu"),
                output_stride=4,
                max_stride=16,
                preprocess_config=PreprocessConfig(),
                postprocess_config=PostprocessConfig(peak_threshold=0.0),
            )
            assert ci.prompt_vis_power == pytest.approx(2.0)
            td = TopDownLayer(
                centroid_layer=SimpleNamespace(),
                centered_instance_layer=ci,
                crop_size=(128, 128),
            )
            assert td.prompt_vis_power == pytest.approx(2.0)


def test_export_metadata_prompt_fields_roundtrip(tmp_path: Path):
    """ExportMetadata round-trips optional prompt fields and remains backward-compatible."""
    meta = build_base_metadata(
        export_format="onnx",
        model_type="centered_instance",
        model_name="prompted_pose",
        checkpoint_path="best.ckpt",
        backbone="pretrained",
        n_nodes=4,
        n_edges=0,
        node_names=["nose", "left_ear", "right_ear", "tail_base"],
        edge_inds=[],
        input_scale=1.0,
        input_channels=3,
        output_stride=4,
        crop_size=(128, 128),
        prompt_channels=5,
        prompt_sigma=16.0,
        prompt_vis_power=2.0,
    )
    path = tmp_path / "export_metadata.json"
    meta.save(path)
    loaded = ExportMetadata.load(path)
    assert loaded.prompt_channels == 5
    assert loaded.prompt_sigma == pytest.approx(16.0)
    assert loaded.prompt_vis_power == pytest.approx(2.0)

    # Older metadata JSON without prompt fields loads cleanly with None defaults.
    raw = json.loads(path.read_text())
    for k in ("prompt_channels", "prompt_sigma", "prompt_vis_power"):
        raw.pop(k)
    legacy = ExportMetadata.from_dict(raw)
    assert legacy.prompt_channels is None
    assert legacy.prompt_sigma is None
    assert legacy.prompt_vis_power is None


def test_onnx_2input_export_and_ort_parity_prompted_and_box_only(tmp_path: Path):
    """Two-input ONNX export + ExportedNetwork matches eager PyTorch <1e-4 for prompted & box-only."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.exporters.onnx_precision import cast_onnx_precision
    from sleap_nn.export.wrappers.network import PromptedNetworkONNXWrapper
    from sleap_nn.inference.exported_network import ExportedNetwork

    torch.manual_seed(11)
    model_dir = _tiny_dinov3_dir(tmp_path)
    lm = _make_prompted_lm(model_dir, prompt_channels=5, prompt_vis_power=2.0).eval()
    # Set both weights and bias non-zero to exercise post-training bias parity!
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.25)
        lm.model.backbone.prompt_adapter.proj.bias.normal_(0.0, 0.20)

    export_dir = tmp_path / "prompted_export"
    export_dir.mkdir()
    wrapper = PromptedNetworkONNXWrapper(
        lm.model, head_names=["CenteredInstanceConfmapsHead"]
    ).eval()

    onnx_path = export_to_onnx(
        wrapper,
        export_dir / "model.onnx",
        input_shape=(1, 3, 128, 128),
        input_dtype=torch.float32,
        output_names=["CenteredInstanceConfmapsHead"],
        extra_inputs={"prompt_maps": ((1, 5, 128, 128), torch.float32)},
        verify=True,
        numerical_check=True,
        numerical_atol=1e-4,
        numerical_rtol=1e-4,
    )

    # Verify ONNX graph has 2 inputs with RoPE static H/W and dynamic batch.
    proto = onnx.load(onnx_path.as_posix())
    assert [i.name for i in proto.graph.input] == ["image", "prompt_maps"]
    for vi in proto.graph.input:
        dims = [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
        assert dims[0] == "batch"
        assert dims[2:] == [128, 128]

    # Verify strongly typed FP16 rewrite handles the 2-input graph cleanly.
    typed_fp16, info = cast_onnx_precision(proto, "fp16", scope="backbone/")
    assert info["reduced_nodes"] > 0
    onnx.checker.check_model(typed_fp16, full_check=True)

    meta = build_base_metadata(
        export_format="onnx",
        model_type="centered_instance",
        model_name="prompted_pose",
        checkpoint_path="best.ckpt",
        backbone="pretrained",
        n_nodes=4,
        n_edges=0,
        node_names=["nose", "left_ear", "right_ear", "tail_base"],
        edge_inds=[],
        input_scale=1.0,
        input_channels=3,
        output_stride=4,
        crop_size=(128, 128),
        input_dtype="float32",
        prompt_channels=5,
        prompt_sigma=16.0,
        prompt_vis_power=2.0,
    )
    meta_dict = meta.to_dict()
    meta_dict["network_only"] = True
    meta_dict["output_names"] = ["CenteredInstanceConfmapsHead"]
    (export_dir / "export_metadata.json").write_text(json.dumps(meta_dict))

    exp_net = ExportedNetwork(export_dir, runtime="onnx", device="cpu").eval()
    assert exp_net.prompt_channels == 5
    assert exp_net.prompt_sigma == pytest.approx(16.0)
    assert exp_net.prompt_vis_power == pytest.approx(2.0)

    # Warmup succeeds on 2-input backend without extra_inputs.
    exp_net.backend.warmup((1, 3, 128, 128))

    # Numerical parity for dynamic batch sizes B=1 and B=3 (prompted AND box-only).
    for batch_size in (1, 3):
        imgs_255 = torch.rand(batch_size, 1, 3, 128, 128) * 255.0
        prompts = torch.rand(batch_size, 5, 128, 128)
        with torch.no_grad():
            ref_prompted = lm(imgs_255, prompt=prompts)
            got_prompted = exp_net(imgs_255, prompt=prompts)
            got_packed = exp_net(torch.cat([imgs_255, prompts.unsqueeze(1)], dim=2))
            ref_box = lm(imgs_255)
            got_box = exp_net(imgs_255)

        torch.testing.assert_close(got_prompted, ref_prompted, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_packed, ref_prompted, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_box, ref_box, atol=1e-4, rtol=1e-4)
        assert float((got_prompted - got_box).abs().max()) > 1e-3

    # End-to-end TopDownLayer parity (prompted, box-only, and flip_test=True).
    img = np.random.default_rng(5).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    boxes = torch.tensor(
        [[[40.0, 40.0, 180.0, 180.0], [90.0, 80.0, 230.0, 220.0]]],
        dtype=torch.float32,
    )
    kpts = torch.tensor(
        [
            [
                [[60.0, 70.0], [80.0, 60.0], [80.0, 85.0], [150.0, 70.0]],
                [[210.0, 190.0], [185.0, 175.0], [185.0, 205.0], [115.0, 190.0]],
            ]
        ],
        dtype=torch.float32,
    )
    vis = torch.tensor([[[0.9, 0.5, 0.8, 0.6], [0.4, 0.9, 0.7, 0.95]]])
    flip_idx = torch.tensor([0, 2, 1, 3], dtype=torch.long)

    for use_prompt, flip_test in [(True, False), (False, False), (True, True)]:
        ci_eager = CenteredInstanceLayer(
            backend=TorchBackend(model=lm, device="cpu"),
            output_stride=4,
            max_stride=32,
            preprocess_config=PreprocessConfig(),
            postprocess_config=PostprocessConfig(peak_threshold=-1e9),
            flip_test=flip_test,
            flip_idx=flip_idx if flip_test else None,
        )
        ci_exp = CenteredInstanceLayer(
            backend=TorchBackend(model=exp_net, device="cpu"),
            output_stride=4,
            max_stride=32,
            preprocess_config=PreprocessConfig(),
            postprocess_config=PostprocessConfig(peak_threshold=-1e9),
            flip_test=flip_test,
            flip_idx=flip_idx if flip_test else None,
        )
        assert ci_exp.prompt_channels == 5
        assert ci_exp.prompt_vis_power == pytest.approx(2.0)

        stage1 = _FakeBBoxStage1(
            kpts if use_prompt else None, vis if use_prompt else None, boxes=boxes
        )
        td_eager = TopDownLayer(
            centroid_layer=stage1,
            centered_instance_layer=ci_eager,
            crop_size=(128, 128),
            bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
            prompt_spec=SPEC,
        )
        td_exp = TopDownLayer(
            centroid_layer=stage1,
            centered_instance_layer=ci_exp,
            crop_size=(128, 128),
            bbox_crop=BBoxCropSpec(aspect="square", padding=0.0),
            prompt_spec=SPEC,
        )
        out_e = td_eager.predict(img)
        out_x = td_exp.predict(img)
        torch.testing.assert_close(
            out_x.pred_keypoints, out_e.pred_keypoints, atol=1e-3, rtol=1e-4
        )
        torch.testing.assert_close(
            out_x.pred_peak_values, out_e.pred_peak_values, atol=1e-4, rtol=1e-4
        )


def test_cli_network_only_export_prompted_2input(tmp_path: Path):
    """`sleap-nn export --network-only` writes a 2-input graph + metadata matching eager PyTorch."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from click.testing import CliRunner

    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.inference.exported_network import ExportedNetwork

    torch.manual_seed(17)
    model_dir = _tiny_dinov3_dir(tmp_path)
    cfg = OmegaConf.structured(TrainingJobConfig())
    cfg.data_config.preprocessing.crop_size = 128
    cfg.data_config.preprocessing.ensure_rgb = True
    for k, v in PROMPT_PRE.items():
        cfg.data_config.preprocessing[k] = v
    cfg.data_config.preprocessing.crop_pipeline = "warp"
    cfg.data_config.preprocessing.crop_mode = "bbox"
    cfg.data_config.preprocessing.prompt_sigma = 16.0
    cfg.data_config.preprocessing.prompt_vis_power = 2.0
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = _pretrained_cfg(
        model_dir, prompt_channels=5, prompt_sigma=16.0, prompt_vis_power=2.0
    )
    cfg.model_config.head_configs.centered_instance = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(
            part_names=PART_NAMES,
            sigma=2.0,
            output_stride=4,
        )
    )
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.2)
        lm.model.backbone.prompt_adapter.proj.bias.normal_(0.0, 0.15)

    import lightning as L

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    OmegaConf.save(cfg, run_dir / "training_config.yaml")
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )

    export_dir = tmp_path / "exported"
    res = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(export_dir),
            "--network-only",
            "--input-dtype",
            "float32",
            "--format",
            "onnx",
            "--device",
            "cpu",
        ],
        catch_exceptions=False,
    )
    assert res.exit_code == 0, res.output

    proto = onnx.load((export_dir / "model.onnx").as_posix())
    assert [i.name for i in proto.graph.input] == ["image", "prompt_maps"]
    meta = ExportMetadata.load(export_dir / "export_metadata.json")
    assert meta.prompt_channels == 5
    assert meta.prompt_sigma == pytest.approx(16.0)
    assert meta.prompt_vis_power == pytest.approx(2.0)

    exp_net = ExportedNetwork(export_dir, runtime="onnx", device="cpu").eval()
    imgs = torch.rand(2, 1, 3, 128, 128) * 255.0
    prompts = torch.rand(2, 5, 128, 128)
    with torch.no_grad():
        torch.testing.assert_close(
            exp_net(imgs, prompt=prompts),
            lm(imgs, prompt=prompts),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(exp_net(imgs), lm(imgs), atol=1e-4, rtol=1e-4)


def test_tensorrt_backend_multi_input_chunking_and_zero_fallback():
    """TensorRTBackend chunks secondary inputs alongside primary inputs and zero-fills omitted ones."""
    from sleap_nn.inference.layers.backends.tensorrt_backend import TensorRTBackend

    backend = object.__new__(TensorRTBackend)
    backend._max_batch = 2
    seen: list[tuple[int, Optional[int], float]] = []

    def _fake_run(x: torch.Tensor, extra_inputs=None):
        p = extra_inputs["prompt_maps"] if extra_inputs else None
        seen.append(
            (
                x.shape[0],
                None if p is None else p.shape[0],
                0.0 if p is None else float(p.mean()),
            )
        )
        out = x.mean(dim=1, keepdim=True) + (
            0.0 if p is None else p.mean(dim=1, keepdim=True)
        )
        return {"CenteredInstanceConfmapsHead": out}

    backend._run = _fake_run
    x = torch.ones(5, 3, 16, 16)
    p = torch.arange(5, dtype=torch.float32).view(5, 1, 1, 1).expand(5, 5, 16, 16)

    out = backend(x, extra_inputs={"prompt_maps": p})
    assert [s[0] for s in seen] == [2, 2, 1]
    assert [s[1] for s in seen] == [2, 2, 1]
    expected = x.mean(dim=1, keepdim=True) + p.mean(dim=1, keepdim=True)
    torch.testing.assert_close(out["CenteredInstanceConfmapsHead"], expected)


def test_part_peak_threshold_abstention():
    """peak_threshold abstains (NaN coords, 0 score) strictly below confmap peak and preserves >= threshold."""
    # 3 part channels: peak=0.25 (abstain @ 0.30 & 0.40), peak=0.35 (keep @ 0.30, abstain @ 0.40),
    # peak=0.75 (keep @ both).
    H, W = 32, 32
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    centers = [(8.0, 10.0, 0.25), (16.0, 14.0, 0.35), (24.0, 20.0, 0.75)]
    cms = torch.stack(
        [
            amp * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.5**2))
            for cx, cy, amp in centers
        ],
        dim=0,
    ).unsqueeze(
        0
    )  # (1, 3, H, W)

    class _StaticConfmapModel(torch.nn.Module):
        def forward(self, x):
            return cms

    dummy_crop = torch.zeros((1, 3, H * 4, W * 4), dtype=torch.float32)

    for thr, expected_valid in [
        (0.30, [False, True, True]),
        (0.40, [False, False, True]),
    ]:
        for refinement in ("dark", "none"):
            layer = CenteredInstanceLayer(
                backend=TorchBackend(model=_StaticConfmapModel(), device="cpu"),
                output_stride=4,
                max_stride=4,
                preprocess_config=PreprocessConfig(),
                postprocess_config=PostprocessConfig(
                    peak_threshold=thr, refinement=refinement
                ),
            )
            out = layer.predict(dummy_crop)
            pts = out.pred_keypoints[0, 0]  # (3, 2)
            vals = out.pred_peak_values[0, 0]  # (3,)
            for ch_idx, should_keep in enumerate(expected_valid):
                cx, cy, amp = centers[ch_idx]
                if should_keep:
                    assert torch.isfinite(pts[ch_idx]).all()
                    assert float(pts[ch_idx, 0]) == pytest.approx(cx * 4.0, abs=0.5)
                    assert float(pts[ch_idx, 1]) == pytest.approx(cy * 4.0, abs=0.5)
                    assert float(vals[ch_idx]) == pytest.approx(amp, abs=1e-5)
                else:
                    assert torch.isnan(pts[ch_idx]).all()
                    assert float(vals[ch_idx]) == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for GPU overhead test"
)
def test_gpu_prompt_overhead_minimal():
    """Prompt rendering + zero-init Conv2d adapter adds <0.15 ms/crop on GPU."""
    import time

    device = torch.device("cuda")
    adapter = (
        SpatialPromptAdapter(in_channels=5, embed_dim=768, patch_size=16)
        .to(device)
        .eval()
    )
    B = 32
    kpts = torch.rand(B, 4, 2, device=device) * 256.0
    vis = torch.rand(B, 4, device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            p = render_spatial_prompt(kpts, vis, (256, 256), sigma=16.0, edges=EDGES)
            _ = adapter(p)
    torch.cuda.synchronize()
    iters = 100
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(iters):
            p = render_spatial_prompt(kpts, vis, (256, 256), sigma=16.0, edges=EDGES)
            _ = adapter(p)
    torch.cuda.synchronize()
    ms_per_crop = (time.perf_counter() - t0) * 1000.0 / (iters * B)
    assert (
        ms_per_crop < 0.15
    ), f"Prompt render + adapter too slow: {ms_per_crop:.4f} ms/crop"


def _tiny_hf_vit_dir(tmp_path: Path, family: str) -> str:
    """A tiny randomly initialised Hugging Face ViT config (no download)."""
    transformers = pytest.importorskip("transformers")
    kw = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=224,
    )
    if family == "clip":
        cfg = transformers.CLIPVisionConfig(**kw)
    elif family == "siglip":
        cfg = transformers.SiglipVisionConfig(**kw)
    else:
        cfg = transformers.ViTConfig(**kw)
    out_dir = tmp_path / f"tiny_{family}"
    cfg.save_pretrained(out_dir)
    return out_dir.as_posix()


@pytest.mark.parametrize("family", ["vit", "clip", "siglip"])
def test_prompt_reaches_hf_vit_families(tmp_path: Path, family: str):
    """The prompt changes the output and trains the adapter on every HF family.

    CLIP and SigLIP name the module `embeddings.patch_embedding` (ViT, DINOv2:
    `embeddings.patch_embeddings`); the prompt used to be dropped there.
    """
    torch.manual_seed(0)
    model = _make_prompted_model(_tiny_hf_vit_dir(tmp_path, family))
    adapter = model.backbone.prompt_adapter
    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_(0.0, 0.1)
    x = torch.rand(2, 3, 64, 64)
    prompt = torch.rand(2, 5, 64, 64)
    plain = model(x)["CenteredInstanceConfmapsHead"]
    prompted = model(x, prompt=prompt)["CenteredInstanceConfmapsHead"]
    assert (prompted - plain).abs().max() > 1e-4
    prompted.pow(2).mean().backward()
    for p in adapter.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_prompt_channels_refused_without_a_patch_embedding_module(
    tmp_path: Path, monkeypatch
):
    """An HF encoder the prompt cannot be added to is an error, not a no-op."""
    from sleap_nn.architectures.pretrained import PretrainedBackbone

    monkeypatch.setattr(PretrainedBackbone, "_hf_patch_embedding", lambda self: None)
    with pytest.raises(ValueError, match="no embeddings.patch_embeddings"):
        _make_prompted_model(_tiny_hf_vit_dir(tmp_path, "vit"))


@pytest.mark.parametrize("family", ["clip", "siglip"])
def test_prompted_onnx_export_keeps_the_prompt_input_on_hf_vit_families(
    tmp_path: Path, family: str
):
    """The two-input export of a CLIP / SigLIP prompted model uses `prompt_maps`.

    With the prompt dropped (the former patch-embedding lookup) the exporter
    pruned the unused input although the metadata asks for it.
    """
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.wrappers.network import PromptedNetworkONNXWrapper

    torch.manual_seed(3)
    model = _make_prompted_model(_tiny_hf_vit_dir(tmp_path, family)).eval()
    with torch.no_grad():
        for p in model.backbone.prompt_adapter.parameters():
            p.normal_(0.0, 0.1)
    wrapper = PromptedNetworkONNXWrapper(
        model, head_names=["CenteredInstanceConfmapsHead"]
    ).eval()
    path = export_to_onnx(
        wrapper,
        tmp_path / "model.onnx",
        input_shape=(1, 3, 64, 64),
        input_dtype=torch.float32,
        output_names=["CenteredInstanceConfmapsHead"],
        extra_inputs={"prompt_maps": ((1, 5, 64, 64), torch.float32)},
        verify=True,
    )
    proto = onnx.load(path.as_posix())
    assert [i.name for i in proto.graph.input] == ["image", "prompt_maps"]
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    image = np.random.default_rng(0).random((2, 3, 64, 64)).astype(np.float32)
    zeros = np.zeros((2, 5, 64, 64), np.float32)
    prompt = np.random.default_rng(1).random((2, 5, 64, 64)).astype(np.float32)
    plain = sess.run(None, {"image": image, "prompt_maps": zeros})[0]
    prompted = sess.run(None, {"image": image, "prompt_maps": prompt})[0]
    assert np.abs(prompted - plain).max() > 1e-4
    with torch.no_grad():
        eager = wrapper(torch.from_numpy(image), torch.from_numpy(prompt))
    if isinstance(eager, dict):
        eager = eager["CenteredInstanceConfmapsHead"]
    elif isinstance(eager, (tuple, list)):
        eager = eager[0]
    np.testing.assert_allclose(prompted, eager.numpy(), atol=1e-4, rtol=1e-4)
