"""Tests for hierarchical CNN / UNet spatial prompts, DETR backbones, and keypoint-aware BoxDistiller."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.detr import (
    DETR_BACKBONES,
    UNetDetrBackbone,
)
from sleap_nn.architectures.model import Model
from sleap_nn.architectures.prompt_adapter import HierarchicalPromptAdapter
from sleap_nn.architectures.unet import UNet
from sleap_nn.config.data_config import check_spatial_crop_options
from sleap_nn.config.get_config import get_head_configs
from sleap_nn.config.model_config import (
    DetrKeypointsConfig,
    UNetConfig,
)
from sleap_nn.data.bboxes import SetTargetEncoder
from sleap_nn.training.distillation import BoxDistiller, attach_distillation
from sleap_nn.training.lightning_modules import BBoxDetrLightningModule


def test_unet_hierarchical_prompt_adapter_parity_and_grads():
    """UNet prompt adapter preserves identity at init, prompt=None==zeros, and receives grads."""
    torch.manual_seed(0)
    cfg = OmegaConf.structured(
        UNetConfig(
            in_channels=3,
            filters=16,
            filters_rate=1.5,
            max_stride=16,
            output_stride=4,
            prompt_channels=10,
        )
    )
    unet = UNet.from_config(cfg).eval()
    assert isinstance(unet.prompt_adapter, HierarchicalPromptAdapter)

    x = torch.rand(2, 3, 64, 64)
    p = torch.rand(2, 10, 64, 64)
    with torch.no_grad():
        out_none = unet(x)
        out_prompt = unet(x, prompt=p)
    torch.testing.assert_close(out_none["outputs"][-1], out_prompt["outputs"][-1])

    # Perturb weights and bias: prompt=None must still match prompt=zeros exactly.
    with torch.no_grad():
        unet.prompt_adapter.input_proj.weight.normal_(0, 0.1)
        unet.prompt_adapter.input_proj.bias.normal_(0, 0.1)
        for proj in unet.prompt_adapter.pyramid_projs:
            proj.weight.normal_(0, 0.1)
            proj.bias.normal_(0, 0.1)
        out_none_after = unet(x)
        out_zeros = unet(x, prompt=torch.zeros_like(p))
        out_nonzero = unet(x, prompt=p)
    torch.testing.assert_close(
        out_none_after["outputs"][-1], out_zeros["outputs"][-1], atol=1e-5, rtol=1e-5
    )
    assert not torch.allclose(out_zeros["outputs"][-1], out_nonzero["outputs"][-1])

    # Backward passes nonzero gradients into both input_proj and pyramid_projs.
    unet.train()
    out = unet(x, prompt=p)
    loss = out["outputs"][-1].sum()
    loss.backward()
    assert unet.prompt_adapter.input_proj.weight.grad.abs().sum() > 0
    assert any(
        proj.weight.grad.abs().sum() > 0 for proj in unet.prompt_adapter.pyramid_projs
    )


def test_validate_prompt_config_accepts_unet():
    """validate_prompt_config checks prompt_channels on unet as well as pretrained."""
    cfg = OmegaConf.create(
        {
            "data_config": {
                "preprocessing": {
                    "crop_pipeline": "warp",
                    "crop_mode": "bbox",
                    "prompt_mode": "keypoints_neighbors",
                    "prompt_nodes": ["nose", "earL", "earR", "tailbase"],
                    "prompt_edges": [["nose", "tailbase"]],
                }
            },
            "model_config": {
                "backbone_config": {"unet": {"prompt_channels": 10}},
                "head_configs": {
                    "centered_instance": {
                        "confmaps": {"part_names": ["nose", "earL", "earR", "tailbase"]}
                    }
                },
            },
        }
    )
    check_spatial_crop_options(cfg)


def test_unet_detr_backbone_and_4kp_box_distiller(tmp_path):
    """UNetDetrBackbone + 4-keypoint BoxDistiller (with DN enabled & empty frames)."""
    assert "unet" in DETR_BACKBONES

    def _make_detr_cfg(part_names, filters=16, dn=True):
        hc = OmegaConf.structured(get_head_configs("bbox_detr"))
        hc.bbox_detr.detr.update(
            categories=["animal"],
            hidden_dim=32,
            num_queries=12,
            group_detr=1,
            dec_layers=2,
            sa_nheads=2,
            ca_nheads=4,
            dim_feedforward=64,
            num_select=10,
            dn_enabled=dn,
            keypoints=DetrKeypointsConfig(
                part_names=list(part_names),
                visibility_threshold=0.3,
            ),
        )
        bb = OmegaConf.structured(
            UNetConfig(
                in_channels=3,
                filters=filters,
                filters_rate=1.5,
                max_stride=32,
                output_stride=16,
            )
        )
        return bb, hc

    t_bb, t_hc = _make_detr_cfg(
        ["nose", "earL", "earR", "tailbase"], filters=16, dn=False
    )
    torch.manual_seed(1)
    teacher_model = Model("unet", t_bb, t_hc.bbox_detr, "bbox_detr").eval()
    t_dir = tmp_path / "teacher"
    t_dir.mkdir()
    t_full_cfg = OmegaConf.create(
        {
            "model_config": {
                "backbone_config": {"unet": OmegaConf.to_container(t_bb)},
                "head_configs": {"bbox_detr": OmegaConf.to_container(t_hc.bbox_detr)},
            },
            "data_config": {"preprocessing": {"scale": 1.0}},
        }
    )
    OmegaConf.save(t_full_cfg, t_dir / "training_config.yaml")
    torch.save(
        {
            "state_dict": {
                f"model.{k}": v for k, v in teacher_model.state_dict().items()
            }
        },
        t_dir / "best.ckpt",
    )

    # Student has reordered part names and dn_enabled=True!
    s_bb, s_hc = _make_detr_cfg(
        ["tailbase", "nose", "earR", "earL"], filters=12, dn=True
    )
    student = BBoxDetrLightningModule(
        model_type="bbox_detr",
        backbone_type="unet",
        backbone_config=OmegaConf.create({"unet": OmegaConf.to_container(s_bb)}),
        head_configs=s_hc,
    )
    assert isinstance(student.model.backbone, UNetDetrBackbone)

    distiller = attach_distillation(
        student,
        {
            "teacher": str(t_dir),
            "stage": 1,
            "alpha": 1.0,
            "beta": 1.0,
            "teacher_score_threshold": 0.01,
            "teacher_precision": "fp32",
        },
    )
    assert isinstance(distiller, BoxDistiller)
    assert distiller.student_num_keypoints == 4
    assert distiller.kpt_student_idx == [0, 1, 2, 3]
    assert distiller.kpt_teacher_idx == [3, 0, 2, 1]

    # Build a synthetic batch: image 0 has 1 GT box+kpts, image 1 is an empty negative frame.
    enc = SetTargetEncoder(max_targets=2)
    b0 = enc(
        torch.tensor([[16.0, 16.0, 80.0, 80.0]]),
        torch.tensor([0]),
        (128, 128),
        keypoints=torch.tensor(
            [[[20.0, 20.0], [40.0, 30.0], [50.0, 40.0], [70.0, 70.0]]]
        ),
        keypoint_weights=torch.ones(1, 4),
    )
    b1 = enc(
        torch.zeros((0, 4)),
        torch.zeros((0,), dtype=torch.long),
        (128, 128),
        keypoints=torch.zeros((0, 4, 2)),
        keypoint_weights=torch.zeros((0, 4)),
    )
    batch = {k: torch.stack([b0[k], b1[k]]) for k in b0}
    batch["image"] = torch.rand(2, 1, 3, 128, 128)

    # Full forward + supervised + 4-kp KD loss + backward (including DN queries!).
    student.train()
    sup_loss, raw, x_in, bb_out = student._step(batch, "train")
    assert "dn_outputs" in raw
    terms, n_boxes = distiller.box_loss_terms(student, x_in, raw, bb_out)
    assert "box" in terms and "feat" in terms
    assert torch.isfinite(terms["box"]) and torch.isfinite(terms["feat"])
    assert n_boxes >= 0.0
    total = distiller.combine(sup_loss, terms, 1.0)
    total.backward()
    # Verify gradients reach backbone, box head, keypoint head, and projector.
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in student.model.backbone.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in student.model.detr.keypoint_embed.parameters()
    )
    assert distiller.projector.weight.grad.abs().sum() > 0


def test_unet_detr_backbone_trains_at_the_base_lr():
    """No RF-DETR backbone discount for a backbone without pretrained weights."""
    hc = OmegaConf.structured(get_head_configs("bbox_detr"))
    hc.bbox_detr.detr.update(
        categories=["animal"],
        hidden_dim=32,
        num_queries=4,
        group_detr=1,
        dec_layers=2,
        sa_nheads=2,
        ca_nheads=4,
        dim_feedforward=64,
        num_select=4,
    )
    unet = UNetConfig(in_channels=3, filters=8, max_stride=32, output_stride=16)
    module = BBoxDetrLightningModule(
        model_type="bbox_detr",
        backbone_type="unet",
        backbone_config=OmegaConf.create(
            {"unet": OmegaConf.to_container(OmegaConf.structured(unet))}
        ),
        head_configs=hc,
        learning_rate=1e-3,
    )
    for encoder_lr_scale, layer_decay in ((None, None), (1.5, 0.8)):
        module.encoder_lr_scale = encoder_lr_scale
        module.layer_decay = layer_decay
        groups = module._trainable_param_groups()
        lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
        assert len(lr_of) == sum(len(g["params"]) for g in groups)
        for p in module.model.backbone.parameters():
            assert lr_of[id(p)] == pytest.approx(1e-3)
        # The decoder keeps RF-DETR's component decay.
        for p in module.model.detr.decoder.parameters():
            assert lr_of[id(p)] == pytest.approx(0.7e-3)


@pytest.mark.parametrize("stem_stride,output_stride", [(None, 8), (2, 1), (2, 4)])
def test_prompted_unet_trains_every_parameter(stem_stride, output_stride):
    """With a stem, or skips finer than output_stride, no parameter is left unused.

    A trainable parameter without a gradient fails DDP.
    """
    unet = UNet.from_config(
        OmegaConf.structured(
            UNetConfig(
                in_channels=1,
                filters=8,
                filters_rate=1.5,
                max_stride=16,
                stem_stride=stem_stride,
                output_stride=output_stride,
                prompt_channels=2,
            )
        )
    )
    out = unet(torch.rand(1, 1, 64, 64), prompt=torch.rand(1, 2, 64, 64))
    out["outputs"][-1].sum().backward()
    assert [n for n, p in unet.named_parameters() if p.grad is None] == []


def test_distilled_off_frame_keypoints_are_not_visible():
    """A teacher keypoint off the frame teaches "not visible", as in the dataset."""

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Identity()
            self.backbone.max_stride = 32

        def forward(self, x, return_backbone_outputs=False):
            return {}, None

    class Decoder:
        def decode_keypoints(self, raw, img_hw):
            points = [[10.0, 20.0], [70.0, 20.0], [30.0, -5.0], [float("nan")] * 2]
            return (
                torch.tensor([[[4.0, 4.0, 60.0, 60.0]]]),
                torch.ones(1, 1),
                torch.zeros(1, 1),
                torch.tensor([[points]]),
                torch.ones(1, 1, 4),
            )

    distiller = BoxDistiller(
        Teacher(),
        teacher_type="bbox_detr",
        teacher_decoder=Decoder(),
        class_map=[0],
        target_encoder=SetTargetEncoder(),
        student_num_keypoints=4,
        kpt_student_idx=[0, 1, 2, 3],
        kpt_teacher_idx=[0, 1, 2, 3],
    )
    detections, _ = distiller.run_box_teacher(torch.rand(1, 3, 64, 64))
    targets = distiller.pseudo_targets(detections, (64, 64), torch.device("cpu"))
    assert targets["set_keypoint_visible"].tolist() == [[[1.0, 0.0, 0.0, 0.0]]]
    assert targets["set_keypoint_weights"].tolist() == [[[1.0] * 4]]
    torch.testing.assert_close(
        targets["set_keypoints"][0, 0, 0], torch.tensor([10.0, 20.0]) / 64
    )
