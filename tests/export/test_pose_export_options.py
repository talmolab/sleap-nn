"""ONNX export of the experimental top-down pose options (opset 17, onnxruntime).

Every new module (ViT decoder / detail-skip options, ProbPose + EOKS and cosine
heads) exports, and the graph matches PyTorch at a new batch size. TensorRT is
not exercised here.
"""

from __future__ import annotations


import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.export.exporters import export_to_onnx
from sleap_nn.export.wrappers.network import NetworkONNXWrapper

from .conftest import requires_onnx, requires_onnxruntime

transformers = pytest.importorskip("transformers")

from sleap_nn.architectures.model import Model  # noqa: E402

pytestmark = [requires_onnx, requires_onnxruntime]

PARTS = ["a", "b", "c"]


def _clip_dir(tmp_path):
    config = transformers.CLIPVisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=224,
    )
    path = tmp_path / "clip"
    config.save_pretrained(path)
    return path.as_posix()


def _model(model_dir, backbone_kw, head_kw):
    backbone_config = OmegaConf.create(
        dict(
            source="hf",
            model_name=model_dir,
            weights=False,
            mode="decoder",
            in_channels=3,
            output_stride=4,
            max_stride=32,
            vit_decoder="classic",
            vit_decoder_channels=16,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
            **backbone_kw,
        )
    )
    heads = OmegaConf.create(
        {
            "confmaps": {
                "part_names": PARTS,
                "sigma": 2.0,
                "output_stride": 4,
                **head_kw,
            }
        }
    )
    torch.manual_seed(0)
    model = Model(
        backbone_type="pretrained",
        backbone_config=backbone_config,
        head_configs=heads,
        model_type="centered_instance",
    ).eval()
    # Move zero-initialized branches (detail skip, PEPA offsets, ...) off zero so
    # the export has to carry them.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


OPTIONS = [
    ({}, {"probpose_head": True}),
    (
        {"vit_decoder_norm": "group", "vit_decoder_upsample": "pixelshuffle"},
        {"probpose_head": True, "probpose_eoks_head": True, "cosine_head": True},
    ),
    (
        {
            "vit_decoder_pepa_tcsu": True,
            "vit_detail_skip": True,
            "vit_detail_skip_strip": True,
            "vit_detail_skip_anchor_gate": True,
        },
        {"probpose_head": True, "probpose_eoks_head": True},
    ),
]


@pytest.mark.parametrize("backbone_kw,head_kw", OPTIONS)
def test_new_modules_export_at_opset_17(tmp_path, backbone_kw, head_kw):
    import onnxruntime as ort

    model = _model(_clip_dir(tmp_path), backbone_kw, head_kw)
    names = ["CenteredInstanceConfmapsHead", "ProbPoseHead"]
    if head_kw.get("probpose_eoks_head"):
        names.append("ProbPoseEOKS")
    wrapper = NetworkONNXWrapper(model, head_names=names).eval()
    onnx_path = export_to_onnx(
        wrapper,
        tmp_path / "model.onnx",
        input_shape=(1, 3, 64, 64),
        input_dtype=torch.float32,
        opset_version=17,
        output_names=names,
        numerical_check=True,
        numerical_atol=1e-4,
        numerical_rtol=1e-4,
    )
    session = ort.InferenceSession(
        onnx_path.as_posix(), providers=["CPUExecutionProvider"]
    )
    image = torch.rand(3, 3, 64, 64) * 255
    with torch.no_grad():
        expected = wrapper(image)
    got = dict(zip(names, session.run(None, {"image": image.numpy()})))
    assert got["ProbPoseHead"].shape == (3, len(PARTS), 3)
    for k in names:
        np.testing.assert_allclose(got[k], expected[k].numpy(), atol=1e-4, rtol=1e-4)
