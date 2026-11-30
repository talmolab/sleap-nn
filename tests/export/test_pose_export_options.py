"""ONNX export of the experimental top-down pose options (opset 17, onnxruntime).

Every new module (ViT decoder / detail-skip options, ProbPose + EOKS and cosine
heads) exports, and the graph matches PyTorch at a new batch size. TensorRT is
not exercised here.
"""

from __future__ import annotations


import json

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


def test_node_slicing_keeps_confmaps_and_probpose_of_the_kept_nodes(tmp_path):
    """--nodes slices the confmap head (cosine included) and ProbPose together."""
    import copy

    from sleap_nn.inference.node_filter import slice_model_nodes

    model = _model(
        _clip_dir(tmp_path),
        {},
        {"probpose_head": True, "probpose_eoks_head": True, "cosine_head": True},
    )
    sliced = copy.deepcopy(model)
    keep = [0, 2]
    slice_model_nodes(sliced, "centered_instance", keep)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        full, part = model(x), sliced(x)
    assert torch.equal(
        part["CenteredInstanceConfmapsHead"],
        full["CenteredInstanceConfmapsHead"][:, keep],
    )
    torch.testing.assert_close(
        part["ProbPoseHead"], full["ProbPoseHead"][:, keep], atol=1e-5, rtol=0
    )
    # Expected OKS aggregates over the kept nodes: it changes (documented).
    assert part["ProbPoseEOKS"].shape == full["ProbPoseEOKS"].shape
    assert torch.isfinite(part["ProbPoseEOKS"]).all()


def test_cli_nodes_slices_probpose_too(
    tmp_path, minimal_instance_centered_instance_ckpt
):
    import shutil

    import lightning as L
    import onnx
    from click.testing import CliRunner

    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.training.lightning_modules import LightningModel

    run_dir = tmp_path / "run"
    shutil.copytree(minimal_instance_centered_instance_ckpt, run_dir)
    cfg = OmegaConf.load(run_dir / "training_config.yaml")
    cfg.model_config.head_configs.centered_instance.confmaps.probpose_head = True
    OmegaConf.save(cfg, run_dir / "training_config.yaml")
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )
    first = list(cfg.model_config.head_configs.centered_instance.confmaps.part_names)
    res = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(tmp_path / "out"),
            "--format",
            "onnx",
            "--nodes",
            first[0],
        ],
        catch_exceptions=False,
    )
    assert res.exit_code == 0, res.output
    import onnxruntime as ort

    path = (tmp_path / "out" / "model.onnx").as_posix()
    onnx.checker.check_model(path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1] + [d if isinstance(d, int) else 160 for d in inp.shape[1:]]
    peaks = sess.run(["peaks"], {inp.name: np.zeros(shape, np.uint8)})[0]
    assert peaks.shape == (1, 1, 2)


def test_network_only_probpose_reaches_the_layer(tmp_path):
    """--network-only keeps the ProbPose outputs; the layer reads them back."""
    from sleap_nn.export.metadata import build_base_metadata
    from sleap_nn.export.wrappers.network import NetworkONNXWrapper
    from sleap_nn.inference.exported_network import ExportedNetwork

    model = _model(_clip_dir(tmp_path), {}, {"probpose_head": True})
    heads = ["CenteredInstanceConfmapsHead", "ProbPoseHead"]
    export_dir = tmp_path / "exported"
    export_dir.mkdir()
    export_to_onnx(
        NetworkONNXWrapper(model, head_names=heads).eval(),
        export_dir / "model.onnx",
        input_shape=(1, 3, 64, 64),
        input_dtype=torch.float32,
        output_names=heads,
        numerical_check=True,
        numerical_atol=1e-4,
        numerical_rtol=1e-4,
    )
    meta = build_base_metadata(
        export_format="onnx",
        model_type="centered_instance",
        model_name="m",
        checkpoint_path="best.ckpt",
        backbone="pretrained",
        n_nodes=len(PARTS),
        n_edges=0,
        node_names=PARTS,
        edge_inds=[],
        input_scale=1.0,
        input_channels=3,
        output_stride=4,
        crop_size=(64, 64),
        input_dtype="float32",
    ).to_dict()
    meta.update({"network_only": True, "output_names": heads})
    (export_dir / "export_metadata.json").write_text(json.dumps(meta))
    net = ExportedNetwork(export_dir, runtime="onnx", device="cpu").eval()
    imgs = torch.rand(2, 1, 3, 64, 64) * 255.0
    with torch.no_grad():
        out = net(imgs)
        ref = model(imgs.squeeze(1) / 255.0)
    assert set(out) == set(heads)
    for k in heads:
        torch.testing.assert_close(out[k], ref[k], atol=1e-4, rtol=1e-4)
    # The layer reads the exported ProbPose outputs and applies the threshold.
    from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
    from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig

    layer = CenteredInstanceLayer(
        backend=TorchBackend(model=net, device="cpu"),
        output_stride=4,
        max_stride=32,
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(
            peak_threshold=-1e9, probpose_threshold=0.5
        ),
    )
    pred = layer.predict(imgs[:, 0])
    want = torch.sigmoid(ref["ProbPoseHead"]).unsqueeze(1)
    torch.testing.assert_close(pred.pred_probpose, want, atol=1e-4, rtol=0)
    dropped = want[..., 0] < 0.5
    assert torch.isnan(pred.pred_keypoints[dropped]).all()
