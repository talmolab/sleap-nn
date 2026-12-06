"""Refined-peaks exports of token-space prompt models and the decode island.

A ``TokenSpacePromptAdapter`` model (``vit_decoder: pixshuf_*``) exports with its
prompt input on the ViT token grid, ``(batch, C, H / 16, W / 16)``; the runtime
(``ExportedNetwork``) average-pools prompts drawn at crop resolution to it and sizes
default zero prompts to it. The decode is the graph's ``wsa_decode`` submodule,
kept fp32 by the FP16-E rewrite. Offline (a tiny random DINOv3 config is written
locally), onnxruntime on CPU; the TensorRT check runs only with CUDA and TensorRT.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sleap_nn.export.exporters import export_to_onnx

from .conftest import requires_onnx, requires_onnxruntime

pytest.importorskip("transformers")
pytest.importorskip("timm")

from sleap_nn.architectures.model import Model, padded_like_export  # noqa: E402
from sleap_nn.config.model_config import (  # noqa: E402
    CenteredInstanceConfig,
    CenteredInstanceConfMapsConfig,
    PretrainedConfig,
)
from sleap_nn.export.exporters.tensorrt_exporter import (  # noqa: E402
    POSE_HEAD_FP16_SCOPES,
    POSE_HEAD_FP32_EXCLUDE_SCOPES,
    input_profiles,
)
from sleap_nn.export.wrappers.refined_peaks import (  # noqa: E402
    DECODE_SCOPE,
    RefinedPeaksONNXWrapper,
    model_prompt_space,
    pin_output_dims,
)

pytestmark = [requires_onnx, requires_onnxruntime]

PARTS = ["p0", "p1", "p2", "p3"]


def _tiny_model(tmp_path, max_stride: int = 16, **pretrained) -> Model:
    """A tiny DINOv3 ``centered_instance`` model with random weights everywhere."""
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    cfg = dict(
        source="hf",
        model_name=_tiny_dinov3_dir(tmp_path),
        weights=False,
        mode="decoder",
        output_stride=4,
        max_stride=max_stride,
        vit_decoder="pixshuf_s4_s8",
        vit_decoder_channels=32,
        vit_detail_skip_channels=16,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        prompt_channels=10,
    )
    cfg.update(pretrained)
    head = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(
            part_names=PARTS,
            sigma=2.0,
            output_stride=4,
            probpose_head=True,
            probpose_eoks_head=True,
        )
    )
    model = Model(
        backbone_type="pretrained",
        backbone_config=OmegaConf.structured(PretrainedConfig(**cfg)),
        head_configs=OmegaConf.structured(head),
        model_type="centered_instance",
    ).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
    return model


def _export(wrapper, path, hw):
    """Export as `sleap-nn export --peak-refinement window_soft_argmax` does."""
    extra = None
    if wrapper.prompt_channels:
        shape = (1, wrapper.prompt_channels, *wrapper.prompt_hw(hw))
        extra = {"prompt_maps": (shape, torch.float32)}
    path = export_to_onnx(
        wrapper,
        path,
        input_shape=(1, 3) + tuple(hw),
        input_dtype=torch.float32,
        opset_version=17,
        output_names=wrapper.output_names,
        dynamic_axes={
            n: {0: "batch"} for n in wrapper.input_names + wrapper.output_names
        },
        static_hw=True,
        extra_inputs=extra,
    )
    pin_output_dims(path, wrapper.output_shapes)
    return path


def _dims(value_info):
    return [d.dim_param or d.dim_value for d in value_info.type.tensor_type.shape.dim]


def test_decode_island_scope_and_minimal_outputs(tmp_path):
    """An unprompted model without auxiliary heads: two outputs, decoded in `wsa_decode`.

    The decode's nodes carry the `wsa_decode` scope, which the FP16-E rewrite keeps
    in fp32 while the backbone and heads are reduced; both graphs match PyTorch.
    """
    import onnx
    import onnxruntime as ort

    from sleap_nn.export.exporters.onnx_precision import (
        _scope_matches,
        _scope_path,
        cast_onnx_precision,
    )
    from tests.export.test_pose_export_options import _clip_dir
    from tests.export.test_pose_export_options import _model as _clip_model

    # The decode scope rides along with the pose-head exclusions (which still keep
    # the ImCorr and chirality heads fp32).
    assert DECODE_SCOPE in POSE_HEAD_FP32_EXCLUDE_SCOPES
    assert {"imcorr_head", "chirality_head"} <= set(POSE_HEAD_FP32_EXCLUDE_SCOPES)

    model = _clip_model(_clip_dir(tmp_path), {}, {})
    wrapper = RefinedPeaksONNXWrapper(model, n_nodes=3, output_stride=4).eval()
    assert wrapper.input_names == ["image"]
    assert wrapper.output_names == ["peaks_px", "peak_vals"]
    assert wrapper.prompt_space == "image" and wrapper.prompt_stride == 1
    path = _export(wrapper, tmp_path / "model.onnx", (64, 64))
    proto = onnx.load(path.as_posix())
    decode = [n for n in proto.graph.node if f"/{DECODE_SCOPE}/" in (n.name or "")]
    ops = {n.op_type for n in decode}
    # The peak search and the soft-argmax are inside the decode scope.
    assert {"ArgMax", "ReduceMax", "Softmax"} & ops, ops
    # Outside it: no peak search, and softmaxes only in the backbone's attention.
    outside = [n for n in proto.graph.node if n not in decode]
    assert not [n for n in outside if n.op_type in ("ArgMax", "ReduceMax")]
    assert all("backbone" in n.name for n in outside if n.op_type == "Softmax")

    image = torch.rand(3, 3, 64, 64) * 255
    with torch.no_grad():
        ref = wrapper(image)
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": image.numpy()})
    np.testing.assert_allclose(got[0], ref["peaks_px"].numpy(), atol=1e-3)
    np.testing.assert_allclose(got[1], ref["peak_vals"].numpy(), atol=1e-5)

    # FP16-E: the pose scopes in fp16, the decode in fp32.
    typed, info = cast_onnx_precision(
        proto,
        "fp16",
        POSE_HEAD_FP16_SCOPES,
        exclude_scopes=POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )
    assert info["reduced_nodes"] > 0
    for n in typed.graph.node:
        if _scope_path(n) and DECODE_SCOPE in _scope_path(n):
            assert not _scope_matches(
                _scope_path(n), POSE_HEAD_FP16_SCOPES, POSE_HEAD_FP32_EXCLUDE_SCOPES
            )
    # A whole-graph fp16 rewrite (no scope) keeps the decode in fp32 too.
    whole, _ = cast_onnx_precision(
        proto, "fp16", None, exclude_scopes=POSE_HEAD_FP32_EXCLUDE_SCOPES
    )
    sess16 = ort.InferenceSession(
        whole.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    out16 = sess16.run(None, {"image": image.numpy()})
    assert out16[0].dtype == np.float32 and np.isfinite(out16[0]).all()
    np.testing.assert_allclose(out16[0], ref["peaks_px"].numpy(), atol=0.5)


def test_token_space_graph_layout_and_pooling_parity(tmp_path):
    """The prompt input is the token grid; pooled prompts give the full-res outputs."""
    import onnx
    import onnxruntime as ort

    model = _tiny_model(tmp_path)
    assert model_prompt_space(model) == ("token", 16)
    wrapper = RefinedPeaksONNXWrapper(
        model, n_nodes=len(PARTS), output_stride=4, prompt_channels=10
    ).eval()
    assert wrapper.prompt_space == "token" and wrapper.prompt_stride == 16
    assert wrapper.prompt_hw((64, 48)) == (4, 3)
    with pytest.raises(ValueError, match="token stride 16"):
        wrapper.prompt_hw((60, 48))

    path = _export(wrapper, tmp_path / "model.onnx", (64, 48))
    proto = onnx.load(path.as_posix())
    assert [_dims(i) for i in proto.graph.input] == [
        ["batch", 3, 64, 48],
        ["batch", 10, 4, 3],
    ]
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    image = torch.rand(3, 3, 64, 48) * 255
    prompt = torch.rand(3, 10, 64, 48)
    with torch.no_grad():
        # The adapter pools a full-resolution prompt itself.
        ref = wrapper(image, prompt)
    got = sess.run(
        None,
        {"image": image.numpy(), "prompt_maps": F.avg_pool2d(prompt, 16).numpy()},
    )
    got = dict(zip(wrapper.output_names, got))
    assert np.abs(got["peaks_px"] - ref["peaks_px"].numpy()).max() < 1e-3
    for name in ("peak_vals", "probpose", "probpose_eoks"):
        np.testing.assert_allclose(got[name], ref[name].numpy(), atol=1e-5)

    # An image-space graph of the same model pools in the graph instead.
    image_space = RefinedPeaksONNXWrapper(
        model,
        n_nodes=len(PARTS),
        output_stride=4,
        prompt_channels=10,
        prompt_space="image",
        fuse_bn=False,
    ).eval()
    assert image_space.prompt_hw((64, 48)) == (64, 48)
    path2 = _export(image_space, tmp_path / "image.onnx", (64, 48))
    assert _dims(onnx.load(path2.as_posix()).graph.input[1]) == ["batch", 10, 64, 48]
    sess2 = ort.InferenceSession(path2.as_posix(), providers=["CPUExecutionProvider"])
    got2 = sess2.run(None, {"image": image.numpy(), "prompt_maps": prompt.numpy()})
    np.testing.assert_allclose(got2[1], got["peak_vals"], atol=1e-5)


def test_token_space_needs_a_token_adapter(tmp_path):
    """An image-space adapter (`prompt_token_space: false`) exports image space only."""
    model = _tiny_model(tmp_path, prompt_token_space=False)
    assert model_prompt_space(model) == ("image", 1)
    with pytest.raises(ValueError, match="token-space prompt adapter"):
        RefinedPeaksONNXWrapper(
            model, n_nodes=4, output_stride=4, prompt_channels=10, prompt_space="token"
        )
    wrapper = RefinedPeaksONNXWrapper(
        model, n_nodes=4, output_stride=4, prompt_channels=10
    )
    assert wrapper.prompt_space == "image"


def test_token_prompt_padded_with_the_image(tmp_path):
    """A token-grid prompt is padded to the token grid of the stride-padded image.

    With max_stride 32, a 48x48 crop is padded to 64x64 in the graph (a 4x4 token
    grid) while its prompt is 3x3: it gets one row and column of zeros, as a
    full-resolution prompt padded to 64x64 and pooled would.
    """
    import onnxruntime as ort

    model = _tiny_model(tmp_path, max_stride=32)
    wrapper = RefinedPeaksONNXWrapper(
        model, n_nodes=len(PARTS), output_stride=4, prompt_channels=10
    ).eval()
    assert wrapper.prompt_hw((48, 48)) == (3, 3)
    path = _export(wrapper, tmp_path / "model.onnx", (48, 48))
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    image = torch.rand(2, 3, 48, 48) * 255
    prompt = torch.rand(2, 10, 48, 48)
    with torch.no_grad(), padded_like_export():
        ref = wrapper(image, prompt)
    got = sess.run(
        None,
        {"image": image.numpy(), "prompt_maps": F.avg_pool2d(prompt, 16).numpy()},
    )
    assert np.abs(got[0] - ref["peaks_px"].numpy()).max() < 1e-3
    np.testing.assert_allclose(got[1], ref["peak_vals"].numpy(), atol=1e-5)


def test_trt_profile_takes_the_token_grid_of_the_prompt():
    """A prompt input with its own static grid keeps it in every profile shape."""
    profiles = input_profiles(
        [("image", (-1, 3, 288, 192)), ("prompt_maps", (-1, 10, 18, 12))],
        (1, 3, 288, 192),
        (16, 3, 288, 192),
        (32, 3, 288, 192),
    )
    assert profiles["prompt_maps"] == (
        (1, 10, 18, 12),
        (16, 10, 18, 12),
        (32, 10, 18, 12),
    )


def _export_token_run(tmp_path):
    """CLI export (ONNX) of a token-space prompt model with chirality and prompts."""
    from click.testing import CliRunner

    from sleap_nn.export.cli import export as export_cmd
    from tests.export.test_fp16e_export_and_predictor import _make_full_pose_run_dir

    run_dir = _make_full_pose_run_dir(tmp_path, vit_decoder="pixshuf_s4_s8")
    out_dir = tmp_path / "pose_export"
    res = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(out_dir),
            "--format",
            "onnx",
            "--peak-refinement",
            "window_soft_argmax",
        ],
    )
    assert res.exit_code == 0, res.output
    return run_dir, out_dir


def test_cli_metadata_and_runtime_token_prompts(tmp_path):
    """Metadata, host-side pooling, default zeros on the token grid, prompt pairs.

    `ExportedNetwork` takes prompts drawn at crop resolution (packed with the crops
    or separate) and pools them; prompts already on the token grid pass as they
    are; without prompts it feeds zeros of the token grid's size, as do the ONNX
    backend's defaults. Everything matches the checkpoint's own layer.
    """
    import onnx

    from sleap_nn.export.metadata import ExportMetadata
    from sleap_nn.inference.exported_network import ExportedNetwork
    from sleap_nn.inference.predictor import Predictor

    run_dir, out_dir = _export_token_run(tmp_path)
    proto = onnx.load(str(out_dir / "model.onnx"))
    assert _dims(proto.graph.input[1]) == ["batch", 10, 4, 4]
    meta = ExportMetadata.load(out_dir / "export_metadata.json")
    assert meta.prompt_space == "token"
    assert meta.prompt_hw == (4, 4) and meta.prompt_stride == 16
    assert meta.prompt_symmetrize_pairs == [(2, 3)]
    raw = json.loads((out_dir / "export_metadata.json").read_text())
    assert raw["prompt_hw"] == [4, 4]

    net = ExportedNetwork(out_dir, runtime="onnx", device="cpu")
    assert (net.prompt_space, net.prompt_hw, net.prompt_stride) == ("token", (4, 4), 16)
    rng = np.random.default_rng(0)
    img = torch.from_numpy((rng.random((3, 3, 64, 64)) * 255).astype(np.float32))
    prompt = torch.from_numpy(rng.random((3, 10, 64, 64)).astype(np.float32))
    full = net(img, prompt=prompt)
    pooled = net(img, prompt=F.avg_pool2d(prompt, 16))
    packed = net(torch.cat([img, prompt], dim=1))
    for k in full:
        torch.testing.assert_close(full[k], pooled[k])
        torch.testing.assert_close(full[k], packed[k])
    # No prompt: zeros on the token grid, here and in the ONNX backend's defaults.
    none = net(img)
    zeros = net(img, prompt=torch.zeros(3, 10, 4, 4))
    backend_default = net.backend(img)
    for k in none:
        torch.testing.assert_close(none[k], zeros[k])
    torch.testing.assert_close(backend_default["peak_vals"], zeros["peak_vals"])

    # The checkpoint's layer: full-resolution prompts pooled by its adapter, and
    # its prompt=None path (the adapter's bias) for the default.
    pt_layer = Predictor.from_model_paths(
        [str(run_dir)], device="cpu", peak_threshold=0.0
    ).layer.centered_instance_layer
    exp_pred = Predictor.from_export_dir(
        out_dir, runtime="onnx", device="cpu", peak_conf_threshold=0.0
    )
    for prompts in (prompt, None):
        kw = {"prompts": prompts} if prompts is not None else {}
        exp_out = exp_pred.layer.predict(img, **kw)
        pt_out = pt_layer.predict(img, **kw)
        torch.testing.assert_close(
            exp_out.pred_keypoints, pt_out.pred_keypoints, atol=1e-2, rtol=1e-3
        )
        torch.testing.assert_close(
            exp_out.pred_probpose, pt_out.pred_probpose, atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            exp_out.pred_chirality, pt_out.pred_chirality, atol=1e-3, rtol=1e-3
        )


def test_older_exports_keep_image_space_prompts(tmp_path):
    """Metadata without prompt_space (earlier exports): crop-sized prompts, as before."""
    from sleap_nn.inference.exported_network import ExportedNetwork

    _, out_dir = _export_token_run(tmp_path)
    meta_path = out_dir / "export_metadata.json"
    meta = json.loads(meta_path.read_text())
    net = ExportedNetwork(out_dir, runtime="onnx", device="cpu")
    assert net._prompt_grid((64, 64)) == (4, 4)
    for key in ("prompt_space", "prompt_hw", "prompt_stride"):
        meta.pop(key)
    meta_path.write_text(json.dumps(meta))
    old = ExportedNetwork(out_dir, runtime="onnx", device="cpu")
    assert old.prompt_space == "image" and old._prompt_grid((64, 64)) == (64, 64)
    meta["prompt_space"] = "token"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no prompt_hw"):
        ExportedNetwork(out_dir, runtime="onnx", device="cpu")


def test_tensorrt_default_prompt_is_the_token_grid(tmp_path):
    """TensorRT: an omitted prompt input defaults to zeros of the engine's own grid."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("tensorrt")
    from sleap_nn.export.exporters import export_to_tensorrt
    from sleap_nn.inference.layers.backends.tensorrt_backend import TensorRTBackend

    model = _tiny_model(tmp_path).cuda()
    wrapper = RefinedPeaksONNXWrapper(
        model, n_nodes=len(PARTS), output_stride=4, prompt_channels=10
    ).eval()
    engine = export_to_tensorrt(
        wrapper,
        tmp_path / "model.trt",
        input_shape=(1, 3, 64, 48),
        input_dtype=torch.float32,
        precision="fp32",
        min_shape=(1, 3, 64, 48),
        opt_shape=(4, 3, 64, 48),
        max_shape=(8, 3, 64, 48),
        static_hw=True,
        extra_inputs={"prompt_maps": ((1, 10, 4, 3), torch.float32)},
    )
    backend = TensorRTBackend(engine_path=str(engine), device="cuda")
    image = torch.rand(5, 3, 64, 48, device="cuda") * 255
    default = backend(image)
    zeros = backend(
        image, extra_inputs={"prompt_maps": torch.zeros(5, 10, 4, 3, device="cuda")}
    )
    torch.testing.assert_close(default["peak_vals"], zeros["peak_vals"])
    with torch.no_grad():
        ref = wrapper(image, torch.zeros(5, 10, 4, 3, device="cuda"))
    torch.testing.assert_close(
        default["peak_vals"], ref["peak_vals"], atol=1e-3, rtol=1e-3
    )


def test_rope_tables_traced_as_constants(tmp_path):
    """A RoPE backbone's sin/cos tables are initializers of the exported graph.

    `export_to_onnx` computes them eagerly for the traced grid
    (`constant_rope_tables`): no Sin / Cos in the graph, the same outputs as the
    in-graph tables, and eager calls unchanged inside and after the context.
    """
    import onnx
    import onnxruntime as ort

    from sleap_nn.export.exporters.onnx_exporter import constant_rope_tables

    model = _tiny_model(tmp_path)
    wrapper = RefinedPeaksONNXWrapper(
        model, n_nodes=len(PARTS), output_stride=4, prompt_channels=10
    ).eval()
    path = _export(wrapper, tmp_path / "model.onnx", (64, 48))
    ops = [n.op_type for n in onnx.load(path.as_posix()).graph.node]
    assert "Sin" not in ops and "Cos" not in ops
    image = torch.rand(2, 3, 64, 48) * 255
    prompt = torch.rand(2, 10, 4, 3)
    with torch.no_grad():
        ref = wrapper(image, prompt)
        with constant_rope_tables(wrapper) as n_frozen:
            inside = wrapper(image, prompt)
    assert n_frozen == 1
    assert not any("get_embed" in vars(m) for m in wrapper.modules())
    torch.testing.assert_close(inside["peaks_px"], ref["peaks_px"], atol=0, rtol=0)
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": image.numpy(), "prompt_maps": prompt.numpy()})
    assert np.abs(got[0] - ref["peaks_px"].numpy()).max() < 1e-3
    np.testing.assert_allclose(got[1], ref["peak_vals"].numpy(), atol=1e-5)
