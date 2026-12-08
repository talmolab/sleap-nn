"""Precision and batch profiles of the refined-peaks graph, without TensorRT.

The fp16 typed graph that a strongly typed TensorRT build compiles is written by
the exporter's existing path (`_write_typed_graph(..., "fp16", scope="backbone/",
fp32_islands="attention_logits")`). Here it is checked directly: only nodes inside
the backbone are reduced (the heads, the argmax and the soft-argmax stay fp32),
every attention block's logits product is found and kept fp32, the graph passes
ONNX's full check, and onnxruntime on it agrees with the fp32 graph. The
TensorRT optimization profile of every input is checked through
`input_profiles` and the CLI's requested shapes. TensorRT itself is not run.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from .conftest import requires_onnx, requires_onnxruntime

pytest.importorskip("transformers")
pytest.importorskip("timm")

from sleap_nn.export.exporters.onnx_precision import _scope_path  # noqa: E402
from sleap_nn.export.exporters.tensorrt_exporter import (  # noqa: E402
    BACKBONE_SCOPE,
    _write_typed_graph,
    input_profiles,
)
from sleap_nn.export.wrappers.refined_peaks import (  # noqa: E402
    DECODE_SCOPE,
    RefinedPeaksONNXWrapper,
)
from tests.export.test_refined_peaks_export import _export  # noqa: E402

pytestmark = [requires_onnx, requires_onnxruntime]

DEPTH = 2  # attention blocks of the tiny ViT


def _prompted_model(tmp_path):
    from tests.architectures.test_spatial_prompt_adapter import (
        _make_prompted_lm,
        _tiny_dinov3_dir,
    )

    lm = _make_prompted_lm(_tiny_dinov3_dir(tmp_path), prompt_channels=10).eval()
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.2)
    return lm


def test_typed_fp16_graph(tmp_path):
    import onnx
    import onnxruntime as ort

    lm = _prompted_model(tmp_path)
    wrapper = RefinedPeaksONNXWrapper(
        lm.model, n_nodes=4, output_stride=4, prompt_channels=10
    ).eval()
    path = _export(wrapper, tmp_path / "model.onnx", prompt_channels=10)
    typed_path, info = _write_typed_graph(
        path, "fp16", scope=BACKBONE_SCOPE, fp32_islands="attention_logits"
    )
    # (iii) the rewrite passes ONNX's full check (run by the writer).
    assert info["graph_validity"] == "valid ONNX (full check)"
    # (ii) one fp32 island per attention block, none unmatched or ambiguous.
    islands = info["fp32_islands"]
    assert islands["softmaxes_in_scope"] == DEPTH
    assert islands["products"] == DEPTH
    assert islands["softmax_unmatched"] == 0 and islands["softmax_ambiguous"] == 0

    # (i) nothing outside the backbone is reduced.
    typed = onnx.shape_inference.infer_shapes(onnx.load(str(typed_path)))
    elem = {v.name: v.type.tensor_type.elem_type for v in typed.graph.value_info}
    elem.update({v.name: v.type.tensor_type.elem_type for v in typed.graph.output})
    elem.update({v.name: v.type.tensor_type.elem_type for v in typed.graph.input})
    fp16 = onnx.TensorProto.FLOAT16

    # (ii) checked on the graph itself: each attention Softmax in the backbone
    # is fed by exactly one logits MatMul a few elementwise ops upstream, and
    # that MatMul computes in fp32 (fp32 inputs and output).
    producer = {out: n for n in typed.graph.node for out in n.output}
    softmaxes = [
        n
        for n in typed.graph.node
        if n.op_type == "Softmax" and BACKBONE_SCOPE in _scope_path(n)
    ]
    assert len(softmaxes) == DEPTH
    for sm in softmaxes:
        frontier, matmuls = list(sm.input), []
        for _ in range(4):  # scale, mask add, casts
            nxt = []
            for name in frontier:
                node = producer.get(name)
                if node is None:
                    continue
                if node.op_type == "MatMul":
                    matmuls.append(node)
                else:
                    nxt.extend(node.input)
            frontier = nxt
        assert len(matmuls) == 1, [m.name for m in matmuls]
        mm = matmuls[0]
        types = [elem.get(t) for t in (*mm.input, *mm.output)]
        assert types == [onnx.TensorProto.FLOAT] * 3, (mm.name, types)
    outside, inside_fp16 = [], 0
    for node in typed.graph.node:
        in_scope = BACKBONE_SCOPE in _scope_path(node)
        for out in node.output:
            if elem.get(out) != fp16:
                continue
            if in_scope or node.op_type == "Cast":
                inside_fp16 += 1
            else:
                outside.append(node.name or out)
    assert not outside, outside[:5]
    assert inside_fp16 > 0
    for o in list(typed.graph.output) + list(typed.graph.input):
        assert o.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    ops_outside = {
        n.op_type for n in typed.graph.node if BACKBONE_SCOPE not in _scope_path(n)
    }
    assert {"ReduceMax", "Softmax"} <= ops_outside  # argmax + soft-argmax, fp32

    # (iv) onnxruntime on the typed graph agrees with the fp32 graph.
    feed = {
        "image": (np.random.default_rng(0).random((4, 3, 64, 64)) * 255).astype(
            np.float32
        ),
        "prompt_maps": np.random.default_rng(1)
        .random((4, 10, 64, 64))
        .astype(np.float32),
    }
    fp32 = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    half = ort.InferenceSession(str(typed_path), providers=["CPUExecutionProvider"])
    a = fp32.run(None, feed)
    b = half.run(None, feed)
    assert not any(np.isnan(x).any() for x in b)
    # Measured on this model: peaks within 2.4e-4 px (median 7.5e-5), peak
    # values within 4.7e-5. The bounds leave about 20x headroom.
    np.testing.assert_allclose(b[1], a[1], atol=1e-3)  # peak values
    err = np.abs(b[0] - a[0])
    assert err.max() < 5e-3 and np.median(err) < 1e-3


class _PlainPose(torch.nn.Module):
    """A confidence-map network with no ViT backbone and no auxiliary pose heads."""

    def __init__(self):
        super().__init__()
        self.head_layers = torch.nn.Conv2d(3, 4, 3, stride=4, padding=1)

    def forward(self, x):
        return {"CenteredInstanceConfmapsHead": self.head_layers(x)}


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_whole_graph_rewrite_keeps_the_decode_fp32(tmp_path, precision):
    """With no scope or exclusions (what a non-ViT model without pose heads, or
    ``--no-fp32-attention-logits``, gets), the decode still runs in fp32."""
    import onnx

    wrapper = RefinedPeaksONNXWrapper(_PlainPose(), n_nodes=4, output_stride=4).eval()
    path = _export(wrapper, tmp_path / "model.onnx")
    typed_path, info = _write_typed_graph(path, precision, None)
    assert info["reduced_nodes"] > 0  # the network
    typed = onnx.load(str(typed_path))
    low = {onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16}
    elem = {
        v.name: v.type.tensor_type.elem_type
        for v in onnx.shape_inference.infer_shapes(typed).graph.value_info
    }
    elem.update({t.name: t.data_type for t in typed.graph.initializer})
    decode = [n for n in typed.graph.node if f"/{DECODE_SCOPE}/" in _scope_path(n)]
    assert {"ReduceMax", "Softmax"} <= {n.op_type for n in decode}
    reads_low = [n.name for n in decode for t in n.input if elem.get(t) in low]
    assert not reads_low


def test_input_profiles_cover_every_input():
    profiles = input_profiles(
        [("image", (-1, 3, 64, 64)), ("prompt_maps", (-1, 10, 64, 64))],
        (1, 3, 64, 64),
        (16, 3, 64, 64),
        (64, 3, 64, 64),
    )
    assert profiles == {
        "image": ((1, 3, 64, 64), (16, 3, 64, 64), (64, 3, 64, 64)),
        "prompt_maps": ((1, 10, 64, 64), (16, 10, 64, 64), (64, 10, 64, 64)),
    }
    # Static height / width (a RoPE graph) clamp both inputs alike.
    profiles = input_profiles(
        [("image", (-1, 3, 64, 64)), ("prompt_maps", (-1, 10, 64, 64))],
        (1, 3, 32, 32),
        (16, 3, 64, 64),
        (64, 3, 128, 128),
    )
    assert {p[0][2:] for p in profiles.values()} == {(64, 64)}
    assert {p[2][0] for p in profiles.values()} == {64}


def test_cli_profile_shapes_apply_to_both_inputs(
    tmp_path, monkeypatch, minimal_instance_centered_instance_ckpt
):
    """`--opt-batch-size 16 --max-batch-size 64` reach both inputs' profiles."""
    import lightning as L
    import onnx
    from click.testing import CliRunner

    import sleap_nn.export.exporters as exporters
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.training.lightning_modules import LightningModel

    run_dir = tmp_path / "run"
    shutil.copytree(minimal_instance_centered_instance_ckpt, run_dir)
    cfg = OmegaConf.load(run_dir / "training_config.yaml")
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )
    seen = {}

    def fake_export_to_tensorrt(wrapper, path, **kwargs):
        seen.update(kwargs)
        return path

    monkeypatch.setattr(exporters, "export_to_tensorrt", fake_export_to_tensorrt)
    res = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(tmp_path / "out"),
            "--format",
            "both",
            "--peak-refinement",
            "window_soft_argmax",
            "--opt-batch-size",
            "16",
            "--max-batch-size",
            "64",
        ],
    )
    assert seen, res.output
    proto = onnx.load(str(tmp_path / "out" / "model.onnx"))
    inputs = [
        (i.name, tuple(d.dim_value or -1 for d in i.type.tensor_type.shape.dim))
        for i in proto.graph.input
    ]
    profiles = input_profiles(
        inputs, seen["min_shape"], seen["opt_shape"], seen["max_shape"]
    )
    for name, (lo, opt, hi) in profiles.items():
        assert (lo[0], opt[0], hi[0]) == (1, 16, 64), name
        assert lo[2:] == opt[2:] == hi[2:], name  # the crop size, static
