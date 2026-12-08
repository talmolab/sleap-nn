"""MXFP8 / NVFP4 export (`sleap_nn.export.quantization`): layer mapping, graph
rewrites, calibration and the exporter / CLI plumbing (number formats:
``test_quantization_formats.py``; checks that need no onnx: ``test_quantization_cli.py``).

CPU only: the graph-level parts run on a tiny random-init plain ViT exported to
ONNX; TensorRT builds are covered by ``test_quantization_trt.py`` (GPU).
"""

import json

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from omegaconf import OmegaConf

from sleap_nn.export.quantization import formats as F
from sleap_nn.export.quantization.audit import audit_layers, check_audit
from sleap_nn.export.quantization.calibration import (
    AMAX_SIDECAR,
    calibrate_act_amax,
    find_saved_amax,
    load_act_amax,
    merge_amax,
    parse_act_amax,
    save_act_amax,
)
from sleap_nn.export.quantization.targets import (
    module_names_matching,
    select_quant_targets,
)

# ---------------------------------------------------------------------------
# A tiny plain ViT (DINOv2 with registers), exported to ONNX
# ---------------------------------------------------------------------------

onnx = pytest.importorskip("onnx")
transformers = pytest.importorskip("transformers")

from sleap_nn.architectures.model import Model  # noqa: E402
from sleap_nn.export.wrappers.base import BaseExportWrapper  # noqa: E402

D, N_LAYERS = 32, 2  # width, blocks: 4 linear layers per block (q, k, v, out) + 2 mlp


class _ConfmapsWrapper(BaseExportWrapper):
    def forward(self, image):
        out = self.model(self._normalize_uint8(image))
        return {"confmaps": self._extract_tensor(out, ["confmap"])}


@pytest.fixture(scope="module")
def tiny_vit(tmp_path_factory):
    """``(model, wrapper)``: Model(single_instance) on a tiny DINOv2-with-registers."""
    tmp = tmp_path_factory.mktemp("tiny_vit")
    config = transformers.Dinov2WithRegistersConfig(
        hidden_size=D,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=2,
        intermediate_size=2 * D,
        patch_size=16,
        image_size=64,
        num_register_tokens=4,
    )
    config.save_pretrained(tmp / "cfg")
    backbone_config = OmegaConf.create(
        dict(
            source="hf",
            model_name=(tmp / "cfg").as_posix(),
            weights=False,
            mode="auto",
            in_channels=3,
            output_stride=4,
            max_stride=32,
            normalize=True,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
            vit_decoder="simple",
        )
    )
    heads = OmegaConf.create(
        {"confmaps": {"part_names": ["a", "b"], "sigma": 2.5, "output_stride": 4}}
    )
    torch.manual_seed(0)
    model = Model(
        backbone_type="pretrained",
        backbone_config=backbone_config,
        head_configs=heads,
        model_type="single_instance",
    ).eval()
    return model, _ConfmapsWrapper(model).eval()


@pytest.fixture(scope="module")
def tiny_graphs(tiny_vit, tmp_path_factory):
    """``(fp32 path, typed fp16 path)`` of the tiny ViT's export."""
    from sleap_nn.export.exporters import export_to_onnx
    from sleap_nn.export.exporters.tensorrt_exporter import (
        BACKBONE_SCOPE,
        _write_typed_graph,
    )

    _, wrapper = tiny_vit
    tmp = tmp_path_factory.mktemp("graphs")
    fp32 = export_to_onnx(
        wrapper,
        tmp / "model.onnx",
        input_shape=(1, 3, 64, 64),
        output_names=["confmaps"],
        verify=False,
    )
    typed, _ = _write_typed_graph(
        fp32, "fp16", BACKBONE_SCOPE, fp32_islands="attention_logits"
    )
    return fp32, typed


def _ops(model):
    out = {}
    for n in model.graph.node:
        key = f"{n.domain}::{n.op_type}" if n.domain else n.op_type
        out[key] = out.get(key, 0) + 1
    return out


def test_default_targets_are_the_encoder_linears(tiny_vit):
    model, _ = tiny_vit
    targets = select_quant_targets(model, None, 16)
    assert len(targets) == 6 * N_LAYERS
    assert all(n.startswith("backbone.enc.") for n in targets)
    assert all(isinstance(m, torch.nn.Linear) for m in targets.values())
    # the decoder / head have no linear layers in scope; MXFP8 needs K % 32
    assert len(select_quant_targets(model, None, 32)) == 6 * N_LAYERS


def test_explicit_targets(tiny_vit):
    model, _ = tiny_vit
    t = select_quant_targets(model, ["*.mlp.fc2"], 16)
    assert list(t) == [f"backbone.enc.encoder.layer.{i}.mlp.fc2" for i in range(2)]
    with pytest.raises(ValueError, match="matches no nn.Linear"):
        select_quant_targets(model, ["*.nothing"], 16)
    with pytest.raises(ValueError, match="multiple of the block size 128"):
        select_quant_targets(model, ["*.mlp.fc1"], 128)


def test_no_vit_no_default_targets():
    with pytest.raises(ValueError, match="No plain-ViT encoder"):
        select_quant_targets(torch.nn.Sequential(torch.nn.Linear(16, 16)), None, 16)


@pytest.mark.parametrize("which", ["fp32", "typed"])
def test_layers_map_to_matmuls_by_weight_value(tiny_vit, tiny_graphs, which):
    from sleap_nn.export.quantization.targets import map_linear_layers

    model, _ = tiny_vit
    path = tiny_graphs[0] if which == "fp32" else tiny_graphs[1]
    g = onnx.load(str(path))
    targets = select_quant_targets(model, None, 16)
    mapped, absent = map_linear_layers(g, targets)
    assert absent == [] and [m.module for m in mapped] == list(targets)
    want = onnx.TensorProto.FLOAT if which == "fp32" else onnx.TensorProto.FLOAT16
    assert {m.weight_dtype for m in mapped} == {want}
    matmuls = {n.name for n in g.graph.node if n.op_type == "MatMul"}
    assert all(len(m.nodes) == 1 and m.nodes[0] in matmuls for m in mapped)


def test_mapping_survives_renamed_nodes(tiny_vit, tiny_graphs):
    """Node, tensor and initializer names do not matter: the weights decide."""
    from sleap_nn.export.quantization.targets import map_linear_layers

    model, _ = tiny_vit
    g = onnx.load(str(tiny_graphs[1]))
    before, _ = map_linear_layers(g, select_quant_targets(model, None, 16))
    node_of = {m.module: m.nodes[0] for m in before}
    new_name = {}
    keep = {i.name for i in g.graph.input} | {o.name for o in g.graph.output}
    for k, t in enumerate(g.graph.initializer):
        new_name[t.name] = f"w{k}"
        t.name = f"w{k}"
    for k, n in enumerate(g.graph.node):
        for j, o in enumerate(n.output):
            if o and o not in keep:
                new_name[o] = f"t{k}_{j}"
    old_node = {}
    for k, n in enumerate(g.graph.node):
        old_node[f"node{k}"] = n.name
        n.name = f"node{k}"
        for j, i in enumerate(n.input):
            n.input[j] = new_name.get(i, i)
        for j, o in enumerate(n.output):
            n.output[j] = new_name.get(o, o)
    after, absent = map_linear_layers(g, select_quant_targets(model, None, 16))
    assert absent == []
    assert {m.module: old_node[m.nodes[0]] for m in after} == node_of


def test_identical_weights_are_refused(tiny_vit, tiny_graphs):
    from sleap_nn.export.quantization.targets import map_linear_layers

    model, _ = tiny_vit
    g = onnx.load(str(tiny_graphs[0]))
    targets = select_quant_targets(model, ["*.layer.0.mlp.fc2"], 16)
    w = next(iter(targets.values())).weight
    twin = torch.nn.Linear(w.shape[1], w.shape[0])
    twin.weight.data.copy_(w.data)
    with pytest.raises(ValueError, match="identical weights"):
        map_linear_layers(g, {**targets, "twin": twin})


def _rewrite(tiny_vit, tiny_graphs, fmt, amax=None):
    from sleap_nn.export.quantization import QuantizationSpec, write_quantized_graph

    model, _ = tiny_vit
    targets = select_quant_targets(model, None, 16)
    if fmt == "nvfp4" and amax is None:
        amax = {n: 4.0 + i for i, n in enumerate(targets)}
    spec = QuantizationSpec(format=fmt, modules=targets, act_amax=amax)
    path, info = write_quantized_graph(
        tiny_graphs[1], spec, tiny_graphs[1].parent / f"model.{fmt}.onnx"
    )
    return onnx.load(str(path)), info, targets


def test_mxfp8_rewrite(tiny_vit, tiny_graphs):
    q, info, targets = _rewrite(tiny_vit, tiny_graphs, "mxfp8")
    n = len(targets)
    ops = _ops(q)
    assert ops["trt::TRT_MXFP8DynamicQuantize"] == n
    assert ops["trt::TRT_MXFP8DequantizeLinear"] == n
    assert ops["DequantizeLinear"] == n
    dq = [x for x in q.graph.node if x.op_type == "DequantizeLinear"]
    attrs = [
        {a.name: onnx.helper.get_attribute_value(a) for a in x.attribute} for x in dq
    ]
    assert all(a["block_size"] == 32 and a["axis"] == -1 for a in attrs)
    inits = {t.name: t for t in q.graph.initializer}
    types = [
        inits[x.input[0]].data_type
        for x in q.graph.node
        if x.op_type == "TRT_MXFP8DequantizeLinear"
    ]
    scale_types = [
        inits[x.input[1]].data_type
        for x in q.graph.node
        if x.op_type == "TRT_MXFP8DequantizeLinear"
    ]
    assert set(types) == {onnx.TensorProto.FLOAT8E4M3FN}
    assert set(scale_types) == {onnx.TensorProto.UINT8}
    assert (info["n_layers"], info["n_gemms"], info["block_size"]) == (n, n, 32)
    # the layers' fp16 weights are gone
    from sleap_nn.export.quantization.targets import map_linear_layers

    mapped, _ = map_linear_layers(onnx.load(str(tiny_graphs[1])), targets)
    assert not {m.initializer for m in mapped} & set(inits)


def test_nvfp4_rewrite(tiny_vit, tiny_graphs):
    q, info, targets = _rewrite(tiny_vit, tiny_graphs, "nvfp4")
    n = len(targets)
    ops = _ops(q)
    assert ops["trt::TRT_FP4DynamicQuantize"] == n
    assert ops["DequantizeLinear"] == 4 * n
    dq = [x for x in q.graph.node if x.op_type == "DequantizeLinear"]
    attrs = [
        {a.name: onnx.helper.get_attribute_value(a) for a in x.attribute} for x in dq
    ]
    blocked = [a for a in attrs if "block_size" in a]
    assert len(blocked) == 2 * n and all(a["block_size"] == 16 for a in blocked)
    assert sorted(a["axis"] for a in blocked) == [-1] * n + [0] * n
    inits = {t.name: t for t in q.graph.initializer}
    fp4 = [t for t in inits.values() if t.data_type == onnx.TensorProto.FLOAT4E2M1]
    fp8 = [t for t in inits.values() if t.data_type == onnx.TensorProto.FLOAT8E4M3FN]
    assert len(fp4) == n and len(fp8) == n
    assert info["amax"] == {k: 4.0 + i for i, k in enumerate(targets)}
    # the activation global scale is amax / 2688
    first = next(iter(targets))
    g_a = onnx.numpy_helper.to_array(inits[f"nvfp4/{first}/x_global_scale"])
    assert g_a == np.float32(4.0 / 2688.0)


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_rewritten_graph_passes_onnx_checker(tiny_vit, tiny_graphs, fmt):
    q, info, _ = _rewrite(tiny_vit, tiny_graphs, fmt)
    onnx.checker.check_model(q, full_check=True)
    assert info["graph_validity"].startswith("valid ONNX")
    default = max(o.version for o in q.opset_import if o.domain in ("", "ai.onnx"))
    assert default == 23 and q.ir_version >= 11
    assert {o.domain: o.version for o in q.opset_import}.get("trt") == 1


def test_rewrite_keeps_what_control_flow_bodies_read():
    """A constant read only inside an If body survives the rewrite (it is no
    top-level node's input), and the weight's leftover Cast goes."""
    from onnx import TensorProto, helper, numpy_helper

    from sleap_nn.export.quantization import QuantizationSpec, rewrite_quantized
    from sleap_nn.export.quantization.targets import map_linear_layers

    lin = torch.nn.Linear(64, 32)
    w = lin.weight.detach().t().numpy().astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [2, 64])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2, 32])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1])
    w_out = helper.make_tensor_value_info("w_out", TensorProto.FLOAT, [64, 32])
    body = lambda name: helper.make_graph(  # noqa: E731
        [helper.make_node("Identity", ["c"], [f"{name}_out"])],
        name,
        [],
        [helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1])],
    )
    nodes = [
        helper.make_node(
            "Constant", [], ["c"], value=numpy_helper.from_array(np.ones(1, np.float32))
        ),
        helper.make_node(
            "Constant", [], ["cond"], value=numpy_helper.from_array(np.array(True))
        ),
        helper.make_node(
            "If", ["cond"], ["z"], then_branch=body("t"), else_branch=body("e")
        ),
        helper.make_node("Cast", ["W"], ["W16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["x", "W16"], ["y"], name="mm"),
        helper.make_node("Mul", ["W", "W"], ["w_out"]),  # not a linear layer
    ]
    g = helper.make_graph(
        nodes, "g", [x], [y, z, w_out], [numpy_helper.from_array(w, "W")]
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    with pytest.raises(ValueError, match="read by Mul"):
        map_linear_layers(m, {"fc": lin})
    # Without the other reader the cast's weight maps, and the cast goes.
    m.graph.node.pop()
    m.graph.output.pop()
    mapped, absent = map_linear_layers(m, {"fc": lin})
    assert absent == [] and mapped[0].nodes == ["mm"]
    q, _ = rewrite_quantized(m, mapped, "mxfp8")
    onnx.checker.check_model(q, full_check=True)
    ops = [n.op_type for n in q.graph.node]
    assert "If" in ops and ops.count("Constant") >= 2 and "Cast" not in ops
    assert "W" not in {t.name for t in q.graph.initializer}
    assert QuantizationSpec(format="mxfp8", modules={}).block_size == 32


class _GemmAndTwice(torch.nn.Module):
    """``a`` runs twice on 3-D tokens (MatMul, weight read through an Identity);
    ``b`` runs on a 2-D token (``Gemm(x, W, b, transB=1)``)."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(32, 32)
        self.b = torch.nn.Linear(32, 16)

    def forward(self, x):
        t = self.a(torch.relu(self.a(x)))
        return self.b(t[:, 0])


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_gemm_and_repeated_layers_are_quantized(tmp_path, fmt):
    """A Linear on a 2-D input (Gemm) and one called twice are found and rewritten
    (never left out as "not in the graph")."""
    from sleap_nn.export.quantization import rewrite_quantized
    from sleap_nn.export.quantization.targets import map_linear_layers

    torch.manual_seed(0)
    m = _GemmAndTwice().eval()
    path = tmp_path / "m.onnx"
    torch.onnx.export(
        m, (torch.randn(2, 5, 32),), str(path), opset_version=17, dynamo=False
    )
    g = onnx.load(str(path))
    assert {"Gemm", "MatMul", "Identity"} <= {n.op_type for n in g.graph.node}
    mapped, absent = map_linear_layers(g, {"a": m.a, "b": m.b})
    assert absent == []
    by = {x.module: x for x in mapped}
    assert by["a"].node_ops == ["MatMul", "MatMul"] and by["b"].node_ops == ["Gemm"]
    amax = {"a": 4.0, "b": 3.0} if fmt == "nvfp4" else None
    q, info = rewrite_quantized(g, mapped, fmt, act_amax=amax)
    onnx.checker.check_model(q, full_check=True)
    assert info["n_layers"] == 2 and info["n_gemms"] == 3
    ops = [n.op_type for n in q.graph.node]
    assert "Gemm" not in ops and "Identity" not in ops
    quantize = (
        "TRT_MXFP8DynamicQuantize" if fmt == "mxfp8" else "TRT_FP4DynamicQuantize"
    )
    assert ops.count(quantize) == 3 and ops.count("MatMul") == 3
    # The Gemm's bias is added after its quantized product, into the same output.
    out = g.graph.output[0].name
    (add,) = [n for n in q.graph.node if n.op_type == "Add" and n.output[0] == out]
    assert add.input[1] == "b.bias"
    # One quantized copy of each weight, shared by both calls of `a`.
    weights = [t for t in q.graph.initializer if t.name.endswith("/w_q")]
    assert len(weights) == 2


def test_non_finite_amax_is_refused():
    with pytest.raises(ValueError, match="finite"):
        parse_act_amax({"amax": {"x.fc": float("nan")}})
    with pytest.raises(ValueError, match="finite"):
        merge_amax({"x.fc": 1.0}, {"x.fc": float("inf")})
    with pytest.raises(ValueError, match="finite"):
        merge_amax({"x.fc": -1.0})


def test_version_converter_fixes_opset17_attribute_forms():
    """ReduceMax axes (attribute -> input at 18) and GridSample modes (opset 20)."""
    from onnx import TensorProto, helper

    from sleap_nn.export.quantization import upgrade_opset

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    grid = helper.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 4, 4, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, None)
    nodes = [
        helper.make_node("ReduceMax", ["x"], ["y"], axes=[1], keepdims=1),
        helper.make_node("GridSample", ["x", "grid"], ["z"], mode="bilinear"),
    ]
    m = helper.make_model(
        helper.make_graph(nodes, "g", [x, grid], [y, z]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m.ir_version = 8
    stale = onnx.ModelProto()
    stale.CopyFrom(m)
    stale.opset_import[0].version = 23  # opset 23 declared on an old IR version
    with pytest.raises(onnx.checker.ValidationError):
        onnx.checker.check_model(stale, full_check=True)
    up = upgrade_opset(m, 23)
    onnx.checker.check_model(up, full_check=True)
    modes = [
        onnx.helper.get_attribute_value(a)
        for n in up.graph.node
        for a in n.attribute
        if a.name == "mode"
    ]
    assert modes == [b"linear"]


def test_missing_amax_raises(tiny_vit, tiny_graphs):
    model, _ = tiny_vit
    targets = select_quant_targets(model, None, 16)
    partial = {n: 3.0 for n in list(targets)[1:]}
    with pytest.raises(ValueError, match="1 of 12 have none"):
        _rewrite(tiny_vit, tiny_graphs, "nvfp4", amax=partial)
    with pytest.raises(ValueError, match="positive and finite"):
        _rewrite(tiny_vit, tiny_graphs, "nvfp4", amax={n: 0.0 for n in targets})


def test_exporter_needs_amax_for_nvfp4(tiny_vit):
    from sleap_nn.export.exporters.tensorrt_exporter import _resolve_quantization

    _, wrapper = tiny_vit
    trt11 = type("trt", (), {"__version__": "11.5.0.63"})
    trt10 = type("trt", (), {"__version__": "10.16.1.11"})
    with pytest.raises(ValueError, match="activation range"):
        _resolve_quantization(wrapper, "nvfp4", None, "onnx", trt11, False)
    spec = _resolve_quantization(wrapper, "mxfp8", None, "onnx", trt11, False)
    assert len(spec.modules) == 6 * N_LAYERS
    with pytest.raises(RuntimeError, match="TensorRT >= 11"):
        _resolve_quantization(wrapper, "mxfp8", None, "onnx", trt10, False)
    with pytest.raises(ValueError, match="method='onnx'"):
        _resolve_quantization(wrapper, "mxfp8", None, "jit", trt11, False)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def test_calibration_captures_register_token_spike(tiny_vit):
    """amax covers the whole tensor: the register tokens' spike, not just patches."""
    model, wrapper = tiny_vit
    enc = model.backbone.enc
    reg = enc.embeddings.register_tokens
    block = enc.encoder.layer[0]
    targets = select_quant_targets(model, ["*.layer.0.attention.attention.query"], 16)
    seen = {}

    def grab(_m, args):
        seen["x"] = args[0].detach().clone()

    (layer,) = targets.values()
    h = layer.register_forward_pre_hook(grab)
    old_reg, old_norm = reg.data.clone(), block.norm1
    try:
        # The query layer sees the raw token states (no norm), where one register
        # token channel spikes as DINOv2 / v3 register tokens do.
        block.norm1 = torch.nn.Identity()
        reg.data[:, 2, 5] = 500.0
        image = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        amax = calibrate_act_amax(targets, lambda: wrapper(image))
    finally:
        reg.data.copy_(old_reg)
        block.norm1 = old_norm
        h.remove()
    x = seen["x"]  # (B, cls + 4 registers + patches, D)
    full = float(x.abs().max())
    patches_only = float(x[:, 5:].abs().max())
    (val,) = amax.values()
    assert val == full == pytest.approx(500.0, rel=0.01)
    assert patches_only < 50.0


def test_amax_json_round_trip_and_legacy_keys(tmp_path):
    names = [
        "backbone.enc.timm_model.blocks.0.attn.qkv",
        "backbone.enc.timm_model.blocks.2.mlp.fc2",
        "backbone.enc.timm_model.blocks.12.mlp.fc2",
    ]
    amax = {names[0]: 84.5, names[1]: 1040.0}
    p = save_act_amax(tmp_path / AMAX_SIDECAR, amax, block_size=16, source="test")
    data = json.loads(p.read_text())
    assert data["format"] == "nvfp4_act_amax" and data["source"] == "test"
    assert load_act_amax(p) == amax
    legacy = {"0:qkv": 84.5, "2:fc2": 1040.0}
    assert parse_act_amax(legacy, names) == amax
    with pytest.raises(ValueError, match="layer names"):
        parse_act_amax(legacy)
    # keys of layers that are not quantized are dropped; ambiguous ones raise
    assert parse_act_amax({"5:fc1": 1.0, "0:qkv": 2.0}, names) == {names[0]: 2.0}
    two = names + ["detr.decoder.layers.0.attn.qkv"]
    with pytest.raises(ValueError, match="matches 2 layers"):
        parse_act_amax({"0:qkv": 2.0}, two)
    assert module_names_matching(names, 12, "fc2") == [names[2]]
    assert merge_amax({"a": 1.0, "b": 5.0}, None, {"a": 3.0}) == {"a": 3.0, "b": 5.0}


def test_find_saved_amax_checkpoint_then_sidecar(tmp_path):
    assert find_saved_amax(tmp_path) == (None, None)
    save_act_amax(tmp_path / AMAX_SIDECAR, {"x.fc": 7.0})
    amax, src = find_saved_amax(tmp_path, tmp_path / "model.safetensors")
    assert amax == {"x.fc": 7.0} and src.endswith(AMAX_SIDECAR)
    ckpt = tmp_path / "best.ckpt"
    torch.save({"state_dict": {}, "nvfp4_act_amax": {"amax": {"x.fc": 2.0}}}, ckpt)
    amax, src = find_saved_amax(tmp_path, ckpt)
    assert amax == {"x.fc": 2.0} and src.endswith(":nvfp4_act_amax")


def test_calibration_frames_span_the_files(minimal_instance, small_robot_minimal):
    from sleap_nn.export.quantization.calibration import (
        calibration_frames,
        hash_files,
    )

    paths = [minimal_instance, small_robot_minimal]
    frames, refs = calibration_frames(paths, 4)
    assert 2 <= len(frames) <= 4
    assert {r[0] for r in refs} == {str(p) for p in paths}
    assert all(f.ndim == 3 and f.dtype == np.uint8 for f in frames)
    assert hash_files(paths) != hash_files(paths[:1])


# ---------------------------------------------------------------------------
# Exporter / CLI / metadata plumbing
# ---------------------------------------------------------------------------


def test_check_precision_support_quantized(capsys):
    from sleap_nn.export.exporters import tensorrt_exporter as te

    for p in ("mxfp8", "nvfp4"):
        te.check_precision_support(p, "11.5.0.63", (12, 0))
        with pytest.raises(RuntimeError, match="TensorRT >= 11"):
            te.check_precision_support(p, "10.16.1.11", (12, 0))
        with pytest.raises(RuntimeError, match="compute capability 10.0"):
            te.check_precision_support(p, "11.5.0.63", (9, 0))
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            te.check_precision_support(p, "11.5.0.63", None)
    te._WARNED.clear()
    te.check_precision_support("nvfp4", "11.5.0.63", (10, 0))
    assert "validated on compute capability 12.0" in capsys.readouterr().out
    with pytest.raises(ValueError, match="mxfp8 or nvfp4"):
        te.check_precision_support("int4", "11.5.0.63", (12, 0))


@pytest.mark.parametrize(
    "args, match",
    [
        (["--precision", "fp16", "--quant-targets", "*.fc1"], "apply to --precision"),
        (["--precision", "fp16", "--act-amax", "{amax}"], "apply to --precision"),
        (["--precision", "mxfp8", "--format", "onnx"], "--format tensorrt or both"),
        (
            [
                "--precision",
                "nvfp4",
                "--format",
                "tensorrt",
                "--calibration-frames",
                "0",
            ],
            "at least 1",
        ),
    ],
)
def test_cli_validates_quantization_options(tmp_path, args, match):
    from sleap_nn.export.cli import export

    amax = tmp_path / "amax.json"
    save_act_amax(amax, {"a": 1.0})
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    args = [a.replace("{amax}", str(amax)) for a in args]
    result = CliRunner().invoke(export, [str(model_dir), *args])
    assert result.exit_code != 0
    assert match in result.output


def test_cli_refuses_quantized_bundles(tmp_path):
    from sleap_nn.export.cli import export

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    result = CliRunner().invoke(
        export, [str(a), str(b), "--precision", "mxfp8", "--format", "tensorrt"]
    )
    assert result.exit_code != 0 and "one model directory" in result.output


def _build_spec(tiny_vit, tiny_graphs, tmp_path, amax, targets=()):
    """`sleap-nn export --precision nvfp4 --act-amax`'s quantization spec."""
    from sleap_nn.export.cli import _build_quantization_spec

    model, wrapper = tiny_vit
    path = save_act_amax(tmp_path / "amax.json", amax)
    return _build_quantization_spec(
        "nvfp4",
        torch_model=model,
        wrapper=wrapper,
        model_type="single_instance",
        model_path=tmp_path,
        ckpt_path=tmp_path / "best.ckpt",
        onnx_path=tiny_graphs[0],
        cfg=None,
        backbone_type="pretrained",
        quant_targets=tuple(targets),
        act_amax=path,
        calibration=(),
        calibration_frames=16,
        graph_shape=(1, 3, 64, 64),
        input_scale=1.0,
        max_hw=(None, None),
        input_dtype="uint8",
        input_channels=3,
        device="cpu",
    )


def test_cli_refuses_layers_without_an_amax(tiny_vit, tiny_graphs, tmp_path):
    """Selected layers the saved ranges do not cover are a CLI error before the build;
    a layer that never runs needs no range."""
    import click

    model, _ = tiny_vit
    names = list(select_quant_targets(model, None, 16))
    covered = {n: 3.0 for n in names[1:]}
    with pytest.raises(click.ClickException, match="1 of the 12 selected") as e:
        _build_spec(tiny_vit, tiny_graphs, tmp_path, covered)
    assert names[0] in str(e.value) and "--quant-targets" in str(e.value)
    with pytest.raises(click.ClickException, match="1 of the 12 selected"):
        _build_spec(tiny_vit, tiny_graphs, tmp_path, {**covered, names[0]: 0.0})
    # --quant-targets picks the covered layers only.
    spec = _build_spec(tiny_vit, tiny_graphs, tmp_path, covered, names[1:])
    assert set(spec.modules) == set(spec.act_amax) == set(names[1:])
    model.never_runs = torch.nn.Linear(D, D)
    try:
        spec = _build_spec(
            tiny_vit, tiny_graphs, tmp_path, covered, names[1:] + ["never_runs"]
        )
    finally:
        del model.never_runs
    assert "never_runs" in spec.modules and "never_runs" not in spec.act_amax


@pytest.mark.parametrize("precision", ["fp16", "mxfp8", "nvfp4", "bf16"])
def test_cli_warns_of_fp16_overflow_in_detr_engines(tmp_path, monkeypatch, precision):
    """mxfp8 / nvfp4 engines are the fp16 graph: the `bbox_detr` warning covers them."""
    import sleap_nn.export.cli as export_cli
    import sleap_nn.export.exporters as exporters
    from tests.export.test_fp16e_export_and_predictor import _make_keypoint_detr_run_dir

    def fake_export_to_tensorrt(model, save_path, *, precision, _build_info, **kw):
        _build_info["precision_built"] = precision
        return save_path

    monkeypatch.setattr(exporters, "export_to_tensorrt", fake_export_to_tensorrt)
    monkeypatch.setattr(export_cli, "_check_quantization_environment", lambda *a: None)
    monkeypatch.setattr(export_cli, "_build_quantization_spec", lambda *a, **k: None)
    result = CliRunner().invoke(
        export_cli.export,
        [str(_make_keypoint_detr_run_dir(tmp_path)), "-o", str(tmp_path / "out")]
        + ["--format", "tensorrt", "--precision", precision],
    )
    assert result.exit_code == 0, result.output
    warned = result.output.count("a bbox_detr detector can lose boxes in")
    assert warned == (0 if precision == "bf16" else 1)
    if warned:
        assert f"unless {precision} is checked" in result.output


def test_quantization_metadata_block(tmp_path):
    from sleap_nn.export.cli import _record_build
    from sleap_nn.export.exporters.tensorrt_exporter import _quantization_record
    from sleap_nn.export.quantization import QuantizationSpec

    spec = QuantizationSpec(
        format="nvfp4",
        modules={},
        act_amax={"l0": 3.0},
        amax_source={"qat": "x/nvfp4_act_amax.json"},
        calibration={"n_frames": 16, "file_hash": "abc"},
    )
    qinfo = {
        "block_size": 16,
        "scale_types": {"weight": "FLOAT4E2M1"},
        "layers": ["l0"],
        "n_layers": 1,
        "n_gemms": 1,
        "opset": 23,
        "ir_version": 11,
        "amax": {"l0": 3.0},
        "not_in_graph": [],
        "graph_validity": "valid ONNX",
    }
    audit = {"fused": 1, "gemm_types": {"FP4E2M1+FP8+Float": 1}}
    rec = _quantization_record(
        "nvfp4", spec, qinfo, audit, type("t", (), {"__version__": "11.5"})
    )
    meta = tmp_path / "model.trt.metadata.json"
    meta.write_text(json.dumps({"precision": "nvfp4"}))
    _record_build(meta, {"precision_built": "nvfp4", "quantization": rec})
    data = json.loads(meta.read_text())
    q = data["quantization"]
    assert data["precision"] == "nvfp4"
    assert (q["format"], q["block_size"], q["n_fused"], q["opset"]) == (
        "nvfp4",
        16,
        1,
        23,
    )
    assert q["amax"] == {"l0": 3.0} and q["amax_source"]["qat"].endswith(".json")
    assert q["calibration"]["file_hash"] == "abc"
    assert q["requires"]["compute_capability"] == ">=10.0"
    assert q["targets"] == "plain-ViT encoder"


def test_audit_counts_fused_gemms():
    def layer(lt, *dts):
        return {"LayerType": lt, "Inputs": [{"Datatype": d} for d in dts]}

    layers = (
        [layer("gemm", "FP8", "FP8UE8M0", "Half")] * 3
        + [layer("gemm", "Float")] * 2
        + [layer("kgen", "FP8", "FP8UE8M0")]
    )
    res = audit_layers(layers, "mxfp8", 3)
    assert res["ok"] and res["fused"] == 3
    assert res["gemm_types"] == {"FP8+FP8UE8M0+Half": 3, "Float": 2}
    res = audit_layers(layers, "mxfp8", 4)
    with pytest.raises(RuntimeError, match="fused only 3 of 4"):
        check_audit(res)
    assert audit_layers(layers, "nvfp4", 1)["fused"] == 0


def test_onnx_version_gate(monkeypatch):
    from sleap_nn.export.quantization import rewrite

    monkeypatch.setattr(onnx, "__version__", "1.17.0")
    with pytest.raises(RuntimeError, match="onnx >= 1.18"):
        rewrite.require_onnx_for_quantization()
    monkeypatch.setattr(onnx, "__version__", "1.20.1")
    rewrite.require_onnx_for_quantization()
