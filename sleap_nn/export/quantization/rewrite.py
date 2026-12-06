"""Rewrite ONNX ``MatMul`` layers to TensorRT's MXFP8 / NVFP4 block-scaled GEMMs.

The input is the strongly typed FP16-E graph
(:func:`~sleap_nn.export.exporters.tensorrt_exporter._write_typed_graph`); each
quantized layer's ``MatMul(x, W^T)`` becomes

- **MXFP8**: ``trt::TRT_MXFP8DynamicQuantize(x)`` -> ``DequantizeLinear`` (block
  32 along the last axis) for the activation, and
  ``trt::TRT_MXFP8DequantizeLinear(Wq, S)`` (block 32 along axis 0) for the
  weight, where ``Wq`` is an ``FLOAT8E4M3FN`` initializer and ``S`` the E8M0
  exponents stored as ``UINT8`` (TensorRT 11.5 rejects ``FLOAT8E8M0``
  initializers);
- **NVFP4**: ``trt::TRT_FP4DynamicQuantize(x, g_a)`` -> ``DequantizeLinear`` of
  its FP8 block scales by ``g_a`` -> ``DequantizeLinear`` (block 16) for the
  activation, and the same double dequantization of an ``FLOAT4E2M1`` weight
  with ``FLOAT8E4M3FN`` block scales and global scale ``g_w``. ``g_a`` comes from
  a calibrated activation ``amax`` (there is no default: a missing ``amax``
  raises).

A ``Gemm(x, W, b, transB=1)`` (an ``nn.Linear`` on a 2-D input) becomes the
same pattern followed by ``Add(b)``. TensorRT fuses each pattern into one
block-scaled GEMM (checked on the built
engine by :mod:`sleap_nn.export.quantization.audit`). Everything else in the
graph is untouched. The graph is first converted to opset 23 by
``onnx.version_converter`` (IR version raised to match), which also rewrites
opset-17 attribute forms (``Reduce*`` ``axes``, ``GridSample`` modes), so the
result passes ``onnx.checker``. These graphs are for TensorRT only: never run
them with onnxruntime (it has no ``trt`` domain).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from sleap_nn.export.quantization import formats
from sleap_nn.export.quantization.targets import MappedLayer, map_linear_layers

#: Quantized TensorRT precisions and their block sizes.
QUANT_FORMATS: Dict[str, int] = {
    "mxfp8": formats.MXFP8_BLOCK_SIZE,
    "nvfp4": formats.NVFP4_BLOCK_SIZE,
}
#: The opset the rewritten graphs declare (block-scaled DequantizeLinear with
#: ``output_dtype``, FLOAT4E2M1).
QUANT_OPSET = 23
#: Custom op domain of TensorRT's quantizers.
TRT_DOMAIN = "trt"
#: Oldest onnx with opset 23 / FLOAT4E2M1 (and its version converter).
MIN_ONNX = (1, 18)


@dataclass
class QuantizationSpec:
    """What to quantize for an MXFP8 / NVFP4 TensorRT build.

    Attributes:
        format: ``"mxfp8"`` or ``"nvfp4"``.
        modules: ``{module name: nn.Linear}`` to quantize
            (:func:`~sleap_nn.export.quantization.targets.select_quant_targets`).
        act_amax: NVFP4: ``{module name: activation amax}`` for every module.
        amax_source: Where the ``amax`` came from (recorded in the metadata).
        calibration: Calibration-set record (``n``, ``files``, ``file_hash``).
        patterns: The ``--quant-targets`` globs (``None``: the default).
    """

    format: str
    modules: Dict[str, nn.Linear] = field(repr=False)
    act_amax: Optional[Dict[str, float]] = None
    amax_source: Optional[dict] = None
    calibration: Optional[dict] = None
    patterns: Optional[List[str]] = None

    @property
    def block_size(self) -> int:
        """The format's block size (32 for MXFP8, 16 for NVFP4)."""
        return QUANT_FORMATS[self.format]


def require_onnx_for_quantization() -> None:
    """Raise unless the installed ``onnx`` can write opset-23 FP4 graphs (>= 1.18).

    Raises:
        RuntimeError: ``onnx`` older than 1.18.
    """
    import onnx

    parts = []
    for p in str(onnx.__version__).split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < MIN_ONNX:
        raise RuntimeError(
            f"MXFP8 / NVFP4 export writes opset-{QUANT_OPSET} graphs with FLOAT4E2M1 "
            f"tensors, which need onnx >= {MIN_ONNX[0]}.{MIN_ONNX[1]} (installed: "
            f"{onnx.__version__}). Upgrade with: pip install -U 'onnx>=1.18'"
        )


def upgrade_opset(model, target: int = QUANT_OPSET):
    """Convert a graph to opset ``target`` and declare the matching IR version.

    Uses ``onnx.version_converter`` (which also updates attribute forms that
    changed, e.g. ``ReduceMax`` ``axes`` becoming an input at opset 18) and raises
    the IR version to the minimum that opset needs. A graph already at or above
    ``target`` is returned unchanged (IR version still raised if needed).

    Args:
        model: An ``onnx.ModelProto`` (default domain only; run before adding
            custom-domain nodes).
        target: The opset to declare.

    Returns:
        The converted ``ModelProto``.
    """
    from onnx import helper, version_converter

    current = max(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
        default=0,
    )
    if current < target:
        model = version_converter.convert_version(model, target)
    ir = helper.find_min_ir_version_for(
        [helper.make_opsetid("", target)], ignore_unknown=True
    )
    if model.ir_version < ir:
        model.ir_version = ir
    return model


def _ensure_trt_domain(model) -> None:
    from onnx import helper

    if not any(o.domain == TRT_DOMAIN for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid(TRT_DOMAIN, 1))


def _safe(name: str) -> str:
    return name.replace("/", ".").replace(":", ".")


def _compute_dtype(weight_dtype: int) -> int:
    """The float type a ``MatMul`` computes in: its weight's, in typed graphs."""
    from onnx import TensorProto

    if weight_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
        return weight_dtype
    return TensorProto.FLOAT


def _mxfp8_nodes(pfx, x, out, w_q, w_s, io_dt, block, node_name):
    from onnx import TensorProto, helper

    a_q, a_s, a_dq, w_dq = (f"{pfx}/x_q", f"{pfx}/x_s", f"{pfx}/x_dq", f"{pfx}/w_dq")
    return [
        helper.make_node(
            "TRT_MXFP8DynamicQuantize",
            [x],
            [a_q, a_s],
            name=f"{pfx}/x_quantize",
            domain=TRT_DOMAIN,
            axis=-1,
            block_size=block,
            output_dtype=TensorProto.FLOAT8E4M3FN,
        ),
        helper.make_node(
            "DequantizeLinear",
            [a_q, a_s],
            [a_dq],
            name=f"{pfx}/x_dequantize",
            axis=-1,
            block_size=block,
            output_dtype=io_dt,
        ),
        helper.make_node(
            "TRT_MXFP8DequantizeLinear",
            [w_q, w_s],
            [w_dq],
            name=f"{pfx}/w_dequantize",
            domain=TRT_DOMAIN,
            axis=0,
            block_size=block,
            output_dtype=io_dt,
        ),
        helper.make_node("MatMul", [a_dq, w_dq], [out], name=node_name),
    ]


def _nvfp4_nodes(pfx, x, out, g_a, w_q, w_s, g_w, io_dt, block, node_name):
    from onnx import helper

    t = {k: f"{pfx}/{k}" for k in ("x_q", "x_s", "x_s_dq", "x_dq", "w_s_dq", "w_dq")}
    return [
        helper.make_node(
            "TRT_FP4DynamicQuantize",
            [x, g_a],
            [t["x_q"], t["x_s"]],
            name=f"{pfx}/x_quantize",
            domain=TRT_DOMAIN,
            axis=-1,
            block_size=block,
        ),
        helper.make_node(
            "DequantizeLinear",
            [t["x_s"], g_a],
            [t["x_s_dq"]],
            name=f"{pfx}/x_scale_dequantize",
            output_dtype=io_dt,
        ),
        helper.make_node(
            "DequantizeLinear",
            [t["x_q"], t["x_s_dq"]],
            [t["x_dq"]],
            name=f"{pfx}/x_dequantize",
            axis=-1,
            block_size=block,
            output_dtype=io_dt,
        ),
        helper.make_node(
            "DequantizeLinear",
            [w_s, g_w],
            [t["w_s_dq"]],
            name=f"{pfx}/w_scale_dequantize",
            output_dtype=io_dt,
        ),
        helper.make_node(
            "DequantizeLinear",
            [w_q, t["w_s_dq"]],
            [t["w_dq"]],
            name=f"{pfx}/w_dequantize",
            axis=0,
            block_size=block,
            output_dtype=io_dt,
        ),
        helper.make_node("MatMul", [t["x_dq"], t["w_dq"]], [out], name=node_name),
    ]


def rewrite_quantized(
    model,
    layers: Sequence[MappedLayer],
    fmt: str,
    act_amax: Optional[Dict[str, float]] = None,
    block_size: Optional[int] = None,
    weights: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[object, dict]:
    """Rewrite the given layers of a graph to MXFP8 or NVFP4.

    Args:
        model: The ``onnx.ModelProto`` the layers were mapped in
            (:func:`~sleap_nn.export.quantization.targets.map_linear_layers`); not
            modified.
        layers: The layers to quantize.
        fmt: ``"mxfp8"`` or ``"nvfp4"``.
        act_amax: ``{module name: activation amax}``, required for every layer
            with ``"nvfp4"`` (the static global scale of TensorRT's dynamic FP4
            activation quantizer). Ignored for ``"mxfp8"``.
        block_size: Defaults to the format's (32 / 16).
        weights: Optional ``{module name: (K, M) fp32 weight}`` overriding each
            layer's ``weight`` (e.g. the graph's own fp16-rounded copy, to
            reproduce graphs quantized from it). Default: the layers' fp32 torch
            weights.

    Returns:
        ``(new_model, info)``: the opset-23 graph and a summary (``format``,
        ``block_size``, ``layers``, ``n_gemms``, ``opset``, ``ir_version``,
        ``scale_types``, and for NVFP4 the ``amax`` used per layer).

    Raises:
        ValueError: An unknown format, a layer whose ``K`` is not a multiple of
            the block size, or NVFP4 layers without an ``amax``.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    require_onnx_for_quantization()
    if fmt not in QUANT_FORMATS:
        raise ValueError(f"Unknown quantized format {fmt!r}: use mxfp8 or nvfp4.")
    block = int(block_size or QUANT_FORMATS[fmt])
    if not layers:
        raise ValueError("No layer to quantize.")
    amax = dict(act_amax or {})
    if fmt == "nvfp4":
        missing = [m.module for m in layers if m.module not in amax]
        if missing:
            raise ValueError(
                f"NVFP4 needs a calibrated activation amax for every quantized layer; "
                f"{len(missing)} of {len(layers)} have none (e.g. {missing[0]!r}). "
                "Calibrate (--calibration labels.slp) or pass the QAT amax "
                "(--act-amax)."
            )
        bad = [
            m for m in layers if not np.isfinite(amax[m.module]) or amax[m.module] <= 0
        ]
        if bad:
            raise ValueError(
                f"Activation amax must be positive and finite; {bad[0].module!r} has "
                f"{amax[bad[0].module]!r}."
            )

    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    model = upgrade_opset(copy, QUANT_OPSET)
    _ensure_trt_domain(model)
    g = model.graph
    taken = {t.name for t in g.initializer} | {o for n in g.node for o in n.output}
    taken |= {n.name for n in g.node}
    # Nodes are identified by their output tensor (names may repeat or be empty).
    by_out: Dict[str, Tuple[MappedLayer, int]] = {}
    for layer in layers:
        for j, out in enumerate(layer.node_outputs or layer.nodes):
            by_out[out] = (layer, j)

    def key(node) -> str:
        return node.output[0] if node.output else ""

    new_inits: List = []
    replaced: Dict[str, List] = {}
    per_layer: Dict[str, dict] = {}
    done_weights: Dict[str, Tuple[str, ...]] = {}
    for node in g.node:
        if node.op_type not in ("MatMul", "Gemm") or key(node) not in by_out:
            continue
        layer, j = by_out[key(node)]
        w = (weights or {}).get(layer.module, layer.weight)
        w = (
            w.detach().float().cpu()
            if isinstance(w, torch.Tensor)
            else torch.from_numpy(np.asarray(w, np.float32))
        )
        k, m = w.shape
        if k % block:
            raise ValueError(
                f"{layer.module!r}: input size {k} is not a multiple of the block "
                f"size {block}."
            )
        io_dt = _compute_dtype(
            layer.node_dtypes[j] if j < len(layer.node_dtypes) else layer.weight_dtype
        )
        pfx = f"{fmt}/{_safe(layer.module)}" + (f"/{j}" if j else "")
        while any(nm.startswith(pfx + "/") for nm in taken):
            pfx += "_"
        if layer.module not in done_weights:
            wpfx = f"{fmt}/{_safe(layer.module)}/w"
            if fmt == "mxfp8":
                q, s = formats.quantize_weight_mxfp8(w, block)
                names = (f"{wpfx}_q", f"{wpfx}_scale")
                new_inits.append(
                    helper.make_tensor(
                        names[0],
                        TensorProto.FLOAT8E4M3FN,
                        [k, m],
                        q.numpy().tobytes(),
                        raw=True,
                    )
                )
                new_inits.append(
                    helper.make_tensor(
                        names[1],
                        TensorProto.UINT8,
                        [k // block, m],
                        s.numpy().tobytes(),
                        raw=True,
                    )
                )
                per_layer[layer.module] = {"nodes": list(layer.nodes)}
            else:
                packed, s, g_w = formats.quantize_weight_nvfp4(w, block)
                names = (f"{wpfx}_q", f"{wpfx}_scale", f"{wpfx}_global_scale")
                new_inits.append(
                    helper.make_tensor(
                        names[0],
                        TensorProto.FLOAT4E2M1,
                        [k, m],
                        packed.numpy().tobytes(),
                        raw=True,
                    )
                )
                new_inits.append(
                    helper.make_tensor(
                        names[1],
                        TensorProto.FLOAT8E4M3FN,
                        [k // block, m],
                        s.numpy().tobytes(),
                        raw=True,
                    )
                )
                new_inits.append(
                    numpy_helper.from_array(np.array(g_w, dtype=np.float32), names[2])
                )
                a = float(amax[layer.module])
                g_a_name = f"{fmt}/{_safe(layer.module)}/x_global_scale"
                new_inits.append(
                    numpy_helper.from_array(
                        np.array(formats.nvfp4_global_scale(a), dtype=np.float32),
                        g_a_name,
                    )
                )
                names = names + (g_a_name,)
                per_layer[layer.module] = {"nodes": list(layer.nodes), "amax": a}
            done_weights[layer.module] = names
        names = done_weights[layer.module]
        # Gemm(x, W, b): the quantized MatMul, then the bias.
        bias = (
            node.input[2]
            if node.op_type == "Gemm" and len(node.input) > 2 and node.input[2]
            else None
        )
        mm_out = f"{pfx}/y" if bias else node.output[0]
        mm_name = f"{node.name}/MatMul" if node.op_type == "Gemm" else node.name
        if fmt == "mxfp8":
            new = _mxfp8_nodes(
                pfx, node.input[0], mm_out, names[0], names[1], io_dt, block, mm_name
            )
        else:
            new = _nvfp4_nodes(
                pfx,
                node.input[0],
                mm_out,
                names[3],
                names[0],
                names[1],
                names[2],
                io_dt,
                block,
                mm_name,
            )
        if bias:
            new.append(
                helper.make_node(
                    "Add", [mm_out, bias], [node.output[0]], name=f"{node.name}/Add"
                )
            )
        replaced[key(node)] = new

    missing_nodes = [nm for nm in by_out if nm not in replaced]
    if missing_nodes:
        raise ValueError(
            f"{len(missing_nodes)} mapped node(s) are not in the graph (e.g. the one "
            f"writing {missing_nodes[0]!r}): map the layers on the graph being "
            "rewritten."
        )
    new_nodes = []
    for node in g.node:
        new_nodes.extend(replaced.get(key(node), [node]))
    del g.node[:]
    g.node.extend(new_nodes)
    # The layers' original weights go once nothing reads them (control-flow bodies
    # included), with the Cast / Identity copies of them left without readers.
    weights = {layer.initializer for layer in layers}
    _drop_dead_weight_copies(g, weights)
    reads = _graph_reads(g)
    kept = [t for t in g.initializer if t.name not in weights or t.name in reads]
    del g.initializer[:]
    g.initializer.extend(kept)
    g.initializer.extend(new_inits)

    info = {
        "format": fmt,
        "block_size": block,
        "scale_types": (
            {
                "weight": "FLOAT8E4M3FN",
                "weight_scale": "E8M0 (stored UINT8)",
                "activation": "MXFP8 dynamic",
            }
            if fmt == "mxfp8"
            else {
                "weight": "FLOAT4E2M1",
                "weight_scale": "FLOAT8E4M3FN",
                "global_scales": "FLOAT32",
                "activation": "NVFP4 dynamic (static global scale)",
            }
        ),
        "layers": list(per_layer),
        "n_layers": len(per_layer),
        "n_gemms": len(replaced),
        "opset": QUANT_OPSET,
        "ir_version": int(model.ir_version),
    }
    if fmt == "nvfp4":
        info["amax"] = {k: v["amax"] for k, v in per_layer.items()}
    return model, info


def _graph_reads(graph) -> set:
    """Every tensor name read by a node of ``graph`` or of its control-flow bodies."""
    from onnx import AttributeProto

    reads = set()
    for n in graph.node:
        reads.update(t for t in n.input if t)
        for a in n.attribute:
            if a.type == AttributeProto.GRAPH:
                reads |= _graph_reads(a.g)
            elif a.type == AttributeProto.GRAPHS:
                for sub in a.graphs:
                    reads |= _graph_reads(sub)
    return reads


def _drop_dead_weight_copies(graph, initializers) -> int:
    """Remove ``Cast`` / ``Identity`` copies of these initializers nothing reads.

    The typed-graph rewrite casts an initializer it shares with an fp32 reader,
    and the exporter reads a weight used twice through an ``Identity``; once the
    quantized layers read their new weights, such copies may be left without
    readers.
    """
    copies = set(initializers)
    for n in graph.node:  # topological order: copies of copies follow
        if n.op_type in ("Cast", "Identity") and n.input and n.input[0] in copies:
            copies.update(o for o in n.output if o)
    removed = 0
    while True:
        reads = _graph_reads(graph) | {o.name for o in graph.output}
        dead = [
            n
            for n in graph.node
            if n.op_type in ("Cast", "Identity")
            and n.input
            and n.input[0] in copies
            and not any(o in reads for o in n.output)
        ]
        if not dead:
            return removed
        drop = {id(n) for n in dead}
        keep = [n for n in graph.node if id(n) not in drop]
        del graph.node[:]
        graph.node.extend(keep)
        removed += len(dead)


def check_quantized_graph(model) -> str:
    """Run ``onnx.checker`` (full check when under 2 GB); return what was checked.

    The ``trt`` domain ops are not ONNX ops: the checker validates every other
    node, the opset / IR declaration and the types around them.
    """
    import onnx

    if model.ByteSize() < 2_000_000_000:
        onnx.checker.check_model(model, full_check=True)
        return "valid ONNX (full check; trt-domain ops are TensorRT's)"
    onnx.checker.check_model(model)
    return "structure checked (above 2 GB: types not checked)"


def write_quantized_graph(
    typed_path: Path, spec: QuantizationSpec, out_path: Optional[Path] = None
) -> Tuple[Path, dict]:
    """Quantize the layers of a typed (FP16-E) graph file and save the result.

    Maps ``spec.modules`` to the graph's ``MatMul`` / ``Gemm`` nodes by weight
    value, rewrites them (:func:`rewrite_quantized`, from the torch modules' fp32
    weights), checks the result (:func:`check_quantized_graph`) and saves it.

    Args:
        typed_path: The typed graph (``tensorrt_graph/model.fp16.onnx``).
        spec: What to quantize.
        out_path: Where to write; default ``model.<format>.onnx`` beside
            ``typed_path``.

    Returns:
        ``(path, info)``: ``info`` from :func:`rewrite_quantized` plus
        ``not_in_graph`` (selected layers that never run, e.g. blocks after the
        last tapped one) and ``graph_validity``.

    Raises:
        ValueError: None of the selected layers is in the graph.
    """
    import onnx

    require_onnx_for_quantization()
    typed_path = Path(typed_path)
    model = onnx.load(str(typed_path))
    mapped, absent = map_linear_layers(model, spec.modules)
    if not mapped:
        raise ValueError(
            f"None of the {len(spec.modules)} layers selected for {spec.format} "
            f"quantization is in the exported graph (e.g. {next(iter(spec.modules), '')!r})."
        )
    if spec.format == "nvfp4":
        # Layers absent from the graph need no amax.
        amax = {
            m.module: spec.act_amax[m.module]
            for m in mapped
            if m.module in (spec.act_amax or {})
        }
    else:
        amax = None
    if absent:
        from loguru import logger

        logger.warning(
            f"{spec.format}: {len(absent)} of {len(spec.modules)} selected layers have "
            "no weight in the exported graph (they never run, e.g. encoder blocks "
            f"after the last tapped one) and stay unquantized: "
            f"{', '.join(absent[:4])}{' ...' if len(absent) > 4 else ''} (recorded "
            "as not_in_graph)."
        )
    qmodel, info = rewrite_quantized(model, mapped, spec.format, act_amax=amax)
    del model
    info["graph_validity"] = check_quantized_graph(qmodel)
    info["not_in_graph"] = list(absent)
    if out_path is None:
        stem = typed_path.name.split(".")[0]
        out_path = typed_path.parent / f"{stem}.{spec.format}.onnx"
    data = out_path.parent / (out_path.name + ".data")
    if data.exists():
        data.unlink()
    big = qmodel.ByteSize() > 1_800_000_000
    onnx.save_model(
        qmodel,
        str(out_path),
        save_as_external_data=big,
        all_tensors_to_one_file=True,
        location=data.name,
    )
    return out_path, info
