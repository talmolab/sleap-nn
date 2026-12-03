"""Reduced precision carried by an ONNX graph, for strongly typed TensorRT builds.

TensorRT 11 builds every network strongly typed: each tensor runs in the type the
graph gives it, and the builder flags that let TensorRT 10 pick fp16 / bf16 kernels
by itself (weak typing) are gone. :func:`cast_onnx_precision` rewrites an fp32 graph
so that the chosen nodes compute in fp16 or bf16: their float initializers are
converted, ``Cast`` nodes are inserted where a tensor crosses between fp32 and the
reduced type, and the graph's inputs and outputs keep their fp32 types.

Which nodes run in the reduced type follows the rules sleap-nn's TensorRT 10 builds
use, so the same ``--precision`` means the same thing on both versions:

- ``scope``: only nodes inside it are converted: the node's name (TorchScript export,
  ``/model/backbone/...``) or its module path (the dynamo exporter's
  ``pkg.torch.onnx.name_scopes``) contains it, e.g. ``"backbone/"``; ``None``
  converts every eligible node.
- Under fp16, nodes fed by a constant beyond fp16's range (|x| > 65504, e.g. the 1e9
  sentinels that mask absent peaks), and the float values computed from it downstream,
  stay fp32 (ModelOpt AutoCast keeps these from initializer and measured magnitudes).
- The normalization ops, reductions, ``Pow``, ``Sqrt``, ``Reciprocal``, ``Exp`` and
  ``Log`` stay in fp32 (:data:`_KEEP_FP32_OPS`; fp16 overflows there first). A norm
  decomposed into elementwise ops keeps only those ops in fp32: its ``Sub`` / ``Add``
  / ``Div`` / ``Mul`` follow the scope (current exports use ``LayerNormalization``).
- Transposed convolutions stay in fp32 under bf16 (no bf16 kernel), and so does the
  node feeding one: TensorRT 11 fuses a bf16 -> fp32 -> bf16 cast pair around an
  fp32 deconvolution into a bf16 deconvolution, which it cannot build.
- Nodes whose output type is fixed by an attribute or that carry subgraphs
  (``Cast``, ``Constant``, ``ConstantOfShape``, ``If``, ``Loop`` ...) are never
  converted; neither are integer / boolean tensors or the float inputs that the
  ONNX operator definition fixes to float32 (``Resize`` roi / scales).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple, Union

import numpy as np

#: Ops computed in fp32 even inside the reduced-precision scope (overflow / accuracy).
_KEEP_FP32_OPS = frozenset(
    {
        "LayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "LpNormalization",
        "RMSNormalization",
        "ReduceMean",
        "ReduceSum",
        "ReduceSumSquare",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceProd",
        "Pow",
        "Sqrt",
        "Reciprocal",
        "Exp",
        "Log",
        "CumSum",
    }
)

#: Ops kept in fp32 under bf16 only (no bf16 kernel in TensorRT 10).
_KEEP_FP32_OPS_BF16 = frozenset({"ConvTranspose"})

#: Ops never converted: output type fixed by an attribute, subgraphs, quantization,
#: random / index generators.
_NEVER_CONVERT = frozenset(
    {
        "Cast",
        "CastLike",
        "Constant",
        "ConstantOfShape",
        "EyeLike",
        "Range",
        "If",
        "Loop",
        "Scan",
        "QuantizeLinear",
        "DequantizeLinear",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
        "Multinomial",
        "Shape",
        "Size",
        "NonZero",
    }
)

#: Largest finite fp16 magnitude: a node fed by a constant beyond it stays fp32 under fp16
#: (e.g. the 1e9 sentinels that mask absent peaks); ModelOpt AutoCast's ``init_max``.
_FP16_MAX = 65504.0

#: Float inputs whose type the operator definition fixes (never cast).
_FIXED_FLOAT_INPUTS = {"Resize": (1, 2), "Upsample": (1,)}


def _bf16_bits(a: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns (round to nearest even), as uint16."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    nan = np.isnan(a)
    out = rounded.astype(np.uint16)
    if nan.any():
        out[nan] = 0x7FC0
    return out


def _convert_initializer(init, low: int) -> None:
    """Convert an fp32 TensorProto in place to fp16 / bf16."""
    from onnx import TensorProto, numpy_helper

    a = numpy_helper.to_array(init).astype(np.float32)
    if low == TensorProto.FLOAT16:
        raw = a.astype(np.float16).tobytes()
    else:
        raw = _bf16_bits(a).tobytes()
    dims = list(init.dims)
    name = init.name
    init.Clear()
    init.name = name
    init.dims.extend(dims)
    init.data_type = low
    init.raw_data = raw


def _tensor_types(model) -> Dict[str, int]:
    """Element type of every tensor the graph names (after shape inference)."""
    import onnx

    from onnx import shape_inference

    if model.ByteSize() > 1_500_000_000:
        # Types need no weights: infer on a copy whose initializers carry no data
        # (shape inference serializes the model, which protobuf caps at 2 GB).
        light = onnx.ModelProto()
        light.CopyFrom(model)
        for init in light.graph.initializer:
            init.ClearField("raw_data")
            for f in ("float_data", "int32_data", "int64_data", "double_data"):
                init.ClearField(f)
            del init.external_data[:]
            init.data_location = 0
        model_for_types = light
    else:
        model_for_types = model
    try:
        inferred = shape_inference.infer_shapes(model_for_types, strict_mode=False)
    except Exception:  # pragma: no cover - inference is best effort
        inferred = model
    g = inferred.graph
    types: Dict[str, int] = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            types[vi.name] = vi.type.tensor_type.elem_type
    for init in g.initializer:
        types[init.name] = init.data_type
    for node in g.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    types[node.output[0]] = attr.t.data_type
    return types


def _subgraph_outer_reads(graph) -> Set[str]:
    """Names that the control-flow bodies of ``graph``'s nodes read from outside them."""
    from onnx import AttributeProto

    def body_reads(body) -> Set[str]:
        defined = {i.name for i in body.input} | {i.name for i in body.initializer}
        reads: Set[str] = set()
        for node in body.node:
            reads.update(t for t in node.input if t and t not in defined)
            for a in node.attribute:
                for sub in _subgraphs(a, AttributeProto):
                    reads.update(t for t in body_reads(sub) if t not in defined)
            defined.update(t for t in node.output if t)
        return reads

    out: Set[str] = set()
    for node in graph.node:
        for a in node.attribute:
            for sub in _subgraphs(a, AttributeProto):
                out |= body_reads(sub)
    return out


def _subgraphs(attr, AttributeProto) -> list:
    if attr.type == AttributeProto.GRAPH:
        return [attr.g]
    if attr.type == AttributeProto.GRAPHS:
        return list(attr.graphs)
    return []


def _constant_values(graph, max_elements: int = 1_000_000) -> Dict[str, "np.ndarray"]:
    """Values of the tensors computed from constants only.

    Initializers, Constant nodes in every attribute form, and nodes whose inputs are
    all such values, evaluated one node at a time by ONNX's reference evaluator; large
    or failing nodes are skipped.
    """
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    values: Dict[str, np.ndarray] = {}
    for init in graph.initializer:
        if int(np.prod(init.dims)) <= max_elements:
            try:
                values[init.name] = numpy_helper.to_array(init)
            except Exception:  # noqa: BLE001 -- e.g. external data not loaded
                pass
    for node in graph.node:
        if any(a.type in (5, 10) for a in node.attribute):  # GRAPH / GRAPHS
            continue
        if node.op_type != "Constant" and not (
            node.input and all((not t) or t in values for t in node.input)
        ):
            continue
        try:
            feeds = {t: values[t] for t in node.input if t}
            outs = ReferenceEvaluator(node).run(None, feeds)
        except Exception:  # noqa: BLE001 -- ops the reference cannot run: unknown
            continue
        for name, v in zip(node.output, outs):
            v = np.asarray(v)
            if name and v.size <= max_elements:
                values[name] = v
    return values


def _scope_path(node) -> str:
    """Where a node sits: its name, plus its module path when the exporter recorded one.

    TorchScript exports name nodes by module path (``/model/backbone/.../Conv``); the
    dynamo exporter names them ``node_*`` and records the path in the node's
    ``pkg.torch.onnx.name_scopes`` metadata (dotted module names), rendered here as
    ``/model/backbone/...`` so the same scope string matches both.
    """
    import ast

    path = node.name or ""
    for prop in node.metadata_props:
        if prop.key == "pkg.torch.onnx.name_scopes":
            try:
                scopes = ast.literal_eval(prop.value)
            except (ValueError, SyntaxError):
                continue
            if scopes:
                path += " /" + str(scopes[-1]).replace(".", "/") + "/"
    return path


def _scope_matches(
    path: str,
    scope: Optional[Union[str, Sequence[str]]],
    exclude_scopes: Optional[Iterable[str]] = None,
) -> bool:
    """Whether ``path`` falls inside ``scope`` and outside ``exclude_scopes``.

    ``scope`` may be ``None`` (whole graph), a single substring, or a sequence
    of substrings (matches if any substring is present in ``path``). Any match
    in ``exclude_scopes`` overrides ``scope`` and keeps the node in fp32.
    """
    if scope is not None:
        if isinstance(scope, str):
            if scope not in path:
                return False
        elif not any(s in path for s in scope):
            return False
    if exclude_scopes and any(ex in path for ex in exclude_scopes):
        return False
    return True


#: Ops an attention block may put between its logits product and the softmax: scale,
#: mask, bias, soft-capping, layout. :func:`_find_attention_logits` walks through them.
_LOGITS_PATH_OPS = frozenset(
    {
        "Mul",
        "Div",
        "Add",
        "Sub",
        "Where",
        "Cast",
        "Reshape",
        "Transpose",
        "Unsqueeze",
        "Squeeze",
        "Expand",
        "Identity",
        "Tanh",
        "Neg",
        "Clip",
        "Abs",
    }
)


def _constant_tensors(graph) -> Set[str]:
    """Tensors that depend only on initializers and constants (weights, folded or not)."""
    const = {i.name for i in graph.initializer}
    for n in graph.node:  # ONNX graphs are topologically sorted
        ins = [i for i in n.input if i]
        if n.op_type == "Constant" or (ins and all(i in const for i in ins)):
            const.update(t for t in n.output if t)
    return const


def _subgraph_softmaxes(graph) -> int:
    """Softmax nodes inside control-flow bodies (If / Loop / Scan), recursively."""
    count = 0
    for n in graph.node:
        for a in n.attribute:
            for sub in list(a.graphs) + ([a.g] if a.HasField("g") else []):
                count += sum(m.op_type == "Softmax" for m in sub.node)
                count += _subgraph_softmaxes(sub)
    return count


def _find_attention_logits(model, max_depth: int = 8) -> dict:
    """The logits products (Q.K^T) of a graph's attention blocks, found by structure.

    For each ``Softmax`` node, walk upstream from its input through scale, mask, bias,
    soft-capping and layout ops (:data:`_LOGITS_PATH_OPS`), at most ``max_depth``
    steps, and collect EVERY ``MatMul`` / ``Einsum`` met whose two inputs are both
    computed (neither depends only on initializers and constants: a linear layer's
    weight, transposed or not, is a constant). The walk does not pass through a
    product. Every candidate is kept: when a softmax has more than one (relative-
    position terms, scores carried over from the previous block, a computed prior),
    all of them stay fp32 (the safe side) and the softmax is reported as ambiguous.
    Names play no part. A fused attention op has no product: its softmax, if any, is
    reported as unmatched. Softmax nodes inside control-flow bodies are counted, not
    handled.

    Returns:
        A dict: ``softmaxes`` (their node names, in graph order); ``products`` (the
        candidates' first output tensor names, unique in a graph, in graph order: what
        :func:`cast_onnx_precision` takes as ``keep_fp32_outputs``); ``by_softmax``
        (softmax -> its candidates); ``unmatched`` (softmaxes with none);
        ``ambiguous`` (softmax -> candidates, when more than one); ``shared``
        (product -> softmaxes, when more than one reach it); ``in_subgraphs`` (the
        number of softmaxes inside control-flow bodies).
    """
    g = model.graph
    producer = {t: n for n in g.node for t in n.output if t}
    const = _constant_tensors(g)
    by_softmax: Dict[str, list] = {}
    for sm in g.node:
        if sm.op_type != "Softmax" or not sm.input:
            continue
        cands, frontier, seen = [], [sm.input[0]], set()
        for _ in range(max_depth):
            nxt = []
            for t in frontier:
                n = producer.get(t)
                if n is None or id(n) in seen:
                    continue
                seen.add(id(n))
                if n.op_type in ("MatMul", "Einsum"):
                    ins = [i for i in n.input if i]
                    if len(ins) == 2 and not any(i in const for i in ins):
                        cands.append(n.output[0])
                    continue  # never walk past a product (or a linear layer)
                if n.op_type in _LOGITS_PATH_OPS:
                    nxt += [i for i in n.input if i and i not in const]
            if not nxt:
                break
            frontier = nxt
        by_softmax[sm.name or sm.output[0]] = cands
    order = {n.output[0]: k for k, n in enumerate(g.node) if n.output}
    products = sorted({t for c in by_softmax.values() for t in c}, key=order.get)
    readers: Dict[str, list] = defaultdict(list)
    for s, c in by_softmax.items():
        for t in c:
            readers[t].append(s)
    return {
        "softmaxes": list(by_softmax),
        "products": products,
        "by_softmax": by_softmax,
        "unmatched": [s for s, c in by_softmax.items() if not c],
        "ambiguous": {s: c for s, c in by_softmax.items() if len(c) > 1},
        "shared": {t: r for t, r in readers.items() if len(r) > 1},
        "in_subgraphs": _subgraph_softmaxes(g),
    }


def _beyond_fp16_range(g, types: Dict[str, int]) -> Set[str]:
    """Float tensors that hold (or are computed from) a value beyond fp16's range.

    The graph's constant values are folded (initializers of any size, Constant nodes
    in every form, ``ConstantOfShape`` fill values, and nodes computed only from
    constants: an int64 1e9 cast to float, a product of two in-range constants ...);
    a float constant with a finite |x| > 65504 (e.g. the 1e9 sentinels that mask
    absent peaks) is such a tensor, and so is every float output of a node that reads
    one, followed downstream.

    Args:
        g: An ``onnx.GraphProto``.
        types: Element type of each tensor (:func:`_tensor_types`).

    Returns:
        The names of those tensors.
    """
    from onnx import TensorProto, numpy_helper

    FLOAT = TensorProto.FLOAT
    big: Set[str] = set()
    consts = _constant_values(g)
    for init in g.initializer:  # every initializer, whatever its size (folding
        if init.name in consts or init.data_type != FLOAT:  # is capped, not this)
            continue
        try:
            a = numpy_helper.to_array(init)
        except Exception:  # noqa: BLE001 -- external data not loaded
            continue
        a = a[np.isfinite(a)]
        if a.size and float(np.abs(a).max()) > _FP16_MAX:
            big.add(init.name)

    for node in g.node:  # a fill value, whatever the (runtime) shape
        if node.op_type == "ConstantOfShape" and node.output[0] not in consts:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)
    for name, a in consts.items():
        if types.get(name, FLOAT if a.dtype.kind == "f" else None) != FLOAT:
            continue
        a = a[np.isfinite(a)]  # inf / NaN exist in fp16 (NaN fills absent peaks)
        if a.size and float(np.abs(a).max()) > _FP16_MAX:
            big.add(name)
    # Values built from such a constant can stay that large downstream (e.g. a
    # mask times 1e9, then a max over it): follow them through the float ops.
    if big:
        for node in g.node:
            if any(t in big for t in node.input):
                big.update(t for t in node.output if t and types.get(t) == FLOAT)
    return big


def beyond_fp16_range_tensors(model) -> Set[str]:
    """Names of the float tensors of ``model`` holding values beyond fp16's range.

    See :func:`_beyond_fp16_range`. Used to keep the layers computing them in fp32
    on TensorRT 10's builder-flag (weak typing) fp16 builds, as the strongly typed
    rewrite (:func:`cast_onnx_precision`) does.
    """
    return _beyond_fp16_range(model.graph, _tensor_types(model))


def cast_onnx_precision(
    model,
    precision: str,
    scope: Optional[Union[str, Sequence[str]]] = None,
    keep_fp32_ops: Optional[Iterable[str]] = None,
    keep_fp32_outputs: Optional[Iterable[str]] = None,
    exclude_scopes: Optional[Iterable[str]] = None,
) -> Tuple[object, dict]:
    """Rewrite an fp32 ONNX graph so chosen nodes compute in fp16 or bf16.

    Args:
        model: An ``onnx.ModelProto`` with an fp32 graph (not modified).
        precision: ``"fp16"`` or ``"bf16"``.
        scope: Convert only nodes whose name/module path contains this substring
            (or any substring in a sequence of scopes); ``None`` for all.
        keep_fp32_ops: Op types kept in fp32 (default :data:`_KEEP_FP32_OPS`, plus
            :data:`_KEEP_FP32_OPS_BF16` for bf16).
        keep_fp32_outputs: Nodes kept in fp32 besides those, named by an output
            tensor (e.g. the attention logits products of
            :func:`_find_attention_logits`); counted as ``"fp32 island"``. ``None``
            (default): none.
        exclude_scopes: Optional substrings of node names/module paths kept in fp32
            even when they fall inside ``scope``.

    Returns:
        ``(new_model, info)``: the rewritten ``ModelProto`` (graph inputs and outputs
        keep their types) and a summary dict: ``reduced_nodes``,
        ``fp32_nodes_in_scope`` (by op type), ``casts_inserted``,
        ``initializers_converted``.

    Raises:
        ValueError: For a precision other than fp16 / bf16, or a graph with nothing
            to convert in ``scope``.
    """
    import onnx
    from onnx import TensorProto, helper

    if precision not in ("fp16", "bf16"):
        raise ValueError(
            f"cast_onnx_precision: precision must be fp16 or bf16, got {precision!r}"
        )
    low = TensorProto.FLOAT16 if precision == "fp16" else TensorProto.BFLOAT16
    FLOAT = TensorProto.FLOAT
    keep = set(_KEEP_FP32_OPS if keep_fp32_ops is None else keep_fp32_ops)
    if precision == "bf16" and keep_fp32_ops is None:
        keep |= _KEEP_FP32_OPS_BF16
    islands = set(keep_fp32_outputs or ())
    scope_norm: Optional[Union[str, Tuple[str, ...]]] = (
        tuple(scope) if scope is not None and not isinstance(scope, str) else scope
    )
    exclude_norm: Tuple[str, ...] = tuple(exclude_scopes) if exclude_scopes else ()

    copy = onnx.ModelProto()
    copy.CopyFrom(model)  # no serialization: works above protobuf's 2 GB limit
    model = copy
    g = model.graph
    types = _tensor_types(model)
    graph_outputs = {o.name for o in g.output}
    inits = {i.name: i for i in g.initializer}

    def float_in_slots(node) -> Set[int]:
        fixed = _FIXED_FLOAT_INPUTS.get(node.op_type, ())
        return {
            i
            for i, t in enumerate(node.input)
            if t and i not in fixed and types.get(t) == FLOAT
        }

    # Values beyond fp16's range (fp16 only): the nodes reading them stay fp32.
    big: Set[str] = _beyond_fp16_range(g, types) if precision == "fp16" else set()

    # Tensors that control-flow bodies (If / Loop / Scan) read from this graph: they
    # keep an fp32 copy, and an initializer they read is never converted.
    sub_reads = _subgraph_outer_reads(g)

    # 1. Which nodes run in the reduced type.
    reduced: Set[int] = set()
    kept_in_scope: Dict[str, int] = defaultdict(int)
    for k, node in enumerate(g.node):
        spath = _scope_path(node)
        if scope_norm is not None and not _scope_matches(spath, scope_norm):
            continue
        if exclude_norm and any(ex in spath for ex in exclude_norm):
            kept_in_scope["excluded scope"] += 1
            continue
        if node.op_type in _NEVER_CONVERT or any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for a in node.attribute
        ):
            continue
        out_types = [types.get(t) for t in node.output if t]
        unknown = (
            not out_types
            or any(t is None for t in out_types)
            or any(t and t not in types for t in node.input)
        )
        if unknown:
            # Shape inference could not type it (a custom-domain op, a plugin ...):
            # it stays fp32, and so may everything it feeds; counted, never silent.
            kept_in_scope["type unknown"] += 1
            continue
        if FLOAT not in out_types:
            continue
        if node.op_type in keep:
            kept_in_scope[node.op_type] += 1
            continue
        if islands and any(t in islands for t in node.output):
            kept_in_scope["fp32 island"] += 1
            continue
        if big and any(t in big for t in list(node.input) + list(node.output)):
            # reads, or itself computes, a value beyond fp16's range
            kept_in_scope["constant beyond fp16 range"] += 1
            continue
        reduced.add(k)
    if precision == "bf16" and "ConvTranspose" in keep:
        # The node feeding a kept (fp32) transposed convolution stays fp32 as well, so
        # no bf16 -> fp32 cast sits directly on the deconvolution's input.
        producer = {t: k for k, node in enumerate(g.node) for t in node.output if t}
        for node in g.node:
            if node.op_type != "ConvTranspose" or not node.input:
                continue
            k = producer.get(node.input[0])
            if k is not None and k in reduced:
                reduced.discard(k)
                kept_in_scope["input of ConvTranspose"] += 1
    if not reduced:
        raise ValueError(
            f"No node to convert to {precision}"
            + (f" in scope {scope!r}" if scope is not None else "")
            + ": check the scope against the graph's node names."
        )

    # Consumers of each tensor: (node index, input slot); (-1, -1) = a control-flow
    # body reads it (always in fp32).
    consumers: Dict[str, list] = defaultdict(list)
    for k, node in enumerate(g.node):
        for i, t in enumerate(node.input):
            if t:
                consumers[t].append((k, i))
    for t in sub_reads:
        consumers[t].append((-1, -1))

    def reads_low(k: int, i: int) -> bool:
        return k >= 0 and k in reduced and i in float_in_slots(g.node[k])

    # 2. Initializers whose every use is a reduced-type slot are converted in place.
    converted_inits = 0
    low_name: Dict[str, str] = {}  # fp32 tensor -> its reduced-type twin
    for name, init in inits.items():
        if init.data_type != FLOAT or not consumers.get(name) or name in graph_outputs:
            continue
        if all(reads_low(k, i) for k, i in consumers[name]):
            _convert_initializer(init, low)
            types[name] = low
            low_name[name] = name
            converted_inits += 1

    # 3. Rebuild the node list in order, inserting casts next to their use.
    casts = 0
    suffix = "__" + precision
    new_nodes = []
    for k, node in enumerate(g.node):
        if k in reduced:
            slots = float_in_slots(node)
            for i in sorted(slots):
                t = node.input[i]
                if t not in low_name:
                    low_name[t] = t + suffix
                    new_nodes.append(
                        helper.make_node(
                            "Cast", [t], [t + suffix], to=low, name=f"{t}{suffix}/Cast"
                        )
                    )
                    casts += 1
                node.input[i] = low_name[t]
            for j, t in enumerate(node.output):
                if not t or types.get(t) != FLOAT:
                    continue
                lo = t + suffix
                node.output[j] = lo
                low_name[t] = lo
                types[lo] = low
            new_nodes.append(node)
            for lo in node.output:
                if not lo.endswith(suffix) or types.get(lo) != low:
                    continue
                t = lo[: -len(suffix)]
                needs_fp32 = t in graph_outputs or any(
                    not reads_low(kk, ii) for kk, ii in consumers.get(t, [])
                )
                if needs_fp32:
                    new_nodes.append(
                        helper.make_node(
                            "Cast", [lo], [t], to=FLOAT, name=f"{t}/Cast_fp32"
                        )
                    )
                    casts += 1
        else:
            new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]  # stale types; TensorRT re-derives them from the graph
    if model.ByteSize() < 2_000_000_000:
        onnx.checker.check_model(model)  # (larger graphs: checked from their file)
    info = dict(
        precision=precision,
        scope=list(scope_norm) if isinstance(scope_norm, tuple) else scope_norm,
        unknown_type_nodes=kept_in_scope.get("type unknown", 0),
        reduced_nodes=len(reduced),
        fp32_nodes_in_scope=dict(sorted(kept_in_scope.items())),
        casts_inserted=casts,
        initializers_converted=converted_inits,
    )
    if exclude_norm:
        info["exclude_scopes"] = list(exclude_norm)
    return model, info
