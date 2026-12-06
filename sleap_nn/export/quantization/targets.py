"""Which layers to quantize, and where they are in an exported ONNX graph.

Layers are picked by module name on the torch model (globs, or by default every
``nn.Linear`` of the plain-ViT encoder) and located in the graph **by weight
value**: an ``nn.Linear`` traced to ONNX becomes ``MatMul(x, W^T)`` (``W^T``
stored as an initializer; fp32, or rounded to fp16 / bf16 by the typed-graph
rewrite) or, on a 2-D input, ``Gemm(x, W, b, transB=1)``, so the initializer
equal to the module's weight identifies the layer whatever the node and tensor
names (exporters rename them freely).
"""

from __future__ import annotations

import fnmatch
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn


def vit_encoders(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """The plain-ViT encoders inside ``model``, as ``(module name, module)``.

    A :class:`~sleap_nn.architectures.pretrained.PretrainedBackbone` with an
    isotropic encoder that has attention (DINOv2 / v3, CLIP, SigLIP ...: its
    ``enc``), and the ``encoder`` of a ``bbox_detr``
    :class:`~sleap_nn.architectures.detr.dinov2_windowed.WindowedDinov2Backbone`:
    the same models whose fp16 engines get fp32 attention logits
    (:func:`~sleap_nn.export.exporters.tensorrt_exporter.has_plain_vit`).
    """
    from sleap_nn.architectures.detr.dinov2_windowed import WindowedDinov2Backbone
    from sleap_nn.architectures.pretrained import PretrainedBackbone

    def has_attention(module: nn.Module) -> bool:
        return any(
            isinstance(m, nn.MultiheadAttention)
            or "attention" in type(m).__name__.lower()
            for m in module.modules()
        )

    found = []
    for name, m in model.named_modules():
        prefix = f"{name}." if name else ""
        if isinstance(m, WindowedDinov2Backbone):
            found.append((prefix + "encoder", m.encoder))
        elif (
            isinstance(m, PretrainedBackbone)
            and bool(getattr(m, "isotropic", False))
            and getattr(m, "enc", None) is not None
            and has_attention(m)
        ):
            found.append((prefix + "enc", m.enc))
    return found


def select_quant_targets(
    model: nn.Module,
    patterns: Optional[Sequence[str]] = None,
    block_size: int = 16,
) -> Dict[str, nn.Linear]:
    """The ``nn.Linear`` layers to quantize, by module name (relative to ``model``).

    Args:
        model: The network (a :class:`~sleap_nn.architectures.model.Model`).
        patterns: ``fnmatch`` globs on module names (e.g.
            ``"backbone.enc.*.mlp.fc*"``). Every glob must match at least one
            ``nn.Linear``, and every matched layer's input size must be a multiple
            of ``block_size``. ``None`` / empty: every ``nn.Linear`` of the
            plain-ViT encoder(s) (:func:`vit_encoders`) whose input size is a
            multiple of ``block_size`` (others are left unquantized).
        block_size: The format's block size (scales run along the input
            dimension).

    Returns:
        ``{module name: module}`` in module order.

    Raises:
        ValueError: No layer to quantize, a glob that matches no ``nn.Linear``,
            or an explicitly selected layer whose input size does not fit the
            block size.
    """
    linears = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    if patterns:
        chosen: Dict[str, nn.Linear] = {}
        for pat in patterns:
            hits = [n for n in linears if fnmatch.fnmatchcase(n, pat)]
            if not hits:
                raise ValueError(
                    f"Quantization target {pat!r} matches no nn.Linear layer. "
                    f"Layer names look like {next(iter(linears), '<none>')!r}."
                )
            for n in hits:
                chosen[n] = linears[n]
        bad = [n for n, m in chosen.items() if m.in_features % block_size]
        if bad:
            raise ValueError(
                f"{len(bad)} selected layer(s) have an input size that is not a "
                f"multiple of the block size {block_size} (e.g. {bad[0]!r}: "
                f"{chosen[bad[0]].in_features}); they cannot be quantized."
            )
        return {n: chosen[n] for n in linears if n in chosen}
    encoders = vit_encoders(model)
    if not encoders:
        raise ValueError(
            "No plain-ViT encoder found: MXFP8 / NVFP4 export quantizes a plain-ViT "
            "encoder's linear layers by default. Name the layers to quantize "
            "explicitly (--quant-targets) for other models."
        )
    out: Dict[str, nn.Linear] = {}
    for prefix, enc in encoders:
        for n, m in enc.named_modules():
            if isinstance(m, nn.Linear) and m.in_features % block_size == 0:
                out[f"{prefix}.{n}" if n else prefix] = m
    if not out:
        raise ValueError(
            f"The plain-ViT encoder has no linear layer whose input size is a "
            f"multiple of {block_size}."
        )
    return out


@dataclass
class MappedLayer:
    """A torch ``nn.Linear`` located in an ONNX graph.

    Attributes:
        module: Module name (relative to the quantized model).
        nodes: Names of the nodes computing it: ``MatMul(x, W^T)`` (inputs of 3 or
            more dims) or ``Gemm(x, W, b)`` (2-D inputs). Several when the module
            runs more than once (the exporter then reads the weight through
            ``Identity`` copies).
        initializer: The graph initializer holding its weight (``W^T`` for
            ``MatMul``, ``W`` for ``Gemm(transB=1)``).
        weight_dtype: ONNX ``TensorProto`` data type of that initializer.
        weight: The module's weight as a ``MatMul`` reads it, ``(K, M)`` fp32
            (``W^T``), from the torch module (not the graph's rounded copy).
        node_dtypes: The float type each node computes in: its weight operand's
            (the initializer's, or a ``Cast``'s target type).
        node_outputs: The first output tensor of each node (identifies it in the
            graph: node names may repeat or be empty, tensor names may not).
        node_ops: ``"MatMul"`` or ``"Gemm"`` for each node.
    """

    module: str
    nodes: List[str]
    initializer: str
    weight_dtype: int
    weight: torch.Tensor = field(repr=False)
    node_dtypes: List[int] = field(default_factory=list)
    node_outputs: List[str] = field(default_factory=list)
    node_ops: List[str] = field(default_factory=list)


def _array_key(a: np.ndarray) -> Tuple[Tuple[int, ...], str, str]:
    a = np.ascontiguousarray(a)
    return (tuple(a.shape), a.dtype.str, hashlib.sha256(a.tobytes()).hexdigest())


def _as_onnx_dtype_bytes(w: torch.Tensor, data_type: int) -> Optional[np.ndarray]:
    """A weight rounded the way the typed-graph rewrite stores it (``None``: unknown)."""
    from onnx import TensorProto

    if data_type == TensorProto.FLOAT:
        return w.numpy()
    if data_type == TensorProto.FLOAT16:
        return w.numpy().astype(np.float16)
    if data_type == TensorProto.BFLOAT16:
        from sleap_nn.export.exporters.onnx_precision import _bf16_bits

        return _bf16_bits(w.numpy())
    return None


def _initializer_array(init) -> np.ndarray:
    """An initializer's values in its own storage type (bf16 as uint16 bits)."""
    from onnx import TensorProto, numpy_helper

    if init.data_type == TensorProto.BFLOAT16:
        if init.raw_data:
            return np.frombuffer(init.raw_data, dtype=np.uint16).reshape(
                tuple(init.dims)
            )
        return np.asarray(init.int32_data, dtype=np.uint16).reshape(tuple(init.dims))
    return numpy_helper.to_array(init)


#: Ops a weight passes through unchanged on its way to its reader (the typed-graph
#: rewrite casts shared initializers; the exporter copies a weight read twice).
_PASS_THROUGH = ("Cast", "Identity")


def _attr(node, name: str, default):
    from onnx import helper

    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _linear_read(node, slot: int) -> Optional[str]:
    """How ``node`` reads a weight in input ``slot`` as a linear layer.

    ``"T"``: as ``W^T`` (``MatMul`` operand 1, ``Gemm`` operand 1 with
    ``transB=0``); ``"W"``: as ``W`` (``Gemm(transB=1)``, what ``nn.Linear`` on a
    2-D input exports). ``None``: not as a plain linear layer (other ops, other
    slots, or a ``Gemm`` with ``transA`` / ``alpha`` / ``beta`` set).
    """
    if slot != 1:
        return None
    if node.op_type == "MatMul":
        return "T"
    if node.op_type == "Gemm":
        plain = (
            _attr(node, "transA", 0) == 0
            and float(_attr(node, "alpha", 1.0)) == 1.0
            and (len(node.input) < 3 or float(_attr(node, "beta", 1.0)) == 1.0)
        )
        if plain:
            return "W" if _attr(node, "transB", 0) else "T"
    return None


def map_linear_layers(
    model_proto, modules: Dict[str, nn.Linear]
) -> Tuple[List[MappedLayer], List[str]]:
    """Find the node(s) computing each layer in a graph, by weight value.

    A layer is computed by ``MatMul(x, W^T)`` or ``Gemm(x, W, b, transB=1)``
    (``Gemm(transB=0)`` with ``W^T`` too) whose weight operand is a 2-D
    initializer, directly or through ``Cast`` / ``Identity`` nodes. The
    initializer must equal the module's ``W^T`` or ``W`` rounded to its type, in
    the orientation its readers expect.

    Args:
        model_proto: The ``onnx.ModelProto`` (fp32 or typed graph).
        modules: ``{module name: nn.Linear}`` (:func:`select_quant_targets`).

    Returns:
        ``(mapped, absent)``: the located layers (in ``modules`` order), and the
        names of layers whose weight is in no node of the graph (e.g. blocks after
        the last tapped one, which never run).

    Raises:
        ValueError: Two layers with identical weights (the graph cannot tell them
            apart), or a layer whose weight is in the graph but read by something
            other than such ``MatMul`` / ``Gemm`` nodes.
    """
    g = model_proto.graph
    inits = {t.name: t for t in g.initializer}
    producer = {o: n for n in g.node for o in n.output if o}

    def weight_source(tensor: str) -> Tuple[Optional[str], Optional[int]]:
        """(initializer, the type it is read as) behind a tensor, if any."""
        read_type = None
        for _ in range(len(g.node) + 1):
            if tensor in inits:
                if read_type is None:
                    read_type = int(inits[tensor].data_type)
                return tensor, read_type
            node = producer.get(tensor)
            if node is None or node.op_type not in _PASS_THROUGH or not node.input:
                return None, None
            if node.op_type == "Cast" and read_type is None:
                read_type = int(_attr(node, "to", 0))  # the cast nearest the reader
            tensor = node.input[0]
        return None, None

    # initializer -> (node, how it reads the weight, read type) for linear readers
    readers: Dict[str, List[Tuple[object, str, int]]] = defaultdict(list)
    other_readers: Dict[str, List[str]] = defaultdict(list)
    for n in g.node:
        if n.op_type in _PASS_THROUGH:
            continue
        for i, t in enumerate(n.input):
            src, dtype = weight_source(t) if t else (None, None)
            if src is None:
                continue
            how = _linear_read(n, i)
            if how is None:
                other_readers[src].append(f"{n.op_type} {n.name!r} (input {i})")
            else:
                readers[src].append((n, how, dtype))

    index: Dict[Tuple, str] = {}
    for name in dict.fromkeys(list(readers) + list(other_readers)):
        init = inits[name]
        if len(init.dims) == 2:
            index.setdefault(_array_key(_initializer_array(init)), name)

    dtypes = sorted({inits[n].data_type for n in index.values()})
    mapped: List[MappedLayer] = []
    absent: List[str] = []
    owner: Dict[str, str] = {}
    for mod_name, mod in modules.items():
        w = mod.weight.detach().float().cpu().contiguous()
        w_km = w.t().contiguous()
        found = stored = None
        for dt in dtypes:
            for orient, arr in (("T", w_km), ("W", w)):
                a = _as_onnx_dtype_bytes(arr, dt)
                hit = index.get(_array_key(a)) if a is not None else None
                if hit is not None and inits[hit].data_type == dt:
                    found, stored = hit, orient
                    break
            if found is not None:
                break
        if found is None:
            absent.append(mod_name)
            continue
        if found in owner:
            raise ValueError(
                f"Layers {owner[found]!r} and {mod_name!r} have identical weights: the "
                "graph cannot tell them apart. Quantize them both or neither "
                "(--quant-targets)."
            )
        owner[found] = mod_name
        square = w.shape[0] == w.shape[1] and torch.equal(w, w_km)
        wrong = [
            f"{n.op_type} {n.name!r} (reads it as {'W' if how == 'W' else 'W^T'})"
            for n, how, _ in readers.get(found, [])
            if how != stored and not square
        ]
        if other_readers.get(found) or wrong or not readers.get(found):
            raise ValueError(
                f"The weight of {mod_name!r} ({found!r}) is read by "
                f"{', '.join(other_readers.get(found, []) + wrong) or 'no node'}: only "
                "a linear layer computed as MatMul(x, W^T) or Gemm(x, W, b, "
                "transB=1) can be quantized."
            )
        nodes = readers[found]
        mapped.append(
            MappedLayer(
                module=mod_name,
                nodes=[n.name for n, _, _ in nodes],
                initializer=found,
                weight_dtype=int(inits[found].data_type),
                weight=w_km,
                node_dtypes=[dt for _, _, dt in nodes],
                node_outputs=[n.output[0] for n, _, _ in nodes],
                node_ops=[n.op_type for n, _, _ in nodes],
            )
        )
    return mapped, absent


def module_names_matching(names: Iterable[str], block: int, sub: str) -> List[str]:
    """Module names ending in ``blocks.<block>.<attn|mlp>.<sub>`` (legacy amax keys).

    Older checkpoints keyed activation ``amax`` by ``"<block>:<sub>"`` (e.g.
    ``"2:fc2"``); this resolves such a key against a model's layer names.
    """
    out = []
    for n in names:
        parts = n.split(".")
        if (
            len(parts) >= 4
            and parts[-1] == sub
            and parts[-2] in ("attn", "mlp")
            and parts[-3] == str(block)
            and parts[-4] in ("blocks", "layer", "layers")
        ):
            out.append(n)
    return out
