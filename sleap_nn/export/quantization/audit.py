"""Check that TensorRT fused the quantized layers into block-scaled GEMMs.

TensorRT builds a quantize/dequantize pattern it cannot fuse as a plain
(higher-precision) GEMM plus separate quantize kernels: the engine still runs,
only slower and with extra rounding. The engine inspector (with detailed
profiling verbosity) lists every layer's input and weight data types; a fused
MXFP8 GEMM reads ``FP8`` values with ``FP8UE8M0`` scales, a fused NVFP4 GEMM
``FP4E2M1`` values with ``FP8`` scales.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, Iterable

#: Data types a fused GEMM of each format reads.
FUSED_GEMM_TYPES: Dict[str, frozenset] = {
    "mxfp8": frozenset({"FP8", "FP8UE8M0"}),
    "nvfp4": frozenset({"FP4E2M1", "FP8"}),
}


def layer_datatypes(layer: dict) -> frozenset:
    """The data types of an inspector layer's inputs and constants."""
    return frozenset(
        str(t.get("Datatype", ""))
        for key in ("Inputs", "Constants")
        for t in layer.get(key, []) or []
        if isinstance(t, dict) and t.get("Datatype")
    )


def gemm_type_counts(layers: Iterable[dict]) -> Dict[str, int]:
    """``{"<datatypes>": count}`` of the GEMM layers (types joined by ``+``)."""
    counts: Counter = Counter()
    for layer in layers:
        if "gemm" not in str(layer.get("LayerType", "")).lower():
            continue
        counts["+".join(sorted(layer_datatypes(layer))) or "none"] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def audit_layers(layers: Iterable[dict], fmt: str, expected: int) -> dict:
    """Count the fused block-scaled GEMMs among inspector layers.

    Args:
        layers: The ``"Layers"`` of the engine inspector's JSON.
        fmt: ``"mxfp8"`` or ``"nvfp4"``.
        expected: How many quantized GEMMs the graph has.

    Returns:
        ``{"format", "expected", "fused", "gemm_types", "ok"}``.
    """
    layers = list(layers)
    need = FUSED_GEMM_TYPES[fmt]
    fused = sum(
        1
        for layer in layers
        if "gemm" in str(layer.get("LayerType", "")).lower()
        and need <= layer_datatypes(layer)
    )
    return {
        "format": fmt,
        "expected": int(expected),
        "fused": int(fused),
        "gemm_types": gemm_type_counts(layers),
        "ok": fused >= expected,
    }


def inspect_engine(engine) -> list:
    """The inspector's per-layer records of a deserialized TensorRT engine.

    The engine must have been built with
    ``profiling_verbosity = ProfilingVerbosity.DETAILED`` (data types are
    omitted otherwise).
    """
    import tensorrt as trt

    inspector = engine.create_engine_inspector()
    data = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    return [x for x in data.get("Layers", []) if isinstance(x, dict)]


def audit_serialized_engine(serialized, fmt: str, expected: int, logger=None) -> dict:
    """Deserialize an engine and audit its fused GEMMs (:func:`audit_layers`)."""
    import tensorrt as trt

    runtime = trt.Runtime(logger or trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError("Could not deserialize the engine to audit it.")
    try:
        return audit_layers(inspect_engine(engine), fmt, expected)
    finally:
        del engine, runtime


def check_audit(result: dict) -> None:
    """Raise when fewer GEMMs were fused than quantized.

    Raises:
        RuntimeError: ``result["fused"] < result["expected"]``.
    """
    if not result["ok"]:
        raise RuntimeError(
            f"TensorRT fused only {result['fused']} of {result['expected']} "
            f"{result['format'].upper()} GEMMs (GEMM data types: "
            f"{result['gemm_types']}); the engine would run the rest unfused. Check "
            "the TensorRT version (>= 11) and GPU (compute capability >= 10.0)."
        )
