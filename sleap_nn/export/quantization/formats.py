"""Blackwell block-scaled number formats: MXFP8 and NVFP4.

One source of truth for the encoders, the weight quantizers written into
TensorRT graphs (:mod:`sleap_nn.export.quantization.rewrite`) and the NVFP4
fake quantizer used by quantization-aware training
(:mod:`sleap_nn.training.qat`), so the trained model and the engine round the
same way.

Formats (TensorRT 11 on compute capability >= 10.0):

- **MXFP8**: FP8 E4M3 values with one power-of-two scale (E8M0, a biased
  exponent byte) per 32 consecutive values. Weights are quantized here;
  activations are quantized by TensorRT at run time
  (``trt::TRT_MXFP8DynamicQuantize``). No calibration.
- **NVFP4**: FP4 E2M1 values (magnitudes ``0, 0.5, 1, 1.5, 2, 3, 4, 6``) with
  one FP8 E4M3 scale per 16 consecutive values and one fp32 global scale per
  tensor (``amax / (6 * 448)``, so the largest block scale fits FP8). Weights are
  quantized here; activations by TensorRT at run time
  (``trt::TRT_FP4DynamicQuantize``) with a global scale from a calibrated
  activation ``amax``.

Blocks run along the reduction dimension ``K``: the last axis of an activation
``(..., K)`` and of a torch ``nn.Linear`` weight ``(M, K)``, i.e. axis 0 of the
``(K, M)`` matrix an ONNX ``MatMul`` reads.

Rounding: FP4 rounds to nearest with ties to the even code (the encoders and the
fake quantizer agree bit for bit); FP8 conversions use torch's
``float8_e4m3fn`` cast (round to nearest even) after clamping to +-448.
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch

#: Largest FP4 E2M1 magnitude.
FP4_E2M1_MAX = 6.0
#: Largest FP8 E4M3 (fn) magnitude.
FP8_E4M3_MAX = 448.0
#: NVFP4 global-scale divisor: ``amax / 2688`` maps the largest block scale to 448.
NVFP4_GLOBAL_DIV = FP4_E2M1_MAX * FP8_E4M3_MAX
#: Smallest NVFP4 global scale (guards an all-zero tensor).
NVFP4_MIN_GLOBAL_SCALE = 1e-6
#: Block sizes TensorRT 11 implements.
MXFP8_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16
#: The FP4 E2M1 magnitudes, indexed by the 3 low bits of a code.
FP4_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
#: E8M0 exponent bias (byte = exponent + 127).
E8M0_BIAS = 127

TensorLike = Union[torch.Tensor, np.ndarray]


def _as_float_tensor(x: TensorLike) -> torch.Tensor:
    """A float32 torch view/copy of ``x`` (numpy arrays are wrapped, not copied)."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(x))
    return x.float()


#: ``(index, midpoint below it, midpoint inclusive)``: a magnitude at or past the
#: midpoint between two grid values rounds up. Exact midpoints go to the even
#: index, so the comparison alternates between ``>`` and ``>=``.
_FP4_STEPS = (
    (1, 0.25, False),
    (2, 0.75, True),
    (3, 1.25, False),
    (4, 1.75, True),
    (5, 2.50, False),
    (6, 3.50, True),
    (7, 5.00, False),
)


def fp4_e2m1_codes(x: TensorLike) -> torch.Tensor:
    """Round to FP4 E2M1 and return the 4-bit codes (``sign << 3 | index``).

    Values beyond +-6 saturate to +-6. Ties go to the even code: the midpoints
    ``0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5`` round to ``0, 1, 1, 2, 2, 4, 4``.
    The sign bit is set for every negative input, including values that round
    to zero (``-0``).

    Args:
        x: Values already divided by their block scale.

    Returns:
        ``uint8`` codes in ``[0, 15]``, same shape as ``x``.
    """
    x = _as_float_tensor(x)
    a = x.abs()
    idx = torch.zeros(a.shape, dtype=torch.uint8, device=a.device)
    for index, midpoint, inclusive in _FP4_STEPS:
        hit = a >= midpoint if inclusive else a > midpoint
        idx = torch.where(hit, index, idx)
    sign = (x < 0).to(torch.uint8) << 3
    return sign | idx


def fp4_e2m1_decode(codes: TensorLike) -> torch.Tensor:
    """FP4 E2M1 codes -> float32 values (inverse of :func:`fp4_e2m1_codes`)."""
    if isinstance(codes, np.ndarray):
        codes = torch.from_numpy(np.ascontiguousarray(codes))
    codes = codes.to(torch.uint8)
    grid = torch.tensor(FP4_E2M1_GRID, dtype=torch.float32, device=codes.device)
    mag = grid[(codes & 0x07).long()]
    return torch.where((codes & 0x08) != 0, -mag, mag)


def fp4_e2m1_round(x: TensorLike) -> torch.Tensor:
    """Round to the nearest FP4 E2M1 value (ties to even), saturating at +-6.

    Equal to ``fp4_e2m1_decode(fp4_e2m1_codes(x))`` (tested), computed in float
    without the code tensor (cheaper on large activations).
    """
    x = _as_float_tensor(x)
    a = x.abs()
    q = torch.zeros_like(a)
    for index, midpoint, inclusive in _FP4_STEPS:
        hit = a >= midpoint if inclusive else a > midpoint
        q = torch.where(hit, FP4_E2M1_GRID[index], q)
    return torch.where(x < 0, -q, q)


def pack_fp4(codes: TensorLike) -> torch.Tensor:
    """Pack FP4 codes two per byte: element ``2i`` in the low nibble, ``2i+1`` high.

    This is the layout of ONNX ``FLOAT4E2M1`` tensors and torch's
    ``float4_e2m1fn_x2``.

    Args:
        codes: Codes in row-major order; the element count must be even.

    Returns:
        A flat ``uint8`` tensor of ``numel / 2`` bytes.
    """
    if isinstance(codes, np.ndarray):
        codes = torch.from_numpy(np.ascontiguousarray(codes))
    flat = codes.reshape(-1).to(torch.uint8)
    if flat.numel() % 2:
        raise ValueError(
            f"FP4 packing needs an even element count, got {flat.numel()}."
        )
    return (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)


def unpack_fp4(packed: TensorLike) -> torch.Tensor:
    """Unpack bytes from :func:`pack_fp4` into a flat tensor of codes."""
    if isinstance(packed, np.ndarray):
        packed = torch.from_numpy(np.ascontiguousarray(packed))
    packed = packed.reshape(-1).to(torch.uint8)
    out = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=packed.device)
    out[0::2] = packed & 0x0F
    out[1::2] = packed >> 4
    return out


def fp8_e4m3_round(x: TensorLike) -> torch.Tensor:
    """Round to FP8 E4M3 (fn) after clamping to +-448; returns float32 values."""
    x = _as_float_tensor(x)
    return x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()


def encode_fp8_e4m3(x: TensorLike) -> torch.Tensor:
    """Encode to FP8 E4M3 (fn) bytes after clamping to +-448 (``uint8`` bit patterns)."""
    x = _as_float_tensor(x)
    q = x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8)


def decode_fp8_e4m3(raw: TensorLike) -> torch.Tensor:
    """FP8 E4M3 (fn) bytes -> float32."""
    if isinstance(raw, np.ndarray):
        raw = torch.from_numpy(np.ascontiguousarray(raw))
    return raw.to(torch.uint8).view(torch.float8_e4m3fn).float()


def e8m0_exponent(scale: TensorLike) -> torch.Tensor:
    """The smallest integer ``e`` with ``2**e >= scale``, exactly (``scale > 0``).

    Uses the binary exponent (``frexp``) rather than ``ceil(log2(.))``, whose
    rounding can land one below the true exponent just above a power of two.

    Args:
        scale: Positive float32 scales.

    Returns:
        ``int32`` exponents.
    """
    scale = _as_float_tensor(scale)
    mantissa, exponent = torch.frexp(scale)  # scale = m * 2**e, m in [0.5, 1)
    exponent = exponent.to(torch.int32)
    return torch.where(mantissa == 0.5, exponent - 1, exponent)


def _blocks_along_k(w_km: torch.Tensor, block_size: int) -> torch.Tensor:
    """``(K, M)`` -> ``(K / block, block, M)``, checking divisibility."""
    if w_km.ndim != 2:
        raise ValueError(
            f"Expected a 2-D (K, M) weight, got shape {tuple(w_km.shape)}."
        )
    k, m = w_km.shape
    if k % block_size:
        raise ValueError(
            f"The reduction dimension K={k} is not a multiple of the block size "
            f"{block_size}."
        )
    return w_km.reshape(k // block_size, block_size, m)


def quantize_weight_mxfp8(
    w_km: TensorLike, block_size: int = MXFP8_BLOCK_SIZE
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``(K, M)`` weight to MXFP8 along ``K``.

    Each block of ``block_size`` values along ``K`` gets the smallest power-of-two
    scale with ``amax / scale <= 448``: ``e = ceil(log2(amax / 448))`` on the
    float32 quotient, computed exactly (:func:`e8m0_exponent`) and raised by one
    in the rare case the rounded quotient fell below the exact one, so no value is
    clipped. All-zero blocks get exponent -126.

    Args:
        w_km: The weight as an ONNX ``MatMul`` reads it, ``(K, M)`` (the
            transpose of an ``nn.Linear`` weight), in fp32.
        block_size: Values per scale (TensorRT: 32).

    Returns:
        ``(values, scales)``: ``(K, M)`` FP8 E4M3 bytes and ``(K / block, M)``
        E8M0 bytes (``exponent + 127``), both ``uint8``.
    """
    w = _as_float_tensor(w_km)
    wb = _blocks_along_k(w, block_size)
    amax = wb.abs().amax(dim=1)  # (K / block, M)
    raw = torch.clamp_min(amax / FP8_E4M3_MAX, 2.0**-126)
    exp = e8m0_exponent(raw)
    # amax / 448 was rounded to float32: if it rounded down onto 2**e, amax can
    # exceed 448 * 2**e by an ulp. Compare exactly (448 * 2**e is exact).
    over = amax > torch.ldexp(torch.full_like(amax, FP8_E4M3_MAX), exp)
    exp = torch.clamp(exp + over.to(torch.int32), -E8M0_BIAS, E8M0_BIAS)
    scale = torch.ldexp(torch.ones_like(amax), exp)
    values = encode_fp8_e4m3((wb / scale[:, None, :]).reshape(w.shape))
    return values, (exp + E8M0_BIAS).to(torch.uint8)


def dequantize_mxfp8(
    values: TensorLike, scales: TensorLike, block_size: int = MXFP8_BLOCK_SIZE
) -> torch.Tensor:
    """MXFP8 bytes from :func:`quantize_weight_mxfp8` -> the ``(K, M)`` fp32 weight."""
    v = decode_fp8_e4m3(values)
    if isinstance(scales, np.ndarray):
        scales = torch.from_numpy(np.ascontiguousarray(scales))
    exp = scales.to(torch.int32) - E8M0_BIAS
    s = torch.ldexp(torch.ones(exp.shape, dtype=torch.float32), exp)
    k, m = v.shape
    return (v.reshape(k // block_size, block_size, m) * s[:, None, :]).reshape(k, m)


def nvfp4_global_scale(amax: float) -> float:
    """The NVFP4 global (per-tensor) scale for a tensor with this ``amax``.

    ``max(amax / 2688, 1e-6)``, computed in double precision; graphs store it
    as float32.
    """
    return max(float(amax) / NVFP4_GLOBAL_DIV, NVFP4_MIN_GLOBAL_SCALE)


def nvfp4_block_scales(
    block_amax: torch.Tensor, global_scale: torch.Tensor
) -> torch.Tensor:
    """FP8-rounded NVFP4 block scales (before multiplying by the global scale).

    ``fp8(clamp((amax / 6) / g, 0, 448))`` with ``amax / 6`` floored at 1e-12,
    in float32; TensorRT's dynamic quantizer computes the same for activations.
    """
    raw = torch.clamp_min(block_amax / FP4_E2M1_MAX, 1e-12)
    return (raw / global_scale).clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)


def quantize_weight_nvfp4(
    w_km: TensorLike, block_size: int = NVFP4_BLOCK_SIZE
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize a ``(K, M)`` weight to NVFP4 along ``K``.

    Args:
        w_km: The weight as an ONNX ``MatMul`` reads it, ``(K, M)``, in fp32.
        block_size: Values per FP8 scale (TensorRT: 16).

    Returns:
        ``(packed, scales, global_scale)``: ``K * M / 2`` packed FP4 bytes
        (row-major ``(K, M)``, :func:`pack_fp4`), ``(K / block, M)`` FP8 E4M3
        scale bytes, and the fp32 global scale (:func:`nvfp4_global_scale` of the
        weight's ``amax``) as a Python float.
    """
    w = _as_float_tensor(w_km)
    wb = _blocks_along_k(w, block_size)
    g = nvfp4_global_scale(float(w.abs().max()))
    g32 = torch.tensor(g, dtype=torch.float32)
    sc8 = nvfp4_block_scales(wb.abs().amax(dim=1), g32)  # (K / block, M)
    eff = torch.clamp_min(sc8.float() * g32, 1e-12)
    codes = fp4_e2m1_codes((wb / eff[:, None, :]).reshape(w.shape))
    return pack_fp4(codes), sc8.view(torch.uint8), g


def dequantize_nvfp4(
    packed: TensorLike,
    scales: TensorLike,
    global_scale: float,
    shape: Tuple[int, int],
    block_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """NVFP4 bytes from :func:`quantize_weight_nvfp4` -> the ``(K, M)`` fp32 weight."""
    k, m = shape
    v = fp4_e2m1_decode(unpack_fp4(packed)).reshape(k // block_size, block_size, m)
    s = decode_fp8_e4m3(scales) * torch.tensor(global_scale, dtype=torch.float32)
    return (v * s[:, None, :]).reshape(k, m)


def nvfp4_fake_quant(
    x: torch.Tensor,
    global_scale: Union[torch.Tensor, float],
    block_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Quantize-dequantize to NVFP4 along the last dimension, with a straight-through gradient.

    The forward value is what TensorRT computes for this tensor: block scales
    from each block's ``amax`` (:func:`nvfp4_block_scales`), values rounded to
    FP4 (ties to even), times scale and global scale; a block whose FP8 scale
    underflows to zero dequantizes to zeros. The backward pass is the identity
    (``x + (q - x).detach()``). Computed in fp32 outside autocast, returned in
    ``x.dtype``.

    Args:
        x: ``(..., K)`` with ``K`` a multiple of ``block_size``.
        global_scale: Scalar global scale (``amax / 2688``), floored at 1e-6.
        block_size: Values per block scale.

    Returns:
        A tensor like ``x``.
    """
    k = int(x.shape[-1])
    if k % block_size:
        raise ValueError(
            f"The last dimension K={k} is not a multiple of the block size "
            f"{block_size}."
        )
    with torch.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        with torch.no_grad():
            xb = x32.reshape(-1, k // block_size, block_size)
            g = torch.as_tensor(
                global_scale, dtype=torch.float32, device=x.device
            ).clamp_min(NVFP4_MIN_GLOBAL_SCALE)
            sc = nvfp4_block_scales(xb.abs().amax(dim=-1, keepdim=True), g).float()
            valid = sc > 0
            eff = torch.where(valid, sc * g, torch.ones_like(sc))
            q = torch.where(valid, fp4_e2m1_round(xb / eff) * eff, torch.zeros_like(xb))
            q = q.reshape(x32.shape)
        out = x32 + (q - x32).detach()
    return out.to(x.dtype)
