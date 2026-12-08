"""MXFP8 / NVFP4 number formats (`sleap_nn.export.quantization.formats`).

Pure torch: unlike ``test_quantization.py`` (graphs), this needs no onnx, so it also
runs in the main CPU test job.
"""

import numpy as np
import pytest
import torch

from sleap_nn.export.quantization import formats as F

GRID = np.array(F.FP4_E2M1_GRID, dtype=np.float64)


def _fp4_reference(x: np.ndarray) -> np.ndarray:
    """Independent FP4 rounding: nearest grid value, exact ties to the even index."""
    a = np.minimum(np.abs(x.astype(np.float64)), 6.0)
    d = np.abs(a[:, None] - GRID[None, :])
    best = d.min(axis=1, keepdims=True)
    ties = np.isclose(d, best, rtol=0, atol=0)
    # among tied indices prefer the even one (there is exactly one even candidate)
    idx = np.where(ties & (np.arange(8)[None, :] % 2 == 0), np.arange(8), 99).min(1)
    idx = np.where(ties.sum(1) > 1, idx, d.argmin(1))
    return ((x < 0).astype(np.uint8) << 3) | idx.astype(np.uint8)


def _fp4_test_values() -> np.ndarray:
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    eps = np.float32(1e-6)
    vals = np.concatenate(
        [
            GRID,
            mids,
            mids - eps,
            mids + eps,
            [0.0, 1e-30, 5.99, 6.0, 6.5, 100.0, 1e30],
            np.linspace(0, 7, 2001),
            np.random.default_rng(0).normal(scale=3.0, size=4000),
        ]
    ).astype(np.float32)
    return np.concatenate([vals, -vals])


def test_fp4_codes_match_independent_reference():
    x = _fp4_test_values()
    got = F.fp4_e2m1_codes(torch.from_numpy(x)).numpy()
    np.testing.assert_array_equal(got, _fp4_reference(x))
    # midpoints go to the even code
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    assert F.fp4_e2m1_round(mids).tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]


def test_fp4_round_is_decode_of_codes():
    x = torch.from_numpy(_fp4_test_values())
    np.testing.assert_array_equal(
        F.fp4_e2m1_round(x).numpy(), F.fp4_e2m1_decode(F.fp4_e2m1_codes(x)).numpy()
    )


def test_fp4_packing_round_trip_and_torch_layout():
    codes = torch.arange(16, dtype=torch.uint8).repeat(3)
    packed = F.pack_fp4(codes)
    assert packed.numel() == codes.numel() // 2
    assert packed[0].item() == 0x10  # element 0 in the low nibble
    np.testing.assert_array_equal(F.unpack_fp4(packed).numpy(), codes.numpy())
    with pytest.raises(ValueError, match="even"):
        F.pack_fp4(torch.zeros(3, dtype=torch.uint8))
    if hasattr(torch, "float4_e2m1fn_x2"):
        # The bytes are torch's packed FP4 storage, two values per element.
        t = packed.view(torch.float4_e2m1fn_x2)
        assert t.numel() == packed.numel() and t.element_size() == 1
        assert torch.equal(t.view(torch.uint8), packed)


def test_fp8_encode_decode_and_saturation():
    x = torch.tensor([0.0, 1.0, -2.5, 448.0, 500.0, -1e6, 0.0137])
    raw = F.encode_fp8_e4m3(x)
    dec = F.decode_fp8_e4m3(raw)
    assert dec[4].item() == 448.0 and dec[5].item() == -448.0
    np.testing.assert_array_equal(dec.numpy(), F.fp8_e4m3_round(x).numpy())


def test_e8m0_exponent_is_exact():
    e = torch.arange(-126, 100, dtype=torch.int32)
    p = torch.ldexp(torch.ones(e.shape), e)
    assert torch.equal(F.e8m0_exponent(p), e)  # exact powers of two
    above = torch.nextafter(p, torch.full_like(p, float("inf")))
    assert torch.equal(F.e8m0_exponent(above), e + 1)
    below = torch.nextafter(p, torch.zeros_like(p))
    assert torch.equal(F.e8m0_exponent(below[1:]), e[1:])


def test_mxfp8_scales_never_overflow_448():
    rng = np.random.default_rng(1)
    k, m = 128, 64
    w = rng.normal(size=(k, m)).astype(np.float32) * np.exp2(
        rng.integers(-20, 20, size=(1, m))
    ).astype(np.float32)
    # Blocks whose amax sits one ulp above 448 * 2**e (the rounding edge case),
    # exactly on it, and an all-zero block.
    for j, e in enumerate((-3, 0, 5)):
        edge = np.nextafter(np.float32(448.0 * 2.0**e), np.float32(np.inf))
        w[0, j] = edge
        w[32, j] = np.float32(448.0 * 2.0**e)
    w[64:96, 10] = 0.0
    q, s = F.quantize_weight_mxfp8(w)
    assert q.shape == (k, m) and s.shape == (k // 32, m)
    exp = s.numpy().astype(np.int32) - 127
    amax = np.abs(w.reshape(k // 32, 32, m)).max(1)
    scaled = amax / np.exp2(exp.astype(np.float64))
    assert (scaled <= 448.0).all()  # nothing clipped
    nz = amax > 0
    assert (scaled[nz] > 224.0).all()  # and the smallest such scale
    deq = F.dequantize_mxfp8(q, s).numpy()
    rel = np.abs(deq - w) / np.maximum(np.abs(w), 1e-30)
    assert np.median(rel[w != 0]) < 0.04  # FP8 E4M3: 3 mantissa bits


def test_nvfp4_weight_matches_fake_quant_exactly():
    """The engine's NVFP4 weight == the QAT fake-quantized weight, bit for bit."""
    torch.manual_seed(0)
    w = torch.randn(48, 64) * 0.05  # nn.Linear (out=48, in=64)
    w[3, :16] = 0.0  # an all-zero block
    w[5, 16:32] = 1e-9  # a block whose FP8 scale underflows
    packed, scales, g = F.quantize_weight_nvfp4(w.t().contiguous())
    engine = F.dequantize_nvfp4(packed, scales, g, (64, 48)).t()
    fake = F.nvfp4_fake_quant(w, F.nvfp4_global_scale(float(w.abs().max())))
    assert torch.equal(engine, fake)
    assert scales.dtype == torch.uint8 and scales.shape == (4, 48)
    assert g == pytest.approx(float(w.abs().max()) / 2688.0)


def test_nvfp4_fake_quant_ste_gradient_is_identity():
    x = (torch.randn(2, 5, 32) * 3).requires_grad_(True)
    y = F.nvfp4_fake_quant(x, 10.0 / F.NVFP4_GLOBAL_DIV)
    assert not torch.equal(y, x)  # it quantizes
    g = torch.randn_like(y)
    y.backward(g)
    assert torch.equal(x.grad, g)


def test_nvfp4_fake_quant_in_bf16_autocast_returns_input_dtype():
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = F.nvfp4_fake_quant(x, 0.01)
    assert y.dtype == torch.bfloat16
    ref = F.nvfp4_fake_quant(x.float(), 0.01).to(torch.bfloat16)
    assert torch.equal(y, ref)
    with pytest.raises(ValueError, match="multiple of the block size"):
        F.nvfp4_fake_quant(torch.randn(2, 20), 0.01)
