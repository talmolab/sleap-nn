"""The shared raw-frame preprocessing: gray frames are resized, then expanded to RGB.

Resizing and padding work on each channel alone, so expanding a gray frame to RGB after
them gives exactly what expanding it first gave, for a third of the work.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch
import torchvision.transforms.v2.functional as tvf

from sleap_nn.inference.layers.backends import TorchBackend
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.layers.single_instance import SingleInstanceLayer

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]
MODES = {
    "letterbox_down": dict(max_height=64, max_width=96),
    "letterbox_up": dict(max_height=250, max_width=301),
    "one_side": dict(max_height=80),
    "pad_only": dict(max_height=119, max_width=170),
    "squash": dict(max_height=64, max_width=64, resize_mode="squash"),
    "scale": dict(scale=0.5),
    "letterbox_and_scale": dict(max_height=100, max_width=100, scale=0.75),
    "no_resize": dict(),
}
H, W = 119, 157


def _layer(**config):
    return SingleInstanceLayer(
        backend=TorchBackend(model=torch.nn.Identity(), device="cpu"),
        preprocess_config=PreprocessConfig(**config),
        postprocess_config=PostprocessConfig(),
        output_stride=1,
    )


def _frames(channels, device="cpu", dtype=torch.uint8, batch=3):
    """``(B, C, H, W)`` noise as the layers get it from a provider's NHWC batch."""
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(batch, H, W, channels), dtype=np.uint8)
    return SingleInstanceLayer._to_4d_tensor(frames).to(device=device, dtype=dtype)


def _assert_identical(got, expected):
    """Same values, type and memory layout, same scales and original size."""
    (x, scale, hw), (x_ref, scale_ref, hw_ref) = got, expected
    assert x.dtype == x_ref.dtype and x.stride() == x_ref.stride()
    assert torch.equal(x, x_ref)
    assert torch.equal(scale, scale_ref) and hw == hw_ref == (H, W)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("max_stride", [1, 32])
@pytest.mark.parametrize("skip_sizematcher", [False, True])  # True: tiled inference
@pytest.mark.parametrize("mode", list(MODES))
def test_gray_to_rgb_is_bit_identical(
    device, dtype, batch, max_stride, skip_sizematcher, mode
):
    """As expanding first: that is what an already expanded frame goes through."""
    layer = _layer(ensure_rgb=True, **MODES[mode])
    gray = _frames(1, device, dtype, batch)
    kwargs = dict(max_stride=max_stride, skip_sizematcher=skip_sizematcher)
    got = layer._apply_full_preprocess(gray, **kwargs)
    assert got[0].shape[:3] == (batch, 1, 3)
    _assert_identical(
        got, layer._apply_full_preprocess(gray.repeat(1, 3, 1, 1), **kwargs)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", list(MODES))
def test_rgb_to_gray_still_comes_first(device, mode):
    """Converting after the resize would round differently."""
    layer = _layer(ensure_grayscale=True, **MODES[mode])
    rgb = _frames(3, device)
    gray_first = tvf.rgb_to_grayscale(rgb, num_output_channels=1)
    _assert_identical(
        layer._apply_full_preprocess(rgb),
        layer._apply_full_preprocess(gray_first),
    )


@pytest.mark.parametrize(
    "channels, config, resized, out",
    [
        (1, dict(ensure_rgb=True), 1, 3),
        (3, dict(ensure_rgb=True), 3, 3),
        (3, dict(ensure_grayscale=True), 1, 1),
        (1, dict(ensure_grayscale=True), 1, 1),
        (1, dict(), 1, 1),
        (3, dict(), 3, 3),
    ],
)
def test_channels_resized(channels, config, resized, out):
    """How many channels the resize gets, and how many come out."""
    layer = _layer(max_height=64, max_width=64, **config)
    with patch("sleap_nn.data.resizing.tvf.resize", side_effect=tvf.resize) as resize:
        x, _, _ = layer._apply_full_preprocess(_frames(channels))
    assert resize.call_count == 1
    assert resize.call_args.args[0].shape[1] == resized
    assert x.shape == (3, 1, out, 64, 64)
