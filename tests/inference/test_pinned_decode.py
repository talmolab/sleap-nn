"""Decoding videos straight into pinned host memory (``pinned_decode``).

``VideoProvider.iter_pinned`` gives the frames that iterating gives, in reused buffers.
Everything here runs without a GPU: ordinary arrays stand in for pinned memory and a
recorded object for the CUDA event, and ``Video.read_batch_into`` is stood in for too,
since older versions of sleap-io lack it. ``tests/inference/test_cuda.py`` does the real
thing.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
import sleap_io as sio
import torch
from loguru import logger

import sleap_nn.inference.predictor as predictor_mod
import sleap_nn.inference.providers as providers_mod
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.predictor import Predictor
from sleap_nn.inference.providers import (
    MultiVideoProvider,
    NumpyProvider,
    VideoProvider,
    _PinnedSlots,
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "assets" / "datasets"
COLOR_VIDEO = DATA_ROOT / "small_robot.mp4"
GRAY_VIDEO = DATA_ROOT / "centered_pair_small.mp4"
MAX_SLOTS = _PinnedSlots.MAX_SLOTS


class _Event:
    """Stands in for the CUDA event recorded behind an upload."""

    def __init__(self, slot_log):
        self.done = False
        slot_log.append(self)

    def synchronize(self):
        self.done = True


class _Pinned:
    """What the stand-ins saw: the buffers made, events recorded and batch reads."""

    def __init__(self):
        self.buffers = []
        self.events = []
        self.devices = []
        self.reads = []
        self.fail_at = None  # the read_batch_into call (0-based) that raises


@pytest.fixture
def pinned(monkeypatch):
    log = _Pinned()

    def pinned_array(shape):
        log.buffers.append(np.empty(shape, dtype=np.uint8))
        return log.buffers[-1]

    def event(device):
        log.devices.append(device)
        return _Event(log.events)

    def read_batch_into(self, frame_inds, out):
        if len(log.reads) == log.fail_at:
            log.reads.append(None)
            out[...] = 77
            raise ValueError("simulated: can't decode into this buffer")
        log.reads.append(list(frame_inds))
        for k, i in enumerate(frame_inds):
            out[k] = self[i]
        return out[: len(frame_inds)]

    monkeypatch.setattr(providers_mod, "_pinned_array", pinned_array)
    monkeypatch.setattr(providers_mod, "_copies_done_event", event)
    monkeypatch.setattr(sio.Video, "read_batch_into", read_batch_into, raising=False)
    return log


def _copy(batch):
    """A batch's arrays, copied: pinned ones are reused for a later batch."""
    return (
        np.array(batch.images),
        batch.frame_indices.copy(),
        batch.video_indices.copy(),
    )


def _assert_same(got, expected):
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert a[0].dtype == b[0].dtype == np.uint8
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def _wait_until(condition, timeout=20):
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        time.sleep(0.01)


def _in_a_buffer(images, log):
    return any(np.shares_memory(images, buffer) for buffer in log.buffers)


# ─────────────────────────────────────────────────────────────────────────
# The same batches
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("video", [COLOR_VIDEO, GRAY_VIDEO], ids=["color", "gray"])
@pytest.mark.parametrize(
    "frames",
    [list(range(30)), [40, 3, 3, 17, 0, 60, 59, 58, 2, 1, 5], [4, 5]],
    ids=["sequential", "any_order", "one_batch"],
)
def test_same_batches(pinned, prefetch, video, frames):
    """Frames, indices and the short last batch, for any frame selection."""
    kwargs = dict(batch_size=4, frames=frames, prefetch=prefetch)
    expected = [_copy(b) for b in VideoProvider(str(video), **kwargs)]
    assert pinned.buffers == []  # plain iteration is untouched

    provider = VideoProvider(str(video), **kwargs)
    got, in_buffers = [], []
    for batch in provider.iter_pinned("cuda:1"):
        assert isinstance(batch.images, np.ndarray)  # CPU consumers can read it
        in_buffers.append(_in_a_buffer(batch.images, pinned))
        got.append(_copy(batch))
    _assert_same(got, expected)
    # The first batch settles the frame size; the rest are decoded into buffers.
    assert in_buffers == [False] + [True] * (len(expected) - 1)
    assert len(pinned.buffers) <= (MAX_SLOTS if prefetch else 1)
    assert all(b.shape == (4, *expected[0][0].shape[1:]) for b in pinned.buffers)
    # Every buffer handed out came back, behind an event on the upload's device.
    assert pinned.devices == ["cuda:1"] * (len(expected) - 1)


def test_can_be_iterated_again(pinned):
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(12)))
    first = [_copy(b) for b in provider.iter_pinned("cuda")]
    second = [_copy(b) for b in provider.iter_pinned("cuda")]
    _assert_same(second, first)
    _assert_same([_copy(b) for b in provider], first)


def test_no_frames(pinned):
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=[])
    assert list(provider.iter_pinned("cuda")) == []


@pytest.mark.skipif(
    not hasattr(sio.Video, "read_batch_into"), reason="sleap-io is too old"
)
@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
@pytest.mark.parametrize("path", [COLOR_VIDEO, GRAY_VIDEO], ids=["color", "gray"])
def test_same_batches_with_sleap_ios_own_reads(monkeypatch, plugin, path):
    """Not stood in for: the decoders' own batch reads, frame for frame."""
    monkeypatch.setattr(
        providers_mod, "_pinned_array", lambda shape: np.empty(shape, dtype=np.uint8)
    )
    monkeypatch.setattr(providers_mod, "_copies_done_event", lambda device: _Event([]))
    frames = list(range(20)) + [50, 3, 3, 90, 89]

    def provider():
        video = sio.load_video(str(path), plugin=plugin)
        return VideoProvider(video, batch_size=4, frames=frames)

    _assert_same(
        [_copy(b) for b in provider().iter_pinned("cuda")],
        [_copy(b) for b in provider()],
    )


# ─────────────────────────────────────────────────────────────────────────
# A buffer is reused only when the consumer and the GPU copy are done with it
# ─────────────────────────────────────────────────────────────────────────


def test_a_batch_stays_as_it_is_until_the_next_one_is_asked_for(pinned):
    """A slow consumer keeps its batch while the decoder runs ahead."""
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=2, frames=list(range(40)))
    for k, batch in enumerate(provider.iter_pinned("cuda")):
        before = np.array(batch.images)
        if k in (0, 3):  # let the decoder fill every buffer it can get
            _wait_until(lambda: len(pinned.buffers) == MAX_SLOTS)
            time.sleep(0.1)
        np.testing.assert_array_equal(batch.images, before)
    assert len(pinned.buffers) == MAX_SLOTS


def test_a_buffer_waits_for_its_event(pinned, monkeypatch):
    """The decoder writes to a buffer again only after that buffer's GPU copy."""
    read = sio.Video.read_batch_into
    pending = {}  # buffer address -> the event its last upload left behind
    reused = []

    def checked_read(self, frame_inds, out):
        event = pending.pop(out.ctypes.data, None)
        if event is not None:
            reused.append(event.done)
        return read(self, frame_inds, out)

    monkeypatch.setattr(sio.Video, "read_batch_into", checked_read)
    give_back = _PinnedSlots.give_back

    def tracked_give_back(self, slot):
        real_put = self._free.put

        def put(item):
            pending[slot.ctypes.data] = item[1]
            real_put(item)

        monkeypatch.setattr(self._free, "put", put)
        give_back(self, slot)
        monkeypatch.setattr(self._free, "put", real_put)

    monkeypatch.setattr(_PinnedSlots, "give_back", tracked_give_back)
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=2, frames=list(range(40)))
    for _ in provider.iter_pinned("cuda"):
        pass
    assert len(reused) == 20 - 1 - len(pinned.buffers)
    assert all(reused)


def test_early_exit_stops_a_decoder_waiting_for_a_buffer(pinned):
    """Leaving early ends the thread, also while every buffer is taken."""
    before = threading.active_count()
    provider = VideoProvider(
        str(GRAY_VIDEO), batch_size=1, frames=list(range(40)), queue_maxsize=10
    )
    it = provider.iter_pinned("cuda")
    next(it)
    _wait_until(lambda: len(pinned.reads) == MAX_SLOTS)
    time.sleep(0.6)  # the decoder is now waiting for a buffer, past one timeout
    assert len(pinned.reads) == len(pinned.buffers) == MAX_SLOTS
    it.close()
    assert threading.active_count() <= before


def test_what_the_stand_ins_stand_in_for(monkeypatch):
    """The real buffer is pinned ``uint8`` memory, the real event the device's."""
    made, asked = [], []

    def empty(shape, **kwargs):
        made.append(kwargs)
        return torch.zeros(shape, dtype=kwargs["dtype"])

    class _Stream:
        def record_event(self):
            return "event"

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: asked.append(device) or _Stream()
    )
    array = providers_mod._pinned_array((2, 4, 4, 1))
    assert isinstance(array, np.ndarray) and array.dtype == np.uint8
    assert made == [{"dtype": torch.uint8, "pin_memory": True}]
    assert providers_mod._copies_done_event("cuda:1") == "event" and asked == ["cuda:1"]


# ─────────────────────────────────────────────────────────────────────────
# Falling back to the ordinary reads
# ─────────────────────────────────────────────────────────────────────────


def test_without_read_batch_into(pinned, monkeypatch):
    """A sleap-io that can't read into a buffer: read as ever."""
    monkeypatch.delattr(sio.Video, "read_batch_into")
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(12)))
    got = [_copy(b) for b in provider.iter_pinned("cuda")]
    _assert_same(got, [_copy(b) for b in provider])
    assert pinned.buffers == [] and pinned.devices == []


@pytest.mark.parametrize("prefetch", [True, False])
def test_read_batch_into_failing(pinned, prefetch):
    """From the failed batch on, frames are read the ordinary way; none is lost."""
    pinned.fail_at = 2
    provider = VideoProvider(
        str(GRAY_VIDEO), batch_size=4, frames=list(range(30)), prefetch=prefetch
    )
    got = [_copy(b) for b in provider.iter_pinned("cuda")]
    _assert_same(got, [_copy(b) for b in provider])
    assert len(pinned.reads) == 3 and len(pinned.devices) == 2


def test_pinned_memory_running_out(pinned, monkeypatch):
    """No pinned memory to be had: frames are read the ordinary way."""

    def out_of_memory(shape):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(providers_mod, "_pinned_array", out_of_memory)
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(12)))
    got = [_copy(b) for b in provider.iter_pinned("cuda")]
    _assert_same(got, [_copy(b) for b in provider])
    assert pinned.reads == []


@pytest.mark.parametrize("prefetch", [True, False])
def test_an_unreadable_frame_raises_as_without_pinned_memory(
    pinned, prefetch, monkeypatch
):
    """The error is the ordinary read's, after the batches before it."""
    real = sio.Video.__getitem__

    def flaky(self, i):
        if i == 8:
            raise RuntimeError("simulated decode failure")
        return real(self, i)

    monkeypatch.setattr(sio.Video, "__getitem__", flaky)
    provider = VideoProvider(
        str(GRAY_VIDEO), batch_size=4, frames=list(range(20)), prefetch=prefetch
    )
    seen = []
    with pytest.raises(RuntimeError, match="simulated decode failure"):
        for batch in provider.iter_pinned("cuda"):
            seen.append(batch.frame_indices[0])
    assert seen == [0, 4]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_only_video_files_are_decoded_into_buffers(pinned, tmp_path, dtype):
    """Other sources (here HDF5, with any pixel type) are read the ordinary way."""
    path = tmp_path / "frames.h5"
    frames = np.arange(6 * 8 * 8).reshape(6, 8, 8, 1).astype(dtype)
    with h5py.File(path, "w") as f:
        f["images"] = frames
    provider = VideoProvider(str(path), batch_size=2, dataset="images")
    got = [np.array(b.images) for b in provider.iter_pinned("cuda")]
    np.testing.assert_array_equal(np.concatenate(got), frames)
    assert got[0].dtype == dtype
    assert pinned.buffers == [] and pinned.reads == []


# ─────────────────────────────────────────────────────────────────────────
# Several videos; the predictor
# ─────────────────────────────────────────────────────────────────────────


def test_several_videos(pinned):
    """Videos of different sizes, and a source without ``iter_pinned`` in between."""
    array = np.zeros((3, 16, 16, 1), dtype=np.uint8)

    def make():
        return MultiVideoProvider(
            providers=[
                VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(10))),
                NumpyProvider(images=array, batch_size=2),
                VideoProvider(str(COLOR_VIDEO), batch_size=4, frames=list(range(10))),
            ]
        )

    got = [_copy(b) for b in make().iter_pinned("cuda")]
    _assert_same(got, [_copy(b) for b in make()])
    assert [int(v[0]) for _, _, v in got] == [0] * 3 + [1] * 2 + [2] * 3
    assert len({b.shape for b in pinned.buffers}) == 2


class _Layer:
    def __init__(self):
        self.seen = []

    def predict(self, image, **kwargs):
        self.seen.append(np.array(image))
        b = image.shape[0]
        return Outputs(
            pred_keypoints=torch.zeros(b, 1, 2, 2),
            pred_peak_values=torch.ones(b, 1, 2),
        )


@pytest.mark.parametrize(
    "kwargs, available, expected",
    [
        ({"device": "cuda"}, True, True),
        ({"device": "cuda", "upload_batches": True}, True, True),
        ({"device": "cuda", "pinned_decode": False}, True, False),
        ({"device": "cuda", "upload_batches": False}, True, False),
        ({"device": "cuda", "upload_batches": True}, False, False),
        ({"device": "cpu"}, True, False),
    ],
)
def test_the_predictor_decodes_into_pinned_memory_while_it_uploads(
    pinned, monkeypatch, kwargs, available, expected
):
    """On with the upload unless switched off; the layer sees the same frames."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(predictor_mod, "_free_cuda_bytes", lambda device: 2**40)
    monkeypatch.setattr(Predictor, "_upload_images", lambda self, images: images)
    monkeypatch.setattr(Predictor, "_bulk_outputs_to_cpu", lambda self, out: out)
    predictor = Predictor(layer=_Layer(), batch_size=4, **kwargs)
    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(14)))
    outputs = predictor.predict(provider, make_labels=False)
    assert [len(o.frame_indices) for o in outputs] == [4, 4, 4, 2]
    assert bool(pinned.buffers) is expected
    assert set(pinned.devices) == ({"cuda"} if expected else set())
    expected_frames = [b.images for b in provider]
    for seen, frames in zip(predictor.layer.seen, expected_frames):
        np.testing.assert_array_equal(seen, frames)


@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("several", [False, True], ids=["one_video", "two_videos"])
def test_no_pinned_memory_for_batches_too_large_to_upload(
    pinned, monkeypatch, prefetch, several
):
    """The automatic upload's memory check turns the batches down: none is pinned.

    Nothing is uploaded either, and the layer gets every frame.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(predictor_mod, "_free_cuda_bytes", lambda device: 0)
    monkeypatch.setattr(Predictor, "_bulk_outputs_to_cpu", lambda self, out: out)
    moved = []
    real_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **k: moved.append(a) or real_to(self, *a, **k),
    )

    def make():
        def video():
            return VideoProvider(
                str(GRAY_VIDEO), batch_size=4, frames=list(range(26)), prefetch=prefetch
            )

        return MultiVideoProvider(providers=[video(), video()]) if several else video()

    predictor = Predictor(layer=_Layer(), batch_size=4, device="cuda")
    assert predictor._upload_device == "cuda"
    messages = []
    sink = logger.add(messages.append, format="{message}", level="INFO")
    try:
        predictor.predict(make(), make_labels=False)
    finally:
        logger.remove(sink)
    assert pinned.buffers == [] and pinned.reads == [] and pinned.devices == []
    assert moved == [] and predictor._pinned_upload_ring == []
    assert sum("resized on the CPU" in m for m in messages) == 1
    expected = [b.images for b in make()]
    assert len(predictor.layer.seen) == len(expected)
    for seen, frames in zip(predictor.layer.seen, expected):
        np.testing.assert_array_equal(seen, frames)


def test_the_consumer_is_asked_once_before_the_first_batch(pinned):
    """``wanted`` gets the first batch's frames, before anyone else sees them."""
    asked = []

    def wanted(frames):
        asked.append(np.array(frames))
        return True

    provider = VideoProvider(str(GRAY_VIDEO), batch_size=4, frames=list(range(12)))
    for k, batch in enumerate(provider.iter_pinned("cuda", wanted)):
        assert len(asked) == 1
        if k == 0:
            np.testing.assert_array_equal(asked[0], batch.images)
    assert pinned.buffers != []


def test_the_predictor_takes_any_provider(monkeypatch):
    """A provider without ``iter_pinned`` is iterated as ever."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    predictor = Predictor(layer=_Layer(), device="cuda")
    assert predictor._upload_device == "cuda"
    provider = NumpyProvider(images=np.zeros((3, 8, 8, 1), np.uint8), batch_size=2)
    assert len(list(predictor._provider_batches(provider))) == 2
