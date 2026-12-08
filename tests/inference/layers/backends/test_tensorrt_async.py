"""``TensorRTBackend`` calls return while the engine runs (``wait`` waits for it).

The first part runs anywhere, on a stand-in engine that logs what is asked of it. The
second part runs a real engine on a GPU kept busy, so anything read, reused or freed
too early shows up as a wrong output.
"""

from __future__ import annotations

import contextlib
import sys
import types
from unittest.mock import patch

import pytest
import torch

from sleap_nn.inference.layers.backends.onnx_backend import ONNXBackend
from sleap_nn.inference.layers.backends.tensorrt_backend import TensorRTBackend

try:
    import tensorrt  # noqa: F401

    _trt_ok = True
except ImportError:
    _trt_ok = False

requires_tensorrt = pytest.mark.skipif(
    not (_trt_ok and torch.cuda.is_available()),
    reason="TensorRT requires CUDA + the [tensorrt] extra",
)

# ─────────────────────────────────────────────────────────────────────────
# Any machine: a stand-in engine
# ─────────────────────────────────────────────────────────────────────────


class _Stream:
    """A stand-in ``torch.cuda.Stream``."""

    def __init__(self, name, log):
        self.cuda_stream, self.log = name, log

    def synchronize(self):
        self.log.append(("synchronize", self.cuda_stream))

    def wait_stream(self, other):
        self.log.append(("wait_stream", self.cuda_stream, other.cuda_stream))


class _Engine:
    """Stand-in engine and context: an output ``out`` with the input's batch."""

    def __init__(self, log, dtypes):
        self.log, self.dtypes, self.batch, self.runs = log, dtypes, None, True

    def get_tensor_dtype(self, name):
        return self.dtypes[name]

    def set_input_shape(self, name, shape):
        self.log.append(("set_input_shape", name, shape))
        self.batch = shape[0]
        return True

    def get_tensor_shape(self, name):
        return (self.batch, 2)

    def set_tensor_address(self, name, ptr):
        self.log.append(("address", name, ptr))

    def execute_async_v3(self, stream):
        self.log.append(("run", stream))
        return self.runs


_DataType = types.SimpleNamespace(
    FLOAT="float", HALF="half", INT32="i32", INT8="i8", UINT8="u8", BOOL="bool"
)


@pytest.fixture
def fake(monkeypatch):
    """``fake.make(**fields)`` builds a backend; ``fake.log`` is what it did."""
    log: list = []
    streams = {name: _Stream(name, log) for name in ("a", "b")}
    ns = types.SimpleNamespace(log=log, streams=streams, current=streams["a"])
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: ns.current)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda t, s: log.append(("record_stream", t.data_ptr(), s.cuda_stream)),
        raising=False,
    )

    def make(inputs=("image",), dtype="float", **fields):
        engine = _Engine(log, {**{n: dtype for n in inputs}, "out": "float"})
        backend = object.__new__(TensorRTBackend)
        backend.__dict__.update(
            engine_path="model.trt",
            device="cuda",
            wait=False,
            _engine=engine,
            _context=engine,
            _input_names=list(inputs),
            _output_names=["out"],
            _trt=types.SimpleNamespace(DataType=_DataType),
            _max_batch=None,
            _cuda_device=torch.device("cpu"),
            _last_stream=None,
        )
        backend.__dict__.update(fields)
        return backend

    ns.make = make
    ns.named = lambda *names: [e for e in log if e[0] in names]
    return ns


def test_the_default_does_not_wait():
    import attrs

    assert attrs.fields(TensorRTBackend).wait.default is False


def test_a_call_does_not_wait_for_the_engine(fake):
    """Nothing waits; the allocator is told that the run still reads the inputs."""
    backend = fake.make(inputs=("image", "prompt_maps"))
    x, prompt = torch.rand(3, 1, 4, 4), torch.rand(3, 5, 4, 4)
    out = backend(x, extra_inputs={"prompt_maps": prompt})
    assert out["out"].shape == (3, 2)
    assert fake.named("run", "synchronize", "wait_stream", "record_stream") == [
        ("run", "a"),
        ("record_stream", x.data_ptr(), "a"),
        ("record_stream", prompt.data_ptr(), "a"),
    ]


def test_wait_waits_after_every_run(fake):
    backend = fake.make(wait=True, _max_batch=2)
    out = backend(torch.rand(3, 1, 4, 4))  # two chunks
    assert out["out"].shape == (3, 2)
    assert (
        fake.named("run", "synchronize", "wait_stream", "record_stream")
        == [
            ("run", "a"),
            ("synchronize", "a"),
        ]
        * 2
    )


def test_a_run_on_another_stream_comes_after_the_last_one(fake):
    """One context must not run on two streams at once."""
    backend = fake.make()
    x = torch.rand(1, 1, 4, 4)
    for name in ("a", "a", "b", "b", "a"):
        fake.current = fake.streams[name]
        backend(x)
    assert fake.named("run", "wait_stream") == [
        ("run", "a"),
        ("run", "a"),
        ("wait_stream", "b", "a"),
        ("run", "b"),
        ("run", "b"),
        ("wait_stream", "a", "b"),
        ("run", "a"),
    ]


def test_the_shape_is_set_for_every_call(fake):
    """A short last batch, then a full one again."""
    backend = fake.make()
    for n in (4, 4, 2, 4):
        assert backend(torch.rand(n, 1, 4, 4))["out"].shape == (n, 2)
    shapes = [e[2][0] for e in fake.named("set_input_shape")]
    assert shapes == [4, 4, 2, 4]


def test_host_inputs_are_copied_before_the_call_returns(fake, monkeypatch):
    """The caller may reuse a host buffer right after the call, pinned or not."""
    backend = fake.make(inputs=("image", "prompt_maps"), dtype="half")
    seen, to = [], torch.Tensor.to

    def spy(t, *args, **kwargs):
        if "non_blocking" in kwargs:
            seen.append((t.is_cuda, kwargs["non_blocking"]))
        return to(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy)
    backend(
        torch.rand(1, 1, 4, 4), extra_inputs={"prompt_maps": torch.rand(1, 5, 4, 4)}
    )
    assert seen == [(False, False), (False, False)]


def test_a_failed_run_raises(fake):
    backend = fake.make()
    backend._engine.runs = False
    with pytest.raises(RuntimeError, match="TensorRT inference failed"):
        backend(torch.rand(1, 1, 4, 4))
    assert backend._last_stream is None


def test_a_backend_is_freed_after_its_last_run(fake, monkeypatch):
    backend = fake.make()
    backend(torch.rand(1, 1, 4, 4))
    fake.current = fake.streams["b"]
    del backend
    assert fake.named("synchronize") == [("synchronize", "a")]

    fake.log.clear()
    never_ran = fake.make()
    del never_ran
    half_built = object.__new__(TensorRTBackend)  # its constructor raised
    del half_built
    at_exit = fake.make()
    at_exit(torch.rand(1, 1, 4, 4))
    with monkeypatch.context() as m:
        m.setattr(sys, "is_finalizing", lambda: True)
        del at_exit
    assert fake.named("synchronize") == []


# ─────────────────────────────────────────────────────────────────────────
# Any machine: the ``tensorrt_wait`` option
# ─────────────────────────────────────────────────────────────────────────


def _pair_layer():
    """A layer with two TensorRT engines and an ONNX graph, as a pair nests them."""
    nest = types.SimpleNamespace
    trt = [object.__new__(TensorRTBackend) for _ in range(2)]
    onnx = object.__new__(ONNXBackend)
    for b in trt:
        b.wait, b.engine_path = False, "model.trt"
    onnx.model_path = "model.onnx"
    layer = nest(
        centroid_layer=nest(backend=nest(model=nest(backend=trt[0]))),
        centered_instance_layer=nest(backend=nest(model=nest(backend=trt[1]))),
        other=[onnx],
        predict=lambda image: None,
    )
    return layer, trt, onnx


@pytest.mark.parametrize("wait", [False, True])
def test_predictor_sets_every_engine(wait):
    from sleap_nn.inference.predictor import Predictor

    layer, trt, onnx = _pair_layer()
    Predictor(layer=layer, device="cpu", tensorrt_wait=wait)
    assert [b.wait for b in trt] == [wait, wait]
    assert not hasattr(onnx, "wait")


def test_exported_models_are_still_described(tmp_path):
    """The provenance record of the exported graphs (it shares the search)."""
    from sleap_nn.inference.provenance import _describe_exported_runtimes

    layer, trt, _ = _pair_layer()
    for k, text in enumerate(('{"precision": "fp16", "typing": null}', "not json")):
        trt[k].engine_path = str(tmp_path / f"{k}.trt")
        (tmp_path / f"{k}.trt.metadata.json").write_text(text)
    assert _describe_exported_runtimes(layer) == [
        {"file": trt[0].engine_path, "runtime": "tensorrt", "precision": "fp16"},
        {"file": trt[1].engine_path, "runtime": "tensorrt"},
        {"file": "model.onnx", "runtime": "onnx"},
    ]


_FACTORY = "sleap_nn.inference.predictor.Predictor.from_model_paths"
_EXPORT_FACTORY = "sleap_nn.inference.predictor.Predictor.from_export_dir"


class _Stop(Exception):
    pass


def _factory_kwargs(call, target=_FACTORY):
    """The keyword arguments ``call`` builds its predictor with."""
    with patch(target, side_effect=_Stop) as factory, pytest.raises(_Stop):
        call()
    return factory.call_args.kwargs


@pytest.mark.parametrize("given", [{}, {"tensorrt_wait": True}])
def test_the_option_reaches_the_predictor(given):
    from sleap_nn.inference.keypoint_crops import (
        build_streaming_part_stage,
        run_part_stage,
    )
    from sleap_nn.inference.run import open_stream, predict

    rule = {"source": ["a"], "size_nodes": ["a", "b"]}
    expected = given.get("tensorrt_wait", False)
    with patch("sleap_nn.inference.keypoint_crops.KeypointCropRule.load", lambda r: r):
        for call in (
            lambda: predict("v.mp4", model_paths=["/m"], device="cpu", **given),
            lambda: open_stream(["/m"], device="cpu", **given),
            lambda: run_part_stage(None, ["/m"], rule, **given),
            lambda: build_streaming_part_stage(None, ["/m"], rule, **given),
        ):
            assert _factory_kwargs(call).get("tensorrt_wait", False) is expected
    call = lambda: predict(
        "v.mp4", export_dir="/m", device="cpu", **given
    )  # noqa: E731
    with patch("sleap_nn.inference.run._is_box_detector_export", lambda d: False):
        got = _factory_kwargs(call, _EXPORT_FACTORY)
    assert got.get("tensorrt_wait", False) is expected


@pytest.mark.parametrize("given", [[], ["--tensorrt_wait"]])
@pytest.mark.parametrize("route", ["predict", "stream_to_file"])
def test_the_flag_reaches_both_routes(route, given, tmp_path):
    from click.testing import CliRunner

    from sleap_nn.cli import cli

    args = ["predict", "--data_path", "/fake/path.mp4", "--model_paths", "/fake/model"]
    target = "sleap_nn.inference.run.predict"
    if route == "stream_to_file":
        args += ["--stream-to-file", str(tmp_path / "out.slp")]
        target = _FACTORY
    with patch(target, side_effect=RuntimeError("stop here")) as mock:
        CliRunner().invoke(cli, args + given)
    assert mock.call_args.kwargs["tensorrt_wait"] is bool(given)


# ─────────────────────────────────────────────────────────────────────────
# GPU: a real engine, on a busy GPU
# ─────────────────────────────────────────────────────────────────────────

MAX_BATCH = 4


class _Net(torch.nn.Module):
    """Two inputs, two batch-first outputs."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Conv2d(1, 4, 3, padding=1)
        self.b = torch.nn.Conv2d(2, 4, 3, padding=1)
        self.c = torch.nn.Conv2d(4, 1, 1)

    def forward(self, image, prompt_maps):
        y = torch.relu(self.a(image) + self.b(prompt_maps))
        return {"maps": self.c(y), "mean": y.mean(dim=(2, 3))}


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    from sleap_nn.export.exporters import export_to_tensorrt

    torch.manual_seed(0)
    return export_to_tensorrt(
        _Net().cuda().eval(),
        tmp_path_factory.mktemp("engine") / "model.trt",
        input_shape=(1, 1, 32, 32),
        input_dtype=torch.float32,
        precision="fp32",
        min_shape=(1, 1, 32, 32),
        opt_shape=(2, 1, 32, 32),
        max_shape=(MAX_BATCH, 1, 32, 32),
        static_hw=True,
        extra_inputs={"prompt_maps": ((1, 2, 32, 32), torch.float32)},
        verbose=False,
    )


def _keep_busy():
    """Queue GPU work that takes a good while on the current stream."""
    a = torch.rand(4096, 4096, device="cuda")
    for _ in range(12):
        a = a @ a
        a = a / a.amax()


@pytest.fixture(params=["default", "side"])
def stream(request):
    """Run the test on PyTorch's default stream, then on another.

    TensorRT does some waiting of its own on the default stream, which can hide a
    missing wait.
    """
    s = torch.cuda.Stream() if request.param == "side" else torch.cuda.default_stream()
    with torch.cuda.stream(s):
        yield s


# A short batch, a full one, one that runs in chunks, and back.
BATCHES = (MAX_BATCH, 1, MAX_BATCH, 2 * MAX_BATCH + 1, 3, MAX_BATCH)


def _inputs(device="cuda"):
    """The inputs of every batch, one at a time (nothing else keeps them alive)."""
    g = torch.Generator().manual_seed(1)
    for n in BATCHES:
        x = torch.rand(n, 1, 32, 32, generator=g)
        p = torch.rand(n, 2, 32, 32, generator=g)
        yield x.to(device), p.to(device)
        del x, p


def _take_the_place_of(*shapes):
    """Fill memory just freed by tensors of these shapes, if it is up for reuse."""
    return [
        torch.full(shape, 9.0, device="cuda") for shape in shapes for _ in range(64)
    ]


def _expected(engine):
    backend = TensorRTBackend(engine_path=str(engine), wait=True)
    return [
        {k: v.cpu() for k, v in backend(x, {"prompt_maps": p}).items()}
        for x, p in _inputs()
    ]


def _assert_same(got, expected):
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k].cpu(), b[k]), k


@requires_tensorrt
def test_outputs_are_right_on_a_busy_gpu(engine, stream):
    """Inputs overwritten and freed, and outputs used, right after every call."""
    expected = _expected(engine)
    backend = TensorRTBackend(engine_path=str(engine))
    _keep_busy()
    got = []
    for x, p in _inputs():
        _keep_busy()
        out = backend(x, {"prompt_maps": p})
        assert not stream.query()  # it did not wait
        x.fill_(9.0)
        p.fill_(9.0)
        shapes = x.shape, p.shape
        del x, p
        _take_the_place_of(*shapes)
        got.append({k: v.clone() for k, v in out.items()})
        for v in out.values():
            v.fill_(-1.0)
    _assert_same(got, expected)


@requires_tensorrt
def test_outputs_can_be_read_at_once(engine, stream):
    expected = _expected(engine)
    backend = TensorRTBackend(engine_path=str(engine))
    got = []
    for x, p in _inputs():
        _keep_busy()
        got.append({k: v.cpu() for k, v in backend(x, {"prompt_maps": p}).items()})
    _assert_same(got, expected)


@requires_tensorrt
def test_host_buffers_can_be_reused_at_once(engine, stream):
    """Pinned host inputs, overwritten right after every call."""
    expected = _expected(engine)
    backend = TensorRTBackend(engine_path=str(engine))
    got = []
    for x, p in _inputs("cpu"):
        x, p = x.pin_memory(), p.pin_memory()
        _keep_busy()
        out = backend(x, {"prompt_maps": p})
        x.fill_(9.0)
        p.fill_(9.0)
        got.append(out)
    _assert_same(got, expected)


@requires_tensorrt
def test_calls_from_different_streams(engine):
    """Every call from another stream, held up by other work."""
    expected = _expected(engine)
    backend = TensorRTBackend(engine_path=str(engine))
    streams = [torch.cuda.Stream() for _ in range(3)]
    got = []
    for x, p in _inputs():  # not enumerate(): it keeps the pair alive
        torch.cuda.synchronize()  # x and p are ready, whatever the stream
        with torch.cuda.stream(streams[len(got) % len(streams)]):
            _keep_busy()
            out = backend(x, {"prompt_maps": p})
            got.append({k: v.clone() for k, v in out.items()})
        # Memory of the default stream that the run on the busy one has yet to read.
        shapes = x.shape, p.shape
        del x, p
        _take_the_place_of(*shapes)
    torch.cuda.synchronize()
    _assert_same(got, expected)


@requires_tensorrt
def test_a_backend_dropped_while_its_engine_runs(engine, stream):
    expected = _expected(engine)
    got = []
    for x, p in _inputs():
        _keep_busy()
        got.append(TensorRTBackend(engine_path=str(engine))(x, {"prompt_maps": p}))
    _assert_same(got, expected)


@requires_tensorrt
def test_wait_option_returns_a_finished_run(engine, stream):
    backend = TensorRTBackend(engine_path=str(engine), wait=True)
    x, p = next(_inputs())
    _keep_busy()
    backend(x, {"prompt_maps": p})
    assert stream.query()


@requires_tensorrt
def test_pinned_decoding_into_an_engine(engine):
    """Frames decoded into pinned buffers, uploaded and run without ever waiting.

    A buffer reused before its upload is done would give another frame's output.
    """
    from pathlib import Path

    import sleap_io as sio

    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.providers import VideoProvider

    path = Path(__file__).parents[3] / "assets/datasets/centered_pair_small.mp4"
    if not (path.exists() and hasattr(sio.Video, "read_batch_into")):
        pytest.skip("needs the test video and a sleap-io that decodes into a buffer")

    def run(pinned, wait):
        backend = TensorRTBackend(engine_path=str(engine), wait=wait)
        predictor = Predictor(
            layer=types.SimpleNamespace(predict=None),
            device="cuda",
            pinned_decode=pinned,
            upload_batches=True,
        )
        video = sio.load_video(str(path))
        provider = VideoProvider(video=video, batch_size=MAX_BATCH, frames=range(102))
        outs, used_pinned = [], []
        for batch in predictor._provider_batches(provider):
            used_pinned.append(torch.from_numpy(batch.images).is_pinned())
            if not wait:
                _keep_busy()
            x = predictor._upload_images(batch.images)
            x = x[..., :1].permute(0, 3, 1, 2)[:, :, 176:208, 176:208].float()
            outs.append(backend(x, {"prompt_maps": x.repeat(1, 2, 1, 1)}))
        video.close()
        assert any(used_pinned) is pinned
        return [{k: v.cpu() for k, v in o.items()} for o in outs]

    expected = run(pinned=False, wait=True)
    assert len(expected) == 26 and expected[-1]["mean"].shape[0] == 2
    _assert_same(run(pinned=True, wait=False), expected)
