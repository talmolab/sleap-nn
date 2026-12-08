"""`sleap-nn export --precision mxfp8|nvfp4`: checks made before any other work.

TensorRT, onnx and the GPU are stubbed, so this runs without them (main CPU job).
"""

import sys
from types import ModuleType

import pytest
import torch
from click.testing import CliRunner

import sleap_nn.export.cli as export_cli
import sleap_nn.export.utils as export_utils


def _module(name, version):
    mod = ModuleType(name)
    mod.__version__ = version
    return mod


@pytest.fixture
def environment(monkeypatch):
    """Set the versions / GPU the export sees; records the configs it loads."""
    loaded = []

    def load(path):
        loaded.append(path)
        raise RuntimeError("the model was loaded")

    monkeypatch.setattr(export_utils, "load_training_config", load)

    def setup(tensorrt="11.5.0.63", onnx="1.20.1", gpus=((12, 0),)):
        for name, version in (("tensorrt", tensorrt), ("onnx", onnx)):
            mod = None if version is None else _module(name, version)
            monkeypatch.setitem(sys.modules, name, mod)  # None: not importable

        def capability(device=None):
            index = None if device is None else torch.device(device).index
            return gpus[index or 0]

        monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(gpus))
        monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
        return loaded

    return setup


def _export(tmp_path, *args):
    return CliRunner().invoke(
        export_cli.export, [str(tmp_path), "--format", "tensorrt", *args]
    )


@pytest.mark.parametrize("precision", ["mxfp8", "nvfp4"])
@pytest.mark.parametrize(
    "env, match",
    [
        (dict(tensorrt=None), "TensorRT is not installed"),
        (dict(tensorrt="10.16.1.11"), "need TensorRT >= 11"),
        (dict(gpus=()), "no CUDA GPU"),
        (dict(gpus=((9, 0),)), "this GPU is 9.0"),
        (dict(onnx=None), "needs onnx >= 1.18"),
        (dict(onnx="1.17.0"), "onnx >= 1.18"),
    ],
)
def test_environment_is_checked_before_the_model_loads(
    tmp_path, environment, precision, env, match
):
    loaded = environment(**env)
    result = _export(tmp_path, "--precision", precision)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "Error: " in result.output and match in result.output
    assert loaded == []


def test_a_capable_environment_goes_on_to_the_model(tmp_path, environment):
    loaded = environment()
    result = _export(tmp_path, "--precision", "nvfp4")
    assert loaded and str(result.exception) == "the model was loaded"


def test_the_gpu_checked_is_the_one_of_the_device_option(tmp_path, environment):
    environment(gpus=((9, 0), (12, 0)))
    args = ("--precision", "mxfp8", "--device")
    assert "this GPU is 9.0" in _export(tmp_path, *args, "cuda:0").output
    assert "this GPU is 9.0" in _export(tmp_path, *args, "cpu").output  # current GPU
    assert str(_export(tmp_path, *args, "cuda:1").exception) == "the model was loaded"


def test_other_precisions_need_none_of_it(tmp_path, environment):
    loaded = environment(tensorrt=None, onnx=None, gpus=())
    _export(tmp_path, "--precision", "bf16")
    assert loaded


def test_held_back_warnings_of_quantized_engines_are_printed():
    """A quantized engine is the fp16 graph: warnings wait for it and are not dropped
    unless the attention logits were kept in fp32."""
    shown = []
    for built in ("mxfp8", "nvfp4"):
        export_cli._emit_deferred_warnings(
            [lambda: shown.append(built)], {"precision_built": built}
        )
    assert shown == ["mxfp8", "nvfp4"]
    applied = {"applied": True, "softmax_unmatched": 0, "softmax_in_subgraphs": 0}
    export_cli._emit_deferred_warnings(
        [lambda: shown.append("x")],
        {"precision_built": "mxfp8", "fp32_islands": applied},
    )
    assert shown == ["mxfp8", "nvfp4"]
