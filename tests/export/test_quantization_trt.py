"""MXFP8 / NVFP4 TensorRT engines of a tiny plain ViT (GPU: TensorRT >= 11, Blackwell).

Skipped without CUDA, TensorRT 11 or a compute-capability >= 10.0 GPU (CI is CPU
only; run on a Blackwell node).
"""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from .conftest import requires_tensorrt

transformers = pytest.importorskip("transformers")
onnx = pytest.importorskip("onnx")


def _blackwell_trt11() -> bool:
    try:
        import tensorrt as trt
    except ImportError:
        return False
    major = int(str(trt.__version__).split(".")[0])
    return major >= 11 and torch.cuda.get_device_capability() >= (10, 0)


pytestmark = [
    requires_tensorrt,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and _blackwell_trt11()),
        reason="needs TensorRT >= 11 and a Blackwell GPU",
    ),
]

from sleap_nn.architectures.model import Model  # noqa: E402
from sleap_nn.export.wrappers.base import BaseExportWrapper  # noqa: E402

D = 128  # wide enough for TensorRT's block-scaled GEMM kernels


class _ConfmapsWrapper(BaseExportWrapper):
    def forward(self, image):
        out = self.model(self._normalize_uint8(image))
        return {"confmaps": self._extract_tensor(out, ["confmap"])}


@pytest.fixture(scope="module")
def tiny_vit(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trt_vit")
    # CLIP: plain bicubic position-embedding resize (DINOv2 resizes with antialias,
    # which TensorRT cannot parse at all).
    config = transformers.CLIPVisionConfig(
        hidden_size=D,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=4 * D,
        patch_size=16,
        image_size=64,
    )
    config.save_pretrained(tmp / "cfg")
    backbone_config = OmegaConf.create(
        dict(
            source="hf",
            model_name=(tmp / "cfg").as_posix(),
            weights=False,
            mode="auto",
            in_channels=3,
            output_stride=4,
            max_stride=32,
            normalize=True,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
            vit_decoder="simple",
        )
    )
    heads = OmegaConf.create(
        {"confmaps": {"part_names": ["a", "b"], "sigma": 2.5, "output_stride": 4}}
    )
    torch.manual_seed(0)
    model = Model(
        backbone_type="pretrained",
        backbone_config=backbone_config,
        head_configs=heads,
        model_type="single_instance",
    ).eval()
    return model, _ConfmapsWrapper(model).eval().cuda()


def _run_engine(path, x):
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    ctx = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
    out = [n for n in names if n != inp][0]
    x = x.contiguous()
    ctx.set_input_shape(inp, tuple(x.shape))
    ctx.set_tensor_address(inp, x.data_ptr())
    y = torch.empty(tuple(ctx.get_tensor_shape(out)), device="cuda")
    ctx.set_tensor_address(out, y.data_ptr())
    stream = torch.cuda.current_stream()
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return y


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_quantized_engine_fuses_every_layer_and_tracks_fp32(tiny_vit, tmp_path, fmt):
    from sleap_nn.export.exporters import export_to_tensorrt
    from sleap_nn.export.quantization import QuantizationSpec, select_quant_targets
    from sleap_nn.export.quantization.calibration import calibrate_act_amax

    model, wrapper = tiny_vit
    targets = select_quant_targets(model, None, 32 if fmt == "mxfp8" else 16)
    images = torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8, device="cuda")
    amax = None
    if fmt == "nvfp4":
        amax = calibrate_act_amax(targets, lambda: wrapper(images))
    spec = QuantizationSpec(format=fmt, modules=targets, act_amax=amax)
    info = {}
    shape = (1, 3, 64, 64)
    engine = export_to_tensorrt(
        wrapper,
        tmp_path / "model.trt",
        input_shape=shape,
        input_dtype=torch.uint8,
        precision=fmt,
        min_shape=shape,
        opt_shape=(4, 3, 64, 64),
        max_shape=(8, 3, 64, 64),
        verbose=False,
        _build_info=info,
        quantization=spec,
    )
    q = info["quantization"]
    assert q["n_fused"] == q["n_gemms"] == len(targets) == 12
    assert info["precision_built"] == fmt and info["typing"] == "strong"
    graph = onnx.load(str(tmp_path / info["tensorrt_graph"]))
    onnx.checker.check_model(graph, full_check=True)
    assert not (tmp_path / "tensorrt_graph" / "model.fp16.onnx").exists()
    y = _run_engine(engine, images)  # the graph takes uint8 frames
    with torch.no_grad():
        ref = wrapper(images)["confmaps"]
    assert torch.isfinite(y).all()
    err = (y - ref).abs().max().item() / ref.abs().max().item()
    assert np.isfinite(err) and err < (0.1 if fmt == "mxfp8" else 0.25), err
    json.dumps(q)  # metadata-serializable
