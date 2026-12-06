"""MXFP8 / NVFP4 quantization for TensorRT 11 engines on Blackwell GPUs.

- :mod:`.formats`: FP4 / FP8 / E8M0 encoders, the weight quantizers and the
  NVFP4 fake quantizer (shared with quantization-aware training).
- :mod:`.targets`: which ``nn.Linear`` layers to quantize, located in the ONNX
  graph by weight value.
- :mod:`.rewrite`: the graph rewriters (opset 23, TensorRT ``trt`` domain ops).
- :mod:`.calibration`: activation ``amax`` for NVFP4 (calibration hooks, QAT
  sidecar files).
- :mod:`.audit`: checks that the engine fused the quantized GEMMs.

Used by ``sleap-nn export --precision mxfp8|nvfp4``.
"""

from sleap_nn.export.quantization.rewrite import (
    QUANT_FORMATS,
    QuantizationSpec,
    require_onnx_for_quantization,
    rewrite_quantized,
    upgrade_opset,
    write_quantized_graph,
)
from sleap_nn.export.quantization.targets import (
    map_linear_layers,
    select_quant_targets,
    vit_encoders,
)

__all__ = [
    "QUANT_FORMATS",
    "QuantizationSpec",
    "map_linear_layers",
    "require_onnx_for_quantization",
    "rewrite_quantized",
    "select_quant_targets",
    "upgrade_opset",
    "vit_encoders",
    "write_quantized_graph",
]
