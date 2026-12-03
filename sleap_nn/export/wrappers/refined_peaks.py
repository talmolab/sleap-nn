"""Centered-instance export with sub-pixel peaks found in the graph (experimental)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
from torch import nn

from sleap_nn.export.wrappers.base import (
    BaseExportWrapper,
    antialiased_resize,
    input_scale_resize_rule,
)
from sleap_nn.inference.ops.peaks import window_soft_argmax_refinement

#: Output names, in graph order (auxiliary heads only when present / enabled).
PEAKS_OUTPUT = "peaks_px"
VALUES_OUTPUT = "peak_vals"
IMCORR_OUTPUT = "imcorr_xy"
PROBPOSE_OUTPUT = "probpose"
EOKS_OUTPUT = "probpose_eoks"
CHIRALITY_OUTPUT = "chirality"
CONFMAPS_OUTPUT = "confmaps"
PROMPT_INPUT = "prompt_maps"


class RefinedPeaksONNXWrapper(BaseExportWrapper):
    """Crops -> per-node sub-pixel peaks, refined in the graph.

    Inputs (``float32``, dynamic batch, static height and width):

    - ``image`` ``(batch, C, H, W)`` in ``[0, 255]``, scaled by 1/255 in the graph.
    - ``prompt_maps`` ``(batch, prompt_channels, H, W)``, only when the model has a
      spatial prompt adapter; the caller draws the prompts.

    Outputs (``float32``, dynamic batch, static node count ``K``):

    - ``peaks_px`` ``(batch, K, 2)``: each node's global confidence-map maximum,
      refined by a ``window x window`` soft-argmax with inverse temperature ``beta``
      (:func:`~sleap_nn.inference.ops.peaks.window_soft_argmax_refinement`), in crop
      pixels (times the output stride, divided by the input scale).
    - ``peak_vals`` ``(batch, K)``: each node's maximum confidence-map value.
    - ``imcorr_xy`` ``(batch, K, 2)``: image-correlated refined coordinates in crop
      pixels, only when the model has an ``imcorr_head``.
    - ``probpose`` ``(batch, K, 3)``: sigmoid of a ProbPose head (in crop,
      labelled, outside the crop), only with that head.
    - ``probpose_eoks`` ``(batch, 1)``: sigmoid of its expected-OKS output, only
      with that head.
    - ``chirality`` ``(batch, 1)``: sigmoid of a chirality head, only with that
      head. In-graph view-factored bilateral permutation is skipped so the exported
      graph stays static-shape and caller-controllable via ``chirality_prior``.
    - ``confmaps`` ``(batch, K, H_cm, W_cm)``: raw confidence maps, only when
      ``export_confmaps=True`` (off by default).

    No threshold is applied in the graph: neither a peak-value threshold nor the
    ProbPose ``probpose_threshold``; both are the caller's to apply. The peak
    search is a plain global argmax (no ``nonzero``, no data-dependent control
    flow). The model stays under ``model.`` so its backbone's nodes carry a
    ``backbone/`` scope (what the fp16 typed graph reduces).

    Args:
        model: The centered-instance :class:`~sleap_nn.architectures.model.Model`.
        n_nodes: Number of confidence-map channels (after any node filter).
        output_stride: Confidence-map output stride.
        input_scale: The model's input scale (crops are resized by it in the graph).
        window: Odd soft-argmax window side (>= 3).
        beta: Soft-argmax inverse temperature.
        prompt_channels: Spatial prompt channels (``0``: no ``prompt_maps`` input).
        export_confmaps: Also emit raw ``confmaps`` ``(batch, K, H_cm, W_cm)`` for
            external scorers (default ``False``).
        fuse_bn: Fold ``Conv2d/ConvTranspose2d + BatchNorm2d`` pairs in place via
            ``model.fuse_bn_for_export()`` prior to tracing (default ``True``).
    """

    def __init__(
        self,
        model: nn.Module,
        n_nodes: int,
        output_stride: int,
        input_scale: float = 1.0,
        window: int = 5,
        beta: float = 8.0,
        prompt_channels: int = 0,
        export_confmaps: bool = False,
        fuse_bn: bool = True,
    ) -> None:
        """Initialize."""
        super().__init__(model)
        if int(window) < 3 or int(window) % 2 == 0:
            raise ValueError(f"window must be an odd integer >= 3, got {window}.")
        self.bn_layers_fused = 0
        if fuse_bn:
            model.eval()
            if hasattr(model, "fuse_bn_for_export"):
                self.bn_layers_fused = int(model.fuse_bn_for_export())
        self.n_nodes = int(n_nodes)
        self.output_stride = int(output_stride)
        self.input_scale = float(input_scale)
        self._resize_rule = input_scale_resize_rule(input_scale)
        self.window = int(window)
        self.beta = float(beta)
        self.prompt_channels = int(prompt_channels)
        self.has_imcorr = getattr(model, "imcorr_head", None) is not None
        probpose = getattr(model, "probpose_head", None)
        self.has_probpose = probpose is not None
        self.has_eoks = bool(self.has_probpose and probpose.predict_eoks)
        self.has_chirality = getattr(model, "chirality_head", None) is not None
        self.export_confmaps = bool(export_confmaps)

    @property
    def input_names(self) -> List[str]:
        """Graph input names."""
        return ["image"] + ([PROMPT_INPUT] if self.prompt_channels > 0 else [])

    @property
    def output_names(self) -> List[str]:
        """Graph output names, in order."""
        names = [PEAKS_OUTPUT, VALUES_OUTPUT]
        if self.has_imcorr:
            names.append(IMCORR_OUTPUT)
        if self.has_probpose:
            names.append(PROBPOSE_OUTPUT)
        if self.has_eoks:
            names.append(EOKS_OUTPUT)
        if self.has_chirality:
            names.append(CHIRALITY_OUTPUT)
        if self.export_confmaps:
            names.append(CONFMAPS_OUTPUT)
        return names

    @property
    def output_shapes(self) -> Dict[str, List[Optional[Union[int, str]]]]:
        """Each output's shape: ``"batch"`` then its static dimensions (``None`` keeps inferred)."""
        k = self.n_nodes
        shapes: Dict[str, List[Optional[Union[int, str]]]] = {
            PEAKS_OUTPUT: ["batch", k, 2],
            VALUES_OUTPUT: ["batch", k],
        }
        if self.has_imcorr:
            shapes[IMCORR_OUTPUT] = ["batch", k, 2]
        if self.has_probpose:
            shapes[PROBPOSE_OUTPUT] = ["batch", k, 3]
        if self.has_eoks:
            shapes[EOKS_OUTPUT] = ["batch", 1]
        if self.has_chirality:
            shapes[CHIRALITY_OUTPUT] = ["batch", 1]
        if self.export_confmaps:
            shapes[CONFMAPS_OUTPUT] = ["batch", k, None, None]
        return shapes

    def forward(
        self, image: torch.Tensor, prompt_maps: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Run the network and find the refined peaks."""
        image = self._normalize_uint8(image)
        if self._resize_rule is not None:
            image = antialiased_resize(image, *self._resize_rule)
        fwd_kwargs: Dict[str, object] = {}
        if getattr(self.model, "chirality_view_factored", False):
            # Keep the exported graph static-shape and prior-agnostic; callers
            # apply bilateral channel swaps post-graph using `chirality`.
            fwd_kwargs["apply_chirality_swap"] = False
        if self.prompt_channels > 0:
            out = self.model(image, prompt=prompt_maps, **fwd_kwargs)
        else:
            out = self.model(image, **fwd_kwargs)
        confmaps = out["CenteredInstanceConfmapsHead"].float()
        k = self.n_nodes
        height, width = confmaps.shape[-2], confmaps.shape[-1]
        values, index = confmaps.reshape(-1, k, height * width).max(dim=-1)
        rough = torch.stack(
            [
                (index % width).float(),
                torch.div(index, width, rounding_mode="floor").float(),
            ],
            dim=-1,
        )
        refined = window_soft_argmax_refinement(
            confmaps, rough, window=self.window, beta=self.beta
        )
        scale = self.output_stride / self.input_scale
        # Reshapes with the constant node count keep K static in the graph.
        result = {
            PEAKS_OUTPUT: (refined * scale).reshape(-1, k, 2),
            VALUES_OUTPUT: values.reshape(-1, k),
        }
        if self.has_imcorr:
            result[IMCORR_OUTPUT] = (
                out["ImCorrCoords"].float() / self.input_scale
            ).reshape(-1, k, 2)
        if self.has_probpose:
            result[PROBPOSE_OUTPUT] = torch.sigmoid(
                out["ProbPoseHead"].float()
            ).reshape(-1, k, 3)
        if self.has_eoks:
            result[EOKS_OUTPUT] = torch.sigmoid(out["ProbPoseEOKS"].float()).reshape(
                -1, 1
            )
        if self.has_chirality:
            result[CHIRALITY_OUTPUT] = torch.sigmoid(
                out["ChiralityHead"].float()
            ).reshape(-1, 1)
        if self.export_confmaps:
            result[CONFMAPS_OUTPUT] = confmaps
        return result


def pin_output_dims(
    onnx_path: Union[str, Path],
    shapes: Dict[str, Sequence[Optional[Union[int, str]]]],
) -> None:
    """Write static output dimensions into an exported graph, checked.

    The TorchScript exporter labels the dimensions of a ``Reshape`` to a constant
    shape symbolically; this writes the known values (``"batch"`` stays a named
    dimension; ``None`` preserves the exported dimension) and runs ONNX's strict
    shape inference, which fails if they contradict the graph. External weights
    are left as they are.
    """
    import onnx

    path = Path(onnx_path)
    model = onnx.load(str(path), load_external_data=False)
    for out in model.graph.output:
        if out.name not in shapes:
            continue
        dims = out.type.tensor_type.shape.dim
        want = list(shapes[out.name])
        if len(dims) != len(want):
            raise ValueError(
                f"Output {out.name!r} has rank {len(dims)}, expected {len(want)}."
            )
        for d, w in zip(dims, want):
            if w is None:
                continue
            if isinstance(w, str):
                d.dim_param = w
            else:
                d.dim_value = int(w)
    # Initializers carry their shapes even with external data, so this needs no
    # weights.
    onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    onnx.save_model(model, str(path))
