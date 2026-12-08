"""Centered-instance export with sub-pixel peaks found in the graph (experimental)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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

#: Name of the decode submodule: its nodes carry this scope, which the FP16-E
#: rewrite keeps in fp32 (``POSE_HEAD_FP32_EXCLUDE_SCOPES``).
DECODE_SCOPE = "wsa_decode"

#: Where a prompted graph takes its prompt: ``"image"`` at the crop's resolution
#: (the model's adapter projects it), ``"token"`` average-pooled to the ViT token
#: grid, ``(H / stride, W / stride)`` (a ``TokenSpacePromptAdapter``).
PROMPT_SPACES = ("image", "token")


def model_prompt_space(model: nn.Module) -> Tuple[str, int]:
    """The prompt space a model's adapter works in, and that space's stride.

    Returns:
        ``("token", token_stride)`` when the backbone's prompt adapter is a
        :class:`~sleap_nn.architectures.prompt_adapter.TokenSpacePromptAdapter`,
        else ``("image", 1)``.
    """
    from sleap_nn.architectures.prompt_adapter import TokenSpacePromptAdapter

    backbone = getattr(model, "backbone", None)
    if isinstance(getattr(backbone, "prompt_adapter", None), TokenSpacePromptAdapter):
        return "token", int(backbone.token_stride)
    return "image", 1


class WSADecode(nn.Module):
    """The refined-peaks graph's decode: raw head outputs -> peaks and probabilities.

    Global confidence-map maximum per node, refined by a ``window x window``
    soft-argmax, scaled to crop pixels; sigmoids of the auxiliary heads. Every
    output is computed in fp32. Held by :class:`RefinedPeaksONNXWrapper` as
    ``wsa_decode``, so its nodes carry that scope and the rewrite for strongly typed
    TensorRT builds keeps them in fp32 whatever precision the rest of the graph is
    cast to (TensorRT 10's builder flags do not).

    Args:
        n_nodes: Number of confidence-map channels.
        output_stride: Confidence-map output stride.
        input_scale: The model's input scale.
        window: Odd soft-argmax window side (>= 3).
        beta: Soft-argmax inverse temperature.
    """

    def __init__(
        self,
        n_nodes: int,
        output_stride: int,
        input_scale: float = 1.0,
        window: int = 5,
        beta: float = 8.0,
    ) -> None:
        """Initialize."""
        super().__init__()
        if int(window) < 3 or int(window) % 2 == 0:
            raise ValueError(f"window must be an odd integer >= 3, got {window}.")
        self.n_nodes = int(n_nodes)
        self.output_stride = int(output_stride)
        self.input_scale = float(input_scale)
        self.window = int(window)
        self.beta = float(beta)

    def forward(
        self,
        confmaps: torch.Tensor,
        imcorr: Optional[torch.Tensor] = None,
        probpose: Optional[torch.Tensor] = None,
        eoks: Optional[torch.Tensor] = None,
        chirality: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode; outputs keyed by graph output name (only for the heads given)."""
        confmaps = confmaps.float()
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
        if imcorr is not None:
            result[IMCORR_OUTPUT] = (imcorr.float() / self.input_scale).reshape(
                -1, k, 2
            )
        if probpose is not None:
            result[PROBPOSE_OUTPUT] = torch.sigmoid(probpose.float()).reshape(-1, k, 3)
        if eoks is not None:
            result[EOKS_OUTPUT] = torch.sigmoid(eoks.float()).reshape(-1, 1)
        if chirality is not None:
            result[CHIRALITY_OUTPUT] = torch.sigmoid(chirality.float()).reshape(-1, 1)
        return result


class RefinedPeaksONNXWrapper(BaseExportWrapper):
    """Crops -> per-node sub-pixel peaks, refined in the graph.

    Inputs (``float32``, dynamic batch, static height and width):

    - ``image`` ``(batch, C, H, W)`` in ``[0, 255]``, scaled by 1/255 in the graph.
    - ``prompt_maps``, only when the model has a spatial prompt adapter; the caller
      draws the prompts. ``(batch, prompt_channels, H, W)`` for an image-space
      graph; ``(batch, prompt_channels, H / stride, W / stride)`` for a token-space
      graph (``prompt_space="token"``, a token-space adapter): the prompts drawn at
      crop resolution, average-pooled by the token stride (:meth:`prompt_hw`).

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

    The decode (peaks, values, sigmoids) is the ``wsa_decode`` submodule
    (:class:`WSADecode`), whose nodes stay fp32 under the FP16-E rewrite. No
    threshold is applied in the graph: neither a peak-value threshold nor the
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
        prompt_space: ``"image"``, ``"token"`` or ``None`` (default: the space of the
            model's prompt adapter, :func:`model_prompt_space`). ``"image"`` on a
            token-space model takes full-resolution prompts and pools them in the
            graph; ``"token"`` needs a token-space adapter.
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
        prompt_space: Optional[str] = None,
    ) -> None:
        """Initialize."""
        super().__init__(model)
        self.wsa_decode = WSADecode(
            n_nodes, output_stride, input_scale=input_scale, window=window, beta=beta
        )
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
        model_space, model_stride = model_prompt_space(model)
        if prompt_space is None:
            prompt_space = model_space if self.prompt_channels > 0 else "image"
        if prompt_space not in PROMPT_SPACES:
            raise ValueError(
                f"prompt_space must be one of {PROMPT_SPACES}, got {prompt_space!r}."
            )
        if prompt_space == "token" and model_space != "token":
            raise ValueError(
                "prompt_space='token' needs a token-space prompt adapter "
                "(pretrained.prompt_token_space); this model's adapter takes "
                "image-resolution prompts."
            )
        self.prompt_space = prompt_space
        self.prompt_stride = model_stride if prompt_space == "token" else 1
        self.has_imcorr = getattr(model, "imcorr_head", None) is not None
        probpose = getattr(model, "probpose_head", None)
        self.has_probpose = probpose is not None
        self.has_eoks = bool(self.has_probpose and probpose.predict_eoks)
        self.has_chirality = getattr(model, "chirality_head", None) is not None
        self.export_confmaps = bool(export_confmaps)

    def prompt_hw(self, image_hw: Sequence[int]) -> Tuple[int, int]:
        """Height and width of the ``prompt_maps`` input for crops of ``image_hw``.

        The crop size for an image-space graph. For a token-space graph, the token
        grid of the network input: the crop resized by the input scale, divided by
        the token stride.

        Raises:
            ValueError: A token-space graph whose network input does not tile the
                token grid exactly.
        """
        h, w = int(image_hw[0]), int(image_hw[1])
        if self.prompt_space == "image":
            return h, w
        if self._resize_rule is not None:
            p, q, _ = self._resize_rule
            h, w = max(1, (h * p) // q), max(1, (w * p) // q)
        s = self.prompt_stride
        if h % s or w % s:
            raise ValueError(
                f"A token-space prompt needs a network input that tiles the token "
                f"grid: {h}x{w} is not a multiple of the token stride {s}."
            )
        return h // s, w // s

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
            # A token-space adapter takes a prompt on the token grid as it is (and
            # pools a full-resolution one itself).
            out = self.model(image, prompt=prompt_maps, **fwd_kwargs)
        else:
            out = self.model(image, **fwd_kwargs)
        confmaps = out["CenteredInstanceConfmapsHead"]
        result = self.wsa_decode(
            confmaps,
            imcorr=out["ImCorrCoords"] if self.has_imcorr else None,
            probpose=out["ProbPoseHead"] if self.has_probpose else None,
            eoks=out["ProbPoseEOKS"] if self.has_eoks else None,
            chirality=out["ChiralityHead"] if self.has_chirality else None,
        )
        if self.export_confmaps:
            result[CONFMAPS_OUTPUT] = confmaps.float()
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
