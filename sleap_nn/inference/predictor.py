"""``Predictor`` — high-level orchestrator for the inference stack.

Composes an :class:`InferenceLayer` (or composed layer like
:class:`TopDownLayer`) with a :class:`Provider` source and a
:class:`FilterPipeline` post-processor.

Three usage tiers:

* :meth:`predict` — synchronous, returns ``sio.Labels`` (or a list of
  ``Outputs`` if ``make_labels=False``). Loads everything into memory;
  use for short videos / interactive sessions.
* :meth:`predict_streaming` — yields one ``Outputs`` per batch as a
  generator; nothing is retained across batches, so memory stays
  O(batch) (with ``paf_workers>0``, O(in-flight window)). Tracking is
  not supported here (it needs the full frame list); use :meth:`predict`.
* :meth:`predict_to_file` — buffered write of a ``.slp`` via
  :class:`IncrementalLabelsWriter`. Heavy tensors are dropped per batch;
  the (slimmed) ``LabeledFrame``s accumulate until finalize (see that
  class for the memory note).
"""

from __future__ import annotations

from contextvars import ContextVar
import copy
import functools
import json
from pathlib import Path
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import attrs
import numpy as np
import torch
from loguru import logger

from sleap_nn.inference.filters import FilterConfig, FilterPipeline
from sleap_nn.config.model_config import BBOX_MODEL_TYPES
from sleap_nn.config.utils import check_tiling_parity
from sleap_nn.inference.layers.backends import TorchBackend
from sleap_nn.inference.layers.bbox import BBoxLayer, BBoxStageLayer
from sleap_nn.inference.layers.base import InferenceLayer
from sleap_nn.inference.layers.bottomup import BottomUpLayer
from sleap_nn.inference.layers.bottomup_multiclass import BottomUpMultiClassLayer
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.centroid import CentroidLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.ops.peaks import resolve_refinement
from sleap_nn.inference.layers.segmentation import (
    SegmentationLayer,
    SemanticSegmentationLayer,
)
from sleap_nn.inference.layers.embedding import EmbeddingLayer, TopDownEmbeddingLayer
from sleap_nn.inference.layers.single_instance import SingleInstanceLayer
from sleap_nn.inference.layers.tiled import (
    TiledLayer,
    TiledSegmentationLayer,
    TiledSemanticSegmentationLayer,
)
from sleap_nn.inference.layers.topdown import TopDownLayer
from sleap_nn.inference.layers.topdown_multiclass import (
    CenteredInstanceMultiClassLayer,
    TopDownMultiClassLayer,
)
from sleap_nn.inference.layers.topdown_segmentation import (
    CenteredInstanceMaskLayer,
    TopDownSegmentationLayer,
)
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.providers import Batch, FrameFit, Provider
from sleap_nn.inference.tracking import (
    TrackerConfig,
    apply_tracking,
    tracker_config_params,
)


class _CentroidPackaging(NamedTuple):
    """Single-source centroid output-packaging decision.

    Resolved once per :class:`Predictor` (see ``_resolve_centroid_packaging``)
    and threaded identically into in-memory ``to_labels`` and the streaming
    writer so all output paths agree.
    """

    collapse_skeleton: Optional[Any]  # 1-node sio.Skeleton, or None (no collapse)
    anchor_ind: Optional[int]
    emit_centroid: str  # "instance" | "centroid" | "both"
    source: str  # sio.Centroid.source method tag


if TYPE_CHECKING:
    import sleap_io as sio

    from sleap_nn.export.metadata import ExportMetadata
    from sleap_nn.inference.node_filter import NodeFilter


def _safe_len(provider: Any) -> int:
    """Return ``len(provider)`` or ``-1`` if the provider doesn't expose ``__len__``."""
    try:
        return len(provider)
    except TypeError:
        return -1


def _torch_backends(layer: Any) -> List[TorchBackend]:
    """Every :class:`TorchBackend` in a layer composition, stage 1 first.

    Walks the layer's attributes (``backend``, ``centroid_layer``,
    ``centered_instance_layer``, a tiled layer's ``inner``, ...) so callers need
    not know each composition's shape. Exported layers hold no ``TorchBackend``.
    """
    found: List[TorchBackend] = []
    seen: set = set()

    def walk(obj: Any) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, TorchBackend):
            found.append(obj)
            return
        cls = type(obj)
        if not cls.__module__.startswith("sleap_nn.inference.layers"):
            return
        if attrs.has(cls):  # e.g. the slotted exported layers
            values = [getattr(obj, f.name, None) for f in attrs.fields(cls)]
        else:
            values = list(getattr(obj, "__dict__", {}).values())
        for value in values:
            walk(value)

    walk(layer)
    return found


def _is_cuda(device: Any) -> bool:
    """Whether ``device`` (a string, a ``torch.device`` or ``None``) is a CUDA one."""
    if device is None or str(device) == "auto":
        return False
    return torch.device(device).type == "cuda"


# ``upload_batches="auto"`` uploads a batch only if it takes at most 1/32 of the free
# GPU memory. The resize briefly needs about 10 times the batch (as float32), and the
# uploaded frames stay next to the models while they run; the rest is for the models.
_AUTO_UPLOAD_FREE_FRACTION = 1 / 32


def _free_cuda_bytes(device: Any) -> int:
    """Bytes torch can still allocate on ``device`` (0 if that can't be read)."""
    try:
        free, _total = torch.cuda.mem_get_info(device)
        unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
    except (RuntimeError, AssertionError):
        return 0
    return int(free + unused)


def _safe_num_frames(provider: Any) -> int:
    """Return ``provider.num_frames()`` or ``-1`` if unavailable/unknown.

    Used to drive frame-based (batch-size-invariant) progress reporting.
    Falls back to ``-1`` for providers that don't implement ``num_frames``.
    """
    fn = getattr(provider, "num_frames", None)
    if fn is None:
        return -1
    try:
        return fn()
    except (TypeError, AttributeError):
        return -1


# ─────────────────────────────────────────────────────────────────────────
# Layer builders — one per model type, given a LoadedAssets instance
# ─────────────────────────────────────────────────────────────────────────


def _pp_field(assets: Any, name: str, default: Any = None) -> Any:
    """Read a field from the loaded assets' resolved ``preprocess_config``."""
    cfg = getattr(assets, "preprocess_config", None)
    if cfg is None:
        return default
    try:
        val = cfg[name] if not hasattr(cfg, name) else getattr(cfg, name)
    except (KeyError, AttributeError):
        return default
    return val if val is not None else default


_MULTICLASS_HEAD_SUBKEY = {
    "multi_class_topdown": "class_vectors",
    "multi_class_bottomup": "class_maps",
}


def _multiclass_head_field(
    assets: Any, head_type: str, field: str, default: Any
) -> Any:
    """Read one field off a multi-class head's saved training config.

    The single reader behind :func:`_multiclass_class_names` and
    :func:`_multiclass_class_output`, mirroring legacy ``predictors.py`` track
    construction:

    * ``multi_class_topdown`` →
      ``confmap_config.model_config.head_configs.multi_class_topdown.class_vectors.*``
      (TopDownMultiClass, predictors.py:3808-3811).
    * ``multi_class_bottomup`` →
      ``bottomup_config.model_config.head_configs.multi_class_bottomup.class_maps.*``
      (BottomUpMultiClass, predictors.py:2966-2969).

    Returns ``default`` for an unknown head type, a missing config, a missing
    field (a checkpoint trained before it existed), or an explicit ``None``.
    """
    sub_key = _MULTICLASS_HEAD_SUBKEY.get(head_type)
    if sub_key is None:
        return default
    cfg = getattr(
        assets,
        "confmap_config" if head_type == "multi_class_topdown" else "bottomup_config",
        None,
    )
    if cfg is None:
        return default
    try:
        value = cfg.model_config.head_configs[head_type][sub_key][field]
    except (KeyError, AttributeError, TypeError):
        return default
    return default if value is None else value


def _multiclass_class_names(assets: Any, head_type: str) -> Optional[List[str]]:
    """Ordered class names for a multi-class head from the training config.

    Returns ``None`` when the config or class list is unavailable.
    """
    classes = _multiclass_head_field(assets, head_type, "classes", None)
    return None if classes is None else [str(c) for c in classes]


_ACTIVE_PREVIEW_COLLECTOR: ContextVar[Optional[Any]] = ContextVar(
    "_active_preview_collector", default=None
)


def _multiclass_class_output(assets: Any, head_type: str) -> str:
    """How a multi-class head's classes map to ``sleap_io`` objects.

    Reads the ``class_output`` field off the head config (``"track"`` /
    ``"identity"``). Defaults to ``"track"`` when unavailable (e.g. a legacy
    checkpoint trained before this field existed), which restores the track-only
    packaging — no global ``sio.Identity`` is fabricated unless the model
    explicitly declares its classes are unique individuals.

    Raises:
        NotImplementedError: For any other value. Validated here, while the layer
            is built, so a hand-written config fails BEFORE the inference pass
            rather than in ``to_labels`` after it.
    """
    class_output = str(
        _multiclass_head_field(assets, head_type, "class_output", "track")
    )
    if class_output not in _SUPPORTED_CLASS_OUTPUTS:
        raise NotImplementedError(_unsupported_class_output_message(class_output))
    return class_output


_SUPPORTED_CLASS_OUTPUTS = ("track", "identity")


def _unsupported_class_output_message(class_output: str) -> str:
    return (
        f"class_output={class_output!r} is not supported; predicted classes "
        "can be emitted as 'track' (default) or 'identity'. Set the "
        "multi-class head's class_output to one of those. (sleap-io does "
        "have a Category data model, but mapping classes onto it is not "
        "implemented.)"
    )


def _build_single_instance_layer(predictor: Any, device: str) -> SingleInstanceLayer:
    """Wrap a ``SingleInstanceInferenceModel`` in an ``InferenceLayer``."""
    inf = predictor.inference_model
    return SingleInstanceLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        output_stride=inf.output_stride,
        max_stride=getattr(predictor, "max_stride", 1),
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=inf.peak_threshold,
            refinement=inf.refinement or "none",
            integral_patch_size=inf.integral_patch_size,
            dark_blur_sigma=getattr(inf, "dark_blur_sigma", 1.0),
            return_confmaps=getattr(inf, "return_confmaps", False),
        ),
    )


def _tiling_source_cfg(assets: Any) -> Any:
    """Return the loaded training config that carries the tiling geometry, or None.

    The single-instance loader stashes the full training config on
    ``LoadedAssets.confmap_config``; the bottom-up segmentation loader stashes it
    on ``LoadedAssets.bottomup_config``. The tiling geometry (written back at
    train setup) lives at ``data_config.preprocessing.tiling`` inside whichever
    is populated.
    """
    for attr in ("confmap_config", "bottomup_config"):
        cfg = getattr(assets, attr, None)
        if cfg is not None:
            return cfg
    return None


def _resolve_tiling_cfg(assets: Any) -> Any:
    """Return ``data_config.preprocessing.tiling`` off the loaded assets, or None.

    Reads the tiling geometry from whichever training config the loader stashed
    (``confmap_config`` for single-instance, ``bottomup_config`` for bottom-up
    segmentation); see :func:`_tiling_source_cfg`.
    """
    from omegaconf import OmegaConf

    cfg = _tiling_source_cfg(assets)
    if cfg is None:
        return None
    return OmegaConf.select(cfg, "data_config.preprocessing.tiling")


def _build_tiled_layer(
    inner_layer: InferenceLayer, tiling: Any, *, device: str
) -> TiledLayer:
    """Wrap an inner confmap layer in a :class:`TiledLayer`.

    Refuses baked (ONNX/TensorRT) backends — tiled export is deferred. Runtime
    knobs come off the ``tiling`` config; ``tile_batch_size`` falls back to a
    conservative default of ``8`` when unset.
    """
    if inner_layer.backend.does_baked_postproc:
        raise NotImplementedError(
            "Tiled inference is not supported for exported (ONNX/TensorRT) models "
            "(tiled export deferred)."
        )
    return TiledLayer(
        inner_layer=inner_layer,
        tile_size=int(tiling.tile_size),
        overlap=int(tiling.overlap),
        blend=tiling.blend,
        sigma_scale=tiling.sigma_scale,
        min_overlap_fraction=tiling.min_overlap_fraction,
        tile_batch_size=tiling.tile_batch_size or 8,
        accumulator_device=tiling.accumulator_device,
        cpu_thresh=tiling.cpu_thresh,
    )


def _build_tiled_segmentation_layer(
    inner_layer: SegmentationLayer, tiling: Any
) -> TiledSegmentationLayer:
    """Wrap an inner ``SegmentationLayer`` in a :class:`TiledSegmentationLayer`.

    Refuses baked (ONNX/TensorRT) backends — tiled export is deferred. Runtime
    knobs come off the ``tiling`` config; ``tile_batch_size`` falls back to a
    conservative default of ``8`` when unset.
    """
    if inner_layer.backend.does_baked_postproc:
        raise NotImplementedError(
            "Tiled inference is not supported for exported (ONNX/TensorRT) models "
            "(tiled export deferred)."
        )
    return TiledSegmentationLayer(
        inner_layer=inner_layer,
        tile_size=int(tiling.tile_size),
        overlap=int(tiling.overlap),
        blend=tiling.blend,
        sigma_scale=tiling.sigma_scale,
        min_overlap_fraction=tiling.min_overlap_fraction,
        tile_batch_size=tiling.tile_batch_size or 8,
        accumulator_device=tiling.accumulator_device,
        cpu_thresh=tiling.cpu_thresh,
    )


def _build_tiled_semantic_segmentation_layer(
    inner_layer: SemanticSegmentationLayer, tiling: Any
) -> TiledSemanticSegmentationLayer:
    """Wrap an inner ``SemanticSegmentationLayer`` in a ``TiledSemanticSegmentationLayer``.

    Refuses baked (ONNX/TensorRT) backends — tiled export is deferred. Runtime
    knobs come off the ``tiling`` config; ``tile_batch_size`` falls back to a
    conservative default of ``8`` when unset.
    """
    if inner_layer.backend.does_baked_postproc:
        raise NotImplementedError(
            "Tiled inference is not supported for exported (ONNX/TensorRT) models "
            "(tiled export deferred)."
        )
    return TiledSemanticSegmentationLayer(
        inner_layer=inner_layer,
        tile_size=int(tiling.tile_size),
        overlap=int(tiling.overlap),
        blend=tiling.blend,
        sigma_scale=tiling.sigma_scale,
        min_overlap_fraction=tiling.min_overlap_fraction,
        tile_batch_size=tiling.tile_batch_size or 8,
        accumulator_device=tiling.accumulator_device,
        cpu_thresh=tiling.cpu_thresh,
    )


def _build_bottomup_layer(predictor: Any, device: str) -> BottomUpLayer:
    """Wrap a ``BottomUpInferenceModel`` in an ``InferenceLayer``."""
    inf = predictor.inference_model
    max_stride = predictor.bottomup_config.model_config.backbone_config[
        predictor.backbone_type
    ]["max_stride"]
    return BottomUpLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        paf_scorer=inf.paf_scorer,
        cms_output_stride=inf.cms_output_stride,
        pafs_output_stride=inf.pafs_output_stride,
        # ``max_instances`` is carried on the LoadedAssets (the legacy
        # ``BottomUpInferenceModel`` has no such field), so read it from the
        # assets, not the inference model — otherwise the cap is silently
        # dropped for the from_model_paths path (#582).
        max_instances=getattr(predictor, "max_instances", None),
        max_stride=max_stride,
        max_peaks_per_node=inf.max_peaks_per_node,
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=inf.peak_threshold,
            refinement=inf.refinement or "none",
            integral_patch_size=inf.integral_patch_size,
            return_confmaps=getattr(inf, "return_confmaps", False),
            return_pafs=getattr(inf, "return_pafs", False),
            return_paf_graph=getattr(inf, "return_paf_graph", False),
        ),
    )


def _build_bottomup_multiclass_layer(
    predictor: Any, device: str
) -> BottomUpMultiClassLayer:
    """Wrap a ``BottomUpMultiClassInferenceModel`` in an ``InferenceLayer``."""
    inf = predictor.inference_model
    max_stride = predictor.bottomup_config.model_config.backbone_config[
        predictor.backbone_type
    ]["max_stride"]
    return BottomUpMultiClassLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        cms_output_stride=inf.cms_output_stride,
        class_maps_output_stride=inf.class_maps_output_stride,
        max_stride=max_stride,
        max_instances=getattr(predictor, "max_instances", None),
        class_names=_multiclass_class_names(predictor, "multi_class_bottomup"),
        class_output=_multiclass_class_output(predictor, "multi_class_bottomup"),
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=inf.peak_threshold,
            refinement=inf.refinement or "none",
            integral_patch_size=inf.integral_patch_size,
            return_confmaps=getattr(inf, "return_confmaps", False),
        ),
    )


def _build_bottomup_segmentation_layer(
    predictor: Any, device: str
) -> SegmentationLayer:
    """Wrap a ``BottomUpSegmentationInferenceModel`` in a ``SegmentationLayer``."""
    inf = predictor.inference_model
    max_stride = getattr(predictor, "max_stride", 1) or 1
    return SegmentationLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        output_stride=inf.output_stride,
        max_stride=max_stride,
        fg_threshold=inf.fg_threshold,
        min_mask_area=getattr(inf, "min_mask_area", 0),
        max_instances=getattr(inf, "max_instances", None),
        center_nms_kernel=getattr(inf, "center_nms_kernel", 3),
        mask_cleanup=getattr(inf, "mask_cleanup", False),
        mask_cleanup_radius=getattr(inf, "mask_cleanup_radius", 0),
        distance_gate_alpha=getattr(inf, "distance_gate_alpha", None),
        merge_fragments=getattr(inf, "merge_fragments", False),
        merge_method=getattr(inf, "merge_method", "greedy"),
        merge_thresholds=getattr(inf, "merge_thresholds", (0.85, 0.6, 0.4)),
        merge_w_valley=getattr(inf, "merge_w_valley", 1.0),
        merge_w_offset=getattr(inf, "merge_w_offset", 0.25),
        merge_dilate=getattr(inf, "merge_dilate", 1),
        full_res_masks=getattr(inf, "full_res_masks", False),
        mask_output=getattr(inf, "mask_output", "mask"),
        polygon_epsilon=getattr(inf, "polygon_epsilon", 0.01),
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(peak_threshold=inf.peak_threshold),
    )


def _build_semantic_segmentation_layer(
    predictor: Any, device: str
) -> SemanticSegmentationLayer:
    """Wrap a ``SemanticSegmentationInferenceModel`` in a ``SemanticSegmentationLayer``."""
    inf = predictor.inference_model
    max_stride = getattr(predictor, "max_stride", 1) or 1
    return SemanticSegmentationLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        output_stride=inf.output_stride,
        max_stride=max_stride,
        fg_threshold=inf.fg_threshold,
        min_mask_area=getattr(inf, "min_mask_area", 0),
        full_res_masks=getattr(inf, "full_res_masks", False),
        mask_output=getattr(inf, "mask_output", "mask"),
        polygon_epsilon=getattr(inf, "polygon_epsilon", 0.01),
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
        ),
    )


def _build_bbox_layer(predictor: Any, device: str) -> BBoxLayer:
    """Wrap a ``BBoxInferenceModel`` in a ``BBoxLayer``."""
    inf = predictor.inference_model
    max_stride = getattr(predictor, "max_stride", 1) or 1
    return BBoxLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        decoder=inf.decoder,
        output_stride=inf.output_stride,
        max_stride=max_stride,
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(predictor, "max_height"),
            max_width=_pp_field(predictor, "max_width"),
            ensure_rgb=_pp_field(predictor, "ensure_rgb"),
            ensure_grayscale=_pp_field(predictor, "ensure_grayscale"),
            resize_mode=_pp_field(predictor, "resize_mode", "letterbox"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=inf.decoder.score_threshold,
            max_instances=getattr(predictor, "max_instances", None),
        ),
    )


def _build_bbox_stage_layer(detector_assets: Any, device: str) -> BBoxStageLayer:
    """The detector of a box-seeded top-down pipeline, wrapped as its stage 1."""
    inf = detector_assets.inference_model
    return BBoxStageLayer(
        backend=TorchBackend(model=inf.torch_model, device=device),
        decoder=inf.decoder,
        output_stride=inf.output_stride,
        max_stride=getattr(detector_assets, "max_stride", 1) or 1,
        preprocess_config=PreprocessConfig(
            scale=inf.input_scale,
            max_height=_pp_field(detector_assets, "max_height"),
            max_width=_pp_field(detector_assets, "max_width"),
            ensure_rgb=_pp_field(detector_assets, "ensure_rgb"),
            ensure_grayscale=_pp_field(detector_assets, "ensure_grayscale"),
            resize_mode=_pp_field(detector_assets, "resize_mode", "letterbox"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=inf.decoder.score_threshold,
            max_instances=getattr(detector_assets, "max_instances", None),
        ),
    )


def _crop_stage_knobs(assets: Any) -> tuple:
    """``(BBoxCropSpec or None, (max_height, max_width))`` of the crop model."""
    from omegaconf import OmegaConf

    from sleap_nn.data.instance_cropping import BBoxCropSpec

    cfg = getattr(assets, "confmap_config", None)
    if cfg is None:
        return None, None
    max_hw = (
        OmegaConf.select(cfg, "data_config.preprocessing.max_height"),
        OmegaConf.select(cfg, "data_config.preprocessing.max_width"),
    )
    return BBoxCropSpec.from_config(cfg), max_hw


def _attach_bbox_stage(
    layer: TopDownLayer,
    assets: Any,
    device: str,
    box_source: Optional[str] = None,
    box_score_threshold: float = 0.0,
) -> TopDownLayer:
    """Seed a top-down layer with boxes: put the detector (or GT boxes) in front.

    Stage 2 stays as built; stage 1 becomes a :class:`BBoxStageLayer` -- the
    loaded detector, or, without one, boxes read from the GT instances (the
    box-scaled analog of the GT-centroid fallback, padded like the crop model's
    training boxes), or with ``box_source="given"`` the boxes handed to each batch
    (``Batch.frame_boxes``). The frame is size-matched to the crop model's own
    training target before cropping, and a box-scaled crop model
    (``crop_mode="bbox"``) gets its crop rule.
    """
    spec, max_hw = _crop_stage_knobs(assets)
    detector = getattr(assets, "detector_assets", None)
    if detector is not None and box_source is None:
        layer.centroid_layer = _build_bbox_stage_layer(detector, device)
    else:
        from omegaconf import OmegaConf

        padding = OmegaConf.select(
            assets.confmap_config, "data_config.bbox_padding", default=0.0
        )
        layer.centroid_layer = BBoxStageLayer(
            backend=layer.centered_instance_layer.backend,
            decoder=None,
            use_gt_boxes=box_source != "given",
            gt_bbox_padding=float(padding or 0.0),
            use_given_boxes=box_source == "given",
            box_score_threshold=box_score_threshold,
            preprocess_config=PreprocessConfig(
                scale=1.0,
                max_height=_pp_field(assets, "max_height"),
                max_width=_pp_field(assets, "max_width"),
                ensure_rgb=_pp_field(assets, "ensure_rgb"),
                ensure_grayscale=_pp_field(assets, "ensure_grayscale"),
            ),
            postprocess_config=PostprocessConfig(),
        )
    layer.bbox_crop = spec
    layer.crop_max_hw = max_hw
    cfg = getattr(assets, "confmap_config", None)
    if cfg is not None:
        from omegaconf import OmegaConf

        bb_vp = OmegaConf.select(
            cfg,
            "model_config.backbone_config.pretrained.prompt_vis_power",
            default=None,
        )
        if bb_vp is None:
            bb_vp = OmegaConf.select(
                cfg,
                "model_config.backbone_config.unet.prompt_vis_power",
                default=None,
            )
        pre_vp = OmegaConf.select(
            cfg, "data_config.preprocessing.prompt_vis_power", default=None
        )
        if bb_vp is not None and float(bb_vp) != 1.0:
            layer.prompt_vis_power = float(bb_vp)
        elif pre_vp is not None:
            layer.prompt_vis_power = float(pre_vp)
        else:
            layer.prompt_vis_power = float(
                getattr(layer.centered_instance_layer, "prompt_vis_power", 1.0) or 1.0
            )
        _attach_keypoint_crop_options(layer, cfg, detector)
    return layer


def _attach_keypoint_crop_options(layer: TopDownLayer, cfg: Any, detector: Any) -> None:
    """Oriented crops and spatial prompts of the crop model, if it uses them.

    Both read stage 1's keypoints, matched to the configured node names through
    the detector's skeleton (a node the detector does not predict is missing).
    """
    from dataclasses import replace

    from omegaconf import OmegaConf

    from sleap_nn.architectures.prompt_adapter import PromptSpec
    from sleap_nn.data.oriented_crop import OrientedCropSpec

    part_names = OmegaConf.select(
        cfg, "model_config.head_configs.centered_instance.confmaps.part_names"
    )
    part_names = list(part_names) if part_names is not None else None
    oriented = OrientedCropSpec.from_config(cfg)
    prompts = PromptSpec.from_preprocessing(
        OmegaConf.select(cfg, "data_config.preprocessing", default=None), part_names
    )
    # Honor prompt/fallback metadata recorded in export_metadata.json when stage 2
    # is an exported network (e.g. RefinedPeaks TRT/ONNX).
    stage2_layer = getattr(layer, "centered_instance_layer", None)
    stage2_model = getattr(getattr(stage2_layer, "backend", None), "model", None)
    meta_sym_pairs = getattr(stage2_model, "prompt_symmetrize_pairs", None)
    if prompts is not None and meta_sym_pairs is not None:
        prompts = replace(
            prompts, symmetrize_pairs=tuple((int(a), int(b)) for a, b in meta_sym_pairs)
        )
    meta_zero_fb = getattr(
        stage2_model, "oriented_crop_zero_target_prompt_on_fallback", None
    )
    if meta_zero_fb is not None:
        layer.zero_target_prompt_on_fallback = bool(meta_zero_fb)
    layer.oriented_crop = oriented
    layer.prompt_spec = prompts
    if oriented is None and prompts is None:
        return
    skeletons = getattr(detector, "skeletons", None) if detector is not None else None
    names = list(skeletons[0].node_names) if skeletons else None
    if names is None:
        # No keypoint detector: every crop falls back / is drawn without a prompt.
        effects = []
        if oriented is not None:
            effects.append("every crop uses the axis-aligned fallback")
        if prompts is not None:
            effects.append("every spatial prompt is empty")
        logger.warning(
            "Stage 1 predicts no keypoints (ground-truth boxes or a box detector "
            f"without keypoints), so {' and '.join(effects)}."
        )
        return
    if oriented is not None:
        idx = oriented.node_index(names, match_short_query=True)
        if (idx < 0).all():
            logger.warning(
                "The detector predicts none of the oriented-crop nodes "
                f"{list(oriented.nodes)}: every crop uses the axis-aligned fallback."
            )
        layer.oriented_point_idx = torch.as_tensor(idx)
    if prompts is not None:
        idx = prompts.node_index(names, match_short_query=True)
        if (idx < 0).all():
            logger.warning(
                f"The detector predicts none of the prompt nodes "
                f"{[list(a) for a in prompts.nodes]}: prompts will be empty."
            )
        layer.prompt_point_idx = torch.as_tensor(idx)
        if stage2_layer is not None:
            _attach_prompt_flip(stage2_layer, cfg, prompts)


def _attach_prompt_flip(stage2_layer: Any, cfg: Any, prompts: Any) -> None:
    """Flip-test: how the mirrored pass permutes the crop model's prompt channels.

    Left/right partners come from the symmetries of the skeleton the model was
    trained with, as in training's flip augmentation.
    """
    from omegaconf import OmegaConf

    from sleap_nn.inference.utils import get_skeleton_from_config

    skeleton_cfg = OmegaConf.select(cfg, "data_config.skeletons", default=None)
    if not skeleton_cfg:
        return
    symmetries = [
        tuple(node.name for node in symmetry)
        for skeleton in get_skeleton_from_config(skeleton_cfg)
        for symmetry in skeleton.symmetries
    ]
    index, unmatched = prompts.flip_channel_idx(symmetries)
    stage2_layer.prompt_flip_idx = torch.as_tensor(index)
    if unmatched and getattr(stage2_layer, "flip_test", False):
        logger.warning(
            f"flip_test: the mirror image of prompt_edges entries {list(unmatched)} "
            "is not one of the model's prompt_edges, so the mirrored pass only "
            "mirrors those channels, without swapping left and right."
        )


def _seed_from_boxes(
    layer: Any,
    assets: Any,
    model_types: List[str],
    device: str,
    boxes: str,
    box_score_threshold: float = 0.0,
) -> TopDownLayer:
    """Replace a top-down model's stage 1 with GT (``"gt"``) or given boxes.

    The ``sleap-nn predict --boxes`` route: the crop model runs on externally
    supplied boxes (COCO detection files, ``PredictedBoundingBox``es in the input
    ``.slp``) or on the GT boxes, instead of a centroid model or detector.
    """
    if boxes not in ("gt", "given"):
        raise ValueError(f"boxes must be 'gt' or 'given'; got {boxes!r}.")
    from sleap_nn.inference.layers.embedding import TopDownEmbeddingLayer

    if not isinstance(layer, TopDownLayer) or isinstance(layer, TopDownEmbeddingLayer):
        raise ValueError(
            "Seeding from boxes needs a top-down crop model (centered_instance, "
            "multi_class_topdown or centered_instance_segmentation); got model "
            f"types {model_types}."
        )
    stage_1 = [t for t in model_types if t == "centroid" or t in BBOX_MODEL_TYPES]
    if stage_1:
        raise ValueError(
            f"Seeding from {boxes!r} boxes replaces the top-down stage 1; pass only "
            f"the crop model, not the {'/'.join(stage_1)} model too."
        )
    return _attach_bbox_stage(
        layer,
        assets,
        device,
        box_source=boxes,
        box_score_threshold=box_score_threshold,
    )


def _maybe_gt_bbox_stage(layer: TopDownLayer, assets: Any, device: str):
    """Use GT boxes for a box-scaled crop model run alone (no stage-1 model)."""
    spec, _ = _crop_stage_knobs(assets)
    return _attach_bbox_stage(layer, assets, device) if spec is not None else layer


def _build_centroid_layer(
    centroid_model: Any,
    device: str,
    assets: Optional[Any] = None,
) -> CentroidLayer:
    """Wrap a ``CentroidCrop`` model in a ``CentroidLayer``."""
    return CentroidLayer(
        backend=TorchBackend(model=centroid_model.torch_model, device=device),
        output_stride=centroid_model.output_stride,
        max_instances=centroid_model.max_instances,
        max_stride=centroid_model.max_stride,
        anchor_ind=centroid_model.anchor_ind,
        # Carry the loaders' resolution (#586). Without these the layer re-infers
        # the method from `anchor_ind` alone, so a checkpoint trained with
        # `centroid_method: bbox_center` (or `geometric_median`) silently reverted
        # to `center_of_mass` here -- and `sio.Centroid.source`, which reads
        # `layer.centroid_method`, then recorded the wrong method too.
        centroid_method=getattr(centroid_model, "centroid_method", None),
        centroid_fallback=getattr(centroid_model, "centroid_fallback", None),
        use_gt_centroids=False,
        preprocess_config=PreprocessConfig(
            scale=centroid_model.input_scale,
            max_height=_pp_field(assets, "max_height"),
            max_width=_pp_field(assets, "max_width"),
            ensure_rgb=_pp_field(assets, "ensure_rgb"),
            ensure_grayscale=_pp_field(assets, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=centroid_model.peak_threshold,
            refinement=centroid_model.refinement or "none",
            integral_patch_size=centroid_model.integral_patch_size,
            max_instances=centroid_model.max_instances,
        ),
    )


_LEFT_TOKENS = frozenset({"left", "l"})
_RIGHT_TOKENS = frozenset({"right", "r"})


def _bilateral_side(name: str) -> Optional[str]:
    """``"left"`` / ``"right"`` if a node's leaf name marks a side, else ``None``.

    The leaf (the part after the last ``/``) is split into tokens on ``_``, ``-``,
    ``.``, whitespace and camelCase boundaries, and a side is a whole token:
    ``left``/``l`` or ``right``/``r`` (case-insensitive). So ``left_ear``,
    ``L_ear``, ``l-wing``, ``earL``, ``LeftEar`` and ``forepaw_r`` mark a side,
    while words that merely contain or end in those letters (``tail``,
    ``ear``, ``shoulder``, ``brightness``) do not.
    """
    leaf = str(name).rsplit("/", 1)[-1]
    tokens = []
    for part in re.split(r"[\s_\-.]+", leaf):
        if part:
            tokens.extend(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part))
    tokens = {t.lower() for t in tokens}
    is_left = bool(tokens & _LEFT_TOKENS)
    is_right = bool(tokens & _RIGHT_TOKENS)
    if is_left == is_right:
        return None
    return "left" if is_left else "right"


def _resolve_chirality_geometry_from_skeleton(
    skeleton: Any,
    part_names: Optional[List[Any]],
    cm_cfg: Any = None,
):
    """Resolve ``(flip_idx, ant_idx, post_idx, bilateral_pairs)`` for sign enforcement.

    ``part_names`` are the model's output channels, in order. The body axis and
    bilateral pairs come from the confmap head config ``cm_cfg`` when it sets
    ``chirality_anterior_node`` / ``chirality_posterior_node`` /
    ``chirality_bilateral_pairs`` (node names, unambiguous ``<prefix>/<leaf>``
    leaves, or indices into ``part_names``). Otherwise the axis falls back to a
    node named ``nose`` / ``tail_base`` (or an unambiguous ``*/nose`` /
    ``*/tail_base``), and the pairs to the skeleton symmetries whose two nodes
    carry left/right side tokens (:func:`_bilateral_side`), preferring pairs in
    the anterior node's ``<prefix>/`` namespace.

    ``flip_idx`` is the channel permutation the enforcement swaps with: built
    from the configured pairs when they resolve (as the model's
    view-factored ``chirality_flip_idx``), else from the skeleton symmetries.

    Raises:
        ValueError: If configured pairs overlap, or (without configured pairs)
            a node has two symmetry partners.
    """
    if not part_names:
        return None, None, None, None
    from sleap_nn.architectures.model import Model
    from sleap_nn.inference.ops.peaks import flip_idx_from_symmetries

    names = [n.name if hasattr(n, "name") else str(n) for n in part_names]
    n2i = {n: i for i, n in enumerate(names)}

    def _symmetry_flip_idx() -> Optional[torch.Tensor]:
        sym_pairs = []
        for symmetry in getattr(skeleton, "symmetries", None) or []:
            try:
                node_a, node_b = (
                    (node.name if hasattr(node, "name") else str(node))
                    for node in symmetry
                )
            except Exception:
                continue
            if node_a in n2i and node_b in n2i:
                sym_pairs.append((n2i[node_a], n2i[node_b]))
        if not sym_pairs:
            return None
        try:
            return flip_idx_from_symmetries(len(names), sym_pairs)
        except ValueError as e:
            raise ValueError(
                f"chirality_sign_enforce cannot use the skeleton symmetries: {e} "
                "Set chirality_bilateral_pairs ([left, right] node pairs) in the "
                "confmap head config, or turn chirality_sign_enforce off."
            ) from e

    def _cfg(key: str) -> Any:
        if cm_cfg is None:
            return None
        if hasattr(cm_cfg, "get"):
            try:
                return cm_cfg.get(key, None)
            except Exception:
                pass
        return getattr(cm_cfg, key, None)

    # Leaf name -> indices (the part after the first ``<prefix>/``), so a
    # configured or fallback leaf resolves when it is unambiguous.
    leaf_hits: Dict[str, List[int]] = {}
    for i, n in enumerate(names):
        if "/" in n:
            leaf_hits.setdefault(n.split("/", 1)[1], []).append(i)

    def _lookup_name(key: str) -> Optional[int]:
        if key in n2i:
            return n2i[key]
        hits = leaf_hits.get(key)
        if hits and len(hits) == 1:
            return hits[0]
        if "/" in key and key.split("/", 1)[1] in n2i:
            return n2i[key.split("/", 1)[1]]
        return None

    def _lookup_ref(ref: Any, what: str) -> Optional[int]:
        """Resolve a configured node reference (name or index) or ``None``."""
        if isinstance(ref, bool):
            logger.warning(f"Ignoring {what}={ref!r}: expected a node name or index.")
            return None
        if isinstance(ref, int):
            if 0 <= ref < len(names):
                return int(ref)
            logger.warning(
                f"Ignoring {what}={ref}: out of range for {len(names)} nodes."
            )
            return None
        idx = _lookup_name(str(ref))
        if idx is None:
            logger.warning(f"Ignoring {what}={ref!r}: no such node.")
        return idx

    def _resolve_axis_node(key: str, fallback_leaf: str) -> Optional[int]:
        configured = _cfg(key)
        if configured is not None:
            idx = _lookup_ref(configured, key)
            if idx is not None:
                return idx
        return _lookup_name(fallback_leaf)

    ant_idx = _resolve_axis_node("chirality_anterior_node", "nose")
    post_idx = _resolve_axis_node("chirality_posterior_node", "tail_base")

    pairs = None
    raw_pairs = _cfg("chirality_bilateral_pairs")
    if raw_pairs:
        resolved = []
        for p in raw_pairs:
            if p is None or len(p) != 2:
                continue
            a = _lookup_ref(p[0], "chirality_bilateral_pairs entry")
            b = _lookup_ref(p[1], "chirality_bilateral_pairs entry")
            if a is not None and b is not None and a != b:
                resolved.append((a, b))
        if resolved:
            pairs = resolved
            perm = Model._build_chirality_flip_idx(names, pairs)
            return torch.as_tensor(perm, dtype=torch.long), ant_idx, post_idx, pairs
        return None, ant_idx, post_idx, None
    flip_idx = _symmetry_flip_idx()
    if flip_idx is not None:
        fi = flip_idx.tolist()
        all_pairs = []
        for i, j in enumerate(fi):
            if j <= i:
                continue
            si, sj = _bilateral_side(names[i]), _bilateral_side(names[j])
            if si == "left" and sj == "right":
                all_pairs.append((i, j))
            elif si == "right" and sj == "left":
                all_pairs.append((j, i))
        # In a merged (``<prefix>/<node>``) skeleton prefer the pairs in the
        # anterior node's namespace, so the axis and the pairs describe one body.
        ns_pairs = []
        if ant_idx is not None and "/" in names[ant_idx]:
            prefix = names[ant_idx].split("/", 1)[0] + "/"
            ns_pairs = [
                (a, b)
                for a, b in all_pairs
                if names[a].startswith(prefix) and names[b].startswith(prefix)
            ]
        pairs = ns_pairs or all_pairs or None
    return flip_idx, ant_idx, post_idx, pairs


def _resolve_chirality_geometry(assets: Any, part_names: Optional[List[Any]]):
    """Resolve ``(flip_idx, ant_idx, post_idx, bilateral_pairs)`` from loaded assets."""
    if assets is None or not part_names:
        return None, None, None, None
    skel = assets.skeletons[0] if getattr(assets, "skeletons", None) else None
    cfg = getattr(assets, "confmap_config", None)
    cm_cfg = None
    if cfg is not None:
        try:
            cm_cfg = cfg.model_config.head_configs.centered_instance.confmaps
        except Exception:
            cm_cfg = None
    return _resolve_chirality_geometry_from_skeleton(skel, part_names, cm_cfg=cm_cfg)


def _attach_chirality_geometry_from_skeleton(
    layer: Any,
    skeleton: Any,
    cm_cfg: Any = None,
    channel_names: Optional[List[str]] = None,
) -> None:
    """Set the chirality sign-enforcement geometry source of a CenteredInstanceLayer.

    ``channel_names`` are the layer's output channels in order (the confmap
    ``part_names``, which integer ``cm_cfg`` references index); when omitted,
    the skeleton's node order is used. The geometry is resolved lazily, by
    :meth:`CenteredInstanceLayer.ensure_chirality_geometry`, only once
    ``chirality_sign_enforce`` is ``"positive"`` / ``"negative"``.
    """
    target = getattr(layer, "centered_instance_layer", None) or layer
    if not isinstance(target, CenteredInstanceLayer) or skeleton is None:
        return
    names = list(channel_names or getattr(skeleton, "node_names", None) or [])
    if not names:
        return
    target.chirality_geometry_fn = functools.partial(
        _resolve_chirality_geometry_from_skeleton, skeleton, names, cm_cfg=cm_cfg
    )
    if target.postprocess_config.chirality_sign_enforce in ("positive", "negative"):
        target.ensure_chirality_geometry()


def _load_export_chirality_cfg(
    export_dir: Path,
    model_type: Optional[str],
    node_filter: Any = None,
    strip_prefix: Any = None,
) -> Tuple[Any, Optional[List[str]]]:
    """The confmap head config and output channel names of a pose export.

    Reads ``model_config.head_configs.centered_instance.confmaps`` from the
    ``training_config`` written next to the graph, so a model's configured
    ``chirality_anterior_node`` / ``chirality_posterior_node`` /
    ``chirality_bilateral_pairs`` drive sign enforcement for exports as they do
    for checkpoints. With a node filter, the chirality references are rewritten
    for the kept (and renamed) channels.

    Returns:
        ``(cm_cfg, channel_names)``, or ``(None, None)`` when unavailable.
    """
    if model_type not in ("centered_instance", "topdown"):
        return None, None
    export_dir = Path(export_dir)
    candidates = (
        ["training_config_centered_instance.yaml", "training_config.yaml"]
        if model_type == "topdown"
        else ["training_config.yaml"]
    )
    cfg_path = next(
        (export_dir / c for c in candidates if (export_dir / c).exists()), None
    )
    if cfg_path is None:
        return None, None
    try:
        from omegaconf import OmegaConf

        from sleap_nn.config.utils import load_saved_config

        cfg = load_saved_config(cfg_path)
        cm_cfg = OmegaConf.select(
            cfg, "model_config.head_configs.centered_instance.confmaps", default=None
        )
    except (KeyError, AttributeError, TypeError, ValueError, OSError) as e:
        logger.warning(f"Could not read chirality config from {cfg_path}: {e}")
        return None, None
    if cm_cfg is None:
        return None, None
    part_names = cm_cfg.get("part_names", None)
    channel_names = [str(n) for n in part_names] if part_names else None
    if node_filter is not None:
        from sleap_nn.inference.node_filter import (
            exported_channel_skeleton,
            output_names,
            remap_chirality_head_config,
            resolve_node_filter,
        )

        try:
            _, channels = exported_channel_skeleton(export_dir, model_type)
            idx = resolve_node_filter(channels, node_filter)
            keep = [channels[i] for i in idx]
            out_names = list(output_names(keep, node_filter, strip_prefix))
            remap_chirality_head_config(
                cm_cfg, channels, dict(zip(keep, out_names)), strict_view_factored=False
            )
        except ValueError as e:
            logger.warning(f"Could not remap chirality config for the node filter: {e}")
            return None, None
        channel_names = out_names
    return cm_cfg, channel_names


def _build_centered_instance_layer(
    instance_model: Any, device: str, assets: Any = None
) -> CenteredInstanceLayer:
    """Wrap a ``FindInstancePeaks`` model in a ``CenteredInstanceLayer``."""
    is_refined_peaks = bool(
        getattr(instance_model.torch_model, "is_refined_peaks", False)
    )
    if is_refined_peaks and getattr(instance_model, "flip_test", False):
        raise ValueError(
            "flip_test=True is not supported for refined-peaks exports "
            "(--peak-refinement window_soft_argmax), which refine peaks in-graph. "
            "Use a checkpoint or --network-only export for flip_test."
        )
    part_names = None
    if assets is not None and getattr(assets, "confmap_config", None) is not None:
        try:
            part_names = list(
                assets.confmap_config.model_config.head_configs.centered_instance.confmaps.part_names
            )
        except Exception:
            part_names = None
    if part_names is None and assets is not None and getattr(assets, "skeletons", None):
        part_names = list(assets.skeletons[0].node_names)
    layer = CenteredInstanceLayer(
        backend=TorchBackend(model=instance_model.torch_model, device=device),
        output_stride=instance_model.output_stride,
        # Refined-peaks exports apply input_scale resize and stride padding inside
        # the graph, so the host layer passes raw crops straight through.
        max_stride=1 if is_refined_peaks else instance_model.max_stride,
        flip_test=getattr(instance_model, "flip_test", False),
        flip_idx=getattr(instance_model, "flip_idx", None),
        preprocess_config=PreprocessConfig(
            scale=1.0 if is_refined_peaks else instance_model.input_scale
        ),
        postprocess_config=PostprocessConfig(
            peak_threshold=instance_model.peak_threshold,
            refinement=instance_model.refinement or "none",
            integral_patch_size=instance_model.integral_patch_size,
            dark_blur_sigma=getattr(instance_model, "dark_blur_sigma", 1.0),
            return_confmaps=getattr(instance_model, "return_confmaps", False),
        ),
    )
    if assets is not None and part_names:
        # Sign-enforcement geometry is resolved only once enforcement is on, so
        # the default ("none") never touches the skeleton symmetries.
        layer.chirality_geometry_fn = functools.partial(
            _resolve_chirality_geometry, assets, list(part_names)
        )
    return layer


def _build_centroid_layer_gt_only(assets: Any, backend: Any) -> CentroidLayer:
    """Build a ``CentroidLayer`` that reads centroids from GT (no model forward).

    Populates the sizematcher fields (``max_height`` / ``max_width`` /
    ``ensure_rgb`` / ``ensure_grayscale``) from the resolved preprocess config so
    the centered-instance-only (GT-centroid) path sizematches each frame the same
    way the model path does. Dropping them diverged from legacy whenever the
    centered-instance config set max_height/max_width (#582). ``scale`` stays 1.0:
    the GT path only re-applies max_height/max_width (not input_scale), and the
    centered-instance layer applies its own input_scale to the crops.
    """
    centroid_model = assets.inference_model.centroid_crop
    return CentroidLayer(
        backend=backend,
        output_stride=1,
        max_instances=None,
        max_stride=1,
        anchor_ind=getattr(centroid_model, "anchor_ind", None),
        # As in `_build_centroid_layer`: keep the loaders' resolved method. This
        # path derives centroids from GT instances, so the method is what
        # actually computes them -- dropping it silently changed the crop centers.
        centroid_method=getattr(centroid_model, "centroid_method", None),
        centroid_fallback=getattr(centroid_model, "centroid_fallback", None),
        use_gt_centroids=True,
        preprocess_config=PreprocessConfig(
            scale=1.0,
            max_height=_pp_field(assets, "max_height"),
            max_width=_pp_field(assets, "max_width"),
            ensure_rgb=_pp_field(assets, "ensure_rgb"),
            ensure_grayscale=_pp_field(assets, "ensure_grayscale"),
        ),
        postprocess_config=PostprocessConfig(),
    )


def _build_centered_instance_multiclass_layer(
    instance_model: Any,
    device: str,
    class_names: Optional[List[str]] = None,
    class_output: str = "track",
) -> CenteredInstanceMultiClassLayer:
    """Wrap a ``TopDownMultiClassFindInstancePeaks`` model in a layer."""
    return CenteredInstanceMultiClassLayer(
        backend=TorchBackend(model=instance_model.torch_model, device=device),
        output_stride=instance_model.output_stride,
        max_stride=instance_model.max_stride,
        class_names=class_names,
        class_output=class_output,
        preprocess_config=PreprocessConfig(scale=instance_model.input_scale),
        postprocess_config=PostprocessConfig(
            peak_threshold=instance_model.peak_threshold,
            refinement=instance_model.refinement or "none",
            integral_patch_size=instance_model.integral_patch_size,
            dark_blur_sigma=getattr(instance_model, "dark_blur_sigma", 1.0),
            return_confmaps=getattr(instance_model, "return_confmaps", False),
        ),
    )


def _build_topdown_layer(predictor: Any, device: str) -> TopDownLayer:
    """Compose ``CentroidLayer`` + ``CenteredInstanceLayer`` into a ``TopDownLayer``."""
    inf = predictor.inference_model
    centroid_layer = _build_centroid_layer(inf.centroid_crop, device, assets=predictor)
    inst_layer = _build_centered_instance_layer(
        inf.instance_peaks, device, assets=predictor
    )
    crop_h, crop_w = inf.centroid_crop.crop_hw
    return TopDownLayer(
        centroid_layer=centroid_layer,
        centered_instance_layer=inst_layer,
        crop_size=(crop_h, crop_w),
    )


def _build_topdown_multiclass_layer(
    predictor: Any, device: str
) -> TopDownMultiClassLayer:
    """Compose centroid + multi-class centered-instance into a multiclass topdown."""
    inf = predictor.inference_model
    centroid_layer = _build_centroid_layer(inf.centroid_crop, device, assets=predictor)
    inst_layer = _build_centered_instance_multiclass_layer(
        inf.instance_peaks,
        device,
        class_names=_multiclass_class_names(predictor, "multi_class_topdown"),
        class_output=_multiclass_class_output(predictor, "multi_class_topdown"),
    )
    crop_h, crop_w = inf.centroid_crop.crop_hw
    return TopDownMultiClassLayer(
        centroid_layer=centroid_layer,
        centered_instance_layer=inst_layer,
        crop_size=(crop_h, crop_w),
    )


def _build_centered_instance_mask_layer(
    mask_model: Any, device: str
) -> CenteredInstanceMaskLayer:
    """Wrap a ``CenteredInstanceMaskInferenceModel`` in a mask layer (stage 2)."""
    return CenteredInstanceMaskLayer(
        backend=TorchBackend(model=mask_model.torch_model, device=device),
        output_stride=mask_model.output_stride,
        max_stride=mask_model.max_stride,
        fg_threshold=getattr(mask_model, "fg_threshold", 0.5),
        preprocess_config=PreprocessConfig(scale=mask_model.input_scale),
        postprocess_config=PostprocessConfig(),
    )


def _build_topdown_segmentation_layer(
    predictor: Any, device: str
) -> TopDownSegmentationLayer:
    """Compose centroid + per-crop-mask stages into a ``TopDownSegmentationLayer``."""
    inf = predictor.inference_model
    centroid_model = inf.centroid_crop
    mask_model = inf.instance_peaks
    # GT-centroid fallback (seg dir only, no centroid model): the CentroidCrop was
    # built with ``use_gt_centroids=True`` and carries no torch_model, so build a
    # GT-only centroid layer (mirrors the centered-instance-only branch below).
    if getattr(centroid_model, "use_gt_centroids", False):
        mask_layer = _build_centered_instance_mask_layer(mask_model, device)
        centroid_layer = _build_centroid_layer_gt_only(predictor, mask_layer.backend)
    else:
        centroid_layer = _build_centroid_layer(centroid_model, device, assets=predictor)
        mask_layer = _build_centered_instance_mask_layer(mask_model, device)
    crop_h, crop_w = centroid_model.crop_hw
    return TopDownSegmentationLayer(
        centroid_layer=centroid_layer,
        centered_instance_layer=mask_layer,
        crop_size=(crop_h, crop_w),
        mask_output=getattr(mask_model, "mask_output", "mask"),
        polygon_epsilon=getattr(mask_model, "polygon_epsilon", 0.01),
    )


def _build_embedding_layer_from_model(emb_model: Any, device: str) -> EmbeddingLayer:
    """Wrap an ``EmbeddingInferenceModel`` holder in an ``EmbeddingLayer``."""
    module = emb_model.torch_model
    input_channels = 3 if getattr(emb_model, "ensure_rgb", False) else 1
    return EmbeddingLayer(
        backend=TorchBackend(model=module.model, device=device),
        embedding_module=module,
        embedding_dim=emb_model.embedding_dim,
        output_stride=emb_model.output_stride,
        max_stride=emb_model.max_stride,
        input_channels=input_channels,
        preprocess_config=PreprocessConfig(scale=emb_model.input_scale),
        postprocess_config=PostprocessConfig(),
    )


def _build_embedding_layer(predictor: Any, device: str) -> EmbeddingLayer:
    """Wrap the single-stage ``EmbeddingInferenceModel`` in an ``EmbeddingLayer``."""
    return _build_embedding_layer_from_model(predictor.inference_model, device)


def _build_topdown_embedding_layer(
    predictor: Any, device: str
) -> TopDownEmbeddingLayer:
    """Compose centroid + per-crop-embedding stages into a ``TopDownEmbeddingLayer``.

    Mirrors :func:`_build_topdown_segmentation_layer`: stage 2 is the appearance
    embedder built from the ``EmbeddingInferenceModel`` carried on
    ``inference_model.instance_peaks``; stage 1 is either a real centroid model or
    the GT-centroid fallback (reusing the stage-2 backend, no separate model).
    """
    inf = predictor.inference_model
    centroid_model = inf.centroid_crop
    emb_model = inf.instance_peaks
    emb_layer = _build_embedding_layer_from_model(emb_model, device)
    if getattr(centroid_model, "use_gt_centroids", False):
        centroid_layer = _build_centroid_layer_gt_only(predictor, emb_layer.backend)
    else:
        centroid_layer = _build_centroid_layer(centroid_model, device, assets=predictor)
    crop_h, crop_w = centroid_model.crop_hw
    # The crops must come from the frame sized the way the EMBEDDER was trained
    # (`EmbeddingDataset` size-matches to its own saved max_height/max_width, as
    # `embed_labels` does), not to the centroid model's target, which the shared
    # preprocess config carries when a centroid model is loaded.
    from omegaconf import OmegaConf

    emb_cfg = getattr(predictor, "confmap_config", None)
    max_hw = (
        (
            OmegaConf.select(emb_cfg, "data_config.preprocessing.max_height"),
            OmegaConf.select(emb_cfg, "data_config.preprocessing.max_width"),
        )
        if emb_cfg is not None
        else None
    )
    return TopDownEmbeddingLayer(
        centroid_layer=centroid_layer,
        centered_instance_layer=emb_layer,
        crop_size=(crop_h, crop_w),
        max_hw=max_hw,
    )


def _select_layer(assets: Any, model_types: List[str], device: str):
    """Dispatch on detected model types and build the appropriate layer composition."""
    if "single_instance" in model_types:
        inner = _build_single_instance_layer(assets, device)
        tiling = _resolve_tiling_cfg(assets)
        if tiling is not None and tiling.enabled:
            # Geometry is frozen at train time; re-assert it against the loaded
            # backbone before wrapping in a tiled layer.
            check_tiling_parity(assets.confmap_config)
            return _build_tiled_layer(inner, tiling, device=device)
        return inner
    if "bottomup" in model_types:
        return _build_bottomup_layer(assets, device)
    if "multi_class_bottomup" in model_types:
        return _build_bottomup_multiclass_layer(assets, device)
    if "bottomup_segmentation" in model_types:
        inner = _build_bottomup_segmentation_layer(assets, device)
        tiling = _resolve_tiling_cfg(assets)
        if tiling is not None and tiling.enabled:
            # Geometry is frozen at train time; re-assert it against the loaded
            # backbone before wrapping in a tiled layer.
            check_tiling_parity(_tiling_source_cfg(assets))
            return _build_tiled_segmentation_layer(inner, tiling)
        return inner
    if "semantic_segmentation" in model_types:
        inner = _build_semantic_segmentation_layer(assets, device)
        tiling = _resolve_tiling_cfg(assets)
        if tiling is not None and tiling.enabled:
            # Geometry is frozen at train time; re-assert it against the loaded
            # backbone before wrapping in a tiled layer.
            check_tiling_parity(_tiling_source_cfg(assets))
            return _build_tiled_semantic_segmentation_layer(inner, tiling)
        return inner
    if set(BBOX_MODEL_TYPES) & set(model_types):
        if getattr(assets, "detector_assets", None) is None:
            return _build_bbox_layer(assets, device)
        # Detector-seeded top-down: build stage 2 exactly as for its GT-centroid
        # fallback, then put the detector in front of it.
        stage_2_types = [
            t for t in model_types if t != "centroid" and t not in BBOX_MODEL_TYPES
        ]
        layer = _select_layer(assets, stage_2_types, device)
        return _attach_bbox_stage(layer, assets, device)
    # Appearance-embedding (re-ID). Checked BEFORE the centroid / centered_instance
    # / topdown family so a centroid + embedding pair isn't swallowed by the
    # centroid-only branch.
    #   - centroid + embedding -> composed centroid -> crop -> embed (the inference
    #     model is a TopDownInferenceModel carrying .centroid_crop + .instance_peaks).
    #   - embedding alone -> single-stage mask-driven EmbeddingLayer.
    if "embedding" in model_types:
        if getattr(assets.inference_model, "centroid_crop", None) is not None:
            return _build_topdown_embedding_layer(assets, device)
        return _build_embedding_layer(assets, device)
    # Top-down (crop-centered) segmentation: a centroid + centered_instance_segmentation
    # pair, OR a seg dir alone (GT-centroid fallback). Checked BEFORE the bare
    # ``has_centroid`` branch so a centroid+seg pair isn't routed to centroid-only.
    if "centered_instance_segmentation" in model_types:
        return _build_topdown_segmentation_layer(assets, device)
    has_centroid = "centroid" in model_types
    has_centered = "centered_instance" in model_types
    has_multi_centered = "multi_class_topdown" in model_types
    if has_centroid and has_centered:
        return _build_topdown_layer(assets, device)
    if has_centroid and has_multi_centered:
        return _build_topdown_multiclass_layer(assets, device)
    if has_centroid:
        return _build_centroid_layer(
            assets.inference_model.centroid_crop,
            device,
            assets=assets,
        )
    if has_centered:
        inst_layer = _build_centered_instance_layer(
            assets.inference_model.instance_peaks, device, assets=assets
        )
        centroid_layer = _build_centroid_layer_gt_only(assets, inst_layer.backend)
        crop_h, crop_w = assets.inference_model.centroid_crop.crop_hw
        layer = TopDownLayer(
            centroid_layer=centroid_layer,
            centered_instance_layer=inst_layer,
            crop_size=(crop_h, crop_w),
        )
        return _maybe_gt_bbox_stage(layer, assets, device)
    if has_multi_centered:
        # GT-centroid fallback for a solo multi_class_topdown model (no paired
        # centroid model) -- mirrors the has_centered branch above. Without
        # this, `sleap-nn train`'s automatic post-training eval step (which
        # always calls predict_new on the just-trained run dir alone) crashes
        # every standalone multiclass/ID topdown training run.
        inst_layer = _build_centered_instance_multiclass_layer(
            assets.inference_model.instance_peaks,
            device,
            class_names=_multiclass_class_names(assets, "multi_class_topdown"),
            # `class_output` must be forwarded here too, not just on the paired
            # centroid+topdown build below: without it the layer kept the "track"
            # default and `_multiclass_identities()` returned None, so a solo
            # `multi_class_topdown` run emitted no `sio.Identity` at all -- and this
            # is exactly the branch `sleap-nn train`'s post-training eval takes
            # (predict on the run dir alone).
            class_output=_multiclass_class_output(assets, "multi_class_topdown"),
        )
        centroid_layer = _build_centroid_layer_gt_only(assets, inst_layer.backend)
        crop_h, crop_w = assets.inference_model.centroid_crop.crop_hw
        layer = TopDownMultiClassLayer(
            centroid_layer=centroid_layer,
            centered_instance_layer=inst_layer,
            crop_size=(crop_h, crop_w),
        )
        return _maybe_gt_bbox_stage(layer, assets, device)
    raise ValueError(
        f"Unsupported model_paths combination: detected types {model_types}. "
        f"Predictor.from_model_paths supports: single_instance, "
        f"bottomup, multi_class_bottomup, top-down (centroid + centered_instance), "
        f"top-down multiclass (centroid + multi_class_topdown), centroid-only, "
        f"centered-instance-only, or multi_class_topdown-only (the latter two "
        f"require a .slp source for GT centroids)."
    )


# ─────────────────────────────────────────────────────────────────────────
# Export helpers
# ─────────────────────────────────────────────────────────────────────────


def _skeleton_from_export(export_dir: Path, metadata: "ExportMetadata") -> Any:
    """Best-effort skeleton from an export directory."""
    import sleap_io as sio

    training_cfg_path = export_dir / "training_config.yaml"
    if training_cfg_path.exists():
        try:
            from sleap_nn.config.utils import load_saved_config
            from sleap_nn.inference.utils import get_skeleton_from_config

            cfg = load_saved_config(training_cfg_path)
            skels = get_skeleton_from_config(cfg.data_config.skeletons)
            if skels:
                return skels[0]
        except (KeyError, AttributeError, TypeError, ValueError, FileNotFoundError):
            pass
    if metadata.node_names:
        return sio.Skeleton(nodes=[sio.Node(name=n) for n in metadata.node_names])
    return None


def _runs_on_cuda(device: Any) -> bool:
    """Whether ``device`` resolves to CUDA (``"auto"``: when CUDA is available)."""
    if device is None or str(device) == "auto":
        return torch.cuda.is_available()
    return _is_cuda(device)


def _resolve_export_runtime(
    export_dir: Path, runtime: str, device: Any = None
) -> tuple[str, Path]:
    """Pick the runtime + model file for an export directory.

    ``"auto"`` prefers ``model.trt``, except off CUDA (``device`` given and not a
    CUDA device), where a TensorRT engine cannot run: there it takes
    ``model.onnx``, and a directory with only an engine is refused.
    """
    onnx_path = export_dir / "model.onnx"
    trt_path = export_dir / "model.trt"

    if runtime == "auto":
        on_cuda = device is None or _runs_on_cuda(device)
        if trt_path.exists() and on_cuda:
            return "tensorrt", trt_path
        if onnx_path.exists():
            return "onnx", onnx_path
        if trt_path.exists():
            raise ValueError(
                f"{export_dir} holds only a TensorRT engine (model.trt), which runs "
                f"on CUDA only, and the device is {str(device)!r}. Run on a CUDA "
                "device, or export the ONNX graph too (`sleap-nn export --format "
                "both`)."
            )
        raise FileNotFoundError(
            f"No model file found in {export_dir}. Expected model.onnx or model.trt."
        )
    if runtime == "onnx":
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        return "onnx", onnx_path
    if runtime == "tensorrt":
        if not trt_path.exists():
            raise FileNotFoundError(f"TensorRT model not found: {trt_path}")
        return "tensorrt", trt_path
    raise ValueError(
        f"Unknown runtime: {runtime!r}. Expected 'auto', 'onnx', or 'tensorrt'."
    )


def _refuse_network_only_export_dir(export_dir: Path, metadata_path: Path) -> None:
    """Refuse a ``--network-only`` crop export given as an export directory.

    Its graph returns raw confidence maps; the crops before it and the peak
    finding after it are the checkpoint pipeline's, which runs it from model
    paths. Box detector exports (network-only by construction) are decoded on the
    host by the export-directory route and stay accepted there.
    """
    from sleap_nn.inference.exported_network import _NETWORK_ONLY_TYPES

    try:
        meta = json.loads(metadata_path.read_text())
    except (OSError, ValueError):
        return
    if meta.get("network_only") and meta.get("model_type") not in _NETWORK_ONLY_TYPES:
        raise ValueError(
            f"{export_dir} is a network-only export (`sleap-nn export "
            "--network-only`): its graph returns raw confidence maps and stands in "
            "for its checkpoint. Pass it as a model path instead of an export "
            "directory: `Predictor.from_model_paths([...])`, "
            "`predict(model_paths=[...])`, or `sleap-nn predict -m`."
        )


def _resolve_chirality_prior(
    chirality_prior: Optional[str] = None,
    chirality_view: Optional[str] = None,
    *,
    default: Optional[str] = "auto",
) -> Optional[str]:
    """Resolve ``chirality_prior`` and its CLI alias ``chirality_view``."""
    p = chirality_prior.lower() if isinstance(chirality_prior, str) else chirality_prior
    v = chirality_view.lower() if isinstance(chirality_view, str) else chirality_view
    if p is not None and v is not None and p != v:
        raise ValueError(
            f"Conflicting chirality_prior={chirality_prior!r} and "
            f"chirality_view={chirality_view!r}; pass only one."
        )
    resolved = p if p is not None else (v if v is not None else default)
    if resolved is not None and resolved not in ("auto", "positive", "negative"):
        raise ValueError(
            "chirality_prior / chirality_view must be 'auto', 'positive', or "
            f"'negative'; got {resolved!r}."
        )
    return resolved


def _normalize_probpose_save_metadata(
    value: Optional[Union[bool, str]],
) -> Optional[str]:
    """Normalize ``probpose_save_metadata`` (bool or 'none'/'eoks'/'all')."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "all" if value else "none"
    val = str(value).lower()
    if val not in ("none", "eoks", "all"):
        raise ValueError(
            "probpose_save_metadata must be 'none', 'eoks', 'all', or bool; "
            f"got {value!r}."
        )
    return val


def _check_pose_only_options(
    layer: Any,
    *,
    probpose_threshold: Optional[float] = None,
    probpose_vis_threshold: Optional[float] = None,
    probpose_drop_occluded: Optional[bool] = None,
    probpose_score_mode: Optional[str] = None,
    probpose_save_metadata: Optional[str] = None,
    chirality_sign_enforce: Optional[str] = None,
) -> None:
    """Warn about ProbPose / sign-enforcement options no layer of ``layer`` uses.

    With sign enforcement on, also resolves the centered-instance layer's
    chirality geometry now, so an unusable skeleton fails before any frame.
    """
    sign_on = chirality_sign_enforce in ("positive", "negative")
    probpose_set = (
        bool(probpose_threshold)
        or probpose_vis_threshold is not None
        or bool(probpose_drop_occluded)
        or probpose_score_mode not in (None, "peak")
        or probpose_save_metadata not in (None, "none")
    )
    target = (
        getattr(layer, "centered_instance_layer", None)
        or getattr(layer, "inner", None)
        or layer
    )
    if isinstance(target, CenteredInstanceLayer):
        if sign_on:
            target.ensure_chirality_geometry()
        return
    if sign_on:
        logger.warning(
            f"chirality_sign_enforce={chirality_sign_enforce!r} is set but no layer "
            "of this model supports it (top-down centered-instance models only); "
            "it is ignored."
        )
    if probpose_set:
        logger.warning(
            "ProbPose options are set but no layer of this model supports them "
            "(top-down centered-instance models only); they are ignored."
        )


def _apply_postprocess_knobs(
    layer: Any,
    *,
    bbox_vis_beta: Optional[float] = None,
    probpose_threshold: Optional[float] = None,
    probpose_vis_threshold: Optional[float] = None,
    probpose_drop_occluded: Optional[bool] = None,
    probpose_score_mode: Optional[str] = None,
    probpose_save_metadata: Optional[Union[bool, str]] = None,
    chirality_prior: Optional[str] = None,
    chirality_sign_enforce: Optional[str] = None,
    pose_nms_oks_threshold: Optional[float] = None,
    pose_nms_box_iou: Optional[float] = None,
    return_features: Optional[bool] = None,
) -> None:
    """Apply postprocess inference knobs onto a constructed layer composition."""
    if bbox_vis_beta is not None and float(bbox_vis_beta) < 0.0:
        raise ValueError(f"bbox_vis_beta must be >= 0, got {bbox_vis_beta!r}.")

    def _update_target(target: Any, overrides: dict) -> None:
        if not overrides or not hasattr(target, "postprocess_config"):
            return
        cfg = target.postprocess_config
        filtered = {k: v for k, v in overrides.items() if hasattr(cfg, k)}
        if filtered:
            target.postprocess_config = attrs.evolve(cfg, **filtered)

    bbox_overrides: dict = {}
    if bbox_vis_beta is not None:
        bbox_overrides["bbox_vis_beta"] = float(bbox_vis_beta)
    if return_features is not None:
        bbox_overrides["return_features"] = bool(return_features)

    pose_overrides: dict = {}
    if probpose_threshold is not None:
        pose_overrides["probpose_threshold"] = float(probpose_threshold)
    if probpose_vis_threshold is not None:
        pose_overrides["probpose_vis_threshold"] = float(probpose_vis_threshold)
    if probpose_drop_occluded is not None:
        pose_overrides["probpose_drop_occluded"] = bool(probpose_drop_occluded)
    if probpose_score_mode is not None:
        pose_overrides["probpose_score_mode"] = str(probpose_score_mode).lower()
    norm_meta = _normalize_probpose_save_metadata(probpose_save_metadata)
    if norm_meta is not None:
        pose_overrides["probpose_save_metadata"] = norm_meta
    if chirality_prior is not None:
        pose_overrides["chirality_prior"] = chirality_prior
    if chirality_sign_enforce is not None:
        pose_overrides["chirality_sign_enforce"] = str(chirality_sign_enforce).lower()
    if pose_nms_oks_threshold is not None:
        pose_overrides["pose_nms_oks_threshold"] = float(pose_nms_oks_threshold)
    if pose_nms_box_iou is not None:
        pose_overrides["pose_nms_box_iou"] = float(pose_nms_box_iou)

    if isinstance(layer, TopDownLayer):
        if isinstance(layer.centroid_layer, BBoxLayer):
            _update_target(layer.centroid_layer, bbox_overrides)
        _update_target(layer.centered_instance_layer, pose_overrides)
        if chirality_prior is not None and isinstance(
            layer.centered_instance_layer, CenteredInstanceLayer
        ):
            layer.chirality_prior = chirality_prior
    else:
        target = getattr(layer, "inner", layer)
        if isinstance(target, BBoxLayer):
            _update_target(target, bbox_overrides)
        elif hasattr(target, "postprocess_config"):
            _update_target(target, {**bbox_overrides, **pose_overrides})
    _check_pose_only_options(
        layer,
        **{
            k: pose_overrides.get(k)
            for k in (
                "probpose_threshold",
                "probpose_vis_threshold",
                "probpose_drop_occluded",
                "probpose_score_mode",
                "probpose_save_metadata",
                "chirality_sign_enforce",
            )
        },
    )


def _build_export_backend(runtime: str, model_path: Path, device: str):
    """Construct the right ``ModelBackend`` for an exported model file."""
    if runtime == "onnx":
        from sleap_nn.inference.layers.backends import ONNXBackend

        return ONNXBackend(model_path=str(model_path), device=device)
    if runtime == "tensorrt":
        from sleap_nn.inference.layers.backends import TensorRTBackend

        return TensorRTBackend(engine_path=str(model_path), device=device)
    raise ValueError(f"Unknown runtime: {runtime!r}")


def _select_export_layer(
    metadata: Any,
    backend: Any,
    return_confmaps: bool,
    max_instances: Optional[int] = None,
    min_instance_peaks: float = 0,
    min_line_scores: float = 0.25,
    peak_conf_threshold: Optional[float] = None,
    export_dir: Optional[Path] = None,
    bbox_nms_iou: Optional[float] = None,
    runtime: str = "auto",
    device: str = "auto",
    bbox_vis_beta: Optional[float] = None,
    probpose_threshold: Optional[float] = None,
    probpose_vis_threshold: Optional[float] = None,
    probpose_drop_occluded: Optional[bool] = None,
    probpose_score_mode: Optional[str] = None,
    probpose_save_metadata: Optional[Union[bool, str]] = None,
    chirality_prior: Optional[str] = None,
    chirality_sign_enforce: Optional[str] = None,
    pose_nms_oks_threshold: Optional[float] = None,
    pose_nms_box_iou: Optional[float] = None,
    return_features: bool = False,
):
    """Dispatch on ``metadata.model_type`` to build the right export adapter."""
    from sleap_nn.inference.layers.exported import (
        ExportedBottomUpLayer,
        ExportedBottomUpMultiClassLayer,
        ExportedCenteredInstanceLayer,
        ExportedCentroidLayer,
        ExportedSingleInstanceLayer,
        ExportedTopDownLayer,
        ExportedTopDownMultiClassLayer,
        _positive_int,
    )

    model_type = metadata.model_type
    # Prefer the graph's actual input channel count over export_metadata.json
    # (older metadata defaulted missing `input_channels` to 1).
    input_channels = _positive_int(
        getattr(backend, "input_channels", None)
    ) or _positive_int(getattr(metadata, "input_channels", None))

    if model_type == "single_instance":
        return ExportedSingleInstanceLayer(
            backend=backend,
            return_confmaps=return_confmaps,
            input_channels=input_channels,
        )
    if model_type == "centered_instance":
        if getattr(metadata, "peak_graph", None) is not None and export_dir is not None:
            from sleap_nn.inference.exported_network import ExportedNetwork

            exported_net = ExportedNetwork(
                export_dir, runtime=runtime, device=device, backend=backend
            )
            return CenteredInstanceLayer(
                backend=TorchBackend(
                    model=exported_net, device=str(exported_net.out_device)
                ),
                output_stride=int(metadata.output_stride),
                max_stride=1,
                preprocess_config=PreprocessConfig(scale=1.0),
                postprocess_config=PostprocessConfig(
                    peak_threshold=(
                        float(peak_conf_threshold)
                        if peak_conf_threshold is not None
                        else 0.2
                    ),
                    probpose_threshold=(
                        None
                        if probpose_threshold is None
                        else float(probpose_threshold)
                    ),
                    probpose_vis_threshold=(
                        None
                        if probpose_vis_threshold is None
                        else float(probpose_vis_threshold)
                    ),
                    probpose_drop_occluded=bool(probpose_drop_occluded),
                    probpose_score_mode=(
                        "peak"
                        if probpose_score_mode is None
                        else str(probpose_score_mode).lower()
                    ),
                    probpose_save_metadata=(
                        _normalize_probpose_save_metadata(probpose_save_metadata)
                        or "none"
                    ),
                    chirality_prior=chirality_prior or "auto",
                    chirality_sign_enforce=(
                        "none"
                        if chirality_sign_enforce is None
                        else str(chirality_sign_enforce).lower()
                    ),
                    pose_nms_oks_threshold=pose_nms_oks_threshold,
                    pose_nms_box_iou=(
                        0.60 if pose_nms_box_iou is None else float(pose_nms_box_iou)
                    ),
                    return_confmaps=return_confmaps,
                ),
            )
        return ExportedCenteredInstanceLayer(
            backend=backend,
            return_confmaps=return_confmaps,
            input_channels=input_channels,
        )
    if model_type == "centroid":
        # Resolve the configured anchor node so the centroid lands on it at
        # packaging time, mirroring legacy export inference (#582). Old exports
        # without `anchor_part` keep anchor_ind=None (node-0 fallback).
        anchor_part = getattr(metadata, "anchor_part", None)
        anchor_ind = None
        if anchor_part is not None:
            node_names = list(getattr(metadata, "node_names", []) or [])
            if anchor_part in node_names:
                anchor_ind = node_names.index(anchor_part)
            else:
                raise ValueError(
                    f"Anchor part {anchor_part!r} not found in export node_names: "
                    f"{node_names}."
                )
        return ExportedCentroidLayer(
            backend=backend,
            anchor_ind=anchor_ind,
            centroid_method=getattr(metadata, "centroid_method", None),
            input_channels=input_channels,
        )
    if model_type == "topdown":
        return ExportedTopDownLayer(backend=backend, input_channels=input_channels)
    if model_type == "bottomup":
        if metadata.max_peaks_per_node is None:
            raise ValueError(
                "Bottom-up export metadata is missing `max_peaks_per_node`. "
                "Re-export the model with the latest exporter."
            )
        return ExportedBottomUpLayer(
            backend=backend,
            node_names=list(metadata.node_names),
            edge_inds=[(int(s), int(d)) for s, d in metadata.edge_inds],
            max_peaks_per_node=int(metadata.max_peaks_per_node),
            input_scale=float(metadata.input_scale),
            max_instances=max_instances,
            min_instance_peaks=min_instance_peaks,
            min_line_scores=min_line_scores,
            peak_conf_threshold=peak_conf_threshold,
            input_channels=input_channels,
        )
    if model_type in ("multi_class_topdown", "multi_class_topdown_combined"):
        if metadata.n_classes is None:
            raise ValueError(
                "multi_class_topdown export metadata is missing `n_classes`."
            )
        return ExportedTopDownMultiClassLayer(
            backend=backend,
            n_classes=int(metadata.n_classes),
            input_channels=input_channels,
        )
    if model_type == "multi_class_bottomup":
        if metadata.n_classes is None:
            raise ValueError(
                "multi_class_bottomup export metadata is missing `n_classes`."
            )
        return ExportedBottomUpMultiClassLayer(
            backend=backend,
            n_nodes=int(metadata.n_nodes),
            n_classes=int(metadata.n_classes),
            input_scale=float(metadata.input_scale),
            peak_conf_threshold=peak_conf_threshold,
            input_channels=input_channels,
        )

    if model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
        # Decoding and preprocessing are not baked into a detector's graph: rebuild
        # its BBoxDecoder (categories, anchors, NMS; DETR's top-k set decode) and
        # preprocessing (size matcher incl. the resize mode) from the training
        # config copied next to it.
        from omegaconf import OmegaConf

        from sleap_nn.inference.bbox import BBoxDecoder
        from sleap_nn.inference.layers.bbox import ExportedBBoxLayer

        cfg_path = Path(export_dir) / "training_config.yaml" if export_dir else None
        if cfg_path is None or not cfg_path.exists():
            raise ValueError(
                f"A {model_type} export needs its training_config.yaml next to "
                "export_metadata.json to rebuild the box decoder. Re-export the "
                "model with `sleap-nn export`."
            )
        from sleap_nn.config.utils import load_saved_config

        cfg = load_saved_config(cfg_path)
        backbone_cfg = next(
            v for v in cfg.model_config.backbone_config.values() if v is not None
        )
        pre = cfg.data_config.preprocessing
        score = peak_conf_threshold if peak_conf_threshold is not None else 0.2
        decoder = BBoxDecoder.from_head_configs(
            model_type,
            cfg.model_config.head_configs,
            score_threshold=score,
            # As on the checkpoint path (`bbox_nms_iou`): None keeps the style's
            # default suppression.
            iou_threshold="default" if bbox_nms_iou is None else bbox_nms_iou,
            max_detections=max_instances,
        )
        return ExportedBBoxLayer(
            backend=backend,
            decoder=decoder,
            input_dtype=getattr(metadata, "input_dtype", None) or "uint8",
            input_channels=input_channels,
            output_stride=int(metadata.output_stride),
            max_stride=int(backbone_cfg.max_stride),
            preprocess_config=PreprocessConfig(
                # The export's own scale (`--input-scale` may override training's).
                scale=float(metadata.input_scale),
                max_height=pre.get("max_height"),
                max_width=pre.get("max_width"),
                ensure_rgb=pre.get("ensure_rgb") or None,
                ensure_grayscale=pre.get("ensure_grayscale") or None,
                # As the checkpoint path (`_resolve_preprocess_config`): a model
                # trained on squashed frames must see squashed frames.
                resize_mode=pre.get("resize_mode") or "letterbox",
            ),
            postprocess_config=PostprocessConfig(
                peak_threshold=score,
                max_instances=max_instances,
                bbox_vis_beta=bbox_vis_beta,
                return_features=bool(return_features),
            ),
        )

    raise ValueError(f"Unrecognized model_type {model_type!r} in export_metadata.json.")


_AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _set_autocast_precision(layer: Any, precision: str) -> List[TorchBackend]:
    """Set ``autocast_dtype`` on every ``TorchBackend`` reachable from ``layer``.

    Composed layers (top-down, box-seeded, multi-stage) hold their stage layers
    and backends as attributes, so this walks the ``sleap_nn.inference`` objects
    reachable through instance attributes (and lists / tuples / dicts of them).

    ``"bf16-encoder"`` / ``"fp16-encoder"`` (experimental) also set
    ``autocast_scope="encoder"``: only each model's encoder runs under autocast
    (:func:`~sleap_nn.inference.layers.backends.torch_backend.autocast_forward`).
    An exported (ONNX/TensorRT) backend keeps scope ``"all"``: autocast does not
    reach inside it, and ``_warn_precision_scope`` says so, as for ``bf16``.

    Returns:
        The backends it set (none for ``precision="32"``).

    Raises:
        ValueError: For an unknown ``precision``, or an ``-encoder`` precision on
            a checkpoint model with no recognisable encoder.
    """
    from sleap_nn.inference.layers.backends.torch_backend import (
        TorchBackend,
        supports_encoder_autocast,
    )

    found: List[TorchBackend] = []
    if precision == "32":
        return found
    name, _, scope = precision.partition("-")
    if name not in _AUTOCAST_DTYPES or scope not in ("", "encoder"):
        raise ValueError(
            "precision must be '32', 'bf16', 'fp16', 'bf16-encoder' or "
            f"'fp16-encoder'; got {precision!r}."
        )
    dtype = _AUTOCAST_DTYPES[name]
    for backend in _reachable_torch_backends(layer):
        encoder_scope = bool(scope) and not _is_exported_backend(backend)
        if encoder_scope and not supports_encoder_autocast(backend.model):
            raise ValueError(
                f"precision={precision!r} runs only each model's encoder under "
                f"autocast, and this {type(backend.model).__name__} has no "
                "backbone that supports it. Use "
                f"precision={name!r} (the whole forward) instead."
            )
        # The scope first: its check (`use_compile`) must fail before the dtype
        # is set, so a caught error leaves the backend as it was.
        backend.autocast_scope = "encoder" if encoder_scope else "all"
        backend.autocast_dtype = dtype
        found.append(backend)
    return found


def _compile_checkpoint_backends(backends: List[TorchBackend]) -> None:
    """Turn on ``use_compile`` for every backend that runs a trained checkpoint.

    An exported (ONNX/TensorRT) graph standing in for a checkpoint is left as
    it is, with a warning: ``torch.compile`` does not reach inside it, and
    padding its batches to a fixed size would only add work.

    Raises:
        ValueError: For a backend with ``autocast_scope="encoder"`` (an
            ``*-encoder`` precision), from :class:`TorchBackend`.
    """
    n_exported = 0
    for backend in backends:
        if _is_exported_backend(backend):
            n_exported += 1
        else:
            backend.use_compile = True
    if n_exported:
        logger.warning(
            f"use_compile=True does not apply to the {n_exported} exported "
            "(ONNX/TensorRT) model(s): they run as exported. It compiles models "
            "loaded from trained checkpoints."
        )


def _is_exported_backend(backend: TorchBackend) -> bool:
    """Whether ``backend`` runs an exported (ONNX/TensorRT) graph, not a checkpoint."""
    from sleap_nn.inference.exported_network import ExportedNetwork

    modules = getattr(backend.model, "modules", None)
    return callable(modules) and any(isinstance(m, ExportedNetwork) for m in modules())


def _reachable_torch_backends(layer: Any) -> List[TorchBackend]:
    """Every ``TorchBackend`` reachable from ``layer`` (see ``_set_autocast_precision``)."""
    from sleap_nn.inference.layers.backends.torch_backend import TorchBackend

    found: List[TorchBackend] = []
    seen: set = set()
    stack = [layer]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, TorchBackend):
            found.append(obj)
            continue
        if isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif type(obj).__module__.startswith("sleap_nn.inference") and hasattr(
            obj, "__dict__"
        ):
            stack.extend(vars(obj).values())
    return found


def _autocast_precision_used(*layers: Any) -> Optional[str]:
    """``"bf16"`` / ``"fp16"`` if a CUDA model of ``layers`` runs under autocast.

    ``None`` for fp32 (the default) and off CUDA, where autocast is not applied,
    so a default run's provenance has no such key.
    """
    names = {v: k for k, v in _AUTOCAST_DTYPES.items()}
    used = set()
    for layer in layers:
        if layer is None:
            continue
        for backend in _reachable_torch_backends(layer):
            dtype = getattr(backend, "autocast_dtype", None)
            if dtype is not None and "cuda" in str(getattr(backend, "device", "")):
                name = names.get(dtype, str(dtype))
                if getattr(backend, "autocast_scope", "all") != "all":
                    name = f"{name}-{backend.autocast_scope}"
                used.add(name)
    return ",".join(sorted(used)) or None


def _warn_precision_scope(
    precision: str, device: Any, backends: List[TorchBackend]
) -> None:
    """Say (once per build) where a ``precision`` other than ``"32"`` does nothing.

    ``precision`` runs each model's forward under ``torch.autocast``, which
    :class:`TorchBackend` enters on CUDA devices only, and which does not reach
    inside an exported (ONNX/TensorRT) graph standing in for a checkpoint.

    Args:
        precision: The value asked for (``"bf16"`` or ``"fp16"`` here).
        device: Device the models were loaded on.
        backends: The backends :func:`_set_autocast_precision` set.
    """
    if torch.device(device).type != "cuda":
        logger.warning(
            f"precision={precision!r} has no effect on device={device}: it runs "
            "the models under torch.autocast, on CUDA devices only. Predicting "
            "in fp32."
        )
        return

    n_exported = sum(_is_exported_backend(backend) for backend in backends)
    if n_exported and n_exported == len(backends):
        logger.warning(
            f"precision={precision!r} has no effect here: every model is an "
            "exported (ONNX/TensorRT) graph, which keeps the precision it was "
            "exported with. It applies to models loaded from trained checkpoints."
        )
    elif n_exported:
        logger.warning(
            f"precision={precision!r} applies to the models loaded from trained "
            f"checkpoints only: {n_exported} of the {len(backends)} models here "
            "are exported (ONNX/TensorRT) graphs and keep the precision they were "
            "exported with."
        )


def _restore_source_order(
    labels: "sio.Labels",
    videos: Optional[List["sio.Video"]],
    source_positions: Optional[dict],
) -> None:
    """Sort ``labels.labeled_frames`` back into the provider's source order.

    ``source_positions`` (from ``LabelsProvider.source_positions``) maps
    ``(video index, frame_idx)`` to the frame's position before the provider
    grouped frames by size; ``None`` means the order was never changed. Frames
    it does not list keep their relative order, after the listed ones.
    """
    if not source_positions:
        return
    video_index = {id(v): i for i, v in enumerate(videos or [])}
    end = len(source_positions)

    def key(lf) -> int:
        return source_positions.get(
            (video_index.get(id(lf.video), -1), lf.frame_idx), end
        )

    labels.labeled_frames.sort(key=key)


def _upload_option(value: Any) -> Optional[bool]:
    """``upload_batches`` as ``None`` (``None`` or ``"auto"``), ``True`` or ``False``."""
    if value is None or (isinstance(value, str) and value.lower() == "auto"):
        return None
    if isinstance(value, str):
        raise ValueError(
            f"upload_batches must be True, False or 'auto' (None), got {value!r}."
        )
    return bool(value)


def _resolve_upload_batches(
    upload_batches: Any, frames_on_gpu: bool
) -> Optional[Union[bool, str]]:
    """``upload_batches`` after its deprecated alias ``frames_on_gpu`` (logs once).

    The alias turns an unset or ``"auto"`` option on; ``True`` or ``False`` wins over
    it. Without the alias, ``"auto"`` is kept apart from ``None`` (unset): an exported
    model folder uploads with the first only.
    """
    given, upload_batches = upload_batches, _upload_option(upload_batches)
    if not frames_on_gpu:
        return "auto" if isinstance(given, str) else upload_batches
    logger.warning(
        "frames_on_gpu is now upload_batches: the frames are uploaded for every "
        "pipeline (see upload_batches). frames_on_gpu is a deprecated alias and "
        "will be removed in a later release."
    )
    return True if upload_batches is None else upload_batches


@attrs.define
class Predictor:
    """High-level orchestrator: layer + source dispatch + filter pipeline.

    Args:
        layer: Any object exposing ``predict(image) -> Outputs``. Includes
            every :class:`InferenceLayer` subclass plus composed layers
            like :class:`TopDownLayer`.
        skeleton: Optional ``sio.Skeleton`` resolved from the training
            config. Populated automatically by
            :meth:`from_model_paths`.
            Used as the default for ``predict(make_labels=True)`` and
            ``predict_to_file()`` when no explicit ``skeleton`` kwarg is
            passed.
        batch_size: Default batch size for auto-constructed providers when
            ``predict`` / ``predict_streaming`` receive an ``sio.Video``
            or ``sio.Labels`` instead of a pre-built ``Provider``.
        filter_config: Optional post-inference filter config. Default is
            the no-op identity.
        paf_workers: Number of CPU worker processes for the bottom-up
            PAF grouping stage. ``0`` (default) runs grouping inline in
            the main process — the parity path. ``>0`` is only honored
            when ``layer`` is a :class:`BottomUpLayer`; for any other
            layer type the value is ignored (with a logged warning, since
            other model types have no equivalent pipelined CPU stage yet).
        tracker_config: Optional :class:`TrackerConfig`. When set,
            :meth:`predict` runs the tracker on the resulting
            ``sio.Labels`` (requires ``make_labels=True``) before
            returning.
        upload_batches: Copy each batch of frames from the provider to the GPU
            (still ``uint8``) before ``layer.predict``, so resizing and
            top-down cropping run on the GPU instead of the CPU (2 to 3 times
            faster for a top-down pair; peak finding is on the GPU either
            way). ``None`` or ``"auto"`` (default): on when a model of the
            layer runs on a CUDA device, for ``uint8`` batches of at most 1/32
            of the free GPU memory (larger ones stay on the CPU, with one log
            line); ``True``: always on with a CUDA model, without one it has no
            effect (with a logged warning); ``False``: off.
            It works for every pipeline: one-stage models, top-down
            pairs (a centroid model or a box detector first) and network-only
            export folders given as model paths. A streamed part stage
            (``part_stage``) cuts its crops from the same GPU copy, and
            :func:`~sleap_nn.inference.run.open_stream` uploads each pushed
            frame the same way. The GPU's ``uint8`` resize rounds some
            pixels the other way by 1 grey level, so results are not
            bit-identical to ``False``, which hands the layer the batch as the
            provider gave it (a box near the score threshold can move, and with
            it an instance).
        pinned_decode: While batches are uploaded, decode video files straight
            into page-locked ("pinned") host memory, which the GPU copies from
            without a staging copy (default ``True``). Same results either way.
            It holds up to 4 batches of pinned memory, which can't be swapped
            out; ``False`` decodes into ordinary memory.
        tensorrt_wait: Wait for each TensorRT engine to finish before going on
            (default ``False``: go on while the GPU computes). Same results, a
            little slower; for timing or debugging. No effect on other models.

    Notes:
        Keeps no state across calls — same predictor can be reused on
        multiple sources safely.
    """

    layer: Any  # TODO: unify layer types under a common Protocol
    skeleton: Optional["sio.Skeleton"] = None
    batch_size: int = 4
    filter_config: FilterConfig = attrs.Factory(FilterConfig)
    paf_workers: int = 0
    tracker_config: Optional[TrackerConfig] = None
    # Provenance metadata (populated by the factories; attached to the saved /
    # returned Labels by predict() so .slp files carry inference lineage —
    # #530 gap: the new flow previously wrote no provenance).
    model_paths: Optional[List[str]] = None
    device: Optional[str] = None
    # Centroid-only output representation: "instance" (default; single-node
    # PredictedInstance), "centroid" (sio.PredictedCentroid), or "both".
    emit_centroid: str = "instance"
    # A part stage run on each batch right after the pose stage
    # (keypoint_crops.StreamingPartStage; ``predict(part_streaming=True)``).
    part_stage: Optional[Any] = None
    # None = auto: on when a model runs on a CUDA device.
    upload_batches: Optional[bool] = attrs.field(default=None, converter=_upload_option)
    pinned_decode: bool = True
    tensorrt_wait: bool = False
    # Where ``upload_batches`` copies frames (resolved in __attrs_post_init__).
    _upload_device: Optional[str] = attrs.field(default=None, init=False, repr=False)
    # Batch sizes (bytes) the auto memory check let through / turned down so far.
    _auto_upload_max: int = attrs.field(default=0, init=False, repr=False)
    _auto_upload_refused: Optional[int] = attrs.field(
        default=None, init=False, repr=False
    )
    # 2-slot pinned host staging ring for true async CUDA H2D uploads.
    _pinned_upload_ring: List[Any] = attrs.field(factory=list, init=False, repr=False)
    _pinned_upload_idx: int = attrs.field(default=0, init=False, repr=False)
    # Reusable pinned host byte buffer for single-sync bulk CUDA->CPU output transfer.
    _pinned_d2h_buf: Optional[torch.Tensor] = attrs.field(
        default=None, init=False, repr=False
    )

    def __attrs_post_init__(self) -> None:
        """Resolve OKS-NMS sigmas; warn (once) about options with no effect.

        ``upload_batches=True`` off a CUDA device has no effect and is logged;
        unset, it turns itself on only with a CUDA device, silently.

        ``paf_workers > 0`` only pipelines the CPU-bound grouping stage for
        plain bottom-up (:class:`BottomUpLayer`); every other layer type
        (including :class:`BottomUpMultiClassLayer`, which has its own
        CPU-bound Hungarian-matching identity step) silently ignores the
        setting today. Without this, that's an easy-to-miss no-op — a user
        expecting a speedup gets none, with no signal why.
        """
        cfg = self.filter_config
        if cfg.oks_nms_threshold > 0 and not isinstance(cfg.oks_sigmas, tuple):
            # COCO OKS-NMS needs one sigma per node: resolve the spec against the
            # skeleton (by node name when None; COCO-17 names get COCO's).
            if self.skeleton is None:
                raise ValueError(
                    "FilterConfig.oks_nms_threshold needs per-node oks_sigmas or a "
                    "skeleton to resolve them from."
                )
            from sleap_nn.evaluation_coco import resolve_node_sigmas

            self.filter_config = attrs.evolve(
                cfg, oks_sigmas=resolve_node_sigmas(self.skeleton, cfg.oks_sigmas)
            )
        if self.paf_workers > 0 and not self._can_pipeline():
            logger.warning(
                f"paf_workers={self.paf_workers} was set, but pipelined CPU "
                f"grouping is only implemented for plain bottom-up models. "
                f"layer={type(self.layer).__name__} will run the inline "
                "(unpipelined) path; paf_workers has no effect here."
            )
        if self.tensorrt_wait:
            from sleap_nn.inference.layers.backends import TensorRTBackend
            from sleap_nn.inference.provenance import _find_exported_backends

            for backend in _find_exported_backends(self.layer):
                if isinstance(backend, TensorRTBackend):
                    backend.wait = True
        if self.upload_batches is not False:
            # Upload to the device the (first) model runs on, not
            # ``self.device``: a layer built by hand may live elsewhere. When
            # that model is not on CUDA but a later one is (a hand-built pair
            # with stage 1 on the CPU), the frames go to that later model's GPU.
            backends = _torch_backends(self.layer)
            devices = [b.device for b in backends] or [self.device]
            device = next((d for d in devices if _is_cuda(d)), devices[0])
            if str(device) == "auto" and torch.cuda.is_available():
                device = "cuda"  # as an exported folder loaded for "auto" runs
            auto = self.upload_batches is None
            if _is_cuda(device) and not (auto and not torch.cuda.is_available()):
                self._upload_device = str(device)
            elif not auto:
                logger.warning(
                    f"upload_batches=True has no effect on device={device}: it "
                    "copies frames to a CUDA device a model of the pipeline "
                    "runs on."
                )

    @property
    def filter_pipeline(self) -> FilterPipeline:
        """Build a fresh ``FilterPipeline`` from the config (cheap)."""
        return FilterPipeline(self.filter_config)

    # ──────────────────────────────────────────────────────────────────
    # Factory classmethods
    # ──────────────────────────────────────────────────────────────────

    @classmethod
    def from_model_paths(
        cls,
        model_paths: List[str],
        *,
        device: str = "cpu",
        batch_size: int = 4,
        backbone_ckpt_path: Optional[str] = None,
        head_ckpt_path: Optional[str] = None,
        peak_threshold: Union[float, List[float]] = 0.2,
        integral_refinement: str = "auto",
        integral_patch_size: int = 5,
        max_instances: Optional[int] = None,
        return_confmaps: bool = False,
        preprocess_config: Optional[Any] = None,
        anchor_part: Optional[str] = None,
        filter_config: Optional["FilterConfig"] = None,
        paf_workers: int = 0,
        tracker_config: Optional["TrackerConfig"] = None,
        centroid_only: bool = False,
        emit_centroid: str = "instance",
        max_edge_length_ratio: float = 0.25,
        dist_penalty_weight: float = 1.0,
        n_points: int = 10,
        min_instance_peaks: Union[int, float] = 0,
        min_line_scores: float = 0.25,
        fg_threshold: float = 0.5,
        min_mask_area: int = 0,
        center_nms_kernel: int = 3,
        mask_cleanup: bool = False,
        mask_cleanup_radius: int = 0,
        distance_gate_alpha: Optional[float] = None,
        merge_fragments: bool = False,
        merge_method: str = "greedy",
        merge_thresholds: tuple = (0.85, 0.6, 0.4),
        merge_w_valley: float = 1.0,
        merge_w_offset: float = 0.25,
        merge_dilate: int = 1,
        full_res_masks: bool = False,
        mask_output: str = "mask",
        polygon_epsilon: float = 0.01,
        bbox_nms_iou: Optional[float] = None,
        bbox_vis_beta: Optional[float] = None,
        probpose_threshold: Optional[float] = None,
        probpose_vis_threshold: Optional[float] = None,
        probpose_drop_occluded: Optional[bool] = None,
        probpose_score_mode: Optional[str] = None,
        probpose_save_metadata: Optional[Union[bool, str]] = None,
        chirality_prior: Optional[str] = None,
        chirality_view: Optional[str] = None,
        chirality_sign_enforce: Optional[str] = None,
        pose_nms_oks_threshold: Optional[float] = None,
        pose_nms_box_iou: Optional[float] = None,
        trim_instances: bool = True,
        return_features: bool = False,
        flip_test: bool = False,
        boxes: Optional[str] = None,
        box_score_threshold: float = 0.0,
        node_filter: Optional["NodeFilter"] = None,
        strip_prefix: Optional[Union[bool, str]] = None,
        precision: str = "32",
        export_runtime: str = "auto",
        upload_batches: Optional[Union[bool, str]] = None,
        memory_format: str = "contiguous",
        frames_on_gpu: bool = False,
        use_compile: bool = False,
        pinned_decode: bool = True,
        tensorrt_wait: bool = False,
    ) -> "Predictor":
        """Build a :class:`Predictor` from one or more checkpoint paths.

        Args:
            model_paths: Trained model directories containing
                ``training_config.{yaml,json}`` + ``best.ckpt``. Each entry may
                alternatively be a path to that ``best.ckpt`` or
                ``training_config.{yaml,json}`` file; all forms resolve to the
                model directory and load ``best.ckpt`` (#575). For top-down, pass
                two paths (centroid + centered-instance) in either order.
            device: ``"cpu"``, ``"cuda"``, ``"mps"``, or ``"cuda:N"``.
            batch_size: Default batch size for auto-constructed providers.
            backbone_ckpt_path: Override backbone weights with this ``.ckpt``.
            head_ckpt_path: Override head weights.
            peak_threshold: Default peak threshold. ``List[float]`` for
                top-down (``[centroid_thresh, keypoint_thresh]``). Can be
                overridden per-call via ``predict(peak_threshold=...)``.
            integral_refinement: Sub-pixel peak refinement: ``"auto"``
                (default; DARK for the top-down keypoint stage, integral
                regression elsewhere), ``"dark"``, ``"integral"``, ``"local"``
                or ``"none"``. ``"dark"`` / ``"local"`` need global peaks: the
                centroid stage uses ``"integral"`` for them and bottom-up models
                raise. See :func:`~sleap_nn.inference.ops.peaks.resolve_refinement`.
            integral_patch_size: Refinement patch size.
            max_instances: Cap on instances per frame.
            return_confmaps: Return confidence maps on Outputs.
            preprocess_config: Preprocessing overrides (``OmegaConf.DictConfig``,
                plain ``dict``, or :class:`PreprocessConfig`). Fields left
                ``None`` fall back to the model's training config.
            anchor_part: Override centroid anchor node name.
            filter_config: Post-inference :class:`FilterConfig`.
            paf_workers: CPU workers for bottom-up PAF grouping.
            tracker_config: :class:`TrackerConfig` for tracking.
            centroid_only: Force centroid-only output even when a
                centered-instance model is among ``model_paths``.
            emit_centroid: Centroid-only output representation: ``"instance"``
                (default; single-node ``PredictedInstance``), ``"centroid"``
                (``sio.PredictedCentroid``), or ``"both"``. Honored only for
                centroid-only layers.
            max_edge_length_ratio: Bottom-up PAF max edge length ratio.
            dist_penalty_weight: Bottom-up PAF distance penalty weight.
            n_points: Bottom-up PAF line integration sample count.
            min_instance_peaks: Bottom-up min peaks for a valid instance.
            min_line_scores: Bottom-up per-edge match threshold. (These five
                are applied only to plain bottom-up models.)
            fg_threshold: Foreground probability threshold for binarizing the
                segmentation map (bottom-up segmentation only).
            min_mask_area: Minimum predicted-mask area in original-image pixels;
                smaller masks are dropped to suppress over-segmentation. ``0``
                disables it (bottom-up segmentation only).
            center_nms_kernel: Odd window size for center-peak NMS; larger merges
                nearby duplicate centers (bottom-up segmentation only).
            mask_cleanup: Keep-largest-CC + hole-fill per mask (bottom-up
                segmentation only).
            mask_cleanup_radius: Morphological open->close radius (output-stride
                pixels) applied during ``mask_cleanup``; ``0`` keeps keep-largest
                + fill only (bottom-up segmentation only).
            distance_gate_alpha: Adaptive distance-gate strength; ``None``
                (default) keeps the byte-for-byte argmin grouping (bottom-up
                segmentation only).
            merge_fragments: Enable the RAG fragment-merge to re-fuse
                over-segmented animal halves; ``False`` (default) is byte-for-byte
                today (bottom-up segmentation only).
            merge_method: ``"greedy"`` (default) or ``"multicut"`` agglomeration;
                inert when ``merge_fragments=False`` (bottom-up segmentation only).
            merge_thresholds: Greedy-merge decreasing affinity thresholds; inert
                when ``merge_fragments=False`` (bottom-up segmentation only).
            merge_w_valley: Center-valley merge-term weight; inert when off
                (bottom-up segmentation only).
            merge_w_offset: Offset-agreement merge-term weight; inert when off
                (bottom-up segmentation only).
            merge_dilate: Merge contact-test dilation iterations; inert when off
                (bottom-up segmentation only).
            full_res_masks: Encode masks at full original resolution instead of
                the model output-stride grid (default ``False``: stride encoding
                is ~stride^2 smaller and lossless at model resolution; bottom-up
                segmentation only).
            mask_output: Mask output representation: ``"mask"`` (default),
                ``"polygon"`` (Douglas-Peucker ``sio.PredictedROI`` only), or
                ``"both"`` (bottom-up segmentation only).
            polygon_epsilon: Douglas-Peucker tolerance (fraction of perimeter)
                for ``mask_output`` polygon/both (bottom-up segmentation only).
            bbox_nms_iou: Class-wise IoU-NMS threshold for ``bbox_*`` detectors.
                ``None`` (default) uses the style's default (0.45 for SSD, off for
                CenterNet, whose peak NMS already dedupes); ``1.0`` disables it.
            bbox_vis_beta: Visibility rescoring exponent for keypoint DETR
                detectors (``p_det * mean(kpt_vis) ** beta``); ``None`` / ``0.0``
                disables rescoring.
            probpose_threshold: Minimum ProbPose in-crop probability required to
                keep predicted keypoints; ``None`` / ``0.0`` disables filtering.
            probpose_vis_threshold: Optional ProbPose visibility threshold in
                ``[0, 1]`` used to populate ``PredictedInstance.points["visible"]``.
            probpose_drop_occluded: If ``True``, drop predicted occluded keypoints
                (``p_visible < probpose_vis_threshold``, default ``0.5``) to ``NaN``.
            probpose_score_mode: Point score source when ProbPose is present
                (``"peak"``, ``"in_crop"``, ``"visible"``, or ``"peak_x_in_crop"``).
            probpose_save_metadata: Persist ProbPose outputs in
                ``PredictedInstance.metadata`` (``"none"``, ``"eoks"``, ``"all"``,
                or ``bool``).
            chirality_prior: Handedness prior (``"auto"``, ``"positive"``, or
                ``"negative"``) for view-factored chirality pose models.
            chirality_view: CLI alias for ``chirality_prior``.
            chirality_sign_enforce: Optional post-hoc 2D handedness sign guard
                (``"none"``, ``"positive"``, or ``"negative"``).
            pose_nms_oks_threshold: Optional Stage-2 Pose-OKS duplicate NMS
                threshold in ``[0, 1]`` for top-down pipelines.
            pose_nms_box_iou: Box-IoU threshold in ``[0, 1]`` for unconditional
                duplicate suppression when ``pose_nms_oks_threshold`` is set.
            trim_instances: Top-down with a box detector and no ``max_instances``:
                end the instance dimension of each batch's ``Outputs`` after the
                last slot any of its frames uses (default). ``False`` pads every
                batch to the detector's default cap (100). Predictions are the
                same either way.
            return_features: When ``True``, populate ``Outputs.pred_query_features``
                for ``bbox_detr`` detectors (off by default).
            flip_test: Top-down ``centered_instance`` models only: also run the
                centered-instance model on the horizontally mirrored crops and
                average the confmaps (symmetric nodes swapped using the skeleton
                symmetries) before peak finding. Doubles the centered-instance
                compute.
            precision: ``"32"`` (the default; strict fp32), ``"bf16"`` or
                ``"fp16"``: run every model's forward under ``torch.autocast``
                with that dtype (CUDA only; no effect on CPU / MPS, with a
                logged warning). Outputs are cast back to fp32 before
                postprocessing, and results differ slightly from fp32. A
                network-only export directory among ``model_paths`` keeps the
                precision it was exported with (also with a warning).
                ``"bf16-encoder"`` / ``"fp16-encoder"`` (experimental): only
                each model's encoder runs under autocast; the decoder and heads
                (a DETR detector's projector, decoder and box head) run in fp32.
            boxes: Seed a top-down crop model's stage 1 from boxes instead of a
                centroid model or detector: ``"gt"`` (the GT boxes of a ``.slp``
                source, scored 1) or ``"given"`` (each frame's
                ``PredictedBoundingBox``es in the ``.slp`` / ``sio.Labels`` source,
                e.g. attached by
                :func:`~sleap_nn.evaluation_coco.attach_coco_detections`). Pass
                only the crop model. ``None`` (default) keeps the usual stage 1.
            box_score_threshold: With ``boxes="given"``, drop boxes scoring below
                this.
            node_filter: ``single_instance`` / ``centered_instance`` models only:
                predict only these nodes, a list of node names, a string prefix
                (e.g. ``"lab_a/"``), or a
                :class:`~sleap_nn.inference.node_filter.NodeSelection` (names
                and/or several prefixes; the union). The confmap head is sliced
                to their channels, so the other confmaps are never computed, and
                the output skeleton keeps their edges and symmetries. A
                network-only export among the model paths runs whole and keeps
                the selected channels of its outputs (see
                :meth:`from_export_dir`).
            strip_prefix: Rename the kept nodes in the output: ``True`` strips the
                ``node_filter`` prefixes, a string strips that prefix. Refused
                when two written names would be the same.
            export_runtime: Runtime for any entry that is a network-only export
                directory (``sleap-nn export --network-only``, or any box
                detector export), which then stands in for that checkpoint:
                ``"auto"`` (``model.trt`` if present and ``device`` is CUDA,
                else ``model.onnx``), ``"onnx"`` or ``"tensorrt"``. Checkpoint
                entries ignore it.
            upload_batches: Copy each ``uint8`` batch of frames to the GPU
                before preprocessing when ``device`` is CUDA, so the resize /
                letterbox, the crops' frame-size match and the cropping run
                there instead of on the CPU. ``None`` or ``"auto"`` (default):
                on when ``device`` is CUDA, unless the batch is too large for
                the free GPU memory. Every pipeline,
                network-only export folders among ``model_paths`` included; a
                streamed part stage reads the same GPU copy. Results are not
                bit-identical to the CPU resize: a ``uint8`` resize on the GPU
                rounds some pixels one grey level differently, which can move
                a box near the score threshold (and with it an instance);
                ``False`` gives the CPU resize. ``True`` without a CUDA model
                logs a warning and leaves the frames on the CPU. See
                :class:`Predictor`.
            memory_format: Weight layout of every model in the composition:
                ``"contiguous"`` (default) or ``"channels_last"`` (faster cuDNN
                convolutions on NVIDIA GPUs). See :class:`TorchBackend`.
            frames_on_gpu: Deprecated alias of ``upload_batches`` (``True``
                turns it on, with a warning); will be removed in a later
                release.
            use_compile: ``torch.compile`` every model in the composition
                (not on MPS). Compiling takes seconds to tens of seconds per
                model, so it pays off on long videos only; results differ
                slightly from eager. Set ``max_instances`` for top-down models
                so the instance model compiles once (see :class:`TorchBackend`).
                Exported (ONNX/TensorRT) models are not compiled (with a
                warning). Refused with an ``*-encoder`` ``precision``.
            pinned_decode: While batches are uploaded, decode video files
                straight into page-locked host memory (default ``True``; same
                results, up to 4 batches of memory that can't be swapped out).
                See :class:`Predictor`.
            tensorrt_wait: Wait for each TensorRT engine to finish before going on
                (default ``False``; same results). See :class:`Predictor`.
        """
        from sleap_nn.inference.loaders import load_model_assets
        from sleap_nn.system_info import get_startup_info_string

        upload_batches = _upload_option(
            _resolve_upload_batches(upload_batches, frames_on_gpu)
        )
        logger.info(get_startup_info_string())

        from sleap_nn.inference.exported_network import EXPORT_RUNTIME

        _runtime_token = EXPORT_RUNTIME.set(export_runtime)
        try:
            loaded, model_types = load_model_assets(
                model_paths,
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
                peak_threshold=peak_threshold,
                integral_refinement=integral_refinement,
                integral_patch_size=integral_patch_size,
                max_instances=max_instances,
                return_confmaps=return_confmaps,
                preprocess_config=preprocess_config,
                anchor_part=anchor_part,
                max_edge_length_ratio=max_edge_length_ratio,
                dist_penalty_weight=dist_penalty_weight,
                n_points=n_points,
                min_instance_peaks=min_instance_peaks,
                min_line_scores=min_line_scores,
                fg_threshold=fg_threshold,
                min_mask_area=min_mask_area,
                center_nms_kernel=center_nms_kernel,
                mask_cleanup=mask_cleanup,
                mask_cleanup_radius=mask_cleanup_radius,
                distance_gate_alpha=distance_gate_alpha,
                merge_fragments=merge_fragments,
                merge_method=merge_method,
                merge_thresholds=merge_thresholds,
                merge_w_valley=merge_w_valley,
                merge_w_offset=merge_w_offset,
                merge_dilate=merge_dilate,
                full_res_masks=full_res_masks,
                mask_output=mask_output,
                polygon_epsilon=polygon_epsilon,
                bbox_nms_iou=bbox_nms_iou,
                flip_test=flip_test,
                node_filter=node_filter,
                strip_prefix=strip_prefix,
            )
        finally:
            EXPORT_RUNTIME.reset(_runtime_token)

        if centroid_only:
            if "centroid" not in model_types:
                raise ValueError(
                    "centroid_only=True requires a centroid model in model_paths; "
                    f"detected types: {model_types}."
                )
            layer = _build_centroid_layer(
                loaded.inference_model.centroid_crop,
                device,
                assets=loaded,
            )
        else:
            layer = _select_layer(loaded, model_types, device)
        if boxes is not None:
            layer = _seed_from_boxes(
                layer, loaded, model_types, device, boxes, box_score_threshold
            )
        resolved_chirality = _resolve_chirality_prior(
            chirality_prior, chirality_view, default=None
        )
        _apply_postprocess_knobs(
            layer,
            bbox_vis_beta=bbox_vis_beta,
            probpose_threshold=probpose_threshold,
            probpose_vis_threshold=probpose_vis_threshold,
            probpose_drop_occluded=probpose_drop_occluded,
            probpose_score_mode=probpose_score_mode,
            probpose_save_metadata=probpose_save_metadata,
            chirality_prior=resolved_chirality,
            chirality_sign_enforce=chirality_sign_enforce,
            pose_nms_oks_threshold=pose_nms_oks_threshold,
            pose_nms_box_iou=pose_nms_box_iou,
            return_features=return_features,
        )
        if isinstance(layer, TopDownLayer):
            layer.trim_instances = trim_instances
        autocast_backends = _set_autocast_precision(layer, precision)
        if precision != "32":
            _warn_precision_scope(precision, device, autocast_backends)
        for backend in _torch_backends(layer):
            backend.memory_format = memory_format
        if use_compile:
            _compile_checkpoint_backends(_torch_backends(layer))

        skeleton = loaded.skeletons[0] if loaded.skeletons else None
        kwargs: dict = {
            "layer": layer,
            "skeleton": skeleton,
            "batch_size": batch_size,
            "paf_workers": paf_workers,
            "model_paths": [str(p) for p in model_paths],
            "device": device,
            "emit_centroid": emit_centroid,
            "upload_batches": upload_batches,
            "pinned_decode": pinned_decode,
            "tensorrt_wait": tensorrt_wait,
        }
        if filter_config is not None:
            kwargs["filter_config"] = filter_config
        if tracker_config is not None:
            kwargs["tracker_config"] = tracker_config

        # Spin-up log: a one-line record of *what* model is running on *what*,
        # so a run starts with a legible header instead of silence (#610).
        n_nodes = len(skeleton.nodes) if skeleton is not None else None
        spec = [
            f"type={'+'.join(model_types)}",
            f"backbone={loaded.backbone_type}",
            f"nodes={n_nodes}",
            f"device={device}",
            f"batch_size={batch_size}",
            f"peak_threshold={peak_threshold}",
            f"max_instances={max_instances}",
            f"integral_refinement={integral_refinement}",
            f"paf_workers={paf_workers}",
        ]
        if flip_test:
            spec.append("flip_test=True")
        if precision != "32":
            spec.append(f"precision={precision}")
        if node_filter is not None:
            spec.append(f"node_filter={node_filter!r}")
        if upload_batches is not False and _is_cuda(device):
            spec.append(f"upload_batches={'auto' if upload_batches is None else True}")
        if memory_format != "contiguous":
            spec.append(f"memory_format={memory_format}")
        if use_compile:
            spec.append("use_compile=True")
        if "bottomup_segmentation" in model_types:
            spec.append(f"fg_threshold={fg_threshold}")
            spec.append(f"min_mask_area={min_mask_area}")
            spec.append(f"distance_gate_alpha={distance_gate_alpha}")
            spec.append(f"merge_fragments={merge_fragments}")
            spec.append(f"full_res_masks={full_res_masks}")
            spec.append(f"mask_output={mask_output}")
        if "centered_instance_segmentation" in model_types:
            spec.append(f"fg_threshold={fg_threshold}")
            spec.append(f"mask_output={mask_output}")
        if set(BBOX_MODEL_TYPES) & set(model_types):
            detector = getattr(loaded, "detector_assets", None) or loaded
            spec.append(
                f"bbox_nms_iou={detector.inference_model.decoder.iou_threshold}"
            )
            bbox_crop = getattr(layer, "bbox_crop", None)
            if bbox_crop is not None:
                spec.append(
                    f"crop_mode=bbox({bbox_crop.aspect}, padding={bbox_crop.padding:g})"
                )
        if "semantic_segmentation" in model_types:
            spec.append(f"fg_threshold={fg_threshold}")
            spec.append(f"min_mask_area={min_mask_area}")
            spec.append(f"full_res_masks={full_res_masks}")
            spec.append(f"mask_output={mask_output}")
        logger.info("Loaded inference model | " + " | ".join(spec))

        return cls(**kwargs)

    @classmethod
    def from_export_dir(
        cls,
        export_dir: Union[str, Path, Sequence[Union[str, Path]]],
        *,
        runtime: str = "auto",
        device: str = "auto",
        batch_size: int = 4,
        return_confmaps: bool = False,
        filter_config: Optional["FilterConfig"] = None,
        paf_workers: int = 0,
        tracker_config: Optional["TrackerConfig"] = None,
        max_instances: Optional[int] = None,
        min_instance_peaks: float = 0,
        min_line_scores: float = 0.25,
        peak_conf_threshold: Optional[float] = None,
        emit_centroid: str = "instance",
        bbox_nms_iou: Optional[float] = None,
        bbox_vis_beta: Optional[float] = None,
        probpose_threshold: Optional[float] = None,
        probpose_vis_threshold: Optional[float] = None,
        probpose_drop_occluded: Optional[bool] = None,
        probpose_score_mode: Optional[str] = None,
        probpose_save_metadata: Optional[Union[bool, str]] = None,
        chirality_prior: Optional[str] = None,
        chirality_view: Optional[str] = None,
        chirality_sign_enforce: Optional[str] = None,
        pose_nms_oks_threshold: Optional[float] = None,
        pose_nms_box_iou: Optional[float] = None,
        trim_instances: bool = True,
        return_features: bool = False,
        upload_batches: Union[bool, str, None] = False,
        pinned_decode: bool = True,
        tensorrt_wait: bool = False,
        node_filter: Optional["NodeFilter"] = None,
        strip_prefix: Optional[Union[bool, str]] = None,
    ) -> "Predictor":
        """Build a :class:`Predictor` from one or more exported ONNX/TensorRT directories.

        Accepts either a single export directory (single-stage model, detector,
        combined top-down bundle, or refined-peaks ``centered_instance`` export)
        or a sequence of two export directories (e.g. ``[detector_export_dir,
        pose_refined_export_dir]``) composed as a native two-stage top-down
        pipeline.

        Args:
            export_dir: Directory (or sequence of directories) containing
                ``export_metadata.json`` + ``model.onnx`` or ``model.trt``. A lone
                ``--network-only`` crop-model export is refused: it stands in for
                its checkpoint, so pass it to :meth:`from_model_paths` instead.
            runtime: ``"auto"`` (prefer TRT on CUDA, else ONNX), ``"onnx"``, or
                ``"tensorrt"``.
            device: Device string.
            batch_size: Default batch size.
            return_confmaps: Return confidence maps on Outputs.
            filter_config: Post-inference :class:`FilterConfig`.
            paf_workers: CPU workers for bottom-up PAF grouping.
            tracker_config: :class:`TrackerConfig` for tracking.
            max_instances: Cap on instances per frame.
            min_instance_peaks: Min peaks for a valid instance (bottom-up).
            min_line_scores: Per-edge match threshold (bottom-up).
            peak_conf_threshold: Runtime peak-confidence threshold.
            emit_centroid: Centroid-only output representation for an exported
                standalone centroid model.
            bbox_nms_iou: Box detector exports: class-wise IoU-NMS threshold.
            bbox_vis_beta: Visibility rescoring exponent for keypoint DETR detectors.
            probpose_threshold: Minimum ProbPose in-crop probability to keep keypoints.
            probpose_vis_threshold: Optional ProbPose visibility threshold in
                ``[0, 1]`` used to populate ``PredictedInstance.points["visible"]``.
            probpose_drop_occluded: If ``True``, drop predicted occluded keypoints
                to ``NaN``.
            probpose_score_mode: Point score source when ProbPose is present
                (``"peak"``, ``"in_crop"``, ``"visible"``, or ``"peak_x_in_crop"``).
            probpose_save_metadata: Persist ProbPose outputs in
                ``PredictedInstance.metadata`` (``"none"``, ``"eoks"``, ``"all"``,
                or ``bool``).
            chirality_prior: Handedness prior (``"auto"``, ``"positive"``, ``"negative"``)
                for view-factored chirality models.
            chirality_view: CLI alias for ``chirality_prior``.
            chirality_sign_enforce: Optional post-hoc 2D handedness sign guard
                (``"none"``, ``"positive"``, or ``"negative"``).
            pose_nms_oks_threshold: Optional Stage-2 Pose-OKS duplicate NMS threshold.
            pose_nms_box_iou: Box-IoU threshold for Pose-OKS duplicate NMS.
            trim_instances: As for :meth:`from_model_paths` (an exported detector
                paired with an exported pose model; no effect otherwise).
            return_features: Return DETR ``pred_query_features`` on ``Outputs`` when
                present in the exported graph.
            upload_batches: As for :meth:`from_model_paths`, but off (``False``)
                unless asked for: most exported graphs take the frames as they
                are, with no resize to move to the GPU, and ONNX Runtime takes
                them from the CPU.
            pinned_decode: As for :meth:`from_model_paths`.
            tensorrt_wait: As for :meth:`from_model_paths`.
            node_filter: Predict only some nodes of a ``single_instance``,
                ``centered_instance`` or combined top-down export: a list of node
                names, a name prefix, or a
                :class:`~sleap_nn.inference.node_filter.NodeSelection` (names
                and/or several prefixes). The graph runs whole; its per-node
                outputs keep the selected channels after the host-side left/right
                swap and before any host-side peak finding, so the kept nodes'
                coordinates and scores equal the unfiltered prediction's. The
                output skeleton keeps their edges and symmetries. Needs the
                training config ``sleap-nn export`` writes next to the graph.
            strip_prefix: With ``node_filter``: ``True`` writes the nodes without
                the filter's prefixes, a string strips that prefix. Refused when
                two written names would be the same.
        """
        from sleap_nn.export.metadata import ExportMetadata

        if node_filter is None and strip_prefix not in (None, False):
            raise ValueError("strip_prefix needs a node_filter.")

        resolved_chirality = _resolve_chirality_prior(
            chirality_prior, chirality_view, default=None
        )

        def _check_export_pose_options(layer: Any) -> None:
            _check_pose_only_options(
                layer,
                probpose_threshold=probpose_threshold,
                probpose_vis_threshold=probpose_vis_threshold,
                probpose_drop_occluded=probpose_drop_occluded,
                probpose_score_mode=(
                    None
                    if probpose_score_mode is None
                    else str(probpose_score_mode).lower()
                ),
                probpose_save_metadata=_normalize_probpose_save_metadata(
                    probpose_save_metadata
                ),
                chirality_sign_enforce=(
                    None
                    if chirality_sign_enforce is None
                    else str(chirality_sign_enforce).lower()
                ),
            )

        if isinstance(export_dir, (list, tuple)):
            if len(export_dir) == 0:
                raise ValueError("export_dir sequence must not be empty.")
            if len(export_dir) == 1:
                export_dir = export_dir[0]
            else:
                dirs = [Path(d) for d in export_dir]
                metas = []
                for d in dirs:
                    mp = d / "export_metadata.json"
                    if not mp.exists():
                        raise FileNotFoundError(
                            f"export_metadata.json not found at {mp}. "
                            "Pass directories written by `sleap-nn export`."
                        )
                    _resolve_export_runtime(d, runtime, device)
                    metas.append(ExportMetadata.load(mp))
                resolved_dev = device
                if str(resolved_dev) == "auto":
                    resolved_dev = (
                        "cuda"
                        if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu"
                    )
                if len(dirs) == 2 and {m.model_type for m in metas} == {
                    "centroid",
                    "centered_instance",
                }:
                    if metas[0].model_type == "centroid":
                        c_dir, c_meta = dirs[0], metas[0]
                        p_dir, p_meta = dirs[1], metas[1]
                    else:
                        c_dir, c_meta = dirs[1], metas[1]
                        p_dir, p_meta = dirs[0], metas[0]
                    if getattr(p_meta, "peak_graph", None) is not None:
                        c_rt, c_path = _resolve_export_runtime(c_dir, runtime, device)
                        c_backend = _build_export_backend(c_rt, c_path, device)
                        centroid_layer = _select_export_layer(
                            metadata=c_meta,
                            backend=c_backend,
                            return_confmaps=False,
                            max_instances=max_instances,
                            peak_conf_threshold=peak_conf_threshold,
                            export_dir=c_dir,
                            runtime=c_rt,
                            device=device,
                        )
                        p_rt, p_path = _resolve_export_runtime(p_dir, runtime, device)
                        p_backend = _build_export_backend(p_rt, p_path, device)
                        resolved_pose_thr = (
                            peak_conf_threshold
                            if peak_conf_threshold is not None
                            else (
                                p_meta.peak_threshold
                                if getattr(p_meta, "peak_threshold", None) is not None
                                else 0.2
                            )
                        )
                        pose_layer = _select_export_layer(
                            metadata=p_meta,
                            backend=p_backend,
                            return_confmaps=return_confmaps,
                            max_instances=max_instances,
                            peak_conf_threshold=resolved_pose_thr,
                            export_dir=p_dir,
                            runtime=p_rt,
                            device=device,
                            probpose_threshold=probpose_threshold,
                            probpose_vis_threshold=probpose_vis_threshold,
                            probpose_drop_occluded=probpose_drop_occluded,
                            probpose_score_mode=probpose_score_mode,
                            probpose_save_metadata=probpose_save_metadata,
                            chirality_prior=resolved_chirality,
                            chirality_sign_enforce=chirality_sign_enforce,
                            pose_nms_oks_threshold=pose_nms_oks_threshold,
                            pose_nms_box_iou=pose_nms_box_iou,
                        )
                        raw_crop = getattr(p_meta, "crop_size", None)
                        if raw_crop is None:
                            cfg_p = p_dir / "training_config.yaml"
                            if cfg_p.exists():
                                from omegaconf import OmegaConf

                                from sleap_nn.config.utils import load_saved_config

                                raw_crop = OmegaConf.select(
                                    load_saved_config(cfg_p),
                                    "data_config.preprocessing.crop_size",
                                    default=None,
                                )
                        if raw_crop is None:
                            raise ValueError(
                                f"Cannot compose top-down export: {p_dir} has no "
                                "crop_size in export_metadata.json or training_config.yaml."
                            )
                        if isinstance(raw_crop, int):
                            crop_hw = (int(raw_crop), int(raw_crop))
                        else:
                            crop_hw = (int(raw_crop[0]), int(raw_crop[1]))
                        crop_max_hw = (
                            (p_meta.max_height, p_meta.max_width)
                            if (
                                getattr(p_meta, "max_height", None) is not None
                                or getattr(p_meta, "max_width", None) is not None
                            )
                            else None
                        )
                        layer = TopDownLayer(
                            centroid_layer=centroid_layer,
                            centered_instance_layer=pose_layer,
                            crop_size=crop_hw,
                            crop_max_hw=crop_max_hw,
                            chirality_prior=resolved_chirality,
                        )
                        if node_filter is not None:
                            from sleap_nn.inference.node_filter import (
                                apply_exported_node_filter,
                            )

                            skeleton = apply_exported_node_filter(
                                layer,
                                p_meta.model_type,
                                p_dir,
                                node_filter,
                                strip_prefix,
                            )
                        else:
                            skeleton = _skeleton_from_export(p_dir, p_meta)
                        _cm_cfg, _ch_names = _load_export_chirality_cfg(
                            p_dir,
                            p_meta.model_type,
                            node_filter=node_filter,
                            strip_prefix=strip_prefix,
                        )
                        _attach_chirality_geometry_from_skeleton(
                            layer, skeleton, cm_cfg=_cm_cfg, channel_names=_ch_names
                        )
                        _check_export_pose_options(layer)
                        pair_kwargs: dict = {
                            "layer": layer,
                            "skeleton": skeleton,
                            "batch_size": batch_size,
                            "paf_workers": paf_workers,
                            "model_paths": [str(d) for d in dirs],
                            "device": resolved_dev,
                            "emit_centroid": emit_centroid,
                            "upload_batches": upload_batches,
                            "pinned_decode": pinned_decode,
                            "tensorrt_wait": tensorrt_wait,
                        }
                        if filter_config is not None:
                            pair_kwargs["filter_config"] = filter_config
                        if tracker_config is not None:
                            pair_kwargs["tracker_config"] = tracker_config
                        return cls(**pair_kwargs)
                from sleap_nn.inference.exported_network import FORCE_EXPORT_NETWORK

                _force_token = FORCE_EXPORT_NETWORK.set(True)
                try:
                    return cls.from_model_paths(
                        [str(d) for d in dirs],
                        device=resolved_dev,
                        batch_size=batch_size,
                        peak_threshold=(
                            peak_conf_threshold
                            if peak_conf_threshold is not None
                            else 0.2
                        ),
                        max_instances=max_instances,
                        return_confmaps=return_confmaps,
                        filter_config=filter_config,
                        paf_workers=paf_workers,
                        tracker_config=tracker_config,
                        emit_centroid=emit_centroid,
                        bbox_nms_iou=bbox_nms_iou,
                        bbox_vis_beta=bbox_vis_beta,
                        probpose_threshold=probpose_threshold,
                        probpose_vis_threshold=probpose_vis_threshold,
                        probpose_drop_occluded=probpose_drop_occluded,
                        probpose_score_mode=probpose_score_mode,
                        probpose_save_metadata=probpose_save_metadata,
                        chirality_prior=resolved_chirality,
                        chirality_sign_enforce=chirality_sign_enforce,
                        pose_nms_oks_threshold=pose_nms_oks_threshold,
                        pose_nms_box_iou=pose_nms_box_iou,
                        trim_instances=trim_instances,
                        return_features=return_features,
                        export_runtime=runtime,
                        upload_batches=upload_batches,
                        pinned_decode=pinned_decode,
                        tensorrt_wait=tensorrt_wait,
                        **(
                            {"node_filter": node_filter, "strip_prefix": strip_prefix}
                            if node_filter is not None
                            else {}
                        ),
                    )
                finally:
                    FORCE_EXPORT_NETWORK.reset(_force_token)

        export_dir = Path(export_dir)

        metadata_path = export_dir / "export_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"export_metadata.json not found at {metadata_path}. "
                f"Pass a directory written by `sleap_nn export`."
            )
        _refuse_network_only_export_dir(export_dir, metadata_path)
        metadata = ExportMetadata.load(metadata_path)

        runtime, model_path = _resolve_export_runtime(export_dir, runtime, device)
        backend = _build_export_backend(runtime, model_path, device)

        # Default the runtime peak-confidence threshold to the value baked at
        # export time, falling back to legacy's 0.2 when the metadata carries no
        # baked threshold (matches legacy export inference, #582).
        if peak_conf_threshold is not None:
            resolved_peak_conf = peak_conf_threshold
        else:
            meta_thr = getattr(metadata, "peak_threshold", None)
            resolved_peak_conf = meta_thr if meta_thr is not None else 0.2
        layer = _select_export_layer(
            metadata=metadata,
            backend=backend,
            return_confmaps=return_confmaps,
            max_instances=max_instances,
            min_instance_peaks=min_instance_peaks,
            min_line_scores=min_line_scores,
            peak_conf_threshold=resolved_peak_conf,
            export_dir=export_dir,
            bbox_nms_iou=bbox_nms_iou,
            runtime=runtime,
            device=device,
            bbox_vis_beta=bbox_vis_beta,
            probpose_threshold=probpose_threshold,
            probpose_vis_threshold=probpose_vis_threshold,
            probpose_drop_occluded=probpose_drop_occluded,
            probpose_score_mode=probpose_score_mode,
            probpose_save_metadata=probpose_save_metadata,
            chirality_prior=resolved_chirality,
            chirality_sign_enforce=chirality_sign_enforce,
            pose_nms_oks_threshold=pose_nms_oks_threshold,
            pose_nms_box_iou=pose_nms_box_iou,
            return_features=return_features,
        )

        if node_filter is not None:
            from sleap_nn.inference.node_filter import apply_exported_node_filter

            skeleton = apply_exported_node_filter(
                layer, metadata.model_type, export_dir, node_filter, strip_prefix
            )
        else:
            skeleton = _skeleton_from_export(export_dir, metadata)
        cm_cfg, ch_names = _load_export_chirality_cfg(
            export_dir,
            metadata.model_type,
            node_filter=node_filter,
            strip_prefix=strip_prefix,
        )
        _attach_chirality_geometry_from_skeleton(
            layer, skeleton, cm_cfg=cm_cfg, channel_names=ch_names
        )
        _check_export_pose_options(layer)
        kwargs: dict = {
            "layer": layer,
            "skeleton": skeleton,
            "batch_size": batch_size,
            "paf_workers": paf_workers,
            "model_paths": [str(export_dir)],
            "device": device,
            "emit_centroid": emit_centroid,
            "upload_batches": upload_batches,
            "pinned_decode": pinned_decode,
            "tensorrt_wait": tensorrt_wait,
        }
        if filter_config is not None:
            kwargs["filter_config"] = filter_config
        if tracker_config is not None:
            kwargs["tracker_config"] = tracker_config
        return cls(**kwargs)

    # ──────────────────────────────────────────────────────────────────
    # Source dispatch: sio.Video / sio.Labels / str / Provider
    # ──────────────────────────────────────────────────────────────────

    def _needs_gt_instances(self) -> bool:
        """Whether the configured layer consumes ground-truth instances.

        GT-fallback layers (``CentroidLayer(use_gt_centroids=True)`` /
        ``CenteredInstanceLayer(use_gt_peaks=True)``) require frames that carry
        user instances, so a ``.slp`` source must be restricted to labeled
        frames. The normal (real-model) path predicts ALL frames, matching the
        legacy ``LabelsReader`` default (#530 audit: new flow wrongly defaulted
        to labeled-only).
        """
        layer = self.layer
        candidates = [layer]
        for sub in ("centroid_layer", "centered_instance_layer"):
            inner = getattr(layer, sub, None)
            if inner is not None:
                candidates.append(inner)
        return any(
            getattr(c, "use_gt_centroids", False) or getattr(c, "use_gt_peaks", False)
            for c in candidates
        )

    def _gt_box_fn(self, labels: Any) -> Optional[Any]:
        """Per-instance GT box rule for a GT-box layer, else ``None``.

        A box-scaled centered-instance model run without a detector crops GT
        boxes; they must be derived as its training boxes were
        (:func:`~sleap_nn.data.bboxes.instance_crop_bbox` with the model's
        ``bbox_source`` resolved on these labels, and its ``bbox_padding``).
        """
        stage_1 = getattr(self.layer, "centroid_layer", None)
        spec = getattr(self.layer, "bbox_crop", None)
        if not getattr(stage_1, "use_gt_boxes", False):
            return None
        from sleap_nn.data.bboxes import instance_crop_bbox, resolve_bbox_source

        if spec is not None:
            source = resolve_bbox_source(labels, spec.bbox_source)
            padding = spec.bbox_padding
        else:
            # A fixed-crop model seeded with GT boxes (`boxes="gt"`): its crops
            # center on the boxes, so take the labels' own boxes when they have
            # them.
            source = resolve_bbox_source(labels, "auto")
            padding = stage_1.gt_bbox_padding

        from sleap_nn.data.providers import (
            has_legacy_hidden_points,
            without_hidden_coordinates,
        )

        # Old-layout files: hidden points' stored coordinates are stale, so boxes
        # taken from keypoints ignore them, as in training (the labels stay
        # unchanged). A box or mask linked to the instance is used as it is.
        stale = has_legacy_hidden_points(labels)

        def box_fn(lf, inst):
            if stale and (
                source == "instances" or not _has_linked_box(lf, inst, source)
            ):
                return instance_crop_bbox(
                    lf, without_hidden_coordinates(inst), "instances", padding
                )
            return instance_crop_bbox(lf, inst, source, padding)

        return box_fn

    def _attach_gt_box_fn(self, provider: Any, labels: Any = None) -> None:
        """Give a labels provider built elsewhere this model's GT-box rule.

        A ``LabelsProvider`` built here gets ``instance_box_fn`` at construction. One
        built by the caller (the command line builds its own for the ``.slp`` frame
        filters, e.g. ``--only_labeled_frames``) or by a ``VideoSelection`` has none,
        and the GT-box stage would then fall back to tight keypoint boxes, ignoring
        the labels' own boxes and the model's box settings. A rule the caller set is
        kept; one set here is replaced when the provider is reused with another
        predictor. A layer that does not crop GT boxes sets none.

        Such a provider is also scoped as one built here is: GT boxes come from user
        instances only, so of the frames it selected only those with user instances
        run (a predicted instance is never taken as a GT box, and a frame without
        user instances is skipped instead of stopping the run).

        Args:
            provider: The provider about to be iterated (or its sub-providers).
            labels: The labels the box source is resolved on (default: the
                provider's own).
        """
        from sleap_nn.inference.providers import LabelsProvider

        stage_1 = getattr(self.layer, "centroid_layer", None)
        crops_gt_boxes = bool(getattr(stage_1, "use_gt_boxes", False))
        for sub in getattr(provider, "providers", None) or [provider]:
            if not isinstance(sub, LabelsProvider):
                continue
            skipped = sub._scope_to_user_instances(crops_gt_boxes)
            if skipped:
                logger.warning(
                    "This model crops ground-truth boxes, which come from user "
                    f"instances only: {skipped} of {skipped + sub.num_frames()} "
                    "selected frame(s) have no user instances and are skipped."
                )
            current = sub.instance_box_fn
            if current is None or getattr(current, "_set_by_predictor", False):
                box_fn = self._gt_box_fn(sub._sio_labels if labels is None else labels)
                if box_fn is not None:
                    box_fn._set_by_predictor = True
                sub.instance_box_fn = box_fn

    def _uses_given_boxes(self) -> bool:
        """Whether stage 1 reads each frame's given boxes (``boxes="given"``)."""
        stage_1 = getattr(self.layer, "centroid_layer", None)
        return bool(getattr(stage_1, "use_given_boxes", False))

    def _frame_box_fn(self) -> Optional[Any]:
        """Per-frame box source of a given-box stage 1, else ``None``."""
        if not self._uses_given_boxes():
            return None
        from sleap_nn.inference.providers import predicted_frame_boxes

        return predicted_frame_boxes

    def _preprocess_provenance_params(self) -> dict:
        """The scale/crop_size actually used for this run, for provenance.

        Best-effort and defensive -- provenance must never break inference, so
        every lookup falls back to omitting the field rather than raising.
        Topdown-family layers (``TopDownLayer`` and its ``TopDownSegmentation``/
        ``TopDownMultiClass`` subclasses) have two independently-scaled stages,
        so both are recorded distinctly rather than collapsing to one shared
        "scale" the way the training-config's own baked-in value might suggest.
        """
        layer = getattr(self.layer, "inner", self.layer)  # unwrap Tiled* wrappers
        centroid_layer = getattr(layer, "centroid_layer", None)
        instance_layer = getattr(layer, "centered_instance_layer", None)
        if centroid_layer is None and instance_layer is None:
            return {
                "scale": getattr(
                    getattr(layer, "preprocess_config", None), "scale", None
                )
            }
        params: dict = {}
        if centroid_layer is not None:
            params["centroid_scale"] = getattr(
                getattr(centroid_layer, "preprocess_config", None), "scale", None
            )
        if instance_layer is not None:
            params["instance_scale"] = getattr(
                getattr(instance_layer, "preprocess_config", None), "scale", None
            )
        crop_size = getattr(layer, "crop_size", None)
        if crop_size is not None:
            params["crop_size"] = crop_size
        return params

    def _build_inference_provenance(
        self,
        *,
        source: Any,
        start_time: Any,
        end_time: Any,
        n_frames: int,
        inference_params: dict,
    ) -> dict:
        """Provenance dict for the saved/returned Labels (#530 gap fix)."""
        from sleap_nn.inference.provenance import (
            _add_part_exports,
            _describe_exported_runtimes,
            build_inference_provenance,
        )

        tracking_params = (
            tracker_config_params(self.tracker_config)
            if self.tracker_config is not None
            else None
        )
        provenance = build_inference_provenance(
            model_paths=self.model_paths,
            model_type=type(self.layer).__name__,
            device=self.device,
            start_time=start_time,
            end_time=end_time,
            input_path=source if isinstance(source, str) else None,
            frames_processed=n_frames,
            inference_params=inference_params,
            tracking_params=tracking_params,
        )
        try:
            exported = _describe_exported_runtimes(self.layer)
            part = getattr(self.part_stage, "part_predictor", None)
            part_exported = _describe_exported_runtimes(part.layer) if part else []
        except Exception:  # noqa: BLE001 -- provenance must never fail a run
            exported, part_exported = [], []
        if exported:
            # Which runtime and precision each exported graph actually ran.
            provenance["exported_models"] = exported
        try:
            part = getattr(self.part_stage, "part_predictor", None)
            autocast = _autocast_precision_used(
                self.layer, part.layer if part is not None else None
            )
        except Exception:  # noqa: BLE001 -- provenance must never fail a run
            autocast = None
        if autocast is not None:
            # `precision="bf16"` / `"fp16"` on CUDA: the checkpoint models ran
            # under autocast (no key for fp32, the default).
            provenance["autocast_precision"] = autocast
        _add_part_exports(provenance, part_exported)  # a streaming --part_model
        return provenance

    @staticmethod
    def _describe_source(source: Any) -> str:
        """Best-effort human label for a prediction source (#610)."""
        if isinstance(source, str):
            return source
        from sleap_nn.inference.providers import VideoSelection

        if isinstance(source, VideoSelection):
            fn = source.video.filename
            fn = fn[0] if isinstance(fn, list) and fn else fn
            return f"{fn} (video_index={source.video_index})"
        filename = getattr(source, "filename", None)
        if filename:
            return str(filename)
        return type(source).__name__

    def _log_inference_start(
        self, source: Any, provider: "Provider", videos: Optional[list]
    ) -> None:
        """Log a one-line spin-up record of the source being processed (#610)."""
        n_frames = _safe_num_frames(provider)
        parts = [
            f"source={self._describe_source(source)}",
            f"frames={n_frames if n_frames >= 0 else '?'}",
            f"videos={len(videos) if videos else 1}",
        ]
        sio_video = getattr(provider, "_sio_video", None)
        if sio_video is not None:
            try:
                shape = tuple(sio_video.shape)  # (N, H, W, C)
                if len(shape) == 4:
                    parts.append(f"shape={shape[1]}x{shape[2]}x{shape[3]}")
            except Exception:  # pragma: no cover — metadata best-effort
                pass
            fps = getattr(sio_video, "fps", None)
            if fps:
                parts.append(f"fps={fps}")
        parts.append(f"tracking={self.tracker_config is not None}")
        logger.info("Starting inference | " + " | ".join(parts))

    def _log_filter_config(self) -> None:
        """Log which post-inference filters are active, with their values.

        Matches legacy ``run_inference``'s per-filter confirmation messages
        -- useful for confirming a filter flag actually took effect (silent
        no-ops here have bitten us before, see #715/#716/#717).
        """
        cfg = self.filter_config
        if cfg.min_visible_nodes > 0 or cfg.min_visible_node_fraction > 0.0:
            logger.info(
                f"Filtered instances by node count: "
                f"min_visible_nodes={cfg.min_visible_nodes}, "
                f"min_visible_node_fraction={cfg.min_visible_node_fraction}"
            )
        if cfg.min_mean_node_score > 0.0 or cfg.min_instance_score > 0.0:
            logger.info(
                f"Filtered instances by confidence: "
                f"min_mean_node_score={cfg.min_mean_node_score}, "
                f"min_instance_score={cfg.min_instance_score}"
            )
        if cfg.overlapping:
            logger.info(
                f"Filtered overlapping instances with "
                f"{cfg.overlapping_method.upper()} threshold: "
                f"{cfg.overlapping_threshold}"
            )

    def _log_inference_summary(
        self,
        *,
        n_frames: int,
        elapsed_s: float,
        output: Optional[str] = None,
        n_objects: Optional[int] = None,
        object_label: str = "instances",
    ) -> None:
        """Log a one-line post-run summary (#610).

        ``n_objects`` (instances or masks) is optional — the streaming path
        drops per-frame objects, so it reports frames/throughput only.
        """
        fps = n_frames / elapsed_s if elapsed_s > 0 else 0.0
        parts = [f"frames={n_frames}"]
        if n_objects is not None:
            mean = n_objects / n_frames if n_frames > 0 else 0.0
            parts.append(f"{object_label}={n_objects} ({mean:.2f}/frame)")
        parts += [
            f"elapsed={elapsed_s:.1f}s",
            f"throughput={fps:.1f} fps",
            f"tracking={self.tracker_config is not None}",
        ]
        if output:
            parts.append(f"output={output}")
        logger.info("Inference complete | " + " | ".join(parts))

    def _make_provider(
        self,
        source: Any,
        frames: Optional[List[int]] = None,
        group_by_shape: bool = False,
        fit: Optional[FrameFit] = None,
        **provider_kwargs: Any,
    ) -> tuple["Provider", Optional[List["sio.Video"]]]:
        """Wrap a source into a ``Provider`` + extract videos for label packaging.

        Returns ``(provider, videos)`` where ``videos`` is a list of
        ``sio.Video`` when derivable from the source, else ``None``.
        ``group_by_shape`` and ``fit`` are forwarded to a ``LabelsProvider`` built
        here (``.slp`` path or ``sio.Labels`` source); other providers ignore
        them.
        """
        import sleap_io as sio

        from sleap_nn.inference.providers import (
            LabelsProvider,
            NumpyProvider,
            VideoProvider,
            VideoSelection,
        )

        if self._uses_given_boxes():
            # Given boxes ride on the frames of a labels source.
            if isinstance(source, LabelsProvider):
                if source.frame_box_fn is None:
                    source.frame_box_fn = self._frame_box_fn()
            elif not (
                isinstance(source, sio.Labels)
                or (isinstance(source, str) and source.endswith(".slp"))
            ):
                raise ValueError(
                    "A top-down model seeded from given boxes reads them from the "
                    "frames of a .slp / sio.Labels source (PredictedBoundingBox); "
                    f"got a {type(source).__name__} source."
                )

        if isinstance(source, VideoSelection):
            # Resolved here, not by the caller, because only the Predictor knows
            # whether its layer needs GT instances (which restricts the
            # selection to user-labeled frames).
            provider = source.to_provider(
                batch_size=self.batch_size,
                needs_gt_instances=self._needs_gt_instances(),
            )
            self._attach_gt_box_fn(provider, source.labels)
            return provider, source.videos

        if isinstance(source, (np.ndarray, torch.Tensor)):
            # In-memory frame stack ``(N, H, W, C)`` — the batch-oriented analog
            # of the realtime ``layer.predict`` path. Route to ``NumpyProvider``;
            # a raw array is not a video file, so ``VideoProvider`` raised
            # "Unknown video file type", and a bare tensor would otherwise be
            # mistaken for a ``Provider`` by the ``__iter__`` branch below.
            # ``frames`` (if given) labels the per-frame indices on the output.
            provider = NumpyProvider(
                images=source,
                batch_size=self.batch_size,
                frame_indices=(
                    np.asarray(frames, dtype=np.int64) if frames is not None else None
                ),
                **provider_kwargs,
            )
            return provider, None

        if isinstance(source, str):
            if source.endswith(".slp"):
                # Load once so we can both build the provider AND attach the
                # real videos to the output Labels — legacy parity: predicted
                # frames must reference the source video, not be dropped
                # (#530 audit: .slp path returned videos=None).
                labels = sio.load_slp(source)
                provider_kwargs.setdefault(
                    "only_labeled_frames", self._needs_gt_instances()
                )
                provider_kwargs.setdefault("instance_box_fn", self._gt_box_fn(labels))
                provider_kwargs.setdefault("frame_box_fn", self._frame_box_fn())
                provider = LabelsProvider(
                    labels=labels,
                    batch_size=self.batch_size,
                    frames=frames,
                    group_by_shape=group_by_shape,
                    fit=fit,
                    **provider_kwargs,
                )
                return provider, (list(labels.videos) if labels.videos else None)
            video = sio.Video(source)
            provider = VideoProvider(
                video=source,
                batch_size=self.batch_size,
                frames=frames,
                **provider_kwargs,
            )
            return provider, [video]

        if isinstance(source, sio.Video):
            provider = VideoProvider(
                video=source,
                batch_size=self.batch_size,
                frames=frames,
                **provider_kwargs,
            )
            return provider, [source]

        if isinstance(source, sio.Labels):
            provider_kwargs.setdefault(
                "only_labeled_frames", self._needs_gt_instances()
            )
            provider_kwargs.setdefault("instance_box_fn", self._gt_box_fn(source))
            provider_kwargs.setdefault("frame_box_fn", self._frame_box_fn())
            provider = LabelsProvider(
                labels=source,
                batch_size=self.batch_size,
                frames=frames,
                group_by_shape=group_by_shape,
                fit=fit,
                **provider_kwargs,
            )
            videos = list(source.videos) if source.videos else None
            return provider, videos

        if isinstance(source, (list, tuple)):
            # Multi-source input: predict([v1, v2, v3]) -> one merged Labels with
            # monotonically increasing per-frame video_indices (#582). Recurse to
            # reuse per-type dispatch, then concatenate. Per-source frame
            # selection is not expressible for a flat list, so `frames` is not
            # applied here (build providers explicitly if you need it).
            from sleap_nn.inference.providers import MultiVideoProvider

            if len(source) == 0:
                raise ValueError("predict() received an empty list of sources.")
            sub_providers: list = []
            all_videos: list = []
            video_offsets: list = []
            for sub in source:
                sub_provider, sub_videos = self._make_provider(sub, **provider_kwargs)
                sub_providers.append(sub_provider)
                # Each source starts at the current end of the merged video
                # list; its own (possibly multi-video) indices are offset by
                # this. Substitute a placeholder when a sub-source has no
                # derivable video so frames never reference a None video
                # (unserializable) — matches the writer's placeholder.
                video_offsets.append(len(all_videos))
                if sub_videos:
                    all_videos.extend(sub_videos)
                else:
                    all_videos.append(sio.Video(filename="unknown", backend=None))
            return (
                MultiVideoProvider(
                    providers=sub_providers, video_offsets=video_offsets
                ),
                all_videos,
            )

        if hasattr(source, "__iter__"):
            # A pre-built Provider. Recover its source videos (when it exposes
            # them) so predicted frames reference the real Video, matching the
            # str/sio.Video/sio.Labels branches above (#530). Without this the
            # output Labels carries a None-placeholder video and sio.Labels.save
            # crashes walking video.backend — hit whenever the CLI wraps the
            # input in a LabelsProvider for --only_suggested_frames /
            # --exclude_user_labeled / --video_index etc. (#699).
            self._attach_gt_box_fn(source)
            provider_videos = getattr(source, "videos", None)
            return source, (list(provider_videos) if provider_videos else None)

        raise TypeError(
            f"Unsupported source type: {type(source).__name__}. "
            f"Pass an sio.Video, sio.Labels, file path string, or a Provider."
        )

    @staticmethod
    def retrack(
        labels: "sio.Labels",
        tracker_config: TrackerConfig,
        clean_empty_frames: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> "sio.Labels":
        """Retrack an existing ``sio.Labels`` without running inference.

        Pure tracking -- useful when you already have predicted instances
        in a ``.slp`` and just want to (re)apply a tracker. A fresh tracker
        runs over each video's frames; post-tracking cleanup (cull /
        connect-single-breaks) is applied per ``tracker_config``.

        Args:
            labels: A ``sio.Labels`` whose ``predicted_instances`` are
                tracked. Tracked IN PLACE and returned, not copied (see
                :func:`~sleap_nn.inference.tracking.apply_tracking`); pass
                ``labels.copy()`` to keep the input, e.g. when retracking one
                file with several settings.
            tracker_config: :class:`TrackerConfig` to drive the tracker.
            clean_empty_frames: When ``True``, drop empty frames from
                the result (matches ``--no_empty_frames``).
            progress_callback: Optional ``(processed_frames, total_frames)``
                callback invoked after each frame is tracked.

        Returns:
            ``labels`` itself, with tracks attached.
        """
        out = apply_tracking(labels, tracker_config, progress_callback)
        if clean_empty_frames:
            out.clean(frames=True, skeletons=False)
        return out

    # ──────────────────────────────────────────────────────────────────
    # Synchronous: returns Outputs list or sio.Labels
    # ──────────────────────────────────────────────────────────────────

    def predict(
        self,
        source: Any,
        *,
        make_labels: bool = True,
        frames: Optional[List[int]] = None,
        skeleton: Optional["sio.Skeleton"] = None,
        videos: Optional[List["sio.Video"]] = None,
        clean_empty_frames: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        tracking_progress_callback: Optional[Callable[[int, int], None]] = None,
        peak_threshold: Optional[float] = None,
        centroid_threshold: Optional[float] = None,
        keypoint_threshold: Optional[float] = None,
        max_instances: Optional[int] = None,
        integral_refinement: Optional[str] = None,
        integral_patch_size: Optional[int] = None,
        bbox_vis_beta: Optional[float] = None,
        probpose_threshold: Optional[float] = None,
        probpose_vis_threshold: Optional[float] = None,
        probpose_drop_occluded: Optional[bool] = None,
        probpose_score_mode: Optional[str] = None,
        probpose_save_metadata: Optional[Union[bool, str]] = None,
        chirality_prior: Optional[str] = None,
        chirality_view: Optional[str] = None,
        chirality_sign_enforce: Optional[str] = None,
        pose_nms_oks_threshold: Optional[float] = None,
        pose_nms_box_iou: Optional[float] = None,
        return_confmaps: Optional[bool] = None,
        return_crops: Optional[bool] = None,
        return_pafs: Optional[bool] = None,
        return_paf_graph: Optional[bool] = None,
        return_class_maps: Optional[bool] = None,
        return_class_vectors: Optional[bool] = None,
        return_features: Optional[bool] = None,
    ) -> Union[List[Outputs], "sio.Labels"]:
        """Run inference on a source.

        Args:
            source: ``sio.Video``, ``sio.Labels``, video path string, or
                a pre-built :class:`Provider`. When a non-Provider source
                is given, a provider is auto-constructed using
                ``self.batch_size``.
            make_labels: When ``True`` (the default), return a
                ``sio.Labels``. Set to ``False`` for a raw
                ``List[Outputs]``.
            frames: Frame indices to predict on. Only used when ``source``
                is an ``sio.Video`` or video path.
            skeleton: ``sio.Skeleton`` for label conversion. Falls back to
                ``self.skeleton`` when ``None``.
            videos: Optional list of ``sio.Video`` indexed by
                ``video_indices`` for label conversion. Auto-derived from
                the source when possible.
            clean_empty_frames: When ``True`` and ``make_labels=True``,
                drop ``LabeledFrame``s with no instances from the
                returned ``sio.Labels``.
            progress_callback: Optional ``(processed_frames, total_frames)``
                callback invoked after each batch. Counts are in frames
                (batch-size-invariant); ``total_frames`` is ``-1`` when the
                provider can't report its length up front.
            tracking_progress_callback: Optional
                ``(processed_frames, total_frames)`` callback invoked
                after each frame during tracking.
            peak_threshold: Override peak threshold for all stages. For
                per-stage control on top-down models, use
                ``centroid_threshold`` / ``keypoint_threshold`` instead.
            centroid_threshold: Override peak threshold for the centroid
                stage only (top-down models).
            keypoint_threshold: Override peak threshold for the centered-
                instance stage only (top-down models).
            max_instances: Override max instances per frame.
            integral_refinement: Override the refinement (``"auto"``,
                ``"dark"``, ``"integral"``, ``"local"`` or ``"none"``; see
                :meth:`from_model_paths`). ``None`` keeps the construction-time
                value.
            integral_patch_size: Override integral refinement patch size.
            bbox_vis_beta: Override keypoint DETR visibility rescoring exponent.
            probpose_threshold: Override ProbPose in-crop keypoint threshold.
            probpose_vis_threshold: Override ProbPose visibility threshold for
                ``PredictedInstance.points["visible"]``.
            probpose_drop_occluded: Override whether occluded keypoints are dropped to ``NaN``.
            probpose_score_mode: Override point score mode (``"peak"``, ``"in_crop"``,
                ``"visible"``, or ``"peak_x_in_crop"``).
            probpose_save_metadata: Override ``PredictedInstance.metadata`` persistence
                (``"none"``, ``"eoks"``, ``"all"``, or ``bool``).
            chirality_prior: Override view-factored chirality handedness prior
                (``"auto"``, ``"positive"``, or ``"negative"``).
            chirality_view: CLI alias for ``chirality_prior``.
            chirality_sign_enforce: Override post-hoc 2D handedness sign guard
                (``"none"``, ``"positive"``, or ``"negative"``).
            pose_nms_oks_threshold: Override Stage-2 Pose-OKS duplicate NMS threshold.
            pose_nms_box_iou: Override Stage-2 Pose-OKS box-IoU threshold.
            return_confmaps: Override whether to return confidence maps.
            return_crops: Override whether to return per-instance crops
                (top-down only).
            return_pafs: Override whether to return part-affinity fields
                (bottom-up).
            return_paf_graph: Override whether to return the PAF graph
                (bottom-up).
            return_class_maps: Override whether to return class maps
                (multi-class bottom-up).
            return_class_vectors: Override whether to return class vectors
                (multi-class top-down).
            return_features: Override whether to return DETR
                ``pred_query_features`` on ``Outputs``.

        Returns:
            ``sio.Labels`` (default) or ``List[Outputs]`` (when
            ``make_labels=False``).
        """
        from datetime import datetime

        # Tracking operates on sio.PredictedInstance objects; centroid emission
        # (emit_centroid != 'instance') puts predictions in LabeledFrame.centroids
        # as sio.PredictedCentroid, which the tracker would silently drop. Fail
        # fast rather than lose data.
        if self.tracker_config is not None and self.emit_centroid != "instance":
            raise ValueError(
                "Tracking is incompatible with emit_centroid="
                f"{self.emit_centroid!r}: the tracker operates on "
                "sio.PredictedInstance objects, but this mode emits "
                "sio.PredictedCentroid objects (in LabeledFrame.centroids) that "
                "would be dropped. Use emit_centroid='instance' (the default) "
                "for tracking."
            )

        # A bounding-box detector (bbox_*) emits sio.PredictedBoundingBox objects
        # to LabeledFrame.bboxes and no pose; apply_tracking detects the box-only
        # labels and tracks the boxes by box IoU, so tracking is supported.

        # Segmentation emits sio.PredictedSegmentationMask objects to
        # LabeledFrame.masks; apply_tracking auto-detects the mask-only labels
        # and tracks them by pixel mask-IoU (#619), so tracking is supported.

        # A whole-frame detector reads its frames already fitted to the model
        # input, so batches fill whatever the frame sizes. Otherwise frames of
        # one size are batched together. Both read one video after the other, and
        # the `to_labels` output is put back in source order below (the raw
        # outputs are not, so fitted frames keep their order for those).
        fit = self._frame_fit()
        provider, auto_videos = self._make_provider(
            source,
            frames=frames,
            group_by_shape=fit is None or make_labels,
            fit=fit,
        )
        if videos is None:
            videos = auto_videos

        self._log_inference_start(source, provider, videos)
        self._log_filter_config()
        _prov_start = datetime.now()
        layer = self._scoped_postprocess_layer(
            peak_threshold=peak_threshold,
            centroid_threshold=centroid_threshold,
            keypoint_threshold=keypoint_threshold,
            max_instances=max_instances,
            integral_refinement=integral_refinement,
            integral_patch_size=integral_patch_size,
            bbox_vis_beta=bbox_vis_beta,
            probpose_threshold=probpose_threshold,
            probpose_vis_threshold=probpose_vis_threshold,
            probpose_drop_occluded=probpose_drop_occluded,
            probpose_score_mode=probpose_score_mode,
            probpose_save_metadata=probpose_save_metadata,
            chirality_prior=chirality_prior,
            chirality_view=chirality_view,
            chirality_sign_enforce=chirality_sign_enforce,
            pose_nms_oks_threshold=pose_nms_oks_threshold,
            pose_nms_box_iou=pose_nms_box_iou,
            return_confmaps=return_confmaps,
            return_crops=return_crops,
            return_pafs=return_pafs,
            return_paf_graph=return_paf_graph,
            return_class_maps=return_class_maps,
            return_class_vectors=return_class_vectors,
            return_features=return_features,
        )
        if self.part_stage is not None:
            self.part_stage.reset()
        from sleap_nn.inference.preview import PreviewCollector

        preview_collector = PreviewCollector()
        _preview_token = _ACTIVE_PREVIEW_COLLECTOR.set(preview_collector)
        try:
            outputs_list = list(
                self._batch_iter(provider, progress_callback, layer=layer)
            )
        finally:
            _ACTIVE_PREVIEW_COLLECTOR.reset(_preview_token)
        _prov_end = datetime.now()

        if not make_labels:
            if self.tracker_config is not None:
                raise ValueError(
                    "tracker_config requires make_labels=True; the tracker "
                    "operates on sio.PredictedInstance objects."
                )
            return outputs_list
        if skeleton is not None:
            self.skeleton = skeleton
        # An `embedding` model emits appearance vectors, not poses or masks, so
        # nothing packages them into a `sio.Labels` -- `make_labels=True` returned
        # an EMPTY Labels and looked like a model that predicted nothing. The CLI
        # routes this to the .h5 writer; say so here too, since the Python API can
        # reach it directly.
        if self._is_embedding_layer():
            raise ValueError(
                "make_labels=True is not supported for an `embedding` (re-ID) "
                "model: it predicts appearance vectors, and this path has nothing "
                "to attach them to. Use "
                "`sleap_nn.inference.embedding.predict_embeddings_to_slp(...)` "
                "(or `sleap-nn predict --save_embeddings slp`), which attaches each "
                "vector to its source detection via `sio.Embedding`, or pass "
                "`make_labels=False` for the raw `Outputs`."
            )
        if (
            self.skeleton is None
            and not self._is_segmentation_layer()
            and not self._is_bbox_layer()
        ):
            raise ValueError(
                "make_labels=True requires a skeleton. Either pass "
                "`skeleton=...` or build the Predictor via Predictor.from_model_paths() "
                "which sets it automatically from the training config."
            )
        labels = self.to_labels(
            outputs_list,
            videos=videos,
            keep_empty_frames=True,
        )
        _restore_source_order(
            labels, videos, getattr(provider, "source_positions", None)
        )
        if self.tracker_config is not None:
            if getattr(self.part_stage, "body_skeleton", None) is not None:
                # Streamed part points are in `labels`: track on the pose nodes
                # only, as two passes do (they track before the part stage).
                from sleap_nn.inference.keypoint_crops import track_on_body_nodes

                labels = track_on_body_nodes(
                    labels,
                    self.part_stage.body_skeleton,
                    self.tracker_config,
                    tracking_progress_callback,
                )
            else:
                labels = apply_tracking(
                    labels, self.tracker_config, tracking_progress_callback
                )
        if clean_empty_frames:
            labels.clean(frames=True, skeletons=False)
        provenance = self._build_inference_provenance(
            source=source,
            start_time=_prov_start,
            end_time=_prov_end,
            n_frames=len(labels.labeled_frames),
            inference_params={
                "peak_threshold": peak_threshold,
                "centroid_threshold": centroid_threshold,
                "keypoint_threshold": keypoint_threshold,
                "max_instances": max_instances,
                "integral_refinement": integral_refinement,
                "integral_patch_size": integral_patch_size,
                "batch_size": self.batch_size,
                **self._preprocess_provenance_params(),
            },
        )
        # Keep the record a MOT / identity-linking run wrote (apply_tracking).
        from sleap_nn.inference.provenance import carry_tracking_record

        labels.provenance = carry_tracking_record(
            provenance, labels, self.tracker_config
        )

        # Attach a single downscaled preview frame captured in-memory during
        # inference so saved linked .slp files include /preview with zero extra
        # video decoding (no-op on older sleap-io without PreviewFrame).
        if hasattr(labels, "preview_frames") and not labels.preview_frames:
            labels.preview_frames = preview_collector.to_preview_frames(labels.videos)

        # Post-run summary (#610). Segmentation emits masks (LabeledFrame.masks);
        # everything else emits instances (LabeledFrame.instances).
        n_lf = len(labels.labeled_frames)
        if self._is_segmentation_layer():
            n_objects = sum(
                len(getattr(lf, "masks", None) or []) for lf in labels.labeled_frames
            )
            object_label = "masks"
        elif self._is_bbox_layer():
            n_objects = sum(len(lf.bboxes) for lf in labels.labeled_frames)
            object_label = "boxes"
        else:
            n_objects = sum(len(lf.instances) for lf in labels.labeled_frames)
            object_label = "instances"
        self._log_inference_summary(
            n_frames=n_lf,
            elapsed_s=(_prov_end - _prov_start).total_seconds(),
            n_objects=n_objects,
            object_label=object_label,
        )
        return labels

    # ──────────────────────────────────────────────────────────────────
    # Streaming: yields one Outputs at a time
    # ──────────────────────────────────────────────────────────────────

    def predict_streaming(
        self,
        source: Any,
        *,
        frames: Optional[List[int]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        peak_threshold: Optional[float] = None,
        centroid_threshold: Optional[float] = None,
        keypoint_threshold: Optional[float] = None,
        max_instances: Optional[int] = None,
        integral_refinement: Optional[str] = None,
        integral_patch_size: Optional[int] = None,
        bbox_vis_beta: Optional[float] = None,
        probpose_threshold: Optional[float] = None,
        probpose_vis_threshold: Optional[float] = None,
        probpose_drop_occluded: Optional[bool] = None,
        probpose_score_mode: Optional[str] = None,
        probpose_save_metadata: Optional[Union[bool, str]] = None,
        chirality_prior: Optional[str] = None,
        chirality_view: Optional[str] = None,
        chirality_sign_enforce: Optional[str] = None,
        pose_nms_oks_threshold: Optional[float] = None,
        pose_nms_box_iou: Optional[float] = None,
        return_confmaps: Optional[bool] = None,
        return_crops: Optional[bool] = None,
        return_pafs: Optional[bool] = None,
        return_paf_graph: Optional[bool] = None,
        return_class_maps: Optional[bool] = None,
        return_class_vectors: Optional[bool] = None,
        return_features: Optional[bool] = None,
    ) -> Iterator[Outputs]:
        """Yield one ``Outputs`` per batch from ``source``.

        Args:
            source: ``sio.Video``, ``sio.Labels``, video path string, or
                a pre-built :class:`Provider`.
            frames: Frame indices (only for video sources).
            progress_callback: Optional ``(processed_frames, total_frames)``
                callback.
            peak_threshold: Override peak threshold for all stages.
            centroid_threshold: Override centroid stage threshold (top-down).
            keypoint_threshold: Override centered-instance threshold (top-down).
            max_instances: Override max instances per frame.
            integral_refinement: Override the refinement (``"auto"``,
                ``"dark"``, ``"integral"``, ``"local"`` or ``"none"``; see
                :meth:`from_model_paths`). ``None`` keeps the construction-time
                value.
            integral_patch_size: Override integral refinement patch size.
            bbox_vis_beta: Override keypoint DETR visibility rescoring exponent.
            probpose_threshold: Override ProbPose in-crop keypoint threshold.
            probpose_vis_threshold: Override ProbPose visibility threshold for
                ``PredictedInstance.points["visible"]``.
            probpose_drop_occluded: Override whether occluded keypoints are dropped to ``NaN``.
            probpose_score_mode: Override point score mode (``"peak"``, ``"in_crop"``,
                ``"visible"``, or ``"peak_x_in_crop"``).
            probpose_save_metadata: Override ``PredictedInstance.metadata`` persistence
                (``"none"``, ``"eoks"``, ``"all"``, or ``bool``).
            chirality_prior: Override view-factored chirality handedness prior
                (``"auto"``, ``"positive"``, or ``"negative"``).
            chirality_view: CLI alias for ``chirality_prior``.
            chirality_sign_enforce: Override post-hoc 2D handedness sign guard
                (``"none"``, ``"positive"``, or ``"negative"``).
            pose_nms_oks_threshold: Override Stage-2 Pose-OKS duplicate NMS threshold.
            pose_nms_box_iou: Override Stage-2 Pose-OKS box-IoU threshold.
            return_confmaps: Override whether to return confidence maps.
            return_crops: Override whether to return per-instance crops
                (top-down only).
            return_pafs: Override whether to return part-affinity fields
                (bottom-up).
            return_paf_graph: Override whether to return the PAF graph
                (bottom-up).
            return_class_maps: Override whether to return class maps
                (multi-class bottom-up).
            return_class_vectors: Override whether to return class vectors
                (multi-class top-down).
            return_features: Override whether to return DETR
                ``pred_query_features`` on ``Outputs``.
        """
        if self.tracker_config is not None:
            raise ValueError(
                "tracker_config is not supported on predict_streaming / "
                "predict_to_file. End-of-stream tracker cleanup needs the "
                "full LabeledFrame list; use predict() instead."
            )
        provider, _ = self._make_provider(source, frames=frames)
        layer = self._scoped_postprocess_layer(
            peak_threshold=peak_threshold,
            centroid_threshold=centroid_threshold,
            keypoint_threshold=keypoint_threshold,
            max_instances=max_instances,
            integral_refinement=integral_refinement,
            integral_patch_size=integral_patch_size,
            bbox_vis_beta=bbox_vis_beta,
            probpose_threshold=probpose_threshold,
            probpose_vis_threshold=probpose_vis_threshold,
            probpose_drop_occluded=probpose_drop_occluded,
            probpose_score_mode=probpose_score_mode,
            probpose_save_metadata=probpose_save_metadata,
            chirality_prior=chirality_prior,
            chirality_view=chirality_view,
            chirality_sign_enforce=chirality_sign_enforce,
            pose_nms_oks_threshold=pose_nms_oks_threshold,
            pose_nms_box_iou=pose_nms_box_iou,
            return_confmaps=return_confmaps,
            return_crops=return_crops,
            return_pafs=return_pafs,
            return_paf_graph=return_paf_graph,
            return_class_maps=return_class_maps,
            return_class_vectors=return_class_vectors,
            return_features=return_features,
        )
        if self.part_stage is not None:
            self.part_stage.reset()
        if (
            self.paf_workers > 0
            and self._can_pipeline()
            and self.part_stage is None  # the pipelined path has no part stage
        ):
            yield from self._predict_streaming_pipelined(
                provider, progress_callback, layer=layer
            )
            return
        yield from self._batch_iter(provider, progress_callback, layer=layer)

    # ──────────────────────────────────────────────────────────────────
    # Disk-streaming: write to a .slp incrementally
    # ──────────────────────────────────────────────────────────────────

    def predict_to_file(
        self,
        source: Any,
        path: str,
        *,
        frames: Optional[List[int]] = None,
        skeleton: Optional["sio.Skeleton"] = None,
        videos: Optional[List["sio.Video"]] = None,
        write_interval: int = 500,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        slp_version: Optional[str] = None,
        image_format: Optional[str] = None,
        image_quality: Optional[int] = None,
        compression: Optional[str] = None,
        unlabeled_as: Optional[str] = None,
    ) -> str:
        """Run inference and write results to a ``.slp`` file.

        Each batch's ``Outputs`` is slimmed and converted to LabeledFrames
        immediately, so the heavy intermediate tensors (confmaps, PAFs) are
        dropped right away. The slimmed LabeledFrames accumulate until the
        file is finalized at close (see :class:`IncrementalLabelsWriter` for
        the memory note).

        Args:
            source: ``sio.Video``, ``sio.Labels``, video path string, or
                a pre-built :class:`Provider`.
            path: Destination ``.slp`` path.
            frames: Frame indices (only for video sources).
            skeleton: ``sio.Skeleton`` for instance conversion. Falls back
                to ``self.skeleton`` when ``None``.
            videos: Optional list of ``sio.Video`` indexed by
                ``video_indices`` for the saved labels.
            write_interval: Number of LabeledFrames to buffer before
                a disk flush.
            progress_callback: Optional ``(processed_frames, total_frames)``
                callback invoked after each batch.
            slp_version: File layout of the ``.slp``: ``"v2"`` (SLP 2.x, read
                by older sleap-io and SLEAP releases), ``"v3"`` (SLP 3.0) or
                ``"auto"``. ``None`` (the default): sleap-io's default.
            image_format: Format of embedded frames. This path embeds no
                frames, so setting it only warns.
            image_quality: Quality of re-encoded embedded frames; as
                ``image_format``, it only warns here.
            compression: ``"gzip"`` or ``"lzf"`` compression of the table
                columns. ``None`` (the default): uncompressed.
            unlabeled_as: ``"error"`` or ``"absent"``: what a ``"v2"`` save
                does with points that are not labeled. ``None`` (the
                default): sleap-io's default.

        Returns:
            The (resolved) destination path string.

        Raises:
            ValueError: If a save option is invalid or not supported by the
                installed sleap-io (checked before inference).
        """
        from sleap_nn.inference.save_options import slp_save_kwargs

        save_options = dict(
            slp_version=slp_version,
            image_format=image_format,
            image_quality=image_quality,
            compression=compression,
            unlabeled_as=unlabeled_as,
        )
        slp_save_kwargs(**save_options)  # fail before inference, not at the save
        if skeleton is not None:
            self.skeleton = skeleton
        # Same as `predict(make_labels=True)`: an embedding model has nothing to
        # write into a `.slp`, so this streamed an empty file.
        if self._is_embedding_layer():
            raise ValueError(
                "predict_to_file is not supported for an `embedding` (re-ID) "
                "model: it predicts appearance vectors, and this path has nothing "
                "to attach them to. Use "
                "`sleap_nn.inference.embedding.predict_embeddings_to_slp(...)` "
                "(or `sleap-nn predict --save_embeddings slp`) instead."
            )

        if (
            self.skeleton is None
            and not self._is_segmentation_layer()
            and not self._is_bbox_layer()
        ):
            raise ValueError(
                "predict_to_file requires a skeleton. Either pass "
                "`skeleton=...` or build the Predictor via Predictor.from_model_paths() "
                "which sets it automatically from the training config."
            )
        from datetime import datetime

        from sleap_nn.inference.writer import IncrementalLabelsWriter

        provider, derived = self._make_provider(source, frames=frames)
        # Preserve the real source video(s) on the streamed .slp instead of the
        # 'unknown' placeholder. Mirrors the in-memory predict() path; for a
        # pre-built Provider source `derived` is None so the caller-supplied
        # `videos` (possibly None) is used (#582).
        if videos is None:
            videos = derived
        self._log_inference_start(source, provider, derived)
        self._log_filter_config()
        pkg = self._resolve_centroid_packaging()
        # NOTE: this streaming writer does NOT apply multi-class packaging — neither
        # `tracks` (pre-existing) nor `identities` are threaded into the per-batch
        # `slim.to_labels`. The default `sleap-nn predict` flow uses the in-memory
        # `Predictor.predict`/`to_labels` path (run.py), which DOES emit both. A
        # multi-class model run through this streaming path therefore omits the
        # predicted Track/Identity packaging; route such models through `predict()`.
        writer = IncrementalLabelsWriter(
            path=path,
            skeleton=self.skeleton,
            videos=videos,
            write_interval=write_interval,
            anchor_ind=pkg.anchor_ind,
            collapse_skeleton=pkg.collapse_skeleton,
            emit_centroid=pkg.emit_centroid,
            source=pkg.source,
            mask_output=getattr(self.layer, "mask_output", "mask"),
            polygon_epsilon=getattr(self.layer, "polygon_epsilon", 0.01),
            bbox_categories=self._bbox_categories(),
            save_options=save_options,
        )
        _prov_start = datetime.now()
        from sleap_nn.inference.preview import PreviewCollector

        preview_collector = PreviewCollector()
        _preview_token = _ACTIVE_PREVIEW_COLLECTOR.set(preview_collector)
        try:
            with writer:
                for outputs in self.predict_streaming(
                    provider, progress_callback=progress_callback
                ):
                    writer.write(outputs)
                # Attach provenance before the context exit finalizes the .slp, so
                # the streamed output carries lineage like the in-memory path (#583).
                _prov_end = datetime.now()
                writer.provenance = self._build_inference_provenance(
                    source=source,
                    start_time=_prov_start,
                    end_time=_prov_end,
                    n_frames=writer.frame_count,
                    inference_params={
                        "batch_size": self.batch_size,
                        **self._preprocess_provenance_params(),
                    },
                )
                resolve_videos = getattr(writer, "_resolve_videos", None)
                if callable(resolve_videos):
                    writer.preview_frames = preview_collector.to_preview_frames(
                        resolve_videos()
                    )
        finally:
            _ACTIVE_PREVIEW_COLLECTOR.reset(_preview_token)
        # Post-run summary (#610). The streaming path drops per-frame objects to
        # keep memory O(window), so report frames / throughput only.
        self._log_inference_summary(
            n_frames=writer.frame_count,
            elapsed_s=(_prov_end - _prov_start).total_seconds(),
            output=path,
        )
        return path

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _upload_images(self, images: Any) -> Any:
        """Return ``images``, copied to the model's GPU if ``upload_batches``.

        Providers yield ``uint8`` numpy frames. Handed to a layer as numpy,
        they stay on the CPU through preprocessing (sizematcher, input
        scale, top-down crops), and only reach the device inside the
        backend's forward. Copying the ``uint8`` batch first moves that work
        to the GPU and copies the fewest bytes (before any float
        conversion).

        Uses a 2-slot pinned host staging ring on CUDA so ``non_blocking=True``
        is genuinely asynchronous (pageable memory silently serializes
        ``cudaMemcpyAsync``), waiting only on the prior slot's DMA event before
        reuse. Frames already in pinned memory (``pinned_decode``) skip the ring.
        A tensor already on the upload device is returned untouched.
        """
        device = self._upload_device
        if device is None:
            return images
        if self.upload_batches is None and not self._auto_upload_fits(images):
            return images
        target = torch.device(device)
        if isinstance(images, np.ndarray):
            if any(s < 0 for s in images.strides):
                images = np.ascontiguousarray(images)
            host_t = torch.from_numpy(images)
            if target.type == "cuda" and host_t.is_pinned():
                return host_t.to(device, non_blocking=True)
        elif isinstance(images, torch.Tensor):
            if images.device.type == target.type:
                if target.type != "cuda":
                    return images
                target_idx = (
                    target.index
                    if target.index is not None
                    else torch.cuda.current_device()
                )
                if images.device.index == target_idx:
                    return images
            if images.device.type != "cpu" or images.is_pinned():
                return images.to(device, non_blocking=True)
            host_t = images
        else:
            return images

        if target.type == "cuda" and torch.cuda.is_available():
            try:
                if not self._pinned_upload_ring:
                    self._pinned_upload_ring = [[None, None], [None, None]]
                slot = self._pinned_upload_ring[self._pinned_upload_idx]
                self._pinned_upload_idx = 1 - self._pinned_upload_idx
                buf, ev = slot
                if (
                    buf is None
                    or buf.shape != host_t.shape
                    or buf.dtype != host_t.dtype
                ):
                    buf = torch.empty(host_t.shape, dtype=host_t.dtype, pin_memory=True)
                    ev = None
                elif ev is not None:
                    ev.synchronize()
                buf.copy_(host_t)
                gpu_t = buf.to(device, non_blocking=True)
                new_ev = torch.cuda.Event()
                new_ev.record(torch.cuda.current_stream(target))
                slot[0] = buf
                slot[1] = new_ev
                return gpu_t
            except RuntimeError:
                pass
        return host_t.to(device, non_blocking=True)

    def _auto_upload_fits(self, images: Any) -> bool:
        """Whether ``upload_batches="auto"`` uploads ``images``.

        Only ``uint8`` frames, and only if the batch takes at most
        ``_AUTO_UPLOAD_FREE_FRACTION`` of the free GPU memory, so turning the
        option on by default does not run a job that worked out of memory. The
        free memory is read for a source's first batch and again only for a batch
        larger than those let through.
        """
        if isinstance(images, torch.Tensor):
            if images.device.type != "cpu":
                return True
            is_uint8 = images.dtype == torch.uint8
        else:
            is_uint8 = isinstance(images, np.ndarray) and images.dtype == np.uint8
        if not is_uint8:
            return False
        size = int(images.nbytes)
        if size <= self._auto_upload_max:
            return True
        if self._auto_upload_refused is not None and size >= self._auto_upload_refused:
            return False
        free = _free_cuda_bytes(self._upload_device)
        if size <= free * _AUTO_UPLOAD_FREE_FRACTION:
            self._auto_upload_max = size
            return True
        if self._auto_upload_refused is None:
            logger.info(
                f"Frames are resized on the CPU: a batch of {size / 2**20:.0f} MiB "
                f"is more than 1/{1 / _AUTO_UPLOAD_FREE_FRACTION:.0f} of the "
                f"{free / 2**20:.0f} MiB free on {self._upload_device}. Use a "
                "smaller batch size, or upload_batches=True to upload anyway."
            )
        self._auto_upload_refused = size
        return False

    def _provider_batches(self, provider: Provider) -> Iterator[Batch]:
        """Iterate ``provider``, decoding into pinned memory while uploads are on."""
        # The automatic upload's memory check starts afresh with every source.
        self._auto_upload_max, self._auto_upload_refused = 0, None
        iter_pinned = getattr(provider, "iter_pinned", None)
        if (
            iter_pinned is None
            or not self.pinned_decode
            or self._upload_device is None
            or not torch.cuda.is_available()
        ):
            return iter(provider)
        if self.upload_batches is not None:
            return iter_pinned(self._upload_device)
        # No pinned memory for batches the memory check keeps on the CPU.
        return iter_pinned(self._upload_device, self._auto_upload_fits)

    def _bulk_outputs_to_cpu(self, outputs: Outputs) -> Outputs:
        """Transfer all CUDA tensors on ``outputs`` to CPU in a single sync.

        Packs all batch output CUDA tensors into a reusable pinned byte buffer
        with ``non_blocking=True`` copies, synchronizes the current CUDA stream
        once, and clones each slice into a standard pageable CPU tensor so
        downstream ``to_labels`` / pickling / streaming incur zero per-frame
        CUDA syncs and never hold VRAM across batches.
        """
        if not isinstance(outputs, Outputs) or not torch.cuda.is_available():
            return outputs

        from sleap_nn.inference.preprocess_info import PreprocInfo

        cuda_tensors: List[torch.Tensor] = []
        seen_ids: set[int] = set()
        cuda_device: Optional[torch.device] = None

        def _add_tensor(t: Any) -> None:
            nonlocal cuda_device
            if isinstance(t, torch.Tensor) and t.is_cuda and id(t) not in seen_ids:
                seen_ids.add(id(t))
                cuda_tensors.append(t)
                if cuda_device is None:
                    cuda_device = t.device

        def _collect(val: Any) -> None:
            if isinstance(val, torch.Tensor):
                _add_tensor(val)
            elif isinstance(val, tuple) and val and isinstance(val[0], torch.Tensor):
                for t in val:
                    _add_tensor(t)
            elif isinstance(val, PreprocInfo):
                for t in (val.eff_scale, val.crop_offsets, val.original_sizes):
                    _add_tensor(t)

        for f in attrs.fields(Outputs):
            _collect(getattr(outputs, f.name))

        if not cuda_tensors:
            return outputs

        # Compute aligned byte offsets (16-byte aligned for every dtype).
        offsets: List[Tuple[int, int]] = []
        total_bytes = 0
        for t in cuda_tensors:
            nbytes = t.numel() * t.element_size()
            aligned = (total_bytes + 15) & ~15
            offsets.append((aligned, nbytes))
            total_bytes = aligned + nbytes

        # Cap pinned staging size at 32 MiB so heavy opt-in debug tensors
        # (return_confmaps / return_crops) fall back cleanly to standard .cpu().
        if total_bytes == 0 or total_bytes > 32 * 1024 * 1024:
            return outputs.detach().cpu()

        try:
            buf = self._pinned_d2h_buf
            if buf is None or buf.numel() < total_bytes:
                alloc = max(total_bytes, 1024 * 1024)
                buf = torch.empty((alloc,), dtype=torch.uint8, pin_memory=True)
                self._pinned_d2h_buf = buf

            staged: Dict[int, torch.Tensor] = {}
            for t, (off, nbytes) in zip(cuda_tensors, offsets):
                if nbytes == 0:
                    staged[id(t)] = torch.empty(t.shape, dtype=t.dtype, device="cpu")
                    continue
                view = buf[off : off + nbytes].view(t.dtype).reshape(t.shape)
                view.copy_(t.detach(), non_blocking=True)
                staged[id(t)] = view

            torch.cuda.current_stream(cuda_device).synchronize()
            cpu_map = {
                tid: (v.clone() if v.is_pinned() else v) for tid, v in staged.items()
            }
        except RuntimeError:
            return outputs.detach().cpu()

        def _replace(t: torch.Tensor) -> torch.Tensor:
            return cpu_map.get(id(t), t)

        kwargs: Dict[str, Any] = {}
        for f in attrs.fields(Outputs):
            val = getattr(outputs, f.name)
            if isinstance(val, torch.Tensor):
                kwargs[f.name] = _replace(val)
            elif isinstance(val, tuple) and val and isinstance(val[0], torch.Tensor):
                kwargs[f.name] = tuple(_replace(t) for t in val)
            elif isinstance(val, PreprocInfo):
                kwargs[f.name] = attrs.evolve(
                    val,
                    eff_scale=_replace(val.eff_scale),
                    crop_offsets=(
                        _replace(val.crop_offsets)
                        if val.crop_offsets is not None
                        else None
                    ),
                    original_sizes=(
                        _replace(val.original_sizes)
                        if val.original_sizes is not None
                        else None
                    ),
                )
            else:
                kwargs[f.name] = val
        return Outputs(**kwargs)

    def _batch_images(self, batch: Batch) -> Any:
        """``batch.images`` as the layer gets them (see :meth:`_upload_images`)."""
        return self._upload_images(batch.images)

    def _batch_iter(
        self,
        provider: Provider,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        layer: Optional[Any] = None,
    ) -> Iterator[Outputs]:
        """Run ``layer.predict`` + ``FilterPipeline`` per provider batch.

        ``layer`` defaults to ``self.layer``; callers applying predict-time
        postprocess overrides pass the scoped copy from
        ``_scoped_postprocess_layer`` instead so ``self.layer`` is never
        mutated.
        """
        import inspect

        if layer is None:
            layer = self.layer

        try:
            sig = inspect.signature(layer.predict)
            layer_accepts_instances = "instances" in sig.parameters
            layer_accepts_boxes = "instance_boxes" in sig.parameters
            layer_accepts_frame_boxes = "frame_boxes" in sig.parameters
            layer_accepts_frame_scales = "frame_scales" in sig.parameters
        except (TypeError, ValueError):  # pragma: no cover — non-introspectable
            layer_accepts_instances = False
            layer_accepts_boxes = False
            layer_accepts_frame_boxes = False
            layer_accepts_frame_scales = False

        pipeline = self.filter_pipeline
        total = _safe_num_frames(provider)
        frames_done = 0
        for batch in self._provider_batches(provider):
            kwargs: dict = {}
            if batch.instances is not None and layer_accepts_instances:
                kwargs["instances"] = (
                    batch.instances
                    if isinstance(batch.instances, torch.Tensor)
                    else torch.from_numpy(batch.instances)
                )
            boxes = getattr(batch, "instance_boxes", None)
            if boxes is not None and layer_accepts_boxes:
                kwargs["instance_boxes"] = (
                    boxes
                    if isinstance(boxes, torch.Tensor)
                    else torch.from_numpy(boxes)
                )
            frame_boxes = getattr(batch, "frame_boxes", None)
            if frame_boxes is not None and layer_accepts_frame_boxes:
                kwargs["frame_boxes"] = torch.as_tensor(frame_boxes)
                kwargs["frame_box_scores"] = torch.as_tensor(batch.frame_box_scores)
            frame_scales = getattr(batch, "frame_scales", None)
            if frame_scales is not None:
                # Frames fitted to the model input before batching: only a layer
                # that maps its outputs back with these can take them.
                if not layer_accepts_frame_scales:
                    raise ValueError(
                        f"{type(layer).__name__} cannot take frames the provider "
                        "already fitted to the model input (LabelsProvider(fit=...))."
                    )
                kwargs["frame_scales"] = frame_scales
                kwargs["frame_sizes"] = batch.frame_sizes
            # ``upload_batches`` copies the batch to the GPU here, so the layer and
            # the part stage below both read the same copy.
            images = self._batch_images(batch)
            outputs = layer.predict(images, **kwargs)
            outputs = pipeline(outputs)
            if self.part_stage is not None:
                outputs = self.part_stage(
                    images, outputs, getattr(batch, "video_indices", None)
                )
            outputs = self._stamp_metadata(outputs, batch)
            outputs = self._bulk_outputs_to_cpu(outputs)
            preview_collector = _ACTIVE_PREVIEW_COLLECTOR.get()
            if preview_collector is not None:
                preview_collector.observe(batch, outputs)
            yield outputs
            if progress_callback is not None:
                frames_done += int(batch.images.shape[0])
                progress_callback(frames_done, total)
        if progress_callback is not None and total >= 0 and frames_done != total:
            # The provider can yield fewer frames than its upfront `total`
            # estimate (e.g. LabelsProvider skips a synthesized placeholder
            # whose pixels turn out unreadable) -- without this, a caller
            # gating "done" on `processed >= total` (the GUI's JSON progress
            # consumer) never sees a completion signal even though inference
            # succeeded.
            progress_callback(frames_done, frames_done)

    # ──────────────────────────────────────────────────────────────────
    # Pipelined bottom-up: GPU stage in main proc, CPU grouping in pool
    # ──────────────────────────────────────────────────────────────────

    def _can_pipeline(self) -> bool:
        """``True`` iff ``layer`` is a :class:`BottomUpLayer` (not multiclass)."""
        from sleap_nn.inference.layers.bottomup import BottomUpLayer

        return isinstance(self.layer, BottomUpLayer)

    def _predict_streaming_pipelined(
        self,
        provider: Provider,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        layer: Optional[Any] = None,
    ) -> Iterator[Outputs]:
        """Stream ``Outputs`` with the CPU grouping stage in a worker pool.

        ``layer`` defaults to ``self.layer``; see ``_batch_iter`` for why a
        caller applying postprocess overrides passes a scoped copy instead.
        """
        from sleap_nn.inference.streaming import PafGroupingPool

        if layer is None:
            layer = self.layer

        pipeline = self.filter_pipeline
        params = layer.grouping_params()
        total = _safe_num_frames(provider)

        # Bound the number of in-flight batches so memory stays O(window),
        # not O(whole video). Submitting every batch before draining (the old
        # behavior) kept all ScoredBatch payloads + cached batches resident at
        # once (#583). Keep a small multiple of n_workers in flight so workers
        # stay fed; drain the OLDEST completed result (FIFO) before submitting
        # more, preserving submission-order output.
        max_in_flight = max(2 * self.paf_workers, self.paf_workers + 1)
        meta: dict[int, Any] = {}
        frames_done = 0
        with PafGroupingPool(
            n_workers=self.paf_workers, grouping_params=params
        ) as pool:
            for ordinal, batch in enumerate(self._provider_batches(provider)):
                x, info = layer.preprocess(self._batch_images(batch))
                raw = layer.backend(x)
                scored = layer._score_pafs_on_gpu(raw, info)
                pool.submit(ordinal, scored)
                meta[ordinal] = batch
                while len(pool) >= max_in_flight:
                    done_ordinal, outputs = pool.drain_one()
                    done_batch = meta.pop(done_ordinal)
                    outputs = pipeline(outputs)
                    outputs = self._stamp_metadata(outputs, done_batch)
                    yield outputs
                    if progress_callback is not None:
                        frames_done += int(done_batch.images.shape[0])
                        progress_callback(frames_done, total)
            # Drain the remaining in-flight batches.
            while True:
                result = pool.drain_one()
                if result is None:
                    break
                done_ordinal, outputs = result
                done_batch = meta.pop(done_ordinal)
                outputs = pipeline(outputs)
                outputs = self._stamp_metadata(outputs, done_batch)
                yield outputs
                if progress_callback is not None:
                    frames_done += int(done_batch.images.shape[0])
                    progress_callback(frames_done, total)
        if progress_callback is not None and total >= 0 and frames_done != total:
            # See the matching comment in `_batch_iter`: the provider's
            # upfront `total` can overcount frames that are later skipped
            # as unreadable, so force a final completion signal.
            progress_callback(frames_done, frames_done)

    @staticmethod
    def _stamp_metadata(outputs: Outputs, batch: Any) -> Outputs:
        """Attach ``frame_indices`` / ``video_indices`` from the batch."""
        kwargs: dict = {}
        if batch.frame_indices is not None and outputs.frame_indices is None:
            kwargs["frame_indices"] = (
                batch.frame_indices
                if isinstance(batch.frame_indices, torch.Tensor)
                else torch.from_numpy(np.asarray(batch.frame_indices))
            )
        if batch.video_indices is not None and outputs.video_indices is None:
            kwargs["video_indices"] = (
                batch.video_indices
                if isinstance(batch.video_indices, torch.Tensor)
                else torch.from_numpy(np.asarray(batch.video_indices))
            )
        if not kwargs:
            return outputs
        return attrs.evolve(outputs, **kwargs)

    def to_labels(
        self,
        outputs_list: List[Outputs],
        videos: Optional[List["sio.Video"]] = None,
        keep_empty_frames: bool = False,
    ) -> "sio.Labels":
        """Concatenate per-batch ``Outputs`` into a single ``sio.Labels``.

        Args:
            outputs_list: Per-batch ``Outputs`` to concatenate.
            videos: List of ``sio.Video`` indexed by ``video_indices``.
            keep_empty_frames: Forwarded to :meth:`Outputs.to_labels` -- keep
                zero-detection frames instead of dropping them.
                :meth:`predict` always passes ``True`` here (matching the
                legacy pipeline's default of keeping every processed frame,
                tracking or not -- #714 fixed this for the tracking case,
                #717 for the non-tracking default); ``clean_empty_frames``
                (``--no_empty_frames`` on the CLI) is the opt-in way to drop
                them afterward, applied uniformly regardless of tracking.
        """
        import sleap_io as sio

        skeleton = self.skeleton
        pkg = self._resolve_centroid_packaging()
        tracks = self._multiclass_tracks()
        identities = self._multiclass_identities()
        # One `sio.Category` per detector class, shared by every batch below.
        bbox_categories = self._bbox_categories()
        videos = list(videos) if videos else [None]
        # When a standalone centroid model collapses to a 1-node 'centroid'
        # skeleton, that is the skeleton attached to emitted instances and to
        # Labels.skeletons; otherwise the original training skeleton is kept.
        out_skeleton = (
            pkg.collapse_skeleton if pkg.collapse_skeleton is not None else skeleton
        )
        # Segmentation mask output representation (read off the layer; identity
        # defaults for non-segmentation layers).
        mask_output = getattr(self.layer, "mask_output", "mask")
        polygon_epsilon = getattr(self.layer, "polygon_epsilon", 0.01)
        all_lf: list = []
        used_tracks: list = []
        seen_track_ids: set = set()
        used_identities: list = []
        seen_identity_names: set = set()
        for outputs in outputs_list:
            sub = outputs.to_labels(
                skeleton=skeleton,
                videos=videos,
                anchor_ind=pkg.anchor_ind,
                tracks=tracks,
                identities=identities,
                collapse_skeleton=pkg.collapse_skeleton,
                emit_centroid=pkg.emit_centroid,
                source=pkg.source,
                mask_output=mask_output,
                polygon_epsilon=polygon_epsilon,
                keep_empty_frames=keep_empty_frames,
                bbox_categories=bbox_categories,
            )
            all_lf.extend(sub.labeled_frames)
            for trk in sub.tracks:
                if id(trk) not in seen_track_ids:
                    seen_track_ids.add(id(trk))
                    used_tracks.append(trk)
            # Dedup identities by name across batches (the simplified sio.Identity
            # matches by name; the same canonical objects are reused for every frame,
            # so this collapses to the registry).
            for ident in sub.identities:
                if ident.name not in seen_identity_names:
                    seen_identity_names.add(ident.name)
                    used_identities.append(ident)
        valid_videos = [v for v in videos if v is not None]
        labels = sio.Labels(
            labeled_frames=all_lf,
            videos=valid_videos,
            skeletons=[out_skeleton] if out_skeleton is not None else [],
        )
        if used_tracks:
            labels.tracks = used_tracks
        if used_identities:
            labels.identities = used_identities
        return labels

    def _multiclass_tracks(self) -> Optional[list["sio.Track"]]:
        """Build the ``sio.Track`` registry for multi-class identity packaging.

        Reads ``class_names`` off the (possibly composed) multi-class layer —
        populated at build time from the training config — and constructs one
        ``sio.Track`` per class, ordered by class index. Returns ``None`` for
        non-multiclass layers. Matches legacy ``predictors.py`` track
        construction (TopDownMultiClass:3808-3811, BottomUpMultiClass:2966).
        """
        import sleap_io as sio

        class_names = getattr(self.layer, "class_names", None)
        if not class_names:
            return None
        return [sio.Track(name=str(name)) for name in class_names]

    def _multiclass_identities(self) -> Optional[list["sio.Identity"]]:
        """Build the canonical ``sio.Identity`` registry for multi-class models.

        Sibling of :meth:`_multiclass_tracks`. Reads ``class_names`` off the (possibly
        composed) multi-class layer and builds one ``sio.Identity(name=<class name>)``
        per class, ordered by class index. The simplified sleap-io ``Identity`` (name +
        metadata, sleap-io #535) matches by NAME across files and retrains, so the class
        name is itself the canonical cross-file identity key — no per-class uuid bridge.

        The identities are built **once** here and the same objects are reused for every
        frame/instance (the canonical-reference contract — ``Identity`` compares by
        object identity, so the writer's ``identity in labels.identities`` registration
        check only passes for the exact objects we register; cross-file joins use
        ``Identity.matches`` on the name). Returns ``None`` for non-multiclass layers.
        """
        import sleap_io as sio

        class_names = getattr(self.layer, "class_names", None)
        if not class_names:
            return None
        # The classes map to a global Identity only when the model declares them
        # as unique individuals (``class_output == "identity"``). A ``"track"``
        # model (the default) emits only the per-video Track — no Identity is
        # fabricated. ``"category"`` (shared types/roles) is not implemented here;
        # the head configs' validator rejects it at config load and
        # `_multiclass_class_output` when the layer is built, so this only fires for
        # a layer constructed by hand.
        class_output = getattr(self.layer, "class_output", "track")
        if class_output not in _SUPPORTED_CLASS_OUTPUTS:
            raise NotImplementedError(_unsupported_class_output_message(class_output))
        if class_output != "identity":
            return None
        return [sio.Identity(name=str(name)) for name in class_names]

    def _packaging_anchor_ind(self) -> Optional[int]:
        """Anchor-node slot for centroid-only output packaging."""
        from sleap_nn.inference.layers.exported import ExportedCentroidLayer

        if isinstance(self.layer, (CentroidLayer, ExportedCentroidLayer)):
            return self.layer.anchor_ind
        return None

    def _packaging_centroid_method(self) -> Optional[str]:
        """Resolved centroid method for the ``sio.Centroid.source`` tag (#586)."""
        from sleap_nn.inference.layers.exported import ExportedCentroidLayer

        if isinstance(self.layer, (CentroidLayer, ExportedCentroidLayer)):
            return getattr(self.layer, "centroid_method", None)
        return None

    def _is_centroid_only_layer(self) -> bool:
        """``True`` iff ``layer`` is a standalone centroid layer."""
        from sleap_nn.inference.layers.exported import ExportedCentroidLayer

        return isinstance(self.layer, (CentroidLayer, ExportedCentroidLayer))

    def _is_segmentation_layer(self) -> bool:
        """``True`` iff ``layer`` is a mask-producing segmentation layer.

        Covers bottom-up (:class:`SegmentationLayer`), top-down
        (:class:`TopDownSegmentationLayer`), whole-frame semantic
        (:class:`SemanticSegmentationLayer`, a ``SegmentationLayer`` subclass),
        and their tiled wrappers (:class:`TiledSegmentationLayer` /
        :class:`TiledSemanticSegmentationLayer`, which are NOT ``InferenceLayer``
        subclasses and would otherwise miss this gate — matters for a genuinely
        skeleton-less semantic mask model under tiling). Gates
        tracking/no-skeleton/mask-count behavior — every one of these emits
        ``pred_masks``.
        """
        return isinstance(
            self.layer,
            (
                SegmentationLayer,
                TopDownSegmentationLayer,
                SemanticSegmentationLayer,
                TiledSegmentationLayer,
                TiledSemanticSegmentationLayer,
            ),
        )

    def _frame_fit(self) -> Optional[FrameFit]:
        """How a whole-frame detector's frames are fitted while they are read.

        A :class:`BBoxLayer` (not a top-down stage) with a fixed input size
        (``max_height`` and ``max_width``) only ever sees each frame resized to
        it, so the provider can decode and resize on the CPU (``FrameFit``).
        ``None`` for every other layer: they work at the frame's own resolution
        (top-down crops, keypoint and mask outputs) or have no fixed input size.
        """
        layer = self.layer
        if not isinstance(layer, BBoxLayer) or isinstance(layer, BBoxStageLayer):
            return None
        cfg = layer.preprocess_config
        if cfg.max_height is None or cfg.max_width is None:
            return None
        return FrameFit(
            max_height=int(cfg.max_height),
            max_width=int(cfg.max_width),
            resize_mode=cfg.resize_mode,
        )

    def _is_bbox_layer(self) -> bool:
        """``True`` iff ``layer`` is a bounding-box detection layer.

        Detectors are skeleton-less: they emit ``Outputs.pred_bboxes`` packaged as
        ``sio.PredictedBoundingBox`` on ``LabeledFrame.bboxes``.
        """
        return isinstance(self.layer, BBoxLayer)

    def _bbox_categories(self) -> Optional[List["sio.Category"]]:
        """One ``sio.Category`` per detector class, in order (``None``: no detector).

        A box-seeded top-down layer packages its stage-1 detections too, so its
        detector's classes apply to them.

        Every call makes new objects, like `_multiclass_identities`: call it once
        per run and pass the result to every batch's ``to_labels``, so that all
        the boxes of a class share one ``sio.Category`` and the saved file holds
        one category per class.
        """
        from sleap_nn.inference.outputs import shared_bbox_categories

        names = None
        if self._is_bbox_layer():
            names = self.layer.categories
        else:
            stage_1 = getattr(self.layer, "centroid_layer", None)
            if isinstance(stage_1, BBoxStageLayer) and not stage_1.use_gt_boxes:
                names = stage_1.categories
        return shared_bbox_categories(names)

    def _is_embedding_layer(self) -> bool:
        """``True`` iff ``layer`` is an appearance-embedding (re-ID) layer.

        Embedding models are skeleton-less (like segmentation): they emit
        ``Outputs.pred_embeddings`` rather than keypoints/masks. Gates the
        no-skeleton path so a bare ``predict()`` on an embedding model does not
        raise the "requires a skeleton" error (the re-ID path goes
        through :func:`sleap_nn.inference.embedding.predict_embeddings_to_slp`).
        """
        return isinstance(self.layer, (EmbeddingLayer, TopDownEmbeddingLayer))

    def _resolve_centroid_packaging(self) -> _CentroidPackaging:
        """Resolve the single-source centroid output-packaging decision.

        For a centroid-only layer trained on a MULTI-node skeleton, the output
        collapses to a 1-node 'centroid' skeleton (``sio.get_centroid_skeleton()``);
        a genuinely 1-node model is left as-is (``collapse_skeleton=None``). The
        ``source`` tag mirrors the #586 anchor-fallback semantics. For
        non-centroid layers, emission is forced to ``"instance"`` and no
        collapse occurs.
        """
        from sleap_nn.inference.centroid_convert import centroid_source_for_anchor

        if not self._is_centroid_only_layer():
            return _CentroidPackaging(
                collapse_skeleton=None,
                anchor_ind=None,
                emit_centroid="instance",
                source=centroid_source_for_anchor(None),
            )
        anchor_ind = self._packaging_anchor_ind()
        node_names = (
            list(self.skeleton.node_names) if self.skeleton is not None else None
        )
        source = centroid_source_for_anchor(
            anchor_ind, node_names, self._packaging_centroid_method()
        )
        collapse_skeleton = None
        if self.skeleton is not None and len(self.skeleton.nodes) > 1:
            import sleap_io as sio

            collapse_skeleton = sio.get_centroid_skeleton()
        return _CentroidPackaging(
            collapse_skeleton=collapse_skeleton,
            anchor_ind=anchor_ind,
            emit_centroid=self.emit_centroid,
            source=source,
        )

    # ──────────────────────────────────────────────────────────────────
    # Prediction-time postprocess overrides
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _collect_postprocess_targets(layer: Any) -> list:
        """Return all sub-layers that own a ``postprocess_config``.

        ``Tiled*`` wrappers (``TiledLayer``/``TiledSegmentationLayer``/
        ``TiledSemanticSegmentationLayer``) hold their wrapped layer's
        ``postprocess_config`` on ``.inner``, not on themselves -- unwrap so
        callers see the real owner instead of concluding (via the `hasattr`
        check below) that there's nothing to override (#712 follow-up).
        """
        from sleap_nn.inference.layers.topdown import TopDownLayer

        if isinstance(layer, TopDownLayer):
            targets = [layer.centroid_layer, layer.centered_instance_layer]
        elif hasattr(layer, "inner"):
            targets = [layer.inner]
        elif hasattr(layer, "postprocess_config"):
            targets = [layer]
        else:
            targets = []
        return targets

    def _scoped_postprocess_layer(
        self,
        peak_threshold: Optional[float] = None,
        centroid_threshold: Optional[float] = None,
        keypoint_threshold: Optional[float] = None,
        max_instances: Optional[int] = None,
        integral_refinement: Optional[str] = None,
        integral_patch_size: Optional[int] = None,
        bbox_vis_beta: Optional[float] = None,
        probpose_threshold: Optional[float] = None,
        probpose_vis_threshold: Optional[float] = None,
        probpose_drop_occluded: Optional[bool] = None,
        probpose_score_mode: Optional[str] = None,
        probpose_save_metadata: Optional[Union[bool, str]] = None,
        chirality_prior: Optional[str] = None,
        chirality_view: Optional[str] = None,
        chirality_sign_enforce: Optional[str] = None,
        pose_nms_oks_threshold: Optional[float] = None,
        pose_nms_box_iou: Optional[float] = None,
        return_confmaps: Optional[bool] = None,
        return_crops: Optional[bool] = None,
        return_pafs: Optional[bool] = None,
        return_paf_graph: Optional[bool] = None,
        return_class_maps: Optional[bool] = None,
        return_class_vectors: Optional[bool] = None,
        return_features: Optional[bool] = None,
    ) -> Any:
        """Return the layer to use for one predict call, with overrides applied.

        Returns ``self.layer`` unchanged when no override is requested (the
        common case). Otherwise returns a *private*, shallow-copied layer
        (and shallow-copied sub-layers, for composed layers like
        :class:`TopDownLayer`) with the overrides baked into the copies'
        ``postprocess_config`` -- ``self.layer`` and its real sub-layers are
        never mutated.

        This matters because ``predict_streaming()`` is a generator: an
        earlier version of this mutated ``self.layer.postprocess_config`` in
        place and restored it when the generator was exhausted/closed. Two
        ``predict_streaming()`` calls on the same ``Predictor`` interleaved
        via alternating ``next()`` shared that same mutable state, so each
        call's overrides could clobber the other's mid-stream. Returning an
        independent copy per call makes concurrent/interleaved calls fully
        isolated from each other, with nothing to restore.

        For top-down layers, ``centroid_threshold`` applies to the centroid
        stage and ``keypoint_threshold`` to the centered-instance stage.
        ``peak_threshold`` sets both when the per-stage kwargs aren't given.
        """
        from sleap_nn.inference.layers.topdown import TopDownLayer

        resolved_chirality = _resolve_chirality_prior(
            chirality_prior, chirality_view, default=None
        )
        norm_meta = _normalize_probpose_save_metadata(probpose_save_metadata)
        norm_score_mode = (
            str(probpose_score_mode).lower()
            if probpose_score_mode is not None
            else None
        )
        norm_sign = (
            str(chirality_sign_enforce).lower()
            if chirality_sign_enforce is not None
            else None
        )
        has_any = any(
            v is not None
            for v in (
                peak_threshold,
                centroid_threshold,
                keypoint_threshold,
                max_instances,
                integral_refinement,
                integral_patch_size,
                bbox_vis_beta,
                probpose_threshold,
                probpose_vis_threshold,
                probpose_drop_occluded,
                norm_score_mode,
                norm_meta,
                resolved_chirality,
                norm_sign,
                pose_nms_oks_threshold,
                pose_nms_box_iou,
                return_confmaps,
                return_crops,
                return_pafs,
                return_paf_graph,
                return_class_maps,
                return_class_vectors,
                return_features,
            )
        )
        if not has_any:
            return self.layer
        if bbox_vis_beta is not None and float(bbox_vis_beta) < 0.0:
            raise ValueError(f"bbox_vis_beta must be >= 0, got {bbox_vis_beta!r}.")
        if integral_refinement is not None:
            # Fail before any frame is read: unknown names, and dark/local for
            # bottom-up (local-peak) keypoints.
            bottomup = (BottomUpLayer, BottomUpMultiClassLayer)
            resolve_refinement(
                integral_refinement,
                peaks="local" if isinstance(self.layer, bottomup) else "global",
            )

        is_topdown = isinstance(self.layer, TopDownLayer)

        def _copy_with_overrides(target: Any) -> Any:
            if not hasattr(target, "postprocess_config"):
                return target
            old_cfg = target.postprocess_config
            overrides: dict = {}

            # Threshold routing for top-down. Use explicit None checks so an
            # explicit 0.0 override ("accept all peaks") is honored rather
            # than swallowed by a falsy `or` (#584).
            if is_topdown:
                is_centroid = target is self.layer.centroid_layer
                if is_centroid:
                    t = (
                        centroid_threshold
                        if centroid_threshold is not None
                        else peak_threshold
                    )
                else:
                    t = (
                        keypoint_threshold
                        if keypoint_threshold is not None
                        else peak_threshold
                    )
            else:
                t = peak_threshold

            if t is not None:
                overrides["peak_threshold"] = t
            if max_instances is not None and hasattr(old_cfg, "max_instances"):
                overrides["max_instances"] = max_instances
            if integral_refinement is not None:
                overrides["refinement"] = integral_refinement
            if integral_patch_size is not None:
                overrides["integral_patch_size"] = integral_patch_size
            if return_confmaps is not None:
                overrides["return_confmaps"] = return_confmaps
            # The remaining postprocess and intermediate-tensor toggles all live on
            # PostprocessConfig; guard with hasattr defensively (#583).
            for _name, _val in (
                ("bbox_vis_beta", bbox_vis_beta),
                ("probpose_threshold", probpose_threshold),
                ("probpose_vis_threshold", probpose_vis_threshold),
                ("probpose_drop_occluded", probpose_drop_occluded),
                ("probpose_score_mode", norm_score_mode),
                ("probpose_save_metadata", norm_meta),
                ("chirality_prior", resolved_chirality),
                ("chirality_sign_enforce", norm_sign),
                ("pose_nms_oks_threshold", pose_nms_oks_threshold),
                ("pose_nms_box_iou", pose_nms_box_iou),
                ("return_pafs", return_pafs),
                ("return_paf_graph", return_paf_graph),
                ("return_class_maps", return_class_maps),
                ("return_class_vectors", return_class_vectors),
                ("return_features", return_features),
            ):
                if _val is not None and hasattr(old_cfg, _name):
                    overrides[_name] = _val

            new_target = copy.copy(target)
            if overrides:
                new_target.postprocess_config = attrs.evolve(old_cfg, **overrides)
            return new_target

        if is_topdown:
            new_layer = copy.copy(self.layer)
            new_layer.centroid_layer = _copy_with_overrides(self.layer.centroid_layer)
            new_layer.centered_instance_layer = _copy_with_overrides(
                self.layer.centered_instance_layer
            )
            # return_crops and chirality_prior live on TopDownLayer too.
            if return_crops is not None:
                new_layer.return_crops = return_crops
            if resolved_chirality is not None and isinstance(
                new_layer.centered_instance_layer, CenteredInstanceLayer
            ):
                new_layer.chirality_prior = resolved_chirality
        else:
            targets = self._collect_postprocess_targets(self.layer)
            if not targets:
                return self.layer
            # Non-top-down layers with a postprocess_config always have exactly
            # one target: the layer itself, or (for a Tiled* wrapper) its .inner.
            new_layer = _copy_with_overrides(targets[0])
            if hasattr(self.layer, "inner"):
                # Rewrap: the caller needs a layer that still tiles, not the bare
                # overridden inner layer on its own.
                new_inner = new_layer
                new_layer = copy.copy(self.layer)
                new_layer.inner = new_inner
        _check_pose_only_options(
            new_layer,
            probpose_threshold=probpose_threshold,
            probpose_vis_threshold=probpose_vis_threshold,
            probpose_drop_occluded=probpose_drop_occluded,
            probpose_score_mode=norm_score_mode,
            probpose_save_metadata=norm_meta,
            chirality_sign_enforce=norm_sign,
        )
        return new_layer


def _has_linked_box(lf: Any, inst: Any, source: str) -> bool:
    """Whether ``instance_crop_bbox`` takes ``inst``'s box from a linked box or mask."""
    from sleap_nn.data.bboxes import frame_user_bboxes

    if source == "bboxes":
        return any(
            getattr(b, "instance", None) is inst and not b.is_empty
            for b in frame_user_bboxes(lf)
        )
    if source == "masks":
        return any(
            not m.is_predicted and getattr(m, "instance", None) is inst
            for m in getattr(lf, "masks", None) or []
        )
    return False
