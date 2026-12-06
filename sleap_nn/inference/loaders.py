"""Standalone checkpoint loading for the inference pipeline.

Nothing user-facing here -- the public API remains
:class:`sleap_nn.inference.Predictor` via
:meth:`Predictor.from_model_paths`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import attrs
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    import sleap_io as sio

from sleap_nn.data.instance_centroids import primary_anchor_part
from sleap_nn.data.instance_cropping import crop_hw
from sleap_nn.checkpoints import (
    has_weights_file,
    load_lightning_module_from_weights,
    load_state_dict_and_metadata,
    resolve_weights_file,
)
from sleap_nn.config.model_config import BBOX_MODEL_TYPES
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.config.utils import (
    backbone_config_for_checkpoint_load,
    get_model_type_from_cfg,
    load_saved_config,
    resolve_model_dir,
)
from sleap_nn.inference.bottomup import (
    BottomUpInferenceModel,
    BottomUpMultiClassInferenceModel,
)
from sleap_nn.inference.paf_grouping import PAFScorer
from sleap_nn.inference.single_instance import SingleInstanceInferenceModel
from sleap_nn.inference.topdown import (
    CentroidCrop,
    FindInstancePeaks,
    FindInstancePeaksGroundTruth,
    TopDownInferenceModel,
    TopDownMultiClassFindInstancePeaks,
)
from sleap_nn.inference.ops.peaks import flip_idx_from_symmetries, resolve_refinement
from sleap_nn.inference.utils import get_skeleton_from_config
from sleap_nn.legacy_models import load_legacy_model
from sleap_nn.inference.segmentation import (
    BottomUpSegmentationInferenceModel,
    CenteredInstanceMaskInferenceModel,
    SemanticSegmentationInferenceModel,
)
from sleap_nn.inference.embedding import EmbeddingInferenceModel
from sleap_nn.training.lightning_modules import (
    BottomUpLightningModule,
    BottomUpMultiClassLightningModule,
    BottomUpSegmentationLightningModule,
    CentroidLightningModule,
    SemanticSegmentationLightningModule,
    EmbeddingLightningModule,
    SingleInstanceLightningModule,
    TopDownCenteredInstanceLightningModule,
    TopDownCenteredInstanceMultiClassLightningModule,
    TopDownCenteredInstanceSegmentationLightningModule,
)

# ─────────────────────────────────────────────────────────────────────────
# LoadedAssets — the bag of attributes the factory's _build_*_layer helpers
# consume.
# ─────────────────────────────────────────────────────────────────────────


@attrs.define(eq=False, repr=False)
class LoadedAssets:
    """Everything the factory's ``_build_*_layer`` helpers need."""

    inference_model: Any  # Union of all *InferenceModel types
    preprocess_config: "DictConfig"
    skeletons: list["sio.Skeleton"]

    bottomup_config: Optional["DictConfig"] = None
    backbone_type: Optional[str] = None
    max_stride: Optional[int] = None

    centroid_config: Optional["DictConfig"] = None
    confmap_config: Optional["DictConfig"] = None

    # Cap on instances per frame. Threaded through to the bottom-up grouping
    # stage (the legacy ``BottomUpInferenceModel`` has no such field, so the
    # value is carried on the assets and read by ``_build_bottomup_layer``).
    max_instances: Optional[int] = None

    # A ``bbox_*`` detector's own assets when it is the first stage of a top-down
    # pipeline (in place of a centroid model); these assets then hold the
    # crop-consuming stage 2, built as for its GT-centroid fallback.
    detector_assets: Optional["LoadedAssets"] = None


# ─────────────────────────────────────────────────────────────────────────
# Per-checkpoint helpers (shared across all model types)
# ─────────────────────────────────────────────────────────────────────────


def _load_training_config(
    ckpt_dir: str, *, warn: bool = True
) -> tuple["DictConfig", bool]:
    """Load ``training_config.{yaml,json}``.

    Args:
        ckpt_dir: Model directory containing ``training_config.{yaml,json}``.
        warn: Emit warnings for ignored/unknown saved config keys. Pass
            ``False`` for preliminary model-type probes that will be followed
            by a full model load, so warnings are logged once per model.

    Returns:
        ``(config, is_legacy)`` where *is_legacy* is ``True`` for
        SLEAP <= 1.4 JSON configs.
    """
    p = Path(ckpt_dir)
    if (p / "training_config.yaml").exists():
        from sleap_nn.config.data_config import check_spatial_crop_options
        from sleap_nn.config.model_config import (
            check_unsupported_saved_keys,
            unknown_saved_keys,
        )

        config = load_saved_config(p / "training_config.yaml")
        # Options of other builds: ignored when off (or at the encoder's own
        # value), refused when on.
        check_unsupported_saved_keys(config, quiet=not warn, ckpt_dir=p)
        # Prompt / oriented-crop options need their node lists.
        check_spatial_crop_options(config)
        if warn:
            unknown = unknown_saved_keys(config)
            if unknown:
                logger.warning(
                    f"{p / 'training_config.yaml'} has options this version of sleap-nn "
                    f"does not know: {unknown}. They are IGNORED; if the model was "
                    "trained with any of them on, its predictions here will differ. "
                    "Use the sleap-nn version that trained it, or remove the keys."
                )
        return config, False
    if (p / "training_config.json").exists():
        return (
            TrainingJobConfig.load_sleap_config(
                (p / "training_config.json").as_posix()
            ),
            True,
        )
    raise FileNotFoundError(
        f"No training_config.yaml or training_config.json in {ckpt_dir}"
    )


def _detect_backbone_type(config: Any) -> str:
    """Return the first non-None backbone key in ``model_config.backbone_config``."""
    for k, v in config.model_config.backbone_config.items():
        if v is not None:
            return k
    raise ValueError("No backbone found in model_config.backbone_config")


def _common_lightning_kwargs(
    config: Any,
    backbone_type: str,
    model_type: str,
    ckpt_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """The kwargs every ``LightningModule.load_from_checkpoint`` call needs.

    Identical across all six predictor types in the legacy code. Strips
    upstream pretrained weight downloads on a copy of ``backbone_config`` and
    points ``pretrained`` backbones at any local ``backbone_config.json`` in
    ``ckpt_dir`` so trained checkpoints load offline.
    """
    tc = config.trainer_config
    hkm = tc.online_hard_keypoint_mining
    return dict(
        model_type=model_type,
        backbone_type=backbone_type,
        backbone_config=backbone_config_for_checkpoint_load(
            config.model_config.backbone_config, backbone_type, ckpt_dir=ckpt_dir
        ),
        head_configs=config.model_config.head_configs,
        pretrained_backbone_weights=None,
        pretrained_head_weights=None,
        init_weights=config.model_config.init_weights,
        lr_scheduler=tc.lr_scheduler,
        online_mining=hkm.online_mining,
        hard_to_easy_ratio=hkm.hard_to_easy_ratio,
        min_hard_keypoints=hkm.min_hard_keypoints,
        max_hard_keypoints=hkm.max_hard_keypoints,
        loss_scale=hkm.loss_scale,
        optimizer=tc.optimizer_name,
        learning_rate=tc.optimizer.lr,
        amsgrad=tc.optimizer.amsgrad,
    )


def _apply_ckpt_overrides(
    module: torch.nn.Module,
    *,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    device: str,
) -> None:
    """Apply optional backbone / head checkpoint overrides.

    Three branches:
    (a) both overrides → only ``.backbone`` keys from backbone_ckpt_path
    (b) backbone only  → all keys from backbone_ckpt_path
    (c) head only      → only ``.head_layers`` keys from head_ckpt_path
    """
    if backbone_ckpt_path is not None and head_ckpt_path is not None:
        logger.info(f"Loading backbone weights from `{backbone_ckpt_path}` ...")
        sd, _ = load_state_dict_and_metadata(backbone_ckpt_path, map_location=device)
        sd = {k: v for k, v in sd.items() if ".backbone" in k}
        module.load_state_dict(sd, strict=False)
    elif backbone_ckpt_path is not None:
        logger.info(f"Loading weights from `{backbone_ckpt_path}` ...")
        sd, _ = load_state_dict_and_metadata(backbone_ckpt_path, map_location=device)
        module.load_state_dict(sd, strict=False)

    if head_ckpt_path is not None:
        logger.info(f"Loading head weights from `{head_ckpt_path}` ...")
        sd, _ = load_state_dict_and_metadata(head_ckpt_path, map_location=device)
        sd = {k: v for k, v in sd.items() if ".head_layers" in k}
        module.load_state_dict(sd, strict=False)


def _refuse_unloadable_export(model_dir: str, n_paths: Optional[int] = None) -> None:
    """Stop, saying what to do, on an export folder the loader cannot run.

    Runs before the folder's training config is read, so the message names the
    folder's kind (an export bundle has no ``training_config.yaml`` of its own).
    A folder holding ``best.ckpt`` (or a SLEAP ``best_model.h5``) loads its
    checkpoint and a folder holding a network-only export runs it; neither is
    refused here.

    Args:
        model_dir: A resolved model directory.
        n_paths: How many model paths were given (``1`` names the export-directory
            route as the way to run a fused export), or ``None`` if unknown.
    """
    from sleap_nn.inference.exported_network import _holds_network_export

    d = Path(model_dir)
    if not d.is_dir() or has_weights_file(d) or (d / "best_model.h5").exists():
        return
    graph = next((g for g in ("model.onnx", "model.trt") if (d / g).exists()), None)
    if not (d / "export_metadata.json").exists():
        if graph is not None:
            raise ValueError(
                f"{model_dir} holds {graph} but no export_metadata.json and no "
                "best.ckpt: it is neither a trained model directory nor a "
                "directory written by `sleap-nn export`. Re-export the model, or "
                "pass its checkpoint directory."
            )
        return
    if graph is None:
        raise ValueError(
            f"{model_dir} holds export_metadata.json but no model.onnx or model.trt "
            "(and no best.ckpt): copy the graph file back next to the metadata, "
            "re-export the model, or pass its checkpoint directory."
        )
    if _holds_network_export(d):
        return
    if n_paths == 1:
        raise ValueError(
            f"{model_dir} is an exported model with its post-processing in the "
            "graph; as a model path (also as a part model and in open_stream) an "
            "export must be network-only (`sleap-nn export --network-only`, box "
            "detectors always are). To run it on its own, pass it as an export "
            f"directory: `sleap-nn predict -m {model_dir}`, or from Python "
            "`predict(..., export_dir=...)` / `Predictor.from_export_dir(...)`."
        )
    raise ValueError(
        f"{model_dir} is an exported model with its post-processing in the "
        "graph; among several model paths (and in open_stream) an export "
        "must be network-only (`sleap-nn export --network-only`, box "
        "detectors always are). Pass the checkpoint directory, or run a "
        "single exported model directory on its own."
    )


def _load_lightning_module(
    cls: type,
    ckpt_dir: str,
    *,
    model_type: str,
    device: str,
    backbone_ckpt_path: Optional[str] = None,
    head_ckpt_path: Optional[str] = None,
) -> tuple[torch.nn.Module, "DictConfig", str]:
    """Generic per-checkpoint loader.

    Returns:
        ``(module, config, backbone_type)``
    """
    from sleap_nn.inference.exported_network import (
        EXPORT_RUNTIME,
        ExportedNetwork,
        is_network_export,
    )

    _refuse_unloadable_export(ckpt_dir)
    config, is_legacy = _load_training_config(ckpt_dir)
    backbone_type = _detect_backbone_type(config)
    if is_network_export(ckpt_dir):
        # A network-only export directory stands in for the checkpoint: same
        # config (copied next to the graph), same forward contract.
        if backbone_ckpt_path is not None or head_ckpt_path is not None:
            raise ValueError(
                f"{ckpt_dir} is an exported network; backbone / head checkpoint "
                "overrides apply to checkpoint directories only."
            )
        module = ExportedNetwork(ckpt_dir, runtime=EXPORT_RUNTIME.get(), device=device)
        return module, config, backbone_type
    kwargs = _common_lightning_kwargs(
        config, backbone_type, model_type, ckpt_dir=ckpt_dir
    )

    if not is_legacy:
        weights_path = resolve_weights_file(ckpt_dir)
        module = load_lightning_module_from_weights(
            cls,
            weights_path,
            map_location=device,
            **kwargs,
        )
    else:
        converted = load_legacy_model(model_dir=ckpt_dir)
        module = cls(**kwargs)
        module.eval()
        module.model = converted
        module.to(device)

    module.eval()
    _apply_ckpt_overrides(
        module,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
        device=device,
    )
    module.to(device)
    if model_type == "embedding":
        # Match the training-time mask-burn-in choice so a maskless ("centroid-crop")
        # model also runs maskless at inference (no train/inference mismatch).
        from sleap_nn.training.lightning_modules import (
            set_embedding_burn_in_from_config,
        )

        set_embedding_burn_in_from_config(module, config)
    return module, config, backbone_type


def _resolve_embedding_channels(config: Any) -> Tuple[bool, bool]:
    """Resolve ``(ensure_rgb, ensure_grayscale)`` for an embedding model from config.

    Mirrors the training factory: grayscale is the default; the user opts into RGB via
    ``data_config.preprocessing.ensure_rgb``. A 3-channel ImageNet backbone repeats the
    gray channel in ``Model.forward``, so grayscale data still works with convnext/swint.
    """
    ensure_rgb = bool(
        OmegaConf.select(config, "data_config.preprocessing.ensure_rgb", default=False)
    )
    ensure_grayscale = (
        bool(
            OmegaConf.select(
                config, "data_config.preprocessing.ensure_grayscale", default=False
            )
        )
        or not ensure_rgb
    )
    return ensure_rgb, ensure_grayscale


def _resolve_centroid_method(head_config: Any, anchor_override: Optional[str] = None):
    """Resolve ``(method, fallback)`` for a GT-centroid crop path.

    The crop geometry must reproduce what the crop-consuming model was TRAINED
    with, so the knobs are read off that model's saved head config (#586).

    Args:
        head_config: The crop-consuming model's head-config leaf (the one carrying
            ``anchor_part`` / ``centroid_method`` / ``centroid_fallback``).
        anchor_override: An explicit user/CLI ``anchor_part``. When given it wins --
            the caller asked for that node by name -- so only the config's
            ``centroid_fallback`` is carried over; its ``centroid_method`` would
            contradict the override.

    Returns:
        ``(method, fallback)`` as documented on
        :func:`sleap_nn.data.instance_centroids.resolve_centroid_method`.
    """
    from sleap_nn.data.instance_centroids import (
        centroid_method_from_config,
        resolve_centroid_method,
    )

    if anchor_override is None:
        return centroid_method_from_config(head_config)
    if head_config is not None and OmegaConf.is_config(head_config):
        fallback = OmegaConf.select(head_config, "centroid_fallback", default=None)
    else:
        fallback = getattr(head_config, "centroid_fallback", None)
    return resolve_centroid_method(anchor_override, "anchor", fallback)


_PREPROCESS_OVERRIDE_KEYS = (
    "ensure_rgb",
    "ensure_grayscale",
    "crop_size",
    "max_width",
    "max_height",
    "scale",
)


def _normalize_preprocess_config(preprocess_config: Any) -> DictConfig:
    """Coerce *preprocess_config* to a mutable :class:`DictConfig`.

    Accepts ``None``, an OmegaConf ``DictConfig``, a plain ``dict`` / mapping,
    or an attrs / dataclass instance (such as
    :class:`~sleap_nn.inference.layers.configs.PreprocessConfig` or
    :class:`~sleap_nn.config.data_config.PreprocessingConfig`). Standard
    override keys absent from the input default to ``None`` so
    :func:`_resolve_preprocess_config` fills them from the model's training
    config without overwriting explicit non-``None`` overrides. Always returns
    a fresh ``DictConfig`` so the caller's object is not mutated in place.
    """
    from collections.abc import Mapping
    import dataclasses

    if preprocess_config is None:
        raw: dict = {}
    elif isinstance(preprocess_config, DictConfig):
        raw = OmegaConf.to_container(preprocess_config, resolve=False)
        if not isinstance(raw, dict):
            raise TypeError(
                "preprocess_config must be a mapping or PreprocessConfig, "
                f"got {type(preprocess_config).__name__}."
            )
    elif isinstance(preprocess_config, Mapping):
        raw = dict(preprocess_config)
    elif attrs.has(type(preprocess_config)):
        raw = attrs.asdict(preprocess_config)
    elif dataclasses.is_dataclass(preprocess_config) and not isinstance(
        preprocess_config, type
    ):
        raw = dataclasses.asdict(preprocess_config)
    else:
        raise TypeError(
            "preprocess_config must be None, an OmegaConf DictConfig, a dict, or "
            f"a PreprocessConfig, got {type(preprocess_config).__name__}."
        )

    merged = {k: None for k in _PREPROCESS_OVERRIDE_KEYS}
    merged.update(raw)
    return OmegaConf.create(merged)


def _resolve_preprocess_config(
    preprocess_config: Any, training_config: Any
) -> DictConfig:
    """Fill ``None`` fields in *preprocess_config* from the training config.

    Mirrors the resolution loop in every legacy ``from_trained_models``. Accepts
    ``None``, a :class:`DictConfig`, a plain ``dict``, or a ``PreprocessConfig``
    dataclass. The resize mode has no override and always comes from the
    training config: a model trained on squashed frames must see squashed frames.
    """
    preprocess_config = _normalize_preprocess_config(preprocess_config)
    for k, v in preprocess_config.items():
        if v is None:
            preprocess_config[k] = (
                training_config.data_config.preprocessing[k]
                if k in training_config.data_config.preprocessing
                else None
            )
    preprocess_config["resize_mode"] = OmegaConf.select(
        training_config,
        "data_config.preprocessing.resize_mode",
        default="letterbox",
    )
    return preprocess_config


# ─────────────────────────────────────────────────────────────────────────
# Per-model-type builders
# ─────────────────────────────────────────────────────────────────────────


def _build_single_instance(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    return_confmaps: bool,
    preprocess_config: Any,
) -> LoadedAssets:
    module, config, backbone_type = _load_lightning_module(
        SingleInstanceLightningModule,
        ckpt_path,
        model_type="single_instance",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    skeletons = get_skeleton_from_config(config.data_config.skeletons)
    max_stride = config.model_config.backbone_config[backbone_type]["max_stride"]

    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    inference_model = SingleInstanceInferenceModel(
        torch_model=module,
        peak_threshold=peak_threshold,
        output_stride=config.model_config.head_configs.single_instance.confmaps.output_stride,
        refinement=resolve_refinement(integral_refinement),
        integral_patch_size=integral_patch_size,
        return_confmaps=return_confmaps,
        input_scale=preprocess_config.scale,
        dark_blur_sigma=float(
            config.model_config.head_configs.single_instance.confmaps.sigma
        ),
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        backbone_type=backbone_type,
        max_stride=max_stride,
        confmap_config=config,
    )


def _build_bottomup(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
    max_edge_length_ratio: float = 0.25,
    dist_penalty_weight: float = 1.0,
    n_points: int = 10,
    min_instance_peaks: Union[int, float] = 0,
    min_line_scores: float = 0.25,
) -> LoadedAssets:
    # Bottom-up finds local peaks: "dark"/"local" raise here, before loading.
    refinement = resolve_refinement(integral_refinement, peaks="local")
    module, config, backbone_type = _load_lightning_module(
        BottomUpLightningModule,
        ckpt_path,
        model_type="bottomup",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    skeletons = get_skeleton_from_config(config.data_config.skeletons)

    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    # Thread the bottom-up PAF grouping knobs from the CLI/API into the scorer
    # (legacy ran_inference set these on the live scorer; the new infer flow
    # silently dropped them). #583.
    paf_scorer = PAFScorer.from_config(
        config=OmegaConf.create(
            {
                "confmaps": config.model_config.head_configs.bottomup["confmaps"],
                "pafs": config.model_config.head_configs.bottomup["pafs"],
            }
        ),
        max_edge_length_ratio=max_edge_length_ratio,
        dist_penalty_weight=dist_penalty_weight,
        n_points=n_points,
        min_instance_peaks=min_instance_peaks,
        min_line_scores=min_line_scores,
    )

    inference_model = BottomUpInferenceModel(
        torch_model=module,
        paf_scorer=paf_scorer,
        peak_threshold=peak_threshold,
        cms_output_stride=config.model_config.head_configs.bottomup.confmaps.output_stride,
        pafs_output_stride=config.model_config.head_configs.bottomup.pafs.output_stride,
        refinement=refinement,
        integral_patch_size=integral_patch_size,
        return_confmaps=return_confmaps,
        input_scale=preprocess_config.scale,
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        bottomup_config=config,
        backbone_type=backbone_type,
        max_instances=max_instances,
    )


def _build_bottomup_multiclass(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
) -> LoadedAssets:
    # Bottom-up finds local peaks: "dark"/"local" raise here, before loading.
    refinement = resolve_refinement(integral_refinement, peaks="local")
    module, config, backbone_type = _load_lightning_module(
        BottomUpMultiClassLightningModule,
        ckpt_path,
        model_type="multi_class_bottomup",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    skeletons = get_skeleton_from_config(config.data_config.skeletons)

    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    inference_model = BottomUpMultiClassInferenceModel(
        torch_model=module,
        peak_threshold=peak_threshold,
        cms_output_stride=config.model_config.head_configs.multi_class_bottomup.confmaps.output_stride,
        class_maps_output_stride=config.model_config.head_configs.multi_class_bottomup.class_maps.output_stride,
        refinement=refinement,
        integral_patch_size=integral_patch_size,
        return_confmaps=return_confmaps,
        input_scale=preprocess_config.scale,
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        bottomup_config=config,
        backbone_type=backbone_type,
        max_instances=max_instances,
    )


def _build_bottomup_segmentation(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    return_confmaps: bool,
    preprocess_config: Any,
    fg_threshold: float = 0.5,
    min_mask_area: int = 0,
    max_instances: Optional[int] = None,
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
) -> LoadedAssets:
    """Load a ``BottomUpSegmentationLightningModule`` and wrap it for inference.

    ``integral_refinement`` / ``integral_patch_size`` / ``return_confmaps`` are
    accepted for a uniform ``common_kwargs`` call signature but are unused
    (segmentation has no keypoint peak refinement / confmaps).

    ``min_mask_area`` (original-image pixels) drops tiny spurious predicted
    masks (over-segmentation); ``0`` disables it. It is carried on the
    inference model and applied in ``SegmentationLayer.postprocess``.
    """
    module, config, backbone_type = _load_lightning_module(
        BottomUpSegmentationLightningModule,
        ckpt_path,
        model_type="bottomup_segmentation",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Mask-only labels may carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for segmentation
        skeletons = []

    max_stride = config.model_config.backbone_config[backbone_type]["max_stride"]
    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    seg_cfg = config.model_config.head_configs.bottomup_segmentation
    output_stride = seg_cfg.segmentation.output_stride

    inference_model = BottomUpSegmentationInferenceModel(
        torch_model=module,
        fg_threshold=fg_threshold,
        peak_threshold=peak_threshold,
        output_stride=output_stride,
        input_scale=preprocess_config.scale,
        min_mask_area=min_mask_area,
        max_instances=max_instances,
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
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        bottomup_config=config,
        backbone_type=backbone_type,
        max_stride=max_stride,
    )


def _build_semantic_segmentation(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    return_confmaps: bool,
    preprocess_config: Any,
    fg_threshold: float = 0.5,
    min_mask_area: int = 0,
    full_res_masks: bool = False,
    mask_output: str = "mask",
    polygon_epsilon: float = 0.01,
) -> LoadedAssets:
    """Load a ``SemanticSegmentationLightningModule`` and wrap it for inference.

    Whole-frame foreground/background segmentation: a lone ``SegmentationHead``
    with NO instance grouping. ``peak_threshold`` / ``integral_refinement`` /
    ``integral_patch_size`` / ``return_confmaps`` are accepted for a uniform
    ``common_kwargs`` call signature but are unused (semantic segmentation has no
    center peaks / keypoint refinement / confmaps).

    ``min_mask_area`` (original-image pixels) drops a tiny spurious predicted
    mask; ``0`` disables it. It is carried on the inference model and applied in
    ``SemanticSegmentationLayer.postprocess``.

    The full training config is stashed on ``LoadedAssets.bottomup_config`` (the
    whole-frame-seg slot that ``_tiling_source_cfg`` / ``_resolve_tiling_cfg``
    read), so an enabled ``data_config.preprocessing.tiling`` auto-routes to the
    tiled semantic layer at select time.
    """
    module, config, backbone_type = _load_lightning_module(
        SemanticSegmentationLightningModule,
        ckpt_path,
        model_type="semantic_segmentation",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Mask-only labels may carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for segmentation
        skeletons = []

    max_stride = config.model_config.backbone_config[backbone_type]["max_stride"]
    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    seg_cfg = config.model_config.head_configs.semantic_segmentation
    output_stride = seg_cfg.segmentation.output_stride

    inference_model = SemanticSegmentationInferenceModel(
        torch_model=module,
        fg_threshold=fg_threshold,
        output_stride=output_stride,
        input_scale=preprocess_config.scale,
        min_mask_area=min_mask_area,
        full_res_masks=full_res_masks,
        mask_output=mask_output,
        polygon_epsilon=polygon_epsilon,
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        bottomup_config=config,
        backbone_type=backbone_type,
        max_stride=max_stride,
    )


def _build_bbox(
    ckpt_path: str,
    *,
    model_type: str,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    return_confmaps: bool,
    preprocess_config: Any,
    max_instances: Optional[int] = None,
    nms_iou: Optional[float] = None,
) -> LoadedAssets:
    """Load a ``bbox_*`` detector and wrap it for inference.

    ``peak_threshold`` is the detection score threshold and ``max_instances`` caps
    detections per frame (default 100). ``nms_iou`` is the class-wise IoU-NMS
    threshold (``None``: the style's default, 0.45 for SSD and off for CenterNet;
    ``1.0`` suppresses nothing). ``integral_refinement`` /
    ``integral_patch_size`` / ``return_confmaps`` are accepted for the uniform
    ``common_kwargs`` call signature but unused (detectors have no keypoints).
    The decoder (style, categories, anchors, NMS) is rebuilt from the saved head
    config, so inference uses exactly the trained anchors.
    """
    from sleap_nn.inference.bbox import BBoxDecoder, BBoxInferenceModel
    from sleap_nn.training.lightning_modules import (
        BBoxCenterNetLightningModule,
        BBoxDetrLightningModule,
        BBoxSSDLightningModule,
    )

    cls = {
        "bbox_centernet": BBoxCenterNetLightningModule,
        "bbox_ssd": BBoxSSDLightningModule,
        "bbox_detr": BBoxDetrLightningModule,
    }[model_type]
    module, config, backbone_type = _load_lightning_module(
        cls,
        ckpt_path,
        model_type=model_type,
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Box-only labels may carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for detection
        skeletons = []
    max_stride = config.model_config.backbone_config[backbone_type]["max_stride"]
    preprocess_config = _resolve_preprocess_config(preprocess_config, config)
    head_configs = config.model_config.head_configs
    decoder = BBoxDecoder.from_head_configs(
        model_type,
        head_configs,
        score_threshold=float(peak_threshold),
        iou_threshold="default" if nms_iou is None else float(nms_iou),
        max_detections=max_instances,
    )
    output_stride = min(
        head_configs[model_type][leaf].output_stride
        for leaf in head_configs[model_type]
    )
    inference_model = BBoxInferenceModel(
        torch_model=module,
        decoder=decoder,
        input_scale=preprocess_config.scale,
        output_stride=output_stride,
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        bottomup_config=config,
        backbone_type=backbone_type,
        max_stride=max_stride,
        max_instances=max_instances,
    )


def _build_embedding(
    ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: float,
    integral_refinement: str,
    integral_patch_size: int,
    return_confmaps: bool,
    preprocess_config: Any,
) -> LoadedAssets:
    """Load an ``EmbeddingLightningModule`` and wrap it for inference.

    The single-stage (precropped / mask-driven) embedder. ``integral_*`` /
    ``return_confmaps`` are accepted for the uniform ``common_kwargs`` signature
    but unused (embeddings have no peak finding / confmaps).
    """
    module, config, backbone_type = _load_lightning_module(
        EmbeddingLightningModule,
        ckpt_path,
        model_type="embedding",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Mask-only labels carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for embeddings
        skeletons = []

    max_stride = config.model_config.backbone_config[backbone_type]["max_stride"]
    preprocess_config = _resolve_preprocess_config(preprocess_config, config)

    emb_head = config.model_config.head_configs.embedding.embedding
    emb_ensure_rgb, emb_ensure_grayscale = _resolve_embedding_channels(config)
    inference_model = EmbeddingInferenceModel(
        torch_model=module,
        embedding_dim=int(emb_head.embedding_dim),
        output_stride=int(emb_head.output_stride),
        max_stride=int(max_stride),
        input_scale=config.data_config.preprocessing.scale,
        crop_size=int(config.data_config.preprocessing.crop_size),
        ensure_grayscale=emb_ensure_grayscale,
        ensure_rgb=emb_ensure_rgb,
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        backbone_type=backbone_type,
        max_stride=max_stride,
        confmap_config=config,
    )


def _build_topdown_embedding(
    centroid_ckpt_path: Optional[str],
    embedding_ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: Union[float, List[float]],
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
    anchor_part: Optional[str],
) -> LoadedAssets:
    """Load a centroid + ``embedding`` pair for the composed re-ID path.

    Mirrors :func:`_build_topdown_segmentation`, but the second stage is the
    appearance embedder (no keypoint peak finding / no mask): the centroid stage
    supplies crop centers on the raw video and the embedder maps each crop to an
    L2-normalized vector. When ``centroid_ckpt_path`` is ``None`` the centroid
    stage falls back to GT user-instance centroids
    (``CentroidCrop(use_gt_centroids=True)``) -- reachable only by calling this
    function directly: ``load_model_assets`` routes an embedding dir with no
    centroid dir to the single-stage, mask-driven ``EmbeddingLayer`` instead, so
    it never passes ``None`` here.

    The crop size comes from the embedding config (a crop-level property), and the
    composed inference model carries the ``CentroidCrop`` (stage 1) +
    :class:`EmbeddingInferenceModel` (stage 2) the same way the seg path carries the
    mask model.
    """
    centroid_peak_threshold = (
        peak_threshold[0] if isinstance(peak_threshold, list) else peak_threshold
    )

    centroid_config = None
    centroid_model = None
    centroid_backbone_type = None
    if centroid_ckpt_path is not None:
        centroid_model, centroid_config, centroid_backbone_type = (
            _load_lightning_module(
                CentroidLightningModule,
                centroid_ckpt_path,
                model_type="centroid",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )

    emb_module, emb_config, emb_backbone_type = _load_lightning_module(
        EmbeddingLightningModule,
        embedding_ckpt_path,
        model_type="embedding",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Embedding labels carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(emb_config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for embeddings
        skeletons = []

    # Resolve preprocess_config: centroid first (sizematcher), then embedding (which
    # carries the crop_size), without clobbering an explicit user crop_size.
    preprocess_config = _normalize_preprocess_config(preprocess_config)
    user_crop_size = preprocess_config.crop_size
    if centroid_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, centroid_config
        )
    preprocess_config = _resolve_preprocess_config(preprocess_config, emb_config)
    emb_crop = emb_config.data_config.preprocessing.crop_size
    if user_crop_size is None and emb_crop is not None:
        preprocess_config.crop_size = emb_crop

    emb_head = emb_config.model_config.head_configs.embedding.embedding

    # anchor_ind is only used by the GT-centroid crop path; the embedding model
    # usually has no skeleton anchor, so this only fires when a real anchor_part +
    # skeleton exist. Falling back to the TRAINED anchor (as the seg path does)
    # matters: `EmbeddingDataset` centers its training crops on it, so honoring only
    # a CLI override would crop a differently-centered image than the embedder saw.
    emb_anchor = OmegaConf.select(emb_head, "anchor_part", default=None)
    anchor_ind = None
    if anchor_part is not None and skeletons:
        # An explicit override names a node: a typo should not be silently ignored.
        anchor_ind = skeletons[0].node_names.index(anchor_part)
    elif emb_anchor is not None and skeletons:
        # The trained anchor is resolved leniently, mirroring `EmbeddingDataset`:
        # embedding labels routinely carry a partial (or no) skeleton, and
        # `CentroidCrop` degrades an unresolved anchor to the fallback with a warning.
        names = skeletons[0].node_names
        anchor_ind = names.index(emb_anchor) if emb_anchor in names else None

    # Crop geometry must reproduce what the EMBEDDER was trained with, so the knobs
    # come off its head config rather than the centroid model's (#586).
    centroid_method, centroid_fallback = _resolve_centroid_method(emb_head, anchor_part)
    max_stride_emb = emb_config.model_config.backbone_config[emb_backbone_type][
        "max_stride"
    ]

    # Build CentroidCrop (real model OR GT-centroid fallback).
    if centroid_config is None:
        centroid_crop = CentroidCrop(
            use_gt_centroids=True,
            crop_hw=crop_hw(preprocess_config.crop_size),
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
            return_crops=True,
        )
    else:
        max_stride_centroid = centroid_config.model_config.backbone_config[
            centroid_backbone_type
        ]["max_stride"]
        centroid_crop = CentroidCrop(
            torch_model=centroid_model,
            peak_threshold=centroid_peak_threshold,
            output_stride=centroid_config.model_config.head_configs.centroid.confmaps.output_stride,
            refinement=resolve_refinement(integral_refinement, peaks="centroid"),
            integral_patch_size=integral_patch_size,
            return_confmaps=return_confmaps,
            return_crops=True,
            max_instances=max_instances,
            max_stride=max_stride_centroid,
            input_scale=centroid_config.data_config.preprocessing.scale,
            crop_hw=crop_hw(preprocess_config.crop_size),
            use_gt_centroids=False,
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
        )

    emb_ensure_rgb, emb_ensure_grayscale = _resolve_embedding_channels(emb_config)
    emb_model = EmbeddingInferenceModel(
        torch_model=emb_module,
        embedding_dim=int(emb_head.embedding_dim),
        output_stride=int(emb_head.output_stride),
        max_stride=int(max_stride_emb),
        input_scale=emb_config.data_config.preprocessing.scale,
        crop_size=int(preprocess_config.crop_size),
        ensure_grayscale=emb_ensure_grayscale,
        ensure_rgb=emb_ensure_rgb,
    )

    inference_model = TopDownInferenceModel(
        centroid_crop=centroid_crop, instance_peaks=emb_model
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        centroid_config=centroid_config,
        confmap_config=emb_config,
        backbone_type=emb_backbone_type or centroid_backbone_type,
    )


def _flip_test_idx(skeleton: Any, part_names: Optional[List[str]]) -> torch.Tensor:
    """Confmap-channel permutation for flip-test, from the skeleton symmetries.

    Channels follow the head's ``part_names`` (the skeleton's node order when
    unset); symmetry pairs with a node the head does not predict are skipped.
    Without any symmetries the mirrored confmaps are averaged channel for
    channel, which is right only when no node has a left/right partner, so
    this warns.

    Args:
        skeleton: The model's ``sio.Skeleton``.
        part_names: The confmap head's ``part_names`` (``None``: skeleton nodes).

    Returns:
        ``(n_channels,)`` long permutation (see :func:`flip_idx_from_symmetries`).
    """
    names = list(part_names) if part_names else [n.name for n in skeleton.nodes]
    pairs = []
    for symmetry in getattr(skeleton, "symmetries", None) or []:
        node_a, node_b = (node.name for node in symmetry)
        if node_a in names and node_b in names:
            pairs.append((names.index(node_a), names.index(node_b)))
    if not pairs:
        logger.warning(
            "flip_test: the skeleton has no symmetries, so the mirrored confmaps "
            "are averaged without swapping any left/right nodes. This is only "
            "correct if no node has a left/right partner; otherwise define the "
            "symmetries in the skeleton and retrain, or turn flip_test off."
        )
    return flip_idx_from_symmetries(len(names), pairs)


def _build_topdown(
    centroid_ckpt_path: Optional[str],
    confmap_ckpt_path: Optional[str],
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: Union[float, List[float]],
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
    anchor_part: Optional[str],
    flip_test: bool = False,
) -> LoadedAssets:
    if isinstance(peak_threshold, list):
        centroid_peak_threshold = peak_threshold[0]
        centered_instance_peak_threshold = peak_threshold[1]
    else:
        centroid_peak_threshold = peak_threshold
        centered_instance_peak_threshold = peak_threshold

    centroid_config = None
    centroid_model = None
    centroid_backbone_type = None
    confmap_config = None
    confmap_model = None
    centered_instance_backbone_type = None
    skeletons = None

    if centroid_ckpt_path is not None:
        centroid_model, centroid_config, centroid_backbone_type = (
            _load_lightning_module(
                CentroidLightningModule,
                centroid_ckpt_path,
                model_type="centroid",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )
        skeletons = get_skeleton_from_config(centroid_config.data_config.skeletons)

    if confmap_ckpt_path is not None:
        confmap_model, confmap_config, centered_instance_backbone_type = (
            _load_lightning_module(
                TopDownCenteredInstanceLightningModule,
                confmap_ckpt_path,
                model_type="centered_instance",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )
        skeletons = get_skeleton_from_config(confmap_config.data_config.skeletons)

    # Resolve preprocess_config from both training configs. The confmap
    # config supplies crop_size (absent from centroid training configs),
    # so resolve centroid first, then confmap to fill remaining Nones.
    # Capture whether the caller explicitly supplied a crop_size/scale so the
    # confmap default below does not override an intentional user value.
    preprocess_config = _normalize_preprocess_config(preprocess_config)
    user_crop_size = preprocess_config.crop_size
    user_scale = preprocess_config.scale
    if centroid_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, centroid_config
        )
    if confmap_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, confmap_config
        )
        # crop_size is a centered-instance property: force it from the confmap
        # config so a stray non-null centroid crop_size can't win — but only
        # when the caller didn't supply an explicit crop_size (legacy parity;
        # #584).
        confmap_crop = confmap_config.data_config.preprocessing.crop_size
        if user_crop_size is None and confmap_crop is not None:
            preprocess_config.crop_size = confmap_crop

    # scale is per-stage like crop_size: an explicit --input_scale override
    # (user_scale) applies to both stages, but absent one, each stage must use
    # its OWN trained scale rather than inheriting the other stage's value
    # through the shared preprocess_config (the two models' training scales
    # commonly differ — e.g. a lower-res centroid model).
    centroid_scale = user_scale
    if centroid_scale is None and centroid_config is not None:
        centroid_scale = centroid_config.data_config.preprocessing.scale
    confmap_scale = user_scale
    if confmap_scale is None and confmap_config is not None:
        confmap_scale = confmap_config.data_config.preprocessing.scale

    # Resolve anchor_ind
    if anchor_part is not None:
        anchor_ind = skeletons[0].node_names.index(anchor_part)
    else:
        anch_pt = None
        if centroid_config is not None:
            anch_pt = (
                centroid_config.model_config.head_configs.centroid.confmaps.anchor_part
            )
        if confmap_config is not None:
            anch_pt = (
                confmap_config.model_config.head_configs.centered_instance.confmaps.anchor_part
            )
        anchor_ind = (
            skeletons[0].node_names.index(primary_anchor_part(anch_pt))
            if anch_pt is not None
            else None
        )
    # Crop geometry follows the crop-CONSUMING model when there is one, else the
    # centroid model's own config (#586).
    _crop_head = (
        confmap_config.model_config.head_configs.centered_instance.confmaps
        if confmap_config is not None
        else (
            centroid_config.model_config.head_configs.centroid.confmaps
            if centroid_config is not None
            else None
        )
    )
    centroid_method, centroid_fallback = _resolve_centroid_method(
        _crop_head, anchor_part
    )

    # Build CentroidCrop
    return_crops = confmap_model is not None
    if centroid_config is None:
        centroid_crop = CentroidCrop(
            use_gt_centroids=True,
            crop_hw=crop_hw(preprocess_config.crop_size),
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
            return_crops=return_crops,
        )
    else:
        max_stride_centroid = centroid_config.model_config.backbone_config[
            centroid_backbone_type
        ]["max_stride"]
        centroid_crop = CentroidCrop(
            torch_model=centroid_model,
            peak_threshold=centroid_peak_threshold,
            output_stride=centroid_config.model_config.head_configs.centroid.confmaps.output_stride,
            refinement=resolve_refinement(integral_refinement, peaks="centroid"),
            integral_patch_size=integral_patch_size,
            return_confmaps=return_confmaps,
            return_crops=return_crops,
            max_instances=max_instances,
            max_stride=max_stride_centroid,
            input_scale=centroid_scale,
            crop_hw=crop_hw(preprocess_config.crop_size),
            use_gt_centroids=False,
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
        )

    # Build FindInstancePeaks
    if confmap_config is None:
        instance_peaks = FindInstancePeaksGroundTruth()
    else:
        max_stride_inst = confmap_config.model_config.backbone_config[
            centered_instance_backbone_type
        ]["max_stride"]
        ci_confmaps = (
            confmap_config.model_config.head_configs.centered_instance.confmaps
        )
        instance_peaks = FindInstancePeaks(
            torch_model=confmap_model,
            peak_threshold=centered_instance_peak_threshold,
            output_stride=ci_confmaps.output_stride,
            # Top-down keypoints default to DARK, blurred with the training sigma.
            refinement=resolve_refinement(integral_refinement, auto="dark"),
            integral_patch_size=integral_patch_size,
            return_confmaps=return_confmaps,
            max_stride=max_stride_inst,
            input_scale=confmap_scale,
            dark_blur_sigma=float(ci_confmaps.sigma),
            flip_test=flip_test,
            flip_idx=(
                _flip_test_idx(skeletons[0], ci_confmaps.part_names)
                if flip_test
                else None
            ),
        )

    inference_model = TopDownInferenceModel(
        centroid_crop=centroid_crop, instance_peaks=instance_peaks
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        centroid_config=centroid_config,
        confmap_config=confmap_config,
        backbone_type=centered_instance_backbone_type or centroid_backbone_type,
    )


def _build_topdown_segmentation(
    centroid_ckpt_path: Optional[str],
    seg_ckpt_path: str,
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: Union[float, List[float]],
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
    anchor_part: Optional[str],
    fg_threshold: float = 0.5,
    mask_output: str = "mask",
    polygon_epsilon: float = 0.01,
) -> LoadedAssets:
    """Load a centroid + ``centered_instance_segmentation`` pair for top-down seg.

    Mirrors :func:`_build_topdown` but the second stage is a per-crop mask model
    (no keypoint peak finding). When ``centroid_ckpt_path`` is ``None`` the
    centroid stage falls back to GT user-instance centroids
    (``CentroidCrop(use_gt_centroids=True)`` — the post-train auto-eval / GT-crop
    path), exactly like ``_build_topdown(centroid_ckpt_path=None)``.

    The crop size comes from the seg config (a centered-instance property);
    ``output_stride`` / ``fg_threshold`` / ``mask_output`` / ``polygon_epsilon``
    drive mask emission and packaging.
    """
    if isinstance(peak_threshold, list):
        centroid_peak_threshold = peak_threshold[0]
    else:
        centroid_peak_threshold = peak_threshold

    centroid_config = None
    centroid_model = None
    centroid_backbone_type = None

    if centroid_ckpt_path is not None:
        centroid_model, centroid_config, centroid_backbone_type = (
            _load_lightning_module(
                CentroidLightningModule,
                centroid_ckpt_path,
                model_type="centroid",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )

    seg_model, seg_config, seg_backbone_type = _load_lightning_module(
        TopDownCenteredInstanceSegmentationLightningModule,
        seg_ckpt_path,
        model_type="centered_instance_segmentation",
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
    )
    # Seg labels may carry no skeleton; tolerate an empty/missing one.
    try:
        skeletons = get_skeleton_from_config(seg_config.data_config.skeletons)
    except Exception:  # noqa: BLE001 — skeleton is optional for segmentation
        skeletons = []

    # Resolve preprocess_config: centroid first (sizematcher), then seg (which
    # carries the crop_size — a centered-instance property), without clobbering an
    # explicit user crop_size.
    preprocess_config = _normalize_preprocess_config(preprocess_config)
    user_crop_size = preprocess_config.crop_size
    user_scale = preprocess_config.scale
    if centroid_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, centroid_config
        )
    preprocess_config = _resolve_preprocess_config(preprocess_config, seg_config)
    seg_crop = seg_config.data_config.preprocessing.crop_size
    if user_crop_size is None and seg_crop is not None:
        preprocess_config.crop_size = seg_crop

    # scale is per-stage like crop_size: an explicit --input_scale override
    # (user_scale) applies to both stages, but absent one, each stage must use
    # its OWN trained scale rather than inheriting the other stage's value
    # through the shared preprocess_config.
    centroid_scale = user_scale
    if centroid_scale is None and centroid_config is not None:
        centroid_scale = centroid_config.data_config.preprocessing.scale
    seg_scale = user_scale
    if seg_scale is None:
        seg_scale = seg_config.data_config.preprocessing.scale

    # Resolve anchor_ind (only used by the GT-centroid crop path; the real
    # centroid model supplies crop centers directly).
    seg_anchor = (
        seg_config.model_config.head_configs.centered_instance_segmentation.segmentation.anchor_part
    )
    anch_pt = anchor_part if anchor_part is not None else seg_anchor
    anchor_ind = None
    if anch_pt is not None and skeletons:
        anchor_ind = skeletons[0].node_names.index(anch_pt)
    centroid_method, centroid_fallback = _resolve_centroid_method(
        seg_config.model_config.head_configs.centered_instance_segmentation.segmentation,
        anchor_part,
    )

    output_stride = (
        seg_config.model_config.head_configs.centered_instance_segmentation.segmentation.output_stride
    )
    max_stride_seg = seg_config.model_config.backbone_config[seg_backbone_type][
        "max_stride"
    ]

    # Build CentroidCrop (real model OR GT-centroid fallback).
    if centroid_config is None:
        centroid_crop = CentroidCrop(
            use_gt_centroids=True,
            crop_hw=crop_hw(preprocess_config.crop_size),
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
            return_crops=True,
        )
    else:
        max_stride_centroid = centroid_config.model_config.backbone_config[
            centroid_backbone_type
        ]["max_stride"]
        centroid_crop = CentroidCrop(
            torch_model=centroid_model,
            peak_threshold=centroid_peak_threshold,
            output_stride=centroid_config.model_config.head_configs.centroid.confmaps.output_stride,
            refinement=resolve_refinement(integral_refinement, peaks="centroid"),
            integral_patch_size=integral_patch_size,
            return_confmaps=return_confmaps,
            return_crops=True,
            max_instances=max_instances,
            max_stride=max_stride_centroid,
            input_scale=centroid_scale,
            crop_hw=crop_hw(preprocess_config.crop_size),
            use_gt_centroids=False,
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
        )

    instance_masks = CenteredInstanceMaskInferenceModel(
        torch_model=seg_model,
        output_stride=output_stride,
        input_scale=seg_scale,
        max_stride=max_stride_seg,
        fg_threshold=fg_threshold,
        mask_output=mask_output,
        polygon_epsilon=polygon_epsilon,
    )

    inference_model = TopDownInferenceModel(
        centroid_crop=centroid_crop, instance_peaks=instance_masks
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        centroid_config=centroid_config,
        confmap_config=seg_config,
        backbone_type=seg_backbone_type or centroid_backbone_type,
    )


def _build_topdown_multiclass(
    centroid_ckpt_path: Optional[str],
    confmap_ckpt_path: Optional[str],
    *,
    device: str,
    backbone_ckpt_path: Optional[str],
    head_ckpt_path: Optional[str],
    peak_threshold: Union[float, List[float]],
    integral_refinement: str,
    integral_patch_size: int,
    max_instances: Optional[int],
    return_confmaps: bool,
    preprocess_config: Any,
    anchor_part: Optional[str],
) -> LoadedAssets:
    if isinstance(peak_threshold, list):
        centroid_peak_threshold = peak_threshold[0]
        centered_instance_peak_threshold = peak_threshold[1]
    else:
        centroid_peak_threshold = peak_threshold
        centered_instance_peak_threshold = peak_threshold

    centroid_config = None
    centroid_model = None
    centroid_backbone_type = None
    confmap_config = None
    confmap_model = None
    centered_instance_backbone_type = None
    skeletons = None

    if centroid_ckpt_path is not None:
        centroid_model, centroid_config, centroid_backbone_type = (
            _load_lightning_module(
                CentroidLightningModule,
                centroid_ckpt_path,
                model_type="centroid",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )
        skeletons = get_skeleton_from_config(centroid_config.data_config.skeletons)

    if confmap_ckpt_path is not None:
        confmap_model, confmap_config, centered_instance_backbone_type = (
            _load_lightning_module(
                TopDownCenteredInstanceMultiClassLightningModule,
                confmap_ckpt_path,
                model_type="multi_class_topdown",
                device=device,
                backbone_ckpt_path=backbone_ckpt_path,
                head_ckpt_path=head_ckpt_path,
            )
        )
        skeletons = get_skeleton_from_config(confmap_config.data_config.skeletons)

    # Capture whether the caller explicitly supplied a crop_size/scale so the
    # confmap default below does not override an intentional user value.
    preprocess_config = _normalize_preprocess_config(preprocess_config)
    user_crop_size = preprocess_config.crop_size
    user_scale = preprocess_config.scale
    if centroid_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, centroid_config
        )
    if confmap_config is not None:
        preprocess_config = _resolve_preprocess_config(
            preprocess_config, confmap_config
        )
        # crop_size is a centered-instance property: force it from the confmap
        # config so a stray non-null centroid crop_size can't win — but only
        # when the caller didn't supply an explicit crop_size (legacy parity;
        # #584).
        confmap_crop = confmap_config.data_config.preprocessing.crop_size
        if user_crop_size is None and confmap_crop is not None:
            preprocess_config.crop_size = confmap_crop

    # scale is per-stage like crop_size: an explicit --input_scale override
    # (user_scale) applies to both stages, but absent one, each stage must use
    # its OWN trained scale rather than inheriting the other stage's value
    # through the shared preprocess_config.
    centroid_scale = user_scale
    if centroid_scale is None and centroid_config is not None:
        centroid_scale = centroid_config.data_config.preprocessing.scale
    confmap_scale = user_scale
    if confmap_scale is None and confmap_config is not None:
        confmap_scale = confmap_config.data_config.preprocessing.scale

    # Resolve anchor_ind
    if anchor_part is not None:
        anchor_ind = skeletons[0].node_names.index(anchor_part)
    else:
        anch_pt = None
        if centroid_config is not None:
            anch_pt = (
                centroid_config.model_config.head_configs.centroid.confmaps.anchor_part
            )
        if confmap_config is not None:
            anch_pt = (
                confmap_config.model_config.head_configs.multi_class_topdown.confmaps.anchor_part
            )
        anchor_ind = (
            skeletons[0].node_names.index(primary_anchor_part(anch_pt))
            if anch_pt is not None
            else None
        )
    _crop_head = (
        confmap_config.model_config.head_configs.multi_class_topdown.confmaps
        if confmap_config is not None
        else (
            centroid_config.model_config.head_configs.centroid.confmaps
            if centroid_config is not None
            else None
        )
    )
    centroid_method, centroid_fallback = _resolve_centroid_method(
        _crop_head, anchor_part
    )

    return_crops = confmap_model is not None
    if centroid_config is None:
        centroid_crop = CentroidCrop(
            use_gt_centroids=True,
            crop_hw=crop_hw(preprocess_config.crop_size),
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
            return_crops=return_crops,
        )
    else:
        max_stride_centroid = centroid_config.model_config.backbone_config[
            centroid_backbone_type
        ]["max_stride"]
        centroid_crop = CentroidCrop(
            torch_model=centroid_model,
            peak_threshold=centroid_peak_threshold,
            output_stride=centroid_config.model_config.head_configs.centroid.confmaps.output_stride,
            refinement=resolve_refinement(integral_refinement, peaks="centroid"),
            integral_patch_size=integral_patch_size,
            return_confmaps=return_confmaps,
            return_crops=return_crops,
            max_instances=max_instances,
            max_stride=max_stride_centroid,
            input_scale=centroid_scale,
            crop_hw=crop_hw(preprocess_config.crop_size),
            use_gt_centroids=False,
            anchor_ind=anchor_ind,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
        )

    max_stride_inst = confmap_config.model_config.backbone_config[
        centered_instance_backbone_type
    ]["max_stride"]
    instance_peaks = TopDownMultiClassFindInstancePeaks(
        torch_model=confmap_model,
        peak_threshold=centered_instance_peak_threshold,
        output_stride=confmap_config.model_config.head_configs.multi_class_topdown.confmaps.output_stride,
        # Top-down keypoints default to DARK, blurred with the training sigma.
        refinement=resolve_refinement(integral_refinement, auto="dark"),
        integral_patch_size=integral_patch_size,
        return_confmaps=return_confmaps,
        max_stride=max_stride_inst,
        input_scale=confmap_scale,
        dark_blur_sigma=float(
            confmap_config.model_config.head_configs.multi_class_topdown.confmaps.sigma
        ),
    )

    inference_model = TopDownInferenceModel(
        centroid_crop=centroid_crop, instance_peaks=instance_peaks
    )
    return LoadedAssets(
        inference_model=inference_model,
        preprocess_config=preprocess_config,
        skeletons=skeletons,
        centroid_config=centroid_config,
        confmap_config=confmap_config,
        backbone_type=centered_instance_backbone_type or centroid_backbone_type,
    )


# ─────────────────────────────────────────────────────────────────────────
# Top-level entry point
# ─────────────────────────────────────────────────────────────────────────


def load_model_assets(
    model_paths: List[str],
    *,
    device: str = "cpu",
    backbone_ckpt_path: Optional[str] = None,
    head_ckpt_path: Optional[str] = None,
    peak_threshold: Union[float, List[float]] = 0.2,
    integral_refinement: str = "auto",
    integral_patch_size: int = 5,
    max_instances: Optional[int] = None,
    return_confmaps: bool = False,
    preprocess_config: Optional[Any] = None,
    anchor_part: Optional[str] = None,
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
    flip_test: bool = False,
    node_filter: Optional[Union[str, List[str]]] = None,
    strip_prefix: Optional[Union[bool, str]] = None,
) -> tuple[LoadedAssets, List[str]]:
    """Load checkpoints and build inference models.

    Each entry in ``model_paths`` may be a model directory, or a path to its
    ``best.ckpt`` checkpoint or ``training_config.{yaml,json}`` config file; every
    form is resolved to the model directory (#575).

    The five bottom-up PAF grouping knobs (``max_edge_length_ratio``,
    ``dist_penalty_weight``, ``n_points``, ``min_instance_peaks``,
    ``min_line_scores``) are forwarded ONLY to the plain bottom-up builder
    (legacy applied them only to ``BottomUpPredictor``); they are inert for
    other model types. Likewise ``fg_threshold`` / ``min_mask_area`` are
    forwarded ONLY to the bottom-up segmentation builder, and ``bbox_nms_iou``
    only to the ``bbox_*`` detector builder.

    ``integral_refinement`` is resolved per stage
    (:func:`~sleap_nn.inference.ops.peaks.resolve_refinement`): ``"auto"`` is
    DARK for the top-down keypoint stage (``centered_instance`` /
    ``multi_class_topdown``) and integral regression everywhere else.
    ``flip_test`` (centered-instance models only) runs the centered-instance
    model on mirrored crops too and averages the confmaps, swapping the
    skeleton's symmetric nodes.

    ``node_filter`` (``single_instance`` / ``centered_instance`` only) keeps a
    subset of the confmap channels: a list of node names, or a string prefix such
    as ``"lab_a/"``. The confmap head's output conv is sliced to those channels
    (the others are never computed) and the skeleton restricted to them, with
    their edges and symmetries and the flip-test permutation recomputed;
    ``strip_prefix`` (``True``: the filter's prefix, or a string) renames the
    output nodes. See :mod:`sleap_nn.inference.node_filter`.

    Raises:
        ValueError: On an unknown ``integral_refinement``, ``"dark"`` /
            ``"local"`` with a bottom-up model, ``flip_test`` without a
            ``centered_instance`` model, or a ``node_filter`` that selects nothing
            or targets another model type.

    Returns:
        ``(loaded_assets, model_types)`` — *model_types* is the list of
        detected model types (one per path in *model_paths*).
    """
    preprocess_config = _normalize_preprocess_config(preprocess_config)

    # Accept a model directory, a best.ckpt path, or a training_config.{yaml,json}
    # path for each entry; resolve every form to its model directory before
    # detection/dispatch (the builders below index back into model_paths and join
    # `best.ckpt` onto it). #575.
    model_paths = [resolve_model_dir(mp) for mp in model_paths]
    for mp in model_paths:
        _refuse_unloadable_export(mp, n_paths=len(model_paths))

    model_types: List[str] = []
    configs: List[Any] = []
    for mp in model_paths:
        cfg, _ = _load_training_config(mp, warn=False)
        configs.append(cfg)
        model_types.append(get_model_type_from_cfg(config=cfg))

    # Reject duplicate model types up front. The dispatch below picks the
    # FIRST path of a given type via `model_types.index(...)`, so passing two
    # paths of the same type (e.g. two centroid dirs) would otherwise
    # silently use only one and drop the other with no indication anything
    # was wrong. (Detecting an *unrelated* extra path -- one whose type isn't
    # consumed by whichever branch below ends up winning -- would need
    # dispatch-branch-aware validation; that's a separate, bigger follow-up,
    # not covered here.)
    resolve_refinement(integral_refinement)  # unknown names fail before loading
    if flip_test and "centered_instance" not in model_types:
        raise ValueError(
            "flip_test is implemented for top-down centered_instance models only; "
            f"detected types: {model_types}."
        )

    _seen_type_paths: dict = {}
    for mp, mt in zip(model_paths, model_types):
        if mt in _seen_type_paths:
            raise ValueError(
                f"Duplicate model type {mt!r} in --model_paths: got both "
                f"{_seen_type_paths[mt]!r} and {mp!r}. Pass only one model "
                "directory per type."
            )
        _seen_type_paths[mt] = mp

    common_kwargs = dict(
        device=device,
        backbone_ckpt_path=backbone_ckpt_path,
        head_ckpt_path=head_ckpt_path,
        peak_threshold=peak_threshold,
        integral_refinement=integral_refinement,
        integral_patch_size=integral_patch_size,
        return_confmaps=return_confmaps,
        preprocess_config=preprocess_config,
    )

    # Dispatch on detected model type. The order (bottomup checked before the
    # topdown family) differs from legacy but is inert for parity: each model
    # path is exactly one type and bottom-up is a single-stage model never
    # combined with a centroid/centered-instance pair, so the branches are
    # mutually exclusive (a mixed bottomup+topdown path list is not a supported
    # workflow and falls through to the final ValueError). #584.
    if "single_instance" in model_types:
        path = model_paths[model_types.index("single_instance")]
        assets = _build_single_instance(path, **common_kwargs)

    elif "bottomup" in model_types:
        path = model_paths[model_types.index("bottomup")]
        assets = _build_bottomup(
            path,
            max_instances=max_instances,
            max_edge_length_ratio=max_edge_length_ratio,
            dist_penalty_weight=dist_penalty_weight,
            n_points=n_points,
            min_instance_peaks=min_instance_peaks,
            min_line_scores=min_line_scores,
            **common_kwargs,
        )

    elif "multi_class_bottomup" in model_types:
        path = model_paths[model_types.index("multi_class_bottomup")]
        assets = _build_bottomup_multiclass(
            path, max_instances=max_instances, **common_kwargs
        )

    elif "bottomup_segmentation" in model_types:
        path = model_paths[model_types.index("bottomup_segmentation")]
        assets = _build_bottomup_segmentation(
            path,
            fg_threshold=fg_threshold,
            min_mask_area=min_mask_area,
            max_instances=max_instances,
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
            **common_kwargs,
        )

    elif "semantic_segmentation" in model_types:
        # Whole-frame semantic (foreground/background) segmentation. A single-stage
        # whole-frame model (never combined with a centroid), so it gets its own
        # top-level branch alongside bottomup_segmentation.
        path = model_paths[model_types.index("semantic_segmentation")]
        assets = _build_semantic_segmentation(
            path,
            fg_threshold=fg_threshold,
            min_mask_area=min_mask_area,
            full_res_masks=full_res_masks,
            mask_output=mask_output,
            polygon_epsilon=polygon_epsilon,
            **common_kwargs,
        )

    elif set(BBOX_MODEL_TYPES) & set(model_types):
        # Whole-frame bounding-box detectors. Alone they are single-stage; with a
        # crop-consuming top-down model they replace the centroid model as stage 1.
        detectors = [t for t in BBOX_MODEL_TYPES if t in model_types]
        if len(detectors) > 1:
            raise ValueError(
                f"Got two bounding-box detectors ({' and '.join(detectors)}); pass "
                "one."
            )
        model_type = detectors[0]
        path = model_paths[model_types.index(model_type)]
        stage_2 = [t for t in BBOX_STAGE_2_MODEL_TYPES if t in model_types]
        detector_kwargs = dict(common_kwargs)
        # `_resolve_preprocess_config` fills its argument in place: give the
        # detector its own copy of the caller's overrides, so its training values
        # (input scale, size matcher) do not leak into stage 2's resolution.
        detector_kwargs["preprocess_config"] = copy.deepcopy(preprocess_config)
        if isinstance(peak_threshold, (list, tuple)):
            # A per-stage [stage 1, stage 2] threshold: stage 1 is the detector.
            detector_kwargs["peak_threshold"] = peak_threshold[0]
        detector = _build_bbox(
            path,
            model_type=model_type,
            max_instances=max_instances,
            nms_iou=bbox_nms_iou,
            **detector_kwargs,
        )
        if not stage_2:
            if "centroid" in model_types:
                raise ValueError(
                    "Got a centroid model and a bounding-box detector but no "
                    "top-down model for them to feed; pass one first stage plus a "
                    "centered_instance / multi_class_topdown / "
                    "centered_instance_segmentation model, or the detector alone."
                )
            assets = detector
        else:
            if "centroid" in model_types:
                raise ValueError(
                    "Got both a centroid model and a bounding-box detector: pass one "
                    "of them as the first stage of the top-down pipeline."
                )
            if len(stage_2) > 1:
                raise ValueError(
                    f"A bounding-box detector feeds one top-down model; got {stage_2}."
                )
            stage_2_path = model_paths[model_types.index(stage_2[0])]
            builder = {
                "centered_instance": _build_topdown,
                "multi_class_topdown": _build_topdown_multiclass,
            }.get(stage_2[0])
            if builder is not None:
                # flip_test is a centered_instance (_build_topdown) knob.
                extra = {"flip_test": flip_test} if builder is _build_topdown else {}
                assets = builder(
                    None,
                    stage_2_path,
                    max_instances=max_instances,
                    anchor_part=anchor_part,
                    **extra,
                    **common_kwargs,
                )
            else:
                assets = _build_topdown_segmentation(
                    None,
                    stage_2_path,
                    max_instances=max_instances,
                    anchor_part=anchor_part,
                    fg_threshold=fg_threshold,
                    mask_output=mask_output,
                    polygon_epsilon=polygon_epsilon,
                    **common_kwargs,
                )
            assets.detector_assets = detector

    elif "embedding" in model_types:
        # Appearance-embedding (re-ID). Checked BEFORE the topdown family block:
        # a centroid + embedding pair has "centroid" in model_types, so it would
        # otherwise enter that block and silently drop the embedding dir.
        #   - centroid + embedding -> compose centroid -> crop -> embed on raw
        #     video (TopDownEmbeddingLayer).
        #   - embedding alone -> single-stage, mask-driven case (EmbeddingLayer).
        emb_path = model_paths[model_types.index("embedding")]
        centroid_path = (
            model_paths[model_types.index("centroid")]
            if "centroid" in model_types
            else None
        )
        if centroid_path is not None:
            assets = _build_topdown_embedding(
                centroid_path,
                emb_path,
                max_instances=max_instances,
                anchor_part=anchor_part,
                **common_kwargs,
            )
        else:
            assets = _build_embedding(emb_path, **common_kwargs)

    elif "centered_instance_segmentation" in model_types:
        # Top-down (crop-centered) instance segmentation. MUST be checked BEFORE
        # the topdown family block below: a centroid + centered_instance_segmentation
        # pair has "centroid" in model_types, so it would otherwise enter that block
        # and — finding neither "centered_instance" nor "multi_class_topdown" — fall
        # to the centroid-only else, SILENTLY DROPPING the seg dir (verify/v2 #1).
        seg_path = model_paths[model_types.index("centered_instance_segmentation")]
        centroid_path = (
            model_paths[model_types.index("centroid")]
            if "centroid" in model_types
            else None
        )
        assets = _build_topdown_segmentation(
            centroid_path,
            seg_path,
            max_instances=max_instances,
            anchor_part=anchor_part,
            fg_threshold=fg_threshold,
            mask_output=mask_output,
            polygon_epsilon=polygon_epsilon,
            **common_kwargs,
        )

    elif (
        "centroid" in model_types
        or "centered_instance" in model_types
        or "multi_class_topdown" in model_types
    ):
        centroid_path = None
        confmap_path = None
        if "centroid" in model_types:
            centroid_path = model_paths[model_types.index("centroid")]
        if "centered_instance" in model_types:
            confmap_path = model_paths[model_types.index("centered_instance")]
            assets = _build_topdown(
                centroid_path,
                confmap_path,
                max_instances=max_instances,
                anchor_part=anchor_part,
                flip_test=flip_test,
                **common_kwargs,
            )
        elif "multi_class_topdown" in model_types:
            confmap_path = model_paths[model_types.index("multi_class_topdown")]
            assets = _build_topdown_multiclass(
                centroid_path,
                confmap_path,
                max_instances=max_instances,
                anchor_part=anchor_part,
                **common_kwargs,
            )
        else:
            # centroid-only: still goes through _build_topdown with confmap=None
            assets = _build_topdown(
                centroid_path,
                None,
                max_instances=max_instances,
                anchor_part=anchor_part,
                **common_kwargs,
            )
    else:
        raise ValueError(
            f"Could not create inference assets from model paths:\n{model_paths}\n"
            f"Detected types: {model_types}"
        )

    if node_filter is not None:
        from sleap_nn.inference.node_filter import apply_node_filter

        apply_node_filter(assets, model_types, node_filter, strip_prefix)
    elif strip_prefix not in (None, False):
        raise ValueError("strip_prefix needs a node_filter.")

    _check_crop_stage(assets, model_types)
    return assets, model_types


# Crop-consuming model types a ``bbox_*`` detector can feed as stage 1.
BBOX_STAGE_2_MODEL_TYPES = (
    "centered_instance",
    "multi_class_topdown",
    "centered_instance_segmentation",
)


def _padding_difference_detail(det_cfg, crop_cfg, det_val, crop_val) -> str:
    """Describe how a ``bbox_padding`` difference changes the crop model's boxes.

    ``bbox_padding`` is added on every side of boxes derived from keypoints or
    masks, never to user-drawn boxes, so a size is stated only when both models
    derive their boxes (``bbox_source`` of ``instances`` or ``masks``).
    """
    sources = {
        OmegaConf.select(c, "data_config.bbox_source", default="auto") or "auto"
        for c in (det_cfg, crop_cfg)
    }
    if not sources <= {"instances", "masks"}:
        return (
            "where boxes are derived from keypoints or masks (padding is not added "
            "to user-drawn boxes), the detector's boxes and the boxes the crop "
            "model was trained on differ in size, so crops are scaled differently "
            "from training"
        )
    try:
        grow = 2 * (float(det_val or 0.0) - float(crop_val or 0.0))
    except (TypeError, ValueError):
        return "the boxes differ in size, so crops are scaled differently from training"
    return (
        f"each side of the detector's boxes is about {abs(grow):g} px "
        f"{'longer' if grow > 0 else 'shorter'} than in the boxes the crop model was "
        "trained on, so each animal fills its crop "
        f"{'less' if grow > 0 else 'more'} than in training"
    )


def _check_crop_stage(assets: LoadedAssets, model_types: List[str]) -> None:
    """Check that stage 1 can cut the crops the stage-2 model was trained on.

    A box-scaled stage-2 model (``crop_mode="bbox"``) needs boxes: a detector, or
    the GT-box fallback when it runs alone -- never a centroid model. With a
    detector, warn when the two models disagree on what a box is
    (``bbox_source`` / ``bbox_padding``), or when a fixed-crop stage-2 model was
    trained on crops centered on something other than the box center.
    """
    from sleap_nn.data.instance_cropping import BBOX_CROP_MODEL_TYPES, BBoxCropSpec

    crop_cfg = assets.confmap_config
    if crop_cfg is None or not any(t in BBOX_STAGE_2_MODEL_TYPES for t in model_types):
        return
    spec = BBoxCropSpec.from_config(crop_cfg)
    crop_type = next((t for t in BBOX_STAGE_2_MODEL_TYPES if t in model_types), None)
    if spec is not None and crop_type not in BBOX_CROP_MODEL_TYPES:
        raise ValueError(
            f"preprocessing.crop_mode='bbox' is supported for "
            f"{', '.join(BBOX_CROP_MODEL_TYPES)}, not {crop_type!r}."
        )
    if spec is not None and "centroid" in model_types:
        raise ValueError(
            "This centered-instance model crops each instance's bounding box "
            "(preprocessing.crop_mode='bbox'), so its first stage must be a "
            "bbox_centernet / bbox_ssd / bbox_detr detector, not a centroid model "
            "(or run it "
            "alone on labeled frames to use ground-truth boxes)."
        )
    detector = assets.detector_assets
    if detector is None:
        return
    det_cfg = detector.bottomup_config
    if det_cfg is None:
        return
    # A crop model trained on a detector's own boxes (warp path) shares its boxes.
    trained_on_detector = (
        OmegaConf.select(crop_cfg, "data_config.preprocessing.crop_pipeline") == "warp"
        and OmegaConf.select(crop_cfg, "data_config.preprocessing.crop_bbox_source")
        == "detector"
    )
    sources = [
        OmegaConf.select(c, "data_config.bbox_source", default="auto") or "auto"
        for c in (det_cfg, crop_cfg)
    ]
    for key, default in (("bbox_source", "auto"), ("bbox_padding", 0.0)):
        if trained_on_detector:
            break
        det_val = OmegaConf.select(det_cfg, f"data_config.{key}", default=default)
        crop_val = OmegaConf.select(crop_cfg, f"data_config.{key}", default=default)
        if key == "bbox_source" and "auto" in (det_val, crop_val):
            continue  # resolved per labels file; only explicit values compare
        if key == "bbox_padding":
            if sources == ["bboxes", "bboxes"]:
                continue  # padding is never added to user-drawn boxes
            det_val, crop_val = (float(v or 0.0) for v in (det_val, crop_val))
        if spec is not None and det_val != crop_val:
            if key == "bbox_padding":
                detail = _padding_difference_detail(
                    det_cfg, crop_cfg, det_val, crop_val
                )
            else:
                detail = (
                    "the two models define boxes differently, so crops are scaled "
                    "differently from training"
                )
            logger.warning(
                f"The detector was trained with data_config.{key}={det_val!r} but "
                f"the box-scaled centered-instance model with {key}={crop_val!r}: "
                f"{detail}. This is expected only if the two models were trained "
                f"with different {key} on purpose (see the box-scaled top-down "
                "guide)."
            )
    if spec is None:
        from sleap_nn.data.instance_centroids import centroid_method_from_config

        head = next(
            (
                crop_cfg.model_config.head_configs[t]
                for t in BBOX_STAGE_2_MODEL_TYPES
                if t in model_types
            ),
            None,
        )
        leaf = None
        if head is not None:
            leaf = next(
                (head[k] for k in ("confmaps", "segmentation") if k in head), None
            )
        method, _ = centroid_method_from_config(leaf)
        if method != "bbox_center":
            logger.warning(
                f"Crops will be centered on the detected box centers, but the "
                f"{model_types} crop model was trained on crops centered on its "
                f"{method!r} centroid. Train it with centroid_method: bbox_center "
                "(or crop_mode: bbox) to match."
            )
