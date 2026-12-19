"""Serializable configuration classes for specifying all data configuration parameters.

These configuration classes are intended to specify all
the parameters required to initialize the data config.
"""

from attrs import define, field, validators
from omegaconf import MISSING
from typing import Optional, Tuple, Any, Dict, List, Union
from loguru import logger
import sleap_io as sio
import yaml
from sleap_io.io.skeleton import SkeletonDecoder, SkeletonYAMLEncoder

from sleap_nn.config.utils import parse_hw


def validate_proportion(instance, attribute, value):
    """General Proportion Validation.

    Ensures all proportions are a 0<=float<=1.0
    """
    if not (0.0 <= value <= 1.0):
        message = f"{attribute.name} must be between 0.0 and 1.0, got {value}"
        logger.error(message)
        raise ValueError(message)


def validate_optional_positive_int(instance, attribute, value):
    """Allow None or a strictly-positive int.

    Used for `tile_size`, `tile_batch_size`, `samples_per_frame`, `steps_per_epoch`.
    """
    if value is None:
        return
    if not (isinstance(value, int) and value > 0):
        message = f"{attribute.name} must be a positive integer or None, got {value!r}"
        logger.error(message)
        raise ValueError(message)


def validate_optional_nonneg_int(instance, attribute, value):
    """Allow None or a non-negative int (e.g. `overlap`)."""
    if value is None:
        return
    if not (isinstance(value, int) and value >= 0):
        message = (
            f"{attribute.name} must be a non-negative integer or None, got {value!r}"
        )
        logger.error(message)
        raise ValueError(message)


def validate_fg_fraction(instance, attribute, value):
    """nnU-Net foreground oversample fraction: 0.0 <= value < 1.0 (never 1.0)."""
    if not (0.0 <= value < 1.0):
        message = f"{attribute.name} must be in [0.0, 1.0) (never 1.0), got {value}"
        logger.error(message)
        raise ValueError(message)


def validate_blend(instance, attribute, value):
    """Ensure the tiling blend window is a supported mode."""
    if value not in ("gaussian", "pyramid", "constant"):
        message = (
            f"blend must be one of ['gaussian', 'pyramid', 'constant'], got {value!r}"
        )
        logger.error(message)
        raise ValueError(message)


def validate_accumulator_device(instance, attribute, value):
    """Ensure the tiling accumulator device is a supported value."""
    if value not in ("auto", "cpu", "cuda"):
        message = (
            "accumulator_device must be one of ['auto', 'cpu', 'cuda'], "
            f"got {value!r}"
        )
        logger.error(message)
        raise ValueError(message)


def validate_sampling(instance, attribute, value):
    """Ensure the tiling sampling strategy is a supported value."""
    if value not in ("foreground", "grid"):
        message = f"sampling must be one of ['foreground', 'grid'], got {value!r}"
        logger.error(message)
        raise ValueError(message)


@define
class TilingConfig:
    """Configuration of tiled training/inference (Phase 0/A).

    Explicit opt-in only (`enabled=True`). Square tiles, constant-zero padding.
    Geometry (`tile_size`, `overlap`) is auto-sized from labels x backbone margin at
    train setup and written back into this config (persisted in training_config.yaml),
    then read + parity-checked at inference. Unsupported with pretrained backbones and
    with ClassVectorsHead / multi_class_topdown models (see `check_tiling`).

    Attributes:
        enabled: (bool) If `True`, engage tiled training/inference. Explicit opt-in; there is no engagement heuristic. *Default*: `False`.
        tile_size: (int) SQUARE tile side length in pixels. If `None`, auto-computed at train setup as a multiple of both the effective backbone max_stride and the head output_stride. *Default*: `None`.
        overlap: (int) Tile overlap in pixels. If `None`, auto-sized from object extent / confmap sigma plus a fixed backbone context margin; a conservative default is used (with a warning) when labels are sparse. An explicit value always overrides. *Default*: `None`.
        min_overlap_fraction: (float) Minimum overlap as a fraction of `tile_size`, enforced (overlap raised if needed) in `check_tiling`. Must be in [0.0, 1.0]. *Default*: `0.25`.
        blend: (str) Merge window for stitching tile predictions. One of ['gaussian', 'pyramid', 'constant']. *Default*: `"gaussian"`.
        sigma_scale: (float) Per-axis std of the Gaussian importance window as a fraction of the tile side (std = sigma_scale * tile). Must be in (0.0, 1.0]. *Default*: `0.125`.
        tile_batch_size: (int) Number of tiles forwarded per backend call at inference. Manual knob; a conservative default is used when `None` (no auto-tuner). *Default*: `None`.
        accumulator_device: (str) Device for the per-frame ACC/CNT merge buffers. One of ['auto', 'cpu', 'cuda']; 'auto' predicts placement and falls back to CPU on OOM. *Default*: `"auto"`.
        cpu_thresh: (float) Spill ACC/CNT to CPU when the buffers would exceed this fraction of free GPU memory. Must be in [0.0, 1.0]. *Default*: `0.40`.
        sampling: (str) Tile sampling strategy. 'foreground' (train, object-aware) or 'grid' (val/debug, full-coverage). *Default*: `"foreground"`.
        tile_fg_fraction: (float) Fraction of sampled train tiles forced to contain an object (nnU-Net oversampling). Must be in [0.0, 1.0) (never 1.0). *Default*: `0.5`.
        samples_per_frame: (int) Number of tiles emitted per decoded frame as a worker-aligned block. If `None`, a conservative default is used. *Default*: `None`.
        center_jitter: (float) Foreground-tile center jitter as a fraction of tile/2. Must be in [0.0, 1.0]. *Default*: `0.5`.
        min_visible_keypoints: (int) Keep an instance in a tile only if at least this many of its keypoints fall inside the tile. Must be >= 0. *Default*: `1`.
        steps_per_epoch: (int) Decouples the TRAIN epoch length from tile count. Validation is always full-coverage (not decoupled). If `None`, derived from the effective sample count. *Default*: `None`.
        full_frame_pass: (bool) Full-image mixing pass. DECLARED but INERT in Phase 0/A (wired in Phase C). *Default*: `False`.
    """

    enabled: bool = False
    tile_size: Optional[int] = field(
        default=None, validator=validate_optional_positive_int
    )
    overlap: Optional[int] = field(default=None, validator=validate_optional_nonneg_int)
    min_overlap_fraction: float = field(default=0.25, validator=validate_proportion)
    blend: str = field(default="gaussian", validator=validate_blend)
    sigma_scale: float = field(
        default=0.125, validator=[validators.gt(0), validators.le(1)]
    )
    tile_batch_size: Optional[int] = field(
        default=None, validator=validate_optional_positive_int
    )
    accumulator_device: str = field(
        default="auto", validator=validate_accumulator_device
    )
    cpu_thresh: float = field(default=0.40, validator=validate_proportion)
    sampling: str = field(default="foreground", validator=validate_sampling)
    tile_fg_fraction: float = field(default=0.5, validator=validate_fg_fraction)
    samples_per_frame: Optional[int] = field(
        default=None, validator=validate_optional_positive_int
    )
    center_jitter: float = field(default=0.5, validator=validate_proportion)
    min_visible_keypoints: int = field(default=1, validator=validators.ge(0))
    steps_per_epoch: Optional[int] = field(
        default=None, validator=validate_optional_positive_int
    )
    full_frame_pass: bool = False


@define
class PreprocessingConfig:
    """Configuration of Preprocessing.

    Attributes:
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one channel when this is set to `True`, then the images from single-channel is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. *Default*: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this is set to True, then we convert the image to grayscale (single-channel) image. If the source image has only one channel and this is set to False, then we retain the single channel input. *Default*: `False`.
        max_height: (int) Maximum height the original image should be resized and padded to. If not provided, the original image size will be retained. *Default*: `None`.
        max_width: (int) Maximum width the original image should be resized and padded to. If not provided, the original image size will be retained. *Default*: `None`.
        scale: (float) Factor to resize the image dimensions by, specified as a float. *Default*: `1.0`.
        crop_size: (int or [height, width]) Crop size of each instance for centered-instance model. A `[height, width]` pair gives non-square crops (`crop_mode="bbox"` only; e.g. `[256, 192]` for people). If `None`, this would be automatically computed based on the largest instance in the `sio.Labels` file.
            If `scale` is provided, then the cropped image will be resized according to `scale`.*Default*: `None`.
        min_crop_size: (int) Minimum crop size to be used if `crop_size` is `None`. *Default*: `100`.
        crop_padding: (int) Padding in pixels to add around the instance bounding box when computing crop size.
            If `None`, padding is auto-computed based on augmentation settings (rotation/scale).
            Only used when `crop_size` is `None`. *Default*: `None`.
        crop_mode: (str) How a centered-instance crop is cut from the frame (the
            `centered_instance` and `multi_class_topdown` model types). `fixed` cuts a
            `crop_size` x `crop_size` window centered on the instance centroid, so the
            animal keeps its pixel size. `bbox` cuts the instance's bounding box (padded
            by `crop_bbox_padding` and shaped by `crop_bbox_aspect`) and resizes it to
            `crop_size` x `crop_size`, so every animal fills the crop the same way
            whatever its size. Inference then needs boxes: a `bbox_centernet` /
            `bbox_ssd` detector, or ground-truth boxes. The training box of an instance
            is derived like a detector's ground truth (`bbox_source`, `bbox_padding`),
            so pair the model with a detector trained with the same two values.
            *Default*: `"fixed"`.
        crop_bbox_aspect: (str) For `crop_mode="bbox"`: `square` expands the padded box
            to a square on its longest side (one scale for both axes; the frame around
            the box fills the margin), `letterbox` does the same but zeroes the pixels
            outside the padded box, and `stretch` resizes the padded box to the square
            crop on each axis separately (distorts the animal's aspect ratio).
            *Default*: `"square"`.
        crop_bbox_padding: (float) For `crop_mode="bbox"`: margin added on every side
            of the box, as a fraction of its longest side. *Default*: `0.1`.
        crop_bbox_min_size: (float) For `crop_mode="bbox"`: smallest crop window side,
            in size-matched frame pixels, which caps how much a tiny or partial box is
            magnified. If `None`, it is set at training time to a quarter of the median
            training window side and saved into the config. *Default*: `None`.
        crop_pipeline: (str) How `centered_instance` training crops are produced.
            `legacy` decodes the frame, size-matches it to
            `max_height`/`max_width`, cuts an oversized pre-crop, augments it and
            re-crops it. `warp` (requires `crop_mode="bbox"`) reads the frame and cuts
            the augmented box-scaled crop with ONE affine warp from the full frame
            (`sleap_nn.data.topdown_warp`): no size matcher, frames of any size, nodes
            matched by name across files (nodes a file lacks get zero loss), uint8
            samples (~4x the legacy loader throughput). *Default*: `"legacy"`.
        gpu_confmaps: (bool) With `crop_pipeline="warp"`, render the confidence maps
            on the GPU in the training step instead of in the dataloader workers.
            *Default*: `False`.
        crop_bbox_categories: (list of str) With `crop_pipeline="warp"`, only user
            boxes of these categories (e.g. `["person"]`) are crop boxes; other linked
            boxes (e.g. MPII head boxes) fall back to the keypoint box. *Default*:
            `None` (any category).
        crop_bbox_source: (str) With `crop_pipeline="warp"`, where an instance's crop
            box comes from. `gt` uses its linked user box (or keypoint box, see
            `crop_bbox_categories`). `detector` uses the `PredictedBoundingBox` linked
            to the instance (`box.instance`), i.e. a person-detector box matched to
            the ground truth, so training crops look like the ones a detector gives at
            inference (the highest-scoring linked box wins). Instances without one
            follow `crop_bbox_fallback`. `detector` is experimental: it may change
            or be removed without a deprecation period, and its measured gain was
            within noise. *Default*: `"gt"`.
        crop_bbox_detector: (str) For `crop_bbox_source="detector"`: only predicted
            boxes whose `source` equals this string count (for files carrying boxes
            from several detectors). *Default*: `None` (any source).
        crop_bbox_min_score: (float) For `crop_bbox_source="detector"`: predicted
            boxes scoring below this do not count. *Default*: `0.0`.
        crop_bbox_fallback: (str) For `crop_bbox_source="detector"`: `gt` crops an
            instance with no usable detector box from its `gt` box; `drop` leaves it
            out of the dataset. *Default*: `"gt"`.
        crop_bbox_jitter: (float) With `crop_pipeline="warp"`, training only: move
            each edge of the crop box independently by Gaussian noise with this
            standard deviation, as a fraction of the box's width (x edges) or height
            (y edges), before padding. Mimics detector box noise; validation crops are
            never jittered. *Default*: `0.0` (off).
        crop_bbox_jitter_tail: (float) Experimental (may change or be removed
            without a deprecation period; no measured benefit in the developers'
            tests). With `crop_bbox_jitter_tail_p > 0`, training only: standard
            deviation of a second, heavy-tail Gaussian component of the edge shift
            (same units as `crop_bbox_jitter`). Each edge draws from it
            with probability `crop_bbox_jitter_tail_p` and from `crop_bbox_jitter`
            otherwise, so the shifts can follow a detector whose box errors are mostly
            small with a few large ones (a box over two animals, a cut-off box).
            *Default*: `0.0`.
        crop_bbox_jitter_tail_p: (float) Experimental. Per-edge probability of the
            `crop_bbox_jitter_tail` component, in [0, 1]. *Default*: `0.0` (off: the
            edge shift is plain `crop_bbox_jitter`, drawn exactly as before).
        crop_bbox_jitter_min_cover: (float) Experimental. Training only, with any
            box jitter: a jittered box that keeps less than this share of the
            original box's area is redrawn (up to 10 times; then the edges get the
            `crop_bbox_jitter` component only), so the animal stays in the crop. In
            [0, 1]. *Default*: `0.0` (never redraw).
        tiling:Configuration of tiled training/inference. Inert unless `tiling.enabled` is `True`.
        burn_in: (bool) For the `embedding` model type: burn the instance mask into the
            crop (background pixels set to `background_fill`) so the embedder sees only
            the masked instance. *Default*: `False`.
        background_fill: (str) Fill value for masked-out background when `burn_in` is
            True (`embedding` model type). One of `black` (the original mask-multiply;
            foreground mean / 0 in standardized space), `grey` (mid-grey), `mean`
            (foreground mean — equivalent to `black` for standardized inputs), or
            `noise` (per-pixel noise). *Default*: `black`.
        crop_centering: (str) For the `embedding` model type, what the fixed-square crop
            is centered on. `auto` (mask mode -> mask center-of-mass; pose mode ->
            `head_configs.embedding.embedding.anchor_part` with a mean-of-visible-nodes
            fallback), `mask_com` (force the mask center-of-mass), or `bbox` (the mask
            bounding-box midpoint, robust to concave masks whose COM lands off the
            instance). Only `mask`-mode centering is affected; pose-mode centering is
            driven by `anchor_part`. *Default*: `auto`.
        resize_mode: (str) How a frame is fitted to `(max_height, max_width)`.
            `letterbox` scales it by one factor to fit and pads the rest. `squash`
            resizes it to exactly `(max_height, max_width)`, scaling each axis on its
            own (RF-DETR's preprocessing, needed to reuse its weights), and maps
            predicted boxes back per axis; it needs both `max_height` and `max_width`
            and is only supported for `bbox_detr` models. *Default*: `letterbox`.
        file_scales: (dict) **Experimental.** One input scale per training or
            validation file for `bottomup`, `centroid` and `single_instance` models,
            as `{file name: scale}`. A key matches a file by its path, its file
            name, or its file name up to the first `"."` (`"a"` for
            `a.pkg.slp`; a validation split of a file matches that file; a key
            matching more than one file is an error). Each frame is resized by its
            file's scale before
            `scale`, then padded (not stretched) to `max_height` x `max_width`;
            a frame that is still larger is shrunk to fit. Files not listed keep
            scale 1. Training only: prediction scales every frame by `scale`.
            Written to `training_config.yaml` only when set. *Default*: `None`.
        chirality_no_swap_files: (list of str) **Experimental.** Training or
            validation files whose crops are exempt from the view-factored
            left/right swap of a `centered_instance` model
            (`chirality_view_factored: true`), for files from cameras for which
            the keypoints' handedness sign is not meaningful (for example a side
            view, where left and right landmarks nearly coincide in the image).
            Entries match files as `file_scales` keys do (path, file name, or file
            name up to the first `"."`; a validation split of a file matches that
            file; an entry matching no file, or more than one, is an error). An
            exempt crop keeps its targets, keypoints, node weights and ProbPose
            targets in labelled order, and its chirality logit is trained towards
            the "do not swap" class. Training only. Written to
            `training_config.yaml` only when set. *Default*: `None`.
        probpose_vis_ignore_files: (list of str) **Experimental.**
            `centered_instance` with `crop_pipeline: warp` and a ProbPose head
            only: training or validation files whose ProbPose `visible` channel
            gets no loss (for files whose visibility flags are not meaningful),
            while `in_crop` and `oob` stay supervised. Entries match files as
            `file_scales` keys do. Training only. Written to
            `training_config.yaml` only when set. *Default*: `None`.
        crop_truncate_p: (float) **Experimental.** `crop_pipeline: warp` training
            only: probability of a border-truncating crop, zoomed in by
            `1 / U(crop_truncate_scale_min, crop_truncate_scale_max)` and shifted
            by up to `crop_truncate_shift` x the crop size per axis, so the crop
            border cuts the instance (kept only when 2+ labelled points stay in
            the crop). Pairs with a ProbPose head, which learns which points
            are outside the crop. *Default*: `0.0`.
        crop_truncate_scale_min: (float) Smallest truncated-crop scale.
            *Default*: `0.55`.
        crop_truncate_scale_max: (float) Largest truncated-crop scale.
            *Default*: `0.85`.
        crop_truncate_shift: (float) Largest truncated-crop shift, as a fraction
            of the crop size. With `oriented_crop`, the shift is biased toward the
            back of the instance. *Default*: `0.25`.
        prompt_mode: (str) **Experimental.** Spatial keypoint prompts for a
            `centered_instance` model with a pretrained ViT backbone
            (`backbone_config.pretrained.prompt_channels`; see
            `docs/guides/topdown-pose-options.md`). `keypoints`: draw the instance's
            `prompt_nodes` and `prompt_edges` into the crop as extra input maps;
            `keypoints_neighbors`: also draw the same channels for the other
            instances overlapping the crop, which doubles the channel count
            (`kpt4` and `kpt4_nbr` are read as these two). `None` disables
            prompts. *Default*: `None`.
        prompt_nodes: (list) The prompted nodes, one channel each, in order. An
            entry is a node (by name, or by index into the head's `part_names`)
            or a list of alternatives (the first one a skeleton has is used).
            Required when `prompt_mode` is set.
            *Default*: `None`.
        prompt_edges: (list) Line channels, one per `[start, end]` pair. An
            endpoint is a prompted node, or a list of alternatives tried in order;
            an alternative that is a list is the midpoint of those nodes (all
            must be present). *Default*: `None` (no line channels).
        prompt_symmetrize_pairs: (list) Pairs `[node_a, node_b]` of prompted
            nodes (by name or index) whose rendered Gaussian channels are
            replaced with their element-wise maximum on both target and
            neighbour prompts (preserving exact channel count). *Default*: `None`.
        prompt_sigma: (float) Gaussian width of the prompt maps in crop pixels.
            *Default*: `16.0`.
        prompt_dropout_p: (float) Training: probability of dropping the whole
            prompt (keeps prompt-free inference working). *Default*: `0.3`.
        prompt_neighbor_dropout_p: (float) Training: probability of dropping all
            neighbour channels. *Default*: `0.5`.
        prompt_max_neighbors: (int) Most neighbours drawn per crop.
            *Default*: `8`.
        prompt_kpt_drop_p: (float) Training: per-point prompt dropout.
            *Default*: `0.1`.
        prompt_jitter_sigma: (float) Training: prompt point jitter, as a fraction
            of the crop side. *Default*: `0.06`.
        prompt_jitter_tail_sigma: (float) Training: heavy-tail jitter, as a
            fraction of the crop side. *Default*: `0.14`.
        prompt_jitter_tail_p: (float) Training: probability of the heavy-tail
            jitter per point. *Default*: `0.25`.
        prompt_single_corrupt_p: (float) Training: probability of corrupting one
            prompt point (snapped to a neighbour's, swapped with its mirror
            partner from the skeleton symmetries, or moved far away).
            *Default*: `0.15`.
        prompt_vis_power: (float) Power applied to stage-1 visibilities at
            inference before drawing. *Default*: `1.0`.
        prompt_role_nodes: Removed: setting it raises an error that explains the
            `prompt_nodes` / `prompt_edges` replacement. *Default*: `None`.
        oriented_crop: (bool) **Experimental.** `crop_pipeline: warp`
            `centered_instance` only: rotate each crop so the axis from the back
            point to the front point is fixed (`+x`, or `-y` in a portrait crop),
            sized by the instance's body length, from GT points in training and
            from a keypoint detector's points at inference (see
            `docs/guides/topdown-pose-options.md`). *Default*: `False`.
        oriented_crop_anterior_indices: (list) Front groups: each entry a node
            (by name, or by index into the head's `part_names`) or a list of
            nodes. A group's point is the mean of its present
            members; the front point is the mean of the present groups.
            Required with `oriented_crop`. *Default*: `None`.
        oriented_crop_anterior_scales: (list) One body-length factor per front
            group; the length is `|front - back|` times the mean factor of the
            present groups. *Default*: `None` (all `1.0`).
        oriented_crop_posterior_indices: (list) Nodes (names or indices) whose
            present mean is the back point. Required with `oriented_crop`. *Default*: `None`.
        oriented_crop_anterior: (float) Crop reach in front of the back point,
            in body lengths. *Default*: `1.6`.
        oriented_crop_posterior: (float) Crop reach behind the back point, in
            body lengths. *Default*: `2.25`.
        oriented_crop_min_trunk_ratio: (float) Shortest front-back distance, as a
            fraction of the box's longer side, that is oriented; shorter (or
            missing) axes use an axis-aligned fallback crop. *Default*: `0.25`.
        oriented_crop_min_scale_ratio: (float) Floor of the body length, as a
            fraction of the box's longer side. *Default*: `0.55`.
        oriented_crop_fallback_scale: (float) Fallback crop side in units of the
            box's longer side. *Default*: `2.5`.
        oriented_crop_vis_threshold: (float) Inference: smallest detector
            visibility of a usable point. *Default*: `0.25`.
        oriented_crop_fallback_p: (float) Training: probability of forcing the
            fallback crop (with full-circle rotation). *Default*: `0.15`.
        oriented_crop_kpt_jitter: (float) Training: point jitter before the axis
            is computed, as a fraction of the box's longer side.
            *Default*: `0.08`.
        oriented_crop_zero_target_prompt_on_fallback: (bool) When `True` and an
            oriented crop falls back to an axis-aligned crop, zero only the
            target spatial prompt channels while preserving neighbour prompt
            channels. *Default*: `False`.
        oriented_crop_heading_flip_180_p: (float) Training only: probability of
            rotating an oriented (non-fallback) crop by 180 degrees to make the
            pose model robust to inverted stage-1 heading predictions.
            *Default*: `0.0`.
    """

    ensure_rgb: bool = False
    ensure_grayscale: bool = False
    max_height: Optional[int] = None
    max_width: Optional[int] = None
    scale: float = field(
        default=1.0, validator=lambda instance, attr, value: instance.validate_scale()
    )
    crop_size: Optional[Any] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_crop_size(),
    )
    min_crop_size: Optional[int] = 100  # to help app work in case of error
    crop_padding: Optional[int] = None
    crop_mode: str = field(default="fixed", validator=validators.in_(("fixed", "bbox")))
    crop_bbox_aspect: str = field(
        default="square", validator=validators.in_(("square", "letterbox", "stretch"))
    )
    crop_bbox_padding: float = field(default=0.1, validator=validators.ge(0))
    crop_bbox_min_size: Optional[float] = field(
        default=None, validator=validators.optional(validators.gt(0))
    )
    crop_pipeline: str = field(
        default="legacy", validator=validators.in_(("legacy", "warp"))
    )
    gpu_confmaps: bool = False
    crop_bbox_categories: Optional[List[str]] = None
    crop_bbox_source: str = field(
        default="gt",
        validator=lambda instance, attr, value: instance.validate_crop_bbox_source(),
    )
    crop_bbox_detector: Optional[str] = None
    crop_bbox_min_score: float = 0.0
    crop_bbox_fallback: str = field(
        default="gt", validator=validators.in_(("gt", "drop"))
    )
    crop_bbox_jitter: float = field(default=0.0, validator=validators.ge(0))
    crop_bbox_jitter_tail: float = field(default=0.0, validator=validators.ge(0))
    crop_bbox_jitter_tail_p: float = field(
        default=0.0, validator=[validators.ge(0), validators.le(1)]
    )
    crop_bbox_jitter_min_cover: float = field(
        default=0.0, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_mode: Optional[str] = field(
        default=None,
        validator=validators.optional(
            validators.in_(("keypoints", "keypoints_neighbors", "kpt4", "kpt4_nbr"))
        ),
    )
    prompt_nodes: Optional[List[Any]] = None
    prompt_edges: Optional[List[Any]] = None
    prompt_symmetrize_pairs: Optional[List[List[Any]]] = None
    prompt_sigma: float = field(default=16.0, validator=validators.ge(0))
    prompt_dropout_p: float = field(
        default=0.30, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_neighbor_dropout_p: float = field(
        default=0.50, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_max_neighbors: int = field(default=8, validator=validators.ge(1))
    prompt_kpt_drop_p: float = field(
        default=0.10, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_jitter_sigma: float = field(default=0.06, validator=validators.ge(0))
    prompt_jitter_tail_sigma: float = field(default=0.14, validator=validators.ge(0))
    prompt_jitter_tail_p: float = field(
        default=0.25, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_single_corrupt_p: float = field(
        default=0.15, validator=[validators.ge(0), validators.le(1)]
    )
    prompt_vis_power: float = field(default=1.0, validator=validators.gt(0))
    prompt_role_nodes: Optional[Dict[str, List[str]]] = None
    crop_truncate_p: float = field(default=0.0, validator=validate_proportion)
    crop_truncate_scale_min: float = field(default=0.55, validator=validators.gt(0))
    crop_truncate_scale_max: float = field(default=0.85, validator=validators.gt(0))
    crop_truncate_shift: float = field(default=0.25, validator=validators.ge(0))
    oriented_crop: bool = False
    oriented_crop_anterior_indices: Optional[List[Any]] = None
    oriented_crop_anterior_scales: Optional[List[float]] = None
    oriented_crop_posterior_indices: Optional[List[Any]] = None
    oriented_crop_anterior: float = field(default=1.60, validator=validators.gt(0))
    oriented_crop_posterior: float = field(default=2.25, validator=validators.gt(0))
    oriented_crop_min_trunk_ratio: float = field(
        default=0.25, validator=[validators.ge(0), validators.le(1)]
    )
    oriented_crop_min_scale_ratio: float = field(
        default=0.55, validator=[validators.ge(0), validators.le(2)]
    )
    oriented_crop_fallback_scale: float = field(default=2.5, validator=validators.gt(0))
    oriented_crop_vis_threshold: float = field(
        default=0.25, validator=[validators.ge(0), validators.le(1)]
    )
    oriented_crop_fallback_p: float = field(
        default=0.15, validator=[validators.ge(0), validators.le(1)]
    )
    oriented_crop_kpt_jitter: float = field(default=0.08, validator=validators.ge(0))
    oriented_crop_zero_target_prompt_on_fallback: bool = False
    oriented_crop_heading_flip_180_p: float = field(
        default=0.0, validator=validate_proportion
    )
    tiling: TilingConfig = field(factory=TilingConfig)
    burn_in: bool = False
    background_fill: str = "black"
    crop_centering: str = "auto"
    resize_mode: str = field(
        default="letterbox",
        validator=lambda instance, attr, value: instance.validate_resize_mode(),
    )
    file_scales: Optional[Dict[str, float]] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_file_scales(),
    )
    chirality_no_swap_files: Optional[List[str]] = field(
        default=None,
        validator=lambda instance, attr, value: (
            instance.validate_chirality_no_swap_files()
        ),
    )
    probpose_vis_ignore_files: Optional[List[str]] = field(
        default=None,
        validator=lambda instance, attr, value: (
            instance.validate_probpose_vis_ignore_files()
        ),
    )

    def validate_chirality_no_swap_files(self):
        """`chirality_no_swap_files`: a list of non-empty file names."""
        names = self.chirality_no_swap_files
        if names is None:
            return
        if isinstance(names, str):
            raise ValueError(
                "chirality_no_swap_files must be a list of file names, got the "
                f"string {names!r}."
            )
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "chirality_no_swap_files entries must be non-empty file names, "
                    f"got {name!r}."
                )

    def validate_probpose_vis_ignore_files(self):
        """`probpose_vis_ignore_files`: a list of non-empty file names."""
        names = self.probpose_vis_ignore_files
        if names is None:
            return
        if isinstance(names, str):
            raise ValueError(
                "probpose_vis_ignore_files must be a list of file names, got the "
                f"string {names!r}."
            )
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "probpose_vis_ignore_files entries must be non-empty file names, "
                    f"got {name!r}."
                )

    def validate_file_scales(self):
        """`file_scales`: every scale must be a positive number."""
        for name, value in (self.file_scales or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"file_scales[{name!r}] must be a number, got {value!r}."
                )
            if not value > 0:
                raise ValueError(f"file_scales[{name!r}] must be > 0, got {value!r}.")

    def validate_resize_mode(self):
        """Validate `resize_mode`; `squash` needs both `max_height` and `max_width`."""
        if self.resize_mode not in ("letterbox", "squash"):
            raise ValueError(
                f"resize_mode must be 'letterbox' or 'squash', got {self.resize_mode!r}."
            )
        if self.resize_mode == "squash" and (
            self.max_height is None or self.max_width is None
        ):
            raise ValueError(
                "resize_mode='squash' resizes every frame to exactly "
                "(max_height, max_width); set both."
            )

    def validate_crop_size(self):
        """Validate `crop_size`: an int, or `[height, width]` for warp crops."""
        value = self.crop_size
        if value is None or isinstance(value, (int, float)):
            return
        if parse_hw(value, allow_int=False) is None:
            raise ValueError(
                f"crop_size must be an int or [height, width], got {value!r}."
            )
        if self.crop_mode != "bbox" or self.crop_pipeline != "warp":
            raise ValueError(
                "A [height, width] crop_size needs crop_mode='bbox' and "
                "crop_pipeline='warp' (the other crop paths are square)."
            )

    def validate_crop_bbox_source(self):
        """Validate `crop_bbox_source`; detector boxes and jitter need warp crops."""
        if self.crop_bbox_source not in ("gt", "detector"):
            raise ValueError(
                "crop_bbox_source must be 'gt' or 'detector', got "
                f"{self.crop_bbox_source!r}."
            )
        jitter = (self.crop_bbox_jitter or 0) > 0 or (
            getattr(self, "crop_bbox_jitter_tail_p", 0) or 0
        ) > 0
        if (self.crop_bbox_source != "gt" or jitter) and self.crop_pipeline != "warp":
            raise ValueError(
                "crop_bbox_source='detector' and crop_bbox_jitter need "
                "crop_pipeline='warp'."
            )

    def validate_scale(self):
        """Scale Validation.

        Ensures PreprocessingConfig's scale is a float>=0 or list of floats>=0
        """
        if isinstance(self.scale, float) and self.scale >= 0:
            return
        if isinstance(self.scale, list) and all(
            isinstance(x, float) and x >= 0 for x in self.scale
        ):
            return
        message = "PreprocessingConfig's scale must be a float or a list of floats."
        logger.error(message)
        raise ValueError(message)


@define
class IntensityConfig:
    """Configuration of Intensity (Optional).

    Attributes:
        uniform_noise_min: (float) Minimum value for uniform noise (0-1 scale, multiplied by 255 internally). *Default*: `0.0`.
        uniform_noise_max: (float) Maximum value for uniform noise (0-1 scale, multiplied by 255 internally). *Default*: `0.04`.
        uniform_noise_p: (float) Probability of applying random uniform noise. *Default*: `0.0`.
        gaussian_noise_mean: (float) The mean of the gaussian noise distribution (0-1 scale, multiplied by 255 internally). *Default*: `0.0`.
        gaussian_noise_std: (float) The standard deviation of the gaussian noise distribution (0-1 scale, multiplied by 255 internally). *Default*: `0.02`.
        gaussian_noise_p: (float) Probability of applying random gaussian noise. *Default*: `0.0`.
        contrast_min: (float) Minimum contrast factor to apply. *Default*: `0.9`.
        contrast_max: (float) Maximum contrast factor to apply. *Default*: `1.1`.
        contrast_p: (float) Probability of applying random contrast. *Default*: `0.0`.
        brightness_min: (float) Minimum brightness factor to apply. *Default*: `0.9`.
        brightness_max: (float) Maximum brightness factor to apply. *Default*: `1.1`.
        brightness_p: (float) Probability of applying random brightness. *Default*: `0.0`.
        hsv_p: (float) `crop_pipeline="warp"` only. Probability of a random HSV shift
            of the crop (mmdet `YOLOXHSVRandomAug`, which RTMPose applies always:
            `hsv_p: 1.0`). Each of hue / saturation / value is shifted with p=0.5 by
            an integer in `[-delta, delta]` (OpenCV 8-bit HSV: hue in [0, 180)).
            *Default*: `0.0`.
        hsv_hue_delta: (float) Max hue shift. *Default*: `5.0`.
        hsv_saturation_delta: (float) Max saturation shift. *Default*: `30.0`.
        hsv_value_delta: (float) Max value shift. *Default*: `30.0`.
        blur_p: (float) `crop_pipeline="warp"` only. Probability of a box blur with a
            random odd kernel in `[blur_kernel_min, blur_kernel_max]`
            (albumentations `Blur`). *Default*: `0.0`.
        blur_kernel_min: (int) Smallest box-blur kernel. *Default*: `3`.
        blur_kernel_max: (int) Largest box-blur kernel. *Default*: `7`.
        median_blur_p: (float) `crop_pipeline="warp"` only. Probability of a median
            blur (albumentations `MedianBlur`). *Default*: `0.0`.
        median_blur_kernel_min: (int) Smallest median kernel. *Default*: `3`.
        median_blur_kernel_max: (int) Largest median kernel. *Default*: `7`.
        gaussian_blur_p: (float) `crop_pipeline="warp"` only. Probability of a
            Gaussian blur with sigma in `[gaussian_blur_sigma_min,
            gaussian_blur_sigma_max]` crop pixels. *Default*: `0.0`.
        gaussian_blur_sigma_min: (float) Smallest blur sigma. *Default*: `0.1`.
        gaussian_blur_sigma_max: (float) Largest blur sigma. *Default*: `2.0`.
        gray_p, channel_shuffle_p, channel_gain_max, channel_gain_p, gamma_min,
        gamma_max, gamma_p, invert_p, downup_min, downup_max, downup_p,
        jpeg_quality_min, jpeg_quality_max, jpeg_p: Experimental (may change or be
            removed without a deprecation period; no measured benefit in the
            developers' tests). Appearance ops of
            :mod:`sleap_nn.data.photometric_extra` (luminance, channel permutation,
            per-channel gain, log-uniform gamma, inversion, down-then-up sampling by
            a factor in ``[downup_min, downup_max]``, JPEG re-encoding), applied by
            `crop_pipeline="warp"` and, with `frame_photometric`, by `bbox_detr`;
            other pipelines ignore them with a warning. Off by default.
        dhf_bank, dhf_p, dhf_strength_min, dhf_strength_max: Experimental. Add
            real sensor noise to the image: with probability ``dhf_p``, a tile from
            the ``.npz`` bank ``dhf_bank`` of high-pass noise residuals (see
            :class:`~sleap_nn.data.photometric_extra.DHFNoiseInjection` for its
            arrays), randomly flipped, rotated, shifted and tiled to the image
            size, scaled by a strength in ``[dhf_strength_min,
            dhf_strength_max]`` (capped at 0.25) and added to the non-black
            pixels of images brighter than a minimum mean. Applied with the other
            appearance ops above (before down-up sampling and JPEG). ``dhf_bank:
            None`` or ``dhf_p: 0`` (default) disables it.
        frame_photometric: (bool) Experimental. ``bbox_detr`` only: apply the warp
            pipeline's photometric ops (contrast, brightness, HSV, blurs, noise and
            the ops above) to the whole frame before RF-DETR's geometry, instead of the
            stock contrast / brightness / noise. *Default*: `False`.
    """

    uniform_noise_min: float = field(default=0.0, validator=validators.ge(0))
    uniform_noise_max: float = field(default=0.04, validator=validators.le(1))
    uniform_noise_p: float = field(default=0.0, validator=validate_proportion)
    gaussian_noise_mean: float = 0.0
    gaussian_noise_std: float = 0.02
    gaussian_noise_p: float = field(default=0.0, validator=validate_proportion)
    contrast_min: float = field(default=0.9, validator=validators.ge(0))
    contrast_max: float = field(default=1.1, validator=validators.ge(0))
    contrast_p: float = field(default=0.0, validator=validate_proportion)
    brightness_min: float = field(default=0.9, validator=validators.ge(0))
    brightness_max: float = field(default=1.1, validator=validators.le(2))
    brightness_p: float = field(default=0.0, validator=validate_proportion)
    hsv_p: float = field(default=0.0, validator=validate_proportion)
    hsv_hue_delta: float = field(default=5.0, validator=validators.ge(0))
    hsv_saturation_delta: float = field(default=30.0, validator=validators.ge(0))
    hsv_value_delta: float = field(default=30.0, validator=validators.ge(0))
    blur_p: float = field(default=0.0, validator=validate_proportion)
    blur_kernel_min: int = field(default=3, validator=validators.ge(3))
    blur_kernel_max: int = field(default=7, validator=validators.ge(3))
    median_blur_p: float = field(default=0.0, validator=validate_proportion)
    median_blur_kernel_min: int = field(default=3, validator=validators.ge(3))
    median_blur_kernel_max: int = field(default=7, validator=validators.ge(3))
    gaussian_blur_p: float = field(default=0.0, validator=validate_proportion)
    gaussian_blur_sigma_min: float = field(default=0.1, validator=validators.gt(0))
    gaussian_blur_sigma_max: float = field(default=2.0, validator=validators.gt(0))
    # Experimental appearance ops (sleap_nn.data.photometric_extra); crop_pipeline=
    # "warp" and, with frame_photometric, bbox_detr frames. All off by default.
    gray_p: float = field(default=0.0, validator=validate_proportion)
    red_light_p: float = field(default=0.0, validator=validate_proportion)
    channel_shuffle_p: float = field(default=0.0, validator=validate_proportion)
    channel_gain_max: float = field(default=0.0, validator=validators.ge(0))
    channel_gain_p: float = field(default=0.0, validator=validate_proportion)
    gamma_min: float = field(default=1.0, validator=validators.gt(0))
    gamma_max: float = field(default=1.0, validator=validators.gt(0))
    gamma_p: float = field(default=0.0, validator=validate_proportion)
    invert_p: float = field(default=0.0, validator=validate_proportion)
    downup_min: float = field(default=1.0, validator=validators.ge(1))
    downup_max: float = field(default=1.0, validator=validators.ge(1))
    downup_p: float = field(default=0.0, validator=validate_proportion)
    jpeg_quality_min: int = field(default=95, validator=validators.ge(1))
    jpeg_quality_max: int = field(default=95, validator=validators.le(100))
    jpeg_p: float = field(default=0.0, validator=validate_proportion)
    dhf_bank: Optional[str] = None
    dhf_p: float = field(default=0.0, validator=validate_proportion)
    dhf_strength_min: float = field(default=0.08, validator=validate_proportion)
    dhf_strength_max: float = field(default=0.25, validator=validate_proportion)
    frame_photometric: bool = False

    def __attrs_post_init__(self):
        """Check the experimental ranges (min <= max)."""
        _check_range(self, "dhf_strength_min", "dhf_strength_max")


def _check_range(instance, lo: str, hi: str) -> None:
    """Raise ``ValueError`` unless ``instance.<lo> <= instance.<hi>``."""
    a, b = getattr(instance, lo), getattr(instance, hi)
    if a is not None and b is not None and a > b:
        message = f"{lo} ({a}) must be <= {hi} ({b})."
        logger.error(message)
        raise ValueError(message)


def _warn_mixup(instance, attribute, value):
    """Warn that `mixup_p` is not implemented (it used to be silently ignored)."""
    validate_proportion(instance, attribute, value)
    if value is not None and value > 0:
        logger.warning(
            f"geometric.mixup_p={value} is not implemented by any sleap-nn data "
            "pipeline and is ignored (crop_pipeline='warp' raises instead). Set "
            "mixup_p: 0 to silence this warning."
        )


@define
class GeometricConfig:
    """Configuration of Geometric (Optional).

    Attributes:
        rotation_min: (float) Minimum rotation angle in degrees. A random angle in (rotation_min, rotation_max) will be sampled and applied to both images and keypoints. Set to 0 to disable rotation augmentation. *Default*: `-15.0`.
        rotation_max: (float) Maximum rotation angle in degrees. A random angle in (rotation_min, rotation_max) will be sampled and applied to both images and keypoints. Set to 0 to disable rotation augmentation. *Default*: `15.0`.
        rotation_p: (float, optional) Probability of applying random rotation independently. If set, rotation is applied separately from scale/translate. If `None`, falls back to `affine_p` for bundled behavior. *Default*: `1.0`.
        scale_min: (float) Minimum scaling factor. If scale_min and scale_max are provided, the scale is randomly sampled from the range scale_min <= scale <= scale_max for isotropic scaling. *Default*: `0.9`.
        scale_max: (float) Maximum scaling factor. If scale_min and scale_max are provided, the scale is randomly sampled from the range scale_min <= scale <= scale_max for isotropic scaling. *Default*: `1.1`.
        scale_p: (float, optional) Probability of applying random scaling independently. If set, scaling is applied separately from rotation/translate. If `None`, falls back to `affine_p` for bundled behavior. *Default*: `1.0`.
        translate_width: (float) Maximum absolute fraction for horizontal translation. For example, if translate_width=a, then horizontal shift is randomly sampled in the range -img_width * a < dx < img_width * a. Will not translate by default. *Default*: `0.0`.
        translate_height: (float) Maximum absolute fraction for vertical translation. For example, if translate_height=a, then vertical shift is randomly sampled in the range -img_height * a < dy < img_height * a. Will not translate by default. *Default*: `0.0`.
        translate_p: (float, optional) Probability of applying random translation independently. If set, translation is applied separately from rotation/scale. If `None`, falls back to `affine_p` for bundled behavior. *Default*: `None`.
        affine_p: (float) Probability of applying random affine transformations (rotation, scale, translate bundled together). Used for backwards compatibility when individual `*_p` params are not set. *Default*: `0.0`.
        erase_scale_min: (float) Minimum value of range of proportion of erased area against input image. *Default*: `0.0001`.
        erase_scale_max: (float) Maximum value of range of proportion of erased area against input image. *Default*: `0.01`.
        erase_ratio_min: (float) Minimum value of range of aspect ratio of erased area. *Default*: `1.0`.
        erase_ratio_max: (float) Maximum value of range of aspect ratio of erased area. *Default*: `1.0`.
        erase_p: (float) Probability of applying random erase. *Default*: `1.0`.
        mixup_lambda_min: (float) Minimum mixup strength value. *Default*: `0.01`.
        mixup_lambda_max: (float) Maximum mixup strength value. *Default*: `0.05`.
        mixup_p: (float) NOT IMPLEMENTED: a value > 0 logs a warning (and raises with
            `crop_pipeline="warp"`). *Default*: `0.0`.
        affine_sampling: (str) `crop_pipeline="warp"` only. `"uniform"`: rotation,
            scale and translation are uniform in their ranges and `scale_*` scales the
            image content (> 1 zooms in), as in the stock pipeline. `"mmpose"`: mmpose
            `RandomBBoxTransform` semantics -- truncated-normal draws (+-1 sigma =
            the range ends) around the range middle, `scale_*` scales the crop *box*
            (content scale = 1 / box scale) and the shift moves the box before it is
            rotated, so `scale_min: 0.6, scale_max: 1.4, rotation_min: -80,
            rotation_max: 80` reproduce RTMPose's config. *Default*: `"uniform"`.
        half_body_p: (float) `crop_pipeline="warp"` only. Probability of mmpose's
            `RandomHalfBody`: crop to the upper or lower body only. The crop box is
            recomputed from the chosen half's visible nodes (centered on their mean,
            `half_body_padding` times their extent, fit to the crop aspect) before
            the single warp, so it costs nothing extra. *Default*: `0.0` (ViTPose /
            RTMPose: `0.3`).
        half_body_min_total_keypoints: (int) Only instances with at least this many
            visible (labeled, located) nodes are eligible. *Default*: `9`.
        half_body_min_upper_keypoints: (int) Visible upper-body nodes needed to
            choose the upper half. *Default*: `2`.
        half_body_min_lower_keypoints: (int) Visible lower-body nodes needed to
            choose the lower half. *Default*: `3`.
        half_body_padding: (float) Box size as a multiple of the half's keypoint
            extent. *Default*: `1.5`.
        half_body_upper_prob: (float) Probability of preferring the upper half when
            both qualify. *Default*: `0.7`.
        half_body_lower_nodes: (list of str) Lower-body node names. `None` takes
            the nodes whose name contains hip / knee / ankle / heel / toe / foot (COCO:
            hips, knees, ankles, like mmpose's `lower_body_ids`). *Default*: `None`.
        coarse_dropout_p: (float) `crop_pipeline="warp"` only. Probability of
            albumentations `CoarseDropout`: black holes in the crop. Keypoints inside
            holes keep their targets (as in mmpose). *Default*: `0.0` (RTMPose stage
            1: `1.0`, stage 2: `0.5`).
        coarse_dropout_min_holes: (int) Fewest holes. *Default*: `1`.
        coarse_dropout_max_holes: (int) Most holes. *Default*: `1`.
        coarse_dropout_min_size: (float) Smallest hole side as a fraction of the crop
            side (height and width drawn independently). *Default*: `0.2`.
        coarse_dropout_max_size: (float) Largest hole side fraction. *Default*: `0.4`.
        distractor_curve_p: (float) `crop_pipeline="warp"` only. Probability of
            drawing a smooth anti-aliased cubic Bezier distractor curve across
            the crop as a visual confounder. *Default*: `0.0`.
        distractor_curve_width_min: (int) Minimum stroke width in pixels for
            `distractor_curve_p`. *Default*: `2`.
        distractor_curve_width_max: (int) Maximum stroke width in pixels for
            `distractor_curve_p`. *Default*: `5`.
        curled_chain_warp_p: (float) `crop_pipeline="warp"` with `oriented_crop`
            only. Probability of applying an exact invertible C1 bend warp to
            the distal half of the crop (warping both pixels and finite
            keypoints analytically). *Default*: `0.0`.
        curled_chain_warp_amp: (float) Peak displacement amplitude of
            `curled_chain_warp_p` as a fraction of the crop transverse side.
            *Default*: `0.14`.
        flip_p: (float) Probability of mirroring the image and keypoints left/right (`x' = (W-1) - x`). When applied, left/right symmetric body parts are swapped using the skeleton's symmetries so labels stay correct. *Correctness note*: if the skeleton has no symmetries, flipping is only valid when the animal is truly left/right symmetric in labeling; a warning is emitted otherwise. *Default*: `0.0` (disabled).
    """

    rotation_min: float = field(default=-15.0, validator=validators.ge(-180))
    rotation_max: float = field(default=15.0, validator=validators.le(180))
    rotation_p: Optional[float] = field(default=1.0)
    scale_min: float = field(default=0.9, validator=validators.ge(0))
    scale_max: float = field(default=1.1, validator=validators.ge(0))
    scale_p: Optional[float] = field(default=1.0)
    translate_width: float = 0.0
    translate_height: float = 0.0
    translate_p: Optional[float] = field(default=None)
    affine_p: float = field(default=0.0, validator=validate_proportion)
    erase_scale_min: float = 0.0001
    erase_scale_max: float = 0.01
    erase_ratio_min: float = 1.0
    erase_ratio_max: float = 1.0
    erase_p: float = field(default=0.0, validator=validate_proportion)
    mixup_lambda_min: float = field(default=0.01, validator=validators.ge(0))
    mixup_lambda_max: float = field(default=0.05, validator=validators.le(1))
    mixup_p: float = field(default=0.0, validator=_warn_mixup)
    flip_p: float = field(default=0.0, validator=validate_proportion)
    affine_sampling: str = field(
        default="uniform", validator=validators.in_(("uniform", "mmpose"))
    )
    half_body_p: float = field(default=0.0, validator=validate_proportion)
    half_body_min_total_keypoints: int = field(default=9, validator=validators.ge(0))
    half_body_min_upper_keypoints: int = field(default=2, validator=validators.ge(1))
    half_body_min_lower_keypoints: int = field(default=3, validator=validators.ge(1))
    half_body_padding: float = field(default=1.5, validator=validators.gt(0))
    half_body_upper_prob: float = field(default=0.7, validator=validate_proportion)
    half_body_lower_nodes: Optional[List[str]] = None
    coarse_dropout_p: float = field(default=0.0, validator=validate_proportion)
    coarse_dropout_min_holes: int = field(default=1, validator=validators.ge(0))
    coarse_dropout_max_holes: int = field(default=1, validator=validators.ge(0))
    coarse_dropout_min_size: float = field(default=0.2, validator=validate_proportion)
    coarse_dropout_max_size: float = field(default=0.4, validator=validate_proportion)
    distractor_curve_p: float = field(default=0.0, validator=validate_proportion)
    distractor_curve_width_min: int = field(default=2, validator=validators.ge(1))
    distractor_curve_width_max: int = field(default=5, validator=validators.ge(1))
    curled_chain_warp_p: float = field(default=0.0, validator=validate_proportion)
    curled_chain_warp_amp: float = field(default=0.14, validator=validators.ge(0))

    def __attrs_post_init__(self):
        """Check min <= max ranges."""
        _check_range(self, "distractor_curve_width_min", "distractor_curve_width_max")


@define
class AugmentationStage2Config:
    """A second augmentation stage from a given epoch or step (warp pipeline only).

    The "stage-2 pipeline switch" of RTMPose (mmdet `PipelineSwitchHook`): the last
    epochs train with weaker augmentation. `geometric` / `intensity` are partial
    overrides merged over the stage-1 sections (e.g. `{rotation_min: -60,
    rotation_max: 60, coarse_dropout_p: 0.5}`). Applied by
    `AugmentationStageCallback`, which flips a shared-memory flag that persistent
    workers read per sample; batches already prefetched when the switch happens
    (at most `num_workers * prefetch_factor`) still use stage 1.

    Attributes:
        start_epoch: (int) First epoch (0-based) of stage 2. *Default*: `None`.
        start_step: (int) First global step of stage 2 (used when `start_epoch` is
            `None`). *Default*: `None`.
        geometric: (dict) Overrides of `augmentation_config.geometric`.
            *Default*: `None`.
        intensity: (dict) Overrides of `augmentation_config.intensity`.
            *Default*: `None`.
    """

    start_epoch: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    start_step: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    geometric: Optional[Dict[str, Any]] = None
    intensity: Optional[Dict[str, Any]] = None


@define
class DetrAugmentationConfig:
    """RF-DETR's training geometry for `bbox_detr` models.

    Applied to training frames (with `use_augmentations_train`) before the
    `intensity` / `geometric` sections, which still apply on top
    (`sleap_nn.data.detr_augmentation`). Defaults are RF-DETR's. `bbox_centernet`
    and `bbox_ssd` models apply the `zoom_out_*` keys too (after the size matcher,
    `scale` and stride padding; same meaning) and ignore the rest.

    Attributes:
        crop_p: (float) Probability of the resize + crop branch: the shortest side
            is resized to one of `shortest_sides`, a random square with a side in
            `crop_range` is cropped, and the crop is resized to the training size.
            Otherwise the whole frame is resized to it. Boxes are clipped to the
            crop and dropped when no area is left. *Default*: `0.5`.
        shortest_sides: (List[int]) Pre-crop shortest sides. *Default*:
            `[400, 500, 600]`.
        crop_range: (List[int]) Inclusive `[min, max]` crop side. *Default*:
            `[384, 600]`.
        flip_p: (float) Horizontal flip probability. *Default*: `0.5`.
        vflip_p: (float) Vertical flip probability (not in RF-DETR). *Default*:
            `0.0`.
        rot90_p: (float) Probability of a 90 degree rotation, clockwise or
            counterclockwise at random, before the frame is fitted to the
            training size (not in RF-DETR). Boxes stay exact, unlike the
            `geometric` rotation, which turns box corners and so enlarges the
            boxes. With `flip_p: 0.5, vflip_p: 0.5, rot90_p: 0.5` every
            orientation and mirror image is equally likely (overhead footage).
            *Default*: `0.0`.
        zoom_out_p: (float) Probability of shrinking the fitted training frame by a
            factor drawn log-uniformly from ``[zoom_out_min, zoom_out_max]`` onto a
            canvas (see ``zoom_out_canvas``) at a random offset (animals smaller than
            in the source; not in RF-DETR). *Default*: `0.0`.
        zoom_out_min: (float) Smallest zoom-out factor. *Default*: `0.4`.
        zoom_out_max: (float) Largest zoom-out factor. *Default*: `1.0`.
        zoom_out_canvas: (str) What the shrunk frame is pasted on: ``"zero"`` (a black
            canvas) or ``"frame"`` (another random training frame, fitted to the training
            size with its own boxes; its boxes covered >= 50% by the pasted frame are
            dropped, the rest clipped to outside it), so the surroundings are real scenes.
            *Default*: `"zero"`.
        paste_p: (float) Experimental (may change or be removed without a
            deprecation period; no measured benefit in the developers' tests).
            Probability of pasting animals cut from other training frames
            onto the fitted training frame (copy-paste; not in RF-DETR): crowds, small
            animals and new backgrounds. Each pasted animal is its box region cut with a
            soft mask, the convex hull of the linked instance's points inside the box,
            dilated and feathered; boxes with no linked instance or fewer than 4 points
            inside are never pasted. *Default*: `0.0` (off).
        paste_max: (int) Most animals pasted onto one frame (a uniform draw from 1..max).
            *Default*: `6`.
        paste_frames: (int) Most source frames read per paste (each a uniformly drawn
            training file, then frame). *Default*: `2`.
        paste_scale_min: (float) Smallest scale of a pasted animal relative to its size in
            its own fitted frame (log-uniform draw). *Default*: `0.3`.
        paste_scale_max: (float) Largest such scale. *Default*: `1.2`.
        paste_overlap: (float) Largest share of a pasted box that may overlap boxes already
            in the frame (a pasted box never covers half of another box). *Default*: `0.3`.
        paste_dilate: (float) Mask dilation, as a share of the box's longest side.
            *Default*: `0.08`.
        paste_feather: (float) Mask edge blur (Gaussian radius), as a share of the box's
            longest side. *Default*: `0.04`.
        multi_scale: (bool) Per-batch multi-scale: frames are made at the largest
            scale and every training batch is resized to one size drawn per
            optimizer step (the same on every rank) from `max_height x max_width`
            +/- `multi_scale_steps` multiples of the backbone's `max_stride`.
            *Default*: `True`.
        multi_scale_steps: (int) Size steps up and down. *Default*: `5`.
        hard_fixture_bank: (str) Experimental. Path to a `.npz` bank of image
            patches (typically objects mistaken for targets, cut from frames
            without targets) pasted as background onto training frames
            (`sleap_nn.data.detr_augmentation.HardFixtureCopyPaste`, which documents
            the bank's arrays). `None` (default) disables it.
        hard_fixture_p: (float) Probability of pasting on a frame. *Default*: `0.0`.
        hard_fixture_min: (int) Fewest patches per pasted frame. *Default*: `1`.
        hard_fixture_max: (int) Most patches per pasted frame. *Default*: `3`.
        hard_fixture_scale_min: (float) Smallest size factor (log-uniform) on a
            patch's stored relative size. *Default*: `0.6`.
        hard_fixture_scale_max: (float) Largest size factor. *Default*: `1.4`.
        hard_fixture_feather: (float) Edge feather of the paste mask, as a
            fraction of the patch's half-size. *Default*: `0.18`.
    """

    crop_p: float = field(default=0.5, validator=validate_proportion)
    # Tuples, not `field(factory=...)`: OmegaConf cannot call an attrs Factory
    # when it builds this class from its type (they land as lists).
    shortest_sides: List[int] = (400, 500, 600)
    crop_range: List[int] = (384, 600)
    flip_p: float = field(default=0.5, validator=validate_proportion)
    vflip_p: float = field(default=0.0, validator=validate_proportion)
    rot90_p: float = field(default=0.0, validator=validate_proportion)
    dihedral_views: Optional[List[str]] = None
    dihedral_allowed_views: List[str] = ("top", "bottom")
    translucent_occl_p: float = field(default=0.0, validator=validate_proportion)
    translucent_occl_alpha_min: float = field(
        default=0.25, validator=validate_proportion
    )
    translucent_occl_alpha_max: float = field(
        default=0.58, validator=validate_proportion
    )
    zoom_out_p: float = field(default=0.0, validator=validate_proportion)
    zoom_out_min: float = field(default=0.4, validator=validators.gt(0))
    zoom_out_max: float = field(default=1.0, validator=validators.le(1))
    zoom_out_canvas: str = field(
        default="zero", validator=validators.in_(("zero", "frame"))
    )
    paste_p: float = field(default=0.0, validator=validate_proportion)
    paste_max: int = field(default=6, validator=validators.ge(1))
    paste_frames: int = field(default=2, validator=validators.ge(1))
    paste_scale_min: float = field(default=0.3, validator=validators.gt(0))
    paste_scale_max: float = field(default=1.2, validator=validators.gt(0))
    paste_overlap: float = field(default=0.3, validator=validate_proportion)
    paste_dilate: float = field(default=0.08, validator=validators.ge(0))
    paste_feather: float = field(default=0.04, validator=validators.ge(0))
    hard_fixture_bank: Optional[str] = None
    hard_fixture_p: float = field(default=0.0, validator=validate_proportion)
    hard_fixture_min: int = field(default=1, validator=validators.ge(1))
    hard_fixture_max: int = field(default=3, validator=validators.ge(1))
    hard_fixture_scale_min: float = field(default=0.6, validator=validators.gt(0))
    hard_fixture_scale_max: float = field(default=1.4, validator=validators.gt(0))
    hard_fixture_feather: float = field(default=0.18, validator=validate_proportion)
    multi_scale: bool = True
    multi_scale_steps: int = field(default=5, validator=validators.ge(0))

    def __attrs_post_init__(self):
        """Check the experimental ranges (min <= max)."""
        _check_range(self, "hard_fixture_min", "hard_fixture_max")
        _check_range(self, "hard_fixture_scale_min", "hard_fixture_scale_max")


@define
class VolumeAugmentationConfig:
    """Augmentation of the volumetric model (``centered_volume``).

    Applied on the GPU, per training sample, before the 2D model reads the crops.

    Attributes:
        jitter: (float or "auto") Uniform cube-centre jitter per axis, in world units.
            ``"auto"`` is 3.9 % of the cube side (the study's 15 of 384). *Default*: ``"auto"``.
        random_yaw: (bool) Turn the cube by a random yaw about the floor normal.
            *Default*: ``True``.
        tilt_degrees: (float) Tilt the cube's up axis by up to this angle, in a random
            direction: a guard against a slightly wrong floor normal (untested in the
            study; off). *Default*: ``0.0``.
        view_dropout: (float) Probability of leaving each camera out. *Default*: ``0.15``.
        min_views: (int) Cameras always kept. *Default*: ``2``.
        max_views: (int) Train on a random subset of this many cameras per batch (cost:
            the model averages over cameras; MultiCam_18 used 8). ``None``: all.
            *Default*: ``None``.
        photometric: (float) Per-camera brightness and contrast change of up to this
            fraction before the 2D model. *Default*: ``0.15``.
    """

    jitter: Any = "auto"
    random_yaw: bool = True
    tilt_degrees: float = field(default=0.0, validator=validators.ge(0))
    view_dropout: float = field(default=0.15, validator=validate_proportion)
    min_views: int = field(default=2, validator=validators.ge(1))
    max_views: Optional[int] = None
    photometric: float = field(default=0.15, validator=validators.ge(0))


@define
class AugmentationConfig:
    """Configuration of Augmentation.

    Attributes:
        intensity: Configuration options for intensity-based augmentations like brightness, contrast, etc. If None, no intensity augmentations will be applied.
        geometric: Configuration options for geometric augmentations like rotation, scaling, translation etc. If None, no geometric augmentations will be applied.
        stage2: (AugmentationStage2Config) Optional second augmentation stage
            (`crop_pipeline="warp"` only). *Default*: `None`.
        detr: (DetrAugmentationConfig) RF-DETR's resize/crop/flip and per-batch
            multi-scale (`bbox_detr` only; its `zoom_out_*` keys also apply to
            `bbox_centernet` and `bbox_ssd`). *Default*: `None`.
        volume: Augmentation of the volumetric model (`centered_volume`), which uses it
            instead of `intensity` and `geometric`. If None, the model's defaults apply.
    """

    intensity: Optional[IntensityConfig] = None
    geometric: Optional[GeometricConfig] = None
    stage2: Optional[AugmentationStage2Config] = None
    detr: Optional[DetrAugmentationConfig] = None
    volume: Optional[VolumeAugmentationConfig] = None


def validate_test_file_path(instance, attribute, value):
    """Validate test_file_path to accept str or List[str].

    Args:
        instance: The instance being validated.
        attribute: The attribute being validated.
        value: The value to validate.

    Raises:
        ValueError: If value is not None, str, or list of strings.
    """
    if value is None:
        return
    if isinstance(value, str):
        return
    if isinstance(value, (list, tuple)) and all(isinstance(p, str) for p in value):
        return
    message = f"{attribute.name} must be a string or list of strings, got {type(value).__name__}"
    logger.error(message)
    raise ValueError(message)


@define
class IdentityConfig:
    """Declared identity-equality semantics for the `embedding` model type.

    Each positives/negatives source silently asserts "same/different animal". These
    fields DECLARE what the track labels mean so the objective can validate them
    (e.g. `positives.scope=global_id` needs a global identity per detection: a
    `sio.Identity`, or a track name under `track_names_are_global=True`).

    Attributes:
        tracks_are_proofread: (bool) Tracks are swap-free within a video. Gates
            `positives.scope=tracklet` (warn if False). *Default*: `False`.
        track_names_are_global: (bool) The same track name means the same animal
            across videos, so a track name can stand in for a `sio.Identity`. Under
            `positives.scope=global_id`, a detection without a `sio.Identity` is a
            sample only when this is True (training errors when the labels carry no
            `sio.Identity` and this is False). *Default*: `False`.
        detections_deduplicated: (bool) No duplicate/over-segmented detection per
            frame. Gates `same_frame` negatives (warn if False). *Default*: `True`.
    """

    tracks_are_proofread: bool = False
    track_names_are_global: bool = False
    detections_deduplicated: bool = True


@define
class SplitConfig:
    """Group-aware train/val split, decided before training.

    For the `embedding` model type the train/val partition *is* the generalization axis:
    the model must only ever see the training partition, with val/test held out by a group
    key so there is no leakage. When set on `DataConfig.split` (and no explicit
    `val_labels_path` is provided), the trainer partitions the training labels by
    `split_by` instead of the default frame-level random `validation_fraction` split.

    Attributes:
        split_by: (str) Group key for the partition. One of:
            `frame` (stratified-random over `LabeledFrame`s, identity-balanced; both train
            and val contain all identities), `video` (hold out whole videos by sio video
            index), or `identity` (hold out whole track names; disjoint identity sets).
            *Default*: `frame`.
        n_folds: (int) Number of CV folds; the val partition is `1 / n_folds` of the data.
            *Default*: `5`.
        fold: (int) Which fold (0-based) to hold out as validation. *Default*: `0`.
        seed: (int) Random seed for the (shuffled) splitter. *Default*: `0`.
    """

    split_by: str = "frame"
    n_folds: int = 5
    fold: int = 0
    seed: int = 0


@define
class InstanceFilterConfig:
    """Train-time instance filters (`crop_pipeline="warp"` only).

    Attributes:
        min_labeled_nodes: (int) Train only on instances with at least this many of
            `count_nodes` labeled. *Default*: `0`.
        count_nodes: (list of str) Nodes counted by `min_labeled_nodes` (e.g. the 12
            limb joints). `None` counts every model node. *Default*: `None`.
        min_bbox_size: (float) Train only on instances whose box has
            `sqrt(area) >= min_bbox_size` frame pixels. *Default*: `0.0`.
    """

    min_labeled_nodes: int = field(default=0, validator=validators.ge(0))
    count_nodes: Optional[List[str]] = None
    min_bbox_size: float = field(default=0.0, validator=validators.ge(0))


def _validate_node_groups(instance, attribute, value):
    """Node groups: at least one, shares > 0."""
    if not value:
        raise ValueError("node_group_weights.groups needs at least one group.")
    bad = {k: v for k, v in dict(value).items() if not float(v) > 0}
    if bad:
        raise ValueError(f"node_group_weights.groups shares must be > 0, got {bad}.")


@define
class NodeGroupWeightsConfig:
    """Loss weights by node group, for skeletons merged across datasets.

    Groups are defined by node-name prefix (a node belongs to the group of the
    longest prefix it starts with; ``"*"`` takes every node no prefix matches).
    The weights apply on top of the per-node masking (``node_loss_mask``) to every
    loss term that reads per-node weights (single-instance, centered-instance and
    bottom-up confidence maps; see the partial-labels guide for the list), at loss
    time, after flips and channel permutations. Online hard keypoint mining is not
    reweighted (it ranks nodes by their own loss; restrict it with
    ``trainer_config.online_hard_keypoint_mining.node_prefixes``).

    Attributes:
        mode: (str) ``"fixed"``: every node's weight is multiplied by its group's
            value. ``"balanced"``: per sample (crop or frame), the groups with at
            least one labeled node share the sample's total weight (its number of
            labeled nodes) in proportion to their values, renormalized over the
            groups present, and spread equally over each group's labeled nodes. A
            sample that labels a single group keeps exactly its weights.
            *Default*: ``"balanced"``.
        groups: (Dict[str, float]) Node-name prefix -> share (``balanced``) or
            factor (``fixed``), each > 0. Every node must match a prefix or the
            catch-all ``"*"``. Example: ``{"shared/": 0.5, "*": 0.5}``.
            *Default*: ``None`` (must be set).
    """

    mode: str = field(
        default="balanced", validator=validators.in_(("fixed", "balanced"))
    )
    groups: Optional[Dict[str, float]] = field(
        default=None, validator=_validate_node_groups
    )


@define
class MultiviewConfig:
    """Multi-camera data of the volumetric model (``centered_volume``).

    Training data are ``.slp`` files with recording sessions (calibrated cameras and
    their videos) whose frame groups hold instance groups: each instance group on a
    frame is one training animal.

    Attributes:
        target_source: (str) The 3D target of an instance group: ``"auto"`` (its
            ``instance_3d`` when set, else the robust DLT of its 2D instances),
            ``"instance_3d"`` (only groups with one), ``"triangulate"`` (always the DLT).
            *Default*: ``"auto"``.
        up: (List[float]) The floor normal ``[x, y, z]`` in world coordinates.
            ``None``: the session's metadata (``up`` or ``floor_normal``), else fitted.
            *Default*: ``None``.
        up_fit_nodes: (List[str]) Floor-touching nodes (tail tips, paws) for fitting
            the floor; ``None``: each animal-frame's lowest reliable node. *Default*: ``None``.
        floor_band: (float) Inlier band of the floor fit, world units. *Default*: ``4.0``.
        min_views: (int) A triangulated target node needs this many cameras...
            *Default*: ``2``.
        max_reproj_px: (float) ...and a mean reprojection error below this (px).
            *Default*: ``10.0``.
        min_nodes: (int) An animal-frame trains only with this many target nodes.
            *Default*: ``6``.
        cache_frames: (str) ``"memory"``: every needed frame is read once and held
            JPEG-encoded in RAM (frames already stored as JPEG keep their bytes);
            ``"none"``: read from the videos at every step. *Default*: ``"memory"``.
        jpeg_quality: (int) Quality of the cached JPEGs. *Default*: ``95``.
        val_samples: (int) Validation animal-frames scored each epoch: the first N of a
            seed-0 permutation of the validation samples (the study's ``eval_n``, whose
            reference numbers are on 1,000); ``None``: all. *Default*: ``1000``.
    """

    target_source: str = field(
        default="auto", validator=validators.in_(("auto", "instance_3d", "triangulate"))
    )
    up: Optional[List[float]] = None
    up_fit_nodes: Optional[List[str]] = None
    floor_band: float = field(default=4.0, validator=validators.gt(0))
    min_views: int = field(default=2, validator=validators.ge(2))
    max_reproj_px: float = field(default=10.0, validator=validators.gt(0))
    min_nodes: int = field(default=6, validator=validators.ge(1))
    cache_frames: str = field(
        default="memory", validator=validators.in_(("memory", "none"))
    )
    jpeg_quality: int = field(
        default=95, validator=[validators.ge(1), validators.le(100)]
    )
    val_samples: Optional[int] = 1000


@define
class DataConfig:
    """Data configuration.

    Attributes:
        train_labels_path: (List[str]) List of paths to training data (`.slp` file(s)). *Default*: `None`.
        val_labels_path: (List[str]) List of paths to validation data (`.slp` file(s)). *Default*: `None`.
        val_names: (List[str]) Display names of the validation labels files, one per file of `val_labels_path` (or per training file when the validation set is split from them). With several validation files, each gets its own metrics: `val/<name>/loss` (warp centered-instance pipeline) and `eval/<name>/*` (epoch-end evaluation), plus their unweighted means `val/macro/loss` and `eval/macro/*`. Names must be unique, without `/`, and not `val` or `macro`. `None` uses each file's stem (`.slp`/`.pkg` stripped; repeats get a `-<i>` suffix). *Default*: `None`.
        validation_fraction: (float) Float between 0 and 1 specifying the fraction of the training set to sample for generating the validation set. The remaining labeled frames will be left in the training set. If the `validation_labels` are already specified, this has no effect. *Default*: `0.1`.
        use_same_data_for_val: (bool) If `True`, use the same data for both training and validation (train = val). Useful for intentional overfitting on small datasets. When enabled, `val_labels_path` and `validation_fraction` are ignored. *Default*: `False`.
        test_file_path: (str or List[str]) Path or list of paths to test dataset(s) (`.slp` file(s) or `.mp4` file(s)). *Note*: This is used only with CLI to get evaluation on test set after training is completed. *Default*: `None`.
        provider: (str) Provider class to read the input sleap files. Only "LabelsReader" is currently supported for the training pipeline. *Default*: `"LabelsReader"`.
        user_instances_only: (bool) `True` if only user labeled instances should be used for training. If `False`, both user labeled and predicted instances would be used. For the `embedding` model type, `True` leaves out only the predictions (`PredictedInstance`s and `PredictedSegmentationMask`s) that a user label on the same frame supersedes, by sleap-io's `LabeledFrame.unused_predictions` / `unused_predicted_masks` rule: a user `Instance` carrying the prediction's track (or linked to it by `from_predicted` on an untracked frame), or a user mask adopting the predicted one. Predictions nobody relabeled, e.g. predicted poses with proofread tracks, stay training samples; the post-training retrieval eval follows the same rule. *Default*: `True`.
        data_pipeline_fw: (str) Framework to create the data loaders. One of [`torch_dataset`, `torch_dataset_cache_img_memory`, `torch_dataset_cache_img_disk`]. *Default*: `"torch_dataset"`. (Note: When using `torch_dataset`, `num_workers` in `trainer_config` should be set to 0 as multiprocessing doesn't work with pickling video backends.)
        cache_img_path: (str) Path to save `.jpg` images created with `torch_dataset_cache_img_disk` data pipeline framework. If `None`, the path provided in `trainer_config.save_ckpt` is used. The `train_imgs` and `val_imgs` dirs are created inside this path. *Default*: `None`.
        use_existing_imgs: (bool) Use existing train and val images/ chunks in the `cache_img_path` for `torch_dataset_cache_img_disk` frameworks. If `True`, the `cache_img_path` should have `train_imgs` and `val_imgs` dirs. *Default*: `False`.
        delete_cache_imgs_after_training: (bool) If `False`, the images (torch_dataset_cache_img_disk) are retained after training. Else, the files are deleted. *Default*: `True`.
        parallel_caching: (bool) If `True`, use parallel processing to cache images (significantly faster for large datasets). *Default*: `True`.
        cache_workers: (int) Number of worker threads for parallel caching. If 0, uses min(4, cpu_count). *Default*: `0`.
        max_open_videos: (int) Most videos each data loader worker keeps open per dataset (training and validation count separately) while it streams frames (`data_pipeline_fw: torch_dataset`). Beyond it, the least recently read video is closed and reopens when it is read again, which is slow. Raise it for projects with more videos when there is memory to spare: each open video can hold tens of MB. Must be >= 1. `None` uses 32, or 64 with `preprocessing.crop_pipeline: warp`. *Default*: `None`.
        preprocessing: Configuration options related to data preprocessing.
        use_augmentations_train: (bool) True if the data augmentation should be applied to the training data, else False. *Default*: `True`.
        augmentation_config: Configurations related to augmentation. (only if `use_augmentations_train` is `True`)
        use_negative_frames: (bool) If ``True``, include all user-confirmed negative frames
            (``labels.negative_frames``) in the training set. These are frames the user explicitly
            marked as containing no instances. They produce all-zero confidence maps, teaching the model
            not to hallucinate detections on empty backgrounds. Use ``negative_loss_weight`` to control
            the relative importance of negative vs positive samples. *Default*: ``False``.
        negative_loss_weight: (float) Relative weight applied to the loss for negative samples. Must be > 0.
            Values < 1 down-weight negatives; values > 1 up-weight them. Only has effect when
            ``use_negative_frames`` is ``True``. *Default*: `1.0`.
        val_negative_frames: (bool) **Experimental.** ``bbox_*`` models only: also
            keep the user-confirmed negative frames of the validation labels in the
            validation set (training keeps them with ``use_negative_frames``). The
            validation loss then includes their background terms (``val/loss``,
            which checkpoints, early stopping and ``reduce_lr_on_plateau`` follow
            by default, grows; prefer a box metric), and boxes detected on them
            count as false positives in the training-time box metrics. The
            post-training metrics skip frames with no labelled box. Not written to
            ``training_config.yaml`` while ``False``. *Default*: ``False``.
        ignore_box_category: (str) **Experimental.** ``bbox_detr`` only: user boxes
            of this category mark regions that are not objects and not background,
            e.g. animals left unlabelled in a partly labelled frame. They go through
            the same augmentation as the other boxes but are never matched, never
            counted as objects and never ground truth. In the score loss, a query
            that matches no object and whose predicted box lies inside an ignore
            box by at least ``ignore_box_min_cover`` of its own area gets no
            background loss; in the box metrics a detection is neither a hit nor a
            false positive by the same rule. They are kept when the other boxes
            are derived from instances or masks (``bbox_source``), and do not make
            ``bbox_source: auto`` choose ``bboxes``. Frames whose only boxes are
            ignore boxes are training frames. Must not be one of the detector's
            ``categories``, nor ``"object"`` (the name of boxes without a
            category). ``None`` turns it off. Not written to
            ``training_config.yaml`` while ``None``. *Default*: ``None``.
        ignore_box_min_cover: (float) **Experimental.** With
            ``ignore_box_category``: the share of a query's predicted box (or a
            detection, in the box metrics) that must lie inside one ignore box
            (intersection over the predicted box's area) for it to be ignored. Not
            written to
            ``training_config.yaml`` while ``0.5``. *Default*: ``0.5``.
        node_loss_mask: (bool) Per-node loss weighting for partially labeled
            skeletons (single-instance, centered-instance and bottom-up confmaps).
            Unlabeled points (sleap-io >= 0.10 ``labeled=False`` and
            ``visible=False``, e.g. COCO ``v=0`` or nodes another dataset of a merged
            skeleton annotates) get zero loss instead of being trained as absent, as
            do nodes listed as unannotated by the per-file stopgap
            ``Labels.provenance["labeled_nodes"]`` (node names or indices; all nodes
            when absent). Also the master switch for ``unlabeled_points``. Fully
            labeled data (every pre-SLP-3.0 file) with ``unlabeled_points: absent``
            trains exactly as with ``False``. *Default*: ``True``.
        unlabeled_points: (str) What a point with no location in the model input
            (NaN, e.g. COCO ``v=0``, or pushed out of the image/crop by augmentation)
            trains as. ``"absent"`` keeps weight 1 and trains an all-zero confmap
            (SLEAP's historical behavior); ``"ignore"`` gives it zero loss weight
            (as mmpose does). Negative frames always train as absent. Requires
            ``node_loss_mask``. *Default*: ``"absent"``.
        supervise_occluded: (bool) If ``True``, labeled-but-occluded points that carry
            estimated coordinates (sleap-io >= 0.10; COCO ``v=1``) are trained as
            Gaussians at those coordinates; if ``False`` they get zero loss. Crop sizes,
            crop boxes and centroids use them either way. *Default*: ``True``.
        supervise_occluded_exclude_nodes: (list of str) **Experimental.**
            ``centered_instance`` with ``preprocessing.crop_pipeline: warp`` only:
            node name patterns (``fnmatch`` wildcards, matched case-sensitively
            and then case-insensitively) whose occluded points (labeled, not
            visible) get zero localization loss even with
            ``supervise_occluded: True``, for nodes whose estimated occluded
            coordinates are unreliable. A ProbPose head still trains on them.
            Written to ``training_config.yaml`` only when set.
            *Default*: ``None``.
        node_group_weights: (NodeGroupWeightsConfig) Loss weights by node-name
            group on top of the per-node masking, e.g. so that the nodes every
            dataset of a merged skeleton shares and each dataset's own nodes carry
            half of the loss each on every sample. See `NodeGroupWeightsConfig`.
            Not written to ``training_config.yaml`` while ``None``.
            *Default*: ``None`` (off).
        skeletons: skeleton configuration for the `.slp` file. This will be pulled from the train dataset and saved to the `training_config.yaml`
        split: (Optional[SplitConfig]) Group-aware train/val split decided before training.
            When set and `val_labels_path` is not provided, the trainer
            partitions the training labels by the configured group key (`frame`/`video`/
            `identity`) instead of the default frame-level random `validation_fraction`
            split. *Default*: `None` (unchanged default behavior).
        centroids_from_masks: (str) Derive `UserCentroid` annotations from the labels'
            segmentation masks at load time, so a MASK-ONLY dataset (no pose
            annotations at all) can train a centroid model. The value names the
            derivation method — `center_of_mass` or `bbox_center`, the two
            `sio.SegmentationMask.to_centroid` offers — and `None` (default)
            disables it. (`geometric_median` is defined over a point set and does
            not apply to masks; it is available for pose-derived centroids via
            `centroid_method`.) Frames that
            already carry user centroids are left alone. Once derived, the ordinary
            `centroid_source="user"` path takes over unchanged; nothing downstream
            knows the centroids came from masks. *Default*: `None`.
        bbox_source: (str) Where the `bbox_*` model types read their ground-truth boxes
            from: `bboxes` (the frames' `UserBoundingBox` annotations,
            `LabeledFrame.bboxes`), `instances` (a tight box around each user pose
            instance's visible points, derived at load time with
            `sio.Instance.to_bbox`), `masks` (each user segmentation mask's extent,
            `sio.SegmentationMask.to_bbox`), or `auto` (default): per labels file,
            `bboxes` if it carries any user box, else `instances`, else `masks`.
            Derived boxes are added to the frames in memory only. Ignored by every
            other model type. *Default*: `"auto"`.
        bbox_padding: (float) Pixels added on every side of boxes derived from
            instances or masks (`bbox_source` resolving to `instances`/`masks`).
            Pose keypoints sit inside the animal's outline, so a tight keypoint box
            is slightly smaller than the animal; a few pixels of padding compensate.
            Never applied to existing `UserBoundingBox` annotations. *Default*: `0.0`.
        instance_filter: (InstanceFilterConfig) Train-time instance filters for
            `crop_pipeline="warp"` (validation keeps every instance). *Default*: `None`.
        merge_skeletons: (bool) **Experimental.** Train a `bottomup`, `centroid` or
            `single_instance` model on labels files whose skeletons differ. The
            model's skeleton is the union of the training files' nodes, matched by
            name (the head's `part_names` when set, else every node in the order
            first seen), with every file's edges and symmetries (a bottom-up head's
            `pafs.edges` replace the edges when set). Each training and validation
            file's instances are mapped onto it by node name; the nodes a file
            does not have are marked unlabeled, so with `node_loss_mask` they get
            zero loss (and a part-affinity edge counts only where the file labels
            both ends). `False` keeps the check that every file has the same
            skeleton. Written to `training_config.yaml` only when `True`.
            *Default*: `False`.
        multiview: (MultiviewConfig) Multi-camera data of the volumetric model
            (`centered_volume`); ignored by every other model type. *Default*: `None`.
    """

    train_labels_path: Optional[List[str]] = None
    val_labels_path: Optional[List[str]] = None  # TODO : revisit MISSING!
    val_names: Optional[List[str]] = None
    validation_fraction: float = 0.1
    use_same_data_for_val: bool = False
    test_file_path: Optional[Any] = field(
        default=None, validator=validate_test_file_path
    )
    provider: str = "LabelsReader"
    user_instances_only: bool = True
    data_pipeline_fw: str = "torch_dataset"
    cache_img_path: Optional[str] = None
    use_existing_imgs: bool = False
    delete_cache_imgs_after_training: bool = True
    parallel_caching: bool = True
    cache_workers: int = 0
    max_open_videos: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(1))
    )
    preprocessing: PreprocessingConfig = field(factory=PreprocessingConfig)
    use_augmentations_train: bool = True
    augmentation_config: Optional[AugmentationConfig] = field(
        factory=lambda: AugmentationConfig(geometric=GeometricConfig())
    )
    use_negative_frames: bool = False
    negative_loss_weight: float = field(default=1.0, validator=validators.gt(0))
    val_negative_frames: bool = False
    ignore_box_category: Optional[str] = None
    ignore_box_min_cover: float = field(
        default=0.5, validator=[validators.gt(0), validators.le(1)]
    )
    node_loss_mask: bool = True
    unlabeled_points: str = field(
        default="absent", validator=validators.in_(("absent", "ignore"))
    )
    supervise_occluded: bool = True
    supervise_occluded_exclude_nodes: Optional[List[str]] = field(
        default=None,
        validator=lambda instance, attr, value: (
            instance.validate_supervise_occluded_exclude_nodes()
        ),
    )
    node_group_weights: Optional[NodeGroupWeightsConfig] = None
    skeletons: Optional[list] = None
    identity: Optional[IdentityConfig] = None
    split: Optional[SplitConfig] = None
    centroids_from_masks: Optional[str] = None
    bbox_source: str = field(
        default="auto",
        validator=validators.in_(("auto", "bboxes", "instances", "masks")),
    )
    bbox_padding: float = field(default=0.0, validator=validators.ge(0))
    instance_filter: Optional[InstanceFilterConfig] = None
    merge_skeletons: bool = False
    multiview: Optional[MultiviewConfig] = None

    def validate_supervise_occluded_exclude_nodes(self):
        """`supervise_occluded_exclude_nodes`: a list of non-empty name patterns."""
        names = self.supervise_occluded_exclude_nodes
        if names is None:
            return
        if isinstance(names, str):
            raise ValueError(
                "supervise_occluded_exclude_nodes must be a list of node name "
                f"patterns, got the string {names!r}."
            )
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "supervise_occluded_exclude_nodes entries must be non-empty "
                    f"node name patterns, got {name!r}."
                )


def data_mapper(legacy_config: dict) -> DataConfig:
    """Maps the legacy data configuration to the new data configuration.

    Args:
        legacy_config: A dictionary containing the legacy data configuration.

    Returns:
        An instance of `DataConfig` with the mapped configuration.
    """
    legacy_config_data = legacy_config.get("data", {})
    legacy_config_optimization = legacy_config.get("optimization", {})
    train_labels_path = legacy_config_data.get("labels", {}).get(
        "training_labels", None
    )
    val_labels_path = legacy_config_data.get("labels", {}).get(
        "validation_labels", None
    )

    # get skeleton(s)
    json_skeletons = legacy_config_data.get("labels", {}).get("skeletons", None)
    skeletons_list = None
    if json_skeletons is not None:
        skeletons_list = []
        skeletons = SkeletonDecoder().decode(json_skeletons)
        skeletons = yaml.safe_load(SkeletonYAMLEncoder().encode(skeletons))
        for skl_name in skeletons.keys():
            skl = skeletons[skl_name]
            skl["name"] = skl_name
            skeletons_list.append(skl)

    data_cfg_args = {}
    preprocessing_args = {}
    intensity_args = {}
    geometric_args = {}

    if train_labels_path is not None:
        data_cfg_args["train_labels_path"] = [train_labels_path]
    if val_labels_path is not None:
        data_cfg_args["val_labels_path"] = [val_labels_path]
    if (
        legacy_config_data.get("labels", {}).get("validation_fraction", None)
        is not None
    ):
        data_cfg_args["validation_fraction"] = legacy_config_data["labels"][
            "validation_fraction"
        ]
    if legacy_config_data.get("labels", {}).get("test_labels", None) is not None:
        data_cfg_args["test_file_path"] = legacy_config_data["labels"]["test_labels"]

    # preprocessing
    if legacy_config_data.get("preprocessing", {}).get("ensure_rgb", None) is not None:
        preprocessing_args["ensure_rgb"] = legacy_config_data["preprocessing"][
            "ensure_rgb"
        ]
    if (
        legacy_config_data.get("preprocessing", {}).get("ensure_grayscale", None)
        is not None
    ):
        preprocessing_args["ensure_grayscale"] = legacy_config_data["preprocessing"][
            "ensure_grayscale"
        ]
    if (
        legacy_config_data.get("preprocessing", {}).get("target_height", None)
        is not None
    ):
        preprocessing_args["max_height"] = legacy_config_data["preprocessing"][
            "target_height"
        ]
    if (
        legacy_config_data.get("preprocessing", {}).get("target_width", None)
        is not None
    ):
        preprocessing_args["max_width"] = legacy_config_data["preprocessing"][
            "target_width"
        ]
    if (
        legacy_config_data.get("preprocessing", {}).get("input_scaling", None)
        is not None
    ):
        preprocessing_args["scale"] = legacy_config_data["preprocessing"][
            "input_scaling"
        ]
    if (
        legacy_config_data.get("instance_cropping", {}).get("crop_size", None)
        is not None
    ):
        size = legacy_config_data["instance_cropping"]["crop_size"]
        preprocessing_args["crop_size"] = size

    # augmentation
    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "uniform_noise_min_val", None
        )
        is not None
    ):
        intensity_args["uniform_noise_min"] = max(
            legacy_config_optimization["augmentation_config"]["uniform_noise_min_val"],
            0.0,
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "uniform_noise_max_val", None
        )
        is not None
    ):
        intensity_args["uniform_noise_max"] = min(
            legacy_config_optimization["augmentation_config"]["uniform_noise_max_val"],
            1.0,
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "uniform_noise", None
        )
        is not None
    ):
        intensity_args["uniform_noise_p"] = float(
            legacy_config_optimization["augmentation_config"]["uniform_noise"]
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "gaussian_noise_mean", None
        )
        is not None
    ):
        intensity_args["gaussian_noise_mean"] = legacy_config_optimization[
            "augmentation_config"
        ]["gaussian_noise_mean"]

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "gaussian_noise_stddev", None
        )
        is not None
    ):
        intensity_args["gaussian_noise_std"] = legacy_config_optimization[
            "augmentation_config"
        ]["gaussian_noise_stddev"]

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "gaussian_noise", None
        )
        is not None
    ):
        intensity_args["gaussian_noise_p"] = float(
            legacy_config_optimization["augmentation_config"]["gaussian_noise"]
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "contrast_min_gamma", None
        )
        is not None
    ):
        intensity_args["contrast_min"] = max(
            legacy_config_optimization["augmentation_config"]["contrast_min_gamma"],
            0.0,
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "contrast_max_gamma", None
        )
        is not None
    ):
        intensity_args["contrast_max"] = max(
            legacy_config_optimization["augmentation_config"]["contrast_max_gamma"],
            0.0,
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get("contrast", None)
        is not None
    ):
        intensity_args["contrast_p"] = float(
            legacy_config_optimization["augmentation_config"]["contrast"]
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "brightness_min_val", None
        )
        is not None
    ):
        intensity_args["brightness_min"] = min(
            max(
                legacy_config_optimization["augmentation_config"]["brightness_min_val"],
                0.0,
            ),
            2.0,
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "brightness_max_val", None
        )
        is not None
    ):
        intensity_args["brightness_max"] = min(
            legacy_config_optimization["augmentation_config"]["brightness_max_val"], 2.0
        )  # kornia brightness_max can only be 2.0

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "brightness", None
        )
        is not None
    ):
        intensity_args["brightness_p"] = float(
            legacy_config_optimization["augmentation_config"]["brightness"]
        )

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "rotation_min_angle", None
        )
        is not None
    ):
        geometric_args["rotation_min"] = legacy_config_optimization[
            "augmentation_config"
        ]["rotation_min_angle"]

    if (
        legacy_config_optimization.get("augmentation_config", {}).get(
            "rotation_max_angle", None
        )
        is not None
    ):
        geometric_args["rotation_max"] = legacy_config_optimization[
            "augmentation_config"
        ]["rotation_max_angle"]

    if (
        legacy_config_optimization.get("augmentation_config", {}).get("scale_min", None)
        is not None
    ):
        geometric_args["scale_min"] = legacy_config_optimization["augmentation_config"][
            "scale_min"
        ]

    if (
        legacy_config_optimization.get("augmentation_config", {}).get("scale_max", None)
        is not None
    ):
        geometric_args["scale_max"] = legacy_config_optimization["augmentation_config"][
            "scale_max"
        ]

    if legacy_config_optimization.get("augmentation_config", {}).get(
        "random_flip", False
    ):
        if legacy_config_optimization["augmentation_config"].get(
            "flip_horizontal", True
        ):
            geometric_args["flip_p"] = 0.5
        else:
            logger.warning(
                "Legacy config has vertical flip (flip_horizontal=False) enabled; "
                "vertical flip is not supported in sleap-nn and will be dropped."
            )

    # Legacy SLEAP applies `rotate`, `translate` and `scale` as independent
    # transforms, each with p=1.0 when its flag is on and not at all when off. Map
    # them onto the per-transform probabilities rather than the bundled `affine_p`:
    # `GeometricConfig` defaults `rotation_p`/`scale_p` to 1.0, and any non-None
    # per-transform probability makes the augmenter ignore `affine_p`, so leaving
    # them unset would apply rotation and scale regardless of the legacy flags.
    legacy_aug = legacy_config_optimization.get("augmentation_config", {}) or {}
    geometric_args["rotation_p"] = 1.0 if legacy_aug.get("rotate", False) else 0.0
    geometric_args["scale_p"] = 1.0 if legacy_aug.get("scale", False) else 0.0
    geometric_args["affine_p"] = 0.0

    if legacy_aug.get("translate", False):
        logger.warning(
            "Legacy config has translation augmentation enabled; legacy translation "
            "is specified in pixels while sleap-nn uses a fraction of the image size, "
            "so it cannot be converted and will be dropped. Set "
            "`data_config.augmentation_config.geometric.translate_width`/"
            "`translate_height`/`translate_p` to enable translation."
        )

    data_cfg_args["preprocessing"] = PreprocessingConfig(**preprocessing_args)
    data_cfg_args["augmentation_config"] = AugmentationConfig(
        intensity=IntensityConfig(**intensity_args),
        geometric=GeometricConfig(**geometric_args),
    )

    data_cfg_args["skeletons"] = (
        skeletons_list
        if skeletons_list is not None and len(skeletons_list) > 0
        else None
    )

    return DataConfig(**data_cfg_args)


def check_spatial_crop_options(config: Any) -> None:
    """Refuse prompt / oriented-crop settings that cannot be used as configured.

    Checked when a training config is verified and when a saved model config is
    loaded for prediction, so a config that relies on node names the options no
    longer infer (``prompt_mode`` without ``prompt_nodes``, ``oriented_crop``
    without its node lists, the removed ``prompt_role_nodes``) fails with an
    error naming the keys to set instead of predicting differently.

    Args:
        config: A full training config (``DictConfig``).

    Raises:
        ValueError: On a setting that cannot be used, or when the model's
            ``backbone_config.pretrained.prompt_channels`` differs from the
            number of channels the prompt settings draw.
    """
    from omegaconf import OmegaConf

    from sleap_nn.architectures.prompt_adapter import PromptSpec
    from sleap_nn.data.oriented_crop import OrientedCropSpec

    pre = OmegaConf.select(config, "data_config.preprocessing", default=None)
    part_names = OmegaConf.select(
        config, "model_config.head_configs.centered_instance.confmaps.part_names"
    )
    spec = PromptSpec.from_preprocessing(
        pre, list(part_names) if part_names is not None else None
    )
    oriented = OrientedCropSpec.from_config(config)
    if spec is not None or oriented is not None:
        option = "prompt_mode" if spec is not None else "oriented_crop"
        heads = OmegaConf.select(config, "model_config.head_configs", default=None)
        if heads is None or heads.get("centered_instance") is None:
            raise ValueError(
                f"data_config.preprocessing.{option} is for centered_instance models."
            )
        if pre.get("crop_pipeline", "legacy") != "warp":
            raise ValueError(
                f"data_config.preprocessing.{option} needs crop_pipeline: warp (and "
                "crop_mode: bbox)."
            )
    bb_cfg = OmegaConf.select(config, "model_config.backbone_config", default=None)
    channels = 0
    active_bb = "pretrained"
    if bb_cfg is not None:
        for bb_name in ("pretrained", "unet", "convnext", "swint"):
            leaf = OmegaConf.select(bb_cfg, bb_name, default=None)
            if leaf is not None:
                active_bb = bb_name
                channels = int(
                    OmegaConf.select(leaf, "prompt_channels", default=0) or 0
                )
                break
    if spec is not None and channels != spec.channels:
        raise ValueError(
            f"model_config.backbone_config.{active_bb}.prompt_channels is "
            f"{channels}, but the prompt settings draw {spec.channels} channels "
            f"({len(spec.nodes)} prompt_nodes + {len(spec.edges)} prompt_edges"
            f"{', x2 for neighbours' if spec.neighbors else ''}). Set "
            f"prompt_channels: {spec.channels}."
        )
    if spec is None and channels > 0:
        raise ValueError(
            f"model_config.backbone_config.{active_bb}.prompt_channels is {channels}, "
            "but data_config.preprocessing.prompt_mode is not set: set prompt_mode "
            "and prompt_nodes (and prompt_edges), or prompt_channels: 0."
        )
