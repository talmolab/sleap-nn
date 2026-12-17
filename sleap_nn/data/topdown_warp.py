"""Single-warp centered-instance data path (``preprocessing.crop_pipeline="warp"``).

The stock :class:`~sleap_nn.data.custom_datasets.CenteredInstanceDataset` decodes a
frame, size-matches it to ``max_hw`` (resize + pad of the whole frame), cuts an
oversized pre-crop, augments it, re-crops it and renders float32 confidence maps in
the worker. For large multi-dataset training (hundreds of thousands of people from
frames of many sizes) that costs ~8 ms of CPU per sample and ~70 MB of float32 per
256-sample batch through the worker -> main-process pipe.

This module does the same job in one resample:

1. :func:`build_instance_table` flattens the labels into numpy arrays once (image
   path, box, keypoints on the model's node list, per-node loss weight, labels
   index). Workers never touch ``sio.Labels`` objects (unless a video is not a list
   of image files, in which case frames are read through the labels as usual).
2. :class:`WarpCenteredInstanceDataset` reads the frame and builds ONE affine
   (box window -> ``crop_size`` crop, with the rotation / scale / translation / flip
   augmentation folded in) and calls ``cv2.warpAffine`` from the full frame straight
   to the output crop: no size matcher, no pre-crop, no full-frame copies.
   Without augmentation the affine is exactly the box-scaled window of
   :func:`~sleap_nn.data.instance_cropping.bbox_crop_windows`, i.e. the same pixels
   the top-down inference layer cuts with
   :func:`~sleap_nn.data.instance_cropping.crop_windows`.
3. Samples are uint8 crops + crop keypoints (+ per-node weights when they can
   differ from 1). With ``gpu_confmaps`` the confidence maps are rendered on the
   GPU in the training step (:func:`render_confmaps`, the same ``make_confmaps``
   math), so no float maps cross the process boundary. For distillation with a
   ``teacher_crop_size``, training samples also carry ``teacher_image``: the same
   window and augmentation draw cut at the teacher's resolution from the same
   decoded frame (a second warp, no second decode).
4. :class:`BalancedBatchSampler` composes every batch from fixed per-file counts
   (``labels_idx``) or per-sample file weights, with an iteration-based epoch
   length, per-rank streams and a resumable position (:class:`BalancedDataLoader`).
   The bbox datasets use it too.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import sleap_io as sio
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset, Sampler

from sleap_nn.architectures.prompt_adapter import (
    PromptAugConfig,
    PromptSpec,
    augment_neighbor_prompt_keypoints,
    augment_prompt_keypoints,
    check_named_points,
    resolve_named_points,
)

from sleap_nn.data.bboxes import (
    bbox_category_name,
    frame_user_bboxes,
    resolve_bbox_source,
)
from sleap_nn.data.confidence_maps import make_confmaps
from sleap_nn.data.instance_cropping import (
    BBoxCropSpec,
    bbox_crop_windows,
    crop_hw,
    window_corners,
)
from sleap_nn.data.oriented_crop import OrientedCropSpec, oriented_crop_affine_np
from sleap_nn.data.node_weights import (
    UNLABELED_POINTS_MODES,
    check_some_node_weighted,
    get_labeled_nodes_weights,
    instance_node_weights,
)
from sleap_nn.data.photometric_extra import ExtraPhotometric
from sleap_nn.data.utils import make_grid_vectors

try:  # cv2 is a hard dependency of the warp path only.
    import cv2

    cv2.setNumThreads(1)
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# Instance table
# ---------------------------------------------------------------------------


@dataclass
class InstanceFilter:
    """Train-time instance filters (``data_config.instance_filter``).

    Attributes:
        min_labeled_nodes: Keep an instance only if at least this many of
            ``count_nodes`` have a location (and are labeled by its file).
        count_nodes: Node names counted by ``min_labeled_nodes``; ``None`` counts
            every model node (e.g. the 12 COCO limb joints for "6 of 12 limbs").
        min_bbox_size: Keep an instance only if ``sqrt(box area)`` in frame pixels is
            at least this.
    """

    min_labeled_nodes: int = 0
    count_nodes: Optional[List[str]] = None
    min_bbox_size: float = 0.0

    @classmethod
    def from_config(cls, cfg) -> Optional["InstanceFilter"]:
        """Build from a ``data_config.instance_filter`` DictConfig (or ``None``)."""
        if cfg is None:
            return None
        return cls(
            min_labeled_nodes=int(cfg.get("min_labeled_nodes", 0) or 0),
            count_nodes=(
                list(cfg.get("count_nodes")) if cfg.get("count_nodes") else None
            ),
            min_bbox_size=float(cfg.get("min_bbox_size", 0.0) or 0.0),
        )


@dataclass
class InstanceTable:
    """All training instances as flat arrays (cheap to fork/pickle to workers)."""

    labels_idx: np.ndarray  # (n,) int16
    lf_idx: np.ndarray  # (n,) int32
    video_idx: np.ndarray  # (n,) int32
    frame_idx: np.ndarray  # (n,) int32
    path_id: np.ndarray  # (n,) int32 into `paths`, -1 = read through the labels
    paths: np.ndarray  # (n_images,) bytes
    box: np.ndarray  # (n, 4) float32 x1, y1, x2, y2 in frame px
    kpts: np.ndarray  # (n, K, 2) float32, NaN = no location
    weight: np.ndarray  # (n, K) float32: 0 = node not localized for this instance
    num_instances: np.ndarray  # (n,) int16 user instances in the frame
    # Per-point visibility (v=2) and ProbPose schema mask (includes v=1 occluded
    # points even when localization skips them via supervise_occluded_exclude_nodes).
    kpts_vis: Optional[np.ndarray] = None  # (n, K) bool: True iff finite & visible
    probpose_mask: Optional[np.ndarray] = (
        None  # (n, K) bool: schema & (labeled|visible)
    )
    filtered: Dict[str, int] = field(default_factory=dict)
    # Crop box origin counts: "gt" and, with detector boxes, "detector".
    box_sources: Dict[str, int] = field(default_factory=dict)
    # Spatial prompt points (with `prompt_nodes`), visible points only:
    # - prompt_kpts: (n, P, 2) float32 frame pixels, in `prompt_nodes` order
    # - frame_prompt_kpts: (n_frame_insts, P, 2) float32, every instance of each frame
    # - frame_prompt_range: (n, 3) int32 [start, end, self_idx] into frame_prompt_kpts
    prompt_kpts: Optional[np.ndarray] = None
    frame_prompt_kpts: Optional[np.ndarray] = None
    frame_prompt_range: Optional[np.ndarray] = None
    # Oriented-crop points (with `oriented_nodes`): (n, Q, 2) float32 frame pixels,
    # visible points only, in `OrientedCropSpec.nodes` order.
    oriented_kpts: Optional[np.ndarray] = None

    def __len__(self) -> int:
        """Number of samples (or batches)."""
        return len(self.labels_idx)


def _image_path(video: sio.Video, frame_idx: int) -> Optional[str]:
    """The image file of a frame when the video is a list of images, else None."""
    fn = video.filename
    if isinstance(fn, (list, tuple)):
        return fn[frame_idx]
    if isinstance(fn, str) and fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return fn
    return None


def _linked_detector_boxes(
    lf: sio.LabeledFrame,
    categories: Optional[set],
    detector: Optional[str],
    min_score: float,
) -> Dict[int, sio.BoundingBox]:
    """Predicted boxes of a frame linked to an instance: ``{id(instance): box}``.

    Only non-empty boxes of ``categories`` (any if ``None``), from ``detector`` (box
    ``source``; any if ``None``) and scoring at least ``min_score`` count; when
    several are linked to one instance the highest-scoring one wins.
    """
    out: Dict[int, sio.BoundingBox] = {}
    for b in getattr(lf, "bboxes", None) or []:
        inst = getattr(b, "instance", None)
        if (
            inst is None
            or not b.is_predicted
            or b.is_empty
            or b.width <= 0
            or b.height <= 0
        ):
            continue
        if categories is not None and bbox_category_name(b) not in categories:
            continue
        if detector is not None and b.source != detector:
            continue
        score = float(getattr(b, "score", 0.0) or 0.0)
        if score < min_score:
            continue
        prev = out.get(id(inst))
        if prev is None or score > float(getattr(prev, "score", 0.0) or 0.0):
            out[id(inst)] = b
    return out


#: ``supervise_occluded_exclude_nodes`` pattern sets already warned about as
#: matching no node (the train and val tables are built from the same patterns).
_WARNED_EXCLUDE_PATTERNS: set = set()


def build_instance_table(
    labels_list: Sequence[sio.Labels],
    node_names: Sequence[str],
    bbox_source: str = "auto",
    bbox_padding: float = 0.0,
    bbox_categories: Optional[Sequence[str]] = None,
    instance_filter: Optional[InstanceFilter] = None,
    user_instances_only: bool = True,
    supervise_occluded: bool = True,
    supervise_occluded_exclude_nodes: Optional[Sequence[str]] = None,
    emit_probpose: bool = False,
    crop_bbox_source: str = "gt",
    crop_bbox_detector: Optional[str] = None,
    crop_bbox_min_score: float = 0.0,
    crop_bbox_fallback: str = "gt",
    prompt_nodes: Optional[Sequence[Sequence[str]]] = None,
    oriented_nodes: Optional[Sequence[str]] = None,
) -> InstanceTable:
    """Flatten labels into an :class:`InstanceTable` on the model's node list.

    Nodes are matched by name, so files with different skeletons (COCO-17, AIC-14,
    a union skeleton) can train one model; a model node missing from a file gets
    weight 0 for that file's instances. Boxes follow
    :func:`~sleap_nn.data.bboxes.instance_crop_bbox` (``bboxes``: the user box
    linked to the instance; else the tight keypoint box + ``bbox_padding``), except
    that a linked box whose category is not in ``bbox_categories`` (e.g. MPII's
    *head* boxes) is ignored. Per-node weights combine the file's
    ``provenance["labeled_nodes"]`` and the points' own ``labeled`` flags (when
    sleap-io provides them) exactly as the stock datasets do
    (:func:`~sleap_nn.data.node_weights.instance_node_weights`).

    With ``crop_bbox_source="detector"`` the crop box is instead the predicted box
    linked to the instance (a detector box matched to the ground truth; filtered by
    ``bbox_categories``, ``crop_bbox_detector`` and ``crop_bbox_min_score``), and an
    instance without one falls back to the box above (``crop_bbox_fallback="gt"``)
    or is dropped (``"drop"``).

    ``prompt_nodes`` (entries of alternative names, see
    :class:`~sleap_nn.architectures.prompt_adapter.PromptSpec`) adds the spatial
    prompt points of every instance (and of the other instances of its frame);
    ``oriented_nodes`` adds the points an oriented crop is computed from. Both
    are matched by name in each file and hold visible points only.

    Raises:
        ValueError: If ``bbox_source`` resolves to ``masks`` (not supported here),
            ``crop_bbox_source`` / ``crop_bbox_fallback`` is unknown, a
            ``prompt_nodes`` / ``oriented_nodes`` entry matches no node of any
            file's skeleton, or no instance is left.
    """
    if crop_bbox_source not in ("gt", "detector"):
        raise ValueError(
            f"crop_bbox_source must be 'gt' or 'detector', got {crop_bbox_source!r}."
        )
    if crop_bbox_fallback not in ("gt", "drop"):
        raise ValueError(
            f"crop_bbox_fallback must be 'gt' or 'drop', got {crop_bbox_fallback!r}."
        )
    use_det = crop_bbox_source == "detector"
    use_prompt = prompt_nodes is not None
    use_orient = oriented_nodes is not None
    n_prompt = len(prompt_nodes) if use_prompt else 0
    K = len(node_names)
    occ_exclude_k = np.zeros(K, dtype=bool)
    if isinstance(supervise_occluded_exclude_nodes, str):
        # A bare string would be iterated per character ("*" matches every node).
        raise ValueError(
            "supervise_occluded_exclude_nodes must be a list of node name patterns, "
            f"got the string {supervise_occluded_exclude_nodes!r}."
        )
    if supervise_occluded and supervise_occluded_exclude_nodes:
        import fnmatch

        pats = [str(p) for p in supervise_occluded_exclude_nodes if p]
        unmatched = []
        for pat in pats:
            hit = np.array(
                [
                    fnmatch.fnmatchcase(nm, pat)
                    or fnmatch.fnmatchcase(nm.lower(), pat.lower())
                    for nm in node_names
                ],
                dtype=bool,
            )
            occ_exclude_k |= hit
            if not hit.any():
                unmatched.append(pat)
        if unmatched and tuple(unmatched) not in _WARNED_EXCLUDE_PATTERNS:
            # Once per pattern set (the train and val tables match the same nodes).
            _WARNED_EXCLUDE_PATTERNS.add(tuple(unmatched))
            logger.warning(
                f"data_config.supervise_occluded_exclude_nodes: {unmatched} match no "
                f"node of the model ({list(node_names)}), so they exclude nothing. "
                "Patterns are fnmatch wildcards matched against the whole node name "
                "(e.g. '*paw*', not 'paw')."
            )
    count_idx = None
    if instance_filter is not None and instance_filter.count_nodes:
        count_idx = np.array(
            [
                node_names.index(n)
                for n in instance_filter.count_nodes
                if n in node_names
            ]
        )
    cats = set(bbox_categories) if bbox_categories else None
    paths: List[str] = []
    path_ids: Dict[str, int] = {}
    cols = {
        k: []
        for k in (
            "labels_idx",
            "lf_idx",
            "video_idx",
            "frame_idx",
            "path_id",
            "box",
            "kpts",
            "weight",
            "num_instances",
        )
    }
    prompt_kpts_col: List[np.ndarray] = []
    frame_prompt_kpts_all: List[np.ndarray] = []
    frame_prompt_range_col: List[Tuple[int, int, int]] = []
    oriented_kpts_col: List[np.ndarray] = []
    kpts_vis_col: List[np.ndarray] = []
    probpose_mask_col: List[np.ndarray] = []
    n_small = n_few = n_empty = n_no_det = 0
    box_sources = {"gt": 0, "detector": 0} if use_det else {"gt": 0}
    # Per-file node masks (skeleton order), computed once; a mask that leaves no
    # node of the model weighted in any file is an error, not an empty dataset.
    file_sk_weights = [
        get_labeled_nodes_weights(labels, labels.skeletons[0].node_names)
        for labels in labels_list
    ]
    file_masks = []
    for labels, w_sk in zip(labels_list, file_sk_weights):
        # A file without the key weights every node its skeleton has.
        sk_names = labels.skeletons[0].node_names
        file_masks.append(
            np.array(
                [w_sk[sk_names.index(n)] if n in sk_names else 0.0 for n in node_names],
                dtype=np.float32,
            )
        )
    check_some_node_weighted(file_masks, labels_list)
    file_skeletons = [labels.skeletons[0].node_names for labels in labels_list]
    if use_prompt:
        check_named_points(file_skeletons, prompt_nodes, "prompt_nodes")
    if use_orient:
        check_named_points(
            file_skeletons,
            [(n,) for n in oriented_nodes],
            "oriented_crop_anterior_indices / oriented_crop_posterior_indices",
        )
    for li, labels in enumerate(labels_list):
        sk_names = labels.skeletons[0].node_names
        src = np.array([sk_names.index(n) if n in sk_names else -1 for n in node_names])
        has = src >= 0
        p_idx = resolve_named_points(sk_names, prompt_nodes) if use_prompt else None
        p_has = (p_idx >= 0) if p_idx is not None else None
        o_idx = (
            resolve_named_points(sk_names, [(n,) for n in oriented_nodes])
            if use_orient
            else None
        )
        w_sk = file_sk_weights[li]
        source = resolve_bbox_source(labels, bbox_source)
        if source == "masks":
            raise ValueError(
                "crop_pipeline='warp' takes crop boxes from user boxes or keypoints; "
                "bbox_source='masks' is not supported."
            )
        video_index = {id(v): i for i, v in enumerate(labels.videos)}
        for lfi, lf in enumerate(labels.labeled_frames):
            insts = lf.user_instances if user_instances_only else lf.instances
            if not insts:
                continue
            frame_p_start = frame_p_end = 0
            frame_pk_list: Optional[List[np.ndarray]] = None
            if use_prompt:
                frame_pk_list = []
                for inst_f in insts:
                    pts_vis = inst_f.numpy(invisible_as_nan=True)
                    pk = np.full((n_prompt, 2), np.nan, dtype=np.float32)
                    if p_has is not None and p_has.any():
                        pk[p_has] = pts_vis[p_idx[p_has]]
                    frame_pk_list.append(pk)
                frame_p_start = len(frame_prompt_kpts_all)
                frame_prompt_kpts_all.extend(frame_pk_list)
                frame_p_end = len(frame_prompt_kpts_all)
            linked = {}
            if source == "bboxes":
                for b in frame_user_bboxes(lf):
                    inst = getattr(b, "instance", None)
                    if inst is not None and (
                        cats is None or bbox_category_name(b) in cats
                    ):
                        linked[id(inst)] = b
            det_linked = (
                _linked_detector_boxes(
                    lf, cats, crop_bbox_detector, float(crop_bbox_min_score)
                )
                if use_det
                else {}
            )
            path = _image_path(lf.video, lf.frame_idx)
            pid = -1
            if path is not None:
                pid = path_ids.setdefault(path, len(paths))
                if pid == len(paths):
                    paths.append(path)
            for inst_pos, inst in enumerate(insts):
                w_all, pts_all = instance_node_weights(
                    inst, w_sk, inst.numpy(), supervise_occluded=True
                )
                w_inst, pts = (
                    (w_all, pts_all)
                    if supervise_occluded
                    else instance_node_weights(
                        inst, w_sk, inst.numpy(), supervise_occluded=False
                    )
                )
                pts_arr = inst.points
                p_names = getattr(getattr(pts_arr, "dtype", None), "names", None) or ()
                if "visible" in p_names:
                    vis_sk = np.asarray(pts_arr["visible"], dtype=bool) & np.isfinite(
                        pts_all
                    ).all(axis=-1)
                else:
                    vis_sk = np.isfinite(inst.numpy(invisible_as_nan=True)).all(axis=-1)

                k = np.full((K, 2), np.nan, np.float32)
                w_pp = np.zeros(K, dtype=bool)
                k_vis = np.zeros(K, dtype=bool)
                w_file = np.zeros(K, np.float32)
                # Occluded points `supervise_occluded_exclude_nodes` takes out of the
                # localization loss: still located, so they keep their place in the
                # crop box and the instance filter's counts.
                excluded = np.zeros(K, dtype=bool)
                if has.any():
                    src_h = src[has]
                    w_pp[has] = w_all[src_h] > 0
                    k_vis[has] = vis_sk[src_h] & w_pp[has]
                    w_file[has] = w_inst[src_h]
                    # Keep finite coords for both v=2 and v=1 where w_pp is active so
                    # ProbPose in_crop/oob see true warped bounds even when localization
                    # skips occluded nodes; __getitem__ masks k[w_file == 0] = NaN after
                    # building ProbPose targets.
                    k[has] = pts_all[src_h]
                    if occ_exclude_k.any():
                        occ_k = np.isfinite(k).all(axis=-1) & ~k_vis & w_pp
                        excluded = occ_k & occ_exclude_k
                        w_file[excluded] = 0.0
                vis = np.isfinite(k).all(-1) & ((w_file > 0) | excluded)
                box_pts = k[vis]
                if not emit_probpose:
                    k[w_file == 0] = np.nan
                else:
                    k[~w_pp] = np.nan
                if not vis.any():
                    n_empty += 1
                    continue
                b = det_linked.get(id(inst))
                if b is None and use_det and crop_bbox_fallback == "drop":
                    n_no_det += 1
                    continue
                box_from = "detector" if b is not None else "gt"
                if b is None:
                    b = linked.get(id(inst))
                if b is not None and not b.is_empty:
                    box = np.asarray(b.bounds if b.is_rotated else b.xyxy, np.float32)
                else:
                    f = box_pts
                    box = np.concatenate(
                        [f.min(0) - bbox_padding, f.max(0) + bbox_padding]
                    )
                if instance_filter is not None:
                    n_lab = vis[count_idx].sum() if count_idx is not None else vis.sum()
                    if n_lab < instance_filter.min_labeled_nodes:
                        n_few += 1
                        continue
                    area = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
                    if math.sqrt(area) < instance_filter.min_bbox_size:
                        n_small += 1
                        continue
                box_sources[box_from] += 1
                cols["labels_idx"].append(li)
                cols["lf_idx"].append(lfi)
                cols["video_idx"].append(video_index[id(lf.video)])
                cols["frame_idx"].append(lf.frame_idx)
                cols["path_id"].append(pid)
                cols["box"].append(box)
                cols["kpts"].append(k)
                cols["weight"].append(w_file)
                cols["num_instances"].append(len(insts))
                if emit_probpose:
                    kpts_vis_col.append(k_vis)
                    probpose_mask_col.append(w_pp)
                if use_prompt and frame_pk_list is not None:
                    prompt_kpts_col.append(frame_pk_list[inst_pos])
                    frame_prompt_range_col.append(
                        (frame_p_start, frame_p_end, frame_p_start + inst_pos)
                    )
                if use_orient:
                    ok_ = np.full((len(oriented_nodes), 2), np.nan, dtype=np.float32)
                    o_has = o_idx >= 0
                    if o_has.any():
                        ok_[o_has] = inst.numpy(invisible_as_nan=True)[o_idx[o_has]]
                    oriented_kpts_col.append(ok_)
    if not cols["labels_idx"]:
        raise ValueError("No training instances left after filtering.")
    table = InstanceTable(
        labels_idx=np.asarray(cols["labels_idx"], np.int16),
        lf_idx=np.asarray(cols["lf_idx"], np.int32),
        video_idx=np.asarray(cols["video_idx"], np.int32),
        frame_idx=np.asarray(cols["frame_idx"], np.int32),
        path_id=np.asarray(cols["path_id"], np.int32),
        # Fixed-width bytes: no per-string Python objects for workers to refcount.
        paths=np.array([p.encode() for p in paths], dtype=bytes),
        box=np.stack(cols["box"]).astype(np.float32),
        kpts=np.stack(cols["kpts"]),
        weight=np.stack(cols["weight"]),
        num_instances=np.asarray(cols["num_instances"], np.int16),
        kpts_vis=np.stack(kpts_vis_col) if emit_probpose else None,
        probpose_mask=np.stack(probpose_mask_col) if emit_probpose else None,
        filtered={
            "no_visible_node": n_empty,
            "few_labeled_nodes": n_few,
            "small_box": n_small,
            **({"no_detector_box": n_no_det} if use_det else {}),
        },
        box_sources=box_sources,
        prompt_kpts=(
            np.stack(prompt_kpts_col).astype(np.float32) if use_prompt else None
        ),
        frame_prompt_kpts=(
            np.stack(frame_prompt_kpts_all).astype(np.float32)
            if use_prompt and frame_prompt_kpts_all
            else None
        ),
        frame_prompt_range=(
            np.asarray(frame_prompt_range_col, dtype=np.int32) if use_prompt else None
        ),
        oriented_kpts=(
            np.stack(oriented_kpts_col).astype(np.float32) if use_orient else None
        ),
    )
    return table


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

#: Batch key of distillation's dual-resolution crop: the sample's window at the
#: teacher's resolution (``teacher_crop_size``), read by
#: :class:`~sleap_nn.training.distillation.Distiller`.
TEACHER_IMAGE_KEY = "teacher_image"

#: ``geometric.affine_sampling`` values (see :class:`WarpAug`).
AFFINE_SAMPLINGS = ("uniform", "mmpose")


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def window_affine(window: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """3x3 frame -> crop affine of a box-scaled window, in keypoint coordinates.

    Keypoints put pixel centers at integer coordinates and windows are in pixel-edge
    coordinates, so this is
    :func:`~sleap_nn.data.instance_cropping.points_to_crop` as a matrix:
    ``c = (p + 0.5 - window[:2]) * scale - 0.5``. ``cv2.warpAffine`` with it samples
    the frame where ``crop_windows`` does.
    """
    sx, sy = float(scale[0]), float(scale[1])
    return (
        _translate(-0.5, -0.5)
        @ np.diag([sx, sy, 1.0])
        @ _translate(0.5 - float(window[0]), 0.5 - float(window[1]))
    )


#: Substrings of node names that :class:`WarpAug` half-body treats as lower body
#: when ``half_body_lower_nodes`` is not given (COCO / AIC / Halpe style names).
LOWER_BODY_KEYWORDS = ("hip", "knee", "ankle", "heel", "toe", "foot")


def _truncnorm(rng: np.random.Generator) -> float:
    """One draw of a standard normal truncated to ``[-1, 1]`` (rejection)."""
    while True:
        v = rng.standard_normal()
        if -1.0 <= v <= 1.0:
            return float(v)


def _odd_kernel(rng: np.random.Generator, lo: int, hi: int) -> int:
    """A random odd kernel size in ``[lo, hi]`` (albumentations ``blur_limit``)."""
    choices = [k for k in range(int(lo), int(hi) + 1) if k % 2 == 1 and k >= 3]
    return int(rng.choice(choices)) if choices else 3


def center_size_window(
    center: np.ndarray,
    size: np.ndarray,
    crop_hw: Tuple[int, int],
    aspect: str = "square",
    min_size: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Window + scale of a ``size`` box at ``center``, fit to the crop's aspect.

    The numpy, padding-free counterpart of
    :func:`~sleap_nn.data.instance_cropping.bbox_crop_windows` (same aspect fit and
    ``min_size`` floor) for a box given as a center and a ``(w, h)`` size in
    keypoint coordinates -- what mmpose's ``TopdownAffine`` does with the
    half-body ``bbox_center`` / ``bbox_scale``.

    Args:
        center: ``(2,)`` box center (keypoint coordinates).
        size: ``(2,)`` box ``(width, height)``.
        crop_hw: Crop ``(height, width)``.
        aspect: ``"stretch"`` (one scale per axis) or anything else (one scale).
        min_size: Smallest window side in frame pixels, or ``None``.

    Returns:
        ``(window, scale)``: ``(4,)`` edge-coordinate window and ``(2,)`` scale.
    """
    ch, cw = crop_hw
    out_wh = np.array([cw, ch], np.float64)
    floor = max(float(min_size or 0.0), 1.0)
    padded = np.maximum(np.asarray(size, np.float64), 1e-6)
    if aspect == "stretch":
        sides = np.maximum(padded, floor)
    else:
        s = min((out_wh / padded).min(), min(ch, cw) / floor)
        sides = out_wh / s
    c = np.asarray(center, np.float64) + 0.5
    window = np.concatenate([c - sides / 2, c + sides / 2]).astype(np.float32)
    return window, (out_wh / sides).astype(np.float32)


@dataclass
class WarpAug:
    """Warp-path augmentation: geometry in the crop affine, photometry on the crop.

    Geometry (:meth:`sample`): rotation and scale act about the crop center;
    translation shifts the window by ``translate_*`` times the padded box's width /
    height (mmpose's ``RandomBBoxTransform`` shift), not the crop's; ``flip_p``
    mirrors the crop and swaps left/right nodes through ``flip_idx``. With
    ``affine_sampling="uniform"`` (default) the draws are uniform, ``scale > 1``
    zooms in and the shift is applied after rotation / scale, as in the stock path.
    With ``"mmpose"`` they follow ``RandomBBoxTransform``: truncated-normal draws
    (``[-1, 1]`` sigma) around the middle of each range, ``scale_*`` is the *box*
    scale (content scale = 1 / box scale) and the shift moves the box before it is
    rotated and scaled, so an mmpose config's numbers can be used as they are.

    Half-body (:meth:`half_body_window`, mmpose ``RandomHalfBody``): with
    ``half_body_p``, an instance with at least ``half_body_min_total`` visible
    nodes is cropped to its upper or lower body (upper preferred with
    ``half_body_upper_prob``; each half needs ``half_body_min_upper`` /
    ``half_body_min_lower`` visible nodes): the box is centered on the mean of the
    chosen nodes, ``half_body_padding`` times their extent, fit to the crop aspect.
    It replaces the crop window, so it costs nothing extra (still one warp).

    Photometric (:meth:`intensity`, on the uint8 RGB crop, in this order):
    contrast / brightness (contrast pivots on 127.5, as in the stock path), HSV
    shift (mmdet ``YOLOXHSVRandomAug``), box blur (albumentations ``Blur``), median
    blur, Gaussian blur, uniform / Gaussian noise, coarse dropout (albumentations
    ``CoarseDropout``, fill 0) and random erase (random-colour box, as in the stock
    pipeline). Holes and erases leave the keypoint targets untouched (as mmpose /
    albumentations do): the model learns to infer occluded joints.
    """

    rotation: Tuple[float, float] = (0.0, 0.0)
    rotation_p: float = 0.0
    scale: Tuple[float, float] = (1.0, 1.0)
    scale_p: float = 0.0
    translate: Tuple[float, float] = (0.0, 0.0)
    translate_p: float = 0.0
    flip_p: float = 0.0
    affine_sampling: str = "uniform"
    # Half-body.
    half_body_p: float = 0.0
    half_body_min_total: int = 9
    half_body_min_upper: int = 2
    half_body_min_lower: int = 3
    half_body_padding: float = 1.5
    half_body_upper_prob: float = 0.7
    half_body_lower_nodes: Optional[List[str]] = None
    # Photometric.
    contrast: Tuple[float, float] = (1.0, 1.0)
    contrast_p: float = 0.0
    brightness: Tuple[float, float] = (1.0, 1.0)
    brightness_p: float = 0.0
    hsv_delta: Tuple[float, float, float] = (5.0, 30.0, 30.0)
    hsv_p: float = 0.0
    blur_kernel: Tuple[int, int] = (3, 7)
    blur_p: float = 0.0
    median_blur_kernel: Tuple[int, int] = (3, 7)
    median_blur_p: float = 0.0
    gaussian_blur_sigma: Tuple[float, float] = (0.1, 2.0)
    gaussian_blur_p: float = 0.0
    uniform_noise: Tuple[float, float] = (0.0, 0.04)  # 0-1 scale
    uniform_noise_p: float = 0.0
    gaussian_noise: Tuple[float, float] = (0.0, 0.0)  # mean, std (0-1 scale)
    gaussian_noise_p: float = 0.0
    coarse_dropout_holes: Tuple[int, int] = (1, 1)
    coarse_dropout_size: Tuple[float, float] = (0.2, 0.4)  # fraction of crop h / w
    coarse_dropout_p: float = 0.0
    erase_scale: Tuple[float, float] = (0.0001, 0.01)
    erase_ratio: Tuple[float, float] = (1.0, 1.0)
    erase_p: float = 0.0
    # Synthetic thin-curve visual confounder & smooth distal-region bend warp.
    distractor_curve_p: float = 0.0
    distractor_curve_width: Tuple[int, int] = (2, 5)
    curled_chain_warp_p: float = 0.0
    curled_chain_warp_amp: float = 0.14
    # Experimental appearance ops (gray, channel shuffle/gain, gamma, invert, ...).
    extra: ExtraPhotometric = field(default_factory=ExtraPhotometric)
    # Bound to the model's nodes by :meth:`bind_nodes`.
    upper_idx: Optional[np.ndarray] = field(default=None, repr=False)
    lower_idx: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_configs(cls, geometric, intensity) -> "WarpAug":
        """From the ``augmentation_config.geometric`` / ``.intensity`` sections.

        Raises:
            ValueError: On ``mixup_p > 0`` (not implemented; it is not silently
                ignored) or an unknown ``affine_sampling``.
        """
        a = cls()
        if geometric is not None:
            g = dict(geometric)
            affine_p = float(g.get("affine_p", 0.0) or 0.0)

            def p(key):
                v = g.get(key)
                return affine_p if v is None else float(v)

            def f(key, default):
                v = g.get(key)
                return default if v is None else v

            a.rotation = (
                float(f("rotation_min", 0.0)),
                float(f("rotation_max", 0.0)),
            )
            a.rotation_p = p("rotation_p")
            a.scale = (float(f("scale_min", 1.0)), float(f("scale_max", 1.0)))
            a.scale_p = p("scale_p")
            a.translate = (
                float(f("translate_width", 0.0)),
                float(f("translate_height", 0.0)),
            )
            a.translate_p = p("translate_p")
            a.flip_p = float(f("flip_p", 0.0))
            a.affine_sampling = str(f("affine_sampling", "uniform"))
            if a.affine_sampling not in AFFINE_SAMPLINGS:
                raise ValueError(
                    f"affine_sampling must be one of {AFFINE_SAMPLINGS}, got "
                    f"{a.affine_sampling!r}."
                )
            a.half_body_p = float(f("half_body_p", 0.0))
            a.half_body_min_total = int(f("half_body_min_total_keypoints", 9))
            a.half_body_min_upper = int(f("half_body_min_upper_keypoints", 2))
            a.half_body_min_lower = int(f("half_body_min_lower_keypoints", 3))
            a.half_body_padding = float(f("half_body_padding", 1.5))
            a.half_body_upper_prob = float(f("half_body_upper_prob", 0.7))
            lower = g.get("half_body_lower_nodes")
            a.half_body_lower_nodes = list(lower) if lower else None
            a.coarse_dropout_p = float(f("coarse_dropout_p", 0.0))
            a.coarse_dropout_holes = (
                int(f("coarse_dropout_min_holes", 1)),
                int(f("coarse_dropout_max_holes", 1)),
            )
            a.coarse_dropout_size = (
                float(f("coarse_dropout_min_size", 0.2)),
                float(f("coarse_dropout_max_size", 0.4)),
            )
            a.erase_p = float(f("erase_p", 0.0))
            a.erase_scale = (
                float(f("erase_scale_min", 0.0001)),
                float(f("erase_scale_max", 0.01)),
            )
            a.erase_ratio = (
                float(f("erase_ratio_min", 1.0)),
                float(f("erase_ratio_max", 1.0)),
            )
            a.distractor_curve_p = float(f("distractor_curve_p", 0.0))
            a.distractor_curve_width = (
                int(f("distractor_curve_width_min", 2)),
                int(f("distractor_curve_width_max", 5)),
            )
            a.curled_chain_warp_p = float(f("curled_chain_warp_p", 0.0))
            a.curled_chain_warp_amp = float(f("curled_chain_warp_amp", 0.14))
            if float(f("mixup_p", 0.0)) > 0:
                raise ValueError(
                    "crop_pipeline='warp' does not implement mixup (mixup_p > 0). "
                    "Neither ViTPose nor RTMPose uses it; set mixup_p: 0."
                )
        if intensity is not None:
            i = dict(intensity)

            def fi(key, default):
                v = i.get(key)
                return default if v is None else v

            a.contrast = (
                float(fi("contrast_min", 1.0)),
                float(fi("contrast_max", 1.0)),
            )
            a.contrast_p = float(fi("contrast_p", 0.0))
            a.brightness = (
                float(fi("brightness_min", 1.0)),
                float(fi("brightness_max", 1.0)),
            )
            a.brightness_p = float(fi("brightness_p", 0.0))
            a.hsv_p = float(fi("hsv_p", 0.0))
            a.hsv_delta = (
                float(fi("hsv_hue_delta", 5.0)),
                float(fi("hsv_saturation_delta", 30.0)),
                float(fi("hsv_value_delta", 30.0)),
            )
            a.blur_p = float(fi("blur_p", 0.0))
            a.blur_kernel = (
                int(fi("blur_kernel_min", 3)),
                int(fi("blur_kernel_max", 7)),
            )
            a.median_blur_p = float(fi("median_blur_p", 0.0))
            a.median_blur_kernel = (
                int(fi("median_blur_kernel_min", 3)),
                int(fi("median_blur_kernel_max", 7)),
            )
            a.gaussian_blur_p = float(fi("gaussian_blur_p", 0.0))
            a.gaussian_blur_sigma = (
                float(fi("gaussian_blur_sigma_min", 0.1)),
                float(fi("gaussian_blur_sigma_max", 2.0)),
            )
            a.uniform_noise_p = float(fi("uniform_noise_p", 0.0))
            a.uniform_noise = (
                float(fi("uniform_noise_min", 0.0)),
                float(fi("uniform_noise_max", 0.04)),
            )
            a.gaussian_noise = (
                float(fi("gaussian_noise_mean", 0.0)),
                float(fi("gaussian_noise_std", 0.0)),
            )
            a.gaussian_noise_p = float(fi("gaussian_noise_p", 0.0))
            a.extra = ExtraPhotometric.from_intensity(i)
        return a

    def bind_nodes(self, node_names: Sequence[str]) -> "WarpAug":
        """Resolve the half-body upper / lower node indices on the model's nodes."""
        if self.half_body_lower_nodes:
            lower_set = set(self.half_body_lower_nodes)
            lower = [n in lower_set for n in node_names]
        else:
            lower = [
                any(k in n.lower() for k in LOWER_BODY_KEYWORDS) for n in node_names
            ]
        lower = np.asarray(lower, bool)
        self.lower_idx = np.flatnonzero(lower)
        self.upper_idx = np.flatnonzero(~lower)
        if self.half_body_p > 0 and (
            not len(self.lower_idx) or not len(self.upper_idx)
        ):
            logger.warning(
                "half_body_p > 0 but the nodes do not split into an upper and a lower "
                f"body (lower: {[node_names[j] for j in self.lower_idx]}); set "
                "half_body_lower_nodes."
            )
        return self

    def _draw(self, rng: np.random.Generator, lo: float, hi: float) -> float:
        if self.affine_sampling == "mmpose":
            return (lo + hi) / 2.0 + _truncnorm(rng) * (hi - lo) / 2.0
        return float(rng.uniform(lo, hi))

    def sample(
        self,
        rng: np.random.Generator,
        crop_h: int,
        crop_w: int,
        box_wh: Optional[Sequence[float]] = None,
        flip_axis: str = "x",
        rotation_override: Optional[Tuple[float, float]] = None,
    ):
        """Return ``(A, flipped)``: a 3x3 crop -> crop affine and the flip flag.

        Args:
            rng: The worker's generator.
            crop_h: Crop height.
            crop_w: Crop width.
            box_wh: The padded box's ``(width, height)`` in crop pixels, the unit of
                the translation; ``None`` uses the crop size.
            flip_axis: ``"x"`` mirrors left-right; ``"y"`` mirrors top-bottom
                (the left-right mirror of an oriented crop whose front points
                along ``+x``).
            rotation_override: ``(min_deg, max_deg)`` used instead of
                ``rotation`` (oriented-crop fallbacks rotate a full circle).
        """
        cx, cy = (crop_w - 1) / 2.0, (crop_h - 1) / 2.0
        theta, s, tx, ty = 0.0, 1.0, 0.0, 0.0
        mm = self.affine_sampling == "mmpose"
        rot_range = self.rotation if rotation_override is None else rotation_override
        if self.rotation_p > 0 and rng.random() < self.rotation_p:
            theta = math.radians(self._draw(rng, *rot_range))
        if self.scale_p > 0 and rng.random() < self.scale_p:
            s = self._draw(rng, *self.scale)
            if mm:  # mmpose scales the box: content scale is its inverse.
                s = 1.0 / max(s, 1e-6)
        if self.translate_p > 0 and rng.random() < self.translate_p:
            bw, bh = (crop_w, crop_h) if box_wh is None else box_wh
            tx = self._draw(rng, -1.0, 1.0) * self.translate[0] * float(bw)
            ty = self._draw(rng, -1.0, 1.0) * self.translate[1] * float(bh)
        c, si = math.cos(theta) * s, math.sin(theta) * s
        rs = np.array([[c, -si, 0.0], [si, c, 0.0], [0.0, 0.0, 1.0]])
        if mm:
            # The box center moves first; the crop is then cut around it.
            A = _translate(cx, cy) @ rs @ _translate(-cx - tx, -cy - ty)
        else:
            A = _translate(cx + tx, cy + ty) @ rs @ _translate(-cx, -cy)
        flipped = self.flip_p > 0 and rng.random() < self.flip_p
        if flipped:
            if flip_axis == "y":
                A = (
                    np.array([[1.0, 0.0, 0.0], [0.0, -1.0, crop_h - 1.0], [0, 0, 1.0]])
                    @ A
                )
            else:
                A = (
                    np.array([[-1.0, 0.0, crop_w - 1.0], [0.0, 1.0, 0.0], [0, 0, 1.0]])
                    @ A
                )
        return A, flipped

    def half_body_nodes(
        self, rng: np.random.Generator, visible: np.ndarray
    ) -> Optional[np.ndarray]:
        """Select half-body nodes (mmpose ``RandomHalfBody``); None = no half-body."""
        if self.half_body_p <= 0 or self.upper_idx is None:
            return None
        if visible.sum() < self.half_body_min_total:
            return None
        if rng.random() > self.half_body_p:
            return None
        up = self.upper_idx[visible[self.upper_idx]]
        lo = self.lower_idx[visible[self.lower_idx]]
        prefer_upper = rng.random() < self.half_body_upper_prob
        ok_up = len(up) >= self.half_body_min_upper
        ok_lo = len(lo) >= self.half_body_min_lower
        if not ok_up and not ok_lo:
            return None
        if not ok_lo:
            return up
        if not ok_up:
            return lo
        return up if prefer_upper else lo

    def half_body_window(
        self,
        rng: np.random.Generator,
        kpts: np.ndarray,
        visible: np.ndarray,
        crop_hw: Tuple[int, int],
        aspect: str = "square",
        min_size: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The half-body window of an instance, or None (no half-body).

        Returns:
            ``(window, scale, box_wh)``: the window and scale as
            :func:`center_size_window` returns them, and the half-body box size in
            crop pixels (the unit of the shift).
        """
        idx = self.half_body_nodes(rng, visible)
        if idx is None:
            return None
        pts = kpts[idx].astype(np.float64)
        size = (pts.max(0) - pts.min(0)) * self.half_body_padding
        window, scale = center_size_window(pts.mean(0), size, crop_hw, aspect, min_size)
        return window, scale, (np.maximum(size, 1e-6) * scale).astype(np.float32)

    def intensity(
        self,
        crop: np.ndarray,
        rng: np.random.Generator,
        teacher: Optional[np.ndarray] = None,
        teacher_rng: Optional[np.random.Generator] = None,
    ):
        """Photometric ops on a uint8 ``(H, W, C)`` RGB (or gray) crop.

        Args:
            crop: The crop.
            rng: The worker's generator. Every draw that decides an op comes from
                it.
            teacher: Optional second crop of the same window at another resolution
                (the distillation teacher's, see
                :class:`WarpCenteredInstanceDataset` ``teacher_crop_size``). It gets
                the same draws, with the spatial ones mapped to its pixel grid: blur
                kernels and sigma scale with the size ratio, and dropout holes and
                the erase box cover the same part of the window. Noise is drawn per
                pixel at its own resolution (same strength) from ``teacher_rng``,
                so ``crop`` and ``rng``'s stream are what they are without it.
            teacher_rng: Generator of the teacher's noise; ``None`` uses ``rng``.

        Returns:
            The augmented crop, or ``(crop, teacher)`` when ``teacher`` is given.
        """
        imgs = [crop] if teacher is None else [crop, teacher]
        gens = [rng] if teacher is None else [rng, teacher_rng or rng]
        H, W = crop.shape[:2]
        # (y, x) pixel-grid ratio of each image to `crop`.
        ratios = [(im.shape[0] / H, im.shape[1] / W) for im in imgs]
        alpha, beta = 1.0, 0.0
        if self.contrast_p > 0 and rng.random() < self.contrast_p:
            # About mid-grey, like the stock path (not the crop mean).
            c = rng.uniform(*self.contrast)
            alpha, beta = c, (1.0 - c) * 127.5
        if self.brightness_p > 0 and rng.random() < self.brightness_p:
            b = rng.uniform(*self.brightness)
            alpha, beta = alpha * b, beta * b
        if alpha != 1.0 or beta != 0.0:
            # A clipped lookup table (cv2.convertScaleAbs would fold values below
            # 0 back up through abs()).
            lut = np.clip(np.arange(256, dtype=np.float32) * alpha + beta, 0, 255)
            lut = np.rint(lut).astype(np.uint8)
            imgs = [cv2.LUT(im, lut) for im in imgs]
        imgs = [_hwc(im) for im in imgs]
        if self.hsv_p > 0 and imgs[0].shape[-1] == 3 and rng.random() < self.hsv_p:
            lut = self._hsv_lut(rng)
            if lut is not None:
                imgs = [_apply_hsv_lut(im, lut) for im in imgs]
        if self.extra.active:
            imgs = [_hwc(im) for im in self.extra.color(imgs, rng)]
            tone = self.extra.tone_lut(rng)
            if tone is not None:
                imgs = [_hwc(cv2.LUT(im, tone)) for im in imgs]
        if self.blur_p > 0 and rng.random() < self.blur_p:
            k = _odd_kernel(rng, *self.blur_kernel)
            imgs = [
                cv2.blur(im, (_scaled_odd_kernel(k, rx), _scaled_odd_kernel(k, ry)))
                for im, (ry, rx) in zip(imgs, ratios)
            ]
        if self.median_blur_p > 0 and rng.random() < self.median_blur_p:
            k = _odd_kernel(rng, *self.median_blur_kernel)
            imgs = [
                cv2.medianBlur(
                    np.ascontiguousarray(im),
                    max(3, _scaled_odd_kernel(k, (ry + rx) / 2.0)),
                )
                for im, (ry, rx) in zip(imgs, ratios)
            ]
        if self.gaussian_blur_p > 0 and rng.random() < self.gaussian_blur_p:
            sigma = rng.uniform(*self.gaussian_blur_sigma)
            imgs = [
                cv2.GaussianBlur(im, (0, 0), sigma * rx, sigmaY=sigma * ry)
                for im, (ry, rx) in zip(imgs, ratios)
            ]
        imgs = [_hwc(im) for im in imgs]
        if self.uniform_noise_p > 0 and rng.random() < self.uniform_noise_p:
            lo, hi = int(self.uniform_noise[0] * 255), int(self.uniform_noise[1] * 255)
            out = []
            for im, g in zip(imgs, gens):
                noise = g.integers(lo, hi + 1, im.shape, dtype=np.int16)
                out.append(
                    np.clip(im.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                )
            imgs = out
        if self.gaussian_noise_p > 0 and rng.random() < self.gaussian_noise_p:
            m, sd = self.gaussian_noise
            out = []
            for im, g in zip(imgs, gens):
                noise = g.standard_normal(im.shape, dtype=np.float32)
                noise = noise * np.float32(sd * 255.0) + np.float32(m * 255.0)
                out.append(np.clip(im + noise, 0, 255).astype(np.uint8))
            imgs = out
        if self.extra.active:
            imgs = [_hwc(im) for im in self.extra.degrade(imgs, rng)]
        if self.coarse_dropout_p > 0 and rng.random() < self.coarse_dropout_p:
            rects = self._dropout_rects(H, W, rng)
            imgs = [_fill_rects(im, rects, r, 0) for im, r in zip(imgs, ratios)]
        if self.erase_p > 0 and rng.random() < self.erase_p:
            erase = self._erase_rect(H, W, imgs[0].shape[-1], rng)
            if erase is not None:
                rect, colour = erase
                imgs = [
                    _fill_rects(im, [rect], r, colour) for im, r in zip(imgs, ratios)
                ]
        if self.distractor_curve_p > 0 and rng.random() < self.distractor_curve_p:
            curve_spec = self._sample_distractor_curve(H, W, imgs[0].shape[-1], rng)
            imgs = [
                _draw_distractor_curve(im, curve_spec, r) for im, r in zip(imgs, ratios)
            ]
        return imgs[0] if teacher is None else (imgs[0], imgs[1])

    def _hsv_lut(self, rng: np.random.Generator) -> Optional[np.ndarray]:
        # mmdet YOLOXHSVRandomAug: gains in [-delta, delta], each of h/s/v kept with
        # p=0.5, truncated to int; hue wraps mod 180 (OpenCV 8-bit hue), s/v clip.
        # Done as one 3-channel LUT on the HSV image (None: all gains are 0).
        gains = rng.uniform(-1, 1, 3) * np.asarray(self.hsv_delta)
        gains = (gains * rng.integers(0, 2, 3)).astype(np.int16)
        if not gains.any():
            return None
        x = np.arange(256, dtype=np.int16)
        return np.stack(
            [
                (x + gains[0]) % 180,
                np.clip(x + gains[1], 0, 255),
                np.clip(x + gains[2], 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)[:, None, :]

    def _dropout_rects(
        self, H: int, W: int, rng: np.random.Generator
    ) -> List[Tuple[int, int, int, int]]:
        # albumentations CoarseDropout with fractional sizes: integer hole sides in
        # [min * side, max * side], uniformly placed. Holes are (y, x, h, w).
        lo, hi = self.coarse_dropout_size
        n_holes = int(
            rng.integers(self.coarse_dropout_holes[0], self.coarse_dropout_holes[1] + 1)
        )
        rects = []
        for _ in range(n_holes):
            h = int(rng.integers(int(lo * H), int(hi * H) + 1))
            w = int(rng.integers(int(lo * W), int(hi * W) + 1))
            y = int(rng.integers(0, max(H - h, 0) + 1))
            x = int(rng.integers(0, max(W - w, 0) + 1))
            rects.append((y, x, h, w))
        return rects

    def _erase_rect(self, H: int, W: int, C: int, rng: np.random.Generator):
        # Stock `_apply_random_erase`: area fraction + aspect ratio, random colour.
        # Returns ((y, x, h, w), colour), or None when the box does not fit.
        area = rng.uniform(*self.erase_scale) * H * W
        ratio = rng.uniform(*self.erase_ratio)
        eh, ew = int(math.sqrt(area * ratio)), int(math.sqrt(area / ratio))
        if eh >= H or ew >= W or eh < 1 or ew < 1:
            return None
        y, x = int(rng.integers(0, H - eh)), int(rng.integers(0, W - ew))
        return (y, x, eh, ew), rng.integers(0, 256, C, dtype=np.uint8)

    def _sample_distractor_curve(
        self, H: int, W: int, C: int, rng: np.random.Generator
    ):
        """Sample a smooth cubic Bezier curve visual confounder in crop space."""
        p0 = np.array([rng.uniform(0.0, W), rng.uniform(0.0, H)], dtype=np.float32)
        p3 = np.array([rng.uniform(0.0, W), rng.uniform(0.0, H)], dtype=np.float32)
        p1 = np.array(
            [rng.uniform(-0.2 * W, 1.2 * W), rng.uniform(-0.2 * H, 1.2 * H)],
            dtype=np.float32,
        )
        p2 = np.array(
            [rng.uniform(-0.2 * W, 1.2 * W), rng.uniform(-0.2 * H, 1.2 * H)],
            dtype=np.float32,
        )
        t = np.linspace(0.0, 1.0, 24, dtype=np.float32)[:, None]
        u = 1.0 - t
        pts = (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3
        lo_w = max(1, min(self.distractor_curve_width))
        hi_w = max(lo_w, max(self.distractor_curve_width))
        thickness = int(rng.integers(lo_w, hi_w + 1))
        val = int(rng.integers(180, 255))
        if C == 1:
            color = (val,)
        else:
            jitter = rng.integers(-15, 16, size=3)
            color = tuple(int(np.clip(val + j, 150, 255)) for j in jitter)
        alpha = float(rng.uniform(0.65, 0.98))
        return pts, thickness, color, alpha


def _draw_distractor_curve(
    img: np.ndarray,
    curve_spec,
    ratio: Tuple[float, float],
) -> np.ndarray:
    """Draw a smooth anti-aliased synthetic distractor curve on ``img``."""
    pts, thickness, color, alpha = curve_spec
    ry, rx = ratio
    scaled = np.stack([pts[:, 0] * rx, pts[:, 1] * ry], axis=-1)
    poly = np.rint(scaled).astype(np.int32).reshape(-1, 1, 2)
    thick = max(1, int(round(thickness * 0.5 * (rx + ry))))
    out = img.copy()
    if out.ndim == 3 and out.shape[-1] == 1:
        canvas = out[:, :, 0].copy()
        cv2.polylines(
            canvas,
            [poly],
            isClosed=False,
            color=color[0],
            thickness=thick,
            lineType=cv2.LINE_AA,
        )
        blended = np.clip(
            alpha * canvas.astype(np.float32)
            + (1.0 - alpha) * out[:, :, 0].astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        out[:, :, 0] = blended
        return out
    overlay = out.copy()
    cv2.polylines(
        overlay,
        [poly],
        isClosed=False,
        color=color,
        thickness=thick,
        lineType=cv2.LINE_AA,
    )
    return cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0.0)


def _apply_distal_bend_warp(
    crop: np.ndarray,
    kpts: np.ndarray,
    rng: np.random.Generator,
    amp_frac: float,
    is_portrait: bool,
) -> Tuple[np.ndarray, np.ndarray, Tuple[bool, float, float, float, float]]:
    """Apply an exact invertible smooth C1 bend to the distal crop half.

    Applies the exact inverse displacement via ``cv2.remap`` to image pixels
    and the analytic forward displacement to all finite keypoints so image and
    keypoint coordinates stay exactly aligned.
    """
    H, W = crop.shape[:2]
    amp_px = float(
        rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.0) * float(amp_frac)
    ) * float(W if is_portrait else H)
    freq = float(rng.uniform(0.65, 1.35))
    phase = float(rng.uniform(0.0, 0.6))
    anchor = float(rng.uniform(0.45, 0.60)) * float(H if is_portrait else W)

    k_out = kpts.copy()
    fin = np.isfinite(k_out).all(axis=-1)
    if is_portrait:
        ys = np.arange(H, dtype=np.float32)
        t = np.clip((ys - anchor) / max(H - 1.0 - anchor, 1.0), 0.0, 1.0)
        dx = (amp_px * (t * t) * np.sin(freq * np.pi * t + phase)).astype(np.float32)
        xs = np.arange(W, dtype=np.float32)
        map_x = (xs[None, :] - dx[:, None]).astype(np.float32)
        map_y = np.broadcast_to(ys[:, None], (H, W)).astype(np.float32)
        warped = cv2.remap(
            crop,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if warped.ndim == 2:
            warped = warped[:, :, None]
        if fin.any():
            tk = np.clip(
                (k_out[fin, 1] - anchor) / max(H - 1.0 - anchor, 1.0), 0.0, 1.0
            )
            k_out[fin, 0] += (
                amp_px * (tk * tk) * np.sin(freq * np.pi * tk + phase)
            ).astype(np.float32)
    else:
        xs = np.arange(W, dtype=np.float32)
        t = np.clip((anchor - xs) / max(anchor, 1.0), 0.0, 1.0)
        dy = (amp_px * (t * t) * np.sin(freq * np.pi * t + phase)).astype(np.float32)
        ys = np.arange(H, dtype=np.float32)
        map_x = np.broadcast_to(xs[None, :], (H, W)).astype(np.float32)
        map_y = (ys[:, None] - dy[None, :]).astype(np.float32)
        warped = cv2.remap(
            crop,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if warped.ndim == 2:
            warped = warped[:, :, None]
        if fin.any():
            tk = np.clip((anchor - k_out[fin, 0]) / max(anchor, 1.0), 0.0, 1.0)
            k_out[fin, 1] += (
                amp_px * (tk * tk) * np.sin(freq * np.pi * tk + phase)
            ).astype(np.float32)

    return warped, k_out, (is_portrait, anchor, amp_px, freq, phase)


def _forward_distal_bend_points(
    pts: np.ndarray,
    params: Tuple[bool, float, float, float, float],
    hw: Tuple[int, int],
) -> np.ndarray:
    """Apply the exact forward distal bend warp to arbitrary ``(..., 2)`` points."""
    is_portrait, anchor, amp_px, freq, phase = params
    H, W = hw
    out = pts.copy()
    fin = np.isfinite(out).all(axis=-1)
    if not fin.any():
        return out
    if is_portrait:
        tk = np.clip((out[..., 1][fin] - anchor) / max(H - 1.0 - anchor, 1.0), 0.0, 1.0)
        out[..., 0][fin] += (
            amp_px * (tk * tk) * np.sin(freq * np.pi * tk + phase)
        ).astype(np.float32)
    else:
        tk = np.clip((anchor - out[..., 0][fin]) / max(anchor, 1.0), 0.0, 1.0)
        out[..., 1][fin] += (
            amp_px * (tk * tk) * np.sin(freq * np.pi * tk + phase)
        ).astype(np.float32)
    return out


def _prompt_heading_inv_idx(
    prompt_spec: Optional[PromptSpec],
    prompt_flip_idx: Optional[np.ndarray],
    oriented_crop: Optional[OrientedCropSpec],
) -> Optional[np.ndarray]:
    """Derive a 180-degree heading-inversion permutation over prompt nodes.

    Combines bilateral symmetry swaps (``prompt_flip_idx``) with swapping the
    unique non-symmetric anterior and posterior prompt nodes identified from
    ``oriented_crop``. Returns ``None`` when no non-trivial inversion exists.
    """
    if prompt_spec is None or prompt_flip_idx is None or oriented_crop is None:
        return None
    inv = [int(x) for x in prompt_flip_idx]
    front_names = {
        oriented_crop.nodes[idx] for grp in oriented_crop.front_groups for idx in grp
    }
    back_names = {oriented_crop.nodes[idx] for idx in oriented_crop.back_nodes}

    def _matches(alts: Sequence[Any], target_set: set) -> bool:
        for ref in alts:
            if ref in target_set:
                return True
            if (
                isinstance(ref, str)
                and "/" in ref
                and ref.split("/", 1)[1] in target_set
            ):
                return True
        return False

    front_pos = [
        j
        for j, alts in enumerate(prompt_spec.nodes)
        if inv[j] == j
        and _matches(alts, front_names)
        and not _matches(alts, back_names)
    ]
    back_pos = [
        j
        for j, alts in enumerate(prompt_spec.nodes)
        if inv[j] == j
        and _matches(alts, back_names)
        and not _matches(alts, front_names)
    ]
    if len(front_pos) == 1 and len(back_pos) == 1:
        f_i, b_i = front_pos[0], back_pos[0]
        inv[f_i], inv[b_i] = b_i, f_i
    if inv == list(range(len(inv))):
        return None
    return np.asarray(inv, dtype=np.int64)


def _hwc(img: np.ndarray) -> np.ndarray:
    """``(H, W, C)``: cv2 drops the channel axis of single-channel images."""
    return img[:, :, None] if img.ndim == 2 else img


def _apply_hsv_lut(crop: np.ndarray, lut: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    return cv2.cvtColor(cv2.LUT(hsv, lut), cv2.COLOR_HSV2RGB)


def _scaled_odd_kernel(k: int, r: float) -> int:
    """The odd kernel size nearest ``k * r`` (``k`` itself at ``r == 1``).

    A ``k``-pixel kernel of a crop, on a crop of the same window ``r`` x as fine.
    """
    if r == 1.0:
        return int(k)
    return max(1, 2 * int(round((k * r - 1.0) / 2.0)) + 1)


def _fill_rects(
    img: np.ndarray,
    rects: Sequence[Tuple[int, int, int, int]],
    ratio: Tuple[float, float],
    value,
) -> np.ndarray:
    """A copy of ``img`` with ``(y, x, h, w)`` boxes filled with ``value``.

    Boxes are in the pixels of a crop of the same window ``ratio`` (y, x) x
    coarser than ``img``. A box covers pixel edges ``y .. y + h``; on ``img``'s grid that is
    ``y * ry .. (y + h) * ry``, rounded to whole pixels, so boxes of crops of one
    window at two resolutions cover the same part of the window.
    """
    ry, rx = ratio
    img = img.copy()
    for y, x, h, w in rects:
        y0, x0 = int(round(y * ry)), int(round(x * rx))
        y1, x1 = int(round((y + h) * ry)), int(round((x + w) * rx))
        img[y0:y1, x0:x1] = value
    return img


def flip_index(
    skeleton_symmetries: Sequence[Tuple[str, str]], node_names: Sequence[str]
):
    """Node permutation that swaps symmetric (left/right) nodes after a flip."""
    idx = np.arange(len(node_names))
    pos = {n: i for i, n in enumerate(node_names)}
    for a, b in skeleton_symmetries:
        if a in pos and b in pos:
            idx[pos[a]], idx[pos[b]] = pos[b], pos[a]
    return idx


def skeleton_symmetry_names(labels_list: Sequence[sio.Labels]) -> List[Tuple[str, str]]:
    """Union of the (name, name) symmetry pairs of every file's skeleton."""
    pairs = set()
    for labels in labels_list:
        for sk in labels.skeletons:
            for sym in sk.symmetries:
                a, b = (n.name for n in sym.nodes)
                pairs.add(tuple(sorted((a, b))))
    return sorted(pairs)


def merged_skeleton(
    labels_list: Sequence[sio.Labels], node_names: Sequence[str]
) -> sio.Skeleton:
    """A skeleton on ``node_names`` with the edges and symmetries of every file."""
    edges, syms = [], set()
    for labels in labels_list:
        for sk in labels.skeletons:
            for e in sk.edges:
                pair = (e.source.name, e.destination.name)
                seen = {tuple(sorted(x)) for x in edges}
                if (
                    all(n in node_names for n in pair)
                    and tuple(sorted(pair)) not in seen
                ):
                    edges.append(pair)
    for a, b in skeleton_symmetry_names(labels_list):
        if a in node_names and b in node_names:
            syms.add((a, b))
    name = "+".join(
        n
        for n in dict.fromkeys(sk.name for lb in labels_list for sk in lb.skeletons)
        if n
    )
    return sio.Skeleton(
        nodes=list(node_names), edges=edges, symmetries=sorted(syms), name=name
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class WarpCenteredInstanceDataset(Dataset):
    """Box-scaled centered-instance crops cut by one affine warp from the frame.

    Args:
        labels: Training labels (any mix of skeletons; nodes matched by name).
        crop_size: Model input, an int (square) or ``(height, width)``.
        confmap_head_config: The ``centered_instance.confmaps`` head config
            (``part_names``, ``sigma``, ``output_stride``).
        max_stride: The backbone's max stride; ``crop_size`` must be divisible by it.
        bbox_crop: Window rule (:class:`BBoxCropSpec`); default square, padding 0.1.
        geometric_aug / intensity_aug: The usual augmentation config sections.
        apply_aug: Augment (training) or not (validation: exact inference crops).
        gpu_confmaps: Skip rendering confidence maps in the worker; the
            LightningModule renders them on the GPU from ``instance``.
        bbox_categories: Only linked user boxes of these categories are crop boxes.
        instance_filter: Train-time :class:`InstanceFilter`.
        ensure_rgb / ensure_grayscale: As in the other datasets.
        user_instances_only: Train on user instances only.
        stage2_aug: Optional ``(geometric, intensity)`` sections of a second
            augmentation stage (e.g. RTMPose's weaker last epochs). The active
            stage is :attr:`aug_stage`, a shared-memory tensor that
            :class:`~sleap_nn.training.callbacks.AugmentationStageCallback` flips in
            the main process and persistent workers read per sample.
        return_flip: Add ``flipped`` / ``half_body`` / ``aug_stage`` flags to
            samples (debugging / visualization).
        return_geometry: Add the crop geometry (``crop_window``, ``crop_scale``,
            ``instance_bbox``, ...) validation needs; default: when not augmenting.
        base_seed: Augmentation seed (mixed with the rank and the worker's torch
            seed).
        unlabeled_points: ``data_config.unlabeled_points``: ``"absent"`` trains a
            point with no location in the crop as absent (all-zero map),
            ``"ignore"`` gives it zero loss weight (ViTPose's ``target_weight``).
        node_loss_mask: ``data_config.node_loss_mask``. With it on, samples carry
            ``node_weights`` whenever weights can differ from 1 (a model node some
            file lacks or does not label, or ``unlabeled_points="ignore"``); off,
            every node of every sample is trained.
        supervise_occluded: ``data_config.supervise_occluded`` (see
            :mod:`sleap_nn.data.node_weights`).
        crop_bbox_source: ``"gt"`` or ``"detector"`` (the predicted box linked to
            each instance; see :func:`build_instance_table`).
        crop_bbox_detector / crop_bbox_min_score / crop_bbox_fallback: Which
            predicted boxes count, and what an instance without one does.
        crop_bbox_jitter: Training only (``apply_aug``): standard deviation of the
            independent Gaussian shift of each box edge, as a fraction of the box's
            width / height, applied before the window rule.
        crop_bbox_jitter_tail / crop_bbox_jitter_tail_p: Training only: each edge
            draws its shift from ``N(0, crop_bbox_jitter_tail)`` with probability
            ``crop_bbox_jitter_tail_p``, else from ``N(0, crop_bbox_jitter)`` (a
            heavy-tailed mixture; ``tail_p=0`` draws exactly as without it).
        crop_bbox_jitter_min_cover: Training only: redraw a jittered box that keeps
            less than this share of the original box's area (up to 10 draws, then the
            core component alone); ``0`` never redraws.
        teacher_crop_size: Distillation (``trainer_config.distillation
            .teacher_crop_size``): also cut the SAME window at this size (an int or
            ``(height, width)``, same aspect ratio as ``crop_size``) and return it
            as ``teacher_image``. Same decode, same affine draw (box jitter,
            half-body, rotation, scale, shift, flip) composed with a rescale of
            the crop's pixel grid, and the same photometric draw
            (:meth:`WarpAug.intensity` with ``teacher``). ``None`` (default): no
            second crop, samples unchanged.
        emit_probpose: Experimental. Also return ``probpose_targets`` ``(3, K)``
            (per node: located inside the crop, visible inside the crop, located
            outside the crop) and ``probpose_mask`` ``(3, K)`` (per channel: the
            node weights, restricted to located points for channels 0 and 2, and
            zeroed for channel 1 on ``probpose_vis_ignore`` files) for a ProbPose
            head.
        crop_truncate_p: Experimental, training only. Probability of a
            border-truncating crop (:meth:`_truncated`): zoomed in by
            ``1 / U(crop_truncate_scale_min, crop_truncate_scale_max)`` and shifted
            by up to ``crop_truncate_shift`` x the crop size, kept only when 2+
            labelled points stay inside.
        crop_truncate_scale_min: Smallest crop scale. Default ``0.55``.
        crop_truncate_scale_max: Largest crop scale. Default ``0.85``.
        crop_truncate_shift: Largest shift, as a fraction of the crop size.
            Default ``0.25``.
        prompt_spec: Experimental. Spatial prompt channels
            (:class:`~sleap_nn.architectures.prompt_adapter.PromptSpec`): samples
            get ``prompt_kpts`` ``(P, 2)`` / ``prompt_vis`` ``(P,)`` in crop
            coordinates (augmented by ``prompt_aug`` in training) and, with
            neighbours, ``neighbor_prompt_kpts`` ``(M, P, 2)`` /
            ``neighbor_prompt_vis`` ``(M, P)``.
        prompt_aug: :class:`~sleap_nn.architectures.prompt_adapter.PromptAugConfig`.
        oriented_crop: Experimental. Cut oriented crops
            (:class:`~sleap_nn.data.oriented_crop.OrientedCropSpec`) instead of
            box windows: the crop is rotated by the instance's front-back axis
            (from its GT points, jittered and sometimes forced to the axis-aligned
            fallback in training), flips mirror across that axis, and validation
            samples carry ``crop_affine_inv`` ``(1, 2, 3)`` (crop -> frame).
        chirality_no_swap: Experimental. One flag per labels file: samples of a
            flagged file are exempt from the view-factored left/right swap of the
            training module. When set, every sample gets a ``chirality_no_swap``
            bool (its file's flag); ``None`` (default) adds no key.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        crop_size,
        confmap_head_config,
        max_stride: int = 1,
        bbox_crop: Optional[BBoxCropSpec] = None,
        geometric_aug=None,
        intensity_aug=None,
        apply_aug: bool = False,
        gpu_confmaps: bool = False,
        bbox_categories: Optional[Sequence[str]] = None,
        instance_filter: Optional[InstanceFilter] = None,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        user_instances_only: bool = True,
        stage2_aug=None,
        return_flip: bool = False,
        return_geometry: Optional[bool] = None,
        base_seed: int = 0,
        unlabeled_points: str = "absent",
        node_loss_mask: bool = True,
        supervise_occluded: bool = True,
        supervise_occluded_exclude_nodes: Optional[Sequence[str]] = None,
        crop_bbox_source: str = "gt",
        crop_bbox_detector: Optional[str] = None,
        crop_bbox_min_score: float = 0.0,
        crop_bbox_fallback: str = "gt",
        crop_bbox_jitter: float = 0.0,
        crop_bbox_jitter_tail: float = 0.0,
        crop_bbox_jitter_tail_p: float = 0.0,
        crop_bbox_jitter_min_cover: float = 0.0,
        teacher_crop_size=None,
        prompt_spec: Optional[PromptSpec] = None,
        prompt_aug: Optional[PromptAugConfig] = None,
        oriented_crop: Optional[OrientedCropSpec] = None,
        emit_probpose: bool = False,
        probpose_vis_ignore: Optional[Sequence[bool]] = None,
        crop_truncate_p: float = 0.0,
        crop_truncate_scale_min: float = 0.55,
        crop_truncate_scale_max: float = 0.85,
        crop_truncate_shift: float = 0.25,
        chirality_no_swap: Optional[Sequence[bool]] = None,
    ):
        """Initialize."""
        if cv2 is None:  # pragma: no cover
            raise ImportError("crop_pipeline='warp' needs opencv-python.")
        self.crop_h, self.crop_w = crop_hw(crop_size)
        if self.crop_h % max_stride or self.crop_w % max_stride:
            raise ValueError(
                f"crop_size {crop_size} must be divisible by max_stride {max_stride} "
                "for crop_pipeline='warp' (crops are not padded)."
            )
        self.teacher_hw = self.teacher_affine = None
        if teacher_crop_size is not None:
            th, tw = crop_hw(teacher_crop_size)
            ry, rx = th / self.crop_h, tw / self.crop_w
            if min(th, tw) <= 0 or abs(ry / rx - 1.0) > 0.01:
                raise ValueError(
                    f"teacher_crop_size {teacher_crop_size} must be a positive "
                    f"[height, width] with the aspect ratio of crop_size {crop_size} "
                    "(the teacher sees the same window at another resolution)."
                )
            self.teacher_hw = (th, tw)
            # Student crop -> teacher crop (keypoint coordinates: pixel centers at
            # integers), the same window on a grid (ry, rx) x as fine.
            self.teacher_affine = (
                _translate(-0.5, -0.5) @ np.diag([rx, ry, 1.0]) @ _translate(0.5, 0.5)
            )
        self.node_names = list(confmap_head_config.part_names)
        self.sigma = float(confmap_head_config.sigma)
        self.output_stride = int(confmap_head_config.output_stride)
        self.bbox_crop = bbox_crop or BBoxCropSpec()
        self.apply_aug = apply_aug
        self.augs = [
            (
                WarpAug.from_configs(geometric_aug, intensity_aug)
                if apply_aug
                else WarpAug()
            ).bind_nodes(self.node_names)
        ]
        if apply_aug and stage2_aug is not None:
            self.augs.append(
                WarpAug.from_configs(*stage2_aug).bind_nodes(self.node_names)
            )
        # Active augmentation stage, in shared memory so persistent (forked or
        # spawned) workers see the main process's switch (they never observe plain
        # attribute writes made after they started).
        self.aug_stage = torch.zeros((), dtype=torch.long).share_memory_()
        self.gpu_confmaps = gpu_confmaps
        self.ensure_rgb = ensure_rgb
        self.ensure_grayscale = ensure_grayscale
        self.return_flip = return_flip
        self.return_geometry = (
            (not apply_aug) if return_geometry is None else return_geometry
        )
        self.base_seed = base_seed
        # Per labels file: exempt from the view-factored left/right swap; samples
        # carry `chirality_no_swap` only when this is set.
        if chirality_no_swap is not None and len(chirality_no_swap) != len(labels):
            raise ValueError(
                f"chirality_no_swap has {len(chirality_no_swap)} entries for "
                f"{len(labels)} labels files."
            )
        self.chirality_no_swap = (
            None
            if chirality_no_swap is None
            else np.asarray([bool(x) for x in chirality_no_swap], dtype=bool)
        )
        # Global DDP rank, mixed into the augmentation seed (set by the loader
        # builder): every rank seeds torch identically, so without it all ranks
        # would draw the same augmentation stream.
        self.rank = 0
        if unlabeled_points not in UNLABELED_POINTS_MODES:
            raise ValueError(
                f"unlabeled_points must be one of {UNLABELED_POINTS_MODES}, got "
                f"{unlabeled_points!r}."
            )
        self.unlabeled_points = unlabeled_points
        self.flip_idx = flip_index(skeleton_symmetry_names(labels), self.node_names)
        if (
            any(a.flip_p > 0 for a in self.augs)
            and (self.flip_idx == np.arange(len(self.flip_idx))).all()
        ):
            logger.warning(
                "flip_p > 0 but no symmetric node pairs: flips swap nothing."
            )
        # Nodes given by index refer to the model's nodes.
        if prompt_spec is not None:
            prompt_spec = prompt_spec.bind(self.node_names)
        if oriented_crop is not None:
            oriented_crop = oriented_crop.bind(self.node_names)
        self.prompt_spec = prompt_spec
        self.prompt_aug = prompt_aug or PromptAugConfig()
        # Mirror partner of each prompt node (left/right swaps on flips).
        self.prompt_flip_idx = (
            prompt_spec.flip_idx(skeleton_symmetry_names(labels))
            if prompt_spec is not None
            else None
        )
        self.oriented_crop = oriented_crop
        self.prompt_heading_inv_idx = _prompt_heading_inv_idx(
            self.prompt_spec, self.prompt_flip_idx, self.oriented_crop
        )
        # Experimental: ProbPose targets per sample, and border-truncating crops.
        self.emit_probpose = bool(emit_probpose)
        if supervise_occluded_exclude_nodes and not node_loss_mask:
            raise ValueError(
                "data_config.supervise_occluded_exclude_nodes needs "
                "data_config.node_loss_mask: true (excluded points get zero loss "
                "through the per-node loss mask)."
            )
        if probpose_vis_ignore is not None and len(probpose_vis_ignore) != len(labels):
            raise ValueError(
                f"probpose_vis_ignore has {len(probpose_vis_ignore)} entries for "
                f"{len(labels)} labels files."
            )
        self.probpose_vis_ignore = (
            None
            if probpose_vis_ignore is None
            else np.asarray([bool(x) for x in probpose_vis_ignore], dtype=bool)
        )
        self.crop_truncate_p = float(crop_truncate_p) if apply_aug else 0.0
        self.crop_truncate_scale_min = float(crop_truncate_scale_min)
        self.crop_truncate_scale_max = float(crop_truncate_scale_max)
        self.crop_truncate_shift = float(crop_truncate_shift)
        self.table = build_instance_table(
            labels,
            self.node_names,
            bbox_source=self.bbox_crop.bbox_source,
            bbox_padding=self.bbox_crop.bbox_padding,
            bbox_categories=bbox_categories,
            instance_filter=instance_filter,
            user_instances_only=user_instances_only,
            supervise_occluded=supervise_occluded,
            supervise_occluded_exclude_nodes=supervise_occluded_exclude_nodes,
            emit_probpose=self.emit_probpose,
            crop_bbox_source=crop_bbox_source,
            crop_bbox_detector=crop_bbox_detector,
            crop_bbox_min_score=crop_bbox_min_score,
            crop_bbox_fallback=crop_bbox_fallback,
            prompt_nodes=prompt_spec.nodes if prompt_spec is not None else None,
            oriented_nodes=oriented_crop.nodes if oriented_crop is not None else None,
        )
        if crop_bbox_jitter < 0:
            raise ValueError(f"crop_bbox_jitter must be >= 0, got {crop_bbox_jitter}.")
        self.crop_bbox_jitter = float(crop_bbox_jitter) if apply_aug else 0.0
        if crop_bbox_jitter_tail < 0:
            raise ValueError(
                f"crop_bbox_jitter_tail must be >= 0, got {crop_bbox_jitter_tail}."
            )
        for nm, v in (
            ("crop_bbox_jitter_tail_p", crop_bbox_jitter_tail_p),
            ("crop_bbox_jitter_min_cover", crop_bbox_jitter_min_cover),
        ):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{nm} must be in [0, 1], got {v}.")
        self.crop_bbox_jitter_tail = float(crop_bbox_jitter_tail)
        self.crop_bbox_jitter_tail_p = (
            float(crop_bbox_jitter_tail_p) if apply_aug else 0.0
        )
        self.crop_bbox_jitter_min_cover = float(crop_bbox_jitter_min_cover)
        # Per-node weights ride along only when they can differ from 1, so a run on
        # fully labeled files with `unlabeled_points: absent` uses the plain loss.
        self.emit_node_weights = node_loss_mask and (
            unlabeled_points == "ignore" or bool((self.table.weight != 1).any())
        )
        # With ProbPose the table keeps the coordinates of points that are
        # located but get no localization loss (`supervise_occluded: false`,
        # `supervise_occluded_exclude_nodes`), for the in-crop / out-of-crop
        # targets; remember which they are before `node_loss_mask: false` resets
        # the weights, so they still give no Gaussian target.
        self._loc_off = (self.table.weight == 0) if self.emit_probpose else None
        if not node_loss_mask:
            # Train every node, as absent where a file has no location for it.
            self.table.weight = np.ones_like(self.table.weight)
        # Precompute the un-augmented windows (also what inference cuts).
        windows, scales, keep_half = bbox_crop_windows(
            torch.from_numpy(self.table.box),
            (self.crop_h, self.crop_w),
            self.bbox_crop.aspect,
            self.bbox_crop.padding,
            self.bbox_crop.min_size,
        )
        self.windows = windows.numpy()
        self.scales = scales.numpy()
        # The padded box in crop pixels: the unit of the translation augmentation.
        self.box_wh = (2.0 * keep_half).numpy()
        if self.bbox_crop.aspect == "letterbox":
            logger.warning("crop_pipeline='warp' does not letterbox; using 'square'.")
        #: Number of training files (``labels_idx`` groups, filtered or not).
        self.num_files = len(labels)
        # Only kept when some frame is not a plain image file.
        self.labels_list = labels if (self.table.path_id < 0).any() else None
        self._rng = self._teacher_rng = None
        self._pid = None
        self._lru_pid = None
        self._open_video_lru: "OrderedDict[int, Any]" = OrderedDict()
        self._max_open_videos: int = 64
        self._lru_evict_warned = False
        f = self.table.filtered
        logger.info(
            f"Warp dataset: {len(self.table)} instances from {len(labels)} file(s) "
            f"(per file {np.bincount(self.table.labels_idx).tolist()}); dropped "
            f"{f['no_visible_node']} without a visible node, {f['few_labeled_nodes']} "
            f"with too few labeled nodes, {f['small_box']} with small boxes."
        )
        if "detector" in self.table.box_sources:
            logger.info(
                f"Warp dataset crop boxes: {self.table.box_sources['detector']} from "
                f"the detector, {self.table.box_sources['gt']} from the GT "
                f"(fallback); dropped {f.get('no_detector_box', 0)} without a "
                "detector box."
            )

    def __len__(self) -> int:
        """Number of samples (or batches)."""
        return len(self.table)

    @property
    def aug(self) -> WarpAug:
        """The augmentation of the active stage (:attr:`aug_stage`)."""
        return self.augs[min(int(self.aug_stage), len(self.augs) - 1)]

    def set_aug_stage(self, stage: int) -> None:
        """Switch the augmentation stage (visible to running workers)."""
        self.aug_stage.fill_(int(stage))

    @property
    def labels_idx(self) -> np.ndarray:
        """``labels_idx`` of every sample (for :class:`BalancedBatchSampler`)."""
        return self.table.labels_idx

    def frame_metadata_weights(self, labels: List[sio.Labels], key: str) -> np.ndarray:
        """Per sample, the number its labelled frame's metadata holds under ``key``.

        Used by ``trainer_config.balanced_sampler.frame_weight_key``. A frame
        without the key weighs ``1``.

        Args:
            labels: The labels the dataset was built from (same order).
            key: The ``LabeledFrame.metadata`` key.

        Returns:
            ``(n_samples,)`` float64 weights, each >= 0.

        Raises:
            ValueError: If a value is not a finite number >= 0.
        """
        t = self.table
        out = np.ones(len(t), np.float64)
        for i in range(len(out)):
            li = int(t.labels_idx[i])
            lfi = int(t.lf_idx[i])
            lf = labels[li][lfi]
            value = (getattr(lf, "metadata", None) or {}).get(key)
            if value is None:
                continue
            try:
                weight = float(value)
            except (TypeError, ValueError):
                weight = float("nan")
            if not np.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"balanced_sampler.frame_weight_key: frame {lf.frame_idx} of "
                    f"training file {li} has {key}={value!r}; "
                    "expected a number >= 0."
                )
            out[i] = weight
        return out

    def _rng_for_process(self) -> np.random.Generator:
        # One generator per worker process, seeded from the worker's torch seed so
        # workers draw different augmentations.
        if self._rng is None or self._pid != os.getpid():
            seed = (self.base_seed, int(self.rank), torch.initial_seed())
            self._rng = np.random.default_rng(seed)
            # The teacher crop's own noise stream, so the student's stream (and
            # crops) are the same with and without a teacher crop.
            self._teacher_rng = np.random.default_rng(seed + (1,))
            self._pid = os.getpid()
        return self._rng

    def set_max_open_videos(self, max_open: int) -> None:
        """Keep at most ``max_open`` videos open in each process.

        Set from ``data_config.max_open_videos`` by
        :func:`~sleap_nn.data.custom_datasets.get_train_val_datasets`.
        """
        self._max_open_videos = int(max_open)

    def close_open_videos(self) -> None:
        """Close the video readers this dataset opened and forget them.

        The videos keep ``open_backend=True``, so the next frame read reopens
        them. Called before pickling (spawned DataLoader workers) and when a
        forked worker finds readers inherited from its parent.
        """
        lru = getattr(self, "_open_video_lru", None) or {}
        for vid in lru.values():
            try:
                vid.close()
            except Exception:
                pass
            try:
                vid.open_backend = True
            except Exception:
                pass
        self._open_video_lru = OrderedDict()
        self._lru_pid = None

    def __getstate__(self) -> Dict[str, Any]:
        """Picklable state: no open video readers and no per-process RNGs.

        Open readers (e.g. ``cv2.VideoCapture`` for MP4s) cannot be pickled, so
        they are closed first (they reopen on the next read). The per-process
        generators are rebuilt in each worker by :meth:`_rng_for_process`.
        """
        self.close_open_videos()
        # Readers opened outside `_read()` (e.g. a frame's `.image` accessed by
        # the caller) are not in the LRU; close those too.
        for lbl in self.labels_list or ():
            for vid in getattr(lbl, "videos", ()):
                if getattr(vid, "backend", None) is None:
                    continue
                try:
                    vid.close()
                except Exception:
                    pass
                vid.open_backend = True
        state = self.__dict__.copy()
        state["_open_video_lru"] = OrderedDict()
        state["_lru_pid"] = None
        state["_rng"] = None
        state["_teacher_rng"] = None
        state["_pid"] = None
        return state

    def _localized(self, i: int) -> np.ndarray:
        """``(K,)`` points of sample ``i`` with a localization target."""
        t = self.table
        out = np.isfinite(t.kpts[i]).all(-1) & (t.weight[i] > 0)
        if self._loc_off is not None:
            out &= ~self._loc_off[i]
        return out

    def _read(self, i: int) -> np.ndarray:
        t = self.table
        pid = t.path_id[i]
        if pid >= 0:
            if self.ensure_grayscale:
                flag = cv2.IMREAD_GRAYSCALE
            elif self.ensure_rgb:
                flag = cv2.IMREAD_COLOR
            else:  # the file's own channels, like the stock path
                flag = cv2.IMREAD_UNCHANGED
            img = cv2.imread(t.paths[pid].decode(), flag)
            if img is None:
                raise IOError(f"Could not read {t.paths[pid].decode()}")
            if img.ndim == 2:
                img = img[:, :, None]
            elif img.shape[-1] == 4:
                img = img[:, :, :3]  # drop alpha
            return img  # BGR or gray
        lf = self.labels_list[t.labels_idx[i]][int(t.lf_idx[i])]
        vid = lf.video
        if self._max_open_videos > 0 and self._lru_pid != os.getpid():
            # Readers inherited from the parent process (fork): close this
            # process's copies (before reading through them) rather than leaking
            # their file handles.
            self.close_open_videos()
            self._lru_pid = os.getpid()
        vid.open_backend = True
        img = lf.image
        if self._max_open_videos > 0:
            vid_key = id(vid)
            self._open_video_lru[vid_key] = vid
            self._open_video_lru.move_to_end(vid_key)
            while len(self._open_video_lru) > self._max_open_videos:
                _, old_v = self._open_video_lru.popitem(last=False)
                if not self._lru_evict_warned:
                    self._lru_evict_warned = True
                    logger.warning(
                        f"crop_pipeline='warp': the training frames come from more "
                        f"than {self._max_open_videos} videos, more than this "
                        "process keeps open, so video readers are closed and "
                        "reopened as samples are read, which slows data loading. "
                        "Frames stored as image files are read directly with no "
                        "open reader (e.g. export the labeled frames as images). "
                        "With memory to spare, you can raise "
                        "`data_config.max_open_videos` instead."
                    )
                try:
                    old_v.close()
                except Exception:
                    pass
                old_v.open_backend = True
        if img.ndim == 2:
            img = img[:, :, None]
        if img.shape[-1] == 3:
            img = img[:, :, ::-1]  # RGB -> BGR like cv2.imread
        if self.ensure_grayscale and img.shape[-1] == 3:
            img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY)[
                :, :, None
            ]
        return np.ascontiguousarray(img)

    def _jitter_box(self, box0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """``box0`` (x1, y1, x2, y2) with each edge shifted by the box jitter draw.

        Default (no tail, no cover floor): one ``N(0, crop_bbox_jitter)`` draw per
        edge, scaled by the box's width (x edges) or height (y edges). With
        ``crop_bbox_jitter_tail_p`` each edge takes ``N(0, crop_bbox_jitter_tail)``
        instead with that probability; with ``crop_bbox_jitter_min_cover`` a box
        keeping less than that share of ``box0``'s area is redrawn (10 draws, then
        one draw of the core component alone, kept whatever its cover).
        """
        w = max(box0[2] - box0[0], 1.0)
        h = max(box0[3] - box0[1], 1.0)
        wh = np.array([w, h, w, h])
        if self.crop_bbox_jitter_tail_p <= 0 and self.crop_bbox_jitter_min_cover <= 0:
            return box0 + rng.normal(0.0, self.crop_bbox_jitter, 4) * wh
        for attempt in range(11):
            e = rng.normal(0.0, self.crop_bbox_jitter, 4)
            if self.crop_bbox_jitter_tail_p > 0 and attempt < 10:
                tail = rng.random(4) < self.crop_bbox_jitter_tail_p
                e = np.where(tail, rng.normal(0.0, self.crop_bbox_jitter_tail, 4), e)
            box = box0 + e * wh
            if self.crop_bbox_jitter_min_cover <= 0 or attempt == 10:
                return box
            ix = min(max(box[0], box[2]), box0[2]) - max(min(box[0], box[2]), box0[0])
            iy = min(max(box[1], box[3]), box0[3]) - max(min(box[1], box[3]), box0[1])
            if max(ix, 0.0) * max(iy, 0.0) >= self.crop_bbox_jitter_min_cover * w * h:
                return box
        return box  # pragma: no cover (the loop always returns)

    def _jittered_window(self, i: int, rng: np.random.Generator):
        """Window, scale and padded-box size of sample ``i``'s box, edges jittered.

        Each edge moves by ``N(0, crop_bbox_jitter)`` times the box's width (x1, x2)
        or height (y1, y2), or, with probability ``crop_bbox_jitter_tail_p``, by
        ``N(0, crop_bbox_jitter_tail)``; with ``crop_bbox_jitter_min_cover`` a box that
        keeps too little of the original is redrawn. The jittered box then goes
        through the same window rule
        (:func:`~sleap_nn.data.instance_cropping.bbox_crop_windows`) as the
        un-jittered one.
        """
        box = self._jitter_box(self.table.box[i].astype(np.float64), rng)
        # Keep the corners ordered (a jittered box never collapses below 1 px).
        x1, x2 = min(box[0], box[2]), max(box[0], box[2], min(box[0], box[2]) + 1.0)
        y1, y2 = min(box[1], box[3]), max(box[1], box[3], min(box[1], box[3]) + 1.0)
        windows, scales, keep_half = bbox_crop_windows(
            torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32),
            (self.crop_h, self.crop_w),
            self.bbox_crop.aspect,
            self.bbox_crop.padding,
            self.bbox_crop.min_size,
        )
        return windows[0].numpy(), scales[0].numpy(), (2.0 * keep_half[0]).numpy()

    def _warp(self, img: np.ndarray, M: np.ndarray, hw: Tuple[int, int]):
        """``(h, w, C)`` RGB (or gray) uint8 crop of the BGR frame through ``M``."""
        crop = cv2.warpAffine(
            img,
            M[:2].astype(np.float64),
            (hw[1], hw[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if crop.ndim == 2:
            crop = crop[:, :, None]
        if crop.shape[-1] == 3:
            if self.ensure_grayscale:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[:, :, None]
            else:
                # BGR -> RGB as a contiguous array: the photometric ops (and the
                # CHW copy below) are ~2x slower on a reversed-channel view.
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        elif self.ensure_rgb:
            crop = np.repeat(crop, 3, axis=-1)
        return crop

    def _truncated(
        self, M: np.ndarray, i: int, rng, toward_back: bool = False
    ) -> np.ndarray:
        """``M`` zoomed in and shifted so the crop border cuts the instance.

        Border-truncating crop augmentation (experimental, ``crop_truncate_*``):
        zoom in by ``1 / U(scale_min, scale_max)`` around the crop center and shift
        by ``U(-shift, shift)`` x the crop size per axis, so some labelled points
        fall outside the crop (ProbPose's out-of-crop targets). Kept only when at
        least 2 labelled points stay inside; otherwise ``M`` is returned.
        ``toward_back`` (an oriented crop) shifts along the axis so the back of
        the instance (``-x``, or ``+y`` in a portrait crop) leaves the crop.
        """
        H, W = self.crop_h, self.crop_w
        lo = min(self.crop_truncate_scale_min, self.crop_truncate_scale_max)
        hi = max(self.crop_truncate_scale_min, self.crop_truncate_scale_max)
        zoom = 1.0 / max(float(rng.uniform(lo, hi)), 1e-3)
        cx, cy = 0.5 * (W - 1.0), 0.5 * (H - 1.0)
        sh = self.crop_truncate_shift
        if toward_back and H > W:
            tx = float(rng.uniform(-0.5 * sh, 0.5 * sh)) * W
            ty = float(rng.uniform(0.2 * sh, sh)) * H
        elif toward_back:
            tx = float(rng.uniform(-sh, -0.2 * sh)) * W
            ty = float(rng.uniform(-0.5 * sh, 0.5 * sh)) * H
        else:
            tx = float(rng.uniform(-sh, sh)) * W
            ty = float(rng.uniform(-sh, sh)) * H
        A = (
            _translate(cx + tx, cy + ty)
            @ np.diag([zoom, zoom, 1.0])
            @ _translate(-cx, -cy)
        )
        cand = A @ M
        t = self.table
        k = t.kpts[i].astype(np.float64) @ cand[:2, :2].T + cand[:2, 2]
        inside = (
            self._localized(i)
            & (k[:, 0] >= 0.0)
            & (k[:, 0] <= W - 1.0)
            & (k[:, 1] >= 0.0)
            & (k[:, 1] <= H - 1.0)
        )
        return cand if int(inside.sum()) >= 2 else M

    def _oriented_affine(self, i: int, rng, aug: "WarpAug"):
        """``(M, M_inv, is_fallback, flipped, heading_flipped_180)`` of sample ``i``.

        ``M`` includes the augmentation draw (training); ``M_inv`` inverts the
        un-augmented crop (what inference cuts). Training jitters the box (as
        ``crop_bbox_jitter`` does for windows) and the points, sometimes forces
        the fallback crop (``fallback_p``, then rotated a full circle),
        optionally applies a 180-degree heading inversion (``heading_flip_180_p``),
        and flips across the crop's axis.
        """
        spec = self.oriented_crop
        t = self.table
        H, W = self.crop_h, self.crop_w
        box = t.box[i].astype(np.float64)
        if rng is not None and (
            self.crop_bbox_jitter > 0 or self.crop_bbox_jitter_tail_p > 0
        ):
            jb = self._jitter_box(box, rng)
            x1, x2 = min(jb[0], jb[2]), max(jb[0], jb[2], min(jb[0], jb[2]) + 1.0)
            y1, y2 = min(jb[1], jb[3]), max(jb[1], jb[3], min(jb[1], jb[3]) + 1.0)
            box = np.array([x1, y1, x2, y2], dtype=np.float64)
        pts = t.oriented_kpts[i].astype(np.float64).copy()
        if rng is not None and spec.kpt_jitter > 0:
            long_s = max(float(box[2] - box[0]), float(box[3] - box[1]), 1.0)
            fin = np.isfinite(pts).all(axis=-1)
            if fin.any():
                pts[fin] += rng.normal(
                    0.0, spec.kpt_jitter * long_s, size=(int(fin.sum()), 2)
                )
        force_fb = bool(
            rng is not None and spec.fallback_p > 0 and rng.random() < spec.fallback_p
        )
        M, M_inv, is_fallback, box_wh = oriented_crop_affine_np(
            box, pts, None, (H, W), spec, force_fallback=force_fb
        )
        flipped = False
        heading_flipped_180 = False
        if rng is not None:
            if is_fallback:
                A, flipped = aug.sample(
                    rng, H, W, box_wh, flip_axis="x", rotation_override=(-180.0, 180.0)
                )
            else:
                # The axis runs along y in a portrait crop (mirror x), else along
                # x (mirror y).
                A, flipped = aug.sample(
                    rng, H, W, box_wh, flip_axis="x" if H > W else "y"
                )
                if (
                    spec.heading_flip_180_p > 0.0
                    and rng.random() < spec.heading_flip_180_p
                ):
                    r180 = np.array(
                        [
                            [-1.0, 0.0, float(W - 1)],
                            [0.0, -1.0, float(H - 1)],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    A = r180 @ A
                    heading_flipped_180 = True
            M = A @ M
        return M, M_inv, is_fallback, flipped, heading_flipped_180

    def _prompt_sample(
        self,
        i: int,
        M: np.ndarray,
        flipped: bool,
        rng,
        *,
        is_fallback: bool = False,
        heading_flipped_180: bool = False,
        distal_bend_params: Optional[Tuple[bool, float, float, float, float]] = None,
    ) -> Dict:
        """Prompt points (and neighbours') of sample ``i`` in crop coordinates."""
        t = self.table
        spec = self.prompt_spec
        H, W = self.crop_h, self.crop_w
        n_prompt = len(spec.nodes)
        pk = (t.prompt_kpts[i].astype(np.float64) @ M[:2, :2].T + M[:2, 2]).astype(
            np.float32
        )
        if distal_bend_params is not None:
            pk = _forward_distal_bend_points(pk, distal_bend_params, (H, W))
        if flipped:
            pk = pk[self.prompt_flip_idx]
        nbr_pk = None
        if (
            (spec.neighbors or self.apply_aug)
            and t.frame_prompt_kpts is not None
            and t.frame_prompt_range is not None
        ):
            f_start, f_end, self_pos = (int(v) for v in t.frame_prompt_range[i])
            if f_end - f_start > 1:
                rows = [r for r in range(f_start, f_end) if r != self_pos]
                raw = t.frame_prompt_kpts[rows].astype(np.float64)
                nbr_pk = (raw @ M[:2, :2].T + M[:2, 2]).astype(np.float32)
                if distal_bend_params is not None:
                    nbr_pk = _forward_distal_bend_points(
                        nbr_pk, distal_bend_params, (H, W)
                    )
                if flipped:
                    nbr_pk = nbr_pk[:, self.prompt_flip_idx, :]

        zero_for_fallback = bool(
            self.oriented_crop is not None
            and self.oriented_crop.zero_target_prompt_on_fallback
            and is_fallback
        )
        keep_neighbors_despite_zero = False
        if zero_for_fallback:
            aug_pk = np.full((n_prompt, 2), np.nan, dtype=np.float32)
            aug_vis = np.zeros(n_prompt, dtype=np.float32)
            keep_neighbors_despite_zero = True
        elif heading_flipped_180 and self.apply_aug and rng is not None:
            # 50% coherently 180-deg inverted target prompt / 50% zeroed target prompt
            # (preserving neighbour channels when target is zeroed).
            if self.prompt_heading_inv_idx is not None and rng.random() < 0.5:
                pk_inv = pk[self.prompt_heading_inv_idx].copy()
                aug_pk, aug_vis = augment_prompt_keypoints(
                    pk_inv,
                    (H, W),
                    rng,
                    apply_aug=self.apply_aug,
                    aug_cfg=self.prompt_aug,
                    neighbor_kpts_crop=nbr_pk,
                    flip_idx=self.prompt_flip_idx,
                )
            else:
                aug_pk = np.full((n_prompt, 2), np.nan, dtype=np.float32)
                aug_vis = np.zeros(n_prompt, dtype=np.float32)
                keep_neighbors_despite_zero = True
        else:
            aug_pk, aug_vis = augment_prompt_keypoints(
                pk,
                (H, W),
                rng,
                apply_aug=self.apply_aug,
                aug_cfg=self.prompt_aug,
                neighbor_kpts_crop=nbr_pk,
                flip_idx=self.prompt_flip_idx,
            )
        out = {
            "prompt_kpts": torch.from_numpy(np.ascontiguousarray(aug_pk)),
            "prompt_vis": torch.from_numpy(np.ascontiguousarray(aug_vis)),
        }
        if spec.neighbors:
            # An empty target prompt empties the neighbours too (prompt-free
            # inference parity), except when target-only zeroing was requested
            # on a fallback or 180-deg heading-inverted crop.
            target_dropped = bool(
                self.apply_aug
                and not keep_neighbors_despite_zero
                and not (aug_vis > 0).any()
            )
            nk, nv = augment_neighbor_prompt_keypoints(
                nbr_pk,
                n_prompt,
                (H, W),
                rng,
                apply_aug=self.apply_aug,
                aug_cfg=self.prompt_aug,
                drop_all=target_dropped,
            )
            out["neighbor_prompt_kpts"] = torch.from_numpy(np.ascontiguousarray(nk))
            out["neighbor_prompt_vis"] = torch.from_numpy(np.ascontiguousarray(nv))
        return out

    def __getitem__(self, i: int) -> Dict:
        """Return the sample at index ``i``."""
        t = self.table
        i = int(i)
        H, W = self.crop_h, self.crop_w
        window, scale, box_wh = self.windows[i], self.scales[i], self.box_wh[i]
        flipped = half_body = is_fallback = heading_flipped_180 = False
        M_inv = None
        rng = None
        stage = int(self.aug_stage)
        aug = self.augs[min(stage, len(self.augs) - 1)]
        if self.apply_aug:
            rng = self._rng_for_process()
        if self.oriented_crop is not None:
            M, M_inv, is_fallback, flipped, heading_flipped_180 = self._oriented_affine(
                i, rng, aug
            )
        else:
            if self.apply_aug:
                if self.crop_bbox_jitter > 0 or self.crop_bbox_jitter_tail_p > 0:
                    window, scale, box_wh = self._jittered_window(i, rng)
                if aug.half_body_p > 0:
                    vis = self._localized(i)
                    hb = aug.half_body_window(
                        rng,
                        t.kpts[i],
                        vis,
                        (H, W),
                        "stretch" if self.bbox_crop.aspect == "stretch" else "square",
                        self.bbox_crop.min_size,
                    )
                    if hb is not None:
                        (window, scale, box_wh), half_body = hb, True
            M = window_affine(window, scale)
            if self.apply_aug:
                A, flipped = aug.sample(rng, H, W, box_wh)
                M = A @ M
        if (
            self.apply_aug
            and self.crop_truncate_p > 0.0
            and rng.random() < self.crop_truncate_p
        ):
            M = self._truncated(
                M,
                i,
                rng,
                toward_back=self.oriented_crop is not None and not is_fallback,
            )
        img = self._read(i)
        orig_hw = img.shape[:2]
        crop = self._warp(img, M, (H, W))
        teacher = None
        if self.teacher_hw is not None:
            # The same window (and augmentation draw) at the teacher's size, from
            # the same decoded frame.
            teacher = self._warp(img, self.teacher_affine @ M, self.teacher_hw)
        if rng is not None:
            if teacher is None:
                crop = aug.intensity(crop, rng)
            else:
                crop, teacher = aug.intensity(crop, rng, teacher, self._teacher_rng)

        k = t.kpts[i].astype(np.float64) @ M[:2, :2].T + M[:2, 2]
        k = k.astype(np.float32)
        distal_bend_params = None
        if (
            self.apply_aug
            and rng is not None
            and teacher is None
            and self.oriented_crop is not None
            and not is_fallback
            and not heading_flipped_180
            and aug.curled_chain_warp_p > 0.0
            and rng.random() < aug.curled_chain_warp_p
        ):
            crop, k, distal_bend_params = _apply_distal_bend_warp(
                crop, k, rng, aug.curled_chain_warp_amp, is_portrait=(H > W)
            )
        w = t.weight[i]
        loc_off = (
            self._loc_off[i] if self._loc_off is not None else np.zeros_like(w, bool)
        )
        in_frame = np.isfinite(t.kpts[i]).all(axis=-1)
        is_vis = t.kpts_vis[i] if t.kpts_vis is not None else in_frame
        w_pp = (
            t.probpose_mask[i].astype(np.float32)
            if t.probpose_mask is not None
            else np.asarray(w, dtype=np.float32)
        )
        if flipped:
            k, w = k[self.flip_idx], w[self.flip_idx]
            loc_off = loc_off[self.flip_idx]
            in_frame = in_frame[self.flip_idx]
            is_vis = is_vis[self.flip_idx]
            w_pp = w_pp[self.flip_idx]
        # Points pushed out of the crop get an empty map (like `filter_oob_points`).
        oob = (k[:, 0] < 0) | (k[:, 1] < 0) | (k[:, 0] > W - 1) | (k[:, 1] > H - 1)
        probpose = None
        if self.emit_probpose:
            # [in crop (v=1 or v=2), visible inside crop (v=2 & ~oob), outside crop (v=1 or v=2)].
            # For nan_l1 (human-occluded with NaN coords, in_frame=False), we know visible=0
            # (supervise ch 1), NOT whether true 3D coords are inside vs outside the crop, so
            # mask ch 0 & ch 2 by in_frame.
            probpose = np.stack(
                [in_frame & ~oob, is_vis & ~oob, in_frame & oob], axis=0
            ).astype(np.float32)
            loc_m = np.asarray(w_pp, dtype=np.float32) * in_frame.astype(np.float32)
            if self.probpose_vis_ignore is not None and bool(
                self.probpose_vis_ignore[t.labels_idx[i]]
            ):
                vis_m = np.zeros_like(loc_m)
            else:
                vis_m = np.asarray(w_pp, dtype=np.float32)
            probpose_mask = np.stack([loc_m, vis_m, loc_m], axis=0).astype(np.float32)
        k[oob | (w == 0) | loc_off] = np.nan
        if self.unlabeled_points == "ignore":
            # ViTPose/mmpose `target_weight`: points that are not labeled visible
            # (NaN, e.g. COCO v=0) or that left the crop get no loss, instead of
            # being trained as absent (an all-zero map).
            w = w * np.isfinite(k).all(axis=-1)

        sample = {
            "instance_image": torch.from_numpy(
                np.ascontiguousarray(crop.transpose(2, 0, 1))
            ).unsqueeze(
                0
            ),  # (1, C, H, W) uint8
            "instance": torch.from_numpy(k).unsqueeze(0),  # (1, K, 2)
            "labels_idx": int(t.labels_idx[i]),
            "video_idx": int(t.video_idx[i]),
            "frame_idx": int(t.frame_idx[i]),
        }
        if self.chirality_no_swap is not None:
            sample["chirality_no_swap"] = bool(self.chirality_no_swap[t.labels_idx[i]])
        if probpose is not None:
            sample["probpose_targets"] = torch.from_numpy(probpose)  # (3, K)
            sample["probpose_mask"] = torch.from_numpy(probpose_mask)  # (3, K)
        if teacher is not None:
            sample[TEACHER_IMAGE_KEY] = torch.from_numpy(
                np.ascontiguousarray(teacher.transpose(2, 0, 1))
            ).unsqueeze(
                0
            )  # (1, C, Ht, Wt) uint8
        if self.emit_node_weights:
            # (1, K) like the stock datasets' `node_weights`.
            sample["node_weights"] = torch.from_numpy(
                np.ascontiguousarray(w, dtype=np.float32)
            ).unsqueeze(0)
        if self.prompt_spec is not None and t.prompt_kpts is not None:
            sample.update(
                self._prompt_sample(
                    i,
                    M,
                    flipped,
                    rng,
                    is_fallback=is_fallback,
                    heading_flipped_180=heading_flipped_180,
                    distal_bend_params=distal_bend_params,
                )
            )
        if self.return_geometry:
            # Frame -> crop geometry of the un-augmented crop, for mapping
            # validation predictions back to the frame. Left out of training
            # batches: every extra tensor is one more shared-memory segment the
            # main process has to receive per batch (~25% of its throughput).
            win = torch.from_numpy(self.windows[i]).reshape(1, 4)
            sample.update(
                {
                    "num_instances": int(t.num_instances[i]),
                    "orig_size": torch.tensor([orig_hw], dtype=torch.float32),
                    "eff_scale": torch.tensor(1.0),
                    "crop_window": win,
                    "crop_scale": torch.from_numpy(self.scales[i]).reshape(1, 2),
                    "input_scale": torch.tensor(1.0),
                    "instance_bbox": window_corners(win) - 0.5,
                }
            )
            if M_inv is not None:
                # An oriented crop maps back through its inverse affine.
                sample["crop_affine_inv"] = torch.from_numpy(
                    M_inv[:2].astype(np.float32)
                ).unsqueeze(0)
        if self.return_flip:
            sample["flipped"] = flipped
            sample["half_body"] = half_body
            sample["aug_stage"] = stage
        if not self.gpu_confmaps:
            sample["confidence_maps"] = render_confmaps(
                sample["instance"], (H, W), self.sigma, self.output_stride
            )  # (1, K, h, w) on CPU
        return sample


# ---------------------------------------------------------------------------
# Targets and loss
# ---------------------------------------------------------------------------


def render_confmaps(
    instance: torch.Tensor, crop_size, sigma: float, output_stride: int
) -> torch.Tensor:
    """Confidence maps of crop keypoints on their device (CPU or GPU).

    Same grid and Gaussian as :func:`~sleap_nn.data.confidence_maps.generate_confmaps`
    (``make_confmaps`` on ``make_grid_vectors``), so CPU and GPU targets agree.

    Args:
        instance: ``(B, 1, K, 2)`` or ``(B, K, 2)`` crop keypoints, NaN = no point.
        crop_size: Crop ``(h, w)`` (or an int).
        sigma: Head sigma (output-grid units, as in the config).
        output_stride: Head output stride.

    Returns:
        ``(B, K, h / stride, w / stride)`` float32 maps.
    """
    h, w = crop_hw(crop_size)
    pts = instance.reshape(instance.shape[0], -1, 2).float()
    xv, yv = make_grid_vectors(h, w, output_stride)
    return make_confmaps(
        pts, xv.to(pts.device), yv.to(pts.device), sigma * output_stride
    )


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


def resolve_batch_counts(
    counts: Optional[Sequence[int]],
    weights: Optional[Sequence[float]],
    batch_size: int,
    n_groups: int,
) -> List[int]:
    """Per-file samples per batch from explicit ``counts`` or ``weights``.

    ``weights`` are normalized and rounded (largest remainder) to sum to
    ``batch_size``; with neither, every file gets an equal share.
    """
    if counts is not None:
        counts = [int(c) for c in counts]
        if len(counts) != n_groups:
            raise ValueError(
                f"balanced_sampler.counts has {len(counts)} entries for "
                f"{n_groups} training files."
            )
        return counts
    w = np.ones(n_groups) if weights is None else np.asarray(weights, np.float64)
    if len(w) != n_groups:
        raise ValueError(
            f"balanced_sampler.weights has {len(w)} entries for "
            f"{n_groups} training files."
        )
    raw = w / w.sum() * batch_size
    out = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - out))[: batch_size - out.sum()]:
        out[j] += 1
    return out.tolist()


class BalancedBatchSampler(Sampler):
    """Batches with a fixed number of samples from each training file.

    ``counts[g]`` samples of group ``g`` (``labels_idx``) go in every batch, drawn by
    reshuffled passes over the group, so small files are oversampled. One "epoch"
    is ``batches_per_epoch`` batches (budget training by iterations); the per-group
    passes carry over between epochs. Under DDP each rank draws its own stream
    (seed + rank) over all samples, like the embedding sampler, so ranks need no
    coordination and Lightning must not replace the sampler
    (``use_distributed_sampler=False``).

    The stream is a pure function of ``(seed, rank)`` and the global batch index:
    pass ``k`` over group ``g`` is ``permutation(seed, rank, g, k)``, and batch ``b``
    takes positions ``[b * counts[g], (b + 1) * counts[g])`` of that group's
    concatenated passes. So resuming needs only the number of batches delivered
    (``position``, kept up to date by :class:`BalancedDataLoader`): each ``__iter__``
    yields from ``position`` to the end of its epoch.

    With ``weights`` instead (per-sample mixing), every sample of a batch picks its
    group with probability ``weights[g]`` and then a uniformly random sample of that
    group (with replacement), from a generator keyed on ``(seed, rank, b)``. Any
    number of groups mixes in the right proportions at any batch size, which fixed
    integer counts cannot do with a few images per GPU. ``sample_weights`` (with
    ``weights`` only) makes the sample within a group a weighted draw instead of a
    uniform one; the groups' shares are unchanged.
    """

    def __init__(
        self,
        group_ids: np.ndarray,
        counts: Optional[Sequence[int]],
        batches_per_epoch: int,
        seed: int = 0,
        rank: int = 0,
        weights: Optional[Sequence[float]] = None,
        batch_size: Optional[int] = None,
        sample_weights: Optional[Sequence[float]] = None,
    ):
        """Initialize.

        Args:
            group_ids: Group (training file) of every sample.
            counts: Samples per group per batch (fixed composition), or ``None``
                with ``weights``.
            batches_per_epoch: Batches per epoch.
            seed: Base seed.
            rank: This process's rank (its own stream).
            weights: Per-sample group probabilities (normalized here), replacing
                ``counts``.
            batch_size: Samples per batch; required with ``weights``.
            sample_weights: Relative weight of every sample within its group
                (``None``: uniform). Only with ``weights``.

        Raises:
            ValueError: On inconsistent counts / weights.
        """
        group_ids = np.asarray(group_ids)
        self.sample_cdf = None
        if sample_weights is not None and weights is None:
            raise ValueError("sample_weights need per-sample group weights.")
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            if (w < 0).any() or w.sum() <= 0:
                raise ValueError(f"balanced_sampler weights must be >= 0, got {w}.")
            if not batch_size or batch_size < 1:
                raise ValueError("Per-sample weights need a batch_size >= 1.")
            self.weights = w / w.sum()
            self.groups = [np.flatnonzero(group_ids == g) for g in range(len(w))]
            for g, idx in enumerate(self.groups):
                if self.weights[g] > 0 and len(idx) == 0:
                    raise ValueError(f"Group {g} has weight {w[g]} but no samples.")
            if sample_weights is not None:
                sw = np.asarray(sample_weights, dtype=np.float64)
                if sw.shape != group_ids.shape or (sw < 0).any():
                    raise ValueError(
                        f"sample_weights must be {len(group_ids)} values >= 0."
                    )
                self.sample_cdf = []
                for g, idx in enumerate(self.groups):
                    c = np.cumsum(sw[idx])
                    if self.weights[g] > 0 and (len(c) == 0 or c[-1] <= 0):
                        raise ValueError(f"Group {g} has no sample with weight > 0.")
                    self.sample_cdf.append(c / c[-1] if len(c) and c[-1] > 0 else c)
            self.counts = None
            self.batch_size = int(batch_size)
            self.batches_per_epoch = int(batches_per_epoch)
            self.seed = int(seed)
            self.rank = int(rank)
            self.position = 0
            self._perm_cache: Dict[int, Tuple[int, np.ndarray]] = {}
            return
        self.weights = None
        self.counts = [int(c) for c in counts]
        if sum(self.counts) <= 0:
            raise ValueError("balanced_sampler counts must sum to at least 1.")
        self.groups = [np.flatnonzero(group_ids == g) for g in range(len(self.counts))]
        for g, (c, idx) in enumerate(zip(self.counts, self.groups)):
            if c < 0:
                raise ValueError(f"Group {g} has a negative count {c}.")
            if c > 0 and len(idx) == 0:
                raise ValueError(f"Group {g} has count {c} but no samples.")
        self.batch_size = sum(self.counts)
        self.batches_per_epoch = int(batches_per_epoch)
        self.seed = int(seed)
        self.rank = int(rank)
        #: Global index of the next batch to deliver (batches already trained on).
        self.position = 0
        self._perm_cache: Dict[int, Tuple[int, np.ndarray]] = {}

    def _pass(self, g: int, k: int) -> np.ndarray:
        """Permutation ``k`` of group ``g`` (cached: passes are read in order)."""
        cached = self._perm_cache.get(g)
        if cached is None or cached[0] != k:
            rng = np.random.default_rng((self.seed, self.rank, g, k))
            cached = (k, rng.permutation(self.groups[g]))
            self._perm_cache[g] = cached
        return cached[1]

    def batch(self, b: int) -> np.ndarray:
        """Sample indices of global batch ``b`` (group by group)."""
        if self.weights is not None:
            # A key no (seed, rank, group, pass) permutation uses.
            rng = np.random.default_rng((self.seed, self.rank, 2**32 - 1, b))
            groups = rng.choice(len(self.weights), self.batch_size, p=self.weights)
            groups.sort()
            if self.sample_cdf is not None:
                return np.asarray(
                    [
                        self.groups[g][
                            min(
                                int(np.searchsorted(self.sample_cdf[g], rng.random())),
                                len(self.groups[g]) - 1,
                            )
                        ]
                        for g in groups
                    ]
                )
            return np.asarray(
                [self.groups[g][rng.integers(len(self.groups[g]))] for g in groups]
            )
        parts = []
        for g, c in enumerate(self.counts):
            n = len(self.groups[g])
            pos, end = b * c, (b + 1) * c
            while pos < end:
                k, off = divmod(pos, n)
                m = min(end - pos, n - off)
                parts.append(self._pass(g, k)[off : off + m])
                pos += m
        return np.concatenate(parts)

    def __iter__(self):
        """Yield the batches from ``position`` to the end of its epoch."""
        start = int(self.position)
        end = (start // self.batches_per_epoch + 1) * self.batches_per_epoch
        for b in range(start, end):
            yield self.batch(b).tolist()

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return self.batches_per_epoch

    def state_dict(self) -> Dict[str, int]:
        """The resumable state: the number of batches delivered."""
        return {"position": int(self.position)}

    def load_state_dict(self, state: Dict[str, int]) -> None:
        """Resume from :meth:`state_dict`."""
        self.position = int(state["position"])


class BalancedDataLoader(DataLoader):
    """A ``DataLoader`` over a :class:`BalancedBatchSampler` that Lightning resumes.

    It counts the batches it hands to the training loop (in the main process, so
    worker prefetching does not count) into the sampler's ``position``, and
    exposes ``state_dict`` / ``load_state_dict``, which Lightning stores in and
    restores from the checkpoint's fit-loop state (from a mid-epoch checkpoint
    only; :class:`~sleap_nn.training.callbacks.BalancedSamplerResume` restores it
    from an end-of-epoch one such as ``last.ckpt``). Every rank resumes rank 0's
    position (ranks deliver the same number of batches) in its own stream. A
    checkpoint saved mid-epoch can be one batch ahead (Lightning fetches one batch
    in advance), so at most one batch is skipped on resume.
    """

    def __iter__(self):
        """Iterate the batches, advancing the sampler's position per batch."""
        sampler = self.batch_sampler
        for batch in super().__iter__():
            sampler.position += 1
            yield batch

    def state_dict(self) -> Dict[str, int]:
        """The sampler's resumable state."""
        return self.batch_sampler.state_dict()

    def load_state_dict(self, state: Dict[str, int]) -> None:
        """Restore the sampler's state."""
        self.batch_sampler.load_state_dict(state)
