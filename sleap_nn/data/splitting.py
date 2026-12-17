"""Group-aware train/val splitter, decided before training.

For the `embedding` (crop -> vector re-ID) model type, the train/val partition *is* the
generalization axis: the model must only ever see the training partition, with val/test
held out by a group key so there is no leakage of the held-out group into training.

Three group keys are supported (mirroring the standalone reference
`scratch/.../embedding/splits.py`):

- ``frame``    : stratified-random over ``LabeledFrame`` units (frames mixed, identity-balanced
                 via :class:`~sklearn.model_selection.StratifiedGroupKFold` grouped by frame).
                 Both train and val contain all identities -- the in-distribution headline.
- ``video``    : hold out whole videos (by sio video index) via
                 :class:`~sklearn.model_selection.GroupKFold` -- the honest cross-session
                 number.
- ``identity`` : hold out whole track names (true open-vocab) via
                 :class:`~sklearn.model_selection.GroupKFold` grouped by identity. Train and
                 val identity sets are disjoint (degenerate for few identities; supported for
                 completeness / verification-only).

The splitter operates at the ``LabeledFrame`` / detection level and returns *new*
``sio.Labels`` objects containing the selected detections, so it composes directly with the
existing dataset builders (which iterate ``sio.Labels`` -> detections). For ``frame``/``video``
each source frame stays whole on one side; for ``identity`` a source frame's detections are
filtered by identity, so a frame may contribute (disjoint) detections to both sides.

Both carriers are split. A detection is a pose instance (``lf.instances``) or a mask
(``lf.masks``); a mask LINKED to one of its frame's instances (``mask.instance``, as a
top-down segmentation or SAM output has) is not a detection of its own: it goes wherever
its instance goes, link intact. Keeping only one carrier per frame used to drop every mask
of a pose + mask frame, which silently flipped an ``embedding`` model from mask to pose
mode. Mask-only labels (e.g. the gerbil instance-segmentation data) carry all their
detections on ``lf.masks``.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import numpy as np
import sleap_io as sio
from loguru import logger

# Sentinel used for detections with no track (so they form their own group / class
# instead of breaking sklearn's hashing of mixed None/str arrays).
_NO_TRACK = "__no_track__"


def _linked_instance(mask, instances: list):
    """The frame instance a mask is linked to (``mask.instance``), or ``None``."""
    linked = getattr(mask, "instance", None)
    if linked is None:
        return None
    return linked if any(linked is inst for inst in instances) else None


def _frame_detections(lf: sio.LabeledFrame) -> list:
    """Return the detections of a frame: its instances, then its unlinked masks.

    A mask linked to one of the frame's instances is not listed; it follows that
    instance (see :func:`_frame_masks_by_instance`).
    """
    instances = list(getattr(lf, "instances", None) or [])
    masks = list(getattr(lf, "masks", None) or [])
    return instances + [m for m in masks if _linked_instance(m, instances) is None]


def _frame_masks_by_instance(lf: sio.LabeledFrame) -> dict:
    """``id(instance) -> [masks linked to it]`` for one frame."""
    instances = list(getattr(lf, "instances", None) or [])
    by_instance: dict = {}
    for m in getattr(lf, "masks", None) or []:
        inst = _linked_instance(m, instances)
        if inst is not None:
            by_instance.setdefault(id(inst), []).append(m)
    return by_instance


def _track_name(det) -> str:
    """Track name of a detection (mask or instance), or the no-track sentinel."""
    track = getattr(det, "track", None)
    if track is None:
        return _NO_TRACK
    name = getattr(track, "name", None)
    return name if name is not None else _NO_TRACK


def _identity_name(det) -> str:
    """Global identity of a detection, or the no-track sentinel.

    ``split_by="identity"`` exists to keep one animal entirely on one side of the
    split, and what "one animal" MEANS has to match what the training objective
    groups positives by: ``sio.Identity`` first (the ground-truth cross-video
    animal), a ``sio.Track`` name only as the pre-Identity fallback — the same
    order as ``custom_datasets._global_identity_label``.

    Grouping on the track name alone leaked exactly the case the split exists to
    prevent: per-video tracks (``track_0`` in one video, ``track_2`` in another)
    that carry the SAME ``Identity`` are two groups under track names, so a
    group-aware split may put one on each side — and that animal is then in both
    train and val.
    """
    identity = getattr(det, "identity", None)
    if identity is not None and getattr(identity, "name", None):
        return identity.name
    return _track_name(det)


def _build_pool(
    labels: sio.Labels,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten a ``sio.Labels`` into per-detection arrays.

    Returns:
        Tuple of ``(lf_index, det_index, track_name, video_index, identity_name)``
        arrays, one entry per detection. ``lf_index`` indexes
        ``labels.labeled_frames``; ``det_index`` indexes within that frame's
        detection list (from :func:`_frame_detections`). ``identity_name`` is the
        global identity (see :func:`_identity_name`), which equals the track name
        whenever no ``sio.Identity`` is present.
    """
    lf_idx, det_idx, track_names, video_idx, identity_names = [], [], [], [], []
    for li, lf in enumerate(labels):
        vid = labels.videos.index(lf.video)
        linked = _frame_masks_by_instance(lf)
        for di, det in enumerate(_frame_detections(lf)):
            # An instance and its linked masks are one animal: when the instance
            # carries no track / identity, its mask's labels it.
            carriers = [det] + linked.get(id(det), [])
            track = next(
                (n for n in map(_track_name, carriers) if n != _NO_TRACK), _NO_TRACK
            )
            # A real `sio.Identity` on either carrier outranks a track name.
            identity = next(
                (
                    c.identity.name
                    for c in carriers
                    if getattr(c, "identity", None) is not None
                    and getattr(c.identity, "name", None)
                ),
                track,
            )
            lf_idx.append(li)
            det_idx.append(di)
            track_names.append(track)
            video_idx.append(vid)
            identity_names.append(identity)
    return (
        np.asarray(lf_idx, dtype=int),
        np.asarray(det_idx, dtype=int),
        np.asarray(track_names, dtype=object),
        np.asarray(video_idx, dtype=int),
        np.asarray(identity_names, dtype=object),
    )


def _select_val_fold(
    n_detections: int,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    split_by: str,
    n_folds: int,
    fold: int,
    seed: int,
) -> np.ndarray:
    """Return the boolean mask (length ``n_detections``) of detections in the val fold.

    Uses the sklearn cross-validator appropriate for ``split_by`` and returns the
    ``fold``-th test partition as validation; everything else is training.
    """
    # scikit-learn is imported here rather than at module scope: it is needed
    # ONLY by the group-aware splits (and by the embedding verification metrics),
    # so importing lazily keeps `import sleap_nn` off it and leaves the door open
    # to moving it out of the core dependencies.
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    idx = np.arange(n_detections)

    if split_by == "frame":
        # Whole frames kept together (group=frame), identity-balanced across folds.
        n_classes = len(np.unique(y))
        n_groups = len(np.unique(groups))
        effective = min(n_folds, n_classes, n_groups)
        if effective < 2:
            # Can't stratify by identity (e.g. a single identity class), but still keep
            # frames WHOLE on one side via a frame-grouped split (a plain StratifiedKFold
            # would leak a frame's detections across train and val).
            effective = min(n_folds, n_groups)
            if effective < 2:
                message = (
                    "split_by='frame' requires at least 2 frames to hold one out, but "
                    f"found {n_groups}. Provide separate val_labels."
                )
                logger.error(message)
                raise ValueError(message)
            splitter = GroupKFold(n_splits=effective, shuffle=True, random_state=seed)
            splits = list(splitter.split(idx, y, groups=groups))
        else:
            splitter = StratifiedGroupKFold(
                n_splits=effective, shuffle=True, random_state=seed
            )
            splits = list(splitter.split(idx, y, groups=groups))
    elif split_by == "video":
        n_groups = len(np.unique(groups))
        effective = min(n_folds, n_groups)
        if effective < 2:
            message = (
                "split_by='video' requires at least 2 videos to hold one out, but found "
                f"{n_groups}. Provide separate val_labels or use split_by='frame'."
            )
            logger.error(message)
            raise ValueError(message)
        splitter = GroupKFold(n_splits=effective, shuffle=True, random_state=seed)
        splits = list(splitter.split(idx, y, groups=groups))
    elif split_by == "identity":
        n_groups = len(np.unique(groups))
        effective = min(n_folds, n_groups)
        if effective < 2:
            message = (
                "split_by='identity' requires at least 2 distinct track names to hold one "
                f"out, but found {n_groups}. Provide separate val_labels or use "
                "split_by='frame'."
            )
            logger.error(message)
            raise ValueError(message)
        splitter = GroupKFold(n_splits=effective, shuffle=True, random_state=seed)
        splits = list(splitter.split(idx, y, groups=groups))
    else:
        message = (
            f"Unknown split_by={split_by!r}; expected one of "
            "'frame' | 'video' | 'identity'."
        )
        logger.error(message)
        raise ValueError(message)

    # Surface silent reductions/wraps so a misconfigured fold/n_folds is visible.
    if len(splits) < n_folds:
        logger.warning(
            f"Group-aware split: only {len(splits)} fold(s) possible (requested "
            f"n_folds={n_folds}); the val partition is ~1/{len(splits)} of the data."
        )
    if int(fold) >= len(splits):
        logger.warning(
            f"Group-aware split: fold={fold} is out of range for {len(splits)} fold(s); "
            f"wrapping to fold {int(fold) % len(splits)}."
        )
    fold = int(fold) % len(splits)
    _, val_det_idx = splits[fold]
    mask = np.zeros(n_detections, dtype=bool)
    mask[val_det_idx] = True
    return mask


def _rebuild_labels(
    source: sio.Labels,
    lf_idx: np.ndarray,
    det_idx: np.ndarray,
    keep_mask: np.ndarray,
    extra_lf_idx: Optional[List[int]] = None,
) -> sio.Labels:
    """Build a new ``sio.Labels`` from the kept detections.

    Groups kept detections by source frame and constructs a new ``LabeledFrame`` per source
    frame containing only the selected detections (preserving video / frame_idx). Detections
    are attached on the same attribute (``instances`` or ``masks``) they came from, and each
    kept instance brings the masks linked to it (the same objects, so ``mask.instance``
    still points at it). The new ``Labels`` collects the identities of what it holds.

    ``extra_lf_idx`` lists source-frame indices to carry through with NO detections (e.g.
    user-confirmed negative frames, which have no identity to fold) — emitted as empty
    ``LabeledFrame``s preserving ``is_negative``.
    """
    new_frames = []
    # Group kept detection rows by their source frame index, preserving frame order.
    kept_by_lf: dict = {}
    for li, di, keep in zip(lf_idx, det_idx, keep_mask):
        if not keep:
            continue
        kept_by_lf.setdefault(int(li), []).append(int(di))
    for li in extra_lf_idx or []:
        kept_by_lf.setdefault(int(li), [])  # carried negative/empty frame

    for li in sorted(kept_by_lf):
        src_lf = source.labeled_frames[li]
        dets = _frame_detections(src_lf)
        selected = [dets[di] for di in kept_by_lf[li]]
        selected_ids = {id(d) for d in selected}
        src_instances = list(getattr(src_lf, "instances", None) or [])
        instances = [inst for inst in src_instances if id(inst) in selected_ids]
        kept_instance_ids = {id(inst) for inst in instances}
        # Source order; a linked mask is kept with its instance, an unlinked one when
        # it was selected itself.
        masks = []
        for m in getattr(src_lf, "masks", None) or []:
            inst = _linked_instance(m, src_instances)
            if (inst is not None and id(inst) in kept_instance_ids) or (
                inst is None and id(m) in selected_ids
            ):
                masks.append(m)
        # Boxes and centroids (crop boxes, ignore boxes, centroid targets) follow
        # their linked instance like masks; unlinked ones belong to the frame.
        kept = [
            [
                a
                for a in getattr(src_lf, attr, None) or []
                if _linked_instance(a, src_instances) is None
                or id(_linked_instance(a, src_instances)) in kept_instance_ids
            ]
            for attr in ("bboxes", "centroids")
        ]
        bboxes, centroids = kept
        new_frames.append(
            sio.LabeledFrame(
                video=src_lf.video,
                frame_idx=src_lf.frame_idx,
                instances=instances,
                masks=masks,
                bboxes=bboxes,
                centroids=centroids,
                is_negative=src_lf.is_negative,
                # e.g. `balanced_sampler.frame_weight_key`'s per-frame weights.
                metadata=copy.deepcopy(getattr(src_lf, "metadata", None) or {}),
            )
        )

    out = sio.Labels(
        labeled_frames=new_frames,
        videos=list(source.videos),
        skeletons=list(source.skeletons),
        tracks=list(source.tracks),
    )
    # Like sleap-io's own splits: the source's provenance minus "filename", which
    # is recorded as "source_labels" (per-file options such as `file_scales` match
    # files through it).
    prov = dict(source.provenance or {})
    filename = prov.pop("filename", None)
    out.provenance = copy.deepcopy(prov)
    if filename is not None or "source_labels" not in out.provenance:
        out.provenance["source_labels"] = filename
    return out


def split_labels_train_val(
    source: sio.Labels,
    *,
    split_by: str,
    n_folds: int,
    fold: int,
    seed: int,
) -> Tuple[sio.Labels, sio.Labels]:
    """Partition a single ``sio.Labels`` into (train, val) by a group key.

    Args:
        source: The ``sio.Labels`` to partition.
        split_by: One of ``'frame'`` | ``'video'`` | ``'identity'`` (see module docstring).
        n_folds: Number of CV folds; the val partition is ``1 / n_folds`` of the data.
        fold: Which fold (0-based) to hold out as validation.
        seed: Random seed for the (shuffled) splitter.

    Returns:
        Tuple of new ``sio.Labels`` ``(train_labels, val_labels)`` with no group leakage.
    """
    lf_idx, det_idx, track_names, video_idx, identity_names = _build_pool(source)
    n = len(lf_idx)

    # Frames with zero detections (e.g. user-confirmed negatives) have no identity to
    # fold, so they would otherwise be silently dropped from BOTH sides. Carry them on
    # the train side (deterministic) — mirroring the non-split path's negative handling.
    frames_with_dets = set(int(i) for i in lf_idx)
    negative_lf_idx = [
        li for li in range(len(source.labeled_frames)) if li not in frames_with_dets
    ]

    if n == 0:
        # No detections at all (e.g. an all-negative or empty .slp). Don't abort the
        # run — keep any frames on the train side, leave val empty.
        if negative_lf_idx:
            logger.warning(
                "Group-aware split: a labels file has no detections; keeping its "
                f"{len(negative_lf_idx)} frame(s) on the train side (val empty)."
            )
        empty = np.zeros(0, dtype=bool)
        train_labels = _rebuild_labels(
            source, lf_idx, det_idx, empty, extra_lf_idx=negative_lf_idx
        )
        val_labels = _rebuild_labels(source, lf_idx, det_idx, empty)
        return train_labels, val_labels

    # Identity label per detection (used as stratification target and as identity group).
    y = track_names
    if split_by == "video":
        groups = video_idx
    elif split_by == "identity":
        # Group AND stratify on the global identity, not the per-video track name
        # (see `_identity_name`): the two differ exactly when an animal carries a
        # `sio.Identity` plus per-video tracks, which is the leak this split is
        # meant to prevent.
        groups = identity_names
        y = identity_names
    else:  # frame
        groups = lf_idx

    val_mask = _select_val_fold(
        n,
        y,
        groups,
        split_by=split_by,
        n_folds=n_folds,
        fold=fold,
        seed=seed,
    )

    if negative_lf_idx:
        logger.info(
            f"Group-aware split: carried {len(negative_lf_idx)} zero-detection "
            "frame(s) to the train side."
        )
    train_labels = _rebuild_labels(
        source, lf_idx, det_idx, ~val_mask, extra_lf_idx=negative_lf_idx
    )
    val_labels = _rebuild_labels(source, lf_idx, det_idx, val_mask)
    return train_labels, val_labels


def split_labels_list_train_val(
    labels_list: List[sio.Labels],
    split_config,
) -> Tuple[List[sio.Labels], List[sio.Labels]]:
    """Apply :func:`split_labels_train_val` to each ``sio.Labels`` in a list.

    Splits each input ``sio.Labels`` independently (video indices and track names are scoped
    per file) and returns ``(train_labels_list, val_labels_list)`` aligned to the input list,
    so the result drops straight into ``ModelTrainer.train_labels`` / ``.val_labels``.

    Args:
        labels_list: List of source ``sio.Labels`` (typically the loaded train files).
        split_config: A ``SplitConfig`` (or any object exposing ``split_by`` / ``n_folds`` /
            ``fold`` / ``seed``).

    Returns:
        Tuple ``(train_labels_list, val_labels_list)`` of equal length to ``labels_list``.
    """
    split_by = getattr(split_config, "split_by", "frame")
    n_folds = int(getattr(split_config, "n_folds", 5))
    fold = int(getattr(split_config, "fold", 0))
    seed = int(getattr(split_config, "seed", 0))

    # Each file is split independently, so a group-aware split is only group-aware
    # WITHIN a file: with `split_by="identity"` and several files, one animal can
    # land in file A's train side and file B's val side, which is the leakage the
    # mode exists to prevent. Say so rather than reporting a clean-looking split.
    if split_by == "identity" and len(labels_list) > 1:
        logger.warning(
            f"split_by='identity' with {len(labels_list)} labels files: each file is "
            "split independently, so an identity present in more than one file can "
            "still appear on both sides of the split. Pass explicit `val_labels_path` "
            "for a guaranteed identity-disjoint validation set, or merge the files "
            "first."
        )

    train_list, val_list = [], []
    for labels in labels_list:
        train_labels, val_labels = split_labels_train_val(
            labels,
            split_by=split_by,
            n_folds=n_folds,
            fold=fold,
            seed=seed,
        )
        train_list.append(train_labels)
        val_list.append(val_labels)

    logger.info(
        f"Group-aware split (split_by={split_by!r}, n_folds={n_folds}, fold={fold}, "
        f"seed={seed}): "
        f"train frames={sum(len(t) for t in train_list)}, "
        f"val frames={sum(len(v) for v in val_list)}."
    )
    return train_list, val_list
