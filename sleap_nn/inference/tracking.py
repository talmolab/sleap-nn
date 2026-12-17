"""Tracking integration for the new ``Predictor`` flow.

Wraps :class:`sleap_nn.tracking.tracker.Tracker` (and its post-processing
helpers ``cull_instances`` / ``connect_single_breaks``) as a value-typed
config + a labels-in / labels-out function. ``TrackerConfig.tracker`` selects the
tracker: ``"classic"`` (the default, the tracker above) or one of the modern MOT
trackers of :mod:`sleap_nn.tracking.mot` (SORT, DeepSORT, StrongSORT, ByteTrack,
BoT-SORT, OC-SORT, Deep OC-SORT), which share the same labels-in / labels-out
contract and the same per-video track naming.

Why a config: keeps :class:`~sleap_nn.inference.predictor.Predictor`
picklable and lets the CLI / factory layer build the tracking
configuration once and forward it as plain data, the same shape as
``FilterConfig`` from PR 8.

Why labels-in / labels-out: the tracker is stateful across frames and
operates on ``sio.PredictedInstance`` objects, so the natural seam is
*after* :meth:`Predictor.to_labels` converts ``Outputs`` to
``LabeledFrame``s. ``apply_tracking`` builds a fresh ``Tracker`` per
video (no shared state across ``predict()`` invocations, or across the
videos of one ``Labels``), runs it in ``(video, frame_idx)`` order, and
tracks the given ``Labels`` in place, so every field it does not track
(the other carrier, ROIs, suggestions, ...) passes through untouched.

What this does NOT cover:

* ``--stream-to-file`` + ``--tracking`` — still a UsageError. End-of-
  stream post-processing (``cull_instances`` / ``connect_single_breaks``)
  needs the full LabeledFrame list, which defeats streaming.
* Pre-tracking filter knobs (``filter_max_overlap_*`` /
  ``filter_min_node_count`` / ``filter_min_*_score``) — these run as a
  separate stage in legacy ``run_inference`` and aren't routed through
  the new flow yet. The CLI predicate keeps falling through to legacy
  when those flags are set.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

import attrs
from loguru import logger

import numpy as np
import sleap_io as sio

from sleap_nn.tracking.mot import APPEARANCE_TRACKERS, VECTOR_REQUIRED_TRACKERS
from sleap_nn.tracking.mot.detections import has_usable_embedding
from sleap_nn.tracking.mot.params import MOT_TRACKER_NAMES, MOTParams
from sleap_nn.tracking.utils import box_area, is_bounding_box

# Default candidate window. Mask tracking uses a larger default than the
# pose/centroid default because bottom-up segmentation is over-segmented (a
# momentarily over-split or missed instance must survive more frames to keep its
# identity); the cropped mask-IoU (`MaskFeature`) makes the larger window cheap.
DEFAULT_WINDOW_SIZE = 5
DEFAULT_MASK_WINDOW_SIZE = 25

# The tracker families `TrackerConfig.tracker` selects: the classic
# (candidate-window) tracker, then the modern MOT trackers.
CLASSIC_TRACKER = "classic"
TRACKER_NAMES = (CLASSIC_TRACKER,) + MOT_TRACKER_NAMES

# `labels.provenance` key holding what a MOT / identity-linking run resolved (see
# `apply_tracking`).
TRACKING_PROVENANCE_KEY = "tracking"

# TrackerConfig options that only the MOT trackers read (`link_tracklets` is
# shared: it also runs identity linking after the classic tracker).
MOT_ONLY_OPTIONS = (
    "track_buffer",
    "min_hits",
    "track_high_threshold",
    "track_low_threshold",
    "new_track_threshold",
    "min_match_similarity",
    "appearance_threshold",
    "mot_params",
)

# The `mot_params` keys the classic tracker reads -- only with `link_tracklets`,
# and only through its identity linking: the clock the linker counts steps in and
# the animal size (e.g. for a centroid-only model the calibration cannot size).
# Every other `mot_params` key is MOT-only.
CLASSIC_LINKING_MOT_PARAMS = ("time_base", "body_size")

# TrackerConfig options that only the classic tracker reads; a MOT tracker refuses
# any of them away from its default (they would be silently ignored).
# `features` / `scoring_method` / `candidates_method` are checked separately.
CLASSIC_ONLY_OPTIONS = (
    "window_size",
    "min_new_track_points",
    "min_match_points",
    "scoring_reduction",
    "robust_best_instance",
    "appearance_weight",
    "euclidean_scale",
    "track_matching_method",
    "use_flow",
    "of_img_scale",
    "of_window_size",
    "of_max_levels",
    "use_kalman",
    "kf_track_features",
    "kf_init_frame_count",
    "kf_node_indices",
    "kf_reset_gap_size",
    "tracking_target_instance_count",
    "tracking_pre_cull_to_target",
    "tracking_pre_cull_iou_threshold",
    "tracking_clean_instance_count",
    "tracking_clean_iou_threshold",
    "post_connect_single_breaks",
)

# CLI flag of a TrackerConfig option, where the names differ (for messages).
_OPTION_FLAGS = {"window_size": "tracking_window_size", "mot_params": "mot_param"}

# `--scoring_method` -> MOT geometric similarity (`MOTParams.similarity`).
_MOT_SIMILARITY = {"oks": "oks", "iou": "iou", "euclidean_dist": "centroid"}

# `--features` values a MOT tracker honors: they pick the carrier.
_MOT_FEATURES = ("keypoints", "masks", "bboxes")


def _flag(name: str) -> str:
    """``--<cli flag>`` of a TrackerConfig option."""
    return "--" + _OPTION_FLAGS.get(name, name)


def _check_tracker(instance, attribute, value) -> None:
    if value not in TRACKER_NAMES:
        raise ValueError(
            f"tracker must be one of {list(TRACKER_NAMES)}, got {value!r}."
        )


def _check_optional_unit(instance, attribute, value) -> None:
    if value is not None and not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{attribute.name} must be in [0, 1], got {value!r}.")


def _check_optional_min(minimum: int):
    def _validator(instance, attribute, value) -> None:
        if value is not None and int(value) < minimum:
            raise ValueError(f"{attribute.name} must be >= {minimum}, got {value!r}.")

    return _validator


def _convert_appearance_threshold(value: Any) -> Optional[Union[float, str]]:
    """``None`` (preset), ``"auto"`` or a minimum cosine similarity in ``[-1, 1]``."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return "auto"
        try:
            value = float(value)
        except ValueError:
            raise ValueError(
                "appearance_threshold must be 'auto' or a cosine similarity in "
                f"[-1, 1], got {value!r}."
            ) from None
    value = float(value)
    if not -1.0 <= value <= 1.0:
        raise ValueError(
            "appearance_threshold must be 'auto' or a cosine similarity in [-1, 1], "
            f"got {value!r}."
        )
    return value


def _convert_mot_params(value: Any) -> Optional[dict]:
    """Copy a ``{MOTParams field: value}`` override dict, checking its keys."""
    if value is None:
        return None
    value = dict(value)
    if not value:
        return None
    valid = (set(MOTParams.field_names()) - {"tracker"}) | {"preset"}
    unknown = sorted(set(value) - valid)
    if unknown:
        raise ValueError(
            f"Unknown MOT parameter(s) {unknown} in mot_params; valid parameters "
            f"are {sorted(valid)}."
        )
    return value


def _optional_bool(value: Any) -> Optional[bool]:
    """``None`` (derive the flag) stays ``None``; anything else becomes a bool."""
    return None if value is None else bool(value)


# The `*_explicit` flags of `TrackerConfig`: option name -> the option's default.
# Unset (`None`), a flag is DERIVED from the current values on every read (see
# `TrackerConfig._derived_explicit`), so `attrs.evolve` re-derives it for the
# evolved tracker / values instead of copying a stale one.
_EXPLICIT_FLAGS = {
    "scoring_method": "oks",
    "features": "keypoints",
    "candidates_method": "fixed_window",
}


@attrs.frozen(eq=False)
class TrackerConfig:
    """Frozen value type capturing every knob ``run_tracker`` exposes.

    Mirrors :func:`sleap_nn.tracking.tracker.run_tracker`'s signature.
    Picklable so it can sit on :class:`Predictor` without compromising
    the picklability contract from PR 2.

    ``tracker`` selects the tracker family. ``"classic"`` (the default) reads the
    candidate-window options; a modern MOT tracker (:data:`MOT_TRACKER_NAMES`)
    reads the MOT options (``None`` = the tracker's preset, see
    :meth:`~sleap_nn.tracking.mot.params.MOTParams.for_tracker`) plus the shared
    ``max_tracks`` (the known animal count: closed-set identity linking),
    ``oks_stddev`` (``None`` = the MOT default), ``scoring_method`` (when
    explicit: ``oks`` / ``iou`` / ``euclidean_dist`` -> ``centroid`` similarity)
    and ``features`` (``keypoints`` / ``masks`` / ``bboxes``: the carrier). Every
    option of the other family must stay at its default (see
    :func:`validate_mot_config`).
    ``link_tracklets`` runs identity linking after either family.
    """

    # Tracker.from_config kwargs ────────────────────────────────────────
    window_size: int = DEFAULT_WINDOW_SIZE
    min_new_track_points: int = 0
    candidates_method: str = "fixed_window"
    min_match_points: int = 0
    features: str = "keypoints"
    scoring_method: str = "oks"
    scoring_reduction: str = "mean"
    robust_best_instance: float = 1.0
    oks_stddev: Optional[float] = None
    appearance_weight: float = 0.0
    euclidean_scale: Optional[float] = None
    track_matching_method: str = "hungarian"
    max_tracks: Optional[int] = None
    use_flow: bool = False
    of_img_scale: float = 1.0
    of_window_size: int = 21
    of_max_levels: int = 3
    use_kalman: bool = False
    kf_track_features: str = "centroid"
    kf_init_frame_count: int = 10
    kf_node_indices: Optional[list] = None
    kf_reset_gap_size: int = 5

    # Pre-tracking cull (consumed by Tracker.from_config) ───────────────
    tracking_target_instance_count: Optional[int] = None
    tracking_pre_cull_to_target: int = 0
    tracking_pre_cull_iou_threshold: float = 0.0

    # Post-tracking cleanup (handled in apply_tracking) ─────────────────
    tracking_clean_instance_count: int = 0
    tracking_clean_iou_threshold: float = 0.0
    post_connect_single_breaks: bool = False

    # Tracker family ─────────────────────────────────────────────────────
    # "classic" or a MOT tracker name.
    tracker: str = attrs.field(default=CLASSIC_TRACKER, validator=_check_tracker)

    # Single-node (centroid) / segmentation (mask) default resolution ───
    # Stored privately; read through the `scoring_method_explicit` /
    # `features_explicit` / `candidates_method_explicit` properties (the
    # constructor keywords keep those public names). True means the user
    # explicitly chose ``scoring_method`` / ``features`` / ``candidates_method``.
    # The CLI sets these False when the corresponding flag was left at its
    # sentinel, which lets ``apply_tracking`` substitute task-appropriate
    # defaults: ``euclidean_dist``/``centroids`` for a 1-node skeleton, and
    # ``mask_iou``/``masks`` for a bottom-up segmentation (mask-only) model.
    # ``candidates_method_explicit`` lets mask mode default the candidate maker to
    # ``local_queues`` (far better identity on over-segmented masks than the
    # ``fixed_window`` default) unless the user explicitly chose a method. Left
    # unset (``None``), each is derived from the CURRENT values on every read:
    # always explicit for the classic tracker (direct constructors keep their
    # behavior); for a MOT tracker, explicit only when the option differs from its
    # default, so ``TrackerConfig(tracker="sort")`` gets the preset similarity /
    # carrier rather than the classic tracker's ``oks`` / ``keypoints``. Derived on
    # read, not at construction, so ``attrs.evolve`` (which copies the stored
    # ``None``) re-derives them for the evolved tracker and values.
    _scoring_method_explicit: Optional[bool] = attrs.field(
        default=None, converter=_optional_bool, alias="scoring_method_explicit"
    )
    _features_explicit: Optional[bool] = attrs.field(
        default=None, converter=_optional_bool, alias="features_explicit"
    )
    _candidates_method_explicit: Optional[bool] = attrs.field(
        default=None, converter=_optional_bool, alias="candidates_method_explicit"
    )

    # Modern MOT trackers (tracker != "classic") ──────────────────────────
    # `None` = the tracker's preset. Thresholds are scores / similarities in
    # [0, 1]; `appearance_threshold` is a minimum cosine or "auto" (calibrated per
    # video). `mot_params` holds `MOTParams` overrides (`--mot_param KEY=VALUE`,
    # `preset` included).
    track_buffer: Optional[int] = attrs.field(
        default=None, validator=_check_optional_min(0)
    )
    min_hits: Optional[int] = attrs.field(
        default=None, validator=_check_optional_min(1)
    )
    track_high_threshold: Optional[float] = attrs.field(
        default=None, validator=_check_optional_unit
    )
    track_low_threshold: Optional[float] = attrs.field(
        default=None, validator=_check_optional_unit
    )
    new_track_threshold: Optional[float] = attrs.field(
        default=None, validator=_check_optional_unit
    )
    min_match_similarity: Optional[float] = attrs.field(
        default=None, validator=_check_optional_unit
    )
    appearance_threshold: Optional[Union[float, str]] = attrs.field(
        default=None, converter=_convert_appearance_threshold
    )
    # Identity linking (long-term identity memory) at the end of each video;
    # works after the classic tracker too (which then also reads the
    # CLASSIC_LINKING_MOT_PARAMS keys of `mot_params`).
    link_tracklets: bool = False
    mot_params: Optional[dict] = attrs.field(
        default=None, converter=_convert_mot_params
    )

    def _derived_explicit(self, name: str) -> bool:
        """Whether ``name`` counts as explicitly chosen (see the ``*_explicit`` flags)."""
        stored = getattr(self, f"_{name}_explicit")
        if stored is not None:
            return stored
        return self.tracker == CLASSIC_TRACKER or (
            getattr(self, name) != _EXPLICIT_FLAGS[name]
        )

    @property
    def scoring_method_explicit(self) -> bool:
        """Whether ``scoring_method`` was chosen explicitly (else it is re-resolved)."""
        return self._derived_explicit("scoring_method")

    @property
    def features_explicit(self) -> bool:
        """Whether ``features`` was chosen explicitly (else it is re-resolved)."""
        return self._derived_explicit("features")

    @property
    def candidates_method_explicit(self) -> bool:
        """Whether ``candidates_method`` was chosen explicitly (else re-resolved)."""
        return self._derived_explicit("candidates_method")

    @property
    def is_mot(self) -> bool:
        """Whether a modern MOT tracker (not the classic tracker) runs."""
        return self.tracker != CLASSIC_TRACKER

    @property
    def runs_linking(self) -> bool:
        """Whether identity linking runs at the end of each video.

        ``link_tracklets`` (either tracker family), or for a MOT tracker a known
        ``max_tracks`` (closed-set linking) -- given as an option or in
        ``mot_params``, mirroring :attr:`MOTParams.link
        <sleap_nn.tracking.mot.params.MOTParams.link>` without resolving the
        parameters (which can raise).
        """
        if self.link_tracklets:
            return True
        if not self.is_mot:
            return False
        overrides = self.mot_params or {}
        return (
            self.max_tracks is not None
            or bool(overrides.get("link_tracklets"))
            or overrides.get("max_tracks") is not None
        )

    @property
    def uses_appearance(self) -> bool:
        """Whether the run reads the detections' appearance (re-ID) vectors.

        Classic: ``features="embeddings"`` or an ``appearance_weight`` blend. MOT:
        an appearance tracker, or identity linking (:attr:`runs_linking`: also
        when requested through ``mot_params``), which uses vectors where they are
        present.
        """
        if self.is_mot:
            return self.tracker in APPEARANCE_TRACKERS or self.runs_linking
        return self.features == "embeddings" or self.appearance_weight > 0.0

    @property
    def follows_vector_carrier(self) -> bool:
        """Whether the tracked carrier is the one holding the appearance vectors.

        Classic: ``features="embeddings"``. MOT: an appearance tracker whose
        ``features`` were not chosen explicitly. Otherwise the carrier follows
        the geometry (:func:`resolve_tracked_carrier`).
        """
        if self.is_mot:
            return self.tracker in APPEARANCE_TRACKERS and not self.features_explicit
        return self.features == "embeddings"

    @property
    def requires_vectors(self) -> bool:
        """Whether a run without any appearance vector is refused.

        Classic: ``features="embeddings"`` or ``appearance_weight > 0``. MOT: the
        appearance trackers (deepsort, strongsort, botsort, deepocsort); for
        deepsort / strongsort the TRACKED carrier must hold them, botsort /
        deepocsort only warn when the vectors ride on the other carrier.
        """
        if self.is_mot:
            return self.tracker in APPEARANCE_TRACKERS
        return self.features == "embeddings" or self.appearance_weight > 0.0


# The detection carriers of a ``LabeledFrame``: pose instances (``lf.instances``),
# segmentation masks (``lf.masks``) and bounding boxes (``lf.bboxes``: a box
# detector's output, or boxes the user labeled). A box linked to a pose
# (``bbox.instance``) is never tracked on its own: it takes its pose's track
# (:func:`_inherit_pose_tracks`), so only the UNLINKED boxes form the box carrier.
POSE_CARRIER = "pose"
MASK_CARRIER = "mask"
BBOX_CARRIER = "bbox"

# `--features` value naming each carrier (for messages and way-outs).
_CARRIER_FEATURES = {
    POSE_CARRIER: "keypoints",
    MASK_CARRIER: "masks",
    BBOX_CARRIER: "bboxes",
}

# Warn when at least this fraction of the tracked carrier's detections carries no
# appearance vector: under appearance-only tracking each such detection can never
# match and spawns a fresh track; under a blend it silently falls back to geometry.
MISSING_VECTOR_WARN_FRACTION = 0.1


@attrs.frozen
class CarrierCounts:
    """How many detections each carrier holds, and how many of them qualify.

    A ``.slp`` can hold both carriers at once -- top-down segmentation and SAM output
    are poses with linked masks -- so "which carrier?" questions (where are the
    appearance vectors? which carrier was tracked?) are answered by COUNTING, never
    by "any detection anywhere": a single stray mask or vector must not flip a whole
    file. Built by :func:`count_carriers` with the qualifying predicate of the
    question being asked (:func:`embedding_carriers` for appearance vectors).
    """

    n_pose: int = 0
    n_mask: int = 0
    n_pose_with: int = 0
    n_mask_with: int = 0
    # Unlinked bounding boxes (the box carrier); counted only on request (see
    # `count_carriers(include_boxes=...)`), so they stay 0 for the callers that
    # only know the pose and mask carriers.
    n_bbox: int = 0
    n_bbox_with: int = 0

    def total(self, carrier: str) -> int:
        """Detections on ``carrier``."""
        if carrier == BBOX_CARRIER:
            return self.n_bbox
        return self.n_mask if carrier == MASK_CARRIER else self.n_pose

    def n_with(self, carrier: str) -> int:
        """Qualifying detections on ``carrier``."""
        if carrier == BBOX_CARRIER:
            return self.n_bbox_with
        return self.n_mask_with if carrier == MASK_CARRIER else self.n_pose_with

    @property
    def dominant(self) -> Optional[str]:
        """The carrier holding the MOST qualifying detections; ``None`` if none holds any.

        Ties go to the pose carrier, the one every tracker option supports (the
        cull/clean/connect and motion-model options are pose-only), then to masks.
        """
        ranked = [
            (self.n_pose_with, POSE_CARRIER),
            (self.n_mask_with, MASK_CARRIER),
            (self.n_bbox_with, BBOX_CARRIER),
        ]
        best_n, best = max(ranked, key=lambda r: r[0])  # First of a tie wins.
        return best if best_n else None


def count_carriers(
    labels: sio.Labels,
    predicate: Callable[[object], bool],
    include_boxes: bool = False,
) -> CarrierCounts:
    """Count each carrier's detections, and those satisfying ``predicate``.

    Args:
        labels: Labels to scan (every frame's ``instances`` and ``masks``, and with
            ``include_boxes`` its unlinked ``bboxes``).
        predicate: ``detection -> bool``, e.g. "carries an appearance vector"
            (:func:`embedding_carriers`) or "carries a track".
        include_boxes: Also count the box carrier (the unlinked bounding boxes).
            Off by default: the callers outside tracking (identity evaluation, the
            embedding carrier choice) only know the pose and mask carriers.
    """
    n_pose = n_mask = n_pose_with = n_mask_with = n_bbox = n_bbox_with = 0
    for lf in labels.labeled_frames:
        for inst in lf.instances:
            n_pose += 1
            n_pose_with += bool(predicate(inst))
        for m in getattr(lf, "masks", None) or []:
            n_mask += 1
            n_mask_with += bool(predicate(m))
        if include_boxes:
            for b in _unlinked_boxes(lf):
                n_bbox += 1
                n_bbox_with += bool(predicate(b))
    return CarrierCounts(
        n_pose=n_pose,
        n_mask=n_mask,
        n_pose_with=n_pose_with,
        n_mask_with=n_mask_with,
        n_bbox=n_bbox,
        n_bbox_with=n_bbox_with,
    )


def _unlinked_boxes(lf: sio.LabeledFrame) -> list:
    """The bounding boxes of ``lf`` not linked to a pose: the box carrier's detections.

    A box linked to a pose instance (``bbox.instance``) takes its pose's track
    instead of being tracked (:func:`_inherit_pose_tracks`).
    """
    return [
        b
        for b in getattr(lf, "bboxes", None) or []
        if getattr(b, "instance", None) is None
    ]


def _has_unlinked_boxes(labels: sio.Labels) -> bool:
    """Whether any frame holds a bounding box that is not linked to a pose."""
    return any(_unlinked_boxes(lf) for lf in labels.labeled_frames)


def _needs_pose_carrier(config: TrackerConfig) -> bool:
    """Whether ``config`` (classic tracker) sets an option that only works on poses.

    The motion models and the cull/clean/connect options read keypoints. An
    appearance blend and identity linking read the tracked object's own re-ID
    vector, which the embedding model puts on the pose and not on its box.
    """
    return bool(
        config.use_flow
        or config.use_kalman
        or _uses_pose_cleanup(config)
        or config.appearance_weight > 0.0
        or config.link_tracklets
    )


def _has_boxes_to_track(
    labels: sio.Labels, config: TrackerConfig, has_predicted_instances: bool
) -> bool:
    """Whether ``labels`` hold boxes this run can track.

    The ``has_boxes`` of :func:`resolve_tracked_carrier`.
    ``features="bboxes"`` uses every box, linked to a pose or not. On labels with
    predicted poses, the classic tracker keeps tracking the poses themselves when an
    option needs them (:func:`_needs_pose_carrier`). Otherwise only boxes not linked
    to a pose count.
    """
    if config.features != "bboxes":
        return _has_unlinked_boxes(labels)
    if not any(getattr(lf, "bboxes", None) for lf in labels.labeled_frames):
        return False
    if not config.is_mot and has_predicted_instances and _needs_pose_carrier(config):
        logger.info(
            "--features bboxes: an option of this run works on poses only, so the "
            "poses are tracked by the box around their visible nodes, and the boxes "
            "in the labels are not used."
        )
        return False
    return True


def _has_embedding(detection) -> bool:
    """Whether ``detection`` carries a USABLE appearance vector.

    The trackers' own rule (:func:`~sleap_nn.tracking.mot.detections.has_usable_embedding`:
    present, non-empty, finite, non-zero norm), so the up-front checks count the
    vectors the trackers will actually use: a NaN or all-zero vector is missing.
    """
    return has_usable_embedding(detection)


def embedding_carriers(labels: sio.Labels) -> CarrierCounts:
    """Where the appearance (re-ID) vectors are, per carrier.

    Every carrier -- pose ``Instance`` / ``PredictedInstance``,
    ``PredictedSegmentationMask`` and ``BoundingBox`` -- holds a vector in the
    single ``identity_embedding`` slot (sleap-io #535). :func:`apply_tracking`
    routes ``features="embeddings"`` to :attr:`CarrierCounts.dominant`, and checks
    that the carrier an ``appearance_weight`` blend tracks actually holds vectors.
    """
    return count_carriers(labels, _has_embedding, include_boxes=True)


def resolve_tracked_carrier(
    features: Optional[str],
    has_masks: bool,
    has_predicted_instances: bool,
    has_boxes: bool = False,
) -> str:
    """The carrier :func:`apply_tracking` tracks by geometry.

    In order:

    - the boxes (``lf.bboxes``) for ``features="bboxes"`` when the labels hold boxes;
    - the masks (``lf.masks``) when the labels hold masks and either no predicted
      pose or ``features="masks"``;
    - the boxes when the labels hold unlinked boxes and no predicted pose (a box
      detector's output, or boxes the user labeled);
    - the poses otherwise.

    Tracking the boxes tracks every animal once, poses included: by its box when it
    has one, else by the box around its pose (:func:`_box_detections`).

    ``features="bboxes"`` on labels WITHOUT boxes keeps its historical meaning:
    the poses are tracked, scored by the box around their visible nodes.

    It is also the carrier an ``appearance_weight`` blend reads its vectors from.
    (``features="embeddings"`` instead follows the vectors to the carrier holding
    more of them.)

    Args:
        features: The tracker's ``features``.
        has_masks: Whether any frame holds a mask.
        has_predicted_instances: Whether any frame holds a predicted pose.
        has_boxes: Whether any frame holds a bounding box to track
            (:func:`_has_boxes_to_track`).
    """
    if has_boxes and features == "bboxes":
        return BBOX_CARRIER
    if has_masks and (not has_predicted_instances or features == "masks"):
        return MASK_CARRIER
    if has_boxes and not has_predicted_instances:
        return BBOX_CARRIER
    return POSE_CARRIER


def _uses_pose_cleanup(config: TrackerConfig) -> bool:
    """Whether ``config`` asks for the pose-only cull/clean/connect options."""
    return bool(
        config.tracking_pre_cull_to_target
        or config.tracking_clean_instance_count
        or config.post_connect_single_breaks
    )


def resolve_mask_tracking_options(config: TrackerConfig) -> "tuple[str, str]":
    """``(features, scoring_method)`` for tracking the mask carrier by geometry.

    Unset (non-explicit) options resolve to ``masks`` / ``mask_iou``.

    Raises:
        ValueError: An explicit option mask tracking cannot honor: another
            ``features`` / ``scoring_method``, a motion model, or a pose
            cull/clean/connect option.
    """
    scoring_method = (
        config.scoring_method if config.scoring_method_explicit else "mask_iou"
    )
    features = config.features if config.features_explicit else "masks"
    if features != "masks" or scoring_method != "mask_iou":
        raise ValueError(
            "Tracking a bottom-up segmentation (mask-only) model requires "
            "features='masks' and scoring_method='mask_iou' (got features="
            f"{features!r}, scoring_method={scoring_method!r}). "
            "Leave --features/--scoring_method unset to auto-select them."
        )
    # Motion models and pose-shaped cull/clean ops are out of MVP scope for
    # masks (they call .numpy()/same_pose_as on keypoint instances). Fail
    # fast with a clear message rather than crash mid-stream.
    if config.use_flow or config.use_kalman:
        raise ValueError(
            "Mask tracking does not support motion models "
            "(--use_flow/--use_kalman); they are out of scope for the "
            "segmentation tracker MVP."
        )
    if _uses_pose_cleanup(config):
        raise ValueError(
            "Mask tracking does not support the instance cull/clean/connect "
            "options (tracking_pre_cull_to_target / "
            "tracking_clean_instance_count / post_connect_single_breaks); "
            "these operate on keypoint poses, not masks."
        )
    return features, scoring_method


def resolve_bbox_tracking_options(config: TrackerConfig) -> "tuple[str, str]":
    """``(features, scoring_method)`` for tracking the box carrier by geometry.

    Unset (non-explicit) options resolve to ``bboxes`` / ``iou``: the boxes are
    scored by their own overlap, not by a box computed from a pose.

    Raises:
        ValueError: An explicit option box tracking cannot honor: another
            ``features`` / ``scoring_method``, a motion model, or a pose
            cull/clean/connect option.
    """
    scoring_method = config.scoring_method if config.scoring_method_explicit else "iou"
    features = config.features if config.features_explicit else "bboxes"
    if features != "bboxes" or scoring_method != "iou":
        raise ValueError(
            "Tracking bounding boxes (a box detector's output, or labeled boxes) "
            "requires features='bboxes' and scoring_method='iou' (got features="
            f"{features!r}, scoring_method={scoring_method!r}). "
            "Leave --features/--scoring_method unset to auto-select them."
        )
    if config.use_flow or config.use_kalman:
        raise ValueError(
            "Bounding-box tracking does not support the classic tracker's motion "
            "models (--use_flow/--use_kalman), which shift keypoints. The MOT "
            "trackers (--tracker sort / bytetrack / ocsort / ...) have a Kalman "
            "motion model built for boxes."
        )
    if _uses_pose_cleanup(config):
        raise ValueError(
            "Bounding-box tracking does not support the instance cull/clean/connect "
            "options (tracking_pre_cull_to_target / tracking_clean_instance_count / "
            "post_connect_single_breaks); these operate on keypoint poses, not "
            "boxes."
        )
    return features, scoring_method


def check_embedding_mask_tracking_options(config: TrackerConfig) -> None:
    """Refuse the pose-only options for appearance-only tracking of masks.

    Raises:
        ValueError: ``config`` sets a pose cull/clean/connect option.
    """
    if _uses_pose_cleanup(config):
        raise ValueError(
            "Embedding tracking on segmentation masks does not support the pose "
            "cull/clean/connect options (tracking_pre_cull_to_target / "
            "tracking_clean_instance_count / post_connect_single_breaks)."
        )


def appearance_blend_way_out(vector_carrier: str) -> str:
    """How to make an ``appearance_weight`` blend read vectors on ``vector_carrier``.

    For a blend that tracks the other carrier, whose detections carry no vector.
    """
    if vector_carrier == BBOX_CARRIER:
        return (
            "Track the boxes instead (`--features bboxes`, blending appearance "
            "into box IoU), or track by appearance alone (`--features "
            "embeddings`, which follows the vectors to their carrier)."
        )
    if vector_carrier == MASK_CARRIER:
        return (
            "Track the masks instead (`--features masks`, blending appearance "
            "into mask IoU), or track by appearance alone (`--features "
            "embeddings`, which follows the vectors to their carrier)."
        )
    return (
        "Track the poses instead (a pose `--features`, e.g. "
        "`keypoints`), or track by appearance alone (`--features "
        "embeddings`, which follows the vectors to their carrier)."
    )


def check_tracking_plan(
    config: TrackerConfig,
    *,
    has_masks: bool,
    has_predicted_instances: bool,
    vector_carrier: Optional[str],
    vectors_from: str = "",
    vectors_kept: bool = False,
    has_boxes: bool = False,
) -> None:
    """Raise what :func:`apply_tracking` will raise, before the labels are tracked.

    For the routes that run a detection stack and/or an embedding pass before they
    track: the carriers the labels will hold and the carrier the vectors will be on
    are known (or predictable) beforehand, so the carrier rules of
    :func:`apply_tracking` can fail first instead of after minutes of inference.
    Checks, in :func:`apply_tracking`'s order: an explicit ``features`` naming a
    carrier the labels will not hold, the options that tracking the mask carrier
    cannot honor, then an ``appearance_weight`` blend whose tracked carrier will
    hold no vector (a silent no-op: it reads only the tracked detections' own
    vectors), and identity linking as the only reader of vectors that will ride
    on the other carrier (the embedding pass would be wasted).

    Args:
        config: The tracker configuration.
        has_masks: Whether the labels will hold masks.
        has_predicted_instances: Whether they will hold predicted poses.
        vector_carrier: The carrier the appearance vectors will be on, or ``None``
            when that is not known yet (the carrier checks that need it are then
            left to :func:`apply_tracking`).
        vectors_from: Why the vectors land on ``vector_carrier``, for the message.
        vectors_kept: Whether the vectors persist in the output
            (``--save_embeddings slp``). Identity linking that cannot read them
            then is not refused (they are not wasted); :func:`apply_tracking`
            warns instead.
        has_boxes: Whether the labels will hold bounding boxes not linked to a
            pose (a box detector's output).

    Raises:
        ValueError: The plan cannot be tracked.
    """
    _check_explicit_carrier(
        config,
        has_masks=has_masks,
        has_predicted_instances=has_predicted_instances,
        has_boxes=has_boxes,
    )
    if config.is_mot:
        _check_mot_tracking_plan(
            config,
            has_masks=has_masks,
            has_predicted_instances=has_predicted_instances,
            vector_carrier=vector_carrier,
            vectors_from=vectors_from,
            vectors_kept=vectors_kept,
            has_boxes=has_boxes,
        )
        return
    if config.follows_vector_carrier:
        # Appearance alone follows the vectors to their carrier.
        if vector_carrier in (MASK_CARRIER, BBOX_CARRIER):
            check_embedding_mask_tracking_options(config)
        return
    tracked = resolve_tracked_carrier(
        config.features, has_masks, has_predicted_instances, has_boxes
    )
    if tracked == MASK_CARRIER:
        resolve_mask_tracking_options(config)
    elif tracked == BBOX_CARRIER:
        resolve_bbox_tracking_options(config)
    if (
        config.appearance_weight > 0.0
        and vector_carrier is not None
        and vector_carrier != tracked
    ):
        why = f": {vectors_from}" if vectors_from else ""
        raise ValueError(
            f"appearance_weight={config.appearance_weight} would be a silent no-op. "
            f"Tracking follows the {tracked} carrier, but the appearance vectors "
            f"will be on the {vector_carrier} carrier{why}. The blend reads only the "
            f"tracked detections' own vectors. "
            f"{appearance_blend_way_out(vector_carrier)}"
        )
    if config.appearance_weight == 0.0:
        # Identity linking is then the only reader of the vectors.
        _check_linking_vectors_plan(
            config, tracked, vector_carrier, vectors_from, vectors_kept
        )


def _check_explicit_carrier(
    config: TrackerConfig,
    *,
    has_masks: bool,
    has_predicted_instances: bool,
    has_boxes: bool = False,
) -> None:
    """Refuse an explicit ``features`` naming a carrier the labels do not hold.

    Shared by :func:`check_tracking_plan` (before inference) and the MOT path of
    :func:`apply_tracking`. ``features="masks"`` with no mask is refused for both
    tracker families; an explicit ``features="keypoints"`` on labels holding masks
    but no predicted pose (which would silently track the masks) for a MOT tracker
    -- the classic tracker refuses it through :func:`resolve_mask_tracking_options`.

    Raises:
        ValueError: The carrier ``features`` asks for is not in the labels.
    """
    if not config.features_explicit:
        return
    if config.features == "masks" and not has_masks:
        raise ValueError(
            "--features masks asks to track the segmentation masks, but no frame "
            "holds a mask. Drop --features to track the pose instances."
        )
    if config.is_mot and config.features == "bboxes" and not has_boxes:
        # (The classic tracker keeps `--features bboxes` on poses: it then scores
        # each pose by the box around its visible nodes.)
        raise ValueError(
            "--features bboxes asks to track the bounding boxes, but no frame holds "
            "a box. Drop --features to track the pose instances."
        )
    if (
        config.is_mot
        and config.features == "keypoints"
        and has_masks
        and not has_predicted_instances
    ):
        raise ValueError(
            "--features keypoints asks to track the predicted pose instances, but no "
            "frame holds one (the labels hold segmentation masks). Drop --features, "
            "or pass --features masks, to track the masks."
        )
    if (
        config.is_mot
        and config.features == "keypoints"
        and has_boxes
        and not has_predicted_instances
    ):
        raise ValueError(
            "--features keypoints asks to track the predicted pose instances, but no "
            "frame holds one (the labels hold bounding boxes). Drop --features, "
            "or pass --features bboxes, to track the boxes."
        )


def _other_carrier(carrier: str, counts: Optional[CarrierCounts] = None) -> str:
    """The carrier other than ``carrier`` holding the most vectors (by ``counts``).

    Without ``counts`` (or when no other carrier holds any), the pose / mask
    counterpart: masks for the pose and box carriers, poses for the mask carrier.
    """
    others = [c for c in (POSE_CARRIER, MASK_CARRIER, BBOX_CARRIER) if c != carrier]
    if counts is not None:
        best = max(others, key=counts.n_with)  # First of a tie wins.
        if counts.n_with(best):
            return best
    return POSE_CARRIER if carrier == MASK_CARRIER else MASK_CARRIER


def _linking_vectors_way_out(vector_carrier: str) -> str:
    """How to make identity linking read vectors that ride on ``vector_carrier``."""
    flag = _CARRIER_FEATURES[vector_carrier]
    return f"Pass `--features {flag}` to track (and link) the carrier that holds them."


def _check_linking_vectors_plan(
    config: TrackerConfig,
    tracked: str,
    vector_carrier: Optional[str],
    vectors_from: str,
    vectors_kept: bool,
) -> None:
    """Refuse identity linking as the only reader of vectors on the other carrier.

    Linking reads only the tracked detections' own vectors, so it would link on
    spatial rules alone and the embedding pass that computed the vectors would be
    wasted. Allowed when the vectors are kept in the output (``vectors_kept``):
    :func:`apply_tracking` then warns.

    Raises:
        ValueError: The plan would compute vectors nothing reads.
    """
    if (
        not config.runs_linking
        or vectors_kept
        or vector_carrier is None
        or vector_carrier == tracked
    ):
        return
    why = f" ({vectors_from})" if vectors_from else ""
    raise ValueError(
        f"Identity linking reads the re-ID vectors of the tracked {tracked} "
        f"carrier, but the vectors will be on the {vector_carrier} carrier{why}: "
        "linking would use spatial rules alone and the embedding pass would be "
        f"wasted. {_linking_vectors_way_out(vector_carrier)} Or add "
        "--save_embeddings slp to keep the vectors anyway."
    )


def _vectors_elsewhere_message(
    config: TrackerConfig, tracked: str, vector_carrier: str, detail: str = ""
) -> str:
    """Why an appearance tracker cannot read vectors that ride on another carrier."""
    way_out = (
        "Drop --features so the tracker follows the vectors to their carrier, or "
        f"pass `--features {_CARRIER_FEATURES[vector_carrier]}`."
    )
    return (
        f"--tracker {config.tracker} associates by appearance, but it tracks the "
        f"{tracked} carrier (--features {config.features}) while the appearance "
        f"vectors are on the {vector_carrier} carrier{detail}. {way_out}"
    )


def _check_mot_tracking_plan(
    config: TrackerConfig,
    *,
    has_masks: bool,
    has_predicted_instances: bool,
    vector_carrier: Optional[str],
    vectors_from: str = "",
    vectors_kept: bool = False,
    has_boxes: bool = False,
) -> None:
    """The MOT half of :func:`check_tracking_plan` (see there for the arguments).

    Raises:
        ValueError: An option of the classic tracker, an invalid MOT parameter,
            (deepsort / strongsort) vectors that will not be on the tracked
            carrier, or identity linking as the only reader of such vectors.
    """
    validate_mot_config(config)
    tracked = resolve_tracked_carrier(
        config.features, has_masks, has_predicted_instances, has_boxes
    )
    if config.follows_vector_carrier and vector_carrier is not None:
        tracked = vector_carrier
    if (
        config.tracker in VECTOR_REQUIRED_TRACKERS
        and vector_carrier is not None
        and vector_carrier != tracked
    ):
        why = f" ({vectors_from})" if vectors_from else ""
        raise ValueError(
            _vectors_elsewhere_message(config, tracked, vector_carrier, why)
        )
    if not config.requires_vectors:
        # A geometry-only tracker: identity linking is the only reader.
        _check_linking_vectors_plan(
            config, tracked, vector_carrier, vectors_from, vectors_kept
        )


def resolve_mot_params(config: TrackerConfig) -> MOTParams:
    """The :class:`~sleap_nn.tracking.mot.params.MOTParams` a MOT config runs with.

    Starts from the tracker's preset (``mot_params["preset"]``, default
    ``"animal"``) and applies, on top, every MOT option that is set (``None`` =
    preset), the shared options (``max_tracks``; ``oks_stddev`` when set; an
    explicit ``scoring_method`` as the geometric similarity: ``oks`` -> ``oks``,
    ``iou`` -> ``iou``, ``euclidean_dist`` -> ``centroid``) and the
    ``mot_params`` overrides.

    Args:
        config: A configuration with ``tracker != "classic"``.

    Returns:
        The resolved, validated parameters.

    Raises:
        ValueError: The classic tracker, an option given both as a flag and in
            ``mot_params``, an unsupported ``scoring_method``, or an invalid
            value.
    """
    if not config.is_mot:
        raise ValueError("resolve_mot_params needs a MOT tracker, got 'classic'.")
    overrides = dict(config.mot_params or {})
    preset = overrides.pop("preset", "animal")
    similarity = None
    if config.scoring_method_explicit:
        if config.scoring_method not in _MOT_SIMILARITY:
            raise ValueError(
                f"--tracker {config.tracker} scores geometry by oks, iou or "
                f"euclidean_dist (--scoring_method), got {config.scoring_method!r}."
            )
        similarity = _MOT_SIMILARITY[config.scoring_method]
    named = {
        "track_buffer": config.track_buffer,
        "min_hits": config.min_hits,
        "track_high_threshold": config.track_high_threshold,
        "track_low_threshold": config.track_low_threshold,
        "new_track_threshold": config.new_track_threshold,
        "min_match_similarity": config.min_match_similarity,
        "appearance_threshold": config.appearance_threshold,
        "similarity": similarity,
        "oks_stddev": config.oks_stddev,
        "link_tracklets": True if config.link_tracklets else None,
        "max_tracks": config.max_tracks,
    }
    named = {k: v for k, v in named.items() if v is not None}
    twice = sorted(set(named) & set(overrides))
    if twice:
        raise ValueError(
            f"MOT parameter(s) {twice} given both as an option and in mot_params "
            "(--mot_param); give each once."
        )
    return MOTParams.for_tracker(config.tracker, preset=preset, **named, **overrides)


def validate_mot_config(config: TrackerConfig) -> None:
    """Refuse options the selected tracker family would silently ignore.

    For the classic tracker: any MOT-only option (``track_buffer``, ...,
    ``mot_params``; ``link_tracklets`` is shared, and with it ``mot_params`` may
    hold the :data:`CLASSIC_LINKING_MOT_PARAMS` keys its identity linking reads).
    For a MOT tracker: every
    classic-only option away from its default (the candidate window, the scoring
    knobs, motion models, ``appearance_weight``, the pre-cull / clean / connect
    cleanups -- identity linking covers what those do), ``features`` other than
    ``keypoints`` / ``masks``, an explicit ``candidates_method``, and the MOT
    parameters themselves (resolved with :func:`resolve_mot_params`).

    Also refuses ``oks_stddev`` (an option or a ``mot_params`` key) when the
    resolved similarity is not ``oks``: no other similarity reads it.

    Args:
        config: The tracker configuration.

    Raises:
        ValueError: Naming every offending option and the way out.
    """
    if not config.is_mot:
        set_mot = [
            name for name in MOT_ONLY_OPTIONS if getattr(config, name) is not None
        ]
        if (
            "mot_params" in set_mot
            and config.link_tracklets
            and set(config.mot_params) <= set(CLASSIC_LINKING_MOT_PARAMS)
        ):
            set_mot.remove("mot_params")
            classic_linking_params(config)  # Validates the values.
        if set_mot:
            raise ValueError(
                f"{', '.join(_flag(n) for n in set_mot)} only appl"
                f"{'ies' if len(set_mot) == 1 else 'y'} to the MOT trackers "
                f"(--tracker {' / '.join(MOT_TRACKER_NAMES)}); the classic "
                "tracker would ignore them. (--link_tracklets works with both; "
                "with it, the classic tracker's identity linking also reads "
                f"{' / '.join('--mot_param ' + k for k in CLASSIC_LINKING_MOT_PARAMS)}"
                ".)"
            )
        return

    fields = attrs.fields_dict(TrackerConfig)
    offenders = [
        name
        for name in CLASSIC_ONLY_OPTIONS
        if getattr(config, name) != fields[name].default
    ]
    if config.candidates_method_explicit or config.candidates_method != (
        fields["candidates_method"].default
    ):
        offenders.insert(0, "candidates_method")
    if offenders:
        hints = []
        if {"window_size", "candidates_method"} & set(offenders):
            hints.append("--track_buffer sets how long a lost track is kept")
        if {"use_flow", "use_kalman"} & set(offenders):
            hints.append("the MOT trackers have their own Kalman motion model")
        if "appearance_weight" in offenders:
            hints.append(
                "the appearance trackers (--tracker "
                f"{' / '.join(APPEARANCE_TRACKERS)}) use appearance"
            )
        if {
            "post_connect_single_breaks",
            "tracking_clean_instance_count",
            "tracking_pre_cull_to_target",
            "tracking_target_instance_count",
        } & set(offenders):
            hints.append(
                "identity linking (--link_tracklets, or --max_tracks N for a "
                "known animal count) replaces the cull / clean / connect cleanups"
            )
        raise ValueError(
            f"{', '.join(_flag(n) for n in offenders)} "
            f"{'is an option' if len(offenders) == 1 else 'are options'} of the "
            f"classic tracker; --tracker {config.tracker} would ignore "
            f"{'it' if len(offenders) == 1 else 'them'}."
            + (f" ({'; '.join(hints)}.)" if hints else "")
        )
    if config.features == "embeddings":
        raise ValueError(
            f"--features embeddings is the classic tracker's appearance-only mode; "
            f"with --tracker {config.tracker} use an appearance tracker instead "
            f"(--tracker {' / '.join(APPEARANCE_TRACKERS)})."
        )
    if (
        config.appearance_threshold is not None
        and config.tracker not in APPEARANCE_TRACKERS
    ):
        raise ValueError(
            f"--appearance_threshold only applies to the appearance trackers "
            f"(--tracker {' / '.join(APPEARANCE_TRACKERS)}); --tracker "
            f"{config.tracker} associates by geometry alone."
        )
    if config.features_explicit and config.features not in _MOT_FEATURES:
        raise ValueError(
            f"--tracker {config.tracker} takes --features keypoints, masks or bboxes "
            f"(the carrier to track), got {config.features!r}. Choose the geometric "
            "similarity with --scoring_method oks / iou / euclidean_dist."
        )
    # Resolves (and so validates) the MOT parameters, scoring_method included.
    params = resolve_mot_params(config)
    if (
        config.oks_stddev is not None or "oks_stddev" in (config.mot_params or {})
    ) and params.similarity != "oks":
        # Only the `oks` similarity reads it (`auto` never resolves to oks).
        raise ValueError(
            f"--oks_stddev only applies to OKS scoring (--scoring_method oks, or "
            f"--mot_param similarity=oks); --tracker {config.tracker} scores "
            f"geometry by {params.similarity!r} here"
            + (
                " (iou for multi-node poses and masks, centroid distance for "
                "single-node skeletons)"
                if params.similarity == "auto"
                else ""
            )
            + ", which would ignore it."
            + (
                " (In Python, scoring_method='oks' is the default value and counts "
                "only with scoring_method_explicit=True.)"
                if config.scoring_method == "oks" and not config.scoring_method_explicit
                else ""
            )
        )


def tracker_config_params(config: TrackerConfig) -> Dict[str, Any]:
    """``config`` as a JSON-safe dict for the ``tracking_config`` provenance record.

    The ``*_explicit`` flags are recorded under their public names, as resolved.
    For a classic run the MOT options are left out (all unset by
    :func:`validate_mot_config`), so a classic run's provenance is what it was
    before the MOT trackers existed; ``link_tracklets`` is kept when it ran, and
    so are the ``mot_params`` its identity linking read
    (:data:`CLASSIC_LINKING_MOT_PARAMS`). For a
    MOT run the classic-only options are left out (they are at their defaults and
    did not apply), and so are ``scoring_method`` / ``features`` when they were not
    chosen explicitly (the run used its preset similarity / carrier, recorded
    under ``provenance["tracking"]``).

    Args:
        config: The tracker configuration.

    Returns:
        ``attrs.asdict(config)`` with plain Python values (numpy scalars from an
        API sweep would make the saved provenance unserializable), minus the
        options of the other tracker family.
    """
    params = attrs.asdict(config)
    for name in _EXPLICIT_FLAGS:
        params.pop(f"_{name}_explicit", None)
        params[f"{name}_explicit"] = getattr(config, f"{name}_explicit")
    if not config.is_mot:
        params.pop("tracker", None)
        for name in MOT_ONLY_OPTIONS:
            if name == "mot_params" and config.link_tracklets and config.mot_params:
                continue
            params.pop(name, None)
        if not config.link_tracklets:
            params.pop("link_tracklets", None)
    else:
        for name in (*CLASSIC_ONLY_OPTIONS, "candidates_method"):
            params.pop(name, None)
        params.pop("candidates_method_explicit", None)
        for name in ("scoring_method", "features"):
            if not params.pop(f"{name}_explicit"):
                params.pop(name, None)
    return _json_safe(params)


def _json_safe(value: Any) -> Any:
    """Python-only, JSON-serializable copy of ``value``.

    sleap-io ``json.dumps`` the provenance with no ``default=``: numpy
    scalars/arrays become Python numbers/lists, tuples lists, non-finite floats
    ``None``, keys strings.
    """
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _box_of_pose(inst, linked: list):
    """The box that stands for ``inst`` among its ``linked`` boxes, or ``None``.

    A user box wins over a predicted one, then the higher score. A box without an
    area (or with NaN corners) cannot be matched, so it never stands for a pose.
    """
    usable = [b for b in linked if box_area(b) > 0]
    if not usable:
        return None
    return max(
        usable, key=lambda b: (not b.is_predicted, getattr(b, "score", None) or 0.0)
    )


def _box_detections(lf: sio.LabeledFrame) -> list:
    """Every animal of ``lf`` once, as ``(object to track, its pose or None)``.

    For tracking by boxes:

    - a pose with a linked box (``bbox.instance``): the box;
    - a pose without one: the pose, measured by the box around its visible nodes;
    - a box without a pose (a detection whose crop gave no pose): the box.

    The poses are those pose tracking would track (the user instances when the frame
    has any, else the predicted ones); likewise the unlinked boxes. Poses come first:
    when several detections start a track, the poses do so before the stray boxes.
    """
    linked: dict = {}
    for b in getattr(lf, "bboxes", None) or []:
        if getattr(b, "instance", None) is not None:
            linked.setdefault(id(b.instance), []).append(b)
    detections = []
    for inst in _objects_to_track(lf, POSE_CARRIER):
        box = _box_of_pose(inst, linked.get(id(inst), []))
        detections.append((inst if box is None else box, inst))
    detections.extend((b, None) for b in _objects_to_track(lf, BBOX_CARRIER))
    return detections


def _tracks_to_poses(lf: sio.LabeledFrame) -> None:
    """Give each pose tracked by its linked box the track of that box."""
    for obj, inst in _box_detections(lf):
        if inst is not None and obj is not inst:
            inst.track = obj.track
            inst.tracking_score = obj.tracking_score


def _objects_to_track(
    lf: sio.LabeledFrame, carrier: str, with_poses: bool = False
) -> list:
    """The detections of ``lf`` a tracker of ``carrier`` is given.

    Shared by the MOT pre-pass (``prepare``) and the tracking loop, so both see
    exactly the same objects. Masks: every mask of the frame. Poses: the user
    instances when the frame has any (the predicted ones are passed through
    untracked), else the predicted instances. Boxes: likewise among the boxes NOT
    linked to a pose -- the user boxes when the frame has any, else the predicted
    ones (a linked box takes its pose's track instead). With ``with_poses``, the
    boxes are those of :func:`_box_detections`: every animal once, poses included.
    """
    if carrier == MASK_CARRIER:
        return list(getattr(lf, "masks", None) or [])
    if carrier == BBOX_CARRIER and with_poses:
        return [obj for obj, _ in _box_detections(lf)]
    if carrier == BBOX_CARRIER:
        boxes = _unlinked_boxes(lf)
        user_boxes = [b for b in boxes if not b.is_predicted]
        return user_boxes if user_boxes else boxes
    if lf.has_user_instances:
        return list(lf.user_instances)
    return list(lf.predicted_instances)


def _order_frames(labels: sio.Labels) -> "tuple[list, list]":
    """Frames in ``(video, frame_idx)`` order, and split into one list per video.

    Returns:
        ``(ordered_lfs, per_video)``.
    """
    # Track in temporal order. The tracker is stateful across frames (sliding
    # candidate window + optional flow), so frames MUST be visited sorted by
    # (video, frame_idx) — legacy sorted frames (in the predictors'
    # _make_labeled_frames_from_generator) before tracking. Iterating
    # in raw ``labeled_frames`` submission order (e.g. for a .slp whose frames
    # are unordered, or multi-video) produces wrong track assignments
    # (#530 audit: tracking parity / track-only retrack ordering). Frames of a
    # video missing from ``labels.videos`` sort after the listed videos, as their
    # own video.
    video_rank = {id(v): i for i, v in enumerate(labels.videos)}
    for lf in labels.labeled_frames:
        video_rank.setdefault(id(lf.video), len(video_rank))
    ordered_lfs = sorted(
        labels.labeled_frames,
        key=lambda lf: (video_rank[id(lf.video)], lf.frame_idx),
    )
    per_video: list = []
    for lf in ordered_lfs:
        if per_video and per_video[-1][0].video is lf.video:
            per_video[-1].append(lf)
        else:
            per_video.append([lf])
    return ordered_lfs, per_video


def _finish_tracked_labels(labels: sio.Labels, ordered_lfs: list) -> None:
    """Frames in tracking order and a track catalog of the tracks they reference."""
    # The output IS the input: frames in tracking order, and a track catalog of
    # exactly the tracks the frames reference (tracks the tracker replaced are
    # dropped, as a freshly built Labels would). `reindex` because sleap-io caches
    # a per-track index keyed on frame count, which retracking leaves unchanged.
    labels.labeled_frames = ordered_lfs
    labels.tracks = []
    labels.update()
    labels.reindex()


# What a mask-carrier run does to the track a pose instance already had when the
# pose does not inherit one (see `_log_mask_inheritance`).
_STALE_POSE_TRACKS = {
    # Classic tracker: every pose not linked to exactly one tracked mask.
    "kept": "any track they already had is left as it was",
    # Classic + identity linking: linking can leave a linked mask untracked.
    "cleared_linked": (
        "a predicted pose linked to a mask this run left untracked loses the "
        "track it already had; any other pose keeps its track as it was"
    ),
    # MOT: unconfirmed masks stay untracked, and names restart at track_0.
    "cleared": (
        "every predicted pose loses the track it already had, so the output "
        "never mixes two runs' identities; user instances keep theirs"
    ),
}


def _log_mask_inheritance(
    n_poses_inherited: int, n_poses_mask_mode: int, stale: str = "kept"
) -> None:
    """Report how many poses of a mask-carrier run inherited their mask's track.

    Args:
        n_poses_inherited: Poses that inherited a mask's track.
        n_poses_mask_mode: Poses on the tracked frames.
        stale: Key of :data:`_STALE_POSE_TRACKS`: what happened to the track the
            other poses already had.
    """
    if not n_poses_mask_mode:
        return
    if n_poses_inherited:
        logger.info(
            f"Tracking the MASK carrier: {n_poses_inherited} pose instance(s) "
            "inherited the track of the mask linked to them."
        )
    n_left = n_poses_mask_mode - n_poses_inherited
    if n_left:
        logger.warning(
            f"Tracking the MASK carrier, but {n_left} pose instance(s) are not "
            "linked to exactly one tracked mask (`mask.instance`), or their mask "
            "was left untracked. They are carried through to the output "
            f"UNTRACKED by this run ({_STALE_POSE_TRACKS[stale]}) -- only the "
            "masks are tracked. Link each pose to its mask, or attach the "
            "appearance vectors to the pose instances if the poses are what "
            "should carry identity."
        )


def _clear_predicted_tracks(lf: sio.LabeledFrame) -> None:
    """Untrack every predicted pose of ``lf`` (user instances keep their tracks)."""
    for inst in lf.instances:
        if isinstance(inst, sio.PredictedInstance):
            inst.track = None
            inst.tracking_score = 0.0


def _drop_stale_tracking_record(labels: sio.Labels) -> None:
    """Remove an earlier run's ``provenance["tracking"]`` record, in place.

    The key always describes the LATEST tracking of the labels: a MOT /
    identity-linking run replaces it, any other run removes it. Callers that keep
    the input's lineage snapshot ``labels.provenance`` before tracking.
    """
    provenance = getattr(labels, "provenance", None)
    if isinstance(provenance, dict):
        provenance.pop(TRACKING_PROVENANCE_KEY, None)


def _video_records(labels: sio.Labels, entries: list) -> list:
    """Per-video provenance entries, keyed by each video's index in ``labels.videos``.

    Args:
        labels: The tracked labels (after :func:`_finish_tracked_labels`, so every
            tracked video is listed).
        entries: ``(video, record)`` pairs, in tracking order.

    Returns:
        ``[{"video": <labels.videos index or None>, "video_filename": ...,
        **record}, ...]``. Videos with no frame have no entry.
    """
    index = {id(v): i for i, v in enumerate(labels.videos)}
    out = []
    for video, entry in entries:
        filename = getattr(video, "filename", None)
        if isinstance(filename, (list, tuple)):
            # An image sequence: named by its first image.
            filename = filename[0] if filename else None
        out.append(
            {
                "video": index.get(id(video)),
                "video_filename": None if filename is None else str(filename),
                **entry,
            }
        )
    return out


def classic_linking_params(config: TrackerConfig) -> Dict[str, Any]:
    """The MOT parameters the classic tracker's identity linking reads.

    ``{key: value}`` for every :data:`CLASSIC_LINKING_MOT_PARAMS` key: the
    ``mot_params`` override when given, else the :class:`MOTParams` default
    (``time_base="auto"``, ``body_size=None``: measured per video).

    Raises:
        ValueError: An invalid value (e.g. an unknown ``time_base`` or a
            non-positive ``body_size``).
    """
    overrides = {
        k: v
        for k, v in (config.mot_params or {}).items()
        if k in CLASSIC_LINKING_MOT_PARAMS and v is not None
    }
    params = MOTParams(tracker=MOT_TRACKER_NAMES[0], **overrides)
    return {k: getattr(params, k) for k in CLASSIC_LINKING_MOT_PARAMS}


def _link_tracked_video(
    video_lfs: list,
    carrier: str,
    track_objects: dict,
    max_tracks: Optional[int],
    time_base: str = "auto",
    body_size: Optional[float] = None,
    with_poses: bool = False,
) -> Dict[str, Any]:
    """Identity linking over one video tracked by the classic tracker, in place.

    Calibrates the video from its tracked detections and runs
    :func:`~sleap_nn.tracking.mot.linking.link_tracklets` with the MOT defaults
    (:class:`~sleap_nn.tracking.mot.params.MOTParams`), except ``time_base`` and
    ``body_size`` (:func:`classic_linking_params`), which reach both the
    calibration and the linker.

    Returns:
        ``{"calibration": ..., "linking": ...}`` for the provenance record.
    """
    from sleap_nn.tracking.mot.calibration import calibrate
    from sleap_nn.tracking.mot.detections import extract_detections
    from sleap_nn.tracking.mot.linking import link_tracklets

    defaults = {a.name: a.default for a in attrs.fields(MOTParams)}
    frames = [
        (lf.frame_idx, _objects_to_track(lf, carrier, with_poses)) for lf in video_lfs
    ]
    dets = [
        extract_detections(
            objs,
            frame_idx,
            carrier=carrier,
            box_padding=defaults["box_padding"],
            score_mode=defaults["score_mode"],
        )
        for frame_idx, objs in frames
    ]
    calibration = calibrate(
        dets,
        track_buffer=defaults["track_buffer"],
        gallery_size=defaults["gallery_size"],
        ema_alpha=defaults["ema_alpha"],
        time_base=time_base,
        body_size=body_size,
    )
    result = link_tracklets(
        frames,
        carrier=carrier,
        calibration=calibration,
        max_tracks=max_tracks,
        track_buffer=defaults["track_buffer"],
        swap_correction=defaults["link_swap_correction"],
        spatial_gate_frames=defaults["link_spatial_gate_frames"],
        box_padding=defaults["box_padding"],
        high_threshold=defaults["track_high_threshold"],
        score_mode=defaults["score_mode"],
        time_base=time_base,
        body_size=body_size,
        track_objects=track_objects,
    )
    return {"calibration": calibration.as_dict(), "linking": result.as_dict()}


def _check_mot_vectors(
    config: TrackerConfig, counts: CarrierCounts, carrier: str
) -> None:
    """The appearance-vector rules of a MOT run (on the labels' actual vectors).

    Raises:
        ValueError: An appearance tracker with no vector anywhere, or deepsort /
            strongsort tracking a carrier that holds none (the vectors are on the
            other carrier). botsort / deepocsort then warn and associate on
            geometry alone; so does identity linking after a geometry tracker.
    """
    if not config.requires_vectors:
        # Identity linking uses vectors where present; spatial rules otherwise.
        if config.runs_linking:
            if counts.n_with(carrier):
                _warn_missing_vectors(counts, carrier, appearance_only=False)
            else:
                _warn_linking_vectors_elsewhere(counts, carrier)
        return
    if counts.dominant is None:
        raise ValueError(
            f"--tracker {config.tracker} associates by appearance, but no "
            "detection in the labels carries an appearance embedding. Run the "
            "embedding (re-ID) model and persist the vectors first (e.g. "
            "`sleap-nn predict --model_paths <embedding_model> ... "
            "--save_embeddings slp`), or use a geometry-only tracker (--tracker "
            "bytetrack / ocsort / sort)."
        )
    if counts.n_with(carrier) == 0:
        other = _other_carrier(carrier, counts)
        detail = f" ({counts.n_with(other)} of {counts.total(other)})"
        message = _vectors_elsewhere_message(config, carrier, other, detail)
        if config.tracker in VECTOR_REQUIRED_TRACKERS:
            raise ValueError(message)
        logger.warning(
            message
            + " Associating"
            + (" and linking identities" if config.runs_linking else "")
            + " on geometry alone."
        )
        return
    _warn_missing_vectors(counts, carrier, appearance_only=False)


def _warn_linking_vectors_elsewhere(counts: CarrierCounts, carrier: str) -> None:
    """Warn when identity linking finds its vectors on the untracked carrier only.

    Linking reads the TRACKED detections' own vectors; vectors that ride on the
    other carrier (a mask-trained embedder on a pose+mask file) are never read, so
    linking falls back to spatial rules.
    """
    other = _other_carrier(carrier, counts)
    if counts.n_with(carrier) or not counts.n_with(other):
        return
    logger.warning(
        f"Identity linking reads the re-ID vectors of the tracked {carrier} "
        f"carrier, but none of its {counts.total(carrier)} detection(s) carries one: "
        f"the vectors are on the {other} carrier ({counts.n_with(other)} of "
        f"{counts.total(other)}), so linking uses spatial rules alone. "
        f"{_linking_vectors_way_out(other)}"
    )


def _replace_tracked_boxes(
    lf: sio.LabeledFrame,
    objs: list,
    tracked: list,
    clear_passed_through: bool,
    keep_untracked: bool = False,
) -> None:
    """Put the tracker's output back into ``lf.bboxes``, in place, in frame order.

    ``objs`` are the boxes the tracker was given (:func:`_objects_to_track`) and
    ``tracked`` the ones it returned (the same objects, with their track set). A
    given box the tracker did not return is dropped, as an untracked pose is. Every
    other box (linked to a pose, or a predicted box passed through on a frame
    whose user boxes were tracked) stays.

    Args:
        lf: The frame.
        objs: The boxes given to the tracker.
        tracked: The boxes it returned.
        clear_passed_through: Untrack the predicted, unlinked boxes passed through
            untracked (a MOT run, so the output never mixes two runs' identities).
        keep_untracked: Keep a given box the tracker did not return, untracked.
    """
    given = {id(b) for b in objs}
    returned = {id(b) for b in tracked}
    kept = []
    for b in lf.bboxes:
        if id(b) in given:
            if id(b) in returned:
                kept.append(b)
            elif keep_untracked:
                b.track = None
                b.tracking_score = None
                kept.append(b)
            continue
        if (
            clear_passed_through
            and getattr(b, "instance", None) is None
            and b.is_predicted
        ):
            b.track = None
            b.tracking_score = None
        kept.append(b)
    lf.bboxes = kept


def _inherit_pose_tracks(lf: sio.LabeledFrame) -> int:
    """Copy each pose's track onto the bounding boxes linked to it.

    A box linked to a pose instance (``bbox.instance``: top-down-with-boxes output,
    or a box the user drew for an instance) is never tracked on its own -- it IS
    that animal, so it takes the pose's track (and tracking score), whatever the
    pose's track is (``None`` included). Only links to an instance on this frame
    are followed.

    Returns:
        How many of the frame's boxes took their pose's track.
    """
    on_frame = {id(inst) for inst in lf.instances}
    n = 0
    for b in getattr(lf, "bboxes", None) or []:
        inst = getattr(b, "instance", None)
        if inst is None or id(inst) not in on_frame:
            continue
        b.track = inst.track
        b.tracking_score = inst.tracking_score if inst.track is not None else None
        n += 1
    return n


def _log_box_inheritance(n_boxes_inherited: int) -> None:
    """Warn that the boxes linked to a pose took the pose's track."""
    if n_boxes_inherited:
        logger.warning(
            f"{n_boxes_inherited} bounding box(es) are linked to a pose instance "
            "(`bbox.instance`): each one uses the same track as its pose instead "
            "of being tracked on its own."
        )


def _replace_box_detections(
    lf: sio.LabeledFrame, detections: list, tracked: list, mot: bool
) -> None:
    """Put the tracker's output for :func:`_box_detections` back into ``lf``.

    As when tracking poses, the classic tracker drops a pose it did not track
    (``max_tracks``, ``min_new_track_points``). A box is never dropped from a frame
    with poses. ``mot`` also clears the tracks of the predicted poses and boxes
    passed through, so the output never mixes two runs' identities.
    """
    returned = {id(obj) for obj in tracked}
    poses = {id(inst): obj for obj, inst in detections if inst is not None}
    instances = []
    for inst in lf.instances:
        obj = poses.get(id(inst))
        if obj is None:  # Passed through untracked.
            if mot:
                inst.track = None
                inst.tracking_score = 0.0
        elif id(obj) not in returned:
            obj.track = None
            obj.tracking_score = None
            continue
        instances.append(inst)
    lf.instances = instances
    _replace_tracked_boxes(
        lf,
        [obj for obj, inst in detections if inst is None],
        tracked,
        clear_passed_through=mot,
        keep_untracked=bool(poses),
    )


def _log_box_detections(video_lfs: list) -> None:
    """Report what a run that tracks by boxes measured each animal by."""
    n_linked = n_pose = n_stray = 0
    for lf in video_lfs:
        for obj, inst in _box_detections(lf):
            n_linked += inst is not None and obj is not inst
            n_pose += obj is inst
            n_stray += inst is None
    if n_linked or n_pose:
        logger.info(
            f"Tracking by bounding boxes: {n_linked} pose(s) by their linked box, "
            f"{n_pose} pose(s) without a box by the box around their visible nodes, "
            f"and {n_stray} box(es) without a pose."
        )


def _apply_mot_tracking(
    labels: sio.Labels,
    config: TrackerConfig,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> sio.Labels:
    """:func:`apply_tracking` for a modern MOT tracker (see there for the contract).

    Per video: a fresh tracker, ``prepare`` (calibration + time base) over exactly
    the objects the loop then tracks, ``track`` per frame in temporal order,
    ``finalize`` (identity linking when enabled) and only THEN, on the mask
    carrier, the poses inherit their mask's track -- so retroactive labels of
    tentative tracks and linking decisions reach the poses too. On the mask
    carrier every predicted pose's previous track is cleared first, so a pose
    whose mask stays untracked (unconfirmed, or left out by closed-set linking)
    never keeps a previous run's track next to this run's same-named one. What
    each video resolved is recorded in ``labels.provenance["tracking"]``.
    """
    from sleap_nn.tracking.mot import build_mot_tracker

    # (`apply_tracking` already ran `validate_mot_config`.)
    params = resolve_mot_params(config)

    has_masks = any(getattr(lf, "masks", None) for lf in labels.labeled_frames)
    has_predicted = any(lf.has_predicted_instances for lf in labels.labeled_frames)
    has_boxes = _has_boxes_to_track(labels, config, has_predicted)
    _check_explicit_carrier(
        config,
        has_masks=has_masks,
        has_predicted_instances=has_predicted,
        has_boxes=has_boxes,
    )
    counts = embedding_carriers(labels) if config.uses_appearance else CarrierCounts()
    carrier = resolve_tracked_carrier(
        config.features, has_masks, has_predicted, has_boxes
    )
    if config.follows_vector_carrier and counts.dominant is not None:
        # An appearance tracker follows its vectors (a pose+mask file may carry
        # them on either carrier) unless --features chose the carrier.
        carrier = counts.dominant
    _check_mot_vectors(config, counts, carrier)
    # Tracking by boxes covers the poses too, unless it follows re-ID vectors, which
    # the poses then do not have.
    with_poses = carrier == BBOX_CARRIER and not config.follows_vector_carrier

    # Skeleton size (pose carrier) decides the "auto" similarity: a single-node
    # (centroid) skeleton is tracked by centroid distance.
    n_nodes = None
    if carrier == POSE_CARRIER and len(labels.skeletons) == 1:
        n_nodes = len(labels.skeletons[0].nodes)

    logger.info(
        f"MOT tracking: tracker={params.tracker!r} (preset={params.preset!r}), "
        f"carrier={carrier}, similarity={params.similarity!r}, "
        f"track_buffer={params.track_buffer}, min_hits={params.min_hits}, "
        f"identity linking={'on' if params.link else 'off'}"
        + (f" (max_tracks={params.max_tracks})" if params.max_tracks else "")
        + "."
    )

    # Every check has passed: from here on the labels are modified.
    _drop_stale_tracking_record(labels)
    ordered_lfs, per_video = _order_frames(labels)
    record: Dict[str, Any] = {
        "tracker": params.tracker,
        "carrier": carrier,
        "params": params.as_dict(),
        "videos": [],
    }
    video_entries: list = []
    n_frames = len(ordered_lfs)
    n_done = 0
    n_poses_inherited = 0
    n_poses_mask_mode = 0
    n_boxes_inherited = 0
    track_name_offset = 0
    tracker = None
    for video_lfs in per_video:
        if tracker is not None:
            # A fresh tracker per video; names continue past the previous video's.
            track_name_offset += max(tracker._track_objects, default=-1) + 1
        tracker = build_mot_tracker(params, carrier=carrier, n_nodes=n_nodes)
        tracker.track_name_offset = track_name_offset

        if with_poses:
            _log_box_detections(video_lfs)
        frames = [
            (lf.frame_idx, _objects_to_track(lf, carrier, with_poses))
            for lf in video_lfs
        ]
        tracker.prepare(frames)
        for lf, (frame_idx, objs) in zip(video_lfs, frames):
            tracked = tracker.track(objs, frame_idx, image=None)
            if carrier == MASK_CARRIER:
                if objs:
                    lf.masks = tracked
                n_poses_mask_mode += len(lf.instances)
            elif with_poses:
                _replace_box_detections(lf, _box_detections(lf), tracked, mot=True)
            elif carrier == BBOX_CARRIER:
                _replace_tracked_boxes(lf, objs, tracked, clear_passed_through=True)
            else:
                passed_through: list = []
                if lf.has_user_instances:
                    # Predicted instances are carried through UNTRACKED: clear any
                    # stale track so the output never mixes two runs' identities.
                    passed_through = list(lf.predicted_instances)
                    for inst in passed_through:
                        inst.track = None
                        inst.tracking_score = 0.0
                lf.instances = passed_through + list(tracked)
            n_done += 1
            if progress_callback is not None:
                progress_callback(n_done, n_frames)

        # Linking (when enabled) relabels detections of earlier frames, so the
        # poses inherit their mask's track only after it.
        tracker.finalize()
        if carrier == MASK_CARRIER:
            for lf in video_lfs:
                # The masks are this run's authority on identity: a predicted pose
                # whose mask stays untracked (unconfirmed under `min_hits`, a
                # low score, closed-set linking) must not keep a previous run's
                # track, which would share a name with one of this run's (M11).
                _clear_predicted_tracks(lf)
                n_poses_inherited += _inherit_mask_tracks(lf)
        # Boxes linked to a pose follow it, once the poses' tracks are final.
        for lf in video_lfs:
            if with_poses:
                _tracks_to_poses(lf)
            n_boxes_inherited += _inherit_pose_tracks(lf)

        resolved = {
            k: v for k, v in tracker.resolved.items() if k not in ("tracker", "params")
        }
        video_entries.append((video_lfs[0].video, resolved))

    if not ordered_lfs:
        logger.info("0 frames to track; skipping tracking post-processing.")
    _log_mask_inheritance(n_poses_inherited, n_poses_mask_mode, stale="cleared")
    if not with_poses:
        _log_box_inheritance(n_boxes_inherited)
    _finish_tracked_labels(labels, ordered_lfs)
    # After `_finish_tracked_labels`, which lists every tracked video.
    record["videos"] = _video_records(labels, video_entries)
    labels.provenance[TRACKING_PROVENANCE_KEY] = _json_safe(record)
    return labels


def _labels_have_embeddings(labels: sio.Labels) -> bool:
    """``True`` if any detection (pose instance or mask) carries a re-ID vector."""
    return embedding_carriers(labels).dominant is not None


def _warn_missing_vectors(
    counts: CarrierCounts, carrier: str, appearance_only: bool
) -> None:
    """Warn when a sizable fraction of the tracked carrier has no appearance vector."""
    total = counts.total(carrier)
    missing = total - counts.n_with(carrier)
    if not total or missing / total < MISSING_VECTOR_WARN_FRACTION:
        return
    consequence = (
        "can never match by appearance, so each one spawns a fresh track"
        if appearance_only
        else "are scored by geometry alone"
    )
    logger.warning(
        f"{missing} of {total} {carrier} detection(s) ({missing / total:.0%}) carry "
        f"no appearance vector; they {consequence}. Embed every detection before "
        "tracking (`sleap-nn predict -m <embedding_model> -i <file>.slp -t` embeds "
        "tracked and untracked detections alike)."
    )


def _inherit_mask_tracks(lf: sio.LabeledFrame, clear_linked: bool = False) -> int:
    """Copy each tracked mask's track onto the pose instance linked to it.

    Mask-carrier tracking assigns tracks to ``lf.masks``; the poses those masks are
    linked to (``mask.instance``) would otherwise come out untracked, so the poses of
    a top-down-segmentation or SAM file could not be scored or proofread by track.
    Copied only where the link is unambiguous: the instance is on this frame and
    exactly one of the frame's tracked masks links to it.

    Args:
        lf: The tracked frame.
        clear_linked: Also untrack each PREDICTED pose that a mask of the frame
            links to but that inherits nothing (its mask was left untracked, or
            several masks link to it), so it cannot keep a previous run's track.
            For identity linking after the classic tracker, which can leave masks
            untracked; the classic tracker alone tracks every mask.

    Returns:
        How many of the frame's instances inherited a track.
    """
    linked: dict = {}
    for m in lf.masks:
        inst = getattr(m, "instance", None)
        if inst is not None:
            linked.setdefault(id(inst), []).append(m)
    n_inherited = 0
    for inst in lf.instances:
        masks = linked.get(id(inst), [])
        if len(masks) == 1 and masks[0].track is not None:
            inst.track = masks[0].track
            inst.tracking_score = masks[0].tracking_score
            n_inherited += 1
        elif clear_linked and masks and isinstance(inst, sio.PredictedInstance):
            inst.track = None
            inst.tracking_score = 0.0
    return n_inherited


def apply_tracking(
    labels: sio.Labels,
    config: TrackerConfig,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> sio.Labels:
    """Track predicted instances on every frame and run post-cleanup, IN PLACE.

    Mirrors :func:`sleap_nn.tracking.tracker.run_tracker` but accepts a
    ``sio.Labels`` directly (instead of a list of LabeledFrames) and runs a fresh
    ``Tracker`` per VIDEO: tracks never span two videos, and their names continue
    across videos (video 2's first new track follows video 1's last) so no two
    videos share a track name.

    The input is modified and returned -- it is NOT copied. Tracks and tracking
    scores are written onto the input's detections, each frame's tracked carrier
    (``lf.instances`` or ``lf.masks``) is replaced by the tracker's output, frames
    are reordered to ``(video, frame_idx)`` order, and ``labels.tracks`` is rebuilt
    to the tracks the frames reference. A bounding box linked to a pose
    (``bbox.instance``) takes that pose's track (with a warning) rather than being
    tracked on its own. Everything else passes through untouched: the other
    carriers, ``lf.rois`` / ``lf.centroids``, suggestions,
    sessions, identities, provenance -- except an earlier run's
    ``provenance["tracking"]`` record, which no longer describes the tracks and is
    replaced (MOT / identity linking) or removed (snapshot ``labels.provenance``
    first to keep it as lineage). To keep the input (e.g. an in-memory sweep over
    tracker settings), pass ``labels.copy()``. A lazy ``Labels`` is materialized
    first, so for one the return value is a new object.

    ``config.tracker`` selects the tracker: the classic tracker (default), or a
    modern MOT tracker (:mod:`sleap_nn.tracking.mot`), which tracks every
    detection it is given without dropping any (unconfirmed ones come out with
    ``track=None``), runs identity linking at the end of each video when
    ``link_tracklets`` / ``max_tracks`` ask for it, and records what each video
    resolved (parameters, calibration, linking) in
    ``labels.provenance["tracking"]``. ``link_tracklets`` with the classic tracker
    links each video's tracks after tracking it (recorded the same way).

    Args:
        labels: Untracked predictions. Each ``LabeledFrame``'s
            ``predicted_instances`` are tracked, or its ``user_instances`` when it
            has any (the predicted ones are then carried through untracked,
            matching ``run_tracker`` semantics; a MOT tracker also clears their
            stale tracks). In mask mode ``lf.masks`` is tracked, and each pose
            linked to exactly one tracked mask (``mask.instance``) inherits that
            mask's track; a MOT tracker first clears every predicted pose's
            stale track (a pose whose mask stays untracked comes out untracked).
            In box mode (labels holding bounding boxes not linked to a pose, and
            no predicted pose -- a box detector's output or labeled boxes -- or an
            explicit ``features="bboxes"``) those boxes are tracked by box IoU:
            ``lf.bboxes``' user boxes when the frame has any, else its predicted
            ones.
        config: Tracking configuration.
        progress_callback: Optional ``(processed_frames, total_frames)``
            callback invoked after each frame is tracked.

    Returns:
        ``labels`` itself, tracked. ``provenance`` is left to the caller to
        attach (the CLI builds its own provenance), except the
        ``provenance["tracking"]`` record of a MOT / identity-linking run, which
        the provenance builders carry over.

    Raises:
        ValueError: ``post_connect_single_breaks=True`` requires
            ``tracking_target_instance_count`` to be set; incoherent
            feature/scoring/appearance combinations; ``features="embeddings"``
            or ``appearance_weight > 0`` when the tracked carrier holds no
            appearance vectors; an option the selected tracker family would
            ignore (:func:`validate_mot_config`); an appearance MOT tracker
            without appearance vectors; an explicit ``features`` naming a carrier
            the labels do not hold (MOT).
    """
    from sleap_nn.tracking.tracker import (
        Tracker,
        connect_single_breaks,
        validate_appearance_config,
    )
    from sleap_nn.tracking.utils import cull_instances

    start_time = datetime.now()
    logger.info(f"Started tracking at: {start_time}")

    # Options of the other tracker family would be silently ignored: refuse them
    # (for the classic tracker this only looks at the MOT-only options).
    validate_mot_config(config)

    # Both post_connect_single_breaks and a non-zero pre-cull target require an
    # explicit tracking_target_instance_count (legacy parity — max_tracks was
    # NEVER accepted as a substitute; the CLI edge layer derives the target from
    # --max_instances before this point, see cli._build_tracker_config). #582.
    if (
        config.post_connect_single_breaks or config.tracking_pre_cull_to_target
    ) and not config.tracking_target_instance_count:
        raise ValueError(
            "post_connect_single_breaks=True and tracking_pre_cull_to_target "
            "require tracking_target_instance_count to be set."
        )

    if labels.is_lazy:
        # Tracking writes onto the detections; a lazy Labels re-materializes them
        # from disk on every access, so the tracks would be lost.
        labels = labels.materialize()

    if config.is_mot:
        # Before the classic single-node / mask / appearance resolution below: a
        # MOT tracker resolves its own carrier, similarity and vector rules.
        labels = _apply_mot_tracking(labels, config, progress_callback)
        _log_tracking_runtime(start_time)
        return labels

    # max_tracks is only honored by the local_queues candidate maker; the
    # fixed_window default silently ignores it. `Tracker.from_config` (the shared
    # tracker constructor below) auto-switches fixed_window -> local_queues and
    # logs an INFO when a track cap is requested, so library callers that build a
    # TrackerConfig directly get the cap honored too (sleap#2720, #582).

    # Single-node (centroid) default resolution. A centroid model collapses to
    # a 1-node Skeleton(['centroid']) (#586); OKS/keypoints are degenerate on a
    # single point, so unless the caller explicitly chose otherwise, substitute
    # euclidean-distance scoring on centroid features. Compute on locals — the
    # frozen config is never mutated. Multi-node / multi-skeleton: unchanged.
    effective_scoring_method = config.scoring_method
    effective_features = config.features
    effective_window_size = config.window_size
    effective_candidates_method = config.candidates_method
    effective_max_tracks = config.max_tracks

    # Embedding (appearance / re-ID) tracking. Selected by an EXPLICIT
    # ``features="embeddings"`` only — apply_tracking never auto-selects it (nothing
    # in the labels distinguishes "track by appearance" from "track by pose"). It
    # tracks by cosine similarity over the appearance vector the embedding model
    # attached to each detection, and works on BOTH pose (``PredictedInstance``) and
    # mask (``PredictedSegmentationMask``) carriers. Resolved here, BEFORE the
    # single-node / mask default branches, so neither clobbers the explicit choice.
    is_embedding_mode = config.features == "embeddings"
    if is_embedding_mode and (
        not config.scoring_method_explicit or effective_scoring_method == "oks"
    ):
        # Auto-pair embeddings with cosine similarity. The CLI leaves
        # scoring_method unset (-> not explicit) so this fires; a direct
        # ``TrackerConfig(features="embeddings")`` inherits the global ``"oks"``
        # default (which is meaningless for a 1-D vector), so correct that too. An
        # explicit vector metric (``euclidean_dist``) is preserved.
        effective_scoring_method = "cosine_sim"

    # Segmentation (mask carrier) detection. A bottom-up segmentation model emits
    # sio.PredictedSegmentationMask into LabeledFrame.masks and no predicted keypoint
    # instances (no skeleton); track masks by pixel mask-IoU. Detect on the labels
    # content (available here, after prediction). An explicit ``features="masks"``
    # also tracks the mask carrier when there are masks to track -- on a pose+mask
    # file (top-down segmentation, SAM) it is the only way to track the masks by
    # geometry. Decided BEFORE the single-node branch, which resolves POSE defaults
    # and must not run (or log) for a mask-carrier run.
    has_masks = any(getattr(lf, "masks", None) for lf in labels.labeled_frames)
    has_predicted = any(lf.has_predicted_instances for lf in labels.labeled_frames)
    geometry_carrier = resolve_tracked_carrier(
        config.features,
        has_masks,
        has_predicted,
        _has_boxes_to_track(labels, config, has_predicted),
    )
    is_mask_mode = geometry_carrier == MASK_CARRIER
    # Bounding-box (box carrier) detection: a box detector emits
    # sio.PredictedBoundingBox into LabeledFrame.bboxes and no pose; boxes the user
    # labeled are tracked the same way. Tracked by box IoU on the boxes themselves
    # (`features="bboxes"` reads a box's own extent, not one computed from a pose).
    is_bbox_mode = geometry_carrier == BBOX_CARRIER

    if (
        not is_embedding_mode
        and not is_mask_mode
        and not is_bbox_mode
        and len(labels.skeletons) == 1
        and len(labels.skeletons[0].nodes) == 1
    ):
        if not config.scoring_method_explicit:
            effective_scoring_method = "euclidean_dist"
        if not config.features_explicit:
            effective_features = "centroids"
        if (
            effective_scoring_method != config.scoring_method
            or effective_features != config.features
        ):
            logger.info(
                "Single-node skeleton detected; applying centroid tracking "
                f"defaults: scoring_method={effective_scoring_method!r}, "
                f"features={effective_features!r}."
            )

    # Segmentation (mask carrier) default resolution.
    if is_mask_mode and not is_embedding_mode:
        # masks / mask_iou, or a ValueError for an option mask tracking cannot
        # honor (shared with the embedding routes' early `check_tracking_plan`).
        effective_features, effective_scoring_method = resolve_mask_tracking_options(
            config
        )
        # Bottom-up segmentation is over-segmented; a larger candidate window
        # keeps identities across transient over-splits/misses. Bump the default
        # only (a non-default window_size is the user's explicit choice).
        if config.window_size == DEFAULT_WINDOW_SIZE:
            effective_window_size = DEFAULT_MASK_WINDOW_SIZE
        # `fixed_window` fragments identity badly on over-segmented masks (its
        # bounded deque forgets any track absent for >window_size frames and mints
        # a fresh id); `local_queues` keeps `current_tracks` and re-binds across
        # gaps. Validated on the 5-mice OFT clip (GT-identity purity: fixed_window
        # 0.28 -> local_queues+cap 0.91). Default to local_queues unless the user
        # explicitly chose a method; cap at the known target count when available
        # (the cap is what lifts local_queues from ~0.52 to ~0.91).
        if not config.candidates_method_explicit:
            effective_candidates_method = "local_queues"
        if effective_max_tracks is None and config.tracking_target_instance_count:
            effective_max_tracks = config.tracking_target_instance_count
        logger.info(
            "Segmentation model detected; applying mask tracking defaults: "
            "features='masks', scoring_method='mask_iou', "
            f"window_size={effective_window_size}, "
            f"candidates_method={effective_candidates_method!r}, "
            f"max_tracks={effective_max_tracks}. For best identity, pass the "
            "known animal count via --max_tracks/--tracking_target_instance_count."
        )

    # Bounding-box (box carrier) default resolution.
    if is_bbox_mode and not is_embedding_mode:
        # bboxes / iou, or a ValueError for an option box tracking cannot honor.
        effective_features, effective_scoring_method = resolve_bbox_tracking_options(
            config
        )
        logger.info(
            "Bounding boxes detected; applying box tracking defaults: "
            "features='bboxes', scoring_method='iou'."
        )

    # Every appearance rule that does not need the labels -- vector-valued metric
    # for `features='embeddings'`, no motion models, a BOUNDED geometric score to
    # blend into, the weight's range -- is shared with `Tracker.from_config` so the
    # legacy `sleap-nn track` command and direct API callers get the same guards.
    # Validated on the RESOLVED effective values, and BEFORE the labels-dependent
    # checks below so an incoherent config is reported ahead of a missing-vectors
    # one.
    validate_appearance_config(
        features=effective_features,
        scoring_method=effective_scoring_method,
        appearance_weight=config.appearance_weight,
        use_flow=config.use_flow,
        use_kalman=config.use_kalman,
        euclidean_scale=config.euclidean_scale,
    )

    # Where the appearance vectors are, counted per carrier -- only when appearance
    # is used, so a geometry-only run never pays for the scan.
    uses_appearance = config.uses_appearance
    vector_counts = embedding_carriers(labels) if uses_appearance else CarrierCounts()

    if is_embedding_mode:
        # Route to the carrier the embeddings actually ride on, NOT the pose/mask
        # presence heuristic: a .slp may have both pose instances and masks but carry
        # the appearance vectors on only one. The default `is_mask_mode` (masks present &&
        # no predicted instances) would, for masks-with-embeddings + pose-instances,
        # track the embedding-less poses (all-NaN -> no association). The carrier
        # holding MORE vectors wins, so a few stray vectors on the other carrier
        # cannot flip the run.
        carrier = vector_counts.dominant
        # The appearance vectors must already ride on the detections'
        # ``identity_embedding`` slot (attached by the `embedding` model); apply_tracking
        # never computes them.
        # Fail loudly if none are present (the common "forgot to run / persist the
        # embedding model" mistake) rather than silently spawning a fresh track per
        # detection (every cosine is NaN -> inf cost -> no match).
        if carrier is None:
            raise ValueError(
                "features='embeddings' but no detection in the labels carries an "
                "appearance embedding. Run the embedding (re-ID) model and "
                "persist the vectors first (e.g. `sleap-nn predict --model_paths "
                "<embedding_model> ... --save_embeddings slp`), then track the "
                "resulting .slp."
            )
        is_mask_mode = carrier == MASK_CARRIER
        is_bbox_mode = carrier == BBOX_CARRIER
        # Mask- (box-) carried embeddings reuse the mask (box) routing (track
        # ``lf.masks`` / ``lf.bboxes``); the pose-shaped cull/clean/connect ops
        # crash on them (same as mask_iou mode).
        if is_mask_mode or is_bbox_mode:
            check_embedding_mask_tracking_options(config)
        # Appearance-only tracking is for re-identification after occlusions and
        # across sparse frames. `fixed_window` forgets any track absent for more than
        # `window_size` frames and mints a fresh id when the animal returns, which is
        # exactly the case this mode exists for; `local_queues` keeps every track's
        # own gallery of recent vectors and re-binds across the gap. Default to it
        # unless the user explicitly chose a method (mask mode does the same).
        if not config.candidates_method_explicit:
            effective_candidates_method = "local_queues"
        logger.info(
            "Embedding (appearance) tracking: features='embeddings', "
            f"scoring_method={effective_scoring_method!r}, carrier={carrier}, "
            f"candidates_method={effective_candidates_method!r}."
        )

    tracked_carrier = (
        MASK_CARRIER if is_mask_mode else BBOX_CARRIER if is_bbox_mode else POSE_CARRIER
    )
    if config.appearance_weight > 0.0:
        other_carrier = _other_carrier(tracked_carrier, vector_counts)
        if vector_counts.dominant is None:
            # `appearance_weight` says "use appearance as a complementary cue", so
            # with no vectors anywhere the blend is a silent no-op byte-identical to
            # weight 0 -- the same "forgot to run / persist the embedding model"
            # mistake `features='embeddings'` fails loudly on. Fail here too.
            raise ValueError(
                f"appearance_weight={config.appearance_weight} was requested but no "
                "detection in the labels carries an appearance embedding, so the "
                "blend would be a silent no-op. Run the embedding (re-ID) model and "
                "persist the vectors first (e.g. `sleap-nn predict --model_paths "
                "<detection_models> <embedding_model> ... --save_embeddings slp`), "
                "or drop --appearance_weight to track on geometry alone."
            )
        if vector_counts.n_with(tracked_carrier) == 0:
            # The blend reads each TRACKED detection's own vector. Vectors that ride
            # on the other carrier (the embedding model puts them on the masks of a
            # pose+mask file) are never read, so the blend would be just as inert.
            # (The embedding routes refuse this before their inference runs; this
            # catches labels that arrive with their vectors already attached.)
            way_out = appearance_blend_way_out(other_carrier)
            raise ValueError(
                f"appearance_weight={config.appearance_weight} was requested, but "
                f"tracking follows the {tracked_carrier} carrier and none of its "
                f"{vector_counts.total(tracked_carrier)} detection(s) carries an "
                "appearance embedding: the vectors are on the "
                f"{other_carrier} carrier ({vector_counts.n_with(other_carrier)} of "
                f"{vector_counts.total(other_carrier)}), so the blend would be a "
                f"silent no-op. {way_out}"
            )
    if uses_appearance:
        _warn_missing_vectors(
            vector_counts, tracked_carrier, appearance_only=is_embedding_mode
        )
    elif config.link_tracklets:
        # Identity linking is then the only reader of the vectors: say so when they
        # all ride on the carrier it does not link.
        _warn_linking_vectors_elsewhere(embedding_carriers(labels), tracked_carrier)

    # Tracking by boxes covers the poses too, unless it follows re-ID vectors, which
    # the poses then do not have.
    with_poses = is_bbox_mode and not is_embedding_mode

    def _starts_tracks(obj) -> bool:
        """With a track limit, a stray box next to predicted poses starts no track.

        Such a box is often a false detection. It may continue a track, but starting
        one could use up the limit and so delete a real animal's poses.
        """
        return not is_bounding_box(obj) or obj.instance is not None

    def _new_tracker(track_name_offset: int) -> "Tracker":
        tracker = Tracker.from_config(
            window_size=effective_window_size,
            min_new_track_points=config.min_new_track_points,
            candidates_method=effective_candidates_method,
            min_match_points=config.min_match_points,
            features=effective_features,
            scoring_method=effective_scoring_method,
            scoring_reduction=config.scoring_reduction,
            robust_best_instance=config.robust_best_instance,
            oks_stddev=config.oks_stddev,
            appearance_weight=config.appearance_weight,
            euclidean_scale=config.euclidean_scale,
            track_matching_method=config.track_matching_method,
            max_tracks=effective_max_tracks,
            use_flow=config.use_flow,
            of_img_scale=config.of_img_scale,
            of_window_size=config.of_window_size,
            of_max_levels=config.of_max_levels,
            use_kalman=config.use_kalman,
            kf_track_features=config.kf_track_features,
            kf_init_frame_count=config.kf_init_frame_count,
            kf_node_indices=config.kf_node_indices,
            kf_reset_gap_size=config.kf_reset_gap_size,
            tracking_target_instance_count=config.tracking_target_instance_count,
            tracking_pre_cull_to_target=config.tracking_pre_cull_to_target,
            tracking_pre_cull_iou_threshold=config.tracking_pre_cull_iou_threshold,
        )
        tracker.track_name_offset = track_name_offset
        if with_poses and has_predicted and effective_max_tracks is not None:
            tracker.candidate.starts_tracks = _starts_tracks
        return tracker

    # Built before the first frame so a config the tracker rejects fails before
    # any work, even on zero frames.
    tracker = _new_tracker(0)

    # Every check has passed: from here on the labels are modified.
    _drop_stale_tracking_record(labels)
    needs_image = config.use_flow
    ordered_lfs, per_video = _order_frames(labels)

    n_frames = len(ordered_lfs)
    n_done = 0
    n_poses_inherited = 0
    n_poses_mask_mode = 0
    n_boxes_inherited = 0
    track_name_offset = 0
    linked_videos: list = []
    for video_idx, video_lfs in enumerate(per_video):
        if video_idx:
            # A fresh tracker per video: a track is an identity WITHIN one video, so
            # video 2's first frame must spawn new tracks rather than be matched to
            # video 1's last frame. Names continue past the previous video's.
            track_name_offset += max(tracker._track_objects, default=-1) + 1
            tracker = _new_tracker(track_name_offset)
        if with_poses:
            _log_box_detections(video_lfs)
        for lf in video_lfs:
            if is_mask_mode:
                # Track segmentation masks: feed lf.masks through the same tracker
                # (duck-typed), get back the same mask objects with track /
                # tracking_score set. Pose instances stay on the frame (they are
                # not tracked here); each one linked to a single tracked mask
                # inherits that mask's track once the video is tracked (below).
                if lf.masks:
                    lf.masks = tracker.track(
                        untracked_instances=list(lf.masks),
                        frame_idx=lf.frame_idx,
                        image=None,
                    )
                n_poses_mask_mode += len(lf.instances)
            elif with_poses:
                # Track every animal by its box, or by its pose when it has none.
                # The poses take the tracks once the video is tracked (below).
                detections = _box_detections(lf)
                if detections:
                    tracked = tracker.track(
                        untracked_instances=[obj for obj, _ in detections],
                        frame_idx=lf.frame_idx,
                        image=None,
                    )
                    _replace_box_detections(lf, detections, tracked, mot=False)
            elif is_bbox_mode:
                # Track the boxes not linked to a pose (duck-typed, like masks);
                # the poses stay on the frame untouched, and each box linked to
                # one takes its track once the video is tracked (below).
                objs = _objects_to_track(lf, BBOX_CARRIER)
                if objs:
                    tracked = tracker.track(
                        untracked_instances=objs,
                        frame_idx=lf.frame_idx,
                        image=None,
                    )
                    _replace_tracked_boxes(
                        lf, objs, tracked, clear_passed_through=False
                    )
            else:
                instances: list = []
                if lf.has_user_instances:
                    instances_to_track = lf.user_instances
                    if lf.has_predicted_instances:
                        instances = list(lf.predicted_instances)
                else:
                    instances_to_track = lf.predicted_instances
                instances.extend(
                    tracker.track(
                        untracked_instances=instances_to_track,
                        frame_idx=lf.frame_idx,
                        image=lf.image if needs_image else None,
                    )
                )
                lf.instances = instances
            n_done += 1
            if progress_callback is not None:
                progress_callback(n_done, n_frames)

        # Identity linking (long-term identity memory) over the tracked video,
        # before anything reads its tracks: the mask inheritance and the cleanups.
        if config.link_tracklets:
            linked_videos.append(
                (
                    video_lfs[0].video,
                    _link_tracked_video(
                        video_lfs,
                        tracked_carrier,
                        tracker._track_objects,
                        effective_max_tracks,
                        with_poses=with_poses,
                        **classic_linking_params(config),
                    ),
                )
            )
        if is_mask_mode:
            for lf in video_lfs:
                # Closed-set linking can leave a mask untracked: its linked pose
                # must not keep a previous run's track then.
                n_poses_inherited += _inherit_mask_tracks(
                    lf, clear_linked=config.link_tracklets
                )

        # Cull/connect cleanups are pose-only (and rejected above for mask / box
        # mode),
        # and per video like the tracking itself: connecting a break across two
        # videos would join two unrelated identities.
        # Both edit the frames in place.
        if tracked_carrier == POSE_CARRIER and config.tracking_clean_instance_count > 0:
            cull_instances(
                video_lfs,
                config.tracking_clean_instance_count,
                config.tracking_clean_iou_threshold,
            )
            if not config.post_connect_single_breaks:
                connect_single_breaks(video_lfs, config.tracking_clean_instance_count)
        if tracked_carrier == POSE_CARRIER and config.post_connect_single_breaks:
            connect_single_breaks(
                video_lfs, max_instances=config.tracking_target_instance_count
            )

        # Boxes linked to a pose follow it, once the poses' tracks are final.
        for lf in video_lfs:
            if with_poses:
                _tracks_to_poses(lf)
            n_boxes_inherited += _inherit_pose_tracks(lf)

    if not ordered_lfs:
        logger.info("0 frames to track; skipping tracking post-processing.")

    _log_mask_inheritance(
        n_poses_inherited,
        n_poses_mask_mode,
        stale="cleared_linked" if config.link_tracklets else "kept",
    )
    if not with_poses:
        _log_box_inheritance(n_boxes_inherited)
    _finish_tracked_labels(labels, ordered_lfs)
    if config.link_tracklets:
        labels.provenance[TRACKING_PROVENANCE_KEY] = _json_safe(
            {
                "tracker": CLASSIC_TRACKER,
                "carrier": tracked_carrier,
                "link_tracklets": True,
                # After `_finish_tracked_labels`, which lists every tracked video.
                "videos": _video_records(labels, linked_videos),
            }
        )

    _log_tracking_runtime(start_time)
    return labels


def _log_tracking_runtime(start_time: datetime) -> None:
    """Log the end of a tracking run and its runtime."""
    finish_time = datetime.now()
    logger.info(f"Finished tracking at: {finish_time}")
    logger.info(f"Total runtime: {(finish_time - start_time).total_seconds()} secs")
