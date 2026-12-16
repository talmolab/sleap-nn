"""Module for tracking."""

from typing import Any, Dict, List, Union, Deque, DefaultDict, Optional
from collections import defaultdict
import warnings
import attrs
import cv2
import numpy as np
from time import time
from datetime import datetime
from loguru import logger
import functools
import rich
from rich.progress import (
    Progress,
    BarColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    MofNCompleteColumn,
)

import sleap_io as sio
from sleap_nn.evaluation import compute_oks
from sleap_nn.tracking.candidates.fixed_window import FixedWindowCandidates
from sleap_nn.tracking.candidates.local_queues import LocalQueueCandidates
from sleap_nn.tracking.track_instance import (
    TrackedInstanceFeature,
    TrackInstances,
    TrackInstanceLocalQueue,
)
from sleap_nn.tracking.utils import (
    hungarian_matching,
    greedy_matching,
    get_bbox,
    get_centroid,
    get_keypoints,
    get_mask,
    get_embedding,
    count_valid_points,
    is_bounding_box,
    is_segmentation_mask,
    compute_euclidean_distance,
    compute_iou,
    compute_mask_iou,
    compute_cosine_sim,
    cull_instances,
    cull_frame_instances,
)

# Metrics that produce a vector-valued similarity, i.e. the only ones that can score
# a 1-D appearance embedding. `oks` / `iou` / `mask_iou` are keypoint-, box- and
# mask-shaped and crash on an embedding vector.
VECTOR_SCORING_METHODS = ("cosine_sim", "euclidean_dist")

# GEOMETRIC metrics whose output is already BOUNDED, so blending them with a cosine
# similarity in [-1, 1] is meaningful as-is. `cosine_sim` is bounded too but is not
# geometric: as the geometric side of a blend it scores the cosine of raveled pixel
# coordinates (poses ~190 px apart score ~0.98), so it is deliberately absent.
BOUNDED_SCORING_METHODS = ("oks", "iou", "mask_iou")

# Metrics that are UNBOUNDED but can be blended once mapped through a bounded
# kernel with an explicit length scale. `euclidean_dist` returns negative PIXELS:
# at pixel magnitudes the appearance term is numerically inert no matter what
# weight it is given, so blending it requires `euclidean_scale` (see
# :func:`distance_to_similarity`). It is the metric `apply_tracking` auto-selects
# for single-node/centroid detections, which is why the blend has to reach it.
DISTANCE_SCORING_METHODS = ("euclidean_dist",)


def distance_to_similarity(scores: np.ndarray, scale: float) -> np.ndarray:
    """Map negative-pixel distance scores to a bounded ``(0, 1]`` similarity.

    ``exp(-d / scale)`` where ``d`` is the pixel distance (``scores`` are negative
    distances, per :func:`~sleap_nn.tracking.utils.compute_euclidean_distance`).
    The transform is strictly monotone decreasing in ``d``, so the geometric
    ORDERING of candidates is preserved exactly -- a geometry-only run's
    assignments are unchanged by it -- while the range becomes the same
    "higher-is-better, bounded above by 1" shape as ``oks`` / ``iou`` /
    ``mask_iou``, which is what :meth:`Tracker._blend_appearance` needs to combine
    it with a cosine similarity.

    ``scale`` is a length in PIXELS with no universal default: it is the distance
    at which the geometric similarity falls to ``1/e`` (~0.37), so a sensible value
    is the typical inter-frame displacement of one animal in your data. It must be
    passed explicitly (``euclidean_scale``); nothing here guesses it.

    Applied ONLY when blending. A geometry-only ``euclidean_dist`` run never
    reaches this, so its scores stay raw negative pixels and its behavior is
    byte-identical to before this existed.

    Args:
        scores: Score matrix of negative distances; ``NaN`` (no valid candidate)
            passes through as ``NaN``.
        scale: Positive length scale in pixels.

    Returns:
        Similarities in ``(0, 1]``, ``NaN`` preserved.
    """
    with np.errstate(over="ignore"):
        return np.exp(scores / float(scale))


# Cap on (detections x candidates x feature elements) for the batched scoring
# path, whose (F, M, ...) pair arrays hold several float64 copies of this many
# elements: 2**23 is 64 MB per copy.
_BATCHED_SCORES_MAX_ELEMENTS = 1 << 23


def _batchable_features(queries: list, gallery: list) -> Optional[np.dtype]:
    """The candidates' dtype if the frame's features can be stacked, else ``None``.

    The batched scoring path stacks features. It takes float64 detection features
    and candidate features that are all float64, or all float32 (the optical-flow
    tracker's shifted candidates: cv2 returns float32 points), every item an
    ``np.ndarray`` of one shape. Anything else (``None`` embeddings, ragged
    skeletons, mixed or other dtypes the per-pair functions would cast pair by
    pair) goes through the per-pair loop instead.
    """
    shape = queries[0].shape if queries and type(queries[0]) is np.ndarray else None
    for x in queries:
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.shape != shape:
            return None
    dtype = gallery[0].dtype if type(gallery[0]) is np.ndarray else None
    if dtype not in (np.float64, np.float32):
        return None
    for x in gallery:
        if type(x) is not np.ndarray or x.dtype != dtype or x.shape != shape:
            return None
    return dtype


# `compute_iou` unpacks the boxes into numpy SCALARS and picks each intersection
# edge with Python `max` / `min`, so with a float32 candidate box the arithmetic
# runs in float32 wherever every operand came from the candidate (NEP 50:
# `np.float32 - np.float32 + 1` stays float32). The batched path reproduces that
# rule; under numpy's legacy value-based promotion it would not hold, so float32
# boxes then take the per-pair loop.
_FLOAT32_SCALARS_STAY_FLOAT32 = type(np.float32(2.5) - np.float32(1.25) + 1) is (
    np.float32
)


def _iou_matrix(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """``compute_iou(q, g)`` for every pair of rows, bit for bit.

    ``queries`` are float64 ``(F, 4)`` boxes, ``gallery`` float64 or float32
    ``(M, 4)`` boxes, all finite. For float32 candidates every value
    ``compute_iou`` computes in float32 is computed in float32 here: the
    candidate's own area, an intersection side whose two edges both come from the
    candidate (Python ``max`` / ``min`` keep the FIRST operand, the detection's,
    on ties), and the product of two such sides. Everything else is float64
    arithmetic on exactly upcast values, as in ``compute_iou``.
    """
    is32 = gallery.dtype == np.float32
    g = gallery.astype(np.float64)
    a = queries[:, None, :]
    b = g[None, :, :]

    def side(lo: int, hi: int):
        lo_from_b = b[..., lo] > a[..., lo]  # max(a_lo, b_lo)
        hi_from_b = b[..., hi] < a[..., hi]  # min(a_hi, b_hi)
        width = (
            np.where(hi_from_b, b[..., hi], a[..., hi])
            - np.where(lo_from_b, b[..., lo], a[..., lo])
            + 1
        )
        own32 = None
        if is32:
            own32 = lo_from_b & hi_from_b
            own = (gallery[:, hi] - gallery[:, lo] + np.float32(1)).astype(np.float64)
            width = np.where(own32, own[None, :], width)
            own32 &= width > 0
        return np.maximum(0, width), own32

    inter_w, w32 = side(0, 2)
    inter_h, h32 = side(1, 3)
    inter = inter_w * inter_h
    if is32:
        both = w32 & h32
        inter[both] = (
            inter_w[both].astype(np.float32) * inter_h[both].astype(np.float32)
        ).astype(np.float64)
        area_b = (
            (gallery[:, 2] - gallery[:, 0] + np.float32(1))
            * (gallery[:, 3] - gallery[:, 1] + np.float32(1))
        ).astype(np.float64)
    else:
        area_b = (g[:, 2] - g[:, 0] + 1) * (g[:, 3] - g[:, 1] + 1)
    area_a = (queries[:, 2] - queries[:, 0] + 1) * (queries[:, 3] - queries[:, 1] + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return inter / (area_a[:, None] + area_b[None, :] - inter)


def _nanquantile_last_axis(values: np.ndarray, q: float) -> np.ndarray:
    """``np.nanquantile(row, q)`` (method ``linear``) of every row along the last axis.

    ``np.nanquantile`` with NaNs present falls back to a slow per-row path; this
    reproduces its arithmetic for all rows at once: the virtual index
    ``(n - 1) * q`` over the ``n`` non-NaN values, the neighbouring order
    statistics, and numpy's ``_lerp`` -- including its upper-bound rule (index
    ``>= n - 1`` reads the last value with weight ``index + 1``), which decides the
    sign of a zero result. Rows without a non-NaN value give NaN.

    The one difference: numpy orders values with a partition, this with a sort,
    so a row that mixes ``+0.0`` and ``-0.0`` (equal under comparison) can return
    the other zero. No tracker scoring function produces both signs of zero.

    Args:
        values: Array whose last axis holds the values to reduce; NaN = missing.
        q: Quantile in ``[0, 1]``.

    Returns:
        ``values.shape[:-1]`` quantiles.

    Raises:
        ValueError: ``q`` outside ``[0, 1]`` (or NaN), as ``np.nanquantile`` raises.
    """
    if not 0 <= q <= 1:
        raise ValueError("Quantiles must be in the range [0, 1]")
    ordered = np.sort(values, axis=-1)  # NaNs sort to the end
    n = (~np.isnan(values)).sum(axis=-1)
    virtual = (n - 1) * q
    previous = np.floor(virtual)
    above = virtual >= n - 1
    lo = previous.astype(np.intp)
    hi = lo + 1
    last = np.maximum(n - 1, 0)
    lo[above] = last[above]
    hi[above] = last[above]
    gamma = virtual - previous
    gamma[above] = virtual[above] + 1.0  # numpy sets the previous index to -1
    a = np.take_along_axis(ordered, lo[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(ordered, hi[..., None], axis=-1)[..., 0]
    diff = b - a
    with np.errstate(invalid="ignore"):
        out = a + diff * gamma
        late = gamma >= 0.5
        out[late] = (b - diff * (1 - gamma))[late]
    out[n == 0] = np.nan
    return out


def validate_appearance_config(
    features: str,
    scoring_method: str,
    appearance_weight: float = 0.0,
    use_flow: bool = False,
    use_kalman: bool = False,
    euclidean_scale: Optional[float] = None,
) -> None:
    """Validate the appearance (re-ID) tracking options against each other.

    The SINGLE choke point for every appearance rule that does not need the labels
    themselves, called by both :meth:`Tracker.from_config` (so direct API and legacy
    ``sleap-nn track`` callers are covered) and
    :func:`sleap_nn.inference.tracking.apply_tracking` (on its RESOLVED effective
    values, so it fails before any inference runs). Rules that need the labels --
    "do any detections actually carry a vector?", mask-vs-pose carrier routing --
    stay in ``apply_tracking``.

    Args:
        features: Resolved feature representation.
        scoring_method: Resolved association metric.
        appearance_weight: Weight on the appearance term of the blend.
        use_flow: Whether the optical-flow motion model is requested.
        use_kalman: Whether the Kalman motion model is requested.
        euclidean_scale: Length scale (px) for the distance->similarity kernel,
            required to blend appearance into ``euclidean_dist``.

    Raises:
        ValueError: For any incoherent combination, each with the reason and the
            way out.
    """
    if not 0.0 <= appearance_weight <= 1.0:
        message = (
            f"appearance_weight must be in [0.0, 1.0], got {appearance_weight}. "
            "It is the weight given to appearance (re-ID embedding cosine "
            "similarity) when blended with the geometric score: 0.0 (default) is "
            "geometry only, 1.0 is appearance only."
        )
        logger.error(message)
        raise ValueError(message)

    if appearance_weight > 0.0 and features == "embeddings":
        message = (
            "appearance_weight blends appearance INTO a geometric score, but "
            "features='embeddings' is already appearance-only -- the blend would "
            "mix appearance with itself. Pair appearance_weight with a geometric "
            "feature (e.g. features='keypoints'), or drop it and keep "
            "features='embeddings' for the appearance-only regime."
        )
        logger.error(message)
        raise ValueError(message)

    if features == "embeddings":
        # cosine_sim / euclidean_dist are the only vector-valued metrics; oks / iou /
        # mask_iou are keypoint/box/mask shaped and crash on a 1-D embedding vector
        # (`compute_oks` raises AxisError on a (D,) array).
        if scoring_method not in VECTOR_SCORING_METHODS:
            message = (
                "features='embeddings' requires scoring_method='cosine_sim' (or "
                f"'euclidean_dist'); got {scoring_method!r}. Leave "
                "--scoring_method unset to auto-select cosine_sim."
            )
            logger.error(message)
            raise ValueError(message)
        # Appearance matching is image-free; the motion models shift KEYPOINTS and
        # would feed the shifted pose in as the "embedding" (get_embedding passes an
        # ndarray through unchanged), scoring finite garbage.
        if use_flow or use_kalman:
            message = (
                "Embedding (appearance) tracking does not support motion models "
                "(--use_flow / --use_kalman)."
            )
            logger.error(message)
            raise ValueError(message)

    if appearance_weight > 0.0:
        if use_flow or use_kalman:
            message = (
                "appearance_weight does not support motion models (--use_flow / "
                "--use_kalman): the motion models score SHIFTED keypoints, which "
                "the appearance blend has no counterpart for. Track without a "
                "motion model, or drop appearance_weight."
            )
            logger.error(message)
            raise ValueError(message)
        # Blending requires the two terms to live on comparable scales. Cosine
        # similarity is in [-1, 1]; `euclidean_dist` is negative PIXELS, so at any
        # realistic image scale the geometric term would dominate by two orders of
        # magnitude and the weight would be silently inert. `distance_to_similarity`
        # fixes that, but only with a length scale, and there is no universal
        # default -- so require it rather than guess.
        if scoring_method in DISTANCE_SCORING_METHODS:
            if euclidean_scale is None:
                message = (
                    f"appearance_weight with scoring_method={scoring_method!r} "
                    "requires euclidean_scale (--euclidean_scale): that score is "
                    "negative PIXELS, so it must be mapped through a bounded "
                    "kernel before appearance can be blended into it, and the "
                    "kernel needs a length scale. Pass the typical inter-frame "
                    "displacement of one animal, in pixels (the distance at which "
                    "the geometric similarity falls to ~0.37); "
                    "`sleap_nn.evaluation.motion_diagnostic` on TRACKED labels "
                    "(e.g. a geometry-only tracking run) reports it as "
                    "`median_step_px`. Alternatively track by appearance "
                    "alone with features='embeddings', which is measured best "
                    "where geometry is weak."
                )
                logger.error(message)
                raise ValueError(message)
            if not euclidean_scale > 0:
                message = (
                    f"euclidean_scale must be a positive number of pixels, got "
                    f"{euclidean_scale}."
                )
                logger.error(message)
                raise ValueError(message)
        elif scoring_method not in BOUNDED_SCORING_METHODS:
            reason = (
                "cosine_sim is the APPEARANCE metric: as the geometric side of the "
                "blend it would score the cosine of raw coordinates, which is near 1 "
                "for any two poses"
                if scoring_method == "cosine_sim"
                else f"scoring_method={scoring_method!r} is neither"
            )
            message = (
                "appearance_weight requires a geometric score that is bounded, or "
                f"mappable to one; {reason}. Use 'oks' (poses), 'iou' (boxes), "
                "'mask_iou' (masks), or 'euclidean_dist' with --euclidean_scale."
            )
            logger.error(message)
            raise ValueError(message)


@attrs.define
class Tracker:
    """Simple Pose Tracker.

    This is the base class for all Trackers. This module handles tracking instances
    across frames by creating new track IDs (or) assigning track IDs to each predicted
    instance when the `.track()` is called. This class is initialized in the `Predictor`
    classes.

    Attributes:
        candidate: Instance of either `FixedWindowCandidates` or `LocalQueueCandidates`.
        min_match_points: Minimum support for match candidates: non-NaN keypoints,
            or foreground area (px) for `features="masks"`. Default: 0.
        features: Feature representation for the candidates to update current detections.
            One of [`keypoints`, `centroids`, `bboxes`, `masks`, `embeddings`]. `masks`
            tracks bottom-up segmentation `PredictedSegmentationMask` objects;
            `embeddings` tracks by the appearance vector attached by the
            `embedding` (re-ID) model (works on pose `PredictedInstance` *and* mask
            `PredictedSegmentationMask` carriers), scored by `cosine_sim`.
            Default: `keypoints`.
        scoring_method: Method to compute association score between features from the
            current frame and the previous tracks. One of [`oks`, `cosine_sim`, `iou`,
            `mask_iou`, `euclidean_dist`]. `mask_iou` is the pixel IoU between two
            segmentation masks (pair with `features="masks"`); `cosine_sim` is the
            appearance similarity between two embedding vectors (pair with
            `features="embeddings"`). Default: `oks`.
        scoring_reduction: Method to aggregate and reduce multiple scores if there are
            several detections associated with the same track. One of [`mean`, `max`,
            `robust_quantile`]. Default: `mean`.
        track_matching_method: Track matching algorithm. One of `hungarian`, `greedy.
            Default: `hungarian`.
        robust_best_instance: If the value is between 0 and 1
            (excluded), use a robust quantile similarity score for the
            track. If the value is 1, use the max similarity (non-robust).
            For selecting a robust score, 0.95 is a good value.
        euclidean_scale: Length scale in PIXELS used to map a `euclidean_dist`
            score to a bounded similarity when blending appearance into it
            (`exp(-d / euclidean_scale)`; see `distance_to_similarity`). Read only
            when `appearance_weight > 0` and `scoring_method="euclidean_dist"`, and
            required there. `None` (default) elsewhere; a geometry-only distance
            run is unaffected. Default: `None`.
        use_flow: If True, `FlowShiftTracker` is used, where the poses are matched using
            optical flow shifts. Default: `False`.
        is_local_queue: `True` if `LocalQueueCandidates` is used else `False`.
        track_name_offset: Added to a new track's numeric ID when naming its
            `sio.Track` (`track_{id + offset}`). Track IDs restart at 0 in every
            tracker, so a caller that runs one fresh tracker per video (see
            `apply_tracking`) sets this to keep names unique across videos. Names
            only -- matching never reads it. Default: 0.

    """

    candidate: Union[FixedWindowCandidates, LocalQueueCandidates] = (
        FixedWindowCandidates()
    )
    min_match_points: int = 0
    features: str = "keypoints"
    scoring_method: str = "oks"
    scoring_reduction: str = "mean"
    track_matching_method: str = "hungarian"
    robust_best_instance: float = 1.0
    oks_stddev: float = 0.025
    appearance_weight: float = 0.0
    euclidean_scale: Optional[float] = None
    use_flow: bool = False
    is_local_queue: bool = False
    tracking_target_instance_count: Optional[int] = None
    tracking_pre_cull_to_target: int = 0
    tracking_pre_cull_iou_threshold: float = 0
    track_name_offset: int = 0
    _scoring_functions: Dict[str, Any] = {
        "oks": compute_oks,
        "iou": compute_iou,
        "mask_iou": compute_mask_iou,
        "cosine_sim": compute_cosine_sim,
        "euclidean_dist": compute_euclidean_distance,
    }
    _scoring_reduction_methods: Dict[str, Any] = {
        "mean": np.nanmean,
        "max": np.nanmax,
        # `robust_quantile` is resolved per-instance in `get_scores` so it honors
        # `self.robust_best_instance`; this entry only registers the valid key
        # (a class-level functools.partial would freeze `q` at the class default).
        "robust_quantile": np.nanmax,
    }
    _feature_methods: Dict[str, Any] = {
        "keypoints": get_keypoints,
        "centroids": get_centroid,
        "bboxes": get_bbox,
        "masks": get_mask,
        "embeddings": get_embedding,
    }
    _track_matching_methods: Dict[str, Any] = {
        "hungarian": hungarian_matching,
        "greedy": greedy_matching,
    }
    _track_objects: Dict[int, sio.Track] = attrs.field(factory=dict)
    # id(candidate source) -> (source, its `count_valid_points`), for the
    # candidates scored on the previous frame. A candidate stays in the window for
    # up to `window_size` frames; this counts it once instead of once per frame.
    _candidate_support: Dict[int, tuple] = attrs.field(init=False, factory=dict)

    @property
    def needs_image(self) -> bool:
        """Whether `track` reads the frame's pixels (only optical flow does)."""
        return False

    @classmethod
    def from_config(
        cls,
        window_size: int = 5,
        min_new_track_points: int = 0,
        candidates_method: str = "fixed_window",
        min_match_points: int = 0,
        features: str = "keypoints",
        scoring_method: str = "oks",
        scoring_reduction: str = "mean",
        robust_best_instance: float = 1.0,
        oks_stddev: Optional[float] = None,
        euclidean_scale: Optional[float] = None,
        appearance_weight: float = 0.0,
        track_matching_method: str = "hungarian",
        max_tracks: Optional[int] = None,
        use_flow: bool = False,
        of_img_scale: float = 1.0,
        of_window_size: int = 21,
        of_max_levels: int = 3,
        use_kalman: bool = False,
        kf_track_features: str = "centroid",
        kf_init_frame_count: int = 10,
        kf_node_indices: Optional[List[int]] = None,
        kf_reset_gap_size: int = 5,
        kf_prediction_blend: float = 0.5,
        kf_gate_step_mult: float = 8.0,
        kf_min_gate_px: float = 40.0,
        kf_velocity_cap_mult: float = 3.0,
        kf_min_velocity_cap_px: float = 15.0,
        tracking_target_instance_count: Optional[int] = None,
        tracking_pre_cull_to_target: int = 0,
        tracking_pre_cull_iou_threshold: float = 0,
    ):
        """Create `Tracker` from config.

        Args:
            window_size: Number of frames to look for in the candidate instances to match
                with the current detections. Default: 5.
            min_new_track_points: We won't spawn a new track for an instance with
                fewer than this many non-nan points (for `features="masks"`, this
                is read as a foreground-area floor in px). Default: 0.
            candidates_method: Either of `fixed_window` or `local_queues`. In fixed window
                method, candidates from the last `window_size` frames. In local queues,
                last `window_size` instances for each track ID is considered for matching
                against the current detection. Default: `fixed_window`.
            min_match_points: Minimum support for match candidates: non-NaN
                keypoints, or foreground area (px) for `features="masks"`. Default: 0.
            features: Feature representation for the candidates to update current detections.
                One of [`keypoints`, `centroids`, `bboxes`, `masks`, `embeddings`].
                `embeddings` tracks by the appearance vector (pair with
                `scoring_method="cosine_sim"`). Default: `keypoints`.
            scoring_method: Method to compute association score between features from the
                current frame and the previous tracks. One of [`oks`, `cosine_sim`, `iou`,
                `mask_iou`, `euclidean_dist`]. Default: `oks`.
            scoring_reduction: Method to aggregate and reduce multiple scores if there are
                several detections associated with the same track. One of [`mean`, `max`,
                `robust_quantile`]. Default: `mean`.
            robust_best_instance: If the value is between 0 and 1
                (excluded), use a robust quantile similarity score for the
                track. If the value is 1, use the max similarity (non-robust).
                For selecting a robust score, 0.95 is a good value.
            track_matching_method: Track matching algorithm. One of `hungarian`, `greedy.
                Default: `hungarian`.
            max_tracks: Maximum number of new tracks to be created to avoid redundant
                tracks. Honored only by the `local_queues` candidate maker; setting it
                with `candidates_method="fixed_window"` auto-switches the method to
                `local_queues` (logged at INFO) so the cap is enforced. Default: None.
            use_flow: If True, `FlowShiftTracker` is used, where the poses are matched using
            optical flow shifts. Default: `False`.
            of_img_scale: Factor to scale the images by when computing optical flow. Decrease
                this to increase performance at the cost of finer accuracy. Sometimes
                decreasing the image scale can improve performance with fast movements.
                Default: 1.0. (only if `use_flow` is True)
            of_window_size: Optical flow window size to consider at each pyramid scale
                level. Default: 21. (only if `use_flow` is True)
            of_max_levels: Number of pyramid scale levels to consider. This is different
                from the scale parameter, which determines the initial image scaling.
                Default: 3. (only if `use_flow` is True)
            oks_stddev: Keypoint-spread normalization constant for `oks` scoring;
                larger is more tolerant of localization error. `None` (default)
                auto-resolves to 0.1 for `kf_track_features="keypoints"` (whose per-node
                prediction is noisier) and 0.025 otherwise.
            appearance_weight: Weight given to APPEARANCE (re-ID embedding cosine
                similarity) when blended with the geometric association score:
                `(1 - w) * geometry + w * appearance`. `0.0` (default) is geometry
                only and byte-identical to not passing it; `0.15`-`0.5` uses
                appearance as a complementary cue, which beats either cue alone on
                dense continuous video; `1.0` is appearance only. Requires
                embeddings on the detections, and a GEOMETRIC `features` --
                `features='embeddings'` is already appearance-only and is
                rejected. Pairs with no appearance evidence keep their geometric
                score rather than blending toward NaN. Default: `0.0`.
            Blending into `scoring_method="euclidean_dist"` additionally requires
            `euclidean_scale`, since that score is unbounded pixels.
            euclidean_scale: Length scale in PIXELS for the distance->similarity
                kernel used when blending appearance into `euclidean_dist`
                (`exp(-d / euclidean_scale)`). Pass the typical inter-frame
                displacement of one animal; there is no universal default, so it
                is required for that combination and ignored otherwise.
                Default: `None`.
            use_kalman: If True, `KalmanShiftTracker` is used, where poses are predicted
                with a per-track constant-velocity Kalman filter. Requires
                `tracking_target_instance_count` (or `max_tracks`) and is mutually
                exclusive with `use_flow`. Default: `False`.
            kf_track_features: What the Kalman motion model tracks: `centroid` (default;
                rigid translation of the last pose) or `keypoints` (per-node poses;
                noisier, pair with a larger `oks_stddev` or `features="bboxes"` +
                `scoring_method="iou"`). (only if `use_kalman` is True)
            kf_init_frame_count: Number of warm-up frames tracked with the base path
                before the Kalman filters are fit via EM. Default: 10.
                (only if `use_kalman` is True)
            kf_node_indices: Skeleton node (row) indices to track with the motion model.
                `None` uses all nodes. Default: None. (only if `use_kalman` is True)
            kf_reset_gap_size: Number of consecutive missed frames after which a stale
                track's filter is reset. Default: 5. (only if `use_kalman` is True)
            kf_prediction_blend: Weight of the motion prediction when blending with the
                last observation to form the scoring candidate. Default: 0.5.
                (only if `use_kalman` is True)
            kf_gate_step_mult: Measurement gate as a multiple of the track's median
                step. Default: 8.0. (only if `use_kalman` is True)
            kf_min_gate_px: Floor (px) for the measurement gate. Default: 40.0.
                (only if `use_kalman` is True)
            kf_velocity_cap_mult: Cap on learned velocity as a multiple of the track's
                median step. Default: 3.0. (only if `use_kalman` is True)
            kf_min_velocity_cap_px: Floor (px/frame) for the velocity cap. Default: 15.0.
                (only if `use_kalman` is True)
            tracking_target_instance_count: Target number of instances to track per frame. (default: None)
            tracking_pre_cull_to_target: If non-zero and target_instance_count is also non-zero, then cull instances over target count per frame *before* tracking. (default: 0)
            tracking_pre_cull_iou_threshold: If non-zero and pre_cull_to_target also set, then use IOU threshold to remove overlapping instances over count *before* tracking. (default: 0)

        """
        # `max_tracks` is enforced only by the `local_queues` candidate maker
        # (`LocalQueueCandidates.get_new_track_id` returns `None` past the cap);
        # `fixed_window` silently ignores it and mints unbounded track IDs. When a
        # caller asks for a track cap under `fixed_window`, switch to `local_queues`
        # -- the candidate method designed for a fixed identity count -- so the cap
        # is actually honored. This is the universal safety net: every tracking
        # entry point (CLI, `run_inference`/`run_tracker`, `apply_tracking`, direct
        # API use) flows through `from_config` (sleap#2720, #582).
        if max_tracks is not None and candidates_method == "fixed_window":
            logger.info(
                f"max_tracks={max_tracks} was set with "
                "candidates_method='fixed_window', which ignores it; switching to "
                "candidates_method='local_queues' to honor the track cap."
            )
            candidates_method = "local_queues"

        if candidates_method == "fixed_window":
            candidate = FixedWindowCandidates(
                window_size=window_size,
                min_new_track_points=min_new_track_points,
            )
            is_local_queue = False

        elif candidates_method == "local_queues":
            candidate = LocalQueueCandidates(
                window_size=window_size,
                max_tracks=max_tracks,
                min_new_track_points=min_new_track_points,
            )
            is_local_queue = True

        else:
            message = f"{candidates_method} is not a valid method. Please choose one of [`fixed_window`, `local_queues`]"
            logger.error(message)
            raise ValueError(message)

        # Every appearance rule that does not need the labels, in one place, so the
        # legacy `sleap-nn track` command and direct API callers are guarded too --
        # not just `apply_tracking` (which validates its RESOLVED values through the
        # same function, before any inference runs).
        validate_appearance_config(
            features=features,
            scoring_method=scoring_method,
            appearance_weight=appearance_weight,
            use_flow=use_flow,
            use_kalman=use_kalman,
            euclidean_scale=euclidean_scale,
        )

        if features == "embeddings" and appearance_weight == 0.0:
            # The G4 result: appearance-only association LOSES to geometry on dense
            # continuous video, where geometry is highly informative. It is the right
            # choice for sparse frames and post-occlusion recovery, where geometry has
            # no signal at all -- but on continuous video a blend beats either alone.
            logger.info(
                "features='embeddings' tracks by appearance ALONE. On dense "
                "continuous video that is measurably worse than geometry; consider "
                "a geometric feature with appearance_weight=0.15-0.5 to use "
                "appearance as a complementary cue instead."
            )

        if use_kalman and use_flow:
            message = (
                "`use_kalman` and `use_flow` are mutually exclusive; choose one "
                "tracker (Kalman tracking does not use optical flow)."
            )
            logger.error(message)
            raise ValueError(message)

        if use_kalman and tracking_target_instance_count is None and max_tracks is None:
            message = (
                "Kalman tracking requires a known target identity count: pass "
                "`tracking_target_instance_count` (or `max_tracks` / `--max_instances`)."
            )
            logger.error(message)
            raise ValueError(message)

        if use_kalman and kf_track_features not in ("centroid", "keypoints"):
            message = (
                f"Invalid kf_track_features={kf_track_features!r}; choose 'centroid' "
                "(default) or 'keypoints'."
            )
            logger.error(message)
            raise ValueError(message)

        # Resolve the OKS tolerance: the per-node 'keypoints' prediction is noisier, so
        # the strict default stddev (0.025) collapses its similarity scores; default it
        # to 0.1 (validated on synthetic + real data). Centroid/base keep 0.025. An
        # explicit oks_stddev always wins.
        if oks_stddev is None:
            oks_stddev = (
                0.1 if (use_kalman and kf_track_features == "keypoints") else 0.025
            )

        if use_kalman:
            return KalmanShiftTracker(
                candidate=candidate,
                min_match_points=min_match_points,
                features=features,
                scoring_method=scoring_method,
                scoring_reduction=scoring_reduction,
                robust_best_instance=robust_best_instance,
                oks_stddev=oks_stddev,
                track_matching_method=track_matching_method,
                kf_track_features=kf_track_features,
                kf_init_frame_count=kf_init_frame_count,
                kf_node_indices=kf_node_indices,
                kf_reset_gap_size=kf_reset_gap_size,
                kf_prediction_blend=kf_prediction_blend,
                kf_gate_step_mult=kf_gate_step_mult,
                kf_min_gate_px=kf_min_gate_px,
                kf_velocity_cap_mult=kf_velocity_cap_mult,
                kf_min_velocity_cap_px=kf_min_velocity_cap_px,
                is_local_queue=is_local_queue,
                tracking_target_instance_count=tracking_target_instance_count,
                tracking_pre_cull_to_target=tracking_pre_cull_to_target,
                tracking_pre_cull_iou_threshold=tracking_pre_cull_iou_threshold,
            )

        if use_flow:
            return FlowShiftTracker(
                candidate=candidate,
                min_match_points=min_match_points,
                features=features,
                scoring_method=scoring_method,
                scoring_reduction=scoring_reduction,
                robust_best_instance=robust_best_instance,
                oks_stddev=oks_stddev,
                track_matching_method=track_matching_method,
                img_scale=of_img_scale,
                of_window_size=of_window_size,
                of_max_levels=of_max_levels,
                is_local_queue=is_local_queue,
                tracking_target_instance_count=tracking_target_instance_count,
                tracking_pre_cull_to_target=tracking_pre_cull_to_target,
                tracking_pre_cull_iou_threshold=tracking_pre_cull_iou_threshold,
            )

        tracker = cls(
            candidate=candidate,
            min_match_points=min_match_points,
            features=features,
            scoring_method=scoring_method,
            scoring_reduction=scoring_reduction,
            robust_best_instance=robust_best_instance,
            oks_stddev=oks_stddev,
            appearance_weight=appearance_weight,
            euclidean_scale=euclidean_scale,
            track_matching_method=track_matching_method,
            use_flow=use_flow,
            is_local_queue=is_local_queue,
            tracking_target_instance_count=tracking_target_instance_count,
            tracking_pre_cull_to_target=tracking_pre_cull_to_target,
            tracking_pre_cull_iou_threshold=tracking_pre_cull_iou_threshold,
        )
        return tracker

    def track(
        self,
        untracked_instances: List[sio.PredictedInstance],
        frame_idx: int,
        image: np.ndarray = None,
    ) -> List[sio.PredictedInstance]:
        """Assign track IDs to the untracked list of `sio.PredictedInstance` objects.

        Args:
            untracked_instances: List of untracked `sio.PredictedInstance` objects.
            frame_idx: Frame index of the predicted instances.
            image: Source image if visual features are to be used (also when using flow).

        Returns:
            List of `sio.PredictedInstance` objects, each having an assigned track.
        """
        # Pre-cull is pose-only (cull_frame_instances uses score / bbox) and only
        # ever removes predictions: user-labeled frames reach here with
        # `lf.user_instances`, which are passed through untouched. Segmentation
        # masks and bounding boxes are scoped out of cull (apply_tracking rejects
        # the pre-cull flags in mask and box mode, so this is belt-and-braces).
        masks_input = bool(untracked_instances) and (
            is_segmentation_mask(untracked_instances[0])
            or is_bounding_box(untracked_instances[0])
        )
        if (
            not masks_input
            and self.tracking_target_instance_count is not None
            and self.tracking_target_instance_count
            and self.tracking_pre_cull_to_target
        ):
            untracked_instances = cull_frame_instances(
                untracked_instances,
                self.tracking_target_instance_count,
                self.tracking_pre_cull_iou_threshold,
            )
        # get features for the untracked instances.
        current_instances = self.get_features(untracked_instances, frame_idx, image)

        candidates_list = (
            self.generate_candidates()
        )  # either Deque/ DefaultDict for FixedWindow/ LocalQueue candidate.

        if candidates_list:
            # if track queue is not empty

            # update candidates if needed and get the features from previous tracked instances.
            candidates_feature_dict = self.update_candidates(candidates_list, image)

            # scoring function
            scores = self.get_scores(current_instances, candidates_feature_dict)
            cost_matrix = self.scores_to_cost_matrix(scores)

            # track assignment
            current_tracked_instances = self.assign_tracks(
                current_instances, cost_matrix
            )

        else:
            # Initialize the tracker queue if empty.
            current_tracked_instances = self.candidate.add_new_tracks(current_instances)

        # convert the `current_instances` back to `List[sio.PredictedInstance]` objects.
        if self.is_local_queue:
            new_pred_instances = []
            for instance in current_tracked_instances:
                if instance.track_id is not None:
                    if instance.track_id not in self._track_objects:
                        self._track_objects[instance.track_id] = sio.Track(
                            f"track_{instance.track_id + self.track_name_offset}"
                        )
                    instance.src_instance.track = self._track_objects[instance.track_id]
                    instance.src_instance.tracking_score = instance.tracking_score
                new_pred_instances.append(instance.src_instance)

        else:
            new_pred_instances = []
            for idx, inst in enumerate(current_tracked_instances.src_instances):
                track_id = current_tracked_instances.track_ids[idx]
                if track_id is not None:
                    if track_id not in self._track_objects:
                        self._track_objects[track_id] = sio.Track(
                            f"track_{track_id + self.track_name_offset}"
                        )
                    inst.track = self._track_objects[track_id]
                    inst.tracking_score = current_tracked_instances.tracking_scores[idx]
                    new_pred_instances.append(inst)

        return new_pred_instances

    def get_features(
        self,
        untracked_instances: List[sio.PredictedInstance],
        frame_idx: int,
        image: np.ndarray = None,
    ) -> Union[TrackInstances, List[TrackInstanceLocalQueue]]:
        """Get features for the current untracked instances.

        The feature can either be an embedding of cropped image around each instance (visual feature),
        the bounding box coordinates, or centroids, or the poses as a feature.

        Args:
            untracked_instances: List of untracked `sio.PredictedInstance` objects.
            frame_idx: Frame index of the current untracked instances.
            image: Image of the current frame if visual features are to be used.

        Returns:
            `TrackInstances` object or `List[TrackInstanceLocalQueue]` with the features
            assigned for the untracked instances and track_id set as `None`.
        """
        if self.features not in self._feature_methods:
            message = "Invalid `features` argument. Please provide one of `keypoints`, `centroids`, `bboxes`, `masks` and `embeddings`"
            logger.error(message)
            raise ValueError(message)

        feature_method = self._feature_methods[self.features]
        feature_list = []
        for pred_instance in untracked_instances:
            feature_list.append(feature_method(pred_instance))

        current_instances = self.candidate.get_track_instances(
            feature_list, untracked_instances, frame_idx=frame_idx, image=image
        )

        return current_instances

    def generate_candidates(self):
        """Get the tracked instances from tracker queue."""
        return self.candidate.tracker_queue

    def update_candidates(
        self, candidates_list: Union[Deque, DefaultDict[int, Deque]], image: np.ndarray
    ) -> Dict[int, TrackedInstanceFeature]:
        """Return dictionary with the features of tracked instances.

        Args:
            candidates_list: List of tracked instances from tracker queue to consider.
            image: Image of the current untracked frame. (used for flow shift tracker)

        Returns:
            Dictionary with keys as track IDs and values as the list of `TrackedInstanceFeature`.
        """
        if isinstance(self.candidate, FixedWindowCandidates):
            # Gathers every track's candidates in one pass over the window.
            return defaultdict(
                list,
                self.candidate.get_features_by_track(
                    self.candidate.current_tracks, candidates_list
                ),
            )
        candidates_feature_dict = defaultdict(list)
        for track_id in self.candidate.current_tracks:
            candidates_feature_dict[track_id].extend(
                self.candidate.get_features_from_track_id(track_id, candidates_list)
            )
        return candidates_feature_dict

    def get_scores(
        self,
        current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]],
        candidates_feature_dict: Dict[int, TrackedInstanceFeature],
    ):
        """Compute association score between untracked and tracked instances.

        For visual feature vectors, this can be `cosine_sim`, for bounding boxes
        it could be `iou`, for centroids it could be `euclidean_dist`, and for poses it
        could be `oks`.

        Args:
            current_instances: `TrackInstances` object or `List[TrackInstanceLocalQueue]`
                with features and unassigned tracks.
            candidates_feature_dict: Dictionary with keys as track IDs and values as the
                list of `TrackedInstanceFeature`.

        Returns:
            scores: Score matrix of shape (num_new_instances, num_existing_tracks)
        """
        if self.scoring_method not in self._scoring_functions:
            message = "Invalid `scoring_method` argument. Please provide one of `oks`, `cosine_sim`, `iou`, `mask_iou`, and `euclidean_dist`."
            logger.error(message)
            raise ValueError(message)

        if self.scoring_reduction not in self._scoring_reduction_methods:
            message = "Invalid `scoring_reduction` argument. Please provide one of `mean`, `max`, and `robust_quantile`."
            logger.error(message)
            raise ValueError(message)

        scoring_method = self._scoring_functions[self.scoring_method]
        if self.scoring_method == "oks":
            # OKS tolerance is configurable: a larger stddev is more forgiving of
            # localization error, which matters for the noisier per-keypoint Kalman
            # prediction (`kf_track_features="keypoints"`).
            scoring_method = functools.partial(compute_oks, stddev=self.oks_stddev)
        scoring_reduction = self._scoring_reduction_methods[self.scoring_reduction]
        if self.scoring_reduction == "robust_quantile":
            # Resolve at runtime so the per-instance `robust_best_instance` is
            # honored (a class-level partial freezes `q` at the class default).
            # `nanquantile` matches the NaN-handling of `nanmean`/`nanmax`.
            scoring_reduction = functools.partial(
                np.nanquantile, q=self.robust_best_instance
            )

        if self.features == "embeddings" and self.scoring_method == "cosine_sim":
            # Appearance-only association: the feature IS the detection's appearance
            # vector, so the vectorized cosine matrix the blend uses computes the
            # per-pair loop below (same `min_match_points` filter, same reduction,
            # NaN for "no vector"; equal to ~1e-15), in one matmul instead of one
            # Python call per (detection, candidate) pair -- ~10x faster at 10
            # animals, and without the loop's "Mean of empty slice" warning on
            # vector-less pairs. The one divergence: vectors of a dimension other
            # than the frame's first query (two models' vectors mixed in one file)
            # are NaN'd rather than scored against same-dimension candidates.
            # (`appearance_weight` is rejected with `features="embeddings"`, so there
            # is nothing to blend here.)
            return self._appearance_scores(
                current_instances, candidates_feature_dict, scoring_reduction
            )

        # Get list of features for the `current_instances`.
        if self.is_local_queue:
            current_instances_features = [x.feature for x in current_instances]
        else:
            current_instances_features = [x for x in current_instances.features]

        # Column order of the score matrix. `current_tracks` is rebuilt on every
        # access for fixed windows, so read it once.
        track_ids = list(self.candidate.current_tracks)

        # Candidates with min support (non-NaN keypoints, or mask area px for
        # segmentation masks). The filter does not depend on the detection, so it
        # runs once per frame rather than once per (detection, track) pair, and a
        # candidate's count is reused while it stays in the window (the cache holds
        # the source object, so its id cannot be recycled while cached). This
        # assumes a candidate's points do not change while it is in the window.
        previous_support = self._candidate_support
        support = {}
        candidate_features = []
        for track_id in track_ids:
            features = []
            for x in candidates_feature_dict[track_id]:
                src = x.src_predicted_instance
                entry = previous_support.get(id(src))
                if entry is None or entry[0] is not src:
                    entry = (src, count_valid_points(src))
                support[id(src)] = entry
                if entry[1] > self.min_match_points:
                    features.append(x.feature)
            candidate_features.append(features)
        self._candidate_support = support

        scores = self._batched_scores(current_instances_features, candidate_features)
        if scores is None:
            scores = np.zeros((len(current_instances_features), len(track_ids)))
            for f_idx, f in enumerate(current_instances_features):
                for t_idx, features in enumerate(candidate_features):
                    scores_trackid = [scoring_method(f, x) for x in features]
                    # An empty candidate list (all filtered by `min_match_points`)
                    # reduces to NaN (-> inf cost in `scores_to_cost_matrix`); guard
                    # explicitly because `np.nanmax([])` raises (`np.nanmean([])` /
                    # `np.nanquantile([])` return NaN, but `max` must not crash).
                    score_trackid = (
                        np.nan
                        if not scores_trackid
                        else scoring_reduction(scores_trackid)
                    )
                    scores[f_idx][t_idx] = score_trackid

        if self.appearance_weight > 0.0:
            scores = self._blend_appearance(
                scores, current_instances, candidates_feature_dict, scoring_reduction
            )

        return scores

    def _batched_scores(
        self,
        current_features: list,
        candidate_features: List[list],
    ) -> Optional[np.ndarray]:
        """Score matrix of :meth:`get_scores` with one scoring call per frame.

        Stacks the frame's detection features ``(F, ...)`` and every candidate
        feature ``(M, ...)``, scores all pairs at once, and reduces each track's
        block of columns. Returns exactly what the per-pair loop returns, bit for
        bit, or ``None`` when the inputs fall outside the cases this covers
        (masks, embeddings, ragged or mixed-dtype features, non-finite boxes for
        ``iou``, or more than ``_BATCHED_SCORES_MAX_ELEMENTS`` pair elements) so the
        caller runs the per-pair loop instead.

        Candidate features may be float32: ``FlowShiftTracker``'s shifted
        candidates are, because cv2 optical flow returns float32 points (and their
        centroids / boxes are then computed in float32, before scoring). ``oks``
        and ``euclidean_dist`` score them as their exact float64 upcast, which is
        what the per-pair functions do before any arithmetic (``compute_oks``
        subtracts them from the float64 detection; ``compute_euclidean_distance``
        casts both operands to float64). ``iou`` keeps ``compute_iou``'s float32
        steps (:func:`_iou_matrix`).

        Bit-identity rests on: ``compute_oks`` broadcasting the same per-pair
        arithmetic over ``(F, M)``; the euclidean sum of squares going through the
        same BLAS dot product (``matmul`` of 1xK by Kx1) as ``d.dot(d)`` /
        ``np.linalg.norm``; and each track being reduced over exactly its own
        candidates (tracks are grouped by candidate count, never NaN-padded, and
        gathered C-contiguous, so ``nanmean`` sums the same elements in the same
        order). NaN scores may differ in their payload bits, which nothing reads:
        a NaN score becomes an infinite cost.

        Args:
            current_features: Features of the frame's detections, in row order.
            candidate_features: Per track (column order), the features of the
                candidates that passed ``min_match_points``.

        Returns:
            ``(len(current_features), len(candidate_features))`` scores, or ``None``.
        """
        n_rows, n_cols = len(current_features), len(candidate_features)
        if self.features not in ("keypoints", "centroids", "bboxes"):
            return None
        if self.scoring_method not in ("oks", "euclidean_dist", "iou"):
            return None
        counts = np.array([len(c) for c in candidate_features], dtype=np.intp)
        scores = np.full((n_rows, n_cols), np.nan)
        if n_rows == 0 or n_cols == 0:
            return np.zeros((n_rows, n_cols))
        if not counts.any():
            return scores
        flat = [x for c in candidate_features for x in c]
        gallery_dtype = _batchable_features(current_features, flat)
        if gallery_dtype is None:
            return None
        if n_rows * len(flat) * current_features[0].size > _BATCHED_SCORES_MAX_ELEMENTS:
            # The pair arrays would be large (the per-pair loop runs in constant
            # memory); the loop gives the same scores.
            return None
        queries = np.stack(current_features)
        gallery = np.stack(flat)

        if self.scoring_method == "oks":
            if queries.ndim != 3:
                return None
            pair_scores = compute_oks(
                queries, gallery.astype(np.float64, copy=False), stddev=self.oks_stddev
            )
        elif self.scoring_method == "euclidean_dist":
            gallery = gallery.astype(np.float64, copy=False)
            diff = (queries[:, None] - gallery[None]).reshape(n_rows, len(flat), -1)
            if diff.shape[-1] == 0:
                return None
            # (F, M, 1, K) @ (F, M, K, 1): one dot product per pair, the same
            # routine `compute_euclidean_distance` reaches via `d.dot(d)` or
            # `np.linalg.norm` (an einsum sum of squares differs in the last bit).
            sq = np.matmul(diff[..., None, :], diff[..., :, None])[..., 0, 0]
            with np.errstate(invalid="ignore", over="ignore"):
                pair_scores = -np.sqrt(sq)
            pair_scores[~np.isfinite(pair_scores)] = np.nan
        else:  # iou
            if queries.ndim != 2 or queries.shape[1] != 4:
                return None
            if not (np.isfinite(queries).all() and np.isfinite(gallery).all()):
                return None  # `compute_iou`'s Python max/min treat NaN differently
            if gallery_dtype == np.float32 and not _FLOAT32_SCALARS_STAY_FLOAT32:
                return None
            pair_scores = _iou_matrix(queries, gallery)

        # Reduce each track over its own block of columns. Tracks with the same
        # candidate count share one (F, T_n, n) gather and one reduction call.
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for n in np.unique(counts):
            if n == 0:
                continue  # no candidate -> NaN, as in the per-pair loop
            cols = np.flatnonzero(counts == n)
            # C order matters: the gather alone comes back with the candidate axis
            # outermost in memory, and numpy then sums it sequentially instead of
            # with the pairwise summation a 1-D `nanmean` uses (last-bit changes).
            block = np.ascontiguousarray(
                pair_scores[:, starts[cols][:, None] + np.arange(n)]
            )
            if self.scoring_reduction == "mean":
                reduced = np.nanmean(block, axis=2)
            elif self.scoring_reduction == "max":
                reduced = np.nanmax(block, axis=2)
            else:  # robust_quantile
                reduced = _nanquantile_last_axis(block, self.robust_best_instance)
            scores[:, cols] = reduced
        return scores

    def _source_detections(
        self, current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]]
    ) -> list:
        """The frame's SOURCE detections, in row order of the score matrix.

        The one place that knows how the two candidate layouts store them
        (`TrackInstanceLocalQueue.src_instance` per row vs. `TrackInstances.src_instances`),
        so the appearance cue and the spawn-feasibility check below read the same list.
        """
        if self.is_local_queue:
            return [x.src_instance for x in current_instances]
        return list(current_instances.src_instances)

    def _source_detection(
        self,
        current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]],
        row: int,
    ):
        """The source detection for score-matrix row ``row``, or ``None`` if absent."""
        sources = self._source_detections(current_instances)
        if 0 <= row < len(sources):
            return sources[row]
        return None

    def _appearance_scores(
        self,
        current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]],
        candidates_feature_dict: Dict[int, TrackedInstanceFeature],
        scoring_reduction,
    ) -> np.ndarray:
        """Cosine-similarity matrix from the detections' appearance vectors.

        Read off the SOURCE detections rather than through ``_feature_methods``, so
        appearance can COMPLEMENT whichever geometric feature is configured instead
        of replacing it -- ``features='keypoints'`` and an appearance blend at the
        same time. Pairs with no usable vector on either side are left NaN, which
        :meth:`_blend_appearance` reads as "no appearance evidence" and falls back
        to geometry for.

        Candidates are filtered by ``min_match_points`` exactly as the geometric
        loop in :meth:`get_scores` filters them, so both matrices reduce over the
        SAME candidate set and are comparable before blending.

        Computed as one matmul over stacked query ``(F, D)`` and gallery
        ``(sum(W), D)`` matrices rather than a Python loop per pair -- ~90x faster
        at realistic sizes, and each gallery vector is converted once instead of
        once per query. Vectors whose dimensionality differs from the first query's
        are skipped: :func:`compute_cosine_sim` maps a shape mismatch to NaN, i.e.
        "no appearance evidence", so skipping them is the same outcome.

        Args:
            current_instances: The frame's untracked detections.
            candidates_feature_dict: Track ID -> candidate features.
            scoring_reduction: The same reduction the geometric score uses, so the
                two matrices are comparable before blending.

        Returns:
            ``(num_new_instances, num_existing_tracks)`` similarities in ``[-1, 1]``,
            NaN where either side carries no embedding.
        """
        current_sources = self._source_detections(current_instances)
        track_ids = list(self.candidate.current_tracks)
        appearance = np.full((len(current_sources), len(track_ids)), np.nan)
        if not current_sources or not track_ids:
            return appearance

        # Queries: one row per detection that carries a usable vector.
        query_rows, query_vecs = [], []
        for f_idx, source in enumerate(current_sources):
            vec = get_embedding(source)
            if vec is None:
                continue
            vec = np.asarray(vec, dtype=np.float64).ravel()
            if vec.size == 0:
                continue
            query_rows.append(f_idx)
            query_vecs.append(vec)
        if not query_vecs:
            return appearance
        dim = query_vecs[0].size
        keep = [i for i, v in enumerate(query_vecs) if v.size == dim]
        query_rows = np.asarray([query_rows[i] for i in keep])
        queries = np.stack([query_vecs[i] for i in keep])  # (F, D)

        # Gallery: every candidate that passes `min_match_points` and carries a
        # same-dimension vector, flattened across tracks with its column recorded.
        gallery_vecs, gallery_cols = [], []
        for t_idx, track_id in enumerate(track_ids):
            for candidate in candidates_feature_dict[track_id]:
                if (
                    count_valid_points(candidate.src_predicted_instance)
                    <= self.min_match_points
                ):
                    continue
                vec = get_embedding(candidate.src_predicted_instance)
                if vec is None:
                    continue
                vec = np.asarray(vec, dtype=np.float64).ravel()
                if vec.size != dim:
                    continue
                gallery_vecs.append(vec)
                gallery_cols.append(t_idx)
        if not gallery_vecs:
            return appearance
        gallery = np.stack(gallery_vecs)  # (M, D)
        gallery_cols = np.asarray(gallery_cols)

        # Cosine similarity, matching `compute_cosine_sim`'s contract: a zero-norm
        # or non-finite pair reduces to NaN rather than raising or warning.
        q_norm = np.linalg.norm(queries, axis=1)
        g_norm = np.linalg.norm(gallery, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sims = (queries @ gallery.T) / (q_norm[:, None] * g_norm[None, :])
        sims[~np.isfinite(sims)] = np.nan

        for t_idx in range(len(track_ids)):
            cols = gallery_cols == t_idx
            if not cols.any():
                continue
            block = sims[:, cols]
            # Reduce only the rows with at least one non-NaN similarity; an all-NaN
            # slice makes `nanmean`/`nanmax`/`nanquantile` warn (and `nanmax` on an
            # empty list raise), and those rows must stay NaN anyway.
            rows = np.flatnonzero(np.isfinite(block).any(axis=1))
            if rows.size == 0:
                continue
            appearance[query_rows[rows], t_idx] = scoring_reduction(block[rows], axis=1)
        return appearance

    def _blend_appearance(
        self,
        scores: np.ndarray,
        current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]],
        candidates_feature_dict: Dict[int, TrackedInstanceFeature],
        scoring_reduction,
    ) -> np.ndarray:
        """Blend appearance into the geometric score matrix.

        ``(1 - w) * geometry + w * appearance`` where BOTH cues exist. Where
        appearance is missing (a detection with no embedding, or a track whose
        candidates carry none) the geometric score is kept unchanged rather than
        blended toward NaN -- a NaN becomes an infinite cost in
        :meth:`scores_to_cost_matrix`, so poisoning the pair would drop a valid
        match and spawn a spurious track.

        Geometry is likewise preserved where IT is NaN (no candidate passed
        ``min_match_points``), so the blend can never invent a match that geometry
        rejected outright.

        An unbounded ``euclidean_dist`` geometry is first mapped through
        :func:`distance_to_similarity` -- a strictly monotone kernel, so the
        candidate ORDERING geometry alone would have produced is unchanged; only
        the scale is. This is the only place that mapping happens, so a
        geometry-only distance run (which never calls this) keeps its raw negative
        pixels. Its consequence for the OUTPUT is that a blended distance run's
        ``tracking_score`` is a ``(0, 1]`` similarity rather than negative pixels.
        """
        appearance = self._appearance_scores(
            current_instances, candidates_feature_dict, scoring_reduction
        )
        weight = self.appearance_weight
        if self.scoring_method in DISTANCE_SCORING_METHODS:
            # `from_config` / `validate_appearance_config` guarantee a positive
            # scale for this combination.
            scores = distance_to_similarity(scores, self.euclidean_scale)
        both = np.isfinite(scores) & np.isfinite(appearance)
        blended = np.where(both, (1.0 - weight) * scores + weight * appearance, scores)
        n_blended = int(both.sum())
        if n_blended:
            logger.debug(
                f"appearance_weight={weight}: blended {n_blended} of {scores.size} "
                "score(s); the rest had no appearance evidence and kept geometry."
            )
        return blended

    def scores_to_cost_matrix(self, scores: np.ndarray):
        """Converts `scores` matrix to cost matrix for track assignments."""
        cost_matrix = -scores
        cost_matrix[np.isnan(cost_matrix)] = np.inf
        return cost_matrix

    def assign_tracks(
        self,
        current_instances: Union[TrackInstances, List[TrackInstanceLocalQueue]],
        cost_matrix: np.ndarray,
    ) -> Union[TrackInstances, List[TrackInstanceLocalQueue]]:
        """Assign track IDs using Hungarian method.

        Args:
            current_instances: `TrackInstances` object or `List[TrackInstanceLocalQueue]`
                with features and unassigned tracks.
            cost_matrix: Cost matrix of shape (num_new_instances, num_existing_tracks).

        Returns:
            `TrackInstances` object or `List[TrackInstanceLocalQueue]`objects with
                track IDs assigned.
        """
        if self.track_matching_method not in self._track_matching_methods:
            message = "Invalid `track_matching_method` argument. Please provide one of `hungarian`, and `greedy`."
            logger.error(message)
            raise ValueError(message)

        matching_method = self._track_matching_methods[self.track_matching_method]

        row_inds, col_inds = matching_method(cost_matrix)
        # Drop INFEASIBLE assignments before they persist. A non-finite original cost
        # means the detection had no valid candidate for that track (every score was
        # NaN -> inf cost): e.g. an empty candidate list, or an embedding-less
        # detection whose cosine/euclidean similarity is NaN. Both matchers still
        # return such a pairing -- `hungarian_matching` fills inf with a large finite
        # value internally, and `greedy_matching` sorts every edge -- but persisting
        # it would steal an arbitrary identity and write a `-inf` tracking_score.
        # Dropping it leaves the row unmatched so it spawns a fresh track in
        # `update_tracks`: the documented contract, and the admission gate the
        # appearance path needs.
        #
        # A drop is only safe when the detection CAN spawn that fresh track. If it
        # cannot -- no headroom under `max_tracks`, or too little support for
        # `min_new_track_points` -- `update_tracks` filters it out and the detection
        # VANISHES from the tracked output. That would be a regression on the
        # geometry-only path (NaN scores arise there too: a track whose candidates
        # all fail `min_match_points`, or an all-NaN detection making `compute_oks`
        # 0/0), so keep the forced match in that case, exactly as before this gate
        # existed. No detection is ever deleted by the drop.
        pairs = [(int(row), int(col)) for row, col in zip(row_inds, col_inds)]
        infeasible = [p for p in pairs if not np.isfinite(cost_matrix[p[0], p[1]])]
        if infeasible:
            slots = self.candidate.available_new_tracks()
            min_new = self.candidate.min_new_track_points
            sources = self._source_detections(current_instances)

            def _has_support(row: int) -> bool:
                src = sources[row] if 0 <= row < len(sources) else None
                return src is None or count_valid_points(src) > min_new

            if slots is not None:
                # Rows the matcher never paired at all (more detections than
                # tracks) also spawn inside `update_tracks`, from the same
                # headroom. Reserve their slots so a drop cannot take the slot an
                # unpaired detection needed and delete IT instead.
                paired = {row for row, _ in pairs}
                slots = max(
                    0,
                    slots
                    - sum(
                        1
                        for row in range(len(sources))
                        if row not in paired and _has_support(row)
                    ),
                )
            spawnable = 0
            forced = []
            for row, col in infeasible:
                if _has_support(row) and (slots is None or spawnable < slots):
                    spawnable += 1  # will become a fresh track; safe to drop
                else:
                    forced.append((row, col))
            if forced:
                logger.debug(
                    f"Kept {len(forced)} forced (infeasible) pairing(s): the "
                    "detection could not spawn a fresh track, and dropping the "
                    "pairing would delete it from the output."
                )
            keep = set(p for p in pairs if np.isfinite(cost_matrix[p[0], p[1]]))
            keep.update(forced)
            pairs = [p for p in pairs if p in keep]
        row_inds = [row for row, _ in pairs]
        col_inds = [col for _, col in pairs]
        tracking_scores = [-cost_matrix[row, col] for row, col in pairs]

        # update the candidates tracker queue with the newly tracked instances and assign
        # track IDs to `current_instances`.
        current_tracked_instances = self.candidate.update_tracks(
            current_instances, row_inds, col_inds, tracking_scores
        )

        return current_tracked_instances


@attrs.define
class FlowShiftTracker(Tracker):
    """Module for tracking using optical flow shift matching.

    This module handles tracking instances across frames by creating new track IDs (or)
    assigning track IDs to each instance when the `.track()` is called using optical flow
    based track matching. This is a sub-class of the `Tracker` module, which configures
    the `update_candidates()` method specific to optical flow shift matching. This class is
    initialized in the `Tracker.from_config()` method.

    Attributes:
        candidates: Either `FixedWindowCandidates` or `LocalQueueCandidates` object.
        min_match_points: Minimum non-NaN points for match candidates. Default: 0.
        features: One of [`keypoints`, `centroids`, `bboxes`, `image`].
            Default: `keypoints`.
        scoring_method: Method to compute association score between features from the
            current frame and the previous tracks. One of [`oks`, `cosine_sim`, `iou`,
            `euclidean_dist`]. Default: `oks`.
        scoring_reduction: Method to aggregate and reduce multiple scores if there are
            several detections associated with the same track. One of [`mean`, `max`,
            `robust_quantile`]. Default: `mean`.
        robust_best_instance: If the value is between 0 and 1
                (excluded), use a robust quantile similarity score for the
                track. If the value is 1, use the max similarity (non-robust).
                For selecting a robust score, 0.95 is a good value.
        track_matching_method: track matching algorithm. One of `hungarian`, `greedy.
                Default: `hungarian`.
        use_flow: If True, `FlowShiftTracker` is used, where the poses are matched using
            optical flow. Default: `False`.
        is_local_queue: `True` if `LocalQueueCandidates` is used else `False`.
        img_scale: Factor to scale the images by when computing optical flow. Decrease
            this to increase performance at the cost of finer accuracy. Sometimes
            decreasing the image scale can improve performance with fast movements.
            Default: 1.0.
        of_window_size: Optical flow window size to consider at each pyramid scale
            level. Default: 21.
        of_max_levels: Number of pyramid scale levels to consider. This is different
            from the scale parameter, which determines the initial image scaling.
            Default: 3
        tracking_target_instance_count: Target number of instances to track per frame. (default: None)
        tracking_pre_cull_to_target: If non-zero and target_instance_count is also non-zero, then cull instances over target count per frame *before* tracking. (default: 0)
        tracking_pre_cull_iou_threshold: If non-zero and pre_cull_to_target also set, then use IOU threshold to remove overlapping instances over count *before* tracking. (default: 0)

    """

    img_scale: float = 1.0
    of_window_size: int = 21
    of_max_levels: int = 3

    @property
    def needs_image(self) -> bool:
        """Optical flow reads the frame's pixels."""
        return True

    def _compute_optical_flow(
        self, ref_pts: np.ndarray, ref_img: np.ndarray, new_img: np.ndarray
    ):
        """Compute instances on new frame using optical flow displacements."""
        ref_img, new_img = self._preprocess_imgs(ref_img, new_img)
        shifted_pts, status, errs = cv2.calcOpticalFlowPyrLK(
            ref_img,
            new_img,
            (np.concatenate(ref_pts, axis=0)).astype("float32") * self.img_scale,
            None,
            winSize=(self.of_window_size, self.of_window_size),
            maxLevel=self.of_max_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        shifted_pts /= self.img_scale
        return shifted_pts, status, errs

    def _preprocess_imgs(self, ref_img: np.ndarray, new_img: np.ndarray):
        """Pre-process images for optical flow."""
        # Convert to uint8 for cv2.calcOpticalFlowPyrLK
        if np.issubdtype(ref_img.dtype, np.floating):
            ref_img = ref_img.astype("uint8")
        if np.issubdtype(new_img.dtype, np.floating):
            new_img = new_img.astype("uint8")

        # Ensure images are rank 2 in case there is a singleton channel dimension.
        if ref_img.ndim > 3:
            ref_img = np.squeeze(ref_img)
            new_img = np.squeeze(new_img)

        # Convert RGB to grayscale.
        if ref_img.ndim > 2 and ref_img.shape[0] == 3:
            ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
            new_img = cv2.cvtColor(new_img, cv2.COLOR_BGR2GRAY)

        # Input image scaling.
        if self.img_scale != 1:
            ref_img = cv2.resize(ref_img, None, None, self.img_scale, self.img_scale)
            new_img = cv2.resize(new_img, None, None, self.img_scale, self.img_scale)

        return ref_img, new_img

    def _shifted_points(
        self, ref_pts: List[np.ndarray], ref_img: np.ndarray, new_img: np.ndarray
    ) -> List[np.ndarray]:
        """Each reference instance's points shifted onto the new frame.

        One optical-flow call for all of ``ref_pts``; returns one float32 view per
        instance, in order, with the points optical flow did not find set to NaN.
        """
        shifted_pts, status, _ = self._compute_optical_flow(
            ref_pts=ref_pts, ref_img=ref_img, new_img=new_img
        )
        # Exclude points that weren't found by optical flow.
        shifted_pts[status.reshape(-1) == 0] = np.nan
        ends = np.cumsum([len(x) for x in ref_pts]).tolist()
        return [shifted_pts[start:end] for start, end in zip([0] + ends, ends)]

    def get_shifted_instances_from_prv_frames(
        self,
        candidates_list: Union[Deque, DefaultDict[int, Deque]],
        new_img: np.ndarray,
        feature_method,
    ) -> Dict[int, List[TrackedInstanceFeature]]:
        """Generate shifted instances onto the new frame by applying optical flow."""
        shifted_instances_prv_frames = defaultdict(list)

        if self.is_local_queue:
            # for local queue
            ref_candidates = self.candidate.get_instances_groupby_frame_idx(
                candidates_list
            )
            for fidx, ref_candidate_list in ref_candidates.items():
                ref_pts = [x.src_instance.numpy() for x in ref_candidate_list]
                if not ref_pts:
                    continue
                shifted_pts = self._shifted_points(
                    ref_pts=ref_pts,
                    ref_img=ref_candidate_list[0].image,
                    new_img=new_img,
                )

                # Create shifted instances.
                for ref_candidate, pts in zip(ref_candidate_list, shifted_pts):
                    # Create a shifted instance.
                    shifted_instances_prv_frames[ref_candidate.track_id].append(
                        TrackedInstanceFeature(
                            feature=feature_method(pts),
                            src_predicted_instance=ref_candidate.src_instance,
                            frame_idx=fidx,
                            tracking_score=ref_candidate.tracking_score,
                            shifted_keypoints=pts,
                        )
                    )

        else:
            # for fixed window
            candidates_list = (
                candidates_list
                if candidates_list is not None
                else self.candidate.tracker_queue
            )
            for ref_candidate in candidates_list:
                ref_pts = [x.numpy() for x in ref_candidate.src_instances]
                if not ref_pts:
                    continue
                shifted_pts = self._shifted_points(
                    ref_pts=ref_pts, ref_img=ref_candidate.image, new_img=new_img
                )

                # Create shifted instances.
                for idx, pts in enumerate(shifted_pts):
                    # Create a shifted instance.
                    shifted_instances_prv_frames[ref_candidate.track_ids[idx]].append(
                        TrackedInstanceFeature(
                            feature=feature_method(pts),
                            src_predicted_instance=ref_candidate.src_instances[idx],
                            frame_idx=ref_candidate.frame_idx,
                            tracking_score=ref_candidate.tracking_scores[idx],
                            shifted_keypoints=pts,
                        )
                    )

        return shifted_instances_prv_frames

    def update_candidates(
        self,
        candidates_list: Union[Deque, DefaultDict[int, Deque]],
        image: np.ndarray,
    ) -> Dict[int, TrackedInstanceFeature]:
        """Return dictionary with the features of tracked instances.

        In this method, the tracked instances in the tracker queue are shifted on to the
        current frame using optical flow. The features are then computed from the shifted
        instances.

        Args:
            candidates_list: Tracker queue from the candidate class.
            image: Image of the current untracked frame. (used for flow shift tracker)

        Returns:
            Dictionary with keys as track IDs and values as the list of `TrackedInstanceFeature`.
        """
        # get feature method for the shifted instances
        if self.features not in self._feature_methods:
            message = "Invalid `features` argument. Please provide one of `keypoints`, `centroids`, `bboxes`, `masks` and `embeddings`"
            logger.error(message)
            raise ValueError(message)
        feature_method = self._feature_methods[self.features]

        # get shifted instances from optical flow
        shifted_instances_prv_frames = self.get_shifted_instances_from_prv_frames(
            candidates_list=candidates_list,
            new_img=image,
            feature_method=feature_method,
        )

        return shifted_instances_prv_frames


def _get_kalman_filter_cls():
    """Import and return `pykalman.KalmanFilter`, with a clear error if missing.

    `pykalman` is imported lazily so that an install/compat problem only affects
    Kalman tracking rather than breaking the whole tracking/inference module at
    import time.
    """
    try:
        from pykalman import KalmanFilter
    except ImportError as e:  # pragma: no cover - exercised only without pykalman
        message = (
            "Kalman-filter tracking (`use_kalman=True`) requires the `pykalman` "
            "package, which could not be imported. Install it with "
            "`pip install pykalman` (it normally ships as a core sleap-nn dependency)."
        )
        logger.error(message)
        raise ImportError(message) from e
    return KalmanFilter


def _filter_update_params(kf) -> Optional[tuple]:
    """The parameters `kf.filter_update` resolves on every call, resolved once.

    `pykalman.KalmanFilter.filter_update` re-runs `_initialize_parameters` (argument
    validation and array conversion of every matrix) on each call, which the
    Kalman tracker makes several times per track per frame. A fitted filter's
    parameters never change, so they are resolved here exactly as
    `filter_update` resolves them with no per-call overrides, and
    :func:`_filter_update` then runs the same predict / correct steps.

    These are pykalman private helpers, so the result is checked before use: one
    predict-only and one predict + correct step from the filter's initial state
    must equal `kf.filter_update` on the same inputs bit for bit. Any exception or
    difference (a pykalman release that changed the helpers) returns ``None``.
    Runs once per fitted filter.

    Returns:
        ``(predict, correct, transition_matrix, transition_covariance,
        transition_offset, observation_matrix, observation_covariance,
        observation_offset)``, or ``None`` (the caller then uses
        `kf.filter_update` itself).
    """
    try:
        from pykalman.standard import _arg_or_default, _filter_correct, _filter_predict

        (
            transition_matrices,
            transition_offsets,
            transition_cov,
            observation_matrices,
            observation_offsets,
            observation_cov,
            initial_mean,
            initial_cov,
        ) = kf._initialize_parameters()
        params = (
            _filter_predict,
            _filter_correct,
            _arg_or_default(None, transition_matrices, 2, "transition_matrix"),
            _arg_or_default(None, transition_cov, 2, "transition_covariance"),
            _arg_or_default(None, transition_offsets, 1, "transition_offset"),
            _arg_or_default(None, observation_matrices, 2, "observation_matrix"),
            _arg_or_default(None, observation_cov, 2, "observation_covariance"),
            _arg_or_default(None, observation_offsets, 1, "observation_offset"),
        )
        observation = np.ma.asarray(params[5].dot(initial_mean) + params[7] + 1.0)
        for obs in (np.ma.masked, observation):
            want = kf.filter_update(initial_mean, initial_cov, observation=obs)
            got = _filter_update(kf, params, initial_mean, initial_cov, obs)
            if len(got) != len(want) or not all(
                _identical_arrays(g, w) for g, w in zip(got, want)
            ):
                return None
    except Exception:  # pykalman changed its private helpers
        return None
    return params


def _observations_after(history: list, frame_idx: int) -> list:
    """The observations of a track's history recorded after ``frame_idx``.

    The history only grows, in increasing frame order (see
    `KalmanShiftTracker._ingest_observations`), so they are a suffix: walk back
    from the end instead of scanning the whole (unbounded) history.
    """
    start = len(history)
    while start > 0 and history[start - 1]["frame_idx"] > frame_idx:
        start -= 1
    return history[start:]


def _identical_arrays(a, b) -> bool:
    """Same dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _filter_update(kf, params: Optional[tuple], mean, covariance, observation):
    """`kf.filter_update(mean, covariance, observation)` with pre-resolved params.

    Same operations, in the same order, as pykalman's `filter_update` (one
    `_filter_predict`, one `_filter_correct`), so the result is bit-identical;
    only the per-call parameter validation is skipped. `observation` is a masked
    array or `np.ma.masked` (never None), as at every call site.
    """
    if params is None:
        return kf.filter_update(mean, covariance, observation=observation)
    predict, correct, tm, tc, to, om, oc, oo = params
    predicted_mean, predicted_covariance = predict(tm, tc, to, mean, covariance)
    _, mean, covariance = correct(
        om, oc, oo, predicted_mean, predicted_covariance, np.ma.asarray(observation)
    )
    return mean, covariance


@attrs.define
class KalmanShiftTracker(Tracker):
    """Tracker that predicts candidate poses with per-track Kalman filters.

    `KalmanShiftTracker` mirrors `FlowShiftTracker`: it subclasses `Tracker` and
    overrides only `update_candidates()` (plus a thin `track()` that records the
    current frame index). Instead of shifting previous-frame keypoints with optical
    flow, it advances one constant-velocity `pykalman.KalmanFilter` per track to
    predict where each tracked instance should be in the current frame. The shared
    scoring/matching path (`get_scores` -> `scores_to_cost_matrix` -> `assign_tracks`)
    is reused unchanged.

    The tracker runs in two phases:

    1. **Warm-up.** For the first `kf_init_frame_count` frames, `update_candidates`
       delegates to the base keypoint-feature path (i.e. behaves like a plain
       fixed-window / local-queue tracker) while accumulating a per-track keypoint
       history. Because the candidate queue is bounded to `window_size`, the history
       is kept in a separate buffer (`_obs_history`) so warm-up can span more frames
       than the queue holds.
    2. **Motion model.** Once `kf_init_frame_count` frames have been seen, one
       constant-velocity Kalman filter is fit per track over the warm-up window — on the
       per-track CENTROID (state ``[cx, vcx, cy, vcy]``), not every keypoint
       independently (a per-keypoint fit overfits noise into non-physical poses). Each
       frame thereafter, `update_candidates`: (a) resets tracks unseen beyond
       `kf_reset_gap_size` frames; (b) corrects each matched filter with its newly
       observed centroid subject to a distance gate (rejecting false positives /
       mismatches), coasting across multi-frame gaps so elapsed motion is not dumped into
       velocity; (c) lazily (re)fits filters for tracks that lack one (entrants /
       post-reset, from a contiguous fresh window); and (d) projects the centroid forward
       and builds the candidate by RIGIDLY translating the last observed pose by a
       fraction (`kf_prediction_blend`) of the predicted centroid displacement —
       translating the real body keeps the candidate geometrically valid so the
       similarity score stays meaningful.

    Robustness knobs (`kf_prediction_blend`, the measurement-gate and velocity-cap
    parameters; tuned defaults, overridable via `Tracker.from_config(...)`) make the
    motion model net-beneficial where association is ambiguous — crossing / converging /
    fast-smooth motion — and neutral on clean, false-positive, and occluded scenes.
    Under heavy detection noise with frequent missed detections it can slightly reduce
    IDF1 vs the memoryless base tracker (lower `kf_prediction_blend`, e.g. 0.25, to
    favor the last observation there).

    Kalman tracking requires a known target identity count
    (`tracking_target_instance_count`, or one derived from `max_tracks`/`max_instances`)
    and is mutually exclusive with `use_flow`; both are validated in
    `Tracker.from_config`.

    Attributes:
        kf_init_frame_count: Number of warm-up frames tracked with the base path
            before the per-track Kalman filters are fit via EM. Default: 10.
        kf_node_indices: Skeleton node (row) indices to track with the motion model.
            `None` (default) uses all nodes.
        kf_reset_gap_size: Number of consecutive missed frames after which a stale
            track's filter is reset (and later re-fit). Default: 5.
        kf_prediction_blend: Weight of the motion prediction when blending it with the
            last observation to form the scoring candidate (`w*pred + (1-w)*last_obs`).
            0 = pure last-observation (no motion model at scoring), 1 = pure prediction.
            Scales toward pure prediction during gaps. Default: 0.5.
        kf_gate_step_mult: Measurement gate as a multiple of the track's median step;
            an observation farther than `max(kf_min_gate_px, kf_gate_step_mult*step)`
            from the prediction is rejected (treated as a miss). Default: 8.0.
        kf_min_gate_px: Floor (px) for the measurement gate. Default: 40.0.
        kf_velocity_cap_mult: Cap on learned per-coordinate velocity as a multiple of
            the track's median step. Default: 3.0.
        kf_min_velocity_cap_px: Floor (px/frame) for the velocity cap. Default: 15.0.
    """

    kf_track_features: str = "centroid"
    kf_init_frame_count: int = 10
    kf_node_indices: Optional[List[int]] = None
    kf_reset_gap_size: int = 5
    kf_prediction_blend: float = 0.5
    kf_gate_step_mult: float = 8.0
    kf_min_gate_px: float = 40.0
    kf_velocity_cap_mult: float = 3.0
    kf_min_velocity_cap_px: float = 15.0

    # Per-instance Kalman state (never passed to the constructor).
    _kalman_filters: Dict[int, Any] = attrs.field(init=False, factory=dict)
    _last_results: Dict[int, Dict[str, Any]] = attrs.field(init=False, factory=dict)
    _last_frame_for_track: Dict[int, int] = attrs.field(init=False, factory=dict)
    _last_corrected_frame: Dict[int, int] = attrs.field(init=False, factory=dict)
    _obs_history: Dict[int, List[Dict[str, Any]]] = attrs.field(
        init=False, factory=dict
    )
    _resolved_node_indices: Optional[List[int]] = attrs.field(init=False, default=None)
    _n_nodes: Optional[int] = attrs.field(init=False, default=None)
    _frames_seen: int = attrs.field(init=False, default=0)
    _initialized: bool = attrs.field(init=False, default=False)
    _current_frame_idx: int = attrs.field(init=False, default=0)
    # Per-track robust inter-frame centroid step, used for the measurement gate and
    # the velocity cap (set at filter init).
    _median_step: Dict[int, float] = attrs.field(init=False, factory=dict)
    # Frame index at which a track was last reset; (re)fit windows only use
    # observations strictly after this, so a refit never straddles an occlusion gap.
    _reset_frame: Dict[int, int] = attrs.field(init=False, factory=dict)
    # Track id -> (filter, its resolved `filter_update` parameters); see
    # `_filter_update_params`. Keyed on the filter object, so a refit re-resolves.
    _filter_params: Dict[int, tuple] = attrs.field(init=False, factory=dict)

    def track(
        self,
        untracked_instances: List[sio.PredictedInstance],
        frame_idx: int,
        image: np.ndarray = None,
    ) -> List[sio.PredictedInstance]:
        """Record the frame index, run base tracking, then ingest the assignment.

        Observations are recorded into `_obs_history` AFTER `super().track()` (i.e.
        after the current frame's track assignment is finalized) so each track id is
        associated with the instance it was actually matched to this frame, not a
        pre-assignment queue snapshot.
        """
        self._current_frame_idx = int(frame_idx)
        result = super().track(untracked_instances, frame_idx, image)
        self._ingest_observations(self.candidate.tracker_queue)
        return result

    def update_candidates(
        self,
        candidates_list: Union[Deque, DefaultDict[int, Deque]],
        image: np.ndarray,
    ) -> Dict[int, List[TrackedInstanceFeature]]:
        """Return Kalman-predicted candidate features for the current frame.

        During warm-up this delegates to the base keypoint-feature path. Once the
        filters are initialized, each track's filter is corrected (with measurement
        gating) by its newly observed keypoints, stale tracks are reset, filters are
        lazily (re)fit for tracks that lack one, and a motion-predicted pose blended
        with the last observation is returned as the candidate feature.

        Args:
            candidates_list: Tracker queue from the candidate class.
            image: Image of the current untracked frame (unused; Kalman tracking does
                not use image features).

        Returns:
            Dictionary with keys as track IDs and values as lists of
            `TrackedInstanceFeature`.
        """
        if self.features not in self._feature_methods:
            message = "Invalid `features` argument. Please provide one of `keypoints`, `centroids`, `bboxes`, `masks` and `embeddings`"
            logger.error(message)
            raise ValueError(message)
        feature_method = self._feature_methods[self.features]

        if not self._initialized:
            self._frames_seen += 1
            if self._frames_seen >= self.kf_init_frame_count:
                self._init_filters()
            if not self._initialized:
                # Still warming up: behave exactly like the base tracker.
                return super().update_candidates(candidates_list, image)

        # Reset tracks that have gone stale (no *accepted* observation within
        # `kf_reset_gap_size` frames) BEFORE correcting, so a track that is only
        # receiving gated-out observations is dropped to the base path rather than
        # eventually corrupted by a stale-extrapolation match. Then correct matched
        # filters with gated observations, lazily (re)fit filters for tracks that lack
        # one, and predict for scoring.
        self._reset_stale_tracks(self._current_frame_idx)
        self._correct_filters()
        self._init_missing_filters()
        return self._predict_candidates(candidates_list, feature_method)

    def _ingest_observations(
        self, candidates_list: Union[Deque, DefaultDict[int, Deque]]
    ) -> None:
        """Record the most recent observation per track into `_obs_history`.

        Uses the candidate class's own `get_features_from_track_id` accessor so this
        works for both fixed-window and local-queue tracker queues.
        """
        for track_id in self.candidate.current_tracks:
            feats = self.candidate.get_features_from_track_id(track_id, candidates_list)
            if not feats:
                continue
            newest = max(
                feats,
                key=lambda tf: tf.frame_idx if tf.frame_idx is not None else -1,
            )
            frame_idx = (
                int(newest.frame_idx)
                if newest.frame_idx is not None
                else self._current_frame_idx
            )
            history = self._obs_history.setdefault(track_id, [])
            if history and history[-1]["frame_idx"] >= frame_idx:
                continue  # already recorded this (or a newer) observation
            keypoints = newest.src_predicted_instance.numpy()
            history.append(
                {
                    "frame_idx": frame_idx,
                    "keypoints": keypoints,
                    "src": newest.src_predicted_instance,
                    "score": newest.tracking_score,
                }
            )
            if self._n_nodes is None:
                self._n_nodes = keypoints.shape[0]

    def _resolve_node_indices(self) -> List[int]:
        """Resolve `kf_node_indices` to a concrete list of node-row indices.

        These nodes define the per-track *centroid* the motion model tracks; the
        predicted centroid displacement is applied rigidly to the whole body.
        """
        if self.kf_node_indices is not None:
            return [i for i in self.kf_node_indices if i < (self._n_nodes or 0)]
        return list(range(self._n_nodes)) if self._n_nodes else []

    def _num_track_points(self) -> int:
        """Number of points the motion model tracks per instance.

        1 for ``kf_track_features="centroid"`` (the per-track centroid); one per
        selected node for ``kf_track_features="keypoints"``.
        """
        if self.kf_track_features == "keypoints":
            return max(1, len(self._resolved_node_indices))
        return 1

    def _tracked_points(self, keypoints: np.ndarray) -> np.ndarray:
        """The points the motion model tracks for an instance, shape (P, 2).

        Centroid mode: the single (visibility-aware) centroid. Keypoints mode: the
        selected node coordinates as-is (NaN where a node is missing).
        """
        if self.kf_track_features == "keypoints":
            return np.asarray(keypoints, dtype=float)[self._resolved_node_indices, :]
        return self._centroid(keypoints).reshape(1, 2)

    def _build_matrices(self):
        """Build constant-velocity transition/observation matrices for P points.

        State is ``[x0, vx0, y0, vy0, x1, vx1, y1, vy1, ...]`` (4*P dims); the
        observation is the P point positions ``[x0, y0, x1, y1, ...]`` (2*P dims).
        For ``kf_track_features="centroid"`` P=1 (a single stable centroid filter,
        whose predicted displacement is applied rigidly to the whole body); for
        ``"keypoints"`` P is the number of tracked nodes (each node gets its own
        constant-velocity filter — noisier, but uses the pose directly).
        """
        n_points = self._num_track_points()
        state_dim = 4 * n_points
        obs_dim = 2 * n_points
        transition = [[0.0] * state_dim for _ in range(state_dim)]
        observation = [[0.0] * state_dim for _ in range(obs_dim)]
        for p in range(n_points):
            b = 4 * p
            transition[b][b] = 1.0  # x' = x + vx
            transition[b][b + 1] = 1.0
            transition[b + 1][b + 1] = 1.0  # vx' = vx
            transition[b + 2][b + 2] = 1.0  # y' = y + vy
            transition[b + 2][b + 3] = 1.0
            transition[b + 3][b + 3] = 1.0  # vy' = vy
            observation[2 * p][b] = 1.0  # observe x
            observation[2 * p + 1][b + 2] = 1.0  # observe y
        return transition, observation

    def _centroid(self, keypoints: np.ndarray) -> np.ndarray:
        """NaN-ignoring centroid of the tracked nodes, shape (2,).

        Returns NaN when fewer than half the tracked nodes are visible: a centroid
        built from a small, changing subset of nodes is biased (it shifts as different
        nodes drop), which would otherwise feed the filter a spurious displacement.
        A NaN centroid is treated as a missing observation (the filter coasts) rather
        than a corrupting one.
        """
        import warnings

        pts = np.asarray(keypoints)[self._resolved_node_indices, :]
        visible = int((~np.isnan(pts).any(axis=1)).sum())
        if visible == 0 or visible * 2 < pts.shape[0]:
            return np.array([np.nan, np.nan])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(pts, axis=0)

    def _obs_vector(self, keypoints: np.ndarray) -> np.ndarray:
        """Masked observation vector of the tracked points, shape (2*P,)."""
        return np.ma.masked_invalid(
            np.ma.asarray(self._tracked_points(keypoints).flatten(), dtype=float)
        )

    @staticmethod
    def _predicted_points(mean: np.ndarray) -> np.ndarray:
        """Extract predicted point positions ``[[x0,y0],...]`` from a state mean."""
        return np.asarray(mean)[::2].reshape(-1, 2)

    def _predicted_centroid(self, mean: np.ndarray) -> np.ndarray:
        """Centroid of the predicted tracked points, shape (2,) (used for gating)."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(self._predicted_points(mean), axis=0)

    @staticmethod
    def _cap_velocity(mean: np.ndarray, cap: float) -> np.ndarray:
        """Clip the per-axis velocity entries (vcx, vcy) of a state mean to +/- cap."""
        mean = np.asarray(mean, dtype=float).copy()
        mean[1::2] = np.clip(mean[1::2], -cap, cap)
        return mean

    def _window_median_step(self, window: List[Dict[str, Any]]) -> float:
        """Noise-robust estimate of the per-frame centroid step over a window.

        Uses the endpoint displacement divided by the number of elapsed FRAMES
        between the first and last valid centroids (not the count of valid intervals):
        dividing by interval count would overestimate the per-frame step by up to the
        gap length when centroids drop out mid-window, which would loosen the velocity
        cap and gate in exactly the noisy regime they protect. The endpoint baseline
        averages per-frame measurement noise out for a roughly constant-velocity track.
        """
        valid = [
            (h["frame_idx"], self._centroid(h["keypoints"]))
            for h in window
            if not np.isnan(self._centroid(h["keypoints"])).any()
        ]
        if len(valid) < 2:
            return 0.0
        span = valid[-1][0] - valid[0][0]
        if span <= 0:
            return 0.0
        baseline = float(np.linalg.norm(valid[-1][1] - valid[0][1])) / span
        return baseline

    def _velocity_cap(self, track_id: int) -> float:
        med = self._median_step.get(track_id, 0.0)
        return max(self.kf_min_velocity_cap_px, self.kf_velocity_cap_mult * med)

    def _gate_distance(self, track_id: int) -> float:
        med = self._median_step.get(track_id, 0.0)
        return max(self.kf_min_gate_px, self.kf_gate_step_mult * med)

    def _contiguous_fresh_window(self, track_id: int) -> List[Dict[str, Any]]:
        """Longest suffix of a track's history that is contiguous and post-reset.

        Observations from before the track's last reset are excluded, and the window
        is broken at any frame-index gap > 1, so a (re)fit never straddles an
        occlusion and the median-step / velocity-cap estimates stay physical.
        """
        history = self._obs_history.get(track_id, [])
        reset_frame = self._reset_frame.get(track_id, -1)
        # The history is in increasing frame order, so the fresh (post-reset)
        # observations are a suffix and the window is the contiguous tail of it:
        # walk back from the end rather than filtering the whole history.
        start = len(history)
        if not start or history[-1]["frame_idx"] <= reset_frame:
            return []
        start -= 1
        while (
            start > 0
            and history[start - 1]["frame_idx"] > reset_frame
            and history[start]["frame_idx"] - history[start - 1]["frame_idx"] == 1
        ):
            start -= 1
        return history[start:]

    def _fit_track_filter(self, track_id: int) -> bool:
        """Fit a centroid Kalman filter for a track from a contiguous fresh window.

        Returns True on success. Seeds the initial state from the first *finite*
        centroid (and a capped finite-difference velocity), keeps the initial mean
        fixed during EM, and caps the learned velocity so a short/noisy window cannot
        produce a runaway state.
        """
        window = self._contiguous_fresh_window(track_id)
        if len(window) < 3:
            return False  # need a few contiguous frames for a stable velocity fit
        window = window[-self.kf_init_frame_count :]
        n_points = self._num_track_points()
        obs_dim = 2 * n_points
        rows = np.asarray(
            [self._tracked_points(h["keypoints"]).flatten() for h in window],
            dtype=float,
        )  # (T, 2P), NaN where a tracked point is missing
        obs = np.ma.masked_invalid(rows)

        median_step = self._window_median_step(window)
        velocity_cap = max(
            self.kf_min_velocity_cap_px, self.kf_velocity_cap_mult * median_step
        )

        # Need at least two frames with any usable observation.
        if int(np.sum(~np.isnan(rows).all(axis=1))) < 2:
            return False

        # Per-coordinate seed: position from the first finite value; velocity from the
        # first consecutive finite pair (capped) so a dropout does not mislabel a
        # multi-frame step as a one-frame velocity. Coordinates never seen in the
        # window are filled with the same-axis mean (never the image origin).
        first = np.full(obs_dim, np.nan)
        seed_vel = np.zeros(obs_dim)
        for c in range(obs_dim):
            finite_t = np.where(~np.isnan(rows[:, c]))[0]
            if len(finite_t) == 0:
                continue
            first[c] = rows[finite_t[0], c]
            for t in finite_t:
                if t + 1 < len(rows) and not np.isnan(rows[t + 1, c]):
                    seed_vel[c] = np.clip(
                        rows[t + 1, c] - rows[t, c], -velocity_cap, velocity_cap
                    )
                    break
        if np.isnan(first).all():
            return False
        if np.isnan(first).any():
            fx = np.nanmean(first[0::2]) if not np.isnan(first[0::2]).all() else 0.0
            fy = np.nanmean(first[1::2]) if not np.isnan(first[1::2]).all() else 0.0
            first[0::2] = np.where(np.isnan(first[0::2]), fx, first[0::2])
            first[1::2] = np.where(np.isnan(first[1::2]), fy, first[1::2])
        initial_state_mean = [0.0] * (4 * n_points)
        for p in range(n_points):
            initial_state_mean[4 * p] = float(first[2 * p])
            initial_state_mean[4 * p + 1] = float(seed_vel[2 * p])
            initial_state_mean[4 * p + 2] = float(first[2 * p + 1])
            initial_state_mean[4 * p + 3] = float(seed_vel[2 * p + 1])

        transition, observation = self._build_matrices()
        kalman_filter_cls = _get_kalman_filter_cls()
        try:
            kf = kalman_filter_cls(
                transition_matrices=transition,
                observation_matrices=observation,
                initial_state_mean=initial_state_mean,
            )
            # Learn only the noise covariances; keep the structural matrices and the
            # initial state mean fixed.
            kf = kf.em(
                obs,
                n_iter=20,
                em_vars=[
                    "transition_covariance",
                    "observation_covariance",
                    "initial_state_covariance",
                ],
            )
            means, covariances = kf.filter(obs)
        except Exception as e:  # pragma: no cover - numerical edge cases
            logger.warning(
                f"Kalman filter initialization failed for track {track_id}: {e}"
            )
            return False

        self._kalman_filters[track_id] = kf
        self._last_results[track_id] = {
            "means": self._cap_velocity(means[-1], velocity_cap),
            "covariances": covariances[-1],
        }
        self._last_corrected_frame[track_id] = window[-1]["frame_idx"]
        self._last_frame_for_track[track_id] = window[-1]["frame_idx"]
        self._median_step[track_id] = median_step
        return True

    def _init_filters(self) -> None:
        """Fit a centroid Kalman filter per track at the end of warm-up."""
        self._resolved_node_indices = self._resolve_node_indices()
        if len(self._resolved_node_indices) == 0:
            # Nothing to track with a motion model; fall back to the base path.
            self._initialized = True
            return
        for track_id in list(self._obs_history.keys()):
            self._fit_track_filter(track_id)
        self._initialized = True

    def _init_missing_filters(self) -> None:
        """Lazily (re)fit filters for active tracks that lack one.

        Covers identities that spawn after warm-up and tracks whose filter was reset.
        A filter is fit only once `kf_init_frame_count` CONTIGUOUS fresh (post-reset)
        observations have accumulated, so a just-reset track is not immediately re-fit
        (no thrashing) and the fit window never straddles the occlusion gap.
        """
        if not self._resolved_node_indices:
            return
        for track_id in self.candidate.current_tracks:
            if track_id in self._kalman_filters:
                continue
            window = self._contiguous_fresh_window(track_id)
            if len(window) >= self.kf_init_frame_count:
                self._fit_track_filter(track_id)

    def _step_filter(self, track_id: int, kf, mean, covariance, observation):
        """One `kf.filter_update` for a track's filter, parameters resolved once."""
        cached = self._filter_params.get(track_id)
        if cached is None or cached[0] is not kf:
            cached = (kf, _filter_update_params(kf))
            self._filter_params[track_id] = cached
        return _filter_update(kf, cached[1], mean, covariance, observation)

    def _correct_filters(self) -> None:
        """Advance each matched filter with gated centroid observations.

        Coasts the filter across multi-frame gaps (one masked predict per missed
        frame) before applying the reappearance observation, so the elapsed motion is
        not dumped into the velocity state. Rejects observations whose centroid is
        beyond the measurement gate from the prediction (e.g. false positives),
        treating them as a miss.
        """
        for track_id, kf in list(self._kalman_filters.items()):
            history = self._obs_history.get(track_id, [])
            last_corrected = self._last_corrected_frame.get(track_id, -1)
            new_observations = _observations_after(history, last_corrected)
            velocity_cap = self._velocity_cap(track_id)
            gate = self._gate_distance(track_id)
            for h in new_observations:
                prior = self._last_results[track_id]
                mean = prior["means"]
                covariance = prior["covariances"]
                gap = h["frame_idx"] - self._last_corrected_frame.get(track_id, -1)
                try:
                    # Coast across missed frames so the single reappearance update
                    # does not absorb the whole gap displacement as velocity.
                    for _ in range(max(0, gap - 1)):
                        mean, covariance = self._step_filter(
                            track_id, kf, mean, covariance, np.ma.masked
                        )
                        mean = self._cap_velocity(mean, velocity_cap)
                    # Predict the observation frame to gate the measurement.
                    pred_mean, pred_cov = self._step_filter(
                        track_id, kf, mean, covariance, np.ma.masked
                    )
                    pred_centroid = self._predicted_centroid(pred_mean)
                    obs_centroid = self._centroid(h["keypoints"])
                    gated_out = (
                        not np.isnan(pred_centroid).any()
                        and not np.isnan(obs_centroid).any()
                        and float(np.linalg.norm(pred_centroid - obs_centroid)) > gate
                    )
                    if gated_out:
                        # Reject the observation (likely a false positive / mismatch);
                        # carry the predict-only state forward as a miss.
                        mean, covariance = pred_mean, pred_cov
                    else:
                        mean, covariance = self._step_filter(
                            track_id,
                            kf,
                            mean,
                            covariance,
                            self._obs_vector(h["keypoints"]),
                        )
                except Exception as e:  # pragma: no cover - numerical edge cases
                    logger.warning(
                        f"Kalman filter update failed for track {track_id}: {e}"
                    )
                    break
                self._last_results[track_id] = {
                    "means": self._cap_velocity(mean, velocity_cap),
                    "covariances": covariance,
                }
                self._last_corrected_frame[track_id] = h["frame_idx"]
                if not gated_out:
                    self._last_frame_for_track[track_id] = h["frame_idx"]

    def _reset_stale_tracks(self, frame_idx: int) -> None:
        """Reset filters for any track unseen for more than `kf_reset_gap_size` frames.

        A reset track drops its (now-unreliable) filter and falls back to the base
        feature path; `_init_missing_filters` re-fits it once it re-accumulates enough
        fresh contiguous history. Unlike the legacy `tracks_with_gap` rule, a single
        long occlusion is reset too, so a stale extrapolation cannot mis-associate the
        reappearing animal. `_reset_frame` is stamped so the next fit window starts
        fresh.
        """
        stale = [
            track_id
            for track_id, last in self._last_frame_for_track.items()
            if frame_idx - last > self.kf_reset_gap_size
        ]
        for track_id in stale:
            self._kalman_filters.pop(track_id, None)
            self._filter_params.pop(track_id, None)
            self._last_results.pop(track_id, None)
            self._last_frame_for_track.pop(track_id, None)
            self._last_corrected_frame.pop(track_id, None)
            self._median_step.pop(track_id, None)
            self._reset_frame[track_id] = frame_idx

    def _predict_candidates(
        self,
        candidates_list: Union[Deque, DefaultDict[int, Deque]],
        feature_method,
    ) -> Dict[int, List[TrackedInstanceFeature]]:
        """Build candidate features by rigidly translating the last observed pose.

        The centroid filter is projected forward from the last corrected state to the
        current frame (coasting across any gap), and the last observed body is
        translated by (a fraction of) the predicted centroid displacement. Translating
        the *real* last pose keeps the candidate rigid and geometrically valid, so the
        OKS / similarity score stays meaningful (predicting each keypoint
        independently produced non-physical poses that scored ~0 and randomized the
        assignment). Tracks without an active filter fall back to the base feature
        path so they remain trackable.
        """
        predicted = defaultdict(list)
        for track_id in self.candidate.current_tracks:
            kf = self._kalman_filters.get(track_id)
            prior = self._last_results.get(track_id)
            history = self._obs_history.get(track_id)
            if kf is None or prior is None or not history:
                predicted[track_id].extend(
                    self.candidate.get_features_from_track_id(track_id, candidates_list)
                )
                continue

            steps = max(
                1,
                self._current_frame_idx
                - self._last_corrected_frame.get(track_id, self._current_frame_idx - 1),
            )
            velocity_cap = self._velocity_cap(track_id)
            try:
                mean = prior["means"]
                covariance = prior["covariances"]
                for _ in range(steps):
                    mean, covariance = self._step_filter(
                        track_id, kf, mean, covariance, np.ma.masked
                    )
                    mean = self._cap_velocity(mean, velocity_cap)
            except Exception as e:  # pragma: no cover - numerical edge cases
                logger.warning(f"Kalman prediction failed for track {track_id}: {e}")
                predicted[track_id].extend(
                    self.candidate.get_features_from_track_id(track_id, candidates_list)
                )
                continue

            ref = history[-1]
            last_keypoints = np.asarray(ref["keypoints"], dtype=float)
            blend = self.kf_prediction_blend
            pred_centroid = self._predicted_centroid(mean)
            last_centroid = self._centroid(last_keypoints)

            if np.isnan(pred_centroid).any() or np.isnan(last_centroid).any():
                candidate_keypoints = last_keypoints  # hold last (no valid prediction)
            elif self.kf_track_features == "keypoints":
                # Per-node mode: blend each tracked node's predicted position with its
                # last observed position; non-tracked nodes are translated rigidly by
                # the mean tracked displacement. Uses the pose directly (noisier than
                # the rigid centroid candidate), with a tolerant similarity score
                # (`oks_stddev`) or bbox/iou recommended.
                idx = self._resolved_node_indices
                pred_points = self._predicted_points(mean)  # (K, 2)
                last_tracked = last_keypoints[idx]
                disp = pred_points - last_tracked
                blended = last_tracked + blend * disp
                blended = np.where(np.isnan(blended), pred_points, blended)
                candidate_keypoints = last_keypoints.copy()
                candidate_keypoints[idx] = blended
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    mean_disp = np.nanmean(disp, axis=0)
                if not np.isnan(mean_disp).any():
                    mask = np.ones(self._n_nodes, dtype=bool)
                    mask[idx] = False
                    candidate_keypoints[mask] = last_keypoints[mask] + blend * mean_disp
            else:
                # Centroid mode: rigidly translate the last observed pose by a fraction
                # of the predicted centroid displacement. The weight is constant (NOT
                # scaled up with staleness): a coasting prediction is *less* reliable,
                # so amplifying it during gaps just injects swaps under noise.
                displacement = blend * (pred_centroid - last_centroid)
                candidate_keypoints = last_keypoints + displacement

            predicted[track_id].append(
                TrackedInstanceFeature(
                    feature=feature_method(candidate_keypoints),
                    src_predicted_instance=ref["src"],
                    frame_idx=ref["frame_idx"],
                    tracking_score=ref["score"] if ref["score"] is not None else 1.0,
                    shifted_keypoints=candidate_keypoints,
                )
            )
        return predicted


def connect_single_breaks(
    lfs: List[sio.LabeledFrame], max_instances: int
) -> List[sio.LabeledFrame]:
    """Merge single-frame breaks in tracks by connecting single lost track with single new track.

    Args:
        lfs: List of `LabeledFrame` objects with predicted instances.
        max_instances: The maximum number of instances we want per frame.

    Returns:
        Updated list of labeled frames with modified track IDs.
    """
    if not lfs:
        return lfs

    # Move instances in new tracks into tracks that disappeared on previous frame
    fix_track_map = dict()
    last_good_frame_tracks = {inst.track for inst in lfs[0].instances}
    for lf in lfs:
        frame_tracks = {inst.track for inst in lf.instances}

        tracks_fixed_before = frame_tracks.intersection(set(fix_track_map.keys()))
        if tracks_fixed_before:
            for inst in lf.instances:
                if (
                    inst.track in fix_track_map
                    and fix_track_map[inst.track] not in frame_tracks
                ):
                    inst.track = fix_track_map[inst.track]
                    frame_tracks = {inst.track for inst in lf.instances}

        extra_tracks = frame_tracks - last_good_frame_tracks
        missing_tracks = last_good_frame_tracks - frame_tracks

        if len(extra_tracks) == 1 and len(missing_tracks) == 1:
            for inst in lf.instances:
                if inst.track in extra_tracks:
                    old_track = inst.track
                    new_track = missing_tracks.pop()
                    fix_track_map[old_track] = new_track
                    inst.track = new_track

                    break
        else:
            # Update last_good_frame_tracks when we have at least as many instances
            # as before. This prevents stale reference when max_instances doesn't
            # match actual count or when first frame has fewer instances.
            if len(frame_tracks) >= len(last_good_frame_tracks):
                last_good_frame_tracks = frame_tracks

    return lfs


class RateColumn(rich.progress.ProgressColumn):
    """Renders the progress rate."""

    def render(self, task: "Task") -> rich.progress.Text:
        """Show progress rate."""
        speed = task.speed
        if speed is None:
            return rich.progress.Text("?", style="progress.data.speed")
        return rich.progress.Text(f"{speed:.1f} frames/s", style="progress.data.speed")


def run_tracker(
    untracked_frames: List[sio.LabeledFrame],
    window_size: int = 5,
    min_new_track_points: int = 0,
    candidates_method: str = "fixed_window",
    min_match_points: int = 0,
    features: str = "keypoints",
    scoring_method: str = "oks",
    scoring_reduction: str = "mean",
    robust_best_instance: float = 1.0,
    oks_stddev: Optional[float] = None,
    track_matching_method: str = "hungarian",
    max_tracks: Optional[int] = None,
    use_flow: bool = False,
    of_img_scale: float = 1.0,
    of_window_size: int = 21,
    of_max_levels: int = 3,
    use_kalman: bool = False,
    kf_track_features: str = "centroid",
    kf_init_frame_count: int = 10,
    kf_node_indices: Optional[List[int]] = None,
    kf_reset_gap_size: int = 5,
    post_connect_single_breaks: bool = False,
    tracking_target_instance_count: Optional[int] = None,
    tracking_pre_cull_to_target: int = 0,
    tracking_pre_cull_iou_threshold: float = 0,
    tracking_clean_instance_count: int = 0,
    tracking_clean_iou_threshold: float = 0,
) -> List[sio.LabeledFrame]:
    """Run tracking on a given set of frames.

    Args:
        untracked_frames: List of labeled frames with predicted instances to be tracked.
        window_size: Number of frames to look for in the candidate instances to match
                with the current detections. Default: 5.
        min_new_track_points: We won't spawn a new track for an instance with
            fewer than this many points. Default: 0.
        candidates_method: Either of `fixed_window` or `local_queues`. In fixed window
            method, candidates from the last `window_size` frames. In local queues,
            last `window_size` instances for each track ID is considered for matching
            against the current detection. Default: `fixed_window`.
        min_match_points: Minimum non-NaN points for match candidates. Default: 0.
        features: Feature representation for the candidates to update current detections.
            One of [`keypoints`, `centroids`, `bboxes`, `image`]. Default: `keypoints`.
        scoring_method: Method to compute association score between features from the
            current frame and the previous tracks. One of [`oks`, `cosine_sim`, `iou`,
            `euclidean_dist`]. Default: `oks`.
        scoring_reduction: Method to aggregate and reduce multiple scores if there are
            several detections associated with the same track. One of [`mean`, `max`,
            `robust_quantile`]. Default: `mean`.
        robust_best_instance: If the value is between 0 and 1
            (excluded), use a robust quantile similarity score for the
            track. If the value is 1, use the max similarity (non-robust).
            For selecting a robust score, 0.95 is a good value.
        track_matching_method: Track matching algorithm. One of `hungarian`, `greedy.
            Default: `hungarian`.
        max_tracks: Meaximum number of new tracks to be created to avoid redundant tracks.
            (only for local queues candidate) Default: None.
        use_flow: If True, `FlowShiftTracker` is used, where the poses are matched using
        optical flow shifts. Default: `False`.
        of_img_scale: Factor to scale the images by when computing optical flow. Decrease
            this to increase performance at the cost of finer accuracy. Sometimes
            decreasing the image scale can improve performance with fast movements.
            Default: 1.0. (only if `use_flow` is True)
        of_window_size: Optical flow window size to consider at each pyramid scale
            level. Default: 21. (only if `use_flow` is True)
        of_max_levels: Number of pyramid scale levels to consider. This is different
            from the scale parameter, which determines the initial image scaling.
                Default: 3. (only if `use_flow` is True).
        oks_stddev: Keypoint-spread normalization constant for `oks` scoring; larger is
            more tolerant of localization error. `None` (default) auto-resolves to 0.1
            for `kf_track_features="keypoints"` and 0.025 otherwise.
        use_kalman: If True, `KalmanShiftTracker` is used, where poses are predicted with
            a per-track constant-velocity Kalman filter. Requires
            `tracking_target_instance_count` (or `max_tracks`) and is mutually exclusive
            with `use_flow`. Default: `False`.
        kf_track_features: What the Kalman motion model tracks: `centroid` (default) or
            `keypoints` (per-node poses; noisier). (only if `use_kalman` is True)
        kf_init_frame_count: Number of warm-up frames tracked with the base path before
            the Kalman filters are fit via EM. Default: 10. (only if `use_kalman` is True)
        kf_node_indices: Skeleton node (row) indices to track with the motion model.
            `None` uses all nodes. Default: None. (only if `use_kalman` is True)
        kf_reset_gap_size: Number of consecutive missed frames after which a stale track's
            filter is reset. Default: 5. (only if `use_kalman` is True)
        post_connect_single_breaks: If True and `max_tracks` is not None with local queues candidate method,
            connects track breaks when exactly one track is lost and exactly one new track is spawned in the frame.
        tracking_target_instance_count: Target number of instances to track per frame. (default: None)
        tracking_pre_cull_to_target: If non-zero and target_instance_count is also non-zero, then cull instances over target count per frame *before* tracking. (default: 0)
        tracking_pre_cull_iou_threshold: If non-zero and pre_cull_to_target also set, then use IOU threshold to remove overlapping instances over count *before* tracking. (default: 0)
        tracking_clean_instance_count: Target number of instances to clean *after* tracking. (default: 0)
        tracking_clean_iou_threshold: IOU to use when culling instances *after* tracking. (default: 0)

    Returns:
        `sio.Labels` object with tracked instances.

    """
    tracker = Tracker.from_config(
        window_size=window_size,
        min_new_track_points=min_new_track_points,
        candidates_method=candidates_method,
        min_match_points=min_match_points,
        features=features,
        scoring_method=scoring_method,
        scoring_reduction=scoring_reduction,
        robust_best_instance=robust_best_instance,
        oks_stddev=oks_stddev,
        track_matching_method=track_matching_method,
        max_tracks=max_tracks,
        use_flow=use_flow,
        of_img_scale=of_img_scale,
        of_window_size=of_window_size,
        of_max_levels=of_max_levels,
        use_kalman=use_kalman,
        kf_track_features=kf_track_features,
        kf_init_frame_count=kf_init_frame_count,
        kf_node_indices=kf_node_indices,
        kf_reset_gap_size=kf_reset_gap_size,
        tracking_target_instance_count=tracking_target_instance_count,
        tracking_pre_cull_to_target=tracking_pre_cull_to_target,
        tracking_pre_cull_iou_threshold=tracking_pre_cull_iou_threshold,
    )

    try:
        with Progress(
            "{task.description}",
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            MofNCompleteColumn(),
            "ETA:",
            TimeRemainingColumn(),
            "Elapsed:",
            TimeElapsedColumn(),
            RateColumn(),
            auto_refresh=False,
            refresh_per_second=4,
            speed_estimate_period=5,
        ) as progress:
            task = progress.add_task("Tracking...", total=len(untracked_frames))
            last_report = time()

            tracked_lfs = []
            # Only optical flow reads pixels: decoding (and queueing) every frame
            # for any other tracker is pure overhead.
            for lf in untracked_frames:
                # prefer user instances over predicted instance
                instances = []
                if lf.has_user_instances:
                    instances_to_track = lf.user_instances
                    if lf.has_predicted_instances:
                        instances = lf.predicted_instances
                else:
                    instances_to_track = lf.predicted_instances

                instances.extend(
                    tracker.track(
                        untracked_instances=instances_to_track,
                        frame_idx=lf.frame_idx,
                        image=lf.image if tracker.needs_image else None,
                    )
                )
                tracked_lfs.append(
                    sio.LabeledFrame(
                        video=lf.video, frame_idx=lf.frame_idx, instances=instances
                    )
                )

                progress.update(task, advance=1)

                if time() - last_report > 0.25:
                    progress.refresh()
                    last_report = time()

    except KeyboardInterrupt:
        logger.info("Tracking interrupted by user")
        raise KeyboardInterrupt

    if not tracked_lfs:
        logger.info("0 frames to track; skipping tracking post-processing.")
        return tracked_lfs

    if tracking_clean_instance_count > 0:
        logger.info("Post-processing: Culling instances...")
        tracked_lfs = cull_instances(
            tracked_lfs, tracking_clean_instance_count, tracking_clean_iou_threshold
        )
        if not post_connect_single_breaks:
            logger.info("Post-processing: Connecting single breaks...")
            tracked_lfs = connect_single_breaks(
                tracked_lfs, tracking_clean_instance_count
            )

    if post_connect_single_breaks:
        if (
            tracking_target_instance_count is None
            or tracking_target_instance_count == 0
        ):
            if max_tracks is not None:
                suggestion = f"Add --tracking_target_instance_count {max_tracks} to your command (using your --max_tracks value)."
            else:
                suggestion = "Add --tracking_target_instance_count N where N is the expected number of instances per frame."
            message = (
                f"--post_connect_single_breaks requires --tracking_target_instance_count to be set. "
                f"{suggestion}"
            )
            logger.error(message)
            raise ValueError(message)
        start_final_pass_time = time()
        start_fp_timestamp = str(datetime.now())
        logger.info(
            f"Started final-pass (connecting single breaks) at: {start_fp_timestamp}"
        )
        tracked_lfs = connect_single_breaks(
            tracked_lfs, max_instances=tracking_target_instance_count
        )
        finish_fp_timestamp = str(datetime.now())
        total_fp_elapsed = time() - start_final_pass_time
        logger.info(
            f"Finished final-pass (connecting single breaks) at: {finish_fp_timestamp}"
        )
        logger.info(f"Total runtime: {total_fp_elapsed} secs")

    return tracked_lfs
