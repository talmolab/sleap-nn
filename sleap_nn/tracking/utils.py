"""Helper functions for Tracker module."""

import functools
import math
from typing import List, Tuple, Union, Optional
from scipy.optimize import linear_sum_assignment
import operator
import numpy as np
import sleap_io as sio


def hungarian_matching(cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
    """Match new instances to existing tracks using Hungarian matching."""
    # Replace inf/nan with a large finite value so linear_sum_assignment doesn't
    # raise "cost matrix is infeasible".
    invalid = ~np.isfinite(cost_matrix)
    if invalid.any():
        cost_matrix = np.copy(cost_matrix)
        finite_vals = cost_matrix[~invalid]
        fill = (np.abs(finite_vals).max() * 10 + 1) if finite_vals.size > 0 else 1e6
        cost_matrix[invalid] = fill

    row_ids, col_ids = linear_sum_assignment(cost_matrix)
    return row_ids, col_ids


def greedy_matching(cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
    """Match new instances to existing tracks using greedy bipartite matching."""
    # Sort edges by ascending cost.
    rows, cols = np.unravel_index(np.argsort(cost_matrix, axis=None), cost_matrix.shape)

    # Greedily assign edges: walk them from the lowest cost and take every edge
    # whose row and column are both still free. One pass, the same assignments in
    # the same order as repeatedly taking the cheapest edge and deleting the edges
    # it conflicts with.
    row_used = np.zeros(cost_matrix.shape[0], dtype=bool)
    col_used = np.zeros(cost_matrix.shape[1], dtype=bool)
    row_inds, col_inds = [], []
    for k, (row, col) in enumerate(zip(rows.tolist(), cols.tolist())):
        if row_used[row] or col_used[col]:
            continue
        row_used[row] = col_used[col] = True
        row_inds.append(rows[k])
        col_inds.append(cols[k])

    return row_inds, col_inds


def get_keypoints(pred_instance: Union[sio.PredictedInstance, np.ndarray]):
    """Return keypoints as np.array from the `PredictedInstance` object."""
    if isinstance(pred_instance, np.ndarray):
        return pred_instance
    return pred_instance.numpy()


def get_centroid(pred_instance: Union[sio.PredictedInstance, np.ndarray]):
    """Return the centroid of the `PredictedInstance` object."""
    pts = pred_instance
    if not isinstance(pred_instance, np.ndarray):
        pts = pred_instance.numpy()
    if pts.ndim != 2 or pts.dtype not in (np.float64, np.float32):
        return np.nanmedian(pts, axis=0)
    # Same values as `np.nanmedian(pts, axis=0)`, bit for bit, without its masked-
    # array path for small inputs (~0.25 ms per instance): the plain median when
    # nothing is missing, else the median of each column's non-NaN values (NaN for
    # a column with none, where `np.nanmedian` also returns NaN, with a warning).
    # float32 points are the optical-flow tracker's shifted candidates; both
    # medians average the two middle values in the input's dtype.
    missing = np.isnan(pts)
    if not missing.any():
        return np.median(pts, axis=0)
    centroid = np.empty(pts.shape[1], dtype=pts.dtype)
    for j in range(pts.shape[1]):
        column = pts[~missing[:, j], j]
        centroid[j] = np.median(column) if column.size else np.nan
    return centroid


def get_bbox(
    pred_instance: Union[sio.PredictedInstance, "sio.BoundingBox", np.ndarray],
):
    """Return ``[xmin, ymin, xmax, ymax]`` for a detection.

    A bounding box (``sio.UserBoundingBox`` / ``sio.PredictedBoundingBox``, the
    ``"bboxes"`` feature on the box carrier) gives its own extent: the box itself,
    or the axis-aligned extent of a rotated one. A pose instance (or a points
    array) gives the extent of its visible nodes.
    """
    if is_bounding_box(pred_instance):
        return np.asarray(pred_instance.bounds, dtype=np.float64)
    points = (
        pred_instance.numpy()
        if not isinstance(pred_instance, np.ndarray)
        else pred_instance
    )
    bbox = np.concatenate(
        [
            np.nanmin(points, axis=0),
            np.nanmax(points, axis=0),
        ]  # [xmin, ymin, xmax, ymax]
    )
    return bbox


def is_segmentation_mask(obj) -> bool:
    """True if ``obj`` is a segmentation mask rather than a keypoint instance.

    Mask tracking flows ``sio.PredictedSegmentationMask`` objects through the
    same code paths as ``sio.PredictedInstance``; this is the single predicate
    used to dispatch the pose-vs-mask differences (no ``.numpy()`` keypoints).
    """
    return isinstance(obj, _segmentation_mask_types())


@functools.lru_cache(maxsize=None)
def _segmentation_mask_types() -> tuple:
    """The sleap-io mask classes, resolved once.

    sleap-io exposes them through a lazy loader that runs ``importlib`` on every
    attribute access; ``is_segmentation_mask`` is called per detection and per
    candidate, so the lookup is cached on first use (not at import time, which
    would load the classes eagerly for every importer of this module).
    """
    return (sio.PredictedSegmentationMask, sio.SegmentationMask)


def is_bounding_box(obj) -> bool:
    """True if ``obj`` is a bounding box (``sio.UserBoundingBox`` / ``PredictedBoundingBox``).

    Box tracking flows ``sio.BoundingBox`` objects through the same code paths as
    pose instances and masks; this predicate dispatches the box-specific geometry
    (the box's own extent, no ``.numpy()`` keypoints).
    """
    return isinstance(obj, _bounding_box_types())


@functools.lru_cache(maxsize=None)
def _bounding_box_types() -> tuple:
    """The sleap-io bounding-box base class, resolved once (see ``_segmentation_mask_types``)."""
    return (sio.BoundingBox,)


def box_area(obj) -> float:
    """Axis-aligned area (px) of a bounding box's extent; 0 for an empty/NaN box."""
    x1, y1, x2, y2 = (float(v) for v in obj.bounds)
    w, h = x2 - x1, y2 - y1
    if not (np.isfinite(w) and np.isfinite(h)) or w < 0 or h < 0:
        return 0.0
    return w * h


class MaskFeature:
    """Compact mask feature for fast IoU: a tight bbox crop + absolute offset.

    A full-resolution segmentation mask (e.g. 1280x1024) is almost all
    background, so the per-pair mask-IoU only needs the foreground bbox: store
    the cropped boolean array (``crop``), its absolute top-left ``(y0, x0)`` in
    the original image frame, and the foreground ``area`` (px, precomputed). IoU
    between two features then AND-s only the *overlap* of their bboxes (usually
    tiny or empty) and reads ``area`` in O(1) — vs. allocating + AND/OR-ing a
    full-resolution canvas per pair. Coordinates are absolute, so this matches
    the full-canvas :func:`sleap_nn.evaluation._mask_iou` exactly.
    """

    __slots__ = ("crop", "y0", "x0", "area")

    def __init__(self, crop: np.ndarray, y0: int, x0: int, area: int):
        """Store the bbox crop, its absolute top-left ``(y0, x0)`` and area."""
        self.crop = crop
        self.y0 = int(y0)
        self.x0 = int(x0)
        self.area = int(area)


def _mask_feature_from_dense(data: np.ndarray) -> MaskFeature:
    """Build a :class:`MaskFeature` from a dense bool mask (scans for the bbox)."""
    data = np.ascontiguousarray(data, dtype=bool)
    rows = np.any(data, axis=1)
    if not rows.any():
        return MaskFeature(np.zeros((0, 0), dtype=bool), 0, 0, 0)
    cols = np.any(data, axis=0)
    y0 = int(np.argmax(rows))
    y1 = len(rows) - int(np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = len(cols) - int(np.argmax(cols[::-1]))
    crop = data[y0:y1, x0:x1]
    return MaskFeature(crop, y0, x0, int(np.count_nonzero(crop)))


def get_mask(
    pred_mask: Union["sio.PredictedSegmentationMask", np.ndarray, MaskFeature],
) -> MaskFeature:
    """Return a compact :class:`MaskFeature` for a `PredictedSegmentationMask`.

    Mirrors :func:`get_keypoints`/:func:`get_bbox` as the ``"masks"`` feature
    extractor. The mask is decoded onto the **image-pixel grid** first, then
    cropped to its foreground bbox (using the mask's own ``.bbox`` when available,
    avoiding a scan); the crop is cached as the candidate feature so scoring
    reuses it without re-decoding and only touches the foreground region.

    The image-grid decode is essential: sio ``.data`` decodes at the mask's
    *stored* resolution, which for the default inference path
    (``full_res_masks=False``, masks encoded at output-stride, ``scale~=0.5``) is
    NOT the image grid, while ``.bbox`` is always in IMAGE space. Cropping the
    stride-res ``.data`` with image-space bbox indices would slice the wrong
    region (often entirely out of bounds -> empty -> ``compute_mask_iou`` 1.0 for
    every pair, scrambling identity). :func:`decode_mask_to_image_res` is a
    zero-copy passthrough for ``scale==1`` masks (legacy full-res), so that path
    is unchanged.
    """
    if isinstance(pred_mask, MaskFeature):
        return pred_mask
    if isinstance(pred_mask, np.ndarray):
        return _mask_feature_from_dense(pred_mask)
    from sleap_nn.inference.segmentation_convert import decode_mask_to_image_res

    data = decode_mask_to_image_res(pred_mask)
    bbox = getattr(pred_mask, "bbox", None)
    if bbox is not None:
        # PredictedSegmentationMask.bbox is (x, y, width, height) (XYWH), in IMAGE
        # space -- consistent with the image-grid `data` decoded above.
        x, y, w, h = (int(round(float(v))) for v in bbox)
        height, width = data.shape
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(height, y + h), min(width, x + w)
        if y1 > y0 and x1 > x0:
            crop = data[y0:y1, x0:x1]
            return MaskFeature(crop, y0, x0, int(np.count_nonzero(crop)))
    return _mask_feature_from_dense(data)


def count_valid_points(obj) -> int:
    """Number of valid points used to gate track spawning/matching.

    For a keypoint instance this is the count of non-NaN nodes; for a
    segmentation mask (or a bounding box) there are no keypoints, so the area
    (foreground px; the box's extent) is the analogous "support" measure (``min_new_track_points`` /
    ``min_match_points`` then read as a pixel-area threshold; default 0 keeps
    every non-empty mask and drops empty ones).
    """
    if is_segmentation_mask(obj):
        return int(obj.area)
    if is_bounding_box(obj) and getattr(obj, "instance", None) is not None:
        # A box that stands for its pose: the thresholds are about the pose.
        return count_valid_points(obj.instance)
    if is_bounding_box(obj):
        # A box has no keypoints either: its area is the support measure, as for a
        # mask. A valid box always counts at least 1 (a sub-pixel box is still a
        # detection), an empty / NaN box 0.
        area = box_area(obj)
        return max(1, int(area)) if area > 0 else 0
    points = obj if isinstance(obj, np.ndarray) else obj.numpy()
    return int((~np.isnan(points).any(axis=1)).sum())


def get_embedding(pred_instance):
    """Return the appearance re-ID embedding vector for a detection.

    The ``"embeddings"`` feature extractor (mirrors :func:`get_keypoints` /
    :func:`get_mask`). Reads the appearance vector attached by the ``embedding``
    (re-ID) model into the single ``identity_embedding`` slot (sleap-io #535); works
    on any embedding-carrying detection (``PredictedInstance`` *or*
    ``PredictedSegmentationMask`` — both carry ``identity_embedding``), so embedding
    tracking is keypoint/mask agnostic. Scored by :func:`compute_cosine_sim`.

    Returns the vector as a ``float32`` ``np.ndarray`` of shape ``(D,)``, or
    ``None`` when the detection carries no embedding. ``None`` is the "no feature"
    sentinel: :func:`compute_cosine_sim` maps it to ``NaN`` (-> ``inf`` cost in
    :meth:`Tracker.scores_to_cost_matrix`), so a detection that is missing its
    embedding simply never matches and spawns a fresh track instead of crashing the
    run. An ``np.ndarray`` is passed through unchanged (a precomputed feature).
    """
    if isinstance(pred_instance, np.ndarray):
        return pred_instance
    emb = getattr(pred_instance, "identity_embedding", None)
    if emb is None:
        return None
    return np.asarray(emb.vector, dtype=np.float32)


def compute_euclidean_distance(a, b):
    """Return the negative euclidean distance between vectors ``a`` and ``b``.

    A similarity (higher = closer); the cost negation happens in
    :meth:`Tracker.scores_to_cost_matrix`. Hardened against the same degenerate
    inputs as :func:`compute_cosine_sim` (it is the one explicit alternative metric
    for ``features="embeddings"``, so a detection lacking an appearance vector ->
    :func:`get_embedding` returns ``None``, and embeddings of differing dim can
    co-occur): a ``None`` operand, an empty/shape-mismatched pair, or a non-finite
    result reduces to ``NaN`` (-> ``inf`` cost -> no match) instead of raising. The
    real-array centroid path is unaffected (its inputs are never ``None``).
    """
    if a is None or b is None:
        return np.nan
    # Fast path for the GEOMETRIC callers (centroids / keypoints), whose features
    # are always real 1-D float64 ndarrays of matching shape. `euclidean_dist` is
    # the metric `apply_tracking` auto-selects for single-node/centroid tracking, so
    # a default run pays the `asarray` + `ravel` normalization below on every pair
    # for no behavioral change; skipping it is ~29% (3.7 -> 2.6 us/pair measured).
    # The `float64` gate keeps this BIT-IDENTICAL to the general path -- a float32
    # embedding vector would otherwise accumulate in float32 and shift the score by
    # ~1e-7, which the appearance-matrix equivalence test catches.
    if (
        type(a) is np.ndarray
        and type(b) is np.ndarray
        and a.dtype == np.float64
        and b.dtype == np.float64
        and a.ndim == 1
        and a.shape == b.shape
        and a.size > 0
    ):
        # `math.sqrt(d.dot(d))` over `np.linalg.norm(d)`: same float64 result (checked
        # bit-for-bit over 250k random coordinate pairs at pixel magnitudes), ~35%
        # less dispatch overhead. The `isfinite` check below still catches an
        # overflow, which `norm`'s internal scaling would have avoided.
        d = a - b
        dist = math.sqrt(d.dot(d))
        return np.nan if not np.isfinite(dist) else -float(dist)
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or a.shape != b.shape:
        return np.nan
    dist = float(np.linalg.norm(a - b))
    return np.nan if not np.isfinite(dist) else -dist


def compute_iou(a, b):
    """Return the intersection over union for given a and b bounding boxes [xmin, ymin, xmax, ymax]."""
    (xmin1, ymin1, xmax1, ymax1), (xmin2, ymin2, xmax2, ymax2) = a, b

    xmin_intersection = max(xmin1, xmin2)
    ymin_intersection = max(ymin1, ymin2)
    xmax_intersection = min(xmax1, xmax2)
    ymax_intersection = min(ymax1, ymax2)

    intersection_area = max(0, xmax_intersection - xmin_intersection + 1) * max(
        0, ymax_intersection - ymin_intersection + 1
    )
    bbox1_area = (xmax1 - xmin1 + 1) * (ymax1 - ymin1 + 1)
    bbox2_area = (xmax2 - xmin2 + 1) * (ymax2 - ymin2 + 1)
    union_area = bbox1_area + bbox2_area - intersection_area

    iou = intersection_area / union_area
    return iou


def compute_mask_iou(a, b) -> float:
    """Return the IoU of two segmentation masks (higher = more similar).

    The ``"mask_iou"`` scoring method. Operates on :class:`MaskFeature` (the
    ``"masks"`` feature); raw dense bool arrays are accepted too (coerced via
    :func:`get_mask`). The intersection is computed only over the *overlap* of
    the two foreground bboxes — see :class:`MaskFeature` — which is numerically
    identical to the full-canvas :func:`sleap_nn.evaluation._mask_iou` (top-left
    aligned, shape-mismatch safe, empty/empty -> 1.0) but avoids touching the
    background. This is a similarity, like ``oks``/``iou``; the cost negation
    (``cost = -score``) happens in :meth:`Tracker.scores_to_cost_matrix`, so it
    must NOT be negated here. Pixel IoU (not bbox-IoU on ``mask.bbox``) sidesteps
    the XYWH-vs-XYXY bbox-format issue.
    """
    fa = a if isinstance(a, MaskFeature) else get_mask(a)
    fb = b if isinstance(b, MaskFeature) else get_mask(b)
    inter = _mask_feature_intersection(fa, fb)
    union = fa.area + fb.area - inter
    # union == 0 only when both masks are empty -> identical -> 1.0 (matches the
    # _mask_iou degenerate contract).
    return 1.0 if union == 0 else float(inter / union)


def _mask_feature_intersection(fa: MaskFeature, fb: MaskFeature) -> int:
    """Foreground-overlap pixel count between two :class:`MaskFeature` (px)."""
    if fa.area == 0 or fb.area == 0:
        return 0
    ay1, ax1 = fa.y0 + fa.crop.shape[0], fa.x0 + fa.crop.shape[1]
    by1, bx1 = fb.y0 + fb.crop.shape[0], fb.x0 + fb.crop.shape[1]
    oy0, oy1 = max(fa.y0, fb.y0), min(ay1, by1)
    ox0, ox1 = max(fa.x0, fb.x0), min(ax1, bx1)
    if oy1 <= oy0 or ox1 <= ox0:
        return 0  # bboxes disjoint -> no intersection (no array op)
    a_sub = fa.crop[oy0 - fa.y0 : oy1 - fa.y0, ox0 - fa.x0 : ox1 - fa.x0]
    b_sub = fb.crop[oy0 - fb.y0 : oy1 - fb.y0, ox0 - fb.x0 : ox1 - fb.x0]
    return int(np.count_nonzero(a_sub & b_sub))


def compute_cosine_sim(a, b):
    """Return cosine similarity between appearance-embedding vectors ``a`` and ``b``.

    The ``"cosine_sim"`` scoring method, paired with the ``"embeddings"`` feature
    (:func:`get_embedding`). Higher = more similar (a similarity like ``oks`` /
    ``iou``; the cost negation ``cost = -score`` happens in
    :meth:`Tracker.scores_to_cost_matrix`, so it must NOT be negated here).
    Output range is ``[-1, 1]``.

    Hardened against the degenerate inputs the embedding path can produce
    (utils.py:249, SPEC §7): a ``None`` feature (a detection with no appearance
    embedding -> :func:`get_embedding` returns ``None``), a zero-norm vector, a
    shape mismatch, or non-finite values all reduce to ``NaN`` rather than a
    ``ZeroDivisionError`` / ``RuntimeWarning``. ``NaN`` flows to ``inf`` cost in
    :meth:`Tracker.scores_to_cost_matrix` (no match), so a missing/garbage
    embedding spawns a fresh track instead of crashing the run.
    """
    if a is None or b is None:
        return np.nan
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or a.shape != b.shape:
        return np.nan
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denom) or denom == 0.0:
        return np.nan
    return float(np.dot(a, b) / denom)


def nms_fast(boxes, scores, iou_threshold, target_count=None) -> List[int]:
    """From: https://www.pyimagesearch.com/2015/02/16/faster-non-maximum-suppression-python/."""
    # if there are no boxes, return an empty list
    if len(boxes) == 0:
        return []

    # if we already have fewer boxes than the target count, return all boxes
    if target_count and len(boxes) < target_count:
        return list(range(len(boxes)))

    # if the bounding boxes coordinates are integers, convert them to floats --
    # this is important since we'll be doing a bunch of divisions
    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    # initialize the list of picked indexes
    picked_idxs = []

    # init list of boxes removed by nms
    nms_idxs = []
    # grab the coordinates of the bounding boxes
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # compute the area of the bounding boxes and sort the bounding
    # boxes by their scores
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(scores)

    # keep looping while some indexes still remain in the indexes list
    while len(idxs) > 0:
        # we want to add the best box which is the last box in sorted list
        picked_box_idx = idxs[-1]

        # last = len(idxs) - 1
        # i = idxs[last]
        picked_idxs.append(picked_box_idx)

        # find the largest (x, y) coordinates for the start of
        # the bounding box and the smallest (x, y) coordinates
        # for the end of the bounding box
        xx1 = np.maximum(x1[picked_box_idx], x1[idxs[:-1]])
        yy1 = np.maximum(y1[picked_box_idx], y1[idxs[:-1]])
        xx2 = np.minimum(x2[picked_box_idx], x2[idxs[:-1]])
        yy2 = np.minimum(y2[picked_box_idx], y2[idxs[:-1]])

        # compute the width and height of the bounding box
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        # compute the ratio of overlap
        overlap = (w * h) / area[idxs[:-1]]

        # find boxes with iou over threshold
        nms_for_new_box = np.where(overlap > iou_threshold)[0]
        nms_idxs.extend(list(idxs[nms_for_new_box]))

        # delete new box (last in list) plus nms boxes
        idxs = np.delete(idxs, nms_for_new_box)[:-1]

    # if we're below the target number of boxes, add some back
    if target_count and nms_idxs and len(picked_idxs) < target_count:
        # sort by descending score
        nms_idxs.sort(key=lambda idx: -scores[idx])

        add_back_count = min(len(nms_idxs), target_count - len(picked_idxs))
        picked_idxs.extend(nms_idxs[:add_back_count])

    # return the list of picked boxes
    return picked_idxs


def nms_instances(
    instances, iou_threshold, target_count=None
) -> Tuple[List[sio.PredictedInstance], List[sio.PredictedInstance]]:
    """NMS for instances."""
    # get_bbox: # [xmin, ymin, xmax, ymax]
    boxes = np.array([get_bbox(inst) for inst in instances])
    scores = np.array([inst.score for inst in instances])
    picks = nms_fast(boxes, scores, iou_threshold, target_count)

    to_keep = [inst for i, inst in enumerate(instances) if i in picks]
    to_remove = [inst for i, inst in enumerate(instances) if i not in picks]

    return to_keep, to_remove


def _instances_over_count(
    instances: List[sio.PredictedInstance],
    instance_count: int,
    iou_threshold: Optional[float] = None,
) -> List[sio.PredictedInstance]:
    """Select the instances to remove to get down to `instance_count`.

    Overlapping instances are removed first via NMS (if `iou_threshold` is set),
    then the lowest-scoring of the remaining instances.

    Args:
        instances: The predicted instances for a single frame.
        instance_count: The maximum number of instances we want per frame.
        iou_threshold: Intersection over Union (IOU) threshold to use when
            removing overlapping instances over target count; if None, then
            only use score to determine which instances to remove.

    Returns:
        The instances to remove (empty if already within `instance_count`).
    """
    if len(instances) <= instance_count:
        return []

    keep_instances = instances
    extra_instances = []

    # Use NMS to remove overlapping instances over target count
    if iou_threshold:
        keep_instances, extra_instances = nms_instances(
            keep_instances,
            iou_threshold=iou_threshold,
            target_count=instance_count,
        )

    # Use lower score to remove the remaining (post-NMS) instances over target count
    if len(keep_instances) > instance_count:
        by_score = sorted(keep_instances, key=operator.attrgetter("score"))
        extra_instances = (
            extra_instances + by_score[: len(keep_instances) - instance_count]
        )

    return extra_instances


def cull_instances(
    frames: List[sio.LabeledFrame],
    instance_count: int,
    iou_threshold: Optional[float] = None,
):
    """Removes instances from frames over instance per frame threshold.

    Args:
        frames: The list of `LabeledFrame` objects with predictions.
        instance_count: The maximum number of instances we want per frame.
        iou_threshold: Intersection over Union (IOU) threshold to use when
            removing overlapping instances over target count; if None, then
            only use score to determine which instances to remove.

    Returns:
        The (possibly empty) input `frames`, also modified in place.
    """
    if not frames:
        return frames

    frames.sort(key=lambda lf: lf.frame_idx)

    for lf in frames:
        # Remove by identity (not `same_pose_as`) so a kept instance whose pose
        # happens to equal a removed one is not deleted along with it.
        extra_ids = {
            id(inst)
            for inst in _instances_over_count(
                lf.predicted_instances, instance_count, iou_threshold
            )
        }
        if extra_ids:
            lf.instances = [inst for inst in lf.instances if id(inst) not in extra_ids]

    return frames


def cull_frame_instances(
    instances_list: List[sio.Instance],
    instance_count: int,
    iou_threshold: Optional[float] = None,
) -> List[sio.Instance]:
    """Removes instances (for single frame) over instance per frame threshold.

    Only `PredictedInstance`s are culled. User-labeled `Instance`s are always kept
    and do not count toward `instance_count` (they have no score, and removing
    human labels is never the intent of a prediction cleanup).

    Args:
        instances_list: The list of instances for a single frame.
        instance_count: The maximum number of predicted instances we want per frame.
        iou_threshold: Intersection over Union (IOU) threshold to use when
            removing overlapping instances over target count; if None, then
            only use score to determine which instances to remove.

    Returns:
        A new list with the predicted instances over `instance_count` removed, in
        their original order. The input list is not modified.
    """
    if not instances_list:
        return []

    predicted_instances = [
        inst for inst in instances_list if isinstance(inst, sio.PredictedInstance)
    ]
    extra_ids = {
        id(inst)
        for inst in _instances_over_count(
            predicted_instances, instance_count, iou_threshold
        )
    }
    return [inst for inst in instances_list if id(inst) not in extra_ids]
