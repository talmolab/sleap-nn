"""Inference-level postprocessing filters for pose predictions.

This module provides filters that run after model inference but before tracking.
These filters are independent of tracking configuration and can be used standalone.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

import attrs
import numpy as np
import sleap_io as sio
import torch

if TYPE_CHECKING:
    from sleap_nn.inference.layers.configs import PostprocessConfig
    from sleap_nn.inference.outputs import Outputs


def filter_by_node_count(
    labels: sio.Labels,
    min_visible_nodes: int = 0,
    min_visible_node_fraction: float = 0.0,
) -> sio.Labels:
    """Filter instances with insufficient visible keypoints.

    Removes predicted instances that have too few detected/visible keypoints.
    This is useful for cleaning up spurious detections that only have 1-2 nodes
    or for requiring a minimum skeleton completeness.

    This filter runs independently of tracking and can be used to clean up
    model outputs before saving or further processing.

    Args:
        labels: Labels object with predicted instances to filter.
        min_visible_nodes: Minimum number of visible (non-NaN) keypoints required.
            Instances with fewer visible nodes are removed.
            Default: 0 (no filtering by absolute count).
        min_visible_node_fraction: Minimum fraction of skeleton nodes that must
            be visible. Value should be in [0, 1]. For example, 0.5 requires at
            least half of the skeleton's nodes to be detected.
            Default: 0.0 (no filtering by fraction).

    Returns:
        The input Labels object with low-node-count instances removed.
        Modification is done in place, but the object is also returned
        for convenience.

    Example:
        >>> # Require at least 3 visible nodes
        >>> labels = filter_by_node_count(labels, min_visible_nodes=3)
        >>> # Require at least 50% of skeleton nodes
        >>> labels = filter_by_node_count(labels, min_visible_node_fraction=0.5)
        >>> # Combine both criteria (must pass both)
        >>> labels = filter_by_node_count(
        ...     labels, min_visible_nodes=2, min_visible_node_fraction=0.3
        ... )

    Note:
        - Only affects predicted instances (preserves ground truth instances)
        - An instance must pass ALL specified criteria to be kept
        - A keypoint is "visible" if its coordinates are not NaN
    """
    # Early exit if no filtering requested
    if min_visible_nodes <= 0 and min_visible_node_fraction <= 0.0:
        return labels

    for lf in labels.labeled_frames:
        if len(lf.instances) == 0:
            continue

        kept_instances = []
        for inst in lf.instances:
            # Only filter predicted instances
            if not isinstance(inst, sio.PredictedInstance):
                kept_instances.append(inst)
                continue

            # Count visible nodes
            n_visible = _count_visible_nodes(inst)
            n_total = len(inst.skeleton.nodes)

            # Check absolute count criterion
            if min_visible_nodes > 0 and n_visible < min_visible_nodes:
                continue

            # Check fraction criterion
            if min_visible_node_fraction > 0.0:
                fraction = n_visible / n_total if n_total > 0 else 0.0
                if fraction < min_visible_node_fraction:
                    continue

            # Instance passed all criteria
            kept_instances.append(inst)

        lf.instances = kept_instances

    return labels


def filter_by_node_confidence(
    labels: sio.Labels,
    min_mean_node_score: float = 0.0,
    min_instance_score: float = 0.0,
) -> sio.Labels:
    """Filter instances with low confidence scores.

    Removes predicted instances based on their per-node confidence scores
    and/or overall instance score. This is useful for removing uncertain
    predictions that may have passed the peak threshold but are still
    low quality.

    This filter runs independently of tracking and can be used to clean up
    model outputs before saving or further processing.

    Args:
        labels: Labels object with predicted instances to filter.
        min_mean_node_score: Minimum mean confidence score across visible nodes.
            The mean is computed only over non-NaN keypoints.
            Default: 0.0 (no filtering by mean node score).
        min_instance_score: Minimum overall instance confidence score.
            Default: 0.0 (no filtering by instance score).

    Returns:
        The input Labels object with low-confidence instances removed.
        Modification is done in place, but the object is also returned
        for convenience.

    Example:
        >>> # Require mean node confidence >= 0.5
        >>> labels = filter_by_node_confidence(labels, min_mean_node_score=0.5)
        >>> # Require instance score >= 0.3
        >>> labels = filter_by_node_confidence(labels, min_instance_score=0.3)
        >>> # Combine both criteria
        >>> labels = filter_by_node_confidence(
        ...     labels, min_mean_node_score=0.4, min_instance_score=0.2
        ... )

    Note:
        - Only affects predicted instances (preserves ground truth instances)
        - An instance must pass ALL specified criteria to be kept
        - If point_scores is not available, mean node score check is skipped
        - If instance score is not available, instance score check is skipped
    """
    # Early exit if no filtering requested
    if min_mean_node_score <= 0.0 and min_instance_score <= 0.0:
        return labels

    for lf in labels.labeled_frames:
        if len(lf.instances) == 0:
            continue

        kept_instances = []
        for inst in lf.instances:
            # Only filter predicted instances
            if not isinstance(inst, sio.PredictedInstance):
                kept_instances.append(inst)
                continue

            # Check instance score criterion
            if min_instance_score > 0.0:
                inst_score = _instance_score(inst)
                if inst_score < min_instance_score:
                    continue

            # Check mean node score criterion
            if min_mean_node_score > 0.0:
                mean_score = _mean_node_score(inst)
                if mean_score is not None and mean_score < min_mean_node_score:
                    continue

            # Instance passed all criteria
            kept_instances.append(inst)

        lf.instances = kept_instances

    return labels


def _count_visible_nodes(instance: sio.PredictedInstance) -> int:
    """Count the number of visible (non-NaN) keypoints in an instance.

    Args:
        instance: Predicted instance.

    Returns:
        Number of keypoints with valid (non-NaN) coordinates.
    """
    pts = instance.numpy()  # (n_nodes, 2)
    valid = ~np.isnan(pts).any(axis=1)
    return int(valid.sum())


def _mean_node_score(instance: sio.PredictedInstance) -> Optional[float]:
    """Compute mean confidence score across visible nodes.

    Args:
        instance: Predicted instance.

    Returns:
        Mean confidence score, or None if point scores are not available.
    """
    # Point scores are stored in the structured points array as 'score' field
    try:
        point_scores = instance.points["score"]
    except (KeyError, TypeError, IndexError):
        return None

    if point_scores is None or len(point_scores) == 0:
        return None

    point_scores = np.asarray(point_scores)

    # Only consider scores for visible nodes
    pts = instance.numpy()
    valid = ~np.isnan(pts).any(axis=1)

    if not valid.any():
        return 0.0

    valid_scores = point_scores[valid]
    # Handle NaN scores
    valid_scores = valid_scores[~np.isnan(valid_scores)]

    if len(valid_scores) == 0:
        return 0.0

    return float(np.mean(valid_scores))


def filter_overlapping_instances(
    labels: sio.Labels,
    threshold: float = 0.8,
    method: Literal["iou", "oks"] = "iou",
) -> sio.Labels:
    """Filter overlapping instances using greedy non-maximum suppression.

    Removes duplicate/overlapping instances by applying greedy NMS based on
    either bounding box IOU or Object Keypoint Similarity (OKS). When two
    instances overlap above the threshold, the lower-scoring one is removed.

    This filter runs independently of tracking and can be used to clean up
    model outputs before saving or further processing.

    Args:
        labels: Labels object with predicted instances to filter.
        threshold: Similarity threshold for considering instances as overlapping.
            Instances with similarity > threshold are candidates for removal.
            Lower values are more aggressive (remove more).
            Typical values: 0.3 (aggressive) to 0.8 (permissive).
        method: Similarity metric to use for comparing instances.
            "iou": Bounding box intersection-over-union.
            "oks": Object Keypoint Similarity (pose-based).

    Returns:
        The input Labels object with overlapping instances removed.
        Modification is done in place, but the object is also returned
        for convenience.

    Example:
        >>> # Filter instances with >80% bounding box overlap
        >>> labels = filter_overlapping_instances(labels, threshold=0.8, method="iou")
        >>> # Filter using OKS similarity
        >>> labels = filter_overlapping_instances(labels, threshold=0.5, method="oks")

    Note:
        - Only affects frames with 2+ predicted instances
        - Uses instance.score for ranking; higher scores are preferred
        - For IOU: bounding boxes computed from non-NaN keypoints
        - For OKS: uses standard COCO OKS formula with bbox-derived scale
    """
    for lf in labels.labeled_frames:
        if len(lf.instances) <= 1:
            continue

        # Separate predicted instances (have scores) from other instances
        predicted = []
        other = []
        for inst in lf.instances:
            if isinstance(inst, sio.PredictedInstance):
                predicted.append(inst)
            else:
                other.append(inst)

        # Only filter predicted instances
        if len(predicted) <= 1:
            continue

        # Get scores
        scores = np.array([_instance_score(inst) for inst in predicted])

        # Apply greedy NMS with selected method
        if method == "iou":
            bboxes = np.array([_instance_bbox(inst) for inst in predicted])
            keep_indices = _nms_greedy_iou(bboxes, scores, threshold)
        elif method == "oks":
            points = [inst.numpy() for inst in predicted]
            keep_indices = _nms_greedy_oks(points, scores, threshold)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'iou' or 'oks'.")

        # Reconstruct instance list: kept predicted + other instances
        kept_predicted = [predicted[i] for i in keep_indices]
        lf.instances = kept_predicted + other

    return labels


def _instance_bbox(instance: sio.PredictedInstance) -> np.ndarray:
    """Compute axis-aligned bounding box from instance keypoints.

    Args:
        instance: Instance with keypoints.

    Returns:
        Bounding box as [xmin, ymin, xmax, ymax].
        Returns [0, 0, 0, 0] if no valid keypoints.
    """
    pts = instance.numpy()  # (n_nodes, 2)
    valid = ~np.isnan(pts).any(axis=1)

    if not valid.any():
        return np.array([0.0, 0.0, 0.0, 0.0])

    pts = pts[valid]
    return np.array(
        [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
    )


def _instance_score(instance: sio.PredictedInstance) -> float:
    """Get instance confidence score.

    Args:
        instance: Predicted instance.

    Returns:
        Instance score, or 1.0 if not available.
    """
    return getattr(instance, "score", 1.0)


def _nms_greedy_iou(
    bboxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> List[int]:
    """Apply greedy NMS using bounding box IOU.

    Args:
        bboxes: Bounding boxes of shape (N, 4) as [xmin, ymin, xmax, ymax].
        scores: Confidence scores of shape (N,).
        threshold: IOU threshold for suppression.

    Returns:
        List of indices to keep, in order of decreasing score.
    """
    if len(bboxes) == 0:
        return []

    # Sort by score descending
    order = scores.argsort()[::-1].tolist()

    keep = []
    while order:
        # Take highest scoring remaining instance
        i = order.pop(0)
        keep.append(i)

        if not order:
            break

        # Compute IOU with all remaining instances
        remaining_indices = np.array(order)
        similarities = _compute_iou_one_to_many(bboxes[i], bboxes[remaining_indices])

        # Keep only instances with similarity <= threshold
        mask = similarities <= threshold
        order = [order[j] for j in range(len(order)) if mask[j]]

    return keep


def _nms_greedy_oks(
    points_list: List[np.ndarray],
    scores: np.ndarray,
    threshold: float,
) -> List[int]:
    """Apply greedy NMS using Object Keypoint Similarity (OKS).

    Args:
        points_list: List of keypoint arrays, each of shape (n_nodes, 2).
        scores: Confidence scores of shape (N,).
        threshold: OKS threshold for suppression.

    Returns:
        List of indices to keep, in order of decreasing score.
    """
    if len(points_list) == 0:
        return []

    # Sort by score descending
    order = scores.argsort()[::-1].tolist()

    keep = []
    while order:
        # Take highest scoring remaining instance
        i = order.pop(0)
        keep.append(i)

        if not order:
            break

        # Compute OKS with all remaining instances
        similarities = np.array(
            [_compute_oks(points_list[i], points_list[j]) for j in order]
        )

        # Keep only instances with similarity <= threshold
        mask = similarities <= threshold
        order = [order[j] for j in range(len(order)) if mask[j]]

    return keep


def _compute_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IOU between one box and multiple boxes.

    Args:
        box: Single box of shape (4,) as [xmin, ymin, xmax, ymax].
        boxes: Multiple boxes of shape (N, 4).

    Returns:
        IOU values of shape (N,).
    """
    # Intersection coordinates
    inter_xmin = np.maximum(box[0], boxes[:, 0])
    inter_ymin = np.maximum(box[1], boxes[:, 1])
    inter_xmax = np.minimum(box[2], boxes[:, 2])
    inter_ymax = np.minimum(box[3], boxes[:, 3])

    # Intersection area (0 if no overlap)
    inter_w = np.maximum(0.0, inter_xmax - inter_xmin)
    inter_h = np.maximum(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    # Individual areas
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    # Union area
    union_area = area_a + area_b - inter_area

    # IOU (avoid division by zero)
    return np.where(union_area > 0, inter_area / union_area, 0.0)


def _compute_oks(
    points_a: np.ndarray,
    points_b: np.ndarray,
    kappa: float = 0.1,
) -> float:
    """Compute Object Keypoint Similarity (OKS) between two instances.

    Uses a simplified OKS formula where all keypoints have equal weight
    and scale is derived from the bounding box of the reference instance.

    Args:
        points_a: Keypoints of first instance, shape (n_nodes, 2).
        points_b: Keypoints of second instance, shape (n_nodes, 2).
        kappa: Per-keypoint constant controlling falloff. Default 0.1.

    Returns:
        OKS value in [0, 1]. Higher means more similar.
    """
    # Find valid keypoints (present in both instances)
    valid_a = ~np.isnan(points_a).any(axis=1)
    valid_b = ~np.isnan(points_b).any(axis=1)
    valid = valid_a & valid_b

    if not valid.any():
        return 0.0

    # Compute scale from bounding box area of instance A
    pts_a_valid = points_a[valid_a]
    if len(pts_a_valid) < 2:
        return 0.0

    bbox_w = pts_a_valid[:, 0].max() - pts_a_valid[:, 0].min()
    bbox_h = pts_a_valid[:, 1].max() - pts_a_valid[:, 1].min()
    scale_sq = bbox_w * bbox_h

    if scale_sq <= 0:
        return 0.0

    # Compute squared distances for valid keypoints
    d_sq = np.sum((points_a[valid] - points_b[valid]) ** 2, axis=1)

    # OKS formula: mean of exp(-d^2 / (2 * s^2 * k^2))
    oks_per_kpt = np.exp(-d_sq / (2 * scale_sq * kappa**2))

    return float(np.mean(oks_per_kpt))


def pose_oks_duplicate_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    keypoints: Optional[np.ndarray],
    keypoint_scores: Optional[np.ndarray],
    *,
    box_iou_thr: float = 0.60,
    pose_oks_thr: Optional[float] = 0.65,
    min_box_iou_for_pose_nms: float = 0.20,
    min_kpt_conf: float = 0.25,
    min_shared_kpts: int = 3,
    oks_sigma: float = 0.10,
) -> np.ndarray:
    """Greedy Box-IoU + Pose-OKS duplicate suppression for one frame.

    Sorts detections by descending score (stable mergesort) and suppresses any
    lower-scoring detection ``i`` against an already-kept detection ``k`` if:

    1. ``box_iou_thr > 0`` and ``IoU(box_i, box_k) > box_iou_thr``, OR
    2. ``0 < pose_oks_thr <= 1``, ``IoU(box_i, box_k) >= min_box_iou_for_pose_nms``,
       at least ``min_shared_kpts`` keypoints are finite with confidence
       ``>= min_kpt_conf`` in both ``i`` and ``k``, and the mean OKS
       ``mean(exp(-d^2 / (2 * oks_sigma^2))) >= pose_oks_thr`` where
       ``d = hypot(dx, dy) / min(sqrt(area_i), sqrt(area_k))``.

    Args:
        boxes: ``(N, 4)`` xyxy bounding boxes in image pixels.
        scores: ``(N,)`` detection/instance confidence scores.
        keypoints: Optional ``(N, K, 2)`` predicted keypoints in image pixels.
        keypoint_scores: Optional ``(N, K)`` per-keypoint peak confidences.
        box_iou_thr: Unconditional box-IoU suppression threshold. ``<= 0``
            disables unconditional box-IoU suppression.
        pose_oks_thr: Pose-OKS suppression threshold in ``(0, 1]``. ``None`` or
            ``<= 0`` disables the Pose-OKS criterion.
        min_box_iou_for_pose_nms: Minimum box IoU required to evaluate Pose-OKS.
        min_kpt_conf: Minimum per-keypoint confidence for a keypoint to count.
        min_shared_kpts: Minimum shared confident finite keypoints required.
        oks_sigma: OKS scale constant ``sigma`` (must be ``> 0``).

    Returns:
        1D ``int64`` array of kept indices (in descending score order).
    """
    if float(oks_sigma) <= 0.0:
        raise ValueError(f"oks_sigma must be > 0, got {oks_sigma!r}.")
    boxes_arr = np.asarray(boxes, dtype=np.float64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    n = len(boxes_arr)
    if n <= 1:
        return np.arange(n, dtype=np.int64)

    order = np.argsort(-scores_arr, kind="mergesort")
    x1, y1, x2, y2 = (
        boxes_arr[:, 0],
        boxes_arr[:, 1],
        boxes_arr[:, 2],
        boxes_arr[:, 3],
    )
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    scales = np.sqrt(np.maximum(areas, 1.0))

    use_pose = (
        pose_oks_thr is not None
        and 0.0 < float(pose_oks_thr) <= 1.0
        and keypoints is not None
        and keypoint_scores is not None
        and len(keypoints) == n
        and len(keypoint_scores) == n
    )
    kpts_arr = np.asarray(keypoints, dtype=np.float64) if use_pose else None
    pvals_arr = np.asarray(keypoint_scores, dtype=np.float64) if use_pose else None
    denom = 2.0 * (float(oks_sigma) ** 2)

    keep: List[int] = []
    for idx_raw in order:
        i = int(idx_raw)
        drop = False
        for k in keep:
            xx1 = max(float(x1[i]), float(x1[k]))
            yy1 = max(float(y1[i]), float(y1[k]))
            xx2 = min(float(x2[i]), float(x2[k]))
            yy2 = min(float(y2[i]), float(y2[k]))
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            iou = inter / max(float(areas[i] + areas[k] - inter), 1e-6)
            if float(box_iou_thr) > 0.0 and iou > float(box_iou_thr):
                drop = True
                break
            if use_pose and iou >= float(min_box_iou_for_pose_nms):
                assert kpts_arr is not None and pvals_arr is not None
                ok = (
                    (pvals_arr[i] >= float(min_kpt_conf))
                    & (pvals_arr[k] >= float(min_kpt_conf))
                    & np.isfinite(kpts_arr[i]).all(axis=-1)
                    & np.isfinite(kpts_arr[k]).all(axis=-1)
                )
                if int(ok.sum()) >= int(min_shared_kpts):
                    sc_ref = min(float(scales[i]), float(scales[k]))
                    d = (
                        np.hypot(
                            kpts_arr[i, ok, 0] - kpts_arr[k, ok, 0],
                            kpts_arr[i, ok, 1] - kpts_arr[k, ok, 1],
                        )
                        / sc_ref
                    )
                    if float(np.mean(np.exp(-(d**2) / denom))) >= float(pose_oks_thr):
                        drop = True
                        break
        if not drop:
            keep.append(i)
    return np.array(keep, dtype=np.int64)


# Per-instance (B, I, ...) fields on Outputs masked out when Pose-NMS drops a slot.
_INSTANCE_FLOAT_FIELDS = (
    "pred_keypoints",
    "pred_crop_keypoints",
    "pred_peak_values",
    "pred_probpose",
    "pred_probpose_eoks",
    "pred_chirality",
    "pred_centroids",
    "pred_centroid_values",
    "pred_bboxes",
    "pred_bbox_scores",
    "pred_bbox_keypoints",
    "pred_bbox_keypoint_vis",
    "pred_query_features",
    "instance_scores",
    "instance_bboxes",
    "instance_tracking_scores",
    "pred_class_vectors",
    "pred_class_probs",
    "pred_embeddings",
)
_INSTANCE_INT_FIELDS = ("pred_bbox_classes", "pred_class_inds")
_INSTANCE_BOOL_FIELDS = ("pred_point_visible",)


def _derive_instance_boxes_xyxy(
    kpts_frame: np.ndarray,
    pred_bboxes_frame: Optional[np.ndarray],
    inst_bboxes_frame: Optional[np.ndarray],
) -> np.ndarray:
    """Resolve ``(M, 4)`` xyxy boxes for active instances in one frame."""
    m = len(kpts_frame)
    out = np.zeros((m, 4), dtype=np.float64)
    for j in range(m):
        if pred_bboxes_frame is not None and np.isfinite(pred_bboxes_frame[j]).all():
            out[j] = pred_bboxes_frame[j]
            continue
        pts = kpts_frame[j]
        fin = np.isfinite(pts).all(axis=-1)
        if int(fin.sum()) >= 2:
            valid = pts[fin]
            out[j] = [
                valid[:, 0].min(),
                valid[:, 1].min(),
                valid[:, 0].max(),
                valid[:, 1].max(),
            ]
            continue
        if inst_bboxes_frame is not None and np.isfinite(inst_bboxes_frame[j]).all():
            corners = inst_bboxes_frame[j]  # (4, 2)
            out[j] = [
                corners[:, 0].min(),
                corners[:, 1].min(),
                corners[:, 0].max(),
                corners[:, 1].max(),
            ]
    return out


def _instance_fields_to_numpy(
    outputs: "Outputs", names: Tuple[str, ...]
) -> Dict[str, Optional[np.ndarray]]:
    """``Outputs`` fields as numpy arrays (``None`` if unset), in one copy.

    Fields on the same device are joined into one tensor per dtype there (in
    practice one, float32) and split again on the host, so the CPU waits for a GPU
    once rather than once per field. Values, shapes and dtypes are unchanged.
    """
    out: Dict[str, Optional[np.ndarray]] = dict.fromkeys(names)
    groups: Dict[Any, List[str]] = {}
    for name in names:
        t = getattr(outputs, name)
        if t is not None:
            groups.setdefault((t.device, t.dtype), []).append(name)
    for group in groups.values():
        tensors = [getattr(outputs, name).detach() for name in group]
        joined = torch.cat([t.reshape(-1) for t in tensors]).cpu()
        parts = joined.split([t.numel() for t in tensors])
        for name, t, part in zip(group, tensors, parts):
            out[name] = part.reshape(t.shape).numpy()
    return out


def apply_pose_oks_nms_to_outputs(
    outputs: "Outputs",
    cfg: "PostprocessConfig",
) -> "Outputs":
    """Apply optional Pose-OKS duplicate NMS to a top-down ``Outputs`` batch.

    Returns ``outputs`` unchanged when ``cfg.pose_nms_oks_threshold is None``,
    when ``outputs.pred_keypoints is None``, or when no instance is suppressed.
    Suppressed slots are masked to NaN (float fields), ``-1`` (class indices),
    ``False`` (``instance_valid``), or ``0`` (``crops``), preserving the
    ``(B, I, ...)`` slot contract.

    Args:
        outputs: Top-down inference ``Outputs`` container.
        cfg: :class:`~sleap_nn.inference.layers.configs.PostprocessConfig`.

    Returns:
        Filtered ``Outputs`` container.
    """
    if (
        cfg.pose_nms_oks_threshold is None
        or outputs.pred_keypoints is None
        or outputs.pred_keypoints.ndim < 4
        or outputs.pred_keypoints.shape[1] <= 1
    ):
        return outputs

    host = _instance_fields_to_numpy(
        outputs,
        (
            "pred_keypoints",
            "pred_peak_values",
            "pred_bboxes",
            "instance_bboxes",
            "pred_bbox_scores",
            "instance_scores",
        ),
    )
    kpts_all = host["pred_keypoints"]  # (B, I, N, 2)
    B, max_inst, n_nodes, _ = kpts_all.shape
    pvals_all = host["pred_peak_values"]
    if pvals_all is None:
        pvals_all = np.ones((B, max_inst, n_nodes), dtype=np.float32)
    pred_bboxes_all = host["pred_bboxes"]
    inst_bboxes_all = host["instance_bboxes"]
    bbox_scores_all = host["pred_bbox_scores"]
    inst_scores_all = host["instance_scores"]

    drop_mask_np = np.zeros((B, max_inst), dtype=bool)
    any_dropped = False

    for b in range(B):
        has_kpt = np.isfinite(kpts_all[b]).all(axis=-1).any(axis=-1)  # (I,)
        if pred_bboxes_all is not None:
            has_box = np.isfinite(pred_bboxes_all[b]).all(axis=-1)
            active = np.flatnonzero(has_kpt | has_box)
        else:
            active = np.flatnonzero(has_kpt)
        if len(active) <= 1:
            continue

        kpts_b = kpts_all[b, active]
        pvals_b = pvals_all[b, active]
        boxes_b = _derive_instance_boxes_xyxy(
            kpts_b,
            pred_bboxes_all[b, active] if pred_bboxes_all is not None else None,
            inst_bboxes_all[b, active] if inst_bboxes_all is not None else None,
        )

        scores_b = np.full((len(active),), np.nan, dtype=np.float64)
        if bbox_scores_all is not None:
            scores_b = np.where(
                np.isfinite(bbox_scores_all[b, active]),
                bbox_scores_all[b, active],
                scores_b,
            )
        if inst_scores_all is not None:
            scores_b = np.where(
                np.isfinite(scores_b), scores_b, inst_scores_all[b, active]
            )
        missing_score = ~np.isfinite(scores_b)
        if missing_score.any():
            for idx_m in np.flatnonzero(missing_score):
                pv = pvals_b[idx_m]
                fin_pv = pv[np.isfinite(pv)]
                scores_b[idx_m] = float(fin_pv.mean()) if len(fin_pv) else -1e9

        kept_local = pose_oks_duplicate_nms(
            boxes_b,
            scores_b,
            kpts_b,
            pvals_b,
            box_iou_thr=cfg.pose_nms_box_iou,
            pose_oks_thr=cfg.pose_nms_oks_threshold,
            min_box_iou_for_pose_nms=cfg.pose_nms_min_box_iou,
            min_kpt_conf=cfg.pose_nms_min_kpt_conf,
            min_shared_kpts=cfg.pose_nms_min_shared_kpts,
            oks_sigma=cfg.pose_nms_oks_sigma,
        )
        if len(kept_local) < len(active):
            kept_set = set(kept_local.tolist())
            for local_i, slot in enumerate(active.tolist()):
                if local_i not in kept_set:
                    drop_mask_np[b, slot] = True
                    any_dropped = True

    if not any_dropped:
        return outputs

    # One copy of the mask per device the fields are on (in practice one).
    drop_masks: Dict[torch.device, torch.Tensor] = {}
    updates: Dict[str, Any] = {}

    def _mask_tensor(t: torch.Tensor, fill_val: Any) -> torch.Tensor:
        if t.ndim < 2 or t.shape[0] != B or t.shape[1] != max_inst:
            return t
        if t.device not in drop_masks:
            drop_masks[t.device] = torch.from_numpy(drop_mask_np).to(t.device)
        dm = drop_masks[t.device].view(B, max_inst, *([1] * (t.ndim - 2)))
        return t.masked_fill(dm, fill_val)

    for fname in _INSTANCE_FLOAT_FIELDS:
        val = getattr(outputs, fname, None)
        if isinstance(val, torch.Tensor):
            updates[fname] = _mask_tensor(val, float("nan"))
    for fname in _INSTANCE_INT_FIELDS:
        val = getattr(outputs, fname, None)
        if isinstance(val, torch.Tensor):
            updates[fname] = _mask_tensor(val, -1)
    for fname in _INSTANCE_BOOL_FIELDS:
        val = getattr(outputs, fname, None)
        if isinstance(val, torch.Tensor):
            updates[fname] = _mask_tensor(val, False)
    if isinstance(outputs.instance_valid, torch.Tensor):
        updates["instance_valid"] = _mask_tensor(outputs.instance_valid, False)
    if isinstance(outputs.crops, torch.Tensor):
        updates["crops"] = _mask_tensor(outputs.crops, 0)

    return attrs.evolve(outputs, **updates)
