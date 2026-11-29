"""Dataset analysis utilities for config generation.

This module provides tools for extracting statistics from SLP files
to inform automatic configuration of training parameters.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sleap_io as sio

from sleap_nn.data.instance_cropping import find_max_instance_bbox_size
from sleap_nn.data.providers import clear_legacy_hidden_points, get_max_height_width


class ViewType(Enum):
    """Camera view orientation for augmentation defaults."""

    SIDE = "side"
    TOP = "top"
    UNKNOWN = "unknown"


@dataclass
class DatasetStats:
    """Statistics extracted from an SLP file for auto-configuration.

    Attributes:
        slp_path: Path to the source SLP file.
        num_labeled_frames: Number of frames with user labels.
        num_videos: Number of video sources.
        max_height: Maximum image height across videos.
        max_width: Maximum image width across videos.
        num_channels: Number of image channels (1=grayscale, 3=RGB).
        max_instances_per_frame: Maximum instances in any single frame.
        avg_instances_per_frame: Average instances per frame.
        max_bbox_size: Maximum bounding box dimension of any instance
            (``max(width, height)`` per instance).
        avg_bbox_size: Average bounding box size, defined as
            ``mean(max(width, height))`` across instances.
        avg_bbox_diagonal: Average bounding box diagonal
            (``mean(sqrt(width**2 + height**2))``). Matches the web app's
            ``slpData.avgAnimalSize`` and is used for default ``max_stride``
            bucket recommendations.
        num_nodes: Number of skeleton nodes.
        num_edges: Number of skeleton edges.
        node_names: List of node names.
        edges: List of edge tuples (source_name, dest_name).
        has_tracks: Whether track annotations exist.
        num_tracks: Number of unique tracks.
        estimated_total_bytes: Estimated memory for all images.
        overlap_frequency: Fraction of frames with overlapping instances (IoU > 0.2).
        node_visibility: Dict mapping node names to visibility percentage (0-100).
        small_bbox_size: 5th percentile of ``sqrt(width * height)`` over instance
            boxes: the size of a small animal, used by the ``bbox_detr`` token
            rule (``recommend_detr_resolution``).
        median_bbox_size: Median of ``sqrt(width * height)`` over instance boxes.
        touch_frequency: Fraction of frames where two instances' boxes intersect
            (IoU > 0): animals touching or overlapping.
    """

    slp_path: str
    num_labeled_frames: int
    num_videos: int
    max_height: int
    max_width: int
    num_channels: int
    max_instances_per_frame: int
    avg_instances_per_frame: float
    max_bbox_size: float
    avg_bbox_size: float
    avg_bbox_diagonal: float
    num_nodes: int
    num_edges: int
    node_names: List[str]
    edges: List[Tuple[str, str]]
    has_tracks: bool
    num_tracks: int
    estimated_total_bytes: int
    total_instances: int = 0
    overlap_frequency: float = 0.0
    node_visibility: Optional[Dict[str, float]] = None
    small_bbox_size: float = 0.0
    median_bbox_size: float = 0.0
    touch_frequency: float = 0.0

    @property
    def frame_area(self) -> int:
        """Total pixel area of a frame."""
        return self.max_height * self.max_width

    @property
    def animal_to_frame_ratio(self) -> float:
        """Ratio of average animal size to frame dimension (linear, not area).

        This gives a more intuitive percentage - e.g., if an animal bbox is 100px
        and the frame is 1000px, the ratio is 10% (not 1% which area would give).
        """
        if self.max_dimension == 0:
            return 0
        return self.avg_bbox_size / self.max_dimension

    @property
    def is_single_instance(self) -> bool:
        """Whether dataset has only single animals per frame."""
        return self.max_instances_per_frame == 1

    @property
    def is_multi_instance(self) -> bool:
        """Whether dataset has multiple animals per frame."""
        return self.max_instances_per_frame > 1

    @property
    def has_identity(self) -> bool:
        """Whether identity tracking is available."""
        return self.has_tracks and self.num_tracks > 1

    @property
    def is_grayscale(self) -> bool:
        """Whether images are grayscale."""
        return self.num_channels == 1

    @property
    def is_rgb(self) -> bool:
        """Whether images are RGB."""
        return self.num_channels == 3

    @property
    def max_dimension(self) -> int:
        """Maximum image dimension."""
        return max(self.max_height, self.max_width)

    def __str__(self) -> str:
        """Return human-readable summary."""
        lines = [
            f"Dataset: {Path(self.slp_path).name}",
            f"  Labeled frames: {self.num_labeled_frames}",
            f"  Videos: {self.num_videos}",
            f"  Image size: {self.max_width}x{self.max_height} "
            f"({'grayscale' if self.is_grayscale else 'RGB'})",
            f"  Max instances/frame: {self.max_instances_per_frame}",
            f"  Avg instances/frame: {self.avg_instances_per_frame:.1f}",
            f"  Max bbox size: {self.max_bbox_size:.1f}px",
            f"  Avg bbox size: {self.avg_bbox_size:.1f}px",
            f"  Animal size: ~{self.animal_to_frame_ratio * 100:.1f}% of frame",
            f"  Overlap frequency: {self.overlap_frequency * 100:.1f}%",
            f"  Touching frames: {self.touch_frequency * 100:.1f}%",
            f"  Skeleton: {self.num_nodes} nodes, {self.num_edges} edges",
            f"  Tracks: {self.num_tracks if self.has_tracks else 'none'}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return repr string."""
        return (
            f"DatasetStats("
            f"frames={self.num_labeled_frames}, "
            f"size={self.max_width}x{self.max_height}, "
            f"instances={self.max_instances_per_frame}, "
            f"nodes={self.num_nodes})"
        )


def _frame_instances(lf: sio.LabeledFrame, user_instances_only: bool) -> list:
    """Return non-empty instances on ``lf`` filtered by ``user_instances_only``."""
    instances = lf.user_instances if user_instances_only else lf.instances
    return [inst for inst in instances if not inst.is_empty]


def _detect_channels(labels: sio.Labels, user_instances_only: bool = True) -> int:
    """Detect number of image channels from labels.

    Args:
        labels: sleap_io Labels object.
        user_instances_only: If True, prefer videos and frames from user-labeled
            frames first when inspecting channels.

    Returns:
        Number of channels (1 for grayscale, 3 for RGB).
    """
    frames = (
        labels.user_labeled_frames if user_instances_only else labels.labeled_frames
    )
    if not frames:
        frames = labels.labeled_frames

    # Prefer videos referenced by relevant frames, then fall back to all videos.
    ordered_videos = []
    seen_ids = set()
    for lf in frames:
        if lf.video is not None and id(lf.video) not in seen_ids:
            seen_ids.add(id(lf.video))
            ordered_videos.append(lf.video)
    for video in labels.videos:
        if id(video) not in seen_ids:
            seen_ids.add(id(video))
            ordered_videos.append(video)

    # Check video properties first
    for video in ordered_videos:
        try:
            shape = video.shape
            if shape is not None and len(shape) >= 4:
                return int(shape[3])
            if video.grayscale is not None:
                return 1 if video.grayscale else 3
        except Exception:
            continue

    # Try to read a frame to detect channels
    for frame in frames:
        try:
            img = frame.image
            if img is not None:
                if img.ndim == 2:
                    return 1
                elif img.ndim == 3:
                    return int(img.shape[2])
        except Exception:
            continue

    # Default to grayscale
    return 1


def _compute_bbox_stats(
    labels: sio.Labels, user_instances_only: bool = True
) -> Tuple[float, float, float]:
    """Compute bbox size statistics across all instances.

    Args:
        labels: sleap_io Labels object.
        user_instances_only: If True, only consider user-labeled instances.

    Returns:
        Tuple of (avg_bbox_size, min_bbox_size, avg_bbox_diagonal).
        ``avg_bbox_size`` is ``mean(max(width, height))``;
        ``avg_bbox_diagonal`` is ``mean(sqrt(width**2 + height**2))`` and
        matches the web app's ``avgAnimalSize``.
    """
    bbox_sizes = []
    bbox_diagonals = []

    for lf in labels.labeled_frames:
        for instance in _frame_instances(lf, user_instances_only):
            pts = instance.numpy()
            valid_pts = pts[~np.isnan(pts).any(axis=1)]

            if len(valid_pts) < 2:
                continue

            min_pt = valid_pts.min(axis=0)
            max_pt = valid_pts.max(axis=0)
            width = float(max_pt[0] - min_pt[0])
            height = float(max_pt[1] - min_pt[1])
            bbox_size = max(width, height)

            if bbox_size > 0:
                bbox_sizes.append(bbox_size)
                bbox_diagonals.append(float(np.sqrt(width**2 + height**2)))

    if not bbox_sizes:
        return 100.0, 50.0, 130.0  # Default values

    return (
        float(np.mean(bbox_sizes)),
        float(np.min(bbox_sizes)),
        float(np.mean(bbox_diagonals)),
    )


def _compute_box_size_percentiles(
    labels: sio.Labels, user_instances_only: bool = True
) -> Tuple[float, float]:
    """5th percentile and median of ``sqrt(width * height)`` over instance boxes.

    The geometric-mean side does not depend on the animal's orientation as much
    as ``max(width, height)`` does (an elongated animal along a diagonal vs an axis).

    Args:
        labels: sleap_io Labels object.
        user_instances_only: If True, only consider user-labeled instances.

    Returns:
        ``(p5, median)`` in pixels, or ``(0.0, 0.0)`` without boxes.
    """
    sizes = []
    for lf in labels.labeled_frames:
        for inst in _frame_instances(lf, user_instances_only):
            bbox = _get_instance_bbox(inst)
            if bbox is not None:
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if w > 0 or h > 0:
                    sizes.append(float(np.sqrt(max(w, 1.0) * max(h, 1.0))))
    if not sizes:
        return 0.0, 0.0
    return float(np.percentile(sizes, 5)), float(np.median(sizes))


def _compute_avg_instances(
    labels: sio.Labels, user_instances_only: bool = True
) -> float:
    """Compute average instances per frame.

    Args:
        labels: sleap_io Labels object.
        user_instances_only: If True, only count user-labeled instances.

    Returns:
        Average number of instances per frame.
    """
    if not labels.labeled_frames:
        return 0.0

    counts = []
    for lf in labels.labeled_frames:
        non_empty = _frame_instances(lf, user_instances_only)
        if non_empty:
            counts.append(len(non_empty))

    return float(np.mean(counts)) if counts else 0.0


def _compute_bbox_iou(
    bbox1: Tuple[float, float, float, float], bbox2: Tuple[float, float, float, float]
) -> float:
    """Compute IoU between two bounding boxes.

    Args:
        bbox1: (x_min, y_min, x_max, y_max) for first box.
        bbox2: (x_min, y_min, x_max, y_max) for second box.

    Returns:
        Intersection over Union value (0-1).
    """
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2

    # Compute intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0

    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)

    # Compute union
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def _get_instance_bbox(instance) -> Optional[Tuple[float, float, float, float]]:
    """Get bounding box for an instance.

    Args:
        instance: sleap_io Instance object.

    Returns:
        (x_min, y_min, x_max, y_max) or None if no valid points.
    """
    if instance.is_empty:
        return None

    pts = instance.numpy()
    valid_pts = pts[~np.isnan(pts).any(axis=1)]

    if len(valid_pts) < 2:
        return None

    x_min, y_min = valid_pts.min(axis=0)
    x_max, y_max = valid_pts.max(axis=0)

    return (float(x_min), float(y_min), float(x_max), float(y_max))


def _compute_node_visibility(
    labels: sio.Labels,
    node_names: List[str],
    user_instances_only: bool = True,
) -> Dict[str, float]:
    """Compute visibility percentage for each skeleton node.

    Args:
        labels: sleap_io Labels object.
        node_names: List of node names from skeleton.
        user_instances_only: If True, only consider user-labeled instances.

    Returns:
        Dict mapping node names to visibility percentage (0-100).
    """
    if not node_names:
        return {}

    visibility_counts = {name: {"visible": 0, "total": 0} for name in node_names}

    for lf in labels.labeled_frames:
        for inst in _frame_instances(lf, user_instances_only):
            pts = inst.numpy()  # Shape: (num_nodes, 2)
            for i, name in enumerate(node_names):
                if i >= len(pts):
                    continue
                visibility_counts[name]["total"] += 1
                # Check if point is not NaN
                if not np.isnan(pts[i]).any():
                    visibility_counts[name]["visible"] += 1

    # Convert to percentages
    result = {}
    for name in node_names:
        counts = visibility_counts[name]
        if counts["total"] > 0:
            result[name] = (counts["visible"] / counts["total"]) * 100
        else:
            result[name] = 0.0

    return result


def _compute_overlap_frequency(
    labels: sio.Labels,
    user_instances_only: bool = True,
    iou_threshold: float = 0.2,
) -> float:
    """Compute fraction of frames with overlapping instances.

    Args:
        labels: sleap_io Labels object.
        user_instances_only: If True, only consider user-labeled instances.
        iou_threshold: IoU threshold to consider instances overlapping.

    Returns:
        Fraction of frames with at least one pair of overlapping instances.
    """
    if not labels.labeled_frames:
        return 0.0

    overlap_count = 0
    frame_count = 0

    for lf in labels.labeled_frames:
        instances = _frame_instances(lf, user_instances_only)
        if not instances:
            continue
        frame_count += 1
        # Get bboxes for all non-empty instances
        bboxes = []
        for inst in instances:
            bbox = _get_instance_bbox(inst)
            if bbox is not None:
                bboxes.append(bbox)

        # Check for overlaps between any pair
        has_overlap = False
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                iou = _compute_bbox_iou(bboxes[i], bboxes[j])
                if iou >= iou_threshold:
                    has_overlap = True
                    break
            if has_overlap:
                break

        if has_overlap:
            overlap_count += 1

    return overlap_count / frame_count if frame_count > 0 else 0.0


def analyze_slp(
    path: str,
    *,
    user_instances_only: bool = True,
) -> DatasetStats:
    """Analyze an SLP file and extract statistics for auto-configuration.

    Args:
        path: Path to the .slp file.
        user_instances_only: If True, only analyze user-labeled instances.

    Returns:
        DatasetStats object with extracted statistics.

    Example:
        >>> stats = analyze_slp("labels.slp")
        >>> print(f"Max instances: {stats.max_instances_per_frame}")
        >>> print(f"Image size: {stats.max_width}x{stats.max_height}")
    """
    path = str(Path(path).resolve())
    labels = sio.load_slp(path)
    # Old-layout files store stale coordinates on hidden points; clear them
    # before computing bbox sizes or instance stats, matching training and eval.
    clear_legacy_hidden_points(labels)

    # Basic counts
    num_labeled_frames = (
        len(labels.user_labeled_frames)
        if user_instances_only
        else len(labels.labeled_frames)
    )
    num_videos = len(labels.videos)

    # Image dimensions
    max_height, max_width = get_max_height_width(labels)
    num_channels = _detect_channels(labels, user_instances_only=user_instances_only)

    # Instance statistics
    frame_counts = [
        len(_frame_instances(lf, user_instances_only)) for lf in labels.labeled_frames
    ]
    max_instances = max(frame_counts, default=0)
    total_instances = sum(frame_counts)

    # Get bbox statistics
    try:
        max_bbox = find_max_instance_bbox_size(
            labels, user_instances_only=user_instances_only
        )
        if max_bbox <= 0.0:
            max_bbox = 100.0  # Default fallback
    except Exception:
        max_bbox = 100.0  # Default fallback

    avg_bbox, min_bbox, avg_bbox_diag = _compute_bbox_stats(labels, user_instances_only)
    avg_instances = _compute_avg_instances(labels, user_instances_only)

    # Compute overlap frequency (only for multi-instance datasets)
    if max_instances > 1:
        overlap_freq = _compute_overlap_frequency(labels, user_instances_only)
        # Touching: any intersection at all (IoU > 0).
        touch_freq = _compute_overlap_frequency(
            labels, user_instances_only, iou_threshold=1e-9
        )
    else:
        overlap_freq = 0.0
        touch_freq = 0.0
    small_box, median_box = _compute_box_size_percentiles(labels, user_instances_only)

    # Skeleton info
    skeleton = labels.skeletons[0] if labels.skeletons else None
    node_names = [n.name for n in skeleton.nodes] if skeleton else []
    edges = (
        [(e.source.name, e.destination.name) for e in skeleton.edges]
        if skeleton
        else []
    )

    # Compute node visibility percentages
    node_visibility = _compute_node_visibility(labels, node_names, user_instances_only)

    # Track info (restricted to user instances when user_instances_only=True)
    if user_instances_only:
        user_tracks = {
            inst.track
            for lf in labels.labeled_frames
            for inst in _frame_instances(lf, True)
            if inst.track is not None
        }
        num_tracks = len(user_tracks)
    else:
        num_tracks = len(labels.tracks)
    has_tracks = num_tracks > 0

    # Estimate total bytes for caching
    bytes_per_frame = max_height * max_width * num_channels
    estimated_total_bytes = bytes_per_frame * num_labeled_frames

    return DatasetStats(
        slp_path=path,
        num_labeled_frames=num_labeled_frames,
        num_videos=num_videos,
        max_height=max_height,
        max_width=max_width,
        num_channels=num_channels,
        max_instances_per_frame=max_instances,
        avg_instances_per_frame=avg_instances,
        max_bbox_size=max_bbox,
        avg_bbox_size=avg_bbox,
        avg_bbox_diagonal=avg_bbox_diag,
        num_nodes=len(node_names),
        num_edges=len(edges),
        node_names=node_names,
        edges=edges,
        has_tracks=has_tracks,
        num_tracks=num_tracks,
        estimated_total_bytes=estimated_total_bytes,
        total_instances=total_instances,
        overlap_frequency=overlap_freq,
        node_visibility=node_visibility,
        small_bbox_size=small_box,
        median_bbox_size=median_box,
        touch_frequency=touch_freq,
    )
