"""Dataset preview of a trained model, cached next to its checkpoints.

Training writes up to three small files into the model folder (switch:
``trainer_config.save_preview``), so that a page about the model can show one frame
of its data with the ground truth and the model's predictions drawn over it:

- ``preview.jpg``: the frame, downsized to at most :data:`MAX_SIDE` pixels.
- ``preview.gt.json`` / ``preview.pred.json``: the ground truth / the predictions on
  that frame, in pixels of ``preview.jpg``::

    {"version": 1, "image": {"width": w, "height": h},
     "skeleton": {"nodes": [...], "edges": [[i, j], ...]},
     "instances": [{"points": [[x, y] | null, ...], "point_scores": [...],
                    "score": s, "bbox": [x1, y1, x2, y2], "label": "..."}]}

  Every field of an instance is optional. The limits below are the ones a server
  checks the files against (sleap-share's ``MODEL_PREVIEW_LIMITS``).
"""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import attrs
import cv2
import numpy as np
import sleap_io as sio
from omegaconf import DictConfig, OmegaConf

from sleap_nn.config.model_config import BBOX_MODEL_TYPES
from sleap_nn.data.bboxes import (
    bbox_category_name,
    bbox_head_categories,
    frame_bbox_arrays,
)
from sleap_nn.data.instance_centroids import (
    anchor_part_names,
    centroid_method_from_config,
)
from sleap_nn.data.providers import located_points
from sleap_nn.data.utils import embedding_detections
from sleap_nn.evaluation import compute_gt_centroids, match_labels_videos

IMAGE_NAME = "preview.jpg"
GT_NAME = "preview.gt.json"
PRED_NAME = "preview.pred.json"

MAX_SIDE = 1024
MAX_IMAGE_BYTES = 1024 * 1024
MAX_JSON_BYTES = 512 * 1024
MAX_INSTANCES = 500
MAX_NODES = 512
MAX_NAME_CHARS = 256

# Post-training eval keeps detector boxes down to a score of 0.05 (for the PR curve);
# the preview shows the ones a prediction at the usual threshold would.
MIN_BOX_SCORE = 0.2

_INSTANCE_SEG_TYPES = ("bottomup_segmentation", "centered_instance_segmentation")
# No per-instance detections to draw.
_NO_PREDICTIONS_TYPES = ("semantic_segmentation", "embedding")


@attrs.define
class Preview:
    """The chosen frame and how it maps to the preview image.

    Attributes:
        split: ``"val"`` or ``"train"``.
        labels: The labels file of the split the frame is in.
        index: The index of ``labels`` in the split.
        frame: The frame.
        size: ``(width, height)`` of the preview image.
        scale: ``(x, y)`` factors from frame pixels to preview pixels.
    """

    split: str
    labels: sio.Labels
    index: int
    frame: sio.LabeledFrame
    size: Tuple[int, int] = (0, 0)
    scale: Tuple[float, float] = (1.0, 1.0)


def _gt_objects_fn(
    config: DictConfig, model_type: str
) -> Callable[[sio.LabeledFrame], List[Any]]:
    """A function listing a frame's ground-truth objects for this model type."""
    user_only = OmegaConf.select(config, "data_config.user_instances_only")
    user_only = True if user_only is None else user_only

    def poses(lf):
        instances = lf.user_instances if user_only else lf.instances
        return [inst for inst in instances if not inst.is_empty]

    def masks(lf):
        return [m for m in lf.masks if not m.is_predicted and not m.is_empty]

    if model_type in BBOX_MODEL_TYPES:
        categories = bbox_head_categories(model_type, config.model_config.head_configs)
        ignore = OmegaConf.select(config, "data_config.ignore_box_category")

        def boxes(lf):
            xyxy, classes = frame_bbox_arrays(lf, categories, ignore_category=ignore)
            return [
                {"bbox": box, "label": categories[cls]}
                for box, cls in zip(xyxy, classes)
                if cls >= 0  # not an ignore box
            ]

        return boxes
    if model_type in _INSTANCE_SEG_TYPES or model_type == "semantic_segmentation":
        return masks
    if model_type == "embedding":

        def detections(lf):
            instances, seg_masks = embedding_detections(lf, user_only)
            return [d for d in [*instances, *seg_masks] if not d.is_empty]

        return detections
    if model_type == "centroid":
        source = OmegaConf.select(
            config, "model_config.head_configs.centroid.confmaps.centroid_source"
        )

        def centroids(lf):
            user = []
            if source in (None, "user"):
                user = [c for c in lf.centroids if not c.is_predicted]
            return user or ([] if source == "user" else poses(lf))

        return centroids
    return poses


def choose_frame(
    train_labels: List[sio.Labels],
    val_labels: List[sio.Labels],
    config: DictConfig,
    model_type: str,
) -> Optional[Preview]:
    """The frame with the most labeled instances, the first one on ties.

    From the validation split; from the training split when validation has no labeled
    frame. ``None`` when neither has.
    """
    objects = _gt_objects_fn(config, model_type)
    for split, label_list in (("val", val_labels), ("train", train_labels)):
        best, most = None, 0
        for index, labels in enumerate(label_list or []):
            for lf in labels:
                n = len(objects(lf))
                if n > most:
                    best, most = Preview(split, labels, index, lf), n
        if best is not None:
            return best
    return None


def _read_image(lf: sio.LabeledFrame) -> np.ndarray:
    """The frame's image, read through its own video reader.

    Training pickles or forks the labels into its data loader workers, so their
    readers are left as they are.
    """
    video = deepcopy(lf.video)
    video.open_backend = True
    try:
        return np.asarray(video[lf.frame_idx])
    finally:
        video.close()


def _encode_jpeg(image: np.ndarray) -> Tuple[bytes, Tuple[int, int]]:
    """JPEG bytes of an ``(H, W[, C])`` image, downsized, and its ``(width, height)``."""
    if image.ndim == 2:
        image = image[..., None]
    if image.dtype != np.uint8:
        image = np.nan_to_num(image.astype("float32"))
        top = float(image.max())
        if top > 0:  # uint16, or floats in [0, 1]: stretch to the full range
            image = image * (255.0 / top)
        image = image.clip(0, 255).astype("uint8")
    if image.shape[-1] >= 3:
        image = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2BGR)
    else:
        image = np.ascontiguousarray(image[..., 0])

    height, width = image.shape[:2]
    ratio = min(1.0, MAX_SIDE / max(height, width))
    if ratio < 1:
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    for quality in (85, 70, 50, 30):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("the frame could not be encoded as a JPEG")
        if len(data) <= MAX_IMAGE_BYTES:
            break
    return data.tobytes(), (image.shape[1], image.shape[0])


def _number(value: Any, digits: int) -> Optional[float]:
    """``value`` rounded, or ``None`` when it is missing, NaN or infinite."""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def _instance_centroid(inst: sio.Instance, head_config: Any) -> np.ndarray:
    """The centroid a centroid model is trained to predict for ``inst``, ``(1, 2)``."""
    points = located_points(inst)
    method, fallback = centroid_method_from_config(head_config)
    anchor_ind = None
    if method == "anchor":
        names = inst.skeleton.node_names
        for name in anchor_part_names(OmegaConf.select(head_config, "anchor_part")):
            if name in names and np.isfinite(points[names.index(name)]).all():
                anchor_ind = names.index(name)
                break
        else:
            method, fallback = fallback or "center_of_mass", None
    return compute_gt_centroids(points, anchor_ind, method, fallback).reshape(1, 2)


def _entry(obj: Any, predicted: bool, centroid_head: Any = None) -> Dict[str, Any]:
    """One detection in frame pixels: ``points`` (+ ``nodes``) and/or ``bbox``, etc."""
    if isinstance(obj, dict):
        return obj
    track = getattr(obj, "track", None)
    entry = {"label": getattr(track, "name", None)}
    if predicted:
        entry["score"] = obj.score
    if isinstance(obj, sio.Instance):
        if centroid_head is not None and not predicted:
            entry["points"] = _instance_centroid(obj, centroid_head)
            entry["skeleton"] = sio.get_centroid_skeleton()
        else:
            entry["points"] = obj.numpy() if predicted else located_points(obj)
            entry["skeleton"] = obj.skeleton
            if predicted:
                entry["point_scores"] = obj.points["score"]
    elif isinstance(obj, sio.SegmentationMask):
        x, y, width, height = obj.bbox
        entry["bbox"] = (x, y, x + width, y + height)
        category = getattr(obj, "category", None)
        entry["label"] = entry["label"] or getattr(category, "name", None)
    else:  # sio.Centroid
        entry["points"] = np.array([[obj.x, obj.y]], dtype="float64")
        entry["skeleton"] = sio.get_centroid_skeleton()
    return entry


def _document(entries: List[Dict[str, Any]], preview: Preview) -> bytes:
    """The JSON file of ``entries`` (see :func:`_entry`), within the limits."""
    sx, sy = preview.scale
    skeleton = next((e["skeleton"] for e in entries if "skeleton" in e), None)
    doc = {
        "version": 1,
        "image": {"width": preview.size[0], "height": preview.size[1]},
    }
    nodes = []
    if skeleton is not None:
        nodes = list(skeleton.node_names)
        if len(nodes) > MAX_NODES:
            raise ValueError(f"the skeleton has more than {MAX_NODES} nodes")
        doc["skeleton"] = {
            "nodes": [str(n)[:MAX_NAME_CHARS] for n in nodes],
            "edges": [[int(i), int(j)] for i, j in skeleton.edge_inds],
        }

    instances = []
    for entry in entries[:MAX_INSTANCES]:
        out = {}
        if "points" in entry:
            # Matched by node name: files may mix skeletons.
            own = {n: i for i, n in enumerate(entry["skeleton"].node_names)}
            points, scores = [], []
            for name in nodes:
                x = y = score = None
                if name in own:
                    x = _number(entry["points"][own[name]][0] * sx, 2)
                    y = _number(entry["points"][own[name]][1] * sy, 2)
                found = x is not None and y is not None
                if found and "point_scores" in entry:
                    score = _number(entry["point_scores"][own[name]], 4)
                points.append([x, y] if found else None)
                scores.append(score)
            out["points"] = points
            if "point_scores" in entry:
                out["point_scores"] = scores
        if "bbox" in entry:
            x1, y1, x2, y2 = entry["bbox"]
            box = [_number(v, 2) for v in (x1 * sx, y1 * sy, x2 * sx, y2 * sy)]
            if None not in box:
                out["bbox"] = box
        score = _number(entry.get("score"), 4)
        if score is not None:
            out["score"] = score
        if entry.get("label"):
            out["label"] = str(entry["label"])[:MAX_NAME_CHARS]
        instances.append(out)

    while True:
        doc["instances"] = instances
        data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
        if len(data) <= MAX_JSON_BYTES:
            return data
        instances = instances[: len(instances) // 2]


def write_preview(
    train_labels: List[sio.Labels],
    val_labels: List[sio.Labels],
    folder: Path,
    config: DictConfig,
    model_type: str,
) -> Optional[Preview]:
    """Write ``preview.jpg`` and ``preview.gt.json`` into ``folder``.

    Args:
        train_labels: The labels of the training split.
        val_labels: The labels of the validation split.
        folder: The model folder. Preview files already in it are removed.
        config: The training config.
        model_type: The model type, e.g. ``"centered_instance"``.

    Returns:
        The frame shown, for :func:`write_preview_predictions`, or ``None`` (and
        nothing is written) when no frame has a label.
    """
    folder = Path(folder)
    for name in (IMAGE_NAME, GT_NAME, PRED_NAME):
        (folder / name).unlink(missing_ok=True)
    preview = choose_frame(train_labels, val_labels, config, model_type)
    if preview is None:
        return None

    image = _read_image(preview.frame)
    data, preview.size = _encode_jpeg(image)
    preview.scale = (
        preview.size[0] / image.shape[1],
        preview.size[1] / image.shape[0],
    )
    (folder / IMAGE_NAME).write_bytes(data)

    # A whole-frame mask has no per-instance shape to draw.
    if model_type != "semantic_segmentation":
        centroid_head = (
            config.model_config.head_configs.centroid.confmaps
            if model_type == "centroid"
            else None
        )
        entries = [
            _entry(obj, predicted=False, centroid_head=centroid_head)
            for obj in _gt_objects_fn(config, model_type)(preview.frame)
        ]
        (folder / GT_NAME).write_bytes(_document(entries, preview))
    return preview


def _predicted_frame(
    preview: Preview, labels: sio.Labels
) -> Optional[sio.LabeledFrame]:
    """The frame of the predicted ``labels`` that shows the preview's frame."""
    gt_videos = list(preview.labels.videos)
    if len(gt_videos) == len(labels.videos):  # `predict` keeps the order
        video = labels.videos[gt_videos.index(preview.frame.video)]
    else:
        matches = match_labels_videos(preview.labels, labels).video_map
        video = next((p for p, g in matches.items() if g is preview.frame.video), None)
    if video is None:
        return None
    frames = labels.find(video, int(preview.frame.frame_idx))
    return frames[0] if frames else None


def write_preview_predictions(preview: Preview, folder: Path, model_type: str) -> bool:
    """Write ``preview.pred.json`` from the post-training predictions in ``folder``.

    Those are the ``labels_pr.<split>.<index>.slp`` files of post-training evaluation;
    nothing is written when the split was not predicted, or for a model type without
    per-instance predictions.

    Args:
        preview: The frame shown, from :func:`write_preview`.
        folder: The model folder.
        model_type: The model type.

    Returns:
        Whether the file was written.
    """
    folder = Path(folder)
    path = folder / f"labels_pr.{preview.split}.{preview.index}.slp"
    if model_type in _NO_PREDICTIONS_TYPES or not path.exists():
        return False
    lf = _predicted_frame(preview, sio.load_slp(path.as_posix(), open_videos=False))
    if lf is None:
        return False

    if model_type in BBOX_MODEL_TYPES:
        entries = [
            {"bbox": b.bounds, "score": b.score, "label": bbox_category_name(b)}
            for b in lf.bboxes
            if b.is_predicted and b.score >= MIN_BOX_SCORE
        ]
    else:
        if model_type in _INSTANCE_SEG_TYPES:
            objects = [m for m in lf.masks if m.is_predicted and not m.is_empty]
        else:
            objects = [i for i in lf.predicted_instances if not i.is_empty]
        entries = [_entry(obj, predicted=True) for obj in objects]
    entries.sort(key=lambda e: -(_number(e["score"], 6) or 0.0))
    (folder / PRED_NAME).write_bytes(_document(entries, preview))
    return True
