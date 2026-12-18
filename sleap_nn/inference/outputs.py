"""``Outputs`` — the structured container produced by every ``InferenceLayer``.

Single source of truth for what an inference call yields, how to manipulate
its tensors (device, dtype, autograd), and how to reduce it to a slimmer
form for cross-process transport.

Design constraints baked into the class:

* ``slots=True`` halves per-instance memory; long videos can produce
  millions of these.
* ``eq=False`` skips ``__eq__`` machinery; we never compare two ``Outputs``
  for equality and skipping it speeds up construction.
* Custom ``__repr__`` prints field shapes, not tensor contents — a fat
  ``Outputs`` would otherwise dump megabytes into stack traces.
* ``slim()`` is a hard contract: the returned object MUST be pickleable.
  This guarantees multi-process post-processing and the streaming writer
  can ship ``Outputs`` between processes without surprises. Enforced by
  tests.
* No live references: every field is a value (tensor, ndarray, ints, the
  ``PreprocInfo`` struct). No ``InferenceLayer`` / ``Backend`` /
  ``LightningModule`` / file handle / generator. Enforced by tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import attrs
import numpy as np
import torch

from sleap_nn.inference.preprocess_info import PreprocInfo

if TYPE_CHECKING:
    import sleap_io as sio

# Heavy intermediate tensors that ``slim()`` drops — heavy as in
# ``(B, N, H, W)`` confmaps that can be hundreds of MB per frame.
_HEAVY_FIELDS: Tuple[str, ...] = (
    "original_image",
    "processed_image",
    "crops",
    "pred_confmaps",
    "pred_pafs",
    "pred_class_maps",
    "pred_paf_graph",
)


def shared_bbox_categories(
    categories: Optional[List[Union[str, "sio.Category"]]],
) -> Optional[List["sio.Category"]]:
    """One ``sio.Category`` per class of a detector, in class order.

    A box given its category as a string gets a ``sio.Category`` of its own, so a
    run over N frames would make N objects for one class. Resolve the detector's
    class names with this once per run and hand the result to every
    :meth:`Outputs.to_labels` / :meth:`Outputs.to_bboxes` call, so that all the
    boxes of a class share one object.

    Args:
        categories: Ordered class names, ``sio.Category`` objects (kept as they
            are), or ``None``.

    Returns:
        A list with one ``sio.Category`` per entry, or ``None`` for ``None``.
    """
    if categories is None:
        return None
    import sleap_io as sio

    return [
        c if isinstance(c, sio.Category) else sio.Category(name=c) for c in categories
    ]


def _tensor_repr(name: str, value: Any) -> Optional[str]:
    """Compact field representation: shape + dtype, no tensor contents."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return f"{name}=Tensor{tuple(value.shape)}[{value.dtype}]"
    if isinstance(value, np.ndarray):
        return f"{name}=ndarray{tuple(value.shape)}[{value.dtype}]"
    if isinstance(value, tuple) and value and isinstance(value[0], torch.Tensor):
        shapes = ",".join(str(tuple(t.shape)) for t in value)
        return f"{name}=Tuple<Tensor>[{shapes}]"
    return f"{name}={value!r}"


@attrs.define(slots=True, eq=False, repr=False)
class Outputs:
    """Structured container for inference outputs.

    Shape convention:
        ``B`` = batch size, ``I`` = max instances, ``N`` = nodes,
        ``C`` = classes, ``H``/``W`` = spatial dims, ``E`` = number of edges.
        ``NaN`` indicates missing/invalid predictions in keypoint fields.
    """

    # ── Images (optional; None unless explicitly requested) ──────────
    original_image: Optional[torch.Tensor] = None  # (B, C, H, W)
    processed_image: Optional[torch.Tensor] = None  # (B, C, H', W')
    crops: Optional[torch.Tensor] = None  # (B, I, C, cH, cW); top-down only

    # ── Core predictions ─────────────────────────────────────────────
    pred_keypoints: Optional[torch.Tensor] = None  # (B, I, N, 2) in image (x, y)
    pred_crop_keypoints: Optional[torch.Tensor] = None  # (B, I, N, 2) crop-local
    pred_peak_values: Optional[torch.Tensor] = None  # (B, I, N)
    # Experimental ProbPose probabilities (B, I, N, 3): [in_crop, visible, oob].
    pred_probpose: Optional[torch.Tensor] = None
    # Per-point predicted visibility flags (B, I, N) bool (True=visible, False=occluded).
    pred_point_visible: Optional[torch.Tensor] = None
    # Experimental ProbPose expected-OKS quality score (B, I, 1) in [0, 1].
    pred_probpose_eoks: Optional[torch.Tensor] = None
    # Opt-in PredictedInstance.metadata serialization mode ("eoks" | "all" | None).
    probpose_metadata_mode: Optional[str] = None
    # Experimental 2D handedness (chirality) probability (B, I, 1) in [0, 1].
    pred_chirality: Optional[torch.Tensor] = None
    pred_confmaps: Optional[torch.Tensor] = None  # (B, N, H, W) — heavy
    pred_pafs: Optional[torch.Tensor] = None  # (B, 2E, H, W) — heavy
    pred_centroids: Optional[torch.Tensor] = None  # (B, I, 2)
    pred_centroid_values: Optional[torch.Tensor] = None  # (B, I)

    # ── Instance segmentation ────────────────────────────────────────
    # Per-batch ragged masks: a length-B list, one entry per frame. Each entry
    # is a list of per-instance dicts ``{"mask": bool ndarray (h, w), "score":
    # float, "scale": (sx, sy), "offset": (ox, oy)}``. By default ``mask`` is at
    # output-stride resolution and ``scale``/``offset`` map it to image pixels
    # (``image_coord = mask_coord / scale + offset``); with ``full_res_masks``
    # it is at original resolution with identity scale/offset. ``scale``/
    # ``offset`` are optional (default identity) for back-compat with callers
    # that build this dict directly. Stored as picklable numpy (not a dense
    # tensor) so ``slim()`` / the multiprocessing path stay memory-safe.
    pred_masks: Optional[List[List[Dict[str, Any]]]] = None

    # ── Embedding (re-ID) ────────────────────────────────────────────
    # Per-instance appearance embedding from the `embedding` model type.
    # Light (not in _HEAVY_FIELDS) but should be streamed for long videos.
    pred_embeddings: Optional[torch.Tensor] = None  # (B, I, D)

    # ── Bounding-box detection ───────────────────────────────────────
    # From the `bbox_*` detectors: xyxy boxes in original-image pixels, sorted by
    # descending score per frame; unused slots are NaN (boxes/scores) / -1 (class).
    # For a keypoint `bbox_detr`, canonical detector keypoints and visibility
    # probabilities are also preserved alongside boxes for downstream stages.
    pred_bboxes: Optional[torch.Tensor] = None  # (B, I, 4)
    pred_bbox_scores: Optional[torch.Tensor] = None  # (B, I)
    pred_bbox_classes: Optional[torch.Tensor] = None  # (B, I), int64
    pred_bbox_keypoints: Optional[torch.Tensor] = None  # (B, I, K, 2)
    pred_bbox_keypoint_vis: Optional[torch.Tensor] = None  # (B, I, K)
    # Optional final DETR decoder query embeddings aligned with pred_bboxes (opt-in).
    pred_query_features: Optional[torch.Tensor] = None  # (B, I, D)

    # ── Instance-level metadata ──────────────────────────────────────
    instance_scores: Optional[torch.Tensor] = None  # (B, I)
    instance_valid: Optional[torch.Tensor] = None  # (B, I), bool
    instance_bboxes: Optional[torch.Tensor] = None  # (B, I, 4, 2)
    # Per-instance tracking score, separate from ``score``. Multi-class
    # models carry the class probability here (legacy ``tracking_score``)
    # while ``instance_scores`` holds the legacy base score (centroid /
    # mean-confidence). ``None`` for non-multiclass paths.
    instance_tracking_scores: Optional[torch.Tensor] = None  # (B, I)

    # ── Multi-class predictions ──────────────────────────────────────
    pred_class_vectors: Optional[torch.Tensor] = None  # (B, I, N, C)
    pred_class_maps: Optional[torch.Tensor] = None  # (B, C, H, W) — heavy
    pred_class_inds: Optional[torch.Tensor] = None  # (B, I, N)
    pred_class_probs: Optional[torch.Tensor] = None  # (B, I, C)

    # ── PAF graph (bottom-up intermediate; opt-in) ───────────────────
    # Tuple of (peaks, edge_inds, edge_peak_inds, line_scores).
    pred_paf_graph: Optional[Tuple[torch.Tensor, ...]] = None

    # ── Preprocessing metadata (for coord reversal) ──────────────────
    preprocess_info: Optional[PreprocInfo] = None

    # ── Frame/video metadata ─────────────────────────────────────────
    frame_indices: Optional[torch.Tensor] = None  # (B,), int64
    video_indices: Optional[torch.Tensor] = None  # (B,), int64

    # ═══════════════════════════════════════════════════════════════════
    # Repr (compact; never prints tensor contents)
    # ═══════════════════════════════════════════════════════════════════

    def __repr__(self) -> str:
        """Compact ``Outputs(...)`` summary listing only populated fields."""
        parts: List[str] = []
        for f in attrs.fields(type(self)):
            if f.name == "pred_masks":
                masks = getattr(self, "pred_masks")
                if masks is not None:
                    n = sum(len(per_frame) for per_frame in masks)
                    parts.append(f"pred_masks=list[{len(masks)} frames, {n} masks]")
                continue
            r = _tensor_repr(f.name, getattr(self, f.name))
            if r is not None:
                parts.append(r)
        if not parts:
            return "Outputs(empty)"
        return f"Outputs({', '.join(parts)})"

    # ═══════════════════════════════════════════════════════════════════
    # Tensor management — device / dtype / autograd
    # ═══════════════════════════════════════════════════════════════════

    def to(self, device: Union[str, torch.device]) -> "Outputs":
        """Return a new ``Outputs`` with all tensor fields moved to ``device``."""
        return self._map(lambda t: t.to(device))

    def cpu(self) -> "Outputs":
        """Return a new ``Outputs`` with all tensors on CPU."""
        return self.to("cpu")

    def detach(self) -> "Outputs":
        """Return a new ``Outputs`` with autograd detached on every tensor."""
        return self._map(lambda t: t.detach())

    def numpy(self) -> Dict[str, Any]:
        """Return non-``None`` fields as numpy.

        Tensors become ``np.ndarray`` (CPU + detached automatically).
        Tuples-of-tensors become tuples-of-ndarrays. ``None`` fields are
        omitted. Non-tensor fields (``preprocess_info``, integers) pass
        through untouched.
        """
        out: Dict[str, Any] = {}
        for f in attrs.fields(type(self)):
            val = getattr(self, f.name)
            if val is None:
                continue
            if isinstance(val, torch.Tensor):
                out[f.name] = val.detach().cpu().numpy()
            elif isinstance(val, tuple) and val and isinstance(val[0], torch.Tensor):
                out[f.name] = tuple(t.detach().cpu().numpy() for t in val)
            elif isinstance(val, PreprocInfo):
                # Keep as a PreprocInfo (callers rely on this) but move its
                # nested tensors to CPU (#584).
                out[f.name] = val.cpu()
            else:
                out[f.name] = val
        return out

    def slim(self) -> "Outputs":
        """Drop heavy intermediates and force CPU + detach for transport.

        Hard contract: the returned ``Outputs`` is guaranteed pickle-safe.
        Use this before sending across a queue / process boundary
        (``multiprocessing.Queue``, ``concurrent.futures``).

        Drops: ``original_image``, ``processed_image``, ``crops``,
        ``pred_confmaps``, ``pred_pafs``, ``pred_class_maps``,
        ``pred_paf_graph``. These are opt-in heavies; if you needed them
        downstream, call this after the consumer is done with them.
        """
        kwargs: Dict[str, Any] = {}
        for f in attrs.fields(type(self)):
            if f.name in _HEAVY_FIELDS:
                kwargs[f.name] = None
                continue
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                kwargs[f.name] = val.detach().cpu()
            elif isinstance(val, tuple) and val and isinstance(val[0], torch.Tensor):
                kwargs[f.name] = tuple(t.detach().cpu() for t in val)
            elif isinstance(val, PreprocInfo):
                # Move the nested eff_scale / crop_offsets to CPU so the slimmed
                # Outputs is genuinely pickle-safe for spawn workers (#584).
                kwargs[f.name] = val.cpu()
            else:
                kwargs[f.name] = val
        return Outputs(**kwargs)

    def _map(self, fn: "Callable[[torch.Tensor], torch.Tensor]") -> "Outputs":
        """Apply ``fn`` to every tensor field, returning a new ``Outputs``.

        Tuples-of-tensors are mapped element-wise. Non-tensor fields pass
        through unchanged.
        """
        kwargs: Dict[str, Any] = {}
        for f in attrs.fields(type(self)):
            val = getattr(self, f.name)
            if isinstance(val, torch.Tensor):
                kwargs[f.name] = fn(val)
            elif isinstance(val, tuple) and val and isinstance(val[0], torch.Tensor):
                kwargs[f.name] = tuple(fn(t) for t in val)
            elif isinstance(val, PreprocInfo):
                # Apply the same map to the nested tensors so .to(device)/.cpu()/
                # .detach() carry PreprocInfo along (#584).
                kwargs[f.name] = attrs.evolve(
                    val,
                    eff_scale=fn(val.eff_scale),
                    crop_offsets=(
                        fn(val.crop_offsets) if val.crop_offsets is not None else None
                    ),
                )
            else:
                kwargs[f.name] = val
        return Outputs(**kwargs)

    # ═══════════════════════════════════════════════════════════════════
    # Shape properties
    # ═══════════════════════════════════════════════════════════════════

    @property
    def batch_size(self) -> int:
        """Batch dimension B, or 0 if no batch-bearing field is set."""
        if self.pred_masks is not None:
            return len(self.pred_masks)
        for name in (
            "pred_keypoints",
            "pred_centroids",
            "pred_bboxes",
            "frame_indices",
        ):
            t = getattr(self, name)
            if t is not None:
                return int(t.shape[0])
        return 0

    @property
    def n_instances(self) -> int:
        """Per-frame instance dimension I, or 0 if no instance field is set."""
        for name in (
            "pred_keypoints",
            "pred_centroids",
            "pred_bboxes",
            "instance_scores",
        ):
            t = getattr(self, name)
            if t is None:
                continue
            return int(t.shape[1]) if t.ndim >= 2 else 0
        return 0

    @property
    def n_nodes(self) -> int:
        """Skeleton-node dimension N, or 0 if not derivable."""
        if self.pred_keypoints is not None and self.pred_keypoints.ndim >= 3:
            return int(self.pred_keypoints.shape[2])
        if self.pred_peak_values is not None and self.pred_peak_values.ndim >= 3:
            return int(self.pred_peak_values.shape[2])
        return 0

    # ═══════════════════════════════════════════════════════════════════
    # sleap-io conversion
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _instance_slots(kpts: np.ndarray) -> List[int]:
        """Slots of ``(I, N, 2)`` keypoints that hold any coordinate."""
        empty = np.isnan(kpts).all(axis=tuple(range(1, kpts.ndim)))
        return np.flatnonzero(~empty).tolist()

    @staticmethod
    def _bbox_slots(boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        """Slots of ``(I, 4)`` boxes whose corners and ``(I,)`` score are finite."""
        return np.flatnonzero(
            np.isfinite(boxes).all(axis=-1) & np.isfinite(scores)
        ).tolist()

    @staticmethod
    def _instances_from_numpy(
        kpts: np.ndarray,
        vals: Optional[np.ndarray],
        instance_scores: Optional[np.ndarray],
        tracking_scores: Optional[np.ndarray],
        class_inds: Optional[np.ndarray],
        skeleton: "sio.Skeleton",
        tracks: Optional[list["sio.Track"]] = None,
        identities: Optional[list["sio.Identity"]] = None,
        point_visible: Optional[np.ndarray] = None,
        probpose: Optional[np.ndarray] = None,
        probpose_eoks: Optional[np.ndarray] = None,
        probpose_metadata_mode: Optional[str] = None,
    ) -> Tuple[List["sio.PredictedInstance"], List[int]]:
        """Build ``PredictedInstance`` objects + active slot indices from CPU numpy."""
        import json

        import sleap_io as sio

        if vals is None:
            vals = np.full(kpts.shape[:2], np.nan, dtype=np.float32)

        instances: List[sio.PredictedInstance] = []
        slots = Outputs._instance_slots(kpts)
        for i in slots:
            inst_score = (
                float(instance_scores[i])
                if instance_scores is not None
                else float(np.nansum(vals[i]))
            )
            track = None
            tracking_score = None
            identity = None
            identity_score = None
            if tracks is not None or identities is not None:
                cls_ind = int(class_inds[i, 0]) if class_inds is not None else i
                if tracks is not None and 0 <= cls_ind < len(tracks):
                    track = tracks[cls_ind]
                if identities is not None and 0 <= cls_ind < len(identities):
                    identity = identities[cls_ind]
                if tracking_scores is not None:
                    tracking_score = float(tracking_scores[i])
                    identity_score = tracking_score

            kwargs: Dict[str, Any] = {}
            if track is not None:
                kwargs["track"] = track
            if tracking_score is not None:
                kwargs["tracking_score"] = tracking_score
            if identity is not None:
                kwargs["identity"] = identity
                if identity_score is not None:
                    kwargs["identity_score"] = identity_score
            inst = sio.PredictedInstance.from_numpy(
                points_data=kpts[i],
                point_scores=vals[i],
                score=inst_score,
                skeleton=skeleton,
                **kwargs,
            )
            if point_visible is not None:
                vis_i = np.asarray(point_visible[i], dtype=bool)
                # Skip a mask whose node count disagrees with the keypoints
                # rather than failing the whole frame on a broadcast error.
                if vis_i.shape == kpts[i].shape[:1]:
                    inst.points["visible"] = vis_i & np.isfinite(kpts[i]).all(axis=-1)
            if probpose_metadata_mode in ("eoks", "all"):
                meta: Dict[str, Any] = {}
                if probpose_eoks is not None:
                    eoks_flat = np.asarray(probpose_eoks[i]).reshape(-1)
                    if eoks_flat.size > 0 and np.isfinite(eoks_flat[0]):
                        meta["probpose_eoks"] = round(float(eoks_flat[0]), 5)
                if probpose_metadata_mode == "all" and probpose is not None:
                    pp_i = np.asarray(probpose[i], dtype=np.float64)
                    if pp_i.ndim == 2 and pp_i.shape[0] == kpts.shape[1]:
                        for ch_idx, ch_name in (
                            (0, "probpose_in_crop"),
                            (1, "probpose_visible"),
                            (2, "probpose_oob"),
                        ):
                            if ch_idx >= pp_i.shape[1]:
                                continue
                            col = [
                                round(float(v), 4) if np.isfinite(v) else None
                                for v in pp_i[:, ch_idx]
                            ]
                            meta[ch_name] = json.dumps(col, separators=(",", ":"))
                if meta and hasattr(inst, "metadata"):
                    inst.metadata = meta
            instances.append(inst)
        return instances, slots

    def to_instances(
        self,
        skeleton: "sio.Skeleton",
        batch_index: int = 0,
        anchor_ind: Optional[int] = None,
        tracks: Optional[list["sio.Track"]] = None,
        *,
        identities: Optional[list["sio.Identity"]] = None,
        collapse_skeleton: Optional["sio.Skeleton"] = None,
    ) -> list["sio.PredictedInstance"]:
        """Convert one batch slot into a list of ``sio.PredictedInstance``.

        Args:
            skeleton: ``sleap_io.Skeleton`` describing nodes/edges.
            batch_index: Which sample in the batch to convert. Defaults to 0
                (the common single-frame call site).
            anchor_ind: Centroid-only packaging — when ``pred_keypoints`` is
                None but ``pred_centroids`` is populated, this index decides
                which skeleton-node slot receives the centroid coordinate
                (all other slots are NaN). ``None`` defaults to node 0.
                Ignored when ``pred_keypoints`` is populated.
            tracks: Multi-class identity packaging — a list of ``sio.Track``
                indexed by class. When provided, each instance is assigned
                ``tracks[class_ind]`` (top-down multi-class, where the class
                index is carried per-instance in ``pred_class_inds``) or
                ``tracks[i]`` (bottom-up multi-class, where the instance slot
                ``i`` *is* the class), and ``tracking_score`` is read from
                ``instance_tracking_scores``. Matches legacy
                ``TopDownMultiClass`` / ``BottomUpMultiClass`` packaging.
                ``None`` for non-multiclass paths.
            identities: Multi-class identity packaging — a list of
                ``sio.Identity`` indexed by class, parallel to ``tracks``. When
                provided, each instance is **additively** assigned
                ``identity = identities[cls_ind]`` and ``identity_score`` (the
                class probability from ``instance_tracking_scores``) alongside
                the existing ``track`` / ``tracking_score``. The simplified
                sleap-io ``Identity`` matches by NAME (no uuid), so the class name
                is the canonical cross-file key; the same objects must still be
                reused across calls so the saver's registration check passes.
                ``None`` for non-multiclass paths.
            collapse_skeleton: Centroid-only collapse — when supplied (a 1-node
                'centroid' skeleton), standalone-centroid output is packaged on
                it with the centroid at node 0, instead of NaN-padding the
                multi-node ``skeleton``. ``None`` keeps the legacy NaN-pad
                behavior on ``skeleton``.

        Returns:
            One ``sio.PredictedInstance`` per non-NaN instance slot.

        Notes:
            Coordinates are taken verbatim from ``pred_keypoints`` —
            assumed to already be in original-image space. Per-keypoint
            scores come from ``pred_peak_values``; per-instance scores
            from ``instance_scores`` if present, else the SUM of node scores
            (``np.nansum``), matching legacy ``SingleInstancePredictor``.

            **Centroid-only mode** (``pred_keypoints is None`` and
            ``pred_centroids is not None``): packages each predicted
            centroid into a ``PredictedInstance`` with the centroid
            coordinate at ``anchor_ind`` (or node 0 if unset) and NaN at
            every other node, marked unlabeled. Per-instance score = centroid
            value.
        """
        # Centroid-only branch: synthesize keypoints from centroids. When a
        # ``collapse_skeleton`` (a 1-node 'centroid' skeleton) is supplied, the
        # standalone-centroid output collapses to that single node (anchor 0)
        # rather than NaN-padding the original multi-node skeleton.
        if self.pred_keypoints is None and self.pred_centroids is not None:
            if collapse_skeleton is not None:
                return self._to_instances_centroid_only(
                    skeleton=collapse_skeleton,
                    batch_index=batch_index,
                    anchor_ind=0,
                )
            return self._to_instances_centroid_only(
                skeleton=skeleton,
                batch_index=batch_index,
                anchor_ind=anchor_ind if anchor_ind is not None else 0,
            )

        if self.pred_keypoints is None:
            return []

        kpts = self.pred_keypoints[batch_index].detach().cpu().numpy()  # (I, N, 2)
        vals = (
            self.pred_peak_values[batch_index].detach().cpu().numpy()
            if self.pred_peak_values is not None
            else None
        )
        instance_scores = (
            self.instance_scores[batch_index].detach().cpu().numpy()
            if self.instance_scores is not None
            else None
        )
        tracking_scores = (
            self.instance_tracking_scores[batch_index].detach().cpu().numpy()
            if self.instance_tracking_scores is not None
            else None
        )
        class_inds = (
            self.pred_class_inds[batch_index].detach().cpu().numpy()
            if self.pred_class_inds is not None
            else None
        )
        point_vis = (
            self.pred_point_visible[batch_index].detach().cpu().numpy()
            if self.pred_point_visible is not None
            else None
        )
        pp_b = (
            self.pred_probpose[batch_index].detach().cpu().numpy()
            if (self.pred_probpose is not None and self.probpose_metadata_mode == "all")
            else None
        )
        eoks_b = (
            self.pred_probpose_eoks[batch_index].detach().cpu().numpy()
            if (
                self.pred_probpose_eoks is not None
                and self.probpose_metadata_mode in ("eoks", "all")
            )
            else None
        )
        instances, _ = self._instances_from_numpy(
            kpts,
            vals,
            instance_scores,
            tracking_scores,
            class_inds,
            skeleton=skeleton,
            tracks=tracks,
            identities=identities,
            point_visible=point_vis,
            probpose=pp_b,
            probpose_eoks=eoks_b,
            probpose_metadata_mode=self.probpose_metadata_mode,
        )
        return instances

    def _to_instances_centroid_only(
        self,
        skeleton: "sio.Skeleton",
        batch_index: int,
        anchor_ind: int,
    ) -> list["sio.PredictedInstance"]:
        """Centroid-only packaging: NaN-pad skeleton, centroid at ``anchor_ind``.

        The model has no output for the other nodes, so they are written as
        unlabeled (``labeled=False``, sleap-io >= 0.10), not as hidden.

        See :meth:`to_instances` for semantics.
        """
        import sleap_io as sio

        centroids = self.pred_centroids[batch_index].detach().cpu().numpy()  # (I, 2)
        cvals = (
            self.pred_centroid_values[batch_index].detach().cpu().numpy()
            if self.pred_centroid_values is not None
            else np.full((centroids.shape[0],), np.nan, dtype=np.float32)
        )

        n_nodes = len(skeleton.nodes)
        if not 0 <= anchor_ind < n_nodes:
            raise ValueError(
                f"anchor_ind={anchor_ind} is out of range for skeleton with "
                f"{n_nodes} nodes."
            )

        # A partial-skeleton output: only the anchor node is predicted.
        labeled = np.zeros((n_nodes,), dtype=bool)
        labeled[anchor_ind] = True

        instances: List[sio.PredictedInstance] = []
        for i in range(centroids.shape[0]):
            if np.isnan(centroids[i]).any():
                continue
            kpts = np.full((n_nodes, 2), np.nan, dtype=np.float32)
            kpts[anchor_ind] = centroids[i]
            point_scores = np.full((n_nodes,), np.nan, dtype=np.float32)
            point_scores[anchor_ind] = float(cvals[i])
            inst_score = float(cvals[i]) if not np.isnan(cvals[i]) else 0.0
            instances.append(
                sio.PredictedInstance.from_numpy(
                    points_data=kpts,
                    point_scores=point_scores,
                    score=inst_score,
                    skeleton=skeleton,
                    labeled=labeled,
                )
            )
        return instances

    def to_centroids(
        self,
        batch_index: int = 0,
        *,
        source: str = "center_of_mass",
        tracks: Optional[list["sio.Track"]] = None,
    ) -> list["sio.PredictedCentroid"]:
        """Convert one batch slot's centroids into ``sio.PredictedCentroid``s.

        Centroid-only packaging alternative to :meth:`to_instances`: each
        non-NaN centroid becomes a ``sio.PredictedCentroid`` (stored in
        ``LabeledFrame.centroids``) carrying the centroid value as its
        instance-level ``score`` and a ``source`` method tag (#586-consistent).
        Returns ``[]`` when there are no centroids.

        Args:
            batch_index: Which sample in the batch to convert.
            source: ``sio.Centroid.source`` method tag (see
                :func:`sleap_nn.inference.centroid_convert.centroid_source_for_anchor`).
            tracks: Optional per-slot ``sio.Track`` registry (tracking).
        """
        if self.pred_centroids is None:
            return []
        from sleap_nn.inference.centroid_convert import build_predicted_centroid

        centroids = self.pred_centroids[batch_index].detach().cpu().numpy()  # (I, 2)
        cvals = (
            self.pred_centroid_values[batch_index].detach().cpu().numpy()
            if self.pred_centroid_values is not None
            else np.full((centroids.shape[0],), np.nan, dtype=np.float32)
        )
        tracking_scores = (
            self.instance_tracking_scores[batch_index].detach().cpu().numpy()
            if self.instance_tracking_scores is not None
            else None
        )
        out: List["sio.PredictedCentroid"] = []
        for i in range(centroids.shape[0]):
            if np.isnan(centroids[i]).any():
                continue
            score = float(cvals[i]) if not np.isnan(cvals[i]) else 0.0
            track = tracks[i] if (tracks is not None and i < len(tracks)) else None
            tscore = (
                float(tracking_scores[i])
                if tracking_scores is not None and not np.isnan(tracking_scores[i])
                else None
            )
            out.append(
                build_predicted_centroid(
                    centroids[i, 0],
                    centroids[i, 1],
                    score,
                    track=track,
                    tracking_score=tscore,
                    source=source,
                )
            )
        return out

    def to_masks(
        self,
        batch_index: int = 0,
    ) -> list["sio.PredictedSegmentationMask"]:
        """Convert one batch slot's masks into ``sio.PredictedSegmentationMask``s.

        Each entry of ``pred_masks[batch_index]`` is a dict with a boolean
        ``"mask"``, a float ``"score"``, and ``"scale"``/``"offset"`` mapping
        the mask back to image pixels (``image_coord = mask_coord / scale +
        offset``). By default ``mask`` is at output-stride resolution; with
        ``full_res_masks`` it is at original-image resolution with identity
        ``scale``/``offset``. ``scale``/``offset`` are read with identity
        defaults for back-compat callers that build this dict directly. An entry
        may also carry optional ``"instance"``/``"track"``/``"tracking_score"``
        provenance (set by the SAM mask layer per PLAN L8 when the mask was
        produced from a paired pose/centroid/track); these default to absent so
        the model-driven seg layers are unchanged. Each entry becomes a
        ``sio.PredictedSegmentationMask`` (stored in ``LabeledFrame.masks``).
        Returns ``[]`` when there are no masks.

        Args:
            batch_index: Which sample in the batch to convert.
        """
        if self.pred_masks is None or batch_index >= len(self.pred_masks):
            return []
        from sleap_nn.inference.segmentation_convert import (
            build_predicted_segmentation_mask,
        )

        out: List["sio.PredictedSegmentationMask"] = []
        for inst in self.pred_masks[batch_index]:
            mask = inst["mask"]
            if mask is None or not np.asarray(mask).any():
                continue
            out.append(
                build_predicted_segmentation_mask(
                    mask,
                    float(inst.get("score", 0.0)),
                    scale=inst.get("scale", (1.0, 1.0)),
                    offset=inst.get("offset", (0.0, 0.0)),
                    instance=inst.get("instance"),
                    track=inst.get("track"),
                    tracking_score=inst.get("tracking_score"),
                    name=inst.get("name", ""),
                    category=inst.get("category", ""),
                    source=inst.get("source", ""),
                )
            )
        return out

    @staticmethod
    def _bboxes_from_numpy(
        boxes: np.ndarray,
        scores: Optional[np.ndarray],
        classes: Optional[np.ndarray],
        categories: Optional[List[Union[str, "sio.Category"]]] = None,
    ) -> Tuple[List["sio.PredictedBoundingBox"], List[int]]:
        """Build ``PredictedBoundingBox`` objects + active slot indices from CPU numpy.

        The boxes of a class share one ``sio.Category``: the object given in
        ``categories``, or one made here for a class given by name (see
        :func:`shared_bbox_categories`).
        """
        import sleap_io as sio

        from sleap_nn.config.model_config import DEFAULT_BBOX_CATEGORY

        if scores is None:
            scores = np.ones((boxes.shape[0],), dtype=np.float32)
        if classes is None:
            classes = np.zeros((boxes.shape[0],), dtype=np.int64)
        categories = shared_bbox_categories(categories)
        named = categories is not None and [c.name for c in categories] != [
            DEFAULT_BBOX_CATEGORY
        ]
        out: List["sio.PredictedBoundingBox"] = []
        slots = Outputs._bbox_slots(boxes, scores)
        for idx in slots:
            box, score, cls = boxes[idx], scores[idx], classes[idx]
            category = (
                categories[int(cls)]
                if named and 0 <= int(cls) < len(categories)
                else None
            )
            out.append(
                sio.PredictedBoundingBox(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    score=float(score),
                    category=category,
                )
            )
        return out, slots

    def to_bboxes(
        self,
        batch_index: int = 0,
        categories: Optional[List[Union[str, "sio.Category"]]] = None,
    ) -> list["sio.PredictedBoundingBox"]:
        """Convert one batch slot's boxes into ``sio.PredictedBoundingBox``es.

        Each finite box becomes a ``sio.PredictedBoundingBox`` (stored in
        ``LabeledFrame.bboxes``) carrying its detection score. With ``categories``,
        the box's class id is resolved to a ``sio.Category`` -- except for a
        single-class ``["object"]`` detector, whose boxes stay uncategorized like
        the ground truth it was trained on. Returns ``[]`` when there are no boxes.

        Args:
            batch_index: Which sample in the batch to convert.
            categories: The detector's classes in order, as names or as
                ``sio.Category`` objects, or ``None``. Pass the objects from
                :func:`shared_bbox_categories` to share one ``sio.Category`` per
                class across calls; names give each call objects of its own.
        """
        if self.pred_bboxes is None:
            return []
        boxes = self.pred_bboxes[batch_index].detach().cpu().numpy()
        scores = (
            self.pred_bbox_scores[batch_index].detach().cpu().numpy()
            if self.pred_bbox_scores is not None
            else None
        )
        classes = (
            self.pred_bbox_classes[batch_index].detach().cpu().numpy()
            if self.pred_bbox_classes is not None
            else None
        )
        out, _ = self._bboxes_from_numpy(boxes, scores, classes, categories=categories)
        return out

    def _link_bboxes_to_instances(
        self,
        batch_index: int,
        instances: List["sio.PredictedInstance"],
        bboxes: List["sio.PredictedBoundingBox"],
        *,
        inst_slots: Optional[List[int]] = None,
        box_slots: Optional[List[int]] = None,
    ) -> None:
        """Link a box-seeded top-down frame's boxes to the instances they produced.

        In a top-down layer seeded by a box detector, box slot ``i`` is the
        detection whose crop produced instance slot ``i``. :meth:`to_instances` and
        :meth:`to_bboxes` each skip empty slots, so the two lists are matched back
        by slot; ``box.instance`` is set in place. A no-op for any other layout.

        When ``inst_slots`` and ``box_slots`` are passed (from the bulk
        :meth:`to_labels` path), linking reuses the already-computed slots with
        zero duplicate tensor downloads or NaN scans.
        """
        if (
            not instances
            or not bboxes
            or self.pred_bboxes is None
            or self.pred_keypoints is None
            or self.pred_bboxes.shape[1] != self.pred_keypoints.shape[1]
        ):
            return
        if inst_slots is None:
            kpts = self.pred_keypoints[batch_index].detach().cpu().numpy()
            inst_slots = self._instance_slots(kpts)
        if box_slots is None:
            boxes = self.pred_bboxes[batch_index].detach().cpu().numpy()
            scores = (
                self.pred_bbox_scores[batch_index].detach().cpu().numpy()
                if self.pred_bbox_scores is not None
                else np.ones((boxes.shape[0],), dtype=np.float32)
            )
            box_slots = self._bbox_slots(boxes, scores)
        if len(inst_slots) != len(instances) or len(box_slots) != len(bboxes):
            return
        by_slot = dict(zip(inst_slots, instances))
        for slot, box in zip(box_slots, bboxes):
            inst = by_slot.get(slot)
            if inst is not None:
                box.instance = inst

    def to_rois(
        self,
        batch_index: int = 0,
        epsilon: float = 0.01,
    ) -> list["sio.PredictedROI"]:
        """Convert one batch slot's masks into simplified ``sio.PredictedROI``s.

        Each predicted mask's exterior silhouette is extracted via sio
        ``to_polygon()`` (honoring the mask's scale/offset, so coordinates are
        image-space) and Douglas-Peucker-simplified with tolerance ``epsilon``
        times the silhouette perimeter. Used for ``mask_output`` polygon/both;
        the masks themselves are left exact. Returns ``[]`` when there are no
        masks or none has a polygonal silhouette.

        Args:
            batch_index: Which sample in the batch to convert.
            epsilon: Simplification tolerance as a fraction of the perimeter.
        """
        from sleap_nn.inference.segmentation_convert import build_predicted_roi

        out: List["sio.PredictedROI"] = []
        for m in self.to_masks(batch_index=batch_index):
            roi = build_predicted_roi(m, float(getattr(m, "score", 0.0)), epsilon)
            if roi is not None:
                out.append(roi)
        return out

    def to_labels(
        self,
        skeleton: "sio.Skeleton",
        videos: Optional[list["sio.Video"]] = None,
        anchor_ind: Optional[int] = None,
        tracks: Optional[list["sio.Track"]] = None,
        *,
        identities: Optional[list["sio.Identity"]] = None,
        collapse_skeleton: Optional["sio.Skeleton"] = None,
        emit_centroid: str = "instance",
        source: str = "center_of_mass",
        mask_output: str = "mask",
        polygon_epsilon: float = 0.01,
        keep_empty_frames: bool = False,
        bbox_categories: Optional[List[Union[str, "sio.Category"]]] = None,
    ) -> "sio.Labels":
        """Convert this ``Outputs`` to a ``sleap_io.Labels``.

        Args:
            skeleton: ``sleap_io.Skeleton`` describing nodes/edges.
            videos: List of ``sio.Video`` indexed by ``video_indices``.
                Defaults to a single ``None`` placeholder.
            anchor_ind: Forwarded to :meth:`to_instances` for centroid-only
                packaging. Ignored when ``pred_keypoints`` is populated.
            tracks: Multi-class identity ``sio.Track`` registry indexed by
                class. Forwarded to :meth:`to_instances`; the tracks that get
                used are registered on the returned ``sio.Labels.tracks``.
                ``None`` for non-multiclass paths.
            identities: Multi-class canonical ``sio.Identity`` registry indexed
                by class, parallel to ``tracks``. Forwarded to
                :meth:`to_instances`; the identities that get used are registered
                (deduped by name) on the returned ``sio.Labels.identities`` so
                the saver's registration check passes. ``None`` for non-multiclass
                paths.
            collapse_skeleton: When set (a 1-node 'centroid' skeleton), a
                standalone centroid model's output is packaged on it instead of
                the original multi-node ``skeleton`` and ``Labels.skeletons`` is
                set to it. ``None`` keeps the original skeleton.
            emit_centroid: Output representation for centroid-only packaging:
                ``"instance"`` (default; single-node ``PredictedInstance``),
                ``"centroid"`` (``sio.PredictedCentroid`` into
                ``LabeledFrame.centroids``), or ``"both"``.
            source: ``sio.Centroid.source`` method tag for emitted centroids.
            mask_output: Segmentation-mask output representation: ``"mask"``
                (RLE masks into ``LabeledFrame.masks``, default), ``"polygon"``
                (Douglas-Peucker ``sio.PredictedROI`` into ``LabeledFrame.rois``
                only), or ``"both"`` (exact mask + simplified ROI).
            polygon_epsilon: Douglas-Peucker tolerance (fraction of perimeter)
                for the polygon/both ROIs.
            keep_empty_frames: When ``True``, emit a ``LabeledFrame`` (with no
                instances/centroids/masks/rois) for batch slots with zero
                detections instead of skipping them. Needed so a downstream
                tracker sees every processed frame in order -- including
                detection gaps -- matching the legacy pipeline's per-frame
                ``tracker.track()`` cadence (#714).
            bbox_categories: The classes of a ``bbox_*`` detector in order, as
                names or as ``sio.Category`` objects, used to give its
                ``PredictedBoundingBox``es a category (see :meth:`to_bboxes`).
                The boxes of a class share one ``sio.Category`` within this call;
                pass the objects from :func:`shared_bbox_categories` to share
                them across calls (one per batch) too.

        Returns:
            A ``sleap_io.Labels`` containing one ``LabeledFrame`` per batch
            slot (``keep_empty_frames=True``), or one per non-empty batch
            slot (default).

        Notes:
            For full multi-video / per-frame metadata handling, use
            :meth:`Predictor.predict` which aggregates per-batch
            ``Outputs`` into a single ``sio.Labels``.
        """
        import sleap_io as sio

        videos = list(videos) if videos else [None]
        # One `sio.Category` per detector class for every frame of this batch.
        bbox_categories = shared_bbox_categories(bbox_categories)
        # Skeleton attached to emitted PredictedInstances and to Labels.skeletons.
        # ``collapse_skeleton`` (a 1-node 'centroid' skeleton) wins when a
        # standalone centroid model trained on a multi-node skeleton collapses.
        pkg_skeleton = collapse_skeleton if collapse_skeleton is not None else skeleton
        want_instances = emit_centroid in ("instance", "both")
        want_centroids = emit_centroid in ("centroid", "both")
        labeled_frames: List[sio.LabeledFrame] = []
        used_tracks: List["sio.Track"] = []
        seen_track_ids: set[int] = set()
        used_identities: List["sio.Identity"] = []
        seen_identity_names: set = set()

        # Bulk-extract batch tensors to CPU numpy ONCE before iterating frames
        # (eliminates ~11 per-frame CUDA->CPU syncs and removes duplicate D2H
        # downloads in `_link_bboxes_to_instances`).
        def _to_np(t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
            return t.detach().cpu().numpy() if t is not None else None

        all_kpts = _to_np(self.pred_keypoints) if want_instances else None
        all_vals = (
            _to_np(self.pred_peak_values)
            if (want_instances and all_kpts is not None)
            else None
        )
        all_inst_scores = (
            _to_np(self.instance_scores)
            if (want_instances and all_kpts is not None)
            else None
        )
        all_tracking_scores = (
            _to_np(self.instance_tracking_scores)
            if (want_instances and all_kpts is not None) or want_centroids
            else None
        )
        all_class_inds = (
            _to_np(self.pred_class_inds)
            if (want_instances and all_kpts is not None)
            else None
        )
        all_point_vis = (
            _to_np(self.pred_point_visible)
            if (want_instances and all_kpts is not None)
            else None
        )
        all_probpose = (
            _to_np(self.pred_probpose)
            if (
                want_instances
                and all_kpts is not None
                and self.probpose_metadata_mode == "all"
            )
            else None
        )
        all_probpose_eoks = (
            _to_np(self.pred_probpose_eoks)
            if (
                want_instances
                and all_kpts is not None
                and self.probpose_metadata_mode in ("eoks", "all")
            )
            else None
        )
        all_centroids = (
            _to_np(self.pred_centroids)
            if want_centroids or (want_instances and all_kpts is None)
            else None
        )
        all_cvals = (
            _to_np(self.pred_centroid_values) if all_centroids is not None else None
        )
        all_boxes = _to_np(self.pred_bboxes)
        all_box_scores = (
            _to_np(self.pred_bbox_scores) if all_boxes is not None else None
        )
        all_box_classes = (
            _to_np(self.pred_bbox_classes) if all_boxes is not None else None
        )
        all_frame_indices = _to_np(self.frame_indices)
        all_video_indices = _to_np(self.video_indices)

        want_masks = mask_output in ("mask", "both")
        want_rois = mask_output in ("polygon", "both")
        for b in range(self.batch_size):
            inst_slots: Optional[List[int]] = None
            if want_instances:
                if all_kpts is not None:
                    instances, inst_slots = self._instances_from_numpy(
                        all_kpts[b],
                        all_vals[b] if all_vals is not None else None,
                        all_inst_scores[b] if all_inst_scores is not None else None,
                        (
                            all_tracking_scores[b]
                            if all_tracking_scores is not None
                            else None
                        ),
                        all_class_inds[b] if all_class_inds is not None else None,
                        skeleton=skeleton,
                        tracks=tracks,
                        identities=identities,
                        point_visible=(
                            all_point_vis[b] if all_point_vis is not None else None
                        ),
                        probpose=(
                            all_probpose[b] if all_probpose is not None else None
                        ),
                        probpose_eoks=(
                            all_probpose_eoks[b]
                            if all_probpose_eoks is not None
                            else None
                        ),
                        probpose_metadata_mode=self.probpose_metadata_mode,
                    )
                elif all_centroids is not None:
                    instances = self.to_instances(
                        skeleton=skeleton,
                        batch_index=b,
                        anchor_ind=anchor_ind,
                        tracks=tracks,
                        identities=identities,
                        collapse_skeleton=collapse_skeleton,
                    )
                else:
                    instances = []
            else:
                instances = []

            if want_centroids and all_centroids is not None:
                from sleap_nn.inference.centroid_convert import (
                    build_predicted_centroid,
                )

                c_b = all_centroids[b]
                cv_b = (
                    all_cvals[b]
                    if all_cvals is not None
                    else np.full((c_b.shape[0],), np.nan, dtype=np.float32)
                )
                ts_b = (
                    all_tracking_scores[b] if all_tracking_scores is not None else None
                )
                centroids = []
                for i in range(c_b.shape[0]):
                    if np.isnan(c_b[i]).any():
                        continue
                    score = float(cv_b[i]) if not np.isnan(cv_b[i]) else 0.0
                    track = (
                        tracks[i] if (tracks is not None and i < len(tracks)) else None
                    )
                    tscore = (
                        float(ts_b[i])
                        if ts_b is not None and not np.isnan(ts_b[i])
                        else None
                    )
                    centroids.append(
                        build_predicted_centroid(
                            c_b[i, 0],
                            c_b[i, 1],
                            score,
                            track=track,
                            tracking_score=tscore,
                            source=source,
                        )
                    )
            else:
                centroids = []

            masks_built = self.to_masks(batch_index=b)
            masks = masks_built if want_masks else []
            rois: List["sio.PredictedROI"] = []
            if want_rois and masks_built:
                from sleap_nn.inference.segmentation_convert import (
                    build_predicted_roi,
                )

                for m in masks_built:
                    roi = build_predicted_roi(
                        m, float(getattr(m, "score", 0.0)), polygon_epsilon
                    )
                    if roi is not None:
                        rois.append(roi)

            if all_boxes is not None:
                bboxes, box_slots = self._bboxes_from_numpy(
                    all_boxes[b],
                    all_box_scores[b] if all_box_scores is not None else None,
                    all_box_classes[b] if all_box_classes is not None else None,
                    categories=bbox_categories,
                )
            else:
                bboxes, box_slots = [], []
            self._link_bboxes_to_instances(
                b, instances, bboxes, inst_slots=inst_slots, box_slots=box_slots
            )
            if (
                not keep_empty_frames
                and not instances
                and not centroids
                and not masks
                and not rois
                and not bboxes
            ):
                continue
            for inst in instances:
                trk = getattr(inst, "track", None)
                if trk is not None and id(trk) not in seen_track_ids:
                    seen_track_ids.add(id(trk))
                    used_tracks.append(trk)
                ident = getattr(inst, "identity", None)
                if ident is not None and ident.name not in seen_identity_names:
                    seen_identity_names.add(ident.name)
                    used_identities.append(ident)
            for cen in centroids:
                trk = getattr(cen, "track", None)
                if trk is not None and id(trk) not in seen_track_ids:
                    seen_track_ids.add(id(trk))
                    used_tracks.append(trk)
            frame_idx = (
                int(all_frame_indices[b]) if all_frame_indices is not None else b
            )
            video_idx = (
                int(all_video_indices[b]) if all_video_indices is not None else 0
            )
            # Map the per-frame video index to its Video. For genuine multi-video
            # output, an out-of-range index is a provider/packaging mismatch and
            # must be loud rather than silently wrapping onto the wrong video
            # (the old `% len(videos)` masked exactly that bug). The single-video
            # / placeholder case stays lenient (#582).
            if video_idx < len(videos):
                video = videos[video_idx]
            elif len(videos) == 1:
                video = videos[0]
            else:
                raise IndexError(
                    f"video_index {video_idx} is out of range for {len(videos)} "
                    "videos; the provider emitted a video index with no matching "
                    "video."
                )
            labeled_frames.append(
                sio.LabeledFrame(
                    video=video,
                    frame_idx=frame_idx,
                    instances=instances,
                    centroids=centroids,
                    masks=masks,
                    rois=rois,
                    bboxes=bboxes,
                )
            )
        valid_videos = [v for v in videos if v is not None]
        # Mask-only (segmentation) models may have no skeleton; emit an empty
        # skeleton list rather than ``[None]``.
        skeletons = [pkg_skeleton] if pkg_skeleton is not None else []
        labels = sio.Labels(
            labeled_frames=labeled_frames,
            videos=valid_videos,
            skeletons=skeletons,
        )
        if used_tracks:
            labels.tracks = used_tracks
        if used_identities:
            labels.identities = used_identities
        return labels
