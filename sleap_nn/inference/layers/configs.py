"""``PreprocessConfig`` / ``PostprocessConfig`` — value types parameterizing layers.

Both are ``attrs.frozen`` so they hash, serialize, and never silently mutate
after a layer has been constructed. ``PostprocessConfig`` is shared by every
layer subclass; ``PreprocessConfig`` mirrors the ``data_config.preprocessing``
section of the training config so layer factories can populate it directly.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import attrs


@attrs.frozen
class PreprocessConfig:
    """Preprocessing knobs applied before the model forward pass.

    Defaults are the no-op identity for every field — calling the layer
    on an already-correctly-shaped batch produces zero extra work.

    Attributes:
        ensure_rgb: ``True`` forces 3-channel RGB; ``False`` forces 1-channel
            grayscale; ``None`` leaves channels untouched.
        ensure_grayscale: Inverse of ``ensure_rgb``. Mutually exclusive.
        max_height: Resize so height ≤ this (preserves aspect ratio). ``None``
            means no max.
        max_width: Same for width.
        scale: Multiplicative input-scale factor applied (after size matching)
            via :func:`sleap_nn.data.resizing.resize_image` (``tvf.resize``) on
            the live ckpt path. ``1.0`` is identity.
        crop_size: Top-down stage 2 only — square crop side length.
        resize_mode: How frames are fitted to ``(max_height, max_width)``:
            ``"letterbox"`` (one scale, then pad) or ``"squash"`` (resize to
            exactly that size, a separate scale per axis, so ``eff_scale`` is
            ``(B, 2)`` ``(x, y)``). Squash needs both ``max_height`` and
            ``max_width``.
    """

    ensure_rgb: Optional[bool] = None
    ensure_grayscale: Optional[bool] = None
    max_height: Optional[int] = None
    max_width: Optional[int] = None
    scale: float = 1.0
    crop_size: Optional[Tuple[int, int]] = None
    resize_mode: str = "letterbox"

    def __attrs_post_init__(self) -> None:
        """Reject contradictory channel or resize settings."""
        if self.ensure_rgb and self.ensure_grayscale:
            raise ValueError(
                "ensure_rgb and ensure_grayscale cannot both be True; choose one "
                "(or leave both None to keep the source channel count)."
            )
        if self.resize_mode not in ("letterbox", "squash"):
            raise ValueError(
                f"resize_mode must be 'letterbox' or 'squash', got {self.resize_mode!r}."
            )
        if self.resize_mode == "squash" and (
            self.max_height is None or self.max_width is None
        ):
            raise ValueError("resize_mode='squash' needs max_height and max_width.")


@attrs.frozen
class PostprocessConfig:
    """Knobs that govern how raw model outputs become keypoints.

    Distinct from the post-inference ``FilterConfig``: this struct governs
    the *decoding* step (peak finding, integral refinement, NMS), while
    ``FilterConfig`` filters the keypoints that come out the other side.
    ``peak_threshold`` here decides which confmap pixels become peaks;
    ``min_peak_value`` in ``FilterConfig`` filters peaks the decoder
    already returned.

    Attributes:
        peak_threshold: Minimum confmap activation to consider a peak.
        refinement: Sub-pixel peak refinement. ``"auto"`` (default) is
            ``"dark"`` for the top-down keypoint stage (centered-instance and
            multi-class top-down layers) and ``"integral"`` for every other
            layer. ``"dark"`` runs DARK (a Newton step on the blurred log
            confmap); ``"local"`` moves each peak a quarter pixel towards its
            higher neighbor; ``"integral"`` runs integral regression over an
            ``integral_patch_size`` patch; ``"none"`` returns grid-aligned
            peaks. ``"dark"`` / ``"local"`` need one global peak per channel:
            the centroid layer falls back to ``"integral"`` for them and the
            bottom-up layers raise. See
            :func:`sleap_nn.inference.ops.peaks.resolve_refinement`.
        integral_patch_size: Side length of the refinement patch.
        dark_blur_sigma: Std (confmap pixels) of the DARK modulation blur. The
            loaders set it to the head's training ``sigma``.
        max_instances: Cap on instances per frame (centroid layer only).
        return_confmaps: Keep ``(B, N, H, W)`` confmaps on the ``Outputs``
            (heavy — opt-in for visualization / debugging).
        return_pafs: Keep ``(B, 2E, H, W)`` PAFs (bottom-up only; heavy).
        return_paf_graph: Keep the bottom-up PAF graph tuple (opt-in).
        return_class_maps: Keep ``(B, C, H, W)`` class maps (multi-class
            bottom-up; heavy).
        return_class_vectors: Keep ``(B, I, N, C)`` class logits
            (multi-class top-down).
        probpose_threshold: Minimum ProbPose ``p_in_crop`` to keep a keypoint
            (centered-instance models with a ProbPose head); lower ones become
            ``NaN``. ``None`` (default) means "not given": ``0.5`` when a
            visibility threshold is in effect (``probpose_vis_threshold`` or
            ``probpose_drop_occluded``), else off. An explicit ``0.0`` is off.
        probpose_vis_threshold: ProbPose ``p_visible`` threshold that fills
            ``Outputs.pred_point_visible`` (``points["visible"]``): occluded
            points keep finite coordinates with ``visible=False``. ``None``
            (default) leaves visibility unset. On models trained with sleap-nn
            0.4.0a5 or earlier, channel 1 means "labelled", not "visible".
        probpose_drop_occluded: Drop predicted occluded points to ``NaN``
            instead of keeping them with ``visible=False`` (visibility
            threshold ``0.5`` when ``probpose_vis_threshold`` is unset).
        probpose_score_mode: Point score source with a ProbPose head:
            ``"peak"`` (default), ``"in_crop"``, ``"visible"`` or
            ``"peak_x_in_crop"``. Replaces only the point scores.
        probpose_save_metadata: ProbPose outputs written to
            ``PredictedInstance.metadata``: ``"none"`` (default), ``"eoks"``
            or ``"all"`` (experimental layout).
        chirality_prior: Handedness prior for view-factored chirality models
            (``"auto"``, ``"positive"``, or ``"negative"``). Default: ``"auto"``.
        chirality_sign_enforce: Post-hoc 2D handedness guard for top-down
            keypoints: ``"none"`` (default, does nothing), ``"positive"``
            (camera below the animal, ventral view) or ``"negative"`` (camera
            above, dorsal view). Instances whose left/right sign contradicts it
            get their bilateral channels swapped. Uses the head config's
            ``chirality_bilateral_pairs`` (``[left, right]``) when set, else
            the skeleton symmetries.
        pose_nms_oks_threshold: Optional Stage-2 Pose-OKS duplicate suppression
            threshold in ``[0, 1]`` for top-down inference. ``None`` (default)
            disables Pose-NMS completely. When set, instances are suppressed
            greedily by score if box IoU exceeds ``pose_nms_box_iou``, or if
            box IoU is at least ``pose_nms_min_box_iou`` and Pose-OKS over at
            least ``pose_nms_min_shared_kpts`` confident keypoints meets or
            exceeds this threshold.
        pose_nms_box_iou: Box-IoU threshold for unconditional duplicate
            suppression when Pose-NMS is active. Default: ``0.60``.
        pose_nms_min_box_iou: Minimum box IoU required before checking Pose-OKS
            between two instances. Default: ``0.20``.
        pose_nms_min_kpt_conf: Minimum per-keypoint peak confidence required
            for a keypoint to contribute to Pose-OKS. Default: ``0.25``.
        pose_nms_min_shared_kpts: Minimum number of shared confident finite
            keypoints required to evaluate Pose-OKS. Default: ``3``.
        pose_nms_oks_sigma: OKS scale constant ``sigma``. Default: ``0.10``.
    """

    peak_threshold: float = 0.2
    refinement: Literal["auto", "dark", "integral", "local", "none"] = "auto"
    integral_patch_size: int = 5
    dark_blur_sigma: float = 1.0
    max_instances: Optional[int] = None
    bbox_vis_beta: Optional[float] = None
    probpose_threshold: Optional[float] = None
    probpose_vis_threshold: Optional[float] = None
    probpose_drop_occluded: bool = False
    probpose_score_mode: Literal["peak", "in_crop", "visible", "peak_x_in_crop"] = (
        "peak"
    )
    probpose_save_metadata: Literal["none", "eoks", "all"] = "none"
    chirality_prior: Literal["auto", "positive", "negative"] = "auto"
    chirality_sign_enforce: Literal["none", "positive", "negative"] = "none"

    pose_nms_oks_threshold: Optional[float] = None
    pose_nms_box_iou: float = 0.60
    pose_nms_min_box_iou: float = 0.20
    pose_nms_min_kpt_conf: float = 0.25
    pose_nms_min_shared_kpts: int = 3
    pose_nms_oks_sigma: float = 0.10

    return_confmaps: bool = False
    return_pafs: bool = False
    return_paf_graph: bool = False
    return_class_maps: bool = False
    return_class_vectors: bool = False
    return_features: bool = False

    def __attrs_post_init__(self) -> None:
        """Validate chirality and Pose-NMS configuration knobs."""
        if self.chirality_prior not in ("auto", "positive", "negative"):
            raise ValueError(
                "chirality_prior must be 'auto', 'positive', or 'negative'; "
                f"got {self.chirality_prior!r}."
            )
        if self.probpose_vis_threshold is not None and not (
            0.0 <= float(self.probpose_vis_threshold) <= 1.0
        ):
            raise ValueError(
                "probpose_vis_threshold must be None or in [0, 1]; "
                f"got {self.probpose_vis_threshold!r}."
            )
        if self.probpose_score_mode not in (
            "peak",
            "in_crop",
            "visible",
            "peak_x_in_crop",
        ):
            raise ValueError(
                "probpose_score_mode must be 'peak', 'in_crop', 'visible', or "
                f"'peak_x_in_crop'; got {self.probpose_score_mode!r}."
            )
        if self.probpose_save_metadata not in ("none", "eoks", "all"):
            raise ValueError(
                "probpose_save_metadata must be 'none', 'eoks', or 'all'; "
                f"got {self.probpose_save_metadata!r}."
            )
        if self.chirality_sign_enforce not in ("none", "positive", "negative"):
            raise ValueError(
                "chirality_sign_enforce must be 'none', 'positive', or 'negative'; "
                f"got {self.chirality_sign_enforce!r}."
            )
        if self.pose_nms_oks_threshold is not None and not (
            0.0 <= float(self.pose_nms_oks_threshold) <= 1.0
        ):
            raise ValueError(
                "pose_nms_oks_threshold must be None or in [0, 1]; "
                f"got {self.pose_nms_oks_threshold!r}."
            )
        if not (0.0 <= float(self.pose_nms_box_iou) <= 1.0):
            raise ValueError(
                f"pose_nms_box_iou must be in [0, 1]; got {self.pose_nms_box_iou!r}."
            )
        if not (0.0 <= float(self.pose_nms_min_box_iou) <= 1.0):
            raise ValueError(
                "pose_nms_min_box_iou must be in [0, 1]; "
                f"got {self.pose_nms_min_box_iou!r}."
            )
        if float(self.pose_nms_min_kpt_conf) < 0.0:
            raise ValueError(
                "pose_nms_min_kpt_conf must be >= 0; "
                f"got {self.pose_nms_min_kpt_conf!r}."
            )
        if int(self.pose_nms_min_shared_kpts) < 1:
            raise ValueError(
                "pose_nms_min_shared_kpts must be >= 1; "
                f"got {self.pose_nms_min_shared_kpts!r}."
            )
        if float(self.pose_nms_oks_sigma) <= 0.0:
            raise ValueError(
                f"pose_nms_oks_sigma must be > 0; got {self.pose_nms_oks_sigma!r}."
            )

    def resolve_refinement(
        self, auto: str = "integral", peaks: str = "global"
    ) -> Optional[str]:
        """Return the refinement a peak finder runs (``None`` to disable).

        Resolves ``"auto"`` to ``auto`` and ``"none"`` to ``None``, and
        applies the global-peak-only rule for ``"dark"`` / ``"local"``; see
        :func:`sleap_nn.inference.ops.peaks.resolve_refinement`.
        """
        from sleap_nn.inference.ops.peaks import resolve_refinement

        return resolve_refinement(self.refinement, auto=auto, peaks=peaks)
