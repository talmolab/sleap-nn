"""SAM-powered prompted instance segmentation for INFERENCE.

The pivot (PLAN / README): SAM is used to *predict* per-instance masks for an
existing pose/centroid ``.slp`` so a human can review/correct them in the GUI,
then train — **not** to auto-generate training GT. This package is the SAM1 +
SAM3 prompted producers + their backend interface, plus the torch-less
reconciliation / re-tracking path (:func:`retrack`); the SAM3 mask-native video
tracker lands in a later PR behind the same surfaces.

Public surface
--------------
* :func:`get_mask_backend` — **explicit, no-default** backend selection
  (PLAN L2). ``"sam"`` builds a SAM1 :class:`~.backends.SamBackend`; ``"sam3"``
  builds a SAM3 :class:`~.backends.Sam3Backend` (gated ``facebook/sam3`` via the
  ``sleap_nn[sam3]`` extra); an unknown or omitted name raises.
* :func:`run_sam_segmentation` — end-to-end orchestration: load a pose ``.slp``,
  run the chosen backend with the chosen prompt mode, emit
  ``sio.PredictedSegmentationMask`` (raw score + ``instance=``/``track=``
  populated, PLAN L8) onto each frame, and optionally save the ``.slp``
  (backreferencing the input's images, not re-embedding) + a review overlay PNG.
* :func:`retrack` (+ :mod:`~sleap_nn.inference.sam.reconciliation` primitives) —
  the torch-less "refine existing tracks" path: correct an existing
  pose/centroid tracker's identities from identity-consistent per-frame masks.
  No SAM / torch / transformers dependency (numpy + scipy only).

Everything heavy (``segment-anything``) is imported lazily inside the backend,
so importing this package on a default install is cheap and dependency-free.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from sleap_nn.inference.sam.backends import (
    SAM3_ONNX_REPO,
    MaskBackend,
    Sam3Backend,
    Sam3OnnxBackend,
    SamBackend,
)
from sleap_nn.inference.sam.mask_layer import SamSegmentationLayer
from sleap_nn.inference.sam.prompts import FILE_BOXES_MODE, PROMPT_MODES, SamPrompt
from sleap_nn.inference.sam.reconciliation import (
    IDReconciler,
    MaskAssignment,
    MaskReconciler,
    MatchContext,
    MatchPredicate,
    SwapEvent,
    TrackAssignment,
    TrackNameResolver,
    default_match_predicate,
    require_centroid_proximity,
    require_min_fraction_inside,
    require_min_keypoints_inside,
    require_reasonable_mask_area,
)
from sleap_nn.inference.sam.retrack import RetrackResult, retrack

__all__ = [
    # SAM mask producers + backend interface.
    "MaskBackend",
    "SamBackend",
    "Sam3Backend",
    "Sam3OnnxBackend",
    "SAM3_ONNX_REPO",
    "SamSegmentationLayer",
    "SamPrompt",
    "PROMPT_MODES",
    "FILE_BOXES_MODE",
    "MASK_BACKENDS",
    "get_mask_backend",
    "run_sam_segmentation",
    # Torch-less reconciliation / re-tracking.
    "IDReconciler",
    "MaskAssignment",
    "MaskReconciler",
    "MatchContext",
    "MatchPredicate",
    "SwapEvent",
    "TrackAssignment",
    "TrackNameResolver",
    "default_match_predicate",
    "require_centroid_proximity",
    "require_min_fraction_inside",
    "require_min_keypoints_inside",
    "require_reasonable_mask_area",
    "RetrackResult",
    "retrack",
]

#: Registered explicit ``mask_backend`` names (PLAN L2 — no default).
MASK_BACKENDS = ("sam", "sam3", "sam3-onnx")


def get_mask_backend(
    mask_backend: Optional[str],
    *,
    sam_checkpoint: Optional[str] = None,
    sam_model_type: str = "vit_h",
    sam3_model_id: str = "facebook/sam3",
    device: str = "cuda",
    **kwargs,
) -> MaskBackend:
    """Build a mask backend by **explicit** name (no default; PLAN L2).

    Args:
        mask_backend: The backend name. ``"sam"`` builds a SAM1
            :class:`~.backends.SamBackend`; ``"sam3"`` builds a SAM3
            :class:`~.backends.Sam3Backend`. There is no default — the caller must
            name one.
        sam_checkpoint: Path to the SAM1 checkpoint (required for ``"sam"``).
        sam_model_type: SAM1 model registry key.
        sam3_model_id: Hugging Face model id for the SAM3 path (gated; the
            ``sleap_nn[sam3]`` extra). For ``"sam3-onnx"`` (the ungated ONNX
            export, the ``sleap_nn[sam3-onnx]`` extra; no sign-in) its default is
            replaced by :data:`~.backends.SAM3_ONNX_REPO`; any other value (a repo
            id or a local directory) is used as given.
        device: Torch device for the model.
        **kwargs: Forwarded to the backend constructor (e.g. ``clahe``).

    Returns:
        A ready :class:`~.backends.MaskBackend`.

    Raises:
        ValueError: If ``mask_backend`` is not a registered name.
        ImportError: If ``mask_backend == "sam3"`` and ``transformers`` (with SAM3
            support) is not installed — with an actionable install/auth message.
    """
    if mask_backend is None:
        raise ValueError(
            "mask_backend is required and has no default; pass one of "
            f"{MASK_BACKENDS} (PLAN L2)."
        )
    name = str(mask_backend).lower()
    if name == "sam":
        return SamBackend.from_checkpoint(
            sam_checkpoint,
            model_type=sam_model_type,
            device=device,
            **kwargs,
        )
    if name == "sam3":
        return Sam3Backend.from_pretrained(
            model_id=sam3_model_id,
            device=device,
            **kwargs,
        )
    if name == "sam3-onnx":
        # The ungated ONNX export (no Hugging Face sign-in). ``sam3_model_id``'s
        # default names the gated torch repo, so it only overrides the ONNX repo
        # when set to something else (another repo id, or a local directory).
        model_id = (
            SAM3_ONNX_REPO
            if sam3_model_id in (None, "", "facebook/sam3")
            else sam3_model_id
        )
        return Sam3OnnxBackend.from_pretrained(
            model_id=model_id, device=device, **kwargs
        )
    raise ValueError(
        f"Unknown mask_backend {mask_backend!r}; expected one of {MASK_BACKENDS}."
    )


def run_sam_segmentation(
    source,
    mask_backend: str,
    *,
    prompt_mode: str = "pose",
    sam_checkpoint: Optional[str] = None,
    sam_model_type: str = "vit_h",
    sam3_model_id: str = "facebook/sam3",
    device: str = "cuda",
    anchor_ind: Optional[int] = None,
    disjointify_masks: bool = False,
    backend: Optional[MaskBackend] = None,
    output_path: Optional[str] = None,
    overlay_path: Optional[str] = None,
    frames: Optional[Sequence[int]] = None,
    clean_empty_frames: bool = False,
    embed: Union[str, bool] = "false",
    restore_source_videos: bool = False,
    slp_version: Optional[str] = None,
    image_format: Optional[str] = None,
    image_quality: Optional[int] = None,
    compression: Optional[str] = None,
    unlabeled_as: Optional[str] = None,
):
    """Predict per-instance masks for a pose ``.slp`` with a SAM backend.

    Loads (or accepts) a ``sio.Labels`` whose frames carry pose/centroid
    instances, runs the chosen backend with the chosen prompt mode, attaches one
    ``sio.PredictedSegmentationMask`` per instance (raw score + ``instance=`` /
    ``track=`` populated, PLAN L8), and returns a new ``sio.Labels``. The
    instances are retained alongside the masks (correction needs the pose).

    Args:
        source: A path to a pose ``.slp``/``.pkg.slp`` (with image data) or an
            in-memory ``sio.Labels``.
        mask_backend: **Explicit** backend name (PLAN L2): ``"sam"`` / ``"sam3"``.
        prompt_mode: ``"pose"`` / ``"centroid"`` / ``"box"`` (full-frame).
        sam_checkpoint: SAM1 checkpoint path (required for ``"sam"`` unless a
            pre-built ``backend`` is passed).
        sam_model_type: SAM1 model registry key.
        sam3_model_id: Hugging Face model id for the gated SAM3 path (``"sam3"``).
        device: Torch device for the model.
        anchor_ind: Optional centroid anchor node index for ``"centroid"``.
        disjointify_masks: Make per-frame masks disjoint when >=2 instances.
        backend: A pre-built :class:`~.backends.MaskBackend` to use directly
            (skips loading); when given, ``mask_backend`` is still validated for
            the name but the checkpoint/device args are ignored.
        output_path: Optional ``.slp`` path to save the result to. Saved like the
            regular prediction path (``labels.save``): the embedding policy is
            **configurable** via ``embed`` and defaults to ``"false"`` — images
            are not re-embedded, and (with ``restore_source_videos`` also
            defaulting to ``False``) the output backreferences the input file
            itself, so a ``.pkg.slp`` input stays matchable without depending
            on a pre-embedding source video that's often not on disk. A path the
            input reads its frames from (e.g. the input ``.pkg.slp`` itself)
            raises ``ValueError`` before any masking, since writing it would
            destroy those frames.
        overlay_path: Optional path to write a review overlay PNG of the first
            frame.
        frames: Optional frame indices (matched against ``lf.frame_idx``) to
            restrict masking to; ``None`` masks every labeled frame. SAM encoding
            is the slow step, so subsetting here avoids unrequested compute.
        clean_empty_frames: If ``True``, drop fully-empty output frames (no
            instances and no masks) before saving/returning, mirroring the
            regular prediction path's ``--no_empty_frames``. A frame that has
            poses but no mask is NOT empty (its instances are retained) and is
            kept.
        embed: Image-embedding policy for the ``.slp`` output, one of
            ``"false"`` (the default; never embed, backreference source media),
            ``"true"`` (embed images into a self-contained ``.pkg.slp``-style
            file), or ``"auto"`` (embed iff the input was itself an embedded
            ``.pkg.slp``). A bool passes through unchanged.
        restore_source_videos: On a non-embedding save, ``False`` (the default)
            keeps references to the input ``.pkg.slp`` file(s) — the pixels are
            already there, and the pre-embedding source video is often
            unavailable. ``True`` instead restores references to the original
            pre-embedding source video files, when recorded. Maps to
            sleap-io's ``restore_original_videos`` and is ignored when embedding.
        slp_version: File layout of the ``.slp`` output: ``"v2"`` (SLP 2.x, read
            by older sleap-io and SLEAP releases), ``"v3"`` (SLP 3.0) or ``"auto"``.
            ``None`` (the default) passes nothing, so sleap-io's default applies.
        image_format: Format of embedded frames (``"png"``, ``"jpg"`` / ``"jpeg"``,
            ``"hdf5"``). Only applies when frames are
            embedded (``embed``); otherwise it warns.
        image_quality: JPEG quality (0-100) or PNG compression level (0-9) of
            re-encoded embedded frames (with ``image_format`` ``"jpg"`` / ``"png"``).
        compression: ``"gzip"`` or ``"lzf"`` compression of the table columns.
            ``None`` (the default): uncompressed.
        unlabeled_as: ``"error"`` or ``"absent"``: what a ``"v2"`` save does with
            points that are not labeled. ``None`` (the default): sleap-io's default.

    Returns:
        A new ``sio.Labels`` with per-frame ``PredictedSegmentationMask`` (and the
        original pose instances retained).
    """
    import sleap_io as sio

    from sleap_nn.inference.outputs import Outputs
    from sleap_nn.inference.sam.overlay import save_mask_overlay

    from sleap_nn.inference.save_options import slp_save_kwargs

    save_options = dict(
        slp_version=slp_version,
        image_format=image_format,
        image_quality=image_quality,
        compression=compression,
        unlabeled_as=unlabeled_as,
    )
    slp_save_kwargs(**save_options)  # fail before the backend loads, not at the save

    if isinstance(source, sio.Labels):
        labels = source
    else:
        labels = sio.load_slp(Path(source).expanduser().as_posix())

    if output_path is not None:
        # Before the backend loads or SAM runs: writing over a file the input reads
        # its frames from (e.g. the input .pkg.slp) destroys those frames.
        from sleap_nn.inference.run import _refuse_overwriting_frame_source

        _refuse_overwriting_frame_source(labels, Path(output_path).expanduser())

    if backend is None:
        backend = get_mask_backend(
            mask_backend,
            sam_checkpoint=sam_checkpoint,
            sam_model_type=sam_model_type,
            sam3_model_id=sam3_model_id,
            device=device,
        )
    elif mask_backend not in MASK_BACKENDS:
        raise ValueError(
            f"Unknown mask_backend {mask_backend!r}; expected one of {MASK_BACKENDS}."
        )

    layer = SamSegmentationLayer(
        backend,
        prompt_mode=prompt_mode,
        anchor_ind=anchor_ind,
        disjointify_masks=disjointify_masks,
    )

    if frames is not None:
        wanted = {int(f) for f in frames}
        source_lfs = [lf for lf in labels.labeled_frames if int(lf.frame_idx) in wanted]
    else:
        source_lfs = list(labels.labeled_frames)

    new_lfs = []
    for lf in source_lfs:
        frame_masks = layer.masks_for_frame(
            lf.image, lf.instances, getattr(lf, "bboxes", ())
        )
        # Always emit the frame for review continuity (§3.5b): when SAM yields no
        # mask, keep the frame (video/frame_idx/instances unchanged) with an empty
        # ``masks=[]`` rather than dropping it — the poses must survive for
        # correction, and a missing frame would silently disappear from review.
        if frame_masks:
            # Reuse the standard packaging path (build_predicted_segmentation_mask).
            masks = Outputs(pred_masks=[frame_masks]).to_masks(0)
        else:
            masks = []
        new_lfs.append(
            sio.LabeledFrame(
                video=lf.video,
                frame_idx=lf.frame_idx,
                instances=list(lf.instances),  # retain poses for correction
                masks=masks,
            )
        )

    out = sio.Labels(
        videos=list(labels.videos),
        skeletons=list(labels.skeletons),
        labeled_frames=new_lfs,
    )

    if clean_empty_frames:
        # Mirror the regular path's --no_empty_frames: drop frames with no
        # annotations. A posed-but-mask-less frame keeps its instances and is
        # NOT dropped; only fully-empty source frames are removed.
        out.clean(frames=True, skeletons=False)

    if output_path is not None:
        out_path = Path(output_path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Save like the regular prediction path (``labels.save(path)``). The
        # embedding policy is configurable and defaults to ``embed="false"``: do
        # NOT re-embed images — that is large and wasteful. By default the output
        # backreferences the input file itself (``restore_source_videos=False``,
        # PRESERVE_SOURCE): a ``.pkg.slp`` input's frames stay matchable to that
        # same ``.pkg.slp``, not to a pre-embedding source video that's often not
        # on disk. The masks always serialize into the ``.slp`` regardless.
        # ``out.videos`` are the input videos, so ``source_video`` provenance is
        # intact for ``embed="auto"`` detection.
        from sleap_nn.inference.run import _resolve_embed

        from sleap_nn.inference.save_options import explain_unlabeled_points

        embed_frames = _resolve_embed(embed, out)
        extra = slp_save_kwargs(**save_options, embeds_frames=bool(embed_frames))
        with explain_unlabeled_points():
            out.save(
                out_path.as_posix(),
                embed=embed_frames,
                restore_original_videos=restore_source_videos,
                **extra,
            )
    if overlay_path is not None:
        # Flag masks below the backend's per-model nominal predicted-IoU floor
        # (SAM1 0.88 / SAM3 0.5) so the review overlay surfaces low-confidence
        # masks a human should scrutinize (§3.3 — consume pred_iou_min).
        save_mask_overlay(out, overlay_path, low_score_threshold=backend.pred_iou_min)

    return out
