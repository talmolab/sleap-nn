"""Inference for the ``embedding`` model type: crops -> appearance vectors.

This module hosts:

* :class:`EmbeddingInferenceModel` — the lightweight ``LoadedAssets.inference_model``
  holder that :func:`sleap_nn.inference.loaders.load_model_assets` builds for an
  ``embedding`` model and that :func:`sleap_nn.inference.predictor._build_embedding_layer`
  consumes.
* :func:`embed_labels` — embed every detection of an in-memory ``sio.Labels`` IN
  PLACE (attach an ``sio.Embedding`` vector to each source detection) and
  return the vectors + per-detection track names. The forward routes through the
  native-framework :class:`~sleap_nn.inference.layers.embedding.EmbeddingLayer`, so the
  crop pipeline (grayscale + optional mask burn-in + per-crop standardize) is IDENTICAL
  to training and the embeddings are consistent with the validation retrieval metrics.
  Used by the ``.slp`` writer below.
* :func:`embed_labels_for_eval` — the same kernel for the post-training retrieval eval
  in :mod:`sleap_nn.train`: selects and groups detections by identity exactly as the
  per-epoch validation metric that picked the checkpoint.
* :func:`predict_embeddings_to_slp` — the re-ID entry point: embed every detection in a
  ``.slp`` and persist the vectors via the sleap-io ``sio.Embedding`` data model back
  into a ``.slp``. With a ``tracker_config`` (WF2: "embed + track on the
  fly") every detection — tracked OR untracked — is embedded and
  :func:`~sleap_nn.inference.tracking.apply_tracking` assigns ``sio.Track``s by cosine
  similarity. Join an embedding back to its source on its host detection
  (``sio.Instance`` / ``sio.SegmentationMask``).

Reachable from ``sleap-nn predict`` (the CLI routes embedding models here); the
pose-packaging :func:`sleap_nn.inference.run.predict` flow rejects embedding models and
points back to this function. A fused ``-m centroid [-m centered_instance] -m
<embedding> -i <video> --tracking`` command first runs the detection stack and then
embeds + tracks the ``sio.Labels`` it returns, in memory (see
``sleap_nn.cli._run_embeddings``).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import attrs
import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf
import sleap_io as sio

if TYPE_CHECKING:
    from sleap_nn.inference.tracking import TrackerConfig


class EmbeddingInputError(ValueError):
    """A problem with the input handed to the embedding route, not a bug in it.

    Raised for inputs the user can fix (a video where a ``.slp`` of detections is
    expected, a file with no detections, an output path that would destroy the
    input's frames, ...). ``sleap-nn predict`` surfaces it as a usage error
    instead of a traceback. Subclasses ``ValueError`` so API callers catching that
    keep working.
    """


@attrs.define(eq=False, repr=False)
class EmbeddingInferenceModel:
    """Holder for a trained ``embedding`` model + the knobs its layer needs.

    Mirrors the ``*InferenceModel`` holders carried on ``LoadedAssets`` for the
    other model types; consumed by ``_build_embedding_layer`` to construct an
    :class:`~sleap_nn.inference.layers.embedding.EmbeddingLayer`.
    """

    torch_model: object  # the EmbeddingLightningModule
    embedding_dim: int
    output_stride: int = 1
    max_stride: int = 1
    input_scale: float = 1.0
    crop_size: Optional[int] = None
    ensure_grayscale: bool = True
    ensure_rgb: bool = False


def embed_labels(
    model_dir,
    labels: sio.Labels,
    *,
    device: str = "cuda",
    batch_size: int = 64,
    include_untracked: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Embed every detection in ``labels`` IN PLACE and return the vectors.

    Builds the SAME :class:`~sleap_nn.data.custom_datasets.EmbeddingDataset` as
    training (centering per ``crop_centering``, grayscale-by-default but RGB-capable via
    ``ensure_rgb``, optional mask burn-in + ``background_fill``), runs the native
    :class:`~sleap_nn.inference.layers.embedding.EmbeddingLayer`, and attaches each
    crop's vector to its **object-exact** source detection (the exact ``sio.Instance`` /
    ``sio.SegmentationMask``) via the single ``identity_embedding`` slot (sleap-io #535).
    Both pose and mask (``owner_type=3``) detections persist their embeddings.

    :func:`predict_embeddings_to_slp` calls it, then writes a ``.slp``. For retrieval
    eval use :func:`embed_labels_for_eval`, which groups the detections the way the
    model was trained instead of by name.

    Args:
        model_dir: Trained ``embedding`` model directory (``best.ckpt`` +
            ``training_config.yaml`` resolved).
        labels: ``sio.Labels`` to embed; mutated in place (vectors attached to each
            detection).
        device: Torch device.
        batch_size: Crops per forward pass.
        include_untracked: When ``False`` (default) only detections with a track or
            an identity are embedded. When ``True`` every detection is embedded
            regardless of track (WF2 tracking). Either way predictions are embedded,
            empty masks are not, and when the file holds both carriers the one the
            model was trained on is embedded.

    Returns:
        ``(embeddings, track_names, n_attached, embedding_dim)`` where ``embeddings`` is
        ``(N, D) float32``, ``track_names`` is ``(N,)`` object (the detection's
        ``sio.Identity`` name, else its track name; with ``include_untracked``, always
        its track name, ``""`` when untracked), ``n_attached`` is ``N``, and
        ``embedding_dim`` is ``D``.
    """
    embedded = _embed_detections(
        model_dir,
        labels,
        device=device,
        batch_size=batch_size,
        include_untracked=include_untracked,
        group_as_trained=False,
    )
    return (
        embedded.embeddings,
        embedded.track_names,
        len(embedded.embeddings),
        embedded.embedding_dim,
    )


def embed_labels_for_eval(
    model_dir,
    labels: sio.Labels,
    *,
    device: str = "cuda",
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Embed the detections retrieval eval scores, grouped by identity as in training.

    Selects and groups the detections exactly as the model's per-epoch validation
    set did (``EmbeddingEvaluationCallback``, which selected the checkpoint), so a
    post-training metric is the same metric. Both read
    ``data_config.identity.track_names_are_global`` and the objective's
    ``positives.scope`` from the training config
    (:func:`~sleap_nn.data.custom_datasets.resolve_embedding_grouping`), and group on
    the dataset's ``global_group_id``, not on names. With the default
    ``track_names_are_global=False`` a per-video track name is not an identity:
    ``global_id`` scope scores only the detections carrying a ``sio.Identity``, and
    ``tracklet`` scope scores each ``(video, track)`` as its own group, so ``track_0``
    in two videos is two groups. It also follows the training config's
    ``data_config.user_instances_only`` (predictions a user label on the same frame
    supersedes left out), its
    smallest-mask rule, and the carrier the model was trained on. Like
    :func:`embed_labels`, attaches the vectors to ``labels`` in place.

    Args:
        model_dir: Trained ``embedding`` model directory.
        labels: Ground-truth ``sio.Labels`` of one split.
        device: Torch device.
        batch_size: Crops per forward pass.

    Returns:
        ``(embeddings, group_ids)``: ``(N, D) float32`` vectors and their ``(N,)
        int64`` identity groups.

    Raises:
        EmbeddingInputError: If no detection carries what the grouping needs (a
            ``sio.Identity``, or a track for ``tracklet`` scope or under
            ``track_names_are_global``).
    """
    embedded = _embed_detections(
        model_dir,
        labels,
        device=device,
        batch_size=batch_size,
        include_untracked=False,
        group_as_trained=True,
    )
    return embedded.embeddings, embedded.group_ids


class _SelectionRules(NamedTuple):
    """Which detections an inference `EmbeddingDataset` embeds, and how it names them."""

    track_names_are_global: bool
    id_scope: str
    user_instances_only: bool
    min_mask_area: float
    class_names: list


def _selection_rules(config, labels: sio.Labels, group_as_trained: bool):
    """The :class:`_SelectionRules` of :func:`_embed_detections`.

    ``group_as_trained`` (the retrieval eval) uses what the per-epoch validation set
    was built with (:func:`get_train_val_datasets`): its grouping, its
    ``user_instances_only`` (predictions a user label on the same frame supersedes
    left out) and its smallest mask. Otherwise every track or identity name is an
    identity, and every detection, predicted ones included, gets a vector; only an
    empty mask (nothing to center a crop on) does not.
    """
    from sleap_nn.data.custom_datasets import (
        EMBEDDING_MIN_MASK_AREA,
        resolve_embedding_class_names,
        resolve_embedding_grouping,
    )

    if group_as_trained:
        track_names_are_global, id_scope = resolve_embedding_grouping(config)
        user_instances_only = bool(
            OmegaConf.select(config, "data_config.user_instances_only", default=True)
        )
        min_mask_area = EMBEDDING_MIN_MASK_AREA
    else:
        track_names_are_global, id_scope = True, "global_id"
        user_instances_only = False
        min_mask_area = 1
    class_names = resolve_embedding_class_names(
        [labels],
        track_names_are_global=track_names_are_global,
        user_instances_only=user_instances_only,
    )
    return _SelectionRules(
        track_names_are_global,
        id_scope,
        user_instances_only,
        min_mask_area,
        class_names,
    )


def embedded_carrier(config, labels: sio.Labels, include_untracked: bool = True):
    """The carrier :func:`embed_labels` puts its vectors on, for these labels.

    The rule the embedding dataset applies (:func:`~sleap_nn.data.custom_datasets.
    resolve_embedding_detection_mode`): the carrier the model was trained on whenever
    the labels hold one of its detections, else the other, counted over the
    detections :func:`embed_labels` would embed. Computed from the labels and the
    model config alone, before anything is embedded.

    Args:
        config: The embedding model's training config.
        labels: The detections to embed.
        include_untracked: As passed to :func:`embed_labels`.

    Returns:
        ``(carrier, n_detections)``: ``"pose"`` / ``"mask"``, and how many of its
        detections would be embedded (``0``: nothing would be).
    """
    from sleap_nn.data.custom_datasets import (
        EmbeddingMembership,
        embedding_preferred_carrier,
        resolve_embedding_detection_mode,
    )
    from sleap_nn.inference.tracking import MASK_CARRIER, count_carriers

    rules = _selection_rules(config, labels, group_as_trained=False)
    membership = EmbeddingMembership(
        rules.class_names,
        id_scope=rules.id_scope,
        track_names_are_global=rules.track_names_are_global,
        # As `EmbeddingDataset` builds it.
        user_instances_only=rules.user_instances_only and not include_untracked,
        include_untracked=include_untracked,
        min_mask_area=rules.min_mask_area,
        labels=[labels],
    )
    carrier = resolve_embedding_detection_mode(
        [labels], membership.is_member, preferred=embedding_preferred_carrier(config)
    )
    counts = count_carriers(labels, membership.is_member)
    n = counts.n_mask_with if carrier == MASK_CARRIER else counts.n_pose_with
    return carrier, n


def _why_this_carrier(config, carrier: str) -> str:
    """Why an embedding model embeds ``carrier`` of some labels, for a message."""
    from sleap_nn.data.custom_datasets import embedding_preferred_carrier

    preferred = embedding_preferred_carrier(config)
    if preferred is None:
        return "the carrier holding more of the detections it embeds (ties: masks)"
    if preferred != carrier:
        return f"it was trained on the {preferred} carrier, which these labels lack"
    recorded = OmegaConf.select(
        config,
        "model_config.head_configs.embedding.embedding.detection_mode",
        default=None,
    )
    if recorded is not None:
        return (
            "the carrier it was trained on "
            f"(head_configs.embedding.embedding.detection_mode={recorded})"
        )
    return "the carrier it was trained on (masks, under burn_in)"


def _check_tracking_plan(
    tracker_config,
    model_dir,
    labels: sio.Labels,
    include_untracked: bool,
    vectors_kept: bool = False,
) -> None:
    """:func:`~sleap_nn.inference.tracking.check_tracking_plan` for these labels.

    Before the embedding pass: the carriers come from ``labels``, the carrier the
    vectors will land on from :func:`embedded_carrier`. ``vectors_kept``: the
    vectors persist in the output (``save_embeddings="slp"``).

    Raises:
        EmbeddingInputError: The labels could not be tracked as configured.
    """
    from sleap_nn.inference.loaders import _load_training_config
    from sleap_nn.inference.tracking import check_tracking_plan

    config = _load_training_config(model_dir)[0]
    vector_carrier, n_embedded = None, 0
    if tracker_config.uses_appearance or tracker_config.runs_linking:
        # Only appearance (and identity linking) reads the vectors; a geometric
        # plan does not need them.
        vector_carrier, n_embedded = embedded_carrier(
            config, labels, include_untracked=include_untracked
        )
    try:
        check_tracking_plan(
            tracker_config,
            has_masks=any(getattr(lf, "masks", None) for lf in labels.labeled_frames),
            has_predicted_instances=any(
                lf.has_predicted_instances for lf in labels.labeled_frames
            ),
            # Nothing embedded: the pass raises its own "no detections" error.
            vector_carrier=vector_carrier if n_embedded else None,
            vectors_from=(
                "the embedding model embeds "
                + _why_this_carrier(config, vector_carrier)
                if n_embedded
                else ""
            ),
            vectors_kept=vectors_kept,
        )
    except ValueError as e:
        raise EmbeddingInputError(str(e)) from e


class _Embedded(NamedTuple):
    """One row per embedded detection (see :func:`_embed_detections`)."""

    embeddings: np.ndarray  # (N, D) float32
    track_names: np.ndarray  # (N,) object
    group_ids: np.ndarray  # (N,) int64 `global_group_id` (0 under include_untracked)
    embedding_dim: int


@torch.inference_mode()
def _embed_detections(
    model_dir,
    labels: sio.Labels,
    *,
    device: str,
    batch_size: int,
    include_untracked: bool,
    group_as_trained: bool,
) -> _Embedded:
    """The kernel behind :func:`embed_labels` and :func:`embed_labels_for_eval`.

    ``group_as_trained`` takes the dataset's identity semantics from the training
    config; otherwise every track or identity name counts as an identity.
    """
    from sleap_nn.config.utils import resolve_model_dir
    from sleap_nn.data.custom_datasets import (
        EmbeddingDataset,
        _global_identity_label,
        embedding_preferred_carrier,
    )
    from sleap_nn.inference.loaders import (
        _load_training_config,
        _resolve_embedding_channels,
    )
    from sleap_nn.inference.predictor import Predictor

    if not torch.cuda.is_available() and device == "cuda":
        device = "cpu"

    model_dir = resolve_model_dir(model_dir)
    config, _ = _load_training_config(model_dir, warn=False)

    # Build the native Predictor; its layer is the EmbeddingLayer (mask/pose-driven,
    # single-stage). The forward goes through this layer so it matches training.
    # Only the layer is used, on crops the dataset already cut: no frames to upload.
    predictor = Predictor.from_model_paths(
        [str(model_dir)], device=device, batch_size=batch_size, upload_batches=False
    )
    layer = predictor.layer

    crop_size = int(config.data_config.preprocessing.crop_size)
    backbone_type = next(
        k for k, v in config.model_config.backbone_config.items() if v is not None
    )
    max_stride = int(
        OmegaConf.select(
            config,
            f"model_config.backbone_config.{backbone_type}.max_stride",
            default=32,
        )
    )
    emb_head = config.model_config.head_configs.embedding.embedding
    embedding_dim = int(emb_head.embedding_dim)

    rules = _selection_rules(config, labels, group_as_trained)
    track_names_are_global, id_scope = rules.track_names_are_global, rules.id_scope
    user_instances_only, min_mask_area = rules.user_instances_only, rules.min_mask_area
    class_names = rules.class_names
    if not include_untracked and id_scope != "aug_view":
        # (Under `aug_view` every detection is a member; the no-detections check
        # below covers it.)
        if id_scope == "tracklet":
            # Tracklet scope groups on the track itself: a track is all it needs.
            has_members = any(
                getattr(det, "track", None) is not None
                for lf in labels.labeled_frames
                for det in list(lf.instances) + list(getattr(lf, "masks", None) or [])
            )
        else:
            has_members = bool(class_names)
        if not has_members:
            if id_scope != "tracklet" and not track_names_are_global:
                raise EmbeddingInputError(
                    "No detections carry a sio.Identity, and the model was trained "
                    f"with positives.scope='{id_scope}' and "
                    "data_config.identity.track_names_are_global=False, so a track "
                    "name does not identify an animal."
                )
            raise EmbeddingInputError("No tracked detections found to embed.")
    # No detections at all (e.g. a fused run whose detector found nothing).
    # `EmbeddingDataset` -> `BaseDataset.__init__` would otherwise raise the
    # training-flavored "none of the labeled frames contain user-labeled data",
    # which is the wrong diagnosis at inference time.
    n_detections = sum(
        len(lf.instances) + len(getattr(lf, "masks", None) or [])
        for lf in labels.labeled_frames
    )
    if n_detections == 0:
        raise EmbeddingInputError(
            "No detections to embed: the labels contain "
            f"{len(labels.labeled_frames)} frame(s) and no instances or masks. "
            "An embedding (re-ID) model attaches vectors to detections that "
            "already exist -- check that the detection stage produced any "
            "(e.g. lower --peak_threshold)."
        )

    emb_ensure_rgb, emb_ensure_grayscale = _resolve_embedding_channels(config)
    crop_centering = OmegaConf.select(
        config, "data_config.preprocessing.crop_centering", default="auto"
    )
    # Crop geometry must match TRAINING exactly, or the model sees a differently
    # scaled animal than it was fitted on. `EmbeddingDataset` sizematches the frame
    # (max_hw) before cropping, so read max_hw straight off the saved training
    # config, the same values `get_train_val_datasets` used. (`scale` is not passed:
    # the dataset ignores it for crops, at training and here alike.)
    max_hw = (
        OmegaConf.select(config, "data_config.preprocessing.max_height", default=None),
        OmegaConf.select(config, "data_config.preprocessing.max_width", default=None),
    )
    dataset = EmbeddingDataset(
        labels=[labels],
        crop_size=crop_size,
        class_names=class_names,
        embedding_head_config=emb_head,
        max_stride=max_stride,
        id_scope=id_scope,
        track_names_are_global=track_names_are_global,
        crop_centering=crop_centering,
        include_untracked=include_untracked,
        user_instances_only=user_instances_only,
        ensure_rgb=emb_ensure_rgb,
        ensure_grayscale=emb_ensure_grayscale,
        max_hw=max_hw,
        cache_img=None,
        # Samples are enumerated frame by frame (and the loader does not shuffle),
        # so a one-frame cache decodes each frame once instead of once per crop.
        frame_cache_size=1,
        # Embed the carrier the model was trained on whenever the file holds it (a
        # top-down segmentation output holds both): the one recorded at training, or,
        # for a model saved before that, masks under burn-in.
        detection_mode=embedding_preferred_carrier(config),
        min_mask_area=min_mask_area,
    )
    # A `burn_in` model was trained on MASKED crops (background blanked, standardize
    # over the foreground only). In pose mode there are no masks to burn in, so
    # `_crop_pose` hands the module an all-ones mask and `_standardize` degrades to a
    # whole-crop standardize with the background left in, which is off distribution
    # for that model. Every fused `detect -> embed` run is pose mode, so this is the
    # common case, not the exotic one. Warn rather than silently produce
    # off-distribution vectors.
    # (`export/cli.py` points burn-in users at this native path "for exact parity",
    # and `lightning_modules.set_embedding_burn_in_from_config` says callers on this
    # path warn -- both rely on this.)
    if dataset.detection_mode == "pose" and getattr(
        getattr(layer, "embedding_module", None), "burn_in", False
    ):
        logger.warning(
            "This embedding model was trained with mask burn-in, but these "
            "detections carry no masks: the crops use a whole-crop standardize with "
            "the background un-blanked, which diverges from the masked training "
            "standardize and degrades the embeddings. For exact parity, embed a "
            "mask-bearing .slp (e.g. the output of a segmentation model), or train "
            "with burn_in=False."
        )

    if len(dataset) == 0:
        return _Embedded(
            embeddings=np.zeros((0, embedding_dim), np.float32),
            track_names=np.zeros((0,), dtype=object),
            group_ids=np.zeros((0,), np.int64),
            embedding_dim=embedding_dim,
        )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_emb = []
    all_tracks = []
    all_groups = []
    for batch in loader:
        # EmbeddingDataset yields (b, 1, C, H, W); drop the n_samples axis to
        # (b, C, H, W) the same way the training/val steps do.
        crops = torch.squeeze(batch["instance_image"], dim=1)
        masks = torch.squeeze(batch["instance_mask"], dim=1)
        emb = layer.predict(crops, masks=masks).pred_embeddings
        emb = emb.squeeze(1).detach().cpu().numpy().astype(np.float32)  # (b, D)
        b = emb.shape[0]
        for i in range(b):
            # Map each emitted crop back to its OBJECT-EXACT source detection and
            # attach the vector. ``item_id`` is the dataset index carried per sample.
            item_id = int(batch["item_id"][i])
            meta = dataset.mask_idx_list[item_id]
            mask_obj = meta["mask_obj"]
            # Single re-ID slot on every detection modality (sleap-io #535): the vector
            # is implicitly the appearance embedding; provenance / normalized-flag /
            # space-name no longer have a home on the bare `Embedding` value object.
            mask_obj.identity_embedding = sio.Embedding(emb[i])
            track = getattr(mask_obj, "track", None)
            track_name = track.name if track is not None else ""
            if include_untracked:
                # `group_id` is a placeholder 0 here, not an identity index; name
                # the detection by its own track ("" when untracked).
                all_tracks.append(track_name)
            else:
                # Its global identity, else (a bare tracklet under tracklet scope)
                # its own track. Eval groups on `global_group_id`, never on this
                # name: one track name in two videos is two tracklets.
                name = _global_identity_label(mask_obj, track_names_are_global)
                all_tracks.append(name if name is not None else track_name)
            all_groups.append(int(meta["global_group_id"]))
        all_emb.append(emb)

    return _Embedded(
        embeddings=np.concatenate(all_emb, axis=0),
        track_names=np.array(all_tracks, dtype=object),
        group_ids=np.array(all_groups, np.int64),
        embedding_dim=embedding_dim,
    )


@torch.inference_mode()
def predict_embeddings_to_slp(
    model_paths,
    data_path: Optional[str] = None,
    output_path: Optional[str] = None,
    device: str = "cuda",
    batch_size: int = 64,
    save_embeddings: str = "slp",
    tracker_config: Optional["TrackerConfig"] = None,  # noqa: F821
    include_untracked: Optional[bool] = True,
    labels: Optional[sio.Labels] = None,
    restore_source_videos: bool = False,
    remote_kwargs: Optional[dict] = None,
    slp_version: Optional[str] = None,
    image_format: Optional[str] = None,
    image_quality: Optional[int] = None,
    compression: Optional[str] = None,
    unlabeled_as: Optional[str] = None,
) -> str:
    """Embed every detection in ``data_path`` and persist the vectors into a ``.slp``.

    The appearance vectors persist via the sleap-io ``sio.Embedding`` data model
    (in the ``identity_embedding`` slot of each detection's host ``sio.Instance`` /
    ``sio.SegmentationMask``). The crop pipeline matches the trained model's config
    exactly (see :func:`embed_labels`). Any vector the input already carried is
    cleared first, so the output never mixes this model's vectors with another's.

    Args:
        model_paths: Trained ``embedding`` model directory (or a list; the embedding
            model is selected and any stray non-embedding dirs are ignored — the CLI
            runs the detection stack separately for the fused path). Exactly one
            embedding model may be given.
        data_path: ``.slp`` file (local path or URL) with the detections to embed.
            Optional when ``labels`` is passed (it is then used only to derive the
            default ``output_path``).
        output_path: Output ``.slp`` path. Defaults to ``<data_path>.tracked.slp`` when
            tracking, else ``<data_path>.embeddings.slp`` (for a URL, the URL's file
            name in the current directory). Required when ``labels`` is passed
            without a ``data_path``.
        device: Torch device.
        batch_size: Crops per forward pass.
        save_embeddings: ``"slp"`` persists the appearance vectors in the output
            ``.slp`` (attached to each source detection). ``"none"`` does not persist
            them; with ``tracker_config`` set, the vectors are still attached so the
            tracker can consume them, then stripped before the tracked ``.slp`` is
            written (tracks only).
        tracker_config: Optional :class:`~sleap_nn.inference.tracking.TrackerConfig`.
            When set (WF2), :func:`~sleap_nn.inference.tracking.apply_tracking`
            assigns ``sio.Track``s (by appearance with ``features="embeddings"`` /
            ``scoring_method="cosine_sim"``, or blended into a geometric score with
            ``appearance_weight``); the tracked ``.slp`` is written. Emits
            ``sio.Track`` only (no global ``sio.Identity`` — a track name is not a
            global animal identity).
        include_untracked: Whether to embed untracked detections too. ``True`` (the
            default; ``None`` means the same) embeds EVERY detection, tracked or not,
            so each one in the output carries a vector. ``False`` embeds only the
            tracked detections (the rest are left without a vector).
        labels: Detections to embed, already in memory. When given, ``data_path`` is
            NOT loaded — the fused ``detect→embed`` route hands over the ``sio.Labels``
            its detection stage returned instead of round-tripping them through a
            temporary ``.slp``.
        restore_source_videos: Forwarded to sleap-io's ``restore_original_videos``.
            ``False`` (the default, matching
            :func:`sleap_nn.inference.run.save_predictions` and ``predict``'s
            ``--restore_source_videos``) keeps references to an input ``.pkg.slp``,
            whose pixels are already present; ``True`` restores references to the
            pre-embedding source videos, which are often unavailable.
        remote_kwargs: Options for loading a remote ``data_path`` (``headers``,
            ``stream_mode``), forwarded to ``sio.load_slp``.
        slp_version: File layout of the ``.slp`` output: ``"v2"`` (SLP 2.x, read
            by older sleap-io and SLEAP releases), ``"v3"`` (SLP 3.0) or ``"auto"``.
            ``None`` (the default) passes nothing, so sleap-io's default applies.
        image_format: Format of embedded frames (``"png"``, ``"jpg"`` / ``"jpeg"``,
            ``"hdf5"``). This writer embeds no
            frames, so setting it only warns.
        image_quality: JPEG quality (0-100) or PNG compression level (0-9) of
            re-encoded embedded frames (with ``image_format`` ``"jpg"`` / ``"png"``).
        compression: ``"gzip"`` or ``"lzf"`` compression of the table columns.
            ``None`` (the default): uncompressed.
        unlabeled_as: ``"error"`` or ``"absent"``: what a ``"v2"`` save does with
            points that are not labeled. ``None`` (the default): sleap-io's default.

    Returns:
        The output ``.slp`` path.

    Raises:
        ValueError: If no (or more than one) ``embedding`` model is among
            ``model_paths``, or ``save_embeddings`` is invalid.
        EmbeddingInputError: (a ``ValueError``) If neither ``data_path`` nor
            ``labels`` is given, ``data_path`` is not a ``.slp``, there is nothing to
            persist, no detections were found to embed, or the output would
            overwrite the file the input's frames are stored in.
    """
    from sleap_nn.config.utils import get_model_type_from_cfg, resolve_model_dir
    from sleap_nn.inference.loaders import _load_training_config
    from sleap_nn.inference.run import _refuse_overwriting_frame_source
    from sleap_nn.inference.save_options import (
        explain_unlabeled_points,
        slp_save_kwargs,
    )

    save_options = dict(
        slp_version=slp_version,
        image_format=image_format,
        image_quality=image_quality,
        compression=compression,
        unlabeled_as=unlabeled_as,
    )
    slp_save_kwargs(**save_options)  # fail before the embedding pass, not at the save

    if isinstance(model_paths, (str, bytes)):
        model_paths = [model_paths]
    model_dirs = [resolve_model_dir(m) for m in model_paths]

    save_embeddings = (save_embeddings or "none").lower()
    if save_embeddings not in ("none", "slp"):
        raise ValueError(
            f"save_embeddings must be one of 'none'|'slp', got {save_embeddings!r}."
        )

    # Select the embedding model dir (the detection stack, if any, is run by the CLI
    # before this point for the fused path).
    model_types = [
        get_model_type_from_cfg(config=_load_training_config(d)[0]) for d in model_dirs
    ]
    embedding_dirs = [d for d, t in zip(model_dirs, model_types) if t == "embedding"]
    if not embedding_dirs:
        raise ValueError(
            "predict_embeddings_to_slp requires an `embedding` model directory."
        )
    if len(embedding_dirs) > 1:
        raise ValueError(
            f"Got {len(embedding_dirs)} `embedding` model directories "
            f"({', '.join(str(d) for d in embedding_dirs)}); pass exactly one. "
            "Each detection has a single appearance-vector slot."
        )
    model_dir = embedding_dirs[0]

    tracking = tracker_config is not None
    inc_untracked = True if include_untracked is None else bool(include_untracked)
    start_time = datetime.now()

    if not tracking and save_embeddings == "none":
        raise EmbeddingInputError(
            "Nothing to persist: save_embeddings='none' without tracking. Pass "
            "save_embeddings='slp' to write the vectors into a .slp, or a tracker_config "
            "to track by appearance."
        )

    if output_path is None:
        if not data_path:
            raise EmbeddingInputError(
                "output_path is required when the detections are passed as labels "
                "without a data_path (there is no input file to name the output "
                "after)."
            )
        output_path = _default_output_path(data_path, tracking)

    if labels is None:
        if not data_path:
            raise EmbeddingInputError(
                "predict_embeddings_to_slp requires either data_path (a .slp of "
                "detections) or labels (detections already in memory)."
            )
        # A lone embedding model EMBEDS EXISTING detections, so its input must be a
        # .slp. Say so, instead of letting a video path die inside h5py with an
        # opaque "file signature not found" OSError.
        if _source_suffix(data_path) != ".slp":
            raise EmbeddingInputError(
                f"data_path must be a .slp of detections to embed, got {data_path!r}. "
                "A lone embedding (re-ID) model attaches appearance vectors to "
                "detections that already exist; to run on a video, pass a detection "
                "model (centroid / centered_instance) alongside the embedding model "
                "so the detections are produced first."
            )
        labels = sio.load_slp(data_path, **(remote_kwargs or {}))
    source_name = data_path if data_path else "<in-memory labels>"

    # Refuse BEFORE the embedding pass: writing over the file a video reads its
    # frames from (e.g. `-o` naming the input .pkg.slp) destroys those frames.
    try:
        _refuse_overwriting_frame_source(labels, output_path)
    except ValueError as e:
        raise EmbeddingInputError(str(e)) from e
    if tracking:
        # What `apply_tracking` would refuse after the embedding pass, refused
        # before it: the carriers these labels hold, and the one the vectors will
        # land on, are known from the labels and the model config already.
        _check_tracking_plan(
            tracker_config,
            model_dir,
            labels,
            inc_untracked,
            vectors_kept=save_embeddings == "slp",
        )

    # Clear every vector the input already carries (both carriers) so that a
    # detection this pass does not embed -- the carrier `EmbeddingDataset` did not
    # pick, an all-NaN pose, an untracked one under include_untracked=False -- cannot
    # keep a previous model's vector and be re-persisted next to this model's.
    _strip_embeddings(labels)

    _, _, n_attached, embedding_dim = embed_labels(
        model_dir,
        labels,
        device=device,
        batch_size=batch_size,
        include_untracked=inc_untracked,
    )
    if n_attached == 0:
        raise EmbeddingInputError(f"No detections found in {source_name} to embed.")

    if tracking:
        # WF2: track on the freshly-attached vectors, then write the tracked .slp.
        # apply_tracking re-assigns sio.Track from scratch (any prior tracks are
        # overwritten); it emits Tracks only (no global sio.Identity — a track name
        # is not a global animal identity).
        from sleap_nn.inference.tracking import apply_tracking

        logger.info(
            f"Attached {n_attached} embeddings (dim={embedding_dim}); "
            f"{_describe_association(tracker_config)}."
        )
        # The input's lineage as it was BEFORE tracking: tracking works in place
        # and replaces (or removes) its `provenance["tracking"]` record.
        input_provenance = dict(getattr(labels, "provenance", None) or {})
        tracked = apply_tracking(labels, tracker_config)
        # save_embeddings controls whether the vectors persist in the tracked .slp;
        # "none" -> tracks only, so strip the attached vectors (belt-and-braces with
        # the explicit save_embedding_vectors flag below).
        persist_vectors = save_embeddings == "slp"
        if not persist_vectors:
            _strip_embeddings(tracked)
        tracked.provenance = _embedding_provenance(
            tracked,
            model_dir,
            data_path,
            start_time=start_time,
            device=device,
            batch_size=batch_size,
            save_embeddings=save_embeddings,
            n_attached=n_attached,
            embedding_dim=embedding_dim,
            tracker_config=tracker_config,
            input_provenance=input_provenance,
        )
        # #536 flipped the save_slp default to False; be explicit either way. Identity
        # links (sio.Track) always persist regardless of this flag.
        # `restore_original_videos=False` by default, matching every other writer in
        # the repo (`save_predictions` / `--restore_source_videos`): a `.pkg.slp`
        # input already carries its pixels, and sleap-io's own default (True) would
        # point the output at a pre-embedding source video that is often absent --
        # so `lf.image` on the tracked output raised FileNotFoundError.
        with explain_unlabeled_points():
            sio.save_slp(
                tracked,
                output_path,
                embed=False,
                restore_original_videos=restore_source_videos,
                save_embedding_vectors=persist_vectors,
                **slp_save_kwargs(**save_options, embeds_frames=False),
            )
        logger.info(f"Wrote tracked labels to {output_path}")
        return output_path

    # Non-tracking: the .slp of attached vectors IS the output. The embedding model
    # produces appearance vectors, not identities. Any ``sio.Identity`` already on the
    # input labels passes through untouched; we do NOT fabricate identities from track
    # names (a track/class name is not a global animal identity). Both Instance and
    # SegmentationMask (owner_type=3, sleap-io#527) embeddings persist here.
    labels.provenance = _embedding_provenance(
        labels,
        model_dir,
        data_path,
        start_time=start_time,
        device=device,
        batch_size=batch_size,
        save_embeddings=save_embeddings,
        n_attached=n_attached,
        embedding_dim=embedding_dim,
    )
    # This path exists to persist the vectors, so opt in explicitly (#536 default flip).
    # See the tracked save above for why `restore_original_videos` defaults to False.
    with explain_unlabeled_points():
        sio.save_slp(
            labels,
            output_path,
            embed=False,
            restore_original_videos=restore_source_videos,
            save_embedding_vectors=True,
            **slp_save_kwargs(**save_options, embeds_frames=False),
        )
    logger.info(
        f"Attached {n_attached} embeddings (dim={embedding_dim}) and wrote "
        f"{output_path}"
    )
    return output_path


def _source_suffix(data_path) -> str:
    """Lower-cased file suffix of a local path or URL (query string ignored).

    ``Path('https://h/x.slp?sig=abc').suffix`` is ``'.slp?sig=abc'``, so a signed
    URL to a ``.slp`` was rejected as "not a .slp".
    """
    from urllib.parse import urlparse

    s = str(data_path)
    parsed = urlparse(s)
    # A one-letter "scheme" is a Windows drive (C:\\...), not a URL.
    path = parsed.path if len(parsed.scheme) > 1 else s
    return Path(path).suffix.lower()


def _default_output_path(data_path, tracking: bool) -> str:
    """``<data_path>.tracked.slp`` / ``<data_path>.embeddings.slp``.

    A URL cannot be written next to, so a remote input names its output after the
    URL's file name in the current directory (the ``sleap-nn predict`` convention).
    """
    from urllib.parse import urlparse

    kind = "tracked" if tracking else "embeddings"
    s = str(data_path)
    parsed = urlparse(s)
    if len(parsed.scheme) > 1:
        s = Path(parsed.path).name or "predictions"
    return f"{s}.{kind}.slp"


def _describe_association(tracker_config) -> str:
    """Say what the tracker will associate detections by, for the run log.

    The log used to claim "tracking by appearance (cosine similarity)" whatever
    ``--features`` said, so a ``--features keypoints`` run reported appearance
    tracking while scoring by OKS. The geometric score itself may still be
    re-resolved by ``apply_tracking`` (single-node / mask detections), which logs
    that resolution.
    """
    # Identity linking (after either tracker family, requested by an option or
    # through `mot_params`) reads the tracked carrier's vectors too.
    linking = (
        "; identity linking reads the tracked carrier's vectors where present"
        if tracker_config.runs_linking
        else ""
    )
    if tracker_config.is_mot:
        name = tracker_config.tracker
        if tracker_config.requires_vectors:
            return (
                f"tracking with {name} by geometry and appearance (appearance "
                f"inside the geometric gate){linking}"
            )
        return f"tracking with {name} by geometry alone" + (
            linking or "; the appearance vectors are not used"
        )
    features = tracker_config.features
    weight = tracker_config.appearance_weight or 0.0
    if features == "embeddings":
        return (
            "tracking by appearance alone "
            f"(scoring_method={tracker_config.scoring_method!r}){linking}"
        )
    if weight:
        return (
            "tracking by geometry blended with appearance "
            f"(appearance_weight={weight}){linking}"
        )
    return f"tracking by geometry alone (features={features!r})" + (
        linking or "; the appearance vectors are not used for association"
    )


def _embedding_provenance(
    labels: sio.Labels,
    model_dir,
    data_path,
    *,
    start_time: datetime,
    device: str,
    batch_size: int,
    save_embeddings: str,
    n_attached: int,
    embedding_dim: int,
    tracker_config: Optional["TrackerConfig"] = None,  # noqa: F821
    input_provenance: Optional[dict] = None,
) -> dict:
    """Provenance for an embedding-route output ``.slp``.

    The embedding routes wrote NO provenance -- an output carried only sleap-io's
    ``filename`` -- so they dropped the lineage #728 established for ``predict``
    (which records the model paths, the resolved crop geometry, versions and
    timings) and the tracking parameters the retrack route records. Reuses
    :func:`~sleap_nn.inference.provenance.build_inference_provenance` rather than
    inventing a second schema, so a re-ID output is inspectable the same way every
    other prediction output is.

    ``inference_params`` carries the geometry read off the TRAINED config, which is
    the load-bearing detail for this route: the crops must match training exactly,
    and the CLI rejects overriding them.

    ``input_provenance`` is the input's provenance snapshot taken BEFORE tracking
    (tracking works in place); when omitted, ``labels.provenance`` is the input's.
    """
    from omegaconf import OmegaConf

    from sleap_nn.inference.loaders import _load_training_config
    from sleap_nn.inference.provenance import (
        build_inference_provenance,
        carry_tracking_record,
    )

    params: dict = {
        "batch_size": batch_size,
        "save_embeddings": save_embeddings,
        "embeddings_attached": n_attached,
        "embedding_dim": embedding_dim,
    }
    try:
        cfg, _ = _load_training_config(model_dir)
        # Record the EFFECTIVE geometry, resolving the same defaults `embed_labels`
        # resolves -- provenance is meant to say what the crops actually were, and a
        # config that simply omits `crop_centering` still cropped somehow.
        # `max_height`/`max_width` stay `None` when unset, which genuinely means "no
        # size-matching", and `build_inference_provenance` drops the null.
        for key, fallback in (
            ("crop_size", None),
            ("max_height", None),
            ("max_width", None),
            ("crop_centering", "auto"),
        ):
            value = OmegaConf.select(
                cfg, f"data_config.preprocessing.{key}", default=None
            )
            params[key] = fallback if value is None else value
        # Embedding crops are never rescaled (the configured `scale` is ignored at
        # training and inference alike), so the effective scale is always 1.0.
        params["scale"] = 1.0
    except Exception:  # noqa: BLE001 -- provenance must never fail a run
        pass

    tracking_params = None
    if tracker_config is not None:
        from sleap_nn.inference.tracking import tracker_config_params

        tracking_params = tracker_config_params(tracker_config)

    provenance = build_inference_provenance(
        model_paths=[str(model_dir)],
        model_type="embedding",
        start_time=start_time,
        end_time=datetime.now(),
        input_labels=labels,
        input_provenance=input_provenance,
        input_path=data_path,
        frames_processed=len(labels.labeled_frames),
        inference_params=params,
        tracking_params=tracking_params,
        device=device,
    )
    # Keep the record a MOT / identity-linking run wrote on the (tracked) labels.
    return carry_tracking_record(provenance, labels, tracker_config)


def _strip_embeddings(labels: sio.Labels) -> None:
    """Drop the re-ID appearance embedding from a labels' detections in place.

    Used before embedding (so no detection keeps a vector from a previous model),
    and when ``--tracking`` runs on an ``embedding`` model with
    ``save_embeddings="none"`` (the default): the vectors are attached only so the
    tracker can consume them, and are removed before the tracked ``.slp`` is written
    (tracks only). Both pose (``lf.instances``) and mask (``lf.masks``) carriers hold a
    single ``identity_embedding`` slot (sleap-io #535).
    """
    for lf in labels.labeled_frames:
        for inst in lf.instances:
            inst.identity_embedding = None
        for m in getattr(lf, "masks", None) or []:
            m.identity_embedding = None
