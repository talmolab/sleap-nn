"""Entry point for sleap_nn training."""

from loguru import logger
from pathlib import Path
from datetime import datetime
from time import time
from omegaconf import DictConfig, OmegaConf
from typing import Any, Dict, Optional, List, Tuple, Union
import sleap_io as sio
import sleap_nn
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.training.model_trainer import ModelTrainer
from sleap_nn.evaluation import run_evaluation
from sleap_nn.config.get_config import (
    get_trainer_config,
    get_model_config,
    get_data_config,
)
from sleap_nn.config.utils import get_model_type_from_cfg
from sleap_nn.data import skeleton_pool
from sleap_nn.system_info import get_startup_info_string


def _oks_run_evaluation_overrides(config: DictConfig) -> Dict[str, Any]:
    """Config-driven ``run_evaluation`` overrides for the standard OKS eval path.

    Forwards ``trainer_config.eval.oks_stddev``/``oks_scale`` -- the same
    values ``EpochEndEvaluationCallback`` uses for the per-epoch OKS eval
    (``model_trainer.py``) -- so the post-training ``metrics.<split>.npz``
    isn't silently computed with ``run_evaluation``'s hardcoded defaults
    (0.025 / ``None``) instead of what the user configured.

    Deliberately does NOT forward ``trainer_config.eval.match_threshold``:
    that shared config field's own default (50.0) is a centroid-mode PIXEL
    distance, not a valid OKS threshold, and ``EpochEndEvaluationCallback``
    doesn't forward it either for this same OKS eval path.
    """
    overrides: Dict[str, Any] = {}
    oks_stddev = OmegaConf.select(
        config, "trainer_config.eval.oks_stddev", default=None
    )
    if oks_stddev is not None:
        overrides["oks_stddev"] = oks_stddev
    oks_scale = OmegaConf.select(config, "trainer_config.eval.oks_scale", default=None)
    if oks_scale is not None:
        overrides["oks_scale"] = oks_scale
    oks_sigmas = OmegaConf.select(
        config, "trainer_config.eval.oks_sigmas", default=None
    )
    if oks_sigmas is not None:
        overrides["oks_sigmas"] = (
            OmegaConf.to_container(oks_sigmas)
            if OmegaConf.is_config(oks_sigmas)
            else oks_sigmas
        )
    if OmegaConf.select(config, "trainer_config.eval.coco_metrics", default=False):
        overrides["coco_metrics"] = True
    norm_scale = OmegaConf.select(
        config, "trainer_config.eval.norm_scale", default=None
    )
    if norm_scale is not None:
        overrides["norm_scale"] = norm_scale
        for key in ("missing_error", "pad_frac", "bootstrap", "bootstrap_by"):
            value = OmegaConf.select(
                config, f"trainer_config.eval.norm_{key}", default=None
            )
            if value is not None:
                overrides[f"norm_{key}"] = value
    return overrides


def _post_training_predict_kwargs(config: DictConfig, model_type: str) -> dict:
    """Prediction settings for the post-training eval of a keypoint model.

    ``peak_threshold`` 0.2 by default. With ``trainer_config.eval.coco_metrics``,
    top-down models predict under the COCO protocol instead: every keypoint is
    kept (``peak_threshold`` 0, as COCOeval scores a missing keypoint as a miss)
    and instances are rescored as mmpose does (stage-1 score x mean keypoint score
    above 0.2), so ``coco.*`` is comparable with published numbers.
    """
    from sleap_nn.inference.filters import FilterConfig

    coco = OmegaConf.select(config, "trainer_config.eval.coco_metrics", default=False)
    if coco and model_type in ("centered_instance", "multi_class_topdown"):
        return {
            "peak_threshold": 0.0,
            "filter_config": FilterConfig(rescore_keypoint_threshold=0.2),
        }
    return {"peak_threshold": 0.2}


# Post-training eval runs the held-out splits first, so their metrics land even
# if a long train-split prediction is stopped.
_POST_TRAIN_SPLIT_ORDER = ("val", "test", "train")

# Top-down crop models validate on batches of crops, so their validation batch
# size says nothing about how many whole frames fit in a prediction batch.
_CROP_MODEL_TYPES = (
    "centered_instance",
    "multi_class_topdown",
    "centered_instance_segmentation",
)

_TRAINING_TO_PREDICT_PRECISION = {
    "bf16-mixed": "bf16",
    "bf16-true": "bf16",
    "bf16": "bf16",
    "16-mixed": "fp16",
    "16-true": "fp16",
    "16": "fp16",
}


def _post_train_predict_settings(config: DictConfig, model_type: str) -> dict:
    """``batch_size`` and ``precision`` for the post-training predictions.

    ``trainer_config.eval.post_train_batch_size`` /
    ``post_train_precision`` when set. Otherwise the validation batch size (4 for
    the crop-based top-down models) and the training precision, so prediction
    runs as the validation steps did: a ``bf16-mixed`` model predicts under bf16
    autocast instead of strict fp32.
    """
    batch_size = OmegaConf.select(
        config, "trainer_config.eval.post_train_batch_size", default=None
    )
    if batch_size is None:
        batch_size = (
            4
            if model_type in _CROP_MODEL_TYPES
            else OmegaConf.select(
                config, "trainer_config.val_data_loader.batch_size", default=None
            )
            or 4
        )
    precision = OmegaConf.select(
        config, "trainer_config.eval.post_train_precision", default=None
    )
    if precision is None:
        training_precision = OmegaConf.select(
            config, "trainer_config.precision", default="32"
        )
        precision = _TRAINING_TO_PREDICT_PRECISION.get(str(training_precision), "32")
    return {"batch_size": int(batch_size), "precision": str(precision)}


def _post_train_precision_on_device(
    config: DictConfig, precision: str, device: Any
) -> str:
    """``precision`` to pass to the post-training predictions on ``device``.

    Autocast runs on CUDA only, and `predict` warns when a precision other than
    ``"32"`` is asked for elsewhere. A precision that merely follows
    ``trainer_config.precision`` was not asked for, so off CUDA it is passed as
    ``"32"`` (the same fp32 predictions, without the warning). One set in
    ``trainer_config.eval.post_train_precision`` is passed on as it is.
    """
    import torch

    asked = OmegaConf.select(
        config, "trainer_config.eval.post_train_precision", default=None
    )
    if asked is None and torch.device(str(device)).type != "cuda":
        return "32"
    return precision


def _post_train_progress(d_name: str, interval: float = 60.0):
    """A ``predict`` progress callback that logs frames, rate and ETA.

    Logs at most once per ``interval`` seconds, plus once at the end, so a
    multi-hour prediction of a large split is visible in the training log.
    """
    start = time()
    last = [start]

    def callback(done: int, total: int) -> None:
        now = time()
        if done < total and now - last[0] < interval:
            return
        last[0] = now
        rate = done / max(now - start, 1e-9)
        eta = (total - done) / rate / 60 if rate > 0 and total >= done else 0.0
        logger.info(
            f"Predicting `{d_name}`: {done}/{total} frames "
            f"({rate:.1f} frames/s, ETA {eta:.1f} min)"
        )

    return callback


def _post_train_file_nodes(
    trainer: ModelTrainer, d_name: str, gt: sio.Labels
) -> Optional[List[str]]:
    """The model nodes one post-training split file is predicted and scored on.

    A model trained on files with different skeletons (e.g. one prefixed node set
    per dataset, merged into one head) predicts each file with only that file's
    nodes, as the epoch-end evaluation scores it: a val file's
    :class:`~sleap_nn.training.callbacks.ValFile` nodes (the file's model nodes,
    narrowed by ``trainer_config.eval.file_nodes``), and for any other file the
    model nodes its skeletons hold. Predicting every node instead failed against
    the file's own skeleton ("cannot reshape array of size 604 ...").

    Args:
        trainer: The trained :class:`ModelTrainer`.
        d_name: The split file's name, ``"<split>.<index>"`` (``"val.0"``).
        gt: The split file's ground truth.

    Returns:
        The node names in model order, or ``None`` when the file is scored on
        every model node (the single-skeleton case: nothing to filter).

    Raises:
        ValueError: If the file's skeleton holds no model node.
    """
    model_nodes = list(trainer.skeletons[0].node_names)
    split, _, index = d_name.partition(".")
    nodes = None
    if split == "val":
        files = trainer._val_files()
        if files is not None and int(index) < len(files):
            nodes = list(files[int(index)].node_names)
    if nodes is None:
        own = skeleton_pool.own_node_set(gt, trainer.config)
        nodes = [n for n in model_nodes if n in own]
    if not nodes:
        raise ValueError(f"`{d_name}` has no model node to score.")
    return None if len(nodes) == len(model_nodes) else nodes


def _labels_on_nodes(labels: sio.Labels, nodes: List[str]) -> sio.Labels:
    """``labels`` (edited in place) with only ``nodes``, in that order, per skeleton.

    The ground truth a node-filtered prediction is scored against: the evaluator
    pairs points by index, so both sides need the same nodes in the same order.
    """
    keep = set(nodes)
    for skeleton in list(labels.skeletons):
        drop = [n for n in skeleton.node_names if n not in keep]
        if drop:
            labels.remove_nodes(drop, skeleton=skeleton)
        order = [n for n in nodes if n in set(skeleton.node_names)]
        if skeleton.node_names != order:
            labels.reorder_nodes(order, skeleton=skeleton)
    return labels


def _subsample_labels(
    path: str, max_frames: int, seed: Optional[int], d_name: str
) -> Union[str, sio.Labels]:
    """``max_frames`` random labeled frames of ``path``, or ``path`` if it has fewer.

    The frames keep their file order. The subset shares the loaded frames and
    videos (no copy) and is used both as the prediction source and as the ground
    truth, so evaluation scores only the frames that were predicted.
    """
    import numpy as np

    labels = sio.load_slp(path)
    n_frames = len(labels.labeled_frames)
    if max_frames >= n_frames:
        return path
    rng = np.random.default_rng(0 if seed is None else seed)
    inds = np.sort(rng.choice(n_frames, size=max_frames, replace=False))
    logger.info(
        f"Post-training eval of `{d_name}` on {max_frames} random frames of "
        f"{n_frames} (trainer_config.eval.post_train_max_train_frames)."
    )
    return labels.extract(inds.tolist(), copy=False)


def _run_centroid_split_eval(
    config: DictConfig,
    d_name: str,
    path: Union[str, sio.Labels],
    run_path: Path,
    pred_path: Path,
    metrics_path: Path,
    device: str,
    predict_kwargs: Optional[dict] = None,
):
    """Run post-training eval for a single split of a centroid-only model.

    Centroid-only models use the NEW inference flow
    (``sleap_nn.inference.run.predict``), which collapses a multi-node skeleton
    to a single ``centroid`` node, and centroid-mode evaluation
    (``run_evaluation(match_method="centroid", ...)``). The centroid metrics
    dict only has ``detection_metrics`` + ``distance_metrics`` (no
    ``voc_metrics``/``mOKS``/``pck``/``visibility`` keys), so every access here
    is guarded and the OKS mAP line is intentionally NOT logged.

    Args:
        config: Training configuration.
        d_name: Split name, e.g. ``"train.0"``/``"val.0"``/``"test.0"``.
        path: Path to the ground-truth ``.slp`` for this split, or the GT
            ``Labels`` themselves (a subset of the train frames).
        run_path: The ``<ckpt_dir>/<run_name>`` directory (the centroid model).
        pred_path: Output path for the predicted ``.slp``.
        metrics_path: Output path for the saved metrics ``.npz``.
        device: Torch device string to run inference on.
        predict_kwargs: Extra ``predict`` arguments (``batch_size``,
            ``precision``, ``progress_callback``); see
            ``_post_train_predict_settings``.

    Returns:
        The metrics dict returned by ``run_evaluation`` (centroid mode), or
        ``None`` if there were no predicted frames (eval skipped).
    """
    # Lazy import of the NEW inference flow (centroid-only standalone path).
    from sleap_nn.inference.run import predict as predict_new

    # NOTE: the new predict has NO `make_labels` param (it hardcodes
    # make_labels=True) and takes `source` positionally (not data_path=).
    pred_labels = predict_new(
        path,
        model_paths=[run_path],
        centroid_only=True,
        peak_threshold=0.2,
        device=device,
        output_path=pred_path,
        **(predict_kwargs or {}),
    )

    if not len(pred_labels):
        logger.info(
            f"Skipping eval on `{d_name}` dataset as there are no labeled frames..."
        )
        return None

    # Anchor part defining the centroid's meaning (#586). Guard the access in
    # case the head config is missing/partial.
    anchor_part = OmegaConf.select(
        config, "model_config.head_configs.centroid.confmaps.anchor_part", default=None
    )
    # ... and how it is derived, so the metric scores the model against the same
    # centroid definition it was trained on.
    centroid_method = OmegaConf.select(
        config,
        "model_config.head_configs.centroid.confmaps.centroid_method",
        default=None,
    )
    centroid_fallback = OmegaConf.select(
        config,
        "model_config.head_configs.centroid.confmaps.centroid_fallback",
        default=None,
    )
    if anchor_part is not None and not isinstance(anchor_part, str):
        # A list of anchors (experimental): this file's GT centroids use its first
        # labeled anchor, as in training.
        path = path if isinstance(path, sio.Labels) else sio.load_slp(path)
        anchor_part = skeleton_pool.file_anchor_part(path, anchor_part)
        if anchor_part is None:
            logger.info(
                f"Skipping eval on `{d_name}`: the file labels none of the "
                "anchor_part nodes, so it has no centroid target."
            )
            return None
    # Pixel match threshold from the eval config if present, else 50.0.
    match_threshold = OmegaConf.select(
        config, "trainer_config.eval.match_threshold", default=None
    )
    if match_threshold is None:
        match_threshold = 50.0

    try:
        metrics = run_evaluation(
            ground_truth_path=path,
            predicted_path=pred_path.as_posix(),
            match_method="centroid",
            anchor_part=anchor_part,
            centroid_method=centroid_method,
            centroid_fallback=centroid_fallback,
            match_threshold=match_threshold,
            save_metrics=metrics_path.as_posix(),
        )
    except Exception as e:  # noqa: BLE001 — eval is best-effort post-training.
        # e.g. "Empty Frame Pairs" when GT and predictions don't pair (a weak
        # model, or centroid-only GT the matcher can't align). Don't abort a
        # training run that already produced a checkpoint.
        logger.warning(f"Skipping centroid eval on `{d_name}`: {e}")
        return None

    # Centroid metrics: detection_metrics + distance_metrics only. Guard every
    # key access (no oks_voc.* / mOKS / pck / visibility keys exist here).
    det = metrics.get("detection_metrics", {}) if metrics is not None else {}
    dist = metrics.get("distance_metrics", {}) if metrics is not None else {}
    logger.info(f"---------Evaluation on `{d_name}` dataset (centroid)---------")
    logger.info(f"Detection precision: {det.get('precision')}")
    logger.info(f"Detection recall: {det.get('recall')}")
    logger.info(f"Detection f1: {det.get('f1')}")
    logger.info(f"Average distance: {dist.get('avg')}")
    logger.info(f"p90 dist: {dist.get('p90')}")
    logger.info(f"p50 dist: {dist.get('p50')}")

    return metrics


def _run_segmentation_split_eval(
    config: DictConfig,
    d_name: str,
    path: Union[str, sio.Labels],
    run_path: Path,
    pred_path: Path,
    metrics_path: Path,
    device: str,
    match_method: str = "mask",
    predict_kwargs: Optional[dict] = None,
):
    """Run post-training eval for a single split of a segmentation model.

    ``bottomup_segmentation`` / ``centered_instance_segmentation`` models predict
    per-instance masks (not keypoints), so they use the NEW inference flow
    (``sleap_nn.inference.run.predict``, which auto-detects the segmentation
    model) and mask-IoU evaluation (``run_evaluation(match_method="mask")``).
    ``semantic_segmentation`` predicts ONE whole-frame foreground mask per frame,
    so it uses the matching-free ``run_evaluation(match_method="semantic")``
    (whole-frame fg IoU / clDice / boundary-IoU). ``match_method`` selects between
    them. The mask metrics dict has ``detection_metrics`` (IoU-matched
    precision/recall/F1) + ``mask_metrics`` (mean IoU) only — no
    ``voc_metrics``/``mOKS``/``pck``/``visibility`` keys — so every access is
    guarded and the OKS mAP line is intentionally NOT logged. Semantic mode
    populates ``semantic_metrics`` instead; both are handled below.

    Post-training eval is best-effort: a weak model that predicts no masks (so
    no frames pair) is logged and skipped rather than aborting the run.

    Args:
        config: Training configuration.
        d_name: Split name, e.g. ``"train.0"``/``"val.0"``/``"test.0"``.
        path: Path to the ground-truth ``.slp`` for this split, or the GT
            ``Labels`` themselves (a subset of the train frames).
        run_path: The ``<ckpt_dir>/<run_name>`` directory (the seg model).
        pred_path: Output path for the predicted ``.slp``.
        metrics_path: Output path for the saved metrics ``.npz``.
        device: Torch device string to run inference on.
        predict_kwargs: Extra ``predict`` arguments; see
            ``_post_train_predict_settings``.
        match_method: ``"mask"`` (per-instance mask-IoU, for
            ``bottomup_segmentation`` / ``centered_instance_segmentation``) or
            ``"semantic"`` (matching-free whole-frame foreground IoU/clDice, for
            ``semantic_segmentation``). Default ``"mask"``.

    Returns:
        The metrics dict returned by ``run_evaluation`` (mask or semantic mode),
        or ``None`` if there were no predicted frames / no matched frames (eval
        skipped).
    """
    # Lazy import of the NEW inference flow (segmentation auto-detected).
    from sleap_nn.inference.run import predict as predict_new

    pred_labels = predict_new(
        path,
        model_paths=[run_path],
        peak_threshold=0.2,
        device=device,
        output_path=pred_path,
        **(predict_kwargs or {}),
    )

    if not len(pred_labels):
        logger.info(
            f"Skipping eval on `{d_name}` dataset as there are no predicted masks..."
        )
        return None

    # IoU match threshold for masks must lie in (0, 1]. The shared
    # `trainer_config.eval.match_threshold` defaults to 50.0 (a centroid PIXEL
    # distance), which is never a valid IoU and would reject every mask, so we
    # fall back to 0.5 unless the user explicitly set a value in the IoU range.
    match_threshold = OmegaConf.select(
        config, "trainer_config.eval.match_threshold", default=None
    )
    if match_threshold is None or not (0.0 < float(match_threshold) <= 1.0):
        match_threshold = 0.5

    try:
        metrics = run_evaluation(
            ground_truth_path=path,
            predicted_path=pred_path.as_posix(),
            match_method=match_method,
            match_threshold=match_threshold,
            save_metrics=metrics_path.as_posix(),
        )
    except Exception as e:  # noqa: BLE001 — eval is best-effort post-training.
        logger.warning(f"Skipping segmentation eval on `{d_name}`: {e}")
        return None

    if match_method == "semantic":
        # Whole-frame foreground: matching-free IoU / clDice / boundary-IoU only.
        sm = metrics.get("semantic_metrics", {}) if metrics is not None else {}
        logger.info(
            f"---------Evaluation on `{d_name}` dataset (semantic segmentation)-------"
        )
        logger.info(f"Frames scored (non-empty GT fg): {sm.get('n_frames')}")
        logger.info(f"Mean foreground IoU: {sm.get('mean_iou')}")
        logger.info(f"Mean clDice (centerline): {sm.get('mean_cldice')}")
        logger.info(f"Mean boundary IoU: {sm.get('mean_boundary_iou')}")
        if (
            d_name.startswith("test")
            and config.trainer_config.use_wandb
            and metrics is not None
        ):
            import wandb

            if wandb.run is not None:
                for key, value in {
                    f"eval/{d_name}/fg_mean_iou": sm.get("mean_iou"),
                    f"eval/{d_name}/fg_mean_cldice": sm.get("mean_cldice"),
                    f"eval/{d_name}/fg_mean_boundary_iou": sm.get("mean_boundary_iou"),
                }.items():
                    wandb.run.summary[key] = value
        return metrics

    # Mask metrics: detection_metrics + mask_metrics + mask_voc_metrics. Guard
    # every access.
    det = metrics.get("detection_metrics", {}) if metrics is not None else {}
    mm = metrics.get("mask_metrics", {}) if metrics is not None else {}
    mvoc = metrics.get("mask_voc_metrics", {}) if metrics is not None else {}
    logger.info(f"---------Evaluation on `{d_name}` dataset (segmentation)---------")
    logger.info(f"Detection precision: {det.get('precision')}")
    logger.info(f"Detection recall: {det.get('recall')}")
    logger.info(f"Detection f1: {det.get('f1')}")
    logger.info(f"Mean mask IoU (matched/TP): {mm.get('mean_iou')}")
    logger.info(f"Mean mask IoU (all GT, miss-penalized): {mm.get('mean_iou_all_gt')}")
    logger.info(f"mask IoU p50: {mm.get('p50')}")
    logger.info(f"Panoptic Quality (PQ): {mm.get('pq')}")
    logger.info(f"Mean boundary IoU: {mm.get('mean_boundary_iou')}")
    logger.info(f"Mask mAP @[.5:.95]: {mvoc.get('mask_voc.mAP')}")
    logger.info(f"Mask AP50: {mvoc.get('mask_voc.AP50')}")
    logger.info(f"Mask AP75: {mvoc.get('mask_voc.AP75')}")
    logger.info(f"Mask AR @[.5:.95]: {mvoc.get('mask_voc.AR')}")
    logger.info(
        f"Fragmentation (over/under): {mm.get('oversegmentation')}/"
        f"{mm.get('undersegmentation')}"
    )

    # Log test metrics to wandb summary (mirrors the keypoint OKS path).
    if (
        d_name.startswith("test")
        and config.trainer_config.use_wandb
        and metrics is not None
    ):
        import wandb

        if wandb.run is not None:
            for key, value in {
                f"eval/{d_name}/mask_mean_iou": mm.get("mean_iou"),
                f"eval/{d_name}/mask_mean_iou_all_gt": mm.get("mean_iou_all_gt"),
                f"eval/{d_name}/mask_pq": mm.get("pq"),
                f"eval/{d_name}/mask_boundary_iou": mm.get("mean_boundary_iou"),
                f"eval/{d_name}/mask_mAP": mvoc.get("mask_voc.mAP"),
                f"eval/{d_name}/mask_AP50": mvoc.get("mask_voc.AP50"),
                f"eval/{d_name}/mask_AP75": mvoc.get("mask_voc.AP75"),
                f"eval/{d_name}/mask_AR": mvoc.get("mask_voc.AR"),
                # Primary per-size AP uses dataset-relative percentile buckets.
                f"eval/{d_name}/mask_AP_small": mvoc.get("mask_voc.AP_small"),
                f"eval/{d_name}/mask_AP_medium": mvoc.get("mask_voc.AP_medium"),
                f"eval/{d_name}/mask_AP_large": mvoc.get("mask_voc.AP_large"),
                # COCO fixed-cutoff per-size AP, for cross-dataset comparison.
                f"eval/{d_name}/mask_AP_small_coco": mvoc.get("mask_voc.coco.AP_small"),
                f"eval/{d_name}/mask_AP_medium_coco": mvoc.get(
                    "mask_voc.coco.AP_medium"
                ),
                f"eval/{d_name}/mask_AP_large_coco": mvoc.get("mask_voc.coco.AP_large"),
                f"eval/{d_name}/oversegmentation": mm.get("oversegmentation"),
                f"eval/{d_name}/undersegmentation": mm.get("undersegmentation"),
                f"eval/{d_name}/detection_precision": det.get("precision"),
                f"eval/{d_name}/detection_recall": det.get("recall"),
                f"eval/{d_name}/detection_f1": det.get("f1"),
            }.items():
                wandb.run.summary[key] = value

    return metrics


def _run_bbox_split_eval(
    config,
    d_name: str,
    path: Union[str, sio.Labels],
    run_path: Path,
    pred_path: Path,
    metrics_path: Path,
    device: str,
    predict_kwargs: Optional[dict] = None,
):
    """Run post-training eval for a single split of a ``bbox_*`` detector.

    Predicts with the NEW inference flow (the detector is auto-detected from its
    run dir) at a low score threshold so COCO AP sees the whole precision-recall
    curve, then scores the boxes with ``run_evaluation(match_method="bbox")``. GT
    files without boxes get them derived from their poses/masks with the model's
    own ``data_config.bbox_padding``. Best-effort: a model predicting no boxes is
    logged and skipped. Metrics (and the inference throughput) go to the wandb
    summary as ``eval/<split>/bbox_*``.

    Returns:
        The metrics dict, or ``None`` if eval was skipped.
    """
    import time

    from sleap_nn.inference.run import predict as predict_new

    start = time.perf_counter()
    pred_labels = predict_new(
        path,
        model_paths=[run_path],
        peak_threshold=0.05,
        device=device,
        output_path=pred_path,
        **(predict_kwargs or {}),
    )
    elapsed = time.perf_counter() - start
    if not len(pred_labels) or not any(len(lf.bboxes) for lf in pred_labels):
        logger.info(
            f"Skipping eval on `{d_name}` dataset as there are no predicted boxes..."
        )
        return None
    try:
        metrics = run_evaluation(
            ground_truth_path=path,
            predicted_path=pred_path.as_posix(),
            match_method="bbox",
            save_metrics=metrics_path.as_posix(),
            bbox_source=OmegaConf.select(
                config, "data_config.bbox_source", default="auto"
            ),
            bbox_padding=float(
                OmegaConf.select(config, "data_config.bbox_padding", default=0.0)
            ),
            ignore_box_category=OmegaConf.select(
                config, "data_config.ignore_box_category", default=None
            ),
            ignore_box_min_cover=float(
                OmegaConf.select(
                    config, "data_config.ignore_box_min_cover", default=0.5
                )
            ),
        )
    except Exception as e:  # noqa: BLE001 — eval is best-effort post-training.
        logger.warning(f"Skipping bbox eval on `{d_name}`: {e}")
        return None
    if metrics is None:
        return None
    metrics["predict_fps"] = len(pred_labels) / elapsed if elapsed > 0 else None
    from sleap_nn.evaluation import _write_metrics

    _write_metrics(metrics_path, metrics)

    logger.info(f"---------Evaluation on `{d_name}` dataset (bbox detection)---------")
    for key in ("bbox_mAP", "bbox_AP50", "bbox_AP75", "bbox_AR", "bbox_f1"):
        logger.info(f"{key}: {metrics.get(key)}")
    if config.trainer_config.use_wandb:
        import wandb

        if wandb.run is not None:
            from sleap_nn.evaluation import BBOX_EVAL_LOG_KEYS

            for key in BBOX_EVAL_LOG_KEYS + ("predict_fps",):
                wandb.run.summary[f"eval/{d_name}/{key}"] = metrics.get(key)
    return metrics


def _run_embedding_split_eval(
    config: DictConfig,
    d_name: str,
    path: Union[str, sio.Labels],
    run_path: Path,
    metrics_path: Path,
    device: str,
):
    """Run post-training retrieval eval for a single split of an embedding model.

    The ``embedding`` (re-ID) model is skeleton-less: it emits per-mask appearance
    vectors, not keypoints/masks, so it cannot use the keypoint/seg eval paths.
    Instead embed the detections in ``path`` via the embedding inference kernel
    (:func:`sleap_nn.inference.embedding.embed_labels_for_eval`) and compute
    leave-self-out retrieval / verification / kNN over the split's own identities.
    The detections and their identity groups are the ones the per-epoch
    ``EmbeddingEvaluationCallback`` scores to select the checkpoint: the training
    config's ``track_names_are_global`` + ``positives.scope`` decide them (a per-video
    track name is one identity per video unless track names are global), and the
    grouping is the dataset's ``global_group_id``, not the track name. So the held-out
    **test** number is the headline for the same metric.

    Post-training eval is best-effort: a split with no detections to group, fewer than
    two crops, or fewer than two distinct identities is logged and skipped rather than
    aborting the run.

    Args:
        config: Training configuration.
        d_name: Split name, e.g. ``"train.0"``/``"val.0"``/``"test.0"``.
        path: Path to the ground-truth ``.slp`` for this split, or the GT
            ``Labels`` themselves (a subset of the train frames).
        run_path: The ``<ckpt_dir>/<run_name>`` directory (the embedding model).
        metrics_path: Output path for the saved metrics ``.npz``.
        device: Torch device string to run inference on.

    Returns:
        The retrieval metrics dict, or ``None`` if the split was skipped.
    """
    import json
    import numpy as np

    from sleap_nn.evaluation import (
        _metrics_to_json_safe,
        embedding_leave_self_out_eval,
    )
    from sleap_nn.inference.embedding import embed_labels_for_eval

    try:
        labels = path if isinstance(path, sio.Labels) else sio.load_slp(path)
        emb, group_ids = embed_labels_for_eval(
            run_path.as_posix(), labels, device=device
        )
    except Exception as e:  # noqa: BLE001 — eval is best-effort post-training.
        logger.warning(f"Skipping embedding eval on `{d_name}`: {e}")
        return None

    if emb.shape[0] < 2:
        logger.info(f"Skipping eval on `{d_name}` dataset: fewer than 2 embeddings.")
        return None
    _, y = np.unique(group_ids, return_inverse=True)
    if len(np.unique(y)) < 2:
        logger.info(
            f"Skipping eval on `{d_name}` dataset: fewer than 2 distinct identities."
        )
        return None

    metrics = embedding_leave_self_out_eval(emb, y)
    np.savez(metrics_path.as_posix(), **metrics)
    json_path = metrics_path.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(_metrics_to_json_safe(metrics), f)
    logger.info(f"---------Evaluation on `{d_name}` dataset (embedding)---------")
    logger.info(
        f"rank1={metrics['rank1']} mAP={metrics['mAP']} auc={metrics['auc']} "
        f"eer={metrics['eer']} knn_acc={metrics['knn_acc']} "
        f"(n={emb.shape[0]}, ids={len(np.unique(y))})"
    )

    # Log test metrics to wandb summary (mirrors the keypoint/seg eval paths).
    if d_name.startswith("test") and config.trainer_config.use_wandb:
        import wandb

        if wandb.run is not None:
            for key, value in metrics.items():
                wandb.run.summary[f"eval/{d_name}/{key}"] = value

    return metrics


def _is_volume_config(config: DictConfig) -> bool:
    """True for a `centered_volume` config.

    Reads the key without requiring the rest of the config, so incomplete configs still
    fail where they did before.
    """
    head = OmegaConf.select(
        config, "model_config.head_configs.centered_volume", default=None
    )
    return head is not None


def run_training(
    config: DictConfig,
    train_labels: Optional[List[sio.Labels]] = None,
    val_labels: Optional[List[sio.Labels]] = None,
    dry_run: bool = False,
):
    """Create ModelTrainer instance and start training.

    Args:
        config: Training configuration as a DictConfig.
        train_labels: List of Labels objects for training.
        val_labels: List of Labels objects for validation.
            If not provided, the labels will be loaded from paths in the config.
        dry_run: If True, run all setup plus one training and one validation
            batch on one batch of frames, check the run can write where it will
            (leaving nothing behind), and skip post-training evaluation. See
            `ModelTrainer.train`.
    """
    sleap_nn._use_training_rank(
        OmegaConf.select(config, "trainer_config.trainer_devices", default=None)
    )
    if dry_run and _is_volume_config(config):
        raise NotImplementedError(
            "--dry-run is not supported for `centered_volume` yet; train with a small "
            "trainer_config.max_epochs / train_steps_per_epoch instead."
        )
    if dry_run:
        logger.info(get_startup_info_string())
        trainer = ModelTrainer.get_model_trainer_from_config(
            config, train_labels=train_labels, val_labels=val_labels
        )
        trainer.train(dry_run=True)
        return

    start_train_time = time()
    start_timestamp = str(datetime.now())
    logger.info(f"Started training at: {start_timestamp}")
    logger.info(get_startup_info_string())

    if _is_volume_config(config):
        # Multi-camera volumetric model: its own data and loop, and no 2D
        # post-training evaluation (its validation numbers are logged in training).
        from sleap_nn.training.volume import train_volume

        trainer = train_volume(config, train_labels=train_labels, val_labels=val_labels)
        logger.info(
            f"Finished training at: {datetime.now()}; total training time: "
            f"{time() - start_train_time:.0f} secs"
        )
        if trainer.config.trainer_config.use_wandb:
            import wandb

            if wandb.run is not None:
                wandb.finish()
        return trainer

    # provide the labels as the train labels, val labels will be split from the train labels
    trainer = ModelTrainer.get_model_trainer_from_config(
        config, train_labels=train_labels, val_labels=val_labels
    )
    trainer.train()

    finish_timestamp = str(datetime.now())
    total_elapsed = time() - start_train_time
    logger.info(f"Finished training at: {finish_timestamp}")
    logger.info(f"Total training time: {total_elapsed} secs")

    rank = trainer.trainer.global_rank if trainer.trainer is not None else -1

    from sleap_nn.config.model_config import config_to_save

    logger.info(f"Training Config: {OmegaConf.to_yaml(config_to_save(trainer.config))}")

    if rank in [0, -1]:
        # run inference on val dataset
        if trainer.config.trainer_config.save_ckpt:
            run_path = (
                Path(trainer.config.trainer_config.ckpt_dir)
                / trainer.config.trainer_config.run_name
            )
            # One entry per saved GT file. There can be fewer val files than train
            # files (e.g. two train files and one val file), so count each split.
            split_paths = {
                split: [
                    (run_path / f"labels_gt.{split}.{index}.slp").as_posix()
                    for index in range(len(label_list))
                ]
                for split, label_list in (
                    ("train", trainer.train_labels),
                    ("val", trainer.val_labels),
                )
            }
            logger.info(f"Run path: {run_path.as_posix()}")

            # Handle test_file_path as either a string or list of strings
            test_file_path = OmegaConf.select(
                config, "data_config.test_file_path", default=None
            )
            if isinstance(test_file_path, str):
                split_paths["test"] = [test_file_path]
            elif test_file_path is not None:
                split_paths["test"] = list(test_file_path)

            # Held-out splits first; `post_train_splits` picks which ones run.
            post_train_splits = OmegaConf.select(
                trainer.config, "trainer_config.eval.post_train_splits", default=None
            )
            data_paths = {
                f"{split}.{index}": path
                for split in _POST_TRAIN_SPLIT_ORDER
                if post_train_splits is None or split in post_train_splits
                for index, path in enumerate(split_paths.get(split, []))
            }
            max_train_frames = OmegaConf.select(
                trainer.config,
                "trainer_config.eval.post_train_max_train_frames",
                default=None,
            )

            # Determine the model type once before the per-split eval loop so
            # centroid-only models can route to the NEW inference + centroid
            # evaluation flow (the legacy predictors path is not used for them).
            model_type = get_model_type_from_cfg(trainer.config)
            predict_settings = _post_train_predict_settings(trainer.config, model_type)
            logger.info(
                f"Post-training eval of {list(data_paths)} | "
                f"batch_size={predict_settings['batch_size']} | "
                f"precision={predict_settings['precision']}"
            )
            predict_settings["precision"] = _post_train_precision_on_device(
                trainer.config,
                predict_settings["precision"],
                trainer.trainer.strategy.root_device,
            )
            # TF32 matmuls (`float32_matmul_precision`) for the predictions too,
            # as during `fit`; restored after the eval.
            prev_matmul_precision = trainer._set_float32_matmul_precision()

            for d_name, path in data_paths.items():
                # d_name is now in format: "train.0", "val.0", "test.0", etc.
                pred_path = run_path / f"labels_pr.{d_name}.slp"
                metrics_path = run_path / f"metrics.{d_name}.npz"
                if d_name.startswith("train.") and max_train_frames is not None:
                    path = _subsample_labels(
                        path,
                        max_train_frames,
                        OmegaConf.select(
                            trainer.config, "trainer_config.seed", default=None
                        ),
                        d_name,
                    )
                predict_kwargs = {
                    **predict_settings,
                    "progress_callback": _post_train_progress(d_name),
                }

                if model_type == "embedding":
                    # Skeleton-less re-ID model: retrieval eval over appearance
                    # vectors (the held-out test split is the headline) instead of
                    # the keypoint OKS/distance path below, which would crash.
                    _run_embedding_split_eval(
                        config=trainer.config,
                        d_name=d_name,
                        path=path,
                        run_path=run_path,
                        metrics_path=metrics_path,
                        device=str(trainer.trainer.strategy.root_device),
                    )
                    continue

                if model_type == "centroid":
                    _run_centroid_split_eval(
                        config=trainer.config,
                        d_name=d_name,
                        path=path,
                        run_path=run_path,
                        pred_path=pred_path,
                        metrics_path=metrics_path,
                        device=str(trainer.trainer.strategy.root_device),
                        predict_kwargs=predict_kwargs,
                    )
                    continue

                if model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
                    _run_bbox_split_eval(
                        config=trainer.config,
                        d_name=d_name,
                        path=path,
                        run_path=run_path,
                        pred_path=pred_path,
                        metrics_path=metrics_path,
                        device=str(trainer.trainer.strategy.root_device),
                        predict_kwargs=predict_kwargs,
                    )
                    continue

                if model_type in (
                    "bottomup_segmentation",
                    "centered_instance_segmentation",
                    "semantic_segmentation",
                ):
                    # Instance seg (bottomup / centered-instance) predicts
                    # per-instance masks and evaluates with match_method="mask";
                    # semantic predicts one whole-frame foreground mask and
                    # evaluates matching-free with match_method="semantic". The
                    # inference flow auto-detects the model from its run dir (the
                    # top-down model crops GT instances via the GT-centroid
                    # fallback, so eval needs no separate centroid model).
                    _run_segmentation_split_eval(
                        config=trainer.config,
                        d_name=d_name,
                        path=path,
                        run_path=run_path,
                        pred_path=pred_path,
                        metrics_path=metrics_path,
                        device=str(trainer.trainer.strategy.root_device),
                        match_method=(
                            "semantic"
                            if model_type == "semantic_segmentation"
                            else "mask"
                        ),
                        predict_kwargs=predict_kwargs,
                    )
                    continue

                # single_instance / centered_instance / bottomup (+ their
                # multi_class_bottomup / multi_class_topdown ID variants) all
                # route through the NEW inference flow here too (matching
                # centroid-only/segmentation above) -- legacy_predict.run_inference
                # is deprecated. ensure_rgb/ensure_grayscale are picked up
                # automatically from the trained model's own training config,
                # so they don't need to be forwarded explicitly.
                from sleap_nn.inference.run import predict as predict_new

                # A multi-skeleton head predicts each file on its own nodes only.
                gt_labels, file_nodes = None, None
                if model_type in ("single_instance", "centered_instance"):
                    gt_labels = (
                        path if isinstance(path, sio.Labels) else sio.load_slp(path)
                    )
                    file_nodes = _post_train_file_nodes(trainer, d_name, gt_labels)
                node_kwargs = {} if file_nodes is None else {"node_filter": file_nodes}

                pred_labels = predict_new(
                    path,
                    model_paths=[run_path],
                    device=str(trainer.trainer.strategy.root_device),
                    output_path=pred_path,
                    **node_kwargs,
                    **_post_training_predict_kwargs(config, model_type),
                    **predict_kwargs,
                )

                if not len(pred_labels) or not any(
                    len(lf.instances) for lf in pred_labels
                ):
                    logger.info(
                        f"Skipping eval on `{d_name}` dataset as there are no "
                        "predicted instances..."
                    )
                    continue  # skip if there are no predicted instances

                # Run evaluation and save metrics (against the GT on the predicted
                # nodes, after predicting: a subsampled split's labels are edited).
                gt_eval = (
                    path
                    if file_nodes is None
                    else _labels_on_nodes(gt_labels, file_nodes)
                )
                metrics = run_evaluation(
                    ground_truth_path=gt_eval,
                    predicted_path=pred_path.as_posix(),
                    save_metrics=metrics_path.as_posix(),
                    **_oks_run_evaluation_overrides(config),
                )

                logger.info(f"---------Evaluation on `{d_name}` dataset---------")
                logger.info(f"OKS mAP: {metrics['voc_metrics']['oks_voc.mAP']}")
                if "coco_metrics" in metrics:
                    logger.info(f"COCO AP: {metrics['coco_metrics']['coco.AP']}")
                logger.info(f"Average distance: {metrics['distance_metrics']['avg']}")
                logger.info(f"p90 dist: {metrics['distance_metrics']['p90']}")
                logger.info(f"p50 dist: {metrics['distance_metrics']['p50']}")
                if "normalized_distance_metrics" in metrics:
                    nm = metrics["normalized_distance_metrics"]
                    logger.info(
                        f"normalized p50 {nm['p50']:.4f} / p95 {nm['p95']:.4f} of the "
                        f"instance scale ({nm['scale']}), miss rate {nm['miss_rate']:.4f}"
                    )

                # Log test metrics to wandb summary
                if (
                    d_name.startswith("test")
                    and trainer.config.trainer_config.use_wandb
                ):
                    import wandb

                    if wandb.run is not None:
                        summary_metrics = {
                            f"eval/{d_name}/mOKS": metrics["mOKS"]["mOKS"],
                            f"eval/{d_name}/oks_voc_mAP": metrics["voc_metrics"][
                                "oks_voc.mAP"
                            ],
                            f"eval/{d_name}/oks_voc_mAR": metrics["voc_metrics"][
                                "oks_voc.mAR"
                            ],
                            f"eval/{d_name}/mPCK": metrics["pck_metrics"]["mPCK"],
                            f"eval/{d_name}/PCK_5": metrics["pck_metrics"]["PCK@5"],
                            f"eval/{d_name}/PCK_10": metrics["pck_metrics"]["PCK@10"],
                            f"eval/{d_name}/distance_avg": metrics["distance_metrics"][
                                "avg"
                            ],
                            f"eval/{d_name}/distance_p50": metrics["distance_metrics"][
                                "p50"
                            ],
                            f"eval/{d_name}/distance_p95": metrics["distance_metrics"][
                                "p95"
                            ],
                            f"eval/{d_name}/distance_p99": metrics["distance_metrics"][
                                "p99"
                            ],
                            f"eval/{d_name}/visibility_precision": metrics[
                                "visibility_metrics"
                            ]["precision"],
                            f"eval/{d_name}/visibility_recall": metrics[
                                "visibility_metrics"
                            ]["recall"],
                        }
                        for key in ("AP", "AP50", "AP75", "AR"):
                            if "coco_metrics" in metrics:
                                summary_metrics[f"eval/{d_name}/coco_{key}"] = metrics[
                                    "coco_metrics"
                                ][f"coco.{key}"]
                        for key, value in summary_metrics.items():
                            wandb.run.summary[key] = value

            trainer._write_preview_predictions()

            if prev_matmul_precision is not None:
                import torch

                torch.set_float32_matmul_precision(prev_matmul_precision)

            # Finish wandb run and cleanup after all evaluation is complete
            if trainer.config.trainer_config.use_wandb:
                import wandb
                import shutil

                if wandb.run is not None:
                    wandb.finish()

                # Delete local wandb logs if configured
                wandb_config = trainer.config.trainer_config.wandb
                should_delete_wandb_logs = wandb_config.delete_local_logs is True or (
                    wandb_config.delete_local_logs is None
                    and wandb_config.wandb_mode != "offline"
                )
                if should_delete_wandb_logs:
                    wandb_dir = run_path / "wandb"
                    if wandb_dir.exists():
                        logger.info(
                            f"Deleting local wandb logs at {wandb_dir}... "
                            "(set trainer_config.wandb.delete_local_logs=false to disable)"
                        )
                        shutil.rmtree(wandb_dir, ignore_errors=True)


def train(
    train_labels_path: Optional[List[str]] = None,
    val_labels_path: Optional[List[str]] = None,
    validation_fraction: float = 0.1,
    use_same_data_for_val: bool = False,
    test_file_path: Optional[Union[str, List[str]]] = None,
    provider: str = "LabelsReader",
    user_instances_only: bool = True,
    data_pipeline_fw: str = "torch_dataset",
    cache_img_path: Optional[str] = None,
    use_existing_imgs: bool = False,
    delete_cache_imgs_after_training: bool = True,
    ensure_rgb: bool = False,
    ensure_grayscale: bool = False,
    scale: float = 1.0,
    max_height: Optional[int] = None,
    max_width: Optional[int] = None,
    crop_size: Optional[int] = None,
    min_crop_size: Optional[int] = 100,
    crop_padding: Optional[int] = None,
    use_augmentations_train: bool = True,
    intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
    geometry_aug: Optional[Union[str, List[str], Dict[str, Any]]] = "rotation",
    bbox_source: str = "auto",
    bbox_padding: float = 0.0,
    init_weight: str = "default",
    pretrained_backbone_weights: Optional[str] = None,
    pretrained_head_weights: Optional[str] = None,
    backbone_config: Union[str, Dict[str, Any]] = "unet",
    head_configs: Union[str, Dict[str, Any]] = None,
    batch_size: int = 1,
    shuffle_train: bool = True,
    num_workers: Union[int, str] = 0,
    ckpt_save_top_k: int = 1,
    ckpt_save_last: Optional[bool] = None,
    trainer_num_devices: Optional[Union[str, int]] = None,
    trainer_device_indices: Optional[List[int]] = None,
    trainer_accelerator: str = "auto",
    enable_progress_bar: bool = True,
    min_train_steps_per_epoch: int = 200,
    train_steps_per_epoch: Optional[int] = None,
    visualize_preds_during_training: bool = False,
    keep_viz: bool = False,
    max_epochs: int = 10,
    seed: Optional[int] = 42,
    use_wandb: bool = False,
    save_ckpt: bool = False,
    ckpt_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume_ckpt_path: Optional[str] = None,
    wandb_entity: Optional[str] = None,
    wandb_project: Optional[str] = None,
    wandb_name: Optional[str] = None,
    wandb_api_key: Optional[str] = None,
    wandb_mode: Optional[str] = None,
    wandb_save_viz_imgs_wandb: bool = False,
    wandb_resume_prv_runid: Optional[str] = None,
    wandb_group_name: Optional[str] = None,
    wandb_delete_local_logs: Optional[bool] = None,
    optimizer: str = "Adam",
    learning_rate: float = 1e-3,
    amsgrad: bool = False,
    lr_scheduler: Optional[Union[str, Dict[str, Any]]] = None,
    early_stopping: Optional[bool] = False,
    early_stopping_min_delta: float = 0.0,
    early_stopping_patience: int = 1,
    online_mining: bool = False,
    hard_to_easy_ratio: float = 2.0,
    min_hard_keypoints: int = 2,
    max_hard_keypoints: Optional[int] = None,
    loss_scale: float = 5.0,
    zmq_publish_port: Optional[int] = None,
    zmq_controller_port: Optional[int] = None,
    zmq_controller_timeout: int = 10,
    precision: Union[str, int] = "32",
    float32_matmul_precision: Optional[str] = None,
    compile: Union[bool, str] = False,
    gradient_clip_val: Optional[float] = None,
    gradient_clip_algorithm: str = "norm",
    accumulate_grad_batches: int = 1,
    log_every_n_steps: int = 1,
    max_steps: Optional[int] = None,
    val_check_interval: Optional[Union[int, float]] = None,
    throughput_log_every_n_steps: Optional[int] = 50,
    confmap_fg_bg_diagnostics: Optional[bool] = None,
    prefetch_factor: Optional[int] = 2,
    pin_memory: Optional[bool] = None,
    drop_last: Optional[bool] = None,
    weight_decay: Optional[float] = None,
    encoder_lr_scale: Optional[float] = None,
    layer_decay: Optional[float] = None,
    ema: bool = False,
    ema_decay: float = 0.9998,
    ema_warmup_steps: int = 2000,
):
    """Train a pose-estimation model with SLEAP-NN framework.

    This method creates a config object based on the parameters provided by the user,
    and starts training by passing this config to the `ModelTrainer` class.

    Args:
        train_labels_path: List of paths to training data (`.slp` file). Default: `None`
        val_labels_path: List of paths to validation data (`.slp` file). Default: `None`
        validation_fraction: Float between 0 and 1 specifying the fraction of the
            training set to sample for generating the validation set. The remaining
            labeled frames will be left in the training set. If the `validation_labels`
            are already specified, this has no effect. Default: 0.1.
        use_same_data_for_val: If `True`, use the same data for both training and
            validation (train = val). Useful for intentional overfitting on small
            datasets. When enabled, `val_labels_path` and `validation_fraction` are
            ignored. Default: False.
        test_file_path: Path or list of paths to test dataset(s) (`.slp` file(s) or `.mp4` file(s)).
            Note: This is used to get evaluation on test set after training is completed.
        provider: Provider class to read the input sleap files. Only "LabelsReader"
            supported for the training pipeline. Default: "LabelsReader".
        user_instances_only: `True` if only user labeled instances should be used for
            training. If `False`, both user labeled and predicted instances would be used.
            Default: `True`.
        data_pipeline_fw: Framework to create the data loaders. One of [`torch_dataset`,
            `torch_dataset_cache_img_memory`, `torch_dataset_cache_img_disk`]. Default: "torch_dataset".
        cache_img_path: Path to save `.jpg` images created with `torch_dataset_cache_img_disk` data pipeline
            framework. If `None`, the path provided in `trainer_config.save_ckpt` is used (else working dir is used). The `train_imgs` and `val_imgs` dirs are created inside this path. Default: None.
        use_existing_imgs: Use existing train and val images/ chunks in the `cache_img_path` for `torch_dataset_cache_img_disk` frameworks. If `True`, the `cache_img_path` should have `train_imgs` and `val_imgs` dirs.
            Default: False.
        delete_cache_imgs_after_training: If `False`, the images (torch_dataset_cache_img_disk) are
            retained after training. Else, the files are deleted. Default: True.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
            channel when this is set to `True`, then the images from single-channel
            is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
            is set to True, then we convert the image to grayscale (single-channel)
            image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        max_height: Maximum height the original image should be resized and padded to. If not provided, the
            original image size will be retained. Default: None.
        max_width: Maximum width the original image should be resized and padded to. If not provided, the
            original image size will be retained. Default: None.
        crop_size: Crop size of each instance for centered-instance model.
            If `None`, this would be automatically computed based on the largest instance
            in the `sio.Labels` file. If `scale` is provided, then the cropped image will be resized according to `scale`. Default: None.
        min_crop_size: Minimum crop size to be used if `crop_size` is `None`. Default: 100.
        crop_padding: Padding in pixels to add around instance bounding box when computing
            crop size. If `None`, padding is auto-computed based on augmentation settings.
            Only used when `crop_size` is `None`. Default: None.
        use_augmentations_train: True if the data augmentation should be applied to the
            training data, else False. Default: True.
        intensity_aug: One of ["uniform_noise", "gaussian_noise", "contrast", "brightness"]
            or list of strings from the above allowed values. To have custom values, pass
            a dict with the structure in `sleap_nn.config.data_config.IntensityConfig`.
            For eg: {
                        "uniform_noise_min": 1.0,
                        "uniform_noise_p": 1.0
                    }
        geometry_aug: One of ["rotation", "scale", "translate", "erase_scale", "mixup"].
            or list of strings from the above allowed values. To have custom values, pass
            a dict with the structure in `sleap_nn.config.data_config.GeometryConfig`.
            For eg: {
                        "rotation_min": -45,
                        "rotation_max": 45,
                        "affine_p": 1.0
                    }
        bbox_source: Where bounding-box models (`bbox_centernet`, `bbox_ssd`) take
            their ground-truth boxes from: "auto" (the file's user boxes if it has
            any, else the tight box of each user instance's visible points, else of
            each mask), "bboxes", "instances" or "masks". Ignored by other model
            types.
            Default: "auto".
        bbox_padding: Pixels added on every side of boxes derived from instances or
            masks. Default: 0.0.
        init_weight: model weights initialization method. "default" uses kaiming uniform
            initialization and "xavier" uses Xavier initialization method. Default: "default".
        pretrained_backbone_weights: Path of the `ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file with which the backbone is
            initialized. If `None`, random init is used. Default: None.
        pretrained_head_weights: Path of the `ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file with which the head layers are
            initialized. If `None`, random init is used. Default: None.
        backbone_config: One of ["unet", "unet_medium_rf", "unet_large_rf", "convnext",
            "convnext_tiny", "convnext_small", "convnext_base", "convnext_large", "swint",
            "swint_tiny", "swint_small", "swint_base"]. If custom values need to be set,
            then pass a dictionary with the structure:
            {
                "unet((or) convnext (or)swint)":
                    {(params in the corresponding architecture given in `sleap_nn.config.model_config.backbone_config`)
                    }
            }.
            For eg: {
                        "unet":
                            {
                                "in_channels": 3,
                                "filters": 64,
                                "max_stride": 32,
                                "output_stride": 2
                            }
                    }
        head_configs: One of ["bottomup", "centered_instance", "centroid", "single_instance", "multi_class_bottomup", "multi_class_topdown"].
            The default `sigma` and `output_strides` are used if a string is passed. To
            set custom parameters, pass in a dictionary with the structure:
            {
                "bottomup" (or "centroid" or "single_instance" or "centered_instance" or "multi_class_bottomup" or "multi_class_topdown"):
                    {
                        "confmaps":
                            {
                                # params in the corresponding head type given in `sleap_nn.config.model_config.head_configs`
                            },
                        "pafs":
                            {
                                # only for bottomup
                            }
                    }
            }.
            For eg: {
                        "single_instance":
                            {
                                "confmaps":
                                    {
                                        "part_names": None,
                                        "sigma": 2.5,
                                        "output_stride": 2
                                    }
                            }
                    }
        batch_size: Number of samples per batch or batch size for training data. Default: 1.
        shuffle_train: True to have the train data reshuffled at every epoch. Default: True.
        num_workers: Number of subprocesses to use for data loading. 0 means that the data
            will be loaded in the main process. Pass the string `"auto"` to size the
            pool from the CPUs usable by this process (capped, leaving one core for the
            main process); `"auto"` resolves to 0 for the `torch_dataset` (streaming)
            pipeline, whose video backends cannot be pickled to worker processes.
            Default: 0.
        ckpt_save_top_k: If save_top_k == k, the best k models according to the quantity
            monitored will be saved. If save_top_k == 0, no models are saved. If save_top_k == -1,
            all models are saved. Please note that the monitors are checked every every_n_epochs
            epochs. if save_top_k >= 2 and the callback is called multiple times inside an
            epoch, the name of the saved file will be appended with a version count starting
            with v1 unless enable_version_counter is set to False. Default: 1.
        ckpt_save_last: When True, also writes a last.ckpt at the end of every epoch
            (overwritten each time), so the most recent epoch can always be resumed from,
            whether or not it improved the monitored metric. Default: None.
        trainer_num_devices: Number of devices to use or "auto" to let Lightning decide. If `None`, it defaults to `"auto"` when `trainer_device_indices` is also `None`, otherwise its value is inferred from trainer_device_indices. Default: None.
        trainer_device_indices: List of device indices to use. For example, `[0, 1]` selects two devices and overrides `trainer_devices`, while `[2]` with `trainer_devices=2` still runs only on `device 2` (not two devices). If `None`, the number of devices is taken from `trainer_devices`, starting from index 0. Default: `None`.
        trainer_accelerator: One of the ("cpu", "gpu", "mps", "auto"). "auto" recognises
            the machine the model is running on and chooses the appropriate accelerator for
            the `Trainer` to be connected to. Default: "auto".
        enable_progress_bar: When True, enables printing the logs during training. Default: True.
        min_train_steps_per_epoch: Minimum number of iterations in a single epoch. (Useful if model
            is trained with very few data points). Refer `limit_train_batches` parameter
            of Torch `Trainer`. For `embedding`, one iteration is a P x K batch. Default: 200.
        train_steps_per_epoch: Number of minibatches (steps) to train for in an epoch. If set to `None`,
            this is set to the number of batches in the training data (for `embedding`,
            the number of P x K batches that covers it once) or `min_train_steps_per_epoch`,
            whichever is largest. Default: `None`. **Note**: In a multi-gpu training setup, the effective steps during training would be the `trainer_steps_per_epoch` / `trainer_devices`.
        visualize_preds_during_training: If set to `True`, sample predictions (keypoints  + confidence maps)
            are saved to `viz` folder in the ckpt dir.
        keep_viz: If set to `True`, the `viz` folder containing training visualizations will be kept after training completes. If `False`, the folder will be deleted. This parameter only has an effect when `visualize_preds_during_training` is `True`. Default: `False`.
        max_epochs: Maximum number of epochs to run. Default: 10.
        seed: Seed value for the current experiment. Ensures deterministic train/val splits across runs. Default: 42.
        save_ckpt: True to enable checkpointing. Default: False.
        ckpt_dir: Directory path where the `<run_name>` folder is created. If `None`, a new folder for the current run is created in the working dir. **Default**: `None`
        run_name: Name of the current run. The ckpts will be created in `<ckpt_dir>/<run_name>`. If `None`, a run name is generated with `<timestamp>_<head_name>`. **Default**: `None`
        resume_ckpt_path: Path to `.ckpt` file from which training is resumed. Default: None.
        use_wandb: True to enable wandb logging. Default: False.
        wandb_entity: Entity of wandb project. Default: None.
            (The default entity in the user profile settings is used)
        wandb_project: Project name for the current wandb run. Default: None.
        wandb_name: Name of the current wandb run. Default: None.
        wandb_api_key: API key. The API key is masked when saved to config files. Default: None.
        wandb_mode: "offline" if only local logging is required. Default: None.
        wandb_save_viz_imgs_wandb: If set to `True`, sample predictions (keypoints + confidence maps) that are saved to local `viz` folder in the ckpt dir would also be uploaded to wandb. Default: False.
        wandb_resume_prv_runid: Previous run ID if training should be resumed from a previous
            ckpt. Default: None
        wandb_group_name: Group name for the wandb run. Default: None.
        wandb_delete_local_logs: If True, delete local wandb logs folder after training.
            If False, keep the folder. If None (default), automatically delete if logging
            online (wandb_mode != "offline") and keep if logging offline. Default: None.
        optimizer: Optimizer to be used. One of ["Adam", "AdamW"]. Default: "Adam".
        learning_rate: Learning rate of type float. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
        lr_scheduler: One of ["step_lr", "reduce_lr_on_plateau",
            "cosine_annealing_warmup", "linear_warmup_linear_decay"] (the default
            values in `sleap_nn.config.trainer_config` are used). To use custom
            values (required for "multi_step_lr", which needs `milestones`), pass a
            dictionary with the structure in `sleap_nn.config.trainer_config.LRSchedulerConfig`.
            For eg, {
                        "step_lr":
                            {
                                (params in `sleap_nn.config.trainer_config.StepLRConfig`)
                            }
                    }
        early_stopping: True if early stopping should be enabled. `None` = on, except
            with a fixed-length schedule (cosine_annealing_warmup,
            linear_warmup_linear_decay, multi_step_lr). Default: False.
        early_stopping_min_delta: Minimum change in the monitored quantity to qualify as
            an improvement, i.e. an absolute change of less than or equal to min_delta,
            will count as no improvement. Default: 0.0.
        early_stopping_patience: Number of checks with no improvement after which training
            will be stopped. Under the default configuration, one check happens after every
            training epoch. Default: 1.
        online_mining: If True, online hard keypoint mining (OHKM) will be enabled. When
            this is enabled, the loss is computed per keypoint (or edge for PAFs) and
            sorted from lowest (easy) to highest (hard). The hard keypoint loss will be
            scaled to have a higher weight in the total loss, encouraging the training
            to focus on tricky body parts that are more difficult to learn.
            If False, no mining will be performed and all keypoints will be weighted
            equally in the loss.
        hard_to_easy_ratio: The minimum ratio of the individual keypoint loss with
            respect to the lowest keypoint loss in order to be considered as "hard".
            This helps to switch focus on across groups of keypoints during training.
        min_hard_keypoints: The minimum number of keypoints that will be considered as
            "hard", even if they are not below the `hard_to_easy_ratio`.
        max_hard_keypoints: The maximum number of hard keypoints to apply scaling to.
            This can help when there are few very easy keypoints which may skew the
            ratio and result in loss scaling being applied to most keypoints, which can
            reduce the impact of hard mining altogether.
        loss_scale: Factor to scale the hard keypoint losses by for oks.
        zmq_publish_port: (int) Specifies the port to which the training logs (loss values) should be sent to.
        zmq_controller_port: (int) Specifies the port to listen to to stop the training (specific to SLEAP GUI).
        zmq_controller_timeout: (int) Polling timeout in microseconds specified as an integer. This controls how long the poller
            should wait to receive a response and should be set to a small value to minimize the impact on training speed.
        precision: Lightning training precision: `"32"` (fp32), `"bf16-mixed"` (bf16
            autocast with fp32 weights; recommended on Ampere+ GPUs) or `"16-mixed"`
            (fp16 autocast with a gradient scaler). Default: `"32"`.
        float32_matmul_precision: `torch.set_float32_matmul_precision` value used
            while training on CUDA (`"high"` = TF32 matmuls, `"highest"` = strict
            fp32), restored afterwards. `None` leaves the process setting untouched.
            Default: `None`.
        compile: `torch.compile` the model in place: `True` (`"default"` mode) or one
            of `"reduce-overhead"`, `"max-autotune"`, `"max-autotune-no-cudagraphs"`.
            Default: `False`.
        gradient_clip_val: Clip gradients at this value; `None` disables clipping.
            Default: `None`.
        gradient_clip_algorithm: `"norm"` (global L2 norm) or `"value"`.
            Default: `"norm"`.
        accumulate_grad_batches: Batches per optimizer step. Default: 1.
        log_every_n_steps: Step-level metric logging cadence (each logged step
            syncs the GPU). Default: 1.
        max_steps: Optimizer-step budget; training stops at `max_steps` or
            `max_epochs`, whichever comes first. `None` = no step limit.
            Default: `None`.
        val_check_interval: Validate every N training batches (int) or every
            fraction of an epoch (float). `None` = once per epoch. Default: `None`.
        throughput_log_every_n_steps: Window (in training batches) of the `perf/*`
            throughput metrics; `0` or `None` disables them. Default: 50.
        confmap_fg_bg_diagnostics: Log the confmap foreground/background MSE split.
            `None` = only for centroid models. Default: `None`.
        prefetch_factor: Batches each dataloader worker loads ahead (ignored with
            `num_workers=0`). Default: 2.
        pin_memory: Use pinned host memory for batches. `None` = `True`.
            Default: `None`.
        drop_last: Drop the partial batch at the end of each pass over the training
            data. `None` = only when `compile` is enabled. Default: `None`.
        weight_decay: Weight decay for weight matrices / kernels only (biases, norms,
            other 1-D params, position embeddings and special tokens get none).
            `None` keeps the optimizer's torch default on every parameter.
            Default: `None`.
        encoder_lr_scale: Learning-rate multiplier for a `pretrained` backbone's
            encoder. `None` = 1.0. Default: `None`.
        layer_decay: Layer-wise learning-rate decay for a plain-ViT `pretrained`
            encoder. `None` disables it. Default: `None`.
        ema: Keep an exponential moving average of the weights, used for
            validation and saved in the checkpoints. Default: False.
        ema_decay: EMA decay after warmup. Default: 0.9998.
        ema_warmup_steps: Time constant (optimizer steps) of the EMA decay warmup;
            0 disables it. Default: 2000.
    """
    data_config = get_data_config(
        train_labels_path=train_labels_path,
        val_labels_path=val_labels_path,
        validation_fraction=validation_fraction,
        use_same_data_for_val=use_same_data_for_val,
        test_file_path=test_file_path,
        provider=provider,
        user_instances_only=user_instances_only,
        data_pipeline_fw=data_pipeline_fw,
        cache_img_path=cache_img_path,
        use_existing_imgs=use_existing_imgs,
        delete_cache_imgs_after_training=delete_cache_imgs_after_training,
        ensure_rgb=ensure_rgb,
        ensure_grayscale=ensure_grayscale,
        scale=scale,
        max_height=max_height,
        max_width=max_width,
        crop_size=crop_size,
        min_crop_size=min_crop_size,
        crop_padding=crop_padding,
        use_augmentations_train=use_augmentations_train,
        intensity_aug=intensity_aug,
        geometry_aug=geometry_aug,
        bbox_source=bbox_source,
        bbox_padding=bbox_padding,
    )

    model_config = get_model_config(
        init_weight=init_weight,
        pretrained_backbone_weights=pretrained_backbone_weights,
        pretrained_head_weights=pretrained_head_weights,
        backbone_config=backbone_config,
        head_configs=head_configs,
    )

    trainer_config = get_trainer_config(
        batch_size=batch_size,
        shuffle_train=shuffle_train,
        num_workers=num_workers,
        ckpt_save_top_k=ckpt_save_top_k,
        ckpt_save_last=ckpt_save_last,
        trainer_num_devices=trainer_num_devices,
        trainer_device_indices=trainer_device_indices,
        trainer_accelerator=trainer_accelerator,
        enable_progress_bar=enable_progress_bar,
        min_train_steps_per_epoch=min_train_steps_per_epoch,
        train_steps_per_epoch=train_steps_per_epoch,
        visualize_preds_during_training=visualize_preds_during_training,
        keep_viz=keep_viz,
        max_epochs=max_epochs,
        seed=seed,
        use_wandb=use_wandb,
        save_ckpt=save_ckpt,
        ckpt_dir=ckpt_dir,
        run_name=run_name,
        resume_ckpt_path=resume_ckpt_path,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_name=wandb_name,
        wandb_api_key=wandb_api_key,
        wandb_mode=wandb_mode,
        wandb_save_viz_imgs_wandb=wandb_save_viz_imgs_wandb,
        wandb_resume_prv_runid=wandb_resume_prv_runid,
        wandb_group_name=wandb_group_name,
        wandb_delete_local_logs=wandb_delete_local_logs,
        optimizer=optimizer,
        learning_rate=learning_rate,
        amsgrad=amsgrad,
        lr_scheduler=lr_scheduler,
        early_stopping=early_stopping,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_patience=early_stopping_patience,
        online_mining=online_mining,
        hard_to_easy_ratio=hard_to_easy_ratio,
        min_hard_keypoints=min_hard_keypoints,
        max_hard_keypoints=max_hard_keypoints,
        loss_scale=loss_scale,
        zmq_publish_port=zmq_publish_port,
        zmq_controller_port=zmq_controller_port,
        zmq_controller_timeout=zmq_controller_timeout,
        precision=precision,
        float32_matmul_precision=float32_matmul_precision,
        compile=compile,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm=gradient_clip_algorithm,
        accumulate_grad_batches=accumulate_grad_batches,
        log_every_n_steps=log_every_n_steps,
        max_steps=max_steps,
        val_check_interval=val_check_interval,
        throughput_log_every_n_steps=throughput_log_every_n_steps,
        confmap_fg_bg_diagnostics=confmap_fg_bg_diagnostics,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        drop_last=drop_last,
        weight_decay=weight_decay,
        encoder_lr_scale=encoder_lr_scale,
        layer_decay=layer_decay,
        ema=ema,
        ema_decay=ema_decay,
        ema_warmup_steps=ema_warmup_steps,
    )

    # create omegaconf object
    training_job_config = TrainingJobConfig(
        data_config=data_config,
        model_config=model_config,
        trainer_config=trainer_config,
    )
    omegaconf_config = training_job_config.to_sleap_nn_cfg()

    # run training
    run_training(omegaconf_config.copy())
