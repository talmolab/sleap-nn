"""Serializable configuration classes for specifying all trainer config parameters.

These configuration classes are intended to specify all
the parameters required to initialize the trainer config.
"""

from attrs import define, field, validators
from pathlib import Path
import time
from typing import Optional, List, Any, Dict, Tuple
from loguru import logger
import re

from sleap_nn.config.utils import parse_hw

#: Lightning ``Trainer(precision=...)`` values accepted by ``trainer_config.precision``.
TRAINER_PRECISIONS = {"32", "32-true", "bf16-mixed", "16-mixed"}

#: ``torch.compile`` modes accepted by ``trainer_config.compile`` (``True`` = ``"default"``).
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


@define
class DataLoaderConfig:
    """Train DataLoaderConfig.

    Attributes:
        batch_size: (int) Number of samples per batch or batch size for training/validation data. This is the per-GPU batch size; with multi-GPU (DDP) training the effective (global) batch size is `batch_size × num_GPUs`. *Default*: `4`.
        shuffle: (bool) True to have the data reshuffled at every epoch. *Default*: `False`.
        num_workers: (int or "auto") Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process. Set to `"auto"` to size the pool from the CPUs usable by this process (capped, and leaving one core for the main process); `"auto"` resolves to `0` for the `torch_dataset` (streaming) pipeline, whose video backends cannot be pickled to worker processes. The resolved integer is written back into the saved `training_config.yaml`. *Default*: `0`.
        prefetch_factor: (int) Number of batches each worker loads ahead (ignored when `num_workers` is 0), so at most `prefetch_factor x num_workers` batches are buffered per loader. `None` = `2` (the PyTorch default). Before 0.4 this was tied to `batch_size`, which buffered `batch_size x num_workers` batches and could exhaust host/shared memory with large batches. *Default*: `2`.
        pin_memory: (bool) Use pinned (page-locked) host memory for batches. `None` = `True` for the train loader; the val loader falls back to the train loader's setting. *Default*: `None`.
    """

    batch_size: int = 4
    shuffle: bool = False
    num_workers: Any = field(
        default=0,
        validator=lambda inst, attr, val: DataLoaderConfig.validate_num_workers(val),
    )
    prefetch_factor: Optional[int] = field(
        default=2,
        validator=validators.optional(validators.ge(1)),
    )
    pin_memory: Optional[bool] = None

    @staticmethod
    def validate_num_workers(value):
        """Validate the value of num_workers."""
        if isinstance(value, bool):
            pass
        elif isinstance(value, int) and value >= 0:
            return
        elif isinstance(value, str) and value.lower() == "auto":
            return
        message = 'num_workers must be an integer >= 0, or the string "auto".'
        logger.error(message)
        raise ValueError(message)


@define
class TrainDataLoaderConfig(DataLoaderConfig):
    """Train DataLoaderConfig.

    Attributes:
        batch_size: (int) Number of samples per batch or batch size for training/validation data. This is the per-GPU batch size; with multi-GPU (DDP) training the effective (global) batch size is `batch_size × num_GPUs`. *Default*: `4`.
        shuffle: (bool) True to have the data reshuffled at every epoch. *Default*: `True`.
        num_workers: (int or "auto") Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process. Set to `"auto"` to size the pool from the CPUs usable by this process. *Default*: `0`.
        drop_last: (bool) Drop the partial batch at the end of each pass over the training data. `None` = `True` only when `trainer_config.compile` is enabled (a new batch size triggers a recompile), else `False`. Never applied when the data is smaller than one batch. *Default*: `None`.
    """

    shuffle: bool = True
    drop_last: Optional[bool] = None


@define
class ValDataLoaderConfig(DataLoaderConfig):
    """Validation DataLoaderConfig.

    Attributes:
        batch_size: (int) Number of samples per batch or batch size for training/validation data. This is the per-GPU batch size; with multi-GPU (DDP) training the effective (global) batch size is `batch_size × num_GPUs`. *Default*: `4`.
        shuffle: (bool) True to have the data reshuffled at every epoch. *Default*: `False`.
        num_workers: (int or "auto") Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process. Set to `"auto"` to size the pool from the CPUs usable by this process. *Default*: `0`.
    """

    shuffle: bool = False


@define
class ModelCkptConfig:
    """Configuration for model checkpoint.

    Any parameters from Lightning's ModelCheckpoint could be used.

    Attributes:
        save_top_k: (int) If save_top_k == k, the best k models according to the quantity monitored will be saved. If save_top_k == 0, no models are saved. If save_top_k == -1, all models are saved. Please note that the monitors are checked every every_n_epochs epochs. if save_top_k >= 2 and the callback is called multiple times inside an epoch, the name of the saved file will be appended with a version count starting with v1 unless enable_version_counter is set to False. *Default*: `1`.
        save_last: (bool) When True, also writes a last.ckpt at the end of every epoch (overwritten each time), so the most recent epoch can always be resumed from, whether or not it improved the monitored metric. *Default*: `None`.
        monitor: (str) Metric name the checkpoint tracks to pick the "best" model. Any key present in ``trainer.callback_metrics`` — e.g. ``"val/loss"`` (default), or, for segmentation runs with ``eval.enabled``, a full-resolution quality metric such as ``"eval/val/fg_mean_cldice"`` (semantic) or ``"eval/val/mask_mean_iou"`` (instance) logged by ``SegmentationEvaluationCallback``. *Default*: `"val/loss"`.
        mode: (str) ``"min"`` (default) or ``"max"`` — direction of improvement for ``monitor`` (use ``"max"`` for IoU/clDice metrics). *Default*: `"min"`.
    """

    save_top_k: int = 1
    save_last: Optional[bool] = None
    monitor: str = "val/loss"
    mode: str = "min"


@define
class WandBConfig:
    """Configuration for WandB.

    Only if use_wandb is True, else skip this

    Attributes:
        entity: (str) Entity of wandb project. *Default*: `None`.
        project: (str) Project name for the wandb project. *Default*: `None`.
        name: (str) Name of the current run. *Default*: `None`.
        save_viz_imgs_wandb: (bool) If set to `True`, sample predictions (keypoints + confidence maps) that are saved to local `viz` folder in the ckpt dir would also be uploaded to wandb. *Default*: `False`.
        api_key: (str) API key. The API key is masked when saved to config files. *Default*: `None`.
        wandb_mode: (str) "offline" if only local logging is required. *Default*: `"None"`.
        prv_runid: (str) Previous run ID if training should be resumed from a previous ckpt. *Default*: `None`.
        group: (str) Group for wandb logging. *Default*: `None`.
        current_run_id: (str) Run ID for the current model training. (stored once the training starts). *Default*: `None`.
        viz_enabled: (bool) If True, log pre-rendered matplotlib images to wandb. *Default*: `True`.
        viz_boxes: (bool) If True, log interactive keypoint boxes. *Default*: `False`.
        viz_masks: (bool) If True, log confidence map overlay masks. *Default*: `False`.
        viz_box_size: (float) Size of keypoint boxes in pixels (for viz_boxes). *Default*: `5.0`.
        viz_confmap_threshold: (float) Threshold for confidence map masks (for viz_masks). *Default*: `0.1`.
        log_viz_table: (bool) If True, also log images to a wandb.Table for backwards compatibility. *Default*: `False`.
        delete_local_logs: (bool, optional) If True, delete local wandb logs folder after
            training. If False, keep the folder. If None (default), automatically delete
            if logging online (wandb_mode != "offline") and keep if logging offline.
            *Default*: `None`.
        gallery: (bool) Log a prediction gallery at the end of every validation epoch
            (box detectors and centered-instance models): a fixed, stratified panel of
            validation samples with ground truth and predictions (`viz/gallery/val`)
            and a few augmented training inputs with their targets
            (`viz/gallery/train`). On whenever `use_wandb` is on; independent of
            `visualize_preds_during_training` and the `viz_*` options. *Default*: `True`.
        gallery_size: (int) Maximum number of validation samples in the gallery panel.
            *Default*: `64`.
        gallery_max_logs: (int) Approximate maximum number of gallery logging events
            per run; runs that validate more often log every k-th validation (always
            the first and the last). *Default*: `50`.
        gallery_labs: (dict, optional) Validation/training file display name -> lab
            (or any group label) shown in gallery captions. Without it, a file's
            `provenance["lab"]` is used if present. *Default*: `None`.
    """

    entity: Optional[str] = None
    project: Optional[str] = None
    name: Optional[str] = None
    save_viz_imgs_wandb: bool = False
    api_key: Optional[str] = None
    wandb_mode: Optional[str] = None
    prv_runid: Optional[str] = None
    group: Optional[str] = None
    current_run_id: Optional[str] = None
    viz_enabled: bool = True
    viz_boxes: bool = False
    viz_masks: bool = False
    viz_box_size: float = 5.0
    viz_confmap_threshold: float = 0.1
    log_viz_table: bool = False
    delete_local_logs: Optional[bool] = None
    gallery: bool = True
    gallery_size: int = 64
    gallery_max_logs: int = 50
    gallery_labs: Optional[Dict[str, str]] = None


@define
class OptimizerConfig:
    """Configuration for optimizer.

    Attributes:
        lr: (float) Learning rate of type float. *Default*: `1e-4`.
        amsgrad: (bool) Enable AMSGrad with the optimizer. *Default*: `False`.
        weight_decay: (float) Weight decay applied to the weight matrices/kernels
            only. When set, the optimizer's parameters are split into a decayed
            group (>= 2-D weights) and a no-decay group (biases, norm weights, any
            other 1-D parameter, and position embeddings / CLS / register / mask
            tokens, including a timm model's ``no_weight_decay()`` names); each
            encoder learning-rate group (``encoder_lr_scale`` / ``layer_decay``)
            is split the same way and keeps its learning rate. ``None`` keeps the
            torch default for the optimizer applied to EVERY parameter (``0`` for
            Adam, ``0.01`` for AdamW). *Default*: `None`.
        encoder_lr_scale: (float) Learning-rate multiplier for a ``pretrained``
            backbone's encoder; the neck, decoder and heads train at ``lr``. Has no
            effect on other backbones. ``None`` = ``1.0``. Replaces
            ``model_config.backbone_config.pretrained.encoder_lr_scale``, which is
            still read (with a deprecation warning) when this is unset.
            *Default*: `None`.
        layer_decay: (float) Layer-wise learning-rate decay for a plain-ViT
            ``pretrained`` encoder: block ``i`` of ``L`` trains at
            ``encoder_lr_scale * layer_decay**(L + 1 - i)`` times ``lr``
            (embeddings decay the most). ``None`` disables it. Replaces
            ``model_config.backbone_config.pretrained.layer_decay``, which is still
            read (with a deprecation warning) when this is unset. *Default*: `None`.
        spd_lambda: (float) Projection strength of ``optimizer_name: SPDAdamW``
            (Selective Projection Decay, arXiv 2411.01713), in ``[0, 1]``. The
            decayed weights of a ``pretrained`` encoder are not decayed toward zero;
            instead, when a step moves a weight tensor further from its pretrained
            value although the gradient points back toward it (momentum carried it
            on), the increase in distance is cut by the fraction ``spd_lambda``.
            Other steps are unchanged, so the loss can still move the encoder. ``0``
            turns this off; ``1`` undoes the whole increase. Ignored by the other
            optimizers. *Default*: `0.75`.
    """

    lr: float = field(default=1e-4, validator=validators.gt(0))
    amsgrad: bool = False
    weight_decay: Optional[float] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    encoder_lr_scale: Optional[float] = field(
        default=None, validator=validators.optional(validators.gt(0))
    )
    layer_decay: Optional[float] = field(
        default=None,
        validator=validators.optional([validators.gt(0), validators.le(1)]),
    )
    spd_lambda: float = field(
        default=0.75, validator=[validators.ge(0), validators.le(1)]
    )


@define
class StepLRConfig:
    """Configuration for StepLR scheduler.

    Attributes:
        step_size: (int) Period of learning rate decay. If step_size=10, then every 10 epochs, learning rate will be reduced by a factor of gamma. *Default*: `10`.
        gamma: (float) Multiplicative factor of learning rate decay. *Default*: `0.1`.
    """

    step_size: int = field(default=10, validator=validators.gt(0))
    gamma: float = 0.1


@define
class ReduceLROnPlateauConfig:
    """Configuration for ReduceLROnPlateau scheduler.

    Attributes:
        threshold: (float) Threshold for measuring the new optimum, to only focus on significant changes. *Default*: `1e-6`.
        threshold_mode: (str) One of "rel", "abs". In rel mode, dynamic_threshold = best * ( 1 + threshold ) in max mode or best * ( 1 - threshold ) in min mode. In abs mode, dynamic_threshold = best + threshold in max mode or best - threshold in min mode. *Default*: `"abs"`.
        cooldown: (int) Number of epochs to wait before resuming normal operation after lr has been reduced. *Default*: `3`.
        patience: (int) Number of epochs with no improvement after which learning rate will be reduced. For example, if patience = 2, then we will ignore the first 2 epochs with no improvement, and will only decrease the LR after the third epoch if the loss still hasn't improved then. *Default*: `5`.
        factor: (float) Factor by which the learning rate will be reduced. new_lr = lr * factor. *Default*: `0.5`.
        min_lr: (float or List[float]) A scalar or a list of scalars. A lower bound on the learning rate of all param groups or each group respectively. *Default*: `1e-8`.
    """

    threshold: float = 1e-6
    threshold_mode: str = "abs"
    cooldown: int = 3
    patience: int = 5
    factor: float = 0.5
    min_lr: Any = field(
        default=1e-8, validator=lambda instance, attr, value: instance.validate_min_lr()
    )

    def validate_min_lr(self):
        """min_lr Validation.

        Ensures min_lr is a float>=0 or list of floats>=0
        """
        if isinstance(self.min_lr, float) and self.min_lr >= 0:
            return
        if isinstance(self.min_lr, list) and all(
            isinstance(x, float) and x >= 0 for x in self.min_lr
        ):
            return
        message = "min_lr must be a float or a list of floats."
        logger.error(message)
        raise ValueError(message)


@define
class CosineAnnealingWarmupConfig:
    """Configuration for Cosine Annealing with Linear Warmup scheduler.

    The learning rate increases linearly during warmup, then decreases following
    a cosine curve to the minimum value.

    Attributes:
        warmup_epochs: (int) Number of epochs for linear warmup phase. *Default*: `5`.
        max_epochs: (int) Total number of training epochs. Will be overridden by
            trainer's max_epochs if not specified. *Default*: `None`.
        warmup_start_lr: (float) Learning rate the warmup ramp starts from. The ramp
            leaves out its start point: epoch `e` of the warmup trains at
            `(e + 1) / (warmup_epochs + 1)` of the way to the base learning rate, so
            the first epoch does not train at `warmup_start_lr`. A per-step warmup
            (``warmup_steps``) starts there: step `s` trains at
            `s / warmup_steps` of the way. *Default*: `0.0`.
        eta_min: (float) Minimum learning rate at end of cosine decay. *Default*: `0.0`.
        warmup_steps: (int) Warmup length in optimizer steps (iterations). Setting
            it (``0`` included) switches the schedule to per-step updates: the
            learning rate changes every optimizer step instead of every epoch,
            ``warmup_epochs`` is ignored, and the cosine runs over ``max_steps``.
            ``None`` keeps the per-epoch schedule (warmup epoch ``e`` trains at
            ``(e + 1) / (warmup_epochs + 1)`` of the way to the base LR).
            *Default*: `None`.
        max_steps: (int) Total schedule length in optimizer steps when
            ``warmup_steps`` is set. ``None`` uses this schedule's ``max_epochs``
            times the optimizer steps per epoch when that is set, else the run's
            total optimizer steps (``trainer_config.max_epochs``, capped by
            ``trainer_config.max_steps``). *Default*: `None`.
    """

    warmup_epochs: int = field(default=5, validator=validators.ge(0))
    max_epochs: Optional[int] = None
    warmup_start_lr: float = field(default=0.0, validator=validators.ge(0))
    eta_min: float = field(default=0.0, validator=validators.ge(0))
    warmup_steps: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    max_steps: Optional[int] = field(
        default=None, validator=validators.optional(validators.gt(0))
    )


@define
class LinearWarmupLinearDecayConfig:
    """Configuration for Linear Warmup + Linear Decay scheduler.

    The learning rate increases linearly during warmup, then decreases linearly
    to the end learning rate.

    Attributes:
        warmup_epochs: (int) Number of epochs for linear warmup phase. *Default*: `5`.
        max_epochs: (int) Total number of training epochs. Will be overridden by
            trainer's max_epochs if not specified. *Default*: `None`.
        warmup_start_lr: (float) Learning rate the warmup ramp starts from. The ramp
            leaves out its start point: epoch `e` of the warmup trains at
            `(e + 1) / (warmup_epochs + 1)` of the way to the base learning rate, so
            the first epoch does not train at `warmup_start_lr`. A per-step warmup
            (``warmup_steps``) starts there: step `s` trains at
            `s / warmup_steps` of the way. *Default*: `0.0`.
        end_lr: (float) Learning rate at end of training. *Default*: `0.0`.
        warmup_steps: (int) Warmup length in optimizer steps; setting it switches
            the schedule to per-step updates (see
            ``CosineAnnealingWarmupConfig.warmup_steps``). *Default*: `None`.
        max_steps: (int) Total schedule length in optimizer steps when
            ``warmup_steps`` is set. ``None`` uses this schedule's ``max_epochs``
            times the optimizer steps per epoch when that is set, else the run's
            total optimizer steps (``trainer_config.max_epochs``, capped by
            ``trainer_config.max_steps``). *Default*: `None`.
    """

    warmup_epochs: int = field(default=5, validator=validators.ge(0))
    max_epochs: Optional[int] = None
    warmup_start_lr: float = field(default=0.0, validator=validators.ge(0))
    end_lr: float = field(default=0.0, validator=validators.ge(0))
    warmup_steps: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    max_steps: Optional[int] = field(
        default=None, validator=validators.optional(validators.gt(0))
    )


@define
class MultiStepLRConfig:
    """Configuration for the step-decay schedule with an optional linear warmup.

    The ViTPose / mmpose recipe: a linear warmup over ``warmup_steps`` optimizer
    steps from ``warmup_start_factor`` x the learning rate, then the learning rate
    is multiplied by ``gamma`` at every milestone. The schedule is always updated
    per optimizer step; epoch milestones are converted with the number of
    optimizer steps per epoch, so a milestone of ``170`` takes effect on the first
    step of epoch ``170`` (0-indexed), as in mmcv's ``step`` policy. Each param
    group keeps its own (encoder_lr_scale / layer_decay) learning rate ratio.

    Attributes:
        milestones: (List[int]) Increasing epochs (or steps, per
            ``milestone_unit``) at which the learning rate is multiplied by
            ``gamma``. Required. *Default*: `None`.
        gamma: (float) Multiplicative factor at each milestone. *Default*: `0.1`.
        milestone_unit: (str) ``"epoch"`` or ``"step"``. *Default*: `"epoch"`.
        warmup_steps: (int) Linear warmup length in optimizer steps. ``0``
            disables warmup. *Default*: `0`.
        warmup_start_factor: (float) Fraction of the learning rate the warmup
            starts from (mmcv's ``warmup_ratio``). *Default*: `0.001`.
    """

    milestones: Optional[List[int]] = field(
        default=None,
        validator=lambda inst, attr, val: MultiStepLRConfig.validate_milestones(val),
    )
    gamma: float = field(default=0.1, validator=validators.gt(0))
    milestone_unit: str = field(
        default="epoch", validator=validators.in_(["epoch", "step"])
    )
    warmup_steps: int = field(default=0, validator=validators.ge(0))
    warmup_start_factor: float = field(
        default=0.001, validator=[validators.gt(0), validators.le(1)]
    )

    @staticmethod
    def validate_milestones(value):
        """Validate that milestones are strictly increasing non-negative ints."""
        if value is None:
            return
        value = list(value)
        if all(isinstance(m, int) and not isinstance(m, bool) for m in value) and (
            all(m >= 0 for m in value) and all(b > a for a, b in zip(value, value[1:]))
        ):
            return
        message = (
            "multi_step_lr.milestones must be strictly increasing non-negative "
            f"integers, got {value!r}."
        )
        logger.error(message)
        raise ValueError(message)


@define
class LRSchedulerConfig:
    """Configuration for lr_scheduler.

    Only one scheduler is used. If multiple are set, priority order is:
    cosine_annealing_warmup > linear_warmup_linear_decay > multi_step_lr >
    step_lr > reduce_lr_on_plateau. ``reduce_lr_on_plateau`` is populated by
    default, so setting any other scheduler replaces it (they never stack).
    The default ``reduce_lr_on_plateau`` section stays in the saved config with a
    fixed-length schedule (``cosine_annealing_warmup``,
    ``linear_warmup_linear_decay`` or ``multi_step_lr``); it does not run. Early
    stopping stays on unless
    ``early_stopping.stop_training_on_plateau`` is ``false``, so it can end a run
    before such a schedule has finished.

    Attributes:
        step_lr: Configuration for StepLR scheduler.
        reduce_lr_on_plateau: Configuration for ReduceLROnPlateau scheduler.
        cosine_annealing_warmup: Configuration for Cosine Annealing with Linear Warmup scheduler.
        linear_warmup_linear_decay: Configuration for Linear Warmup + Linear Decay scheduler.
        multi_step_lr: Configuration for the step-decay (milestones) schedule
            with a per-step linear warmup.
    """

    step_lr: Optional[StepLRConfig] = None
    reduce_lr_on_plateau: Optional[ReduceLROnPlateauConfig] = field(
        factory=ReduceLROnPlateauConfig
    )
    cosine_annealing_warmup: Optional[CosineAnnealingWarmupConfig] = None
    linear_warmup_linear_decay: Optional[LinearWarmupLinearDecayConfig] = None
    multi_step_lr: Optional[MultiStepLRConfig] = None


#: ``lr_scheduler`` branches planned around a fixed training length, in priority
#: order (all of them outrank ``step_lr`` and ``reduce_lr_on_plateau``).
FIXED_LENGTH_LR_SCHEDULES = (
    "cosine_annealing_warmup",
    "linear_warmup_linear_decay",
    "multi_step_lr",
)


def fixed_length_lr_schedule(lr_scheduler: Any) -> Optional[str]:
    """Name of the fixed-length LR schedule that training will run, if any.

    Args:
        lr_scheduler: The ``trainer_config.lr_scheduler`` section (``DictConfig``,
            dict or `LRSchedulerConfig`), or ``None``.

    Returns:
        The highest-priority entry of `FIXED_LENGTH_LR_SCHEDULES` that is set, or
        ``None`` when the run uses ``step_lr``, ``reduce_lr_on_plateau`` or no
        scheduler.
    """
    if lr_scheduler is None:
        return None
    for name in FIXED_LENGTH_LR_SCHEDULES:
        if hasattr(lr_scheduler, "get"):
            value = lr_scheduler.get(name, None)
        else:
            value = getattr(lr_scheduler, name, None)
        if value is not None:
            return name
    return None


@define
class EarlyStoppingConfig:
    """Configuration for early_stopping.

    Attributes:
        stop_training_on_plateau: (bool) True if early stopping should be enabled, under every LR schedule. `None` is read as `True`. With a fixed-length LR schedule (`lr_scheduler.cosine_annealing_warmup`, `linear_warmup_linear_decay` or `multi_step_lr`) early stopping can end the run before the schedule has finished; set `False` to run the whole schedule. *Default*: `True`.
        min_delta: (float) Minimum change in the monitored quantity to qualify as an improvement, i.e. an absolute change of less than or equal to min_delta, will count as no improvement. *Default*: `1e-8`.
        patience: (int) Number of checks with no improvement after which training will be stopped. Under the default configuration, one check happens after every training epoch. For the ``embedding`` model type, which selects on a retrieval metric measured every ``eval.frequency`` epochs, one check happens per evaluation, so patience counts evaluations. *Default*: `10`.
    """

    min_delta: float = field(default=1e-8, validator=validators.ge(0))
    patience: int = field(default=10, validator=validators.ge(0))
    stop_training_on_plateau: Optional[bool] = True


@define
class EMAConfig:
    """Configuration for an exponential moving average (EMA) of the model weights.

    When enabled, a float32 copy of the trainable weights (and floating-point
    buffers) is updated after every optimizer step as
    ``ema = d * ema + (1 - d) * weights`` with ``d = decay * (1 - exp(-step /
    warmup_steps))`` (mmdet/RTMPose ``ExpMomentumEMA``; ``warmup_steps=0`` uses
    ``decay`` from the first step). The EMA weights are swapped in for
    validation (so ``val/loss``, epoch-end evaluation and checkpoint selection
    see them) and are what checkpoints store as ``state_dict``, so inference and
    export load them with no changes. The raw (online) weights ride along in the
    checkpoint under ``"ema"`` for resuming.

    Attributes:
        enabled: (bool) Track and use an EMA of the weights. *Default*: `False`.
        decay: (float) EMA decay after warmup (``1 - momentum``). *Default*:
            `0.9998`.
        warmup_steps: (int) Time constant (in optimizer steps) of the decay
            warmup; ``0`` disables it. *Default*: `2000`.
    """

    enabled: bool = False
    decay: float = field(default=0.9998, validator=[validators.ge(0), validators.lt(1)])
    warmup_steps: int = field(default=2000, validator=validators.ge(0))


@define
class EvalConfig:
    """Configuration for epoch-end evaluation.

    Attributes:
        enabled: (bool) Enable epoch-end evaluation metrics. *Default*: `False`.
        frequency: (int) Evaluate every N epochs. *Default*: `1`.
        oks_stddev: (float) OKS standard deviation for evaluation. *Default*: `0.025`.
        oks_scale: (float) OKS scale override. If None, uses default. *Default*: `None`.
        oks_sigmas: Per-node OKS sigmas for post-training evaluation, overriding
            ``oks_stddev``: a preset (``"coco"``, ``"crowdpose"``, ``"ochuman"``),
            ``"provenance"`` / ``"auto"`` (the GT file's ``node_sigmas``), or a list
            with one value per node. *Default*: `None`.
        coco_metrics: (bool) Also report COCOeval-faithful keypoint AP/AR
            (``coco.AP``, ``coco.AP50``, ...; see ``sleap_nn.evaluation_coco``) in
            post-training evaluation. For top-down models
            (``centered_instance``, ``multi_class_topdown``) it also switches the
            post-training predictions to the COCO protocol: no keypoint is
            dropped (``peak_threshold`` 0) and instances are rescored as mmpose
            does (stage-1 score x mean keypoint score above 0.2). Without it,
            low-confidence keypoints are dropped at 0.2, which costs several AP
            on COCO. *Default*: `False`.
        match_threshold: (float) Match threshold for post-training evaluation.
            For centroid models it is the maximum centroid distance in PIXELS
            (default `50.0`). For ``bottomup_segmentation`` it is reinterpreted
            as a minimum mask IoU in ``(0, 1]``; the default `50.0` is out of
            that range, so segmentation eval falls back to `0.5` unless you set
            a value in ``(0, 1]`` (see ``train._run_segmentation_split_eval``).
            *Default*: `50.0`.
        select_metric: (str) For the ``embedding`` model type, which retrieval /
            verification metric selects the best checkpoint (and drives early
            stopping): one of ``rank1``, ``mAP``, ``auc``, ``knn_acc`` (higher is
            better) or ``eer`` (lower is better). For the ``bbox_*`` detectors, one
            of ``bbox_mAP``, ``bbox_AP50``, ``bbox_AP75``, ``bbox_AR``, ``bbox_f1``
            or ``val_loss``; left at the default, detectors select on ``bbox_mAP``
            when ``enabled`` and on ``val/loss`` otherwise. Box and retrieval
            metrics are checked on evaluation epochs only. Ignored by every other
            model type, which selects on ``val/loss``. *Default*: `"rank1"`.
        file_nodes: (dict) With several validation files, the nodes each file is
            scored on by the epoch-end evaluation, keyed by the file's display name
            (``data_config.val_names``): a list of node names, or a string prefix
            such as ``"lab_a/"``. Files not listed are scored on the model nodes
            their skeleton has. *Default*: `None`.
        post_train_splits: (list) Splits that the post-training evaluation (after
            `fit`, with `save_ckpt`) predicts and scores, any of `"val"`, `"test"`
            and `"train"`. They run in that order, so the held-out metrics land
            first. `None` runs all three. *Default*: `None`.
        post_train_max_train_frames: (int) Predict and score only this many
            randomly chosen frames (seeded by `trainer_config.seed`) of each train
            file in the post-training evaluation. Val and test files always run in
            full. `None` uses every train frame. *Default*: `None`.
        post_train_batch_size: (int) Frames per batch for the post-training
            predictions. `None` uses `val_data_loader.batch_size` for models whose
            validation batches are whole frames, and 4 for the crop-based top-down
            models (`centered_instance`, `multi_class_topdown`,
            `centered_instance_segmentation`), whose validation batches are crops.
            *Default*: `None`.
        norm_scale: (str) Opt-in point error relative to instance size, logged next to
            the pixel distances (``eval/<file>/norm_distance/p50``, ``p95``, ``miss_rate``)
            and written to the post-training metrics (``normalized_distance_metrics``):
            ``"bbox"`` divides by ``sqrt(w x h)`` of the GT instance's linked user box (else
            of the tight box of its labeled points), ``"points"`` by that tight box; every
            labeled point the model left unpredicted counts as ``norm_missing_error``.
            ``None`` turns it off. *Default*: `None`.
        norm_missing_error: (float) Error of an unpredicted labeled point, in scale units.
            *Default*: `1.0`.
        norm_pad_frac: (float) Padding of a points box on every side, as a fraction of its
            longest side (0.1 matches a body box padded by 10% of its longest side).
            *Default*: `0.0`.
        norm_bootstrap: (int) Percentile-bootstrap resamples for 95% intervals of the
            normalized p50 / p95 / miss rate in the post-training metrics (0 = none).
            *Default*: `0`.
        norm_bootstrap_by: (str) Resampling unit of ``norm_bootstrap``: ``"frame"`` or
            ``"video"``. *Default*: `"frame"`.
        bbox_cover_metrics: (bool) For box detectors with ``enabled``: also log the share of
            GT boxes covered by a prediction (a box holding at least half of the GT box) at
            0.1 / 0.25 / 0.5 false boxes per frame, the cover-rule AP, and the covered share
            and false boxes per frame at score 0.1 (``eval/val/bbox_cover_*``; see
            :func:`sleap_nn.evaluation.compute_bbox_cover_metrics`). These read finding
            objects apart from box tightness. *Default*: `False`.
        post_train_precision: (str) Precision of the post-training predictions on
            CUDA: `"32"`, `"bf16"` or `"fp16"` (autocast). `None` follows
            `precision` (`bf16-mixed` -> `"bf16"`, `16-mixed` -> `"fp16"`), so the
            predictions run as the validation steps did. *Default*: `None`.
    """

    enabled: bool = False
    frequency: int = field(default=1, validator=validators.ge(1))
    oks_stddev: float = field(default=0.025, validator=validators.gt(0))
    oks_scale: Optional[float] = None
    oks_sigmas: Optional[Any] = None
    coco_metrics: bool = False
    match_threshold: float = field(default=50.0, validator=validators.gt(0))
    # Declared here so it is reachable from YAML at all: a structured merge against
    # this dataclass raises `ConfigKeyError` for any key it does not define, so
    # `trainer_config.eval.select_metric` in a config file could only ever fail --
    # the mode table in `model_trainer` was dead for config users and selection was
    # always rank-1. The valid names are validated there (one table, one place).
    select_metric: str = "rank1"
    file_nodes: Optional[Dict[str, Any]] = None
    post_train_splits: Optional[List[str]] = field(
        default=None,
        validator=lambda inst, attr, val: EvalConfig.validate_post_train_splits(val),
    )
    norm_scale: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(["bbox", "points"])),
    )
    norm_missing_error: float = field(default=1.0, validator=validators.ge(0))
    norm_pad_frac: float = field(default=0.0, validator=validators.ge(0))
    norm_bootstrap: int = field(default=0, validator=validators.ge(0))
    norm_bootstrap_by: str = field(
        default="frame", validator=validators.in_(["frame", "video"])
    )
    bbox_cover_metrics: bool = False
    post_train_max_train_frames: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(1))
    )
    post_train_batch_size: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(1))
    )
    post_train_precision: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(["32", "bf16", "fp16"])),
    )

    @staticmethod
    def validate_post_train_splits(value):
        """Check that `post_train_splits` only names `train`, `val` and `test`."""
        if value is None:
            return
        unknown = set(value) - {"train", "val", "test"}
        if unknown:
            raise ValueError(
                f"trainer_config.eval.post_train_splits: unknown split(s) "
                f"{sorted(unknown)}; use any of 'val', 'test', 'train'."
            )


@define
class HardKeypointMiningConfig:
    """Configuration for online hard keypoint mining.

    Attributes:
        online_mining: If True, online hard keypoint mining (OHKM) will be enabled. When this is enabled, the loss is computed per keypoint (or edge for PAFs) and sorted from lowest (easy) to highest (hard). The hard keypoint loss will be scaled to have a higher weight in the total loss, encouraging the training to focus on tricky body parts that are more difficult to learn. If False, no mining will be performed and all keypoints will be weighted equally in the loss. *Default*: `False`.
        hard_to_easy_ratio: The minimum ratio of the individual keypoint loss with respect to the lowest keypoint loss in order to be considered as "hard". This helps to switch focus on across groups of keypoints during training. *Default*: `2.0`.
        min_hard_keypoints: The minimum number of keypoints that will be considered as "hard", even if they are not below the `hard_to_easy_ratio`. *Default*: `2`.
        max_hard_keypoints: The maximum number of hard keypoints to apply scaling to. This can help when there are few very easy keypoints which may skew the ratio and result in loss scaling being applied to most keypoints, which can reduce the impact of hard mining altogether. *Default*: `None`.
        loss_scale: Factor to scale the hard keypoint losses by. *Default*: `5.0`.
        per_sample: If True, hard keypoints are ranked within each sample, over the
            nodes with non-zero loss weight (see `data_config.node_loss_mask`), and the
            loss is the mean of the selected (sample, node) losses. If False, they are
            ranked on losses summed over the batch (the behavior before sleap-nn 0.4,
            which cannot see node weights). Applies to the single-instance,
            centered-instance and bottom-up confmap heads; results differ from
            `False` for batch size > 1. *Default*: `True`.
        node_prefixes: (str or List[str]) Rank only the nodes whose names start
            with one of these prefixes (e.g. `"shared/"`): other nodes are never
            hard, keep their plain loss weight and do not count toward
            `min_hard_keypoints` / `max_hard_keypoints`. Confidence-map nodes only
            (bottom-up PAFs are mined as before). Requires `per_sample: true`.
            Not written to `training_config.yaml` while `None`. *Default*: `None`
            (every node).
    """

    online_mining: bool = False
    hard_to_easy_ratio: float = 2.0
    min_hard_keypoints: int = 2
    max_hard_keypoints: Optional[int] = None
    loss_scale: float = 5.0
    per_sample: bool = True
    node_prefixes: Optional[Any] = None


@define
class ZMQConfig:
    """Configuration of ZeroMQ-based monitoring of the training.

    ZMQ monitoring is **disabled by default** and exists for training launched
    from the SLEAP GUI, which supplies these ports itself. Each channel is
    enabled independently by setting its port; leaving a port as `None` (the
    default) keeps that channel off, and no ZMQ callback is attached.

    Attributes:
        controller_port: Port number of the endpoint to listen for command messages from, i.e. "tcp://127.0.0.1:{port_number}". Leave as `None` to disable the controller (the default). *Default*: `None`.
        controller_polling_timeout: Polling timeout in microseconds specified as an integer. This controls how long the controller waits for a command after each training batch and should be set to a small value to minimize the impact on training speed. It is rounded down to whole milliseconds (pyzmq's unit), so values under 1000 check without waiting; commands sent in the meantime are queued and still received. Only used when `controller_port` is set. *Default*: `10`.
        publish_port: Port number of the endpoint to publish updates to, i.e. "tcp://127.0.0.1:{port_number}". Leave as `None` to disable progress publishing (the default). *Default*: `None`.
    """

    controller_port: Optional[int] = None
    controller_polling_timeout: int = 10
    publish_port: Optional[int] = None


@define
class FreezeScheduleConfig:
    """Freeze part of the model for the first steps of training.

    Attributes:
        targets: (List[str]) What to freeze: ``"encoder"`` (the backbone's
            pretrained encoder), ``"embeddings"``, ``"blocks[:6]"`` (a slice of a
            plain ViT's blocks), ``"backbone"``, ``"decoder"``, ``"head"`` or a glob
            on parameter names. *Default*: ``None`` (``["encoder"]``).
        unfreeze_at_step: (int) Global step at which the targets are unfrozen;
            ``None`` keeps them frozen for the whole run. Requires the backbone's
            ``freeze: false`` (the parameters must be in the optimizer).
            *Default*: ``None``.

    Under DDP, ``find_unused_parameters`` is turned on automatically (frozen
    parameters get no gradient); an explicit
    ``trainer_strategy: ddp_find_unused_parameters_false`` is refused.
    """

    targets: Optional[List[str]] = None
    unfreeze_at_step: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )


@define
class BalancedSamplerConfig:
    """Per-file batch composition (`crop_pipeline="warp"`, the `bbox_*` models and, experimentally, the `bottomup`, `centroid` and `single_instance` models without tiling).

    Every training batch takes a fixed number of samples from each training file
    (in `train_labels_path` order), so small datasets are oversampled. With
    `per_sample`, each sample instead comes from file `g` with probability
    `weights[g]` (drawn with replacement), which mixes any number of files at any
    batch size. An epoch is
    `train_steps_per_epoch` batches summed over ranks (default: one pass over the
    training instances). Under DDP each rank draws its own stream (seed + rank)
    instead of a shard, and the stream position is saved in checkpoints, so a
    resumed run continues where it stopped.

    Attributes:
        counts: (list of int) Samples per file per batch (sum = per-GPU batch size).
        weights: (list of float) Relative share per file, rounded to
            `train_data_loader.batch_size`. Used when `counts` is `None`; equal
            shares when both are `None`.
        per_sample: (bool) Draw every sample's file at random with probability
            `weights` (normalized; equal when `None`) instead of fixed per-batch
            counts. *Default*: `False`.
        overlap_weight: (float) Experimental (may change or be removed without a
            deprecation period; no measured benefit in the developers' tests).
            `bbox_*` models with `per_sample` only: within each
            file, a frame whose labelled boxes overlap (two boxes sharing at least
            `overlap_min` of the smaller box's area) is drawn `overlap_weight` times
            as often as the file's other frames. Each file's share of the samples
            is unchanged. `1.0` leaves sampling as it is. *Default*: `1.0`.
        overlap_min: (float) Overlap of two labelled boxes, as a share of the
            smaller box, that makes a frame count for `overlap_weight`.
            *Default*: `0.25`.
        frame_weight_key: (str) **Experimental.** `bbox_*` models and
            `crop_pipeline='warp'` models, with `per_sample` only: read each
            training frame's relative sampling weight within its file from the
            labelled frame's metadata under this key
            (`LabeledFrame.metadata[key]`, a number >= 0; frames without it weigh
            `1`). Each file's share of the samples is unchanged; combines with
            `overlap_weight` by multiplying. Not written to `training_config.yaml`
            while `None`. *Default*: `None`.
        dynamic_importance_gamma: (float) **Experimental.** With `per_sample` and
            several training files, each validated as its own file (one
            `val/<name>/loss` per training file, in the same order): after every
            validation, file `g`'s sampling weight becomes
            `weights[g] * clip((L_g / median(L)) ** gamma, min_mult, max_mult)`,
            renormalized, where `L_g` is an exponential moving average of the
            file's validation loss. Files the model does worse on are drawn more.
            The weights are not saved in checkpoints (a resumed run starts again
            from `weights`). `0` disables it. *Default*: `0.0`.
        dynamic_importance_min_mult: (float) Smallest weight multiplier.
            *Default*: `0.5`.
        dynamic_importance_max_mult: (float) Largest weight multiplier.
            *Default*: `3.0`.
        dynamic_importance_ema: (float) Weight of the newest validation loss in
            the moving average. *Default*: `0.7`.
    """

    counts: Optional[List[int]] = None
    weights: Optional[List[float]] = None
    per_sample: bool = False
    overlap_weight: float = field(default=1.0, validator=validators.gt(0))
    overlap_min: float = field(
        default=0.25, validator=[validators.gt(0), validators.le(1)]
    )
    frame_weight_key: Optional[str] = None
    dynamic_importance_gamma: float = field(default=0.0, validator=validators.ge(0))
    dynamic_importance_min_mult: float = field(default=0.5, validator=validators.gt(0))
    dynamic_importance_max_mult: float = field(default=3.0, validator=validators.gt(0))
    dynamic_importance_ema: float = field(
        default=0.7, validator=[validators.gt(0), validators.le(1)]
    )


@define
class ChainLossesConfig:
    """Training-only losses on keypoint chains and labelled channels (experimental).

    For ``centered_instance`` models (``sleap_nn.training.chain_losses``). A
    keypoint chain is an ordered list of node names from an anchor node to a
    distal end; S2HAND, BLAPose and TRACE use, per sample, the chain with a
    visible distal node and the most visible nodes. Nothing is inferred from node
    names: the chains and scale pairs must be listed. None of these losses runs at
    inference or adds parameters to the model (TRACE's head is training-only and
    not saved in the model's ``state_dict``). Logged as ``train/<loss>_loss``
    (and ``train/<loss>_raw``).

    Attributes:
        keypoint_chains: (List[List]) Ordered chains of nodes, by name or by
            index into the head's ``part_names`` (>= 2 each), anchor node first. Needed by S2HAND, BLAPose and TRACE.
            *Default*: `None`.
        scale_pairs: (List[List]) Node pairs (names or indices) whose (longest visible)
            distance is the body scale of BLAPose. *Default*: `None`.
        s2hand_enabled: (bool) Directed bone-vector loss along the chain between
            the soft-argmax of the predicted maps and the labels, anchored at the
            (gradient-stopped) first visible node. *Default*: `False`.
        s2hand_grad_ratio: (float) S2HAND's weight is set each step so its
            gradient is this fraction of the confidence-map loss's on the chain
            channels. *Default*: `0.1`.
        s2hand_max_weight: (float) Cap on that weight. *Default*: `0.05`.
        soft_argmax_beta: (float) Soft-argmax inverse temperature. *Default*:
            `20.0`.
        soft_argmax_window: (int) Soft-argmax window radius (cells) around the
            argmax; `None` uses the whole map. *Default*: `7`.
        blapose_enabled: (bool) Soft-hinge penalties on predicted hops longer than
            `blapose_hop_ratio`, chains longer than `blapose_total_ratio` (x the
            body scale), and bends over 150 degrees. *Default*: `False`.
        blapose_weight: (float) BLAPose weight. *Default*: `0.002`.
        blapose_hop_ratio: (float) Longest hop, x body scale. *Default*: `0.65`.
        blapose_total_ratio: (float) Longest chain, x body scale. *Default*:
            `1.85`.
        trace_enabled: (bool) A training-only 1x1 head on the decoder features
            predicts the chain polyline (BCE upweighted where it is weakest +
            Dice). *Default*: `False`.
        trace_weight: (float) TRACE weight. *Default*: `0.002`.
        trace_bottleneck_alpha: (float) Extra weight on the weakest polyline
            pixels. *Default*: `4.0`.
        rspose_enabled: (bool) On labelled channels: foreground pixels rank above
            the hardest background pixels and by target value, and peak heights
            order by localization quality. *Default*: `False`.
        rspose_weight: (float) RSPose weight. *Default*: `0.0005`.
        rspose_k_pos: (int) Foreground pixels ranked per map. *Default*: `12`.
        rspose_k_neg: (int) Hardest background pixels per map. *Default*: `64`.
        rspose_inst_sort_weight: (float) Weight of the peak-height sorting term.
            *Default*: `0.25`.
        fisher_split_enabled: (bool) Enable diagonal-Fisher channel subspace
            decorrelation and last-block parameter stability regularization.
            *Default*: `False`.
        fisher_split_weight: (float) Loss weight for the diagonal-Fisher block
            split regularizer. *Default*: `0.0`.
        fisher_split_blocks: (int) Number of final transformer blocks tracked by
            the diagonal-Fisher stability anchor. *Default*: `3`.
        fisher_split_ema: (float) Online EMA decay for diagonal-Fisher
            importance and parameter anchors in ``[0, 1]``. *Default*: `0.95`.
    """

    keypoint_chains: Optional[List[List[Any]]] = None
    scale_pairs: Optional[List[List[Any]]] = None
    s2hand_enabled: bool = False
    s2hand_grad_ratio: float = field(default=0.1, validator=validators.gt(0))
    s2hand_max_weight: float = field(default=0.05, validator=validators.ge(0))
    soft_argmax_beta: float = field(default=20.0, validator=validators.gt(0))
    soft_argmax_window: Optional[int] = 7
    blapose_enabled: bool = False
    blapose_weight: float = field(default=0.002, validator=validators.ge(0))
    blapose_hop_ratio: float = field(default=0.65, validator=validators.gt(0))
    blapose_total_ratio: float = field(default=1.85, validator=validators.gt(0))
    trace_enabled: bool = False
    trace_weight: float = field(default=0.002, validator=validators.ge(0))
    trace_bottleneck_alpha: float = field(default=4.0, validator=validators.ge(0))
    rspose_enabled: bool = False
    rspose_weight: float = field(default=0.0005, validator=validators.ge(0))
    rspose_k_pos: int = field(default=12, validator=validators.ge(1))
    rspose_k_neg: int = field(default=64, validator=validators.ge(1))
    rspose_inst_sort_weight: float = field(default=0.25, validator=validators.ge(0))
    fisher_split_enabled: bool = False
    fisher_split_weight: float = field(default=0.0, validator=validators.ge(0))
    fisher_split_blocks: int = field(default=3, validator=validators.ge(1))
    fisher_split_ema: float = field(
        default=0.95, validator=[validators.ge(0), validators.le(1)]
    )

    @property
    def any_enabled(self) -> bool:
        """Whether any loss is on."""
        return (
            self.s2hand_enabled
            or self.blapose_enabled
            or self.trace_enabled
            or self.rspose_enabled
            or self.fisher_split_enabled
        )


#: Older ``trainer_config`` section names read as current ones at load:
#: ``{old section: (new section, {old key: new key})}``. Empty: configs must use
#: the current names (an old name fails as an unknown key). Adding an entry here
#: is all it takes to accept an older spelling.
LEGACY_TRAINER_SECTIONS: Dict[str, Tuple[str, Dict[str, str]]] = {}


def apply_legacy_trainer_sections(cfg, renames=None) -> bool:
    """Rename older ``trainer_config`` sections and keys in place (see above).

    Args:
        cfg: A full training config (``DictConfig``).
        renames: The table to apply (default :data:`LEGACY_TRAINER_SECTIONS`).

    Returns:
        Whether any section was renamed. A config with both the old and the new
        section keeps the new one.
    """
    from omegaconf import OmegaConf, open_dict

    renames = LEGACY_TRAINER_SECTIONS if renames is None else renames
    trainer = OmegaConf.select(cfg, "trainer_config", default=None)
    if trainer is None or not any(old in trainer for old in renames):
        return False
    with open_dict(trainer):
        for old, (new_name, keys) in renames.items():
            if old not in trainer:
                continue
            section = trainer.pop(old)
            if section is not None and trainer.get(new_name) is None:
                section = OmegaConf.to_container(section, resolve=False)
                for a, b in keys.items():
                    if a in section:
                        section[b] = section.pop(a)
                trainer[new_name] = section
            logger.warning(
                f"trainer_config.{old} is read as trainer_config.{new_name} "
                f"({keys}); rename it in the config."
            )
    return True


@define
class GramAnchoringConfig:
    """Gram anchoring of a pretrained ViT encoder to its frozen original (experimental).

    Adds ``weight * ||X_S X_S^T - X_G X_G^T||^2 / (m * P^2)`` to the training loss
    (Gram anchoring, DINOv3, arXiv 2508.10104, Sec. 4.3): ``X_S`` are the
    student's last-tap patch tokens and ``X_G`` those of a frozen copy of the
    pretrained encoder, both L2-normalized per token, over a random sub-batch of
    ``m`` images with ``P`` tokens each. It keeps the fine-tuned encoder's
    patch-to-patch similarity structure close to the pretrained one. The teacher is
    built only for training (never at inference), is kept outside the model's
    ``state_dict``, and is never saved in checkpoints.

    Supported for ``bbox_detr`` with a ``pretrained`` (timm plain ViT) backbone.

    Attributes:
        enabled: (bool) Turn Gram anchoring on. *Default*: `False`.
        weight: (float) Loss weight. *Default*: `0.05`.
        sub_batch_size: (int) Images per step the teacher runs on (a random subset
            of the batch). *Default*: `8`.
        scale_factor: (int) ``1`` or ``2``: the teacher sees the sub-batch at this
            many times the input resolution, and its token map is resized
            (bicubic) back to the student's grid. *Default*: `1`.
        teacher_model_name: (str) timm Hub id of the teacher. ``None`` uses the
            backbone's own ``pretrained.model_name``. *Default*: `None`.
        teacher_weights: (bool) Load the teacher's pretrained weights (downloaded
            when not cached). ``False`` builds it randomly initialized (tests).
            *Default*: `True`.
        gram_anchor_psc_k: (int) With ``k > 0``, project the top-``k`` principal
            directions of the teacher's final-layer tokens on uniform white noise
            out of the teacher tokens before the Gram matrix (subspace
            cancellation), so the anchor ignores the directions
            the encoder fires on for structureless input. ``0`` disables it.
            *Default*: `0`.
    """

    enabled: bool = False
    weight: float = field(default=0.05, validator=validators.ge(0))
    sub_batch_size: int = field(default=8, validator=validators.ge(1))
    scale_factor: int = field(default=1, validator=validators.in_([1, 2]))
    teacher_model_name: Optional[str] = None
    teacher_weights: bool = True
    gram_anchor_psc_k: int = field(default=0, validator=validators.ge(0))


@define
class DistillationConfig:
    """DWPose-style knowledge distillation (Yang et al. 2023, arXiv 2307.15880).

    Experimental: it may change or be removed without a deprecation period, its
    defaults are untuned, and it showed no measured benefit in the developers' tests.

    **Stage 1** (teacher -> student) adds to the supervised loss
    ``r(t) * (alpha * L_feat + beta * L_heatmap)``:

    * ``L_feat``: MSE between the teacher's deepest backbone feature (a plain
      ViT's last tapped token map, else the bottleneck) and the student's, mapped
      to the teacher's channels by a trainable 1x1 projector. The projector is
      dropped from saved checkpoints.
    * ``L_heatmap``: MSE between teacher and student confidence maps over the
      nodes they share BY NAME (a COCO-17 teacher can teach a larger student
      skeleton), node-weighted like the supervised loss (see
      ``mask_unlabeled_nodes``).
    * ``r(t) = 1 - t / T`` over the run's optimizer steps (``decay``; stage 1
      only by default).

    **Stage 2** (head self-distillation): the student's own trained head
    becomes the teacher; everything except ``trainable`` is frozen (and kept in
    eval mode when the whole backbone is frozen), ``trainable`` is
    re-initialized, and the new head learns ``gamma * L_heatmap`` against the
    old one (no supervised loss by default, as in DWPose).

    The teacher is frozen, in eval mode, outside the state dict, optimizer and
    checkpoints, and is replicated on every DDP rank without DDP wrapping.

    **Box detectors** (``bbox_centernet``, ``bbox_ssd``, ``bbox_detr``;
    experimental, stage 1 only): the teacher is a trained box detector of any of
    the three styles, and ``L_heatmap`` is replaced by ``L_box``, the student's
    own detection loss against the teacher's detections on the same training
    frame (scores >= ``teacher_score_threshold``; categories matched by name, or
    one category to one; the teacher must detect every student category) used as
    targets. ``L_feat`` is as above (a ``bbox_detr``
    backbone's last tapped token map). ``beta`` weights ``L_box``; ``gamma``,
    ``teacher_crop_size``, ``mask_unlabeled_nodes`` and ``trainable`` do not
    apply.

    Attributes:
        teacher: (str) Teacher model directory (``training_config.yaml`` +
            ``best.ckpt``) or a ``.ckpt`` next to its ``training_config.yaml``.
            Required for stage 1. Stage 2: the stage-1 student to load and
            refine; ``None`` uses the student's own weights as initialized (e.g.
            by ``model_config.init_from``). *Default*: ``None``.
        stage: (int) ``1`` (teacher -> student) or ``2`` (head self-distillation).
            *Default*: ``1``.
        alpha: (float) Feature loss weight (stage 1; ``0`` skips the feature
            term and builds no projector). *Default*: ``1.0``.
        beta: (float) Heatmap loss weight (stage 1); box detectors: the weight of
            the loss against the teacher's boxes. *Default*: ``1.0``.
        gamma: (float) Heatmap loss weight (stage 2). *Default*: ``1.0``.
        supervised_weight: (float) Weight of the supervised loss. ``None`` = 1 at
            stage 1 and 0 at stage 2. *Default*: ``None``.
        decay: (str) ``"linear"`` (``max(min_weight, 1 - t / T)``), ``"cosine"``
            (cosine decay from ``1.0`` to ``min_weight``), or ``"none"``
            (constant weights). ``None`` = ``"linear"`` at stage 1 and ``"none"``
            at stage 2 (where the distillation term is the whole loss).
            *Default*: ``None``.
        min_weight: (float) Lower floor of the distillation weight schedule
            ``r(t)`` for ``linear`` and ``cosine`` decay, in ``[0, 1]``.
            *Default*: ``0.0``.
        teacher_input_scale: (float) The teacher sees the student's input crop
            resampled by this factor (e.g. ``1.5`` for a 384x288 teacher and a
            256x192 student). Its outputs are resized back to the student's
            grids. This only upsamples the student's pixels; prefer
            ``teacher_crop_size`` where it is available. *Default*: ``1.0``.
        teacher_crop_size: (int or [height, width]) Stage 1 with
            ``preprocessing.crop_pipeline: warp`` (``centered_instance``): the
            training loader also cuts each crop's window at this size (e.g.
            ``[384, 288]`` for a 384x288 teacher and a 256x192 student; same
            aspect ratio as ``crop_size``, a multiple of the teacher's
            ``max_stride``) from the same decoded frame with the same
            augmentation draw, and the teacher reads that real high-resolution
            crop (``teacher_image`` in the batch) instead of an upsampled
            student crop. Its outputs are resized back to the student's grids.
            Training only; exclusive with ``teacher_input_scale``.
            *Default*: ``None``.
        mask_unlabeled_nodes: (bool) Weight the heatmap term by the batch's
            ``node_weights`` (data_config.node_loss_mask), so nodes the sample's
            source did not label get no teacher signal. ``False`` distills every
            shared node everywhere (DWPose's unmasked logit loss). No effect
            without ``node_weights`` in the batch. The ProbPose term follows it
            only with ``probpose_node_weights``. *Default*: ``True``.
        canonical_node_indices: (List[int]) Student node indices that
            ``mask_unlabeled_nodes`` keeps at weight 1 on every sample, so they
            are distilled even where the sample's source did not label them.
            *Default*: ``None``.
        node_groups: (Dict[str, float]) Per-node weights of the distillation
            terms that work per node (heatmap, ProbPose), by node-name group, so a
            few nodes of one kind keep a set share of the loss next to many of
            another. The same mapping as ``data_config.node_group_weights.groups``:
            node-name prefix -> share (> 0); a node belongs to the group of the
            longest prefix it starts with, ``"*"`` takes every node no other
            prefix matches, and every distilled node must match one. A group's
            share is spread equally over its distilled nodes; shares are
            renormalized over the groups that have one. Applied on every sample
            whether or not the node is labeled; with ``mask_unlabeled_nodes`` the
            weight is the ``node_weights`` mask times this. The distillation terms
            are weighted by this only, never by ``data_config.node_group_weights``.
            E.g. ``{"shared/": 0.5, "*": 0.5}`` gives the ``shared/*`` nodes half
            of each term and all other nodes the other half. Not for box
            detectors. *Default*: ``None`` (every node weighs the same).
        probpose_node_weights: (bool) With ``mask_unlabeled_nodes``, weight the
            ProbPose term (``probpose_kd_weight``) by the ``node_weights`` mask
            as the heatmap term is, so the student is not pulled toward the
            teacher's visibility on nodes the sample's source did not label.
            ``False`` keeps the ProbPose term over every shared node (weighted
            only by ``node_groups``). *Default*: ``False``.
        trainable: (List[str]) Stage 2: selectors (as in
            ``model_config.init_from``) of what is re-initialized and trained;
            everything else is frozen. Use e.g. ``["head", "backbone.vit_dec"]``
            to retrain a ViTPose decoder too. *Default*: ``None``
            (``["head"]``).
        teacher_precision: (str) ``"bf16"`` runs the teacher under bf16 autocast
            on CUDA; ``"32"`` in the training precision. *Default*: ``"bf16"``.
        teacher_score_threshold: (float) Box detectors only: the teacher's
            detections with at least this score are the student's distillation
            targets. *Default*: ``0.5``.
        gram_kd_weight: (float) Stage-1 pose Gram subspace distillation weight
            (``0.0`` disables it). *Default*: ``0.0``.
        gram_spatial_weight: (float) Relative weight of the spatial Gram
            (``F F^T``) term inside pose Gram KD. *Default*: ``1.0``.
        gram_channel_weight: (float) Relative weight of the channel Gram
            (``F^T F``) term inside pose Gram KD. *Default*: ``1.0``.
        gram_max_tokens: (int) Maximum spatial tokens used for pose Gram KD
            (strided subsampling when ``H * W > gram_max_tokens``).
            *Default*: ``768``.
        probpose_kd_weight: (float) Stage-1 pose distillation weight on
            ``ProbPoseHead`` sigmoid probabilities (``0.0`` disables it).
            *Default*: ``0.0``.
        eoks_kd_weight: (float) Stage-1 pose distillation weight on
            ``ProbPoseEOKS`` sigmoid predictions via Smooth-L1 (``0.0`` disables
            it). *Default*: ``0.0``.
        chirality_kd_weight: (float) Stage-1 pose distillation weight on
            ``ChiralityHead`` raw logits via MSE (``0.0`` disables it).
            *Default*: ``0.0``.
    """

    teacher: Optional[str] = None
    stage: int = field(default=1, validator=validators.in_([1, 2]))
    alpha: float = field(default=1.0, validator=validators.ge(0))
    beta: float = field(default=1.0, validator=validators.ge(0))
    gamma: float = field(default=1.0, validator=validators.ge(0))
    supervised_weight: Optional[float] = field(
        default=None, validator=validators.optional(validators.ge(0))
    )
    decay: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(["linear", "cosine", "none"])),
    )
    min_weight: float = field(
        default=0.0, validator=[validators.ge(0), validators.le(1)]
    )
    teacher_input_scale: float = field(
        default=1.0,
        validator=[
            validators.gt(0),
            lambda instance, attr, value: instance.validate_teacher_crop_size(
                attr, value
            ),
        ],
    )
    teacher_crop_size: Optional[Any] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_teacher_crop_size(
            attr, value
        ),
    )
    mask_unlabeled_nodes: bool = True
    canonical_node_indices: Optional[List[int]] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_canonical_node_indices(
            attr, value
        ),
    )
    node_groups: Optional[Dict[str, float]] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_node_groups(
            attr, value
        ),
    )
    probpose_node_weights: bool = False
    trainable: Optional[List[str]] = None
    teacher_precision: str = field(
        default="bf16", validator=validators.in_(["bf16", "32"])
    )
    teacher_score_threshold: float = field(
        default=0.5, validator=[validators.ge(0), validators.le(1)]
    )
    gram_kd_weight: float = field(default=0.0, validator=validators.ge(0))
    gram_spatial_weight: float = field(default=1.0, validator=validators.ge(0))
    gram_channel_weight: float = field(default=1.0, validator=validators.ge(0))
    gram_max_tokens: int = field(default=768, validator=validators.ge(1))
    probpose_kd_weight: float = field(default=0.0, validator=validators.ge(0))
    eoks_kd_weight: float = field(default=0.0, validator=validators.ge(0))
    chirality_kd_weight: float = field(default=0.0, validator=validators.ge(0))

    def validate_canonical_node_indices(self, attr=None, value=None):
        """Validate ``canonical_node_indices``: None or a list of non-negative ints."""
        if value is None:
            return
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise ValueError(
                "trainer_config.distillation.canonical_node_indices must be a list of "
                f"non-negative ints (or None), got {value!r}."
            )
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(
                    "trainer_config.distillation.canonical_node_indices entries must be "
                    f"non-negative ints, got {item!r}."
                )

    def validate_node_groups(self, attr=None, value=None):
        """``node_groups``: a mapping like ``data_config.node_group_weights.groups``."""
        if value is None:
            return
        from collections.abc import Mapping

        from omegaconf import OmegaConf

        from sleap_nn.config.data_config import _validate_node_groups

        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value)
        try:
            if not isinstance(value, Mapping):
                raise ValueError(
                    "must map node-name prefixes to shares, e.g. "
                    f'{{"shared/": 0.5, "*": 0.5}}, got {value!r}.'
                )
            _validate_node_groups(self, attr, value)
        except (TypeError, ValueError) as e:
            message = f"trainer_config.distillation.node_groups: {e}"
            logger.error(message)
            raise ValueError(message) from e

    def validate_teacher_crop_size(self, attr=None, new=None):
        """`teacher_crop_size`: an int or `[height, width]`, stage 1 only.

        The validator of both `teacher_crop_size` and `teacher_input_scale`
        (``attr`` / ``new``: the field being validated and its incoming value,
        which on assignment is not set yet), so the two cannot be combined even
        when one is assigned after construction.
        """
        name = getattr(attr, "name", None)
        value = new if name == "teacher_crop_size" else self.teacher_crop_size
        scale = new if name == "teacher_input_scale" else self.teacher_input_scale
        if value is None:
            return
        if parse_hw(value) is None:
            message = (
                "trainer_config.distillation.teacher_crop_size must be an int or "
                f"[height, width], got {value!r}."
            )
        elif self.stage != 1:
            message = (
                "trainer_config.distillation.teacher_crop_size is a stage-1 option "
                "(stage 2's teacher is the student itself)."
            )
        elif scale != 1.0:
            message = (
                "trainer_config.distillation: set teacher_crop_size or "
                "teacher_input_scale, not both."
            )
        else:
            return
        logger.error(message)
        raise ValueError(message)

    def __attrs_post_init__(self):
        """Stage 1 needs a teacher."""
        if self.stage == 1 and not self.teacher:
            message = "trainer_config.distillation: stage 1 needs a `teacher`."
            logger.error(message)
            raise ValueError(message)


@define
class CoordinateLossesConfig:
    """Coordinate losses through a frozen linear keypoint autoencoder (experimental).

    For ``centered_instance`` models only. A soft-argmax (integral regression, Sun
    et al. 2018) turns each predicted confidence map into differentiable
    coordinates in crop pixels, and one of two terms goes through a frozen
    affine-combining autoencoder (Sárándi, Hermans and Leibe 2023): ``W_enc``
    (``L x J``) maps ``J`` keypoint channels to ``L`` latent points and ``W_dec``
    (``J x L``) maps them back. Set exactly one of the two weights:

    * ``consistency``: the head predicts the ``J`` channels as usual (the
      confidence-map loss is unchanged) and ``consistency * |P - W_dec W_enc P|_1``
      is added, ``P`` being the soft-argmax coordinates. The head's part names
      must be the autoencoder's channel names (any order).
    * ``decoded``: the head predicts the ``L`` latent points (its channels become
      ``latent_00``, ``latent_01``, ...) and the whole loss is
      ``decoded * |W_dec Q - Y|_1`` over the channels each sample labels, ``Q``
      being the soft-argmax latent points and ``Y`` the labelled coordinates
      (weighted by the per-node weights). The saved model is a plain
      centered-instance model that predicts the latent points; decode them with
      ``W_dec``. No confidence-map loss is computed, so the latent maps' height
      is arbitrary: predict with a very low ``peak_threshold`` (e.g. ``-1e9``).
      Post-training evaluation is turned off for this term.

    Off unless set; runs without it save nothing new in ``training_config.yaml``.

    Attributes:
        autoencoder: (str) Path to the ``.npz`` file with ``W_enc`` (``L x J``),
            ``W_dec`` (``J x L``), ``names`` (the ``J`` channel names) and,
            optionally, ``latent_partner`` (the left/right partner index of each
            latent point, itself for a centre point). Rows of both matrices must
            sum to 1 (affine combinations), so the terms do not depend on where the
            crop sits in the frame. Required.
        consistency: (float) Weight of the consistency term. *Default*: ``0.0``.
        decoded: (float) Weight of the decoded-coordinate term. *Default*: ``0.0``.
        soft_argmax_beta: (float) Inverse temperature of the soft-argmax: the
            coordinates are the expectation over ``softmax(beta * map)``. Over a
            whole map trained towards Gaussians of height 1 the flat background
            needs a large value (``20``); too large a value narrows the peak below
            a grid cell and rounds the estimate towards the grid. *Default*:
            ``20.0``.
        soft_argmax_window: (int) Run the soft-argmax only over the grid cells
            within this many cells of each map's maximum (``None``: the whole map,
            as in Sun et al. 2018). A window of about ``3 * sigma`` cells (the
            head's ``sigma`` is in grid cells) with ``soft_argmax_beta: 10``
            locates Gaussian peaks to about 0.2 cells even on noisy maps.
            *Default*: ``None``.
        data_head: (dict) Filled in by training for the ``decoded`` term: the head
            settings the data loader uses (``part_names`` of the labelled channels
            and the anchor settings), since the saved head describes the latent
            points. Leave unset. *Default*: ``None``.
    """

    autoencoder: Optional[str] = None
    consistency: float = field(default=0.0, validator=validators.ge(0))
    decoded: float = field(default=0.0, validator=validators.ge(0))
    soft_argmax_beta: float = field(default=20.0, validator=validators.gt(0))
    soft_argmax_window: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(1))
    )
    data_head: Optional[Dict[str, Any]] = None

    def __attrs_post_init__(self):
        """Require the autoencoder and exactly one term."""
        message = None
        if not self.autoencoder:
            message = "trainer_config.coordinate_losses needs `autoencoder` (.npz)."
        elif (self.consistency > 0) == (self.decoded > 0):
            message = (
                "trainer_config.coordinate_losses: set exactly one of `consistency` "
                "and `decoded` above 0 (the consistency term needs the head to "
                "predict the autoencoder's channels, the decoded term its latent "
                "points)."
            )
        if message is not None:
            logger.error(message)
            raise ValueError(message)


@define
class QATConfig:
    """Quantization-aware training (QAT) for ``sleap-nn export --precision nvfp4``.

    Swaps the selected ``nn.Linear`` layers for NVFP4 fake-quantized ones
    (:class:`~sleap_nn.training.qat.NVFP4LinearQAT`: FP4 values in blocks of
    ``block_size`` with FP8 block scales, as the TensorRT engine computes them,
    straight-through gradients), after ``model_config.init_from`` is applied and
    before distillation, compilation, the weight EMA and the optimizer are set up.
    Each layer tracks its input's activation ``amax``; checkpoints carry it
    (``nvfp4_act_amax``) and ``nvfp4_act_amax.json`` is written next to them,
    where the exporter picks it up. The state dict is unchanged, so a QAT
    checkpoint loads into a plain model. Off unless set (``null``), and training
    without it is unchanged. See ``docs/guides/quantization-aware-training.md``.

    Attributes:
        format: (str) The quantized format; only ``"nvfp4"``. *Default*: ``"nvfp4"``.
        targets: (list of str) Module-name globs of the linear layers to train
            quantized (e.g. ``["backbone.enc.*.mlp.fc*"]``). ``None``: every linear
            layer of the plain-ViT encoder (what the exporter quantizes by
            default). *Default*: ``None``.
        block_size: (int) Values per FP8 block scale (TensorRT: 16). *Default*:
            ``16``.
        amax_ema_decay: (float) Decay of each layer's running EMA of the batch
            activation ``amax`` (training quantizes with ``max(batch amax, EMA)``;
            the exported ``amax`` is the running maximum). *Default*: ``0.98``.
    """

    format: str = field(default="nvfp4", validator=validators.in_(["nvfp4"]))
    targets: Optional[List[str]] = None
    block_size: int = field(default=16, validator=validators.in_([16]))
    amax_ema_decay: float = field(
        default=0.98, validator=[validators.ge(0), validators.lt(1)]
    )


@define
class TrainerConfig:
    """Configuration for trainer.

    Attributes:
        train_data_loader: (Note: Any parameters from Torch's DataLoader could be used.)
        val_data_loader: (Similar to train_data_loader)
        model_ckpt: (Note: Any parameters from Lightning's ModelCheckpoint could be used.)
        trainer_num_devices: (int) Number of devices to use or "auto" to let Lightning decide. If `None`, it defaults to `"auto"` when `trainer_device_indices` is also `None`, otherwise its value is inferred from trainer_device_indices. Default: None.
        trainer_device_indices: (list) List of device indices to use. For example, `[0, 1]` selects two devices and overrides `trainer_devices`, while `[2]` with `trainer_devices=2` still runs only on `device 2` (not two devices). If `None`, the number of devices is taken from `trainer_devices`, starting from index 0. Default: `None`.
        trainer_accelerator: (str) One of the ("cpu", "gpu", "mps", "auto"). "auto" recognises the machine the model is running on and chooses the appropriate accelerator for the Trainer to be connected to. *Default*: `"auto"`.
        profiler: (str) Profiler for pytorch Trainer. One of ["advanced", "passthrough", "pytorch", "simple"]. *Default*: `None`.
        trainer_strategy: (str) Training strategy, one of ["auto", "ddp", "fsdp", "ddp_find_unused_parameters_false", "ddp_find_unused_parameters_true", ...]. This supports any training strategy that is supported by `lightning.Trainer`. *Default*: `"auto"`.
        enable_progress_bar: (bool) When True, enables printing the logs during training. *Default*: `True`.
        min_train_steps_per_epoch: (int) Minimum number of iterations in a single epoch. (Useful if model is trained with very few data points). Refer limit_train_batches parameter of Torch Trainer. For ``embedding``, one iteration is a P x K batch (``objective.sampler``), not ``train_data_loader.batch_size`` samples. *Default*: `200`.
        train_steps_per_epoch: (int) Number of minibatches (steps) to train for in an epoch. If set to `None`, this is set to the number of batches in the training data (for ``embedding``, the number of P x K batches that covers it once) or `min_train_steps_per_epoch`, whichever is largest. *Default*: `None`. **Note**: With multiple devices this counts batches summed over ALL devices (so an epoch stays one pass over the data): each device runs `train_steps_per_epoch / trainer_devices` optimizer steps per epoch. `min_train_steps_per_epoch` is counted the same way.
        balanced_sampler: (BalancedSamplerConfig) Per-file batch composition for `crop_pipeline="warp"`, `bbox_*` and (experimental) `bottomup` / `centroid` / `single_instance` training (`counts` or `weights` per training file, or per-sample `weights`). *Default*: `None` (plain shuffling).
        visualize_preds_during_training: (bool) If set to `True`, sample predictions (keypoints + confidence maps) are saved to `viz` folder in the ckpt dir and in wandb table. *Default*: `False`.
        keep_viz: (bool) If set to `True`, the `viz` folder will be kept after training. If `False`, the `viz` folder will be deleted after training. Only applies when `visualize_preds_during_training` is `True`. *Default*: `False`.
        viz_img_format: (str) Image format for the visualization figures saved to the local `viz` folder, one of `"png"` or `"jpg"`. `"jpg"` produces much smaller files, which helps when training a battery of models on the same dataset (#644). Only applies when `visualize_preds_during_training` is `True`. *Default*: `"png"`.
        save_preview: (bool) If `True`, cache a small dataset preview in the ckpt dir: one frame (`preview.jpg`) with its ground truth (`preview.gt.json`) and, after post-training evaluation, the model's predictions on it (`preview.pred.json`). *Default*: `True`.
        max_epochs: (int) Maximum number of epochs to run. *Default*: `100`.
        seed: (int) Seed value for the current experiment. This ensures deterministic train/val splits across runs, which is critical for safe checkpoint resume. *Default*: `42`.
        use_wandb: (bool) True to enable wandb logging. *Default*: `False`.
        save_ckpt: (bool) True to enable checkpointing. *Default*: `False`.
        ckpt_dir: (str) Directory path where the `<run_name>` folder is created. **Default**: `"."` (the working dir)
        run_name: (str) Name of the current run. The ckpts will be created in `<ckpt_dir>/<run_name>`. If `None`, a run name is generated with `<timestamp>_<head_name>`. *Default*: `None`.
        resume_ckpt_path: (str) Path to `.ckpt` file from which training is resumed. *Default*: `None`.
        reseed_on_resume: (bool) When training resumes from `resume_ckpt_path`, seed `random`, numpy and torch with `seed + current_epoch` before the first resumed epoch. Without it a resumed run is seeded with `seed` again, so on one device without an epoch-aware sampler its first epoch repeats the original run's first epoch: the same order and the same augmentation draws. The embedding sampler uses the epoch and rank to choose batches independently of this flag. *Default*: `False`.
        wandb: (Only if use_wandb is True, else skip this)
        optimizer_name: (str) Optimizer to be used. One of ["Adam", "AdamW", "SPDAdamW"] (``SPDAdamW``: AdamW with Selective Projection Decay of a ``pretrained`` encoder toward its pretrained weights, see ``optimizer.spd_lambda``). *Default*: `"Adam"`.
        optimizer: create an optimizer configuration
        lr_scheduler: create an lr_scheduler configuration
        early_stopping: create an early_stopping configuration
        ema: Weight EMA configuration (``EMAConfig``); off by default.
        freeze_schedule: Freeze part of the model for the first steps
            (``FreezeScheduleConfig``); off by default.
        distillation: Teacher -> student / head self-distillation
            (``DistillationConfig``); off by default.
        gram_anchoring: Experimental Gram anchoring of a pretrained ViT encoder to
            its frozen original (``GramAnchoringConfig``); off by default.
        chain_losses: Experimental training-only losses on keypoint chains and
            labelled channels for ``centered_instance`` models
            (``ChainLossesConfig``); off by default.
        coordinate_losses: Experimental coordinate losses through a frozen linear
            keypoint autoencoder for ``centered_instance`` models
            (``CoordinateLossesConfig``); off by default, and left out of the
            saved ``training_config.yaml`` when unset.
        qat: Experimental NVFP4 quantization-aware training (``QATConfig``); off by
            default.
        zmq: Zmq config with publish and controller port addresses.
        precision: (str) Lightning training precision: `"32"` (full fp32), `"bf16-mixed"` (bf16 autocast, fp32 weights/optimizer; recommended on Ampere+ GPUs), or `"16-mixed"` (fp16 autocast with a gradient scaler). *Default*: `"32"`.
        float32_matmul_precision: (str) Passed to `torch.set_float32_matmul_precision` for the duration of `fit` on CUDA, and restored afterwards. `"high"` lets fp32 matmuls use TF32 tensor cores (~1.4-1.6x faster ViT training on Ampere+; ~10 mantissa bits for matmul inputs, fp32 accumulation); `"highest"` forces strict fp32 matmuls; `None` leaves the process setting untouched (PyTorch's default is `"highest"`). cuDNN convolutions already use TF32 by default (`torch.backends.cudnn.allow_tf32`) and are not affected. Has no effect under `bf16-mixed`/`16-mixed` autocast regions, only on ops that stay fp32. *Default*: `None`.
        compile: (bool or str) `torch.compile` the model (backbone + heads) for training and validation; `true` = `"default"` mode, or one of `"reduce-overhead"`, `"max-autotune"`, `"max-autotune-no-cudagraphs"`. Compiles in place, so checkpoint keys are unchanged. The first steps are slow while compiling. *Default*: `False`.
        gradient_clip_val: (float) Clip gradients at this value (see `gradient_clip_algorithm`). `None` disables clipping. *Default*: `None`.
        gradient_clip_algorithm: (str) `"norm"` (global L2 norm) or `"value"`. *Default*: `"norm"`.
        accumulate_grad_batches: (int) Accumulate gradients over this many batches per optimizer step (effective batch = `batch_size x num_devices x accumulate_grad_batches`). *Default*: `1`.
        log_every_n_steps: (int) How often step-level metrics (e.g. `loss`) are sent to the loggers (wandb). Each logged step forces a host-device sync, so large-batch runs should use ~50. *Default*: `1`.
        max_steps: (int) Total optimizer-step budget. Training stops at `max_steps` or `max_epochs`, whichever comes first (set `max_epochs: -1` to train by steps only; epoch-based LR schedulers then need their own `max_epochs`). `None` = no step limit. *Default*: `None`.
        val_check_interval: (int or float) Run validation every N training batches (int, counted across epoch boundaries, so it may exceed `train_steps_per_epoch`) or every fraction of an epoch (float in `(0, 1]`). With an int, validation no longer runs at every epoch end, and early-stopping `patience` counts validation runs. `None` = once per epoch. *Default*: `None`.
        throughput_log_every_n_steps: (int) Window (in training batches) for the `ThroughputMonitor` callback, which logs train-only samples/s, iteration time, data-wait time and fraction, GPU idle fraction, peak GPU memory and the LR of every param group under `perf/*`. `0`/`None` disables it. *Default*: `50`.
        confmap_fg_bg_diagnostics: (bool) Log the confmap foreground/background MSE split (`{train,val}/confmap_loss_{fg,bg}`, `confmap_fg_frac`). `None` = only for `centroid` models. *Default*: `None`.
        dataset_residual_rank: (int) Low-rank bottleneck width for the
            training-only per-dataset residual head on ``centered_instance``
            models (auto-sized from ``len(data_config.train_labels_path)`` and
            stripped on inference/safetensors export). ``0`` disables it.
            *Default*: ``0``.
        dataset_residual_l2: (float) L2 shrinkage penalty weight on the
            training-only per-dataset residual head. ``0.0`` disables the L2
            penalty. *Default*: ``0.0``.
    """

    train_data_loader: TrainDataLoaderConfig = field(factory=TrainDataLoaderConfig)
    val_data_loader: ValDataLoaderConfig = field(factory=ValDataLoaderConfig)
    model_ckpt: ModelCkptConfig = field(factory=ModelCkptConfig)
    trainer_devices: Optional[Any] = field(
        default=None,
        validator=lambda inst, attr, val: TrainerConfig.validate_trainer_devices(val),
    )
    trainer_device_indices: Optional[List[int]] = None
    trainer_accelerator: str = "auto"
    profiler: Optional[str] = None
    trainer_strategy: str = "auto"
    enable_progress_bar: bool = True
    min_train_steps_per_epoch: int = 200
    train_steps_per_epoch: Optional[int] = None
    balanced_sampler: Optional[BalancedSamplerConfig] = None
    visualize_preds_during_training: bool = False
    keep_viz: bool = False
    viz_img_format: str = "png"
    save_preview: bool = True
    max_epochs: int = 100
    seed: Optional[int] = 42
    use_wandb: bool = False
    save_ckpt: bool = False
    ckpt_dir: Optional[str] = "."
    run_name: Optional[str] = None
    resume_ckpt_path: Optional[str] = None
    reseed_on_resume: bool = False
    wandb: WandBConfig = field(factory=WandBConfig)
    optimizer_name: str = field(
        default="Adam",
        validator=lambda inst, attr, val: TrainerConfig.validate_optimizer_name(val),
    )
    optimizer: OptimizerConfig = field(factory=OptimizerConfig)
    lr_scheduler: Optional[LRSchedulerConfig] = field(factory=LRSchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(factory=EarlyStoppingConfig)
    ema: EMAConfig = field(factory=EMAConfig)
    freeze_schedule: Optional[FreezeScheduleConfig] = None
    distillation: Optional[DistillationConfig] = None
    gram_anchoring: Optional[GramAnchoringConfig] = None
    chain_losses: Optional[ChainLossesConfig] = None
    coordinate_losses: Optional[CoordinateLossesConfig] = None
    qat: Optional[QATConfig] = None
    online_hard_keypoint_mining: Optional[HardKeypointMiningConfig] = field(
        factory=HardKeypointMiningConfig
    )
    zmq: Optional[ZMQConfig] = field(factory=ZMQConfig)  # Required for SLEAP GUI
    eval: EvalConfig = field(factory=EvalConfig)  # Epoch-end evaluation config
    precision: Any = field(
        default="32",
        validator=lambda inst, attr, val: TrainerConfig.validate_precision(val),
    )
    float32_matmul_precision: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(["highest", "high", "medium"])),
    )
    compile: Any = field(
        default=False,
        validator=lambda inst, attr, val: TrainerConfig.validate_compile(val),
    )
    gradient_clip_val: Optional[float] = field(
        default=None, validator=validators.optional(validators.gt(0))
    )
    gradient_clip_algorithm: str = field(
        default="norm", validator=validators.in_(["norm", "value"])
    )
    accumulate_grad_batches: int = field(default=1, validator=validators.ge(1))
    log_every_n_steps: int = field(default=1, validator=validators.ge(1))
    max_steps: Optional[int] = field(
        default=None, validator=validators.optional(validators.ge(1))
    )
    val_check_interval: Optional[Any] = field(
        default=None,
        validator=lambda inst, attr, val: TrainerConfig.validate_val_check_interval(
            val
        ),
    )
    throughput_log_every_n_steps: Optional[int] = field(
        default=50, validator=validators.optional(validators.ge(0))
    )
    confmap_fg_bg_diagnostics: Optional[bool] = None
    dataset_residual_rank: int = field(default=0, validator=validators.ge(0))
    dataset_residual_l2: float = field(default=0.0, validator=validators.ge(0))

    @staticmethod
    def validate_precision(value):
        """Validate the Lightning training precision."""
        if str(value) in TRAINER_PRECISIONS:
            return True
        message = (
            f"precision must be one of {sorted(TRAINER_PRECISIONS)}, got {value!r}."
        )
        logger.error(message)
        raise ValueError(message)

    @staticmethod
    def validate_val_check_interval(value):
        """Validate `val_check_interval` (int >= 1 batches, or a float in (0, 1])."""
        if value is None:
            return True
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return True
        if isinstance(value, float) and 0.0 < value <= 1.0:
            return True
        message = (
            "val_check_interval must be an int >= 1 (training batches) or a float "
            f"in (0, 1] (fraction of an epoch), got {value!r}."
        )
        logger.error(message)
        raise ValueError(message)

    @staticmethod
    def validate_compile(value):
        """Validate the `compile` option (bool or a `torch.compile` mode)."""
        if isinstance(value, bool) or value is None or value in COMPILE_MODES:
            return True
        message = (
            f"compile must be a bool or one of {list(COMPILE_MODES)}, got {value!r}."
        )
        logger.error(message)
        raise ValueError(message)

    @staticmethod
    def validate_optimizer_name(value):
        """Validate that optimizer_name is one of the allowed values."""
        if value not in ["Adam", "AdamW", "SPDAdamW"]:
            message = "optimizer_name must be one of: Adam, AdamW, SPDAdamW"
            logger.error(message)
            raise ValueError(message)
        return True

    @staticmethod
    def validate_trainer_devices(value):
        """Validate the value of trainer_devices."""
        if value is None:
            return
        if isinstance(value, int) and value >= 0:
            return
        if isinstance(value, str) and value == "auto":
            return
        message = "trainer_devices must be an integer >= 0, or the string 'auto'."
        logger.error(message)
        raise ValueError(message)


def trainer_mapper(legacy_config: dict) -> TrainerConfig:
    """Map the legacy trainer configuration to the new trainer configuration.

    Args:
        legacy_config: A dictionary containing the legacy trainer configuration.

    Returns:
        An instance of `TrainerConfig` with the mapped configuration.
    """
    legacy_config_optimization = legacy_config.get("optimization", {})
    legacy_config_outputs = legacy_config.get("outputs", {})
    run_name = legacy_config_outputs.get("run_name", None)
    run_name = run_name if run_name is not None else ""
    run_name_prefix = legacy_config_outputs.get("run_name_prefix", "")
    run_name_suffix = legacy_config_outputs.get("run_name_suffix", "")
    run_name = (
        run_name_prefix
        if run_name_prefix is not None
        else "" + run_name + run_name_suffix if run_name_prefix is not None else ""
    )
    run_name = None if run_name == "" else run_name

    trainer_cfg_args = {}
    train_dataloader_cfg_args = {}
    val_dataloader_cfg_args = {}
    model_ckpt_cfg_args = {}
    optimizer_cfg_args = {}
    lr_scheduler_cfg_args = {}
    reduce_lr_on_plateau_cfg_args = {}
    early_stopping_cfg_args = {}
    zmq_cfg_args = {}
    online_hard_keypoint_mining_cfg_args = {}

    # train dataloader
    if legacy_config_optimization.get("batch_size", None) is not None:
        train_dataloader_cfg_args["batch_size"] = legacy_config_optimization[
            "batch_size"
        ]

    if legacy_config_optimization.get("online_shuffling", None) is not None:
        train_dataloader_cfg_args["shuffle"] = legacy_config_optimization[
            "online_shuffling"
        ]

    if legacy_config_optimization.get("num_workers", None) is not None:
        train_dataloader_cfg_args["num_workers"] = legacy_config_optimization[
            "num_workers"
        ]

    trainer_cfg_args["train_data_loader"] = TrainDataLoaderConfig(
        **train_dataloader_cfg_args
    )

    # val dataloader
    if legacy_config_optimization.get("batch_size", None) is not None:
        val_dataloader_cfg_args["batch_size"] = legacy_config_optimization["batch_size"]

    if legacy_config_optimization.get("num_workers", None) is not None:
        val_dataloader_cfg_args["num_workers"] = legacy_config_optimization[
            "num_workers"
        ]

    trainer_cfg_args["val_data_loader"] = ValDataLoaderConfig(**val_dataloader_cfg_args)

    # model ckpt
    if (
        legacy_config_outputs.get("checkpointing", {}).get("latest_model", None)
        is not None
    ):
        model_ckpt_cfg_args["save_last"] = legacy_config_outputs["checkpointing"][
            "latest_model"
        ]

    trainer_cfg_args["model_ckpt"] = ModelCkptConfig(**model_ckpt_cfg_args)

    if legacy_config_outputs.get("save_visualizations", None) is not None:
        trainer_cfg_args["visualize_preds_during_training"] = legacy_config_outputs[
            "save_visualizations"
        ]

    # Handle legacy delete_viz_images parameter
    if legacy_config_outputs.get("keep_viz_images", None) is not None:
        trainer_cfg_args["keep_viz"] = legacy_config_outputs["keep_viz_images"]

    if legacy_config_optimization.get("epochs", None) is not None:
        trainer_cfg_args["max_epochs"] = legacy_config_optimization["epochs"]

    if legacy_config_optimization.get("min_batches_per_epoch", None) is not None:
        trainer_cfg_args["min_train_steps_per_epoch"] = legacy_config_optimization[
            "min_batches_per_epoch"
        ]

    if legacy_config_optimization.get("batches_per_epoch", None) is not None:
        trainer_cfg_args["train_steps_per_epoch"] = legacy_config_optimization[
            "batches_per_epoch"
        ]

    trainer_cfg_args["save_ckpt"] = True
    trainer_cfg_args["ckpt_dir"] = (
        Path(legacy_config_outputs.get("runs_folder", "."))
    ).as_posix()
    trainer_cfg_args["run_name"] = run_name

    trainer_cfg_args["optimizer_name"] = re.sub(
        r"^[a-z]",
        lambda x: x.group().upper(),
        legacy_config_optimization.get("optimizer", "adam"),
    )
    if legacy_config_optimization.get("initial_learning_rate", None) is not None:
        optimizer_cfg_args["lr"] = legacy_config_optimization["initial_learning_rate"]

    trainer_cfg_args["optimizer"] = OptimizerConfig(**optimizer_cfg_args)

    if (
        legacy_config_optimization.get("learning_rate_schedule", {}).get(
            "reduce_on_plateau", None
        )
        is not None
    ):
        if legacy_config_optimization["learning_rate_schedule"]["reduce_on_plateau"]:
            if (
                legacy_config_optimization.get("learning_rate_schedule", {}).get(
                    "plateau_min_delta", None
                )
                is not None
            ):
                reduce_lr_on_plateau_cfg_args["threshold"] = legacy_config_optimization[
                    "learning_rate_schedule"
                ]["plateau_min_delta"]

            if (
                legacy_config_optimization.get("learning_rate_schedule", {}).get(
                    "plateau_cooldown", None
                )
                is not None
            ):
                reduce_lr_on_plateau_cfg_args["cooldown"] = legacy_config_optimization[
                    "learning_rate_schedule"
                ]["plateau_cooldown"]

            if (
                legacy_config_optimization.get("learning_rate_schedule", {}).get(
                    "reduction_factor", None
                )
                is not None
            ):
                reduce_lr_on_plateau_cfg_args["factor"] = legacy_config_optimization[
                    "learning_rate_schedule"
                ]["reduction_factor"]

            if (
                legacy_config_optimization.get("learning_rate_schedule", {}).get(
                    "plateau_patience", None
                )
                is not None
            ):
                reduce_lr_on_plateau_cfg_args["patience"] = legacy_config_optimization[
                    "learning_rate_schedule"
                ]["plateau_patience"]

            if (
                legacy_config_optimization.get("learning_rate_schedule", {}).get(
                    "min_learning_rate", None
                )
                is not None
            ):
                reduce_lr_on_plateau_cfg_args["min_lr"] = legacy_config_optimization[
                    "learning_rate_schedule"
                ]["min_learning_rate"]

            lr_scheduler_cfg_args["reduce_lr_on_plateau"] = ReduceLROnPlateauConfig(
                **reduce_lr_on_plateau_cfg_args
            )

    trainer_cfg_args["lr_scheduler"] = LRSchedulerConfig(**lr_scheduler_cfg_args)

    if (
        legacy_config_optimization.get("early_stopping", {}).get(
            "stop_training_on_plateau", None
        )
        is not None
    ):
        early_stopping_cfg_args["stop_training_on_plateau"] = (
            legacy_config_optimization["early_stopping"]["stop_training_on_plateau"]
        )
        if (
            legacy_config_optimization.get("early_stopping", {}).get(
                "plateau_min_delta", None
            )
            is not None
        ):
            early_stopping_cfg_args["min_delta"] = legacy_config_optimization[
                "early_stopping"
            ]["plateau_min_delta"]

        if (
            legacy_config_optimization.get("early_stopping", {}).get(
                "plateau_patience", None
            )
            is not None
        ):
            early_stopping_cfg_args["patience"] = legacy_config_optimization[
                "early_stopping"
            ]["plateau_patience"]

    trainer_cfg_args["early_stopping"] = EarlyStoppingConfig(**early_stopping_cfg_args)

    if (
        legacy_config_optimization.get("hard_keypoint_mining", {}).get(
            "online_mining", None
        )
        is not None
    ):
        if legacy_config_optimization["hard_keypoint_mining"]["online_mining"]:
            online_hard_keypoint_mining_cfg_args["online_mining"] = True

        if (
            legacy_config_optimization.get("hard_keypoint_mining", {}).get(
                "hard_to_easy_ratio", None
            )
            is not None
        ):
            online_hard_keypoint_mining_cfg_args["hard_to_easy_ratio"] = (
                legacy_config_optimization["hard_keypoint_mining"]["hard_to_easy_ratio"]
            )

        if (
            legacy_config_optimization.get("hard_keypoint_mining", {}).get(
                "min_hard_keypoints", None
            )
            is not None
        ):
            online_hard_keypoint_mining_cfg_args["min_hard_keypoints"] = (
                legacy_config_optimization["hard_keypoint_mining"]["min_hard_keypoints"]
            )

        if (
            legacy_config_optimization.get("hard_keypoint_mining", {}).get(
                "max_hard_keypoints", None
            )
            is not None
        ):
            online_hard_keypoint_mining_cfg_args["max_hard_keypoints"] = (
                legacy_config_optimization["hard_keypoint_mining"]["max_hard_keypoints"]
            )

        if (
            legacy_config_optimization.get("hard_keypoint_mining", {}).get(
                "loss_scale", None
            )
            is not None
        ):
            online_hard_keypoint_mining_cfg_args["loss_scale"] = (
                legacy_config_optimization["hard_keypoint_mining"]["loss_scale"]
            )

    trainer_cfg_args["online_hard_keypoint_mining"] = HardKeypointMiningConfig(
        **online_hard_keypoint_mining_cfg_args
    )

    legacy_zmq = legacy_config_outputs.get("zmq", {}) or {}

    # ZMQ monitoring is opt-in: only carry the ports over when the legacy config
    # actually enabled the corresponding channel. `subscribe_to_controller` /
    # `publish_updates` are booleans, so a `False` here must leave the port unset
    # (i.e. ZMQ off) rather than being treated as "present".
    if legacy_zmq.get("subscribe_to_controller", False) and legacy_zmq.get(
        "controller_address", None
    ):
        zmq_cfg_args["controller_port"] = int(
            legacy_zmq["controller_address"].split(":")[-1]
        )

    if legacy_zmq.get("publish_updates", False) and legacy_zmq.get(
        "publish_address", None
    ):
        zmq_cfg_args["publish_port"] = int(legacy_zmq["publish_address"].split(":")[-1])

    if legacy_zmq.get("controller_polling_timeout", None) is not None:
        zmq_cfg_args["controller_polling_timeout"] = legacy_zmq[
            "controller_polling_timeout"
        ]

    trainer_cfg_args["zmq"] = ZMQConfig(**zmq_cfg_args)

    return TrainerConfig(**trainer_cfg_args)
