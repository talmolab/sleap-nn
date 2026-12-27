"""This module has the LightningModule classes for all model types."""

from collections.abc import Mapping, Sequence
from typing import Optional, Union, Dict, Any, List, Tuple
import math
import time
from torch import nn
import torch.nn.functional as F
import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig
import lightning as L
from torchvision.models.swin_transformer import (
    Swin_T_Weights,
    Swin_S_Weights,
    Swin_B_Weights,
    Swin_V2_T_Weights,
    Swin_V2_S_Weights,
    Swin_V2_B_Weights,
)
from torchvision.models.convnext import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Tiny_Weights,
    ConvNeXt_Small_Weights,
    ConvNeXt_Large_Weights,
)
from sleap_nn.inference.topdown import (
    CentroidCrop,
    FindInstancePeaks,
    TopDownMultiClassFindInstancePeaks,
)
from sleap_nn.inference.single_instance import SingleInstanceInferenceModel
from sleap_nn.inference.bottomup import (
    BottomUpInferenceModel,
    BottomUpMultiClassInferenceModel,
)
from sleap_nn.inference.paf_grouping import PAFScorer
from sleap_nn.inference.segmentation import BottomUpSegmentationInferenceModel
from sleap_nn.architectures.model import Model
from sleap_nn.data.normalization import EMBEDDING_STD_FLOOR, normalize_on_gpu
from sleap_nn.training.losses import (
    compute_ohkm_loss,
    compute_weighted_mse_loss,
    compute_weighted_ohkm_loss,
    per_node_mse,
    compute_bce_dice_loss,
    compute_masked_smooth_l1,
    build_contrastive_masks,
    compute_centroid_focal_loss,
    compute_centernet_focal_loss,
    compute_masked_l1,
    compute_ssd_loss,
    get_contrastive_loss,
)
from sleap_nn.data.bboxes import bbox_head_categories, collate_set_targets
from sleap_nn.data.detr_augmentation import batch_scale, resize_batch
from sleap_nn.inference.bbox import BBoxDecoder
from loguru import logger
from sleap_nn.training.utils import (
    xavier_init_weights,
    plot_confmaps,
    plot_img,
    plot_peaks,
    VisualizationData,
)
import matplotlib

matplotlib.use(
    "Agg"
)  # Use non-interactive backend to avoid tkinter issues on Windows CI
import matplotlib.pyplot as plt
from sleap_nn.config.utils import get_backbone_type_from_cfg, get_model_type_from_cfg
from sleap_nn.config.trainer_config import (
    CosineAnnealingWarmupConfig,
    LinearWarmupLinearDecayConfig,
    LRSchedulerConfig,
    ReduceLROnPlateauConfig,
    StepLRConfig,
)
from sleap_nn.training.optim import (
    SPDAdamW,
    is_embedding_or_token,
    no_weight_decay_names,
    resolve_encoder_lr_options,
    split_weight_decay,
)
from sleap_nn.training.detr import build_set_criterion
from sleap_nn.training.schedulers import (
    LinearWarmupCosineAnnealingLR,
    LinearWarmupLinearDecayLR,
    LinearWarmupMultiStepLR,
)
from sleap_nn.config.get_config import get_backbone_config
from sleap_nn.config.model_config import resolve_embedding_objective
from sleap_nn.legacy_models import (
    load_legacy_model_weights,
)
from sleap_nn.training.weight_transfer import (
    CHECKPOINT_HEADS_KEY,
    init_from_checkpoint,
    model_head_channels,
    reinit as reinit_selected,
)
from sleap_nn.training.distillation import drop_distiller_keys
from sleap_nn.training.coordinate_losses import build_coordinate_losses


def _build_chain_losses(config, model):
    """The experimental ``trainer_config.chain_losses`` suite, or ``None`` when off."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.select(config, "trainer_config.chain_losses", default=None)
    if cfg is None:
        return None
    kwargs = OmegaConf.to_container(cfg, resolve=True)
    if not any(
        kwargs.get(k)
        for k in (
            "s2hand_enabled",
            "blapose_enabled",
            "trace_enabled",
            "rspose_enabled",
            "fisher_split_enabled",
        )
    ):
        return None
    from sleap_nn.training.chain_losses import ChainLossSuite

    cm = config.model_config.head_configs.centered_instance.confmaps
    stride = int(cm.output_stride)
    return ChainLossSuite(
        part_names=list(cm.part_names),
        output_stride=stride,
        feat_channels=int(model.backbone.decoder_stride_to_filters[stride]),
        **kwargs,
    )


def _build_dataset_residual_head(config, model):
    """Build training-only ``DatasetResidualHead`` when ``dataset_residual_rank > 0``."""
    from omegaconf import OmegaConf

    rank = int(
        OmegaConf.select(config, "trainer_config.dataset_residual_rank", default=0) or 0
    )
    if rank <= 0:
        return None
    train_paths = OmegaConf.select(
        config, "data_config.train_labels_path", default=None
    )
    if isinstance(train_paths, str):
        num_datasets = 1
    elif train_paths is not None:
        num_datasets = len(train_paths)
    else:
        num_datasets = 0
    num_datasets = max(1, int(num_datasets))
    from sleap_nn.architectures.heads import DatasetResidualHead

    cm = config.model_config.head_configs.centered_instance.confmaps
    stride = int(cm.output_stride)
    feat_ch = int(model.backbone.decoder_stride_to_filters[stride])
    return DatasetResidualHead(
        in_channels=feat_ch,
        num_nodes=len(cm.part_names),
        num_datasets=num_datasets,
        rank=rank,
    )


#: Stride of the confidence maps drawn from a SimCC model's outputs for pictures.
SIMCC_VIS_STRIDE = 2

#: Prefix of the chain-loss suite's (training-only) weights in a ``state_dict``.
CHAIN_LOSSES_PREFIX = "chain_losses."
#: Checkpoint key the chain-loss suite's weights are saved under.
CHAIN_LOSSES_CHECKPOINT_KEY = "chain_losses"
#: Prefix of the training-only dataset residual head's weights in a ``state_dict``.
DATASET_RESIDUAL_PREFIX = "dataset_residual_head."
#: Checkpoint key the dataset residual head's weights are saved under.
DATASET_RESIDUAL_CHECKPOINT_KEY = "dataset_residual_head"

#: ``trainer_config.optimizer_name`` -> optimizer class.
OPTIMIZERS = {
    "Adam": torch.optim.Adam,
    "AdamW": torch.optim.AdamW,
    "SPDAdamW": SPDAdamW,
}

#: Model types whose training step consumes ``trainer_config.gram_anchoring``.
GRAM_ANCHORING_MODEL_TYPES = ("bbox_detr", "centered_instance")

MODEL_WEIGHTS = {
    "Swin_T_Weights": Swin_T_Weights,
    "Swin_S_Weights": Swin_S_Weights,
    "Swin_B_Weights": Swin_B_Weights,
    "Swin_V2_T_Weights": Swin_V2_T_Weights,
    "Swin_V2_S_Weights": Swin_V2_S_Weights,
    "Swin_V2_B_Weights": Swin_V2_B_Weights,
    "ConvNeXt_Base_Weights": ConvNeXt_Base_Weights,
    "ConvNeXt_Tiny_Weights": ConvNeXt_Tiny_Weights,
    "ConvNeXt_Small_Weights": ConvNeXt_Small_Weights,
    "ConvNeXt_Large_Weights": ConvNeXt_Large_Weights,
}


def _outputs_to_fp32(outputs):
    """Upcast floating tensors in an inference output to float32.

    Under ``bf16-mixed``/``16-mixed`` the inference layers return half-precision
    peaks and confidence maps, and ``.numpy()`` cannot convert bfloat16. Integer
    and uint8 tensors (e.g. images) are returned unchanged. Dicts, lists and
    tuples are converted recursively.
    """
    if torch.is_tensor(outputs):
        if outputs.is_floating_point() and outputs.dtype != torch.float32:
            return outputs.float()
        return outputs
    if isinstance(outputs, dict):
        return {k: _outputs_to_fp32(v) for k, v in outputs.items()}
    if isinstance(outputs, (list, tuple)):
        return type(outputs)(_outputs_to_fp32(v) for v in outputs)
    return outputs


def _bbox_crop_points_to_frame(points, batch: dict, i: int) -> np.ndarray:
    """Map box-scaled-crop keypoints of sample ``i`` to original-frame pixels.

    Args:
        points: ``(n_nodes, 2)`` keypoints in the model's (input-scaled) crop pixels.
        batch: A batch from a ``crop_mode="bbox"`` dataset (``crop_window``,
            ``crop_scale``, ``input_scale``, ``eff_scale``; an oriented crop's
            ``crop_affine_inv`` is used instead of the window when present).
        i: Sample index in the batch.
    """
    from sleap_nn.data.instance_cropping import points_from_crop

    pts = torch.as_tensor(np.asarray(points), dtype=torch.float32)[None]
    pts = pts / float(batch["input_scale"][i])
    if "crop_affine_inv" in batch:
        from sleap_nn.data.oriented_crop import apply_affine_points

        m_inv = batch["crop_affine_inv"][i].reshape(1, 2, 3).float().cpu()
        frame = apply_affine_points(pts, m_inv)[0]
        return (frame / float(batch["eff_scale"][i])).numpy()
    window = batch["crop_window"][i].reshape(1, 4).float().cpu()
    scale = batch["crop_scale"][i].reshape(1, 2).float().cpu()
    frame = points_from_crop(pts, window, scale)[0]
    return (frame / float(batch["eff_scale"][i])).numpy()


#: Model types whose confidence-map head channels are the nodes the batch's
#: ``node_weights`` describe, so node-group loss weights and node-restricted hard
#: keypoint mining apply to them.
NODE_GROUP_MODEL_TYPES = ("single_instance", "centered_instance", "bottomup")


def _batch_size(batch: Dict) -> int:
    """Number of samples of a batch, from its image or keypoint tensor."""
    for key in ("instance_image", "image", "instance", "confidence_maps"):
        value = batch.get(key, None)
        if torch.is_tensor(value):
            return int(value.shape[0])
    raise ValueError("Cannot tell the batch size: the batch has no image tensor.")


def _setup_node_group_options(lightning_model, config: DictConfig) -> None:
    """Set ``node_group_weighting`` / ``ohkm_node_mask`` from the config.

    ``data_config.node_group_weights`` becomes a
    :class:`~sleap_nn.data.node_weights.NodeGroupWeighting` over the head's
    ``part_names``, and ``trainer_config.online_hard_keypoint_mining.node_prefixes``
    a ``(n_nodes,)`` bool mask of the nodes mining may rank. Both stay ``None``
    when unset.

    Raises:
        ValueError: For a model type that does not train per-node weighted
            confidence maps, a head without ``part_names``, or ``node_prefixes``
            with ``per_sample: false``.
    """
    from sleap_nn.data.node_weights import NodeGroupWeighting, node_prefix_mask

    groups_cfg = OmegaConf.select(
        config, "data_config.node_group_weights", default=None
    )
    prefixes = OmegaConf.select(
        config, "trainer_config.online_hard_keypoint_mining.node_prefixes", default=None
    )
    if groups_cfg is None and prefixes is None:
        return
    model_type = lightning_model.model_type
    what = (
        "data_config.node_group_weights"
        if groups_cfg is not None
        else "trainer_config.online_hard_keypoint_mining.node_prefixes"
    )
    if model_type not in NODE_GROUP_MODEL_TYPES:
        raise ValueError(
            f"{what} applies to the {list(NODE_GROUP_MODEL_TYPES)} model types, not "
            f"{model_type!r}."
        )
    names = OmegaConf.select(
        config,
        f"model_config.head_configs.{model_type}.confmaps.part_names",
        default=None,
    )
    if not names:
        raise ValueError(f"{what} needs the confidence-map head's part_names.")
    names = [str(n) for n in names]
    if groups_cfg is not None:
        weighting = NodeGroupWeighting(
            names,
            OmegaConf.to_container(groups_cfg.groups),
            mode=str(groups_cfg.mode),
        )
        lightning_model.node_group_weighting = weighting
        logger.info(
            f"Node group loss weights ({weighting.mode}): {weighting.summary()}"
        )
    if prefixes is not None:
        if not lightning_model.ohkm_per_sample:
            raise ValueError(
                "trainer_config.online_hard_keypoint_mining.node_prefixes needs "
                "per_sample: true."
            )
        if not isinstance(prefixes, str):
            prefixes = [str(p) for p in prefixes]
        mask = node_prefix_mask(names, prefixes)
        lightning_model.ohkm_node_mask = torch.from_numpy(mask)
        logger.info(
            f"Hard keypoint mining ranks {int(mask.sum())} of {len(names)} nodes "
            f"(prefixes {prefixes})."
        )


class LightningModel(L.LightningModule):
    """Base PyTorch Lightning Module for all sleap-nn models.

    This class is a sub-class of Torch Lightning Module to configure the training and validation steps.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
        init_from: Optional `InitFromConfig` (or dict): shape-tolerant,
            skeleton-aware initialization from another checkpoint plus optional
            re-initialization, applied after every other weight source.

    Attributes:
        weight_decay: Weight decay for the weight matrices only (see
            `sleap_nn.training.optim.split_weight_decay`), or ``None`` for the
            optimizer's torch default on every parameter. Set after construction
            from ``trainer_config.optimizer.weight_decay`` by
            `get_lightning_model_from_config` (the subclasses' constructors do not
            take it).
        encoder_lr_scale: Learning-rate multiplier for a ``pretrained`` encoder,
            or ``None`` to keep the backbone's own. Set like ``weight_decay``, from
            `sleap_nn.training.optim.resolve_encoder_lr_options`.
        layer_decay: Layer-wise learning-rate decay for a plain-ViT ``pretrained``
            encoder, or ``None`` to keep the backbone's own. Set like
            ``encoder_lr_scale``.
        spd_lambda: Projection strength of the ``SPDAdamW`` optimizer
            (``trainer_config.optimizer.spd_lambda``). Set like ``weight_decay``.
        gram_anchor: The frozen Gram-anchoring teacher
            (`sleap_nn.training.gram_anchoring.DINOv3GramAnchor`) when
            ``trainer_config.gram_anchoring`` is enabled, else ``None``. Set by
            `get_lightning_model_from_config` (training only); not a submodule, so
            it is never in the ``state_dict``.
    """

    weight_decay: Optional[float] = None
    encoder_lr_scale: Optional[float] = None
    layer_decay: Optional[float] = None
    spd_lambda: float = 0.75
    gram_anchor: Optional[Any] = None
    # Online hard keypoint mining ranks nodes per sample (over nodes with nonzero
    # `node_weights`) unless set False, which restores the batch-level ranking of
    # `compute_ohkm_loss`. Set from `trainer_config.online_hard_keypoint_mining.
    # per_sample` by `get_lightning_model_from_config`.
    ohkm_per_sample: bool = True
    # Node-group loss weights (`data_config.node_group_weights`): a
    # `sleap_nn.data.node_weights.NodeGroupWeighting` applied to the confmap
    # node weights by `_get_node_weights`; None = off.
    node_group_weighting: Optional[Any] = None
    # `(n_nodes,)` bool: the nodes hard keypoint mining may rank
    # (`online_hard_keypoint_mining.node_prefixes`); None = every node.
    ohkm_node_mask: Optional[torch.Tensor] = None

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__()
        # `trainer_config.distillation` (set by `attach_distillation`): adds the
        # teacher -> student loss to the supported training steps.
        self.distiller = None
        # Experimental training-only chain-loss suite (`_build_chain_losses`); an
        # instance attribute (not a class one) so the submodule set later is found.
        self.chain_losses = None
        # Training-only low-rank per-dataset residual head (`_build_dataset_residual_head`).
        self.dataset_residual_head = None
        self.negative_loss_weight = negative_loss_weight
        self.init_from = init_from
        self.transfer_reports = []
        self.model_type = model_type
        self.backbone_type = backbone_type
        if not isinstance(backbone_config, DictConfig):
            backbone_cfg = get_backbone_config(backbone_config)
            config = OmegaConf.structured(backbone_cfg)
            OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
            config = DictConfig(config)
        else:
            config = backbone_config
        self.backbone_config = config
        self.head_configs = head_configs
        self.pretrained_backbone_weights = pretrained_backbone_weights
        self.pretrained_head_weights = pretrained_head_weights
        self.in_channels = self.backbone_config[f"{self.backbone_type}"]["in_channels"]
        self.input_expand_channels = self.in_channels
        self.init_weights = init_weights
        self.lr_scheduler = lr_scheduler
        self.online_mining = online_mining
        self.hard_to_easy_ratio = hard_to_easy_ratio
        self.min_hard_keypoints = min_hard_keypoints
        self.max_hard_keypoints = max_hard_keypoints
        self.loss_scale = loss_scale
        self.optimizer = optimizer
        self.lr = learning_rate
        self.amsgrad = amsgrad

        self.model = Model(
            backbone_type=self.backbone_type,
            backbone_config=self.backbone_config[f"{self.backbone_type}"],
            head_configs=self.head_configs[self.model_type],
            model_type=self.model_type,
        )

        if len(self.head_configs[self.model_type]) > 1:
            self.loss_weights = [
                (
                    self.head_configs[self.model_type][x].loss_weight
                    if self.head_configs[self.model_type][x].loss_weight is not None
                    else 1.0
                )
                for x in self.head_configs[self.model_type]
            ]

        self.training_loss = {}
        self.val_loss = {}
        self.learning_rate = {}

        # For epoch-averaged loss tracking. Sums stay on the device (a tensor once
        # the first step has run) so no step forces a host sync; they are read
        # back once per epoch in `on_train_epoch_end`.
        self._epoch_loss_sum = 0.0
        self._epoch_loss_count = 0
        self._epoch_node_loss_sum = None
        self._epoch_node_loss_count = 0
        # Validation run inside the train epoch (excluded from train throughput).
        self._epoch_val_time = 0.0
        # Confmap fg/bg MSE diagnostic: None = centroid models only (set from
        # `trainer_config.confmap_fg_bg_diagnostics` by the config factory).
        self.confmap_fg_bg_diagnostics = None

        # For throughput logging (samples/frames per second).
        self._epoch_sample_count = 0
        self._samples_per_frame_cache = None

        # For epoch-end evaluation
        self.val_predictions: List[Dict] = []
        self.val_ground_truth: List[Dict] = []
        self._collect_val_predictions: bool = False

        # Multi-file validation: one display name per validation labels file (set
        # by the trainer when there are several). Batches carrying `labels_idx`
        # then also log `val/<name>/loss` and `val/macro/loss`.
        self.val_file_names: Optional[List[str]] = None
        self._val_file_num: Optional[torch.Tensor] = None
        self._val_file_den: Optional[torch.Tensor] = None

        # Initialization for encoder and decoder stacks.
        if self.init_weights == "xavier":
            self.model.apply(xavier_init_weights)
            if hasattr(self.model, "reset_zero_init_heads"):
                self.model.reset_zero_init_heads()

        # Pre-trained weights for the encoder stack - only for swint and convnext
        if self.backbone_type == "convnext" or self.backbone_type == "swint":
            if (
                self.backbone_config[f"{self.backbone_type}"]["pre_trained_weights"]
                is not None
            ):
                ckpt = MODEL_WEIGHTS[
                    self.backbone_config[f"{self.backbone_type}"]["pre_trained_weights"]
                ].DEFAULT.get_state_dict(progress=True, check_hash=True)
                self.model.backbone.enc.load_state_dict(ckpt, strict=False)

        # External pretrained (HuggingFace) backbone: the wrapper loaded its
        # weights in __init__, but the xavier init above clobbered them (it runs
        # on every Conv2d/Linear). Re-apply the snapshotted pretrained weights, then
        # freeze the encoder if requested. Mirrors the convnext/swint ordering.
        if self.backbone_type == "dinov2_windowed":
            # Same for RF-DETR's DINOv2 (when `weights` is set).
            self.model.backbone.reload_pretrained_weights()
        if self.backbone_type == "pretrained":
            self.model.backbone.reload_pretrained_weights()
            if getattr(self.model.backbone, "freeze", False):
                self.model.backbone.freeze_encoder()

        # Initializing backbone (encoder + decoder) with trained ckpts
        if self.pretrained_backbone_weights is not None:
            logger.info(
                f"Loading backbone weights from `{self.pretrained_backbone_weights}` ..."
            )
            if self.pretrained_backbone_weights.endswith((".ckpt", ".safetensors")):
                # Strict by default on this route, as before `init_from` existed:
                # a tensor that does not fit raises unless `init_from.strict` is
                # false (then matching tensors load and the rest are reported).
                strict = self._init_from_option("strict", True)
                self.transfer_reports.append(
                    init_from_checkpoint(
                        self,
                        self.pretrained_backbone_weights,
                        include=["backbone"],
                        strict=strict,
                        # Strict: a positional table of another size raises, as
                        # before; lenient: it is resized like `init_from.path` does.
                        interpolate_pos_embed=not strict,
                    )
                )

            elif self.pretrained_backbone_weights.endswith(".h5"):
                # load from sleap model weights
                load_legacy_model_weights(
                    self.model.backbone,
                    self.pretrained_backbone_weights,
                    component="backbone",
                )

            else:
                message = (
                    "Unsupported file extension for pretrained backbone weights. "
                    "Please provide a .ckpt, .safetensors, or .h5 file."
                )
                logger.error(message)
                raise ValueError(message)

        # Initializing head layers with trained ckpts.
        if self.pretrained_head_weights is not None:
            logger.info(
                f"Loading head weights from `{self.pretrained_head_weights}` ..."
            )
            if self.pretrained_head_weights.endswith((".ckpt", ".safetensors")):
                # As before `init_from` existed: per-node channels are copied by
                # position and a tensor that does not fit raises. With
                # `init_from.remap_nodes: true` they are copied by node name
                # (source skeleton from the checkpoint / its training_config.yaml),
                # and `init_from.strict: false` skips what does not fit.
                strict = self._init_from_option("strict", True)
                self.transfer_reports.append(
                    init_from_checkpoint(
                        self,
                        self.pretrained_head_weights,
                        include=["head"],
                        strict=strict,
                        remap_nodes=self._init_from_option("remap_nodes", False),
                        interpolate_pos_embed=not strict,
                    )
                )

            elif self.pretrained_head_weights.endswith(".h5"):
                # load from sleap model weights
                load_legacy_model_weights(
                    self.model.head_layers,
                    self.pretrained_head_weights,
                    component="head",
                )

            else:
                message = (
                    "Unsupported file extension for pretrained head weights. "
                    "Please provide a .ckpt, .safetensors, or .h5 file."
                )
                logger.error(message)
                raise ValueError(message)

        if self.init_from is not None:
            self._apply_init_from()

    def _init_from_option(self, key: str, default: Any = None) -> Any:
        """One ``model_config.init_from`` option (``default`` when unset)."""
        cfg = self.init_from
        if cfg is None:
            return default
        val = (
            OmegaConf.select(cfg, key, default=default)
            if OmegaConf.is_config(cfg)
            else cfg.get(key, default)
        )
        if OmegaConf.is_config(val):
            val = OmegaConf.to_container(val)
        return default if val is None else val

    def _apply_init_from(self) -> None:
        """Apply ``model_config.init_from``: transfer, then re-initialize."""
        get = self._init_from_option

        if get("path") is not None:
            self.transfer_reports.append(
                init_from_checkpoint(
                    self,
                    get("path"),
                    include=get("include"),
                    exclude=get("exclude"),
                    remap_nodes=get("remap_nodes", True),
                    node_map=get("node_map"),
                    source_part_names=get("source_part_names"),
                    interpolate_pos_embed=get("interpolate_pos_embed", True),
                    strict=get("strict", False),
                )
            )
        if get("reinit"):
            reinit_selected(
                self,
                list(get("reinit")),
                layer_scale=float(get("reinit_layer_scale", 1e-5)),
            )

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Record each head's output-channel names (node names) in the checkpoint.

        Lets `init_from` / `pretrained_head_weights` remap channels by node name
        without the ``training_config.yaml`` next to the checkpoint. While
        distilling, the distiller's own weights move to
        ``checkpoint["distillation"]``.
        """
        checkpoint[CHECKPOINT_HEADS_KEY] = model_head_channels(self)
        # The chain-loss suite (TRACE head) is training-only: keep it out of
        # `state_dict` so the checkpoint loads strictly into a plain model.
        sd = checkpoint.get("state_dict", {})
        own = {
            k: sd.pop(k) for k in [k for k in sd if k.startswith(CHAIN_LOSSES_PREFIX)]
        }
        if own:
            checkpoint[CHAIN_LOSSES_CHECKPOINT_KEY] = own
        res_own = {
            k: sd.pop(k)
            for k in [k for k in sd if k.startswith(DATASET_RESIDUAL_PREFIX)]
        }
        if res_own:
            checkpoint[DATASET_RESIDUAL_CHECKPOINT_KEY] = res_own
        if self.distiller is not None:
            # The projector is training-only: keep it out of `state_dict` so the
            # checkpoint loads strictly into a plain model.
            self.distiller.pop_state(checkpoint)

    @classmethod
    def get_lightning_model_from_config(cls, config: DictConfig):
        """Get lightning model from config."""
        model_type = get_model_type_from_cfg(config)
        backbone_type = get_backbone_type_from_cfg(config)

        lightning_models = {
            "single_instance": SingleInstanceLightningModule,
            "centroid": CentroidLightningModule,
            "centered_instance": TopDownCenteredInstanceLightningModule,
            "bottomup": BottomUpLightningModule,
            "multi_class_bottomup": BottomUpMultiClassLightningModule,
            "multi_class_topdown": TopDownCenteredInstanceMultiClassLightningModule,
            "bottomup_segmentation": BottomUpSegmentationLightningModule,
            "centered_instance_segmentation": TopDownCenteredInstanceSegmentationLightningModule,
            "semantic_segmentation": SemanticSegmentationLightningModule,
            "embedding": EmbeddingLightningModule,
            "bbox_centernet": BBoxCenterNetLightningModule,
            "bbox_ssd": BBoxSSDLightningModule,
            "bbox_detr": BBoxDetrLightningModule,
        }

        if model_type not in lightning_models:
            message = f"Incorrect model type. Please check if one of the following keys in the head configs is not None: [`single_instance`, `centroid`, `centered_instance`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`, `bottomup_segmentation`, `centered_instance_segmentation`, `semantic_segmentation`, `embedding`, `bbox_centernet`, `bbox_ssd`]"
            logger.error(message)
            raise ValueError(message)

        negative_loss_weight = getattr(config.data_config, "negative_loss_weight", 1.0)

        # See CentroidConfMapsConfig.focal_loss_alpha -- centroid-only.
        extra_kwargs = {}
        if model_type == "centroid":
            centroid_confmaps_config = (
                config.model_config.head_configs.centroid.confmaps
            )
            extra_kwargs["centroid_focal_loss_alpha"] = getattr(
                centroid_confmaps_config, "focal_loss_alpha", 0.0
            )
            extra_kwargs["centroid_focal_loss_beta"] = getattr(
                centroid_confmaps_config, "focal_loss_beta", 4.0
            )
            extra_kwargs["centroid_focal_loss_pos_threshold"] = getattr(
                centroid_confmaps_config, "focal_loss_pos_threshold", 0.5
            )

        init_from = OmegaConf.select(config, "model_config.init_from", default=None)
        if init_from is not None and OmegaConf.select(
            config, "trainer_config.resume_ckpt_path", default=None
        ):
            # The resumed checkpoint overwrites every weight anyway, so `path` and
            # `reinit` are skipped. `strict` and `remap_nodes` stay: they tell the
            # `.ckpt` forms of `pretrained_*_weights`, which still load first, how
            # to load (a run that needed them to start would fail to resume).
            logger.info("Resuming: skipping model_config.init_from.path / reinit.")
            init_from = {
                k: v
                for k, v in OmegaConf.to_container(init_from).items()
                if k not in ("path", "reinit")
            }

        lightning_model = lightning_models[model_type](
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=config.model_config.backbone_config,
            head_configs=config.model_config.head_configs,
            pretrained_backbone_weights=config.model_config.pretrained_backbone_weights,
            pretrained_head_weights=config.model_config.pretrained_head_weights,
            init_weights=config.model_config.init_weights,
            lr_scheduler=config.trainer_config.lr_scheduler,
            online_mining=config.trainer_config.online_hard_keypoint_mining.online_mining,
            hard_to_easy_ratio=config.trainer_config.online_hard_keypoint_mining.hard_to_easy_ratio,
            min_hard_keypoints=config.trainer_config.online_hard_keypoint_mining.min_hard_keypoints,
            max_hard_keypoints=config.trainer_config.online_hard_keypoint_mining.max_hard_keypoints,
            loss_scale=config.trainer_config.online_hard_keypoint_mining.loss_scale,
            optimizer=config.trainer_config.optimizer_name,
            learning_rate=config.trainer_config.optimizer.lr,
            amsgrad=config.trainer_config.optimizer.amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
            **extra_kwargs,
        )

        lightning_model.ohkm_per_sample = bool(
            getattr(
                config.trainer_config.online_hard_keypoint_mining, "per_sample", True
            )
        )
        _setup_node_group_options(lightning_model, config)

        if model_type == "embedding":
            # Make `data_config.preprocessing.burn_in` live (mask-on vs centroid-crop).
            set_embedding_burn_in_from_config(lightning_model, config)

        if model_type == "centered_instance":
            # Experimental `trainer_config.coordinate_losses` (None when unset).
            lightning_model.coord_losses = build_coordinate_losses(config)
            # Files exempt from the view-factored left/right swap (their samples
            # carry `chirality_no_swap`); every rank then logs their accuracy.
            lightning_model._chirality_no_swap_files = bool(
                OmegaConf.select(
                    config,
                    "data_config.preprocessing.chirality_no_swap_files",
                    default=None,
                )
            )
            lightning_model.chain_losses = _build_chain_losses(
                config, lightning_model.model
            )
            lightning_model.dataset_residual_head = _build_dataset_residual_head(
                config, lightning_model.model
            )
            if lightning_model._is_simcc:
                unsupported = [
                    f"trainer_config.{name}"
                    for name, value in (
                        ("coordinate_losses", lightning_model.coord_losses),
                        ("chain_losses", lightning_model.chain_losses),
                        (
                            "dataset_residual_rank",
                            lightning_model.dataset_residual_head,
                        ),
                    )
                    if value is not None
                ]
                if unsupported:
                    message = (
                        f"{unsupported} need confidence maps, which a SimCC model "
                        "(vit_decoder 'simcc_*') does not have."
                    )
                    logger.error(message)
                    raise ValueError(message)
            lightning_model._dataset_residual_l2 = float(
                OmegaConf.select(
                    config, "trainer_config.dataset_residual_l2", default=0.0
                )
                or 0.0
            )
            pre_vp = OmegaConf.select(
                config, "data_config.preprocessing.prompt_vis_power", default=None
            )
            bb_vp = OmegaConf.select(
                config,
                "model_config.backbone_config.pretrained.prompt_vis_power",
                default=None,
            )
            if bb_vp is None:
                bb_vp = OmegaConf.select(
                    config,
                    "model_config.backbone_config.unet.prompt_vis_power",
                    default=None,
                )
            if bb_vp is not None and float(bb_vp) != 1.0:
                lightning_model._prompt_vis_power = float(bb_vp)
            elif pre_vp is not None:
                lightning_model._prompt_vis_power = float(pre_vp)
            from sleap_nn.architectures.prompt_adapter import PromptSpec

            part_names = OmegaConf.select(
                config,
                "model_config.head_configs.centered_instance.confmaps.part_names",
                default=None,
            )
            lightning_model.prompt_spec = PromptSpec.from_preprocessing(
                OmegaConf.select(config, "data_config.preprocessing", default=None),
                part_names=list(part_names) if part_names is not None else None,
            )

        lightning_model.confmap_fg_bg_diagnostics = OmegaConf.select(
            config, "trainer_config.confmap_fg_bg_diagnostics", default=None
        )

        # Optimizer-only knobs: read in `configure_optimizers`, so they are set here
        # rather than threaded through every subclass constructor.
        lightning_model.weight_decay = OmegaConf.select(
            config, "trainer_config.optimizer.weight_decay", default=None
        )
        spd_lambda = OmegaConf.select(
            config, "trainer_config.optimizer.spd_lambda", default=None
        )
        lightning_model.spd_lambda = 0.75 if spd_lambda is None else float(spd_lambda)
        (
            lightning_model.encoder_lr_scale,
            lightning_model.layer_decay,
        ) = resolve_encoder_lr_options(config)
        # The input geometry a model trained at (read by box distillation to warn
        # when a teacher trained at another one).
        lightning_model.input_preprocessing = {
            key: OmegaConf.select(
                config, f"data_config.preprocessing.{key}", default=None
            )
            for key in ("scale", "max_height", "max_width")
        }
        if model_type == "bbox_detr":
            from sleap_nn.data.custom_datasets import detr_multi_scale_sizes

            lightning_model.multi_scale_sizes = detr_multi_scale_sizes(config)
            cover = float(
                OmegaConf.select(
                    config, "data_config.ignore_box_min_cover", default=0.5
                )
            )
            lightning_model.criterion.ignore_min_cover = cover
            if OmegaConf.select(config, "data_config.ignore_box_category") is not None:
                # The box metrics ignore detections by the loss's rule.
                lightning_model.ignore_metric_rule = {
                    "ignore_cover": cover,
                    "ignore_cover_of": "detection",
                }

        if OmegaConf.select(
            config, "trainer_config.gram_anchoring.enabled", default=False
        ):
            # Training only: the factory is not used by the inference loaders, so
            # the teacher is never built (or downloaded) at inference.
            if model_type not in GRAM_ANCHORING_MODEL_TYPES:
                raise ValueError(
                    "trainer_config.gram_anchoring is supported for "
                    f"{list(GRAM_ANCHORING_MODEL_TYPES)} models, not {model_type!r}."
                )
            from sleap_nn.training.gram_anchoring import build_gram_anchor

            lightning_model.gram_anchor = build_gram_anchor(
                config, lightning_model.model.backbone
            )

        return lightning_model

    def forward(self, img):
        """Forward pass of the model."""
        pass

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Resume a weight-EMA checkpoint without EMA from its online weights.

        A checkpoint saved with ``trainer_config.ema`` holds the EMA weights as
        its ``state_dict`` and the online (trained) weights under ``"ema"``. When
        training resumes from it with no `WeightEMA` callback, continue from the
        online weights rather than the average. Loading for inference (no
        trainer) keeps the EMA weights.

        While distilling, the distiller's weights saved under
        ``checkpoint["distillation"]`` are put back (fresh ones for a checkpoint
        saved without distillation); otherwise stray distiller weights are
        dropped.
        """
        self._restore_online_weights(checkpoint)
        self._restore_chain_losses(checkpoint)
        self._restore_dataset_residual_head(checkpoint)
        if self.distiller is not None:
            self.distiller.restore_state(checkpoint, prefix_root="distiller.")
        else:
            drop_distiller_keys(checkpoint)

    def _restore_dataset_residual_head(self, checkpoint: Dict[str, Any]) -> None:
        """Restore or drop training-only ``dataset_residual_head`` weights."""
        from sleap_nn.checkpoints import is_dataset_residual_key

        sd = checkpoint.get("state_dict")
        if not isinstance(sd, dict):
            return
        saved = dict(checkpoint.get(DATASET_RESIDUAL_CHECKPOINT_KEY) or {})
        for k in list(sd):
            if is_dataset_residual_key(k):
                val = sd.pop(k)
                if k.startswith(DATASET_RESIDUAL_PREFIX):
                    saved[k] = val
                else:
                    _, _, rest = k.partition(DATASET_RESIDUAL_PREFIX)
                    saved.setdefault(DATASET_RESIDUAL_PREFIX + rest, val)
        res_head = getattr(self, "dataset_residual_head", None)
        if res_head is not None:
            for k, v in res_head.state_dict(prefix=DATASET_RESIDUAL_PREFIX).items():
                cand = saved.get(k)
                if cand is not None and tuple(cand.shape) == tuple(v.shape):
                    sd[k] = cand
                else:
                    sd[k] = v

    def _drop_unused_dataset_residual_keys(self, checkpoint: Dict[str, Any]) -> None:
        """Drop training-only ``*.dataset_residual_head.*`` keys not owned by ``self``."""
        from sleap_nn.checkpoints import is_dataset_residual_key

        sd = checkpoint.get("state_dict")
        if not isinstance(sd, dict):
            return
        own_keys = set(self.state_dict().keys())
        for k in [k for k in sd if is_dataset_residual_key(k) and k not in own_keys]:
            sd.pop(k, None)

    def _restore_chain_losses(self, checkpoint: Dict[str, Any]) -> None:
        """Put the chain-loss weights where this module expects them.

        Moves ``chain_losses.*`` out of ``state_dict``, and also any key saved
        under another top-level name that is not one of this module's own
        (``<name>.<chain-loss suite key>``, a checkpoint written before the
        suite had its current name): the suite's keys are recognized by their
        structure, not by a list of old names. A module with the suite gets them
        back (or its own fresh ones), one without (inference) none.
        """
        from sleap_nn.training.chain_losses import CHAIN_LOSS_STATE_PREFIXES

        sd = checkpoint.setdefault("state_dict", {})
        saved = dict(checkpoint.get(CHAIN_LOSSES_CHECKPOINT_KEY) or {})
        own = set(self._modules)
        for k in list(sd):
            top, _, rest = k.partition(".")
            if top == CHAIN_LOSSES_PREFIX[:-1]:
                saved[k] = sd.pop(k)
            elif top not in own and rest.startswith(CHAIN_LOSS_STATE_PREFIXES):
                saved[CHAIN_LOSSES_PREFIX + rest] = sd.pop(k)
        if self.chain_losses is not None:
            for k, v in self.chain_losses.state_dict(
                prefix=CHAIN_LOSSES_PREFIX
            ).items():
                sd[k] = saved.get(k, v)

    def _restore_online_weights(self, checkpoint: Dict[str, Any]) -> None:
        """Load an EMA checkpoint's online weights when resuming without EMA."""
        from sleap_nn.training.callbacks import WeightEMA

        state = checkpoint.get(WeightEMA.CHECKPOINT_KEY)
        trainer = getattr(self, "_trainer", None)
        if not state or trainer is None:
            return
        if any(isinstance(cb, WeightEMA) for cb in trainer.callbacks):
            return
        checkpoint["state_dict"].update(state["online_state_dict"])
        logger.warning(
            "Resuming a weight-EMA checkpoint with trainer_config.ema off: training "
            "continues from its online weights and the average is dropped."
        )

    def on_train_epoch_start(self):
        """Configure the train timer at the beginning of each epoch."""
        self.train_start_time = time.time()
        # Reset epoch loss tracking
        self._epoch_loss_sum = 0.0
        self._epoch_loss_count = 0
        self._epoch_node_loss_sum = None
        self._epoch_node_loss_count = 0
        self._epoch_val_time = 0.0
        # Reset per-device sample count for throughput.
        self._epoch_sample_count = 0

    def _accumulate_loss(self, loss: torch.Tensor):
        """Accumulate loss for epoch-averaged logging. Call this in training_step.

        The running sum stays on the loss's device (no ``.item()`` per step, which
        would block the host on the GPU every iteration).
        """
        if isinstance(loss, torch.Tensor):
            loss = loss.detach().float()
        self._epoch_loss_sum = self._epoch_loss_sum + loss
        self._epoch_loss_count += 1

    def _accumulate_node_loss(self, mse: torch.Tensor, batch: Optional[Dict] = None):
        """Accumulate per-node confmap MSE (logged per node once per epoch).

        Each node's loss is averaged over the samples that label it: with
        ``node_weights`` in ``batch``, a sample whose weight for a node is 0 (its
        source file does not annotate that node) is left out of that node's mean.
        Without it, a multi-dataset head's curve averaged over every file's samples,
        mostly ones it is not trained on, and rose as the model learned to fire on
        any animal. Replaces one ``self.log`` call per node per step (17 for COCO)
        with a single on-device add; ``on_train_epoch_end`` logs
        ``train/confmaps/<node>``.

        Args:
            mse: ``(B, n_nodes, h, w)`` squared confmap error.
            batch: The training batch (for ``node_weights``), or ``None``.
        """
        per_sample = mse.detach().float().mean(dim=(2, 3))  # (B, n_nodes)
        weights = (
            None
            if batch is None
            else self._get_node_weights(batch, per_sample.shape[1], per_sample.device)
        )
        labeled = (
            torch.ones_like(per_sample) if weights is None else (weights > 0).float()
        )
        sums = (per_sample * labeled).sum(dim=0)
        counts = labeled.sum(dim=0)
        if self._epoch_node_loss_sum is None:
            self._epoch_node_loss_sum = sums
            self._epoch_node_loss_count = counts
        else:
            self._epoch_node_loss_sum = self._epoch_node_loss_sum + sums
            self._epoch_node_loss_count = self._epoch_node_loss_count + counts

    def _log_epoch_node_losses(self):
        """Log the per-node confmap losses accumulated by `_accumulate_node_loss`.

        Sums the per-node sums and sample counts over ranks before dividing (a
        rank's batches may hold none of a node's file), so every rank logs the
        same values; a node no sample labeled this epoch logs NaN.
        """
        node_names = getattr(self, "node_names", None)
        if self._epoch_node_loss_sum is None or node_names is None:
            return
        sums, counts = self._epoch_node_loss_sum, self._epoch_node_loss_count
        if self.trainer.world_size > 1:
            sums = self.trainer.strategy.reduce(sums, reduce_op="sum")
            counts = self.trainer.strategy.reduce(counts, reduce_op="sum")
        node_avg = torch.where(
            counts > 0, sums / counts.clamp(min=1), torch.full_like(sums, torch.nan)
        )
        for node_idx, name in enumerate(node_names):
            self.log(
                f"train/confmaps/{name}",
                node_avg[node_idx],
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Count per-device samples this epoch (for throughput logging)."""
        try:
            if isinstance(batch, dict):
                if "image" in batch and hasattr(batch["image"], "shape"):
                    self._epoch_sample_count += int(batch["image"].shape[0])
                elif "frame_idx" in batch:
                    self._epoch_sample_count += len(batch["frame_idx"])
        except Exception:
            pass

    def _tiling_samples_per_frame(self) -> int:
        """Tiles sampled per source frame (1 when not tiling).

        Used to convert the sample (tile) throughput into a *source-frame*
        throughput so ``train/frames_per_sec`` reads as full frames, not crops.
        """
        if self._samples_per_frame_cache is not None:
            return self._samples_per_frame_cache
        spf = 1
        try:
            dl = getattr(self.trainer, "train_dataloader", None)
            ds = getattr(dl, "dataset", None)
            if ds is not None and getattr(ds, "tiling_enabled", False):
                spf = max(1, int(getattr(ds, "samples_per_frame", 1) or 1))
        except Exception:
            spf = 1
        self._samples_per_frame_cache = spf
        return spf

    def on_train_epoch_end(self):
        """Configure the train timer at the end of every epoch."""
        # Lightning runs the epoch's validation loop BEFORE this hook, so exclude
        # it: `train/time` and the throughput metrics are training-only.
        train_time = time.time() - self.train_start_time - self._epoch_val_time
        self.log(
            "train/time",
            train_time,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Log epoch explicitly for custom x-axis support in wandb
        self.log(
            "epoch",
            float(self.current_epoch),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Log epoch-averaged training loss
        if self._epoch_loss_count > 0:
            avg_loss = self._epoch_loss_sum / self._epoch_loss_count
            if isinstance(avg_loss, torch.Tensor):
                avg_loss = avg_loss.item()
            self.log(
                "train/loss",
                avg_loss,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        self._log_epoch_node_losses()
        # Log current learning rate (useful for monitoring LR schedulers)
        if self.trainer.optimizers:
            lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log(
                "train/lr",
                lr,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        # Throughput: optimizer steps/sec, sample (tile/crop) throughput, and
        # full source-frames/sec. Uses the GLOBAL batch (per-device samples x
        # world_size), so it is correct under multi-GPU. ``frames_per_sec`` divides
        # the sample rate by tiles-sampled-per-frame under tiling, so it reads as
        # source frames rather than crops/tiles.
        if train_time > 0:
            world = int(getattr(self.trainer, "world_size", 1) or 1)
            spf = self._tiling_samples_per_frame()
            steps_per_sec = self._epoch_loss_count / train_time
            samples_per_sec = (self._epoch_sample_count * world) / train_time
            frames_per_sec = samples_per_sec / spf
            for _name, _val in (
                ("train/steps_per_sec", steps_per_sec),
                ("train/samples_per_sec", samples_per_sec),
                ("train/frames_per_sec", frames_per_sec),
            ):
                self.log(
                    _name,
                    _val,
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )

    def on_validation_epoch_start(self):
        """Configure the val timer at the beginning of each epoch."""
        self.val_start_time = time.time()
        # Clear accumulated predictions for new epoch
        self.val_predictions = []
        self.val_ground_truth = []
        self._val_file_num = self._val_file_den = None

    def on_validation_epoch_end(self):
        """Configure the val timer at the end of every epoch."""
        self._log_per_file_val_loss()
        val_time = time.time() - self.val_start_time
        if not self.trainer.sanity_checking:
            self._epoch_val_time += val_time
        self.log(
            "val/time",
            val_time,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Log epoch explicitly so val/* metrics can use it as x-axis in wandb
        # (mirrors what on_train_epoch_end does for train/* metrics)
        self.log(
            "epoch",
            float(self.current_epoch),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

    def _compute_negative_weighted_loss(
        self, y_preds: torch.Tensor, y: torch.Tensor, batch: Dict, stage: str = "train"
    ) -> torch.Tensor:
        """Compute MSE loss with optional negative sample weighting.

        This is a **pure loss function**: it computes the (optionally weighted)
        loss for backprop and logs **nothing**. Diagnostic split metrics
        (positive/negative loss and counts) are logged separately by
        :meth:`_log_negative_split_metrics`, which is called exactly once per
        step (so counts are not double-logged for multi-head models, which call
        this loss helper once per head).

        When ``is_negative`` is absent from the batch this returns plain
        ``nn.MSELoss()``. Otherwise per-sample MSE is computed and weighting
        depends on ``stage``:

        * ``stage == "train"``: negative samples are weighted by
          ``negative_loss_weight`` (only when it is not 1.0).
        * ``stage != "train"`` (e.g. ``"val"``): the loss is **always
          unweighted** (``per_sample.mean()``). This keeps ``val/loss``
          numerically identical to plain ``nn.MSELoss()`` so that
          ``ModelCheckpoint(monitor="val/loss")`` and ``EarlyStopping``
          behavior is unchanged.

        Args:
            y_preds: Predicted tensor.
            y: Ground truth tensor.
            batch: Batch dictionary, may contain ``is_negative`` key.
            stage: Weighting gate. ``"train"`` applies negative weighting; any
                other value returns the unweighted mean.

        Returns:
            The (optionally weighted) loss tensor.
        """
        is_negative = batch.get("is_negative", None)
        if is_negative is None:
            return nn.MSELoss()(y_preds, y)

        # Per-sample loss for weighting. Mean over all non-batch dims makes this
        # agnostic to head shape (confmaps vs PAF vs classmaps).
        per_sample = (
            (y_preds - y).pow(2).mean(dim=list(range(1, y_preds.ndim)))
        )  # (batch,)

        # Negative weighting is train-only; val/eval stages stay unweighted so
        # val/loss remains numerically identical to plain nn.MSELoss().
        if stage != "train" or self.negative_loss_weight == 1.0:
            return per_sample.mean()

        is_neg = is_negative.to(y_preds.device)
        weights = torch.where(
            is_neg,
            torch.tensor(self.negative_loss_weight, device=y_preds.device),
            torch.tensor(1.0, device=y_preds.device),
        )
        return (per_sample * weights).mean()

    def _get_node_weights(
        self,
        batch: Dict,
        n_channels: int,
        device: torch.device,
        weights_key: str = "node_weights",
        group_weighted: bool = True,
    ) -> Optional[torch.Tensor]:
        """Return the batch's ``(B, n_channels)`` per-channel loss weights, or ``None``.

        The datasets emit ``node_weights`` (``(1, n_nodes)`` per sample) only when
        per-node weighting is active (``data_config.node_loss_mask``; see
        :mod:`sleap_nn.data.node_weights`), so ``None`` means plain losses. The
        bottom-up dataset then also emits ``edge_weights`` (``(1, n_edges)``);
        with ``weights_key="edge_weights"`` each is repeated over its edge's two
        PAF channels (``2e`` and ``2e + 1``).

        With ``data_config.node_group_weights`` (:attr:`node_group_weighting`),
        node weights are rescaled by group here, from the batch as it is when this
        is called (after any channel permutation of the step), and a batch without
        ``node_weights`` is weighted as fully labeled (left unweighted when that
        gives every node weight 1). ``group_weighted=False``
        returns the batch's weights unchanged (the labeled mask), as hard keypoint
        mining uses them.

        Raises:
            ValueError: If the weights do not have one entry per head channel.
        """
        node_weights = batch.get(weights_key, None)
        grouping = (
            getattr(self, "node_group_weighting", None)
            if group_weighted and weights_key == "node_weights"
            else None
        )
        if grouping is not None and grouping.n_nodes != n_channels:
            grouping = None  # Not this head's nodes (e.g. a centroid channel).
        if node_weights is None:
            if grouping is None or grouping.unit_when_fully_labeled:
                return None
            node_weights = torch.ones(
                _batch_size(batch), n_channels, device=device, dtype=torch.float32
            )
        node_weights = node_weights.reshape(node_weights.shape[0], -1)
        if weights_key == "edge_weights":
            node_weights = node_weights.repeat_interleave(2, dim=1)
        if node_weights.shape[1] != n_channels:
            raise ValueError(
                f"{weights_key} has {node_weights.shape[1]} channel weights per "
                f"sample but the head has {n_channels} channels."
            )
        node_weights = node_weights.to(device=device, dtype=torch.float32)
        if grouping is not None:
            node_weights = grouping(node_weights)
        return node_weights

    def _compute_masked_confmap_loss(
        self,
        y_preds: torch.Tensor,
        y: torch.Tensor,
        batch: Dict,
        stage: str = "train",
        weights_key: str = "node_weights",
    ) -> torch.Tensor:
        """Per-node weighted confmap MSE, normalized by the node-weight sum.

        Nodes with ``node_weights == 0`` (not labeled by the sample's source, or
        without a location under ``unlabeled_points: ignore``) get no loss and no
        gradient. Negative frames carry weight 1 on every node and, on the train
        stage only, are scaled by ``negative_loss_weight`` exactly as in
        :meth:`_compute_negative_weighted_loss`. Without ``node_weights`` in the
        batch this IS :meth:`_compute_negative_weighted_loss`, so fully labeled
        datasets train exactly as before.

        Args:
            y_preds: ``(B, C, H, W)`` predictions.
            y: ``(B, C, H, W)`` targets.
            batch: Batch dict, may contain ``node_weights`` ``(B, 1, C)`` and
                ``is_negative`` ``(B,)``.
            stage: ``"train"`` applies the negative-frame weight.
            weights_key: ``"node_weights"``, or ``"edge_weights"`` for PAFs.
        """
        node_w = self._get_node_weights(
            batch, y_preds.shape[1], y_preds.device, weights_key=weights_key
        )
        if node_w is None:
            return self._compute_negative_weighted_loss(y_preds, y, batch, stage=stage)
        sample_w = None
        is_negative = batch.get("is_negative", None)
        if (
            stage == "train"
            and is_negative is not None
            and self.negative_loss_weight != 1.0
        ):
            is_neg = is_negative.to(y_preds.device)
            sample_w = torch.where(
                is_neg,
                torch.tensor(self.negative_loss_weight, device=y_preds.device),
                torch.tensor(1.0, device=y_preds.device),
            )
        return compute_weighted_mse_loss(y_preds, y, node_w, sample_w)

    def _compute_ohkm(
        self,
        y_preds: torch.Tensor,
        y: torch.Tensor,
        batch: Dict,
        weights_key: str = "node_weights",
    ) -> torch.Tensor:
        """Online hard keypoint mining loss for a confmap (or PAF) head.

        Per-sample and node-weight aware (:func:`compute_weighted_ohkm_loss`) by
        default; ``ohkm_per_sample = False`` uses the batch-level
        :func:`compute_ohkm_loss`, which cannot see ``node_weights``. Nodes are
        ranked on their own loss: node-group weights do not apply here (the
        weights only tell labeled from unlabeled), and with
        :attr:`ohkm_node_mask` only those nodes are ranked.
        """
        node_w = self._get_node_weights(
            batch,
            y_preds.shape[1],
            y_preds.device,
            weights_key=weights_key,
            group_weighted=False,
        )
        node_mask = (
            getattr(self, "ohkm_node_mask", None)
            if weights_key == "node_weights"
            else None
        )
        if self.ohkm_per_sample:
            return compute_weighted_ohkm_loss(
                y_gt=y,
                y_pr=y_preds,
                node_weights=node_w,
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
                node_mask=node_mask,
            )
        if node_w is not None and not getattr(self, "_warned_legacy_ohkm", False):
            logger.warning(
                "online_hard_keypoint_mining.per_sample is False: hard keypoints are "
                "ranked on batch-summed losses that ignore node_weights, so nodes "
                "with zero loss weight can be mined. Set per_sample: true."
            )
            self._warned_legacy_ohkm = True
        return compute_ohkm_loss(
            y_gt=y,
            y_pr=y_preds,
            hard_to_easy_ratio=self.hard_to_easy_ratio,
            min_hard_keypoints=self.min_hard_keypoints,
            max_hard_keypoints=self.max_hard_keypoints,
            loss_scale=self.loss_scale,
        )

    def _compute_paf_ohkm(
        self, y_preds: torch.Tensor, y: torch.Tensor, batch: Dict
    ) -> torch.Tensor:
        """OHKM loss for a PAF head.

        Weighted by ``edge_weights`` (:meth:`_compute_ohkm`) when the batch
        carries them, else the batch-level :func:`compute_ohkm_loss` PAFs always
        used.
        """
        if batch.get("edge_weights", None) is not None:
            return self._compute_ohkm(y_preds, y, batch, weights_key="edge_weights")
        return compute_ohkm_loss(
            y_gt=y,
            y_pr=y_preds,
            hard_to_easy_ratio=self.hard_to_easy_ratio,
            min_hard_keypoints=self.min_hard_keypoints,
            max_hard_keypoints=self.max_hard_keypoints,
            loss_scale=self.loss_scale,
        )

    def _accumulate_per_file_val_loss(
        self, y_preds: torch.Tensor, y: torch.Tensor, batch: Dict
    ) -> None:
        """Add a val batch's masked confmap MSE to its files' running sums.

        Only with several validation files (:attr:`val_file_names`) and batches that
        carry ``labels_idx`` (the warp centered-instance pipeline); otherwise a
        no-op. Each file accumulates ``sum(w * mse)`` and ``sum(w)`` over its
        samples and nodes, so ``val/<name>/loss`` (logged at epoch end by
        :meth:`_log_per_file_val_loss`) is
        :func:`~sleap_nn.training.losses.compute_weighted_mse_loss` over the file's
        whole val set: per node, normalized by the node-weight sum, without OHKM.
        """
        names = self.val_file_names
        labels_idx = batch.get("labels_idx", None)
        if not names or labels_idx is None:
            return
        mse = per_node_mse(y_preds.detach().float(), y.float())  # (B, C)
        w = self._get_node_weights(batch, mse.shape[1], mse.device)
        if w is None:
            w = torch.ones_like(mse)
        idx = torch.as_tensor(labels_idx, device=mse.device).reshape(-1).long()
        if self._val_file_num is None:
            n = len(names)
            self._val_file_num = torch.zeros(n, device=mse.device, dtype=torch.float64)
            self._val_file_den = torch.zeros(n, device=mse.device, dtype=torch.float64)
        self._val_file_num.index_add_(0, idx, (w * mse).sum(1).double())
        self._val_file_den.index_add_(0, idx, w.sum(1).double())

    def _log_per_file_val_loss(self) -> None:
        """Log ``val/<name>/loss`` per val file and their mean ``val/macro/loss``.

        A collective under DDP (the sums are reduced across ranks), so every rank
        calls it, including ranks that saw no batch with ``labels_idx``. Files
        with no weighted node this epoch are left out of the macro average.
        """
        names = self.val_file_names
        if not names:
            return
        num, den = self._val_file_num, self._val_file_den
        if num is None:
            num = torch.zeros(len(names), device=self.device, dtype=torch.float64)
            den = torch.zeros_like(num)
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and getattr(trainer, "world_size", 1) > 1:
            num = trainer.strategy.reduce(num, reduce_op="sum")
            den = trainer.strategy.reduce(den, reduce_op="sum")
        self._val_file_num = self._val_file_den = None
        if not bool((den > 0).any()):
            return
        losses = []
        for name, n, d in zip(names, num.tolist(), den.tolist()):
            if d <= 0:
                continue
            losses.append(n / d)
            self.log(
                f"val/{name}/loss",
                n / d,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
        self.log(
            "val/macro/loss",
            float(np.mean(losses)),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=False,
        )

    def _log_unmasked_val_loss(
        self, y_preds: torch.Tensor, y: torch.Tensor, batch: Dict
    ) -> None:
        """Log ``val/loss_unmasked`` (plain confmap MSE) when weights are active.

        Only logged for batches carrying ``node_weights``: without them
        ``val/loss`` is already unmasked. It excludes OHKM, so it is the plain
        MSE of every node (unlabeled ones trained as absent), for comparison with
        runs that did not mask.
        """
        if batch.get("node_weights", None) is None:
            return
        self.log(
            "val/loss_unmasked",
            nn.MSELoss()(y_preds, y),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

    def _log_negative_split_metrics(
        self,
        heads: List[Tuple[str, torch.Tensor, torch.Tensor, float]],
        batch: Dict,
        stage: str = "train",
    ) -> None:
        """Log positive/negative split diagnostics, exactly once per step.

        Decoupled from :meth:`_compute_negative_weighted_loss` so the counts
        are not double-logged for multi-head models (which call the loss helper
        once per head). **All logged loss values are unweighted with respect to
        ``negative_loss_weight``** (a train-only backprop trick) on both train
        and val. The word "weighted" below refers only to the per-head
        ``loss_weights``.

        Logged keys (only when ``is_negative`` is present in ``batch``):

        * ``{stage}/n_positive`` / ``{stage}/n_negative`` (``reduce_fx="sum"``)
          -- logged once per step.
        * ``{stage}/loss_positive`` / ``{stage}/loss_negative`` -- PRIMARY
          WEIGHTED cross-head aggregate ``sum(weight * head_split)``; mirrors
          the composition of the real optimized loss.
        * ``{stage}/loss_positive_unweighted`` /
          ``{stage}/loss_negative_unweighted`` -- SECONDARY plain MEAN across
          heads of the per-head splits.
        * ``{stage}/{name}_loss_positive`` / ``{stage}/{name}_loss_negative``
          -- per-head split, only emitted when there is more than one head.

        For single-head models the weighted and unweighted aggregates are equal
        (one head, weight 1.0) and no per-head keys are emitted.

        Args:
            heads: List of ``(name, y_pred, y, weight)`` tuples. ``weight`` is
                the per-head ``loss_weight`` (1.0 for single-head models).
            batch: Batch dict; logs nothing if ``is_negative`` is absent.
            stage: Key prefix, e.g. ``"train"`` or ``"val"``.
        """
        is_negative = batch.get("is_negative", None)
        if is_negative is None:
            return

        is_neg = is_negative.to(heads[0][1].device)
        is_pos = ~is_neg
        n_neg = int(is_neg.sum().item())
        n_pos = int(is_pos.sum().item())

        # Counts: logged once per step regardless of head count.
        self.log(
            f"{stage}/n_positive",
            float(n_pos),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            reduce_fx="sum",
        )
        self.log(
            f"{stage}/n_negative",
            float(n_neg),
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            reduce_fx="sum",
        )

        multi_head = len(heads) > 1
        weighted_pos = 0.0
        weighted_neg = 0.0
        unweighted_pos = []
        unweighted_neg = []

        for name, y_pred, y, weight in heads:
            per_sample = (y_pred - y).pow(2).mean(dim=list(range(1, y_pred.ndim)))

            if n_pos > 0:
                head_pos = per_sample[is_pos].mean()
                weighted_pos = weighted_pos + weight * head_pos
                unweighted_pos.append(head_pos)
                if multi_head:
                    self.log(
                        f"{stage}/{name}_loss_positive",
                        head_pos,
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                    )
            if n_neg > 0:
                head_neg = per_sample[is_neg].mean()
                weighted_neg = weighted_neg + weight * head_neg
                unweighted_neg.append(head_neg)
                if multi_head:
                    self.log(
                        f"{stage}/{name}_loss_negative",
                        head_neg,
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                    )

        if n_pos > 0:
            self.log(
                f"{stage}/loss_positive",
                weighted_pos,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"{stage}/loss_positive_unweighted",
                torch.stack(unweighted_pos).mean(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        if n_neg > 0:
            self.log(
                f"{stage}/loss_negative",
                weighted_neg,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"{stage}/loss_negative_unweighted",
                torch.stack(unweighted_neg).mean(),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def _log_confmap_fg_bg_loss(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        stage: str = "train",
        threshold: float = 0.5,
    ) -> None:
        """Log the confmap MSE split into foreground vs background pixels.

        DIAGNOSTIC / LOGGING ONLY -- these values are **not** added to the
        optimized loss. Gaussian confidence-map targets are dominated by
        near-zero background pixels (the foreground blob is typically ~1-2% of
        the map), so plain ``MSELoss`` is mostly the background term. Splitting
        the squared error by the GROUND-TRUTH confmap value lets us watch the
        foreground/background imbalance evolve over training and informs whether
        a weighted (or focal-style) confmap loss would help.

        Pixels are split by target value: foreground = ``y > threshold``,
        background = ``y < threshold`` (pixels exactly at ``threshold`` are
        ignored). Metrics are epoch-averaged and DDP-synced.

        Logged keys:

        * ``{stage}/confmap_loss_fg`` -- mean squared error over foreground pixels.
        * ``{stage}/confmap_loss_bg`` -- mean squared error over background pixels.
        * ``{stage}/confmap_fg_frac`` -- fraction of pixels that are foreground
          (a direct measure of the imbalance).

        Args:
            y_pred: Predicted confidence maps.
            y: Ground-truth confidence maps (Gaussian peaks in ``[0, 1]``), same
                shape as ``y_pred``.
            stage: Key prefix, e.g. ``"train"`` or ``"val"``.
            threshold: Foreground/background split on the target value.
                *Default*: ``0.5``.
        """
        enabled = getattr(self, "confmap_fg_bg_diagnostics", None)
        if enabled is None:
            enabled = getattr(self, "model_type", None) == "centroid"
        if not enabled:
            return
        # Masked sums instead of boolean indexing / `.any()`, which each force a
        # host-device sync every step. Empty sets give 0, as before.
        with torch.no_grad():
            se = (y_pred.float() - y.float()).pow(2)
            fg = (y > threshold).float()
            bg = (y < threshold).float()
            fg_n = fg.sum()
            bg_n = bg.sum()
            fg_loss = (se * fg).sum() / fg_n.clamp_min(1.0)
            bg_loss = (se * bg).sum() / bg_n.clamp_min(1.0)
            fg_frac = fg_n / fg.numel()
        for key, val in (
            (f"{stage}/confmap_loss_fg", fg_loss),
            (f"{stage}/confmap_loss_bg", bg_loss),
            (f"{stage}/confmap_fg_frac", fg_frac),
        ):
            self.log(
                key,
                val,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def train(self, mode: bool = True):
        """Set train/eval mode; a backbone frozen by distillation stays in eval."""
        super().train(mode)
        distiller = getattr(self, "distiller", None)
        if mode and distiller is not None and distiller.frozen_backbone:
            self.model.backbone.eval()
        return self

    def _forward_train(
        self, X: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        """Head outputs for a training step, plus the backbone's when needed.

        The backbone outputs are returned while distilling, Gram anchoring or
        training a loss that reads decoder features (`_needs_backbone_outputs`).
        """
        need = self.distiller is not None or self._needs_backbone_outputs()
        if prompt is not None:
            if not need:
                return self.model(X, prompt=prompt), None
            return self.model(X, return_backbone_outputs=True, prompt=prompt)
        if not need:
            return self.model(X), None
        return self.model(X, return_backbone_outputs=True)

    def _needs_backbone_outputs(self) -> bool:
        """Whether a training term other than distillation reads backbone outputs."""
        chain = self.chain_losses
        return (
            self.gram_anchor is not None
            or getattr(self, "dataset_residual_head", None) is not None
            or bool(
                chain is not None
                and (
                    chain.trace_enabled or getattr(chain, "fisher_split_enabled", False)
                )
            )
        )

    def _with_distillation(
        self,
        loss: torch.Tensor,
        X: torch.Tensor,
        outputs: Dict[str, torch.Tensor],
        backbone_outputs: Optional[Dict[str, Any]],
        batch: Dict,
        *,
        prompt: Optional[torch.Tensor] = None,
        chirality_prior: Optional[Any] = None,
    ) -> torch.Tensor:
        """The loss to optimize: ``loss`` plus the distillation terms, if any.

        Logs ``train/distill_heatmap``, ``train/distill_feat`` (stage 1 with a
        feature term), optional auxiliary KD terms, and ``train/distill_weight``
        (``r(t)``) as epoch means. ``loss`` (the supervised loss) is what
        ``loss`` / ``train/loss`` log, so those stay comparable with runs that
        do not distill.

        Args:
            loss: The step's supervised loss.
            X: The normalized input batch.
            outputs: The network's head outputs.
            backbone_outputs: The backbone's output dict (`_forward_train`).
            batch: The training batch.
            prompt: Optional ``(B, C_p, H, W)`` spatial prompt forwarded to the
                teacher when prompt-conditioned.
            chirality_prior: Optional chirality prior forwarded to the teacher.
        """
        distiller = self.distiller
        if distiller is None:
            return loss
        n_nodes = outputs[distiller.student_head].shape[1]
        # The labeled mask only: the distillation terms are weighted by group by
        # `distillation.node_groups`, not `data_config.node_group_weights`.
        node_weights = self._get_node_weights(
            batch, n_nodes, X.device, group_weighted=False
        )
        terms = distiller.loss_terms(
            X,
            outputs,
            backbone_outputs,
            batch,
            node_weights,
            prompt=prompt,
            chirality_prior=chirality_prior,
        )
        r = distiller.weight(self.global_step, distiller.total_steps(self._trainer))
        self.log(
            "train/distill_sup_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        for key, value in terms.items():
            self.log(
                f"train/distill_{key}",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"train/distill_{key}_loss",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        self.log("train/distill_weight", r, on_step=False, on_epoch=True)
        return distiller.combine(loss, terms, r)

    def training_step(self, batch, batch_idx):
        """Training step."""
        pass

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        pass

    def _trainable_param_groups(self):
        """Parameters that require grad, split into LR groups when asked for.

        A ``pretrained`` backbone can train its encoder at a scaled (and, for a
        plain ViT, layer-wise decayed) learning rate; everything else -- neck,
        decoder, heads -- trains at ``self.lr`` in the group named ``"base"``.
        Without those options this is the flat list of trainable parameters (a
        single optimizer group, as before).
        """
        trainable = [p for p in self.parameters() if p.requires_grad]
        backbone = getattr(self.model, "backbone", None)
        groups_fn = getattr(backbone, "encoder_param_groups", None)
        if groups_fn is None:
            if (self.encoder_lr_scale not in (None, 1.0)) or self.layer_decay:
                logger.warning(
                    "trainer_config.optimizer.encoder_lr_scale / layer_decay apply "
                    "to `pretrained` backbones only; ignored for this backbone."
                )
            return trainable
        encoder_groups = groups_fn(
            self.lr,
            encoder_lr_scale=self.encoder_lr_scale,
            layer_decay=self.layer_decay,
        )
        if not encoder_groups:
            return trainable
        in_encoder = {id(p) for g in encoder_groups for p in g["params"]}
        rest = [p for p in trainable if id(p) not in in_encoder]
        return [{"params": rest, "lr": self.lr, "name": "base"}] + encoder_groups

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """The optimizer over the trainable parameters (see `_trainable_param_groups`).

        With ``weight_decay`` set, every LR group is split into a decayed half
        (weight matrices / kernels) and a no-decay half (biases, norms, 1-D params,
        position embeddings and special tokens), each keeping the group's LR.
        Without it, the optimizer is built exactly as before (torch's default
        decay for the optimizer, on every parameter).

        ``SPDAdamW`` additionally marks the pretrained encoder's weights for
        Selective Projection Decay (see `_spd_param_groups`).
        """
        optimizers = OPTIMIZERS
        if self.optimizer not in optimizers:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}; expected one of "
                f"{list(optimizers)}."
            )
        # Only optimize params that require gradients so a frozen pretrained
        # backbone (freeze=True) is excluded; a no-op for fully-trainable models.
        params = self._trainable_param_groups()
        kwargs: Dict[str, Any] = dict(lr=self.lr, amsgrad=self.amsgrad)
        if self.weight_decay is not None:
            params = split_weight_decay(params, self, self.weight_decay)
            kwargs["weight_decay"] = float(self.weight_decay)
        if self.optimizer == "SPDAdamW":
            params = self._spd_param_groups(params, kwargs)
        return optimizers[self.optimizer](params, **kwargs)

    def _spd_param_groups(self, params, kwargs: Dict[str, Any]) -> List[Dict]:
        """Mark the pretrained encoder's decayed weights for ``SPDAdamW``.

        Only the weights that ``weight_decay`` decays (the ``.../decay`` halves:
        matrices and kernels, never biases, norms, position embeddings or special
        tokens) of the backbone's encoder (``backbone.enc``) are projected, and
        only those with a genuinely pretrained anchor: the backbone's snapshot of
        its loaded pretrained weights, else a pretrained Gram-anchoring teacher's
        (``gram_anchoring`` with a Hub teacher). Mixed groups are split by
        parameter (both halves keep the group's options); everything else is
        ``spd=False`` and trains as AdamW. Without ``weight_decay`` or without
        pretrained anchors nothing is projected (with a warning). Adds
        ``spd_lambda`` and ``spd_anchors`` to ``kwargs``.

        Args:
            params: Parameters or param groups.
            kwargs: Optimizer keyword arguments (updated in place).

        Returns:
            The param groups.
        """
        if params and not isinstance(params[0], dict):
            params = [{"params": list(params), "name": "base"}]
        backbone = getattr(self.model, "backbone", None)
        enc = getattr(backbone, "enc", None)
        reference = None
        if enc is not None:
            if getattr(backbone, "_pretrained_sd", None) is not None:
                reference = backbone._pretrained_sd
            elif self.gram_anchor is not None and self.gram_anchor.pretrained:
                reference = self.gram_anchor.pretrained_encoder_state_dict()
        anchors: Dict[int, torch.Tensor] = {}
        if reference is not None:
            for name, p in enc.named_parameters():
                if name in reference and reference[name].shape == p.shape:
                    anchors[id(p)] = reference[name]
        if self.weight_decay is None or not anchors:
            reason = (
                "trainer_config.optimizer.weight_decay is unset (it selects the "
                "weights to project)"
                if self.weight_decay is None
                else "this model has no pretrained encoder weights to anchor to"
            )
            logger.warning(
                f"optimizer_name 'SPDAdamW': {reason}; nothing is projected and it "
                "trains as AdamW."
            )
        groups = []
        for group in params:
            rest = {k: v for k, v in group.items() if k != "params"}
            decayed = float(rest.get("weight_decay", 0.0) or 0.0) > 0.0 and not str(
                rest.get("name", "")
            ).endswith("no_decay")
            if self.weight_decay is None:
                decayed = False
            spd = [p for p in group["params"] if decayed and id(p) in anchors]
            other = [p for p in group["params"] if not (decayed and id(p) in anchors)]
            for half, flag in ((spd, True), (other, False)):
                if half:
                    groups.append({**rest, "params": half, "spd": flag})
        kwargs["spd_lambda"] = float(self.spd_lambda)
        spd_ids = {id(p) for g in groups if g["spd"] for p in g["params"]}
        kwargs["spd_anchors"] = {k: v for k, v in anchors.items() if k in spd_ids}
        return groups

    def _optimizer_steps_per_epoch(self) -> int:
        """Optimizer steps per epoch on this rank (for per-step LR schedules).

        The training batches Lightning runs per epoch on this rank (the train
        loader's length, after ``limit_train_batches``) over
        ``accumulate_grad_batches``, as Lightning counts them. Independent of
        ``max_epochs`` / ``max_steps``.
        """
        trainer = self.trainer
        if trainer.train_dataloader is None:
            # `configure_optimizers` runs before the fit loop loads the data.
            trainer.fit_loop.setup_data()
        batches = trainer.num_training_batches
        if not batches or math.isinf(batches):
            raise ValueError(
                "A per-step LR schedule needs a finite number of training batches "
                "per epoch."
            )
        return max(1, math.ceil(batches / trainer.accumulate_grad_batches))

    def _total_optimizer_steps(self) -> int:
        """Optimizer steps in the whole run (``max_epochs``, capped by ``max_steps``)."""
        trainer = self.trainer
        max_steps = trainer.max_steps if trainer.max_steps not in (None, -1) else None
        if trainer.max_epochs is None or trainer.max_epochs < 0:
            if max_steps is None:
                raise ValueError(
                    "A per-step LR schedule needs a finite run length; set "
                    "trainer_config.max_epochs, trainer_config.max_steps, or the "
                    "schedule's own max_steps."
                )
            return int(max_steps)
        total = trainer.max_epochs * self._optimizer_steps_per_epoch()
        return int(min(total, max_steps) if max_steps is not None else total)

    def configure_optimizers(self, optimizer=None):
        """Configure optimiser and learning rate scheduler.

        Args:
            optimizer: Optional pre-built optimizer. Subclasses that need a custom
                parameter set (e.g. the embedding model's frozen-backbone filter) build
                their own optimizer and pass it here so the scheduler is bound to the
                SAME optimizer that is returned (Lightning rejects a scheduler attached
                to an optimizer that is not returned from ``configure_optimizers``).
        """
        if optimizer is None:
            optimizer = self._build_optimizer()

        lr_scheduler_cfg = LRSchedulerConfig()
        if self.lr_scheduler is None:
            return {
                "optimizer": optimizer,
            }

        # Encoder param groups train at a fraction of `self.lr` (encoder_lr_scale /
        # layer_decay). A schedule's absolute LRs (warmup start, floor, end) are set
        # against `self.lr`, so give each group the same fraction of them; applied
        # as-is, a floor above a deep-decayed group's LR would raise that group.
        group_ratios = [
            g["lr"] / self.lr if self.lr else 1.0 for g in optimizer.param_groups
        ]

        def _per_group_lr(value):
            if all(r == 1.0 for r in group_ratios):
                return value
            if isinstance(value, Sequence) and not isinstance(value, str):
                if len(value) == len(group_ratios):
                    return list(value)  # already one per param group
                if len(value) != 1:
                    raise ValueError(
                        f"An LR schedule value {list(value)} gives {len(value)} "
                        "entries, but encoder_lr_scale / layer_decay split the "
                        f"optimizer into {len(group_ratios)} param groups. Give one "
                        "value; it is scaled for each group."
                    )
                value = value[0]
            return [float(value) * r for r in group_ratios]

        scheduler = None
        if isinstance(self.lr_scheduler, str):
            if self.lr_scheduler == "step_lr":
                lr_scheduler_cfg.step_lr = StepLRConfig()
            elif self.lr_scheduler == "reduce_lr_on_plateau":
                lr_scheduler_cfg.reduce_lr_on_plateau = ReduceLROnPlateauConfig()
            elif self.lr_scheduler == "cosine_annealing_warmup":
                lr_scheduler_cfg.cosine_annealing_warmup = CosineAnnealingWarmupConfig()
            elif self.lr_scheduler == "linear_warmup_linear_decay":
                lr_scheduler_cfg.linear_warmup_linear_decay = (
                    LinearWarmupLinearDecayConfig()
                )
            else:
                # An unrecognized name left `lr_scheduler_cfg` at its default, whose
                # `reduce_lr_on_plateau` is populated (the other three default to
                # None) -- so a typo silently trained on ReduceLROnPlateau instead of
                # the schedule the user asked for. Name the valid choices instead.
                raise ValueError(
                    f"Unknown lr_scheduler {self.lr_scheduler!r}. Expected one of "
                    "'step_lr', 'reduce_lr_on_plateau', 'cosine_annealing_warmup', "
                    "'linear_warmup_linear_decay', a scheduler config, or None."
                )

        elif isinstance(self.lr_scheduler, dict) or OmegaConf.is_config(
            self.lr_scheduler
        ):
            # `isinstance(x, dict)` is False for an OmegaConf DictConfig, which is what
            # the trainer and every YAML config actually produce -- so a DictConfig fell
            # through to the default LRSchedulerConfig here. That went unnoticed only
            # because the checks below used to dereference `self.lr_scheduler` directly,
            # bypassing this branch entirely; routing them through `lr_scheduler_cfg`
            # (correct, and required for the string form) exposes it.
            lr_scheduler_cfg = self.lr_scheduler

        # Explicit priority order per LRSchedulerConfig's own docstring:
        # cosine_annealing_warmup > linear_warmup_linear_decay > step_lr >
        # reduce_lr_on_plateau. `reduce_lr_on_plateau` defaults to a populated
        # (non-None) config while the other three default to None, so a plain
        # `for k, v in self.lr_scheduler.items(): if v is not None: ... break`
        # (the previous implementation) picked whichever scheduler happened to
        # be first in the dataclass's FIELD DECLARATION order among the
        # non-None ones -- silently ignoring this documented priority and
        # defaulting to ReduceLROnPlateau for any user who set
        # cosine_annealing_warmup/linear_warmup_linear_decay without also
        # explicitly nulling reduce_lr_on_plateau. No error, no warning --
        # training just ran with the wrong LR schedule indefinitely.
        # Read the LOCAL `lr_scheduler_cfg`, not the raw ctor arg. The string branch
        # above populates `lr_scheduler_cfg` and the dict branch aliases it, but the
        # checks below previously dereferenced `self.lr_scheduler` directly -- so the
        # documented string shorthand (`lr_scheduler="step_lr"`) raised
        # `AttributeError: 'str' object has no attribute 'cosine_annealing_warmup'`,
        # and a PARTIAL dict (a user setting just one scheduler) raised
        # `ConfigAttributeError: Missing key cosine_annealing_warmup`. Only a dict with
        # all four keys present worked. `train()` normalizes the string upstream, which
        # is why the CLI path never hit this; direct LightningModule construction did.
        def _sched(name):
            """Scheduler sub-config by name, tolerating a partial dict."""
            if OmegaConf.is_config(lr_scheduler_cfg):
                return OmegaConf.select(lr_scheduler_cfg, name, default=None)
            # A plain Python dict has no attributes, so `getattr` alone returned
            # None for every name and produced NO scheduler -- silently, where
            # `main` raised. Sub-configs may themselves be dicts, so wrap them
            # for the attribute access the branches below do.
            if isinstance(lr_scheduler_cfg, Mapping):
                sub = lr_scheduler_cfg.get(name, None)
                return OmegaConf.create(sub) if isinstance(sub, Mapping) else sub
            return getattr(lr_scheduler_cfg, name, None)

        def _opt(cfg, key, default=None):
            """Optional sub-config field (absent in configs saved before it existed)."""
            if OmegaConf.is_config(cfg):
                return OmegaConf.select(cfg, key, default=default)
            return getattr(cfg, key, default)

        def _warmup_schedule_lengths(cfg):
            """(warmup, total, interval) of a warmup + decay schedule.

            Per-epoch (the original behavior) unless ``warmup_steps`` is set, in
            which case both lengths are in optimizer steps and Lightning steps the
            scheduler after every optimizer step.
            """
            max_epochs = (
                cfg.max_epochs
                if cfg.max_epochs is not None
                else self.trainer.max_epochs
            )
            warmup_steps = _opt(cfg, "warmup_steps")
            if warmup_steps is None:
                return cfg.warmup_epochs, max_epochs, "epoch"
            max_steps = _opt(cfg, "max_steps")
            if max_steps is None:
                if cfg.max_epochs is not None:
                    max_steps = cfg.max_epochs * self._optimizer_steps_per_epoch()
                else:
                    max_steps = self._total_optimizer_steps()
            return int(warmup_steps), int(max_steps), "step"

        interval = "epoch"
        if _sched("cosine_annealing_warmup") is not None:
            cfg = _sched("cosine_annealing_warmup")
            warmup, total, interval = _warmup_schedule_lengths(cfg)
            scheduler = LinearWarmupCosineAnnealingLR(
                optimizer=optimizer,
                warmup_epochs=warmup,
                max_epochs=total,
                warmup_start_lr=_per_group_lr(cfg.warmup_start_lr),
                eta_min=_per_group_lr(cfg.eta_min),
                # Stepped once per epoch: without this the default
                # `warmup_start_lr=0` trains the whole first epoch at LR 0. A
                # per-step warmup starts at `warmup_start_lr` (one step there).
                skip_warmup_start=interval == "epoch",
            )
        elif _sched("linear_warmup_linear_decay") is not None:
            cfg = _sched("linear_warmup_linear_decay")
            warmup, total, interval = _warmup_schedule_lengths(cfg)
            scheduler = LinearWarmupLinearDecayLR(
                optimizer=optimizer,
                warmup_epochs=warmup,
                max_epochs=total,
                warmup_start_lr=_per_group_lr(cfg.warmup_start_lr),
                end_lr=_per_group_lr(cfg.end_lr),
                # Stepped once per epoch: without this the default
                # `warmup_start_lr=0` trains the whole first epoch at LR 0. A
                # per-step warmup starts at `warmup_start_lr` (one step there).
                skip_warmup_start=interval == "epoch",
            )
        elif _sched("multi_step_lr") is not None:
            cfg = _sched("multi_step_lr")
            milestones = [int(m) for m in (_opt(cfg, "milestones") or [])]
            if not milestones:
                raise ValueError(
                    "lr_scheduler.multi_step_lr.milestones is empty; give the epochs "
                    "(or steps, with milestone_unit: step) to decay the LR at."
                )
            if _opt(cfg, "milestone_unit", "epoch") == "epoch":
                steps_per_epoch = self._optimizer_steps_per_epoch()
                milestones = [m * steps_per_epoch for m in milestones]
            scheduler = LinearWarmupMultiStepLR(
                optimizer=optimizer,
                milestones=milestones,
                gamma=_opt(cfg, "gamma", 0.1),
                warmup_steps=_opt(cfg, "warmup_steps", 0),
                warmup_start_factor=_opt(cfg, "warmup_start_factor", 0.001),
            )
            interval = "step"
        elif _sched("step_lr") is not None:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer=optimizer,
                step_size=_sched("step_lr").step_size,
                gamma=_sched("step_lr").gamma,
            )
        elif _sched("reduce_lr_on_plateau") is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                threshold=_sched("reduce_lr_on_plateau").threshold,
                threshold_mode=_sched("reduce_lr_on_plateau").threshold_mode,
                cooldown=_sched("reduce_lr_on_plateau").cooldown,
                patience=_sched("reduce_lr_on_plateau").patience,
                factor=_sched("reduce_lr_on_plateau").factor,
                min_lr=_per_group_lr(_sched("reduce_lr_on_plateau").min_lr),
            )
        if scheduler is None:
            return {
                "optimizer": optimizer,
            }

        if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) and (
            _sched("reduce_lr_on_plateau") is not None
        ):
            # `reduce_lr_on_plateau` is populated by default; it is replaced, not
            # stacked, by any explicit schedule. Say so, since the config shows both.
            logger.info(
                f"LR schedule: {type(scheduler).__name__} (stepped per {interval}); "
                "the default reduce_lr_on_plateau is not used."
            )

        lr_scheduler = {
            "scheduler": scheduler,
            "monitor": "val/loss",
            "interval": interval,
            "frequency": 1,
        }
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and trainer.check_val_every_n_epoch is None:
            # An int `val_check_interval` validates every N batches, not every
            # epoch, so epoch ends before the first validation have no `val/loss`
            # yet; skip the plateau update there instead of raising.
            lr_scheduler["strict"] = False
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }


class SingleInstanceLightningModule(LightningModel):
    """Lightning Module for SingleInstance Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps and
    forward pass specific to Single Instance model. Single Instance models predict keypoint locations
    directly from the input image without requiring a separate detection step.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )

        self.single_instance_inf_layer = SingleInstanceInferenceModel(
            torch_model=self.forward,
            peak_threshold=0.2,
            input_scale=1.0,
            return_confmaps=True,
            output_stride=self.head_configs.single_instance.confmaps.output_stride,
        )
        self.node_names = self.head_configs.single_instance.confmaps.part_names

    def get_visualization_data(self, sample) -> VisualizationData:
        """Extract visualization data from a sample.

        Args:
            sample: A sample dictionary from the data pipeline.

        Returns:
            VisualizationData containing image, confmaps, peaks, etc.
        """
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)
        output = _outputs_to_fp32(self.single_instance_inf_layer(ex))[0]

        peaks = output["pred_instance_peaks"].cpu().numpy()
        peak_values = output["pred_peak_values"].cpu().numpy()
        img = output["image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_instances = ex["instances"][0].cpu().numpy()
        confmaps = output["pred_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=peak_values,
            gt_instances=gt_instances,
            node_names=list(self.node_names) if self.node_names else [],
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=True,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        # Only squeeze n_samples dim if 5D (batch, n_samples, C, H, W) -> (batch, C, H, W)
        # Avoid double-squeezing when called from validation_step which already squeezes
        if img.ndim == 5:
            img = img.squeeze(1)
        img = img.to(self.device)
        img = normalize_on_gpu(img)
        return self.model(img)["SingleInstanceConfmapsHead"]

    def training_step(self, batch, batch_idx):
        """Training step."""
        X, y = (
            torch.squeeze(batch["image"], dim=1),
            torch.squeeze(batch["confidence_maps"], dim=1),
        )
        X = normalize_on_gpu(X)

        outputs, backbone_outputs = self._forward_train(X)
        y_preds = outputs["SingleInstanceConfmapsHead"]

        loss = self._compute_masked_confmap_loss(y_preds, y, batch)
        self._log_negative_split_metrics(
            [("confmaps", y_preds, y, 1.0)], batch, stage="train"
        )
        self._log_confmap_fg_bg_loss(y_preds, y, stage="train")

        if self.online_mining is not None and self.online_mining:
            loss = loss + self._compute_ohkm(y_preds, y, batch)

        # for part-wise loss
        if self.node_names is not None:
            self._accumulate_node_loss((y - y_preds) ** 2, batch)
        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )

        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        return self._with_distillation(loss, X, outputs, backbone_outputs, batch)

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        X, y = (
            torch.squeeze(batch["image"], dim=1),
            torch.squeeze(batch["confidence_maps"], dim=1),
        )
        X = normalize_on_gpu(X)

        y_preds = self.model(X)["SingleInstanceConfmapsHead"]
        val_loss = self._compute_masked_confmap_loss(y_preds, y, batch, stage="val")
        self._log_negative_split_metrics(
            [("confmaps", y_preds, y, 1.0)], batch, stage="val"
        )
        self._log_confmap_fg_bg_loss(y_preds, y, stage="val")
        if self.online_mining is not None and self.online_mining:
            val_loss = val_loss + self._compute_ohkm(y_preds, y, batch)
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._log_unmasked_val_loss(y_preds, y, batch)

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            with torch.no_grad():
                # Squeeze n_samples dim from image for inference (batch, 1, C, H, W) -> (batch, C, H, W)
                inference_batch = {k: v for k, v in batch.items()}
                if inference_batch["image"].ndim == 5:
                    inference_batch["image"] = inference_batch["image"].squeeze(1)
                inference_output = _outputs_to_fp32(
                    self.single_instance_inf_layer(inference_batch)
                )
                if isinstance(inference_output, list):
                    inference_output = inference_output[0]

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions are already in original image space (inference divides by eff_scale)
                pred_peaks = inference_output["pred_instance_peaks"][i].cpu().numpy()
                pred_scores = inference_output["pred_peak_values"][i].cpu().numpy()

                # Transform GT from preprocessed to original image space
                # Note: instances have shape (1, max_inst, n_nodes, 2) - squeeze n_samples dim
                gt_prep = batch["instances"][i].cpu().numpy()
                if gt_prep.ndim == 4:
                    gt_prep = gt_prep.squeeze(0)  # (max_inst, n_nodes, 2)
                gt_orig = gt_prep / eff
                num_inst = batch["num_instances"][i].item()
                gt_orig = gt_orig[:num_inst]  # Only valid instances

                self.val_predictions.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "pred_peaks": pred_peaks,
                        "pred_scores": pred_scores,
                    }
                )
                self.val_ground_truth.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "gt_instances": gt_orig,
                        "num_instances": num_inst,
                    }
                )


class TopDownCenteredInstanceLightningModule(LightningModel):
    """Lightning Module for TopDownCenteredInstance Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps
    and forward pass specific to TopDown Centered instance model. Top-Down models use a two-stage
    approach: first detecting centroids, then predicting keypoints for each detected centroid.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )

        cm_cfg = self.head_configs.centered_instance.confmaps
        self._is_simcc = getattr(self.model, "simcc_head", None) is not None
        # Epoch-end eval decodes like `sleap-nn predict` does by default: DARK,
        # blurred with the head's training sigma (it used grid peaks before). A SimCC
        # model uses this for pictures only, on maps drawn by `_forward_confmaps`
        # (its sigma is in input pixels).
        self.instance_peaks_inf_layer = FindInstancePeaks(
            torch_model=self._forward_confmaps,
            peak_threshold=0.2,
            return_confmaps=True,
            output_stride=SIMCC_VIS_STRIDE if self._is_simcc else cm_cfg.output_stride,
            refinement="dark",
            dark_blur_sigma=float(cm_cfg.sigma)
            / (SIMCC_VIS_STRIDE if self._is_simcc else 1),
        )

        self.node_names = self.head_configs.centered_instance.confmaps.part_names
        self._prompt_vis_power = float(
            getattr(self.model.backbone, "prompt_vis_power", 1.0) or 1.0
        )
        self._simcc_split_ratio = (
            float(self.model.simcc_spec.split_ratio) if self._is_simcc else 2.0
        )
        self._simcc_sigma_bins = float(cm_cfg.sigma) * self._simcc_split_ratio
        self._probpose_loss_weight = float(
            getattr(cm_cfg, "probpose_loss_weight", 0.002) or 0.0
        )
        self._probpose_eoks_loss_weight = float(
            getattr(cm_cfg, "probpose_eoks_loss_weight", 0.002) or 0.0
        )
        self._dataset_residual_l2 = 0.0
        self._imcorr_loss_weight = float(
            getattr(cm_cfg, "imcorr_loss_weight", 0.01) or 0.0
        )
        #: Per-stage ``[[correct pos, neg], [count pos, neg]]`` sums of this epoch.
        self._epoch_chirality: Dict[str, torch.Tensor] = {}
        #: Per-stage ``[correct, count]`` of the samples exempt from the
        #: view-factored swap (``chirality_no_swap``) this epoch.
        self._epoch_chirality_exempt: Dict[str, torch.Tensor] = {}
        #: Per-stage ``[correct, bce sum, count]`` of the ProbPose ``visible``
        #: channel this epoch (pooled, as a batch may supervise none of it).
        self._epoch_probpose_vis: Dict[str, torch.Tensor] = {}
        #: Whether training files are exempt from the swap
        #: (``data_config.preprocessing.chirality_no_swap_files``; set by
        #: `get_lightning_model_from_config`).
        self._chirality_no_swap_files = False
        self._chirality_loss_weight = float(
            getattr(cm_cfg, "chirality_loss_weight", 0.0005) or 0.0
        )
        self._chirality_pos_weight = float(
            getattr(cm_cfg, "chirality_pos_weight", 1.0) or 1.0
        )
        self._chirality_view_factored = bool(
            getattr(cm_cfg, "chirality_view_factored", False)
        )
        (
            self._chirality_ant_idx,
            self._chirality_post_idx,
            self._chirality_pairs,
            self._chirality_flip_idx,
        ) = self._resolve_chirality_indices(cm_cfg)
        # Experimental coordinate losses (`sleap_nn.training.coordinate_losses`),
        # set from `trainer_config.coordinate_losses` by
        # `get_lightning_model_from_config`; None = plain confmap training.
        self.coord_losses = None

    @staticmethod
    def _resolve_chirality_indices(
        cm_cfg: DictConfig,
    ) -> Tuple[Optional[int], Optional[int], List[Tuple[int, int]], List[int]]:
        """Resolve anterior/posterior/bilateral node indices and flip permutation."""
        names = list(getattr(cm_cfg, "part_names", None) or [])
        pos = {n: i for i, n in enumerate(names)}
        short: Dict[str, List[int]] = {}
        for i, n in enumerate(names):
            if "/" in n:
                short.setdefault(n.split("/", 1)[1], []).append(i)

        def _resolve(ref: Any) -> Optional[int]:
            if ref is None or isinstance(ref, bool):
                return None
            if isinstance(ref, int):
                return ref if 0 <= ref < len(names) else None
            ref_s = str(ref)
            if ref_s in pos:
                return pos[ref_s]
            hits = short.get(ref_s)
            if hits and len(hits) == 1:
                return hits[0]
            return None

        ant_idx = _resolve(getattr(cm_cfg, "chirality_anterior_node", None))
        post_idx = _resolve(getattr(cm_cfg, "chirality_posterior_node", None))

        pairs: List[Tuple[int, int]] = []
        raw_pairs = getattr(cm_cfg, "chirality_bilateral_pairs", None)
        if raw_pairs:
            for pair in raw_pairs:
                if len(pair) == 2:
                    li, ri = _resolve(pair[0]), _resolve(pair[1])
                    if li is not None and ri is not None and li != ri:
                        pairs.append((li, ri))

        flip_idx = list(range(len(names)))
        for li, ri in pairs:
            flip_idx[li], flip_idx[ri] = ri, li
        return ant_idx, post_idx, pairs, flip_idx

    @staticmethod
    def _chirality_no_swap(
        batch: Dict,
        ch_targets: torch.Tensor,
        ch_valid: torch.Tensor,
        ch_signed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Chirality targets with the batch's ``chirality_no_swap`` samples exempt.

        Exempt samples (from files listed in
        ``data_config.preprocessing.chirality_no_swap_files``) get signed prior
        ``0`` (no view-factored swap) and the "do not swap" chirality target; see
        :func:`~sleap_nn.architectures.probpose.apply_chirality_no_swap`. Without
        the key, returns the inputs and ``None``.
        """
        no_swap = batch.get("chirality_no_swap", None)
        if no_swap is None:
            return ch_targets, ch_valid, ch_signed, None
        from sleap_nn.architectures.probpose import apply_chirality_no_swap

        no_swap = torch.as_tensor(no_swap, device=ch_targets.device).reshape(-1)
        no_swap = no_swap.to(dtype=torch.bool)
        ch_targets, ch_valid, ch_signed = apply_chirality_no_swap(
            ch_targets, ch_valid, ch_signed, no_swap
        )
        return ch_targets, ch_valid, ch_signed, no_swap

    def _apply_view_factored_targets(
        self,
        y: torch.Tensor,
        batch: Dict,
        ch_signed: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict]:
        """Swap bilateral GT targets into negative-handedness canonical order."""
        pos_mask = ch_signed > 0.0
        f_idx = torch.as_tensor(
            self._chirality_flip_idx, device=device, dtype=torch.long
        )
        y_out = torch.where(pos_mask.view(-1, 1, 1, 1), y[:, f_idx], y)
        train_batch = dict(batch)
        if "instance" in train_batch and torch.is_tensor(train_batch["instance"]):
            inst_t = train_batch["instance"].to(device=device)
            if inst_t.ndim == 4:
                train_batch["instance"] = torch.where(
                    pos_mask.view(-1, 1, 1, 1), inst_t[:, :, f_idx, :], inst_t
                )
            elif inst_t.ndim == 3:
                train_batch["instance"] = torch.where(
                    pos_mask.view(-1, 1, 1), inst_t[:, f_idx, :], inst_t
                )
        if "node_weights" in train_batch and torch.is_tensor(
            train_batch["node_weights"]
        ):
            nw_t = train_batch["node_weights"].to(device=device)
            if nw_t.ndim == 3:
                train_batch["node_weights"] = torch.where(
                    pos_mask.view(-1, 1, 1), nw_t[:, :, f_idx], nw_t
                )
            elif nw_t.ndim == 2:
                train_batch["node_weights"] = torch.where(
                    pos_mask.view(-1, 1), nw_t[:, f_idx], nw_t
                )
        if "probpose_targets" in train_batch and torch.is_tensor(
            train_batch["probpose_targets"]
        ):
            ppt = train_batch["probpose_targets"].to(device=device)
            train_batch["probpose_targets"] = torch.where(
                pos_mask.view(-1, 1, 1), ppt[:, :, f_idx], ppt
            )
        if "probpose_mask" in train_batch and torch.is_tensor(
            train_batch["probpose_mask"]
        ):
            ppm = train_batch["probpose_mask"].to(device=device)
            if ppm.ndim == 3:
                train_batch["probpose_mask"] = torch.where(
                    pos_mask.view(-1, 1, 1), ppm[:, :, f_idx], ppm
                )
            else:
                train_batch["probpose_mask"] = torch.where(
                    pos_mask.view(-1, 1), ppm[:, f_idx], ppm
                )
        return y_out, train_batch

    def on_before_optimizer_step(self, optimizer) -> None:
        """Update online diagonal-Fisher stats after backward before optimizer step."""
        super().on_before_optimizer_step(optimizer)
        chain = getattr(self, "chain_losses", None)
        if chain is not None and getattr(chain, "fisher_split_enabled", False):
            chain.update_fisher(self.model)

    def get_visualization_data(self, sample) -> VisualizationData:
        """Extract visualization data from a sample."""
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["instance_image"] = ex["instance_image"].unsqueeze(dim=0)
        output = _outputs_to_fp32(self.instance_peaks_inf_layer(ex))

        peaks = output["pred_instance_peaks"].cpu().numpy()
        peak_values = output["pred_peak_values"].cpu().numpy()
        img = output["instance_image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_instances = ex["instance"].cpu().numpy()
        confmaps = output["pred_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=peak_values,
            gt_instances=gt_instances,
            node_names=list(self.node_names) if self.node_names else [],
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=True,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def forward(
        self,
        img,
        prompt: Optional[torch.Tensor] = None,
        chirality_prior: Optional[Union[str, torch.Tensor]] = None,
    ):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        in_ch = int(self.model.backbone_config.in_channels)
        prompt_ch = int(getattr(self.model.backbone, "prompt_channels", 0) or 0)
        if (
            prompt is None
            and prompt_ch > 0
            and (
                img.shape[-3] == in_ch + prompt_ch
                or (
                    img.shape[-3] != in_ch
                    and img.shape[-3] in (1 + prompt_ch, 3 + prompt_ch)
                )
            )
        ):
            prompt = img[:, -prompt_ch:].float()
            img = img[:, :-prompt_ch]
        img = normalize_on_gpu(img)
        fwd_kwargs: Dict[str, Any] = {}
        if prompt is not None:
            fwd_kwargs["prompt"] = prompt
        if chirality_prior is not None:
            fwd_kwargs["chirality_prior"] = chirality_prior
        outputs = self.model(img, **fwd_kwargs)
        if any(
            k in outputs
            for k in (
                "SimCCX",
                "SimCCCoords",
                "ProbPoseHead",
                "ImCorrCoords",
                "ChiralityHead",
            )
        ):
            # The inference layer reads SimCC, ProbPose, ImCorr, and Chirality outputs too.
            return outputs
        return outputs["CenteredInstanceConfmapsHead"]

    def _forward_confmaps(self, img, prompt: Optional[torch.Tensor] = None):
        """:meth:`forward`'s confidence maps only (for the epoch-end decoder)."""
        out = self.forward(img, prompt=prompt)
        if isinstance(out, dict):
            if "SimCCX" in out:
                from sleap_nn.architectures.simcc_head import simcc_confmaps

                return simcc_confmaps(
                    out["SimCCX"],
                    out["SimCCY"],
                    self._simcc_split_ratio,
                    self._simcc_sigma_bins,
                    stride=SIMCC_VIS_STRIDE,
                )
            return out["CenteredInstanceConfmapsHead"]
        return out

    #: Spatial prompt channels (set from the config by the training factory).
    prompt_spec = None

    def on_before_batch_transfer(self, batch, dataloader_idx: int):
        """Find the occupied neighbour prompt slots while the batch is on the CPU.

        Adds ``neighbor_prompt_slots`` ``(B, R)``, the slots
        :meth:`_prompt_from_batch` draws. Finding them on the GPU would wait for
        the previous step's work. ``R`` is the smallest that fits; spare entries
        repeat a slot, which changes nothing (neighbours are combined by maximum).
        """
        batch = super().on_before_batch_transfer(batch, dataloader_idx)
        nk = batch.get("neighbor_prompt_kpts") if isinstance(batch, dict) else None
        if nk is None or nk.numel() == 0 or nk.device.type != "cpu":
            return batch
        from sleap_nn.architectures.prompt_adapter import occupied_neighbor_slots

        slots = occupied_neighbor_slots(nk, batch.get("neighbor_prompt_vis"))
        # A leading batch dimension, like every other entry (Lightning infers the
        # batch size from the entries).
        n_batch = nk.shape[0]
        spare = -slots.numel() % n_batch
        batch["neighbor_prompt_slots"] = torch.cat(
            [slots, slots[:1].expand(spare)]
        ).reshape(n_batch, -1)
        return batch

    def _prompt_from_batch(
        self, batch: Dict, X: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Render ``(B, C_p, H, W)`` spatial prompt on GPU when active in the model."""
        prompt_ch = int(getattr(self.model.backbone, "prompt_channels", 0) or 0)
        if prompt_ch <= 0 or "prompt_kpts" not in batch:
            return None
        from sleap_nn.architectures.prompt_adapter import (
            render_spatial_prompt,
            render_spatial_prompt_with_neighbors,
        )

        spec = self.prompt_spec
        if spec is None:
            raise ValueError(
                "The batch carries prompt points but the module has no prompt "
                "settings (data_config.preprocessing.prompt_mode / prompt_nodes)."
            )
        sigma = float(getattr(self.model.backbone, "prompt_sigma", 16.0) or 16.0)
        vis_power = float(
            getattr(self, "_prompt_vis_power", None)
            or getattr(self.model.backbone, "prompt_vis_power", 1.0)
            or 1.0
        )

        def weights(key):
            v = batch.get(key)
            if v is None:
                return None
            v = v.to(device=X.device, dtype=torch.float32)
            return v.clamp(0.0, 1.0).pow(vis_power) if vis_power != 1.0 else v

        kpts = batch["prompt_kpts"].to(device=X.device)
        if spec.neighbors:
            nk = batch.get("neighbor_prompt_kpts")
            slots = batch.get("neighbor_prompt_slots")
            return render_spatial_prompt_with_neighbors(
                kpts,
                weights("prompt_vis"),
                nk.to(device=X.device) if nk is not None else None,
                weights("neighbor_prompt_vis"),
                tuple(X.shape[-2:]),
                sigma=sigma,
                edges=spec.edges,
                symmetrize_pairs=spec.symmetrize_pairs,
                nbr_slots=slots.to(device=X.device) if slots is not None else None,
            )
        return render_spatial_prompt(
            kpts,
            weights("prompt_vis"),
            tuple(X.shape[-2:]),
            sigma=sigma,
            edges=spec.edges,
            symmetrize_pairs=spec.symmetrize_pairs,
        )

    def _confmap_targets(self, batch, X):
        """Batch confidence maps, rendered on the GPU when the loader skipped them.

        ``crop_pipeline="warp"`` with ``gpu_confmaps`` ships only crop keypoints
        (``instance``); the maps use the same ``make_confmaps`` math as the workers.
        """
        if "confidence_maps" in batch:
            return torch.squeeze(batch["confidence_maps"], dim=1)
        from sleap_nn.data.topdown_warp import render_confmaps

        cfg = self.head_configs.centered_instance.confmaps
        return render_confmaps(
            batch["instance"], tuple(X.shape[-2:]), cfg.sigma, cfg.output_stride
        )

    def _coordinate_term(self, y_preds, batch, stage: str) -> torch.Tensor:
        """The unweighted coordinate term, logged as ``{stage}/coord_<term>``.

        With node-group weights, the term sees the group-weighted ``node_weights``.
        """
        grouping = getattr(self, "node_group_weighting", None)
        instance = batch.get("instance", None)
        if (
            grouping is not None
            and torch.is_tensor(instance)
            and instance.shape[-2] == grouping.n_nodes
        ):
            raw = batch.get("node_weights", None)
            raw = (
                torch.ones(instance.shape[0], grouping.n_nodes)
                if raw is None
                else raw.reshape(raw.shape[0], -1)
            )
            batch = dict(batch)
            batch["node_weights"] = grouping(raw.to(y_preds.device))
        term = self.coord_losses(y_preds, batch)
        self.log(
            f"{stage}/{self.coord_losses.log_name}",
            term,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return term

    def _log_epoch(self, key: str, value: torch.Tensor) -> None:
        self.log(
            key, value, prog_bar=False, on_step=False, on_epoch=True, sync_dist=True
        )

    def _log_chirality_metrics(self, stage: str, metrics: Dict) -> None:
        """Log the overall chirality accuracy and accumulate the per-class ones.

        The per-class sums stay on the device (no host sync per step);
        `_log_epoch_chirality` logs them at the end of the epoch. With samples
        exempt from the view-factored swap (``chirality_exempt_*`` metrics), a
        batch may hold no other sample, so the overall accuracy is pooled over
        the epoch's samples and logged there instead of per step.
        """
        if "chirality_exempt_count" not in metrics:
            self._log_epoch(f"{stage}/chirality_acc", metrics["chirality_acc"])
        counts = torch.stack([metrics[f"chirality_{c}_count"] for c in ("pos", "neg")])
        accs = torch.stack([metrics[f"chirality_{c}_acc"] for c in ("pos", "neg")])
        # A class missing from the batch has accuracy NaN and count 0.
        sums = torch.stack([torch.nan_to_num(accs, nan=0.0) * counts, counts]).detach()
        total = self._epoch_chirality.get(stage)
        self._epoch_chirality[stage] = sums if total is None else total + sums
        if "chirality_exempt_count" in metrics:
            n = metrics["chirality_exempt_count"]
            ex = torch.stack(
                [torch.nan_to_num(metrics["chirality_exempt_acc"], nan=0.0) * n, n]
            ).detach()
            total = self._epoch_chirality_exempt.get(stage)
            self._epoch_chirality_exempt[stage] = ex if total is None else total + ex

    def _log_epoch_chirality(self, stage: str) -> None:
        """Log ``{stage}/chirality_{pos,neg}_acc`` over the epoch's samples.

        A class with no samples this epoch is not logged. A collective under DDP
        (the sums are reduced across ranks), so every rank of a model with a
        chirality head calls it, and then logs the same keys. With files exempt
        from the view-factored swap, ``{stage}/chirality_exempt_acc`` is the
        accuracy on their samples (the "do not swap" class), and
        ``{stage}/chirality_acc`` the accuracy on the other samples.
        """
        if getattr(self.model, "chirality_head", None) is None:
            return
        sums = self._epoch_chirality.pop(stage, None)
        if sums is None:
            sums = torch.zeros(2, 2, device=self.device)
        exempt = getattr(self, "_epoch_chirality_exempt", {}).pop(stage, None)
        if getattr(self, "_chirality_no_swap_files", False) or (
            exempt is not None and self.trainer.world_size == 1
        ):
            if exempt is None:
                exempt = torch.zeros(2, device=self.device)
            sums = torch.cat([sums, exempt.reshape(2, 1)], dim=1)
        if self.trainer.world_size > 1:
            sums = self.trainer.strategy.reduce(sums, reduce_op="sum")
        correct, counts = sums.tolist()
        if len(counts) == 3 and counts[0] + counts[1] > 0:
            # With exempt samples: the accuracy over the others, pooled.
            self.log(
                f"{stage}/chirality_acc",
                (correct[0] + correct[1]) / (counts[0] + counts[1]),
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
        for cls, n_correct, n in zip(("pos", "neg", "exempt"), correct, counts):
            if n > 0:
                self.log(
                    f"{stage}/chirality_{cls}_acc",
                    n_correct / n,
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )

    def on_train_epoch_end(self):
        """Base epoch logs, then the per-class chirality accuracies."""
        super().on_train_epoch_end()
        self._log_epoch_chirality("train")
        self._log_epoch_probpose_vis("train")

    def on_validation_epoch_end(self):
        """Base epoch logs, then the per-class chirality accuracies."""
        super().on_validation_epoch_end()
        self._log_epoch_chirality("val")
        self._log_epoch_probpose_vis("val")

    def _accumulate_probpose_vis(self, stage: str, metrics: Dict) -> None:
        """Add a batch's ProbPose ``visible`` sums to the epoch's (on device)."""
        sums = torch.stack(
            [metrics["vis_correct"], metrics["vis_bce_sum"], metrics["vis_count"]]
        ).detach()
        store = self.__dict__.setdefault("_epoch_probpose_vis", {})
        total = store.get(stage)
        store[stage] = sums if total is None else total + sums

    def _log_epoch_probpose_vis(self, stage: str) -> None:
        """Log ``{stage}/probpose_vis_acc`` (and ``val/probpose_vis_bce``), pooled.

        Pooled over the epoch's supervised ``visible`` targets rather than
        averaged over batches, so batches with none of them (all from
        ``probpose_vis_ignore_files``) do not pull the means towards 0; not
        logged when the epoch supervised none. A collective under DDP (the sums
        are reduced across ranks), so every rank of a model with a ProbPose head
        calls it, and then logs the same keys.
        """
        if getattr(self.model, "probpose_head", None) is None:
            return
        sums = self.__dict__.get("_epoch_probpose_vis", {}).pop(stage, None)
        if sums is None:
            sums = torch.zeros(3, device=self.device)
        if self.trainer.world_size > 1:
            sums = self.trainer.strategy.reduce(sums, reduce_op="sum")
        correct, bce_sum, count = sums.tolist()
        if count <= 0:
            return
        log = dict(prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        self.log(f"{stage}/probpose_vis_acc", correct / count, **log)
        if stage == "val":
            self.log("val/probpose_vis_bce", bce_sum / count, **log)

    def _probpose_terms(self, outputs, batch, X, y_preds, stage: str, total=None):
        """ProbPose BCE and expected-OKS losses (experimental; logged per epoch).

        Returns ``total`` (default 0) plus the weighted terms, added one by one.
        When the batch lacks the targets, the heads' outputs still enter the sum
        times zero, so every parameter gets a (zero) gradient, as DDP without
        ``find_unused_parameters`` requires.
        """
        from sleap_nn.architectures.probpose import (
            compute_eoks_loss,
            compute_probpose_loss,
        )

        if total is None:
            total = y_preds.new_zeros(())
        if "ProbPoseHead" in outputs:
            logits = outputs["ProbPoseHead"]
            if "probpose_targets" in batch:
                pp_loss, metrics = compute_probpose_loss(
                    logits,
                    batch["probpose_targets"],
                    batch["probpose_mask"],
                    weights=self._probpose_group_weights(batch, logits.device),
                )
                self._log_epoch(f"{stage}/probpose_loss", pp_loss)
                self._log_epoch(f"{stage}/probpose_in_crop_acc", metrics["in_crop_acc"])
                self._accumulate_probpose_vis(stage, metrics)
                if stage == "val":
                    self._log_epoch("val/probpose_oob_bce", metrics["oob_bce"])
                total = total + self._probpose_loss_weight * pp_loss
            else:
                total = total + logits.float().sum() * 0.0
        if "ProbPoseEOKS" in outputs:
            eoks = outputs["ProbPoseEOKS"]
            if "instance" in batch:
                nw = self._get_node_weights(batch, y_preds.shape[1], y_preds.device)
                eoks_loss, metrics = compute_eoks_loss(
                    eoks,
                    y_preds,
                    batch["instance"],
                    nw,
                    tuple(X.shape[-2:]),
                    output_stride=int(
                        self.head_configs.centered_instance.confmaps.output_stride
                    ),
                )
                self._log_epoch(f"{stage}/eoks_loss", eoks_loss)
                if stage == "val":
                    self._log_epoch("val/eoks_mae", metrics["eoks_mae"])
                total = total + self._probpose_eoks_loss_weight * eoks_loss
            else:
                total = total + eoks.float().sum() * 0.0
        return total

    def _extra_train_terms(
        self,
        total,
        outputs,
        backbone_outputs,
        batch,
        X,
        y,
        y_preds,
        *,
        dataset_id: Optional[torch.Tensor] = None,
        ch_targets: Optional[torch.Tensor] = None,
        ch_valid: Optional[torch.Tensor] = None,
        ch_exempt: Optional[torch.Tensor] = None,
    ):
        """``total`` plus the experimental training terms (each absent when off).

        Dataset-residual L2 shrinkage, ProbPose / expected-OKS
        (:meth:`_probpose_terms`), ImCorr Smooth-L1 coordinate refinement,
        ChiralityHead BCE, chain losses (including DiagonalFisherBlockSplit),
        and Gram anchoring of a pretrained ViT encoder, added in that order.
        """
        res_head = getattr(self, "dataset_residual_head", None)
        if res_head is not None:
            if dataset_id is not None and self._dataset_residual_l2 > 0.0:
                res_l2 = res_head.residual_l2_loss()
                total = total + self._dataset_residual_l2 * res_l2
                self._log_epoch("train/dataset_residual_l2", res_l2.detach())
            else:
                # Keep every residual parameter connected to the autograd graph
                # for DDP (`find_unused_parameters=False`).
                total = total + res_head.residual_l2_loss() * 0.0

        total = self._probpose_terms(outputs, batch, X, y_preds, "train", total)

        if "ImCorrCoords" in outputs:
            imcorr_coords = outputs["ImCorrCoords"]
            if "instance" in batch:
                from sleap_nn.training.losses import compute_imcorr_loss

                nw = self._get_node_weights(batch, y_preds.shape[1], y_preds.device)
                imcorr_loss, imcorr_m = compute_imcorr_loss(
                    imcorr_coords,
                    batch["instance"],
                    nw,
                    tuple(X.shape[-2:]),
                )
                self._log_epoch("train/imcorr_loss", imcorr_loss.detach())
                self._log_epoch("train/imcorr_px_err", imcorr_m["imcorr_px_err"])
                if self._imcorr_loss_weight > 0.0:
                    total = total + self._imcorr_loss_weight * imcorr_loss
                else:
                    total = total + imcorr_coords.float().sum() * 0.0
            else:
                total = total + imcorr_coords.float().sum() * 0.0

        if "ChiralityHead" in outputs:
            ch_logits = outputs["ChiralityHead"]
            if ch_targets is not None and ch_valid is not None:
                from sleap_nn.architectures.probpose import compute_chirality_loss

                ch_loss, ch_m = compute_chirality_loss(
                    ch_logits,
                    ch_targets,
                    ch_valid,
                    pos_weight=getattr(self, "_chirality_pos_weight", 1.0),
                    exempt=ch_exempt,
                )
                self._log_epoch("train/chirality_loss", ch_loss.detach())
                self._log_chirality_metrics("train", ch_m)
                if self._chirality_loss_weight > 0.0:
                    total = total + self._chirality_loss_weight * ch_loss
                else:
                    total = total + ch_logits.float().sum() * 0.0
            else:
                total = total + ch_logits.float().sum() * 0.0

        if self.chain_losses is not None and "instance" in batch:
            from sleap_nn.architectures.model import _feature_at_stride

            dec_feat = None
            if backbone_outputs is not None and (
                self.chain_losses.trace_enabled
                or getattr(self.chain_losses, "fisher_split_enabled", False)
            ):
                dec_feat = _feature_at_stride(
                    backbone_outputs,
                    int(self.head_configs.centered_instance.confmaps.output_stride),
                )
            chain_total, chain_logs = self.chain_losses(
                y_preds=y_preds,
                y_gt=y,
                gt_kpts=batch["instance"],
                node_weights=self._get_node_weights(
                    batch, y_preds.shape[1], y_preds.device
                ),
                crop_hw=tuple(X.shape[-2:]),
                decoder_feat=dec_feat,
                model=self.model,
            )
            total = total + chain_total
            for key, value in chain_logs.items():
                self._log_epoch(f"train/{key}", value)
        if self.gram_anchor is not None and backbone_outputs is not None:
            last_tap = backbone_outputs.get("last_tap", None)
            if last_tap is not None:
                gram_raw = self.gram_anchor.compute_loss(
                    last_tap,
                    X,
                    normalize_fn=getattr(self.model.backbone, "_normalize", None),
                )
                gram_loss = self.gram_anchor.weight * gram_raw
                total = total + gram_loss
                self._log_epoch("train/gram_loss", gram_loss.detach())
                self._log_epoch("train/gram_raw", gram_raw.detach())
        return total

    def _decoded_step(self, batch, stage: str) -> torch.Tensor:
        """Train/val step of the latent-point head (``coordinate_losses.decoded``).

        The loss is the weighted decoded-coordinate term alone: the head's latent
        channels have no confidence-map targets. It is what ``loss``,
        ``train/loss`` and ``val/loss`` log.
        """
        X = normalize_on_gpu(torch.squeeze(batch["instance_image"], dim=1))
        y_preds = self.model(X)["CenteredInstanceConfmapsHead"]
        loss = self.coord_losses.weight * self._coordinate_term(y_preds, batch, stage)
        if stage == "train":
            self.log(
                "loss",
                loss,
                prog_bar=True,
                on_step=True,
                on_epoch=False,
                sync_dist=True,
            )
            self._accumulate_loss(loss)
        else:
            self.log(
                "val/loss",
                loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        return loss

    def _probpose_group_weights(
        self, batch: Dict, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Node-group weights of the ProbPose BCE, or ``None`` when grouping is off.

        Computed from the batch's ``probpose_mask`` (the nodes the source labels),
        so a node keeps its ProbPose target where ``unlabeled_points: ignore``
        zeroed its confmap weight.
        """
        grouping = getattr(self, "node_group_weighting", None)
        mask = batch.get("probpose_mask", None)
        if grouping is None or mask is None:
            return None
        if mask.ndim == 3 and mask.shape[1] == 3:
            mask = (mask > 0).any(dim=1)
        mask = mask.reshape(mask.shape[0], -1).to(device=device, dtype=torch.float32)
        if mask.shape[1] != grouping.n_nodes:
            return None
        return grouping((mask > 0).float())

    def _simcc_ohkm_weights(
        self,
        valid_w: torch.Tensor,
        batch: Dict,
        n_nodes: int,
        crop_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Per-node weights SimCC hard keypoint mining ranks with.

        ``valid_w`` (the KL loss weights) when no node option is set. With
        node-group weights, the in-crop labeled mask without them (mining ranks
        nodes on their own loss); with ``ohkm_node_mask``, zero outside it.
        """
        grouping = getattr(self, "node_group_weighting", None)
        node_mask = getattr(self, "ohkm_node_mask", None)
        if grouping is None and node_mask is None:
            return valid_w
        from sleap_nn.architectures.simcc_head import valid_simcc_node_mask

        w = valid_w
        if grouping is not None:
            w = valid_simcc_node_mask(
                batch["instance"].to(device=valid_w.device),
                img_hw=crop_hw,
                node_weights=self._get_node_weights(
                    batch, n_nodes, valid_w.device, group_weighted=False
                ),
            )
        if node_mask is not None:
            w = w * node_mask.to(device=w.device, dtype=w.dtype)
        return w

    def _accumulate_simcc_node_loss(
        self, kl_per_node: torch.Tensor, valid_w: torch.Tensor
    ) -> None:
        """Accumulate per-node SimCC KL losses for epoch-end logging."""
        kl_det = kl_per_node.detach().float()
        active = (valid_w.detach().float() > 0.0).float()
        sums = (kl_det * active).sum(dim=0)
        counts = active.sum(dim=0)
        if self._epoch_node_loss_sum is None:
            self._epoch_node_loss_sum = sums
            self._epoch_node_loss_count = counts
        else:
            self._epoch_node_loss_sum = self._epoch_node_loss_sum + sums
            self._epoch_node_loss_count = self._epoch_node_loss_count + counts

    def _accumulate_per_file_simcc_val_loss(
        self, kl_per_node: torch.Tensor, valid_w: torch.Tensor, batch: Dict
    ) -> None:
        """Add a val batch's masked SimCC KL loss to per-file running sums."""
        names = self.val_file_names
        labels_idx = batch.get("labels_idx", None)
        if not names or labels_idx is None:
            return
        kl_det = kl_per_node.detach().float()
        w = valid_w.detach().float()
        idx = torch.as_tensor(labels_idx, device=kl_det.device).reshape(-1).long()
        if self._val_file_num is None:
            n = len(names)
            self._val_file_num = torch.zeros(
                n, device=kl_det.device, dtype=torch.float64
            )
            self._val_file_den = torch.zeros(
                n, device=kl_det.device, dtype=torch.float64
            )
        self._val_file_num.index_add_(0, idx, (w * kl_det).sum(1).double())
        self._val_file_den.index_add_(0, idx, w.sum(1).double())

    @staticmethod
    def _simcc_px_err(
        pred_coords: torch.Tensor, gt_kpts: torch.Tensor, valid_w: torch.Tensor
    ) -> torch.Tensor:
        """Detached mean L2 pixel error over valid in-crop keypoints."""
        gt = gt_kpts.to(device=pred_coords.device, dtype=torch.float32)
        if gt.ndim == 4 and gt.shape[1] == 1:
            gt = gt.squeeze(1)
        gt_safe = torch.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)
        dist = torch.linalg.norm(pred_coords.detach().float() - gt_safe, dim=-1)
        w = (valid_w.detach().float() > 0.0).float()
        denom = w.sum()
        if float(denom.item()) <= 0.0:
            return pred_coords.new_zeros((), dtype=torch.float32)
        return (dist * w).sum() / denom

    def _simcc_training_step(self, batch, batch_idx):
        """Training step for SimCC-1D top-down pose models."""
        from sleap_nn.architectures.simcc_head import (
            compute_simcc_eoks_loss,
            compute_simcc_kl_loss,
            compute_simcc_ohkm_loss,
        )

        X = torch.squeeze(batch["instance_image"], dim=1)
        X = normalize_on_gpu(X)
        crop_hw = tuple(X.shape[-2:])
        n_nodes = int(self.model.simcc_head.num_nodes)
        prompt = self._prompt_from_batch(batch, X)

        ch_targets = ch_valid = ch_signed = ch_exempt = None
        need_chirality = (
            getattr(self.model, "chirality_head", None) is not None
            or self._chirality_view_factored
        )
        if need_chirality and "instance" in batch:
            from sleap_nn.architectures.probpose import compute_chirality_targets

            nw_ch = self._get_node_weights(batch, n_nodes, X.device)
            meta_sign = batch.get("chirality_sign", None)
            if meta_sign is not None:
                meta_sign = torch.as_tensor(
                    meta_sign, device=X.device, dtype=torch.float32
                )
            ch_targets, ch_valid, ch_signed = compute_chirality_targets(
                batch["instance"].to(device=X.device),
                nw_ch,
                self._chirality_ant_idx,
                self._chirality_post_idx,
                self._chirality_pairs,
                metadata_sign=meta_sign,
            )
            # Samples of files exempt from the view-factored swap.
            ch_targets, ch_valid, ch_signed, ch_exempt = self._chirality_no_swap(
                batch, ch_targets, ch_valid, ch_signed
            )

        # Exact algebraic view-factored chirality: permute bilateral GT targets
        # (L <-> R) for positive-handedness samples while ChiralityHead trains on
        # the original ch_targets.
        train_batch = batch
        if (
            self._chirality_view_factored
            and ch_signed is not None
            and len(self._chirality_flip_idx) == n_nodes
        ):
            pos_mask = ch_signed > 0.0
            f_idx = torch.as_tensor(
                self._chirality_flip_idx, device=X.device, dtype=torch.long
            )
            train_batch = dict(batch)
            if "instance" in train_batch and torch.is_tensor(train_batch["instance"]):
                inst_t = train_batch["instance"].to(device=X.device)
                if inst_t.ndim == 4:
                    train_batch["instance"] = torch.where(
                        pos_mask.view(-1, 1, 1, 1), inst_t[:, :, f_idx, :], inst_t
                    )
                elif inst_t.ndim == 3:
                    train_batch["instance"] = torch.where(
                        pos_mask.view(-1, 1, 1), inst_t[:, f_idx, :], inst_t
                    )
            if "node_weights" in train_batch and torch.is_tensor(
                train_batch["node_weights"]
            ):
                nw_t = train_batch["node_weights"].to(device=X.device)
                if nw_t.ndim == 3:
                    train_batch["node_weights"] = torch.where(
                        pos_mask.view(-1, 1, 1), nw_t[:, :, f_idx], nw_t
                    )
                elif nw_t.ndim == 2:
                    train_batch["node_weights"] = torch.where(
                        pos_mask.view(-1, 1), nw_t[:, f_idx], nw_t
                    )
            if "probpose_targets" in train_batch and torch.is_tensor(
                train_batch["probpose_targets"]
            ):
                ppt = train_batch["probpose_targets"].to(device=X.device)
                train_batch["probpose_targets"] = torch.where(
                    pos_mask.view(-1, 1, 1), ppt[:, :, f_idx], ppt
                )
            if "probpose_mask" in train_batch and torch.is_tensor(
                train_batch["probpose_mask"]
            ):
                ppm = train_batch["probpose_mask"].to(device=X.device)
                if ppm.ndim == 3:
                    train_batch["probpose_mask"] = torch.where(
                        pos_mask.view(-1, 1, 1), ppm[:, :, f_idx], ppm
                    )
                else:
                    train_batch["probpose_mask"] = torch.where(
                        pos_mask.view(-1, 1), ppm[:, f_idx], ppm
                    )

        outputs, backbone_outputs = self._forward_train(X, prompt=prompt)
        nw = self._get_node_weights(train_batch, n_nodes, X.device)
        loss, kl_node, valid_w = compute_simcc_kl_loss(
            outputs["SimCCX"],
            outputs["SimCCY"],
            train_batch["instance"],
            crop_hw,
            nw,
            split_ratio=self._simcc_split_ratio,
            sigma_bins=self._simcc_sigma_bins,
            return_per_node=True,
        )
        if self.online_mining is not None and self.online_mining:
            loss = loss + compute_simcc_ohkm_loss(
                kl_node,
                self._simcc_ohkm_weights(valid_w, train_batch, n_nodes, crop_hw),
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )

        if self.node_names is not None:
            self._accumulate_simcc_node_loss(kl_node, valid_w)

        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )
        self._log_epoch(
            "train/simcc_px_err",
            self._simcc_px_err(
                outputs["SimCCCoords"], train_batch["instance"], valid_w
            ),
        )
        self._accumulate_loss(loss)

        teacher_cp = None
        if (
            self.distiller is not None
            and self._chirality_view_factored
            and getattr(
                getattr(self.distiller, "teacher", None),
                "chirality_view_factored",
                False,
            )
        ):
            teacher_cp = "negative"
        total = self._with_distillation(
            loss,
            X,
            outputs,
            backbone_outputs,
            train_batch,
            prompt=prompt,
            chirality_prior=teacher_cp,
        )

        if "ProbPoseHead" in outputs:
            pp_logits = outputs["ProbPoseHead"]
            if "probpose_targets" in train_batch:
                from sleap_nn.architectures.probpose import compute_probpose_loss

                pp_loss, pp_metrics = compute_probpose_loss(
                    pp_logits,
                    train_batch["probpose_targets"],
                    train_batch["probpose_mask"],
                    weights=self._probpose_group_weights(train_batch, X.device),
                )
                self._log_epoch("train/probpose_loss", pp_loss.detach())
                self._log_epoch("train/probpose_in_crop_acc", pp_metrics["in_crop_acc"])
                self._accumulate_probpose_vis("train", pp_metrics)
                if self._probpose_loss_weight > 0.0:
                    total = total + self._probpose_loss_weight * pp_loss
                else:
                    total = total + pp_logits.float().sum() * 0.0
            else:
                total = total + pp_logits.float().sum() * 0.0

        if "ProbPoseEOKS" in outputs:
            eoks_logits = outputs["ProbPoseEOKS"]
            if "instance" in train_batch:
                eoks_loss, _ = compute_simcc_eoks_loss(
                    eoks_logits,
                    outputs["SimCCCoords"],
                    train_batch["instance"],
                    nw,
                    crop_hw,
                )
                self._log_epoch("train/eoks_loss", eoks_loss.detach())
                if self._probpose_eoks_loss_weight > 0.0:
                    total = total + self._probpose_eoks_loss_weight * eoks_loss
                else:
                    total = total + eoks_logits.float().sum() * 0.0
            else:
                total = total + eoks_logits.float().sum() * 0.0

        if "ChiralityHead" in outputs:
            ch_logits = outputs["ChiralityHead"]
            if ch_targets is not None and ch_valid is not None:
                from sleap_nn.architectures.probpose import compute_chirality_loss

                ch_loss, ch_m = compute_chirality_loss(
                    ch_logits,
                    ch_targets,
                    ch_valid,
                    pos_weight=getattr(self, "_chirality_pos_weight", 1.0),
                    exempt=ch_exempt,
                )
                self._log_epoch("train/chirality_loss", ch_loss.detach())
                self._log_chirality_metrics("train", ch_m)
                if self._chirality_loss_weight > 0.0:
                    total = total + self._chirality_loss_weight * ch_loss
                else:
                    total = total + ch_logits.float().sum() * 0.0
            else:
                total = total + ch_logits.float().sum() * 0.0

        if self.gram_anchor is not None and backbone_outputs is not None:
            last_tap = backbone_outputs.get("last_tap", None)
            if last_tap is not None:
                gram_raw = self.gram_anchor.compute_loss(
                    last_tap,
                    X,
                    normalize_fn=getattr(self.model.backbone, "_normalize", None),
                )
                gram_loss = self.gram_anchor.weight * gram_raw
                total = total + gram_loss
                self._log_epoch("train/gram_loss", gram_loss.detach())
                self._log_epoch("train/gram_raw", gram_raw.detach())
        return total

    def _simcc_validation_step(self, batch, batch_idx):
        """Validation step for SimCC-1D top-down pose models."""
        from sleap_nn.architectures.simcc_head import (
            compute_simcc_eoks_loss,
            compute_simcc_kl_loss,
            compute_simcc_ohkm_loss,
        )

        X = torch.squeeze(batch["instance_image"], dim=1)
        X = normalize_on_gpu(X)
        crop_hw = tuple(X.shape[-2:])
        n_nodes = int(self.model.simcc_head.num_nodes)
        prompt = self._prompt_from_batch(batch, X)

        val_outputs = (
            self.model(X, prompt=prompt) if prompt is not None else self.model(X)
        )
        nw = self._get_node_weights(batch, n_nodes, X.device)
        val_loss, kl_node, valid_w = compute_simcc_kl_loss(
            val_outputs["SimCCX"],
            val_outputs["SimCCY"],
            batch["instance"],
            crop_hw,
            nw,
            split_ratio=self._simcc_split_ratio,
            sigma_bins=self._simcc_sigma_bins,
            return_per_node=True,
        )
        if self.online_mining is not None and self.online_mining:
            val_loss = val_loss + compute_simcc_ohkm_loss(
                kl_node,
                self._simcc_ohkm_weights(valid_w, batch, n_nodes, crop_hw),
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )

        if "ProbPoseHead" in val_outputs and "probpose_targets" in batch:
            from sleap_nn.architectures.probpose import compute_probpose_loss

            pp_loss, pp_metrics = compute_probpose_loss(
                val_outputs["ProbPoseHead"],
                batch["probpose_targets"],
                batch["probpose_mask"],
                weights=self._probpose_group_weights(batch, X.device),
            )
            self._log_epoch("val/probpose_loss", pp_loss.detach())
            self._log_epoch("val/probpose_in_crop_acc", pp_metrics["in_crop_acc"])
            self._accumulate_probpose_vis("val", pp_metrics)
            self._log_epoch("val/probpose_oob_bce", pp_metrics["oob_bce"])

        if "ProbPoseEOKS" in val_outputs and "instance" in batch:
            eoks_loss, eoks_m = compute_simcc_eoks_loss(
                val_outputs["ProbPoseEOKS"],
                val_outputs["SimCCCoords"],
                batch["instance"],
                nw,
                crop_hw,
            )
            self._log_epoch("val/eoks_loss", eoks_loss.detach())
            self._log_epoch("val/eoks_mae", eoks_m["eoks_mae"])

        if "ChiralityHead" in val_outputs and "instance" in batch:
            from sleap_nn.architectures.probpose import (
                compute_chirality_loss,
                compute_chirality_targets,
            )

            meta_sign = batch.get("chirality_sign", None)
            if meta_sign is not None:
                meta_sign = torch.as_tensor(
                    meta_sign, device=X.device, dtype=torch.float32
                )
            ch_tg, ch_vm, ch_sg = compute_chirality_targets(
                batch["instance"].to(device=X.device),
                nw,
                self._chirality_ant_idx,
                self._chirality_post_idx,
                self._chirality_pairs,
                metadata_sign=meta_sign,
            )
            ch_tg, ch_vm, _, ch_ex = self._chirality_no_swap(batch, ch_tg, ch_vm, ch_sg)
            _, ch_m = compute_chirality_loss(
                val_outputs["ChiralityHead"],
                ch_tg,
                ch_vm,
                pos_weight=getattr(self, "_chirality_pos_weight", 1.0),
                exempt=ch_ex,
            )
            self._log_chirality_metrics("val", ch_m)

        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._log_epoch(
            "val/simcc_px_err",
            self._simcc_px_err(val_outputs["SimCCCoords"], batch["instance"], valid_w),
        )
        self._accumulate_per_file_simcc_val_loss(kl_node, valid_w, batch)

        if self._collect_val_predictions:
            from sleap_nn.architectures.simcc_head import simcc_peak_scale

            # Scored and thresholded as `CenteredInstanceLayer` does.
            scores = val_outputs["SimCCPeakVals"].detach().float()
            scores = (scores * simcc_peak_scale(self._simcc_sigma_bins)).clamp(0.0, 1.0)
            below = scores < self.instance_peaks_inf_layer.peak_threshold
            coords = val_outputs["SimCCCoords"].detach().float()
            coords = coords.masked_fill(below.unsqueeze(-1), float("nan"))
            coords_np = coords.cpu().numpy()
            scores_np = scores.masked_fill(below, 0.0).cpu().numpy()
            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()
                pred_peaks_crop_prep = coords_np[i]
                pred_peaks_crop = pred_peaks_crop_prep / eff
                pred_scores = scores_np[i]

                bbox_prep = batch["instance_bbox"][i].squeeze(0).cpu().numpy()
                bbox_top_left_orig = bbox_prep[0] / eff
                pred_peaks_full = pred_peaks_crop + bbox_top_left_orig

                gt_crop_prep = batch["instance"][i].squeeze(0).cpu().numpy()
                gt_crop_orig = gt_crop_prep / eff
                gt_full_orig = gt_crop_orig + bbox_top_left_orig

                if "crop_window" in batch:
                    pred_peaks_full = _bbox_crop_points_to_frame(
                        pred_peaks_crop_prep, batch, i
                    )
                    gt_full_orig = _bbox_crop_points_to_frame(gt_crop_prep, batch, i)

                crop_id = len(self.val_ground_truth)
                file_key = (
                    {"labels_idx": int(batch["labels_idx"][i])}
                    if "labels_idx" in batch
                    else {}
                )
                self.val_predictions.append(
                    {
                        **file_key,
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "pred_peaks": pred_peaks_full.reshape(1, -1, 2),
                        "pred_scores": pred_scores.reshape(1, -1),
                    }
                )
                self.val_ground_truth.append(
                    {
                        **file_key,
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "gt_instances": gt_full_orig.reshape(1, -1, 2),
                        "num_instances": 1,
                    }
                )

    def training_step(self, batch, batch_idx):
        """Training step."""
        if getattr(self, "_is_simcc", False):
            return self._simcc_training_step(batch, batch_idx)
        coord = self.coord_losses
        if coord is not None and coord.mode == "decoded":
            return self._decoded_step(batch, "train")
        X = torch.squeeze(batch["instance_image"], dim=1)
        y = self._confmap_targets(batch, X)
        X = normalize_on_gpu(X)
        prompt = self._prompt_from_batch(batch, X)

        ch_targets = ch_valid = ch_signed = ch_exempt = None
        need_chirality = (
            getattr(self.model, "chirality_head", None) is not None
            or self._chirality_view_factored
        )
        if need_chirality and "instance" in batch:
            from sleap_nn.architectures.probpose import compute_chirality_targets

            nw_ch = self._get_node_weights(batch, y.shape[1], X.device)
            meta_sign = batch.get("chirality_sign", None)
            if meta_sign is not None:
                meta_sign = torch.as_tensor(
                    meta_sign, device=X.device, dtype=torch.float32
                )
            ch_targets, ch_valid, ch_signed = compute_chirality_targets(
                batch["instance"].to(device=X.device),
                nw_ch,
                self._chirality_ant_idx,
                self._chirality_post_idx,
                self._chirality_pairs,
                metadata_sign=meta_sign,
            )
            # Samples of files exempt from the view-factored swap.
            ch_targets, ch_valid, ch_signed, ch_exempt = self._chirality_no_swap(
                batch, ch_targets, ch_valid, ch_signed
            )

        # Exact algebraic view-factored chirality: permute bilateral GT targets
        # for positive-handedness samples into negative-handedness canonical
        # order while ChiralityHead trains on the original ch_targets.
        train_batch = batch
        if (
            self._chirality_view_factored
            and ch_signed is not None
            and len(self._chirality_flip_idx) == y.shape[1]
        ):
            y, train_batch = self._apply_view_factored_targets(
                y, batch, ch_signed, X.device
            )

        outputs, backbone_outputs = self._forward_train(X, prompt=prompt)
        y_preds = outputs["CenteredInstanceConfmapsHead"]

        dataset_id = None
        res_head = getattr(self, "dataset_residual_head", None)
        if res_head is not None and backbone_outputs is not None:
            raw_did = train_batch.get("dataset_id", train_batch.get("labels_idx", None))
            if raw_did is not None:
                from sleap_nn.architectures.model import _feature_at_stride

                dataset_id = torch.as_tensor(raw_did, device=X.device, dtype=torch.long)
                dec_feat = _feature_at_stride(
                    backbone_outputs,
                    int(self.head_configs.centered_instance.confmaps.output_stride),
                )
                y_preds = y_preds + res_head(dec_feat, dataset_id)
                outputs = dict(outputs)
                outputs["CenteredInstanceConfmapsHead"] = y_preds

        # Per-node weighted MSE (plain nn.MSELoss() without `node_weights`).
        loss = self._compute_masked_confmap_loss(y_preds, y, train_batch)
        self._log_confmap_fg_bg_loss(y_preds, y, stage="train")

        if self.online_mining is not None and self.online_mining:
            loss = loss + self._compute_ohkm(y_preds, y, train_batch)

        # for part-wise loss
        if self.node_names is not None:
            self._accumulate_node_loss((y - y_preds) ** 2, train_batch)

        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )
        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        teacher_cp = None
        if (
            self.distiller is not None
            and self._chirality_view_factored
            and getattr(
                getattr(self.distiller, "teacher", None),
                "chirality_view_factored",
                False,
            )
        ):
            # Keep teacher (eval mode) in negative-handedness canonical order
            # matching the view-factored student during training.
            teacher_cp = "negative"
        total = self._with_distillation(
            loss,
            X,
            outputs,
            backbone_outputs,
            train_batch,
            prompt=prompt,
            chirality_prior=teacher_cp,
        )
        total = self._extra_train_terms(
            total,
            outputs,
            backbone_outputs,
            train_batch,
            X,
            y,
            y_preds,
            dataset_id=dataset_id,
            ch_targets=ch_targets,
            ch_valid=ch_valid,
            ch_exempt=ch_exempt,
        )
        if coord is not None:
            # `loss` / `train/loss` stay the confmap loss; the term is added here.
            total = total + coord.weight * self._coordinate_term(
                y_preds, train_batch, "train"
            )
        return total

    def validation_step(self, batch, batch_idx):
        """Perform validation step."""
        if getattr(self, "_is_simcc", False):
            self._simcc_validation_step(batch, batch_idx)
            return
        coord = self.coord_losses
        if coord is not None and coord.mode == "decoded":
            self._decoded_step(batch, "val")
            return
        X = torch.squeeze(batch["instance_image"], dim=1)
        y = self._confmap_targets(batch, X)
        X = normalize_on_gpu(X)
        prompt = self._prompt_from_batch(batch, X)

        val_outputs = (
            self.model(X, prompt=prompt) if prompt is not None else self.model(X)
        )
        y_preds = val_outputs["CenteredInstanceConfmapsHead"]
        if "ProbPoseHead" in val_outputs:
            self._probpose_terms(val_outputs, batch, X, y_preds, "val")
        if "ImCorrCoords" in val_outputs and "instance" in batch:
            from sleap_nn.training.losses import compute_imcorr_loss

            nw = self._get_node_weights(batch, y_preds.shape[1], y_preds.device)
            _, imcorr_m = compute_imcorr_loss(
                val_outputs["ImCorrCoords"],
                batch["instance"],
                nw,
                tuple(X.shape[-2:]),
            )
            self._log_epoch("val/imcorr_px_err", imcorr_m["imcorr_px_err"])
        if "ChiralityHead" in val_outputs and "instance" in batch:
            from sleap_nn.architectures.probpose import (
                compute_chirality_loss,
                compute_chirality_targets,
            )

            nw = self._get_node_weights(batch, y_preds.shape[1], y_preds.device)
            meta_sign = batch.get("chirality_sign", None)
            if meta_sign is not None:
                meta_sign = torch.as_tensor(
                    meta_sign, device=X.device, dtype=torch.float32
                )
            ch_tg, ch_vm, ch_sg = compute_chirality_targets(
                batch["instance"].to(device=X.device),
                nw,
                self._chirality_ant_idx,
                self._chirality_post_idx,
                self._chirality_pairs,
                metadata_sign=meta_sign,
            )
            ch_tg, ch_vm, _, ch_ex = self._chirality_no_swap(batch, ch_tg, ch_vm, ch_sg)
            _, ch_m = compute_chirality_loss(
                val_outputs["ChiralityHead"],
                ch_tg,
                ch_vm,
                pos_weight=getattr(self, "_chirality_pos_weight", 1.0),
                exempt=ch_ex,
            )
            self._log_chirality_metrics("val", ch_m)
        if coord is not None:
            # Logged only: val/loss stays the confmap loss.
            self._coordinate_term(y_preds, batch, "val")
        # Checkpoint selection (val/loss) uses the masked loss; the plain MSE is
        # logged as val/loss_unmasked for comparison with older runs.
        val_loss = self._compute_masked_confmap_loss(y_preds, y, batch, stage="val")
        self._log_confmap_fg_bg_loss(y_preds, y, stage="val")
        if self.online_mining is not None and self.online_mining:
            val_loss = val_loss + self._compute_ohkm(y_preds, y, batch)
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._log_unmasked_val_loss(y_preds, y, batch)
        self._accumulate_per_file_val_loss(y_preds, y, batch)

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            # SAVE bbox BEFORE inference (it modifies in-place!)
            bbox_prep_saved = batch["instance_bbox"].clone()

            with torch.no_grad():
                inference_output = _outputs_to_fp32(
                    self.instance_peaks_inf_layer(batch)
                )

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions from inference (crop-relative, original scale)
                pred_peaks_crop = (
                    inference_output["pred_instance_peaks"][i].cpu().numpy()
                )
                pred_scores = inference_output["pred_peak_values"][i].cpu().numpy()

                # Compute bbox offset in original space from SAVED prep bbox
                # bbox has shape (n_samples=1, 4, 2) where 4 corners
                bbox_prep = bbox_prep_saved[i].squeeze(0).cpu().numpy()  # (4, 2)
                bbox_top_left_orig = (
                    bbox_prep[0] / eff
                )  # Top-left corner in original space

                # Full image coordinates (original space)
                pred_peaks_full = pred_peaks_crop + bbox_top_left_orig

                # GT transform: crop-relative preprocessed -> full image original
                gt_crop_prep = (
                    batch["instance"][i].squeeze(0).cpu().numpy()
                )  # (n_nodes, 2)
                gt_crop_orig = gt_crop_prep / eff
                gt_full_orig = gt_crop_orig + bbox_top_left_orig

                if "crop_window" in batch:
                    # Box-scaled crop: undo the input scale and the crop's own
                    # window/scale (exact on un-augmented val samples), so both
                    # land in original-frame pixels.
                    pred_peaks_full = _bbox_crop_points_to_frame(
                        pred_peaks_crop * eff, batch, i
                    )
                    gt_full_orig = _bbox_crop_points_to_frame(gt_crop_prep, batch, i)

                # One entry per crop: `crop_id` pairs this prediction with its
                # own GT instance (a frame holds several crops, each in its own
                # crop coordinates, so they must not be pooled by frame).
                crop_id = len(self.val_ground_truth)
                # Multi-file validation keys entries by (labels_idx, video_idx,
                # frame_idx): `video_idx` indexes that file's own videos.
                file_key = (
                    {"labels_idx": int(batch["labels_idx"][i])}
                    if "labels_idx" in batch
                    else {}
                )
                self.val_predictions.append(
                    {
                        **file_key,
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "pred_peaks": pred_peaks_full.reshape(
                            1, -1, 2
                        ),  # (1, n_nodes, 2)
                        "pred_scores": pred_scores.reshape(1, -1),  # (1, n_nodes)
                    }
                )
                self.val_ground_truth.append(
                    {
                        **file_key,
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "gt_instances": gt_full_orig.reshape(
                            1, -1, 2
                        ),  # (1, n_nodes, 2)
                        "num_instances": 1,
                    }
                )


class CentroidLightningModule(LightningModel):
    """Lightning Module for Centroid Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps
    and forward pass specific to centroid model. Centroid models detect the center points
    of animals in the image, which are then used by Top-Down models for keypoint prediction.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
        centroid_focal_loss_alpha: Optional[float] = 0.0,
        centroid_focal_loss_beta: Optional[float] = 4.0,
        centroid_focal_loss_pos_threshold: Optional[float] = 0.5,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        # Centroid-only knobs, not threaded through the base `LightningModel`
        # since no other model type implements this loss -- see
        # `CentroidConfMapsConfig.focal_loss_alpha`.
        self.centroid_focal_loss_alpha = centroid_focal_loss_alpha
        self.centroid_focal_loss_beta = centroid_focal_loss_beta
        self.centroid_focal_loss_pos_threshold = centroid_focal_loss_pos_threshold

        # RetinaNet/CenterNet "prior probability" bias init (Lin et al. 2017,
        # Focal Loss for Dense Object Detection, sec 4.1). Without this, a
        # freshly-initialized sigmoid head starts at ~0.5 everywhere; with a
        # focal loss and a target that's >99% background pixels, that start
        # point gives weak, roughly-symmetric gradients that can leave
        # training stuck near its initial value for many epochs. Biasing the
        # pre-sigmoid logit so the head starts near a low constant
        # probability (matching the true class balance) gives the loss a much
        # stronger initial gradient toward learning the sparse foreground.
        if self.centroid_focal_loss_alpha != 0.0:
            prior_prob = 0.01
            bias_value = -math.log((1.0 - prior_prob) / prior_prob)
            for head, head_layer in zip(self.model.heads, self.model.head_layers):
                if head.name == "CentroidConfmapsHead":
                    nn.init.constant_(
                        getattr(head_layer, head.name)[0].bias, bias_value
                    )

        self.centroid_inf_layer = CentroidCrop(
            torch_model=self.forward,
            peak_threshold=0.2,
            return_confmaps=True,
            output_stride=self.head_configs.centroid.confmaps.output_stride,
            input_scale=1.0,
        )
        self.node_names = ["centroid"]

    def get_visualization_data(self, sample) -> VisualizationData:
        """Extract visualization data from a sample."""
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)
        gt_centroids = ex["centroids"].cpu().numpy()
        output = _outputs_to_fp32(self.centroid_inf_layer(ex))

        peaks = output["centroids"][0].cpu().numpy()
        centroid_vals = output["centroid_vals"][0].cpu().numpy()
        img = output["image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        confmaps = output["pred_centroid_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=centroid_vals,
            gt_instances=gt_centroids,
            node_names=self.node_names,
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=False,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        return self.model(img)["CentroidConfmapsHead"]

    def _compute_loss(
        self, y_preds: torch.Tensor, y: torch.Tensor, batch: Dict, stage: str = "train"
    ) -> torch.Tensor:
        """Negative-weighted MSE, or a focal loss in place of MSE.

        When ``centroid_focal_loss_alpha == 0`` this is exactly
        :meth:`_compute_negative_weighted_loss` (plain MSE, optionally
        negative-frame-weighted on train). When nonzero, replaces the base
        per-pixel MSE with
        :func:`sleap_nn.training.losses.compute_centroid_focal_loss` before
        applying the same negative-frame weighting on top -- see
        `CentroidConfMapsConfig.focal_loss_alpha`. Requires the head's output to
        be a calibrated ``(0, 1)`` probability (see
        ``CentroidConfmapsHead.use_sigmoid_activation``). ``val``/eval always
        uses plain unweighted MSE (matching
        ``_compute_negative_weighted_loss``'s own val-stage behavior), so
        ``ModelCheckpoint``/``EarlyStopping`` stay comparable across every
        experiment in this family.

        With a list of anchor nodes (experimental), the batch carries
        ``node_weights`` of shape ``(B, 1, 1)``: frames with an instance that has
        no labeled anchor weigh 0, and both losses are averaged over the frames
        that weigh 1. Without them the losses are exactly as described above.
        """
        focal_alpha = self.centroid_focal_loss_alpha
        if focal_alpha == 0.0:
            return self._compute_masked_confmap_loss(y_preds, y, batch, stage=stage)

        if stage != "train":
            if batch.get("node_weights", None) is not None:
                return self._compute_masked_confmap_loss(y_preds, y, batch, stage=stage)
            return nn.MSELoss()(y_preds, y)

        per_sample = compute_centroid_focal_loss(
            y_preds,
            y,
            alpha=focal_alpha,
            beta=self.centroid_focal_loss_beta,
            pos_threshold=self.centroid_focal_loss_pos_threshold,
            reduction="none",
        ).mean(dim=list(range(1, y_preds.ndim)))

        frame_w = self._get_node_weights(batch, 1, y_preds.device)
        is_negative = batch.get("is_negative", None)
        if frame_w is not None:
            frame_w = frame_w[:, 0]
            if is_negative is not None and self.negative_loss_weight != 1.0:
                per_sample = per_sample * torch.where(
                    is_negative.to(y_preds.device),
                    torch.tensor(self.negative_loss_weight, device=y_preds.device),
                    torch.tensor(1.0, device=y_preds.device),
                )
            return (per_sample * frame_w).sum() / frame_w.sum().clamp(min=1e-8)

        if is_negative is None or self.negative_loss_weight == 1.0:
            return per_sample.mean()

        is_neg = is_negative.to(y_preds.device)
        weights = torch.where(
            is_neg,
            torch.tensor(self.negative_loss_weight, device=y_preds.device),
            torch.tensor(1.0, device=y_preds.device),
        )
        return (per_sample * weights).mean()

    def training_step(self, batch, batch_idx):
        """Training step."""
        X, y = (
            torch.squeeze(batch["image"], dim=1),
            torch.squeeze(batch["centroids_confidence_maps"], dim=1),
        )
        X = normalize_on_gpu(X)

        y_preds = self.model(X)["CentroidConfmapsHead"]
        loss = self._compute_loss(y_preds, y, batch, stage="train")
        self._log_negative_split_metrics(
            [("confmaps", y_preds, y, 1.0)], batch, stage="train"
        )
        self._log_confmap_fg_bg_loss(y_preds, y, stage="train")
        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )

        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        X, y = (
            torch.squeeze(batch["image"], dim=1),
            torch.squeeze(batch["centroids_confidence_maps"], dim=1),
        )
        X = normalize_on_gpu(X)

        y_preds = self.model(X)["CentroidConfmapsHead"]
        val_loss = self._compute_loss(y_preds, y, batch, stage="val")
        self._log_negative_split_metrics(
            [("confmaps", y_preds, y, 1.0)], batch, stage="val"
        )
        self._log_confmap_fg_bg_loss(y_preds, y, stage="val")
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            # Save GT centroids before inference (inference overwrites batch["centroids"])
            batch["gt_centroids"] = batch["centroids"].clone()

            with torch.no_grad():
                inference_output = _outputs_to_fp32(self.centroid_inf_layer(batch))

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions are in original image space (inference divides by eff_scale)
                # centroids shape: (batch, 1, max_instances, 2) - squeeze to (max_instances, 2)
                pred_centroids = (
                    inference_output["centroids"][i].squeeze(0).cpu().numpy()
                )
                pred_vals = inference_output["centroid_vals"][i].cpu().numpy()

                # Transform GT centroids from preprocessed to original image space
                # Use "gt_centroids" since inference overwrites "centroids" with predictions
                gt_centroids_prep = (
                    batch["gt_centroids"][i].cpu().numpy()
                )  # (n_samples=1, max_inst, 2)
                gt_centroids_orig = gt_centroids_prep.squeeze(0) / eff  # (max_inst, 2)
                num_inst = batch["num_instances"][i].item()

                # Filter to valid instances (non-NaN)
                valid_pred_mask = ~np.isnan(pred_centroids).any(axis=1)
                pred_centroids = pred_centroids[valid_pred_mask]
                pred_vals = pred_vals[valid_pred_mask]

                gt_centroids_valid = gt_centroids_orig[:num_inst]

                self.val_predictions.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "pred_peaks": pred_centroids.reshape(
                            -1, 1, 2
                        ),  # (n_inst, 1, 2)
                        "pred_scores": pred_vals.reshape(-1, 1),  # (n_inst, 1)
                    }
                )
                self.val_ground_truth.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "gt_instances": gt_centroids_valid.reshape(
                            -1, 1, 2
                        ),  # (n_inst, 1, 2)
                        "num_instances": num_inst,
                    }
                )


class BottomUpLightningModule(LightningModel):
    """Lightning Module for BottomUp Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps
    and forward pass specific to BottomUp model. Bottom-Up models predict all keypoints
    simultaneously and use Part Affinity Fields (PAFs) to group keypoints into individual animals.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )

        paf_scorer = PAFScorer(
            part_names=self.head_configs.bottomup.confmaps.part_names,
            edges=self.head_configs.bottomup.pafs.edges,
            pafs_stride=self.head_configs.bottomup.pafs.output_stride,
        )
        self.bottomup_inf_layer = BottomUpInferenceModel(
            torch_model=self.forward,
            paf_scorer=paf_scorer,
            peak_threshold=0.1,  # Lower threshold for epoch-end eval during training
            input_scale=1.0,
            return_confmaps=True,
            return_pafs=True,
            cms_output_stride=self.head_configs.bottomup.confmaps.output_stride,
            pafs_output_stride=self.head_configs.bottomup.pafs.output_stride,
            max_peaks_per_node=100,  # Prevents combinatorial explosion in early training
        )
        self.node_names = list(self.head_configs.bottomup.confmaps.part_names)

    def get_visualization_data(
        self, sample, include_pafs: bool = False
    ) -> VisualizationData:
        """Extract visualization data from a sample."""
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)
        output = _outputs_to_fp32(self.bottomup_inf_layer(ex))[0]

        peaks = output["pred_instance_peaks"][0].cpu().numpy()
        peak_values = output["pred_peak_values"][0].cpu().numpy()
        img = output["image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_instances = ex["instances"][0].cpu().numpy()
        confmaps = output["pred_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        pred_pafs = None
        if include_pafs:
            pafs = output["pred_part_affinity_fields"].cpu().numpy()[0]
            pred_pafs = pafs  # (h, w, 2*edges)

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=peak_values,
            gt_instances=gt_instances,
            node_names=self.node_names,
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=False,
            pred_pafs=pred_pafs,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plt.xlim(plt.xlim())
        plt.ylim(plt.ylim())
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def visualize_pafs_example(self, sample):
        """Visualize PAF predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample, include_pafs=True)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)

        pafs = data.pred_pafs
        pafs = pafs.reshape((pafs.shape[0], pafs.shape[1], -1, 2))
        pafs_mag = np.sqrt(pafs[..., 0] ** 2 + pafs[..., 1] ** 2)
        plot_confmaps(pafs_mag, output_scale=pafs_mag.shape[0] / data.image.shape[0])
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        output = self.model(img)
        return {
            "MultiInstanceConfmapsHead": output["MultiInstanceConfmapsHead"],
            "PartAffinityFieldsHead": output["PartAffinityFieldsHead"],
        }

    def training_step(self, batch, batch_idx):
        """Training step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_paf = batch["part_affinity_fields"]
        X = normalize_on_gpu(X)
        preds = self.model(X)
        pafs = preds["PartAffinityFieldsHead"]
        confmaps = preds["MultiInstanceConfmapsHead"]

        # Per-node weighted confmap MSE; PAF edges weighted by the product of
        # their endpoints' weights (`edge_weights`). Plain losses without them.
        confmap_loss = self._compute_masked_confmap_loss(confmaps, y_confmap, batch)
        pafs_loss = self._compute_masked_confmap_loss(
            pafs, y_paf, batch, weights_key="edge_weights"
        )
        self._log_negative_split_metrics(
            [
                ("confmaps", confmaps, y_confmap, self.loss_weights[0]),
                ("paf", pafs, y_paf, self.loss_weights[1]),
            ],
            batch,
            stage="train",
        )

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = self._compute_ohkm(confmaps, y_confmap, batch)
            pafs_ohkm_loss = self._compute_paf_ohkm(pafs, y_paf, batch)
            confmap_loss += confmap_ohkm_loss
            pafs_loss += pafs_ohkm_loss

        losses = {
            "MultiInstanceConfmapsHead": confmap_loss,
            "PartAffinityFieldsHead": pafs_loss,
        }
        loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])
        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )

        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        self.log(
            "train/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/paf_loss",
            pafs_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_paf = batch["part_affinity_fields"]
        X = normalize_on_gpu(X)

        preds = self.model(X)
        pafs = preds["PartAffinityFieldsHead"]
        confmaps = preds["MultiInstanceConfmapsHead"]

        confmap_loss = self._compute_masked_confmap_loss(
            confmaps, y_confmap, batch, stage="val"
        )
        pafs_loss = self._compute_masked_confmap_loss(
            pafs, y_paf, batch, stage="val", weights_key="edge_weights"
        )
        self._log_negative_split_metrics(
            [
                ("confmaps", confmaps, y_confmap, self.loss_weights[0]),
                ("paf", pafs, y_paf, self.loss_weights[1]),
            ],
            batch,
            stage="val",
        )

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = self._compute_ohkm(confmaps, y_confmap, batch)
            pafs_ohkm_loss = self._compute_paf_ohkm(pafs, y_paf, batch)
            confmap_loss += confmap_ohkm_loss
            pafs_loss += pafs_ohkm_loss

        losses = {
            "MultiInstanceConfmapsHead": confmap_loss,
            "PartAffinityFieldsHead": pafs_loss,
        }

        val_loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/paf_loss",
            pafs_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            with torch.no_grad():
                # Note: Do NOT squeeze the image here - the forward() method expects
                # (batch, n_samples, C, H, W) and handles the n_samples squeeze internally
                inference_output = _outputs_to_fp32(self.bottomup_inf_layer(batch))
                if isinstance(inference_output, list):
                    inference_output = inference_output[0]

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions are already in original space (variable number of instances)
                pred_peaks = inference_output["pred_instance_peaks"][i]
                pred_scores = inference_output["pred_peak_values"][i]
                if torch.is_tensor(pred_peaks):
                    pred_peaks = pred_peaks.cpu().numpy()
                if torch.is_tensor(pred_scores):
                    pred_scores = pred_scores.cpu().numpy()

                # Transform GT to original space
                # Note: instances have shape (1, max_inst, n_nodes, 2) - squeeze n_samples dim
                gt_prep = batch["instances"][i].cpu().numpy()
                if gt_prep.ndim == 4:
                    gt_prep = gt_prep.squeeze(0)  # (max_inst, n_nodes, 2)
                gt_orig = gt_prep / eff
                num_inst = batch["num_instances"][i].item()
                gt_orig = gt_orig[:num_inst]  # Only valid instances

                self.val_predictions.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "pred_peaks": pred_peaks,  # Original space, variable instances
                        "pred_scores": pred_scores,
                    }
                )
                self.val_ground_truth.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "gt_instances": gt_orig,  # Original space
                        "num_instances": num_inst,
                    }
                )


class BottomUpMultiClassLightningModule(LightningModel):
    """Lightning Module for BottomUp ID Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps
    and forward pass specific to BottomUp ID model. Multi-Class Bottom-Up models predict
    all keypoints simultaneously and classify instances using class maps to identify
    individual animals across frames.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        self.bottomup_inf_layer = BottomUpMultiClassInferenceModel(
            torch_model=self.forward,
            peak_threshold=0.2,
            input_scale=1.0,
            return_confmaps=True,
            return_class_maps=True,
            cms_output_stride=self.head_configs.multi_class_bottomup.confmaps.output_stride,
            class_maps_output_stride=self.head_configs.multi_class_bottomup.class_maps.output_stride,
        )
        self.node_names = list(
            self.head_configs.multi_class_bottomup.confmaps.part_names
        )

    def get_visualization_data(
        self, sample, include_class_maps: bool = False
    ) -> VisualizationData:
        """Extract visualization data from a sample."""
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)
        output = _outputs_to_fp32(self.bottomup_inf_layer(ex))[0]

        peaks = output["pred_instance_peaks"][0].cpu().numpy()
        peak_values = output["pred_peak_values"][0].cpu().numpy()
        img = output["image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_instances = ex["instances"][0].cpu().numpy()
        confmaps = output["pred_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        pred_class_maps = None
        if include_class_maps:
            pred_class_maps = (
                output["pred_class_maps"].cpu().numpy()[0].transpose(1, 2, 0)
            )

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=peak_values,
            gt_instances=gt_instances,
            node_names=self.node_names,
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=False,
            pred_class_maps=pred_class_maps,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plt.xlim(plt.xlim())
        plt.ylim(plt.ylim())
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def visualize_class_maps_example(self, sample):
        """Visualize class map predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample, include_class_maps=True)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(
            data.pred_class_maps,
            output_scale=data.pred_class_maps.shape[0] / data.image.shape[0],
        )
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        output = self.model(img)
        return {
            "MultiInstanceConfmapsHead": output["MultiInstanceConfmapsHead"],
            "ClassMapsHead": output["ClassMapsHead"],
        }

    def training_step(self, batch, batch_idx):
        """Training step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_classmap = torch.squeeze(batch["class_maps"], dim=1)
        X = normalize_on_gpu(X)
        preds = self.model(X)
        classmaps = preds["ClassMapsHead"]
        confmaps = preds["MultiInstanceConfmapsHead"]

        confmap_loss = self._compute_negative_weighted_loss(confmaps, y_confmap, batch)
        classmaps_loss = self._compute_negative_weighted_loss(
            classmaps, y_classmap, batch
        )
        self._log_negative_split_metrics(
            [
                ("confmaps", confmaps, y_confmap, self.loss_weights[0]),
                ("classmap", classmaps, y_classmap, self.loss_weights[1]),
            ],
            batch,
            stage="train",
        )

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = compute_ohkm_loss(
                y_gt=y_confmap,
                y_pr=confmaps,
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )
            confmap_loss += confmap_ohkm_loss

        losses = {
            "MultiInstanceConfmapsHead": confmap_loss,
            "ClassMapsHead": classmaps_loss,
        }
        loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])
        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )

        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        self.log(
            "train/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/classmap_loss",
            classmaps_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Compute classification accuracy at GT keypoint locations
        with torch.no_grad():
            # Get output stride for class maps
            cms_stride = self.head_configs.multi_class_bottomup.class_maps.output_stride

            # Get GT instances and sample class maps at those locations
            instances = batch["instances"]  # (batch, n_samples, max_inst, n_nodes, 2)
            if instances.dim() == 5:
                instances = instances.squeeze(1)  # (batch, max_inst, n_nodes, 2)
            num_instances = batch["num_instances"]  # (batch,)

            correct = 0
            total = 0
            for b in range(instances.shape[0]):
                n_inst = num_instances[b].item()
                for inst_idx in range(n_inst):
                    for node_idx in range(instances.shape[2]):
                        # Get keypoint location (in input image space)
                        kp = instances[b, inst_idx, node_idx]  # (2,) = (x, y)
                        if torch.isnan(kp).any():
                            continue

                        # Convert to class map space
                        x_cm = (
                            (kp[0] / cms_stride)
                            .long()
                            .clamp(0, classmaps.shape[-1] - 1)
                        )
                        y_cm = (
                            (kp[1] / cms_stride)
                            .long()
                            .clamp(0, classmaps.shape[-2] - 1)
                        )

                        # Sample predicted and GT class at this location
                        pred_class = classmaps[b, :, y_cm, x_cm].argmax()
                        gt_class = y_classmap[b, :, y_cm, x_cm].argmax()

                        if pred_class == gt_class:
                            correct += 1
                        total += 1

            if total > 0:
                class_accuracy = torch.tensor(correct / total, device=X.device)
                self.log(
                    "train/class_accuracy",
                    class_accuracy,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )

        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_classmap = torch.squeeze(batch["class_maps"], dim=1)
        X = normalize_on_gpu(X)

        preds = self.model(X)
        classmaps = preds["ClassMapsHead"]
        confmaps = preds["MultiInstanceConfmapsHead"]

        confmap_loss = self._compute_negative_weighted_loss(
            confmaps, y_confmap, batch, stage="val"
        )
        classmaps_loss = self._compute_negative_weighted_loss(
            classmaps, y_classmap, batch, stage="val"
        )
        self._log_negative_split_metrics(
            [
                ("confmaps", confmaps, y_confmap, self.loss_weights[0]),
                ("classmap", classmaps, y_classmap, self.loss_weights[1]),
            ],
            batch,
            stage="val",
        )

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = compute_ohkm_loss(
                y_gt=y_confmap,
                y_pr=confmaps,
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )
            confmap_loss += confmap_ohkm_loss

        losses = {
            "MultiInstanceConfmapsHead": confmap_loss,
            "ClassMapsHead": classmaps_loss,
        }

        val_loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/classmap_loss",
            classmaps_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Compute classification accuracy at GT keypoint locations
        with torch.no_grad():
            # Get output stride for class maps
            cms_stride = self.head_configs.multi_class_bottomup.class_maps.output_stride

            # Get GT instances and sample class maps at those locations
            instances = batch["instances"]  # (batch, n_samples, max_inst, n_nodes, 2)
            if instances.dim() == 5:
                instances = instances.squeeze(1)  # (batch, max_inst, n_nodes, 2)
            num_instances = batch["num_instances"]  # (batch,)

            correct = 0
            total = 0
            for b in range(instances.shape[0]):
                n_inst = num_instances[b].item()
                for inst_idx in range(n_inst):
                    for node_idx in range(instances.shape[2]):
                        # Get keypoint location (in input image space)
                        kp = instances[b, inst_idx, node_idx]  # (2,) = (x, y)
                        if torch.isnan(kp).any():
                            continue

                        # Convert to class map space
                        x_cm = (
                            (kp[0] / cms_stride)
                            .long()
                            .clamp(0, classmaps.shape[-1] - 1)
                        )
                        y_cm = (
                            (kp[1] / cms_stride)
                            .long()
                            .clamp(0, classmaps.shape[-2] - 1)
                        )

                        # Sample predicted and GT class at this location
                        pred_class = classmaps[b, :, y_cm, x_cm].argmax()
                        gt_class = y_classmap[b, :, y_cm, x_cm].argmax()

                        if pred_class == gt_class:
                            correct += 1
                        total += 1

            if total > 0:
                class_accuracy = torch.tensor(correct / total, device=X.device)
                self.log(
                    "val/class_accuracy",
                    class_accuracy,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            with torch.no_grad():
                # Note: Do NOT squeeze the image here - the forward() method expects
                # (batch, n_samples, C, H, W) and handles the n_samples squeeze internally
                inference_output = _outputs_to_fp32(self.bottomup_inf_layer(batch))
                if isinstance(inference_output, list):
                    inference_output = inference_output[0]

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions are already in original space (variable number of instances)
                pred_peaks = inference_output["pred_instance_peaks"][i]
                pred_scores = inference_output["pred_peak_values"][i]
                if torch.is_tensor(pred_peaks):
                    pred_peaks = pred_peaks.cpu().numpy()
                if torch.is_tensor(pred_scores):
                    pred_scores = pred_scores.cpu().numpy()

                # Transform GT to original space
                # Note: instances have shape (1, max_inst, n_nodes, 2) - squeeze n_samples dim
                gt_prep = batch["instances"][i].cpu().numpy()
                if gt_prep.ndim == 4:
                    gt_prep = gt_prep.squeeze(0)  # (max_inst, n_nodes, 2)
                gt_orig = gt_prep / eff
                num_inst = batch["num_instances"][i].item()
                gt_orig = gt_orig[:num_inst]  # Only valid instances

                self.val_predictions.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "pred_peaks": pred_peaks,  # Original space, variable instances
                        "pred_scores": pred_scores,
                    }
                )
                self.val_ground_truth.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "gt_instances": gt_orig,  # Original space
                        "num_instances": num_inst,
                    }
                )


class TopDownCenteredInstanceMultiClassLightningModule(LightningModel):
    """Lightning Module for TopDownCenteredInstance ID Model.

    This is a subclass of the `LightningModel` to configure the training/ validation steps
    and forward pass specific to TopDown Centered instance model. Multi-Class Top-Down models
    use a two-stage approach: first detecting centroids, then predicting keypoints and
    classifying instances using supervised learning with ground truth track IDs.

    Args:
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.
        backbone_type: Backbone model. One of `unet`, `convnext` and `swint`.
        backbone_config: Backbone configuration. Can be:
            - String: One of the preset backbone types:
                - UNet variants: ["unet", "unet_medium_rf", "unet_large_rf"]
                - ConvNeXt variants: ["convnext", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]
                - SwinT variants: ["swint", "swint_tiny", "swint_small", "swint_base"]
            - Dictionary: Custom configuration with structure:
                {
                    "unet": {UNetConfig parameters},
                    "convnext": {ConvNextConfig parameters},
                    "swint": {SwinTConfig parameters}
                }
                Only one backbone type should be specified in the dictionary.
            - DictConfig: OmegaConf DictConfig object containing backbone configuration.
        head_configs: Head configuration dictionary containing model-specific parameters.
            For Single Instance: confmaps with part_names, sigma, output_stride.
            For Centroid: confmaps with anchor_part, sigma, output_stride.
            For Centered Instance: confmaps with part_names, anchor_part, sigma, output_stride.
            For Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; pafs with edges, sigma, output_stride, loss_weight.
            For Multi-Class Bottom-Up: confmaps with part_names, sigma, output_stride, loss_weight; class_maps with classes, sigma, output_stride, loss_weight.
            For Multi-Class Top-Down: confmaps with part_names, anchor_part, sigma, output_stride, loss_weight; class_vectors with classes, num_fc_layers, num_fc_units, global_pool, output_stride, loss_weight.
        pretrained_backbone_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for backbone initialization. If None, random initialization is used.
        pretrained_head_weights: Path to checkpoint `.ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file for head layers initialization. If None, random initialization is used.
        init_weights: Model weights initialization method. "default" uses kaiming uniform initialization, "xavier" uses Xavier initialization.
        lr_scheduler: Learning rate scheduler configuration. Can be string ("step_lr", "reduce_lr_on_plateau") or dictionary with scheduler-specific parameters.
        online_mining: If True, online hard keypoint mining (OHKM) is enabled. Loss is computed per keypoint and sorted from lowest (easy) to highest (hard).
        hard_to_easy_ratio: Minimum ratio of individual keypoint loss to lowest keypoint loss to be considered "hard". Default: 2.0.
        min_hard_keypoints: Minimum number of keypoints considered as "hard", even if below hard_to_easy_ratio. Default: 2.
        max_hard_keypoints: Maximum number of hard keypoints to apply scaling to. If None, no limit is applied.
        loss_scale: Factor to scale hard keypoint losses by. Default: 5.0.
        optimizer: Optimizer name. One of ["Adam", "AdamW"].
        learning_rate: Learning rate for the optimizer. Default: 1e-3.
        amsgrad: Enable AMSGrad with the optimizer. Default: False.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        self.instance_peaks_inf_layer = TopDownMultiClassFindInstancePeaks(
            torch_model=self.forward,
            peak_threshold=0.2,
            return_confmaps=True,
            output_stride=self.head_configs.multi_class_topdown.confmaps.output_stride,
        )

        self.node_names = self.head_configs.multi_class_topdown.confmaps.part_names

    def get_visualization_data(self, sample) -> VisualizationData:
        """Extract visualization data from a sample."""
        ex = sample.copy()
        ex["eff_scale"] = torch.tensor([1.0])
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["instance_image"] = ex["instance_image"].unsqueeze(dim=0)
        output = _outputs_to_fp32(self.instance_peaks_inf_layer(ex))

        peaks = output["pred_instance_peaks"].cpu().numpy()
        peak_values = output["pred_peak_values"].cpu().numpy()
        img = output["instance_image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_instances = ex["instance"].cpu().numpy()
        confmaps = output["pred_confmaps"][0].cpu().numpy().transpose(1, 2, 0)

        return VisualizationData(
            image=img,
            pred_confmaps=confmaps,
            pred_peaks=peaks,
            pred_peak_values=peak_values,
            gt_instances=gt_instances,
            node_names=list(self.node_names) if self.node_names else [],
            output_scale=confmaps.shape[0] / img.shape[0],
            is_paired=True,
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        output = self.model(img)
        return {
            "CenteredInstanceConfmapsHead": output["CenteredInstanceConfmapsHead"],
            "ClassVectorsHead": output["ClassVectorsHead"],
        }

    def training_step(self, batch, batch_idx):
        """Training step."""
        X = torch.squeeze(batch["instance_image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_classvector = batch["class_vectors"]
        X = normalize_on_gpu(X)
        preds, backbone_outputs = self._forward_train(X)
        classvector = preds["ClassVectorsHead"]
        confmaps = preds["CenteredInstanceConfmapsHead"]

        confmap_loss = nn.MSELoss()(confmaps, y_confmap)
        classvector_loss = nn.CrossEntropyLoss()(classvector, y_classvector)

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = compute_ohkm_loss(
                y_gt=y_confmap,
                y_pr=confmaps,
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )
            confmap_loss += confmap_ohkm_loss

        losses = {
            "CenteredInstanceConfmapsHead": confmap_loss,
            "ClassVectorsHead": classvector_loss,
        }
        loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])

        # for part-wise loss
        if self.node_names is not None:
            self._accumulate_node_loss((y_confmap - confmaps) ** 2, batch)

        # Log step-level loss (every batch, uses global_step x-axis)
        self.log(
            "loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )
        # Accumulate for epoch-averaged loss (logged in on_train_epoch_end)
        self._accumulate_loss(loss)
        self.log(
            "train/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/classvector_loss",
            classvector_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Compute classification accuracy
        with torch.no_grad():
            pred_classes = torch.argmax(classvector, dim=1)
            gt_classes = torch.argmax(y_classvector, dim=1)
            class_accuracy = (pred_classes == gt_classes).float().mean()
        self.log(
            "train/class_accuracy",
            class_accuracy,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return self._with_distillation(loss, X, preds, backbone_outputs, batch)

    def validation_step(self, batch, batch_idx):
        """Perform validation step."""
        X = torch.squeeze(batch["instance_image"], dim=1)
        y_confmap = torch.squeeze(batch["confidence_maps"], dim=1)
        y_classvector = batch["class_vectors"]
        X = normalize_on_gpu(X)
        preds = self.model(X)
        classvector = preds["ClassVectorsHead"]
        confmaps = preds["CenteredInstanceConfmapsHead"]

        confmap_loss = nn.MSELoss()(confmaps, y_confmap)
        classvector_loss = nn.CrossEntropyLoss()(classvector, y_classvector)

        if self.online_mining is not None and self.online_mining:
            confmap_ohkm_loss = compute_ohkm_loss(
                y_gt=y_confmap,
                y_pr=confmaps,
                hard_to_easy_ratio=self.hard_to_easy_ratio,
                min_hard_keypoints=self.min_hard_keypoints,
                max_hard_keypoints=self.max_hard_keypoints,
                loss_scale=self.loss_scale,
            )
            confmap_loss += confmap_ohkm_loss

        losses = {
            "CenteredInstanceConfmapsHead": confmap_loss,
            "ClassVectorsHead": classvector_loss,
        }
        val_loss = sum([s * losses[t] for s, t in zip(self.loss_weights, losses)])
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/confmaps_loss",
            confmap_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val/classvector_loss",
            classvector_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Compute classification accuracy
        with torch.no_grad():
            pred_classes = torch.argmax(classvector, dim=1)
            gt_classes = torch.argmax(y_classvector, dim=1)
            class_accuracy = (pred_classes == gt_classes).float().mean()
        self.log(
            "val/class_accuracy",
            class_accuracy,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Collect predictions for epoch-end evaluation if enabled
        if self._collect_val_predictions:
            # SAVE bbox BEFORE inference (it modifies in-place!)
            bbox_prep_saved = batch["instance_bbox"].clone()

            with torch.no_grad():
                inference_output = _outputs_to_fp32(
                    self.instance_peaks_inf_layer(batch)
                )

            batch_size = len(batch["frame_idx"])
            for i in range(batch_size):
                eff = batch["eff_scale"][i].cpu().numpy()

                # Predictions from inference (crop-relative, original scale)
                pred_peaks_crop = (
                    inference_output["pred_instance_peaks"][i].cpu().numpy()
                )
                pred_scores = inference_output["pred_peak_values"][i].cpu().numpy()

                # Compute bbox offset in original space from SAVED prep bbox
                # bbox has shape (n_samples=1, 4, 2) where 4 corners
                bbox_prep = bbox_prep_saved[i].squeeze(0).cpu().numpy()  # (4, 2)
                bbox_top_left_orig = (
                    bbox_prep[0] / eff
                )  # Top-left corner in original space

                # Full image coordinates (original space)
                pred_peaks_full = pred_peaks_crop + bbox_top_left_orig

                # GT transform: crop-relative preprocessed -> full image original
                gt_crop_prep = (
                    batch["instance"][i].squeeze(0).cpu().numpy()
                )  # (n_nodes, 2)
                gt_crop_orig = gt_crop_prep / eff
                gt_full_orig = gt_crop_orig + bbox_top_left_orig

                if "crop_window" in batch:
                    # Box-scaled crop: undo the input scale and the crop's own
                    # window/scale (exact on un-augmented val samples), so both
                    # land in original-frame pixels.
                    pred_peaks_full = _bbox_crop_points_to_frame(
                        pred_peaks_crop * eff, batch, i
                    )
                    gt_full_orig = _bbox_crop_points_to_frame(gt_crop_prep, batch, i)

                # One entry per crop: `crop_id` pairs this prediction with its
                # own GT instance (a frame holds several crops, each in its own
                # crop coordinates, so they must not be pooled by frame).
                crop_id = len(self.val_ground_truth)
                self.val_predictions.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "pred_peaks": pred_peaks_full.reshape(
                            1, -1, 2
                        ),  # (1, n_nodes, 2)
                        "pred_scores": pred_scores.reshape(1, -1),  # (1, n_nodes)
                    }
                )
                self.val_ground_truth.append(
                    {
                        "video_idx": batch["video_idx"][i].item(),
                        "frame_idx": batch["frame_idx"][i].item(),
                        "crop_id": crop_id,
                        "gt_instances": gt_full_orig.reshape(
                            1, -1, 2
                        ),  # (1, n_nodes, 2)
                        "num_instances": 1,
                    }
                )


def validate_embedding_identity(
    objective,
    identity,
    has_identities: bool = False,
    batch_groups: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
):
    """Enforce the identity-equality gates for the embedding objective.

    Each positive/negative source silently asserts "same / different animal"; a wrong
    assertion trains the appearance model on label noise (pulling two *different*
    animals together, or pushing the *same* animal apart). The ``data_config.identity``
    block DECLARES the data's semantics so the objective can be validated against it:

    - pos ``aug_view``: two views = same id (same crop) -> no assumption.
    - pos ``tracklet``: same ``(video, track)`` = same animal -> **warn** if
      ``identity.tracks_are_proofread`` is False (tracker swaps poison training).
    - pos ``global_id``: same GLOBAL identity = same animal. Grounded by a real
      ``sio.Identity`` when the data carries one (``has_identities``); otherwise falls
      back to the track name, so it **errors** when the data has no identities AND
      ``identity.track_names_are_global`` is False (names must be globally consistent).
    - neg ``same_frame``: two detections / frame = different animals -> **warn** if
      ``identity.detections_deduplicated`` is False (a double / over-segmented
      detection becomes a hard negative against itself).
    - negatives at all: with ``batch_groups`` (the training crops' groups), **error**
      if no batch the sampler can draw holds a single negative pair (one group, or
      one group per video under ``restrict_same_video`` / ``within_video``, or
      ``groups_per_batch=1``): the contrastive loss would have nothing to train on.

    Absent objective fields are filled by
    :func:`~sleap_nn.config.model_config.resolve_embedding_objective` (the same
    resolution :class:`EmbeddingLightningModule` uses); absent identity fields take
    the conservative :class:`IdentityConfig` defaults.

    Args:
        objective: The ``head_configs.embedding.embedding.objective`` node (``DictConfig``
            or ``None`` — defaults assumed when absent). Reads ``positives.scope``,
            ``negatives.sources`` / ``restrict_same_video`` and ``sampler.kind``.
        identity: The ``data_config.identity`` node (``DictConfig`` or ``None`` —
            defaults assumed when absent).
        has_identities: Whether the training labels carry global ``sio.Identity``
            annotations. When ``True``, ``global_id`` grouping is grounded by the real
            identities and needs no ``track_names_are_global`` promise.
        batch_groups: Optional ``(group_ids, video_ids, frame_ids)`` of the training
            crops (:func:`~sleap_nn.data.custom_datasets.embedding_training_groups`).
            When given, the objective is checked for being able to draw negatives.

    Raises:
        ValueError: if ``positives.scope='global_id'`` but the data carries no
            ``sio.Identity`` annotations AND does not declare
            ``identity.track_names_are_global=True``; if no training batch can hold
            a negative pair; or if the objective has an unknown option value (see
            ``resolve_embedding_objective``).
    """
    # Resolve objective semantics exactly as the LightningModule does (one resolver,
    # so a default cannot mean one thing here and another there).
    resolved = resolve_embedding_objective(objective)
    scope = resolved.positives.scope
    neg_sources = list(resolved.negatives.sources)

    # Declared data semantics (default to the conservative IdentityConfig defaults).
    if identity is not None:
        tracks_are_proofread = bool(
            OmegaConf.select(identity, "tracks_are_proofread", default=False)
        )
        track_names_are_global = bool(
            OmegaConf.select(identity, "track_names_are_global", default=False)
        )
        detections_deduplicated = bool(
            OmegaConf.select(identity, "detections_deduplicated", default=True)
        )
    else:
        tracks_are_proofread = False
        track_names_are_global = False
        detections_deduplicated = True

    if scope == "global_id" and not (track_names_are_global or has_identities):
        raise ValueError(
            "head_configs.embedding.embedding.objective.positives.scope='global_id' "
            "requires either (a) the labels to carry global `sio.Identity` annotations "
            "(the ground-truth cross-video animal identity), or (b) "
            "data_config.identity.track_names_are_global=True (the same track name must "
            "mean the same animal across videos). Add identities to your labels, set "
            "track_names_are_global=True if your track names are globally consistent, "
            "or use scope='tracklet' (video-local) instead."
        )
    if scope == "tracklet" and not tracks_are_proofread:
        logger.warning(
            "embedding objective positives.scope='tracklet' but "
            "data_config.identity.tracks_are_proofread=False: tracker swaps will pull "
            "DIFFERENT animals together (training on label noise)."
        )
    if scope == "tracklet" and "in_batch" in neg_sources:
        # Under tracklet scope identity is per-(video, track), so the same animal in two
        # different videos is NOT a positive. With in-batch negatives and
        # restrict_same_video=False those cross-video same-animal pairs become hard
        # negatives — training the model to push the same animal apart across videos,
        # the exact opposite of cross-session re-ID. The invariant is documented on both
        # NegativesConfig.restrict_same_video and build_contrastive_masks; enforce it.
        if not resolved.negatives.restrict_same_video:
            raise ValueError(
                "embedding objective positives.scope='tracklet' with 'in_batch' "
                "negatives REQUIRES "
                "head_configs.embedding.embedding.objective.negatives."
                "restrict_same_video=True. Without it, two crops of the SAME animal in "
                "different videos become in-batch hard negatives and the model is "
                "trained to push that animal apart across videos. Set "
                "restrict_same_video=True, or use a video-global scope='global_id' with "
                "globally-consistent track names."
            )
    if scope == "tracklet":
        # `restrict_same_video=True` (required above) makes every cross-video pair a
        # non-negative, so the batch must actually CONTAIN same-video crops for an
        # anchor to have any negative at all. The `pk` sampler draws its P groups
        # globally, so most of a batch is cross-video and a large share of anchors
        # end up with zero negatives -- measured at 29-96% depending on how many
        # videos the data spans, against 0% for `within_video`, which draws each
        # batch from one video. Not a correctness invariant (the loss masks out
        # zero-negative anchors), so a warning rather than an error.
        if resolved.sampler.kind == "pk":
            logger.warning(
                "embedding objective positives.scope='tracklet' with "
                "sampler.kind='pk': PK draws groups across ALL videos while "
                "restrict_same_video=True discards cross-video negatives, so many "
                "anchors will see NO negatives and contribute nothing to the loss "
                "(it averages only the anchors that have one). Use "
                "sampler.kind='within_video' for tracklet-scope training."
            )

    if scope == "aug_view" and resolved.sampler.kind != "random":
        # Under aug_view every detection is its own group, so a group-aware sampler
        # draws P crops and repeats each K times: a batch of P distinct crops.
        logger.warning(
            "embedding objective positives.scope='aug_view' makes every detection its "
            f"own group, so sampler.kind='{resolved.sampler.kind}' fills a batch with "
            f"{resolved.sampler.samples_per_group} views of each of "
            f"{resolved.sampler.groups_per_batch} crops. Use sampler.kind='random' for "
            "batches of distinct crops."
        )

    if "same_frame" in neg_sources and not detections_deduplicated:
        logger.warning(
            "embedding objective negatives include 'same_frame' but "
            "data_config.identity.detections_deduplicated=False: a double / "
            "over-segmented detection will be treated as a hard negative against itself."
        )

    if batch_groups is not None:
        reason = _why_no_batch_has_negatives(resolved, *batch_groups)
        if reason is not None:
            raise ValueError(
                "The embedding objective can never see a negative pair: " + reason
            )


def _why_no_batch_has_negatives(
    resolved, group_ids: np.ndarray, video_ids: np.ndarray, frame_ids: np.ndarray
) -> Optional[str]:
    """Why no training batch can hold a negative pair, or ``None`` if one can.

    A negative is a pair of crops from DIFFERENT groups (``build_contrastive_masks``:
    same-group pairs are positives, and a crop never negates itself), restricted to
    one video by ``restrict_same_video`` or by a ``within_video`` sampler (which draws
    each batch from one video), and to one frame when ``same_frame`` is the only
    source. The ``pk`` / ``within_video`` samplers also need ``groups_per_batch >= 2``
    to put two groups in one batch.
    """
    sampler = resolved.sampler
    n = len(group_ids)
    if n < 2:
        return f"the training set has {n} crop(s)."
    if sampler.kind in ("pk", "within_video") and sampler.groups_per_batch < 2:
        return (
            f"sampler.kind='{sampler.kind}' with groups_per_batch="
            f"{sampler.groups_per_batch} puts one group in every batch. Set "
            "head_configs.embedding.embedding.objective.sampler.groups_per_batch >= 2."
        )
    if (
        sampler.kind == "random"
        and sampler.groups_per_batch * sampler.samples_per_group < 2
    ):
        return "sampler.kind='random' draws batches of one crop."
    sources = list(resolved.negatives.sources)
    same_video = (
        resolved.negatives.restrict_same_video or sampler.kind == "within_video"
    )
    if sources == ["same_frame"]:
        keys = list(zip(video_ids.tolist(), frame_ids.tolist()))
        where = "frame"
    elif same_video:
        keys = video_ids.tolist()
        where = "video"
    else:
        keys = [0] * n
        where = None
    groups_by_key: Dict[Any, set] = {}
    for key, group in zip(keys, group_ids.tolist()):
        groups_by_key.setdefault(key, set()).add(group)
    if any(len(g) >= 2 for g in groups_by_key.values()):
        return None
    scope = resolved.positives.scope
    if where is None:
        return (
            f"all {n} training crops are one group (positives.scope='{scope}'), so "
            "there is no different-group pair. Label a second animal, or train "
            "self-supervised with positives.scope='aug_view'."
        )
    why = {
        "frame": "negatives.sources=['same_frame'] only pairs crops of one frame",
        "video": (
            "negatives.restrict_same_video=True only pairs crops of one video"
            if resolved.negatives.restrict_same_video
            else "sampler.kind='within_video' draws each batch from one video"
        ),
    }[where]
    return (
        f"{why}, and none of the {len(groups_by_key)} {where}(s) holds two groups "
        f"(positives.scope='{scope}')."
    )


def _augmentation_is_noop(augmentation_config) -> bool:
    """Whether an ``augmentation_config`` leaves every crop unchanged.

    ``True`` when there is no config, or when no op can fire: every probability is 0,
    or the op's range is the identity (rotation 0 deg, scale 1, translate 0).
    """
    if augmentation_config is None:
        return True

    def get(node, key, default=None):
        if node is None:
            return default
        value = OmegaConf.select(node, key, default=default)
        return default if value is None else value

    intensity = get(augmentation_config, "intensity")
    if intensity is not None:
        for key in (
            "uniform_noise_p",
            "gaussian_noise_p",
            "contrast_p",
            "brightness_p",
        ):
            if get(intensity, key, 0.0) > 0:
                return False
    geometric = get(augmentation_config, "geometric")
    if geometric is None:
        return True
    affine_p = get(geometric, "affine_p", 0.0)

    def fires(p_key):
        # A per-op probability of `None` falls back to the bundled `affine_p`.
        p = OmegaConf.select(geometric, p_key, default=None)
        return (affine_p if p is None else p) > 0

    rotation = (
        get(geometric, "rotation_min", 0.0),
        get(geometric, "rotation_max", 0.0),
    )
    if fires("rotation_p") and any(r != 0 for r in rotation):
        return False
    scale = (get(geometric, "scale_min", 1.0), get(geometric, "scale_max", 1.0))
    if fires("scale_p") and any(v != 1.0 for v in scale):
        return False
    translate = (
        get(geometric, "translate_width", 0.0),
        get(geometric, "translate_height", 0.0),
    )
    if fires("translate_p") and any(t != 0 for t in translate):
        return False
    for key in ("erase_p", "mixup_p", "flip_p"):
        if get(geometric, key, 0.0) > 0:
            return False
    return True


def validate_embedding_views(
    objective, use_augmentations_train: bool, augmentation_config
) -> None:
    """Check that the two contrastive views of a crop can differ.

    The training step contrasts two views of every crop; they are two independent
    draws of the configured augmentation (``EmbeddingDataset._pack_sample``). With
    ``use_augmentations_train=False``, or no augmentation that can fire, both views
    are the same tensor (``EmbeddingLightningModule._two_views`` reuses view 1).

    - ``positives.scope='aug_view'``: the other view is the ONLY positive, so each
      crop's positive is itself and the objective reduces to telling crops apart
      pixel for pixel -> **error**.
    - other scopes: identity positives still carry the signal, but the model learns no
      invariance to the augmentations -> **warning**.

    Args:
        objective: The ``head_configs.embedding.embedding.objective`` node.
        use_augmentations_train: ``data_config.use_augmentations_train``.
        augmentation_config: ``data_config.augmentation_config``.

    Raises:
        ValueError: For ``aug_view`` with identical views.
    """
    if use_augmentations_train and not _augmentation_is_noop(augmentation_config):
        return
    scope = resolve_embedding_objective(objective).positives.scope
    cause = (
        "data_config.use_augmentations_train=False"
        if not use_augmentations_train
        else "data_config.augmentation_config has no augmentation that can fire"
    )
    if scope == "aug_view":
        raise ValueError(
            f"positives.scope='aug_view' needs two different views of each crop, but "
            f"{cause}, so both views are the same tensor and each crop's only "
            "positive is itself. Enable use_augmentations_train with an intensity "
            "and/or geometric augmentation."
        )
    logger.warning(
        f"embedding training: {cause}, so the two contrastive views of each crop are "
        "identical. Identity positives still train the model, but it learns no "
        "invariance to the augmentations."
    )


_EMBEDDING_BACKGROUND_FILLS = ("black", "grey", "mean", "noise")


def set_embedding_burn_in_from_config(module, config) -> None:
    """Honor ``data_config.preprocessing.burn_in`` on an ``EmbeddingLightningModule``.

    ``burn_in`` is a pure runtime toggle (read in ``training_step`` / ``forward`` /
    ``validation_step``), so setting it after construction is safe. The canonical
    default is ``False`` (matching ``PreprocessingConfig.burn_in`` and the LM
    ``__init__``); BOTH the training factory
    (:meth:`LightningModel.get_lightning_model_from_config`) and the inference loader
    (:func:`sleap_nn.inference.loaders._load_lightning_module`) call this so a model
    trained maskless (``burn_in=False``, the "centroid-crop" objective) also runs
    maskless at inference — no train/inference mismatch.

    When ``burn_in`` is ``False`` the crop is NOT multiplied by the mask and
    ``_standardize`` falls back to whole-crop standardize (the full square crop around
    the centroid / mask-COM is kept, background included).

    Also honors ``data_config.preprocessing.background_fill`` (what the masked-out
    background is replaced with when ``burn_in`` is on): ``black`` (default, the
    original mask-multiply), ``grey`` (mid-grey), ``mean`` (foreground mean — neutral,
    equivalent to ``black`` for standardized inputs), or ``noise`` (per-pixel noise).

    Args:
        module: The constructed ``EmbeddingLightningModule``.
        config: The full training config (carries ``data_config.preprocessing``).
    """
    module.burn_in = bool(
        OmegaConf.select(config, "data_config.preprocessing.burn_in", default=False)
    )
    background_fill = OmegaConf.select(
        config, "data_config.preprocessing.background_fill", default="black"
    )
    if background_fill not in _EMBEDDING_BACKGROUND_FILLS:
        message = (
            f"Unknown data_config.preprocessing.background_fill "
            f"'{background_fill}'; choose one of "
            f"{'|'.join(_EMBEDDING_BACKGROUND_FILLS)}."
        )
        logger.error(message)
        raise ValueError(message)
    module.background_fill = background_fill


class EmbeddingLightningModule(LightningModel):
    """Lightning Module for the ``embedding`` (crop -> vector, re-ID) model type.

    The embedder (backbone + EmbeddingHead) maps a grayscale, mask-burned-in crop to an
    L2-normalized vector. Training is contrastive: the ``training_step`` makes two
    augmented views of each crop (GPU-side), builds a positive/negative mask from each
    item's ``(video, frame, group, item_id)``, and applies the configured contrastive
    loss on a train-only projection head. The objective (positives x negatives x loss)
    is read from the head config; swapping it requires no code change here.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs, model, objective + projection head."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        leaf = self.head_configs.embedding.embedding
        self.embedding_dim = leaf.embedding_dim
        self.freeze_backbone = bool(
            OmegaConf.select(leaf, "freeze_backbone", default=False)
        )
        # Grayscale input + mask burn-in + per-crop standardize. `burn_in` defaults OFF
        # (matching `PreprocessingConfig.burn_in=False` and the sample config); BOTH the
        # training factory and the inference loader override it from
        # `data_config.preprocessing.burn_in` (set_embedding_burn_in_from_config), so a
        # mask-based model opts in there and train/inference stay in lockstep. When
        # burn_in is off, `_standardize` falls back to whole-crop standardize.
        self.burn_in = False
        # Per-crop standardize is always on (nothing sets this False), so the ``/255``
        # branch of ``_build_input`` is currently unreachable and ``background_fill='mean'``
        # is identical to ``'black'`` (the foreground mean is 0 in standardized space) —
        # see PreprocessingConfig.background_fill docs.
        self.standardize = True
        # What the masked-out background is replaced with when burn_in is on. The
        # factory / inference loader override this from
        # ``data_config.preprocessing.background_fill`` (set_embedding_burn_in_from_config).
        self.background_fill = "black"

        # Resolve the objective with defaults (nested sub-configs may be None).
        obj = resolve_embedding_objective(
            OmegaConf.select(leaf, "objective", default=None)
        )
        self.loss_name = obj.loss.name
        self.loss_temperature = obj.loss.temperature
        self.loss_margin = obj.loss.margin
        if float(self.loss_temperature) <= 0:
            raise ValueError(
                "head_configs.embedding.embedding.objective.loss.temperature must be "
                f"> 0 (got {self.loss_temperature}); a non-positive temperature makes "
                "the contrastive logits inf/NaN or inverts the objective."
            )
        if float(self.loss_margin) < 0:
            raise ValueError(
                "head_configs.embedding.embedding.objective.loss.margin must be >= 0 "
                f"(got {self.loss_margin})."
            )
        self.pos_scope = obj.positives.scope
        aug_views = int(obj.positives.aug_views)
        if aug_views != 2:
            raise ValueError(
                "head_configs.embedding.embedding.objective.positives.aug_views must "
                f"be 2 (got {aug_views}); the contrastive training_step uses exactly "
                "two augmented views per crop. Other view counts are not supported "
                "in P1 — set aug_views=2 (the default)."
            )
        if self.pos_scope == "aug_view":
            # Validation is not doubled (single view per crop) and aug_view has no
            # identity positives, so the per-row positive set is empty -> val/loss is
            # structurally ~0 every epoch. Checkpoint selection uses the retrieval
            # metric (not val/loss), but a `reduce_lr_on_plateau` scheduler that
            # monitors val/loss would decay the LR spuriously.
            logger.warning(
                "Embedding positives.scope='aug_view': val/loss is uninformative "
                "(no in-batch validation positives). Checkpoint selection uses the "
                "retrieval metric; avoid lr_scheduler='reduce_lr_on_plateau' (it "
                "monitors val/loss) for this self-supervised regime."
            )
        self.neg_sources = list(obj.negatives.sources)
        self.neg_exclude_same_track = bool(obj.negatives.exclude_same_track)
        self.neg_restrict_same_video = bool(obj.negatives.restrict_same_video)
        self.use_projection = bool(obj.use_projection)
        projection_dim = int(obj.projection_dim)

        self.loss_fn = get_contrastive_loss(self.loss_name)
        # Train-only projection head (discarded at inference) for supcon/infonce.
        if self.use_projection and self.loss_name in ("supcon", "infonce"):
            self.projection = nn.Sequential(
                nn.Linear(self.embedding_dim, projection_dim),
                nn.ReLU(inplace=True),
                nn.Linear(projection_dim, projection_dim),
            )
        else:
            self.projection = None

        if self.freeze_backbone:
            # Freeze the pretrained ENCODER only, in eval mode for the whole run (the
            # mechanism `backbone_config.pretrained.freeze` uses). Setting
            # `requires_grad=False` on the whole backbone instead left BatchNorm in
            # train mode (running stats drifted, the train forward used batch stats)
            # and froze the randomly initialized middle blocks of a native
            # convnext/swint -- see `EmbeddingHeadConfig.freeze_backbone`.
            self.model.backbone.freeze_encoder()

    def on_train_epoch_start(self):
        """Start the embedding sampler at the current epoch on every rank."""
        super().on_train_epoch_start()
        # Lightning calls set_epoch on index samplers, not the batch sampler.
        sampler = getattr(self.trainer.train_dataloader, "batch_sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.current_epoch)

    # ---- objective helpers ----
    def _project(self, e: torch.Tensor) -> torch.Tensor:
        if self.projection is None:
            return F.normalize(e, dim=1)
        return F.normalize(self.projection(e), dim=1)

    def _loss_kwargs(self):
        if self.loss_name in ("supcon", "infonce"):
            return {"temperature": self.loss_temperature}
        return {"margin": self.loss_margin}

    def _build_masks(self, item_id, video, frame, group):
        return build_contrastive_masks(
            item_id=item_id,
            video=video,
            frame=frame,
            group=group,
            positives_scope=self.pos_scope,
            negatives_sources=self.neg_sources,
            exclude_same_track=self.neg_exclude_same_track,
            restrict_same_video=self.neg_restrict_same_video,
        )

    # ---- crop intensity (Stage 5) + two-view aug (Stage 0, GPU) ----
    def _standardize(self, gray, mask, eps=1e-5, std_floor=EMBEDDING_STD_FLOOR):
        # Reduce over spatial dims ONLY (keep the channel axis) so each channel is
        # standardized independently. For grayscale (C=1) this is byte-identical to the
        # old whole-tensor reduction; for RGB (C=3) it yields a true per-channel
        # zero-mean/unit-std instead of a ~C x-scaled cross-channel "mean". `mask` is
        # single-channel and broadcasts across channels.
        m = mask if self.burn_in else torch.ones_like(mask)
        cnt = m.sum((2, 3), keepdim=True).clamp(min=1)
        mu = (gray * m).sum((2, 3), keepdim=True) / cnt
        std = (((gray - mu) ** 2 * m).sum((2, 3), keepdim=True) / cnt).sqrt() + eps
        # Floor the std at one grey level (inputs are on the 0-255 scale): `eps` alone
        # let a flat (or empty) foreground divide by ~1e-5, so a `grey` background fill
        # came out ~1e7. Real crops have a std of tens of grey levels, where the floor
        # is inactive and the result is bit-identical to before.
        std = std.clamp(min=std_floor)
        g = (gray - mu) / std
        if not self.burn_in:
            return g
        # Compose the standardized foreground with the configured background fill.
        return g * m + self._background_fill(g, m, mu, std) * (1 - m)

    def _background_fill(self, g, m, mu, std):
        """Standardized-space fill for the masked-out background (burn-in only).

        ``black`` (default) and ``mean`` are 0 (the foreground mean in standardized
        space — the original mask-multiply); ``grey`` is the standardized value of raw
        mid-grey for the crop; ``noise`` is per-pixel standard-normal noise. ``noise``
        is applied only during training (it is an augmentation): at eval / inference it
        falls back to the neutral 0 fill so the retrieval metric — and thus checkpoint
        selection — stays deterministic.
        """
        fill = getattr(self, "background_fill", "black")
        if fill == "grey":
            return (127.5 - mu) / std
        if fill == "noise" and self.training:
            return torch.randn_like(g)
        # "black" / "mean" / (noise at eval) -> foreground mean == 0 in standardized space.
        return torch.zeros_like(g)

    def _build_input(self, gray, mask):
        if self.standardize:
            return self._standardize(gray, mask)
        g = gray / 255.0
        if not self.burn_in:
            return g
        fill = getattr(self, "background_fill", "black")
        if fill == "grey":
            bg = torch.full_like(g, 0.5)
        elif fill == "mean":
            cnt = mask.sum((1, 2, 3), keepdim=True).clamp(min=1)
            bg = (g * mask).sum((1, 2, 3), keepdim=True) / cnt
        elif fill == "noise" and self.training:  # augmentation; deterministic at eval
            bg = torch.rand_like(g)
        else:  # "black" / (noise at eval)
            bg = torch.zeros_like(g)
        return g * mask + bg * (1 - mask)

    def _two_views(self, batch):
        """Return the two augmented (gray, mask) views for the contrastive step.

        The views are produced by the standard config-driven skia augmentation in
        ``EmbeddingDataset.__getitem__`` (``instance_image`` / ``instance_image_view2``).
        If a second view is absent (``apply_aug=False``), the first view is reused
        (degenerate — train with ``use_augmentations_train=True``).
        """
        gray1 = torch.squeeze(batch["instance_image"], dim=1).to(torch.float32)
        mask1 = torch.squeeze(batch["instance_mask"], dim=1).to(torch.float32)
        if "instance_image_view2" in batch:
            gray2 = torch.squeeze(batch["instance_image_view2"], dim=1).to(
                torch.float32
            )
            mask2 = torch.squeeze(batch["instance_mask_view2"], dim=1).to(torch.float32)
        else:
            gray2, mask2 = gray1, mask1
        return (gray1, mask1), (gray2, mask2)

    def forward(self, img, mask=None):
        """Inference forward: image -> embedding (B, D).

        Runs the SAME crop pipeline as training/validation (``_build_input``: mask
        burn-in + per-crop standardize), so pass ``mask`` (the instance mask) to
        reproduce a burn-in model's masked, foreground-only standardize and stay in
        lockstep with training. When ``mask is None`` — no mask available, e.g.
        centroid-driven raw-frame inference — a whole-crop (all-ones) standardize is
        used, which DIVERGES from a burn-in model's masked training standardize
        (callers on that path warn; see ``inference/embedding.py``). The mask-driven
        inference layer (``EmbeddingLayer``) calls ``_build_input`` with the real mask
        directly, so it is unaffected by this fallback.
        """
        img = torch.squeeze(img, dim=1).to(self.device).to(torch.float32)
        if mask is None:
            mask = torch.ones_like(img[:, :1])
        else:
            mask = mask.to(self.device).to(torch.float32)
            if mask.dim() == 5:
                mask = torch.squeeze(mask, dim=1)
        return self.model(self._build_input(img, mask))["EmbeddingHead"]

    def training_step(self, batch, batch_idx):
        """Two-view contrastive training step (views augmented in the dataset)."""
        (g1, m1), (g2, m2) = self._two_views(batch)
        x = torch.cat([self._build_input(g1, m1), self._build_input(g2, m2)], dim=0)
        e = self.model(x)["EmbeddingHead"]
        z = self._project(e)

        item_id = torch.cat([batch["item_id"], batch["item_id"]], dim=0)
        # `video_id` is unique across labels files; `video_idx` is per file (see
        # EmbeddingDataset.__init__). Fall back for batches built before that field
        # existed (e.g. a hand-built dict in a test).
        video_key = "video_id" if "video_id" in batch else "video_idx"
        video = torch.cat([batch[video_key], batch[video_key]], dim=0)
        frame = torch.cat([batch["frame_idx"], batch["frame_idx"]], dim=0)
        group = torch.cat([batch["group_id"], batch["group_id"]], dim=0)
        pos, neg = self._build_masks(item_id, video, frame, group)
        loss = self.loss_fn(z, pos, neg, **self._loss_kwargs())

        self.log(
            "loss", loss, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True
        )
        self._accumulate_loss(loss)
        self.log("train/loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        with torch.no_grad():
            self.log(
                "train/pos_per_anchor",
                (pos.sum(1).float().mean()),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        return loss

    def validation_step(self, batch, batch_idx):
        """Embed the val batch (no aug); compute a val loss + collect for retrieval."""
        gray = torch.squeeze(batch["instance_image"], dim=1).to(torch.float32)
        mask = torch.squeeze(batch["instance_mask"], dim=1).to(torch.float32)
        x = self._build_input(gray, mask)
        e = self.model(x)["EmbeddingHead"]
        z = self._project(e)

        item_id = batch["item_id"]
        pos, neg = self._build_masks(
            item_id,
            batch["video_id" if "video_id" in batch else "video_idx"],
            batch["frame_idx"],
            batch["group_id"],
        )
        val_loss = self.loss_fn(z, pos, neg, **self._loss_kwargs())
        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        if self._collect_val_predictions:
            emb = e.detach().cpu()
            # Evaluate on the eval grouping (`global_group_id`: the global identity, or
            # a bare tracklet's own group), independent of the training group (e.g.
            # tracklet), so different objectives are comparable on one retrieval
            # metric. The post-training eval (train.py) groups on the same key.
            label_key = "global_group_id" if "global_group_id" in batch else "group_id"
            labels = batch[label_key].detach().cpu()
            for i in range(emb.shape[0]):
                self.val_predictions.append({"embedding": emb[i]})
                self.val_ground_truth.append({"label": int(labels[i])})

    def configure_optimizers(self):
        """Optimizer over trainable params only (frozen backbone -> adapter only).

        Builds the optimizer over ``requires_grad`` params, then delegates to the base
        scheduler construction with THAT optimizer so the scheduler is bound to the
        optimizer that is returned (val/loss monitor; checkpoint SELECTION still moves
        to the retrieval metric via ModelCheckpoint in the trainer).
        """
        optimizer = self._build_optimizer()
        return LightningModel.configure_optimizers(self, optimizer=optimizer)


class BottomUpSegmentationLightningModule(LightningModel):
    """Lightning Module for Bottom-Up Instance Segmentation.

    Predicts foreground masks, instance center heatmaps, and per-pixel offset
    vectors for grouping pixels into instances.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )

        seg_cfg = self.head_configs[self.model_type]
        self.seg_inf_layer = BottomUpSegmentationInferenceModel(
            torch_model=self.forward,
            fg_threshold=0.5,
            peak_threshold=0.1,
            output_stride=seg_cfg.segmentation.output_stride,
        )
        # bce-dice foreground-loss knobs (defaults preserve the symmetric loss).
        self.fg_bce_weight = getattr(seg_cfg.segmentation, "bce_weight", 0.5)
        self.fg_dice_weight = getattr(seg_cfg.segmentation, "dice_weight", 0.5)
        self.fg_bce_pos_weight = getattr(seg_cfg.segmentation, "bce_pos_weight", None)

    def get_visualization_data(
        self,
        sample,
        include_center_heatmap: bool = False,
        include_offsets: bool = False,
        include_gt_mask: bool = False,
        include_instance_masks: bool = False,
    ) -> VisualizationData:
        """Extract visualization data from a sample.

        For segmentation models, the foreground probability map is used as
        the confidence map overlay. No keypoints/peaks are drawn on the
        predictions panel (segmentation has none); the optional
        ``instance_masks`` overlay shows the offset-grouped per-instance masks.

        Args:
            sample: A sample dictionary from the data pipeline.
            include_center_heatmap: If True, include the center heatmap in the
                returned data for separate visualization.
            include_offsets: If True, include the center-offset field for a
                separate offset-magnitude visualization.
            include_gt_mask: If True, include the ground-truth foreground mask
                for a GT-vs-prediction overlay.
            include_instance_masks: If True, keep the grouped per-instance masks
                (already computed by the offset-grouping below) for a colored
                instance-mask overlay. No extra forward/grouping pass is run.

        Returns:
            VisualizationData with foreground map and center locations.
        """
        ex = sample.copy()
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)

        # Run forward pass to get predictions
        with torch.no_grad():
            img = ex["image"].squeeze(1).to(self.device)
            img = normalize_on_gpu(img)
            preds = self.model(img)

        # Foreground probability as confmap overlay (H, W, 1)
        fg_prob = torch.sigmoid(preds["SegmentationHead"][0]).cpu().numpy()
        fg_prob = fg_prob.transpose(1, 2, 0)  # (H, W, 1)

        # Get image as (H, W, C)
        img_np = ex["image"][0, 0].cpu().numpy().transpose(1, 2, 0)

        # Colored per-instance mask overlay (separate `instance_masks` panel) is
        # produced by offset grouping. This is the ONLY place grouping is needed:
        # the `predictions` panel is a segmentation foreground map with NO
        # keypoints, so we do not peak-find just to draw center dots on it.
        instance_masks = None
        if include_instance_masks:
            from sleap_nn.inference.segmentation import group_instances_from_offsets

            seg_cfg = self.head_configs[self.model_type]
            output_stride = seg_cfg.segmentation.output_stride
            fg_sigmoid = torch.sigmoid(preds["SegmentationHead"])
            instances = group_instances_from_offsets(
                foreground=fg_sigmoid[0:1],
                center_heatmap=preds["InstanceCenterHead"][0:1],
                offsets=preds["CenterOffsetHead"][0:1],
                fg_threshold=0.5,
                peak_threshold=0.1,
                output_stride=output_stride,
            )
            # Each is a (H, W) bool at output-stride resolution (same grid as fg_prob).
            instance_masks = [inst["mask"] for inst in instances]

        # Segmentation has no keypoints -> draw no peak dots on the predictions
        # panel (matches TopDownCenteredInstanceSegmentationLightningModule).
        gt_pts = np.zeros((0, 1, 2))
        pred_pts = np.zeros((0, 1, 2))

        # Optionally include center heatmap for separate visualization
        center_hmap = None
        if include_center_heatmap:
            center_hmap = preds["InstanceCenterHead"][0].cpu().numpy()
            center_hmap = center_hmap.transpose(1, 2, 0)  # (H, W, 1)

        # Optionally include the center-offset field for an offset-magnitude viz
        offsets = None
        if include_offsets:
            offsets = preds["CenterOffsetHead"][0].cpu().numpy()
            offsets = offsets.transpose(1, 2, 0)  # (H, W, 2) -> (dx, dy)

        # Optionally include the GT foreground mask for a GT-vs-pred overlay
        gt_mask = None
        if include_gt_mask and "foreground_mask" in ex:
            gt_mask = ex["foreground_mask"].squeeze().cpu().numpy()  # (H, W)

        return VisualizationData(
            image=img_np,
            pred_confmaps=fg_prob,
            pred_peaks=pred_pts,
            pred_peak_values=np.zeros((0,)),
            gt_instances=gt_pts,
            node_names=["center"],
            output_scale=fg_prob.shape[0] / img_np.shape[0],
            is_paired=False,
            pred_center_heatmap=center_hmap,
            pred_offsets=offsets,
            gt_mask=gt_mask,
            instance_masks=instance_masks,
        )

    def visualize_example(self, sample):
        """Visualize segmentation predictions during training."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        plt.xlim(plt.xlim())
        plt.ylim(plt.ylim())
        plot_peaks(data.gt_instances, data.pred_peaks, paired=data.is_paired)
        return fig

    def forward(self, img):
        """Forward pass of the model."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        output = self.model(img)
        return {
            "SegmentationHead": torch.sigmoid(output["SegmentationHead"]),
            "InstanceCenterHead": output["InstanceCenterHead"],
            "CenterOffsetHead": output["CenterOffsetHead"],
        }

    def training_step(self, batch, batch_idx):
        """Training step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        y_center = torch.squeeze(batch["center_heatmap"], dim=1)
        y_offsets = torch.squeeze(batch["center_offsets"], dim=1)
        y_weight = torch.squeeze(batch["foreground_weight"], dim=1)

        X = normalize_on_gpu(X)
        preds = self.model(X)

        pred_fg = preds["SegmentationHead"]
        pred_center = preds["InstanceCenterHead"]
        pred_offsets = preds["CenterOffsetHead"]

        fg_loss = compute_bce_dice_loss(
            pred_fg,
            y_fg,
            bce_weight=self.fg_bce_weight,
            dice_weight=self.fg_dice_weight,
            pos_weight=self.fg_bce_pos_weight,
        )
        center_loss = F.mse_loss(pred_center, y_center)
        offset_loss = compute_masked_smooth_l1(pred_offsets, y_offsets, y_weight)

        losses = {
            "SegmentationHead": fg_loss,
            "InstanceCenterHead": center_loss,
            "CenterOffsetHead": offset_loss,
        }
        seg_cfg = self.head_configs[self.model_type]
        loss = (
            seg_cfg.segmentation.loss_weight * losses["SegmentationHead"]
            + seg_cfg.center.loss_weight * losses["InstanceCenterHead"]
            + seg_cfg.offsets.loss_weight * losses["CenterOffsetHead"]
        )

        self.log(
            "loss", loss, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True
        )
        self._accumulate_loss(loss)
        self.log("train/fg_loss", fg_loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log(
            "train/center_loss",
            center_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/offset_loss",
            offset_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        X = torch.squeeze(batch["image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        y_center = torch.squeeze(batch["center_heatmap"], dim=1)
        y_offsets = torch.squeeze(batch["center_offsets"], dim=1)
        y_weight = torch.squeeze(batch["foreground_weight"], dim=1)

        X = normalize_on_gpu(X)
        preds = self.model(X)

        pred_fg = preds["SegmentationHead"]
        pred_center = preds["InstanceCenterHead"]
        pred_offsets = preds["CenterOffsetHead"]

        fg_loss = compute_bce_dice_loss(
            pred_fg,
            y_fg,
            bce_weight=self.fg_bce_weight,
            dice_weight=self.fg_dice_weight,
            pos_weight=self.fg_bce_pos_weight,
        )
        center_loss = F.mse_loss(pred_center, y_center)
        offset_loss = compute_masked_smooth_l1(pred_offsets, y_offsets, y_weight)

        losses = {
            "SegmentationHead": fg_loss,
            "InstanceCenterHead": center_loss,
            "CenterOffsetHead": offset_loss,
        }
        seg_cfg = self.head_configs[self.model_type]
        val_loss = (
            seg_cfg.segmentation.loss_weight * losses["SegmentationHead"]
            + seg_cfg.center.loss_weight * losses["InstanceCenterHead"]
            + seg_cfg.offsets.loss_weight * losses["CenterOffsetHead"]
        )

        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log("val/fg_loss", fg_loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log(
            "val/center_loss", center_loss, on_step=False, on_epoch=True, sync_dist=True
        )
        self.log(
            "val/offset_loss", offset_loss, on_step=False, on_epoch=True, sync_dist=True
        )

        # Foreground IoU averaged PER-SAMPLE (mean of per-image IoUs), not pooled
        # over the whole batch tensor (which over-weights large/foreground-heavy
        # images). Lightning's on_epoch aggregation then yields a true
        # mean-per-image IoU.
        pred_fg_binary = (pred_fg > 0.0).float()
        dims = (1, 2, 3)
        intersection = (pred_fg_binary * y_fg).sum(dim=dims)
        union = pred_fg_binary.sum(dim=dims) + y_fg.sum(dim=dims) - intersection
        iou = (intersection / (union + 1e-6)).mean()
        self.log("val/fg_iou", iou, on_step=False, on_epoch=True, sync_dist=True)

        # Optional instance-level mask eval: when enabled by the
        # SegmentationEvaluationCallback, recover per-instance masks by grouping the
        # predicted AND ground-truth heads on the SAME preprocessed stride grid (no
        # original-resolution remapping), so a mask-IoU mAP/precision/recall can be
        # computed against the instance-separated GT. Appended in lockstep with the
        # GT so the callback pairs them positionally.
        if self._collect_val_predictions:
            from sleap_nn.inference.segmentation import group_instances_from_offsets

            stride = seg_cfg.segmentation.output_stride
            fg_prob = torch.sigmoid(pred_fg)
            for i in range(X.shape[0]):
                pred_insts = group_instances_from_offsets(
                    foreground=fg_prob[i : i + 1],
                    center_heatmap=pred_center[i : i + 1],
                    offsets=pred_offsets[i : i + 1],
                    fg_threshold=0.5,
                    peak_threshold=0.1,
                    output_stride=stride,
                )
                gt_insts = group_instances_from_offsets(
                    foreground=y_fg[i : i + 1],
                    center_heatmap=y_center[i : i + 1],
                    offsets=y_offsets[i : i + 1],
                    fg_threshold=0.5,
                    peak_threshold=0.1,
                    output_stride=stride,
                )
                self.val_predictions.append({"masks": [d["mask"] for d in pred_insts]})
                self.val_ground_truth.append({"masks": [d["mask"] for d in gt_insts]})


class TopDownCenteredInstanceSegmentationLightningModule(LightningModel):
    """Lightning Module for top-down (crop-centered) instance segmentation (#622).

    Predicts a single binary foreground mask of the centered instance on a
    centroid crop. Combines the crop I/O of
    :class:`TopDownCenteredInstanceLightningModule` (``instance_image`` input)
    with the bce-dice foreground loss / IoU metric of
    :class:`BottomUpSegmentationLightningModule`. Composed with a ``centroid``
    model for full top-down inference; the head emits logits.
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        self.seg_output_stride = self.head_configs[
            self.model_type
        ].segmentation.output_stride

    def forward(self, img):
        """Forward pass of the model returning foreground-mask LOGITS."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        return self.model(img)["SegmentationHead"]

    def training_step(self, batch, batch_idx):
        """Training step (bce-dice on the centered-instance foreground mask)."""
        X = torch.squeeze(batch["instance_image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        X = normalize_on_gpu(X)
        pred_fg = self.model(X)["SegmentationHead"]  # logits
        loss = compute_bce_dice_loss(pred_fg, y_fg)

        self.log(
            "loss", loss, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True
        )
        self._accumulate_loss(loss)
        self.log("train/fg_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step (val loss + foreground IoU)."""
        X = torch.squeeze(batch["instance_image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        X = normalize_on_gpu(X)
        pred_fg = self.model(X)["SegmentationHead"]  # logits
        val_loss = compute_bce_dice_loss(pred_fg, y_fg)

        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log("val/fg_loss", val_loss, on_step=False, on_epoch=True, sync_dist=True)

        # Each crop is one centered instance, so the per-crop foreground IoU IS a
        # per-instance mask-quality metric. Average PER-CROP (mean of per-image
        # IoUs) rather than pooling over the batch tensor.
        pred_fg_binary = (pred_fg > 0.0).float()
        dims = (1, 2, 3)
        intersection = (pred_fg_binary * y_fg).sum(dim=dims)
        union = pred_fg_binary.sum(dim=dims) + y_fg.sum(dim=dims) - intersection
        iou = (intersection / (union + 1e-6)).mean()
        self.log("val/fg_iou", iou, on_step=False, on_epoch=True, sync_dist=True)

        # Optional instance-level mask eval (enabled by SegmentationEvaluationCallback):
        # one crop == one instance, so emit the binarized predicted crop mask and the
        # GT crop mask as a single-instance pair on the SAME stride grid, appended in
        # lockstep for positional pairing by the callback.
        if self._collect_val_predictions:
            for i in range(X.shape[0]):
                pm = pred_fg_binary[i, 0].detach().cpu().numpy().astype(bool)
                gm = (y_fg[i, 0] > 0.5).detach().cpu().numpy()
                self.val_predictions.append({"masks": [pm] if pm.any() else []})
                self.val_ground_truth.append({"masks": [gm] if gm.any() else []})

    def get_visualization_data(
        self, sample, include_gt_mask: bool = False
    ) -> VisualizationData:
        """Crop-flavored viz: image + predicted foreground vs GT mask overlay.

        Args:
            sample: A sample dictionary from the data pipeline.
            include_gt_mask: If True, include the ground-truth centered-instance
                mask for a GT-vs-prediction overlay.
        """
        ex = sample.copy()
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["instance_image"] = ex["instance_image"].unsqueeze(dim=0)
        with torch.no_grad():
            logits = self.forward(ex["instance_image"])
            fg_prob = torch.sigmoid(logits)[0].cpu().numpy().transpose(1, 2, 0)
        img_np = ex["instance_image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_mask = None
        if include_gt_mask and "foreground_mask" in ex:
            gt_mask = ex["foreground_mask"].squeeze().cpu().numpy()  # (H, W)
        return VisualizationData(
            image=img_np,
            pred_confmaps=fg_prob,
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            node_names=["mask"],
            output_scale=fg_prob.shape[0] / img_np.shape[0],
            is_paired=False,
            gt_mask=gt_mask,
        )

    def visualize_example(self, sample):
        """Visualize the predicted foreground mask over the crop during training."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        return fig


class SemanticSegmentationLightningModule(LightningModel):
    """Lightning Module for whole-frame semantic (foreground/background) segmentation.

    Predicts a single binary foreground mask over the ENTIRE frame with NO
    instance grouping. This is a hybrid of two existing segmentation modules:

    * :class:`BottomUpSegmentationLightningModule` — whole-frame ``image`` input
      and tiling compatibility, but WITHOUT its instance-center / center-offset
      heads or the offset-based grouping (there is no per-instance separation
      here).
    * :class:`TopDownCenteredInstanceSegmentationLightningModule` — the bce-dice
      foreground loss and foreground-IoU metric, but on the whole frame rather
      than a centroid crop.

    A lone ``SegmentationHead`` (1-channel logits) is trained with
    ``compute_bce_dice_loss`` and decoded at inference by thresholding the
    foreground probability into ONE mask per frame (no grouping).

    ``forward`` mirrors :class:`BottomUpSegmentationLightningModule` — it returns
    ``{"SegmentationHead": sigmoid(logits)}`` (a dict with sigmoid ALREADY
    applied). This is load-bearing: the whole-frame ``SemanticSegmentationLayer``
    and its tiled wrapper read ``SegmentationHead`` as probabilities, and the
    tiled path Gaussian-averages the foreground map across tile overlaps (a blend
    that is only correct for probabilities, not logits). ``training_step`` /
    ``validation_step`` bypass ``forward`` and call ``self.model(X)`` directly to
    supervise the raw logits with ``compute_bce_dice_loss``.

    All-background frames are fully supported: a frame with no instances yields an
    all-zero ``foreground_mask`` (see ``generate_foreground_mask`` with an empty
    mask list), and bce-dice supervises the model to predict background
    everywhere. Enable such frames via ``data_config.use_negative_frames=True``
    (consumed in the data pipeline, not here).
    """

    def __init__(
        self,
        model_type: str,
        backbone_type: str,
        backbone_config: Union[str, Dict[str, Any], DictConfig],
        head_configs: DictConfig,
        pretrained_backbone_weights: Optional[str] = None,
        pretrained_head_weights: Optional[str] = None,
        init_weights: Optional[str] = "xavier",
        lr_scheduler: Optional[Union[str, DictConfig]] = None,
        online_mining: Optional[bool] = False,
        hard_to_easy_ratio: Optional[float] = 2.0,
        min_hard_keypoints: Optional[int] = 2,
        max_hard_keypoints: Optional[int] = None,
        loss_scale: Optional[float] = 5.0,
        optimizer: Optional[str] = "Adam",
        learning_rate: Optional[float] = 1e-3,
        amsgrad: Optional[bool] = False,
        negative_loss_weight: Optional[float] = 1.0,
        init_from: Optional[Union[DictConfig, Dict[str, Any]]] = None,
    ):
        """Initialise the configs and the model."""
        super().__init__(
            model_type=model_type,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            pretrained_backbone_weights=pretrained_backbone_weights,
            pretrained_head_weights=pretrained_head_weights,
            init_weights=init_weights,
            lr_scheduler=lr_scheduler,
            online_mining=online_mining,
            hard_to_easy_ratio=hard_to_easy_ratio,
            min_hard_keypoints=min_hard_keypoints,
            max_hard_keypoints=max_hard_keypoints,
            loss_scale=loss_scale,
            optimizer=optimizer,
            learning_rate=learning_rate,
            amsgrad=amsgrad,
            negative_loss_weight=negative_loss_weight,
            init_from=init_from,
        )
        seg = self.head_configs[self.model_type].segmentation
        self.seg_output_stride = seg.output_stride
        # bce-dice loss knobs (defaults preserve the symmetric unweighted loss).
        self.fg_bce_weight = getattr(seg, "bce_weight", 0.5)
        self.fg_dice_weight = getattr(seg, "dice_weight", 0.5)
        self.fg_bce_pos_weight = getattr(seg, "bce_pos_weight", None)

    def forward(self, img):
        """Forward pass returning the foreground PROBABILITY map (sigmoid applied).

        Returns a dict ``{"SegmentationHead": sigmoid(logits)}`` (mirroring
        :class:`BottomUpSegmentationLightningModule`), so the inference layers see
        probabilities. Training/validation call ``self.model`` directly instead
        (raw logits for ``compute_bce_dice_loss``).
        """
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        output = self.model(img)
        return {"SegmentationHead": torch.sigmoid(output["SegmentationHead"])}

    def training_step(self, batch, batch_idx):
        """Training step (bce-dice on the whole-frame foreground mask)."""
        X = torch.squeeze(batch["image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        X = normalize_on_gpu(X)
        pred_fg = self.model(X)["SegmentationHead"]  # logits
        loss = compute_bce_dice_loss(
            pred_fg,
            y_fg,
            bce_weight=self.fg_bce_weight,
            dice_weight=self.fg_dice_weight,
            pos_weight=self.fg_bce_pos_weight,
        )

        self.log(
            "loss", loss, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True
        )
        self._accumulate_loss(loss)
        self.log("train/fg_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step (val loss + whole-frame foreground IoU)."""
        X = torch.squeeze(batch["image"], dim=1)
        y_fg = torch.squeeze(batch["foreground_mask"], dim=1)
        X = normalize_on_gpu(X)
        pred_fg = self.model(X)["SegmentationHead"]  # logits
        val_loss = compute_bce_dice_loss(
            pred_fg,
            y_fg,
            bce_weight=self.fg_bce_weight,
            dice_weight=self.fg_dice_weight,
            pos_weight=self.fg_bce_pos_weight,
        )

        self.log(
            "val/loss",
            val_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log("val/fg_loss", val_loss, on_step=False, on_epoch=True, sync_dist=True)

        # Whole-frame foreground IoU averaged PER-SAMPLE (mean of per-image IoUs)
        # rather than pooled over the batch tensor (which over-weights large /
        # foreground-heavy images). Lightning's on_epoch aggregation then yields a
        # true mean-per-image IoU.
        pred_fg_binary = (pred_fg > 0.0).float()
        dims = (1, 2, 3)
        intersection = (pred_fg_binary * y_fg).sum(dim=dims)
        union = pred_fg_binary.sum(dim=dims) + y_fg.sum(dim=dims) - intersection
        iou = (intersection / (union + 1e-6)).mean()
        self.log("val/fg_iou", iou, on_step=False, on_epoch=True, sync_dist=True)

        # Optional mask eval (enabled by SegmentationEvaluationCallback in
        # foreground mode): semantic segmentation has ONE mask per frame (no
        # grouping), so emit the binarized whole-frame prediction and the GT
        # foreground as a single-mask pair on the SAME stride grid, appended in
        # lockstep for positional pairing by the callback.
        if self._collect_val_predictions:
            for i in range(X.shape[0]):
                pm = pred_fg_binary[i, 0].detach().cpu().numpy().astype(bool)
                gm = (y_fg[i, 0] > 0.5).detach().cpu().numpy()
                self.val_predictions.append({"masks": [pm] if pm.any() else []})
                self.val_ground_truth.append({"masks": [gm] if gm.any() else []})

    def get_visualization_data(
        self, sample, include_gt_mask: bool = False
    ) -> VisualizationData:
        """Whole-frame viz: image + predicted foreground vs GT mask overlay.

        Args:
            sample: A sample dictionary from the data pipeline.
            include_gt_mask: If True, include the ground-truth foreground mask for
                a GT-vs-prediction overlay.
        """
        ex = sample.copy()
        for k, v in ex.items():
            if isinstance(v, torch.Tensor):
                ex[k] = v.to(device=self.device)
        ex["image"] = ex["image"].unsqueeze(dim=0)

        # Run the raw model (not self.forward, which returns a sigmoid dict) so we
        # apply sigmoid exactly once for the foreground-probability overlay.
        with torch.no_grad():
            img = ex["image"].squeeze(1).to(self.device)
            img = normalize_on_gpu(img)
            preds = self.model(img)
        fg_prob = torch.sigmoid(preds["SegmentationHead"][0]).cpu().numpy()
        fg_prob = fg_prob.transpose(1, 2, 0)  # (H, W, 1)

        img_np = ex["image"][0, 0].cpu().numpy().transpose(1, 2, 0)
        gt_mask = None
        if include_gt_mask and "foreground_mask" in ex:
            gt_mask = ex["foreground_mask"].squeeze().cpu().numpy()  # (H, W)
        return VisualizationData(
            image=img_np,
            pred_confmaps=fg_prob,
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            node_names=["mask"],
            output_scale=fg_prob.shape[0] / img_np.shape[0],
            is_paired=False,
            gt_mask=gt_mask,
        )

    def visualize_example(self, sample):
        """Visualize the predicted foreground mask over the frame during training."""
        data = self.get_visualization_data(sample)
        scale = 1.0
        if data.image.shape[0] < 512:
            scale = 2.0
        if data.image.shape[0] < 256:
            scale = 4.0
        fig = plot_img(data.image, dpi=72 * scale, scale=scale)
        plot_confmaps(data.pred_confmaps, output_scale=data.output_scale)
        return fig


class _BBoxLightningModel(LightningModel):
    """Shared base of the whole-frame bounding-box detectors (``bbox_*``).

    Subclasses define the head-specific loss (``_compute_losses``) and how raw head
    outputs become the decoder's input (``_decoder_inputs``); this base owns the
    rest: the inference ``forward``, the val-time detection collection that
    ``BBoxEvaluationCallback`` scores (decoded with the same
    :class:`~sleap_nn.inference.bbox.BBoxDecoder` the predictor uses), and the
    training visualization (GT boxes green, predictions red).

    Val-time decoding keeps detections down to ``_EVAL_SCORE_THRESHOLD`` so the
    epoch-end AP sees (nearly) the whole precision-recall curve.
    """

    _EVAL_SCORE_THRESHOLD = 0.05
    # sleap-nn's default `peak_threshold`, so the viz shows what `predict` keeps.
    _VIZ_SCORE_THRESHOLD = 0.2

    def __init__(self, **kwargs):
        """Initialise the configs, the model and the decoder."""
        super().__init__(**kwargs)
        self.categories = bbox_head_categories(self.model_type, self.head_configs)
        self.decoder = BBoxDecoder.from_head_configs(
            self.model_type,
            self.head_configs,
            score_threshold=self._EVAL_SCORE_THRESHOLD,
        )
        self.node_names = ["bbox"]
        # Per-stage `[term names, on-device sum, step count]` (`_accumulate_terms`).
        self._epoch_term_sums: Dict[str, list] = {}

    def _decoder_inputs(self, raw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Raw head outputs -> the decoder's input dict (identity by default)."""
        return raw

    def _compute_losses(
        self, raw: Dict[str, torch.Tensor], batch: Dict
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """``(total_loss, {name: loss_term})`` for a batch."""
        raise NotImplementedError

    def forward(self, img):
        """Forward pass returning the decoder-ready head dict (see subclasses)."""
        img = torch.squeeze(img, dim=1).to(self.device)
        img = normalize_on_gpu(img)
        return self._decoder_inputs(self.model(img))

    def _train_input(self, X: torch.Tensor) -> torch.Tensor:
        """The normalized training batch as the model sees it (identity by default)."""
        return X

    def _forward_train_for_batch(
        self, X: torch.Tensor, batch: Dict
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Any]]:
        """Training forward of a batch (override when the head reads the targets)."""
        return self._forward_train(X)

    def _step(self, batch, stage: str):
        """``(supervised loss, raw outputs, input, backbone outputs)`` of a batch.

        The backbone outputs are returned only while distilling (training).
        """
        X = normalize_on_gpu(torch.squeeze(batch["image"], dim=1))
        backbone_outputs = None
        if stage == "train":
            X = self._train_input(X)
            raw, backbone_outputs = self._forward_train_for_batch(X, batch)
        else:
            raw = self.model(X)
        loss, terms = self._compute_losses(raw, batch)
        if stage == "train":
            self.log(
                "loss",
                loss,
                prog_bar=True,
                on_step=True,
                on_epoch=False,
                sync_dist=True,
            )
            self._accumulate_loss(loss)
        else:
            self.log(
                "val/loss",
                loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        self._accumulate_terms(stage, terms)
        return loss, raw, X, backbone_outputs

    def _accumulate_terms(self, stage: str, terms: Dict[str, torch.Tensor]):
        """Add a step's loss terms to the stage's running sum (logged per epoch).

        One on-device stack and add instead of one ``self.log`` per term per step
        (20 for a 4-layer ``bbox_detr``); ``_log_epoch_terms`` logs the means.
        """
        if not terms:
            return
        values = torch.stack([v.detach().float() for v in terms.values()])
        prev = self._epoch_term_sums.get(stage)
        if prev is None or prev[0] != list(terms):
            self._epoch_term_sums[stage] = [list(terms), values, 1]
        else:
            prev[1] = prev[1] + values
            prev[2] += 1

    def _log_epoch_terms(self, stage: str):
        """Log ``<stage>/<term>`` epoch means of the accumulated loss terms."""
        entry = self._epoch_term_sums.pop(stage, None)
        if entry is None:
            return
        names, total, count = entry
        for name, value in zip(names, total / count):
            self.log(
                f"{stage}/{name}", value, on_step=False, on_epoch=True, sync_dist=True
            )

    def on_train_epoch_end(self):
        """Log the epoch's training loss terms, then the base epoch metrics."""
        self._log_epoch_terms("train")
        super().on_train_epoch_end()

    def on_validation_epoch_start(self):
        """Reset the validation loss-term sums, then the base epoch state."""
        self._epoch_term_sums.pop("val", None)
        super().on_validation_epoch_start()

    def on_validation_epoch_end(self):
        """Log the epoch's validation loss terms, then the base epoch metrics."""
        self._log_epoch_terms("val")
        super().on_validation_epoch_end()

    def training_step(self, batch, batch_idx):
        """Training step (plus the distillation terms while distilling)."""
        loss, raw, X, backbone_outputs = self._step(batch, "train")
        return self._with_distillation(loss, X, raw, backbone_outputs, batch)

    def _with_distillation(self, loss, X, outputs, backbone_outputs, batch):
        """The loss to optimize: ``loss`` plus the box distillation terms, if any.

        Logs ``train/distill_box``, ``train/distill_feat`` (with a feature term),
        ``train/distill_teacher_boxes`` (the teacher's boxes per image used as
        targets) and ``train/distill_weight`` (``r(t)``) as epoch means; ``loss``
        (the supervised loss) is what ``loss`` / ``train/loss`` log.
        """
        distiller = self.distiller
        if distiller is None:
            return loss
        terms, n_boxes = distiller.box_loss_terms(self, X, outputs, backbone_outputs)
        r = distiller.weight(self.global_step, distiller.total_steps(self._trainer))
        self.log(
            "train/distill_sup_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        for key, value in terms.items():
            self.log(
                f"train/distill_{key}",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"train/distill_{key}_loss",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        self.log(
            "train/distill_teacher_boxes",
            n_boxes,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log("train/distill_weight", r, on_step=False, on_epoch=True)
        return distiller.combine(loss, terms, r)

    def validation_step(self, batch, batch_idx):
        """Validation step (loss terms + optional detection collection)."""
        _, raw, X, _ = self._step(batch, "val")
        if not self._collect_val_predictions:
            return
        with torch.no_grad():
            boxes, scores, classes = self.decoder(
                self._decoder_inputs(raw), img_hw=tuple(X.shape[-2:])
            )
        boxes, scores, classes = boxes.cpu(), scores.cpu(), classes.cpu()
        gt_boxes, gt_classes = batch["bboxes"].cpu(), batch["bbox_classes"].cpu()
        for i in range(X.shape[0]):
            valid = torch.isfinite(scores[i])
            n_gt = int(batch["num_instances"][i])
            self.val_predictions.append(
                {
                    "video_idx": int(batch["video_idx"][i]),
                    "frame_idx": int(batch["frame_idx"][i]),
                    "pred_bboxes": boxes[i][valid].numpy(),
                    "pred_scores": scores[i][valid].numpy(),
                    "pred_classes": classes[i][valid].numpy(),
                }
            )
            gt = {
                "video_idx": int(batch["video_idx"][i]),
                "frame_idx": int(batch["frame_idx"][i]),
                "gt_bboxes": gt_boxes[i, :n_gt].numpy(),
                "gt_classes": gt_classes[i, :n_gt].numpy(),
            }
            if "num_ignore" in batch:
                # Ignore boxes: a detection covering one is neither hit nor miss.
                n_ign = int(batch["num_ignore"][i])
                gt["gt_ignore_bboxes"] = batch["ignore_bboxes"][i, :n_ign].cpu().numpy()
            self.val_ground_truth.append(gt)

    def _viz_heatmap(self, dec_in: Dict[str, torch.Tensor]) -> Optional[np.ndarray]:
        """An ``(h, w, C)`` map to overlay in the visualization, if the style has one."""
        return None

    def get_visualization_data(self, sample) -> VisualizationData:
        """Image + GT boxes + predicted boxes (and CenterNet's center heatmap)."""
        image = sample["image"].unsqueeze(0).to(self.device)  # (1, 1, C, H, W)
        with torch.no_grad():
            dec_in = self.forward(image)
            boxes, scores, _ = self.decoder(
                dec_in,
                img_hw=tuple(image.shape[-2:]),
                score_threshold=self._VIZ_SCORE_THRESHOLD,
            )
        img = image[0, 0].cpu().numpy().transpose(1, 2, 0)
        heatmap = self._viz_heatmap(dec_in)
        if heatmap is None:
            heatmap = np.zeros((img.shape[0], img.shape[1], 1), dtype=np.float32)
        valid = torch.isfinite(scores[0]).cpu().numpy()
        n_gt = int(sample["num_instances"])
        return VisualizationData(
            image=img,
            pred_confmaps=heatmap,
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            node_names=self.node_names,
            output_scale=heatmap.shape[0] / img.shape[0],
            is_paired=False,
            gt_bboxes=sample["bboxes"][:n_gt].cpu().numpy(),
            pred_bboxes=boxes[0].cpu().numpy()[valid],
            pred_bbox_scores=scores[0].cpu().numpy()[valid],
        )

    def visualize_example(self, sample):
        """Visualize predictions during training (used with callbacks)."""
        from sleap_nn.training.utils import MatplotlibRenderer

        return MatplotlibRenderer().render(self.get_visualization_data(sample))


#: Substrings of backbone parameter names trained without weight decay: RF-DETR's
#: rule (``get_dinov2_weight_decay_rate``: norms, biases, embeddings, position
#: tables, layer-scale ``gamma``).
DETR_BACKBONE_NO_DECAY = ("gamma", "pos_embed", "rel_pos", "bias", "norm", "embeddings")


class BBoxDetrLightningModule(_BBoxLightningModel):
    """Lightning Module for the ``bbox_detr`` (RF-DETR-style set prediction) detector.

    ``forward`` returns the model's set-output dict, whose ``pred_logits`` /
    ``pred_boxes`` the ``bbox_detr`` decoder reads. Training follows RF-DETR:

    * **Loss.** The set criterion (``sleap_nn.training.detr``): Hungarian matching
      per query group, IA-BCE + L1 + GIoU on the final layer, every earlier decoder
      layer (``_<i>``) and the encoder proposals (``_enc``), all logged. Group DETR
      runs in training only (``model.train()`` puts both the head and the criterion
      in group mode). The loss is computed in float32 outside autocast. The
      normalizer (targets x groups) is averaged over ranks in training; validation
      keeps the local count (ranks may run different numbers of val batches).
    * **Targets** come from the dataset's ``SetTargetEncoder`` via
      :func:`~sleap_nn.data.bboxes.collate_set_targets`.
    * **Multi-scale.** With ``multi_scale_sizes`` set (from
      ``augmentation_config.detr``), each training batch is resized to the size
      drawn for the current optimizer step (the same on every rank).
    * **Parameter groups** (RF-DETR's ``get_param_dict``): the backbone trains at
      ``lr * encoder_lr_scale * lr_component_decay ** 2`` times its layer decay
      (``layer_decay``), the decoder at ``lr * lr_component_decay``, everything
      else at ``lr``. A backbone trained from scratch (``trains_at_base_lr``: the
      UNet) has no pretrained weights to protect, so it trains at ``lr`` too. With ``weight_decay`` set, every parameter decays except
      backbone norms, biases and embeddings (:data:`DETR_BACKBONE_NO_DECAY`), and
      backbone position embeddings / special tokens by name (timm's
      ``cls_token`` / ``reg_token``: :func:`~sleap_nn.training.optim.
      is_embedding_or_token`) or as the module declares them
      (``no_weight_decay()``).
    * ``init_weights: xavier`` is ignored: the detector has its own init.
    * Experimental, off by default: denoising queries (``detr.dn_enabled``: the
      batch's targets are passed to the head in training), a keypoint warmup
      (``detr.keypoints.kpt_warmup_epochs``: the keypoint matching cost and
      class targets are off for the first epochs; ``train/kpt_warmup_active`` is
      logged), ``SPDAdamW`` on the pretrained encoder, and Gram anchoring of the
      encoder (``trainer_config.gram_anchoring``; ``train/gram_loss`` and
      ``train/gram_raw`` are logged).

    EMA, gradient clipping, precision and the LR schedule are the trainer's
    (``trainer_config.ema`` / ``gradient_clip_val`` / ``precision`` /
    ``lr_scheduler``).

    Attributes:
        criterion: The :class:`~sleap_nn.training.detr.SetCriterion`.
        lr_component_decay: RF-DETR's ``lr_component_decay``.
        multi_scale_sizes: Per-batch training sizes, or ``None`` (set by
            ``get_lightning_model_from_config``).
        kpt_warmup_epochs: Epochs of keypoint warmup (``0``: none).
    """

    multi_scale_sizes: Optional[List[Tuple[int, int]]] = None

    def __init__(self, **kwargs):
        """Initialise the configs, the model, the decoder and the criterion."""
        if kwargs.get("init_weights") == "xavier":
            logger.warning(
                "bbox_detr models keep their own (RF-DETR) initialization; "
                "init_weights: xavier is ignored."
            )
            kwargs["init_weights"] = "default"
        super().__init__(**kwargs)
        detr = self.head_configs.bbox_detr.detr
        self.criterion = build_set_criterion(detr, num_classes=len(self.categories))
        self.lr_component_decay = float(
            OmegaConf.select(detr, "lr_component_decay", default=0.7)
            if OmegaConf.is_config(detr)
            else getattr(detr, "lr_component_decay", 0.7)
        )
        keypoints = (
            OmegaConf.select(detr, "keypoints", default=None)
            if OmegaConf.is_config(detr)
            else getattr(detr, "keypoints", None)
        )
        warmup = (
            OmegaConf.select(keypoints, "kpt_warmup_epochs", default=0)
            if OmegaConf.is_config(keypoints)
            else getattr(keypoints, "kpt_warmup_epochs", 0)
        )
        self.kpt_warmup_epochs = int(warmup or 0)
        self._sync_kpt_warmup(0)

    def _sync_kpt_warmup(self, epoch: int) -> None:
        """Turn the keypoint matching cost and class targets off during warmup."""
        in_warmup = epoch < self.kpt_warmup_epochs
        self.criterion.kpt_warmup_active = in_warmup
        self.criterion.matcher.kpt_matching_active = not in_warmup

    def on_train_epoch_start(self):
        """Base epoch setup, then the keypoint warmup state of this epoch."""
        super().on_train_epoch_start()
        if self.kpt_warmup_epochs > 0:
            self._sync_kpt_warmup(int(self.current_epoch))

    def on_train_epoch_end(self):
        """Log the keypoint warmup state (when used), then the base epoch logs."""
        if self.kpt_warmup_epochs > 0:
            self.log(
                "train/kpt_warmup_active",
                float(self.criterion.kpt_warmup_active),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        super().on_train_epoch_end()

    def _forward_train_for_batch(
        self, X: torch.Tensor, batch: Dict
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Any]]:
        """Training forward; passes the targets to the head for denoising queries.

        Returns the backbone outputs too while distilling or Gram anchoring.
        """
        dn = bool(getattr(self.model.detr, "dn_enabled", False))
        if not dn and self.gram_anchor is None:
            return self._forward_train(X)
        targets = collate_set_targets(batch) if dn else None
        if self.distiller is None and self.gram_anchor is None:
            return self.model(X, detr_targets=targets), None
        return self.model(X, return_backbone_outputs=True, detr_targets=targets)

    def training_step(self, batch, batch_idx):
        """Training step, plus the distillation and Gram-anchoring terms when on."""
        loss, raw, X, backbone_outputs = self._step(batch, "train")
        total = self._with_distillation(loss, X, raw, backbone_outputs, batch)
        if self.gram_anchor is not None and backbone_outputs:
            gram_raw = self.gram_anchor.compute_loss(
                backbone_outputs[-1],
                X,
                normalize_fn=getattr(self.model.backbone, "_normalize", None),
            )
            gram_loss = self.gram_anchor.weight * gram_raw
            total = total + gram_loss
            for key, value in (("gram_loss", gram_loss), ("gram_raw", gram_raw)):
                self.log(
                    f"train/{key}",
                    value.detach(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        return total

    def _train_input(self, X: torch.Tensor) -> torch.Tensor:
        """Resize the batch to this step's multi-scale size (if on)."""
        if not self.multi_scale_sizes:
            return X
        return resize_batch(X, batch_scale(self.global_step, self.multi_scale_sizes))

    def _compute_losses(self, raw, batch):
        targets = collate_set_targets(batch)
        device = raw["pred_logits"].device
        num_boxes = self.criterion.num_boxes(
            targets, device, distributed=self.criterion.training
        )
        with torch.autocast(device_type=device.type, enabled=False):
            losses = self.criterion(_float_outputs(raw), targets, num_boxes=num_boxes)
            loss = self.criterion.total_loss(losses)
        return loss, losses

    def _rfdetr_param_groups(self) -> List[Dict[str, Any]]:
        """``{"params", "lr", "name"}`` groups: base, decoder, backbone (by depth)."""
        component = self.lr_component_decay
        backbone = self.model.backbone
        decoder_ids = {id(p) for p in self.model.detr.decoder.parameters()}
        backbone_lr = self.lr * (self.encoder_lr_scale or 1.0) * component**2

        backbone_groups = None
        groups_fn = getattr(backbone, "encoder_param_groups", None)
        if getattr(backbone, "trains_at_base_lr", False):
            if (self.encoder_lr_scale not in (None, 1.0)) or self.layer_decay:
                logger.warning(
                    "trainer_config.optimizer.encoder_lr_scale / layer_decay apply to "
                    "pretrained backbones only; this bbox_detr backbone trains at the "
                    "base learning rate."
                )
            backbone_groups = []
        elif groups_fn is not None:
            backbone_groups = groups_fn(
                backbone_lr, encoder_lr_scale=1.0, layer_decay=self.layer_decay
            )
        if backbone_groups is None:
            if self.layer_decay:
                logger.warning(
                    "trainer_config.optimizer.layer_decay: this bbox_detr backbone "
                    "has no layers to decay; it trains at one learning rate."
                )
            params = [p for p in backbone.parameters() if p.requires_grad]
            backbone_groups = (
                [{"params": params, "lr": backbone_lr, "name": "backbone"}]
                if params
                else []
            )
        else:
            backbone_groups = [
                {**g, "name": "backbone/" + str(g.get("name", i))}
                for i, g in enumerate(backbone_groups)
            ]
        in_backbone = {id(p) for g in backbone_groups for p in g["params"]}

        base, decoder = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in in_backbone:
                continue
            (decoder if id(p) in decoder_ids else base).append(p)
        groups = [{"params": base, "lr": self.lr, "name": "base"}]
        if decoder:
            groups.append(
                {"params": decoder, "lr": self.lr * component, "name": "decoder"}
            )
        return groups + backbone_groups

    def _trainable_param_groups(self):
        """RF-DETR's learning-rate groups (see the class docstring)."""
        return self._rfdetr_param_groups()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """The optimizer with RF-DETR's weight-decay rule when ``weight_decay`` is set."""
        if self.weight_decay is None:
            return super()._build_optimizer()
        optimizers = OPTIMIZERS
        if self.optimizer not in optimizers:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}; expected one of "
                f"{list(optimizers)}."
            )
        name_of = {id(p): n for n, p in self.named_parameters()}
        backbone_ids = {id(p) for p in self.model.backbone.parameters()}
        declared = no_weight_decay_names(self)
        wd = float(self.weight_decay)
        params = []
        for group in self._trainable_param_groups():
            rest = {k: v for k, v in group.items() if k != "params"}
            group_name = rest.pop("name")
            decay, no_decay = [], []
            for p in group["params"]:
                name = name_of.get(id(p), "")
                exempt = id(p) in backbone_ids and (
                    any(key in name for key in DETR_BACKBONE_NO_DECAY)
                    or is_embedding_or_token(name)
                    or any(name == n or name.startswith(n + ".") for n in declared)
                )
                (no_decay if exempt else decay).append(p)
            for half, half_wd, suffix in (
                (decay, wd, "decay"),
                (no_decay, 0.0, "no_decay"),
            ):
                if half:
                    params.append(
                        {
                            **rest,
                            "params": half,
                            "weight_decay": half_wd,
                            "name": f"{group_name}/{suffix}",
                        }
                    )
        kwargs: Dict[str, Any] = dict(lr=self.lr, amsgrad=self.amsgrad, weight_decay=wd)
        if self.optimizer == "SPDAdamW":
            params = self._spd_param_groups(params, kwargs)
        return optimizers[self.optimizer](params, **kwargs)


def _float_outputs(outputs):
    """A set-output dict (nested lists/dicts of tensors) with half floats as float32."""
    if isinstance(outputs, torch.Tensor):
        half = outputs.dtype in (torch.float16, torch.bfloat16)
        return outputs.float() if half else outputs
    if isinstance(outputs, dict):
        return {k: _float_outputs(v) for k, v in outputs.items()}
    if isinstance(outputs, (list, tuple)):
        return [_float_outputs(v) for v in outputs]
    return outputs


class BBoxCenterNetLightningModule(_BBoxLightningModel):
    """Lightning Module for the ``bbox_centernet`` (CenterNet-style) detector.

    Three heads at one stride -- a per-category center heatmap (logits), box size
    (grid cells) and sub-cell center offset -- trained with CenterNet's objective:
    the penalty-reduced focal loss on the heatmap (normalized by the number of
    objects) plus L1 on size and offset at the center cells, weighted by the heads'
    ``loss_weight`` (CenterNet's 1 / 0.1 / 1 by default). ``forward`` returns the
    heatmap as probabilities (sigmoid applied) for the decoder, mirroring
    :class:`SemanticSegmentationLightningModule`.
    """

    def __init__(self, **kwargs):
        """Initialise the configs, the model and the loss knobs."""
        super().__init__(**kwargs)
        cfg = self.head_configs.bbox_centernet
        self.focal_alpha = float(cfg.center.focal_alpha)
        self.focal_beta = float(cfg.center.focal_beta)
        self.center_weight = float(cfg.center.loss_weight)
        self.size_weight = float(cfg.size.loss_weight)
        self.offset_weight = float(cfg.offset.loss_weight)
        # Focal-loss prior-probability bias init (RetinaNet / CenterNet): start the
        # heatmap near p=0.1 instead of 0.5 so >99%-background targets do not
        # swamp the first steps (see `CentroidLightningModule`).
        bias_value = -math.log((1.0 - 0.1) / 0.1)
        for head, head_layer in zip(self.model.heads, self.model.head_layers):
            if head.name == "BBoxCenterHead":
                nn.init.constant_(getattr(head_layer, head.name)[0].bias, bias_value)

    def _decoder_inputs(self, raw):
        """Sigmoid the center heatmap; size/offset pass through."""
        out = dict(raw)
        out["BBoxCenterHead"] = torch.sigmoid(raw["BBoxCenterHead"])
        return out

    def _viz_heatmap(self, dec_in):
        heatmap = dec_in["BBoxCenterHead"][0].max(dim=0, keepdim=True).values
        return heatmap.cpu().numpy().transpose(1, 2, 0)

    def _compute_losses(self, raw, batch):
        # `BBoxDataset` targets are (B, C, h, w) -- no n_samples axis to squeeze.
        # (Squeezing dim 1 of a 1-class target would broadcast it against the
        # (B, 1, h, w) logits into a (B, B, h, w) cross-sample loss.)
        heatmap_target = batch["center_heatmap"]
        reg_mask = batch["reg_mask"]
        center_loss = compute_centernet_focal_loss(
            raw["BBoxCenterHead"],
            heatmap_target,
            alpha=self.focal_alpha,
            beta=self.focal_beta,
        )
        size_loss = compute_masked_l1(
            raw["BBoxSizeHead"], batch["size_target"], reg_mask
        )
        offset_loss = compute_masked_l1(
            raw["BBoxOffsetHead"], batch["offset_target"], reg_mask
        )
        loss = (
            self.center_weight * center_loss
            + self.size_weight * size_loss
            + self.offset_weight * offset_loss
        )
        return loss, {
            "center_loss": center_loss,
            "size_loss": size_loss,
            "offset_loss": offset_loss,
        }


class BBoxSSDLightningModule(_BBoxLightningModel):
    """Lightning Module for the ``bbox_ssd`` (SSD-style, anchor-based) detector.

    One multi-scale head predicts, per anchor of every pyramid level, class logits
    (background first) and SSD box deltas. Trained with SSD's multibox loss: softmax
    cross-entropy over positives plus the hardest ``neg_pos_ratio`` background
    anchors per positive, and smooth-L1 on the positives' deltas
    (:func:`~sleap_nn.training.losses.compute_ssd_loss`). ``forward`` returns the
    raw ``SSDHead`` tensor; the decoder applies the softmax.
    """

    def __init__(self, **kwargs):
        """Initialise the configs, the model and the loss knobs."""
        super().__init__(**kwargs)
        ssd = self.head_configs.bbox_ssd.ssd
        self.neg_pos_ratio = float(ssd.neg_pos_ratio)
        self.box_weight = float(ssd.loss_weight)

    def _compute_losses(self, raw, batch):
        loss, cls_loss, box_loss = compute_ssd_loss(
            raw["SSDHead"],
            batch["ssd_cls_target"],
            batch["ssd_box_target"],
            neg_pos_ratio=self.neg_pos_ratio,
            box_weight=self.box_weight,
        )
        return loss, {"cls_loss": cls_loss, "box_loss": box_loss}
