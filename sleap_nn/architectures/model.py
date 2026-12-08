"""This module defines the main SLEAP model class for defining a trainable model.

This is a higher level wrapper around `nn.Module` that holds all the configuration
parameters required to construct the actual model. This allows for easy querying of the
model configuration without actually instantiating the model itself.
"""

import contextlib
import inspect
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
from omegaconf.dictconfig import DictConfig
from torch import nn
import math
from loguru import logger
from sleap_nn.architectures.heads import (
    Head,
    CentroidConfmapsHead,
    SingleInstanceConfmapsHead,
    CenteredInstanceConfmapsHead,
    MultiInstanceConfmapsHead,
    PartAffinityFieldsHead,
    ClassMapsHead,
    ClassVectorsHead,
    OffsetRefinementHead,
    SegmentationHead,
    InstanceCenterHead,
    CenterOffsetHead,
    EmbeddingHead,
    BBoxCenterHead,
    BBoxSizeHead,
    BBoxOffsetHead,
    MultiScaleHead,
    SSDHead,
    default_embedding_pool,
    embedding_encoder_is_frozen,
)
from sleap_nn.architectures.common import run_encoder
from sleap_nn.architectures.unet import UNet
from sleap_nn.architectures.probpose import (
    ChiralityHead,
    ProbPoseHead,
    apply_view_factored_chirality_swap,
    window_soft_argmax_static,
)
from sleap_nn.architectures.simcc_head import (
    ProbPoseSimCCHead,
    SimCC1DHead,
    SimCCDecodeStatic,
    SimCCSpec,
)
from sleap_nn.architectures.vit_neck import ImCorrRefinementHead
from sleap_nn.architectures.convnext import ConvNextWrapper
from sleap_nn.architectures.swint import SwinTWrapper
from sleap_nn.architectures.pretrained import PretrainedBackbone
from sleap_nn.architectures.detr import (
    DETR_BACKBONES,
    build_bbox_detr_head,
    build_detr_backbone,
)
import torchvision.transforms.v2.functional as F
from sleap_nn.config.model_config import DEFAULT_BBOX_CATEGORY, ssd_level_strides

# Backbones whose pooling ("same" padding) and decoder skip resizes decide their
# padding from the frame size in Python: a trace freezes those decisions.
_STRIDE_PADDED_BACKBONES = ("unet", "convnext", "swint", "pretrained")


_PAD_EAGER_LIKE_EXPORT = False
_CHIRALITY_PRIOR_LOCAL = threading.local()


@contextlib.contextmanager
def chirality_prior_context(
    prior: Optional[Union[str, torch.Tensor]],
):
    """Set thread-local default ``chirality_prior`` for eval-time view-factored swaps.

    Allows inference layers calling ``TorchBackend(model)(x)`` to govern
    :meth:`Model.forward`'s view-factored bilateral permutation without altering
    the single-tensor backend protocol. An explicit ``chirality_prior`` argument
    passed directly to :meth:`Model.forward` always takes precedence.
    """
    previous = getattr(_CHIRALITY_PRIOR_LOCAL, "prior", None)
    _CHIRALITY_PRIOR_LOCAL.prior = prior
    try:
        yield
    finally:
        _CHIRALITY_PRIOR_LOCAL.prior = previous


def _drop_training_only_dataset_residual_keys(
    module: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    prefix: str,
    *_args,
) -> None:
    """Drop training-only ``dataset_residual_head.*`` keys when the module has none."""
    if getattr(module, "dataset_residual_head", None) is not None:
        return
    head_prefix = f"{prefix}dataset_residual_head."
    for k in [k for k in state_dict if k.startswith(head_prefix)]:
        state_dict.pop(k, None)


@contextlib.contextmanager
def padded_like_export():
    """Run eager forwards with the input padding an exported graph applies.

    A parity check of an exported graph against the eager model (``export_to_onnx(
    numerical_check=True)``) runs its reference forward inside this, so both pad.
    """
    global _PAD_EAGER_LIKE_EXPORT
    previous, _PAD_EAGER_LIKE_EXPORT = _PAD_EAGER_LIKE_EXPORT, True
    try:
        yield
    finally:
        _PAD_EAGER_LIKE_EXPORT = previous


def _pad_to_stride_traced(x: torch.Tensor, max_stride: int) -> torch.Tensor:
    """Zero-pad ``x`` at the bottom and right to a multiple of ``max_stride``.

    The traced counterpart of the checkpoint pipeline's ``apply_pad_to_stride``. The
    pad amounts are shape arithmetic with no Python branch, so a traced graph (ONNX,
    TensorRT) keeps them dependent on the frame size: every pooling layer then sees
    a size divisible by its stride, where the padding decisions frozen at trace time
    are right. The pad is zero, and the values unchanged, for frames that are already
    a multiple of ``max_stride``.

    Computed via integer ceiling division (``ceil(n / s) * s - n``) rather than
    modulo: TensorRT 11's Myelin shape solver loses the non-negative lower bound
    through ONNX ``Mod`` when ``x`` already comes from an in-graph resize
    (``input_scale != 1.0``), causing ``up_interpolate=True`` decoder ``Resize``
    nodes to fail engine compilation with a negative-dimension error.
    """
    h, w = x.shape[-2], x.shape[-1]
    pad_h = ((h + (max_stride - 1)) // max_stride) * max_stride - h
    pad_w = ((w + (max_stride - 1)) // max_stride) * max_stride - w
    return torch.nn.functional.pad(x, (0, pad_w, 0, pad_h))


def _pad_prompt_to_stride_traced(
    prompt: torch.Tensor,
    image: torch.Tensor,
    max_stride: int,
    token_stride: Optional[int] = None,
) -> torch.Tensor:
    """Pad a spatial prompt like its (unpadded) ``image``, in a traced graph.

    A prompt of the image's size is padded to ``max_stride``
    (:func:`_pad_to_stride_traced`). A smaller prompt is on the token grid (a
    token-space prompt, ``image / token_stride``, which the export of a
    ``TokenSpacePromptAdapter`` model takes): it is padded to the matching multiple
    of its grid, ``max_stride / token_stride``, so it stays the padded image's
    token grid. A prompt on neither grid is padded by its own ratio to the image.

    Args:
        prompt: ``(B, C_prompt, H, W)`` prompt.
        image: The image the prompt belongs to, before padding.
        max_stride: The stride the image is padded to.
        token_stride: The backbone's token stride; ``None`` if it has no token grid.
    """
    if prompt.shape[-2] >= image.shape[-2] and prompt.shape[-1] >= image.shape[-1]:
        return _pad_to_stride_traced(prompt, max_stride)
    # Token-grid prompts are exported at a static size.
    image_hw = [int(n) for n in image.shape[-2:]]
    prompt_hw = [int(n) for n in prompt.shape[-2:]]
    ratio = max(1, image_hw[0] // max(1, prompt_hw[0]))
    if token_stride and all(
        p in (n // token_stride, math.ceil(n / token_stride))
        for p, n in zip(prompt_hw, image_hw)
    ):
        # The ratio is not the stride for an image that does not tile the grid.
        ratio = int(token_stride)
    return _pad_to_stride_traced(prompt, max(1, max_stride // ratio))


def get_backbone(
    backbone: str, backbone_config: DictConfig, spatial_heads: bool = False
) -> nn.Module:
    """Get a backbone model `nn.Module` based on the provided name.

    This function returns an instance of a PyTorch `nn.Module`
    corresponding to the given backbone name.

    Args:
        backbone (str): Name of the backbone. Supported values are 'unet',
            'convnext', 'swint', and 'pretrained' (external HuggingFace backbone).
        backbone_config (DictConfig): A config for the backbone.
        spatial_heads (bool): Whether the model has a spatial head (confidence
            maps, PAFs, segmentation, ...). Only the `pretrained` backbone reads
            it: under `mode: auto` a plain ViT then gets its feature-pyramid neck
            and decoder instead of staying encoder-only. Training setup records
            the resolved mode in the config (`check_output_strides`); this covers
            a `Model` built from a config that did not go through it.

    Returns:
        nn.Module: An instance of the requested backbone model.

    Raises:
        KeyError: If the provided backbone name is not one of the supported values.
    """
    backbones = {
        "unet": UNet,
        "convnext": ConvNextWrapper,
        "swint": SwinTWrapper,
        "pretrained": PretrainedBackbone,
    }

    if backbone in DETR_BACKBONES and backbone not in backbones:
        message = f"The {backbone} backbone is only supported for bbox_detr models."
        logger.error(message)
        raise KeyError(message)
    if backbone not in backbones:
        message = f"Unsupported backbone: {backbone}. Supported backbones are: {', '.join(backbones.keys())}"
        logger.error(message)
        raise KeyError(message)

    if backbone == "pretrained":
        return PretrainedBackbone.from_config(
            backbone_config, spatial_heads=spatial_heads
        )
    return backbones[backbone].from_config(backbone_config)


def _make_head(head_cls: type, leaf, path: str) -> Head:
    """``head_cls(**leaf)``, refusing keys the head does not take.

    Inference reads saved configs without the schema, so a key from another
    sleap-nn build would otherwise end in a bare ``TypeError`` ("unexpected
    keyword argument").

    Args:
        head_cls: The `Head` class.
        leaf: Its config leaf (``model_config.head_configs.<type>.<head>``).
        path: The leaf's path below ``model_config.head_configs``, for the
            message.
    """
    params = inspect.signature(head_cls.__init__).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    unknown = [k for k in leaf.keys() if k not in params or k == "self"]
    if unknown and not takes_any:
        message = (
            f"`model_config.head_configs.{path}` has option(s) this version of "
            f"sleap-nn does not know: {unknown}. The config was probably saved by "
            "another sleap-nn build; remove those keys if they are off (their "
            "default), or use the build that trained the model. See 'Configs saved "
            "by other builds' in docs/guides/upgrading-0.4.md."
        )
        logger.error(message)
        raise ValueError(message)
    return head_cls(**leaf)


def get_head(model_type: str, head_config: DictConfig) -> Head:
    """Get a head `nn.Module` based on the provided name.

    This function returns an instance of a PyTorch `nn.Module`
    corresponding to the given head name.

    Args:
        model_type (str): Name of the head. Supported values are
            - 'single_instance'
            - 'centroid'
            - 'centered_instance'
            - 'bottomup'
            - 'multi_class_bottomup'
            - 'multi_class_topdown'
            - 'bottomup_segmentation'
            - 'centered_instance_segmentation'
            - 'embedding'
            - 'bbox_centernet'
            - 'bbox_ssd'
            ('bbox_detr' has no `Head`; `Model` builds its detector directly.)
        head_config (DictConfig): A config for the head.

    Returns:
        nn.Module: An instance of the requested head.
    """
    heads = []
    if model_type == "single_instance":
        heads.append(
            _make_head(
                SingleInstanceConfmapsHead,
                head_config.confmaps,
                f"{model_type}.confmaps",
            )
        )

    elif model_type == "centered_instance":
        heads.append(
            _make_head(
                CenteredInstanceConfmapsHead,
                head_config.confmaps,
                f"{model_type}.confmaps",
            )
        )

    elif model_type == "centroid":
        heads.append(
            _make_head(
                CentroidConfmapsHead, head_config.confmaps, f"{model_type}.confmaps"
            )
        )

    elif model_type == "bottomup":
        heads.append(
            _make_head(
                MultiInstanceConfmapsHead,
                head_config.confmaps,
                f"{model_type}.confmaps",
            )
        )
        heads.append(
            _make_head(PartAffinityFieldsHead, head_config.pafs, f"{model_type}.pafs")
        )

    elif model_type == "multi_class_bottomup":
        heads.append(
            _make_head(
                MultiInstanceConfmapsHead,
                head_config.confmaps,
                f"{model_type}.confmaps",
            )
        )
        heads.append(
            _make_head(
                ClassMapsHead, head_config.class_maps, f"{model_type}.class_maps"
            )
        )

    elif model_type == "multi_class_topdown":
        heads.append(
            _make_head(
                CenteredInstanceConfmapsHead,
                head_config.confmaps,
                f"{model_type}.confmaps",
            )
        )
        heads.append(
            _make_head(
                ClassVectorsHead,
                head_config.class_vectors,
                f"{model_type}.class_vectors",
            )
        )

    elif model_type == "bottomup_segmentation":
        # SegmentationHead takes only output_stride/loss_weight; the leaf's other
        # fields (bce/dice/pos_weight loss knobs, target_maxpool) are training/data
        # concerns consumed by the LightningModule + dataset, not the head arch.
        seg = head_config.segmentation
        heads.append(
            SegmentationHead(
                output_stride=seg.output_stride, loss_weight=seg.loss_weight
            )
        )
        heads.append(
            _make_head(InstanceCenterHead, head_config.center, f"{model_type}.center")
        )
        heads.append(
            _make_head(CenterOffsetHead, head_config.offsets, f"{model_type}.offsets")
        )

    elif model_type == "centered_instance_segmentation":
        # Top-down crop-centered segmentation: a lone foreground-mask head on a
        # centroid crop (the centered instance). `anchor_part` lives in the head
        # leaf but is a data-pipeline concern, not a SegmentationHead argument.
        seg = head_config.segmentation
        heads.append(
            SegmentationHead(
                output_stride=seg.output_stride, loss_weight=seg.loss_weight
            )
        )

    elif model_type == "semantic_segmentation":
        # Whole-frame semantic segmentation: a lone foreground-mask head on the
        # full frame (no crop, no center/offset, no grouping). Only output_stride /
        # loss_weight are head args; the leaf's loss/target knobs are consumed
        # downstream (LightningModule loss + dataset target), not by the head.
        seg = head_config.segmentation
        heads.append(
            SegmentationHead(
                output_stride=seg.output_stride, loss_weight=seg.loss_weight
            )
        )

    elif model_type == "embedding":
        # Lone pooled head (crop -> vector). The `objective` block lives in the head
        # leaf but is consumed by the LightningModule, not the head module.
        emb = head_config.embedding
        heads.append(
            EmbeddingHead(
                embedding_dim=emb.embedding_dim,
                num_fc_layers=emb.num_fc_layers,
                num_fc_units=emb.num_fc_units,
                pool=emb.pool,
                normalize=emb.normalize,
                output_stride=emb.output_stride,
            )
        )

    elif model_type == "bbox_centernet":
        # CenterNet-style detector: center heatmap + size + offset at one stride.
        # The leaves' target knobs (sigma, min_overlap, focal exponents) are read
        # by the dataset/LightningModule, not the heads.
        missing = [k for k in ("center", "size", "offset") if head_config[k] is None]
        if missing:
            message = (
                f"model_config.head_configs.bbox_centernet is missing {missing}; "
                "the center, size and offset heads are all required."
            )
            logger.error(message)
            raise ValueError(message)
        center = head_config.center
        heads.append(
            BBoxCenterHead(
                categories=list(center.categories or [DEFAULT_BBOX_CATEGORY]),
                output_stride=center.output_stride,
                loss_weight=center.loss_weight,
            )
        )
        heads.append(_make_head(BBoxSizeHead, head_config.size, f"{model_type}.size"))
        heads.append(
            _make_head(BBoxOffsetHead, head_config.offset, f"{model_type}.offset")
        )

    elif model_type == "bbox_ssd":
        # SSD-style detector: one multi-scale anchor head over the pyramid levels.
        ssd = head_config.ssd
        heads.append(
            SSDHead(
                categories=list(ssd.categories or [DEFAULT_BBOX_CATEGORY]),
                anchors_per_location=len(ssd.anchor_scales) * len(ssd.aspect_ratios),
                output_strides=ssd_level_strides(ssd),
                head_channels=ssd.head_channels,
                head_convs=ssd.head_convs,
                loss_weight=ssd.loss_weight,
            )
        )

    else:
        message = f"{model_type} is not a defined model type. Please choose one of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`, `bottomup_segmentation`, `centered_instance_segmentation`, `semantic_segmentation`, `embedding`, `bbox_centernet`, `bbox_ssd`."
        logger.error(message)
        raise Exception(message)

    return heads


class Model(nn.Module):
    """Model creates a model consisting of a backbone and head.

    Attributes:
        backbone_type: Backbone type. One of `unet`, `convnext`, `swint`, and
            `pretrained` (external HuggingFace backbone).
        backbone_config: An `DictConfig` configuration dictionary for the model backbone.
        head_configs: An `DictConfig` configuration dictionary for the model heads.
        model_type: Type of the model. One of `single_instance`, `centered_instance`, `centroid`, `bottomup`, `multi_class_bottomup`, `multi_class_topdown`.

    A `bbox_detr` model has no `Head`s: its backbone is a DETR backbone
    (`sleap_nn.architectures.detr.build_detr_backbone`, returning tapped token maps)
    and everything after it is `self.detr` (a `BBoxDetrHead`), whose output dict
    (`pred_logits`, `pred_boxes`, `aux_outputs`, `enc_outputs`) `forward` returns.
    """

    def __init__(
        self,
        backbone_type: str,
        backbone_config: DictConfig,
        head_configs: DictConfig,
        model_type: str,
    ) -> None:
        """Initialize the backbone and head based on the backbone_config."""
        super().__init__()
        self.backbone_type = backbone_type
        self.backbone_config = backbone_config
        self.head_configs = head_configs
        self.model_type = model_type

        if model_type == "bbox_detr":
            self.heads = []
            self.head_layers = nn.ModuleList([])
            self.backbone = build_detr_backbone(backbone_type, backbone_config)
            self.detr = build_bbox_detr_head(
                head_configs.detr,
                in_channels=self.backbone.out_channels * self.backbone.num_taps,
            )
            return

        self.heads = get_head(model_type, self.head_configs)
        for head in self.heads:
            if isinstance(head, EmbeddingHead) and head.pool is None:
                # An unset pool means "the default for this backbone". Training
                # setup writes the resolved value into the saved config
                # (`check_output_strides`); this covers a model built from a config
                # that did not go through it.
                head.pool = default_embedding_pool(
                    embedding_encoder_is_frozen(
                        backbone_type, backbone_config, head_configs.embedding
                    )
                )

        output_strides = []
        for head_type in head_configs:
            head_config = head_configs[head_type]
            output_strides.append(head_config.output_stride)

        min_output_stride = min(output_strides)
        min_output_stride = min(min_output_stride, self.backbone_config.output_stride)

        self.backbone = get_backbone(
            self.backbone_type,
            backbone_config,
            spatial_heads=any(
                not isinstance(head, (ClassVectorsHead, EmbeddingHead))
                for head in self.heads
            ),
        )

        # Kernel size of the spatial heads' output conv: 1 unless the backbone's
        # decoder asks for more (a pretrained ViT's `vit_decoder: simple`).
        head_kernel_size = int(getattr(self.backbone, "head_kernel_size", 1))
        simcc_spec: Optional[SimCCSpec] = getattr(self.backbone, "simcc_spec", None)
        self.head_layers = nn.ModuleList([])
        for head in self.heads:
            if (
                simcc_spec is not None
                and self.model_type == "centered_instance"
                and isinstance(head, CenteredInstanceConfmapsHead)
            ):
                # SimCC-1D replaces the 2D confmap output conv while keeping
                # `self.heads` metadata intact for channel/node-name lookup.
                self.head_layers.append(nn.Identity())
                continue
            if isinstance(head, MultiScaleHead):
                # One input per pyramid level. `decoder_stride_to_filters` covers
                # the decoder outputs and the bottleneck (the decoder's input).
                stride_to_filters = self.backbone.decoder_stride_to_filters
                absent = [s for s in head.output_strides if s not in stride_to_filters]
                if absent:
                    message = (
                        f"Head '{head.name}' reads strides {head.output_strides}, but "
                        f"backbone '{self.backbone_type}' produces strides "
                        f"{sorted(stride_to_filters)}; {absent} are missing. Lower "
                        f"the head's levels or raise the backbone's max_stride."
                    )
                    logger.error(message)
                    raise ValueError(message)
                self.head_layers.append(
                    head.make_head(
                        x_in=[int(stride_to_filters[s]) for s in head.output_strides]
                    )
                )
                continue
            if isinstance(head, (ClassVectorsHead, EmbeddingHead)):
                in_channels = int(self.backbone.middle_blocks[-1].filters)
                head_kwargs = {}
            else:
                stride_to_filters = self.backbone.decoder_stride_to_filters
                if head.output_stride not in stride_to_filters:
                    # An encoder-only backbone (e.g. an isotropic ViT like DINOv2
                    # under mode="auto") has no spatial decoder, so a spatial head
                    # has no feature map to bind to. Surface an actionable error
                    # instead of a bare KeyError.
                    produced = sorted(stride_to_filters) or "[] (encoder-only)"
                    message = (
                        f"Head '{head.name}' needs a spatial feature at "
                        f"output_stride {head.output_stride}, but backbone "
                        f"'{self.backbone_type}' produces strides {produced}. An "
                        f"encoder-only backbone supports only pooled heads "
                        f"(class-vectors); use a hierarchical backbone or "
                        f"mode='decoder' for spatial heads."
                    )
                    logger.error(message)
                    raise ValueError(message)
                in_channels = stride_to_filters[head.output_stride]
                head_kwargs = {"kernel_size": head_kernel_size}
            self.head_layers.append(head.make_head(x_in=in_channels, **head_kwargs))

        # Auxiliary centered-instance heads (`probpose_head`, `imcorr_head`,
        # `chirality_head`, optional `simcc_head`): built after `head_layers`,
        # so a model with all of them off draws the exact same weights as before.
        self.simcc_head: Optional[SimCC1DHead] = None
        self.simcc_decode: Optional[SimCCDecodeStatic] = None
        self.simcc_spec: Optional[SimCCSpec] = simcc_spec
        self.probpose_head: Optional[Union[ProbPoseHead, ProbPoseSimCCHead]] = None
        self._probpose_stride: Optional[int] = None
        self._confmap_stride: Optional[int] = None
        self.imcorr_head: Optional[ImCorrRefinementHead] = None
        self.chirality_head: Optional[ChiralityHead] = None
        self.chirality_view_factored: bool = False
        self.register_buffer("chirality_flip_idx", None, persistent=False)
        if self.model_type == "centered_instance":
            for head in self.heads:
                if not isinstance(head, CenteredInstanceConfmapsHead):
                    continue
                in_ch = int(self.backbone.decoder_stride_to_filters[head.output_stride])
                self._confmap_stride = int(head.output_stride)
                if simcc_spec is not None:
                    if getattr(head, "imcorr_head", False):
                        logger.warning(
                            "imcorr_head refines confidence-map peaks; ignored with "
                            "a SimCC vit_decoder."
                        )
                    tok_stride = int(getattr(self.backbone, "token_stride", 16))
                    feat_hw = simcc_spec.feat_hw(tok_stride)
                    self.simcc_head = SimCC1DHead(
                        in_channels=in_ch,
                        num_nodes=head.channels,
                        feat_hw=feat_hw,
                        img_hw=simcc_spec.img_hw,
                        kp_channels=simcc_spec.kp_channels,
                        split_ratio=simcc_spec.split_ratio,
                    )
                    self.simcc_decode = SimCCDecodeStatic(
                        img_hw=simcc_spec.img_hw,
                        split_ratio=simcc_spec.split_ratio,
                    )
                    self.simcc_decode.set_target_sigma(
                        float(head.sigma) * simcc_spec.split_ratio
                    )
                    if getattr(head, "probpose_head", False):
                        self.probpose_head = ProbPoseSimCCHead(
                            in_channels=in_ch,
                            num_nodes=head.channels,
                            feat_hw=feat_hw,
                            img_hw=simcc_spec.img_hw,
                            split_ratio=simcc_spec.split_ratio,
                            predict_eoks=bool(
                                getattr(head, "probpose_eoks_head", False)
                            ),
                        )
                        self._probpose_stride = int(head.output_stride)
                else:
                    if getattr(head, "probpose_head", False):
                        self.probpose_head = ProbPoseHead(
                            in_channels=in_ch,
                            num_nodes=head.channels,
                            predict_eoks=bool(
                                getattr(head, "probpose_eoks_head", False)
                            ),
                        )
                        self._probpose_stride = int(head.output_stride)
                    if getattr(head, "imcorr_head", False):
                        detail_net = getattr(self.backbone, "vit_detail_skip_net", None)
                        if detail_net is not None:
                            s2_ch = int(detail_net.stride2_channels)
                            f_stride = 2
                        else:
                            s2_ch = in_ch
                            f_stride = int(head.output_stride)
                        self.imcorr_head = ImCorrRefinementHead(
                            in_channels=s2_ch,
                            num_nodes=head.channels,
                            proj_channels=int(
                                getattr(head, "imcorr_proj_channels", 16) or 16
                            ),
                            window=int(getattr(head, "imcorr_window", 5) or 5),
                            hidden_dim=int(
                                getattr(head, "imcorr_hidden_dim", 32) or 32
                            ),
                            max_offset=float(getattr(head, "imcorr_max_offset", 4.0)),
                            feature_stride=f_stride,
                        )
                if getattr(head, "chirality_head", False):
                    ch_src = str(
                        getattr(head, "chirality_feature_source", "decoder")
                        or "decoder"
                    )
                    self._chirality_feature_source = ch_src
                    if ch_src == "encoder":
                        enc_ch = getattr(self.backbone, "hidden_size", None)
                        if enc_ch is None:
                            middle_blocks = getattr(
                                self.backbone, "middle_blocks", None
                            )
                            if middle_blocks:
                                enc_ch = middle_blocks[-1].filters
                        ch_in_ch = int(enc_ch if enc_ch is not None else in_ch)
                    else:
                        ch_in_ch = in_ch
                    self.chirality_head = ChiralityHead(in_channels=ch_in_ch)
                self.chirality_view_factored = bool(
                    getattr(head, "chirality_view_factored", False)
                )
                bilateral_pairs = getattr(head, "chirality_bilateral_pairs", None)
                if self.chirality_view_factored:
                    if self.chirality_head is None:
                        raise ValueError(
                            "chirality_view_factored=True requires chirality_head=True."
                        )
                    if not bilateral_pairs:
                        raise ValueError(
                            "chirality_view_factored=True requires explicit "
                            "chirality_bilateral_pairs."
                        )
                flip_perm = None
                if bilateral_pairs:
                    flip_perm = self._build_chirality_flip_idx(
                        getattr(head, "part_names", None) or [],
                        bilateral_pairs,
                    )
                if self.chirality_view_factored and flip_perm is None:
                    raise ValueError(
                        "chirality_view_factored=True requires at least one "
                        "chirality_bilateral_pairs entry matching part_names."
                    )
                if flip_perm is not None:
                    self.register_buffer(
                        "chirality_flip_idx",
                        torch.as_tensor(flip_perm, dtype=torch.long),
                        persistent=False,
                    )
                break
        self.register_load_state_dict_pre_hook(
            _drop_training_only_dataset_residual_keys
        )

    @staticmethod
    def _build_chirality_flip_idx(
        part_names: Sequence[str],
        bilateral_pairs: Optional[Sequence[Sequence[Union[str, int]]]] = None,
    ) -> Optional[List[int]]:
        """Build bilateral channel permutation from explicit ``bilateral_pairs``."""
        names = list(part_names)
        if not names or not bilateral_pairs:
            return None
        pos = {n: i for i, n in enumerate(names)}
        short: Dict[str, List[int]] = {}
        for i, n in enumerate(names):
            if "/" in n:
                short.setdefault(n.split("/", 1)[1], []).append(i)

        def _resolve(ref: Union[str, int]) -> Optional[int]:
            if isinstance(ref, bool):
                raise ValueError(
                    "chirality_bilateral_pairs entries must be node names or "
                    f"indices, got {ref!r}."
                )
            if isinstance(ref, int):
                if not 0 <= ref < len(names):
                    raise ValueError(
                        f"chirality_bilateral_pairs index {ref} is out of range for "
                        f"{len(names)} part_names."
                    )
                return ref
            ref_s = str(ref)
            if ref_s in pos:
                return pos[ref_s]
            hits = short.get(ref_s)
            if hits and len(hits) == 1:
                return hits[0]
            return None

        perm = list(range(len(names)))
        any_pair = False
        for pair in bilateral_pairs:
            if len(pair) != 2:
                raise ValueError(
                    "Each chirality_bilateral_pairs entry must have 2 nodes, "
                    f"got {pair!r}."
                )
            li = _resolve(pair[0])
            ri = _resolve(pair[1])
            if li is not None and ri is not None and li != ri:
                if perm[li] not in (li, ri) or perm[ri] not in (ri, li):
                    raise ValueError(
                        "chirality_bilateral_pairs must be disjoint; overlapping "
                        f"pair {pair!r} conflicts with an earlier pair."
                    )
                perm[li], perm[ri] = ri, li
                any_pair = True
        return perm if any_pair else None

    def reset_zero_init_heads(self) -> None:
        """Restore exact zero-init identity on residual auxiliary heads and prompt adapters."""
        if getattr(self, "imcorr_head", None) is not None:
            self.imcorr_head.reset_identity_init()
        adapter = getattr(getattr(self, "backbone", None), "prompt_adapter", None)
        if adapter is not None and hasattr(adapter, "reset_zero_init"):
            adapter.reset_zero_init()

    @classmethod
    def from_config(
        cls,
        backbone_type: str,
        backbone_config: DictConfig,
        head_configs: DictConfig,
        model_type: str,
    ) -> "Model":
        """Create the model from a config dictionary."""
        return cls(
            backbone_type=backbone_type,
            backbone_config=backbone_config,
            head_configs=head_configs,
            model_type=model_type,
        )

    def fuse_bn_for_export(self) -> int:
        """Fold ``Conv2d/ConvTranspose2d + BatchNorm2d`` pairs in-place on the backbone.

        Call only in ``eval()`` mode prior to export or inference.

        Returns:
            Total number of ``BatchNorm2d`` layers folded.
        """
        if hasattr(self.backbone, "fuse_bn_for_export"):
            return int(self.backbone.fuse_bn_for_export())
        return 0

    def forward(
        self,
        x: torch.Tensor,
        return_backbone_outputs: bool = False,
        prompt: Optional[torch.Tensor] = None,
        detr_targets: Optional[list] = None,
        chirality_prior: Optional[Union[str, torch.Tensor]] = None,
        apply_chirality_swap: bool = True,
    ) -> Union[Dict[str, torch.Tensor], Tuple[Dict[str, torch.Tensor], dict]]:
        """Forward pass through the model.

        Args:
            x: Input images ``(B, C, H, W)``, or packed ``(B, C + C_prompt, H, W)``
                when the backbone has ``prompt_channels > 0`` and ``prompt`` is not
                passed separately.
            return_backbone_outputs: Also return the backbone's output dict (used by
                distillation to read intermediate features without hooks).
            prompt: Optional ``(B, C_prompt, H, W)`` spatial prompt tensor for
                prompt-conditioned top-down backbones.
            detr_targets: ``bbox_detr`` only: per-image training target dicts for
                the head's denoising queries (``dn_enabled``); ``None`` otherwise.
            chirality_prior: Optional eval-time handedness prior (``"auto"``,
                ``"positive"``, ``"negative"``, or a ``(B,)`` signed tensor) for
                view-factored chirality permutation.
            apply_chirality_swap: When ``False``, skip the eval-time in-graph
                bilateral channel permutation even if ``chirality_view_factored``
                is enabled (useful for static-shape export wrappers).

        Returns:
            ``{head name: output}``, or ``(that, backbone outputs)`` when
            ``return_backbone_outputs`` is set.
        """
        in_ch = int(self.backbone_config.in_channels)
        prompt_ch = int(getattr(self.backbone, "prompt_channels", 0) or 0)
        if prompt is None and prompt_ch > 0 and x.shape[-3] == in_ch + prompt_ch:
            prompt = x[:, in_ch:]
            x = x[:, :in_ch]

        if x.shape[-3] != in_ch:
            if x.shape[-3] == 1:
                # convert grayscale to rgb
                x = x.repeat(1, 3, 1, 1)
            elif x.shape[-3] == 3:
                # convert rgb to grayscale
                x = F.rgb_to_grayscale(x, num_output_channels=1)

        # Traced graphs (ONNX, TensorRT, ``torch.jit.trace``) pad the network input to
        # the max stride, as checkpoint inference does on the host, so they stay right
        # at every frame size. Left out: embedding models (fixed-size crops,
        # standardized before the network, where a pad would not match the checkpoint
        # path) and ``bbox_detr`` (exported at a fixed, already padded size).
        if (
            self.backbone_type in _STRIDE_PADDED_BACKBONES
            and self.model_type not in ("embedding", "bbox_detr")
            and getattr(self, "simcc_head", None) is None
            and (
                _PAD_EAGER_LIKE_EXPORT
                or torch.jit.is_tracing()
                or torch.onnx.is_in_onnx_export()
            )
        ):
            if prompt is not None:
                prompt = _pad_prompt_to_stride_traced(
                    prompt,
                    x,
                    int(self.backbone_config.max_stride),
                    token_stride=getattr(self.backbone, "token_stride", None),
                )
            x = _pad_to_stride_traced(x, int(self.backbone_config.max_stride))

        if (
            getattr(self, "simcc_head", None) is not None
            and not torch.jit.is_tracing()
            and tuple(x.shape[-2:]) != tuple(self.simcc_spec.img_hw)
        ):
            # The bins are pixels of a fixed-size crop: another size would decode to
            # coordinates of the wrong crop.
            h, w = (int(n) for n in x.shape[-2:])
            raise ValueError(
                f"This SimCC model reads {self.simcc_spec.img_hw[0]}x"
                f"{self.simcc_spec.img_hw[1]} (height x width) crops, got {h}x{w}. "
                f"Set the crop size to match, or train with vit_decoder "
                f"'{self.simcc_spec.variant}:{h}x{w}'."
            )

        if self.model_type == "bbox_detr":
            # The whole DETR backbone is the encoder (`encoder_autocast`).
            backbone_outputs = run_encoder(self.backbone, x)
        elif prompt is not None:
            backbone_outputs = self.backbone(x, prompt=prompt)
        else:
            backbone_outputs = self.backbone(x)
        if self.model_type == "bbox_detr":
            if detr_targets is None:
                outputs = self.detr(backbone_outputs)
            else:
                outputs = self.detr(backbone_outputs, targets=detr_targets)
        else:
            outputs = self.forward_heads(
                backbone_outputs,
                chirality_prior=chirality_prior,
                apply_chirality_swap=apply_chirality_swap,
            )
        if return_backbone_outputs:
            return outputs, backbone_outputs
        return outputs

    def _apply_view_factored_chirality_swap(
        self,
        outputs: Dict[str, torch.Tensor],
        chirality_prior: Optional[Union[str, torch.Tensor]] = None,
        apply_chirality_swap: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Exact 0-ms bilateral channel permutation for view-factored chirality at eval.

        Skipped during training (where targets are factored into viewer-canonical
        order), during ONNX/JIT export (keeping exported graphs static-shape), or
        when ``apply_chirality_swap=False``.
        """
        if (
            not apply_chirality_swap
            or not getattr(self, "chirality_view_factored", False)
            or self.training
            or torch.onnx.is_in_onnx_export()
            or torch.jit.is_tracing()
            or self.chirality_flip_idx is None
            or (
                "CenteredInstanceConfmapsHead" not in outputs
                and "SimCCX" not in outputs
            )
        ):
            return outputs

        effective_prior = (
            chirality_prior
            if chirality_prior is not None
            else getattr(_CHIRALITY_PRIOR_LOCAL, "prior", None)
        )
        return apply_view_factored_chirality_swap(
            outputs,
            self.chirality_flip_idx,
            chirality_prior=effective_prior,
        )

    def forward_heads(
        self,
        backbone_outputs: dict,
        head_layers: Optional[nn.ModuleList] = None,
        chirality_prior: Optional[Union[str, torch.Tensor]] = None,
        apply_chirality_swap: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run the heads on the backbone's output dict.

        Args:
            backbone_outputs: The backbone's output dict.
            head_layers: Head modules to run in place of ``self.head_layers`` (one
                per head, same layout), e.g. a frozen copy acting as a teacher.
            chirality_prior: Optional eval-time handedness prior for
                view-factored bilateral permutation.
            apply_chirality_swap: Whether to apply eval-time bilateral channel
                permutation when ``chirality_view_factored`` is enabled.
        """
        if getattr(self, "simcc_head", None) is not None:
            outputs: Dict[str, torch.Tensor] = {}
            cm_stride = int(self._confmap_stride)
            feat = _feature_at_stride(backbone_outputs, cm_stride)
            simcc_x, simcc_y = self.simcc_head(feat)
            coords_xy, peak_vals, prob_x, prob_y = self.simcc_decode(simcc_x, simcc_y)
            outputs["SimCCX"] = simcc_x
            outputs["SimCCY"] = simcc_y
            outputs["SimCCCoords"] = coords_xy
            outputs["SimCCPeakVals"] = peak_vals
            if getattr(self, "probpose_head", None) is not None:
                pp_out = self.probpose_head(
                    feat, simcc_x, simcc_y, prob_x, prob_y, coords_xy
                )
                if isinstance(pp_out, tuple):
                    outputs["ProbPoseHead"], outputs["ProbPoseEOKS"] = pp_out
                else:
                    outputs["ProbPoseHead"] = pp_out
            if getattr(self, "chirality_head", None) is not None:
                ch_src = getattr(self, "_chirality_feature_source", "decoder")
                if ch_src == "encoder":
                    # Detached: the classifier's loss must not shape the encoder.
                    ch_feat = backbone_outputs.get(
                        "last_tap", backbone_outputs["middle_output"]
                    ).detach()
                else:
                    ch_feat = feat
                outputs["ChiralityHead"] = self.chirality_head(ch_feat)
            outputs = self._apply_view_factored_chirality_swap(
                outputs,
                chirality_prior=chirality_prior,
                apply_chirality_swap=apply_chirality_swap,
            )
            return outputs

        if head_layers is None:
            head_layers = self.head_layers
        outputs = {}
        for head, head_layer in zip(self.heads, head_layers):
            if isinstance(head, MultiScaleHead):
                outputs[head.name] = head_layer(
                    [
                        _feature_at_stride(backbone_outputs, s)
                        for s in head.output_strides
                    ]
                )
            elif not len(backbone_outputs["outputs"]):
                outputs[head.name] = head_layer(backbone_outputs["middle_output"])
            else:
                if isinstance(head, (ClassVectorsHead, EmbeddingHead)):
                    backbone_out = backbone_outputs["intermediate_feat"]
                    outputs[head.name] = head_layer(backbone_out)
                else:
                    idx = backbone_outputs["strides"].index(head.output_stride)
                    outputs[head.name] = head_layer(backbone_outputs["outputs"][idx])

        cm_stride = getattr(self, "_confmap_stride", None) or getattr(
            self, "_probpose_stride", None
        )
        if (
            getattr(self, "probpose_head", None) is not None
            and "CenteredInstanceConfmapsHead" in outputs
        ):
            feat = _feature_at_stride(backbone_outputs, self._probpose_stride)
            pp_out = self.probpose_head(feat, outputs["CenteredInstanceConfmapsHead"])
            if isinstance(pp_out, tuple):
                outputs["ProbPoseHead"], outputs["ProbPoseEOKS"] = pp_out
            else:
                outputs["ProbPoseHead"] = pp_out

        if (
            getattr(self, "chirality_head", None) is not None
            and "CenteredInstanceConfmapsHead" in outputs
            and cm_stride is not None
        ):
            ch_src = getattr(self, "_chirality_feature_source", "decoder")
            if ch_src == "encoder":
                # Detached: the classifier's loss must not shape the encoder.
                feat = backbone_outputs.get(
                    "last_tap", backbone_outputs["middle_output"]
                ).detach()
            else:
                feat = _feature_at_stride(backbone_outputs, cm_stride)
            outputs["ChiralityHead"] = self.chirality_head(feat)

        if (
            getattr(self, "imcorr_head", None) is not None
            and "CenteredInstanceConfmapsHead" in outputs
            and cm_stride is not None
        ):
            cm = outputs["CenteredInstanceConfmapsHead"]
            coarse_xy = window_soft_argmax_static(
                cm.detach(), output_stride=int(cm_stride)
            )
            f_s2 = backbone_outputs.get("detail_s2")
            if f_s2 is None:
                f_s2 = _feature_at_stride(backbone_outputs, cm_stride)
            refined_xy, delta_xy = self.imcorr_head(f_s2, coarse_xy)
            outputs["ImCorrDelta"] = delta_xy
            outputs["ImCorrCoords"] = refined_xy

        outputs = self._apply_view_factored_chirality_swap(
            outputs,
            chirality_prior=chirality_prior,
            apply_chirality_swap=apply_chirality_swap,
        )
        return outputs


def _feature_at_stride(backbone_outputs: dict, stride: int) -> torch.Tensor:
    """The backbone feature map at ``stride``: a decoder output or the bottleneck.

    The decoder's outputs cover the strides below the bottleneck's; the bottleneck
    itself (``middle_output``, the decoder's input) is the deepest level.
    """
    strides = backbone_outputs["strides"]
    if stride in strides:
        return backbone_outputs["outputs"][strides.index(stride)]
    return backbone_outputs["middle_output"]
