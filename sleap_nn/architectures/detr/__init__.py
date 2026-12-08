"""Model modules of the ``bbox_detr`` (RF-DETR-style) box detector.

The layout follows HF transformers' ``models/rf_detr`` port so RF-DETR weights load
by renaming: a backbone with tapped token maps (:mod:`.backbones`; RF-DETR's
windowed DINOv2 in :mod:`.dinov2_windowed`, any pretrained HF/timm plain ViT such
as DINOv3 in :mod:`.pretrained_vit`), a single-level
projector (:mod:`.projector`), ``grid_sample`` deformable attention
(:mod:`.deformable_attention`), the decoder (:mod:`.decoder`) and the two-stage
proposals and prediction heads (:mod:`.model`). Training losses live in
:mod:`sleap_nn.training.detr`.
"""

from sleap_nn.architectures.detr.backbones import (
    DETR_BACKBONES,
    DetrBackbone,
    TinyDetrBackbone,
    build_detr_backbone,
    register_detr_backbone,
    rfdetr_layer_decay_groups,
)
from sleap_nn.architectures.detr.dinov2_windowed import (
    WindowedDinov2Backbone,
    load_dinov2_weights,
)
from sleap_nn.architectures.detr.pretrained_vit import PretrainedDetrBackbone
from sleap_nn.architectures.detr.unet_backbone import UNetDetrBackbone
from sleap_nn.architectures.detr.decoder import (
    MLP,
    Decoder,
    DecoderLayer,
    GroupSelfAttention,
    refine_boxes,
    sine_position_embedding,
)
from sleap_nn.architectures.detr.deformable_attention import (
    MultiScaleDeformableAttention,
    multi_scale_deformable_attention,
)
from sleap_nn.architectures.detr.model import (
    BBoxDetrHead,
    build_bbox_detr_head,
    token_proposals,
)
from sleap_nn.architectures.detr.projector import C2FLayer, ScaleProjector

__all__ = [
    "BBoxDetrHead",
    "build_bbox_detr_head",
    "build_detr_backbone",
    "C2FLayer",
    "Decoder",
    "DecoderLayer",
    "DETR_BACKBONES",
    "DetrBackbone",
    "GroupSelfAttention",
    "load_dinov2_weights",
    "MLP",
    "multi_scale_deformable_attention",
    "PretrainedDetrBackbone",
    "MultiScaleDeformableAttention",
    "refine_boxes",
    "register_detr_backbone",
    "rfdetr_layer_decay_groups",
    "ScaleProjector",
    "sine_position_embedding",
    "TinyDetrBackbone",
    "token_proposals",
    "UNetDetrBackbone",
    "WindowedDinov2Backbone",
]
