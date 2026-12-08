"""A pretrained HF/timm plain ViT (DINOv3, DINOv2, ...) as a ``bbox_detr`` backbone.

:class:`PretrainedDetrBackbone` is sleap-nn's pretrained-encoder loader
(:class:`~sleap_nn.architectures.pretrained.PretrainedBackbone`) in its
``mode="tokens"``: the same checkpoint loading (HF ``AutoModel`` or ``timm/...``
through ``TimmWrapperModel``), normalization, drop path, gradient checkpointing,
pretrained-weight snapshot and freezing as the pose models' ``pretrained``
backbone, but ``forward`` returns the tapped layers as token maps for the DETR
projector instead of feeding a neck and decoder.

* **Taps.** Four evenly spaced blocks ending at the last one by default (3, 6, 9,
  12 of a 12-block ViT-S/B, 6, 12, 18, 24 of a 24-block ViT-L), as RF-DETR taps
  DINOv2. Each tap goes through the encoder's pretrained final norm.
* **Token grid.** Prefix tokens (CLS, registers) are dropped; the maps are at
  ``token_stride`` (16; a patch-14 DINOv2 input is resampled onto a 16-px grid).
  Attention is global; DINOv3's RoPE (and DINOv2's interpolated position
  embedding) handle any input size.
* **Optimizer.** :meth:`encoder_param_groups` gives RF-DETR's layer-wise
  learning-rate decay (``D = max(layers) + 1``), so ``layer_decay`` means what it
  means for ``dinov2_windowed``. Blocks after the last tap are frozen (they feed
  nothing).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import DictConfig
from torch import nn

from sleap_nn.architectures.detr.backbones import (
    register_detr_backbone,
    rfdetr_layer_decay_groups,
)
from sleap_nn.architectures.detr.projector import LayerNorm2d
from sleap_nn.architectures.pretrained import PretrainedBackbone, encoder_param_depths


def select_hierarchical_detr_stages(
    strides: Sequence[int], channels: Sequence[int]
) -> Tuple[List[int], List[int], List[int]]:
    """Select multi-scale hierarchical stages (preferring strides >= 8) for DETR."""
    indices = [i for i, st in enumerate(strides) if int(st) >= 8]
    if not indices:
        n = min(3, len(strides))
        indices = list(range(len(strides) - n, len(strides)))
    return (
        indices,
        [int(strides[i]) for i in indices],
        [int(channels[i]) for i in indices],
    )


def build_hierarchical_tap_projs(
    in_channels_list: Sequence[int], out_channels: int
) -> nn.ModuleList:
    """Build 1x1 Conv2d + LayerNorm2d channel projections for each tapped stage."""
    return nn.ModuleList(
        [
            nn.Sequential(
                nn.Conv2d(int(c), int(out_channels), kernel_size=1, bias=False),
                LayerNorm2d(int(out_channels)),
            )
            for c in in_channels_list
        ]
    )


def align_and_project_taps(
    feats: Sequence[torch.Tensor],
    projs: nn.ModuleList,
    target_hw: Tuple[int, int],
) -> List[torch.Tensor]:
    """Spatially align each stage feature to ``target_hw`` and apply its 1x1 proj."""
    gh, gw = int(target_hw[0]), int(target_hw[1])
    taps: List[torch.Tensor] = []
    for feat, proj in zip(feats, projs):
        fh, fw = int(feat.shape[-2]), int(feat.shape[-1])
        if (fh, fw) != (gh, gw):
            if fh == 2 * gh and fw == 2 * gw:
                feat = F.avg_pool2d(feat, kernel_size=2, stride=2)
            else:
                feat = F.interpolate(
                    feat, size=(gh, gw), mode="bilinear", align_corners=False
                )
        taps.append(proj(feat))
    return taps


class PretrainedDetrBackbone(PretrainedBackbone):
    """A pretrained HF/timm ViT or hierarchical CNN backbone for ``bbox_detr``.

    Implements the :class:`~sleap_nn.architectures.detr.backbones.DetrBackbone`
    interface. Takes :class:`PretrainedBackbone`'s arguments; ``mode`` is always
    ``"tokens"``.

    - For plain ViTs (``isotropic=True``): returns the tapped transformer layers
      at ``token_stride`` with ``hidden_size`` channels (RF-DETR / DINOv3).
    - For hierarchical CNNs / Swins (``isotropic=False``): selects stages with
      stride >= 8 (typically strides ``[8, 16, 32]``), aligns each spatially to
      ``stride`` (default 16), and projects each with a ``1x1 Conv + LayerNorm2d``
      to ``out_channels`` (``vit_decoder_channels``, default 256).

    Attributes:
        out_channels: Channels per tapped map.
        num_taps: Number of tapped maps.
        stride: Output grid stride (typically 16).
    """

    hierarchical_tokens = True

    def __init__(self, *args, mode: str = "tokens", **kwargs):
        """Build the encoder and its taps (see :class:`PretrainedBackbone`)."""
        if mode not in ("auto", "tokens"):
            logger.warning(
                f"pretrained.mode={mode!r} does not apply to a bbox_detr backbone, "
                "which always returns tapped feature maps (mode 'tokens')."
            )
        kwargs.pop("spatial_heads", None)
        token_stride_req = kwargs.get("token_stride", None)
        super().__init__(*args, mode="tokens", **kwargs)
        if self.isotropic:
            self.out_channels = self.hidden_size
            self.num_taps = len(self.layers)
            self.stride = self.token_stride
            self.detr_tap_projs: Optional[nn.ModuleList] = None
            self._detr_stage_indices: Optional[List[int]] = None
        else:
            sel_idx, sel_strides, sel_ch = select_hierarchical_detr_stages(
                self._pyramid_strides, self._pyramid_channels
            )
            self._detr_stage_indices = sel_idx
            self._detr_stage_strides = sel_strides
            self.stride = int(token_stride_req or 16)
            self.out_channels = int(self.vit_decoder_channels or 256)
            self.num_taps = len(sel_idx)
            self.detr_tap_projs = build_hierarchical_tap_projs(
                sel_ch, self.out_channels
            )
            self._exclude_unreached_params(
                lambda x: [
                    self._select_pyramid(self._stage_maps(x))[i] for i in sel_idx
                ]
            )
            logger.info(
                f"Hierarchical bbox_detr backbone '{self.model_name}': tapping "
                f"strides {sel_strides} (channels {sel_ch}) -> {self.num_taps}x"
                f"{self.out_channels} ch at stride {self.stride}."
            )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Feature/token maps of the tapped layers at :attr:`stride`.

        Args:
            x: ``(B, C, H, W)`` images in ``[0, 1]``; ``H`` and ``W`` must be
                multiples of :attr:`stride`.

        Returns:
            ``num_taps`` maps, each ``(B, out_channels, H / stride, W / stride)``.

        Raises:
            ValueError: If the input size is not a multiple of the stride.
        """
        height, width = x.shape[-2:]
        if height % self.stride or width % self.stride:
            raise ValueError(
                f"The pretrained bbox_detr backbone needs input sides that are "
                f"multiples of {self.stride}, got {height}x{width}."
            )
        if self.isotropic:
            return self.token_maps(x)
        x_norm = self._normalize(x)
        maps = self._select_pyramid(self._stage_maps(x_norm))
        selected = [maps[i] for i in self._detr_stage_indices]
        return align_and_project_taps(
            selected,
            self.detr_tap_projs,
            (height // self.stride, width // self.stride),
        )

    def encoder_param_groups(
        self,
        base_lr: float,
        encoder_lr_scale: Optional[float] = None,
        layer_decay: Optional[float] = None,
    ) -> Optional[List[Dict]]:
        """Optimizer groups with RF-DETR's layer-wise learning-rate decay.

        Plain ViTs: depths follow :func:`~sleap_nn.architectures.pretrained.
        encoder_param_depths` (embeddings and tokens 0, block ``k`` ``k + 1``),
        with RF-DETR's count ``D = max(layers) + 1``: the final norm and any tap
        norm outside the encoder are depth ``D + 1`` (undecayed). See
        :func:`~sleap_nn.architectures.detr.backbones.rfdetr_layer_decay_groups`.

        Hierarchical encoders: one group of the encoder's parameters, without
        layer decay. The freshly initialized tap projections are left out, so they
        train at the model's base learning rate.

        Args:
            base_lr: The backbone's learning rate before layer decay.
            encoder_lr_scale: Multiplies ``base_lr``; ``None`` keeps the config's
                ``encoder_lr_scale``.
            layer_decay: The per-layer decay; ``None`` keeps the config's
                ``layer_decay`` (``None`` or 0: no decay).

        Returns:
            ``{"params", "lr", "name"}`` groups of trainable parameters. Plain ViTs:
            ``None`` when every parameter trains at ``base_lr``. Hierarchical: an
            empty list when the encoder is frozen.
        """
        scale = self.encoder_lr_scale if encoder_lr_scale is None else encoder_lr_scale
        decay = self.layer_decay if layer_decay is None else layer_decay
        if not self.isotropic:
            if decay:
                logger.warning(
                    f"layer_decay applies to plain-ViT encoders; '{self.model_name}' "
                    "is hierarchical, so encoder_lr_scale is used without layer decay."
                )
            enc_params = [p for p in self.enc.parameters() if p.requires_grad]
            if not enc_params:
                return []
            return [{"params": enc_params, "lr": base_lr * scale, "name": "encoder"}]

        num_layers = max(self.layers) + 1
        enc = [(n, p) for n, p in self.enc.named_parameters() if p.requires_grad]
        depths = encoder_param_depths(enc, self.num_layers, after_depth=num_layers + 1)
        depths += [
            (p, num_layers + 1)
            for n, p in self.named_parameters()
            if p.requires_grad and not n.startswith("enc.")
        ]
        return rfdetr_layer_decay_groups(depths, base_lr, num_layers, scale, decay)


@register_detr_backbone("pretrained")
def build_pretrained_detr(config: DictConfig) -> PretrainedDetrBackbone:
    """Build a :class:`PretrainedDetrBackbone` from a ``PretrainedConfig`` leaf."""
    return PretrainedDetrBackbone.from_config(config)
