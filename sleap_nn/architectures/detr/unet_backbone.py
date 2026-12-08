"""Native SLEAP UNet encoder adapter for the ``bbox_detr`` detector."""

from typing import List, Optional

import numpy as np
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch import nn

from sleap_nn.architectures.common import FreezableEncoderMixin
from sleap_nn.architectures.detr.backbones import register_detr_backbone
from sleap_nn.architectures.detr.pretrained_vit import (
    align_and_project_taps,
    build_hierarchical_tap_projs,
    select_hierarchical_detr_stages,
)
from sleap_nn.architectures.encoder_decoder import Encoder, SimpleConvBlock, StemBlock


class UNetDetrBackbone(FreezableEncoderMixin, nn.Module):
    """From-scratch SLEAP UNet encoder as a ``bbox_detr`` backbone.

    Builds only the UNet stem, encoder downsampling blocks, and middle bottleneck
    (no UNet decoder), taps multi-scale stages with stride >= 8 (typically strides
    ``[8, 16, 32]``), aligns each spatially to ``stride=16``, and projects each
    to ``out_channels=256`` via ``1x1 Conv2d + LayerNorm2d``.
    """

    supports_encoder_autocast = True
    #: No pretrained encoder to protect: the optimizer gives every parameter the base
    #: learning rate instead of RF-DETR's backbone discount.
    trains_at_base_lr = True

    def __init__(
        self,
        in_channels: int = 3,
        kernel_size: int = 3,
        stem_kernel_size: int = 7,
        filters: int = 32,
        filters_rate: float = 1.5,
        max_stride: int = 32,
        stem_stride: Optional[int] = None,
        convs_per_block: int = 2,
        middle_block: bool = True,
        out_channels: int = 256,
        detr_stride: int = 16,
    ) -> None:
        """Initialize the UNet encoder and DETR tap projections."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.filters = int(filters)
        self.filters_rate = float(filters_rate)
        self.max_stride = int(max_stride)
        self.stride = int(detr_stride)
        self.out_channels = int(out_channels)
        self.middle_block = bool(middle_block)

        stem_blocks = int(np.log2(stem_stride)) if stem_stride is not None else 0
        down_blocks = int(np.log2(self.max_stride)) - stem_blocks
        self.stem_blocks = stem_blocks
        self.down_blocks = down_blocks

        if stem_blocks > 0:
            self.stem: Optional[nn.Module] = StemBlock(
                in_channels=self.in_channels,
                filters=self.filters,
                stem_blocks=stem_blocks,
                filters_rate=self.filters_rate,
                convs_per_block=convs_per_block,
                kernel_size=stem_kernel_size,
                prefix="stem",
            )
            enc_in_ch = int(self.filters * (self.filters_rate**stem_blocks))
        else:
            self.stem = None
            enc_in_ch = self.in_channels

        self.encoder = Encoder(
            in_channels=enc_in_ch,
            filters=self.filters,
            down_blocks=down_blocks,
            filters_rate=self.filters_rate,
            convs_per_block=convs_per_block,
            kernel_size=kernel_size,
            stem_blocks=stem_blocks,
            prefix="unet_detr_enc",
        )

        last_block_filters = int(
            self.filters * (self.filters_rate ** (down_blocks + stem_blocks - 1))
        )
        mid_filters = int(
            self.filters * (self.filters_rate ** (down_blocks + stem_blocks))
        )
        self.middle_blocks = nn.ModuleList()
        if self.middle_block:
            if convs_per_block > 1:
                self.middle_blocks.append(
                    SimpleConvBlock(
                        in_channels=last_block_filters,
                        pool=False,
                        pool_before_convs=False,
                        pooling_stride=2,
                        num_convs=convs_per_block - 1,
                        filters=mid_filters,
                        kernel_size=kernel_size,
                        use_bias=True,
                        batch_norm=False,
                        activation="relu",
                        prefix="unet_detr_middle_expand",
                    )
                )
            self.middle_blocks.append(
                SimpleConvBlock(
                    in_channels=(
                        mid_filters if convs_per_block > 1 else last_block_filters
                    ),
                    pool=False,
                    pool_before_convs=False,
                    pooling_stride=2,
                    num_convs=1,
                    filters=mid_filters,
                    kernel_size=kernel_size,
                    use_bias=True,
                    batch_norm=False,
                    activation="relu",
                    prefix="unet_detr_middle_contract",
                )
            )
            deepest_ch = mid_filters
        else:
            deepest_ch = last_block_filters

        # Discover exact strides/channels via a lightweight probe.
        strides, channels = self._probe_stages()
        sel_idx, sel_strides, sel_ch = select_hierarchical_detr_stages(
            strides, channels
        )
        self._detr_stage_indices = sel_idx
        self._detr_stage_strides = sel_strides
        self.num_taps = len(sel_idx)
        self.detr_tap_projs = build_hierarchical_tap_projs(sel_ch, self.out_channels)
        logger.info(
            f"UNet bbox_detr backbone (f={self.filters}, r={self.filters_rate}, "
            f"max_stride={self.max_stride}): tapping strides {sel_strides} "
            f"(channels {sel_ch}) -> {self.num_taps}x{self.out_channels} ch at "
            f"stride {self.stride}."
        )

    def _raw_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Run stem + encoder + middle blocks and return maps finest -> coarsest."""
        h = self.stem(x) if self.stem is not None else x
        encoded, features = self.encoder(h)  # features is deepest -> finest
        mid = encoded
        for blk in self.middle_blocks:
            mid = blk(mid)
        # Dedupe by spatial height (keep deepest map per stride), finest -> coarsest.
        ordered = list(features[::-1]) + [mid]
        by_h = {int(f.shape[-2]): f for f in ordered}
        return [by_h[key] for key in sorted(by_h, reverse=True)]

    def _probe_stages(self) -> tuple[List[int], List[int]]:
        size = max(64, self.max_stride * 2)
        with torch.no_grad():
            maps = self._raw_pyramid(torch.zeros(1, self.in_channels, size, size))
        strides = [size // int(m.shape[-2]) for m in maps]
        channels = [int(m.shape[1]) for m in maps]
        return strides, channels

    def encoder_modules(self) -> List[nn.Module]:
        """Return encoder modules for FreezableEncoderMixin."""
        mods: List[nn.Module] = []
        if self.stem is not None:
            mods.append(self.stem)
        mods.append(self.encoder)
        return mods

    @classmethod
    def from_config(cls, config: DictConfig) -> "UNetDetrBackbone":
        """Build a :class:`UNetDetrBackbone` from a ``UNetConfig`` leaf."""
        return cls(
            in_channels=int(OmegaConf.select(config, "in_channels", default=3) or 3),
            kernel_size=int(OmegaConf.select(config, "kernel_size", default=3) or 3),
            filters=int(OmegaConf.select(config, "filters", default=32) or 32),
            filters_rate=float(
                OmegaConf.select(config, "filters_rate", default=1.5) or 1.5
            ),
            max_stride=int(OmegaConf.select(config, "max_stride", default=32) or 32),
            stem_stride=OmegaConf.select(config, "stem_stride", default=None),
            convs_per_block=int(
                OmegaConf.select(config, "convs_per_block", default=2) or 2
            ),
            middle_block=bool(OmegaConf.select(config, "middle_block", default=True)),
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return ``num_taps`` maps, each ``(B, out_channels, H / stride, W / stride)``."""
        height, width = x.shape[-2:]
        if height % self.stride or width % self.stride:
            raise ValueError(
                f"UNetDetrBackbone needs input sides that are multiples of "
                f"{self.stride}, got {height}x{width}."
            )
        maps = self._raw_pyramid(x)
        selected = [maps[i] for i in self._detr_stage_indices]
        return align_and_project_taps(
            selected,
            self.detr_tap_projs,
            (height // self.stride, width // self.stride),
        )


@register_detr_backbone("unet")
def build_unet_detr(config: DictConfig) -> UNetDetrBackbone:
    """Build a :class:`UNetDetrBackbone` from a ``UNetConfig`` leaf."""
    return UNetDetrBackbone.from_config(config)
