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

import re
from typing import Dict, List, Optional, Tuple

import torch
from loguru import logger
from omegaconf import DictConfig
from torch import nn

from sleap_nn.architectures.common import run_encoder
from sleap_nn.architectures.detr.backbones import (
    register_detr_backbone,
    rfdetr_layer_decay_groups,
)
from sleap_nn.architectures.detr.projector import LayerNorm2d
from sleap_nn.architectures.pretrained import PretrainedBackbone, encoder_param_depths

_STAGE_BLOCK_RE = re.compile(r"stages\.(\d+)\.blocks\.(\d+)\.")
_STAGE_ONLY_RE = re.compile(r"stages\.(\d+)\.")


def _hierarchical_param_depths(
    named: List[Tuple[str, torch.Tensor]], max_buckets: int = 12
) -> Tuple[List[Tuple[torch.Tensor, int]], int]:
    """Map ConvNeXt/hierarchical encoder params to layer-decay depths ``0..num_layers``.

    For ConvNeXt-style models with ``stages.<S>.blocks.<B>``, orders all blocks
    globally and groups them into ``min(max_buckets, total_blocks)`` evenly spaced
    buckets (matching Meta's ConvNeXt 12-layer decay recipe where every 3 of 36
    blocks share a depth), with ``stem`` at depth 0 and stage downsamples matching
    the first block of their stage. Falls back to stage index when blocks are not
    named ``stages.S.blocks.B``.
    """
    stage_blocks: Dict[int, int] = {}
    stages_seen = set()
    for name, _ in named:
        m = _STAGE_BLOCK_RE.search(name)
        if m:
            s, b = int(m.group(1)), int(m.group(2))
            stage_blocks[s] = max(stage_blocks.get(s, -1), b)
            stages_seen.add(s)
        else:
            ms = _STAGE_ONLY_RE.search(name)
            if ms:
                stages_seen.add(int(ms.group(1)))

    if stage_blocks:
        ordered_stages = sorted(stage_blocks)
        offsets: Dict[int, int] = {}
        total_blocks = 0
        for s in ordered_stages:
            offsets[s] = total_blocks
            total_blocks += stage_blocks[s] + 1
        num_buckets = min(max_buckets, total_blocks)

        def to_bucket(global_block: int) -> int:
            return 1 + (global_block * num_buckets) // total_blocks

        depths: List[Tuple[torch.Tensor, int]] = []
        seen_stage = False
        for name, param in named:
            m = _STAGE_BLOCK_RE.search(name)
            if m:
                seen_stage = True
                s, b = int(m.group(1)), int(m.group(2))
                depth = to_bucket(offsets[s] + b)
            else:
                ms = _STAGE_ONLY_RE.search(name)
                if ms:
                    seen_stage = True
                    s = int(ms.group(1))
                    depth = to_bucket(offsets.get(s, 0))
                else:
                    depth = (num_buckets + 1) if seen_stage else 0
            depths.append((param, depth))
        return depths, num_buckets

    if stages_seen:
        ordered_stages = sorted(stages_seen)
        stage_to_depth = {s: i + 1 for i, s in enumerate(ordered_stages)}
        num_stages = len(ordered_stages)
        depths = []
        seen_stage = False
        for name, param in named:
            ms = _STAGE_ONLY_RE.search(name)
            if ms:
                seen_stage = True
                depth = stage_to_depth[int(ms.group(1))]
            else:
                depth = (num_stages + 1) if seen_stage else 0
            depths.append((param, depth))
        return depths, num_stages

    return [(p, 1) for _, p in named], 1


class PretrainedDetrBackbone(PretrainedBackbone):
    """A pretrained HF/timm backbone for ``bbox_detr``.

    Supports two paths:

    * **Plain ViT** (``mode="tokens"`` or ``"auto"``): returns tapped single-stride
      token maps (e.g. DINOv3 ViT-B/16), projected by :class:`ScaleProjector`.
    * **Hierarchical pyramid** (``mode="encoder"``): returns multi-scale stage maps
      from finest to coarsest (e.g. DINOv3 ConvNeXt-Base ``out_indices=[1, 2, 3]``
      at strides ``[8, 16, 32]``), projected by :class:`MultiScaleFPNProjector`.

    Attributes:
        out_channels: Token width (plain ViT) or coarsest stage width (pyramid).
        num_taps: Number of tapped maps.
        stride: Divisibility stride of the input (``token_stride`` or coarsest
            pyramid stride).
        level_channels: ``None`` for plain ViT, or ``[C_0, ..., C_{L-1}]`` for a
            multi-scale hierarchical pyramid.
        level_strides: ``None`` for plain ViT, or ``[s_0, ..., s_{L-1}]`` for a
            multi-scale hierarchical pyramid.
    """

    def __init__(self, *args, mode: str = "tokens", **kwargs):
        """Build the encoder and its taps (see :class:`PretrainedBackbone`)."""
        if mode == "encoder":
            target_mode = "encoder"
        else:
            if mode not in ("auto", "tokens"):
                logger.warning(
                    f"pretrained.mode={mode!r} does not apply to a bbox_detr backbone; "
                    "using mode='tokens'."
                )
            target_mode = "tokens"
        kwargs.pop("spatial_heads", None)
        detr_vit_neck = kwargs.get("vit_neck", "dpt")
        detr_detail_stem = bool(kwargs.get("detail_stem", False))
        # Intercept vit_neck="sfp" before PretrainedBackbone.__init__, which otherwise
        # restricts sfp to 1 layer tap in decoder mode; DETR taps 4 layers and builds
        # a multi-scale SimpleFPN (P3/P4/P5 at strides 8/16/32) on top.
        if target_mode == "tokens" and detr_vit_neck == "sfp":
            kwargs = dict(kwargs)
            kwargs["vit_neck"] = "dpt"
            kwargs["detail_stem"] = False
        super().__init__(*args, mode=target_mode, **kwargs)
        self._detr_vit_sfp = False
        self._detr_detail_stem = False
        if self.mode == "tokens" and detr_vit_neck == "sfp":
            self._detr_vit_sfp = True
            self._detr_detail_stem = detr_detail_stem
            tap_ch = self.hidden_size * len(self.layers)
            p4_ch, p3_vit_ch, p5_ch = 512, 256, 512
            self.vit_p4_fuse = nn.Sequential(
                nn.Conv2d(tap_ch, p4_ch, kernel_size=1, bias=False),
                LayerNorm2d(p4_ch, eps=1e-6),
                nn.GELU(),
            )
            self.vit_p3_up = nn.Sequential(
                nn.ConvTranspose2d(
                    p4_ch, p3_vit_ch, kernel_size=2, stride=2, bias=False
                ),
                LayerNorm2d(p3_vit_ch, eps=1e-6),
                nn.GELU(),
            )
            self.vit_p5_down = nn.Sequential(
                nn.Conv2d(
                    p4_ch, p5_ch, kernel_size=3, stride=2, padding=1, bias=False
                ),
                LayerNorm2d(p5_ch, eps=1e-6),
                nn.GELU(),
            )
            stem_ch = 0
            if detr_detail_stem:
                stem_ch = 128
                self.vit_detail_stem = nn.Sequential(
                    nn.Conv2d(
                        self.in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False
                    ),
                    LayerNorm2d(32, eps=1e-6),
                    nn.GELU(),
                    nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                    LayerNorm2d(64, eps=1e-6),
                    nn.GELU(),
                    nn.Conv2d(
                        64, stem_ch, kernel_size=3, stride=2, padding=1, bias=False
                    ),
                    LayerNorm2d(stem_ch, eps=1e-6),
                    nn.GELU(),
                )
            else:
                self.vit_detail_stem = None
            self.level_strides = [
                self.token_stride // 2,
                self.token_stride,
                self.token_stride * 2,
            ]
            self.level_channels = [p3_vit_ch + stem_ch, p4_ch, p5_ch]
            self.out_channels = p5_ch
            self.num_taps = 3
            self.stride = max(self.level_strides)
        elif self.mode == "tokens":
            self.out_channels = self.hidden_size
            self.num_taps = len(self.layers)
            self.stride = self.token_stride
            self.level_channels: Optional[List[int]] = None
            self.level_strides: Optional[List[int]] = None
        else:
            strides = list(getattr(self, "_pyramid_strides", [self.max_stride]))
            channels = list(getattr(self, "_pyramid_channels", []))
            if not channels:
                raise ValueError(
                    f"Hierarchical bbox_detr backbone '{self.model_name}' exposed no "
                    "pyramid channels."
                )
            self.level_strides = strides
            self.level_channels = channels if len(channels) > 1 else None
            self.out_channels = channels[-1]
            self.num_taps = len(channels)
            self.stride = max(strides)
            self._freeze_dead_stage_params()

    def _freeze_dead_stage_params(self) -> None:
        """Exclude encoder parameters that do not feed the selected pyramid stages."""
        size = max(256, 4 * self.stride)
        was_training = self.enc.training
        self.enc.eval()
        x = torch.zeros(1, self.in_channels, size, size)
        try:
            with torch.enable_grad():
                feats = self._stage_maps(x)
                sum(f.float().mean() for f in feats).backward()
        finally:
            if was_training:
                self.enc.train()
        dead = [
            name
            for name, p in self.enc.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        for p in self.parameters():
            p.grad = None
        if dead:
            dead_names = set(dead)
            for name, p in self.enc.named_parameters():
                if name in dead_names:
                    p.requires_grad_(False)
            logger.info(
                f"{len(dead)} parameter tensors of '{self.model_name}' do not feed "
                f"pyramid stages {self.level_strides} (e.g. {dead[0]}); excluded from "
                "training."
            )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Feature maps of the tapped layers/stages.

        Args:
            x: ``(B, C, H, W)`` images in ``[0, 1]``; ``H`` and ``W`` must be
                multiples of :attr:`stride`.

        Returns:
            List of ``(B, C_i, H / s_i, W / s_i)`` maps (single-stride taps for
            plain ViT, or finest-to-coarsest pyramid stages for hierarchical
            encoders).
        """
        height, width = x.shape[-2:]
        if height % self.stride or width % self.stride:
            raise ValueError(
                f"The pretrained bbox_detr backbone needs input sides that are "
                f"multiples of {self.stride}, got {height}x{width}."
            )
        if self.mode == "tokens":
            taps = self.token_maps(x)
            if not self._detr_vit_sfp:
                return taps
            p4 = self.vit_p4_fuse(torch.cat(taps, dim=1))
            p3 = self.vit_p3_up(p4)
            if self.vit_detail_stem is not None:
                stem = self.vit_detail_stem(self._normalize(x))
                if stem.shape[-2:] != p3.shape[-2:]:
                    stem = nn.functional.interpolate(
                        stem, size=p3.shape[-2:], mode="bilinear", align_corners=False
                    )
                p3 = torch.cat([p3, stem], dim=1)
            p5 = self.vit_p5_down(p4)
            return [p3, p4, p5]
        return run_encoder(self._stage_maps, self._normalize(x))

    def encoder_param_groups(
        self,
        base_lr: float,
        encoder_lr_scale: Optional[float] = None,
        layer_decay: Optional[float] = None,
    ) -> Optional[List[Dict]]:
        """Optimizer groups with RF-DETR's layer-wise learning-rate decay."""
        scale = self.encoder_lr_scale if encoder_lr_scale is None else encoder_lr_scale
        decay = self.layer_decay if layer_decay is None else layer_decay
        enc = [(n, p) for n, p in self.enc.named_parameters() if p.requires_grad]
        if self.mode == "tokens":
            num_layers = max(self.layers) + 1
            depths = encoder_param_depths(
                enc, self.num_layers, after_depth=num_layers + 1
            )
        else:
            depths, num_buckets = _hierarchical_param_depths(enc, max_buckets=12)
            num_layers = num_buckets + 1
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
