"""Feature-pyramid neck that lets a plain (isotropic) ViT feed spatial heads.

A plain ViT -- DINOv2/v3, CLIP, SigLIP, MAE, ... -- emits every layer at a single
stride (its patch size). The sleap-nn decoder needs a multi-scale pyramid to
upsample through, so this neck turns one or more single-stride token maps into
four levels at strides ``s/4, s/2, s, 2s`` (``s`` = the token stride), in the
style of ViTDet's Simple Feature Pyramid (Li et al. 2022) and DPT's reassemble
stage (Ranftl et al. 2021):

* ``"dpt"`` -- one tapped transformer layer per level, shallowest to the finest
  level (the default: intermediate layers keep more spatial detail).
* ``"sfp"`` -- every level is built from the last tapped layer alone (ViTDet).

The pyramid then feeds the existing
:class:`~sleap_nn.architectures.encoder_decoder.Decoder` exactly like the stage
outputs of a hierarchical backbone, so heads need no changes.

:class:`ViTPoseDecoder` is the lighter alternative (``vit_decoder: classic`` /
``simple``): no pyramid and no UNet decoder, just the last token map upsampled
to the output stride as in ViTPose. :class:`PixelShufflePoseDecoder`
(``vit_decoder: pixshuf_s4`` / ``pixshuf_s4_s8``) is lighter still: two
``1x1 conv + PixelShuffle(2)`` stages to stride 4, with no transposed
convolutions, optionally fused with a stride-8 image stem
(:class:`Stride8DetailStem`).
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.convnext import LayerNorm2d as _TorchvisionLayerNorm2d

# Relative scale of each pyramid level w.r.t. the token grid: x4, x2, x1, x0.5.
PYRAMID_SCALES = (4.0, 2.0, 1.0, 0.5)


class LayerNorm2d(_TorchvisionLayerNorm2d):
    """LayerNorm over the channels of an NCHW map (torchvision's, as ConvNeXt uses).

    Checkpoints saved when this was a wrapper around an inner ``nn.LayerNorm``
    store its parameters as ``<prefix>norm.weight`` / ``norm.bias``; they are
    renamed on load so those models keep loading.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        """Initialize the norm."""
        super().__init__(num_channels, eps=eps)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("weight", "bias"):
            old = f"{prefix}norm.{name}"
            if old in state_dict:
                state_dict[prefix + name] = state_dict.pop(old)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def _resample(in_channels: int, scale: float) -> nn.Module:
    """Build the resampling op that takes the token grid to one pyramid level."""
    if scale == 4.0:
        mid = max(in_channels // 2, 1)
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, mid, kernel_size=2, stride=2),
            LayerNorm2d(mid),
            nn.GELU(),
            nn.ConvTranspose2d(mid, mid, kernel_size=2, stride=2),
        )
    if scale == 2.0:
        return nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
    if scale == 1.0:
        return nn.Identity()
    if scale == 0.5:
        return nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)
    raise ValueError(f"Unsupported pyramid scale: {scale}")


def _resampled_channels(in_channels: int, scale: float) -> int:
    """Number of channels `_resample` emits at a given scale."""
    return max(in_channels // 2, 1) if scale == 4.0 else in_channels


class ViTPyramidNeck(nn.Module):
    """Build a feature pyramid from single-stride ViT feature maps.

    Args:
        in_channels: Channel count of the ViT feature maps (its hidden size).
        out_channels: Channels of each output level, finest first (one per scale).
        num_inputs: Number of tapped layers fed to `forward`. ``"dpt"`` needs one
            per level; ``"sfp"`` uses only the last one.
        mode: ``"dpt"`` (one tapped layer per level) or ``"sfp"`` (the last
            tapped layer for every level).
        scales: The levels to build, as scale factors of the token grid, finest
            first -- a suffix of `PYRAMID_SCALES`. Levels finer than the model's
            output stride are left out: the decoder would never read them, and
            unread levels are parameters without a gradient (a DDP error).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: List[int],
        num_inputs: int = 4,
        mode: str = "dpt",
        scales: Sequence[float] = PYRAMID_SCALES,
    ) -> None:
        """Initialize the neck."""
        super().__init__()
        scales = [float(sc) for sc in scales]
        if mode not in ("dpt", "sfp"):
            raise ValueError(f"Unknown ViT neck mode {mode!r}; use 'dpt' or 'sfp'.")
        if len(out_channels) != len(scales):
            raise ValueError(
                f"ViT neck needs {len(scales)} output channel counts (one per level "
                f"at scales {scales}), got {list(out_channels)}."
            )
        if mode == "dpt" and num_inputs != len(scales):
            raise ValueError(
                f"The 'dpt' ViT neck taps one layer per pyramid level, so it needs "
                f"{len(scales)} layers, got {num_inputs}."
            )
        self.mode = mode
        self.in_channels = in_channels
        self.out_channels = list(out_channels)
        self.scales = scales

        self.levels = nn.ModuleList()
        for scale, c_out in zip(self.scales, self.out_channels):
            c_mid = _resampled_channels(in_channels, scale)
            self.levels.append(
                nn.Sequential(
                    _resample(in_channels, scale),
                    nn.Conv2d(c_mid, c_out, kernel_size=1, bias=False),
                    LayerNorm2d(c_out),
                    nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
                    LayerNorm2d(c_out),
                )
            )

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """Map tapped token maps to the pyramid, finest level first.

        Args:
            feats: Tapped ViT feature maps ``(B, in_channels, h, w)``, shallowest
                first.

        Returns:
            One map per level, at relative scales `self.scales` of the token grid.
        """
        if self.mode == "sfp":
            inputs = [feats[-1]] * len(self.levels)
        else:
            inputs = feats
        return [level(f) for level, f in zip(self.levels, inputs)]


class DetailStem(nn.Module):
    """Light convolutional stream giving a plain ViT high-resolution skips.

    A plain ViT's finest real features sit at its token stride (16), so the
    pyramid levels the neck synthesizes below it carry no image detail of their
    own. This stem (in the spirit of ViTMatte's detail-capture stream, Yao et al.
    2024) reads the image directly and emits features at strides 2, 4 and 8,
    which are concatenated with the neck levels at the same stride (or added as
    new, finer levels) before the decoder.

    Args:
        in_channels: Input image channels.
        channels: Output channels at strides 2, 4, 8 (in that order).
    """

    def __init__(self, in_channels: int = 3, channels: List[int] = (32, 64, 128)):
        """Initialize the stem."""
        super().__init__()
        self.channels = list(channels)
        self.stages = nn.ModuleList()
        c_in = in_channels
        for c_out in self.channels:
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
                    LayerNorm2d(c_out),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
                    LayerNorm2d(c_out),
                    nn.ReLU(inplace=True),
                )
            )
            c_in = c_out

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return features at strides 2, 4, 8 (finest first)."""
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


# Decoders that read a plain ViT's last token map directly (no pyramid, no UNet):
# the ViTPose ones (`ViTPoseDecoder`) and the pixel-shuffle ones
# (`PixelShufflePoseDecoder`; `_s8` adds the stride-8 image stem).
VIT_POSE_DECODERS = ("classic", "simple")
VIT_PIXSHUF_DECODERS = ("pixshuf_s4", "pixshuf_s4_s8")
VIT_DIRECT_DECODERS = VIT_POSE_DECODERS + VIT_PIXSHUF_DECODERS
VIT_DECODER_NORMS = ("batch", "group")
VIT_DECODER_UPSAMPLES = ("deconv", "pixelshuffle")


def _group_norm_groups(channels: int, target_groups: int = 16) -> int:
    """Largest divisor of ``channels`` that is ``<= target_groups``."""
    g = min(int(target_groups), int(channels))
    while g > 1 and (int(channels) % g) != 0:
        g -= 1
    return max(g, 1)


def _make_norm2d(
    channels: int, norm_type: str = "batch", num_groups: int = 16
) -> nn.Module:
    """Build BatchNorm2d or GroupNorm(16, C) for ViT decoder / detail skip."""
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type == "group":
        return nn.GroupNorm(_group_norm_groups(channels, num_groups), channels)
    raise ValueError(
        f"Unknown norm_type {norm_type!r}; use one of {VIT_DECODER_NORMS}."
    )


def fold_conv2d_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Return a bias-fused ``Conv2d`` algebraically equal to ``bn(conv(x))``."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        w = conv.weight.detach().float()
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = (
            bn.weight.detach().float()
            if bn.weight is not None
            else torch.ones_like(mean)
        )
        beta = (
            bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(mean)
        )
        scale = gamma * torch.rsqrt(var + float(bn.eps))
        fused.weight.copy_((w * scale.view(-1, 1, 1, 1)).to(dtype=conv.weight.dtype))
        b0 = (
            conv.bias.detach().float()
            if conv.bias is not None
            else torch.zeros_like(mean)
        )
        fused.bias.copy_(((b0 - mean) * scale + beta).to(dtype=conv.weight.dtype))
    return fused


def fold_conv_transpose2d_bn(
    deconv: nn.ConvTranspose2d, bn: nn.BatchNorm2d
) -> nn.ConvTranspose2d:
    """Return a bias-fused ``ConvTranspose2d`` algebraically equal to ``bn(deconv(x))``."""
    fused = nn.ConvTranspose2d(
        deconv.in_channels,
        deconv.out_channels,
        kernel_size=deconv.kernel_size,
        stride=deconv.stride,
        padding=deconv.padding,
        output_padding=deconv.output_padding,
        groups=deconv.groups,
        bias=True,
        dilation=deconv.dilation,
        padding_mode=deconv.padding_mode,
        device=deconv.weight.device,
        dtype=deconv.weight.dtype,
    )
    with torch.no_grad():
        w = deconv.weight.detach().float()
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = (
            bn.weight.detach().float()
            if bn.weight is not None
            else torch.ones_like(mean)
        )
        beta = (
            bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(mean)
        )
        scale = gamma * torch.rsqrt(var + float(bn.eps))
        if deconv.groups == 1:
            fused_w = w * scale.view(1, -1, 1, 1)
        else:
            g = int(deconv.groups)
            w_g = w.view(
                g,
                deconv.in_channels // g,
                deconv.out_channels // g,
                w.shape[2],
                w.shape[3],
            )
            s_g = scale.view(g, 1, deconv.out_channels // g, 1, 1)
            fused_w = (w_g * s_g).reshape_as(w)
        fused.weight.copy_(fused_w.to(dtype=deconv.weight.dtype))
        b0 = (
            deconv.bias.detach().float()
            if deconv.bias is not None
            else torch.zeros_like(mean)
        )
        fused.bias.copy_(((b0 - mean) * scale + beta).to(dtype=deconv.weight.dtype))
    return fused


def fold_all_conv_bn_for_export(module: nn.Module) -> int:
    """Recursively fold ``Conv2d/ConvTranspose2d + BatchNorm2d`` pairs in ``module``.

    Replaces folded ``BatchNorm2d`` slots inside ``nn.Sequential`` containers
    with ``nn.Identity()`` so positional indexing (such as
    :meth:`ViTDetailSkip.forward_with_stride2`) stays intact while emitting zero
    normalization ops on export. Call only on an ``eval()`` module prior to
    export or inference.

    Returns:
        Total number of ``BatchNorm2d`` layers algebraically folded.
    """
    n_folded = 0
    for child in module.modules():
        if not isinstance(child, nn.Sequential):
            continue
        keys = list(child._modules.keys())
        i = 0
        while i + 1 < len(keys):
            m0 = child._modules[keys[i]]
            m1 = child._modules[keys[i + 1]]
            if isinstance(m0, nn.Conv2d) and isinstance(m1, nn.BatchNorm2d):
                child._modules[keys[i]] = fold_conv2d_bn(m0, m1)
                child._modules[keys[i + 1]] = nn.Identity()
                n_folded += 1
                i += 2
            elif isinstance(m0, nn.ConvTranspose2d) and isinstance(m1, nn.BatchNorm2d):
                child._modules[keys[i]] = fold_conv_transpose2d_bn(m0, m1)
                child._modules[keys[i + 1]] = nn.Identity()
                n_folded += 1
                i += 2
            else:
                i += 1
    return n_folded


class PEPATCSUUpsample(nn.Module):
    """Target-conditioned "snake" refinement of a 2x upsampling stage.

    Refines the last 2x upsampling stage of :class:`ViTPoseDecoder` (typically
    stride 8 -> 4): orthogonal 1x5 + 5x1 strip convolutions on the coarser map
    predict sub-pixel resampling offsets (up to ``max_disp`` cells, through
    ``tanh``) and a spatial gate; the coarser map is resampled at the offset
    grid (``grid_sample``), its difference from plain bilinear upsampling is
    refined by a small bottleneck, and added to the upsampled map through the
    gate. Thin, curved structures can follow their own direction instead of the
    pixel grid.

    The offset head starts at zero and the gate bias at -2, so at step 0 the
    correction is ``sigmoid(-2) * refine(0)``, a small, constant contribution.
    Static shapes only (exports to ONNX). ~0.21M parameters at 256 channels.
    """

    def __init__(
        self,
        channels: int = 256,
        norm_type: str = "group",
        mid_channels: int = 64,
        max_disp: float = 1.5,
    ) -> None:
        """Build the strip context, offset / gate heads and the refinement."""
        super().__init__()
        c = int(channels)
        cm = int(mid_channels)
        self.channels = c
        self.mid_channels = cm
        self.max_disp = float(max_disp)

        self.reduce = nn.Sequential(
            nn.Conv2d(c, cm, kernel_size=1, bias=False),
            _make_norm2d(cm, norm_type),
            nn.GELU(),
        )
        # Orthogonal 1-D strip context for thin, curved 1-3 px structures.
        self.snake_h = nn.Sequential(
            nn.Conv2d(cm, cm, kernel_size=(1, 5), padding=(0, 2), groups=4, bias=False),
            _make_norm2d(cm, norm_type),
            nn.GELU(),
        )
        self.snake_v = nn.Sequential(
            nn.Conv2d(cm, cm, kernel_size=(5, 1), padding=(2, 0), groups=4, bias=False),
            _make_norm2d(cm, norm_type),
            nn.GELU(),
        )
        # Sub-pixel (2x2) offset prediction: 8 channels -> PixelShuffle(2) -> (dx, dy).
        self.offset_head = nn.Conv2d(cm, 8, kernel_size=3, padding=1, bias=True)
        # Target-conditioned spatial fusion gate: 4 channels -> PixelShuffle(2) -> (1, 2H, 2W).
        self.gate_head = nn.Conv2d(cm, 4, kernel_size=3, padding=1, bias=True)
        # Lightweight bottleneck refinement (~0.18M params at C=256, cm=64).
        self.refine = nn.Sequential(
            nn.Conv2d(c, cm, kernel_size=1, bias=False),
            _make_norm2d(cm, norm_type),
            nn.GELU(),
            nn.Conv2d(cm, c, kernel_size=3, padding=1, bias=False),
            _make_norm2d(c, norm_type),
        )
        self.reset_identity_init()

    def reset_identity_init(self) -> None:
        """Zero-init snake offsets and set conservative gate bias for stable startup."""
        nn.init.zeros_(self.offset_head.weight)
        if self.offset_head.bias is not None:
            nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        if self.gate_head.bias is not None:
            nn.init.constant_(self.gate_head.bias, -2.0)

    def fuse_bn_for_export(self) -> int:
        """Fold all ``Conv2d + BatchNorm2d`` pairs inside ``PEPATCSUUpsample``."""
        return fold_all_conv_bn_for_export(self)

    def forward(self, x_low: torch.Tensor, x_up: torch.Tensor) -> torch.Tensor:
        """Fuse snake-resampled stride-8 features ``x_low`` into 2x map ``x_up``.

        Args:
            x_low: ``(B, C, H, W)`` stride-8 feature map.
            x_up: ``(B, C, 2H, 2W)`` base 2x upsampled stride-4 feature map.
        """
        B, _, H, W = x_low.shape
        H2, W2 = H * 2, W * 2

        h = self.reduce(x_low)
        h = h + self.snake_h(h) + self.snake_v(h)

        raw_off = F.pixel_shuffle(self.offset_head(h), 2)  # (B, 2, 2H, 2W)
        off = torch.tanh(raw_off) * self.max_disp
        # Normalize cell displacements to [-1, 1] grid_sample coordinates.
        dx = off[:, 0] * (2.0 / float(W))
        dy = off[:, 1] * (2.0 / float(H))

        # Base grid aligned with F.interpolate(..., scale_factor=2, align_corners=False).
        xs = (torch.arange(W2, device=x_low.device, dtype=x_low.dtype) + 0.5) * (
            2.0 / float(W2)
        ) - 1.0
        ys = (torch.arange(H2, device=x_low.device, dtype=x_low.dtype) + 0.5) * (
            2.0 / float(H2)
        ) - 1.0
        base_x = xs.view(1, 1, W2).expand(B, H2, W2)
        base_y = ys.view(1, H2, 1).expand(B, H2, W2)
        grid = torch.stack([base_x + dx, base_y + dy], dim=-1)  # (B, 2H, 2W, 2)

        f_snake = F.grid_sample(
            x_low,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        f_bilin = F.interpolate(
            x_low, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        gate = torch.sigmoid(F.pixel_shuffle(self.gate_head(h), 2))  # (B, 1, 2H, 2W)
        delta = self.refine(f_snake - f_bilin)
        return x_up + gate * delta


class ViTPoseDecoder(nn.Module):
    """ViTPose-style decoder from a single ViT token map to a dense feature map.

    Unlike the pyramid neck + UNet decoder, this reads only the last token map
    (stride ``s``) and upsamples it to the output stride, as in ViTPose (Xu et al.
    2022):

    * ``"classic"`` -- ``log2(s / output_stride)`` upsampling stages at
      ``channels`` channels (2 stages, 256 channels for stride 16 -> 4):
      - ``upsample_type="deconv"`` (default): ``ConvTranspose2d(4x4, s2) -> Norm -> ReLU``
      - ``upsample_type="pixelshuffle"``: ``Conv2d(3x3, C -> 4C) -> PixelShuffle(2) -> Norm -> GELU``
      with ``norm_type="batch"`` (default ``BatchNorm2d``) or ``"group"``
      (``GroupNorm(16, C)``), plus optional ``use_pepa_tcsu=True``
      (:class:`PEPATCSUUpsample` refining the final stride 8 -> 4 stage).
    * ``"simple"`` -- ReLU, then bilinear upsampling by ``s / output_stride``,
      with no parameters. ViTPose follows it with a 3x3 conv to the heatmaps, so
      this decoder asks for a 3x3 head conv (``head_kernel_size``).

    Attributes:
        out_channels: Channels of the output feature map.
        head_kernel_size: Kernel size of the head conv that should read the output
            (1 for ``"classic"``, 3 for ``"simple"``); `Model` passes it to
            `Head.make_head` via the backbone.

    Args:
        in_channels: Channels of the token map (the ViT hidden size).
        kind: ``"classic"`` or ``"simple"``.
        upsample: Total upsampling factor ``s / output_stride`` (a power of two;
            ``"classic"`` needs at least 2).
        channels: Channels of the ``"classic"`` upsampling blocks.
        norm_type: ``"batch"`` (default) or ``"group"`` (``GroupNorm(16, C)``).
        upsample_type: ``"deconv"`` (default) or ``"pixelshuffle"``.
        use_pepa_tcsu: If ``True``, attach :class:`PEPATCSUUpsample` at the final
            2x upsampling stage (stride 8 -> 4).
        pepa_tcsu_norm_type: Optional norm override for :class:`PEPATCSUUpsample`
            (``"batch"`` or ``"group"``). ``None`` inherits ``norm_type``.
    """

    def __init__(
        self,
        in_channels: int,
        kind: str = "classic",
        upsample: int = 4,
        channels: int = 256,
        norm_type: str = "batch",
        upsample_type: str = "deconv",
        use_pepa_tcsu: bool = False,
        pepa_tcsu_norm_type: Optional[str] = None,
    ) -> None:
        """Initialize the decoder."""
        super().__init__()
        if kind not in VIT_POSE_DECODERS:
            raise ValueError(
                f"Unknown ViT decoder {kind!r}; use one of {VIT_POSE_DECODERS}."
            )
        if norm_type not in VIT_DECODER_NORMS:
            raise ValueError(
                f"Unknown norm_type {norm_type!r}; use one of {VIT_DECODER_NORMS}."
            )
        tcsu_norm = (
            norm_type if pepa_tcsu_norm_type is None else str(pepa_tcsu_norm_type)
        )
        if tcsu_norm not in VIT_DECODER_NORMS:
            raise ValueError(
                f"Unknown pepa_tcsu_norm_type {tcsu_norm!r}; use one of "
                f"{VIT_DECODER_NORMS}."
            )
        if upsample_type not in VIT_DECODER_UPSAMPLES:
            raise ValueError(
                f"Unknown upsample_type {upsample_type!r}; use one of {VIT_DECODER_UPSAMPLES}."
            )
        upsample = int(upsample)
        if upsample < 1 or upsample & (upsample - 1):
            raise ValueError(f"upsample must be a power of two, got {upsample}.")
        if kind == "classic" and upsample < 2:
            raise ValueError(
                "The 'classic' ViT decoder upsamples with stride-2 blocks, "
                f"so it needs an upsampling factor >= 2 (got {upsample})."
            )
        self.kind = kind
        self.upsample = upsample
        self.norm_type = norm_type
        self.pepa_tcsu_norm_type = tcsu_norm
        self.upsample_type = upsample_type
        self.use_pepa_tcsu = bool(use_pepa_tcsu)
        self.pepa_tcsu: Optional[PEPATCSUUpsample] = None
        self.stages: Optional[nn.ModuleList] = None

        if kind == "classic":
            n_stages = int(math.log2(upsample))
            if upsample_type == "deconv" and not self.use_pepa_tcsu:
                # Preserve exact Sequential state_dict layout (`layers.0`, `layers.1`, ...)
                # for full checkpoint compatibility with existing ViTPose runs.
                layers = []
                c_in = in_channels
                for _ in range(n_stages):
                    layers += [
                        nn.ConvTranspose2d(
                            c_in,
                            channels,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                            bias=False,
                        ),
                        _make_norm2d(channels, norm_type),
                        nn.ReLU(inplace=True),
                    ]
                    c_in = channels
                self.layers = nn.Sequential(*layers)
            else:
                self.layers = None
                self.stages = nn.ModuleList()
                c_in = in_channels
                for _ in range(n_stages):
                    if upsample_type == "pixelshuffle":
                        stage = nn.Sequential(
                            nn.Conv2d(
                                c_in,
                                channels * 4,
                                kernel_size=3,
                                stride=1,
                                padding=1,
                                bias=False,
                            ),
                            nn.PixelShuffle(2),
                            _make_norm2d(channels, norm_type),
                            nn.GELU(),
                        )
                    else:
                        stage = nn.Sequential(
                            nn.ConvTranspose2d(
                                c_in,
                                channels,
                                kernel_size=4,
                                stride=2,
                                padding=1,
                                bias=False,
                            ),
                            _make_norm2d(channels, norm_type),
                            nn.ReLU(inplace=True),
                        )
                    self.stages.append(stage)
                    c_in = channels
                if self.use_pepa_tcsu:
                    self.pepa_tcsu = PEPATCSUUpsample(
                        channels=channels,
                        norm_type=tcsu_norm,
                    )
            self.out_channels = int(channels)
            self.head_kernel_size = 1
        else:
            self.layers = None
            self.out_channels = int(in_channels)
            self.head_kernel_size = 3

    def reset_identity_init(self) -> None:
        """Restore zero-init offsets on optional PEPA TCSU block."""
        if self.pepa_tcsu is not None:
            self.pepa_tcsu.reset_identity_init()

    def fuse_bn_for_export(self) -> int:
        """Fold all ``Conv2d/ConvTranspose2d + BatchNorm2d`` pairs in-place."""
        return fold_all_conv_bn_for_export(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample a ``(B, C, h, w)`` token map by ``self.upsample``."""
        if self.layers is not None:
            return self.layers(x)
        if self.stages is not None:
            n_stages = len(self.stages)
            for idx, stage in enumerate(self.stages):
                x_prev = x
                x = stage(x)
                if (
                    self.pepa_tcsu is not None
                    and idx == n_stages - 1
                    and x_prev.shape[1] == x.shape[1]
                ):
                    x = self.pepa_tcsu(x_prev, x)
            return x
        # ViTPose's order: ReLU on the token map, then upsample.
        x = F.relu(x)
        if self.upsample > 1:
            x = F.interpolate(
                x, scale_factor=self.upsample, mode="bilinear", align_corners=False
            )
        return x


class Stride8DetailStem(nn.Module):
    """Stride-8 image stem gated into a stride-8 decoder map.

    Three ``3x3`` stride-2 ``Conv2d + BatchNorm2d + ReLU`` stages take the
    (normalized) image to stride 8 (``in_channels -> max(16, mid/2) -> mid ->
    mid``), a ``1x1`` conv projects to ``out_channels``, and the result is
    blended into the decoder map through a learned scalar gate:
    ``feat + sigmoid(anchor_gamma) * (stem - feat)``. The gate starts nearly
    closed (``sigmoid(-3) ~ 0.05``). Every BatchNorm folds into its conv
    (:func:`fold_all_conv_bn_for_export`), so exported graphs have no
    normalization ops.

    Args:
        in_channels: Image channels.
        mid_channels: Channels of the last two stages.
        out_channels: Channels of the decoder map it is fused into.
        anchor_gamma_init: Initial gate logit.
    """

    def __init__(
        self,
        in_channels: int = 3,
        mid_channels: int = 64,
        out_channels: int = 96,
        anchor_gamma_init: float = -3.0,
    ) -> None:
        """Initialize the stem."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.out_channels = int(out_channels)
        self.anchor_gamma_init = float(anchor_gamma_init)
        c1 = max(16, self.mid_channels // 2)
        c2 = self.mid_channels
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Conv2d(c2, self.out_channels, kernel_size=1, bias=True)
        self.anchor_gamma = nn.Parameter(
            torch.tensor([self.anchor_gamma_init], dtype=torch.float32)
        )

    def reset_zero_init(self) -> None:
        """Restore the initial gate logit (after a global weight init)."""
        with torch.no_grad():
            self.anchor_gamma.fill_(self.anchor_gamma_init)

    def fuse_bn_for_export(self) -> int:
        """Fold the stem's ``Conv2d + BatchNorm2d`` pairs in place."""
        return fold_all_conv_bn_for_export(self)

    def forward(self, image: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """Blend the stem's stride-8 map of ``image`` into ``feat``.

        Args:
            image: ``(B, in_channels, H, W)`` normalized image.
            feat: ``(B, out_channels, H/8, W/8)`` decoder map. The stem output is
                bilinearly resized to its size if they differ.

        Returns:
            ``(B, out_channels, H/8, W/8)``.
        """
        d_s8 = self.proj(self.stem(image))
        if d_s8.shape[-2:] != feat.shape[-2:]:
            d_s8 = F.interpolate(
                d_s8, size=feat.shape[-2:], mode="bilinear", align_corners=False
            )
        gate = torch.sigmoid(self.anchor_gamma)
        return feat + gate * (d_s8 - feat)


class PixelShufflePoseDecoder(nn.Module):
    """Stride-16 token map to a stride-4 map with two pixel-shuffle stages.

    ``1x1 Conv -> PixelShuffle(2) -> GELU`` takes the token map to stride 8
    with ``mid_channels``; a depthwise ``3x3`` conv, then ``1x1 Conv ->
    PixelShuffle(2) -> GELU`` take it to stride 4 with ``out_channels``. No
    transposed convolutions and no normalization, so it is cheap on TensorRT.
    With ``use_s8_stem`` a :class:`Stride8DetailStem` on the normalized image
    is gated into the stride-8 map (``vit_decoder: pixshuf_s4_s8``), adding
    real image detail the token grid lacks.

    Attributes:
        out_channels: Channels of the output map.
        head_kernel_size: Kernel size of the head conv reading the output (1).
        detail_stem: The :class:`Stride8DetailStem` (``None`` without
            ``use_s8_stem``).

    Args:
        in_channels: Channels of the token map (the ViT hidden size).
        mid_channels: Channels at stride 8.
        out_channels: Channels at stride 4.
        use_s8_stem: Add the stride-8 image stem; :meth:`forward` then needs
            the image.
        in_img_channels: Image channels (for the stem).
        detail_channels: Width of the stem's stages.
        anchor_gamma_init: Initial gate logit of the stem.
    """

    def __init__(
        self,
        in_channels: int = 768,
        mid_channels: int = 96,
        out_channels: int = 48,
        use_s8_stem: bool = False,
        in_img_channels: int = 3,
        detail_channels: int = 64,
        anchor_gamma_init: float = -3.0,
    ) -> None:
        """Initialize the decoder."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.out_channels = int(out_channels)
        self.use_s8_stem = bool(use_s8_stem)
        self.head_kernel_size = 1
        if self.mid_channels < 1 or self.out_channels < 1:
            raise ValueError(
                "PixelShufflePoseDecoder needs positive channel counts, got "
                f"mid_channels={mid_channels}, out_channels={out_channels}."
            )
        self.up1 = nn.Sequential(
            nn.Conv2d(self.in_channels, self.mid_channels * 4, kernel_size=1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.detail_stem: Optional[Stride8DetailStem] = None
        if self.use_s8_stem:
            self.detail_stem = Stride8DetailStem(
                in_channels=int(in_img_channels),
                mid_channels=int(detail_channels),
                out_channels=self.mid_channels,
                anchor_gamma_init=float(anchor_gamma_init),
            )
        self.up2 = nn.Sequential(
            nn.Conv2d(
                self.mid_channels,
                self.mid_channels,
                kernel_size=3,
                padding=1,
                groups=self.mid_channels,
            ),
            nn.Conv2d(self.mid_channels, self.out_channels * 4, kernel_size=1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )

    def reset_identity_init(self) -> None:
        """Restore the stem's initial gate logit (after a global weight init)."""
        if self.detail_stem is not None:
            self.detail_stem.reset_zero_init()

    def fuse_bn_for_export(self) -> int:
        """Fold the stem's ``Conv2d + BatchNorm2d`` pairs in place."""
        return fold_all_conv_bn_for_export(self)

    def forward(
        self, token_map: torch.Tensor, image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Upsample ``(B, C, H/16, W/16)`` tokens to ``(B, out_channels, H/4, W/4)``.

        Args:
            token_map: The last tapped token map.
            image: ``(B, in_img_channels, H, W)`` normalized image; required
                with the stride-8 stem, ignored without it.
        """
        feat = self.up1(token_map)
        if self.detail_stem is not None:
            if image is None:
                raise ValueError(
                    "PixelShufflePoseDecoder with use_s8_stem needs the normalized "
                    "image (forward(token_map, image))."
                )
            feat = self.detail_stem(image, feat)
        return self.up2(feat)


class ViTDetailSkip(nn.Module):
    """Lightweight stride-4 detail skip fused laterally into ``ViTPoseDecoder``.

    A small convolutional stem on the input image (two stride-2 convolutions)
    gives a stride-4 map whose 1x1 projection is added to the decoder's output,
    so thin 1-3 px structures that a stride-16 ViT token grid blurs out can still
    be localized, without a UNet pyramid.

    Options:
      * ``norm_type="group"``: ``GroupNorm(16, C)`` instead of BatchNorm2d.
      * ``use_strip_conv=True``: orthogonal ``1x7 + 7x1`` depthwise strip
        convolution branches at stride 4, for thin elongated structures at any
        orientation.
      * ``anchor_gate=True``: fuse through a learned scalar gate,
        ``F_out = F_vit + sigmoid(gamma) * (F_skip - F_vit)``, with ``gamma``
        initialized to ``-4.0`` (``sigmoid(-4.0) ~= 0.018``). When ``False``,
        the fusion is ``F_vit + F_skip`` with a zero-initialized projection, so
        the decoder starts unchanged.

    Args:
        in_channels: Input image channels (typically 3).
        out_channels: Output channels matching ``ViTPoseDecoder.out_channels``
            (typically 256).
        mid_channels: Hidden channels at stride 4 (default 64; stride-2 conv
            uses ``mid_channels // 2`` = 32).
        norm_type: ``"batch"`` (default) or ``"group"``.
        use_strip_conv: Enable the orthogonal ``1x7 + 7x1`` strip convolutions.
        anchor_gate: Fuse through the scalar gate (see above).
        anchor_gamma_init: Initial value of ``anchor_gamma`` (default ``-4.0``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        mid_channels: int = 64,
        norm_type: str = "batch",
        use_strip_conv: bool = False,
        anchor_gate: bool = False,
        anchor_gamma_init: float = -4.0,
    ) -> None:
        """Build the stride-4 stem, the optional strips and the projection."""
        super().__init__()
        c1 = max(int(mid_channels) // 2, 8)
        c2 = max(int(mid_channels), 16)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.mid_channels = c2
        self.norm_type = norm_type
        self.use_strip_conv = bool(use_strip_conv)
        self.anchor_gate = bool(anchor_gate)
        self.anchor_gamma_init = float(anchor_gamma_init)
        self.stride2_channels = c1
        act_cls = nn.GELU if norm_type == "group" else lambda: nn.ReLU(inplace=True)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            _make_norm2d(c1, norm_type),
            act_cls(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            _make_norm2d(c2, norm_type),
            act_cls(),
        )
        if self.use_strip_conv:
            # Orthogonal 1x7 + 7x1 depthwise strip convolutions.
            self.strip_h = nn.Sequential(
                nn.Conv2d(
                    c2, c2, kernel_size=(1, 7), padding=(0, 3), groups=c2, bias=False
                ),
                nn.Conv2d(c2, c2, kernel_size=1, bias=False),
                _make_norm2d(c2, norm_type),
                nn.GELU(),
            )
            self.strip_v = nn.Sequential(
                nn.Conv2d(
                    c2, c2, kernel_size=(7, 1), padding=(3, 0), groups=c2, bias=False
                ),
                nn.Conv2d(c2, c2, kernel_size=1, bias=False),
                _make_norm2d(c2, norm_type),
                nn.GELU(),
            )
        else:
            self.strip_h = None
            self.strip_v = None
        self.proj = nn.Conv2d(c2, out_channels, kernel_size=1, stride=1, padding=0)
        if self.anchor_gate:
            self.anchor_gamma = nn.Parameter(
                torch.full((1,), self.anchor_gamma_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("anchor_gamma", None)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Restore identity-safe initialization after global weight init."""
        if self.anchor_gate:
            if self.anchor_gamma is not None:
                nn.init.constant_(self.anchor_gamma, self.anchor_gamma_init)
        else:
            nn.init.zeros_(self.proj.weight)
            if self.proj.bias is not None:
                nn.init.zeros_(self.proj.bias)

    def fuse_bn_for_export(self) -> int:
        """Fold all ``Conv2d + BatchNorm2d`` pairs inside ``ViTDetailSkip``."""
        return fold_all_conv_bn_for_export(self)

    def forward_with_stride2(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(stride4_detail_map, stride2_stem_feat)`` without extra stem ops."""
        h2 = self.stem[2](self.stem[1](self.stem[0](x)))
        h4 = self.stem[5](self.stem[4](self.stem[3](h2)))
        if self.strip_h is not None and self.strip_v is not None:
            h4 = h4 + self.strip_h(h4) + self.strip_v(h4)
        return self.proj(h4), h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return stride-4 detail map ``(B, out_channels, H/4, W/4)``."""
        f_skip, _ = self.forward_with_stride2(x)
        return f_skip

    def fuse_with_stride2(
        self, f_vit: torch.Tensor, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse detail skip extracted from ``x`` with ``f_vit`` and return stride-2 features."""
        f_skip, h2 = self.forward_with_stride2(x)
        if self.anchor_gate and self.anchor_gamma is not None:
            gate = torch.sigmoid(self.anchor_gamma.to(dtype=f_vit.dtype))
            return f_vit + gate * (f_skip - f_vit), h2
        return f_vit + f_skip, h2

    def fuse(self, f_vit: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Fuse detail skip extracted from ``x`` with ``f_vit``."""
        out, _ = self.fuse_with_stride2(f_vit, x)
        return out


class SAGEMultiDepthFusion(nn.Module):
    """Lightweight multi-depth ViT token fusion (SAGE).

    Fuses shallower/intermediate ViT token taps (e.g., layers 6 and 9) into the
    deepest tapped token map (e.g., layer 12) via zero-initialized 1x1
    bottleneck projections with learnable per-tap residual gates. Identity-
    preserving at initialization and static-shape compatible for ONNX/TensorRT
    export.

    Args:
        in_channels: Channel width of the ViT token maps.
        num_aux_taps: Number of auxiliary (non-final) tapped layers to fuse.
        bottleneck_channels: Hidden channel width of each 1x1 bottleneck.
        norm_type: ``"batch"`` (default) or ``"group"`` (``GroupNorm(16, C)``).
    """

    def __init__(
        self,
        in_channels: int,
        num_aux_taps: int = 2,
        bottleneck_channels: int = 64,
        norm_type: str = "batch",
    ) -> None:
        """Initialize the bottleneck projections and residual gates."""
        super().__init__()
        if norm_type not in VIT_DECODER_NORMS:
            raise ValueError(
                f"Unknown norm_type {norm_type!r}; use one of {VIT_DECODER_NORMS}."
            )
        if int(num_aux_taps) < 1:
            raise ValueError(f"num_aux_taps must be >= 1, got {num_aux_taps}.")
        if int(bottleneck_channels) < 1:
            raise ValueError(
                f"bottleneck_channels must be >= 1, got {bottleneck_channels}."
            )
        self.in_channels = int(in_channels)
        self.num_aux_taps = int(num_aux_taps)
        self.bottleneck_channels = int(bottleneck_channels)
        self.norm_type = norm_type
        self.projs = nn.ModuleList()
        for _ in range(self.num_aux_taps):
            self.projs.append(
                nn.Sequential(
                    nn.Conv2d(
                        self.in_channels,
                        self.bottleneck_channels,
                        kernel_size=1,
                        bias=False,
                    ),
                    _make_norm2d(self.bottleneck_channels, norm_type),
                    nn.GELU(),
                    nn.Conv2d(
                        self.bottleneck_channels,
                        self.in_channels,
                        kernel_size=1,
                        bias=True,
                    ),
                )
            )
        self.gates = nn.Parameter(torch.zeros(self.num_aux_taps))
        self.reset_identity_init()

    def reset_identity_init(self) -> None:
        """Zero-init output projections and gates so step 0 equals the deepest tap."""
        for proj in self.projs:
            last = proj[-1]
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)
        nn.init.zeros_(self.gates)

    def fuse_bn_for_export(self) -> int:
        """Fold all ``Conv2d + BatchNorm2d`` pairs inside ``SAGEMultiDepthFusion``."""
        return fold_all_conv_bn_for_export(self)

    def forward(self, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Fuse ``taps[:-1]`` into ``taps[-1]``; expects ``len(taps) == num_aux_taps + 1``."""
        if len(taps) != self.num_aux_taps + 1:
            raise ValueError(
                f"Expected {self.num_aux_taps + 1} token taps, got {len(taps)}."
            )
        out = taps[-1]
        for idx, (feat, proj) in enumerate(zip(taps[:-1], self.projs)):
            g = torch.tanh(self.gates[idx]).to(dtype=out.dtype)
            out = out + g * proj(feat)
        return out


class ImCorrRefinementHead(nn.Module):
    """Local stride-2 sub-pixel refinement head (ImCorr).

    Reads the stride-2 detail feature map ``feat_s2`` from :class:`ViTDetailSkip`
    and coarse keypoint coordinates ``coarse_xy`` (in crop pixels), samples a
    static ``window x window`` (default 5x5) local patch around every keypoint
    with a single ``F.grid_sample(..., align_corners=False)`` call, and predicts
    a bounded continuous sub-pixel offset ``(dx, dy)`` in crop pixels.
    Zero-initialized final layer guarantees exact coarse-peak parity at step 0
    while keeping static shapes for ONNX/TensorRT export.

    Args:
        in_channels: Channel width of the input detail feature map.
        num_nodes: Number of keypoint channels ``K``.
        proj_channels: Projected channel count before patch flattening.
        window: Odd local patch side length (default 5).
        hidden_dim: Hidden MLP dimension (default 32).
        max_offset: Maximum predicted offset magnitude in crop pixels.
        feature_stride: Spatial stride of ``feat_s2`` relative to crop pixels.
    """

    def __init__(
        self,
        in_channels: int,
        num_nodes: int,
        proj_channels: int = 16,
        window: int = 5,
        hidden_dim: int = 32,
        max_offset: float = 4.0,
        feature_stride: int = 2,
    ) -> None:
        """Initialize the 1x1 feature projection, patch offset grid, and MLP."""
        super().__init__()
        if int(window) < 1 or int(window) % 2 == 0:
            raise ValueError(f"window must be a positive odd integer, got {window}.")
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.proj_channels = int(proj_channels)
        self.window = int(window)
        self.hidden_dim = int(hidden_dim)
        self.max_offset = float(max_offset)
        self.feature_stride = int(feature_stride)

        self.feat_proj = nn.Conv2d(
            self.in_channels, self.proj_channels, kernel_size=1, bias=True
        )
        patch_dim = self.proj_channels * self.window * self.window
        self.mlp = nn.Sequential(
            nn.Linear(patch_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 2),
        )
        half = self.window // 2
        offs = torch.arange(-half, half + 1, dtype=torch.float32)
        gy, gx = torch.meshgrid(offs, offs, indexing="ij")
        # Shape (1, 1, W*W, 2) in feature-stride cell units: (dx_cell, dy_cell).
        self.register_buffer(
            "patch_offsets",
            torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).view(1, 1, -1, 2),
            persistent=False,
        )
        self.reset_identity_init()

    def reset_identity_init(self) -> None:
        """Zero-init output offset projection for exact identity at initialization."""
        last = self.mlp[-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def slice_nodes(self, idx: Sequence[int]) -> None:
        """Update node metadata cleanly (shared MLP is node-count agnostic)."""
        self.num_nodes = len(idx)

    def forward(
        self, feat_s2: torch.Tensor, coarse_xy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine ``coarse_xy (B, K, 2)`` in crop pixels using ``feat_s2``.

        Args:
            feat_s2: ``(B, C, H/s, W/s)`` detail feature map at ``feature_stride``.
            coarse_xy: ``(B, K, 2)`` coarse coordinates in crop pixels.

        Returns:
            ``(refined_xy, delta_xy)`` both of shape ``(B, K, 2)`` in crop pixels.
        """
        B, _, hs, ws = feat_s2.shape
        K = coarse_xy.shape[1]
        n_pts = self.window * self.window

        f_p = self.feat_proj(feat_s2)  # (B, P, hs, ws)
        # Convert crop pixels -> feature-stride cell coordinates.
        c_s2 = coarse_xy.to(dtype=f_p.dtype) / float(self.feature_stride)
        pts_s2 = c_s2.unsqueeze(2) + self.patch_offsets.to(
            device=f_p.device, dtype=f_p.dtype
        )  # (B, K, n_pts, 2)

        # Normalize to [-1, 1] for align_corners=False: (x + 0.5) * 2 / W - 1.
        gx = (pts_s2[..., 0] + 0.5) * (2.0 / float(ws)) - 1.0
        gy = (pts_s2[..., 1] + 0.5) * (2.0 / float(hs)) - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # (B, K, n_pts, 2)

        sampled = F.grid_sample(
            f_p,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # (B, P, K, n_pts)
        tokens = sampled.permute(0, 2, 1, 3).reshape(B * K, self.proj_channels * n_pts)
        delta = torch.tanh(self.mlp(tokens)).reshape(B, K, 2) * self.max_offset
        refined = coarse_xy.to(dtype=delta.dtype) + delta
        return refined, delta
