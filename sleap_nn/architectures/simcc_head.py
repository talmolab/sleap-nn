"""SimCC-1D sub-pixel coordinate classification head, necks, and losses for top-down pose.

General-purpose, pure ONNX opset-17 implementation designed for high-throughput
TensorRT deployment without custom plugins and with zero BatchNorm/GroupNorm/
InstanceNorm ops after export folding:

- :class:`SimCCStride16Neck` (``simcc_a``): pure token-space 1x1 projection + GELU
  at stride 16 (zero 2D deconvs, zero normalization ops).
- :class:`Stride8DetailStem` + :class:`SimCCStride8Neck` (``simcc_b``): lightweight
  3-stage foldable-BN stride-8 detail stem fused with 2x-upsampled ViT tokens via
  an AnchorUp scalar gate before marginal X/Y pooling.
- :class:`SimCC1DHead`: per-keypoint marginal X/Y mean+max pooling followed by 1D
  linear classifiers producing ``2x`` sub-pixel bins (``0.5 px`` resolution).
- :class:`SimCCDecodeStatic`: static expected-value soft-argmax decoder in
  normalized ``[0, 1]`` coordinates (maximizing IEEE FP16 precision) rescaled to
  crop pixel space, corrected for the truncation of the training targets at the
  crop borders.
- :class:`ProbPoseSimCCHead`: per-keypoint ``(in_crop, visible, oob)`` logits and
  optional crop-level ``ProbPoseEOKS`` logit directly from SimCC 1D marginals and
  shared neck features (using native ``nn.LayerNorm``).
- Supervision helpers: masked 1D Gaussian KL-divergence loss, OHKM and SimCC EOKS
  loss; :func:`simcc_confmaps` draws the marginals as 2D confidence maps.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sleap_nn.architectures.vit_neck import fold_all_conv_bn_for_export

SIMCC_VARIANTS: Tuple[str, ...] = ("simcc_a", "simcc_b")

_HW_RE = re.compile(r"^(\d+)x(\d+)$", re.IGNORECASE)
_SPLIT_RE = re.compile(r"^s(\d+(?:\.\d+)?)$", re.IGNORECASE)
_KP_RE = re.compile(r"^k(\d+)$", re.IGNORECASE)
_UP_RE = re.compile(r"^u(bilinear|pixelshuffle)$", re.IGNORECASE)


@dataclass(frozen=True)
class SimCCSpec:
    """Resolved architectural specification for a SimCC-1D ViT pose decoder.

    Parsed from ``vit_decoder`` strings of the form:
      - ``"simcc_a"`` / ``"simcc_b"`` (defaults to ``img_hw=(320, 192)``)
      - ``"simcc_a:320x192"`` / ``"simcc_b:320x192"``
      - Optional suffixes: ``:s2`` (split_ratio), ``:k16`` (kp_channels),
        ``:ubilinear`` / ``:upixelshuffle`` (simcc_b upsample mode).
    """

    variant: str = "simcc_a"
    img_hw: Tuple[int, int] = (320, 192)
    split_ratio: float = 2.0
    kp_channels: int = 16
    upsample_mode: str = "bilinear"

    @property
    def expected_output_stride(self) -> int:
        """Output stride of the variant's neck (the head's ``output_stride``)."""
        return 8 if self.variant == "simcc_b" else 16

    @property
    def num_bins_x(self) -> int:
        """Number of x bins."""
        return int(round(self.img_hw[1] * float(self.split_ratio)))

    @property
    def num_bins_y(self) -> int:
        """Number of y bins."""
        return int(round(self.img_hw[0] * float(self.split_ratio)))

    def feat_hw(self, token_stride: int = 16) -> Tuple[int, int]:
        """``(H, W)`` of the neck's feature map for an ``img_hw`` crop."""
        h, w = int(self.img_hw[0]), int(self.img_hw[1])
        gh, gw = h // int(token_stride), w // int(token_stride)
        if self.variant == "simcc_b":
            return (gh * 2, gw * 2)
        return (gh, gw)


def is_simcc_vit_decoder(vit_decoder: Optional[str]) -> bool:
    """Return True iff ``vit_decoder`` selects a SimCC-1D decoder variant."""
    if not isinstance(vit_decoder, str):
        return False
    base = vit_decoder.strip().lower().split(":", 1)[0]
    return base in SIMCC_VARIANTS


def parse_simcc_decoder_spec(
    vit_decoder: str,
    *,
    img_hw_override: Optional[Tuple[int, int]] = None,
    split_ratio_override: Optional[float] = None,
    kp_channels_override: Optional[int] = None,
    upsample_mode_override: Optional[str] = None,
) -> SimCCSpec:
    """Parse a ``vit_decoder`` string such as ``'simcc_b:320x192'`` into :class:`SimCCSpec`."""
    if not isinstance(vit_decoder, str):
        raise ValueError(f"Expected string vit_decoder, got {vit_decoder!r}.")
    parts = [p.strip() for p in vit_decoder.strip().split(":") if p.strip()]
    if not parts:
        raise ValueError(f"Empty vit_decoder string: {vit_decoder!r}.")
    variant = parts[0].lower()
    if variant not in SIMCC_VARIANTS:
        raise ValueError(
            f"Unknown SimCC vit_decoder variant {variant!r}; expected one of {SIMCC_VARIANTS}."
        )

    img_hw: Tuple[int, int] = (320, 192)
    split_ratio: float = 2.0
    kp_channels: int = 8 if variant == "simcc_b" else 16
    upsample_mode: str = "bilinear"

    for token in parts[1:]:
        m = _HW_RE.match(token)
        if m:
            img_hw = (int(m.group(1)), int(m.group(2)))
            continue
        m = _SPLIT_RE.match(token)
        if m:
            split_ratio = float(m.group(1))
            continue
        m = _KP_RE.match(token)
        if m:
            kp_channels = int(m.group(1))
            continue
        m = _UP_RE.match(token)
        if m:
            upsample_mode = m.group(1).lower()
            continue
        raise ValueError(
            f"Unrecognized SimCC decoder option {token!r} in {vit_decoder!r}. "
            "Use e.g. 'simcc_a:320x192' or 'simcc_b:320x192:s2:k8:ubilinear'."
        )

    if img_hw_override is not None:
        img_hw = (int(img_hw_override[0]), int(img_hw_override[1]))
    if split_ratio_override is not None:
        split_ratio = float(split_ratio_override)
    if kp_channels_override is not None:
        kp_channels = int(kp_channels_override)
    if upsample_mode_override is not None:
        upsample_mode = str(upsample_mode_override).strip().lower()

    if img_hw[0] <= 0 or img_hw[1] <= 0:
        raise ValueError(f"SimCC img_hw must be positive, got {img_hw}.")
    if split_ratio <= 0.0:
        raise ValueError(f"SimCC split_ratio must be positive, got {split_ratio}.")
    if kp_channels <= 0:
        raise ValueError(f"SimCC kp_channels must be positive, got {kp_channels}.")
    if upsample_mode not in ("bilinear", "pixelshuffle"):
        raise ValueError(
            f"SimCC upsample_mode must be 'bilinear' or 'pixelshuffle', got {upsample_mode!r}."
        )
    return SimCCSpec(
        variant=variant,
        img_hw=img_hw,
        split_ratio=split_ratio,
        kp_channels=kp_channels,
        upsample_mode=upsample_mode,
    )


# ==============================================================================
# 1. SIMCC NECK MODULES (STRIDE 16 & FOLDABLE-BN STRIDE 8 DETAIL STEM)
# ==============================================================================


class SimCCStride16Neck(nn.Module):
    """Pure token-space 1x1 projection + GELU neck at stride 16 (zero 2D deconvs)."""

    def __init__(self, in_channels: int = 768, out_channels: int = 256) -> None:
        """Initialize the layers."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.head_kernel_size = 1
        self.shared_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=True),
            nn.GELU(),
        )

    def fuse_bn_for_export(self) -> int:
        """Fold foldable BatchNorms into their convs; returns how many were folded."""
        return 0

    def forward(
        self, token_map: torch.Tensor, norm_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Map tokens ``(B, D, h, w)`` to ``(B, C, h, w)``."""
        del norm_image
        return self.shared_proj(token_map)


class Stride8DetailStem(nn.Module):
    """Lightweight 3-stage foldable-BN stride-8 stem (3 -> mid/2 -> mid -> mid -> out).

    Every ``Conv2d + BatchNorm2d`` pair folds algebraically via
    :func:`fold_all_conv_bn_for_export` so exported ONNX/TensorRT graphs emit
    exact zero ``BatchNormalization`` operators.
    """

    def __init__(
        self,
        in_channels: int = 3,
        mid_channels: int = 64,
        out_channels: int = 256,
        anchor_gamma_init: float = -3.0,
    ) -> None:
        """Initialize the layers."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.out_channels = int(out_channels)
        self.anchor_gamma_init = float(anchor_gamma_init)
        c1 = max(16, self.mid_channels // 2)
        c2 = self.mid_channels
        self.stem = nn.Sequential(
            nn.Conv2d(
                self.in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Conv2d(c2, self.out_channels, kernel_size=1, bias=True)
        self.anchor_gamma = nn.Parameter(
            torch.tensor([self.anchor_gamma_init], dtype=torch.float32)
        )

    def reset_zero_init(self) -> None:
        """Restore conservative AnchorUp gate init after global xavier init."""
        with torch.no_grad():
            self.anchor_gamma.fill_(self.anchor_gamma_init)

    def fuse_bn_for_export(self) -> int:
        """Fold foldable BatchNorms into their convs; returns how many were folded."""
        return int(fold_all_conv_bn_for_export(self))

    def forward(
        self, norm_image: torch.Tensor, feat_s8_vit: torch.Tensor
    ) -> torch.Tensor:
        """Blend the image stem into the stride-8 ViT features."""
        d_s8 = self.proj(self.stem(norm_image))
        if d_s8.shape[-2:] != feat_s8_vit.shape[-2:]:
            d_s8 = F.interpolate(
                d_s8, size=feat_s8_vit.shape[-2:], mode="bilinear", align_corners=False
            )
        gate = torch.sigmoid(self.anchor_gamma)
        return feat_s8_vit + gate * (d_s8 - feat_s8_vit)


class SimCCStride8Neck(nn.Module):
    """Detail-enhanced stride-8 SimCC neck fusing 2x-upsampled ViT tokens + Stride8DetailStem."""

    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 256,
        in_img_channels: int = 3,
        detail_channels: int = 64,
        upsample_mode: str = "bilinear",
    ) -> None:
        """Initialize the layers."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.upsample_mode = str(upsample_mode).strip().lower()
        self.head_kernel_size = 1

        if self.upsample_mode == "pixelshuffle":
            self.token_up = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, self.out_channels * 4, kernel_size=1, bias=True
                ),
                nn.PixelShuffle(2),
                nn.GELU(),
            )
        elif self.upsample_mode == "bilinear":
            self.token_up = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, self.out_channels, kernel_size=1, bias=True
                ),
                nn.GELU(),
            )
        else:
            raise ValueError(
                f"Unsupported upsample_mode {upsample_mode!r}; use 'bilinear' or 'pixelshuffle'."
            )

        self.detail_stem = Stride8DetailStem(
            in_channels=in_img_channels,
            mid_channels=detail_channels,
            out_channels=self.out_channels,
        )

    def reset_identity_init(self) -> None:
        """Restore the stem gate init after a global weight init."""
        self.detail_stem.reset_zero_init()

    def fuse_bn_for_export(self) -> int:
        """Fold foldable BatchNorms into their convs; returns how many were folded."""
        return self.detail_stem.fuse_bn_for_export()

    def forward(
        self, token_map: torch.Tensor, norm_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Map tokens ``(B, D, h, w)`` to ``(B, C, 2h, 2w)``."""
        feat = self.token_up(token_map)
        if self.upsample_mode != "pixelshuffle":
            feat = F.interpolate(
                feat, scale_factor=2.0, mode="bilinear", align_corners=False
            )
        if norm_image is not None:
            feat = self.detail_stem(norm_image, feat)
        return feat


# ==============================================================================
# 2. SIMCC-1D HEAD, STATIC SOFT-ARGMAX DECODE, PROBPOSE-SIMCC
# ==============================================================================


class SimCC1DHead(nn.Module):
    """Factorized 1D sub-pixel coordinate classifier head (2x resolution by default).

    Projects shared neck features ``(B, C, Hf, Wf)`` to ``(B, K, C_k, Hf, Wf)``,
    applies marginal mean+max pooling over H (for X) and W (for Y), and predicts
    1D coordinate logits ``simcc_x (B, K, Lx)`` and ``simcc_y (B, K, Ly)``.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_nodes: int = 17,
        feat_hw: Tuple[int, int] = (20, 12),
        img_hw: Tuple[int, int] = (320, 192),
        kp_channels: int = 16,
        split_ratio: float = 2.0,
    ) -> None:
        """Initialize the layers."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.feat_h, self.feat_w = int(feat_hw[0]), int(feat_hw[1])
        self.img_h, self.img_w = int(img_hw[0]), int(img_hw[1])
        self.kp_channels = int(kp_channels)
        self.split_ratio = float(split_ratio)
        self.lx = int(round(self.img_w * self.split_ratio))
        self.ly = int(round(self.img_h * self.split_ratio))

        self.kp_proj = nn.Conv2d(
            self.in_channels,
            self.num_nodes * self.kp_channels,
            kernel_size=1,
            bias=True,
        )
        self.fc_x = nn.Linear(2 * self.kp_channels * self.feat_w, self.lx, bias=True)
        self.fc_y = nn.Linear(2 * self.kp_channels * self.feat_h, self.ly, bias=True)

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return x logits ``(B, K, Lx)`` and y logits ``(B, K, Ly)``."""
        if (
            not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
            and (feat.shape[-2] != self.feat_h or feat.shape[-1] != self.feat_w)
        ):
            feat = F.interpolate(
                feat,
                size=(self.feat_h, self.feat_w),
                mode="bilinear",
                align_corners=False,
            )
        kp = self.kp_proj(feat).reshape(
            -1, self.num_nodes, self.kp_channels, self.feat_h, self.feat_w
        )
        fx = torch.cat([kp.mean(dim=-2), kp.amax(dim=-2)], dim=2).flatten(2)
        fy = torch.cat([kp.mean(dim=-1), kp.amax(dim=-1)], dim=2).flatten(2)
        return self.fc_x(fx), self.fc_y(fy)


#: Entries per bin of the border-shift table of :class:`SimCCDecodeStatic`.
_SHIFT_STEPS_PER_BIN = 8

#: Smallest target sigma, in bins, with a border shift. A narrower Gaussian falls
#: between the bins, so its mean barely moves with its center and cannot be inverted.
_MIN_SHIFT_SIGMA_BINS = 0.5


def _simcc_border_shift(n_bins: int, sigma_bins: float) -> torch.Tensor:
    """Shift, in bins, from the mean of a truncated target to the target's center.

    The training target is a Gaussian cut off at the first and last bin and
    renormalized, so within about 3 sigma of a border its mean lies further inside
    the crop than its center.

    Args:
        n_bins: Number of bins.
        sigma_bins: Sigma of the training Gaussian in bins.

    Returns:
        ``((n_bins - 1) * _SHIFT_STEPS_PER_BIN + 1,)`` float32 shifts for means
        evenly spaced from bin 0 to the last bin. All 0 (no correction) for a sigma
        below ``_MIN_SHIFT_SIGMA_BINS``, where the shift is under half a bin anyway.
    """
    sigma = float(sigma_bins)
    grid = np.linspace(0.0, n_bins - 1, (n_bins - 1) * _SHIFT_STEPS_PER_BIN + 1)
    if sigma < _MIN_SHIFT_SIGMA_BINS:
        return torch.zeros(len(grid), dtype=torch.float32)
    bins = np.arange(n_bins, dtype=np.float64)
    # Centers outside the bins too, so that the shift is smooth up to the borders.
    step = min(0.25, sigma / 8.0)
    centers = np.arange(-4.0 * sigma, n_bins - 1 + 4.0 * sigma, step)
    means = []
    for chunk in np.array_split(centers, len(centers) // 1024 + 1):
        logits = -0.5 * ((bins - chunk[:, None]) / sigma) ** 2
        target = np.exp(logits - logits.max(axis=1, keepdims=True))
        means.append((target @ bins) / target.sum(axis=1))
    shift = np.interp(grid, np.concatenate(means), centers) - grid
    return torch.from_numpy(shift.astype(np.float32))


class SimCCDecodeStatic(nn.Module):
    """Static ONNX opset-17 expected-value soft-argmax decoder for SimCC-1D logits.

    Accumulates expectations over normalized ``[0, 1]`` bin coordinates before
    multiplying by ``(L - 1) / split_ratio`` so IEEE FP16 precision stays tight
    even at large pixel coordinates (``y > 256``).

    The training targets are truncated at the crop borders, which pulls their
    expected value inward. :meth:`set_target_sigma` (called by the training module,
    which knows the sigma) turns on the correction: the decoded coordinate is the
    center of the training target with the predicted expected value. Away from the
    borders the two are the same. Without it, the plain expected value is returned.
    """

    def __init__(
        self,
        img_hw: Tuple[int, int] = (320, 192),
        split_ratio: float = 2.0,
        temp: float = 1.0,
    ) -> None:
        """Initialize the layers."""
        super().__init__()
        self.img_h = int(img_hw[0])
        self.img_w = int(img_hw[1])
        self.split_ratio = float(split_ratio)
        self.temp = float(temp)
        lx = int(round(self.img_w * self.split_ratio))
        ly = int(round(self.img_h * self.split_ratio))
        self.lx = lx
        self.ly = ly
        self.scale_x = float(lx - 1) / self.split_ratio
        self.scale_y = float(ly - 1) / self.split_ratio
        self.register_buffer(
            "grid_x_norm",
            torch.linspace(0.0, 1.0, lx, dtype=torch.float32).view(1, 1, lx),
            persistent=False,
        )
        self.register_buffer(
            "grid_y_norm",
            torch.linspace(0.0, 1.0, ly, dtype=torch.float32).view(1, 1, ly),
            persistent=False,
        )
        self.register_buffer("border_shift_x", None, persistent=False)
        self.register_buffer("border_shift_y", None, persistent=False)

    def set_target_sigma(self, sigma_bins: float) -> None:
        """Correct the decoded coordinates for targets truncated at the borders.

        Args:
            sigma_bins: Sigma of the training Gaussians in bins.
        """
        device = self.grid_x_norm.device
        self.border_shift_x = _simcc_border_shift(self.lx, sigma_bins).to(device)
        self.border_shift_y = _simcc_border_shift(self.ly, sigma_bins).to(device)

    def _unshift(
        self,
        mean_norm: torch.Tensor,
        coord: torch.Tensor,
        shift: Optional[torch.Tensor],
        size: int,
    ) -> torch.Tensor:
        """Add the border shift, interpolated at ``mean_norm``, and clip to the crop."""
        if shift is None:
            return coord
        pos = mean_norm.float() * (shift.shape[0] - 1)
        # A NaN prediction stays NaN, but must not become an index.
        low = torch.nan_to_num(pos, nan=0.0).floor().clamp(0, shift.shape[0] - 2)
        idx = low.long()
        start = shift[idx]
        delta = start + (pos - low) * (shift[idx + 1] - start)
        out = coord.float() + delta / self.split_ratio
        return out.clamp(0.0, float(size)).to(dtype=coord.dtype)

    def forward(
        self, simcc_x: torch.Tensor, simcc_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return crop-pixel coordinates, peak values and both marginals."""
        if self.temp != 1.0:
            prob_x = F.softmax(simcc_x / self.temp, dim=-1)
            prob_y = F.softmax(simcc_y / self.temp, dim=-1)
        else:
            prob_x = F.softmax(simcc_x, dim=-1)
            prob_y = F.softmax(simcc_y, dim=-1)
        gx = self.grid_x_norm.to(dtype=prob_x.dtype)
        gy = self.grid_y_norm.to(dtype=prob_y.dtype)
        mean_x = (prob_x * gx).sum(dim=-1)
        mean_y = (prob_y * gy).sum(dim=-1)
        pred_x = self._unshift(
            mean_x, mean_x * self.scale_x, self.border_shift_x, self.img_w
        )
        pred_y = self._unshift(
            mean_y, mean_y * self.scale_y, self.border_shift_y, self.img_h
        )
        coords_xy = torch.stack([pred_x, pred_y], dim=-1)  # (B, K, 2)
        peak_vals = 0.5 * (prob_x.amax(dim=-1) + prob_y.amax(dim=-1))  # (B, K)
        return coords_xy, peak_vals, prob_x, prob_y


def simcc_peak_scale(sigma_bins: float) -> float:
    """Factor mapping the softmax peak of the training Gaussian to 1."""
    return math.sqrt(2.0 * math.pi) * max(float(sigma_bins), 1e-4)


def simcc_confmaps(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    split_ratio: float,
    sigma_bins: float,
    stride: int = 2,
) -> torch.Tensor:
    """Draw SimCC logits as ``(B, K, H / stride, W / stride)`` confidence maps.

    The product of the two marginals, scaled so that marginals matching the
    training Gaussian give a 2D Gaussian with peak 1. For visualization: decode
    coordinates with :class:`SimCCDecodeStatic`.
    """

    def marginal(logits: torch.Tensor) -> torch.Tensor:
        prob = F.softmax(logits.float(), dim=-1) * simcc_peak_scale(sigma_bins)
        n_bins = logits.shape[-1]
        step = float(split_ratio) * stride
        idx = torch.arange(math.ceil(n_bins / step), device=logits.device) * step
        return prob[..., idx.round().long().clamp_max(n_bins - 1)]

    return marginal(simcc_y).unsqueeze(-1) * marginal(simcc_x).unsqueeze(-2)


class ProbPoseSimCCHead(nn.Module):
    """ProbPose (in_crop, visible, oob) + optional ProbPoseEOKS head on SimCC features.

    Uses native ``nn.LayerNorm`` (fused directly by TensorRT 11.5 Myelin) and
    separable 1D -> 2D marginal attention pooling onto the shared neck feature map.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_nodes: int = 17,
        feat_hw: Tuple[int, int] = (20, 12),
        img_hw: Tuple[int, int] = (320, 192),
        split_ratio: float = 2.0,
        proj_channels: int = 64,
        global_channels: int = 64,
        node_embed_dim: int = 32,
        hidden_dim: int = 64,
        predict_eoks: bool = True,
    ) -> None:
        """Initialize the layers."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.feat_h, self.feat_w = int(feat_hw[0]), int(feat_hw[1])
        self.img_h, self.img_w = int(img_hw[0]), int(img_hw[1])
        self.split_ratio = float(split_ratio)
        self.predict_eoks = bool(predict_eoks)
        self.lx = int(round(self.img_w * self.split_ratio))
        self.ly = int(round(self.img_h * self.split_ratio))
        if self.lx % self.feat_w != 0 or self.ly % self.feat_h != 0:
            raise ValueError(
                f"SimCC bins ({self.ly}, {self.lx}) must be divisible by feat_hw "
                f"({self.feat_h}, {self.feat_w})."
            )
        self.pool_x = self.lx // self.feat_w
        self.pool_y = self.ly // self.feat_h
        self.border_bins = max(4, int(round(8.0 * self.split_ratio)))

        self.local_proj = nn.Conv2d(
            self.in_channels, proj_channels, kernel_size=1, bias=True
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(self.in_channels * 2, global_channels),
            nn.LayerNorm(global_channels, eps=1e-5),
            nn.GELU(),
        )
        self.node_embed = nn.Parameter(torch.zeros(self.num_nodes, node_embed_dim))
        nn.init.normal_(self.node_embed, mean=0.0, std=0.02)

        mlp_in = proj_channels + global_channels + 4 + node_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.node_bias = nn.Parameter(torch.zeros(self.num_nodes, 3))

        if self.predict_eoks:
            self.eoks_mlp = nn.Sequential(
                nn.Linear(global_channels + 6, hidden_dim),
                nn.LayerNorm(hidden_dim, eps=1e-5),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.eoks_mlp = None

    def forward(
        self,
        feat: torch.Tensor,
        simcc_x: torch.Tensor,
        simcc_y: torch.Tensor,
        prob_x: torch.Tensor,
        prob_y: torch.Tensor,
        coords_xy: torch.Tensor,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Return ``(B, K, 3)`` logits, with ``(B, 1)`` EOKS logits if enabled."""
        if (
            not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
            and (feat.shape[-2] != self.feat_h or feat.shape[-1] != self.feat_w)
        ):
            feat = F.interpolate(
                feat,
                size=(self.feat_h, self.feat_w),
                mode="bilinear",
                align_corners=False,
            )

        K = self.num_nodes
        px_det = prob_x.detach()
        py_det = prob_y.detach()
        sx_det = simcc_x.detach()
        sy_det = simcc_y.detach()
        c_det = coords_xy.detach()

        # 1. Separable 1D -> 2D marginal spatial-attention pooling onto feat (Hf x Wf)
        wx = px_det.reshape(-1, K, self.feat_w, self.pool_x).sum(dim=-1)  # (B, K, Wf)
        wy = py_det.reshape(-1, K, self.feat_h, self.pool_y).sum(dim=-1)  # (B, K, Hf)
        w2d = (wy.unsqueeze(-1) * wx.unsqueeze(-2)).reshape(
            -1, K, self.feat_h * self.feat_w
        )
        f_local = self.local_proj(feat).flatten(2).transpose(1, 2)  # (B, Hf*Wf, proj)
        f_attn = torch.bmm(w2d.to(dtype=f_local.dtype), f_local)  # (B, K, proj)

        # 2. Global pooled context
        g_mean = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        g_max = F.adaptive_max_pool2d(feat, 1).flatten(1)
        g_cat = torch.cat([g_mean, g_max], dim=-1)  # (B, 2*C)
        z_glob_vec = self.global_mlp(g_cat)  # (B, global)
        z_glob = z_glob_vec.unsqueeze(1).expand(-1, K, -1)

        # 3. Four per-keypoint SimCC summary cues
        peak_prob = 0.5 * (px_det.amax(dim=-1) + py_det.amax(dim=-1))  # (B, K)
        peak_logit = 0.5 * (sx_det.amax(dim=-1) + sy_det.amax(dim=-1)) * 0.1
        bb = self.border_bins
        bx = torch.maximum(
            px_det[:, :, :bb].amax(dim=-1), px_det[:, :, -bb:].amax(dim=-1)
        )
        by = torch.maximum(
            py_det[:, :, :bb].amax(dim=-1), py_det[:, :, -bb:].amax(dim=-1)
        )
        border_max = torch.maximum(bx, by)
        nx = c_det[..., 0] * (2.0 / float(self.img_w)) - 1.0
        ny = c_det[..., 1] * (2.0 / float(self.img_h)) - 1.0
        peak_radial = torch.sqrt(nx * nx + ny * ny + 1e-4)
        stats = torch.stack(
            [peak_prob, peak_logit, border_max, peak_radial], dim=-1
        ).to(
            dtype=f_attn.dtype
        )  # (B, K, 4)

        # 4. Per-node ProbPose logits: (B, K, 3) -> [in_crop, visible, oob]
        e_node = (
            self.node_embed.to(dtype=f_attn.dtype)
            .unsqueeze(0)
            .expand(feat.shape[0], -1, -1)
        )
        probpose_logits = self.mlp(
            torch.cat([f_attn, z_glob, stats, e_node], dim=-1)
        ) + self.node_bias.to(dtype=f_attn.dtype).unsqueeze(0)

        if self.eoks_mlp is None:
            return probpose_logits

        # 5. Scalar EOKS quality logit: (B, 1)
        p_mean = peak_prob.mean(dim=1)
        p_var = ((peak_prob - p_mean.unsqueeze(1)) ** 2).mean(dim=1)
        p_std = torch.sqrt(p_var + 1e-4)
        eoks_cues = torch.stack(
            [
                p_mean,
                p_std,
                peak_prob.amax(dim=1),
                border_max.mean(dim=1),
                peak_radial.mean(dim=1),
                torch.sigmoid(probpose_logits.detach()[:, :, 0]).mean(dim=1),
            ],
            dim=-1,
        ).to(dtype=z_glob_vec.dtype)
        eoks_logit = self.eoks_mlp(torch.cat([z_glob_vec, eoks_cues], dim=-1))
        return probpose_logits, eoks_logit


# ==============================================================================
# 3. SIMCC-1D TARGETS, MASKED KL-DIV LOSS, OHKM & EOKS
# ==============================================================================


def make_simcc_gaussian_targets(
    gt_xy: torch.Tensor,
    img_hw: Tuple[int, int],
    split_ratio: float = 2.0,
    sigma_bins: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate normalized 1D SimCC Gaussian probability distributions ``(tx, ty)``.

    Non-finite coordinates are sanitized to ``0.0`` so output targets are always
    finite (callers must mask invalid/OOB nodes via :func:`valid_simcc_node_mask`).
    """
    H, W = int(img_hw[0]), int(img_hw[1])
    lx = int(round(W * float(split_ratio)))
    ly = int(round(H * float(split_ratio)))
    device = gt_xy.device
    gt_safe = torch.nan_to_num(gt_xy.float(), nan=0.0, posinf=0.0, neginf=0.0)
    bins_x = torch.arange(lx, device=device, dtype=torch.float32)
    bins_y = torch.arange(ly, device=device, dtype=torch.float32)
    mu_x = gt_safe[..., 0:1] * float(split_ratio)
    mu_y = gt_safe[..., 1:2] * float(split_ratio)
    inv_2s2 = -0.5 / (max(float(sigma_bins), 1e-4) ** 2)
    tx = torch.exp(((bins_x - mu_x) ** 2) * inv_2s2)
    ty = torch.exp(((bins_y - mu_y) ** 2) * inv_2s2)
    tx = tx / tx.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ty = ty / ty.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return tx, ty


def valid_simcc_node_mask(
    gt_xy: torch.Tensor,
    img_hw: Tuple[int, int],
    node_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``(B, K)`` float32 mask of finite, in-crop, schema-weighted keypoints."""
    H, W = float(img_hw[0]), float(img_hw[1])
    gt_f = gt_xy.float()
    if gt_f.ndim == 4 and gt_f.shape[1] == 1:
        gt_f = gt_f.squeeze(1)
    finite = torch.isfinite(gt_f).all(dim=-1)
    gt_safe = torch.nan_to_num(gt_f, nan=-1.0, posinf=-1.0, neginf=-1.0)
    in_bounds = (
        (gt_safe[..., 0] >= 0.0)
        & (gt_safe[..., 0] < W)
        & (gt_safe[..., 1] >= 0.0)
        & (gt_safe[..., 1] < H)
    )
    mask = (finite & in_bounds).float()
    if node_weights is not None:
        nw = node_weights.to(device=gt_f.device, dtype=torch.float32)
        if nw.ndim == 3 and nw.shape[1] == 1:
            nw = nw.squeeze(1)
        mask = mask * nw.clamp_min(0.0)
    return mask


def _kl_1d_per_node(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact float32 KL divergence ``0.5 * (KL(tx || px) + KL(ty || py))`` of shape ``(B, K)``."""
    with torch.autocast(device_type=simcc_x.device.type, enabled=False):
        sx = simcc_x.float()
        sy = simcc_y.float()
        tx = target_x.detach().float()
        ty = target_y.detach().float()
        log_px = F.log_softmax(sx, dim=-1)
        log_py = F.log_softmax(sy, dim=-1)
        log_tx = torch.log(tx.clamp_min(eps))
        log_ty = torch.log(ty.clamp_min(eps))
        kl_x = (tx * (log_tx - log_px)).sum(dim=-1).clamp_min(0.0)
        kl_y = (ty * (log_ty - log_py)).sum(dim=-1).clamp_min(0.0)
        return 0.5 * (kl_x + kl_y)


def compute_simcc_kl_loss(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    gt_xy: torch.Tensor,
    img_hw: Tuple[int, int],
    node_weights: Optional[torch.Tensor] = None,
    *,
    split_ratio: float = 2.0,
    sigma_bins: float = 6.0,
    return_per_node: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Masked 1D Gaussian KL-divergence loss for SimCC-1D logits.

    Strictly masks out NaN, out-of-crop, and zero-weighted (unlabeled schema)
    keypoints so buried/absent nodes never receive spurious coordinate targets.
    """
    gt = gt_xy.to(device=simcc_x.device)
    if gt.ndim == 4 and gt.shape[1] == 1:
        gt = gt.squeeze(1)
    tx, ty = make_simcc_gaussian_targets(
        gt, img_hw=img_hw, split_ratio=split_ratio, sigma_bins=sigma_bins
    )
    kl_node = _kl_1d_per_node(simcc_x, simcc_y, tx, ty)  # (B, K)
    w = valid_simcc_node_mask(gt, img_hw=img_hw, node_weights=node_weights)  # (B, K)
    denom = w.sum()
    if bool((denom > 0.0).item()) if not torch.jit.is_tracing() else True:
        loss = (kl_node * w).sum() / denom.clamp_min(1.0)
    else:
        loss = (simcc_x.float().sum() + simcc_y.float().sum()) * 0.0
    if return_per_node:
        return loss, kl_node, w
    return loss


def compute_simcc_ohkm_loss(
    kl_per_node: torch.Tensor,
    valid_weights: torch.Tensor,
    *,
    hard_to_easy_ratio: float = 2.0,
    min_hard_keypoints: int = 2,
    max_hard_keypoints: Optional[int] = None,
    loss_scale: float = 5.0,
) -> torch.Tensor:
    """Online hard keypoint mining over per-node SimCC KL losses ``(B, K)``."""
    w = valid_weights.to(device=kl_per_node.device, dtype=torch.float32)
    kl = kl_per_node.float()
    node_w_sum = w.sum(dim=0)  # (K,)
    active = node_w_sum > 0.0
    if int(active.sum().item()) == 0:
        return kl.sum() * 0.0

    per_node = (kl * w).sum(dim=0) / node_w_sum.clamp_min(1.0)  # (K,)
    active_losses = per_node[active]
    sorted_vals, _ = torch.sort(active_losses, descending=True)  # hardest first
    easiest = sorted_vals[-1].clamp_min(1e-6)
    n_active = int(sorted_vals.numel())
    n_hard = int((sorted_vals >= float(hard_to_easy_ratio) * easiest).sum().item())
    n_hard = max(n_hard, min(int(min_hard_keypoints), n_active))
    if max_hard_keypoints is not None and int(max_hard_keypoints) >= 0:
        n_hard = min(n_hard, int(max_hard_keypoints))
    if n_hard <= 0:
        return kl.sum() * 0.0
    return float(loss_scale) * sorted_vals[:n_hard].mean()


def compute_simcc_eoks_loss(
    eoks_logits: torch.Tensor,
    pred_coords_xy: torch.Tensor,
    gt_kpts: torch.Tensor,
    node_weights: Optional[torch.Tensor],
    crop_hw: Tuple[int, int],
    oks_sigma: float = 0.08,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Supervise 1-scalar EOKS head against continuous per-crop OKS on visible GT nodes.

    Matches :func:`sleap_nn.architectures.probpose.compute_eoks_loss` calibration
    exactly while reading detached SimCC sub-pixel coordinates directly.
    """
    device = eoks_logits.device
    with torch.autocast(device_type=device.type, enabled=False):
        B, K, _ = pred_coords_xy.shape
        gt_k = gt_kpts.reshape(B, K, 2).to(device=device, dtype=torch.float32)
        nw = (
            node_weights.reshape(B, K).to(device=device, dtype=torch.float32)
            if node_weights is not None
            else torch.ones((B, K), device=device, dtype=torch.float32)
        )
        vis = torch.isfinite(gt_k).all(dim=-1) & (nw > 0.0)
        n_vis = vis.sum(dim=1)
        sample_ok = n_vis >= 2

        if not bool(sample_ok.any()):
            z = eoks_logits.float().sum() * 0.0
            return z, {"eoks_mae": z.detach(), "eoks_gt_mean": z.detach()}

        with torch.no_grad():
            pred_xy = pred_coords_xy.detach().float()
            gt_safe = torch.nan_to_num(gt_k, nan=0.0)
            inf = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            ninf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
            x_min = torch.where(vis, gt_safe[..., 0], inf).amin(dim=1)
            x_max = torch.where(vis, gt_safe[..., 0], ninf).amax(dim=1)
            y_min = torch.where(vis, gt_safe[..., 1], inf).amin(dim=1)
            y_max = torch.where(vis, gt_safe[..., 1], ninf).amax(dim=1)
            min_side = 0.15 * float(min(crop_hw[0], crop_hw[1]))
            bw = (x_max - x_min).clamp_min(min_side)
            bh = (y_max - y_min).clamp_min(min_side)
            area = (bw * bh).clamp_min(min_side * min_side)

            d2 = ((pred_xy - gt_safe) ** 2).sum(dim=-1)
            denom = 2.0 * area[:, None] * (float(oks_sigma) ** 2)
            oks_k = torch.exp(-d2 / denom.clamp_min(1.0))
            gt_eoks = (oks_k * vis.float()).sum(dim=1) / n_vis.float().clamp_min(1.0)

        pred_eoks = torch.sigmoid(eoks_logits.float().reshape(B))
        loss = F.smooth_l1_loss(pred_eoks[sample_ok], gt_eoks[sample_ok], beta=0.05)
        mae = (pred_eoks[sample_ok] - gt_eoks[sample_ok]).abs().mean().detach()
        return loss, {
            "eoks_mae": mae,
            "eoks_gt_mean": gt_eoks[sample_ok].mean().detach(),
        }
