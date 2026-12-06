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
  crop pixel space.
- :class:`ProbPoseSimCCHead`: per-keypoint ``(in_crop, visible, oob)`` logits and
  optional crop-level ``ProbPoseEOKS`` logit directly from SimCC 1D marginals and
  shared neck features (using native ``nn.LayerNorm``).
- :class:`AlgebraicChiralitySwap`: exact 0-error bilateral channel permutation
  across SimCC X/Y logits, decoded coordinates, peak scores, and ProbPose logits.
- Supervision & distillation helpers: masked 1D Gaussian KL-divergence loss, OHKM,
  SimCC EOKS loss, and cross-paradigm 2D-heatmap teacher -> SimCC-1D student KD.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sleap_nn.architectures.probpose import window_soft_argmax_static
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
        return 8 if self.variant == "simcc_b" else 16

    @property
    def num_bins_x(self) -> int:
        return int(round(self.img_hw[1] * float(self.split_ratio)))

    @property
    def num_bins_y(self) -> int:
        return int(round(self.img_hw[0] * float(self.split_ratio)))

    def feat_hw(self, token_stride: int = 16) -> Tuple[int, int]:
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
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.head_kernel_size = 1
        self.shared_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=True),
            nn.GELU(),
        )

    def fuse_bn_for_export(self) -> int:
        return 0

    def forward(
        self, token_map: torch.Tensor, norm_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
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
        super().__init__()
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.out_channels = int(out_channels)
        self.anchor_gamma_init = float(anchor_gamma_init)
        c1 = max(16, self.mid_channels // 2)
        c2 = self.mid_channels
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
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
        return int(fold_all_conv_bn_for_export(self))

    def forward(self, norm_image: torch.Tensor, feat_s8_vit: torch.Tensor) -> torch.Tensor:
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
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.upsample_mode = str(upsample_mode).strip().lower()
        self.head_kernel_size = 1

        if self.upsample_mode == "pixelshuffle":
            self.token_up = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels * 4, kernel_size=1, bias=True),
                nn.PixelShuffle(2),
                nn.GELU(),
            )
        elif self.upsample_mode == "bilinear":
            self.token_up = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=True),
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
        self.detail_stem.reset_zero_init()

    def fuse_bn_for_export(self) -> int:
        return self.detail_stem.fuse_bn_for_export()

    def forward(
        self, token_map: torch.Tensor, norm_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feat = self.token_up(token_map)
        if self.upsample_mode != "pixelshuffle":
            feat = F.interpolate(
                feat, scale_factor=2.0, mode="bilinear", align_corners=False
            )
        if norm_image is not None:
            feat = self.detail_stem(norm_image, feat)
        return feat


# ==============================================================================
# 2. SIMCC-1D HEAD, STATIC SOFT-ARGMAX DECODE, PROBPOSE-SIMCC & ALGEBRAIC SWAP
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


class SimCCDecodeStatic(nn.Module):
    """Static ONNX opset-17 expected-value soft-argmax decoder for SimCC-1D logits.

    Accumulates expectations over normalized ``[0, 1]`` bin coordinates before
    multiplying by ``(L - 1) / split_ratio`` so IEEE FP16 precision stays tight
    even at large pixel coordinates (``y > 256``).
    """

    def __init__(
        self,
        img_hw: Tuple[int, int] = (320, 192),
        split_ratio: float = 2.0,
        temp: float = 1.0,
    ) -> None:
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

    def forward(
        self, simcc_x: torch.Tensor, simcc_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.temp != 1.0:
            prob_x = F.softmax(simcc_x / self.temp, dim=-1)
            prob_y = F.softmax(simcc_y / self.temp, dim=-1)
        else:
            prob_x = F.softmax(simcc_x, dim=-1)
            prob_y = F.softmax(simcc_y, dim=-1)
        gx = self.grid_x_norm.to(dtype=prob_x.dtype)
        gy = self.grid_y_norm.to(dtype=prob_y.dtype)
        pred_x = (prob_x * gx).sum(dim=-1) * self.scale_x
        pred_y = (prob_y * gy).sum(dim=-1) * self.scale_y
        coords_xy = torch.stack([pred_x, pred_y], dim=-1)  # (B, K, 2)
        peak_vals = 0.5 * (prob_x.amax(dim=-1) + prob_y.amax(dim=-1))  # (B, K)
        return coords_xy, peak_vals, prob_x, prob_y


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
        ).to(dtype=f_attn.dtype)  # (B, K, 4)

        # 4. Per-node ProbPose logits: (B, K, 3) -> [in_crop, visible, oob]
        e_node = self.node_embed.to(dtype=f_attn.dtype).unsqueeze(0).expand(
            feat.shape[0], -1, -1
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


class AlgebraicChiralitySwap(nn.Module):
    """Exact 0-error bilateral channel swap for SimCC logits, coords, peaks & ProbPose.

    Pure static-shape ONNX opset-17 (``Gather`` + ``Where``) with zero error
    under ``"positive"``, ``"negative"``, ``"auto"``, or per-sample tensor priors.
    """

    def __init__(self, flip_idx: Sequence[int]) -> None:
        super().__init__()
        self.register_buffer(
            "flip_idx",
            torch.as_tensor(list(flip_idx), dtype=torch.long),
            persistent=False,
        )

    def resolve_swap_mask(
        self,
        chirality_logit: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        chirality_prior: Optional[Union[str, torch.Tensor]] = "auto",
    ) -> Tuple[Optional[str], Optional[torch.Tensor]]:
        """Resolve ``(fast_mode, per_sample_bool_mask)``.

        ``fast_mode`` is ``"keep"`` (exact no-op), ``"swap"`` (unconditional
        permutation), or ``None`` (use per-sample ``swap_mask``).
        """
        if isinstance(chirality_prior, str):
            mode = chirality_prior.strip().lower()
            if mode == "negative":
                return "keep", None
            if mode == "positive":
                return "swap", None
            if mode == "auto":
                if chirality_logit is None:
                    return "keep", None
                return None, chirality_logit.reshape(batch_size) > 0.0
            raise ValueError(
                f"chirality_prior must be 'auto', 'positive', 'negative', or a Tensor; got {chirality_prior!r}."
            )
        if chirality_prior is None:
            if chirality_logit is None:
                return "keep", None
            return None, chirality_logit.reshape(batch_size) > 0.0

        cp = chirality_prior.to(device=device).reshape(batch_size)
        auto = (
            chirality_logit.reshape(batch_size) > 0.0
            if chirality_logit is not None
            else torch.zeros((batch_size,), dtype=torch.bool, device=device)
        )
        mask = torch.where(
            cp > 0.0,
            torch.ones_like(auto),
            torch.where(cp < 0.0, torch.zeros_like(auto), auto),
        )
        return None, mask

    def swap_tensor(
        self,
        tensor: torch.Tensor,
        *,
        fast_mode: Optional[str],
        swap_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if fast_mode == "keep":
            return tensor
        idx = self.flip_idx.to(device=tensor.device)
        if tensor.ndim < 2 or tensor.shape[1] != idx.numel():
            return tensor
        swapped = torch.index_select(tensor, dim=1, index=idx)
        if fast_mode == "swap":
            return swapped
        assert swap_mask is not None
        m = swap_mask.view(-1, *([1] * (tensor.ndim - 1)))
        return torch.where(m, swapped, tensor)

    def forward(
        self,
        tensors: Sequence[torch.Tensor],
        chirality_logit: Optional[torch.Tensor],
        chirality_prior: Optional[Union[str, torch.Tensor]] = "auto",
    ) -> Tuple[torch.Tensor, ...]:
        if not tensors:
            return ()
        ref = tensors[0]
        fast_mode, swap_mask = self.resolve_swap_mask(
            chirality_logit, ref.shape[0], ref.device, chirality_prior=chirality_prior
        )
        return tuple(
            self.swap_tensor(t, fast_mode=fast_mode, swap_mask=swap_mask)
            for t in tensors
        )


# ==============================================================================
# 3. SIMCC-1D TARGETS, MASKED KL-DIV LOSS, OHKM, EOKS & 2D-TEACHER KD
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
    if max_hard_keypoints is not None:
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
        loss = F.smooth_l1_loss(
            pred_eoks[sample_ok], gt_eoks[sample_ok], beta=0.05
        )
        mae = (pred_eoks[sample_ok] - gt_eoks[sample_ok]).abs().mean().detach()
        return loss, {"eoks_mae": mae, "eoks_gt_mean": gt_eoks[sample_ok].mean().detach()}


@torch.no_grad()
def extract_teacher_subpixel_coords(
    teacher_outputs: Dict[str, torch.Tensor],
    teacher_head: str,
    teacher_idx: Sequence[int],
    teacher_img_hw: Tuple[int, int],
    student_img_hw: Tuple[int, int],
    teacher_output_stride: int = 4,
    *,
    min_peak_conf: float = 0.15,
    min_in_crop_prob: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract teacher sub-pixel ``(x, y)`` in student crop pixels + confidence mask.

    Supports both 2D confidence-map teachers (preferring ``ImCorrCoords`` when
    available, else static 5x5 windowed soft-argmax on ``teacher_head``) and
    SimCC teachers (``SimCCCoords``).

    Maps pixel-center coordinates across arbitrary resolutions/aspect ratios
    with zero half-pixel bias via:
      ``x_s = (x_t + 0.5) * (W_s / W_t) - 0.5``
      ``y_s = (y_t + 0.5) * (H_s / H_t) - 0.5``

    Weights each node by teacher ``ProbPoseHead`` presence (``p_in_crop`` &
    ``p_vis``) and peak confidence so buried/OOB/absent keypoints do not distill
    spurious noise into the SimCC-1D student.
    """
    t_idx = list(teacher_idx)
    ht, wt = float(teacher_img_hw[0]), float(teacher_img_hw[1])
    hs, ws = float(student_img_hw[0]), float(student_img_hw[1])

    if "SimCCCoords" in teacher_outputs:
        coords_t = teacher_outputs["SimCCCoords"][:, t_idx].float()
        t_peak = (
            teacher_outputs["SimCCPeakVals"][:, t_idx].float()
            if "SimCCPeakVals" in teacher_outputs
            else torch.ones_like(coords_t[..., 0])
        )
    else:
        t_cm = teacher_outputs[teacher_head][:, t_idx].float()
        t_peak = t_cm.flatten(2).amax(dim=-1)  # (B, K_shared)
        if "ImCorrCoords" in teacher_outputs:
            coords_t = teacher_outputs["ImCorrCoords"][:, t_idx].float()
        else:
            coords_t = window_soft_argmax_static(
                t_cm, output_stride=int(teacher_output_stride), window=5, beta=8.0
            ).float()

    # Zero-bias pixel-center coordinate mapping from teacher crop -> student crop
    sx = (coords_t[..., 0] + 0.5) * (ws / max(wt, 1.0)) - 0.5
    sy = (coords_t[..., 1] + 0.5) * (hs / max(ht, 1.0)) - 0.5
    coords_s = torch.stack([sx, sy], dim=-1)  # (B, K_shared, 2)

    in_bounds = (
        torch.isfinite(coords_s).all(dim=-1)
        & (sx >= 0.0)
        & (sx < ws)
        & (sy >= 0.0)
        & (sy < hs)
    )
    peak_ok = t_peak >= float(min_peak_conf)

    if "ProbPoseHead" in teacher_outputs:
        t_pp = torch.sigmoid(teacher_outputs["ProbPoseHead"][:, t_idx].float())
        p_in = t_pp[..., 0]
        p_vis = t_pp[..., 1]
        in_ok = p_in >= float(min_in_crop_prob)
        # Visible in-crop keypoints get full weight (~1.0); occluded-but-in-crop
        # keypoints keep gentle guidance; OOB/buried/absent keypoints are masked out.
        conf = p_in * (0.25 + 0.75 * p_vis)
        conf = torch.where(in_bounds & in_ok & peak_ok, conf, torch.zeros_like(conf))
    else:
        conf = t_peak.clamp(0.0, 1.0)
        conf = torch.where(in_bounds & peak_ok, conf, torch.zeros_like(conf))

    return coords_s, conf


def compute_simcc_teacher_kd_loss(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    teacher_xy_student: torch.Tensor,
    teacher_conf: torch.Tensor,
    img_hw: Tuple[int, int],
    node_weights: Optional[torch.Tensor] = None,
    *,
    split_ratio: float = 2.0,
    sigma_bins: float = 6.0,
) -> torch.Tensor:
    """Confidence-weighted SimCC-1D KL-divergence distillation loss from teacher coords."""
    tx, ty = make_simcc_gaussian_targets(
        teacher_xy_student,
        img_hw=img_hw,
        split_ratio=split_ratio,
        sigma_bins=sigma_bins,
    )
    kl_node = _kl_1d_per_node(simcc_x, simcc_y, tx, ty)  # (B, K_shared)
    w = teacher_conf.detach().to(device=simcc_x.device, dtype=torch.float32).clamp_min(0.0)
    if node_weights is not None:
        nw = node_weights.to(device=simcc_x.device, dtype=torch.float32)
        w = w * nw.clamp_min(0.0)
    denom = w.sum()
    if bool((denom > 0.0).item()) if not torch.jit.is_tracing() else True:
        return (kl_node * w).sum() / denom.clamp_min(1.0)
    return (simcc_x.float().sum() + simcc_y.float().sum()) * 0.0
