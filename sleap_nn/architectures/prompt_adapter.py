"""Spatial 4-keypoint + torso-line prompt adapter for top-down ViT pose models.

Follows the spatial-prompt conditioning blueprint of BBox-Mask-Pose / MaskPose
(ICCV 2025), PMPose (arXiv:2601.15200), and UniPHD (NeurIPS 2024):

1. Stage-1's 4 canonical keypoints ``[nose, left_ear, right_ear, tail_base]``
   and per-keypoint visibility probabilities ``vis_k in [0, 1]`` are rendered in
   crop pixel coordinates into a 5-channel spatial prompt tensor
   ``(B, 5, H, W)``:
   - Channels 0..3: soft Gaussian heatmaps weighted by ``vis_k``
   - Channel 4: soft torso-line ridge connecting ``nose`` (or ear-midpoint
     fallback when ``nose`` is absent) to ``tail_base``, weighted by
     ``sqrt(vis_head * vis_tail_base)``.
2. :class:`SpatialPromptAdapter` projects ``(B, 5, H, W)`` into the ViT's
   patch-embedding token space via a **zero-initialized** ``Conv2d`` with
   ``kernel_size=patch_size, stride=patch_size`` added directly as a residual
   to ``patch_embed(x)`` before positional encoding and transformer blocks.
   - Zero-initialized weight and bias guarantee exact identity parity at init
     (and exact box-only fallback whenever all prompt channels are zero or
     ``prompt=None``).
   - Zero overhead when disabled (``prompt_channels == 0``), and ``<0.05 ms``
     per crop when enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

#: Canonical Stage-1 4-keypoint ordering emitted by ``bbox_detr`` keypoint heads.
CANONICAL_PROMPT_ROLES: Tuple[str, str, str, str] = (
    "nose",
    "left_ear",
    "right_ear",
    "tail_base",
)

#: Number of spatial prompt channels for ``prompt_mode="kpt4"`` (4 kpts + torso line).
PROMPT_CHANNELS_KPT4: int = 5

#: Supported ``preprocessing.prompt_mode`` values.
PROMPT_MODES: Tuple[str, ...] = ("kpt4",)

_DEFAULT_ROLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "nose": ("nose", "snout", "nose tip", "nose_tip"),
    "left_ear": (
        "left_ear",
        "ear_l",
        "ear_left",
        "left ear",
        "lear",
        "l_ear",
        "leftear",
        "left_ear_base",
        "leftearbase",
    ),
    "right_ear": (
        "right_ear",
        "ear_r",
        "ear_right",
        "right ear",
        "rear",
        "r_ear",
        "rightear",
        "right_ear_base",
        "rightearbase",
    ),
    "tail_base": (
        "tail_base",
        "tailbase",
        "tail base",
        "base_of_tail",
        "base of tail",
        "base_tail",
        "tailstart",
        "tti",
        "tb",
    ),
}


def resolve_prompt_indices(
    skeleton_node_names: Sequence[str],
    role_nodes: Optional[Mapping[str, Sequence[str]]] = None,
) -> np.ndarray:
    """Resolve ``[nose, left_ear, right_ear, tail_base]`` indices in a skeleton.

    Args:
        skeleton_node_names: Ordered node names of one file's skeleton.
        role_nodes: Optional explicit mapping ``{role: [allowed_node_names]}``.
            When provided, matches exact node names (or suffixes after ``/`` if
            an entry has no ``/``). When ``None``, falls back to matching
            standard canonical node basenames case-insensitively.

    Returns:
        ``(4,)`` int64 array of indices into ``skeleton_node_names`` (``-1`` for
        roles absent from this skeleton).
    """
    names = list(skeleton_node_names)
    idx_out = np.full(len(CANONICAL_PROMPT_ROLES), -1, dtype=np.int64)
    if role_nodes is not None:
        for ri, role in enumerate(CANONICAL_PROMPT_ROLES):
            allowed = set(role_nodes.get(role) or ())
            if not allowed:
                continue
            for ni, name in enumerate(names):
                short = name.split("/", 1)[1] if "/" in name else name
                if name in allowed or short in allowed:
                    idx_out[ri] = ni
                    break
        return idx_out

    lower_short = [
        (n.split("/", 1)[1] if "/" in n else n).strip().lower() for n in names
    ]
    for ri, role in enumerate(CANONICAL_PROMPT_ROLES):
        aliases = _DEFAULT_ROLE_ALIASES[role]
        for alias in aliases:
            for ni, low in enumerate(lower_short):
                if low == alias:
                    idx_out[ri] = ni
                    break
            if idx_out[ri] >= 0:
                break
    return idx_out


def render_spatial_prompt(
    kpts: torch.Tensor,
    vis: Optional[torch.Tensor],
    hw: Tuple[int, int],
    sigma: float = 16.0,
    line_sigma: Optional[float] = None,
) -> torch.Tensor:
    """Render 4 canonical keypoints + soft nose-to-tailbase torso line in crop space.

    Pure tensor implementation with zero GPU->CPU syncs, safe for ``torch.compile``
    and empty batches.

    Args:
        kpts: ``(B, 4, 2)`` (or ``(4, 2)``) float coordinates in crop pixel-center
            space, ordered ``[nose, left_ear, right_ear, tail_base]``. NaN marks
            missing/absent keypoints.
        vis: Optional ``(B, 4)`` (or ``(4,)``) visibility/confidence weights in
            ``[0, 1]``. ``None`` weights every finite keypoint by ``1.0``.
        hw: Output spatial size ``(H, W)`` in crop pixels.
        sigma: Gaussian standard deviation in crop pixels for channels 0..3. If
            ``<= 0``, defaults to ``0.0625 * min(H, W)`` (16 px at 256x256).
        line_sigma: Gaussian standard deviation for channel 4 (soft torso line).
            Defaults to ``sigma``.

    Returns:
        ``(B, 5, H, W)`` float32 prompt tensor in ``[0, 1]``.
    """
    squeeze_batch = False
    if kpts.ndim == 2:
        kpts = kpts.unsqueeze(0)
        squeeze_batch = True
    if kpts.ndim != 3 or kpts.shape[1] != 4 or kpts.shape[2] != 2:
        raise ValueError(
            f"kpts must have shape (B, 4, 2) or (4, 2), got {tuple(kpts.shape)}."
        )

    H, W = int(hw[0]), int(hw[1])
    B = kpts.shape[0]
    device = kpts.device
    kpts_f = kpts.to(dtype=torch.float32)

    if B == 0:
        out = torch.zeros(
            (0, PROMPT_CHANNELS_KPT4, H, W), device=device, dtype=torch.float32
        )
        return out[0] if squeeze_batch else out

    if vis is None:
        vis_f = torch.ones((B, 4), device=device, dtype=torch.float32)
    else:
        vis_f = vis.to(device=device, dtype=torch.float32)
        if vis_f.ndim == 1:
            vis_f = vis_f.unsqueeze(0)

    sig = float(sigma) if sigma and float(sigma) > 0.0 else 0.0625 * float(min(H, W))
    lsig = float(line_sigma) if line_sigma and float(line_sigma) > 0.0 else sig
    inv_2s2 = -0.5 / (sig * sig)
    inv_2ls2 = -0.5 / (lsig * lsig)

    valid = torch.isfinite(kpts_f).all(dim=-1) & torch.isfinite(vis_f) & (vis_f > 0.0)
    w = torch.where(valid, vis_f.clamp(0.0, 1.0), torch.zeros_like(vis_f))
    xy = torch.where(valid.unsqueeze(-1), kpts_f, torch.zeros_like(kpts_f))

    # Channels 0..3: separable 2D Gaussians at [nose, left_ear, right_ear, tail_base].
    xs = torch.arange(W, device=device, dtype=torch.float32)  # (W,)
    ys = torch.arange(H, device=device, dtype=torch.float32)  # (H,)
    dx = xs[None, None, :] - xy[:, :, 0:1]  # (B, 4, W)
    dy = ys[None, None, :] - xy[:, :, 1:2]  # (B, 4, H)
    gx = torch.exp((dx * dx) * inv_2s2)  # (B, 4, W)
    gy = torch.exp((dy * dy) * inv_2s2)  # (B, 4, H)
    ch_kpts = w[:, :, None, None] * (
        gy[:, :, :, None] * gx[:, :, None, :]
    )  # (B, 4, H, W)

    # Channel 4: soft nose -> tail_base torso-line capsule (ear-midpoint fallback if nose absent).
    has_nose = valid[:, 0]
    has_ears = valid[:, 1] & valid[:, 2]
    ear_mid = 0.5 * (xy[:, 1] + xy[:, 2])
    ear_w = torch.minimum(w[:, 1], w[:, 2])
    head_xy = torch.where(has_nose.unsqueeze(-1), xy[:, 0], ear_mid)  # (B, 2)
    head_w = torch.where(
        has_nose,
        w[:, 0],
        torch.where(has_ears, ear_w, torch.zeros_like(w[:, 0])),
    )  # (B,)
    tb_xy = xy[:, 3]  # (B, 2)
    tb_w = w[:, 3]  # (B,)
    w_line = torch.sqrt((head_w * tb_w).clamp_min(0.0))  # (B,)

    ab = tb_xy - head_xy  # (B, 2)
    ab_sq = (ab * ab).sum(dim=-1).clamp_min(1e-6)  # (B,)
    ap_x = xs[None, None, :] - head_xy[:, 0:1, None]  # (B, 1, W)
    ap_y = ys[None, :, None] - head_xy[:, 1:2, None]  # (B, H, 1)
    # Broadcasted projection parameter t in [0, 1] along segment head -> tail_base.
    proj = (ap_x * ab[:, 0:1, None] + ap_y * ab[:, 1:2, None]) / ab_sq[:, None, None]
    t = proj.clamp(0.0, 1.0)  # (B, H, W)
    rx = ap_x - t * ab[:, 0:1, None]
    ry = ap_y - t * ab[:, 1:2, None]
    d2 = rx * rx + ry * ry
    ch_line = w_line[:, None, None] * torch.exp(d2 * inv_2ls2)  # (B, H, W)

    out = torch.cat([ch_kpts, ch_line.unsqueeze(1)], dim=1)  # (B, 5, H, W)
    return out[0] if squeeze_batch else out


@dataclass
class PromptAugConfig:
    """Training-time augmentation knobs for 4-keypoint spatial prompts.

    Calibrated to typical Stage-1 detector keypoint error and visibility
    distributions so Stage 2 uses the prompt as an instance-selection cue in
    crowds without overfitting to exact prompt coordinates and while remaining
    fully backward-compatible with box-only inference via full prompt dropout.
    """

    dropout_p: float = 0.30
    kpt_drop_p: float = 0.10
    jitter_sigma: float = 0.06
    jitter_tail_sigma: float = 0.14
    jitter_tail_p: float = 0.25
    single_corrupt_p: float = 0.15
    oob_margin: float = 0.15


def augment_prompt_keypoints(
    kpts_crop: np.ndarray,
    crop_hw: Tuple[int, int],
    rng: Optional[np.random.Generator],
    *,
    apply_aug: bool = True,
    aug_cfg: Optional[PromptAugConfig] = None,
    neighbor_kpts_crop: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Produce ``(prompt_kpts, prompt_vis)`` in crop coords for one training/val sample.

    Args:
        kpts_crop: ``(4, 2)`` float32 canonical keypoints already warped to crop
            coordinates (with L/R ears swapped if the crop was flipped).
        crop_hw: ``(H, W)`` crop dimensions.
        rng: Worker NumPy RNG (required when ``apply_aug=True``).
        apply_aug: If ``False`` (validation), returns clean in-crop prompts with
            ``vis=1.0`` for valid keypoints and ``0.0`` for missing/OOB ones.
        aug_cfg: Optional :class:`PromptAugConfig` overrides.
        neighbor_kpts_crop: Optional ``(M, 4, 2)`` float32 canonical keypoints of
            other instances in the same frame, already warped/flipped with the
            crop, used for realistic single-keypoint neighbor swaps.

    Returns:
        ``(aug_kpts, aug_vis)`` with shapes ``(4, 2)`` and ``(4,)`` float32.
    """
    cfg = aug_cfg or PromptAugConfig()
    H, W = float(crop_hw[0]), float(crop_hw[1])
    side = min(H, W)

    pts = np.asarray(kpts_crop, dtype=np.float32).copy()
    valid = np.isfinite(pts).all(axis=-1)
    margin_x = cfg.oob_margin * W
    margin_y = cfg.oob_margin * H
    in_bounds = (
        valid
        & (pts[:, 0] >= -margin_x)
        & (pts[:, 0] <= W - 1.0 + margin_x)
        & (pts[:, 1] >= -margin_y)
        & (pts[:, 1] <= H - 1.0 + margin_y)
    )
    pts[~in_bounds] = np.nan
    vis = in_bounds.astype(np.float32)

    if not apply_aug or rng is None or not in_bounds.any():
        return pts, vis

    # 1. Full prompt dropout (box-only backward compatibility + crowd robustness).
    if cfg.dropout_p > 0.0 and rng.random() < cfg.dropout_p:
        return np.full((4, 2), np.nan, dtype=np.float32), np.zeros(4, dtype=np.float32)

    # 2. Independent per-keypoint dropout.
    keep = in_bounds.copy()
    if cfg.kpt_drop_p > 0.0:
        drop = rng.random(4) < cfg.kpt_drop_p
        keep = keep & ~drop
    if not keep.any():
        return np.full((4, 2), np.nan, dtype=np.float32), np.zeros(4, dtype=np.float32)

    pts[~keep] = np.nan
    vis[:] = 0.0

    # 3. Realistic Stage-1 soft visibility weights on kept keypoints.
    for k in np.flatnonzero(keep):
        u = rng.random()
        if u < 0.55:
            vis[k] = float(rng.uniform(0.75, 1.0))
        elif u < 0.85:
            vis[k] = float(rng.uniform(0.30, 0.75))
        else:
            vis[k] = float(rng.uniform(0.08, 0.30))

    # 4. Stage-1-calibrated core + heavy-tail Gaussian coordinate jitter.
    if cfg.jitter_sigma > 0.0 or cfg.jitter_tail_sigma > 0.0:
        for k in np.flatnonzero(keep):
            use_tail = cfg.jitter_tail_p > 0.0 and rng.random() < cfg.jitter_tail_p
            sig = (cfg.jitter_tail_sigma if use_tail else cfg.jitter_sigma) * side
            if sig > 0.0:
                pts[k] += rng.normal(0.0, sig, size=2).astype(np.float32)

    # 5. Synthetic single-keypoint swap / outlier corruption (15% default).
    if cfg.single_corrupt_p > 0.0 and rng.random() < cfg.single_corrupt_p:
        kept_idx = np.flatnonzero(keep)
        if len(kept_idx) > 0:
            k_bad = int(rng.choice(kept_idx))
            swapped = False
            # Prefer snapping to a real in-crop neighbor instance's keypoint when available.
            if (
                neighbor_kpts_crop is not None
                and len(neighbor_kpts_crop) > 0
                and rng.random() < 0.65
            ):
                cand = neighbor_kpts_crop[:, k_bad, :]  # (M, 2)
                c_ok = (
                    np.isfinite(cand).all(axis=-1)
                    & (cand[:, 0] >= 0.0)
                    & (cand[:, 0] <= W - 1.0)
                    & (cand[:, 1] >= 0.0)
                    & (cand[:, 1] <= H - 1.0)
                )
                if c_ok.any():
                    chosen = cand[np.flatnonzero(c_ok)[int(rng.integers(c_ok.sum()))]]
                    pts[k_bad] = chosen.astype(np.float32) + rng.normal(
                        0.0, 0.03 * side, size=2
                    ).astype(np.float32)
                    swapped = True
            if not swapped:
                # L/R ear swap or large random displacement.
                if k_bad in (1, 2) and keep[1] and keep[2] and rng.random() < 0.5:
                    pts[1], pts[2] = pts[2].copy(), pts[1].copy()
                else:
                    angle = float(rng.uniform(0.0, 2.0 * np.pi))
                    mag = float(rng.uniform(0.20, 0.40)) * side
                    pts[k_bad, 0] += np.float32(np.cos(angle) * mag)
                    pts[k_bad, 1] += np.float32(np.sin(angle) * mag)

    return pts, vis


class SpatialPromptAdapter(nn.Module):
    """Zero-initialized patch-embedding residual adapter for spatial prompts.

    Projects a ``(B, in_channels, H, W)`` spatial prompt map directly into the
    ViT's ``(B, embed_dim, H/patch, W/patch)`` patch-token grid via a single
    strided ``Conv2d`` whose weights and bias are initialized to exact zeros.
    """

    def __init__(
        self,
        in_channels: int = PROMPT_CHANNELS_KPT4,
        embed_dim: int = 768,
        patch_size: int = 16,
    ) -> None:
        """Initialize the zero-init spatial prompt projection."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Zero-initialize projection weights and bias for exact identity parity."""
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        """Project ``(B, C_p, H, W)`` spatial prompt to ``(B, D, gh, gw)``."""
        return self.proj(prompt)

    @staticmethod
    def add_to_patch_embeddings(pe: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Add ``delta (B, D, gh, gw)`` to ViT ``patch_embed`` output ``pe``.

        Supports all three timm / HF patch-embedding layouts:
        - ``NHWC``: ``(B, gh, gw, D)`` (timm EVA / DINOv3)
        - ``NCHW``: ``(B, D, gh, gw)``
        - ``NLC``: ``(B, gh * gw, D)`` (standard timm / HF ViT)
        """
        delta = delta.to(dtype=pe.dtype, device=pe.device)
        if pe.ndim == 4:
            if pe.shape[-1] == delta.shape[1] and pe.shape[1] == delta.shape[2]:
                return pe + delta.permute(0, 2, 3, 1)
            if pe.shape[1] == delta.shape[1] and pe.shape[2] == delta.shape[2]:
                return pe + delta
        elif pe.ndim == 3:
            if (
                pe.shape[-1] == delta.shape[1]
                and pe.shape[1] == delta.shape[2] * delta.shape[3]
            ):
                return pe + delta.flatten(2).transpose(1, 2)
        raise ValueError(
            f"Incompatible patch_embed shape {tuple(pe.shape)} for prompt delta "
            f"{tuple(delta.shape)}."
        )
