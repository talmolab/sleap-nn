"""ProbPose (CVPR 2025) calibrated presence / visibility / out-of-crop head.

Grounded in Purkrabek & Matas, "Probabilistic Approach to 2D Human Pose
Estimation" (CVPR 2025): predicts per-keypoint calibrated probabilities for:

  0. ``in_crop``: keypoint has a location (visible or occluded with estimated
     coordinates) AND lies inside the crop bounds ``[0, W-1] x [0, H-1]``.
  1. ``visible``: keypoint is visible (not occluded) AND lies inside the crop.
  2. ``oob``: keypoint has a location but lies outside the crop bounds
     (truncated at the boundary).

The loss mask may be per channel (``(B, 3, K)``), so e.g. ``visible`` can go
unsupervised for files whose visibility flags are not meaningful while
``in_crop`` and ``oob`` stay supervised.

Design:
  * Lightweight: a shared 1x1 local feature projection, global average + max
    context, spatial-attention pooling guided by the detached confidence maps,
    and crop-border activation cues (peaks on the crop border flag points that
    are cut off or spurious).
  * No interference with confidence-map localization: the attention weights and
    confidence-map cues use detached maps, so the BCE never pulls on the peak
    regression, while its gradients still reach the decoder and backbone.
  * Node-filter sliceable: per-node embeddings and biases are indexed by
    channel, so ``apply_node_filter()`` slices the head with the confidence-map
    convolution (:meth:`ProbPoseHead.slice_nodes`).
  * Masked calibration loss: BCE over labelled nodes only (``mask > 0``), so
    unlabelled nodes (e.g. of other skeletons in a merged head) get no gradient.

Optionally (``predict_eoks``) one scalar per crop predicts the crop's expected
OKS (:func:`compute_eoks_loss`).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

#: Semantic channel names of the 3 ProbPose probability outputs per keypoint.
PROBPOSE_CHANNEL_NAMES: Tuple[str, str, str] = ("in_crop", "visible", "oob")


class ProbPoseHead(nn.Module):
    """Per-keypoint calibrated ``(in_crop, visible, oob)`` head.

    Args:
        in_channels: Channels of the stride-4 decoder feature map (e.g. 256).
        num_nodes: Number of keypoint channels ``K``.
        proj_channels: Local projected feature dimension (default 64).
        global_channels: Global pooled context dimension (default 64).
        node_embed_dim: Learned per-keypoint embedding dimension (default 32).
        hidden_dim: Hidden dimension of the shared per-node MLP (default 64).
        attn_temp: Softmax inverse temperature on detached confmaps (default 8.0).
        predict_eoks: Also predict one expected-OKS logit per crop (module
            ``eoks_mlp``).
    """

    def __init__(
        self,
        in_channels: int,
        num_nodes: int,
        proj_channels: int = 64,
        global_channels: int = 64,
        node_embed_dim: int = 32,
        hidden_dim: int = 64,
        attn_temp: float = 8.0,
        predict_eoks: bool = False,
    ) -> None:
        """Build the projections, the per-node MLP and the optional EOKS MLP."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.proj_channels = int(proj_channels)
        self.global_channels = int(global_channels)
        self.node_embed_dim = int(node_embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.attn_temp = float(attn_temp)
        self.predict_eoks = bool(predict_eoks)

        self.local_proj = nn.Conv2d(
            self.in_channels, self.proj_channels, kernel_size=1, bias=True
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(self.in_channels * 2, self.global_channels),
            nn.LayerNorm(self.global_channels),
            nn.GELU(),
        )
        self.node_embed = nn.Parameter(torch.zeros(self.num_nodes, self.node_embed_dim))
        nn.init.normal_(self.node_embed, mean=0.0, std=0.02)

        # Per-node features: local attn (proj) + global (global) + 4 confmap stats + node embed
        mlp_in = self.proj_channels + self.global_channels + 4 + self.node_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 3),
        )
        self.node_bias = nn.Parameter(torch.zeros(self.num_nodes, 3))

        # Optional 1-scalar EOKS predicted-quality head (node-count invariant so
        # `slice_nodes()` works cleanly).
        if self.predict_eoks:
            self.eoks_mlp = nn.Sequential(
                nn.Linear(self.global_channels + 6, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, 1),
            )
        else:
            self.eoks_mlp = None

    def slice_nodes(self, idx: Sequence[int]) -> None:
        """Restrict per-node parameters in place to channel indices ``idx``."""
        sel = torch.as_tensor(
            list(idx), dtype=torch.long, device=self.node_embed.device
        )
        with torch.no_grad():
            new_embed = self.node_embed.index_select(0, sel).clone()
            new_bias = self.node_bias.index_select(0, sel).clone()
        self.node_embed = nn.Parameter(new_embed)
        self.node_bias = nn.Parameter(new_bias)
        self.num_nodes = len(idx)

    @staticmethod
    def _confmap_stats(confmaps_det: torch.Tensor) -> torch.Tensor:
        """Compute 4 per-node spatial summary cues from detached ``(B, K, h, w)`` maps.

        Cues:
          0. ``max_val``: peak height across the crop
          1. ``mean_val``: global mean activation
          2. ``border_max``: max activation along the 2-cell crop perimeter
             (peaks of points cut off by, or spurious at, the crop border)
          3. ``peak_radial``: normalized distance of soft-argmax peak from crop
             center in ``[0, ~1.41]``
        """
        B, K, h, w = confmaps_det.shape
        flat = confmaps_det.reshape(B, K, -1)
        max_val = flat.amax(dim=-1)
        mean_val = flat.mean(dim=-1)

        bh = min(2, max(1, h // 2))
        bw = min(2, max(1, w // 2))
        top = confmaps_det[:, :, :bh, :].amax(dim=(-2, -1))
        bot = confmaps_det[:, :, -bh:, :].amax(dim=(-2, -1))
        left = confmaps_det[:, :, :, :bw].amax(dim=(-2, -1))
        right = confmaps_det[:, :, :, -bw:].amax(dim=(-2, -1))
        border_max = torch.maximum(torch.maximum(top, bot), torch.maximum(left, right))

        # Soft-argmax radial distance from center (in [-1, 1] normalized coords)
        probs = F.softmax(flat * 8.0, dim=-1)
        xs = torch.linspace(
            -1.0, 1.0, w, device=confmaps_det.device, dtype=confmaps_det.dtype
        )
        ys = torch.linspace(
            -1.0, 1.0, h, device=confmaps_det.device, dtype=confmaps_det.dtype
        )
        gx = xs.view(1, 1, 1, w).expand(1, 1, h, w).reshape(1, 1, -1)
        gy = ys.view(1, 1, h, 1).expand(1, 1, h, w).reshape(1, 1, -1)
        px = (probs * gx).sum(dim=-1)
        py = (probs * gy).sum(dim=-1)
        peak_radial = torch.sqrt(px * px + py * py + 1e-6)

        return torch.stack([max_val, mean_val, border_max, peak_radial], dim=-1)

    def forward(self, feat: torch.Tensor, confmaps: torch.Tensor) -> torch.Tensor:
        """Predict ``(B, K, 3)`` logits ``[in_crop, visible, oob]``.

        Args:
            feat: ``(B, C_in, h, w)`` stride-4 decoder feature map.
            confmaps: ``(B, K, h, w)`` predicted confidence maps.
        """
        B, K, h, w = confmaps.shape
        cm_det = confmaps.detach().to(dtype=feat.dtype)

        # 1. Local spatial-attention pooled features: (B, K, proj_channels)
        f_local = self.local_proj(feat).flatten(2).transpose(1, 2)  # (B, h*w, proj)
        w_attn = F.softmax(cm_det.flatten(2) * self.attn_temp, dim=-1)  # (B, K, h*w)
        f_attn = torch.bmm(w_attn, f_local)  # (B, K, proj)

        # 2. Global pooled context broadcast to all K nodes: (B, K, global_channels)
        g_mean = feat.mean(dim=(-2, -1))
        g_max = feat.amax(dim=(-2, -1))
        z_glob_vec = self.global_mlp(torch.cat([g_mean, g_max], dim=-1))  # (B, global)
        z_glob = z_glob_vec.unsqueeze(1).expand(B, K, -1)

        # 3. Confmap summary stats: (B, K, 4)
        stats = self._confmap_stats(cm_det)

        # 4. Per-node embeddings: (B, K, node_embed_dim)
        e_node = self.node_embed.to(dtype=feat.dtype).unsqueeze(0).expand(B, -1, -1)

        fused = torch.cat([f_attn, z_glob, stats, e_node], dim=-1)
        logits = self.mlp(fused) + self.node_bias.to(dtype=feat.dtype).unsqueeze(0)
        if self.eoks_mlp is not None:
            # Node-invariant crop summary cues for 1-scalar EOKS quality prediction:
            # mean/std/max of peak height, mean border_max, mean peak_radial, mean p_in_crop
            max_v = stats[:, :, 0]
            eoks_cues = torch.stack(
                [
                    max_v.mean(dim=1),
                    max_v.std(dim=1, unbiased=False),
                    max_v.amax(dim=1),
                    stats[:, :, 2].mean(dim=1),
                    stats[:, :, 3].mean(dim=1),
                    torch.sigmoid(logits.detach()[:, :, 0]).mean(dim=1),
                ],
                dim=-1,
            )  # (B, 6)
            eoks_logit = self.eoks_mlp(
                torch.cat([z_glob_vec, eoks_cues], dim=-1)
            )  # (B, 1)
            return logits, eoks_logit
        return logits


def compute_eoks_loss(
    eoks_logits: torch.Tensor,
    confmaps: torch.Tensor,
    gt_kpts: torch.Tensor,
    node_weights: Optional[torch.Tensor],
    crop_hw: Tuple[int, int],
    output_stride: int = 4,
    oks_sigma: float = 0.08,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Supervise 1-scalar EOKS quality head against per-crop OKS on visible GT nodes.

    Computes ground-truth per-crop OKS using detached argmax peak predictions
    versus visible in-crop GT keypoints normalized by the crop's visible GT
    bounding-box area, then applies Smooth-L1 regression on ``sigmoid(eoks_logits)``.
    """
    device = eoks_logits.device
    with torch.autocast(device_type=device.type, enabled=False):
        B, K, h, w = confmaps.shape
        gt_k = gt_kpts.reshape(B, K, 2).to(device=device, dtype=torch.float32)
        nw = (
            node_weights.reshape(B, K).to(device=device, dtype=torch.float32)
            if node_weights is not None
            else torch.ones((B, K), device=device, dtype=torch.float32)
        )
        vis = torch.isfinite(gt_k).all(dim=-1) & (nw > 0.0)  # (B, K)
        n_vis = vis.sum(dim=1)  # (B,)
        sample_ok = n_vis >= 2

        if not bool(sample_ok.any()):
            # Tied to the logits so the EOKS head still gets a (zero) gradient,
            # as DDP without find_unused_parameters requires.
            z = eoks_logits.float().sum() * 0.0
            return z, {"eoks_mae": z.detach(), "eoks_gt_mean": z.detach()}

        with torch.no_grad():
            # Fast detached argmax coordinates in crop pixel units
            flat = confmaps.detach().float().reshape(B, K, h * w)
            peak_idx = flat.argmax(dim=-1)  # (B, K)
            px = (peak_idx % w).float() * float(output_stride)
            py = (peak_idx // w).float() * float(output_stride)
            pred_xy = torch.stack([px, py], dim=-1)  # (B, K, 2)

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
            area = (bw * bh).clamp_min(min_side * min_side)  # (B,)

            d2 = ((pred_xy - gt_safe) ** 2).sum(dim=-1)  # (B, K)
            denom = 2.0 * area[:, None] * (float(oks_sigma) ** 2)
            oks_k = torch.exp(-d2 / denom.clamp_min(1.0))  # (B, K)
            gt_eoks = (oks_k * vis.float()).sum(dim=1) / n_vis.float().clamp_min(1.0)
            gt_eoks = gt_eoks.clamp(0.0, 1.0)

        pred_eoks = torch.sigmoid(eoks_logits.float().reshape(B))
        loss_vec = F.smooth_l1_loss(pred_eoks, gt_eoks, beta=0.05, reduction="none")
        loss = (loss_vec * sample_ok.float()).sum() / sample_ok.float().sum().clamp_min(
            1.0
        )
        with torch.no_grad():
            mae = (
                (pred_eoks - gt_eoks).abs() * sample_ok.float()
            ).sum() / sample_ok.float().sum().clamp_min(1.0)
            gt_mean = (
                gt_eoks * sample_ok.float()
            ).sum() / sample_ok.float().sum().clamp_min(1.0)
        return loss, {"eoks_mae": mae, "eoks_gt_mean": gt_mean}


def compute_probpose_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute schema-masked calibrated BCE loss for ProbPose logits.

    Args:
        logits: ``(B, K, 3)`` raw logits ``[in_crop, visible, oob]``.
        targets: ``(B, 3, K)`` float32 binary targets in ``{0, 1}``.
        mask: ``(B, K)`` or ``(B, 3, K)`` float32 mask (1 where a node/channel
            is supervised, 0 else). A 3-channel mask lets per-file opt-outs
            mask channel 1 (``visible``) on 3D-reprojected datasets while
            keeping ``in_crop`` and ``oob`` supervised.
        weights: Optional ``(B, K)`` per-node loss weights (e.g. node-group
            weights) applied to the masked nodes; the loss is then normalized by
            their sum instead of the node count. ``None`` (default): every masked
            node weighs 1. The metrics stay unweighted.

    Returns:
        ``(loss, metrics)`` where ``metrics`` holds detached diagnostics
        (``in_crop_acc``, ``in_crop_bce``, ``vis_acc``, ``vis_bce``, ``oob_bce``)
        and the raw ``vis_correct`` / ``vis_bce_sum`` / ``vis_count`` sums the
        ``visible`` means are computed from (for pooling over batches).
    """
    logits_f = logits.float().transpose(1, 2)  # (B, 3, K)
    targets_f = targets.to(device=logits.device, dtype=torch.float32)
    mask_raw = (mask.to(device=logits.device, dtype=torch.float32) > 0).float()
    if mask_raw.ndim == 2:
        mask_3 = mask_raw.unsqueeze(1).expand(-1, 3, -1)  # (B, 3, K)
    elif mask_raw.ndim == 3 and mask_raw.shape[1] == 3:
        mask_3 = mask_raw
    else:
        raise ValueError(
            f"probpose mask must have shape (B, K) or (B, 3, K), got {tuple(mask_raw.shape)}."
        )

    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    d0 = mask_3[:, 0].sum().clamp_min(1.0)
    d1 = mask_3[:, 1].sum().clamp_min(1.0)
    d2 = mask_3[:, 2].sum().clamp_min(1.0)

    in_crop_bce = (bce[:, 0] * mask_3[:, 0]).sum() / d0
    vis_bce = (bce[:, 1] * mask_3[:, 1]).sum() / d1
    oob_bce = (bce[:, 2] * mask_3[:, 2]).sum() / d2
    if weights is None:
        loss = (bce * mask_3).sum() / mask_3.sum().clamp_min(1.0)
    else:
        lw_k = weights.to(device=logits.device, dtype=torch.float32).reshape(
            mask_3.shape[0], mask_3.shape[2]
        )
        lw = mask_3 * lw_k.unsqueeze(1)
        loss = (bce * lw).sum() / lw.sum().clamp_min(1e-8)

    with torch.no_grad():
        pred_in = (logits_f[:, 0] >= 0.0).float()
        in_crop_acc = ((pred_in == targets_f[:, 0]).float() * mask_3[:, 0]).sum() / d0
        pred_vis = (logits_f[:, 1] >= 0.0).float()
        vis_correct = ((pred_vis == targets_f[:, 1]).float() * mask_3[:, 1]).sum()
        vis_acc = vis_correct / d1
        metrics = {
            "in_crop_acc": in_crop_acc,
            "in_crop_bce": in_crop_bce.detach(),
            "vis_acc": vis_acc,
            "vis_bce": vis_bce.detach(),
            "oob_bce": oob_bce.detach(),
            # Raw sums for pooling the `visible` metrics over an epoch: a batch
            # may supervise no `visible` target at all (every sample from a
            # `probpose_vis_ignore_files` file), where the means above read 0.
            "vis_correct": vis_correct,
            "vis_bce_sum": (bce[:, 1] * mask_3[:, 1]).sum().detach(),
            "vis_count": mask_3[:, 1].sum(),
        }
    return loss, metrics


class ChiralityHead(nn.Module):
    """Generic 1-logit 2D handedness (chirality) head from stride-4 features.

    Supervised by the signed 2D cross product
    ``sign((p_ant - p_post) x (p_L - p_R))`` derived from configured bilateral
    node pairs, enabling viewpoint-aware chirality discrimination without input
    mirroring. Node-count invariant.

    Args:
        in_channels: Channels of the stride-4 decoder feature map (e.g. 256).
        hidden_dim: Hidden MLP dimension (default 64).
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64) -> None:
        """Build the global-pooled MLP producing a single handedness logit."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.in_channels * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Predict ``(B, 1)`` raw logit for positive 2D handedness."""
        g_mean = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        g_max = F.adaptive_max_pool2d(feat, 1).flatten(1)
        return self.mlp(torch.cat([g_mean, g_max], dim=-1))


def compute_chirality_targets(
    gt_kpts: torch.Tensor,
    node_weights: Optional[torch.Tensor],
    anterior_idx: Optional[int],
    posterior_idx: Optional[int],
    bilateral_pairs: Sequence[Tuple[int, int]],
    metadata_sign: Optional[torch.Tensor] = None,
    sin_min: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive binary chirality targets and signed prior from GT geometry + metadata.

    Computes the signed 2D cross product
    ``c = sign((p_ant - p_post) x (p_L - p_R))`` averaged across visible
    bilateral symmetry pairs. Falls back to ``metadata_sign`` (when non-zero) if
    required keypoints are missing or occluded.

    Args:
        gt_kpts: ``(B, K, 2)`` or ``(B, 1, K, 2)`` ground-truth keypoints.
        node_weights: Optional ``(B, K)`` or ``(B, 1, K)`` node visibility mask.
        anterior_idx: Channel index of the front-axis node.
        posterior_idx: Channel index of the back-axis node.
        bilateral_pairs: Sequence of ``(left_idx, right_idx)`` channel pairs.
        metadata_sign: Optional ``(B,)`` fallback signed prior in ``{-1, 0, +1}``.
        sin_min: Minimum absolute mean sine required for an unambiguous geometric sign.

    Returns:
        ``(targets_01 (B,), valid_mask (B,), signed_prior (B,))`` where
        ``targets_01`` is ``1.0`` for positive handedness and ``0.0`` for
        negative, and ``signed_prior`` lies in ``{-1.0, 0.0, +1.0}``.
    """
    device = gt_kpts.device
    B = gt_kpts.shape[0]
    K = gt_kpts.shape[-2]
    kpts = gt_kpts.reshape(B, K, 2).float()
    nw = (
        node_weights.reshape(B, K).to(device=device, dtype=torch.float32)
        if node_weights is not None
        else torch.ones((B, K), device=device, dtype=torch.float32)
    )
    vis = torch.isfinite(kpts).all(dim=-1) & (nw > 0.0)
    k_safe = torch.nan_to_num(kpts, nan=0.0)

    geom_sum = torch.zeros((B,), device=device, dtype=torch.float32)
    geom_cnt = torch.zeros((B,), device=device, dtype=torch.float32)

    if (
        anterior_idx is not None
        and posterior_idx is not None
        and 0 <= int(anterior_idx) < K
        and 0 <= int(posterior_idx) < K
        and len(bilateral_pairs) > 0
    ):
        ai, pi = int(anterior_idx), int(posterior_idx)
        axis_ok = vis[:, ai] & vis[:, pi]
        u = k_safe[:, ai] - k_safe[:, pi]  # (B, 2)
        u_norm = torch.linalg.vector_norm(u, dim=-1)
        axis_ok = axis_ok & (u_norm > 2.0)

        for li, ri in bilateral_pairs:
            if not (0 <= int(li) < K and 0 <= int(ri) < K):
                continue
            pair_ok = axis_ok & vis[:, li] & vis[:, ri]
            v = k_safe[:, li] - k_safe[:, ri]
            v_norm = torch.linalg.vector_norm(v, dim=-1)
            pair_ok = pair_ok & (v_norm > 1.0)
            cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            sin_val = cross / (u_norm * v_norm).clamp_min(1e-6)
            geom_sum = geom_sum + torch.where(
                pair_ok, sin_val, torch.zeros_like(sin_val)
            )
            geom_cnt = geom_cnt + pair_ok.float()

    has_geom = geom_cnt > 0.5
    mean_sin = geom_sum / geom_cnt.clamp_min(1.0)
    geom_valid = has_geom & (mean_sin.abs() >= float(sin_min))
    geom_sign = torch.where(
        geom_valid,
        torch.where(
            mean_sin > 0.0, torch.ones_like(mean_sin), -torch.ones_like(mean_sin)
        ),
        torch.zeros_like(mean_sin),
    )

    if metadata_sign is not None:
        ms = metadata_sign.to(device=device, dtype=torch.float32).reshape(B)
        meta_valid = ms.abs() > 0.5
        meta_sign = torch.where(
            meta_valid,
            torch.where(ms > 0.0, torch.ones_like(ms), -torch.ones_like(ms)),
            torch.zeros_like(ms),
        )
        signed = torch.where(geom_valid, geom_sign, meta_sign)
    else:
        signed = geom_sign

    valid = signed.abs() > 0.5
    targets = (signed > 0.0).float()
    return targets, valid, signed


def apply_chirality_no_swap(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    signed_prior: torch.Tensor,
    no_swap: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exempt samples from the view-factored left/right swap.

    An exempt sample (``no_swap`` true) keeps its targets in labelled order: its
    signed prior becomes ``0`` (so the training-time swap, which acts on a
    positive prior, leaves it alone), and the :class:`ChiralityHead` learns the
    "do not swap" class for it (target ``0``, the class
    :func:`apply_view_factored_chirality_swap` does not swap under ``"auto"``),
    whether or not its keypoints define a handedness. Other samples are returned
    unchanged.

    Args:
        targets: ``(B,)`` handedness targets from :func:`compute_chirality_targets`.
        valid_mask: ``(B,)`` boolean mask of samples with valid targets.
        signed_prior: ``(B,)`` signed prior in ``{-1, 0, +1}``.
        no_swap: ``(B,)`` boolean exemption flags, or ``None`` (nothing exempt;
            the inputs are returned as they are).

    Returns:
        ``(targets, valid_mask, signed_prior)`` with the exempt samples set to
        ``(0, True, 0)``.
    """
    if no_swap is None:
        return targets, valid_mask, signed_prior
    ex = no_swap.to(device=targets.device, dtype=torch.bool).reshape(-1)
    return (
        torch.where(ex, torch.zeros_like(targets), targets),
        valid_mask | ex.to(device=valid_mask.device),
        torch.where(ex, torch.zeros_like(signed_prior), signed_prior),
    )


def compute_chirality_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float = 1.0,
    exempt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute masked BCE loss for :class:`ChiralityHead`.

    Args:
        logits: ``(B, 1)`` or ``(B,)`` predicted handedness logits.
        targets: ``(B,)`` binary handedness targets in ``{0, 1}``.
        valid_mask: ``(B,)`` boolean mask of samples with valid targets.
        pos_weight: Positive-class BCE weight (>0), for data in which one
            handedness (one sign of the keypoints' cross product, see
            :func:`compute_chirality_targets`) is rarer. Default ``1.0``.
        exempt: Optional ``(B,)`` boolean mask of samples exempt from the
            view-factored swap (:func:`apply_chirality_no_swap`). They count in
            the loss but not in the accuracy metrics above, which keep their
            meaning (handedness from the keypoints); their own accuracy is
            reported as ``chirality_exempt_acc`` / ``chirality_exempt_count``.
            ``None`` (default) adds no keys.

    Returns:
        ``(loss, metrics)`` with detached ``chirality_acc``, and the accuracy and
        sample count of each class (``chirality_pos_acc`` / ``chirality_pos_count``,
        ``chirality_neg_acc`` / ``chirality_neg_count``). The accuracy of a class
        with no samples is NaN.
    """
    device = logits.device
    with torch.autocast(device_type=device.type, enabled=False):
        lg = logits.float().reshape(-1)
        tg = targets.to(device=device, dtype=torch.float32).reshape(-1)
        vm = valid_mask.to(device=device, dtype=torch.bool).reshape(-1)
        ex = (
            exempt.to(device=device, dtype=torch.bool).reshape(-1)
            if exempt is not None
            else None
        )
        if not bool(vm.any()):
            z = lg.sum() * 0.0
            nan = torch.tensor(float("nan"), device=device)
            none = torch.tensor(0.0, device=device)
            out = {
                "chirality_acc": z.detach(),
                "chirality_pos_acc": nan,
                "chirality_neg_acc": nan,
                "chirality_pos_count": none,
                "chirality_neg_count": none,
            }
            if ex is not None:
                out["chirality_exempt_acc"] = nan
                out["chirality_exempt_count"] = none
            return z, out
        pw = torch.tensor(float(pos_weight), device=device, dtype=torch.float32)
        bce = F.binary_cross_entropy_with_logits(
            lg, tg, pos_weight=pw, reduction="none"
        )
        wf = vm.float()
        # Normalize by effective class-balanced weight sum so loss scale stays stable.
        eff_w = wf * torch.where(tg > 0.5, pw, torch.ones_like(tg))
        loss = (bce * wf).sum() / eff_w.sum().clamp_min(1.0)
        with torch.no_grad():
            pred = (lg >= 0.0).float()
            correct = (pred == tg).float()
            # Exempt samples are left out of the handedness metrics.
            vm_m = vm if ex is None else vm & ~ex
            wm = vm_m.float()
            acc = (correct * wm).sum() / wm.sum().clamp_min(1.0)
            pos_w = (vm_m & (tg > 0.5)).float()
            neg_w = (vm_m & (tg <= 0.5)).float()
            # 0 / 0 = NaN for a class with no samples.
            pos_acc = (correct * pos_w).sum() / pos_w.sum()
            neg_acc = (correct * neg_w).sum() / neg_w.sum()
            metrics = {
                "chirality_acc": acc,
                "chirality_pos_acc": pos_acc,
                "chirality_neg_acc": neg_acc,
                "chirality_pos_count": pos_w.sum(),
                "chirality_neg_count": neg_w.sum(),
            }
            if ex is not None:
                ex_w = (vm & ex).float()
                metrics["chirality_exempt_acc"] = (correct * ex_w).sum() / ex_w.sum()
                metrics["chirality_exempt_count"] = ex_w.sum()
        return loss, metrics


def apply_view_factored_chirality_swap(
    outputs: Dict[str, torch.Tensor],
    chirality_flip_idx: torch.Tensor,
    chirality_prior: Optional[Union[str, torch.Tensor]] = None,
    *,
    chirality_logits: Optional[torch.Tensor] = None,
    chirality_probs: Optional[torch.Tensor] = None,
    keys: Sequence[str] = (
        "CenteredInstanceConfmapsHead",
        "SimCCX",
        "SimCCY",
        "SimCCCoords",
        "SimCCPeakVals",
        "ImCorrCoords",
        "ImCorrDelta",
        "ProbPoseHead",
    ),
) -> Dict[str, torch.Tensor]:
    """Apply exact bilateral channel permutation for view-factored chirality.

    Permutes dim 1 of each tensor in ``keys`` according to ``chirality_flip_idx``
    for batch items whose handedness is positive according to ``chirality_prior``:

    - ``"negative"``: never swap.
    - ``"positive"``: swap all samples.
    - ``"auto"`` or ``None``: swap per-sample where ``ChiralityHead`` logit
      ``> 0.0`` (or ``chirality_probs > 0.5``).
    - ``torch.Tensor``: per-sample signed prior ``> 0`` forces swap, ``< 0``
      forces no swap, ``== 0`` defers to ``"auto"``.

    Args:
        outputs: Output dict mapping tensor names to ``(B, K, ...)`` tensors.
        chirality_flip_idx: ``(K,)`` long permutation swapping bilateral pairs.
        chirality_prior: ``"auto"``, ``"positive"``, ``"negative"``, ``None``,
            or a ``(B,)`` signed prior tensor.
        chirality_logits: Optional ``(B, 1)`` / ``(B,)`` logits overriding
            ``outputs.get("ChiralityHead")``.
        chirality_probs: Optional ``(B, 1)`` / ``(B,)`` probabilities in
            ``[0, 1]`` used when logits are unavailable (e.g. exported graphs).
        keys: Output dict keys whose channel dim 1 should be permuted.

    Returns:
        A dict with the permuted tensors (or ``outputs`` unchanged if no swap
        applies).
    """
    ref_tensor = None
    for key in keys:
        t = outputs.get(key)
        if t is not None and t.ndim >= 2:
            ref_tensor = t
            break
    if ref_tensor is None:
        return outputs

    B = ref_tensor.shape[0]
    device = ref_tensor.device
    idx = chirality_flip_idx.to(device=device, dtype=torch.long)
    if idx.numel() == 0:
        return outputs

    def _auto_mask() -> Optional[torch.Tensor]:
        if chirality_logits is not None:
            return chirality_logits.to(device=device).reshape(B) > 0.0
        if "ChiralityHead" in outputs and outputs["ChiralityHead"] is not None:
            return outputs["ChiralityHead"].to(device=device).reshape(B) > 0.0
        if chirality_probs is not None:
            return chirality_probs.to(device=device).reshape(B) > 0.5
        return None

    force_swap_all = False
    swap_mask: Optional[torch.Tensor] = None
    if isinstance(chirality_prior, str):
        mode = chirality_prior.strip().lower()
        if mode == "negative":
            return outputs
        if mode == "positive":
            force_swap_all = True
        elif mode == "auto":
            swap_mask = _auto_mask()
            if swap_mask is None:
                return outputs
        else:
            raise ValueError(
                "chirality_prior must be 'auto', 'positive', 'negative', or a "
                f"Tensor; got {chirality_prior!r}."
            )
    elif chirality_prior is None:
        swap_mask = _auto_mask()
        if swap_mask is None:
            return outputs
    else:
        cp = chirality_prior.to(device=device).reshape(B)
        auto_swap = _auto_mask()
        if auto_swap is None:
            auto_swap = torch.zeros((B,), dtype=torch.bool, device=device)
        swap_mask = torch.where(
            cp > 0.0,
            torch.ones_like(auto_swap),
            torch.where(cp < 0.0, torch.zeros_like(auto_swap), auto_swap),
        )

    out = dict(outputs)
    for key in keys:
        if key not in out or out[key] is None:
            continue
        t = out[key]
        if t.ndim < 2 or t.shape[1] != idx.numel():
            continue
        swapped = t[:, idx]
        if force_swap_all:
            out[key] = swapped
        elif swap_mask is not None:
            m_view = swap_mask.view(B, *([1] * (t.ndim - 1)))
            out[key] = torch.where(m_view, swapped, t)
    return out


def window_soft_argmax_static(
    confmaps: torch.Tensor,
    output_stride: int = 4,
    window: int = 5,
    beta: float = 12.0,
) -> torch.Tensor:
    """ONNX/TensorRT-safe static local windowed soft-argmax via ``F.grid_sample``.

    Extracts a ``window x window`` neighborhood around each channel's discrete
    peak using a single static ``F.grid_sample`` call (zero dynamic masking,
    zero ``-inf`` softmax hazards in FP16) and returns ``(B, K, 2)`` coordinates
    in crop pixel units.

    Args:
        confmaps: ``(B, K, h, w)`` predicted confidence maps.
        output_stride: Spatial stride of ``confmaps`` relative to crop pixels.
        window: Odd window side length (default 5).
        beta: Softmax inverse temperature (default 12.0).

    Returns:
        ``(B, K, 2)`` refined coordinates in crop pixels.
    """
    B, K, h, w = confmaps.shape
    half = int(window) // 2
    device = confmaps.device
    dtype = confmaps.dtype

    flat = confmaps.reshape(B * K, h * w)
    peak_idx = flat.argmax(dim=-1)  # (B*K,)
    py = torch.div(peak_idx, w, rounding_mode="floor").to(dtype=dtype)
    px = (peak_idx % w).to(dtype=dtype)

    offs = torch.arange(-half, half + 1, device=device, dtype=dtype)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")  # (W, W)
    sx = px[:, None, None] + ox[None, :, :]  # (B*K, W, W)
    sy = py[:, None, None] + oy[None, :, :]

    gx = 2.0 * (sx + 0.5) / float(w) - 1.0
    gy = 2.0 * (sy + 0.5) / float(h) - 1.0
    grid = torch.stack([gx, gy], dim=-1)  # (B*K, W, W, 2)

    patches = F.grid_sample(
        confmaps.reshape(B * K, 1, h, w),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(
        B * K, -1
    )  # (B*K, W*W)

    probs = F.softmax(patches * float(beta), dim=-1)
    dx = (probs * ox.reshape(1, -1)).sum(dim=-1)
    dy = (probs * oy.reshape(1, -1)).sum(dim=-1)

    cx = (px + dx) * float(output_stride)
    cy = (py + dy) * float(output_stride)
    return torch.stack([cx, cy], dim=-1).reshape(B, K, 2)


def enforce_chirality_sign_torch(
    peaks: torch.Tensor,
    anterior_idx: int,
    posterior_idx: int,
    bilateral_pairs: Sequence[Tuple[int, int]],
    flip_idx: torch.Tensor,
    target_sign: str,
    vals: Optional[torch.Tensor] = None,
    probpose: Optional[torch.Tensor] = None,
    point_visible: Optional[torch.Tensor] = None,
    sin_min: float = 0.05,
    return_swapped: bool = False,
) -> tuple:
    """Post-hoc 2D chirality sign enforcement on raw anatomical L/R predictions.

    Computes mean signed sine ``sin((p_ant - p_post) x (p_L - p_R))`` across
    finite bilateral pairs; for any instance whose observed sign contradicts
    ``target_sign`` (``"positive"`` for bottom/ventral views, ``"negative"``
    for top/dorsal views), permutes bilateral channels via ``flip_idx``.

    No-op (inputs returned unchanged) when ``target_sign`` is not
    ``"positive"``/``"negative"``, there are no ``bilateral_pairs``, an axis
    index is out of range, ``flip_idx`` does not have one entry per node, or the
    batch is empty. Instances whose axis is non-finite or shorter than 1 px, or
    whose ``|mean sin|`` does not exceed ``sin_min``, are left unchanged.

    Returns ``(peaks, vals, probpose, point_visible)``; with
    ``return_swapped=True`` a fifth element, the ``(B, I)`` bool mask of
    swapped instances (``None`` when nothing was swapped).
    """
    out = _enforce_chirality_sign_torch(
        peaks,
        anterior_idx,
        posterior_idx,
        bilateral_pairs,
        flip_idx,
        target_sign,
        vals,
        probpose,
        point_visible,
        sin_min,
    )
    return out if return_swapped else out[:4]


def _enforce_chirality_sign_torch(
    peaks,
    anterior_idx,
    posterior_idx,
    bilateral_pairs,
    flip_idx,
    target_sign,
    vals,
    probpose,
    point_visible,
    sin_min,
):
    """:func:`enforce_chirality_sign_torch`, also returning the swap mask."""
    if target_sign not in ("positive", "negative") or not bilateral_pairs:
        return peaks, vals, probpose, point_visible, None
    B, I, N, _ = peaks.shape
    if not (0 <= anterior_idx < N and 0 <= posterior_idx < N):
        return peaks, vals, probpose, point_visible, None
    if flip_idx is None or B * I == 0:
        return peaks, vals, probpose, point_visible, None
    flip_idx = torch.as_tensor(flip_idx)
    if flip_idx.numel() != N:
        return peaks, vals, probpose, point_visible, None

    pts = peaks.reshape(B * I, N, 2).float()
    fin = torch.isfinite(pts).all(dim=-1)
    pts_safe = torch.nan_to_num(pts, nan=0.0)
    axis_ok = fin[:, anterior_idx] & fin[:, posterior_idx]
    u = pts_safe[:, anterior_idx] - pts_safe[:, posterior_idx]
    u_norm = torch.linalg.vector_norm(u, dim=-1)
    axis_ok = axis_ok & (u_norm > 1.0)

    sin_sum = torch.zeros((B * I,), device=peaks.device, dtype=torch.float32)
    sin_cnt = torch.zeros((B * I,), device=peaks.device, dtype=torch.float32)
    for li, ri in bilateral_pairs:
        if not (0 <= li < N and 0 <= ri < N):
            continue
        ok = axis_ok & fin[:, li] & fin[:, ri]
        v = pts_safe[:, li] - pts_safe[:, ri]
        v_norm = torch.linalg.vector_norm(v, dim=-1)
        ok = ok & (v_norm > 0.5)
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        sv = cross / (u_norm * v_norm).clamp_min(1e-6)
        sin_sum = sin_sum + torch.where(ok, sv, torch.zeros_like(sv))
        sin_cnt = sin_cnt + ok.float()

    mean_sin = sin_sum / sin_cnt.clamp_min(1.0)
    if target_sign == "positive":
        need_swap = (sin_cnt > 0.5) & (mean_sin < -float(sin_min))
    else:
        need_swap = (sin_cnt > 0.5) & (mean_sin > float(sin_min))
    if not bool(need_swap.any()):
        return peaks, vals, probpose, point_visible, None

    f_idx = flip_idx.to(device=peaks.device, dtype=torch.long)
    sw = need_swap.view(B, I)
    peaks = torch.where(sw[:, :, None, None], peaks.index_select(2, f_idx), peaks)
    if vals is not None:
        vals = torch.where(sw[:, :, None], vals.index_select(2, f_idx), vals)
    if probpose is not None:
        probpose = torch.where(
            sw[:, :, None, None], probpose.index_select(2, f_idx), probpose
        )
    if point_visible is not None:
        point_visible = torch.where(
            sw[:, :, None], point_visible.index_select(2, f_idx), point_visible
        )
    return peaks, vals, probpose, point_visible, sw
