"""ProbPose (CVPR 2025) calibrated presence / visibility / out-of-crop head.

Grounded in Purkrabek & Matas, "Probabilistic Approach to 2D Human Pose
Estimation" (CVPR 2025): predicts per-keypoint calibrated probabilities for:

  0. ``in_crop``: keypoint is anatomically visible AND located inside the crop
     bounds ``[0, W-1] x [0, H-1]``.
  1. ``visible``: keypoint is visible / present in the frame (even if clipped
     outside the crop window).
  2. ``oob``: keypoint exists in the frame but lies outside the crop bounds
     (truncated at the boundary).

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

from typing import Dict, Optional, Sequence, Tuple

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
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute schema-masked calibrated BCE loss for ProbPose logits.

    Args:
        logits: ``(B, K, 3)`` raw logits ``[in_crop, visible, oob]``.
        targets: ``(B, 3, K)`` float32 binary targets in ``{0, 1}``.
        mask: ``(B, K)`` float32 schema mask (1 where node is labeled, 0 else).

    Returns:
        ``(loss, metrics)`` where ``metrics`` holds detached diagnostics
        (``in_crop_acc``, ``in_crop_bce``, ``vis_bce``, ``oob_bce``).
    """
    logits_f = logits.float().transpose(1, 2)  # (B, 3, K)
    targets_f = targets.to(device=logits.device, dtype=torch.float32)
    mask_f = (mask.to(device=logits.device, dtype=torch.float32) > 0).float()  # (B, K)

    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    w = mask_f.unsqueeze(1)  # (B, 1, K)
    denom = mask_f.sum().clamp_min(1.0)

    in_crop_bce = (bce[:, 0] * mask_f).sum() / denom
    vis_bce = (bce[:, 1] * mask_f).sum() / denom
    oob_bce = (bce[:, 2] * mask_f).sum() / denom
    loss = (bce * w).sum() / (denom * 3.0)

    with torch.no_grad():
        pred_in = (logits_f[:, 0] >= 0.0).float()
        in_crop_acc = ((pred_in == targets_f[:, 0]).float() * mask_f).sum() / denom
        metrics = {
            "in_crop_acc": in_crop_acc,
            "in_crop_bce": in_crop_bce.detach(),
            "vis_bce": vis_bce.detach(),
            "oob_bce": oob_bce.detach(),
        }
    return loss, metrics
