"""Experimental training-only losses on keypoint chains and active channels.

Configured by ``trainer_config.chain_losses``
(:class:`~sleap_nn.config.trainer_config.ChainLossesConfig`) for
``centered_instance`` models. A *keypoint chain* is an ordered list of nodes from
an anchor node (first) to a distal end (e.g. a limb or an appendage); *scale
pairs* are node pairs whose distance is the body scale. Both are named
explicitly in the config (nothing is inferred from node names). Each sample uses
its single best chain: the one with a visible distal node and the most visible
in-crop nodes (anchor preferred).

1. **S2HAND**: directed bone vectors along the chain, anchored at the
   (gradient-stopped) first visible node, between the soft-argmax of the
   predicted maps and the labels (smooth L1), on the chain channels only. It is
   scaled to ``s2hand_grad_ratio`` of the confidence-map MSE gradient norm on
   those channels (a closed-form estimate; no extra backward pass), capped at
   ``s2hand_max_weight``.
2. **BLAPose**: soft-hinge plausibility penalties on the predicted chain:
   each hop longer than ``blapose_hop_ratio`` x the body scale (adjusted for
   chains with fewer, longer hops), the whole chain longer than
   ``blapose_total_ratio`` x the body scale, and bends sharper than 150 degrees.
3. **TRACE**: a 1x1 auxiliary head on the decoder features predicts the chain's
   polyline, supervised by a 1-px polyline rasterized between consecutive
   visible labelled nodes (BCE upweighted where the prediction is weakest, plus
   Dice). The head is held by the LightningModule, not the model, and is kept
   out of saved ``state_dict`` s (training only).
4. **RSPose** (spatial ranking + instance sorting): on the labelled channels
   only, each map's foreground pixels must rank above its hardest background
   pixels and in the order of the target Gaussian, and peak heights must order
   like the localization quality; paired with the MSE so peak amplitudes stay
   calibrated.

Nothing here runs at inference.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sleap_nn.training.coordinate_losses import soft_argmax

_COS_150_DEG = math.cos(math.radians(150.0))  # -0.8660254037844386


def _extract_active_chains(
    gt_kpts: torch.Tensor,
    node_weights: torch.Tensor,
    chain_indices: torch.Tensor,
    chain_valid_len: torch.Tensor,
    crop_hw: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick the single best active chain per sample (vectorized, sync-free).

    Args:
        gt_kpts: ``(B, K, 2)`` crop keypoints (NaN where absent/OOB).
        node_weights: ``(B, K)`` float32 active weights (>0 for visible in-crop labeled).
        chain_indices: ``(C_chains, L_max)`` long indices into ``K`` (``-1`` = pad).
        chain_valid_len: ``(C_chains,)`` long true length of each chain.
        crop_hw: ``(H, W)`` crop dimensions.

    Returns:
        ``(sel_chain_idx, sel_vis, sel_is_multihop)``:
          - ``sel_chain_idx``: ``(B, L_max)`` long node indices (clamped ``>= 0``).
          - ``sel_vis``: ``(B, L_max)`` bool mask of visible in-crop nodes in the selected chain.
          - ``sel_n_hops_full``: ``(B,)`` long total hops of the selected chain schema
            (``len(chain) - 1``).
    """
    B = gt_kpts.shape[0]
    H, W = float(crop_hw[0]), float(crop_hw[1])
    C_ch, L_max = chain_indices.shape

    safe_idx = chain_indices.clamp_min(0)  # (C_ch, L_max)
    pad_ok = chain_indices >= 0  # (C_ch, L_max)

    # Node visibility in-crop for every (B, K)
    fin = torch.isfinite(gt_kpts).all(dim=-1)
    in_b = (
        fin
        & (gt_kpts[..., 0] >= 0.0)
        & (gt_kpts[..., 0] <= W - 1.0)
        & (gt_kpts[..., 1] >= 0.0)
        & (gt_kpts[..., 1] <= H - 1.0)
        & (node_weights > 0.0)
    )  # (B, K)

    # Gather in-crop visibility for all candidate chains: (B, C_ch, L_max)
    flat_idx = safe_idx.reshape(-1)  # (C_ch * L_max,)
    vis_all = in_b[:, flat_idx].reshape(B, C_ch, L_max) & pad_ok.unsqueeze(0)

    # Count visible nodes (requiring at least one distal node j >= 1)
    n_distal = vis_all[:, :, 1:].sum(dim=-1)  # (B, C_ch)
    n_vis = vis_all.sum(dim=-1)  # (B, C_ch)
    has_base = vis_all[:, :, 0].long()  # (B, C_ch)
    # Prefer chains with a visible distal node, then most visible nodes, then the
    # anchor visible.
    score = torch.where(
        n_distal > 0,
        n_vis * 4 + has_base * 2,
        torch.zeros_like(n_vis),
    )
    best_c = score.argmax(dim=1)  # (B,)
    best_score = score.gather(1, best_c.unsqueeze(1)).squeeze(1)

    sel_idx = safe_idx[best_c]  # (B, L_max)
    sel_vis = vis_all[torch.arange(B, device=gt_kpts.device), best_c]  # (B, L_max)
    sel_vis = sel_vis & (best_score > 0).unsqueeze(1)
    sel_n_hops_full = (chain_valid_len[best_c] - 1).clamp_min(1)  # (B,)
    return sel_idx, sel_vis, sel_n_hops_full


def _compact_visible_chain(
    pts: torch.Tensor, vis: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pack visible nodes of each ``(B, L)`` chain preserving proximal->distal order.

    Returns ``(packed_pts (B, L, 2), packed_vis (B, L), orig_pos (B, L))`` where
    visible entries occupy slots ``0 .. n_vis-1`` in original order.
    """
    B, L, _ = pts.shape
    device = pts.device
    # Stable sort by (~vis) moves True entries to the front while preserving order.
    key = (~vis).to(torch.int64) * L + torch.arange(L, device=device).unsqueeze(0)
    order = key.argsort(dim=1)  # (B, L)
    packed_vis = vis.gather(1, order)
    packed_pts = pts.gather(1, order.unsqueeze(-1).expand(B, L, 2))
    return packed_pts, packed_vis, order


class DiagonalFisherBlockSplit(nn.Module):
    """Diagonal-Fisher channel-split and last-block stability regularizer.

    Training-only anti-interference regularizer (zero inference overhead) that:
      1. Partitions stride-4 decoder feature channels into three functional
         subspaces (``core`` 45%, ``distal_chain`` 35%, ``shared`` 20%),
         penalizing Fisher-weighted normalized cross-covariance between the
         ``core`` and ``distal_chain`` partitions.
      2. Maintains a non-persistent online EMA of diagonal squared gradients
         and slow parameter anchors across the last ``num_blocks`` transformer
         blocks' output projections, penalizing Fisher-weighted drift.
    """

    def __init__(
        self,
        feat_channels: int,
        num_blocks: int = 3,
        ema: float = 0.95,
        core_frac: float = 0.45,
        chain_frac: float = 0.35,
    ) -> None:
        """Initialize subspace split widths and non-persistent Fisher state."""
        super().__init__()
        self.feat_channels = int(feat_channels)
        self.num_blocks = max(1, int(num_blocks))
        self.ema = float(ema)
        c_core = max(1, int(round(self.feat_channels * float(core_frac))))
        c_chain = max(1, int(round(self.feat_channels * float(chain_frac))))
        if c_core + c_chain > self.feat_channels:
            c_chain = max(1, self.feat_channels - c_core)
        self.c_core = c_core
        self.c_chain = c_chain
        # Non-persistent online diagonal Fisher state (never saved in inference weights).
        self.register_buffer(
            "feat_fisher_ema",
            torch.ones(self.feat_channels, dtype=torch.float32),
            persistent=False,
        )
        self._block_fisher: Dict[str, torch.Tensor] = {}
        self._block_anchor: Dict[str, torch.Tensor] = {}
        self._updates: int = 0

    @staticmethod
    def _last_block_projections(
        model: Optional[nn.Module], num_blocks: int
    ) -> List[Tuple[str, nn.Parameter]]:
        """Locate output projection weights on the last ``num_blocks`` ViT blocks."""
        if model is None:
            return []
        bb = getattr(model, "backbone", None)
        enc = getattr(bb, "enc", None) if bb is not None else None
        if enc is None:
            return []
        timm_m = getattr(enc, "timm_model", enc)
        blocks = getattr(timm_m, "blocks", None)
        if blocks is None:
            encoder_mod = getattr(enc, "encoder", None)
            if encoder_mod is None:
                vision_model = getattr(enc, "vision_model", None)
                encoder_mod = (
                    getattr(vision_model, "encoder", None)
                    if vision_model is not None
                    else None
                )
            if encoder_mod is not None:
                blocks = getattr(encoder_mod, "layer", None)
                if blocks is None:
                    blocks = getattr(encoder_mod, "layers", None)
        if blocks is None or len(blocks) == 0:
            return []
        selected = list(blocks)[-int(num_blocks) :]
        out: List[Tuple[str, nn.Parameter]] = []
        for idx, blk in enumerate(selected):
            for name, p in blk.named_parameters():
                if not p.requires_grad or p.ndim < 2:
                    continue
                if any(
                    k in name for k in ("proj.weight", "fc2.weight", "out_proj.weight")
                ):
                    out.append((f"b{idx}.{name}", p))
        return out

    @torch.no_grad()
    def update_fisher(self, model: Optional[nn.Module]) -> None:
        """Update diagonal-Fisher EMA and slow parameter anchors from ``.grad``."""
        decay = self.ema
        projs = self._last_block_projections(model, self.num_blocks)
        updated_any = False
        for key, param in projs:
            if param.grad is None:
                continue
            g2 = (
                param.grad.detach().float().pow(2).mean(dim=tuple(range(1, param.ndim)))
            )
            if (
                key not in self._block_fisher
                or self._block_fisher[key].device != param.device
            ):
                self._block_fisher[key] = g2.clone()
                self._block_anchor[key] = param.detach().float().clone()
            else:
                self._block_fisher[key].mul_(decay).add_(g2, alpha=1.0 - decay)
                self._block_anchor[key].mul_(decay).add_(
                    param.detach().float(), alpha=1.0 - decay
                )
            updated_any = True
        if updated_any:
            self._updates += 1

    def forward(
        self,
        decoder_feat: Optional[torch.Tensor],
        model: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute Fisher-split subspace decorrelation + last-block stability penalty."""
        device = (
            decoder_feat.device
            if decoder_feat is not None
            else self.feat_fisher_ema.device
        )
        zero = torch.zeros((), device=device, dtype=torch.float32)
        logs: Dict[str, torch.Tensor] = {
            "fisher_decorr": zero.detach(),
            "fisher_block": zero.detach(),
        }
        total = zero

        with torch.autocast(device_type=device.type, enabled=False):
            if (
                decoder_feat is not None
                and decoder_feat.shape[1] >= self.c_core + self.c_chain
            ):
                f = decoder_feat.float()
                B, C, h, w = f.shape
                f_flat = f.reshape(B, C, h * w)
                f_centered = f_flat - f_flat.mean(dim=-1, keepdim=True)
                f_norm = F.normalize(f_centered, p=2, dim=-1, eps=1e-6)
                f_core = f_norm[:, : self.c_core, :]  # (B, C1, S)
                f_chain = f_norm[
                    :, self.c_core : self.c_core + self.c_chain, :
                ]  # (B, C2, S)
                corr = torch.bmm(f_core, f_chain.transpose(1, 2))  # (B, C1, C2)
                w_diag = self.feat_fisher_ema.to(device=device)
                w_core = w_diag[: self.c_core]
                w_chain = w_diag[self.c_core : self.c_core + self.c_chain]
                w_mat = torch.sqrt((w_core[:, None] * w_chain[None, :]).clamp_min(1e-6))
                w_mat = w_mat / w_mat.mean().clamp_min(1e-6)
                decorr = (corr.pow(2) * w_mat.unsqueeze(0)).mean()
                total = total + decorr
                logs["fisher_decorr"] = decorr.detach()

            if self._updates >= 1 and model is not None:
                projs = self._last_block_projections(model, self.num_blocks)
                blk_terms = []
                for key, param in projs:
                    if key not in self._block_fisher:
                        continue
                    f_diag = self._block_fisher[key].to(device=param.device)
                    anchor = self._block_anchor[key].to(device=param.device)
                    f_normed = f_diag / f_diag.mean().clamp_min(1e-8)
                    diff2 = (
                        (param.float() - anchor)
                        .pow(2)
                        .mean(dim=tuple(range(1, param.ndim)))
                    )
                    blk_terms.append((f_normed * diff2).mean())
                if blk_terms:
                    blk_loss = torch.stack(blk_terms).mean()
                    total = total + blk_loss
                    logs["fisher_block"] = blk_loss.detach()

        return total, logs


def _resolve_scale_lengths(
    gt_kpts: torch.Tensor,
    node_weights: torch.Tensor,
    scale_pairs: Optional[torch.Tensor],
    crop_hw: Tuple[int, int],
) -> torch.Tensor:
    """Detached labelled body scale per sample, in crop pixels.

    The longest distance over the visible scale pairs; ``0.30 * max(H, W)`` when
    no pair is visible (or the distance is below ``0.08 * min(H, W)``).
    """
    B = gt_kpts.shape[0]
    device = gt_kpts.device
    fallback = 0.30 * float(max(crop_hw[0], crop_hw[1]))
    out = torch.full((B,), fallback, device=device, dtype=torch.float32)
    if scale_pairs is None or scale_pairs.numel() == 0:
        return out

    fin = torch.isfinite(gt_kpts).all(dim=-1) & (node_weights > 0.0)  # (B, K)
    h_idx = scale_pairs[:, 0]  # (P,)
    b_idx = scale_pairs[:, 1]  # (P,)
    ok = fin[:, h_idx] & fin[:, b_idx]  # (B, P)
    p_head = torch.nan_to_num(gt_kpts[:, h_idx], nan=0.0)  # (B, P, 2)
    p_base = torch.nan_to_num(gt_kpts[:, b_idx], nan=0.0)  # (B, P, 2)
    dists = torch.linalg.vector_norm(p_head - p_base, dim=-1)  # (B, P)
    dists = torch.where(ok, dists, torch.zeros_like(dists))
    max_d = dists.amax(dim=1)
    min_valid = 0.08 * float(min(crop_hw[0], crop_hw[1]))
    return torch.where(max_d >= min_valid, max_d, out).detach()


def compute_s2hand_and_blapose_loss(
    confmaps: torch.Tensor,
    gt_confmaps: torch.Tensor,
    gt_kpts: torch.Tensor,
    node_weights: torch.Tensor,
    chain_indices: torch.Tensor,
    chain_valid_len: torch.Tensor,
    unique_chain_channels: torch.Tensor,
    channel_to_compact: torch.Tensor,
    scale_pairs: Optional[torch.Tensor],
    crop_hw: Tuple[int, int],
    output_stride: int = 4,
    soft_argmax_beta: float = 20.0,
    soft_argmax_window: Optional[int] = 7,
    s2hand_grad_ratio: float = 0.1,
    s2hand_max_weight: float = 0.05,
    blapose_hop_ratio: float = 0.65,
    blapose_total_ratio: float = 1.85,
    blapose_weight: float = 0.002,
    use_s2hand: bool = True,
    use_blapose: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """S2HAND directed-bone loss and BLAPose plausibility penalty (see module).

    The soft-argmax runs on the chain channels only (``unique_chain_channels``),
    in float32 with autocast off.

    Returns:
        ``(scaled_s2hand_loss, scaled_blapose_loss, metrics_dict)``.
    """
    device = confmaps.device
    zero = confmaps.new_zeros((), dtype=torch.float32)
    metrics: Dict[str, torch.Tensor] = {
        "s2hand_raw": zero.detach(),
        "s2hand_scale": zero.detach(),
        "s2hand_loss": zero.detach(),
        "blapose_len": zero.detach(),
        "blapose_ang": zero.detach(),
        "blapose_loss": zero.detach(),
    }
    if (
        (not use_s2hand and not use_blapose)
        or chain_indices.numel() == 0
        or unique_chain_channels.numel() == 0
    ):
        return zero, zero, metrics

    with torch.autocast(device_type=device.type, enabled=False):
        B, K, h, w = confmaps.shape
        gt_k = gt_kpts.reshape(B, K, 2).to(device=device, dtype=torch.float32)
        nw = node_weights.reshape(B, K).to(device=device, dtype=torch.float32)

        sel_idx, sel_vis, sel_n_hops_full = _extract_active_chains(
            gt_k, nw, chain_indices, chain_valid_len, crop_hw
        )  # (B, L), (B, L), (B,)
        n_vis_chain = sel_vis.sum(dim=1)  # (B,)
        if not bool((n_vis_chain >= 2).any()):
            return zero, zero, metrics

        # Only the chain channels go through the soft-argmax.
        sub_cm = confmaps[:, unique_chain_channels].float()  # (B, U, h, w)
        pred_pts_sub = soft_argmax(
            sub_cm,
            output_stride=output_stride,
            beta=soft_argmax_beta,
            window=soft_argmax_window,
        )  # (B, U, 2)

        compact_sel = channel_to_compact[sel_idx].clamp_min(0)  # (B, L)
        L = sel_idx.shape[1]
        b_arange = torch.arange(B, device=device).unsqueeze(1).expand(B, L)
        pred_chain_raw = pred_pts_sub[b_arange, compact_sel]  # (B, L, 2)
        gt_chain_raw = torch.nan_to_num(gt_k[b_arange, sel_idx], nan=0.0)  # (B, L, 2)

        # Compact visible nodes preserving proximal->distal order
        pred_packed, vis_packed, orig_pos = _compact_visible_chain(
            pred_chain_raw, sel_vis
        )  # (B, L, 2), (B, L), (B, L)
        gt_packed, _, _ = _compact_visible_chain(gt_chain_raw, sel_vis)

        crop_scale = float(max(crop_hw[0], crop_hw[1]))

        # ----- 1. S2HAND: directed bone vectors anchored at stopgrad(anchor) -----
        s2_scaled = zero
        if use_s2hand:
            # Anchor at stopgrad(slot 0): the chain's first node when visible, else
            # its proximal-most visible node.
            pred_anchor = pred_packed[:, 0:1, :].detach()  # (B, 1, 2)
            gt_anchor = gt_packed[:, 0:1, :]  # (B, 1, 2)

            # A) Anchor-relative bone vectors: p_k - stopgrad(p_0) for k >= 1
            valid_rel = vis_packed[:, 0:1] & vis_packed[:, 1:]  # (B, L-1)
            pred_rel = (pred_packed[:, 1:, :] - pred_anchor) / crop_scale
            gt_rel = (gt_packed[:, 1:, :] - gt_anchor) / crop_scale
            rel_err = F.smooth_l1_loss(
                pred_rel, gt_rel, beta=0.02, reduction="none"
            ).sum(
                dim=-1
            )  # (B, L-1)

            # B) Consecutive directed hop vectors: p_{k+1} - p_k (with p_0 detached)
            pred_hop_src = torch.cat(
                [pred_packed[:, 0:1, :].detach(), pred_packed[:, 1:-1, :]], dim=1
            )  # (B, L-1, 2)
            pred_hop = (pred_packed[:, 1:, :] - pred_hop_src) / crop_scale
            gt_hop = (gt_packed[:, 1:, :] - gt_packed[:, :-1, :]) / crop_scale
            valid_hop = vis_packed[:, :-1] & vis_packed[:, 1:]  # (B, L-1)
            hop_err = F.smooth_l1_loss(
                pred_hop, gt_hop, beta=0.02, reduction="none"
            ).sum(dim=-1)

            denom_rel = valid_rel.float().sum().clamp_min(1.0)
            denom_hop = valid_hop.float().sum().clamp_min(1.0)
            s2_raw = 0.5 * (
                (rel_err * valid_rel.float()).sum() / denom_rel
                + (hop_err * valid_hop.float()).sum() / denom_hop
            )

            # Auto-scale cleanly to `s2hand_grad_ratio` x heatmap MSE grad norm on
            # the active chain channels (pure detached analytical norm ratio — zero
            # extra autograd passes and 100% torch.compile safe).
            with torch.no_grad():
                gt_sub = gt_confmaps[:, unique_chain_channels].float()
                nw_sub = nw[:, unique_chain_channels]  # (B, U)
                total_w = nw.sum().clamp_min(1.0)
                # Exact d(L_mse)/d(y_pr) on chain channels: 2 * w * (y_pr - y_gt) / (total_w * h * w)
                g_hm = (
                    2.0
                    * nw_sub[:, :, None, None]
                    * (sub_cm.detach() - gt_sub)
                    / (total_w * float(h * w))
                )
                g_hm_norm = torch.linalg.vector_norm(g_hm).clamp_min(1e-8)

                # Scale proxy for d(s2_raw)/d(sub_cm): soft_argmax has Jacobian norm
                # ~ beta * output_stride * std(grid) / (crop_scale * sqrt(N_edges))
                # Use the detached soft-argmax variance on the active chain channels.
                logits_det = sub_cm.detach().reshape(B, -1, h * w) * float(
                    soft_argmax_beta
                )
                if soft_argmax_window is not None:
                    pk = logits_det.argmax(dim=-1)
                    rows = torch.arange(h, device=device).repeat_interleave(w)
                    cols = torch.arange(w, device=device).repeat(h)
                    inside = (
                        (rows - (pk // w)[..., None]).abs() <= int(soft_argmax_window)
                    ) & ((cols - (pk % w)[..., None]).abs() <= int(soft_argmax_window))
                    logits_det = logits_det.masked_fill(~inside, float("-inf"))
                prob_det = torch.softmax(logits_det, dim=-1).reshape(B, -1, h, w)
                xs = torch.arange(w, device=device, dtype=torch.float32) * output_stride
                ys = torch.arange(h, device=device, dtype=torch.float32) * output_stride
                px = prob_det.sum(dim=2)  # (B, U, w)
                py = prob_det.sum(dim=3)  # (B, U, h)
                var_x = (px * (xs - (px * xs).sum(dim=-1, keepdim=True)).pow(2)).sum(
                    dim=-1
                )
                var_y = (py * (ys - (py * ys).sum(dim=-1, keepdim=True)).pow(2)).sum(
                    dim=-1
                )
                # RMS gradient norm of soft_argmax coordinate w.r.t. map pixels ~ beta * sqrt(var) / crop_scale
                n_act_edges = denom_rel.clamp_min(1.0)
                active_chain = (nw_sub > 0).float()
                mean_jac = (
                    torch.sqrt((var_x + var_y).clamp_min(1e-6)) * active_chain
                ).sum() / active_chain.sum().clamp_min(1.0)
                # Smooth-L1 slope saturation around beta=0.02
                slope = (s2_raw.detach() / 0.02).clamp(max=1.0)
                g_s2_est = (
                    slope
                    * float(soft_argmax_beta)
                    * mean_jac
                    / (crop_scale * torch.sqrt(n_act_edges))
                ).clamp_min(1e-8)
                auto_w = (float(s2hand_grad_ratio) * g_hm_norm / g_s2_est).clamp(
                    min=1e-6, max=float(s2hand_max_weight)
                )

            s2_scaled = auto_w * s2_raw
            metrics["s2hand_raw"] = s2_raw.detach()
            metrics["s2hand_scale"] = auto_w.detach()
            metrics["s2hand_loss"] = s2_scaled.detach()

        # ----- 2. BLAPose: soft-hinge bone length & >150 deg hairpin bend -----
        bla_scaled = zero
        if use_blapose:
            scale_len = _resolve_scale_lengths(gt_k, nw, scale_pairs, crop_hw)  # (B,)
            # Stop the gradient into the anchor (slot 0): BLAPose moves distal nodes.
            p_bla = torch.cat(
                [pred_packed[:, 0:1, :].detach(), pred_packed[:, 1:, :]], dim=1
            )
            seg_vec = p_bla[:, 1:, :] - p_bla[:, :-1, :]  # (B, L-1, 2)
            seg_len = torch.sqrt((seg_vec * seg_vec).sum(dim=-1) + 1e-6)  # (B, L-1)
            seg_ok = vis_packed[:, :-1] & vis_packed[:, 1:]  # (B, L-1)

            # Adjacent hop threshold: only enforce 0.65x scale when hop is truly
            # adjacent in a multi-segment chain (orig_pos diff == 1 and chain has >= 3 hops);
            # scale for coarser 1- or 2-segment chains so labelled chains aren't penalized.
            pos_step = (
                (orig_pos[:, 1:] - orig_pos[:, :-1]).clamp_min(1).float()
            )  # (B, L-1)
            schema_hops = sel_n_hops_full.unsqueeze(1).float()  # (B, 1)
            per_hop_cap = (
                torch.maximum(
                    torch.full_like(pos_step, float(blapose_hop_ratio)),
                    float(blapose_total_ratio) / schema_hops,
                )
                * pos_step
            )
            per_hop_cap = per_hop_cap.clamp(max=float(blapose_total_ratio))

            hop_ratio = seg_len / scale_len.unsqueeze(1).clamp_min(1.0)
            hop_pen = F.relu(hop_ratio - per_hop_cap).pow(2)
            hop_loss = (
                hop_pen * seg_ok.float()
            ).sum() / seg_ok.float().sum().clamp_min(1.0)

            # Total chain length > 1.85x scale
            total_chain_len = (seg_len * seg_ok.float()).sum(dim=1)  # (B,)
            has_any_seg = seg_ok.any(dim=1)
            tot_ratio = total_chain_len / scale_len.clamp_min(1.0)
            tot_pen = F.relu(tot_ratio - float(blapose_total_ratio)).pow(2)
            tot_loss = (
                tot_pen * has_any_seg.float()
            ).sum() / has_any_seg.float().sum().clamp_min(1.0)
            len_loss = hop_loss + tot_loss

            # Hairpin bend > 150 deg (cos(theta) < -0.866) on consecutive visible triplets
            ang_loss = zero
            if L >= 3:
                u = seg_vec[:, :-1, :]  # (B, L-2, 2)
                v = seg_vec[:, 1:, :]  # (B, L-2, 2)
                u_len = seg_len[:, :-1]
                v_len = seg_len[:, 1:]
                tri_ok = (
                    seg_ok[:, :-1] & seg_ok[:, 1:] & (u_len > 2.0) & (v_len > 2.0)
                )  # (B, L-2)
                if bool(tri_ok.any()):
                    cos_t = (
                        (u * v).sum(dim=-1) / (u_len * v_len).clamp_min(1e-6)
                    ).clamp(-1.0, 1.0)
                    # Bend > 150 deg <=> cos_t < cos(150 deg) = -0.8660254
                    ang_pen = F.relu(float(_COS_150_DEG) - cos_t).pow(2)
                    ang_loss = (
                        ang_pen * tri_ok.float()
                    ).sum() / tri_ok.float().sum().clamp_min(1.0)

            bla_raw = len_loss + ang_loss
            bla_scaled = float(blapose_weight) * bla_raw
            metrics["blapose_len"] = len_loss.detach()
            metrics["blapose_ang"] = ang_loss.detach()
            metrics["blapose_loss"] = bla_scaled.detach()

    return s2_scaled, bla_scaled, metrics


class TracePolylineAuxHead(nn.Module):
    """TRACE training-only 1x1 head predicting the chain polyline.

    Held by the LightningModule (outside ``self.model``) and left out of saved
    ``state_dict`` s, so inference and exported models do not have it.
    """

    def __init__(self, in_channels: int) -> None:
        """Build the 1x1 conv (small weights, bias -2: low initial probability)."""
        super().__init__()
        self.conv = nn.Conv2d(int(in_channels), 1, kernel_size=1, stride=1, padding=0)
        nn.init.normal_(self.conv.weight, std=0.01)
        nn.init.constant_(self.conv.bias, -2.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Predict ``(B, 1, h, w)`` polyline logits."""
        return self.conv(feat)


def rasterize_chain_polylines(
    gt_kpts: torch.Tensor,
    node_weights: torch.Tensor,
    chain_indices: torch.Tensor,
    chain_valid_len: torch.Tensor,
    crop_hw: Tuple[int, int],
    grid_hw: Tuple[int, int],
    output_stride: int = 4,
    half_width: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rasterize the 1-px labelled chain polylines on the ``(B, 1, h, w)`` grid.

    Returns:
        ``(target_mask (B, 1, h, w), sample_has_chain (B,))`` float32 in ``{0, 1}``.
    """
    device = gt_kpts.device
    B, K, _ = gt_kpts.shape
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    if chain_indices.numel() == 0:
        return (
            torch.zeros((B, 1, gh, gw), device=device, dtype=torch.float32),
            torch.zeros((B,), device=device, dtype=torch.float32),
        )

    sel_idx, sel_vis, _ = _extract_active_chains(
        gt_kpts.float(), node_weights.float(), chain_indices, chain_valid_len, crop_hw
    )
    L = sel_idx.shape[1]
    b_arange = torch.arange(B, device=device).unsqueeze(1).expand(B, L)
    gt_chain_raw = torch.nan_to_num(gt_kpts[b_arange, sel_idx].float(), nan=0.0)
    gt_packed, vis_packed, _ = _compact_visible_chain(gt_chain_raw, sel_vis)

    # Convert crop pixel coords to output grid coords (cell j sits at j * output_stride)
    pts_g = gt_packed / float(output_stride)  # (B, L, 2)
    seg_a = pts_g[:, :-1, :]  # (B, L-1, 2)
    seg_b = pts_g[:, 1:, :]  # (B, L-1, 2)
    seg_ok = vis_packed[:, :-1] & vis_packed[:, 1:]  # (B, L-1)
    sample_has = seg_ok.any(dim=1).float()  # (B,)

    if not bool(seg_ok.any()):
        return (
            torch.zeros((B, 1, gh, gw), device=device, dtype=torch.float32),
            sample_has,
        )

    xs = torch.arange(gw, device=device, dtype=torch.float32)  # (gw,)
    ys = torch.arange(gh, device=device, dtype=torch.float32)  # (gh,)

    # Vectorized point-to-segment distance across active samples only for speed/VRAM
    act_b = seg_ok.any(dim=1).nonzero(as_tuple=False).squeeze(1)  # (M,)
    a = seg_a[act_b]  # (M, S, 2)
    b = seg_b[act_b]  # (M, S, 2)
    ok = seg_ok[act_b]  # (M, S)

    ab = b - a  # (M, S, 2)
    ab_sq = (ab * ab).sum(dim=-1).clamp_min(1e-6)  # (M, S)

    # Broadcast over (M, S, gh, gw); M <= B samples, S chain segments.
    ap_x = xs[None, None, None, :] - a[:, :, 0:1, None]  # (M, S, 1, gw)
    ap_y = ys[None, None, :, None] - a[:, :, 1:2, None]  # (M, S, gh, 1)
    proj = (ap_x * ab[:, :, 0:1, None] + ap_y * ab[:, :, 1:2, None]) / ab_sq[
        :, :, None, None
    ]
    t = proj.clamp(0.0, 1.0)  # (M, S, gh, gw)
    rx = ap_x - t * ab[:, :, 0:1, None]
    ry = ap_y - t * ab[:, :, 1:2, None]
    d2 = rx * rx + ry * ry  # (M, S, gh, gw)

    r2 = float(half_width) * float(half_width)
    seg_mask = (d2 <= r2) & ok[:, :, None, None]  # (M, S, gh, gw)
    poly_act = seg_mask.any(dim=1).float()  # (M, gh, gw)

    target = torch.zeros((B, 1, gh, gw), device=device, dtype=torch.float32)
    target[act_b, 0] = poly_act
    return target, sample_has


def compute_trace_polyline_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    sample_has_chain: torch.Tensor,
    bottleneck_alpha: float = 4.0,
    pos_weight: float = 12.0,
) -> torch.Tensor:
    """Compute TRACE bottleneck-upweighted polyline BCE + Dice loss.

    Upweights positive polyline pixels with weakest predicted local path margin
    (where the predicted polyline breaks or fades out).
    """
    device = logits.device
    with torch.autocast(device_type=device.type, enabled=False):
        valid_b = sample_has_chain > 0.5
        if not bool(valid_b.any()):
            # Tied to the logits: the head still gets a (zero) gradient (DDP).
            return logits.float().sum() * 0.0

        lg = logits[valid_b].float()  # (M, 1, h, w)
        tg = target_mask[valid_b].float()  # (M, 1, h, w)
        probs = torch.sigmoid(lg)

        bce = F.binary_cross_entropy_with_logits(
            lg, tg, reduction="none"
        )  # (M, 1, h, w)
        with torch.no_grad():
            p_det = probs.detach()
            # Weakest margin on each sample's GT polyline (high deficiency -> bottleneck)
            defic = (1.0 - p_det) * tg
            max_defic = defic.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
            rel_bottleneck = (defic / max_defic).clamp(0.0, 1.0)
            w_pos = float(pos_weight) * (
                1.0
                + float(bottleneck_alpha)
                * (1.0 - p_det).pow(2)
                * (0.5 + 0.5 * rel_bottleneck)
            )
            w_pix = torch.where(tg > 0.5, w_pos, torch.ones_like(tg))

        weighted_bce = (bce * w_pix).sum() / w_pix.sum().clamp_min(1.0)

        # Soft Dice over active samples
        inter = (probs * tg).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + tg.sum(dim=(1, 2, 3))
        dice_loss = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()
        return 0.5 * weighted_bce + 0.5 * dice_loss


def compute_active_rspose_loss(
    y_preds: torch.Tensor,
    y_gt: torch.Tensor,
    node_weights: Optional[torch.Tensor] = None,
    k_pos: int = 12,
    k_neg: int = 64,
    fg_thresh: float = 0.5,
    bg_thresh: float = 0.05,
    rank_beta: float = 8.0,
    inst_sort_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """RSPose on the active (labelled) channels: spatial ranking + instance sorting.

    Runs only over channels with ``node_weights > 0`` (a sample's labelled nodes,
    not every channel of a merged head). Suppresses spurious background peaks
    and orders peak heights by localization quality.

    Returns:
        ``(rspose_loss, metrics)``.
    """
    device = y_preds.device
    zero = y_preds.new_zeros((), dtype=torch.float32)
    metrics = {"rspose_spatial": zero.detach(), "rspose_inst": zero.detach()}

    with torch.autocast(device_type=device.type, enabled=False):
        B, K, h, w = y_preds.shape
        S = h * w
        if node_weights is None:
            active_mask = y_gt.amax(dim=(2, 3)) > fg_thresh
        else:
            nw = node_weights.reshape(B, K).to(device=device)
            active_mask = (nw > 0.0) & (y_gt.amax(dim=(2, 3)) > 0.1)

        b_idx, c_idx = active_mask.nonzero(as_tuple=True)
        n_act = b_idx.numel()
        if n_act == 0:
            return zero, metrics

        # Gather ONLY active labeled maps: (N_act, S) — ~30x smaller than (B, K, S)!
        p_act = y_preds[b_idx, c_idx].float().reshape(n_act, S)
        g_act = y_gt[b_idx, c_idx].float().reshape(n_act, S)

        # ---- Term 1: Spatial-RS (Foreground vs Top-K Hard Background + Peak Sorting) ----
        kp = min(int(k_pos), S)
        kn = min(int(k_neg), S)

        # Top-kp GT foreground pixels (sorted descending by GT Gaussian value)
        g_pos, pos_idx = torch.topk(
            g_act, k=kp, dim=-1, largest=True, sorted=True
        )  # (N_act, kp)
        p_pos = p_act.gather(1, pos_idx)  # (N_act, kp)
        pos_valid = g_pos >= float(fg_thresh)
        # Always keep at least the true peak pixel (slot 0)
        pos_valid[:, 0] = True

        # Top-kn hardest background predicted pixels (where g < bg_thresh)
        p_bg_masked = torch.where(
            g_act < float(bg_thresh),
            p_act.detach(),
            torch.full_like(p_act, -1e4),
        )
        _, neg_idx = torch.topk(
            p_bg_masked, k=kn, dim=-1, largest=True, sorted=False
        )  # (N_act, kn)
        p_neg = p_act.gather(1, neg_idx)  # (N_act, kn)
        g_neg = g_act.gather(1, neg_idx)  # (N_act, kn)
        neg_valid = g_neg < float(bg_thresh)

        # Pairwise Spatial Ranking: want p_pos > p_neg + margin (margin = 0.5 * (g_pos - g_neg))
        # Shape: (N_act, kp, kn)
        margin_pn = (0.5 * (g_pos.unsqueeze(2) - g_neg.unsqueeze(1))).clamp(0.15, 0.5)
        diff_pn = p_neg.unsqueeze(1) - p_pos.unsqueeze(2) + margin_pn
        w_pn = (
            pos_valid.unsqueeze(2) & neg_valid.unsqueeze(1)
        ).float() * g_pos.unsqueeze(2)
        rank_pn = F.softplus(float(rank_beta) * diff_pn) / float(rank_beta)
        loss_pn = (rank_pn * w_pn).sum() / w_pn.sum().clamp_min(1.0)

        # Within-peak Spatial Sorting: for i < j with g_pos[i] > g_pos[j] + 0.05, enforce p_pos[i] > p_pos[j]
        dg_pp = g_pos.unsqueeze(2) - g_pos.unsqueeze(1)  # (N_act, kp, kp)
        pair_pp = (dg_pp > 0.05) & pos_valid.unsqueeze(2) & pos_valid.unsqueeze(1)
        diff_pp = p_pos.unsqueeze(1) - p_pos.unsqueeze(2) + 0.5 * dg_pp
        sort_pp = F.softplus(float(rank_beta) * diff_pp) / float(rank_beta)
        loss_pp = (sort_pp * pair_pp.float()).sum() / pair_pp.float().sum().clamp_min(
            1.0
        )

        spatial_rs = loss_pn + 0.25 * loss_pp

        # ---- Term 2: Instance-Sort (Peak Confidence vs Localization Quality) ----
        # Localization quality q in [0, 1]: expected GT Gaussian under sharpened predicted map
        prob_p = torch.softmax(p_act.detach() * 8.0, dim=-1)
        q_act = (prob_p * g_act).sum(dim=-1)  # (N_act,)
        s_act = p_act.amax(dim=-1)  # (N_act,) differentiable peak score

        # Pack active channels per sample into (B, M_max) for fast intra-sample sorting
        inst_sort = zero
        if float(inst_sort_weight) > 0.0:
            # Sample-local pair ranking via random/paired active subset across batch (O(N_act * 16))
            # Compare within same sample AND across batch neighbors for rich calibration!
            # Sort by sample index (already sorted since nonzero is row-major by b_idx)
            counts = torch.bincount(b_idx, minlength=B)
            m_max = int(counts.max().item())
            if m_max >= 2:
                # Vectorized offsets within each sample: pos_in_b = arange(n_act) - cum_start[b_idx]
                cum = torch.cumsum(counts, dim=0) - counts
                pos_in_b = torch.arange(n_act, device=device) - cum[b_idx]
                q_pad = torch.zeros((B, m_max), device=device, dtype=torch.float32)
                s_pad = torch.zeros((B, m_max), device=device, dtype=torch.float32)
                v_pad = torch.zeros((B, m_max), device=device, dtype=torch.bool)
                q_pad[b_idx, pos_in_b] = q_act
                s_pad[b_idx, pos_in_b] = s_act
                v_pad[b_idx, pos_in_b] = True

                dq = q_pad.unsqueeze(2) - q_pad.unsqueeze(1)  # (B, M, M)
                valid_pair = (dq > 0.05) & v_pad.unsqueeze(2) & v_pad.unsqueeze(1)
                if bool(valid_pair.any()):
                    ds = s_pad.unsqueeze(1) - s_pad.unsqueeze(2) + 0.25 * dq
                    l_is = F.softplus(float(rank_beta) * ds) / float(rank_beta)
                    inst_sort = (
                        l_is * valid_pair.float()
                    ).sum() / valid_pair.float().sum().clamp_min(1.0)

        total = spatial_rs + float(inst_sort_weight) * inst_sort
        metrics["rspose_spatial"] = spatial_rs.detach()
        metrics["rspose_inst"] = inst_sort.detach()
        return total, metrics


def compile_chains(
    part_names: Sequence[str],
    keypoint_chains: Optional[Sequence[Sequence[str]]],
    scale_pairs: Optional[Sequence[Sequence[str]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile explicit node chains and scale pairs to index arrays.

    Nodes are given by name or by index into ``part_names``.

    Args:
        part_names: The model's node names (confidence-map channel order).
        keypoint_chains: Ordered node chains (``>= 2`` nodes each), each from its
            anchor node (first) to its distal end.
        scale_pairs: Node pairs whose distance is the body scale.

    Returns:
        ``(chain_indices (C, L_max) with -1 padding, chain_valid_len (C,),
        unique_chain_channels (U,), channel_to_compact (K,) with -1 for nodes in
        no chain, scale_pairs (P, 2))``.

    Raises:
        ValueError: If a chain has fewer than 2 nodes, a pair is not 2 nodes, or
            a node is not one of ``part_names`` (or an index out of range).
    """
    names = list(part_names)
    name_to_idx = {n: i for i, n in enumerate(names)}
    K = len(names)

    def lookup(name, what):
        if isinstance(name, int) and not isinstance(name, bool):
            if not 0 <= name < K:
                raise ValueError(
                    f"chain_losses.{what}: node index {name} is out of range for "
                    f"the model's {K} nodes."
                )
            return name
        if name not in name_to_idx:
            raise ValueError(
                f"chain_losses.{what}: {name!r} is not a node of the model "
                f"({names})."
            )
        return name_to_idx[name]

    chains: List[List[int]] = []
    for chain in keypoint_chains or []:
        if len(chain) < 2:
            raise ValueError(
                f"chain_losses.keypoint_chains: each chain needs >= 2 nodes, got "
                f"{list(chain)}."
            )
        chains.append([lookup(n, "keypoint_chains") for n in chain])
    pairs: List[Tuple[int, int]] = []
    for pair in scale_pairs or []:
        if len(pair) != 2:
            raise ValueError(
                f"chain_losses.scale_pairs: each pair needs 2 nodes, got {list(pair)}."
            )
        pairs.append((lookup(pair[0], "scale_pairs"), lookup(pair[1], "scale_pairs")))

    scale = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not chains:
        return (
            np.zeros((0, 0), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.full((K,), -1, dtype=np.int64),
            scale,
        )
    l_max = max(len(c) for c in chains)
    chain_mat = np.full((len(chains), l_max), -1, dtype=np.int64)
    chain_lens = np.zeros((len(chains),), dtype=np.int64)
    uniq = sorted({idx for c in chains for idx in c})
    for ci, c in enumerate(chains):
        chain_mat[ci, : len(c)] = c
        chain_lens[ci] = len(c)
    ch_to_comp = np.full((K,), -1, dtype=np.int64)
    for ui, ch_id in enumerate(uniq):
        ch_to_comp[ch_id] = ui
    return chain_mat, chain_lens, np.asarray(uniq, dtype=np.int64), ch_to_comp, scale


#: ``state_dict`` key prefixes of a :class:`ChainLossSuite` (its only weights are
#: the TRACE head's), used to recognize the suite's keys in a checkpoint.
CHAIN_LOSS_STATE_PREFIXES = ("trace_head.",)


class ChainLossSuite(nn.Module):
    """The enabled S2HAND, BLAPose, TRACE and RSPose losses (see the module).

    The chain indices are non-persistent buffers. The optional
    :class:`TracePolylineAuxHead` (``trace_head``) is a submodule here, held by the
    LightningModule as ``chain_losses`` (outside ``self.model``).

    Args:
        part_names: The model's node names.
        output_stride: Confidence-map stride.
        feat_channels: Decoder feature channels (TRACE head input).
        keypoint_chains: Ordered node-name chains, anchor first; needed by
            S2HAND, BLAPose and TRACE.
        scale_pairs: Node-name pairs whose distance is the body scale; needed
            by BLAPose.
        (the other arguments are the ``ChainLossesConfig`` keys)

    Raises:
        ValueError: If an enabled loss lacks the chains / pairs it needs, or a
            name is not a node.
    """

    def __init__(
        self,
        part_names: Sequence[str],
        output_stride: int = 4,
        feat_channels: int = 256,
        s2hand_enabled: bool = False,
        s2hand_grad_ratio: float = 0.1,
        s2hand_max_weight: float = 0.05,
        soft_argmax_beta: float = 20.0,
        soft_argmax_window: Optional[int] = 7,
        blapose_enabled: bool = False,
        blapose_weight: float = 0.002,
        blapose_hop_ratio: float = 0.65,
        blapose_total_ratio: float = 1.85,
        trace_enabled: bool = False,
        trace_weight: float = 0.002,
        trace_bottleneck_alpha: float = 4.0,
        rspose_enabled: bool = False,
        rspose_weight: float = 0.0005,
        rspose_k_pos: int = 12,
        rspose_k_neg: int = 64,
        rspose_inst_sort_weight: float = 0.25,
        fisher_split_enabled: bool = False,
        fisher_split_weight: float = 0.0,
        fisher_split_blocks: int = 3,
        fisher_split_ema: float = 0.95,
        keypoint_chains: Optional[Sequence[Sequence[str]]] = None,
        scale_pairs: Optional[Sequence[Sequence[str]]] = None,
    ) -> None:
        """Compile the chains and build the TRACE head and Fisher split (when enabled)."""
        super().__init__()
        needs_chains = [
            name
            for name, on in (
                ("s2hand_enabled", s2hand_enabled),
                ("blapose_enabled", blapose_enabled),
                ("trace_enabled", trace_enabled),
            )
            if on
        ]
        if needs_chains and not keypoint_chains:
            raise ValueError(
                f"trainer_config.chain_losses: {needs_chains} need "
                "`keypoint_chains` (ordered node-name chains, anchor node first)."
            )
        if blapose_enabled and not scale_pairs:
            raise ValueError(
                "trainer_config.chain_losses: blapose_enabled needs `scale_pairs` "
                "(node-name pairs whose distance is the body scale)."
            )
        self.output_stride = int(output_stride)
        self.s2hand_enabled = bool(s2hand_enabled)
        self.s2hand_grad_ratio = float(s2hand_grad_ratio)
        self.s2hand_max_weight = float(s2hand_max_weight)
        self.soft_argmax_beta = float(soft_argmax_beta)
        self.soft_argmax_window = (
            None if soft_argmax_window is None else int(soft_argmax_window)
        )
        self.blapose_enabled = bool(blapose_enabled)
        self.blapose_weight = float(blapose_weight)
        self.blapose_hop_ratio = float(blapose_hop_ratio)
        self.blapose_total_ratio = float(blapose_total_ratio)
        self.trace_enabled = bool(trace_enabled)
        self.trace_weight = float(trace_weight)
        self.trace_bottleneck_alpha = float(trace_bottleneck_alpha)
        self.rspose_enabled = bool(rspose_enabled)
        self.rspose_weight = float(rspose_weight)
        self.rspose_k_pos = int(rspose_k_pos)
        self.rspose_k_neg = int(rspose_k_neg)
        self.rspose_inst_sort_weight = float(rspose_inst_sort_weight)
        self.fisher_split_enabled = bool(fisher_split_enabled)
        self.fisher_split_weight = float(fisher_split_weight)

        chain_mat, chain_lens, uniq_ch, ch_to_comp, pairs = compile_chains(
            part_names, keypoint_chains, scale_pairs
        )
        self.register_buffer(
            "chain_indices",
            torch.as_tensor(chain_mat, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "chain_valid_len",
            torch.as_tensor(chain_lens, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "unique_chain_channels",
            torch.as_tensor(uniq_ch, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "channel_to_compact",
            torch.as_tensor(ch_to_comp, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "scale_pairs", torch.as_tensor(pairs, dtype=torch.long), persistent=False
        )
        self.trace_head: Optional[TracePolylineAuxHead] = (
            TracePolylineAuxHead(feat_channels) if self.trace_enabled else None
        )
        self.fisher_split: Optional[DiagonalFisherBlockSplit] = (
            DiagonalFisherBlockSplit(
                feat_channels=feat_channels,
                num_blocks=fisher_split_blocks,
                ema=fisher_split_ema,
            )
            if self.fisher_split_enabled
            else None
        )

    def update_fisher(self, model: Optional[nn.Module]) -> None:
        """Update online diagonal-Fisher stats after backward (before optimizer step)."""
        if self.fisher_split is not None:
            self.fisher_split.update_fisher(model)

    def forward(
        self,
        y_preds: torch.Tensor,
        y_gt: torch.Tensor,
        gt_kpts: torch.Tensor,
        node_weights: Optional[torch.Tensor],
        crop_hw: Tuple[int, int],
        decoder_feat: Optional[torch.Tensor] = None,
        model: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """All enabled chain and active-channel losses of one batch."""
        B, K, gh, gw = y_preds.shape
        device = y_preds.device
        nw = (
            node_weights.reshape(B, K).to(device=device, dtype=torch.float32)
            if node_weights is not None
            else torch.ones((B, K), device=device, dtype=torch.float32)
        )
        total = y_preds.new_zeros((), dtype=torch.float32)
        logs: Dict[str, torch.Tensor] = {}

        if self.s2hand_enabled or self.blapose_enabled:
            s2_loss, bla_loss, sb_logs = compute_s2hand_and_blapose_loss(
                confmaps=y_preds,
                gt_confmaps=y_gt,
                gt_kpts=gt_kpts,
                node_weights=nw,
                chain_indices=self.chain_indices,
                chain_valid_len=self.chain_valid_len,
                unique_chain_channels=self.unique_chain_channels,
                channel_to_compact=self.channel_to_compact,
                scale_pairs=self.scale_pairs,
                crop_hw=crop_hw,
                output_stride=self.output_stride,
                soft_argmax_beta=self.soft_argmax_beta,
                soft_argmax_window=self.soft_argmax_window,
                s2hand_grad_ratio=self.s2hand_grad_ratio,
                s2hand_max_weight=self.s2hand_max_weight,
                blapose_hop_ratio=self.blapose_hop_ratio,
                blapose_total_ratio=self.blapose_total_ratio,
                blapose_weight=self.blapose_weight,
                use_s2hand=self.s2hand_enabled,
                use_blapose=self.blapose_enabled,
            )
            if self.s2hand_enabled:
                total = total + s2_loss
                logs["s2hand_loss"] = sb_logs["s2hand_loss"]
                logs["s2hand_raw"] = sb_logs["s2hand_raw"]
            if self.blapose_enabled:
                total = total + bla_loss
                logs["blapose_loss"] = sb_logs["blapose_loss"]

        if (
            self.trace_enabled
            and self.trace_head is not None
            and decoder_feat is not None
        ):
            t_mask, has_chain = rasterize_chain_polylines(
                gt_kpts.reshape(B, K, 2).to(device=device),
                nw,
                self.chain_indices,
                self.chain_valid_len,
                crop_hw=crop_hw,
                grid_hw=(gh, gw),
                output_stride=self.output_stride,
            )
            t_logits = self.trace_head(decoder_feat)
            t_raw = compute_trace_polyline_loss(
                t_logits,
                t_mask,
                has_chain,
                bottleneck_alpha=self.trace_bottleneck_alpha,
            )
            t_loss = float(self.trace_weight) * t_raw
            total = total + t_loss
            logs["trace_loss"] = t_loss.detach()
            logs["trace_raw"] = t_raw.detach()

        if self.rspose_enabled:
            rs_raw, rs_logs = compute_active_rspose_loss(
                y_preds=y_preds,
                y_gt=y_gt,
                node_weights=nw,
                k_pos=self.rspose_k_pos,
                k_neg=self.rspose_k_neg,
                inst_sort_weight=self.rspose_inst_sort_weight,
            )
            rs_loss = float(self.rspose_weight) * rs_raw
            total = total + rs_loss
            logs["rspose_loss"] = rs_loss.detach()
            logs["rspose_raw"] = rs_raw.detach()

        if self.fisher_split is not None and (
            decoder_feat is not None or model is not None
        ):
            fs_raw, fs_logs = self.fisher_split(decoder_feat, model=model)
            fs_loss = float(self.fisher_split_weight) * fs_raw
            total = total + fs_loss
            logs["fisher_split_loss"] = fs_loss.detach()
            logs.update(fs_logs)

        return total, logs
