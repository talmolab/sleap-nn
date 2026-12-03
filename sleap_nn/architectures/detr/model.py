"""The ``bbox_detr`` detector after the backbone: projector, proposals, decoder, heads.

Port of HF transformers' ``RfDetrModel`` + ``RfDetrForObjectDetection``
(``models/rf_detr``, transformers 5.20.2) minus the backbone, for box detection
only. Given the backbone's tapped token maps:

1. **Projector.** Concatenate the taps, C2f + LayerNorm -> one ``hidden_dim`` map
   ("memory") at the token stride.
2. **Two-stage proposals.** Every memory token is a proposal box (its cell center,
   ``wh = 0.05``). Per query group: Linear + LayerNorm, an encoder class head and an
   encoder box head (deltas on the proposal), then the top ``num_queries`` tokens
   by max class logit. Their boxes, detached, are the group's reference boxes.
3. **Queries.** Learned content queries (``query_feat``) and learned reference
   deltas (``reference_point_embed``, zero-init) applied on the proposal boxes,
   both ``num_queries * group_detr`` long. Training uses all groups; eval only
   group 0.
4. **Decoder.** Every layer attends around the same reference boxes (RF-DETR's
   ``lite_refpoint_refine``), or, with ``iter_box_refine`` (off by default),
   around the previous layer's refined boxes (Deformable DETR / DINO).
5. **Heads.** One class head (``num_classes + 1`` sigmoid logits) and one box MLP
   (deltas on the reference boxes), shared by every decoder layer. Optionally
   (``num_keypoints > 0``, experimental) a keypoint MLP and a visibility head on
   the same query embeddings (:meth:`BBoxDetrHead.keypoint_outputs`), and with
   ``pose_lqe`` a :class:`PoseLQERefiner` that refines the visibility logits from
   the memory sampled at the predicted keypoints.

Training-only options (off by default, no parameters or cost at inference when
off): denoising queries (``dn_enabled``, :meth:`BBoxDetrHead.prepare_dn_queries`)
decoded in a separate pass and returned as ``dn_outputs``.

Outputs are the dict :class:`~sleap_nn.training.detr.SetCriterion` consumes:
``pred_logits`` / ``pred_boxes`` of the last layer, ``aux_outputs`` of the earlier
layers and ``enc_outputs`` of the proposals. Boxes are normalized ``cxcywh``
relative to the model input.

Deviation from HF: there is no pixel mask. Boxes are relative to the whole input
tensor (padding included), which is what sleap-nn's data pipeline produces;
HF's mask-free path (all-valid mask) is the same computation.
"""

import contextlib
import copy
import itertools
import math
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from sleap_nn.architectures.detr.decoder import (
    MLP,
    DCAGate,
    Decoder,
    GroupSelfAttention,
    refine_boxes,
)
from sleap_nn.architectures.detr.deformable_attention import (
    MultiScaleDeformableAttention,
)
from sleap_nn.architectures.detr.projector import ScaleProjector

#: Proposal width/height (normalized) of the two-stage token proposals.
PROPOSAL_WH = 0.05
#: Proposals with any coordinate outside ``(PROPOSAL_MIN, 1 - PROPOSAL_MIN)`` are
#: invalid (never selected), as in Deformable DETR.
PROPOSAL_MIN = 0.01

_DETR_QUERY_FEATURES_LOCAL = threading.local()


@contextlib.contextmanager
def detr_query_features_context(enabled: bool = True):
    """Enable/disable returning final decoder query features ``pred_query_features``.

    Off by default so standard training and inference incur zero extra output
    overhead. Used by :class:`~sleap_nn.export.wrappers.bbox.BBoxONNXWrapper`
    (``--export-query-features``) and :class:`~sleap_nn.inference.layers.bbox.BBoxLayer`
    (``PostprocessConfig.return_features=True``).
    """
    previous = getattr(_DETR_QUERY_FEATURES_LOCAL, "enabled", False)
    _DETR_QUERY_FEATURES_LOCAL.enabled = bool(enabled)
    try:
        yield
    finally:
        _DETR_QUERY_FEATURES_LOCAL.enabled = previous


def token_proposals(
    spatial_shapes: Sequence[Tuple[int, int]],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One proposal box per token: the cell center with ``wh = 0.05 * 2**level``.

    Args:
        spatial_shapes: ``(h, w)`` of each level.
        device: Device of the outputs.
        dtype: Dtype of the proposals.

    Returns:
        ``(proposals, invalid)``: ``(S, 4)`` normalized ``cxcywh`` proposals (0 where
        invalid) and the ``(S, 1)`` bool mask of proposals with a coordinate
        outside ``(0.01, 0.99)``.
    """
    proposals = []
    for level, (h, w) in enumerate(spatial_shapes):
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        wh = torch.full_like(grid_x, PROPOSAL_WH * 2.0**level)
        proposals.append(torch.stack([grid_x, grid_y, wh, wh], dim=-1).view(-1, 4))
    proposals = torch.cat(proposals, dim=0)
    valid = ((proposals > PROPOSAL_MIN) & (proposals < 1 - PROPOSAL_MIN)).all(
        -1, keepdim=True
    )
    return proposals.masked_fill(~valid, 0.0), ~valid


class PoseLQERefiner(nn.Module):
    """Keypoint visibility refinement from local evidence (Pose-LQE, DETRPose).

    Samples the projected memory map at each predicted keypoint (bilinear
    ``grid_sample``) and predicts a residual on the keypoint's visibility logit
    from ``[local feature, query feature, box-relative offset, base logit]``. The
    last layer starts at zero, so the refiner starts as the identity.

    Args:
        hidden_dim: Width of the memory and query embeddings.
        proj_dim: Width of the projected local and query features.
    """

    def __init__(self, hidden_dim: int, proj_dim: int = 64):
        """Initialize the projections and the residual MLP (zero last layer)."""
        super().__init__()
        self.feat_proj = nn.Linear(hidden_dim, proj_dim)
        self.query_proj = nn.Linear(hidden_dim, proj_dim)
        # Input: [local feature, query feature, offset (2), base logit (1)].
        self.norm = nn.LayerNorm(2 * proj_dim + 3)
        self.fc1 = nn.Linear(2 * proj_dim + 3, proj_dim)
        self.fc2 = nn.Linear(proj_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        feat_map: torch.Tensor,
        hidden: torch.Tensor,
        points: torch.Tensor,
        offsets: torch.Tensor,
        base_vis: torch.Tensor,
    ) -> torch.Tensor:
        """Refined visibility logits.

        Args:
            feat_map: ``(B, D, H, W)`` projected memory map.
            hidden: ``(L, B, Q, D)`` decoder query embeddings.
            points: ``(L, B, Q, K, 2)`` normalized ``xy`` keypoints.
            offsets: ``(L, B, Q, K, 2)`` box-relative keypoint offsets.
            base_vis: ``(L, B, Q, K)`` visibility logits.

        Returns:
            ``(L, B, Q, K)`` refined visibility logits.
        """
        num_layers, batch, num_queries, num_kpts, _ = points.shape
        # Project before sampling: a linear map commutes with bilinear weights,
        # so sampling the narrower map is the same and cheaper.
        feat_proj_map = (
            self.feat_proj(feat_map.permute(0, 2, 3, 1))
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        proj_dim = feat_proj_map.shape[1]
        grid = (
            points.detach()
            .clamp(0.0, 1.0)
            .permute(1, 0, 2, 3, 4)
            .reshape(batch, num_layers * num_queries, num_kpts, 2)
            * 2.0
            - 1.0
        ).to(dtype=feat_proj_map.dtype)
        sampled = F.grid_sample(
            feat_proj_map,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # (B, proj_dim, L * Q, K)
        f_loc = (
            sampled.permute(0, 2, 3, 1)
            .reshape(batch, num_layers, num_queries, num_kpts, proj_dim)
            .permute(1, 0, 2, 3, 4)
        )  # (L, B, Q, K, proj_dim)
        f_qry = self.query_proj(hidden)[..., None, :].expand_as(f_loc)
        inp = torch.cat(
            [
                f_loc,
                f_qry.to(f_loc.dtype),
                offsets.detach().to(f_loc.dtype),
                base_vis.detach().to(f_loc.dtype)[..., None],
            ],
            dim=-1,
        )
        delta = self.fc2(F.relu(self.fc1(self.norm(inp)))).squeeze(-1)
        return base_vis + delta.to(base_vis.dtype)


class BBoxDetrHead(nn.Module):
    """Everything of the ``bbox_detr`` detector after the backbone.

    Attributes:
        num_classes: Number of object classes (logits are ``num_classes + 1``).
        hidden_dim: Width of the memory and queries.
        num_queries: Queries per group (and detections per image at eval).
        group_detr: Query groups in training.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 1,
        hidden_dim: int = 256,
        num_queries: int = 300,
        group_detr: int = 13,
        dec_layers: int = 3,
        sa_nheads: int = 8,
        ca_nheads: int = 16,
        dec_n_points: int = 2,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
        c2f_num_blocks: int = 3,
        c2f_expansion: float = 0.5,
        projector_activation: str = "silu",
        decoder_activation: str = "relu",
        num_keypoints: int = 0,
        pose_lqe: bool = False,
        dn_enabled: bool = False,
        dn_num_groups: int = 5,
        dn_max_queries: int = 100,
        dn_box_noise_scale: float = 0.4,
        dn_kpt_noise_scale: float = 0.25,
        dn_label_noise_ratio: float = 0.25,
        dca_gate: bool = False,
        iter_box_refine: bool = False,
        vis_prior_prob: Optional[float] = None,
    ):
        """Initialize the detector.

        Args:
            in_channels: Channels of the concatenated backbone taps.
            num_classes: Number of object classes.
            hidden_dim: Width of the memory and queries.
            num_queries: Queries per group.
            group_detr: Query groups in training (Group DETR).
            dec_layers: Decoder layers.
            sa_nheads: Decoder self-attention heads.
            ca_nheads: Decoder deformable cross-attention heads.
            dec_n_points: Sampling points per cross-attention head.
            dim_feedforward: Decoder FFN hidden width.
            dropout: Decoder dropout.
            c2f_num_blocks: Bottlenecks in the projector's C2f block.
            c2f_expansion: C2f hidden width fraction.
            projector_activation: Projector activation.
            decoder_activation: Decoder FFN activation.
            num_keypoints: Keypoints per query (experimental; see
                :meth:`keypoint_outputs`). ``0`` (default): boxes only, and no
                keypoint module is built.
            pose_lqe: With keypoints, refine the visibility logits with a
                :class:`PoseLQERefiner` (module ``pose_lqe``).
            dn_enabled: Training-only denoising queries (modules
                ``dn_label_embed`` and, with keypoints, ``dn_pose_embed``); see
                :meth:`prepare_dn_queries`.
            dn_num_groups: Denoising groups per batch (fewer when a group would
                exceed ``dn_max_queries``).
            dn_max_queries: Most denoising queries per image.
            dn_box_noise_scale: Box jitter of the positive denoising queries, as a
                fraction of the box size.
            dn_kpt_noise_scale: Keypoint jitter of the positive denoising queries,
                in box-relative units.
            dn_label_noise_ratio: Fraction of positive denoising queries whose class
                label is replaced by a random one.
            dca_gate: Fuse each decoder query with its cross-attention output by
                a learned :class:`~sleap_nn.architectures.detr.decoder.DCAGate`
                instead of a residual sum (modules ``decoder.layers.*.dca_gate``).
            iter_box_refine: Refine the reference boxes layer by layer with the
                shared box head (see :meth:`Decoder.forward`); every layer's boxes
                are deltas on the reference that layer attended around. No
                parameters.
            vis_prior_prob: With keypoints, initialize the visibility bias to this
                prior probability (``None``: PyTorch's default init). Used with
                ``keypoints.unmatched_vis_weight``.
        """
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.group_detr = group_detr
        self.iter_box_refine = bool(iter_box_refine)

        self.projector = ScaleProjector(
            in_channels,
            hidden_dim,
            num_blocks=c2f_num_blocks,
            expansion=c2f_expansion,
            activation=projector_activation,
        )
        self.decoder = Decoder(
            num_layers=dec_layers,
            d_model=hidden_dim,
            sa_nheads=sa_nheads,
            ca_nheads=ca_nheads,
            n_points=dec_n_points,
            n_levels=1,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=decoder_activation,
            dca_gate=bool(dca_gate),
        )
        self.query_feat = nn.Embedding(num_queries * group_detr, hidden_dim)
        self.reference_point_embed = nn.Embedding(num_queries * group_detr, 4)

        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        self.enc_output = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(group_detr)
        )
        self.enc_output_norm = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(group_detr)
        )
        self._reset_parameters()
        # The encoder heads start as copies of the (initialized) decoder heads.
        self.enc_out_class_embed = nn.ModuleList(
            copy.deepcopy(self.class_embed) for _ in range(group_detr)
        )
        self.enc_out_bbox_embed = nn.ModuleList(
            copy.deepcopy(self.bbox_embed) for _ in range(group_detr)
        )
        self.num_keypoints = int(num_keypoints)
        self.pose_lqe_enabled = bool(pose_lqe and self.num_keypoints > 0)
        self.dn_enabled = bool(dn_enabled)
        self.dn_num_groups = int(dn_num_groups)
        self.dn_max_queries = int(dn_max_queries)
        self.dn_box_noise_scale = float(dn_box_noise_scale)
        self.dn_kpt_noise_scale = float(dn_kpt_noise_scale)
        self.dn_label_noise_ratio = float(dn_label_noise_ratio)
        if self.num_keypoints > 0:
            # Built last, so the box detector's modules draw the same initial
            # weights with or without the keypoint branch.
            self.keypoint_embed = MLP(
                hidden_dim, hidden_dim, 2 * self.num_keypoints, num_layers=3
            )
            self.keypoint_visibility_embed = nn.Linear(hidden_dim, self.num_keypoints)
            # Every point starts at its box center.
            nn.init.zeros_(self.keypoint_embed.layers[-1].weight)
            nn.init.zeros_(self.keypoint_embed.layers[-1].bias)
            if vis_prior_prob is not None and 0.0 < vis_prior_prob < 1.0:
                nn.init.constant_(
                    self.keypoint_visibility_embed.bias,
                    -math.log((1.0 - vis_prior_prob) / vis_prior_prob),
                )
            if self.pose_lqe_enabled:
                self.pose_lqe = PoseLQERefiner(hidden_dim)
        if self.dn_enabled:
            self.dn_label_embed = nn.Embedding(num_classes + 1, hidden_dim)
            nn.init.normal_(self.dn_label_embed.weight, std=0.02)
            if self.num_keypoints > 0:
                self.dn_pose_embed = nn.Sequential(
                    nn.Linear(3 * self.num_keypoints, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
                nn.init.xavier_uniform_(self.dn_pose_embed[0].weight, gain=0.1)
                nn.init.zeros_(self.dn_pose_embed[0].bias)

    @torch.no_grad()
    def _reset_parameters(self):
        """RF-DETR init.

        Xavier on the matrices of the decoder and the encoder proposal projections
        (``enc_output``), then the self- and deformable-attention inits; reference
        deltas at 0; class bias at prior 0.01; last box layer at 0.
        """
        for p in itertools.chain(
            self.decoder.parameters(), self.enc_output.parameters()
        ):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for module in self.decoder.modules():
            if isinstance(
                module, (GroupSelfAttention, MultiScaleDeformableAttention, DCAGate)
            ):
                module.reset_parameters()
        nn.init.zeros_(self.reference_point_embed.weight)
        prior_prob = 0.01
        nn.init.constant_(
            self.class_embed.bias, -math.log((1 - prior_prob) / prior_prob)
        )
        nn.init.zeros_(self.bbox_embed.layers[-1].weight)
        nn.init.zeros_(self.bbox_embed.layers[-1].bias)

    def _proposals(
        self,
        memory: torch.Tensor,
        proposals: torch.Tensor,
        invalid: torch.Tensor,
        group: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-``num_queries`` encoder proposals of one query group.

        Args:
            memory: ``(B, S, D)`` memory with invalid tokens zeroed.
            proposals: ``(S, 4)`` token proposals.
            invalid: ``(S, 1)`` invalid-proposal mask.
            group: Query group index.

        Returns:
            ``(logits, boxes, reference)``: the selected tokens' encoder class
            logits ``(B, Q, C + 1)`` and boxes ``(B, Q, 4)`` (with gradients), and
            the boxes detached as reference boxes.
        """
        query = self.enc_output_norm[group](self.enc_output[group](memory))
        logits = self.enc_out_class_embed[group](query)
        boxes = refine_boxes(proposals, self.enc_out_bbox_embed[group](query))
        scores = logits.masked_fill(invalid, float("-inf")).max(-1).values
        topk = scores.topk(self.num_queries, dim=1).indices
        logits = logits.gather(1, topk[..., None].expand(-1, -1, logits.shape[-1]))
        boxes = boxes.gather(1, topk[..., None].expand(-1, -1, 4))
        return logits, boxes, boxes.detach()

    def keypoint_outputs(
        self,
        hidden: torch.Tensor,
        boxes: torch.Tensor,
        feat_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keypoints and visibility logits of every query (experimental branch).

        Each query's ``K`` points are offsets from its predicted box center in
        units of the box's width and height, ``xy = c + d * wh`` (box-relative
        keypoints as in ED-Pose, Yang et al. 2023). The box is detached here, so the
        keypoint loss trains the query embedding and the keypoint MLP, not the box.
        With ``pose_lqe`` and ``feat_map``, the visibility logits are refined by
        :class:`PoseLQERefiner`.

        Args:
            hidden: ``(L, B, Q, D)`` query embeddings.
            boxes: ``(L, B, Q, 4)`` the queries' normalized ``cxcywh`` boxes.
            feat_map: ``(B, D, h, w)`` projected memory map (used by ``pose_lqe``).

        Returns:
            ``(points (..., Q, K, 2), logits (..., Q, K))``: normalized ``xy``
            relative to the model input and visibility logits.
        """
        offsets = self.keypoint_embed(hidden)
        offsets = offsets.reshape(*offsets.shape[:-1], self.num_keypoints, 2)
        box = boxes.detach()[..., None, :]
        points = box[..., :2] + offsets * box[..., 2:]
        vis = self.keypoint_visibility_embed(hidden)
        if self.pose_lqe_enabled and feat_map is not None:
            vis = self.pose_lqe(feat_map, hidden, points, offsets, vis)
        return points, vis

    def prepare_dn_queries(
        self,
        targets: Sequence[Dict[str, torch.Tensor]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]]:
        """Denoising queries (training only), as in DN-DETR / DINO / DETRPose.

        For each of ``G`` groups and each target ``t`` of an image with ``n``
        targets, two queries are made:

        - **Positive**: the target box jittered by up to ``dn_box_noise_scale / 2``
          of its size (center) and scale, with the target's label (a random one
          with probability ``dn_label_noise_ratio``) and, with keypoints, its
          box-relative keypoints jittered by up to ``dn_kpt_noise_scale``
          (labelled points only). It is supervised by ``t`` (known match).
        - **Hard negative**: a box shifted by 0.45-0.9 of the target's size, or
          (half the time, when the image has 2+ targets) the union of the target
          and its nearest neighbour; the target's label; keypoints mixed from the
          two targets with larger jitter. It is supervised as background.

        The query embedding is ``dn_label_embed(label)`` (+ ``dn_pose_embed`` of
        ``[offsets, labelled flags]``); the reference box is the noised box. Each
        group attends only within itself (block-diagonal mask), and padded slots
        are masked out.

        Args:
            targets: Per-image target dicts (see
                :func:`~sleap_nn.data.bboxes.collate_set_targets`).
            device: Device of the queries.
            dtype: Dtype of the queries.

        Returns:
            ``(queries (B, P, D), reference boxes (B, P, 4), attention mask
            (B, 1, P, P) bool, meta)`` with ``meta`` holding ``pos_indices`` (per
            image ``(query index, target index)``), ``neg_mask`` / ``valid_mask``
            ``(B, P)``, ``num_groups`` and ``single_pad``; ``None`` when the batch
            has no targets.
        """
        batch = len(targets)
        sizes = [len(t["boxes"]) for t in targets]
        max_n = max(sizes, default=0)
        if max_n == 0:
            return None

        num_groups = max(
            1, min(self.dn_num_groups, self.dn_max_queries // max(2 * max_n, 1))
        )
        single_pad = max_n
        pad_size = 2 * single_pad * num_groups
        s_box = self.dn_box_noise_scale
        s_kpt = self.dn_kpt_noise_scale
        num_kpts = self.num_keypoints

        dn_labels = torch.full(
            (batch, pad_size), self.num_classes, dtype=torch.long, device=device
        )
        dn_boxes = torch.full(
            (batch, pad_size, 4), 0.5, dtype=torch.float32, device=device
        )
        dn_pose_feats = (
            torch.zeros(
                (batch, pad_size, 3 * num_kpts), dtype=torch.float32, device=device
            )
            if num_kpts > 0
            else None
        )
        dn_neg_mask = torch.zeros((batch, pad_size), dtype=torch.bool, device=device)
        dn_valid_mask = torch.zeros((batch, pad_size), dtype=torch.bool, device=device)
        dn_pos_indices: List[Tuple[torch.Tensor, torch.Tensor]] = []
        empty_idx = torch.zeros(0, dtype=torch.int64, device=device)

        for b, n in enumerate(sizes):
            if n == 0:
                dn_pos_indices.append((empty_idx, empty_idx))
                continue
            gt_b = targets[b]["boxes"].to(device=device, dtype=torch.float32)
            gt_l = targets[b]["labels"].to(device=device, dtype=torch.long)

            if dn_pose_feats is not None and "keypoints" in targets[b]:
                gt_k = torch.nan_to_num(
                    targets[b]["keypoints"].to(device=device, dtype=torch.float32)
                )  # (n, K, 2)
                gt_w = targets[b]["keypoint_weights"].to(device, torch.float32)
                gt_v = targets[b]["keypoint_visible"].to(device, torch.float32)
                gt_on = ((gt_w * gt_v) > 0).float()  # (n, K)
                gt_rel = (
                    (gt_k - gt_b[:, None, :2]) / gt_b[:, None, 2:].clamp(min=0.01)
                ).clamp(-2.0, 2.0) * gt_on[..., None]
            elif dn_pose_feats is not None:
                gt_on = torch.zeros((n, num_kpts), dtype=torch.float32, device=device)
                gt_rel = torch.zeros(
                    (n, num_kpts, 2), dtype=torch.float32, device=device
                )

            if n >= 2:
                # Nearest other target, for the merged-pair hard negatives.
                cd = torch.cdist(gt_b[:, :2], gt_b[:, :2], p=2)
                cd.fill_diagonal_(float("inf"))
                nbr_idx = cd.argmin(dim=1)  # (n,)
                gt_xyxy = torch.cat(
                    [gt_b[:, :2] - 0.5 * gt_b[:, 2:], gt_b[:, :2] + 0.5 * gt_b[:, 2:]],
                    dim=-1,
                )
            else:
                nbr_idx = None
                gt_xyxy = None

            q_list, t_list = [], []
            ar_n = torch.arange(n, dtype=torch.int64, device=device)

            for g in range(num_groups):
                pos_lo = 2 * g * single_pad
                pos_hi = pos_lo + n
                neg_lo = (2 * g + 1) * single_pad
                neg_hi = neg_lo + n

                # Positive queries: jittered box, (noisy) label, jittered pose.
                if s_box > 0.0:
                    n_xy = (torch.rand(n, 2, device=device) * 2.0 - 1.0) * (0.5 * s_box)
                    n_wh = (torch.rand(n, 2, device=device) * 2.0 - 1.0) * (0.5 * s_box)
                    p_cxcy = (gt_b[:, :2] + n_xy * gt_b[:, 2:]).clamp(1e-3, 1.0 - 1e-3)
                    p_wh = (gt_b[:, 2:] * (1.0 + n_wh).clamp(min=0.5)).clamp(1e-3, 1.0)
                    dn_boxes[b, pos_lo:pos_hi] = torch.cat([p_cxcy, p_wh], dim=-1)
                else:
                    dn_boxes[b, pos_lo:pos_hi] = gt_b

                p_lbl = gt_l.clone()
                if self.dn_label_noise_ratio > 0.0:
                    flip = torch.rand(n, device=device) < self.dn_label_noise_ratio
                    if flip.any():
                        p_lbl[flip] = torch.randint(
                            0, self.num_classes + 1, (int(flip.sum()),), device=device
                        )
                dn_labels[b, pos_lo:pos_hi] = p_lbl

                if dn_pose_feats is not None:
                    k_noise = (
                        (torch.rand(n, num_kpts, 2, device=device) * 2.0 - 1.0)
                        * s_kpt
                        * gt_on[..., None]
                    )
                    p_rel = (gt_rel + k_noise).clamp(-2.0, 2.0)
                    dn_pose_feats[b, pos_lo:pos_hi] = torch.cat(
                        [p_rel.flatten(1), gt_on], dim=-1
                    )

                dn_valid_mask[b, pos_lo:pos_hi] = True
                q_list.append(ar_n + pos_lo)
                t_list.append(ar_n)

                # Hard negatives: shifted duplicate, or the union with a neighbour.
                sign = (
                    torch.randint(0, 2, (n, 2), device=device, dtype=torch.float32)
                    * 2.0
                    - 1.0
                )
                mag = 0.45 + 0.45 * torch.rand(n, 2, device=device)
                sc_wh = 0.8 + 0.6 * torch.rand(n, 2, device=device)
                neg_cxcy = (gt_b[:, :2] + sign * mag * gt_b[:, 2:]).clamp(
                    1e-3, 1.0 - 1e-3
                )
                neg_wh = (gt_b[:, 2:] * sc_wh).clamp(1e-3, 1.0)
                neg_box = torch.cat([neg_cxcy, neg_wh], dim=-1)

                if nbr_idx is not None and gt_xyxy is not None:
                    use_merge = torch.rand(n, device=device) < 0.5
                    if use_merge.any():
                        b1 = gt_xyxy[use_merge]
                        b2 = gt_xyxy[nbr_idx[use_merge]]
                        ux1 = torch.minimum(b1[:, 0], b2[:, 0])
                        uy1 = torch.minimum(b1[:, 1], b2[:, 1])
                        ux2 = torch.maximum(b1[:, 2], b2[:, 2])
                        uy2 = torch.maximum(b1[:, 3], b2[:, 3])
                        ucx = (0.5 * (ux1 + ux2)).clamp(1e-3, 1.0 - 1e-3)
                        ucy = (0.5 * (uy1 + uy2)).clamp(1e-3, 1.0 - 1e-3)
                        uw = (ux2 - ux1).clamp(1e-3, 1.0)
                        uh = (uy2 - uy1).clamp(1e-3, 1.0)
                        m_jit = (
                            torch.rand(int(use_merge.sum()), 2, device=device) * 2.0
                            - 1.0
                        ) * 0.1
                        neg_box[use_merge] = torch.stack(
                            [
                                (ucx + m_jit[:, 0] * uw).clamp(1e-3, 1.0 - 1e-3),
                                (ucy + m_jit[:, 1] * uh).clamp(1e-3, 1.0 - 1e-3),
                                uw,
                                uh,
                            ],
                            dim=-1,
                        )

                dn_boxes[b, neg_lo:neg_hi] = neg_box
                # A foreground label makes the negatives hard.
                dn_labels[b, neg_lo:neg_hi] = gt_l

                if dn_pose_feats is not None:
                    neg_k_noise = (
                        torch.rand(n, num_kpts, 2, device=device) * 2.0 - 1.0
                    ) * max(0.5, 2.0 * s_kpt)
                    if nbr_idx is not None:
                        mix_rel = 0.5 * (gt_rel + gt_rel[nbr_idx]) + neg_k_noise
                    else:
                        mix_rel = gt_rel + neg_k_noise
                    dn_pose_feats[b, neg_lo:neg_hi] = torch.cat(
                        [mix_rel.clamp(-2.0, 2.0).flatten(1), gt_on], dim=-1
                    )

                dn_neg_mask[b, neg_lo:neg_hi] = True
                dn_valid_mask[b, neg_lo:neg_hi] = True

            dn_pos_indices.append((torch.cat(q_list), torch.cat(t_list)))

        # Block-diagonal mask: a query attends only within its group and only to
        # valid slots (plus itself, so no row is fully masked).
        group_ids = torch.arange(pad_size, device=device) // (2 * single_pad)
        same_group = group_ids[:, None] == group_ids[None, :]  # (P, P)
        eye = torch.eye(pad_size, dtype=torch.bool, device=device)
        dn_attn_mask = (same_group[None] & dn_valid_mask[:, None, :]) | eye[None]
        dn_attn_mask = dn_attn_mask[:, None, :, :]  # (B, 1, P, P)

        dn_queries = self.dn_label_embed(dn_labels)
        if dn_pose_feats is not None:
            dn_queries = dn_queries + self.dn_pose_embed(
                dn_pose_feats.to(dn_queries.dtype)
            )

        dn_meta = {
            "pos_indices": dn_pos_indices,
            "neg_mask": dn_neg_mask,
            "valid_mask": dn_valid_mask,
            "num_groups": num_groups,
            "single_pad": single_pad,
        }
        return (
            dn_queries.to(dtype=dtype),
            dn_boxes.to(dtype=dtype),
            dn_attn_mask,
            dn_meta,
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
        targets: Optional[Sequence[Dict[str, torch.Tensor]]] = None,
    ) -> Dict:
        """Detect boxes from the backbone's tapped token maps.

        Args:
            features: The backbone taps, each ``(B, D, h, w)`` at one stride.
            targets: Training targets for the denoising queries (see
                :meth:`prepare_dn_queries`); ignored in eval or without
                ``dn_enabled``.

        Returns:
            Dict with ``pred_logits`` ``(B, G * Q, num_classes + 1)``,
            ``pred_boxes`` ``(B, G * Q, 4)`` normalized ``cxcywh``,
            ``aux_outputs`` (one such dict per earlier decoder layer) and
            ``enc_outputs`` (the selected encoder proposals), where ``G`` is
            ``group_detr`` in training and 1 in eval. With keypoints, the final
            and every ``aux_outputs`` dict also hold ``pred_keypoints``
            ``(B, G * Q, K, 2)`` (normalized ``xy``) and ``pred_keypoint_logits``
            ``(B, G * Q, K)``. In training with ``dn_enabled`` and ``targets``,
            also ``dn_outputs``: the denoising queries' ``pred_logits``,
            ``pred_boxes`` (and keypoints), ``aux_outputs`` and ``dn_meta``, or,
            when the batch has no targets, ``{"dn_meta": None, "zero": z}`` (see
            :meth:`_denoising_outputs`).

        Raises:
            ValueError: If the map has fewer tokens than ``num_queries``.
        """
        memory_map = self.projector(features)
        batch, _, h, w = memory_map.shape
        if not torch.jit.is_tracing() and h * w < self.num_queries:
            raise ValueError(
                f"The {h}x{w} token map has fewer tokens than num_queries "
                f"({self.num_queries}); use a larger input or fewer queries."
            )
        spatial_shapes = [(h, w)]
        memory = memory_map.flatten(2).transpose(1, 2)  # (B, S, D)
        proposals, invalid = token_proposals(
            spatial_shapes, memory.device, memory.dtype
        )
        enc_memory = memory.masked_fill(invalid, 0.0)

        groups = self.group_detr if self.training else 1
        enc_logits, enc_boxes, references = [], [], []
        for g in range(groups):
            logits, boxes, reference = self._proposals(
                enc_memory, proposals, invalid, g
            )
            enc_logits.append(logits)
            enc_boxes.append(boxes)
            references.append(reference)
        reference = torch.cat(references, dim=1)  # (B, G * Q, 4)

        num_total = groups * self.num_queries
        reference = refine_boxes(
            reference, self.reference_point_embed.weight[:num_total][None]
        )
        queries = self.query_feat.weight[:num_total][None].expand(batch, -1, -1)

        hidden, layer_refs = self._decode(
            queries, reference, memory, spatial_shapes, groups
        )
        logits = self.class_embed(hidden)  # (L, B, G * Q, C + 1)
        boxes = refine_boxes(layer_refs, self.bbox_embed(hidden))

        out = {
            "pred_logits": logits[-1],
            "pred_boxes": boxes[-1],
            "aux_outputs": [
                {"pred_logits": lg, "pred_boxes": bx}
                for lg, bx in zip(logits[:-1], boxes[:-1])
            ],
            "enc_outputs": {
                "pred_logits": torch.cat(enc_logits, dim=1),
                "pred_boxes": torch.cat(enc_boxes, dim=1),
            },
        }
        if self.num_keypoints > 0:
            points, vis = self.keypoint_outputs(hidden, boxes, feat_map=memory_map)
            for layer, p, v in zip(out["aux_outputs"], points[:-1], vis[:-1]):
                layer["pred_keypoints"], layer["pred_keypoint_logits"] = p, v
            out["pred_keypoints"], out["pred_keypoint_logits"] = points[-1], vis[-1]
        if getattr(_DETR_QUERY_FEATURES_LOCAL, "enabled", False) or getattr(
            self, "return_query_features", False
        ):
            out["pred_query_features"] = hidden[-1]
        if self.training and self.dn_enabled and targets is not None:
            out["dn_outputs"] = self._denoising_outputs(
                targets, memory, memory_map, spatial_shapes
            )
        return out

    def _decode(
        self,
        queries: torch.Tensor,
        reference: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: List[Tuple[int, int]],
        num_groups: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(hidden (L, B, Q, D), reference of each layer)`` of the decoder.

        Without ``iter_box_refine`` every layer's reference is ``reference``
        (returned as is, broadcast against the layer axis).
        """
        if self.iter_box_refine:
            return self.decoder(
                queries,
                reference,
                memory,
                spatial_shapes,
                num_groups,
                attn_mask=attn_mask,
                bbox_embed=self.bbox_embed,
            )
        hidden = self.decoder(
            queries, reference, memory, spatial_shapes, num_groups, attn_mask=attn_mask
        )
        return hidden, reference

    def _denoising_outputs(
        self,
        targets: Sequence[Dict[str, torch.Tensor]],
        memory: torch.Tensor,
        memory_map: torch.Tensor,
        spatial_shapes: List[Tuple[int, int]],
    ) -> Optional[Dict]:
        """Decode the denoising queries of ``targets`` (one extra decoder pass).

        A batch without targets has no denoising queries: the result is then
        ``{"dn_meta": None, "zero": z}`` with ``z`` a zero tied to the denoising
        parameters, so every parameter still gets a (zero) gradient, as DDP
        without ``find_unused_parameters`` requires.
        """
        prep = self.prepare_dn_queries(targets, memory.device, memory.dtype)
        if prep is None:
            params = [p for n, p in self.named_parameters() if n.startswith("dn_")]
            zero = memory.new_zeros(())
            for p in params:
                zero = zero + p.sum() * 0.0
            return {"dn_meta": None, "zero": zero}
        dn_queries, dn_ref, dn_attn_mask, dn_meta = prep
        dn_hidden, dn_layer_refs = self._decode(
            dn_queries, dn_ref, memory, spatial_shapes, 1, attn_mask=dn_attn_mask
        )
        dn_logits = self.class_embed(dn_hidden)
        dn_boxes = refine_boxes(dn_layer_refs, self.bbox_embed(dn_hidden))
        dn_out = {
            "pred_logits": dn_logits[-1],
            "pred_boxes": dn_boxes[-1],
            "aux_outputs": [
                {"pred_logits": lg, "pred_boxes": bx}
                for lg, bx in zip(dn_logits[:-1], dn_boxes[:-1])
            ],
            "dn_meta": dn_meta,
        }
        if self.num_keypoints > 0:
            points, vis = self.keypoint_outputs(dn_hidden, dn_boxes, memory_map)
            for layer, p, v in zip(dn_out["aux_outputs"], points[:-1], vis[:-1]):
                layer["pred_keypoints"], layer["pred_keypoint_logits"] = p, v
            dn_out["pred_keypoints"] = points[-1]
            dn_out["pred_keypoint_logits"] = vis[-1]
        return dn_out


def build_bbox_detr_head(
    detr_config, in_channels: int, num_classes: Optional[int] = None
) -> BBoxDetrHead:
    """Build a :class:`BBoxDetrHead` from a ``DetrHeadConfig`` (or its DictConfig).

    Args:
        detr_config: The ``model_config.head_configs.bbox_detr.detr`` leaf.
        in_channels: Channels of the concatenated backbone taps.
        num_classes: Overrides the class count (default: ``len(categories)``, or
            1 when categories are unset).

    Returns:
        The detector head.
    """
    from sleap_nn.config.model_config import check_unsupported_detr_keys

    check_unsupported_detr_keys(detr_config)
    if num_classes is None:
        num_classes = len(detr_config.categories or [None])
    num_keypoints = detr_num_keypoints(detr_config)

    def opt(node, key, default):
        value = _get(node, key)
        return default if value is None else value

    return BBoxDetrHead(
        in_channels=in_channels,
        num_classes=num_classes,
        hidden_dim=detr_config.hidden_dim,
        num_queries=detr_config.num_queries,
        group_detr=detr_config.group_detr,
        dec_layers=detr_config.dec_layers,
        sa_nheads=detr_config.sa_nheads,
        ca_nheads=detr_config.ca_nheads,
        dec_n_points=detr_config.dec_n_points,
        dim_feedforward=detr_config.dim_feedforward,
        dropout=detr_config.dropout,
        c2f_num_blocks=detr_config.c2f_num_blocks,
        c2f_expansion=detr_config.c2f_expansion,
        num_keypoints=num_keypoints,
        pose_lqe=bool(opt(detr_keypoints_config(detr_config), "pose_lqe", False)),
        dn_enabled=bool(opt(detr_config, "dn_enabled", False)),
        dn_num_groups=int(opt(detr_config, "dn_num_groups", 5)),
        dn_max_queries=int(opt(detr_config, "dn_max_queries", 100)),
        dn_box_noise_scale=float(opt(detr_config, "dn_box_noise_scale", 0.4)),
        dn_kpt_noise_scale=float(opt(detr_config, "dn_kpt_noise_scale", 0.25)),
        dn_label_noise_ratio=float(opt(detr_config, "dn_label_noise_ratio", 0.25)),
        dca_gate=bool(opt(detr_config, "dca_gate", False)),
        iter_box_refine=bool(opt(detr_config, "iter_box_refine", False)),
        vis_prior_prob=(
            0.05
            if num_keypoints > 0
            and float(
                opt(detr_keypoints_config(detr_config), "unmatched_vis_weight", 0.0)
            )
            > 0.0
            else None
        ),
    )


def _get(node, key: str):
    """``node.key`` of an attrs config, a ``DictConfig`` or a dict (``None`` if absent)."""
    if node is None:
        return None
    if isinstance(node, (dict, DictConfig)):
        return node.get(key, None)
    return getattr(node, key, None)


def detr_keypoints_config(detr_config):
    """The ``keypoints`` section of a ``bbox_detr`` ``detr`` leaf, or ``None``.

    Reads configs saved before the section existed (no key) as ``None``.
    """
    return _get(detr_config, "keypoints")


def detr_num_keypoints(detr_config) -> int:
    """Keypoints per query of a ``bbox_detr`` ``detr`` leaf (0: boxes only).

    Raises:
        ValueError: If the ``keypoints`` section is set but its ``part_names`` are
            not (training setup fills them in from the labels).
    """
    keypoints = detr_keypoints_config(detr_config)
    if keypoints is None:
        return 0
    names = _get(keypoints, "part_names")
    if not names:
        raise ValueError(
            "model_config.head_configs.bbox_detr.detr.keypoints.part_names is unset. "
            "Training setup fills it in from the labels' skeleton; set it to build "
            "a keypoint bbox_detr model outside of it."
        )
    return len(names)
