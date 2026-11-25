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
4. **Decoder.** Every layer attends around the same reference boxes.
5. **Heads.** One class head (``num_classes + 1`` sigmoid logits) and one box MLP
   (deltas on the reference boxes), shared by every decoder layer. Optionally
   (``num_keypoints > 0``, experimental) a keypoint MLP and a visibility head on
   the same query embeddings (:meth:`BBoxDetrHead.keypoint_outputs`).

Outputs are the dict :class:`~sleap_nn.training.detr.SetCriterion` consumes:
``pred_logits`` / ``pred_boxes`` of the last layer, ``aux_outputs`` of the earlier
layers and ``enc_outputs`` of the proposals. Boxes are normalized ``cxcywh``
relative to the model input.

Deviation from HF: there is no pixel mask. Boxes are relative to the whole input
tensor (padding included), which is what sleap-nn's data pipeline produces;
HF's mask-free path (all-valid mask) is the same computation.
"""

import copy
import itertools
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from omegaconf import DictConfig
from torch import nn

from sleap_nn.architectures.detr.decoder import (
    MLP,
    Decoder,
    GroupSelfAttention,
    refine_boxes,
)
from sleap_nn.architectures.detr.deformable_attention import (
    MultiScaleDeformableAttention,
)
from sleap_nn.architectures.detr.projector import (
    MultiScaleFPNProjector,
    ScaleProjector,
)

#: Proposal width/height (normalized) of the two-stage token proposals.
PROPOSAL_WH = 0.05
#: Proposals with any coordinate outside ``(PROPOSAL_MIN, 1 - PROPOSAL_MIN)`` are
#: invalid (never selected), as in Deformable DETR.
PROPOSAL_MIN = 0.01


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
        level_channels: Optional[Sequence[int]] = None,
        iter_box_refine: bool = False,
        vis_prior_prob: Optional[float] = None,
    ):
        """Initialize the detector.

        Args:
            in_channels: Channels of the concatenated backbone taps (single-scale).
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
            level_channels: Optional channel widths of a multi-scale pyramid
                (finest-to-coarsest). When length > 1, uses
                :class:`MultiScaleFPNProjector` + learned ``level_embed`` and
                multi-level deformable attention.
            iter_box_refine: If ``True``, enable Deformable-DETR / DINO iterative
                reference-box refinement across decoder layers.
        """
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.group_detr = group_detr
        self.iter_box_refine = bool(iter_box_refine)

        if level_channels is not None and len(level_channels) > 1:
            self.n_levels = len(level_channels)
            self.projector = MultiScaleFPNProjector(
                level_channels,
                hidden_dim,
                num_blocks=c2f_num_blocks,
                expansion=c2f_expansion,
                activation=projector_activation,
            )
            self.level_embed = nn.Parameter(torch.empty(self.n_levels, hidden_dim))
        else:
            self.n_levels = 1
            self.projector = ScaleProjector(
                in_channels,
                hidden_dim,
                num_blocks=c2f_num_blocks,
                expansion=c2f_expansion,
                activation=projector_activation,
            )
            self.level_embed = None
        self.decoder = Decoder(
            num_layers=dec_layers,
            d_model=hidden_dim,
            sa_nheads=sa_nheads,
            ca_nheads=ca_nheads,
            n_points=dec_n_points,
            n_levels=self.n_levels,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=decoder_activation,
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
            if isinstance(module, (GroupSelfAttention, MultiScaleDeformableAttention)):
                module.reset_parameters()
        if self.level_embed is not None:
            nn.init.normal_(self.level_embed)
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
        scores = logits.masked_fill(invalid, float("-inf")).max(-1).values
        topk = scores.topk(self.num_queries, dim=1).indices
        logits = logits.gather(1, topk[..., None].expand(-1, -1, logits.shape[-1]))
        topk_query = query.gather(1, topk[..., None].expand(-1, -1, query.shape[-1]))
        boxes = refine_boxes(proposals[topk], self.enc_out_bbox_embed[group](topk_query))
        return logits, boxes, boxes.detach()

    def keypoint_outputs(
        self, hidden: torch.Tensor, boxes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keypoints and visibility logits of every query (experimental branch).

        Each query's ``K`` points are offsets from its predicted box center in
        units of the box's width and height, ``xy = c + d * wh`` (box-relative
        keypoints as in ED-Pose, Yang et al. 2023). The box is detached here, so the
        keypoint loss trains the query embedding and the keypoint MLP, not the box.

        Args:
            hidden: ``(..., Q, D)`` query embeddings.
            boxes: ``(..., Q, 4)`` the queries' normalized ``cxcywh`` boxes.

        Returns:
            ``(points (..., Q, K, 2), logits (..., Q, K))``: normalized ``xy``
            relative to the model input and visibility logits.
        """
        offsets = self.keypoint_embed(hidden)
        offsets = offsets.reshape(*offsets.shape[:-1], self.num_keypoints, 2)
        box = boxes.detach()[..., None, :]
        points = box[..., :2] + offsets * box[..., 2:]
        return points, self.keypoint_visibility_embed(hidden)

    def forward(self, features: Sequence[torch.Tensor]) -> Dict:
        """Detect boxes from the backbone's tapped token maps.

        Args:
            features: The backbone taps, each ``(B, D, h, w)`` at one stride.

        Returns:
            Dict with ``pred_logits`` ``(B, G * Q, num_classes + 1)``,
            ``pred_boxes`` ``(B, G * Q, 4)`` normalized ``cxcywh``,
            ``aux_outputs`` (one such dict per earlier decoder layer) and
            ``enc_outputs`` (the selected encoder proposals), where ``G`` is
            ``group_detr`` in training and 1 in eval. With keypoints, the final
            and every ``aux_outputs`` dict also hold ``pred_keypoints``
            ``(B, G * Q, K, 2)`` (normalized ``xy``) and ``pred_keypoint_logits``
            ``(B, G * Q, K)``.

        Raises:
            ValueError: If the map has fewer tokens than ``num_queries``.
        """
        if self.n_levels == 1:
            memory = self.projector(features)
            batch, _, h, w = memory.shape
            if not torch.jit.is_tracing() and h * w < self.num_queries:
                raise ValueError(
                    f"The {h}x{w} token map has fewer tokens than num_queries "
                    f"({self.num_queries}); use a larger input or fewer queries."
                )
            spatial_shapes = [(h, w)]
            memory = memory.flatten(2).transpose(1, 2)  # (B, S, D)
        else:
            maps = self.projector(features)
            batch = maps[0].shape[0]
            spatial_shapes = [(m.shape[2], m.shape[3]) for m in maps]
            total_tokens = sum(h * w for h, w in spatial_shapes)
            if not torch.jit.is_tracing() and total_tokens < self.num_queries:
                raise ValueError(
                    f"The multi-scale maps {spatial_shapes} have fewer tokens "
                    f"({total_tokens}) than num_queries ({self.num_queries}); "
                    "use a larger input or fewer queries."
                )
            memory = torch.cat(
                [
                    m.flatten(2).transpose(1, 2) + self.level_embed[i]
                    for i, m in enumerate(maps)
                ],
                dim=1,
            )  # (B, S, D)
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

        if self.iter_box_refine:
            hidden, layer_refs = self.decoder(
                queries,
                reference,
                memory,
                spatial_shapes,
                groups,
                bbox_embed=self.bbox_embed,
            )
            logits = self.class_embed(hidden)  # (L, B, G * Q, C + 1)
            boxes = refine_boxes(layer_refs, self.bbox_embed(hidden))
        else:
            hidden = self.decoder(queries, reference, memory, spatial_shapes, groups)
            logits = self.class_embed(hidden)  # (L, B, G * Q, C + 1)
            boxes = refine_boxes(reference, self.bbox_embed(hidden))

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
            points, vis = self.keypoint_outputs(hidden, boxes)
            for layer, p, v in zip(out["aux_outputs"], points[:-1], vis[:-1]):
                layer["pred_keypoints"], layer["pred_keypoint_logits"] = p, v
            out["pred_keypoints"], out["pred_keypoint_logits"] = points[-1], vis[-1]
        return out


def build_bbox_detr_head(
    detr_config,
    in_channels: int,
    num_classes: Optional[int] = None,
    level_channels: Optional[Sequence[int]] = None,
) -> BBoxDetrHead:
    """Build a :class:`BBoxDetrHead` from a ``DetrHeadConfig`` (or its DictConfig).

    Args:
        detr_config: The ``model_config.head_configs.bbox_detr.detr`` leaf.
        in_channels: Channels of the concatenated backbone taps.
        num_classes: Overrides the class count (default: ``len(categories)``, or
            1 when categories are unset).
        level_channels: Optional multi-scale pyramid channel widths.

    Returns:
        The detector head.
    """
    if num_classes is None:
        num_classes = len(detr_config.categories or [None])
    num_keypoints = detr_num_keypoints(detr_config)
    iter_box_refine = bool(_get(detr_config, "iter_box_refine") or False)
    kpt_cfg = detr_keypoints_config(detr_config)
    unmatched_vis_w = float(_get(kpt_cfg, "unmatched_vis_weight") or 0.0)
    vis_prior_prob = 0.05 if (num_keypoints > 0 and unmatched_vis_w > 0.0) else None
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
        level_channels=level_channels,
        iter_box_refine=iter_box_refine,
        vis_prior_prob=vis_prior_prob,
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
