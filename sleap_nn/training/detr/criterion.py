"""RF-DETR set criterion: IoU-aware BCE, L1 and GIoU over matched queries.

Port of ``rfdetr``'s ``SetCriterion`` (``models/criterion.py`` @ d7d7e4c) restricted
to box detection with ``ia_bce_loss=True``, the RF-DETR default. The final decoder
layer, every ``aux_outputs`` layer (loss keys suffixed ``_<i>``) and the two-stage
``enc_outputs`` (suffixed ``_enc``) are each matched separately and get the same
losses, normalized by one shared ``num_boxes``.

Loss terms live in a small registry (:data:`LOSS_TERMS`). A term is a function
``(criterion, outputs, targets, indices, num_boxes) -> {key: tensor}`` registered
with :func:`register_loss_term`; :class:`SetCriterion` runs the terms named in its
``losses`` on every matched layer. Keys listed in ``weight_dict`` count toward the
total loss; any other key (``cardinality_error``) is for logging only.

Experimental options, all off by default (see ``DetrHeadConfig`` /
``DetrKeypointsConfig``): keypoint-aware class targets (KSVF, keypoint
centerness), a keypoint matching cost, small-box weighting and an NWD box loss,
a repulsion loss between queries matched to different targets, and the losses of
the training-only denoising queries (``dn_outputs``, ``loss_dn_*``).
"""

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sleap_nn.training.detr.box_ops import (
    box_cxcywh_to_xyxy,
    elementwise_box_iou,
    elementwise_generalized_box_iou,
)
from sleap_nn.training.detr.matcher import HungarianMatcher, MatchIndices

LossTerm = Callable[
    ["SetCriterion", Dict, List[Dict[str, torch.Tensor]], MatchIndices, torch.Tensor],
    Dict[str, torch.Tensor],
]

#: Registered loss terms by name. See :func:`register_loss_term`.
LOSS_TERMS: Dict[str, LossTerm] = {}

#: Loss weights of the RF-DETR detection recipe (``cls_loss_coef``,
#: ``bbox_loss_coef``, ``giou_loss_coef``).
DEFAULT_WEIGHT_DICT = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}

# A layer suffix: `_enc` for the encoder proposals, `_<i>` for decoder layer i.
_LAYER_SUFFIX = re.compile(r"_(enc|\d+)$")


def register_loss_term(name: str) -> Callable[[LossTerm], LossTerm]:
    """Register a loss term under ``name`` for use in ``SetCriterion(losses=...)``.

    Args:
        name: Name the term is requested by.

    Returns:
        A decorator that registers the term and returns it unchanged.

    Raises:
        ValueError: If ``name`` is already registered.
    """

    def decorator(fn: LossTerm) -> LossTerm:
        if name in LOSS_TERMS:
            raise ValueError(f"DETR loss term '{name}' is already registered.")
        LOSS_TERMS[name] = fn
        return fn

    return decorator


def _matched_query_index(indices: MatchIndices) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch and query index of every match, to index ``(B, Q, ...)`` outputs."""
    batch_idx = torch.cat(
        [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
    )
    query_idx = torch.cat([src for src, _ in indices])
    return batch_idx, query_idx


def _matched_targets(
    targets: List[Dict[str, torch.Tensor]], indices: MatchIndices, key: str
) -> torch.Tensor:
    """Target ``key`` values in match order."""
    return torch.cat([t[key][tgt] for t, (_, tgt) in zip(targets, indices)])


def _indices_to(
    all_indices: List[MatchIndices], device: torch.device
) -> List[MatchIndices]:
    """Every layer's match indices on ``device``, in one host-to-device copy.

    The loss terms index device tensors with them; CPU indices would cost one small
    transfer per indexing op.
    """
    flat = [x for layer in all_indices for pair in layer for x in pair]
    if device.type == "cpu" or not flat:
        return all_indices
    host = torch.cat(flat)
    if device.type == "cuda":
        host = host.pin_memory()
    parts = iter(host.to(device, non_blocking=True).split([x.numel() for x in flat]))
    return [[(next(parts), next(parts)) for _ in layer] for layer in all_indices]


def _queries_in_ignore_boxes(
    pred_boxes: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    min_cover: float,
) -> Optional[torch.Tensor]:
    """``(B, Q)``: queries whose predicted box lies mostly inside an ignore box.

    A query's box lies inside an ignore box (``targets[i]["ignore_boxes"]``,
    normalized ``cxcywh``) when their intersection is at least ``min_cover`` of
    the query box's area. ``None`` when no target has an ignore box.
    """
    if not any(len(t.get("ignore_boxes", ())) for t in targets):
        return None
    pred = box_cxcywh_to_xyxy(pred_boxes.detach().float())
    covered = torch.zeros(pred.shape[:2], dtype=torch.bool, device=pred.device)
    for i, t in enumerate(targets):
        ign = t.get("ignore_boxes")
        if ign is None or not len(ign):
            continue
        ign = box_cxcywh_to_xyxy(ign.to(device=pred.device, dtype=pred.dtype))
        lt = torch.maximum(pred[i, :, None, :2], ign[None, :, :2])
        rb = torch.minimum(pred[i, :, None, 2:], ign[None, :, 2:])
        inter = (rb - lt).clamp(min=0).prod(-1)  # (Q, M)
        area = (pred[i, :, 2:] - pred[i, :, :2]).clamp(min=0).prod(-1)
        share = inter.max(-1).values / area.clamp(min=1e-12)
        covered[i] = share >= min_cover
    return covered


def _compute_matched_oks(
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    idx: Tuple[torch.Tensor, torch.Tensor],
    target_boxes: torch.Tensor,
    oks_sigma: float = 0.10,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """OKS of every matched query's keypoints, and whether its target has any.

    OKS with one ``oks_sigma`` for every point, scaled by the target box area
    (normalized units, sides at least :data:`KEYPOINT_MIN_BOX_SIZE`), averaged
    over the target's labelled, visible points.

    Returns:
        ``(oks (M,), has_kpt (M,) bool)``, or ``(None, None)`` without keypoint
        outputs, keypoint targets or matches.
    """
    if (
        "pred_keypoints" not in outputs
        or not targets
        or "keypoints" not in targets[0]
        or len(idx[0]) == 0
    ):
        return None, None
    pred_kpts = outputs["pred_keypoints"][idx].detach().float()  # (M, K, 2)
    tgt_kpts = torch.nan_to_num(_matched_targets(targets, indices, "keypoints"))
    tgt_kpts = tgt_kpts.to(pred_kpts)
    weights = _matched_targets(targets, indices, "keypoint_weights").to(pred_kpts)
    visible = _matched_targets(targets, indices, "keypoint_visible").to(pred_kpts)
    on = ((weights * visible) > 0).float()  # (M, K)
    has_kpt = on.sum(-1) > 0
    box_area = target_boxes[:, 2].float().clamp(
        min=KEYPOINT_MIN_BOX_SIZE
    ) * target_boxes[:, 3].float().clamp(min=KEYPOINT_MIN_BOX_SIZE)
    denom = (2.0 * (float(oks_sigma) ** 2) * box_area).clamp(min=1e-6)[:, None]
    d2 = ((pred_kpts - tgt_kpts) ** 2).sum(-1)  # (M, K)
    oks = (torch.exp(-d2 / denom) * on).sum(-1) / on.sum(-1).clamp(min=1.0)
    return oks.clamp(0.0, 1.0), has_kpt


def _compute_matched_kpt_centerness(
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    idx: Tuple[torch.Tensor, torch.Tensor],
    target_boxes: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Gaussian centerness of each matched box center w.r.t. its target's points.

    ``exp(-d^2 / 2)`` with ``d`` the distance between the predicted box center and
    the centroid of the target's labelled, visible points, per axis in units of
    half the target box size.

    Returns:
        ``(centerness (M,) in (0, 1], has_kpt (M,) bool)``, or ``(None, None)``
        without keypoint targets or matches.
    """
    if not targets or "keypoints" not in targets[0] or len(idx[0]) == 0:
        return None, None
    pred_xy = outputs["pred_boxes"][idx][:, :2].detach().float()  # (M, 2)
    tgt_kpts = torch.nan_to_num(_matched_targets(targets, indices, "keypoints"))
    tgt_kpts = tgt_kpts.to(pred_xy)  # (M, K, 2)
    weights = _matched_targets(targets, indices, "keypoint_weights").to(pred_xy)
    visible = _matched_targets(targets, indices, "keypoint_visible").to(pred_xy)
    on = ((weights * visible) > 0).float()  # (M, K)
    on_cnt = on.sum(-1)
    has_kpt = on_cnt > 0
    gt_ctr = (tgt_kpts * on[..., None]).sum(dim=1) / on_cnt.clamp(min=1.0)[:, None]
    sigma_xy = (0.5 * target_boxes[:, 2:4].detach().float()).clamp(
        min=KEYPOINT_MIN_BOX_SIZE
    )
    d2 = (((pred_xy - gt_ctr) / sigma_xy) ** 2).sum(dim=-1)
    return torch.exp(-0.5 * d2).clamp(0.0, 1.0), has_kpt


def _build_quality_target(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    idx: Tuple[torch.Tensor, torch.Tensor],
    target_boxes: torch.Tensor,
    iou: torch.Tensor,
    prob_pos: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Soft class target of the matched queries (detached).

    RF-DETR's IoU-aware target ``clamp(p^alpha * IoU^(1 - alpha), 0.01)``, unless
    ``criterion.ksvf_weight`` / ``kpt_centerness_weight`` are on (and not in the
    keypoint warmup) for an output with keypoints: then
    ``(1 - w_ks - w_ct) * IoU + w_ks * OKS + w_ct * centerness`` per query, with
    the weights of queries whose target has no labelled point set to 0 and the
    two weights scaled down to sum to at most 0.9, clamped to ``[0.01, 1]``.
    """
    ksvf_w = float(criterion.ksvf_weight or 0.0)
    ctr_w = float(criterion.kpt_centerness_weight or 0.0)
    warmup = bool(criterion.kpt_warmup_active)
    ksvf_active = ksvf_w > 0.0 and not warmup and "pred_keypoints" in outputs
    ctr_active = ctr_w > 0.0 and not warmup and "pred_keypoints" in outputs

    if not (ksvf_active or ctr_active):
        alpha = criterion.focal_alpha
        t = prob_pos.pow(alpha) * iou.detach().pow(1 - alpha)
        return t.clamp(min=0.01).detach().to(dtype)

    iou_f = iou.detach().float()
    w_ks = ksvf_w if ksvf_active else 0.0
    w_ct = ctr_w if ctr_active else 0.0
    if w_ks + w_ct > 0.90:
        scale = 0.90 / (w_ks + w_ct)
        w_ks *= scale
        w_ct *= scale

    oks, has_oks = (None, None)
    if w_ks > 0.0:
        oks, has_oks = _compute_matched_oks(
            outputs,
            targets,
            indices,
            idx,
            target_boxes,
            oks_sigma=float(criterion.ksvf_oks_sigma),
        )
    ctr, has_ctr = (None, None)
    if w_ct > 0.0:
        ctr, has_ctr = _compute_matched_kpt_centerness(
            outputs, targets, indices, idx, target_boxes
        )

    zeros = torch.zeros_like(iou_f)
    eff_w_ks = (
        torch.where(has_oks, torch.full_like(iou_f, w_ks), zeros)
        if oks is not None
        else zeros
    )
    eff_w_ct = (
        torch.where(has_ctr, torch.full_like(iou_f, w_ct), zeros)
        if ctr is not None
        else zeros
    )
    q_inst = (1.0 - eff_w_ks - eff_w_ct).clamp(min=0.0) * iou_f
    if oks is not None:
        q_inst = q_inst + eff_w_ks * oks
    if ctr is not None:
        q_inst = q_inst + eff_w_ct * ctr
    return q_inst.clamp(min=0.01, max=1.0).detach().to(dtype)


@register_loss_term("labels")
def loss_labels(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    num_boxes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """IoU-aware BCE classification loss (``loss_ce``).

    At each matched (query, target class) the soft target is
    ``t = clamp(p^alpha * IoU^(1 - alpha), 0.01)`` (detached), with positive weight
    ``t`` and negative weight ``1 - t``. Every other (query, class) entry has
    positive weight 0 and negative weight ``p^gamma``. The weighted BCE is summed
    over queries and classes and divided by ``num_boxes``.

    Ignore boxes (experimental; ``ignore_boxes`` in a target, from
    ``data_config.ignore_box_category``): a query that matches no target and whose
    predicted box lies inside an ignore box by at least ``criterion.
    ignore_min_cover`` of its own area gets negative weight 0 for every class,
    so it is neither pushed towards background nor towards an object.

    With ``ksvf_weight`` / ``kpt_centerness_weight`` (experimental), the soft
    target of matched queries also reflects their keypoints (see
    :func:`_build_quality_target`).
    """
    logits = outputs["pred_logits"]
    idx = _matched_query_index(indices)
    target_classes = _matched_targets(targets, indices, "labels").to(logits.device)
    target_boxes = _matched_targets(targets, indices, "boxes").to(logits.device)
    pred_boxes = outputs["pred_boxes"][idx]

    iou, _ = elementwise_box_iou(
        box_cxcywh_to_xyxy(pred_boxes.detach()), box_cxcywh_to_xyxy(target_boxes)
    )
    prob = logits.sigmoid()
    pos_weights = torch.zeros_like(logits)
    neg_weights = prob**criterion.focal_gamma

    pos_index = idx + (target_classes,)
    t = _build_quality_target(
        criterion,
        outputs,
        targets,
        indices,
        idx,
        target_boxes,
        iou,
        prob[pos_index],
        logits.dtype,
    )
    pos_weights[pos_index] = t
    neg_weights[pos_index] = 1 - t
    ignored = _queries_in_ignore_boxes(
        outputs["pred_boxes"], targets, getattr(criterion, "ignore_min_cover", 0.5)
    )
    if ignored is not None:
        ignored[idx] = False  # matched queries keep their terms
        neg_weights = neg_weights * (~ignored)[..., None].to(neg_weights.dtype)

    # -pos * log(p) - neg * log(1 - p), with log(1 - p) = logsigmoid(x) - x.
    loss = neg_weights * logits - F.logsigmoid(logits) * (pos_weights + neg_weights)
    return {"loss_ce": loss.sum() / num_boxes}


@register_loss_term("boxes")
def loss_boxes(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    num_boxes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """L1 (``loss_bbox``) and GIoU (``loss_giou``) losses on matched boxes.

    Both are summed over matches and divided by ``num_boxes``. L1 is on normalized
    ``cxcywh``; GIoU on the corresponding ``xyxy`` boxes.

    Experimental: with ``criterion.ugs_box_weight_max > 1``, each match's L1 and
    GIoU (and NWD) are multiplied by ``clip((0.01 / area) ** 0.25, 1,
    ugs_box_weight_max)`` (target area in normalized units), upweighting small
    boxes. With ``criterion.nwd_loss_coef > 0``, also ``loss_nwd``:
    ``1 - exp(-W2 / nwd_constant)``, ``W2`` the Wasserstein distance between the
    boxes as 2-D Gaussians (``sqrt(dcx^2 + dcy^2 + (dw^2 + dh^2) / 4)``).
    """
    pred_boxes = outputs["pred_boxes"][_matched_query_index(indices)]
    target_boxes = _matched_targets(targets, indices, "boxes").to(pred_boxes)
    loss_bbox = F.l1_loss(pred_boxes, target_boxes, reduction="none")
    loss_giou = 1 - elementwise_generalized_box_iou(
        box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(target_boxes)
    )
    ugs_max = float(criterion.ugs_box_weight_max or 1.0)
    w_ugs = None
    if ugs_max > 1.0 and len(target_boxes) > 0:
        area = (
            target_boxes[:, 2].detach().float() * target_boxes[:, 3].detach().float()
        ).clamp(min=1e-4)
        w_ugs = (0.01 / area).pow(0.25).clamp(min=1.0, max=ugs_max)
        loss_bbox = loss_bbox.sum(dim=-1) * w_ugs.to(loss_bbox.dtype)
        loss_giou = loss_giou * w_ugs.to(loss_giou.dtype)
    out = {
        "loss_bbox": loss_bbox.sum() / num_boxes,
        "loss_giou": loss_giou.sum() / num_boxes,
    }
    if float(criterion.nwd_loss_coef or 0.0) > 0.0:
        if len(pred_boxes) > 0:
            pb = pred_boxes.float()
            tb = target_boxes.detach().float()
            w2 = torch.sqrt(
                (pb[:, 0] - tb[:, 0]).pow(2)
                + (pb[:, 1] - tb[:, 1]).pow(2)
                + 0.25 * (pb[:, 2] - tb[:, 2]).pow(2)
                + 0.25 * (pb[:, 3] - tb[:, 3]).pow(2)
                + 1e-8
            )
            constant = max(float(criterion.nwd_constant or 0.035), 1e-4)
            loss_nwd = 1.0 - torch.exp(-w2 / constant)
            if w_ugs is not None:
                loss_nwd = loss_nwd * w_ugs
            out["loss_nwd"] = loss_nwd.sum() / num_boxes
        else:
            out["loss_nwd"] = pred_boxes.sum() * 0.0
    return out


@register_loss_term("repulsion")
def loss_repulsion(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    num_boxes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Repulsion between queries matched to different targets (``loss_repulsion``).

    Experimental (``repulsion_loss_coef``). For every pair of queries in the same
    image and the same Group-DETR query group matched to two distinct targets
    ``i`` and ``j``:

    * center term: ``(relu(tau - d_pred) / tau)^2`` with ``d_pred`` the distance
      between the predicted centers and ``tau = min(r_i + r_j, 0.9 * d_gt)``,
      ``r = repulsion_margin_scale / 2`` x the target box's shorter side and
      ``d_gt`` the targets' center distance;
    * overlap term: ``relu(IoU_pred - max(IoU_gt + 0.1, 0.5))^2``.

    Both vanish for well-separated predictions; together they keep two queries
    from collapsing onto one of two touching targets. Summed over pairs and
    divided by ``num_boxes``. Not applied to the encoder proposals.
    """
    pred_boxes_all = outputs["pred_boxes"]
    device = pred_boxes_all.device
    q_total = int(pred_boxes_all.shape[1])
    groups = criterion.group_detr if criterion.training else 1
    group_size = max(q_total // max(groups, 1), 1)
    margin_scale = float(criterion.repulsion_margin_scale or 0.55)

    # Pairs are collected on the CPU from the (small) match indices, then scored
    # in one vectorized pass.
    b_list: List[int] = []
    qi_list: List[int] = []
    qj_list: List[int] = []
    gb_i_chunks: List[torch.Tensor] = []
    gb_j_chunks: List[torch.Tensor] = []
    for b, (src_idx, tgt_idx) in enumerate(indices):
        if len(src_idx) < 2 or len(targets[b]["boxes"]) < 2:
            continue
        tb = targets[b]["boxes"]
        by_group: Dict[int, List[Tuple[int, int]]] = {}
        for q, t in zip(src_idx.detach().cpu().tolist(), tgt_idx.cpu().tolist()):
            # Copies of a target in different groups never repel each other.
            by_group.setdefault(q // group_size, []).append((q, t))
        ti_b: List[int] = []
        tj_b: List[int] = []
        for pairs in by_group.values():
            for a in range(len(pairs) - 1):
                qa, ta = pairs[a]
                for c in range(a + 1, len(pairs)):
                    qb, tc = pairs[c]
                    b_list.append(b)
                    qi_list.append(qa)
                    qj_list.append(qb)
                    ti_b.append(ta)
                    tj_b.append(tc)
        if ti_b:
            gb_i_chunks.append(tb[ti_b])
            gb_j_chunks.append(tb[tj_b])

    if not b_list:
        return {"loss_repulsion": pred_boxes_all.sum() * 0.0}

    b_t = torch.tensor(b_list, dtype=torch.long, device=device)
    qi_t = torch.tensor(qi_list, dtype=torch.long, device=device)
    qj_t = torch.tensor(qj_list, dtype=torch.long, device=device)
    pb_i = pred_boxes_all[b_t, qi_t].float()  # (P, 4)
    pb_j = pred_boxes_all[b_t, qj_t].float()
    gb_i = torch.cat(gb_i_chunks).to(device=device, dtype=torch.float32)
    gb_j = torch.cat(gb_j_chunks).to(device=device, dtype=torch.float32)

    d_pred = torch.sqrt((pb_i[:, :2] - pb_j[:, :2]).pow(2).sum(dim=-1) + 1e-8)
    d_gt = torch.sqrt((gb_i[:, :2] - gb_j[:, :2]).pow(2).sum(dim=-1) + 1e-8)
    r_i = 0.5 * margin_scale * torch.minimum(gb_i[:, 2], gb_i[:, 3]).clamp(min=0.01)
    r_j = 0.5 * margin_scale * torch.minimum(gb_j[:, 2], gb_j[:, 3]).clamp(min=0.01)
    tau = torch.minimum(r_i + r_j, 0.90 * d_gt)
    distinct = (d_gt > 1e-4).float()
    pen_c = (F.relu(tau - d_pred) / tau.clamp(min=1e-4)).pow(2) * distinct

    iou_pred, _ = elementwise_box_iou(
        box_cxcywh_to_xyxy(pb_i), box_cxcywh_to_xyxy(pb_j)
    )
    iou_gt, _ = elementwise_box_iou(box_cxcywh_to_xyxy(gb_i), box_cxcywh_to_xyxy(gb_j))
    iou_allow = torch.maximum(iou_gt.detach() + 0.10, torch.full_like(iou_gt, 0.50))
    pen_iou = F.relu(iou_pred - iou_allow).pow(2) * distinct
    return {"loss_repulsion": (pen_c + pen_iou).sum() / num_boxes}


#: Smallest target box width/height (normalized) the keypoint L1 is divided by, so a
#: sliver of a box left by a crop does not blow the loss up.
KEYPOINT_MIN_BOX_SIZE = 0.01


@register_loss_term("keypoints")
def loss_keypoints(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    num_boxes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Keypoint L1 (``loss_keypoints``) and visibility BCE (``loss_keypoint_vis``).

    Experimental keypoint branch. For every matched query and node ``k`` with
    weight ``w`` (the target's ``keypoint_weights``: 0 for nodes its file or
    instance leaves unlabeled, and for boxes without a pose) and visibility ``v``
    (the point has a location in the model input):

    * L1: ``w * v * (|dx| / box_w + |dy| / box_h)``, the error of the normalized
      point divided by the target box's normalized size (at least
      :data:`KEYPOINT_MIN_BOX_SIZE`);
    * visibility: ``w * BCE(logit, v)``.
    * experimental, with ``criterion.unmatched_vis_weight > 0``
      (``loss_keypoint_vis_neg``): every unmatched query's visibility logits are
      pushed toward "not visible" by the focal-weighted ``p^gamma *
      softplus(logit)`` (``p`` the visibility probability), summed and divided by
      ``num_boxes * K``; queries inside ignore boxes are exempt.

    Each is a weighted mean: the L1 sum divided by the summed ``w * v``, the
    visibility sum by the summed ``w`` (each at least 1, so a batch with few
    labelled points is not blown up). The weights are those of this process's
    batch (not averaged over ranks), so the loss weight does not depend on how
    many boxes have no pose or how many nodes a file labels. Layers without
    keypoint outputs (the encoder proposals) get no keypoint terms.
    """
    if "pred_keypoints" not in outputs:
        return {}
    idx = _matched_query_index(indices)
    points = outputs["pred_keypoints"][idx]  # (M, K, 2)
    logits = outputs["pred_keypoint_logits"][idx]  # (M, K)
    if targets and "keypoints" in targets[0]:
        # Missing points carry no location; any finite stand-in keeps the
        # masked-out entries' gradients at 0.
        tgt = torch.nan_to_num(_matched_targets(targets, indices, "keypoints"))
        tgt = tgt.to(points)
        weights = _matched_targets(targets, indices, "keypoint_weights").to(points)
        visible = _matched_targets(targets, indices, "keypoint_visible").to(points)
    else:  # Box-only targets: nothing to supervise.
        tgt = torch.zeros_like(points)
        weights = visible = torch.zeros_like(logits)
    size = _matched_targets(targets, indices, "boxes").to(points)[:, 2:]
    size = size.clamp(min=KEYPOINT_MIN_BOX_SIZE)[:, None, :]
    on = (weights * visible) > 0
    error = ((points - tgt).abs() / size).sum(-1)
    error = torch.where(on, error, torch.zeros_like(error))
    bce = F.binary_cross_entropy_with_logits(logits, visible, reduction="none")
    on_weight = (weights * visible).sum().detach().clamp(min=1.0)
    weight = weights.sum().detach().clamp(min=1.0)
    out = {
        "loss_keypoints": (weights * error).sum() / on_weight,
        "loss_keypoint_vis": (weights * bce).sum() / weight,
    }
    if float(criterion.unmatched_vis_weight or 0.0) > 0.0:
        # Unmatched queries (outside ignore boxes) toward "not visible", focal
        # weighted (p^gamma), normalized like loss_ce by num_boxes * K.
        all_logits = outputs["pred_keypoint_logits"]  # (B, Q, K)
        unmatched = torch.ones(
            all_logits.shape[:2], dtype=torch.bool, device=all_logits.device
        )
        unmatched[idx] = False
        ignored = _queries_in_ignore_boxes(
            outputs["pred_boxes"], targets, criterion.ignore_min_cover
        )
        if ignored is not None:
            unmatched = unmatched & (~ignored)
        neg_w = (all_logits.sigmoid() ** criterion.focal_gamma) * unmatched[
            ..., None
        ].to(all_logits.dtype)
        k_dim = max(int(all_logits.shape[-1]), 1)
        out["loss_keypoint_vis_neg"] = (neg_w * F.softplus(all_logits)).sum() / (
            num_boxes * k_dim
        )
    return out


@register_loss_term("cardinality")
@torch.no_grad()
def loss_cardinality(
    criterion: "SetCriterion",
    outputs: Dict,
    targets: List[Dict[str, torch.Tensor]],
    indices: MatchIndices,
    num_boxes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Cardinality error (``cardinality_error``), for logging only.

    Mean absolute difference between the number of queries whose top class
    probability is above 0.5 and the number of targets, per image. Carries no
    gradient.
    """
    logits = outputs["pred_logits"]
    num_targets = torch.as_tensor(
        [len(t["labels"]) for t in targets], device=logits.device
    )
    num_pred = (logits.sigmoid().max(-1).values > 0.5).sum(1)
    return {"cardinality_error": F.l1_loss(num_pred.float(), num_targets.float())}


class SetCriterion(nn.Module):
    """Set-prediction loss for DETR-style detectors (RF-DETR recipe).

    Attributes:
        num_classes: Number of object classes. ``pred_logits`` has
            ``num_classes + 1`` sigmoid logits per query; target labels are in
            ``[0, num_classes)``, so the last logit is never a positive.
        matcher: The Hungarian matcher.
        weight_dict: Weight of each loss key, without layer suffix. Keys not listed
            are logged but excluded from :meth:`total_loss`.
        losses: Names of the registered loss terms to compute.
        focal_alpha: Alpha of the IA-BCE soft target.
        focal_gamma: Gamma of the IA-BCE negative weight ``p^gamma``.
        group_detr: Number of query groups used in training. Evaluation (with
            ``self.training == False``) matches a single group.
        ignore_min_cover: Experimental. Share of an unmatched query's predicted
            box that must lie inside an ignore box (``ignore_boxes`` in its
            target) for the query to get no background loss (see
            :func:`loss_labels`). Only read when targets carry ignore boxes.
        ksvf_weight, ksvf_oks_sigma, kpt_centerness_weight: Experimental
            keypoint-aware class targets (see :func:`_build_quality_target`).
        kpt_warmup_active: While ``True``, the keypoint-aware class targets are
            off (set per epoch by the LightningModule).
        ugs_box_weight_max, nwd_loss_coef, nwd_constant: Experimental small-box
            weighting and NWD loss (see :func:`loss_boxes`).
        repulsion_margin_scale: Radius scale of :func:`loss_repulsion`.
        unmatched_vis_weight: Experimental "not visible" loss on unmatched
            queries' keypoints (see :func:`loss_keypoints`).
    """

    ignore_min_cover: float = 0.5
    ksvf_weight: float = 0.0
    ksvf_oks_sigma: float = 0.10
    kpt_centerness_weight: float = 0.0
    kpt_warmup_active: bool = False
    ugs_box_weight_max: float = 1.0
    nwd_loss_coef: float = 0.0
    nwd_constant: float = 0.035
    repulsion_margin_scale: float = 0.55
    unmatched_vis_weight: float = 0.0

    def __init__(
        self,
        num_classes: int,
        matcher: Optional[HungarianMatcher] = None,
        weight_dict: Optional[Dict[str, float]] = None,
        losses: Sequence[str] = ("labels", "boxes", "cardinality"),
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        group_detr: int = 1,
    ):
        """Initialize the criterion.

        Args:
            num_classes: Number of object classes (logits are ``num_classes + 1``).
            matcher: The Hungarian matcher. Defaults to ``HungarianMatcher()``
                (costs 2 / 5 / 2).
            weight_dict: Loss weights by key. Defaults to
                :data:`DEFAULT_WEIGHT_DICT` (``loss_ce`` 1, ``loss_bbox`` 5,
                ``loss_giou`` 2).
            losses: Names of registered loss terms to compute.
            focal_alpha: Alpha of the IA-BCE soft target.
            focal_gamma: Gamma of the IA-BCE negative weight.
            group_detr: Number of query groups used in training.

        Raises:
            ValueError: If a loss name is not registered.
        """
        super().__init__()
        unknown = [name for name in losses if name not in LOSS_TERMS]
        if unknown:
            raise ValueError(
                f"Unknown DETR loss term(s) {unknown}; registered: "
                f"{sorted(LOSS_TERMS)}."
            )
        self.num_classes = num_classes
        self.matcher = matcher if matcher is not None else HungarianMatcher()
        self.weight_dict = dict(
            DEFAULT_WEIGHT_DICT if weight_dict is None else weight_dict
        )
        self.losses = list(losses)
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.group_detr = group_detr

    def num_boxes(
        self,
        targets: List[Dict[str, torch.Tensor]],
        device: torch.device,
        distributed: bool = True,
    ) -> torch.Tensor:
        """Loss normalizer: mean number of target boxes per rank, times the groups.

        The batch's target count is multiplied by ``group_detr`` in training (each
        group matches every target), summed over ranks when ``torch.distributed`` is
        initialized, divided by the world size and clamped to at least 1.

        Args:
            targets: The batch's target dicts.
            device: Device of the returned tensor.
            distributed: Average over ranks when ``torch.distributed`` is
                initialized. ``False`` keeps the local count (for steps that not
                every rank runs the same number of times).

        Returns:
            A float scalar tensor (kept on device to avoid a host sync).
        """
        groups = self.group_detr if self.training else 1
        num_boxes = torch.as_tensor(
            float(sum(len(t["labels"]) for t in targets) * groups), device=device
        )
        world_size = 1
        if distributed and dist.is_available() and dist.is_initialized():
            dist.all_reduce(num_boxes)
            world_size = dist.get_world_size()
        return torch.clamp(num_boxes / world_size, min=1.0)

    def _layers(self, outputs: Dict) -> List[Tuple[str, Dict]]:
        """The matched layers as ``(key suffix, outputs)``: final, aux, encoder."""
        final = {
            k: v
            for k, v in outputs.items()
            if k not in ("aux_outputs", "enc_outputs", "dn_outputs")
        }
        layers = [("", final)]
        for i, aux in enumerate(outputs.get("aux_outputs") or []):
            layers.append((f"_{i}", aux))
        if outputs.get("enc_outputs") is not None:
            layers.append(("_enc", outputs["enc_outputs"]))
        return layers

    def forward(
        self,
        outputs: Dict,
        targets: List[Dict[str, torch.Tensor]],
        num_boxes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute every loss term on every matched layer.

        Args:
            outputs: Model outputs: ``pred_logits`` ``(B, Q, num_classes + 1)``,
                ``pred_boxes`` ``(B, Q, 4)`` normalized ``cxcywh``, and optionally
                ``aux_outputs`` (list of such dicts) and ``enc_outputs`` (one dict).
            targets: ``B`` dicts with ``labels`` ``(N_i,)`` and ``boxes``
                ``(N_i, 4)`` normalized ``cxcywh``, and optionally
                ``ignore_boxes`` ``(M_i, 4)`` (never matched or counted).
            num_boxes: The loss normalizer. ``None`` (default): :meth:`num_boxes`,
                all-reduced across ranks when ``torch.distributed`` is initialized.

        Returns:
            Loss tensors by key: ``loss_ce``, ``loss_bbox``, ``loss_giou`` and
            ``cardinality_error`` for the final layer, the same keys with ``_<i>``
            for each aux layer and with ``_enc`` for the encoder outputs. With
            denoising outputs (``dn_outputs``, training only), also ``loss_dn_*``
            for the final and each aux layer (see :meth:`_dn_losses`).

        Raises:
            ValueError: If a layer's logits are not ``num_classes + 1`` wide.
        """
        layers = self._layers(outputs)
        for suffix, layer in layers:
            width = layer["pred_logits"].shape[-1]
            if width != self.num_classes + 1:
                raise ValueError(
                    f"pred_logits{suffix} has {width} classes; expected "
                    f"num_classes + 1 = {self.num_classes + 1}."
                )
        groups = self.group_detr if self.training else 1
        if num_boxes is None:
            num_boxes = self.num_boxes(targets, outputs["pred_logits"].device)

        all_indices = _indices_to(
            self.matcher.match_layers(
                [layer for _, layer in layers], targets, group_detr=groups
            ),
            outputs["pred_logits"].device,
        )
        losses = {}
        for (suffix, layer), indices in zip(layers, all_indices):
            for name in self.losses:
                if name == "repulsion" and suffix == "_enc":
                    continue
                terms = LOSS_TERMS[name](self, layer, targets, indices, num_boxes)
                losses.update({key + suffix: value for key, value in terms.items()})
        if "dn_outputs" in outputs:
            losses.update(self._dn_losses(outputs, targets))
        return losses

    def _dn_losses(
        self, outputs: Dict, targets: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """Losses of the denoising queries (``outputs["dn_outputs"]``).

        Every decoder layer of the denoising pass gets ``loss_dn_ce`` (the class
        loss with known matches; hard negatives get only the background term),
        ``loss_dn_bbox`` / ``loss_dn_giou`` (and ``loss_dn_nwd``) on the positive
        queries and, with keypoints, ``loss_dn_keypoints`` /
        ``loss_dn_keypoint_vis``; all normalized by the number of positive
        queries. A batch without targets (no ``dn_meta``) gets the same keys at
        zero, tied to the denoising parameters through ``dn_outputs["zero"]``, so
        every step logs the same keys and every parameter gets a gradient.
        """
        dn_out = outputs["dn_outputs"]
        n_aux = len(outputs.get("aux_outputs") or [])
        if dn_out is None or dn_out.get("dn_meta") is None:
            zero = outputs["pred_logits"].sum() * 0.0
            if dn_out is not None and dn_out.get("zero") is not None:
                # Tied to the denoising parameters (no unused parameters in DDP).
                zero = zero + dn_out["zero"]
            keys = ["loss_dn_ce", "loss_dn_bbox", "loss_dn_giou"]
            if float(self.nwd_loss_coef or 0.0) > 0.0:
                keys.append("loss_dn_nwd")
            if "pred_keypoints" in outputs and "keypoints" in self.losses:
                keys += ["loss_dn_keypoints", "loss_dn_keypoint_vis"]
                if float(self.unmatched_vis_weight or 0.0) > 0.0:
                    keys.append("loss_dn_keypoint_vis_neg")
            return {
                key + suffix: zero
                for suffix in [""] + [f"_{i}" for i in range(n_aux)]
                for key in keys
            }
        dn_meta = dn_out["dn_meta"]
        n_pos = sum(len(q) for q, _ in dn_meta["pos_indices"])
        num_dn_pos = torch.as_tensor(
            float(max(n_pos, 1)), device=outputs["pred_logits"].device
        )
        dn_final = {
            k: v for k, v in dn_out.items() if k not in ("aux_outputs", "dn_meta")
        }
        dn_layers = [("", dn_final)] + [
            (f"_{i}", aux) for i, aux in enumerate(dn_out.get("aux_outputs") or [])
        ]
        losses = {}
        for suffix, layer in dn_layers:
            terms = self._dn_layer_losses(layer, targets, dn_meta, num_dn_pos)
            losses.update({key + suffix: value for key, value in terms.items()})
        return losses

    def _dn_layer_losses(
        self,
        layer: Dict,
        targets: List[Dict[str, torch.Tensor]],
        dn_meta: Dict,
        num_dn_pos: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Denoising losses of one decoder layer (see :meth:`_dn_losses`)."""
        pos_indices: MatchIndices = dn_meta["pos_indices"]
        neg_mask: torch.Tensor = dn_meta["neg_mask"]  # (B, P)
        logits = layer["pred_logits"]
        idx = _matched_query_index(pos_indices)
        has_pos = len(idx[0]) > 0

        # Class loss: soft targets on the positive slots, background on the hard
        # negatives; padded slots get neither.
        prob = logits.sigmoid()
        pos_weights = torch.zeros_like(logits)
        neg_weights = (prob**self.focal_gamma) * neg_mask[..., None].to(logits.dtype)
        if has_pos:
            target_classes = _matched_targets(targets, pos_indices, "labels").to(
                logits.device
            )
            target_boxes = _matched_targets(targets, pos_indices, "boxes").to(
                logits.device
            )
            iou, _ = elementwise_box_iou(
                box_cxcywh_to_xyxy(layer["pred_boxes"][idx].detach()),
                box_cxcywh_to_xyxy(target_boxes),
            )
            pos_index = idx + (target_classes,)
            t = _build_quality_target(
                self,
                layer,
                targets,
                pos_indices,
                idx,
                target_boxes,
                iou,
                prob[pos_index],
                logits.dtype,
            )
            # Positive slots also get the background term on the other classes.
            pos_slot_mask = torch.zeros_like(neg_mask)
            pos_slot_mask[idx] = True
            neg_weights = neg_weights + (prob**self.focal_gamma) * pos_slot_mask[
                ..., None
            ].to(logits.dtype)
            pos_weights[pos_index] = t
            neg_weights[pos_index] = 1 - t
        loss_ce = (
            neg_weights * logits - F.logsigmoid(logits) * (pos_weights + neg_weights)
        ).sum() / num_dn_pos
        out: Dict[str, torch.Tensor] = {"loss_dn_ce": loss_ce}

        has_nwd = float(self.nwd_loss_coef or 0.0) > 0.0
        if has_pos:
            box_terms = loss_boxes(self, layer, targets, pos_indices, num_dn_pos)
            out["loss_dn_bbox"] = box_terms["loss_bbox"]
            out["loss_dn_giou"] = box_terms["loss_giou"]
            if "loss_nwd" in box_terms:
                out["loss_dn_nwd"] = box_terms["loss_nwd"]
        else:
            zero = logits.sum() * 0.0
            out["loss_dn_bbox"] = zero
            out["loss_dn_giou"] = zero
            if has_nwd:
                out["loss_dn_nwd"] = zero

        if "pred_keypoints" in layer and "keypoints" in self.losses:
            if has_pos:
                kpt_terms = loss_keypoints(
                    self, layer, targets, pos_indices, num_dn_pos
                )
                out["loss_dn_keypoints"] = kpt_terms["loss_keypoints"]
                out["loss_dn_keypoint_vis"] = kpt_terms["loss_keypoint_vis"]
            else:
                zero = logits.sum() * 0.0
                out["loss_dn_keypoints"] = zero
                out["loss_dn_keypoint_vis"] = zero
            if float(self.unmatched_vis_weight or 0.0) > 0.0:
                # The hard negatives' points toward "not visible" (focal).
                all_v = layer["pred_keypoint_logits"]
                neg_vw = (all_v.sigmoid() ** self.focal_gamma) * neg_mask[..., None].to(
                    all_v.dtype
                )
                k_dim = max(int(all_v.shape[-1]), 1)
                out["loss_dn_keypoint_vis_neg"] = (neg_vw * F.softplus(all_v)).sum() / (
                    num_dn_pos * k_dim
                )
        return out

    def total_loss(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Weighted sum of the losses whose key (without layer suffix) is weighted.

        Args:
            losses: Output of :meth:`forward`.

        Returns:
            The scalar training loss.
        """
        total = None
        for key, value in losses.items():
            weight = self.weight_dict.get(_LAYER_SUFFIX.sub("", key))
            if weight is not None:
                total = weight * value if total is None else total + weight * value
        if total is None:
            raise ValueError(f"None of the losses {list(losses)} has a weight.")
        return total


def build_set_criterion(detr_config, num_classes: Optional[int] = None) -> SetCriterion:
    """Build the set criterion of a ``bbox_detr`` model from its ``detr`` config leaf.

    Args:
        detr_config: The ``model_config.head_configs.bbox_detr.detr`` leaf
            (``DetrHeadConfig`` or its DictConfig).
        num_classes: Overrides the class count (default: ``len(categories)``, or 1
            when categories are unset).

    Returns:
        A :class:`SetCriterion` with the config's matcher costs, loss weights, focal
        parameters and ``group_detr``; with the experimental ``keypoints`` section
        set, also the ``keypoints`` loss term (``loss_keypoints`` weighted by its
        ``loss_weight``, ``loss_keypoint_vis`` by its ``visibility_loss_weight``).
        The experimental options (keypoint matching cost and class targets, NWD,
        small-box weighting, repulsion, denoising losses) are set from the same
        leaf; all are off by default.
    """
    from sleap_nn.architectures.detr.model import _get, detr_keypoints_config

    def opt(node, key, default):
        value = _get(node, key)
        return default if value is None else value

    if num_classes is None:
        num_classes = len(detr_config.categories or [None])
    weight_dict = {
        "loss_ce": detr_config.cls_loss_coef,
        "loss_bbox": detr_config.bbox_loss_coef,
        "loss_giou": detr_config.giou_loss_coef,
    }
    losses = ("labels", "boxes", "cardinality")
    keypoints = detr_keypoints_config(detr_config)
    if keypoints is not None:
        losses = losses + ("keypoints",)
        weight_dict["loss_keypoints"] = float(keypoints.loss_weight)
        weight_dict["loss_keypoint_vis"] = float(keypoints.visibility_loss_weight)
    unmatched_w = float(opt(keypoints, "unmatched_vis_weight", 0.0))
    if keypoints is not None and unmatched_w > 0.0:
        weight_dict["loss_keypoint_vis_neg"] = unmatched_w

    repulsion_coef = float(opt(detr_config, "repulsion_loss_coef", 0.0))
    if repulsion_coef > 0.0:
        losses = losses + ("repulsion",)
        weight_dict["loss_repulsion"] = repulsion_coef
    nwd_coef = float(opt(detr_config, "nwd_loss_coef", 0.0))
    if nwd_coef > 0.0:
        weight_dict["loss_nwd"] = nwd_coef
    if bool(opt(detr_config, "dn_enabled", False)):
        dn_w = float(opt(detr_config, "dn_loss_weight", 1.0))
        if dn_w > 0.0:
            weight_dict["loss_dn_ce"] = dn_w * float(detr_config.cls_loss_coef)
            weight_dict["loss_dn_bbox"] = dn_w * float(detr_config.bbox_loss_coef)
            weight_dict["loss_dn_giou"] = dn_w * float(detr_config.giou_loss_coef)
            if nwd_coef > 0.0:
                weight_dict["loss_dn_nwd"] = dn_w * nwd_coef
            if keypoints is not None:
                weight_dict["loss_dn_keypoints"] = dn_w * float(keypoints.loss_weight)
                weight_dict["loss_dn_keypoint_vis"] = dn_w * float(
                    keypoints.visibility_loss_weight
                )
                if unmatched_w > 0.0:
                    weight_dict["loss_dn_keypoint_vis_neg"] = dn_w * unmatched_w

    matcher = HungarianMatcher(
        cost_class=detr_config.set_cost_class,
        cost_bbox=detr_config.set_cost_bbox,
        cost_giou=detr_config.set_cost_giou,
        focal_alpha=detr_config.focal_alpha,
        focal_gamma=detr_config.focal_gamma,
        cost_kpt=float(opt(keypoints, "set_cost_kpt", 0.0)),
    )
    criterion = SetCriterion(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        losses=losses,
        focal_alpha=detr_config.focal_alpha,
        focal_gamma=detr_config.focal_gamma,
        group_detr=detr_config.group_detr,
    )
    criterion.ksvf_weight = float(opt(keypoints, "ksvf_weight", 0.0))
    criterion.ksvf_oks_sigma = float(opt(keypoints, "ksvf_oks_sigma", 0.10))
    criterion.kpt_centerness_weight = float(
        opt(keypoints, "kpt_centerness_weight", 0.0)
    )
    criterion.ugs_box_weight_max = float(opt(detr_config, "ugs_box_weight_max", 1.0))
    criterion.nwd_loss_coef = nwd_coef
    if keypoints is not None:
        criterion.unmatched_vis_weight = unmatched_w
    criterion.nwd_constant = float(opt(detr_config, "nwd_constant", 0.035))
    criterion.repulsion_margin_scale = float(
        opt(detr_config, "repulsion_margin_scale", 0.55)
    )
    if int(opt(keypoints, "kpt_warmup_epochs", 0)) > 0:
        criterion.kpt_warmup_active = True
        criterion.matcher.kpt_matching_active = False
    return criterion
