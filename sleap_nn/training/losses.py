"""Custom loss functions."""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


def compute_ohkm_loss(
    y_gt: torch.Tensor,
    y_pr: torch.Tensor,
    hard_to_easy_ratio: float = 2.0,
    min_hard_keypoints: int = 2,
    max_hard_keypoints: Optional[int] = None,
    loss_scale: float = 5.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute the online hard keypoint mining loss (ranked on batch-summed losses).

    Used with ``online_hard_keypoint_mining.per_sample: false``; see
    :func:`compute_weighted_ohkm_loss` for the per-sample, weight-aware default.

    A keypoint (channel) is hard when its loss is at least ``hard_to_easy_ratio``
    times the loss of the easiest keypoint. Channels with exactly zero loss (e.g. a
    node with no labels in the batch) are left out when picking the easiest one:
    dividing by a zero minimum made every other channel hard, which turned OHKM
    into plain MSE over all channels.

    Args:
        y_gt: Ground-truth confidence maps ``(B, C, H, W)``.
        y_pr: Predicted confidence maps ``(B, C, H, W)``.
        hard_to_easy_ratio: Minimum hard/easy loss ratio for a hard keypoint.
        min_hard_keypoints: Minimum number of keypoints kept as hard.
        max_hard_keypoints: Maximum number of keypoints kept as hard (``None``
            for no limit).
        loss_scale: Factor applied to the hard keypoint losses.
        eps: Added to the easiest loss before taking ratios.

    Returns:
        The scalar OHKM loss.
    """
    if max_hard_keypoints is None:
        max_hard_keypoints = -1
    # Compute elementwise squared difference.
    loss = (y_pr - y_gt) ** 2

    # Store initial shape for normalization.
    batch_shape = loss.shape

    # Reduce over everything but channels axis.
    l = torch.sum(loss, dim=(0, 2, 3))

    # Compute the loss for the "easy" keypoint, ignoring zero-loss channels.
    nonzero = l > 0
    best_loss = torch.where(nonzero, l, torch.full_like(l, float("inf"))).min()
    best_loss = torch.where(nonzero.any(), best_loss, torch.zeros_like(best_loss))

    # Find the number of hard keypoints.
    is_hard_keypoint = (l / (best_loss + eps)) >= hard_to_easy_ratio
    n_hard_keypoints = torch.sum(is_hard_keypoint.to(torch.int32))

    # Work out the actual final number of keypoints to consider as hard.
    if max_hard_keypoints < 0:
        max_hard_keypoints = l.shape[0]
    else:
        max_hard_keypoints = min(
            max_hard_keypoints,
            l.shape[0],
        )
    k = min(
        max(
            n_hard_keypoints,
            min_hard_keypoints,
        ),
        max_hard_keypoints,
    )

    # Pull out the top hard values.
    k_vals, k_inds = torch.topk(l, k=k, largest=True, sorted=False)

    # Apply weights.
    k_loss = k_vals * loss_scale

    # Reduce over all channels.
    n_elements = batch_shape[0] * batch_shape[2] * batch_shape[3] * k
    k_loss = torch.sum(k_loss) / n_elements

    return k_loss


def per_node_mse(y_pr: torch.Tensor, y_gt: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-channel MSE ``(B, C)`` of ``(B, C, H, W)`` maps."""
    return ((y_pr - y_gt) ** 2).mean(dim=(2, 3))


def compute_weighted_mse_loss(
    y_pr: torch.Tensor,
    y_gt: torch.Tensor,
    node_weights: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """MSE with per-sample, per-node weights, normalized by the node-weight sum.

    ``loss = sum_bc(s_b * w_bc * mse_bc) / sum_bc(w_bc)`` where ``mse_bc`` is the
    spatial mean squared error of channel ``c`` of sample ``b``. With all weights
    equal to 1 this is exactly ``nn.MSELoss()(y_pr, y_gt)``; channels with
    ``w_bc = 0`` contribute neither loss nor gradient. ``sample_weights`` (e.g.
    the negative-frame weight) scale the numerator only, so they keep the meaning
    they have with plain MSE (``mean_b(s_b * mse_b)`` when ``w`` is all ones).

    Args:
        y_pr: Predicted maps ``(B, C, H, W)``.
        y_gt: Target maps ``(B, C, H, W)``.
        node_weights: ``(B, C)`` weights (``None``: all ones).
        sample_weights: ``(B,)`` weights (``None``: all ones).
        eps: Guards the normalizer of an all-zero-weight batch (loss 0).

    Returns:
        Scalar loss.
    """
    mse = per_node_mse(y_pr, y_gt)
    if node_weights is None:
        w = torch.ones_like(mse)
    else:
        w = node_weights.to(device=mse.device, dtype=mse.dtype).reshape(mse.shape)
    num = w * mse
    if sample_weights is not None:
        num = num * sample_weights.to(device=mse.device, dtype=mse.dtype)[:, None]
    return num.sum() / w.sum().clamp(min=eps)


def compute_weighted_ohkm_loss(
    y_gt: torch.Tensor,
    y_pr: torch.Tensor,
    node_weights: Optional[torch.Tensor] = None,
    hard_to_easy_ratio: float = 2.0,
    min_hard_keypoints: int = 2,
    max_hard_keypoints: Optional[int] = None,
    loss_scale: float = 5.0,
    eps: float = 1e-8,
    node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Online hard keypoint mining ranked per sample over weighted node losses.

    For each sample ``b`` the weighted per-node losses ``w_bc * mse_bc`` are
    ranked over the nodes with ``w_bc > 0`` only (and, with ``node_mask``, only
    over the nodes it selects). A node is hard when its loss
    is at least ``hard_to_easy_ratio`` times the sample's easiest node loss
    (``+ eps``); ``k_b = clip(n_hard, min_hard_keypoints, max_hard_keypoints)``,
    capped at the number of weighted nodes. The result is
    ``loss_scale * sum(selected losses) / sum_b(k_b)``, i.e. the mean loss of
    the selected (sample, node) pairs, scaled. For a single sample with all
    weights 1 this equals :func:`compute_ohkm_loss`.

    Args:
        y_gt: Target maps ``(B, C, H, W)``.
        y_pr: Predicted maps ``(B, C, H, W)``.
        node_weights: ``(B, C)`` weights (``None``: all ones). Unlabeled nodes
            (weight 0) are never selected.
        hard_to_easy_ratio: Hard/easy loss ratio threshold.
        min_hard_keypoints: Minimum hard nodes per sample.
        max_hard_keypoints: Maximum hard nodes per sample (``None``: all).
        loss_scale: Scale applied to the hard-node losses.
        eps: Added to the easiest loss before taking ratios.
        node_mask: ``(C,)`` bool, the nodes that may be ranked (``None``: all).
            Other nodes are never selected, never the easiest node, and do not
            count toward ``min_hard_keypoints`` / ``max_hard_keypoints``.

    Returns:
        Scalar loss (0 if no sample has a weighted node).
    """
    mse = per_node_mse(y_pr, y_gt)  # (B, C)
    B, C = mse.shape
    if node_weights is None:
        w = torch.ones_like(mse)
    else:
        w = node_weights.to(device=mse.device, dtype=mse.dtype).reshape(B, C)
    valid = w > 0
    if node_mask is not None:
        valid = valid & node_mask.to(device=valid.device, dtype=torch.bool)[None]
    l = w * mse
    n_valid = valid.sum(dim=1)  # (B,)

    inf = torch.tensor(float("inf"), device=l.device, dtype=l.dtype)
    best = torch.where(valid, l, inf).min(dim=1, keepdim=True).values  # (B, 1)
    best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
    is_hard = valid & ((l / (best.detach() + eps)) >= hard_to_easy_ratio)
    n_hard = is_hard.sum(dim=1)

    max_k = (
        C
        if max_hard_keypoints is None or max_hard_keypoints < 0
        else min(max_hard_keypoints, C)
    )
    k = n_hard.clamp(min=min_hard_keypoints).clamp(max=max_k)
    k = torch.minimum(k, n_valid)  # (B,)

    ranked, _ = torch.where(valid, l, -inf).sort(dim=1, descending=True)
    rank = torch.arange(C, device=l.device)[None]
    selected = rank < k[:, None]
    total = torch.where(selected, ranked, torch.zeros_like(ranked)).sum()
    return loss_scale * total / k.sum().clamp(min=1).to(l.dtype)


def compute_bce_dice_loss(
    y_pred: torch.Tensor,
    y_gt: torch.Tensor,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    smooth: float = 1.0,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    """Compute combined Binary Cross-Entropy and Dice loss for segmentation.

    Args:
        y_pred: Predicted logits (before sigmoid). Shape: (B, 1, H, W).
        y_gt: Ground truth binary mask. Shape: (B, 1, H, W).
        bce_weight: Weight for the BCE component.
        dice_weight: Weight for the Dice component.
        smooth: Smoothing factor for Dice loss to avoid division by zero.
        pos_weight: Optional positive-class weight for the BCE term (passed to
            ``binary_cross_entropy_with_logits``). For thin/rare foreground (e.g.
            plant roots at <1% of pixels), a value >1 up-weights the foreground so
            the head does not hedge below 0.5 on faint thin structures. ``None``
            (default) leaves BCE unweighted — byte-for-byte the previous behavior.

    Returns:
        Scalar loss tensor.
    """
    pw = (
        None
        if pos_weight is None
        else torch.as_tensor(pos_weight, dtype=y_pred.dtype, device=y_pred.device)
    )
    bce_loss = F.binary_cross_entropy_with_logits(
        y_pred, y_gt, reduction="mean", pos_weight=pw
    )

    # Dice loss (apply sigmoid to convert logits to probabilities)
    y_pred_sig = torch.sigmoid(y_pred)
    intersection = (y_pred_sig * y_gt).sum(dim=(2, 3))
    union = y_pred_sig.sum(dim=(2, 3)) + y_gt.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    dice_loss = 1.0 - dice.mean()

    return bce_weight * bce_loss + dice_weight * dice_loss


def compute_masked_smooth_l1(
    y_pred: torch.Tensor,
    y_gt: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute smooth L1 loss only on masked (foreground) pixels.

    Args:
        y_pred: Predicted offset field. Shape: (B, 2, H, W).
        y_gt: Ground truth offset field. Shape: (B, 2, H, W).
        mask: Binary mask indicating valid pixels. Shape: (B, 1, H, W).

    Returns:
        Scalar loss tensor. Returns 0 if no foreground pixels.
    """
    # Expand mask to match offset channels
    mask_expanded = mask.expand_as(y_pred)  # (B, 2, H, W)

    n_valid = mask_expanded.sum()
    if n_valid == 0:
        return torch.tensor(0.0, device=y_pred.device, requires_grad=True)

    loss = F.smooth_l1_loss(
        y_pred * mask_expanded, y_gt * mask_expanded, reduction="sum"
    )
    return loss / n_valid


def compute_centroid_focal_loss(
    y_preds: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    pos_threshold: float = 0.5,
    eps: float = 1e-4,
    reduction: str = "mean",
) -> torch.Tensor:
    """CenterNet/CornerNet-style penalty-reduced pixelwise focal loss.

    Adapted for sleap-nn's continuous (sub-pixel) Gaussian confmap targets --
    see `sleap_nn.data.confidence_maps.make_confmaps`, which evaluates the
    Gaussian at the true keypoint location on a fixed grid, so the peak
    pixel's target value is generally close to but not exactly 1.0 (unlike
    the original CenterNet formulation, which snaps the peak to an exact
    grid cell with target 1.0). Positive pixels are therefore defined as
    `y >= pos_threshold` rather than `y == 1`.

    For positive pixels: ``-(1 - y_preds)^alpha * log(y_preds)``.
    For the rest: ``-(1 - y)^beta * y_preds^alpha * log(1 - y_preds)``.

    Requires `y_preds` to be a calibrated `(0, 1)` probability (e.g. from a
    head with a sigmoid output activation -- see
    `CentroidConfmapsHead.use_sigmoid_activation`), not raw/unbounded
    regression output.

    Args:
        y_preds: Predicted confidence maps, expected in `(0, 1)` (values
            outside this range are clamped). Any shape.
        y: Ground-truth confidence maps (continuous Gaussian targets), same
            shape as `y_preds`.
        alpha: Focal exponent applied to both branches -- down-weights
            already-confident (easy) pixels on both the positive and
            negative side. Default 2.0 (standard CenterNet value).
        beta: Penalty-reduction exponent for negative pixels near a true
            peak (`y` close to but below `pos_threshold` counts less against
            the model). Default 4.0 (standard CenterNet value).
        pos_threshold: Minimum target value for a pixel to count as
            "positive" (near a true peak). Default 0.5 (~1.18 sigma from the
            true peak).
        eps: Clamp margin to keep `log` finite.
        reduction: ``"mean"`` (default, same convention as plain
            ``nn.MSELoss()``) or ``"none"`` to return the elementwise loss
            tensor unreduced (same shape as ``y_preds``) -- used by
            ``CentroidLightningModule._compute_loss`` to take a per-sample
            mean before applying the existing negative-frame weighting on
            top.

    Returns:
        Mean-reduced scalar loss tensor, or the elementwise loss tensor if
        ``reduction="none"``.
    """
    y_preds = torch.clamp(y_preds, eps, 1.0 - eps)
    pos_mask = (y >= pos_threshold).to(y_preds.dtype)
    neg_mask = 1.0 - pos_mask

    pos_loss = -torch.pow(1.0 - y_preds, alpha) * torch.log(y_preds) * pos_mask
    neg_loss = (
        -torch.pow(1.0 - y, beta)
        * torch.pow(y_preds, alpha)
        * torch.log(1.0 - y_preds)
        * neg_mask
    )

    elementwise = pos_loss + neg_loss
    return elementwise if reduction == "none" else elementwise.mean()


# ---------------------------------------------------------------------------
# Bounding-box detection losses (the `bbox_*` model types).
# ---------------------------------------------------------------------------
def compute_centernet_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss, normalized by the number of objects.

    Unlike :func:`compute_centroid_focal_loss` (a per-pixel mean over continuous
    sub-pixel targets), this is the reference CenterNet formulation: the target
    heatmap has exact peaks of 1 at each object's center cell
    (:class:`sleap_nn.data.bboxes.CenterNetTargetEncoder`), and the summed loss is
    divided by the number of peaks, so its scale does not depend on the image size.

    Args:
        logits: Pre-sigmoid heatmap ``(B, C, H, W)``.
        target: Target heatmap ``(B, C, H, W)`` with peaks of exactly 1.
        alpha: Focal exponent on the prediction error.
        beta: Penalty-reduction exponent around peaks.
        eps: Clamp margin to keep ``log`` finite.

    Returns:
        Scalar loss.
    """
    pred = torch.sigmoid(logits).clamp(eps, 1.0 - eps)
    pos = target.eq(1.0).to(pred.dtype)
    neg = 1.0 - pos
    pos_loss = (torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos).sum()
    neg_loss = (
        torch.log(1.0 - pred)
        * torch.pow(pred, alpha)
        * torch.pow(1.0 - target, beta)
        * neg
    ).sum()
    return -(pos_loss + neg_loss) / pos.sum().clamp(min=1.0)


def compute_masked_l1(
    y_pred: torch.Tensor, y_gt: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean L1 over the masked cells of a dense regression map (CenterNet's RegL1).

    Args:
        y_pred: Predicted map ``(B, K, H, W)``.
        y_gt: Target map ``(B, K, H, W)``.
        mask: ``(B, 1, H, W)`` with 1 at supervised cells.

    Returns:
        Scalar loss; ``0`` (with grad) when no cell is supervised.
    """
    mask = mask.expand_as(y_pred)
    loss = F.l1_loss(y_pred * mask, y_gt * mask, reduction="sum")
    return loss / (mask.sum() + 1e-4)


def compute_ssd_loss(
    pred: torch.Tensor,
    cls_target: torch.Tensor,
    box_target: torch.Tensor,
    neg_pos_ratio: float = 3.0,
    box_weight: float = 1.0,
):
    """SSD's multibox loss: hard-negative-mined softmax CE + smooth-L1 on positives.

    Background anchors are ranked by their classification loss per image and the
    hardest ``neg_pos_ratio`` per positive are kept (at least ``neg_pos_ratio`` for
    an image without objects, so negative frames still teach background). Both
    terms are summed and divided by the batch's number of positive anchors
    (Liu et al. 2016).

    Args:
        pred: ``(B, A, K + 4)`` head output: ``K`` class logits (0 = background)
            then 4 box deltas per anchor.
        cls_target: ``(B, A)`` long targets: ``0`` background, ``k + 1`` class
            ``k``, ``-1`` ignore.
        box_target: ``(B, A, 4)`` encoded box targets (read at positives).
        neg_pos_ratio: Hard negatives kept per positive.
        box_weight: Weight of the box regression term.

    Returns:
        ``(loss, cls_loss, box_loss)`` scalars.
    """
    num_logits = pred.shape[-1] - 4
    logits, deltas = pred[..., :num_logits], pred[..., num_logits:]
    pos = cls_target > 0
    neg_candidates = cls_target == 0
    ce = F.cross_entropy(
        logits.reshape(-1, num_logits).float(),
        cls_target.clamp(min=0).reshape(-1),
        reduction="none",
    ).view(cls_target.shape)

    num_pos = pos.sum(dim=1)
    num_neg = (neg_pos_ratio * num_pos.clamp(min=1)).long()
    num_neg = torch.minimum(num_neg, neg_candidates.sum(dim=1))
    neg_ce = ce.detach().masked_fill(~neg_candidates, float("-inf"))
    order = neg_ce.argsort(dim=1, descending=True)
    rank = order.argsort(dim=1)
    hard_neg = neg_candidates & (rank < num_neg[:, None])

    normalizer = num_pos.sum().clamp(min=1).to(ce.dtype)
    cls_loss = ce[pos | hard_neg].sum() / normalizer
    if pos.any():
        box_loss = (
            F.smooth_l1_loss(deltas[pos].float(), box_target[pos], reduction="sum")
            / normalizer
        )
    else:
        box_loss = deltas.sum() * 0.0
    return cls_loss + box_weight * box_loss, cls_loss, box_loss


# ---------------------------------------------------------------------------
# Contrastive losses for the `embedding` model type.
#
# The OBJECTIVE = positives x negatives x loss (SPEC §4). Sampling builds a batch;
# `build_contrastive_masks` turns each item's (video, frame, group, item_id) into a
# positive mask + a negative-eligibility mask; the loss consumes
# `(embeddings, pos_mask, neg_mask)`. So swapping supcon/infonce/triplet is purely the
# loss; swapping the sampling regime is purely the masks.
# ---------------------------------------------------------------------------
def build_contrastive_masks(
    item_id: torch.Tensor,
    video: torch.Tensor,
    frame: torch.Tensor,
    group: torch.Tensor,
    positives_scope: str = "global_id",
    negatives_sources=("same_frame", "in_batch"),
    exclude_same_track: bool = True,
    restrict_same_video: bool = False,
):
    """Build the positive + negative-eligibility masks for a contrastive batch.

    Args:
        item_id: (B,) id of the ORIGINAL crop; augmented views share an item_id.
        video: (B,) video id (for same_frame + restrict_same_video).
        frame: (B,) frame id within a video (negative = -1 if unknown).
        group: (B,) group key — identity (global_id) or (video, track) (tracklet).
        positives_scope: ``aug_view`` | ``tracklet`` | ``global_id``.
        negatives_sources: subset of ``{same_frame, in_batch}``.
        exclude_same_track: drop same-group pairs from negatives.
        restrict_same_video: restrict negatives to same-video pairs. Required for
            video-local (tracklet) ids: cross-video pairs are UNKNOWN and must never
            be used as negatives (they go in neither mask).

    Returns:
        ``(pos_mask, neg_mask)``, both bool ``(B, B)`` with a False diagonal.
    """
    B = item_id.shape[0]
    eye = torch.eye(B, device=item_id.device, dtype=torch.bool)

    same_item = item_id[:, None] == item_id[None, :]
    same_group = group[:, None] == group[None, :]
    same_video = video[:, None] == video[None, :]
    same_frame = same_video & (frame[:, None] == frame[None, :]) & (frame[:, None] >= 0)

    # Positives: augmented views always; tracklet/global_id add same_group.
    pos = same_item.clone()
    if positives_scope in ("tracklet", "global_id"):
        pos = pos | same_group
    pos = pos & ~eye

    # Negative eligibility (a KNOWN-different pair, not merely "not known-positive").
    neg = torch.zeros_like(pos)
    if "in_batch" in negatives_sources:
        neg = neg | ~eye
    if "same_frame" in negatives_sources:
        neg = neg | same_frame
    neg = neg & ~pos & ~eye
    if exclude_same_track:
        neg = neg & ~same_group
    if restrict_same_video:
        neg = neg & same_video
    return pos, neg


def _valid_anchors(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """Rows that can contribute: at least one positive AND at least one negative.

    A row with no negative has nothing to contrast its positives against: its
    InfoNCE term is exactly 0 and its SupCon term only equalizes its positives'
    similarities. Averaging those rows in diluted the loss of the rows that DO carry
    signal (under ``pk`` + ``tracklet``, where most anchors have no same-video
    negative, InfoNCE came out 16x smaller). The same rule the triplet loss applies.
    """
    return (pos.sum(1) > 0) & (neg.sum(1) > 0)


def supcon_loss(z, pos_mask, neg_mask, temperature: float = 0.1):
    """Supervised contrastive loss (Khosla et al.) over masks. `z` is L2-normalized.

    Averaged over the anchors with >= 1 positive and >= 1 negative.
    """
    B = z.shape[0]
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = (z @ z.T) / temperature
    sim = sim - sim.max(1, keepdim=True).values.detach()  # numerical stability
    denom = (pos_mask | neg_mask) & ~eye
    exp = torch.exp(sim) * denom.float()
    log_prob = sim - torch.log(exp.sum(1, keepdim=True) + 1e-12)
    pos = pos_mask & ~eye
    pos_cnt = pos.sum(1)
    valid = _valid_anchors(pos, neg_mask & ~eye)
    if not valid.any():
        return (sim * 0).sum()
    mean_log_prob_pos = (pos.float() * log_prob).sum(1) / pos_cnt.clamp(min=1)
    return -mean_log_prob_pos[valid].mean()


def infonce_loss(z, pos_mask, neg_mask, temperature: float = 0.1):
    """NT-Xent / InfoNCE: log of summed-positive over summed-contrast.

    Averaged over the anchors with >= 1 positive and >= 1 negative.
    """
    B = z.shape[0]
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = (z @ z.T) / temperature
    sim = sim - sim.max(1, keepdim=True).values.detach()
    denom = (pos_mask | neg_mask) & ~eye
    pos = pos_mask & ~eye
    exp = torch.exp(sim)
    denom_sum = (exp * denom.float()).sum(1)
    pos_sum = (exp * pos.float()).sum(1)
    valid = _valid_anchors(pos, neg_mask & ~eye)
    if not valid.any():
        return (sim * 0).sum()
    loss = -torch.log((pos_sum + 1e-12) / (denom_sum + 1e-12))
    return loss[valid].mean()


def triplet_loss(z, pos_mask, neg_mask, margin: float = 0.2):
    """Batch-hard triplet on cosine distance with a margin. `z` is L2-normalized."""
    B = z.shape[0]
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    dist = 1.0 - (z @ z.T)
    pos = pos_mask & ~eye
    neg = neg_mask & ~eye
    big = dist.max().detach() + 1.0
    hardest_pos = torch.where(pos, dist, torch.zeros_like(dist)).max(1).values
    hardest_neg = (
        torch.where(neg, dist, torch.full_like(dist, float(big))).min(1).values
    )
    valid = _valid_anchors(pos, neg)
    if not valid.any():
        return (dist * 0).sum()
    loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss[valid].mean()


_CONTRASTIVE_LOSSES = {
    "supcon": supcon_loss,
    "infonce": infonce_loss,
    "triplet": triplet_loss,
}


def get_contrastive_loss(name: str):
    """Return the contrastive loss function by name (supcon|infonce|triplet)."""
    if name not in _CONTRASTIVE_LOSSES:
        raise ValueError(
            f"Unknown contrastive loss '{name}'; choose one of "
            f"{list(_CONTRASTIVE_LOSSES)}."
        )
    return _CONTRASTIVE_LOSSES[name]


def compute_imcorr_loss(
    refined_xy: torch.Tensor,
    gt_kpts: torch.Tensor,
    node_weights: Optional[torch.Tensor],
    crop_hw: Tuple[int, int],
    beta: float = 0.015,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Masked Smooth-L1 coordinate loss for :class:`ImCorrRefinementHead`.

    Coordinates are normalized by ``max(crop_h, crop_w, 1.0)`` prior to
    Smooth-L1 regression over finite, in-crop, active keypoints. When no keypoint
    in the batch is valid, returns a zero loss connected to ``refined_xy`` so
    distributed training keeps every head parameter in the autograd graph.

    Args:
        refined_xy: ``(B, K, 2)`` refined coordinates in crop pixels.
        gt_kpts: ``(B, K, 2)`` or ``(B, 1, K, 2)`` ground-truth keypoints.
        node_weights: Optional ``(B, K)`` or ``(B, 1, K)`` per-node weights;
            keypoints with weight 0 are left out, the others weighted by it.
        crop_hw: ``(crop_h, crop_w)`` crop spatial dimensions.
        beta: Smooth-L1 transition threshold in normalized crop units.

    Returns:
        ``(loss, metrics)`` where ``metrics`` contains detached
        ``"imcorr_px_err"`` (mean Euclidean pixel error over valid keypoints).
    """
    device = refined_xy.device
    with torch.autocast(device_type=device.type, enabled=False):
        B, K, _ = refined_xy.shape
        H, W = float(crop_hw[0]), float(crop_hw[1])
        scale = max(H, W, 1.0)
        gt = gt_kpts.reshape(B, K, 2).to(device=device, dtype=torch.float32)
        nw = (
            node_weights.reshape(B, K).to(device=device, dtype=torch.float32)
            if node_weights is not None
            else torch.ones((B, K), device=device, dtype=torch.float32)
        )
        valid = (
            torch.isfinite(gt).all(dim=-1)
            & (nw > 0.0)
            & (gt[..., 0] >= 0.0)
            & (gt[..., 0] <= W - 1.0)
            & (gt[..., 1] >= 0.0)
            & (gt[..., 1] <= H - 1.0)
        )
        if not bool(valid.any()):
            z = refined_xy.float().sum() * 0.0
            return z, {"imcorr_px_err": z.detach()}
        gt_safe = torch.nan_to_num(gt, nan=0.0)
        pred_f = refined_xy.float()
        err = F.smooth_l1_loss(
            pred_f / scale, gt_safe / scale, beta=float(beta), reduction="none"
        ).sum(
            dim=-1
        )  # (B, K)
        wf = valid.float()
        # Weighted by the node weights (equal to `valid` for 0/1 weights); the
        # pixel-error metric stays an unweighted mean.
        lw = wf * nw
        loss = (err * lw).sum() / lw.sum().clamp_min(1.0)
        with torch.no_grad():
            px_err = torch.linalg.vector_norm(pred_f - gt_safe, dim=-1)
            mean_px = (px_err * wf).sum() / wf.sum().clamp_min(1.0)
        return loss, {"imcorr_px_err": mean_px}
