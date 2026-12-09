"""Per-node loss weights for training on partially labeled skeletons.

When datasets with different keypoint schemas are merged into one union skeleton,
each source labels only some of the nodes. A node the source does not annotate must
be *unlabeled* (zero loss weight), not trained as "absent" (an all-zero confmap).

Confmap datasets (single-instance, centered-instance, bottom-up) emit a
``node_weights`` sample key of shape ``(1, n_nodes)`` whenever weighting is active
(see :func:`node_weights_active`). The weight of node ``n`` is the product of:

1. the per-file mask from ``Labels.provenance["labeled_nodes"]`` (a list of node
   names or indices the file annotates; all ones when the key is absent). This is
   the pre-SLP-3.0 stopgap; files written by sleap-io >= 0.10 should mark such
   nodes unlabeled per point instead.
2. per-point flags (sleap-io >= 0.10 / SLP format 3.0): ``labeled | visible``, so
   only nodes the source said nothing about (``labeled=False``, e.g. COCO ``v=0``
   or a node another dataset of a merged skeleton annotates) get weight 0. Hidden
   points without coordinates stay labeled and keep weight 1 (trained as absent),
   which is how every pre-3.0 file reads, so old projects train as before.
3. with ``unlabeled_points="ignore"``, whether the point has a location in the
   model input (finite and inside the image/crop after augmentation). Under the
   default ``"absent"`` such points keep weight 1 and are trained as absent
   (all-zero confmap), as before.

Frame-level confmaps (single-instance, bottom-up) have one channel per node for
the whole frame, so a node's frame weight is the maximum over the frame's
instances: 0 only when every instance is unlabeled there (mixed frames train the
unlabeled instances' points as absent). A bottom-up PAF edge's weight is the
product of its endpoints' weights (``sleap_nn.data.edge_maps.generate_edge_weights``).

Negative frames keep weight 1 on every node. Flip augmentation swaps the weights
with the symmetric node channels on the same random draw.

``supervise_occluded`` decides what happens to *labeled but occluded* points that
carry estimated coordinates (``labeled & ~visible`` with finite xy, COCO ``v=1``):
``True`` (the default) trains them as Gaussians at the estimated location
(``sleap_nn.data.providers.instance_points``), ``False`` gives them zero weight.
Crops and centroids use them either way (``providers.located_points``).

The losses that consume the weights live in :mod:`sleap_nn.training.losses`
(:func:`~sleap_nn.training.losses.compute_weighted_mse_loss`,
:func:`~sleap_nn.training.losses.compute_weighted_ohkm_loss`).

Node groups (``data_config.node_group_weights``, off by default): in a skeleton
merged from several datasets, the nodes are grouped by name prefix
(:func:`resolve_node_groups`, e.g. ``"shared/"`` and a catch-all ``"*"``) and the
weights above are rescaled per group at loss time, after every masking, flip and
channel permutation: a constant factor per group (:func:`fixed_group_node_weights`)
or, per sample, a split of the sample's total weight between the groups it labels
(:func:`balanced_group_node_weights`). :class:`NodeGroupWeighting` bundles both for
one model's nodes.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sleap_io as sio
import torch
from loguru import logger

LABELED_NODES_KEY = "labeled_nodes"

UNLABELED_POINTS_MODES = ("absent", "ignore")


def get_labeled_nodes_weights(
    labels: sio.Labels, node_names: Optional[Sequence[str]] = None
) -> np.ndarray:
    """Return the per-file ``(n_nodes,)`` node mask from ``provenance``.

    Args:
        labels: Labels whose ``provenance["labeled_nodes"]`` lists the node names
            (or integer indices) the file annotates.
        node_names: Node order of the model. Defaults to the first skeleton's.

    Returns:
        ``float32`` array of ones (labeled) and zeros (unlabeled). All ones when
        the key is absent, so files without it train exactly as before.
    """
    if node_names is None:
        node_names = labels.skeletons[0].node_names if labels.skeletons else []
    node_names = list(node_names)
    weights = np.ones(len(node_names), dtype=np.float32)
    labeled_nodes = (labels.provenance or {}).get(LABELED_NODES_KEY, None)
    if labeled_nodes is None:
        return weights

    weights[:] = 0.0
    unknown = []
    for node in labeled_nodes:
        if isinstance(node, (int, np.integer)) and not isinstance(node, bool):
            if 0 <= int(node) < len(node_names):
                weights[int(node)] = 1.0
            else:
                unknown.append(node)
        elif node in node_names:
            weights[node_names.index(node)] = 1.0
        else:
            unknown.append(node)
    if unknown:
        logger.warning(
            f"provenance['{LABELED_NODES_KEY}'] lists {len(unknown)} node(s) not in "
            f"the skeleton (ignored): {unknown[:5]}"
        )
    if weights.sum() == 0:
        logger.warning(
            f"provenance['{LABELED_NODES_KEY}'] matches no skeleton node; every node "
            "of this file gets zero loss weight. If the nodes were renamed, rename "
            f"the entries of provenance['{LABELED_NODES_KEY}'] the same way."
        )
    return weights


def warn_nodes_never_located(
    labels_list: Sequence[Optional[sio.Labels]], min_instances: int = 5
) -> List[Tuple[int, List[str]]]:
    """Warn about nodes that every instance of a file marks labeled but none locates.

    Such a node is trained as absent (an all-zero confidence map) in every sample of
    that file. That is right for a node the source annotated and never saw, but it is
    also what a node the source never annotated looks like when it was added without
    being marked unlabeled: sleap-io's default readings (``replace_skeleton`` and
    merges with ``unmapped="absent"``, COCO's legacy visibility reading) add nodes as
    hidden points that count as labeled. Files whose ``labeled_nodes`` leave the node
    out are not reported (it gets no loss there).

    Args:
        labels_list: The training labels files.
        min_instances: Files with fewer user instances are not checked.

    Returns:
        ``(file index, node names)`` of every file with such nodes (also logged).
    """
    found = []
    for i, labels in enumerate(labels_list):
        if labels is None or not labels.skeletons:
            continue
        insts = [
            inst
            for lf in labels.labeled_frames
            for inst in lf.instances
            if not getattr(inst, "is_predicted", False)
        ]
        if len(insts) < min_instances:
            continue
        names = labels.skeletons[0].node_names
        try:
            pts = [inst.points for inst in insts if len(inst.points) == len(names)]
            located = np.stack(
                [np.isfinite(np.asarray(p["xy"])).all(axis=-1) for p in pts]
            ).any(axis=0)
            labeled = np.stack(
                [
                    (
                        np.asarray(p["labeled"]) | np.asarray(p["visible"])
                        if "labeled" in (p.dtype.names or ())
                        else np.ones(len(names), dtype=bool)
                    )
                    for p in pts
                ]
            ).all(axis=0)
        except (ValueError, KeyError, TypeError):
            continue
        mask = get_labeled_nodes_weights(labels, names) > 0
        never = [
            n
            for n, lab, loc, m in zip(names, labeled, located, mask)
            if lab and not loc and m
        ]
        if never:
            found.append((i, never))
            logger.warning(
                f"Training file {i}: node(s) {never[:5]}{' ...' if len(never) > 5 else ''} "
                f"are labeled in all {len(pts)} instances but located in none, so they "
                "are trained as absent everywhere in this file. If the file does not "
                'annotate them, mark them unlabeled (sleap-io: `unmapped="unlabeled"` '
                'when changing skeletons or merging, `visibility_encoding="ternary"` '
                "for COCO, `Instance.set_unlabeled`, or `sio.v3_defaults()`), or list "
                'the file\'s nodes in `provenance["labeled_nodes"]`.'
            )
    return found


def check_some_node_weighted(
    file_weights: Sequence[Optional[np.ndarray]],
    labels_list: Sequence[Optional[sio.Labels]],
) -> None:
    """Raise when the per-file node masks leave every node of every file unweighted.

    With ``provenance["labeled_nodes"]`` naming no node of the skeleton in any file
    (typically after the skeleton's nodes were renamed and the provenance entries
    were not), every node of every sample gets zero loss weight and the model
    would train on nothing.

    Args:
        file_weights: The ``(n_nodes,)`` mask of each file from
            :func:`get_labeled_nodes_weights`, ``None`` for files without one.
        labels_list: The labels files, in the same order (used for the message).

    Raises:
        ValueError: If at least one file has a mask and every mask is all zeros.
    """
    masks = [np.asarray(w) for w in file_weights if w is not None]
    if not masks or any(m.size and m.sum() > 0 for m in masks):
        return
    examples = []
    for w, labels in zip(file_weights, labels_list):
        if w is None or labels is None:
            continue
        listed = list((labels.provenance or {}).get(LABELED_NODES_KEY, []) or [])
        names = labels.skeletons[0].node_names if labels.skeletons else []
        examples.append(
            f"provenance['{LABELED_NODES_KEY}'] = {listed[:3]}"
            f"{' ...' if len(listed) > 3 else ''} vs skeleton nodes {names[:3]}"
            f"{' ...' if len(names) > 3 else ''}"
        )
        if len(examples) == 2:
            break
    raise ValueError(
        f"provenance['{LABELED_NODES_KEY}'] leaves every node without loss in every "
        "labels file, so the model would train on nothing ("
        + "; ".join(examples)
        + "). The entries must name nodes of the skeleton: if the nodes were "
        f"renamed, rename provenance['{LABELED_NODES_KEY}'] the same way, or remove "
        "the key to train every node."
    )


def point_weights(instance: sio.Instance) -> np.ndarray:
    """``(n_nodes,)`` float32 per-point weights of an instance, ``labeled | visible``.

    All ones for point arrays without a ``labeled`` field.
    """
    pts = instance.points
    names = getattr(getattr(pts, "dtype", None), "names", None) or ()
    if "labeled" not in names:
        return np.ones(len(pts), dtype=np.float32)
    return (np.asarray(pts["labeled"]) | np.asarray(pts["visible"])).astype(np.float32)


def _has_zero_weight_points(labels: sio.Labels, supervise_occluded: bool) -> bool:
    """Whether any instance has a point that gets weight 0 from its flags.

    That is an unlabeled point (``~(labeled | visible)``) or, with
    ``supervise_occluded=False``, an occluded point with estimated coordinates.
    """
    for lf in labels.labeled_frames:
        for inst in lf.instances:
            pts = inst.points
            names = getattr(getattr(pts, "dtype", None), "names", None) or ()
            if "labeled" not in names:
                return False  # sleap-io < 0.10: no per-point flags at all.
            labeled = np.asarray(pts["labeled"])
            visible = np.asarray(pts["visible"])
            if not (labeled | visible).all():
                return True
            if not supervise_occluded:
                xy = np.asarray(pts["xy"])
                if (labeled & ~visible & np.isfinite(xy).all(axis=-1)).any():
                    return True
    return False


def has_partial_labeling_info(
    labels_list: Sequence[Optional[sio.Labels]], supervise_occluded: bool = True
) -> bool:
    """Whether any file carries per-node labeling info that changes a weight.

    True if some file has ``provenance["labeled_nodes"]`` or some point gets
    weight 0 from its flags: an unlabeled point (sleap-io >= 0.10), or an occluded
    estimate under ``supervise_occluded=False``. Every point of a pre-SLP-3.0 file
    reads as labeled, so such files return False and train exactly as before.
    """
    for labels in labels_list:
        if labels is None:
            continue
        if LABELED_NODES_KEY in (labels.provenance or {}):
            return True
        if _has_zero_weight_points(labels, supervise_occluded):
            return True
    return False


def node_weights_active(
    labels_list: Sequence[Optional[sio.Labels]],
    node_loss_mask: bool = True,
    unlabeled_points: str = "absent",
    supervise_occluded: bool = True,
) -> bool:
    """Whether a dataset over ``labels_list`` should emit ``node_weights``.

    Weights are emitted only when they can differ from 1: some file carries
    partial-labeling info, or ``unlabeled_points="ignore"``. Otherwise the batch
    has no ``node_weights`` and the loss is exactly the unweighted one.

    Args:
        labels_list: The dataset's labels files.
        node_loss_mask: Master switch (``data_config.node_loss_mask``).
        unlabeled_points: ``data_config.unlabeled_points``.
        supervise_occluded: ``data_config.supervise_occluded``.

    Raises:
        ValueError: If ``unlabeled_points`` is not one of
            :data:`UNLABELED_POINTS_MODES`.
    """
    if unlabeled_points not in UNLABELED_POINTS_MODES:
        raise ValueError(
            f"unlabeled_points must be one of {UNLABELED_POINTS_MODES}, got "
            f"{unlabeled_points!r}."
        )
    if not node_loss_mask:
        return False
    return unlabeled_points == "ignore" or has_partial_labeling_info(
        labels_list, supervise_occluded=supervise_occluded
    )


def carry_labeled_nodes(source: sio.Labels, *splits: sio.Labels) -> None:
    """Copy ``provenance["labeled_nodes"]`` from ``source`` onto its splits.

    ``sio.Labels.split`` / ``make_training_splits`` (sleap-io before
    talmolab/sleap-io#579) and the group-aware splitter build new ``Labels`` with a
    fresh provenance, which would silently turn the file's node mask off. Splits
    that already carry the key are left alone.

    Args:
        source: The labels the splits were made from.
        *splits: The split labels (modified in place).
    """
    labeled_nodes = (source.provenance or {}).get(LABELED_NODES_KEY, None)
    if labeled_nodes is None:
        return
    for split in splits:
        if LABELED_NODES_KEY not in split.provenance:
            split.provenance[LABELED_NODES_KEY] = list(labeled_nodes)


def instance_node_weights(
    instance: sio.Instance,
    file_weights: np.ndarray,
    points: np.ndarray,
    supervise_occluded: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine file and per-point labeled flags into one instance's node weights.

    Args:
        instance: The instance (its point array is checked for ``labeled`` /
            ``visible`` fields).
        file_weights: ``(n_nodes,)`` per-file mask from
            :func:`get_labeled_nodes_weights`.
        points: ``(n_nodes, 2)`` coordinates used for the targets (from
            ``providers.instance_points``, or ``instance.numpy()``, where
            invisible points are NaN).
        supervise_occluded: See the module docstring.

    Returns:
        ``(weights, points)``: ``(n_nodes,)`` float32 weights and the target
        coordinates, where occluded points with estimated coordinates are
        restored when ``supervise_occluded`` is ``True``.
    """
    weights = np.asarray(file_weights, dtype=np.float32).copy()
    pts_arr = instance.points
    names = getattr(getattr(pts_arr, "dtype", None), "names", None) or ()
    if "labeled" not in names:
        # sleap-io < 0.10: no per-point labeled flag; only the file mask applies.
        return weights, points

    labeled = np.asarray(pts_arr["labeled"], dtype=bool)
    visible = np.asarray(pts_arr["visible"], dtype=bool)
    xy = np.asarray(pts_arr["xy"], dtype=np.float64)
    weights = weights * (labeled | visible).astype(np.float32)
    occluded = labeled & ~visible & np.isfinite(xy).all(axis=-1)
    if occluded.any():
        if supervise_occluded:
            points = points.copy()
            points[occluded] = xy[occluded]
        else:
            weights[occluded] = 0.0
    return weights, points


def frame_node_weights(
    file_weights: np.ndarray,
    instances: Sequence[sio.Instance],
    supervise_occluded: bool = True,
) -> np.ndarray:
    """``(n_nodes,)`` weights of a frame-level confmap sample (one channel per node).

    The per-instance weights (:func:`instance_node_weights`) reduced by a
    maximum over the frame's instances: a node gets weight 0 only when every
    instance is unlabeled there. A frame without instances keeps the file mask
    (negative frames are reset to ones by the datasets).

    Args:
        file_weights: ``(n_nodes,)`` per-file mask.
        instances: The frame's instances that made it into the sample (from
            ``process_lf(..., return_instances=True)``).
        supervise_occluded: See the module docstring.
    """
    file_weights = np.asarray(file_weights, dtype=np.float32)
    if len(instances) == 0:
        return file_weights.copy()
    per_inst = [
        instance_node_weights(
            inst, file_weights, inst.numpy(), supervise_occluded=supervise_occluded
        )[0]
        for inst in instances
    ]
    return np.max(np.stack(per_inst, axis=0), axis=0)


def finite_point_weights(points: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    """``(n_nodes,)`` weights: 1 where a node has a finite location, else 0.

    Used by ``unlabeled_points="ignore"`` on the final (augmented, cropped,
    out-of-bounds-filtered) target points. With several instances (leading
    axes), a node counts as located if ANY instance has it.

    Args:
        points: ``(..., n_nodes, 2)`` coordinates.

    Returns:
        ``float32`` tensor of shape ``(n_nodes,)``.
    """
    points = torch.as_tensor(points)
    finite = torch.isfinite(points).all(dim=-1).reshape(-1, points.shape[-2])
    return finite.any(dim=0).to(torch.float32)


# ---------------------------------------------------------------------------
# Loss weights by node group (merged skeletons across datasets).
# ---------------------------------------------------------------------------

#: Modes of ``data_config.node_group_weights``.
NODE_GROUP_WEIGHT_MODES = ("fixed", "balanced")

#: Group key that matches every node no other prefix matches.
CATCH_ALL_GROUP = "*"


def resolve_node_groups(
    node_names: Sequence[str], prefixes: Sequence[str]
) -> np.ndarray:
    """Assign each node to a group defined by a node-name prefix.

    A node belongs to the group of the longest prefix its name starts with, so
    ``"head/"`` and ``"head/ear"`` can both be groups. The catch-all
    :data:`CATCH_ALL_GROUP` (``"*"``) takes every node no other prefix matches.

    Args:
        node_names: The model's node names, in channel order.
        prefixes: Group definitions, one prefix per group (and at most one
            ``"*"``). Group ``g`` is ``prefixes[g]``.

    Returns:
        ``int64`` array ``(n_nodes,)``: the index into ``prefixes`` of each node's
        group.

    Raises:
        ValueError: If ``prefixes`` is empty or has duplicates, or a node matches no
            prefix and there is no ``"*"``.
    """
    prefixes = [str(p) for p in prefixes]
    if not prefixes:
        raise ValueError("Node groups need at least one prefix.")
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"Node group prefixes must be unique, got {prefixes}.")
    catch_all = prefixes.index(CATCH_ALL_GROUP) if CATCH_ALL_GROUP in prefixes else -1
    named = [(g, p) for g, p in enumerate(prefixes) if g != catch_all]
    # Longest prefix first, so the most specific group wins.
    named.sort(key=lambda gp: len(gp[1]), reverse=True)
    groups = np.full(len(node_names), -1, dtype=np.int64)
    for i, name in enumerate(node_names):
        for g, prefix in named:
            if str(name).startswith(prefix):
                groups[i] = g
                break
        else:
            groups[i] = catch_all
    unmatched = [str(n) for n, g in zip(node_names, groups) if g < 0]
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} node(s) match no node group prefix "
            f"({unmatched[:5]}{' ...' if len(unmatched) > 5 else ''}); add a "
            f'catch-all group "{CATCH_ALL_GROUP}" or a prefix for them.'
        )
    return groups


def fixed_group_node_weights(
    node_weights: torch.Tensor,
    group_index: torch.Tensor,
    shares: torch.Tensor,
) -> torch.Tensor:
    """Multiply each node's weight by its group's constant factor.

    Args:
        node_weights: ``(B, n_nodes)`` weights after the per-node masking
            (0 = unlabeled).
        group_index: ``(n_nodes,)`` long group of each node
            (:func:`resolve_node_groups`).
        shares: ``(n_groups,)`` factor of each group.

    Returns:
        ``(B, n_nodes)`` float32 weights ``node_weights * shares[group_index]``.
    """
    w = node_weights.to(torch.float32)
    factor = shares.to(device=w.device, dtype=torch.float32)[group_index.to(w.device)]
    return w * factor


def balanced_group_node_weights(
    node_weights: torch.Tensor,
    group_index: torch.Tensor,
    shares: torch.Tensor,
) -> torch.Tensor:
    """Split each sample's total node weight between its labeled groups by share.

    For each sample (row) ``b``, with ``T_b`` its total weight
    (``sum_c node_weights[b, c]``, the number of labeled nodes for 0/1 weights)
    and ``R_bg`` the weight of group ``g``, the groups present
    (``R_bg > 0``) get ``T_b * s_g / S_b`` of the total, where ``S_b`` is the sum
    of the shares of the present groups; inside a group the weight is spread in
    proportion to the incoming weights (equally over the labeled nodes for 0/1
    weights)::

        w'[b, c] = node_weights[b, c] * (T_b / R_bg) * (s_g / S_b),  g = group(c)

    So the shares are renormalized over the groups a sample labels, the sample's
    total weight is unchanged (losses normalized by the weight sum keep their scale
    and the relative weight of samples in a batch), unlabeled nodes stay at 0, and
    a sample that labels a single group gets exactly its incoming weights.

    Args:
        node_weights: ``(B, n_nodes)`` weights after the per-node masking
            (0 = unlabeled).
        group_index: ``(n_nodes,)`` long group of each node
            (:func:`resolve_node_groups`).
        shares: ``(n_groups,)`` positive share of each group.

    Returns:
        ``(B, n_nodes)`` float32 weights.
    """
    w = node_weights.to(torch.float32)
    gi = group_index.to(device=w.device, dtype=torch.long)
    s = shares.to(device=w.device, dtype=torch.float32)
    n_groups = s.shape[0]
    group_w = torch.zeros(w.shape[0], n_groups, device=w.device, dtype=w.dtype)
    group_w.index_add_(1, gi, w)  # (B, G): R_bg
    # The total as the sum of the group totals: with one group present it is that
    # group's total exactly, so its factor is exactly 1.
    total = group_w.sum(dim=1, keepdim=True)  # (B, 1): T_b
    present = group_w > 0
    share_sum = torch.where(present, s[None], torch.zeros_like(group_w)).sum(
        dim=1, keepdim=True
    )  # (B, 1): S_b
    ones = torch.ones_like(group_w)
    factor = torch.where(
        present,
        (total / torch.where(present, group_w, ones))
        * (s[None] / torch.where(share_sum > 0, share_sum, ones[:, :1])),
        torch.zeros_like(group_w),
    )  # (B, G)
    return w * factor[:, gi]


def group_node_weights(
    node_weights: torch.Tensor,
    group_index: torch.Tensor,
    shares: torch.Tensor,
    mode: str = "balanced",
) -> torch.Tensor:
    """Apply node-group weights in ``mode`` (``"fixed"`` or ``"balanced"``).

    See :func:`fixed_group_node_weights` and :func:`balanced_group_node_weights`.
    """
    if mode == "fixed":
        return fixed_group_node_weights(node_weights, group_index, shares)
    if mode == "balanced":
        return balanced_group_node_weights(node_weights, group_index, shares)
    raise ValueError(
        f"Node group weight mode must be one of {NODE_GROUP_WEIGHT_MODES}, got "
        f"{mode!r}."
    )


class NodeGroupWeighting:
    """Node-group loss weights for one model's nodes (``data_config.node_group_weights``).

    Resolves the groups once (:func:`resolve_node_groups`) and maps ``(B, n_nodes)``
    weights to group weights with :func:`group_node_weights`.

    Attributes:
        mode: ``"fixed"`` or ``"balanced"``.
        prefixes: The group prefixes, in group order.
        shares: ``(n_groups,)`` float32 share (or factor) per group.
        group_index: ``(n_nodes,)`` long group of each node.
        unit_when_fully_labeled: Whether a sample with every node labeled (weight
            1) keeps weight 1 on every node.
    """

    def __init__(
        self,
        node_names: Sequence[str],
        groups: Dict[str, float],
        mode: str = "balanced",
    ):
        """Resolve ``groups`` (prefix -> share) over ``node_names``."""
        if mode not in NODE_GROUP_WEIGHT_MODES:
            raise ValueError(
                f"Node group weight mode must be one of {NODE_GROUP_WEIGHT_MODES}, "
                f"got {mode!r}."
            )
        groups = dict(groups or {})
        bad = {k: v for k, v in groups.items() if not float(v) > 0}
        if bad:
            raise ValueError(f"Node group shares must be > 0, got {bad}.")
        self.mode = mode
        self.prefixes = [str(k) for k in groups]
        self.shares = torch.tensor([float(v) for v in groups.values()])
        self.group_index = torch.from_numpy(
            resolve_node_groups(node_names, self.prefixes)
        )
        # Whether a fully labeled sample keeps weight 1 on every node (one group,
        # or balanced shares proportional to the group sizes): such samples can
        # then skip weighting altogether.
        full = self(torch.ones(1, self.n_nodes))
        self.unit_when_fully_labeled = bool(torch.equal(full, torch.ones_like(full)))

    @property
    def n_nodes(self) -> int:
        """Number of nodes the groups were resolved over."""
        return int(self.group_index.shape[0])

    def __call__(self, node_weights: torch.Tensor) -> torch.Tensor:
        """``(B, n_nodes)`` weights -> group weights (float32, same device)."""
        w = node_weights.reshape(node_weights.shape[0], -1)
        return group_node_weights(w, self.group_index, self.shares, self.mode)

    def summary(self) -> str:
        """One line per group: prefix, share and number of nodes."""
        counts = torch.bincount(self.group_index, minlength=len(self.prefixes))
        return "; ".join(
            f"{p!r}: {float(s):g} ({int(n)} nodes)"
            for p, s, n in zip(self.prefixes, self.shares, counts)
        )


def node_prefix_mask(
    node_names: Sequence[str], prefixes: Union[str, Sequence[str]]
) -> np.ndarray:
    """``(n_nodes,)`` bool: whether each node name starts with one of ``prefixes``.

    Raises:
        ValueError: If no node matches.
    """
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    prefixes = tuple(str(p) for p in prefixes)
    mask = np.array([str(n).startswith(prefixes) for n in node_names], dtype=bool)
    if len(node_names) and not mask.any():
        raise ValueError(
            f"No node name starts with {list(prefixes)} (nodes: "
            f"{list(node_names)[:5]}{' ...' if len(node_names) > 5 else ''})."
        )
    return mask
