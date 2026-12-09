"""Spatial keypoint prompts for top-down ViT pose models.

Follows the spatial-prompt conditioning of BBox-Mask-Pose / MaskPose (ICCV 2025),
PMPose and UniPHD (NeurIPS 2024): the keypoints a stage-1 detector predicts for
an instance are drawn into the crop as extra input maps, and a zero-initialized
adapter adds them to the ViT's patch tokens.

What is drawn is configured, never inferred from node names
(``data_config.preprocessing``):

- ``prompt_nodes``: the prompted nodes, one channel each (a soft Gaussian at the
  point, weighted by its visibility). An entry is a node name or a list of
  alternative names (the first one a skeleton has is used), so files whose
  skeletons name a node differently can share a prompt channel.
- ``prompt_edges``: optional line channels, one per edge: a soft ridge along the
  segment between two endpoints, weighted by ``sqrt(w_start * w_end)``. An
  endpoint is a prompted node, or a list of alternatives tried in order; an
  alternative that is itself a list is the midpoint of those nodes (all of them
  must be present; its weight is their smallest).

With ``prompt_mode: keypoints`` a crop gets ``len(prompt_nodes) +
len(prompt_edges)`` channels; ``keypoints_neighbors`` doubles that with the same
channels drawn for the other instances that overlap the crop (their element-wise
maximum). :class:`SpatialPromptAdapter` projects the maps into the patch-token
grid with a zero-initialized strided ``Conv2d``, so a new adapter (and an
all-zero prompt) leaves the model's output unchanged.
:class:`TokenSpacePromptAdapter` (``pretrained.prompt_token_space``) instead
average-pools the maps to the token grid and applies a zero-initialized ``1x1``
conv: the same for maps that are constant within each patch, ``patch**2``
times fewer weights, and it also takes maps drawn at token resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

#: ``preprocessing.prompt_mode`` values: the target's channels only, or the
#: target's channels followed by its overlapping neighbours'.
PROMPT_MODES: Tuple[str, ...] = ("keypoints", "keypoints_neighbors")

#: Older ``prompt_mode`` spellings, read as the mode they map to.
LEGACY_PROMPT_MODES = {"kpt4": "keypoints", "kpt4_nbr": "keypoints_neighbors"}


def normalize_prompt_mode(mode: Optional[str]) -> Optional[str]:
    """``prompt_mode`` with older spellings mapped to the current ones."""
    if mode is None:
        return None
    mode = LEGACY_PROMPT_MODES.get(str(mode), str(mode))
    if mode not in PROMPT_MODES:
        raise ValueError(
            f"prompt_mode must be None or one of {PROMPT_MODES}, got {mode!r}."
        )
    return mode


NodeRef = Union[str, int]


def node_ref(value: Any, part_names: Optional[Sequence[str]] = None) -> NodeRef:
    """A node given by name or by index into ``part_names``.

    With ``part_names`` an index is turned into its name; without, it stays an
    index (:meth:`PromptSpec.bind` resolves it later).
    """
    if isinstance(value, bool):
        raise ValueError(f"A node is a name or an index, got {value!r}.")
    if isinstance(value, int):
        if part_names is None:
            return int(value)
        if not 0 <= value < len(part_names):
            raise ValueError(
                f"Node index {value} is out of range for the model's "
                f"{len(part_names)} nodes."
            )
        return str(part_names[value])
    return str(value)


def _is_single(value: Any) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _alternatives(
    entry: Any, part_names: Optional[Sequence[str]] = None
) -> Tuple[NodeRef, ...]:
    """A ``prompt_nodes`` entry as a tuple of alternative nodes."""
    if _is_single(entry):
        return (node_ref(entry, part_names),)
    names = tuple(node_ref(n, part_names) for n in entry)
    if not names:
        raise ValueError("A prompt node entry needs at least one node.")
    return names


def _require_names(nodes, what: str) -> None:
    if any(not isinstance(n, str) for alts in nodes for n in alts):
        raise ValueError(
            f"{what} gives nodes by index: bind it to the model's part_names first "
            "(`bind`)."
        )


def resolve_named_points(
    skeleton_node_names: Sequence[str],
    entries: Sequence[Sequence[str]],
    *,
    match_short_query: bool = False,
) -> np.ndarray:
    """Index of each entry's node in one skeleton (``-1`` where it has none).

    Each entry is a tuple of alternative names; the first alternative the
    skeleton has wins. A name matches a node exactly, or a node's part after
    ``"/"`` (``"view/node"`` style names). When ``match_short_query`` is true
    and no alternative matches directly, a prefixed alternative ``"group/node"``
    falls back to matching an unprefixed skeleton node ``"node"`` (never a node
    carrying a different prefix).
    """
    names = list(skeleton_node_names)
    short = [n.split("/", 1)[1] if "/" in n else n for n in names]
    out = np.full(len(entries), -1, dtype=np.int64)
    for i, alts in enumerate(entries):
        for alt in alts:
            hits = [j for j, (n, s) in enumerate(zip(names, short)) if alt in (n, s)]
            if hits:
                out[i] = hits[0]
                break
        if out[i] < 0 and match_short_query:
            for alt in alts:
                if "/" not in alt:
                    continue
                alt_short = alt.split("/", 1)[1]
                hits = [
                    j for j, n in enumerate(names) if "/" not in n and n == alt_short
                ]
                if hits:
                    out[i] = hits[0]
                    break
    return out


def check_named_points(
    skeletons: Sequence[Sequence[str]],
    entries: Sequence[Sequence[str]],
    what: str,
) -> None:
    """Check named nodes against the training files' skeletons.

    Each entry is a tuple of alternative names, matched as in
    :func:`resolve_named_points`. An entry that matches no node of any skeleton
    is an error (a typo would otherwise train with an empty prompt channel or
    without oriented crops). An entry that only some skeletons have is allowed,
    since files with different skeletons can train one model, and is logged: the
    other files' instances get no point for it.

    Args:
        skeletons: Node names of each training file's skeleton.
        entries: The configured entries, each a tuple of alternative names.
        what: The config key(s) the entries come from, for the messages.

    Raises:
        ValueError: If an entry matches no node of any skeleton.
    """
    if not skeletons or not entries:
        return
    found = np.stack([resolve_named_points(sk, entries) >= 0 for sk in skeletons])

    def label(alts: Sequence[str]) -> str:
        return repr(alts[0]) if len(alts) == 1 else repr(list(alts))

    missing = [label(entries[i]) for i in range(len(entries)) if not found[:, i].any()]
    if missing:
        known = sorted({n for sk in skeletons for n in sk})
        raise ValueError(
            f"{what}: {', '.join(missing)} match(es) no node of the training "
            f"skeletons (nodes: {known}). Check the spelling, or give the node by "
            "its index into the model's part_names."
        )
    partial = [
        f"{label(entries[i])} ({int((~found[:, i]).sum())} of {len(skeletons)})"
        for i in range(len(entries))
        if not found[:, i].all()
    ]
    if partial:
        from loguru import logger

        logger.warning(
            f"{what}: some training files have no node for {', '.join(partial)}; "
            "their instances get no point for those entries."
        )


def pick_columns(x: torch.Tensor, cols: Sequence[int]) -> torch.Tensor:
    """``x[:, list(cols)]`` without copying the index to ``x``'s device.

    Indexing a CUDA tensor with a Python list (or a CPU tensor) is a blocking
    host-to-device copy, which waits for all queued GPU work.
    """
    return torch.stack([x[:, int(c)] for c in cols], dim=1)


def gather_points(
    points: torch.Tensor, index: torch.Tensor, values: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Points ``(..., K, 2)`` (and values ``(..., K)``) at ``index`` (``-1`` -> NaN).

    Keep ``index`` on the points' device: moving it there is a blocking copy.
    """
    index = index.to(points.device)
    have = index >= 0
    safe = index.clamp_min(0)
    out = points[..., safe, :].masked_fill(~have[:, None], float("nan"))
    if values is None:
        return out, None
    v = values.to(points.device)[..., safe].masked_fill(~have, float("nan"))
    return out, v


@dataclass(frozen=True)
class PromptEdge:
    """A line channel between two endpoints.

    Attributes:
        start: Alternatives for the first endpoint, tried in order; each is a
            tuple of prompt-node positions whose midpoint is the endpoint.
        end: The same for the second endpoint.
    """

    start: Tuple[Tuple[int, ...], ...]
    end: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class PromptSpec:
    """Which channels a spatial prompt has (see the module docstring).

    Attributes:
        nodes: Per point channel, the alternative node names.
        edges: Line channels.
        neighbors: Whether the neighbours' channels follow the target's.
        symmetrize_pairs: Pairs ``(i, j)`` of prompt-node positions whose
            rendered Gaussian channels are replaced with their element-wise
            maximum on both target and neighbour prompts.
    """

    nodes: Tuple[Tuple[str, ...], ...]
    edges: Tuple[PromptEdge, ...] = ()
    neighbors: bool = False
    symmetrize_pairs: Tuple[Tuple[int, int], ...] = ()

    @property
    def channels_per_instance(self) -> int:
        """Channels drawn for one instance (points + edges)."""
        return len(self.nodes) + len(self.edges)

    @property
    def channels(self) -> int:
        """Total prompt channels (the adapter's ``in_channels``)."""
        return self.channels_per_instance * (2 if self.neighbors else 1)

    @classmethod
    def build(
        cls,
        prompt_nodes: Sequence[Any],
        prompt_edges: Optional[Sequence[Any]] = None,
        neighbors: bool = False,
        part_names: Optional[Sequence[str]] = None,
        symmetrize_pairs: Optional[Sequence[Sequence[Any]]] = None,
    ) -> "PromptSpec":
        """Parse ``prompt_nodes`` / ``prompt_edges`` / ``prompt_symmetrize_pairs``.

        Nodes are names or indices into ``part_names`` (the model's nodes); with
        ``part_names`` indices become names. Without them, edges and symmetry
        pairs must refer to nodes the same way ``prompt_nodes`` does (both by
        name or both by index).
        """
        if not prompt_nodes:
            raise ValueError("prompt_nodes must list at least one node.")
        nodes = tuple(_alternatives(e, part_names) for e in prompt_nodes)
        lookup = {}
        for i, alts in enumerate(nodes):
            for name in alts:
                if name in lookup and lookup[name] != i:
                    raise ValueError(
                        f"Node {name!r} appears in more than one prompt_nodes entry."
                    )
                lookup[name] = i

        def position(name: Any, what: str = "prompt_edges endpoint") -> int:
            ref = node_ref(name, part_names)
            if ref not in lookup:
                raise ValueError(
                    f"{what} {name!r} is not in prompt_nodes {[list(a) for a in nodes]}."
                )
            return lookup[ref]

        def endpoint(value: Any) -> Tuple[Tuple[int, ...], ...]:
            alts = [value] if _is_single(value) else list(value)
            if not alts:
                raise ValueError("A prompt_edges endpoint needs at least one node.")
            out = []
            for alt in alts:
                group = [alt] if _is_single(alt) else list(alt)
                if not group:
                    raise ValueError("A prompt_edges midpoint needs at least one node.")
                out.append(tuple(position(n) for n in group))
            return tuple(out)

        edges = []
        for e in prompt_edges or ():
            e = list(e)
            if len(e) != 2:
                raise ValueError(f"Each prompt_edges entry is [start, end], got {e!r}.")
            edges.append(PromptEdge(start=endpoint(e[0]), end=endpoint(e[1])))

        sym_pairs = []
        for pair in symmetrize_pairs or ():
            pair = list(pair)
            if len(pair) != 2:
                raise ValueError(
                    f"Each prompt_symmetrize_pairs entry is [a, b], got {pair!r}."
                )
            i = position(pair[0], what="prompt_symmetrize_pairs entry")
            j = position(pair[1], what="prompt_symmetrize_pairs entry")
            if i == j:
                raise ValueError(
                    f"prompt_symmetrize_pairs entry {pair!r} refers to the same node."
                )
            sym_pairs.append((i, j))

        return cls(
            nodes=nodes,
            edges=tuple(edges),
            neighbors=bool(neighbors),
            symmetrize_pairs=tuple(sym_pairs),
        )

    def bind(self, part_names: Sequence[str]) -> "PromptSpec":
        """This spec with nodes given by index replaced by their names."""
        return replace(
            self, nodes=tuple(_alternatives(a, part_names) for a in self.nodes)
        )

    @classmethod
    def from_preprocessing(
        cls, pre: Any, part_names: Optional[Sequence[str]] = None
    ) -> Optional["PromptSpec"]:
        """The spec of a ``data_config.preprocessing`` section (``None`` when off).

        ``part_names`` (the model's nodes) turn node indices into names.

        Raises:
            ValueError: If ``prompt_mode`` is set without ``prompt_nodes``, or if
                the removed ``prompt_role_nodes`` key is set.
        """
        from omegaconf import DictConfig, OmegaConf

        def get(key, default=None):
            if pre is None:
                return default
            if isinstance(pre, DictConfig):
                v = pre.get(key, default)
                return OmegaConf.to_container(v) if OmegaConf.is_config(v) else v
            if isinstance(pre, dict):
                return pre.get(key, default)
            return getattr(pre, key, default)

        if get("prompt_role_nodes") is not None:
            raise ValueError(PROMPT_ROLE_NODES_REMOVED)
        mode = normalize_prompt_mode(get("prompt_mode"))
        if mode is None:
            return None
        nodes = get("prompt_nodes")
        if not nodes:
            raise ValueError(
                f"data_config.preprocessing.prompt_mode={mode!r} needs "
                "data_config.preprocessing.prompt_nodes (the prompted node names, "
                "one channel each) and optionally prompt_edges (line channels). "
                "See docs/guides/topdown-pose-options.md."
            )
        return cls.build(
            nodes,
            get("prompt_edges"),
            neighbors=mode == "keypoints_neighbors",
            part_names=part_names,
            symmetrize_pairs=get("prompt_symmetrize_pairs"),
        )

    def node_index(
        self, skeleton_node_names: Sequence[str], *, match_short_query: bool = False
    ) -> np.ndarray:
        """Each prompted node's index in a skeleton (``-1`` where absent)."""
        _require_names(self.nodes, "prompt_nodes")
        return resolve_named_points(
            skeleton_node_names, self.nodes, match_short_query=match_short_query
        )

    def flip_idx(self, symmetries: Iterable[Tuple[str, str]]) -> np.ndarray:
        """Prompt-node permutation of a left/right mirror.

        Args:
            symmetries: Pairs of symmetric node names (from the skeletons;
                ``"view/node"`` names also match by their short part).

        Returns:
            ``(K,)`` int array: entry ``i`` is the prompt channel that mirrors
            channel ``i`` (``i`` itself when it has no partner).
        """

        def forms(name: str) -> Tuple[str, ...]:
            # A name and, for "view/node" names, its short part (as node_index).
            return (name, name.split("/", 1)[1]) if "/" in name else (name,)

        _require_names(self.nodes, "prompt_nodes")
        partner = {}
        for a, b in symmetries:
            for fa in forms(str(a)):
                for fb in forms(str(b)):
                    partner.setdefault(fa, set()).add(fb)
                    partner.setdefault(fb, set()).add(fa)
        out = np.arange(len(self.nodes))
        for i, alts in enumerate(self.nodes):
            mates = set().union(*(partner.get(n, set()) for n in alts))
            for j, other in enumerate(self.nodes):
                if j != i and mates & set(other):
                    out[i] = j
                    break
        return out

    def flip_channel_idx(
        self, symmetries: Iterable[Tuple[str, str]]
    ) -> Tuple[np.ndarray, Tuple[int, ...]]:
        """Channel permutation that turns a mirrored prompt into a left/right swap.

        Training mirrors a crop together with its prompt points and swaps the
        left/right points (:meth:`flip_idx`) before drawing them. For maps that
        are already drawn the same swap is ``mirrored_maps[:, index]``: point
        channels are read from their mirror partner, a line channel from the
        line between the mirrored endpoints, and the neighbours' channels are
        permuted like the target's.

        Args:
            symmetries: Pairs of symmetric node names, as for :meth:`flip_idx`.

        Returns:
            ``(index, unmatched)``: the ``(channels,)`` int array, and the
            positions in ``edges`` whose mirror image is not itself one of the
            lines (their channels stay in place).
        """
        node_idx = [int(i) for i in self.flip_idx(symmetries)]

        def key(edge: PromptEdge, swap: Sequence[int]):
            # A line has no direction and a midpoint no node order, but an
            # endpoint's alternatives are tried in order.
            return frozenset(
                tuple(tuple(sorted(swap[n] for n in group)) for group in end)
                for end in (edge.start, edge.end)
            )

        n_nodes = len(self.nodes)
        lines = {}
        for j, edge in enumerate(self.edges):
            lines.setdefault(key(edge, range(n_nodes)), j)
        index, unmatched = list(node_idx), []
        for j, edge in enumerate(self.edges):
            mate = lines.get(key(edge, node_idx))
            if mate is None:
                unmatched.append(j)
                mate = j
            index.append(n_nodes + mate)
        if self.neighbors:
            index += [self.channels_per_instance + c for c in index]
        return np.asarray(index, dtype=np.int64), tuple(unmatched)


#: Error raised for configs that still set ``prompt_role_nodes``.
PROMPT_ROLE_NODES_REMOVED = (
    "data_config.preprocessing.prompt_role_nodes is no longer supported: prompts "
    "no longer have built-in roles. List the prompted nodes in "
    "data_config.preprocessing.prompt_nodes (one channel each, in the order of "
    "the old roles; a list entry gives alternative names) and the line channels "
    "in prompt_edges. See docs/guides/topdown-pose-options.md."
)


def _endpoint(
    alts: Tuple[Tuple[int, ...], ...],
    xy: torch.Tensor,
    w: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(B, 2)`` point and ``(B,)`` weight of an edge endpoint.

    The first alternative whose nodes are all present wins (midpoint of its
    nodes, weight = their smallest). With none present the weight is 0 (the
    point is then any finite value).

    Nodes are picked with integers: indexing a CUDA tensor with a Python list
    copies the list to the GPU, which waits for all queued GPU work.
    """
    pts, ws, oks = [], [], []
    for group in alts:
        if len(group) == 1:
            p, gw, ok = xy[:, group[0]], w[:, group[0]], valid[:, group[0]]
        else:
            p = pick_columns(xy, group).sum(dim=1) / float(len(group))
            gw = pick_columns(w, group).min(dim=1).values
            ok = pick_columns(valid, group).all(dim=1)
        pts.append(p)
        ws.append(gw)
        oks.append(ok)
    point = pts[-1]
    weight = torch.zeros_like(ws[-1])
    for p, gw, ok in zip(reversed(pts), reversed(ws), reversed(oks)):
        point = torch.where(ok.unsqueeze(-1), p, point)
        weight = torch.where(ok, gw, weight)
    return point, weight


def render_spatial_prompt(
    kpts: torch.Tensor,
    vis: Optional[torch.Tensor],
    hw: Tuple[int, int],
    sigma: float = 16.0,
    line_sigma: Optional[float] = None,
    edges: Sequence[PromptEdge] = (),
    symmetrize_pairs: Sequence[Tuple[int, int]] = (),
) -> torch.Tensor:
    """Draw prompted points and edge lines in crop space.

    Pure tensor code without GPU->CPU syncs; safe for empty batches.

    Args:
        kpts: ``(B, K, 2)`` (or ``(K, 2)``) points in crop pixel-center
            coordinates, in ``prompt_nodes`` order. NaN marks a missing point.
        vis: Optional ``(B, K)`` (or ``(K,)``) visibility weights in ``[0, 1]``.
            ``None`` weights every finite point by 1.
        hw: Output ``(H, W)``.
        sigma: Gaussian standard deviation of the point channels in crop pixels;
            ``<= 0`` uses ``0.0625 * min(H, W)``.
        line_sigma: Standard deviation of the edge channels (default ``sigma``).
        edges: The line channels (:class:`PromptEdge`), drawn after the points.
        symmetrize_pairs: Optional pairs ``(i, j)`` of point channel indices
            whose Gaussian maps are replaced with their element-wise maximum,
            preserving channel count.

    Returns:
        ``(B, K + len(edges), H, W)`` float32 maps in ``[0, 1]``.
    """
    squeeze_batch = False
    if kpts.ndim == 2:
        kpts = kpts.unsqueeze(0)
        squeeze_batch = True
    if kpts.ndim != 3 or kpts.shape[2] != 2:
        raise ValueError(
            f"kpts must have shape (B, K, 2) or (K, 2), got {tuple(kpts.shape)}."
        )

    H, W = int(hw[0]), int(hw[1])
    B, K = kpts.shape[0], kpts.shape[1]
    C = K + len(edges)
    device = kpts.device
    kpts_f = kpts.to(dtype=torch.float32)

    if B == 0:
        out = torch.zeros((0, C, H, W), device=device, dtype=torch.float32)
        return out[0] if squeeze_batch else out

    if vis is None:
        vis_f = torch.ones((B, K), device=device, dtype=torch.float32)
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

    # Point channels: separable 2D Gaussians.
    xs = torch.arange(W, device=device, dtype=torch.float32)  # (W,)
    ys = torch.arange(H, device=device, dtype=torch.float32)  # (H,)
    dx = xs[None, None, :] - xy[:, :, 0:1]  # (B, K, W)
    dy = ys[None, None, :] - xy[:, :, 1:2]  # (B, K, H)
    gx = torch.exp((dx * dx) * inv_2s2)  # (B, K, W)
    gy = torch.exp((dy * dy) * inv_2s2)  # (B, K, H)
    ch_kpts = w[:, :, None, None] * (gy[:, :, :, None] * gx[:, :, None, :])
    if symmetrize_pairs:
        ch_kpts = ch_kpts.clone()
        for i, j in symmetrize_pairs:
            ii, jj = int(i), int(j)
            if not (0 <= ii < K and 0 <= jj < K):
                raise ValueError(
                    f"symmetrize_pairs entry {(i, j)!r} is out of range for K={K}."
                )
            sym = torch.maximum(ch_kpts[:, ii : ii + 1], ch_kpts[:, jj : jj + 1])
            ch_kpts[:, ii : ii + 1] = sym
            ch_kpts[:, jj : jj + 1] = sym
    channels = [ch_kpts]

    # Edge channels: a soft capsule around each segment.
    for edge in edges:
        a_xy, a_w = _endpoint(edge.start, xy, w, valid)
        b_xy, b_w = _endpoint(edge.end, xy, w, valid)
        w_line = torch.sqrt((a_w * b_w).clamp_min(0.0))  # (B,)
        ab = b_xy - a_xy  # (B, 2)
        ab_sq = (ab * ab).sum(dim=-1).clamp_min(1e-6)  # (B,)
        ap_x = xs[None, None, :] - a_xy[:, 0:1, None]  # (B, 1, W)
        ap_y = ys[None, :, None] - a_xy[:, 1:2, None]  # (B, H, 1)
        # Projection parameter t in [0, 1] along the segment.
        proj = (ap_x * ab[:, 0:1, None] + ap_y * ab[:, 1:2, None]) / ab_sq[
            :, None, None
        ]
        t = proj.clamp(0.0, 1.0)  # (B, H, W)
        rx = ap_x - t * ab[:, 0:1, None]
        ry = ap_y - t * ab[:, 1:2, None]
        d2 = rx * rx + ry * ry
        line = w_line[:, None, None] * torch.exp(d2 * inv_2ls2)  # (B, H, W)
        channels.append(line.unsqueeze(1))

    out = torch.cat(channels, dim=1)  # (B, C, H, W)
    return out[0] if squeeze_batch else out


def occupied_neighbor_slots(
    nbr_kpts: torch.Tensor, nbr_vis: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Flat indices of the neighbour slots with at least one drawable point.

    A point is drawable when its coordinates are finite and its visibility is
    above 0. Reads the count back to the host (one blocking sync on a GPU), so
    call it on CPU tensors where possible.

    Args:
        nbr_kpts: ``(..., K, 2)`` neighbour points, one leading index per slot.
        nbr_vis: Optional ``(..., K)`` visibilities.

    Returns:
        ``(P,)`` int64 indices into the flattened leading dimensions.
    """
    drawable = torch.isfinite(nbr_kpts).all(dim=-1)
    if nbr_vis is not None:
        drawable = drawable & (nbr_vis.to(drawable.device) > 0)
    return drawable.any(dim=-1).reshape(-1).nonzero().squeeze(1)


def render_spatial_prompt_with_neighbors(
    kpts: torch.Tensor,
    vis: Optional[torch.Tensor],
    nbr_kpts: Optional[torch.Tensor],
    nbr_vis: Optional[torch.Tensor],
    hw: Tuple[int, int],
    sigma: float = 16.0,
    line_sigma: Optional[float] = None,
    edges: Sequence[PromptEdge] = (),
    symmetrize_pairs: Sequence[Tuple[int, int]] = (),
    *,
    nbr_slots: Optional[torch.Tensor] = None,
    sparse: bool = True,
) -> torch.Tensor:
    """Target channels followed by the neighbours' (their element-wise maximum).

    Most of the ``M`` neighbour slots of a batch are usually empty. A slot
    without a drawable point is a map of zeros, which never changes a maximum of
    non-negative maps, so only the other slots are drawn. The result is exactly
    that of drawing every slot (``sparse=False``).

    Args:
        kpts: ``(B, K, 2)`` target points in crop coordinates.
        vis: Optional ``(B, K)`` target visibilities.
        nbr_kpts: Optional ``(B, M, K, 2)`` neighbour points in crop coordinates
            (NaN for padded / absent entries).
        nbr_vis: Optional ``(B, M, K)`` neighbour visibilities.
        hw: Output ``(H, W)``.
        sigma: Point Gaussian standard deviation in crop pixels.
        line_sigma: Edge standard deviation (default ``sigma``).
        edges: The line channels.
        symmetrize_pairs: Optional pairs ``(i, j)`` of point channel indices
            symmetrized via element-wise maximum on both target and neighbours.
        nbr_slots: The slots to draw, if the caller knows them: indices into the
            flattened ``(B, M)`` slots (any shape, repeats allowed) that include
            every non-empty slot, as from :func:`occupied_neighbor_slots`.
            ``None`` finds them here, which on a GPU waits for the queued work.
        sparse: ``False`` draws all ``B * M`` slots (the reference
            implementation; much slower when few slots are occupied).

    Returns:
        ``(B, 2 * (K + len(edges)), H, W)`` float32 maps. Without neighbours
        the second half is exactly zero.
    """
    target_ch = render_spatial_prompt(
        kpts,
        vis,
        hw,
        sigma=sigma,
        line_sigma=line_sigma,
        edges=edges,
        symmetrize_pairs=symmetrize_pairs,
    )
    squeeze_batch = target_ch.ndim == 3
    if squeeze_batch:
        target_ch = target_ch.unsqueeze(0)
    B, C, H, W = target_ch.shape
    K = C - len(edges)

    nk, nv = nbr_kpts, nbr_vis
    if nk is not None and nk.ndim == 3:
        nk = nk.unsqueeze(0)
        if nv is not None and nv.ndim == 2:
            nv = nv.unsqueeze(0)
    if nk is None or nk.numel() == 0 or nk.shape[1] == 0:
        nbr_ch = torch.zeros_like(target_ch)
    else:
        M = nk.shape[1]
        slot_kpts = nk.reshape(B * M, K, 2)
        slot_vis = nv.reshape(B * M, K) if nv is not None else None
        if sparse:
            if nbr_slots is None:
                nbr_slots = occupied_neighbor_slots(slot_kpts, slot_vis)
            nbr_slots = nbr_slots.reshape(-1).to(slot_kpts.device)
            slot_kpts = slot_kpts[nbr_slots]
            if slot_vis is not None:
                slot_vis = slot_vis.to(slot_kpts.device)[nbr_slots]
        rendered = render_spatial_prompt(
            slot_kpts,
            slot_vis,
            hw,
            sigma=sigma,
            line_sigma=line_sigma,
            edges=edges,
            symmetrize_pairs=symmetrize_pairs,
        )
        if sparse:
            rows = nbr_slots.div(M, rounding_mode="floor")[:, None, None, None]
            # Exact and order-independent. Unlike `index_reduce_`, it also runs on
            # CUDA under `torch.use_deterministic_algorithms(True)`.
            nbr_ch = torch.zeros_like(target_ch).scatter_reduce_(
                0, rows.expand_as(rendered), rendered, reduce="amax"
            )
        else:
            nbr_ch = rendered.reshape(B, M, C, H, W).amax(dim=1)

    out = torch.cat([target_ch, nbr_ch], dim=1)
    return out[0] if squeeze_batch else out


def render_frame_neighbor_prompts(
    boxes: torch.Tensor,
    kpts: torch.Tensor,
    vis: Optional[torch.Tensor],
    M: torch.Tensor,
    crop_hw: Tuple[int, int],
    *,
    sigma: float = 16.0,
    iou_thr: float = 0.05,
    max_neighbors: int = 8,
    sample_inds: Optional[torch.Tensor] = None,
    edges: Sequence[PromptEdge] = (),
    symmetrize_pairs: Sequence[Tuple[int, int]] = (),
    target_fallback_mask: Optional[torch.Tensor] = None,
    sparse: bool = True,
) -> torch.Tensor:
    """Target + neighbour prompts for the detections of a batch.

    For each crop ``i``, the other detections of the same frame whose box has
    ``IoU > iou_thr`` with box ``i`` (at most ``max_neighbors``, highest IoU
    first) are the neighbours: their points are mapped into crop ``i`` with
    ``M[i]`` and drawn as the second half of the channels.

    Args:
        boxes: ``(N, 4)`` xyxy boxes in frame pixels (the detections that seed
            crops; callers pass only those that passed the score threshold).
        kpts: ``(N, K, 2)`` points in frame pixels, in ``prompt_nodes`` order.
        vis: Optional ``(N, K)`` visibilities (default: finite points are 1).
        M: ``(N, 2, 3)`` frame -> crop affines.
        crop_hw: Crop ``(H, W)``.
        sigma: Point Gaussian standard deviation in crop pixels.
        iou_thr: Box IoU above which another detection is a neighbour.
        max_neighbors: Most neighbours drawn per crop.
        sample_inds: ``(N,)`` frame of each detection (default: one frame).
        edges: The line channels.
        symmetrize_pairs: Optional pairs ``(i, j)`` of point channel indices
            symmetrized via element-wise maximum on both target and neighbours.
        target_fallback_mask: Optional ``(N,)`` boolean mask; where ``True``,
            only the target prompt channels are zeroed while neighbour channels
            are preserved.
        sparse: Draw only the neighbours that exist (default). ``False`` also
            draws the empty neighbour slots: same result, slower.

    Returns:
        ``(N, 2 * (K + len(edges)), H, W)`` float32 maps.
    """
    from sleap_nn.data.oriented_crop import apply_affine_points

    N, K = kpts.shape[0], kpts.shape[1]
    H, W = int(crop_hw[0]), int(crop_hw[1])
    device = boxes.device
    if N == 0:
        return torch.zeros(
            (0, 2 * (K + len(edges)), H, W), device=device, dtype=torch.float32
        )

    b = boxes.to(device=device, dtype=torch.float32)
    k = kpts.to(device=device, dtype=torch.float32)
    v = (
        vis.to(device=device, dtype=torch.float32)
        if vis is not None
        else torch.isfinite(k).all(dim=-1).float()
    )
    M_f = M.to(device=device, dtype=torch.float32)
    target_kpts_crop = apply_affine_points(k, M_f)

    # Pairwise box IoU (N, N).
    x1 = torch.maximum(b[:, None, 0], b[None, :, 0])
    y1 = torch.maximum(b[:, None, 1], b[None, :, 1])
    x2 = torch.minimum(b[:, None, 2], b[None, :, 2])
    y2 = torch.minimum(b[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clamp_min(0.0) * (y2 - y1).clamp_min(0.0)
    area = (b[:, 2] - b[:, 0]).clamp_min(1.0) * (b[:, 3] - b[:, 1]).clamp_min(1.0)
    iou = inter / (area[:, None] + area[None, :] - inter).clamp_min(1e-6)

    eye = torch.eye(N, device=device, dtype=torch.bool)
    same_frame = (
        (sample_inds[:, None] == sample_inds[None, :])
        if sample_inds is not None
        else torch.ones((N, N), device=device, dtype=torch.bool)
    )
    nbr_mask = same_frame & (~eye) & (iou > float(iou_thr))

    # Each crop's highest-IoU neighbours, as (N, m) slots.
    m = min(max(1, int(max_neighbors)), N)
    iou_masked = torch.where(nbr_mask, iou, torch.full_like(iou, -1.0))
    top_vals, top_idx = torch.topk(iou_masked, k=m, dim=1)
    valid_nbr = top_vals > float(iou_thr)
    nbr_kpts = nbr_vis = None
    # The only host sync of this function: how many neighbours there are.
    nbr_slots = valid_nbr.reshape(-1).nonzero().squeeze(1)
    if nbr_slots.numel() > 0:
        # All slots are mapped in one (N, m * K, 2) product (tiny next to drawing
        # them): a product over the occupied slots alone could round differently.
        nbr_kpts = apply_affine_points(k[top_idx], M_f).masked_fill(
            ~valid_nbr[:, :, None, None], float("nan")
        )
        nbr_vis = v[top_idx].masked_fill(~valid_nbr[:, :, None], 0.0)

    target_v = v
    if target_fallback_mask is not None:
        fb = target_fallback_mask.to(device=device, dtype=torch.bool).reshape(N)
        target_v = torch.where(fb[:, None], torch.zeros_like(v), v)

    return render_spatial_prompt_with_neighbors(
        target_kpts_crop,
        target_v,
        nbr_kpts,
        nbr_vis,
        (H, W),
        sigma=sigma,
        edges=edges,
        symmetrize_pairs=symmetrize_pairs,
        nbr_slots=nbr_slots,
        sparse=sparse,
    )


@dataclass
class PromptAugConfig:
    """Training-time augmentation of spatial prompt keypoints.

    Simulates stage-1 detector errors so the pose model uses the prompt as an
    instance-selection cue without trusting its exact coordinates, and keeps
    prompt-free (box-only) inference working through full prompt dropout.
    """

    dropout_p: float = 0.30
    kpt_drop_p: float = 0.10
    jitter_sigma: float = 0.06
    jitter_tail_sigma: float = 0.14
    jitter_tail_p: float = 0.25
    single_corrupt_p: float = 0.15
    oob_margin: float = 0.15
    neighbor_dropout_p: float = 0.50
    max_neighbors: int = 8
    neighbor_iou_thr: float = 0.05


def _soft_visibility(rng: np.random.Generator) -> float:
    """A stage-1-like visibility weight for a kept prompt point."""
    u = rng.random()
    if u < 0.55:
        return float(rng.uniform(0.75, 1.0))
    if u < 0.85:
        return float(rng.uniform(0.30, 0.75))
    return float(rng.uniform(0.08, 0.30))


def augment_prompt_keypoints(
    kpts_crop: np.ndarray,
    crop_hw: Tuple[int, int],
    rng: Optional[np.random.Generator],
    *,
    apply_aug: bool = True,
    aug_cfg: Optional[PromptAugConfig] = None,
    neighbor_kpts_crop: Optional[np.ndarray] = None,
    flip_idx: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(prompt_kpts, prompt_vis)`` in crop coordinates for one sample.

    Args:
        kpts_crop: ``(K, 2)`` prompt points already warped to the crop (and
            permuted by ``flip_idx`` if the crop was mirrored).
        crop_hw: ``(H, W)``.
        rng: Worker NumPy RNG (required when ``apply_aug``).
        apply_aug: ``False`` (validation) returns the clean in-crop points with
            visibility 1 (0 for missing / out-of-crop ones).
        aug_cfg: :class:`PromptAugConfig` overrides.
        neighbor_kpts_crop: Optional ``(M, K, 2)`` points of the other instances
            of the frame in crop coordinates, used for realistic swaps onto a
            neighbour's point.
        flip_idx: ``(K,)`` mirror partner of each prompt point (from the
            skeleton symmetries); a corrupted point with a present partner may
            be swapped with it. ``None``: no partners.

    Returns:
        ``(aug_kpts, aug_vis)`` with shapes ``(K, 2)`` and ``(K,)`` float32.
    """
    cfg = aug_cfg or PromptAugConfig()
    H, W = float(crop_hw[0]), float(crop_hw[1])
    side = min(H, W)

    pts = np.asarray(kpts_crop, dtype=np.float32).copy()
    K = pts.shape[0]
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

    empty = np.full((K, 2), np.nan, dtype=np.float32), np.zeros(K, dtype=np.float32)
    # 1. Full prompt dropout (box-only inference stays supported).
    if cfg.dropout_p > 0.0 and rng.random() < cfg.dropout_p:
        return empty

    # 2. Independent per-point dropout.
    keep = in_bounds.copy()
    if cfg.kpt_drop_p > 0.0:
        keep = keep & ~(rng.random(K) < cfg.kpt_drop_p)
    if not keep.any():
        return empty

    pts[~keep] = np.nan
    vis[:] = 0.0

    # 3. Soft visibility weights on the kept points.
    for k in np.flatnonzero(keep):
        vis[k] = _soft_visibility(rng)

    # 4. Core + heavy-tail Gaussian coordinate jitter.
    if cfg.jitter_sigma > 0.0 or cfg.jitter_tail_sigma > 0.0:
        for k in np.flatnonzero(keep):
            use_tail = cfg.jitter_tail_p > 0.0 and rng.random() < cfg.jitter_tail_p
            sig = (cfg.jitter_tail_sigma if use_tail else cfg.jitter_sigma) * side
            if sig > 0.0:
                pts[k] += rng.normal(0.0, sig, size=2).astype(np.float32)

    # 5. Corrupt one point: snap to a neighbour's, swap with its mirror partner,
    # or move it far away.
    if cfg.single_corrupt_p > 0.0 and rng.random() < cfg.single_corrupt_p:
        kept_idx = np.flatnonzero(keep)
        if len(kept_idx) > 0:
            k_bad = int(rng.choice(kept_idx))
            swapped = False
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
                mate = int(flip_idx[k_bad]) if flip_idx is not None else k_bad
                if mate != k_bad and keep[mate] and rng.random() < 0.5:
                    pts[k_bad], pts[mate] = pts[mate].copy(), pts[k_bad].copy()
                else:
                    angle = float(rng.uniform(0.0, 2.0 * np.pi))
                    mag = float(rng.uniform(0.20, 0.40)) * side
                    pts[k_bad, 0] += np.float32(np.cos(angle) * mag)
                    pts[k_bad, 1] += np.float32(np.sin(angle) * mag)

    return pts, vis


def augment_neighbor_prompt_keypoints(
    neighbor_kpts_crop: Optional[np.ndarray],
    n_points: int,
    crop_hw: Tuple[int, int],
    rng: Optional[np.random.Generator],
    *,
    apply_aug: bool = True,
    aug_cfg: Optional[PromptAugConfig] = None,
    drop_all: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-shape ``(M_max, K, 2)``, ``(M_max, K)`` neighbour prompts in crop space.

    Neighbours with no point near the crop are skipped. In training the whole
    neighbour set is dropped with ``neighbor_dropout_p``, and each kept
    neighbour gets per-point dropout, soft visibilities and jitter.

    Args:
        neighbor_kpts_crop: ``(M, K, 2)`` neighbour points in crop coordinates,
            or ``None``.
        n_points: ``K`` (the output shape when there are no neighbours).
        crop_hw: ``(H, W)``.
        rng: Worker NumPy RNG.
        apply_aug: Training augmentation on/off.
        aug_cfg: :class:`PromptAugConfig` overrides.
        drop_all: Return no neighbours (used when the target prompt is empty, so
            the whole prompt is zero as in prompt-free inference).
    """
    cfg = aug_cfg or PromptAugConfig()
    m_max = max(1, int(cfg.max_neighbors))
    K = int(n_points)
    H, W = float(crop_hw[0]), float(crop_hw[1])
    side = min(H, W)

    out_k = np.full((m_max, K, 2), np.nan, dtype=np.float32)
    out_v = np.zeros((m_max, K), dtype=np.float32)
    if drop_all or neighbor_kpts_crop is None or len(neighbor_kpts_crop) == 0:
        return out_k, out_v
    if apply_aug and rng is not None and cfg.neighbor_dropout_p > 0.0:
        if rng.random() < cfg.neighbor_dropout_p:
            return out_k, out_v

    margin_x = cfg.oob_margin * W
    margin_y = cfg.oob_margin * H
    kept = 0
    for mi in range(len(neighbor_kpts_crop)):
        if kept >= m_max:
            break
        pts = np.asarray(neighbor_kpts_crop[mi], dtype=np.float32).copy()
        valid = np.isfinite(pts).all(axis=-1)
        in_b = (
            valid
            & (pts[:, 0] >= -margin_x)
            & (pts[:, 0] <= W - 1.0 + margin_x)
            & (pts[:, 1] >= -margin_y)
            & (pts[:, 1] <= H - 1.0 + margin_y)
        )
        if not in_b.any():
            continue
        pts[~in_b] = np.nan
        vis = in_b.astype(np.float32)
        if apply_aug and rng is not None:
            keep = in_b.copy()
            if cfg.kpt_drop_p > 0.0:
                keep = keep & ~(rng.random(K) < cfg.kpt_drop_p)
            if not keep.any():
                continue
            pts[~keep] = np.nan
            vis[:] = 0.0
            for k in np.flatnonzero(keep):
                vis[k] = _soft_visibility(rng)
                if cfg.jitter_sigma > 0.0:
                    sig = cfg.jitter_sigma * side
                    pts[k] += rng.normal(0.0, sig, size=2).astype(np.float32)
        out_k[kept] = pts
        out_v[kept] = vis
        kept += 1
    return out_k, out_v


def _match_prompt_channels(prompt: torch.Tensor, channels: int) -> torch.Tensor:
    """Zero-pad (a target-only prompt) or cut ``prompt`` to ``channels``."""
    c_in = prompt.shape[1]
    if c_in < channels:
        pad = prompt.new_zeros(
            (prompt.shape[0], channels - c_in) + tuple(prompt.shape[2:])
        )
        return torch.cat([prompt, pad], dim=1)
    if c_in > channels:
        return prompt[:, :channels]
    return prompt


class SpatialPromptAdapter(nn.Module):
    """Zero-initialized patch-embedding residual adapter for spatial prompts.

    Projects a ``(B, in_channels, H, W)`` prompt into the ViT's ``(B, embed_dim,
    H/patch, W/patch)`` patch-token grid with one strided ``Conv2d`` whose
    weight and bias start at exactly zero.
    """

    def __init__(
        self,
        in_channels: int,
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
        """Project ``(B, C_p, H, W)`` spatial prompt to ``(B, D, gh, gw)``.

        A prompt with fewer channels than the adapter (a target-only prompt for
        a neighbour-aware adapter) is zero-padded; extra channels are dropped.
        """
        return self.proj(_match_prompt_channels(prompt, self.in_channels))

    @staticmethod
    def add_to_patch_embeddings(pe: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Add ``delta (B, D, gh, gw)`` to ViT ``patch_embed`` output ``pe``.

        Supports the timm / HF patch-embedding layouts (square and rectangular
        grids):
        - ``NHWC``: ``(B, gh, gw, D)`` (timm EVA / DINOv3)
        - ``NCHW``: ``(B, D, gh, gw)``
        - ``NLC``: ``(B, gh * gw, D)`` (standard timm / HF ViT)
        """
        delta = delta.to(dtype=pe.dtype, device=pe.device)
        if pe.ndim == 4:
            if (
                pe.shape[-1] == delta.shape[1]
                and pe.shape[1] == delta.shape[2]
                and pe.shape[2] == delta.shape[3]
            ):
                return pe + delta.permute(0, 2, 3, 1)
            if (
                pe.shape[1] == delta.shape[1]
                and pe.shape[2] == delta.shape[2]
                and pe.shape[3] == delta.shape[3]
            ):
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


class TokenSpacePromptAdapter(nn.Module):
    """Zero-initialized prompt adapter acting on the ViT token grid.

    The prompt is average-pooled to the token grid (one cell per patch) and
    projected by a ``1x1`` ``Conv2d`` whose weight and bias start at exactly
    zero. For prompts that are constant within each patch this equals a
    :class:`SpatialPromptAdapter` whose kernel is constant over the patch
    (``weight_1x1 = weight_PxP.sum((-2, -1))``; see
    ``training/weight_transfer.py``), with ``patch**2`` times fewer weights and
    FLOPs, and it also takes prompts drawn at token resolution (for export).

    Args:
        in_channels: Prompt channels.
        embed_dim: The ViT hidden size.
        patch_size: The encoder's patch size (informational; pooling follows the
            ratio of the prompt to the token grid).
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 768,
        patch_size: int = 16,
    ) -> None:
        """Initialize the zero-init token-space prompt projection."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(self.in_channels, self.embed_dim, 1, bias=True)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Zero-initialize projection weights and bias for exact identity parity."""
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(
        self, prompt: torch.Tensor, token_hw: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """Project a prompt to ``(B, embed_dim, gh, gw)`` token deltas.

        Args:
            prompt: ``(B, C_p, H, W)`` prompt, at image or token resolution. A
                prompt with fewer channels than the adapter (target-only for a
                neighbour-aware adapter) is zero-padded; extra channels are
                dropped.
            token_hw: The token grid ``(gh, gw)``. A prompt of another size is
                average-pooled to it when its size is an exact multiple (e.g.
                ``16 * gh`` by ``16 * gw``), else resized bilinearly. ``None``
                takes the prompt as already on the grid.
        """
        prompt = _match_prompt_channels(prompt, self.in_channels)
        if token_hw is not None:
            gh, gw = int(token_hw[0]), int(token_hw[1])
            ph, pw = int(prompt.shape[-2]), int(prompt.shape[-1])
            if (ph, pw) != (gh, gw):
                if gh > 0 and gw > 0 and ph % gh == 0 and pw % gw == 0:
                    k = (ph // gh, pw // gw)
                    prompt = F.avg_pool2d(prompt, kernel_size=k, stride=k)
                else:
                    prompt = F.interpolate(
                        prompt, size=(gh, gw), mode="bilinear", align_corners=False
                    )
        return self.proj(prompt)


class HierarchicalPromptAdapter(nn.Module):
    """Zero-initialized multi-scale spatial prompt adapter for CNN and UNet backbones.

    Injects a ``(B, in_channels, H, W)`` spatial prompt at two levels with pure
    tensor ops (no forward hooks, safe for ``torch.compile``, ONNX, and TensorRT):

    1. **Input residual** (:meth:`add_to_input`): a zero-initialized ``3x3`` conv
       projects the prompt into ``img_channels`` and adds it to the normalized
       input before the encoder, so every encoder stage sees target vs. neighbor
       conditioning.
    2. **Pyramid residuals** (:meth:`add_to_pyramid`): one zero-initialized
       ``1x1`` conv per pyramid/skip feature map projects the pooled/resized
       prompt directly into that scale's full channel width before the decoder.

    All weights and biases start at zero for exact identity parity at init, and
    ``prompt=None`` adds the learned biases so eager ``prompt=None`` stays equal
    to ``prompt=zeros`` (matching 2-input ONNX/TRT graphs fed zero prompts).
    """

    def __init__(
        self,
        in_channels: int,
        img_channels: int = 3,
        pyramid_channels: Sequence[int] = (),
    ) -> None:
        """Initialize input and per-scale pyramid prompt projections."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.img_channels = int(img_channels)
        self.pyramid_channels = [int(c) for c in pyramid_channels]
        self.input_proj = nn.Conv2d(
            self.in_channels,
            self.img_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.pyramid_projs = nn.ModuleList(
            [
                nn.Conv2d(self.in_channels, c, kernel_size=1, bias=True)
                for c in self.pyramid_channels
            ]
        )
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Zero-initialize every projection weight and bias for identity parity."""
        nn.init.zeros_(self.input_proj.weight)
        if self.input_proj.bias is not None:
            nn.init.zeros_(self.input_proj.bias)
        for proj in self.pyramid_projs:
            nn.init.zeros_(proj.weight)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

    @staticmethod
    def _resize_prompt(prompt: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        th, tw = int(hw[0]), int(hw[1])
        ph, pw = int(prompt.shape[-2]), int(prompt.shape[-1])
        if (ph, pw) == (th, tw):
            return prompt
        if (
            th > 0
            and tw > 0
            and ph >= th
            and pw >= tw
            and ph % th == 0
            and pw % tw == 0
        ):
            k = (ph // th, pw // tw)
            return F.avg_pool2d(prompt, kernel_size=k, stride=k)
        return F.interpolate(
            prompt, size=(th, tw), mode="bilinear", align_corners=False
        )

    def add_to_input(
        self, x: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Add the projected prompt residual to input ``x (B, C, H, W)``."""
        if prompt is None:
            if self.input_proj.bias is None:
                return x
            return x + self.input_proj.bias.to(device=x.device, dtype=x.dtype).view(
                1, -1, 1, 1
            )
        p = _match_prompt_channels(prompt, self.in_channels)
        p = self._resize_prompt(p, (x.shape[-2], x.shape[-1]))
        delta = self.input_proj(
            p.to(device=x.device, dtype=self.input_proj.weight.dtype)
        )
        return x + delta.to(dtype=x.dtype)

    def add_to_pyramid(
        self, maps: Sequence[torch.Tensor], prompt: Optional[torch.Tensor] = None
    ) -> list[torch.Tensor]:
        """Add per-scale projected prompt residuals to ``maps``."""
        if not self.pyramid_projs:
            return list(maps)
        if len(maps) != len(self.pyramid_projs):
            raise ValueError(
                f"HierarchicalPromptAdapter expected {len(self.pyramid_projs)} "
                f"pyramid maps, got {len(maps)}."
            )
        p_matched = (
            _match_prompt_channels(prompt, self.in_channels)
            if prompt is not None
            else None
        )
        out: list[torch.Tensor] = []
        for feat, proj in zip(maps, self.pyramid_projs):
            if p_matched is None:
                if proj.bias is not None:
                    feat = feat + proj.bias.to(
                        device=feat.device, dtype=feat.dtype
                    ).view(1, -1, 1, 1)
                out.append(feat)
            else:
                p_s = self._resize_prompt(p_matched, (feat.shape[-2], feat.shape[-1]))
                delta = proj(p_s.to(device=feat.device, dtype=proj.weight.dtype))
                out.append(feat + delta.to(dtype=feat.dtype))
        return out
