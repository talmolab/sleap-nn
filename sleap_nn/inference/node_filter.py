"""Inference-time node filter: compute only some of a confmap head's channels.

A model trained on a merged skeleton (e.g. many datasets' nodes prefixed
``<dataset>/<node>``, each file supervised on its own channels) carries hundreds of
confmap channels, of which a user wants one dataset's. :func:`apply_node_filter`
slices the confmap head's output convolution (``Conv2d(in -> K)``, 1x1 or 3x3) to
the selected channels after the checkpoint is loaded, so the unused confmaps are
never computed, and restricts the output skeleton (edges, symmetries, the
flip-test channel permutation) to the kept nodes. Sliced channels are the
unfiltered model's channels: a 1x1 / 3x3 conv's output channel ``c`` depends only
on its own filter ``weight[c]`` and ``bias[c]`` (up to float rounding: a conv
backend may sum in another order for another channel count, ~1e-7 on macOS CPU;
bit-identical on Linux CPU).

A filter selects nodes by name, by name prefix, or both
(:class:`NodeSelection`: the union, in model channel order), so a user can
pick a shared node set plus one or more dataset groups.

An exported network (ONNX / TensorRT) cannot be sliced: the full graph runs and
:func:`apply_exported_node_filter` / :meth:`ExportedNetwork.select_nodes
<sleap_nn.inference.exported_network.ExportedNetwork.select_nodes>` keep the
selected channels of its per-node outputs, after the graph's host-side
left/right swap and before any host-side peak finding.

Scope: ``single_instance`` and top-down ``centered_instance`` models.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from loguru import logger
from torch import nn


@dataclass(frozen=True)
class NodeSelection:
    """Nodes selected by name and by name prefix.

    Keeps every node listed in ``nodes`` and every node whose name starts with one
    of ``prefixes`` (the union), in the model's channel order.

    Attributes:
        nodes: Node names to keep.
        prefixes: Name prefixes (e.g. ``("shared/", "dataset_a/")``); every node
            whose name starts with one of them is kept.
    """

    nodes: Tuple[str, ...] = ()
    prefixes: Tuple[str, ...] = ()

    def __post_init__(self):
        """Store the names and prefixes as tuples."""
        for name in ("nodes", "prefixes"):
            value = getattr(self, name)
            if isinstance(value, str):
                value = (value,)
            object.__setattr__(self, name, tuple(value))


#: A node filter: a list of node names, a string prefix (``"lab_a/"``), or a
#: :class:`NodeSelection` (names and/or several prefixes).
NodeFilter = Union[str, Sequence[str], NodeSelection]


def as_node_selection(node_filter: NodeFilter) -> NodeSelection:
    """A node filter as a :class:`NodeSelection`.

    A string is one prefix; any other sequence is a list of node names.
    """
    if isinstance(node_filter, NodeSelection):
        return node_filter
    if isinstance(node_filter, str):
        return NodeSelection(prefixes=(node_filter,))
    return NodeSelection(nodes=tuple(node_filter))


def make_node_filter(
    nodes: Optional[Sequence[str]] = None,
    prefixes: Optional[Sequence[str]] = None,
) -> Optional[NodeFilter]:
    """The node filter for some node names and prefixes, in its simplest form.

    ``None`` when both are empty, the prefix string for a single prefix, the list
    of names for names alone, else a :class:`NodeSelection`. Repeated entries are
    dropped.
    """
    nodes = list(dict.fromkeys(nodes or ()))
    prefixes = list(dict.fromkeys(prefixes or ()))
    if not nodes and not prefixes:
        return None
    if not nodes and len(prefixes) == 1:
        return prefixes[0]
    if not prefixes:
        return nodes
    return NodeSelection(nodes=tuple(nodes), prefixes=tuple(prefixes))


def node_prefix_counts(node_names: Sequence[str]) -> List[Tuple[str, int]]:
    """Each node-name prefix of a model and how many nodes carry it.

    The prefix is a name's text up to and including its first ``/``
    (``"dataset_a/nose"`` -> ``"dataset_a/"``), in order of first appearance;
    names without a ``/`` count under ``""``.
    """
    counts: Dict[str, int] = {}
    for name in node_names:
        prefix = name.split("/", 1)[0] + "/" if "/" in name else ""
        counts[prefix] = counts.get(prefix, 0) + 1
    return list(counts.items())


#: Model types whose confmap head the filter can slice, and that head's name.
NODE_FILTER_HEADS = {
    "single_instance": "SingleInstanceConfmapsHead",
    "centered_instance": "CenteredInstanceConfmapsHead",
}


def resolve_node_filter(
    node_names: Sequence[str], node_filter: NodeFilter
) -> List[int]:
    """Indices of the nodes a filter keeps, in model (channel) order.

    Args:
        node_names: The model's confmap channel names.
        node_filter: A list of node names, a string prefix selecting every node
            whose name starts with it, or a :class:`NodeSelection` (the union of
            its names and of the nodes starting with any of its prefixes).

    Raises:
        ValueError: If a listed node is not a model node, a prefix matches no
            model node, or nothing is selected.
    """
    names = list(node_names)
    sel = as_node_selection(node_filter)
    shown = f"{names[:10]}{' ...' if len(names) > 10 else ''}"
    unmatched = [p for p in sel.prefixes if not any(n.startswith(p) for n in names)]
    if len(unmatched) == 1:
        raise ValueError(
            f"No model node starts with the prefix {unmatched[0]!r} (model nodes: "
            f"{shown})."
        )
    if unmatched:
        raise ValueError(
            f"No model node starts with the prefixes {unmatched} (model nodes: "
            f"{shown})."
        )
    missing = [n for n in sel.nodes if n not in names]
    if missing:
        raise ValueError(f"Nodes {missing} are not model nodes.")
    if not sel.nodes and not sel.prefixes:
        raise ValueError("The node filter selects no node.")
    keep = set(sel.nodes)
    return [
        i
        for i, n in enumerate(names)
        if n in keep or any(n.startswith(p) for p in sel.prefixes)
    ]


def output_names(
    names: Sequence[str],
    node_filter: NodeFilter,
    strip_prefix: Union[bool, str, None],
) -> List[str]:
    """Kept node names as written to the output, with ``strip_prefix`` applied.

    ``strip_prefix=True`` strips the filter's own prefixes (the filter must then
    have one: a string or a :class:`NodeSelection` with ``prefixes``); a string
    strips that prefix. A name that starts with several of the prefixes loses the
    longest one.

    Raises:
        ValueError: If ``strip_prefix=True`` with a filter that has no prefix, or
            stripping leaves an empty name or gives two nodes the same name (the
            message lists them).
    """
    if strip_prefix is None or strip_prefix is False:
        return list(names)
    if strip_prefix is True:
        prefixes = as_node_selection(node_filter).prefixes
        if not prefixes:
            raise ValueError(
                "strip_prefix=True strips the node filter's prefix; with a list of "
                "nodes, pass the prefix to strip as a string."
            )
    else:
        prefixes = (strip_prefix,)
    by_length = sorted(prefixes, key=len, reverse=True)

    def strip(name: str) -> str:
        for p in by_length:
            if name.startswith(p):
                return name[len(p) :]
        return name

    out = [strip(n) for n in names]
    sources: Dict[str, List[str]] = {}
    for old, new in zip(names, out):
        sources.setdefault(new, []).append(old)
    empty = [old for old, new in zip(names, out) if not new]
    repeated = {new: olds for new, olds in sources.items() if new and len(olds) > 1}
    if empty or repeated:
        shown = ", ".join(f"{new!r} <- {olds}" for new, olds in repeated.items())
        parts = []
        if repeated:
            parts.append(f"gives several nodes the same name: {shown}")
        if empty:
            parts.append(f"leaves an empty name for {empty}")
        raise ValueError(
            f"Stripping {list(prefixes) if len(prefixes) > 1 else prefixes[0]!r} "
            f"{' and '.join(parts)}. Keep the prefixes (no strip_prefix), or select "
            "groups whose stripped names do not collide."
        )
    return out


def restrict_skeleton(
    skeleton, keep: Sequence[str], rename: Optional[Dict[str, str]] = None
):
    """A copy of ``skeleton`` on the ``keep`` nodes (in that order).

    Edges and symmetries whose two nodes are both kept survive; ``rename`` maps
    old to new node names.
    """
    import sleap_io as sio

    rename = rename or {}
    kept = set(keep)

    def new(n):
        return rename.get(n, n)

    edges = [
        (new(e.source.name), new(e.destination.name))
        for e in skeleton.edges
        if e.source.name in kept and e.destination.name in kept
    ]
    symmetries = []
    for sym in skeleton.symmetries:
        a, b = (n.name for n in sym.nodes)
        if a in kept and b in kept:
            symmetries.append((new(a), new(b)))
    return sio.Skeleton(
        nodes=[new(n) for n in keep],
        edges=edges,
        symmetries=symmetries,
        name=skeleton.name,
    )


def check_flip_partners(skeleton, keep: Sequence[str]) -> None:
    """Flip-test needs both nodes of every symmetric pair with a kept node.

    The mirrored pass reads a node's left/right partner channel; a dropped
    partner's channel is not computed.

    Raises:
        ValueError: If a kept node's symmetric partner is not kept.
    """
    kept = set(keep)
    missing = []
    for sym in skeleton.symmetries:
        a, b = (n.name for n in sym.nodes)
        if (a in kept) != (b in kept):
            missing.append((a, b))
    if missing:
        raise ValueError(
            "flip_test needs the symmetric partner of every kept node; add them to "
            f"the node filter or turn flip_test off. Unpaired: {missing}."
        )


def slice_head_conv(model: nn.Module, head_name: str, idx: Sequence[int]) -> nn.Conv2d:
    """Keep only the ``idx`` output channels of a head's output convolution.

    ``model`` is a :class:`~sleap_nn.architectures.model.Model`; the head's layer is
    ``Sequential({head_name: Sequential(Conv2d, activation)})`` (see
    :meth:`~sleap_nn.architectures.heads.Head.make_head`). The conv is replaced in
    place by one with the selected filters (same kernel, padding, dtype, device).

    Returns:
        The new convolution.

    Raises:
        ValueError: If the model has no such head.
    """
    for head, layer in zip(model.heads, model.head_layers):
        if head.name != head_name:
            continue
        block = getattr(layer, head_name)
        conv = block[0]
        from sleap_nn.architectures.heads import CosineConv2d

        if isinstance(conv, CosineConv2d):
            sel = torch.as_tensor(
                list(idx), dtype=torch.long, device=conv.weight.device
            )
            new = CosineConv2d(
                in_channels=conv.in_channels,
                out_channels=len(idx),
                kernel_size=conv.kernel_size[0],
                eps=conv.eps,
            ).to(device=conv.weight.device, dtype=conv.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(conv.weight.index_select(0, sel))
                new.bias.copy_(conv.bias.index_select(0, sel))
                new.scale.copy_(conv.scale.index_select(0, sel))
            new.train(conv.training)
            block[0] = new
            return new
        if not isinstance(conv, nn.Conv2d):
            raise ValueError(f"{head_name} does not end in a Conv2d: {block}.")
        sel = torch.as_tensor(list(idx), dtype=torch.long, device=conv.weight.device)
        new = nn.Conv2d(
            conv.in_channels,
            len(idx),
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        with torch.no_grad():
            new.weight.copy_(conv.weight.index_select(0, sel))
            if conv.bias is not None:
                new.bias.copy_(conv.bias.index_select(0, sel))
        new.train(conv.training)
        block[0] = new
        return new
    raise ValueError(f"The model has no {head_name}.")


def slice_model_nodes(model: nn.Module, model_type: str, idx: Sequence[int]) -> None:
    """Keep only the ``idx`` nodes of a model's confidence-map head, in place.

    Slices the head's output convolution (:func:`slice_head_conv`; a
    :class:`~sleap_nn.architectures.heads.CosineConv2d` keeps its weight, bias and
    scale rows) and, for a ``centered_instance`` model with auxiliary heads
    (``probpose_head``, ``imcorr_head``, ``chirality_flip_idx``), updates their
    per-node parameters and channel metadata to match ``idx``.

    Raises:
        ValueError: If ``model`` has ``chirality_view_factored=True`` and ``idx``
            keeps one node of a bilateral pair while dropping its partner.
    """
    from sleap_nn.architectures.model import Model

    if getattr(model, "simcc_head", None) is not None:
        raise ValueError(
            "The node filter slices a confidence-map head, which a SimCC model "
            "(vit_decoder 'simcc_*') does not have."
        )
    if (
        isinstance(model, Model)
        and getattr(model, "chirality_view_factored", False)
        and getattr(model, "chirality_flip_idx", None) is not None
    ):
        old_flip = model.chirality_flip_idx.tolist()
        kept_set = {int(old_i) for old_i in idx}
        unpaired = [
            (int(old_i), old_flip[int(old_i)])
            for old_i in idx
            if old_flip[int(old_i)] != int(old_i)
            and old_flip[int(old_i)] not in kept_set
        ]
        if unpaired:
            raise ValueError(
                "chirality_view_factored=True requires both nodes of every kept "
                f"bilateral pair; unpaired channel indices: {unpaired}."
            )

    slice_head_conv(model, NODE_FILTER_HEADS[model_type], idx)
    if isinstance(model, Model):
        if model.probpose_head is not None:
            model.probpose_head.slice_nodes(idx)
        if getattr(model, "imcorr_head", None) is not None:
            model.imcorr_head.slice_nodes(idx)
        if getattr(model, "chirality_flip_idx", None) is not None:
            old_flip = model.chirality_flip_idx.tolist()
            old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(idx)}
            new_flip = [
                old_to_new.get(old_flip[int(old_i)], new_i)
                for new_i, old_i in enumerate(idx)
            ]
            model.register_buffer(
                "chirality_flip_idx",
                torch.as_tensor(
                    new_flip,
                    dtype=torch.long,
                    device=model.chirality_flip_idx.device,
                ),
                persistent=False,
            )


def _head_target(assets, model_types: Sequence[str]) -> Tuple[str, nn.Module, object]:
    """``(model_type, lightning module, its confmaps head config)`` to filter."""
    if "centered_instance" in model_types:
        peaks = getattr(assets.inference_model, "instance_peaks", None)
        module = getattr(peaks, "torch_model", None)
        if module is None:
            raise ValueError("The node filter needs a centered_instance model.")
        cfg = assets.confmap_config.model_config.head_configs.centered_instance
        return "centered_instance", module, cfg.confmaps
    if "single_instance" in model_types:
        cfg = assets.confmap_config.model_config.head_configs.single_instance
        return "single_instance", assets.inference_model.torch_model, cfg.confmaps
    raise ValueError(
        "The node filter is implemented for single_instance and centered_instance "
        f"models only; detected types: {list(model_types)}."
    )


def apply_node_filter(
    assets,
    model_types: Sequence[str],
    node_filter: NodeFilter,
    strip_prefix: Union[bool, str, None] = None,
) -> List[str]:
    """Restrict loaded inference assets to some confmap channels, in place.

    Slices the confmap head's output conv (:func:`slice_head_conv`) or, for an
    exported network standing in for the checkpoint, has it keep the selected
    channels of its outputs (:meth:`ExportedNetwork.select_nodes
    <sleap_nn.inference.exported_network.ExportedNetwork.select_nodes>`); restricts
    ``assets.skeletons[0]`` (:func:`restrict_skeleton`; renamed by
    ``strip_prefix``), updates the head config's ``part_names`` and the head's own,
    and recomputes the flip-test channel permutation for the kept nodes.

    Args:
        assets: :class:`~sleap_nn.inference.loaders.LoadedAssets`.
        model_types: The detected model types.
        node_filter: A list of node names, or a string prefix.
        strip_prefix: ``True`` strips the filter's prefix from the output node
            names; a string strips that prefix; ``None``/``False`` keeps the
            model's names.

    Returns:
        The kept model node names (before ``strip_prefix``).
    """
    from sleap_nn.inference.loaders import _flip_test_idx

    from sleap_nn.inference.exported_network import ExportedNetwork

    model_type, module, head_cfg = _head_target(assets, model_types)
    exported = isinstance(module, ExportedNetwork)
    if not exported and not hasattr(module, "model"):
        raise ValueError(f"The node filter cannot slice a {type(module).__name__}.")
    skeleton = assets.skeletons[0]
    channels = list(head_cfg.part_names or skeleton.node_names)
    idx = resolve_node_filter(channels, node_filter)
    keep = [channels[i] for i in idx]
    out_names = output_names(keep, node_filter, strip_prefix)
    peaks = getattr(assets.inference_model, "instance_peaks", None)
    flip = bool(getattr(peaks, "flip_test", False))
    if flip:
        check_flip_partners(skeleton, keep)

    if exported:
        # The graph cannot be sliced: it runs whole and keeps the selected
        # channels of its outputs (after its left/right swap).
        _check_exported_channels(module, channels)
        module.select_nodes(idx)
    else:
        slice_model_nodes(module.model, model_type, idx)
        for head in module.model.heads:
            if head.name == NODE_FILTER_HEADS[model_type]:
                head.part_names = list(out_names)
    rename = dict(zip(keep, out_names))
    # Integer chirality references index the ORIGINAL channels: rewrite them as
    # kept names before part_names changes (as filter_training_config does).
    remap_chirality_head_config(head_cfg, channels, rename)
    head_cfg.part_names = list(out_names)
    if hasattr(module, "node_names"):
        module.node_names = list(out_names)
    missing = [n for n in keep if n not in skeleton.node_names]
    if missing:
        raise ValueError(f"Confmap channels {missing} are not skeleton nodes.")
    new_skeleton = restrict_skeleton(skeleton, keep, rename)
    assets.skeletons = [new_skeleton, *assets.skeletons[1:]]
    if flip:
        peaks.flip_idx = _flip_test_idx(new_skeleton, out_names)
    logger.info(
        f"Node filter: {len(keep)} of {len(channels)} confmap channels "
        f"({keep[:5]}{' ...' if len(keep) > 5 else ''})"
        + (f", written as {out_names[:5]}" if out_names != keep else "")
    )
    return keep


#: Exported model types whose per-node outputs a node filter can select:
#: ``topdown`` is a combined centroid + centered-instance graph.
EXPORTED_NODE_FILTER_TYPES = ("single_instance", "centered_instance", "topdown")


def _check_exported_channels(network, channels: Sequence[str]) -> None:
    """Refuse a selection when the graph's node count is not the config's.

    The channel names come from the training config exported with the graph; a
    graph with another channel count would be read under the wrong names.

    Raises:
        ValueError: If the export metadata's ``n_nodes`` differs from the
            number of channel names.
    """
    n = getattr(network, "graph_n_nodes", None)
    if n is not None and int(n) != len(channels):
        raise ValueError(
            f"{getattr(network, 'export_dir', 'The export')}: the graph has {n} "
            f"node channels but its training config names {len(channels)}; "
            "re-export the model before selecting nodes."
        )


def exported_channel_skeleton(export_dir, model_type: str) -> Tuple[Any, List[str]]:
    """The skeleton and confmap channel names of an export, for a node filter.

    Read from the training config written next to the graph by ``sleap-nn
    export`` (``training_config.yaml``, or ``training_config_centered_instance
    .yaml`` in a combined top-down bundle): its first skeleton (with its edges
    and symmetries) and the confmap head's ``part_names`` (else the skeleton's
    nodes), which are the graph's output channels in order.

    Raises:
        ValueError: If the model type has no per-node outputs to select, the
            export has no training config, the config has no skeleton, or the
            channel names are not skeleton nodes.
    """
    from pathlib import Path

    from omegaconf import OmegaConf

    from sleap_nn.config.utils import load_saved_config
    from sleap_nn.inference.utils import get_skeleton_from_config

    if model_type not in EXPORTED_NODE_FILTER_TYPES:
        raise ValueError(
            "Node selection on an exported model is implemented for "
            f"single_instance, centered_instance and combined top-down exports "
            f"only, not {model_type!r}."
        )
    export_dir = Path(export_dir)
    head_type = "centered_instance" if model_type == "topdown" else model_type
    candidates = (
        ["training_config_centered_instance.yaml", "training_config.yaml"]
        if model_type == "topdown"
        else ["training_config.yaml"]
    )
    cfg_path = next(
        (export_dir / c for c in candidates if (export_dir / c).exists()), None
    )
    if cfg_path is None:
        raise ValueError(
            f"{export_dir}: node selection needs the model's skeleton (node names, "
            f"edges, symmetries) from the training config exported with the graph "
            f"({' or '.join(candidates)}), which this export does not have. "
            "Re-export the model with `sleap-nn export`, or export it with the "
            "selection (`sleap-nn export --nodes/--node-prefix`)."
        )
    cfg = load_saved_config(cfg_path)
    skeleton_cfg = OmegaConf.select(cfg, "data_config.skeletons", default=None)
    skeletons = get_skeleton_from_config(skeleton_cfg) if skeleton_cfg else []
    if not skeletons:
        raise ValueError(
            f"{cfg_path} has no skeleton (data_config.skeletons); node selection "
            "cannot name the graph's output channels. Re-export the model."
        )
    skeleton = skeletons[0]
    part_names = OmegaConf.select(
        cfg, f"model_config.head_configs.{head_type}.confmaps.part_names", default=None
    )
    channels = list(part_names or skeleton.node_names)
    missing = [n for n in channels if n not in skeleton.node_names]
    if missing:
        raise ValueError(
            f"{cfg_path}: confmap channels {missing} are not skeleton nodes."
        )
    return skeleton, channels


def apply_exported_node_filter(
    layer,
    model_type: str,
    export_dir,
    node_filter: NodeFilter,
    strip_prefix: Union[bool, str, None] = None,
):
    """Restrict an exported model's predictions to some nodes.

    The graph runs whole; the selection keeps the chosen channels of every
    per-node output, so the kept nodes' coordinates and scores are exactly those
    of the unfiltered prediction of the same graph. Where it applies:

    - a graph that outputs confidence maps or refined peaks and runs inside the
      checkpoint pipeline (:class:`~sleap_nn.inference.exported_network.
      ExportedNetwork`): right after the graph and its host-side left/right swap,
      before host-side peak finding (:meth:`ExportedNetwork.select_nodes
      <sleap_nn.inference.exported_network.ExportedNetwork.select_nodes>`);
    - a graph with peak finding inside (the ``Exported*Layer`` adapters): on its
      ``peaks`` / ``peak_vals`` / ``confmaps`` outputs.

    Args:
        layer: The layer :meth:`Predictor.from_export_dir
            <sleap_nn.inference.predictor.Predictor.from_export_dir>` built.
        model_type: The export's model type.
        export_dir: The export directory (holding the pose model's config).
        node_filter: A list of node names, a string prefix, or a
            :class:`NodeSelection`.
        strip_prefix: As for :func:`apply_node_filter`.

    Returns:
        The restricted skeleton (renamed by ``strip_prefix``).

    Raises:
        ValueError: As for :func:`exported_channel_skeleton` and
            :func:`resolve_node_filter`, or if the layer has no per-node outputs
            to select.
    """
    from sleap_nn.inference.exported_network import ExportedNetwork

    skeleton, channels = exported_channel_skeleton(export_dir, model_type)
    idx = resolve_node_filter(channels, node_filter)
    keep = [channels[i] for i in idx]
    out_names = output_names(keep, node_filter, strip_prefix)

    target = getattr(layer, "centered_instance_layer", None)
    if target is None:
        target = layer
    network = getattr(getattr(target, "backend", None), "model", None)
    if isinstance(network, ExportedNetwork):
        _check_exported_channels(network, channels)
        network.select_nodes(idx)
    elif hasattr(target, "node_idx"):
        target.node_idx = list(idx)
    else:
        raise ValueError(
            f"Node selection is not implemented for a {type(target).__name__}."
        )
    new_skeleton = restrict_skeleton(skeleton, keep, dict(zip(keep, out_names)))
    logger.info(
        f"Node filter: {len(keep)} of {len(channels)} exported channels "
        f"({keep[:5]}{' ...' if len(keep) > 5 else ''})"
        + (f", written as {out_names[:5]}" if out_names != keep else "")
    )
    return new_skeleton


#: ``data_config.preprocessing`` keys whose entries may be indices into the
#: model's ``part_names`` (nested lists: alternatives, groups, midpoints).
INDEXED_NODE_LIST_KEYS = (
    "prompt_nodes",
    "prompt_edges",
    "prompt_symmetrize_pairs",
    "oriented_crop_anterior_indices",
    "oriented_crop_posterior_indices",
)


def _node_lists_by_name(cfg, part_names: Sequence[str]) -> None:
    """Replace node indices in :data:`INDEXED_NODE_LIST_KEYS` by their names.

    Raises:
        ValueError: If an index is out of range for ``part_names``.
    """
    pre = cfg.data_config.get("preprocessing", None)
    if pre is None:
        return

    def to_names(value, key):
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            if not 0 <= value < len(part_names):
                raise ValueError(
                    f"data_config.preprocessing.{key}: node index {value} is out of "
                    f"range for the model's {len(part_names)} part_names."
                )
            return str(part_names[value])
        if isinstance(value, (list, tuple)):
            return [to_names(v, key) for v in value]
        return value

    from omegaconf import OmegaConf

    for key in INDEXED_NODE_LIST_KEYS:
        value = pre.get(key, None)
        if value is None:
            continue
        plain = OmegaConf.to_container(value) if OmegaConf.is_config(value) else value
        pre[key] = to_names(plain, key)


def filter_training_config(
    cfg, model_type: str, node_filter: NodeFilter, strip_prefix=None
):
    """A copy of a training config restricted to a node filter's nodes.

    For export: the copy's confmap ``part_names`` and ``data_config.skeletons`` (the
    first skeleton, restricted with :func:`restrict_skeleton`) describe the sliced
    head, so the export metadata and the exported ``training_config`` agree with
    the network. Load the checkpoint with the ORIGINAL config (the checkpoint
    holds every channel), then :func:`slice_head_conv` with the returned indices.

    Node lists that may give nodes by index into ``part_names``
    (``prompt_nodes``, ``prompt_edges``, ``oriented_crop_anterior_indices``,
    ``oriented_crop_posterior_indices``) are rewritten with the names those
    indices had in the original ``part_names``, so they keep naming the same
    nodes. These nodes are model inputs (stage 1's keypoints, matched by name),
    so they stay valid when the filter drops their output channels.

    Returns:
        ``(filtered_cfg, channel_indices)``.

    Raises:
        ValueError: If ``model_type`` has no sliceable confmap head, or the filter
            selects nothing.
    """
    import yaml
    from omegaconf import OmegaConf
    from sleap_io.io.skeleton import SkeletonYAMLEncoder

    from sleap_nn.inference.utils import get_skeleton_from_config

    if model_type not in NODE_FILTER_HEADS:
        raise ValueError(
            "The node filter is implemented for single_instance and "
            f"centered_instance models only, not {model_type}."
        )
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    skeleton = get_skeleton_from_config(cfg.data_config.skeletons)[0]
    head_cfg = cfg.model_config.head_configs[model_type].confmaps
    channels = list(head_cfg.part_names or skeleton.node_names)
    _node_lists_by_name(cfg, channels)
    idx = resolve_node_filter(channels, node_filter)
    keep = [channels[i] for i in idx]
    out_names = output_names(keep, node_filter, strip_prefix)
    restricted = restrict_skeleton(skeleton, keep, dict(zip(keep, out_names)))
    # Stored as the trainer stores skeletons: the encoder's {name: skeleton}
    # entry with its name inside.
    encoded = yaml.safe_load(SkeletonYAMLEncoder().encode([restricted]))
    ((name, entry),) = encoded.items()
    entry["name"] = name
    skeletons = OmegaConf.to_container(cfg.data_config.skeletons)
    skeletons[0] = entry
    cfg.data_config.skeletons = skeletons
    head_cfg.part_names = list(out_names)
    rename = dict(zip(keep, out_names))
    anchor = head_cfg.get("anchor_part", None)
    if anchor is not None and anchor not in keep:
        # The anchor only places crops (stage 1 / GT centroids), which an export of
        # the crop network does not do; a dropped anchor has no channel to name.
        head_cfg.anchor_part = None
    elif anchor is not None:
        head_cfg.anchor_part = rename[anchor]

    remap_chirality_head_config(head_cfg, channels, rename)
    return cfg, idx


def remap_chirality_head_config(
    head_cfg,
    channels: Sequence[str],
    rename: Dict[str, str],
    strict_view_factored: bool = True,
) -> None:
    """Rewrite a confmap head config's chirality node references, in place.

    ``chirality_anterior_node``, ``chirality_posterior_node`` and
    ``chirality_bilateral_pairs`` may name nodes by name (full, or an unambiguous
    ``<prefix>/<leaf>`` leaf) or by index into the ORIGINAL ``channels``. After a
    node filter those indices would point at the wrong nodes, so every reference
    is resolved against ``channels`` and rewritten as its kept output name
    (``rename[channel]``); references to dropped nodes become ``None`` and pairs
    with a dropped node are removed.

    Args:
        head_cfg: The confmap head config (``DictConfig`` or attribute object).
        channels: The confmap channel names before filtering.
        rename: Kept channel name -> output name (after ``strip_prefix``).
        strict_view_factored: Raise if ``chirality_view_factored`` is set and a
            bilateral pair loses exactly one node. ``False`` drops such pairs.

    Raises:
        ValueError: On a ``bool`` or out-of-range index reference, or (with
            ``strict_view_factored``) a half-kept view-factored pair.
    """
    from omegaconf import OmegaConf

    channels = list(channels)
    channel_set = set(channels)
    short: Dict[str, List[str]] = {}
    for ch_name in channels:
        if "/" in ch_name:
            short.setdefault(ch_name.split("/", 1)[1], []).append(ch_name)

    def _resolve_head_node(ref):
        if isinstance(ref, bool):
            raise ValueError(
                f"Head node reference must be a name or index, got {ref!r}."
            )
        if isinstance(ref, int):
            if not 0 <= ref < len(channels):
                raise ValueError(
                    f"Node index {ref} is out of range for {len(channels)} part_names."
                )
            resolved = channels[ref]
        else:
            ref_s = str(ref)
            if ref_s in channel_set:
                resolved = ref_s
            else:
                hits = short.get(ref_s)
                resolved = hits[0] if hits and len(hits) == 1 else None
        return rename[resolved] if resolved is not None and resolved in rename else None

    def _get(key):
        if hasattr(head_cfg, "get"):
            return head_cfg.get(key, None)
        return getattr(head_cfg, key, None)

    for ch_key in ("chirality_anterior_node", "chirality_posterior_node"):
        val = _get(ch_key)
        if val is not None:
            setattr(head_cfg, ch_key, _resolve_head_node(val))
    ch_pairs = _get("chirality_bilateral_pairs")
    if ch_pairs is not None:
        plain_pairs = (
            OmegaConf.to_container(ch_pairs)
            if OmegaConf.is_config(ch_pairs)
            else ch_pairs
        )
        view_factored = bool(_get("chirality_view_factored") or False)
        kept_pairs = []
        unpaired = []
        for pair in plain_pairs:
            if len(pair) != 2:
                continue
            a = _resolve_head_node(pair[0])
            b = _resolve_head_node(pair[1])
            if (a is None) != (b is None):
                unpaired.append(list(pair))
            elif a is not None and b is not None:
                kept_pairs.append([a, b])
        if strict_view_factored and view_factored and unpaired:
            raise ValueError(
                "chirality_view_factored=True requires both nodes of every kept "
                f"bilateral pair; unpaired pairs: {unpaired}."
            )
        if kept_pairs:
            head_cfg.chirality_bilateral_pairs = kept_pairs
        else:
            head_cfg.chirality_bilateral_pairs = None
            if view_factored:
                head_cfg.chirality_view_factored = False
