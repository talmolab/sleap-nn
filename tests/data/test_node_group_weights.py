"""Tests for node-group loss weights (`sleap_nn.data.node_weights`)."""

import numpy as np
import pytest
import torch

from sleap_nn.data.node_weights import (
    NodeGroupWeighting,
    balanced_group_node_weights,
    fixed_group_node_weights,
    group_node_weights,
    node_prefix_mask,
    resolve_node_groups,
)

NAMES = ["shared/a", "shared/b", "shared/c", "x/1", "x/2", "y/1", "y/2", "y/3"]


def test_resolve_node_groups_prefix_and_catch_all():
    g = resolve_node_groups(NAMES, ["shared/", "*"])
    assert g.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    # Order of the groups is the order given; the catch-all can come first.
    g = resolve_node_groups(NAMES, ["*", "x/", "shared/"])
    assert g.tolist() == [2, 2, 2, 1, 1, 0, 0, 0]


def test_resolve_node_groups_longest_prefix_wins():
    names = ["head/ear", "head/nose", "head/ear_tip", "tail"]
    g = resolve_node_groups(names, ["head/", "head/ear", "*"])
    assert g.tolist() == [1, 0, 1, 2]


@pytest.mark.parametrize(
    "prefixes, match",
    [
        (["shared/", "x/"], "match no node group prefix"),
        ([], "at least one"),
        (["x/", "x/", "*"], "unique"),
    ],
)
def test_resolve_node_groups_errors(prefixes, match):
    with pytest.raises(ValueError, match=match):
        resolve_node_groups(NAMES, prefixes)


def _weights():
    # Row 0: shared + x labeled; row 1: shared only; row 2: y only;
    # row 3: shared (2 of 3) + y (1 of 3); row 4: nothing labeled.
    return torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [1, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )


def test_fixed_mode_multiplies_by_group_factor():
    w = _weights()
    gi = torch.from_numpy(resolve_node_groups(NAMES, ["shared/", "*"]))
    out = fixed_group_node_weights(w, gi, torch.tensor([2.0, 0.5]))
    factor = torch.tensor([2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert torch.equal(out, w * factor)
    assert torch.equal(
        group_node_weights(w, gi, torch.tensor([2.0, 0.5]), "fixed"), out
    )


def test_balanced_mode_splits_total_by_share():
    w = _weights()
    gi = torch.from_numpy(resolve_node_groups(NAMES, ["shared/", "*"]))
    out = balanced_group_node_weights(w, gi, torch.tensor([0.5, 0.5]))
    # Total weight per sample is unchanged.
    assert torch.allclose(out.sum(1), w.sum(1))
    # Row 0: 5 labeled, half on the 3 shared nodes, half on the 2 x nodes.
    assert torch.allclose(out[0, :3], torch.full((3,), 2.5 / 3))
    assert torch.allclose(out[0, 3:5], torch.full((2,), 2.5 / 2))
    assert torch.all(out[0, 5:] == 0)
    # Row 3: 3 labeled, shared gets 1.5 over 2 nodes, y gets 1.5 over 1 node.
    assert torch.allclose(out[3], torch.tensor([0.75, 0, 0.75, 0, 0, 0, 1.5, 0]))
    # Unlabeled nodes stay 0 and an empty sample stays empty.
    assert torch.all(out[w == 0] == 0)
    assert torch.all(out[4] == 0)


def test_balanced_single_group_sample_is_unchanged_bit_for_bit():
    w = _weights()
    gi = torch.from_numpy(resolve_node_groups(NAMES, ["shared/", "*"]))
    for shares in ([0.5, 0.5], [0.3, 0.7], [1.0, 3.0]):
        out = balanced_group_node_weights(w, gi, torch.tensor(shares))
        assert torch.equal(out[1], w[1])
        assert torch.equal(out[2], w[2])
    # Also with fractional incoming weights.
    wf = torch.rand(6, 8, generator=torch.Generator().manual_seed(0))
    wf[:, :3] = 0.0  # catch-all group only
    out = balanced_group_node_weights(wf, gi, torch.tensor([0.37, 0.63]))
    assert torch.equal(out, wf)


def test_balanced_masked_out_group_renormalizes_shares():
    """A group a sample does not label gives its share to the others."""
    w = _weights()
    gi = torch.from_numpy(resolve_node_groups(NAMES, ["shared/", "x/", "y/"]))
    shares = torch.tensor([0.5, 0.25, 0.25])
    out = balanced_group_node_weights(w, gi, shares)
    # Row 0 labels shared + x (y absent): shares 0.5 / 0.25 -> 2/3 and 1/3 of 5.
    assert torch.allclose(out[0, :3].sum(), torch.tensor(5 * 2 / 3))
    assert torch.allclose(out[0, 3:5].sum(), torch.tensor(5 * 1 / 3))
    # Row 3 labels shared + y (x absent): shares 0.5 / 0.25 of 3.
    assert torch.allclose(out[3, [0, 2]].sum(), torch.tensor(2.0))
    assert torch.allclose(out[3, 6], torch.tensor(1.0))


def test_balanced_partially_masked_group_spreads_over_labeled_nodes():
    """Inside a group, weight goes to its labeled nodes only, equally."""
    gi = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    w = torch.tensor([[1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    out = balanced_group_node_weights(w, gi, torch.tensor([1.0, 1.0]))
    assert torch.allclose(out, torch.tensor([[1.5, 0, 1.5, 0.75, 0.75, 0.75, 0.75]]))


def test_group_node_weights_bad_mode():
    with pytest.raises(ValueError, match="mode"):
        group_node_weights(torch.ones(1, 2), torch.tensor([0, 0]), torch.ones(1), "x")


def test_node_group_weighting_object():
    nw = NodeGroupWeighting(NAMES, {"shared/": 0.5, "*": 0.5})
    assert nw.n_nodes == len(NAMES)
    assert nw.group_index.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert "3 nodes" in nw.summary() and "5 nodes" in nw.summary()
    w = _weights()
    assert torch.equal(nw(w), balanced_group_node_weights(w, nw.group_index, nw.shares))
    # (B, 1, n) as collated from the datasets also works.
    assert torch.equal(nw(w[:, None]), nw(w))
    with pytest.raises(ValueError, match="> 0"):
        NodeGroupWeighting(NAMES, {"shared/": 0.0, "*": 1.0})
    with pytest.raises(ValueError, match="mode"):
        NodeGroupWeighting(NAMES, {"*": 1.0}, mode="equal")


def test_node_prefix_mask():
    assert node_prefix_mask(NAMES, "shared/").tolist() == [True] * 3 + [False] * 5
    assert node_prefix_mask(NAMES, ["x/", "y/1"]).tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="No node name"):
        node_prefix_mask(NAMES, "z/")


def test_balanced_after_left_right_swap():
    """Balancing after the channel permutation gives each channel its own group.

    Nodes 0/1 are a left/right pair split across groups (unusual, but not
    assumed away): after the swap, channel 0 carries node 1's weight and must get
    group 0's share; balancing before the swap would move group 1's share there.
    """
    from sleap_nn.training.lightning_modules import (
        LightningModel,
        TopDownCenteredInstanceLightningModule,
    )

    names = ["shared/L", "own/R", "shared/c", "own/d"]
    weighting = NodeGroupWeighting(names, {"shared/": 0.5, "*": 0.5})

    class _Module:
        node_group_weighting = weighting
        _chirality_flip_idx = [1, 0, 2, 3]
        _get_node_weights = LightningModel._get_node_weights
        _apply_view_factored_targets = (
            TopDownCenteredInstanceLightningModule._apply_view_factored_targets
        )

    m = _Module()
    raw = torch.tensor([[[1.0, 1.0, 1.0, 0.0]], [[1.0, 0.0, 1.0, 1.0]]])
    batch = {"node_weights": raw, "instance": torch.zeros(2, 1, 4, 2)}
    y = torch.zeros(2, 4, 3, 3)
    signed = torch.tensor([1.0, 1.0])  # both samples swapped
    _, swapped = m._apply_view_factored_targets(y, batch, signed, torch.device("cpu"))
    out = m._get_node_weights(swapped, 4, torch.device("cpu"))

    # Sample 1: raw [1, 0, 1, 1] -> swapped [0, 1, 1, 1]: channel 1 (own) now
    # labeled; shared = channel 2 alone gets 1.5, own = channels 1, 3 get 0.75.
    assert torch.allclose(out[1], torch.tensor([0.0, 0.75, 1.5, 0.75]))
    # Every row: shared channels hold half, own channels half.
    shared = torch.tensor([True, False, True, False])
    for row in out:
        assert torch.allclose(row[shared].sum(), row[~shared].sum())
    # Balancing before the swap would not keep the halves on sample 1.
    pre = weighting(raw[:, 0])[:, [1, 0, 2, 3]]
    assert not torch.allclose(pre[1, shared].sum(), pre[1, ~shared].sum())

    # group_weighted=False returns the swapped mask itself.
    assert torch.equal(
        m._get_node_weights(swapped, 4, torch.device("cpu"), group_weighted=False),
        swapped["node_weights"].reshape(2, 4),
    )


def test_get_node_weights_without_batch_weights():
    """A fully labeled batch (no `node_weights`) is weighted as all ones."""
    from sleap_nn.training.lightning_modules import LightningModel

    class _Module:
        node_group_weighting = None
        _get_node_weights = LightningModel._get_node_weights

    m = _Module()
    batch = {"instance_image": torch.zeros(3, 1, 1, 8, 8)}
    assert m._get_node_weights(batch, 4, torch.device("cpu")) is None
    m.node_group_weighting = NodeGroupWeighting(
        ["s/a", "o/b", "o/c", "o/d"], {"s/": 0.5, "*": 0.5}
    )
    out = m._get_node_weights(batch, 4, torch.device("cpu"))
    assert torch.allclose(out, torch.tensor([[2.0, 2 / 3, 2 / 3, 2 / 3]] * 3))
    # Another head width (e.g. a one-channel head) is left alone.
    assert m._get_node_weights(batch, 1, torch.device("cpu")) is None
    # Edge weights are never grouped.
    edge = {"edge_weights": torch.ones(3, 1, 2)}
    assert torch.equal(
        m._get_node_weights(edge, 4, torch.device("cpu"), weights_key="edge_weights"),
        torch.ones(3, 4),
    )
    assert np.isclose(float(out.sum()), 12.0)
