"""Node-group loss weights and node-restricted hard keypoint mining in training."""

import pytest
import sleap_io as sio
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import default_collate

from sleap_nn.architectures.probpose import compute_probpose_loss
from sleap_nn.config.data_config import NodeGroupWeightsConfig
from sleap_nn.config.training_job_config import (
    TrainingJobConfig,
    config_without_unused_keys,
    verify_training_cfg,
)
from sleap_nn.data.custom_datasets import CenteredInstanceDataset
from sleap_nn.data.node_weights import NodeGroupWeighting
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)
from sleap_nn.training.losses import (
    compute_imcorr_loss,
    compute_weighted_mse_loss,
    compute_weighted_ohkm_loss,
    per_node_mse,
)


def _labels(minimal_instance, labeled_nodes=None):
    labels = sio.load_slp(minimal_instance)
    if labeled_nodes is not None:
        labels.provenance["labeled_nodes"] = labeled_nodes
    return labels


def _batch(minimal_instance, *labeled_nodes):
    """A collated centered-instance batch, two crops per labels file."""
    ds = CenteredInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=DictConfig(
            {"sigma": 1.5, "output_stride": 2, "anchor_part": None}
        ),
        crop_size=160,
        labels=[_labels(minimal_instance, nodes) for nodes in labeled_nodes],
    )
    return default_collate([ds[i] for i in range(len(ds))])


def _model(config, groups=None, mode="balanced", **mining):
    cfg = config.copy()
    if groups is not None:
        OmegaConf.update(
            cfg,
            "data_config.node_group_weights",
            {"mode": mode, "groups": groups},
            force_add=True,
        )
    for key, value in mining.items():
        OmegaConf.update(
            cfg,
            f"trainer_config.online_hard_keypoint_mining.{key}",
            value,
            force_add=True,
        )
    torch.manual_seed(0)
    model = LightningModel.get_lightning_model_from_config(cfg)
    logged = {}
    model.log = lambda name, value, **k: logged.__setitem__(name, value)
    return model, logged


def _step(model, batch):
    with torch.no_grad():
        return model.training_step(batch, 0)


def test_default_off(config, minimal_instance):
    """No option set: no grouping, no mining mask, the loss of release/0.4."""
    model, _ = _model(config)
    assert model.node_group_weighting is None
    assert model.ohkm_node_mask is None
    batch = _batch(minimal_instance, ["A"], None)
    w = batch["node_weights"].reshape(-1, 2)
    assert torch.equal(model._get_node_weights(batch, 2, torch.device("cpu")), w)
    with torch.no_grad():
        preds = model(batch["instance_image"])
    loss = _step(model, batch)
    y = batch["confidence_maps"].squeeze(1)
    assert torch.equal(loss, compute_weighted_mse_loss(preds, y, w))


def test_single_group_crops_give_todays_loss_bit_for_bit(config, minimal_instance):
    """Balanced weights on crops that each label one group change nothing."""
    batch = _batch(minimal_instance, ["A"], ["B"])
    ref, _ = _model(config, online_mining=True, min_hard_keypoints=1)
    expected = _step(ref, batch)
    for groups in ({"A": 0.5, "*": 0.5}, {"*": 1.0}, {"B": 0.2, "A": 0.8}):
        model, _ = _model(config, groups, online_mining=True, min_hard_keypoints=1)
        assert torch.equal(_step(model, batch), expected)


def test_fully_labeled_batch_single_group_is_unchanged(config, minimal_instance):
    """No `node_weights` in the batch and one group: plain MSE, bit for bit."""
    batch = _batch(minimal_instance, None)
    assert "node_weights" not in batch
    ref, _ = _model(config)
    model, _ = _model(config, {"*": 1.0})
    assert torch.equal(_step(model, batch), _step(ref, batch))


def test_balanced_two_groups_in_training_step(config, minimal_instance):
    batch = _batch(minimal_instance, None, ["A"])  # both nodes, then A only
    batch["node_weights"] = torch.ones(4, 1, 2)
    batch["node_weights"][2:, 0, 1] = 0.0
    model, logged = _model(config, {"A": 0.8, "*": 0.2})
    with torch.no_grad():
        preds = model(batch["instance_image"])
        loss = model.training_step(batch, 0)
        model.validation_step(batch, 0)
    y = batch["confidence_maps"].squeeze(1)
    w = torch.tensor([[1.6, 0.4], [1.6, 0.4], [1.0, 0.0], [1.0, 0.0]])
    mse = per_node_mse(preds, y)
    assert torch.allclose(loss, (w * mse).sum() / w.sum())
    assert torch.allclose(logged["val/loss"], loss)
    # Fixed mode: constant factors.
    model, _ = _model(config, {"A": 3.0, "*": 1.0}, mode="fixed")
    wf = batch["node_weights"].reshape(4, 2) * torch.tensor([3.0, 1.0])
    with torch.no_grad():
        assert torch.allclose(
            model.training_step(batch, 0), (wf * mse).sum() / wf.sum()
        )


def test_mining_restricted_to_prefix(config, minimal_instance):
    batch = _batch(minimal_instance, None)
    batch["node_weights"] = torch.ones(2, 1, 2)
    model, _ = _model(
        config,
        online_mining=True,
        min_hard_keypoints=2,
        loss_scale=5.0,
        node_prefixes="A",
    )
    assert model.ohkm_node_mask.tolist() == [True, False]
    with torch.no_grad():
        preds = model(batch["instance_image"])
        loss = model.training_step(batch, 0)
    y = batch["confidence_maps"].squeeze(1)
    mse = per_node_mse(preds, y)
    # MSE over both nodes; mining over node A only (min 2 is capped at 1).
    assert torch.allclose(loss, mse.mean() + 5.0 * mse[:, 0].mean())
    # A list of prefixes works too.
    model, _ = _model(config, online_mining=True, node_prefixes=["B", "A"])
    assert model.ohkm_node_mask.tolist() == [True, True]


@pytest.mark.parametrize(
    "update, match",
    [
        ({"node_prefixes": "Z"}, "No node name"),
        ({"node_prefixes": "A", "per_sample": False}, "per_sample"),
    ],
)
def test_mining_prefix_errors(config, update, match):
    with pytest.raises(ValueError, match=match):
        _model(config, online_mining=True, **update)


def test_node_groups_errors(config):
    with pytest.raises(ValueError, match="match no node group prefix"):
        _model(config, {"A": 1.0})
    cfg = config.copy()
    OmegaConf.update(
        cfg,
        "data_config.node_group_weights",
        {"mode": "balanced", "groups": {"*": 1.0}},
        force_add=True,
    )
    from sleap_nn.training.lightning_modules import _setup_node_group_options

    class _Centroid:
        model_type = "centroid"

    with pytest.raises(ValueError, match="model types"):
        _setup_node_group_options(_Centroid(), cfg)


def test_ohkm_never_picks_unlabeled_channels_in_a_wide_skeleton():
    """700 channels, 50-130 labeled per crop: unlabeled ones are never hard."""
    g = torch.Generator().manual_seed(0)
    b, c = 4, 700
    y = torch.zeros(b, c, 8, 8)
    y_pr = 0.05 * torch.rand(b, c, 8, 8, generator=g)
    w = torch.zeros(b, c)
    for i, n in enumerate([50, 80, 100, 130]):
        w[i, torch.randperm(c, generator=g)[:n]] = 1.0
    y_pr[w == 0] = 10.0  # unlabeled channels look extremely "hard"
    mse = per_node_mse(y_pr, y)
    for k in (1, 5, 200):
        loss = compute_weighted_ohkm_loss(
            y, y_pr, w, min_hard_keypoints=k, max_hard_keypoints=k, loss_scale=1.0
        )
        top = torch.where(w > 0, mse, -torch.inf).topk(k, dim=1).values
        kept = torch.minimum(torch.tensor(k), (w > 0).sum(1))
        expected = sum(top[i, : kept[i]].sum() for i in range(b)) / kept.sum()
        assert torch.allclose(loss, expected)
        assert loss < 1.0


def test_ohkm_node_mask_counts_only_masked_nodes():
    y = torch.zeros(1, 6, 4, 4)
    y_pr = torch.zeros(1, 6, 4, 4)
    for c, err in enumerate([0.1, 0.2, 0.3, 5.0, 6.0, 7.0]):
        y_pr[0, c] = err
    mask = torch.tensor([True, True, True, False, False, False])
    mse = per_node_mse(y_pr, y)[0]
    loss = compute_weighted_ohkm_loss(
        y, y_pr, None, min_hard_keypoints=2, hard_to_easy_ratio=100, node_mask=mask
    )
    # The two hardest masked nodes, not the much harder unmasked ones.
    assert torch.allclose(loss, 5.0 * (mse[1] + mse[2]) / 2)
    # Ratio threshold measured against the easiest MASKED node only.
    loss = compute_weighted_ohkm_loss(
        y, y_pr, None, min_hard_keypoints=1, hard_to_easy_ratio=3.0, node_mask=mask
    )
    assert torch.allclose(loss, 5.0 * (mse[1] + mse[2]) / 2)
    # max_hard_keypoints caps the masked count; no mask = previous behaviour.
    loss = compute_weighted_ohkm_loss(
        y, y_pr, None, min_hard_keypoints=3, max_hard_keypoints=1, node_mask=mask
    )
    assert torch.allclose(loss, 5.0 * mse[2])
    assert torch.equal(
        compute_weighted_ohkm_loss(y, y_pr, None, node_mask=None),
        compute_weighted_ohkm_loss(y, y_pr, None),
    )


def test_probpose_weights():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 5, 3, generator=g)
    targets = (torch.rand(3, 3, 5, generator=g) > 0.5).float()
    mask = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 0, 0, 0], [0, 1, 1, 1, 1.0]])
    ref, ref_m = compute_probpose_loss(logits, targets, mask)
    out, m = compute_probpose_loss(logits, targets, mask, weights=torch.ones(3, 5))
    assert torch.allclose(out, ref)
    assert torch.equal(m["in_crop_acc"], ref_m["in_crop_acc"])
    weighting = NodeGroupWeighting(
        ["s/a", "s/b", "o/c", "o/d", "o/e"], {"s/": 1, "*": 1}
    )
    w = weighting(mask)
    out, _ = compute_probpose_loss(logits, targets, mask, weights=w)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.transpose(1, 2), targets, reduction="none"
    )
    assert torch.allclose(out, (bce * (w * mask)[:, None]).sum() / (w.sum() * 3))


def test_imcorr_loss_unchanged_for_unit_weights_and_weighted_otherwise():
    g = torch.Generator().manual_seed(0)
    pred = 20 * torch.rand(2, 4, 2, generator=g)
    gt = 20 * torch.rand(2, 4, 2, generator=g)
    gt[0, 1] = float("nan")
    nw = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    loss, _ = compute_imcorr_loss(pred, gt, nw, (32, 32))
    err = torch.nn.functional.smooth_l1_loss(
        pred / 32, torch.nan_to_num(gt) / 32, beta=0.015, reduction="none"
    ).sum(-1)
    valid = torch.isfinite(gt).all(-1) & (nw > 0)
    old = (err * valid.float()).sum() / valid.float().sum()
    assert torch.equal(loss, old)
    wf = nw * torch.tensor([2.0, 1.0, 1.0, 1.0])
    loss, _ = compute_imcorr_loss(pred, gt, wf, (32, 32))
    lw = valid.float() * wf
    assert torch.allclose(loss, (err * lw).sum() / lw.sum())


def test_simcc_mining_weights():
    """SimCC mining ranks the in-crop labeled mask, restricted to the prefix."""

    class _Module:
        node_group_weighting = None
        ohkm_node_mask = None
        _get_node_weights = LightningModel._get_node_weights
        _simcc_ohkm_weights = TopDownCenteredInstanceLightningModule._simcc_ohkm_weights

    m = _Module()
    valid_w = torch.tensor([[1.0, 0.0, 1.0]])
    batch = {
        "instance": torch.tensor([[[[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]]]),
        "node_weights": torch.tensor([[[1.0, 0.0, 1.0]]]),
    }
    assert m._simcc_ohkm_weights(valid_w, batch, 3, (8, 8)) is valid_w
    m.node_group_weighting = NodeGroupWeighting(
        ["s/a", "o/b", "o/c"], {"s/": 1, "*": 3}
    )
    assert torch.equal(m._simcc_ohkm_weights(valid_w * 2.5, batch, 3, (8, 8)), valid_w)
    m.ohkm_node_mask = torch.tensor([True, False, False])
    assert torch.equal(
        m._simcc_ohkm_weights(valid_w, batch, 3, (8, 8)), torch.tensor([[1.0, 0, 0]])
    )


def test_config_keys_saved_only_when_set(config):
    cfg = OmegaConf.merge(OmegaConf.structured(TrainingJobConfig()), config)
    out = config_without_unused_keys(cfg)
    assert "node_group_weights" not in out.data_config
    assert "node_prefixes" not in out.trainer_config.online_hard_keypoint_mining
    yaml = """
    data_config:
      node_group_weights:
        mode: balanced
        groups:
          "A": 0.5
          "*": 0.5
    trainer_config:
      online_hard_keypoint_mining:
        online_mining: true
        node_prefixes: A
    """
    cfg = verify_training_cfg(OmegaConf.merge(config, OmegaConf.create(yaml)))
    assert dict(cfg.data_config.node_group_weights.groups) == {"A": 0.5, "*": 0.5}
    out = config_without_unused_keys(cfg)
    assert out.data_config.node_group_weights.mode == "balanced"
    assert out.trainer_config.online_hard_keypoint_mining.node_prefixes == "A"
    with pytest.raises(ValueError, match="> 0"):
        NodeGroupWeightsConfig(groups={"A": 0.0})
    with pytest.raises(ValueError, match="at least one"):
        NodeGroupWeightsConfig()
    with pytest.raises(ValueError):
        NodeGroupWeightsConfig(mode="equal", groups={"*": 1.0})
