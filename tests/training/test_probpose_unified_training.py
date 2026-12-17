"""Tests for unified ProbPose [in_crop, visible, oob] training targets,
3-channel masks, per-file visibility supervision opt-out, and limb-selective
occluded-point exclusion.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.probpose import compute_probpose_loss
from sleap_nn.config.data_config import DataConfig, PreprocessingConfig
from sleap_nn.data.custom_datasets import (
    _check_warp_only_options,
    check_probpose_vis_ignore_files,
    resolve_probpose_vis_ignore,
)
from sleap_nn.data.topdown_warp import (
    BBoxCropSpec,
    WarpCenteredInstanceDataset,
    build_instance_table,
)
from sleap_nn.training.lightning_modules import TopDownCenteredInstanceLightningModule


def _make_dummy_labels(
    tmp_path,
    filename: str,
    pts_xy: np.ndarray,
    pts_vis: np.ndarray,
    pts_lab: np.ndarray,
    img_hw=(128, 128),
) -> sio.Labels:
    import cv2

    nodes = [
        "nose",
        "left_ear",
        "right_ear",
        "tail_base",
        "left_forepaw",
        "right_forepaw",
    ]
    skel = sio.Skeleton(
        nodes=nodes,
        symmetries=[("left_ear", "right_ear"), ("left_forepaw", "right_forepaw")],
    )
    img_path = tmp_path / f"{filename}.png"
    cv2.imwrite(str(img_path), np.zeros((img_hw[0], img_hw[1], 3), dtype=np.uint8))
    vid = sio.Video.from_filename([str(img_path)])
    inst = sio.Instance.from_numpy(np.asarray(pts_xy, dtype=np.float64), skeleton=skel)
    inst.points["visible"] = np.asarray(pts_vis, dtype=bool)
    inst.points["labeled"] = np.asarray(pts_lab, dtype=bool)
    lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[inst])
    lb = sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[skel])
    lb.provenance = {"filename": filename}
    return lb


def test_compute_probpose_loss_3ch_mask_and_backward_compat():
    B, K = 2, 4
    logits = torch.zeros((B, K, 3), dtype=torch.float32, requires_grad=True)
    targets = torch.tensor(
        [
            [[1, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0]],
            [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
        ],
        dtype=torch.float32,
    )
    mask_2d = torch.ones((B, K), dtype=torch.float32)
    loss_2d, m_2d = compute_probpose_loss(logits, targets, mask_2d)
    assert torch.isfinite(loss_2d)
    assert "vis_acc" in m_2d and "vis_bce" in m_2d

    # Mask channel 1 on sample 1; perturbing sample 1 channel-1 logits must not affect loss or grads.
    mask_3d = torch.ones((B, 3, K), dtype=torch.float32)
    mask_3d[1, 1, :] = 0.0
    logits_a = torch.randn((B, K, 3), dtype=torch.float32, requires_grad=True)
    logits_b = logits_a.detach().clone()
    logits_b[1, :, 1] = 100.0
    logits_b.requires_grad_(True)

    la, ma = compute_probpose_loss(logits_a, targets, mask_3d)
    lb, mb = compute_probpose_loss(logits_b, targets, mask_3d)
    assert torch.allclose(la, lb, atol=1e-6)
    assert torch.allclose(ma["vis_bce"], mb["vis_bce"], atol=1e-6)
    la.backward()
    assert torch.allclose(logits_a.grad[1, :, 1], torch.zeros(K))

    # Weighted 3-channel mask matches unweighted when weights are uniform.
    weights = torch.ones((B, K), dtype=torch.float32)
    lw, _ = compute_probpose_loss(logits_a.detach(), targets, mask_3d, weights=weights)
    assert torch.allclose(lw, la.detach(), atol=1e-6)

    with pytest.raises(ValueError, match="probpose mask must have shape"):
        compute_probpose_loss(logits, targets, torch.ones((B, 2, K)))


def test_warp_dataset_unified_probpose_and_limb_occ_exclusion(tmp_path):
    # nose (v=2), left_ear (v=1 occ), right_ear (nan_l1 human occ),
    # tail_base (nan_l0 masked bad GT), left_forepaw (v=1 occ excluded by *paw*),
    # right_forepaw (v=2).
    pts_xy = np.array(
        [
            [64.0, 40.0],
            [56.0, 48.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [52.0, 62.0],
            [76.0, 62.0],
        ],
        dtype=np.float64,
    )
    pts_vis = np.array([True, False, False, False, False, True])
    pts_lab = np.array([True, True, True, False, True, True])

    lb_human = _make_dummy_labels(
        tmp_path, "human_vis.train.slp", pts_xy, pts_vis, pts_lab
    )
    lb_3d = _make_dummy_labels(
        tmp_path,
        "reproj_3d.train.slp",
        pts_xy,
        np.array([True, True, False, False, True, True]),
        pts_lab,
    )

    check_probpose_vis_ignore_files(["reproj_3d.train.slp"], [lb_human, lb_3d])
    vis_ign = resolve_probpose_vis_ignore([lb_human, lb_3d], ["reproj_3d.train.slp"])
    assert vis_ign == [False, True]

    with pytest.raises(ValueError, match="match no training or validation file"):
        check_probpose_vis_ignore_files(["nonexistent.slp"], [lb_human, lb_3d])

    head_cfg = OmegaConf.create(
        dict(
            part_names=[
                "nose",
                "left_ear",
                "right_ear",
                "tail_base",
                "left_forepaw",
                "right_forepaw",
            ],
            anchor_part="nose",
            sigma=2.5,
            output_stride=4,
        )
    )
    ds = WarpCenteredInstanceDataset(
        labels=[lb_human, lb_3d],
        crop_size=(64, 64),
        confmap_head_config=head_cfg,
        bbox_crop=BBoxCropSpec(bbox_padding=20.0),
        apply_aug=False,
        supervise_occluded=True,
        supervise_occluded_exclude_nodes=["*paw*"],
        emit_probpose=True,
        probpose_vis_ignore=vis_ign,
        unlabeled_points="ignore",
    )

    s0 = ds[0]
    ppt = s0["probpose_targets"].numpy()  # (3, 6)
    ppm = s0["probpose_mask"].numpy()  # (3, 6)
    nw = s0["node_weights"].numpy()[0]  # (6,)
    kpts = s0["instance"].numpy()[0]  # (6, 2)

    # nose (idx 0): v=2 -> localized, in_crop=1, visible=1
    assert nw[0] == 1.0 and np.isfinite(kpts[0]).all()
    assert ppt[0, 0] == 1.0 and ppt[1, 0] == 1.0 and ppm[1, 0] == 1.0
    # left_ear (idx 1): v=1 occ, not matched by *paw* -> localized, visible=0, in_crop=1
    assert nw[1] == 1.0 and np.isfinite(kpts[1]).all()
    assert ppt[0, 1] == 1.0 and ppt[1, 1] == 0.0 and ppm[1, 1] == 1.0
    # right_ear (idx 2): nan_l1 human occluded -> supervise ONLY ch 1 (visible=0), mask ch 0 & 2
    assert nw[2] == 0.0 and np.isnan(kpts[2]).all()
    assert (
        ppt[1, 2] == 0.0 and ppm[0, 2] == 0.0 and ppm[1, 2] == 1.0 and ppm[2, 2] == 0.0
    )
    # tail_base (idx 3): nan_l0 masked bad GT -> all masks 0
    assert nw[3] == 0.0 and np.isnan(kpts[3]).all()
    assert ppm[:, 3].sum() == 0.0
    # left_forepaw (idx 4): v=1 occ excluded by *paw* -> no heatmap pull, ProbPose still supervised
    assert nw[4] == 0.0 and np.isnan(kpts[4]).all()
    assert (
        ppt[0, 4] == 1.0 and ppt[1, 4] == 0.0 and ppm[0, 4] == 1.0 and ppm[1, 4] == 1.0
    )

    # Sample 1: reproj_3d -> channel 1 masked everywhere, channels 0 & 2 intact
    s1 = ds[1]
    ppm1 = s1["probpose_mask"].numpy()
    assert ppm1[1].sum() == 0.0
    assert ppm1[0, 0] == 1.0 and ppm1[2, 0] == 1.0
    assert ppm1[:, 3].sum() == 0.0


def test_config_validation_probpose_vis_ignore_and_exclude_nodes():
    pre = PreprocessingConfig(probpose_vis_ignore_files=["dataset_a.train.slp"])
    assert pre.probpose_vis_ignore_files == ["dataset_a.train.slp"]
    with pytest.raises(ValueError, match="must be a list"):
        PreprocessingConfig(probpose_vis_ignore_files="dataset_a.train.slp")
    with pytest.raises(ValueError, match="non-empty file names"):
        PreprocessingConfig(probpose_vis_ignore_files=[""])

    dc = DataConfig(supervise_occluded_exclude_nodes=["*paw*"])
    assert dc.supervise_occluded_exclude_nodes == ["*paw*"]
    assert DataConfig().supervise_occluded_exclude_nodes is None
    # A bare string would be iterated per character, and "*" matches every node.
    with pytest.raises(ValueError, match="must be a list"):
        DataConfig(supervise_occluded_exclude_nodes="*paw*")
    for bad in ([""], [None], [3]):
        with pytest.raises(ValueError, match="non-empty node name patterns"):
            DataConfig(supervise_occluded_exclude_nodes=bad)


_NODES = ["nose", "left_ear", "right_ear", "tail_base", "left_forepaw", "right_forepaw"]


def _head_cfg():
    return OmegaConf.create(
        dict(part_names=list(_NODES), anchor_part="nose", sigma=2.5, output_stride=4)
    )


def test_build_instance_table_rejects_string_exclude_nodes(tmp_path):
    pts_xy = np.array(
        [[64, 40], [56, 48], [72, 48], [64, 80], [52, 62], [76, 62]], dtype=np.float64
    )
    lb = _make_dummy_labels(
        tmp_path, "dataset_a.train.slp", pts_xy, np.ones(6, bool), np.ones(6, bool)
    )
    with pytest.raises(ValueError, match="must be a list of node name patterns"):
        build_instance_table([lb], _NODES, supervise_occluded_exclude_nodes="*paw*")


def test_exclude_nodes_under_unlabeled_absent_emits_node_weights(tmp_path):
    # Fully labeled; only left_forepaw is occluded (v=1, finite coordinates).
    pts_xy = np.array(
        [[64, 40], [56, 48], [72, 48], [64, 80], [52, 62], [76, 62]], dtype=np.float64
    )
    vis = np.array([True, True, True, True, False, True])
    lb = _make_dummy_labels(
        tmp_path, "dataset_a.train.slp", pts_xy, vis, np.ones(6, bool)
    )
    kw = dict(
        crop_size=(64, 64),
        confmap_head_config=_head_cfg(),
        bbox_crop=BBoxCropSpec(bbox_padding=20.0),
        apply_aug=False,
        supervise_occluded=True,
        unlabeled_points="absent",
    )
    plain = WarpCenteredInstanceDataset(labels=[lb], **kw)
    # Every weight is 1: the plain loss, no `node_weights` in the samples.
    assert not plain.emit_node_weights
    assert "node_weights" not in plain[0]
    assert np.isfinite(plain[0]["instance"].numpy()[0, 4]).all()

    ds = WarpCenteredInstanceDataset(
        labels=[lb], supervise_occluded_exclude_nodes=["*PAW*"], **kw
    )
    # The exclusion zeroes a weight, so the weights must reach the loss.
    assert ds.emit_node_weights
    s = ds[0]
    nw = s["node_weights"].numpy()[0]
    np.testing.assert_array_equal(nw, [1, 1, 1, 1, 0, 1])
    assert np.isnan(s["instance"].numpy()[0, 4]).all()
    # The visible paw is not excluded.
    assert np.isfinite(s["instance"].numpy()[0, 5]).all()


def _warp_cfg(crop_pipeline="warp", probpose_head=True, **data):
    return OmegaConf.create(
        {
            "data_config": {
                "preprocessing": {
                    "crop_pipeline": crop_pipeline,
                    "probpose_vis_ignore_files": data.get("vis_ignore"),
                },
                "supervise_occluded_exclude_nodes": data.get("exclude"),
            },
            "model_config": {
                "head_configs": {
                    "centered_instance": {"confmaps": {"probpose_head": probpose_head}}
                }
            },
        }
    )


def test_warp_only_options_fail_fast_where_ignored():
    ok_vis = _warp_cfg(vis_ignore=["dataset_a.train.slp"], exclude=["*paw*"])
    _check_warp_only_options(ok_vis, "centered_instance")
    _check_warp_only_options(_warp_cfg(), "centered_instance")
    _check_warp_only_options(_warp_cfg(crop_pipeline="legacy"), "bottomup")

    with pytest.raises(ValueError, match="supervise_occluded_exclude_nodes"):
        _check_warp_only_options(_warp_cfg(exclude=["*paw*"]), "single_instance")
    with pytest.raises(ValueError, match="supervise_occluded_exclude_nodes"):
        _check_warp_only_options(
            _warp_cfg(crop_pipeline="legacy", exclude=["*paw*"]), "centered_instance"
        )
    with pytest.raises(ValueError, match="probpose_vis_ignore_files"):
        _check_warp_only_options(
            _warp_cfg(crop_pipeline="legacy", vis_ignore=["a"]), "centered_instance"
        )
    with pytest.raises(ValueError, match="probpose_vis_ignore_files"):
        _check_warp_only_options(_warp_cfg(vis_ignore=["a"]), "bottomup")
    with pytest.raises(ValueError, match="probpose_head: true"):
        _check_warp_only_options(
            _warp_cfg(probpose_head=False, vis_ignore=["a"]), "centered_instance"
        )


def test_probpose_loss_reports_raw_visible_sums():
    B, K = 2, 3
    logits = torch.tensor(
        [[[2.0, 2.0, -2.0]] * K, [[2.0, -2.0, -2.0]] * K], dtype=torch.float32
    )
    targets = torch.zeros((B, 3, K))
    targets[:, 1] = 1.0  # visible everywhere: sample 0 right, sample 1 wrong
    mask = torch.ones((B, 3, K))
    mask[1, 1] = 0.0  # sample 1's `visible` channel is unsupervised
    _, m = compute_probpose_loss(logits, targets, mask)
    assert float(m["vis_count"]) == K
    assert float(m["vis_correct"]) == K
    assert float(m["vis_acc"]) == pytest.approx(1.0)
    assert float(m["vis_bce_sum"]) / K == pytest.approx(float(m["vis_bce"]))

    mask[0, 1] = 0.0  # nothing supervises `visible`: the per-batch mean reads 0
    _, m0 = compute_probpose_loss(logits, targets, mask)
    assert float(m0["vis_count"]) == 0.0 and float(m0["vis_acc"]) == 0.0


class _LogStub:
    """The parts of the lightning module the ProbPose epoch pooling touches."""

    def __init__(self, has_head=True):
        self.model = SimpleNamespace(probpose_head=object() if has_head else None)
        self.device = torch.device("cpu")
        self.trainer = SimpleNamespace(world_size=1)
        self.logged = {}

    def log(self, key, value, **kwargs):
        assert kwargs["sync_dist"] is False
        self.logged[key] = value


def test_probpose_visible_metrics_pool_over_epoch():
    M = TopDownCenteredInstanceLightningModule
    stub = _LogStub()

    def batch(correct, bce_sum, count):
        return {
            "vis_correct": torch.tensor(float(correct)),
            "vis_bce_sum": torch.tensor(float(bce_sum)),
            "vis_count": torch.tensor(float(count)),
        }

    # A batch drawn only from an exempt file supervises no `visible` target and
    # must not drag the epoch accuracy towards 0 (a batch mean would give 0.5).
    M._accumulate_probpose_vis(stub, "val", batch(8, 2.0, 8))
    M._accumulate_probpose_vis(stub, "val", batch(0, 0.0, 0))
    M._log_epoch_probpose_vis(stub, "val")
    assert stub.logged["val/probpose_vis_acc"] == pytest.approx(1.0)
    assert stub.logged["val/probpose_vis_bce"] == pytest.approx(0.25)

    # Pooled over targets, not averaged over batches; train logs no BCE.
    M._accumulate_probpose_vis(stub, "train", batch(1, 1.0, 1))
    M._accumulate_probpose_vis(stub, "train", batch(1, 1.0, 3))
    M._log_epoch_probpose_vis(stub, "train")
    assert stub.logged["train/probpose_vis_acc"] == pytest.approx(0.5)
    assert "train/probpose_vis_bce" not in stub.logged

    # The sums reset each epoch; an epoch with no supervised target logs nothing.
    stub.logged.clear()
    M._accumulate_probpose_vis(stub, "val", batch(0, 0.0, 0))
    M._log_epoch_probpose_vis(stub, "val")
    M._log_epoch_probpose_vis(stub, "train")
    assert stub.logged == {}

    # No ProbPose head: nothing to log (and no collective).
    no_head = _LogStub(has_head=False)
    M._accumulate_probpose_vis(no_head, "val", batch(1, 1.0, 1))
    M._log_epoch_probpose_vis(no_head, "val")
    assert no_head.logged == {}


def test_view_factored_swap_permutes_3ch_probpose_mask():
    K = len(_NODES)
    flip_idx = [0, 2, 1, 3, 5, 4]
    stub = SimpleNamespace(_chirality_flip_idx=flip_idx)
    y = torch.arange(2 * K, dtype=torch.float32).reshape(2, K, 1, 1)
    ppt = torch.arange(2 * 3 * K, dtype=torch.float32).reshape(2, 3, K)
    ppm3 = torch.rand(2, 3, K)
    ppm2 = torch.rand(2, K)
    ch_signed = torch.tensor([1.0, -1.0])  # swap sample 0 only
    f = torch.tensor(flip_idx)

    for ppm in (ppm3, ppm2):
        batch = {"probpose_targets": ppt, "probpose_mask": ppm}
        y_out, out = (
            TopDownCenteredInstanceLightningModule._apply_view_factored_targets(
                stub, y, batch, ch_signed, torch.device("cpu")
            )
        )
        assert torch.equal(y_out[0], y[0, f]) and torch.equal(y_out[1], y[1])
        assert torch.equal(out["probpose_targets"][0], ppt[0][:, f])
        assert torch.equal(out["probpose_targets"][1], ppt[1])
        assert out["probpose_mask"].shape == ppm.shape
        assert torch.equal(out["probpose_mask"][0], ppm[0][..., f])
        assert torch.equal(out["probpose_mask"][1], ppm[1])


def _occluded_paws_labels(tmp_path):
    """Visible head and tail; both forepaws occluded (v=1) far below the body."""
    pts_xy = np.array(
        [[64, 30], [56, 36], [72, 36], [64, 60], [30, 120], [100, 124]],
        dtype=np.float64,
    )
    vis = np.array([True, True, True, True, False, False])
    return _make_dummy_labels(
        tmp_path, "paws.train.slp", pts_xy, vis, np.ones(6, bool), img_hw=(160, 160)
    )


def test_node_loss_mask_off_keeps_unsupervised_occluded_points_absent(tmp_path):
    """`node_loss_mask: false` + `supervise_occluded: false` + ProbPose: occluded
    points train as absent (no Gaussian), as in 0.4.0a5, while ProbPose still
    gets their in-crop / out-of-crop targets. Excluding nodes
    needs the mask, so it is refused without it."""
    lb = _occluded_paws_labels(tmp_path)
    common = dict(
        labels=[lb],
        crop_size=(64, 64),
        confmap_head_config=_head_cfg(),
        bbox_crop=BBoxCropSpec(bbox_padding=4.0),
        apply_aug=False,
        node_loss_mask=False,
    )
    s = WarpCenteredInstanceDataset(
        supervise_occluded=False, emit_probpose=True, **common
    )[0]
    kpts = s["instance"].numpy()[0]
    assert np.isnan(kpts[4:]).all() and np.isfinite(kpts[:4]).all()
    assert "node_weights" not in s  # every node trained; the paws as absent
    ppt, ppm = s["probpose_targets"].numpy(), s["probpose_mask"].numpy()
    # Located: in-crop / out-of-crop supervised (one of them set), not visible.
    assert (ppm[:, 4:] == 1).all()
    assert (ppt[0, 4:] + ppt[2, 4:]).tolist() == [1.0, 1.0]
    assert ppt[1, 4:].tolist() == [0.0, 0.0]

    with pytest.raises(ValueError, match="needs data_config.node_loss_mask: true"):
        WarpCenteredInstanceDataset(
            supervise_occluded_exclude_nodes=["*paw*"], emit_probpose=True, **common
        )


@pytest.mark.parametrize("emit_probpose", [False, True])
def test_exclude_nodes_keep_crop_box_and_filter_counts(tmp_path, emit_probpose):
    """Excluded occluded nodes lose only their localization loss: the crop box and
    the instance filter's counts still include them."""
    from sleap_nn.data.topdown_warp import InstanceFilter

    lb = _occluded_paws_labels(tmp_path)
    kw = dict(emit_probpose=emit_probpose, instance_filter=InstanceFilter(6))
    base = build_instance_table([lb], _NODES, **kw)
    excl = build_instance_table(
        [lb], _NODES, supervise_occluded_exclude_nodes=["*paw*"], **kw
    )
    assert len(excl) == len(base) == 1
    np.testing.assert_array_equal(excl.box, base.box)
    assert base.box[0].tolist() == [30.0, 30.0, 100.0, 124.0]
    assert excl.weight[0].tolist() == [1, 1, 1, 1, 0, 0]


def test_exclude_nodes_warns_on_pattern_matching_no_node(tmp_path, monkeypatch):
    """A pattern that matches no node is reported once, not silently ignored."""
    from loguru import logger

    import sleap_nn.data.topdown_warp as tw

    monkeypatch.setattr(tw, "_WARNED_EXCLUDE_PATTERNS", set())
    lb = _occluded_paws_labels(tmp_path)
    msgs = []
    sink = logger.add(lambda m: msgs.append(m.record["message"]), level="WARNING")
    try:
        for _ in range(2):  # e.g. the train and val tables
            t = build_instance_table(
                [lb], _NODES, supervise_occluded_exclude_nodes=["paw", "*paw*"]
            )
    finally:
        logger.remove(sink)
    hits = [m for m in msgs if "supervise_occluded_exclude_nodes" in m]
    assert len(hits) == 1 and "['paw']" in hits[0]
    assert t.weight[0].tolist() == [1, 1, 1, 1, 0, 0]  # "*paw*" still applies
