"""Tests for unified ProbPose [in_crop, visible, oob] training targets,
3-channel masks, per-file visibility supervision opt-out, and limb-selective
occluded-point exclusion.
"""

from __future__ import annotations

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.probpose import compute_probpose_loss
from sleap_nn.config.data_config import DataConfig, PreprocessingConfig
from sleap_nn.data.custom_datasets import (
    check_probpose_vis_ignore_files,
    resolve_probpose_vis_ignore,
)
from sleap_nn.data.topdown_warp import BBoxCropSpec, WarpCenteredInstanceDataset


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
    pre = PreprocessingConfig(probpose_vis_ignore_files=["dannce.train.slp"])
    assert pre.probpose_vis_ignore_files == ["dannce.train.slp"]
    with pytest.raises(ValueError, match="must be a list"):
        PreprocessingConfig(probpose_vis_ignore_files="dannce.train.slp")
    with pytest.raises(ValueError, match="non-empty file names"):
        PreprocessingConfig(probpose_vis_ignore_files=[""])

    dc = DataConfig(supervise_occluded_exclude_nodes=["*paw*"])
    assert dc.supervise_occluded_exclude_nodes == ["*paw*"]
