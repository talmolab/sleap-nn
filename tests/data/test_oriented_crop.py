"""Oriented crops: the node-group rule, train/inference parity and dataset wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.config.model_config import CenteredInstanceConfMapsConfig
from sleap_nn.data.instance_cropping import BBoxCropSpec
from sleap_nn.data.oriented_crop import (
    OrientedCropSpec,
    apply_affine_points,
    crop_oriented_windows,
    oriented_crop_affine_np,
    oriented_crop_affines_torch,
)

cv2 = pytest.importorskip("cv2")

#: Front = mean of [f0] and the present members of [f1, f2]; back = b0.
SPEC = OrientedCropSpec.build(["f0", ["f1", "f2"]], ["b0"], [1.0, 1.3])


def test_build_and_errors():
    assert SPEC.nodes == ("f0", "f1", "f2", "b0")
    assert SPEC.front_groups == ((0,), (1, 2))
    assert SPEC.back_nodes == (3,)
    assert SPEC.front_scales == (1.0, 1.3)
    assert OrientedCropSpec.build(["f0"], "b0").front_scales == (1.0,)
    with pytest.raises(ValueError, match="oriented_crop_anterior_indices"):
        OrientedCropSpec.build([], ["b0"])
    with pytest.raises(ValueError, match="1 oriented_crop_anterior_indices groups"):
        OrientedCropSpec.build(["f0"], ["b0"], [1.0, 2.0])
    with pytest.raises(ValueError, match="> 0"):
        OrientedCropSpec.build(["f0"], ["b0"], [0.0])
    # Names are matched exactly or by their part after "/".
    assert SPEC.node_index(["v/b0", "x", "v/f1", "f0"]).tolist() == [3, 2, -1, 0]


def test_from_config():
    pre = {
        "oriented_crop": True,
        "oriented_crop_anterior_indices": ["f0", ["f1", "f2"]],
        "oriented_crop_anterior_scales": [1.0, 1.3],
        "oriented_crop_posterior_indices": ["b0"],
        "oriented_crop_anterior": 1.5,
    }
    cfg = OmegaConf.create({"data_config": {"preprocessing": pre}})
    spec = OrientedCropSpec.from_config(cfg)
    assert spec.front_groups == SPEC.front_groups and spec.anterior == 1.5
    cfg.data_config.preprocessing.oriented_crop = False
    assert OrientedCropSpec.from_config(cfg) is None
    cfg.data_config.preprocessing.oriented_crop = True
    cfg.data_config.preprocessing.oriented_crop_posterior_indices = None
    with pytest.raises(ValueError, match="oriented_crop_posterior_indices"):
        OrientedCropSpec.from_config(cfg)


def _pts(f0, f1, f2, b0):
    nan = [np.nan, np.nan]
    return np.array([p if p is not None else nan for p in (f0, f1, f2, b0)], float)


def test_group_rule_axis_and_scale():
    """Front = mean of present groups; length factor = mean of their factors."""
    box = np.array([0.0, 0.0, 100.0, 100.0])
    spec = OrientedCropSpec.build(
        ["f0", ["f1", "f2"]], ["b0"], [1.0, 1.3], min_scale_ratio=0.0
    )
    # Both groups present: front = mean(f0, mean(f1, f2)) = (60, 50).
    kp = _pts([70, 50], [50, 40], [50, 60], [10, 50])
    M, M_inv, fb, _ = oriented_crop_affine_np(box, kp, None, 64, spec)
    assert not fb
    # The axis points along +x: front lands right of back on the crop's mid row.
    front = M[:2, :2] @ [60.0, 50.0] + M[:2, 2]
    back = M[:2, :2] @ [10.0, 50.0] + M[:2, 2]
    assert front[0] > back[0] and abs(front[1] - back[1]) < 1e-9
    # Span = (anterior + posterior) * |front - back| * mean(1.0, 1.3).
    span = 64.0 / M[0, 0]
    assert span == pytest.approx((1.6 + 2.25) * 50.0 * 1.15)
    np.testing.assert_allclose(M @ M_inv, np.eye(3), atol=1e-12)

    # Only one member of the second group: it is the group's point.
    kp2 = _pts(None, [50, 40], None, [10, 50])
    M2, _, fb2, _ = oriented_crop_affine_np(box, kp2, None, 64, spec)
    assert not fb2
    span2 = 64.0 / np.hypot(M2[0, 0], M2[0, 1])
    assert span2 == pytest.approx((1.6 + 2.25) * np.hypot(40, 10) * 1.3)

    # No back point, or an axis that is too short: axis-aligned fallback.
    for kp3 in (_pts([70, 50], None, None, None), _pts([12, 50], None, None, [10, 50])):
        M3, _, fb3, _ = oriented_crop_affine_np(box, kp3, None, 64, spec)
        assert fb3 and M3[0, 1] == 0.0 and M3[1, 0] == 0.0

    # Low-visibility points are not used.
    vis = np.array([0.1, 0.1, 0.1, 0.9])
    assert oriented_crop_affine_np(box, kp, vis, 64, spec)[2]


@pytest.mark.parametrize("crop", [(64, 64), (96, 64), (64, 96)])
def test_numpy_torch_agree(crop):
    rng = np.random.default_rng(0)
    n = 200
    xy = rng.uniform(0, 200, (n, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(10, 120, (n, 2))], 1)
    kp = rng.uniform(0, 320, (n, 4, 2))
    kp[rng.random((n, 4)) < 0.3] = np.nan
    vis = rng.uniform(0, 1, (n, 4))
    M, M_inv, fb, corners = oriented_crop_affines_torch(
        torch.tensor(boxes), torch.tensor(kp), torch.tensor(vis), crop, SPEC
    )
    assert M.shape == (n, 2, 3) and corners.shape == (n, 4, 2)
    for i in range(n):
        a, a_inv, a_fb, _ = oriented_crop_affine_np(boxes[i], kp[i], vis[i], crop, SPEC)
        assert bool(fb[i]) == a_fb
        np.testing.assert_allclose(M[i].numpy(), a[:2], rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(M_inv[i].numpy(), a_inv[:2], rtol=1e-4, atol=1e-3)
    empty = oriented_crop_affines_torch(torch.zeros(0, 4), None, None, crop, SPEC)
    assert [t.shape[0] for t in empty] == [0, 0, 0, 0]


def test_portrait_crop_points_front_up():
    box = np.array([0.0, 0.0, 100.0, 100.0])
    kp = _pts([70, 50], None, None, [10, 50])
    M, _, fb, _ = oriented_crop_affine_np(box, kp, None, (96, 64), SPEC)
    assert not fb
    front = M[:2, :2] @ [70.0, 50.0] + M[:2, 2]
    back = M[:2, :2] @ [10.0, 50.0] + M[:2, 2]
    assert front[1] < back[1] and abs(front[0] - back[0]) < 1e-9


def test_grid_sample_crop_matches_warp_affine():
    """Inference crops (grid_sample) match training crops (cv2.warpAffine)."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (120, 160), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)  # smooth: bilinear rounding stays small
    boxes = torch.tensor([[20.0, 30.0, 110.0, 90.0], [60.0, 10.0, 150.0, 100.0]])
    kp = torch.tensor(
        [
            [[90.0, 40.0], [80, 50], [85, 60], [30.0, 80.0]],
            [[float("nan")] * 2, [140, 30], [130, 20], [70.0, 90.0]],
        ]
    )
    _, M_inv, fb, _ = oriented_crop_affines_torch(boxes, kp, None, (48, 64), SPEC)
    assert not fb.any()
    frames = torch.tensor(img, dtype=torch.float32)[None, None]
    crops = crop_oriented_windows(frames, M_inv, torch.tensor([0, 0]), (48, 64))
    for i in range(2):
        M, _, _, _ = oriented_crop_affine_np(
            boxes[i].numpy(), kp[i].numpy(), None, (48, 64), SPEC
        )
        ref = cv2.warpAffine(
            img, M[:2], (64, 48), flags=cv2.INTER_LINEAR, borderValue=0
        ).astype(np.float32)
        got = crops[i, 0].numpy()
        # cv2 interpolates with 1/32 px fixed-point weights: a few gray levels.
        diff = np.abs(got - ref)[2:-2, 2:-2]
        assert diff.max() <= 4.0 and diff.mean() < 0.5
    # Points map frame -> crop -> frame exactly.
    M_t, M_inv_t, _, _ = oriented_crop_affines_torch(boxes, kp, None, (48, 64), SPEC)
    there = apply_affine_points(kp.nan_to_num(5.0), M_t)
    back = apply_affine_points(there, M_inv_t)
    torch.testing.assert_close(back, kp.nan_to_num(5.0), atol=1e-3, rtol=0)


def _labels(tmp_path: Path):
    img_path = tmp_path / "frame0.png"
    cv2.imwrite(str(img_path), np.full((240, 240, 3), 100, dtype=np.uint8))
    sk = sio.Skeleton(nodes=["f0", "f1", "f2", "b0", "x"], symmetries=[("f1", "f2")])
    a = sio.Instance.from_numpy(
        np.array([[150, 60], [130, 50], [130, 70], [60, 60], [100, 60]], np.float32),
        skeleton=sk,
    )
    b = sio.Instance.from_numpy(
        np.array([[60, 170], [80, 160], [80, 180], [170, 170], [110, 170]], np.float32),
        skeleton=sk,
    )
    vid = sio.Video.from_filename([str(img_path)])
    lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[a, b])
    return sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[sk]), sk


def _dataset(labels, sk, **kw):
    from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset

    head = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )
    return WarpCenteredInstanceDataset(
        labels=[labels],
        crop_size=64,
        confmap_head_config=head,
        max_stride=16,
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.1),
        gpu_confmaps=True,
        oriented_crop=SPEC,
        **kw,
    )


def test_dataset_validation_sample_maps_back(tmp_path):
    from sleap_nn.training.lightning_modules import _bbox_crop_points_to_frame

    labels, sk = _labels(tmp_path)
    ds = _dataset(labels, sk)
    assert ds.table.oriented_kpts.shape == (2, 4, 2)
    for i in range(2):
        s = ds[i]
        assert s["crop_affine_inv"].shape == (1, 2, 3)
        k = s["instance"][0].numpy()
        # Front (f0) right of back (b0): the axis is +x in a square crop.
        assert k[0, 0] > k[3, 0] and abs(k[0, 1] - k[3, 1]) < 1e-3
        batch = {
            "crop_affine_inv": s["crop_affine_inv"][None],
            "input_scale": torch.ones(1),
            "eff_scale": torch.ones(1),
        }
        frame = _bbox_crop_points_to_frame(k, batch, 0)
        gt = ds.table.kpts[i]
        np.testing.assert_allclose(frame, gt, atol=1e-3)


def test_dataset_flip_mirrors_across_the_axis(tmp_path):
    labels, sk = _labels(tmp_path)
    plain = _dataset(labels, sk)[0]["instance"][0].numpy()
    ds = _dataset(
        labels,
        sk,
        apply_aug=True,
        return_flip=True,
        geometric_aug={
            "flip_p": 1.0,
            "rotation_p": 0.0,
            "scale_p": 0.0,
            "translate_p": 0.0,
        },
    )
    ds.oriented_crop = OrientedCropSpec.build(
        ["f0", ["f1", "f2"]], ["b0"], [1.0, 1.3], fallback_p=0.0, kpt_jitter=0.0
    )
    s = ds[0]
    assert s["flipped"] is True
    got = s["instance"][0].numpy()
    # A y-mirror of the oriented crop (x unchanged), with f1/f2 swapped back.
    expect = plain.copy()
    expect[:, 1] = 63.0 - expect[:, 1]
    expect = expect[ds.flip_idx]
    np.testing.assert_allclose(got, expect, atol=1e-3)


def test_nodes_by_index():
    names = ["f0", "f1", "f2", "b0"]
    by_index = OrientedCropSpec.build([0, [1, 2]], [3], [1.0, 1.3])
    assert by_index.nodes == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="bind"):
        by_index.node_index(names)
    assert by_index.bind(names) == SPEC
    assert (
        OrientedCropSpec.build([0, [1, 2]], [3], [1.0, 1.3], part_names=names) == SPEC
    )
    with pytest.raises(ValueError, match="out of range"):
        OrientedCropSpec.build([7], [3], part_names=names)
    cfg = OmegaConf.create(
        {
            "model_config": {
                "head_configs": {
                    "centered_instance": {"confmaps": {"part_names": names}}
                }
            },
            "data_config": {
                "preprocessing": {
                    "oriented_crop": True,
                    "oriented_crop_anterior_indices": [0, [1, 2]],
                    "oriented_crop_anterior_scales": [1.0, 1.3],
                    "oriented_crop_posterior_indices": [3],
                }
            },
        }
    )
    assert OrientedCropSpec.from_config(cfg) == SPEC


def _former_fixed_rule(box, kp, vis, crop, thr=0.25, ant=1.6, post=2.25):
    """The earlier fixed four-point rule, by position (for the reproduction test).

    Point 0 alone, or the mean of the present points 1 / 2, or their midpoint;
    length factors 1.0 / 1.3 / 1.15; back = point 3.
    """
    from sleap_nn.data.oriented_crop import _affine_from_frame

    ch, cw = crop
    bw, bh = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    long_s = max(bw, bh)
    ok = np.isfinite(kp).all(-1) & (vis >= thr)
    side = [kp[i] for i in (1, 2) if ok[i]]
    mid = (
        None if not side else (side[0] if len(side) == 1 else 0.5 * (side[0] + side[1]))
    )
    if ok[0] and mid is not None:
        head, k = 0.5 * (kp[0] + mid), 1.15
    elif ok[0]:
        head, k = kp[0], 1.0
    elif mid is not None:
        head, k = mid, 1.30
    else:
        return None
    if not ok[3]:
        return None
    dx, dy = head[0] - kp[3, 0], head[1] - kp[3, 1]
    L = float(np.hypot(dx, dy))
    if L < 0.25 * long_s or L <= 1e-6:
        return None
    L_eff = max(L * k, 0.55 * long_s)
    span_x = (ant + post) * L_eff
    span_y = span_x * ch / cw
    shift = 0.5 * (ant - post) * L_eff
    return _affine_from_frame(
        kp[3, 0] + shift * dx / L,
        kp[3, 1] + shift * dy / L,
        dx / L,
        dy / L,
        span_x,
        span_y,
        ch,
        cw,
    )[0]


def test_config_values_reproduce_the_former_fixed_rule():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(2000):
        xy = rng.uniform(0, 200, 2)
        box = np.concatenate([xy, xy + rng.uniform(20, 120, 2)])
        kp = rng.uniform(0, 320, (4, 2))
        vis = rng.uniform(0, 1, 4)
        kp[rng.random(4) < 0.2] = np.nan
        ref = _former_fixed_rule(box, kp, vis, (64, 64))
        M, _, fb, _ = oriented_crop_affine_np(box, kp, vis, (64, 64), SPEC)
        assert fb == (ref is None)
        if ref is not None:
            np.testing.assert_allclose(M, ref, rtol=1e-12, atol=1e-12)
            checked += 1
    assert checked > 200


def test_dataset_refuses_unknown_oriented_crop_nodes(tmp_path):
    from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset

    labels, sk = _labels(tmp_path)
    head = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )
    with pytest.raises(ValueError, match="oriented_crop_posterior_indices: 'qq' match"):
        WarpCenteredInstanceDataset(
            labels=[labels],
            crop_size=64,
            confmap_head_config=head,
            max_stride=16,
            bbox_crop=BBoxCropSpec(aspect="square", padding=0.1),
            gpu_confmaps=True,
            oriented_crop=OrientedCropSpec.build([["f1", "f2"], "qq"], ["b0"]),
        )
