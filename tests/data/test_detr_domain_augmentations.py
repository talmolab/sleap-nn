"""Unit tests for DETR domain augmentations.

Covers view-gated dihedral augmentations (including negative frames),
keypoint L/R symmetry swap exactness, red-light/IR photometric randomization,
and positive/negative-balanced translucent occlusion augmentations.
"""

from __future__ import annotations

import numpy as np
import torch

from sleap_nn.config.data_config import DetrAugmentationConfig, IntensityConfig
from sleap_nn.data.custom_datasets import DetrBBoxDataset
from sleap_nn.data.detr_augmentation import (
    apply_translucent_shelter_or_jacket,
    detr_train_transform,
    hflip,
    mirror_order,
    rot90,
    vflip,
)
from sleap_nn.data.photometric_extra import ExtraPhotometric


def _make_synthetic_frame_with_box_and_4kpt():
    """Create a synthetic frame with 4 colored keypoint markers and a bounding box."""
    H, W = 64, 96
    img = torch.zeros((1, 3, H, W), dtype=torch.uint8)
    # Subject facing UP (-y): nose=(40, 15), left_ear=(32, 22), right_ear=(48, 22), tail_base=(40, 45)
    # Dorsal chirality cross product: (nose - tb) x (le - re) = (0, -30) x (-16, 0) = -480 (< 0)
    kpts_xy = np.array(
        [
            [40.0, 15.0],  # 0: nose
            [32.0, 22.0],  # 1: left_ear
            [48.0, 22.0],  # 2: right_ear
            [40.0, 45.0],  # 3: tail_base
        ],
        dtype=np.float32,
    )
    sigs = [
        (255, 10, 10),  # nose = red
        (10, 255, 10),  # left_ear = green
        (10, 10, 255),  # right_ear = blue
        (255, 255, 10),  # tail_base = yellow
    ]
    for (x, y), rgb in zip(kpts_xy, sigs):
        img[0, 0, int(y), int(x)] = rgb[0]
        img[0, 1, int(y), int(x)] = rgb[1]
        img[0, 2, int(y), int(x)] = rgb[2]

    boxes = torch.tensor([[28.0, 12.0, 52.0, 48.0]], dtype=torch.float32)
    weights = np.array([1.0, 0.8, 0.6, 1.0], dtype=np.float32)
    pts = torch.from_numpy(np.concatenate([kpts_xy, weights[:, None]], axis=-1))[None]
    return img, boxes, pts, sigs


def _signed_chirality(pts_4: torch.Tensor) -> float:
    """2D cross product (nose - tail_base) x (left_ear - right_ear)."""
    nose = pts_4[0, 0, :2]
    le = pts_4[0, 1, :2]
    re = pts_4[0, 2, :2]
    tb = pts_4[0, 3, :2]
    vb = nose - tb
    ve = le - re
    return float(vb[0] * ve[1] - vb[1] * ve[0])


def test_hflip_vflip_rot90_box_kpt_and_chirality_exactness():
    """Verify exact pixel, box, and L/R chirality parity under hflip, vflip, and rot90."""
    img, boxes, pts, sigs = _make_synthetic_frame_with_box_and_4kpt()
    order = mirror_order(4, [(1, 2)])  # swap left_ear (1) <-> right_ear (2)
    assert order == [0, 2, 1, 3]
    orig_ch = _signed_chirality(pts)
    assert orig_ch < 0  # dorsal

    # 1. hflip: box, keypoint pixels, weight swap, AND dorsal chirality preserved!
    im_h, b_h, p_h = hflip(img, boxes, pts, order=order)
    assert torch.allclose(b_h, torch.tensor([[96 - 52.0, 12.0, 96 - 28.0, 48.0]]))
    assert tuple(im_h[0, :, int(p_h[0, 0, 1]), int(p_h[0, 0, 0])].tolist()) == sigs[0]
    assert tuple(im_h[0, :, int(p_h[0, 1, 1]), int(p_h[0, 1, 0])].tolist()) == sigs[2]
    assert tuple(im_h[0, :, int(p_h[0, 2, 1]), int(p_h[0, 2, 0])].tolist()) == sigs[1]
    assert tuple(im_h[0, :, int(p_h[0, 3, 1]), int(p_h[0, 3, 0])].tolist()) == sigs[3]
    assert (
        abs(float(p_h[0, 1, 2]) - 0.6) < 1e-6 and abs(float(p_h[0, 2, 2]) - 0.8) < 1e-6
    )
    assert _signed_chirality(p_h) < 0

    # 2. vflip: box, keypoint pixels, weight swap, AND dorsal chirality preserved!
    im_v, b_v, p_v = vflip(img, boxes, pts, order=order)
    assert torch.allclose(b_v, torch.tensor([[28.0, 64 - 48.0, 52.0, 64 - 12.0]]))
    assert tuple(im_v[0, :, int(p_v[0, 0, 1]), int(p_v[0, 0, 0])].tolist()) == sigs[0]
    assert tuple(im_v[0, :, int(p_v[0, 1, 1]), int(p_v[0, 1, 0])].tolist()) == sigs[2]
    assert tuple(im_v[0, :, int(p_v[0, 2, 1]), int(p_v[0, 2, 0])].tolist()) == sigs[1]
    assert tuple(im_v[0, :, int(p_v[0, 3, 1]), int(p_v[0, 3, 0])].tolist()) == sigs[3]
    assert (
        abs(float(p_v[0, 1, 2]) - 0.6) < 1e-6 and abs(float(p_v[0, 2, 2]) - 0.8) < 1e-6
    )
    assert _signed_chirality(p_v) < 0

    # 3. hflip + vflip = 180 deg rotation -> double swap restores original ear slots!
    im_hv, b_hv, p_hv = vflip(im_h, b_h, p_h, order=order)
    assert (
        tuple(im_hv[0, :, int(p_hv[0, 1, 1]), int(p_hv[0, 1, 0])].tolist()) == sigs[1]
    )
    assert (
        tuple(im_hv[0, :, int(p_hv[0, 2, 1]), int(p_hv[0, 2, 0])].tolist()) == sigs[2]
    )
    assert _signed_chirality(p_hv) < 0

    # 4. rot90 (CW and CCW): NO ear swap, pixels match 0.0 px error, boxes & chirality exact!
    for cw in (True, False):
        im_r, b_r, p_r = rot90(img, boxes, clockwise=cw, points=pts)
        assert im_r.shape == (1, 3, 96, 64)
        for k in range(4):
            rx, ry = int(round(float(p_r[0, k, 0]))), int(round(float(p_r[0, k, 1])))
            assert (
                tuple(im_r[0, :, ry, rx].tolist()) == sigs[k]
            ), f"rot90 cw={cw} k={k} mismatch"
            assert b_r[0, 0] <= rx <= b_r[0, 2] and b_r[0, 1] <= ry <= b_r[0, 3]
        assert _signed_chirality(p_r) < 0
        im4, b4, p4 = im_r, b_r, p_r
        for _ in range(3):
            im4, b4, p4 = rot90(im4, b4, clockwise=cw, points=p4)
        assert torch.equal(im4, img)
        assert torch.allclose(b4, boxes)
        assert torch.allclose(p4, pts)


def test_view_gated_dihedral_blocks_side_angled_and_allows_negative():
    """Verify dihedral view gating blocks side/angled views and supports negative views."""
    ds = object.__new__(DetrBBoxDataset)
    # Default allowed_views=[top, bottom] blocks side, angled, negative
    ds.detr_aug = {
        "vflip_p": 0.5,
        "rot90_p": 0.5,
        "dihedral_views": ["top", "bottom", "side", "angled", "negative"],
        "dihedral_allowed_views": ["top", "bottom"],
    }
    assert ds._allow_dihedral_for_file(0) is True  # top -> enabled
    assert ds._allow_dihedral_for_file(1) is True  # bottom -> enabled
    assert ds._allow_dihedral_for_file(2) is False  # side -> DISABLED
    assert ds._allow_dihedral_for_file(3) is False  # angled -> DISABLED
    assert (
        ds._allow_dihedral_for_file(4) is False
    )  # negative -> DISABLED unless allowed

    # Including "negative" in dihedral_allowed_views enables empty/negative frames
    # while keeping side/angled views disabled.
    ds.detr_aug["dihedral_allowed_views"] = ["top", "bottom", "negative"]
    assert ds._allow_dihedral_for_file(0) is True
    assert ds._allow_dihedral_for_file(1) is True
    assert ds._allow_dihedral_for_file(2) is False
    assert ds._allow_dihedral_for_file(3) is False
    assert ds._allow_dihedral_for_file(4) is True

    # Verify full 8-way dihedral transform (vflip + rot90) works cleanly on empty (0-box) negative frames!
    neg_img = torch.zeros((1, 3, 64, 96), dtype=torch.uint8)
    neg_img[0, :, 10, 20] = torch.tensor([200, 100, 50], dtype=torch.uint8)
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    empty_pts = torch.zeros((0, 4, 3), dtype=torch.float32)
    out_im, out_b, out_p = detr_train_transform(
        neg_img,
        empty_boxes,
        out_hw=(96, 96),
        mode="letterbox",
        crop_p=0.0,
        flip_p=0.0,
        vflip_p=1.0,
        rot90_p=1.0,
        zoom_out_p=0.0,
        points=empty_pts,
        flip_order=[0, 2, 1, 3],
    )
    assert out_im.shape == (1, 3, 96, 96)
    assert out_b.shape == (0, 4) and out_p.shape == (0, 4, 3)
    # Marker pixel must have moved from (y=10, x=20) under vflip + rot90 and remained non-zero!
    assert int(out_im[0, 0, 10, 20]) == 0
    assert int(out_im[0, 0].max()) == 200

    # Backwards-compatible default when dihedral_views is unset
    ds.detr_aug = {"vflip_p": 0.5, "rot90_p": 0.5}
    assert ds._allow_dihedral_for_file(0) is True
    assert ds._allow_dihedral_for_file(None) is True


def test_red_light_and_extra_photometric():
    """Verify red-light photometric config parsing and color channel shift behavior."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.structured(
        IntensityConfig(
            gray_p=0.25, red_light_p=0.15, gamma_min=0.75, gamma_max=1.35, gamma_p=0.4
        )
    )
    ep = ExtraPhotometric.from_intensity(cfg)
    assert ep.active and ep.red_light_p == 0.15

    ep_red = ExtraPhotometric(red_light_p=1.0)
    rng = np.random.default_rng(42)
    im = np.full((48, 64, 3), 160, dtype=np.uint8)
    red_dom_count = 0
    for _ in range(30):
        out = ep_red.color([im], rng)[0]
        assert out.shape == im.shape and out.dtype == np.uint8
        if (
            out[..., 0].mean() > 2.0 * out[..., 1].mean()
            and out[..., 0].mean() > 2.0 * out[..., 2].mean()
        ):
            red_dom_count += 1
    assert red_dom_count >= 12  # ~70% red-light cast


def test_translucent_shelter_and_fabric_band_balanced_on_pos_and_neg():
    """Verify pos/neg probability balancing and rendering for translucent occlusions."""
    # 1. Verify negative-frame probability balancing: min(1.0, 2.0 * p_occl)
    assert (
        abs(DetrBBoxDataset._effective_translucent_occl_p(0.08, n_boxes=2) - 0.08)
        < 1e-6
    )
    assert (
        abs(DetrBBoxDataset._effective_translucent_occl_p(0.08, n_boxes=0) - 0.16)
        < 1e-6
    )
    assert (
        abs(DetrBBoxDataset._effective_translucent_occl_p(0.70, n_boxes=0) - 1.0) < 1e-6
    )
    assert DetrBBoxDataset._effective_translucent_occl_p(0.0, n_boxes=0) == 0.0

    # 2. Verify BOTH shelter domes AND fabric bands render cleanly on positive frames
    img = torch.full((1, 3, 128, 160), 120, dtype=torch.uint8)
    boxes = torch.tensor([[40.0, 30.0, 100.0, 90.0]], dtype=torch.float32)
    rng = np.random.default_rng(7)
    for explicit_mode in ("shelter", "band", None):
        for _ in range(5):
            out = apply_translucent_shelter_or_jacket(
                img, boxes, alpha_range=(0.25, 0.58), rng=rng, mode=explicit_mode
            )
            assert out.shape == img.shape and out.dtype == img.dtype
            diff = (out.float() - img.float()).abs()
            assert float(diff.max()) > 5.0
            assert float(out.float().mean()) > 10.0

    # 3. Verify BOTH shelter domes AND fabric bands render cleanly on EMPTY (0-box) negative frames!
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    out_neg_dome = apply_translucent_shelter_or_jacket(
        img,
        empty_boxes,
        alpha_range=(0.25, 0.58),
        rng=np.random.default_rng(11),
        mode="shelter",
    )
    out_neg_band = apply_translucent_shelter_or_jacket(
        img,
        empty_boxes,
        alpha_range=(0.25, 0.58),
        rng=np.random.default_rng(11),
        mode="band",
    )
    assert out_neg_dome.shape == img.shape and out_neg_dome.dtype == img.dtype
    assert out_neg_band.shape == img.shape and out_neg_band.dtype == img.dtype
    assert float((out_neg_dome.float() - img.float()).abs().max()) > 5.0
    assert float((out_neg_band.float() - img.float()).abs().max()) > 5.0

    # 4. Statistical verification: random empty-frame draws fire BOTH shelter domes (~55%) AND
    # fabric bands (~45%)! (Fabric bands have higher alpha 0.55..0.90 & sharper narrow area vs
    # larger translucent domes; distinguish via affected pixel area & max delta!)
    rng_stat = np.random.default_rng(123)
    band_like = 0
    dome_like = 0
    for _ in range(80):
        out = apply_translucent_shelter_or_jacket(
            img, empty_boxes, alpha_range=(0.25, 0.58), rng=rng_stat
        )
        changed = (out.float() - img.float()).abs().max(dim=1).values > 3.0
        frac_area = float(changed.float().mean())
        assert frac_area > 0.001
        # Narrow bands cover small fraction (<3.5% of frame), domes cover larger area (>4.5% of frame)
        if frac_area < 0.035:
            band_like += 1
        elif frac_area > 0.045:
            dome_like += 1
    assert (
        band_like >= 15 and dome_like >= 20
    ), f"Expected both domes & bands on negatives, got dome={dome_like}, band={band_like}"


def test_detr_aug_config_schema():
    """Verify DetrAugmentationConfig stores view-gated dihedral and occlusion fields."""
    cfg = DetrAugmentationConfig(
        vflip_p=0.5,
        rot90_p=0.5,
        dihedral_views=["top", "side", "negative"],
        dihedral_allowed_views=["top", "bottom", "negative"],
        translucent_occl_p=0.08,
    )
    assert cfg.vflip_p == 0.5 and cfg.rot90_p == 0.5
    assert cfg.dihedral_views == ["top", "side", "negative"]
    assert cfg.dihedral_allowed_views == ["top", "bottom", "negative"]
    assert cfg.translucent_occl_p == 0.08


if __name__ == "__main__":
    test_hflip_vflip_rot90_box_kpt_and_chirality_exactness()
    test_view_gated_dihedral_blocks_side_angled_and_allows_negative()
    test_red_light_and_extra_photometric()
    test_translucent_shelter_and_fabric_band_balanced_on_pos_and_neg()
    test_detr_aug_config_schema()
    print("All domain augmentation tests passed.")
