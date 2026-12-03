"""Tests for oriented-crop & curve augmentations in ``sleap_nn.data.topdown_warp``.

Covers:
1. ``oriented_crop_heading_flip_180_p`` (180-deg oriented crop rotation and
   domain-agnostic prompt inversion/target-only zeroing).
2. ``oriented_crop_zero_target_prompt_on_fallback`` (zeros target prompt
   channels while preserving neighbour prompt channels on fallback crops).
3. ``distractor_curve_{p,width_min,width_max}`` (RGB, grayscale, and
   dual-resolution student+teacher crops).
4. ``curled_chain_warp_{p,amp}`` (exact invertible distal C1 bend on both
   portrait and landscape/square oriented crops with sub-pixel image/keypoint
   and prompt parity, skipped under dual-res teacher crops).
5. Default-off bit-for-bit invariance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

cv2 = pytest.importorskip("cv2")

from sleap_nn.architectures.prompt_adapter import (  # noqa: E402
    PromptAugConfig,
    PromptSpec,
    render_spatial_prompt_with_neighbors,
)
from sleap_nn.config.data_config import (
    GeometricConfig,
    PreprocessingConfig,
)  # noqa: E402
from sleap_nn.config.model_config import CenteredInstanceConfMapsConfig  # noqa: E402
from sleap_nn.data.instance_cropping import BBoxCropSpec  # noqa: E402
from sleap_nn.data.oriented_crop import OrientedCropSpec  # noqa: E402
from sleap_nn.data.topdown_warp import (  # noqa: E402
    TEACHER_IMAGE_KEY,
    WarpAug,
    WarpCenteredInstanceDataset,
    _apply_distal_bend_warp,
    _forward_distal_bend_points,
)

SPEC = OrientedCropSpec.build(
    ["f0", ["f1", "f2"]],
    ["b0"],
    [1.0, 1.3],
    fallback_p=0.0,
    kpt_jitter=0.0,
)

PROMPT_SPEC = PromptSpec.build(
    prompt_nodes=["f0", "f1", "f2", "b0"],
    prompt_edges=[[["f0", ["f1", "f2"]], "b0"]],
    neighbors=True,
)


def _two_instance_labels(tmp_path: Path, *, with_bright_dot_at=None):
    img = np.full((240, 240, 3), 40, dtype=np.uint8)
    if with_bright_dot_at is not None:
        x0, y0 = int(round(with_bright_dot_at[0])), int(round(with_bright_dot_at[1]))
        cv2.circle(img, (x0, y0), 3, (255, 255, 255), thickness=-1)
    img_path = tmp_path / "frame0.png"
    cv2.imwrite(str(img_path), img)
    sk = sio.Skeleton(
        nodes=["f0", "f1", "f2", "b0", "d1"],
        symmetries=[("f1", "f2")],
    )
    # Target instance pointing right (+x) near center, distal point d1 behind b0.
    inst0 = sio.Instance.from_numpy(
        np.array(
            [
                [150.0, 120.0],  # f0
                [135.0, 108.0],  # f1
                [135.0, 132.0],  # f2
                [100.0, 120.0],  # b0
                [65.0, 120.0],  # d1 (distal)
            ],
            dtype=np.float32,
        ),
        skeleton=sk,
    )
    # Nearby neighbour overlapping the crop window.
    inst1 = sio.Instance.from_numpy(
        np.array(
            [
                [160.0, 150.0],
                [148.0, 142.0],
                [148.0, 158.0],
                [120.0, 150.0],
                [95.0, 150.0],
            ],
            dtype=np.float32,
        ),
        skeleton=sk,
    )
    vid = sio.Video.from_filename([str(img_path)])
    lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[inst0, inst1])
    return sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[sk]), sk


def _make_dataset(labels, sk, *, crop_size=(96, 64), **kw):
    head = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )
    return WarpCenteredInstanceDataset(
        labels=[labels],
        crop_size=crop_size,
        confmap_head_config=head,
        max_stride=16,
        bbox_crop=BBoxCropSpec(aspect="square", padding=0.1),
        gpu_confmaps=True,
        ensure_rgb=True,
        **kw,
    )


def test_config_defaults_and_validators():
    pre = PreprocessingConfig()
    assert pre.oriented_crop_heading_flip_180_p == 0.0
    assert pre.oriented_crop_zero_target_prompt_on_fallback is False
    geo = GeometricConfig()
    assert geo.distractor_curve_p == 0.0
    assert geo.distractor_curve_width_min == 2
    assert geo.distractor_curve_width_max == 5
    assert geo.curled_chain_warp_p == 0.0
    assert geo.curled_chain_warp_amp == 0.14
    with pytest.raises(ValueError, match="distractor_curve_width_min"):
        GeometricConfig(distractor_curve_width_min=6, distractor_curve_width_max=3)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        PreprocessingConfig(oriented_crop_heading_flip_180_p=1.5)


def test_default_off_invariance(tmp_path):
    labels, sk = _two_instance_labels(tmp_path)
    zero_paug = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_p=0.0,
        single_corrupt_p=0.0,
        neighbor_dropout_p=0.0,
    )
    base_geo = {"rotation_p": 0.0, "scale_p": 0.0, "translate_p": 0.0, "flip_p": 0.0}
    explicit_off_geo = {
        **base_geo,
        "distractor_curve_p": 0.0,
        "curled_chain_warp_p": 0.0,
    }
    ds_a = _make_dataset(
        labels,
        sk,
        apply_aug=True,
        base_seed=7,
        geometric_aug=base_geo,
        oriented_crop=SPEC,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    ds_b = _make_dataset(
        labels,
        sk,
        apply_aug=True,
        base_seed=7,
        geometric_aug=explicit_off_geo,
        oriented_crop=OrientedCropSpec.build(
            ["f0", ["f1", "f2"]],
            ["b0"],
            [1.0, 1.3],
            fallback_p=0.0,
            kpt_jitter=0.0,
            zero_target_prompt_on_fallback=False,
            heading_flip_180_p=0.0,
        ),
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    sa, sb = ds_a[0], ds_b[0]
    for key in ("instance_image", "instance", "prompt_kpts", "prompt_vis"):
        torch.testing.assert_close(sa[key], sb[key], equal_nan=True)


def test_zero_target_prompt_on_fallback_preserves_neighbors(tmp_path):
    labels, sk = _two_instance_labels(tmp_path)
    zero_paug = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_p=0.0,
        single_corrupt_p=0.0,
        neighbor_dropout_p=0.0,
    )
    spec_zero_fb = OrientedCropSpec.build(
        ["f0", ["f1", "f2"]],
        ["b0"],
        [1.0, 1.3],
        fallback_p=1.0,
        kpt_jitter=0.0,
        zero_target_prompt_on_fallback=True,
    )
    ds = _make_dataset(
        labels,
        sk,
        apply_aug=True,
        base_seed=1,
        geometric_aug={
            "rotation_p": 0.0,
            "scale_p": 0.0,
            "translate_p": 0.0,
            "flip_p": 0.0,
        },
        oriented_crop=spec_zero_fb,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    s = ds[0]
    # Target prompt zeroed; neighbour prompt preserved.
    assert torch.isnan(s["prompt_kpts"]).all()
    assert float(s["prompt_vis"].sum()) == 0.0
    assert float(s["neighbor_prompt_vis"].sum()) > 0.0

    # Rendered spatial prompt has exact zeros on [:C_single] and non-zero on [C_single:].
    rendered = render_spatial_prompt_with_neighbors(
        s["prompt_kpts"].unsqueeze(0),
        s["prompt_vis"].unsqueeze(0),
        s["neighbor_prompt_kpts"].unsqueeze(0),
        s["neighbor_prompt_vis"].unsqueeze(0),
        (96, 64),
        sigma=8.0,
        edges=PROMPT_SPEC.edges,
    )
    c_single = PROMPT_SPEC.channels_per_instance
    assert rendered.shape == (1, 2 * c_single, 96, 64)
    assert float(rendered[:, :c_single].abs().max()) == 0.0
    assert float(rendered[:, c_single:].abs().max()) > 0.1

    # When flag is False (default), target prompt is NOT zeroed on fallback.
    spec_keep_fb = OrientedCropSpec.build(
        ["f0", ["f1", "f2"]],
        ["b0"],
        [1.0, 1.3],
        fallback_p=1.0,
        kpt_jitter=0.0,
        zero_target_prompt_on_fallback=False,
    )
    ds_keep = _make_dataset(
        labels,
        sk,
        apply_aug=True,
        base_seed=1,
        geometric_aug={
            "rotation_p": 0.0,
            "scale_p": 0.0,
            "translate_p": 0.0,
            "flip_p": 0.0,
        },
        oriented_crop=spec_keep_fb,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    s_keep = ds_keep[0]
    assert float(s_keep["prompt_vis"].sum()) > 0.0


def test_heading_flip_180_rotates_crop_and_handles_prompts(tmp_path):
    labels, sk = _two_instance_labels(tmp_path)
    zero_paug = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_p=0.0,
        single_corrupt_p=0.0,
        neighbor_dropout_p=0.0,
    )
    no_geom = {"rotation_p": 0.0, "scale_p": 0.0, "translate_p": 0.0, "flip_p": 0.0}
    ds_ref = _make_dataset(
        labels,
        sk,
        crop_size=(96, 64),
        apply_aug=True,
        base_seed=42,
        geometric_aug=no_geom,
        oriented_crop=SPEC,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    ref_k = ds_ref[0]["instance"][0].numpy()
    # Portrait oriented crop: front (0) is above back (3) => y_front < y_back.
    assert ref_k[0, 1] < ref_k[3, 1]

    spec_180 = OrientedCropSpec.build(
        ["f0", ["f1", "f2"]],
        ["b0"],
        [1.0, 1.3],
        fallback_p=0.0,
        kpt_jitter=0.0,
        heading_flip_180_p=1.0,
    )
    ds_180 = _make_dataset(
        labels,
        sk,
        crop_size=(96, 64),
        apply_aug=True,
        base_seed=42,
        geometric_aug=no_geom,
        oriented_crop=spec_180,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    # Domain-agnostic heading inversion permutation derived from OrientedCropSpec + symmetries:
    assert ds_180.prompt_heading_inv_idx.tolist() == [3, 2, 1, 0]

    saw_inverted = False
    saw_zeroed_with_neighbors = False
    for _ in range(30):
        s = ds_180[0]
        k = s["instance"][0].numpy()
        # 180-deg flip places front below back (y' = H - 1 - y, x' = W - 1 - x).
        np.testing.assert_allclose(k[:, 0], (64 - 1) - ref_k[:, 0], atol=1e-3)
        np.testing.assert_allclose(k[:, 1], (96 - 1) - ref_k[:, 1], atol=1e-3)
        if float(s["prompt_vis"].sum()) == 0.0:
            saw_zeroed_with_neighbors = saw_zeroed_with_neighbors or (
                float(s["neighbor_prompt_vis"].sum()) > 0.0
            )
        else:
            # Inverted target prompt swaps slot 0 <-> 3 and 1 <-> 2.
            np.testing.assert_allclose(s["prompt_kpts"].numpy()[0], k[3], atol=1e-3)
            np.testing.assert_allclose(s["prompt_kpts"].numpy()[3], k[0], atol=1e-3)
            saw_inverted = True
    assert saw_inverted and saw_zeroed_with_neighbors


def test_distractor_curve_rgb_gray_and_dual_res():
    aug_off = WarpAug.from_configs({"distractor_curve_p": 0.0}, None)
    aug_on = WarpAug.from_configs(
        {
            "distractor_curve_p": 1.0,
            "distractor_curve_width_min": 2,
            "distractor_curve_width_max": 5,
        },
        None,
    )
    rng = np.random.default_rng(0)
    rgb = np.full((64, 64, 3), 20, dtype=np.uint8)
    assert np.array_equal(aug_off.intensity(rgb, rng), rgb)

    out_rgb = aug_on.intensity(rgb, rng)
    assert out_rgb.shape == rgb.shape and out_rgb.dtype == np.uint8
    assert (out_rgb != rgb).any()

    gray = np.full((64, 64, 1), 20, dtype=np.uint8)
    out_gray = aug_on.intensity(gray, rng)
    assert out_gray.shape == gray.shape and out_gray.dtype == np.uint8
    assert (out_gray != gray).any()

    teacher_rgb = np.full((96, 96, 3), 20, dtype=np.uint8)
    s_out, t_out = aug_on.intensity(rgb, rng, teacher_rgb, np.random.default_rng(1))
    assert s_out.shape == (64, 64, 3) and t_out.shape == (96, 96, 3)
    assert (s_out != rgb).any() and (t_out != teacher_rgb).any()


@pytest.mark.parametrize("crop_size", [(96, 64), (64, 96)])
def test_curled_chain_warp_exact_image_and_keypoint_alignment(tmp_path, crop_size):
    # Place a bright marker right on distal node d1 = (65, 120) so we can verify
    # the warped pixel peak matches the warped keypoint coordinate analytically.
    labels, sk = _two_instance_labels(tmp_path, with_bright_dot_at=(65.0, 120.0))
    no_geom = {
        "rotation_p": 0.0,
        "scale_p": 0.0,
        "translate_p": 0.0,
        "flip_p": 0.0,
        "curled_chain_warp_p": 1.0,
        "curled_chain_warp_amp": 0.14,
    }
    zero_paug = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_p=0.0,
        single_corrupt_p=0.0,
        neighbor_dropout_p=0.0,
    )
    ds = _make_dataset(
        labels,
        sk,
        crop_size=crop_size,
        apply_aug=True,
        base_seed=3,
        geometric_aug=no_geom,
        oriented_crop=SPEC,
        prompt_spec=PROMPT_SPEC,
        prompt_aug=zero_paug,
    )
    s = ds[0]
    img = s["instance_image"][0].numpy().transpose(1, 2, 0)  # (H, W, 3)
    k = s["instance"][0].numpy()
    d1 = k[4]  # distal node
    assert np.isfinite(d1).all()
    # Brightest pixel in warped crop must sit right on the warped distal keypoint.
    py, px = np.unravel_index(img[:, :, 0].argmax(), img[:, :, 0].shape)
    assert np.hypot(px - d1[0], py - d1[1]) <= 1.5

    # Direct helper check: _forward_distal_bend_points matches _apply_distal_bend_warp.
    H, W = crop_size
    test_img = np.zeros((H, W, 3), dtype=np.uint8)
    pts = np.array([[W * 0.25, H * 0.75], [W * 0.75, H * 0.25]], dtype=np.float32)
    _, warped_pts, params = _apply_distal_bend_warp(
        test_img, pts, np.random.default_rng(9), 0.14, is_portrait=(H > W)
    )
    np.testing.assert_allclose(
        _forward_distal_bend_points(pts, params, (H, W)), warped_pts, atol=1e-6
    )

    # Skipped when dual-res teacher_crop_size is active so student & teacher stay aligned.
    ds_kd = _make_dataset(
        labels,
        sk,
        crop_size=(64, 64),
        teacher_crop_size=(96, 96),
        apply_aug=True,
        base_seed=3,
        geometric_aug=no_geom,
        oriented_crop=SPEC,
    )
    ds_no_bend = _make_dataset(
        labels,
        sk,
        crop_size=(64, 64),
        teacher_crop_size=(96, 96),
        apply_aug=True,
        base_seed=3,
        geometric_aug={**no_geom, "curled_chain_warp_p": 0.0},
        oriented_crop=SPEC,
    )
    skd = ds_kd[0]
    snb = ds_no_bend[0]
    assert TEACHER_IMAGE_KEY in skd
    torch.testing.assert_close(skd["instance"], snb["instance"], equal_nan=True)
