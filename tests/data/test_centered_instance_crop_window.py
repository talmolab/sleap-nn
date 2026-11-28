"""Centered-instance crops read only the window they sample.

`CenteredInstanceDataset` and `TopDownCenteredInstanceMultiClassDataset` used to
copy the whole frame twice, convert the whole frame, and hand the whole frame to
`crop_and_resize_skia` (allocating an RGBA copy of the full frame) for every
sample, and `generate_crops` / `_final_crop` did full-frame RGBA copies as well.
They now slice only the window the crop samples and call
`crop_and_resize_skia_window`, keeping every crop byte-identical.

`make_confmaps` also factors its isotropic 2D Gaussian into two 1D exponentials
(within 1 float32 ULP of the direct 2D formula).
"""

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf
from PIL import Image

import sleap_nn.data.custom_datasets as custom_datasets
import sleap_nn.data.instance_cropping as instance_cropping
import sleap_nn.data.skia_augmentation as skia_augmentation
from sleap_nn.data.confidence_maps import generate_confmaps, make_confmaps
from sleap_nn.data.custom_datasets import (
    CenteredInstanceDataset,
    TopDownCenteredInstanceMultiClassDataset,
)
from sleap_nn.data.instance_centroids import generate_centroids
from sleap_nn.data.instance_cropping import (
    BBoxCropSpec,
    generate_crops,
    letterbox_crops,
    make_centered_bboxes,
    points_to_crop,
    pre_crop_size,
    scale_windows,
    window_corners,
)
from sleap_nn.data.normalization import convert_to_grayscale, convert_to_rgb
from sleap_nn.data.providers import (
    filter_oob_points,
    instance_points,
    located_points,
)
from sleap_nn.data.resizing import (
    apply_pad_to_stride,
    apply_resizer,
    apply_sizematcher,
)
from sleap_nn.data.skia_augmentation import crop_and_resize_skia
from sleap_nn.data.utils import make_grid_vectors

GREY_HW = (157, 211)
RGB_HW = (131, 187)
_SKEL = sio.Skeleton(nodes=["head", "thorax", "tail"], name="s")
_CONFMAP_HEAD = OmegaConf.create(
    {"part_names": ["head", "thorax", "tail"], "sigma": 2.5, "output_stride": 2}
)
_CLASS_HEAD = OmegaConf.create(
    {
        "classes": ["track_a", "track_b"],
        "num_fc_layers": 1,
        "num_fc_units": 16,
        "output_stride": 16,
        "loss_weight": 1.0,
    }
)


# ── verbatim reference implementation (full-frame pre-optimization path) ────────


def _reference_crop_sample(ds, labels, index):
    """Run the pre-optimization full-frame crop pipeline on sample `index`."""
    meta = ds.instance_idx_list[index]
    labels_idx = meta["labels_idx"]
    lf_idx = meta["lf_idx"]
    inst_idx = meta["inst_idx"]
    crop_box = meta.get("bbox")

    lf = labels[labels_idx][lf_idx]
    instances_list = lf.instances
    img = lf.image.copy()
    if img.ndim == 2:
        img = np.expand_dims(img, axis=2)

    image = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)
    image = torch.from_numpy(image.copy())

    pts_list = [instance_points(inst, ds.supervise_occluded) for inst in instances_list]
    instances = torch.from_numpy(
        np.expand_dims(np.stack(pts_list, axis=0), axis=0).astype("float32")
    )
    instances = instances[:, inst_idx]

    if ds.ensure_rgb:
        image = convert_to_rgb(image)
    elif ds.ensure_grayscale:
        image = convert_to_grayscale(image)

    image, eff_scale = apply_sizematcher(
        image, max_height=ds.max_hw[0], max_width=ds.max_hw[1]
    )
    instances = instances * eff_scale

    located = torch.from_numpy(
        located_points(instances_list[inst_idx]).astype("float32")
    )[None]
    centroids = generate_centroids(
        located * eff_scale,
        anchor_ind=ds.anchor_ind,
        method=ds.centroid_method,
        fallback=ds.centroid_fallback,
    )
    instance, centroid = instances[0], centroids[0]

    if ds.bbox_crop is None:
        crop_size = (
            (np.array([ds.crop_size, ds.crop_size]) * np.sqrt(2))
            .astype(np.int32)
            .tolist()
        )
        instance_bbox = torch.unsqueeze(
            make_centered_bboxes(centroid, crop_size[0], crop_size[1]), 0
        )
        instance_image = crop_and_resize_skia(
            image, boxes=instance_bbox, size=(crop_size[0], crop_size[1])
        )
        point = instance_bbox[0][0]
        sample = {
            "instance_image": instance_image,
            "instance_bbox": instance_bbox,
            "instance": (instance - point).unsqueeze(0),
            "centroid": (centroid - point).unsqueeze(0),
        }
    else:
        box = torch.as_tensor(crop_box, dtype=torch.float32).reshape(1, 4) * float(
            eff_scale
        )
        windows, scales, keep_half = ds.bbox_crop.windows(box, ds.crop_size)
        m = pre_crop_size(ds.crop_size)
        pre_window = scale_windows(windows, m / ds.crop_size)
        corners = window_corners(pre_window)
        crop = crop_and_resize_skia(image, boxes=corners, size=(m, m))
        if ds.bbox_crop.aspect == "letterbox":
            crop = letterbox_crops(crop, keep_half)
        sample = {
            "instance_image": crop,
            "instance_bbox": corners,
            "instance": points_to_crop(instance[None], pre_window, scales),
            "centroid": torch.full((1, 2), m / 2 - 0.5),
            "crop_window": windows,
            "crop_scale": scales,
        }

    # Final crop (verbatim full-frame Skia).
    if ds.bbox_crop is None:
        sample["instance_bbox"] = torch.unsqueeze(
            make_centered_bboxes(sample["centroid"][0], ds.crop_size, ds.crop_size), 0
        )
        sample["instance_image"] = crop_and_resize_skia(
            sample["instance_image"],
            boxes=sample["instance_bbox"],
            size=(ds.crop_size, ds.crop_size),
        )
        point = sample["instance_bbox"][0][0]
        sample["instance"] = sample["instance"] - point
        sample["centroid"] = sample["centroid"] - point
    else:
        origin = sample["centroid"][0] + 0.5 - ds.crop_size / 2
        window = torch.cat([origin, origin + ds.crop_size])[None]
        sample["instance_bbox"] = window_corners(window)
        sample["instance_image"] = crop_and_resize_skia(
            sample["instance_image"],
            boxes=sample["instance_bbox"],
            size=(ds.crop_size, ds.crop_size),
        )
        sample["instance"] = sample["instance"] - origin
        sample["centroid"] = sample["centroid"] - origin

    sample["instance_image"], sample["instance"] = apply_resizer(
        sample["instance_image"], sample["instance"], scale=ds.scale
    )
    sample["instance_image"] = apply_pad_to_stride(
        sample["instance_image"], max_stride=ds.max_stride
    )
    img_hw = sample["instance_image"].shape[-2:]
    sample["instance"] = filter_oob_points(sample["instance"], img_hw[0], img_hw[1])
    sample["confidence_maps"] = generate_confmaps(
        sample["instance"],
        img_hw=img_hw,
        sigma=ds.confmap_head_config.sigma,
        output_stride=ds.confmap_head_config.output_stride,
    )
    return sample


# ── fixtures ────────────────────────────────────────────────────────────────────


def _frames(tmp_path, name, hw, n, rgb, seed):
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        shape = (*hw, 3) if rgb else hw
        base = rng.integers(0, 256, shape).astype(np.float64)
        img = (0.5 * base + 0.5 * np.roll(base, 1, axis=1)).astype(np.uint8)
        path = tmp_path / f"{name}_{i}.png"
        Image.fromarray(img, mode="RGB" if rgb else "L").save(path)
        paths.append(path.as_posix())
    return sio.Video.from_filename(paths)


def _poses(hw, frame_idx, tracks):
    h, w = hw
    centers = [
        (50.3 + frame_idx, 70.8),
        (2.0, 3.0),
        (-5.0, 60.0),
        (w - 1.5, h - 0.2),
        # Entirely off the frame: empty window (tests negative channel stride on RGB).
        (-150.0, 60.0),
        (w + 120.5, h + 99.0),
    ]
    out = []
    for i, (cx, cy) in enumerate(centers):
        pts = np.array([[cx - 8, cy], [cx + 7, cy + 2], [cx, cy - 6]], float)
        if i == 1:
            pts[2] = np.nan  # partial occlusion
        out.append(
            sio.Instance.from_numpy(pts, skeleton=_SKEL, track=tracks[i % len(tracks)])
        )
    return out


def _labels(video, hw, n):
    tracks = [sio.Track("track_a"), sio.Track("track_b")]
    frames = [
        sio.LabeledFrame(video=video, frame_idx=fi, instances=_poses(hw, fi, tracks))
        for fi in range(n)
    ]
    return sio.Labels(
        videos=[video], labeled_frames=frames, skeletons=[_SKEL], tracks=tracks
    )


@pytest.fixture
def grey_labels(tmp_path):
    """Grayscale multi-frame fixture covering edge, partial, and off-frame poses."""
    return _labels(_frames(tmp_path, "grey", GREY_HW, 2, rgb=False, seed=0), GREY_HW, 2)


@pytest.fixture
def rgb_labels(tmp_path):
    """RGB multi-frame fixture covering edge, partial, and off-frame poses."""
    return _labels(_frames(tmp_path, "rgb", RGB_HW, 2, rgb=True, seed=1), RGB_HW, 2)


def _assert_same_samples(ds, labels):
    assert len(ds) > 0
    for idx in range(len(ds)):
        got = ds[idx]
        ref = _reference_crop_sample(ds, labels, idx)
        assert got["instance_image"].dtype == ref["instance_image"].dtype
        assert torch.equal(
            got["instance_image"], ref["instance_image"]
        ), f"instance_image differs at sample {idx}"
        assert torch.equal(got["instance_bbox"], ref["instance_bbox"])
        assert torch.equal(got["centroid"], ref["centroid"])
        # NaN-aware exact equality for keypoints
        assert torch.equal(torch.isnan(got["instance"]), torch.isnan(ref["instance"]))
        valid = ~torch.isnan(ref["instance"])
        assert torch.equal(got["instance"][valid], ref["instance"][valid])
        assert torch.allclose(
            got["confidence_maps"], ref["confidence_maps"], atol=1e-6, rtol=0.0
        )
        if "crop_window" in ref:
            assert torch.equal(got["crop_window"], ref["crop_window"])
            assert torch.equal(got["crop_scale"], ref["crop_scale"])


# ── byte-identity guards ────────────────────────────────────────────────────────

MAX_HW = {"none": (None, None), "grey": GREY_HW, "larger": (170, 230)}


@pytest.mark.parametrize("max_hw", sorted(MAX_HW))
@pytest.mark.parametrize(
    "channels",
    [(False, False), (True, False), (False, True)],
    ids=["native", "ensure_rgb", "ensure_grey"],
)
@pytest.mark.parametrize("crop_size", [48, 33])
@pytest.mark.parametrize("bbox_aspect", [None, "square", "letterbox", "stretch"])
def test_centered_instance_crops_are_byte_identical(
    grey_labels, rgb_labels, max_hw, channels, crop_size, bbox_aspect
):
    """Windowed crops match full-frame crops byte-for-byte across modes and sizes."""
    ensure_rgb, ensure_grayscale = channels
    labels = [grey_labels, rgb_labels]
    bbox_crop = (
        BBoxCropSpec(padding=0.15, aspect=bbox_aspect, min_size=16.0)
        if bbox_aspect is not None
        else None
    )
    ds = CenteredInstanceDataset(
        labels=labels,
        crop_size=crop_size,
        confmap_head_config=_CONFMAP_HEAD,
        max_stride=16,
        ensure_rgb=ensure_rgb,
        ensure_grayscale=ensure_grayscale,
        max_hw=MAX_HW[max_hw],
        bbox_crop=bbox_crop,
        cache_img=None,
    )
    _assert_same_samples(ds, labels)


@pytest.mark.parametrize("bbox_aspect", [None, "square"])
@pytest.mark.parametrize("max_hw", ["grey", "larger"])
def test_multiclass_centered_instance_crops_are_byte_identical(
    grey_labels, rgb_labels, bbox_aspect, max_hw
):
    """Multi-class centered-instance crops match full-frame crops byte-for-byte."""
    labels = [grey_labels, rgb_labels]
    bbox_crop = (
        BBoxCropSpec(padding=0.15, aspect=bbox_aspect, min_size=16.0)
        if bbox_aspect is not None
        else None
    )
    ds = TopDownCenteredInstanceMultiClassDataset(
        labels=labels,
        crop_size=48,
        confmap_head_config=_CONFMAP_HEAD,
        class_vectors_head_config=_CLASS_HEAD,
        max_stride=16,
        ensure_rgb=True,
        max_hw=MAX_HW[max_hw],
        bbox_crop=bbox_crop,
        cache_img=None,
    )
    _assert_same_samples(ds, labels)


def test_memory_cache_is_read_in_place_and_untouched(rgb_labels):
    """Windowed crops do not mutate or copy the cached frames."""
    ds = CenteredInstanceDataset(
        labels=[rgb_labels],
        crop_size=48,
        confmap_head_config=_CONFMAP_HEAD,
        max_stride=16,
        max_hw=RGB_HW,
        cache_img="memory",
    )
    before = {k: v.copy() for k, v in ds.cache.items()}
    _assert_same_samples(ds, [rgb_labels])
    for k, v in ds.cache.items():
        assert np.array_equal(v, before[k])


def test_out_of_window_scratch_contents_are_never_read(
    grey_labels, rgb_labels, monkeypatch
):
    """Poisoning the thread-local RGBA scratch buffer changes zero output bytes."""
    rng = np.random.default_rng(0)
    orig_scratch = skia_augmentation._frame_rgba_scratch

    def poisoned(height, width):
        buf = orig_scratch(height, width)
        buf[...] = rng.integers(0, 256, buf.shape, dtype=np.uint8)
        return buf

    monkeypatch.setattr(skia_augmentation, "_frame_rgba_scratch", poisoned)
    labels = [grey_labels, rgb_labels]
    for bbox_crop in (None, BBoxCropSpec(padding=0.15, aspect="square", min_size=16.0)):
        ds = CenteredInstanceDataset(
            labels=labels,
            crop_size=33,
            confmap_head_config=_CONFMAP_HEAD,
            max_stride=16,
            max_hw=GREY_HW,
            bbox_crop=bbox_crop,
            cache_img=None,
        )
        _assert_same_samples(ds, labels)


def test_crops_are_unchanged_across_threads(grey_labels, rgb_labels):
    """Concurrent threads each use their own scratch buffer without interference."""
    from concurrent.futures import ThreadPoolExecutor

    labels = [grey_labels, rgb_labels]
    ds = CenteredInstanceDataset(
        labels=labels,
        crop_size=48,
        confmap_head_config=_CONFMAP_HEAD,
        max_stride=16,
        max_hw=GREY_HW,
        cache_img="memory",
    )
    expected = [_reference_crop_sample(ds, labels, i) for i in range(len(ds))]
    order = list(range(len(ds))) * 3
    np.random.default_rng(7).shuffle(order)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(ds.__getitem__, order))
    for idx, sample in zip(order, got):
        assert torch.equal(sample["instance_image"], expected[idx]["instance_image"])


def test_non_finite_coordinates_do_not_crash(tmp_path):
    """Non-finite coordinates fall back cleanly instead of raising OverflowError."""
    video = _frames(tmp_path, "inf", (48, 64), 1, rgb=True, seed=2)
    inst = sio.Instance.from_numpy(
        np.array([[np.inf, 10.0], [20.0, 20.0], [30.0, 30.0]]), skeleton=_SKEL
    )
    labels = sio.Labels(
        videos=[video],
        labeled_frames=[sio.LabeledFrame(video=video, frame_idx=0, instances=[inst])],
        skeletons=[_SKEL],
    )
    ds = CenteredInstanceDataset(
        labels=[labels],
        crop_size=32,
        confmap_head_config=_CONFMAP_HEAD,
        max_stride=16,
        max_hw=(48, 64),
        cache_img=None,
    )
    sample = ds[0]
    assert sample["instance_image"].shape == (1, 3, 32, 32)


# ── perf guards (fail on unoptimized release/0.4) ───────────────────────────────


@pytest.mark.parametrize("bbox_aspect", [None, "square"])
@pytest.mark.parametrize("max_hw", ["grey", "larger"])
def test_centered_instance_does_no_full_frame_skia_crop(
    grey_labels, rgb_labels, bbox_aspect, max_hw, monkeypatch
):
    """Neither pre-crop nor final re-crop calls full-frame `crop_and_resize_skia`."""
    calls = {"count": 0}

    def counting_crop(*args, **kwargs):
        calls["count"] += 1
        return crop_and_resize_skia(*args, **kwargs)

    monkeypatch.setattr(custom_datasets, "crop_and_resize", counting_crop)
    monkeypatch.setattr(instance_cropping, "crop_and_resize", counting_crop)

    labels = [grey_labels, rgb_labels]
    bbox_crop = (
        BBoxCropSpec(padding=0.15, aspect=bbox_aspect, min_size=16.0)
        if bbox_aspect is not None
        else None
    )
    ds = CenteredInstanceDataset(
        labels=labels,
        crop_size=48,
        confmap_head_config=_CONFMAP_HEAD,
        max_stride=16,
        max_hw=MAX_HW[max_hw],
        bbox_crop=bbox_crop,
        cache_img="memory",
    )
    for i in range(len(ds)):
        ds[i]
    assert calls["count"] == 0


def test_generate_crops_matches_full_frame_and_avoids_full_frame_skia(monkeypatch):
    """`generate_crops` uses `crop_and_resize_skia_window` and is byte-identical."""
    rng = np.random.default_rng(42)
    img = torch.from_numpy(rng.integers(0, 256, (1, 3, 120, 160), dtype=np.uint8))
    instance = torch.tensor([[60.2, 55.7], [75.1, 61.3], [48.9, 50.0]])
    centroid = torch.tensor([61.4, 55.6])
    crop_size = (48, 48)

    bbox = make_centered_bboxes(centroid, crop_size[0], crop_size[1]).unsqueeze(0)
    expected = crop_and_resize_skia(img, boxes=bbox, size=crop_size)

    calls = {"count": 0}

    def counting_crop(*args, **kwargs):
        calls["count"] += 1
        return crop_and_resize_skia(*args, **kwargs)

    monkeypatch.setattr(instance_cropping, "crop_and_resize", counting_crop)
    res = generate_crops(img, instance, centroid, crop_size)

    assert calls["count"] == 0
    assert torch.equal(res["instance_image"], expected)


def test_make_confmaps_separable_matches_direct_2d():
    """Separable 1D Gaussian factorization matches direct 2D exp within 1 float32 ULP."""
    xv, yv = make_grid_vectors(128, 160, output_stride=2)
    pts = torch.tensor(
        [
            [
                [35.4, 62.7],
                [float("nan"), float("nan")],
                [float("nan"), 10.0],
                [10.0, float("nan")],
                [float("inf"), 20.0],
                [-15.0, 140.0],
            ]
        ],
        dtype=torch.float32,
    )
    sigma = 5.0
    got = make_confmaps(pts, xv, yv, sigma)

    x = pts[:, :, 0].reshape(1, 6, 1, 1)
    y = pts[:, :, 1].reshape(1, 6, 1, 1)
    expected = torch.nan_to_num(
        torch.exp(
            -((xv.reshape(1, 1, 1, -1) - x) ** 2 + (yv.reshape(1, 1, -1, 1) - y) ** 2)
            / (2.0 * sigma**2)
        )
    )
    assert torch.allclose(got, expected, atol=1e-6, rtol=0.0)
    # Missing / NaN channels stay identically zero.
    assert (got[:, 1:4] == 0).all()
