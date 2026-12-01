"""Bank-based experimental augmentations: hard-negative patches and sensor noise.

``HardFixtureCopyPaste`` (``augmentation_config.detr.hard_fixture_*``) and
``DHFNoiseInjection`` (``intensity.dhf_*``), on synthetic ``.npz`` banks.
"""

import attrs
import numpy as np
import pytest
import torch

from sleap_nn.config.data_config import DetrAugmentationConfig, IntensityConfig
from sleap_nn.data.detr_augmentation import HardFixtureCopyPaste, _soft_fixture_mask
from sleap_nn.data.photometric_extra import DHFNoiseInjection, ExtraPhotometric


def _patch_bank(path, n=4, seed=0):
    rng = np.random.default_rng(seed)
    patches = [
        rng.integers(
            150, 256, size=(int(rng.integers(8, 20)), int(rng.integers(8, 20)), 3)
        ).astype(np.uint8)
        for _ in range(n)
    ]
    data = np.concatenate([p.reshape(-1) for p in patches])
    offsets = np.cumsum([0] + [p.size for p in patches]).astype(np.int64)
    shapes = np.array([p.shape for p in patches], dtype=np.int32)
    rel_wh = np.full((n, 2), 0.1, dtype=np.float32)
    np.savez(
        path, patch_data=data, patch_offsets=offsets, patch_shapes=shapes, rel_wh=rel_wh
    )
    return str(path)


def _noise_bank(path, n=3, seed=0):
    rng = np.random.default_rng(seed)
    tiles = rng.standard_normal((n, 16, 24, 3)).astype(np.float16)
    np.savez(path, noise_tiles=tiles, rms=np.full(n, 6.0, dtype=np.float32))
    return str(path)


# --------------------------------------------------------------------------- #
# Hard-negative patches
# --------------------------------------------------------------------------- #
def test_patches_stay_off_the_boxes_and_keep_shape_and_dtype(tmp_path):
    aug = HardFixtureCopyPaste(_patch_bank(tmp_path / "bank.npz"), p=1.0, max_patches=3)
    image = torch.full((3, 96, 128), 40, dtype=torch.uint8)
    boxes = torch.tensor([[10.0, 10.0, 50.0, 40.0], [70.0, 50.0, 120.0, 90.0]])
    out, placed = aug(
        image, boxes, rng=np.random.default_rng(0), return_placed_boxes=True
    )
    assert out.shape == image.shape and out.dtype == torch.uint8
    assert placed and not torch.equal(out, image)
    for x1, y1, x2, y2 in boxes.round().long().tolist():
        assert torch.equal(out[:, y1:y2, x1:x2], image[:, y1:y2, x1:x2])
    for x1, y1, x2, y2 in placed:
        for bx1, by1, bx2, by2 in boxes.tolist():
            assert x2 <= bx1 - 2 or x1 >= bx2 + 2 or y2 <= by1 - 2 or y1 >= by2 + 2
    # Different patches never stack on each other.
    for i, a in enumerate(placed):
        for b in placed[i + 1 :]:
            assert a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3]


def test_float_gray_batched_and_letterbox(tmp_path):
    aug = HardFixtureCopyPaste(_patch_bank(tmp_path / "bank.npz"), p=1.0)
    image = torch.zeros(1, 1, 96, 128)
    image[..., :64, :96] = 0.5  # content; the rest is letterbox padding
    out = aug(image, torch.zeros(0, 4), rng=np.random.default_rng(1))
    assert out.shape == image.shape and out.dtype == torch.float32
    assert float(out.max()) <= 1.0
    assert torch.equal(out[..., 64:, :], image[..., 64:, :])
    assert torch.equal(out[..., :, 96:], image[..., :, 96:])
    assert not torch.equal(out, image)


def test_off_or_missed_draws_change_nothing(tmp_path):
    bank = _patch_bank(tmp_path / "bank.npz")
    image = torch.full((3, 64, 64), 30, dtype=torch.uint8)
    rng = np.random.default_rng(3)
    state = rng.bit_generator.state
    assert HardFixtureCopyPaste(bank, p=0.0)(image, None, rng=rng) is image
    assert rng.bit_generator.state == state  # p = 0 draws nothing


def test_bank_loads_without_pickle(tmp_path):
    """Pickled object arrays are rejected eagerly at construction time."""
    path = tmp_path / "evil.npz"
    np.savez(
        path,
        patch_data=np.array([{"a": 1}], dtype=object),
        patch_offsets=np.zeros(2, dtype=np.int64),
        patch_shapes=np.ones((1, 3), dtype=np.int32),
        rel_wh=np.ones((1, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        HardFixtureCopyPaste(str(path), p=1.0)

    # Structured arrays containing an object field are also rejected eagerly.
    struct_path = tmp_path / "evil_struct.npz"
    np.savez(
        struct_path,
        noise_tiles=np.zeros(1, dtype=np.dtype([("x", "f4"), ("o", "O")])),
        rms=np.ones(1, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="object dtype"):
        DHFNoiseInjection(str(struct_path), p=1.0)

    # A plain .npy file (not an .npz archive) is rejected with a clear error.
    npy_path = tmp_path / "plain.npy"
    np.save(npy_path, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="readable .npz"):
        DHFNoiseInjection(str(npy_path), p=1.0)


def test_soft_mask_is_opaque_inside_and_zero_at_corners():
    m = _soft_fixture_mask(31, 41, feather=0.18)
    assert m.shape == (31, 41) and m.dtype == np.float32
    assert m[15, 20] > 0.99 and m[0, 0] < 0.05
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_dataset_applies_the_patches(tmp_path, minimal_instance):
    """The ``bbox_detr`` dataset pastes only when a bank and ``p > 0`` are set."""
    import sleap_io as sio

    from sleap_nn.data.bboxes import SetTargetEncoder, add_bboxes_to_labels
    from sleap_nn.data.custom_datasets import DetrBBoxDataset

    labels = sio.load_slp(minimal_instance.as_posix())
    add_bboxes_to_labels(labels, source="instances", padding=2.0)
    bank = _patch_bank(tmp_path / "bank.npz")

    def sample(**hf):
        torch.manual_seed(0)
        ds = DetrBBoxDataset(
            labels=[labels],
            target_encoder=SetTargetEncoder(),
            categories=["object"],
            max_stride=32,
            apply_aug=True,
            max_hw=(96, 128),
            resize_mode="letterbox",
            detr_aug={
                **attrs.asdict(DetrAugmentationConfig()),
                "crop_p": 0.0,
                "flip_p": 0.0,
                "multi_scale": False,
                **hf,
            },
        )
        return ds[0]

    base = sample()
    assert torch.equal(sample(hard_fixture_bank=bank)["image"], base["image"])
    pasted = sample(hard_fixture_bank=bank, hard_fixture_p=1.0)
    assert pasted["image"].shape == base["image"].shape
    assert not torch.equal(pasted["image"], base["image"])
    assert torch.equal(pasted["set_boxes"], base["set_boxes"])  # no boxes added


# --------------------------------------------------------------------------- #
# Sensor noise
# --------------------------------------------------------------------------- #
def test_noise_only_on_content_and_bounded(tmp_path):
    inj = DHFNoiseInjection(
        _noise_bank(tmp_path / "noise.npz"), p=1.0, strength_range=(0.2, 0.9)
    )
    assert inj.strength_range == (0.2, 0.25)  # capped
    img = np.full((40, 50, 3), 120, dtype=np.uint8)
    img[30:, :] = 0  # black padding
    out = inj(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[30:], img[30:])
    diff = out[:30].astype(int) - 120
    assert diff.std() > 0.5 and np.abs(diff).max() <= 0.25 * 18 * 6 + 1
    # Dark images and p = 0 are left alone.
    dark = np.full((40, 50, 3), 5, dtype=np.uint8)
    assert inj(dark, np.random.default_rng(0)) is dark
    off = DHFNoiseInjection(_noise_bank(tmp_path / "n2.npz"), p=0.0)
    assert off(img, np.random.default_rng(0)) is img
    # Grayscale images.
    gray = np.full((40, 50), 100, dtype=np.uint8)
    assert inj(gray, np.random.default_rng(1)).shape == (40, 50)


def test_noise_one_draw_for_every_image(tmp_path):
    """A second (e.g. teacher) image consumes no extra draws."""
    bank = _noise_bank(tmp_path / "noise.npz")
    extra = ExtraPhotometric.from_intensity(
        {"dhf_bank": bank, "dhf_p": 1.0, "jpeg_p": 1.0}
    )
    assert extra.active
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    big = np.full((64, 64, 3), 100, dtype=np.uint8)
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a = extra.degrade([img], r1)
    b = extra.degrade([img, big], r2)
    assert r1.bit_generator.state == r2.bit_generator.state
    assert np.array_equal(a[0], b[0]) and b[1].shape == big.shape


def test_noise_off_by_default_and_bank_needed(tmp_path):
    assert not ExtraPhotometric.from_intensity({"dhf_p": 1.0}).active
    assert ExtraPhotometric.from_intensity({"dhf_p": 1.0})._dhf_injector is None
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    img = np.full((8, 8, 3), 100, dtype=np.uint8)
    out = ExtraPhotometric.from_intensity(None).degrade([img], rng)
    assert out[0] is img and rng.bit_generator.state == state


def test_config_defaults_are_off():
    det = DetrAugmentationConfig()
    assert det.hard_fixture_bank is None and det.hard_fixture_p == 0.0
    intensity = IntensityConfig()
    assert intensity.dhf_bank is None and intensity.dhf_p == 0.0
    with pytest.raises(ValueError):
        IntensityConfig(dhf_p=2.0)


def test_banks_are_validated_when_built(tmp_path):
    with pytest.raises(FileNotFoundError, match="hard_fixture_bank"):
        HardFixtureCopyPaste(str(tmp_path / "missing.npz"), p=1.0)
    np.savez(tmp_path / "wrong.npz", something=np.zeros(3))
    with pytest.raises(ValueError, match="patch_data"):
        HardFixtureCopyPaste(str(tmp_path / "wrong.npz"), p=1.0)
    with pytest.raises(ValueError, match="noise_tiles"):
        DHFNoiseInjection(str(tmp_path / "wrong.npz"), p=1.0)
    (tmp_path / "text.npz").write_text("not an npz")
    with pytest.raises(ValueError, match="readable"):
        DHFNoiseInjection(str(tmp_path / "text.npz"), p=1.0)
    # Through the config: a missing noise bank fails at construction.
    with pytest.raises(FileNotFoundError, match="dhf_bank"):
        ExtraPhotometric.from_intensity(
            {"dhf_bank": str(tmp_path / "missing.npz"), "dhf_p": 0.5}
        )


def test_dataset_validates_banks_in_the_main_process(tmp_path, minimal_instance):
    import sleap_io as sio

    from sleap_nn.data.bboxes import SetTargetEncoder, add_bboxes_to_labels
    from sleap_nn.data.custom_datasets import DetrBBoxDataset

    labels = sio.load_slp(minimal_instance.as_posix())
    add_bboxes_to_labels(labels, source="instances", padding=2.0)
    with pytest.raises(FileNotFoundError, match="hard_fixture_bank"):
        DetrBBoxDataset(
            labels=[labels],
            target_encoder=SetTargetEncoder(),
            categories=["object"],
            max_stride=32,
            apply_aug=True,
            max_hw=(96, 128),
            detr_aug={
                **attrs.asdict(DetrAugmentationConfig()),
                "hard_fixture_bank": str(tmp_path / "missing.npz"),
                "hard_fixture_p": 0.5,
            },
        )


def test_config_ranges_are_checked():
    with pytest.raises(ValueError, match="hard_fixture_min"):
        DetrAugmentationConfig(hard_fixture_min=4, hard_fixture_max=2)
    with pytest.raises(ValueError, match="hard_fixture_scale_min"):
        DetrAugmentationConfig(hard_fixture_scale_min=2.0, hard_fixture_scale_max=1.0)
    with pytest.raises(ValueError, match="dhf_strength_min"):
        IntensityConfig(dhf_strength_min=0.2, dhf_strength_max=0.1)
    DetrAugmentationConfig(hard_fixture_min=2, hard_fixture_max=2)
