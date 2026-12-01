"""Knowledge distillation for centered-instance models (`trainer_config.distillation`)."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import sleap_io as sio
from sleap_nn.config.trainer_config import DistillationConfig, TrainerConfig
from sleap_nn.data.custom_datasets import CenteredInstanceDataset
from sleap_nn.training import distillation
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)
from sleap_nn.training.model_trainer import ModelTrainer

# A student cutting 320 px crops shrunk to 0.4 (128 px), output stride 2, sigma 2;
# a teacher cutting 450 px crops at full size, output stride 2, sigma 2.5.
S_CROP, S_SCALE, S_STRIDE, S_SIGMA = 320, 0.4, 2, 2.0
T_CROP, T_STRIDE, T_SIGMA = 450, 2, 2.5
OFF = (T_CROP - S_CROP) / 2


def _gauss(h, w, x, y, s, peak=1.0):
    yy, xx = np.mgrid[0:h, 0:w]
    return peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))


def _peak(m):
    """argmax refined by a 3x3 weighted centroid (x, y)."""
    y, x = np.unravel_index(np.argmax(m), m.shape)
    w = m[y - 1 : y + 2, x - 1 : x + 2]
    yy, xx = np.mgrid[y - 1 : y + 2, x - 1 : x + 2]
    return (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()


def test_teacher_grid_index_maps_the_same_crop_point():
    # student-crop pixel x is student output x * scale / stride and teacher output
    # (x + offset) * teacher_scale / teacher_stride
    for x in (0.0, 5.0, 160.0, 315.0):  # student output pixels are 5 crop px apart
        i = x * S_SCALE / S_STRIDE
        assert float(i).is_integer()
        k = distillation.teacher_grid_index(
            int(i) + 1, S_STRIDE, S_SCALE, OFF, T_STRIDE
        )
        assert k[-1] == pytest.approx((x + OFF) / T_STRIDE)
        k = distillation.teacher_grid_index(
            int(i) + 1, S_STRIDE, S_SCALE, OFF, T_STRIDE, teacher_scale=0.5
        )
        assert k[-1] == pytest.approx((x + OFF) * 0.5 / T_STRIDE)


def test_blur_widens_the_teacher_spots_to_the_students():
    b = distillation.blur_sigma(S_SIGMA, S_SCALE, T_SIGMA, 1.0, T_STRIDE)
    # student spot 2 px at scale 0.4 = 5 frame px; teacher 2.5 frame px
    assert b == pytest.approx(math.sqrt(5.0**2 - 2.5**2) / 2)
    # a teacher at half scale: sigma 2.5 input px = 5 frame px, already as wide
    assert distillation.blur_sigma(S_SIGMA, S_SCALE, T_SIGMA, 0.5, T_STRIDE) == 0.0
    assert distillation.blur_sigma(1.0, 1.0, 3.0, 1.0, 2) == 0.0


def test_match_nodes_by_name():
    assert distillation.match_nodes(["Nose", "Trunk"], ["Trunk", "Tail", "Nose"]) == [
        2,
        0,
    ]
    with pytest.raises(ValueError, match="Ear"):
        distillation.match_nodes(["Ear"], ["Nose"])


def test_teacher_maps_land_on_the_students_grid():
    Ht = Wt = (T_CROP + 30) // T_STRIDE  # 450 padded to 480 (max stride 32)
    h = w = int(S_CROP * S_SCALE / S_STRIDE)  # 64
    x, y = 200.0, 120.0  # student-crop pixels
    tm = _gauss(
        Ht, Wt, (x + OFF) / T_STRIDE, (y + OFF) / T_STRIDE, T_SIGMA / T_STRIDE, 0.6
    )
    blur = distillation.blur_sigma(S_SIGMA, S_SCALE, T_SIGMA, 1.0, T_STRIDE)
    out = distillation.to_student_grid(
        torch.tensor(tm)[None, None],
        (h, w),
        S_STRIDE,
        S_SCALE,
        OFF,
        T_STRIDE,
        1.0,
        blur,
    )
    m = out[0, 0].numpy()
    px, py = _peak(m)
    assert (px, py) == pytest.approx(
        (x * S_SCALE / S_STRIDE, y * S_SCALE / S_STRIDE), abs=0.15
    )
    # the teacher's confidence is kept: the height of its map's highest pixel
    assert m.max() == pytest.approx(tm.max(), abs=0.02)
    # and its width is the student's label spot: sigma 2 input px = 1 output px
    label = _gauss(
        h,
        w,
        x * S_SCALE / S_STRIDE,
        y * S_SCALE / S_STRIDE,
        S_SIGMA / S_STRIDE,
        tm.max(),
    )
    assert np.abs(m - label).max() < 0.06
    # peak_floor: a sure body part is rescaled to 1, an unsure one kept
    both = torch.tensor(np.stack([tm, tm * 0.2 / 0.6]))[None]
    out = distillation.to_student_grid(
        both, (h, w), S_STRIDE, S_SCALE, OFF, T_STRIDE, 1.0, blur, peak_floor=0.3
    )
    assert out[0, 0].max().item() == pytest.approx(1.0, abs=0.01)
    assert out[0, 1].max().item() == pytest.approx(tm.max() / 3, abs=0.01)


def test_distillation_config_defaults_and_alpha():
    assert TrainerConfig().distillation.teacher_model_path is None  # off by default
    cfg = OmegaConf.structured(TrainerConfig())
    assert cfg.distillation.alpha == 0.5 and cfg.distillation.peak_floor == 0.3
    assert (
        distillation.distillation_config(OmegaConf.create({"trainer_config": cfg}))
        is None
    )
    with pytest.raises(ValueError):
        DistillationConfig(teacher_model_path="t", alpha=1.5)


def _dataset(labels, teacher_crop_size, apply_aug=False, crop_size=96, **kw):
    head = OmegaConf.create(
        {"part_names": ["A", "B"], "anchor_part": "A", "sigma": 1.5, "output_stride": 2}
    )
    return CenteredInstanceDataset(
        labels=[labels],
        confmap_head_config=head,
        max_stride=16,
        anchor_ind=0,
        crop_size=crop_size,
        scale=1.0,
        apply_aug=apply_aug,
        teacher_crop_size=teacher_crop_size,
        **kw,
    )


@pytest.mark.parametrize("apply_aug", [False, True])
def test_dataset_teacher_crop_holds_the_students_crop(minimal_instance, apply_aug):
    labels = sio.load_slp(minimal_instance)
    geometric = {
        "rotation_min": -180.0,
        "rotation_max": 180.0,
        "scale_min": 0.9,
        "scale_max": 1.1,
        "translate_width": 0,
        "translate_height": 0,
        "affine_p": 1.0,
    }
    ds = _dataset(
        labels, 128, apply_aug=apply_aug, geometric_aug=geometric if apply_aug else None
    )
    for i in range(len(ds)):
        torch.manual_seed(i)
        s = ds[i]
        t = s["teacher_image"]
        assert t.shape[-2:] == (128, 128)
        # the same (augmented) frame around the same center: the student's crop is
        # the middle of the teacher's. (Not pixel for pixel: the crop function maps
        # an n-pixel crop onto n - 1 frame pixels, so the two crops' pixel steps
        # differ by under 0.3% and their edges by under 0.2 px here.)
        student = s["instance_image"][0, 0, :96, :96].float()
        err = {
            (dx, dy): (
                student - t[0, 0, 16 + dy : 112 + dy, 16 + dx : 112 + dx].float()
            )
            .abs()
            .mean()
            .item()
            for dx in (-2, -1, 0, 1, 2)
            for dy in (-2, -1, 0, 1, 2)
        }
        assert min(err, key=err.get) == (0, 0)
        assert err[(0, 0)] < 1.5  # grey levels


def test_dataset_without_teacher_is_unchanged(minimal_instance):
    labels = sio.load_slp(minimal_instance)
    s = _dataset(labels, None)[0]
    assert "teacher_image" not in s
    with pytest.raises(ValueError, match="smaller"):
        _dataset(labels, 64)


def _student_config(config, teacher_dir, alpha=0.5):
    cfg = config.copy()
    OmegaConf.update(cfg, "data_config.preprocessing.crop_size", 96)
    OmegaConf.update(
        cfg,
        "trainer_config.distillation",
        {
            "teacher_model_path": str(teacher_dir),
            "alpha": alpha,
            "peak_floor": 0.3,
            "teacher_crop_size": 128,
        },
        force_add=True,
    )
    return cfg


def test_teacher_targets_from_a_trained_model(minimal_instance_centered_instance_ckpt):
    t = distillation.Teacher(
        minimal_instance_centered_instance_ckpt,
        student_nodes=["B", "A"],
        student_crop_size=96,
        student_scale=0.5,
        student_sigma=1.5,
        student_stride=2,
        teacher_crop_size=128,
    )
    assert t.index == [1, 0] and t.offset == 16.0
    out = t.targets(torch.zeros(2, 1, 128, 128, dtype=torch.uint8), (24, 24))
    assert out.shape == (2, 2, 24, 24) and out.dtype == torch.float32
    assert not any(p.requires_grad for p in t.module.parameters())


def test_alpha_zero_is_the_plain_label_loss(
    config, minimal_instance, minimal_instance_centered_instance_ckpt
):
    plain = LightningModel.get_lightning_model_from_config(config)
    cfg = _student_config(config, minimal_instance_centered_instance_ckpt, alpha=0.0)
    student = LightningModel.get_lightning_model_from_config(cfg)
    assert isinstance(student, TopDownCenteredInstanceLightningModule)
    assert student.distillation["teacher_crop_size"] == 128
    student.load_state_dict(plain.state_dict())
    s = _dataset(sio.load_slp(minimal_instance), 128)[0]
    batch = {k: (v[None] if isinstance(v, torch.Tensor) else v) for k, v in s.items()}
    plain.log = student.log = lambda *a, **k: None
    assert student.training_step(batch, 0).item() == pytest.approx(
        plain.training_step(batch, 0).item()
    )
    # with alpha 1 the loss is the teacher's term alone
    student.distillation["alpha"] = 1.0
    y = student.model(batch["instance_image"][:, 0].float() / 255)[
        "CenteredInstanceConfmapsHead"
    ]
    target = student._teacher_targets(batch, y.shape[-2:])
    assert student.training_step(batch, 0).item() == pytest.approx(
        torch.nn.functional.mse_loss(y, target).item(), rel=1e-5
    )


def test_distillation_only_for_centered_instance(config, tmp_path):
    cfg = _student_config(config, tmp_path)
    OmegaConf.update(cfg, "data_config.preprocessing.crop_mode", "bbox", force_add=True)
    with pytest.raises(ValueError, match="fixed-size crops"):
        distillation.check_supported(cfg, "centered_instance")
    with pytest.raises(ValueError, match="only supported for centered-instance"):
        distillation.check_supported(_student_config(config, tmp_path), "centroid")


def test_train_with_a_teacher(
    config, minimal_instance_centered_instance_ckpt, tmp_path
):
    cfg = _student_config(config, minimal_instance_centered_instance_ckpt)
    if torch.mps.is_available():
        cfg.trainer_config.trainer_accelerator = "cpu"
    OmegaConf.update(cfg, "trainer_config.save_ckpt", True)
    OmegaConf.update(cfg, "trainer_config.ckpt_dir", f"{tmp_path}")
    OmegaConf.update(cfg, "trainer_config.run_name", "distill")
    OmegaConf.update(cfg, "trainer_config.max_epochs", 1)
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    run = Path(tmp_path) / "distill"
    ckpt = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    # the teacher is not part of the student's checkpoint
    plain = LightningModel.get_lightning_model_from_config(config)
    assert set(ckpt["state_dict"]) == set(plain.state_dict())
    log = (run / "training_log.csv").read_text().splitlines()
    assert "train/label_loss" in log[0] and "train/teacher_loss" in log[0]
    saved = OmegaConf.load(run / "training_config.yaml")
    assert saved.trainer_config.distillation.teacher_crop_size == 128
