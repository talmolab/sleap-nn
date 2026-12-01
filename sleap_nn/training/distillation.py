"""Knowledge distillation for centered-instance models.

A trained centered-instance model (the *teacher*, e.g. one with a large pretrained
backbone that is too slow for the intended use) supervises the training of another
(the *student*). On every training step the teacher sees the same augmented crop as
the student, and the student learns from both::

    loss = (1 - alpha) * MSE(student, label maps) + alpha * MSE(student, teacher maps)

Enabled with ``trainer_config.distillation.teacher_model_path``
(:class:`sleap_nn.config.trainer_config.DistillationConfig`).

How the teacher's maps are put on the student's grid:

- **Same crop centre.** The dataset cuts a second crop of the teacher's size from the
  same augmented frame around the same centre (``teacher_image``), so student-crop
  pixel ``x`` is teacher-crop pixel ``x + (teacher_crop - student_crop) / 2``
  (to within ``d * (1 / student_crop - 1 / teacher_crop)`` pixels at distance ``d``
  from the centre, because the crop function maps an ``n``-pixel crop onto ``n - 1``
  frame pixels: under 0.15 px for 320 and 450 px crops).
- **Same spot width.** The teacher's spots (its ``sigma``) are blurred to the width of
  the student's label spots, keeping each map's peak height.
- **Peak floor.** A body part whose teacher peak is at least ``peak_floor`` is rescaled
  to a peak of 1, like a label; fainter ones keep the teacher's low peak.
- **Bilinear sampling** at the student's output pixels.

Validation, the choice of ``best.ckpt`` and the saved checkpoint are unchanged: the
teacher is not part of the student, is not trained and is not saved with it.
"""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import DictConfig

from sleap_nn.data.normalization import (
    convert_to_grayscale,
    convert_to_rgb,
    normalize_on_gpu,
)
from sleap_nn.data.resizing import apply_pad_to_stride, resize_image


def distillation_config(config: DictConfig):
    """Return ``trainer_config.distillation`` if distillation is on, else ``None``."""
    trainer_config = config.get("trainer_config") if config is not None else None
    if trainer_config is None:
        return None
    d = trainer_config.get("distillation", None)
    if d is None or not d.get("teacher_model_path", None):
        return None
    return d


def load_teacher_config(teacher_model_path: str) -> DictConfig:
    """Load the teacher's training config (``training_config.yaml`` or ``.json``)."""
    from sleap_nn.config.utils import resolve_model_dir
    from sleap_nn.inference.loaders import _load_training_config

    config, _ = _load_training_config(resolve_model_dir(teacher_model_path))
    if config.model_config.head_configs.get("centered_instance", None) is None:
        raise ValueError(
            f"The distillation teacher ({teacher_model_path}) must be a "
            "centered-instance model."
        )
    return config


def teacher_crop_size(config: DictConfig) -> Optional[int]:
    """The teacher's crop size in frame pixels, or ``None`` if distillation is off.

    Uses ``distillation.teacher_crop_size`` if set, else the teacher's own
    ``preprocessing.crop_size``. It must be at least the student's crop size.
    """
    d = distillation_config(config)
    if d is None:
        return None
    size = d.get("teacher_crop_size", None)
    if size is None:
        size = load_teacher_config(d.teacher_model_path).data_config.preprocessing.get(
            "crop_size", None
        )
    student = config.data_config.preprocessing.crop_size
    if size is None or student is None:
        raise ValueError(
            "Distillation needs fixed crop sizes: set "
            "data_config.preprocessing.crop_size on the student and "
            "trainer_config.distillation.teacher_crop_size (or the teacher's own "
            "crop_size)."
        )
    if int(size) < int(student):
        raise ValueError(
            f"The teacher's crop ({size} px) is smaller than the student's "
            f"({student} px): the teacher must see the whole student crop."
        )
    return int(size)


def check_supported(config: DictConfig, model_type: str) -> None:
    """Raise if distillation is on for a setup it does not support."""
    if distillation_config(config) is None:
        return
    if model_type != "centered_instance":
        raise ValueError(
            "trainer_config.distillation is only supported for centered-instance "
            f"models, not {model_type}."
        )
    if config.data_config.preprocessing.get("crop_mode", "fixed") not in (
        None,
        "fixed",
    ):
        raise ValueError(
            "trainer_config.distillation supports fixed-size crops only "
            "(data_config.preprocessing.crop_mode: fixed)."
        )


def distillation_settings(config: DictConfig) -> Optional[Dict]:
    """The settings the centered-instance training module needs, or ``None``."""
    d = distillation_config(config)
    if d is None:
        return None
    alpha = float(d.get("alpha", 0.5))
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"distillation.alpha must be between 0 and 1, got {alpha}.")
    pre = config.data_config.preprocessing
    return dict(
        teacher_model_path=str(d.teacher_model_path),
        alpha=alpha,
        peak_floor=float(d.get("peak_floor", 0.3)),
        teacher_crop_size=teacher_crop_size(config),
        student_crop_size=int(pre.crop_size),
        student_scale=float(pre.get("scale", 1.0)),
    )


def teacher_grid_index(
    n: int,
    student_stride: float,
    student_scale: float,
    offset: float,
    teacher_stride: float,
    teacher_scale: float = 1.0,
) -> np.ndarray:
    """Where student output pixels ``0..n-1`` (one axis) fall on the teacher's output.

    Student output pixel ``i`` is student-crop pixel ``i * stride / scale`` (the
    convention the label maps are generated with), which is teacher-crop pixel that
    plus ``offset``, which is teacher output pixel
    ``(that) * teacher_scale / teacher_stride``. Returns fractional indices.
    """
    i = np.arange(n, dtype=np.float64)
    return (
        (i * student_stride / student_scale + offset) * teacher_scale / teacher_stride
    )


def blur_sigma(
    student_sigma: float,
    student_scale: float,
    teacher_sigma: float,
    teacher_scale: float,
    teacher_stride: float,
) -> float:
    """The blur, in teacher output pixels, that widens teacher spots to the student's.

    Both spot widths are measured in frame pixels. 0 if the teacher's are wider.
    """
    extra = (student_sigma / student_scale) ** 2 - (teacher_sigma / teacher_scale) ** 2
    return math.sqrt(extra) * teacher_scale / teacher_stride if extra > 0 else 0.0


def match_nodes(
    student_nodes: Sequence[str], teacher_nodes: Sequence[str]
) -> List[int]:
    """The teacher channel of each student body part, matched by name."""
    missing = [n for n in student_nodes if n not in teacher_nodes]
    if missing:
        raise ValueError(
            "The distillation teacher has no body part named "
            f"{', '.join(missing)}; it has {', '.join(teacher_nodes)}."
        )
    return [list(teacher_nodes).index(n) for n in student_nodes]


def _gaussian_kernel(sigma: float, device) -> tuple:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def to_student_grid(
    teacher_maps: torch.Tensor,
    out_hw: Sequence[int],
    student_stride: float,
    student_scale: float,
    offset: float,
    teacher_stride: float,
    teacher_scale: float = 1.0,
    blur: float = 0.0,
    peak_floor: float = 0.0,
) -> torch.Tensor:
    """Resample teacher maps onto the student's output grid.

    Args:
        teacher_maps: ``(B, N, Ht, Wt)`` teacher confidence maps.
        out_hw: The student's output ``(height, width)``.
        student_stride: The student's output stride.
        student_scale: The student's input scale.
        offset: ``(teacher_crop - student_crop) / 2`` in frame pixels.
        teacher_stride: The teacher's output stride.
        teacher_scale: The teacher's input scale.
        blur: Gaussian blur in teacher output pixels (:func:`blur_sigma`); each map
            keeps its peak height.
        peak_floor: Maps whose peak is at least this are rescaled to a peak of 1.
            0 keeps every peak.

    Returns:
        ``(B, N, h, w)`` maps on the student's grid, in float32.
    """
    y = teacher_maps.float().clamp_min(0)
    if blur > 0:
        peak = y.amax(dim=(2, 3), keepdim=True)
        k, r = _gaussian_kernel(blur, y.device)
        B, C, H, W = y.shape
        z = y.reshape(B * C, 1, H, W)
        z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        z = F.conv2d(F.pad(z, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
        z = z.reshape(B, C, H, W)
        y = z * (peak / z.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6))
    if peak_floor > 0:
        peak = y.amax(dim=(2, 3), keepdim=True)
        y = torch.where(peak >= peak_floor, y / peak.clamp_min(1e-6), y)
    h, w = int(out_hw[0]), int(out_hw[1])
    Ht, Wt = y.shape[-2:]
    args = (student_stride, student_scale, offset, teacher_stride, teacher_scale)
    kx = torch.as_tensor(
        teacher_grid_index(w, *args), dtype=torch.float32, device=y.device
    )
    ky = torch.as_tensor(
        teacher_grid_index(h, *args), dtype=torch.float32, device=y.device
    )
    gx, gy = 2 * kx / (Wt - 1) - 1, 2 * ky / (Ht - 1) - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)
    grid = grid[None].expand(y.shape[0], -1, -1, -1)
    return F.grid_sample(
        y, grid, mode="bilinear", align_corners=True, padding_mode="zeros"
    )


class Teacher:
    """A frozen trained centered-instance model and its geometry against a student.

    Deliberately not an ``nn.Module`` attribute of the student's LightningModule, so
    it is not trained, not moved by Lightning, and not saved in the student's
    checkpoint.

    Args:
        teacher_model_path: The teacher's model directory (or a file in it).
        student_nodes: The student's body part names.
        student_crop_size, student_scale: The student's crop size (frame pixels) and
            input scale.
        student_sigma, student_stride: The student's confidence map sigma and output
            stride.
        teacher_crop_size: The teacher's crop size in frame pixels.
        peak_floor: See :func:`to_student_grid`.
    """

    def __init__(
        self,
        teacher_model_path: str,
        student_nodes: Sequence[str],
        student_crop_size: int,
        student_scale: float,
        student_sigma: float,
        student_stride: int,
        teacher_crop_size: int,
        peak_floor: float = 0.3,
    ):
        """Load the teacher (on the CPU; moved to the batch's device on first use)."""
        from sleap_nn.config.utils import resolve_model_dir
        from sleap_nn.inference.loaders import _load_lightning_module
        from sleap_nn.training.lightning_modules import (
            TopDownCenteredInstanceLightningModule,
        )

        self.path = resolve_model_dir(teacher_model_path)
        module, config, backbone_type = _load_lightning_module(
            TopDownCenteredInstanceLightningModule,
            self.path,
            model_type="centered_instance",
            device="cpu",
        )
        self.module = module.eval().requires_grad_(False)
        head = config.model_config.head_configs.centered_instance.confmaps
        pre = config.data_config.preprocessing
        if not student_nodes:
            raise ValueError("Distillation needs the student's part_names.")
        self.index = match_nodes(list(student_nodes), list(head.part_names))
        self.in_channels = int(
            config.model_config.backbone_config[backbone_type]["in_channels"]
        )
        self.max_stride = int(
            config.model_config.backbone_config[backbone_type]["max_stride"]
        )
        self.stride = float(head.output_stride)
        self.scale = float(pre.get("scale", 1.0) or 1.0)
        self.crop_size = int(teacher_crop_size)
        self.student = (float(student_stride), float(student_scale))
        self.offset = (self.crop_size - int(student_crop_size)) / 2.0
        self.blur = blur_sigma(
            float(student_sigma),
            float(student_scale),
            float(head.sigma),
            self.scale,
            self.stride,
        )
        self.peak_floor = float(peak_floor)
        self.device = None
        logger.info(
            f"Distillation teacher: {self.path} ({self.crop_size} px crops at scale "
            f"{self.scale}, {len(self.index)} of its {len(head.part_names)} body "
            f"parts), blur {self.blur:.2f} teacher output px, peak floor "
            f"{self.peak_floor}."
        )

    @torch.no_grad()
    def maps(self, images: torch.Tensor) -> torch.Tensor:
        """The teacher's own maps for ``(B, C, T, T)`` teacher crops, student's parts."""
        if self.device != images.device:
            self.module.to(images.device)
            self.device = images.device
        x = images
        if self.in_channels == 3 and x.shape[1] == 1:
            x = convert_to_rgb(x)
        elif self.in_channels == 1 and x.shape[1] == 3:
            x = convert_to_grayscale(x)
        if self.scale != 1.0:
            x = resize_image(x, self.scale)
        x = normalize_on_gpu(apply_pad_to_stride(x, self.max_stride))
        with torch.autocast(
            x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"
        ):
            y = self.module.model(x)["CenteredInstanceConfmapsHead"]
        return y[:, self.index].float()

    def targets(self, images: torch.Tensor, out_hw: Sequence[int]) -> torch.Tensor:
        """Teacher crops ``(B, C, T, T)`` -> target maps ``(B, N, h, w)``."""
        return to_student_grid(
            self.maps(images),
            out_hw,
            self.student[0],
            self.student[1],
            self.offset,
            self.stride,
            self.scale,
            self.blur,
            self.peak_floor,
        )
