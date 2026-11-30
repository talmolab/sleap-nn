"""Gram anchoring of a fine-tuned ViT encoder to its frozen pretrained original.

Gram anchoring (DINOv3, arXiv 2508.10104, Sec. 4.3) keeps the patch-to-patch
similarity structure of a fine-tuned encoder close to the pretrained one. On a
random sub-batch of ``m`` images it compares the student's last-tap patch tokens
``X_S (m, P, D)`` with those of a frozen copy of the pretrained encoder ``X_G``
(optionally run at ``scale_factor`` times the resolution and resized back to the
student's token grid):

    L_Gram = || X_S X_S^T - X_G X_G^T ||_F^2 / (m * P^2)

with every token L2-normalized along ``D``.

With ``gram_anchor_psc_k > 0`` the teacher tokens first lose their top-``k``
principal directions measured on uniform white noise at the teacher's final
layer (subspace cancellation): ``X_G <- X_G (I - V V^T)``.

The teacher is not an ``nn.Module`` child of the LightningModule, so it is never
in the model's ``state_dict`` or checkpoints, and it is built only by the
training factory (``LightningModel.get_lightning_model_from_config``), never at
inference. Configured by ``trainer_config.gram_anchoring``
(:class:`~sleap_nn.config.trainer_config.GramAnchoringConfig`).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from loguru import logger

#: ImageNet mean / std used when no backbone normalization function is given.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3GramAnchor:
    """A frozen pretrained timm ViT teacher and the Gram anchoring loss.

    Args:
        model_name: timm Hub id of the teacher (used when ``teacher_enc`` is not
            given).
        weight: Loss weight (applied by the caller).
        sub_batch_size: Images per step the teacher runs on.
        scale_factor: Teacher input resolution multiplier (``1`` or ``2``).
        weights: Load the teacher's pretrained weights when building it from
            ``model_name``.
        revision: Hub revision when building from ``model_name``.
        teacher_enc: A ready teacher encoder (a transformers ``TimmWrapperModel``
            or a timm ViT with ``forward_intermediates``); skips the Hub load.
        gram_anchor_psc_k: Number of white-noise principal directions to remove
            from the teacher tokens (``0``: none).
        psc_noise_hw: Size of the white-noise images for the subspace.
        psc_noise_batch: Number of white-noise images.
        psc_seed: Seed of the white noise.
        pretrained: Whether ``teacher_enc`` holds pretrained weights (read by
            ``SPDAdamW`` to anchor on them). Ignored when the teacher is built
            from ``model_name`` (then ``weights`` decides).
    """

    def __init__(
        self,
        model_name: str = "timm/vit_base_patch16_dinov3.lvd1689m",
        *,
        weight: float = 0.05,
        sub_batch_size: int = 8,
        scale_factor: int = 1,
        weights: bool = True,
        revision: Optional[str] = None,
        teacher_enc: Optional[torch.nn.Module] = None,
        gram_anchor_psc_k: int = 0,
        psc_noise_hw: Tuple[int, int] = (768, 768),
        psc_noise_batch: int = 4,
        psc_seed: int = 42,
        pretrained: bool = True,
    ) -> None:
        """Build (or adopt) the frozen teacher."""
        self.model_name = str(model_name)
        self.weight = float(weight)
        self.sub_batch_size = int(sub_batch_size)
        self.scale_factor = int(scale_factor)
        if self.scale_factor not in (1, 2):
            raise ValueError(f"scale_factor must be 1 or 2, got {self.scale_factor}.")
        self.revision = revision
        self.gram_anchor_psc_k = int(gram_anchor_psc_k)
        if self.gram_anchor_psc_k < 0:
            raise ValueError(
                f"gram_anchor_psc_k must be >= 0, got {self.gram_anchor_psc_k}."
            )
        self.psc_noise_hw = (int(psc_noise_hw[0]), int(psc_noise_hw[1]))
        self.psc_noise_batch = int(psc_noise_batch)
        self.psc_seed = int(psc_seed)
        self._device: Optional[torch.device] = None
        self._psc_basis: Optional[torch.Tensor] = None

        if teacher_enc is not None:
            self.teacher = teacher_enc
            self.pretrained = bool(pretrained)
        else:
            self.pretrained = bool(weights)
            from transformers import AutoConfig

            from sleap_nn.architectures.pretrained import _build_timm_wrapper

            hf_config = AutoConfig.from_pretrained(self.model_name, revision=revision)
            self.teacher = _build_timm_wrapper(
                self.model_name, hf_config, weights=weights, revision=revision
            )
        logger.info(
            f"Gram anchoring: teacher '{self.model_name}', "
            f"sub-batch {self.sub_batch_size}, scale {self.scale_factor}x, "
            f"weight {self.weight}, psc_k {self.gram_anchor_psc_k}."
        )

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def _ensure_device(self, device: torch.device) -> None:
        if self._device != device:
            self.teacher.to(device=device)
            self.teacher.eval()
            if self._psc_basis is not None:
                self._psc_basis = self._psc_basis.to(device=device)
            self._device = device

    def pretrained_encoder_state_dict(self) -> Dict[str, torch.Tensor]:
        """The frozen teacher's weights (detached, on the CPU)."""
        return {k: v.detach().cpu() for k, v in self.teacher.state_dict().items()}

    def _teacher_last_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """The teacher's final-normed last-block token map ``(m, D, gh, gw)``."""
        timm_model = getattr(self.teacher, "timm_model", self.teacher)
        n_blocks = len(timm_model.blocks)
        maps = timm_model.forward_intermediates(
            x,
            indices=[n_blocks - 1],
            output_fmt="NCHW",
            intermediates_only=True,
        )
        feat = maps[-1]
        norm = getattr(timm_model, "norm", None) or getattr(timm_model, "fc_norm", None)
        if norm is not None:
            feat = norm(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return feat

    @staticmethod
    def _imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype)
        std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype)
        return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

    def get_psc_basis(
        self,
        device: torch.device,
        normalize_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """The white-noise subspace ``V (D, k)`` of the teacher's final layer.

        The top-``k`` eigenvectors of the token covariance of the teacher's final
        layer on ``psc_noise_batch`` seeded uniform white-noise images. Computed
        once and cached.

        Args:
            device: Device to compute on.
            normalize_fn: Maps ``[0, 1]`` images to the teacher's input
                normalization (default: ImageNet mean / std).

        Returns:
            ``(D, k)`` orthonormal basis (``k`` capped at ``D``).
        """
        self._ensure_device(device)
        if self._psc_basis is not None:
            return self._psc_basis

        k = self.gram_anchor_psc_k
        h, w = self.psc_noise_hw
        b = max(1, self.psc_noise_batch)
        gen = torch.Generator(device="cpu").manual_seed(self.psc_seed)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_noise = torch.rand((b, 3, h, w), generator=gen, dtype=torch.float32)
                x_noise = x_noise.to(device=device)
                norm = normalize_fn or self._imagenet_normalize
                x_noise = norm(x_noise)
            amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_last = self._teacher_last_tokens(x_noise)  # (b, D, gh, gw)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_tok = (
                    f_last.float()
                    .permute(0, 2, 3, 1)
                    .reshape(-1, f_last.shape[1])
                    .double()
                )
                k_eff = min(k, int(x_tok.shape[1]))
                cov = (x_tok.transpose(0, 1) @ x_tok) / float(max(x_tok.shape[0], 1))
                evals, evecs = torch.linalg.eigh(cov)
                order = torch.argsort(evals, descending=True)
                evals_sorted = evals[order].clamp(min=0.0)
                basis = evecs[:, order[:k_eff]].to(dtype=torch.float32).contiguous()
                energy = float(
                    (
                        evals_sorted[:k_eff].sum() / evals_sorted.sum().clamp(min=1e-12)
                    ).item()
                )
        self._psc_basis = basis
        logger.info(
            f"Gram anchoring white-noise subspace: {tuple(basis.shape)}, "
            f"{energy:.5f} of the noise token energy."
        )
        return self._psc_basis

    def compute_loss(
        self,
        student_last_tap: torch.Tensor,
        x_01: torch.Tensor,
        normalize_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Unweighted Gram loss between the student's tokens and the teacher's.

        Args:
            student_last_tap: ``(B, D, gh, gw)`` student last-tap token map.
            x_01: ``(B, C, H, W)`` the student's input in ``[0, 1]`` (before the
                backbone's normalization).
            normalize_fn: The backbone's normalization of ``[0, 1]`` inputs
                (default: ImageNet mean / std).

        Returns:
            Scalar ``||X_S X_S^T - X_G X_G^T||_F^2 / (m * P^2)``.
        """
        batch, _, gh, gw = student_last_tap.shape
        device = student_last_tap.device
        self._ensure_device(device)

        m = min(self.sub_batch_size, batch)
        if m <= 0:
            return student_last_tap.new_zeros((), dtype=torch.float32)
        if m < batch:
            idx = torch.randperm(batch, device=device)[:m]
            f_s = student_last_tap[idx]
            x_sub = x_01[idx]
        else:
            f_s = student_last_tap
            x_sub = x_01

        norm = normalize_fn or self._imagenet_normalize
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_t = x_sub.float()
                if x_t.shape[1] == 1:
                    x_t = x_t.expand(-1, 3, -1, -1)
                if self.scale_factor != 1:
                    x_t = F.interpolate(
                        x_t,
                        scale_factor=float(self.scale_factor),
                        mode="bicubic",
                        align_corners=False,
                    )
                x_t = norm(x_t)
            amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_g = self._teacher_last_tokens(x_t)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                if f_g.shape[-2:] != (gh, gw):
                    f_g = F.interpolate(
                        f_g.float(), size=(gh, gw), mode="bicubic", align_corners=False
                    )
                x_g = f_g.float().flatten(2).transpose(1, 2)  # (m, P, D)
                if self.gram_anchor_psc_k > 0:
                    basis = self.get_psc_basis(device, normalize_fn=normalize_fn)
                    x_g = x_g - (x_g @ basis) @ basis.transpose(0, 1)
                x_g = F.normalize(x_g, p=2, dim=-1, eps=1e-6)
                g_g = torch.bmm(x_g, x_g.transpose(1, 2))  # (m, P, P)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            x_s = F.normalize(
                f_s.float().flatten(2).transpose(1, 2), p=2, dim=-1, eps=1e-6
            )
            g_s = torch.bmm(x_s, x_s.transpose(1, 2))
            return F.mse_loss(g_s, g_g)


def build_gram_anchor(config, backbone) -> Optional[DINOv3GramAnchor]:
    """The Gram anchor of ``trainer_config.gram_anchoring``, or ``None`` when off.

    When the teacher is the backbone's own model (``teacher_model_name`` unset or
    equal to ``pretrained.model_name``) and the backbone kept its pretrained
    weights, the teacher is a frozen copy of the backbone's encoder with those
    weights, so nothing is downloaded again. Otherwise it is built from the Hub.

    Args:
        config: The full training config.
        backbone: The model's backbone.

    Returns:
        The anchor, or ``None`` when ``gram_anchoring`` is unset or disabled.

    Raises:
        ValueError: If the backbone is not a ``pretrained`` timm ViT.
    """
    import copy

    from omegaconf import OmegaConf

    ga_cfg = OmegaConf.select(config, "trainer_config.gram_anchoring", default=None)
    if ga_cfg is None or not bool(ga_cfg.get("enabled", False)):
        return None
    enc = getattr(backbone, "enc", None)
    if enc is None or not getattr(backbone, "is_timm", False):
        raise ValueError(
            "trainer_config.gram_anchoring needs a `pretrained` backbone built from a "
            "timm ViT (a `timm/...` model_name)."
        )
    own_name = OmegaConf.select(
        config, "model_config.backbone_config.pretrained.model_name", default=None
    )
    t_name = ga_cfg.get("teacher_model_name", None) or own_name
    kwargs = dict(
        weight=float(ga_cfg.get("weight", 0.05)),
        sub_batch_size=int(ga_cfg.get("sub_batch_size", 8)),
        scale_factor=int(ga_cfg.get("scale_factor", 1)),
        weights=bool(ga_cfg.get("teacher_weights", True)),
        gram_anchor_psc_k=int(ga_cfg.get("gram_anchor_psc_k", 0) or 0),
    )
    snapshot = getattr(backbone, "_pretrained_sd", None)
    if t_name == own_name and (snapshot is not None or not kwargs["weights"]):
        teacher = copy.deepcopy(enc)
        if snapshot is not None:
            teacher.load_state_dict(snapshot)
        return DINOv3GramAnchor(
            str(t_name),
            teacher_enc=teacher,
            pretrained=snapshot is not None,
            **kwargs,
        )
    return DINOv3GramAnchor(str(t_name), **kwargs)
