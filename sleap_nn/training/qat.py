"""NVFP4 quantization-aware training (QAT) of a plain-ViT encoder's linear layers.

The selected ``nn.Linear`` layers are swapped for :class:`NVFP4LinearQAT`, which
fake-quantizes its input and weight to NVFP4 (block-16 FP4 values, FP8 block
scales, fp32 global scale) the way the TensorRT engine of
``sleap-nn export --precision nvfp4`` computes them
(:func:`sleap_nn.export.quantization.formats.nvfp4_fake_quant`, shared with the
exporter), with a straight-through gradient. The quantized weights are the engine's
bit for bit, and so are the quantized activations in fp32 training; under
``16-mixed`` / ``bf16-mixed`` the activations are rounded again to the autocast type.
The activation global scale comes from a running activation ``amax``; the final
``amax`` per layer is saved in the checkpoint and next to it
(``nvfp4_act_amax.json``), where the exporter picks it up.

The swap keeps the state dict unchanged (same keys, same tensors: the statistics
are not module buffers), so a QAT checkpoint loads strictly into a plain model.
Configured by ``trainer_config.qat`` (off by default); see
``docs/guides/quantization-aware-training.md``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from loguru import logger
from torch import nn

from sleap_nn.export.quantization.formats import (
    NVFP4_BLOCK_SIZE,
    NVFP4_GLOBAL_DIV,
    NVFP4_MIN_GLOBAL_SCALE,
    nvfp4_fake_quant,
)

#: The formats QAT supports.
QAT_FORMATS = ("nvfp4",)
#: Training steps between checks for non-finite inputs (each check syncs once).
NONFINITE_CHECK_EVERY = 500


class NVFP4LinearQAT(nn.Linear):
    """``nn.Linear`` with NVFP4 fake quantization of its input and weight.

    Forward: ``linear(fq(x, g_a), fq(W, g_w), b)`` with ``fq`` =
    :func:`~sleap_nn.export.quantization.formats.nvfp4_fake_quant` along the
    input dimension, ``g_w = amax(W) / 2688`` and ``g_a = amax / 2688`` where, in
    training, ``amax = max(batch amax, running EMA of batch amaxes)`` and, in
    eval, the running maximum seen in training (the value exported). Gradients
    pass straight through the rounding.

    The activation statistics are plain tensor attributes (moved to the input's
    device on use), not buffers: the state dict holds exactly ``weight`` /
    ``bias``, and float-buffer machinery (weight EMA, dtype casts, DDP buffer
    broadcasts) leaves them alone. Each process tracks its own (their maximum is
    saved, :class:`QATAmaxCheckpoint`). A training batch
    whose input holds inf / NaN (e.g. an fp16 overflow) leaves them as they were
    (counted, and reported once by :meth:`check_nonfinite`), so one bad batch
    cannot poison the scale of every later one. The statistics are updated in
    every training forward, so the layer refuses gradient checkpointing (a
    recomputed forward would update them again; see :func:`wrap_linears_nvfp4`).

    Args:
        in_features: Input size (a multiple of ``block_size``).
        out_features: Output size.
        bias: With a bias.
        block_size: Values per FP8 block scale (16, as TensorRT).
        amax_ema_decay: Decay of the running activation ``amax`` EMA.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        block_size: int = NVFP4_BLOCK_SIZE,
        amax_ema_decay: float = 0.98,
        device=None,
        dtype=None,
    ) -> None:
        """Build the layer; see the class docstring."""
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        if in_features % block_size:
            raise ValueError(
                f"in_features={in_features} is not a multiple of block_size={block_size}."
            )
        self.block_size = int(block_size)
        self.amax_ema_decay = float(amax_ema_decay)
        self.quant_enabled = True
        self.reset_act_stats()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        block_size: int = NVFP4_BLOCK_SIZE,
        amax_ema_decay: float = 0.98,
    ) -> "NVFP4LinearQAT":
        """A QAT layer sharing ``linear``'s parameters (no copy)."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            block_size=block_size,
            amax_ema_decay=amax_ema_decay,
            device="meta",
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        mod.train(linear.training)
        return mod

    def to_linear(self) -> nn.Linear:
        """A plain ``nn.Linear`` sharing this layer's parameters."""
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device="meta",
        )
        lin.weight = self.weight
        lin.bias = self.bias
        lin.train(self.training)
        return lin

    def reset_act_stats(self) -> None:
        """Forget the activation statistics."""
        self._amax_ema = torch.zeros((), dtype=torch.float32)
        self._amax_max = torch.zeros((), dtype=torch.float32)
        self._n_nonfinite = torch.zeros((), dtype=torch.long)
        self._n_train_steps = 0
        self._nonfinite_reported = False

    def _stats_to(self, device: torch.device) -> None:
        if self._amax_max.device != device:
            self._amax_ema = self._amax_ema.to(device)
            self._amax_max = self._amax_max.to(device)
            self._n_nonfinite = self._n_nonfinite.to(device)

    def check_nonfinite(self, name: str = "") -> int:
        """How many training batches had a non-finite input; warns once if any.

        Those batches are left out of the statistics. Checked every
        :data:`NONFINITE_CHECK_EVERY` training steps and when the amax is
        collected (it reads a device counter: one host sync).
        """
        n = int(self._n_nonfinite.item())
        if n and not self._nonfinite_reported:
            self._nonfinite_reported = True
            logger.warning(
                f"NVFP4 QAT layer {name or getattr(self, 'qat_name', '') or ''}: "
                f"{n} training batch(es) had inf / NaN inputs (e.g. an fp16 "
                "overflow); they were left out of its activation amax."
            )
        return n

    @property
    def act_amax(self) -> float:
        """The activation ``amax`` to export (running max; 0 before any batch)."""
        return float(torch.maximum(self._amax_max, self._amax_ema).item())

    def set_act_amax(self, amax: float) -> None:
        """Seed the statistics with a saved ``amax`` (resume, or a QAT warm start)."""
        amax = float(amax)
        if not math.isfinite(amax) or amax < 0:
            raise ValueError(f"An activation amax must be finite, got {amax!r}.")
        dev = self._amax_max.device
        self._amax_max = torch.tensor(amax, dtype=torch.float32, device=dev)
        self._amax_ema = self._amax_max.clone()

    @torch.no_grad()
    def _act_global_scale(self, x: torch.Tensor) -> torch.Tensor:
        self._stats_to(x.device)
        batch = x.detach().float().abs().amax().clamp_min(NVFP4_MIN_GLOBAL_SCALE)
        if self.training:
            # Branch-free (no host sync): a non-finite batch keeps the statistics.
            finite = torch.isfinite(batch)
            seeded = self._amax_max > 0
            d = self.amax_ema_decay
            ema = torch.where(seeded, self._amax_ema * d + batch * (1.0 - d), batch)
            mx = torch.where(seeded, torch.maximum(self._amax_max, batch), batch)
            self._amax_ema = torch.where(finite, ema, self._amax_ema)
            self._amax_max = torch.where(finite, mx, self._amax_max)
            self._n_nonfinite = self._n_nonfinite + (~finite).long()
            self._n_train_steps += 1
            if self._n_train_steps % NONFINITE_CHECK_EVERY == 0:
                self.check_nonfinite()
            amax = torch.where(
                finite, torch.maximum(batch, self._amax_ema), self._amax_ema
            )
        else:
            amax = torch.where(
                self._amax_max > 0,
                self._amax_max,
                torch.where(self._amax_ema > 0, self._amax_ema, batch),
            )
        return (amax / NVFP4_GLOBAL_DIV).clamp_min(NVFP4_MIN_GLOBAL_SCALE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantized linear (plain linear when ``quant_enabled`` is off)."""
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        g_a = self._act_global_scale(x)
        with torch.no_grad():
            w_amax = self.weight.detach().float().abs().amax()
            g_w = (w_amax / NVFP4_GLOBAL_DIV).clamp_min(NVFP4_MIN_GLOBAL_SCALE)
        x_q = nvfp4_fake_quant(x, g_a, self.block_size)
        w_q = nvfp4_fake_quant(self.weight, g_w, self.block_size)
        return F.linear(x_q, w_q, self.bias)

    def extra_repr(self) -> str:
        """``nn.Linear``'s repr plus the format."""
        return f"{super().extra_repr()}, nvfp4 block={self.block_size}"


def _set_module(root: nn.Module, name: str, module: nn.Module) -> None:
    parent_name, _, attr = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, attr, module)


def wrap_linears_nvfp4(
    model: nn.Module,
    targets: Optional[Sequence[str]] = None,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    amax_ema_decay: float = 0.98,
) -> List[str]:
    """Swap the target ``nn.Linear`` layers of ``model`` for :class:`NVFP4LinearQAT`.

    Args:
        model: The network (a :class:`~sleap_nn.architectures.model.Model`).
        targets: Module-name globs; ``None``: every linear layer of the plain-ViT
            encoder (as ``sleap-nn export --precision nvfp4`` quantizes).
        block_size: NVFP4 block size.
        amax_ema_decay: Running activation ``amax`` EMA decay.

    Returns:
        The wrapped module names (relative to ``model``).

    Raises:
        ValueError: ``model`` uses gradient checkpointing: its recomputed forward
            would update the activation statistics a second time and quantize with
            another scale than the loss was computed with.
    """
    from sleap_nn.export.quantization.targets import select_quant_targets

    if uses_gradient_checkpointing(model):
        raise ValueError(
            "NVFP4 QAT cannot run with gradient checkpointing (the recomputed "
            "forward would update the activation statistics again and quantize "
            "with another scale than the loss pass): turn off "
            "model_config.backbone_config.pretrained.gradient_checkpointing."
        )

    chosen = select_quant_targets(model, list(targets) if targets else None, block_size)
    wrapped = []
    for name, lin in chosen.items():
        if isinstance(lin, NVFP4LinearQAT):
            continue
        qat = NVFP4LinearQAT.from_linear(
            lin, block_size=block_size, amax_ema_decay=amax_ema_decay
        )
        qat.qat_name = name  # for messages
        _set_module(model, name, qat)
        wrapped.append(name)
    return wrapped


def uses_gradient_checkpointing(model: nn.Module) -> bool:
    """Whether any part of ``model`` recomputes its forward in backward.

    The flags of timm models (``grad_checkpointing``), Hugging Face layers
    (``gradient_checkpointing``) and sleap-nn's timm route
    (``PretrainedBackbone._timm_grad_ckpt``).
    """
    flags = ("grad_checkpointing", "gradient_checkpointing", "_timm_grad_ckpt")
    return any(getattr(m, f, False) is True for m in model.modules() for f in flags)


def unwrap_linears(model: nn.Module) -> List[str]:
    """Swap every :class:`NVFP4LinearQAT` back to ``nn.Linear`` (parameters kept)."""
    names = [n for n, m in model.named_modules() if isinstance(m, NVFP4LinearQAT)]
    for name in names:
        _set_module(model, name, model.get_submodule(name).to_linear())
    return names


def qat_layers(model: nn.Module) -> Dict[str, NVFP4LinearQAT]:
    """``{module name: layer}`` of the QAT layers in ``model``."""
    return {n: m for n, m in model.named_modules() if isinstance(m, NVFP4LinearQAT)}


def collect_act_amax(
    model: nn.Module, reduce: Optional[Callable[[List[float]], List[float]]] = None
) -> Dict[str, float]:
    """The activation ``amax`` of every QAT layer that has seen a training batch.

    Layers that never ran in training are left out (they have no range); the
    exporter then refuses to quantize them unless calibrated. Reports layers that
    skipped non-finite batches (:meth:`NVFP4LinearQAT.check_nonfinite`).

    Args:
        model: The network.
        reduce: Maps the ``amax`` of all QAT layers (module order, the same in every
            process) to the values to report, e.g. the maximum over DDP ranks.

    Raises:
        ValueError: A non-finite amax (it would be lost, or poison the export).
    """
    out = {}
    layers = qat_layers(model)
    for name, m in layers.items():
        m.check_nonfinite(name)
    values = [m.act_amax for m in layers.values()]
    if reduce is not None and values:
        values = reduce(values)
    for name, amax in zip(layers, values):
        if not math.isfinite(amax):
            raise ValueError(f"QAT layer {name!r} has a non-finite amax ({amax!r}).")
        if amax > 0:
            out[name] = amax
    return out


def load_act_amax(model: nn.Module, amax: Mapping[str, float]) -> int:
    """Seed the QAT layers' statistics from a saved ``amax`` map; returns how many."""
    n = 0
    for name, m in qat_layers(model).items():
        if name in amax:
            m.set_act_amax(float(amax[name]))
            n += 1
    return n


def set_quant_enabled(model: nn.Module, enabled: bool) -> int:
    """Turn fake quantization on or off in every QAT layer; returns how many."""
    layers = qat_layers(model)
    for m in layers.values():
        m.quant_enabled = bool(enabled)
    return len(layers)


class QATAmaxCheckpoint(Callback):
    """Save the QAT layers' activation ``amax`` with every checkpoint.

    Writes it into the checkpoint (``checkpoint["nvfp4_act_amax"]``, the JSON
    form of :mod:`sleap_nn.export.quantization.calibration`) and, on rank 0,
    to ``nvfp4_act_amax.json`` in ``dirpath`` (the run directory). Under DDP each
    process tracks its own batches: the saved ``amax`` is the maximum over the ranks
    (Lightning runs this hook on every rank). Resuming from a checkpoint seeds the
    layers' statistics from it.

    Args:
        dirpath: Where to write the sidecar; ``None``: checkpoint entry only.
    """

    def __init__(self, dirpath: Optional[Union[str, Path]] = None):
        """Store the sidecar directory."""
        super().__init__()
        self.dirpath = Path(dirpath) if dirpath is not None else None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        """Add the amax to the checkpoint and refresh the sidecar."""
        from sleap_nn.export.quantization.calibration import (
            AMAX_CHECKPOINT_KEY,
            AMAX_SIDECAR,
            amax_to_json,
            save_act_amax,
        )

        model = getattr(pl_module, "model", pl_module)
        reduce = None
        if getattr(trainer, "world_size", 1) > 1:
            # A collective call: every rank must save the checkpoint (as Lightning's
            # callbacks do). A rank-0-only `trainer.save_checkpoint` would hang here.

            def reduce(values):
                t = torch.tensor(values, device=pl_module.device)
                # MAX does not order NaN: as inf, every rank sees (and raises on) it.
                t = torch.nan_to_num(t, nan=math.inf, posinf=math.inf)
                return trainer.strategy.reduce(t, reduce_op="max").tolist()

        amax = collect_act_amax(model, reduce)
        if not amax:
            return
        block = next(iter(qat_layers(model).values())).block_size
        extra = {
            "source": "quantization-aware training",
            "global_step": int(trainer.global_step),
        }
        checkpoint[AMAX_CHECKPOINT_KEY] = amax_to_json(amax, block, **extra)
        if self.dirpath is not None and trainer.is_global_zero:
            self.dirpath.mkdir(parents=True, exist_ok=True)
            save_act_amax(self.dirpath / AMAX_SIDECAR, amax, block, **extra)

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        """Seed the QAT layers from a resumed checkpoint's amax."""
        from sleap_nn.export.quantization.calibration import (
            AMAX_CHECKPOINT_KEY,
            parse_act_amax,
        )

        data = checkpoint.get(AMAX_CHECKPOINT_KEY)
        if data:
            load_act_amax(getattr(pl_module, "model", pl_module), parse_act_amax(data))
