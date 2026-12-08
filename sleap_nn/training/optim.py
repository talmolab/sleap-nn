"""Optimizer parameter-group helpers (weight decay / no-decay split).

The ViT fine-tuning recipes (ViTPose, MAE, DINOv2, timm) apply weight decay to the
weight matrices / conv kernels only: biases, normalization weights, any other 1-D
parameter, and the learned position embeddings and CLS / register / mask tokens
are trained without it. `split_weight_decay` applies that rule to an existing list
of optimizer param groups (e.g. the per-depth groups `layer_decay` makes), so
every learning-rate group keeps its learning rate and gets the right decay.

`resolve_encoder_lr_options` reads the encoder learning-rate knobs
(``encoder_lr_scale`` / ``layer_decay``) from ``trainer_config.optimizer``, falling
back to their deprecated location on ``backbone_config.pretrained``.

`SPDAdamW` is AdamW with Selective Projection Decay toward the pretrained weights
(``optimizer_name: SPDAdamW``).
"""

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch import nn

# Learned position embeddings / special tokens (names from timm, HF transformers
# and torchvision), plus Swin's relative-position table and Swinv2's attention
# temperature. Matched as a whole dotted-name component.
_NO_DECAY_NAME_RE = re.compile(
    r"(?:^|\.)(?:pos_embed|pos_embedding|position_embedding|position_embeddings|"
    r"absolute_pos_embed|cls_token|class_embedding|reg_token|register_tokens|"
    r"mask_token|dist_token|relative_position_bias_table|logit_scale)(?:$|\.)"
)


def no_weight_decay_names(module: nn.Module) -> Set[str]:
    """Parameter-name prefixes a submodule declares exempt from weight decay.

    timm models (and some others) list their position embeddings / tokens in a
    ``no_weight_decay()`` method, relative to themselves; this collects them for
    every submodule as fully-qualified names under ``module``.

    Args:
        module: The root module (e.g. the LightningModule).

    Returns:
        Fully-qualified names; a parameter is exempt when its name equals one or
        starts with one followed by ``"."``.
    """
    names: Set[str] = set()
    for mod_name, m in module.named_modules():
        fn = getattr(m, "no_weight_decay", None)
        if not callable(fn):
            continue
        try:
            declared = fn()
        except Exception:  # noqa: BLE001 - optional API; ignore odd signatures
            continue
        for n in declared or ():
            names.add(f"{mod_name}.{n}" if mod_name else str(n))
    return names


def is_embedding_or_token(name: str) -> bool:
    """Whether a parameter name is a learned position embedding or special token.

    Args:
        name: Fully-qualified parameter name.
    """
    return bool(_NO_DECAY_NAME_RE.search(name))


def is_no_decay(name: str, param: torch.Tensor, extra_names: Set[str] = ()) -> bool:
    """Whether a parameter trains without weight decay.

    Args:
        name: Fully-qualified parameter name.
        param: The parameter.
        extra_names: Names / name prefixes from `no_weight_decay_names`.
    """
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    if is_embedding_or_token(name):
        return True
    return any(name == n or name.startswith(n + ".") for n in extra_names)


def split_weight_decay(
    groups: Union[Iterable[torch.Tensor], List[Dict[str, Any]]],
    module: nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Split optimizer param groups into decayed and no-decay halves.

    Args:
        groups: A flat iterable of parameters (one group) or a list of param-group
            dicts (``{"params": [...], "lr": ...}``, as made by
            ``LightningModel._trainable_param_groups``). Every key other than
            ``params`` (the group's ``lr``, ...) is kept on both halves.
        module: The module the parameters belong to (used for their names).
        weight_decay: Decay for the weight matrices / kernels.

    Returns:
        Param-group dicts, each with an explicit ``weight_decay`` and a ``name``
        (``"<group>/decay"`` or ``"<group>/no_decay"``, used e.g. by Lightning's
        ``LearningRateMonitor``). Empty halves are dropped.
    """
    groups = list(groups)
    if not groups:
        return []
    if not isinstance(groups[0], dict):
        groups = [{"params": groups, "name": "base"}]
    name_of = {id(p): n for n, p in module.named_parameters()}
    extra = no_weight_decay_names(module)
    out: List[Dict[str, Any]] = []
    for i, group in enumerate(groups):
        rest = {k: v for k, v in group.items() if k != "params"}
        base_name = rest.pop("name", f"group{i}")
        decay, no_decay = [], []
        for p in group["params"]:
            name = name_of.get(id(p), "")
            (no_decay if is_no_decay(name, p, extra) else decay).append(p)
        if decay:
            out.append(
                {
                    **rest,
                    "params": decay,
                    "weight_decay": float(weight_decay),
                    "name": f"{base_name}/decay",
                }
            )
        if no_decay:
            out.append(
                {
                    **rest,
                    "params": no_decay,
                    "weight_decay": 0.0,
                    "name": f"{base_name}/no_decay",
                }
            )
    return out


#: Encoder learning-rate knobs that moved from ``backbone_config.pretrained`` to
#: ``trainer_config.optimizer``, with the backbone key's default (= "not set").
_ENCODER_LR_KEYS = {"encoder_lr_scale": 1.0, "layer_decay": None}
_PRETRAINED_KEY = "model_config.backbone_config.pretrained"


def resolve_encoder_lr_options(
    config: DictConfig, warn: bool = True
) -> Tuple[Optional[float], Optional[float]]:
    """The effective ``(encoder_lr_scale, layer_decay)`` of a training config.

    ``trainer_config.optimizer.<key>`` wins. When it is unset (``None``), a
    non-default ``model_config.backbone_config.pretrained.<key>`` (the location
    before 0.4) is used instead, with a deprecation warning. Setting both to
    different values is an error.

    Args:
        config: The full training config.
        warn: Log the deprecation warning when a backbone key is used.

    Returns:
        ``(encoder_lr_scale, layer_decay)``; ``None`` for a knob that is set in
        neither place (``encoder_lr_scale`` then means ``1.0``).

    Raises:
        ValueError: If the two locations disagree.
    """
    out = []
    for key, backbone_default in _ENCODER_LR_KEYS.items():
        value = OmegaConf.select(
            config, f"trainer_config.optimizer.{key}", default=None
        )
        legacy = OmegaConf.select(config, f"{_PRETRAINED_KEY}.{key}", default=None)
        if legacy is not None and legacy != backbone_default:
            if value is None:
                if warn:
                    logger.warning(
                        f"backbone_config.pretrained.{key} is deprecated; set "
                        f"trainer_config.optimizer.{key}: {legacy} instead."
                    )
                value = legacy
            elif value != legacy:
                raise ValueError(
                    f"trainer_config.optimizer.{key}={value} conflicts with the "
                    f"deprecated backbone_config.pretrained.{key}={legacy}; remove "
                    "the backbone key."
                )
        out.append(value)
    return out[0], out[1]


def migrate_encoder_lr_options(config: DictConfig) -> DictConfig:
    """Move deprecated backbone ``encoder_lr_scale`` / ``layer_decay`` keys in place.

    Writes the resolved values (`resolve_encoder_lr_options`, which warns) to
    ``trainer_config.optimizer`` and resets the ``backbone_config.pretrained``
    keys to their defaults, so a saved ``training_config.yaml`` names each knob
    once, in its new location. A no-op for configs without the backbone keys.

    Args:
        config: The full training config (modified in place).

    Returns:
        The same config.
    """
    scale, decay = resolve_encoder_lr_options(config)
    for key, value in (("encoder_lr_scale", scale), ("layer_decay", decay)):
        if value is not None:
            OmegaConf.update(
                config, f"trainer_config.optimizer.{key}", value, force_add=True
            )
        if OmegaConf.select(config, f"{_PRETRAINED_KEY}.{key}", default=None) not in (
            None,
            _ENCODER_LR_KEYS[key],
        ):
            OmegaConf.update(config, f"{_PRETRAINED_KEY}.{key}", _ENCODER_LR_KEYS[key])
    return config


class SPDAdamW(torch.optim.AdamW):
    """AdamW with Selective Projection Decay (SPD, Tian et al., arXiv 2411.01713).

    Param groups marked ``spd=True`` (the decayed weights of a pretrained encoder)
    are not decayed toward zero. Instead, after the AdamW step ``theta_prev ->
    theta'``, each such tensor is pulled back toward its anchor ``theta_0`` (the
    pretrained weights) when both of these hold (Algorithm 2 of the paper):

    * the loss does not support its deviation from the anchor: the descent direction
      points back, ``c = -g^T (theta_prev - theta_0) < 0``;
    * the step moved it further away anyway (momentum), ``d_new > d_old``, with
      ``d_old = ||theta_prev - theta_0||`` and ``d_new = ||theta' - theta_0||``.

    The pull is ``theta_next = theta' - spd_lambda * r * (theta' - theta_0)`` with
    ``r = max(0, d_new - d_old) / d_new``, so it removes the fraction ``spd_lambda``
    of the increase in distance: ``||theta_next - theta_0|| = d_old + (1 -
    spd_lambda) * (d_new - d_old)``, which is ``d_old`` at ``spd_lambda = 1``. Every
    other step is the plain AdamW step, including all steps the gradient supports
    and the first step away from the anchor (where ``c = 0``).

    Groups without ``spd`` (heads, decoders, biases and norms) get the plain
    AdamW update with their own ``weight_decay``.

    Anchors come from ``spd_anchors`` (``id(param) -> tensor``), else from each SPD
    parameter's value when the optimizer is built. They are kept on the optimizer,
    not in its ``state_dict``: a resumed run re-anchors to the weights it resumes
    from unless anchors are passed again.

    Args:
        params: Parameters or param groups (a group may set ``spd`` and
            ``spd_lambda``).
        lr: Learning rate.
        betas: Adam betas.
        eps: Adam epsilon.
        weight_decay: Decoupled weight decay of non-SPD groups.
        amsgrad: Use AMSGrad.
        spd_lambda: Default projection strength in ``[0, 1]``; ``0`` turns the
            projection off (SPD groups then train as plain AdamW).
        spd_anchors: Optional anchors by parameter id.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
        spd_lambda: float = 0.75,
        spd_anchors: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        """Build the optimizer and snapshot the anchors of the ``spd`` groups."""
        if not 0.0 <= float(spd_lambda) <= 1.0:
            raise ValueError(f"spd_lambda must be in [0, 1], got {spd_lambda}.")
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        self.spd_lambda = float(spd_lambda)
        self._anchors: Dict[int, torch.Tensor] = {}
        self.set_spd_anchors(spd_anchors)

    def set_spd_anchors(
        self, spd_anchors: Optional[Dict[int, torch.Tensor]] = None
    ) -> None:
        """Bind the anchor ``theta_0`` of every parameter in an ``spd=True`` group.

        Args:
            spd_anchors: Anchors by ``id(param)``; a parameter without one is
                anchored to its current value.
        """
        provided = spd_anchors or {}
        for group in self.param_groups:
            if not group.get("spd", False):
                continue
            for p in group["params"]:
                anchor = provided.get(id(p), p.detach())
                self._anchors[id(p)] = (
                    anchor.detach().clone().to(device=p.device, dtype=p.dtype)
                )

    @torch.no_grad()
    def step(self, closure=None):
        """One AdamW step, then the selective projection of ``spd=True`` groups.

        A closure (as Lightning passes) runs first, with gradients enabled, so the
        projection sees this step's final gradients.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        saved: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
        orig_wds: List[Tuple[dict, float]] = []
        for group in self.param_groups:
            if not group.get("spd", False):
                continue
            lam = float(group.get("spd_lambda", self.spd_lambda))
            if lam <= 0.0:
                continue
            # The projection replaces decay toward zero on these weights.
            orig_wds.append((group, group["weight_decay"]))
            group["weight_decay"] = 0.0
            for p in group["params"]:
                if p.grad is None:
                    continue
                anchor = self._anchors.get(id(p))
                if anchor is None:
                    anchor = p.detach().clone()
                    self._anchors[id(p)] = anchor
                elif anchor.device != p.device or anchor.dtype != p.dtype:
                    anchor = anchor.to(device=p.device, dtype=p.dtype)
                    self._anchors[id(p)] = anchor
                saved.append((p, p.detach().clone(), p.grad.detach(), lam))

        try:
            super().step(closure=None)
        finally:
            for group, wd in orig_wds:
                group["weight_decay"] = wd

        for p, prev, grad, lam in saved:
            anchor = self._anchors[id(p)]
            # Cut the growth of the distance to the anchor, only where the gradient
            # points back to it (see the class docstring). Branchless, so no host
            # sync per tensor.
            prev_deviation = (prev - anchor).float()
            unsupported = torch.sum(grad.float() * prev_deviation) > 0.0
            d_old = torch.linalg.vector_norm(prev_deviation)
            deviation = p - anchor
            d_new = torch.linalg.vector_norm(deviation.float()).clamp_min(1e-12)
            ratio = (lam * (d_new - d_old).clamp_min(0.0) / d_new).clamp(0.0, 1.0)
            ratio = torch.where(unsupported, ratio, torch.zeros_like(ratio))
            p.addcmul_(deviation, ratio.to(dtype=p.dtype), value=-1.0)

        return loss
