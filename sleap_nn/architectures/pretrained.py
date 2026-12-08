"""Pretrained image backbones from HuggingFace `transformers` as sleap-nn encoders.

This module wires external pretrained vision encoders (via
`transformers.AutoBackbone` / the model-specific ``*Backbone`` classes) into the
existing :class:`sleap_nn.architectures.model.Model` contract, so any head
(pose, centroid, segmentation, class-vectors) can sit on a frozen or fine-tuned
foundation/ImageNet backbone. It reuses the same backbone dict-contract as the
native UNet/ConvNeXt/SwinT wrappers — no new `Model` class and no head changes.

Three integration surfaces are supported (the wrapper auto-selects, or you can
force via ``mode``):

* **Case A — hierarchical encoder + sleap decoder** (``mode="decoder"``). A
  hierarchical backbone (ConvNeXtV2, ResNet, Swinv2, DINOv3-ConvNeXt, ...) emits
  a multi-scale ``feature_maps`` pyramid (strides 4/8/16/32). We feed those maps
  as skip connections into the existing
  :class:`sleap_nn.architectures.encoder_decoder.Decoder` (exactly what
  `ConvNextWrapper`/`SwinTWrapper` do for torchvision), so spatial heads work
  unchanged. This is the primary path for pose/segmentation/centroid models.

* **Case B — encoder-only pooled bottleneck** (``mode="encoder"``). An isotropic
  ViT (DINOv2 / DINOv2-with-registers) emits a single spatial bottleneck map
  (CLS/register tokens stripped, LayerNorm applied). We expose it as
  ``middle_output`` with ``middle_blocks[-1].filters == hidden_size`` so a pooled
  head (class-vectors / re-ID / embedding) consumes it. No decoder is built.

* **Case C — plain ViT + feature-pyramid neck + sleap decoder**
  (``mode="decoder"`` on an isotropic ViT; also what ``"auto"`` resolves to when
  the model has a spatial head). Any HuggingFace vision transformer -- DINOv2/v3,
  CLIP, SigLIP/SigLIP2, ViT, MAE, BEiT, I-JEPA, AIMv2, ... -- is loaded through
  ``AutoModel`` (its vision tower only, for two-tower checkpoints like CLIP) and
  run with ``output_hidden_states=True``. Selected transformer layers are cut out
  of the token sequence (prefix tokens -- CLS, registers -- stripped by count),
  reshaped to a grid, and turned into a stride ``s/4 .. 2s`` pyramid by
  :class:`~sleap_nn.architectures.vit_neck.ViTPyramidNeck`, which then feeds the
  same decoder as Case A. The input is resampled so the token grid lands on a
  power-of-two stride ``s`` (a patch-14 DINOv2 runs at an effective stride of
  16), so the rest of sleap-nn's stride bookkeeping is unchanged. Models that
  ship no ``*Backbone`` class (CLIP, SigLIP, ...) also use this extractor for
  Case B. With ``vit_decoder="classic"`` / ``"simple"`` the neck and decoder
  are replaced by a ViTPose-style head
  (:class:`~sleap_nn.architectures.vit_neck.ViTPoseDecoder`) that upsamples the
  last token map (by default through the encoder's own pretrained final norm)
  straight to the output stride.

* **Tapped token maps only** (``mode="tokens"``, the ``bbox_detr`` backbone,
  :class:`sleap_nn.architectures.detr.pretrained_vit.PretrainedDetrBackbone`).
  The plain-ViT hidden-state path of Case C without the neck or decoder:
  ``forward`` returns the tapped layers as stride-``token_stride`` maps (prefix
  tokens dropped), each through the encoder's pretrained final norm, as RF-DETR
  taps its DINOv2.

Key behaviors baked in here (rather than in the data pipeline, which is uint8 /
[0, 1] only): model-specific mean/std normalization (read from the matching
`AutoImageProcessor`, or passed explicitly), grayscale->3ch is handled upstream
in `Model.forward`, a `float32` dtype force (transformers v5 defaults to
``dtype="auto"`` which can silently load fp16/bf16), an optional pinned
``revision``, and a one-shot **stride probe** (HF backbones do not expose
stride metadata).
"""

import inspect
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch import nn

from sleap_nn.architectures.common import FreezableEncoderMixin, run_encoder
from sleap_nn.architectures.encoder_decoder import Decoder
from sleap_nn.architectures.prompt_adapter import (
    HierarchicalPromptAdapter,
    SpatialPromptAdapter,
    TokenSpacePromptAdapter,
)
from sleap_nn.architectures.simcc_head import (
    SimCCSpec,
    SimCCStride8Neck,
    SimCCStride16Neck,
    is_simcc_vit_decoder,
    parse_simcc_decoder_spec,
)
from sleap_nn.architectures.vit_neck import (
    PYRAMID_SCALES,
    VIT_DIRECT_DECODERS,
    VIT_PIXSHUF_DECODERS,
    DetailStem,
    PixelShufflePoseDecoder,
    SAGEMultiDepthFusion,
    ViTDetailSkip,
    ViTPoseDecoder,
    ViTPyramidNeck,
)

# ImageNet stats, used as a last-resort normalization default when a model does
# not ship an `AutoImageProcessor` (most HF vision models do).
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Config `model_type` strings that are isotropic (single-scale) ViTs. They have
# no stage pyramid for Case A: a spatial head routes them to Case C (pyramid
# neck), a pooled-only model to Case B.
_ISOTROPIC_MODEL_TYPES = {
    "vit",
    "deit",
    "beit",
    "dinov2",
    "dinov2_with_registers",
    "dinov2-with-registers",
    "dinov3_vit",
    "dinov3-vit",
    "ijepa",
    "vitdet",
    "vit_det",
    "vit_mae",
    "vit_msn",
}


# Leaf names of the final (post-encoder) norm of HF/timm vision transformers:
# DINOv2/ViT/MAE `layernorm`, DINOv3/timm `norm`, CLIP/SigLIP `post_layernorm`.
_FINAL_NORM_NAMES = ("layernorm", "norm", "post_layernorm", "final_layernorm")


def _import_transformers():
    """Lazily import `transformers`, with an actionable error if it is missing."""
    try:
        import transformers  # noqa: F401

        return transformers
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        message = (
            "Pretrained backbones require the `transformers` package, which is an "
            "optional dependency. Install it with `pip install 'sleap-nn[backbones]'` "
            "(or `uv sync --extra backbones`)."
        )
        logger.error(message)
        raise ImportError(message) from e


class _FiltersHolder(nn.Module):
    """Parameter-free module carrying an int ``filters`` attribute.

    :class:`sleap_nn.architectures.model.Model` reads
    ``backbone.middle_blocks[-1].filters`` to size the class-vectors head. Native
    wrappers expose a real conv block here; a pretrained encoder feeds the raw
    bottleneck to the decoder/head, so this lightweight holder satisfies the
    contract without adding parameters.
    """

    def __init__(self, filters: int) -> None:
        super().__init__()
        self.filters = int(filters)


class _LeadingBlocks(nn.ModuleList):
    """A transformer block list that runs only its first ``num_active`` blocks.

    Blocks after a plain ViT's last tapped layer feed nothing, but HF encoders loop
    over their whole block list. Iteration stops early here while every block
    stays registered, so parameters, the state dict and checkpoints are unchanged.
    """

    def __init__(self, blocks=None, num_active: Optional[int] = None) -> None:
        """Wrap ``blocks``; ``num_active=None`` runs them all."""
        super().__init__(blocks)
        self.num_active = num_active

    def __iter__(self):
        """Iterate over the active (leading) blocks only."""
        blocks = list(self._modules.values())
        return iter(blocks if self.num_active is None else blocks[: self.num_active])


def _drop_truncated_block_keys(
    module: nn.Module,
    state_dict: Dict[str, Any],
    prefix: str,
    local_metadata: Dict[str, Any],
    strict: bool,
    missing_keys: List[str],
    unexpected_keys: List[str],
    error_msgs: List[str],
) -> None:
    """Drop dead tail-block keys when loading an untruncated checkpoint into a truncated ViT."""
    n_kept = len(module)
    dropped = 0
    for key in list(state_dict.keys()):
        if not key.startswith(prefix):
            continue
        blk_id = key[len(prefix) :].split(".", 1)[0]
        if blk_id.isdigit() and int(blk_id) >= n_kept:
            state_dict.pop(key)
            dropped += 1
    if dropped:
        logger.info(
            f"Dropped {dropped} unused tail block parameter(s) (index >= {n_kept}) "
            "while loading checkpoint into truncated ViT."
        )


def _warn_ignored(knobs: Dict[str, Any], why: str) -> None:
    """Warn about config knobs this backbone does not use.

    Args:
        knobs: Knob name -> value, with ``None`` standing for "left at default".
        why: Why they do nothing here (completes "<names> ...").
    """
    names = [k for k, v in knobs.items() if v is not None]
    if names:
        logger.warning(f"{', '.join(names)} {why}; ignored.")


def _is_isotropic(config: Any) -> bool:
    """Whether an HF config describes a single-stride (plain ViT) encoder."""
    model_type = getattr(config, "model_type", "") or ""
    stage_names = getattr(config, "stage_names", None)
    return model_type.lower() in _ISOTROPIC_MODEL_TYPES or not stage_names


def _resolve_mode(
    config: Any,
    mode: str,
    spatial_heads: bool = False,
    isotropic: Optional[bool] = None,
) -> str:
    """Resolve ``mode="auto"`` to ``"decoder"`` or ``"encoder"``.

    Args:
        config: A loaded HuggingFace config object.
        mode: ``"auto"``, ``"decoder"`` or ``"encoder"``.
        spatial_heads: Whether the model this backbone serves has a spatial head
            (confidence maps, PAFs, segmentation, ...). Under ``"auto"`` an
            isotropic ViT then resolves to ``"decoder"`` (Case C, the
            feature-pyramid neck); without one it stays encoder-only (Case B).
        isotropic: Whether the encoder is single-stride, when known from the built
            model rather than the config (timm checkpoints). ``None`` reads it from
            ``config``.

    Returns:
        ``"decoder"``, ``"encoder"`` or ``"tokens"`` (only when asked for).
    """
    if mode in ("decoder", "encoder", "tokens"):
        return mode
    if isotropic is None:
        isotropic = _is_isotropic(config)
    if not isotropic:
        return "decoder"
    return "decoder" if spatial_heads else "encoder"


def _vision_config(config: Any) -> Any:
    """Return the vision-tower config of a (possibly multi-tower) HF config.

    CLIP, SigLIP, AIMv2, SAM, ... checkpoints bundle a text or prompt tower next
    to the image encoder; only ``config.vision_config`` is built so the unused
    towers never become (gradient-less) parameters of the backbone.
    """
    vision = getattr(config, "vision_config", None)
    return vision if vision is not None else config


def _patch_size(config: Any) -> int:
    """Read the (square) patch size of a ViT config."""
    patch = getattr(config, "patch_size", None)
    if isinstance(patch, (list, tuple)):
        if len(set(patch)) != 1:
            raise ValueError(f"Non-square patch size {patch} is not supported.")
        patch = patch[0]
    if not patch:
        raise ValueError(
            f"Could not read a patch size from the {type(config).__name__}; it does "
            "not look like a ViT."
        )
    return int(patch)


def _default_token_stride(patch_size: int) -> int:
    """Nearest power of two to the patch size (14 -> 16, 16 -> 16, 8 -> 8)."""
    return int(2 ** round(math.log2(patch_size)))


_ENCODER_DIMS_CACHE: Dict[Tuple[str, Optional[str], Optional[str]], Dict] = {}


def encoder_dims(
    model_name: str,
    revision: Optional[str] = None,
    hf_config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Optional[int]]:
    """The block dimensions of a plain-ViT encoder, read without loading weights.

    Used to accept saved configs that state an encoder's own head count or MLP
    width (``vit_num_heads`` / ``vit_mlp_dim``, see
    :data:`~sleap_nn.config.model_config.ENCODER_NATIVE_SAVED_KEYS`).

    Args:
        model_name: HF Hub id or local directory (``timm/...`` ids included).
        revision: Optional HF revision.
        hf_config_path: A saved HF config to read instead (a model folder's
            ``backbone_config.json``), offline.

    Returns:
        ``{"num_heads", "mlp_dim", "embed_dim"}``; ``None`` where the config
        does not say. ``timm`` models are built on the meta device to read them.
    """
    key = (
        str(model_name),
        revision,
        str(hf_config_path) if hf_config_path is not None else None,
    )
    if key in _ENCODER_DIMS_CACHE:
        return dict(_ENCODER_DIMS_CACHE[key])
    _import_transformers()
    from transformers import AutoConfig

    if hf_config_path is not None:
        config = AutoConfig.from_pretrained(str(hf_config_path), local_files_only=True)
    else:
        config = AutoConfig.from_pretrained(model_name, revision=revision)
    if getattr(config, "model_type", "") == "timm_wrapper":
        import timm

        with torch.device("meta"):
            model = timm.create_model(
                config.architecture,
                pretrained=False,
                **dict(getattr(config, "model_args", None) or {}),
            )
        blocks = getattr(model, "blocks", None)
        block = blocks[0] if blocks is not None and len(blocks) else None
        attn = getattr(block, "attn", None)
        # The MLP's hidden width is what its output projection reads: `Mlp.fc1`'s
        # outputs, a gated MLP's (SwiGLU, GluMlp) gated width.
        fc2 = getattr(getattr(block, "mlp", None), "fc2", None)
        dims = {
            "num_heads": getattr(attn, "num_heads", None),
            "mlp_dim": getattr(fc2, "in_features", None),
            "embed_dim": getattr(model, "embed_dim", None),
        }
    else:
        vision = _vision_config(config)
        hidden = getattr(vision, "hidden_size", None)
        mlp = getattr(vision, "intermediate_size", None)
        ratio = getattr(vision, "mlp_ratio", None)
        if getattr(vision, "use_swiglu_ffn", False):
            # HF DINOv2's SwiGLU FFN narrows `hidden * mlp_ratio` to 2/3, rounded up
            # to a multiple of 8 (`Dinov2SwiGLUFFN`); other SwiGLU encoders: unknown.
            mlp = None
            if str(getattr(vision, "model_type", "")).startswith("dinov2") and (
                hidden is not None and ratio is not None
            ):
                mlp = (int(int(hidden * ratio) * 2 / 3) + 7) // 8 * 8
        elif mlp is None and hidden is not None and ratio is not None:
            mlp = int(hidden * ratio)
        dims = {
            "num_heads": getattr(vision, "num_attention_heads", None),
            "mlp_dim": mlp,
            "embed_dim": hidden,
        }
    dims = {
        k: (int(v) if isinstance(v, (int, np.integer)) else None)
        for k, v in dims.items()
    }
    _ENCODER_DIMS_CACHE[key] = dims
    return dict(dims)


def _default_layers(num_layers: int, num_taps: int) -> List[int]:
    """Evenly spaced 1-indexed transformer-layer taps ending at the last layer.

    An encoder with fewer layers than taps repeats some layers (never layer 0).
    """
    return [max(1, round(num_layers * (i + 1) / num_taps)) for i in range(num_taps)]


def _resolve_backbone_class(config: Any):
    """Return the concrete ``*Backbone`` class for an HF config.

    ``AutoBackbone.from_pretrained`` performs a Hub existence check before it
    resolves anything, so it cannot load a cached model under
    ``HF_HUB_OFFLINE=1``. ``AutoConfig`` has no such check, so resolving the class
    from an already-loaded config and calling ``from_pretrained`` on it keeps the
    documented air-gapped path working.

    Args:
        config: A loaded HuggingFace config object.

    Returns:
        The mapped ``*Backbone`` class, or :class:`transformers.AutoBackbone` when
        the config type is not in the backbone mapping (a custom or very new
        model) — in which case the caller gets the original behavior, including
        its offline limitation.
    """
    from transformers import AutoBackbone

    backbone_cls = _backbone_class_or_none(config)
    if backbone_cls is None:
        logger.debug(
            f"No backbone mapping for {type(config).__name__}; falling back to "
            "AutoBackbone (which cannot load offline)."
        )
        return AutoBackbone
    return backbone_cls


def _backbone_class_or_none(config: Any):
    """Return the ``*Backbone`` class mapped to an HF config, or ``None``."""
    try:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_BACKBONE_MAPPING,
        )

        return MODEL_FOR_BACKBONE_MAPPING[type(config)]
    except Exception:  # noqa: BLE001 - unmapped (CLIP, SigLIP, ...) or unknown
        return None


def _vision_model_class(vision_config: Any):
    """Return the base model class for a vision-tower config (offline-capable).

    Resolving through ``MODEL_MAPPING`` (rather than
    ``AutoModel.from_pretrained``) works from a config already in hand -- e.g.
    ``CLIPVisionConfig`` -> ``CLIPVisionModel`` -- which loads only the vision
    weights out of a two-tower checkpoint.
    """
    from transformers import AutoModel
    from transformers.models.auto.modeling_auto import MODEL_MAPPING

    try:
        return MODEL_MAPPING[type(vision_config)]
    except Exception:  # noqa: BLE001 - fall back to AutoModel's own resolution
        return AutoModel


def _set_hf_drop_path_rate(
    hf_config: Any, drop_path_rate: Optional[float], model_name: str
) -> None:
    """Set stochastic depth on an HF config (and its vision tower) that has it.

    Args:
        hf_config: The loaded HF config; modified in place before the model is
            built from it.
        drop_path_rate: The rate, or ``None`` to keep the checkpoint's own.
        model_name: For the warning when the family has no drop-path field.
    """
    if drop_path_rate is None:
        return
    targets = {id(c): c for c in (hf_config, _vision_config(hf_config))}.values()
    found = [c for c in targets if hasattr(c, "drop_path_rate")]
    for c in found:
        c.drop_path_rate = float(drop_path_rate)
    if not found:
        logger.warning(
            f"drop_path_rate={drop_path_rate}: the HF config of '{model_name}' has "
            "no `drop_path_rate` (no stochastic depth in this family); ignored."
        )


_BLOCK_RE = re.compile(r"(?:^|\.)(?:layer|layers|blocks|block)\.(\d+)\.")


def _linearize_drop_path(enc: nn.Module, drop_path_rate: float) -> None:
    """Make a uniform per-block stochastic depth increase linearly with depth.

    Some HF ViTs (DINOv2, DINOv2-with-registers, DINOv3 ViT) give EVERY block
    ``config.drop_path_rate``, while timm and the ViTPose/MAE fine-tuning recipes
    ramp it linearly from 0 at the first block to the rate at the last. Rewrites
    the drop probabilities to that ramp (``linspace(0, rate, num_blocks)``), but
    only when they are all equal to the rate; families that already ramp
    (ConvNeXtV2, Swinv2, timm) are left alone.
    """
    by_block: Dict[int, List[nn.Module]] = {}
    for name, m in enc.named_modules():
        if not hasattr(m, "drop_prob") or "droppath" not in type(m).__name__.lower():
            continue
        match = _BLOCK_RE.search(name + ".")
        if match:
            by_block.setdefault(int(match.group(1)), []).append(m)
    mods = [m for ms in by_block.values() for m in ms]
    if len(by_block) < 2 or any(
        not math.isclose(float(m.drop_prob), drop_path_rate) for m in mods
    ):
        return
    blocks = sorted(by_block)
    for rank, idx in enumerate(blocks):
        for m in by_block[idx]:
            m.drop_prob = drop_path_rate * rank / (len(blocks) - 1)
    logger.info(
        f"drop_path_rate={drop_path_rate}: stochastic depth ramps linearly over "
        f"{len(blocks)} blocks (0 -> {drop_path_rate})."
    )


def encoder_param_depths(
    named: List[Tuple[str, torch.Tensor]],
    num_layers: int,
    after_depth: Optional[int] = None,
) -> List[Tuple[torch.Tensor, int]]:
    """Layer-decay depth of each parameter of a plain-ViT encoder.

    Block ``i`` (0-indexed in its parameter name: ``layer.i.`` / ``blocks.i.``,
    HF and timm) is depth ``i + 1``. Parameters registered before the first block
    (patch/position embeddings, CLS and register tokens, CLIP's pre-norm) are
    depth 0, and those after the last (final norms, pooling heads) depth
    ``after_depth``. Registration order is family-agnostic where name heuristics
    are not.

    Args:
        named: ``(name, parameter)`` pairs in registration order (e.g. a filtered
            ``enc.named_parameters()``).
        num_layers: The encoder's blocks (block depths are capped at it).
        after_depth: Depth of the parameters after the last block; ``None`` uses
            ``num_layers + 1``.

    Returns:
        ``(parameter, depth)`` pairs in the order of ``named``.
    """
    after = num_layers + 1 if after_depth is None else int(after_depth)
    depths = []
    seen_block = False
    for name, param in named:
        match = _BLOCK_RE.search(name)
        if match:
            seen_block = True
            depth = min(int(match.group(1)) + 1, num_layers)
        else:
            depth = after if seen_block else 0
        depths.append((param, depth))
    return depths


def _build_timm_wrapper(
    model_name: str,
    hf_config: Any,
    weights: bool,
    revision: Optional[str],
    drop_path_rate: Optional[float] = None,
) -> nn.Module:
    """Build a ``timm/...`` Hub checkpoint through transformers' TimmWrapperModel.

    ViT-family timm models are created with ``dynamic_img_size=True`` so they run
    at any input size (positional embeddings are resampled per call); families
    that do not take the flag (ConvNeXt, ...) are retried without it.
    ``drop_path_rate`` (when not ``None``) is passed to ``timm.create_model``.
    """
    from transformers import TimmWrapperModel

    try:
        import timm  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        message = (
            f"'{model_name}' is a timm checkpoint, which needs the `timm` package. "
            "Install it with `pip install 'sleap-nn[backbones]'` (or "
            "`uv sync --extra backbones`)."
        )
        logger.error(message)
        raise ImportError(message) from e

    base_args = dict(getattr(hf_config, "model_args", None) or {})
    if drop_path_rate is not None:
        base_args["drop_path_rate"] = float(drop_path_rate)

    def build(model_args):
        hf_config.model_args = model_args
        if weights:
            return TimmWrapperModel.from_pretrained(
                model_name, config=hf_config, revision=revision, dtype=torch.float32
            )
        return TimmWrapperModel(hf_config)

    try:
        return build({**base_args, "dynamic_img_size": True})
    except TypeError:
        return build(base_args)


def _timm_is_isotropic(timm_model: nn.Module) -> bool:
    """Whether a timm model is a plain (single-stride) ViT."""
    info = getattr(timm_model, "feature_info", None) or []
    reductions = {int(f["reduction"]) for f in info}
    return len(reductions) <= 1 and hasattr(timm_model, "blocks")


def _timm_patch_size(timm_model: nn.Module) -> int:
    """Patch size of a timm ViT."""
    patch = getattr(getattr(timm_model, "patch_embed", None), "patch_size", None)
    if patch is None:
        patch = timm_model.feature_info[-1]["reduction"]
    if isinstance(patch, (list, tuple)):
        patch = patch[0]
    return int(patch)


class PretrainedBackbone(FreezableEncoderMixin, nn.Module):
    """Wrap a HuggingFace pretrained backbone as a sleap-nn encoder.

    Args:
        source: Backbone source. Only ``"hf"`` (HuggingFace `transformers`) is
            currently supported.
        model_name: HuggingFace model id (e.g. ``"facebook/convnextv2-nano-22k-224"``,
            ``"microsoft/resnet-50"``, ``"facebook/dinov2-with-registers-base"``).
        in_channels: Number of input channels the wrapped stem expects. Pretrained
            vision stems are 3-channel; grayscale inputs are replicated to 3
            channels upstream in `Model.forward`. Should be ``3``.
        output_stride: Stride of the finest decoder output (Case A). Ignored for
            Case B (encoder-only).
        max_stride: Deepest stride the encoder reaches. For hierarchical CNN/Swin
            backbones this is ``32``; for a plain ViT (Case C) it is twice the
            token stride (``32`` by default) and must be a multiple of it.
            Validated against the real backbone at construction.
        weights: If ``True``, download and load the pretrained weights. If
            ``False``, build the architecture with random init from the model
            config (no network access) — useful for tests/CI and cold-start
            training.
        mode: One of ``"auto"``, ``"decoder"`` (Case A, or Case C for a plain
            ViT), ``"encoder"`` (Case B), ``"tokens"`` (a plain ViT's tapped token
            maps only, for ``bbox_detr``). ``"auto"`` picks a decoder for
            hierarchical backbones; for a plain ViT it picks Case C when the model
            has a spatial head (``spatial_heads``) and encoder-only otherwise.
        out_indices: Optional explicit stage indices to tap (Case A). If ``None``,
            all stages are requested and deduplicated by stride into a clean
            power-of-2 pyramid (recommended, family-agnostic). The indices follow
            the source: an HF backbone's ``stage_names``, where ``0`` is the stem
            (a ConvNeXt's four stages are ``[1, 2, 3, 4]``), or a ``timm/...``
            checkpoint's ``feature_info``, where ``0`` is the first stage
            (``[0, 1, 2, 3]``).
        freeze: If ``True``, freeze the pretrained encoder (feature extraction);
            only the decoder/head train. Applied by the LightningModule after
            weight (re)loading.
        revision: Optional HuggingFace revision (commit sha / tag) to pin for
            reproducibility.
        normalize: If ``True``, apply model-specific mean/std normalization inside
            ``forward`` (the data pipeline only rescales to ``[0, 1]``).
        image_mean: Optional explicit per-channel mean (length 3). If ``None`` and
            ``normalize`` is set, read from the model's `AutoImageProcessor`,
            falling back to ImageNet stats.
        image_std: Optional explicit per-channel std (length 3).
        filters_rate: Decoder filter growth factor (Case A). Default ``2.0``.
        convs_per_block: Refinement convs per decoder block (Case A). Default ``2``.
        kernel_size: Decoder conv kernel size (Case A). Default ``3``.
        up_interpolate: If ``True``, bilinear upsampling in the decoder; else
            transposed convs (Case A). Default ``True``.
        layers: Transformer layers to tap for a plain ViT (Case C), 1-indexed
            (``hidden_states[i]`` is the output of block ``i``; negative indices
            count from the last block). ``None`` taps 4 evenly spaced layers ending
            at the last one for ``vit_neck="dpt"`` and ``mode="tokens"`` (blocks
            3, 6, 9, 12 of a 12-block ViT), and the last layer for ``"sfp"`` /
            encoder mode. ``"dpt"`` takes one tap per built pyramid level, or 4
            (one per level of the full pyramid) when ``output_stride`` leaves the
            finer levels out: their (shallowest) taps are then dropped.
        vit_neck: How a plain ViT's single-stride maps become a pyramid (Case C):
            ``"dpt"`` (one tapped layer per level, the default) or ``"sfp"``
            (ViTDet Simple Feature Pyramid from the last tapped layer).
        neck_channels: Channels of the 4 pyramid levels, finest first (Case C).
            ``None`` uses ``[h/8, h/4, h/2, h]`` for a hidden size ``h``.
        token_stride: Effective stride of a plain ViT's token grid (Case C). The
            input is resampled so the grid is ``H / token_stride`` tokens tall
            whatever the patch size; must be a power of two. ``None`` uses the
            power of two nearest the patch size (16 for patch-14 DINOv2). A smaller
            value (e.g. 8) gives a finer grid at ~4x the encoder cost.
        gradient_checkpointing: If ``True``, enable gradient checkpointing on the
            encoder (less activation memory, slower steps); active in training
            only.
        encoder_lr_scale: Learning-rate multiplier for the pretrained encoder's
            parameters relative to the base LR (neck/decoder/heads). Default
            ``1.0``.
        layer_decay: Optional layer-wise LR decay for a plain ViT encoder: block
            ``i`` of ``L`` trains at ``encoder_lr_scale * layer_decay**(L + 1 - i)``
            times the base LR (embeddings decay the most). ``None`` disables it.
        drop_path_rate: Optional stochastic-depth rate for the encoder: passed to
            ``timm.create_model`` for ``timm/...`` checkpoints, set on HF configs
            that declare ``drop_path_rate`` (warned and ignored otherwise).
            ``None`` keeps the checkpoint's setting.
        detail_stem: If ``True`` (Case C), add a light conv stream on the image
            whose stride-2/4/8 features join the pyramid as decoder skips, so a
            plain ViT's decoder sees real high-resolution detail.
        detail_channels: Channels of the detail stem at strides 2, 4, 8 (exactly
            three).
        vit_decoder: How a plain ViT's tokens reach the output stride (Case C):
            ``"unet"`` (the pyramid neck + sleap UNet decoder, the default),
            ``"classic"`` (ViTPose: deconv 4x4/s2 + BN + ReLU blocks on the last
            tapped layer), ``"simple"`` (ViTPose: ReLU + bilinear upsampling,
            with a 3x3 head conv instead of the usual 1x1), or ``"pixshuf_s4"`` /
            ``"pixshuf_s4_s8"`` (:class:`~sleap_nn.architectures.vit_neck.
            PixelShufflePoseDecoder`: two ``1x1 conv + PixelShuffle(2)`` stages
            to ``output_stride`` 4; ``_s8`` also gates a stride-8 stem on the
            normalized image into the stride-8 map).
            The direct decoders bypass the neck, so ``vit_neck``,
            ``neck_channels`` and ``detail_stem`` do not apply; the pixel-shuffle
            ones also ignore the ``vit_decoder_*`` norm/upsample/PEPA-TCSU,
            ``vit_detail_skip*`` and ``vit_sage_*`` options.
        vit_decoder_channels: Channels of the ``"classic"`` deconv blocks. For
            the pixel-shuffle decoders: the stride-8 channels (the default
            ``256`` means 96), with ``max(32, channels // 2)`` at stride 4.
        vit_final_norm: Normalize a tap of the encoder's last layer with the
            encoder's own (pretrained) final norm instead of a fresh LayerNorm.
            ``None`` turns it on for the direct decoders (as ViTPose does) and
            off for ``"unet"`` (unchanged behavior). In ``mode="tokens"`` it
            applies to EVERY tap (RF-DETR's convention) and defaults to on.
        vit_decoder_norm: ``"classic"`` decoder (and detail skip) norm:
            ``"batch"`` (default) or ``"group"`` (``GroupNorm(16, C)``).
        vit_decoder_upsample: ``"classic"`` decoder upsampling:
            ``"deconv"`` (default) or ``"pixelshuffle"``.
        vit_decoder_pepa_tcsu: Refine the ``"classic"`` decoder's last 2x stage
            with :class:`~sleap_nn.architectures.vit_neck.PEPATCSUUpsample`.
        vit_decoder_pepa_tcsu_norm: Optional norm override (``"batch"`` or
            ``"group"``) for ``PEPATCSUUpsample``; ``None`` inherits
            ``vit_decoder_norm``.
        vit_detail_skip: Add a stride-4 detail skip from the image
            (:class:`~sleap_nn.architectures.vit_neck.ViTDetailSkip`, module
            ``vit_detail_skip_net``) to a direct decoder's output; needs
            ``output_stride`` 4.
        vit_detail_skip_channels: Hidden channels of the detail skip; also the
            width of the ``"pixshuf_s4_s8"`` stride-8 stem.
        vit_detail_skip_norm: Optional norm override (``"batch"`` or
            ``"group"``) for ``ViTDetailSkip``; ``None`` inherits
            ``vit_decoder_norm``.
        vit_detail_skip_strip: Detail skip strip convolutions.
        vit_detail_skip_anchor_gate: Fuse the detail skip through a learned
            scalar gate instead of a zero-initialized sum.
        vit_sage_layers: Optional 1-indexed ViT layer taps fused via
            :class:`~sleap_nn.architectures.vit_neck.SAGEMultiDepthFusion`
            before a direct ViT decoder (requires >= 2 taps; overrides
            ``layers`` when set).
        vit_sage_bottleneck: Bottleneck channels of ``SAGEMultiDepthFusion``.
        vit_sage_norm: Norm type (``"batch"`` or ``"group"``) inside
            ``SAGEMultiDepthFusion``.
        spatial_heads: Whether the model has a spatial head; decides what
            ``mode="auto"`` means for a plain ViT (see ``_resolve_mode``). Set by
            `Model`, not by the config.
        prompt_channels: Input channels of the zero-initialized spatial prompt
            adapter (plain ViTs; ``0``: none).
        prompt_token_space: Which prompt adapter: ``True`` average-pools the
            prompt to the token grid and projects it with a ``1x1`` conv
            (:class:`~sleap_nn.architectures.prompt_adapter.
            TokenSpacePromptAdapter`), ``False`` projects the full-resolution
            prompt with a ``patch x patch`` strided conv
            (:class:`~sleap_nn.architectures.prompt_adapter.SpatialPromptAdapter`).
            ``None`` uses token space for the pixel-shuffle decoders only.
    """

    #: Runs its encoder through `run_encoder` (`encoder_autocast` applies).
    supports_encoder_autocast = True

    #: Whether ``mode="tokens"`` also takes a hierarchical encoder (the ``bbox_detr``
    #: subclass); here it needs a plain ViT.
    hierarchical_tokens = False

    # Declared for type checkers; set via register_buffer in __init__.
    image_mean: torch.Tensor
    image_std: torch.Tensor

    def __init__(
        self,
        source: str = "hf",
        model_name: str = "facebook/convnextv2-nano-22k-224",
        in_channels: int = 3,
        output_stride: int = 2,
        max_stride: int = 32,
        weights: bool = True,
        mode: str = "auto",
        out_indices: Optional[List[int]] = None,
        freeze: bool = False,
        revision: Optional[str] = None,
        normalize: bool = True,
        image_mean: Optional[List[float]] = None,
        image_std: Optional[List[float]] = None,
        filters_rate: float = 2.0,
        convs_per_block: int = 2,
        kernel_size: int = 3,
        up_interpolate: bool = True,
        layers: Optional[List[int]] = None,
        vit_neck: str = "dpt",
        neck_channels: Optional[List[int]] = None,
        token_stride: Optional[int] = None,
        gradient_checkpointing: bool = False,
        encoder_lr_scale: float = 1.0,
        layer_decay: Optional[float] = None,
        detail_stem: bool = False,
        detail_channels: Optional[List[int]] = None,
        vit_decoder: str = "unet",
        vit_decoder_channels: int = 256,
        vit_final_norm: Optional[bool] = None,
        vit_decoder_norm: str = "batch",
        vit_decoder_upsample: str = "deconv",
        vit_decoder_pepa_tcsu: bool = False,
        vit_decoder_pepa_tcsu_norm: Optional[str] = None,
        vit_detail_skip: bool = False,
        vit_detail_skip_channels: int = 64,
        vit_detail_skip_norm: Optional[str] = None,
        vit_detail_skip_strip: bool = False,
        vit_detail_skip_anchor_gate: bool = False,
        vit_sage_layers: Optional[List[int]] = None,
        vit_sage_bottleneck: int = 64,
        vit_sage_norm: str = "batch",
        spatial_heads: bool = False,
        drop_path_rate: Optional[float] = None,
        prompt_channels: int = 0,
        prompt_sigma: float = 16.0,
        prompt_vis_power: float = 1.0,
        prompt_token_space: Optional[bool] = None,
        hf_config_path: Optional[Union[str, Path]] = None,
        skip_image_processor: bool = False,
    ) -> None:
        """Build the wrapped backbone and (Case A/C) decoder."""
        super().__init__()
        if source != "hf":
            message = (
                f"Unsupported pretrained backbone source: {source!r}. Only 'hf' "
                f"(HuggingFace transformers) is currently supported."
            )
            logger.error(message)
            raise ValueError(message)

        self.source = source
        self.model_name = model_name
        self.in_channels = in_channels
        self.output_stride = output_stride
        self.weights = weights
        self.freeze = freeze
        self.revision = revision
        self.normalize = normalize
        self.filters_rate = filters_rate
        self.convs_per_block = convs_per_block
        self.kernel_size = kernel_size
        self.up_interpolate = up_interpolate
        self.vit_neck = vit_neck
        self.encoder_lr_scale = float(encoder_lr_scale)
        self.layer_decay = layer_decay
        self.detail_stem = detail_stem
        self.detail_channels = list(detail_channels or [32, 64, 128])
        self.drop_path_rate = drop_path_rate
        self.simcc_spec: Optional[SimCCSpec] = (
            parse_simcc_decoder_spec(vit_decoder)
            if is_simcc_vit_decoder(vit_decoder)
            else None
        )
        if (
            self.simcc_spec is None
            and vit_decoder not in ("unet",) + VIT_DIRECT_DECODERS
        ):
            message = (
                f"Unknown vit_decoder {vit_decoder!r}; use 'unet', one of "
                f"{list(VIT_DIRECT_DECODERS)}, or 'simcc_a'/'simcc_b' (e.g. 'simcc_b:288x192')."
            )
            logger.error(message)
            raise ValueError(message)
        self.vit_decoder = vit_decoder
        self.vit_decoder_channels = int(vit_decoder_channels)
        self.vit_decoder_norm = str(vit_decoder_norm or "batch")
        self.vit_decoder_upsample = str(vit_decoder_upsample or "deconv")
        self.vit_decoder_pepa_tcsu = bool(vit_decoder_pepa_tcsu)
        self.vit_decoder_pepa_tcsu_norm = (
            str(vit_decoder_pepa_tcsu_norm)
            if vit_decoder_pepa_tcsu_norm is not None
            else None
        )
        self.vit_detail_skip = bool(vit_detail_skip)
        self.vit_detail_skip_channels = int(vit_detail_skip_channels)
        self.vit_detail_skip_norm = (
            str(vit_detail_skip_norm) if vit_detail_skip_norm is not None else None
        )
        self.vit_detail_skip_strip = bool(vit_detail_skip_strip)
        self.vit_detail_skip_anchor_gate = bool(vit_detail_skip_anchor_gate)
        self.vit_sage_layers = (
            [int(x) for x in vit_sage_layers] if vit_sage_layers else None
        )
        self.vit_sage_bottleneck = int(vit_sage_bottleneck or 64)
        self.vit_sage_norm = str(vit_sage_norm or "batch")
        self.vit_detail_skip_net: Optional[ViTDetailSkip] = None
        self.sage_fusion: Optional[SAGEMultiDepthFusion] = None
        self.prompt_channels = int(prompt_channels or 0)
        self.prompt_sigma = float(prompt_sigma)
        self.prompt_vis_power = float(prompt_vis_power or 1.0)
        self.prompt_adapter: Optional[
            Union[
                SpatialPromptAdapter,
                TokenSpacePromptAdapter,
                HierarchicalPromptAdapter,
            ]
        ] = None
        self._skip_image_processor = bool(skip_image_processor)

        _import_transformers()  # actionable error if the extra is missing
        from transformers import AutoBackbone, AutoConfig

        if hf_config_path is not None:
            hf_config = AutoConfig.from_pretrained(
                str(hf_config_path), local_files_only=True
            )
        else:
            hf_config = AutoConfig.from_pretrained(model_name, revision=revision)

        self._saved_image_mean: Optional[List[float]] = getattr(
            hf_config, "sleap_nn_image_mean", None
        )
        self._saved_image_std: Optional[List[float]] = getattr(
            hf_config, "sleap_nn_image_std", None
        )
        for _attr in ("sleap_nn_image_mean", "sleap_nn_image_std"):
            if hasattr(hf_config, _attr):
                delattr(hf_config, _attr)
        # Snapshot the unmutated HF config before drop_path / out_indices /
        # model_args edits so `save_backbone_config()` writes a clean config.json.
        self._raw_hf_config_dict: Dict[str, Any] = hf_config.to_dict()

        # `timm/...` Hub checkpoints (DINOv3, PE, EVA02, SigLIP2, ConvNeXt, ...)
        # load through transformers' TimmWrapperModel; whether they are plain ViTs
        # is read off the built model, since the wrapper config does not say.
        self.is_timm = getattr(hf_config, "model_type", "") == "timm_wrapper"
        if self.is_timm:
            self.enc = _build_timm_wrapper(
                model_name, hf_config, weights, revision, drop_path_rate
            )
            isotropic = _timm_is_isotropic(self.enc.timm_model)
            # Skip the blocks/stages after the last requested one.
            params = inspect.signature(
                self.enc.timm_model.forward_intermediates
            ).parameters
            self._timm_kwargs = {"stop_early": True} if "stop_early" in params else {}
        else:
            _set_hf_drop_path_rate(hf_config, drop_path_rate, model_name)
            isotropic = _is_isotropic(hf_config)
        self.isotropic = isotropic
        self.mode = _resolve_mode(
            hf_config, mode, spatial_heads=spatial_heads, isotropic=isotropic
        )

        if self.mode == "tokens" and not isotropic and not self.hierarchical_tokens:
            message = (
                f"mode='tokens' taps a plain ViT's layers; '{model_name}' is a "
                "hierarchical encoder."
            )
            logger.error(message)
            raise ValueError(message)

        # Case C: a plain ViT is read through its hidden states (generic for any
        # HF vision transformer). So is an encoder-only ViT that ships no
        # `*Backbone` class (CLIP, SigLIP, timm ViTs, ...); the ones that do
        # (DINOv2) keep the AutoBackbone path below, so existing checkpoints load
        # unchanged.
        self.token_path = isotropic and (
            self.mode in ("decoder", "tokens")
            or self.is_timm
            or _backbone_class_or_none(hf_config) is None
        )
        self.direct_decoder = (
            self.token_path and self.mode == "decoder" and vit_decoder != "unet"
        )
        ignored = [
            name
            for name, value, default in (
                ("vit_decoder_norm", self.vit_decoder_norm, "batch"),
                ("vit_decoder_upsample", self.vit_decoder_upsample, "deconv"),
                ("vit_decoder_pepa_tcsu", self.vit_decoder_pepa_tcsu, False),
                ("vit_decoder_pepa_tcsu_norm", self.vit_decoder_pepa_tcsu_norm, None),
                ("vit_detail_skip", self.vit_detail_skip, False),
                ("vit_detail_skip_norm", self.vit_detail_skip_norm, None),
                ("vit_sage_layers", self.vit_sage_layers, None),
            )
            if value != default
        ]
        pixshuf = self.direct_decoder and vit_decoder in VIT_PIXSHUF_DECODERS
        if not self.direct_decoder:
            self.simcc_spec = None
        simcc = self.simcc_spec is not None
        if ignored and not (self.direct_decoder and not pixshuf and not simcc):
            logger.warning(
                f"{ignored} apply to the direct ViT decoders (vit_decoder "
                "'classic' / 'simple') only; ignored here."
            )
        # Unset: the pretrained final norm for the direct decoders (as ViTPose),
        # a fresh tap LayerNorm otherwise (unchanged behavior).
        self.vit_final_norm = (
            (self.direct_decoder or self.mode == "tokens")
            if vit_final_norm is None
            else bool(vit_final_norm)
        )
        # Unset: token-space prompts for pixel-shuffle and SimCC decoders.
        self.prompt_token_space = (
            (pixshuf or simcc)
            if prompt_token_space is None
            else bool(prompt_token_space)
        )
        if prompt_token_space is not None and not self.prompt_channels:
            logger.warning(
                "prompt_token_space only applies with prompt_channels > 0; ignored."
            )
        if self.token_path:
            knobs = {"out_indices": out_indices}
            if self.mode == "tokens":
                # The tapped maps are the output: no neck, no decoder.
                knobs.update(
                    neck_channels=neck_channels,
                    detail_stem=detail_stem or None,
                    vit_neck=None if vit_neck == "dpt" else vit_neck,
                    vit_decoder=None if vit_decoder == "unet" else vit_decoder,
                )
                path = "token-map"
            elif self.mode == "encoder":
                # Encoder-only pools one tapped layer: there is no neck or decoder.
                knobs.update(
                    neck_channels=neck_channels,
                    detail_stem=detail_stem or None,
                    vit_neck=None if vit_neck == "dpt" else vit_neck,
                    vit_decoder=None if vit_decoder == "unet" else vit_decoder,
                )
                path = "encoder-only"
            elif self.direct_decoder:
                # The ViTPose-style decoder reads the last token map directly.
                knobs.update(
                    neck_channels=neck_channels,
                    detail_stem=detail_stem or None,
                    vit_neck=None if vit_neck == "dpt" else vit_neck,
                )
                path = f"direct '{vit_decoder}' decoder"
            else:
                path = "pyramid-neck"
            if not (
                self.direct_decoder and (vit_decoder == "classic" or pixshuf or simcc)
            ):
                knobs["vit_decoder_channels"] = (
                    None if vit_decoder_channels == 256 else vit_decoder_channels
                )
            _warn_ignored(
                knobs,
                f"do not apply to the plain-ViT {path} path '{model_name}' takes in "
                f"mode '{self.mode}'",
            )
            self._init_token_encoder(
                hf_config,
                layers=layers,
                token_stride=token_stride,
                gradient_checkpointing=gradient_checkpointing,
            )
            self._snapshot_weights()
            mean, std = self._resolve_norm_stats(image_mean, image_std)
            self.register_buffer("image_mean", torch.tensor(mean).view(1, -1, 1, 1))
            self.register_buffer("image_std", torch.tensor(std).view(1, -1, 1, 1))
            if self.mode == "tokens":
                self._probe_tokens()
                self.max_stride = max_stride
            elif self.mode == "encoder":
                self._probe_tokens()
                self._build_encoder_only([self.token_stride], [self.hidden_size])
            elif self.direct_decoder:
                self._build_direct_decoder(max_stride)
            else:
                strides, channels = self._build_vit_neck(neck_channels, max_stride)
                # Detail-stem outputs the decoder reads (none finer than the
                # output stride); its last (stride-8) stage needs all the others.
                self._stem_strides = [
                    st for st in (2, 4, 8) if st >= self.output_stride
                ]
                if self.detail_stem and not self._stem_strides:
                    logger.warning(
                        f"detail_stem ignored: output_stride={self.output_stride} is "
                        "coarser than its finest level (8)."
                    )
                    self.detail_stem = False
                if self.detail_stem:
                    if len(self.detail_channels) != 3:
                        # One stage per stride 2, 4, 8: an extra stage would run
                        # without reaching the decoder (no gradient: a DDP error).
                        message = (
                            "detail_channels must give 3 channel counts (strides "
                            f"2, 4, 8), got {self.detail_channels}."
                        )
                        logger.error(message)
                        raise ValueError(message)
                    self.stem = DetailStem(self.in_channels, self.detail_channels)
                    by_stride = dict(zip(strides, channels))
                    for st, c in zip((2, 4, 8), self.detail_channels):
                        if st in self._stem_strides:
                            by_stride[st] = by_stride.get(st, 0) + c
                    strides = sorted(by_stride)
                    channels = [by_stride[st] for st in strides]
                self._build_decoder(strides, channels, max_stride)
            if self.prompt_channels > 0:
                if not self.is_timm and self._hf_patch_embedding() is None:
                    message = (
                        "pretrained.prompt_channels: the prompt is added to the "
                        "patch embeddings, but this encoder has no "
                        "embeddings.patch_embeddings / embeddings.patch_embedding "
                        f"module ({type(self.enc).__name__})."
                    )
                    logger.error(message)
                    raise ValueError(message)
                adapter = (
                    TokenSpacePromptAdapter
                    if self.prompt_token_space
                    else SpatialPromptAdapter
                )
                self.prompt_adapter = adapter(
                    in_channels=self.prompt_channels,
                    embed_dim=self.hidden_size,
                    patch_size=self.patch_size,
                )
            self.enc.train()
            return

        _warn_ignored(
            {
                "layers": layers,
                # A hierarchical bbox_detr backbone (mode "tokens") reads these two.
                "token_stride": None if self.mode == "tokens" else token_stride,
                "neck_channels": neck_channels,
                "detail_stem": detail_stem or None,
                "vit_neck": None if vit_neck == "dpt" else vit_neck,
                "vit_decoder": None if vit_decoder == "unet" else vit_decoder,
                "vit_decoder_channels": (
                    None
                    if self.mode == "tokens" or vit_decoder_channels == 256
                    else vit_decoder_channels
                ),
                "vit_final_norm": vit_final_norm,
            },
            "only apply to plain-ViT backbones on the hidden-state path (Case C, or "
            f"encoder-only without a `*Backbone` class), not to '{model_name}' in "
            f"mode '{self.mode}'",
        )

        # Build the HF backbone module (`self.enc`); timm models are already built.
        if self.is_timm:
            info = self.enc.timm_model.feature_info
            self._timm_stage_indices = list(range(len(info)))
            if out_indices is not None:
                self._timm_stage_indices = [int(i) for i in out_indices]
        elif self.mode == "encoder":
            # Case B: single reshaped spatial bottleneck (tokens stripped, LN'd).
            backbone_kwargs = dict(
                out_indices=(-1,),
                reshape_hidden_states=True,
                apply_layernorm=True,
            )
        else:
            # Case A: request every stage; we dedupe by stride below.
            stage_names = getattr(hf_config, "stage_names", None)
            if out_indices is not None:
                idxs = tuple(out_indices)
            elif stage_names is not None:
                idxs = tuple(range(len(stage_names)))
            else:  # pragma: no cover - decoder mode implies stage_names
                idxs = (0, 1, 2, 3)
            backbone_kwargs = dict(out_indices=idxs)

        if not self.is_timm:
            # BOTH branches configure the backbone the same way: set the options as
            # ATTRIBUTES on the config, then build from that config. Passing them as
            # `from_pretrained(**kwargs)` instead — which the weights=True path used to
            # do — forwards anything the config does not claim to the model's
            # `__init__`, and Case B's `reshape_hidden_states`/`apply_layernorm` exist
            # only on the ViT-family classes:
            #
            #     ConvNextV2Backbone.__init__() got an unexpected keyword argument
            #     'reshape_hidden_states'
            #
            # That made `mode="encoder"` unusable for every CNN backbone with real
            # weights, while the weights=False path (already config-based, where an
            # unclaimed attribute is silently ignored) worked — so the two paths
            # disagreed, and every test in `tests/architectures/test_pretrained.py`
            # exercises only the one that works. Configuring both identically removes
            # the divergence rather than special-casing the symptom.
            for k, v in backbone_kwargs.items():
                setattr(hf_config, k, v)

            if weights:
                # Resolve the concrete `*Backbone` class from the config instead of
                # going through `AutoBackbone.from_pretrained`, which probes
                # `hf_api().repo_exists()` before resolving anything and therefore
                # raises `OfflineModeIsEnabled` under `HF_HUB_OFFLINE=1` even for a
                # fully-cached model — breaking the air-gapped workflow the guide
                # documents. `AutoConfig` is offline-capable, so the class it maps to
                # is reachable without the network.
                backbone_cls = _resolve_backbone_class(hf_config)
                self.enc = backbone_cls.from_pretrained(
                    model_name,
                    config=hf_config,
                    revision=revision,
                    dtype=torch.float32,
                )
            else:
                self.enc = AutoBackbone.from_config(hf_config)
        if gradient_checkpointing:
            self._enable_gradient_checkpointing()
        if self.drop_path_rate and not self.is_timm:
            _linearize_drop_path(self.enc, float(self.drop_path_rate))

        self._snapshot_weights()

        # Register normalization buffers.
        mean, std = self._resolve_norm_stats(image_mean, image_std)
        self.register_buffer("image_mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).view(1, -1, 1, 1))

        # Probe strides/channels with a dummy forward (HF exposes no stride meta).
        strides, channels = self._probe(in_channels)

        if self.mode == "tokens":
            self._pyramid_strides = strides
            self._pyramid_channels = channels
            self.max_stride = strides[-1]
        elif self.mode == "encoder":
            self._build_encoder_only(strides, channels)
        else:
            self._build_decoder(strides, channels, max_stride)
        if self.prompt_channels > 0 and self.mode != "tokens":
            # Only the maps the decoder reads (the bottleneck and the skips at
            # output_stride or coarser): a projection for a finer one would never
            # get a gradient (a DDP error).
            n_maps = 1
            if self.mode != "encoder":
                n_maps += min(len(channels) - 1, len(self.dec.decoder_stack))
            self.prompt_adapter = HierarchicalPromptAdapter(
                in_channels=self.prompt_channels,
                img_channels=self.in_channels,
                pyramid_channels=channels[-n_maps:] if self.mode != "encoder" else [],
            )
            self._exclude_unreached_params(
                lambda x: self._select_pyramid(self._stage_maps(x))[-n_maps:]
            )

        # `from_pretrained` returns the model in eval mode; leave the encoder
        # trainable by default so fine-tuning (freeze=False) updates BatchNorm
        # running stats etc. Lightning respects module-level eval flags and will
        # NOT flip this back, so a stale eval here would silently freeze norm
        # layers during training. `freeze_encoder()` re-applies eval when frozen.
        self.enc.train()

    # ------------------------------------------------------------------ setup

    def _snapshot_weights(self) -> None:
        """Snapshot loaded weights on CPU for `reload_pretrained_weights`.

        The LightningModule's xavier init clobbers every Conv2d/Linear after
        construction; the snapshot lets it re-apply the pretrained encoder
        (mirrors convnext/swint).
        """
        self._pretrained_sd: Optional[Dict[str, torch.Tensor]] = None
        if self.weights:
            self._pretrained_sd = {
                k: v.detach().cpu().clone() for k, v in self.enc.state_dict().items()
            }

    def _enable_gradient_checkpointing(self) -> None:
        """Turn on HF gradient checkpointing for the encoder, if it supports it."""
        if self.is_timm and hasattr(self.enc.timm_model, "set_grad_checkpointing"):
            # Switched on per call by `_timm_intermediates` (timm's flag is not
            # gated on training the way HF's is).
            self._timm_grad_ckpt = True
        elif getattr(self.enc, "supports_gradient_checkpointing", False):
            self.enc.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            logger.warning(
                f"'{self.model_name}' does not support gradient checkpointing; "
                "ignoring gradient_checkpointing=True."
            )

    def _init_token_encoder(
        self,
        hf_config: Any,
        layers: Optional[List[int]],
        token_stride: Optional[int],
        gradient_checkpointing: bool,
    ) -> None:
        """Case C: build a plain ViT's vision tower and its layer taps.

        Args:
            hf_config: The checkpoint's HF config (multi-tower configs are reduced
                to their ``vision_config``).
            layers: 1-indexed transformer layers to tap, or ``None`` for the
                default taps.
            token_stride: Effective token-grid stride, or ``None`` for the power
                of two nearest the patch size.
            gradient_checkpointing: Whether to enable HF gradient checkpointing.
        """
        from transformers import AutoModel

        if self.is_timm:
            timm_model = self.enc.timm_model
            vision_config = None
            self._identity_noise = False
            self.patch_size = _timm_patch_size(timm_model)
            self.hidden_size = int(
                getattr(timm_model, "embed_dim", None) or timm_model.num_features
            )
            self.num_layers = len(timm_model.blocks)
        else:
            vision_config = _vision_config(hf_config)
            model_type = getattr(vision_config, "model_type", "") or ""
            if model_type == "vit_mae":
                # Pretraining-time random masking would drop 75% of the tokens.
                vision_config.mask_ratio = 0.0
            self._identity_noise = model_type == "vit_mae"
            self.patch_size = _patch_size(vision_config)
            self.hidden_size = int(vision_config.hidden_size)
            self.num_layers = int(vision_config.num_hidden_layers)

        self.token_stride = int(token_stride or _default_token_stride(self.patch_size))
        if self.token_stride < 4 or self.token_stride & (self.token_stride - 1):
            message = (
                f"token_stride must be a power of two >= 4 (got {self.token_stride}); "
                "the pyramid neck reaches token_stride / 4."
            )
            logger.error(message)
            raise ValueError(message)

        # Pyramid levels the decoder will read: none finer than the output stride.
        self._neck_scales = [
            sc for sc in PYRAMID_SCALES if self.token_stride / sc >= self.output_stride
        ]
        direct = getattr(self, "direct_decoder", False)
        # SAGE fuses taps before the ViTPose decoders only (pixshuf and SimCC do not).
        sage = (
            direct
            and self.vit_decoder not in VIT_PIXSHUF_DECODERS
            and self.simcc_spec is None
        )
        sage_layers = getattr(self, "vit_sage_layers", None) if sage else None
        if sage_layers is not None:
            if len(sage_layers) < 2:
                message = (
                    "vit_sage_layers requires at least 2 layer taps "
                    f"(e.g. [6, 9, 12]), got {sage_layers}."
                )
                logger.error(message)
                raise ValueError(message)
            layers = list(sage_layers)
        elif layers is None:
            dpt = self.mode == "decoder" and self.vit_neck == "dpt" and not direct
            if self.mode == "tokens":
                num_taps = 4
            else:
                num_taps = max(len(self._neck_scales), 1) if dpt else 1
            layers = _default_layers(self.num_layers, num_taps)
        elif len(layers) != 1 and (
            self.mode == "encoder" or self.vit_neck == "sfp" or direct
        ):
            # One tap feeds every level (sfp) / the pooled head (encoder) / the
            # direct decoder; more would build tap norms that never run.
            if self.mode == "encoder":
                what = "encoder mode pools"
            elif direct:
                what = f"vit_decoder='{self.vit_decoder}' decodes"
            else:
                what = "vit_neck='sfp' builds every pyramid level from"
            message = (
                f"layers={list(layers)}: {what} exactly one tapped layer. Give one "
                "(e.g. [-1]) or leave `layers` unset."
            )
            logger.error(message)
            raise ValueError(message)
        resolved = []
        for layer in layers:
            layer = int(layer)
            idx = layer if layer > 0 else self.num_layers + 1 + layer
            if not 1 <= idx <= self.num_layers:
                message = (
                    f"Layer tap {layer} is out of range for '{self.model_name}', which "
                    f"has {self.num_layers} transformer layers (valid: 1..."
                    f"{self.num_layers} or -1...-{self.num_layers})."
                )
                logger.error(message)
                raise ValueError(message)
            resolved.append(idx)
        self.layers = self._dpt_level_taps(sorted(resolved), direct)

        if self.is_timm:
            pass  # built in __init__ (needed to tell ViTs from hierarchical models)
        elif self.weights:
            model_cls = _vision_model_class(vision_config)
            self.enc = model_cls.from_pretrained(
                self.model_name,
                config=vision_config,
                revision=self.revision,
                dtype=torch.float32,
            )
        else:
            self.enc = AutoModel.from_config(vision_config)
        if gradient_checkpointing:
            self._enable_gradient_checkpointing()
        if self.drop_path_rate and not self.is_timm:
            _linearize_drop_path(self.enc, float(self.drop_path_rate))

        # Forward kwargs: always hidden states; turn on positional-embedding
        # interpolation where the model gates it behind a flag (CLIP, SigLIP, ViT,
        # MAE). DINOv2/v3 interpolate (or use RoPE) unconditionally.
        params = inspect.signature(self.enc.forward).parameters
        self._call_kwargs: Dict[str, Any] = {"output_hidden_states": True}
        if "interpolate_pos_encoding" in params and not self.is_timm:
            self._call_kwargs["interpolate_pos_encoding"] = True

        # One fresh LayerNorm per tap: intermediate ViT layers are not normalized
        # (and carry large outlier channels), and families disagree on whether
        # the final norm is part of `hidden_states[-1]`. Trainable, part of the
        # neck -- NOT the frozen encoder. With `vit_final_norm`, a tap of the last
        # layer instead goes through the encoder's own pretrained final norm (an
        # encoder parameter: it freezes and reloads with the encoder); its slot
        # holds a parameter-free Identity so tap indices stay stable.
        self._final_norm_name = self._find_final_norm() if self.vit_final_norm else None
        if self.vit_final_norm and self._final_norm_name is None:
            logger.warning(
                f"vit_final_norm: no final norm found in '{self.model_name}'; using "
                "a fresh LayerNorm on the last layer instead."
            )
        elif (
            self.vit_final_norm
            and self.mode != "tokens"
            and self.simcc_spec is None
            and self.num_layers not in self.layers
        ):
            logger.warning(
                f"vit_final_norm applies only to a tap of the last layer "
                f"({self.num_layers}); taps {self.layers} use fresh LayerNorms."
            )
        # `mode="tokens"` sends every tap through the final norm (RF-DETR).
        # SimCC direct decoders always apply the pretrained final norm on their
        # deepest retained block so `timm_model.norm` stays active.
        last_tap = max(self.layers)
        self._final_norm_taps = [
            self._final_norm_name is not None
            and (
                layer == self.num_layers
                or self.mode == "tokens"
                or (self.simcc_spec is not None and layer == last_tap)
            )
            for layer in self.layers
        ]
        self.tap_norms = nn.ModuleList(
            [
                nn.Identity() if final else nn.LayerNorm(self.hidden_size, eps=1e-6)
                for final in self._final_norm_taps
            ]
        )
        self._skip_blocks_after_last_tap()

    def _find_final_norm(self) -> Optional[str]:
        """Name (within ``self.enc``) of the encoder's final norm, or ``None``.

        timm ViTs keep it at ``timm_model.norm``; HF vision models name it
        ``layernorm`` (DINOv2, ViT, MAE), ``norm`` (DINOv3) or ``post_layernorm``
        (CLIP, SigLIP). Norms inside the transformer blocks (``...layer.3.norm1``)
        and parameter-free stand-ins (``nn.Identity``, e.g. timm models that pool
        with ``fc_norm``) do not count.
        """
        candidates = []
        for name, module in self.enc.named_modules():
            leaf = name.rpartition(".")[2]
            if leaf not in _FINAL_NORM_NAMES or re.search(r"\.\d+\.", f".{name}."):
                continue
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.shape == (self.hidden_size,):
                candidates.append(name)
        if not candidates:
            return None
        # The outermost one: pooling heads (SigLIP's MAP head) nest their own norm.
        return min(candidates, key=lambda name: name.count("."))

    def _skip_blocks_after_last_tap(self) -> None:
        """Stop the encoder after the last tapped layer instead of running them all.

        For timm ViTs with a ``blocks`` ``nn.ModuleList``, physically truncates
        unused tail blocks in-place so checkpoints and exports drop dead
        parameters (``stop_early`` also remains active), and attaches a
        ``load_state_dict`` pre-hook so untruncated checkpoints with dead
        ``blocks.{>=last}.*`` keys still load cleanly. For HF encoders, wraps
        the block list in ``_LeadingBlocks`` when verified by a dummy forward.
        Left alone when the last layer is tapped or the list cannot be found or
        confirmed.
        """
        last = max(self.layers)
        if last == self.num_layers:
            return
        if self.is_timm:
            timm_model = getattr(self.enc, "timm_model", None)
            blocks = getattr(timm_model, "blocks", None)
            if isinstance(blocks, nn.ModuleList) and len(blocks) > last:
                n_drop = len(blocks) - last
                truncated = nn.ModuleList(list(blocks)[:last])
                truncated.register_load_state_dict_pre_hook(_drop_truncated_block_keys)
                timm_model.blocks = truncated
                self.num_layers = last
                logger.info(
                    f"Truncated '{self.model_name}' to first {last} blocks "
                    f"(dropped {n_drop} unused tail blocks after last tap {last})."
                )
            return
        found = [
            (name, m)
            for name, m in self.enc.named_modules()
            if isinstance(m, nn.ModuleList) and len(m) == self.num_layers
        ]
        if len(found) != 1:
            logger.debug(
                f"No unique block list in '{self.model_name}'; blocks after layer "
                f"{last} still run (they feed nothing)."
            )
            return
        name, blocks = found[0]
        parent_name, _, attr = name.rpartition(".")
        parent = self.enc.get_submodule(parent_name) if parent_name else self.enc
        leading = _LeadingBlocks(blocks, num_active=last)
        setattr(parent, attr, leading)
        if not self._runs_leading_blocks(leading, last):
            setattr(parent, attr, blocks)
            logger.debug(
                f"'{self.model_name}': '{name}' is not the block loop behind its "
                f"hidden states; blocks after layer {last} still run."
            )

    def _runs_leading_blocks(self, blocks: nn.ModuleList, last: int) -> bool:
        """Whether ``blocks`` is the encoder's block loop, cut after ``last``.

        True when a test forward runs exactly ``blocks[:last]`` and returns
        ``last + 1`` hidden states (the embeddings plus one per run block).
        """
        ran: List[int] = []
        hooks = [
            block.register_forward_hook(lambda *_, i=i: ran.append(i))
            for i, block in enumerate(blocks._modules.values())
        ]
        size = 2 * self.patch_size
        was_training = self.enc.training
        self.enc.eval()
        try:
            with torch.no_grad():
                out = self.enc(
                    pixel_values=torch.zeros(1, self.in_channels, size, size),
                    **self._call_kwargs,
                )
            hidden_states = out.hidden_states
        except Exception:  # noqa: BLE001 - unconfirmed: keep the full loop
            return False
        finally:
            for hook in hooks:
                hook.remove()
            if was_training:
                self.enc.train()
        return ran == list(range(last)) and len(hidden_states) == last + 1

    def _dpt_level_taps(self, layers: List[int], direct: bool) -> List[int]:
        """The ``"dpt"`` neck's taps: one per built pyramid level, shallowest first.

        The full pyramid has 4 levels (token-grid scales x4, x2, x1, x0.5, fed by
        the taps shallowest to deepest); the levels finer than ``output_stride``
        are not built. Given one tap per full-pyramid level (e.g. ``[3, 6, 9,
        12]``, the taps ``mode="tokens"`` uses by default) but fewer built levels,
        each built level keeps the tap it has in the full pyramid: the shallowest
        taps, those of the levels left out, are dropped. Any other count that is
        not one per built level is an error.

        Args:
            layers: The resolved, sorted 1-indexed taps.
            direct: The ViT feeds a direct decoder (no pyramid neck).

        Returns:
            The taps to use.
        """
        n_levels = len(self._neck_scales)
        dpt = self.mode == "decoder" and self.vit_neck == "dpt" and not direct
        if not dpt or n_levels < 2 or len(layers) == n_levels:
            return layers
        if len(layers) == len(PYRAMID_SCALES) > n_levels:
            kept = layers[len(layers) - n_levels :]
            logger.info(
                f"vit_neck='dpt': output_stride={self.output_stride} builds "
                f"{n_levels} of the {len(PYRAMID_SCALES)} pyramid levels, so the "
                f"taps {layers} feed them as {kept} (the taps of the finer levels "
                "left out are dropped)."
            )
            return kept
        default = _default_layers(self.num_layers, n_levels)
        message = (
            f"layers={layers}: vit_neck='dpt' taps one layer per pyramid level. "
            f"At output_stride={self.output_stride}, '{self.model_name}' builds "
            f"{n_levels} levels (strides "
            f"{[int(self.token_stride / sc) for sc in self._neck_scales]}), so give "
            f"{n_levels} taps (e.g. {default}), {len(PYRAMID_SCALES)} taps (one per "
            "level of the full pyramid; the shallowest are dropped), or leave "
            "`layers` unset."
        )
        logger.error(message)
        raise ValueError(message)

    def _build_vit_neck(
        self, neck_channels: Optional[List[int]], max_stride: int
    ) -> Tuple[List[int], List[int]]:
        """Case C: build the pyramid neck and probe the token grid.

        Returns:
            ``(strides, channels)`` of the neck's pyramid, finest first.
        """
        scales = self._neck_scales
        if len(scales) < 2:
            # The decoder upsamples from the deepest level through at least one
            # finer one, so output_stride must not exceed the token stride.
            message = (
                f"output_stride={self.output_stride} is too coarse for "
                f"'{self.model_name}': its pyramid levels are strides "
                f"{self.token_stride // 4}..{2 * self.token_stride} (token stride "
                f"{self.token_stride}) and the decoder needs at least two of them. "
                f"Use output_stride <= {self.token_stride}."
            )
            logger.error(message)
            raise ValueError(message)
        if neck_channels is None:
            h = self.hidden_size
            neck_channels = [max(h // 8, 16), max(h // 4, 16), max(h // 2, 16), h]
        neck_channels = list(neck_channels)
        if len(neck_channels) == len(PYRAMID_SCALES):
            # Given for all four levels; keep the ones that are built.
            neck_channels = neck_channels[len(PYRAMID_SCALES) - len(scales) :]
        self.neck = ViTPyramidNeck(
            in_channels=self.hidden_size,
            out_channels=neck_channels,
            num_inputs=len(self.layers),
            mode=self.vit_neck,
            scales=scales,
        )
        strides = [int(self.token_stride / scale) for scale in scales]
        self._neck_strides = strides
        deepest = strides[-1]
        if max_stride % deepest != 0:
            message = (
                f"max_stride={max_stride} must be a multiple of {deepest} (twice the "
                f"token stride {self.token_stride}) so padded inputs tile the "
                f"'{self.model_name}' token grid and its pyramid exactly."
            )
            logger.error(message)
            raise ValueError(message)
        self._probe_tokens()
        return strides, neck_channels

    def _probe_tokens(self) -> None:
        """Dummy forward/backward through the token extraction at construction.

        Catches models that cannot run off their pretraining resolution (fixed
        positional embeddings) or whose prefix-token count does not add up, at
        construction instead of at the first training step.

        The backward pass also finds encoder parameters the tapped layers never
        reach -- blocks after the last tap, final/pooler norms, pooling heads
        (SigLIP's MAP head, CLIP's ``post_layernorm``) -- and stops them from
        requiring grad. They would never receive a gradient anyway, but as
        trainable parameters they make DDP fail ("parameters that were not used
        in producing loss") and cost optimizer state. They stay in the state dict,
        so pretrained and trained weights load unchanged.
        """
        s = 2 * self.token_stride
        was_training = self.enc.training
        self.enc.eval()
        x = torch.zeros(1, self.in_channels, 4 * s, 3 * s)
        try:
            with torch.enable_grad():
                feats = self._tap_tokens(x)
                sum(f.float().mean() for f in feats).backward()
        except Exception as e:  # noqa: BLE001 - re-raised with context
            message = (
                f"Could not extract a dense token grid from '{self.model_name}' at a "
                f"{4 * s}x{3 * s} input ({type(e).__name__}: {e}). The model may not "
                "support inputs off its pretraining resolution."
            )
            logger.error(message)
            raise ValueError(message) from e
        finally:
            if was_training:
                self.enc.train()
        dead = [
            name
            for name, p in self.enc.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        for p in self.parameters():
            p.grad = None
        if dead:
            dead_names = set(dead)
            for name, p in self.enc.named_parameters():
                if name in dead_names:
                    p.requires_grad_(False)
            logger.info(
                f"{len(dead)} parameter tensors of '{self.model_name}' do not feed "
                f"the tapped layers {self.layers} (e.g. {dead[0]}); excluded from "
                "training."
            )
        expected = (self.hidden_size, 8, 6)
        for f in feats:
            if tuple(f.shape[1:]) != expected:
                message = (
                    f"Token maps of '{self.model_name}' have shape {tuple(f.shape[1:])}"
                    f", expected {expected}."
                )
                logger.error(message)
                raise ValueError(message)

    def _resolve_norm_stats(
        self, image_mean: Optional[List[float]], image_std: Optional[List[float]]
    ) -> Tuple[List[float], List[float]]:
        """Resolve per-channel mean/std for normalization.

        Priority: explicit args -> local backbone_config.json stats ->
        timm ``pretrained_cfg`` -> ``AutoImageProcessor`` (skipped when loading
        from a trained checkpoint whose ``state_dict`` carries the buffers) ->
        ImageNet.
        """
        if image_mean is not None and image_std is not None:
            return list(image_mean), list(image_std)
        if not self.normalize:
            # Identity normalization (mean 0, std 1) when disabled.
            return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        saved_mean = getattr(self, "_saved_image_mean", None)
        saved_std = getattr(self, "_saved_image_std", None)
        if saved_mean is not None and saved_std is not None:
            return list(saved_mean), list(saved_std)
        if getattr(self, "is_timm", False):
            pretrained_cfg = getattr(self.enc.timm_model, "pretrained_cfg", None) or {}
            mean, std = pretrained_cfg.get("mean"), pretrained_cfg.get("std")
            if mean is not None and std is not None:
                return list(mean), list(std)
        if getattr(self, "_skip_image_processor", False):
            # Loading a trained checkpoint: image_mean/image_std buffers are
            # restored from the checkpoint state_dict immediately after init.
            return list(_IMAGENET_MEAN), list(_IMAGENET_STD)
        try:
            from transformers import AutoImageProcessor

            proc = AutoImageProcessor.from_pretrained(
                self.model_name, revision=self.revision
            )
            mean = getattr(proc, "image_mean", None)
            std = getattr(proc, "image_std", None)
            if mean is not None and std is not None:
                return list(mean), list(std)
        except Exception as e:  # pragma: no cover - network/availability dependent
            logger.warning(
                f"Could not read image_mean/image_std from an AutoImageProcessor for "
                f"'{self.model_name}' ({e}); falling back to ImageNet statistics."
            )
        return list(_IMAGENET_MEAN), list(_IMAGENET_STD)

    def save_backbone_config(self, path: Union[str, Path]) -> Path:
        """Write the local HF config and resolved norm stats for offline loading."""
        import json

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self._raw_hf_config_dict)
        payload["sleap_nn_image_mean"] = (
            self.image_mean.detach().cpu().flatten().tolist()
        )
        payload["sleap_nn_image_std"] = self.image_std.detach().cpu().flatten().tolist()
        dest.write_text(json.dumps(payload, indent=2) + "\n")
        return dest

    def _probe(self, in_channels: int) -> Tuple[List[int], List[int]]:
        """Dummy-forward to discover per-map strides and channel counts.

        Returns the multi-scale pyramid (Case A) or the single bottleneck (Case B)
        as ``(strides, channels)`` sorted by ascending stride, deduplicated so each
        stride appears once (keeping the deepest-processed map at that stride).
        """
        size = 256
        was_training = self.enc.training
        self.enc.eval()
        x = torch.zeros(1, in_channels, size, size)
        with torch.no_grad():
            feats = self._stage_maps(x)
        if was_training:
            self.enc.train()

        by_stride: Dict[int, int] = {}
        for f in feats:
            stride = size // f.shape[-2]
            by_stride[stride] = f.shape[1]
        strides = sorted(by_stride)
        channels = [by_stride[s] for s in strides]
        return strides, channels

    def _exclude_unreached_params(
        self, maps_fn: Callable[[torch.Tensor], Sequence[torch.Tensor]]
    ) -> None:
        """Stop the hierarchical encoder's unused parameters from requiring grad.

        The counterpart of :meth:`_probe_tokens` for stage maps: the HF output
        norms of stages nothing reads (ConvNeXt, Swin) would never get a gradient,
        which DDP reports as an error. They stay in the state dict.

        Args:
            maps_fn: Maps an input to the stage maps in use.
        """
        was_training = self.enc.training
        self.enc.eval()
        with torch.enable_grad():
            maps = maps_fn(torch.zeros(1, self.in_channels, 256, 256))
            sum(m.float().mean() for m in maps).backward()
        if was_training:
            self.enc.train()
        dead = [p for p in self.enc.parameters() if p.requires_grad and p.grad is None]
        for p in self.parameters():
            p.grad = None
        for p in dead:
            p.requires_grad_(False)
        if dead:
            logger.info(
                f"{len(dead)} parameter tensors of '{self.model_name}' do not feed "
                "the feature maps in use; excluded from training."
            )

    def _select_pyramid(self, feats) -> List[torch.Tensor]:
        """Dedupe raw HF ``feature_maps`` into a stride-ordered pyramid at runtime.

        Groups maps by spatial height (keeping the last/deepest map per size) and
        orders them finest -> coarsest (larger H == smaller stride first), matching
        the pyramid discovered by the init-time stride probe.
        """
        by_size: Dict[int, torch.Tensor] = {}
        for f in feats:
            by_size[f.shape[-2]] = f
        ordered_h = sorted(by_size, reverse=True)
        return [by_size[h] for h in ordered_h]

    def _build_decoder(
        self, strides: List[int], channels: List[int], max_stride: int
    ) -> None:
        """Case A: wire the multi-scale pyramid into the sleap decoder."""
        if len(strides) < 2:
            message = (
                f"Backbone '{self.model_name}' produced a single-scale feature map "
                f"(strides={strides}); it is isotropic and cannot feed a spatial "
                f"decoder. Use a hierarchical backbone (ConvNeXtV2/ResNet/Swinv2) "
                f"for pose/segmentation heads, or set mode='encoder' for a pooled "
                f"head."
            )
            logger.error(message)
            raise ValueError(message)

        self._pyramid_strides = strides
        self._pyramid_channels = channels
        deepest_stride = strides[-1]
        x_in_shape = channels[-1]

        if deepest_stride != max_stride:
            logger.warning(
                f"Backbone '{self.model_name}' has a deepest stride of "
                f"{deepest_stride}, but config max_stride={max_stride}. Using the "
                f"probed value {deepest_stride}."
            )
        self.max_stride = deepest_stride

        n_skips = len(strides) - 1  # every map except the bottleneck is a skip
        up_blocks = int(np.log2(deepest_stride / self.output_stride))
        if up_blocks < 1:
            message = (
                f"output_stride={self.output_stride} is >= the backbone's deepest "
                f"stride {deepest_stride}; nothing to decode. Lower output_stride."
            )
            logger.error(message)
            raise ValueError(message)

        # stem_blocks/down_blocks are chosen so decoder blocks past the available
        # skips use the no-concat (feat_concat=False) path. The finest HF stride is
        # typically 4, so reaching output_stride=2 adds one learned-upsample block
        # with no skip (see encoder_decoder.Decoder for the branch condition).
        stem_blocks = 1
        # Keep the feat_concat=False threshold (down_blocks + stem_blocks) equal to
        # n_skips so decoder blocks past the available skips take the no-concat
        # path. Must NOT clamp to 1: with only 2 feature maps (n_skips == 1, e.g. a
        # 2-entry out_indices) a clamp to 1 pushes the threshold to 2, so block 1 is
        # built expecting a skip but gets None at forward -> channel mismatch.
        down_blocks = max(0, n_skips - stem_blocks)
        encoder_channels = channels[:-1][::-1]  # skip channels, deepest-first

        self.dec = Decoder(
            x_in_shape=x_in_shape,
            output_stride=self.output_stride,
            current_stride=deepest_stride,
            filters=channels[0],
            up_blocks=up_blocks,
            down_blocks=down_blocks,
            stem_blocks=stem_blocks,
            filters_rate=self.filters_rate,
            convs_per_block=self.convs_per_block,
            kernel_size=self.kernel_size,
            up_interpolate=self.up_interpolate,
            encoder_channels=encoder_channels,
            prefix="pretrained_dec",
        )
        self.decoder_stride_to_filters = self.dec.stride_to_filters
        # Class-vectors head reads middle_blocks[-1].filters (bottleneck channels).
        self.middle_blocks = nn.ModuleList([_FiltersHolder(x_in_shape)])

    def _build_direct_decoder(self, max_stride: int) -> None:
        """Case C with a direct ``vit_decoder``: ViTPose-style or pixel-shuffle.

        The last tapped token map (stride ``token_stride``) is upsampled straight
        to ``output_stride`` by a :class:`ViTPoseDecoder` (``classic`` /
        ``simple``) or a :class:`PixelShufflePoseDecoder` (``pixshuf_*``); no
        pyramid neck and no UNet decoder are built. The head reads the single
        output at ``output_stride``; pooled heads (class vectors) read the token
        map.
        """
        if self.output_stride > self.token_stride:
            message = (
                f"output_stride={self.output_stride} is coarser than the token "
                f"stride {self.token_stride} of '{self.model_name}'; the "
                f"'{self.vit_decoder}' decoder only upsamples. Use output_stride <= "
                f"{self.token_stride}."
            )
            logger.error(message)
            raise ValueError(message)
        if max_stride % self.token_stride != 0:
            message = (
                f"max_stride={max_stride} must be a multiple of the token stride "
                f"{self.token_stride} so padded inputs tile the '{self.model_name}' "
                "token grid exactly."
            )
            logger.error(message)
            raise ValueError(message)
        pixshuf = self.vit_decoder in VIT_PIXSHUF_DECODERS
        if pixshuf and (self.output_stride != 4 or self.token_stride != 16):
            message = (
                f"vit_decoder '{self.vit_decoder}' upsamples the stride-16 token "
                "grid 4x, so it needs output_stride 4 and token_stride 16 (got "
                f"output_stride={self.output_stride}, token_stride="
                f"{self.token_stride})."
            )
            logger.error(message)
            raise ValueError(message)
        self._probe_tokens()
        if self.simcc_spec is not None:
            expected_stride = self.simcc_spec.expected_output_stride
            if self.output_stride != expected_stride or self.token_stride != 16:
                message = (
                    f"vit_decoder='{self.vit_decoder}' requires output_stride="
                    f"{expected_stride} and token_stride=16 (got output_stride="
                    f"{self.output_stride}, token_stride={self.token_stride})."
                )
                logger.error(message)
                raise ValueError(message)
            if any(side % max_stride for side in self.simcc_spec.img_hw):
                message = (
                    f"vit_decoder='{self.vit_decoder}': the crop size "
                    f"{self.simcc_spec.img_hw} must be a multiple of max_stride "
                    f"{max_stride}."
                )
                logger.error(message)
                raise ValueError(message)
            if self.simcc_spec.variant == "simcc_b":
                self.vit_dec = SimCCStride8Neck(
                    in_channels=self.hidden_size,
                    out_channels=self.vit_decoder_channels,
                    in_img_channels=self.in_channels,
                    detail_channels=self.vit_detail_skip_channels,
                    upsample_mode=self.simcc_spec.upsample_mode,
                )
            else:
                self.vit_dec = SimCCStride16Neck(
                    in_channels=self.hidden_size,
                    out_channels=self.vit_decoder_channels,
                )
            self.max_stride = self.token_stride
            self.decoder_stride_to_filters = {
                self.output_stride: self.vit_dec.out_channels
            }
            self.head_kernel_size = 1
            self.middle_blocks = nn.ModuleList([_FiltersHolder(self.hidden_size)])
            return
        if pixshuf:
            self._build_pixshuf_decoder()
            return
        if self.vit_sage_layers and len(self.layers) >= 2:
            self.sage_fusion = SAGEMultiDepthFusion(
                in_channels=self.hidden_size,
                num_aux_taps=len(self.layers) - 1,
                bottleneck_channels=self.vit_sage_bottleneck,
                norm_type=self.vit_sage_norm,
            )
        try:
            self.vit_dec = ViTPoseDecoder(
                in_channels=self.hidden_size,
                kind=self.vit_decoder,
                upsample=self.token_stride // self.output_stride,
                channels=self.vit_decoder_channels,
                norm_type=self.vit_decoder_norm,
                upsample_type=self.vit_decoder_upsample,
                use_pepa_tcsu=self.vit_decoder_pepa_tcsu,
                pepa_tcsu_norm_type=self.vit_decoder_pepa_tcsu_norm,
            )
        except ValueError as e:
            logger.error(str(e))
            raise
        self.max_stride = self.token_stride
        self.decoder_stride_to_filters = {self.output_stride: self.vit_dec.out_channels}
        if self.vit_detail_skip:
            if self.output_stride != 4:
                message = (
                    "vit_detail_skip needs output_stride 4 "
                    f"(got {self.output_stride})."
                )
                logger.error(message)
                raise ValueError(message)
            self.vit_detail_skip_net = ViTDetailSkip(
                in_channels=self.in_channels,
                out_channels=self.vit_dec.out_channels,
                mid_channels=self.vit_detail_skip_channels,
                norm_type=self.vit_detail_skip_norm or self.vit_decoder_norm,
                use_strip_conv=self.vit_detail_skip_strip,
                anchor_gate=self.vit_detail_skip_anchor_gate,
            )
        # `simple` ends in ViTPose's 3x3 conv, which is the head's (see `Model`).
        self.head_kernel_size = self.vit_dec.head_kernel_size
        # Class-vectors head reads middle_blocks[-1].filters (the token map).
        self.middle_blocks = nn.ModuleList([_FiltersHolder(self.hidden_size)])

    def _build_pixshuf_decoder(self) -> None:
        """``vit_decoder: pixshuf_s4|pixshuf_s4_s8``: a :class:`PixelShufflePoseDecoder`.

        ``vit_decoder_channels`` sets the stride-8 channels (its default, 256,
        means 96), with ``max(32, mid // 2)`` at stride 4; ``vit_detail_skip_channels``
        is the width of the ``_s8`` image stem. There is no SAGE fusion and no
        detail skip.
        """
        mid = 96 if self.vit_decoder_channels == 256 else self.vit_decoder_channels
        self.vit_dec = PixelShufflePoseDecoder(
            in_channels=self.hidden_size,
            mid_channels=mid,
            out_channels=max(32, mid // 2),
            use_s8_stem=self.vit_decoder == "pixshuf_s4_s8",
            in_img_channels=self.in_channels,
            detail_channels=self.vit_detail_skip_channels,
        )
        stem = (
            f", a stride-8 image stem {self.vit_detail_skip_channels} wide "
            "(vit_detail_skip_channels)"
            if self.vit_dec.detail_stem is not None
            else ""
        )
        logger.info(
            f"vit_decoder '{self.vit_decoder}': {mid} channels at stride 8 "
            f"(vit_decoder_channels {self.vit_decoder_channels}), "
            f"{self.vit_dec.out_channels} at stride 4{stem}."
        )
        self.max_stride = self.token_stride
        self.decoder_stride_to_filters = {self.output_stride: self.vit_dec.out_channels}
        self.head_kernel_size = self.vit_dec.head_kernel_size
        self.middle_blocks = nn.ModuleList([_FiltersHolder(self.hidden_size)])

    def _build_encoder_only(self, strides: List[int], channels: List[int]) -> None:
        """Case B: expose a pooled bottleneck for a class-vectors/embedding head."""
        self.max_stride = strides[-1]
        hidden = channels[-1]
        # No decoder: outputs=[] routes every head to `middle_output`.
        self.decoder_stride_to_filters = {}
        self.middle_blocks = nn.ModuleList([_FiltersHolder(hidden)])

    # ---------------------------------------------------------------- weights

    def fuse_bn_for_export(self) -> int:
        """Algebraically fold ``Conv2d/ConvTranspose2d + BatchNorm2d`` in decoder/neck.

        Folds :attr:`vit_dec` (including ``PEPATCSUUpsample`` and the
        pixel-shuffle decoder's stride-8 stem),
        :attr:`vit_detail_skip_net`, and :attr:`sage_fusion` in-place so
        exported ONNX/TensorRT graphs emit zero ``BatchNormalization`` ops.
        Call only in ``eval()`` mode prior to export or inference.

        Returns:
            Total number of ``BatchNorm2d`` layers folded.
        """
        n_folded = 0
        for attr in ("vit_dec", "vit_detail_skip_net", "sage_fusion"):
            sub = getattr(self, attr, None)
            if sub is not None and hasattr(sub, "fuse_bn_for_export"):
                n_folded += int(sub.fuse_bn_for_export())
        return n_folded

    def reload_pretrained_weights(self) -> None:
        """Re-apply the snapshotted pretrained weights to the encoder.

        The LightningModule applies xavier init to the whole model (clobbering the
        encoder), then calls this to restore the pretrained weights — mirroring the
        convnext/swint ImageNet-load ordering. Also re-zeroes any zero-initialized
        spatial prompt adapter, detail skip, PEPA-TCSU, and SAGE fusion modules,
        and resets the pixel-shuffle decoder's stem gate, so
        ``init_weights='xavier'`` never breaks identity parity at initialization.
        """
        if getattr(self, "prompt_adapter", None) is not None:
            self.prompt_adapter.reset_zero_init()
        if getattr(self, "vit_detail_skip_net", None) is not None:
            self.vit_detail_skip_net.reset_zero_init()
        if getattr(self, "vit_dec", None) is not None and hasattr(
            self.vit_dec, "reset_identity_init"
        ):
            self.vit_dec.reset_identity_init()
        if getattr(self, "sage_fusion", None) is not None:
            self.sage_fusion.reset_identity_init()
        if self._pretrained_sd is None:
            return
        self.enc.load_state_dict(self._pretrained_sd)
        logger.info(f"Restored pretrained weights for backbone '{self.model_name}'.")

    def freeze_encoder(self) -> None:
        """Freeze the pretrained encoder (feature extraction; decoder/head train).

        The encoder stays in eval mode for the whole run (``FreezableEncoderMixin``
        re-applies it on every ``train()``), so BatchNorm keeps its pretrained
        running statistics.
        """
        super().freeze_encoder()
        logger.info(f"Froze pretrained encoder '{self.model_name}'.")

    def encoder_param_groups(
        self,
        base_lr: float,
        encoder_lr_scale: Optional[float] = None,
        layer_decay: Optional[float] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Optimizer parameter groups for the encoder's trainable parameters.

        Args:
            base_lr: The base learning rate (used as-is by every non-encoder
                parameter).
            encoder_lr_scale: Overrides the backbone's own ``encoder_lr_scale``
                (``trainer_config.optimizer.encoder_lr_scale``); ``None`` keeps it.
            layer_decay: Overrides the backbone's own ``layer_decay``
                (``trainer_config.optimizer.layer_decay``); ``None`` keeps it.

        Returns:
            ``None`` when the encoder trains at the base LR (``encoder_lr_scale ==
            1`` and no ``layer_decay``) so the optimizer keeps a single group;
            otherwise a list of ``{"params", "lr", "name"}`` groups covering
            exactly the encoder parameters that require grad (named ``"encoder"``,
            or ``"encoder/depth<k>"`` per layer-decay depth).
        """
        scale = self.encoder_lr_scale if encoder_lr_scale is None else encoder_lr_scale
        decay = self.layer_decay if layer_decay is None else layer_decay
        if scale == 1.0 and not decay:
            return None
        named = [(n, p) for n, p in self.enc.named_parameters() if p.requires_grad]
        if not named:
            return None
        single = [
            {"params": [p for _, p in named], "lr": base_lr * scale, "name": "encoder"}
        ]
        if not decay:
            return single

        num_layers = getattr(self, "num_layers", None) or getattr(
            getattr(self.enc, "config", None), "num_hidden_layers", None
        )
        if not self.isotropic or not num_layers:
            logger.warning(
                f"layer_decay applies to plain-ViT encoders; '{self.model_name}' is "
                "hierarchical, so only encoder_lr_scale is used."
            )
            return single

        groups: Dict[int, List[torch.Tensor]] = {}
        for param, depth in encoder_param_depths(named, num_layers):
            groups.setdefault(depth, []).append(param)
        return [
            {
                "params": params,
                "lr": base_lr * scale * decay ** (num_layers + 1 - depth),
                "name": f"encoder/depth{depth:02d}",
            }
            for depth, params in sorted(groups.items())
        ]

    # ------------------------------------------------------------------ config

    @classmethod
    def from_config(
        cls, config: DictConfig, spatial_heads: bool = False
    ) -> "PretrainedBackbone":
        """Create a `PretrainedBackbone` from a config leaf.

        Args:
            config: The ``backbone_config.pretrained`` leaf.
            spatial_heads: Whether the model has a spatial head (see
                ``_resolve_mode``).
        """

        def get(key, default):
            return OmegaConf.select(config, key, default=default)

        return cls(
            source=get("source", "hf"),
            model_name=OmegaConf.select(config, "model_name"),
            in_channels=get("in_channels", 3),
            output_stride=get("output_stride", 2),
            max_stride=get("max_stride", 32),
            weights=get("weights", True),
            mode=get("mode", "auto"),
            out_indices=get("out_indices", None),
            freeze=get("freeze", False),
            revision=get("revision", None),
            normalize=get("normalize", True),
            image_mean=get("image_mean", None),
            image_std=get("image_std", None),
            filters_rate=get("filters_rate", 2.0),
            convs_per_block=get("convs_per_block", 2),
            kernel_size=get("kernel_size", 3),
            up_interpolate=get("up_interpolate", True),
            layers=get("layers", None),
            vit_neck=get("vit_neck", "dpt"),
            neck_channels=get("neck_channels", None),
            token_stride=get("token_stride", None),
            gradient_checkpointing=get("gradient_checkpointing", False),
            encoder_lr_scale=get("encoder_lr_scale", 1.0),
            layer_decay=get("layer_decay", None),
            detail_stem=get("detail_stem", False),
            detail_channels=get("detail_channels", None),
            vit_decoder=get("vit_decoder", "unet"),
            vit_decoder_channels=get("vit_decoder_channels", 256),
            vit_final_norm=get("vit_final_norm", None),
            vit_decoder_norm=get("vit_decoder_norm", "batch"),
            vit_decoder_upsample=get("vit_decoder_upsample", "deconv"),
            vit_decoder_pepa_tcsu=get("vit_decoder_pepa_tcsu", False),
            vit_decoder_pepa_tcsu_norm=get("vit_decoder_pepa_tcsu_norm", None),
            vit_detail_skip=get("vit_detail_skip", False),
            vit_detail_skip_channels=get("vit_detail_skip_channels", 64),
            vit_detail_skip_norm=get("vit_detail_skip_norm", None),
            vit_detail_skip_strip=get("vit_detail_skip_strip", False),
            vit_detail_skip_anchor_gate=get("vit_detail_skip_anchor_gate", False),
            vit_sage_layers=get("vit_sage_layers", None),
            vit_sage_bottleneck=get("vit_sage_bottleneck", 64),
            vit_sage_norm=get("vit_sage_norm", "batch"),
            spatial_heads=spatial_heads,
            drop_path_rate=get("drop_path_rate", None),
            prompt_channels=get("prompt_channels", 0),
            prompt_sigma=get("prompt_sigma", 16.0),
            prompt_vis_power=get("prompt_vis_power", 1.0),
            prompt_token_space=get("prompt_token_space", None),
            hf_config_path=get("_hf_config_path", None),
            skip_image_processor=bool(get("_skip_image_processor", False)),
        )

    # ------------------------------------------------------------------ forward

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Apply model-specific per-channel normalization to a [0, 1] tensor."""
        if not self.normalize:
            return x
        return (x - self.image_mean) / self.image_std

    def _merge_detail(
        self, maps: List[torch.Tensor], detail: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Concatenate detail-stem features (strides 2/4/8) into the pyramid."""
        by_stride: Dict[int, List[torch.Tensor]] = {
            st: [m] for st, m in zip(self._neck_strides, maps)
        }
        for st, d in zip((2, 4, 8), detail):
            if st in self._stem_strides:
                by_stride.setdefault(st, []).append(d)
        return [
            (
                torch.cat(by_stride[st], dim=1)
                if len(by_stride[st]) > 1
                else by_stride[st][0]
            )
            for st in sorted(by_stride)
        ]

    def _timm_intermediates(
        self, x: torch.Tensor, indices: List[int]
    ) -> List[torch.Tensor]:
        """Run timm's ``forward_intermediates`` (NCHW, stopping after the last index).

        Gradient checkpointing, when enabled, is switched per call from the
        encoder's mode and the grad state: timm checks only its own flag (HF also
        checks ``self.training``), and Lightning restores module modes by setting
        ``.training`` directly, so a ``train()`` hook would never see them.
        Inference, export and a frozen encoder therefore run without it.
        """
        timm_model = self.enc.timm_model
        if getattr(self, "_timm_grad_ckpt", False):
            on = self.enc.training and torch.is_grad_enabled()
            if getattr(self, "_timm_grad_ckpt_on", None) != on:
                timm_model.set_grad_checkpointing(on)
                self._timm_grad_ckpt_on = on
        return timm_model.forward_intermediates(
            x,
            indices=indices,
            output_fmt="NCHW",
            intermediates_only=True,
            **self._timm_kwargs,
        )

    def _timm_intermediates_with_prompt(
        self,
        x: torch.Tensor,
        indices: List[int],
        prompt_delta: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Run timm plain-ViT blocks with ``prompt_delta`` added to patch embeddings.

        Pure tensor path (no forward hooks on ``patch_embed``) so ``torch.compile``,
        ONNX, and TensorRT trace cleanly without graph breaks. Mirrors
        ``timm.models.eva.Eva.forward_intermediates`` and
        ``timm.models.vision_transformer.VisionTransformer.forward_intermediates``.
        """
        timm_model = self.enc.timm_model
        if getattr(self, "_timm_grad_ckpt", False):
            on = self.enc.training and torch.is_grad_enabled()
            if getattr(self, "_timm_grad_ckpt_on", None) != on:
                timm_model.set_grad_checkpointing(on)
                self._timm_grad_ckpt_on = on

        if hasattr(timm_model, "patch_embed") and hasattr(timm_model, "blocks"):
            from timm.models._features import feature_take_indices
            from torch.utils.checkpoint import checkpoint as _grad_ckpt

            b, _, height, width = x.shape
            take_indices, max_index = feature_take_indices(
                len(timm_model.blocks), indices
            )
            take_set = set(take_indices)

            pe = timm_model.patch_embed(x)
            pe = SpatialPromptAdapter.add_to_patch_embeddings(pe, prompt_delta)
            pos_out = timm_model._pos_embed(pe)
            if isinstance(pos_out, tuple):
                tokens, rot_pos_embed = pos_out
            else:
                tokens, rot_pos_embed = pos_out, None
            if getattr(timm_model, "patch_drop", None) is not None:
                tokens = timm_model.patch_drop(tokens)
            if getattr(timm_model, "norm_pre", None) is not None:
                tokens = timm_model.norm_pre(tokens)

            stop_early = bool(self._timm_kwargs.get("stop_early", False))
            blocks = (
                timm_model.blocks
                if (torch.jit.is_scripting() or not stop_early)
                else timm_model.blocks[: max_index + 1]
            )
            rope_mixed = bool(getattr(timm_model, "rope_mixed", False))
            grad_ckpt = (
                bool(getattr(timm_model, "grad_checkpointing", False))
                and not torch.jit.is_scripting()
            )

            intermediates: List[torch.Tensor] = []
            for i, blk in enumerate(blocks):
                if rot_pos_embed is not None:
                    rope_i = rot_pos_embed[i] if rope_mixed else rot_pos_embed
                    if grad_ckpt:
                        tokens = _grad_ckpt(
                            blk, tokens, rope=rope_i, use_reentrant=False
                        )
                    else:
                        tokens = blk(tokens, rope=rope_i)
                else:
                    if grad_ckpt:
                        tokens = _grad_ckpt(blk, tokens, use_reentrant=False)
                    else:
                        tokens = blk(tokens)
                if i in take_set:
                    intermediates.append(tokens)

            n_prefix = int(getattr(timm_model, "num_prefix_tokens", 0) or 0)
            if n_prefix:
                intermediates = [y[:, n_prefix:] for y in intermediates]
            gh, gw = timm_model.patch_embed.dynamic_feat_size((height, width))
            return [
                y.reshape(-1, gh, gw, y.shape[-1]).permute(0, 3, 1, 2).contiguous()
                for y in intermediates
            ]

        handle = timm_model.patch_embed.register_forward_hook(
            lambda _m, _inp, out: SpatialPromptAdapter.add_to_patch_embeddings(
                out, prompt_delta
            )
        )
        try:
            return self._timm_intermediates(x, indices)
        finally:
            handle.remove()

    def _stage_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Stage outputs of a hierarchical encoder (Case A/B), finest first."""
        if self.is_timm:
            return self._timm_intermediates(x, self._timm_stage_indices)
        return self.enc(x).feature_maps

    def _tap_norm_fns(self) -> List[nn.Module]:
        """The norm applied to each tap: a fresh `tap_norms` entry or the final norm."""
        final_taps = getattr(self, "_final_norm_taps", None) or [False] * len(
            self.tap_norms
        )
        return [
            self.enc.get_submodule(self._final_norm_name) if final else norm
            for norm, final in zip(self.tap_norms, final_taps)
        ]

    def _hf_patch_embedding(self) -> Optional[nn.Module]:
        """The patch-embedding module of a Hugging Face ViT, or ``None``.

        ``embeddings.patch_embeddings`` (ViT, DINOv2, MAE, ...) or
        ``embeddings.patch_embedding`` (CLIP, SigLIP).
        """
        embeddings = getattr(self.enc, "embeddings", None)
        for name in ("patch_embeddings", "patch_embedding"):
            module = getattr(embeddings, name, None)
            if isinstance(module, nn.Module):
                return module
        return None

    def _tap_tokens(
        self, x: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """Run a plain ViT and return the tapped layers as NCHW token maps.

        The input is resampled so its token grid is ``H / token_stride`` by
        ``W / token_stride`` (a no-op when the patch size equals the token
        stride), so each map sits exactly at stride ``token_stride``.
        """
        b, _, h, w = x.shape
        gh, gw = h // self.token_stride, w // self.token_stride
        size = (gh * self.patch_size, gw * self.patch_size)
        if (h, w) != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        prompt_delta = None
        if self.prompt_adapter is not None:
            if prompt is not None:
                p = prompt
                if isinstance(self.prompt_adapter, TokenSpacePromptAdapter):
                    # Pooled (or resized) to the token grid by the adapter.
                    prompt_delta = self.prompt_adapter(p, token_hw=(gh, gw))
                else:
                    if p.shape[-2:] != size:
                        p = F.interpolate(
                            p, size=size, mode="bilinear", align_corners=False
                        )
                    prompt_delta = self.prompt_adapter(p)
            elif self.prompt_adapter.proj.bias is not None:
                # Match Conv2d(zeros) == proj.bias so eager prompt=None equals
                # prompt=zeros (and 2-input ONNX/TRT exports fed zero prompts)
                # even after training moves proj.bias away from zero.
                prompt_delta = (
                    self.prompt_adapter.proj.bias.to(device=x.device, dtype=x.dtype)
                    .view(1, -1, 1, 1)
                    .expand(x.shape[0], -1, gh, gw)
                )
        if self.is_timm:
            # timm strips prefix tokens and returns NCHW grids itself, one per
            # distinct block (a repeated tap is looked up again below).
            unique = sorted(set(self.layers))
            indices = [layer - 1 for layer in unique]
            if prompt_delta is not None:
                maps = self._timm_intermediates_with_prompt(x, indices, prompt_delta)
            else:
                maps = self._timm_intermediates(x, indices)
            by_layer = dict(zip(unique, maps))
            return [
                norm(by_layer[layer].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                for norm, layer in zip(self._tap_norm_fns(), self.layers)
            ]
        kwargs = dict(self._call_kwargs)
        if self._identity_noise:
            # MAE shuffles tokens by argsort(noise); monotone noise keeps the order.
            noise = torch.arange(gh * gw, device=x.device, dtype=x.dtype)
            kwargs["noise"] = noise.unsqueeze(0).expand(b, -1)
        if prompt_delta is not None:
            # The constructor checked that the module exists.
            handle = self._hf_patch_embedding().register_forward_hook(
                lambda _m, _inp, out: SpatialPromptAdapter.add_to_patch_embeddings(
                    out, prompt_delta
                )
            )
            try:
                hidden_states = self.enc(pixel_values=x, **kwargs).hidden_states
            finally:
                handle.remove()
        else:
            hidden_states = self.enc(pixel_values=x, **kwargs).hidden_states

        maps = []
        for norm, layer in zip(self._tap_norm_fns(), self.layers):
            tokens = hidden_states[layer]
            if tokens.dim() == 4:  # (B, h, w, C) grids, e.g. SAM's ViT
                tokens = tokens.flatten(1, 2)
            # Prefix tokens (CLS, registers, ...) lead the sequence.
            tokens = norm(tokens[:, tokens.shape[1] - gh * gw :, :])
            maps.append(tokens.transpose(1, 2).reshape(b, -1, gh, gw))
        return maps

    def token_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """The tapped token maps of a plain ViT (``mode="tokens"``).

        Args:
            x: ``(B, in_channels, H, W)`` images in ``[0, 1]``; ``H`` and ``W``
                should be multiples of ``token_stride``.

        Returns:
            One ``(B, hidden_size, H / token_stride, W / token_stride)`` map per
            tapped layer, prefix tokens dropped, after its tap norm.
        """
        return run_encoder(self._tap_tokens, self._normalize(x))

    def forward(
        self, x: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """Forward pass emitting the sleap-nn backbone dict contract.

        Args:
            x: Input tensor ``(B, in_channels, H, W)`` in ``[0, 1]`` (grayscale is
                already replicated to 3 channels upstream in `Model.forward`).
            prompt: Optional ``(B, prompt_channels, H, W)`` spatial prompt map
                injected into ViT patch embeddings via :attr:`prompt_adapter`. A
                token-space adapter also takes it at the token grid
                ``(H / token_stride, W / token_stride)``.

        Returns:
            Case A/C: ``{"outputs": [...], "strides": [...], "middle_output":
            bottleneck, "intermediate_feat": bottleneck}`` (Case C's bottleneck is
            the stride ``2 * token_stride`` neck level).
            Case B: ``{"outputs": [], "strides": [], "middle_output": bottleneck,
            "intermediate_feat": bottleneck}``.
            Case C also carries ``"last_tap"``: the deepest tapped token map
            (stride ``token_stride``, after its tap norm).
            ``mode="tokens"``: the list of :meth:`token_maps` instead (the
            ``bbox_detr`` backbone contract).
        """
        if self.mode == "tokens":
            return self.token_maps(x)
        x = self._normalize(x)
        if self.token_path:
            if prompt is not None and self.prompt_adapter is not None:
                feats = run_encoder(self._tap_tokens, x, prompt)
            else:
                feats = run_encoder(self._tap_tokens, x)
        else:
            if isinstance(self.prompt_adapter, HierarchicalPromptAdapter):
                x = self.prompt_adapter.add_to_input(x, prompt)
            feats = run_encoder(self._stage_maps, x)

        if self.mode == "encoder":
            bottleneck = feats[-1]
            return {
                "outputs": [],
                "strides": [],
                "middle_output": bottleneck,
                "intermediate_feat": bottleneck,
            }

        if self.direct_decoder:
            tokens = feats[-1]
            dec_in = (
                self.sage_fusion(feats)
                if self.sage_fusion is not None and len(feats) >= 2
                else tokens
            )
            if (
                isinstance(self.vit_dec, PixelShufflePoseDecoder)
                or self.simcc_spec is not None
            ):
                # PixelShuffle _s8 and SimCC _b stems read the normalized image.
                dec_out = self.vit_dec(dec_in, x)
            else:
                dec_out = self.vit_dec(dec_in)
            detail_s2 = None
            if self.vit_detail_skip_net is not None:
                dec_out, detail_s2 = self.vit_detail_skip_net.fuse_with_stride2(
                    dec_out, x
                )
            out_dict: Dict[str, Any] = {
                "outputs": [dec_out],
                "strides": [self.output_stride],
                "middle_output": tokens,
                "intermediate_feat": tokens,
                "last_tap": tokens,
            }
            if detail_s2 is not None:
                out_dict["detail_s2"] = detail_s2
            return out_dict

        if self.token_path:
            # Case C: the neck turns the tapped token maps into the pyramid.
            maps = self.neck(feats)  # finest -> coarsest (stride asc)
            if self.detail_stem:
                maps = self._merge_detail(maps, self.stem(x))
        else:
            # Case A: rebuild the stride-ordered pyramid from the stage outputs.
            maps = self._select_pyramid(feats)  # finest -> coarsest (stride asc)
            if isinstance(self.prompt_adapter, HierarchicalPromptAdapter):
                n_maps = len(self.prompt_adapter.pyramid_projs)
                maps = maps[:-n_maps] + self.prompt_adapter.add_to_pyramid(
                    maps[-n_maps:], prompt
                )
        # Feed skips into the decoder.
        bottleneck = maps[-1]
        skips = maps[:-1][::-1]  # deepest-first, matching encoder_channels
        out = self.dec(bottleneck, skips)
        out["middle_output"] = bottleneck
        if self.token_path:
            # The deepest tapped token map, before the neck (read by distillation).
            out["last_tap"] = feats[-1]
        return out
