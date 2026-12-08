"""Native safetensors checkpoint I/O and weights-only model directory export.

Provides a single source of truth for resolving, loading, and writing model
weights in both PyTorch Lightning ``.ckpt`` and pickle-free ``model.safetensors``
formats across inference, evaluation, export, distillation, and transfer
learning.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Optional, Tuple, Union

from loguru import logger
from omegaconf import DictConfig, OmegaConf
import torch

import sleap_nn
from sleap_nn.config.model_config import config_to_save
from sleap_nn.config.utils import (
    BACKBONE_CONFIG_FILENAME,
    get_backbone_type_from_cfg,
    load_saved_config,
    resolve_model_dir,
)

#: Standard pickle-free weights filename inside a model directory.
SAFETENSORS_FILENAME = "model.safetensors"

#: Standard PyTorch Lightning checkpoint filename inside a model directory.
CKPT_FILENAME = "best.ckpt"

#: Format marker recorded in ``model.safetensors`` ``__metadata__``.
SAFETENSORS_FORMAT_VERSION = "sleap_nn_safetensors_v1"

#: A QAT checkpoint's activation ranges: ``AMAX_CHECKPOINT_KEY`` of
#: :mod:`sleap_nn.export.quantization.calibration` (which cannot be imported here:
#: ``sleap_nn.export`` imports this module).
QAT_AMAX_KEY = "nvfp4_act_amax"

#: Config paths holding local filesystem paths or private run identifiers that
#: are cleared by :func:`scrub_config_for_sharing` when ``scrub_paths=True``.
#: Each entry is ``(dotted_path, replacement_value)``.
SCRUBBED_SHARING_KEYS: Tuple[Tuple[str, Any], ...] = (
    ("filename", ""),
    ("data_config.train_labels_path", None),
    ("data_config.val_labels_path", None),
    ("data_config.test_file_path", None),
    ("data_config.cache_img_path", None),
    ("data_config.preprocessing.crop_bbox_detector", None),
    ("model_config.pretrained_backbone_weights", None),
    ("model_config.pretrained_head_weights", None),
    ("model_config.init_from.path", None),
    ("trainer_config.ckpt_dir", ""),
    ("trainer_config.resume_ckpt_path", None),
    ("trainer_config.distillation.teacher", None),
    ("trainer_config.wandb.entity", None),
    ("trainer_config.wandb.project", None),
    ("trainer_config.wandb.name", None),
    ("trainer_config.wandb.prv_runid", None),
    ("trainer_config.wandb.group", None),
    ("trainer_config.wandb.current_run_id", None),
    ("trainer_config.wandb.gallery_labs", None),
)


def is_safetensors_file(path: Union[str, Path]) -> bool:
    """Return True if ``path`` has a ``.safetensors`` suffix."""
    return Path(path).suffix.lower() == ".safetensors"


def has_weights_file(model_dir: Union[str, Path]) -> bool:
    """Return True if ``model_dir`` holds ``model.safetensors`` or ``best.ckpt``."""
    d = Path(model_dir)
    if not d.is_dir():
        return False
    return (d / SAFETENSORS_FILENAME).is_file() or (d / CKPT_FILENAME).is_file()


def resolve_weights_file(
    path: Union[str, Path], *, prefer_safetensors: bool = True
) -> Path:
    """Resolve a model directory or checkpoint file path to a weights file.

    When ``path`` is a directory, prefers ``model.safetensors`` over
    ``best.ckpt`` (when ``prefer_safetensors=True``) so pickle-free weights are
    used whenever present.

    Args:
        path: Model directory, ``.safetensors`` file, or ``.ckpt`` file.
        prefer_safetensors: Prefer ``model.safetensors`` over ``best.ckpt``
            when both exist in a directory. Default: ``True``.

    Returns:
        Path to the resolved weights file.

    Raises:
        FileNotFoundError: If no weights file exists at ``path``.
    """
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        order = (
            (SAFETENSORS_FILENAME, CKPT_FILENAME)
            if prefer_safetensors
            else (CKPT_FILENAME, SAFETENSORS_FILENAME)
        )
        for name in order:
            candidate = p / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No {SAFETENSORS_FILENAME} or {CKPT_FILENAME} found in {p}"
        )
    raise FileNotFoundError(f"Checkpoint or weights file not found: {p}")


def is_dataset_residual_key(key: str) -> bool:
    """Return True if ``key`` belongs to a training-only ``dataset_residual_head``."""
    return key.startswith("dataset_residual_head.") or ".dataset_residual_head." in key


def is_training_only_state_key(key: str) -> bool:
    """Return True if ``key`` is a training-only parameter stripped for inference/export.

    Matches ``distiller.*``, ``chain_losses.*``, any non-model
    ``<name>.<chain-loss key>`` (e.g. ``*.trace_head.*``), and any
    ``*.dataset_residual_head.*`` / ``dataset_residual_head.*`` key.
    """
    from sleap_nn.training.chain_losses import CHAIN_LOSS_STATE_PREFIXES
    from sleap_nn.training.distillation import STATE_PREFIX as DISTILLER_PREFIX
    from sleap_nn.training.lightning_modules import CHAIN_LOSSES_PREFIX

    top, _, rest = key.partition(".")
    return (
        key.startswith(DISTILLER_PREFIX)
        or key.startswith(CHAIN_LOSSES_PREFIX)
        or (top != "model" and rest.startswith(CHAIN_LOSS_STATE_PREFIXES))
        or is_dataset_residual_key(key)
    )


def prepare_state_dict_for_safetensors(
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Prepare a state dict for ``safetensors.torch.save_file``.

    - Strips training-only keys: ``distiller.*``, ``chain_losses.*``, any
      non-model ``<name>.<chain-loss key>`` (e.g. ``*.trace_head.*``), and
      ``*.dataset_residual_head.*``, matching
      :meth:`LightningModel.on_load_checkpoint`.
    - Detaches tensors, moves them to CPU, and makes them contiguous.
    - Clones tensors that alias an earlier tensor's underlying storage so
      ``save_file`` never fails with ``Some tensors share memory``.
    """
    out: Dict[str, torch.Tensor] = {}
    seen_storage_ptrs: set[int] = set()

    for key, val in state_dict.items():
        if is_training_only_state_key(key):
            continue
        if not isinstance(val, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for state_dict[{key!r}], got "
                f"{type(val).__name__}."
            )
        tensor = val.detach().cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        storage_ptr = tensor.untyped_storage().data_ptr()
        if storage_ptr in seen_storage_ptrs:
            tensor = tensor.clone()
            storage_ptr = tensor.untyped_storage().data_ptr()
        seen_storage_ptrs.add(storage_ptr)
        out[key] = tensor

    return out


def _encode_safetensors_metadata(
    metadata: Optional[Mapping[str, Any]],
) -> Dict[str, str]:
    """Encode checkpoint metadata into string-only safetensors ``__metadata__``."""
    encoded: Dict[str, str] = {
        "format": SAFETENSORS_FORMAT_VERSION,
        "sleap_nn_version": str(sleap_nn.__version__),
    }
    if not metadata:
        return encoded
    for key, val in metadata.items():
        if val is None:
            continue
        if key == "sleap_nn_heads" or isinstance(val, (dict, list, tuple)):
            encoded[str(key)] = json.dumps(val)
        else:
            encoded[str(key)] = str(val)
    return encoded


def _decode_safetensors_metadata(raw: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """Decode safetensors ``__metadata__`` back to typed Python metadata."""
    if not raw:
        return {}
    decoded: Dict[str, Any] = dict(raw)
    if "sleap_nn_heads" in decoded and isinstance(decoded["sleap_nn_heads"], str):
        try:
            decoded["sleap_nn_heads"] = json.loads(decoded["sleap_nn_heads"])
        except Exception as e:
            logger.warning(f"Could not parse sleap_nn_heads safetensors metadata: {e}")
            decoded["sleap_nn_heads"] = None
    for int_key in ("epoch", "global_step"):
        if int_key in decoded and isinstance(decoded[int_key], str):
            try:
                decoded[int_key] = int(decoded[int_key])
            except ValueError:
                pass
    return decoded


def _sort_safetensors_metadata(path: Path) -> None:
    """Sort the ``__metadata__`` keys in the header of a ``.safetensors`` file, in place.

    ``save_file`` writes them in an order that changes from call to call, the only
    thing that makes two files of the same tensors differ.
    """
    with open(path, "r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        data = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
        # The same JSON in another order: never longer than the space it came from.
        if len(data) <= size:
            f.seek(8)
            f.write(data.ljust(size))


def save_safetensors(
    path: Union[str, Path],
    state_dict: Mapping[str, torch.Tensor],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write ``state_dict`` and optional ``metadata`` to a ``.safetensors`` file."""
    from safetensors.torch import save_file

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tensors = prepare_state_dict_for_safetensors(state_dict)
    encoded_meta = _encode_safetensors_metadata(metadata)
    save_file(tensors, dest.as_posix(), metadata=encoded_meta)
    _sort_safetensors_metadata(dest)
    return dest


def load_state_dict_and_metadata(
    path: Union[str, Path], *, map_location: str = "cpu"
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load ``(state_dict, metadata)`` from a ``.safetensors`` or ``.ckpt`` file.

    Safetensors files are always loaded onto CPU first (avoiding MPS/device
    string incompatibilities) and moved by the caller as needed.
    """
    p = Path(path)
    if is_safetensors_file(p):
        from safetensors import safe_open

        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(p.as_posix(), framework="pt", device="cpu") as f:
            raw_meta = f.metadata()
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        meta = _decode_safetensors_metadata(raw_meta)
        if str(map_location) != "cpu":
            tensors = {k: v.to(map_location) for k, v in tensors.items()}
        return tensors, meta

    ckpt = torch.load(p.as_posix(), map_location=map_location, weights_only=False)
    if isinstance(ckpt, Mapping) and "state_dict" in ckpt:
        sd = dict(ckpt["state_dict"])
        meta = {
            k: ckpt[k]
            for k in ("sleap_nn_heads", "epoch", "global_step", QAT_AMAX_KEY)
            if k in ckpt and ckpt[k] is not None
        }
    else:
        sd = dict(ckpt)
        meta = {}
    return sd, meta


def load_lightning_module_from_weights(
    cls: type,
    weights_path: Union[str, Path],
    *,
    map_location: str = "cpu",
    **kwargs: Any,
):
    """Instantiate ``cls`` and load weights from ``.safetensors`` or ``.ckpt``.

    For ``.safetensors``, constructs ``cls(**kwargs)`` and calls
    ``load_state_dict(sd, strict=True)`` (preserving all persistent buffers and
    ``_load_from_state_dict`` hooks) before moving to ``map_location``.
    For ``.ckpt``, delegates to ``cls.load_from_checkpoint(..., weights_only=False)``.
    """
    p = Path(weights_path)
    if is_safetensors_file(p):
        module = cls(**kwargs)
        sd, _ = load_state_dict_and_metadata(p, map_location="cpu")
        own_keys = set(module.state_dict().keys())
        sd = {
            k: v
            for k, v in sd.items()
            if k in own_keys or not is_training_only_state_key(k)
        }
        module.load_state_dict(sd, strict=True)
        module.to(map_location)
        return module

    return cls.load_from_checkpoint(
        checkpoint_path=p.as_posix(),
        map_location=map_location,
        weights_only=False,
        **kwargs,
    )


def scrub_config_for_sharing(
    cfg: DictConfig, *, scrub_paths: bool = True
) -> DictConfig:
    """Return a copy of ``cfg`` scrubbed of secrets and (optionally) local paths.

    Always runs :func:`~sleap_nn.config.model_config.config_to_save` to remove
    secrets such as ``trainer_config.wandb.api_key``. When ``scrub_paths=True``,
    also clears local filesystem paths and private W&B run identifiers listed in
    :data:`SCRUBBED_SHARING_KEYS` without mutating ``cfg``.
    """
    cleaned = config_to_save(cfg)
    plain = OmegaConf.create(OmegaConf.to_container(cleaned, resolve=False))
    if not scrub_paths:
        return plain
    for dotted_path, replacement in SCRUBBED_SHARING_KEYS:
        if "." in dotted_path:
            parent_path, leaf = dotted_path.rsplit(".", 1)
            parent = OmegaConf.select(plain, parent_path, default=None)
            if parent is not None and leaf in parent:
                parent[leaf] = replacement
        else:
            if dotted_path in plain:
                plain[dotted_path] = replacement
    return plain


def _maybe_write_backbone_config(
    src_dir: Path,
    out_dir: Path,
    cfg: DictConfig,
    state_dict: Mapping[str, torch.Tensor],
) -> Optional[Path]:
    """Copy or synthesize ``backbone_config.json`` for ``pretrained`` models."""
    src_bb = src_dir / BACKBONE_CONFIG_FILENAME
    dest_bb = out_dir / BACKBONE_CONFIG_FILENAME
    if src_bb.is_file():
        shutil.copy2(src_bb, dest_bb)
        return dest_bb

    backbone_type = get_backbone_type_from_cfg(cfg)
    if backbone_type != "pretrained":
        return None

    pretrained_cfg = OmegaConf.select(
        cfg, "model_config.backbone_config.pretrained", default=None
    )
    model_name = (
        OmegaConf.select(pretrained_cfg, "model_name", default=None)
        if pretrained_cfg is not None
        else None
    )
    revision = (
        OmegaConf.select(pretrained_cfg, "revision", default=None)
        if pretrained_cfg is not None
        else None
    )
    if not model_name:
        return None

    try:
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(model_name, revision=revision)
        payload = hf_cfg.to_dict()
        mean_t = state_dict.get("model.backbone.image_mean")
        std_t = state_dict.get("model.backbone.image_std")
        if mean_t is not None and std_t is not None:
            payload["sleap_nn_image_mean"] = mean_t.detach().cpu().flatten().tolist()
            payload["sleap_nn_image_std"] = std_t.detach().cpu().flatten().tolist()
        dest_bb.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dest_bb
    except Exception as e:  # noqa: BLE001 - best effort for legacy checkpoints offline
        logger.warning(
            f"Could not generate {BACKBONE_CONFIG_FILENAME} for legacy pretrained "
            f"checkpoint '{model_name}' ({e}); exported directory will still load "
            "when HuggingFace config cache or network is available."
        )
        return None


def export_safetensors(
    model_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    checkpoint_path: Optional[Union[str, Path]] = None,
    scrub_paths: bool = True,
    include_metrics: bool = True,
    include_training_log: bool = True,
    overwrite: bool = False,
) -> Path:
    """Export a stripped, weights-only, pickle-free model directory for safe sharing.

    Produces a self-contained directory loadable natively by ``sleap-nn``
    inference, evaluation, export, distillation, and ``init_from`` transfer
    learning — without optimizer states, EMA online shadow copies, pickled
    callbacks/paths, or training labels:

    - ``model.safetensors`` (weights + ``sleap_nn_heads``/``epoch``/``global_step``
      in ``__metadata__``; preserves EMA weights when the checkpoint was trained
      with EMA)
    - ``training_config.yaml`` (secret-scrubbed, and path-scrubbed when
      ``scrub_paths=True``)
    - ``backbone_config.json`` (copied or generated for ``pretrained`` backbones
      for 100% offline loading)
    - ``training_log.csv`` (if present and ``include_training_log=True``)
    - ``metrics.*.json`` (if present and ``include_metrics=True``; pickled
      ``.npz`` files are never copied)

    Args:
        model_dir: Source trained model directory (or path to its
            ``training_config.yaml`` / ``best.ckpt`` / ``model.safetensors``).
        output_dir: Destination directory for the weights-only bundle. Must be
            distinct from ``model_dir`` to avoid leaving stale weights next to
            ``best.ckpt``.
        checkpoint_path: Optional explicit ``.ckpt`` or ``.safetensors`` file
            to export instead of resolving from ``model_dir``.
        scrub_paths: Clear local filesystem paths and private W&B identifiers
            in the exported ``training_config.yaml``. Default: ``True``.
        include_metrics: Copy pure-JSON ``metrics.*.json`` files when present.
            Default: ``True``.
        include_training_log: Copy ``training_log.csv`` when present.
            Default: ``True``.
        overwrite: Replace an existing ``model.safetensors`` in ``output_dir``.
            Default: ``False``.

    Returns:
        Path to ``output_dir``.

    Raises:
        ValueError: If ``output_dir`` resolves to ``model_dir``.
        FileExistsError: If ``output_dir / "model.safetensors"`` already exists
            and ``overwrite=False``.
        FileNotFoundError: If ``training_config.yaml`` or weights cannot be found.
    """
    from sleap_nn.training.weight_transfer import _heads_from_config

    src_dir = Path(resolve_model_dir(model_dir))
    out_dir = Path(output_dir)
    if out_dir.resolve() == src_dir.resolve():
        raise ValueError(
            "output_dir must be a different directory from model_dir so a "
            "weights-only model.safetensors is never left stale next to best.ckpt."
        )

    dest_weights = out_dir / SAFETENSORS_FILENAME
    if dest_weights.exists() and not overwrite:
        raise FileExistsError(
            f"{dest_weights} already exists; pass overwrite=True (--overwrite) "
            "to replace it."
        )

    cfg_path = src_dir / "training_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"No training_config.yaml found in {src_dir}")
    cfg = load_saved_config(cfg_path)

    weights_src = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else resolve_weights_file(src_dir)
    )
    state_dict, meta = load_state_dict_and_metadata(weights_src, map_location="cpu")
    act_amax = meta.pop(QAT_AMAX_KEY, None)  # goes to its own file, below

    # Preserve or derive head channel names so init_from / transfer learning
    # works even without training_config.yaml.
    if not meta.get("sleap_nn_heads"):
        derived_heads = _heads_from_config(cfg)
        if derived_heads:
            meta["sleap_nn_heads"] = derived_heads

    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(dest_weights, state_dict, metadata=meta)

    scrubbed_cfg = scrub_config_for_sharing(cfg, scrub_paths=scrub_paths)
    OmegaConf.save(scrubbed_cfg, (out_dir / "training_config.yaml").as_posix())

    _maybe_write_backbone_config(src_dir, out_dir, cfg, state_dict)

    if include_training_log:
        log_src = src_dir / "training_log.csv"
        if log_src.is_file():
            shutil.copy2(log_src, out_dir / "training_log.csv")

    if include_metrics:
        for json_file in sorted(src_dir.glob("metrics.*.json")):
            if json_file.is_file():
                shutil.copy2(json_file, out_dir / json_file.name)

    _write_qat_amax(act_amax, src_dir, out_dir)

    logger.info(f"Exported weights-only safetensors bundle to {out_dir}")
    return out_dir


def _write_qat_amax(
    act_amax: Optional[Mapping[str, Any]], src_dir: Path, out_dir: Path
) -> None:
    """Keep a QAT model's activation amax (``nvfp4_act_amax.json``) in an export.

    From the checkpoint's own ``nvfp4_act_amax`` entry (``act_amax``), else the
    source's sidecar, so ``sleap-nn export --precision nvfp4`` finds it next to
    ``model.safetensors``.
    """
    from sleap_nn.export.quantization.calibration import AMAX_SIDECAR

    if act_amax:
        (out_dir / AMAX_SIDECAR).write_text(json.dumps(act_amax, indent=2))
        return
    side = src_dir / AMAX_SIDECAR
    if side.is_file():
        shutil.copy2(side, out_dir / AMAX_SIDECAR)
