"""Activation ranges (``amax``) for NVFP4 export.

TensorRT's dynamic FP4 activation quantizer takes a static per-tensor global
scale, ``amax / (6 * 448)``: values beyond ``amax`` are clipped. The ``amax`` of
each quantized layer's input therefore has to cover the **whole** tensor,
including the class and register tokens of a DINOv2 / v3 encoder, whose
activations can be ~10x larger than the patch tokens'. Sources, max-merged per
layer:

- the quantization-aware training run (:mod:`sleap_nn.training.qat`): the
  sidecar ``nvfp4_act_amax.json`` next to the checkpoint, or the
  ``nvfp4_act_amax`` entry of the checkpoint itself, or a file given with
  ``--act-amax``;
- calibration on real frames (``--calibration labels.slp``) at the export's own
  input size: forward pre-hooks record each layer's full-tensor abs-max.

The JSON form, keyed by module name relative to the network
(:class:`~sleap_nn.architectures.model.Model`)::

    {"format": "nvfp4_act_amax", "version": 1, "block_size": 16,
     "amax": {"backbone.enc.timm_model.blocks.0.attn.qkv": 84.59, ...}}

Older amax files keyed by ``"<block>:<sub>"`` (e.g. ``"2:fc2"``) are read
too, resolved against the model's layer names.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import (
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
from torch import nn

from sleap_nn.export.quantization.targets import module_names_matching

#: Sidecar file written next to a QAT checkpoint.
AMAX_SIDECAR = "nvfp4_act_amax.json"
#: Key of the activation amax in a QAT Lightning checkpoint.
AMAX_CHECKPOINT_KEY = "nvfp4_act_amax"
#: ``"format"`` value of the JSON form.
AMAX_FORMAT = "nvfp4_act_amax"


def calibrate_act_amax(
    modules: Mapping[str, nn.Module], run: Callable[[], None]
) -> Dict[str, float]:
    """Record each module's full-tensor input abs-max while ``run()`` executes.

    Forward pre-hooks see every call's first input (all tokens, every batch);
    the result is the maximum over all of them.

    Args:
        modules: ``{name: module}`` to observe.
        run: Runs the calibration forward passes (called once, under
            ``torch.no_grad()``).

    Returns:
        ``{name: amax}`` for every module that ran.
    """
    amax: Dict[str, float] = {}
    hooks = []

    def make(name: str):
        def hook(_module, args):
            if not args or not isinstance(args[0], torch.Tensor) or not args[0].numel():
                return
            val = float(args[0].detach().float().abs().max())
            amax[name] = max(amax.get(name, 0.0), val)

        return hook

    for name, mod in modules.items():
        hooks.append(mod.register_forward_pre_hook(make(name)))
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hooks:
            h.remove()
    return amax


def _finite_amax(name: str, value) -> float:
    """``value`` as a float; raises unless it is finite and non-negative."""
    v = float(value)
    if not np.isfinite(v) or v < 0:
        raise ValueError(
            f"Activation amax of {name!r} is {v!r}: a range must be finite and "
            "non-negative (a non-finite activation reached it; recalibrate, or check "
            "the run that saved it)."
        )
    return v


def merge_amax(*maps: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Per-layer maximum over several ``amax`` maps (``None`` entries skipped).

    Raises:
        ValueError: A non-finite or negative value (it would otherwise be lost
            in the maximum, or poison the layer's scale).
    """
    out: Dict[str, float] = {}
    for m in maps:
        for k, v in (m or {}).items():
            out[k] = max(out.get(k, 0.0), _finite_amax(k, v))
    return out


def amax_to_json(
    amax: Mapping[str, float], block_size: int = 16, **extra
) -> Dict[str, object]:
    """The JSON form of an ``amax`` map (see the module docstring)."""
    data: Dict[str, object] = {
        "format": AMAX_FORMAT,
        "version": 1,
        "block_size": int(block_size),
        "amax": {k: float(v) for k, v in amax.items()},
    }
    data.update(extra)
    return data


def save_act_amax(
    path: Union[str, Path], amax: Mapping[str, float], block_size: int = 16, **extra
) -> Path:
    """Write an ``amax`` map as JSON (see the module docstring)."""
    path = Path(path)
    path.write_text(json.dumps(amax_to_json(amax, block_size, **extra), indent=2))
    return path


def parse_act_amax(
    data: Mapping[str, object], module_names: Optional[Iterable[str]] = None
) -> Dict[str, float]:
    """``{module name: amax}`` from the JSON form or a legacy flat map.

    Args:
        data: The JSON form (with an ``"amax"`` map), or a flat
            ``{key: amax}`` map whose keys are module names or legacy
            ``"<block>:<sub>"`` keys.
        module_names: The names to resolve legacy keys against: the quantized
            layers (a key matching none of them is dropped, several raise; a
            legacy key matches names ending in
            ``blocks.<block>.<attn|mlp>.<sub>``).

    Returns:
        ``{module name: amax}``.

    Raises:
        ValueError: A legacy key without ``module_names``, or one that matches
            several of them; a non-finite or negative value.
    """
    raw = data.get("amax", data) if isinstance(data, Mapping) else data
    if not isinstance(raw, Mapping):
        raise ValueError("An activation amax file must hold a {layer: amax} map.")
    names = list(module_names) if module_names is not None else None
    out: Dict[str, float] = {}
    for key, val in raw.items():
        if not isinstance(val, (int, float)):
            continue
        key = str(key)
        val = _finite_amax(key, val)
        if ":" in key and "." not in key:
            block, _, sub = key.partition(":")
            if names is None:
                raise ValueError(
                    f"Legacy amax key {key!r} needs the model's layer names to resolve."
                )
            hits = module_names_matching(names, int(block), sub)
            if not hits:
                continue  # not a quantized layer
            if len(hits) > 1:
                raise ValueError(
                    f"Legacy amax key {key!r} matches {len(hits)} layers "
                    f"({hits[:3]}); expected one."
                )
            key = hits[0]
        out[key] = max(out.get(key, 0.0), float(val))
    return out


def load_act_amax(
    path: Union[str, Path], module_names: Optional[Iterable[str]] = None
) -> Dict[str, float]:
    """Read an ``amax`` JSON file (:func:`parse_act_amax`)."""
    return parse_act_amax(json.loads(Path(path).read_text()), module_names)


def find_saved_amax(
    model_dir: Union[str, Path],
    checkpoint: Optional[Union[str, Path]] = None,
    module_names: Optional[Iterable[str]] = None,
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """The QAT ``amax`` saved with a model, if any.

    Looks for the ``nvfp4_act_amax`` entry of a ``.ckpt`` checkpoint (it belongs
    to exactly those weights), then for the sidecar ``nvfp4_act_amax.json`` in
    ``model_dir`` (written by QAT runs and kept by safetensors exports).

    Returns:
        ``(amax, source)``, or ``(None, None)`` when the model has none.
    """
    if checkpoint is not None and Path(checkpoint).suffix == ".ckpt":
        # The checkpoint's own entry first: it belongs to exactly these weights.
        ckpt = torch.load(
            Path(checkpoint).as_posix(),
            map_location="cpu",
            mmap=zipfile.is_zipfile(checkpoint),  # legacy files cannot be mapped
            weights_only=False,
        )
        data = ckpt.get(AMAX_CHECKPOINT_KEY) if isinstance(ckpt, Mapping) else None
        if data:
            return (
                parse_act_amax(data, module_names),
                f"{checkpoint}:{AMAX_CHECKPOINT_KEY}",
            )
    side = Path(model_dir) / AMAX_SIDECAR
    if side.is_file():
        return load_act_amax(side, module_names), str(side)
    return None, None


def hash_files(paths: Sequence[Union[str, Path]]) -> str:
    """SHA-256 over the files' bytes, in order (identifies a calibration set)."""
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def calibration_frames(
    labels_paths: Sequence[Union[str, Path]], n_frames: int
) -> Tuple[List[np.ndarray], List[Tuple[str, int]]]:
    """Up to ``n_frames`` labeled frames, evenly spaced over the files.

    Frames are taken in order from the concatenated labeled frames of all
    files (every ``len / n``-th one), so a calibration set spans every file
    given.

    Args:
        labels_paths: ``.slp`` files (embedded images or reachable videos).
        n_frames: How many frames.

    Returns:
        ``(frames, refs)``: ``(H, W, C)`` uint8 arrays and their
        ``(file, labeled-frame index)``.

    Raises:
        ValueError: No frame could be read.
    """
    import sleap_io as sio

    pool: List[Tuple[object, str, int]] = []
    for p in labels_paths:
        labels = sio.load_slp(str(p))
        pool.extend((labels, str(p), i) for i in range(len(labels)))
    if not pool or n_frames < 1:
        raise ValueError("No labeled frames to calibrate on.")
    n = min(int(n_frames), len(pool))
    picks = np.unique(np.linspace(0, len(pool) - 1, n).round().astype(int))
    frames, refs = [], []
    for j in picks:
        labels, path, i = pool[j]
        img = labels.labeled_frames[i].image
        if img is None:
            continue
        frames.append(np.asarray(img))
        refs.append((path, int(i)))
    if not frames:
        raise ValueError(f"None of the {n} picked frames has an image.")
    return frames, refs


def frame_batches(
    frames: Sequence[np.ndarray],
    preprocess: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int = 4,
    device: Union[str, torch.device] = "cpu",
) -> Iterator[torch.Tensor]:
    """Graph inputs from frames: each ``(H, W, C)`` frame through ``preprocess``.

    ``preprocess`` maps a ``(1, C, H, W)`` float tensor to the graph's input
    (e.g. :meth:`~sleap_nn.inference.layers.bbox.ExportedBBoxLayer.preprocess`'s
    tensor); frames are preprocessed one at a time (sizes may differ) and
    batched afterwards.
    """
    batch: List[torch.Tensor] = []
    for f in frames:
        a = f if f.ndim == 3 else f[..., None]
        x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()
        batch.append(preprocess(x))
        if len(batch) == batch_size:
            yield torch.cat(batch).to(device)
            batch = []
    if batch:
        yield torch.cat(batch).to(device)
