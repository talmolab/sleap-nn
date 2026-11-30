"""An exported network standing in for a checkpoint in the checkpoint pipeline.

A *network-only* export (``sleap-nn export --network-only``; every box detector
export is one) holds the network and nothing else: preprocessed image in, raw head
outputs out. :class:`ExportedNetwork` runs such a graph on ONNX Runtime or TensorRT
behind the same ``forward`` contract as the model's ``LightningModule``, so
``sleap-nn predict`` can load an export directory wherever it loads a checkpoint
directory (``-m det_export -m pose_export --part_model tail_export``) and keep every
host-side step its own: size matching and letterboxing, box decoding, fixed or
box-scaled crops, peak finding and refinement, node renaming, the part stage. Those
steps are the checkpoint path's code, so exported and checkpoint predictions differ
only by the runtime's numerics.

The runtime is chosen per load (:data:`EXPORT_RUNTIME`, set by
``load_model_assets(export_runtime=...)``): ``"auto"`` prefers ``model.trt`` when the
directory has one and the device is a CUDA one, else ``model.onnx``.
"""

from __future__ import annotations

import contextvars
import json
from pathlib import Path
from typing import Dict, Optional, Union

import torch
from torch import nn

#: Runtime used for export directories met while loading model assets.
EXPORT_RUNTIME: contextvars.ContextVar[str] = contextvars.ContextVar(
    "sleap_nn_export_runtime", default="auto"
)

#: Model types whose exports are network-only by construction.
_NETWORK_ONLY_TYPES = ("bbox_centernet", "bbox_ssd", "bbox_detr")


def is_network_export(path: Union[str, Path]) -> bool:
    """True if ``path`` is an export directory holding a network-only graph.

    That is a directory with ``export_metadata.json`` and ``model.onnx`` or
    ``model.trt`` whose metadata says ``network_only`` (``--network-only``) or whose
    model type is a box detector (detectors always export their network only). A
    directory that also holds ``best.ckpt`` or ``model.safetensors`` (an export
    written next to its checkpoint) is a checkpoint directory: the checkpoint
    wins, as it did before exports could stand in for checkpoints.
    """
    from sleap_nn.checkpoints import has_weights_file

    if has_weights_file(path):
        return False
    return _holds_network_export(path)


def _holds_network_export(path: Union[str, Path]) -> bool:
    """Whether ``path`` holds a network-only graph, whatever else it holds.

    :func:`is_network_export` without the ``best.ckpt`` rule: what a directory's
    export is, not how the loader treats the directory.
    """
    p = Path(path)
    meta = p / "export_metadata.json"
    if not (p.is_dir() and meta.exists()):
        return False
    if not ((p / "model.onnx").exists() or (p / "model.trt").exists()):
        return False
    data = json.loads(meta.read_text())
    return bool(data.get("network_only")) or data.get("model_type") in (
        _NETWORK_ONLY_TYPES
    )


def _check_config_hash(export_dir: Path, meta: dict) -> None:
    """Warn when the training config next to an export is not the exported one.

    The pipeline around an exported network (crop size, scale, skeleton, decoder)
    is rebuilt from ``training_config.yaml``; an edited or swapped file would
    silently change it. ``export_metadata.json`` records the copy's sha256.
    """
    import hashlib

    from loguru import logger

    want = meta.get("training_config_hash")
    cfg = export_dir / "training_config.yaml"
    if not want or not cfg.exists():
        return
    got = hashlib.sha256(cfg.read_bytes()).hexdigest()
    if got != want:
        logger.warning(
            f"{cfg} differs from the config exported with this graph "
            "(training_config_hash in export_metadata.json): the crop size, scale, "
            "skeleton and decoder are rebuilt from it. Re-export, or restore the file."
        )


class ExportedNetwork(nn.Module):
    """A network-only export behind a ``LightningModule``-style ``forward``.

    ``forward`` takes what the checkpoint pipeline hands a ``LightningModule``
    (``(B, 1, C, H, W)`` or ``(B, C, H, W)`` frames or crops, preprocessed, values in
    ``[0, 255]``) and returns what that module's ``forward`` returns: the confidence
    maps tensor for a centered-instance model, the decoder-ready head dict for a box
    detector.

    Args:
        export_dir: The export directory.
        runtime: ``"auto"``, ``"onnx"`` or ``"tensorrt"``.
        device: Device the outputs are returned on (and the TensorRT engine's).
    """

    def __init__(
        self, export_dir: Union[str, Path], runtime: str = "auto", device: str = "cpu"
    ):
        """Load the graph."""
        super().__init__()
        from sleap_nn.inference.predictor import (
            _build_export_backend,
            _resolve_export_runtime,
        )

        self.export_dir = Path(export_dir)
        meta = json.loads((self.export_dir / "export_metadata.json").read_text())
        self.model_type = meta["model_type"]
        self.head_names = meta.get("output_names") or None
        # A uint8 graph gets the rounded image (as `ExportedBBoxLayer` sends it);
        # a float32 graph (`--input-dtype float32`) the image as it is.
        self.input_dtype = meta.get("input_dtype", "uint8")
        # The graph's channels are fixed at export; `Model.forward` coerces 1 <-> 3
        # channels inside the checkpoint's forward, so the same happens here.
        self.input_channels = int(meta.get("input_channels") or 0)
        # Inputs larger than the graph's batch limit (a TensorRT profile's max)
        # run in chunks; ONNX graphs take any batch.
        self.max_batch = int(meta.get("max_batch_size") or 1)
        self.runtime, path = _resolve_export_runtime(self.export_dir, runtime, device)
        if self.runtime == "tensorrt" and str(device) == "auto":
            # "auto" picks CUDA when there is one; else the same error as for "cpu".
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.runtime == "tensorrt" and not str(device).startswith("cuda"):
            fix = (
                "use the ONNX runtime (--runtime onnx)."
                if (self.export_dir / "model.onnx").exists()
                else "this directory has no model.onnx: run on a CUDA device, or "
                "export the ONNX graph too (`sleap-nn export --format both`)."
            )
            raise ValueError(
                f"{self.export_dir}: a TensorRT engine runs on CUDA only (device "
                f"{device!r}); {fix}"
            )
        _check_config_hash(self.export_dir, meta)
        self.backend = _build_export_backend(self.runtime, path, device)
        backend_inputs = list(
            getattr(self.backend, "input_names", None)
            or getattr(self.backend, "_input_names", None)
            or []
        )
        self._prompt_input_name: Optional[str] = (
            backend_inputs[1] if len(backend_inputs) >= 2 else None
        )
        meta_pc = meta.get("prompt_channels")
        meta_ps = meta.get("prompt_sigma")
        meta_pvp = meta.get("prompt_vis_power")
        if self._prompt_input_name is not None:
            if meta_pc is not None:
                self.prompt_channels = int(meta_pc or 0)
            else:
                self.prompt_channels = self._read_prompt_channels_from_config()
            self.prompt_sigma = float(
                meta_ps
                if meta_ps is not None
                else self._read_prompt_config_float("prompt_sigma", 16.0)
            )
            self.prompt_vis_power = float(
                meta_pvp
                if meta_pvp is not None
                else self._read_prompt_vis_power_from_config()
            )
        else:
            self.prompt_channels = 0
            self.prompt_sigma = 16.0
            self.prompt_vis_power = 1.0
        if self.runtime == "tensorrt":
            # The engine's own device ("cuda" / "auto": the current one).
            self.out_device = self.backend._cuda_device
        else:
            # ONNX Runtime outputs come back on the CPU; "auto" keeps them there.
            self.out_device = torch.device(
                "cpu" if str(device) == "auto" else str(device)
            )

    def _load_export_training_config(self):
        """The export's ``training_config.yaml``, loaded without interpolation.

        Exported bundles are shared, so the copy is untrusted: it is read with
        :func:`~sleap_nn.config.utils.load_saved_config`, which raises
        ``ValueError`` on any ``${...}`` (e.g. ``${oc.env:...}``) instead of letting
        ``OmegaConf.select`` evaluate it, as the checkpoint loader does for the same
        file.
        """
        cfg_path = self.export_dir / "training_config.yaml"
        if not cfg_path.exists():
            return None
        from sleap_nn.config.utils import load_saved_config

        return load_saved_config(cfg_path)

    def _read_prompt_channels_from_config(self) -> int:
        cfg = self._load_export_training_config()
        if cfg is not None:
            from omegaconf import OmegaConf

            pc = OmegaConf.select(
                cfg,
                "model_config.backbone_config.pretrained.prompt_channels",
                default=0,
            )
            if pc:
                return int(pc)
        specs = getattr(self.backend, "_input_specs", None)
        if specs and len(specs) >= 2 and specs[1][2]:
            return int(specs[1][2])
        return 0

    def _read_prompt_config_float(self, key: str, default: float) -> float:
        cfg = self._load_export_training_config()
        if cfg is not None:
            from omegaconf import OmegaConf

            val = OmegaConf.select(
                cfg, f"model_config.backbone_config.pretrained.{key}", default=None
            )
            if val is not None:
                return float(val)
        return float(default)

    def _read_prompt_vis_power_from_config(self) -> float:
        cfg = self._load_export_training_config()
        if cfg is not None:
            from omegaconf import OmegaConf

            bb_vp = OmegaConf.select(
                cfg,
                "model_config.backbone_config.pretrained.prompt_vis_power",
                default=None,
            )
            pre_vp = OmegaConf.select(
                cfg, "data_config.preprocessing.prompt_vis_power", default=None
            )
            if bb_vp is not None and float(bb_vp) != 1.0:
                return float(bb_vp)
            if pre_vp is not None:
                return float(pre_vp)
        return 1.0

    def forward(
        self, img: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run the graph on a preprocessed batch (see the class docstring)."""
        if img.ndim == 5:
            img = img.squeeze(1)
        if prompt is not None and prompt.ndim == 5:
            prompt = prompt.squeeze(1)
        c = self.input_channels
        pc = self.prompt_channels
        if (
            prompt is None
            and pc > 0
            and (
                (c and img.shape[-3] == c + pc)
                or (img.shape[-3] != c and img.shape[-3] in (1 + pc, 3 + pc))
            )
        ):
            prompt = img[:, -pc:].float()
            img = img[:, :-pc]
        if c and img.shape[-3] != c:
            if img.shape[-3] == 1:
                img = img.repeat(1, c, 1, 1)
            elif img.shape[-3] == 3 and c == 1:
                import torchvision.transforms.v2.functional as F

                img = F.rgb_to_grayscale(img.float(), num_output_channels=1)
        if img.dtype == torch.uint8:
            img = img if self.input_dtype == "uint8" else img.float()
        else:
            img = img.float().clamp(0, 255)
            if self.input_dtype == "uint8":
                img = img.round().to(torch.uint8)
        n = img.shape[0]
        step = max(1, n) if self.runtime == "onnx" else max(1, self.max_batch)
        # No crops in a batch: run one dummy so the outputs keep their shapes.
        chunks = [img[i : i + step] for i in range(0, n, step)] or [
            torch.zeros((1,) + tuple(img.shape[1:]), dtype=img.dtype)
        ]
        if pc > 0 and self._prompt_input_name is not None:
            if prompt is None:
                prompt_t = torch.zeros(
                    (n, pc, img.shape[-2], img.shape[-1]), dtype=torch.float32
                )
            else:
                prompt_t = prompt.to(dtype=torch.float32)
                if prompt_t.shape[-2:] != img.shape[-2:]:
                    th, tw = img.shape[-2], img.shape[-1]
                    ph, pw = prompt_t.shape[-2], prompt_t.shape[-1]
                    if ph <= th and pw <= tw:
                        prompt_t = torch.nn.functional.pad(
                            prompt_t, (0, tw - pw, 0, th - ph)
                        )
                    else:
                        prompt_t = torch.nn.functional.interpolate(
                            prompt_t,
                            size=(th, tw),
                            mode="bilinear",
                            align_corners=False,
                        )
            p_chunks = [prompt_t[i : i + step] for i in range(0, n, step)] or [
                torch.zeros((1, pc, img.shape[-2], img.shape[-1]), dtype=torch.float32)
            ]
            parts = [
                self.backend(chunk, extra_inputs={self._prompt_input_name: p_chunk})
                for chunk, p_chunk in zip(chunks, p_chunks)
            ]
        else:
            parts = [self.backend(chunk) for chunk in chunks]
        for c, q in zip(chunks, parts):
            for k, v in q.items():
                if v.ndim == 0 or v.shape[0] != c.shape[0]:
                    raise RuntimeError(
                        f"{self.export_dir}: output '{k}' (shape {tuple(v.shape)}) is "
                        f"not batch-first for a batch of {c.shape[0]}; this export "
                        "cannot run in the checkpoint pipeline."
                    )
        out = {
            k: torch.cat([q[k].to(self.out_device).float() for q in parts])[:n]
            for k in parts[0]
        }
        if self.model_type == "centered_instance":
            name = (self.head_names or ["CenteredInstanceConfmapsHead"])[0]
            if "ProbPoseHead" in out:
                # The layer decodes the confidence maps and reads ProbPose.
                return {
                    "CenteredInstanceConfmapsHead": out[name],
                    **{k: v for k, v in out.items() if k.startswith("ProbPose")},
                }
            return out[name]
        return out
