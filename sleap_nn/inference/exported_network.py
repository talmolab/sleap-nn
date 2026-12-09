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
from typing import Dict, Optional, Tuple, Union

import torch
from torch import nn

#: Runtime used for export directories met while loading model assets.
EXPORT_RUNTIME: contextvars.ContextVar[str] = contextvars.ContextVar(
    "sleap_nn_export_runtime", default="auto"
)

#: When True, export directories load their exported graph even if weights sit beside it.
FORCE_EXPORT_NETWORK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "sleap_nn_force_export_network", default=False
)

#: Model types whose exports are network-only by construction.
_NETWORK_ONLY_TYPES = ("bbox_centernet", "bbox_ssd", "bbox_detr")

#: Auxiliary head keys preserved alongside CenteredInstanceConfmapsHead in network-only exports.
_AUX_HEAD_KEYS = ("ProbPoseHead", "ProbPoseEOKS", "ImCorrCoords", "ChiralityHead")

#: Outputs with one channel per node on dim 1, which a node selection
#: (:meth:`ExportedNetwork.select_nodes`) keeps the selected channels of. The
#: expected-OKS and chirality outputs are per crop, not per node.
PER_NODE_OUTPUT_KEYS = (
    "CenteredInstanceConfmapsHead",
    "SingleInstanceConfmapsHead",
    "ProbPoseHead",
    "ImCorrCoords",
    "peaks_px",
    "peak_vals",
    "imcorr_xy",
    "probpose",
    "confmaps",
)


def is_network_export(path: Union[str, Path]) -> bool:
    """True if ``path`` is an export directory holding a pipeline-compatible graph.

    That is a directory with ``export_metadata.json`` and ``model.onnx`` or
    ``model.trt`` whose metadata says ``network_only`` (``--network-only``),
    holds a refined-peaks graph (``peak_graph``), or whose model type is a box
    detector (detectors always export their network only). A directory that also
    holds ``best.ckpt`` or ``model.safetensors`` (an export written next to its
    checkpoint) is treated as a checkpoint directory unless
    :data:`FORCE_EXPORT_NETWORK` is set (used by ``Predictor.from_export_dir``).
    """
    from sleap_nn.checkpoints import has_weights_file

    if not FORCE_EXPORT_NETWORK.get() and has_weights_file(path):
        return False
    return _holds_network_export(path)


def _holds_network_export(path: Union[str, Path]) -> bool:
    """Whether ``path`` holds a pipeline-compatible exported graph, whatever else it holds.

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
    return (
        bool(data.get("network_only"))
        or data.get("peak_graph") is not None
        or data.get("model_type") in (_NETWORK_ONLY_TYPES)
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
        self,
        export_dir: Union[str, Path],
        runtime: str = "auto",
        device: str = "cpu",
        backend: Optional[object] = None,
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
        self.peak_graph = meta.get("peak_graph")
        self.is_refined_peaks = self.peak_graph is not None
        n_nodes_val = meta.get("n_nodes")
        self.n_nodes = int(n_nodes_val) if n_nodes_val else None
        # The graph's own node channel count; `n_nodes` follows a node selection.
        self.graph_n_nodes = self.n_nodes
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
        self.backend = (
            backend
            if backend is not None
            else _build_export_backend(self.runtime, path, device)
        )
        if self.runtime == "tensorrt":
            backend_max = getattr(self.backend, "_max_batch", None)
            if backend_max:
                self.max_batch = int(backend_max)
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

        # Where the graph takes its prompt (exports before these fields: "image").
        self.prompt_space = str(meta.get("prompt_space") or "image")
        raw_prompt_hw = meta.get("prompt_hw")
        self.prompt_hw = (
            (int(raw_prompt_hw[0]), int(raw_prompt_hw[1])) if raw_prompt_hw else None
        )
        self.prompt_stride = int(meta.get("prompt_stride") or 1)
        if self.prompt_space == "token" and self.prompt_hw is None:
            raise ValueError(
                f"{self.export_dir}: export_metadata.json has prompt_space 'token' "
                "but no prompt_hw; re-export the model."
            )

        raw_sym_pairs = meta.get("prompt_symmetrize_pairs")
        self.prompt_symmetrize_pairs = (
            [(int(pair[0]), int(pair[1])) for pair in raw_sym_pairs]
            if raw_sym_pairs is not None
            else None
        )
        raw_zero_fb = meta.get("oriented_crop_zero_target_prompt_on_fallback")
        self.oriented_crop_zero_target_prompt_on_fallback = (
            bool(raw_zero_fb) if raw_zero_fb is not None else None
        )

        raw_flip_idx = meta.get("chirality_flip_idx")
        self.chirality_flip_idx = (
            [int(i) for i in raw_flip_idx] if raw_flip_idx is not None else None
        )
        pg_vf = (
            self.peak_graph.get("chirality_view_factored")
            if isinstance(self.peak_graph, dict)
            else None
        )
        if pg_vf is not None:
            self.chirality_view_factored = bool(pg_vf)
        else:
            self.chirality_view_factored = self._read_chirality_view_factored()
        if self.chirality_view_factored and self.chirality_flip_idx is None:
            self.chirality_flip_idx = self._read_chirality_flip_idx_from_config()

        # A plain attribute, not a buffer: the outputs stay on ``out_device``.
        self._flip_idx_t: Optional[torch.Tensor] = None
        # Node selection (`select_nodes`): None keeps every channel.
        self.node_idx: Optional[list[int]] = None
        self._node_idx_t: Optional[torch.Tensor] = None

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

    def _read_chirality_view_factored(self) -> bool:
        if self.model_type != "centered_instance":
            return False
        cfg = self._load_export_training_config()
        if cfg is None:
            return False
        from omegaconf import OmegaConf

        return bool(
            OmegaConf.select(
                cfg,
                "model_config.head_configs.centered_instance.confmaps.chirality_view_factored",
                default=False,
            )
        )

    def _read_chirality_flip_idx_from_config(self) -> Optional[list[int]]:
        if self.model_type != "centered_instance":
            return None
        cfg = self._load_export_training_config()
        if cfg is None:
            return None
        from omegaconf import OmegaConf

        from sleap_nn.architectures.model import Model

        part_names = OmegaConf.select(
            cfg,
            "model_config.head_configs.centered_instance.confmaps.part_names",
            default=None,
        )
        pairs = OmegaConf.select(
            cfg,
            "model_config.head_configs.centered_instance.confmaps.chirality_bilateral_pairs",
            default=None,
        )
        if not part_names or not pairs:
            return None
        return Model._build_chirality_flip_idx(list(part_names), pairs)

    def _chirality_flip_idx_tensor(self) -> torch.Tensor:
        """``chirality_flip_idx`` on the outputs' device, moved there once and kept.

        Moving it for every batch would wait for all queued GPU work each time.
        """
        if self._flip_idx_t is None:
            self._flip_idx_t = torch.as_tensor(
                self.chirality_flip_idx, dtype=torch.long, device=self.out_device
            )
        return self._flip_idx_t

    def select_nodes(self, idx) -> None:
        """Keep only the ``idx`` node channels of the outputs (in that order).

        The graph cannot be sliced: it still computes every channel. The selection
        is applied to every per-node output (:data:`PER_NODE_OUTPUT_KEYS`) after
        the host-side view-factored left/right swap, which therefore still sees
        both members of every pair, and before any host-side peak finding, which
        then only runs on the kept channels. The kept values are the unfiltered
        outputs' values, bit for bit.

        Args:
            idx: Channel indices into the graph's node outputs.

        Raises:
            ValueError: If ``idx`` is empty, repeats a channel, or is out of range
                for the graph's node count.
        """
        idx = [int(i) for i in idx]
        if not idx:
            raise ValueError("The node selection keeps no channel.")
        if len(set(idx)) != len(idx):
            raise ValueError(f"The node selection repeats channels: {idx}.")
        n = self.graph_n_nodes
        if n is not None and not all(0 <= i < n for i in idx):
            raise ValueError(
                f"Node channel indices {idx} are out of range for the graph's {n} "
                "node channels."
            )
        self.node_idx = idx
        self._node_idx_t = None
        # What `n_nodes` means to the layers around the network: the channels of
        # its outputs.
        self.n_nodes = len(idx)

    def _select_node_outputs(self, out):
        """``out`` with only the selected node channels of its per-node outputs."""
        if self.node_idx is None:
            return out
        if self._node_idx_t is None:
            self._node_idx_t = torch.as_tensor(
                self.node_idx, dtype=torch.long, device=self.out_device
            )
        idx_t = self._node_idx_t

        def pick(t: torch.Tensor) -> torch.Tensor:
            if t.device != idx_t.device:
                return t.index_select(1, idx_t.to(t.device))
            return t.index_select(1, idx_t)

        if isinstance(out, torch.Tensor):
            return pick(out)
        return {
            k: (
                pick(v)
                if k in PER_NODE_OUTPUT_KEYS
                and isinstance(v, torch.Tensor)
                and v.ndim >= 2
                else v
            )
            for k, v in out.items()
        }

    def _prompt_grid(self, image_hw) -> Tuple[int, int]:
        """Height and width of the graph's prompt input for images of ``image_hw``.

        The image's own size, except for a token-space graph: its token grid
        (``prompt_hw`` in the metadata).
        """
        if self.prompt_space == "token":
            return self.prompt_hw
        return int(image_hw[0]), int(image_hw[1])

    def _fit_prompt(self, prompt: torch.Tensor, prompt_hw) -> torch.Tensor:
        """A prompt drawn at crop resolution, brought to the graph's prompt input.

        As the checkpoint pipeline packs it: zero-padded (smaller) or bilinearly
        resized (larger) to the network input's size; for a token-space graph that
        size is ``prompt_hw`` times the token stride, and the prompt is then
        average-pooled by the stride, as the model's ``TokenSpacePromptAdapter``
        pools it. A prompt already of ``prompt_hw`` passes as it is.
        """
        if tuple(prompt.shape[-2:]) == tuple(prompt_hw):
            return prompt
        s = self.prompt_stride if self.prompt_space == "token" else 1
        th, tw = prompt_hw[0] * s, prompt_hw[1] * s
        ph, pw = prompt.shape[-2], prompt.shape[-1]
        if (ph, pw) != (th, tw):
            if ph <= th and pw <= tw:
                prompt = torch.nn.functional.pad(prompt, (0, tw - pw, 0, th - ph))
            else:
                prompt = torch.nn.functional.interpolate(
                    prompt, size=(th, tw), mode="bilinear", align_corners=False
                )
        if s > 1:
            prompt = torch.nn.functional.avg_pool2d(prompt, kernel_size=s, stride=s)
        return prompt

    def forward(
        self, img: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run the graph on a preprocessed batch (see the class docstring).

        With a node selection (:meth:`select_nodes`), the per-node outputs keep
        only the selected channels.
        """
        return self._select_node_outputs(self._forward_full(img, prompt))

    def _forward_full(
        self, img: torch.Tensor, prompt: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """The graph's outputs for every node channel (after the left/right swap)."""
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
            torch.zeros((1,) + tuple(img.shape[1:]), dtype=img.dtype, device=img.device)
        ]
        if pc > 0 and self._prompt_input_name is not None:
            prompt_hw = self._prompt_grid(img.shape[-2:])
            if prompt is None:
                prompt_t = torch.zeros(
                    (n, pc, *prompt_hw), dtype=torch.float32, device=img.device
                )
            else:
                prompt_t = self._fit_prompt(prompt.to(dtype=torch.float32), prompt_hw)
            p_chunks = [prompt_t[i : i + step] for i in range(0, n, step)] or [
                torch.zeros((1, pc, *prompt_hw), dtype=torch.float32, device=img.device)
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
            if self.is_refined_peaks:
                if (
                    self.chirality_view_factored
                    and self.chirality_flip_idx is not None
                    and n > 0
                ):
                    from sleap_nn.architectures.model import _CHIRALITY_PRIOR_LOCAL
                    from sleap_nn.architectures.probpose import (
                        apply_view_factored_chirality_swap,
                    )

                    effective_prior = getattr(_CHIRALITY_PRIOR_LOCAL, "prior", None)
                    out = apply_view_factored_chirality_swap(
                        out,
                        self._chirality_flip_idx_tensor(),
                        chirality_prior=effective_prior,
                        chirality_probs=out.get("chirality"),
                        keys=(
                            "peaks_px",
                            "imcorr_xy",
                            "peak_vals",
                            "probpose",
                            "confmaps",
                        ),
                    )
                return out
            name = (self.head_names or ["CenteredInstanceConfmapsHead"])[0]
            if any(k in out for k in _AUX_HEAD_KEYS):
                res = {"CenteredInstanceConfmapsHead": out[name]}
                for k in _AUX_HEAD_KEYS:
                    if k in out:
                        res[k] = out[k]
                if (
                    self.chirality_view_factored
                    and self.chirality_flip_idx is not None
                    and n > 0
                ):
                    from sleap_nn.architectures.model import _CHIRALITY_PRIOR_LOCAL
                    from sleap_nn.architectures.probpose import (
                        apply_view_factored_chirality_swap,
                    )

                    effective_prior = getattr(_CHIRALITY_PRIOR_LOCAL, "prior", None)
                    res = apply_view_factored_chirality_swap(
                        res,
                        self._chirality_flip_idx_tensor(),
                        chirality_prior=effective_prior,
                    )
                return res
            return out[name]
        return out
