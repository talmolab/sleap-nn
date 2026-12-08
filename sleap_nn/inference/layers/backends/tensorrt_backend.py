"""``TensorRTBackend`` — runs a serialized TensorRT engine.

Like :class:`ONNXBackend` but the runtime is native TensorRT instead of
ONNX Runtime. Same protocol surface: ``does_baked_postproc=True`` because
the wrappers in ``sleap_nn/export/wrappers/`` produce engines whose
output names are ``"peaks"``, ``"peak_vals"``, etc.

CUDA-only. Constructing on a non-CUDA host raises a clear error;
``import tensorrt`` is deferred to ``__attrs_post_init__`` so importing
this module is cheap (and the import error doesn't break test
collection on CPU-only hosts).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import attrs
import torch


def _cuda_index(device: str) -> Optional[int]:
    """The CUDA device index named by ``device``.

    ``"cuda"`` and ``"auto"`` give ``None`` (the current CUDA device); ``"cuda:N"``
    gives ``N``.

    Raises:
        ValueError: Any other device (TensorRT engines run on CUDA only).
    """
    d = str(device).strip().lower()
    if d in ("cuda", "auto"):
        return None
    if d.startswith("cuda:") and d[5:].isdigit():
        return int(d[5:])
    raise ValueError(
        f"TensorRTBackend only supports CUDA ('cuda' or 'cuda:N'); got device={device!r}"
    )


def run_in_batch_chunks(
    run: Callable[[torch.Tensor], Dict[str, torch.Tensor]],
    x: torch.Tensor,
    max_batch: Optional[int],
) -> Dict[str, torch.Tensor]:
    """``run(x)``, or ``run`` on chunks of at most ``max_batch`` along axis 0.

    Outputs of the chunks are concatenated along axis 0 (every exported
    wrapper's outputs are batch-first). ``max_batch`` ``None`` or a batch within
    it runs ``x`` whole.
    """
    if max_batch is None or x.shape[0] <= max_batch:
        return run(x)
    starts = range(0, x.shape[0], max_batch)
    parts = [run(x[i : i + max_batch]) for i in starts]
    for i, part in zip(starts, parts):
        n = min(max_batch, x.shape[0] - i)
        for k, v in part.items():
            if v.ndim == 0 or v.shape[0] != n:
                raise RuntimeError(
                    f"Output '{k}' (shape {tuple(v.shape)}) is not batch-first for a "
                    f"chunk of {n}, so chunks of this engine cannot be joined. Run "
                    f"batches of at most {max_batch}, or re-export with "
                    f"--max-batch-size >= {x.shape[0]}."
                )
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}


@attrs.define(eq=False, slots=False)
class TensorRTBackend:
    """Native TensorRT engine backend conforming to :class:`ModelBackend`.

    Args:
        engine_path: Path to a serialized TRT engine file (``.trt``).
        device: ``"cuda"`` or ``"auto"`` (the current CUDA device), or ``"cuda:N"``.
            The engine is loaded and run on that device; other values raise.
        wait: Wait for the engine to finish before every call returns. Off by
            default: the call returns while the GPU is still computing, like any
            PyTorch operation on CUDA. Same outputs either way. Turn it on to
            time calls, or to see a GPU error at the call that caused it.

    Notes:
        The engine runs on PyTorch's current CUDA stream, in order with the PyTorch
        operations before and after it, so using or reading the outputs (``.cpu()``,
        ``.item()``) needs no care. As with any CUDA tensor, only code that moves on
        to another ``torch.cuda.Stream`` has to wait for this one first.

        Constructing this backend imports ``tensorrt`` lazily. On a host
        without CUDA / ``tensorrt`` installed, the constructor raises with
        a clear pointer at the right install extra (``[tensorrt]``).
    """

    engine_path: str
    device: str = "cuda"
    wait: bool = False

    _engine: object = attrs.field(default=None, init=False, repr=False)
    _context: object = attrs.field(default=None, init=False, repr=False)
    _input_names: list[str] = attrs.field(factory=list, init=False, repr=False)
    _output_names: list[str] = attrs.field(factory=list, init=False, repr=False)
    _trt: object = attrs.field(default=None, init=False, repr=False)
    # Largest batch the engine's optimization profile admits (``None``: unknown).
    _max_batch: Optional[int] = attrs.field(default=None, init=False, repr=False)
    # Expected input channel count of the engine's input tensor (``None``: dynamic/unknown).
    _input_channels: Optional[int] = attrs.field(default=None, init=False, repr=False)
    # The CUDA device the engine was loaded on (and runs on).
    _cuda_device: Optional[torch.device] = attrs.field(
        default=None, init=False, repr=False
    )
    # The stream of the last run, which may still be going on.
    _last_stream: Optional[torch.cuda.Stream] = attrs.field(
        default=None, init=False, repr=False
    )

    def __attrs_post_init__(self) -> None:
        """Load the TRT engine + create an execution context."""
        index = _cuda_index(self.device)
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise ImportError(
                "tensorrt is required for TensorRTBackend. Install with "
                "`pip install sleap-nn[tensorrt]` (Linux/Windows only)."
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TensorRTBackend requires a CUDA device; none is available."
            )
        if index is None:
            index = torch.cuda.current_device()
        elif index >= torch.cuda.device_count():
            raise ValueError(
                f"TensorRTBackend: device={self.device!r}, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are visible."
            )
        self._cuda_device = torch.device("cuda", index)
        with torch.cuda.device(self._cuda_device):
            self._load_engine(trt)

    def _load_engine(self, trt) -> None:
        """Deserialize the engine and create its context on the current device."""
        self._trt = trt
        engine_path = Path(self.engine_path)
        if not engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self._engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(_load_failure_message(engine_path, trt.__version__))

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(
                f"Could not create a TensorRT execution context for {engine_path}. "
                "The likely cause is not enough free GPU memory: an engine reserves "
                "memory for its optimization profile's maximum shape (sleap-nn export "
                "--max-batch-size). Free GPU memory, or re-export with a smaller "
                "--max-batch-size."
            )
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
            else:
                self._output_names.append(name)
        try:
            max_shape = self._engine.get_tensor_profile_shape(self._input_names[0], 0)[
                2
            ]
            self._max_batch = int(max_shape[0]) if int(max_shape[0]) > 0 else None
        except Exception:  # noqa: BLE001 -- static engines / older TensorRT: unknown
            self._max_batch = None
        try:
            in_shape = self._engine.get_tensor_shape(self._input_names[0])
            ch = int(in_shape[1]) if len(in_shape) >= 4 else -1
            self._input_channels = ch if ch > 0 else None
        except Exception:  # noqa: BLE001 -- dynamic/unknown input shape
            self._input_channels = None

    # ──────────────────────────────────────────────────────────────────
    # ModelBackend protocol surface
    # ──────────────────────────────────────────────────────────────────

    @property
    def input_channels(self) -> Optional[int]:
        """Expected channel count of the TRT engine's input, or ``None`` if dynamic."""
        return self._input_channels

    @property
    def input_names(self) -> list[str]:
        """Ordered input tensor names of the TRT engine."""
        return list(self._input_names)

    @property
    def does_baked_postproc(self) -> bool:
        """TRT engines exported from our wrappers bake peak finding."""
        return True

    def __call__(
        self,
        x: torch.Tensor,
        extra_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute the TRT engine on ``x`` (must be on CUDA already).

        A batch larger than the engine's optimization profile admits
        (``sleap-nn export --max-batch-size``) runs in chunks of that size and
        the outputs are concatenated along the batch axis (larger batches used to
        fail in ``set_input_shape``).

        Args:
            x: ``(B, C, H, W)`` input tensor on CUDA. Auto-cast to the
                engine's expected dtype (``uint8`` for most exported
                wrappers).
            extra_inputs: Optional mapping of secondary input names (e.g.
                ``"prompt_maps"``) to tensors for multi-input engines. Any
                omitted secondary input defaults to zeros with ``x``'s batch and
                the input's own static height and width (a token-grid prompt),
                else ``x``'s.

        Returns:
            Dict mapping engine output names to torch tensors on CUDA.
        """
        if not extra_inputs:
            return run_in_batch_chunks(self._run, x, self._max_batch)
        max_batch = self._max_batch
        if max_batch is None or x.shape[0] <= max_batch:
            return self._run(x, extra_inputs=extra_inputs)
        starts = range(0, x.shape[0], max_batch)
        parts = [
            self._run(
                x[i : i + max_batch],
                extra_inputs={k: v[i : i + max_batch] for k, v in extra_inputs.items()},
            )
            for i in starts
        ]
        for i, part in zip(starts, parts):
            n = min(max_batch, x.shape[0] - i)
            for k, v in part.items():
                if v.ndim == 0 or v.shape[0] != n:
                    raise RuntimeError(
                        f"Output '{k}' (shape {tuple(v.shape)}) is not batch-first for a "
                        f"chunk of {n}, so chunks of this engine cannot be joined. Run "
                        f"batches of at most {max_batch}, or re-export with "
                        f"--max-batch-size >= {x.shape[0]}."
                    )
        return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

    def _run(
        self,
        x: torch.Tensor,
        extra_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """One engine execution on a batch the profile admits."""
        with torch.cuda.device(self._cuda_device):
            return self._run_on_device(x, extra_inputs=extra_inputs)

    def _run_on_device(
        self,
        x: torch.Tensor,
        extra_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """:meth:`_run` with the engine's device current."""
        trt = self._trt
        input_name = self._input_names[0]
        expected = self._engine.get_tensor_dtype(input_name)

        # Host memory is copied before going on: the caller may reuse it right after
        # the call, and nothing else waits for the copy.
        x = x.to(self._cuda_device, non_blocking=x.is_cuda)
        if expected == trt.DataType.UINT8:
            if x.dtype != torch.uint8:
                x = x.to(torch.uint8)
        elif x.dtype == torch.uint8:
            x = x.to(torch.float32)
        x = x.contiguous()

        if not self._context.set_input_shape(input_name, tuple(x.shape)):
            try:
                lo, _, hi = self._engine.get_tensor_profile_shape(input_name, 0)
                bounds = f" (profile min {tuple(lo)}, max {tuple(hi)})"
            except Exception:  # noqa: BLE001 -- static engines / older TensorRT
                bounds = ""
            raise ValueError(
                f"Input shape {tuple(x.shape)} is outside the TensorRT engine's "
                f"optimization profile{bounds} for '{input_name}' "
                f"({self.engine_path}). Re-export at the size the frames or crops "
                "have here, with a --max-batch-size that covers the batch."
            )

        # Keep device tensors alive until the engine's run is queued.
        kept_inputs: list[torch.Tensor] = [x]
        bindings: Dict[str, int] = {input_name: x.data_ptr()}
        for extra_name in self._input_names[1:]:
            extra_dtype = self._trt_dtype_to_torch(
                self._engine.get_tensor_dtype(extra_name)
            )
            if extra_inputs is not None and extra_name in extra_inputs:
                t = extra_inputs[extra_name]
                t = t.to(
                    device=self._cuda_device, dtype=extra_dtype, non_blocking=t.is_cuda
                )
            else:
                e_shape = tuple(self._engine.get_tensor_shape(extra_name))
                e_ch = (
                    int(e_shape[1]) if len(e_shape) >= 4 and int(e_shape[1]) > 0 else 1
                )
                # The input's own static height / width (a token-grid prompt),
                # else the primary input's.
                e_hw = (
                    tuple(int(d) for d in e_shape[2:4])
                    if len(e_shape) >= 4 and min(int(d) for d in e_shape[2:4]) > 0
                    else tuple(x.shape[2:])
                )
                t = torch.zeros(
                    (x.shape[0], e_ch, *e_hw),
                    dtype=extra_dtype,
                    device=self._cuda_device,
                )
            t = t.contiguous()
            if not self._context.set_input_shape(extra_name, tuple(t.shape)):
                try:
                    lo, _, hi = self._engine.get_tensor_profile_shape(extra_name, 0)
                    bounds = f" (profile min {tuple(lo)}, max {tuple(hi)})"
                except Exception:  # noqa: BLE001
                    bounds = ""
                raise ValueError(
                    f"Input shape {tuple(t.shape)} is outside the TensorRT engine's "
                    f"optimization profile{bounds} for '{extra_name}' "
                    f"({self.engine_path})."
                )
            kept_inputs.append(t)
            bindings[extra_name] = t.data_ptr()

        outputs: Dict[str, torch.Tensor] = {}
        for name in self._output_names:
            shape = tuple(self._context.get_tensor_shape(name))
            dtype = self._trt_dtype_to_torch(self._engine.get_tensor_dtype(name))
            outputs[name] = torch.empty(shape, dtype=dtype, device=self._cuda_device)
            bindings[name] = outputs[name].data_ptr()
        for name, ptr in bindings.items():
            self._context.set_tensor_address(name, ptr)

        # The engine runs on PyTorch's current stream, so the GPU takes it in order:
        # after the operations that make the inputs, before any that use the outputs.
        stream = torch.cuda.current_stream()
        if self._last_stream is not None and self._last_stream != stream:
            # One context must not run on two streams at once.
            stream.wait_stream(self._last_stream)
        if not self._context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        self._last_stream = stream
        if self.wait:
            stream.synchronize()
        else:
            # An input made on another stream must not have its memory reused there
            # before this run has read it.
            for t in kept_inputs:
                t.record_stream(stream)
        return outputs

    def __del__(self) -> None:
        """Let a run still going on finish before its engine is freed."""
        stream = self.__dict__.get("_last_stream")
        if stream is not None and not sys.is_finalizing():
            stream.synchronize()

    def warmup(self, input_shape: Tuple[int, ...]) -> None:
        """Run a single dummy forward to prime the engine + GPU caches."""
        trt = self._trt
        input_name = self._input_names[0]
        expected = self._engine.get_tensor_dtype(input_name)
        dtype = torch.uint8 if expected == trt.DataType.UINT8 else torch.float32
        dummy = torch.zeros(input_shape, dtype=dtype, device=self._cuda_device)
        self(dummy)

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    def _trt_dtype_to_torch(self, trt_dtype) -> torch.dtype:
        """Map a TRT dtype to its torch counterpart (defaults to float32)."""
        trt = self._trt
        mapping = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT8: torch.int8,
            trt.DataType.UINT8: torch.uint8,
            trt.DataType.BOOL: torch.bool,
        }
        return mapping.get(trt_dtype, torch.float32)

    @classmethod
    def from_export_dir(cls, export_dir: Union[str, Path]) -> "TensorRTBackend":
        """Load a TRT backend from an export directory containing ``*.trt``."""
        export_dir = Path(export_dir)
        candidates = sorted(export_dir.glob("*.trt"))
        if not candidates:
            raise FileNotFoundError(f"No .trt file found in {export_dir}")
        return cls(engine_path=str(candidates[0]))


def _load_failure_message(engine_path: Path, trt_version: str) -> str:
    """Explain why TensorRT could not deserialize an engine file.

    An engine runs only on the TensorRT version (and GPU) that built it. The engine's
    ``model.trt.metadata.json`` names that version when sleap-nn wrote it.
    """
    import json

    built_with = None
    meta = engine_path.with_name(engine_path.name + ".metadata.json")
    if meta.exists():
        try:
            built_with = json.loads(meta.read_text()).get("tensorrt_version")
        except (OSError, ValueError):
            built_with = None
    rebuild = (
        "Export it again in this environment (`sleap-nn export <model> ... --format "
        "tensorrt`), or run the directory's model.onnx with `--runtime onnx`."
    )
    if built_with and str(built_with) != str(trt_version):
        return (
            f"Failed to load TensorRT engine {engine_path}: it was built with TensorRT "
            f"{built_with}, and this is TensorRT {trt_version}; an engine runs only on "
            f"the TensorRT version that built it. {rebuild}"
        )
    return (
        f"Failed to load TensorRT engine {engine_path} with TensorRT {trt_version}"
        + (
            f" (built with the same version, {built_with})."
            if built_with
            else " (its metadata does not name the building version)."
        )
        + " Possible causes: not enough free GPU memory to load it; a GPU model other "
        "than the one it was built on (engines are tied to the GPU architecture); a "
        "truncated or corrupted file"
        + ("" if built_with else "; another TensorRT version")
        + f". {rebuild}"
    )
