"""``Provider`` protocol + concrete data sources for ``Predictor``.

A ``Provider`` yields batches of raw images plus per-batch metadata
(frame indices, video indices, optionally GT instances). The
``Predictor`` consumes these batches and routes them through an
``InferenceLayer``.

Three concrete implementations:

* :class:`NumpyProvider` — emits an in-memory tensor batch as a single
  iterate. Right for testing, real-time loops, or when the caller has
  already loaded frames.
* :class:`VideoProvider` — wraps a video path; yields frames in batches.
  Built on ``sleap_io.Video`` via the existing data-layer reader so we
  don't duplicate decoding.
* :class:`LabelsProvider` — wraps a ``.slp`` file; yields the labeled
  frames + their GT instances (needed for the ``use_gt_centroids`` /
  ``use_gt_peaks`` layer paths).
"""

from __future__ import annotations

import math
import os
import queue
import threading
import weakref
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterator,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import attrs
import numpy as np
import torch
from loguru import logger

if TYPE_CHECKING:
    import sleap_io as sio


# Sentinel marking end-of-stream on a prefetch queue; a plain `object()` so it
# can never collide with a real `Batch` or exception payload.
_SENTINEL = object()


# Verified MediaVideo backends mapped to the plugin that passed readability
# checks, so reusing an already-verified ``sio.Video`` across batches/passes
# does not re-seek and re-decode frame 0 on every ``VideoProvider`` creation.
_VERIFIED_MEDIA_BACKENDS: "weakref.WeakKeyDictionary[Any, Any]" = (
    weakref.WeakKeyDictionary()
)


def _check_video_readable_cached(video: "sio.Video", frames: Optional[list]) -> None:
    """Run ``check_video_readable``, skipping redundant probes on verified MediaVideos."""
    from sleap_io.io.video_reading import MediaVideo

    from sleap_nn.data.providers import check_video_readable

    backend = getattr(video, "backend", None)
    if isinstance(backend, MediaVideo):
        plugin = getattr(backend, "plugin", None)
        try:
            if _VERIFIED_MEDIA_BACKENDS.get(backend) == plugin:
                return
        except TypeError:
            pass
    check_video_readable(video, frames)
    backend = getattr(video, "backend", None)
    if isinstance(backend, MediaVideo):
        try:
            _VERIFIED_MEDIA_BACKENDS[backend] = getattr(backend, "plugin", None)
        except TypeError:
            pass


# Most private video copies a ``LabelsProvider`` prefetch thread keeps open at a time.
# Each one of a video file holds a decoder: tens of MB and a set of threads.
_MAX_OPEN_COPIES = 8


@contextmanager
def _closing_new_reader(backend: Any) -> Iterator[None]:
    """Close the reader the block opens on ``backend``, unless it had one before.

    Asking a sleap-io backend for its ``shape`` or ``fps`` can open a reader, which
    then stays open. The backend itself stays usable: it reopens on the next read.
    """
    inner = getattr(backend, "inner", backend)  # A crop reads through its `inner`.
    had_reader = getattr(inner, "_open_reader", None) is not None
    try:
        yield
    finally:
        close = getattr(inner, "close", None)
        if not had_reader and close is not None:
            close()


def _shape_and_fps(video: "sio.Video") -> tuple:
    """``(shape, fps)`` of a video with a ``backend``, leaving no new reader open.

    Taken from what the backend has already read or the labels file recorded. Only
    what neither has is read from the video, which decodes a frame.
    """
    backend, meta = video.backend, video.backend_metadata
    shape = getattr(backend, "_cached_shape", None)
    if shape is None:
        shape = meta.get("shape")
        grayscale = getattr(backend, "grayscale", None)
        if shape is not None and grayscale is not None:
            if (shape[-1] == 1) != bool(grayscale):
                shape = None  # `grayscale` was changed after the shape was recorded.
    fps = getattr(backend, "_fps", None)
    if fps is None:
        fps = meta.get("fps")
    if shape is None or fps is None:
        with _closing_new_reader(backend):
            shape = getattr(backend, "shape", None) if shape is None else shape
            fps = getattr(backend, "fps", None) if fps is None else fps
    return (None if shape is None else tuple(shape)), fps


def _clone_video_for_prefetch(video: Any) -> Any:
    """Return a private closed clone of ``video`` without closing/reopening it.

    When ``video`` is a live ``sio.Video`` with a materialized ``backend``,
    record its metadata onto ``backend_metadata``, temporarily detach
    ``video.backend``, ``deepcopy(video)``, and restore ``video.backend``
    immediately. This eliminates the close + synchronous reopen cold-start
    penalty on ``MediaVideo`` while keeping ``HDF5Video`` materialized for
    save-time embedded-image detection. No reader is left open on ``video`` that
    was not open before (see :func:`_shape_and_fps`). Duck-typed stubs without
    ``backend``/``backend_metadata`` fall back to ``close()`` + ``deepcopy()``
    + ``_reopen_after_thread_local_copy()``.
    """
    backend = getattr(video, "backend", None)
    meta = getattr(video, "backend_metadata", None)
    if backend is not None and isinstance(meta, dict):
        try:
            meta["dataset"] = getattr(backend, "dataset", None)
            meta["grayscale"] = getattr(backend, "grayscale", None)
            meta["shape"], meta["fps"] = _shape_and_fps(video)
            from sleap_io.io.video_reading import CropVideoBackend

            if isinstance(backend, CropVideoBackend):
                meta["crop"] = list(backend.crop)
                meta["crop_fill"] = backend.fill
        except Exception:  # noqa: BLE001 - best-effort metadata sync
            pass
        saved_open = getattr(video, "open_backend", None)
        video.backend = None
        if saved_open is not None:
            video.open_backend = False
        try:
            clone = deepcopy(video)
        finally:
            video.backend = backend
            if saved_open is not None:
                video.open_backend = saved_open
        if saved_open is not None:
            clone.open_backend = saved_open
        return clone

    video.close()
    thread_local = deepcopy(video)
    _reopen_after_thread_local_copy(video)
    return thread_local


def _reopen_after_thread_local_copy(video: "sio.Video") -> None:
    """Re-materialize ``video.backend`` after it was closed to make a cheap copy.

    ``_thread_local_video``/``_thread_local_video_map`` close the *shared*
    video (so ``deepcopy`` clones cheap path/config state, not a live handle)
    before handing a private copy to the prefetch thread. Left closed, the
    shared video — which is what ends up in the final output ``Labels`` for
    saving — has ``backend=None``; sleap-io's embedded-image detection in
    ``write_videos`` requires an actually-materialized ``HDF5Video`` instance,
    so a closed embedded video silently falls back to re-serializing stale
    backend metadata (whose ``filename: "."`` self-reference convention is
    only valid inside its *original* file) into the new output file. Reopening
    here restores a live backend on the shared video so save-time embedded
    detection works. Best-effort: if the source is genuinely no longer
    reachable, leave it closed rather than raising out of a prefetch setup path.
    """
    try:
        video.open()
    except Exception as e:
        logger.debug(f"Could not reopen video backend after thread-local copy: {e}")


def _video_frame_indices(video: "sio.Video") -> "Union[range, list[int]]":
    """Every frame index ``video`` holds, for a request of ``frames=None``.

    ``range(len(video))`` for a plain video. A frame-mapped video (an HDF5 file
    with a ``frame_numbers`` table, see
    :func:`~sleap_nn.data.providers.video_frame_numbers`) holds its frame
    numbers instead, which can be sparse and run past ``len(video)``.
    """
    from sleap_nn.data.providers import video_frame_numbers

    numbers = video_frame_numbers(video)
    return range(len(video)) if numbers is None else numbers


def _split_held_frames(video: "sio.Video", frames) -> "tuple[list, list, str]":
    """Split ``frames`` into the ones ``video`` holds and the rest, keeping order.

    A plain video holds ``0 <= i < len(video)``; a frame-mapped one holds its
    frame numbers (see :func:`_video_frame_indices`).

    Returns:
        ``(held, missing, why)``, where ``why`` says why ``missing`` can't be
        read, for the caller's warning.
    """
    from sleap_nn.data.providers import video_frame_numbers

    numbers = video_frame_numbers(video)
    if numbers is None:
        n_frames = len(video)
        held = [i for i in frames if 0 <= i < n_frames]
        missing = [i for i in frames if not 0 <= i < n_frames]
        why = f"out of range for a video with {n_frames} frame(s)"
    else:
        number_set = set(numbers)
        held = [i for i in frames if i in number_set]
        missing = [i for i in frames if i not in number_set]
        why = (
            f"not among the frame numbers of a video holding {len(numbers)} "
            f"frame(s), numbered {numbers[0]} to {numbers[-1]}"
        )
    return held, missing, why


def _reads_into_buffers(video: "sio.Video", frames: np.ndarray) -> bool:
    """Whether ``video`` decodes frames like ``frames`` into a given buffer.

    Video files only: the other sleap-io backends would decode to memory of their own
    and copy. ``frames`` is an already read batch.
    """
    from sleap_io.io.video_reading import MediaVideo

    return (
        hasattr(video, "read_batch_into")  # sleap-io >= 0.10.0a2
        and isinstance(getattr(video, "backend", None), MediaVideo)
        and frames.dtype == np.uint8
        and frames.ndim == 4
    )


class _ProducerError:
    """Wraps an exception raised on a prefetch thread for queue delivery.

    `queue.Queue` has no notion of an error channel, so an exception raised
    while decoding on the background thread is boxed and put on the queue
    like any other item; the consumer unwraps and re-raises it. Without this,
    a mid-stream decode failure would look identical to a clean end-of-stream
    (the failure mode the legacy `VideoReader`/`LabelsReader` had).
    """

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def _pinned_array(shape: Tuple[int, ...]) -> np.ndarray:
    """An uninitialized ``uint8`` array in page-locked (pinned) host memory."""
    return torch.empty(shape, dtype=torch.uint8, pin_memory=True).numpy()


def _copies_done_event(device: Any) -> Any:
    """A CUDA event that is done once every copy queued on ``device`` so far is."""
    return torch.cuda.current_stream(device).record_event()


class _PinnedSlots:
    """The pinned host buffers one pass over a video decodes into.

    The decoder takes a slot (:meth:`take`), fills it and hands it to the consumer
    as ``Batch.images``; the consumer uploads it with a non-blocking copy and gives
    it back when it asks for the next batch (:meth:`give_back`). The decoder then
    waits for that copy to finish before it writes to the slot again: giving back
    records a CUDA event on the upload's stream, behind the copy.

    Slots are made on demand, at most ``MAX_SLOTS``: one being decoded, one in use,
    and two decoded ahead.

    Args:
        device: The CUDA device the consumer uploads to.
        wanted: Optional check of the first batch's frames: whether the consumer will
            upload batches like it. If not, no slot is made.
    """

    MAX_SLOTS = 4

    def __init__(
        self, device: Any, wanted: Optional[Callable[[np.ndarray], bool]] = None
    ) -> None:
        self.device = device
        self.wanted = wanted
        self._shape: Optional[Tuple[int, ...]] = None
        self._n_made = 0
        self._free: "queue.Queue" = queue.Queue()

    @property
    def is_open(self) -> bool:
        """Whether the slots are in use (:meth:`open` was called, no :meth:`close`)."""
        return self._shape is not None

    def open(self, shape: Tuple[int, ...]) -> None:
        """Start handing out slots of ``shape`` (batch size, H, W, C)."""
        self._shape = tuple(shape)

    def close(self) -> None:
        """Stop handing out slots."""
        self._shape = None

    def take(
        self, stop_event: Optional[threading.Event] = None
    ) -> Optional[np.ndarray]:
        """A slot that is free to write to; ``None`` if ``stop_event`` is set first.

        Raises:
            RuntimeError: If a new slot is needed and can't be allocated.
        """
        while True:
            try:
                slot, event = self._free.get_nowait()
            except queue.Empty:
                if self._n_made < self.MAX_SLOTS:
                    slot, event = _pinned_array(self._shape), None
                    self._n_made += 1
                elif stop_event is not None and stop_event.is_set():
                    return None
                else:
                    try:
                        slot, event = self._free.get(timeout=0.5)
                    except queue.Empty:
                        continue
            if event is not None:
                event.synchronize()
            return slot

    def give_back(self, slot: np.ndarray) -> None:
        """Return a slot its consumer has moved on from."""
        self._free.put((slot, _copies_done_event(self.device)))


@attrs.frozen
class Batch:
    """One per-batch payload produced by a :class:`Provider`.

    Attributes:
        images: ``(B, ...)`` raw frames (numpy or torch). Shape varies by
            provider; the layer's ``preprocess`` does the canonicalization.
        frame_indices: Optional ``(B,)`` int64 frame indices into the
            source video / labels file.
        video_indices: Optional ``(B,)`` int64 video indices for
            multi-video inputs (constant 0 for single-source providers).
        instances: Optional ``(B, max_instances, n_nodes, 2)`` GT
            instances, populated by :class:`LabelsProvider` for the
            GT-fallback layer paths.
        instance_boxes: Optional ``(B, max_instances, 4)`` GT box of each slot of
            ``instances`` (NaN for padding), populated by :class:`LabelsProvider`
            when given an ``instance_box_fn`` (the GT-box fallback).
        frame_boxes: Optional ``(B, max_boxes, 4)`` xyxy boxes given for each
            frame (NaN for padding), populated by :class:`LabelsProvider` when
            given a ``frame_box_fn``: the stage 1 of a top-down model seeded from
            given boxes (``sleap-nn predict --boxes``).
        frame_box_scores: Optional ``(B, max_boxes)`` scores of ``frame_boxes``.
        frame_scales: Optional ``(B, 2)`` ``(x, y)`` scale from each original
            frame to ``images``, set when the provider already fitted the frames
            to the model input (:class:`LabelsProvider` with a :class:`FrameFit`).
            ``instances`` and the box fields stay in original-frame pixels.
        frame_sizes: Optional ``(B, 2)`` original ``(height, width)`` of each
            frame, set with ``frame_scales``.
    """

    images: np.ndarray | torch.Tensor
    frame_indices: Optional[np.ndarray] = None
    video_indices: Optional[np.ndarray] = None
    instances: Optional[np.ndarray] = None
    instance_boxes: Optional[np.ndarray] = None
    frame_boxes: Optional[np.ndarray] = None
    frame_box_scores: Optional[np.ndarray] = None
    frame_scales: Optional[np.ndarray] = None
    frame_sizes: Optional[np.ndarray] = None


def predicted_frame_boxes(lf: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``((K, 4) xyxy, (K,) scores)`` of a frame's ``PredictedBoundingBox``es.

    The default ``frame_box_fn`` of a box-seeded top-down run
    (``sleap-nn predict --boxes``): every predicted box on the frame, whatever
    its category; user boxes are ground truth and are skipped.
    """
    boxes, scores = [], []
    for box in getattr(lf, "bboxes", None) or []:
        if not getattr(box, "is_predicted", False):
            continue
        boxes.append([box.x1, box.y1, box.x2, box.y2])
        score = getattr(box, "score", None)
        scores.append(1.0 if score is None else float(score))
    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(scores, dtype=np.float32),
    )


def _stack_frame_boxes(
    per_frame: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """NaN-pad per-frame ``(boxes, scores)`` to ``(B, K, 4)`` / ``(B, K)``."""
    k = max([len(b) for b, _ in per_frame] + [1])
    boxes = np.full((len(per_frame), k, 4), np.nan, dtype=np.float32)
    scores = np.full((len(per_frame), k), np.nan, dtype=np.float32)
    for i, (b, sc) in enumerate(per_frame):
        boxes[i, : len(b)] = b
        scores[i, : len(b)] = sc
    return boxes, scores


class Provider(Protocol):
    """Iterator-of-batches contract that ``Predictor`` consumes."""

    def __iter__(self) -> Iterator[Batch]:
        """Yield ``Batch`` instances until the source is exhausted."""
        ...

    def __len__(self) -> int:
        """Return the total number of batches the provider will yield.

        Used by the ``Predictor`` for progress reporting. Providers over
        unbounded sources (live cameras) may return ``-1`` to signal
        unknown length.
        """
        ...

    def num_frames(self) -> int:
        """Return the total number of frames the provider will yield.

        Used by the ``Predictor`` for frame-based progress reporting, which
        is batch-size-invariant (unlike ``__len__``, which counts batches).
        Providers over unbounded sources may return ``-1`` to signal unknown
        length.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────
# NumpyProvider — emits a pre-loaded tensor as a single batch
# ─────────────────────────────────────────────────────────────────────────


@attrs.define
class VideoProvider:
    """Yield batches from a video file via ``sleap_io.Video``.

    Args:
        video: Path to a video file (``.mp4``, ``.avi``, ``.h5``, etc.) or
            an already-loaded ``sleap_io.Video`` instance.
        batch_size: Number of frames per yielded ``Batch``.
        frames: Optional list of frame indices to read (e.g., ``range(100)``).
            ``None`` reads every frame. Frames are read in the order
            specified — this provider does **not** sort or deduplicate.
            For an HDF5 video with a ``frame_numbers`` table, these are its
            frame numbers (which may exceed ``len(video)``), and ``None`` reads
            every frame number it holds. Frames the video doesn't hold are
            skipped with a warning.
        dataset: For HDF5-backed videos, the dataset name (forwarded to
            ``sio.load_video``).
        input_format: For HDF5-backed videos, ``"channels_last"`` or
            ``"channels_first"`` (forwarded to ``sio.load_video``).
        remote_kwargs: Optional mapping of remote-loading options forwarded to
            ``sio.load_video`` when ``video`` is a URL (e.g.
            ``{"headers": {...}, "stream_mode": "..."}``). Ignored for local
            paths and pre-loaded ``sio.Video`` instances.
        prefetch: If ``True`` (default), decode frames on a background
            thread into a bounded queue so CPU decode overlaps the GPU
            forward pass on the consuming (main) thread, instead of
            blocking on decode between batches. Set ``False`` to fall back
            to synchronous, in-line reading (e.g. for deterministic
            single-threaded debugging).
        queue_maxsize: Bound on how many decoded batches may sit in the
            prefetch queue ahead of the consumer. Kept small and explicit
            (like ``paf_workers``' ``max_in_flight``) so a fast decoder
            can't race far ahead of a slow GPU stage and balloon memory.
        check_readable: If ``True`` (default), make sure the video can be
            decoded (falling back to PyAV) before reading it. ``False`` when
            the caller already checked, e.g. :class:`VideoSelection`.

    Notes:
        Yields raw ``(B, H, W, C)`` frames as ``np.uint8``. The
        layer's ``preprocess`` does the canonicalization
        (e.g., ``ensure_grayscale``).
    """

    video: "Union[str, sio.Video]"
    batch_size: int = 4
    frames: Optional[list[int]] = None
    dataset: Optional[str] = None
    input_format: Optional[str] = None
    remote_kwargs: Optional[dict] = None
    prefetch: bool = True
    queue_maxsize: int = 4
    check_readable: bool = True

    _sio_video: "Optional[sio.Video]" = attrs.field(
        default=None, init=False, repr=False
    )
    _frame_indices: list[int] = attrs.field(factory=list, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """Resolve the video path → ``sio.Video`` and stash frame indices."""
        import sleap_io as sio

        from sleap_nn.data.providers import check_video_readable

        if isinstance(self.video, sio.Video):
            self._sio_video = self.video
        else:
            kwargs: dict = {}
            if self.dataset is not None:
                kwargs["dataset"] = self.dataset
            if self.input_format is not None:
                kwargs["input_format"] = self.input_format
            if self.remote_kwargs:
                kwargs.update(self.remote_kwargs)
            self._sio_video = sio.load_video(str(self.video), **kwargs)

        if self.check_readable:
            # An undecodable video reports 0 frames: raise instead of yielding
            # nothing.
            _check_video_readable_cached(self._sio_video, self.frames)

        if self.frames is not None:
            held, missing, why = _split_held_frames(self._sio_video, self.frames)
            if missing:
                logger.warning(
                    f"VideoProvider: {len(missing)} requested frame "
                    f"index/indices {why} and will be skipped: {sorted(missing)}"
                )
            self._frame_indices = held
        else:
            self._frame_indices = list(_video_frame_indices(self._sio_video))

    def _read_batches(self, video: "sio.Video") -> Iterator[Batch]:
        """Read frames from ``video`` in batches of ``batch_size``.

        Takes the source video as a parameter (rather than always reading
        ``self._sio_video``) so the prefetch thread in ``__iter__`` can pass
        in its own private, thread-local copy instead of sharing a backend
        handle with the main thread.
        """
        for start in range(0, len(self._frame_indices), self.batch_size):
            stop = min(start + self.batch_size, len(self._frame_indices))
            chunk_inds = self._frame_indices[start:stop]
            frames = np.stack([video[i] for i in chunk_inds], axis=0)
            yield Batch(
                images=frames,
                frame_indices=np.asarray(chunk_inds, dtype=np.int64),
                video_indices=np.zeros(len(chunk_inds), dtype=np.int64),
            )

    def _read_batches_pinned(
        self,
        video: "sio.Video",
        slots: _PinnedSlots,
        stop_event: Optional[threading.Event] = None,
    ) -> "Iterator[Tuple[Batch, Optional[np.ndarray]]]":
        """:meth:`_read_batches` into ``slots``, as ``(batch, its slot)`` pairs.

        The first batch is read as :meth:`_read_batches` reads it (slot ``None``):
        that opens the video and settles the frames' size and channels. The rest are
        decoded into the slots if the video can do that. If that fails, the slots are
        closed, and that batch and the rest are read the ordinary way, whose errors
        are the ones raised.
        """
        n_batches = len(self)
        for k in range(n_batches):
            start = k * self.batch_size
            chunk_inds = self._frame_indices[start : start + self.batch_size]
            frames = slot = None
            if slots.is_open:
                try:
                    slot = slots.take(stop_event)
                    if slot is None:
                        return
                    frames = video.read_batch_into(chunk_inds, slot[: len(chunk_inds)])
                except Exception as e:  # noqa: BLE001 - read the ordinary way instead
                    logger.debug(f"Not decoding into pinned memory any more: {e}")
                    slots.close()
                    frames = slot = None
            if frames is None:
                frames = np.stack([video[i] for i in chunk_inds], axis=0)
                if (
                    k == 0
                    and _reads_into_buffers(video, frames)
                    and (slots.wanted is None or slots.wanted(frames))
                ):
                    slots.open((self.batch_size, *frames.shape[1:]))
            yield (
                Batch(
                    images=frames,
                    frame_indices=np.asarray(chunk_inds, dtype=np.int64),
                    video_indices=np.zeros(len(chunk_inds), dtype=np.int64),
                ),
                slot,
            )

    def _thread_local_video(self) -> "sio.Video":
        """Return a private ``sio.Video`` copy for the prefetch thread.

        Video backends (OpenCV/ffmpeg/HDF5) cache a single stateful reader
        handle and are not safe for concurrent seek+read from two threads —
        sharing ``self._sio_video`` with the background thread can silently
        return the wrong frame. Detaches ``backend`` across ``deepcopy`` and
        restores it on ``self._sio_video`` so the shared video is neither
        closed nor synchronously reopened while the prefetch copy lazily opens
        its own private handle on first read.
        """
        return _clone_video_for_prefetch(self._sio_video)

    def _prefetch_worker(
        self,
        video: "sio.Video",
        q: "queue.Queue",
        stop_event: threading.Event,
        slots: Optional[_PinnedSlots] = None,
    ) -> None:
        """Decode batches from ``video`` onto ``q`` until exhausted or stopped."""
        try:
            for item in self._read_items(video, slots, stop_event):
                while True:
                    if stop_event.is_set():
                        return
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            q.put(_ProducerError(exc))
            return
        finally:
            try:
                video.close()
            except Exception:  # noqa: BLE001 - best-effort handle cleanup
                pass
        q.put(_SENTINEL)

    def __iter__(self) -> Iterator[Batch]:
        """Read frames in batches of ``batch_size`` and yield them.

        When ``prefetch=True`` (default), decoding happens on a background
        thread reading from a private video copy, overlapping CPU decode of
        the next batch with GPU inference on the current one. The thread is
        started here (not at construction) so multi-source callers like
        ``MultiVideoProvider`` only ever have one video being decoded ahead
        of time, matching today's sequential, one-source-at-a-time behavior.
        """
        return self._iterate()

    def iter_pinned(
        self, device: Any, wanted: Optional[Callable[[np.ndarray], bool]] = None
    ) -> Iterator[Batch]:
        """Like iterating, but decode into pinned memory for uploads to ``device``.

        The frames are the same. ``Batch.images`` is a ``uint8`` numpy array in
        page-locked host memory, which a non-blocking ``.to(device)`` copies from
        without a staging copy, and **valid only until the next batch is asked for**:
        its memory is reused. So this is for a consumer that is done with a batch by
        then, like ``Predictor``, which uploads each one; it must upload on the
        device's current stream.

        Videos that can't decode into a given buffer (anything but a video file, or
        a sleap-io without ``Video.read_batch_into``) are read the ordinary way.

        Args:
            device: The CUDA device the batches will be uploaded to.
            wanted: Optional check, given the first batch's frames (on the decoding
                thread, before that batch is yielded): ``False`` if batches like it
                will not be uploaded, and then no pinned memory is used.
        """
        return self._iterate(_PinnedSlots(device, wanted))

    def _read_items(
        self,
        video: "sio.Video",
        slots: Optional[_PinnedSlots],
        stop_event: Optional[threading.Event] = None,
    ) -> "Iterator[Tuple[Batch, Optional[np.ndarray]]]":
        """``(batch, the pinned slot it is in or None)`` for every batch."""
        if slots is None:
            return ((batch, None) for batch in self._read_batches(video))
        return self._read_batches_pinned(video, slots, stop_event)

    def _iterate(self, slots: Optional[_PinnedSlots] = None) -> Iterator[Batch]:
        """Yield the batches, decoded into ``slots`` if given."""
        if not self.prefetch:
            for batch, slot in self._read_items(self._sio_video, slots):
                yield batch
                if slot is not None:
                    slots.give_back(slot)
            return

        thread_video = self._thread_local_video()
        q: "queue.Queue" = queue.Queue(maxsize=self.queue_maxsize)
        stop_event = threading.Event()
        thread = threading.Thread(
            target=self._prefetch_worker,
            args=(thread_video, q, stop_event, slots),
            daemon=True,
        )
        thread.start()
        try:
            while True:
                item = q.get()
                if item is _SENTINEL:
                    return
                if isinstance(item, _ProducerError):
                    raise item.exc
                batch, slot = item
                yield batch
                if slot is not None:
                    slots.give_back(slot)
        finally:
            # Unblock the worker if the consumer stops early (exception,
            # break, or GeneratorExit on partial iteration) so it doesn't
            # hang forever on a full queue with no one draining it.
            stop_event.set()
            thread.join(timeout=5.0)

    def __len__(self) -> int:
        """Number of batches; ``ceil(len(frames) / batch_size)``."""
        n = len(self._frame_indices)
        return (n + self.batch_size - 1) // self.batch_size

    def num_frames(self) -> int:
        """Total number of frames this provider will yield."""
        return len(self._frame_indices)

    @property
    def videos(self) -> "list[sio.Video]":
        """The source ``sio.Video``(s), for packaging the output ``Labels``.

        Lets ``Predictor._make_provider`` attach the real video to predicted
        frames when a pre-built provider is passed as the source, instead of a
        ``None`` placeholder that later crashes ``sio.Labels.save`` (#699).
        """
        return [self._sio_video] if self._sio_video is not None else []


def _recorded_frame_hw(video: "sio.Video") -> tuple:
    """``(height, width)`` a video records for its frames, or ``(0, 0)``.

    Read from the saved backend metadata, so nothing is decoded. Without it, the
    video's backend (if any) is asked, which can decode a frame but leaves no new
    reader open.
    """
    shape = (getattr(video, "backend_metadata", None) or {}).get("shape")
    if shape is None and getattr(video, "backend", None) is not None:
        try:
            with _closing_new_reader(video.backend):
                shape = video.shape
        except Exception:  # noqa: BLE001 - a size hint only
            shape = None
    if shape is None or len(shape) < 3:
        return (0, 0)
    return (int(shape[1]), int(shape[2]))


def _is_video_file(video: "sio.Video") -> bool:
    """Whether ``video`` is a video file (``.mp4``, ...), not images or HDF5."""
    from sleap_io.io.video_reading import MediaVideo

    filename = getattr(video, "filename", None)
    return isinstance(filename, str) and filename.lower().endswith(
        tuple(f".{ext.lower().lstrip('.')}" for ext in MediaVideo.EXTS)
    )


@attrs.frozen
class FrameFit:
    """Fit frames to a model's input size as they are read.

    A frame is resized and padded to ``(max_height, max_width)`` on the CPU with
    the same ``apply_sizematcher`` (letterbox) / ``apply_squash_resize`` (squash)
    the layer's ``preprocess`` runs. A JPEG frame of an image list that is at least
    twice that size is first decoded at 1/2, 1/4 or 1/8 size
    (``sio.Video.get_frame(downscale=...)``, libjpeg DCT scaling), the largest
    factor that still leaves the size it is resized to, as ``DetrBBoxDataset``
    does in training. Every frame comes out the same size, so batches fill
    whatever the mix of frame sizes, and a 60-megapixel photo costs a reduced
    decode instead of a full one plus a full-size transfer and resize.

    Attributes:
        max_height: Model input height.
        max_width: Model input width.
        resize_mode: ``"letterbox"`` or ``"squash"``, as the layer's
            ``PreprocessConfig.resize_mode``.
    """

    max_height: int
    max_width: int
    resize_mode: str = "letterbox"

    def downscale(self, height: int, width: int) -> int:
        """Largest of 8, 4, 2 (else 1) that leaves at least the fitted size."""
        if self.resize_mode == "squash":
            scale = max(self.max_height / height, self.max_width / width)
        else:
            scale = min(self.max_height / height, self.max_width / width)
        need_h, need_w = math.ceil(height * scale), math.ceil(width * scale)
        for downscale in (8, 4, 2):
            if height >= downscale * need_h and width >= downscale * need_w:
                return downscale
        return 1

    def read(
        self, video: "sio.Video", frame_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        """Read and fit one frame.

        Returns:
            ``(image, scale, size)``: the ``(C, max_height, max_width)`` frame in
            the video's dtype, the ``(x, y)`` scale from the original frame to it,
            and the original ``(height, width)``.
        """
        from sleap_nn.data.resizing import apply_sizematcher, apply_squash_resize

        # (H, W, C), whatever the backend.
        if _is_video_file(video):
            # Video files have no reduced decode. Asking for the size first would open
            # the decoder twice: sleap-io 0.10.0a4 closes one opened for metadata.
            img = video.get_frame(frame_idx)
            height, width = img.shape[:2]
        else:
            # Image lists read this from the file header, other videos from `shape`.
            height, width = video.get_frame_size(frame_idx)
            img = video.get_frame(frame_idx, downscale=self.downscale(height, width))
        read_h, read_w = img.shape[:2]  # Full size if there was no reduced decode.
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        if self.resize_mode == "squash":
            x, (sx, sy) = apply_squash_resize(x, self.max_height, self.max_width)
        else:
            x, s = apply_sizematcher(x, self.max_height, self.max_width, warn=False)
            sx = sy = float(s)
        scale = np.array([sx * read_w / width, sy * read_h / height], np.float32)
        return x.numpy(), scale, (int(height), int(width))


class _PrefetchCopies:
    """The prefetch thread's private video copies, with only a few open at a time.

    A copy opens its reader on its first read and is closed once the last of
    ``frames`` in its video has been read, so frames in video order keep one open. At
    most ``_MAX_OPEN_COPIES`` are open whatever the order: the least recently used one
    is closed first, and reopens if it is read again. Not thread-safe: ask for a copy
    and read from it on one thread.

    Args:
        copies: ``{id(original video): its copy}``.
        frames: The ``LabeledFrame``s that will be read, in order.
    """

    def __init__(self, copies: dict, frames: list):
        self._copies = copies
        self._last_frame = {id(lf.video): id(lf) for lf in frames}
        # Keys of the copies that may be open, least recently used first; the value
        # is whether the last frame of the video was asked for.
        self._in_use: "OrderedDict[int, bool]" = OrderedDict()

    def video_for(self, lf) -> Any:
        """The copy to read ``lf`` from; earlier ones may be closed, so read it now."""
        key = id(lf.video)
        video = self._copies[key]
        for other in [k for k, done in self._in_use.items() if done and k != key]:
            self._close(other)
        if key not in self._in_use and len(self._in_use) >= _MAX_OPEN_COPIES:
            self._close(next(iter(self._in_use)))
        self._in_use[key] = self._last_frame.get(key) == id(lf)
        self._in_use.move_to_end(key)
        return video

    def close(self) -> None:
        """Close every copy that is still open."""
        for key in list(self._in_use):
            self._close(key)

    def _close(self, key: int) -> None:
        del self._in_use[key]
        video = self._copies[key]
        # Close the backend's reader only: `Video.close` also drops the backend, after
        # decoding a frame for its shape.
        backend = getattr(video, "backend", None)
        try:
            (video if backend is None else backend).close()
        except Exception:  # noqa: BLE001 - best-effort handle cleanup
            pass


@attrs.define
class LabelsProvider:
    """Yield batches from a ``.slp`` file with GT instances attached.

    Used by the GT-fallback layer paths (``CentroidLayer.use_gt_centroids``
    and ``CenteredInstanceLayer.use_gt_peaks``). Each yielded ``Batch``
    carries both the source images **and** the GT instance keypoints
    from the ``.slp`` so the layer can match centroids → GT keypoints
    or build crops from GT centroids without a centroid model.

    Args:
        labels: Path to a ``.slp`` file or an already-loaded
            ``sleap_io.Labels`` instance.
        batch_size: Frames per yielded ``Batch``.
        only_labeled_frames: Yield only frames that have at least one
            user-supplied instance (default ``False``, matching legacy
            ``LabelsReader``). ``Predictor._make_provider`` always passes
            this explicitly (computed from whether the layer needs GT
            instances), so the default only matters for a ``LabelsProvider``
            built directly. Since this is also the highest-priority filter
            (see below), leaving it at a truthy default would silently
            override any other ``only_*``/``exclude_*`` flag a direct caller
            sets without also passing ``only_labeled_frames=False``.
        only_suggested_frames: Yield only frames listed in
            ``labels.suggestions`` that don't already have a user
            instance. Mutually exclusive with the other ``only_*`` /
            ``exclude_*`` modes.
        exclude_user_labeled: Skip any frame that has a user instance.
            Mutually exclusive with ``only_labeled_frames``.
        only_predicted_frames: Yield only frames that already have at
            least one predicted instance.
        remote_kwargs: Optional mapping of remote-loading options forwarded to
            ``sio.load_slp`` when ``labels`` is a URL (e.g.
            ``{"headers": {...}, "stream_mode": "..."}``). Ignored for local
            paths and pre-loaded ``sio.Labels`` instances.
        prefetch: If ``True`` (default), decode frame images on a background
            thread into a bounded queue so CPU decode overlaps the GPU
            forward pass, instead of blocking on decode between batches.
            See :class:`VideoProvider` for the same mechanism.
        queue_maxsize: Bound on how many decoded batches may sit in the
            prefetch queue ahead of the consumer.
        frames: Optional 0-indexed *positions* to keep from the (possibly
            already `only_*`/`exclude_*`-filtered) labeled-frames list, in
            file order -- e.g. ``[0, 1, 2]`` keeps the first three labeled
            frames. NOT a filter on ``LabeledFrame.frame_idx`` values: for a
            `.pkg.slp` with embedded, non-contiguously-sampled frames,
            `frame_idx` is typically NOT sequential (e.g. a cluster-sampled
            training package), so a `frame_idx`-range filter would silently
            match the wrong (often near-empty) subset. Positional selection
            gives a well-defined "first N labeled frames" preview regardless
            of the source video's backing (embedded vs. external). Positions
            beyond the list's length are dropped with a logged warning
            rather than silently ignored.
        instance_box_fn: Optional ``(LabeledFrame, Instance) -> (4,) xyxy | None``
            giving each GT instance's box; when set, batches carry
            ``instance_boxes`` aligned with ``instances``. The GT-box fallback of
            a box-scaled centered-instance model uses it to derive boxes exactly
            as its training boxes were (linked user boxes / masks, or keypoints).
            A provider handed to a ``Predictor`` without one gets the predictor's
            rule when the model crops GT boxes. Such a predictor also narrows the
            provider to its selected frames that have user instances, with only
            those instances as GT, and the provider stays narrowed after the call
            until it is handed to a predictor whose model does not crop GT boxes;
            predicted instances then never serve as GT boxes. A provider serves one
            prediction at a time: using it from two predictors at once (e.g. two
            ``predict_streaming`` generators read in turns) is not supported.
        frame_box_fn: Optional ``(LabeledFrame) -> ((K, 4) xyxy, (K,) scores)``
            giving the boxes that seed a top-down model's stage 1 on each frame;
            when set, batches carry ``frame_boxes`` / ``frame_box_scores``. See
            :func:`predicted_frame_boxes`.
        group_by_shape: Yield the frames grouped by their video's frame size
            (a stable sort, so each video's frames keep their order). A batch
            only holds frames of one size, so a file that interleaves sizes
            (e.g. an image-list dataset stored as one ``sio.Video`` per image
            size, then shuffled) otherwise yields batches of about one frame.
            It also reads each video in one go, instead of reopening videos that
            the frames alternate between. :attr:`source_positions` then maps each
            yielded frame back to its position in the unsorted order. With ``fit``,
            whose frames all come out one size, the frames are grouped by video
            only, and not at all if every video is an image list.
        fit: Optional :class:`FrameFit`: read every frame already fitted to the
            model input (reduced-size JPEG decode, then the letterbox / squash
            resize on the CPU). Batches then carry ``frame_scales`` and
            ``frame_sizes`` for mapping predictions back to the original frames,
            so only a layer that takes those can consume them (``BBoxLayer``).
        decode_workers: Threads reading frames in parallel with ``fit`` (at most
            the CPU count), used when every video is an image list (each read
            opens its own file). Other backends hold one handle per video and are
            read by one thread.
    """

    labels: "Union[str, sio.Labels]"
    batch_size: int = 4
    only_labeled_frames: bool = False
    only_suggested_frames: bool = False
    exclude_user_labeled: bool = False
    only_predicted_frames: bool = False
    remote_kwargs: Optional[dict] = None
    prefetch: bool = True
    queue_maxsize: int = 4
    frames: Optional[list] = None
    instance_box_fn: Optional[Any] = None
    frame_box_fn: Optional[Any] = None
    group_by_shape: bool = False
    fit: Optional[FrameFit] = None
    decode_workers: int = 8

    _sio_labels: "Optional[sio.Labels]" = attrs.field(
        default=None, init=False, repr=False
    )
    _labeled_frames: list = attrs.field(factory=list, init=False, repr=False)
    _source_positions: Optional[dict] = attrs.field(
        default=None, init=False, repr=False
    )
    _unscoped_frames: Optional[list] = attrs.field(default=None, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """Resolve the labels source and pre-filter the labeled frames."""
        import sleap_io as sio

        if isinstance(self.labels, sio.Labels):
            self._sio_labels = self.labels
        else:
            from sleap_nn.data.providers import clear_legacy_hidden_points

            self._sio_labels = sio.load_slp(
                str(self.labels), **(self.remote_kwargs or {})
            )
            clear_legacy_hidden_points(self._sio_labels)

        if self.only_labeled_frames and self.exclude_user_labeled:
            raise ValueError(
                "only_labeled_frames=True and exclude_user_labeled=True are "
                "mutually exclusive."
            )

        # Priority order matches legacy LabelsReader exactly (data/providers.py):
        # only_labeled_frames > only_suggested_frames > exclude_user_labeled >
        # only_predicted_frames. When more than one flag is set, whichever comes
        # first here wins -- this order is legacy-parity-load-bearing, not
        # arbitrary; a previous version of this method used a different
        # (effectively reversed) order with no test catching the drift.
        if self.only_labeled_frames:
            # Keep only frames with >=1 USER (ground-truth) instance, and drop
            # predicted-only frames. Legacy LabelsReader restricted GT to user
            # instances; using lf.instances here would feed PredictedInstances
            # into the GT-centroid / GT-peaks paths (#582).
            self._labeled_frames = [
                lf for lf in self._sio_labels.labeled_frames if lf.has_user_instances
            ]
        elif self.only_suggested_frames:
            self._labeled_frames = self._collect_suggested_frames(sio)
        elif self.exclude_user_labeled:
            self._labeled_frames = [
                lf
                for lf in self._sio_labels.labeled_frames
                if not lf.has_user_instances
            ]
        elif self.only_predicted_frames:
            self._labeled_frames = [
                lf
                for lf in self._sio_labels.labeled_frames
                if lf.has_predicted_instances
            ]
        else:
            self._labeled_frames = list(self._sio_labels.labeled_frames)

        if self.frames is not None:
            n = len(self._labeled_frames)
            positions = set(self.frames)
            out_of_range = sorted(p for p in positions if p < 0 or p >= n)
            if out_of_range:
                logger.warning(
                    f"LabelsProvider: {len(out_of_range)} requested frame "
                    f"position(s) out of range for {n} labeled frame(s) "
                    f"(after any only_*/exclude_* filtering) and will be "
                    f"skipped: {out_of_range}"
                )
            self._labeled_frames = [
                lf for i, lf in enumerate(self._labeled_frames) if i in positions
            ]

        # With `fit`, image lists gain nothing from an order: every frame comes out the
        # same size and is read from a file of its own.
        if self.group_by_shape and not (
            self.fit is not None and self._image_lists_only()
        ):
            self._group_frames_by_shape()

    def _group_frames_by_shape(self) -> None:
        """Stable-sort the frames by (recorded frame size, video index).

        The size is the one the video records (see :func:`_recorded_frame_hw`).
        Frames whose size is unknown sort by video only, as do all frames with
        ``fit``, which gives them one size. Records the pre-sort positions in
        ``_source_positions`` when the order changed.
        """
        vid_index = {id(v): i for i, v in enumerate(self._sio_labels.videos)}
        hw_by_video = {}
        if self.fit is None:
            hw_by_video = {
                id(v): _recorded_frame_hw(v) for v in self._sio_labels.videos
            }

        def key(lf) -> tuple:
            return (
                hw_by_video.get(id(lf.video), (0, 0)),
                vid_index.get(id(lf.video), -1),
            )

        order = sorted(
            range(len(self._labeled_frames)),
            key=lambda i: key(self._labeled_frames[i]),
        )
        if order == list(range(len(order))):
            return
        self._source_positions = {
            (vid_index.get(id(lf.video), -1), lf.frame_idx): i
            for i, lf in enumerate(self._labeled_frames)
        }
        self._labeled_frames = [self._labeled_frames[i] for i in order]

    @property
    def source_positions(self) -> Optional[dict]:
        """``(video index, frame_idx) -> position`` before ``group_by_shape``.

        ``None`` when the frames are yielded in their original order (grouping
        off, or it changed nothing). The video index is into :attr:`videos`.
        """
        return self._source_positions

    def _frame_instances(self, lf) -> list:
        """Instances to expose as GT for a frame.

        In ``only_labeled_frames`` mode (the GT-fallback paths), or once scoped by
        :meth:`_scope_to_user_instances`, expose only the USER instances so
        PredictedInstances are never treated as ground truth (legacy parity, #582).
        All other modes expose every instance.
        """
        if self.only_labeled_frames or self._unscoped_frames is not None:
            return list(lf.user_instances)
        return list(lf.instances)

    def _scope_to_user_instances(self, scope: bool) -> int:
        """Keep only the selected frames that have user instances (or undo that).

        A ``Predictor`` whose model crops GT boxes calls this on a provider built
        elsewhere, so it reads the frames and instances a provider built by the
        predictor reads (``only_labeled_frames``): the frames this provider
        selected that have user instances, with only those instances as GT.
        ``scope=False`` restores the frames of an earlier call, for a provider
        reused with another predictor. A provider with ``only_labeled_frames``
        is left as it is, and a repeat call on a scoped provider does nothing.

        Returns:
            The number of selected frames left out by this call.
        """
        if scope and self._unscoped_frames is not None:
            return 0
        if self._unscoped_frames is not None:
            self._labeled_frames = self._unscoped_frames
            self._unscoped_frames = None
        if not scope or self.only_labeled_frames:
            return 0
        self._unscoped_frames = self._labeled_frames
        self._labeled_frames = [
            lf for lf in self._labeled_frames if lf.has_user_instances
        ]
        return len(self._unscoped_frames) - len(self._labeled_frames)

    def _collect_suggested_frames(self, sio) -> list:
        """Return new ``LabeledFrame``s for unlabeled suggestions.

        Mirrors the legacy ``LabelsReader`` semantics: walks
        ``labels.suggestions`` and emits a fresh empty ``LabeledFrame``
        for any suggestion whose frame doesn't already have a user
        instance.
        """
        out: list = []
        for suggestion in self._sio_labels.suggestions:
            existing = self._sio_labels.find(suggestion.video, suggestion.frame_idx)
            if not existing or not existing[0].has_user_instances:
                out.append(
                    sio.LabeledFrame(
                        video=suggestion.video, frame_idx=suggestion.frame_idx
                    )
                )
        return out

    def _read_batches(self, image_fn=None, video_fn=None) -> Iterator[Batch]:
        """Yield batches; each ``Batch.instances`` carries GT keypoints.

        For frames with no instances (e.g. ``only_suggested_frames``
        emits empty placeholders), ``Batch.instances`` is ``None`` so
        downstream layers that don't need GT (single-instance,
        top-down with centroid model, bottom-up) skip the GT-shaped
        kwargs entirely.

        A frame whose pixels can't actually be read (``IndexError`` -- e.g. a
        placeholder ``LabeledFrame`` synthesized by ``_scope_labels_to_video``
        for a ``--frames`` index that turns out not to be embedded in a
        ``.pkg.slp``) is skipped rather than aborting the whole read: the
        legacy ``VideoReader``/``LabelsReader`` threads have no equivalent
        per-frame guard, so a single unreadable frame there silently drops
        every frame requested after it, not just the bad one.

        Args:
            image_fn: Optional ``(LabeledFrame) -> np.ndarray`` override for
                pixel access, used by the prefetch thread to read through a
                thread-local video copy instead of ``lf.image`` (which would
                share a backend handle with whatever the main thread touches).
                Defaults to ``lambda lf: lf.image``.
            video_fn: Optional ``(LabeledFrame) -> sio.Video`` override, the same
                for the ``fit`` path, which reads through the video and then calls
                it from one thread only. Defaults to ``lambda lf: lf.video``.
        """
        if self.fit is not None:
            yield from self._read_fitted_batches(video_fn)
            return
        if image_fn is None:
            image_fn = lambda lf: lf.image  # noqa: E731

        # Group frames into chunks bounded by batch_size that ALSO share a
        # common image shape. Frames from different videos can differ in
        # resolution, and np.stack requires uniform shape; same-video frames
        # share a shape, so this only shrinks a chunk at a resolution (video)
        # boundary instead of crashing on np.stack (#mixed-resolution .slp).
        n_frames = len(self._labeled_frames)
        start = 0
        unreadable: list = []
        while start < n_frames:
            chunk = []
            chunk_imgs = []
            first_shape = None
            idx = start
            while idx < n_frames and len(chunk) < self.batch_size:
                lf = self._labeled_frames[idx]
                try:
                    img = image_fn(lf)
                except IndexError as exc:
                    unreadable.append((lf.frame_idx, exc))
                    idx += 1
                    continue
                if first_shape is None:
                    first_shape = img.shape
                elif img.shape != first_shape:
                    break
                chunk.append(lf)
                chunk_imgs.append(img)
                idx += 1
            start = idx
            if not chunk:
                continue
            yield self._make_batch(chunk, np.stack(chunk_imgs, axis=0))

        self._warn_unreadable(unreadable)

    def _read_fitted_batches(self, video_fn=None) -> Iterator[Batch]:
        """:meth:`_read_batches` with ``fit``: model-sized frames, read in parallel.

        Keeps a bounded number of reads in flight on ``_fit_workers`` threads and
        yields the frames in order, ``batch_size`` at a time (every frame has the
        model's size, so a batch only ends at ``batch_size``). The window is a few
        batches deep so one slow (very large) frame doesn't idle the other threads.

        With a ``video_fn`` there is one thread: ``_PrefetchCopies.video_for`` can
        close the video that another thread would be reading.
        """
        fit = self.fit

        def read(lf):
            try:
                return fit.read(video_fn(lf), lf.frame_idx)
            except IndexError as exc:
                return exc

        if video_fn is None:
            video_fn = lambda lf: lf.video  # noqa: E731
            workers = self._fit_workers()
        else:
            workers = 1
        frames_iter = iter(self._labeled_frames)
        pending: deque = deque()
        unreadable: list = []
        chunk: list = []
        reads: list = []
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def submit_next() -> None:
                lf = next(frames_iter, None)
                if lf is not None:
                    pending.append((lf, pool.submit(read, lf)))

            for _ in range(4 * max(self.batch_size, workers)):
                submit_next()
            while pending:
                lf, future = pending.popleft()
                submit_next()
                result = future.result()
                if isinstance(result, IndexError):
                    unreadable.append((lf.frame_idx, result))
                    continue
                chunk.append(lf)
                reads.append(result)
                if len(chunk) == self.batch_size:
                    yield self._make_fitted_batch(chunk, reads)
                    chunk, reads = [], []
        if chunk:
            yield self._make_fitted_batch(chunk, reads)
        self._warn_unreadable(unreadable)

    def _make_fitted_batch(self, chunk: list, reads: list) -> Batch:
        """A :meth:`_make_batch` of ``FrameFit.read`` results.

        An image list can mix grayscale and color JPEGs (COCO does), which read
        with 1 and 3 channels; a batch mixing them gets the grayscale frames
        repeated to 3 channels, as the layer's ``ensure_rgb`` would.
        """
        images = [r[0] for r in reads]
        channels = max(img.shape[0] for img in images)
        images = [
            np.repeat(img, channels, axis=0) if img.shape[0] == 1 else img
            for img in images
        ]
        return self._make_batch(
            chunk,
            np.stack(images, axis=0),
            frame_scales=np.stack([r[1] for r in reads], axis=0),
            frame_sizes=np.asarray([r[2] for r in reads], np.int64),
        )

    def _image_lists_only(self) -> bool:
        """Whether every video is an image list.

        An image list's ``filename`` is the list of image paths, and each read
        opens its own file, so any number of threads can share the video. Other
        backends keep one open handle per video, which is not thread-safe.
        """
        videos = self._sio_labels.videos
        return bool(videos) and all(isinstance(v.filename, list) for v in videos)

    def _fit_workers(self) -> int:
        """Threads for :meth:`_read_fitted_batches`.

        ``decode_workers`` (at most the CPU count) for image lists (see
        :meth:`_image_lists_only`), else 1.
        """
        if not self._image_lists_only():
            return 1
        return max(1, min(int(self.decode_workers), os.cpu_count() or 1))

    def _make_batch(self, chunk: list, frames: np.ndarray, **fields) -> Batch:
        """A :class:`Batch` of ``chunk``'s frames, GT instances and boxes."""
        inst_lists = [self._frame_instances(lf) for lf in chunk]
        max_inst = max(len(insts) for insts in inst_lists)
        instance_boxes = None
        if max_inst == 0:
            instances = None
        else:
            # Pad GT instances to a uniform max_instances per batch so
            # downstream layer code can work with fixed shapes.
            n_nodes = next(
                (len(insts[0].skeleton.nodes) for insts in inst_lists if insts),
                1,
            )
            instances = np.full(
                (len(chunk), max_inst, n_nodes, 2), np.nan, dtype=np.float32
            )
            for i, insts in enumerate(inst_lists):
                for j, inst in enumerate(insts):
                    pts = np.asarray(inst.numpy(), dtype=np.float32)
                    instances[i, j, : pts.shape[0]] = pts
            if self.instance_box_fn is not None:
                instance_boxes = np.full(
                    (len(chunk), max_inst, 4), np.nan, dtype=np.float32
                )
                for i, (lf, insts) in enumerate(zip(chunk, inst_lists)):
                    for j, inst in enumerate(insts):
                        box = self.instance_box_fn(lf, inst)
                        if box is not None:
                            instance_boxes[i, j] = box

        frame_boxes = frame_box_scores = None
        if self.frame_box_fn is not None:
            frame_boxes, frame_box_scores = _stack_frame_boxes(
                [self.frame_box_fn(lf) for lf in chunk]
            )

        frame_idxs = np.array([lf.frame_idx for lf in chunk], dtype=np.int64)
        # Attribute each frame to the index of ITS video in the Labels'
        # video list so multi-video .slp predictions land on the correct
        # video (legacy parity; #530 audit: this was hardcoded to 0, so
        # every frame was mis-assigned to videos[0]).
        vid_index = {id(v): i for i, v in enumerate(self._sio_labels.videos)}
        video_idxs = np.array(
            [vid_index.get(id(lf.video), 0) for lf in chunk], dtype=np.int64
        )
        return Batch(
            images=frames,
            frame_indices=frame_idxs,
            video_indices=video_idxs,
            instances=instances,
            instance_boxes=instance_boxes,
            frame_boxes=frame_boxes,
            frame_box_scores=frame_box_scores,
            **fields,
        )

    @staticmethod
    def _warn_unreadable(unreadable: list) -> None:
        """Log the frames skipped because their pixels could not be read."""
        if unreadable:
            missing_idxs = [fi for fi, _ in unreadable]
            logger.warning(
                f"LabelsProvider: {len(unreadable)} requested frame(s) could "
                f"not be read from the source video and were skipped: "
                f"{missing_idxs[:20]}{', ...' if len(missing_idxs) > 20 else ''} "
                f"(first error: {unreadable[0][1]})"
            )

    def _thread_local_video_map(self) -> dict:
        """Map ``id(original video)`` -> private deep copy for the prefetch thread.

        Mirrors :meth:`VideoProvider._thread_local_video`: each copy has the
        original's (path + config) state but no backend, and opens its own on its
        first read. The originals keep their backend object, since they also end up
        in the final output ``Labels`` for saving, but get no open reader here.
        """
        mapping = {}
        for video in self._sio_labels.videos:
            mapping[id(video)] = _clone_video_for_prefetch(video)
        return mapping

    def _prefetch_worker(
        self,
        copies: Optional[_PrefetchCopies],
        q: "queue.Queue",
        stop_event: threading.Event,
    ) -> None:
        """Decode batches onto ``q`` until exhausted or stopped.

        Reads through ``copies`` and closes them at the end, or reads the labels' own
        videos if ``None``.
        """
        if copies is None:
            batches = self._read_batches()
        else:
            batches = self._read_batches(
                lambda lf: copies.video_for(lf)[lf.frame_idx], copies.video_for
            )
        end: Any = _SENTINEL
        try:
            for batch in batches:
                while True:
                    if stop_event.is_set():
                        return
                    try:
                        q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            end = _ProducerError(exc)
        finally:
            batches.close()  # First: it waits for the reads in flight with `fit`.
            if copies is not None:
                copies.close()
        q.put(end)

    def __iter__(self) -> Iterator[Batch]:
        """Yield batches, prefetching frame decode on a background thread.

        See :meth:`VideoProvider.__iter__` for the rationale and shutdown
        semantics (lazy thread start, bounded queue, exception propagation,
        stop-on-early-exit).
        """
        if not self.prefetch:
            yield from self._read_batches()
            return

        if self.fit is not None and self._image_lists_only():
            # The fitted path reads image lists from several threads anyway (see
            # `_image_lists_only`); copying tens of thousands of videos would
            # only delay the first batch.
            copies = None
        else:
            copies = _PrefetchCopies(
                self._thread_local_video_map(), self._labeled_frames
            )
        q: "queue.Queue" = queue.Queue(maxsize=self.queue_maxsize)
        stop_event = threading.Event()
        thread = threading.Thread(
            target=self._prefetch_worker,
            args=(copies, q, stop_event),
            daemon=True,
        )
        thread.start()
        try:
            while True:
                item = q.get()
                if item is _SENTINEL:
                    return
                if isinstance(item, _ProducerError):
                    raise item.exc
                yield item
        finally:
            stop_event.set()
            thread.join(timeout=5.0)

    def __len__(self) -> int:
        """Number of batches over the (filtered) labeled-frame list."""
        n = len(self._labeled_frames)
        return (n + self.batch_size - 1) // self.batch_size

    def num_frames(self) -> int:
        """Total number of frames over the (filtered) labeled-frame list."""
        return len(self._labeled_frames)

    @property
    def videos(self) -> "list[sio.Video]":
        """Source videos of the underlying ``Labels``, for output packaging.

        Frame filtering (``only_suggested_frames`` etc.) narrows which frames
        are yielded, not the video list — predicted frames still reference these
        real videos. Used by ``Predictor._make_provider`` so a pre-built
        provider source doesn't yield a ``None``-video ``Labels`` that crashes
        ``sio.Labels.save`` (#699).
        """
        return list(self._sio_labels.videos)


@attrs.define
class VideoSelection:
    """Frames of one video of a ``Labels``, selected by index and annotation status.

    What ``--data_path project.slp --video_index N`` means: predict on video
    ``N`` itself -- every frame it has (or the ``frames`` subset), filtered by the
    project's annotations (``exclude_user_labeled`` / ``only_*``) -- exactly as if
    the video file had been passed, plus the annotation filters a raw video
    cannot express. Not a ``Provider``; ``Predictor`` resolves it into one via
    :meth:`to_provider` once it knows whether the layer needs GT instances.

    Unlike a ``LabelsProvider`` over the project, the candidate frames are the
    video's own frames, not only those that already have a ``LabeledFrame``, so
    "all frames except the user-labeled ones" is expressible.

    Only for videos backed by their own file (``.mp4``, ``.h5``, an image
    sequence). A video embedded in a ``.pkg.slp`` has no frames beyond the ones
    stored with its labels, so it is rejected here; the CLI keeps scoping those
    to their existing labeled frames. An ``.h5`` of its own that holds encoded
    images and a ``frame_numbers`` table (extracted frames) is selectable: its
    frames are its frame numbers.

    Args:
        labels: The loaded project.
        video_index: Index of the video in ``labels.videos``.
        frames: Optional source frame indices (``LabeledFrame.frame_idx``
            space) to restrict to. Indices the video doesn't have are skipped
            with a warning.
        only_labeled_frames / only_suggested_frames / exclude_user_labeled /
        only_predicted_frames: Annotation-status filters, with the same
            priority and meaning as :class:`LabelsProvider`.
    """

    labels: "sio.Labels"
    video_index: int
    frames: Optional[list] = None
    only_labeled_frames: bool = False
    only_suggested_frames: bool = False
    exclude_user_labeled: bool = False
    only_predicted_frames: bool = False
    _readable_checked: bool = attrs.field(default=False, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """Validate ``video_index`` and the filter combination."""
        n = len(self.labels.videos)
        if not 0 <= self.video_index < n:
            raise IndexError(
                f"video_index {self.video_index} is out of range: the labels "
                f"have {n} video(s)."
            )
        if self.only_labeled_frames and self.exclude_user_labeled:
            raise ValueError(
                "only_labeled_frames=True and exclude_user_labeled=True are "
                "mutually exclusive."
            )
        from sleap_nn.inference.run import _video_embedded_in_slp

        if _video_embedded_in_slp(self.video):
            raise ValueError(
                f"Video {self.video_index} is embedded in a .pkg.slp; "
                "VideoSelection needs a video with its own file."
            )

    @property
    def video(self) -> "sio.Video":
        """The selected video."""
        return self.labels.videos[self.video_index]

    @property
    def videos(self) -> "list[sio.Video]":
        """The source videos, for output packaging and overwrite checks."""
        return [self.video]

    def _user_labeled(self) -> set:
        return {
            lf.frame_idx
            for lf in self.labels.find(video=self.video)
            if lf.has_user_instances
        }

    def _check_readable(self) -> None:
        """Raise if the video can't be decoded, falling back to PyAV (once).

        An undecodable video reports 0 frames, which would make every requested
        index "out of range" and select nothing, so this runs before anything
        trusts the video's length. Not done at construction so the CLI's
        ``--gui`` error reporting, which wraps prediction, sees the error.
        """
        if self._readable_checked:
            return
        from sleap_nn.data.providers import check_video_readable

        frames = self.frames
        if frames is not None and len(frames) > 0 and len(self.video) > 0:
            # Probe a frame that will actually be read, not whatever came first
            # in the request (which may be out of range).
            frames = _split_held_frames(self.video, sorted(set(frames)))[0] or None
        check_video_readable(self.video, frames)
        self._readable_checked = True

    def candidate_indices(self, warn: bool = True) -> "Union[range, list[int]]":
        """The video's frames, restricted to ``frames`` if given.

        For an HDF5 video with a ``frame_numbers`` table, the frames are its
        frame numbers, not ``range(len(video))``.

        Raises:
            ValueError: If the video can't be decoded with any available plugin.
        """
        self._check_readable()
        if self.frames is None:
            return _video_frame_indices(self.video)
        wanted = sorted(set(self.frames))
        held, missing, why = _split_held_frames(self.video, wanted)
        if missing and warn:
            logger.warning(
                f"{len(missing)} of {len(wanted)} requested frame index/indices "
                f"for video {self.video_index} are {why} and will be skipped: "
                f"{missing[:20]}{', ...' if len(missing) > 20 else ''}"
            )
        return held

    def frame_indices(self) -> "Union[range, list[int]]":
        """Frame indices to predict, after the annotation-status filters.

        Filter priority matches :class:`LabelsProvider` (and legacy
        ``LabelsReader``): ``only_labeled_frames`` > ``only_suggested_frames``
        > ``exclude_user_labeled`` > ``only_predicted_frames``.
        """
        candidates = self.candidate_indices()
        if self.only_labeled_frames:
            user = self._user_labeled()
            return [i for i in candidates if i in user]
        if self.only_suggested_frames:
            user = self._user_labeled()
            suggested = {
                s.frame_idx
                for s in (getattr(self.labels, "suggestions", None) or [])
                if s.video is self.video
            }
            return [i for i in candidates if i in suggested and i not in user]
        if self.exclude_user_labeled:
            user = self._user_labeled()
            if not user:
                return candidates
            return [i for i in candidates if i not in user]
        if self.only_predicted_frames:
            predicted = {
                lf.frame_idx
                for lf in self.labels.find(video=self.video)
                if lf.has_predicted_instances
            }
            return [i for i in candidates if i in predicted]
        return candidates

    def to_provider(self, batch_size: int = 4, needs_gt_instances: bool = False):
        """Build the provider that reads the selected frames.

        Frames are read straight from the video (``VideoProvider``) -- no
        placeholder ``LabeledFrame`` per frame, so an hour-long video costs a
        list of ints, not a million attrs objects. Only when GT instances must
        ride along (``only_labeled_frames``, or a GT-fallback layer) is a
        ``LabelsProvider`` over the matching user-labeled frames used.

        Args:
            batch_size: Frames per yielded ``Batch``.
            needs_gt_instances: Whether the layer consumes GT instances
                (``Predictor._needs_gt_instances()``).

        Raises:
            ValueError: If the video can't be decoded with any available plugin.
        """
        import sleap_io as sio

        self._check_readable()

        if needs_gt_instances or self.only_labeled_frames:
            # GT instances must ride along, so only user-labeled frames can
            # run. Honor the requested selection first, then intersect: an
            # excluded frame is never predicted just because it has GT.
            user = self._user_labeled()
            requested = self.frame_indices()
            lookup = requested if isinstance(requested, range) else set(requested)
            wanted = {i for i in user if i in lookup}
            if needs_gt_instances and len(wanted) < len(requested):
                logger.warning(
                    "This model uses ground-truth instances in place of a "
                    "centroid model, so it can only run on user-labeled frames: "
                    f"{len(requested) - len(wanted)} of {len(requested)} selected "
                    f"frame(s) of video {self.video_index} have no user "
                    "instances and will be skipped."
                )
            lfs = sorted(
                (
                    lf
                    for lf in self.labels.find(video=self.video)
                    if lf.frame_idx in wanted
                ),
                key=lambda lf: lf.frame_idx,
            )
            scoped = sio.Labels(
                videos=[self.video],
                skeletons=self.labels.skeletons,
                labeled_frames=lfs,
                provenance=dict(getattr(self.labels, "provenance", None) or {}),
            )
            provider = LabelsProvider(
                labels=scoped, batch_size=batch_size, only_labeled_frames=True
            )
        else:
            no_filters = not (
                self.only_suggested_frames
                or self.exclude_user_labeled
                or self.only_predicted_frames
            )
            frames = (
                None
                if no_filters and self.frames is None
                else list(self.frame_indices())
            )
            provider = VideoProvider(
                video=self.video,
                batch_size=batch_size,
                frames=frames,
                check_readable=False,
            )
        if provider.num_frames() == 0:
            logger.warning(
                f"No frames selected for video {self.video_index}: "
                + self._empty_reason(needs_gt_instances)
            )
        return provider

    def _empty_reason(self, needs_gt_instances: bool = False) -> str:
        if self.frames is not None and not self.candidate_indices(warn=False):
            return "none of the requested --frames exist in this video."
        if needs_gt_instances and not self.only_labeled_frames:
            return (
                "the model needs ground-truth instances and none of the "
                "selected frames are user-labeled."
            )
        if self.only_labeled_frames:
            return "it has no user-labeled frames in the requested range."
        if self.only_suggested_frames:
            return "it has no unlabeled suggested frames in the requested range."
        if self.only_predicted_frames:
            return "it has no predicted frames in the requested range."
        if self.exclude_user_labeled:
            return "every frame in the requested range is user-labeled."
        return "the video has no readable frames."


@attrs.define
class MultiVideoProvider:
    """Concatenate several providers, OFFSETTING per-source video indices.

    Wraps an ordered list of already-built providers (one per input source)
    and yields their batches in order, shifting each batch's
    ``video_indices`` by that source's starting global video index. Each
    sub-provider emits its own local video indices (``VideoProvider`` always
    0; a ``LabelsProvider`` over a multi-video ``.slp`` emits per-frame
    0..N-1), so adding the per-source offset attributes every frame to the
    correct video in the merged multi-video ``.slp`` — and supports both
    single-video and multi-video sources in the list (#582).

    Args:
        providers: Ordered list of per-source :class:`Provider` instances.
            Build these via ``Predictor._make_provider`` so source-type
            dispatch stays in one place.
        video_offsets: Parallel list giving each source's starting index
            into the merged ``videos`` list (i.e. the cumulative video count
            of the preceding sources). Defaults to ``0, 1, 2, ...`` (one
            video per source) when omitted.
    """

    providers: list
    video_offsets: Optional[list] = None

    def _offsets(self) -> list:
        if self.video_offsets is not None:
            return list(self.video_offsets)
        return list(range(len(self.providers)))

    def __iter__(self) -> Iterator[Batch]:
        """Yield each sub-provider's batches with its video offset applied."""
        return self._offset_batches(iter)

    def iter_pinned(
        self, device: Any, wanted: Optional[Callable[[np.ndarray], bool]] = None
    ) -> Iterator[Batch]:
        """Like iterating, with each sub-provider's ``iter_pinned`` if it has one.

        See :meth:`VideoProvider.iter_pinned`.
        """

        def batches(provider: Any) -> Iterator[Batch]:
            iter_pinned = getattr(provider, "iter_pinned", None)
            return (
                iter(provider) if iter_pinned is None else iter_pinned(device, wanted)
            )

        return self._offset_batches(batches)

    def _offset_batches(self, batches: Any) -> Iterator[Batch]:
        """Yield ``batches(provider)`` of every provider, video offsets applied."""
        offsets = self._offsets()
        for provider, offset in zip(self.providers, offsets):
            for batch in batches(provider):
                n = int(batch.images.shape[0])
                if batch.video_indices is not None:
                    local = np.asarray(batch.video_indices, dtype=np.int64)
                    vid = local + offset
                else:
                    vid = np.full(n, offset, dtype=np.int64)
                yield attrs.evolve(batch, video_indices=vid)

    def __len__(self) -> int:
        """Total batches across all sub-providers (or ``-1`` if any unknown)."""
        total = 0
        for provider in self.providers:
            n = len(provider)
            if n < 0:
                return -1
            total += n
        return total

    def num_frames(self) -> int:
        """Total frames across all sub-providers (or ``-1`` if any unknown)."""
        total = 0
        for provider in self.providers:
            n = provider.num_frames()
            if n < 0:
                return -1
            total += n
        return total

    @property
    def videos(self) -> list:
        """Merged source videos across sub-providers, in offset order (#699)."""
        merged: list = []
        for provider in self.providers:
            merged.extend(getattr(provider, "videos", None) or [])
        return merged


@attrs.define
class NumpyProvider:
    """Emit a pre-loaded tensor as one or more batches.

    Args:
        images: ``(N, ...)`` array of frames already in memory. Sliced
            into batches of ``batch_size`` along the leading dim.
        batch_size: Number of frames per yielded ``Batch``. The last
            batch may be smaller if ``N % batch_size != 0``.
        frame_indices: Optional explicit frame indices; defaults to
            ``arange(N)``.
        video_indices: Optional explicit video indices; defaults to all
            zeros (single-video assumption).

    Notes:
        Right for: real-time loops, notebook calls where frames are
        already loaded, integration tests. For video files use
        :class:`VideoProvider` and for ``.slp`` use :class:`LabelsProvider`.
    """

    images: np.ndarray | torch.Tensor
    batch_size: int = 4
    frame_indices: Optional[np.ndarray] = None
    video_indices: Optional[np.ndarray] = None

    def __attrs_post_init__(self) -> None:
        """Default per-frame metadata if the caller didn't provide any."""
        n = int(self.images.shape[0])
        if self.frame_indices is None:
            self.frame_indices = np.arange(n, dtype=np.int64)
        if self.video_indices is None:
            self.video_indices = np.zeros(n, dtype=np.int64)

    def __iter__(self) -> Iterator[Batch]:
        """Yield ``Batch``es of ``batch_size`` frames at a time."""
        n = int(self.images.shape[0])
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            chunk = self.images[start:stop]
            if isinstance(chunk, np.ndarray) and any(s < 0 for s in chunk.strides):
                chunk = np.ascontiguousarray(chunk)
            yield Batch(
                images=chunk,
                frame_indices=self.frame_indices[start:stop],
                video_indices=self.video_indices[start:stop],
            )

    def __len__(self) -> int:
        """Number of batches; ``ceil(N / batch_size)``."""
        n = int(self.images.shape[0])
        return (n + self.batch_size - 1) // self.batch_size

    def num_frames(self) -> int:
        """Total number of frames in the pre-loaded tensor."""
        return int(self.images.shape[0])
