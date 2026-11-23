"""Custom `torch.utils.data.Dataset`s for different model types."""

from sleap_nn.data.skia_augmentation import crop_and_resize_skia as crop_and_resize
from sleap_nn.data.skia_augmentation import (
    crop_and_resize_skia_window,
    crop_window_bounds,
)

import functools
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from itertools import cycle
from pathlib import Path
import torch.distributed as dist
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from omegaconf import DictConfig, ListConfig, OmegaConf
import numpy as np
from PIL import Image
from loguru import logger
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
)
from rich.console import Console
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import sleap_io as sio
from sleap_nn.config.utils import get_backbone_type_from_cfg, get_model_type_from_cfg
from sleap_nn.config.model_config import (
    BBOX_MODEL_TYPES,
    EMBEDDING_SAMPLER_KINDS,
    resolve_embedding_objective,
)
from sleap_nn.data.identity import generate_class_maps, make_class_vectors
from sleap_nn.data.instance_centroids import (
    DEFAULT_ANCHOR_FALLBACK,
    anchor_part_names,
    centroid_method_from_config,
    degrade_anchor_if_unresolved,
    generate_centroids,
    reduce_points,
)
from sleap_nn.data.instance_cropping import (
    BBoxCropSpec,
    generate_crops,
    letterbox_crops,
    points_to_crop,
    pre_crop_size,
    scale_windows,
    window_corners,
)
from sleap_nn.data.normalization import (
    convert_to_grayscale,
    convert_to_rgb,
)
from sleap_nn.data.providers import (
    MAX_OPEN_VIDEOS,
    VideoReaderLimit,
    close_video_reader,
    filter_oob_points,
    instance_points,
    located_points,
    get_max_instances,
    get_max_height_width,
    process_lf,
    process_negative_lf,
    read_video_frame,
    video_shape,
)
from sleap_nn.data.resizing import apply_pad_to_stride, apply_sizematcher, apply_resizer
from sleap_nn.data.augmentation import (
    apply_geometric_augmentation,
    apply_intensity_augmentation,
)
from sleap_nn.data.utils import (
    embedding_detections,
    get_symmetric_inds,
    superseded_predictions,
)
from sleap_nn.data.confidence_maps import generate_confmaps, generate_multiconfmaps
from sleap_nn.data.node_weights import (
    check_some_node_weighted,
    warn_nodes_never_located,
    finite_point_weights,
    get_labeled_nodes_weights,
    frame_node_weights,
    instance_node_weights,
    node_weights_active,
)
from sleap_nn.data.bboxes import (
    HULL_VERTICES,
    IGNORE_BOX_CLASS,
    bboxes_to_corners,
    clip_bboxes,
    corners_to_bboxes,
    bbox_head_categories,
    frame_bbox_arrays,
    frame_bbox_hulls,
    frame_bbox_keypoints,
    frame_user_bboxes,
    get_bbox_target_encoder,
    instance_crop_bbox,
    resolve_bbox_source,
)
from sleap_nn.architectures.detr.model import detr_keypoints_config
from sleap_nn.data.detr_augmentation import (
    detr_train_transform,
    drop_points_outside,
    mirror_order,
    multi_scale_sizes,
    resize_frame,
    zoom_out,
)
from sleap_nn.data.edge_maps import generate_edge_weights, generate_pafs
from sleap_nn.data.segmentation_maps import (
    _compute_mask_centroids,
    generate_foreground_mask,
    generate_center_heatmap,
    generate_center_offsets,
)
from sleap_nn.data.instance_cropping import (
    clip_rects,
    make_centered_bboxes,
    mask_foreground_rects,
    mask_rects_center,
    rasterize_rects,
)
from sleap_nn.data.tiling import (
    _FRAME_LRU_CAPACITY,
    _FrameLRU,
    FrameGroupedTileSampler,
    draw_tile_origin,
    extract_tile,
    frame_foreground_centers,
    generate_tile_grid,
    tile_sample_seed,
    tiling_worker_init_fn,
)
from sleap_nn.training.utils import is_distributed_initialized
from sleap_nn.config.get_config import get_aug_config

# Minimum number of samples to use parallel caching (overhead not worth it for smaller)
MIN_SAMPLES_FOR_PARALLEL_CACHING = 20

# Most of its private video copies each thread of `ParallelCacheFiller` keeps open.
_OPEN_COPIES_PER_CACHE_THREAD = 2

# `ParallelCacheFiller` gives a thread up to this many samples of a video at once
# (more for large fills; see `ParallelCacheFiller.fill_cache`).
_MIN_CACHE_RUN = 8


def _raise_cache_fill_error(
    errors: List[Tuple[int, int, str]], total_samples: int, cache_type: str
):
    """Raise a hard error summarizing frame(s) that failed to cache.

    Args:
        errors: List of (labels_idx, lf_idx, error_message) tuples for every
            frame that failed to read/cache.
        total_samples: Total number of samples that were requested to cache.
        cache_type: Either "disk" or "memory".

    Raises:
        RuntimeError: Always raised, listing up to 10 of the failures.
    """
    shown = "\n".join(
        f"  labels_idx={li}, lf_idx={lf}: {err}" for li, lf, err in errors[:10]
    )
    more = f"\n  ... and {len(errors) - 10} more" if len(errors) > 10 else ""
    raise RuntimeError(
        f"Failed to cache {len(errors)}/{total_samples} frames to {cache_type}. "
        "This usually means the source video has corrupted or unreadable "
        "frames. Try re-encoding it, e.g.:\n"
        "  ffmpeg -i your_video.mp4 -c:v libx264 -preset medium -crf 18 reencoded_video.mp4\n"
        f"Errors (showing up to 10 of {len(errors)}):\n{shown}{more}"
    )


def _cache_progress() -> Progress:
    """Return the progress bar shown while filling the image cache.

    Rendering is forced so the bar also shows when stdout is not detected as a
    terminal. Rich draws the bar itself in ASCII when the stream's encoding is not
    UTF (e.g. output redirected to a file on Windows, which defaults to cp1252),
    but its default `dots` spinner is Braille, which such a stream cannot encode,
    so the spinner falls back to ASCII too instead of raising `UnicodeEncodeError`.

    Returns:
        A transient `rich.progress.Progress` for the cache fill.
    """
    console = Console(force_terminal=True)
    spinner = "line" if console.options.ascii_only else "dots"
    return Progress(
        SpinnerColumn(spinner),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )


def _dist_failed_on_any_rank(failed: bool) -> bool:
    """Broadcast whether any rank hit `failed=True`, so every rank agrees.

    Args:
        failed: Whether the calling rank itself hit a failure.

    Returns:
        True if any rank (including this one) reported a failure.
    """
    device = "cpu"
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        device = torch.cuda.current_device()
    flag = torch.tensor([1 if failed else 0], dtype=torch.int64, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def _run_cache_fill_with_dist_sync(fill_fn):
    """Run a cache-filling callable, failing every rank together under DDP.

    Without this, a rank whose cache fill raises dies immediately while
    other ranks that succeeded proceed to the next collective op (e.g. the
    barrier after cache creation) and hang forever waiting for the now-dead
    rank. All ranks call this (even ranks that don't do any caching work
    themselves, via a no-op `fill_fn`) so they all reach the same
    synchronization point and either all proceed or all raise.

    Args:
        fill_fn: Zero-argument callable that performs this rank's share of
            the cache fill (or nothing, for a rank that isn't responsible
            for filling the cache).

    Raises:
        The original exception from `fill_fn` (on the rank where it failed),
        or a RuntimeError (on ranks where it succeeded but another rank
        failed), or nothing if every rank succeeded.
    """
    error = None
    try:
        fill_fn()
    except Exception as e:
        error = e

    if is_distributed_initialized():
        if _dist_failed_on_any_rank(error is not None):
            if error is not None:
                raise error
            raise RuntimeError(
                "Aborting: image caching failed on another rank. See that "
                "rank's log for the underlying error."
            )
    elif error is not None:
        raise error


def _samples_by_video(
    labels: List[sio.Labels], samples: List[Dict]
) -> Tuple[List[int], List[sio.Video]]:
    """The order to cache ``samples`` in, one video after the other, and their videos.

    Videos come in the order of their first sample, and the samples of a video by
    frame index (ties keep their order). Returns the sample positions in that order
    and the video of each sample (by position).
    """
    rank: Dict[int, int] = {}
    videos, keys = [], []
    for sample in samples:
        labels_idx = sample["labels_idx"]
        if sample.get("is_negative", False):
            video = labels[labels_idx].videos[sample["video_idx"]]
            frame_idx = sample["frame_idx"]
        else:
            lf = labels[labels_idx][sample["lf_idx"]]
            video, frame_idx = lf.video, lf.frame_idx
        videos.append(video)
        keys.append((rank.setdefault(id(video), len(rank)), frame_idx))
    order = sorted(range(len(samples)), key=keys.__getitem__)
    return order, videos


def _video_runs(order: List[int], videos: List[sio.Video], size: int) -> List[List]:
    """Split ``order`` into runs of at most ``size`` samples of one video each."""
    runs: List[List[int]] = []
    for i in order:
        run = runs[-1] if runs else None
        if run is not None and len(run) < size and videos[run[-1]] is videos[i]:
            run.append(i)
        else:
            runs.append([i])
    return runs


class ParallelCacheFiller:
    """Parallel implementation of image caching using thread-local video copies.

    This class uses ThreadPoolExecutor to parallelize I/O-bound operations when
    caching images to disk or memory. Each worker thread gets its own copy of
    video objects to ensure thread safety.

    The samples are read in runs of one video (see `_samples_by_video`), so a thread
    reads a video's frames together and few threads open each video. Each thread
    keeps at most `_OPEN_COPIES_PER_CACHE_THREAD` of its copies open (the least
    recently used is closed first), and every copy is closed when the fill ends.

    Attributes:
        labels: List of sio.Labels objects containing the data.
        lf_idx_list: List of dictionaries with labeled frame indices.
        cache_type: Either "disk" or "memory".
        cache_path: Path to save cached images (for disk caching).
        num_workers: Number of worker threads.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        lf_idx_list: List[Dict],
        cache_type: str,
        cache_path: Optional[Path] = None,
        num_workers: int = 4,
    ):
        """Initialize the parallel cache filler.

        Args:
            labels: List of sio.Labels objects.
            lf_idx_list: List of sample dictionaries with frame indices.
            cache_type: Either "disk" or "memory".
            cache_path: Path for disk caching.
            num_workers: Number of worker threads.
        """
        self.labels = labels
        self.lf_idx_list = lf_idx_list
        self.cache_type = cache_type
        self.cache_path = cache_path
        self.num_workers = num_workers

        self.cache: Dict = {}
        self._cache_lock = threading.Lock()
        self._local = threading.local()
        self._video_info: Dict = {}
        # One `VideoReaderLimit` per thread, over that thread's video copies.
        self._copy_limits: List[VideoReaderLimit] = []

        # Prepare video copies for thread-local access
        self._prepare_video_copies()

    def _prepare_video_copies(self):
        """Close original videos and prepare for thread-local copies."""
        for label in self.labels:
            for video in label.videos:
                vid_id = id(video)
                if vid_id not in self._video_info:
                    # Store original state
                    original_open_backend = video.open_backend

                    # Close the video backend
                    video.close()
                    video.open_backend = False

                    self._video_info[vid_id] = {
                        "video": video,
                        "original_open_backend": original_open_backend,
                    }

    def _get_thread_local_video(self, video: sio.Video) -> sio.Video:
        """Get or create a thread-local video copy.

        Args:
            video: The original video object.

        Returns:
            A thread-local copy of the video that is safe to use.
        """
        vid_id = id(video)

        if not hasattr(self._local, "videos"):
            self._local.videos = {}

        if vid_id not in self._local.videos:
            # Create a thread-local copy
            video_copy = deepcopy(video)
            video_copy.open_backend = True
            try:
                # A backend, so that `_copy_limit` can close its reader. Opening the
                # backend reads nothing; a video that cannot be opened fails on read.
                video_copy.open()
            except Exception:
                pass
            self._local.videos[vid_id] = video_copy

        video_copy = self._local.videos[vid_id]
        self._copy_limit().use(video_copy)
        return video_copy

    def _copy_limit(self) -> VideoReaderLimit:
        """The calling thread's limit on its open video copies."""
        limit = getattr(self._local, "limit", None)
        if limit is None:
            limit = self._local.limit = VideoReaderLimit(_OPEN_COPIES_PER_CACHE_THREAD)
            with self._cache_lock:
                self._copy_limits.append(limit)
        return limit

    def _close_copies(self) -> None:
        """Close every video copy still open, once no thread reads them."""
        for limit in self._copy_limits:
            limit.close()

    def _process_sample(
        self, sample: Dict
    ) -> Tuple[int, int, Optional[np.ndarray], Optional[str]]:
        """Process a single sample (read image, optionally save/cache).

        Args:
            sample: Dictionary with labels_idx, lf_idx, etc.

        Returns:
            Tuple of (labels_idx, lf_idx, image_or_none, error_or_none).
        """
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]

        try:
            if sample.get("is_negative", False):
                # Negative frames: read directly from video by index
                video_idx = sample["video_idx"]
                frame_idx = sample["frame_idx"]
                video = self._get_thread_local_video(
                    self.labels[labels_idx].videos[video_idx]
                )
                img = video[frame_idx]
            else:
                # Positive frames: read from labeled frame
                lf = self.labels[labels_idx][lf_idx]
                video = self._get_thread_local_video(lf.video)
                img = video[lf.frame_idx]

            if img.shape[-1] == 1:
                img = np.squeeze(img)

            if self.cache_type == "disk":
                f_name = self.cache_path / f"sample_{labels_idx}_{lf_idx}.jpg"
                Image.fromarray(img).save(str(f_name), format="JPEG")
                return labels_idx, lf_idx, None, None
            elif self.cache_type == "memory":
                return labels_idx, lf_idx, img, None

        except Exception as e:
            return labels_idx, lf_idx, None, f"{type(e).__name__}: {str(e)}"

    def _process_run(self, run: List[int]) -> List[Tuple]:
        """`_process_sample` for the samples at the positions in ``run``, in order."""
        return [self._process_sample(self.lf_idx_list[i]) for i in run]

    def fill_cache(
        self, progress_callback=None
    ) -> Tuple[Dict, List[Tuple[int, int, str]]]:
        """Fill the cache in parallel.

        Args:
            progress_callback: Optional callback(completed_count), called once per
                sample.

        Returns:
            Tuple of (cache_dict, list_of_errors).
        """
        errors = []
        completed = 0

        order, videos = _samples_by_video(self.labels, self.lf_idx_list)
        # A run is read by one thread, which opens its copy of the video once. Up
        # to `_MIN_CACHE_RUN` samples of a video stay in one run (opening a copy
        # costs more than reading a few frames); longer videos are split so that
        # the threads share them (even a single video) and stay busy to the end.
        size = max(
            _MIN_CACHE_RUN, math.ceil(len(order) / (8 * max(1, self.num_workers)))
        )
        runs = _video_runs(order, videos, size)
        try:
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = [executor.submit(self._process_run, run) for run in runs]
                try:
                    for future in as_completed(futures):
                        for labels_idx, lf_idx, img, error in future.result():
                            if error:
                                errors.append((labels_idx, lf_idx, error))
                            elif self.cache_type == "memory" and img is not None:
                                with self._cache_lock:
                                    self.cache[(labels_idx, lf_idx)] = img

                            completed += 1
                            if progress_callback:
                                progress_callback(completed)
                finally:
                    for future in futures:
                        future.cancel()
        finally:
            # The threads are done: close their copies, then restore the videos.
            self._close_copies()
            self._restore_videos()

        return self.cache, errors

    def _restore_videos(self):
        """Restore original video states after caching is complete."""
        for vid_info in self._video_info.values():
            video = vid_info["video"]
            video.open_backend = vid_info["original_open_backend"]
            if video.open_backend:
                try:
                    video.open()
                except Exception:
                    pass


class SampleTable:
    """A read-only list of sample dicts stored as a few numpy arrays.

    A dataset's sample list as Python dicts is millions of small objects for a
    large dataset. A forked dataloader worker shares them with its parent
    copy-on-write, but reading an object writes its reference count, so every
    sample a worker reads copies that object's memory page into the worker. Over
    many shuffled epochs each persistent worker ends up with its own copy of the
    whole list (Objects365 + Open Images: ~1 GB per worker per epoch, which ran a
    4-GPU x 16-worker run out of host memory). Here each key is one array, read
    without touching per-sample objects. A key's storage follows from the types of
    its values:

    - bools, ints or floats, optionally mixed with strings or ``None`` (e.g. a
      negative frame's ``"neg_..."`` ``lf_idx``): one array, plus the indices and
      fixed-width bytes of those other values;
    - arrays of one dtype and trailing shape (e.g. boxes): concatenated along the
      first axis, with row offsets;
    - strings (``None`` allowed): one fixed-width UTF-8 bytes array;
    - all ``None``: no storage;
    - anything else: an object array. Its values are returned as stored (shared
      with the table and the other workers), so this kind does not avoid the
      copies and is only a fallback.

    ``table[i]`` builds a new dict whose arrays are copies, so nothing written to a
    sample's arrays reaches the table.

    Attributes:
        columns: Key -> ``(kind, data)``, in the samples' key order.
    """

    # Scalar column types, most specific first (bool is an int subclass).
    _scalar_types = (
        ((bool, np.bool_), bool),
        ((int, np.integer), np.int64),
        ((float, np.floating), np.float64),
    )

    def __init__(self, columns: Dict[str, Tuple[str, Any]], length: int):
        """Initialize from columns built by :meth:`from_dicts`."""
        self.columns = columns
        self._len = length

    @classmethod
    def from_dicts(cls, samples: List[Dict]) -> "SampleTable":
        """Build a table from sample dicts that all have the same keys."""
        keys = list(samples[0]) if samples else []
        key_set = set(keys)
        for i, sample in enumerate(samples):
            if sample.keys() != key_set:
                raise ValueError(
                    f"Sample {i} has keys {sorted(sample)}, but sample 0 has "
                    f"{sorted(keys)}; every sample needs the same keys."
                )
        columns = {key: cls._column([s[key] for s in samples]) for key in keys}
        return cls(columns, len(samples))

    @staticmethod
    def _strings(values: List[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Strings (or ``None``) as ``(fixed-width bytes, is-not-None)`` arrays."""
        encoded = [b"" if v is None else os.fsencode(v) for v in values]
        valid = np.array([v is not None for v in values], dtype=bool)
        return np.array(encoded, dtype=bytes), valid

    @classmethod
    def _column(cls, values: List[Any]) -> Tuple[str, Any]:
        """The ``(kind, data)`` storage of one key's values."""
        if all(v is None for v in values):
            return "none", None
        if all(v is None or isinstance(v, str) for v in values):
            return "str", cls._strings(values)
        if all(isinstance(v, np.ndarray) and v.ndim >= 1 for v in values):
            if len({(v.dtype, v.shape[1:]) for v in values}) == 1:
                offsets = np.zeros(len(values) + 1, dtype=np.int64)
                np.cumsum([len(v) for v in values], out=offsets[1:])
                return "ragged", (np.concatenate(values), offsets)
        for types, dtype in cls._scalar_types:
            typed = [
                isinstance(v, types) and (dtype is bool or not isinstance(v, bool))
                for v in values
            ]
            others = [i for i, t in enumerate(typed) if not t]
            if len(others) < len(values) and all(
                values[i] is None or isinstance(values[i], str) for i in others
            ):
                array = np.array(
                    [v if t else 0 for v, t in zip(values, typed)], dtype=dtype
                )
                other_idx = np.array(others, dtype=np.int64)
                return "scalar", (
                    array,
                    other_idx,
                    cls._strings([values[i] for i in others]),
                )
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return "object", array

    def column(self, key: str) -> np.ndarray:
        """All values of a scalar key as one array (other values read as 0)."""
        kind, data = self.columns[key]
        if kind != "scalar":
            raise ValueError(f"Column {key!r} is {kind}, not scalar.")
        return data[0]

    def __len__(self) -> int:
        """Number of samples."""
        return self._len

    def __getitem__(self, index: int) -> Dict:
        """A new dict of sample ``index``."""
        index = int(index)
        if index < 0:
            index += self._len
        if not 0 <= index < self._len:
            raise IndexError(f"Sample {index} out of range ({self._len}).")
        sample = {}
        for key, (kind, data) in self.columns.items():
            if kind == "none":
                sample[key] = None
            elif kind == "scalar":
                array, other_idx, (encoded, valid) = data
                j = int(np.searchsorted(other_idx, index))
                if j < len(other_idx) and other_idx[j] == index:
                    sample[key] = os.fsdecode(encoded[j]) if valid[j] else None
                else:
                    sample[key] = array[index].item()
            elif kind == "ragged":
                array, offsets = data
                sample[key] = array[offsets[index] : offsets[index + 1]].copy()
            elif kind == "str":
                encoded, valid = data
                sample[key] = os.fsdecode(encoded[index]) if valid[index] else None
            else:
                sample[key] = data[index]
        return sample

    def __iter__(self) -> Iterator[Dict]:
        """Iterate over new sample dicts."""
        for i in range(self._len):
            yield self[i]


def _file_scale_source(labels: Optional[sio.Labels]) -> str:
    """The labels file a ``file_scales`` key is matched against.

    ``provenance["filename"]``, or for a train/val split of a file (which sleap-io
    records under ``"source_labels"`` instead) the file it was split from. Empty
    when the labels were not loaded from a file.
    """
    prov = (labels.provenance or {}) if labels is not None else {}
    return str(prov.get("filename") or prov.get("source_labels") or "")


def file_scale_keys(labels: Optional[sio.Labels]) -> List[str]:
    """The names a ``file_scales`` key may give for a labels file.

    Its path, its file name, and its file name up to the first ``"."``, from
    :func:`_file_scale_source` (empty when the labels were not loaded from a file).
    """
    filename = _file_scale_source(labels)
    if not filename:
        return []
    name = Path(filename).name
    return list(dict.fromkeys([filename, name, name.split(".")[0]]))


def resolve_file_scales(
    labels: List[sio.Labels], file_scales: Optional[Dict[str, float]]
) -> Optional[List[float]]:
    """One input scale per labels file from ``file_scales`` (experimental).

    Args:
        labels: The dataset's labels files.
        file_scales: ``{file name: scale}`` (see :func:`file_scale_keys`), or
            ``None``.

    Returns:
        A scale per file (``1.0`` for files not listed), or ``None`` without
        ``file_scales``.
    """
    if not file_scales:
        return None
    scales = dict(file_scales)
    out = []
    for lb in labels:
        hits = [k for k in file_scale_keys(lb) if k in scales]
        out.append(float(scales[hits[0]]) if hits else 1.0)
    logger.info(
        "Per-file input scales: "
        + ", ".join(
            f"{(file_scale_keys(lb) or [str(i)])[-1]}={sc:g}"
            for i, (lb, sc) in enumerate(zip(labels, out))
        )
    )
    return out


def check_file_scales(
    file_scales: Optional[Dict[str, float]], *labels_lists: List[sio.Labels]
) -> None:
    """Refuse ``file_scales`` keys that match no labels file, or several files.

    Raises:
        ValueError: If a key names no file of ``labels_lists``, or names
            (by file name, or file name up to the first ``"."``) more than one
            distinct file.
    """
    if not file_scales:
        return
    labels = [lb for lbs in labels_lists for lb in lbs or []]
    unknown, ambiguous = [], {}
    for key in file_scales:
        files = {_file_scale_source(lb) for lb in labels if key in file_scale_keys(lb)}
        if not files:
            unknown.append(key)
        elif len(files) > 1:
            ambiguous[key] = sorted(files)
    if unknown:
        raise ValueError(
            f"preprocessing.file_scales names {sorted(unknown)}, which match no "
            "training or validation file (keys match a file by its path, its file "
            "name, or its file name up to the first '.')."
        )
    if ambiguous:
        raise ValueError(
            "preprocessing.file_scales keys match more than one file: "
            + "; ".join(f"{k!r} -> {v}" for k, v in ambiguous.items())
            + ". Use the file's path or full file name."
        )


def check_chirality_no_swap_files(
    names: Optional[Sequence[str]], *labels_lists: List[sio.Labels]
) -> None:
    """Refuse ``chirality_no_swap_files`` entries that match no file, or several.

    Entries match files as ``file_scales`` keys do (:func:`file_scale_keys`).

    Raises:
        ValueError: If an entry names no file of ``labels_lists``, or names (by
            file name, or file name up to the first ``"."``) more than one
            distinct file.
    """
    if not names:
        return
    labels = [lb for lbs in labels_lists for lb in lbs or []]
    unknown, ambiguous = [], {}
    for key in names:
        files = {_file_scale_source(lb) for lb in labels if key in file_scale_keys(lb)}
        if not files:
            unknown.append(key)
        elif len(files) > 1:
            ambiguous[key] = sorted(files)
    if unknown:
        raise ValueError(
            f"preprocessing.chirality_no_swap_files names {sorted(unknown)}, which "
            "match no training or validation file (entries match a file by its "
            "path, its file name, or its file name up to the first '.')."
        )
    if ambiguous:
        raise ValueError(
            "preprocessing.chirality_no_swap_files entries match more than one "
            "file: "
            + "; ".join(f"{k!r} -> {v}" for k, v in ambiguous.items())
            + ". Use the file's path or full file name."
        )


def resolve_chirality_no_swap(
    labels: List[sio.Labels], names: Optional[Sequence[str]]
) -> Optional[List[bool]]:
    """Per labels file, whether it is exempt from the view-factored swap.

    Args:
        labels: The dataset's labels files.
        names: ``data_config.preprocessing.chirality_no_swap_files`` (matched by
            :func:`file_scale_keys`), or ``None``.

    Returns:
        One flag per file, or ``None`` without ``names`` (the datasets then add
        no ``chirality_no_swap`` key to their samples).
    """
    if not names:
        return None
    keys = set(names)
    out = [any(k in keys for k in file_scale_keys(lb)) for lb in labels]
    logger.info(
        "Files exempt from the view-factored left/right swap: "
        + (
            ", ".join(
                (file_scale_keys(lb) or [str(i)])[-1]
                for i, (lb, ex) in enumerate(zip(labels, out))
                if ex
            )
            or "none"
        )
        + f" ({sum(out)} of {len(out)})"
    )
    return out


def check_probpose_vis_ignore_files(
    names: Optional[Sequence[str]], *labels_lists: List[sio.Labels]
) -> None:
    """Refuse ``probpose_vis_ignore_files`` entries that match no file, or several."""
    if not names:
        return
    labels = [lb for lbs in labels_lists for lb in lbs or []]
    unknown, ambiguous = [], {}
    for key in names:
        files = {_file_scale_source(lb) for lb in labels if key in file_scale_keys(lb)}
        if not files:
            unknown.append(key)
        elif len(files) > 1:
            ambiguous[key] = sorted(files)
    if unknown:
        raise ValueError(
            f"preprocessing.probpose_vis_ignore_files names {sorted(unknown)}, which "
            "match no training or validation file (entries match a file by its "
            "path, its file name, or its file name up to the first '.')."
        )
    if ambiguous:
        raise ValueError(
            "preprocessing.probpose_vis_ignore_files entries match more than one "
            "file: "
            + "; ".join(f"{k!r} -> {v}" for k, v in ambiguous.items())
            + ". Use the file's path or full file name."
        )


def resolve_probpose_vis_ignore(
    labels: List[sio.Labels], names: Optional[Sequence[str]]
) -> Optional[List[bool]]:
    """Per labels file, whether ProbPose channel 1 (visible) supervision is masked."""
    if not names:
        return None
    keys = set(names)
    out = [any(k in keys for k in file_scale_keys(lb)) for lb in labels]
    logger.info(
        "Files exempt from ProbPose channel-1 (visible) supervision: "
        + (
            ", ".join(
                (file_scale_keys(lb) or [str(i)])[-1]
                for i, (lb, ex) in enumerate(zip(labels, out))
                if ex
            )
            or "none"
        )
        + f" ({sum(out)} of {len(out)})"
    )
    return out


def _check_chirality_no_swap_config(config: DictConfig, model_type: str) -> None:
    """Refuse ``chirality_no_swap_files`` where nothing would read it.

    Raises:
        ValueError: If it is set for a model type other than
            ``centered_instance``, or without ``chirality_view_factored``.
    """
    if model_type != "centered_instance":
        raise ValueError(
            "preprocessing.chirality_no_swap_files is supported for the "
            f"centered_instance model type only, not {model_type!r}."
        )
    if not OmegaConf.select(
        config,
        "model_config.head_configs.centered_instance.confmaps."
        "chirality_view_factored",
        default=False,
    ):
        raise ValueError(
            "preprocessing.chirality_no_swap_files exempts files from the "
            "view-factored left/right swap; it needs "
            "head_configs.centered_instance.confmaps.chirality_view_factored: true."
        )


def _check_warp_only_options(config: DictConfig, model_type: str) -> None:
    """Refuse warp-pipeline-only options where nothing would read them.

    ``data_config.supervise_occluded_exclude_nodes`` and
    ``data_config.preprocessing.probpose_vis_ignore_files`` are read by the
    ``crop_pipeline="warp"`` centered-instance dataset only; the latter also
    needs a ProbPose head.

    Raises:
        ValueError: If either is set where it would be silently ignored.
    """
    is_warp = (
        model_type == "centered_instance"
        and OmegaConf.select(
            config, "data_config.preprocessing.crop_pipeline", default="legacy"
        )
        == "warp"
    )
    if (
        OmegaConf.select(
            config, "data_config.supervise_occluded_exclude_nodes", default=None
        )
        and not is_warp
    ):
        raise ValueError(
            "data_config.supervise_occluded_exclude_nodes is supported for the "
            "centered_instance model type with preprocessing.crop_pipeline='warp' "
            f"only (model type {model_type!r})."
        )
    if OmegaConf.select(
        config, "data_config.preprocessing.probpose_vis_ignore_files", default=None
    ):
        if not is_warp:
            raise ValueError(
                "preprocessing.probpose_vis_ignore_files is supported for the "
                "centered_instance model type with preprocessing.crop_pipeline="
                f"'warp' only (model type {model_type!r})."
            )
        if not OmegaConf.select(
            config,
            "model_config.head_configs.centered_instance.confmaps.probpose_head",
            default=False,
        ):
            raise ValueError(
                "preprocessing.probpose_vis_ignore_files masks the ProbPose "
                "'visible' target; it needs "
                "head_configs.centered_instance.confmaps.probpose_head: true."
            )


class BaseDataset(Dataset):
    """Base class for custom torch Datasets.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        parallel_caching: If True, use parallel processing for caching (faster for large datasets). Default: True.
        cache_workers: Number of worker threads for parallel caching. If 0, uses min(4, cpu_count). Default: 0.
        node_loss_mask: Emit per-node loss weights (`node_weights`, shape `(1, n_nodes)`)
            when they can differ from 1 (see `sleap_nn.data.node_weights`). Only the
            single-instance, centered-instance and bottom-up datasets use it (and
            default it to True). Default: False.
        unlabeled_points: `"absent"` trains points with no location as absent (weight
            1); `"ignore"` gives them weight 0. Default: `"absent"`.
        supervise_occluded: Train labeled-but-occluded points (sleap-io >= 0.10
            occluded estimates) at their estimated coordinates; `False` gives them
            weight 0. Default: True.
        file_scales: Experimental: one input scale per labels file,
            `{file name: scale}` (see `PreprocessingConfig.file_scales` and
            :func:`resolve_file_scales`). Each frame is resized by its file's scale,
            then padded, not stretched, to `max_hw` (shrunk only if still larger).
            Used by the single-instance, centroid and bottom-up datasets. Default:
            None (no per-file scale).
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    # Subclasses set this True to keep frames that carry user centroid
    # annotations but no pose instances (pure-centroid seeding). Class-level so
    # it is resolved during `__init__` -> `_get_lf_idx_list`, before subclass
    # instance attributes are assigned. Only `CentroidDataset` opts in; every
    # other dataset keeps requiring a pose instance per frame.
    _include_centroid_only_frames: bool = False

    # Whether flip augmentation needs the skeleton's left/right symmetries to keep
    # labels correct. Datasets whose targets are mirror-invariant (bounding boxes)
    # set this False so a skeleton-less dataset does not warn about flipping.
    _flip_needs_symmetries: bool = True

    def __init__(
        self,
        labels: List[sio.Labels],
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        tiling: Optional[Union[DictConfig, Any]] = None,
        output_stride: Optional[int] = None,
        base_seed: int = 0,
        node_loss_mask: bool = False,
        unlabeled_points: str = "absent",
        supervise_occluded: bool = True,
        file_scales: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__()
        self.user_instances_only = user_instances_only
        #: Number of labels files (the groups of ``trainer_config.balanced_sampler``).
        self.num_files = len(labels)
        #: Per labels file input scale, or ``None`` (experimental ``file_scales``).
        self.file_scales = resolve_file_scales(labels, file_scales)
        # Per-node loss weights (see `sleap_nn.data.node_weights`). Only the
        # confmap datasets that emit them turn `node_loss_mask` on, and they emit
        # the `node_weights` sample key only when weights can differ from 1, so
        # fully labeled datasets under the defaults keep their exact sample dicts.
        self.unlabeled_points = unlabeled_points
        self.supervise_occluded = supervise_occluded
        self.emit_node_weights = node_weights_active(
            labels,
            node_loss_mask=node_loss_mask,
            unlabeled_points=unlabeled_points,
            supervise_occluded=supervise_occluded,
        )
        # One (n_nodes,) mask per labels file from provenance["labeled_nodes"].
        self.file_node_weights = (
            [
                (
                    get_labeled_nodes_weights(x)
                    if x is not None and x.skeletons
                    else None
                )
                for x in labels
            ]
            if self.emit_node_weights
            else None
        )
        self.use_negative_frames = use_negative_frames
        self.ensure_rgb = ensure_rgb
        self.ensure_grayscale = ensure_grayscale

        # --- Tiling awareness (Phase A) -------------------------------------
        # When a non-None, enabled tiling config is passed, the dataset switches
        # into tiled mode: the sizematcher step in `_apply_common_preprocessing`
        # is replaced by a per-tile slice (`extract_tile`) and subclasses emit
        # one (frame, tile-slot) sample per tile. When tiling is None/disabled
        # everything below stays inert and the dataset is byte-identical to
        # before (the regression guarantee).
        self.tiling = tiling
        self.tiling_enabled = tiling is not None and bool(
            getattr(tiling, "enabled", False)
        )
        self.base_seed = base_seed
        if self.tiling_enabled:
            self.tile_size = int(tiling.tile_size)
            self.overlap = int(tiling.overlap)
            # BaseDataset has no head; the head output stride is passed in by the
            # subclass so the tile grid can snap to the prediction grid.
            self.output_stride = int(output_stride) if output_stride is not None else 1
            self.tile_sampling = tiling.sampling
            self.min_overlap_fraction = float(tiling.min_overlap_fraction)
            self.tile_fg_fraction = float(tiling.tile_fg_fraction)
            self.center_jitter = float(tiling.center_jitter)
            self.min_visible_keypoints = int(tiling.min_visible_keypoints)
            self.samples_per_frame = int(tiling.samples_per_frame or 1)
            # Epoch counter in shared memory so persistent/spawned workers see the
            # main-process epoch updates (they never observe plain attribute writes).
            self._epoch = torch.zeros((), dtype=torch.long).share_memory_()

        # Handle intensity augmentation
        if intensity_aug is not None:
            if not isinstance(intensity_aug, DictConfig):
                intensity_aug = get_aug_config(intensity_aug=intensity_aug)
                config = OmegaConf.structured(intensity_aug)
                OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
                intensity_aug = DictConfig(config.intensity)
        self.intensity_aug = intensity_aug

        # Handle geometric augmentation
        if geometric_aug is not None:
            if not isinstance(geometric_aug, DictConfig):
                geometric_aug = get_aug_config(geometric_aug=geometric_aug)
                config = OmegaConf.structured(geometric_aug)
                OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
                geometric_aug = DictConfig(config.geometric)
        self.geometric_aug = geometric_aug
        self.curr_idx = 0
        self.max_stride = max_stride
        self.scale = scale
        self.apply_aug = apply_aug
        self.max_hw = max_hw
        self.rank = rank
        self.max_instances = 0
        for x in labels:
            max_instances = get_max_instances(x) if x else None

            if max_instances > self.max_instances:
                self.max_instances = max_instances

        # Store num_nodes for negative frame generation. Guard against mask-only
        # labels (e.g. instance segmentation) that may carry no skeleton.
        self.num_nodes = (
            len(labels[0].skeletons[0].nodes) if labels and labels[0].skeletons else 0
        )

        # Resolve symmetric node-index pairs once for flip augmentation. After
        # mirroring an image, left/right symmetric parts must be swapped to keep
        # labels correct. Read from the raw skeleton (version-proof; see
        # `get_symmetric_inds`).
        self.symmetric_inds = (
            get_symmetric_inds(labels[0].skeletons[0])
            if labels and labels[0].skeletons
            else []
        )
        # Warn about the silent correctness footgun: flipping a left/right
        # asymmetric skeleton without symmetries teaches the model wrong labels.
        flip_p = (
            self.geometric_aug.get("flip_p", 0.0)
            if self.geometric_aug is not None
            else 0.0
        )
        if (
            self.apply_aug
            and flip_p
            and flip_p > 0
            and not self.symmetric_inds
            and self._flip_needs_symmetries
        ):
            logger.warning(
                "Flip augmentation is enabled (flip_p > 0) but the skeleton has no "
                "symmetries. Flipping will not swap any nodes, which is only correct "
                "if the labeled animal is truly left/right symmetric. Add symmetry "
                "pairs to the skeleton to fix this."
            )

        self.cache_img = cache_img
        self.cache_img_path = cache_img_path
        self.use_existing_imgs = use_existing_imgs
        self.parallel_caching = parallel_caching
        self.cache_workers = cache_workers
        if self.cache_img is not None and "disk" in self.cache_img:
            if self.cache_img_path is None:
                self.cache_img_path = "."
            path = (
                Path(self.cache_img_path)
                if isinstance(self.cache_img_path, str)
                else self.cache_img_path
            )
            if not path.is_dir():
                path.mkdir(parents=True, exist_ok=True)

        self.lf_idx_list = self._get_lf_idx_list(labels)

        # Fail fast with an actionable message when no frame yields a training
        # sample. Otherwise the empty dataset surfaces much later as a cryptic
        # ``IndexError: list index out of range`` the first time ``dataset[0]``
        # is accessed (e.g. the trainer's "Input image shape" log line).
        if not self.lf_idx_list:
            n_frames = sum(len(label) for label in labels)
            raise ValueError(
                f"{type(self).__name__} has no training samples: none of the "
                f"{n_frames} labeled frame(s) in the provided labels contain "
                "user-labeled data usable by this model. Predicted instances "
                "and suggestion frames are not used as training targets (nor "
                "are standalone centroid annotations, except by centroid "
                "models). Verify that the .slp file passed for training "
                "contains user-labeled instances."
            )

        self.labels_list = None
        #: Bounds the videos kept open while streaming (see `_read_video_frame`).
        self.video_limit = VideoReaderLimit(MAX_OPEN_VIDEOS)
        # this is to ensure that the labels are not passed to the multiprocessing pool when caching is enabled
        # (h5py objects can't be pickled error with num_workers > 0) in mac and windows
        if self.cache_img is None:
            self.labels_list = labels

        self.transform_to_pil = T.ToPILImage()
        self.transform_pil_to_tensor = T.ToTensor()
        self.cache = {}

        if self.cache_img is not None:
            if self.cache_img == "memory":
                # Every rank fills its own in-memory cache independently; sync
                # so one rank's failure aborts all ranks instead of leaving
                # survivors to hang at a later collective op.
                _run_cache_fill_with_dist_sync(
                    lambda: self._fill_cache(
                        labels,
                        parallel=self.parallel_caching,
                        num_workers=self.cache_workers,
                    )
                )
            elif self.cache_img == "disk" and not self.use_existing_imgs:
                is_cache_writer = self.rank is None or self.rank == -1 or self.rank == 0
                _run_cache_fill_with_dist_sync(
                    (
                        lambda: self._fill_cache(
                            labels,
                            parallel=self.parallel_caching,
                            num_workers=self.cache_workers,
                        )
                    )
                    if is_cache_writer
                    else (lambda: None)
                )
                # Synchronize all ranks after cache creation
                if is_distributed_initialized():
                    dist.barrier()

    @property
    def labels_idx(self) -> np.ndarray:
        """The labels file of every sample (for the balanced per-file sampler)."""
        return np.array(
            [sample["labels_idx"] for sample in self.lf_idx_list], dtype=np.int64
        )

    def _apply_file_scale(self, sample: Dict, labels_idx: int) -> Dict:
        """Resize a frame sample by its file's scale and pad it to ``max_hw``.

        Experimental ``file_scales``: the frame is resized by its file's scale,
        then padded (not stretched) to ``max_hw``, and shrunk only if it is still
        larger. ``sample["eff_scale"]`` is the product, so predictions map back to
        the original frame. Leaves the sample alone without ``file_scales``.
        """
        if self.file_scales is None:
            return sample
        file_scale = self.file_scales[labels_idx]
        if file_scale != 1.0:
            sample["image"], sample["instances"] = apply_resizer(
                sample["image"], sample["instances"], scale=file_scale
            )
        sample["image"], fit = apply_sizematcher(
            sample["image"],
            max_height=self.max_hw[0],
            max_width=self.max_hw[1],
            upscale=False,
        )
        sample["instances"] = sample["instances"] * fit
        sample["eff_scale"] = torch.tensor(file_scale * fit, dtype=torch.float32)
        return sample

    @staticmethod
    def _extract_user_centroid_xy(
        lf: sio.LabeledFrame,
    ) -> Optional[List[List[float]]]:
        """Return a frame's user-annotated centroids as ``[[x, y], ...]`` or None.

        First-class centroid annotations (``sio.UserCentroid`` on
        ``LabeledFrame.centroids``) are the preferred confmap target for
        centroid-model training. Predicted centroids (``is_predicted=True``)
        and entries with NaN coordinates are skipped. Returns None when the
        frame carries no usable user centroids, or when the installed sleap-io
        predates first-class centroids (no ``.centroids`` attribute).

        Coordinates are pulled as plain Python floats here (at index-build time)
        so they pickle cheaply to caching workers, mirroring why ``instances``
        is only carried when caching (h5py-backed objects don't pickle).
        """
        centroids = getattr(lf, "centroids", None)
        if not centroids:
            return None
        xy: List[List[float]] = []
        for c in centroids:
            if getattr(c, "is_predicted", False):
                continue
            x = float(getattr(c, "x", float("nan")))
            y = float(getattr(c, "y", float("nan")))
            if math.isnan(x) or math.isnan(y):
                continue
            xy.append([x, y])
        return xy if xy else None

    def _instance_node_weights(
        self,
        labels_idx: int,
        instance: Optional[sio.Instance] = None,
        points: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[np.ndarray]]:
        """Per-node loss weights ``(1, n_nodes)`` of a sample, before augmentation.

        Returns ``(None, points)`` when the dataset emits no weights. Otherwise
        starts from the file's ``provenance["labeled_nodes"]`` mask and, given an
        ``instance`` and its ``points``, combines it with per-point ``labeled``
        flags (when sleap-io exposes them) under the ``supervise_occluded``
        policy, which may restore estimated coordinates of occluded points in the
        returned ``points``. Frame-level datasets pass no instance (file mask only).
        """
        if not self.emit_node_weights:
            return None, points
        w = self.file_node_weights[labels_idx]
        if w is None:
            w = np.ones(self.num_nodes, dtype=np.float32)
        if instance is not None:
            w, points = instance_node_weights(
                instance, w, points, supervise_occluded=self.supervise_occluded
            )
        return torch.from_numpy(np.asarray(w, dtype=np.float32))[None], points

    def _frame_node_weights(
        self, labels_idx: int, instances: List[sio.Instance]
    ) -> Optional[torch.Tensor]:
        """Per-node loss weights ``(1, n_nodes)`` of a frame-level sample.

        For confmaps with one channel per node for the whole frame (single-instance,
        bottom-up): the file mask times, per node, the maximum over ``instances``
        (the ones `process_lf` kept) of their ``labeled | visible`` flags, so a
        node gets weight 0 only when every instance is unlabeled there. ``None``
        when the dataset emits no weights.
        """
        if not self.emit_node_weights:
            return None
        w = self.file_node_weights[labels_idx]
        if w is None:
            w = np.ones(self.num_nodes, dtype=np.float32)
        w = frame_node_weights(w, instances, supervise_occluded=self.supervise_occluded)
        return torch.from_numpy(np.asarray(w, dtype=np.float32))[None]

    def _finalize_node_weights(
        self,
        node_weights: Optional[torch.Tensor],
        points: torch.Tensor,
        img_hw: Tuple[int, int],
        is_negative: bool = False,
    ) -> Optional[torch.Tensor]:
        """Apply ``unlabeled_points`` to a sample's (augmented) node weights.

        Under ``"ignore"``, nodes without a location in the model input (NaN, or
        outside the ``img_hw`` image/crop after augmentation) get weight 0. With
        several instances a node keeps its weight if any instance locates it.
        Negative frames keep weight 1 on every node (they are trained as absent).

        Args:
            node_weights: ``(1, n_nodes)`` weights, or ``None`` (not emitting).
            points: ``(..., n_nodes, 2)`` final target points.
            img_hw: Height and width of the model input the points live in.
            is_negative: Whether the sample is a negative frame.

        Returns:
            The ``(1, n_nodes)`` weights, or ``None``.
        """
        if node_weights is None:
            return None
        if is_negative:
            return torch.ones_like(node_weights)
        if self.unlabeled_points == "ignore":
            located = finite_point_weights(
                filter_oob_points(points, int(img_hw[0]), int(img_hw[1]))
            )
            node_weights = node_weights * located[None]
        return node_weights

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Tuple[int]]:
        """Return list of indices of labelled frames (and optionally negative frames).

        If ``self.use_negative_frames`` is True, all user-confirmed negative
        frames (``labels.negative_frames``) are appended to the sample list.
        """
        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                # User-annotated centroids as plain floats (picklable). Computed
                # before instance filtering (centroids are independent of pose
                # instances).
                user_centroids = self._extract_user_centroid_xy(lf)
                # A frame with user centroids but no pose instances is a valid
                # sample for the centroid model only (pure-centroid seeding).
                centroid_only_ok = self._include_centroid_only_frames and bool(
                    user_centroids
                )
                # Filter to user instances
                if self.user_instances_only:
                    if lf.user_instances is not None and len(lf.user_instances) > 0:
                        lf.instances = lf.user_instances
                    elif centroid_only_ok:
                        lf.instances = []
                    else:
                        # Skip frames without user instances
                        continue
                is_empty = True
                for _, inst in enumerate(lf.instances):
                    if not inst.is_empty:  # filter all NaN instances.
                        is_empty = False
                if (not is_empty) or centroid_only_ok:
                    video_idx = labels[labels_idx].videos.index(lf.video)
                    sample = {
                        "labels_idx": labels_idx,
                        "lf_idx": lf_idx,
                        "video_idx": video_idx,
                        "frame_idx": lf.frame_idx,
                        "is_negative": False,
                        "instances": (
                            lf.instances if self.cache_img is not None else None
                        ),
                        # Carried unconditionally: the confmap target prefers
                        # these over instance-keypoint-derived centroids. None
                        # when the frame has no user centroids (fallback path).
                        "user_centroids": user_centroids,
                        # Whether the frame has at least one non-empty pose
                        # instance. Lets CentroidDataset drop pose-less
                        # (centroid-only) frames when training on computed
                        # centroids, the mirror of dropping centroid-less frames
                        # when training on user centroids.
                        "has_pose_instances": (not is_empty),
                    }
                    lf_idx_list.append(sample)
                    # This is to ensure that the labels are not passed to the multiprocessing pool (h5py objects can't be pickled)

        # Add negative frames if requested
        if self.use_negative_frames and len(lf_idx_list) > 0:
            neg_samples = self._collect_negative_frames(labels)
            if neg_samples:
                n_positive = len(lf_idx_list)
                lf_idx_list.extend(neg_samples)
                logger.info(
                    f"Added {len(neg_samples)} negative samples "
                    f"to {n_positive} positive samples."
                )

        return lf_idx_list

    def _collect_negative_frames(
        self,
        labels: List[sio.Labels],
    ) -> List[Dict]:
        """Collect all user-confirmed negative frames from labels.

        Only frames explicitly marked by the user as negative are used
        (``LabeledFrame`` objects with ``is_negative=True``, accessed via
        ``labels.negative_frames``).  Unlabeled frames are **not** included
        because they may contain animals that simply haven't been annotated yet.

        Args:
            labels: List of sio.Labels objects.

        Returns:
            List of sample dicts with ``is_negative=True`` (one per unique
            negative frame).
        """
        neg_samples: List[Dict] = []

        for labels_idx, label in enumerate(labels):
            if not hasattr(label, "negative_frames"):
                continue
            for idx, lf in enumerate(label.negative_frames):
                video_idx = label.videos.index(lf.video)
                neg_samples.append(
                    {
                        "labels_idx": labels_idx,
                        "lf_idx": f"neg_{labels_idx}_{idx}",
                        "video_idx": video_idx,
                        "frame_idx": lf.frame_idx,
                        "is_negative": True,
                        "instances": None,
                    }
                )

        return neg_samples

    def _frame_lru(self) -> _FrameLRU:
        """Return this process's decoded-frame LRU, building it lazily.

        The cache is stored keyed by ``os.getpid()`` so forked / persistent
        dataloader workers each get their own instance and never share (or
        pickle) decoded-frame tensors. It is excluded from pickling via
        ``__getstate__`` and rebuilt on first access in each process.
        """
        pid = os.getpid()
        store = self.__dict__.get("_frame_lru_store")
        if store is None or store.get("pid") != pid:
            store = {"pid": pid, "lru": _FrameLRU(_FRAME_LRU_CAPACITY)}
            self.__dict__["_frame_lru_store"] = store
        return store["lru"]

    def __getstate__(self):
        """Drop the per-process frame LRU so it is never pickled to workers."""
        state = self.__dict__.copy()
        state.pop("_frame_lru_store", None)
        return state

    def set_max_open_videos(self, max_open: int) -> None:
        """Keep at most ``max_open`` videos open while streaming frames.

        Set from ``data_config.max_open_videos`` by :func:`get_train_val_datasets`.
        """
        self.video_limit.max_open = int(max_open)

    def _read_video_frame(
        self, video: sio.Video, frame_idx: int, downscale: int = 1
    ) -> np.ndarray:
        """Read a frame from a video, keeping at most `video_limit.max_open` open.

        Every frame the dataset streams from a video (no image cache) is read here:
        ``video[frame_idx]``, or ``video.get_frame(frame_idx, downscale)``. A video
        file holds a decoder while open, so beyond `MAX_OPEN_VIDEOS` (by default)
        the least recently read video is closed, and reopens if read again; a
        warning says so the first time.
        """
        return read_video_frame(self.video_limit, video, frame_idx, downscale)

    def _frame_sized_hw(self, lf: sio.LabeledFrame) -> Tuple[int, int]:
        """Return a labeled frame's ``(H, W)`` after ``scale`` (sizematcher bypassed).

        Uses video metadata when available to avoid decoding the frame. Matches
        the ``int(dim * scale)`` truncation used by :func:`resize_image` so grid
        origins align with the sized frame produced by ``apply_resizer``.
        """
        shape = video_shape(lf.video)
        if shape is not None and len(shape) >= 3:
            height, width = int(shape[1]), int(shape[2])
        else:
            img = self._read_video_frame(lf.video, lf.frame_idx)
            height, width = int(img.shape[0]), int(img.shape[1])
        if self.scale != 1.0:
            height = int(height * self.scale)
            width = int(width * self.scale)
        return height, width

    def _get_tile_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return per-(frame, tile-slot) sample descriptors for tiled datasets.

        Mirrors ``_get_lf_idx_list`` (same user-instance filtering, empty-frame
        skip, and cache-aware ``instances`` storage), but explodes each frame
        into multiple tile descriptors: one per grid tile (``sampling="grid"``,
        pinned origins) or ``samples_per_frame`` runtime-drawn tiles
        (``sampling="foreground"``, ``tile_origin=None``). A frame's descriptors
        form a contiguous run (the block the sampler groups on).
        """
        tile_idx_list: List[Dict] = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                if self.user_instances_only:
                    if lf.user_instances is not None and len(lf.user_instances) > 0:
                        lf.instances = lf.user_instances
                    else:
                        continue
                if all(inst.is_empty for inst in lf.instances):
                    continue
                video_idx = labels[labels_idx].videos.index(lf.video)

                if self.tile_sampling == "grid":
                    origins = generate_tile_grid(
                        self._frame_sized_hw(lf),
                        tile_size=self.tile_size,
                        overlap=self.overlap,
                        output_stride=self.output_stride,
                        max_stride=self.max_stride,
                        min_overlap_fraction=self.min_overlap_fraction,
                    )
                else:
                    origins = [None] * self.samples_per_frame

                for sample_k, origin in enumerate(origins):
                    tile_idx_list.append(
                        {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "video_idx": video_idx,
                            "frame_idx": lf.frame_idx,
                            "instances": (
                                lf.instances if self.cache_img is not None else None
                            ),
                            "sample_k": sample_k,
                            "tile_origin": origin,
                            "is_grid": self.tile_sampling == "grid",
                            "is_negative": False,
                        }
                    )

        if self.use_negative_frames:
            for neg in self._collect_negative_frames(labels):
                for sample_k in range(self.samples_per_frame):
                    d = dict(neg)
                    d.update(
                        sample_k=sample_k,
                        tile_origin=None,
                        is_grid=False,
                        is_negative=True,
                    )
                    tile_idx_list.append(d)

        return tile_idx_list

    @staticmethod
    def _build_frame_blocks(tile_idx_list: List[Dict]) -> List[List[int]]:
        """Group contiguous per-frame runs of ``tile_idx_list`` into index blocks."""
        blocks: List[List[int]] = []
        prev_key = object()
        for idx, d in enumerate(tile_idx_list):
            key = (d["labels_idx"], d["lf_idx"])
            if key != prev_key:
                blocks.append([])
                prev_key = key
            blocks[-1].append(idx)
        return blocks

    def __next__(self):
        """Get the next sample from the dataset."""
        if self.curr_idx >= len(self):
            raise StopIteration

        sample = self.__getitem__(self.curr_idx)
        self.curr_idx += 1
        return sample

    def __iter__(self):
        """Returns an iterator."""
        return self

    def _fill_cache(
        self,
        labels: List[sio.Labels],
        parallel: bool = True,
        num_workers: int = 0,
    ):
        """Load all samples to cache.

        Args:
            labels: List of sio.Labels objects containing the data.
            parallel: If True, use parallel processing for caching (faster for large
                datasets). Default: True.
            num_workers: Number of worker threads for parallel caching. If 0, uses
                min(4, cpu_count). Default: 0.
        """
        total_samples = len(self.lf_idx_list)
        cache_type = "disk" if self.cache_img == "disk" else "memory"

        # Check for NO_COLOR env var to disable progress bar
        no_color = (
            os.environ.get("NO_COLOR") is not None
            or os.environ.get("FORCE_COLOR") == "0"
        )
        use_progress = not no_color

        # Use parallel caching for larger datasets
        use_parallel = parallel and total_samples >= MIN_SAMPLES_FOR_PARALLEL_CACHING

        logger.info(f"Caching {total_samples} images to {cache_type}...")

        if use_parallel:
            self._fill_cache_parallel(
                labels, total_samples, cache_type, use_progress, num_workers
            )
        else:
            self._fill_cache_sequential(labels, total_samples, cache_type, use_progress)

        logger.info(f"Caching complete.")

    def _fill_cache_sequential(
        self,
        labels: List[sio.Labels],
        total_samples: int,
        cache_type: str,
        use_progress: bool,
    ):
        """Sequential implementation of cache filling.

        Reads the samples one video after the other (see `_samples_by_video`) and
        closes each video's reader after its last sample, so one is open at a time.
        The memory cache keeps the order of the samples.

        Args:
            labels: List of sio.Labels objects.
            total_samples: Total number of samples to cache.
            cache_type: Either "disk" or "memory".
            use_progress: Whether to show a progress bar.
        """

        def process_samples(progress=None, task=None):
            order, videos = _samples_by_video(labels, self.lf_idx_list)
            last_of_video = {id(videos[i]): i for i in order}
            filled = {}
            video = None
            try:
                for i in order:
                    sample, video = self.lf_idx_list[i], videos[i]
                    labels_idx = sample["labels_idx"]
                    lf_idx = sample["lf_idx"]
                    try:
                        if sample.get("is_negative", False):
                            img = video[sample["frame_idx"]]
                        else:
                            img = labels[labels_idx][lf_idx].image
                        if img.shape[-1] == 1:
                            img = np.squeeze(img)
                        if self.cache_img == "disk":
                            f_name = (
                                f"{self.cache_img_path}/"
                                f"sample_{labels_idx}_{lf_idx}.jpg"
                            )
                            Image.fromarray(img).save(f_name, format="JPEG")
                        if self.cache_img == "memory":
                            filled[(labels_idx, lf_idx)] = img
                    except Exception as e:
                        _raise_cache_fill_error(
                            [(labels_idx, lf_idx, f"{type(e).__name__}: {e}")],
                            total_samples,
                            cache_type,
                        )
                    if last_of_video[id(video)] == i:
                        close_video_reader(video)
                    if progress is not None:
                        progress.update(task, advance=1)
            finally:
                if video is not None:
                    close_video_reader(video)
            for sample in self.lf_idx_list:
                key = (sample["labels_idx"], sample["lf_idx"])
                if key in filled:
                    self.cache[key] = filled[key]

        if use_progress:
            with _cache_progress() as progress:
                task = progress.add_task(
                    f"Caching images to {cache_type}", total=total_samples
                )
                process_samples(progress, task)
        else:
            process_samples()

    def _fill_cache_parallel(
        self,
        labels: List[sio.Labels],
        total_samples: int,
        cache_type: str,
        use_progress: bool,
        num_workers: int = 0,
    ):
        """Parallel implementation of cache filling using thread-local video copies.

        Args:
            labels: List of sio.Labels objects.
            total_samples: Total number of samples to cache.
            cache_type: Either "disk" or "memory".
            use_progress: Whether to show a progress bar.
            num_workers: Number of worker threads. If 0, uses min(4, cpu_count).
        """
        # Determine number of workers
        if num_workers <= 0:
            num_workers = min(4, os.cpu_count() or 1)

        cache_path = Path(self.cache_img_path) if self.cache_img_path else None

        filler = ParallelCacheFiller(
            labels=labels,
            lf_idx_list=self.lf_idx_list,
            cache_type=cache_type,
            cache_path=cache_path,
            num_workers=num_workers,
        )

        if use_progress:
            with _cache_progress() as progress:
                task = progress.add_task(
                    f"Caching images to {cache_type} (parallel, {num_workers} workers)",
                    total=total_samples,
                )

                def progress_callback(completed):
                    progress.update(task, completed=completed)

                cache, errors = filler.fill_cache(progress_callback)
        else:
            logger.info(
                f"Caching {total_samples} images to {cache_type} "
                f"(parallel, {num_workers} workers)..."
            )
            cache, errors = filler.fill_cache()

        # Update instance cache
        if cache_type == "memory":
            self.cache.update(cache)

        # A frame that failed to cache is silently missing from `cache`/disk;
        # letting training proceed means it surfaces as a confusing
        # FileNotFoundError/KeyError in a random later DataLoader batch
        # instead of here, where we know exactly which frame failed and why.
        if errors:
            _raise_cache_fill_error(errors, total_samples, cache_type)

    def _apply_common_preprocessing(self, sample: Dict) -> Dict:
        """Apply common preprocessing steps shared across all dataset types.

        Handles: RGB/grayscale conversion, size matching, scaling, padding,
        and augmentation.

        Args:
            sample: Sample dict with at least ``image`` and ``instances`` keys.

        Returns:
            The sample dict with preprocessing applied in-place.
        """
        if self.ensure_rgb:
            sample["image"] = convert_to_rgb(sample["image"])
        elif self.ensure_grayscale:
            sample["image"] = convert_to_grayscale(sample["image"])

        if not self.tiling_enabled:
            # size matcher (already applied with the file's scale under
            # `file_scales`, see `_apply_file_scale`)
            if self.file_scales is None:
                sample["image"], eff_scale = apply_sizematcher(
                    sample["image"],
                    max_height=self.max_hw[0],
                    max_width=self.max_hw[1],
                )
                sample["instances"] = sample["instances"] * eff_scale
                sample["eff_scale"] = torch.tensor(eff_scale, dtype=torch.float32)

            # resize image
            sample["image"], sample["instances"] = apply_resizer(
                sample["image"],
                sample["instances"],
                scale=self.scale,
            )

            # Co-transform whole-frame segmentation masks (a (1, K, H, W) float
            # tensor the seg datasets place into the sample) through the IDENTICAL
            # size-match + scale as the image — the SAME helpers, so the mask
            # target stays pixel-aligned with the image by construction (bilinear
            # via ``tvf.resize``, matching the image). Non-seg samples have no
            # ``masks`` key, so this is a no-op for them.
            if sample.get("masks") is not None:
                sample["masks"], _ = apply_sizematcher(
                    sample["masks"],
                    max_height=self.max_hw[0],
                    max_width=self.max_hw[1],
                )
                sample["masks"], _ = apply_resizer(
                    sample["masks"], torch.zeros(1), scale=self.scale
                )
        else:
            # TILING: slice a tile IN PLACE OF the sizematcher (constant-zero pad
            # only). The incoming frame is already scaled + channel-coerced (via
            # `_to_sized_frame`), so `scale` is not re-applied here (that would
            # double-scale); tiles are extracted in the model's input space where
            # `tile_size` is divisible by the network strides. Geometric aug is
            # folded into `extract_tile` (halo path) when enabled.
            sample["image"], sample["instances"] = extract_tile(
                image=sample["image"],
                instances=sample["instances"],
                tile_origin=sample["tile_origin"],
                tile_size=self.tile_size,
                apply_geometric=(self.apply_aug and self.geometric_aug is not None),
                geometric_kwargs=(
                    dict(self.geometric_aug) if self.geometric_aug is not None else None
                ),
                symmetric_inds=self.symmetric_inds,
                rng_seed=sample.get("aug_seed"),
            )
            sample["eff_scale"] = torch.tensor(1.0, dtype=torch.float32)
            sample["tile_origin"] = torch.tensor(
                sample["tile_origin"], dtype=torch.int32
            )

        # Pad the image (if needed) according max stride. Per-tile under tiling;
        # a no-op when `tile_size % max_stride == 0` (guaranteed by write-back).
        sample["image"] = apply_pad_to_stride(
            sample["image"], max_stride=self.max_stride
        )
        # Pad segmentation masks to the SAME bottom-right stride multiple as the
        # image so the whole-frame target stays registered to the padded image.
        if sample.get("masks") is not None:
            sample["masks"] = apply_pad_to_stride(
                sample["masks"], max_stride=self.max_stride
            )

        # apply augmentation
        if self.apply_aug:
            sample = self._before_augmentation(sample)
            if self.intensity_aug is not None:
                sample["image"], sample["instances"] = apply_intensity_augmentation(
                    sample["image"],
                    sample["instances"],
                    **self.intensity_aug,
                )

            # Under tiling, geometric augmentation is folded into `extract_tile`
            # (halo path); do NOT run it again here.
            if not self.tiling_enabled and self.geometric_aug is not None:
                # Per-node loss weights (if any) are swapped with the keypoints
                # when the sample is flipped. (Tiled datasets emit none.)
                node_weights = sample.get("node_weights")
                out = apply_geometric_augmentation(
                    sample["image"],
                    sample["instances"],
                    symmetric_inds=self.symmetric_inds,
                    node_weights=node_weights,
                    **self.geometric_aug,
                )
                sample["image"], sample["instances"] = out[0], out[1]
                if node_weights is not None:
                    sample["node_weights"] = out[-1]

        return sample

    def _before_augmentation(self, sample: Dict) -> Dict:
        """Training-only step on the fitted, padded sample before the stock augmentation.

        A no-op here; :class:`BBoxDataset` zooms out (``augmentation_config.detr``
        ``zoom_out_*``).
        """
        return sample

    def _load_negative_sample(self, sample: Dict) -> Dict:
        """Load and preprocess a negative frame (no instances).

        Reads the image from the cache (if available) or video and returns a
        sample dict with all-NaN instances.  Downstream code will generate
        all-zero confidence maps from these NaN instances.

        Args:
            sample: Sample dict from lf_idx_list with ``is_negative=True``.

        Returns:
            Preprocessed sample dict.
        """
        labels_idx = sample["labels_idx"]
        video_idx = sample["video_idx"]
        frame_idx = sample["frame_idx"]
        lf_idx = sample["lf_idx"]

        if self.cache_img == "disk":
            img = np.array(
                Image.open(f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg")
            )
        elif self.cache_img == "memory":
            img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            video = self.labels_list[labels_idx].videos[video_idx]
            img = self._read_video_frame(video, frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        return process_negative_lf(
            img=img,
            frame_idx=frame_idx,
            video_idx=video_idx,
            max_instances=self.max_instances,
            num_nodes=self.num_nodes,
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.lf_idx_list)

    def __getitem__(self, index) -> Dict:
        """Returns the sample dict for given index."""
        message = "Subclasses must implement __getitem__"
        logger.error(message)
        raise NotImplementedError(message)


class BottomUpDataset(BaseDataset):
    """Dataset class for bottom-up models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
            (required keys: `sigma`, `output_stride` and `anchor_part` depending on the model type ).
        pafs_head_config: DictConfig object with all the keys in the `head_config` section
            (required keys: `sigma`, `output_stride` and `anchor_part` depending on the model type )
            for PAFs.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        confmap_head_config: DictConfig,
        pafs_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        node_loss_mask: bool = True,
        unlabeled_points: str = "absent",
        supervise_occluded: bool = True,
        file_scales: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            node_loss_mask=node_loss_mask,
            unlabeled_points=unlabeled_points,
            supervise_occluded=supervise_occluded,
            file_scales=file_scales,
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        self.confmap_head_config = confmap_head_config
        self.pafs_head_config = pafs_head_config

        self.edge_inds = labels[0].skeletons[0].edge_inds

    def __getitem__(self, index) -> Dict:
        """Return dict with image, confmaps and pafs for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        frame_idx = sample["frame_idx"]

        if sample.get("is_negative", False):
            sample = self._load_negative_sample(sample)
            kept = []
        else:
            if self.cache_img is not None:
                instances = sample["instances"]
                if self.cache_img == "disk":
                    img = np.array(
                        Image.open(
                            f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                        )
                    )
                elif self.cache_img == "memory":
                    img = self.cache[(labels_idx, lf_idx)].copy()
            else:
                lf = self.labels_list[labels_idx][lf_idx]
                instances = lf.instances
                img = self._read_video_frame(lf.video, lf.frame_idx)

            if img.ndim == 2:
                img = np.expand_dims(img, axis=2)

            # get dict, plus the instances it kept for the node weights below
            sample, kept = process_lf(
                instances_list=instances,
                img=img,
                frame_idx=frame_idx,
                video_idx=video_idx,
                max_instances=self.max_instances,
                user_instances_only=self.user_instances_only,
                supervise_occluded=self.supervise_occluded,
                return_instances=True,
            )

        # Per-node loss weights: 0 only where every instance in the frame is
        # unlabeled (or the file does not label the node).
        node_weights = self._frame_node_weights(labels_idx, kept)
        if node_weights is not None:
            sample["node_weights"] = node_weights

        sample = self._apply_file_scale(sample, labels_idx)
        sample = self._apply_common_preprocessing(sample)

        img_hw = sample["image"].shape[-2:]

        if node_weights is not None:
            sample["node_weights"] = self._finalize_node_weights(
                sample["node_weights"],
                sample["instances"],
                img_hw,
                is_negative=bool(self.lf_idx_list[index].get("is_negative", False)),
            )

        # Generate confidence maps
        confidence_maps = generate_multiconfmaps(
            sample["instances"],
            img_hw=img_hw,
            num_instances=sample["num_instances"],
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
            is_centroids=False,
        )

        # pafs
        pafs = generate_pafs(
            sample["instances"],
            img_hw=img_hw,
            sigma=self.pafs_head_config.sigma,
            output_stride=self.pafs_head_config.output_stride,
            edge_inds=torch.Tensor(self.edge_inds),
            flatten_channels=True,
        )

        sample["confidence_maps"] = confidence_maps
        sample["part_affinity_fields"] = pafs
        if sample.get("node_weights") is not None:
            # A PAF edge is supervised only where both of its endpoints are.
            sample["edge_weights"] = generate_edge_weights(
                sample["node_weights"], self.edge_inds
            )  # (1, n_edges)
        sample["labels_idx"] = labels_idx
        if self.use_negative_frames:
            sample["is_negative"] = self.lf_idx_list[index].get("is_negative", False)

        return sample


class BottomUpMultiClassDataset(BaseDataset):
    """Dataset class for bottom-up ID models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        class_map_threshold: Minimum confidence map value below which map values will be
            replaced with zeros.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
            (required keys: `sigma`, `output_stride` and `anchor_part` depending on the model type ).
        class_maps_head_config: DictConfig object with all the keys in the `head_config` section
            (required keys: `sigma`, `output_stride` and `classes`)
            for class maps.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        confmap_head_config: DictConfig,
        class_maps_head_config: DictConfig,
        max_stride: int,
        class_map_threshold: float = 0.2,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        self.confmap_head_config = confmap_head_config
        self.class_maps_head_config = class_maps_head_config

        self.class_names = self.class_maps_head_config.classes
        self.class_map_threshold = class_map_threshold

    def __getitem__(self, index) -> Dict:
        """Return dict with image, confmaps and class maps for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        frame_idx = sample["frame_idx"]

        if sample.get("is_negative", False):
            sample = self._load_negative_sample(sample)
            track_ids = torch.zeros(0, dtype=torch.int32)
        else:
            if self.cache_img is not None:
                instances = sample["instances"]
                if self.cache_img == "disk":
                    img = np.array(
                        Image.open(
                            f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                        )
                    )
                elif self.cache_img == "memory":
                    img = self.cache[(labels_idx, lf_idx)].copy()
            else:
                lf = self.labels_list[labels_idx][lf_idx]
                instances = lf.instances
                img = self._read_video_frame(lf.video, lf.frame_idx)

            if img.ndim == 2:
                img = np.expand_dims(img, axis=2)

            # get dict, plus the instances that survived filtering so the track
            # lookup below stays aligned with the sample's instance rows.
            sample, kept = process_lf(
                instances_list=instances,
                img=img,
                frame_idx=frame_idx,
                video_idx=video_idx,
                max_instances=self.max_instances,
                user_instances_only=self.user_instances_only,
                supervise_occluded=self.supervise_occluded,
                return_instances=True,
            )

            track_ids = torch.Tensor(
                [
                    (
                        self.class_names.index(inst.track.name)
                        if inst.track is not None
                        else -1
                    )
                    for inst in kept
                ]
            ).to(torch.int32)

        sample["num_tracks"] = torch.tensor(len(self.class_names), dtype=torch.int32)

        sample = self._apply_common_preprocessing(sample)

        img_hw = sample["image"].shape[-2:]

        # Generate confidence maps
        confidence_maps = generate_multiconfmaps(
            sample["instances"],
            img_hw=img_hw,
            num_instances=sample["num_instances"],
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
            is_centroids=False,
        )

        # class maps
        class_maps = generate_class_maps(
            instances=sample["instances"],
            img_hw=img_hw,
            num_instances=sample["num_instances"],
            class_inds=track_ids,
            num_tracks=sample["num_tracks"],
            class_map_threshold=self.class_map_threshold,
            sigma=self.class_maps_head_config.sigma,
            output_stride=self.class_maps_head_config.output_stride,
            is_centroids=False,
        )

        sample["confidence_maps"] = confidence_maps
        sample["class_maps"] = class_maps
        sample["labels_idx"] = labels_idx
        if self.use_negative_frames:
            sample["is_negative"] = self.lf_idx_list[index].get("is_negative", False)

        return sample


class CenteredInstanceDataset(BaseDataset):
    """Dataset class for instance-centered confidence map models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        anchor_ind: Index of the node to use as the anchor point, based on its index in the
            ordered list of skeleton nodes.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        crop_size: Crop size of each instance for centered-instance model. If `scale` is provided, then the cropped image will be resized according to `scale`.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
            (required keys: `sigma`, `output_stride`, `part_names` and `anchor_part` depending on the model type ).
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
        bbox_crop: How box-scaled crops are cut (`preprocessing.crop_mode="bbox"`),
            or `None` for fixed-size crops centered on the instance centroid. With a
            spec, each instance's box (derived like a detector's ground truth) is
            resized to `crop_size` x `crop_size`, exactly as the top-down inference
            layer crops a detected box.
        chirality_no_swap: One flag per labels file: samples of a flagged file
            are exempt from the view-factored left/right swap of the training
            module. When set, every sample gets a `chirality_no_swap` bool (its
            file's flag); `None` (default) adds no key.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        crop_size: int,
        confmap_head_config: DictConfig,
        max_stride: int,
        anchor_ind: Optional[int] = None,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        bbox_crop: Optional[BBoxCropSpec] = None,
        node_loss_mask: bool = True,
        unlabeled_points: str = "absent",
        supervise_occluded: bool = True,
        chirality_no_swap: Optional[Sequence[bool]] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            node_loss_mask=node_loss_mask,
            unlabeled_points=unlabeled_points,
            supervise_occluded=supervise_occluded,
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )
        # Per labels file: exempt from the view-factored left/right swap
        # (`resolve_chirality_no_swap`); None adds no key to the samples.
        if chirality_no_swap is not None and len(chirality_no_swap) != len(labels):
            raise ValueError(
                f"chirality_no_swap has {len(chirality_no_swap)} entries for "
                f"{len(labels)} labels files."
            )
        self.chirality_no_swap = (
            None if chirality_no_swap is None else [bool(x) for x in chirality_no_swap]
        )
        self.labels = None
        self.crop_size = crop_size
        self.anchor_ind = anchor_ind
        self.confmap_head_config = confmap_head_config
        # (method, fallback) for the crop center, resolved once from the head
        # config so training crops and inference crops agree (#586).
        self.centroid_method, self.centroid_fallback = degrade_anchor_if_unresolved(
            *centroid_method_from_config(confmap_head_config), anchor_ind
        )
        self.bbox_crop = bbox_crop
        self.instance_idx_list = self._get_instance_idx_list(labels)
        self.cache_lf = [None, None]

    def _get_instance_idx_list(self, labels: List[sio.Labels]) -> List[Tuple[int]]:
        """Return list of tuples with indices of labelled frames and instances."""
        instance_idx_list = []
        unlinked = 0
        for labels_idx, label in enumerate(labels):
            box_source = (
                resolve_bbox_source(label, self.bbox_crop.bbox_source)
                if self.bbox_crop is not None
                else None
            )
            for lf_idx, lf in enumerate(label):
                # Filter to user instances
                if self.user_instances_only:
                    if lf.user_instances is not None and len(lf.user_instances) > 0:
                        lf.instances = lf.user_instances
                    else:
                        # Skip frames without user instances
                        continue
                for inst_idx, inst in enumerate(lf.instances):
                    if not inst.is_empty:  # filter all NaN instances.
                        video_idx = labels[labels_idx].videos.index(lf.video)
                        sample = {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "inst_idx": inst_idx,
                            "video_idx": video_idx,
                            "instances": (
                                lf.instances if self.cache_img is not None else None
                            ),
                            "frame_idx": lf.frame_idx,
                        }
                        if box_source is not None:
                            # Box-scaled crops: the instance's box, in original
                            # pixels, derived as for a detector's ground truth.
                            box = instance_crop_bbox(
                                lf, inst, box_source, self.bbox_crop.bbox_padding
                            )
                            if box is None:
                                continue
                            sample["bbox"] = box
                            if box_source == "bboxes" and not any(
                                getattr(b, "instance", None) is inst
                                for b in frame_user_bboxes(lf)
                            ):
                                unlinked += 1
                        instance_idx_list.append(sample)
                        # This is to ensure that the labels are not passed to the multiprocessing pool (h5py objects can't be pickled)
        if unlinked:
            logger.warning(
                f"Box-scaled crops: {unlinked} of {len(instance_idx_list)} instances "
                "have no user box linked to them (box.instance), so their training "
                "boxes come from their keypoints, while a detector trained with the "
                "same bbox_source learns the drawn boxes. Link the boxes, or set "
                "bbox_source: instances on both models."
            )
        return instance_idx_list

    def __len__(self) -> int:
        """Return number of instances in the labels object."""
        return len(self.instance_idx_list)

    def _is_size_matched(self, height: int, width: int) -> bool:
        """Whether the size matcher (``max_hw``) leaves a ``height x width`` frame as is."""
        max_h, max_w = self.max_hw
        return (max_h is None or int(max_h) == int(height)) and (
            max_w is None or int(max_w) == int(width)
        )

    def _crop_window_from_frame(
        self,
        frame: np.ndarray,
        boxes: torch.Tensor,
        size: Tuple[int, int],
    ) -> torch.Tensor:
        """Crop ``boxes`` from an ``(H, W, C)`` frame, reading only the sampled window.

        Returns the same bytes as full-frame channel conversion followed by
        :func:`crop_and_resize`, without a full-frame tensor copy, colour
        conversion, or Skia RGBA copy.

        The exception is an RGB frame converted to grey: torchvision's conversion
        accumulates with ``add_(..., alpha=...)``, whose vectorized loop can
        differ by one grey level from its scalar tail depending on element
        alignment, so the conversion still runs on the whole frame before taking
        the window (matching :meth:`EmbeddingDataset._crop_window`).
        """
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        y0, y1, x0, x1 = crop_window_bounds(boxes, frame_hw)
        if frame.shape[2] == 3 and self.ensure_grayscale and not self.ensure_rgb:
            full = np.expand_dims(np.transpose(frame, (2, 0, 1)), axis=0)
            window = convert_to_grayscale(torch.from_numpy(full.copy()))[
                ..., y0:y1, x0:x1
            ]
        else:
            # Always copy: `frame` may be a shared cache entry, and decoded RGB
            # frames can have a negative channel stride (BGR -> RGB) that
            # `ascontiguousarray` preserves on an empty window (crop off frame).
            window = np.transpose(frame[y0:y1, x0:x1], (2, 0, 1)).copy(order="C")
            window = torch.from_numpy(window).unsqueeze(0)
            if self.ensure_rgb:
                window = convert_to_rgb(window)
            elif self.ensure_grayscale:
                window = convert_to_grayscale(window)
        return crop_and_resize_skia_window(window, (x0, y0), frame_hw, boxes, size)

    @staticmethod
    def _crop_window_from_tensor(
        image: torch.Tensor,
        boxes: torch.Tensor,
        size: Tuple[int, int],
    ) -> torch.Tensor:
        """Crop ``boxes`` from a ``(1, C, H, W)`` tensor via :func:`crop_and_resize_skia_window`."""
        if not bool(torch.isfinite(boxes).all()):
            return crop_and_resize(image, boxes=boxes, size=size)
        frame_hw = (int(image.shape[-2]), int(image.shape[-1]))
        y0, y1, x0, x1 = crop_window_bounds(boxes, frame_hw)
        return crop_and_resize_skia_window(
            image[..., y0:y1, x0:x1], (x0, y0), frame_hw, boxes, size
        )

    def _crop_for_augmentation_from_frame(
        self,
        frame: np.ndarray,
        instance: torch.Tensor,
        centroid: torch.Tensor,
        box: Optional[np.ndarray],
        eff_scale: float,
    ) -> Optional[Dict]:
        """Windowed equivalent of :meth:`_crop_for_augmentation` on an ``(H, W, C)`` frame.

        Returns ``None`` if the crop corners are non-finite so the caller falls
        back to the full-frame path.
        """
        if self.bbox_crop is None:
            crop_size = (
                (np.array([self.crop_size, self.crop_size]) * np.sqrt(2))
                .astype(np.int32)
                .tolist()
            )
            instance_bbox = torch.unsqueeze(
                make_centered_bboxes(centroid, crop_size[0], crop_size[1]), 0
            )
            if not bool(torch.isfinite(instance_bbox).all()):
                return None
            instance_image = self._crop_window_from_frame(
                frame, instance_bbox, (crop_size[0], crop_size[1])
            )
            point = instance_bbox[0][0]
            return {
                "instance_image": instance_image,
                "instance_bbox": instance_bbox,
                "instance": (instance - point).unsqueeze(0),
                "centroid": (centroid - point).unsqueeze(0),
            }

        box_t = torch.as_tensor(box, dtype=torch.float32).reshape(1, 4) * float(
            eff_scale
        )
        windows, scales, keep_half = self.bbox_crop.windows(box_t, self.crop_size)
        m = pre_crop_size(self.crop_size)
        pre_window = scale_windows(windows, m / self.crop_size)
        corners = window_corners(pre_window)  # (1, 4, 2)
        if not bool(torch.isfinite(corners).all()):
            return None
        crop = self._crop_window_from_frame(frame, corners, (m, m))
        if self.bbox_crop.aspect == "letterbox":
            crop = letterbox_crops(crop, keep_half)
        return {
            "instance_image": crop,
            "instance_bbox": corners,
            "instance": points_to_crop(instance[None], pre_window, scales),
            "centroid": torch.full((1, 2), m / 2 - 0.5),
            # Frame -> final-crop geometry (size-matched pixels), for mapping
            # predictions on un-augmented samples back to the frame.
            "crop_window": windows,
            "crop_scale": scales,
            "input_scale": torch.tensor(float(self.scale)),
        }

    def _extract_pre_crop(
        self,
        img: np.ndarray,
        instances: torch.Tensor,
        located: torch.Tensor,
        crop_box: Optional[np.ndarray],
    ) -> Tuple[Dict, float]:
        """Size-match (when needed) and cut the pre-augmentation crop.

        When the size matcher leaves ``img`` unchanged, crops directly from the
        sampled window of ``img`` (read-only) without copying or converting the
        full frame.
        """
        orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
        if self._is_size_matched(orig_h, orig_w):
            eff_scale = 1.0
            centroids = generate_centroids(
                located,
                anchor_ind=self.anchor_ind,
                method=self.centroid_method,
                fallback=self.centroid_fallback,
            )
            sample = self._crop_for_augmentation_from_frame(
                img, instances[0], centroids[0], crop_box, eff_scale
            )
            if sample is not None:
                return sample, eff_scale

        image = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())
        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        image, eff_scale = apply_sizematcher(
            image,
            max_height=self.max_hw[0],
            max_width=self.max_hw[1],
        )
        scaled_instances = instances * eff_scale
        centroids = generate_centroids(
            located * eff_scale,
            anchor_ind=self.anchor_ind,
            method=self.centroid_method,
            fallback=self.centroid_fallback,
        )
        sample = self._crop_for_augmentation(
            image, scaled_instances[0], centroids[0], crop_box, eff_scale
        )
        return sample, eff_scale

    def _crop_for_augmentation(
        self,
        image: torch.Tensor,
        instance: torch.Tensor,
        centroid: torch.Tensor,
        box: Optional[np.ndarray],
        eff_scale: float,
    ) -> Dict:
        """Cut the oversized crop that augmentation runs on.

        Fixed crops: a ``crop_size * sqrt(2)`` window around ``centroid`` at the
        frame's pixel size. Box-scaled crops: the window
        :meth:`BBoxCropSpec.windows` gives the instance's ``box``, grown about its
        center to :func:`pre_crop_size` at the same scale, so that without
        augmentation the centered ``crop_size`` re-crop (:meth:`_final_crop`) is
        exactly the crop the top-down inference layer cuts for that box.

        Args:
            image: Size-matched frame ``(1, C, H, W)``.
            instance: Size-matched keypoints ``(n_nodes, 2)``.
            centroid: Size-matched centroid ``(2,)`` (fixed crops only).
            box: Instance box ``(4,)`` in original pixels (box-scaled crops only).
            eff_scale: The size matcher's scale.
        """
        if self.bbox_crop is None:
            crop_size = np.array([self.crop_size, self.crop_size]) * np.sqrt(
                2
            )  # crop extra for rotation augmentation
            crop_size = crop_size.astype(np.int32).tolist()
            return generate_crops(image, instance, centroid, crop_size)

        box = torch.as_tensor(box, dtype=torch.float32).reshape(1, 4) * float(eff_scale)
        windows, scales, keep_half = self.bbox_crop.windows(box, self.crop_size)
        m = pre_crop_size(self.crop_size)
        pre_window = scale_windows(windows, m / self.crop_size)
        corners = window_corners(pre_window)  # (1, 4, 2)
        crop = self._crop_window_from_tensor(image, corners, (m, m))
        if self.bbox_crop.aspect == "letterbox":
            crop = letterbox_crops(crop, keep_half)
        return {
            "instance_image": crop,
            "instance_bbox": corners,
            "instance": points_to_crop(instance[None], pre_window, scales),
            "centroid": torch.full((1, 2), m / 2 - 0.5),
            # Frame -> final-crop geometry (size-matched pixels), for mapping
            # predictions on un-augmented samples back to the frame.
            "crop_window": windows,
            "crop_scale": scales,
            "input_scale": torch.tensor(float(self.scale)),
        }

    def _final_crop(self, sample: Dict) -> Dict:
        """Re-crop the (augmented) oversized crop to ``crop_size`` around its center."""
        if self.bbox_crop is None:
            sample["instance_bbox"] = torch.unsqueeze(
                make_centered_bboxes(
                    sample["centroid"][0], self.crop_size, self.crop_size
                ),
                0,
            )  # (n_samples=1, 4, 2)

            sample["instance_image"] = self._crop_window_from_tensor(
                sample["instance_image"],
                sample["instance_bbox"],
                (self.crop_size, self.crop_size),
            )
            point = sample["instance_bbox"][0][0]
            center_instance = sample["instance"] - point
            centered_centroid = sample["centroid"] - point

            sample["instance"] = center_instance  # (n_samples=1, n_nodes, 2)
            sample["centroid"] = centered_centroid  # (n_samples=1, 2)
            return sample

        # Box-scaled crops: a window of exactly `crop_size` pixels on whole-pixel
        # edges (`pre_crop_size` keeps the parity), i.e. a copy, not a resample.
        origin = sample["centroid"][0] + 0.5 - self.crop_size / 2
        window = torch.cat([origin, origin + self.crop_size])[None]
        sample["instance_bbox"] = window_corners(window)  # (n_samples=1, 4, 2)
        sample["instance_image"] = self._crop_window_from_tensor(
            sample["instance_image"],
            sample["instance_bbox"],
            (self.crop_size, self.crop_size),
        )
        sample["instance"] = sample["instance"] - origin
        sample["centroid"] = sample["centroid"] - origin
        return sample

    def __getitem__(self, index) -> Dict:
        """Return dict with cropped image and confmaps of instance for given index."""
        sample = self.instance_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        inst_idx = sample["inst_idx"]
        video_idx = sample["video_idx"]
        lf_frame_idx = sample["frame_idx"]
        crop_box = sample.get("bbox")

        # The frame may be shared with the in-memory cache; nothing below writes
        # to it in place.
        if self.cache_img is not None:
            instances_list = sample["instances"]
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)]
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            instances_list = lf.instances
            img = self._read_video_frame(lf.video, lf.frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        num_instances = len(instances_list)
        orig_img_height, orig_img_width = img.shape[:2]

        inst = instances_list[inst_idx]
        pts = instance_points(inst, self.supervise_occluded)
        node_weights, pts = self._instance_node_weights(labels_idx, inst, pts)
        instances = torch.from_numpy(pts.astype("float32"))[None]

        # The crop is centered on the instance's labeled points that have
        # coordinates, whether or not occluded estimates are supervised.
        located = torch.from_numpy(located_points(inst).astype("float32"))[None]

        sample, eff_scale = self._extract_pre_crop(img, instances, located, crop_box)

        sample["frame_idx"] = torch.tensor(lf_frame_idx, dtype=torch.int32)
        sample["video_idx"] = torch.tensor(video_idx, dtype=torch.int32)
        sample["num_instances"] = num_instances
        sample["orig_size"] = torch.Tensor([orig_img_height, orig_img_width]).unsqueeze(
            0
        )
        sample["eff_scale"] = torch.tensor(eff_scale, dtype=torch.float32)

        # apply augmentation
        if self.apply_aug:
            if self.intensity_aug is not None:
                (
                    sample["instance_image"],
                    sample["instance"],
                ) = apply_intensity_augmentation(
                    sample["instance_image"],
                    sample["instance"],
                    **self.intensity_aug,
                )

            if self.geometric_aug is not None:
                out = apply_geometric_augmentation(
                    sample["instance_image"],
                    sample["instance"],
                    symmetric_inds=self.symmetric_inds,
                    node_weights=node_weights,
                    **self.geometric_aug,
                )
                sample["instance_image"], sample["instance"] = out[0], out[1]
                if node_weights is not None:
                    node_weights = out[-1]

        # re-crop to original crop size
        sample = self._final_crop(sample)

        # resize the cropped image
        sample["instance_image"], sample["instance"] = apply_resizer(
            sample["instance_image"],
            sample["instance"],
            scale=self.scale,
        )

        # Pad the image (if needed) according max stride
        sample["instance_image"] = apply_pad_to_stride(
            sample["instance_image"], max_stride=self.max_stride
        )

        img_hw = sample["instance_image"].shape[-2:]

        # Drop keypoints pushed outside the crop by augmentation so their target
        # confidence map is empty rather than a partial blob at the crop edge.
        sample["instance"] = filter_oob_points(sample["instance"], img_hw[0], img_hw[1])

        node_weights = self._finalize_node_weights(
            node_weights, sample["instance"], img_hw
        )
        if node_weights is not None:
            sample["node_weights"] = node_weights  # (n_samples=1, n_nodes)

        # Generate confidence maps
        confidence_maps = generate_confmaps(
            sample["instance"],
            img_hw=img_hw,
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
        )

        sample["confidence_maps"] = confidence_maps
        sample["labels_idx"] = labels_idx
        if self.chirality_no_swap is not None:
            sample["chirality_no_swap"] = self.chirality_no_swap[labels_idx]

        return sample


def _bbox_iou(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> float:
    """IoU of two ``(x0, y0, x1, y1)`` axis-aligned boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _match_mask_to_instance(
    inst: sio.Instance, lf_masks: List
) -> Optional["sio.SegmentationMask"]:
    """Find the segmentation mask belonging to ``inst`` on a labeled frame.

    Primary key is the one-way ``mask.instance`` identity link (set by sio and by
    the burned-in pseudo-label data). Falls back to the mask whose image-space
    bounding box best overlaps the instance's keypoint bounding box, so datasets
    without the explicit link still associate correctly.
    """
    if not lf_masks:
        return None
    for m in lf_masks:
        if getattr(m, "instance", None) is inst:
            return m
    # Fallback: max bbox-IoU between the keypoint bbox and each mask's bbox.
    pts = located_points(inst)
    vis = pts[~np.isnan(pts).any(axis=1)]
    if len(vis) == 0:
        return None
    inst_box = (
        float(vis[:, 0].min()),
        float(vis[:, 1].min()),
        float(vis[:, 0].max()),
        float(vis[:, 1].max()),
    )
    best, best_iou = None, 0.0
    for m in lf_masks:
        mx, my, mw, mh = m.bbox  # image-space (x, y, w, h)
        iou = _bbox_iou(inst_box, (mx, my, mx + mw, my + mh))
        if iou > best_iou:
            best, best_iou = m, iou
    return best


def _kp_bbox(inst: sio.Instance) -> Optional[Tuple[float, float, float, float]]:
    """Keypoint bounding box ``(x0, y0, x1, y1)`` of an instance, or None."""
    pts = located_points(inst)
    vis = pts[~np.isnan(pts).any(axis=1)]
    if len(vis) == 0:
        return None
    return (
        float(vis[:, 0].min()),
        float(vis[:, 1].min()),
        float(vis[:, 0].max()),
        float(vis[:, 1].max()),
    )


def _associate_masks(
    instances: List, lf_masks: List
) -> Dict[int, "sio.SegmentationMask"]:
    """One-to-one assign each instance at most one mask on a frame (no reuse).

    Identity links (``mask.instance``) are resolved first and their masks removed
    from the pool; remaining instances are matched to remaining masks by greedy
    descending bbox-IoU (> 0). This prevents two overlapping instances (the
    multi-animal case) from both grabbing the same mask, and prevents an unlinked
    instance from stealing a mask already claimed by another instance's link.
    """
    assigned: Dict[int, "sio.SegmentationMask"] = {}
    used: set = set()
    # 1) Identity links first.
    unlinked = []
    for i, inst in enumerate(instances):
        if inst.is_empty:
            continue
        linked = next(
            (
                m
                for m in lf_masks
                if id(m) not in used and getattr(m, "instance", None) is inst
            ),
            None,
        )
        if linked is not None:
            assigned[i] = linked
            used.add(id(linked))
        else:
            unlinked.append(i)
    # 2) Greedy max-IoU one-to-one for the rest over the remaining masks.
    triples = []
    for i in unlinked:
        ibox = _kp_bbox(instances[i])
        if ibox is None:
            continue
        for m in lf_masks:
            if id(m) in used:
                continue
            mx, my, mw, mh = m.bbox
            iou = _bbox_iou(ibox, (mx, my, mx + mw, my + mh))
            if iou > 0.0:
                triples.append((iou, i, m))
    triples.sort(key=lambda t: -t[0])
    for iou, i, m in triples:
        if i in assigned or id(m) in used:
            continue
        assigned[i] = m
        used.add(id(m))
    return assigned


class CenteredInstanceSegmentationDataset(CenteredInstanceDataset):
    """Dataset for top-down (crop-centered) instance segmentation (#622).

    Subclasses :class:`CenteredInstanceDataset`: reuses the centroid-crop
    pipeline but replaces the keypoint confidence-map GT with a single binary
    foreground mask of ONLY the centered instance (other instances' foreground
    inside the crop is background). The centered instance's full-frame mask is
    captured into the sample index at construction time (via the one-way
    ``mask.instance`` link, with a bbox-IoU fallback), decoded on access, and
    carried through the SAME size-matcher / crop / resize / pad operations as the
    image so it stays pixel-aligned with ``instance_image``; it is then
    downsampled to the segmentation head's output stride.

    Note:
        Augmentation: intensity aug is applied to the image; geometric aug
        (rotation/scale/translate/flip) co-transforms the centered-instance mask with
        the SAME affine matrix as the image+keypoints (nearest-neighbor, re-binarized)
        on the oversized ``sqrt(2)`` crop, which provides rotation headroom before the
        re-crop to ``crop_size``. Erase/mixup stay image-only. Train at ``scale=1.0``
        with crop dims divisible by ``max_stride`` (the mask resize/pad mirror the
        image but are not sub-pixel pad-aware).

    Attributes:
        seg_head_config: Configuration for the segmentation head (``output_stride``).
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        crop_size: int,
        seg_head_config: DictConfig,
        max_stride: int,
        anchor_ind: Optional[int] = None,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
    ) -> None:
        """Initialize class attributes."""
        self.seg_head_config = seg_head_config
        super().__init__(
            labels=labels,
            crop_size=crop_size,
            # The base class only uses confmap_head_config in its (overridden)
            # __getitem__; reuse the seg head config (it carries `output_stride`).
            confmap_head_config=seg_head_config,
            max_stride=max_stride,
            anchor_ind=anchor_ind,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )

    def _get_instance_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Index per (frame, instance), capturing each instance's mask object.

        The associated ``sio.SegmentationMask`` (RLE-compact, picklable) is stored
        in each sample so ``__getitem__`` never needs a live ``Labels`` handle
        (correct under the memory/disk image caching paths). Instances with no
        associated mask are skipped.
        """
        instance_idx_list = []
        n_missing = 0
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                if self.user_instances_only:
                    if lf.user_instances is not None and len(lf.user_instances) > 0:
                        lf.instances = lf.user_instances
                    else:
                        continue
                lf_masks = getattr(lf, "masks", None) or []
                # One-to-one mask<->instance assignment per frame (no mask reused
                # across overlapping instances).
                assigned = _associate_masks(lf.instances, lf_masks)
                for inst_idx, inst in enumerate(lf.instances):
                    if inst.is_empty:
                        continue
                    mask_obj = assigned.get(inst_idx)
                    if mask_obj is None:
                        n_missing += 1
                        continue
                    video_idx = labels[labels_idx].videos.index(lf.video)
                    instance_idx_list.append(
                        {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "inst_idx": inst_idx,
                            "video_idx": video_idx,
                            "instances": (
                                lf.instances if self.cache_img is not None else None
                            ),
                            "frame_idx": lf.frame_idx,
                            "mask_obj": mask_obj,
                        }
                    )
        if n_missing:
            logger.warning(
                f"CenteredInstanceSegmentationDataset: skipped {n_missing} "
                f"instance(s) with no associated segmentation mask."
            )
        return instance_idx_list

    def __getitem__(self, index) -> Dict:
        """Return dict with cropped image and the centered-instance mask GT."""
        from sleap_nn.inference.segmentation_convert import decode_mask_to_image_res

        meta = self.instance_idx_list[index]
        labels_idx = meta["labels_idx"]
        lf_idx = meta["lf_idx"]
        inst_idx = meta["inst_idx"]
        video_idx = meta["video_idx"]
        lf_frame_idx = meta["frame_idx"]

        if self.cache_img is not None:
            instances_list = meta["instances"]
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            instances_list = lf.instances
            img = self._read_video_frame(lf.video, lf.frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        # The crop is centered on labeled points that have coordinates.
        instances = np.stack([located_points(inst) for inst in instances_list], axis=0)
        image = np.expand_dims(image, axis=0)  # (1, C, H, W)
        instances = np.expand_dims(instances, axis=0)  # (1, num, nodes, 2)
        instances = torch.from_numpy(instances.astype("float32"))
        image = torch.from_numpy(image.copy())

        num_instances = instances.shape[1]
        orig_img_height, orig_img_width = image.shape[-2:]
        instances = instances[:, inst_idx]

        # Decode the centered instance's mask and place it on the EXACT full-frame
        # canvas so it shares the image's pixel grid. `decode_mask_to_image_res`
        # returns a partial-frame array for masks carrying a non-identity
        # scale/offset (e.g. a pseudo-label `.slp` written by a top-down seg
        # model); without this placement the mask desyncs from the (full-frame)
        # image under the shared size-matcher/crop and the GT is silently
        # corrupted. Clamp to frame bounds (decoded extent can be +/-1 px).
        mask_np = decode_mask_to_image_res(meta["mask_obj"])
        if mask_np.shape[:2] != (orig_img_height, orig_img_width):
            full = np.zeros((orig_img_height, orig_img_width), dtype=bool)
            h0 = min(mask_np.shape[0], orig_img_height)
            w0 = min(mask_np.shape[1], orig_img_width)
            full[:h0, :w0] = mask_np[:h0, :w0]
            mask_np = full
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_np, dtype=np.float32))[
            None, None
        ]

        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        # Size matcher (apply the SAME geometry to image and mask).
        image, eff_scale = apply_sizematcher(
            image, max_height=self.max_hw[0], max_width=self.max_hw[1]
        )
        mask_t, _ = apply_sizematcher(
            mask_t, max_height=self.max_hw[0], max_width=self.max_hw[1]
        )
        instances = instances * eff_scale

        centroids = generate_centroids(
            instances,
            anchor_ind=self.anchor_ind,
            method=self.centroid_method,
            fallback=self.centroid_fallback,
        )
        instance, centroid = instances[0], centroids[0]

        # Oversized (sqrt(2)) crop for rotation headroom — kept for parity with
        # CenteredInstanceDataset even though geometric aug is skipped here.
        crop_size_aug = (
            (np.array([self.crop_size, self.crop_size]) * np.sqrt(2))
            .astype(np.int32)
            .tolist()
        )
        sample = generate_crops(image, instance, centroid, crop_size_aug)
        # Carry the mask through the IDENTICAL crop bbox.
        mask_t = crop_and_resize(
            mask_t, boxes=sample["instance_bbox"], size=crop_size_aug
        )

        sample["frame_idx"] = torch.tensor(lf_frame_idx, dtype=torch.int32)
        sample["video_idx"] = torch.tensor(video_idx, dtype=torch.int32)
        sample["num_instances"] = num_instances
        sample["orig_size"] = torch.Tensor([orig_img_height, orig_img_width]).unsqueeze(
            0
        )
        sample["eff_scale"] = torch.tensor(eff_scale, dtype=torch.float32)

        # Intensity augmentation on the image only (mask is intensity-invariant).
        if self.apply_aug and self.intensity_aug is not None:
            (
                sample["instance_image"],
                sample["instance"],
            ) = apply_intensity_augmentation(
                sample["instance_image"], sample["instance"], **self.intensity_aug
            )
        # Geometric augmentation: co-transform the centered-instance mask with the
        # SAME flip/affine matrix as the image + keypoints (nearest-neighbor, then
        # re-binarized). The oversized sqrt(2) crop above provides the rotation
        # headroom; the re-crop below trims back to crop_size so no out-of-frame
        # corners reach the model.
        if self.apply_aug and self.geometric_aug is not None:
            (
                sample["instance_image"],
                sample["instance"],
                mask_t,
            ) = apply_geometric_augmentation(
                sample["instance_image"],
                sample["instance"],
                symmetric_inds=self.symmetric_inds,
                masks=mask_t,
                **self.geometric_aug,
            )

        # Re-crop to the exact crop size (same bbox for image and mask).
        sample["instance_bbox"] = torch.unsqueeze(
            make_centered_bboxes(sample["centroid"][0], self.crop_size, self.crop_size),
            0,
        )
        sample["instance_image"] = crop_and_resize(
            sample["instance_image"],
            boxes=sample["instance_bbox"],
            size=(self.crop_size, self.crop_size),
        )
        mask_t = crop_and_resize(
            mask_t, boxes=sample["instance_bbox"], size=(self.crop_size, self.crop_size)
        )
        point = sample["instance_bbox"][0][0]
        sample["instance"] = sample["instance"] - point
        sample["centroid"] = sample["centroid"] - point

        # Resize image + keypoints by scale; match the mask to the image size.
        sample["instance_image"], sample["instance"] = apply_resizer(
            sample["instance_image"], sample["instance"], scale=self.scale
        )
        tgt_hw = sample["instance_image"].shape[-2:]
        if tuple(mask_t.shape[-2:]) != tuple(tgt_hw):
            # Antialiased bilinear, matching the image's ``apply_resizer`` /
            # ``tvf.resize`` above so the mask stays registered to the image
            # (standardized across every seg mask-geometry resize).
            mask_t = F.interpolate(
                mask_t,
                size=(int(tgt_hw[0]), int(tgt_hw[1])),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        # Pad both to the model's max stride (bottom-right).
        sample["instance_image"] = apply_pad_to_stride(
            sample["instance_image"], max_stride=self.max_stride
        )
        mask_t = apply_pad_to_stride(mask_t, max_stride=self.max_stride)

        img_hw = sample["instance_image"].shape[-2:]
        mask_bool = mask_t[0, 0].numpy() > 0.5
        # Single-element list -> the centered instance's mask only (no union),
        # downsampled + thresholded to the seg head's output stride.
        sample["foreground_mask"] = generate_foreground_mask(
            [mask_bool],
            img_hw=img_hw,
            output_stride=self.seg_head_config.output_stride,
        )
        sample["labels_idx"] = labels_idx

        return sample


def _global_identity_label(det, track_names_are_global: bool) -> Optional[str]:
    """The global (cross-video) identity label for one detection, or ``None``.

    A ``sio.Identity`` (``det.identity``, added by sleap-io#535) is the ground-truth
    global animal identity — the same object recognized across videos/sessions — so it
    is the canonical ``global_id`` grouping key when present (matched by ``name``, the
    sleap-io cross-file key). ``sio.Track`` is only a per-video tracklet, so a track
    name is used as the global label ONLY under the ``track_names_are_global`` promise
    (the pre-Identity convention that a track name denotes the same animal everywhere).

    Works for both pose ``Instance`` and ``SegmentationMask`` detections (both carry
    ``identity`` / ``track`` on sleap-io main).
    """
    identity = getattr(det, "identity", None)
    if identity is not None and getattr(identity, "name", None):
        return identity.name
    if track_names_are_global:
        track = getattr(det, "track", None)
        if track is not None and track.name is not None:
            return track.name
    return None


def resolve_embedding_class_names(
    labels: List[sio.Labels],
    track_names_are_global: bool = True,
    user_instances_only: bool = False,
) -> List[str]:
    """Collect the sorted global-identity vocabulary (the ``global_id`` / eval grouping).

    The vocabulary is the set of GLOBAL animal identities — a real ``sio.Identity``
    name when a detection carries one, else its ``sio.Track`` name under the
    ``track_names_are_global`` promise (see :func:`_global_identity_label`). Resolving
    per detection (not per track) means an animal with both an ``Identity`` and a
    per-video ``Track`` contributes only its identity, so identity- and track-labelled
    data share one coherent vocabulary. Scanning BOTH train + val labels and sorting
    gives one consistent vocabulary shared by the train and val datasets.

    With ``user_instances_only`` (``data_config.user_instances_only``), predictions a
    user label on the same frame supersedes are left out, as they are left out of the
    dataset itself (:func:`~sleap_nn.data.utils.embedding_detections`).
    """
    names = set()
    for label in labels:
        for lf in label:
            instances, masks = embedding_detections(lf, user_instances_only)
            for det in instances + masks:
                lab = _global_identity_label(det, track_names_are_global)
                if lab is not None:
                    names.add(lab)
    return sorted(names)


def resolve_embedding_grouping(config: DictConfig) -> Tuple[bool, str]:
    """Return ``(track_names_are_global, id_scope)`` for an embedding training config.

    These two settings decide which detections an :class:`EmbeddingDataset` keeps and
    how it groups them into identities. The per-epoch validation set (built by
    :func:`get_train_val_datasets`) and the post-training retrieval eval
    (:func:`sleap_nn.inference.embedding.embed_labels_for_eval`) both read them here,
    so the metric that selects the checkpoint and the reported one group detections
    the same way.

    Args:
        config: The training config (``data_config`` + ``model_config``), e.g. the
            ``training_config.yaml`` saved next to a trained model.

    Returns:
        ``track_names_are_global`` (``data_config.identity``, default ``False``) and
        the objective's ``positives.scope`` as resolved by
        :func:`~sleap_nn.config.model_config.resolve_embedding_objective`.
    """
    track_names_are_global = bool(
        OmegaConf.select(
            config, "data_config.identity.track_names_are_global", default=False
        )
    )
    objective = OmegaConf.select(
        config,
        "model_config.head_configs.embedding.embedding.objective",
        default=None,
    )
    id_scope = resolve_embedding_objective(objective).positives.scope
    return track_names_are_global, id_scope


# The two detection carriers an embedding model can train on (the same names as
# `sleap_nn.inference.tracking.POSE_CARRIER` / `MASK_CARRIER`).
EMBEDDING_DETECTION_MODES = ("pose", "mask")

# A training / eval mask with fewer foreground pixels (in image pixels) than this is
# not a sample. An EMPTY mask has no center to crop on (the crop fell back to the image
# center: a background crop labelled with that identity), and a few-pixel mask is an
# annotation slip whose burn-in standardize runs over a handful of pixels. Inference
# only skips empty masks (see `EmbeddingDataset(min_mask_area=...)`).
EMBEDDING_MIN_MASK_AREA = 16


def _mask_image_area(mask) -> float:
    """Foreground pixels of a mask, in IMAGE pixels.

    ``mask.area`` counts pixels at the mask's stored resolution; a mask encoded at an
    output stride carries ``scale < 1`` (``image = mask / scale + offset``), so each
    stored pixel covers ``1 / (sx * sy)`` image pixels.
    """
    sx, sy = tuple(getattr(mask, "scale", (1.0, 1.0)) or (1.0, 1.0))
    return float(mask.area) / max(float(sx) * float(sy), 1e-12)


def embedding_preferred_carrier(config: DictConfig) -> Optional[str]:
    """The carrier an embedding model was trained on (``pose`` / ``mask``), if known.

    A file can carry both carriers (top-down segmentation and SAM output are poses
    with linked masks), and the two crop differently (pose centroid vs mask center,
    all-ones vs real mask). A model should embed the carrier it was trained on, so
    training records it in
    ``model_config.head_configs.embedding.embedding.detection_mode``. For a config
    saved before that field existed, ``data_config.preprocessing.burn_in=True`` means
    the model was trained on masks (burn-in needs one); otherwise the carrier is
    unknown and ``None`` is returned (the dataset then counts, see
    :func:`resolve_embedding_detection_mode`).
    """
    explicit = OmegaConf.select(
        config,
        "model_config.head_configs.embedding.embedding.detection_mode",
        default=None,
    )
    if explicit is not None:
        return str(explicit)
    if bool(
        OmegaConf.select(config, "data_config.preprocessing.burn_in", default=False)
    ):
        return "mask"
    return None


def resolve_embedding_detection_mode(
    labels: List[sio.Labels], is_member, preferred: Optional[str] = None
) -> str:
    """Pick the carrier (``pose`` / ``mask``) an embedding dataset crops.

    Counts the detections on each carrier that ``is_member`` accepts (the dataset's
    own membership rule, so identity-only masks and untracked detections count the
    way the dataset will index them) with
    :func:`sleap_nn.inference.tracking.count_carriers`.

    - ``preferred`` (the carrier the model trains / was trained on, see
      :func:`embedding_preferred_carrier`) wins whenever it holds any member; if it
      holds none the other carrier is used.
    - With no preference, the carrier holding MORE members wins. Ties go to masks:
      the historical rule, and so the carrier every model saved before
      ``detection_mode`` was recorded was trained on when its file held both.
      (``count_carriers``' own tie rule, pose, answers a different question: which
      carrier to TRACK when both carry vectors.)
    """
    from sleap_nn.inference.tracking import count_carriers  # lazy: no import cycle

    n_pose = n_mask = 0
    for label in labels:
        counts = count_carriers(label, is_member)
        n_pose += counts.n_pose_with
        n_mask += counts.n_mask_with
    n_with = {"pose": n_pose, "mask": n_mask}
    if preferred is not None:
        if preferred not in EMBEDDING_DETECTION_MODES:
            raise ValueError(
                f"Unknown embedding detection_mode {preferred!r}; choose one of "
                f"{'|'.join(EMBEDDING_DETECTION_MODES)}."
            )
        if n_with[preferred] > 0:
            return preferred
        other = "mask" if preferred == "pose" else "pose"
        if n_with[other] > 0:
            logger.warning(
                f"Embedding carrier: the model uses the {preferred} carrier "
                "(head_configs.embedding.embedding.detection_mode, or masks under "
                f"burn_in), but these labels hold no {preferred} sample; using their "
                f"{n_with[other]} {other} detection(s) instead."
            )
            return other
        return preferred
    if n_mask == 0:
        return "pose"
    return "mask" if n_mask >= n_pose else "pose"


def predict_embedding_carrier(carriers, preferred: Optional[str] = None):
    """The carrier :func:`resolve_embedding_detection_mode` will pick, before the labels exist.

    Knowing only WHICH carriers will hold detections (e.g. from the model types of a
    detection stack), not how many: the preferred (trained) carrier if it is among
    them, else the only one there is.

    Args:
        carriers: The carriers (``pose`` / ``mask``) the labels will hold.
        preferred: :func:`embedding_preferred_carrier` of the model.

    Returns:
        ``pose`` / ``mask``, or ``None`` when the choice depends on the counts (both
        carriers and no preference) or there will be no carrier at all.
    """
    carriers = set(carriers)
    if preferred in carriers:
        return preferred
    if len(carriers) == 1:
        return next(iter(carriers))
    return None


class EmbeddingMembership:
    """Which detections an embedding dataset uses, and the groups they fall in.

    The one statement of the rules, shared by :class:`EmbeddingDataset` (its index and
    its carrier choice) and by the trainer's setup-time checks (crop sizing, "can any
    batch hold a negative?"), which run before any dataset is built.

    A detection is **usable** unless it is a prediction that a user label on the same
    frame supersedes, under ``user_instances_only``
    (:func:`~sleap_nn.data.utils.superseded_predictions`: a ``PredictedInstance`` whose
    track a user ``Instance`` carries, a ``PredictedSegmentationMask`` a user mask
    adopted), an empty pose (every point NaN), or a mask with fewer than
    ``min_mask_area`` image pixels. A usable detection is a **member** when the scope
    can group it:

    - ``tracklet``: it carries a ``sio.Track``.
    - ``global_id``: it has a global identity in ``class_names`` (a ``sio.Identity``
      name, or its track name under ``track_names_are_global``).
    - ``aug_view``: always. The scope is self-supervised: each detection is its own
      group, so unlabeled data trains.
    - ``include_untracked`` (inference): always, with the placeholder group ``0``.

    Args:
        class_names: The global-identity vocabulary
            (:func:`resolve_embedding_class_names`).
        id_scope: ``global_id`` | ``tracklet`` | ``aug_view``.
        track_names_are_global: A track name counts as a global identity.
        user_instances_only: Leave out predictions a user label on the same frame
            supersedes.
        include_untracked: Inference: every usable detection is a member.
        min_mask_area: Masks with fewer image pixels are not usable.
        labels: The labels the detections come from. Required with
            ``user_instances_only``: whether a prediction is superseded is a property
            of its frame, so it is resolved here, once per frame.
    """

    def __init__(
        self,
        class_names: List[str],
        id_scope: str = "global_id",
        track_names_are_global: bool = True,
        user_instances_only: bool = False,
        include_untracked: bool = False,
        min_mask_area: float = EMBEDDING_MIN_MASK_AREA,
        labels: Optional[List[sio.Labels]] = None,
    ) -> None:
        """Store the rules; group ids are assigned as detections are grouped."""
        self.class_names = list(class_names)
        self._class_index = {name: i for i, name in enumerate(self.class_names)}
        self.id_scope = id_scope
        self.track_names_are_global = bool(track_names_are_global)
        self.user_instances_only = bool(user_instances_only)
        self.include_untracked = bool(include_untracked)
        self.min_mask_area = float(min_mask_area)
        # `id`s of the predictions a user label on their frame supersedes.
        self._superseded: set = set()
        if self.user_instances_only:
            if labels is None:
                raise ValueError(
                    "EmbeddingMembership(user_instances_only=True) needs the labels, "
                    "to find the predictions a user label supersedes."
                )
            for label in labels:
                for lf in label:
                    self._superseded |= superseded_predictions(lf)
        # Dense ids for tracklets (`tracklet` training groups; the eval fallback of a
        # detection with no global identity) and per-detection `aug_view` groups.
        self._tracklet_vocab: Dict[tuple, int] = {}
        self._n_detection_groups = 0

    def skip_reason(self, det) -> Optional[str]:
        """Why a detection is not a member, or ``None`` if it is one."""
        if id(det) in self._superseded:
            return "superseded by a user label (data_config.user_instances_only)"
        if isinstance(det, sio.SegmentationMask):
            if _mask_image_area(det) < max(self.min_mask_area, 1.0):
                return "empty mask" if det.area == 0 else "tiny mask"
        elif getattr(det, "is_empty", False):
            return "empty pose"
        if self.include_untracked or self.id_scope == "aug_view":
            return None
        if self.id_scope == "tracklet":
            return None if getattr(det, "track", None) is not None else "no track"
        label = _global_identity_label(det, self.track_names_are_global)
        if label is None or label not in self._class_index:
            return "no global identity"
        return None

    def is_member(self, det) -> bool:
        """Whether a detection is a sample (side-effect free)."""
        return self.skip_reason(det) is None

    def group(self, det, labels_idx: int, video_idx: int) -> Optional[Tuple[int, int]]:
        """Return ``(group_id, global_group_id)`` for a member, or ``None`` to skip.

        ``group_id`` is the TRAINING positive key: the global-identity index for
        ``global_id``, a dense per-``(labels, video, track)`` tracklet id for
        ``tracklet``, or a per-detection id for ``aug_view``.

        ``global_group_id`` is the eval grouping: the global-identity index in
        ``[0, len(class_names))``; for a detection with no global identity, its own
        tracklet (or, untracked under ``aug_view``, itself) keyed
        ``len(class_names) + id`` so it cannot share an id with an identity.

        Assigns ids, so call it once per indexed detection, in index order.
        """
        if not self.is_member(det):
            return None
        if self.include_untracked:
            # Inference: grouping is a training-only concern.
            return 0, 0
        global_label = _global_identity_label(det, self.track_names_are_global)
        gid = self._class_index.get(global_label) if global_label is not None else None
        track = getattr(det, "track", None)
        track_name = track.name if track is not None else None
        if self.id_scope == "tracklet":
            tid = self._tracklet_vocab.setdefault(
                (labels_idx, video_idx, track_name), len(self._tracklet_vocab)
            )
            # Identity indices and tracklet ids both count up from 0. Shift the
            # tracklet fallback past the identities: returning a bare `tid` made
            # tracklet k and identity k one group in the retrieval metrics.
            return tid, (gid if gid is not None else len(self.class_names) + tid)
        if self.id_scope == "aug_view":
            group_id = self._n_detection_groups
            self._n_detection_groups += 1
            if gid is not None:
                return group_id, gid
            key = (
                (labels_idx, video_idx, track_name)
                if track is not None
                else ("detection", group_id)
            )
            fallback = self._tracklet_vocab.setdefault(key, len(self._tracklet_vocab))
            return group_id, len(self.class_names) + fallback
        return gid, gid


def embedding_membership_from_config(
    config: DictConfig,
    labels: List[sio.Labels],
    *,
    user_instances_only: Optional[bool] = None,
) -> EmbeddingMembership:
    """The training :class:`EmbeddingMembership` of an embedding config.

    Reads the same settings :func:`get_train_val_datasets` builds the datasets from
    (identity grouping, ``user_instances_only``) and the vocabulary of ``labels`` (the
    train + val labels), for checks that must run before the datasets exist.
    """
    track_names_are_global, id_scope = resolve_embedding_grouping(config)
    if user_instances_only is None:
        user_instances_only = bool(
            OmegaConf.select(config, "data_config.user_instances_only", default=True)
        )
    class_names = resolve_embedding_class_names(
        labels,
        track_names_are_global=track_names_are_global,
        user_instances_only=user_instances_only,
    )
    return EmbeddingMembership(
        class_names,
        id_scope=id_scope,
        track_names_are_global=track_names_are_global,
        user_instances_only=user_instances_only,
        labels=labels,
    )


def embedding_training_groups(
    labels: List[sio.Labels], membership: EmbeddingMembership, detection_mode: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(group_ids, video_ids, frame_ids)`` of the crops an embedding dataset would index.

    The per-crop arrays :class:`GroupAwareBatchSampler` draws batches from, computed
    from the labels alone (no image decode) so the objective can be checked against
    them before the dataset is built and cached. ``video_ids`` are unique across
    labels files, like :attr:`EmbeddingDataset.video_ids`.
    """
    groups, videos, frames = [], [], []
    video_vocab: Dict[tuple, int] = {}
    for labels_idx, label in enumerate(labels):
        video_index = {id(v): i for i, v in enumerate(label.videos)}
        for lf in label:
            dets = (
                (getattr(lf, "masks", None) or [])
                if detection_mode == "mask"
                else lf.instances
            )
            video_idx = video_index[id(lf.video)]
            for det in dets:
                group = membership.group(det, labels_idx, video_idx)
                if group is None:
                    continue
                groups.append(group[0])
                videos.append(
                    video_vocab.setdefault((labels_idx, video_idx), len(video_vocab))
                )
                frames.append(lf.frame_idx)
    return (
        np.asarray(groups, np.int64),
        np.asarray(videos, np.int64),
        np.asarray(frames, np.int64),
    )


def _mask_bbox_midpoint(mask_bool: np.ndarray) -> Tuple[float, float]:
    """Return the ``(cx, cy)`` midpoint of a boolean mask's bounding box.

    Robust to concave masks whose center-of-mass falls off the instance. Falls back
    to the image center when the mask is empty.
    """
    ys, xs = np.where(mask_bool)
    if xs.size == 0:
        h, w = mask_bool.shape[:2]
        return float(w) / 2.0, float(h) / 2.0
    cx = (float(xs.min()) + float(xs.max())) / 2.0
    cy = (float(ys.min()) + float(ys.max())) / 2.0
    return cx, cy


class EmbeddingDataset(BaseDataset):
    """Dataset for the ``embedding`` (crop -> vector, re-ID) model type.

    One sample per member detection of ONE carrier (see :class:`EmbeddingMembership`
    for which detections are members under each scope: tracked ones for ``tracklet``,
    identified ones for ``global_id``, every one for ``aug_view`` and for inference's
    ``include_untracked``). The carrier is the ``detection_mode``:

    - ``mask``: an ``lf.masks`` entry; the fixed-square crop is centered on the mask
      center-of-mass (or bounding-box midpoint) and carries the binary mask crop.
    - ``pose``: an ``lf.instances`` keypoint detection; the crop is centered on
      the pose centroid (anchor node with a per-instance mean-of-visible-nodes
      fallback) and carries an all-ones mask.

    The ``detection_mode`` argument names the carrier the model trains / was trained
    on; it is used whenever it holds a member, otherwise the carrier holding more
    members is (see :func:`resolve_embedding_detection_mode`).

    Returns the grayscale crop, a mask crop, and per-crop metadata (``video_idx``,
    ``frame_idx``, ``group_id``, ``global_group_id``, ``item_id``). When ``apply_aug``
    is set, two independently-augmented views (``instance_image`` / ``_view2``) are
    produced for the two-view contrastive loss using the standard config-driven
    augmentation; otherwise a single un-augmented view is returned (val / inference).

    The ``group_id`` keys the training groups: the global-identity index for
    ``global_id`` scope, a per-``(labels, video, track)`` tracklet id for ``tracklet``
    scope, or a per-detection id for ``aug_view``. ``global_group_id`` is the grouping
    used for evaluation: the global-identity index, or, for a detection with no global
    identity, its own tracklet (untracked under ``aug_view``: itself) in a separate id
    range (see :meth:`EmbeddingMembership.group`). The per-epoch validation and the
    post-training eval both group on it. The global identity of a detection is its real
    ``sio.Identity`` name when present, else its ``sio.Track`` name under
    ``track_names_are_global`` (see :func:`_global_identity_label`).

    Attributes:
        crop_size: Side length of the square crop (should be divisible by max_stride).
        class_names: Ordered global-identity vocabulary (the ``global_id`` group space;
            ``sio.Identity`` names, or track names under ``track_names_are_global``).
        embedding_head_config: The head leaf config (carries ``output_stride`` and the
            optional pose ``anchor_part``).
        id_scope: Training-group key: ``global_id`` | ``tracklet`` | ``aug_view``.
        track_names_are_global: Treat a ``sio.Track`` name as a global animal identity
            for detections lacking a ``sio.Identity`` (the pre-Identity convention).
        membership: The :class:`EmbeddingMembership` deciding which detections are
            samples and their groups.
        detection_mode: The carrier cropped: ``pose`` or ``mask``.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        crop_size: int,
        class_names: List[str],
        embedding_head_config: DictConfig,
        max_stride: int,
        id_scope: str = "global_id",
        track_names_are_global: bool = True,
        crop_centering: str = "auto",
        include_untracked: bool = False,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = True,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        apply_aug: bool = False,
        scale: float = 1.0,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        frame_cache_size: int = 0,
        detection_mode: Optional[str] = None,
        min_mask_area: float = EMBEDDING_MIN_MASK_AREA,
    ) -> None:
        """Initialize class attributes.

        ``frame_cache_size`` keeps the last N decoded frames when ``cache_img`` is
        ``None``. Inference enumerates samples frame by frame, so ``1`` decodes each
        frame once instead of once per detection; ``0`` (default) keeps the
        decode-per-sample behavior for training, whose sampler has no frame
        locality.

        ``user_instances_only`` leaves out the predictions (``PredictedInstance`` and
        ``PredictedSegmentationMask``) that a user label on the same frame supersedes;
        it is ignored under
        ``include_untracked``, and the tracked-only inference path passes ``False``,
        so inference embeds predictions. ``detection_mode`` is the preferred carrier
        (``pose`` / ``mask``, ``None`` to count). ``min_mask_area`` is the smallest
        mask (in image pixels) that is a sample; inference passes ``1`` (skip only
        empty masks).
        """
        self.crop_size = crop_size
        self.class_names = list(class_names)
        self.embedding_head_config = embedding_head_config
        self._frame_cache = (
            _FrameLRU(int(frame_cache_size)) if frame_cache_size > 0 else None
        )
        if detection_mode is not None and detection_mode not in (
            EMBEDDING_DETECTION_MODES
        ):
            raise ValueError(
                f"Unknown embedding detection_mode {detection_mode!r}; choose one of "
                f"{'|'.join(EMBEDDING_DETECTION_MODES)}."
            )
        self._preferred_mode = detection_mode
        # `group_id` keying: global identity (global_id), per-(video, track) tracklet,
        # or per detection (aug_view); see `EmbeddingMembership.group`.
        self.id_scope = id_scope
        # Whether a `sio.Track` name doubles as a global animal identity for detections
        # without a real `sio.Identity` (the pre-Identity convention).
        self.track_names_are_global = bool(track_names_are_global)
        # Mask-mode crop center: `auto`/`mask_com` -> mask center-of-mass; `bbox` ->
        # mask bounding-box midpoint (robust to concave masks). Pose-mode centering is
        # driven by `anchor_part` regardless of this knob.
        if crop_centering not in ("auto", "mask_com", "bbox"):
            message = (
                f"Unknown crop_centering '{crop_centering}'; choose one of "
                f"auto|mask_com|bbox."
            )
            logger.error(message)
            raise ValueError(message)
        self.crop_centering = crop_centering
        # Inference re-tracking (WF2): when True, enumerate EVERY detection — tracked
        # or not — and assign a placeholder ``group_id=0`` (unused at inference). The
        # default (training / offline-retrieval) keeps the member-only enumeration,
        # where ``group_id`` is the real training-group key. Set before super().__init__
        # because the base ctor calls the overridden ``_get_lf_idx_list``.
        self.include_untracked = include_untracked
        self.membership = EmbeddingMembership(
            self.class_names,
            id_scope=id_scope,
            track_names_are_global=track_names_are_global,
            # Inference embeds predictions: `include_untracked` means every detection.
            user_instances_only=user_instances_only and not include_untracked,
            include_untracked=include_untracked,
            min_mask_area=min_mask_area,
            labels=labels,
        )
        # `scale` is NOT applied to embedding crops, at training or at inference: the
        # crop path sizes the frame via max_hw, crops crop_size around the detection,
        # and never resizes by `scale` (inference reuses this dataset, and
        # `EmbeddingLayer.predict` does no resizing of its own). Say so, since a
        # non-1.0 value otherwise looks like it shrinks the animal in the crop.
        if float(scale) != 1.0:
            logger.warning(
                f"data_config.preprocessing.scale={scale} is ignored for the embedding "
                "model: crops are sized by max_height/max_width and crop_size only, "
                "at training and inference alike. Use crop_size (or max_height/"
                "max_width) to change how large the animal appears in the crop."
            )
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            # Two-view contrastive aug now reuses the standard skia augmentation
            # (config-driven) per-crop in __getitem__ (CPU-side, like every other
            # dataset) instead of a bespoke GPU reimplementation in the LM.
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )
        # Anchor node for pose-centroid centering (Stage 1). Resolved against the
        # skeleton; falls back per-instance to the mean of visible nodes (the topdown
        # convention via `generate_centroids`).
        self.anchor_part = OmegaConf.select(
            embedding_head_config, "anchor_part", default=None
        )
        self.anchor_ind = None
        if self.anchor_part is not None:
            for label in labels:
                if label.skeletons:
                    names = label.skeletons[0].node_names
                    if self.anchor_part in names:
                        self.anchor_ind = names.index(self.anchor_part)
                    break
        # (method, fallback) for the crop center. Resolved after `anchor_ind` so an
        # `anchor_part` absent from the skeleton degrades to the fallback rather
        # than raising, matching this dataset's lenient anchor resolution (#586).
        self.centroid_method, self.centroid_fallback = degrade_anchor_if_unresolved(
            *centroid_method_from_config(embedding_head_config), self.anchor_ind
        )

        # Detection mode: masks (crop on the mask center-of-mass) vs keypoint instances
        # (crop on the pose centroid, no mask) -- the preferred (trained) carrier when
        # it holds a member, else the one holding more.
        self.detection_mode = self._detect_mode(labels)
        if self.detection_mode == "pose":
            self.mask_idx_list = self._get_instance_idx_list(labels)
        else:
            self.mask_idx_list = self._get_mask_idx_list(labels)
        # Per-crop arrays for the group-aware batch sampler.
        self.group_ids = np.array([m["group_id"] for m in self.mask_idx_list], np.int64)
        # Video identity must be unique ACROSS labels files. `video_idx` indexes ONE
        # file's `labels.videos`, so video 0 of file A and video 0 of file B shared an
        # id: a cross-file pair at the same frame then looked like a same-video,
        # same-frame pair -- a "known negative" under `restrict_same_video=True` -- and
        # `GroupAwareBatchSampler`'s same-video guarantee silently spanned two files.
        # `video_idx` is kept as-is for image loading, which is per file.
        self._video_id_vocab: dict = {}
        for meta in self.mask_idx_list:
            key = (meta["labels_idx"], meta["video_idx"])
            meta["video_id"] = self._video_id_vocab.setdefault(
                key, len(self._video_id_vocab)
            )
        self.video_ids = np.array([m["video_id"] for m in self.mask_idx_list], np.int64)
        self.frame_ids = np.array(
            [m["frame_idx"] for m in self.mask_idx_list], np.int64
        )

    def _detect_mode(self, labels: List[sio.Labels]) -> str:
        """The carrier to crop: ``"mask"`` or ``"pose"`` (keypoints).

        Counts each carrier's MEMBERS (:meth:`EmbeddingMembership.is_member`, so
        identity-only masks count under ``global_id`` and every detection counts under
        ``include_untracked``) and applies :func:`resolve_embedding_detection_mode`:
        the preferred ``detection_mode`` when it holds a member, else the carrier with
        more members (ties to masks).

        Counting only TRACKED detections, as this once did, sent identity-only masks
        (the sleap-io #535 style) to pose mode and an empty dataset. Deciding on "any
        mask anywhere", as it did before that, let a single user-GT mask flip a whole
        pose-only ``.slp`` to mask mode.
        """
        return resolve_embedding_detection_mode(
            labels, self.membership.is_member, preferred=self._preferred_mode
        )

    def _is_member(self, det) -> bool:
        """Whether a detection is a sample (see :class:`EmbeddingMembership`)."""
        return self.membership.is_member(det)

    def _resolve_group(self, det, labels_idx, video_idx):
        """Return ``(group_id, global_group_id)`` for a detection, or ``None`` to skip."""
        return self.membership.group(det, labels_idx, video_idx)

    def _warn_skipped(self, skipped: Dict[str, int], carrier: str) -> None:
        """Say how many detections were left out, and why."""
        if not skipped:
            return
        reasons = ", ".join(f"{n} {why}" for why, n in sorted(skipped.items()))
        logger.warning(
            f"EmbeddingDataset: skipped {sum(skipped.values())} {carrier} "
            f"detection(s) under scope='{self.id_scope}': {reasons}."
        )

    def _get_instance_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Index per member keypoint instance (pose mode).

        Centroid via the topdown :func:`generate_centroids` (anchor node with a
        per-instance fallback to the mean of visible nodes).
        """
        idx_list = []
        skipped: Dict[str, int] = {}
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                for inst_idx, inst in enumerate(lf.instances):
                    video_idx = labels[labels_idx].videos.index(lf.video)
                    reason = self.membership.skip_reason(inst)
                    if reason is not None:
                        skipped[reason] = skipped.get(reason, 0) + 1
                        continue
                    pts = torch.from_numpy(located_points(inst)).to(
                        torch.float32
                    )  # (n_nodes,2)
                    centroid = generate_centroids(
                        pts.unsqueeze(0),
                        anchor_ind=self.anchor_ind,
                        method=self.centroid_method,
                        fallback=self.centroid_fallback,
                    )[
                        0
                    ]  # (x, y) in original image coords
                    # NaN or inf (a node at inf, or past float32's range): no crop
                    # window exists, so the detection is skipped like a NaN one.
                    if not torch.isfinite(centroid).all():
                        skipped["no centroid"] = skipped.get("no centroid", 0) + 1
                        continue
                    group_id, global_group_id = self._resolve_group(
                        inst, labels_idx, video_idx
                    )
                    centroid = centroid.numpy().astype(np.float32)
                    idx_list.append(
                        {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "instance_idx": inst_idx,
                            "video_idx": video_idx,
                            "frame_idx": lf.frame_idx,
                            "centroid": centroid,
                            # Object-exact source detection (same ``sio.Instance`` held
                            # by ``labels``), parallel to the mask path's ``mask_obj``,
                            # so the embedding writer can attach the vector to it.
                            "mask_obj": inst,
                            "group_id": group_id,
                            "global_group_id": global_group_id,
                        }
                    )
        self._warn_skipped(skipped, "pose")
        return idx_list

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Index frames carrying >=1 member mask OR instance (so the image cache covers them).

        Mask-only (gerbil) data carries no user *instances* and pose (fly) data carries
        no *masks*, so the base ``_get_lf_idx_list`` (which filters on user instances)
        can leave the image cache empty. Index on either a member ``lf.masks`` or a
        member ``lf.instances``. Runs before ``detection_mode`` is set, so it is
        mode-agnostic.
        """
        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None) or []
                has_member = any(self._is_member(m) for m in lf_masks) or any(
                    self._is_member(inst) for inst in lf.instances
                )
                if has_member:
                    video_idx = labels[labels_idx].videos.index(lf.video)
                    lf_idx_list.append(
                        {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "video_idx": video_idx,
                            "frame_idx": lf.frame_idx,
                            "is_negative": False,
                            "instances": None,
                        }
                    )
        return lf_idx_list

    def _get_mask_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Index per member mask, capturing the (picklable) mask object + its group id."""
        mask_idx_list = []
        skipped: Dict[str, int] = {}
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None) or []
                for mask_idx, mask_obj in enumerate(lf_masks):
                    video_idx = labels[labels_idx].videos.index(lf.video)
                    reason = self.membership.skip_reason(mask_obj)
                    if reason is not None:
                        skipped[reason] = skipped.get(reason, 0) + 1
                        continue
                    group_id, global_group_id = self._resolve_group(
                        mask_obj, labels_idx, video_idx
                    )
                    # The crop center, once, from the run-length encoding (see
                    # `_mask_crop_center`); `mask_image_hw` is how far the mask
                    # reaches, to tell whether a frame clips it.
                    rects = mask_foreground_rects(mask_obj)
                    has_rects = rects.shape[0] > 0
                    mask_idx_list.append(
                        {
                            "labels_idx": labels_idx,
                            "lf_idx": lf_idx,
                            "mask_idx": mask_idx,
                            "video_idx": video_idx,
                            "frame_idx": lf.frame_idx,
                            "mask_obj": mask_obj,
                            "group_id": group_id,
                            "global_group_id": global_group_id,
                            "mask_center": (
                                mask_rects_center(rects, self.crop_centering)
                                if has_rects
                                else None
                            ),
                            "mask_image_hw": (
                                (int(rects[:, 1].max()), int(rects[:, 3].max()))
                                if has_rects
                                else None
                            ),
                        }
                    )
        self._warn_skipped(skipped, "mask")
        return mask_idx_list

    def __len__(self) -> int:
        """Return the number of mask crops."""
        return len(self.mask_idx_list)

    def __getitem__(self, index) -> Dict:
        """Return one grayscale crop + a mask crop + metadata.

        Mask mode: crop centered on the mask COM, carrying the binary mask crop.
        Pose mode: crop centered on the pose centroid (mean of visible keypoints),
        carrying an all-ones mask (no segmentation; train maskless via
        ``preprocessing.burn_in=false``).
        """
        meta = self.mask_idx_list[index]
        labels_idx, lf_idx = meta["labels_idx"], meta["lf_idx"]

        # The frame is shared with the image caches: nothing below writes to it.
        if self.cache_img is not None and self.cache_img == "memory":
            img = self.cache[(labels_idx, lf_idx)]
        elif self.cache_img is not None and self.cache_img == "disk":
            img = np.array(
                Image.open(f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg")
            )
        else:
            img = self._read_frame(labels_idx, lf_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        if self._is_size_matched(img.shape[0], img.shape[1]):
            # The size matcher leaves this frame as it is: crop from the window the
            # crop reads (the same bytes, see `_crop_window`).
            if "centroid" in meta:  # pose mode
                instance_image, instance_mask = self._crop_pose_window(img, meta)
            else:  # mask mode
                instance_image, instance_mask = self._crop_mask_window(img, meta)
            return self._pack_sample(instance_image, instance_mask, meta, index)

        image = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())

        if "centroid" in meta:  # pose mode
            instance_image, instance_mask = self._crop_pose(image, meta)
        else:  # mask mode
            instance_image, instance_mask = self._crop_mask(image, meta)
        return self._pack_sample(instance_image, instance_mask, meta, index)

    def _read_frame(self, labels_idx: int, lf_idx: int) -> np.ndarray:
        """Decode one frame, reusing the last ``frame_cache_size`` decodes.

        The returned array is shared with the cache; callers must not modify it in
        place (``__getitem__`` copies before any transform).
        """
        if self._frame_cache is None:
            lf = self.labels_list[labels_idx][lf_idx]
            return self._read_video_frame(lf.video, lf.frame_idx)
        key = (labels_idx, lf_idx)
        img = self._frame_cache.get(key)
        if img is None:
            lf = self.labels_list[labels_idx][lf_idx]
            img = self._read_video_frame(lf.video, lf.frame_idx)
            self._frame_cache.put(key, img)
        return img

    def _is_size_matched(self, height: int, width: int) -> bool:
        """Whether the size matcher (``max_hw``) leaves a ``height x width`` frame as is."""
        max_h, max_w = self.max_hw
        return (max_h is None or int(max_h) == int(height)) and (
            max_w is None or int(max_w) == int(width)
        )

    def _crop_window(self, frame: np.ndarray, cx: float, cy: float, mask_rects=None):
        """Crop ``crop_size`` around ``(cx, cy)``, reading only the window it samples.

        Returns what the size-matched case of :meth:`_crop_pose` / :meth:`_crop_mask`
        returned, byte for byte: the same box and the same Skia transform, fed a
        window of the frame (:func:`crop_and_resize_skia_window`), and the mask
        rasterized over that window only. A crop no longer costs a full-frame
        tensor copy, mask decode, colour conversion and RGBA copy.

        The exception is an RGB frame converted to grey. torchvision's conversion
        accumulates with ``add_(..., alpha=...)``, whose vectorized loop may use a
        fused multiply-add and its scalar tail loop not, so a pixel's grey level can
        depend on where it falls in the tensor. The conversion still runs on the
        whole frame, as before, and the window is taken after it.

        Args:
            frame: The ``(H, W, C)`` frame; read, never written.
            cx: Crop center x, in frame pixels.
            cy: Crop center y, in frame pixels.
            mask_rects: The mask's :func:`mask_foreground_rects` (mask mode), or
                ``None`` for pose mode's all-ones mask.
        """
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        size = (self.crop_size, self.crop_size)
        bbox = make_centered_bboxes(
            torch.tensor([cx, cy], dtype=torch.float32),
            self.crop_size,
            self.crop_size,
        ).unsqueeze(0)
        y0, y1, x0, x1 = crop_window_bounds(bbox, frame_hw)
        if frame.shape[2] == 3 and self.ensure_grayscale and not self.ensure_rgb:
            full = np.expand_dims(np.transpose(frame, (2, 0, 1)), axis=0)
            window = convert_to_grayscale(torch.from_numpy(full.copy()))[
                ..., y0:y1, x0:x1
            ]
        else:
            # A copy, never a view: the frame can be a cache entry, and a decoded
            # RGB frame has a negative channel stride (BGR -> RGB), which
            # `ascontiguousarray` keeps on an EMPTY window (a crop off the frame).
            window = np.transpose(frame[y0:y1, x0:x1], (2, 0, 1)).copy(order="C")
            window = torch.from_numpy(window).unsqueeze(0)
            if self.ensure_rgb:
                window = convert_to_rgb(window)
        instance_image = crop_and_resize_skia_window(
            window, (x0, y0), frame_hw, bbox, size
        )
        if mask_rects is None:
            # No segmentation in pose mode: an all-ones mask.
            instance_mask = torch.ones((1, 1) + size, dtype=torch.float32)
        else:
            mask_window = rasterize_rects(mask_rects, y0, y1, x0, x1)
            mask_window = torch.from_numpy(mask_window.astype(np.float32))[None, None]
            instance_mask = crop_and_resize_skia_window(
                mask_window, (x0, y0), frame_hw, bbox, size
            )
        return instance_image, instance_mask

    def _mask_crop_center(self, meta, rects, frame_hw) -> Tuple[float, float]:
        """The mask crop's center on a size-matched frame.

        The one computed at index time, unless the frame clips the mask (a top-down
        crop mask spilling off the frame, a mask grid larger than the frame): then
        the center of the part inside the frame, as the full-frame path computes it.
        """
        reach = meta.get("mask_image_hw")
        if (
            meta.get("mask_center") is not None
            and reach[0] <= frame_hw[0]
            and reach[1] <= frame_hw[1]
        ):
            return meta["mask_center"]
        return mask_rects_center(
            clip_rects(rects, frame_hw), self.crop_centering, frame_hw
        )

    def _crop_mask_window(self, frame: np.ndarray, meta):
        """:meth:`_crop_mask` of a size-matched ``(H, W, C)`` frame, from its window."""
        rects = mask_foreground_rects(meta["mask_obj"])
        cx, cy = self._mask_crop_center(meta, rects, frame.shape[:2])
        return self._crop_window(frame, cx, cy, mask_rects=rects)

    def _crop_pose_window(self, frame: np.ndarray, meta):
        """:meth:`_crop_pose` of a size-matched ``(H, W, C)`` frame, from its window."""
        cx, cy = float(meta["centroid"][0]), float(meta["centroid"][1])
        return self._crop_window(frame, cx, cy)

    def _crop_mask(self, image, meta):
        """Crop centered on the mask COM; return ``(image_crop, mask_crop)``.

        ``image`` is the ``(1, C, H, W)`` frame. A frame the size matcher leaves as
        is is cropped from its window (:meth:`_crop_mask_window`); one it resizes
        is resized and cropped whole.
        """
        from sleap_nn.inference.segmentation_convert import decode_mask_to_image_res

        orig_h, orig_w = image.shape[-2:]
        if self._is_size_matched(orig_h, orig_w):
            return self._crop_mask_window(image[0].permute(1, 2, 0).numpy(), meta)
        mask_np = decode_mask_to_image_res(meta["mask_obj"])
        if mask_np.shape[:2] != (orig_h, orig_w):
            full = np.zeros((orig_h, orig_w), dtype=bool)
            h0 = min(mask_np.shape[0], orig_h)
            w0 = min(mask_np.shape[1], orig_w)
            full[:h0, :w0] = mask_np[:h0, :w0]
            mask_np = full
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_np, dtype=np.float32))[
            None, None
        ]

        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        image, _ = apply_sizematcher(
            image, max_height=self.max_hw[0], max_width=self.max_hw[1]
        )
        mask_t, _ = apply_sizematcher(
            mask_t, max_height=self.max_hw[0], max_width=self.max_hw[1]
        )

        mask_bool = mask_t[0, 0].numpy() > 0.5
        if self.crop_centering == "bbox":
            cx, cy = _mask_bbox_midpoint(mask_bool)
        else:  # "auto" / "mask_com"
            cx, cy = _compute_mask_centroids([mask_bool])[0]
        bbox = make_centered_bboxes(
            torch.tensor([cx, cy], dtype=torch.float32),
            self.crop_size,
            self.crop_size,
        ).unsqueeze(0)
        instance_image = crop_and_resize(
            image, boxes=bbox, size=(self.crop_size, self.crop_size)
        )
        instance_mask = crop_and_resize(
            mask_t, boxes=bbox, size=(self.crop_size, self.crop_size)
        )
        return instance_image, instance_mask

    def _crop_pose(self, image, meta):
        """Crop centered on the pose centroid; return ``(image_crop, ones_mask)``.

        ``image`` is the ``(1, C, H, W)`` frame; a size-matched one is cropped from
        its window (:meth:`_crop_pose_window`).
        """
        if self._is_size_matched(*image.shape[-2:]):
            return self._crop_pose_window(image[0].permute(1, 2, 0).numpy(), meta)
        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        image, ratio = apply_sizematcher(
            image, max_height=self.max_hw[0], max_width=self.max_hw[1]
        )
        cx = float(meta["centroid"][0]) * ratio
        cy = float(meta["centroid"][1]) * ratio
        bbox = make_centered_bboxes(
            torch.tensor([cx, cy], dtype=torch.float32),
            self.crop_size,
            self.crop_size,
        ).unsqueeze(0)
        instance_image = crop_and_resize(
            image, boxes=bbox, size=(self.crop_size, self.crop_size)
        )
        # No segmentation in pose mode: an all-ones mask (burn-in is a no-op; train
        # maskless via preprocessing.burn_in=false).
        instance_mask = torch.ones(
            (1, 1, self.crop_size, self.crop_size), dtype=torch.float32
        )
        return instance_image, instance_mask

    def _apply_crop_aug(self, image, mask):
        """Apply the standard config-driven skia aug to a crop + its mask.

        Reuses sleap-nn's :func:`apply_intensity_augmentation` /
        :func:`apply_geometric_augmentation` (the same functions every other dataset
        uses) instead of a bespoke GPU reimplementation: the mask co-transforms under
        the SAME affine via the ``masks=`` arg, and a placeholder keypoint rides along
        (the crop has no keypoints) and is discarded. Returns ``(image, mask)``.
        """
        # (n_samples=1, n_inst=1, n_nodes=1, 2) center placeholder for the keypoint
        # co-transform the skia aug expects; its output is ignored.
        dummy = torch.full((1, 1, 1, 2), float(self.crop_size) / 2.0)
        if self.intensity_aug is not None:
            image, _ = apply_intensity_augmentation(image, dummy, **self.intensity_aug)
        if self.geometric_aug is not None:
            image, _, mask = apply_geometric_augmentation(
                image, dummy, masks=mask, symmetric_inds=None, **self.geometric_aug
            )
        return image, mask

    def _pack_sample(self, instance_image, instance_mask, meta, index):
        """Pack one crop into a sample dict.

        Training (``apply_aug=True``): emit TWO independently-augmented views
        (``instance_image``/``instance_image_view2`` + masks) for the two-view
        contrastive loss. Val / inference (``apply_aug=False``): emit one un-augmented
        view (``instance_image``) only.
        """
        sample = {
            "group_id": torch.tensor(meta["group_id"], dtype=torch.int64),
            "global_group_id": torch.tensor(
                meta.get("global_group_id", meta["group_id"]), dtype=torch.int64
            ),
            "video_idx": torch.tensor(meta["video_idx"], dtype=torch.int64),
            # `video_id` (global, see __init__) is what the contrastive masks key
            # same-frame / same-video on; `video_idx` stays per-file for image loading.
            "video_id": torch.tensor(
                meta.get("video_id", meta["video_idx"]), dtype=torch.int64
            ),
            "frame_idx": torch.tensor(meta["frame_idx"], dtype=torch.int64),
            "item_id": torch.tensor(index, dtype=torch.int64),
            "labels_idx": meta["labels_idx"],
        }
        if self.apply_aug:
            img1, m1 = self._apply_crop_aug(instance_image, instance_mask)
            img2, m2 = self._apply_crop_aug(instance_image, instance_mask)
            sample["instance_image"] = img1.to(torch.float32)
            sample["instance_mask"] = (m1 > 0.5).to(torch.float32)
            sample["instance_image_view2"] = img2.to(torch.float32)
            sample["instance_mask_view2"] = (m2 > 0.5).to(torch.float32)
        else:
            sample["instance_image"] = instance_image.to(torch.float32)
            sample["instance_mask"] = (instance_mask > 0.5).to(torch.float32)
        return sample


class TopDownCenteredInstanceMultiClassDataset(CenteredInstanceDataset):
    """Dataset class for instance-centered confidence map ID models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        anchor_ind: Index of the node to use as the anchor point, based on its index in the
            ordered list of skeleton nodes.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        crop_size: Crop size of each instance for centered-instance model. If `scale` is provided, then the cropped image will be resized according to `scale`.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
            (required keys: `sigma`, `output_stride`, `part_names` and `anchor_part` depending on the model type ).
        class_vectors_head_config: DictConfig object with all the keys in the `head_config` section.
            (required keys: `classes`, `num_fc_layers`, `num_fc_units`, `output_stride`, `loss_weight`).
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        crop_size: int,
        confmap_head_config: DictConfig,
        class_vectors_head_config: DictConfig,
        max_stride: int,
        anchor_ind: Optional[int] = None,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        bbox_crop: Optional[BBoxCropSpec] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            labels=labels,
            crop_size=crop_size,
            confmap_head_config=confmap_head_config,
            max_stride=max_stride,
            anchor_ind=anchor_ind,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            bbox_crop=bbox_crop,
        )
        self.class_vectors_head_config = class_vectors_head_config
        self.class_names = self.class_vectors_head_config.classes

    def __getitem__(self, index) -> Dict:
        """Return dict with cropped image and confmaps of instance for given index."""
        sample = self.instance_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        inst_idx = sample["inst_idx"]
        video_idx = sample["video_idx"]
        lf_frame_idx = sample["frame_idx"]
        crop_box = sample.get("bbox")

        # The frame may be shared with the in-memory cache; nothing below writes
        # to it in place.
        if self.cache_img is not None:
            instances_list = sample["instances"]
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)]
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            instances_list = lf.instances
            img = self._read_video_frame(lf.video, lf.frame_idx)

        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        num_instances = len(instances_list)
        orig_img_height, orig_img_width = img.shape[:2]

        inst = instances_list[inst_idx]
        instances = torch.from_numpy(
            instance_points(inst, self.supervise_occluded).astype("float32")
        )[None]

        # get class vectors
        track_ids = torch.Tensor(
            [
                (
                    self.class_names.index(instances_list[idx].track.name)
                    if instances_list[idx].track is not None
                    else -1
                )
                for idx in range(num_instances)
            ]
        ).to(torch.int32)
        class_vectors = make_class_vectors(
            class_inds=track_ids,
            n_classes=torch.tensor(len(self.class_names), dtype=torch.int32),
        )

        # The crop is centered on the instance's labeled points that have
        # coordinates, whether or not occluded estimates are supervised.
        located = torch.from_numpy(located_points(inst).astype("float32"))[None]

        sample, eff_scale = self._extract_pre_crop(img, instances, located, crop_box)

        sample["frame_idx"] = torch.tensor(lf_frame_idx, dtype=torch.int32)
        sample["video_idx"] = torch.tensor(video_idx, dtype=torch.int32)
        sample["num_instances"] = num_instances
        sample["orig_size"] = torch.Tensor([orig_img_height, orig_img_width]).unsqueeze(
            0
        )
        sample["eff_scale"] = torch.tensor(eff_scale, dtype=torch.float32)

        # apply augmentation
        if self.apply_aug:
            if self.intensity_aug is not None:
                (
                    sample["instance_image"],
                    sample["instance"],
                ) = apply_intensity_augmentation(
                    sample["instance_image"],
                    sample["instance"],
                    **self.intensity_aug,
                )

            if self.geometric_aug is not None:
                (
                    sample["instance_image"],
                    sample["instance"],
                ) = apply_geometric_augmentation(
                    sample["instance_image"],
                    sample["instance"],
                    symmetric_inds=self.symmetric_inds,
                    **self.geometric_aug,
                )

        # re-crop to original crop size
        sample = self._final_crop(sample)

        # resize image
        sample["instance_image"], sample["instance"] = apply_resizer(
            sample["instance_image"],
            sample["instance"],
            scale=self.scale,
        )

        # Pad the image (if needed) according max stride
        sample["instance_image"] = apply_pad_to_stride(
            sample["instance_image"], max_stride=self.max_stride
        )

        img_hw = sample["instance_image"].shape[-2:]

        # Drop keypoints pushed outside the crop by augmentation so their target
        # confidence map is empty rather than a partial blob at the crop edge.
        sample["instance"] = filter_oob_points(sample["instance"], img_hw[0], img_hw[1])

        # Generate confidence maps
        confidence_maps = generate_confmaps(
            sample["instance"],
            img_hw=img_hw,
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
        )

        sample["class_vectors"] = class_vectors[inst_idx].to(torch.float32)

        sample["confidence_maps"] = confidence_maps
        sample["labels_idx"] = labels_idx

        return sample


class CentroidDataset(BaseDataset):
    """Dataset class for centroid models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        anchor_ind: Index of the node to use as the anchor point, based on its index in the
            ordered list of skeleton nodes.
        anchor_inds: Experimental: indices of several anchor nodes, in order of
            preference (``anchor_part`` given as a list). Only the anchors a file
            labels count (its ``provenance["labeled_nodes"]``; all of them without
            one). Each instance is anchored on the first of those it has located,
            else on the fallback, as with ``anchor_ind``. Frames of a file that
            labels none of them get no centroids and weight 0 on the centroid map
            (``node_weights`` of shape ``(1, 1)``, emitted for every sample in this
            mode). ``None`` (default): ``anchor_ind`` alone, as before.
        file_scales: Experimental per-file input scales (see `BaseDataset`).
        use_user_centroids: Selects the single dataset-wide centroid source.
            `True` trains on user-annotated centroids (``UserCentroid``); `False`
            computes every centroid from instance keypoints (``anchor_ind`` node,
            else mean of visible nodes). Frames that cannot supply a target in
            the chosen mode are dropped so the head never sees a per-frame mix of
            the two sources. If `None`, the mode is inferred from the labels
            (user centroids present -> `True`) and a warning is emitted; callers
            that care about train/val consistency should pass it explicitly
            (``get_train_val_datasets`` does, via ``centroid_source``).
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
        (required keys: `sigma`, `output_stride` and `anchor_part` depending on the model type ).
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    # Keep frames that have user centroids but no pose instances (the centroid
    # model can train on a bare centroid; other models can't). See BaseDataset.
    _include_centroid_only_frames: bool = True

    def __init__(
        self,
        labels: List[sio.Labels],
        confmap_head_config: DictConfig,
        max_stride: int,
        anchor_ind: Optional[int] = None,
        use_user_centroids: Optional[bool] = None,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        anchor_inds: Optional[List[int]] = None,
        file_scales: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            file_scales=file_scales,
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        self.anchor_ind = anchor_ind
        self.anchor_inds = list(anchor_inds) if anchor_inds is not None else None
        #: Per labels file, the listed anchors its `labeled_nodes` mask has (all of
        #: them without a mask), in order of preference (anchor-list mode only).
        self._file_anchors = None
        if self.anchor_inds is not None:
            self._file_anchors = []
            for x in labels:
                mask = (
                    get_labeled_nodes_weights(x)
                    if x is not None and x.skeletons
                    else None
                )
                self._file_anchors.append(
                    [
                        a
                        for a in self.anchor_inds
                        if mask is None or (a < len(mask) and mask[a] > 0)
                    ]
                )
            unanchored = [i for i, a in enumerate(self._file_anchors) if not a]
            if unanchored:
                logger.warning(
                    f"CentroidDataset: labels file(s) {unanchored} label none of the "
                    "anchor_part nodes; their frames get zero centroid loss."
                )
        self.confmap_head_config = confmap_head_config
        # (method, fallback) for the centroid TARGET, resolved once from the head
        # config so the trained target and inference agree (#586).
        self.centroid_method, self.centroid_fallback = degrade_anchor_if_unresolved(
            *centroid_method_from_config(confmap_head_config), anchor_ind
        )

        # Resolve ONE centroid source for the whole dataset so the head is never
        # trained against a per-frame mix of user-annotated and computed
        # centroids. ``get_train_val_datasets`` resolves this (respecting the
        # ``centroid_source`` config and sharing the decision across splits) and
        # passes an explicit bool. When constructed directly (e.g. in tests)
        # without it, infer from this dataset's frames and warn loudly — a
        # silently-chosen target is a subtle training footgun.
        if use_user_centroids is None:
            self.use_user_centroids = any(
                entry.get("user_centroids") for entry in self.lf_idx_list
            )
            src = "user-annotated" if self.use_user_centroids else "computed"
            logger.warning(
                "CentroidDataset: centroid source not specified; inferred "
                "'%s' centroids from the labels for ALL frames. Pass "
                "use_user_centroids explicitly (or set centroid_source in the "
                "config) to silence this.",
                src,
            )
        else:
            self.use_user_centroids = bool(use_user_centroids)

        # Enforce the resolved mode by dropping frames that cannot supply a
        # target in that mode (keeping them would force the per-frame fallback,
        # i.e. the mix we are eliminating). The two modes are mirror images:
        #   - user mode:     keep frames with a user centroid (+ negatives);
        #                    drop pose-only frames that have no user centroid.
        #   - computed mode: keep frames with a pose instance (+ negatives);
        #                    drop centroid-only frames that have no pose.
        # Negative frames (empty target) are valid in both modes.
        def _keeps(entry: Dict) -> bool:
            if entry.get("is_negative"):
                return True
            if self.use_user_centroids:
                return bool(entry.get("user_centroids"))
            return bool(entry.get("has_pose_instances"))

        n_before = len(self.lf_idx_list)
        self.lf_idx_list = [e for e in self.lf_idx_list if _keeps(e)]
        n_dropped = n_before - len(self.lf_idx_list)
        if n_dropped:
            if self.use_user_centroids:
                reason = (
                    "have pose instances but no UserCentroid annotation; annotate "
                    "centroids on them or set centroid_source='computed'"
                )
            else:
                reason = (
                    "have UserCentroid annotations but no pose instance; add pose "
                    "labels or set centroid_source='user'"
                )
            logger.warning(
                "CentroidDataset: dropped %d/%d frame(s) that %s.",
                n_dropped,
                n_before,
                reason,
            )

        # First-class centroid annotations may outnumber the pose instances in a
        # frame. The per-sample centroid target must have a fixed slot count so
        # the default collate can stack a batch, so grow ``max_instances`` to
        # cover the largest user-centroid count (cheap: reads the plain-float
        # lists already stored on ``lf_idx_list``, no h5py access).
        max_user_centroids = 0
        for entry in self.lf_idx_list:
            uc = entry.get("user_centroids")
            if uc is not None and len(uc) > max_user_centroids:
                max_user_centroids = len(uc)
        if max_user_centroids > self.max_instances:
            self.max_instances = max_user_centroids

        # Node count of the pose skeleton, used to shape the all-NaN placeholder
        # instances tensor for centroid-only frames (frames with user centroids
        # but no pose instance) so a batch mixing those with normal frames still
        # collates to a uniform instances shape.
        self._n_nodes = 1
        if labels and labels[0].skeletons and labels[0].skeletons[0].nodes:
            self._n_nodes = len(labels[0].skeletons[0].nodes)

    def _build_imageonly_sample(
        self, img: np.ndarray, frame_idx: int, video_idx: int
    ) -> Dict:
        """Build a sample dict for a centroid-only frame (no pose instances).

        Mirrors ``process_lf``'s output but with an all-NaN placeholder
        ``instances`` tensor of shape ``(1, max_instances, n_nodes, 2)`` — there
        are no pose instances, yet the shape must match normal frames so a batch
        collates uniformly. ``process_lf`` returns ``None`` for zero instances,
        so this path handles the pure-centroid case; the centroid target itself
        comes from ``user_centroids`` in ``__getitem__``.
        """
        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img_height, img_width = image.shape[-2:]
        image = np.expand_dims(image, axis=0)  # (n_samples=1, C, H, W)
        instances = torch.full(
            (1, self.max_instances, self._n_nodes, 2), torch.nan, dtype=torch.float32
        )
        return {
            "image": torch.from_numpy(image.copy()),
            "instances": instances,
            "video_idx": torch.tensor(video_idx, dtype=torch.int32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "orig_size": torch.Tensor([img_height, img_width]).unsqueeze(0),
            "num_instances": 0,
        }

    def _build_user_centroid_target(
        self, user_centroids: List[List[float]], scale: float, n_slots: int
    ) -> torch.Tensor:
        """Build the centroid confmap target from user-annotated centroids.

        Produces a tensor with the same shape/semantics ``generate_centroids``
        returns and that ``generate_multiconfmaps(..., is_centroids=True)``
        consumes: ``(n_samples=1, n_slots, 2)``, NaN-padded to ``n_slots`` so
        batches collate uniformly. ``scale`` maps the raw annotation
        coordinates into the preprocessed (size-matched + resized) image frame
        that the instance-derived path already operates in.
        """
        uc = torch.tensor(user_centroids, dtype=torch.float32) * scale  # (n_user, 2)
        n_user = uc.shape[0]
        if n_user < n_slots:
            pad = torch.full((n_slots - n_user, 2), torch.nan, dtype=torch.float32)
            uc = torch.cat([uc, pad], dim=0)
        elif n_user > n_slots:  # defensive; __init__ grows max_instances to avoid this
            uc = uc[:n_slots]
        return uc.unsqueeze(0)  # (1, n_slots, 2)

    def _list_anchor_centroids(
        self, points: torch.Tensor, n_instances: int, anchors: List[int]
    ) -> Tuple[torch.Tensor, float]:
        """Centroids for an ``anchor_inds`` list, and the frame's centroid weight.

        Args:
            points: ``(1, max_instances, n_nodes, 2)`` preprocessed points; the first
                ``n_instances`` rows are the frame's instances.
            n_instances: Number of instances in the frame.
            anchors: The listed anchors the frame's file labels, in order.

        Returns:
            ``(centroids, weight)``: ``(1, max_instances, 2)`` centroids and the
            frame's weight. Each instance takes its first anchor with a location,
            else the configured fallback, as with a single anchor. When the file
            labels none of the anchors, every centroid is NaN and the weight is
            ``0.0`` (no centroid at a fallback location); else ``1.0``.
        """
        centroids = torch.full(points.shape[:-2] + (2,), torch.nan)
        if not anchors:
            return centroids, 0.0 if n_instances > 0 else 1.0
        fallback = self.centroid_fallback or DEFAULT_ANCHOR_FALLBACK
        for i in range(n_instances):
            for a in anchors:
                if torch.isfinite(points[0, i, a]).all():
                    centroids[0, i] = points[0, i, a]
                    break
            else:
                centroids[0, i] = reduce_points(points[0, i], fallback)
        return centroids, 1.0

    def __getitem__(self, index) -> Dict:
        """Return dict with image and confmaps for centroids for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        lf_frame_idx = sample["frame_idx"]
        # Captured before ``sample`` is reassigned to the processed-frame dict.
        user_centroids = sample.get("user_centroids")

        if sample.get("is_negative", False):
            sample = self._load_negative_sample(sample)
        else:
            if self.cache_img is not None:
                instances = sample["instances"]
                if self.cache_img == "disk":
                    img = np.array(
                        Image.open(
                            f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                        )
                    )
                elif self.cache_img == "memory":
                    img = self.cache[(labels_idx, lf_idx)].copy()
            else:
                lf = self.labels_list[labels_idx][lf_idx]
                instances = lf.instances
                img = self._read_video_frame(lf.video, lf.frame_idx)
            if img.ndim == 2:
                img = np.expand_dims(img, axis=2)

            # get dict
            sample = process_lf(
                instances_list=instances,
                img=img,
                frame_idx=lf_frame_idx,
                video_idx=video_idx,
                max_instances=self.max_instances,
                user_instances_only=self.user_instances_only,
                # Centroids come from every labeled point with coordinates.
                supervise_occluded=True,
            )
            # `process_lf` returns None when the frame has no (user) instances.
            # For the centroid model that is a valid pure-centroid frame (kept by
            # `_get_lf_idx_list` because it has user centroids); build an
            # image-only sample and let the centroid target come from
            # `user_centroids` below.
            if sample is None:
                sample = self._build_imageonly_sample(img, lf_frame_idx, video_idx)

        if self.ensure_rgb:
            sample["image"] = convert_to_rgb(sample["image"])
        elif self.ensure_grayscale:
            sample["image"] = convert_to_grayscale(sample["image"])

        if self.file_scales is not None:
            # experimental per-file scale, padded to max_hw (no size matcher)
            sample = self._apply_file_scale(sample, labels_idx)
            eff_scale = float(sample["eff_scale"])
        else:
            # size matcher
            sample["image"], eff_scale = apply_sizematcher(
                sample["image"],
                max_height=self.max_hw[0],
                max_width=self.max_hw[1],
            )
            sample["instances"] = sample["instances"] * eff_scale
            sample["eff_scale"] = torch.tensor(eff_scale, dtype=torch.float32)

        # resize image
        sample["image"], sample["instances"] = apply_resizer(
            sample["image"],
            sample["instances"],
            scale=self.scale,
        )

        # Build the centroid target from the single dataset-wide source resolved
        # in ``__init__`` (``self.use_user_centroids``) — never a per-frame mix.
        # In user mode every kept non-negative frame carries a user centroid
        # (frame filtering guarantees it); negative frames have none and fall to
        # the computed path, which yields an all-NaN (empty) target as intended.
        if self.use_user_centroids and user_centroids:
            # Raw annotation coords -> preprocessed frame: instances were scaled
            # by ``eff_scale`` then by ``self.scale`` (apply_resizer) above.
            centroids = self._build_user_centroid_target(
                user_centroids,
                scale=eff_scale * self.scale,
                n_slots=sample["instances"].shape[1],
            )
            # The confmap generator and validation GT slice ``[:num_instances]``;
            # align the count with the number of user centroids.
            sample["num_instances"] = min(len(user_centroids), centroids.shape[1])
            centroid_weight = 1.0
        elif self.anchor_inds is not None:
            centroids, centroid_weight = self._list_anchor_centroids(
                sample["instances"],
                int(sample["num_instances"]),
                self._file_anchors[labels_idx],
            )
        else:
            # get the centroids based on the anchor idx
            centroids = generate_centroids(
                sample["instances"],
                anchor_ind=self.anchor_ind,
                method=self.centroid_method,
                fallback=self.centroid_fallback,
            )

        sample["centroids"] = centroids
        if self.anchor_inds is not None:
            # Zero loss on the frame's centroid map when its file labels no anchor.
            sample["node_weights"] = torch.tensor([[centroid_weight]])

        # Pad the image (if needed) according max stride
        sample["image"] = apply_pad_to_stride(
            sample["image"], max_stride=self.max_stride
        )

        # apply augmentation
        if self.apply_aug:
            if self.intensity_aug is not None:
                sample["image"], sample["centroids"] = apply_intensity_augmentation(
                    sample["image"],
                    sample["centroids"],
                    **self.intensity_aug,
                )

            if self.geometric_aug is not None:
                sample["image"], sample["centroids"] = apply_geometric_augmentation(
                    sample["image"],
                    sample["centroids"],
                    # Centroids are one point per instance (no node axis), so no
                    # symmetric swap applies — just mirror the coordinates.
                    symmetric_inds=[],
                    **self.geometric_aug,
                )

        img_hw = sample["image"].shape[-2:]

        # Generate confidence maps
        confidence_maps = generate_multiconfmaps(
            sample["centroids"],
            img_hw=img_hw,
            num_instances=sample["num_instances"],
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
            is_centroids=True,
        )

        sample["centroids_confidence_maps"] = confidence_maps
        sample["labels_idx"] = labels_idx
        if self.use_negative_frames:
            sample["is_negative"] = self.lf_idx_list[index].get("is_negative", False)

        return sample


class SingleInstanceDataset(BaseDataset):
    """Dataset class for single-instance models.

    Attributes:
        max_stride: Scalar integer specifying the maximum stride that the image must be
            divisible by.
        user_instances_only: `True` if only user labeled instances should be used for training. If `False`,
            both user labeled and predicted instances would be used.
        ensure_rgb: (bool) True if the input image should have 3 channels (RGB image). If input has only one
        channel when this is set to `True`, then the images from single-channel
        is replicated along the channel axis. If the image has three channels and this is set to False, then we retain the three channels. Default: `False`.
        ensure_grayscale: (bool) True if the input image should only have a single channel. If input has three channels (RGB) and this
        is set to True, then we convert the image to grayscale (single-channel)
        image. If the source image has only one channel and this is set to False, then we retain the single channel input. Default: `False`.
        intensity_aug: Intensity augmentation configuration. Can be:
            - String: One of ['uniform_noise', 'gaussian_noise', 'contrast', 'brightness']
            - List of strings: Multiple intensity augmentations from the allowed values
            - Dictionary: Custom intensity configuration
            - None: No intensity augmentation applied
        geometric_aug: Geometric augmentation configuration. Can be:
            - String: One of ['rotation', 'scale', 'translate', 'erase_scale', 'mixup']
            - List of strings: Multiple geometric augmentations from the allowed values
            - Dictionary: Custom geometric configuration
            - None: No geometric augmentation applied
        scale: Factor to resize the image dimensions by, specified as a float. Default: 1.0.
        apply_aug: `True` if augmentations should be applied to the data pipeline,
            else `False`. Default: `False`.
        max_hw: Maximum height and width of images across the labels file. If `max_height` and
           `max_width` in the config is None, then `max_hw` is used (computed with
            `sleap_nn.data.providers.get_max_height_width`). Else the values in the config
            are used.
        cache_img: String to indicate which caching to use: `memory` or `disk`. If `None`,
            the images aren't cached and loaded from the `.slp` file on each access.
        cache_img_path: Path to save the `.jpg` files. If `None`, current working dir is used.
        use_existing_imgs: Use existing imgs/ chunks in the `cache_img_path`.
        confmap_head_config: DictConfig object with all the keys in the `head_config` section.
        (required keys: `sigma`, `output_stride` and `part_names` depending on the model type ).
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        labels_list: List of `sio.Labels` objects. Used to store the labels in the cache. (only used if `cache_img` is `None`)
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        confmap_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        node_loss_mask: bool = True,
        unlabeled_points: str = "absent",
        supervise_occluded: bool = True,
        file_scales: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            node_loss_mask=node_loss_mask,
            unlabeled_points=unlabeled_points,
            supervise_occluded=supervise_occluded,
            file_scales=file_scales,
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        self.confmap_head_config = confmap_head_config

    def __getitem__(self, index) -> Dict:
        """Return dict with image and confmaps for instance for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        lf_frame_idx = sample["frame_idx"]

        if sample.get("is_negative", False):
            sample = self._load_negative_sample(sample)
            kept = []
        else:
            if self.cache_img is not None:
                instances = sample["instances"]
                if self.cache_img == "disk":
                    img = np.array(
                        Image.open(
                            f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                        )
                    )
                elif self.cache_img == "memory":
                    img = self.cache[(labels_idx, lf_idx)].copy()
            else:
                lf = self.labels_list[labels_idx][lf_idx]
                instances = lf.instances
                img = self._read_video_frame(lf.video, lf.frame_idx)
            if img.ndim == 2:
                img = np.expand_dims(img, axis=2)

            # get dict, plus the instances it kept for the node weights below
            sample, kept = process_lf(
                instances_list=instances,
                img=img,
                frame_idx=lf_frame_idx,
                video_idx=video_idx,
                max_instances=self.max_instances,
                user_instances_only=self.user_instances_only,
                supervise_occluded=self.supervise_occluded,
                return_instances=True,
            )

        # Per-node loss weights from the file mask and the instance's flags.
        node_weights = self._frame_node_weights(labels_idx, kept)
        if node_weights is not None:
            sample["node_weights"] = node_weights

        sample = self._apply_file_scale(sample, labels_idx)
        sample = self._apply_common_preprocessing(sample)

        img_hw = sample["image"].shape[-2:]

        # Drop keypoints pushed outside the image by augmentation so their target
        # confidence map is empty rather than a partial blob at the image edge.
        sample["instances"] = filter_oob_points(
            sample["instances"], img_hw[0], img_hw[1]
        )

        if node_weights is not None:
            sample["node_weights"] = self._finalize_node_weights(
                sample["node_weights"],
                sample["instances"],
                img_hw,
                is_negative=bool(self.lf_idx_list[index].get("is_negative", False)),
            )

        # Generate confidence maps
        confidence_maps = generate_confmaps(
            sample["instances"],
            img_hw=img_hw,
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
        )

        sample["confidence_maps"] = confidence_maps
        sample["labels_idx"] = labels_idx
        if self.use_negative_frames:
            sample["is_negative"] = self.lf_idx_list[index].get("is_negative", False)

        return sample


class SingleInstanceTiledDataset(BaseDataset):
    """Single-instance dataset that emits fixed-size tiles instead of whole frames.

    Phase-A tiled training dataset. Each frame is decomposed into overlapping
    square tiles (foreground-aware random draws for training, a deterministic
    grid for validation). A frame is decoded/`process_lf`/channel-coerced/scaled
    once (cached in a per-worker LRU) and reused across all of its tiles; each
    tile is then sliced out (`extract_tile`, sizematcher bypassed), optionally
    geometrically augmented via the halo path, and its per-tile confidence maps
    are generated on tile-local coordinates.

    Emits one sample per ``(frame, tile-slot)``; ``__len__`` is the total number
    of tile slots. Returned samples match the ``SingleInstanceDataset`` key
    contract (plus an ``int32`` ``tile_origin`` of shape ``(2,)``), so the
    default collate applies with no custom ``collate_fn``.

    Single-instance keeps one pose per frame: on multi-instance labels a one-time
    warning is emitted (foreground sampling uses all keypoints and inference
    decodes a single global peak per node).
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        confmap_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        tiling: Optional[Union[DictConfig, Any]] = None,
        base_seed: int = 0,
    ) -> None:
        """Initialize class attributes."""
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
            tiling=tiling,
            output_stride=confmap_head_config.output_stride,
            base_seed=base_seed,
        )
        self.confmap_head_config = confmap_head_config

        # Per-(frame, tile-slot) descriptors + contiguous per-frame index blocks.
        self.tile_idx_list = self._get_tile_idx_list(labels)
        self.frame_blocks = self._build_frame_blocks(self.tile_idx_list)

        if self.max_instances > 1:
            logger.warning(
                "SingleInstanceTiledDataset received labels with more than one "
                "instance per frame. Single-instance models keep one pose per "
                "frame: all keypoints seed foreground tile sampling and inference "
                "decodes a single global peak per node."
            )

    def __len__(self) -> int:
        """Return the number of tile samples (frames x tiles-per-frame)."""
        return len(self.tile_idx_list)

    def _read_frame(self, d: Dict) -> Tuple[np.ndarray, List[sio.Instance]]:
        """Read a frame's raw image + instances (cache/disk/labels), restoring 2D->3D.

        Mirrors the cache/disk/labels-list read in ``SingleInstanceDataset``.
        """
        labels_idx = d["labels_idx"]
        lf_idx = d["lf_idx"]
        if self.cache_img is not None:
            instances = d["instances"]
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            instances = lf.instances
            img = self._read_video_frame(lf.video, lf.frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        return img, instances

    def _to_sized_frame(self, frame: Dict) -> Dict:
        """Channel-coerce + `apply_resizer(scale)` so the LRU stores sized frames.

        Applies the ensure_rgb/grayscale + ``scale`` prefix once, up front, so the
        cached frame (and every tile sliced from it) is already in the model's
        input space. ``_apply_common_preprocessing`` therefore does not re-scale.
        """
        if self.ensure_rgb:
            frame["image"] = convert_to_rgb(frame["image"])
        elif self.ensure_grayscale:
            frame["image"] = convert_to_grayscale(frame["image"])
        frame["image"], frame["instances"] = apply_resizer(
            frame["image"], frame["instances"], scale=self.scale
        )
        return frame

    def __getitem__(self, index) -> Dict:
        """Return dict with image + confmaps for one tile of one frame."""
        d = self.tile_idx_list[index]
        labels_idx = d["labels_idx"]
        epoch = int(self._epoch)

        # Decode the full frame once per (labels_idx, lf_idx), via per-worker LRU.
        # The cached value is the fully sized frame dict (image, instances +
        # per-frame metadata); tiles clone from it so the cache stays pristine.
        frame = (
            self._frame_lru().get((labels_idx, d["lf_idx"]))
            if not d["is_negative"]
            else None
        )
        if frame is None:
            if d["is_negative"]:
                frame = self._load_negative_sample(d)
            else:
                img, instances = self._read_frame(d)
                frame = process_lf(
                    instances_list=instances,
                    img=img,
                    frame_idx=d["frame_idx"],
                    video_idx=d["video_idx"],
                    max_instances=self.max_instances,
                    user_instances_only=self.user_instances_only,
                    supervise_occluded=self.supervise_occluded,
                )
            frame = self._to_sized_frame(frame)
            if not d["is_negative"]:
                self._frame_lru().put((labels_idx, d["lf_idx"]), frame)

        sample = {
            "image": frame["image"].clone(),
            "instances": frame["instances"].clone(),
            "video_idx": frame["video_idx"],
            "frame_idx": frame["frame_idx"],
            "orig_size": frame["orig_size"],
            "num_instances": frame["num_instances"],
        }

        # Resolve the tile origin: pinned for grid/val, drawn for train.
        if d["is_grid"]:
            sample["tile_origin"] = d["tile_origin"]
        else:
            rng = np.random.default_rng(
                tile_sample_seed(
                    self.base_seed,
                    epoch,
                    d["video_idx"],
                    d["frame_idx"],
                    d["sample_k"],
                )
            )
            centers = frame_foreground_centers(sample["instances"])
            sample["tile_origin"] = draw_tile_origin(
                centers,
                sample["image"].shape[-2:],
                self.tile_size,
                d["sample_k"],
                self.samples_per_frame,
                self.tile_fg_fraction,
                self.center_jitter,
                rng,
                pos_ratio=0.0 if d["is_negative"] else 1.0,
            )
            sample["aug_seed"] = tile_sample_seed(
                self.base_seed,
                epoch,
                d["video_idx"],
                d["frame_idx"],
                d["sample_k"],
                salt=1,
            )

        sample = self._apply_common_preprocessing(sample)

        img_hw = sample["image"].shape[-2:]

        # min_visible_keypoints: drop instances with too few in-tile keypoints
        # BEFORE OOB/confmap generation so a barely-clipped instance at a seam
        # does not seed a partial blob.
        inst = sample["instances"]
        inside = (
            (inst[..., 0] >= 0)
            & (inst[..., 0] < img_hw[1])
            & (inst[..., 1] >= 0)
            & (inst[..., 1] < img_hw[0])
        )
        keep = inside.sum(dim=-1) >= self.min_visible_keypoints
        inst[~keep] = torch.nan
        sample["instances"] = inst

        # NaN out remaining OOB keypoints at final tile resolution, then confmaps.
        sample["instances"] = filter_oob_points(
            sample["instances"], img_hw[0], img_hw[1]
        )
        sample["confidence_maps"] = generate_confmaps(
            sample["instances"],
            img_hw=img_hw,
            sigma=self.confmap_head_config.sigma,
            output_stride=self.confmap_head_config.output_stride,
        )

        sample["labels_idx"] = labels_idx
        if self.use_negative_frames:
            sample["is_negative"] = d["is_negative"]

        # Drop the transient aug seed so the batch collates uniformly.
        sample.pop("aug_seed", None)

        return sample


class _RepeatSampler:
    """Batch sampler that replays a wrapped batch sampler without end.

    Each pass over the wrapped sampler advances the epoch of whichever
    sampler in the chain exposes ``set_epoch`` (the batch sampler itself or
    the index sampler it draws from). Pass ``k`` uses the epoch that sampler
    had when iteration began plus ``k``. The epoch is set here rather than
    left to Lightning because persistent workers already request the next
    pass's indices before Lightning's ``set_epoch`` call arrives.

    Attributes:
        sampler: The wrapped batch sampler.
    """

    def __init__(self, sampler):
        """Wrap a batch sampler.

        Args:
            sampler: Batch sampler to replay; yields lists of indices.
        """
        self.sampler = sampler

    def _epoch_owner(self):
        """Return the first sampler in the chain with ``set_epoch``, or None."""
        for candidate in (self.sampler, getattr(self.sampler, "sampler", None)):
            if candidate is not None and callable(
                getattr(candidate, "set_epoch", None)
            ):
                return candidate
        return None

    def __iter__(self):
        """Yield batches pass after pass, setting the epoch before each pass."""
        owner = self._epoch_owner()
        first_epoch = 0 if owner is None else int(getattr(owner, "epoch", 0) or 0)
        pass_idx = 0
        while True:
            if owner is not None:
                owner.set_epoch(first_epoch + pass_idx)
            produced = False
            for batch in self.sampler:
                produced = True
                yield batch
            if not produced:
                # An empty pass would otherwise spin forever.
                return
            pass_idx += 1

    def __len__(self):
        """Number of batches in one pass of the wrapped sampler."""
        return len(self.sampler)


class InfiniteDataLoader(DataLoader):
    """``DataLoader`` whose single iterator (and worker pool) spans all epochs.

    Iteration never ends; Lightning stops it by step count, taking the steps
    per epoch from ``len()``. The batch sampler is wrapped in
    :class:`_RepeatSampler` (``loader.batch_sampler``, with the original at
    ``loader.batch_sampler.sampler``). The underlying iterator is created on
    the first ``__iter__`` call so the first pass sees the epoch Lightning has
    already set on the sampler (e.g. after a resume); later calls continue it.

    Attributes:
        len_dataloader: Fixed length reported by ``len()``, or None.
        iterator: The shared batch iterator, or None before the first
            ``__iter__`` call and after :meth:`reset`.
    """

    def __init__(self, len_dataloader: Optional[int] = None, *args, **kwargs):
        """Build the loader.

        Args:
            len_dataloader: Value for ``len()``. If None, the number of batches
                in one pass over the data.
            *args: Positional arguments for ``torch.utils.data.DataLoader``.
            **kwargs: Keyword arguments for ``torch.utils.data.DataLoader``.
                Either ``batch_size`` (not None) or ``batch_sampler`` is
                required, since batches are drawn from a batch sampler.
        """
        # Set first so cleanup works even if DataLoader.__init__ raises.
        self.iterator = None
        self.len_dataloader = len_dataloader
        super().__init__(*args, **kwargs)
        if self.batch_sampler is None:
            raise ValueError(
                "InfiniteDataLoader needs batching: pass batch_size or batch_sampler."
            )
        # DataLoader.__setattr__ refuses a new batch_sampler once initialized,
        # so install the wrapper directly in the instance dict.
        object.__setattr__(self, "batch_sampler", _RepeatSampler(self.batch_sampler))

    def __len__(self) -> int:
        """Steps per epoch: ``len_dataloader`` if set, else batches per pass."""
        if self.len_dataloader is not None:
            return self.len_dataloader
        return super().__len__()

    def __iter__(self):
        """Return the shared iterator, creating it on first use."""
        if self.iterator is None:
            self.iterator = self._get_iterator()
        return self.iterator

    def reset(self) -> None:
        """Discard the current iterator so the next pass starts a fresh one.

        New workers are started on the next ``__iter__`` call, so changes to
        the dataset made since then take effect.
        """
        self._stop_iterator()

    def _stop_iterator(self) -> None:
        """Shut down the current iterator's workers, if any, and drop it."""
        current = self.__dict__.get("iterator")
        self.__dict__["iterator"] = None
        shutdown = getattr(current, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()

    def __del__(self):
        """Stop worker processes; never raise (also at interpreter exit)."""
        try:
            self._stop_iterator()
        except Exception:
            pass


def _masks_to_frame_canvas(
    mask_arrays: List[np.ndarray],
    orig_hw: Tuple[int, int],
) -> torch.Tensor:
    """Place decoded per-instance masks onto the full-frame image grid as one tensor.

    :func:`~sleap_nn.inference.segmentation_convert.decode_mask_to_image_res`
    returns a PARTIAL-frame array for any mask carrying a non-identity
    scale/offset (e.g. a top-down crop-centered mask in a pseudo-label ``.slp``),
    so the raw masks in a single frame can have DIFFERENT shapes and none may
    match the image. Each mask is zero-placed at its absolute top-left image
    coordinate (clamped to the frame; the decoded extent can be +/-1 px) so every
    mask shares the image's pixel grid *before* preprocessing — mirroring the
    single-mask placement in :class:`CenteredInstanceSegmentationDataset`.

    This is what lets the masks ride the image's size-match / scale / stride-pad
    chain in :meth:`BaseDataset._apply_common_preprocessing` and stay pixel-aligned
    with the image by construction (rather than a hand-maintained parallel resize).
    Uniform framing is also what makes the ``(1, K, H, W)`` stack well-defined —
    ragged per-instance shapes would otherwise raise in :func:`numpy.stack`.

    Args:
        mask_arrays: List of 2D boolean arrays at (possibly partial) image
            resolution, one per instance. May be empty.
        orig_hw: ``(height, width)`` of the loaded image (the target canvas).

    Returns:
        Float32 tensor of shape ``(1, K, *orig_hw)`` with each mask placed at its
        image-space origin (``K = 0`` is allowed and yields ``(1, 0, H, W)``).
    """
    h, w = int(orig_hw[0]), int(orig_hw[1])
    canvas = np.zeros((len(mask_arrays), h, w), dtype=np.float32)
    for k, m in enumerate(mask_arrays):
        mh, mw = m.shape[:2]
        h0, w0 = min(mh, h), min(mw, w)
        canvas[k, :h0, :w0] = m[:h0, :w0]
    return torch.from_numpy(canvas).unsqueeze(0)  # (1, K, H, W)


class GroupAwareBatchSampler(torch.utils.data.Sampler):
    """Group-aware batch sampler for contrastive embedding training.

    Its only job is to make the wanted positives/negatives co-occur in a batch. Modes:
      - ``pk``: P groups x K crops (the contrastive-standard sampler; guarantees K
        positives per group).
      - ``within_video``: pick ONE video (among those holding >= 2 groups, in
        proportion to their crops), then ``min(P, groups in it)`` tracks x K crops
        from it — every in-batch pair is same-video so its relationship is KNOWN (the
        correct video-local sampler; cross-video pairs never co-occur). A batch is
        therefore smaller than ``P x K`` when its video holds fewer than P groups.
      - ``random``: plain random batch (aug-view-only / self-supervised objectives).

    Yields lists of dataset indices. ``__len__`` = ``batches_per_epoch``.
    """

    def __init__(
        self,
        group_ids: np.ndarray,
        video_ids: np.ndarray,
        frame_ids: np.ndarray,
        kind: str = "pk",
        P: int = 8,
        K: int = 16,
        batches_per_epoch: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        """Initialize the sampler from the dataset's per-crop arrays.

        Under multi-GPU (DDP) training, ``rank`` / ``world_size`` make each replica
        draw a DIFFERENT batch stream (the RNG is seeded per ``(seed, rank)``). With the
        per-replica ``batches_per_epoch``, the replicas process distinct batches whose
        gradients are all-reduced — a genuinely larger effective batch instead of every
        rank recomputing the identical batch. ``rank=0`` / ``world_size=1`` reproduces
        the single-GPU stream exactly.
        """
        if kind not in EMBEDDING_SAMPLER_KINDS:
            raise ValueError(
                f"Unknown sampler kind: {kind!r}; choose one of "
                f"{'|'.join(EMBEDDING_SAMPLER_KINDS)}."
            )
        self.group_ids = np.asarray(group_ids)
        self.video_ids = np.asarray(video_ids)
        self.frame_ids = np.asarray(frame_ids)
        self.kind = kind
        self.P = P
        self.K = K
        self.rank = int(rank)
        self.world_size = int(world_size)
        # Per-rank stream: offsetting the seed by the rank gives each replica an
        # independent batch sequence (SeedSequence decorrelates adjacent seeds), while
        # rank 0 reproduces the single-GPU stream (seed + 0 == seed) byte-for-byte.
        self.rng = np.random.default_rng(seed + self.rank)
        n = len(self.group_ids)
        self.all_idx = np.arange(n)

        self.uniq_groups = np.unique(self.group_ids)
        self.by_group = {g: self.all_idx[self.group_ids == g] for g in self.uniq_groups}

        self.uniq_videos = np.unique(self.video_ids)
        self.groups_in_video = {}
        self.by_video_group = {}
        for v in self.uniq_videos:
            vmask = self.video_ids == v
            vg = np.unique(self.group_ids[vmask])
            self.groups_in_video[v] = vg
            for g in vg:
                self.by_video_group[(v, g)] = self.all_idx[
                    vmask & (self.group_ids == g)
                ]
        elig = [v for v in self.uniq_videos if len(self.groups_in_video[v]) >= 2]
        self.elig_videos = np.array(elig) if elig else self.uniq_videos
        w = np.array([(self.video_ids == v).sum() for v in self.elig_videos], float)
        self.video_w = w / w.sum()

        self.batches_per_epoch = batches_per_epoch or max(
            1, int(np.ceil(n / self.samples_per_batch))
        )

    @property
    def samples_per_batch(self) -> int:
        """Crops one batch draws, on average.

        ``pk``: ``min(P, groups) x K``. ``random``: ``min(P x K, n)``.
        ``within_video``: each batch holds ``min(P, groups in its video) x K`` crops,
        so this is that size averaged over the videos the way they are drawn (in
        proportion to their crops). A 2-animal video yields ``2 x K`` crops, not
        ``P x K``: counting it like ``pk`` made an "epoch" cover only a fraction of
        the data (a quarter with ``P=8``).

        This is the unit that converts a dataset size into a number of training
        steps (see :func:`get_train_samples_per_step`).
        """
        if self.kind == "random":
            return max(1, min(self.P * self.K, len(self.all_idx)))
        if self.kind == "within_video" and len(self.elig_videos):
            groups = np.array(
                [min(self.P, len(self.groups_in_video[v])) for v in self.elig_videos],
                float,
            )
            return max(1, int(round(float(self.video_w @ groups) * self.K)))
        return max(1, min(self.P, len(self.uniq_groups)) * self.K)

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return self.batches_per_epoch

    def _pk_batch(self):
        P = min(self.P, len(self.uniq_groups))
        groups = self.rng.choice(self.uniq_groups, size=P, replace=False)
        batch = []
        for g in groups:
            pool = self.by_group[g]
            replace = len(pool) < self.K
            batch.extend(self.rng.choice(pool, size=self.K, replace=replace).tolist())
        return batch

    def _within_video_batch(self):
        v = self.elig_videos[self.rng.choice(len(self.elig_videos), p=self.video_w)]
        gs = self.groups_in_video[v]
        P = min(self.P, len(gs))
        groups = self.rng.choice(gs, size=P, replace=False)
        batch = []
        for g in groups:
            pool = self.by_video_group[(v, g)]
            replace = len(pool) < self.K
            batch.extend(self.rng.choice(pool, size=self.K, replace=replace).tolist())
        return batch

    def _random_batch(self):
        size = min(self.P * self.K, len(self.all_idx))
        return self.rng.choice(self.all_idx, size=size, replace=False).tolist()

    def __iter__(self) -> Iterator:
        """Yield ``batches_per_epoch`` lists of dataset indices."""
        for _ in range(self.batches_per_epoch):
            if self.kind == "pk":
                yield self._pk_batch()
            elif self.kind == "within_video":
                yield self._within_video_batch()
            elif self.kind == "random":
                yield self._random_batch()
            else:
                raise ValueError(f"Unknown sampler kind: {self.kind}")


class BottomUpSegmentationDataset(BaseDataset):
    """Dataset class for bottom-up instance segmentation models.

    Loads per-instance segmentation masks from ``LabeledFrame.masks`` and
    generates ground truth tensors for a center-offset instance segmentation
    pipeline (foreground mask, instance-center heatmap, and per-pixel offsets).

    Masks are captured into the sample index at construction time (mirroring how
    keypoint instances are captured for caching), so ``__getitem__`` never needs
    a live ``Labels`` handle — this keeps it correct under the memory/disk image
    caching paths (where ``self.labels_list`` is ``None``).

    Note:
        Augmentation: intensity aug is applied to the image; geometric aug
        (rotation/scale/translate/flip) co-transforms every per-instance mask with the
        SAME affine matrix as the image (nearest-neighbor, re-binarized) at the
        preprocessed resolution, before center/offset targets are derived. Erase/mixup
        stay image-only. Mask resizing to the preprocessed image size handles scaling
        but is not pad-aware; for v1 train with ``scale=1.0`` and input dims divisible
        by ``max_stride`` (and prefer small rotation ranges, since a full-frame rotation
        can clip instances at the frame edge, as it does for bottom-up pose).

    Attributes:
        seg_head_config: Configuration for the segmentation head.
        center_head_config: Configuration for the instance center heatmap head.
        offset_head_config: Configuration for the center offset head.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        seg_head_config: DictConfig,
        center_head_config: DictConfig,
        offset_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
    ) -> None:
        """Initialize class attributes."""
        self.seg_head_config = seg_head_config
        self.center_head_config = center_head_config
        self.offset_head_config = offset_head_config
        # Segmentation never uses negative frames (degenerate num_nodes/instances).
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=False,
        )

    def _apply_common_preprocessing(self, sample: Dict) -> Dict:
        """Apply common preprocessing with geometric augmentation deferred.

        Geometric augmentation must co-transform the segmentation masks, but those
        masks are not present in ``sample`` here (they are loaded separately), so the
        base method would warp only the image. We disable geometric aug for the base
        call (intensity aug still applies) and re-apply it in ``__getitem__`` once the
        masks have been resized to the preprocessed resolution, co-transforming image
        and masks with the same matrix.

        Args:
            sample: Sample dict with at least ``image`` and ``instances`` keys.

        Returns:
            The sample dict with preprocessing applied in-place.
        """
        saved_geometric_aug = self.geometric_aug
        self.geometric_aug = None
        try:
            sample = super()._apply_common_preprocessing(sample)
        finally:
            self.geometric_aug = saved_geometric_aug
        return sample

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return samples for frames that have segmentation masks.

        Overrides the base class to index frames by their masks rather than
        keypoint instances. The decoded mask arrays are captured into each
        sample so ``__getitem__`` does not depend on a live ``Labels`` handle.
        """
        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None)
                if not lf_masks:
                    continue
                # Scale-aware decode: masks written by the segmentation inference
                # layer are encoded at output-stride (non-identity scale); decode
                # them up to the IMAGE-pixel grid so self-training / pseudo-label
                # ``.slp`` files yield correctly-scaled targets (a stride-res
                # ``m.data`` would silently mis-scale the GT, since __getitem__'s
                # resize branch only fires on a preprocessing size change). Scale-1
                # GT masks take the zero-copy fast path.
                from sleap_nn.inference.segmentation_convert import (
                    decode_mask_to_image_res,
                )

                mask_arrays = [decode_mask_to_image_res(m) for m in lf_masks]
                if len(mask_arrays) == 0:
                    continue
                video_idx = label.videos.index(lf.video)
                sample = {
                    "labels_idx": labels_idx,
                    "lf_idx": lf_idx,
                    "video_idx": video_idx,
                    "frame_idx": lf.frame_idx,
                    "is_negative": False,
                    "instances": None,
                    "masks": mask_arrays,
                }
                lf_idx_list.append(sample)

        return lf_idx_list

    def __getitem__(self, index) -> Dict:
        """Return dict with image and segmentation GT for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        frame_idx = sample["frame_idx"]

        # Load image
        if self.cache_img is not None:
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            img = self._read_video_frame(lf.video, lf.frame_idx)

        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        image = np.expand_dims(image, axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())

        # Dummy instances tensor (needed for preprocessing compatibility)
        instances = torch.zeros((1, 1, 1, 2), dtype=torch.float32)

        sample_dict = {
            "image": image,
            "instances": instances,
            "video_idx": torch.tensor(video_idx, dtype=torch.int32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "orig_size": torch.Tensor([image.shape[-2], image.shape[-1]]).unsqueeze(0),
            "num_instances": 0,
        }

        # Masks captured at index-build time (decoded bool arrays at orig res).
        # Place them on the full-frame image grid as one float (1, K, H, W) tensor
        # so they ride the IDENTICAL size-match / scale / stride-pad chain as the
        # image inside ``_apply_common_preprocessing`` (kept as a float tensor
        # end-to-end and binarized ONCE just before target generation). This is
        # what keeps the whole-frame target registered to the padded image and
        # makes ragged/offset-carrying decoded masks well-defined (see
        # ``_masks_to_frame_canvas``).
        mask_arrays = [np.asarray(m, dtype=bool) for m in sample["masks"]]
        orig_img_hw = (image.shape[-2], image.shape[-1])
        sample_dict["masks"] = _masks_to_frame_canvas(mask_arrays, orig_img_hw)

        # Apply common preprocessing (RGB/grayscale, size matching, scaling, padding).
        # Co-transforms ``sample_dict["masks"]`` with the same geometry as the image.
        sample_dict = self._apply_common_preprocessing(sample_dict)

        img_hw = sample_dict["image"].shape[-2:]

        # Geometric augmentation: co-transform the per-instance masks with the SAME
        # flip/affine matrix as the image (nearest-neighbor). Applied here (post
        # size-match / resize / pad) so image and masks share a resolution, and
        # BEFORE centroid/heatmap/offset generation so those targets are derived
        # from the augmented masks. Bottom-up has no keypoints, so a dummy instances
        # tensor rides along; erase/mixup stay image-only.
        if (
            self.apply_aug
            and self.geometric_aug is not None
            and sample_dict["masks"].shape[1] > 0
        ):
            (
                sample_dict["image"],
                _,
                sample_dict["masks"],
            ) = apply_geometric_augmentation(
                sample_dict["image"],
                torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                masks=sample_dict["masks"],
                **self.geometric_aug,
            )

        # Single re-binarization to bool arrays right before target generation.
        masks_t = sample_dict.pop("masks")
        mask_arrays = [masks_t[0, k].numpy() > 0.5 for k in range(masks_t.shape[1])]

        # Pre-compute mask centroids once for both center heatmap and offset heads
        centers = _compute_mask_centroids(mask_arrays) if len(mask_arrays) > 0 else []

        # Generate GT tensors
        foreground_mask = generate_foreground_mask(
            mask_arrays,
            img_hw=img_hw,
            output_stride=self.seg_head_config.output_stride,
            maxpool=bool(getattr(self.seg_head_config, "target_maxpool", False)),
        )

        center_heatmap = generate_center_heatmap(
            mask_arrays,
            img_hw=img_hw,
            output_stride=self.center_head_config.output_stride,
            sigma=self.center_head_config.sigma,
            centers=centers,
        )

        center_offsets, foreground_weight = generate_center_offsets(
            mask_arrays,
            img_hw=img_hw,
            output_stride=self.offset_head_config.output_stride,
            centers=centers,
        )

        sample_dict["foreground_mask"] = foreground_mask
        sample_dict["center_heatmap"] = center_heatmap
        sample_dict["center_offsets"] = center_offsets
        sample_dict["foreground_weight"] = foreground_weight
        sample_dict["labels_idx"] = labels_idx

        return sample_dict


class SemanticSegmentationDataset(BaseDataset):
    """Dataset class for whole-frame semantic (foreground/background) segmentation.

    Loads per-instance segmentation masks from ``LabeledFrame.masks`` and reduces
    them to a SINGLE binary foreground mask per frame (the union of every instance
    mask, area-downsampled to the segmentation head's output stride). There is NO
    instance grouping: unlike :class:`BottomUpSegmentationDataset`, no center
    heatmap, per-pixel offset field, or offset weight mask is generated — the model
    predicts one whole-frame foreground channel and decoding is a plain threshold.

    Masks are captured into the sample index at construction time (mirroring how
    keypoint instances are captured for caching), so ``__getitem__`` never needs
    a live ``Labels`` handle — this keeps it correct under the memory/disk image
    caching paths (where ``self.labels_list`` is ``None``).

    Note:
        Augmentation: intensity aug is applied to the image; geometric aug
        (rotation/scale/translate/flip) co-transforms every per-instance mask with the
        SAME affine matrix as the image (nearest-neighbor, re-binarized) at the
        preprocessed resolution, before the foreground mask is derived. Erase/mixup
        stay image-only. Mask resizing to the preprocessed image size handles scaling
        but is not pad-aware; for v1 train with ``scale=1.0`` and input dims divisible
        by ``max_stride`` (and prefer small rotation ranges, since a full-frame rotation
        can clip instances at the frame edge, as it does for bottom-up pose).

    Attributes:
        seg_head_config: Configuration for the segmentation head (``output_stride``).
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        seg_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
    ) -> None:
        """Initialize class attributes."""
        self.seg_head_config = seg_head_config
        # Segmentation never uses negative frames (degenerate num_nodes/instances).
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=False,
        )

    def _apply_common_preprocessing(self, sample: Dict) -> Dict:
        """Apply common preprocessing with geometric augmentation deferred.

        Geometric augmentation must co-transform the segmentation masks, but those
        masks are not present in ``sample`` here (they are loaded separately), so the
        base method would warp only the image. We disable geometric aug for the base
        call (intensity aug still applies) and re-apply it in ``__getitem__`` once the
        masks have been resized to the preprocessed resolution, co-transforming image
        and masks with the same matrix.

        Args:
            sample: Sample dict with at least ``image`` and ``instances`` keys.

        Returns:
            The sample dict with preprocessing applied in-place.
        """
        saved_geometric_aug = self.geometric_aug
        self.geometric_aug = None
        try:
            sample = super()._apply_common_preprocessing(sample)
        finally:
            self.geometric_aug = saved_geometric_aug
        return sample

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return samples for frames that have segmentation masks.

        Overrides the base class to index frames by their masks rather than
        keypoint instances. The decoded mask arrays are captured into each
        sample so ``__getitem__`` does not depend on a live ``Labels`` handle.
        """
        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None)
                if not lf_masks:
                    continue
                # Scale-aware decode: masks written by the segmentation inference
                # layer are encoded at output-stride (non-identity scale); decode
                # them up to the IMAGE-pixel grid so self-training / pseudo-label
                # ``.slp`` files yield correctly-scaled targets (a stride-res
                # ``m.data`` would silently mis-scale the GT, since __getitem__'s
                # resize branch only fires on a preprocessing size change). Scale-1
                # GT masks take the zero-copy fast path.
                from sleap_nn.inference.segmentation_convert import (
                    decode_mask_to_image_res,
                )

                mask_arrays = [decode_mask_to_image_res(m) for m in lf_masks]
                if len(mask_arrays) == 0:
                    continue
                video_idx = label.videos.index(lf.video)
                sample = {
                    "labels_idx": labels_idx,
                    "lf_idx": lf_idx,
                    "video_idx": video_idx,
                    "frame_idx": lf.frame_idx,
                    "is_negative": False,
                    "instances": None,
                    "masks": mask_arrays,
                }
                lf_idx_list.append(sample)

        return lf_idx_list

    def __getitem__(self, index) -> Dict:
        """Return dict with image and whole-frame foreground mask for given index."""
        sample = self.lf_idx_list[index]
        labels_idx = sample["labels_idx"]
        lf_idx = sample["lf_idx"]
        video_idx = sample["video_idx"]
        frame_idx = sample["frame_idx"]

        # Load image
        if self.cache_img is not None:
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            img = self._read_video_frame(lf.video, lf.frame_idx)

        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)

        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        image = np.expand_dims(image, axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())

        # Dummy instances tensor (needed for preprocessing compatibility)
        instances = torch.zeros((1, 1, 1, 2), dtype=torch.float32)

        sample_dict = {
            "image": image,
            "instances": instances,
            "video_idx": torch.tensor(video_idx, dtype=torch.int32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "orig_size": torch.Tensor([image.shape[-2], image.shape[-1]]).unsqueeze(0),
            "num_instances": 0,
        }

        # Masks captured at index-build time (decoded bool arrays at orig res).
        # Place them on the full-frame image grid as one float (1, K, H, W) tensor
        # so they ride the IDENTICAL size-match / scale / stride-pad chain as the
        # image inside ``_apply_common_preprocessing`` (kept as a float tensor
        # end-to-end and binarized ONCE just before target generation). This is
        # what keeps the whole-frame target registered to the padded image and
        # makes ragged/offset-carrying decoded masks well-defined (see
        # ``_masks_to_frame_canvas``).
        mask_arrays = [np.asarray(m, dtype=bool) for m in sample["masks"]]
        orig_img_hw = (image.shape[-2], image.shape[-1])
        sample_dict["masks"] = _masks_to_frame_canvas(mask_arrays, orig_img_hw)

        # Apply common preprocessing (RGB/grayscale, size matching, scaling, padding).
        # Co-transforms ``sample_dict["masks"]`` with the same geometry as the image.
        sample_dict = self._apply_common_preprocessing(sample_dict)

        img_hw = sample_dict["image"].shape[-2:]

        # Geometric augmentation: co-transform the per-instance masks with the SAME
        # flip/affine matrix as the image (nearest-neighbor). Applied here (post
        # size-match / resize / pad) so image and masks share a resolution, and
        # BEFORE the foreground mask is generated so it is derived from the augmented
        # masks. Semantic segmentation has no keypoints, so a dummy instances tensor
        # rides along; erase/mixup stay image-only.
        if (
            self.apply_aug
            and self.geometric_aug is not None
            and sample_dict["masks"].shape[1] > 0
        ):
            (
                sample_dict["image"],
                _,
                sample_dict["masks"],
            ) = apply_geometric_augmentation(
                sample_dict["image"],
                torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                masks=sample_dict["masks"],
                **self.geometric_aug,
            )

        # Single re-binarization to bool arrays right before target generation.
        masks_t = sample_dict.pop("masks")
        mask_arrays = [masks_t[0, k].numpy() > 0.5 for k in range(masks_t.shape[1])]

        # Generate the single whole-frame foreground mask (union of all instance
        # masks, area-downsampled + re-binarized to the seg head's output stride).
        # No center/offset/weight targets: decoding is a plain threshold with no
        # instance grouping.
        foreground_mask = generate_foreground_mask(
            mask_arrays,
            img_hw=img_hw,
            output_stride=self.seg_head_config.output_stride,
            maxpool=bool(getattr(self.seg_head_config, "target_maxpool", False)),
        )

        sample_dict["foreground_mask"] = foreground_mask
        sample_dict["labels_idx"] = labels_idx

        return sample_dict


def _zoom_out_p(aug: Any) -> float:
    """``zoom_out_p`` of an ``augmentation_config.detr`` section."""
    return float(aug.get("zoom_out_p", 0.0) or 0.0)


def _zoom_out_canvas(aug: Any) -> str:
    """``zoom_out_canvas`` of an ``augmentation_config.detr`` section."""
    return str(aug.get("zoom_out_canvas", "zero") or "zero")


def _labeled_node_mask(labels: sio.Labels, node_names: Sequence[str]) -> np.ndarray:
    """``(len(node_names),)`` mask of the nodes ``provenance["labeled_nodes"]`` lists.

    Entries are node names or integer indices into the file's own first skeleton;
    both are matched to ``node_names`` by name. All ones without the key.
    """
    from sleap_nn.data.node_weights import LABELED_NODES_KEY

    listed = (labels.provenance or {}).get(LABELED_NODES_KEY, None)
    if listed is None:
        return np.ones(len(node_names), dtype=np.float32)
    own = list(labels.skeletons[0].node_names) if labels.skeletons else []
    names, unknown = set(), []
    for node in listed:
        if isinstance(node, (int, np.integer)) and not isinstance(node, bool):
            if 0 <= int(node) < len(own):
                names.add(own[int(node)])
            else:
                unknown.append(node)
        else:
            names.add(str(node))
    if unknown:
        logger.warning(
            f"provenance['{LABELED_NODES_KEY}'] lists node indices outside the "
            f"file's skeleton (ignored): {unknown[:5]}"
        )
    strangers = sorted(n for n in names if n not in own and n not in node_names)
    if strangers:
        logger.warning(
            f"provenance['{LABELED_NODES_KEY}'] lists {len(strangers)} node(s) in "
            f"neither the file's skeleton nor the keypoint names (ignored): "
            f"{strangers[:5]}"
        )
    mask = np.asarray([n in names for n in node_names], dtype=np.float32)
    if node_names and mask.sum() == 0:
        logger.warning(
            f"provenance['{LABELED_NODES_KEY}'] matches no keypoint node; every "
            "keypoint node of this file gets zero loss weight."
        )
    return mask


def _unweight_points(points: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
    """``(..., 3)`` points with the weight of the ``covered`` ones set to 0."""
    weight = points[..., 2:3].masked_fill(covered[..., None], 0.0)
    return torch.cat([points[..., :2], weight, points[..., 3:]], dim=-1)


def _unweight_points_in_rect(points: torch.Tensor, rect) -> torch.Tensor:
    """Points inside ``rect`` ``(x1, y1, x2, y2)`` (covered by a shrunk frame) unweighted.

    Keypoint branch, ``supervise_occluded: false`` only: a covered point is an
    occluded point, which then gets no loss (with the default, it keeps its location
    and is trained like a labelled occluded point).
    """
    x1, y1, x2, y2 = rect
    x, y = points[..., 0], points[..., 1]
    return _unweight_points(points, (x >= x1) & (x < x2) & (y >= y1) & (y < y2))


def _unweight_points_under(
    points: torch.Tensor, alpha: torch.Tensor, ox: int, oy: int
) -> torch.Tensor:
    """Points where a pasted ``(h, w)`` mask at ``(ox, oy)`` is > 0.5 unweighted.

    As :func:`_unweight_points_in_rect`, for a pasted animal's mask.
    """
    h, w = alpha.shape[-2:]
    xi = torch.round(points[..., 0]) - ox
    yi = torch.round(points[..., 1]) - oy
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    covered = torch.zeros_like(inside)
    if inside.any():
        covered[inside] = alpha[yi[inside].long(), xi[inside].long()] > 0.5
    return _unweight_points(points, covered)


def _patch_points(
    points: torch.Tensor,
    box: Tuple[int, int, int, int],
    size_hw: Tuple[int, int],
    order: Optional[Sequence[int]],
    turns: int,
) -> torch.Tensor:
    """An animal's ``(K, C)`` points in its copy-paste patch's pixels.

    The patch is ``box`` ``(x1, y1, x2, y2)`` cut from the fitted source frame,
    resized to ``size_hw``, mirrored left-right when ``order`` is given (the node
    order after the mirror) and turned ``turns`` times by 90 degrees
    counterclockwise (``Tensor.rot90(turns, dims=(-2, -1))``). Points outside the
    box are not on the patch and become NaN.
    """
    x1, y1, x2, y2 = box
    h, w = int(size_hw[0]), int(size_hw[1])
    pts = points.clone().float()
    pts[..., 0] -= x1
    pts[..., 1] -= y1
    pts = drop_points_outside(pts, (y2 - y1, x2 - x1))
    pts[..., 0] *= w / (x2 - x1)
    pts[..., 1] *= h / (y2 - y1)
    if order is not None:
        pts[..., 0] = w - 1 - pts[..., 0]
        pts = pts[list(order)]
    for _ in range(turns):
        x, y = pts[..., 0].clone(), pts[..., 1].clone()
        pts[..., 0], pts[..., 1] = y, w - 1 - x
        h, w = w, h
    return pts


class BBoxDataset(BaseDataset):
    """Whole-frame dataset for the bounding-box detectors (``bbox_*`` model types).

    Indexes frames by their user boxes (``LabeledFrame.bboxes``; derive them from
    poses/masks beforehand with :func:`sleap_nn.data.bboxes.add_bboxes_to_labels`)
    and, optionally, the user-confirmed negative frames. Each sample carries the
    preprocessed image, the frame's boxes in model-input pixels (``bboxes``,
    NaN-padded to ``(max_instances, 4)``, with ``bbox_classes`` ``-1``-padded) and
    the training targets of the model's detection style, produced by
    ``target_encoder`` (see :mod:`sleap_nn.data.bboxes`).

    Boxes are pushed through the shared preprocessing/augmentation chain as
    4-corner pseudo-instances, so rotation/scale/translate/flip stay registered with
    the image; afterwards each box is the extent of its corners, clipped to the
    frame, and dropped when too little of it remains visible.

    With ``zoom_out_aug`` (``augmentation_config.detr``, given for ``bbox_centernet``
    and ``bbox_ssd`` training) and ``zoom_out_p > 0``, a training frame is shrunk by
    a log-uniform factor in ``[zoom_out_min, zoom_out_max]`` onto a black canvas or
    another training frame (``zoom_out_canvas``) after it is fitted to the model
    input and before the stock augmentation, as ``bbox_detr`` does after its own fit
    (:meth:`_before_augmentation`).

    With ``reduced_decode`` on, a frame much larger than it ends up in training is
    read at 1/2, 1/4 or 1/8 size (``sio.Video.get_frame(downscale=...)``, libjpeg
    DCT scaling for JPEG image lists; other frames come back full size) whenever
    that is still at least :meth:`min_decode_scale` of the frame; the boxes are
    scaled to match.

    With ``ignore_box_category`` (experimental; a keyword argument of
    :class:`DetrBBoxDataset`), the frame's
    boxes of that category ride the same chain with class id ``IGNORE_BOX_CLASS``
    and come out as ``ignore_bboxes`` (NaN-padded xyxy) / ``num_ignore``, apart
    from the targets and ``bboxes``. A frame whose only boxes are ignore boxes is a
    sample.

    Attributes:
        target_encoder: Callable ``(boxes (n, 4), classes (n,), img_hw) -> dict`` of
            target tensors (``CenterNetTargetEncoder`` / ``SSDTargetEncoder``).
        categories: Ordered class names; box class ids index into it.
        ignore_box_category: Category of the ignore boxes, or ``None``.
        min_visible_fraction: A box keeping less of its area than this inside the
            frame after augmentation is dropped from the targets.
        reduced_decode: Read large frames at reduced size (see above). Off here;
            subclasses that know how small a frame gets turn it on.
        zoom_out_aug: The ``augmentation_config.detr`` section whose ``zoom_out_*``
            keys this dataset applies (training only), or ``None``.
    """

    _flip_needs_symmetries = False
    #: Category of the ignore boxes (experimental; ``DetrBBoxDataset`` sets it).
    ignore_box_category: Optional[str] = None
    # Box clipping after augmentation (see `clip_bboxes`).
    _min_box_size = 2.0
    _edge_coords = False
    reduced_decode = False
    # Keypoint names of the experimental `bbox_detr` keypoint branch (set by
    # `DetrBBoxDataset`); `None`: boxes only.
    _kpt_names = None

    def __init__(
        self,
        labels: List[sio.Labels],
        target_encoder: Any,
        categories: List[str],
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        min_visible_fraction: float = 0.25,
        zoom_out_aug: Optional[Any] = None,
    ) -> None:
        """Initialize class attributes."""
        # Read by `_get_lf_idx_list`, which runs inside `BaseDataset.__init__`.
        self.target_encoder = target_encoder
        self.categories = list(categories)
        self.ignore_box_category = _check_ignore_box_category(
            self.ignore_box_category, target_encoder, self.categories
        )
        self.min_visible_fraction = min_visible_fraction
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        #: Number of training files (the groups of ``trainer_config.balanced_sampler``).
        self.num_files = len(labels)
        # A box's corners are not skeleton nodes: a horizontal flip mirrors them and
        # re-boxing takes their extent, so no index swap is needed (or wanted).
        self.symmetric_inds = []
        # Encoders with fixed-length outputs (`SetTargetEncoder`) pad to the
        # largest box count, known only once the frames are indexed.
        if hasattr(self.target_encoder, "max_targets"):
            self.target_encoder.max_targets = self.max_instances
        self.zoom_out_aug = None
        if zoom_out_aug is not None and self.apply_aug and _zoom_out_p(zoom_out_aug):
            self.zoom_out_aug = zoom_out_aug
            if _zoom_out_canvas(zoom_out_aug) == "frame":
                # A frame zoomed out onto another training frame keeps the visible
                # boxes of both, so a sample holds up to twice the largest count.
                self._carries_classes = True
                self.max_instances = 2 * int(self.max_instances)
                if hasattr(self.target_encoder, "max_targets"):
                    self.target_encoder.max_targets = self.max_instances

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> SampleTable:
        """Return samples for frames with user boxes (+ negative frames if enabled).

        The boxes are captured into each sample as plain arrays so ``__getitem__``
        needs no live ``Labels`` handle (the image-caching paths drop it). The
        samples are stored as a :class:`SampleTable`, so persistent dataloader
        workers don't copy them as they read them.
        """
        lf_idx_list = []
        max_boxes = 0
        skipped = Counter()
        if self._kpt_names is not None:
            # Per file: [boxes, linked boxes, boxes with a pose] (keypoint branch).
            self._kpt_box_counts = [[0, 0, 0] for _ in labels]
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                xyxy, classes = frame_bbox_arrays(
                    lf, self.categories, skipped, self.ignore_box_category
                )
                if xyxy.shape[0] == 0:
                    continue
                max_boxes = max(max_boxes, xyxy.shape[0])
                entry = {
                    "labels_idx": labels_idx,
                    "lf_idx": lf_idx,
                    "video_idx": label.videos.index(lf.video),
                    "frame_idx": lf.frame_idx,
                    "is_negative": False,
                    "instances": None,
                    "bboxes": xyxy,
                    "bbox_classes": classes,
                }
                if getattr(self, "_capture_hulls", False):
                    entry["paste_hulls"] = frame_bbox_hulls(
                        lf, self.categories, ignore_category=self.ignore_box_category
                    )
                if self._kpt_names is not None:
                    # The same boxes in the same order as `bboxes` (ignore boxes
                    # last, with no points and no weight).
                    entry["kpts"], linked = frame_bbox_keypoints(
                        lf,
                        self.categories,
                        self._kpt_names,
                        self._kpt_file_weights(label),
                        self._kpt_supervise_occluded,
                        point_flags=self._kpt_node_mask,
                        return_linked=True,
                        ignore_category=self.ignore_box_category,
                    )
                    # Boxes, boxes linked to a pose instance, and boxes whose points
                    # carry any loss (linked, with a labelled keypoint node); ignore
                    # boxes are not counted.
                    posed = int((entry["kpts"][..., 2] > 0).any(-1).sum())
                    counts = self._kpt_box_counts[labels_idx]
                    counts[0] += int((classes != IGNORE_BOX_CLASS).sum())
                    counts[1] += int(linked.sum())
                    counts[2] += posed
                lf_idx_list.append(entry)
        if skipped:
            logger.info(
                f"Boxes of categories outside {self.categories} are not ground "
                f"truth; skipped: {dict(skipped.most_common())}."
            )
        if self.use_negative_frames and lf_idx_list:
            neg_samples = self._collect_negative_frames(labels)
            for neg in neg_samples:
                neg["bboxes"] = np.zeros((0, 4), dtype=np.float32)
                neg["bbox_classes"] = np.zeros((0,), dtype=np.int64)
                if getattr(self, "_capture_hulls", False):
                    neg["paste_hulls"] = np.zeros((0, HULL_VERTICES, 2), np.float32)
                if self._kpt_names is not None:
                    neg["kpts"] = np.zeros((0, len(self._kpt_names), 3), np.float32)
            if neg_samples:
                logger.info(
                    f"Added {len(neg_samples)} negative samples "
                    f"to {len(lf_idx_list)} positive samples."
                )
                lf_idx_list.extend(neg_samples)
        # GT boxes are padded to this many slots per sample (collation needs one
        # shape). Overrides the pose-instance count `BaseDataset` computed.
        self.max_instances = max(max_boxes, 1)
        return SampleTable.from_dicts(lf_idx_list)

    def _read_image(self, sample: Dict) -> np.ndarray:
        """The sample's frame as ``(H, W, C)``, from the cache or the video.

        Frames are read from the ``Video`` by ``frame_idx``, not through the
        ``LabeledFrame``: reading a frame's ``LabeledFrame`` in a forked worker
        copies its memory page into the worker (see :class:`SampleTable`).
        """
        labels_idx, lf_idx = sample["labels_idx"], sample["lf_idx"]
        if self.cache_img == "disk":
            img = np.array(
                Image.open(f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg")
            )
        elif self.cache_img == "memory":
            img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            video = self.labels_list[labels_idx].videos[sample["video_idx"]]
            img = self._read_video_frame(video, sample["frame_idx"])
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        return img

    @property
    def labels_idx(self) -> np.ndarray:
        """The training file of every sample."""
        return self.lf_idx_list.column("labels_idx").copy()

    def box_overlap(self) -> np.ndarray:
        """Per sample, the largest overlap of two of its labelled boxes.

        The overlap of two boxes is their intersection as a share of the smaller
        box's area; ``0`` for a frame with fewer than two boxes (and for negative
        frames). Used by ``trainer_config.balanced_sampler.overlap_weight``.
        """
        out = np.zeros(len(self.lf_idx_list), np.float64)
        kind, data = self.lf_idx_list.columns["bboxes"]
        for i in range(len(out)):
            if kind == "ragged":
                array, offsets = data
                b = array[offsets[i] : offsets[i + 1]]
            else:
                b = np.asarray(self.lf_idx_list[i]["bboxes"])
            if len(b) < 2:
                continue
            b = np.asarray(b, np.float64).reshape(-1, 4)
            if self.ignore_box_category is not None:
                b = b[np.asarray(self.lf_idx_list[i]["bbox_classes"]) >= 0]
                if len(b) < 2:
                    continue
            ix = np.clip(
                np.minimum(b[:, None, 2], b[None, :, 2])
                - np.maximum(b[:, None, 0], b[None, :, 0]),
                0,
                None,
            )
            iy = np.clip(
                np.minimum(b[:, None, 3], b[None, :, 3])
                - np.maximum(b[:, None, 1], b[None, :, 1]),
                0,
                None,
            )
            area = np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9, None)
            share = ix * iy / np.minimum(area[:, None], area[None, :])
            np.fill_diagonal(share, 0)
            out[i] = share.max()
        return out

    def frame_metadata_weights(self, labels: List[sio.Labels], key: str) -> np.ndarray:
        """Per sample, the number its labelled frame's metadata holds under ``key``.

        Used by ``trainer_config.balanced_sampler.frame_weight_key``
        (experimental). A frame without the key weighs ``1``.

        Args:
            labels: The labels the dataset was built from (same order).
            key: The ``LabeledFrame.metadata`` key.

        Returns:
            ``(n_samples,)`` float64 weights, each >= 0.

        Raises:
            ValueError: If a value is not a finite number >= 0.
        """
        out = np.ones(len(self.lf_idx_list), np.float64)
        for i in range(len(out)):
            sample = self.lf_idx_list[i]
            label = labels[int(sample["labels_idx"])]
            if sample["is_negative"]:
                # `_collect_negative_frames` ids: "neg_<labels_idx>_<position>".
                lf = label.negative_frames[int(str(sample["lf_idx"]).rsplit("_", 1)[1])]
            else:
                lf = label[int(sample["lf_idx"])]
            value = (getattr(lf, "metadata", None) or {}).get(key)
            if value is None:
                continue
            try:
                weight = float(value)
            except (TypeError, ValueError):
                weight = float("nan")
            if not np.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"balanced_sampler.frame_weight_key: frame {lf.frame_idx} of "
                    f"training file {int(sample['labels_idx'])} has {key}={value!r}; "
                    "expected a number >= 0."
                )
            out[i] = weight
        return out

    def min_decode_scale(self, height: int, width: int) -> float:
        """Smallest scale of a ``height x width`` frame that no later step enlarges.

        ``1.0`` here (always read full size); see :attr:`reduced_decode`.
        """
        return 1.0

    def _decode_downscale(self, height: int, width: int) -> int:
        """Largest of 8, 4, 2 (else 1) that keeps the frame at ``min_decode_scale``.

        Mirrors PIL ``draft``: the reduced frame must still be at least
        ``ceil(size * scale)`` on both axes.
        """
        scale = self.min_decode_scale(height, width)
        need_h, need_w = math.ceil(height * scale), math.ceil(width * scale)
        for downscale in (8, 4, 2):
            if height >= downscale * need_h and width >= downscale * need_w:
                return downscale
        return 1

    def _read_frame(
        self, sample: Dict
    ) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
        """The sample's frame and, if it was decoded smaller, its ``(sx, sy)`` scale."""
        if not self.reduced_decode or self.cache_img is not None:
            return self._read_image(sample), None
        video = self.labels_list[sample["labels_idx"]].videos[sample["video_idx"]]
        frame_idx = sample["frame_idx"]
        # Image lists read this from the file header, other videos from `shape`.
        height, width = video.get_frame_size(frame_idx)
        downscale = self._decode_downscale(height, width)
        if downscale == 1:
            return self._read_image(sample), None
        img = self._read_video_frame(video, frame_idx, downscale)  # (H, W, C)
        if img.shape[:2] == (height, width):
            return img, None  # This format/backend has no reduced decode.
        return img, (img.shape[1] / width, img.shape[0] / height)

    def __getitem__(self, index) -> Dict:
        """Return the image, padded GT boxes and detection targets for ``index``."""
        sample = self.lf_idx_list[index]
        img, decode_scale = self._read_frame(sample)
        image = torch.from_numpy(np.transpose(img, (2, 0, 1))[None].copy())
        orig_hw = [image.shape[-2], image.shape[-1]]

        xyxy = sample["bboxes"]
        if decode_scale is not None:
            sx, sy = decode_scale
            xyxy = xyxy * np.asarray([sx, sy, sx, sy], dtype=np.float32)
            orig_hw = [round(orig_hw[0] / sy), round(orig_hw[1] / sx)]
        classes = torch.from_numpy(sample["bbox_classes"]).long()
        n_boxes = xyxy.shape[0]
        # Boxes ride the instance-coordinate path of the shared preprocessing /
        # augmentation as (1, n, 4 corners, 2) pseudo-instances.
        corners = (
            torch.from_numpy(bboxes_to_corners(xyxy))[None]
            if n_boxes
            else torch.full((1, 1, 4, 2), float("nan"))
        )
        kpt = self._kpt_names is not None
        if kpt:
            # Keypoint branch: each box's points ride along as extra nodes of its
            # pseudo-instance, and their weights as `_kpt_w`.
            pts = torch.from_numpy(sample["kpts"].copy()).reshape(
                n_boxes, len(self._kpt_names), 3
            )
            if decode_scale is not None:
                pts[..., :2] *= torch.tensor(decode_scale, dtype=pts.dtype)
            if not n_boxes:
                pts = torch.full((1, len(self._kpt_names), 3), float("nan"))
                pts[..., 2] = 0.0
            corners = torch.cat([corners, pts[None, ..., :2]], dim=-2)
        sample_dict = {
            "image": image,
            "instances": corners,
            "video_idx": torch.tensor(sample["video_idx"], dtype=torch.int32),
            "frame_idx": torch.tensor(sample["frame_idx"], dtype=torch.int32),
            "orig_size": torch.Tensor(orig_hw).unsqueeze(0),
        }
        if getattr(self, "_carries_classes", False):
            sample_dict["_classes"] = classes
        if kpt:
            sample_dict["_kpt_w"] = pts[..., 2]
        if isinstance(self, DetrBBoxDataset):
            sample_dict["_labels_idx"] = int(sample["labels_idx"])
        sample_dict = self._apply_common_preprocessing(sample_dict)
        sample_dict.pop("_labels_idx", None)
        if "_classes" in sample_dict:  # zoom-out onto a frame may add canvas boxes
            classes = sample_dict.pop("_classes")
            n_boxes = int(classes.shape[0])
        if decode_scale is not None and "eff_scale" in sample_dict:
            # Relative to the original frame, not the smaller decode.
            sample_dict["eff_scale"] = sample_dict["eff_scale"] * torch.tensor(
                decode_scale, dtype=torch.float32
            )
        img_hw = tuple(sample_dict["image"].shape[-2:])

        corners = sample_dict.pop("instances")[0, :n_boxes]
        if kpt:
            points = drop_points_outside(corners[:, 4:], img_hw)
            point_w = sample_dict.pop("_kpt_w")[:n_boxes]
            corners = corners[:, :4]
        boxes, keep = clip_bboxes(
            corners_to_bboxes(corners),
            img_hw,
            min_size=self._min_box_size,
            min_visible_fraction=self.min_visible_fraction,
            edge_coords=self._edge_coords,
        )
        boxes, classes = boxes[keep], classes[keep]
        if kpt:
            points, point_w = points[keep], point_w[keep]
        if self.ignore_box_category is not None:
            # Ignore boxes leave here: never targets, `bboxes` or metric GT (nor
            # keypoint targets: their rows leave the keypoint arrays too).
            is_ignore = classes == IGNORE_BOX_CLASS
            ignore = boxes[is_ignore]
            boxes, classes = boxes[~is_ignore], classes[~is_ignore]
            if kpt:
                points, point_w = points[~is_ignore], point_w[~is_ignore]
            padded_ignore = torch.full((self.max_instances, 4), float("nan"))
            padded_ignore[: ignore.shape[0]] = ignore
            sample_dict["ignore_bboxes"] = padded_ignore
            sample_dict["num_ignore"] = int(ignore.shape[0])
        if kpt:
            sample_dict.update(
                self.target_encoder(
                    boxes,
                    classes,
                    img_hw,
                    keypoints=points,
                    keypoint_weights=point_w,
                )
            )
        else:
            sample_dict.update(self.target_encoder(boxes, classes, img_hw))

        n_kept = boxes.shape[0]
        padded = torch.full((self.max_instances, 4), float("nan"))
        padded[:n_kept] = boxes
        padded_cls = torch.full((self.max_instances,), -1, dtype=torch.long)
        padded_cls[:n_kept] = classes
        sample_dict["bboxes"] = padded
        sample_dict["bbox_classes"] = padded_cls
        sample_dict["num_instances"] = n_kept
        sample_dict["is_negative"] = bool(sample["is_negative"])
        sample_dict["labels_idx"] = sample["labels_idx"]
        return sample_dict

    # Zoom-out. `DetrBBoxDataset` runs `_zoom_out_on_frame` from its own path.
    def _before_augmentation(self, sample: Dict) -> Dict:
        """Zoom out (``zoom_out_aug``) the fitted, padded training frame.

        With probability ``zoom_out_p``, the frame and its boxes are shrunk by a
        log-uniform factor in ``[zoom_out_min, zoom_out_max]`` and placed at a
        uniform offset, on a black canvas (``zoom_out_canvas: zero``) or on another
        training frame fitted to the same size (``frame``; see
        :meth:`_zoom_out_on_frame`): ``bbox_detr``'s zoom-out, here for the other
        box detectors.
        """
        aug = self.zoom_out_aug
        if aug is None:
            return sample
        p = _zoom_out_p(aug)
        if not (p > 0 and float(torch.rand(())) < p):
            return sample
        zoom_range = (
            float(aug.get("zoom_out_min", 0.4) or 0.4),
            float(aug.get("zoom_out_max", 1.0) or 1.0),
        )
        corners = sample["instances"]  # (1, n, 4, 2)
        boxes = corners_to_bboxes(corners[0])
        if "_classes" in sample:
            boxes = boxes[torch.isfinite(boxes).all(-1)]
        if _zoom_out_canvas(aug) == "frame":
            sample["image"], boxes, sample["_classes"] = self._zoom_out_on_frame(
                sample["image"], boxes, sample["_classes"], zoom_range
            )
        else:
            lo, hi = (math.log(v) for v in zoom_range)
            factor = math.exp(lo + (hi - lo) * float(torch.rand(())))
            offset = (float(torch.rand(())), float(torch.rand(())))
            sample["image"], boxes = zoom_out(sample["image"], boxes, factor, offset)
        if boxes.shape[0]:
            sample["instances"] = torch.from_numpy(
                bboxes_to_corners(boxes.numpy().astype(np.float32))
            )[None].to(corners.dtype)
        else:
            sample["instances"] = torch.full((1, 1, 4, 2), float("nan"))
        return sample

    def _zoom_out_on_frame(self, image, boxes, classes, zoom_range, points=None):
        """Shrink the fitted frame onto another random training frame.

        The canvas frame is read, channel-coerced and fitted to the frame's size like
        any frame (``bbox_detr``: its ``resize_mode``; the other box detectors:
        letterbox; no other augmentation); its boxes covered >= 50% by the pasted
        frame are dropped and the rest clipped to outside it (a box straddling the
        paste keeps only its visible side when that side is a full strip of the box).

        With ``points`` (the ``bbox_detr`` keypoint branch: ``(n, K, 3)`` points and
        weights of ``boxes``), the frame's points shrink with it, the kept canvas
        boxes bring their own points, and the points are returned as a fourth
        element. Canvas points under the shrunk frame are occluded points: they keep
        their location, or lose their weight under ``supervise_occluded: false``.
        """
        import math

        from sleap_nn.data.detr_augmentation import resize_frame, zoom_out

        # Canvas: a uniformly drawn labels file, then a uniform frame of it (a frame-uniform
        # draw would make the largest set nearly every background).
        if getattr(self, "_by_file", None) is None:
            lid = np.asarray(self.labels_idx)
            self._by_file = [np.flatnonzero(lid == u) for u in np.unique(lid)]
        grp = self._by_file[int(torch.randint(len(self._by_file), ()))]
        j = int(grp[int(torch.randint(len(grp), ()))])
        s2 = self.lf_idx_list[j]
        img2, dscale = self._read_frame(s2)
        bg = torch.from_numpy(np.transpose(img2, (2, 0, 1))[None].copy())
        if self.ensure_rgb:
            bg = convert_to_rgb(bg)
        elif self.ensure_grayscale:
            bg = convert_to_grayscale(bg)
        if bg.shape[-3] != image.shape[-3]:
            bg = bg.expand(*bg.shape[:-3], image.shape[-3], *bg.shape[-2:]).clone()
        xyxy2 = s2["bboxes"].astype(np.float32)
        if dscale is not None:
            sx, sy = dscale
            xyxy2 = xyxy2 * np.asarray([sx, sy, sx, sy], dtype=np.float32)
        b2 = torch.from_numpy(xyxy2).reshape(-1, 4)
        p2 = ()
        if points is not None:
            p2 = torch.from_numpy(s2["kpts"].copy()).reshape(
                len(b2), len(self._kpt_names), 3
            )
            if dscale is not None:
                p2[..., :2] *= torch.tensor(dscale, dtype=p2.dtype)
            p2 = (p2,)
        bg, b2, _, *p2 = resize_frame(
            bg,
            b2,
            tuple(int(v) for v in image.shape[-2:]),
            getattr(self, "resize_mode", "letterbox"),
            *p2,
        )
        bg = bg.to(image.dtype)
        c2 = torch.from_numpy(s2["bbox_classes"]).long()
        lo, hi = (math.log(float(v)) for v in zoom_range)
        f = math.exp(lo + (hi - lo) * float(torch.rand(())))
        off = (float(torch.rand(())), float(torch.rand(())))
        p1 = () if points is None else (points,)
        small, b1, *p1 = zoom_out(image, boxes, f, off, *p1)
        H, W = image.shape[-2:]
        h, w = max(1, int(round(H * f))), max(1, int(round(W * f)))
        oy, ox = int(round(off[0] * (H - h))), int(round(off[1] * (W - w)))
        out = bg.clone()
        out[..., oy : oy + h, ox : ox + w] = small[..., oy : oy + h, ox : ox + w]
        keep_b, keep_c, keep_p = [], [], []
        for j, (bb, cc) in enumerate(zip(b2, c2)):
            x1, y1, x2, y2 = [float(v) for v in bb]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area <= 0:
                continue
            ix = max(0.0, min(x2, ox + w) - max(x1, ox))
            iy = max(0.0, min(y2, oy + h) - max(y1, oy))
            if ix * iy >= 0.5 * area:
                continue
            if ix * iy > 0:  # clip to the visible side when it is a full strip
                if y1 >= oy and y2 <= oy + h:
                    x1, x2 = (x1, ox) if x1 < ox else (ox + w, x2)
                elif x1 >= ox and x2 <= ox + w:
                    y1, y2 = (y1, oy) if y1 < oy else (oy + h, y2)
            keep_b.append([x1, y1, x2, y2])
            keep_c.append(int(cc))
            if points is not None:
                pj = p2[0][j]
                if not self._kpt_supervise_occluded:
                    pj = _unweight_points_in_rect(pj, (ox, oy, ox + w, oy + h))
                keep_p.append(pj)
        if keep_b:
            boxes = torch.cat([b1, torch.tensor(keep_b, dtype=b1.dtype)], 0)
            classes = torch.cat([classes, torch.tensor(keep_c, dtype=classes.dtype)], 0)
        else:
            boxes = b1
        if points is None:
            return out, boxes, classes
        points = p1[0]
        if keep_p:
            points = torch.cat([points, torch.stack(keep_p).to(points.dtype)], 0)
        return out, boxes, classes, points


def _opt(node, key, default):
    """``node[key]``, or ``default`` when absent or ``None`` (0 is kept)."""
    value = node.get(key, None)
    return default if value is None else value


class DetrBBoxDataset(BBoxDataset):
    """:class:`BBoxDataset` for ``bbox_detr``: RF-DETR's resize, crop and flip.

    Every frame is fitted to a fixed training size by ``resize_mode`` (``squash``
    or ``letterbox``; ``max_height`` x ``max_width``, or the largest per-batch
    multi-scale size when multi-scale is on). Training frames first go through
    RF-DETR's geometry (:func:`~sleap_nn.data.detr_augmentation.
    detr_train_transform`, from ``augmentation_config.detr``), then the stock
    ``intensity`` / ``geometric`` augmentation. Boxes are clipped to the frame as
    edge coordinates and dropped only when no area is left (RF-DETR keeps every
    box with a positive area). Targets come from the
    :class:`~sleap_nn.data.bboxes.SetTargetEncoder`.

    Every step of that chain starts by shrinking the frame, so ``reduced_decode``
    is on: a JPEG much larger than the training size (CrowdHuman photos up to
    10,800 px, JRDB-Pose panoramas) is decoded at 1/2, 1/4 or 1/8 scale whenever
    that is still at least as large as the frame's next resize target
    (:meth:`min_decode_scale`; see :class:`BBoxDataset`).

    Attributes:
        resize_mode: ``"squash"`` or ``"letterbox"``.
        train_hw: ``(height, width)`` frames are fitted to.
        detr_aug: The ``augmentation_config.detr`` options (``None``: none).
    """

    _min_box_size = 0.0
    _edge_coords = True
    reduced_decode = True

    def __init__(
        self,
        *args,
        resize_mode: str = "letterbox",
        train_hw: Optional[Tuple[int, int]] = None,
        detr_aug: Optional[Any] = None,
        ignore_box_category: Optional[str] = None,
        keypoints: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Initialize class attributes (see :class:`BBoxDataset`).

        Args:
            resize_mode: ``"squash"`` or ``"letterbox"``.
            train_hw: ``(height, width)`` frames are fitted to (default: max_hw).
            detr_aug: The ``augmentation_config.detr`` options.
            ignore_box_category: Experimental: the category of the ignore boxes
                (``data_config.ignore_box_category``).
            keypoints: Experimental keypoint branch: ``{"part_names": [...],
                "node_loss_mask": bool, "supervise_occluded": bool,
                "require_poses": bool, "split": str}`` (``require_poses``: raise
                when no box is linked to a pose instance with labelled nodes;
                ``split``: ``"training"`` or ``"validation"``, for messages). Each box
                then carries its linked instance's points (by node name) and
                per-node weights through every augmentation into the set targets
                (``set_keypoints``, ``set_keypoint_visible``,
                ``set_keypoint_weights``); ignore boxes carry none. ``None``: boxes
                only.
            *args: :class:`BBoxDataset` arguments.
            **kwargs: :class:`BBoxDataset` arguments.
        """
        # Read by `_get_lf_idx_list`, which runs inside `BaseDataset.__init__`.
        self.ignore_box_category = ignore_box_category
        if keypoints is not None:
            self._kpt_names = list(keypoints["part_names"])
            self._kpt_node_mask = bool(keypoints.get("node_loss_mask", True))
            self._kpt_supervise_occluded = bool(
                keypoints.get("supervise_occluded", True)
            )
        kwargs.setdefault("min_visible_fraction", 0.0)
        paste_p = (
            float(detr_aug.get("paste_p", 0.0) or 0.0) if detr_aug is not None else 0.0
        )
        apply_aug = bool(kwargs.get("apply_aug", False))
        # Copy-paste needs each box's instance hull, captured while indexing.
        self._capture_hulls = paste_p > 0 and apply_aug
        super().__init__(*args, **kwargs)
        if self.scale != 1.0:
            raise ValueError(
                "bbox_detr fits frames to max_height x max_width; "
                f"data_config.preprocessing.scale must be 1.0, got {self.scale}."
            )
        if train_hw is None:
            if None in tuple(self.max_hw):
                raise ValueError(
                    "bbox_detr training needs data_config.preprocessing.max_height "
                    "and max_width (the model input size)."
                )
            train_hw = tuple(self.max_hw)
        self.resize_mode = resize_mode
        self.train_hw = (int(train_hw[0]), int(train_hw[1]))
        self.detr_aug = detr_aug
        self._check_banks(self.intensity_aug if self.apply_aug else None)
        self._carries_classes = bool(
            detr_aug is not None
            and str(detr_aug.get("zoom_out_canvas", "zero") or "zero") == "frame"
            and float(detr_aug.get("zoom_out_p", 0.0) or 0.0) > 0
        )
        if self._carries_classes:
            # A frame zoomed out onto another training frame keeps the visible boxes
            # of both, so a sample holds up to twice the largest per-frame box count.
            self.max_instances = 2 * int(self.max_instances)
            if hasattr(self.target_encoder, "max_targets"):
                self.target_encoder.max_targets = self.max_instances
        if self._capture_hulls:
            # Copy-paste adds up to `paste_max` boxes to a sample.
            self._carries_classes = True
            self.max_instances = int(self.max_instances) + int(
                detr_aug.get("paste_max", 6) or 6
            )
            if hasattr(self.target_encoder, "max_targets"):
                self.target_encoder.max_targets = self.max_instances
        if self._kpt_names is not None:
            # The mirror flips swap the skeleton's symmetric pairs, by node name.
            pairs = set()
            for label in self.labels_list:
                for skeleton in label.skeletons:
                    for sym in skeleton.symmetries:
                        a, b = (n.name for n in sym.nodes)
                        if a in self._kpt_names and b in self._kpt_names:
                            i, j = self._kpt_names.index(a), self._kpt_names.index(b)
                            pairs.add((min(i, j), max(i, j)))
            self._kpt_pairs = sorted(pairs)
            self._kpt_flip_order = mirror_order(len(self._kpt_names), self._kpt_pairs)
            # The stock flip swaps the same pairs, offset past the 4 box corners.
            self.symmetric_inds = [(4 + i, 4 + j) for i, j in self._kpt_pairs]
            self._check_kpt_poses(
                bool(keypoints.get("require_poses", False)),
                str(keypoints.get("split", "") or ""),
            )

    def _check_kpt_poses(self, require: bool, split: str = "") -> None:
        """Warn about files whose boxes have no pose; raise if no box has one.

        A box trains keypoints only when it is linked to a pose instance
        (``box.instance``) with at least one labelled keypoint node. The messages
        tell the two causes apart: boxes not linked to instances, or linked
        instances whose ``part_names`` nodes are all unlabelled.

        Args:
            require: Raise when no box of the dataset has a pose (the training set:
                the keypoint branch would train nothing).
            split: ``"training"`` or ``"validation"``, for the messages.

        Raises:
            ValueError: With ``require``, if no box has a pose.
        """
        what = f"{split} file" if split else "file"
        unlinked_hint = (
            "derive the boxes from the poses (data_config.bbox_source: instances) "
            "or link each box to its instance (box.instance)"
        )
        unlabelled_hint = (
            "every keypoint node is unlabelled there (provenance['labeled_nodes'] "
            "or the points' labeled flags leave none of part_names labelled)"
        )
        counts = getattr(self, "_kpt_box_counts", [])
        for i, (n_boxes, n_linked, n_posed) in enumerate(counts):
            if not n_boxes or n_posed:
                continue
            if not n_linked:
                logger.warning(
                    f"bbox_detr keypoints: none of the {n_boxes} boxes of {what} {i} "
                    "is linked to a pose instance, so its boxes train boxes only; "
                    f"{unlinked_hint}."
                )
            else:
                logger.warning(
                    f"bbox_detr keypoints: {n_linked} of the {n_boxes} boxes of "
                    f"{what} {i} are linked to pose instances, but {unlabelled_hint}, "
                    "so its boxes train boxes only."
                )
        if require and counts and not sum(c[2] for c in counts):
            if not sum(c[1] for c in counts):
                cause = f"no training box is linked to a pose instance; {unlinked_hint}"
            else:
                cause = (
                    "the training boxes are linked to pose instances, but "
                    f"{unlabelled_hint}"
                )
            raise ValueError(
                f"bbox_detr keypoints: {cause}. The keypoint branch would train "
                "nothing; fix the labels or turn the keypoints off."
            )

    def _kpt_file_weights(self, labels: sio.Labels) -> np.ndarray:
        """The keypoint branch's node mask of one file (all ones without masking).

        ``provenance["labeled_nodes"]`` is read once per file. Its node names, or
        indices into the file's own skeleton, are matched to the keypoint names by
        name.
        """
        if not self._kpt_node_mask:
            return np.ones(len(self._kpt_names), dtype=np.float32)
        cache = self.__dict__.setdefault("_kpt_file_weights_cache", {})
        if id(labels) not in cache:
            cache[id(labels)] = _labeled_node_mask(labels, self._kpt_names)
        return cache[id(labels)]

    def min_decode_scale(self, height: int, width: int) -> float:
        """Smallest scale of a ``height x width`` frame that no later step enlarges.

        The fit to ``train_hw`` (letterbox: the limiting axis; squash: both axes)
        and, in training with RF-DETR's crop branch on, the resize of the shortest
        side to the largest of ``shortest_sides``.
        """
        out_h, out_w = self.train_hw
        if self.resize_mode == "squash":
            scale = max(out_h / height, out_w / width)
        else:
            scale = min(out_h / height, out_w / width)
        aug = self.detr_aug
        if self.apply_aug and aug is not None and float(aug["crop_p"]) > 0:
            side = max(int(v) for v in aug["shortest_sides"])
            scale = max(scale, side / min(height, width))
        return scale

    @staticmethod
    def _effective_translucent_occl_p(p_occl: float, n_boxes: int) -> float:
        """Balance translucent shelter/band exposure on empty/negative frames (min(1.0, 2.0 * p_occl))."""
        if p_occl <= 0:
            return 0.0
        return float(p_occl) if n_boxes > 0 else float(min(1.0, 2.0 * p_occl))

    def _allow_dihedral_for_file(self, labels_idx: Optional[int]) -> bool:
        """Gate vertical flip and 90-deg rotation by per-dataset camera view.

        When ``detr_aug.dihedral_views`` is configured (a list of view strings aligned
        with ``train_labels_path``, e.g. ``"top"``, ``"bottom"``, ``"side"``, ``"angled"``),
        dihedral ops (``vflip_p``, ``rot90_p``) are enabled ONLY when the sample's view is
        in ``detr_aug.dihedral_allowed_views`` (default ``("top", "bottom")``) and
        automatically disabled for ``side``/``angled`` cameras. When ``dihedral_views`` is
        unset, returns ``True`` (backwards-compatible).
        """
        aug = self.detr_aug
        if aug is None:
            return False
        views = aug.get("dihedral_views", None)
        if views is None or labels_idx is None:
            return True
        if labels_idx < 0 or labels_idx >= len(views):
            return False
        allowed = aug.get("dihedral_allowed_views", ("top", "bottom"))
        allowed_set = {str(v).lower() for v in allowed}
        return str(views[labels_idx]).lower() in allowed_set

    def _apply_common_preprocessing(self, sample: Dict) -> Dict:
        """Channels, RF-DETR geometry + fit to ``train_hw``, pad, then stock aug."""
        labels_idx = sample.pop("_labels_idx", None)
        if self.ensure_rgb:
            sample["image"] = convert_to_rgb(sample["image"])
        elif self.ensure_grayscale:
            sample["image"] = convert_to_grayscale(sample["image"])

        frame_photo = self.apply_aug and bool(
            self.intensity_aug is not None
            and self.intensity_aug.get("frame_photometric", False)
        )
        if frame_photo:
            sample["image"] = self._frame_photometric(sample["image"])

        corners = sample["instances"]  # (1, n, 4, 2)
        kpt = self._kpt_names is not None
        # Keypoint branch: the pseudo-instances are (1, n, 4 + K, 2); the points
        # travel as (n, K, 3) `x, y, weight` (`pts` holds them, or nothing).
        pts = ()
        if kpt:
            pts = (torch.cat([corners[0, :, 4:], sample.pop("_kpt_w")[..., None]], -1),)
            corners = corners[..., :4, :]
        boxes = corners_to_bboxes(corners[0])
        if "_classes" in sample:
            finite = torch.isfinite(boxes).all(-1)
            boxes = boxes[finite]
            pts = tuple(p[finite] for p in pts)
        in_hw = tuple(sample["image"].shape[-2:])
        if self.apply_aug and self.detr_aug is not None:
            aug = self.detr_aug
            allow_dihedral = self._allow_dihedral_for_file(labels_idx)
            # Keep negative/empty primary frames wholly negative by zooming onto
            # a black canvas rather than pasting onto a positive background frame.
            use_frame_canvas = (
                str(aug.get("zoom_out_canvas", "zero") or "zero") == "frame"
                and boxes.shape[0] > 0
            )
            sample["image"], boxes, *pts = detr_train_transform(
                sample["image"],
                boxes,
                self.train_hw,
                self.resize_mode,
                crop_p=float(aug["crop_p"]),
                shortest_sides=[int(v) for v in aug["shortest_sides"]],
                crop_range=tuple(int(v) for v in aug["crop_range"]),
                flip_p=float(aug["flip_p"]),
                vflip_p=(
                    float(aug.get("vflip_p", 0.0) or 0.0) if allow_dihedral else 0.0
                ),
                rot90_p=(
                    float(aug.get("rot90_p", 0.0) or 0.0) if allow_dihedral else 0.0
                ),
                zoom_out_p=(
                    0.0
                    if use_frame_canvas
                    else float(aug.get("zoom_out_p", 0.0) or 0.0)
                ),
                zoom_out_range=(
                    float(aug.get("zoom_out_min", 0.4) or 0.4),
                    float(aug.get("zoom_out_max", 1.0) or 1.0),
                ),
                **(dict(points=pts[0], flip_order=self._kpt_flip_order) if kpt else {}),
            )
            if use_frame_canvas:
                p_zo = float(aug.get("zoom_out_p", 0.0) or 0.0)
                if p_zo > 0 and float(torch.rand(())) < p_zo:
                    sample["image"], boxes, sample["_classes"], *pts = (
                        self._zoom_out_on_frame(
                            sample["image"],
                            boxes,
                            sample["_classes"],
                            (
                                float(aug.get("zoom_out_min", 0.4) or 0.4),
                                float(aug.get("zoom_out_max", 1.0) or 1.0),
                            ),
                            *pts,
                        )
                    )
            p_paste = float(aug.get("paste_p", 0.0) or 0.0)
            if self._capture_hulls and p_paste > 0 and float(torch.rand(())) < p_paste:
                sample["image"], boxes, sample["_classes"], *pts = self._paste_animals(
                    sample["image"], boxes, sample["_classes"], *pts
                )
            p_occl = float(aug.get("translucent_occl_p", 0.0) or 0.0)
            if p_occl > 0:
                # Balance pos-vs-neg exposure: apply BOTH domes (55%) and fabric bands (45%)
                # at min(1.0, 2.0 * p_occl) on negative frames so blurred patches/bands never
                # become positive-only shortcuts on empty arenas or cluttered bedding.
                eff_p_occl = self._effective_translucent_occl_p(
                    p_occl, int(boxes.shape[0])
                )
                if float(torch.rand(())) < eff_p_occl:
                    from sleap_nn.data.detr_augmentation import (
                        apply_translucent_shelter_or_jacket,
                    )

                    if getattr(self, "_occl_pid", None) != os.getpid():
                        self._occl_rng = np.random.default_rng(
                            (31, torch.initial_seed())
                        )
                        self._occl_pid = os.getpid()
                    sample["image"] = apply_translucent_shelter_or_jacket(
                        sample["image"],
                        boxes,
                        alpha_range=(
                            float(aug.get("translucent_occl_alpha_min", 0.25) or 0.25),
                            float(aug.get("translucent_occl_alpha_max", 0.58) or 0.58),
                        ),
                        rng=self._occl_rng,
                    )
            p_hf = float(_opt(aug, "hard_fixture_p", 0.0))
            hf_bank = aug.get("hard_fixture_bank", None)
            if p_hf > 0 and hf_bank:
                # Experimental hard-negative patches (no boxes added).
                if getattr(self, "_hf_pid", None) != os.getpid():
                    from sleap_nn.data.detr_augmentation import HardFixtureCopyPaste

                    self._hf_aug = HardFixtureCopyPaste(
                        bank_path=str(hf_bank),
                        p=p_hf,
                        min_patches=int(_opt(aug, "hard_fixture_min", 1)),
                        max_patches=int(_opt(aug, "hard_fixture_max", 3)),
                        scale_range=(
                            float(_opt(aug, "hard_fixture_scale_min", 0.6)),
                            float(_opt(aug, "hard_fixture_scale_max", 1.4)),
                        ),
                        feather=float(_opt(aug, "hard_fixture_feather", 0.18)),
                    )
                    self._hf_rng = np.random.default_rng((53, torch.initial_seed()))
                    self._hf_pid = os.getpid()
                sample["image"] = self._hf_aug(sample["image"], boxes, rng=self._hf_rng)
            scale_xy = (self.train_hw[1] / in_hw[1], self.train_hw[0] / in_hw[0])
        else:
            sample["image"], boxes, scale_xy, *pts = resize_frame(
                sample["image"], boxes, self.train_hw, self.resize_mode, *pts
            )
        sample["instances"] = torch.from_numpy(bboxes_to_corners(boxes.numpy()))[None]
        if kpt:
            points = pts[0].reshape(-1, len(self._kpt_names), 3).to(torch.float32)
            sample["instances"] = torch.cat(
                [sample["instances"], points[None, ..., :2]], -2
            )
            sample["_kpt_w"] = points[..., 2]
        # Per-axis input scale (both equal for letterbox); approximate after a crop.
        sample["eff_scale"] = torch.tensor(scale_xy, dtype=torch.float32)
        sample["image"] = apply_pad_to_stride(
            sample["image"], max_stride=self.max_stride
        )

        if self.apply_aug:
            if self.intensity_aug is not None and not frame_photo:
                sample["image"], sample["instances"] = apply_intensity_augmentation(
                    sample["image"], sample["instances"], **self.intensity_aug
                )
            if self.geometric_aug is not None and kpt:
                # The keypoint weights swap with their nodes on a mirror flip.
                kw = sample["_kpt_w"]
                weights = torch.cat([kw.new_zeros(kw.shape[0], 4), kw], -1)[None]
                sample["image"], sample["instances"], weights = (
                    apply_geometric_augmentation(
                        sample["image"],
                        sample["instances"],
                        symmetric_inds=self.symmetric_inds,
                        node_weights=weights,
                        **self.geometric_aug,
                    )
                )
                sample["_kpt_w"] = weights[0, :, 4:]
            elif self.geometric_aug is not None:
                sample["image"], sample["instances"] = apply_geometric_augmentation(
                    sample["image"],
                    sample["instances"],
                    symmetric_inds=self.symmetric_inds,
                    **self.geometric_aug,
                )[:2]
        return sample

    def _paste_animals(self, image, boxes, classes, points=None):
        """Paste animals cut from other training frames onto the fitted frame.

        ``augmentation_config.detr.paste_*``. Source frames (a uniformly drawn file,
        then frame, up to ``paste_frames`` of them) are read and fitted to
        ``train_hw`` like any frame, so an animal starts at the size it has in its own
        fitted frame; each is then scaled by a log-uniform factor, flipped and turned
        by a multiple of 90 degrees at random, and blended in with a soft mask (its
        instance's point hull, dilated and feathered:
        :func:`~sleap_nn.data.detr_augmentation.hull_mask`) at a random place inside
        the frame's content (not on the letterbox padding), overlapping the boxes
        already there by at most ``paste_overlap`` of its own box and never covering
        half of one. Its box is its source box, transformed the same way.

        With ``points`` (the keypoint branch: ``(n, K, 3)`` points and weights of
        ``boxes``), each pasted animal brings its instance's points, transformed the
        same way (points outside its source box are not pasted and become NaN; a
        mirror flip swaps the symmetric nodes), and the points are returned as a
        fourth element. Points of earlier animals under the pasted mask are occluded
        points: they keep their location, or lose their weight under
        ``supervise_occluded: false``.
        """
        import math

        from sleap_nn.data.detr_augmentation import hull_mask, resize_frame

        aug = self.detr_aug
        n_max = int(aug.get("paste_max", 6) or 6)
        n_frames = int(aug.get("paste_frames", 2) or 2)
        lo = math.log(float(aug.get("paste_scale_min", 0.3) or 0.3))
        hi = math.log(float(aug.get("paste_scale_max", 1.2) or 1.2))
        overlap = float(aug.get("paste_overlap", 0.3))
        dilate = float(aug.get("paste_dilate", 0.08))
        feather = float(aug.get("paste_feather", 0.04))
        budget = int(torch.randint(1, n_max + 1, ()))

        H, W = image.shape[-2:]
        nz = (image.reshape(-1, H, W) != 0).any(0)
        rows, cols = nz.any(1).nonzero(), nz.any(0).nonzero()
        if not len(rows):
            return (
                (image, boxes, classes)
                if points is None
                else (image, boxes, classes, points)
            )
        Hc, Wc = int(rows.max()) + 1, int(cols.max()) + 1
        placed = boxes.reshape(-1, 4).clone().float()
        out = image.clone()
        new_b, new_c, new_p = [], [], []
        if getattr(self, "_by_file", None) is None:
            lid = np.asarray(self.labels_idx)
            self._by_file = [np.flatnonzero(lid == u) for u in np.unique(lid)]
        for _ in range(n_frames):
            if len(new_b) >= budget:
                break
            grp = self._by_file[int(torch.randint(len(self._by_file), ()))]
            s2 = self.lf_idx_list[int(grp[int(torch.randint(len(grp), ()))])]
            hulls = s2.get("paste_hulls")
            if hulls is None or not np.isfinite(hulls).any():
                continue
            img2, dscale = self._read_frame(s2)
            src = torch.from_numpy(np.transpose(img2, (2, 0, 1))[None].copy())
            if self.ensure_rgb:
                src = convert_to_rgb(src)
            elif self.ensure_grayscale:
                src = convert_to_grayscale(src)
            if src.shape[-3] != image.shape[-3]:
                src = src.expand(*src.shape[:-3], image.shape[-3], *src.shape[-2:])
            xyxy2 = s2["bboxes"].astype(np.float32)
            hulls = hulls.astype(np.float32)
            if dscale is not None:
                sx, sy = dscale
                xyxy2 = xyxy2 * np.asarray([sx, sy, sx, sy], dtype=np.float32)
                hulls = hulls * np.asarray([sx, sy], dtype=np.float32)
            p2 = ()
            if points is not None:
                p2 = torch.from_numpy(s2["kpts"].copy()).reshape(
                    len(xyxy2), len(self._kpt_names), 3
                )
                if dscale is not None:
                    p2[..., :2] *= torch.tensor(dscale, dtype=p2.dtype)
                p2 = (p2,)
            src, b2, (fx, fy), *p2 = resize_frame(
                src,
                torch.from_numpy(xyxy2).reshape(-1, 4),
                self.train_hw,
                self.resize_mode,
                *p2,
            )
            hulls = hulls * np.asarray([fx, fy], dtype=np.float32)
            src = src.to(torch.float32)
            c2 = s2["bbox_classes"]
            for k in torch.randperm(len(b2)).tolist():
                if len(new_b) >= budget:
                    break
                if not np.isfinite(hulls[k]).any():
                    continue
                x1, y1 = int(math.floor(float(b2[k, 0]))), int(
                    math.floor(float(b2[k, 1]))
                )
                x2, y2 = int(math.ceil(float(b2[k, 2]))), int(
                    math.ceil(float(b2[k, 3]))
                )
                x1, y1 = max(x1, 0), max(y1, 0)
                x2, y2 = min(x2, src.shape[-1]), min(y2, src.shape[-2])
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                patch = src[0, :, y1:y2, x1:x2]
                mask = hull_mask(
                    hulls[k] - np.asarray([x1, y1], dtype=np.float32),
                    (y2 - y1, x2 - x1),
                    dilate * max(x2 - x1, y2 - y1),
                    feather * max(x2 - x1, y2 - y1),
                )
                f = math.exp(lo + (hi - lo) * float(torch.rand(())))
                ph, pw = int(round((y2 - y1) * f)), int(round((x2 - x1) * f))
                if ph < 4 or pw < 4:
                    continue
                pm = torch.cat([patch, mask[None]], 0)
                pm = torch.nn.functional.interpolate(
                    pm[None],
                    size=(ph, pw),
                    mode="bilinear",
                    antialias=f < 1,
                    align_corners=False,
                )[0]
                mirror = float(torch.rand(())) < 0.5
                if mirror:
                    pm = pm.flip(-1)
                turns = int(torch.randint(4, ()))
                if turns:
                    pm = pm.rot90(turns, dims=(-2, -1))
                if points is not None:
                    pk = _patch_points(
                        p2[0][k],
                        (x1, y1, x2, y2),
                        (ph, pw),
                        self._kpt_flip_order if mirror else None,
                        turns,
                    )
                ph, pw = pm.shape[-2:]
                if ph > Hc or pw > Wc:
                    continue
                for _try in range(10):
                    oy = int(torch.randint(Hc - ph + 1, ()))
                    ox = int(torch.randint(Wc - pw + 1, ()))
                    cand = torch.tensor(
                        [[ox, oy, ox + pw, oy + ph]], dtype=torch.float32
                    )
                    if len(placed):
                        lt = torch.maximum(cand[:, :2], placed[:, :2])
                        rb = torch.minimum(cand[:, 2:], placed[:, 2:])
                        inter = (rb - lt).clamp(min=0).prod(-1)
                        area_p = (placed[:, 2:] - placed[:, :2]).clamp(min=0).prod(-1)
                        if float(inter.max()) > overlap * ph * pw or bool(
                            (inter >= 0.5 * area_p.clamp(min=1e-6)).any()
                        ):
                            continue
                    region = out[..., oy : oy + ph, ox : ox + pw].to(torch.float32)
                    alpha = pm[-1:].clamp(0, 1)
                    blend = alpha * pm[:-1] + (1 - alpha) * region
                    if not out.dtype.is_floating_point:
                        blend = blend.round().clamp(0, 255)
                    out[..., oy : oy + ph, ox : ox + pw] = blend.to(out.dtype)
                    placed = torch.cat([placed, cand], 0)
                    new_b.append(cand[0])
                    new_c.append(int(c2[k]))
                    if points is not None:
                        if not self._kpt_supervise_occluded:
                            points = _unweight_points_under(points, alpha[0], ox, oy)
                            new_p = [
                                _unweight_points_under(q, alpha[0], ox, oy)
                                for q in new_p
                            ]
                        new_p.append(pk + pk.new_tensor([ox, oy, 0.0]))
                    break
        if new_b:
            boxes = torch.cat(
                [boxes.reshape(-1, 4), torch.stack(new_b).to(boxes.dtype)], 0
            )
            classes = torch.cat([classes, torch.tensor(new_c, dtype=classes.dtype)], 0)
        if points is None:
            return out, boxes, classes
        if new_p:
            points = torch.cat([points, torch.stack(new_p).to(points.dtype)], 0)
        return out, boxes, classes, points

    def _check_banks(self, intensity_aug) -> None:
        """Validate the experimental ``.npz`` banks now (main process).

        The augmentations load them lazily in each worker; this makes a wrong
        path or layout fail at dataset construction instead of epochs later.
        """
        from sleap_nn.data.detr_augmentation import HARD_FIXTURE_BANK_ARRAYS
        from sleap_nn.data.photometric_extra import DHF_BANK_ARRAYS, validate_npz_bank

        aug = self.detr_aug
        if (
            self.apply_aug
            and aug is not None
            and aug.get("hard_fixture_bank")
            and float(_opt(aug, "hard_fixture_p", 0.0)) > 0
        ):
            validate_npz_bank(
                aug["hard_fixture_bank"], HARD_FIXTURE_BANK_ARRAYS, "hard_fixture_bank"
            )
        if (
            intensity_aug is not None
            and intensity_aug.get("dhf_bank")
            and float(_opt(intensity_aug, "dhf_p", 0.0)) > 0
        ):
            validate_npz_bank(intensity_aug["dhf_bank"], DHF_BANK_ARRAYS, "dhf_bank")

    def _frame_photometric(self, image: torch.Tensor) -> torch.Tensor:
        """The warp pipeline's photometric ops on a whole ``(1, C, H, W)`` uint8 frame.

        ``intensity.frame_photometric`` (experimental): contrast, brightness, HSV,
        blurs, noise and :mod:`sleap_nn.data.photometric_extra`, drawn from one
        generator per worker process.
        """
        from sleap_nn.data.topdown_warp import WarpAug

        if getattr(self, "_photo_pid", None) != os.getpid():
            self._photo_aug = WarpAug.from_configs(None, self.intensity_aug)
            self._photo_rng = np.random.default_rng((17, torch.initial_seed()))
            self._photo_pid = os.getpid()
        dtype = image.dtype
        x = image[0] if image.ndim == 4 else image
        hwc = x.permute(1, 2, 0).contiguous().numpy()
        if hwc.dtype != np.uint8:
            hwc = np.clip(hwc, 0, 255).astype(np.uint8)
        out = self._photo_aug.intensity(hwc, self._photo_rng)
        if out.ndim == 2:
            out = out[:, :, None]
        t = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).to(dtype)
        return t[None] if image.ndim == 4 else t


# Minimum number of tile-local foreground pixels for a mask to be "owned" by a tile.
# Guards against degenerate near-empty slivers (and all-zero background masks, whose
# `_compute_mask_centroids` fallback lands at the tile center) being kept as owners.
_MIN_OWNED_FG_PX = 4


class BottomUpSegmentationTiledDataset(BaseDataset):
    """Bottom-up segmentation dataset that emits fixed-size tiles (Phase C).

    Structural analogue of :class:`SingleInstanceTiledDataset` for the center-offset
    instance-segmentation pipeline. Each frame is decomposed into overlapping square
    tiles (foreground-aware random draws for training, a deterministic grid for
    validation). A frame is decoded / channel-coerced / scaled once (cached in a
    per-worker LRU together with its decoded per-instance masks) and reused across all
    of its tiles. Each tile is then cut out with a constant-zero pad; when geometric
    augmentation is enabled the tile is taken via a ``sqrt(2)`` halo so a rotation has
    valid context, co-transforming every per-instance mask with the SAME affine matrix
    as the image (nearest-neighbor, re-binarized). An ownership filter keeps only the
    masks whose (tile-local) centroid lands inside the tile so off-tile instances do
    not seed spurious center-offset regression, and the segmentation GT tensors
    (foreground mask, instance-center heatmap, per-pixel offsets) are generated on
    tile-local coordinates.

    Emits one sample per ``(frame, tile-slot)``; ``__len__`` is the total number of
    tile slots. Returned samples match the ``BottomUpSegmentationDataset`` key contract
    (plus an ``int32`` ``tile_origin`` of shape ``(2,)``), so the default collate and
    the ``BottomUpSegmentationLightningModule`` apply with no changes.

    Attributes:
        seg_head_config: Configuration for the segmentation (foreground) head.
        center_head_config: Configuration for the instance center heatmap head.
        offset_head_config: Configuration for the center offset head.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        seg_head_config: DictConfig,
        center_head_config: DictConfig,
        offset_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        tiling: Optional[Union[DictConfig, Any]] = None,
        base_seed: int = 0,
    ) -> None:
        """Initialize class attributes."""
        self.seg_head_config = seg_head_config
        self.center_head_config = center_head_config
        self.offset_head_config = offset_head_config
        # Segmentation never uses negative frames (degenerate num_nodes/instances).
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=False,
            tiling=tiling,
            output_stride=seg_head_config.output_stride,
            base_seed=base_seed,
        )

        # Per-(frame, tile-slot) descriptors + contiguous per-frame index blocks.
        self.tile_idx_list = self._get_tile_idx_list(labels)
        self.frame_blocks = self._build_frame_blocks(self.tile_idx_list)

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return per-frame samples for frames that have segmentation masks.

        Mirrors ``BottomUpSegmentationDataset._get_lf_idx_list``: indexes frames by
        their masks (not keypoint instances) and captures the decoded mask arrays so
        ``__getitem__`` never needs a live ``Labels`` handle. This is what the base
        ``__init__`` stores as ``self.lf_idx_list`` (used for image caching);
        ``_get_tile_idx_list`` explodes it into per-tile descriptors.
        """
        from sleap_nn.inference.segmentation_convert import decode_mask_to_image_res

        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None)
                if not lf_masks:
                    continue
                # Scale-aware decode up to the IMAGE-pixel grid (scale-1 GT masks
                # take the zero-copy fast path); see BottomUpSegmentationDataset.
                mask_arrays = [decode_mask_to_image_res(m) for m in lf_masks]
                if len(mask_arrays) == 0:
                    continue
                video_idx = label.videos.index(lf.video)
                lf_idx_list.append(
                    {
                        "labels_idx": labels_idx,
                        "lf_idx": lf_idx,
                        "video_idx": video_idx,
                        "frame_idx": lf.frame_idx,
                        "is_negative": False,
                        "instances": None,
                        "masks": mask_arrays,
                    }
                )
        return lf_idx_list

    def _get_tile_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return per-(frame, tile-slot) descriptors for the tiled seg dataset.

        Mirrors :meth:`BaseDataset._get_tile_idx_list` but keys off the mask-indexed
        per-frame list (``self.lf_idx_list``, built by :meth:`_get_lf_idx_list`) so the
        decoded ``mask_arrays`` ride along on every descriptor. Grid (val) pins one
        descriptor per :func:`generate_tile_grid` origin (sized-frame ``H, W`` taken
        from the decoded mask shape); foreground (train) emits ``samples_per_frame``
        slots with ``tile_origin=None`` (drawn at runtime). A frame's descriptors form
        a contiguous run (the block the sampler groups on).
        """
        tile_idx_list: List[Dict] = []
        for f in self.lf_idx_list:
            mask_arrays = f["masks"]
            # Masks are at image resolution; the sized (post-scale) frame H, W match
            # `apply_resizer`'s int(dim * scale) truncation used by `_frame_sized_hw`.
            mh, mw = mask_arrays[0].shape[:2]
            if self.scale != 1.0:
                sized_hw = (int(mh * self.scale), int(mw * self.scale))
            else:
                sized_hw = (int(mh), int(mw))

            if self.tile_sampling == "grid":
                origins = generate_tile_grid(
                    sized_hw,
                    tile_size=self.tile_size,
                    overlap=self.overlap,
                    output_stride=self.output_stride,
                    max_stride=self.max_stride,
                    min_overlap_fraction=self.min_overlap_fraction,
                )
            else:
                origins = [None] * self.samples_per_frame

            for sample_k, origin in enumerate(origins):
                tile_idx_list.append(
                    {
                        "labels_idx": f["labels_idx"],
                        "lf_idx": f["lf_idx"],
                        "video_idx": f["video_idx"],
                        "frame_idx": f["frame_idx"],
                        "masks": mask_arrays,
                        "sample_k": sample_k,
                        "tile_origin": origin,
                        "is_grid": self.tile_sampling == "grid",
                        "is_negative": False,
                    }
                )
        return tile_idx_list

    def __len__(self) -> int:
        """Return the number of tile samples (frames x tiles-per-frame)."""
        return len(self.tile_idx_list)

    def _read_image(self, d: Dict) -> np.ndarray:
        """Read a frame's raw HWC image (cache/disk/labels), restoring 2D -> 3D."""
        labels_idx = d["labels_idx"]
        lf_idx = d["lf_idx"]
        if self.cache_img is not None:
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            img = self._read_video_frame(lf.video, lf.frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        return img

    def _load_sized_frame(
        self, d: Dict
    ) -> Tuple[torch.Tensor, List[np.ndarray], tuple]:
        """Decode a frame once: channel-coerce + scale the image, size-match masks.

        Returns ``(image, mask_arrays, orig_hw)`` where ``image`` is a sized
        ``(1, C, H, W)`` tensor, ``mask_arrays`` are bool arrays at the sized image
        resolution, and ``orig_hw`` is the raw full-frame ``(H, W)`` before scaling.
        """
        img = self._read_image(d)  # HWC
        orig_hw = (int(img.shape[0]), int(img.shape[1]))

        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        image = np.expand_dims(image, axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())

        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        dummy = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        image, _ = apply_resizer(image, dummy, scale=self.scale)

        mask_arrays = [np.asarray(m, dtype=bool) for m in d["masks"]]
        sized_hw = (image.shape[-2], image.shape[-1])
        if (sized_hw != orig_hw) and len(mask_arrays) > 0:
            # Resize masks to the sized image resolution with antialiased bilinear,
            # matching the image's ``apply_resizer`` / ``tvf.resize`` above
            # (standardized across every seg mask-geometry resize).
            target_h, target_w = sized_hw
            resized = []
            for m in mask_arrays:
                m_tensor = (
                    torch.from_numpy(m.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                )
                m_resized = F.interpolate(
                    m_tensor,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                resized.append(m_resized.squeeze().numpy() > 0.5)
            mask_arrays = resized

        return image, mask_arrays, orig_hw

    def _slice_halo(
        self,
        image: torch.Tensor,
        mask_arrays: List[np.ndarray],
        hy0: int,
        hx0: int,
        side: int,
    ) -> Tuple[torch.Tensor, List[np.ndarray]]:
        """Slice a ``side x side`` window (top-left ``hy0, hx0``) with constant-zero pad.

        Slices both the image and every per-instance mask at the SAME offsets so they
        stay pixel-aligned. Out-of-bounds regions are zero.
        """
        _, C, H, W = image.shape
        ys, xs = max(0, hy0), max(0, hx0)
        ye, xe = min(H, hy0 + side), min(W, hx0 + side)
        win_img = image.new_zeros((1, C, side, side))
        win_masks = [np.zeros((side, side), dtype=bool) for _ in mask_arrays]
        if ye > ys and xe > xs:
            win_img[:, :, ys - hy0 : ye - hy0, xs - hx0 : xe - hx0] = image[
                :, :, ys:ye, xs:xe
            ]
            for k, m in enumerate(mask_arrays):
                win_masks[k][ys - hy0 : ye - hy0, xs - hx0 : xe - hx0] = m[ys:ye, xs:xe]
        return win_img, win_masks

    def __getitem__(self, index) -> Dict:
        """Return dict with image + segmentation GT for one tile of one frame."""
        d = self.tile_idx_list[index]
        labels_idx = d["labels_idx"]
        video_idx = d["video_idx"]
        frame_idx = d["frame_idx"]
        epoch = int(self._epoch)
        ts = self.tile_size

        # 1. Decode the full frame once per (labels_idx, lf_idx), via per-worker LRU.
        cached = self._frame_lru().get((labels_idx, d["lf_idx"]))
        if cached is None:
            cached = self._load_sized_frame(d)
            self._frame_lru().put((labels_idx, d["lf_idx"]), cached)
        image, mask_arrays, orig_hw = cached
        sized_hw = (image.shape[-2], image.shape[-1])

        # 2. Resolve the tile origin: pinned for grid/val, drawn for train.
        if d["is_grid"]:
            tile_origin = tuple(int(v) for v in d["tile_origin"])
            aug_seed = None
        else:
            rng = np.random.default_rng(
                tile_sample_seed(
                    self.base_seed, epoch, video_idx, frame_idx, d["sample_k"]
                )
            )
            cents = _compute_mask_centroids(mask_arrays)  # list of (x, y)
            centers = (
                torch.tensor(cents, dtype=torch.float32).reshape(-1, 2)
                if len(cents) > 0
                else torch.zeros((0, 2), dtype=torch.float32)
            )
            tile_origin = draw_tile_origin(
                centers,
                sized_hw,
                ts,
                d["sample_k"],
                self.samples_per_frame,
                self.tile_fg_fraction,
                self.center_jitter,
                rng,
            )
            aug_seed = tile_sample_seed(
                self.base_seed, epoch, video_idx, frame_idx, d["sample_k"], salt=1
            )

        y0, x0 = tile_origin
        apply_geo = self.apply_aug and self.geometric_aug is not None

        # 3. Cut the tile out of the frame (image + co-transformed masks). Under
        #    geometric aug, take a sqrt(2) halo centered on the tile center so the
        #    rotation has valid context, augment image + masks with the SAME matrix
        #    (nearest-neighbor, re-binarized), then trim the center tile back out.
        if apply_geo:
            halo = int(math.ceil(ts * math.sqrt(2)))
            hy0 = y0 - (halo - ts) // 2
            hx0 = x0 - (halo - ts) // 2
            halo_img, halo_masks = self._slice_halo(image, mask_arrays, hy0, hx0, halo)

            if len(halo_masks) > 0:
                halo_masks_t = torch.from_numpy(
                    np.stack([hm.astype(np.float32) for hm in halo_masks])
                ).unsqueeze(
                    0
                )  # (1, K, halo, halo)
                # The skia geometric backend samples its transform from the GLOBAL
                # numpy RNG (and torch); seed both so the halo path is reproducible.
                np.random.seed(aug_seed & 0xFFFFFFFF)
                torch.manual_seed(aug_seed)
                halo_img, _, halo_masks_t = apply_geometric_augmentation(
                    halo_img,
                    torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                    masks=halo_masks_t,
                    **dict(self.geometric_aug),
                )
                halo_masks = [
                    halo_masks_t[0, k].numpy() > 0.5
                    for k in range(halo_masks_t.shape[1])
                ]

            # Trim the augmented halo back to `ts`, centered on the halo center:
            # crop_and_resize for the image (codebase convention), an equivalent
            # integer center-slice for the (axis-aligned) mask arrays.
            c = halo / 2.0
            bbox = make_centered_bboxes(
                torch.tensor([[c, c]], dtype=torch.float32), ts, ts
            )
            tile_image = crop_and_resize(halo_img, boxes=bbox, size=(ts, ts))
            off = (halo - ts) // 2
            tile_masks = [hm[off : off + ts, off : off + ts] for hm in halo_masks]
        else:
            # Fast path (no aug): direct slice + constant-zero pad, byte-identical.
            tile_image, tile_masks = self._slice_halo(image, mask_arrays, y0, x0, ts)

        # 4. Intensity aug (image only) + pad to stride (no-op when ts % max_stride==0).
        if self.apply_aug and self.intensity_aug is not None:
            tile_image, _ = apply_intensity_augmentation(
                tile_image,
                torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                **self.intensity_aug,
            )
        tile_image = apply_pad_to_stride(tile_image, max_stride=self.max_stride)

        # 5. Ownership filter: keep only masks whose tile-local centroid lands inside
        #    [0, ts) x [0, ts) AND that have >= a few foreground px. Instances owned by
        #    a neighbor tile (centroid off-tile) are dropped so they do not seed
        #    off-tile center-offset regression.
        tile_centers = _compute_mask_centroids(tile_masks) if tile_masks else []
        owned_masks: List[np.ndarray] = []
        owned_centers: List[Tuple[float, float]] = []
        for m, (cx, cy) in zip(tile_masks, tile_centers):
            if int(m.sum()) < _MIN_OWNED_FG_PX:
                continue
            if 0.0 <= cx < ts and 0.0 <= cy < ts:
                owned_masks.append(m)
                owned_centers.append((cx, cy))

        # 6. Generate GT tensors on tile-local coordinates from the OWNED masks.
        img_hw = tile_image.shape[-2:]
        foreground_mask = generate_foreground_mask(
            owned_masks,
            img_hw=img_hw,
            output_stride=self.seg_head_config.output_stride,
            maxpool=bool(getattr(self.seg_head_config, "target_maxpool", False)),
        )
        center_heatmap = generate_center_heatmap(
            owned_masks,
            img_hw=img_hw,
            output_stride=self.center_head_config.output_stride,
            sigma=self.center_head_config.sigma,
            centers=owned_centers,
        )
        center_offsets, foreground_weight = generate_center_offsets(
            owned_masks,
            img_hw=img_hw,
            output_stride=self.offset_head_config.output_stride,
            centers=owned_centers,
        )

        return {
            "image": tile_image,
            "instances": torch.zeros((1, 1, 1, 2), dtype=torch.float32),
            "video_idx": torch.tensor(video_idx, dtype=torch.int32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "orig_size": torch.Tensor([orig_hw[0], orig_hw[1]]).unsqueeze(0),
            "num_instances": len(owned_masks),
            # Tiles are extracted in the model's input space (sizematcher bypassed),
            # so the effective scale is 1.0 (matches SingleInstanceTiledDataset).
            "eff_scale": torch.tensor(1.0, dtype=torch.float32),
            "foreground_mask": foreground_mask,
            "center_heatmap": center_heatmap,
            "center_offsets": center_offsets,
            "foreground_weight": foreground_weight,
            "labels_idx": labels_idx,
            "tile_origin": torch.tensor(tile_origin, dtype=torch.int32),
        }


class SemanticSegmentationTiledDataset(BaseDataset):
    """Whole-frame semantic (fg/bg) segmentation dataset emitting fixed-size tiles.

    Tiling analogue of :class:`SemanticSegmentationDataset` and a fg-only sibling of
    :class:`BottomUpSegmentationTiledDataset`: each frame is decomposed into
    overlapping square tiles (foreground-aware random draws for training, a
    deterministic grid for validation). A frame is decoded / channel-coerced / scaled
    once (cached in a per-worker LRU together with its decoded per-instance masks) and
    reused across all of its tiles. Each tile is then cut out with a constant-zero pad;
    when geometric augmentation is enabled the tile is taken via a ``sqrt(2)`` halo so a
    rotation has valid context, co-transforming every per-instance mask with the SAME
    affine matrix as the image (nearest-neighbor, re-binarized).

    Unlike the bottom-up center-offset pipeline there is NO instance grouping: the
    single ``foreground_mask`` GT is the union of ALL masks that touch the tile (no
    centroid-ownership filter, no center heatmap, no offsets, no foreground weight).

    Emits one sample per ``(frame, tile-slot)``; ``__len__`` is the total number of
    tile slots. Returned samples match the ``SemanticSegmentationDataset`` key contract
    (plus an ``int32`` ``tile_origin`` of shape ``(2,)``), so the default collate and
    the ``SemanticSegmentationLightningModule`` apply with no changes.

    Attributes:
        seg_head_config: Configuration for the segmentation (foreground) head.
    """

    def __init__(
        self,
        labels: List[sio.Labels],
        seg_head_config: DictConfig,
        max_stride: int,
        user_instances_only: bool = True,
        ensure_rgb: bool = False,
        ensure_grayscale: bool = False,
        intensity_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        geometric_aug: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        scale: float = 1.0,
        apply_aug: bool = False,
        max_hw: Tuple[Optional[int]] = (None, None),
        cache_img: Optional[str] = None,
        cache_img_path: Optional[str] = None,
        use_existing_imgs: bool = False,
        rank: Optional[int] = None,
        parallel_caching: bool = True,
        cache_workers: int = 0,
        use_negative_frames: bool = False,
        tiling: Optional[Union[DictConfig, Any]] = None,
        base_seed: int = 0,
    ) -> None:
        """Initialize class attributes."""
        self.seg_head_config = seg_head_config
        # Segmentation never uses negative frames (degenerate num_nodes/instances).
        super().__init__(
            labels=labels,
            max_stride=max_stride,
            user_instances_only=user_instances_only,
            ensure_rgb=ensure_rgb,
            ensure_grayscale=ensure_grayscale,
            intensity_aug=intensity_aug,
            geometric_aug=geometric_aug,
            scale=scale,
            apply_aug=apply_aug,
            max_hw=max_hw,
            cache_img=cache_img,
            cache_img_path=cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=False,
            tiling=tiling,
            output_stride=seg_head_config.output_stride,
            base_seed=base_seed,
        )

        # Per-(frame, tile-slot) descriptors + contiguous per-frame index blocks.
        self.tile_idx_list = self._get_tile_idx_list(labels)
        self.frame_blocks = self._build_frame_blocks(self.tile_idx_list)

    def _get_lf_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return per-frame samples for frames that have segmentation masks.

        Mirrors ``SemanticSegmentationDataset._get_lf_idx_list``: indexes frames by
        their masks (not keypoint instances) and captures the decoded mask arrays so
        ``__getitem__`` never needs a live ``Labels`` handle. This is what the base
        ``__init__`` stores as ``self.lf_idx_list`` (used for image caching);
        ``_get_tile_idx_list`` explodes it into per-tile descriptors.
        """
        from sleap_nn.inference.segmentation_convert import decode_mask_to_image_res

        lf_idx_list = []
        for labels_idx, label in enumerate(labels):
            for lf_idx, lf in enumerate(label):
                lf_masks = getattr(lf, "masks", None)
                if not lf_masks:
                    continue
                # Scale-aware decode up to the IMAGE-pixel grid (scale-1 GT masks
                # take the zero-copy fast path); see SemanticSegmentationDataset.
                mask_arrays = [decode_mask_to_image_res(m) for m in lf_masks]
                if len(mask_arrays) == 0:
                    continue
                video_idx = label.videos.index(lf.video)
                lf_idx_list.append(
                    {
                        "labels_idx": labels_idx,
                        "lf_idx": lf_idx,
                        "video_idx": video_idx,
                        "frame_idx": lf.frame_idx,
                        "is_negative": False,
                        "instances": None,
                        "masks": mask_arrays,
                    }
                )
        return lf_idx_list

    def _get_tile_idx_list(self, labels: List[sio.Labels]) -> List[Dict]:
        """Return per-(frame, tile-slot) descriptors for the tiled seg dataset.

        Mirrors :meth:`BaseDataset._get_tile_idx_list` but keys off the mask-indexed
        per-frame list (``self.lf_idx_list``, built by :meth:`_get_lf_idx_list`) so the
        decoded ``mask_arrays`` ride along on every descriptor. Grid (val) pins one
        descriptor per :func:`generate_tile_grid` origin (sized-frame ``H, W`` taken
        from the decoded mask shape); foreground (train) emits ``samples_per_frame``
        slots with ``tile_origin=None`` (drawn at runtime). A frame's descriptors form
        a contiguous run (the block the sampler groups on).
        """
        tile_idx_list: List[Dict] = []
        for f in self.lf_idx_list:
            mask_arrays = f["masks"]
            # Masks are at image resolution; the sized (post-scale) frame H, W match
            # `apply_resizer`'s int(dim * scale) truncation used by `_frame_sized_hw`.
            mh, mw = mask_arrays[0].shape[:2]
            if self.scale != 1.0:
                sized_hw = (int(mh * self.scale), int(mw * self.scale))
            else:
                sized_hw = (int(mh), int(mw))

            if self.tile_sampling == "grid":
                origins = generate_tile_grid(
                    sized_hw,
                    tile_size=self.tile_size,
                    overlap=self.overlap,
                    output_stride=self.output_stride,
                    max_stride=self.max_stride,
                    min_overlap_fraction=self.min_overlap_fraction,
                )
            else:
                origins = [None] * self.samples_per_frame

            for sample_k, origin in enumerate(origins):
                tile_idx_list.append(
                    {
                        "labels_idx": f["labels_idx"],
                        "lf_idx": f["lf_idx"],
                        "video_idx": f["video_idx"],
                        "frame_idx": f["frame_idx"],
                        "masks": mask_arrays,
                        "sample_k": sample_k,
                        "tile_origin": origin,
                        "is_grid": self.tile_sampling == "grid",
                        "is_negative": False,
                    }
                )
        return tile_idx_list

    def __len__(self) -> int:
        """Return the number of tile samples (frames x tiles-per-frame)."""
        return len(self.tile_idx_list)

    def _read_image(self, d: Dict) -> np.ndarray:
        """Read a frame's raw HWC image (cache/disk/labels), restoring 2D -> 3D."""
        labels_idx = d["labels_idx"]
        lf_idx = d["lf_idx"]
        if self.cache_img is not None:
            if self.cache_img == "disk":
                img = np.array(
                    Image.open(
                        f"{self.cache_img_path}/sample_{labels_idx}_{lf_idx}.jpg"
                    )
                )
            elif self.cache_img == "memory":
                img = self.cache[(labels_idx, lf_idx)].copy()
        else:
            lf = self.labels_list[labels_idx][lf_idx]
            img = self._read_video_frame(lf.video, lf.frame_idx)
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        return img

    def _load_sized_frame(
        self, d: Dict
    ) -> Tuple[torch.Tensor, List[np.ndarray], tuple]:
        """Decode a frame once: channel-coerce + scale the image, size-match masks.

        Returns ``(image, mask_arrays, orig_hw)`` where ``image`` is a sized
        ``(1, C, H, W)`` tensor, ``mask_arrays`` are bool arrays at the sized image
        resolution, and ``orig_hw`` is the raw full-frame ``(H, W)`` before scaling.
        """
        img = self._read_image(d)  # HWC
        orig_hw = (int(img.shape[0]), int(img.shape[1]))

        image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        image = np.expand_dims(image, axis=0)  # (1, C, H, W)
        image = torch.from_numpy(image.copy())

        if self.ensure_rgb:
            image = convert_to_rgb(image)
        elif self.ensure_grayscale:
            image = convert_to_grayscale(image)

        dummy = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        image, _ = apply_resizer(image, dummy, scale=self.scale)

        mask_arrays = [np.asarray(m, dtype=bool) for m in d["masks"]]
        sized_hw = (image.shape[-2], image.shape[-1])
        if (sized_hw != orig_hw) and len(mask_arrays) > 0:
            # Resize masks to the sized image resolution with antialiased bilinear,
            # matching the image's ``apply_resizer`` / ``tvf.resize`` above
            # (standardized across every seg mask-geometry resize).
            target_h, target_w = sized_hw
            resized = []
            for m in mask_arrays:
                m_tensor = (
                    torch.from_numpy(m.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                )
                m_resized = F.interpolate(
                    m_tensor,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                resized.append(m_resized.squeeze().numpy() > 0.5)
            mask_arrays = resized

        return image, mask_arrays, orig_hw

    def _slice_halo(
        self,
        image: torch.Tensor,
        mask_arrays: List[np.ndarray],
        hy0: int,
        hx0: int,
        side: int,
    ) -> Tuple[torch.Tensor, List[np.ndarray]]:
        """Slice a ``side x side`` window (top-left ``hy0, hx0``) with constant-zero pad.

        Slices both the image and every per-instance mask at the SAME offsets so they
        stay pixel-aligned. Out-of-bounds regions are zero.
        """
        _, C, H, W = image.shape
        ys, xs = max(0, hy0), max(0, hx0)
        ye, xe = min(H, hy0 + side), min(W, hx0 + side)
        win_img = image.new_zeros((1, C, side, side))
        win_masks = [np.zeros((side, side), dtype=bool) for _ in mask_arrays]
        if ye > ys and xe > xs:
            win_img[:, :, ys - hy0 : ye - hy0, xs - hx0 : xe - hx0] = image[
                :, :, ys:ye, xs:xe
            ]
            for k, m in enumerate(mask_arrays):
                win_masks[k][ys - hy0 : ye - hy0, xs - hx0 : xe - hx0] = m[ys:ye, xs:xe]
        return win_img, win_masks

    def __getitem__(self, index) -> Dict:
        """Return dict with image + foreground GT for one tile of one frame."""
        d = self.tile_idx_list[index]
        labels_idx = d["labels_idx"]
        video_idx = d["video_idx"]
        frame_idx = d["frame_idx"]
        epoch = int(self._epoch)
        ts = self.tile_size

        # 1. Decode the full frame once per (labels_idx, lf_idx), via per-worker LRU.
        cached = self._frame_lru().get((labels_idx, d["lf_idx"]))
        if cached is None:
            cached = self._load_sized_frame(d)
            self._frame_lru().put((labels_idx, d["lf_idx"]), cached)
        image, mask_arrays, orig_hw = cached
        sized_hw = (image.shape[-2], image.shape[-1])

        # 2. Resolve the tile origin: pinned for grid/val, drawn for train. The
        #    foreground-aware draw is seeded from instance centroids (placement only;
        #    semantic GT does not use them), so tiles still land on foreground.
        if d["is_grid"]:
            tile_origin = tuple(int(v) for v in d["tile_origin"])
            aug_seed = None
        else:
            rng = np.random.default_rng(
                tile_sample_seed(
                    self.base_seed, epoch, video_idx, frame_idx, d["sample_k"]
                )
            )
            cents = _compute_mask_centroids(mask_arrays)  # list of (x, y)
            centers = (
                torch.tensor(cents, dtype=torch.float32).reshape(-1, 2)
                if len(cents) > 0
                else torch.zeros((0, 2), dtype=torch.float32)
            )
            tile_origin = draw_tile_origin(
                centers,
                sized_hw,
                ts,
                d["sample_k"],
                self.samples_per_frame,
                self.tile_fg_fraction,
                self.center_jitter,
                rng,
            )
            aug_seed = tile_sample_seed(
                self.base_seed, epoch, video_idx, frame_idx, d["sample_k"], salt=1
            )

        y0, x0 = tile_origin
        apply_geo = self.apply_aug and self.geometric_aug is not None

        # 3. Cut the tile out of the frame (image + co-transformed masks). Under
        #    geometric aug, take a sqrt(2) halo centered on the tile center so the
        #    rotation has valid context, augment image + masks with the SAME matrix
        #    (nearest-neighbor, re-binarized), then trim the center tile back out.
        if apply_geo:
            halo = int(math.ceil(ts * math.sqrt(2)))
            hy0 = y0 - (halo - ts) // 2
            hx0 = x0 - (halo - ts) // 2
            halo_img, halo_masks = self._slice_halo(image, mask_arrays, hy0, hx0, halo)

            if len(halo_masks) > 0:
                halo_masks_t = torch.from_numpy(
                    np.stack([hm.astype(np.float32) for hm in halo_masks])
                ).unsqueeze(
                    0
                )  # (1, K, halo, halo)
                # The skia geometric backend samples its transform from the GLOBAL
                # numpy RNG (and torch); seed both so the halo path is reproducible.
                np.random.seed(aug_seed & 0xFFFFFFFF)
                torch.manual_seed(aug_seed)
                halo_img, _, halo_masks_t = apply_geometric_augmentation(
                    halo_img,
                    torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                    masks=halo_masks_t,
                    **dict(self.geometric_aug),
                )
                halo_masks = [
                    halo_masks_t[0, k].numpy() > 0.5
                    for k in range(halo_masks_t.shape[1])
                ]

            # Trim the augmented halo back to `ts`, centered on the halo center:
            # crop_and_resize for the image (codebase convention), an equivalent
            # integer center-slice for the (axis-aligned) mask arrays.
            c = halo / 2.0
            bbox = make_centered_bboxes(
                torch.tensor([[c, c]], dtype=torch.float32), ts, ts
            )
            tile_image = crop_and_resize(halo_img, boxes=bbox, size=(ts, ts))
            off = (halo - ts) // 2
            tile_masks = [hm[off : off + ts, off : off + ts] for hm in halo_masks]
        else:
            # Fast path (no aug): direct slice + constant-zero pad, byte-identical.
            tile_image, tile_masks = self._slice_halo(image, mask_arrays, y0, x0, ts)

        # 4. Intensity aug (image only) + pad to stride (no-op when ts % max_stride==0).
        if self.apply_aug and self.intensity_aug is not None:
            tile_image, _ = apply_intensity_augmentation(
                tile_image,
                torch.zeros((1, 1, 1, 2), dtype=torch.float32),
                **self.intensity_aug,
            )
        tile_image = apply_pad_to_stride(tile_image, max_stride=self.max_stride)

        # 5. Foreground GT: union of ALL masks touching the tile (NO ownership filter,
        #    NO center/offset heads). Empty (fully-zero) tile masks contribute nothing.
        img_hw = tile_image.shape[-2:]
        foreground_mask = generate_foreground_mask(
            tile_masks,
            img_hw=img_hw,
            output_stride=self.seg_head_config.output_stride,
            maxpool=bool(getattr(self.seg_head_config, "target_maxpool", False)),
        )
        # Count of masks with any foreground in this tile (logging/eval convenience).
        num_masks_in_tile = sum(1 for m in tile_masks if int(m.sum()) > 0)

        return {
            "image": tile_image,
            "instances": torch.zeros((1, 1, 1, 2), dtype=torch.float32),
            "video_idx": torch.tensor(video_idx, dtype=torch.int32),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
            "orig_size": torch.Tensor([orig_hw[0], orig_hw[1]]).unsqueeze(0),
            "num_instances": num_masks_in_tile,
            # Tiles are extracted in the model's input space (sizematcher bypassed),
            # so the effective scale is 1.0 (matches SingleInstanceTiledDataset).
            "eff_scale": torch.tensor(1.0, dtype=torch.float32),
            "foreground_mask": foreground_mask,
            "labels_idx": labels_idx,
            "tile_origin": torch.tensor(tile_origin, dtype=torch.int32),
        }


def _validate_existing_disk_cache_complete(
    dataset: "BaseDataset", cache_path: Path, split_name: str
):
    """Validate that a reused disk cache actually has every frame it needs.

    `get_train_val_datasets(..., use_existing_imgs=True)` skips re-caching
    and trusts the on-disk `.jpg` files are already there. If a prior
    caching run partially failed (see `_raise_cache_fill_error`) or the
    directory is simply stale/wrong, that gap would otherwise only surface
    as a `FileNotFoundError` deep in a later `DataLoader` batch.

    Args:
        dataset: The constructed dataset whose `lf_idx_list` defines exactly
            which `sample_{labels_idx}_{lf_idx}.jpg` files are required.
        cache_path: Directory expected to contain the cached `.jpg` files.
        split_name: Either "train" or "val", used only for the error message.

    Raises:
        RuntimeError: If any required cached image is missing.
    """
    missing = [
        (labels_idx, lf_idx)
        for sample in dataset.lf_idx_list
        for labels_idx, lf_idx in [(sample["labels_idx"], sample["lf_idx"])]
        if not (cache_path / f"sample_{labels_idx}_{lf_idx}.jpg").exists()
    ]
    if missing:
        shown = ", ".join(f"({li}, {lf})" for li, lf in missing[:10])
        more = f", ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise RuntimeError(
            f"use_existing_imgs=True but the {split_name} disk cache at "
            f"{cache_path} is missing {len(missing)}/{len(dataset.lf_idx_list)} "
            f"required images (labels_idx, lf_idx): {shown}{more}. The cache is "
            "incomplete or stale. Set use_existing_imgs=False to regenerate it, "
            "or check that cache_img_path points at the right directory."
        )


# Valid values for ``CentroidConfMapsConfig.centroid_source`` and the resolved
# dataset-wide centroid mode.
CENTROID_SOURCE_USER = "user"
CENTROID_SOURCE_COMPUTED = "computed"


def labels_have_user_centroids(labels: List[sio.Labels]) -> bool:
    """Return True if any labeled frame carries a usable ``UserCentroid``.

    Mirrors the per-frame extraction used to build the centroid sample list
    (``BaseDataset._extract_user_centroid_xy``): predicted centroids and NaN
    coordinates do not count, and an installed sleap-io without first-class
    centroids yields False.
    """
    for label in labels:
        for lf in label:
            if BaseDataset._extract_user_centroid_xy(lf):
                return True
    return False


def resolve_centroid_source(
    centroid_source: Optional[str], train_labels: List[sio.Labels]
) -> bool:
    """Resolve the centroid target source to one dataset-wide mode.

    Returns ``True`` to train on user-annotated centroids, ``False`` to compute
    centroids from instance keypoints (the anchor node, else the mean of
    visible nodes). The centroid model must use ONE source for the whole
    dataset; mixing the two trains the head against two different definitions of
    "centroid".

    ``centroid_source`` (from ``CentroidConfMapsConfig``) selects the mode
    explicitly — ``"user"`` or ``"computed"`` (``"anchor"`` is accepted as an
    alias for ``"computed"``). When it is ``None`` the mode is INFERRED from the
    training labels and a loud warning is emitted, because a silently-chosen
    target is a subtle training footgun.

    Raises:
        ValueError: if ``centroid_source`` is a non-empty unrecognized string.
    """
    if centroid_source is not None:
        source = str(centroid_source).strip().lower()
        if source == CENTROID_SOURCE_USER:
            logger.info(
                "Centroid target source: user-annotated centroids "
                "(centroid_source='user')."
            )
            return True
        if source in (CENTROID_SOURCE_COMPUTED, "anchor"):
            logger.info(
                "Centroid target source: computed from instance keypoints "
                "(centroid_source='computed')."
            )
            return False
        raise ValueError(
            f"Invalid centroid_source={centroid_source!r}. Expected 'user', "
            f"'computed', or None (infer from the training labels)."
        )

    has_user = labels_have_user_centroids(train_labels)
    chosen = (
        "user-annotated centroids (UserCentroid)"
        if has_user
        else "computed centroids (anchor node / mean of visible nodes)"
    )
    bar = "=" * 76
    logger.warning(
        "\n%s\n"
        "centroid_source is NOT set: INFERRING the centroid target from the "
        "training labels.\n"
        "  -> Training on %s for ALL frames.\n"
        "Set model_config.head_configs.centroid.confmaps.centroid_source to "
        "'user' or\n'computed' to make this explicit and silence this warning.\n"
        "%s",
        bar,
        chosen,
        bar,
    )
    return has_user


def _get_warp_centered_instance_datasets(
    train_labels: List[sio.Labels],
    val_labels: List[sio.Labels],
    config: DictConfig,
    backbone_type: str,
    node_weight_kwargs: Dict[str, Any],
    teacher_crop_size=None,
    train_no_swap: Optional[List[bool]] = None,
    val_no_swap: Optional[List[bool]] = None,
    train_vis_ignore: Optional[List[bool]] = None,
    val_vis_ignore: Optional[List[bool]] = None,
):
    """Train/val datasets of ``preprocessing.crop_pipeline="warp"`` (centered instance).

    ``teacher_crop_size`` (distillation's dual-resolution crop) goes to the
    training dataset only. ``train_no_swap`` / ``val_no_swap``: per labels file,
    whether it is exempt from the view-factored left/right swap
    (:func:`resolve_chirality_no_swap`).

    Raises:
        ValueError: If the config cannot use the warp pipeline (it needs
            ``crop_mode="bbox"``, a resolved ``crop_size`` and ``scale=1.0``).
    """
    from sleap_nn.architectures.prompt_adapter import PromptAugConfig, PromptSpec
    from sleap_nn.data.oriented_crop import OrientedCropSpec
    from sleap_nn.data.topdown_warp import InstanceFilter, WarpCenteredInstanceDataset

    pre = config.data_config.preprocessing
    part_names = OmegaConf.select(
        config,
        "model_config.head_configs.centered_instance.confmaps.part_names",
        default=None,
    )
    prompt_spec = PromptSpec.from_preprocessing(
        pre, part_names=list(part_names) if part_names is not None else None
    )
    oriented_crop = OrientedCropSpec.from_config(config)
    prompt_aug = (
        PromptAugConfig(
            dropout_p=float(pre.get("prompt_dropout_p", 0.30)),
            kpt_drop_p=float(pre.get("prompt_kpt_drop_p", 0.10)),
            jitter_sigma=float(pre.get("prompt_jitter_sigma", 0.06)),
            jitter_tail_sigma=float(pre.get("prompt_jitter_tail_sigma", 0.14)),
            jitter_tail_p=float(pre.get("prompt_jitter_tail_p", 0.25)),
            single_corrupt_p=float(pre.get("prompt_single_corrupt_p", 0.15)),
            neighbor_dropout_p=float(pre.get("prompt_neighbor_dropout_p", 0.50)),
            max_neighbors=int(pre.get("prompt_max_neighbors", 8)),
        )
        if prompt_spec is not None
        else None
    )
    bbox_crop = BBoxCropSpec.from_config(config)
    if bbox_crop is None:
        raise ValueError("crop_pipeline='warp' needs preprocessing.crop_mode='bbox'.")
    if pre.crop_size is None:
        raise ValueError("crop_pipeline='warp' needs preprocessing.crop_size.")
    if float(pre.scale) != 1.0:
        raise ValueError("crop_pipeline='warp' cuts crops at crop_size; set scale=1.0.")
    aug = config.data_config.augmentation_config
    geometric = aug.geometric if aug is not None else None
    intensity = aug.intensity if aug is not None else None
    stage2 = aug.get("stage2") if aug is not None else None
    stage2_aug = None
    if stage2 is not None:
        # Stage 2 = stage 1 with the overrides merged over it.
        def _merge(base, override):
            if base is None and override is None:
                return None
            out = OmegaConf.to_container(base, resolve=True) if base is not None else {}
            out.update(dict(override or {}))
            return out

        stage2_aug = (
            _merge(geometric, stage2.get("geometric")),
            _merge(intensity, stage2.get("intensity")),
        )
    common = dict(
        crop_size=pre.crop_size,
        confmap_head_config=config.model_config.head_configs.centered_instance.confmaps,
        max_stride=config.model_config.backbone_config[f"{backbone_type}"][
            "max_stride"
        ],
        bbox_crop=bbox_crop,
        gpu_confmaps=bool(pre.get("gpu_confmaps", False)),
        bbox_categories=pre.get("crop_bbox_categories"),
        crop_bbox_source=pre.get("crop_bbox_source", "gt") or "gt",
        crop_bbox_detector=pre.get("crop_bbox_detector"),
        crop_bbox_min_score=float(pre.get("crop_bbox_min_score", 0.0) or 0.0),
        crop_bbox_fallback=pre.get("crop_bbox_fallback", "gt") or "gt",
        crop_bbox_jitter=float(pre.get("crop_bbox_jitter", 0.0) or 0.0),
        crop_bbox_jitter_tail=float(pre.get("crop_bbox_jitter_tail", 0.0) or 0.0),
        crop_bbox_jitter_tail_p=float(pre.get("crop_bbox_jitter_tail_p", 0.0) or 0.0),
        crop_bbox_jitter_min_cover=float(
            pre.get("crop_bbox_jitter_min_cover", 0.0) or 0.0
        ),
        ensure_rgb=pre.ensure_rgb,
        ensure_grayscale=pre.ensure_grayscale,
        user_instances_only=config.data_config.user_instances_only,
        prompt_spec=prompt_spec,
        prompt_aug=prompt_aug,
        oriented_crop=oriented_crop,
        emit_probpose=bool(
            OmegaConf.select(
                config,
                "model_config.head_configs.centered_instance.confmaps.probpose_head",
                default=False,
            )
        ),
        crop_truncate_p=_opt(pre, "crop_truncate_p", 0.0),
        crop_truncate_scale_min=_opt(pre, "crop_truncate_scale_min", 0.55),
        crop_truncate_scale_max=_opt(pre, "crop_truncate_scale_max", 0.85),
        crop_truncate_shift=_opt(pre, "crop_truncate_shift", 0.25),
        supervise_occluded_exclude_nodes=OmegaConf.select(
            config, "data_config.supervise_occluded_exclude_nodes", default=None
        ),
        **node_weight_kwargs,
    )
    train_dataset = WarpCenteredInstanceDataset(
        labels=train_labels,
        geometric_aug=geometric,
        intensity_aug=intensity,
        stage2_aug=stage2_aug,
        apply_aug=config.data_config.use_augmentations_train,
        instance_filter=InstanceFilter.from_config(
            OmegaConf.select(config, "data_config.instance_filter", default=None)
        ),
        base_seed=OmegaConf.select(config, "trainer_config.seed", default=0) or 0,
        teacher_crop_size=teacher_crop_size,
        chirality_no_swap=train_no_swap,
        probpose_vis_ignore=train_vis_ignore,
        **common,
    )
    val_dataset = WarpCenteredInstanceDataset(
        labels=val_labels,
        apply_aug=False,
        chirality_no_swap=val_no_swap,
        probpose_vis_ignore=val_vis_ignore,
        **common,
    )
    key = OmegaConf.select(
        config, "trainer_config.balanced_sampler.frame_weight_key", default=None
    )
    if key is not None:
        train_dataset.frame_weights = train_dataset.frame_metadata_weights(
            train_labels, str(key)
        )
    return train_dataset, val_dataset


def detr_multi_scale_sizes(config: DictConfig) -> Optional[List[Tuple[int, int]]]:
    """The per-batch multi-scale sizes of a ``bbox_detr`` training config, if on.

    On when training augmentation is on and ``augmentation_config.detr.multi_scale``
    is set: ``max_height x max_width`` +/- ``multi_scale_steps`` multiples of the
    backbone's ``max_stride`` (:func:`~sleap_nn.data.detr_augmentation.
    multi_scale_sizes`), without the sizes whose token map has fewer tokens than
    ``num_queries`` (the two-stage proposals pick ``num_queries`` tokens; a small
    input with many queries would fail at that step). ``None`` otherwise.
    """
    detr_aug = OmegaConf.select(
        config, "data_config.augmentation_config.detr", default=None
    )
    if (
        detr_aug is None
        or not detr_aug.multi_scale
        or not config.data_config.use_augmentations_train
    ):
        return None
    preprocessing = config.data_config.preprocessing
    backbone_type = get_backbone_type_from_cfg(config)
    block = int(config.model_config.backbone_config[backbone_type].max_stride)
    sizes = multi_scale_sizes(
        (int(preprocessing.max_height), int(preprocessing.max_width)),
        block,
        int(detr_aug.multi_scale_steps),
    )
    detr = OmegaConf.select(config, "model_config.head_configs.bbox_detr.detr")
    if detr is None:
        return sizes
    stride, queries = int(detr.output_stride), int(detr.num_queries)
    kept = [(h, w) for h, w in sizes if (h // stride) * (w // stride) >= queries]
    if len(kept) < len(sizes):
        logger.info(
            f"bbox_detr multi-scale: dropped {len(sizes) - len(kept)} sizes with "
            f"fewer than num_queries={queries} tokens; training sizes "
            f"{kept[0] if kept else None}..{kept[-1] if kept else None}."
        )
    return kept or sizes


def _val_negative_frames(config: DictConfig) -> bool:
    """``data_config.val_negative_frames`` (experimental; ``bbox_*`` models only)."""
    on = bool(
        OmegaConf.select(config, "data_config.val_negative_frames", default=False)
    )
    if on and get_model_type_from_cfg(config=config) not in BBOX_MODEL_TYPES:
        raise ValueError(
            "data_config.val_negative_frames is supported for the bbox_* models only."
        )
    return on


def _check_ignore_box_config(config: DictConfig) -> None:
    """``data_config.ignore_box_category`` (experimental): ``bbox_detr`` only."""
    from sleap_nn.config.model_config import DEFAULT_BBOX_CATEGORY

    name = OmegaConf.select(config, "data_config.ignore_box_category", default=None)
    if name is None:
        return
    if get_model_type_from_cfg(config=config) != "bbox_detr":
        raise ValueError(
            "data_config.ignore_box_category is supported for bbox_detr models only."
        )
    if name == DEFAULT_BBOX_CATEGORY:
        raise ValueError(
            f"data_config.ignore_box_category cannot be {DEFAULT_BBOX_CATEGORY!r}, "
            "the name boxes without a category get."
        )


def _check_ignore_box_category(
    name: Optional[str], target_encoder: Any, categories: List[str]
) -> Optional[str]:
    """``data_config.ignore_box_category`` (experimental), checked; ``None`` if off."""
    if name is None:
        return None
    from sleap_nn.data.bboxes import SetTargetEncoder

    if not isinstance(target_encoder, SetTargetEncoder):
        raise ValueError(
            "data_config.ignore_box_category is supported for bbox_detr models only."
        )
    if name in categories:
        raise ValueError(
            f"data_config.ignore_box_category {name!r} is one of the detector's "
            f"categories {categories}; ignore boxes cannot also be objects."
        )
    return str(name)


def detr_dataset_kwargs(config: DictConfig) -> Tuple[Dict, Dict]:
    """``(train, val)`` extra kwargs of :class:`DetrBBoxDataset` from a config.

    Training frames are made at the largest multi-scale size (the batch is resized
    per step, as RF-DETR does) or at ``max_height x max_width``; validation frames
    at ``max_height x max_width``.
    """
    preprocessing = config.data_config.preprocessing
    resize_mode = OmegaConf.select(
        config, "data_config.preprocessing.resize_mode", default="letterbox"
    )
    if preprocessing.max_height is None or preprocessing.max_width is None:
        raise ValueError(
            "bbox_detr training needs data_config.preprocessing.max_height and "
            "max_width (the model input size)."
        )
    base_hw = (int(preprocessing.max_height), int(preprocessing.max_width))
    sizes = detr_multi_scale_sizes(config)
    detr_aug = OmegaConf.select(
        config, "data_config.augmentation_config.detr", default=None
    )
    ignore = OmegaConf.select(config, "data_config.ignore_box_category", default=None)
    train = dict(
        resize_mode=resize_mode,
        train_hw=sizes[-1] if sizes else base_hw,
        detr_aug=detr_aug,
        ignore_box_category=ignore,
    )
    val = dict(resize_mode=resize_mode, train_hw=base_hw, ignore_box_category=ignore)
    keypoints = detr_keypoints_config(
        OmegaConf.select(config, "model_config.head_configs.bbox_detr.detr")
    )
    if keypoints is not None:  # Experimental keypoint branch.
        names = keypoints.part_names
        if not names:
            raise ValueError(
                "model_config.head_configs.bbox_detr.detr.keypoints.part_names is "
                "unset; training setup fills it in from the labels' skeleton."
            )
        val["keypoints"] = dict(
            split="validation",
            part_names=list(names),
            node_loss_mask=bool(
                OmegaConf.select(config, "data_config.node_loss_mask", default=True)
            ),
            supervise_occluded=bool(
                OmegaConf.select(config, "data_config.supervise_occluded", default=True)
            ),
        )
        # The training set must have a box with a pose, or keypoints train nothing.
        train["keypoints"] = dict(
            val["keypoints"], split="training", require_poses=True
        )
    return train, val


#: ``augmentation_config.detr`` keys that ``bbox_centernet`` / ``bbox_ssd`` apply.
ZOOM_OUT_KEYS = ("zoom_out_p", "zoom_out_min", "zoom_out_max", "zoom_out_canvas")


def box_zoom_out_aug(config: DictConfig) -> Optional[DictConfig]:
    """The zoom-out settings of a ``bbox_centernet`` / ``bbox_ssd`` training config.

    These detectors apply only the ``zoom_out_*`` keys of
    ``augmentation_config.detr`` (the rest of that section is ``bbox_detr``'s own
    training geometry); a warning lists the other keys set away from their
    defaults. ``None`` when the section is unset or training augmentation is off.
    """
    aug = OmegaConf.select(config, "data_config.augmentation_config.detr", default=None)
    if aug is None or not config.data_config.use_augmentations_train:
        return None
    from sleap_nn.config.data_config import DetrAugmentationConfig

    def plain(cfg):
        cfg = OmegaConf.to_container(cfg) if OmegaConf.is_config(cfg) else dict(cfg)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}

    given = plain(aug)
    defaults = plain(OmegaConf.structured(DetrAugmentationConfig))
    ignored = [
        k
        for k, v in given.items()
        if k not in ZOOM_OUT_KEYS and k in defaults and v != defaults[k]
    ]
    if ignored:
        logger.warning(
            "augmentation_config.detr: bbox_centernet and bbox_ssd apply only its "
            f"{list(ZOOM_OUT_KEYS)}; ignored: {ignored}."
        )
    if float(given.get("zoom_out_p", 0.0) or 0.0) > 0:
        logger.info(
            f"Zoom-out on for training frames: p={given.get('zoom_out_p')}, factor "
            f"{given.get('zoom_out_min', 0.4)}..{given.get('zoom_out_max', 1.0)}, "
            f"canvas {given.get('zoom_out_canvas', 'zero')} "
            "(augmentation_config.detr.zoom_out_*)."
        )
    return aug


def get_train_val_datasets(
    train_labels: List[sio.Labels],
    val_labels: List[sio.Labels],
    config: DictConfig,
    rank: Optional[int] = None,
    teacher_crop_size=None,
):
    """Return the train and val datasets.

    Args:
        train_labels: List of train labels.
        val_labels: List of val labels.
        config: Sleap-nn config.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        teacher_crop_size: Distillation's dual-resolution crop
            (``trainer_config.distillation.teacher_crop_size``): the training
            dataset also returns each window at this size as ``teacher_image``.
            Warp ``centered_instance`` only. *Default*: ``None``.

    Returns:
        A tuple (train_dataset, val_dataset).
    """
    # Experimental decoded coordinate loss: the data loader reads the labelled
    # channels' head settings, not the latent-point head (no-op otherwise).
    from sleap_nn.training.coordinate_losses import dataset_config

    config = dataset_config(config)
    cache_imgs = (
        config.data_config.data_pipeline_fw.split("_")[-1]
        if "cache_img" in config.data_config.data_pipeline_fw
        else None
    )
    base_cache_img_path = config.data_config.cache_img_path
    train_cache_img_path, val_cache_img_path = None, None

    if cache_imgs == "disk":
        train_cache_img_path = Path(base_cache_img_path) / "train_imgs"
        val_cache_img_path = Path(base_cache_img_path) / "val_imgs"
    use_existing_imgs = config.data_config.use_existing_imgs

    # Parallel caching configuration
    parallel_caching = getattr(config.data_config, "parallel_caching", True)
    cache_workers = getattr(config.data_config, "cache_workers", 0)

    use_negative_frames = getattr(config.data_config, "use_negative_frames", False)
    val_negative_frames = _val_negative_frames(config)
    _check_ignore_box_config(config)
    # Per-node loss weights (`sleap_nn.data.node_weights`), used by the
    # single-instance, centered-instance and bottom-up confmap datasets.
    node_weight_kwargs = dict(
        node_loss_mask=getattr(config.data_config, "node_loss_mask", True),
        unlabeled_points=getattr(config.data_config, "unlabeled_points", "absent"),
        supervise_occluded=getattr(config.data_config, "supervise_occluded", True),
    )

    model_type = get_model_type_from_cfg(config=config)
    backbone_type = get_backbone_type_from_cfg(config=config)
    # Experimental: one input scale per labels file (frame models only).
    file_scales = OmegaConf.select(
        config, "data_config.preprocessing.file_scales", default=None
    )
    if file_scales:
        file_scales = dict(file_scales)
        tiling = OmegaConf.select(
            config, "data_config.preprocessing.tiling", default=None
        )
        if model_type not in ("bottomup", "centroid", "single_instance") or (
            tiling is not None and tiling.enabled
        ):
            raise ValueError(
                "preprocessing.file_scales is supported for the bottomup, centroid "
                f"and single_instance model types (without tiling), not {model_type!r}."
            )
        check_file_scales(file_scales, train_labels, val_labels)
    if (
        OmegaConf.select(
            config, "data_config.preprocessing.crop_pipeline", default="legacy"
        )
        == "warp"
        and model_type != "centered_instance"
    ):
        raise ValueError(
            "preprocessing.crop_pipeline='warp' is implemented for the "
            f"centered_instance model type only, not {model_type!r}."
        )
    if teacher_crop_size is not None and (
        model_type != "centered_instance"
        or OmegaConf.select(
            config, "data_config.preprocessing.crop_pipeline", default="legacy"
        )
        != "warp"
    ):
        raise ValueError(
            "trainer_config.distillation.teacher_crop_size needs a centered_instance "
            "model with preprocessing.crop_pipeline='warp' (the crop path that cuts "
            "the teacher's crop); use teacher_input_scale otherwise."
        )
    _check_train_node_mask(model_type, train_labels, config, node_weight_kwargs)
    no_swap_files = OmegaConf.select(
        config, "data_config.preprocessing.chirality_no_swap_files", default=None
    )
    train_no_swap = val_no_swap = None
    if no_swap_files:
        no_swap_files = list(no_swap_files)
        _check_chirality_no_swap_config(config, model_type)
        check_chirality_no_swap_files(no_swap_files, train_labels, val_labels)
        train_no_swap = resolve_chirality_no_swap(train_labels, no_swap_files)
        val_no_swap = resolve_chirality_no_swap(val_labels, no_swap_files)
    vis_ignore_files = OmegaConf.select(
        config, "data_config.preprocessing.probpose_vis_ignore_files", default=None
    )
    _check_warp_only_options(config, model_type)
    train_vis_ignore = val_vis_ignore = None
    if vis_ignore_files:
        vis_ignore_files = list(vis_ignore_files)
        check_probpose_vis_ignore_files(vis_ignore_files, train_labels, val_labels)
        train_vis_ignore = resolve_probpose_vis_ignore(train_labels, vis_ignore_files)
        val_vis_ignore = resolve_probpose_vis_ignore(val_labels, vis_ignore_files)
    if model_type in (
        "single_instance",
        "centered_instance",
        "bottomup",
    ) and node_weight_kwargs.get("node_loss_mask", True):
        warn_nodes_never_located(train_labels)

    if model_type == "centered_volume":
        # Multi-camera samples (instance groups on frame groups), built by the volume
        # trainer; without this the final `else` would quietly build single-instance
        # datasets from the session's 2D frames.
        raise ValueError(
            "`centered_volume` datasets are built by "
            "sleap_nn.training.volume.VolumeModelTrainer (sleap-nn train does this), "
            "not by get_train_val_datasets."
        )

    # Gate the lossy disk cache for the embedding (appearance / re-ID) model (SPEC §5.1):
    # `torch_dataset_cache_img_disk` writes source frames as JPEG, which silently
    # degrades an appearance model. The disk cache has no lossless format, so refuse it
    # for embedding and require the in-memory cache (or an uncached fw) instead.
    if model_type == "embedding" and cache_imgs == "disk":
        raise ValueError(
            "data_pipeline_fw='torch_dataset_cache_img_disk' is not supported for the "
            "`embedding` model type: the disk cache stores frames as JPEG, which "
            "silently degrades an appearance / re-ID model. Use "
            "data_pipeline_fw='torch_dataset_cache_img_memory' (lossless, recommended) "
            "or 'torch_dataset' (uncached)."
        )

    if use_negative_frames and model_type in (
        "centered_instance",
        "multi_class_topdown",
        "centered_instance_segmentation",
        "embedding",
    ):
        logger.warning(
            f"use_negative_frames is enabled but model_type='{model_type}' "
            f"operates at instance-crop level and does not support frame-level "
            f"negatives. Negative frames will be disabled."
        )
        use_negative_frames = False

    if cache_imgs == "disk" and use_existing_imgs:
        if not (
            train_cache_img_path.exists()
            and train_cache_img_path.is_dir()
            and any(train_cache_img_path.glob("*.jpg"))
        ):
            message = f"There are no images in the path: {train_cache_img_path}"
            logger.error(message)
            raise Exception(message)

        if not (
            val_cache_img_path.exists()
            and val_cache_img_path.is_dir()
            and any(val_cache_img_path.glob("*.jpg"))
        ):
            message = f"There are no images in the path: {val_cache_img_path}"
            logger.error(message)
            raise Exception(message)

    if model_type == "bottomup":
        train_dataset = BottomUpDataset(
            **node_weight_kwargs,
            labels=train_labels,
            confmap_head_config=config.model_config.head_configs.bottomup.confmaps,
            pafs_head_config=config.model_config.head_configs.bottomup.pafs,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
            file_scales=file_scales,
        )
        val_dataset = BottomUpDataset(
            **node_weight_kwargs,
            labels=val_labels,
            confmap_head_config=config.model_config.head_configs.bottomup.confmaps,
            pafs_head_config=config.model_config.head_configs.bottomup.pafs,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
            file_scales=file_scales,
        )

    elif model_type == "multi_class_bottomup":
        train_dataset = BottomUpMultiClassDataset(
            labels=train_labels,
            confmap_head_config=config.model_config.head_configs.multi_class_bottomup.confmaps,
            class_maps_head_config=config.model_config.head_configs.multi_class_bottomup.class_maps,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        val_dataset = BottomUpMultiClassDataset(
            labels=val_labels,
            confmap_head_config=config.model_config.head_configs.multi_class_bottomup.confmaps,
            class_maps_head_config=config.model_config.head_configs.multi_class_bottomup.class_maps,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )

    elif (
        model_type == "centered_instance"
        and OmegaConf.select(
            config, "data_config.preprocessing.crop_pipeline", default="legacy"
        )
        == "warp"
    ):
        train_dataset, val_dataset = _get_warp_centered_instance_datasets(
            train_labels,
            val_labels,
            config,
            backbone_type,
            node_weight_kwargs,
            teacher_crop_size=teacher_crop_size,
            train_no_swap=train_no_swap,
            val_no_swap=val_no_swap,
            train_vis_ignore=train_vis_ignore,
            val_vis_ignore=val_vis_ignore,
        )

    elif model_type == "centered_instance":
        bbox_crop = BBoxCropSpec.from_config(config)
        nodes = config.model_config.head_configs.centered_instance.confmaps.part_names
        anchor_part = (
            config.model_config.head_configs.centered_instance.confmaps.anchor_part
        )
        anchor_ind = nodes.index(anchor_part) if anchor_part is not None else None
        train_dataset = CenteredInstanceDataset(
            **node_weight_kwargs,
            labels=train_labels,
            confmap_head_config=config.model_config.head_configs.centered_instance.confmaps,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            crop_size=config.data_config.preprocessing.crop_size,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            bbox_crop=bbox_crop,
            chirality_no_swap=train_no_swap,
        )
        val_dataset = CenteredInstanceDataset(
            **node_weight_kwargs,
            labels=val_labels,
            confmap_head_config=config.model_config.head_configs.centered_instance.confmaps,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            crop_size=config.data_config.preprocessing.crop_size,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            bbox_crop=bbox_crop,
            chirality_no_swap=val_no_swap,
        )

    elif model_type == "multi_class_topdown":
        bbox_crop = BBoxCropSpec.from_config(config)
        nodes = config.model_config.head_configs.multi_class_topdown.confmaps.part_names
        anchor_part = (
            config.model_config.head_configs.multi_class_topdown.confmaps.anchor_part
        )
        anchor_ind = nodes.index(anchor_part) if anchor_part is not None else None
        train_dataset = TopDownCenteredInstanceMultiClassDataset(
            labels=train_labels,
            confmap_head_config=config.model_config.head_configs.multi_class_topdown.confmaps,
            class_vectors_head_config=config.model_config.head_configs.multi_class_topdown.class_vectors,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            crop_size=config.data_config.preprocessing.crop_size,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            bbox_crop=bbox_crop,
        )
        val_dataset = TopDownCenteredInstanceMultiClassDataset(
            labels=val_labels,
            confmap_head_config=config.model_config.head_configs.multi_class_topdown.confmaps,
            class_vectors_head_config=config.model_config.head_configs.multi_class_topdown.class_vectors,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            crop_size=config.data_config.preprocessing.crop_size,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            bbox_crop=bbox_crop,
        )

    elif model_type == "centroid":
        # Mask-only labels carry no skeleton at all (the centroid target comes from
        # `UserCentroid` annotations, possibly derived from masks via
        # `data_config.centroids_from_masks`). Indexing `skeletons[0]` crashed with
        # a bare `ConfigIndexError: list index out of range`; an absent skeleton
        # just means there is no anchor node to resolve.
        skeletons_cfg = OmegaConf.select(config, "data_config.skeletons", default=None)
        nodes = [x["name"] for x in skeletons_cfg[0]["nodes"]] if skeletons_cfg else []
        anchor_part = config.model_config.head_configs.centroid.confmaps.anchor_part
        # The anchor/instance-keypoint path is now only a FALLBACK for frames
        # without user centroids, so an anchor_part that is None OR absent from
        # the pose skeleton must NOT crash (it did: ``nodes.index`` raised
        # ValueError). Resolve when possible, else leave ``anchor_ind=None`` and
        # the fallback derives the centroid from the mean of visible nodes.
        anchor_inds = None
        if isinstance(anchor_part, (list, tuple, ListConfig)):
            # Experimental: several anchors, the first one labeled per instance.
            names = anchor_part_names(anchor_part)
            if not names:
                raise ValueError(
                    "model_config.head_configs.centroid.confmaps.anchor_part is an "
                    "empty list; give at least one node name, or null."
                )
            missing = [n for n in names if n not in nodes]
            if missing:
                raise ValueError(
                    "model_config.head_configs.centroid.confmaps.anchor_part lists "
                    f"{missing}, which are not nodes of the skeleton {nodes}."
                )
            anchor_inds = [nodes.index(n) for n in names]
            anchor_part = names[0]
        elif anchor_part is not None:
            anchor_part = str(anchor_part)
        anchor_ind = (
            nodes.index(anchor_part)
            if anchor_part is not None and anchor_part in nodes
            else None
        )
        # Resolve ONE centroid source for the whole run (no per-frame mix of
        # user-annotated and computed centroids). Inference (when unset) reads
        # the TRAIN labels and the same decision is applied to both splits so
        # train and val can never disagree on the centroid definition.
        centroid_source = OmegaConf.select(
            config,
            "model_config.head_configs.centroid.confmaps.centroid_source",
            default=None,
        )
        use_user_centroids = resolve_centroid_source(centroid_source, train_labels)
        train_dataset = CentroidDataset(
            labels=train_labels,
            confmap_head_config=config.model_config.head_configs.centroid.confmaps,
            use_user_centroids=use_user_centroids,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            anchor_inds=anchor_inds,
            file_scales=file_scales,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )
        val_dataset = CentroidDataset(
            labels=val_labels,
            confmap_head_config=config.model_config.head_configs.centroid.confmaps,
            use_user_centroids=use_user_centroids,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            anchor_inds=anchor_inds,
            file_scales=file_scales,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            use_negative_frames=use_negative_frames,
        )

    elif model_type == "bottomup_segmentation":
        seg_cfg = config.model_config.head_configs.bottomup_segmentation
        tiling = OmegaConf.select(
            config, "data_config.preprocessing.tiling", default=None
        )
        if tiling is not None and tiling.enabled:
            # Tiled bottom-up segmentation training. Train draws foreground-aware
            # tiles (aug on); val always uses a deterministic full-coverage grid
            # (no aug). Masks are co-transformed with the image under the halo path.
            base_seed = config.trainer_config.seed or 0
            train_dataset = BottomUpSegmentationTiledDataset(
                labels=train_labels,
                seg_head_config=seg_cfg.segmentation,
                center_head_config=seg_cfg.center,
                offset_head_config=seg_cfg.offsets,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
                tiling=OmegaConf.merge(tiling, {"sampling": tiling.sampling}),
                base_seed=base_seed,
            )
            val_dataset = BottomUpSegmentationTiledDataset(
                labels=val_labels,
                seg_head_config=seg_cfg.segmentation,
                center_head_config=seg_cfg.center,
                offset_head_config=seg_cfg.offsets,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
                tiling=OmegaConf.merge(tiling, {"sampling": "grid"}),
                base_seed=base_seed,
            )
        else:
            train_dataset = BottomUpSegmentationDataset(
                labels=train_labels,
                seg_head_config=seg_cfg.segmentation,
                center_head_config=seg_cfg.center,
                offset_head_config=seg_cfg.offsets,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
            )
            val_dataset = BottomUpSegmentationDataset(
                labels=val_labels,
                seg_head_config=seg_cfg.segmentation,
                center_head_config=seg_cfg.center,
                offset_head_config=seg_cfg.offsets,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
            )

    elif model_type == "semantic_segmentation":
        seg_cfg = config.model_config.head_configs.semantic_segmentation
        tiling = OmegaConf.select(
            config, "data_config.preprocessing.tiling", default=None
        )
        if tiling is not None and tiling.enabled:
            # Tiled whole-frame semantic segmentation. Train draws foreground-aware
            # tiles (aug on); val always uses a deterministic full-coverage grid (no
            # aug). Masks are co-transformed with the image under the halo path.
            base_seed = config.trainer_config.seed or 0
            train_dataset = SemanticSegmentationTiledDataset(
                labels=train_labels,
                seg_head_config=seg_cfg.segmentation,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
                tiling=OmegaConf.merge(tiling, {"sampling": tiling.sampling}),
                base_seed=base_seed,
            )
            val_dataset = SemanticSegmentationTiledDataset(
                labels=val_labels,
                seg_head_config=seg_cfg.segmentation,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
                tiling=OmegaConf.merge(tiling, {"sampling": "grid"}),
                base_seed=base_seed,
            )
        else:
            train_dataset = SemanticSegmentationDataset(
                labels=train_labels,
                seg_head_config=seg_cfg.segmentation,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
            )
            val_dataset = SemanticSegmentationDataset(
                labels=val_labels,
                seg_head_config=seg_cfg.segmentation,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=False,
            )

    elif model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
        head_configs = config.model_config.head_configs
        categories = bbox_head_categories(model_type, head_configs)
        common = dict(
            categories=categories,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            scale=config.data_config.preprocessing.scale,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )
        dataset_cls, train_extra, val_extra = BBoxDataset, {}, {}
        if model_type == "bbox_detr":
            dataset_cls = DetrBBoxDataset
            train_extra, val_extra = detr_dataset_kwargs(config)
        else:
            train_extra = {"zoom_out_aug": box_zoom_out_aug(config)}
        train_dataset = dataset_cls(
            labels=train_labels,
            target_encoder=get_bbox_target_encoder(model_type, head_configs),
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            apply_aug=config.data_config.use_augmentations_train,
            cache_img_path=train_cache_img_path,
            use_negative_frames=use_negative_frames,
            **common,
            **train_extra,
        )
        val_dataset = dataset_cls(
            labels=val_labels,
            target_encoder=get_bbox_target_encoder(model_type, head_configs),
            intensity_aug=None,
            geometric_aug=None,
            apply_aug=False,
            cache_img_path=val_cache_img_path,
            use_negative_frames=val_negative_frames,
            **common,
            **val_extra,
        )
        key = OmegaConf.select(
            config, "trainer_config.balanced_sampler.frame_weight_key", default=None
        )
        if key is not None:
            train_dataset.frame_weights = train_dataset.frame_metadata_weights(
                train_labels, str(key)
            )

    elif model_type == "centered_instance_segmentation":
        seg_cfg = config.model_config.head_configs.centered_instance_segmentation
        anchor_part = seg_cfg.segmentation.anchor_part
        if anchor_part is not None:
            nodes = [x["name"] for x in config.data_config.skeletons[0]["nodes"]]
            anchor_ind = nodes.index(anchor_part)
        else:
            anchor_ind = None
        train_dataset = CenteredInstanceSegmentationDataset(
            labels=train_labels,
            crop_size=config.data_config.preprocessing.crop_size,
            seg_head_config=seg_cfg.segmentation,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            scale=config.data_config.preprocessing.scale,
            apply_aug=config.data_config.use_augmentations_train,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )
        val_dataset = CenteredInstanceSegmentationDataset(
            labels=val_labels,
            crop_size=config.data_config.preprocessing.crop_size,
            seg_head_config=seg_cfg.segmentation,
            max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                "max_stride"
            ],
            anchor_ind=anchor_ind,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=config.data_config.preprocessing.ensure_rgb,
            ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
            intensity_aug=None,
            geometric_aug=None,
            scale=config.data_config.preprocessing.scale,
            apply_aug=False,
            max_hw=(
                config.data_config.preprocessing.max_height,
                config.data_config.preprocessing.max_width,
            ),
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
        )

    elif model_type == "embedding":
        emb_cfg = config.model_config.head_configs.embedding.embedding
        # Whether a per-video track name may stand in as a global animal identity for
        # detections without a real `sio.Identity` (the pre-Identity convention), and
        # the training-group key (global identity vs per-video tracklet). The
        # post-training eval reads the same pair, so both group alike.
        track_names_are_global, id_scope = resolve_embedding_grouping(config)
        user_instances_only = bool(config.data_config.user_instances_only)
        # One global-identity vocabulary shared by train + val (the group_id space):
        # `sio.Identity` names, else track names under `track_names_are_global`.
        class_names = resolve_embedding_class_names(
            train_labels + val_labels,
            track_names_are_global=track_names_are_global,
            user_instances_only=user_instances_only,
        )
        # The carrier to crop. `ModelTrainer` records the one it resolved from the
        # train labels in `detection_mode` before this runs, so train and val crop
        # the same carrier and the saved config says which one inference must use.
        detection_mode = embedding_preferred_carrier(config)
        max_stride = config.model_config.backbone_config[f"{backbone_type}"][
            "max_stride"
        ]
        crop_size = config.data_config.preprocessing.crop_size
        max_hw = (
            config.data_config.preprocessing.max_height,
            config.data_config.preprocessing.max_width,
        )
        # Grayscale is the embedding default (helps the cross-video gap), but the user
        # can opt into RGB via `preprocessing.ensure_rgb`. A 3ch ImageNet backbone
        # repeats the gray channel in Model.forward, so grayscale data still works with
        # convnext/swint. When neither flag is set, default to grayscale.
        emb_ensure_rgb = bool(config.data_config.preprocessing.ensure_rgb)
        emb_ensure_grayscale = (
            bool(config.data_config.preprocessing.ensure_grayscale)
            or not emb_ensure_rgb
        )
        crop_centering = OmegaConf.select(
            config, "data_config.preprocessing.crop_centering", default="auto"
        )
        train_dataset = EmbeddingDataset(
            labels=train_labels,
            crop_size=crop_size,
            class_names=class_names,
            embedding_head_config=emb_cfg,
            max_stride=max_stride,
            id_scope=id_scope,
            track_names_are_global=track_names_are_global,
            crop_centering=crop_centering,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=emb_ensure_rgb,
            ensure_grayscale=emb_ensure_grayscale,
            # Two contrastive views via the standard config-driven skia aug (per crop).
            intensity_aug=(
                config.data_config.augmentation_config.intensity
                if config.data_config.augmentation_config is not None
                else None
            ),
            geometric_aug=(
                config.data_config.augmentation_config.geometric
                if config.data_config.augmentation_config is not None
                else None
            ),
            apply_aug=config.data_config.use_augmentations_train,
            scale=config.data_config.preprocessing.scale,
            max_hw=max_hw,
            cache_img=cache_imgs,
            cache_img_path=train_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            detection_mode=detection_mode,
        )
        val_dataset = EmbeddingDataset(
            labels=val_labels,
            crop_size=crop_size,
            class_names=class_names,
            embedding_head_config=emb_cfg,
            max_stride=max_stride,
            id_scope=id_scope,
            track_names_are_global=track_names_are_global,
            crop_centering=crop_centering,
            user_instances_only=config.data_config.user_instances_only,
            ensure_rgb=emb_ensure_rgb,
            ensure_grayscale=emb_ensure_grayscale,
            scale=config.data_config.preprocessing.scale,
            max_hw=max_hw,
            cache_img=cache_imgs,
            cache_img_path=val_cache_img_path,
            use_existing_imgs=use_existing_imgs,
            rank=rank,
            parallel_caching=parallel_caching,
            cache_workers=cache_workers,
            detection_mode=detection_mode,
        )

        if len(train_dataset) == 0:
            needs = {
                "tracklet": "a sio.Track",
                "global_id": (
                    "a sio.Identity (or a track name, under "
                    "data_config.identity.track_names_are_global)"
                ),
                "aug_view": "nothing but a non-empty pose or mask",
            }[id_scope]
            message = (
                "The embedding train dataset is empty: no detection is a sample under "
                f"positives.scope='{id_scope}', which needs {needs} "
                f"({len(class_names)} global identit(ies) found)"
                + (
                    ", and data_config.user_instances_only=True leaves out predictions "
                    "that a user label on the same frame supersedes"
                    if user_instances_only
                    else ""
                )
                + "."
            )
            logger.error(message)
            raise ValueError(message)

    else:
        tiling = OmegaConf.select(
            config, "data_config.preprocessing.tiling", default=None
        )
        if tiling is not None and tiling.enabled:
            # Tiled single-instance training. Train draws foreground-aware tiles;
            # val always uses a deterministic full-coverage grid (no aug).
            if (
                OmegaConf.select(
                    config, "trainer_config.balanced_sampler", default=None
                )
                is not None
            ):
                logger.warning(
                    "trainer_config.balanced_sampler is ignored for tiled "
                    "single_instance training (preprocessing.tiling.enabled): tiles "
                    "are drawn by the tiled dataset's own sampler."
                )
            if node_weights_active(train_labels, **node_weight_kwargs):
                logger.warning(
                    "Tiled single-instance training does not apply per-node loss "
                    "weights yet: unlabeled points, `provenance['labeled_nodes']` "
                    "and `data_config.unlabeled_points` are ignored, so unlabeled "
                    "nodes are trained as absent."
                )
            base_seed = config.trainer_config.seed or 0
            train_dataset = SingleInstanceTiledDataset(
                labels=train_labels,
                confmap_head_config=config.model_config.head_configs.single_instance.confmaps,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=use_negative_frames,
                tiling=OmegaConf.merge(tiling, {"sampling": tiling.sampling}),
                base_seed=base_seed,
            )
            val_dataset = SingleInstanceTiledDataset(
                labels=val_labels,
                confmap_head_config=config.model_config.head_configs.single_instance.confmaps,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=use_negative_frames,
                tiling=OmegaConf.merge(tiling, {"sampling": "grid"}),
                base_seed=base_seed,
            )
        else:
            train_dataset = SingleInstanceDataset(
                **node_weight_kwargs,
                labels=train_labels,
                confmap_head_config=config.model_config.head_configs.single_instance.confmaps,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=(
                    config.data_config.augmentation_config.intensity
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                geometric_aug=(
                    config.data_config.augmentation_config.geometric
                    if config.data_config.augmentation_config is not None
                    else None
                ),
                scale=config.data_config.preprocessing.scale,
                apply_aug=config.data_config.use_augmentations_train,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=train_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=use_negative_frames,
                file_scales=file_scales,
            )
            val_dataset = SingleInstanceDataset(
                **node_weight_kwargs,
                labels=val_labels,
                confmap_head_config=config.model_config.head_configs.single_instance.confmaps,
                max_stride=config.model_config.backbone_config[f"{backbone_type}"][
                    "max_stride"
                ],
                user_instances_only=config.data_config.user_instances_only,
                ensure_rgb=config.data_config.preprocessing.ensure_rgb,
                ensure_grayscale=config.data_config.preprocessing.ensure_grayscale,
                intensity_aug=None,
                geometric_aug=None,
                scale=config.data_config.preprocessing.scale,
                apply_aug=False,
                max_hw=(
                    config.data_config.preprocessing.max_height,
                    config.data_config.preprocessing.max_width,
                ),
                cache_img=cache_imgs,
                cache_img_path=val_cache_img_path,
                use_existing_imgs=use_existing_imgs,
                rank=rank,
                parallel_caching=parallel_caching,
                cache_workers=cache_workers,
                use_negative_frames=use_negative_frames,
                file_scales=file_scales,
            )

    # Every pose dataset reads `supervise_occluded` for its targets, including
    # the ones that take no per-node weight kwargs (multi-class, tiled).
    for dataset in (train_dataset, val_dataset):
        if dataset is not None:
            dataset.supervise_occluded = node_weight_kwargs["supervise_occluded"]

    max_open_videos = OmegaConf.select(
        config, "data_config.max_open_videos", default=None
    )
    if max_open_videos is not None:
        for dataset in (train_dataset, val_dataset):
            if dataset is not None:
                dataset.set_max_open_videos(max_open_videos)

    if cache_imgs == "disk" and use_existing_imgs:
        _validate_existing_disk_cache_complete(
            train_dataset, train_cache_img_path, "train"
        )
        _validate_existing_disk_cache_complete(val_dataset, val_cache_img_path, "val")

    # If using caching, close the videos to prevent `h5py objects can't be pickled error` when num_workers > 0.
    if "cache_img" in config.data_config.data_pipeline_fw:
        for train, val in zip(train_labels, val_labels):
            for video in train.videos:
                if video.is_open:
                    video.close()
            for video in val.videos:
                if video.is_open:
                    video.close()

    return train_dataset, val_dataset


def _check_train_node_mask(
    model_type: str,
    train_labels: List[sio.Labels],
    config: DictConfig,
    node_weight_kwargs: Dict[str, Any],
) -> None:
    """Stop when the files' node masks leave every node of the training set unweighted.

    Runs before any dataset is built (and before image caches are filled). Only the
    model types whose datasets apply the mask are checked: single-instance
    (untiled), centered-instance (the warp crop path checks in its own dataset) and
    bottom-up. Distillation with ``mask_unlabeled_nodes: false`` trains every node on
    the teacher's maps whatever the mask says, so it is not checked either.
    """
    if model_type not in ("single_instance", "centered_instance", "bottomup"):
        return
    if (
        OmegaConf.select(
            config, "data_config.preprocessing.crop_pipeline", default="legacy"
        )
        == "warp"
    ):
        return
    tiling = OmegaConf.select(config, "data_config.preprocessing.tiling", default=None)
    if model_type == "single_instance" and tiling is not None and tiling.enabled:
        return
    if not node_weights_active(train_labels, **node_weight_kwargs):
        return
    if OmegaConf.select(
        config, "trainer_config.distillation", default=None
    ) is not None and not OmegaConf.select(
        config, "trainer_config.distillation.mask_unlabeled_nodes", default=True
    ):
        return
    file_weights = [
        get_labeled_nodes_weights(x) if x is not None and x.skeletons else None
        for x in train_labels
    ]
    check_some_node_weighted(file_weights, train_labels)


def freeze_heap_worker_init_fn(worker_id: int) -> None:
    """Exclude a forked dataloader worker's inherited objects from its GC.

    A worker inherits its parent's heap copy-on-write. CPython's cyclic GC
    writes into every tracked object's header when it scans it, so the first
    full collection in a worker copies the whole inherited heap (the loaded
    ``Labels``: ~1.3 KB per box, ~14 GB for Objects365 + Open Images) into that
    worker. ``gc.freeze()`` moves those objects to the permanent generation,
    which collections never scan.

    Args:
        worker_id: The dataloader worker id (unused).
    """
    import gc

    gc.freeze()


def rank_worker_init_fn(worker_id: int, rank: int = 0) -> None:
    """Seed a DDP rank's train dataloader worker from its own seed and the rank.

    PyTorch seeds worker ``w`` from ``base_seed + w``, where ``base_seed`` is drawn
    from the main process's torch RNG. ``trainer_config.seed`` seeds that RNG the
    same way on every rank, so without this every rank's workers drew the SAME
    augmentation stream (each rank's batch ``k`` got the same rotations, flips and
    noise as every other rank's batch ``k``). This re-seeds ``random``, ``numpy`` and
    ``torch`` from ``SeedSequence((worker seed, rank))``, so streams stay
    reproducible but are independent across ranks and workers. The warp dataset
    keys its own per-worker generator on ``(base_seed, rank, torch.initial_seed())``
    for the same reason.

    Args:
        worker_id: The dataloader worker id (as passed by PyTorch; unused, already
            part of the worker's torch seed).
        rank: Global rank of the process that owns the dataloader.
    """
    import random

    freeze_heap_worker_init_fn(worker_id)
    state = np.random.SeedSequence([torch.initial_seed(), int(rank)]).generate_state(
        4, dtype=np.uint32
    )
    random.seed(int(state[0]))
    np.random.seed(state[1:3])
    torch.manual_seed((int(state[2]) << 32) | int(state[3]))


def get_train_val_dataloaders(
    train_dataset: BaseDataset,
    val_dataset: BaseDataset,
    config: DictConfig,
    train_steps_per_epoch: Optional[int] = None,
    val_steps_per_epoch: Optional[int] = None,
    rank: Optional[int] = None,
    trainer_devices: int = 1,
):
    """Return the train and val dataloaders.

    Args:
        train_dataset: Train dataset-instance of one of the dataset classes [SingleInstanceDataset, CentroidDataset, CenteredInstanceDataset, BottomUpDataset, BottomUpMultiClassDataset, TopDownCenteredInstanceMultiClassDataset].
        val_dataset: Val dataset-instance of one of the dataset classes [SingleInstanceDataset, CentroidDataset, CenteredInstanceDataset, BottomUpDataset, BottomUpMultiClassDataset, TopDownCenteredInstanceMultiClassDataset].
        config: Sleap-nn config.
        train_steps_per_epoch: Number of minibatches (steps) to train for in an epoch. If set to `None`, this is set to the number of batches in the training data. **Note**: In a multi-gpu training setup, the effective steps during training would be the `trainer_steps_per_epoch` / `trainer_devices`.
        val_steps_per_epoch: Number of minibatches (steps) to run validation for in an epoch. If set to `None`, this is set to the number of batches in the val data.
        rank: Indicates the rank of the process. Used during distributed training to ensure that image storage to
            disk occurs only once across all workers.
        trainer_devices: Number of devices to use for training.

    Returns:
        A tuple (train_dataloader, val_dataloader).
    """
    pin_memory = OmegaConf.select(
        config, "trainer_config.train_data_loader.pin_memory", default=None
    )
    if pin_memory is None:
        pin_memory = True
    # The val loader used to always follow the train setting; it still does
    # unless `val_data_loader.pin_memory` is set explicitly.
    val_pin_memory = OmegaConf.select(
        config, "trainer_config.val_data_loader.pin_memory", default=None
    )
    if val_pin_memory is None:
        val_pin_memory = pin_memory

    if train_steps_per_epoch is None:
        train_steps_per_epoch = config.trainer_config.train_steps_per_epoch
        if train_steps_per_epoch is None:
            train_steps_per_epoch = get_steps_per_epoch(
                dataset=train_dataset,
                batch_size=get_train_samples_per_step(train_dataset, config),
            )

    if val_steps_per_epoch is None:
        val_steps_per_epoch = get_steps_per_epoch(
            dataset=val_dataset,
            batch_size=config.trainer_config.val_data_loader.batch_size,
        )

    # Embedding training uses a group-aware BATCH sampler (PK / within_video) so the
    # wanted positives/negatives co-occur in each batch. The batch_sampler is mutually
    # exclusive with batch_size/shuffle/sampler, so build a distinct loader here.
    if isinstance(train_dataset, EmbeddingDataset):
        batch_sampler = get_embedding_batch_sampler(
            train_dataset,
            config,
            batches_per_epoch=max(1, round(train_steps_per_epoch / trainer_devices)),
            # DDP: each rank draws an INDEPENDENT (seed + rank) batch stream of the same
            # length over the full dataset — not a partition — so the all-reduced gradient
            # aggregates roughly world_size x P x K decorrelated crops per step.
            rank=rank if rank is not None else 0,
            world_size=trainer_devices,
        )
        # Use a plain DataLoader (NOT InfiniteDataLoader): the GroupAwareBatchSampler
        # is already epoch-bounded (yields `batches_per_epoch` batches per __iter__,
        # re-randomized each epoch via its rng), so the infinite-recycling wrapper is
        # unnecessary. An earlier InfiniteDataLoader that built its worker iterator
        # eagerly deadlocked here under Lightning with num_workers>0; the plain
        # loader iterates with workers correctly (so heavy CPU/skia aug can be
        # parallelized).
        train_nw = config.trainer_config.train_data_loader.num_workers
        val_nw = config.trainer_config.val_data_loader.num_workers
        train_data_loader = DataLoader(
            dataset=train_dataset,
            batch_sampler=batch_sampler,
            num_workers=train_nw,
            pin_memory=pin_memory,
            worker_init_fn=_train_worker_init_fn(config, rank, trainer_devices),
            persistent_workers=train_nw > 0,
        )
        val_data_loader = DataLoader(
            dataset=val_dataset,
            shuffle=False,
            batch_size=config.trainer_config.val_data_loader.batch_size,
            num_workers=val_nw,
            pin_memory=val_pin_memory,
            persistent_workers=val_nw > 0,
        )
        return train_data_loader, val_data_loader

    from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset

    balanced = (
        OmegaConf.select(config, "trainer_config.balanced_sampler", default=None)
        is not None
    )
    if isinstance(train_dataset, WarpCenteredInstanceDataset) or (
        balanced
        and isinstance(
            train_dataset,
            (BBoxDataset, BottomUpDataset, CentroidDataset, SingleInstanceDataset),
        )
    ):
        return _get_balanced_dataloaders(
            train_dataset,
            val_dataset,
            config,
            train_steps_per_epoch,
            rank,
            trainer_devices,
            pin_memory,
            val_pin_memory,
        )

    tiling = OmegaConf.select(config, "data_config.preprocessing.tiling", default=None)
    tiling_enabled = tiling is not None and tiling.enabled

    # Under tiling, a frame-grouped block sampler REPLACES DistributedSampler (it
    # shards whole frame blocks so a frame's tiles stay together and DDP-disjoint),
    # and a per-worker RNG init de-correlates the halo augmentation streams.
    worker_init_fn = tiling_worker_init_fn if tiling_enabled else None
    # Tiling seeds every augmentation from the sample's own identity (frame, tile,
    # epoch) and shards frames across ranks, so its streams already differ per rank.
    train_worker_init_fn = (
        worker_init_fn
        if tiling_enabled
        else _train_worker_init_fn(config, rank, trainer_devices)
    )

    if tiling_enabled:
        train_sampler = FrameGroupedTileSampler(
            train_dataset.frame_blocks,
            batch_size=config.trainer_config.train_data_loader.batch_size,
            shuffle=config.trainer_config.train_data_loader.shuffle,
            seed=config.trainer_config.seed or 0,
            num_replicas=trainer_devices,
            rank=(rank if rank is not None else 0),
        )
    else:
        train_sampler = (
            DistributedSampler(
                dataset=train_dataset,
                shuffle=config.trainer_config.train_data_loader.shuffle,
                rank=rank if rank is not None else 0,
                num_replicas=trainer_devices,
            )
            if trainer_devices > 1
            else None
        )

    train_data_loader = InfiniteDataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        drop_last=_get_train_drop_last(
            config, train_dataset, trainer_devices, tiling_enabled
        ),
        len_dataloader=max(1, round(train_steps_per_epoch / trainer_devices)),
        shuffle=(
            config.trainer_config.train_data_loader.shuffle
            if train_sampler is None
            else None
        ),
        batch_size=config.trainer_config.train_data_loader.batch_size,
        num_workers=config.trainer_config.train_data_loader.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=train_worker_init_fn,
        persistent_workers=(
            True if config.trainer_config.train_data_loader.num_workers > 0 else None
        ),
        prefetch_factor=_get_prefetch_factor(config, "train_data_loader"),
    )

    if tiling_enabled:
        val_sampler = FrameGroupedTileSampler(
            val_dataset.frame_blocks,
            batch_size=config.trainer_config.val_data_loader.batch_size,
            shuffle=False,
            seed=config.trainer_config.seed or 0,
            num_replicas=trainer_devices,
            rank=(rank if rank is not None else 0),
        )
    else:
        val_sampler = (
            DistributedSampler(
                dataset=val_dataset,
                shuffle=False,
                rank=rank if rank is not None else 0,
                num_replicas=trainer_devices,
            )
            if trainer_devices > 1
            else None
        )
    val_data_loader = InfiniteDataLoader(
        dataset=val_dataset,
        shuffle=False if val_sampler is None else None,
        sampler=val_sampler,
        # One exact pass over this rank's shard per epoch. The loader's iterator
        # persists across epochs, so any other length (e.g. the old
        # `round(val_steps / devices)`, short whenever the shards end in a partial
        # batch) skipped val samples and shifted every later epoch's val window.
        len_dataloader=(
            max(1, round(val_steps_per_epoch / trainer_devices))
            if trainer_devices > 1 and tiling_enabled
            else None
        ),
        batch_size=config.trainer_config.val_data_loader.batch_size,
        num_workers=config.trainer_config.val_data_loader.num_workers,
        pin_memory=val_pin_memory,
        worker_init_fn=worker_init_fn,
        persistent_workers=(
            True if config.trainer_config.val_data_loader.num_workers > 0 else None
        ),
        prefetch_factor=_get_prefetch_factor(config, "val_data_loader"),
    )

    return train_data_loader, val_data_loader


#: Batches each dataloader worker loads ahead when ``prefetch_factor`` is unset.
DEFAULT_PREFETCH_FACTOR = 2


def _get_prefetch_factor(config: DictConfig, loader: str) -> Optional[int]:
    """Resolve ``trainer_config.<loader>.prefetch_factor`` (``None`` without workers).

    This used to be ``batch_size``, so ``num_workers x batch_size`` batches could be
    queued (e.g. 16 workers x 128 = 2048 batches of crops + confmaps), which only
    costs host/shared memory: two batches per worker already hide the latency.
    """
    if OmegaConf.select(config, f"trainer_config.{loader}.num_workers", default=0) <= 0:
        return None
    value = OmegaConf.select(
        config, f"trainer_config.{loader}.prefetch_factor", default=None
    )
    return int(value) if value is not None else DEFAULT_PREFETCH_FACTOR


def _get_train_drop_last(
    config: DictConfig, train_dataset, trainer_devices: int, tiling_enabled: bool
) -> bool:
    """Whether the (infinite) train loader drops the partial batch of each pass.

    ``trainer_config.train_data_loader.drop_last`` (``None`` = auto) defaults to
    ``True`` only when ``trainer_config.compile`` is on: the repeating sampler
    otherwise emits one short batch per pass over the data, and every new batch
    size makes ``torch.compile`` recompile the model (each ~10-40 s). It is never
    enabled when a rank's share of the data is smaller than one batch, since the
    repeating sampler would then yield nothing and hang.
    """
    if tiling_enabled:
        return False
    drop_last = OmegaConf.select(
        config, "trainer_config.train_data_loader.drop_last", default=None
    )
    if drop_last is None:
        compile_mode = OmegaConf.select(config, "trainer_config.compile", default=False)
        drop_last = compile_mode not in (None, False)
    if not drop_last:
        return False
    batch_size = config.trainer_config.train_data_loader.batch_size
    return len(train_dataset) // max(1, trainer_devices) >= batch_size


def _train_worker_init_fn(config: DictConfig, rank: Optional[int], devices: int):
    """The train loader's ``worker_init_fn``: rank-seeded under DDP.

    Every worker also freezes its inherited heap (:func:`freeze_heap_worker_init_fn`).
    """
    if devices <= 1:
        return freeze_heap_worker_init_fn
    if config.trainer_config.train_data_loader.num_workers == 0 and (rank or 0) == 0:
        logger.warning(
            "train_data_loader.num_workers=0 with multiple devices: augmentation runs "
            "in each rank's main process, whose RNG Lightning seeds identically on "
            "every rank, so all ranks draw the same augmentation stream. Use "
            "num_workers > 0 for per-rank augmentation streams."
        )
    return functools.partial(rank_worker_init_fn, rank=rank if rank is not None else 0)


def _overlap_sample_weights(
    bs, train_dataset, weights, rank, frame_weights=None
) -> Optional[np.ndarray]:
    """Per-sample weights for ``balanced_sampler.overlap_weight`` (``None`` if off).

    Frames whose labelled boxes overlap by at least ``overlap_min`` of the smaller
    box get weight ``overlap_weight``, the rest ``1``; the sampler draws within
    each file in proportion, so files keep their shares. ``frame_weights``
    (``frame_weight_key``) only enter the logged shares; the caller multiplies.
    """
    k = float(bs.get("overlap_weight", 1.0) or 1.0)
    if k == 1.0:
        return None
    if k <= 0:
        raise ValueError(f"balanced_sampler.overlap_weight must be > 0, got {k}.")
    if not hasattr(train_dataset, "box_overlap"):
        raise ValueError(
            "balanced_sampler.overlap_weight is for the bbox_* models (box labels)."
        )
    t = float(bs.get("overlap_min", 0.25) or 0.25)
    hit = train_dataset.box_overlap() >= t
    sw = np.where(hit, k, 1.0)
    if rank == 0:
        gid = train_dataset.labels_idx
        w = np.asarray(weights, np.float64)
        w = w / w.sum()
        fw = np.ones_like(sw) if frame_weights is None else frame_weights
        before = after = 0.0
        for g in range(len(w)):
            m = gid == g
            if m.any() and fw[m].sum() > 0:
                before += w[g] * fw[m][hit[m]].sum() / fw[m].sum()
                after += w[g] * (sw * fw)[m][hit[m]].sum() / (sw * fw)[m].sum()
        logger.info(
            f"Overlap oversampling: {int(hit.sum())} of {len(hit)} training frames "
            f"have two labelled boxes sharing >= {t:g} of the smaller box; drawn "
            f"{k:g}x as often within their file: {100 * before:.1f}% -> "
            f"{100 * after:.1f}% of samples."
        )
    return sw


def _get_balanced_dataloaders(
    train_dataset,
    val_dataset,
    config: DictConfig,
    train_steps_per_epoch: int,
    rank: Optional[int],
    trainer_devices: int,
    pin_memory: bool,
    val_pin_memory: bool,
):
    """Loaders for ``crop_pipeline="warp"`` and for mixed training files.

    Bbox, bottom-up, centroid and single-instance datasets come here only with
    ``trainer_config.balanced_sampler`` set.

    Training uses :class:`~sleap_nn.data.topdown_warp.BalancedBatchSampler` in a
    resumable :class:`~sleap_nn.data.topdown_warp.BalancedDataLoader` when
    ``trainer_config.balanced_sampler`` is set (per-rank streams, so Lightning must
    not inject a DistributedSampler), else the usual (Distributed)sampler. Prefetch
    depth and worker seeding are those of the stock loaders
    (:func:`_get_prefetch_factor`, :func:`_train_worker_init_fn`); the dataset also
    mixes the rank into its own augmentation generator.
    """
    from sleap_nn.data.topdown_warp import (
        BalancedBatchSampler,
        BalancedDataLoader,
        resolve_batch_counts,
    )

    tl, vl = (
        config.trainer_config.train_data_loader,
        config.trainer_config.val_data_loader,
    )
    rank = rank if rank is not None else 0
    bs = OmegaConf.select(config, "trainer_config.balanced_sampler", default=None)
    batches = max(1, round(train_steps_per_epoch / trainer_devices))
    train_nw, val_nw = int(tl.num_workers), int(vl.num_workers)
    # Per-rank augmentation streams (workers are forked after this is set).
    train_dataset.rank = rank
    worker_init_fn = _train_worker_init_fn(config, rank, trainer_devices)
    tl_prefetch = _get_prefetch_factor(config, "train_data_loader")
    vl_prefetch = _get_prefetch_factor(config, "val_data_loader")
    if bs is not None:
        n_groups = train_dataset.num_files
        seed = OmegaConf.select(config, "trainer_config.seed", default=0) or 0
        if bs.get("per_sample", False):
            weights = bs.get("weights")
            if weights is None:
                weights = [1.0] * n_groups
            if len(weights) != n_groups:
                raise ValueError(
                    f"balanced_sampler.weights has {len(weights)} entries for "
                    f"{n_groups} training files."
                )
            if rank == 0:
                logger.info(
                    f"Mixed batches: each sample from training file g with "
                    f"probability {list(weights)} (normalized)."
                )
            frame_weight_key = bs.get("frame_weight_key")
            frame_weights = (
                getattr(train_dataset, "frame_weights", None)
                if frame_weight_key is not None
                else None
            )
            sample_weights = _overlap_sample_weights(
                bs, train_dataset, weights, rank, frame_weights
            )
            if frame_weight_key is not None and frame_weights is None:
                raise ValueError(
                    "balanced_sampler.frame_weight_key is for bbox_* models "
                    "and crop_pipeline='warp' models."
                )
            if frame_weights is not None:
                # `balanced_sampler.frame_weight_key` (experimental).
                if rank == 0:
                    logger.info(
                        "Per-frame sampling weights from frame metadata "
                        f"'{frame_weight_key}': "
                        f"{int((frame_weights != 1).sum())} of {len(frame_weights)} "
                        "training frames weigh other than 1."
                    )
                sample_weights = (
                    frame_weights
                    if sample_weights is None
                    else sample_weights * frame_weights
                )
            sampler = BalancedBatchSampler(
                train_dataset.labels_idx,
                None,
                batches_per_epoch=batches,
                seed=seed,
                rank=rank,
                weights=list(weights),
                batch_size=tl.batch_size,
                sample_weights=sample_weights,
            )
        else:
            if float(bs.get("overlap_weight", 1.0) or 1.0) != 1.0:
                raise ValueError(
                    "balanced_sampler.overlap_weight needs per_sample: true."
                )
            if bs.get("frame_weight_key") is not None:
                raise ValueError(
                    "balanced_sampler.frame_weight_key needs per_sample: true."
                )
            counts = resolve_batch_counts(
                bs.get("counts"), bs.get("weights"), tl.batch_size, n_groups
            )
            if rank == 0:
                logger.info(
                    f"Balanced batches: {counts} samples per training file per "
                    "batch."
                )
            sampler = BalancedBatchSampler(
                train_dataset.labels_idx,
                counts,
                batches_per_epoch=batches,
                seed=seed,
                rank=rank,
            )
        train_loader = BalancedDataLoader(
            train_dataset,
            batch_sampler=sampler,
            num_workers=train_nw,
            pin_memory=pin_memory,
            worker_init_fn=worker_init_fn,
            persistent_workers=train_nw > 0,
            prefetch_factor=tl_prefetch,
        )
    else:
        sampler = (
            DistributedSampler(
                train_dataset,
                shuffle=tl.shuffle,
                rank=rank,
                num_replicas=trainer_devices,
            )
            if trainer_devices > 1
            else None
        )
        train_loader = InfiniteDataLoader(
            dataset=train_dataset,
            sampler=sampler,
            drop_last=_get_train_drop_last(
                config, train_dataset, trainer_devices, False
            ),
            len_dataloader=batches,
            shuffle=tl.shuffle if sampler is None else None,
            batch_size=tl.batch_size,
            num_workers=train_nw,
            pin_memory=pin_memory,
            worker_init_fn=worker_init_fn,
            persistent_workers=True if train_nw > 0 else None,
            prefetch_factor=tl_prefetch,
        )
    val_sampler = (
        DistributedSampler(
            val_dataset,
            shuffle=False,
            rank=rank,
            num_replicas=trainer_devices,
        )
        if trainer_devices > 1
        else None
    )
    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        shuffle=False,
        batch_size=vl.batch_size,
        num_workers=val_nw,
        pin_memory=val_pin_memory,
        persistent_workers=val_nw > 0,
        prefetch_factor=vl_prefetch,
    )
    return train_loader, val_loader


def get_steps_per_epoch(dataset: BaseDataset, batch_size: int):
    """Compute the number of steps (iterations) per epoch for the given dataset."""
    return (len(dataset) // batch_size) + (1 if (len(dataset) % batch_size) else 0)


def get_embedding_batch_sampler(
    train_dataset: "EmbeddingDataset",
    config: DictConfig,
    batches_per_epoch: Optional[int] = None,
    rank: int = 0,
    world_size: int = 1,
) -> GroupAwareBatchSampler:
    """Build the group-aware batch sampler an ``embedding`` training run uses.

    The one place the ``objective.sampler`` config is read, so the training loader
    and the steps-per-epoch count (:func:`get_train_samples_per_step`) always agree
    on the batch composition.
    """
    sampler = resolve_embedding_objective(
        OmegaConf.select(
            config, "model_config.head_configs.embedding.embedding.objective"
        )
    ).sampler
    return GroupAwareBatchSampler(
        group_ids=train_dataset.group_ids,
        video_ids=train_dataset.video_ids,
        frame_ids=train_dataset.frame_ids,
        kind=sampler.kind,
        P=sampler.groups_per_batch,
        K=sampler.samples_per_group,
        batches_per_epoch=batches_per_epoch,
        seed=OmegaConf.select(config, "trainer_config.seed", default=0) or 0,
        rank=rank,
        world_size=world_size,
    )


def get_train_samples_per_step(train_dataset: BaseDataset, config: DictConfig) -> int:
    """Number of training samples one optimizer step consumes (per device).

    ``train_data_loader.batch_size`` for every model type except ``embedding``, whose
    loader ignores it: :class:`GroupAwareBatchSampler` draws P groups x K crops per
    step instead. Dividing the dataset by ``batch_size`` there overstated the steps
    one pass needs by ``P x K / batch_size`` (with the defaults P=8, K=16 and
    ``batch_size=4``, an "epoch" walked the dataset 32 times).
    """
    if isinstance(train_dataset, EmbeddingDataset):
        return get_embedding_batch_sampler(train_dataset, config).samples_per_batch
    return config.trainer_config.train_data_loader.batch_size
