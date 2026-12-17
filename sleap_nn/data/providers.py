"""This module implements pipeline blocks for reading input data such as labels."""

import importlib.util
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import copy

import numpy as np
import sleap_io as sio
from sleap_io.io.video_reading import MediaVideo
from queue import Queue
from threading import Thread
import torch
from copy import deepcopy
from loguru import logger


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


def video_shape(video: sio.Video) -> Optional[Tuple[int, int, int, int]]:
    """``video.shape``, leaving no reader open that was not open before.

    The backend keeps the shape it read, so asking again opens nothing.
    """
    with _closing_new_reader(getattr(video, "backend", None)):
        return video.shape


def close_video_reader(video: sio.Video) -> None:
    """Close the reader of ``video``'s backend, keeping the backend.

    The backend reopens its reader on the next read. Unlike ``Video.close``, this
    keeps the backend (and what it has read, such as the shape) and decodes nothing.
    A video without a backend is left alone.
    """
    backend = getattr(video, "backend", None)
    if backend is None:
        return
    inner = getattr(backend, "inner", backend)  # A crop reads through its `inner`.
    for b in (backend,) if inner is backend else (backend, inner):
        try:
            b.close()
        except Exception:  # noqa: BLE001 - best-effort handle cleanup
            pass


# Most videos a training dataset keeps open while it streams frames (no image
# cache). Each open video file holds a decoder: tens of MB and a set of threads.
# `data_config.max_open_videos` changes it.
MAX_OPEN_VIDEOS = 32


def _has_open_reader(video: sio.Video) -> bool:
    """Whether ``video``'s backend (for a crop, its ``inner``) has a reader open."""
    backend = getattr(video, "backend", None)
    inner = getattr(backend, "inner", backend)
    return getattr(inner, "_open_reader", None) is not None


class VideoReaderLimit:
    """Keep the readers of at most ``max_open`` videos open, closing the oldest.

    Told which video is about to be read (:meth:`use`), it remembers the most
    recently used videos and closes the reader of the least recently used one beyond
    ``max_open`` (see :func:`close_video_reader`); that video reopens on its next
    read. A video without a backend yet (loaded with ``open_videos=False``) counts
    too: the read that follows opens it. Only readers of videos it was told
    about are closed, and only readers that were open are counted (an image list
    holds none between reads).

    Not thread-safe: use one limit per thread. Pickling it (a dataset sent to a
    DataLoader worker) keeps ``max_open`` and ``n_closed`` but not the videos, which
    the other process opens on its own.

    Attributes:
        max_open: The most videos kept open. Can be changed between reads.
        n_closed: How many open readers it has closed so far.
    """

    def __init__(self, max_open: int):
        """Keep at most ``max_open`` videos open."""
        self.max_open = int(max_open)
        self.n_closed = 0
        self._videos: "OrderedDict[int, sio.Video]" = OrderedDict()

    def use(self, video: sio.Video) -> int:
        """Note that ``video`` is read next; returns how many open readers it closed."""
        key = id(video)
        if key in self._videos:
            self._videos.move_to_end(key)
        else:
            self._videos[key] = video
        closed = 0
        while len(self._videos) > max(self.max_open, 1):
            _, oldest = self._videos.popitem(last=False)
            closed += _has_open_reader(oldest)
            close_video_reader(oldest)
        self.n_closed += closed
        return closed

    def close(self) -> None:
        """Close the readers of every video it has open."""
        while self._videos:
            _, video = self._videos.popitem(last=False)
            close_video_reader(video)

    def __len__(self) -> int:
        """How many videos it keeps open (or that may be open)."""
        return len(self._videos)

    def __getstate__(self) -> dict:
        """Pickle without the videos (see the class docstring)."""
        return {"max_open": self.max_open, "n_closed": self.n_closed}

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled limit, with no videos open."""
        self.max_open = state["max_open"]
        self.n_closed = state["n_closed"]
        self._videos = OrderedDict()


def read_video_frame(
    limit: VideoReaderLimit, video: sio.Video, frame_idx: int, downscale: int = 1
) -> np.ndarray:
    """Read a frame of ``video`` after telling ``limit``, as ``video[frame_idx]``.

    With ``downscale`` > 1, reads ``video.get_frame(frame_idx, downscale)`` instead.
    The first time ``limit`` closes an open reader, logs that streaming reopens
    videos.
    """
    n_closed = limit.n_closed
    limit.use(video)
    if n_closed == 0 and limit.n_closed > 0:
        logger.warning(
            f"This project has more videos than the {limit.max_open} a training "
            "dataset keeps open at once, so streaming frames will close and reopen "
            "videos, which is slow. Caching the images avoids it: set "
            "`data_config.data_pipeline_fw` to `torch_dataset_cache_img_memory` or "
            "`torch_dataset_cache_img_disk`. With memory to spare, you can raise "
            "`data_config.max_open_videos` instead."
        )
    if downscale == 1:
        return video[frame_idx]
    return video.get_frame(frame_idx, downscale=downscale)


def get_max_instances(labels: sio.Labels):
    """Get the maximum number of instances in a single LabeledFrame.

    Args:
        labels: sleap_io.Labels object that contains LabeledFrames.

    Returns:
        Maximum number of instances that could occur in a single LabeledFrame.
    """
    max_instances = -1
    for lf in labels:
        num_inst = len(lf.instances)
        if num_inst > max_instances:
            max_instances = num_inst
    return max_instances


def video_frame_numbers(video: sio.Video) -> Optional[List[int]]:
    """Return the frame numbers a frame-mapped video holds, sorted, or None.

    sleap-io's `HDF5Video` reads a `frame_numbers` table stored next to the image
    dataset (an HDF5 file of extracted frames, or a `.pkg.slp` embed) into
    `backend.frame_map`, which maps each frame number to its stored image. Such a
    video reads `video[n]` by frame number `n`, but `len(video)` counts the stored
    images. So `range(len(video))` is the wrong set of frames for it: positions
    that are not frame numbers fail to read, and frame numbers at or above
    `len(video)` look out of range.

    Args:
        video: The video to inspect.

    Returns:
        The sorted frame numbers if the video's backend (or the backend that a
        virtual crop wraps) has a non-empty `frame_map`. None for any other
        video, whose frames are `range(len(video))`.
    """
    backend = getattr(video, "backend", None)
    frame_map = getattr(backend, "frame_map", None)
    if frame_map is None:
        # A virtual crop (sleap-io's CropVideoBackend) wraps the backend with the
        # map; its inner backend is never itself a crop.
        frame_map = getattr(getattr(backend, "inner", None), "frame_map", None)
    if not isinstance(frame_map, dict) or not frame_map:
        return None
    return sorted(int(i) for i in frame_map)


def _video_read_error(video: sio.Video, frame_inds: List[int]) -> Optional[str]:
    """Return why `video` cannot be read, or None if any of `frame_inds` reads."""
    if len(video) == 0:
        return "it reports no frames"
    error = None
    for frame_idx in frame_inds:
        try:
            video[frame_idx]
        except Exception as e:
            error = error or f"reading frame {frame_idx} failed ({str(e).rstrip('.')})"
            continue
        return None
    return error


def _pyav_installed() -> bool:
    """Return True if PyAV (the `av` package) is installed."""
    return importlib.util.find_spec("av") is not None


def check_video_readable(video: sio.Video, frames: Optional[list] = None) -> None:
    """Make sure frames can be read from a video, falling back to PyAV if needed.

    sleap-io reports a video it cannot decode as having no frames (its `shape`
    swallows the read error), so inference on it would silently predict nothing.
    The usual cause is a codec that OpenCV's wheels cannot decode, such as AV1 on
    Linux before opencv-python 4.14.0.94. When OpenCV fails and PyAV is installed,
    the video is switched to sleap-io's "pyav" plugin (for this session only).

    The video counts as readable if frame 0 or the first of `frames` reads. Frame
    0 alone is not enough: a `.pkg.slp` embeds only some frames, often not 0.
    A frame-mapped video (see `video_frame_numbers`) is probed at a frame number
    it holds instead: the first of `frames` it holds, else its first one.
    An empty `frames` asks for nothing, so there is nothing to check.

    Args:
        video: The video to check. Its video plugin may be changed to "pyav".
        frames: The frame indices that will be read, or None for all of them.

    Raises:
        ValueError: If no available plugin can read the video.
    """
    if frames is not None and len(frames) == 0:
        return
    numbers = video_frame_numbers(video)
    if numbers is None:
        frame_inds = [0]
        if frames is not None and len(frames) > 0 and int(frames[0]) != 0:
            frame_inds.append(int(frames[0]))
    else:
        held = set(numbers)
        requested = (int(i) for i in (frames if frames is not None else ()))
        frame_inds = [next((i for i in requested if i in held), numbers[0])]
    error = _video_read_error(video, frame_inds)
    if error is None:
        return
    is_media = isinstance(video.backend, MediaVideo)
    # Only a MediaVideo's `plugin` is a video plugin; HDF5Video's is for images.
    plugin = getattr(video.backend, "plugin", None) if is_media else None
    has_pyav = _pyav_installed()
    if plugin == "opencv" and has_pyav:
        video.set_video_plugin("pyav")
        if _video_read_error(video, frame_inds) is None:
            logger.warning(
                f"OpenCV could not read {video.filename} ({error}); reading it with "
                "PyAV instead."
            )
            return
        raise ValueError(
            f"Could not read {video.filename} with OpenCV or PyAV: {error}."
        )
    reader = f" with sleap-io's {plugin!r} video plugin" if plugin else ""
    hint = (
        ""
        if has_pyav
        else " Installing PyAV (`pip install av`) may help: it reads codecs that "
        "OpenCV's wheels cannot, such as AV1 on Linux."
    )
    raise ValueError(f"Could not read {video.filename}{reader}: {error}.{hint}")


def get_max_height_width(labels: sio.Labels) -> Tuple[int, int]:
    """Return `(height, width)` that is the maximum of all videos.

    Leaves no video reader open that was not open before (see `video_shape`).
    """
    shapes = [video_shape(video) for video in labels.videos]
    return int(max(shape[1] for shape in shapes)), int(
        max(shape[2] for shape in shapes)
    )


def filter_oob_points(
    points: Union[np.ndarray, torch.Tensor], img_height: int, img_width: int
) -> Union[np.ndarray, torch.Tensor]:
    """Set out-of-bounds (OOB) keypoints to NaN.

    A keypoint is OOB if it has a negative coordinate or falls outside the frame /
    crop of size ``img_height`` x ``img_width`` (``x >= img_width`` or
    ``y >= img_height``; upper bound exclusive). Such points cannot be supervised
    correctly during training — they would bleed a partial confidence-map blob onto
    the edge — so they are set to NaN, the missing-point representation used
    throughout the data pipeline. This is used both to drop annotation errors against
    the original image frame (in `process_lf`) and to drop keypoints pushed outside a
    crop by augmentation (before confidence-map generation).

    Works on both NumPy arrays and torch tensors, and on any leading batch/instance
    dimensions; the last axis must be ``(x, y)``.

    Args:
        points: Keypoints of shape ``(..., num_nodes, 2)`` with ``(x, y)`` pixel
            coordinates. May already contain NaNs for missing points.
        img_height: Height of the frame / crop.
        img_width: Width of the frame / crop.

    Returns:
        A copy of ``points`` (same type as the input) with OOB keypoints set to NaN.
    """
    points = points.clone() if isinstance(points, torch.Tensor) else points.copy()
    x = points[..., 0]
    y = points[..., 1]
    oob = (x < 0) | (x >= img_width) | (y < 0) | (y >= img_height)
    points[oob] = float("nan")
    return points


def instance_points(inst: sio.Instance, supervise_occluded: bool = True) -> np.ndarray:
    """Return the keypoints an instance is supervised at, ``(n_nodes, 2)``.

    With ``supervise_occluded`` (the default), labeled-but-not-visible nodes that
    have coordinates (occluded estimates, COCO ``v=1``; sleap-io >= 0.10) keep
    them; otherwise they are NaN like any other hidden node. Unlabeled nodes and
    nodes without a location are always NaN. Files without occluded estimates
    (every pre-SLP-3.0 file once :func:`clear_legacy_hidden_points` has run, as
    training and evaluation do) give exactly ``inst.numpy()``.
    """
    return inst.numpy(invisible_as_nan=not supervise_occluded)


#: First SLP ``format_id`` whose files can mark a point as labeled but not visible
#: with a real estimated location (an occluded estimate).
_OCCLUDED_ESTIMATE_FORMAT_ID = 3.0


def has_legacy_hidden_points(labels: Optional[sio.Labels]) -> bool:
    """Whether ``labels`` hold an old file's points as stored (stale hidden points).

    True when sleap-io reports (``Labels.source_format_id``) that the labels come
    from an SLP file older than format 3.0. A sleap-io without that property clears
    such points on load, so there is nothing to do and this is False.
    """
    source = getattr(labels, "source_format_id", None) if labels is not None else None
    return source is not None and float(source) < _OCCLUDED_ESTIMATE_FORMAT_ID


def without_hidden_coordinates(inst: sio.Instance) -> sio.Instance:
    """A copy of ``inst`` whose hidden points have no coordinates (``inst`` is kept)."""
    out = copy.deepcopy(inst)
    hidden = ~np.asarray(out.points["visible"], dtype=bool)
    out.points["xy"][hidden] = np.nan
    return out


def clear_legacy_hidden_points(labels: Optional[sio.Labels]) -> int:
    """Read the points of labels from an old SLP file as sleap-nn 0.3 did, in place.

    Files older than SLP format 3.0 cannot mark a point as an occluded estimate: a
    hidden point's coordinates there are whatever was left behind when the node was
    hidden (the SLEAP GUI keeps the last position), not an estimate. sleap-io 0.9
    kept them in ``points["xy"]`` but hid them from ``Instance.numpy()`` and
    ``is_empty``, which is all sleap-nn 0.3 read. A sleap-io that loads old files
    with their points as stored would otherwise make training keep instances whose
    nodes are all hidden and supervise hidden nodes at their stale positions, and
    evaluation score ground truth there.

    This calls sleap-io's ``Labels.clean_legacy_points()`` (hidden points lose their
    coordinates, visible points without coordinates become hidden), which acts only
    on labels from a file older than format 3.0; labels from a format 3.0 file, or
    built in memory, are left alone. With a sleap-io that has no such method, old
    files are already cleaned on load and this does nothing.

    Args:
        labels: Labels as loaded.

    Returns:
        The number of points changed.
    """
    clean = getattr(labels, "clean_legacy_points", None)
    if clean is None or not has_legacy_hidden_points(labels):
        return 0
    changed = int(clean() or 0)
    if changed:
        logger.info(
            f"Read {changed} point(s) of labels from an SLP file older than format "
            f"{_OCCLUDED_ESTIMATE_FORMAT_ID:g} as sleap-io 0.9 did: hidden points "
            "without their stored coordinates (such files cannot mark occluded "
            "estimates)."
        )
    return changed


def located_points(inst: sio.Instance) -> np.ndarray:
    """Return an instance's labeled points that have coordinates, ``(n_nodes, 2)``.

    Crop sizes, crop boxes and centroids come from these, whether or not occluded
    estimates are supervised, so an occluded target is not cropped away.
    """
    return inst.numpy(invisible_as_nan=False)


def process_lf(
    instances_list: List[sio.Instance],
    img: np.ndarray,
    frame_idx: int,
    video_idx: int,
    max_instances: int,
    user_instances_only: bool = True,
    supervise_occluded: bool = True,
    return_instances: bool = False,
) -> Union[Optional[Dict[str, Any]], Tuple[Optional[Dict[str, Any]], List]]:
    """Get sample dict from `sio.LabeledFrame`.

    Args:
        instances_list: List of `sio.Instance` objects.
        img: Input image.
        frame_idx: Frame index of the given lf.
        video_idx: Video index of the given lf.
        max_instances: Maximum number of instances that could occur in a single LabeledFrame.
        user_instances_only: True if filter labels only to user instances else False.
            Default: True.
        supervise_occluded: If True, labeled-but-not-visible nodes with coordinates
            are supervised at those coordinates (see `instance_points`).
        return_instances: If True, also return the `sio.Instance`s that survived
            filtering, in the order of the sample's ``instances`` rows, so callers
            that look up per-instance attributes (tracks, node weights) stay
            aligned.

    Returns:
        Dict with image, instancs, frame index, video index, original image size and
        number of instances, or `None` when no instance survives. With
        ``return_instances``, a tuple of that and the list of surviving instances.

    """
    # Filter to user instances
    if user_instances_only:
        user_instances = [inst for inst in instances_list if type(inst) is sio.Instance]
        if len(user_instances) > 0:
            instances_list = user_instances

    image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    img_height, img_width = image.shape[-2:]

    instances = []
    kept = []
    for inst in instances_list:
        # Skip instances with no labeled point that has coordinates.
        if inst.is_empty:
            continue
        # Sanity check: drop instances whose located points all fall outside the
        # original image frame (annotation errors), and set out-of-bounds
        # keypoints to NaN.
        if np.isnan(
            filter_oob_points(located_points(inst), img_height, img_width)
        ).all():
            continue
        pts = filter_oob_points(
            instance_points(inst, supervise_occluded), img_height, img_width
        )
        instances.append(pts)
        kept.append(inst)
    if len(instances) == 0:
        return (None, []) if return_instances else None
    instances = np.stack(instances, axis=0)

    # Add singleton time dimension for single frames.
    image = np.expand_dims(image, axis=0)  # (n_samples=1, C, H, W)
    instances = np.expand_dims(
        instances, axis=0
    )  # (n_samples=1, num_instances, num_nodes, 2)

    instances = torch.from_numpy(instances.astype("float32"))

    num_instances, nodes = instances.shape[1:3]

    # append with nans for broadcasting
    if max_instances != 1:
        nans = torch.full(
            (1, np.abs(max_instances - num_instances), nodes, 2), torch.nan
        )
        instances = torch.cat(
            [instances, nans], dim=1
        )  # (n_samples, max_instances, num_nodes, 2)

    ex = {
        "image": torch.from_numpy(image.copy()),
        "instances": instances,
        "video_idx": torch.tensor(video_idx, dtype=torch.int32),
        "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
        "orig_size": torch.Tensor([img_height, img_width]).unsqueeze(0),
        "num_instances": num_instances,
    }

    return (ex, kept) if return_instances else ex


def process_negative_lf(
    img: np.ndarray,
    frame_idx: int,
    video_idx: int,
    max_instances: int,
    num_nodes: int,
) -> Dict[str, Any]:
    """Get sample dict for a negative frame (no instances).

    Negative frames produce all-NaN instances and num_instances=0, resulting in
    all-zero confidence maps when processed downstream. This teaches the model not
    to hallucinate detections on backgrounds without animals.

    Args:
        img: Input image.
        frame_idx: Frame index in the video.
        video_idx: Video index.
        max_instances: Maximum number of instances across the dataset (for padding).
        num_nodes: Number of skeleton nodes.

    Returns:
        Dict with image, all-NaN instances, frame index, video index, original
        image size, and num_instances=0.
    """
    image = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    image = np.expand_dims(image, axis=0)  # (1, C, H, W)

    # All-NaN instances — will produce all-zero confidence maps
    pad_count = max(max_instances, 1)
    instances = torch.full((1, pad_count, num_nodes, 2), torch.nan)

    img_height, img_width = image.shape[-2:]

    return {
        "image": torch.from_numpy(image.copy()),
        "instances": instances,
        "video_idx": torch.tensor(video_idx, dtype=torch.int32),
        "frame_idx": torch.tensor(frame_idx, dtype=torch.int32),
        "orig_size": torch.Tensor([img_height, img_width]).unsqueeze(0),
        "num_instances": 0,
    }


class VideoReader(Thread):
    """Thread module for reading frames from sleap-io Video object.

    This module will load the frames from video and pushes them as Tensors into a buffer
    queue as a dictionary with (image, frame index, video index, (height, width))
    which are then batched and consumed during the inference process.

    Attributes:
        video: sleap_io.Video object that contains images that will be
                accessed through a torchdata DataPipe.
        frame_buffer: Frame buffer queue.
        frames: List of frames indices. If `None`, all frames in the video are used.
    """

    def __init__(
        self,
        video: sio.Video,
        frame_buffer: Queue,
        frames: Optional[list] = None,
    ):
        """Initialize attribute of the class."""
        super().__init__()
        self.video = video
        self.frame_buffer = frame_buffer
        self.frames = frames
        self._daemonic = True  # needs to be set to True for graceful stop; all threads should be killed when main thread is killed
        # Fail here, not in `run`, which logs read errors and stops quietly.
        check_video_readable(self.video, self.frames)
        if self.frames is None:
            # A frame-numbered HDF5 video reads by frame number, not position.
            self.frames = video_frame_numbers(self.video) or [
                x for x in range(0, len(self.video))
            ]

        # Close the backend
        self.video.close()
        self.backend_status = self.video.open_backend
        self.video.open_backend = False

        # Make a thread-local copy
        self.local_video_copy = deepcopy(self.video)

        # Set it to open the backend on first read
        self.local_video_copy.open_backend = True

    def total_len(self):
        """Returns the total number of frames in the video."""
        return len(self.frames)

    @property
    def max_height_and_width(self) -> Tuple[int, int]:
        """Return `(height, width)` of frames in the video."""
        return self.video.shape[1], self.video.shape[2]

    @classmethod
    def from_filename(
        cls,
        filename: str,
        queue_maxsize: int,
        frames: Optional[list] = None,
        dataset: Optional[str] = None,
        input_format: str = "channels_last",
    ):
        """Create VideoReader from a .slp filename."""
        video = sio.load_video(filename, dataset=dataset, input_format=input_format)
        frame_buffer = Queue(maxsize=queue_maxsize)
        return cls(video, frame_buffer, frames)

    @classmethod
    def from_video(
        cls,
        video: sio.Video,
        queue_maxsize: int,
        frames: Optional[list] = None,
    ):
        """Create VideoReader from a video object."""
        frame_buffer = Queue(maxsize=queue_maxsize)
        return cls(video, frame_buffer, frames)

    def run(self):
        """Adds frames to the buffer queue."""
        try:
            for idx in self.frames:
                img = self.local_video_copy[idx]
                img = np.transpose(img, (2, 0, 1))  # convert H,W,C to C,H,W
                img = np.expand_dims(img, axis=0)  # (1, C, H, W)

                self.frame_buffer.put(
                    {
                        "image": torch.from_numpy(img.copy()),
                        "frame_idx": torch.tensor(idx, dtype=torch.int32),
                        "video_idx": torch.tensor(0, dtype=torch.int32),
                        "orig_size": torch.Tensor(img.shape[-2:]).unsqueeze(0),
                    }
                )

        except Exception as e:
            logger.error(f"Error when reading video frame. Stopping video reader.\n{e}")

        finally:
            self.frame_buffer.put(
                {
                    "image": None,
                    "frame_idx": None,
                    "video_idx": None,
                    "orig_size": None,
                }
            )


class LabelsReader(Thread):
    """Thread module for reading images from sleap-io Labels object.

    This module will load the images from `.slp` files and pushes them as Tensors into a
    buffer queue as a dictionary with (image, frame index, video index, (height, width))
    which are then batched and consumed during the inference process.

    Attributes:
        labels: sleap_io.Labels object that contains LabeledFrames that will be
                accessed through a torchdata DataPipe.
        frame_buffer: Frame buffer queue.
        instances_key: If `True`, then instances are appended to the output dictionary.
        only_labeled_frames: (bool) `True` if inference should be run only on user-labeled frames. Default: `False`.
        only_suggested_frames: (bool) `True` if inference should be run only on unlabeled suggested frames. Default: `False`.
        frames: Optional 0-indexed *positions* to keep from the (possibly
            already `only_*`/`exclude_*`-filtered) labeled-frames list, in
            file order -- e.g. `[0, 1, 2]` keeps the first three labeled
            frames. NOT a filter on `LabeledFrame.frame_idx` values: for a
            `.pkg.slp` with embedded, non-contiguously-sampled frames,
            `frame_idx` is typically NOT sequential, so a `frame_idx`-range
            filter would silently match the wrong (often near-empty)
            subset. Positions beyond the list's length are dropped with a
            logged warning rather than silently ignored.
    """

    def __init__(
        self,
        labels: sio.Labels,
        frame_buffer: Queue,
        instances_key: bool = False,
        only_labeled_frames: bool = False,
        only_suggested_frames: bool = False,
        exclude_user_labeled: bool = False,
        only_predicted_frames: bool = False,
        frames: Optional[List[int]] = None,
    ):
        """Initialize attribute of the class."""
        super().__init__()
        self.labels = labels
        self.frame_buffer = frame_buffer
        self.instances_key = instances_key
        self.max_instances = get_max_instances(self.labels)

        self._daemonic = True  # needs to be set to True for graceful stop; all threads should be killed when main thread is killed

        self.only_labeled_frames = only_labeled_frames
        self.only_suggested_frames = only_suggested_frames
        self.exclude_user_labeled = exclude_user_labeled
        self.only_predicted_frames = only_predicted_frames

        # Filter to only user labeled instances
        if self.only_labeled_frames:
            self.filtered_lfs = []
            for lf in self.labels:
                if lf.user_instances is not None and len(lf.user_instances) > 0:
                    lf.instances = lf.user_instances
                    self.filtered_lfs.append(lf)

        # Filter to only unlabeled suggested instances
        elif self.only_suggested_frames:
            self.filtered_lfs = []
            for suggestion in self.labels.suggestions:
                lf = self.labels.find(suggestion.video, suggestion.frame_idx)
                if len(lf) == 0 or not lf[0].has_user_instances:
                    new_lf = sio.LabeledFrame(
                        video=suggestion.video, frame_idx=suggestion.frame_idx
                    )
                    self.filtered_lfs.append(new_lf)

        # Filter out user labeled frames
        elif self.exclude_user_labeled:
            self.filtered_lfs = []
            for lf in self.labels:
                if not lf.has_user_instances:
                    self.filtered_lfs.append(lf)

        # Filter to only predicted frames
        elif self.only_predicted_frames:
            self.filtered_lfs = []
            for lf in self.labels:
                if lf.has_predicted_instances:
                    self.filtered_lfs.append(lf)

        else:
            self.filtered_lfs = [lf for lf in self.labels]

        if frames is not None:
            n = len(self.filtered_lfs)
            positions = set(frames)
            out_of_range = sorted(p for p in positions if p < 0 or p >= n)
            if out_of_range:
                logger.warning(
                    f"LabelsReader: {len(out_of_range)} requested frame "
                    f"position(s) out of range for {n} labeled frame(s) "
                    f"(after any only_*/exclude_* filtering) and will be "
                    f"skipped: {out_of_range}"
                )
            self.filtered_lfs = [
                lf for i, lf in enumerate(self.filtered_lfs) if i in positions
            ]

        # Close the backend
        self.local_video_copy = []
        for video in self.labels.videos:
            video.close()
            self.backend_status = video.open_backend
            video.open_backend = False

            # make a thread-local copy
            self.local_video_copy.append(deepcopy(video))

            # Set it to open the backend on first read
            self.local_video_copy[-1].open_backend = True

    def total_len(self):
        """Returns the total number of frames in the video."""
        return len(self.filtered_lfs)

    @property
    def max_height_and_width(self) -> Tuple[int, int]:
        """Return `(height, width)` of frames in the video."""
        return max(video.shape[1] for video in self.labels.videos), max(
            video.shape[2] for video in self.labels.videos
        )

    @classmethod
    def from_filename(
        cls,
        filename: str,
        queue_maxsize: int,
        instances_key: bool = False,
        only_labeled_frames: bool = False,
        only_suggested_frames: bool = False,
        exclude_user_labeled: bool = False,
        only_predicted_frames: bool = False,
    ):
        """Create LabelsReader from a .slp filename."""
        labels = sio.load_slp(filename)
        clear_legacy_hidden_points(labels)
        frame_buffer = Queue(maxsize=queue_maxsize)
        return cls(
            labels,
            frame_buffer,
            instances_key,
            only_labeled_frames,
            only_suggested_frames,
            exclude_user_labeled,
            only_predicted_frames,
        )

    def run(self):
        """Adds frames to the buffer queue."""
        try:
            for lf in self.filtered_lfs:
                video_idx = self.labels.videos.index(lf.video)
                img = self.local_video_copy[video_idx][lf.frame_idx]
                img = np.transpose(img, (2, 0, 1))  # convert H,W,C to C,H,W
                img = np.expand_dims(img, axis=0)  # (1, C, H, W)

                sample = {
                    "image": torch.from_numpy(img.copy()),
                    "frame_idx": torch.tensor(lf.frame_idx, dtype=torch.int32),
                    "video_idx": torch.tensor(video_idx, dtype=torch.int32),
                    "orig_size": torch.Tensor(img.shape[-2:]).unsqueeze(0),
                }

                if self.instances_key:
                    instances = []
                    for inst in lf:
                        if not inst.is_empty:
                            instances.append(located_points(inst))
                    if len(instances) == 0:
                        continue
                    instances = np.stack(instances, axis=0)

                    # Add singleton time dimension for single frames.
                    instances = np.expand_dims(
                        instances, axis=0
                    )  # (n_samples=1, num_instances, num_nodes, 2)

                    instances = torch.from_numpy(instances.astype("float32"))

                    num_instances, nodes = instances.shape[1:3]

                    # append with nans for broadcasting
                    if self.max_instances != 1:
                        nans = torch.full(
                            (1, np.abs(self.max_instances - num_instances), nodes, 2),
                            torch.nan,
                        )
                        instances = torch.cat(
                            [instances, nans], dim=1
                        )  # (n_samples, max_instances, num_nodes, 2)

                    sample["instances"] = instances

                self.frame_buffer.put(sample)

        except Exception as e:
            logger.error(
                f"Error when reading labelled frame. Stopping labels reader.\n{e}"
            )

        finally:
            self.frame_buffer.put(
                {
                    "image": None,
                    "frame_idx": None,
                    "video_idx": None,
                    "orig_size": None,
                }
            )
