"""``LabelsProvider`` keeps few video readers open, however many videos it reads.

Every open reader of a video file holds a decoder (tens of MB and a set of threads for
H.264), so one or two per video exhausts the memory on a project with hundreds of
videos (#965).
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
import sleap_io as sio
from sleap_io.io import video_reading

from sleap_nn.inference import providers
from sleap_nn.inference.providers import FrameFit, LabelsProvider

VIDEO = Path(__file__).resolve().parents[1] / "assets" / "datasets" / "small_robot.mp4"
N_VIDEOS = 20
FRAMES_PER_VIDEO = 3


class _ReaderCount:
    """Counts the video readers sleap-io has open, and the most at any moment."""

    def __init__(self):
        self.open = 0
        self.peak = 0
        self.lock = threading.Lock()

    def track(self, reader):
        """Wrap ``reader`` so that it counts as open until it is closed or dropped."""
        return _CountedReader(reader, self)

    def add(self, n: int):
        with self.lock:
            self.open += n
            self.peak = max(self.peak, self.open)


class _CountedReader:
    """A video reader (OpenCV or imageio) that reports to a ``_ReaderCount``."""

    def __init__(self, reader, count: _ReaderCount):
        self._reader = reader
        self._count = count
        self._is_open = True
        count.add(1)

    def __getattr__(self, name):
        reader = self.__dict__["_reader"]
        attr = getattr(reader, name)  # Before "closing": OpenCV has no `close`.
        if name in ("close", "release"):
            return lambda: (self._closed(), attr())[1]
        return attr

    def _closed(self):
        if self._is_open:
            self._is_open = False
            self._count.add(-1)

    def __del__(self):
        self._closed()


@pytest.fixture(params=["opencv", "pyav"])
def readers(request, monkeypatch) -> _ReaderCount:
    """Count the readers opened in the test, for each video plugin."""
    if request.param == "pyav":
        pytest.importorskip("av")
    monkeypatch.setattr(video_reading, "_default_video_plugin", request.param)
    count = _ReaderCount()
    open_cv2 = video_reading.cv2.VideoCapture
    open_imageio = video_reading.MediaVideo._imopen
    monkeypatch.setattr(
        video_reading.cv2, "VideoCapture", lambda *a: count.track(open_cv2(*a))
    )
    monkeypatch.setattr(
        video_reading.MediaVideo,
        "_imopen",
        lambda self: count.track(open_imageio(self)),
    )
    return count


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    """A ``.slp`` of many videos, its suggestions going round all of them in turn.

    Each video is suggested other frames, so frames read from the wrong video differ.
    """
    root = tmp_path_factory.mktemp("many_videos")
    videos = []
    for i in range(N_VIDEOS):
        path = root / f"video_{i:02d}.mp4"
        shutil.copy(VIDEO, path)
        videos.append(sio.load_video(str(path)))
    suggestions = [
        sio.SuggestionFrame(video=video, frame_idx=i + 25 * k)
        for k in range(FRAMES_PER_VIDEO)
        for i, video in enumerate(videos)
    ]
    labels = sio.Labels(
        videos=videos,
        skeletons=[sio.Skeleton(nodes=["n0"])],
        suggestions=suggestions,
    )
    path = root / "project.slp"
    labels.save(str(path))
    for video in videos:
        video.close()
    return path


def _open_originals(provider: LabelsProvider) -> int:
    """How many of the provider's own videos (not its private copies) have a reader."""
    return sum(v.backend._open_reader is not None for v in provider.videos)


def _expected_frames(project: Path) -> dict:
    """``{(video index, frame_idx): image}`` in the order of the suggestions."""
    labels = sio.load_slp(str(project))
    video = sio.load_video(str(VIDEO))
    return {
        (labels.videos.index(s.video), s.frame_idx): video[s.frame_idx]
        for s in labels.suggestions
    }


def _read(provider: LabelsProvider) -> list:
    """``[((video index, frame_idx), image)]`` as the provider yields them."""
    frames = []
    for batch in provider:
        assert _open_originals(provider) == 0
        keys = zip(batch.video_indices.tolist(), batch.frame_indices.tolist())
        frames.extend(zip(keys, batch.images))
    return frames


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "interleaved"])
def test_few_readers_open_at_a_time(readers, project, grouped):
    """Reading many videos keeps few readers open, and yields the same frames."""
    expected = _expected_frames(project)
    readers.peak = readers.open

    provider = LabelsProvider(
        labels=str(project),
        batch_size=2,
        only_suggested_frames=True,
        group_by_shape=grouped,
    )
    before = readers.open
    frames = _read(provider)

    assert readers.open == before
    # Frames in video order need one reader; any other order has a bound.
    limit = 1 if grouped else providers._MAX_OPEN_COPIES
    assert readers.peak - before <= limit

    if grouped:  # What `Predictor.predict` does to its output.
        frames.sort(key=lambda frame: provider.source_positions[frame[0]])
    assert [key for key, _ in frames] == list(expected)
    for key, image in frames:
        np.testing.assert_array_equal(image, expected[key])


@pytest.mark.parametrize("fit", [None, FrameFit(64, 64)], ids=["full_size", "fitted"])
def test_readers_close_on_early_exit_and_error(readers, project, monkeypatch, fit):
    """The private copies are closed however the prefetch thread ends."""
    provider = LabelsProvider(
        labels=str(project), batch_size=2, only_suggested_frames=True, fit=fit
    )
    before = readers.open

    batches = iter(provider)
    next(batches)
    assert readers.open > before  # Suggestions alternate between videos.
    batches.close()
    assert readers.open == before

    make_batch = LabelsProvider._make_batch

    def fail_on_third_video(self, chunk, *args, **kwargs):
        if chunk[0].video is self.videos[2]:
            raise RuntimeError("simulated decode failure")
        return make_batch(self, chunk, *args, **kwargs)

    monkeypatch.setattr(LabelsProvider, "_make_batch", fail_on_third_video)
    with pytest.raises(RuntimeError, match="simulated decode failure"):
        list(provider)
    assert readers.open == before
    assert readers.peak - before <= providers._MAX_OPEN_COPIES


def test_private_copy_leaves_no_reader_open(readers, project):
    """Copying a video keeps its backend, knows its shape and opens no reader on it."""
    recorded, unrecorded, recolored, in_use = sio.load_slp(str(project)).videos[:4]
    for key in ("shape", "fps"):  # Older labels files do not record them.
        del unrecorded.backend_metadata[key]
    recolored.grayscale = True
    in_use[0]
    n_open = readers.open

    n_frames, height, width, channels = recorded.backend_metadata["shape"]
    fps = recorded.backend_metadata["fps"]
    for video in (recorded, unrecorded, recolored, in_use):
        backend, reader = video.backend, video.backend._open_reader
        assert providers._recorded_frame_hw(video) == (height, width)
        copy = providers._clone_video_for_prefetch(video)
        assert video.backend is backend
        assert backend._open_reader is reader
        assert copy.backend is None
        assert copy.shape == (
            (n_frames, height, width, 1 if video is recolored else channels)
        )
        assert copy.fps == pytest.approx(fps)
    assert readers.open == n_open == 1
