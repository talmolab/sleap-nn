"""``LabelsProvider`` keeps few video readers open, however many videos it reads.

Every open reader of a video file holds a decoder (tens of MB and a set of threads for
H.264), so one or two per video exhausts the memory on a project with hundreds of
videos (#965).
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
from sleap_io.io import video_reading

from sleap_nn.inference import providers
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.predictor import Predictor
from sleap_nn.inference.providers import FrameFit, LabelsProvider

VIDEO = Path(__file__).resolve().parents[1] / "assets" / "datasets" / "small_robot.mp4"
N_VIDEOS = 20
FRAMES_PER_VIDEO = 3


class _ReaderCount:
    """Counts the video readers sleap-io opens, has open, and has open at most."""

    def __init__(self):
        self.opened = 0
        self.open = 0
        self.peak = 0
        self.lock = threading.Lock()

    def track(self, reader):
        """Wrap ``reader`` so that it counts as open until it is closed.

        Dropping it does not count: that would hide a reader nobody closes.
        """
        with self.lock:
            self.opened += 1
            self.open += 1
            self.peak = max(self.peak, self.open)
        return _CountedReader(reader, self)

    def closed(self):
        with self.lock:
            self.open -= 1


class _CountedReader:
    """A video reader (OpenCV or imageio) that reports to a ``_ReaderCount``."""

    def __init__(self, reader, count: _ReaderCount):
        self._reader = reader
        self._count = count
        self._is_open = True

    def __getattr__(self, name):
        reader = self.__dict__["_reader"]
        attr = getattr(reader, name)  # Raises for the `close` OpenCV does not have.
        return self._close if name in ("close", "release") else attr

    def _close(self):
        (getattr(self._reader, "close", None) or self._reader.release)()
        if self._is_open:
            self._is_open = False
            self._count.closed()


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
    frames = {
        (labels.videos.index(s.video), s.frame_idx): video[s.frame_idx]
        for s in labels.suggestions
    }
    video.close()
    return frames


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

    provider = LabelsProvider(
        labels=str(project),
        batch_size=2,
        only_suggested_frames=True,
        group_by_shape=grouped,
    )
    readers.opened = readers.peak = 0
    assert readers.open == 0
    frames = _read(provider)

    assert readers.open == 0
    # Frames in video order need one reader; any other order has a bound.
    assert 0 < readers.peak <= (1 if grouped else providers._MAX_OPEN_COPIES)
    if grouped:
        assert readers.opened == N_VIDEOS

    if grouped:  # What `Predictor.predict` does to its output.
        frames.sort(key=lambda frame: provider.source_positions[frame[0]])
    assert [key for key, _ in frames] == list(expected)
    for key, image in frames:
        np.testing.assert_array_equal(image, expected[key])


class _FittedMeanLayer:
    """A stand-in detector: one point per frame, at ``x`` = the fitted frame's mean."""

    def predict(self, image, frame_scales=None, frame_sizes=None) -> Outputs:
        means = torch.as_tensor(np.asarray(image)).float().mean(dim=(1, 2, 3))
        points = torch.stack([means, torch.zeros_like(means)], dim=-1)
        return Outputs(
            pred_keypoints=points[:, None, None],
            pred_peak_values=torch.ones(len(means), 1, 1),
            instance_scores=torch.ones(len(means), 1),
        )


def test_fitted_frames_open_each_video_once(readers, project, monkeypatch):
    """``Predictor.predict`` reads fitted frames by video, and restores their order."""
    fit = FrameFit(64, 64)
    video = sio.load_video(str(VIDEO))
    labels = sio.load_slp(str(project))
    labels.labeled_frames = [
        sio.LabeledFrame(video=s.video, frame_idx=s.frame_idx)
        for s in labels.suggestions
    ]
    expected = [
        (labels.videos.index(lf.video), lf.frame_idx) for lf in labels.labeled_frames
    ]
    means = [fit.read(video, frame_idx)[0].mean() for _, frame_idx in expected]
    video.close()
    readers.opened = readers.peak = 0

    threads = set()
    video_for = providers._PrefetchCopies.video_for

    def spy(self, lf):
        threads.add(threading.get_ident())
        # Checked before reading: two threads reading one video abort the process.
        assert len(threads) == 1, "the copies are read from several threads"
        return video_for(self, lf)

    monkeypatch.setattr(providers._PrefetchCopies, "video_for", spy)
    # One thread reads the copies, however many `_fit_workers` would allow.
    monkeypatch.setattr(LabelsProvider, "_fit_workers", lambda self: 8)
    monkeypatch.setattr(Predictor, "_frame_fit", lambda self: fit)
    out = Predictor(layer=_FittedMeanLayer(), batch_size=4).predict(
        labels, skeleton=labels.skeletons[0]
    )

    assert readers.opened == N_VIDEOS
    assert (readers.peak, readers.open) == (1, 0)
    assert [(out.videos.index(lf.video), lf.frame_idx) for lf in out] == expected
    np.testing.assert_allclose([lf[0].numpy()[0, 0] for lf in out], means, rtol=1e-5)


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


def test_video_shape_of_a_backend_without_close():
    """A stand-in backend that cannot be closed still reports its shape and fps."""
    backend = SimpleNamespace(shape=(5, 40, 60, 3), fps=10.0)
    video = SimpleNamespace(backend=backend, shape=backend.shape, backend_metadata={})
    assert providers._recorded_frame_hw(video) == (40, 60)
    assert providers._shape_and_fps(video) == ((5, 40, 60, 3), 10.0)
