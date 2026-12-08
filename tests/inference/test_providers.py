"""Tests for ``VideoProvider`` + ``LabelsProvider`` + ``IncrementalLabelsWriter``.

The ``NumpyProvider`` + ``Provider`` protocol live in
``test_predictor_new.py``. This file covers the file-backed providers
and the streaming writer.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import sleap_io as sio
import torch

from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.predictor import Predictor
from sleap_nn.inference.providers import LabelsProvider, VideoProvider
from sleap_nn.inference.writer import IncrementalLabelsWriter

DATA_ROOT = Path(__file__).resolve().parents[1] / "assets" / "datasets"
VIDEO = DATA_ROOT / "centered_pair_small.mp4"
LABELS = DATA_ROOT / "minimal_instance.pkg.slp"


# ─────────────────────────────────────────────────────────────────────────
# VideoProvider
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not VIDEO.exists(), reason="test video not present")
def test_video_provider_yields_frames_in_batches():
    """A 8-frame slice + batch_size=4 → 2 batches with frame indices 0..7."""
    provider = VideoProvider(video=str(VIDEO), batch_size=4, frames=list(range(8)))
    assert len(provider) == 2
    assert hasattr(provider, "__iter__") and hasattr(provider, "__len__")
    batches = list(provider)
    assert len(batches) == 2
    assert batches[0].images.shape[0] == 4
    assert batches[1].images.shape[0] == 4
    np.testing.assert_array_equal(batches[0].frame_indices, [0, 1, 2, 3])
    np.testing.assert_array_equal(batches[1].frame_indices, [4, 5, 6, 7])
    # video_idx is constant 0 (single source)
    assert (batches[0].video_indices == 0).all()


@pytest.mark.parametrize("frames", [None, [0, 1, 2]])
def test_video_provider_undecodable_video_raises(tmp_path, frames):
    """A video sleap-io can't decode reports 0 frames: raise, don't yield nothing."""
    path = tmp_path / "undecodable.mp4"
    path.write_bytes(b"this is not a video")
    with pytest.raises(ValueError, match="it reports no frames"):
        VideoProvider(video=str(path), frames=frames)

    # An explicitly empty frame list asks for nothing, so there is nothing to check.
    assert len(VideoProvider(video=str(path), frames=[])) == 0


@pytest.mark.skipif(not VIDEO.exists(), reason="test video not present")
def test_video_provider_uneven_last_batch():
    """5 frames + batch=3 → batches of sizes 3 + 2."""
    provider = VideoProvider(video=str(VIDEO), batch_size=3, frames=list(range(5)))
    sizes = [b.images.shape[0] for b in provider]
    assert sizes == [3, 2]


@pytest.mark.skipif(not VIDEO.exists(), reason="test video not present")
def test_video_provider_frames_out_of_range_warns():
    """Out-of-range ``--frames`` indices are dropped with a logged warning.

    Regression: a raw video source (unlike a `.slp`) has an exactly known
    frame count, so an out-of-range index used to reach ``video[i]`` inside
    the read loop and abort the entire remaining stream with a bare
    ``IndexError`` -- not just the requested frames after the bad one, but
    every batch, since the eager prefetch thread propagates the exception as
    a fatal producer error. This must instead behave like
    ``LabelsProvider``: warn once and skip only the bad indices.
    """
    from loguru import logger

    n_frames = len(sio.Video(str(VIDEO)))
    out_of_range = [n_frames, n_frames + 5]
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        provider = VideoProvider(
            video=str(VIDEO), batch_size=4, frames=[0, 1, *out_of_range, 2]
        )
        batches = list(provider)
    finally:
        logger.remove(sink_id)

    assert len(messages) == 1
    assert "out of range" in messages[0]
    assert str(out_of_range) in messages[0]
    frame_indices = np.concatenate([b.frame_indices for b in batches])
    np.testing.assert_array_equal(frame_indices, [0, 1, 2])


# ─────────────────────────────────────────────────────────────────────────
# LabelsProvider
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not LABELS.exists(), reason="test labels file not present")
def test_labels_provider_yields_instances():
    """Labels provider attaches GT instances to each batch."""
    provider = LabelsProvider(labels=str(LABELS), batch_size=4)
    assert len(provider) >= 1
    assert hasattr(provider, "__iter__") and hasattr(provider, "__len__")
    batch = next(iter(provider))
    # GT instances are populated.
    assert batch.instances is not None
    assert batch.instances.ndim == 4  # (B, max_inst, n_nodes, 2)
    # Frame indices are the labeled frames' actual indices.
    assert batch.frame_indices is not None
    # Images are the labeled frames.
    assert batch.images.shape[0] == batch.instances.shape[0]


def test_labels_provider_only_labeled_and_exclude_user_labeled_mutually_exclusive():
    """``only_labeled_frames=True`` + ``exclude_user_labeled=True`` raises."""
    import sleap_io as sio

    labels = sio.Labels(videos=[], skeletons=[], labeled_frames=[])
    with pytest.raises(ValueError, match="mutually exclusive"):
        LabelsProvider(
            labels=labels,
            only_labeled_frames=True,
            exclude_user_labeled=True,
        )


def test_labels_provider_exclude_user_labeled_drops_user_frames():
    """``exclude_user_labeled=True`` drops frames with user instances."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")
    user_inst = sio.Instance.from_numpy(
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), skeleton=skel
    )
    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        skeleton=skel,
        score=0.9,
    )
    lf_user = sio.LabeledFrame(video=video, frame_idx=0, instances=[user_inst])
    lf_pred = sio.LabeledFrame(video=video, frame_idx=1, instances=[pred_inst])
    labels = sio.Labels(
        videos=[video], skeletons=[skel], labeled_frames=[lf_user, lf_pred]
    )

    provider = LabelsProvider(
        labels=labels, exclude_user_labeled=True, only_labeled_frames=False
    )
    assert len(provider._labeled_frames) == 1
    assert provider._labeled_frames[0].frame_idx == 1


def test_labels_provider_only_predicted_frames_keeps_only_predicted():
    """``only_predicted_frames=True`` keeps only frames with predicted instances."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")
    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        skeleton=skel,
        score=0.9,
    )
    lf_empty = sio.LabeledFrame(video=video, frame_idx=0, instances=[])
    lf_pred = sio.LabeledFrame(video=video, frame_idx=1, instances=[pred_inst])
    labels = sio.Labels(
        videos=[video], skeletons=[skel], labeled_frames=[lf_empty, lf_pred]
    )

    provider = LabelsProvider(
        labels=labels, only_predicted_frames=True, only_labeled_frames=False
    )
    assert [lf.frame_idx for lf in provider._labeled_frames] == [1]


def _scattered_frame_idx_labels():
    """3 labeled frames with non-sequential ``frame_idx`` values.

    Mirrors a real cluster-sampled `.pkg.slp` training package (e.g.
    berman_flies' `train.pkg.slp`, whose embedded frames' `frame_idx` values
    are scattered like `[8, 1064, 1198, ...]`, not `0, 1, 2, ...`).
    """
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")
    lfs = [
        sio.LabeledFrame(video=video, frame_idx=fidx, instances=[])
        for fidx in (50, 5, 900)
    ]
    return sio.Labels(videos=[video], skeletons=[skel], labeled_frames=lfs)


def test_labels_provider_frames_selects_positionally_not_by_frame_idx_value():
    """``frames`` keeps list *positions*, not matching `LabeledFrame.frame_idx`.

    Regression: `--frames` used to be silently ignored entirely for `.slp`
    sources. The fix must NOT filter by `frame_idx` value -- for a
    `.pkg.slp` with non-contiguously-sampled embedded frames, `frame_idx`
    is typically scattered (not sequential), so a value-based filter would
    silently match the wrong (often near-empty) subset. `frames=[0, 2]`
    must keep the 1st and 3rd labeled frames in file order (`frame_idx`
    50 and 900), NOT frames whose `frame_idx` equals 0 or 2 (neither of
    which exist here).
    """
    labels = _scattered_frame_idx_labels()
    provider = LabelsProvider(labels=labels, frames=[0, 2])
    assert [lf.frame_idx for lf in provider._labeled_frames] == [50, 900]


def test_labels_provider_frames_out_of_range_warns():
    """Out-of-range ``frames`` positions are dropped with a logged warning."""
    from loguru import logger

    labels = _scattered_frame_idx_labels()
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        provider = LabelsProvider(labels=labels, frames=[0, 5, 6])
    finally:
        logger.remove(sink_id)

    assert [lf.frame_idx for lf in provider._labeled_frames] == [50]
    assert len(messages) == 1
    assert "out of range" in messages[0]
    assert "[5, 6]" in messages[0]


@pytest.mark.skipif(not VIDEO.exists(), reason="test video not present")
def test_labels_provider_skips_unreadable_frame_and_warns():
    """A frame that can't be read (``IndexError``) is skipped, not fatal.

    Regression: the legacy ``VideoReader``/``LabelsReader`` threads have no
    per-frame guard around pixel reads, so a single unreadable frame (e.g. a
    placeholder synthesized by ``_scope_labels_to_video`` for a ``--frames``
    index that isn't actually in the video) would abort the entire remaining
    stream. ``LabelsProvider`` must instead skip just that frame, keep
    reading the rest, and warn once with the skipped index/indices.
    """
    import sleap_io as sio
    from loguru import logger

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.load_video(str(VIDEO))
    lfs = [
        sio.LabeledFrame(video=video, frame_idx=0, instances=[]),
        sio.LabeledFrame(video=video, frame_idx=999_999, instances=[]),
        sio.LabeledFrame(video=video, frame_idx=1, instances=[]),
    ]
    labels = sio.Labels(videos=[video], skeletons=[skel], labeled_frames=lfs)

    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        batches = list(LabelsProvider(labels=labels, batch_size=4))
    finally:
        logger.remove(sink_id)

    read_frame_idxs = sorted(int(i) for b in batches for i in b.frame_indices)
    assert read_frame_idxs == [0, 1]

    assert len(messages) == 1
    assert "could not be read" in messages[0]
    assert "999999" in messages[0]


def test_labels_provider_only_suggested_frames_yields_unlabeled_suggestions():
    """``only_suggested_frames=True`` yields unlabeled suggestions only."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")
    user_inst = sio.Instance.from_numpy(
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), skeleton=skel
    )
    lf_with_user = sio.LabeledFrame(video=video, frame_idx=2, instances=[user_inst])
    labels = sio.Labels(
        videos=[video],
        skeletons=[skel],
        labeled_frames=[lf_with_user],
        suggestions=[
            sio.SuggestionFrame(video=video, frame_idx=2),  # already user-labeled
            sio.SuggestionFrame(video=video, frame_idx=5),  # unlabeled
        ],
    )

    provider = LabelsProvider(
        labels=labels, only_suggested_frames=True, only_labeled_frames=False
    )
    # Only the unlabeled suggestion (frame_idx=5) survives.
    assert [lf.frame_idx for lf in provider._labeled_frames] == [5]
    # The yielded LabeledFrame is fresh + empty.
    assert len(provider._labeled_frames[0].instances) == 0


def _build_priority_test_labels():
    """Labels fixture exercising every ``only_*``/``exclude_*`` filter mode.

    - frame 0: a user instance only.
    - frame 1: a predicted instance only.
    - frame 2: no instances.
    - suggestions: frame_idx=0 (already user-labeled) and frame_idx=3
      (unlabeled -- the only one ``only_suggested_frames`` should keep).
    """
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")
    user_inst = sio.Instance.from_numpy(
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), skeleton=skel
    )
    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        skeleton=skel,
        score=0.9,
    )
    lf_user = sio.LabeledFrame(video=video, frame_idx=0, instances=[user_inst])
    lf_pred = sio.LabeledFrame(video=video, frame_idx=1, instances=[pred_inst])
    lf_empty = sio.LabeledFrame(video=video, frame_idx=2, instances=[])
    return sio.Labels(
        videos=[video],
        skeletons=[skel],
        labeled_frames=[lf_user, lf_pred, lf_empty],
        suggestions=[
            sio.SuggestionFrame(video=video, frame_idx=0),  # already user-labeled
            sio.SuggestionFrame(video=video, frame_idx=3),  # unlabeled
        ],
    )


@pytest.mark.parametrize(
    "flags, expected_frame_idxs",
    [
        # only_labeled_frames wins over every other flag (legacy priority #1).
        (
            dict(only_labeled_frames=True, only_suggested_frames=True),
            [0],
        ),
        # only_suggested_frames wins over exclude_user_labeled (priority #2).
        (
            dict(
                only_labeled_frames=False,
                only_suggested_frames=True,
                exclude_user_labeled=True,
            ),
            [3],
        ),
        # only_suggested_frames wins over only_predicted_frames (priority #2).
        (
            dict(
                only_labeled_frames=False,
                only_suggested_frames=True,
                only_predicted_frames=True,
            ),
            [3],
        ),
        # exclude_user_labeled wins over only_predicted_frames (priority #3) --
        # previously unguarded and silently reversed vs. legacy.
        (
            dict(
                only_labeled_frames=False,
                exclude_user_labeled=True,
                only_predicted_frames=True,
            ),
            [1, 2],
        ),
    ],
)
def test_labels_provider_filter_priority_matches_legacy_order(
    flags, expected_frame_idxs
):
    """Multi-flag combinations resolve in the same priority order as legacy.

    Legacy ``LabelsReader`` (data/providers.py) priority: ``only_labeled_frames
    > only_suggested_frames > exclude_user_labeled > only_predicted_frames``.
    """
    labels = _build_priority_test_labels()
    provider = LabelsProvider(labels=labels, **flags)
    assert [lf.frame_idx for lf in provider._labeled_frames] == expected_frame_idxs


def test_labels_provider_only_labeled_frames_defaults_false_like_legacy():
    """``only_labeled_frames`` defaults to ``False``, matching legacy ``LabelsReader``.

    Regression test: since ``only_labeled_frames`` is the highest-priority
    filter, a truthy default would silently override any other flag a caller
    sets without also passing ``only_labeled_frames=False`` explicitly --
    e.g. ``LabelsProvider(labels=labels, only_suggested_frames=True)`` would
    otherwise ignore ``only_suggested_frames`` and yield only user-labeled
    frames instead. ``Predictor._make_provider`` always passes this flag
    explicitly, so this only bites direct construction -- exactly the
    pattern this test exercises.
    """
    labels = _build_priority_test_labels()
    provider = LabelsProvider(labels=labels, only_suggested_frames=True)
    assert provider.only_labeled_frames is False
    assert [lf.frame_idx for lf in provider._labeled_frames] == [3]


def test_labels_provider_mixed_resolution_batches_by_shape(tmp_path):
    """Frames from videos of different shapes batch without crashing.

    A single ``.slp`` can span videos at different resolutions, so a fixed
    ``batch_size`` chunk can straddle a video boundary and mix ``.image``
    shapes — which used to crash ``np.stack`` with "all input arrays must
    have the same shape". The provider must instead close a batch at the
    resolution boundary, never drop or reorder a frame.
    """
    import imageio.v3 as iio
    import sleap_io as sio

    # Two single-image videos at different resolutions.
    p_small = tmp_path / "small.png"
    p_large = tmp_path / "large.png"
    iio.imwrite(p_small, np.zeros((10, 12, 3), dtype=np.uint8))
    iio.imwrite(p_large, np.zeros((14, 16, 3), dtype=np.uint8))
    v_small = sio.Video.from_filename(str(p_small))
    v_large = sio.Video.from_filename(str(p_large))

    skel = sio.Skeleton(nodes=["a", "b"])
    lf_small = sio.LabeledFrame(video=v_small, frame_idx=0)
    lf_large = sio.LabeledFrame(video=v_large, frame_idx=0)
    labels = sio.Labels(
        videos=[v_small, v_large],
        skeletons=[skel],
        labeled_frames=[lf_small, lf_large],
    )

    # batch_size=4 would put both frames in one chunk; the shape boundary
    # must split them into two single-frame batches instead of crashing.
    provider = LabelsProvider(labels=labels, batch_size=4, only_labeled_frames=False)
    batches = list(provider)

    # Two distinct shapes → two batches, each internally uniform.
    assert len(batches) == 2
    shapes = sorted(tuple(b.images.shape[1:]) for b in batches)
    assert shapes == [(10, 12, 1), (14, 16, 1)]
    # Every frame yielded exactly once, none reordered or dropped.
    assert sum(b.images.shape[0] for b in batches) == 2


# ─────────────────────────────────────────────────────────────────────────
# IncrementalLabelsWriter
# ─────────────────────────────────────────────────────────────────────────


def test_incremental_writer_atomic_rename(tmp_path):
    """``close()`` renames ``<path>.tmp`` → final path; no half-written file."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=[sio.Node(name=f"n{i}") for i in range(2)])
    out_path = tmp_path / "out.slp"
    writer = IncrementalLabelsWriter(
        path=str(out_path), skeleton=skel, write_interval=2
    )

    # Synthetic Outputs: 2 frames, 1 instance, 2 nodes.
    o1 = Outputs(
        pred_keypoints=torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]),
        pred_peak_values=torch.tensor([[[0.9, 0.9]]]),
        frame_indices=torch.tensor([0]),
        video_indices=torch.tensor([0]),
    )
    o2 = Outputs(
        pred_keypoints=torch.tensor([[[[5.0, 6.0], [7.0, 8.0]]]]),
        pred_peak_values=torch.tensor([[[0.9, 0.9]]]),
        frame_indices=torch.tensor([1]),
        video_indices=torch.tensor([0]),
    )

    with writer:
        writer.write(o1)
        writer.write(o2)

    assert out_path.exists()
    # Tmp file should NOT exist after close (atomic rename done).
    assert not writer.tmp_path.exists()
    # Loadable .slp.
    labels = sio.load_slp(str(out_path))
    assert len(labels.labeled_frames) == 2


def test_incremental_writer_close_is_idempotent(tmp_path):
    """Calling ``close()`` twice doesn't raise or rewrite."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=[sio.Node(name="n0")])
    writer = IncrementalLabelsWriter(path=str(tmp_path / "out.slp"), skeleton=skel)
    writer.write(
        Outputs(
            pred_keypoints=torch.tensor([[[[0.0, 0.0]]]]),
            pred_peak_values=torch.tensor([[[1.0]]]),
            frame_indices=torch.tensor([0]),
            video_indices=torch.tensor([0]),
        )
    )
    writer.close()
    writer.close()  # second call should be a no-op


def test_incremental_writer_write_after_close_raises(tmp_path):
    """Writing to a closed writer raises ``RuntimeError``."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=[sio.Node(name="n0")])
    writer = IncrementalLabelsWriter(path=str(tmp_path / "out.slp"), skeleton=skel)
    writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        writer.write(Outputs(pred_keypoints=torch.zeros(1, 1, 1, 2)))


# ─────────────────────────────────────────────────────────────────────────
# End-to-end: Predictor.predict_to_file
# ─────────────────────────────────────────────────────────────────────────


class _StubLayer:
    """Layer-shaped stub: returns a constant ``Outputs`` per batch."""

    def predict(self, image, **kwargs) -> Outputs:
        b = image.shape[0]
        return Outputs(
            pred_keypoints=torch.zeros(b, 1, 2, 2),
            pred_peak_values=torch.ones(b, 1, 2),
            instance_scores=torch.ones(b, 1) * 0.9,
        )


def test_predictor_predict_to_file_end_to_end(tmp_path):
    """``predict_to_file`` writes a saveable ``.slp`` from a stub layer."""
    import sleap_io as sio

    from sleap_nn.inference.providers import NumpyProvider

    skel = sio.Skeleton(nodes=[sio.Node(name="n0"), sio.Node(name="n1")])
    images = np.zeros((6, 1, 8, 8), dtype=np.float32)
    provider = NumpyProvider(images=images, batch_size=2)

    predictor = Predictor(layer=_StubLayer())
    out_path = tmp_path / "predictions.slp"
    written = predictor.predict_to_file(provider, path=str(out_path), skeleton=skel)
    assert Path(written).exists()
    labels = sio.load_slp(str(out_path))
    # 6 frames in / 2 per batch / 1 instance per frame → 6 LabeledFrames
    assert len(labels.labeled_frames) == 6


# ─────────────────────────────────────────────────────────────────────────
# LabelsProvider(group_by_shape=True) + Predictor order restore
# ─────────────────────────────────────────────────────────────────────────


def _interleaved_two_size_labels(tmp_path, n_per_video: int = 3):
    """Two image-list videos of different sizes, labeled frames interleaved.

    The layout of an image-list dataset whose GT file is shuffled: one
    ``sio.Video`` per image size, and consecutive labeled frames alternate sizes.
    """
    import imageio.v3 as iio

    videos = []
    for name, hw in (("small", (10, 12)), ("large", (14, 16))):
        paths = []
        for i in range(n_per_video):
            p = tmp_path / f"{name}_{i}.png"
            iio.imwrite(p, np.full((*hw, 3), i, dtype=np.uint8))
            paths.append(str(p))
        videos.append(sio.Video.from_filename(paths))
    lfs = [
        sio.LabeledFrame(video=videos[v], frame_idx=i)
        for i in range(n_per_video)
        for v in (0, 1)
    ]
    skel = sio.Skeleton(nodes=["n0", "n1"])
    return sio.Labels(videos=videos, skeletons=[skel], labeled_frames=lfs)


def test_labels_provider_group_by_shape_fills_batches(tmp_path):
    """Interleaved sizes batch one frame at a time unless grouped by size."""
    labels = _interleaved_two_size_labels(tmp_path)

    plain = list(LabelsProvider(labels=labels, batch_size=4, prefetch=False))
    assert [b.images.shape[0] for b in plain] == [1] * 6

    provider = LabelsProvider(
        labels=labels, batch_size=4, prefetch=False, group_by_shape=True
    )
    batches = list(provider)
    assert [b.images.shape[0] for b in batches] == [3, 3]
    # Each video's frames keep their order.
    for b in batches:
        assert b.frame_indices.tolist() == [0, 1, 2]
    # source_positions maps each yielded frame to its interleaved position.
    assert provider.source_positions == {
        (v, i): 2 * i + v for i in range(3) for v in (0, 1)
    }


def test_labels_provider_group_by_shape_noop_keeps_no_positions(tmp_path):
    """Already-grouped frames report no reordering."""
    labels = _interleaved_two_size_labels(tmp_path)
    labels.labeled_frames.sort(key=lambda lf: (labels.videos.index(lf.video),))
    provider = LabelsProvider(labels=labels, batch_size=4, group_by_shape=True)
    assert provider.source_positions is None


def test_predictor_predict_returns_frames_in_source_order(tmp_path):
    """``Predictor.predict`` batches by size but returns the source frame order."""
    labels = _interleaved_two_size_labels(tmp_path)
    source_order = [(labels.videos.index(lf.video), lf.frame_idx) for lf in labels]

    batch_sizes = []

    class _CountingStub(_StubLayer):
        def predict(self, image, **kwargs) -> Outputs:
            batch_sizes.append(image.shape[0])
            return super().predict(image, **kwargs)

    predictor = Predictor(layer=_CountingStub(), batch_size=4)
    out = predictor.predict(labels, skeleton=labels.skeletons[0])
    assert batch_sizes == [3, 3]
    assert [
        (out.videos.index(lf.video), lf.frame_idx) for lf in out.labeled_frames
    ] == source_order


def _gradient_jpeg(path, hw, seed=0):
    """A smooth RGB JPEG of ``hw``: reduced decode and resize then agree closely."""
    import imageio.v3 as iio

    h, w = hw
    yy, xx = np.mgrid[0:h, 0:w]
    phase = seed * 0.7
    img = np.stack(
        [
            127 + 120 * np.sin(xx / w * 3 + phase),
            127 + 120 * np.cos(yy / h * 2 + phase),
            127 + 120 * np.sin((xx + yy) / (h + w) * 4 + phase),
        ],
        axis=-1,
    ).astype(np.uint8)
    iio.imwrite(path, img, quality=95)
    return img


def test_frame_fit_downscale_leaves_at_least_the_fitted_size():
    """The largest of 8/4/2 whose reduced frame is still >= the fitted size."""
    from sleap_nn.inference.providers import FrameFit

    letterbox = FrameFit(704, 704)
    assert letterbox.downscale(6000, 4000) == 8  # fitted 704 x 470
    assert letterbox.downscale(1500, 1000) == 2
    assert letterbox.downscale(800, 600) == 1
    assert letterbox.downscale(300, 200) == 1  # upscaled: never reduced
    # Squash fits each axis on its own, so the larger ratio limits the decode.
    assert FrameFit(704, 704, "squash").downscale(6000, 4000) == 4


@pytest.mark.parametrize("resize_mode", ["letterbox", "squash"])
def test_frame_fit_read_matches_full_size_fit(tmp_path, resize_mode):
    """A reduced decode + CPU fit ~= the full frame through the layer's resize."""
    from sleap_nn.data.resizing import apply_sizematcher, apply_squash_resize
    from sleap_nn.inference.providers import FrameFit

    path = tmp_path / "big.jpg"
    _gradient_jpeg(path, (400, 640))
    video = sio.Video.from_filename([str(path)])
    fit = FrameFit(64, 64, resize_mode)
    assert fit.downscale(400, 640) > 1

    image, scale, size = fit.read(video, 0)
    assert size == (400, 640)
    assert image.shape == (3, 64, 64) and image.dtype == np.uint8

    full = torch.from_numpy(np.ascontiguousarray(video[0].transpose(2, 0, 1)))
    if resize_mode == "squash":
        ref, ref_xy = apply_squash_resize(full, 64, 64)
    else:
        ref, s = apply_sizematcher(full, 64, 64, warn=False)
        ref_xy = (s, s)
    np.testing.assert_allclose(scale, ref_xy, rtol=0.02)
    diff = np.abs(image.astype(np.float32) - ref.numpy().astype(np.float32))
    assert diff.mean() < 3.0


def _interleaved_jpeg_labels(tmp_path, sizes=((40, 60), (300, 200), (90, 90))):
    """One JPEG image-list video per size, two frames each, labeled interleaved."""
    videos = []
    for v, hw in enumerate(sizes):
        paths = []
        for i in range(2):
            p = tmp_path / f"v{v}_{i}.jpg"
            _gradient_jpeg(p, hw, seed=v * 2 + i)
            paths.append(str(p))
        videos.append(sio.Video.from_filename(paths))
    lfs = [
        sio.LabeledFrame(video=videos[v], frame_idx=i)
        for i in range(2)
        for v in range(len(sizes))
    ]
    skel = sio.Skeleton(nodes=["n0", "n1"])
    return sio.Labels(videos=videos, skeletons=[skel], labeled_frames=lfs)


@pytest.mark.parametrize("prefetch", [False, True])
def test_labels_provider_fit_fills_batches_in_source_order(tmp_path, prefetch):
    """With ``fit`` every frame is model-sized, so batches fill in source order."""
    from sleap_nn.inference.providers import FrameFit

    labels = _interleaved_jpeg_labels(tmp_path)
    provider = LabelsProvider(
        labels=labels,
        batch_size=4,
        prefetch=prefetch,
        group_by_shape=True,  # ignored: nothing to group
        fit=FrameFit(32, 32),
    )
    assert provider._fit_workers() == min(8, os.cpu_count())  # read in parallel
    batches = list(provider)
    assert [b.images.shape for b in batches] == [(4, 3, 32, 32), (2, 3, 32, 32)]
    assert provider.source_positions is None

    sizes = np.concatenate([b.frame_sizes for b in batches])
    scales = np.concatenate([b.frame_scales for b in batches])
    videos = np.concatenate([b.video_indices for b in batches])
    frame_idxs = np.concatenate([b.frame_indices for b in batches])
    assert [(int(v), int(f)) for v, f in zip(videos, frame_idxs)] == [
        (labels.videos.index(lf.video), lf.frame_idx) for lf in labels
    ]
    expected_hw = [[40, 60], [300, 200], [90, 90]] * 2
    assert sizes.tolist() == expected_hw
    for (h, w), (sx, sy) in zip(expected_hw, scales):
        s = min(32 / h, 32 / w)
        assert sx == pytest.approx(s, rel=0.02) and sy == pytest.approx(s, rel=0.02)


def test_labels_provider_fit_skips_unreadable_and_reads_other_backends_serially(
    tmp_path, caplog
):
    """A frame that can't be read is skipped; non-image-list videos use 1 thread."""
    from loguru import logger

    from sleap_nn.inference.providers import FrameFit

    labels = _interleaved_jpeg_labels(tmp_path, sizes=((40, 60),))
    labels.labeled_frames.append(
        sio.LabeledFrame(video=labels.videos[0], frame_idx=7)  # no such image
    )
    handler = logger.add(caplog.handler, level="WARNING")
    try:
        batches = list(
            LabelsProvider(labels=labels, batch_size=8, fit=FrameFit(16, 16))
        )
    finally:
        logger.remove(handler)
    assert sum(b.images.shape[0] for b in batches) == 2
    assert "could not be read" in caplog.text

    media = sio.Labels(
        videos=[sio.Video(filename="clip.mp4", open_backend=False)], labeled_frames=[]
    )
    assert LabelsProvider(labels=media, fit=FrameFit(16, 16))._fit_workers() == 1


def test_labels_provider_fit_batches_grayscale_with_color_frames(tmp_path):
    """A grayscale and a color image-list video batch together as RGB.

    sleap-io reads a video grayscale when its first frame is, so the channels
    differ between videos (an image-list dataset has one per image size).
    """
    import imageio.v3 as iio

    from sleap_nn.inference.providers import FrameFit

    gray = tmp_path / "gray.jpg"
    iio.imwrite(gray, np.full((40, 60), 200, np.uint8))
    color = tmp_path / "color.jpg"
    _gradient_jpeg(color, (50, 60))
    videos = [sio.Video.from_filename([str(p)]) for p in (gray, color)]
    labels = sio.Labels(
        videos=videos,
        labeled_frames=[sio.LabeledFrame(video=v, frame_idx=0) for v in videos],
    )
    (batch,) = LabelsProvider(labels=labels, batch_size=4, fit=FrameFit(16, 16))
    assert batch.images.shape == (2, 3, 16, 16)
    gray_fit = batch.images[0][:, :10]  # inside the letterboxed content
    assert (gray_fit[0] == gray_fit[1]).all() and (gray_fit[1] == gray_fit[2]).all()


def test_predictor_rejects_fitted_frames_for_a_layer_without_frame_scales(tmp_path):
    """Only a layer that maps outputs back with ``frame_scales`` gets fitted frames."""
    from sleap_nn.inference.providers import FrameFit

    labels = _interleaved_jpeg_labels(tmp_path, sizes=((40, 60),))
    provider = LabelsProvider(labels=labels, batch_size=2, fit=FrameFit(16, 16))
    with pytest.raises(ValueError, match="cannot take frames the provider"):
        list(Predictor(layer=_StubLayer())._batch_iter(provider))


def test_numpy_provider_and_inference_layer_handle_negative_stride_views():
    """Negative-stride views (e.g. ``arr[..., ::-1]``) work through ``NumpyProvider``,
    ``InferenceLayer.predict``, ``Predictor.predict``, and ``Predictor._upload_images``.
    """
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
    from sleap_nn.inference.layers.single_instance import SingleInstanceLayer
    from sleap_nn.inference.providers import NumpyProvider

    class _TinyConfmapNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 2, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 5:
                x = x.squeeze(1)
            return self.conv(x.float() / 255.0)

    torch.manual_seed(0)
    layer = SingleInstanceLayer(
        backend=TorchBackend(model=_TinyConfmapNet().eval(), device="cpu"),
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, refinement="none"),
        output_stride=1,
    )
    rng = np.random.default_rng(123)
    bgr = rng.integers(0, 256, size=(3, 16, 20, 3), dtype=np.uint8)
    rgb_view = bgr[..., ::-1]  # negative channel stride
    rgb_contig = np.ascontiguousarray(rgb_view)
    assert any(s < 0 for s in rgb_view.strides)

    # 1. Direct InferenceLayer.predict on negative-stride view.
    out_layer_view = layer.predict(rgb_view)
    out_layer_contig = layer.predict(rgb_contig)
    assert torch.equal(out_layer_view.pred_keypoints, out_layer_contig.pred_keypoints)

    # 2. NumpyProvider + Predictor.predict on negative-stride view.
    predictor = Predictor(layer=layer, batch_size=2)
    out_prov_view = predictor.predict(
        NumpyProvider(images=rgb_view, batch_size=2), make_labels=False
    )
    out_prov_contig = predictor.predict(
        NumpyProvider(images=rgb_contig, batch_size=2), make_labels=False
    )
    assert len(out_prov_view) == len(out_prov_contig) == 2
    for ov, oc in zip(out_prov_view, out_prov_contig):
        assert torch.equal(ov.pred_keypoints, oc.pred_keypoints)

    # 3. Predictor._upload_images with upload device enabled on negative-stride view.
    predictor = Predictor(layer=layer, upload_batches=True)
    predictor._upload_device = "cpu"
    uploaded = predictor._upload_images(rgb_view)
    assert isinstance(uploaded, torch.Tensor)
    assert torch.equal(uploaded, torch.from_numpy(rgb_contig))
