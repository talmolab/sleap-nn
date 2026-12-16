import pytest
import torch
from sleap_io.io.video_reading import MediaVideo

from sleap_nn.data import providers
from sleap_nn.data.providers import (
    LabelsReader,
    VideoReader,
    check_video_readable,
    filter_oob_points,
    process_lf,
)
from queue import Queue
import sleap_io as sio
import numpy as np


@pytest.fixture
def undecodable_video_path(tmp_path):
    """Path to a `.mp4` file that no video plugin can decode."""
    path = tmp_path / "undecodable.mp4"
    path.write_bytes(b"this is not a video")
    return path


def test_check_video_readable(centered_instance_video, undecodable_video_path):
    """Test that undecodable videos raise instead of looking empty."""
    video = sio.load_video(centered_instance_video)
    check_video_readable(video)
    assert video.backend.plugin == "opencv"

    # sleap-io reports a video it cannot decode as having no frames.
    video = sio.load_video(undecodable_video_path)
    assert len(video) == 0
    with pytest.raises(ValueError, match="with OpenCV or PyAV: it reports no frames"):
        check_video_readable(video)

    # With a stored shape (as for a video in a .slp), the frame read itself fails.
    video = sio.Video(
        filename=str(undecodable_video_path),
        backend_metadata={"shape": (10, 64, 64, 1)},
    )
    assert len(video) == 10
    with pytest.raises(ValueError, match="reading frame 0 failed"):
        check_video_readable(video)


def test_check_video_readable_suggests_pyav_when_missing(
    undecodable_video_path, monkeypatch
):
    """Test that the error suggests installing PyAV only when it is missing."""
    monkeypatch.setattr(providers, "_pyav_installed", lambda: False)
    video = sio.load_video(undecodable_video_path)
    with pytest.raises(ValueError, match="'opencv' video plugin") as e:
        check_video_readable(video)
    assert "pip install av" in str(e.value)


@pytest.fixture
def opencv_cannot_decode(monkeypatch):
    """Make OpenCV fail to decode any frame, as it does for AV1 on Linux."""
    read_frame = MediaVideo._read_frame

    def _read_frame(self, frame_idx):
        if self.plugin == "opencv":
            raise IndexError(f"Failed to read frame index {frame_idx}.")
        return read_frame(self, frame_idx)

    monkeypatch.setattr(MediaVideo, "_read_frame", _read_frame)


def test_check_video_readable_falls_back_to_pyav(
    centered_instance_video, opencv_cannot_decode
):
    """Test that a video OpenCV cannot decode is switched to PyAV."""
    video = sio.load_video(centered_instance_video)
    assert len(video) == 0
    check_video_readable(video)
    assert video.backend.plugin == "pyav"
    assert video.shape == (1100, 384, 384, 1)


def test_videoreader_reads_with_pyav_fallback(
    centered_instance_video, opencv_cannot_decode
):
    """Test that VideoReader's thread-local copy keeps the PyAV fallback."""
    video = sio.load_video(centered_instance_video)
    reader = VideoReader(video=video, frame_buffer=Queue(maxsize=4), frames=[0, 1])
    reader.start()
    frames = []
    try:
        while True:
            frame = reader.frame_buffer.get(timeout=60)
            if frame["image"] is None:  # end of stream, also sent after an error
                break
            frames.append(frame)
    finally:
        reader.join(timeout=60)
    assert [int(f["frame_idx"]) for f in frames] == [0, 1]
    assert frames[0]["image"].shape == (1, 1, 384, 384)


@pytest.fixture
def pkg_video_without_frame_0(centered_instance_video, tmp_path):
    """A `.pkg.slp` video that embeds frames 3 and 7 only (not frame 0)."""
    video = sio.load_video(centered_instance_video)
    skeleton = sio.Skeleton(["a"])
    labeled_frames = [
        sio.LabeledFrame(
            video=video,
            frame_idx=frame_idx,
            instances=[sio.Instance(np.array([[5.0, 5.0]]), skeleton=skeleton)],
        )
        for frame_idx in (3, 7)
    ]
    path = tmp_path / "frame_0_not_embedded.pkg.slp"
    sio.Labels(labeled_frames, videos=[video], skeletons=[skeleton]).save(
        path, embed="user"
    )
    return sio.load_slp(path).videos[0]


def test_check_video_readable_first_requested_frame(
    pkg_video_without_frame_0, monkeypatch
):
    """Test that a video is readable if the first requested frame reads."""
    video = pkg_video_without_frame_0
    check_video_readable(video, frames=[3, 7])

    # Without requested frames, a frame-numbered video is probed at its first
    # frame number, not at frame 0 (which it doesn't hold).
    check_video_readable(video)

    # The error names no video plugin: HDF5Video's `plugin` is an image plugin.
    from sleap_io.io.video_reading import HDF5Video

    def _fail(self, frame_idx):
        raise OSError("corrupt image")

    monkeypatch.setattr(HDF5Video, "_read_frame", _fail)
    with pytest.raises(ValueError, match="reading frame 3 failed") as e:
        check_video_readable(video)
    assert "video plugin" not in str(e.value)


def test_videoreader_pkg_without_frame_0(pkg_video_without_frame_0):
    """Test that VideoReader reads embedded frames when frame 0 is not embedded."""
    reader = VideoReader(
        video=pkg_video_without_frame_0,
        frame_buffer=Queue(maxsize=4),
        frames=[3, 7],
    )
    reader.start()
    frames = []
    try:
        while True:
            frame = reader.frame_buffer.get(timeout=60)
            if frame["image"] is None:
                break
            frames.append(frame)
    finally:
        reader.join(timeout=60)
    assert [int(f["frame_idx"]) for f in frames] == [3, 7]


@pytest.mark.parametrize("frames", [None, [0, 1, 2]])
def test_videoreader_undecodable_video_raises(undecodable_video_path, frames):
    """Test that VideoReader fails up front instead of reading nothing."""
    video = sio.load_video(undecodable_video_path)
    with pytest.raises(ValueError, match="it reports no frames"):
        VideoReader(video=video, frame_buffer=Queue(maxsize=4), frames=frames)


def test_videoreader_empty_frame_list_skips_check(undecodable_video_path):
    """Test that an explicitly empty frame list reads nothing and does not raise."""
    video = sio.load_video(undecodable_video_path)
    reader = VideoReader(video=video, frame_buffer=Queue(maxsize=4), frames=[])
    assert reader.total_len() == 0


def test_videoreader_provider(centered_instance_video, minimal_instance):
    """Test VideoReader class."""
    video = sio.load_video(centered_instance_video)
    queue = Queue(maxsize=4)
    reader = VideoReader(video=video, frame_buffer=queue, frames=[0, 1, 2, 3])
    assert reader.max_height_and_width == (384, 384)
    reader.start()
    batch_size = 4
    try:
        data = []
        for i in range(batch_size):
            frame = reader.frame_buffer.get()
            if frame["image"] is None:
                break
            data.append(frame)
        assert len(data) == batch_size
        assert data[0]["image"].shape == (1, 1, 384, 384)
    except:
        raise
    finally:
        reader.join()
    assert reader.total_len() == 4

    # test with from_video method
    labels = sio.load_slp(minimal_instance)
    reader = VideoReader.from_video(video=labels.videos[0], queue_maxsize=4, frames=[0])
    assert reader.max_height_and_width == (384, 384)
    reader.start()
    batch_size = 1
    try:
        data = []
        for i in range(batch_size):
            frame = reader.frame_buffer.get()
            if frame["image"] is None:
                break
            data.append(frame)
        assert len(data) == batch_size
        assert data[0]["image"].shape == (1, 1, 384, 384)
    except:
        raise
    finally:
        reader.join()
    assert reader.total_len() == 1

    # check graceful stop (video has 1100 frames)
    reader = VideoReader.from_filename(
        filename=centered_instance_video,
        queue_maxsize=4,
        frames=[1099, 1100, 1101, 1102, 1103],
    )
    reader.start()
    batch_size = 4
    try:
        data = []
        for i in range(batch_size):
            frame = reader.frame_buffer.get()
            if frame["image"] is None:
                break
            data.append(frame)
        assert len(data) == 1
        assert data[0]["image"].shape == (1, 1, 384, 384)
    except:
        raise
    finally:
        reader.join()


def test_labelsreader_provider(minimal_instance):
    """Test LabelsReader class."""
    labels = sio.load_slp(minimal_instance)
    queue = Queue(maxsize=4)
    reader = LabelsReader(labels=labels, frame_buffer=queue, instances_key=False)
    assert reader.max_height_and_width == (384, 384)
    reader.start()
    batch_size = 1
    try:
        data = []
        for i in range(batch_size):
            frame = reader.frame_buffer.get()
            if frame["image"] is None:
                break
            data.append(frame)
        assert len(data) == batch_size
        assert data[0]["image"].shape == (1, 1, 384, 384)
        assert "instances" not in data[0]
    except:
        raise
    finally:
        reader.join()
    assert reader.total_len() == 1

    # with 2 frames
    labels = sio.load_slp(minimal_instance)
    lfs = [lf for lf in labels]
    lfs.append(
        sio.LabeledFrame(
            video=labels.videos[0],
            frame_idx=1,
            instances=[
                sio.PredictedInstance.from_numpy(
                    points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                    skeleton=labels.skeletons[0],
                    point_scores=[0.1],
                    score=1.0,
                )
            ],
        )
    )
    new_labels = sio.Labels(
        videos=labels.videos,
        skeletons=labels.skeletons,
        labeled_frames=lfs,
    )
    assert len(new_labels) == 2
    queue = Queue(maxsize=4)
    reader = LabelsReader(labels=new_labels, frame_buffer=queue, instances_key=False)
    assert reader.max_height_and_width == (384, 384)
    assert reader.total_len() == 2

    # test only user labelled instance
    labels = sio.load_slp(minimal_instance)
    lfs = [lf for lf in labels]
    lfs.append(
        sio.LabeledFrame(
            video=labels.videos[0],
            frame_idx=1,
            instances=[
                sio.PredictedInstance.from_numpy(
                    points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                    skeleton=labels.skeletons[0],
                    point_scores=[0.1],
                    score=1.0,
                )
            ],
        )
    )
    new_labels = sio.Labels(
        videos=labels.videos,
        skeletons=labels.skeletons,
        labeled_frames=lfs,
    )
    assert len(new_labels) == 2
    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=new_labels,
        frame_buffer=queue,
        instances_key=False,
        only_labeled_frames=True,
    )
    assert reader.max_height_and_width == (384, 384)
    assert reader.total_len() == 1

    # test for suggested frames (no suggested frames)
    labels_2 = sio.Labels(
        videos=labels.videos,
        skeletons=labels.skeletons,
        labeled_frames=[
            sio.LabeledFrame(
                video=labels.videos[0],
                frame_idx=1,
                instances=[
                    sio.PredictedInstance.from_numpy(
                        points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                        skeleton=labels.skeletons[0],
                        point_scores=[0.1],
                        score=1.0,
                    )
                ],
            )
        ],
    )
    assert len(labels_2) == 1
    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels_2,
        frame_buffer=queue,
        instances_key=False,
        only_suggested_frames=True,
    )
    assert reader.max_height_and_width == (384, 384)
    assert reader.total_len() == 0

    # test for suggested frames (1 suggested frames)
    labels_2 = sio.Labels(
        videos=labels.videos,
        skeletons=labels.skeletons,
        labeled_frames=[
            sio.LabeledFrame(
                video=labels.videos[0],
                frame_idx=1,
                instances=[
                    sio.PredictedInstance.from_numpy(
                        points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                        skeleton=labels.skeletons[0],
                        point_scores=[0.1],
                        score=1.0,
                    )
                ],
            )
        ],
    )
    labels_2.suggestions.append(sio.SuggestionFrame(labels.videos[0], frame_idx=1))
    assert len(labels_2) == 1
    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels_2,
        frame_buffer=queue,
        instances_key=False,
        only_suggested_frames=True,
    )
    assert reader.max_height_and_width == (384, 384)
    assert reader.total_len() == 1

    # with instances key
    reader = LabelsReader.from_filename(
        minimal_instance, queue_maxsize=4, instances_key=True
    )
    assert reader.max_height_and_width == (384, 384)
    reader.start()
    batch_size = 1
    try:
        data = []
        for i in range(batch_size):
            frame = reader.frame_buffer.get()
            if frame["image"] is None:
                break
            data.append(frame)
        assert len(data) == batch_size
        assert data[0]["image"].shape == (1, 1, 384, 384)
        assert "instances" in data[0]
    except:
        raise
    finally:
        reader.join()
    assert reader.total_len() == 1


def test_process_lf(minimal_instance):
    labels = sio.load_slp(minimal_instance)
    lf = labels[0]
    ex = process_lf(
        instances_list=lf.instances,
        img=lf.image,
        frame_idx=lf.frame_idx,
        video_idx=0,
        max_instances=4,
    )

    assert ex["image"].shape == torch.Size([1, 1, 384, 384])
    assert ex["instances"].shape == torch.Size([1, 4, 2, 2])
    assert torch.isnan(ex["instances"][:, 2:, :, :]).all()
    assert not torch.is_floating_point(ex["image"])


def test_filter_oob_points():
    """`filter_oob_points` sets OOB keypoints to NaN without mutating the input."""
    pts = np.array(
        [
            [10.0, 20.0],  # in bounds
            [-1.0, 5.0],  # negative x
            [5.0, -2.0],  # negative y
            [100.0, 5.0],  # x >= width
            [5.0, 100.0],  # y >= height
            [np.nan, np.nan],  # already missing
        ]
    )
    out = filter_oob_points(pts, img_height=100, img_width=100)

    # Input is not mutated.
    assert pts[1, 0] == -1.0

    # In-bounds point is preserved; OOB and missing points are NaN.
    assert np.array_equal(out[0], [10.0, 20.0])
    for i in range(1, 6):
        assert np.isnan(out[i]).all()


def test_filter_oob_points_torch_batched():
    """`filter_oob_points` works on batched torch tensors without mutating the input."""
    pts = torch.tensor(
        [[[10.0, 20.0], [200.0, 5.0], [-1.0, 3.0], [5.0, 5.0]]]  # (1, 4, 2)
    )
    out = filter_oob_points(pts, img_height=100, img_width=100)

    assert isinstance(out, torch.Tensor)
    assert not torch.isnan(pts).any()  # input untouched
    assert torch.allclose(out[0, 0], torch.tensor([10.0, 20.0]))  # in bounds
    assert torch.isnan(out[0, 1]).all()  # x >= width
    assert torch.isnan(out[0, 2]).all()  # negative x
    assert torch.allclose(out[0, 3], torch.tensor([5.0, 5.0]))  # in bounds


def test_filter_oob_points_boundary():
    """Upper bound is exclusive: a coord equal to the size is OOB."""
    pts = np.array([[99.0, 99.0], [100.0, 50.0], [50.0, 100.0]])
    out = filter_oob_points(pts, img_height=100, img_width=100)
    assert np.array_equal(out[0], [99.0, 99.0])  # width-1 / height-1 in bounds
    assert np.isnan(out[1]).all()  # x == width
    assert np.isnan(out[2]).all()  # y == height


def test_process_lf_filters_oob(minimal_instance):
    """`process_lf` sets off-frame keypoints to NaN while keeping in-bounds nodes."""
    labels = sio.load_slp(minimal_instance)
    skeleton = labels.skeletons[0]
    img = labels[0].image
    h, w = img.shape[:2]

    partial = sio.Instance.from_numpy(
        np.array([[10.0, 20.0], [w + 50.0, 30.0]]), skeleton=skeleton
    )
    ex = process_lf(
        instances_list=[partial],
        img=img,
        frame_idx=0,
        video_idx=0,
        max_instances=1,
    )
    inst = ex["instances"][0, 0]  # (num_nodes, 2)
    assert torch.allclose(inst[0], torch.tensor([10.0, 20.0]))
    assert torch.isnan(inst[1]).all()


def test_process_lf_drops_fully_oob_instance(minimal_instance):
    """An instance entirely out-of-bounds is dropped; valid instances remain."""
    labels = sio.load_slp(minimal_instance)
    skeleton = labels.skeletons[0]
    img = labels[0].image
    h, w = img.shape[:2]

    in_bounds = sio.Instance.from_numpy(
        np.array([[10.0, 20.0], [30.0, 40.0]]), skeleton=skeleton
    )
    fully_oob = sio.Instance.from_numpy(
        np.array([[-5.0, -5.0], [w + 10.0, h + 10.0]]), skeleton=skeleton
    )
    ex = process_lf(
        instances_list=[in_bounds, fully_oob],
        img=img,
        frame_idx=0,
        video_idx=0,
        max_instances=4,
    )
    assert ex["num_instances"] == 1
    assert torch.allclose(
        ex["instances"][0, 0], torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    )
    assert torch.isnan(ex["instances"][0, 1:]).all()


def test_process_lf_all_oob_returns_none(minimal_instance):
    """If every instance is fully out-of-bounds, `process_lf` returns None."""
    labels = sio.load_slp(minimal_instance)
    skeleton = labels.skeletons[0]
    img = labels[0].image
    h, w = img.shape[:2]

    fully_oob = sio.Instance.from_numpy(
        np.array([[-5.0, -5.0], [w + 10.0, h + 10.0]]), skeleton=skeleton
    )
    ex = process_lf(
        instances_list=[fully_oob],
        img=img,
        frame_idx=0,
        video_idx=0,
        max_instances=1,
    )
    assert ex is None


def test_exclude_user_labeled(minimal_instance):
    """Test LabelsReader with exclude_user_labeled flag."""
    labels = sio.load_slp(minimal_instance)

    # Add a frame with only predicted instances (frame_idx=5)
    pred_lf = sio.LabeledFrame(
        video=labels.videos[0],
        frame_idx=5,
        instances=[
            sio.PredictedInstance.from_numpy(
                points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                skeleton=labels.skeletons[0],
                point_scores=np.array([0.9, 0.8]),
                score=0.85,
            )
        ],
    )
    labels.labeled_frames.append(pred_lf)

    # Now we have 2 frames: frame 0 with user labels, frame 5 with only predictions
    assert len(labels) == 2

    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels,
        frame_buffer=queue,
        instances_key=False,
        exclude_user_labeled=True,
    )

    # Original frame has user labels and should be excluded
    # New frame has only predictions and should be included
    assert reader.total_len() == 1
    assert reader.filtered_lfs[0].frame_idx == 5


def test_only_predicted_frames(minimal_instance):
    """Test LabelsReader with only_predicted_frames flag."""
    labels = sio.load_slp(minimal_instance)

    # Add a frame with predicted instances (frame_idx=5)
    pred_lf = sio.LabeledFrame(
        video=labels.videos[0],
        frame_idx=5,
        instances=[
            sio.PredictedInstance.from_numpy(
                points_data=np.array([[1.0, 2.0], [2.0, 3.0]]),
                skeleton=labels.skeletons[0],
                point_scores=np.array([0.9, 0.8]),
                score=0.85,
            )
        ],
    )
    labels.labeled_frames.append(pred_lf)

    # Now we have 2 frames: frame 0 with user labels only, frame 5 with predictions
    assert len(labels) == 2

    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels,
        frame_buffer=queue,
        instances_key=False,
        only_predicted_frames=True,
    )

    # Only the predicted frame should be included
    assert reader.total_len() == 1
    assert reader.filtered_lfs[0].frame_idx == 5


def test_only_predicted_frames_with_both_types(minimal_instance):
    """Test only_predicted_frames includes frames with both user and predicted instances."""
    labels = sio.load_slp(minimal_instance)

    # Add predicted instance to existing user-labeled frame
    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[5.0, 5.0], [10.0, 10.0]]),
        skeleton=labels.skeletons[0],
        point_scores=np.array([0.95, 0.9]),
        score=0.92,
    )
    labels[0].instances.append(pred_inst)

    # Now frame 0 has both user and predicted instances
    assert labels[0].has_user_instances
    assert labels[0].has_predicted_instances

    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels,
        frame_buffer=queue,
        instances_key=False,
        only_predicted_frames=True,
    )

    # Frame with both types should be included
    assert reader.total_len() == 1
    assert reader.filtered_lfs[0].frame_idx == 0


def _scattered_frame_idx_labels(minimal_instance):
    """3 labeled frames with non-sequential ``frame_idx`` values.

    Mirrors a real cluster-sampled `.pkg.slp` training package (e.g.
    berman_flies' `train.pkg.slp`, whose embedded frames' `frame_idx` values
    are scattered like `[8, 1064, 1198, ...]`, not `0, 1, 2, ...`).
    """
    labels = sio.load_slp(minimal_instance)
    video = labels.videos[0]
    labels.labeled_frames[0].frame_idx = 50
    for fidx in (5, 900):
        labels.labeled_frames.append(
            sio.LabeledFrame(video=video, frame_idx=fidx, instances=[])
        )
    return labels


def test_labels_reader_frames_selects_positionally_not_by_frame_idx_value(
    minimal_instance,
):
    """``frames`` keeps list *positions*, not matching `LabeledFrame.frame_idx`.

    Regression: `--frames` used to be silently ignored entirely for `.slp`
    sources in the legacy `track` pipeline. The fix must NOT filter by
    `frame_idx` value -- for a `.pkg.slp` with non-contiguously-sampled
    embedded frames, `frame_idx` is typically scattered (not sequential),
    so a value-based filter would silently match the wrong (often
    near-empty) subset. `frames=[0, 2]` must keep the 1st and 3rd labeled
    frames in file order (`frame_idx` 50 and 900), NOT frames whose
    `frame_idx` equals 0 or 2 (neither of which exist here).
    """
    labels = _scattered_frame_idx_labels(minimal_instance)
    queue = Queue(maxsize=4)
    reader = LabelsReader(
        labels=labels, frame_buffer=queue, instances_key=False, frames=[0, 2]
    )
    assert [lf.frame_idx for lf in reader.filtered_lfs] == [50, 900]


def test_labels_reader_frames_out_of_range_warns(minimal_instance):
    """Out-of-range ``frames`` positions are dropped with a logged warning."""
    from loguru import logger

    labels = _scattered_frame_idx_labels(minimal_instance)
    queue = Queue(maxsize=4)
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        reader = LabelsReader(
            labels=labels, frame_buffer=queue, instances_key=False, frames=[0, 5, 6]
        )
    finally:
        logger.remove(sink_id)

    assert [lf.frame_idx for lf in reader.filtered_lfs] == [50]
    assert len(messages) == 1
    assert "out of range" in messages[0]
    assert "[5, 6]" in messages[0]


def test_clear_legacy_hidden_points_delegates_to_sleap_io():
    """Only labels from a pre-3.0 file are cleaned, by sleap-io's own method."""
    from types import SimpleNamespace

    from sleap_nn.data.providers import (
        clear_legacy_hidden_points,
        has_legacy_hidden_points,
    )

    calls = []

    def stub(source_format_id, method=True):
        out = SimpleNamespace(source_format_id=source_format_id)
        if method:
            out.clean_legacy_points = lambda: calls.append(out) or 3
        return out

    old = stub(1.4)
    assert has_legacy_hidden_points(old)
    assert clear_legacy_hidden_points(old) == 3 and calls == [old]
    for labels in (stub(3.0), stub(None), stub(1.4, method=False), None):
        calls.clear()
        assert clear_legacy_hidden_points(labels) == 0 and not calls
    assert not has_legacy_hidden_points(stub(3.0))
    assert not has_legacy_hidden_points(SimpleNamespace())  # sleap-io without it


@pytest.mark.skipif(
    not hasattr(sio.Labels, "clean_legacy_points"),
    reason="this sleap-io clears old files' hidden points on load",
)
def test_clear_legacy_hidden_points_real_old_file(minimal_instance, tmp_path):
    """An old-layout file read with its points as stored: hidden points with stale
    coordinates become absent, so an all-hidden instance is empty again."""
    from sleap_nn.data.providers import clear_legacy_hidden_points, instance_points

    labels = sio.load_slp(minimal_instance)
    inst0, inst1 = labels[0].instances[:2]
    inst1.points["visible"][:] = False
    inst0.points["visible"][0] = False
    path = tmp_path / "old.slp"
    sio.save_slp(labels, path, legacy_format=True, embed=False)
    old = sio.load_slp(path, clean_legacy_points=False)
    inst0, inst1 = old[0].instances[:2]
    assert not inst1.is_empty  # stale coordinates read as occluded estimates
    assert clear_legacy_hidden_points(old) == 3
    assert inst1.is_empty
    assert np.isnan(instance_points(inst0, supervise_occluded=True)[0]).all()
    assert np.isfinite(instance_points(inst0, supervise_occluded=True)[1]).all()


def test_model_trainer_clears_legacy_hidden_points_before_splitting(monkeypatch):
    """The trainer applies the clean-up to every loaded file before anything else.

    The stand-in stops the method after the last file, so nothing that depends on
    the model type or the config runs.
    """
    from sleap_nn.training import model_trainer as mt

    seen = []
    files = [object(), object(), object()]

    class Stop(Exception):
        pass

    def clean(labels):
        seen.append(labels)
        if len(seen) == len(files):
            raise Stop

    monkeypatch.setattr(mt, "clear_legacy_hidden_points", clean)
    trainer = mt.ModelTrainer.__new__(mt.ModelTrainer)
    with pytest.raises(Stop):
        trainer._setup_train_val_labels(files[:2], files[2:])
    assert seen == files


def test_evaluation_clears_legacy_hidden_points(
    monkeypatch, minimal_instance, tmp_path
):
    """Ground truth read by evaluation gets the same clean-up as training."""
    from sleap_nn import evaluation

    seen = []
    monkeypatch.setattr(
        evaluation, "clear_legacy_hidden_points", lambda lb: seen.append(lb) or 0
    )
    gt = sio.load_slp(minimal_instance)
    pred = tmp_path / "pred.slp"
    sio.save_slp(gt, pred)
    try:
        evaluation.run_evaluation(gt, str(pred))
    except Exception:
        pass  # only the clean-up of the ground truth matters here
    assert seen and seen[0] is gt


@pytest.mark.skipif(
    not hasattr(sio.Labels, "clean_legacy_points"),
    reason="this sleap-io clears old files' hidden points on load",
)
def test_labels_reader_and_provider_clear_legacy_hidden_points(
    minimal_instance, tmp_path
):
    """`LabelsReader.from_filename` and `LabelsProvider` clear legacy hidden points."""
    from sleap_nn.data.providers import LabelsReader, located_points
    from sleap_nn.inference.providers import LabelsProvider

    labels = sio.load_slp(minimal_instance)
    inst0, inst1 = labels[0].instances[:2]
    inst1.points["visible"][:] = False
    inst0.points["visible"][0] = False
    path = tmp_path / "old.slp"
    sio.save_slp(labels, path, legacy_format=True, embed=False)

    reader = LabelsReader.from_filename(str(path), queue_maxsize=2)
    r_inst0, r_inst1 = reader.labels[0].instances[:2]
    assert r_inst1.is_empty
    assert np.isnan(located_points(r_inst0)[0]).all()

    provider = LabelsProvider(labels=str(path))
    p_inst0, p_inst1 = provider._sio_labels[0].instances[:2]
    assert p_inst1.is_empty
    assert np.isnan(located_points(p_inst0)[0]).all()


@pytest.mark.skipif(
    not hasattr(sio.Labels, "clean_legacy_points"),
    reason="this sleap-io clears old files' hidden points on load",
)
def test_detect_boxes_ignores_legacy_stale_hidden_points(minimal_instance, tmp_path):
    """`detect_boxes.match_detections` ignores stale legacy hidden coords without mutating."""
    from sleap_nn.inference.detect_boxes import FrameDetections, match_detections

    labels = sio.load_slp(minimal_instance)
    inst = labels[0].user_instances[0]
    vis_pt = inst.points["xy"][1].copy()
    inst.points["xy"][0] = [5000.0, 5000.0]
    inst.points["visible"][0] = False
    labels[0].instances = [inst]
    path = tmp_path / "legacy_db.slp"
    sio.save_slp(labels, path, legacy_format=True, embed=False)

    old = sio.load_slp(path, clean_legacy_points=False)
    dets = FrameDetections(
        boxes=[
            np.array([[vis_pt[0] - 5, vis_pt[1] - 5, vis_pt[0] + 5, vis_pt[1] + 5]])
        ],
        scores=[np.array([0.9])],
        image_hw=[(384, 384)],
        detector="test",
    )
    stats = match_detections(old, dets, add_boxes=False)
    assert stats["people_kpts_outside_image"] == 0
    # Labels are not mutated in place (preserves lossless legacy re-save).
    assert np.allclose(old[0].user_instances[0].points["xy"][0], [5000.0, 5000.0])


def test_video_metadata_reads_leave_no_reader_open(video_readers, many_videos_slp):
    """Reading video sizes for training setup closes the readers it opens."""
    from sleap_nn.data.instance_cropping import _frame_eff_scale
    from sleap_nn.data.providers import get_max_height_width
    from sleap_nn.data.utils import check_memory

    labels = sio.load_slp(str(many_videos_slp))
    in_use = labels.videos[0]
    in_use[0]
    reader = in_use.backend._open_reader
    assert video_readers.open == 1
    video_readers.opened = 0

    assert get_max_height_width(labels) == (320, 560)
    assert check_memory(labels) == 320 * 560 * 3 * len(labels)
    assert _frame_eff_scale(labels[1], (160, 280)) == pytest.approx(0.5)

    # The reader that was open is left alone, the others are closed.
    assert in_use.backend._open_reader is reader
    assert video_readers.open == 1
    assert video_readers.opened == len(labels.videos) - 1  # The shape is kept.
    in_use.backend.close()
    assert video_readers.open == 0


def test_video_reader_limit(video_readers, many_videos_slp, small_robot_minimal_video):
    """At most `max_open` videos stay open, the least recently read is closed."""
    import pickle

    from sleap_nn.data.providers import VideoReaderLimit, read_video_frame

    source = sio.load_video(str(small_robot_minimal_video))
    expected = [source[i] for i in range(4)]
    source.close()
    videos = sio.load_slp(str(many_videos_slp)).videos[:4]
    video_readers.opened = video_readers.peak = 0

    limit = VideoReaderLimit(2)
    for i in [0, 1, 2, 0, 3, 3]:
        np.testing.assert_array_equal(
            read_video_frame(limit, videos[i], i), expected[i]
        )
        assert video_readers.open <= 2
    assert [v.backend._open_reader is not None for v in videos] == [
        True,
        False,
        False,
        True,
    ]
    assert (video_readers.opened, limit.n_closed, len(limit)) == (5, 3, 2)

    # A video without a backend counts (its read opens it); closing it is harmless.
    assert limit.use(sio.Video(filename="missing.mp4", open_backend=False)) == 1
    assert len(limit) == 2 and videos[0].backend._open_reader is None
    assert limit.n_closed == 4

    # A pickled limit (a dataset in a DataLoader worker) has no videos open.
    clone = pickle.loads(pickle.dumps(limit))
    assert (clone.max_open, clone.n_closed, len(clone)) == (2, 4, 0)

    limit.close()
    assert video_readers.open == 0 and len(limit) == 0
    assert all(v.backend is not None for v in videos)


def test_close_video_reader_then_read(
    minimal_instance, small_robot_minimal_video, tmp_path
):
    """A closed reader reopens on the next read, for each kind of backend."""
    from PIL import Image

    from sleap_nn.data.providers import (
        VideoReaderLimit,
        close_video_reader,
        read_video_frame,
    )

    media = sio.load_video(str(small_robot_minimal_video))
    images = []
    for i in range(2):
        images.append(str(tmp_path / f"frame_{i}.png"))
        Image.fromarray(media[i]).save(images[-1])
    embedded = sio.load_slp(str(minimal_instance)).videos[0]
    image_list = sio.load_video(images)
    assert type(embedded.backend).__name__ == "HDF5Video"
    assert type(image_list.backend).__name__ == "ImageVideo"

    for video in (media, embedded, image_list):
        frame = video[1 if len(video) > 1 else 0]
        backend = video.backend
        close_video_reader(video)
        assert video.backend is backend
        assert getattr(backend, "_open_reader", None) is None
        np.testing.assert_array_equal(video[1 if len(video) > 1 else 0], frame)
        close_video_reader(video)
        close_video_reader(video)  # Closing a closed video does nothing.
    close_video_reader(sio.Video(filename="missing.mp4", open_backend=False))

    # Image lists hold no reader between reads: going round more of them than the
    # limit closes nothing that was open (and so does not warn).
    limit = VideoReaderLimit(1)
    singles = [sio.load_video([path]) for path in images]
    for video in singles + singles:
        read_video_frame(limit, video, 0)
    assert limit.n_closed == 0
    media.close()
