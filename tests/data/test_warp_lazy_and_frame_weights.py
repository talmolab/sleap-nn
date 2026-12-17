"""Tests for warp frame weights, the video reader LRU, pickling and lazy loading."""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import sleap_io as sio

import sleap_nn.training.model_trainer as model_trainer_module
from sleap_nn.data.topdown_warp import BalancedBatchSampler, WarpCenteredInstanceDataset
from sleap_nn.training.model_trainer import ModelTrainer


def test_warp_frame_metadata_weights(tmp_path):
    """Verify WarpCenteredInstanceDataset.frame_metadata_weights + BalancedBatchSampler."""
    img_path = tmp_path / "f0.png"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))
    vid = sio.Video.from_filename(str(img_path))
    skel = sio.Skeleton(["nose", "left_forepaw", "tail_base"])

    lfs = []
    for fi in range(4):
        pts = np.array([[20.0, 20.0], [30.0, 30.0], [40.0, 40.0]], dtype=np.float32)
        inst = sio.Instance.from_numpy(pts, skeleton=skel)
        lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[inst])
        if fi == 0:
            lf.metadata["sample_weight"] = 3.0
        lfs.append(lf)
    lbl = sio.Labels(labeled_frames=lfs, videos=[vid], skeletons=[skel])

    confmap_cfg = SimpleNamespace(
        part_names=skel.node_names, sigma=1.5, output_stride=4
    )
    ds = WarpCenteredInstanceDataset(
        labels=[lbl],
        crop_size=(64, 64),
        confmap_head_config=confmap_cfg,
        max_stride=16,
        apply_aug=False,
    )
    fw = ds.frame_metadata_weights([lbl], "sample_weight")
    assert fw.tolist() == [3.0, 1.0, 1.0, 1.0]

    sampler = BalancedBatchSampler(
        ds.labels_idx,
        None,
        batches_per_epoch=200,
        seed=42,
        rank=0,
        weights=[1.0],
        batch_size=32,
        sample_weights=fw,
    )
    counts = np.zeros(4, dtype=np.int64)
    for batch in sampler:
        for idx in batch:
            counts[idx] += 1
    frac0 = counts[0] / counts.sum()
    assert (
        0.45 < frac0 < 0.55
    ), f"Expected ~0.50 share for 3x weighted frame, got {frac0:.3f}"

    lbl[1].metadata["sample_weight"] = -1.0
    with pytest.raises(ValueError, match="expected a number >= 0"):
        ds.frame_metadata_weights([lbl], "sample_weight")


def test_warp_open_video_lru_evicts_old_readers(tmp_path):
    """Verify bounded LRU evicts and closes video backends above _max_open_videos."""
    skel = sio.Skeleton(["nose", "tail_base"])
    pts = np.array([[16.0, 16.0], [48.0, 48.0]], dtype=np.float32)

    # Build minimal in-memory labeled frames backed by 4 distinct embedded HDF5 videos
    # using real sleap_io videos saved to embedded .pkg.slp files so path_id < 0 triggers _read().
    lbls = []
    for k in range(4):
        p = tmp_path / f"v{k}.png"
        cv2.imwrite(str(p), np.full((64, 64, 3), k * 20, dtype=np.uint8))
        vid = sio.Video.from_filename(str(p))
        inst = sio.Instance.from_numpy(pts, skeleton=skel)
        lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[inst])
        pkg = tmp_path / f"v{k}.pkg.slp"
        sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[skel]).save(
            str(pkg), embed="user"
        )
        lbls.append(sio.load_slp(str(pkg), open_videos=False))

    for lb in lbls:
        for v in lb.videos:
            v.open_backend = True

    confmap_cfg = SimpleNamespace(
        part_names=skel.node_names, sigma=1.5, output_stride=4
    )
    ds = WarpCenteredInstanceDataset(
        labels=lbls,
        crop_size=(64, 64),
        confmap_head_config=confmap_cfg,
        max_stride=16,
        apply_aug=False,
    )
    ds._max_open_videos = 2

    from loguru import logger

    msgs = []
    sink = logger.add(lambda m: msgs.append(m.record["message"]), level="WARNING")
    try:
        for i in range(len(ds)):
            _ = ds[i]
    finally:
        logger.remove(sink)
    # Evictions are reported once (they mean readers reopen on most reads).
    assert sum("than 2 videos" in m for m in msgs) == 1

    assert len(ds._open_video_lru) <= 2
    open_backends = [v.backend is not None for lb in lbls for v in lb.videos]
    assert sum(open_backends) <= 2
    # Evicted videos stay open_backend=True so subsequent reads still succeed cleanly.
    _ = ds[0]
    assert len(ds._open_video_lru) <= 2


def _warp_dataset(labels):
    skel = labels[0].skeletons[0]
    confmap_cfg = SimpleNamespace(
        part_names=skel.node_names, sigma=1.5, output_stride=4
    )
    return WarpCenteredInstanceDataset(
        labels=labels,
        crop_size=(64, 64),
        confmap_head_config=confmap_cfg,
        max_stride=16,
        apply_aug=False,
    )


def _mp4_labels(video_path, n_frames=2):
    """Labels on an MP4 whose reader is not opened until a frame is read."""
    vid = sio.Video(filename=str(video_path), open_backend=True)
    skel = sio.Skeleton(["nose", "tail_base"])
    pts = np.array([[100.0, 100.0], [150.0, 140.0]], dtype=np.float32)
    lfs = [
        sio.LabeledFrame(
            video=vid,
            frame_idx=fi,
            instances=[sio.Instance.from_numpy(pts, skeleton=skel)],
        )
        for fi in range(n_frames)
    ]
    return sio.Labels(labeled_frames=lfs, videos=[vid], skeletons=[skel])


def test_warp_dataset_pickles_after_reading_mp4(small_robot_minimal_video):
    """Reading an MP4 frame opens a cv2 reader; pickling must still work."""
    lbl = _mp4_labels(small_robot_minimal_video)
    ds = _warp_dataset([lbl])
    first = ds[0]
    vid = lbl.videos[0]
    assert vid.backend is not None
    assert len(ds._open_video_lru) == 1
    ds._rng_for_process()
    assert ds._rng is not None

    blob = pickle.dumps(ds)

    # The parent closed its reader (it reopens lazily) and keeps working.
    assert vid.backend is None
    assert vid.open_backend
    assert len(ds._open_video_lru) == 0
    assert ds._lru_pid is None
    # The copy carries no reader / per-process state and reads the same frame.
    ds2 = pickle.loads(blob)
    assert len(ds2._open_video_lru) == 0
    assert ds2._lru_pid is None
    assert ds2._rng is None and ds2._teacher_rng is None and ds2._pid is None
    again = ds2[0]
    for k in ("instance_image", "confidence_maps"):
        if k in first:
            np.testing.assert_allclose(
                np.asarray(again[k]), np.asarray(first[k]), atol=1e-5
            )
    _ = ds[1]
    assert vid.backend is not None
    ds.close_open_videos()
    ds2.close_open_videos()
    assert vid.backend is None


def test_warp_dataset_pickles_after_reading_embedded(minimal_instance, tmp_path):
    """Same for an embedded ``.pkg.slp`` (HDF5 reader) loaded lazily."""
    src = tmp_path / "embedded.pkg.slp"
    shutil.copy(minimal_instance, src)
    lbl = ModelTrainer._load_lazy(str(src))
    ds = _warp_dataset([lbl])
    _ = ds[0]
    assert lbl.videos[0].backend is not None
    ds2 = pickle.loads(pickle.dumps(ds))
    assert lbl.videos[0].backend is None
    _ = ds2[0]
    ds2.close_open_videos()


def test_warp_dataset_closes_readers_inherited_from_parent(
    small_robot_minimal_video, centered_instance_video
):
    """On a process change, readers opened by the parent are closed, not leaked."""
    lbl_a = _mp4_labels(small_robot_minimal_video, n_frames=1)
    lbl_b = _mp4_labels(centered_instance_video, n_frames=1)
    ds = _warp_dataset([lbl_a, lbl_b])
    vid_a, vid_b = lbl_a.videos[0], lbl_b.videos[0]
    i_a = int(np.flatnonzero(ds.labels_idx == 0)[0])
    i_b = int(np.flatnonzero(ds.labels_idx == 1)[0])
    _ = ds[i_a]
    assert vid_a.backend is not None

    # Pretend this is a forked worker: the tracked readers belong to the parent.
    ds._lru_pid = -1
    _ = ds[i_b]
    assert vid_a.backend is None
    assert vid_a.open_backend
    assert list(ds._open_video_lru.values()) == [vid_b]
    ds.close_open_videos()
    assert vid_b.backend is None


def test_rng_for_process_keeps_open_video_lru(small_robot_minimal_video):
    """Seeding the per-process RNG must not drop (and leak) tracked readers."""
    lbl = _mp4_labels(small_robot_minimal_video, n_frames=1)
    ds = _warp_dataset([lbl])
    ds._read(0)
    assert len(ds._open_video_lru) == 1
    ds._rng = None
    ds._rng_for_process()
    assert len(ds._open_video_lru) == 1
    ds.close_open_videos()


def test_load_lazy_embedded_pkg_slp(minimal_instance, tmp_path):
    """Embedded videos get their real filename instead of "." and stay closed."""
    src = tmp_path / "source.pkg.slp"
    shutil.copy(minimal_instance, src)
    lbl = ModelTrainer._load_lazy(str(src))
    vid = lbl.videos[0]
    assert Path(vid.backend_metadata["filename"]) == src
    assert vid.backend is None
    assert vid.open_backend
    assert vid.shape is not None
    assert lbl[0].image.shape[:2] == tuple(vid.shape[1:3])
    vid.close()

    # Saving without restoring the original videos points at the source file.
    out = tmp_path / "labels_gt.train.0.slp"
    lbl.save(str(out), embed=False, restore_original_videos=False)
    reloaded = sio.load_slp(str(out))
    assert Path(reloaded.videos[0].filename) == src
    assert reloaded[0].image.shape[:2] == tuple(vid.shape[1:3])
    reloaded.videos[0].close()


def test_load_lazy_mp4_probes_shape_and_closes(
    small_robot_minimal_video, tmp_path, monkeypatch
):
    """An MP4 without stored shape is opened once for the shape, then closed."""
    vid = sio.Video(filename=str(small_robot_minimal_video), open_backend=False)
    skel = sio.Skeleton(["nose", "tail_base"])
    pts = np.array([[100.0, 100.0], [150.0, 140.0]], dtype=np.float32)
    lf = sio.LabeledFrame(
        video=vid, frame_idx=0, instances=[sio.Instance.from_numpy(pts, skeleton=skel)]
    )
    path = tmp_path / "mp4_labels.slp"
    sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[skel]).save(str(path))
    assert sio.load_slp(str(path), open_videos=False).videos[0].shape is None

    closed_open = []
    orig_close = sio.Video.close

    def _close(self):
        closed_open.append(self.backend is not None)
        return orig_close(self)

    monkeypatch.setattr(sio.Video, "close", _close)
    lbl = ModelTrainer._load_lazy(str(path))
    v = lbl.videos[0]
    assert tuple(v.shape) == (166, 320, 560, 3)
    assert v.backend is None
    assert v.open_backend
    assert True in closed_open


def test_load_lazy_closes_reader_when_shape_probe_fails(monkeypatch):
    """A failing shape probe after a successful open still closes the reader."""

    class _ProbeFailVideo:
        filename = "broken.mp4"

        def __init__(self):
            self.backend_metadata = {}
            self.open_backend = False
            self.opened = False
            self.closed = False

        @property
        def shape(self):
            if self.opened:
                raise RuntimeError("cannot read shape")
            return None

        def open(self):
            self.opened = True

        def close(self):
            self.closed = True

    fake = _ProbeFailVideo()
    monkeypatch.setattr(
        model_trainer_module.sio,
        "load_slp",
        lambda path, open_videos=True: SimpleNamespace(videos=[fake]),
    )
    lbl = ModelTrainer._load_lazy("unused.slp")
    assert lbl.videos == [fake]
    assert fake.opened and fake.closed
    assert fake.open_backend


def test_warp_dataset_pickles_with_reader_opened_outside_read(
    small_robot_minimal_video, centered_instance_video
):
    """A reader opened outside ``_read()`` (not in the LRU) is closed on pickling."""
    lbl_a = _mp4_labels(small_robot_minimal_video, n_frames=1)
    lbl_b = _mp4_labels(centered_instance_video, n_frames=1)
    ds = _warp_dataset([lbl_a, lbl_b])
    vid_a, vid_b = lbl_a.videos[0], lbl_b.videos[0]
    i_a = int(np.flatnonzero(ds.labels_idx == 0)[0])
    i_b = int(np.flatnonzero(ds.labels_idx == 1)[0])
    _ = ds[i_a]
    # E.g. the trainer peeking at a frame of another file to check its channels.
    _ = lbl_b[0].image
    assert vid_b.backend is not None
    assert list(ds._open_video_lru.values()) == [vid_a]

    ds2 = pickle.loads(pickle.dumps(ds))

    assert vid_a.backend is None and vid_b.backend is None
    assert vid_a.open_backend and vid_b.open_backend
    _ = ds2[i_b]
    ds2.close_open_videos()


def test_load_lazy_resolves_and_replaces_filenames_without_opening(
    small_robot_minimal, small_robot_minimal_video, tmp_path
):
    """`_load_lazy` finds a moved video next to the `.slp` like `sio.load_slp`
    does, and (`sleap-nn train --prefix_map` etc.) applies path replacements
    without leaving a reader open."""
    # Recorded at tests/data/videos/, which does not exist; the file is next to
    # the .slp.
    lb = ModelTrainer._load_lazy(str(small_robot_minimal))
    vid = lb.videos[0]
    assert Path(vid.filename) == Path(small_robot_minimal_video)
    assert vid.backend is None and vid.shape is not None

    moved = tmp_path / "moved" / Path(small_robot_minimal_video).name
    moved.parent.mkdir()
    shutil.copy(small_robot_minimal_video, moved)
    old_prefix = Path(small_robot_minimal_video).parent.as_posix()
    lb = ModelTrainer._load_lazy(
        str(small_robot_minimal),
        {"prefix_map": {old_prefix: moved.parent.as_posix()}},
    )
    vid = lb.videos[0]
    assert Path(vid.filename) == moved
    assert vid.backend is None and vid.open_backend
    assert vid.shape is not None
