"""Tests for WarpCenteredInstanceDataset frame_metadata_weights and LRU video reader cap."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import sleap_io as sio

from sleap_nn.data.topdown_warp import BalancedBatchSampler, WarpCenteredInstanceDataset


def test_warp_frame_metadata_weights(tmp_path):
    """Verify WarpCenteredInstanceDataset.frame_metadata_weights + BalancedBatchSampler."""
    img_path = tmp_path / "f0.png"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))
    vid = sio.Video.from_filename(str(img_path))
    skel = sio.Skeleton(["canon/nose", "canon/left_forepaw", "canon/tail_base"])

    lfs = []
    for fi in range(4):
        pts = np.array([[20.0, 20.0], [30.0, 30.0], [40.0, 40.0]], dtype=np.float32)
        inst = sio.Instance.from_numpy(pts, skeleton=skel)
        lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=[inst])
        if fi == 0:
            lf.metadata["paw_vis_weight"] = 3.0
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
    fw = ds.frame_metadata_weights([lbl], "paw_vis_weight")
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

    lbl[1].metadata["paw_vis_weight"] = -1.0
    with pytest.raises(ValueError, match="expected a number >= 0"):
        ds.frame_metadata_weights([lbl], "paw_vis_weight")


def test_warp_open_video_lru_evicts_old_readers(tmp_path):
    """Verify bounded LRU evicts and closes video backends above _max_open_videos."""
    skel = sio.Skeleton(["nose", "tail_base"])
    pts = np.array([[16.0, 16.0], [48.0, 48.0]], dtype=np.float32)

    closed_count = 0

    class _FakeVideo:
        def __init__(self, idx: int):
            self.idx = idx
            self.shape = (1, 64, 64, 3)
            self.filename = f"embedded_{idx}"
            self.open_backend = True
            self.backend = None

        def close(self):
            nonlocal closed_count
            closed_count += 1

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

    for i in range(len(ds)):
        _ = ds[i]

    assert len(ds._open_video_lru) <= 2
    open_backends = [v.backend is not None for lb in lbls for v in lb.videos]
    assert sum(open_backends) <= 2
    # Evicted videos stay open_backend=True so subsequent reads still succeed cleanly.
    _ = ds[0]
    assert len(ds._open_video_lru) <= 2
