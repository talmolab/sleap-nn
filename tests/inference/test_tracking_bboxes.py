"""Tracking bounding boxes: a box detector's output, or boxes the user labeled.

The box carrier (``lf.bboxes``) is tracked by the boxes' own IoU, through the
classic tracker and every MOT tracker. A box linked to a pose (``bbox.instance``)
is never tracked on its own: it takes its pose's track, with a warning.
"""

from __future__ import annotations

import numpy as np
import pytest
import sleap_io as sio
from _pytest.logging import LogCaptureFixture
from loguru import logger

from sleap_nn.inference.tracking import (
    BBOX_CARRIER,
    MASK_CARRIER,
    POSE_CARRIER,
    TrackerConfig,
    apply_tracking,
    check_tracking_plan,
    embedding_carriers,
    resolve_tracked_carrier,
)
from sleap_nn.tracking.mot import APPEARANCE_TRACKERS, MOT_TRACKER_NAMES
from sleap_nn.tracking.mot.detections import extract_detections
from sleap_nn.tracking.utils import count_valid_points, get_bbox


@pytest.fixture
def caplog(caplog: LogCaptureFixture):
    """Route loguru records into pytest's ``caplog`` (project convention)."""
    handler_id = logger.add(
        caplog.handler,
        format="{message}",
        level=0,
        filter=lambda record: record["level"].no >= caplog.handler.level,
        enqueue=False,
    )
    yield caplog
    logger.remove(handler_id)


@pytest.fixture
def video():
    return sio.Video(filename="dummy.mp4")


@pytest.fixture
def skeleton():
    return sio.Skeleton(nodes=["head", "tail"])


def _box_cfg(**kw):
    """TrackerConfig with features/scoring left unset, as the CLI builds it."""
    kw.setdefault("features_explicit", False)
    kw.setdefault("scoring_method_explicit", False)
    return TrackerConfig(**kw)


# Two lanes of boxes drifting right; lane B starts 100 px to the right of lane A.
def _lane_box(lane: str, i: int, user: bool = False, **kw):
    x = (0.0 if lane == "A" else 100.0) + 2.0 * i
    cls = sio.UserBoundingBox if user else sio.PredictedBoundingBox
    if not user:
        kw.setdefault("score", 0.9)
    return cls.from_xyxy(x, 10.0, x + 40.0, 50.0, **kw)


def _lane_of(box) -> str:
    return "A" if box.x1 < 70 else "B"


def _make_box_labels(video, frames=10, swap_order=True, embed=False):
    """Box-only labels (a detector's output): two drifting lanes per frame, listed
    in alternating order so a tracker cannot pass by keeping list order."""
    lfs = []
    for i in range(frames):
        boxes = [_lane_box("A", i), _lane_box("B", i)]
        if swap_order and i % 2:
            boxes.reverse()
        if embed:
            for b in boxes:
                vec = [1.0, 0.0] if _lane_of(b) == "A" else [0.0, 1.0]
                b.identity_embedding = sio.Embedding(np.asarray(vec, np.float32))
        lfs.append(sio.LabeledFrame(video=video, frame_idx=i, bboxes=boxes))
    return sio.Labels(videos=[video], labeled_frames=lfs)


def _lane_tracks(labels) -> dict:
    """``{lane: {track names}}`` over every tracked box."""
    lanes: dict = {}
    for lf in labels.labeled_frames:
        for b in lf.bboxes:
            if b.track is not None:
                lanes.setdefault(_lane_of(b), set()).add(b.track.name)
    return lanes


def _assert_two_stable_lanes(labels):
    lanes = _lane_tracks(labels)
    assert set(lanes) == {"A", "B"}
    assert all(len(names) == 1 for names in lanes.values()), lanes
    assert lanes["A"] != lanes["B"]


# ──────────────────────────────────────────────────────────────────────
# Carrier resolution
# ──────────────────────────────────────────────────────────────────────


def test_resolve_tracked_carrier_boxes():
    # Box-only labels track the boxes.
    assert resolve_tracked_carrier("keypoints", False, False, True) == BBOX_CARRIER
    # Poses win when there are predicted poses (and no explicit bboxes).
    assert resolve_tracked_carrier("keypoints", False, True, True) == POSE_CARRIER
    # An explicit `bboxes` tracks the boxes even next to poses and masks.
    assert resolve_tracked_carrier("bboxes", True, True, True) == BBOX_CARRIER
    # Masks keep priority over boxes when there is no predicted pose.
    assert resolve_tracked_carrier("keypoints", True, False, True) == MASK_CARRIER
    # `bboxes` on labels without boxes: the historical pose-box feature.
    assert resolve_tracked_carrier("bboxes", False, True, False) == POSE_CARRIER


def test_box_feature_and_support():
    box = sio.PredictedBoundingBox.from_xyxy(1.0, 2.0, 11.0, 7.0, score=0.5)
    np.testing.assert_allclose(get_bbox(box), [1.0, 2.0, 11.0, 7.0])
    assert count_valid_points(box) == 50
    # A sub-pixel box still counts as a detection; a NaN box does not.
    tiny = sio.PredictedBoundingBox.from_xyxy(1.0, 1.0, 1.2, 1.2)
    assert count_valid_points(tiny) == 1
    nan_box = sio.PredictedBoundingBox(x1=np.nan, y1=0.0, x2=1.0, y2=1.0)
    assert count_valid_points(nan_box) == 0
    # A pose still gives the extent of its visible nodes.
    pts = np.array([[0.0, 0.0], [4.0, 3.0], [np.nan, np.nan]])
    np.testing.assert_allclose(get_bbox(pts), [0.0, 0.0, 4.0, 3.0])


def test_extract_detections_bbox_carrier():
    boxes = [
        sio.PredictedBoundingBox.from_xyxy(0.0, 0.0, 10.0, 20.0, score=0.4),
        sio.UserBoundingBox.from_xyxy(50.0, 50.0, 60.0, 60.0),
        sio.PredictedBoundingBox(x1=np.nan, y1=0.0, x2=1.0, y2=1.0, score=0.9),
    ]
    dets = extract_detections(boxes, 3, carrier="bbox", box_padding=0.0)
    assert dets.keypoints is None
    np.testing.assert_allclose(dets.raw_boxes[0], [0.0, 0.0, 10.0, 20.0])
    np.testing.assert_allclose(dets.centroids[1], [55.0, 55.0])
    np.testing.assert_allclose(dets.scores[:2], [0.4, 1.0])
    assert dets.valid.tolist() == [True, True, False]


# ──────────────────────────────────────────────────────────────────────
# Classic tracker
# ──────────────────────────────────────────────────────────────────────


def test_classic_tracks_detector_boxes(video, caplog):
    labels = _make_box_labels(video)
    out = apply_tracking(labels, _box_cfg())
    assert "applying box tracking defaults" in caplog.text
    assert all(len(lf.bboxes) == 2 for lf in out.labeled_frames)
    _assert_two_stable_lanes(out)
    assert len(out.tracks) == 2
    later = [b.tracking_score for lf in out.labeled_frames[1:] for b in lf.bboxes]
    assert all(0.0 < s <= 1.0 for s in later)


def test_classic_box_tracks_survive_save(video, tmp_path):
    out = apply_tracking(_make_box_labels(video), _box_cfg())
    path = tmp_path / "boxes.slp"
    out.save(path)
    loaded = sio.load_slp(path)
    _assert_two_stable_lanes(loaded)


def test_classic_explicit_bboxes_on_poses_keeps_pose_boxes(skeleton, video):
    """No boxes in the labels: `--features bboxes` still scores poses by the box
    around their nodes (the historical meaning)."""
    lfs = []
    for i in range(5):
        insts = [
            sio.PredictedInstance.from_numpy(
                np.array([[x + i, 0.0], [x + i + 10, 5.0]]),
                skeleton=skeleton,
                point_scores=np.ones(2),
                score=1.0,
            )
            for x in (0.0, 100.0)
        ]
        lfs.append(sio.LabeledFrame(video=video, frame_idx=i, instances=insts))
    labels = sio.Labels(videos=[video], skeletons=[skeleton], labeled_frames=lfs)
    out = apply_tracking(labels, TrackerConfig(features="bboxes", scoring_method="iou"))
    assert all(inst.track is not None for lf in out for inst in lf.instances)
    assert len(out.tracks) == 2


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"use_kalman": True, "tracking_target_instance_count": 2}, "motion models"),
        (
            {"tracking_clean_instance_count": 2},
            "cull/clean/connect",
        ),
        ({"features": "keypoints", "features_explicit": True}, "features='bboxes'"),
        (
            {"scoring_method": "oks", "scoring_method_explicit": True},
            "scoring_method='iou'",
        ),
    ],
)
def test_classic_box_mode_refuses_pose_only_options(video, kw, match):
    with pytest.raises(ValueError, match=match):
        apply_tracking(_make_box_labels(video), _box_cfg(**kw))


def test_classic_tracks_user_boxes_and_passes_predicted_through(video):
    """A frame with user boxes tracks those; its predicted boxes stay untracked."""
    lfs = []
    for i in range(4):
        boxes = [_lane_box("A", i, user=True), _lane_box("B", i, user=True)]
        if i == 2:
            boxes.append(_lane_box("A", i))  # a stray prediction
        lfs.append(sio.LabeledFrame(video=video, frame_idx=i, bboxes=boxes))
    out = apply_tracking(sio.Labels(videos=[video], labeled_frames=lfs), _box_cfg())
    lf2 = out.labeled_frames[2]
    assert len(lf2.bboxes) == 3
    assert all(b.track is not None for b in lf2.bboxes if not b.is_predicted)
    assert [b.track for b in lf2.bboxes if b.is_predicted] == [None]
    _assert_two_stable_lanes(out)


def test_classic_box_names_continue_across_videos():
    v1, v2 = sio.Video(filename="a.mp4"), sio.Video(filename="b.mp4")
    l1, l2 = _make_box_labels(v1, frames=3), _make_box_labels(v2, frames=3)
    labels = sio.Labels(
        videos=[v1, v2], labeled_frames=l1.labeled_frames + l2.labeled_frames
    )
    out = apply_tracking(labels, _box_cfg())
    names = {
        lf.video.filename: {b.track.name for b in lf.bboxes}
        for lf in out.labeled_frames
    }
    assert names["a.mp4"].isdisjoint(names["b.mp4"])
    assert len(out.tracks) == 4


# ──────────────────────────────────────────────────────────────────────
# MOT trackers
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tracker", MOT_TRACKER_NAMES)
def test_mot_tracks_detector_boxes(video, tracker):
    """Every MOT tracker tracks a detector's boxes; the appearance trackers read
    the boxes' own re-ID vectors."""
    labels = _make_box_labels(video, frames=12, embed=tracker in APPEARANCE_TRACKERS)
    out = apply_tracking(labels, TrackerConfig(tracker=tracker))
    assert out.provenance["tracking"]["carrier"] == BBOX_CARRIER
    assert all(len(lf.bboxes) == 2 for lf in out.labeled_frames)
    _assert_two_stable_lanes(out)
    # Every box is tracked once its track is confirmed.
    assert all(b.track is not None for b in out.labeled_frames[-1].bboxes)


def test_mot_appearance_tracker_needs_box_vectors(video):
    with pytest.raises(ValueError, match="appearance embedding"):
        apply_tracking(_make_box_labels(video), TrackerConfig(tracker="deepsort"))


def test_mot_explicit_bboxes_without_boxes_raises(skeleton, video):
    inst = sio.PredictedInstance.from_numpy(
        np.array([[0.0, 0.0], [5.0, 5.0]]), skeleton=skeleton, score=1.0
    )
    labels = sio.Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[sio.LabeledFrame(video=video, frame_idx=0, instances=[inst])],
    )
    with pytest.raises(ValueError, match="--features bboxes"):
        apply_tracking(labels, TrackerConfig(tracker="sort", features="bboxes"))


def test_mot_clears_stale_tracks_of_passed_through_boxes(video):
    stale = sio.Track("track_old")
    lfs = []
    for i in range(4):
        boxes = [_lane_box("A", i, user=True), _lane_box("B", i, user=True)]
        boxes.append(_lane_box("A", i, track=stale, tracking_score=1.0))
        lfs.append(sio.LabeledFrame(video=video, frame_idx=i, bboxes=boxes))
    labels = sio.Labels(videos=[video], labeled_frames=lfs, tracks=[stale])
    out = apply_tracking(labels, TrackerConfig(tracker="sort"))
    predicted = [b for lf in out for b in lf.bboxes if b.is_predicted]
    assert predicted and all(b.track is None for b in predicted)
    assert stale not in out.tracks


# ──────────────────────────────────────────────────────────────────────
# Boxes linked to a pose
# ──────────────────────────────────────────────────────────────────────


def _make_linked_labels(skeleton, video, frames=6, unlinked=False):
    """Top-down-with-boxes output: two drifting poses, each with a linked box."""
    lfs = []
    for i in range(frames):
        insts, boxes = [], []
        for x in (0.0, 100.0):
            inst = sio.PredictedInstance.from_numpy(
                np.array([[x + i, 10.0], [x + i + 30, 40.0]]),
                skeleton=skeleton,
                point_scores=np.ones(2),
                score=1.0,
            )
            insts.append(inst)
            boxes.append(
                sio.PredictedBoundingBox.from_xyxy(
                    x + i, 10.0, x + i + 30, 40.0, score=0.9, instance=inst
                )
            )
        if unlinked:
            boxes.append(_lane_box("A", i))
        lfs.append(
            sio.LabeledFrame(video=video, frame_idx=i, instances=insts, bboxes=boxes)
        )
    return sio.Labels(videos=[video], skeletons=[skeleton], labeled_frames=lfs)


@pytest.mark.parametrize("tracker", ["classic", "sort", "bytetrack"])
def test_linked_boxes_take_their_pose_track(skeleton, video, caplog, tracker):
    labels = _make_linked_labels(skeleton, video)
    cfg = _box_cfg(tracker=tracker) if tracker != "classic" else TrackerConfig()
    out = apply_tracking(labels, cfg)
    linked = [b for lf in out for b in lf.bboxes]
    assert linked and all(b.track is b.instance.track for b in linked)
    assert any(b.track is not None for b in linked)
    assert all(
        b.tracking_score == b.instance.tracking_score
        for b in linked
        if b.track is not None
    )
    assert "uses the same track as its pose" in caplog.text
    if tracker != "classic":
        assert out.provenance["tracking"]["carrier"] == POSE_CARRIER


def test_unlinked_boxes_next_to_poses_are_left_alone(skeleton, video):
    """Poses are the tracked carrier; an unlinked box is not tracked by default."""
    out = apply_tracking(
        _make_linked_labels(skeleton, video, unlinked=True), TrackerConfig()
    )
    unlinked = [b for lf in out for b in lf.bboxes if b.instance is None]
    assert unlinked and all(b.track is None for b in unlinked)


def _make_mixed_labels(skeleton, video, frames=8, stray=None):
    """Two drifting animals, 200 px apart. The left one is detected without a pose on
    frame 3 (a box only), and has no box on frame 5 (a pose only). ``stray``: a frame
    with a false detection far from both."""
    lfs = []
    for i in range(frames):
        insts, boxes = [], []
        for k, x in enumerate((0.0, 200.0)):
            inst = sio.PredictedInstance.from_numpy(
                np.array([[x + i, 10.0], [x + i + 30, 40.0]]),
                skeleton=skeleton,
                point_scores=np.ones(2),
                score=1.0,
            )
            box = sio.PredictedBoundingBox.from_xyxy(
                x + i - 4, 6.0, x + i + 34, 44.0, score=0.9
            )
            has_pose, has_box = not (k == 0 and i == 3), not (k == 0 and i == 5)
            if has_pose:
                insts.append(inst)
            if has_box:
                box.instance = inst if has_pose else None
                boxes.append(box)
        if i == stray:
            boxes.append(
                sio.PredictedBoundingBox.from_xyxy(600, 600, 630, 630, score=0.3)
            )
        lfs.append(
            sio.LabeledFrame(video=video, frame_idx=i, instances=insts, bboxes=boxes)
        )
    return sio.Labels(videos=[video], skeletons=[skeleton], labeled_frames=lfs)


def _tracks_by_side(labels) -> dict:
    """``{side: {track names}}`` over poses and boxes; the far corner is "stray"."""
    sides: dict = {}
    for lf in labels.labeled_frames:
        found = [(inst.numpy()[0, 0], inst) for inst in lf.instances]
        found += [(b.x1, b) for b in lf.bboxes]
        for x, obj in found:
            side = "left" if x < 100 else "right" if x < 400 else "stray"
            sides.setdefault(side, set()).add(obj.track.name if obj.track else None)
    return sides


@pytest.mark.parametrize("tracker", ["classic", "sort", "bytetrack", "ocsort"])
def test_bboxes_tracks_each_animal_by_box_or_pose(skeleton, video, tracker):
    """One track per animal through a frame with only its box and one with only its
    pose. Poses and their linked boxes agree, and nothing is removed."""
    out = apply_tracking(
        _make_mixed_labels(skeleton, video),
        (
            TrackerConfig(tracker=tracker, features="bboxes", scoring_method="iou")
            if tracker == "classic"
            else TrackerConfig(tracker=tracker, features="bboxes")
        ),
    )
    sides = _tracks_by_side(out)
    assert set(sides) == {"left", "right"}
    assert all(len(names) == 1 and None not in names for names in sides.values())
    assert sides["left"] != sides["right"]
    assert len(out.tracks) == 2
    assert [len(lf.instances) for lf in out] == [2, 2, 2, 1, 2, 2, 2, 2]
    assert [len(lf.bboxes) for lf in out] == [2, 2, 2, 2, 2, 1, 2, 2]


def test_classic_bboxes_max_tracks_not_used_up_by_stray_box(skeleton, video):
    """A false detection must not take a track slot and so delete an animal's poses."""
    labels = _make_mixed_labels(skeleton, video, stray=0)
    # The right animal only appears on frame 1, after the stray box.
    first = labels.labeled_frames[0]
    first.instances = first.instances[:1]
    first.bboxes = [b for b in first.bboxes if not 100 < b.x1 < 400]
    out = apply_tracking(
        labels,
        TrackerConfig(
            features="bboxes",
            scoring_method="iou",
            candidates_method="local_queues",
            max_tracks=2,
        ),
    )
    sides = _tracks_by_side(out)
    assert sides["stray"] == {None}
    assert len(sides["left"]) == len(sides["right"]) == 1
    assert [len(lf.instances) for lf in out] == [1, 2, 2, 1, 2, 2, 2, 2]


@pytest.mark.parametrize(
    "kw",
    [
        {"tracking_target_instance_count": 2, "tracking_clean_instance_count": 2},
        {"tracking_target_instance_count": 2, "post_connect_single_breaks": True},
        {"use_kalman": True, "tracking_target_instance_count": 2},
        {"link_tracklets": True},
    ],
)
def test_classic_bboxes_with_pose_options_tracks_poses(skeleton, video, caplog, kw):
    """Options that only work on poses are not refused because the file has boxes."""
    out = apply_tracking(
        _make_linked_labels(skeleton, video, unlinked=True),
        TrackerConfig(features="bboxes", scoring_method="iou", **kw),
    )
    assert all(inst.track is not None for lf in out for inst in lf.instances)
    assert "the boxes in the labels are not used" in caplog.text


def test_bboxes_min_new_track_points_counts_pose_nodes(skeleton, video):
    """For a box that stands for a pose, the threshold still counts visible nodes."""
    cfg = {"features": "bboxes", "scoring_method": "iou"}
    kept = apply_tracking(
        _make_linked_labels(skeleton, video),
        TrackerConfig(min_new_track_points=1, **cfg),
    )
    assert len(kept.tracks) == 2
    dropped = apply_tracking(
        _make_linked_labels(skeleton, video),
        TrackerConfig(min_new_track_points=2, **cfg),
    )
    assert not dropped.tracks


def test_box_mode_linked_box_follows_user_instance(skeleton, video, caplog):
    """In box mode (no predicted pose), a user instance is tracked by its linked box,
    next to the unlinked boxes. Its previous track is replaced, as for any pose."""
    mouse = sio.Track("mouse")
    lfs = []
    for i in range(4):
        inst = sio.Instance.from_numpy(
            np.array([[200.0, 10.0], [230.0, 40.0]]), skeleton=skeleton
        )
        inst.track = mouse
        boxes = [
            _lane_box("A", i),
            _lane_box("B", i),
            sio.UserBoundingBox.from_xyxy(200.0, 10.0, 230.0, 40.0, instance=inst),
        ]
        lfs.append(
            sio.LabeledFrame(video=video, frame_idx=i, instances=[inst], bboxes=boxes)
        )
    labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=lfs, tracks=[mouse]
    )
    out = apply_tracking(labels, _box_cfg())
    linked = [b for lf in out for b in lf.bboxes if b.instance is not None]
    assert all(b.track is b.instance.track for b in linked)
    assert len({b.track.name for b in linked}) == 1
    assert mouse not in out.tracks and len(out.tracks) == 3
    unlinked = [b for lf in out for b in lf.bboxes if b.instance is None]
    assert {_lane_of(b) for b in unlinked} == {"A", "B"}
    assert all(b.track is not None for b in unlinked)
    assert "4 pose(s) by their linked box" in caplog.text


# ──────────────────────────────────────────────────────────────────────
# Up-front checks and counting
# ──────────────────────────────────────────────────────────────────────


def test_check_tracking_plan_box_stack():
    # A detector-only stack, unset features: fine.
    check_tracking_plan(
        _box_cfg(),
        has_masks=False,
        has_predicted_instances=False,
        vector_carrier=None,
        has_boxes=True,
    )
    # A motion model cannot track boxes: refused before inference.
    with pytest.raises(ValueError, match="motion models"):
        check_tracking_plan(
            _box_cfg(use_kalman=True, tracking_target_instance_count=2),
            has_masks=False,
            has_predicted_instances=False,
            vector_carrier=None,
            has_boxes=True,
        )


def test_embedding_carriers_counts_unlinked_boxes(skeleton, video):
    labels = _make_box_labels(video, frames=3, embed=True)
    counts = embedding_carriers(labels)
    assert counts.n_bbox == 6 and counts.n_bbox_with == 6
    assert counts.dominant == BBOX_CARRIER
    # Linked boxes are not part of the box carrier.
    linked = embedding_carriers(_make_linked_labels(skeleton, video, frames=2))
    assert linked.n_bbox == 0
