import numpy as np
from typing import List, Tuple
import sleap_io as sio
import pytest
from pathlib import Path
import copy
import torch
from tests.utils.cli import cpu_only_env, sleap_nn_cli
import warnings
from sleap_nn.legacy_predict import run_inference
from sleap_nn.evaluation import (
    compute_instance_area,
    compute_oks,
    compute_distance_match_score,
)
from sleap_nn.evaluation import Evaluator, load_metrics
from loguru import logger
import sys
from sleap_nn.train import train
from _pytest.logging import LogCaptureFixture


@pytest.fixture
def caplog(caplog: LogCaptureFixture):
    handler_id = logger.add(
        caplog.handler,
        format="{message}",
        level=0,
        filter=lambda record: record["level"].no >= caplog.handler.level,
        enqueue=False,  # Set to 'True' if your test is spawning child processes.
    )
    yield caplog
    logger.remove(handler_id)


def test_compute_oks_returns_a_matrix_for_multiple_predictions():
    """`compute_oks` must produce the (n_gt, n_pr) matrix it documents.

    It raised `IndexError` for EVERY n_pr > 1: `ks` is (n_gt, n_pr, n_nodes) but the
    missing-GT mask was applied as a boolean index of shape (n_gt, 1, n_nodes), and
    numpy requires a boolean index to match the indexed array exactly. Latent because
    every in-repo caller passes one prediction at a time (`evaluation.py` inside a
    per-prediction loop, `tracking/tracker.py` as a pairwise scorer), so nothing
    exercised the documented matrix form.
    """
    rng = np.random.default_rng(0)
    for n_gt, n_pr in [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3)]:
        gt = rng.normal(100, 10, (n_gt, 5, 2))
        pr = rng.normal(100, 10, (n_pr, 5, 2))
        assert compute_oks(gt, pr).shape == (n_gt, n_pr)


def test_compute_oks_matrix_matches_per_prediction_columns():
    """Column j of the matrix must equal scoring prediction j on its own.

    Exercises the missing-node paths on both sides, which is where the broken
    masking would have silently changed values rather than raising.
    """
    rng = np.random.default_rng(1)
    gt = rng.normal(100, 10, (3, 5, 2))
    pr = rng.normal(100, 10, (4, 5, 2))
    gt[0, 1] = np.nan  # occluded GT nodes
    gt[2, 3] = np.nan
    pr[1, 0] = np.nan  # a missing predicted node

    matrix = compute_oks(gt, pr)
    columns = np.hstack([compute_oks(gt, pr[j : j + 1]) for j in range(pr.shape[0])])
    np.testing.assert_allclose(matrix, columns, equal_nan=True)


def test_compute_oks_zeroes_the_similarity_of_missing_gt_nodes():
    """A fully-occluded GT instance contributes no keypoint similarity."""
    gt = np.full((1, 4, 2), np.nan)
    gt[0, 0] = [10.0, 10.0]  # a single visible node
    pr = np.tile(np.array([[10.0, 10.0]]), (3, 4, 1))  # 3 predictions, all on it
    oks = compute_oks(gt, pr)
    assert oks.shape == (1, 3)
    # Only the one visible GT node counts, and every prediction sits on it.
    np.testing.assert_allclose(oks, np.ones((1, 3)), atol=1e-6)


def test_compute_oks():
    # Test compute_oks function with the cocoutils implementation
    inst_gt = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")

    # full-match, oks should be 1
    inst_pr = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr)
    np.testing.assert_allclose(oks, 1)

    # with one nan predicted instance
    inst_pr = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr)
    np.testing.assert_allclose(oks, 2 / 3)

    # one additional predicted instance not in ground truth instance
    inst_gt = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    inst_pr = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr)
    np.testing.assert_allclose(oks, 1)

    # both gt and pred instances having nan values
    inst_gt = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    inst_pr = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr)
    np.testing.assert_allclose(oks, 1)

    # Test compute_oks function with the implementation from the paper
    inst_gt = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")
    inst_pr = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr, False)
    np.testing.assert_allclose(oks, 1)

    inst_pr = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr, False)
    np.testing.assert_allclose(oks, 2 / 3)

    inst_gt = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    inst_pr = np.array([[0, 0], [1, 1], [2, 2]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr, use_cocoeval=False)
    np.testing.assert_allclose(oks, 1)

    inst_gt = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    inst_pr = np.array([[0, 0], [1, 1], [np.nan, np.nan]]).astype("float32")
    oks = compute_oks(inst_gt, inst_pr, use_cocoeval=False)
    np.testing.assert_allclose(oks, 1)


def create_labels_two_match_one_missed_inst(minimal_instance):
    # two match instances and one missed user instance

    # Create skeleton.
    skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )

    # Get video.
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    # Create user labelled instance.
    user_inst_1 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [11.4, 13.4],
                [13.6, 15.1],
                [0.3, 9.3],
            ]
        ),
        skeleton=skeleton,
    )

    # Create Predicted Instance.
    pred_inst_1 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [11.2, 17.4],
                [12.8, 15.1],
                [0.3, 10.6],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.8]),
        score=0.7,
    )

    # create second user instance
    user_inst_2 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [1.4, 2.9],
                [30.6, 9.5],
                [40.6, 60.7],
            ]
        ),
        skeleton=skeleton,
    )

    pred_inst_2 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [2.3, 2.2],
                [25.6, 10.0],
                [37.6, np.nan],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.6]),
        score=0.6,
    )

    # create a user instance which shouldn't be matched with other predicted instances
    user_inst_3 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [55.6, 30.2],
                [10.1, 18.5],
                [35.8, 12.0],
            ]
        ),
        skeleton=skeleton,
    )

    # Create labeled frame.
    user_lf = sio.LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[user_inst_1, user_inst_2, user_inst_3, pred_inst_1],
    )
    # Create ground-truth labels.
    user_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[user_lf]
    )

    # Create predicted labels.
    pred_lf = sio.LabeledFrame(
        video=video, frame_idx=0, instances=[pred_inst_1, pred_inst_2]
    )
    pred_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[pred_lf]
    )

    return user_labels, pred_labels


def test_evaluator_two_match_one_missed_inst(minimal_instance):
    # two match instances and one missed user instance

    user_labels, pred_labels = create_labels_two_match_one_missed_inst(minimal_instance)

    eval = Evaluator(user_labels, pred_labels)

    # test _process_frames function. One user instance should be missed.
    assert len(eval.frame_pairs) == 1
    assert len(eval.positive_pairs) == 2
    assert len(eval.false_negatives) == 1

    gt_1, pred_1, _ = eval.positive_pairs[0]
    gt_3 = eval.false_negatives[0]

    points_gt = np.array(
        [
            [11.4, 13.4],
            [13.6, 15.1],
            [0.3, 9.3],
        ]
    )

    points_pred = np.array(
        [
            [11.2, 17.4],
            [12.8, 15.1],
            [0.3, 10.6],
        ]
    )

    # test if the first user labeled instance is matched with the first predicted instance
    assert (gt_1.instance.numpy() == points_gt).all()
    assert (pred_1.instance.numpy() == points_pred).all()

    # test if the false negative instance is the last predicted instance
    points = np.array(
        [
            [55.6, 30.2],
            [10.1, 18.5],
            [35.8, 12.0],
        ]
    )
    assert (gt_3.instance.numpy() == points).all()


def test_compute_distance_match_score():
    # Single jointly-visible node, close prediction -> high score.
    inst_gt = np.array([[np.nan, np.nan], [100.0, 100.0], [np.nan, np.nan]])
    inst_pr_close = np.array([[np.nan, np.nan], [102.0, 101.0], [np.nan, np.nan]])
    score = compute_distance_match_score(inst_gt, inst_pr_close)
    np.testing.assert_allclose(score, 1 - (5**0.5) / 50.0)

    # Same, but beyond the pixel threshold -> score clipped to 0.
    inst_pr_far = np.array([[np.nan, np.nan], [160.0, 100.0], [np.nan, np.nan]])
    score = compute_distance_match_score(inst_gt, inst_pr_far)
    np.testing.assert_allclose(score, 0.0)

    # Exact match -> score of 1.
    score = compute_distance_match_score(inst_gt, inst_gt)
    np.testing.assert_allclose(score, 1.0)

    # No jointly-visible nodes -> score of 0 (no basis for comparison).
    inst_pr_no_overlap = np.array([[1.0, 1.0], [np.nan, np.nan], [2.0, 2.0]])
    score = compute_distance_match_score(inst_gt, inst_pr_no_overlap)
    np.testing.assert_allclose(score, 0.0)


def create_labels_single_visible_keypoint(minimal_instance, pred_offset):
    """One GT instance with a single visible node, and a prediction offset from it."""
    skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    user_inst = sio.Instance.from_numpy(
        points_data=np.array([[np.nan, np.nan], [100.0, 100.0], [np.nan, np.nan]]),
        skeleton=skeleton,
    )
    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [[np.nan, np.nan], [100.0 + pred_offset, 100.0], [np.nan, np.nan]]
        ),
        skeleton=skeleton,
        point_scores=np.array([np.nan, 0.9, np.nan]),
        score=0.9,
    )

    user_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[user_inst])
    user_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[user_lf]
    )

    pred_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[pred_inst])
    pred_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[pred_lf]
    )

    return user_labels, pred_labels


def test_evaluator_single_visible_keypoint_close_prediction_matches(minimal_instance):
    # A single visible GT keypoint with a small (non-pixel-exact) prediction error
    # should match via the distance fallback rather than falling through to a false
    # negative purely because OKS's bbox-area scale collapsed to zero.
    user_labels, pred_labels = create_labels_single_visible_keypoint(
        minimal_instance, pred_offset=2.0
    )
    eval = Evaluator(user_labels, pred_labels)

    assert len(eval.positive_pairs) == 1
    assert len(eval.false_negatives) == 0


def test_evaluator_single_visible_keypoint_far_prediction_still_missed(
    minimal_instance,
):
    # A prediction far enough away (beyond the distance-fallback's pixel threshold)
    # should still be a false negative -- the fallback isn't a rubber stamp.
    user_labels, pred_labels = create_labels_single_visible_keypoint(
        minimal_instance, pred_offset=60.0
    )
    eval = Evaluator(user_labels, pred_labels)

    assert len(eval.positive_pairs) == 0
    assert len(eval.false_negatives) == 1


def test_evaluator_collinear_keypoints_use_distance_fallback(minimal_instance):
    # Two visible GT keypoints that happen to be collinear on an axis also degenerate
    # to a zero-area bbox (see compute_instance_area), and should be routed through
    # the same distance fallback as the single-keypoint case.
    skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    user_inst = sio.Instance.from_numpy(
        points_data=np.array([[100.0, 100.0], [160.0, 100.0], [np.nan, np.nan]]),
        skeleton=skeleton,
    )
    assert compute_instance_area(user_inst.numpy())[0] == 0.0

    pred_inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[101.0, 101.0], [161.0, 101.0], [np.nan, np.nan]]),
        skeleton=skeleton,
        point_scores=np.array([0.9, 0.9, np.nan]),
        score=0.9,
    )

    user_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[user_inst])
    user_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[user_lf]
    )
    pred_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[pred_inst])
    pred_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[pred_lf]
    )

    eval = Evaluator(user_labels, pred_labels)

    assert len(eval.positive_pairs) == 1
    assert len(eval.false_negatives) == 0


def create_labels_no_match_frame_pairs(minimal_instance):
    """Create labels with no matching frame pairs.

    The ground truth has frame_idx=0, but predictions have frame_idx=999,
    so even though videos match (via sleap-io's robust matching), no frames
    will overlap.
    """
    # Create skeleton.
    skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )

    # Get video.
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    # Create user labelled instance.
    user_inst_1 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [11.4, 13.4],
                [13.6, 15.1],
                [0.3, 9.3],
            ]
        ),
        skeleton=skeleton,
    )

    # Create Predicted Instance.
    pred_inst_1 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [11.2, 17.4],
                [12.8, 15.1],
                [0.3, 10.6],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.8]),
        score=0.7,
    )

    # Ground truth at frame_idx=0
    user_lf = sio.LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[user_inst_1],
    )
    # create labels object
    user_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[user_lf]
    )

    # Predictions at frame_idx=999 (no overlap with GT frames)
    # This ensures no frame pairs can be matched even if videos match
    pred_lf = sio.LabeledFrame(video=video, frame_idx=999, instances=[pred_inst_1])

    # create labels object for predicted labeled frames
    pred_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[pred_lf]
    )

    return user_labels, pred_labels


def test_evaluator_no_match_frame_pairs(caplog, minimal_instance):
    # with no match frame pairs
    user_labels, pred_labels = create_labels_no_match_frame_pairs(minimal_instance)
    with caplog.at_level("ERROR"):  # Set the log level to capture ERROR messages
        with pytest.raises(Exception):
            eval = Evaluator(user_labels, pred_labels)
    assert "Empty Frame Pairs. No match found for the video frames" in caplog.text


def create_labels_more_predicted_instances(minimal_instance):
    # with more predicted instances than user labeled instances
    # one user lf with no match frame pair in predicted lf

    # Create skeleton.
    skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )

    # Get video.
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    # create a copy of the video
    video1 = copy.deepcopy(video)
    video1.filename = "test.mp4"

    # Create user labelled instance.
    user_inst_1 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [11.4, 13.4],
                [13.6, 15.1],
                [0.3, 9.3],
            ]
        ),
        skeleton=skeleton,
    )

    # create predicted instance
    pred_inst_1 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [11.2, 17.4],
                [12.8, 13.1],
                [0.7, 10.0],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.8]),
        score=0.8,
    )

    # create second user instance
    user_inst_2 = sio.Instance.from_numpy(
        points_data=np.array(
            [
                [1.4, 2.9],
                [30.6, 9.5],
                [40.6, 60.7],
            ]
        ),
        skeleton=skeleton,
    )

    # create second predicted instance
    pred_inst_2 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [1.3, 2.9],
                [29.6, 9.2],
                [39.6, 59.3],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.6]),
        score=0.7,
    )

    # create a predicted instance with nan values
    pred_inst_3 = sio.PredictedInstance.from_numpy(
        points_data=np.array(
            [
                [np.nan, np.nan],
                [np.nan, np.nan],
                [np.nan, np.nan],
            ]
        ),
        skeleton=skeleton,
        point_scores=np.array([0.7, 0.6, 0.6]),
        score=0.7,
    )

    # create labeled frame with the instances
    user_lf = sio.LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[user_inst_2, user_inst_1],
    )

    # create labeled frame object with different frame index
    user_lf_1 = sio.LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[user_inst_2, user_inst_1],
    )

    # create ground-truth labels object
    user_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[user_lf, user_lf_1]
    )

    pred_lf = sio.LabeledFrame(
        video=video, frame_idx=0, instances=[pred_inst_2, pred_inst_1, pred_inst_3]
    )

    # create a single pred labeled frame
    pred_labels = sio.Labels(
        videos=[video], skeletons=[skeleton], labeled_frames=[pred_lf]
    )

    return user_labels, pred_labels


def test_evaluator_more_predicted_instances(minimal_instance):
    # with more predicted instances than user labeled instances
    # one user lf with no match frame pair in predicted lf

    user_labels, pred_labels = create_labels_more_predicted_instances(minimal_instance)

    eval = Evaluator(user_labels, pred_labels)
    # there should be exactly 2 matching instances for the first userlf and pred lf.
    # The second user lf should be ignored as the frame index is different.
    # third predicted instance with all nans should be ignored
    assert len(eval.frame_pairs) == 1
    assert len(eval.positive_pairs) == 2
    assert len(eval.false_negatives) == 0

    # test voc with no false negative instances and to test the strictly decreasing sorting of precisions
    eval = Evaluator(user_labels, pred_labels)
    voc = eval.voc_metrics(match_score_by="oks")
    assert np.abs(voc["oks_voc.recalls"][0] - 0.5) <= 1e-5

    # test match_instances function for all oks values lower than the threshold. There shouldn't be any match instances
    eval = Evaluator(user_labels, pred_labels, match_threshold=1)
    assert len(eval.frame_pairs) == 1
    assert len(eval.positive_pairs) == 0
    assert len(eval.false_negatives) == 2


def test_evaluator_zero_matched_instances_no_warnings(caplog, minimal_instance):
    """Evaluator.evaluate() with 0 positive pairs must not warn (#719).

    Regression test: a collapsed model (or here, a match_threshold strict
    enough that nothing clears it) produces 0 positive pairs but non-empty
    frame_pairs/false_negatives. mOKS()/pck_metrics()/voc_metrics(pck) used to
    call .mean() on empty arrays unguarded, spamming "Mean of empty slice"
    RuntimeWarnings. This checks the fix: no warnings, one clear log line, and
    well-defined NaN/0 metrics.
    """
    user_labels, pred_labels = create_labels_more_predicted_instances(minimal_instance)
    eval = Evaluator(user_labels, pred_labels, match_threshold=1)
    assert len(eval.positive_pairs) == 0
    assert len(eval.false_negatives) == 2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with caplog.at_level("INFO"):
            metrics = eval.evaluate()

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, [str(w.message) for w in runtime_warnings]
    assert "0 matched instances" in caplog.text

    assert np.isnan(metrics["mOKS"]["mOKS"])
    assert np.isnan(metrics["distance_metrics"]["avg"])
    assert np.isnan(metrics["pck_metrics"]["mPCK"])
    assert np.isnan(metrics["pck_metrics"]["PCK@5"])
    assert metrics["voc_metrics"]["oks_voc.mAP"] == 0
    assert metrics["voc_metrics"]["pck_voc.mAP"] == 0


def test_find_frame_pairs_does_not_mutate_gt_labels():
    """``user_labels_only=True`` must not mutate the caller's GT ``Labels``.

    Regression test: ``find_frame_pairs`` used to do ``lf.instances =
    lf.user_instances`` directly on the ``LabeledFrame`` objects returned by
    ``labels_gt.find(...)``, which are references into the caller's actual
    ``Labels`` object (not copies) -- permanently discarding any
    ``PredictedInstance``s from the real ground-truth object. A second
    ``Evaluator`` built from the same ``labels_gt`` afterward (e.g. with
    ``user_labels_only=False``) would then silently see fewer instances than
    it should.
    """
    skel = sio.Skeleton(nodes=["a", "b"])
    video = sio.Video(filename="dummy.mp4")

    user_inst = sio.Instance.from_numpy(
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32), skeleton=skel
    )
    pred_inst_gt = sio.PredictedInstance.from_numpy(
        points_data=np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        skeleton=skel,
        score=0.9,
    )
    lf_gt = sio.LabeledFrame(
        video=video, frame_idx=0, instances=[user_inst, pred_inst_gt]
    )
    labels_gt = sio.Labels(videos=[video], skeletons=[skel], labeled_frames=[lf_gt])

    pred_inst_pr = sio.PredictedInstance.from_numpy(
        points_data=np.array([[0.1, 0.1], [1.1, 1.1]], dtype=np.float32),
        skeleton=skel,
        score=0.95,
    )
    lf_pr = sio.LabeledFrame(video=video, frame_idx=0, instances=[pred_inst_pr])
    labels_pr = sio.Labels(videos=[video], skeletons=[skel], labeled_frames=[lf_pr])

    assert len(labels_gt.labeled_frames[0].instances) == 2

    Evaluator(labels_gt, labels_pr, user_labels_only=True, match_threshold=100.0)

    # The real GT Labels object must be untouched -- both the user and the
    # predicted instance are still there.
    assert len(labels_gt.labeled_frames[0].instances) == 2


def test_evaluator_metrics(minimal_instance):
    user_labels, pred_labels = create_labels_two_match_one_missed_inst(minimal_instance)
    eval = Evaluator(user_labels, pred_labels)

    # test the compute_instance_area function by computing the area of the bounding box from the instance points.
    user_lf = user_labels[0]
    points_gt = user_lf.numpy()[0]
    area = compute_instance_area(points_gt)
    area[0] == 77.14

    # test compute_dists function which computes the norm of the distance between the two instances.
    # nan values in the instance points should be retained as nan
    dist_dict = eval.dists_dict
    dists = dist_dict["dists"][0]
    calc_dist = np.array([[4.0049968, 0.8, 1.3], [1.140175, 5.024937, np.nan]])
    assert (np.abs(np.array(dists) - calc_dist[0]) <= 1e-5).all()
    dists = np.array(dist_dict["dists"][1])
    assert (np.abs(dists[:-1] - calc_dist[1][:-1]) <= 1e-5).all()
    assert np.isnan(dists[-1])

    # test visibility_metrics function.
    viz_metrics = eval.visibility_metrics()
    assert viz_metrics["precision"] == float(1)
    assert abs(viz_metrics["recall"] - float(0.833333)) <= 1e-5

    # test distance_metrics. The nan values should be ignored while computing the percentiles
    dist_metrics = eval.distance_metrics()
    assert np.abs(dist_metrics["avg"] - 2.4540217) <= 1e-5
    non_nans = np.array([4.0049968, 0.8, 1.3, 1.140175, 5.024937])
    assert dist_metrics["p90"] - np.percentile(non_nans, 90) <= 1e-5

    # test pck metrics
    pck = eval.pck_metrics()
    assert np.abs(pck["mPCK"] - 0.65) <= 1e-5

    # test voc_metrics
    # test the metrics computation with pck
    voc = eval.voc_metrics(match_score_by="pck")
    assert np.abs(voc["pck_voc.recalls"][0] - 0.3333333) <= 1e-5
    prec = np.zeros((101,))
    prec[:34] = float(1) - np.spacing(1)
    assert (voc["pck_voc.precisions"][0] == prec).all()

    # test the metrics computation with oks
    voc = eval.voc_metrics(match_score_by="oks")
    assert np.abs(voc["oks_voc.recalls"][0] - 0.0) <= 1e-5

    # test the input to match_score_by parameter. voc_metrics only accepts oks or pck
    with pytest.raises(
        Exception,
    ):
        eval.voc_metrics(match_score_by="moks")

    # test mOKS which should be the average of the oks values for each positive pairs
    meanOKS_calc = (0.33308048 + 0.067590989) // 2
    assert int(eval.mOKS()["mOKS"]) == meanOKS_calc


def test_evaluator_main(
    minimal_instance,
    tmp_path,
    minimal_instance_centered_instance_ckpt,
    minimal_instance_centroid_ckpt,
):
    output = run_inference(
        model_paths=[minimal_instance_centered_instance_ckpt],
        data_path=minimal_instance.as_posix(),
        make_labels=True,
        max_instances=6,
        output_path=f"{tmp_path}/test.slp",
        device="cpu" if torch.backends.mps.is_available() else "auto",
    )

    import subprocess

    # Build the command to run sleap-nn eval with the required arguments
    cmd = [
        *sleap_nn_cli(),
        "eval",
        "--ground_truth_path",
        minimal_instance.as_posix(),
        "--predicted_path",
        f"{tmp_path}/test.slp",
        "--save_metrics",
        f"{tmp_path}/metrics_test.npz",
    ]
    # Run the command and check for errors
    result = subprocess.run(
        cmd, check=True, capture_output=True, text=True, env=cpu_only_env()
    )
    assert Path(f"{tmp_path}/metrics_test.npz").exists()

    # Load metrics in SLEAP 1.4 format (single "metrics" key)
    metrics_npz = np.load(f"{tmp_path}/metrics_test.npz", allow_pickle=True)
    assert "metrics" in metrics_npz
    metrics = metrics_npz["metrics"].item()
    assert "voc_metrics" in metrics
    assert "mOKS" in metrics
    assert "distance_metrics" in metrics
    assert "pck_metrics" in metrics
    assert "visibility_metrics" in metrics
    voc_metrics = metrics["voc_metrics"]
    assert "pck_voc.mAP" in voc_metrics
    assert "pck_voc.mAR" in voc_metrics
    assert "oks_voc.mAP" in voc_metrics
    assert "oks_voc.mAR" in voc_metrics


# def test_evaluator_logging_empty_frame_pairs(capsys, minimal_instance):
#     """Test that the Evaluator logs an error when there are no matching frame pairs."""

#     # logger.remove()
#     # logger.add(sys.stderr, level="ERROR")
#     # Create user_labels and pred_labels that will lead to empty frame pairs
#     user_labels, pred_labels = create_labels_no_match_frame_pairs(minimal_instance)

#     # Use capsys to capture output
#     with capsys.disabled():  # Disable capturing to see print statements if needed
#         with pytest.raises(Exception):
#             eval = Evaluator(user_labels, pred_labels)
#             eval.voc_metrics(match_score_by="invalid_option")  # This should trigger the error

#     # Capture the output
#     out, err = capsys.readouterr()


#     # Check that the expected log message was captured in standard error
#     assert "Empty Frame Pairs. No match found for the video frames" in err
def test_evaluator_logging_empty_frame_pairs(caplog, minimal_instance):
    """Test that the Evaluator logs an error when there are no matching frame pairs."""
    # Create user_labels and pred_labels that will lead to empty frame pairs
    user_labels, pred_labels = create_labels_no_match_frame_pairs(minimal_instance)

    # Use caplog to capture output
    with caplog.at_level("ERROR"):  # Set the log level to capture ERROR messages
        with pytest.raises(Exception):
            eval = Evaluator(user_labels, pred_labels)
            eval.voc_metrics(
                match_score_by="invalid_option"
            )  # This should trigger the error

    # Check that the expected log message was captured
    assert "Empty Frame Pairs. No match found for the video frames" in caplog.text


def test_load_metrics(single_instance_with_metrics_ckpt, tmp_path):
    """Test load_metrics function (safe by default, explicit allow_pickle opt-in)."""
    import json

    # Test top-level import
    from sleap_nn import load_metrics as load_metrics_top
    from sleap_nn.evaluation import PickledMetricsError

    assert load_metrics_top is load_metrics

    # Legacy pickled .npz without a .json sibling is rejected by default.
    with pytest.raises(PickledMetricsError):
        load_metrics(single_instance_with_metrics_ckpt, split="train")
    with pytest.raises(PickledMetricsError):
        load_metrics(single_instance_with_metrics_ckpt / "train_0_pred_metrics.npz")

    # Test with model folder (old naming format: {split}_{idx}_pred_metrics.npz)
    metrics = load_metrics(
        single_instance_with_metrics_ckpt, split="train", allow_pickle=True
    )
    assert "voc_metrics" in metrics
    assert "mOKS" in metrics
    assert "distance_metrics" in metrics
    assert "pck_metrics" in metrics
    assert "visibility_metrics" in metrics

    # Test with direct .npz file path (explicit opt-in)
    metrics = load_metrics(
        single_instance_with_metrics_ckpt / "train_0_pred_metrics.npz",
        allow_pickle=True,
    )
    assert "voc_metrics" in metrics
    assert "mOKS" in metrics

    # Test with invalid path
    with pytest.raises(FileNotFoundError):
        load_metrics(Path(tmp_path) / "test_load_metrics" / "invalid.npz")

    # Test new format (single "metrics" key)
    new_format_dir = tmp_path / "new_format_model"
    new_format_dir.mkdir()
    test_metrics = {
        "voc_metrics": {"oks_voc.mAP": 0.5},
        "mOKS": {"mOKS": 0.8},
        "distance_metrics": {"avg": 2.5},
        "pck_metrics": {"mPCK": 0.9},
        "visibility_metrics": {"precision": 0.95, "recall": 0.92},
    }
    np.savez_compressed(
        new_format_dir / "metrics.val.0.npz", **{"metrics": test_metrics}
    )
    with pytest.raises(PickledMetricsError):
        load_metrics(new_format_dir, split="val")
    loaded = load_metrics(new_format_dir, split="val", allow_pickle=True)
    assert loaded["mOKS"]["mOKS"] == 0.8
    assert loaded["voc_metrics"]["oks_voc.mAP"] == 0.5

    # Test test->val fallback (no test metrics, should fall back to val)
    loaded_fallback = load_metrics(new_format_dir, split="test", allow_pickle=True)
    assert loaded_fallback["mOKS"]["mOKS"] == 0.8

    # Test dataset_idx parameter
    np.savez_compressed(
        new_format_dir / "metrics.val.1.npz",
        **{
            "metrics": {
                "mOKS": {"mOKS": 0.7},
                **{k: {} for k in test_metrics if k != "mOKS"},
            }
        },
    )
    loaded_idx1 = load_metrics(
        new_format_dir, split="val", dataset_idx=1, allow_pickle=True
    )
    assert loaded_idx1["mOKS"]["mOKS"] == 0.7

    # Test old format (individual keys at top level)
    old_format_dir = tmp_path / "old_format_model"
    old_format_dir.mkdir()
    np.savez_compressed(
        old_format_dir / "val_0_pred_metrics.npz",
        voc_metrics={"oks_voc.mAP": 0.6},
        mOKS={"mOKS": 0.75},
        distance_metrics={"avg": 3.0},
        pck_metrics={"mPCK": 0.85},
        visibility_metrics={"precision": 0.9},
    )
    loaded_old = load_metrics(old_format_dir, split="val", allow_pickle=True)
    assert loaded_old["mOKS"]["mOKS"] == 0.75
    assert loaded_old["voc_metrics"]["oks_voc.mAP"] == 0.6

    # Pure-JSON metrics sibling loads safely without allow_pickle, and is
    # preferred over a sibling .npz.
    json_dir = tmp_path / "json_model"
    json_dir.mkdir()
    (json_dir / "metrics.val.0.json").write_text(json.dumps(test_metrics))
    loaded_json = load_metrics(json_dir, split="val")
    assert loaded_json["mOKS"]["mOKS"] == 0.8
    assert load_metrics(json_dir / "metrics.val.0.json")["mOKS"]["mOKS"] == 0.8

    # Pure-numeric .npz (e.g. embedding retrieval metrics) loads without pickle.
    emb_dir = tmp_path / "emb_model"
    emb_dir.mkdir()
    np.savez(
        emb_dir / "metrics.val.0.npz",
        rank1=0.9,
        mAP=0.85,
        auc=0.95,
        eer=0.05,
        knn_acc=0.88,
        n_no_positive_queries=0,
    )
    loaded_emb = load_metrics(emb_dir, split="val")
    assert loaded_emb["rank1"] == pytest.approx(0.9)
    assert loaded_emb["auc"] == pytest.approx(0.95)


def test_load_metrics_never_executes_pickle_by_default(tmp_path):
    """A hostile pickled .npz must never execute under default load_metrics()."""
    import json

    from sleap_nn.evaluation import PickledMetricsError

    marker = tmp_path / "pwned.txt"

    class _Exploit:
        def __reduce__(self):
            return (Path.write_text, (marker, "executed"))

    # Case 1: hostile .npz alone raises PickledMetricsError without executing.
    npz_only_dir = tmp_path / "npz_only"
    npz_only_dir.mkdir()
    np.savez(
        npz_only_dir / "metrics.val.0.npz", metrics=np.array(_Exploit(), dtype=object)
    )
    with pytest.raises(PickledMetricsError):
        load_metrics(npz_only_dir, split="val")
    assert not marker.exists()

    # Case 2: hostile .npz next to a .json sibling loads .json without touching .npz.
    with_json_dir = tmp_path / "with_json"
    with_json_dir.mkdir()
    np.savez(
        with_json_dir / "metrics.val.0.npz", metrics=np.array(_Exploit(), dtype=object)
    )
    (with_json_dir / "metrics.val.0.json").write_text(
        json.dumps({"mOKS": {"mOKS": 0.77}})
    )
    loaded = load_metrics(with_json_dir, split="val")
    assert loaded["mOKS"]["mOKS"] == 0.77
    assert not marker.exists()


def test_embedding_split_eval_emits_json_sibling(tmp_path, monkeypatch):
    """``_run_embedding_split_eval`` writes pure-numeric .npz AND .json sibling."""
    import json
    from omegaconf import OmegaConf
    import sleap_io as sio

    from sleap_nn.train import _run_embedding_split_eval

    # 4 embeddings across 2 distinct identities so retrieval metrics are well-defined.
    emb = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]], dtype=np.float32)
    groups = np.array(["a", "a", "b", "b"])
    monkeypatch.setattr(
        "sleap_nn.inference.embedding.embed_labels_for_eval",
        lambda run_path, labels, device="cpu": (emb, groups),
    )

    cfg = OmegaConf.create({"trainer_config": {"use_wandb": False}})
    metrics_path = tmp_path / "metrics.val.0.npz"
    res = _run_embedding_split_eval(
        config=cfg,
        d_name="val.0",
        path=sio.Labels(),
        run_path=tmp_path,
        metrics_path=metrics_path,
        device="cpu",
    )
    assert res is not None
    assert metrics_path.exists()
    json_path = tmp_path / "metrics.val.0.json"
    assert json_path.exists()

    # Both files load cleanly without allow_pickle.
    json_loaded = json.loads(json_path.read_text())
    assert json_loaded["rank1"] == pytest.approx(1.0)
    assert load_metrics(tmp_path, split="val")["rank1"] == pytest.approx(1.0)
    assert load_metrics(metrics_path)["rank1"] == pytest.approx(1.0)


def _representative_metrics():
    """A metrics dict mirroring ``Evaluator.evaluate()`` (OKS mode) output.

    Uses numpy scalars/arrays and embedded NaNs to exercise the JSON-safe
    conversion the same way a real ``run_evaluation`` result would.
    """
    return {
        "voc_metrics": {
            "oks_voc.match_score_thresholds": np.linspace(0.5, 0.95, 10),
            "oks_voc.recall_thresholds": np.linspace(0, 1, 101),
            "oks_voc.match_scores": np.array([0.9, 0.7, 0.3]),
            "oks_voc.precisions": np.ones((10, 101)),
            "oks_voc.recalls": np.array([0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.0, 0, 0, 0]),
            "oks_voc.AP": np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0, 0, 0, 0]),
            "oks_voc.AR": np.array([0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0, 0, 0, 0]),
            "oks_voc.mAP": np.float64(0.235),
            "oks_voc.mAR": np.float64(0.32),
            "pck_voc.match_score_thresholds": np.linspace(0.5, 0.95, 10),
            "pck_voc.recall_thresholds": np.linspace(0, 1, 101),
            "pck_voc.match_scores": np.array([0.95, 0.75, 0.35]),
            "pck_voc.precisions": np.ones((10, 101)),
            "pck_voc.recalls": np.array([0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0]),
            "pck_voc.AP": np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0]),
            "pck_voc.AR": np.array([0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0]),
            "pck_voc.mAP": np.float64(0.28),
            "pck_voc.mAR": np.float64(0.38),
        },
        "mOKS": {"mOKS": np.float64(0.6543)},
        "distance_metrics": {
            "frame_idxs": [0, 1],
            "video_paths": ["/data/vid.mp4", "/data/vid.mp4"],
            # (n_pairs, n_nodes) with a missing node (NaN) -> must become null.
            "dists": np.array([[1.5, np.nan], [2.0, 3.0]]),
            "avg": np.float64(2.1667),
            "p50": np.float64(2.0),
            "p75": np.float64(2.5),
            "p90": np.float64(2.8),
            "p95": np.float64(2.9),
            "p99": np.float64(2.99),
        },
        "pck_metrics": {
            "thresholds": np.linspace(1, 10, 10),
            "pcks": np.ones((2, 2, 10), dtype=bool),
            "mPCK_parts": np.array([0.5, 0.5]),
            "mPCK": np.float64(0.5),
            "PCK@5": np.float64(0.75),
            "PCK@10": np.float64(0.9),
        },
        "visibility_metrics": {
            "tp": np.int64(3),
            "fp": np.int64(1),
            "tn": np.int64(0),
            "fn": np.int64(1),
            "precision": np.float64(0.75),
            "recall": np.float64(0.75),
        },
    }


def test_metrics_to_json_safe_conversions():
    """``_metrics_to_json_safe`` maps numpy -> python and NaN/Inf -> None."""
    from sleap_nn.evaluation import _metrics_to_json_safe

    # numpy scalars -> python scalars
    assert _metrics_to_json_safe(np.float64(1.5)) == 1.5
    assert isinstance(_metrics_to_json_safe(np.float64(1.5)), float)
    assert _metrics_to_json_safe(np.int64(3)) == 3
    assert isinstance(_metrics_to_json_safe(np.int64(3)), int)
    assert _metrics_to_json_safe(np.bool_(True)) is True

    # non-finite floats -> None (JSON null), never the string "NaN"
    assert _metrics_to_json_safe(np.float64("nan")) is None
    assert _metrics_to_json_safe(float("nan")) is None
    assert _metrics_to_json_safe(float("inf")) is None
    assert _metrics_to_json_safe(float("-inf")) is None

    # ndarray -> nested lists, NaN inside -> None
    out = _metrics_to_json_safe(np.array([[1.0, np.nan], [2.0, 3.0]]))
    assert out == [[1.0, None], [2.0, 3.0]]

    # passthrough for native types
    assert _metrics_to_json_safe("train") == "train"
    assert _metrics_to_json_safe({"a": [np.int64(1), np.float64(2.0)]}) == {
        "a": [1, 2.0]
    }


def test_write_metrics_emits_json_sibling(tmp_path):
    """``_write_metrics`` writes the .npz AND a JSON sibling matching it.

    Mirrors the existing metrics-write test but exercises the writer directly
    on a representative metrics dict (no heavy inference/subprocess needed):
    the JSON sibling exists, ``json.load`` parses it, NaN is serialized as
    ``null`` (JSON ``None``), and scalar values match the pickled ``.npz``.
    """
    import json

    from sleap_nn.evaluation import _write_metrics

    metrics = _representative_metrics()
    save_path = tmp_path / "metrics.val.0.npz"
    _write_metrics(save_path, metrics)

    json_path = tmp_path / "metrics.val.0.json"
    assert save_path.exists()
    assert json_path.exists()

    # JSON must be valid and parseable (strict=True rejects bare NaN/Infinity).
    with open(json_path) as f:
        loaded = json.load(f, parse_constant=_reject_non_json_constant)

    # Same nested structure the app loader expects.
    assert set(loaded.keys()) == {
        "voc_metrics",
        "mOKS",
        "distance_metrics",
        "pck_metrics",
        "visibility_metrics",
    }

    # NaN in the dists matrix serialized as null (None), not "NaN".
    assert loaded["distance_metrics"]["dists"] == [[1.5, None], [2.0, 3.0]]

    # Scalar values match the npz round-trip.
    npz = np.load(save_path, allow_pickle=True)
    npz_metrics = npz["metrics"].item()
    assert loaded["mOKS"]["mOKS"] == pytest.approx(float(npz_metrics["mOKS"]["mOKS"]))
    assert loaded["voc_metrics"]["oks_voc.mAP"] == pytest.approx(
        float(npz_metrics["voc_metrics"]["oks_voc.mAP"])
    )
    assert loaded["pck_metrics"]["PCK@5"] == pytest.approx(
        float(npz_metrics["pck_metrics"]["PCK@5"])
    )
    assert loaded["visibility_metrics"]["tp"] == int(
        npz_metrics["visibility_metrics"]["tp"]
    )

    # `pcks` (a large n_pairs x n_nodes x n_thresholds boolean array) is pruned
    # from the JSON view to avoid bloat, but retained in the pickled .npz.
    assert "pcks" not in loaded["pck_metrics"]
    assert "pcks" in npz_metrics["pck_metrics"]
    # The small, useful PCK scalars survive the prune.
    assert loaded["pck_metrics"]["mPCK"] == pytest.approx(0.5)

    # App-loader key shapes: precisions is number[][], AP/recalls are number[].
    assert isinstance(loaded["voc_metrics"]["oks_voc.precisions"], list)
    assert isinstance(loaded["voc_metrics"]["oks_voc.precisions"][0], list)
    assert isinstance(loaded["voc_metrics"]["oks_voc.AP"], list)
    assert isinstance(loaded["distance_metrics"]["frame_idxs"], list)
    assert loaded["distance_metrics"]["video_paths"] == [
        "/data/vid.mp4",
        "/data/vid.mp4",
    ]


def _reject_non_json_constant(name):  # pragma: no cover - only fires on bad JSON
    raise AssertionError(f"non-JSON constant {name!r} present in output")


# ---------------------------------------------------------------------------
# Centroid-only / single-node distance evaluation
# ---------------------------------------------------------------------------

from sleap_nn.evaluation import compute_gt_centroids, run_evaluation, match_centroids
from sleap_nn.data.instance_centroids import generate_centroids


@pytest.mark.parametrize("anchor_ind", [None, 0, 1])
def test_compute_gt_centroids_parity_with_generate_centroids(anchor_ind):
    """compute_gt_centroids must EXACTLY mirror generate_centroids (#586)."""
    # Multi-node poses: anchor-visible, anchor-NaN->mean, all-NaN.
    poses = np.array(
        [
            # Anchor visible (all nodes visible).
            [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
            # Anchor (node 0 and node 1) NaN -> mean of visible nodes.
            [[np.nan, np.nan], [np.nan, np.nan], [5.0, 7.0]],
            # All nodes NaN -> NaN centroid.
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]],
            # Partially visible, anchor present for ind 0/1.
            [[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan]],
        ],
        dtype=np.float32,
    )

    expected = generate_centroids(
        torch.from_numpy(poses), anchor_ind=anchor_ind
    ).numpy()
    got = compute_gt_centroids(poses, anchor_ind=anchor_ind)

    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("anchor_ind", [None, 0])
def test_compute_gt_centroids_single_node(anchor_ind):
    """Parity on 1-node poses (the collapsed centroid skeleton case)."""
    poses = np.array(
        [
            [[12.0, 34.0]],
            [[np.nan, np.nan]],
        ],
        dtype=np.float32,
    )
    expected = generate_centroids(
        torch.from_numpy(poses), anchor_ind=anchor_ind
    ).numpy()
    got = compute_gt_centroids(poses, anchor_ind=anchor_ind)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_compute_gt_centroids_anchor_nan_falls_back_to_mean():
    """When the anchor node is NaN, fall back to mean-of-visible (not bbox)."""
    # Single instance, anchor (node 0) is NaN.
    pose = np.array([[np.nan, np.nan], [0.0, 0.0], [10.0, 20.0]], dtype=np.float32)
    got = compute_gt_centroids(pose, anchor_ind=0)
    # Mean of the two visible nodes = (5, 10). Bbox midpoint would also be
    # (5, 10) here, so use an asymmetric extra node to disambiguate.
    pose2 = np.array(
        [[np.nan, np.nan], [0.0, 0.0], [0.0, 0.0], [9.0, 30.0]], dtype=np.float32
    )
    got2 = compute_gt_centroids(pose2, anchor_ind=0)
    # Mean of visible = (3, 10); bbox midpoint would be (4.5, 15).
    np.testing.assert_allclose(got, [5.0, 10.0])
    np.testing.assert_allclose(got2, [3.0, 10.0])


def _make_centroid_labels(minimal_instance):
    """Build (gt_multi_node, pred_single_node) labels for centroid eval.

    GT is a 3-node skeleton; predictions use a single-node ('centroid')
    skeleton. Two GT instances should match two predicted centroids; one GT is
    a false negative (no nearby prediction); one prediction is a false positive
    (just beyond the match threshold).
    """
    gt_skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )
    centroid_skeleton = sio.get_centroid_skeleton()

    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    # GT instance A: mean of visible nodes = (10, 10).
    gt_a = sio.Instance.from_numpy(
        points_data=np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]]),
        skeleton=gt_skeleton,
    )
    # GT instance B: mean of visible nodes = (100, 100).
    gt_b = sio.Instance.from_numpy(
        points_data=np.array([[90.0, 90.0], [100.0, 100.0], [110.0, 110.0]]),
        skeleton=gt_skeleton,
    )
    # GT instance C: mean = (500, 500) -> false negative (no nearby pred).
    gt_c = sio.Instance.from_numpy(
        points_data=np.array([[490.0, 490.0], [500.0, 500.0], [510.0, 510.0]]),
        skeleton=gt_skeleton,
    )

    gt_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[gt_a, gt_b, gt_c])
    gt_labels = sio.Labels(
        videos=[video], skeletons=[gt_skeleton], labeled_frames=[gt_lf]
    )

    # Pred near A (dist ~3 px) and near B (dist ~4 px) -> true positives.
    pred_a = sio.PredictedInstance.from_numpy(
        points_data=np.array([[13.0, 10.0]]),
        skeleton=centroid_skeleton,
        point_scores=np.array([0.9]),
        score=0.9,
    )
    pred_b = sio.PredictedInstance.from_numpy(
        points_data=np.array([[100.0, 96.0]]),
        skeleton=centroid_skeleton,
        point_scores=np.array([0.8]),
        score=0.8,
    )
    # Pred just beyond threshold from C: C is at (500, 500); place pred at
    # (560, 500) -> dist 60 > threshold 50 -> false positive (+ C is FN).
    pred_fp = sio.PredictedInstance.from_numpy(
        points_data=np.array([[560.0, 500.0]]),
        skeleton=centroid_skeleton,
        point_scores=np.array([0.7]),
        score=0.7,
    )

    pred_lf = sio.LabeledFrame(
        video=video, frame_idx=0, instances=[pred_a, pred_b, pred_fp]
    )
    pred_labels = sio.Labels(
        videos=[video], skeletons=[centroid_skeleton], labeled_frames=[pred_lf]
    )

    return gt_labels, pred_labels


def test_evaluator_centroid_match(minimal_instance):
    """Evaluator(match_method='centroid') TP/FP/FN + detection + distance."""
    gt_labels, pred_labels = _make_centroid_labels(minimal_instance)

    evaluator = Evaluator(
        gt_labels,
        pred_labels,
        match_threshold=50.0,
        match_method="centroid",
        anchor_ind=None,  # mean-of-visible-nodes centroid
    )

    # 2 true positives, 1 false positive (pred_fp), 1 false negative (gt_c).
    assert len(evaluator.positive_pairs) == 2
    assert len(evaluator.false_positives) == 1
    assert len(evaluator.false_negatives) == 1

    det = evaluator.detection_metrics()
    assert det["n_tp"] == 2
    assert det["n_fp"] == 1
    assert det["n_fn"] == 1
    # precision = 2/3, recall = 2/3, f1 = 2/3.
    np.testing.assert_allclose(det["precision"], 2 / 3)
    np.testing.assert_allclose(det["recall"], 2 / 3)
    np.testing.assert_allclose(det["f1"], 2 / 3)

    # Localization distances: A=3 px, B=4 px.
    np.testing.assert_allclose(sorted(evaluator.dists_dict["dists"]), [3.0, 4.0])
    np.testing.assert_allclose(det["avg"], 3.5)
    for key in ("p50", "p75", "p90", "p95", "p99"):
        assert not np.isnan(det[key])

    # evaluate() returns only detection + distance metrics (no OKS/PCK/etc.).
    metrics = evaluator.evaluate()
    assert set(metrics.keys()) == {"detection_metrics", "distance_metrics"}
    assert "voc_metrics" not in metrics
    assert "mOKS" not in metrics


def test_evaluator_centroid_handles_fully_occluded_gt(minimal_instance):
    """Regression: a fully-occluded (all-NaN) GT instance must NOT crash
    centroid matching (scipy cdist/linear_sum_assignment reject NaN). It is
    counted as a false negative.
    """
    gt_skeleton = sio.Skeleton(
        nodes=["head", "thorax", "abdomen"],
        edges=[("head", "thorax"), ("thorax", "abdomen")],
    )
    centroid_skeleton = sio.get_centroid_skeleton()
    video = sio.load_slp(minimal_instance).videos[0]

    gt_match = sio.Instance.from_numpy(
        points_data=np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]]),  # mean (10,10)
        skeleton=gt_skeleton,
    )
    gt_occluded = sio.Instance.from_numpy(
        points_data=np.full((3, 2), np.nan),  # fully occluded -> centroid NaN
        skeleton=gt_skeleton,
    )
    gt_lf = sio.LabeledFrame(
        video=video, frame_idx=0, instances=[gt_match, gt_occluded]
    )
    gt_labels = sio.Labels(
        videos=[video], skeletons=[gt_skeleton], labeled_frames=[gt_lf]
    )
    pred = sio.PredictedInstance.from_numpy(
        points_data=np.array([[11.0, 10.0]]),  # ~1px from gt_match
        skeleton=centroid_skeleton,
        point_scores=np.array([0.9]),
        score=0.9,
    )
    pred_labels = sio.Labels(
        videos=[video],
        skeletons=[centroid_skeleton],
        labeled_frames=[sio.LabeledFrame(video=video, frame_idx=0, instances=[pred])],
    )

    # Must not raise.
    evaluator = Evaluator(
        gt_labels,
        pred_labels,
        match_threshold=50.0,
        match_method="centroid",
        anchor_ind=None,
    )
    det = evaluator.detection_metrics()
    assert (det["n_tp"], det["n_fp"], det["n_fn"]) == (1, 0, 1)


def test_evaluator_centroid_middle_occluded_fn_attribution(minimal_instance):
    """An occluded GT between two matched GTs: the NaN-filter index map must
    keep TP/FN attribution and matched distances correct.
    """
    gt_skeleton = sio.Skeleton(nodes=["a", "b"], edges=[("a", "b")])
    centroid_skeleton = sio.get_centroid_skeleton()
    video = sio.load_slp(minimal_instance).videos[0]

    gt_a = sio.Instance.from_numpy(
        points_data=np.array([[10.0, 10.0], [10.0, 10.0]]), skeleton=gt_skeleton
    )
    gt_mid = sio.Instance.from_numpy(
        points_data=np.full((2, 2), np.nan), skeleton=gt_skeleton
    )
    gt_c = sio.Instance.from_numpy(
        points_data=np.array([[200.0, 200.0], [200.0, 200.0]]), skeleton=gt_skeleton
    )
    gt_labels = sio.Labels(
        videos=[video],
        skeletons=[gt_skeleton],
        labeled_frames=[
            sio.LabeledFrame(video=video, frame_idx=0, instances=[gt_a, gt_mid, gt_c])
        ],
    )
    pred_a = sio.PredictedInstance.from_numpy(
        points_data=np.array([[12.0, 10.0]]),  # ~2px from gt_a
        skeleton=centroid_skeleton,
        point_scores=np.array([0.9]),
        score=0.9,
    )
    pred_c = sio.PredictedInstance.from_numpy(
        points_data=np.array([[200.0, 205.0]]),  # 5px from gt_c
        skeleton=centroid_skeleton,
        point_scores=np.array([0.8]),
        score=0.8,
    )
    pred_labels = sio.Labels(
        videos=[video],
        skeletons=[centroid_skeleton],
        labeled_frames=[
            sio.LabeledFrame(video=video, frame_idx=0, instances=[pred_a, pred_c])
        ],
    )

    evaluator = Evaluator(
        gt_labels,
        pred_labels,
        match_threshold=50.0,
        match_method="centroid",
        anchor_ind=None,
    )
    det = evaluator.detection_metrics()
    assert (det["n_tp"], det["n_fp"], det["n_fn"]) == (2, 0, 1)
    np.testing.assert_allclose(sorted(evaluator.dists_dict["dists"]), [2.0, 5.0])


def test_evaluator_centroid_pred_just_beyond_threshold(minimal_instance):
    """A prediction just beyond threshold becomes FP + its GT becomes FN."""
    gt_skeleton = sio.Skeleton(nodes=["a", "b"], edges=[("a", "b")])
    centroid_skeleton = sio.get_centroid_skeleton()
    min_labels = sio.load_slp(minimal_instance)
    video = min_labels.videos[0]

    # GT centroid (mean of visible) at (50, 50).
    gt = sio.Instance.from_numpy(
        points_data=np.array([[40.0, 50.0], [60.0, 50.0]]),
        skeleton=gt_skeleton,
    )
    gt_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[gt])
    gt_labels = sio.Labels(
        videos=[video], skeletons=[gt_skeleton], labeled_frames=[gt_lf]
    )

    # Pred at (61, 50) -> dist 11 from GT centroid.
    pred = sio.PredictedInstance.from_numpy(
        points_data=np.array([[61.0, 50.0]]),
        skeleton=centroid_skeleton,
        point_scores=np.array([0.9]),
        score=0.9,
    )
    pred_lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[pred])
    pred_labels = sio.Labels(
        videos=[video], skeletons=[centroid_skeleton], labeled_frames=[pred_lf]
    )

    # threshold 10 < dist 11 -> FP + FN, no match.
    evaluator = Evaluator(
        gt_labels, pred_labels, match_threshold=10.0, match_method="centroid"
    )
    assert len(evaluator.positive_pairs) == 0
    assert len(evaluator.false_positives) == 1
    assert len(evaluator.false_negatives) == 1
    det = evaluator.detection_metrics()
    assert det["precision"] == 0.0
    assert det["recall"] == 0.0
    assert det["f1"] == 0.0
    assert np.isnan(det["avg"])

    # threshold 12 > dist 11 -> matched.
    evaluator2 = Evaluator(
        gt_labels, pred_labels, match_threshold=12.0, match_method="centroid"
    )
    assert len(evaluator2.positive_pairs) == 1
    assert len(evaluator2.false_positives) == 0
    assert len(evaluator2.false_negatives) == 0
    np.testing.assert_allclose(evaluator2.detection_metrics()["avg"], 11.0)


def test_run_evaluation_auto_detects_centroid(minimal_instance, tmp_path):
    """run_evaluation auto-detects centroid mode for a single-node prediction."""
    gt_labels, pred_labels = _make_centroid_labels(minimal_instance)

    gt_path = tmp_path / "gt.slp"
    pred_path = tmp_path / "pred.slp"
    sio.save_slp(gt_labels, gt_path.as_posix())
    sio.save_slp(pred_labels, pred_path.as_posix())

    metrics = run_evaluation(
        ground_truth_path=gt_path.as_posix(),
        predicted_path=pred_path.as_posix(),
        match_method="auto",
        user_labels_only=False,
    )

    # Centroid mode -> detection + distance metrics, no OKS VOC keys.
    assert set(metrics.keys()) == {"detection_metrics", "distance_metrics"}
    assert "voc_metrics" not in metrics
    assert "mOKS" not in metrics
    det = metrics["detection_metrics"]
    assert det["n_tp"] == 2
    assert det["n_fp"] == 1
    assert det["n_fn"] == 1


def test_run_evaluation_skips_on_zero_predicted_instances(minimal_instance, tmp_path):
    """run_evaluation() returns None and skips metric computation entirely
    when predictions have frames but zero usable instances anywhere (#719) --
    not just when the predicted file has zero frames. No metrics file is
    written either.
    """
    user_labels, pred_labels = create_labels_more_predicted_instances(minimal_instance)

    # Strip all instances from the predicted frame but keep it -- both
    # predictor pipelines retain empty-detection frames by default.
    pred_lf = pred_labels[0]
    empty_pred_labels = sio.Labels(
        videos=pred_labels.videos,
        skeletons=pred_labels.skeletons,
        labeled_frames=[
            sio.LabeledFrame(
                video=pred_lf.video, frame_idx=pred_lf.frame_idx, instances=[]
            )
        ],
    )

    gt_path = tmp_path / "gt.slp"
    pred_path = tmp_path / "pred.slp"
    metrics_path = tmp_path / "metrics.npz"
    sio.save_slp(user_labels, gt_path.as_posix())
    sio.save_slp(empty_pred_labels, pred_path.as_posix())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics = run_evaluation(
            ground_truth_path=gt_path.as_posix(),
            predicted_path=pred_path.as_posix(),
            save_metrics=metrics_path.as_posix(),
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, [str(w.message) for w in runtime_warnings]
    assert metrics is None
    assert not metrics_path.exists()


class TestEmbeddingRetrievalMetrics:
    """Retrieval / verification / leave-self-out metrics for the embedding model."""

    @staticmethod
    def _separable():
        """Two well-separated identity clusters in 8-D (rank1 == 1)."""
        rng = np.random.RandomState(0)
        a = np.array([1.0, 0, 0, 0, 0, 0, 0, 0]) + 0.01 * rng.randn(10, 8)
        b = np.array([0, 1.0, 0, 0, 0, 0, 0, 0]) + 0.01 * rng.randn(10, 8)
        emb = np.concatenate([a, b], axis=0)
        y = np.array([0] * 10 + [1] * 10)
        return emb, y

    def test_leave_self_out_separable_is_perfect(self):
        """Cleanly separated clusters -> rank1 == mAP == 1, kNN == 1."""
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        emb, y = self._separable()
        m = embedding_leave_self_out_eval(emb, y)
        assert m["rank1"] == 1.0
        assert m["mAP"] == 1.0
        assert m["knn_acc"] == 1.0
        assert m["auc"] == 1.0

    def test_leave_self_out_excludes_self(self):
        """rank1 must reflect the NEAREST OTHER item, not the (trivial) self-match.

        Each item's nearest OTHER item belongs to a different identity (its own
        identity's other item points the opposite way), so rank1 == 0 -- with the
        self-match counted it would be 1.
        """
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        emb = np.array([[1.0, 0.0], [-1.0, 0.0], [0.95, 0.31], [-0.95, 0.31]])
        y = np.array([0, 0, 1, 1])
        m = embedding_leave_self_out_eval(emb, y)
        assert m["rank1"] == 0.0
        assert m["n_no_positive_queries"] == 0

    def test_leave_self_out_keys(self):
        """The metrics dict has the full retrieval/verification/kNN key set."""
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        emb, y = self._separable()
        m = embedding_leave_self_out_eval(emb, y)
        assert set(m.keys()) == {
            "rank1",
            "mAP",
            "auc",
            "eer",
            "knn_acc",
            "n_no_positive_queries",
        }

    def test_singleton_identities_are_not_scored(self):
        """A query whose identity appears once has nothing to retrieve (standard CMC).

        It used to count as a miss in rank-1 and kNN while mAP silently dropped it:
        a perfect embedding with 3 singleton identities scored rank-1 0.909 against
        mAP 1.0. Now all three leave it out, and the count is reported.
        """
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        rng = np.random.default_rng(0)
        centers = rng.normal(size=(6, 16))
        y = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3, 4, 5])
        emb = centers[y] + 0.01 * rng.normal(size=(len(y), 16))

        m = embedding_leave_self_out_eval(emb, y)

        assert m["rank1"] == 1.0
        assert m["knn_acc"] == 1.0
        assert m["mAP"] == 1.0
        assert m["n_no_positive_queries"] == 3

    def test_all_singletons_score_nothing(self):
        """With no query that has a positive, rank-1 / mAP / kNN are undefined (NaN)."""
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        emb = np.random.default_rng(1).normal(size=(6, 8))
        m = embedding_leave_self_out_eval(emb, np.arange(6))

        assert all(np.isnan(m[key]) for key in ("rank1", "mAP", "knn_acc"))
        # Every pair is a different-identity pair: no AUC / EER either.
        assert np.isnan(m["auc"]) and np.isnan(m["eer"])
        assert m["n_no_positive_queries"] == 6

    def test_knn_vote_ignores_negative_similarities(self):
        """A label with no neighbour can no longer win on all-negative similarities.

        Item 0's two nearest items are both its own identity, but at a negative
        cosine. Summing raw similarities gave its label a negative vote, which lost to
        the 0 of a label no neighbour had. Clipped at 0, only the neighbours' labels
        compete. Every other item's neighbours are positively similar, so it is the
        only prediction that changes (6/7 -> 7/7).
        """
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        emb = np.array(
            [
                [1.0, 0.0, 0.0],  # item 0: identity 1
                [-0.1, 1.0, 0.02],  # identity 1, cosine ~ -0.1 to item 0
                [-0.1, 1.0, -0.02],
                [-0.1, -1.0, 0.02],
                [-0.1, -1.0, -0.02],
                [-1.0, 0.01, 0.05],  # identity 0, cosine ~ -1 to item 0
                [-1.0, -0.01, -0.05],
            ]
        )
        y = np.array([1, 1, 1, 1, 1, 0, 0])

        m = embedding_leave_self_out_eval(emb, y, k=2)

        assert m["knn_acc"] == 1.0
        assert m["rank1"] == 1.0

    @pytest.mark.parametrize("corruption", ["all_nan", "some_nan", "one_inf"])
    def test_nonfinite_embeddings_score_nan(self, corruption):
        """A diverged model's NaN/inf embeddings score NaN, never a perfect match.

        NaN similarities sort after every number, so a NaN query's self-match was
        ranked first and counted as a hit: all-NaN embeddings scored rank-1 = kNN =
        1.0 and would have been kept as the best checkpoint.
        """
        from sleap_nn.evaluation import (
            embedding_full_eval,
            embedding_leave_self_out_eval,
        )

        rng = np.random.default_rng(0)
        y = np.repeat(np.arange(6), 5)
        emb = rng.normal(size=(len(y), 16))
        if corruption == "all_nan":
            emb[:] = np.nan
        elif corruption == "some_nan":
            emb[::3] = np.nan
        else:
            emb[0, 0] = np.inf

        for m in (
            embedding_leave_self_out_eval(emb, y),
            embedding_full_eval(emb, y, emb, y),
        ):
            assert all(
                np.isnan(m[key]) for key in ("rank1", "mAP", "auc", "eer", "knn_acc")
            ), m
            assert m["n_no_positive_queries"] == 0

    @staticmethod
    def _reference_leave_self_out(emb, y, k=7):
        """The pre-F2 implementation (Python AP loop + sklearn ROC-AUC), inlined."""
        from sklearn.metrics import roc_auc_score

        emb = np.asarray(emb, dtype=np.float64)
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        n = len(emb)
        sim = emb @ emb.T
        np.fill_diagonal(sim, -np.inf)
        order = np.argsort(-sim, axis=1)[:, : n - 1]
        ranked = y[order]
        rank1 = float(np.mean(ranked[:, 0] == y))
        aps = []
        for i in range(n):
            rel = (ranked[i] == y[i]).astype(float)
            if rel.sum() == 0:
                continue
            prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
            aps.append((prec * rel).sum() / rel.sum())
        kk = min(k, n - 1)
        idx = order[:, :kk]
        nn_y, nn_s = y[idx], np.take_along_axis(sim, idx, 1)
        votes = np.zeros((n, int(y.max()) + 1))
        for c in range(votes.shape[1]):
            votes[:, c] = (nn_s * (nn_y == c)).sum(1)
        # verification_metrics(emb, y, emb, y, exclude_diagonal=True)
        q = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        g = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        sim2d = q @ g.T
        keep = ~np.eye(n, dtype=bool)
        scores = sim2d[keep]
        same = (y[:, None] == y[None, :])[keep].astype(int)
        order2 = np.argsort(-scores)
        lab = same[order2]
        fnr = 1 - np.cumsum(lab) / lab.sum()
        fpr = np.cumsum(1 - lab) / (len(lab) - lab.sum())
        j = int(np.argmin(np.abs(fnr - fpr)))
        return {
            "rank1": round(rank1, 4),
            "mAP": round(float(np.mean(aps)), 4),
            "auc": round(float(roc_auc_score(same, scores)), 4),
            "eer": round(float((fnr[j] + fpr[j]) / 2), 4),
            "knn_acc": round(float(np.mean(votes.argmax(1) == y)), 4),
        }

    def test_matches_the_reference_implementation(self):
        """Parity (F5): the blocked, vectorized eval scores exactly like the old one.

        On a set where the two metric changes are inert (every identity has >= 2
        items, every query's nearest neighbours are positively similar), rank-1, mAP
        and kNN are identical and AUC is equal. EER may move by at most a quarter of a
        ROC step: the old code scored every pair twice, as (i, j) and (j, i), and its
        per-position EER could stop between the two copies.
        """
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        rng = np.random.default_rng(7)
        n, dim, n_ids = 600, 16, 12
        centers = rng.normal(size=(n_ids, dim)) + 2.0  # all-positive similarities
        y = np.concatenate([np.arange(n_ids), rng.integers(0, n_ids, n - n_ids)])
        y = np.concatenate([y[:n_ids], y])  # every identity >= 2 items
        emb = centers[y] + 1.5 * rng.normal(size=(len(y), dim))

        new = embedding_leave_self_out_eval(emb, y)
        old = self._reference_leave_self_out(emb, y)

        for key in ("rank1", "mAP", "knn_acc"):
            assert new[key] == old[key], key
        # Rounded to 4 decimals: allow one unit for a float difference at a boundary.
        assert new["auc"] == pytest.approx(old["auc"], abs=1e-4)
        _, counts = np.unique(y, return_counts=True)
        n_pos = int((counts * (counts - 1) // 2).sum())
        n_neg = len(y) * (len(y) - 1) // 2 - n_pos
        assert abs(new["eer"] - old["eer"]) <= 1 / (8 * min(n_pos, n_neg)) + 1e-4
        # Not a vacuous comparison: the embedding is far from separable.
        assert 0.2 < new["rank1"] < 0.95
        assert new.get("n_no_positive_queries", 0) == 0

    def test_peak_memory_is_bounded(self):
        """F5: no stack of N x N copies and no ROC curve over all N^2 pairs.

        The old eval held a float64 similarity, its argsort and the ranked labels
        (3 x N^2 x 8 bytes) at once, then rebuilt the similarity for the verification
        metrics and ran sklearn's ROC-AUC over every ordered pair: ~2.7 GB at the
        N=5000 cap. It now scores query rows in blocks and keeps one score per
        unordered pair.
        """
        import tracemalloc

        from sleap_nn.evaluation import embedding_leave_self_out_eval

        n = 2000
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(n, 32)).astype(np.float32)
        y = rng.integers(0, 20, n)
        embedding_leave_self_out_eval(emb[:50], y[:50])  # warm up lazy imports

        tracemalloc.start()
        try:
            embedding_leave_self_out_eval(emb, y)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # The pair scores alone are half a float64 N x N matrix; the old code peaked
        # at ~14 of them here (436 MB), the blocked one at ~1.3 (40 MB).
        one_square = n * n * 8
        assert peak < 2 * one_square

    def test_auc_eer_are_exact(self):
        """AUC == sklearn's ROC-AUC; EER == the interpolated FNR = FPR crossing.

        Heavily tied scores (rounded to one decimal), where tie handling matters.
        """
        from sklearn.metrics import roc_auc_score, roc_curve

        from sleap_nn.evaluation import _auc_eer

        rng = np.random.default_rng(3)
        for _ in range(20):
            m = int(rng.integers(5, 2000))
            scores = np.round(rng.normal(size=m), 1)
            same = rng.random(m) < rng.uniform(0.1, 0.9)
            if same.all() or not same.any():
                continue
            auc, eer = _auc_eer(np.sort(scores[same]), np.sort(scores[~same]))

            fpr, tpr, _ = roc_curve(same, scores, drop_intermediate=False)
            fnr = 1 - tpr
            gap = fnr - fpr
            i = int(np.flatnonzero(gap >= 0)[-1])
            frac = gap[i] / (gap[i] - gap[i + 1])
            assert auc == pytest.approx(roc_auc_score(same, scores), abs=1e-12)
            assert eer == pytest.approx(
                fnr[i] + frac * (fnr[i + 1] - fnr[i]), abs=1e-12
            )

    def test_verification_excludes_self_pair_diagonal(self):
        """Leave-self-out verification must drop the N perfect self-pairs.

        Including the sim=1.0 same-identity diagonal optimistically inflates AUC; the
        leave-self-out path passes ``exclude_diagonal=True`` so the score reflects only
        genuine query-vs-other comparisons.
        """
        import numpy as np

        from sleap_nn.evaluation import verification_metrics

        rng = np.random.RandomState(0)
        emb = rng.randn(20, 8)
        y = np.array([0, 1] * 10)
        with_diag = verification_metrics(emb, y, emb, y, exclude_diagonal=False)
        without_diag = verification_metrics(emb, y, emb, y, exclude_diagonal=True)
        # The self-pairs are perfect same-identity matches, so dropping them lowers the
        # (optimistic) AUC for non-trivially-separable embeddings.
        assert without_diag["auc"] <= with_diag["auc"]
        assert without_diag["auc"] != with_diag["auc"]


def test_oks_scores_labeled_points_with_coordinates():
    """OKS and distances score occluded estimates (COCO v=1), not unlabeled nodes."""
    from sleap_nn.evaluation import (
        MatchInstance,
        compute_dists,
        compute_oks,
        gt_points,
    )

    skel = sio.Skeleton(["a", "b", "c", "d"])
    xy = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]])
    gt = sio.Instance.from_numpy(xy, skeleton=skel)
    gt.set_hidden(["b"], keep_location=True)  # occluded estimate: scored
    gt.set_unlabeled(["c"])  # unlabeled: not scored
    gt.set_hidden(["d"])  # hidden without a location: not scored
    np.testing.assert_array_equal(np.isnan(gt_points(gt)).any(axis=1), [0, 0, 1, 1])

    pr_xy = xy.copy()
    pr_xy[2:] += 30.0  # wrong only where the GT is not scored
    pr = sio.PredictedInstance.from_numpy(pr_xy, skeleton=skel)
    assert compute_oks(gt_points(gt), pr.numpy()).item() == pytest.approx(1.0)

    pr_xy[1] += 30.0  # wrong at the occluded estimate
    pr = sio.PredictedInstance.from_numpy(pr_xy, skeleton=skel)
    # One of the two scored nodes is far off (it would be 1.0 if b were ignored).
    assert compute_oks(gt_points(gt), pr.numpy()).item() == pytest.approx(0.5)

    dists = compute_dists(
        [(MatchInstance(gt, 0, "v"), MatchInstance(pr, 0, "v"), 0.0)]
    )["dists"]
    np.testing.assert_allclose(dists[0, :2], [0.0, 30.0 * np.sqrt(2)])
    assert np.isnan(dists[0, 2:]).all()
