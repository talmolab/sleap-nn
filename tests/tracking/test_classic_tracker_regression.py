"""Seeded output regression for the classic tracker.

Performance refactors of the trackers must not change a single track name or
tracking score (see CLAUDE.md). This test tracks one small synthetic clip --
random-walk poses with NaN nodes, shuffled detection order, missed detections,
all-NaN detections, false positives and appearance vectors -- through every
scoring / reduction / matching / candidate / motion-model path the classic tracker
batches or shortcuts, and compares a hash of every frame's track names and
tracking scores with the one recorded from the per-pair implementation.

Scores enter the hash at 13 significant digits rather than as raw bits so a
platform's libm (``exp`` in OKS) cannot fail it; track names enter exactly. Bit
exactness is checked separately and platform-independently: the batched score
matrix is compared bit for bit with the per-pair loop on the same clip, in
process.
"""

import hashlib
import warnings

import numpy as np
import pytest
import sleap_io as sio

from sleap_nn.tracking.tracker import Tracker, _nanquantile_last_axis, run_tracker
from sleap_nn.tracking.utils import get_centroid, greedy_matching

N_ANIMALS = 4
N_NODES = 12
N_FRAMES = 80

CONFIGS = {
    "default": {},
    "local_queues": {"candidates_method": "local_queues"},
    "local_queues_max_tracks": {
        "candidates_method": "local_queues",
        "max_tracks": N_ANIMALS,
    },
    "centroids_euclidean": {
        "features": "centroids",
        "scoring_method": "euclidean_dist",
    },
    "keypoints_euclidean": {"scoring_method": "euclidean_dist"},
    "bboxes_iou": {"features": "bboxes", "scoring_method": "iou"},
    "robust_quantile": {
        "scoring_reduction": "robust_quantile",
        "robust_best_instance": 0.9,
    },
    "max": {"scoring_reduction": "max"},
    "greedy": {"track_matching_method": "greedy"},
    "window10_min_match": {
        "window_size": 10,
        "min_match_points": 8,
        "min_new_track_points": 9,
    },
    "kalman": {"use_kalman": True, "tracking_target_instance_count": N_ANIMALS},
    "kalman_local_queues": {
        "use_kalman": True,
        "candidates_method": "local_queues",
        "tracking_target_instance_count": N_ANIMALS,
    },
    "appearance_blend": {"appearance_weight": 0.3},
}

# Recorded from the per-pair implementation (sleap-nn 0.4.0a4, 20ed2efe).
EXPECTED = {
    "default": "8aa929a718879068eed8c0c6eaca6239bf2841a7130582053817c1b433ea05dd",
    "local_queues": "fe6ab92759c8abb503c8822368533497f21580e76a4bcf7fd08fcf9654e42789",
    "local_queues_max_tracks": "273a50c668ad8d4df976e8db53e308130a6007f335fb48ae689d01d632d2f537",
    "centroids_euclidean": "2087e76997e0b26d12c4c71b86a0623022ad1b2e425636791aa6ac5eb3fda133",
    "keypoints_euclidean": "d252fdb88e3dc53ec1d868c256770aa64309e36a9776d15becd1d2c48093fad7",
    "bboxes_iou": "69080bebe4c9fe642ffc77afd2c67c188094ea9d4d8e8a438f83aac94d35f4d7",
    "robust_quantile": "e455822744715310b0a1cd6786f8cabdad87b703945d6eec43cd446f094053c1",
    "max": "91d45b94a5aba740d4c6cae17ccb2787fa21d11988c12f5b2ba031473efc2b07",
    "greedy": "98899551da2a4dcb74f93d86489fe27628c563f2c33ca55aa435de07083001a5",
    "window10_min_match": "08886f9e4d076066777fa91ad888eed204dd365a3f44e27013de3e0a7a7687ef",
    "kalman": "e5375834e4cbb45d370262a12e046960f1b51dfe51460c32de9dcf9f6dc3b6f4",
    "kalman_local_queues": "49c99275726e3f11a704d3a6d2df5e851d3745179019d07d9a657c48eda6a3bf",
    "appearance_blend": "b99bcdfa7b71aa53fc11ee2857004cf17d9ff99058fae73c4f4356a00407ce39",
}


def _make_frames(seed: int = 7):
    """Per frame, the list of detections as `PredictedInstance`s."""
    rng = np.random.default_rng(seed)
    skeleton = sio.Skeleton([f"n{i}" for i in range(N_NODES)])
    template = rng.normal(0, 15, size=(N_NODES, 2))
    template[:, 0] *= 2.0
    pos = rng.uniform(100, 500, size=(N_ANIMALS, 2))
    vel = rng.normal(0, 3, size=(N_ANIMALS, 2))
    identity = rng.normal(0, 1, size=(N_ANIMALS, 16))
    frames = []
    for frame_idx in range(N_FRAMES):
        vel = np.clip(vel + rng.normal(0, 1.0, size=vel.shape), -9, 9)
        pos = np.clip(pos + vel, 40, 560)
        dets = []
        for a in range(N_ANIMALS):
            if rng.random() < 0.08:  # missed detection
                continue
            pts = template + pos[a] + rng.normal(0, 2.0, size=(N_NODES, 2))
            pts[rng.random(N_NODES) < 0.1] = np.nan
            if rng.random() < 0.03:  # detection with no valid node
                pts[:] = np.nan
            dets.append((pts, identity[a] + rng.normal(0, 0.3, size=16)))
        if rng.random() < 0.05:  # false positive
            pts = template + rng.uniform(40, 560, size=2)
            dets.append((pts, rng.normal(0, 1, size=16)))
        if frame_idx == 0 or rng.random() < 0.04:
            # An extra detection with no valid node: it cannot spawn a track, so
            # fixed-window queues carry a `None` track id from here on.
            dets.append((np.full((N_NODES, 2), np.nan), rng.normal(0, 1, size=16)))
        order = rng.permutation(len(dets))
        insts = []
        for i in order:
            pts, vec = dets[i]
            inst = sio.PredictedInstance.from_numpy(
                pts, skeleton=skeleton, point_scores=np.ones(N_NODES), score=1.0
            )
            inst.identity_embedding = sio.Embedding(vector=vec.astype(np.float32))
            insts.append(inst)
        frames.append(insts)
    return frames


def _signature(config: str) -> str:
    tracker = Tracker.from_config(**CONFIGS[config])
    digest = hashlib.sha256()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, insts in enumerate(_make_frames()):
            tracked = tracker.track(insts, frame_idx, image=None)
            digest.update(f"{frame_idx}:{len(tracked)}|".encode())
            for inst in insts:
                name = inst.track.name if inst.track is not None else None
                score = inst.tracking_score
                score = "None" if score is None else f"{float(score):.12e}"
                digest.update(f"{name},{score};".encode())
    return digest.hexdigest()


@pytest.mark.parametrize("config", list(CONFIGS))
def test_classic_tracker_output_is_unchanged(config):
    """Track names and scores match the per-pair implementation."""
    assert _signature(config) == EXPECTED[config]


@pytest.mark.parametrize(
    "config",
    [
        "default",
        "local_queues",
        "centroids_euclidean",
        "keypoints_euclidean",
        "bboxes_iou",
        "robust_quantile",
        "max",
        "window10_min_match",
        "kalman",
        "appearance_blend",
    ],
)
def test_batched_scores_match_per_pair_loop(config, monkeypatch):
    """Every frame's batched score matrix equals the per-pair loop's, bit for bit.

    NaN cells only need to agree on position: a NaN score becomes an infinite
    cost whatever its payload bits.
    """
    get_scores = Tracker.get_scores
    batched = Tracker._batched_scores
    n_batched = [0]

    def recording_batched(self, *args):
        out = batched(self, *args)
        n_batched[0] += out is not None
        return out

    def checked_get_scores(self, current_instances, candidates_feature_dict):
        fast = get_scores(self, current_instances, candidates_feature_dict)
        monkeypatch.setattr(Tracker, "_batched_scores", lambda *a, **k: None)
        try:
            slow = get_scores(self, current_instances, candidates_feature_dict)
        finally:
            monkeypatch.setattr(Tracker, "_batched_scores", recording_batched)
        assert fast.shape == slow.shape
        assert np.array_equal(np.isnan(fast), np.isnan(slow))
        finite = ~np.isnan(fast)
        assert fast[finite].tobytes() == slow[finite].tobytes()
        return fast

    monkeypatch.setattr(Tracker, "_batched_scores", recording_batched)
    monkeypatch.setattr(Tracker, "get_scores", checked_get_scores)
    tracker = Tracker.from_config(**CONFIGS[config])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, insts in enumerate(_make_frames()[:40]):  # per-pair is slow
            tracker.track(insts, frame_idx, image=None)
    assert n_batched[0] > 20  # the batched path did most of the scoring


def _same_bits(a, b) -> bool:
    """Equal shapes and dtypes, NaN in the same cells, identical bits elsewhere."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    nan = np.isnan(a)
    return np.array_equal(nan, np.isnan(b)) and a[~nan].tobytes() == b[~nan].tobytes()


def test_get_centroid_matches_nanmedian():
    """`get_centroid` equals `np.nanmedian(points, axis=0)` bit for bit."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(1, 30))
        pts = rng.normal(0, 10 ** rng.uniform(-2, 3), (n, 2)) + rng.uniform(0, 900)
        if rng.random() < 0.3:
            pts = np.round(pts)  # ties
        kind = rng.random()
        if kind < 0.4:
            pts[rng.random(n) < rng.random()] = np.nan  # missing nodes
        elif kind < 0.6:
            pts[rng.random((n, 2)) < 0.3] = np.nan  # a missing coordinate
        elif kind < 0.65:
            pts[:] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert _same_bits(get_centroid(pts), np.nanmedian(pts, axis=0))


def test_nanquantile_last_axis_matches_numpy():
    """The vectorized quantile equals `np.nanquantile` of each row bit for bit."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        shape = (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
        width = int(rng.integers(1, 15))
        q = float(rng.choice([0.0, 0.1, 0.5, 0.9, 0.95, 1.0, rng.random()]))
        # One sign per row: scores of one metric carry one sign of zero (a row
        # mixing +0.0 and -0.0 may return the other zero; see the docstring).
        sign = rng.choice([-1.0, 1.0], size=shape + (1,))
        values = sign * np.abs(
            rng.normal(0, 10 ** rng.uniform(-3, 3), shape + (width,))
        )
        if rng.random() < 0.3:
            values = np.round(values, 1)  # ties, and rows of -0.0
        values[rng.random(values.shape) < rng.random()] = np.nan
        got = _nanquantile_last_axis(values, q)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = np.array(
                [np.nanquantile(list(row), q) for row in values.reshape(-1, width)]
            ).reshape(shape)
        assert _same_bits(got, want)


@pytest.mark.parametrize("use_kalman", [False, True])
def test_run_tracker_does_not_decode_frames_without_flow(use_kalman, monkeypatch):
    """Only optical flow reads pixels, so no other tracker decodes a frame."""
    decoded = []

    def no_decode(self):
        decoded.append(self.frame_idx)
        raise AssertionError("frame decoded for a tracker that reads no pixels")

    monkeypatch.setattr(sio.LabeledFrame, "image", property(no_decode))
    video = sio.Video(filename="not_a_video.mp4", open_backend=False)
    frames = [
        sio.LabeledFrame(video=video, frame_idx=frame_idx, instances=insts)
        for frame_idx, insts in enumerate(_make_frames()[:15])
    ]
    kwargs = {"use_kalman": True, "tracking_target_instance_count": N_ANIMALS}
    tracked = run_tracker(untracked_frames=frames, **(kwargs if use_kalman else {}))
    assert len(tracked) == len(frames)
    assert not decoded


def test_kalman_step_matches_pykalman_filter_update():
    """The cached-parameter step equals `KalmanFilter.filter_update` bit for bit."""
    from pykalman import KalmanFilter

    from sleap_nn.tracking.tracker import _filter_update, _filter_update_params

    rng = np.random.default_rng(0)
    obs = np.cumsum(rng.normal(0, 2, size=(12, 2)), axis=0)
    obs[4] = np.nan
    kf = KalmanFilter(
        transition_matrices=[[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
        observation_matrices=[[1, 0, 0, 0], [0, 0, 1, 0]],
        initial_state_mean=[obs[0, 0], 0, obs[0, 1], 0],
    ).em(np.ma.masked_invalid(obs), n_iter=3)
    params = _filter_update_params(kf)
    assert params is not None
    mean, cov = kf.initial_state_mean, kf.initial_state_covariance
    ref_mean, ref_cov = mean, cov
    for row in obs:
        for observation in (np.ma.masked, np.ma.masked_invalid(row)):
            mean, cov = _filter_update(kf, params, mean, cov, observation)
            ref_mean, ref_cov = kf.filter_update(
                ref_mean, ref_cov, observation=observation
            )
            assert _same_bits(mean, ref_mean) and _same_bits(cov, ref_cov)


def test_contiguous_fresh_window_matches_full_scan():
    """Walking back from the end finds the same window as scanning the history."""
    tracker = Tracker.from_config(use_kalman=True, tracking_target_instance_count=1)
    rng = np.random.default_rng(0)
    for _ in range(200):
        frames = np.cumsum(rng.choice([1, 1, 1, 2, 4], size=int(rng.integers(0, 25))))
        history = [{"frame_idx": int(f)} for f in frames]
        reset = int(rng.integers(-1, int(frames[-1]) + 2)) if len(frames) else -1
        tracker._obs_history[0] = history
        tracker._reset_frame[0] = reset

        fresh = [h for h in history if h["frame_idx"] > reset]
        window = fresh[-1:]
        for h in reversed(fresh[:-1]):
            if window[0]["frame_idx"] - h["frame_idx"] != 1:
                break
            window.insert(0, h)
        assert tracker._contiguous_fresh_window(0) == window


def _greedy_matching_reference(cost_matrix):
    """The original O(E^2) greedy matcher (pop the cheapest edge, drop conflicts)."""
    rows, cols = np.unravel_index(np.argsort(cost_matrix, axis=None), cost_matrix.shape)
    edges = list(zip(rows, cols))
    row_inds, col_inds = [], []
    while edges:
        row, col = edges.pop(0)
        row_inds.append(row)
        col_inds.append(col)
        edges = [e for e in edges if e[0] != row and e[1] != col]
    return row_inds, col_inds


def test_greedy_matching_matches_reference():
    """One-pass greedy matching picks the same pairs, in the same order."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        cost = rng.normal(size=(int(rng.integers(0, 9)), int(rng.integers(0, 9))))
        if rng.random() < 0.5:
            cost = np.round(cost)  # ties
        cost[rng.random(cost.shape) < 0.2] = np.inf
        got = greedy_matching(cost)
        want = _greedy_matching_reference(cost)
        assert [list(map(int, x)) for x in got] == [list(map(int, x)) for x in want]


def test_fixed_window_features_by_track_matches_per_track_scan():
    """The one-pass gather equals `get_features_from_track_id` per track."""
    tracker = Tracker.from_config(min_new_track_points=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, insts in enumerate(_make_frames()[:30]):
            tracker.track(insts, frame_idx, image=None)
            candidate = tracker.candidate
            track_ids = candidate.current_tracks
            got = candidate.get_features_by_track(track_ids)
            assert list(got) == track_ids
            for track_id in track_ids:
                want = candidate.get_features_from_track_id(track_id)
                assert [
                    (x.src_predicted_instance, x.frame_idx) for x in got[track_id]
                ] == [(x.src_predicted_instance, x.frame_idx) for x in want]
    assert None in track_ids  # a detection that could not spawn is in the queue
