"""Seeded output regression for the classic tracker.

Performance refactors of the trackers must not change a single track name or
tracking score (see CLAUDE.md). This test tracks one small synthetic clip --
random-walk poses with NaN nodes, shuffled detection order, missed detections,
all-NaN detections, false positives and appearance vectors -- through every
scoring / reduction / matching / candidate / motion-model path the classic tracker
batches or shortcuts, and compares a hash of every frame's track names and
tracking scores with the one recorded from the per-pair implementation.

Scores enter the hash at 12 significant digits rather than as raw bits, so a
last-bit difference in a platform's libm (``exp`` in OKS) is unlikely to change
it (a score within an ulp of a rounding boundary still could); track names enter
exactly. Bit exactness is checked separately and platform-independently: the
batched score matrix is compared bit for bit with the per-pair loop on the same
clip, in process.

The Kalman configs have no recorded hash: pykalman's EM fit and ``pinv`` run
through BLAS / LAPACK, whose results depend on the machine's CPU kernels well
past the 12th digit (CI runners disagree with each other). They are compared in
process instead, bit for bit, with the original code path on the same machine.
"""

import hashlib
import warnings

import numpy as np
import pytest
import sleap_io as sio

import sleap_nn.tracking.tracker as tracker_module
from sleap_nn.tracking.tracker import (
    KalmanShiftTracker,
    Tracker,
    _nanquantile_last_axis,
    run_tracker,
)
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

# Recorded from the per-pair implementation (sleap-nn 0.4.0a4, origin/main 20ed2efe).
# No Kalman configs: see the module docstring and
# `test_kalman_output_matches_original_code_path`.
EXPECTED = {
    "default": "a265ba97673fea130f86af9be54c91d10c22693f2b2ccd35d4654026bdc60230",
    "local_queues": "c0d10966171dfd4680cf5e6815b123019e9fc28668e41449abfc5a011c48d89b",
    "local_queues_max_tracks": "118474980611aeb732d502ce86216f1c730b83c6aa07c805b3e7b4075ccf43ea",
    "centroids_euclidean": "04c1f3fb1f9af1b972489bf3fa7c1eb74a8983ff7ebf4b0ec5179e1623c513b6",
    "keypoints_euclidean": "3245d6f8f7ca579e448013c1221e9e40439e345fa34948f4f39b21696f4ae0de",
    "bboxes_iou": "17cf8194a99a396529e9ddf538054c31b51c24ca3f746df474ac38b3c22d95cf",
    "robust_quantile": "f8dc92ec6e7ced36311fc0aa1cc508d63d023aa1445efb0fb29910946795510d",
    "max": "43c0d8cf8e1456c8724a29b76beeeb4da8bf8f8b36b15244d041fae1917ebbd5",
    "greedy": "cecee07f94f942a60c4f9f60d37654a3a1d804ca8eb96a49a7fa2f09a789587a",
    "window10_min_match": "f60c840b0559a03a8d55e72ebd529e4fcb9f59cfbf95b3ef8de70a4fb0bcc006",
    "appearance_blend": "ea9514ad8457b17f25995f15f0ec3feef3db922cc83c9949a574d866ce52eb43",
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
                score = "None" if score is None else f"{float(score):.11e}"
                digest.update(f"{name},{score};".encode())
    return digest.hexdigest()


@pytest.mark.parametrize("config", list(EXPECTED))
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


def _exact_run(config: str, n_frames: int = 30, trackers: list = None) -> list:
    """Every frame's track names and exact scores (``float.hex``)."""
    tracker = Tracker.from_config(**CONFIGS[config])
    if trackers is not None:
        trackers.append(tracker)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, insts in enumerate(_make_frames()[:n_frames]):
            tracker.track(insts, frame_idx, image=None)
            for inst in insts:
                score = inst.tracking_score
                out.append(
                    (
                        inst.track.name if inst.track is not None else None,
                        None if score is None else float(score).hex(),
                    )
                )
    return out


@pytest.mark.parametrize("config", ["default", "bboxes_iou"])
def test_batched_scores_memory_cap_falls_back_to_per_pair(config, monkeypatch):
    """Past the size cap the per-pair loop scores the frame, with the same result."""
    want = _exact_run(config)
    batched = Tracker._batched_scores
    results = []

    def recording_batched(self, *args):
        out = batched(self, *args)
        results.append(out)
        return out

    monkeypatch.setattr(tracker_module, "_BATCHED_SCORES_MAX_ELEMENTS", 0)
    monkeypatch.setattr(Tracker, "_batched_scores", recording_batched)
    assert _exact_run(config) == want
    assert sum(r is None for r in results) > 20


@pytest.mark.parametrize("q", [-0.2, 1.5, float("nan")])
@pytest.mark.parametrize("path", ["batched", "per_pair", "embeddings"])
def test_robust_quantile_out_of_range_raises(q, path, monkeypatch):
    """An out-of-range quantile raises on the first scored frame, as on main.

    The same on every scoring path, so the error does not depend on the feature.
    """
    kwargs = {}
    if path == "per_pair":
        monkeypatch.setattr(tracker_module, "_BATCHED_SCORES_MAX_ELEMENTS", 0)
    elif path == "embeddings":
        kwargs = {"features": "embeddings", "scoring_method": "cosine_sim"}
    tracker = Tracker.from_config(
        **kwargs, scoring_reduction="robust_quantile", robust_best_instance=q
    )
    frames = _make_frames()
    tracker.track(frames[0], 0, image=None)  # no tracks yet: nothing to reduce
    with pytest.raises(ValueError, match="Quantiles must be in the range"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker.track(frames[1], 1, image=None)
    with pytest.raises(ValueError, match="Quantiles must be in the range"):
        _nanquantile_last_axis(np.array([[0.2, 0.9, 0.5, np.nan]]), q)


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


@pytest.mark.parametrize("failure", ["mismatch", "raises"])
def test_kalman_fast_step_checks_itself_against_pykalman(failure, monkeypatch):
    """The cached-parameter step is used only if it reproduces `filter_update`.

    A pykalman release that changes its private helpers (simulated by a step
    that is off by a little, or that raises) must fall back to the public
    `filter_update`, with output unchanged.
    """
    step = tracker_module._filter_update

    def broken_step(kf, params, mean, covariance, observation):
        if params is None:
            return step(kf, params, mean, covariance, observation)
        if failure == "raises":
            raise ValueError("not enough values to unpack")
        mean, covariance = step(kf, params, mean, covariance, observation)
        return mean + 1e-9, covariance

    trackers = []
    want = _exact_run("kalman", trackers=trackers)
    params = [cached[1] for cached in trackers[0]._filter_params.values()]
    assert params and all(p is not None for p in params)  # the fast path ran

    monkeypatch.setattr(tracker_module, "_filter_update", broken_step)
    trackers = []
    assert _exact_run("kalman", trackers=trackers) == want
    params = [cached[1] for cached in trackers[0]._filter_params.values()]
    assert params and all(p is None for p in params)


def _contiguous_fresh_window_reference(self, track_id):
    """The original `_contiguous_fresh_window` (filters the whole history)."""
    history = self._obs_history.get(track_id, [])
    reset_frame = self._reset_frame.get(track_id, -1)
    fresh = [h for h in history if h["frame_idx"] > reset_frame]
    if not fresh:
        return []
    window = [fresh[-1]]
    for h in reversed(fresh[:-1]):
        if window[0]["frame_idx"] - h["frame_idx"] == 1:
            window.insert(0, h)
        else:
            break
    return window


@pytest.mark.parametrize("config", ["kalman", "kalman_local_queues"])
def test_kalman_output_matches_original_code_path(config, monkeypatch):
    """Kalman tracking equals the original code path bit for bit, on this machine.

    The original path: the public `KalmanFilter.filter_update` on every step,
    full-history scans for new observations and the fit window, and per-pair
    scoring. Both runs share this machine's BLAS, so this holds on any platform
    (a recorded hash does not; see the module docstring).
    """
    with monkeypatch.context() as m:
        m.setattr(tracker_module, "_filter_update_params", lambda kf: None)
        m.setattr(
            tracker_module,
            "_observations_after",
            lambda history, frame_idx: [
                h for h in history if h["frame_idx"] > frame_idx
            ],
        )
        m.setattr(
            KalmanShiftTracker,
            "_contiguous_fresh_window",
            _contiguous_fresh_window_reference,
        )
        m.setattr(tracker_module, "_BATCHED_SCORES_MAX_ELEMENTS", 0)
        original = []
        want = _exact_run(config, n_frames=N_FRAMES, trackers=original)
    fast = []
    assert _exact_run(config, n_frames=N_FRAMES, trackers=fast) == want
    for tracker, used_fast_step in ((original[0], False), (fast[0], True)):
        params = [cached[1] for cached in tracker._filter_params.values()]
        assert params and all((p is not None) == used_fast_step for p in params)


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

        want = _contiguous_fresh_window_reference(tracker, 0)
        assert tracker._contiguous_fresh_window(0) == want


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
