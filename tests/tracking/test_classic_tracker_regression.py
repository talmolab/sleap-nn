"""Output identity of the classic tracker's performance changes, checked in process.

Performance refactors of the trackers must not change a single track name or
tracking score (see CLAUDE.md). These tests track one small synthetic clip --
random-walk poses with NaN nodes, shuffled detection order, missed detections,
all-NaN detections, false positives and appearance vectors -- through every
scoring / reduction / matching / candidate / motion-model path the classic tracker
batches or shortcuts, twice in the same process: once as shipped and once with
the ORIGINAL code swapped in (frozen copies below of the sleap-nn 0.4.0a4
implementation, 20ed2efe: per-pair scoring with `np.nanquantile`, `np.nanmedian`
centroids, the O(E^2) greedy matcher, per-track fixed-window gathering, the
original `update_tracks`, and for Kalman the public `KalmanFilter.filter_update`
and full-history scans). Every track name and every score bit must agree, and
every frame's score matrix must equal the original one bit for bit.

There are no recorded cross-platform hashes, on purpose. Tracking output itself
depends on the platform: OKS scores go through the platform's ``exp`` (a 1-ulp
change moves scores across any rounding a hash could use), greedy matching
breaks exact cost ties (e.g. the forced matches of detections that cannot spawn
a track, all at infinite cost) in the order of numpy's unstable ``argsort``,
which numpy runs on CPU-specific sort kernels, and the Kalman EM fit runs
through the machine's BLAS / LAPACK. Comparing the two code paths on the same
machine is immune to all of that and still pins every bit. The comparisons run
on the first ``N_COMPARE_FRAMES`` / ``N_MATRIX_FRAMES`` frames of the clip
because the original per-pair code is slow.
"""

import functools
import warnings
from collections import defaultdict

import numpy as np
import pytest
import sleap_io as sio

import sleap_nn.tracking.tracker as tracker_module
from sleap_nn.evaluation import compute_oks
from sleap_nn.tracking.candidates.fixed_window import FixedWindowCandidates
from sleap_nn.tracking.tracker import (
    KalmanShiftTracker,
    Tracker,
    _nanquantile_last_axis,
    run_tracker,
)
from sleap_nn.tracking.utils import (
    count_valid_points,
    get_centroid,
    greedy_matching,
)

N_ANIMALS = 4
N_NODES = 12
N_FRAMES = 80
# The original per-pair code is slow: the in-process comparisons use a prefix.
N_COMPARE_FRAMES = 48
N_MATRIX_FRAMES = 24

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


# ---------------------------------------------------------------------------
# The original implementation (sleap-nn 0.4.0a4, 20ed2efe), frozen. Arithmetic
# and control flow are copied unchanged; only argument validation is trimmed.
# ---------------------------------------------------------------------------


def _original_get_centroid(pred_instance):
    """`utils.get_centroid`."""
    pts = pred_instance
    if not isinstance(pred_instance, np.ndarray):
        pts = pred_instance.numpy()
    centroid = np.nanmedian(pts, axis=0)
    return centroid


def _original_greedy_matching(cost_matrix):
    """`utils.greedy_matching`."""
    rows, cols = np.unravel_index(np.argsort(cost_matrix, axis=None), cost_matrix.shape)
    unassigned_edges = list(zip(rows, cols))
    row_inds, col_inds = [], []
    while len(unassigned_edges) > 0:
        row_ind, col_ind = unassigned_edges.pop(0)
        row_inds.append(row_ind)
        col_inds.append(col_ind)
        for i in range(len(unassigned_edges) - 1, -1, -1):
            if unassigned_edges[i][0] == row_ind or unassigned_edges[i][1] == col_ind:
                del unassigned_edges[i]
    return row_inds, col_inds


def _original_update_candidates(self, candidates_list, image):
    """`Tracker.update_candidates`."""
    candidates_feature_dict = defaultdict(list)
    for track_id in self.candidate.current_tracks:
        candidates_feature_dict[track_id].extend(
            self.candidate.get_features_from_track_id(track_id, candidates_list)
        )
    return candidates_feature_dict


def _original_get_scores(self, current_instances, candidates_feature_dict):
    """`Tracker.get_scores`."""
    scoring_method = self._scoring_functions[self.scoring_method]
    if self.scoring_method == "oks":
        scoring_method = functools.partial(compute_oks, stddev=self.oks_stddev)
    scoring_reduction = self._scoring_reduction_methods[self.scoring_reduction]
    if self.scoring_reduction == "robust_quantile":
        scoring_reduction = functools.partial(
            np.nanquantile, q=self.robust_best_instance
        )
    if self.features == "embeddings" and self.scoring_method == "cosine_sim":
        return self._appearance_scores(
            current_instances, candidates_feature_dict, scoring_reduction
        )
    if self.is_local_queue:
        current_instances_features = [x.feature for x in current_instances]
    else:
        current_instances_features = [x for x in current_instances.features]
    scores = np.zeros(
        (len(current_instances_features), len(self.candidate.current_tracks))
    )
    for f_idx, f in enumerate(current_instances_features):
        for t_idx, track_id in enumerate(self.candidate.current_tracks):
            scores_trackid = [
                scoring_method(f, x.feature)
                for x in candidates_feature_dict[track_id]
                if count_valid_points(x.src_predicted_instance) > self.min_match_points
            ]
            score_trackid = (
                np.nan if not scores_trackid else scoring_reduction(scores_trackid)
            )
            scores[f_idx][t_idx] = score_trackid
    if self.appearance_weight > 0.0:
        scores = self._blend_appearance(
            scores, current_instances, candidates_feature_dict, scoring_reduction
        )
    return scores


def _original_update_tracks(
    self, current_instances, row_inds, col_inds, tracking_scores
):
    """`FixedWindowCandidates.update_tracks`."""
    add_to_queue = True
    if row_inds is not None and col_inds is not None:
        for idx, (row, col) in enumerate(zip(row_inds, col_inds)):
            current_instances.track_ids[row] = self.current_tracks[col]
            current_instances.tracking_scores[row] = tracking_scores[idx]
        self.tracker_queue.append(current_instances)
        add_to_queue = False
        new_current_instances_inds = [
            x for x in range(len(current_instances.features)) if x not in row_inds
        ]
        if new_current_instances_inds:
            current_instances = self.add_new_tracks(
                current_instances, add_to_queue=add_to_queue
            )
    return current_instances


def _original_contiguous_fresh_window(self, track_id):
    """`KalmanShiftTracker._contiguous_fresh_window`."""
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


def _original_observations_after(history, frame_idx):
    """The new-observation scan inlined in `KalmanShiftTracker._correct_filters`."""
    return [h for h in history if h["frame_idx"] > frame_idx]


def _use_original_code(m) -> None:
    """Swap the original implementation in (``m``: a monkeypatch context).

    The Kalman step goes through the public `filter_update` because the fast
    step's parameters resolve to ``None``. `_feature_methods` and
    `_track_matching_methods` are attrs defaults, one dict shared by every
    tracker, so patching their entries reaches the trackers built afterwards.
    """
    fields = {f.name: f for f in Tracker.__attrs_attrs__}
    m.setitem(fields["_feature_methods"].default, "centroids", _original_get_centroid)
    m.setitem(
        fields["_track_matching_methods"].default, "greedy", _original_greedy_matching
    )
    m.setattr(Tracker, "update_candidates", _original_update_candidates)
    m.setattr(Tracker, "get_scores", _original_get_scores)
    m.setattr(FixedWindowCandidates, "update_tracks", _original_update_tracks)
    m.setattr(tracker_module, "_filter_update_params", lambda kf: None)
    m.setattr(tracker_module, "_observations_after", _original_observations_after)
    m.setattr(
        KalmanShiftTracker,
        "_contiguous_fresh_window",
        _original_contiguous_fresh_window,
    )


def _exact_run(config: str, n_frames: int = 30, trackers: list = None) -> list:
    """Every frame's track names and exact scores (``float.hex``)."""
    tracker = Tracker.from_config(**CONFIGS[config])
    if trackers is not None:
        trackers.append(tracker)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, insts in enumerate(_make_frames()[:n_frames]):
            tracked = tracker.track(insts, frame_idx, image=None)
            out.append(len(tracked))
            for inst in insts:
                score = inst.tracking_score
                out.append(
                    (
                        inst.track.name if inst.track is not None else None,
                        None if score is None else float(score).hex(),
                    )
                )
    return out


@pytest.mark.parametrize("config", list(CONFIGS))
def test_output_matches_original_code(config, monkeypatch):
    """Every track name and score bit equals the original implementation's."""
    original_trackers = []
    with monkeypatch.context() as m:
        _use_original_code(m)
        want = _exact_run(config, n_frames=N_COMPARE_FRAMES, trackers=original_trackers)
    trackers = []
    assert _exact_run(config, n_frames=N_COMPARE_FRAMES, trackers=trackers) == want
    if CONFIGS[config].get("use_kalman"):
        for tracker, fast in ((original_trackers[0], False), (trackers[0], True)):
            params = [cached[1] for cached in tracker._filter_params.values()]
            assert params and all((p is not None) == fast for p in params)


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
def test_score_matrices_match_original_code(config, monkeypatch):
    """Every frame's score matrix equals the original `get_scores`, bit for bit.

    Stricter than the output check: cells that do not decide an assignment count
    too. NaN cells only need to agree on position: a NaN score becomes an
    infinite cost whatever its payload bits.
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
        slow = _original_get_scores(self, current_instances, candidates_feature_dict)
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
        for frame_idx, insts in enumerate(_make_frames()[:N_MATRIX_FRAMES]):
            tracker.track(insts, frame_idx, image=None)
    assert n_batched[0] > N_MATRIX_FRAMES // 2  # the batched path did most of it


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
    want = _exact_run("kalman", n_frames=20, trackers=trackers)
    params = [cached[1] for cached in trackers[0]._filter_params.values()]
    assert params and all(p is not None for p in params)  # the fast path ran

    monkeypatch.setattr(tracker_module, "_filter_update", broken_step)
    trackers = []
    assert _exact_run("kalman", n_frames=20, trackers=trackers) == want
    params = [cached[1] for cached in trackers[0]._filter_params.values()]
    assert params and all(p is None for p in params)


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

        want = _original_contiguous_fresh_window(tracker, 0)
        assert tracker._contiguous_fresh_window(0) == want


def test_greedy_matching_matches_reference():
    """One-pass greedy matching picks the same pairs, in the same order."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        cost = rng.normal(size=(int(rng.integers(0, 9)), int(rng.integers(0, 9))))
        if rng.random() < 0.5:
            cost = np.round(cost)  # ties
        cost[rng.random(cost.shape) < 0.2] = np.inf
        got = greedy_matching(cost)
        want = _original_greedy_matching(cost)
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
