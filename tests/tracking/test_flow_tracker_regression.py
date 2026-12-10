"""Output identity of the optical-flow tracker's performance changes, in process.

`FlowShiftTracker` shifts every candidate onto the new frame with
``cv2.calcOpticalFlowPyrLK``, which returns float32 points, so its candidate
features (keypoints, and the centroids / boxes computed from them) are float32
while the frame's detections are float64. These tests run the flow tracker on a
small seeded clip with in-memory images (moving blurred dots on a smooth
textured background; NaN nodes, missed animals, all-NaN detections, a frame with
no detections, shuffled detection order) through every scoring method, feature
and reduction flow can batch, twice in the same process: once as shipped and once
with the ORIGINAL code swapped in (frozen copies below of sleap-nn main at
51f6f0ec: the per-pair `get_scores` loop, the `np.split` flow shift and the
`np.nanmedian` centroid). Every track name and every score bit must agree, and
every frame's score matrix must equal the per-pair one bit for bit. As in
`test_classic_tracker_regression.py`, nothing is compared against recorded
hashes: the same-machine comparison pins every bit without depending on the
platform's ``exp``, sort kernels or cv2 build.
"""

import functools
import warnings
from collections import defaultdict

import cv2
import numpy as np
import pytest
import sleap_io as sio

import sleap_nn.tracking.tracker as tracker_module
from sleap_nn.evaluation import compute_oks
from sleap_nn.tracking.track_instance import TrackedInstanceFeature
from sleap_nn.tracking.tracker import FlowShiftTracker, Tracker, _iou_matrix
from sleap_nn.tracking.utils import compute_iou, count_valid_points, get_centroid

N_ANIMALS = 4
N_NODES = 7
N_FRAMES = 30
SIZE = 160
EMPTY_FRAME = 11  # no detections at all

CONFIGS = {
    "oks": {},
    "oks_local_queues": {"candidates_method": "local_queues"},
    "oks_local_queues_max_tracks": {
        "candidates_method": "local_queues",
        "max_tracks": N_ANIMALS,
    },
    "oks_max": {"scoring_reduction": "max"},
    "oks_robust_quantile": {
        "scoring_reduction": "robust_quantile",
        "robust_best_instance": 0.8,
    },
    "keypoints_euclidean": {"scoring_method": "euclidean_dist"},
    "centroids_euclidean": {
        "features": "centroids",
        "scoring_method": "euclidean_dist",
    },
    "centroids_euclidean_max_local_queues": {
        "features": "centroids",
        "scoring_method": "euclidean_dist",
        "scoring_reduction": "max",
        "candidates_method": "local_queues",
    },
    "bboxes_iou": {"features": "bboxes", "scoring_method": "iou"},
    "bboxes_iou_robust_quantile_local_queues": {
        "features": "bboxes",
        "scoring_method": "iou",
        "scoring_reduction": "robust_quantile",
        "robust_best_instance": 0.95,
        "candidates_method": "local_queues",
    },
    "bboxes_euclidean": {"features": "bboxes", "scoring_method": "euclidean_dist"},
    "window10_min_match_greedy": {
        "window_size": 10,
        "min_match_points": 4,
        "track_matching_method": "greedy",
    },
    "img_scale_half": {"of_img_scale": 0.5, "of_window_size": 11},
    # Not batched (per-pair on main and here); compared so it stays unchanged.
    "keypoints_cosine": {"scoring_method": "cosine_sim"},
}
# Configs whose every scored frame must take the batched path.
ALWAYS_BATCHED = [
    c
    for c in CONFIGS
    if CONFIGS[c].get("scoring_method") != "cosine_sim"
    and CONFIGS[c].get("scoring_method") != "iou"
]


@functools.lru_cache(maxsize=None)
def _make_clip(seed: int = 3):
    """Per frame, the detections (as point arrays) and the frame image."""
    rng = np.random.default_rng(seed)
    templates = rng.normal(0, 5, size=(N_ANIMALS, N_NODES, 2))
    pos = rng.uniform(30, SIZE - 30, size=(N_ANIMALS, 2))
    vel = rng.normal(0, 2, size=(N_ANIMALS, 2))
    yy, xx = np.mgrid[:SIZE, :SIZE]
    background = 40 + 20 * np.sin(xx / 7.0) * np.cos(yy / 11.0)
    dets_per_frame, images = [], []
    for frame_idx in range(N_FRAMES):
        vel = np.clip(vel + rng.normal(0, 0.6, size=vel.shape), -4, 4)
        pos = np.clip(pos + vel, 20, SIZE - 20)
        img = background.astype(np.float32)
        dets = []
        for a in range(N_ANIMALS):
            pts = templates[a] + pos[a]
            for x, y in pts:
                cv2.circle(img, (int(round(x)), int(round(y))), 2, 255.0, -1)
            if rng.random() < 0.08:  # missed detection
                continue
            obs = pts + rng.normal(0, 0.6, size=pts.shape)
            obs[rng.random(N_NODES) < 0.12] = np.nan  # missing nodes
            if rng.random() < 0.03:
                obs[:] = np.nan  # a detection with no valid node
            dets.append(obs)
        if frame_idx == EMPTY_FRAME:
            dets = []
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        images.append(np.clip(img, 0, 255).astype(np.uint8)[..., None])
        dets_per_frame.append([dets[i] for i in rng.permutation(len(dets))])
    return dets_per_frame, images


def _frames():
    """Fresh `PredictedInstance`s for every frame, and the images."""
    skeleton = sio.Skeleton([f"n{i}" for i in range(N_NODES)])
    dets_per_frame, images = _make_clip()
    frames = [
        [
            sio.PredictedInstance.from_numpy(
                pts, skeleton=skeleton, point_scores=np.ones(N_NODES), score=1.0
            )
            for pts in dets
        ]
        for dets in dets_per_frame
    ]
    return frames, images


# ---------------------------------------------------------------------------
# The original implementation (sleap-nn main, 51f6f0ec), frozen: what every flow
# frame ran. Arithmetic and control flow are copied unchanged.
# ---------------------------------------------------------------------------


def _original_get_centroid(pred_instance):
    """`utils.get_centroid` for non-float64 points (flow's float32 ones)."""
    pts = pred_instance
    if not isinstance(pred_instance, np.ndarray):
        pts = pred_instance.numpy()
    return np.nanmedian(pts, axis=0)


def _original_get_scores(self, current_instances, candidates_feature_dict):
    """`Tracker.get_scores`, per-pair loop (where main sent every flow frame)."""
    scoring_method = self._scoring_functions[self.scoring_method]
    if self.scoring_method == "oks":
        scoring_method = functools.partial(compute_oks, stddev=self.oks_stddev)
    scoring_reduction = self._scoring_reduction_methods[self.scoring_reduction]
    if self.scoring_reduction == "robust_quantile":
        scoring_reduction = functools.partial(
            np.nanquantile, q=self.robust_best_instance
        )
    if self.is_local_queue:
        current_instances_features = [x.feature for x in current_instances]
    else:
        current_instances_features = [x for x in current_instances.features]
    track_ids = list(self.candidate.current_tracks)
    scores = np.zeros((len(current_instances_features), len(track_ids)))
    for f_idx, f in enumerate(current_instances_features):
        for t_idx, track_id in enumerate(track_ids):
            scores_trackid = [
                scoring_method(f, x.feature)
                for x in candidates_feature_dict[track_id]
                if count_valid_points(x.src_predicted_instance) > self.min_match_points
            ]
            score_trackid = (
                np.nan if not scores_trackid else scoring_reduction(scores_trackid)
            )
            scores[f_idx][t_idx] = score_trackid
    return scores


def _original_get_shifted_instances_from_prv_frames(
    self, candidates_list, new_img, feature_method
):
    """`FlowShiftTracker.get_shifted_instances_from_prv_frames`."""
    shifted_instances_prv_frames = defaultdict(list)
    if self.is_local_queue:
        ref_candidates = self.candidate.get_instances_groupby_frame_idx(candidates_list)
        for fidx, ref_candidate_list in ref_candidates.items():
            ref_pts = [x.src_instance.numpy() for x in ref_candidate_list]
            if not ref_pts:
                continue
            shifted_pts, status, errs = self._compute_optical_flow(
                ref_pts=ref_pts, ref_img=ref_candidate_list[0].image, new_img=new_img
            )
            sections = np.cumsum([len(x) for x in ref_pts])[:-1]
            shifted_pts = np.split(shifted_pts, sections, axis=0)
            status = np.split(status, sections, axis=0)
            errs = np.split(errs, sections, axis=0)
            for idx, (ref_candidate, pts, found) in enumerate(
                zip(ref_candidate_list, shifted_pts, status)
            ):
                found = found.squeeze().astype(bool)
                pts[~found] = np.nan
                shifted_instances_prv_frames[ref_candidate.track_id].append(
                    TrackedInstanceFeature(
                        feature=feature_method(pts),
                        src_predicted_instance=ref_candidate.src_instance,
                        frame_idx=fidx,
                        tracking_score=ref_candidate.tracking_score,
                        shifted_keypoints=pts,
                    )
                )
    else:
        candidates_list = (
            candidates_list
            if candidates_list is not None
            else self.candidate.tracker_queue
        )
        for ref_candidate in candidates_list:
            ref_pts = [x.numpy() for x in ref_candidate.src_instances]
            if not ref_pts:
                continue
            shifted_pts, status, errs = self._compute_optical_flow(
                ref_pts=ref_pts, ref_img=ref_candidate.image, new_img=new_img
            )
            sections = np.cumsum([len(x) for x in ref_pts])[:-1]
            shifted_pts = np.split(shifted_pts, sections, axis=0)
            status = np.split(status, sections, axis=0)
            errs = np.split(errs, sections, axis=0)
            for idx, (pts, found) in enumerate(zip(shifted_pts, status)):
                found = found.squeeze().astype(bool)
                pts[~found] = np.nan
                shifted_instances_prv_frames[ref_candidate.track_ids[idx]].append(
                    TrackedInstanceFeature(
                        feature=feature_method(pts),
                        src_predicted_instance=ref_candidate.src_instances[idx],
                        frame_idx=ref_candidate.frame_idx,
                        tracking_score=ref_candidate.tracking_scores[idx],
                        shifted_keypoints=pts,
                    )
                )
    return shifted_instances_prv_frames


def _use_original_code(m) -> None:
    """Swap the original implementation in (``m``: a monkeypatch context)."""
    fields = {f.name: f for f in Tracker.__attrs_attrs__}
    m.setitem(fields["_feature_methods"].default, "centroids", _original_get_centroid)
    m.setattr(Tracker, "get_scores", _original_get_scores)
    m.setattr(
        FlowShiftTracker,
        "get_shifted_instances_from_prv_frames",
        _original_get_shifted_instances_from_prv_frames,
    )


def _exact_run(config: str) -> list:
    """Every frame's track names and exact scores (``float.hex``)."""
    tracker = Tracker.from_config(use_flow=True, **CONFIGS[config])
    assert isinstance(tracker, FlowShiftTracker)
    frames, images = _frames()
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, (insts, image) in enumerate(zip(frames, images)):
            tracked = tracker.track(insts, frame_idx, image=image)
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


def _same_bits(a, b) -> bool:
    """Equal shapes and dtypes, NaN in the same cells, identical bits elsewhere."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    nan = np.isnan(a)
    return np.array_equal(nan, np.isnan(b)) and a[~nan].tobytes() == b[~nan].tobytes()


def _check_score_matrices(config: str, monkeypatch) -> list:
    """Track the clip, comparing every frame's matrix with the per-pair loop.

    Returns, per scored frame, ``(batched result is not None, candidate dtypes,
    all candidate and detection features finite)``.
    """
    get_scores = Tracker.get_scores
    batched = Tracker._batched_scores
    calls = []

    def recording_batched(self, current, candidates):
        out = batched(self, current, candidates)
        flat = [x for c in candidates for x in c]
        calls.append(
            (
                out is not None,
                {x.dtype for x in flat},
                all(np.isfinite(x).all() for x in list(current) + flat),
            )
        )
        return out

    def checked_get_scores(self, current_instances, candidates_feature_dict):
        fast = get_scores(self, current_instances, candidates_feature_dict)
        slow = _original_get_scores(self, current_instances, candidates_feature_dict)
        assert _same_bits(fast, slow)
        return fast

    monkeypatch.setattr(Tracker, "_batched_scores", recording_batched)
    monkeypatch.setattr(Tracker, "get_scores", checked_get_scores)
    tracker = Tracker.from_config(use_flow=True, **CONFIGS[config])
    frames, images = _frames()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for frame_idx, (insts, image) in enumerate(zip(frames, images)):
            tracker.track(insts, frame_idx, image=image)
    return calls


@pytest.mark.parametrize("config", list(CONFIGS))
def test_output_matches_original_code(config, monkeypatch):
    """Every track name and score bit equals the original implementation's."""
    with monkeypatch.context() as m:
        _use_original_code(m)
        want = _exact_run(config)
    assert _exact_run(config) == want
    assert sum(isinstance(x, tuple) and x[0] is not None for x in want) > 50


@pytest.mark.parametrize("config", list(CONFIGS))
def test_score_matrices_match_original_code(config, monkeypatch):
    """Every frame's score matrix equals the per-pair loop's, bit for bit.

    NaN cells only need to agree on position: a NaN score becomes an infinite
    cost whatever its payload bits.
    """
    calls = _check_score_matrices(config, monkeypatch)
    assert len(calls) > N_FRAMES // 2


@pytest.mark.parametrize("config", ALWAYS_BATCHED)
def test_flow_frames_take_batched_path(config, monkeypatch):
    """No flow frame falls back to the per-pair loop for its float32 candidates."""
    calls = _check_score_matrices(config, monkeypatch)
    # The candidates really are flow's float32 ones (this test means something).
    assert {np.dtype(np.float32)} == set().union(*(dtypes for _, dtypes, _ in calls))
    assert all(batched for batched, _, _ in calls)


@pytest.mark.parametrize(
    "config", ["bboxes_iou", "bboxes_iou_robust_quantile_local_queues"]
)
def test_flow_iou_frames_take_batched_path(config, monkeypatch):
    """`iou` frames batch whenever every box is finite (else the loop, as before)."""
    calls = _check_score_matrices(config, monkeypatch)
    finite = [batched for batched, _, all_finite in calls if all_finite]
    assert len(finite) > N_FRAMES // 3 and all(finite)
    assert not any(batched for batched, _, all_finite in calls if not all_finite)


def test_score_check_catches_a_one_ulp_change(monkeypatch):
    """Mutation check: a batched matrix off by one ulp in one cell fails."""
    batched = Tracker._batched_scores

    def nudged(self, *args):
        out = batched(self, *args)
        if out is not None and np.isfinite(out).any():
            out = out.copy()
            cell = np.flatnonzero(np.isfinite(out))[0]
            out.flat[cell] = np.nextafter(out.flat[cell], np.inf)
        return out

    monkeypatch.setattr(Tracker, "_batched_scores", nudged)
    with pytest.raises(AssertionError):
        _check_score_matrices("oks", monkeypatch)


def test_score_check_catches_iou_upcast_before_float32_steps(monkeypatch):
    """Mutation check: scoring float32 boxes as float64 changes the bits.

    `compute_iou` computes a float32 candidate's own area (and intersection
    sides taken wholly from it) in float32; an upcast-first batch differs.
    """
    original = tracker_module._iou_matrix
    monkeypatch.setattr(
        tracker_module,
        "_iou_matrix",
        lambda queries, gallery: original(queries, gallery.astype(np.float64)),
    )
    with pytest.raises(AssertionError):
        _check_score_matrices("bboxes_iou", monkeypatch)


def test_output_check_catches_a_shifted_point_change(monkeypatch):
    """Mutation check: flow points off by one float32 ulp change the output."""
    want = _exact_run("oks")
    compute = FlowShiftTracker._compute_optical_flow

    def nudged(self, *args, **kwargs):
        shifted, status, errs = compute(self, *args, **kwargs)
        return np.nextafter(shifted, np.float32(np.inf)), status, errs

    monkeypatch.setattr(FlowShiftTracker, "_compute_optical_flow", nudged)
    assert _exact_run("oks") != want


def test_batched_scores_memory_cap_falls_back_to_per_pair(monkeypatch):
    """Past the size cap the per-pair loop scores flow frames, with equal output."""
    want = _exact_run("oks")
    batched = Tracker._batched_scores
    results = []

    def recording_batched(self, *args):
        out = batched(self, *args)
        results.append(out)
        return out

    monkeypatch.setattr(tracker_module, "_BATCHED_SCORES_MAX_ELEMENTS", 0)
    monkeypatch.setattr(Tracker, "_batched_scores", recording_batched)
    assert _exact_run("oks") == want
    assert len(results) > N_FRAMES // 2
    # Every frame went to the loop but the empty one (nothing to score).
    assert all(r is None or r.size == 0 for r in results)
    assert sum(r is None for r in results) == len(results) - 1


def test_robust_quantile_out_of_range_raises_on_flow_frames():
    """An out-of-range quantile raises on the first scored flow frame."""
    tracker = Tracker.from_config(
        use_flow=True, scoring_reduction="robust_quantile", robust_best_instance=1.5
    )
    frames, images = _frames()
    tracker.track(frames[0], 0, image=images[0])
    with pytest.raises(ValueError, match="Quantiles must be in the range"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker.track(frames[1], 1, image=images[1])


@pytest.mark.parametrize("gallery_dtype", [np.float32, np.float64])
def test_iou_matrix_matches_compute_iou(gallery_dtype):
    """`_iou_matrix` equals `compute_iou` of every pair, bit for bit."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n_q, n_g = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        corner = rng.uniform(0, 600, (n_q + n_g, 2))
        size = rng.uniform(0, 80, (n_q + n_g, 2))
        boxes = np.concatenate([corner, corner + size], axis=1)
        if rng.random() < 0.3:
            boxes = np.round(boxes, int(rng.integers(0, 3)))
        queries, gallery = boxes[:n_q], boxes[n_q:].astype(gallery_dtype)
        if rng.random() < 0.4:  # edges shared exactly with a candidate (ties)
            queries = queries.copy()
            pick = gallery[rng.integers(0, n_g, n_q)].astype(np.float64)
            shared = rng.random((n_q, 4)) < 0.5
            queries[shared] = pick[shared]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = np.array(
                [[float(compute_iou(q, g)) for g in gallery] for q in queries]
            )
            assert _same_bits(_iou_matrix(queries, gallery), want)


def test_get_centroid_matches_nanmedian_float32():
    """`get_centroid` of float32 points equals `np.nanmedian`, dtype and bits."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        n = int(rng.integers(1, 30))
        pts = rng.normal(0, 10 ** rng.uniform(-2, 3), (n, 2)) + rng.uniform(0, 900)
        pts = pts.astype(np.float32)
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
