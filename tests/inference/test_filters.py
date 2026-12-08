"""Tests for ``FilterConfig`` + ``FilterPipeline``.

Coverage:

1. Default ``FilterConfig`` is the no-op identity (everything passes through).
2. ``min_peak_value`` NaN-outs individual keypoints below threshold.
3. ``min_visible_nodes`` drops instances with too few visible kpts.
4. ``min_visible_node_fraction`` drops by visible-fraction.
5. ``min_instance_score`` drops by ``instance_scores``.
6. ``min_mean_node_score`` drops by mean per-keypoint score.
7. ``overlapping`` (IoU + OKS variants) dedupes overlapping instances.
8. Filter order — multi-filter combinations apply in cheap → expensive
   order.
9. ``FilterConfig`` is picklable (Tom's design-review constraint).
10. ``FilterPipeline.run`` one-off convenience returns same result as
    instantiated pipeline.
"""

from __future__ import annotations

import math
import pickle

import attrs
import numpy as np
import pytest
import torch

from sleap_nn.inference.filters import FilterConfig, FilterPipeline
from sleap_nn.inference.outputs import Outputs


def _make_outputs(B: int = 1, I: int = 3, N: int = 4) -> Outputs:
    """Build a synthetic ``Outputs`` with predictable, mostly-valid data."""
    kpts = torch.tensor(
        [
            # frame 0: 3 instances, varied keypoint scores
            [
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
                [[10.0, 10.0], [11.0, 11.0], [12.0, 12.0], [13.0, 13.0]],
                [[20.0, 20.0], [21.0, 21.0], [22.0, 22.0], [23.0, 23.0]],
            ]
        ]
    )
    vals = torch.tensor(
        [
            [
                [0.9, 0.8, 0.7, 0.6],  # mean 0.75, all visible
                [0.4, 0.3, 0.2, 0.1],  # mean 0.25, low scores
                [0.95, 0.05, 0.95, 0.05],  # bimodal — half above 0.5
            ]
        ]
    )
    inst_scores = torch.tensor([[0.85, 0.30, 0.55]])
    return Outputs(
        pred_keypoints=kpts,
        pred_peak_values=vals,
        instance_scores=inst_scores,
    )


# ─────────────────────────────────────────────────────────────────────────
# 1. No-op
# ─────────────────────────────────────────────────────────────────────────


def test_default_config_is_no_op():
    """A default ``FilterConfig`` makes the pipeline a no-op."""
    o = _make_outputs()
    out = FilterPipeline(FilterConfig())(o)
    torch.testing.assert_close(out.pred_keypoints, o.pred_keypoints)
    torch.testing.assert_close(out.pred_peak_values, o.pred_peak_values)


# ─────────────────────────────────────────────────────────────────────────
# 2. min_peak_value
# ─────────────────────────────────────────────────────────────────────────


def test_min_peak_value_nans_out_low_keypoints():
    """Individual kpts below ``min_peak_value`` become NaN; instance survives."""
    o = _make_outputs()
    out = FilterPipeline(FilterConfig(min_peak_value=0.5))(o)
    # Instance 1 has all scores < 0.5 → all kpts NaN; instance 2 has half.
    assert torch.isnan(out.pred_keypoints[0, 1]).all()
    assert torch.isnan(out.pred_keypoints[0, 2, 1]).all()  # 0.05 < 0.5
    assert not torch.isnan(out.pred_keypoints[0, 2, 0]).any()  # 0.95 >= 0.5


# ─────────────────────────────────────────────────────────────────────────
# 3. min_visible_nodes
# ─────────────────────────────────────────────────────────────────────────


def test_min_visible_nodes_drops_sparse_instances():
    """Instances with < min_visible_nodes are dropped (NaN-padded)."""
    o = _make_outputs()
    # First, NaN out half of instance 2's kpts (keep 2 visible).
    kpts = o.pred_keypoints.clone()
    kpts[0, 2, 2:] = float("nan")
    o = type(o)(
        pred_keypoints=kpts,
        pred_peak_values=o.pred_peak_values,
        instance_scores=o.instance_scores,
    )
    out = FilterPipeline(FilterConfig(min_visible_nodes=3))(o)
    # Instances 0 + 1 have 4 visible kpts each; 2 has only 2 → dropped.
    assert not torch.isnan(out.pred_keypoints[0, 0]).any()
    assert not torch.isnan(out.pred_keypoints[0, 1]).any()
    assert torch.isnan(out.pred_keypoints[0, 2]).all()


# ─────────────────────────────────────────────────────────────────────────
# 4. min_visible_node_fraction
# ─────────────────────────────────────────────────────────────────────────


def test_min_visible_node_fraction_drops_below_fraction():
    """Visible-fraction filter is independent of absolute count."""
    o = _make_outputs(N=4)
    kpts = o.pred_keypoints.clone()
    kpts[0, 0, 2:] = float("nan")  # instance 0: 2/4 visible (0.5)
    kpts[0, 1, 1:] = float("nan")  # instance 1: 1/4 visible (0.25)
    o = type(o)(
        pred_keypoints=kpts,
        pred_peak_values=o.pred_peak_values,
        instance_scores=o.instance_scores,
    )
    out = FilterPipeline(FilterConfig(min_visible_node_fraction=0.4))(o)
    assert not torch.isnan(out.pred_keypoints[0, 0]).all()  # 0.5 ≥ 0.4 → kept
    assert torch.isnan(out.pred_keypoints[0, 1]).all()  # 0.25 < 0.4 → dropped


# ─────────────────────────────────────────────────────────────────────────
# 5. min_instance_score
# ─────────────────────────────────────────────────────────────────────────


def test_min_instance_score_drops_low_score_instances():
    o = _make_outputs()
    out = FilterPipeline(FilterConfig(min_instance_score=0.5))(o)
    # instance 0 (0.85) + 2 (0.55) kept; 1 (0.30) dropped.
    assert not torch.isnan(out.pred_keypoints[0, 0]).any()
    assert torch.isnan(out.pred_keypoints[0, 1]).all()
    assert not torch.isnan(out.pred_keypoints[0, 2]).any()


# ─────────────────────────────────────────────────────────────────────────
# 6. min_mean_node_score
# ─────────────────────────────────────────────────────────────────────────


def test_min_mean_node_score_uses_mean_over_visible():
    o = _make_outputs()
    out = FilterPipeline(FilterConfig(min_mean_node_score=0.5))(o)
    # instance 0 mean=0.75 (kept), 1 mean=0.25 (dropped), 2 mean=0.5 (kept boundary)
    assert not torch.isnan(out.pred_keypoints[0, 0]).any()
    assert torch.isnan(out.pred_keypoints[0, 1]).all()
    assert not torch.isnan(out.pred_keypoints[0, 2]).any()


# ─────────────────────────────────────────────────────────────────────────
# 7. overlapping NMS
# ─────────────────────────────────────────────────────────────────────────


def test_overlapping_nms_drops_overlapping_low_score():
    """Two close instances → keep the higher-scoring one."""
    # Two instances overlapping in space; instance 0 score 0.9, instance 1 score 0.5.
    # Bboxes shifted by (0.1, 0.1) — IoU ≈ 0.91, well above 0.5.
    kpts = torch.tensor(
        [
            [
                [[10.0, 10.0], [12.0, 12.0]],
                [[10.1, 10.1], [12.1, 12.1]],
            ]
        ]
    )
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.tensor([[[0.9, 0.9], [0.5, 0.5]]]),
        instance_scores=torch.tensor([[0.9, 0.5]]),
    )
    out = FilterPipeline(
        FilterConfig(
            overlapping=True, overlapping_threshold=0.5, overlapping_method="iou"
        )
    )(o)
    # Instance 0 kept; instance 1 dropped.
    assert not torch.isnan(out.pred_keypoints[0, 0]).any()
    assert torch.isnan(out.pred_keypoints[0, 1]).all()


def test_overlapping_oks_method_runs():
    """OKS overlap method runs and produces a sensible kept set."""
    kpts = torch.tensor([[[[1.0, 1.0]], [[1.05, 1.05]]]])
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.tensor([[[1.0], [1.0]]]),
        instance_scores=torch.tensor([[0.9, 0.5]]),
    )
    out = FilterPipeline(
        FilterConfig(
            overlapping=True, overlapping_threshold=0.5, overlapping_method="oks"
        )
    )(o)
    # Method runs without raising; at least one instance survives.
    visible_count = (~torch.isnan(out.pred_keypoints).all(dim=(-2, -1))).sum().item()
    assert visible_count >= 1


# ─────────────────────────────────────────────────────────────────────────
# 7b. OKS parity with legacy ``_compute_oks`` (postprocessing.py on ``main``)
# ─────────────────────────────────────────────────────────────────────────


def _legacy_oks(points_a, points_b, kappa: float = 0.1) -> float:
    """Reference reimplementation of legacy ``_compute_oks`` (pure Python).

    Mirrors ``sleap_nn/inference/postprocessing.py::_compute_oks`` on ``main``:
    scale is the bbox *area* of instance ``a`` (its own valid keypoints),
    falloff constant ``kappa=0.1``, mean over jointly-visible keypoints of
    ``exp(-d^2 / (2 * scale_area * kappa^2))``.
    """
    valid_a = [not (math.isnan(x) or math.isnan(y)) for x, y in points_a]
    valid_b = [not (math.isnan(x) or math.isnan(y)) for x, y in points_b]
    valid = [va and vb for va, vb in zip(valid_a, valid_b)]
    if not any(valid):
        return 0.0
    pts_a_valid = [points_a[i] for i in range(len(points_a)) if valid_a[i]]
    if len(pts_a_valid) < 2:
        return 0.0
    xs = [p[0] for p in pts_a_valid]
    ys = [p[1] for p in pts_a_valid]
    bbox_w = max(xs) - min(xs)
    bbox_h = max(ys) - min(ys)
    scale_sq = bbox_w * bbox_h
    if scale_sq <= 0:
        return 0.0
    per_kpt = []
    for i in range(len(points_a)):
        if not valid[i]:
            continue
        dx = points_a[i][0] - points_b[i][0]
        dy = points_a[i][1] - points_b[i][1]
        d_sq = dx * dx + dy * dy
        per_kpt.append(math.exp(-d_sq / (2 * scale_sq * kappa**2)))
    return float(sum(per_kpt) / len(per_kpt))


def test_oks_matches_legacy_formula_by_hand():
    """``FilterPipeline._oks`` equals the legacy bbox-area/kappa=0.1 OKS value.

    Two overlapping instances with known keypoints. Instance A bbox is
    [0,0]..[10,10] → area = 100. With kappa=0.1, the per-keypoint denominator
    is ``2 * 100 * 0.1**2 = 2.0``.

    Keypoints (A vs B):
      node0: (0,0)   vs (0,0)    → d^2 = 0   → exp(0)        = 1.0
      node1: (10,0)  vs (12,0)   → d^2 = 4   → exp(-4/2)     = exp(-2)
      node2: (0,10)  vs (3,14)   → d^2 = 25  → exp(-25/2)    = exp(-12.5)
      node3: (10,10) vs (10,10)  → d^2 = 0   → exp(0)        = 1.0
    OKS = mean of the four = (1 + e^-2 + e^-12.5 + 1) / 4.
    """
    a = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
    b = [(0.0, 0.0), (12.0, 0.0), (3.0, 14.0), (10.0, 10.0)]

    # Hand-computed expected value.
    expected = (1.0 + math.exp(-2.0) + math.exp(-12.5) + 1.0) / 4.0

    a_t = torch.tensor(a, dtype=torch.float64)
    b_t = torch.tensor(b, dtype=torch.float64)
    got = FilterPipeline._oks(a_t, b_t)

    # Matches both the by-hand value and the legacy reference reimplementation.
    assert got == pytest.approx(expected, abs=1e-9)
    assert got == pytest.approx(_legacy_oks(a, b), abs=1e-9)


def test_oks_scale_from_instance_a_only():
    """Scale uses A's own valid keypoints, even where B is NaN there.

    Legacy derives the bbox scale from ``points_a[valid_a]`` (instance A's own
    valid keypoints), NOT from the jointly-visible set. Here node1 is NaN in B,
    so it does not contribute to the OKS mean, but it MUST still expand A's bbox
    (and thus the scale) exactly as legacy does.
    """
    a = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
    b = [(0.0, 0.0), (float("nan"), float("nan")), (3.0, 14.0), (10.0, 10.0)]

    # Jointly-visible nodes: 0, 2, 3. Scale still from A's full bbox (area 100).
    #   node0: d^2 = 0       → 1.0
    #   node2: d^2 = 9+16=25 → exp(-25/2) = exp(-12.5)
    #   node3: d^2 = 0       → 1.0
    expected = (1.0 + math.exp(-12.5) + 1.0) / 3.0

    a_t = torch.tensor(a, dtype=torch.float64)
    b_t = torch.tensor(b, dtype=torch.float64)
    got = FilterPipeline._oks(a_t, b_t)

    assert got == pytest.approx(expected, abs=1e-9)
    assert got == pytest.approx(_legacy_oks(a, b), abs=1e-9)


def test_oks_nms_keeps_same_instance_as_legacy():
    """OKS NMS keeps the higher-scoring instance legacy would keep.

    Two near-identical instances (OKS well above threshold). Legacy greedy NMS
    sorts by score descending, keeps the top one, and drops the other because
    ``oks > threshold``. The refactored pipeline must keep the same instance.
    """
    # Instance 0 (score 0.9) and instance 1 (score 0.5) are nearly coincident.
    a = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
    b = [(0.1, 0.1), (10.1, 0.0), (0.0, 10.1), (10.1, 10.1)]

    oks_ab = _legacy_oks(a, b)
    threshold = 0.5
    assert oks_ab > threshold  # legacy would suppress the lower-scoring one

    kpts = torch.tensor([[a, b]], dtype=torch.float64)
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.ones(1, 2, 4, dtype=torch.float64),
        instance_scores=torch.tensor([[0.9, 0.5]], dtype=torch.float64),
    )
    out = FilterPipeline(
        FilterConfig(
            overlapping=True,
            overlapping_threshold=threshold,
            overlapping_method="oks",
        )
    )(o)

    # Higher-scoring instance 0 kept; instance 1 dropped — same as legacy.
    assert not torch.isnan(out.pred_keypoints[0, 0]).any()
    assert torch.isnan(out.pred_keypoints[0, 1]).all()


# ─────────────────────────────────────────────────────────────────────────
# 8. Filter order — combinations apply cheap → expensive
# ─────────────────────────────────────────────────────────────────────────


def test_combined_filters_apply_in_canonical_order():
    """A multi-filter config applies filters in the cheap→expensive order."""
    o = _make_outputs()
    cfg = FilterConfig(min_peak_value=0.1, min_visible_nodes=1, min_instance_score=0.5)
    out = FilterPipeline(cfg)(o)
    # Instance 1 has score 0.30 (below 0.5) → dropped after instance-score
    # filter, regardless of earlier passes.
    assert torch.isnan(out.pred_keypoints[0, 1]).all()


# ─────────────────────────────────────────────────────────────────────────
# 9. FilterConfig is picklable (Tom's constraint)
# ─────────────────────────────────────────────────────────────────────────


def test_filter_config_is_picklable():
    """``FilterConfig`` round-trips through pickle (multi-process safety)."""
    cfg = FilterConfig(
        min_peak_value=0.2,
        min_instance_score=0.3,
        overlapping=True,
        overlapping_threshold=0.5,
        overlapping_method="oks",
    )
    back = pickle.loads(pickle.dumps(cfg))
    assert back == cfg
    assert back.overlapping_method == "oks"


# ─────────────────────────────────────────────────────────────────────────
# 10. FilterPipeline.run convenience
# ─────────────────────────────────────────────────────────────────────────


def test_run_classmethod_matches_instance_apply():
    o = _make_outputs()
    cfg = FilterConfig(min_instance_score=0.5)
    via_run = FilterPipeline.run(o, cfg)
    via_inst = FilterPipeline(cfg)(o)
    torch.testing.assert_close(
        via_run.pred_keypoints, via_inst.pred_keypoints, equal_nan=True
    )


# ─────────────────────────────────────────────────────────────────────────
# COCO post-processing: rescoring + OKS-NMS
# ─────────────────────────────────────────────────────────────────────────


def test_rescore_box_score_times_mean_keypoint_score():
    """score = stage-1 score x mean of keypoint scores above the threshold."""
    out = _make_outputs()
    res = FilterPipeline.run(out, FilterConfig(rescore_keypoint_threshold=0.2))
    expected = [
        0.85 * (0.9 + 0.8 + 0.7 + 0.6) / 4,
        0.30 * (0.4 + 0.3) / 2,  # 0.2 is not above 0.2
        0.55 * 0.95,
    ]
    assert res.instance_scores[0].tolist() == pytest.approx(expected)
    # Keypoints are untouched (rescoring is not a filter).
    assert torch.equal(res.pred_keypoints, out.pred_keypoints)


def test_rescore_edge_cases():
    """No keypoint above the threshold scores 0; empty slots stay NaN."""
    out = _make_outputs()
    kpts = out.pred_keypoints.clone()
    kpts[0, 2] = float("nan")
    out = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=out.pred_peak_values,
        pred_centroid_values=torch.tensor([[0.5, 0.5, 0.5]]),
    )
    res = FilterPipeline.run(out, FilterConfig(rescore_keypoint_threshold=0.5))
    # No instance_scores: the stage-1 (centroid) value is the base.
    assert res.instance_scores[0, 0].item() == pytest.approx(0.5 * 0.75)
    assert res.instance_scores[0, 1].item() == 0.0
    assert math.isnan(res.instance_scores[0, 2].item())


def _mmpose_oks_nms(kpts, scores, areas, sigmas, thr):
    """Reference: mmpose ``oks_nms`` / ``oks_iou`` (vis_thr=None), in numpy."""
    import numpy as np

    vars_ = (sigmas * 2) ** 2
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        d = kpts[order[1:]] - kpts[i]
        e = (d**2).sum(-1) / vars_ / ((areas[i] + areas[order[1:]]) / 2)[:, None] / 2
        oks = np.exp(-e).mean(-1)
        order = order[np.where(oks <= thr)[0] + 1]
    return sorted(keep)


def test_oks_nms_matches_mmpose():
    """OKS-NMS keeps exactly the instances mmpose's oks_nms keeps."""
    import numpy as np

    rng = np.random.default_rng(0)
    n_nodes, n_inst = 5, 12
    sigmas = np.array([0.026, 0.079, 0.072, 0.107, 0.089])
    centers = rng.uniform(0, 100, size=(4, 2))
    kpts = centers[rng.integers(0, 4, n_inst)][:, None] + rng.normal(
        0, 3, size=(n_inst, n_nodes, 2)
    )
    scores = rng.uniform(0, 1, n_inst)
    windows = np.stack(
        [kpts.min(1) - 10, kpts.max(1) + 10], axis=1
    )  # (I, 2, 2) corners
    areas = np.prod(windows[:, 1] - windows[:, 0], axis=-1)
    expected = _mmpose_oks_nms(kpts, scores, areas, sigmas, 0.5)
    assert 1 < len(expected) < n_inst

    corners = np.stack(
        [
            windows[:, 0],
            np.stack([windows[:, 1, 0], windows[:, 0, 1]], -1),
            windows[:, 1],
            np.stack([windows[:, 0, 0], windows[:, 1, 1]], -1),
        ],
        axis=1,
    )  # (I, 4, 2), as TopDownLayer's instance_bboxes
    out = Outputs(
        pred_keypoints=torch.tensor(kpts[None], dtype=torch.float32),
        pred_peak_values=torch.ones(1, n_inst, n_nodes),
        instance_scores=torch.tensor(scores[None], dtype=torch.float32),
        instance_bboxes=torch.tensor(corners[None], dtype=torch.float32),
    )
    cfg = FilterConfig(oks_nms_threshold=0.5, oks_sigmas=sigmas.tolist())
    res = FilterPipeline.run(out, cfg)
    kept = (~torch.isnan(res.pred_keypoints[0]).all(-1).all(-1)).nonzero()
    assert kept.flatten().tolist() == expected


def test_oks_nms_needs_per_node_sigmas():
    """An unresolved sigma spec is the Predictor's job; the pipeline refuses it."""
    out = _make_outputs()
    with pytest.raises(ValueError, match="one oks_sigma per node"):
        FilterPipeline.run(out, FilterConfig(oks_nms_threshold=0.9))
    with pytest.raises(ValueError, match="Expected 4"):
        FilterPipeline.run(
            out, FilterConfig(oks_nms_threshold=0.9, oks_sigmas=[0.1, 0.1])
        )
    # Lists are stored as hashable tuples, so the config stays a value type.
    cfg = FilterConfig(oks_nms_threshold=0.9, oks_sigmas=[0.1] * 4)
    assert cfg.oks_sigmas == (0.1,) * 4
    assert pickle.loads(pickle.dumps(cfg)) == cfg


def test_predictor_resolves_oks_nms_sigmas_from_skeleton():
    """A Predictor fills OKS-NMS sigmas from its skeleton's node names."""
    import sleap_io as sio

    from sleap_nn.evaluation_coco import COCO_KEYPOINT_SIGMAS
    from sleap_nn.inference.predictor import Predictor

    skel = sio.Skeleton(nodes=["nose", "left_hip", "tail"])
    pred = Predictor(
        layer=object(),
        skeleton=skel,
        filter_config=FilterConfig(oks_nms_threshold=0.9),
    )
    assert pred.filter_config.oks_sigmas == pytest.approx(
        (COCO_KEYPOINT_SIGMAS["nose"], COCO_KEYPOINT_SIGMAS["left_hip"], 0.025)
    )
    pred = Predictor(
        layer=object(),
        skeleton=skel,
        filter_config=FilterConfig(oks_nms_threshold=0.9, oks_sigmas=0.05),
    )
    assert pred.filter_config.oks_sigmas == pytest.approx((0.05,) * 3)


# ---------------------------------------------------------------------------
# Fewer GPU copies, same instances kept
# ---------------------------------------------------------------------------

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]


def _crowded(device="cpu", seed=0, B=3, I=12, N=4):
    """Frames of clustered instances, most of them near-duplicates of another."""
    rng = np.random.default_rng(seed)
    center = rng.uniform(0, 60, (B, 3, 1, 2))[:, np.arange(I) % 3]
    shape = rng.uniform(0, 40, (B, 1, N, 2))
    kpts = center + shape + rng.normal(0, 3, (B, I, N, 2))
    kpts[rng.random((B, I, N)) < 0.1] = np.nan
    kpts[:, -3:] = np.nan
    kpts = torch.from_numpy(kpts.astype(np.float32))
    lo = kpts.nan_to_num(1e6).amin(dim=2)
    hi = kpts.nan_to_num(-1e6).amax(dim=2)
    boxes = torch.cat([lo, hi], dim=-1)
    boxes[:, -3:] = float("nan")
    boxes[:, 2] = float("nan")  # an instance without its box
    scores = torch.from_numpy(rng.random((B, I)).astype(np.float32))
    scores[:, -3:] = float("nan")
    half = scores.clone()
    half[:, ::2] = float("nan")  # the NMS then falls back to instance_scores
    corners = torch.stack([lo, hi, lo, hi], dim=2)
    vals = torch.from_numpy(rng.uniform(0.2, 1, (B, I, N)).astype(np.float32))
    return Outputs(
        pred_keypoints=kpts,
        pred_peak_values=vals,
        pred_bboxes=boxes,
        pred_bbox_scores=half,
        pred_bbox_classes=torch.zeros(B, I, dtype=torch.long),
        instance_bboxes=corners,
        instance_scores=scores,
        instance_valid=torch.ones(B, I, dtype=torch.bool),
    ).to(device)


def _loop_pose_nms(outputs, cfg):
    """Which slots go, from :func:`pose_oks_duplicate_nms` alone, field by field."""
    from sleap_nn.inference.ops.filters import (
        _derive_instance_boxes_xyxy,
        pose_oks_duplicate_nms,
    )

    o = outputs.cpu()
    k, v = o.pred_keypoints.numpy(), o.pred_peak_values.numpy()
    pb, ib = o.pred_bboxes.numpy(), o.instance_bboxes.numpy()
    drop = np.zeros(k.shape[:2], dtype=bool)
    for b in range(len(k)):
        has = np.isfinite(k[b]).all(-1).any(-1) | np.isfinite(pb[b]).all(-1)
        a = np.flatnonzero(has)
        s = o.pred_bbox_scores[b].numpy().astype(np.float64)
        s = np.where(np.isfinite(s), s, o.instance_scores[b].numpy())[a]
        boxes = _derive_instance_boxes_xyxy(k[b, a], pb[b, a], ib[b, a])
        kept = pose_oks_duplicate_nms(
            boxes,
            s,
            k[b, a],
            v[b, a],
            box_iou_thr=cfg.pose_nms_box_iou,
            pose_oks_thr=cfg.pose_nms_oks_threshold,
            min_box_iou_for_pose_nms=cfg.pose_nms_min_box_iou,
            min_kpt_conf=cfg.pose_nms_min_kpt_conf,
            min_shared_kpts=cfg.pose_nms_min_shared_kpts,
            oks_sigma=cfg.pose_nms_oks_sigma,
        )
        drop[b, np.setdiff1d(a, a[kept])] = True
    return torch.from_numpy(drop)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seed", range(3))
def test_pose_nms_drops_what_the_numpy_algorithm_drops(seed, device):
    from sleap_nn.inference.layers.configs import PostprocessConfig
    from sleap_nn.inference.ops.filters import apply_pose_oks_nms_to_outputs

    cfg = PostprocessConfig(pose_nms_oks_threshold=0.65)
    out = _crowded(device, seed)
    drop = _loop_pose_nms(out, cfg)
    assert 0 < drop.sum() < drop.numel()
    got = apply_pose_oks_nms_to_outputs(out, cfg)
    for name in ("pred_keypoints", "pred_peak_values", "instance_scores"):
        before, after = getattr(out, name), getattr(got, name)
        assert after.device == before.device and after.dtype == before.dtype
        want = before.cpu().clone()
        want[drop] = float("nan")
        torch.testing.assert_close(after.cpu(), want, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(got.pred_bbox_classes.cpu() == -1, drop)
    assert torch.equal(got.instance_valid.cpu(), ~drop)


def test_pose_nms_without_peak_values_boxes_or_scores():
    """Unset fields are ``None`` on the host, as they were."""
    from sleap_nn.inference.layers.configs import PostprocessConfig
    from sleap_nn.inference.ops.filters import (
        _instance_fields_to_numpy,
        apply_pose_oks_nms_to_outputs,
    )

    full = _crowded()
    out = Outputs(pred_keypoints=full.pred_keypoints)
    host = _instance_fields_to_numpy(out, ("pred_keypoints", "pred_bboxes"))
    assert host["pred_bboxes"] is None
    np.testing.assert_array_equal(host["pred_keypoints"], full.pred_keypoints.numpy())
    cfg = PostprocessConfig(pose_nms_oks_threshold=0.65)
    got = apply_pose_oks_nms_to_outputs(out, cfg)
    n = torch.isfinite(got.pred_keypoints).any(-1).any(-1).sum()
    assert 0 < n < torch.isfinite(out.pred_keypoints).any(-1).any(-1).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pose_nms_makes_one_copy_each_way(monkeypatch):
    """Six fields, one GPU-to-host copy, and the drop mask goes back once."""
    from sleap_nn.inference.layers.configs import PostprocessConfig
    from sleap_nn.inference.ops.filters import apply_pose_oks_nms_to_outputs

    out = _crowded("cuda")
    down, up = [], []
    cpu, to = torch.Tensor.cpu, torch.Tensor.to

    def spy_cpu(self, *args, **kwargs):
        down.append(self.is_cuda)
        return cpu(self, *args, **kwargs)

    def spy_to(self, *args, **kwargs):
        result = to(self, *args, **kwargs)
        up.append(result.is_cuda and not self.is_cuda)
        return result

    monkeypatch.setattr(torch.Tensor, "cpu", spy_cpu)
    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    off = apply_pose_oks_nms_to_outputs(out, PostprocessConfig())
    assert off is out and not down and not up  # off: nothing at all
    on = apply_pose_oks_nms_to_outputs(
        out, PostprocessConfig(pose_nms_oks_threshold=0.65)
    )
    assert on is not out and sum(down) == 1 and sum(up) == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_fields_of_several_dtypes_come_back_unchanged(device):
    from sleap_nn.inference.ops.filters import _instance_fields_to_numpy

    out = _crowded(device)
    out = attrs.evolve(out, instance_scores=out.instance_scores.half())
    names = ("pred_keypoints", "instance_scores", "pred_bbox_classes", "pred_bboxes")
    host = _instance_fields_to_numpy(out, names)
    for name in names:
        want = getattr(out, name).cpu().numpy()
        assert host[name].dtype == want.dtype
        np.testing.assert_array_equal(host[name], want)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "cfg",
    [
        FilterConfig(oks_nms_threshold=0.5, oks_sigmas=(0.1,) * 4),
        FilterConfig(overlapping=True, overlapping_threshold=0.5),
        FilterConfig(
            overlapping=True, overlapping_threshold=0.3, overlapping_method="oks"
        ),
    ],
)
def test_greedy_filters_keep_the_same_instances_on_any_device(cfg, device):
    """The greedy passes run on the host; the result is on the outputs' device."""
    out = _crowded(device)
    got = FilterPipeline.run(out, cfg)
    want = FilterPipeline.run(_crowded("cpu"), cfg)
    assert got.pred_keypoints.device.type == device
    torch.testing.assert_close(
        got.pred_keypoints.cpu(), want.pred_keypoints, rtol=0, atol=0, equal_nan=True
    )
    n = torch.isfinite(want.pred_keypoints).any(-1).any(-1).sum()
    assert 3 <= n < torch.isfinite(out.pred_keypoints).any(-1).any(-1).sum()
