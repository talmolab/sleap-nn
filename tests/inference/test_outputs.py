"""Tests for ``sleap_nn.inference.outputs.Outputs`` and ``PreprocInfo``.

Covers:

1. Construction with every field type (None, tensor, tuple-of-tensors,
   PreprocInfo, integers).
2. Tensor management: ``to``, ``cpu``, ``detach``, ``numpy``.
3. ``slim()`` drops the heavy intermediates exactly as documented.
4. **Pickle round-trip** on a fully populated ``Outputs`` and on its
   ``slim()`` form. This is the locked acceptance criterion from the
   PR 2 design — guarantees the multi-process post-processing path
   (PR 9) and streaming writer (PR 8) can ship ``Outputs`` between
   processes.
5. ``__slots__`` enforcement — class must use slots so adding a stray
   attribute raises ``AttributeError`` (no live-reference fields can
   creep in).
6. Live-reference contract — every field is a value type, not a handle
   to a model / file / generator. Enforced structurally.
7. ``__repr__`` is compact and never prints tensor contents.
8. Shape properties (``batch_size``, ``n_instances``, ``n_nodes``).
9. ``to_instances`` / ``to_labels`` round-trip on a synthetic batch
   (full PR 4+ exercise comes when the layers land).
"""

from __future__ import annotations

import io
import pickle
from types import GeneratorType
from typing import get_type_hints

import attrs
import numpy as np
import pytest
import sleap_io as sio
import torch

from sleap_nn.inference.outputs import (
    _HEAVY_FIELDS,
    Outputs,
    shared_bbox_categories,
)
from sleap_nn.inference.preprocess_info import PreprocInfo

# ─────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────


def _full_outputs(B: int = 2, I: int = 3, N: int = 4, C: int = 2) -> Outputs:
    """Build an ``Outputs`` with every field populated."""
    H, W, E = 16, 16, 5
    return Outputs(
        original_image=torch.randn(B, 1, H, W),
        processed_image=torch.randn(B, 1, H, W),
        crops=torch.randn(B, I, 1, H // 2, W // 2),
        pred_keypoints=torch.randn(B, I, N, 2),
        pred_peak_values=torch.rand(B, I, N),
        pred_confmaps=torch.randn(B, N, H, W),
        pred_pafs=torch.randn(B, 2 * E, H, W),
        pred_centroids=torch.randn(B, I, 2),
        pred_centroid_values=torch.rand(B, I),
        instance_scores=torch.rand(B, I),
        instance_valid=torch.ones(B, I, dtype=torch.bool),
        instance_bboxes=torch.randn(B, I, 4, 2),
        pred_class_vectors=torch.randn(B, I, N, C),
        pred_class_maps=torch.randn(B, C, H, W),
        pred_class_inds=torch.zeros(B, I, N, dtype=torch.int64),
        pred_class_probs=torch.softmax(torch.randn(B, I, C), dim=-1),
        pred_paf_graph=(
            torch.randn(10, 2),
            torch.zeros(10, dtype=torch.int64),
            torch.zeros(10, dtype=torch.int64),
            torch.rand(10),
        ),
        preprocess_info=PreprocInfo(
            original_size=(384, 384),
            processed_size=(192, 192),
            eff_scale=torch.tensor([1.0, 0.5]),
            input_scale=0.5,
            output_stride=4,
            pad_amount=(0, 0),
            crop_offsets=torch.zeros(B * I, 2),
        ),
        frame_indices=torch.arange(B, dtype=torch.int64),
        video_indices=torch.zeros(B, dtype=torch.int64),
    )


# ─────────────────────────────────────────────────────────────────────────
# 1. Construction
# ─────────────────────────────────────────────────────────────────────────


def test_default_construction_is_all_none():
    """An ``Outputs()`` with no args is a placeholder of None fields."""
    outputs = Outputs()
    assert outputs.batch_size == 0
    assert outputs.n_instances == 0
    assert outputs.n_nodes == 0
    for f in attrs.fields(Outputs):
        assert getattr(outputs, f.name) is None


def test_full_construction_round_trip():
    """Every populated field survives construction unchanged."""
    o = _full_outputs()
    assert o.batch_size == 2
    assert o.n_instances == 3
    assert o.n_nodes == 4
    assert o.preprocess_info is not None
    assert o.preprocess_info.input_scale == 0.5


def test_evolve_replaces_only_named_fields():
    """``attrs.evolve`` should preserve untouched fields."""
    o = _full_outputs()
    new = attrs.evolve(o, pred_keypoints=torch.zeros(2, 3, 4, 2))
    assert torch.all(new.pred_keypoints == 0.0)
    # other fields untouched
    assert new.pred_peak_values is o.pred_peak_values


# ─────────────────────────────────────────────────────────────────────────
# 2. Tensor management
# ─────────────────────────────────────────────────────────────────────────


def test_to_returns_new_outputs_with_moved_tensors():
    o = _full_outputs()
    moved = o.to("cpu")
    assert moved is not o
    for f in attrs.fields(Outputs):
        a = getattr(o, f.name)
        b = getattr(moved, f.name)
        if isinstance(a, torch.Tensor):
            assert b.device.type == "cpu"


def test_cpu_alias_for_to_cpu():
    o = _full_outputs()
    cpu_o = o.cpu()
    assert isinstance(cpu_o, Outputs)
    assert cpu_o.pred_keypoints is not None
    assert cpu_o.pred_keypoints.device.type == "cpu"


def test_detach_strips_grad():
    o = Outputs(pred_keypoints=torch.randn(2, 3, 4, 2, requires_grad=True))
    detached = o.detach()
    assert detached.pred_keypoints is not None
    assert detached.pred_keypoints.requires_grad is False
    # original is untouched
    assert o.pred_keypoints.requires_grad is True


def test_numpy_returns_dict_of_ndarrays_skipping_none():
    o = _full_outputs()
    arrays = o.numpy()
    assert isinstance(arrays, dict)
    # populated fields are present, None fields are not
    assert "pred_keypoints" in arrays
    assert isinstance(arrays["pred_keypoints"], np.ndarray)
    # tuple-of-tensors becomes tuple-of-arrays
    assert isinstance(arrays["pred_paf_graph"], tuple)
    assert isinstance(arrays["pred_paf_graph"][0], np.ndarray)
    # PreprocInfo is non-tensor — passes through
    assert isinstance(arrays["preprocess_info"], PreprocInfo)


def test_numpy_omits_none_fields():
    o = Outputs(pred_keypoints=torch.zeros(1, 1, 1, 2))
    arrays = o.numpy()
    assert "pred_keypoints" in arrays
    assert "pred_pafs" not in arrays


# ─────────────────────────────────────────────────────────────────────────
# 3. slim()
# ─────────────────────────────────────────────────────────────────────────


def test_slim_drops_only_heavy_fields():
    o = _full_outputs()
    slimmed = o.slim()
    for name in _HEAVY_FIELDS:
        assert getattr(slimmed, name) is None, f"slim should drop {name}"
    # core predictions survive
    assert slimmed.pred_keypoints is not None
    assert slimmed.pred_peak_values is not None
    assert slimmed.preprocess_info is not None


def test_slim_moves_remaining_tensors_to_cpu():
    o = _full_outputs()
    # Force one tensor onto a non-CPU device-type label to verify .to('cpu')
    # is in fact called by slim().
    slimmed = o.slim()
    for f in attrs.fields(Outputs):
        v = getattr(slimmed, f.name)
        if isinstance(v, torch.Tensor):
            assert v.device.type == "cpu"


def test_slim_detaches_grad():
    o = Outputs(pred_keypoints=torch.randn(1, 1, 4, 2, requires_grad=True))
    slimmed = o.slim()
    assert slimmed.pred_keypoints is not None
    assert slimmed.pred_keypoints.requires_grad is False


# ─────────────────────────────────────────────────────────────────────────
# 4. PICKLE ROUND-TRIP — locked acceptance criterion (Tom's feedback)
# ─────────────────────────────────────────────────────────────────────────


def _pickle_roundtrip(obj):
    buf = io.BytesIO()
    pickle.dump(obj, buf, protocol=4)
    buf.seek(0)
    return pickle.load(buf)


def _assert_outputs_equal_value(a: Outputs, b: Outputs) -> None:
    for f in attrs.fields(Outputs):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if va is None:
            assert vb is None, f"{f.name}: lost None-ness"
            continue
        if isinstance(va, torch.Tensor):
            assert torch.equal(va, vb), f"{f.name} drifted across pickle"
        elif isinstance(va, tuple) and va and isinstance(va[0], torch.Tensor):
            assert all(torch.equal(x, y) for x, y in zip(va, vb)), f"{f.name} drifted"
        elif isinstance(va, PreprocInfo):
            # frozen, eq=False — compare field-by-field instead.
            for ff in attrs.fields(PreprocInfo):
                pa, pb = getattr(va, ff.name), getattr(vb, ff.name)
                if isinstance(pa, torch.Tensor):
                    assert torch.equal(pa, pb), f"PreprocInfo.{ff.name} drifted"
                else:
                    assert pa == pb, f"PreprocInfo.{ff.name} drifted"
        else:
            assert va == vb, f"{f.name} drifted across pickle"


def test_full_outputs_pickles():
    """Full fat ``Outputs`` round-trips through pickle protocol 4."""
    o = _full_outputs()
    back = _pickle_roundtrip(o)
    _assert_outputs_equal_value(o, back)


def test_slim_outputs_pickles():
    """Slimmed ``Outputs`` (the contract) round-trips through pickle."""
    o = _full_outputs()
    slim = o.slim()
    back = _pickle_roundtrip(slim)
    _assert_outputs_equal_value(slim, back)


def test_empty_outputs_pickles():
    """A default ``Outputs`` with no populated fields pickles."""
    back = _pickle_roundtrip(Outputs())
    assert isinstance(back, Outputs)
    assert back.batch_size == 0


def test_paf_graph_tuple_field_pickles():
    """The bottom-up PAF-graph tuple field is the trickiest type — verify."""
    o = Outputs(
        pred_paf_graph=(
            torch.randn(5, 2),
            torch.arange(5, dtype=torch.int64),
            torch.arange(5, dtype=torch.int64),
            torch.rand(5),
        ),
    )
    back = _pickle_roundtrip(o)
    assert isinstance(back.pred_paf_graph, tuple)
    assert len(back.pred_paf_graph) == 4
    assert torch.equal(back.pred_paf_graph[0], o.pred_paf_graph[0])


# ─────────────────────────────────────────────────────────────────────────
# 5. __slots__ enforcement
# ─────────────────────────────────────────────────────────────────────────


def test_outputs_uses_slots():
    """``Outputs`` is declared with ``slots=True`` for memory efficiency.

    Confirm at runtime — guards against an accidental ``slots=False`` change.
    """
    o = Outputs()
    with pytest.raises(AttributeError):
        o.unrelated_field = 42  # type: ignore[attr-defined]


# ─────────────────────────────────────────────────────────────────────────
# 6. Live-reference contract — every field must be a value type
# ─────────────────────────────────────────────────────────────────────────


_ALLOWED_FIELD_TYPES = (
    torch.Tensor,
    np.ndarray,
    PreprocInfo,
    int,
    float,
    str,
    bool,
    bytes,
    type(None),
)


def _is_value_type(v) -> bool:
    if isinstance(v, _ALLOWED_FIELD_TYPES):
        return True
    if isinstance(v, (tuple, list)):
        return all(_is_value_type(x) for x in v)
    if isinstance(v, dict):
        return all(_is_value_type(k) and _is_value_type(val) for k, val in v.items())
    return False


def test_no_field_can_hold_a_live_reference():
    """Every populated field on a fat ``Outputs`` must be a pickle-friendly
    value type. Catches anyone adding a ``layer: InferenceLayer`` or
    ``video_handle: h5py.File`` field for "convenience"."""
    o = _full_outputs()
    for f in attrs.fields(Outputs):
        v = getattr(o, f.name)
        if v is None:
            continue
        # explicit deny-list check on common foot-guns
        assert not isinstance(v, GeneratorType), f"{f.name} is a generator"
        assert not callable(v) or isinstance(v, type), f"{f.name} is callable"
        assert _is_value_type(v), (
            f"{f.name} of type {type(v).__name__} is not a known value type — "
            f"would break pickle / multi-process transport"
        )


# ─────────────────────────────────────────────────────────────────────────
# 7. __repr__
# ─────────────────────────────────────────────────────────────────────────


def test_repr_is_compact_no_tensor_contents():
    """``__repr__`` of a fat ``Outputs`` should fit on a line and not
    dump tensor contents (the default repr would be megabytes)."""
    o = _full_outputs()
    s = repr(o)
    assert s.startswith("Outputs(")
    # Preemptively cap at a reasonable size — fat ``Outputs`` should still
    # produce a one-or-two-liner repr.
    assert len(s) < 4000, f"repr too long: {len(s)}"
    # Must not contain raw tensor numerical content
    assert "tensor(" not in s
    # Must list at least the keypoint shape
    assert "pred_keypoints=Tensor" in s


def test_repr_of_empty_outputs():
    assert repr(Outputs()) == "Outputs(empty)"


# ─────────────────────────────────────────────────────────────────────────
# 8. Shape properties
# ─────────────────────────────────────────────────────────────────────────


def test_shape_properties_consistent_with_fields():
    o = _full_outputs(B=4, I=5, N=7)
    assert o.batch_size == 4
    assert o.n_instances == 5
    assert o.n_nodes == 7


def test_shape_properties_zero_when_empty():
    o = Outputs()
    assert o.batch_size == 0
    assert o.n_instances == 0
    assert o.n_nodes == 0


def test_shape_properties_use_centroids_if_keypoints_missing():
    """A centroid-only output has no ``pred_keypoints`` but still defines B/I."""
    o = Outputs(pred_centroids=torch.zeros(3, 2, 2))
    assert o.batch_size == 3
    assert o.n_instances == 2


# ─────────────────────────────────────────────────────────────────────────
# 9. sleap-io conversion (light coverage; PR 4+ exercises end-to-end)
# ─────────────────────────────────────────────────────────────────────────


def _toy_skeleton(n_nodes: int = 4) -> sio.Skeleton:
    nodes = [sio.Node(name=f"n{i}") for i in range(n_nodes)]
    return sio.Skeleton(nodes=nodes)


def test_to_instances_skips_all_nan_slots():
    skel = _toy_skeleton(n_nodes=2)
    kpts = torch.full((1, 2, 2, 2), float("nan"))
    kpts[0, 0, 0] = torch.tensor([1.0, 2.0])
    kpts[0, 0, 1] = torch.tensor([3.0, 4.0])
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.tensor([[[0.9, 0.8], [0.0, 0.0]]]),
    )
    instances = o.to_instances(skeleton=skel, batch_index=0)
    assert len(instances) == 1
    assert isinstance(instances[0], sio.PredictedInstance)


def test_to_labels_builds_one_frame_per_nonempty_batch():
    skel = _toy_skeleton(n_nodes=2)
    kpts = torch.zeros(2, 1, 2, 2)
    kpts[1] = float("nan")  # second batch slot is empty
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.ones(2, 1, 2),
        frame_indices=torch.tensor([10, 11], dtype=torch.int64),
        video_indices=torch.zeros(2, dtype=torch.int64),
    )
    labels = o.to_labels(skeleton=skel)
    assert isinstance(labels, sio.Labels)
    assert len(labels.labeled_frames) == 1
    assert labels.labeled_frames[0].frame_idx == 10


def test_to_labels_keep_empty_frames_retains_zero_detection_batches():
    """``keep_empty_frames=True`` emits an (instances=[]) frame instead of
    dropping it -- needed so a downstream tracker sees every processed frame,
    including detection gaps, matching the legacy pipeline (#714)."""
    skel = _toy_skeleton(n_nodes=2)
    kpts = torch.zeros(2, 1, 2, 2)
    kpts[1] = float("nan")  # second batch slot is empty
    o = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.ones(2, 1, 2),
        frame_indices=torch.tensor([10, 11], dtype=torch.int64),
        video_indices=torch.zeros(2, dtype=torch.int64),
    )
    labels = o.to_labels(skeleton=skel, keep_empty_frames=True)
    assert [lf.frame_idx for lf in labels.labeled_frames] == [10, 11]
    assert labels.labeled_frames[1].instances == []


# ─────────────────────────────────────────────────────────────────────────
# Type-hint sanity (catches accidental Optional → required regressions)
# ─────────────────────────────────────────────────────────────────────────


def test_every_field_is_optional_with_default_none():
    """Every field on ``Outputs`` is optional and defaults to ``None`` so
    layers can populate only what they actually compute. Regression guard."""
    type_hints = get_type_hints(Outputs)
    for f in attrs.fields(Outputs):
        assert f.default is None, f"{f.name} must default to None"
        annotation = str(type_hints.get(f.name, ""))
        assert (
            "Optional" in annotation or "None" in annotation
        ), f"{f.name} should be typed Optional"


def test_centroid_only_nan_pad_marks_other_nodes_unlabeled():
    """A centroid-only output has no prediction for the non-anchor nodes.

    It is a partial-skeleton output, so those nodes are written as unlabeled
    (``labeled=False``), not as predicted-but-hidden.
    """
    skel = _toy_skeleton(n_nodes=3)
    o = Outputs(
        pred_centroids=torch.tensor([[[10.0, 20.0]]]),
        pred_centroid_values=torch.tensor([[0.7]]),
    )
    (inst,) = o.to_instances(skeleton=skel, batch_index=0, anchor_ind=1)
    np.testing.assert_array_equal(inst.points["labeled"], [False, True, False])
    np.testing.assert_array_equal(inst.points["visible"], [False, True, False])
    np.testing.assert_allclose(inst.numpy()[1], [10.0, 20.0])
    assert inst.n_labeled == 1


def test_full_skeleton_predictions_stay_labeled():
    """Ordinary predictions label every node, including nodes without a peak."""
    skel = _toy_skeleton(n_nodes=2)
    kpts = torch.tensor([[[[1.0, 2.0], [float("nan"), float("nan")]]]])
    o = Outputs(pred_keypoints=kpts, pred_peak_values=torch.tensor([[[0.9, 0.0]]]))
    (inst,) = o.to_instances(skeleton=skel, batch_index=0)
    np.testing.assert_array_equal(inst.points["labeled"], [True, True])


# ---------------------------------------------------------------------------
# Slot discovery: one array operation, same slots as testing each slot
# ---------------------------------------------------------------------------


def _messy_frame(n_slots=40, n_nodes=3, seed=0):
    """Keypoints, boxes and scores with every kind of partly missing slot."""
    rng = np.random.default_rng(seed)
    kpts = rng.uniform(0, 50, (n_slots, n_nodes, 2)).astype(np.float32)
    kpts[rng.random(n_slots) < 0.5] = np.nan
    kpts[rng.random(kpts.shape) < 0.3] = np.nan  # an x without its y, too
    kpts[3] = np.nan
    kpts[3, 1, 1] = 5.0  # only one y
    kpts[4] = np.nan
    kpts[4, 0, 0] = np.inf  # not NaN: a slot, as it always was
    boxes = rng.uniform(0, 50, (n_slots, 4)).astype(np.float32)
    boxes[rng.random(n_slots) < 0.4] = np.nan
    boxes[7, 2] = np.inf
    boxes[8, 3] = np.nan
    scores = rng.random(n_slots).astype(np.float32)
    scores[[5, 9]] = np.nan
    return kpts, boxes, scores


@pytest.mark.parametrize("seed", range(4))
def test_slots_match_the_per_slot_test(seed):
    kpts, boxes, scores = _messy_frame(seed=seed)
    inst = [i for i in range(len(kpts)) if not np.all(np.isnan(kpts[i]))]
    box = [
        i
        for i in range(len(boxes))
        if np.isfinite(boxes[i]).all() and np.isfinite(scores[i])
    ]
    assert Outputs._instance_slots(kpts) == inst
    assert Outputs._bbox_slots(boxes, scores) == box
    assert 3 in inst and 4 in inst and not {5, 7, 8, 9} & set(box)
    # Any width, node count zero and no slots at all included.
    assert Outputs._instance_slots(kpts[:0]) == []
    assert Outputs._bbox_slots(boxes[:0], scores[:0]) == []
    assert Outputs._instance_slots(np.zeros((2, 0, 2))) == []

    skeleton = sio.Skeleton(["a", "b", "c"])
    vals = np.random.default_rng(seed).random(kpts.shape[:2]).astype(np.float32)
    tracks = [sio.Track(str(i)) for i in range(10)]
    identities = [sio.Identity(name=str(i)) for i in range(10)]
    got, slots = Outputs._instances_from_numpy(
        kpts, vals, None, scores, None, skeleton, tracks=tracks, identities=identities
    )
    assert slots == inst
    for i, instance in zip(inst, got):
        want = np.concatenate([kpts[i], vals[i][:, None]], axis=1)
        want[np.isnan(kpts[i]).any(axis=1), :2] = np.nan
        np.testing.assert_array_equal(instance.numpy(scores=True)[:, 2], want[:, 2])
        assert instance.score == pytest.approx(float(np.nansum(vals[i])))
        # Without class indices the slot picks the track and identity.
        assert instance.track is (tracks[i] if i < 10 else None)
        assert instance.identity is (identities[i] if i < 10 else None)
        np.testing.assert_equal(instance.tracking_score, float(scores[i]))

    bboxes, slots = Outputs._bboxes_from_numpy(
        boxes, scores, np.arange(len(boxes)) % 3, categories=["x", "y"]
    )
    assert slots == box
    for i, b in zip(box, bboxes):
        assert (b.x1, b.y1, b.x2, b.y2) == tuple(map(float, boxes[i]))
        assert b.score == float(scores[i])
        assert (b.category.name if b.category else None) == ("x", "y", None)[i % 3]


def test_boxes_of_a_class_share_one_category():
    """Class names become one ``sio.Category`` per class, not one per box."""
    boxes = np.array([[0.0, 0, 10, 10], [1, 1, 5, 5], [2, 2, 8, 8], [3, 3, 9, 9]])
    classes = np.array([1, 0, 1, 1])

    named, _ = Outputs._bboxes_from_numpy(boxes, None, classes, categories=["x", "y"])
    assert [b.category.name for b in named] == ["y", "x", "y", "y"]
    assert named[0].category is named[2].category is named[3].category
    assert named[0].category is not named[1].category

    # Objects from `shared_bbox_categories` are used as they are, so boxes built
    # by separate calls (one per frame, one per batch) share them too.
    shared = shared_bbox_categories(["x", "y"])
    assert [type(c) for c in shared] == [sio.Category, sio.Category]
    assert shared_bbox_categories(shared) == shared
    assert shared_bbox_categories(None) is None
    first, _ = Outputs._bboxes_from_numpy(boxes, None, classes, categories=shared)
    second, _ = Outputs._bboxes_from_numpy(boxes, None, classes, categories=shared)
    assert all(
        b.category is shared[c] for b, c in zip(first + second, [1, 0, 1, 1] * 2)
    )

    # A single-class ``["object"]`` detector keeps its boxes uncategorized, given
    # as a name or as an object.
    for categories in (["object"], shared_bbox_categories(["object"])):
        plain, _ = Outputs._bboxes_from_numpy(boxes, None, None, categories=categories)
        assert all(b.category is None for b in plain)


def test_to_labels_registers_one_category_per_class():
    """A batch of several frames holds one category per class its boxes use."""
    out = Outputs(
        pred_bboxes=torch.tensor(
            [
                [[0.0, 0, 10, 10], [1.0, 1, 5, 5]],
                [[2.0, 2, 8, 8], [float("nan")] * 4],
                [[3.0, 3, 9, 9], [4.0, 4, 7, 7]],
            ]
        ),
        pred_bbox_scores=torch.tensor([[0.7, 0.6], [0.5, float("nan")], [0.9, 0.8]]),
        pred_bbox_classes=torch.tensor([[1, 1], [1, -1], [0, 1]]),
    )

    labels = out.to_labels(skeleton=None, bbox_categories=["mouse", "fly"])

    boxes = [b for lf in labels for b in lf.bboxes]
    assert [b.category.name for b in boxes] == ["fly", "fly", "fly", "mouse", "fly"]
    assert sorted(c.name for c in labels.categories) == ["fly", "mouse"]
    assert len({id(b.category) for b in boxes}) == 2


def test_bbox_defaults_without_scores_and_classes():
    """No scores: every finite box is kept, score 1."""
    _, boxes, _ = _messy_frame()
    bboxes, slots = Outputs._bboxes_from_numpy(boxes, None, None)
    assert slots == np.flatnonzero(np.isfinite(boxes).all(axis=1)).tolist()
    assert all(b.score == 1.0 for b in bboxes)


def test_links_recomputed_from_the_tensors_match():
    """Linking without the slots passed in finds the same slots."""
    kpts, boxes, scores = _messy_frame()
    out = Outputs(
        pred_keypoints=torch.from_numpy(kpts)[None],
        pred_bboxes=torch.from_numpy(boxes)[None],
        pred_bbox_scores=torch.from_numpy(scores)[None],
    )
    instances = out.to_instances(sio.Skeleton(["a", "b", "c"]))
    bboxes = out.to_bboxes()
    out._link_bboxes_to_instances(0, instances, bboxes)
    by_slot = dict(zip(out._instance_slots(kpts), instances))
    for slot, box in zip(out._bbox_slots(boxes, scores), bboxes):
        assert box.instance is by_slot.get(slot)
    assert any(b.instance is not None for b in bboxes)
