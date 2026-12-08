"""Sparse neighbour prompts, stall-free prompt steps and flip-test prompts.

Drawing only the occupied neighbour slots must equal drawing all of them bit for
bit. The references below are copies of the dense implementation this replaced.
CUDA cases are skipped without a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
import yaml
from omegaconf import OmegaConf
from sleap_io.io.skeleton import SkeletonYAMLEncoder
from torchvision.ops import box_iou

from sleap_nn.architectures.prompt_adapter import (
    PromptSpec,
    gather_points,
    occupied_neighbor_slots,
    pick_columns,
    render_frame_neighbor_prompts,
    render_spatial_prompt,
    render_spatial_prompt_with_neighbors,
)
from sleap_nn.data.oriented_crop import (
    OrientedCropSpec,
    _crop_corners,
    apply_affine_points,
    oriented_crop_affines_torch,
)
from sleap_nn.inference.bbox import _set_boxes, decode_set_keypoints
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig
from sleap_nn.inference.layers.topdown import TopDownLayer
from sleap_nn.training.lightning_modules import (
    TopDownCenteredInstanceLightningModule as TopDown,
)

NAN = float("nan")
HW = (40, 48)
NODES = ["a", "b", "c", "d", "e", "f"]
SYMMETRIES = [("b", "c"), ("e", "f")]
#: Point-only, single-node lines, and lines with alternatives and midpoints.
EDGE_SETS = {
    "points": [],
    "single": [["a", "d"], ["b", "c"]],
    "midpoints": [
        [["a", ["b", "c"]], "d"],
        [[["a", "b", "c"], ["b", "c", "d", "e", "f"], "e"], [["e", "f"], "d"]],
    ],
}
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def _spec(edges="midpoints", **kwargs):
    return PromptSpec.build(NODES, EDGE_SETS[edges], **kwargs)


@pytest.fixture
def deterministic():
    """`torch.use_deterministic_algorithms(True)` for one test.

    Not for CUDA matrix products, which also need ``CUBLAS_WORKSPACE_CONFIG`` set
    before the first one of the process.
    """
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


# ── Reference (dense) implementations ───────────────────────────────────────


def _dense_with_neighbors(kpts, vis, nk, nv, hw, **kw):
    target = render_spatial_prompt(kpts, vis, hw, **kw)
    squeeze = target.ndim == 3
    if squeeze:
        target = target.unsqueeze(0)
    B, C, H, W = target.shape
    K = kpts.shape[-2]
    if nk.ndim == 3:
        nk = nk.unsqueeze(0)
        nv = nv.unsqueeze(0) if nv is not None and nv.ndim == 2 else nv
    M = nk.shape[1]
    maps = render_spatial_prompt(
        nk.reshape(B * M, K, 2),
        nv.reshape(B * M, K) if nv is not None else None,
        hw,
        **kw,
    )
    out = torch.cat([target, maps.reshape(B, M, C, H, W).amax(dim=1)], dim=1)
    return out[0] if squeeze else out


def _dense_frame(
    boxes, k, v, M, hw, sample_inds=None, fallback=None, cap=8, thr=0.05, **kw
):
    N, K = k.shape[:2]
    if v is None:
        v = torch.isfinite(k).all(dim=-1).float()
    lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    side = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1.0)
    area = side[:, 0] * side[:, 1]
    iou = inter / (area[:, None] + area[None, :] - inter).clamp_min(1e-6)
    mask = (~torch.eye(N, device=k.device, dtype=torch.bool)) & (iou > thr)
    if sample_inds is not None:
        mask = mask & (sample_inds[:, None] == sample_inds[None, :])
    nk = torch.full((N, cap, K, 2), NAN, device=k.device)
    nv = torch.zeros((N, cap, K), device=k.device)
    if bool(mask.any()):
        take = min(cap, N)
        vals, idx = torch.topk(
            torch.where(mask, iou, torch.full_like(iou, -1.0)), k=take, dim=1
        )
        ok = vals > thr
        warped = apply_affine_points(k[idx], M)
        nk[:, :take] = torch.where(ok[:, :, None, None], warped, nk[:, :take])
        nv[:, :take] = torch.where(ok[:, :, None], v[idx], torch.zeros_like(v[idx]))
    tv = (
        v
        if fallback is None
        else torch.where(fallback[:, None], torch.zeros_like(v), v)
    )
    return _dense_with_neighbors(apply_affine_points(k, M), tv, nk, nv, hw, **kw)


# ── Inputs ──────────────────────────────────────────────────────────────────


def _padded_slots(seed, n, m=8, occupied=0.2):
    """Training-style ``(B, M, K, 2)`` NaN-padded neighbours."""
    g = torch.Generator().manual_seed(seed)
    K = len(NODES)
    kpts = torch.rand(n, K, 2, generator=g) * 60 - 8
    vis = torch.rand(n, K, generator=g)
    nk = torch.rand(n, m, K, 2, generator=g) * 60 - 8
    nv = torch.rand(n, m, K, generator=g)
    # Missing points, zero / negative / non-finite visibilities, empty slots.
    nk[torch.rand(n, m, K, generator=g) < 0.2] = NAN
    nv[torch.rand(n, m, K, generator=g) < 0.1] = 0.0
    nv[torch.rand(n, m, K, generator=g) < 0.05] = -0.5
    nv[torch.rand(n, m, K, generator=g) < 0.05] = NAN
    nv[torch.rand(n, m, K, generator=g) < 0.02] = float("inf")
    empty = torch.rand(n, m, generator=g) >= occupied
    nk[empty] = NAN
    nv[empty] = 0.0
    kpts[torch.rand(n, K, generator=g) < 0.1] = NAN
    return kpts, vis, nk, nv


def _detections(seed, n, frames, spread):
    """Boxes, points, visibilities, affines and frames (small spread = crowded)."""
    g = torch.Generator().manual_seed(seed)
    K = len(NODES)
    centers = torch.rand(n, 2, generator=g) * spread
    half = 20 + 20 * torch.rand(n, 2, generator=g)
    boxes = torch.cat([centers - half, centers + half], dim=1)
    kpts = centers[:, None] + (torch.rand(n, K, 2, generator=g) * 2 - 1) * half[:, None]
    kpts[torch.rand(n, K, generator=g) < 0.1] = NAN
    vis = torch.rand(n, K, generator=g)
    vis[torch.rand(n, K, generator=g) < 0.1] = 0.0
    th = torch.rand(n, generator=g) * 6.28
    s = 0.4 + torch.rand(n, generator=g)
    A = torch.stack([s * th.cos(), s * th.sin(), -s * th.sin(), s * th.cos()], -1)
    A = A.reshape(n, 2, 2)
    t = torch.tensor([HW[1] / 2, HW[0] / 2]) - (A @ centers[:, :, None])[..., 0]
    M = torch.cat([A, t[:, :, None]], dim=2)
    return boxes, kpts, vis, M, torch.randint(0, frames, (n,), generator=g)


def _to(device, *tensors):
    return [t.to(device) if t is not None else None for t in tensors]


class _RecordingBackend:
    """Two-node network that records what it is given."""

    model = None
    device = "cpu"
    does_baked_postproc = False

    def __init__(self):
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x)
        return {"output": x[:, 0, :2, ::2, ::2].float()}

    def warmup(self, input_shape):
        pass


# ── Sparse == dense ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("edges", list(EDGE_SETS))
@pytest.mark.parametrize("occupied", [0.0, 0.1, 1.0])
def test_padded_slots_match_dense(device, edges, occupied, deterministic):
    spec = _spec(edges, symmetrize_pairs=[("b", "c")])
    kw = dict(sigma=5.0, edges=spec.edges, symmetrize_pairs=spec.symmetrize_pairs)
    for seed, n in enumerate((1, 2, 7, 33)):
        kpts, vis, nk, nv = _to(device, *_padded_slots(seed, n, occupied=occupied))
        for v, w in ((vis, nv), (None, None), (vis.pow(0.5), nv.clamp(0, 1).pow(0.5))):
            ref = _dense_with_neighbors(kpts, v, nk, w, HW, **kw)
            got = render_spatial_prompt_with_neighbors(kpts, v, nk, w, HW, **kw)
            assert torch.equal(got, ref)
            assert torch.equal(
                render_spatial_prompt_with_neighbors(
                    kpts, v, nk, w, HW, sparse=False, **kw
                ),
                ref,
            )
            # Known slots, in any shape, order and with repeats or empty slots.
            slots = occupied_neighbor_slots(nk, w)
            more = torch.cat([slots.flip(0), slots, slots.new_zeros(2)])[None]
            got = render_spatial_prompt_with_neighbors(
                kpts, v, nk, w, HW, nbr_slots=more.cpu(), **kw
            )
            assert torch.equal(got, ref)
        if occupied == 0.0:
            assert not ref[:, spec.channels_per_instance :].any()


@pytest.mark.parametrize("device", DEVICES)
def test_unbatched_points_match_dense(device):
    kpts, vis, nk, nv = _to(device, *_padded_slots(3, 1, occupied=0.5))
    args = (kpts[0], vis[0], nk[0], nv[0], HW)
    kw = dict(sigma=5.0, edges=_spec().edges)
    got = render_spatial_prompt_with_neighbors(*args, **kw)
    assert got.shape == (2 * _spec().channels_per_instance, *HW)
    assert torch.equal(got, _dense_with_neighbors(*args, **kw))


def test_batch_composition_does_not_change_a_sample():
    kpts, vis, nk, nv = _padded_slots(0, 9, occupied=0.4)
    kw = dict(sigma=5.0, edges=_spec().edges)
    full = render_spatial_prompt_with_neighbors(kpts, vis, nk, nv, HW, **kw)
    for i in range(9):
        one = [t[i : i + 1] for t in (kpts, vis, nk, nv)]
        assert torch.equal(
            render_spatial_prompt_with_neighbors(*one, HW, **kw)[0], full[i]
        )


#: Detections, frames and spread: no, some, and more than 8 neighbours.
FRAME_CASES = [
    (1, 1, 100),
    (2, 1, 20),
    (5, 5, 4000),
    (24, 16, 80),
    (40, 4, 150),
    (30, 1, 30),
]


def _check_frame_prompts(device, edges, n, frames, spread):
    spec = _spec(edges)
    kw = dict(sigma=5.0, edges=spec.edges)
    for seed in range(3):
        boxes, k, v, M, inds = _to(device, *_detections(seed, n, frames, spread))
        fb = torch.arange(n, device=device) % 3 == 0
        for vis, frame, fallback in (
            (v, inds, None),
            (None, None, None),
            (v, inds, fb),
        ):
            ref = _dense_frame(boxes, k, vis, M, HW, frame, fallback, **kw)
            for sparse in (True, False):
                got = render_frame_neighbor_prompts(
                    boxes,
                    k,
                    vis,
                    M,
                    HW,
                    sample_inds=frame,
                    target_fallback_mask=fallback,
                    sparse=sparse,
                    **kw,
                )
                assert torch.equal(got, ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("edges", list(EDGE_SETS))
@pytest.mark.parametrize("n, frames, spread", FRAME_CASES)
def test_frame_prompts_match_dense(device, edges, n, frames, spread):
    _check_frame_prompts(device, edges, n, frames, spread)


@needs_cuda
def test_frame_prompts_match_dense_in_deterministic_mode():
    """In a new process, since cuBLAS reads its setting once per process."""
    code = (
        "import torch; torch.use_deterministic_algorithms(True)\n"
        "from tests.architectures import test_sparse_neighbor_prompts as t\n"
        "for edges in t.EDGE_SETS:\n"
        "    for case in t.FRAME_CASES:\n"
        "        t._check_frame_prompts('cuda', edges, *case)\n"
    )
    root = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONPATH": path}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_crowded_case_has_more_than_eight_neighbours():
    """The (30, 1, 30) case above reaches the neighbour cap, and the cap matters."""
    boxes, k, v, M, _ = _detections(0, 30, 1, 30)
    neighbours = (box_iou(boxes, boxes) > 0.05).sum(dim=1) - 1
    assert neighbours.max() > 8

    def draw(cap, sparse=True):
        return render_frame_neighbor_prompts(
            boxes, k, v, M, HW, sigma=5.0, max_neighbors=cap, sparse=sparse
        )

    got, more = draw(8), draw(29)
    # Exact for one cap. Across caps, points are mapped in matrix products of
    # different sizes, which can round differently in the last bit.
    assert torch.equal(got, draw(8, sparse=False))
    assert torch.equal(more, draw(29, sparse=False))
    assert (more - got).max() > 0.1
    assert (more - got).min() > -1e-4


def test_empty_batch():
    out = render_frame_neighbor_prompts(
        torch.zeros(0, 4), torch.zeros(0, 6, 2), None, torch.zeros(0, 2, 3), HW
    )
    assert out.shape == (0, 12, *HW)


# ── Training: slots found before the batch moves to the GPU ─────────────────


def _module(vis_power=1.0):
    m = object.__new__(TopDown)
    torch.nn.Module.__init__(m)
    m.model = SimpleNamespace(
        backbone=SimpleNamespace(
            prompt_channels=16, prompt_sigma=5.0, prompt_vis_power=vis_power
        )
    )
    m.prompt_spec = _spec(neighbors=True)
    return m


def _batch(seed, n, occupied):
    kpts, vis, nk, nv = _padded_slots(seed, n, occupied=occupied)
    return {
        "prompt_kpts": kpts,
        "prompt_vis": vis,
        "neighbor_prompt_kpts": nk,
        "neighbor_prompt_vis": nv,
    }


@pytest.mark.parametrize("vis_power", [1.0, 0.5, 3.0])
@pytest.mark.parametrize("occupied", [0.0, 0.05, 0.5, 1.0])
def test_training_batch_slots(occupied, vis_power):
    lm = _module(vis_power)
    for n in (1, 5, 16):
        batch = _batch(n, n, occupied)
        X = torch.zeros(n, 3, *HW)
        plain = lm._prompt_from_batch(batch, X)
        out = lm.on_before_batch_transfer(dict(batch), 0)
        slots = out["neighbor_prompt_slots"]
        count = occupied_neighbor_slots(
            batch["neighbor_prompt_kpts"], batch["neighbor_prompt_vis"]
        ).numel()
        assert slots.shape == (n, -(-count // n))
        assert torch.equal(lm._prompt_from_batch(out, X), plain)


def test_training_hook_leaves_other_batches_alone():
    lm = _module()
    for batch in ({"instance_image": torch.zeros(2)}, [torch.zeros(1)]):
        assert lm.on_before_batch_transfer(batch, 0) is batch
        assert "neighbor_prompt_slots" not in batch


# ── No hidden GPU stalls ────────────────────────────────────────────────────


def _syncs(fn):
    """Number of synchronizing CUDA operations ``fn`` runs."""
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            fn()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return sum("synchronizing CUDA operation" in str(w.message) for w in seen)


def _oriented_spec():
    return OrientedCropSpec.build(["a", ["b", "c"]], ["d", "e"], [1.0, 1.3])


@needs_cuda
def test_sync_counter_sees_the_stalls_that_were_removed():
    x = torch.zeros(4, 6, device="cuda")
    assert _syncs(lambda: x[:, [0, 2]]) >= 1
    assert _syncs(lambda: x.new_tensor([1.0, 2.0])) >= 1
    assert _syncs(lambda: x.nonzero()) >= 1
    assert _syncs(lambda: x + 1) == 0


@needs_cuda
def test_prompt_steps_do_not_stall_the_gpu():
    dev = "cuda"
    spec = _spec(neighbors=True)
    boxes, k, v, M, inds = _to(dev, *_detections(0, 24, 8, 80))
    td = TopDownLayer(
        centroid_layer=None,
        centered_instance_layer=None,
        crop_size=HW,
        prompt_spec=spec,
    )
    td.prompt_point_idx = torch.tensor([0, 1, 2, -1, 4, 5])

    def gather():
        gather_points(k, td._point_idx("prompt_point_idx", k.device), v)

    gather()  # moves the index once
    assert _syncs(gather) == 0

    def oriented():
        oriented_crop_affines_torch(
            boxes, k[:, : len(_oriented_spec().nodes)], v[:, :5], HW, _oriented_spec()
        )

    oriented()
    assert _syncs(oriented) == 0

    kw = dict(sigma=5.0, edges=spec.edges)
    assert _syncs(lambda: render_spatial_prompt(k, v, HW, **kw)) == 0
    # One sync, as before: the host must learn how many neighbours there are.
    assert (
        _syncs(
            lambda: render_frame_neighbor_prompts(
                boxes, k, v, M, HW, sample_inds=inds, **kw
            )
        )
        == 1
    )


@needs_cuda
def test_training_prompts_do_not_stall_the_gpu():
    lm = _module()
    batch = lm.on_before_batch_transfer(_batch(0, 16, 0.2), 0)
    batch = {key: t.cuda() for key, t in batch.items()}
    X = torch.zeros(16, 3, *HW, device="cuda")
    assert _syncs(lambda: lm._prompt_from_batch(batch, X)) == 0


def _set_outputs(dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(0)
    return dict(
        pred_logits=(torch.randn(2, 20, 2, generator=g) * 3).to(device, dtype),
        pred_boxes=(torch.rand(2, 20, 4, generator=g) * 0.5 + 0.2).to(device, dtype),
        pred_keypoints=torch.rand(2, 20, 6, 2, generator=g).to(device, dtype),
        pred_keypoint_logits=torch.randn(2, 20, 6, generator=g).to(device, dtype),
    )


@needs_cuda
def test_box_decoding_does_not_stall_the_gpu():
    out = _set_outputs(device="cuda")
    assert _syncs(lambda: decode_set_keypoints(**out, img_hw=(480, 1025))) == 0


@needs_cuda
def test_flip_test_does_not_stall_the_gpu():
    layer = CenteredInstanceLayer(
        backend=_RecordingBackend(),
        output_stride=1,
        flip_test=True,
        flip_idx=torch.tensor([0, 2, 1]),
        prompt_flip_idx=torch.tensor([0, 2, 1, 3]),
    )
    packed = torch.rand(2, 1, 7, 8, 8, device="cuda")
    cms = torch.rand(2, 3, 8, 8, device="cuda")

    def flip():
        layer._flip_packed(packed, 3)
        layer._fuse_flips(cms, cms, 8)

    flip()  # moves the indices once
    assert _syncs(flip) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_cached_indices_follow_the_device(device):
    td = TopDownLayer(centroid_layer=None, centered_instance_layer=None, crop_size=HW)
    assert td._point_idx("prompt_point_idx", torch.device("cpu")) is None
    cpu_idx = torch.tensor([2, -1, 0])
    td.prompt_point_idx = cpu_idx
    pts = torch.rand(3, 4, 2)
    ref, _ = gather_points(pts, cpu_idx)
    here = pts.to(device)
    for target in (here, pts, here):  # back and forth
        idx = td._point_idx("prompt_point_idx", target.device)
        assert idx.device == target.device and idx is td.prompt_point_idx
        assert td._point_idx("prompt_point_idx", target.device) is idx
        got, _ = gather_points(target, idx)
        assert torch.equal(got.cpu().nan_to_num(-1), ref.nan_to_num(-1))
    with torch.inference_mode():
        corners = _crop_corners(11, 13, here.device)
    assert corners is _crop_corners(11, 13, here.device)
    assert corners.device == here.device and not corners.is_inference()
    assert corners.tolist() == [[-0.5, -0.5], [12.5, -0.5], [12.5, 10.5], [-0.5, 10.5]]


def test_indices_move_to_the_inputs_device_once():
    """Without a GPU: the meta device stands in for it."""
    layer = CenteredInstanceLayer(
        backend=_RecordingBackend(),
        output_stride=1,
        flip_idx=torch.tensor([0, 2, 1]),
        prompt_flip_idx=torch.tensor([0, 2, 1, 3]),
    )
    td = TopDownLayer(centroid_layer=None, centered_instance_layer=None, crop_size=HW)
    td.oriented_point_idx = torch.tensor([1, 0])
    packed = torch.empty(2, 1, 7, 8, 8, device="meta")
    cms = torch.empty(2, 3, 8, 8, device="meta")
    assert layer._flip_packed(packed, 3).shape == packed.shape
    assert layer._fuse_flips(cms, cms, 8).shape == cms.shape
    moved = td._point_idx("oriented_point_idx", packed.device)
    kept = (layer.prompt_flip_idx, layer.flip_idx, moved)
    assert all(index.device == packed.device for index in kept)
    layer._flip_packed(packed, 3)
    layer._fuse_flips(cms, cms, 8)
    assert layer.prompt_flip_idx is kept[0] and layer.flip_idx is kept[1]
    assert td._point_idx("oriented_point_idx", packed.device) is moved


@pytest.mark.parametrize("device", DEVICES)
def test_decoders_match_the_tensor_scaled_reference(device):
    x = torch.rand(5, 6, 2, device=device)
    assert torch.equal(pick_columns(x, (4, 0, 4)), x[:, [4, 0, 4]])

    out = _set_outputs(device=device)
    h, w = 481, 1025
    q = torch.arange(20, device=device).expand(2, 20)
    cx, cy, bw, bh = out["pred_boxes"].unbind(-1)
    ref = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
    ref = ref * ref.new_tensor([w, h, w, h])
    lim = ref.new_tensor([w - 1, h - 1, w - 1, h - 1])
    ref = torch.minimum(ref.clamp_min(0), lim)
    assert torch.equal(_set_boxes(out["pred_boxes"], q, (h, w)), ref)

    kw = dict(score_threshold=0.0, max_detections=20, visibility_threshold=0.0)
    points = decode_set_keypoints(**out, img_hw=(h, w), **kw)[3]
    order = out["pred_logits"][..., 0].sigmoid().sort(1, descending=True).indices
    want = out["pred_keypoints"] * out["pred_keypoints"].new_tensor([w, h])
    for b in range(2):
        assert torch.equal(points[b], want[b, order[b]])


def test_half_precision_keypoints_are_scaled_by_the_true_size():
    """fp16 cannot hold 1025 (it rounds to 1024), so the size must not be fp16."""
    out = _set_outputs(torch.float16)
    out["pred_keypoints"][:] = 1.0
    kw = dict(score_threshold=0.0, max_detections=20, visibility_threshold=0.0)
    points = decode_set_keypoints(**out, img_hw=(481, 1025), **kw)[3]
    assert points[..., 0].eq(1025).all() and points[..., 1].eq(481).all()


# ── Flip-test ───────────────────────────────────────────────────────────────


def test_flip_channels_swap_points_lines_and_neighbours():
    spec = PromptSpec.build(
        ["a", "b", "c", "d"],
        # b->d mirrors c->d (written in either direction); a->mid(b, c) is its own.
        [["b", "d"], [["a", ["b", "c"]], "d"], ["d", "c"]],
        neighbors=True,
    )
    index, unmatched = spec.flip_channel_idx([("b", "c")])
    assert unmatched == ()
    one = [0, 2, 1, 3, 6, 5, 4]
    assert index.tolist() == one + [7 + i for i in one]
    # No symmetries: every channel mirrors itself.
    assert spec.flip_channel_idx([])[0].tolist() == list(range(14))


def test_flip_channels_report_lines_without_a_mirror_image():
    spec = PromptSpec.build(["a", "b", "c"], [["a", "b"], [["b", "c"], "a"]])
    index, unmatched = spec.flip_channel_idx([("b", "c")])
    assert index.tolist() == [0, 2, 1, 3, 4]
    assert unmatched == (0, 1)  # a->c and [c, then b]->a are not among the lines


@pytest.mark.parametrize("edges", ["points", "symmetric"])
def test_flip_channels_match_training_flips(edges):
    """Mirrored maps + channel swap = what training draws for a mirrored crop."""
    lines = (
        [["b", "a"], ["c", "a"], [["a", ["b", "c"]], "d"], [[["e", "f"]], "d"]]
        if edges == "symmetric"
        else []
    )
    spec = PromptSpec.build(NODES, lines, neighbors=True)
    kpts, vis, nk, nv = _padded_slots(1, 6, occupied=0.5)
    nv = nv.nan_to_num(0.0, 0.0, 0.0)
    kw = dict(sigma=5.0, edges=spec.edges)
    maps = render_spatial_prompt_with_neighbors(kpts, vis, nk, nv, HW, **kw)
    index, unmatched = spec.flip_channel_idx(SYMMETRIES)
    assert unmatched == ()

    swap = torch.as_tensor(spec.flip_idx(SYMMETRIES))
    mirror = lambda p: torch.stack([HW[1] - 1 - p[..., 0], p[..., 1]], dim=-1)
    trained = render_spatial_prompt_with_neighbors(
        mirror(kpts)[:, swap],
        vis[:, swap],
        mirror(nk)[:, :, swap],
        nv[:, :, swap],
        HW,
        **kw,
    )
    got = maps.flip(-1)[:, torch.as_tensor(index)]
    torch.testing.assert_close(got, trained, atol=1e-5, rtol=0)
    assert not torch.allclose(maps.flip(-1), trained, atol=1e-2)


def _flip_layer(**kwargs):
    return CenteredInstanceLayer(
        backend=_RecordingBackend(),
        output_stride=2,
        flip_test=True,
        flip_idx=torch.tensor([0, 1]),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, refinement="none"),
        **kwargs,
    )


@pytest.mark.parametrize("width", [16, 13])
def test_flip_test_mirrors_and_swaps_prompts(width):
    """Any channel count is swapped; padded crops and prompts stay aligned."""
    crops = torch.randint(0, 255, (2, 3, 16, width), dtype=torch.uint8)
    prompts = torch.rand(2, 10, 16, width)
    index = torch.tensor([0, 2, 1, 3, 4, 5, 7, 6, 8, 9])
    layer = _flip_layer(prompt_flip_idx=index, max_stride=16)
    layer.predict(crops, prompts=prompts)
    plain, flipped = layer.backend.inputs
    assert plain.shape == (2, 1, 13, 16, 16)
    assert torch.equal(flipped[:, :, :3], plain[:, :, :3].flip(-1))
    assert torch.equal(flipped[:, :, 3:], plain[:, :, 3:][:, :, index].flip(-1))
    assert torch.equal(plain[:, 0, 3:, :, :width], prompts)


def test_flip_test_without_a_permutation_keeps_the_channel_order():
    layer = _flip_layer()
    layer.predict(torch.zeros(1, 3, 16, 16), prompts=torch.rand(1, 5, 16, 16))
    plain, flipped = layer.backend.inputs
    assert torch.equal(flipped, plain.flip(-1))


def test_flip_test_refuses_a_permutation_of_the_wrong_size():
    layer = _flip_layer(prompt_flip_idx=torch.arange(4))
    with pytest.raises(ValueError, match="4 entries for 5 prompt channels"):
        layer.predict(torch.zeros(1, 3, 16, 16), prompts=torch.rand(1, 5, 16, 16))


@pytest.mark.parametrize("line, warns", [(["a", "d"], False), (["a", "b"], True)])
def test_predictor_sets_the_flip_permutation(line, warns):
    """From the crop model's own skeleton; lines without a mirror image warn."""
    from loguru import logger

    from sleap_nn.inference.predictor import _attach_keypoint_crop_options

    skeleton = sio.Skeleton(nodes=NODES, symmetries=SYMMETRIES, name="s")
    cfg = OmegaConf.create(
        {
            "data_config": {
                "preprocessing": {
                    "prompt_mode": "keypoints_neighbors",
                    "prompt_nodes": ["a", "b", "c", "d"],
                    "prompt_edges": [line],
                },
                "skeletons": [
                    {"name": name, **body}
                    for name, body in yaml.safe_load(
                        SkeletonYAMLEncoder().encode([skeleton])
                    ).items()
                ],
            }
        }
    )
    td = TopDownLayer(
        centroid_layer=None, centered_instance_layer=_flip_layer(), crop_size=HW
    )
    detector = SimpleNamespace(skeletons=[sio.Skeleton(nodes=NODES)])
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        _attach_keypoint_crop_options(td, cfg, detector)
    finally:
        logger.remove(sink)
    one = [0, 2, 1, 3, 4]
    index = td.centered_instance_layer.prompt_flip_idx
    assert index.tolist() == one + [5 + i for i in one]
    assert any("mirror image" in m for m in messages) is warns
