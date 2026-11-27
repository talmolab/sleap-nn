"""Unit and numerical-parity tests for Priority 1 sleap-nn fixes.

Covers all 5 P1 commits:
1. 4-keypoint DETR export + native vis_mult rescoring & canonical keypoint propagation.
2. torch.compile power-of-2 batch bucket ladder (no monotonic padding lock).
3. Sync-free batched preproc / NMS / cropping / coord.py / StreamingPartStage.
4. Pinned H2D + bulk per-batch D2H + deduplicated to_labels + VideoProvider cold-start.
5. Distillation telemetry (train/distill_*_loss in CSV) & mask_unlabeled_nodes + canonical_node_indices.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Commit 1: 4-Keypoint Export + Native vis_mult + Canonical Kpt Propagation
# ─────────────────────────────────────────────────────────────────────────────


class _DummyDetrModel(nn.Module):
    """Minimal bbox_detr stand-in with optional 4-keypoint branch."""

    def __init__(self, num_keypoints: int = 4) -> None:
        super().__init__()
        self.detr = nn.Module()
        self.detr.num_keypoints = num_keypoints

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        out = {
            "pred_logits": torch.zeros(b, 5, 2, device=x.device),
            "pred_boxes": torch.full((b, 5, 4), 0.5, device=x.device),
        }
        if self.detr.num_keypoints:
            out["pred_keypoints"] = torch.full(
                (b, 5, self.detr.num_keypoints, 2), 0.5, device=x.device
            )
            out["pred_keypoint_logits"] = torch.zeros(
                b, 5, self.detr.num_keypoints, device=x.device
            )
        return out


def test_bbox_onnx_wrapper_4_tensor_keypoint_outputs_and_cli_cleanup():
    import sleap_nn.export.cli as export_cli
    from sleap_nn.export.wrappers.bbox import BBoxONNXWrapper

    assert not hasattr(export_cli, "_has_detr_keypoints")

    w_kpt = BBoxONNXWrapper(_DummyDetrModel(num_keypoints=4), model_type="bbox_detr")
    assert w_kpt.has_keypoints is True
    assert w_kpt.output_names == [
        "pred_logits",
        "pred_boxes",
        "pred_keypoints",
        "pred_keypoint_logits",
    ]
    out_kpt = w_kpt(torch.zeros(2, 3, 32, 32, dtype=torch.float32))
    assert list(out_kpt.keys()) == w_kpt.output_names
    assert out_kpt["pred_keypoints"].shape == (2, 5, 4, 2)
    assert out_kpt["pred_keypoint_logits"].shape == (2, 5, 4)

    w_box = BBoxONNXWrapper(_DummyDetrModel(num_keypoints=0), model_type="bbox_detr")
    assert w_box.has_keypoints is False
    assert w_box.output_names == ["pred_logits", "pred_boxes"]
    out_box = w_box(torch.zeros(2, 3, 32, 32, dtype=torch.float32))
    assert list(out_box.keys()) == ["pred_logits", "pred_boxes"]


def test_decode_set_and_decode_set_keypoints_vis_mult():
    from sleap_nn.inference.bbox import (
        BBoxDecoder,
        decode_set,
        decode_set_keypoints,
    )

    # Query 0: high p_det (sigmoid(2.0)~0.8808), low vis (sigmoid(-3.0)~0.0474)
    # Query 1: moderate p_det (sigmoid(1.0)~0.7311), high vis (sigmoid(3.0)~0.9526)
    pred_logits = torch.tensor([[[2.0, -5.0], [1.0, -5.0]]])
    pred_boxes = torch.tensor([[[0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]]])
    pred_kpts = torch.tensor(
        [
            [
                [[0.2, 0.2], [0.22, 0.22], [0.25, 0.25], [0.28, 0.28]],
                [[0.7, 0.7], [0.72, 0.72], [0.75, 0.75], [0.78, 0.78]],
            ]
        ]
    )
    pred_kpt_logits = torch.tensor([[[-3.0, -3.0, -3.0, -3.0], [3.0, 3.0, 3.0, 3.0]]])

    p0 = torch.sigmoid(torch.tensor(2.0)).item()
    p1 = torch.sigmoid(torch.tensor(1.0)).item()
    v0 = torch.sigmoid(torch.tensor(-3.0)).item()
    v1 = torch.sigmoid(torch.tensor(3.0)).item()

    # Default bbox_vis_beta=0.0: Query 0 ranks first (100% backward compatible).
    b_raw, s_raw, c_raw = decode_set(
        pred_logits,
        pred_boxes,
        (100, 100),
        score_threshold=0.0,
        max_detections=5,
        pred_keypoint_logits=pred_kpt_logits,
        bbox_vis_beta=0.0,
    )
    torch.testing.assert_close(s_raw[0, :2], torch.tensor([p0, p1]))

    # With bbox_vis_beta=1.0: Query 1 overtakes Query 0, and Query 0 falls below 0.1.
    for beta in (0.5, 1.0):
        expected_q0 = p0 * (v0**beta)
        expected_q1 = p1 * (v1**beta)
        b_vm, s_vm, _ = decode_set(
            pred_logits,
            pred_boxes,
            (100, 100),
            score_threshold=0.0,
            max_detections=5,
            pred_keypoint_logits=pred_kpt_logits,
            bbox_vis_beta=beta,
        )
        torch.testing.assert_close(
            s_vm[0, :2], torch.tensor([expected_q1, expected_q0]), atol=1e-6, rtol=1e-6
        )
        # decode_set_keypoints matches decode_set scores & preserves raw vis in point_scores
        kb, ks, kc, kp, kv = decode_set_keypoints(
            pred_logits,
            pred_boxes,
            pred_kpts,
            pred_kpt_logits,
            (100, 100),
            score_threshold=0.0,
            max_detections=5,
            visibility_threshold=0.0,
            bbox_vis_beta=beta,
        )
        torch.testing.assert_close(ks, s_vm, equal_nan=True)
        torch.testing.assert_close(kb, b_vm, equal_nan=True)
        torch.testing.assert_close(kv[0, 0], torch.full((4,), v1), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(kv[0, 1], torch.full((4,), v0), atol=1e-6, rtol=1e-6)

    # Thresholding operates on rescored score: Query 0 (~0.042 at beta=1) is dropped at thr=0.1.
    dec = BBoxDecoder(
        "bbox_detr",
        categories=["mouse"],
        score_threshold=0.1,
        max_detections=5,
        num_keypoints=4,
        bbox_vis_beta=1.0,
    )
    raw = {
        "pred_logits": pred_logits,
        "pred_boxes": pred_boxes,
        "pred_keypoints": pred_kpts,
        "pred_keypoint_logits": pred_kpt_logits,
    }
    _, s_thr, _ = dec(raw, (100, 100))
    assert torch.isfinite(s_thr[0]).sum().item() == 1
    torch.testing.assert_close(s_thr[0, 0], torch.tensor(p1 * v1), atol=1e-6, rtol=1e-6)

    # Negative beta rejected cleanly
    with pytest.raises(ValueError, match="bbox_vis_beta"):
        decode_set(pred_logits, pred_boxes, (100, 100), bbox_vis_beta=-0.5)
    with pytest.raises(ValueError, match="bbox_vis_beta"):
        BBoxDecoder("bbox_detr", categories=["mouse"], bbox_vis_beta=-1.0)


def test_canonical_bbox_keypoints_propagate_through_stage1_and_topdown():
    from sleap_nn.inference.bbox import BBoxDecoder
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.bbox import BBoxLayer, BBoxStageLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
    from sleap_nn.inference.layers.topdown import TopDownLayer
    from sleap_nn.inference.outputs import Outputs

    class _DetNet(nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return {
                "pred_logits": torch.tensor([[[3.0, -5.0]]]).expand(b, 1, 2).clone(),
                "pred_boxes": torch.tensor([[[0.5, 0.5, 0.4, 0.4]]])
                .expand(b, 1, 4)
                .clone(),
                "pred_keypoints": torch.tensor(
                    [[[[0.4, 0.4], [0.45, 0.45], [0.55, 0.45], [0.6, 0.6]]]]
                )
                .expand(b, 1, 4, 2)
                .clone(),
                "pred_keypoint_logits": torch.full((b, 1, 4), 2.0),
            }

    class _Stage2Stub:
        use_gt_peaks = False

        def predict(self, crops):
            n = crops.shape[0]
            return Outputs(
                pred_keypoints=torch.full((n, 1, 6, 2), 16.0),
                pred_peak_values=torch.full((n, 1, 6), 0.9),
            )

    decoder = BBoxDecoder(
        "bbox_detr",
        categories=["mouse"],
        score_threshold=0.1,
        max_detections=4,
        num_keypoints=4,
        visibility_threshold=0.5,
        bbox_vis_beta=1.0,
    )
    img = torch.zeros(2, 3, 64, 64, dtype=torch.float32)

    # Standalone BBoxLayer preserves both pred_keypoints and pred_bbox_keypoints.
    standalone = BBoxLayer(
        backend=TorchBackend(_DetNet(), device="cpu"),
        decoder=decoder,
        output_stride=16,
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(peak_threshold=0.1, max_instances=4),
    )
    out1 = standalone.predict(img)
    assert out1.pred_bbox_keypoints is not None
    assert out1.pred_bbox_keypoints.shape == (2, 4, 4, 2)
    assert out1.pred_bbox_keypoint_vis.shape == (2, 4, 4)
    torch.testing.assert_close(out1.pred_bbox_keypoints, out1.pred_keypoints, equal_nan=True)

    # Two-stage TopDownLayer keeps Stage-2 pose (6 nodes) in pred_keypoints AND
    # preserves Stage-1 canonical keypoints (4 nodes) in pred_bbox_keypoints!
    stage1 = BBoxStageLayer(
        backend=TorchBackend(_DetNet(), device="cpu"),
        decoder=decoder,
        output_stride=16,
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(peak_threshold=0.1, max_instances=4),
    )
    td = TopDownLayer(
        centroid_layer=stage1,
        centered_instance_layer=_Stage2Stub(),
        crop_size=(32, 32),
    )
    out2 = td.predict(img)
    assert out2.pred_keypoints.shape == (2, 4, 6, 2)  # Stage-2 body pose
    assert out2.pred_bbox_keypoints is not None
    assert out2.pred_bbox_keypoints.shape == (2, 4, 4, 2)  # Stage-1 canonical kpts
    assert out2.pred_bbox_keypoint_vis.shape == (2, 4, 4)
    # Valid slot 0 has finite canonical keypoints; padded slots 1..3 are NaN.
    assert torch.isfinite(out2.pred_bbox_keypoints[:, 0]).all()
    assert torch.isnan(out2.pred_bbox_keypoints[:, 1:]).all()
    # Outputs.slim() keeps canonical keypoints pickle-safe on CPU
    slim = out2.slim()
    assert slim.pred_bbox_keypoints is not None
    assert slim.pred_bbox_keypoints.device.type == "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Commit 2: torch.compile Power-of-2 Bucket Ladder
# ─────────────────────────────────────────────────────────────────────────────


def test_torch_backend_power_of_two_bucket_ladder_and_burst_dropback(monkeypatch):
    """A single burst frame never locks padding permanently; >cap falls back to eager."""
    import torch._dynamo

    from sleap_nn.inference.layers.backends.torch_backend import (
        COMPILE_BATCH_BUCKETS,
        TorchBackend,
    )

    class _LinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 2, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x.float())

    real_compile = torch.compile
    compiled_shapes = []

    def counting_backend(gm, example_inputs):
        compiled_shapes.append(
            next(
                tuple(t.shape)
                for t in example_inputs
                if isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[-1] in (4, 16)
            )
        )
        return gm.forward

    def fake_compile(model, mode=None, dynamic=None):
        return real_compile(model, backend=counting_backend, dynamic=dynamic)

    torch._dynamo.reset()
    monkeypatch.setattr(torch, "compile", fake_compile)
    try:
        torch.manual_seed(0)
        net = _LinearNet()
        eager = TorchBackend(model=_LinearNet(), device="cpu")
        eager.model.load_state_dict(net.state_dict())
        compiled = TorchBackend(model=net, device="cpu", use_compile=True)
        assert compiled.compile_batch_buckets == COMPILE_BATCH_BUCKETS

        # Sequence with a big crowd burst (150 -> chunked 64+64+32, _padded_batch=64)
        # followed by small batches (5 -> 8, 1 -> 1) and another burst (270 -> chunked).
        seq = [(5, 8), (150, 64), (40, 64), (5, 8), (1, 1), (270, 64), (7, 8)]
        for n, expected_padded in seq:
            x = torch.randn(n, 1, 4, 4)
            out = compiled(x)["output"]
            assert out.shape == (n, 2, 4, 4)
            assert compiled._padded_batch == expected_padded
            torch.testing.assert_close(out, eager(x)["output"])

        # Only in-ladder buckets (<= 64) were compiled: 8 (for 5, 7), 64 (chunks),
        # 32 (for 150 % 64 = 22), 1 (for 1), and 16 (for 270 % 64 = 14).
        # No oversized 128/256/270 graph was ever compiled, and small batches
        # dropped cleanly back down to 8 and 1 after bursts!
        assert compiled_shapes == [
            (8, 1, 4, 4),
            (64, 1, 4, 4),
            (32, 1, 4, 4),
            (1, 1, 4, 4),
            (16, 1, 4, 4),
        ]
        assert torch._dynamo.config.cache_size_limit >= 64
        if hasattr(torch._dynamo.config, "recompile_limit"):
            assert torch._dynamo.config.recompile_limit >= 64

        # Verify default mode compiles with dynamic=True (single symbolic graph
        # across buckets >= 2, preventing mid-clip recompiles on tail/burst batches).
        torch._dynamo.reset()
        compiled_shapes.clear()
        dyn_compiled = TorchBackend(
            model=net, device="cpu", use_compile=True, compile_mode="default"
        )
        for n in [8, 4, 9, 24, 32, 150]:
            x = torch.randn(n, 1, 16, 16)
            out = dyn_compiled(x)["output"]
            assert out.shape == (n, 2, 16, 16)
            torch.testing.assert_close(out, eager(x)["output"])
        # Buckets 32 and 64 reuse the symbolic graph without recompiling
        # (CPU conv2d has an internal batch<=15 vs >=16 dispatch split, so <=2
        # graphs across 5 distinct bucket sizes {4, 8, 16, 32, 64}).
        assert len(compiled_shapes) <= 2
        assert (32, 1, 16, 16) not in compiled_shapes
        assert (64, 1, 16, 16) not in compiled_shapes
    finally:
        torch._dynamo.reset()


# ─────────────────────────────────────────────────────────────────────────────
# Commit 3: Sync-Free Batched Preproc / NMS / Cropping / coord / PartStage
# ─────────────────────────────────────────────────────────────────────────────


def test_batched_sizematcher_and_squash_exact_parity():
    from sleap_nn.data.resizing import apply_sizematcher, apply_squash_resize
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.base import InferenceLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
    from sleap_nn.inference.outputs import Outputs

    class _NoopLayer(InferenceLayer):
        def postprocess(self, raw_out, info):
            return Outputs(preprocess_info=info)

    torch.manual_seed(0)
    imgs = torch.randint(0, 256, (6, 3, 180, 240), dtype=torch.uint8)

    for mode in ("letterbox", "squash"):
        layer = _NoopLayer(
            backend=TorchBackend(nn.Identity(), device="cpu"),
            preprocess_config=PreprocessConfig(
                max_height=128, max_width=160, resize_mode=mode
            ),
            postprocess_config=PostprocessConfig(),
            output_stride=1,
            max_stride=16,
        )
        batched, info = layer.preprocess(imgs)
        assert info.eff_scale_is_identity is False
        # Compare against per-frame reference loop
        per_frame = []
        for b in range(imgs.shape[0]):
            if mode == "letterbox":
                r, _ = apply_sizematcher(imgs[b], 128, 160, warn=False)
            else:
                r, _ = apply_squash_resize(imgs[b], 128, 160)
            per_frame.append(r)
        ref = torch.stack(per_frame, dim=0)
        torch.testing.assert_close(batched[:, 0], ref, atol=0, rtol=0)

    # Identity case sets eff_scale_is_identity=True
    id_layer = _NoopLayer(
        backend=TorchBackend(nn.Identity(), device="cpu"),
        preprocess_config=PreprocessConfig(max_height=180, max_width=240),
        postprocess_config=PostprocessConfig(),
        output_stride=1,
        max_stride=1,
    )
    _, id_info = id_layer.preprocess(imgs)
    assert id_info.eff_scale_is_identity is True


def test_vectorized_batched_nms_exact_parity_vs_per_frame():
    from torchvision.ops import batched_nms

    from sleap_nn.inference.bbox import decode_set, decode_set_keypoints

    torch.manual_seed(42)
    B, Q, C, K = 6, 40, 3, 4
    logits = torch.randn(B, Q, C + 1)
    # Create overlapping clusters of boxes so NMS actively suppresses duplicates
    centers = torch.randint(1, 5, (B, Q, 2)).float() * 0.2
    sizes = torch.empty(B, Q, 2).uniform_(0.12, 0.25)
    boxes = torch.cat([centers, sizes], dim=-1)
    kpts = torch.rand(B, Q, K, 2)
    kpt_logits = torch.randn(B, Q, K)
    img_hw = (576, 768)

    def _ref_decode_set(iou_thr):
        probs = logits[..., :-1].float().sigmoid()
        k = min(300, Q * C)
        scores, inds = probs.reshape(B, -1).topk(k, dim=1)
        classes = inds % C
        q_idx = inds // C
        bx = boxes.float().gather(1, q_idx[..., None].expand(B, k, 4))
        cx, cy, w, h = bx.unbind(-1)
        xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
        xyxy = xyxy * xyxy.new_tensor([img_hw[1], img_hw[0], img_hw[1], img_hw[0]])
        xyxy = torch.stack(
            [
                xyxy[..., 0].clamp(0, img_hw[1] - 1),
                xyxy[..., 1].clamp(0, img_hw[0] - 1),
                xyxy[..., 2].clamp(0, img_hw[1] - 1),
                xyxy[..., 3].clamp(0, img_hw[0] - 1),
            ],
            -1,
        )
        m = 20
        out_b = torch.full((B, m, 4), float("nan"))
        out_s = torch.full((B, m), float("nan"))
        out_c = torch.full((B, m), -1, dtype=torch.long)
        for i in range(B):
            keep = (scores[i] >= 0.25).nonzero().flatten()
            bxi = xyxy[i][keep]
            keep = keep[(bxi[:, 2] > bxi[:, 0]) & (bxi[:, 3] > bxi[:, 1])]
            if iou_thr is not None and keep.numel():
                nms = batched_nms(
                    xyxy[i][keep].float(),
                    scores[i][keep].float(),
                    classes[i][keep],
                    float(iou_thr),
                )
                keep = keep[nms]
            keep = keep[:m]
            keep = keep[scores[i][keep].argsort(descending=True)]
            n = keep.numel()
            out_b[i, :n] = xyxy[i][keep]
            out_s[i, :n] = scores[i][keep]
            out_c[i, :n] = classes[i][keep]
        return out_b, out_s, out_c

    for iou_thr in (None, 0.45, 0.7):
        got_b, got_s, got_c = decode_set(
            logits,
            boxes,
            img_hw,
            score_threshold=0.25,
            max_detections=20,
            iou_threshold=iou_thr,
        )
        ref_b, ref_s, ref_c = _ref_decode_set(iou_thr)
        torch.testing.assert_close(got_b, ref_b, equal_nan=True, atol=1e-5, rtol=0)
        torch.testing.assert_close(got_s, ref_s, equal_nan=True, atol=1e-6, rtol=0)
        assert torch.equal(got_c, ref_c)

    # Also verify decode_set_keypoints with NMS & empty-threshold case
    kb, ks, kc, kp, kv = decode_set_keypoints(
        logits,
        boxes,
        kpts,
        kpt_logits,
        img_hw,
        score_threshold=0.9999,
        max_detections=10,
        iou_threshold=0.5,
    )
    assert torch.isnan(ks).all() and (kc == -1).all()


def test_undo_eff_scale_identity_flag_and_fallback():
    from sleap_nn.inference.ops.coord import undo_eff_scale

    coords = torch.tensor([[[10.0, 20.0]], [[30.0, 40.0]]])
    ones = torch.ones(2)
    scales = torch.tensor([0.5, 2.0])

    # Explicit True returns exact same tensor without touching eff_scale
    assert undo_eff_scale(coords, scales, eff_scale_is_identity=True) is coords
    # Explicit False divides cleanly
    out = undo_eff_scale(coords, scales, eff_scale_is_identity=False)
    torch.testing.assert_close(
        out, torch.tensor([[[20.0, 40.0]], [[15.0, 20.0]]])
    )
    # Fallback None on CPU preserves identity return
    assert undo_eff_scale(coords, ones) is coords


def test_crop_windows_vectorized_numerical_parity():
    import torch.nn.functional as F

    from sleap_nn.data.instance_cropping import (
        _frame_coverage,
        bbox_crop_windows,
        crop_hw,
        crop_windows,
        points_from_crop,
        points_to_crop,
    )

    def _ref_crop_windows(images, windows, sample_inds, crop_size):
        n, c = windows.shape[0], images.shape[1]
        h, w = images.shape[-2:]
        ch, cw = crop_hw(crop_size)
        out = torch.zeros(n, c, ch, cw, device=images.device)
        ix = torch.arange(cw, device=images.device, dtype=torch.float32) + 0.5
        iy = torch.arange(ch, device=images.device, dtype=torch.float32) + 0.5
        xs = windows[:, 0:1] + ix[None, :] * ((windows[:, 2:3] - windows[:, 0:1]) / cw)
        ys = windows[:, 1:2] + iy[None, :] * ((windows[:, 3:4] - windows[:, 1:2]) / ch)
        grid = torch.stack(
            [
                (2 * xs / w - 1)[:, None, :].expand(n, ch, cw),
                (2 * ys / h - 1)[:, :, None].expand(n, ch, cw),
            ],
            dim=-1,
        )
        frames = images.float()
        for b in torch.unique(sample_inds).tolist():
            rows = (sample_inds == b).nonzero(as_tuple=False).flatten()
            g = grid[rows].reshape(1, -1, cw, 2)
            sampled = F.grid_sample(
                frames[b : b + 1],
                g,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            out[rows] = sampled.reshape(c, len(rows), ch, cw).transpose(0, 1)
        cov_x = _frame_coverage(windows[:, 0], windows[:, 2], cw, w)
        cov_y = _frame_coverage(windows[:, 1], windows[:, 3], ch, h)
        return out * (cov_y[:, None, :, None] * cov_x[:, None, None, :])

    torch.manual_seed(0)
    for B in (1, 3, 8):
        imgs = torch.randint(0, 256, (B, 3, 128, 160), dtype=torch.uint8)
        raw_boxes = torch.tensor(
            [[-15.0, -10.0, 50.0, 60.0], [110.0, 90.0, 180.0, 145.0], [30.0, 20.0, 90.0, 80.0]]
            * B
        )
        wins, scales, _ = bbox_crop_windows(raw_boxes, (48, 64), aspect="square", padding=0.2)
        sinds = torch.arange(B).repeat_interleave(3)
        got = crop_windows(imgs, wins, sinds, (48, 64))
        ref = _ref_crop_windows(imgs, wins, sinds, (48, 64))
        assert got.is_contiguous()
        assert (got - ref).abs().max().item() < 1e-3
        # UDP coordinate round-trip remains exact
        pts = torch.rand(len(wins), 5, 2) * 100.0
        rt = points_from_crop(points_to_crop(pts, wins, scales), wins, scales)
        torch.testing.assert_close(rt, pts, atol=1e-4, rtol=0)


def test_crop_windows_mps_4d_fallback_parity_and_no_5d_grid_sample(monkeypatch):
    """MPS guard dispatches b_frames > 1 to 4D F.grid_sample with < 1e-4 parity."""
    import torch.nn.functional as F

    import sleap_nn.data.instance_cropping as ic

    assert ic._uses_4d_grid_sample(torch.device("mps")) is True
    assert ic._uses_4d_grid_sample(torch.device("cpu")) is False
    assert ic._uses_4d_grid_sample(torch.device("cuda", 0)) is False

    torch.manual_seed(17)
    imgs = torch.randint(0, 256, (4, 3, 64, 80), dtype=torch.uint8)
    boxes = torch.tensor(
        [
            [-4.0, 2.0, 28.0, 36.0],
            [12.0, 10.0, 50.0, 48.0],
            [40.0, 25.0, 86.0, 70.0],
            [5.0, 5.0, 35.0, 40.0],
            [20.0, 15.0, 60.0, 55.0],
        ],
        dtype=torch.float32,
    )
    wins, _, _ = ic.bbox_crop_windows(boxes, (32, 32), aspect="square", padding=0.1)
    sinds = torch.tensor([0, 0, 2, 3, 3], dtype=torch.long)

    ref_5d = ic.crop_windows(imgs, wins, sinds, (32, 32))

    seen_ndims = []
    real_grid_sample = F.grid_sample

    def _guarded_grid_sample(inp, *args, **kwargs):
        seen_ndims.append(inp.ndim)
        assert inp.ndim == 4, "MPS fallback must never invoke 5D grid_sampler_3d"
        return real_grid_sample(inp, *args, **kwargs)

    monkeypatch.setattr(ic, "_uses_4d_grid_sample", lambda _d: True)
    monkeypatch.setattr(F, "grid_sample", _guarded_grid_sample)
    out_4d = ic.crop_windows(imgs, wins, sinds, (32, 32))

    assert seen_ndims and all(d == 4 for d in seen_ndims)
    assert out_4d.shape == ref_5d.shape
    max_diff = float((out_4d - ref_5d).abs().max())
    assert max_diff < 1e-4, f"MPS 4D fallback drift {max_diff} >= 1e-4"


def test_streaming_part_stage_tensor_parity_and_session_floor():
    import numpy as np

    from sleap_nn.inference.keypoint_crops import KeypointCropRule, StreamingPartStage
    from sleap_nn.inference.outputs import Outputs

    rule = KeypointCropRule(
        center=["tail_base", "spine"],
        reference=["ear_l", "ear_r"],
        reference_fallback=["nose"],
        scale=2.0,
        fallback="extent",
        fallback_scale=1.2,
        min_half_side=12.0,
        session_floor=1.0,
        session_min_boxes=3,
    )
    names = ["nose", "ear_l", "ear_r", "spine", "tail_base"]
    resolved = rule.resolve(names)

    # Batch covering all rule paths: normal ref, fallback ref, center fallback,
    # extent fallback, all-NaN empty slot, and curled short ref (floored by session_floor).
    kpts = torch.tensor(
        [
            [
                [[50, 50], [45, 55], [55, 55], [50, 75], [50, 100]],  # normal
                [[50, 50], [float("nan"), float("nan")], [55, 55], [50, 75], [50, 100]],  # ref_fallback
                [[50, 50], [45, 55], [55, 55], [50, 75], [float("nan"), float("nan")]],  # center[1]=spine
                [[float("nan")] * 2] * 5,  # empty slot
            ],
            [
                [[50, 50], [float("nan")] * 2, [float("nan")] * 2, [float("nan")] * 2, [60, 60]],  # fallback extent
                [[50, 50], [50, 51], [50, 51], [50, 52], [50, 52]],  # curled mouse -> floored!
                [[10, 10], [10, 10], [10, 10], [10, 10], [10, 10]],  # d==0 -> extent fallback
                [[float("nan")] * 2] * 5,
            ],
        ],
        dtype=torch.float32,
    )
    inst_scores = torch.tensor(
        [[0.9, 0.8, float("nan"), float("nan")], [0.7, 0.6, 0.5, float("nan")]]
    )

    # Compare boxes_tensor (floor=0) directly against scalar rule.box
    center, raw_half, valid = rule.boxes_tensor(kpts, resolved)
    for b in range(kpts.shape[0]):
        for i in range(kpts.shape[1]):
            ref_box, _ = rule.box(kpts[b, i].numpy(), resolved, 0.0)
            if ref_box is None:
                assert not bool(valid[b, i])
            else:
                assert bool(valid[b, i])
                h = float(raw_half[b, i])
                cx, cy = float(center[b, i, 0]), float(center[b, i, 1])
                got_box = np.array([cx - h, cy - h, cx + h, cy + h], dtype=np.float32)
                np.testing.assert_allclose(got_box, ref_box, atol=1e-4)

    # Verify StreamingPartStage passes exact session-floored boxes & supports undo_last
    seen_boxes = []
    seen_scores = []

    class _FakePartLayer:
        def predict(self, images, frame_boxes=None, frame_box_scores=None):
            seen_boxes.append(frame_boxes.clone())
            seen_scores.append(frame_box_scores.clone())
            b, k = frame_boxes.shape[:2]
            return Outputs(
                pred_keypoints=torch.zeros(b, k, 2, 2, device=frame_boxes.device),
                pred_peak_values=torch.ones(b, k, 2, device=frame_boxes.device),
            )

    stage = StreamingPartStage(_FakePartLayer(), rule, names, n_part_nodes=2)
    out_in = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.ones_like(kpts[..., 0]),
        instance_scores=inst_scores,
    )
    merged = stage(torch.zeros(2, 3, 128, 128), out_in, video_indices=torch.tensor([0, 0]))
    assert merged.pred_keypoints.shape == (2, 4, 7, 2)
    # Curled mouse at (1, 1) had raw half clamped to min_half_side=12, then floored by session median!
    assert 0 in stage.last_floors and stage.last_floors[0] > 12.0
    curled_box = seen_boxes[0][1, 1]
    assert float((curled_box[2] - curled_box[0]) / 2) == pytest.approx(
        stage.last_floors[0], abs=1e-3
    )
    # NaN instance score on valid box (0, 2) defaults to 1.0
    assert float(seen_scores[0][0, 2]) == pytest.approx(1.0)
    assert torch.isnan(seen_scores[0][0, 3])
    # undo_last cleanly restores floor state
    stage.undo_last()
    assert len(stage.every) == 0 and stage.last_floors == {}


# ─────────────────────────────────────────────────────────────────────────────
# Commit 4: Pinned H2D + Bulk D2H + Deduplicated to_labels + VideoProvider Fix
# ─────────────────────────────────────────────────────────────────────────────


def test_outputs_to_labels_bulk_extract_and_no_duplicate_d2h(monkeypatch):
    """to_labels converts each tensor ONCE per batch (not per frame or twice in _link)."""
    import sleap_io as sio

    from sleap_nn.inference.outputs import Outputs

    B, I, N = 4, 3, 2
    kpts = torch.full((B, I, N, 2), float("nan"))
    vals = torch.full((B, I, N), float("nan"))
    boxes = torch.full((B, I, 4), float("nan"))
    bscores = torch.full((B, I), float("nan"))
    bcls = torch.full((B, I), -1, dtype=torch.long)

    # Frame 0: slots 0 and 2 active (slot 1 is NaN gap to test slot-aligned linking!)
    kpts[0, 0] = torch.tensor([[10.0, 20.0], [15.0, 25.0]])
    vals[0, 0] = torch.tensor([0.9, 0.8])
    boxes[0, 0] = torch.tensor([5.0, 15.0, 20.0, 30.0])
    bscores[0, 0] = 0.95
    bcls[0, 0] = 0

    kpts[0, 2] = torch.tensor([[50.0, 60.0], [55.0, 65.0]])
    vals[0, 2] = torch.tensor([0.7, 0.6])
    boxes[0, 2] = torch.tensor([45.0, 55.0, 60.0, 70.0])
    bscores[0, 2] = 0.85
    bcls[0, 2] = 0

    # Frame 2: only slot 1 active
    kpts[2, 1] = torch.tensor([[30.0, 40.0], [35.0, 45.0]])
    vals[2, 1] = torch.tensor([0.95, 0.92])
    boxes[2, 1] = torch.tensor([25.0, 35.0, 40.0, 50.0])
    bscores[2, 1] = 0.88
    bcls[2, 1] = 0

    out = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=vals,
        instance_scores=bscores,
        pred_bboxes=boxes,
        pred_bbox_scores=bscores,
        pred_bbox_classes=bcls,
        frame_indices=torch.arange(B, dtype=torch.int64),
        video_indices=torch.zeros(B, dtype=torch.int64),
    )

    # Spy on Tensor.cpu calls during to_labels: must be <= 1 per populated tensor
    # (NOT B=4 per-frame calls and NOT duplicate calls inside _link_bboxes_to_instances!).
    cpu_calls = []
    orig_cpu = torch.Tensor.cpu

    def counting_cpu(self, *args, **kwargs):
        cpu_calls.append(tuple(self.shape))
        return orig_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counting_cpu)
    sk = sio.Skeleton(["A", "B"])
    labels = out.to_labels(skeleton=sk, keep_empty_frames=True)

    # Every .cpu() call must be on a full batch tensor (leading dim B=4), never per-frame!
    assert len(cpu_calls) > 0
    assert all(shape[0] == B for shape in cpu_calls), cpu_calls
    # Slot-aligned box<->instance linking works across NaN gaps
    assert len(labels.labeled_frames) == B
    lf0 = labels.labeled_frames[0]
    assert len(lf0.instances) == 2 and len(lf0.bboxes) == 2
    assert lf0.bboxes[0].instance is lf0.instances[0]
    assert lf0.bboxes[1].instance is lf0.instances[1]
    assert lf0.bboxes[0].score == pytest.approx(0.95)
    assert lf0.bboxes[1].score == pytest.approx(0.85)
    assert len(labels.labeled_frames[1].instances) == 0
    lf2 = labels.labeled_frames[2]
    assert len(lf2.instances) == 1 and lf2.bboxes[0].instance is lf2.instances[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pinned_h2d_and_bulk_d2h_on_cuda():
    import numpy as np

    from sleap_nn.inference.outputs import Outputs
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.preprocess_info import PreprocInfo
    from sleap_nn.inference.providers import NumpyProvider

    class _CudaDummyLayer:
        def predict(self, images):
            b = images.shape[0]
            dev = images.device
            scores = torch.full((b, 2), 0.9, device=dev)
            return Outputs(
                pred_keypoints=torch.ones(b, 2, 4, 2, device=dev),
                pred_peak_values=torch.full((b, 2, 4), 0.8, device=dev),
                instance_scores=scores,
                pred_bboxes=torch.tensor(
                    [[[1.0, 2.0, 10.0, 20.0], [5.0, 6.0, 15.0, 25.0]]], device=dev
                )
                .expand(b, 2, 4)
                .clone(),
                pred_bbox_scores=scores,
                pred_bbox_classes=torch.zeros(b, 2, dtype=torch.long, device=dev),
                pred_bbox_keypoints=torch.full((b, 2, 4, 2), 3.0, device=dev),
                pred_bbox_keypoint_vis=torch.full((b, 2, 4), 0.7, device=dev),
                preprocess_info=PreprocInfo(
                    original_size=(32, 32),
                    processed_size=(32, 32),
                    eff_scale=torch.ones(b, device=dev),
                    eff_scale_is_identity=True,
                ),
            )

    pred = Predictor(
        layer=_CudaDummyLayer(), batch_size=4, device="cuda", upload_batches=True
    )
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, size=(10, 32, 32, 3), dtype=np.uint8)
    outs = pred.predict(NumpyProvider(images=imgs, batch_size=4), make_labels=False)

    # Pinned upload ring was populated and buffers are pinned
    assert len(pred._pinned_upload_ring) == 2
    assert any(slot[0] is not None and slot[0].is_pinned() for slot in pred._pinned_upload_ring)
    # Bulk D2H moved every field cleanly to CPU (including PreprocInfo and canonical kpts)
    assert pred._pinned_d2h_buf is not None and pred._pinned_d2h_buf.is_pinned()
    for o in outs:
        assert o.pred_keypoints.device.type == "cpu"
        assert o.pred_bboxes.device.type == "cpu"
        assert o.pred_bbox_keypoints.device.type == "cpu"
        assert o.preprocess_info.eff_scale.device.type == "cpu"
        assert not o.pred_keypoints.is_pinned()  # cloned out to standard CPU tensor


def test_video_provider_avoids_double_open_cold_start():
    from pathlib import Path

    import sleap_io as sio

    from sleap_nn.inference.providers import VideoProvider

    video_path = Path("tests/assets/datasets/small_robot.mp4")
    if not video_path.exists():
        pytest.skip("small_robot.mp4 not present")

    vid = sio.load_video(str(video_path))
    orig_backend = vid.backend
    assert orig_backend is not None

    provider = VideoProvider(video=vid, batch_size=4, frames=list(range(8)), prefetch=True)
    # _thread_local_video must NOT close/reopen vid.backend!
    clone = provider._thread_local_video()
    assert vid.backend is orig_backend
    assert clone.backend is None
    # Reading batches via prefetch matches sync and leaves vid.backend intact.
    batches = list(provider)
    assert sum(b.images.shape[0] for b in batches) == 8
    assert vid.backend is orig_backend


# ─────────────────────────────────────────────────────────────────────────────
# Commit 5: Distillation Telemetry (training_log.csv) & canonical_node_indices
# ─────────────────────────────────────────────────────────────────────────────


def test_distillation_mask_unlabeled_nodes_and_canonical_node_indices(
    minimal_instance_centered_instance_ckpt,
):
    from omegaconf import OmegaConf

    from sleap_nn.config.trainer_config import DistillationConfig
    from sleap_nn.training.distillation import attach_distillation
    from sleap_nn.training.lightning_modules import LightningModel

    # Config defaults & validation
    assert DistillationConfig(teacher="t").mask_unlabeled_nodes is True
    assert DistillationConfig(teacher="t").canonical_node_indices is None
    assert DistillationConfig(
        teacher="t", canonical_node_indices=[0, 2]
    ).canonical_node_indices == [0, 2]
    for bad in ([-1], [True], "0"):
        with pytest.raises(ValueError, match="canonical_node_indices"):
            DistillationConfig(teacher="t", canonical_node_indices=bad)

    ckpt = minimal_instance_centered_instance_ckpt
    cfg = OmegaConf.load(ckpt / "training_config.yaml")
    # Teacher has ["A", "B"]; student has ["B", "C", "A"] -> shared student_idx=[0, 2], teacher_idx=[1, 0]
    cfg.model_config.head_configs.centered_instance.confmaps.part_names = ["B", "C", "A"]
    cfg.model_config.backbone_config.unet.filters = 8
    torch.manual_seed(0)
    student = LightningModel.get_lightning_model_from_config(cfg)

    x = torch.rand(2, 1, 96, 96)
    out, bb = student.model(x, return_backbone_outputs=True)

    # Sample 0 has only node 0 ("B") labeled; node 2 ("A") unlabeled.
    # Sample 1 has only node 2 ("A") labeled; node 0 ("B") unlabeled.
    w = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])

    d_masked = attach_distillation(
        student, {"teacher": str(ckpt), "alpha": 0.0, "mask_unlabeled_nodes": True}
    )
    t = d_masked.teacher(x)["CenteredInstanceConfmapsHead"][:, [1, 0]]
    s = out["CenteredInstanceConfmapsHead"][:, [0, 2]]
    per = ((s - t) ** 2).mean(dim=(2, 3))  # (2, 2): [:, 0]=node "B"(idx 0), [:, 1]=node "A"(idx 2)

    # Default mask_unlabeled_nodes=True, canonical_node_indices=None: only labeled (0,0) and (1,1) count
    loss_masked = d_masked.loss_terms(x, out, bb, {}, w)["heatmap"]
    torch.testing.assert_close(loss_masked, (per[0, 0] + per[1, 1]) / 2.0)

    # With canonical_node_indices=[2]: node "A" (student idx 2, shared pos 1) is ALWAYS distilled
    # (weight=1 on both samples), while non-canonical node "B" (student idx 0) stays masked on sample 1!
    d_canon = attach_distillation(
        student,
        {
            "teacher": str(ckpt),
            "alpha": 0.0,
            "mask_unlabeled_nodes": True,
            "canonical_node_indices": [2],
        },
    )
    loss_canon = d_canon.loss_terms(x, out, bb, {}, w)["heatmap"]
    torch.testing.assert_close(
        loss_canon, (per[0, 0] + per[0, 1] + per[1, 1]) / 3.0
    )


def test_distillation_logs_telemetry_columns_to_training_log_csv(
    config, tmp_path, minimal_instance_centered_instance_ckpt
):
    import csv

    from omegaconf import OmegaConf

    from sleap_nn.training.model_trainer import ModelTrainer

    ckpt = minimal_instance_centered_instance_ckpt
    t_cfg = OmegaConf.load(ckpt / "training_config.yaml")
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_size = 96
    cfg.model_config.head_configs.centered_instance = OmegaConf.create(
        OmegaConf.to_container(t_cfg.model_config.head_configs.centered_instance)
    )
    cfg.model_config.head_configs.single_instance = None
    cfg.model_config.backbone_config.unet.filters = 8
    cfg.model_config.backbone_config.unet.max_stride = 8
    cfg.model_config.backbone_config.unet.output_stride = 2
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.min_train_steps_per_epoch = 2
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "kd_csv"
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.distillation = {
        "teacher": str(ckpt),
        "alpha": 0.5,
        "mask_unlabeled_nodes": True,
    }

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    csv_path = tmp_path / "kd_csv" / "training_log.csv"
    assert csv_path.exists()
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1
    row = rows[0]
    for col in (
        "train/distill_sup_loss",
        "train/distill_heatmap_loss",
        "train/distill_feat_loss",
        "train/distill_weight",
    ):
        assert col in row, f"Missing {col} in training_log.csv headers {list(row)}"
        val = float(row[col])
        assert val == val and val >= 0.0, f"Invalid value for {col}: {row[col]}"




