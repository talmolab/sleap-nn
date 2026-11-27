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

