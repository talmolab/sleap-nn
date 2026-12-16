"""Tests for ProbPose inference wiring: per-point visibility packaging,
optional occlusion dropping, calibrated point score modes, E[OKS] & per-point
metadata serialization in PredictedInstance, TopDown scatter, Pose-NMS masking,
and CLI option parsing.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import sleap_io as sio
import torch
from click.testing import CliRunner

from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.ops.filters import apply_pose_oks_nms_to_outputs
from sleap_nn.inference.outputs import Outputs


class _MockRefinedProbPoseBackend:
    outputs_refined_peaks = True
    does_baked_postproc = True
    device = "cpu"
    dtype = torch.float32
    runtime = "mock"
    input_channels = 3

    def to(self, device=None, dtype=None):
        return self

    def warmup(self, input_shape):
        pass

    def __call__(self, x):
        B = x.shape[0]
        peaks = torch.tensor(
            [[[32.0, 10.0], [42.0, 20.0], [22.0, 20.0], [32.0, 50.0]]],
            dtype=torch.float32,
        ).expand(B, -1, -1)
        vals = torch.tensor([[0.90, 0.80, 0.70, 0.95]], dtype=torch.float32).expand(
            B, -1
        )
        # Node 0 (nose): in_crop=0.95, visible=0.92 (visible v=2)
        # Node 1 (left_ear): in_crop=0.90, visible=0.20 (occluded v=1)
        # Node 2 (right_ear): in_crop=0.95, visible=0.85 (visible v=2)
        # Node 3 (tail_base): in_crop=0.10, visible=0.10, oob=0.85 (OOB/absent)
        pp = torch.tensor(
            [
                [
                    [0.95, 0.92, 0.02],
                    [0.90, 0.20, 0.05],
                    [0.95, 0.85, 0.02],
                    [0.10, 0.10, 0.85],
                ]
            ],
            dtype=torch.float32,
        ).expand(B, -1, -1)
        eoks = torch.tensor([[0.8425]], dtype=torch.float32).expand(B, -1)
        return {
            "peaks_px": peaks,
            "peak_vals": vals,
            "probpose": pp,
            "probpose_eoks": eoks,
        }


def test_probpose_visibility_and_drop_occluded():
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)

    # 1. Keep v=1 occluded xy with visible=False, drop absent/OOB (in_crop < 0.5) to NaN
    layer = CenteredInstanceLayer(
        backend=_MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_threshold=0.5,
            probpose_vis_threshold=0.5,
            probpose_drop_occluded=False,
        ),
    )
    out = layer.predict(x)
    inst = out.to_instances(skel, batch_index=0)[0]
    xy = inst.points["xy"]
    vis = inst.points["visible"]
    scores = inst.points["score"]

    assert np.isfinite(xy[0]).all() and bool(vis[0]) is True
    assert np.isfinite(xy[1]).all() and bool(vis[1]) is False
    assert np.isfinite(xy[2]).all() and bool(vis[2]) is True
    assert np.isnan(xy[3]).all() and bool(vis[3]) is False
    # Default score_mode="peak" keeps raw heatmap peak sharpness
    assert np.isclose(scores[0], 0.90, atol=1e-5)
    assert np.isclose(scores[1], 0.80, atol=1e-5)
    assert np.isnan(scores[3])
    # Default save_metadata="none" leaves metadata empty
    assert dict(inst.metadata) == {}

    # 2. drop_occluded=True drops left_ear (p_vis=0.20) to NaN even if vis_threshold is omitted (defaults 0.5)
    layer_drop = CenteredInstanceLayer(
        backend=_MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_threshold=0.5,
            probpose_drop_occluded=True,
        ),
    )
    inst_drop = layer_drop.predict(x).to_instances(skel, batch_index=0)[0]
    assert np.isnan(inst_drop.points["xy"][1]).all()
    assert bool(inst_drop.points["visible"][1]) is False


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("peak", [0.90, 0.80, 0.70]),
        ("in_crop", [0.95, 0.90, 0.95]),
        ("visible", [0.92, 0.20, 0.85]),
        ("peak_x_in_crop", [0.90 * 0.95, 0.80 * 0.90, 0.70 * 0.95]),
    ],
)
def test_probpose_score_modes(mode, expected):
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    layer = CenteredInstanceLayer(
        backend=_MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_threshold=0.5,
            probpose_vis_threshold=0.5,
            probpose_score_mode=mode,
        ),
    )
    out = layer.predict(x)
    inst = out.to_instances(skel, batch_index=0)[0]
    scores = inst.points["score"]
    assert np.allclose(scores[:3], expected, atol=1e-5)
    assert np.isnan(scores[3])


def test_probpose_metadata_roundtrip_slp(tmp_path):
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    vid = sio.Video.from_filename([str(tmp_path / "dummy.png")])

    # Mode "eoks": only scalar probpose_eoks
    layer_eoks = CenteredInstanceLayer(
        backend=_MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_threshold=0.5,
            probpose_vis_threshold=0.5,
            probpose_save_metadata="eoks",
        ),
    )
    out_eoks = layer_eoks.predict(x)
    lb_eoks = out_eoks.to_labels(skel, videos=[vid])
    meta_eoks = dict(lb_eoks[0].instances[0].metadata)
    assert set(meta_eoks.keys()) == {"probpose_eoks"}
    assert np.isclose(meta_eoks["probpose_eoks"], 0.8425, atol=1e-4)

    # Mode "all": eoks + per-point JSON arrays, round-tripped through .slp on disk!
    layer_all = CenteredInstanceLayer(
        backend=_MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_threshold=0.5,
            probpose_vis_threshold=0.5,
            probpose_save_metadata="all",
        ),
    )
    out_all = layer_all.predict(x)
    lb_all = out_all.to_labels(skel, videos=[vid])
    slp_p = tmp_path / "probpose_meta.slp"
    lb_all.save(str(slp_p))
    loaded = sio.load_slp(str(slp_p), open_videos=False)
    inst = loaded[0].instances[0]
    assert inst.points["visible"].tolist() == [True, False, True, False]
    assert np.isclose(inst.metadata["probpose_eoks"], 0.8425, atol=1e-4)
    assert json.loads(inst.metadata["probpose_in_crop"]) == [0.95, 0.9, 0.95, 0.1]
    assert json.loads(inst.metadata["probpose_visible"]) == [0.92, 0.2, 0.85, 0.1]
    assert json.loads(inst.metadata["probpose_oob"]) == [0.02, 0.05, 0.02, 0.85]


def test_pose_nms_masks_pred_point_visible():
    # Two identical overlapping instances -> Pose-NMS drops the lower-scoring slot
    kpts = torch.tensor(
        [
            [
                [[10.0, 10.0], [20.0, 10.0], [15.0, 30.0]],
                [[10.2, 10.1], [20.1, 10.0], [15.0, 30.1]],
            ]
        ],
        dtype=torch.float32,
    )
    vals = torch.tensor([[[0.9, 0.9, 0.9], [0.5, 0.5, 0.5]]], dtype=torch.float32)
    vis = torch.tensor([[[True, False, True], [True, True, True]]], dtype=torch.bool)
    out = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=vals,
        pred_point_visible=vis,
        instance_scores=torch.tensor([[0.95, 0.50]]),
    )
    cfg = PostprocessConfig(pose_nms_oks_threshold=0.5)
    filtered = apply_pose_oks_nms_to_outputs(out, cfg)
    assert filtered.pred_point_visible[0, 0].tolist() == [True, False, True]
    assert filtered.pred_point_visible[0, 1].tolist() == [False, False, False]


def test_cli_exposes_probpose_inference_options():
    from sleap_nn.cli import cli

    opt_strings = {
        opt for p in cli.commands["predict"].params for opt in getattr(p, "opts", ())
    }
    for flag in (
        "--probpose-vis-threshold",
        "--probpose_vis_threshold",
        "--probpose-drop-occluded",
        "--probpose_drop_occluded",
        "--probpose-score-mode",
        "--probpose_score_mode",
        "--probpose-save-metadata",
        "--probpose_save_metadata",
    ):
        assert flag in opt_strings, f"Missing CLI flag {flag} on `sleap-nn predict`"


# ─────────────────────────────────────────────────────────────────────────
# ProbPose heads with fewer than 3 channels
# ─────────────────────────────────────────────────────────────────────────


class _MockProbPoseBackendNCh(_MockRefinedProbPoseBackend):
    """The mock above, keeping only the first ``n_ch`` ProbPose channels."""

    def __init__(self, n_ch: int):
        self.n_ch = n_ch

    def __call__(self, x):
        out = super().__call__(x)
        out["probpose"] = out["probpose"][..., : self.n_ch]
        return out


def _layer(backend, **post_kwargs):
    return CenteredInstanceLayer(
        backend=backend,
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, **post_kwargs),
    )


def test_probpose_two_channel_head_visibility_scores_and_metadata():
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    layer = _layer(
        _MockProbPoseBackendNCh(2),
        probpose_threshold=0.5,
        probpose_vis_threshold=0.5,
        probpose_score_mode="visible",
        probpose_save_metadata="all",
    )
    out = layer.predict(x)
    assert out.pred_probpose.shape[-1] == 2
    inst = out.to_instances(skel, batch_index=0)[0]
    assert inst.points["visible"].tolist() == [True, False, True, False]
    assert np.allclose(inst.points["score"][:3], [0.92, 0.20, 0.85], atol=1e-5)
    meta = dict(inst.metadata)
    # The channels the head has are saved; the missing oob channel is not.
    assert json.loads(meta["probpose_in_crop"]) == [0.95, 0.9, 0.95, 0.1]
    assert json.loads(meta["probpose_visible"]) == [0.92, 0.2, 0.85, 0.1]
    assert "probpose_oob" not in meta
    assert np.isclose(meta["probpose_eoks"], 0.8425, atol=1e-4)


def test_probpose_single_channel_head_skips_visibility():
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    layer = _layer(
        _MockProbPoseBackendNCh(1),
        probpose_threshold=0.5,
        probpose_drop_occluded=True,
        probpose_score_mode="visible",
    )
    out = layer.predict(x)
    # No p_visible channel: no visibility mask, nothing dropped as occluded,
    # and the "visible" score mode keeps the peak values.
    assert out.pred_point_visible is None
    inst = out.to_instances(skel, batch_index=0)[0]
    assert np.isfinite(inst.points["xy"][:3]).all()
    assert np.allclose(inst.points["score"][:3], [0.90, 0.80, 0.70], atol=1e-5)
    assert np.isnan(inst.points["xy"][3]).all()


def test_outputs_skip_mismatched_point_visible_and_probpose():
    skel = sio.Skeleton(nodes=["a", "b", "c"])
    out = Outputs(
        pred_keypoints=torch.tensor([[[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]]),
        pred_peak_values=torch.ones(1, 1, 3),
        # Two nodes, while the keypoints have three.
        pred_point_visible=torch.tensor([[[True, False]]]),
        pred_probpose=torch.full((1, 1, 2, 3), 0.5),
        probpose_metadata_mode="all",
    )
    inst = out.to_instances(skel, batch_index=0)[0]
    assert inst.points["visible"].tolist() == [True, True, True]
    assert "probpose_in_crop" not in dict(inst.metadata)
    lf_inst = out.to_labels(skel)[0].instances[0]
    assert lf_inst.points["visible"].tolist() == [True, True, True]


# ─────────────────────────────────────────────────────────────────────────
# TopDownLayer scatter of the per-crop ProbPose fields
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n_ch", [2, 3])
def test_topdown_scatters_probpose_fields(n_ch):
    from sleap_nn.inference.layers.topdown import TopDownLayer

    layer = _layer(
        _MockProbPoseBackendNCh(n_ch),
        probpose_threshold=0.5,
        probpose_vis_threshold=0.5,
        probpose_save_metadata="all",
    )
    td = TopDownLayer(
        centroid_layer=None, centered_instance_layer=layer, crop_size=(64, 64)
    )
    image = torch.zeros((2, 3, 128, 128), dtype=torch.uint8)
    nan = float("nan")
    centroids = torch.tensor(
        [[[40.0, 40.0], [nan, nan], [80.0, 80.0]], [[nan, nan], [nan, nan], [nan, nan]]]
    )
    vals = torch.tensor([[0.9, nan, 0.8], [nan, nan, nan]])
    valid = ~torch.isnan(centroids).any(dim=-1)
    out = td._run_stage_2(image, centroids, vals, valid)

    assert out.pred_probpose.shape == (2, 3, 4, n_ch)
    assert out.pred_point_visible.shape == (2, 3, 4)
    assert out.pred_probpose_eoks.shape == (2, 3, 1)
    assert out.probpose_metadata_mode == "all"
    for b, i in ((0, 0), (0, 2)):
        assert np.allclose(
            out.pred_probpose[b, i, 0].numpy(), [0.95, 0.92, 0.02][:n_ch]
        )
        assert out.pred_point_visible[b, i].tolist() == [True, False, True, False]
    for b, i in ((0, 1), (1, 0), (1, 1), (1, 2)):
        assert torch.isnan(out.pred_probpose[b, i]).all()
        assert not out.pred_point_visible[b, i].any()
        assert torch.isnan(out.pred_probpose_eoks[b, i]).all()

    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    insts = out.to_instances(skel, batch_index=0)
    assert len(insts) == 2
    assert insts[0].points["visible"].tolist() == [True, False, True, False]
    assert out.to_instances(skel, batch_index=1) == []

    # A batch with no detection at all: no crop runs, nothing to package.
    none_valid = torch.zeros_like(valid)
    empty = td._run_stage_2(image, centroids * nan, vals * nan, none_valid)
    assert empty.pred_probpose is None and empty.pred_point_visible is None
    assert empty.to_instances(skel, batch_index=0) == []
    assert all(len(lf.instances) == 0 for lf in empty.to_labels(skel))


# ─────────────────────────────────────────────────────────────────────────
# Streaming part stage on a ProbPose pose model
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("part_has_probpose", [False, True])
def test_streaming_part_stage_extends_probpose_fields(part_has_probpose):
    from sleap_nn.inference.keypoint_crops import KeypointCropRule, StreamingPartStage

    n_part = 2

    class _Part:  # stands in for the part model's layer
        def predict(self, images, frame_boxes, frame_box_scores):
            B, k = frame_boxes.shape[:2]
            extra = {}
            if part_has_probpose:
                extra["pred_probpose"] = torch.full((B, k, n_part, 3), 0.25)
                extra["pred_point_visible"] = torch.tensor([True, False]).expand(
                    B, k, n_part
                )
            # Boxes that are NaN (no crop) give NaN part points.
            no_box = torch.isnan(frame_boxes).any(dim=-1)[..., None, None]
            pk = torch.full((B, k, n_part, 2), 5.0).masked_fill(no_box, float("nan"))
            return Outputs(
                pred_keypoints=pk,
                pred_peak_values=torch.ones(B, k, n_part),
                **extra,
            )

    rule = KeypointCropRule(center=["a"], reference=["b"], scale=1.0)
    stage = StreamingPartStage(_Part(), rule, ["a", "b"], n_part_nodes=n_part)
    nan = float("nan")
    kpts = torch.tensor(
        [[[[10.0, 10.0], [20.0, 20.0]], [[nan, nan], [nan, nan]]]]
    )  # (1, 2 instances, 2 body nodes, 2)
    base = Outputs(
        pred_keypoints=kpts,
        pred_peak_values=torch.ones(1, 2, 2),
        pred_point_visible=torch.tensor([[[True, False], [False, False]]]),
        pred_probpose=torch.full((1, 2, 2, 3), 0.75),
        pred_probpose_eoks=torch.tensor([[[0.5], [nan]]]),
        probpose_metadata_mode="all",
    )
    out = stage(torch.zeros(1, 3, 32, 32), base)
    assert out.pred_keypoints.shape == (1, 2, 4, 2)
    assert out.pred_point_visible.shape == (1, 2, 4)
    assert out.pred_probpose.shape == (1, 2, 4, 3)
    if part_has_probpose:
        assert out.pred_point_visible[0, 0].tolist() == [True, False, True, False]
        assert torch.allclose(out.pred_probpose[0, 0, 2:], torch.tensor(0.25))
    else:
        # Part points are visible where located; their ProbPose values unknown.
        assert out.pred_point_visible[0, 0].tolist() == [True, False, True, True]
        assert torch.isnan(out.pred_probpose[0, 0, 2:]).all()
    assert torch.allclose(out.pred_probpose[0, 0, :2], torch.tensor(0.75))
    # The instance without a crop gets no visible part points.
    assert not out.pred_point_visible[0, 1].any()

    skel = sio.Skeleton(nodes=["a", "b", "p0", "p1"])
    (inst,) = out.to_instances(skel, batch_index=0)
    assert len(inst.points["visible"]) == 4
    assert len(json.loads(inst.metadata["probpose_in_crop"])) == 4
    (lf,) = out.to_labels(skel)
    assert lf.instances[0].points["visible"].tolist() == inst.points["visible"].tolist()


# ─────────────────────────────────────────────────────────────────────────
# FilterPipeline keeps the ProbPose fields in step with the instances
# ─────────────────────────────────────────────────────────────────────────


def _filter_outputs():
    return Outputs(
        pred_keypoints=torch.tensor(
            [[[[1.0, 1.0], [2.0, 2.0]], [[10.0, 10.0], [11.0, 11.0]]]]
        ),
        pred_peak_values=torch.tensor([[[0.9, 0.1], [0.9, 0.9]]]),
        instance_scores=torch.tensor([[0.9, 0.1]]),
        pred_point_visible=torch.ones(1, 2, 2, dtype=torch.bool),
        pred_probpose=torch.full((1, 2, 2, 3), 0.5),
        pred_probpose_eoks=torch.full((1, 2, 1), 0.5),
        pred_chirality=torch.full((1, 2, 1), 0.5),
    )


def test_filter_pipeline_drops_probpose_fields_with_instance():
    from sleap_nn.inference.filters import FilterConfig, FilterPipeline

    out = FilterPipeline(FilterConfig(min_instance_score=0.5))(_filter_outputs())
    assert torch.isnan(out.pred_keypoints[0, 1]).all()
    assert out.pred_point_visible[0].tolist() == [[True, True], [False, False]]
    for name in ("pred_probpose", "pred_probpose_eoks", "pred_chirality"):
        val = getattr(out, name)
        assert not torch.isnan(val[0, 0]).any(), name
        assert torch.isnan(val[0, 1]).all(), name


def test_filter_pipeline_min_peak_value_clears_point_visible():
    from sleap_nn.inference.filters import FilterConfig, FilterPipeline

    out = FilterPipeline(FilterConfig(min_peak_value=0.5))(_filter_outputs())
    assert torch.isnan(out.pred_keypoints[0, 0, 1]).all()
    assert out.pred_point_visible[0].tolist() == [[True, False], [True, True]]


# ─────────────────────────────────────────────────────────────────────────
# Predictor-level overrides and CLI forwarding
# ─────────────────────────────────────────────────────────────────────────


def test_predictor_predict_probpose_vis_threshold_override():
    from sleap_nn.inference.predictor import Predictor

    layer = _layer(_MockRefinedProbPoseBackend(), probpose_threshold=0.5)
    skel = sio.Skeleton(nodes=["nose", "left_ear", "right_ear", "tail_base"])
    pred = Predictor(layer=layer, skeleton=skel, batch_size=2)
    frames = np.zeros((2, 64, 64, 3), dtype=np.uint8)

    # Layer default: visibility off, so no per-point mask.
    (out,) = pred.predict(frames, make_labels=False)
    assert out.pred_point_visible is None

    (out,) = pred.predict(frames, make_labels=False, probpose_vis_threshold=0.9)
    assert out.pred_point_visible.shape == (2, 1, 4)
    assert out.pred_point_visible[:, 0].tolist() == [[True, False, False, False]] * 2

    labels = pred.predict(frames, probpose_vis_threshold=0.5)
    assert [lf.instances[0].points["visible"].tolist() for lf in labels] == [
        [True, False, True, False]
    ] * 2
    # The override is scoped to the call.
    assert pred.layer.postprocess_config.probpose_vis_threshold is None


@pytest.mark.parametrize("flag", [False, True])
def test_cli_probpose_drop_occluded_forwarding(monkeypatch, tmp_path, flag):
    import sleap_nn.inference.run as run_mod
    from sleap_nn.cli import cli

    captured = {}

    class _Stop(Exception):
        pass

    def _fake_predict(source, **kwargs):
        captured.update(kwargs)
        raise _Stop

    monkeypatch.setattr(run_mod, "predict", _fake_predict)
    args = [
        "predict",
        "-m",
        "tests/assets/model_ckpts/minimal_instance_centroid",
        "-i",
        "tests/assets/datasets/minimal_instance.pkg.slp",
        "-o",
        str(tmp_path / "out.slp"),
    ]
    if flag:
        args.append("--probpose_drop_occluded")
    result = CliRunner().invoke(cli, args)
    assert isinstance(result.exception, _Stop), result.output
    # An omitted flag must not override the model's config with False.
    assert captured["probpose_drop_occluded"] is (True if flag else None)


# ─────────────────────────────────────────────────────────────────────────
# Non-streaming part merge keeps ProbPose visibility and metadata
# ─────────────────────────────────────────────────────────────────────────


def test_merge_part_predictions_keeps_visibility_and_probpose_metadata():
    from sleap_nn.inference.keypoint_crops import (
        KeypointCropRule,
        instance_boxes,
        merge_part_predictions,
    )

    sk = sio.Skeleton(["a", "b", "c"])
    video = sio.Video(filename="fake.mp4")
    insts = []
    # Only node c (not used by the crop rule) is occluded, so the boxes stay put.
    for off, vis in ((0.0, [True, True, False]), (10.0, [True, True, True])):
        inst = sio.PredictedInstance.from_numpy(
            np.array([[off, off], [off + 1, off], [off, off + 2]]),
            skeleton=sk,
            point_scores=np.ones(3),
            score=0.9,
        )
        inst.points["visible"] = np.array(vis)
        inst.metadata = {
            "probpose_eoks": 0.8,
            "probpose_in_crop": json.dumps([0.9, 0.8, 0.7]),
            "probpose_visible": json.dumps([0.9, 0.2, 0.7]),
            "probpose_oob": json.dumps([0.1, 0.2]),  # wrong length: dropped
        }
        insts.append(inst)
    lf = sio.LabeledFrame(video=video, frame_idx=3, instances=insts)
    base = sio.Labels([lf], videos=[video], skeletons=[sk])
    rule = KeypointCropRule(center=["a"], reference=["b"], scale=1.0)
    boxes, _, _ = instance_boxes(lf, rule)

    # One part instance, for body instance 0: tip0 occluded, tip1 not located.
    part_sk = sio.Skeleton(["tip0", "tip1"])
    p = sio.PredictedInstance.from_numpy(
        np.array([[100.0, 200.0], [np.nan, np.nan]]),
        skeleton=part_sk,
        point_scores=np.array([0.5, np.nan]),
        score=0.7,
    )
    p.points["visible"] = np.array([False, False])
    p.metadata = {"probpose_in_crop": json.dumps([0.6, None])}
    box = sio.PredictedBoundingBox.from_xyxy(*boxes[0], score=0.7, instance=p)
    plf = sio.LabeledFrame(video=video, frame_idx=3, instances=[p], bboxes=[box])
    part = sio.Labels([plf], videos=[video], skeletons=[part_sk])

    merged, counts = merge_part_predictions(base, part, rule, part_prefix="t/")
    assert counts["n_merged"] == 1
    m0, m1 = merged[0].instances
    assert m0.points["visible"].tolist() == [True, True, False, False, False]
    assert m1.points["visible"].tolist() == [True, True, True, False, False]
    # The occluded body point keeps its coordinates.
    np.testing.assert_allclose(m0.numpy(invisible_as_nan=False)[2], [0.0, 2.0])
    for m in (m0, m1):
        meta = dict(m.metadata)
        assert meta["probpose_eoks"] == 0.8
        assert "probpose_oob" not in meta
        assert json.loads(meta["probpose_visible"]) == [0.9, 0.2, 0.7, None, None]
    assert json.loads(m0.metadata["probpose_in_crop"]) == [0.9, 0.8, 0.7, 0.6, None]
    assert json.loads(m1.metadata["probpose_in_crop"]) == [0.9, 0.8, 0.7, None, None]

    # Without ProbPose, visibility is the located points, as before.
    for inst in insts:
        inst.points["visible"] = ~np.isnan(inst.points["xy"]).all(axis=-1)
        inst.metadata = {}
    p.points["visible"] = ~np.isnan(p.points["xy"]).all(axis=-1)
    p.metadata = {}
    merged, counts = merge_part_predictions(base, part, rule, part_prefix="t/")
    assert counts["n_merged"] == 1
    m0, m1 = merged[0].instances
    assert m0.points["visible"].tolist() == [True, True, True, True, False]
    assert m1.points["visible"].tolist() == [True, True, True, False, False]
    assert dict(m0.metadata) == {} and dict(m1.metadata) == {}


def _probpose_layer(backend=None, **cfg):
    return CenteredInstanceLayer(
        backend=backend or _MockRefinedProbPoseBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, **cfg),
    )


def test_vis_threshold_alone_drops_absent_points_unless_threshold_given():
    """A visibility threshold drops p_in_crop < 0.5 unless a threshold was given."""
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    out = _probpose_layer(probpose_vis_threshold=0.5).predict(x)
    kp = out.pred_keypoints[0, 0]
    assert torch.isnan(kp[3]).all()  # tail_base: p_in_crop=0.10 -> dropped
    assert torch.isfinite(kp[1]).all()  # occluded but in crop: kept
    assert out.pred_point_visible[0, 0].tolist() == [True, False, True, False]

    # An explicit 0 keeps every point; no visibility threshold drops nothing.
    for cfg in ({"probpose_vis_threshold": 0.5, "probpose_threshold": 0.0}, {}):
        kp = _probpose_layer(**cfg).predict(x).pred_keypoints[0, 0]
        assert torch.isfinite(kp).all()


class _TorchProbPoseBackend:
    """Raw head outputs: confmaps plus optional ProbPose / E[OKS] / chirality."""

    device = "cpu"
    dtype = torch.float32
    runtime = "torch"
    input_channels = 3
    outputs_refined_peaks = False
    does_baked_postproc = False

    def __init__(self, aux: bool):
        self.aux = aux

    def to(self, device=None, dtype=None):
        return self

    def warmup(self, input_shape):
        pass

    def __call__(self, x):
        B = x.shape[0]
        cms = torch.zeros(B, 2, x.shape[-2] // 4, x.shape[-1] // 4)
        cms[:, 0, 4, 4] = 0.9
        cms[:, 1, 8, 9] = 0.8
        out = {"CenteredInstanceConfmapsHead": cms}
        if self.aux:
            pp = torch.tensor([[0.95, 0.9, 0.02], [0.9, 0.2, 0.05]])
            out["ProbPoseHead"] = torch.logit(pp).expand(B, -1, -1).clone()
            out["ProbPoseEOKS"] = torch.full((B, 1), 0.5)
            out["ChiralityHead"] = torch.full((B, 1), -1.0)
        return out


def test_flip_test_keeps_unflipped_auxiliary_outputs():
    """flip_test keeps ProbPose / E[OKS] / chirality; coordinates stay the same."""
    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    flip = {"flip_test": True, "flip_idx": torch.tensor([0, 1])}
    plain = _probpose_layer(_TorchProbPoseBackend(aux=False))
    plain.flip_test, plain.flip_idx = flip["flip_test"], flip["flip_idx"]
    ref = plain.predict(x)
    assert ref.pred_probpose is None

    layer = _probpose_layer(_TorchProbPoseBackend(aux=True))
    layer.flip_test, layer.flip_idx = flip["flip_test"], flip["flip_idx"]
    out = layer.predict(x)
    assert torch.equal(out.pred_keypoints, ref.pred_keypoints)
    assert torch.equal(out.pred_peak_values, ref.pred_peak_values)
    assert out.pred_probpose is not None
    assert out.pred_probpose_eoks is not None and out.pred_chirality is not None

    # And the options act on them: score mode and visibility.
    layer.postprocess_config = PostprocessConfig(
        peak_threshold=0.0, probpose_vis_threshold=0.5, probpose_score_mode="in_crop"
    )
    out = layer.predict(x)
    assert out.pred_point_visible[0, 0].tolist() == [True, False]
    assert torch.allclose(out.pred_peak_values[0, 0], torch.tensor([0.95, 0.9]))


def test_probpose_options_warn_once_without_probpose_output():
    """ProbPose options on a model without ProbPose output warn once."""
    from loguru import logger

    x = torch.zeros((1, 3, 64, 64), dtype=torch.uint8)
    messages = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        layer = _probpose_layer(
            _TorchProbPoseBackend(aux=False), probpose_score_mode="in_crop"
        )
        layer.predict(x)
        layer.predict(x)
        _probpose_layer(_TorchProbPoseBackend(aux=False)).predict(x)  # defaults
    finally:
        logger.remove(sink)
    assert len([m for m in messages if "ProbPose options" in m]) == 1
