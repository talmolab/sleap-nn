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
