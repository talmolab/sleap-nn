"""Tests for FP16-E precision casting, upgraded RefinedPeaks / DETR export, native
exported Predictor support, and unified predict CLI flags.
"""

from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from omegaconf import OmegaConf

from .conftest import requires_onnx, requires_onnxruntime

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from sleap_nn.export.exporters.onnx_precision import (  # noqa: E402
    _scope_matches,
    cast_onnx_precision,
)
from sleap_nn.export.exporters.tensorrt_exporter import (  # noqa: E402
    POSE_HEAD_FP16_SCOPES,
    POSE_HEAD_FP32_EXCLUDE_SCOPES,
    export_to_tensorrt,
)


def _fp16e_synthetic_graph():
    """Synthetic fp32 graph spanning backbone, heads, ProbPose, ImCorr, Chirality,
    window soft-argmax, and trailing sigmoid ops."""
    rng = np.random.default_rng(7)
    inits = [
        numpy_helper.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "w0"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 3, 3)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 1, 1)).astype(np.float32), "w2"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 1, 1)).astype(np.float32), "w3"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 1, 1)).astype(np.float32), "w4"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 1, 1)).astype(np.float32), "w5"),
        numpy_helper.from_array(rng.normal(size=(4, 4, 1, 1)).astype(np.float32), "w6"),
        numpy_helper.from_array(np.full((1, 4, 1, 1), 0.1, np.float32), "b0"),
    ]
    nodes = [
        helper.make_node(
            "Conv",
            ["image", "w0"],
            ["bb"],
            name="/model/backbone/conv/Conv",
            pads=[1, 1, 1, 1],
        ),
        helper.make_node(
            "Conv",
            ["bb", "w1"],
            ["cm"],
            name="/model/head_layers/0/Conv",
            pads=[1, 1, 1, 1],
        ),
        helper.make_node(
            "Conv",
            ["cm", "w2"],
            ["pp_h"],
            name="/model/probpose_head/mlp/mlp.0/Conv",
        ),
        helper.make_node(
            "Softmax",
            ["pp_h"],
            ["pp_sm"],
            name="/model/probpose_head/Softmax",
            axis=1,
        ),
        helper.make_node(
            "Conv",
            ["pp_sm", "w3"],
            ["pp_logit"],
            name="/model/probpose_head/mlp/mlp.3/Conv",
        ),
        helper.make_node(
            "Conv",
            ["pp_sm", "w4"],
            ["eoks_logit"],
            name="/model/probpose_head/eoks_mlp/eoks_mlp.3/Conv",
        ),
        helper.make_node(
            "Sigmoid",
            ["pp_logit"],
            ["pp_prob"],
            name="/model/probpose_head/Sigmoid",
        ),
        helper.make_node(
            "Conv",
            ["bb", "w5"],
            ["imcorr"],
            name="/model/imcorr_head/refine/Conv",
        ),
        helper.make_node(
            "Conv",
            ["bb", "w6"],
            ["chirality"],
            name="/model/chirality_head/proj/Conv",
        ),
        helper.make_node(
            "Add",
            ["cm", "b0"],
            ["soft_out"],
            name="/window_soft_argmax/Add",
        ),
        helper.make_node(
            "Add",
            ["soft_out", "imcorr"],
            ["merged_a"],
            name="/postproc/Add_a",
        ),
        helper.make_node(
            "Add",
            ["merged_a", "chirality"],
            ["merged_b"],
            name="/postproc/Add_b",
        ),
        helper.make_node(
            "Add",
            ["merged_b", "pp_prob"],
            ["merged_c"],
            name="/postproc/Add_c",
        ),
        helper.make_node(
            "Add",
            ["merged_c", "eoks_logit"],
            ["out"],
            name="/postproc/Add_out",
        ),
    ]
    g = helper.make_graph(
        nodes,
        "fp16e_test",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(m, full_check=True)
    return m


def test_fp16e_multi_scope_and_exclusions():
    """FP16-E converts backbone/head_layers/probpose hidden ops and holds all
    excluded sub-scopes (including imcorr_head and chirality_head) in fp32."""
    assert "imcorr_head" in POSE_HEAD_FP32_EXCLUDE_SCOPES
    assert "chirality_head" in POSE_HEAD_FP32_EXCLUDE_SCOPES
    assert "backbone/" in POSE_HEAD_FP16_SCOPES
    assert "head_layers" in POSE_HEAD_FP16_SCOPES
    assert "probpose_head" in POSE_HEAD_FP16_SCOPES

    assert _scope_matches("/model/backbone/conv/Conv", POSE_HEAD_FP16_SCOPES)
    assert not _scope_matches(
        "/model/imcorr_head/refine/Conv",
        POSE_HEAD_FP16_SCOPES,
        POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )
    assert not _scope_matches(
        "/model/chirality_head/proj/Conv",
        None,
        POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )

    m, info = cast_onnx_precision(
        _fp16e_synthetic_graph(),
        "fp16",
        scope=POSE_HEAD_FP16_SCOPES,
        exclude_scopes=POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )
    onnx.checker.check_model(m, full_check=True)
    by_name = {n.name: n for n in m.graph.node}

    for fp16_name in (
        "/model/backbone/conv/Conv",
        "/model/head_layers/0/Conv",
        "/model/probpose_head/mlp/mlp.0/Conv",
    ):
        assert by_name[fp16_name].output[0].endswith("__fp16"), fp16_name

    for fp32_name in (
        "/model/probpose_head/Softmax",
        "/model/probpose_head/mlp/mlp.3/Conv",
        "/model/probpose_head/eoks_mlp/eoks_mlp.3/Conv",
        "/model/probpose_head/Sigmoid",
        "/model/imcorr_head/refine/Conv",
        "/model/chirality_head/proj/Conv",
        "/window_soft_argmax/Add",
        "/postproc/Add_out",
    ):
        assert not by_name[fp32_name].output[0].endswith("__fp16"), fp32_name

    assert info["scope"] == list(POSE_HEAD_FP16_SCOPES)
    assert info["exclude_scopes"] == list(POSE_HEAD_FP32_EXCLUDE_SCOPES)
    assert info["reduced_nodes"] == 3
    assert info["fp32_nodes_in_scope"]["excluded scope"] == 4

    # Even under whole-graph fp16 (scope=None), exclude_scopes holds imcorr_head &
    # chirality_head strictly in fp32.
    m_all, _ = cast_onnx_precision(
        _fp16e_synthetic_graph(),
        "fp16",
        scope=None,
        exclude_scopes=POSE_HEAD_FP32_EXCLUDE_SCOPES,
    )
    onnx.checker.check_model(m_all, full_check=True)
    by_name_all = {n.name: n for n in m_all.graph.node}
    assert (
        not by_name_all["/model/imcorr_head/refine/Conv"].output[0].endswith("__fp16")
    )
    assert (
        not by_name_all["/model/chirality_head/proj/Conv"].output[0].endswith("__fp16")
    )
    assert by_name_all["/postproc/Add_out"].output[0].endswith("__fp16")


def test_export_to_tensorrt_opt_batch_size_forwarding(monkeypatch, tmp_path):
    """`export_to_tensorrt(opt_batch_size=...)` forwards opt batch into opt_shape
    and build info."""
    import importlib.machinery
    import sys

    import sleap_nn.export.exporters.tensorrt_exporter as trt_mod

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__spec__ = importlib.machinery.ModuleSpec("tensorrt", None)
    fake_trt.__version__ = "11.5.0"
    fake_trt.BuilderFlag = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    seen = {}

    def fake_export_onnx(
        model,
        save_path,
        input_shape,
        input_dtype,
        min_shape,
        opt_shape,
        max_shape,
        precision,
        workspace_size,
        verbose,
        static_hw=None,
        _bf16_fp32_outside=None,
        _fp16_exclude_scopes=None,
        _build_info=None,
        strongly_typed=False,
        fp32_islands=None,
        extra_inputs=None,
    ):
        seen["opt_shape"] = opt_shape
        seen["max_shape"] = max_shape
        seen["scope"] = _bf16_fp32_outside
        seen["exclude"] = _fp16_exclude_scopes
        seen["info"] = _build_info
        return save_path

    monkeypatch.setattr(trt_mod, "_export_tensorrt_onnx", fake_export_onnx)
    tiny = torch.nn.Conv2d(3, 2, 1)
    build_info: dict = {}
    export_to_tensorrt(
        tiny,
        tmp_path / "m.trt",
        input_shape=(1, 3, 32, 32),
        precision="fp16",
        opt_batch_size=12,
        _bf16_fp32_outside=POSE_HEAD_FP16_SCOPES,
        _fp16_exclude_scopes=POSE_HEAD_FP32_EXCLUDE_SCOPES,
        _build_info=build_info,
        fp32_islands=None,
        verbose=False,
    )
    assert seen["opt_shape"] == (12, 3, 32, 32)
    assert seen["max_shape"][0] >= 12
    assert seen["scope"] == POSE_HEAD_FP16_SCOPES
    assert seen["exclude"] == POSE_HEAD_FP32_EXCLUDE_SCOPES
    assert build_info["opt_batch_size"] == 12


def _make_full_pose_run_dir(
    tmp_path: Path, name: str = "pose_run", vit_decoder: str = "classic"
) -> Path:
    """Create a synthetic centered_instance checkpoint with All-BN ViT decoder,
    detail skip, ProbPose+EOKS, ImCorr, view-factored Chirality, oriented crops,
    and symmetrized spatial prompts (zero domain terms).

    ``vit_decoder="pixshuf_s4_s8"``: the pixel-shuffle decoder instead (no SAGE,
    detail skip or deconv options), with its token-space prompt adapter.
    """
    import lightning as L

    from sleap_nn.config.training_job_config import TrainingJobConfig
    from sleap_nn.training.lightning_modules import LightningModel
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    backbone_dir = _tiny_dinov3_dir(tmp_path / f"{name}_bb")
    parts = ["anchor_a", "anchor_b", "side_l", "side_r"]
    cfg = OmegaConf.create(
        OmegaConf.to_container(OmegaConf.structured(TrainingJobConfig()), resolve=False)
    )
    cfg.data_config.skeletons = [
        {
            "name": "synth_skel",
            "nodes": [{"name": n} for n in parts],
            "edges": [
                {"source": {"name": "anchor_a"}, "destination": {"name": "anchor_b"}},
                {"source": {"name": "anchor_a"}, "destination": {"name": "side_l"}},
                {"source": {"name": "anchor_a"}, "destination": {"name": "side_r"}},
            ],
            "symmetries": [[{"name": "side_l"}, {"name": "side_r"}]],
        }
    ]
    pre = cfg.data_config.preprocessing
    pre.ensure_rgb = True
    pre.ensure_grayscale = False
    pre.crop_size = 64
    pre.scale = 1.0
    pre.crop_pipeline = "warp"
    pre.crop_mode = "bbox"
    pre.oriented_crop = True
    pre.oriented_crop_anterior_indices = ["anchor_a"]
    pre.oriented_crop_posterior_indices = ["anchor_b"]
    pre.oriented_crop_anterior_scales = [1.0]
    pre.oriented_crop_zero_target_prompt_on_fallback = True
    pre.prompt_mode = "keypoints_neighbors"
    pre.prompt_nodes = ["anchor_a", "anchor_b", "side_l", "side_r"]
    pre.prompt_edges = [["anchor_a", "anchor_b"]]
    pre.prompt_symmetrize_pairs = [["side_l", "side_r"]]
    pre.prompt_vis_power = 1.0

    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = {
        "model_name": str(backbone_dir),
        "weights": False,
        "mode": "decoder",
        "max_stride": 16,
        "output_stride": 4,
        "in_channels": 3,
        "vit_decoder": "classic",
        "vit_decoder_channels": 32,
        "vit_decoder_norm": "batch",
        "vit_decoder_pepa_tcsu": True,
        "vit_decoder_pepa_tcsu_norm": "batch",
        "vit_detail_skip": True,
        "vit_detail_skip_channels": 16,
        "vit_detail_skip_norm": "batch",
        "vit_sage_layers": [1, 2],
        "vit_sage_bottleneck": 16,
        "vit_sage_norm": "batch",
        "prompt_channels": 10,
        "prompt_sigma": 6.0,
        "prompt_vis_power": 1.0,
    }
    if vit_decoder != "classic":
        pretrained = cfg.model_config.backbone_config.pretrained
        pretrained.vit_decoder = vit_decoder
        for key in list(pretrained):
            if key.startswith(("vit_decoder_", "vit_sage_", "vit_detail_skip")):
                if key not in ("vit_decoder_channels", "vit_detail_skip_channels"):
                    del pretrained[key]
    cfg.model_config.head_configs.single_instance = None
    cfg.model_config.head_configs.centered_instance = {
        "confmaps": {
            "part_names": parts,
            "anchor_part": "anchor_a",
            "sigma": 2.5,
            "output_stride": 4,
            "loss_weight": 1.0,
            "probpose_head": True,
            "probpose_eoks_head": True,
            "imcorr_head": True,
            "imcorr_proj_channels": 8,
            "imcorr_window": 3,
            "imcorr_hidden_dim": 16,
            "chirality_head": True,
            "chirality_view_factored": True,
            "chirality_bilateral_pairs": [["side_l", "side_r"]],
        }
    }

    torch.manual_seed(11)
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    # Non-zero weights on zero-init modules so prompts & imcorr deltas are active.
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.2)
        for p in lm.model.imcorr_head.parameters():
            p.normal_(0.0, 0.15)
        for p in lm.model.chirality_head.parameters():
            p.normal_(0.0, 0.3)
        # Positive confmap bias so all synthetic peaks exceed peak_threshold=0.0.
        for hl in lm.model.head_layers:
            for m in hl.modules():
                if isinstance(m, torch.nn.Conv2d) and m.bias is not None:
                    m.bias.fill_(1.0)
        # Put non-trivial running stats in BatchNorm2d layers to verify BN folding parity.
        for m in lm.model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.2)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.7, 1.3)
                m.bias.normal_(0.0, 0.1)

    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "training_config.yaml")
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )
    return run_dir


def _make_keypoint_detr_run_dir(tmp_path: Path, name: str = "det_run") -> Path:
    """Create a tiny synthetic keypoint bbox_detr checkpoint."""
    import lightning as L

    from sleap_nn.config.model_config import (
        BBoxDetrConfig,
        DetrHeadConfig,
        DetrKeypointsConfig,
        Dinov2WindowedConfig,
    )
    from sleap_nn.config.training_job_config import TrainingJobConfig
    from sleap_nn.training.lightning_modules import LightningModel

    parts = ["anchor_a", "anchor_b", "side_l", "side_r"]
    cfg = OmegaConf.create(
        OmegaConf.to_container(OmegaConf.structured(TrainingJobConfig()), resolve=False)
    )
    cfg.data_config.skeletons = [
        {
            "name": "synth_skel",
            "nodes": [{"name": n} for n in parts],
            "edges": [
                {"source": {"name": "anchor_a"}, "destination": {"name": "anchor_b"}}
            ],
        }
    ]
    cfg.data_config.preprocessing.ensure_rgb = True
    cfg.data_config.preprocessing.ensure_grayscale = False
    cfg.data_config.preprocessing.max_height = 128
    cfg.data_config.preprocessing.max_width = 128
    cfg.data_config.preprocessing.scale = 1.0
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.dinov2_windowed = OmegaConf.to_container(
        OmegaConf.structured(
            Dinov2WindowedConfig(
                in_channels=3,
                hidden_size=16,
                num_layers=4,
                num_heads=2,
                mlp_ratio=2.0,
                patch_size=16,
                pos_embed_grid=4,
                out_indices=[2, 4],
                num_windows=2,
                max_stride=32,
                output_stride=16,
            )
        ),
        resolve=False,
    )
    cfg.model_config.head_configs.single_instance = None
    cfg.model_config.head_configs.bbox_detr = OmegaConf.to_container(
        OmegaConf.structured(
            BBoxDetrConfig(
                detr=DetrHeadConfig(
                    categories=["subject"],
                    hidden_dim=16,
                    num_queries=12,
                    group_detr=1,
                    dec_layers=2,
                    sa_nheads=2,
                    ca_nheads=4,
                    dec_n_points=2,
                    dim_feedforward=32,
                    dropout=0.0,
                    c2f_num_blocks=1,
                    num_select=12,
                    keypoints=DetrKeypointsConfig(
                        part_names=parts,
                        visibility_threshold=0.1,
                        pose_lqe=False,
                    ),
                )
            )
        ),
        resolve=False,
    )

    torch.manual_seed(23)
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    # Raise class bias slightly so synthetic frames yield detections reliably.
    with torch.no_grad():
        lm.model.detr.class_embed.bias.fill_(1.0)
        lm.model.detr.keypoint_visibility_embed.bias.fill_(0.5)

    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "training_config.yaml")
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )
    return run_dir


@requires_onnx
@requires_onnxruntime
def test_refined_peaks_bn_folding_imcorr_chirality_confmaps_and_metadata(
    tmp_path, monkeypatch
):
    """RefinedPeaks export folds all BN layers, emits imcorr_xy/chirality/confmaps,
    records chirality_flip_idx & prompt metadata, wires FP16-E scopes on TRT export,
    and matches PyTorch across chirality priors via Predictor.from_export_dir."""
    pytest.importorskip("transformers")
    pytest.importorskip("timm")
    import onnxruntime as ort

    import sleap_nn.export.exporters as exporters
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.export.metadata import ExportMetadata
    from sleap_nn.inference.predictor import Predictor

    run_dir = _make_full_pose_run_dir(tmp_path)
    out_dir = tmp_path / "pose_export"
    seen_trt = {}

    def fake_trt(wrapper, path, **kwargs):
        seen_trt.update(kwargs)
        Path(path).write_bytes(b"")
        return Path(path)

    monkeypatch.setattr(exporters, "export_to_tensorrt", fake_trt)
    res = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(out_dir),
            "--format",
            "both",
            "--precision",
            "fp16",
            "--peak-refinement",
            "window_soft_argmax",
            "--export-confmaps",
            "--opt-batch-size",
            "16",
            "--max-batch-size",
            "32",
        ],
    )
    assert res.exit_code == 0, res.output

    # TRT call received FP16-E multi-scope allowlist, exclusions, and opt_batch_size.
    assert seen_trt["_bf16_fp32_outside"] == POSE_HEAD_FP16_SCOPES
    assert seen_trt["_fp16_exclude_scopes"] == POSE_HEAD_FP32_EXCLUDE_SCOPES
    assert seen_trt["opt_batch_size"] == 16
    assert seen_trt["opt_shape"][0] == 16
    assert seen_trt["max_shape"][0] == 32

    # Graph hygiene: zero BN/GN/IN and zero dataset_residual nodes.
    proto = onnx.load(str(out_dir / "model.onnx"))
    op_types = {n.op_type for n in proto.graph.node}
    assert not (
        op_types & {"BatchNormalization", "GroupNormalization", "InstanceNormalization"}
    )
    assert not any("dataset_residual" in (n.name or "") for n in proto.graph.node)

    out_names = [o.name for o in proto.graph.output]
    assert out_names == [
        "peaks_px",
        "peak_vals",
        "imcorr_xy",
        "probpose",
        "probpose_eoks",
        "chirality",
        "confmaps",
    ]

    # Metadata records all new fields and round-trips cleanly.
    meta = ExportMetadata.load(out_dir / "export_metadata.json")
    assert meta.chirality_flip_idx == [0, 1, 3, 2]
    assert meta.prompt_symmetrize_pairs == [(2, 3)]
    assert meta.oriented_crop_zero_target_prompt_on_fallback is True
    assert meta.peak_graph["has_imcorr"] is True
    assert meta.peak_graph["has_probpose"] is True
    assert meta.peak_graph["has_eoks"] is True
    assert meta.peak_graph["has_chirality"] is True
    assert meta.peak_graph["chirality_view_factored"] is True
    assert meta.peak_graph["export_confmaps"] is True
    assert meta.peak_graph["bn_layers_fused"] > 0

    # Raw ONNX outputs are finite and have expected shapes.
    sess = ort.InferenceSession(
        str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(42)
    img_np = (rng.random((2, 3, 64, 64)) * 255.0).astype(np.float32)
    prompt_np = rng.random((2, 10, 64, 64)).astype(np.float32)
    raw = dict(
        zip(
            out_names,
            sess.run(None, {"image": img_np, "prompt_maps": prompt_np}),
        )
    )
    for k, arr in raw.items():
        assert np.isfinite(arr).all(), f"NaN/Inf in {k}"
    assert raw["imcorr_xy"].shape == (2, 4, 2)
    assert raw["chirality"].shape == (2, 1)
    assert raw["confmaps"].shape[:2] == (2, 4)

    # Native Predictor.from_export_dir matches PyTorch CenteredInstanceLayer across
    # all three chirality priors ("auto", "positive", "negative") and ProbPose threshold.
    # Remove fake empty model.trt so runtime="auto" on CPU uses model.onnx.
    (out_dir / "model.trt").unlink()
    pt_pred = Predictor.from_model_paths(
        [str(run_dir)], device="cpu", peak_threshold=0.0
    )
    pt_layer = pt_pred.layer.centered_instance_layer
    crops_t = torch.from_numpy(img_np)
    prompts_t = torch.from_numpy(prompt_np)

    for prior in ("auto", "positive", "negative"):
        exp_pred = Predictor.from_export_dir(
            out_dir,
            runtime="onnx",
            device="cpu",
            peak_conf_threshold=0.0,
            chirality_prior=prior,
            return_confmaps=True,
        )
        exp_out = exp_pred.layer.predict(crops_t, prompts=prompts_t)
        pt_out = pt_layer.predict(crops_t, prompts=prompts_t, chirality_prior=prior)

        torch.testing.assert_close(
            exp_out.pred_keypoints, pt_out.pred_keypoints, atol=1e-2, rtol=1e-3
        )
        torch.testing.assert_close(
            exp_out.pred_chirality, pt_out.pred_chirality, atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            exp_out.pred_probpose, pt_out.pred_probpose, atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            exp_out.pred_probpose_eoks, pt_out.pred_probpose_eoks, atol=1e-3, rtol=1e-3
        )
        assert exp_out.pred_confmaps is not None

    # Verify positive vs negative actually swaps the bilateral pair (indices 2 & 3).
    exp_pos = Predictor.from_export_dir(
        out_dir,
        runtime="onnx",
        device="cpu",
        peak_conf_threshold=0.0,
        chirality_prior="positive",
    ).layer.predict(crops_t, prompts=prompts_t)
    exp_neg = Predictor.from_export_dir(
        out_dir,
        runtime="onnx",
        device="cpu",
        peak_conf_threshold=0.0,
        chirality_prior="negative",
    ).layer.predict(crops_t, prompts=prompts_t)
    torch.testing.assert_close(
        exp_pos.pred_keypoints[:, :, 2],
        exp_neg.pred_keypoints[:, :, 3],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        exp_pos.pred_keypoints[:, :, 3],
        exp_neg.pred_keypoints[:, :, 2],
        atol=1e-5,
        rtol=1e-5,
    )

    # High probpose_threshold masks keypoints to NaN post-graph.
    exp_masked = Predictor.from_export_dir(
        out_dir,
        runtime="onnx",
        device="cpu",
        peak_conf_threshold=0.0,
        probpose_threshold=0.9999,
    ).layer.predict(crops_t, prompts=prompts_t)
    assert torch.isnan(exp_masked.pred_keypoints).all()

    # Without --export-confmaps, confmaps is omitted from the graph.
    out_no_cm = tmp_path / "pose_no_cm"
    res2 = CliRunner().invoke(
        export_cmd,
        [
            str(run_dir),
            "-o",
            str(out_no_cm),
            "--format",
            "onnx",
            "--peak-refinement",
            "window_soft_argmax",
        ],
    )
    assert res2.exit_code == 0, res2.output
    proto2 = onnx.load(str(out_no_cm / "model.onnx"))
    assert "confmaps" not in [o.name for o in proto2.graph.output]


@requires_onnx
@requires_onnxruntime
def test_bbox_detr_multires_and_query_features(tmp_path):
    """bbox_detr export validates stride divisibility, supports multi-res overrides,
    and optionally emits pred_query_features matching PyTorch."""
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.inference.predictor import Predictor

    det_dir = _make_keypoint_detr_run_dir(tmp_path)

    # Non-multiple of token stride (16) is rejected cleanly.
    bad = CliRunner().invoke(
        export_cmd,
        [
            str(det_dir),
            "-o",
            str(tmp_path / "bad"),
            "--format",
            "onnx",
            "--input-height",
            "100",
            "--input-width",
            "128",
        ],
    )
    assert bad.exit_code != 0 and "token stride" in bad.output

    # Default export omits pred_query_features.
    det_plain = tmp_path / "det_plain"
    res_plain = CliRunner().invoke(
        export_cmd, [str(det_dir), "-o", str(det_plain), "--format", "onnx"]
    )
    assert res_plain.exit_code == 0, res_plain.output
    proto_plain = onnx.load(str(det_plain / "model.onnx"))
    assert "pred_query_features" not in [o.name for o in proto_plain.graph.output]

    # Overridden resolution + --export-query-features.
    det_qf = tmp_path / "det_qf_96x128"
    res_qf = CliRunner().invoke(
        export_cmd,
        [
            str(det_dir),
            "-o",
            str(det_qf),
            "--format",
            "onnx",
            "--input-height",
            "96",
            "--input-width",
            "128",
            "--export-query-features",
        ],
    )
    assert res_qf.exit_code == 0, res_qf.output
    proto_qf = onnx.load(str(det_qf / "model.onnx"))
    assert "pred_query_features" in [o.name for o in proto_qf.graph.output]
    in_dims = [d.dim_value for d in proto_qf.graph.input[0].type.tensor_type.shape.dim]
    assert in_dims[2:] == [96, 128]
    meta = json.loads((det_qf / "export_metadata.json").read_text())
    assert (meta["max_height"], meta["max_width"]) == (96, 128)

    # PyTorch vs exported Predictor parity for query features and default-off invariance.
    rng = np.random.default_rng(9)
    frames = rng.integers(0, 255, size=(2, 96, 128, 3), dtype=np.uint8)

    pt_default = Predictor.from_model_paths(
        [str(det_dir)],
        device="cpu",
        peak_threshold=0.1,
        preprocess_config={"max_height": 96, "max_width": 128},
    )
    out_pt_off = pt_default.predict(frames, make_labels=False)[0]
    assert out_pt_off.pred_query_features is None

    out_pt_on = pt_default.predict(
        frames, make_labels=False, return_features=True, bbox_vis_beta=0.5
    )[0]
    assert out_pt_on.pred_query_features is not None
    assert out_pt_on.pred_query_features.shape[-1] == 16

    exp_pred = Predictor.from_export_dir(
        det_qf,
        runtime="onnx",
        device="cpu",
        peak_conf_threshold=0.1,
        bbox_vis_beta=0.5,
        return_features=True,
    )
    out_exp = exp_pred.predict(frames, make_labels=False)[0]
    assert out_exp.pred_query_features is not None
    torch.testing.assert_close(
        out_exp.pred_bboxes, out_pt_on.pred_bboxes, atol=1e-2, rtol=1e-3, equal_nan=True
    )
    torch.testing.assert_close(
        out_exp.pred_bbox_scores,
        out_pt_on.pred_bbox_scores,
        atol=1e-3,
        rtol=1e-3,
        equal_nan=True,
    )
    torch.testing.assert_close(
        out_exp.pred_query_features,
        out_pt_on.pred_query_features,
        atol=1e-3,
        rtol=1e-3,
        equal_nan=True,
    )


@requires_onnx
@requires_onnxruntime
def test_two_stage_exported_predictor_parity_and_postproc(tmp_path):
    """End-to-end 2-stage Predictor.from_export_dir([det, pose_refined]) matches
    PyTorch Predictor across chirality priors, probpose_threshold, bbox_vis_beta,
    Pose-NMS, return_features, and empty frames."""
    pytest.importorskip("transformers")
    pytest.importorskip("timm")
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.inference.layers.topdown import TopDownLayer
    from sleap_nn.inference.predictor import Predictor

    det_dir = _make_keypoint_detr_run_dir(tmp_path)
    pose_dir = _make_full_pose_run_dir(tmp_path)

    det_exp = tmp_path / "det_exp"
    pose_exp = tmp_path / "pose_exp"
    assert (
        CliRunner()
        .invoke(
            export_cmd,
            [
                str(det_dir),
                "-o",
                str(det_exp),
                "--format",
                "onnx",
                "--export-query-features",
            ],
        )
        .exit_code
        == 0
    )
    assert (
        CliRunner()
        .invoke(
            export_cmd,
            [
                str(pose_dir),
                "-o",
                str(pose_exp),
                "--format",
                "onnx",
                "--peak-refinement",
                "window_soft_argmax",
            ],
        )
        .exit_code
        == 0
    )

    rng = np.random.default_rng(123)
    frames = rng.integers(0, 255, size=(2, 128, 128, 3), dtype=np.uint8)

    for prior in ("auto", "positive", "negative"):
        pt_pred = Predictor.from_model_paths(
            [str(det_dir), str(pose_dir)],
            device="cpu",
            peak_threshold=0.1,
            max_instances=4,
            bbox_vis_beta=0.25,
            probpose_threshold=0.0,
            chirality_prior=prior,
            pose_nms_oks_threshold=0.85,
            pose_nms_box_iou=0.60,
            return_features=True,
        )
        exp_pred = Predictor.from_export_dir(
            [det_exp, pose_exp],
            runtime="onnx",
            device="cpu",
            peak_conf_threshold=0.1,
            max_instances=4,
            bbox_vis_beta=0.25,
            probpose_threshold=0.0,
            chirality_prior=prior,
            pose_nms_oks_threshold=0.85,
            pose_nms_box_iou=0.60,
            return_features=True,
        )
        assert isinstance(exp_pred.layer, TopDownLayer)
        assert exp_pred.layer.zero_target_prompt_on_fallback is True
        assert exp_pred.layer.prompt_spec.symmetrize_pairs == ((2, 3),)

        pt_out = pt_pred.predict(frames, make_labels=False)[0]
        exp_out = exp_pred.predict(frames, make_labels=False)[0]

        torch.testing.assert_close(
            exp_out.pred_bboxes, pt_out.pred_bboxes, atol=0.1, rtol=1e-2, equal_nan=True
        )
        torch.testing.assert_close(
            exp_out.pred_keypoints,
            pt_out.pred_keypoints,
            atol=0.1,
            rtol=1e-2,
            equal_nan=True,
        )
        torch.testing.assert_close(
            exp_out.pred_chirality,
            pt_out.pred_chirality,
            atol=1e-3,
            rtol=1e-3,
            equal_nan=True,
        )
        assert exp_out.pred_query_features is not None
        torch.testing.assert_close(
            exp_out.pred_query_features,
            pt_out.pred_query_features,
            atol=1e-3,
            rtol=1e-3,
            equal_nan=True,
        )

    # Empty-detection frame produces valid 4D shape with ExportedNetwork.n_nodes == 4.
    exp_empty = Predictor.from_export_dir(
        [det_exp, pose_exp],
        runtime="onnx",
        device="cpu",
        peak_conf_threshold=0.99999,
        max_instances=4,
    ).predict(frames, make_labels=False)[0]
    assert exp_empty.pred_keypoints.shape == (2, 4, 4, 2)
    assert torch.isnan(exp_empty.pred_keypoints).all()


@pytest.mark.parametrize(
    "style,flags,expected_view",
    [
        (
            "snake_case",
            [
                "--bbox_vis_beta",
                "0.35",
                "--probpose_threshold",
                "0.25",
                "--chirality_view",
                "positive",
                "--pose_nms_oks_threshold",
                "0.8",
                "--pose_nms_box_iou",
                "0.55",
            ],
            "positive",
        ),
        (
            "kebab-case",
            [
                "--bbox-vis-beta",
                "0.35",
                "--probpose-threshold",
                "0.25",
                "--chirality-view",
                "negative",
                "--pose-nms-oks-threshold",
                "0.8",
                "--pose-nms-box-iou",
                "0.55",
            ],
            "negative",
        ),
    ],
)
def test_predict_cli_five_flags_snake_and_kebab(
    tmp_path,
    monkeypatch,
    minimal_instance,
    minimal_instance_centered_instance_ckpt,
    style,
    flags,
    expected_view,
):
    """Both snake_case and kebab-case forms of all 5 predict CLI flags parse cleanly
    and forward through run.predict to Predictor/PostprocessConfig (PyTorch & export).
    """
    import sleap_io as sio

    import sleap_nn.inference.run as run_mod
    from sleap_nn.cli import cli

    captured = {}

    def fake_predict(source, **kwargs):
        captured.update(kwargs)
        return sio.Labels()

    monkeypatch.setattr(run_mod, "predict", fake_predict)

    # 1. Checkpoint route (PyTorch)
    res = CliRunner().invoke(
        cli,
        [
            "predict",
            "--data_path",
            str(minimal_instance),
            "--model_paths",
            str(minimal_instance_centered_instance_ckpt),
            "--device",
            "cpu",
            "-o",
            str(tmp_path / f"out_{style}.slp"),
            *flags,
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["bbox_vis_beta"] == pytest.approx(0.35)
    assert captured["probpose_threshold"] == pytest.approx(0.25)
    assert captured["chirality_view"] == expected_view
    assert captured["pose_nms_oks_threshold"] == pytest.approx(0.8)
    assert captured["pose_nms_box_iou"] == pytest.approx(0.55)

    # 2. Export-dir route (stubbed export dir with model.onnx + export_metadata.json)
    exp_dir = tmp_path / f"fake_export_{style}"
    exp_dir.mkdir()
    (exp_dir / "model.onnx").write_bytes(b"")
    (exp_dir / "export_metadata.json").write_text(
        json.dumps({"model_type": "bbox_detr"})
    )
    captured.clear()
    res_exp = CliRunner().invoke(
        cli,
        [
            "predict",
            "--data_path",
            str(minimal_instance),
            "--model_paths",
            str(exp_dir),
            "--device",
            "cpu",
            "-o",
            str(tmp_path / f"out_exp_{style}.slp"),
            *flags,
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert captured["export_dir"] == str(exp_dir)
    assert captured["bbox_vis_beta"] == pytest.approx(0.35)
    assert captured["probpose_threshold"] == pytest.approx(0.25)
    assert captured["chirality_view"] == expected_view
    assert captured["pose_nms_oks_threshold"] == pytest.approx(0.8)
    assert captured["pose_nms_box_iou"] == pytest.approx(0.55)


def test_build_predictor_forwards_five_flags_to_postprocess_config(
    minimal_instance_centered_instance_ckpt,
):
    """Predictor.from_model_paths applies all 5 postprocess flags cleanly."""
    from sleap_nn.inference.predictor import Predictor

    pred = Predictor.from_model_paths(
        [str(minimal_instance_centered_instance_ckpt)],
        device="cpu",
        bbox_vis_beta=0.4,
        probpose_threshold=0.3,
        chirality_view="positive",
        pose_nms_oks_threshold=0.7,
        pose_nms_box_iou=0.5,
    )
    ci_cfg = pred.layer.centered_instance_layer.postprocess_config
    assert ci_cfg.probpose_threshold == pytest.approx(0.3)
    assert ci_cfg.chirality_prior == "positive"
    assert ci_cfg.pose_nms_oks_threshold == pytest.approx(0.7)
    assert ci_cfg.pose_nms_box_iou == pytest.approx(0.5)
    assert pred.layer.chirality_prior == "positive"

    # Per-call override via _scoped_postprocess_layer leaves base predictor untouched.
    scoped = pred._scoped_postprocess_layer(
        probpose_threshold=0.6,
        chirality_view="negative",
        pose_nms_oks_threshold=0.9,
        pose_nms_box_iou=0.45,
    )
    assert (
        scoped.centered_instance_layer.postprocess_config.probpose_threshold
        == pytest.approx(0.6)
    )
    assert (
        scoped.centered_instance_layer.postprocess_config.chirality_prior == "negative"
    )
    assert scoped.chirality_prior == "negative"
    assert (
        scoped.centered_instance_layer.postprocess_config.pose_nms_oks_threshold
        == pytest.approx(0.9)
    )
    assert (
        scoped.centered_instance_layer.postprocess_config.pose_nms_box_iou
        == pytest.approx(0.45)
    )
    assert pred.layer.chirality_prior == "positive"

    # Omitting chirality_prior / chirality_view keeps TopDownLayer.chirality_prior as None
    # (no extra kwarg injected into stage 2), while CenteredInstanceLayer defaults to "auto".
    pred_default = Predictor.from_model_paths(
        [str(minimal_instance_centered_instance_ckpt)], device="cpu"
    )
    assert pred_default.layer.chirality_prior is None
    assert (
        pred_default.layer.centered_instance_layer.postprocess_config.chirality_prior
        == "auto"
    )


def test_predict_cli_chirality_view_omitted_defaults_to_none(
    tmp_path, monkeypatch, minimal_instance, minimal_instance_centered_instance_ckpt
):
    """Omitting --chirality-view / --chirality_view forwards None instead of 'auto'."""
    import sleap_io as sio

    import sleap_nn.inference.run as run_mod
    from sleap_nn.cli import cli

    captured = {}

    def fake_predict(source, **kwargs):
        captured.update(kwargs)
        return sio.Labels()

    monkeypatch.setattr(run_mod, "predict", fake_predict)
    res = CliRunner().invoke(
        cli,
        [
            "predict",
            "--data_path",
            str(minimal_instance),
            "--model_paths",
            str(minimal_instance_centered_instance_ckpt),
            "--device",
            "cpu",
            "-o",
            str(tmp_path / "out_default.slp"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["chirality_view"] is None


def test_export_to_tensorrt_opt_batch_size_validation(monkeypatch, tmp_path):
    """export_to_tensorrt validates opt_batch_size >= 1, min <= opt <= max, and
    opt_shape/opt_batch_size agreement."""
    import importlib.machinery
    import sys

    import sleap_nn.export.exporters.tensorrt_exporter as trt_mod

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__spec__ = importlib.machinery.ModuleSpec("tensorrt", None)
    fake_trt.__version__ = "11.5.0"
    fake_trt.BuilderFlag = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    def fake_export_onnx(model, save_path, *args, **kwargs):
        return save_path

    monkeypatch.setattr(trt_mod, "_export_tensorrt_onnx", fake_export_onnx)
    tiny = torch.nn.Conv2d(3, 2, 1)

    for bad_opt in (0, -3):
        with pytest.raises(ValueError, match="opt_batch_size must be >= 1"):
            export_to_tensorrt(
                tiny,
                tmp_path / "bad.trt",
                input_shape=(1, 3, 32, 32),
                precision="fp16",
                opt_batch_size=bad_opt,
                fp32_islands=None,
                verbose=False,
            )

    with pytest.raises(ValueError, match="min <= opt <= max"):
        export_to_tensorrt(
            tiny,
            tmp_path / "bad_hi.trt",
            input_shape=(1, 3, 32, 32),
            precision="fp16",
            min_shape=(1, 3, 32, 32),
            max_shape=(8, 3, 32, 32),
            opt_batch_size=16,
            fp32_islands=None,
            verbose=False,
        )

    with pytest.raises(ValueError, match="min <= opt <= max"):
        export_to_tensorrt(
            tiny,
            tmp_path / "bad_lo.trt",
            input_shape=(1, 3, 32, 32),
            precision="fp16",
            min_shape=(4, 3, 32, 32),
            max_shape=(16, 3, 32, 32),
            opt_batch_size=2,
            fp32_islands=None,
            verbose=False,
        )

    with pytest.raises(ValueError, match="Conflicting opt_shape"):
        export_to_tensorrt(
            tiny,
            tmp_path / "bad_conflict.trt",
            input_shape=(1, 3, 32, 32),
            precision="fp16",
            opt_shape=(4, 3, 32, 32),
            max_shape=(16, 3, 32, 32),
            opt_batch_size=8,
            fp32_islands=None,
            verbose=False,
        )

    info_matching: dict = {}
    export_to_tensorrt(
        tiny,
        tmp_path / "ok.trt",
        input_shape=(1, 3, 32, 32),
        precision="fp16",
        min_shape=(1, 3, 32, 32),
        opt_shape=(4, 3, 32, 32),
        max_shape=(16, 3, 32, 32),
        _build_info=info_matching,
        fp32_islands=None,
        verbose=False,
    )
    assert info_matching["opt_batch_size"] == 4


@requires_onnx
@requires_onnxruntime
def test_from_export_dir_centroid_plus_refined_pose_both_orders(
    tmp_path,
    minimal_instance_centroid_ckpt,
    minimal_instance_centered_instance_ckpt,
):
    """Predictor.from_export_dir composes [centroid_export, refined_pose_export]
    in either order into a TopDownLayer."""
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
    from sleap_nn.inference.layers.exported import ExportedCentroidLayer
    from sleap_nn.inference.layers.topdown import TopDownLayer
    from sleap_nn.inference.predictor import Predictor

    cent_exp = tmp_path / "cent_exp"
    pose_exp = tmp_path / "pose_exp"
    res_c = CliRunner().invoke(
        export_cmd,
        [str(minimal_instance_centroid_ckpt), "-o", str(cent_exp), "--format", "onnx"],
    )
    assert res_c.exit_code == 0, res_c.output
    res_p = CliRunner().invoke(
        export_cmd,
        [
            str(minimal_instance_centered_instance_ckpt),
            "-o",
            str(pose_exp),
            "--format",
            "onnx",
            "--peak-refinement",
            "window_soft_argmax",
        ],
    )
    assert res_p.exit_code == 0, res_p.output

    rng = np.random.default_rng(5)
    frames = rng.integers(0, 255, size=(2, 160, 160, 1), dtype=np.uint8)

    pred_ab = Predictor.from_export_dir(
        [cent_exp, pose_exp], runtime="onnx", device="cpu", peak_conf_threshold=0.0
    )
    pred_ba = Predictor.from_export_dir(
        [pose_exp, cent_exp], runtime="onnx", device="cpu", peak_conf_threshold=0.0
    )
    for pred in (pred_ab, pred_ba):
        assert isinstance(pred.layer, TopDownLayer)
        assert isinstance(pred.layer.centroid_layer, ExportedCentroidLayer)
        assert isinstance(pred.layer.centered_instance_layer, CenteredInstanceLayer)
        assert pred.layer.chirality_prior is None

    out_ab = pred_ab.predict(frames, make_labels=False)[0]
    out_ba = pred_ba.predict(frames, make_labels=False)[0]
    torch.testing.assert_close(
        out_ab.pred_keypoints, out_ba.pred_keypoints, equal_nan=True
    )

    # Per-call postprocess override skips ExportedCentroidLayer cleanly and applies to stage 2.
    out_high = pred_ab.predict(frames, make_labels=False, peak_threshold=0.9999)[0]
    assert torch.isnan(out_high.pred_keypoints).all()


@requires_onnx
@requires_onnxruntime
def test_run_predict_standalone_refined_peaks_peak_threshold_and_flip_test_guard(
    tmp_path,
    monkeypatch,
    minimal_instance_centered_instance_ckpt,
):
    """Standalone run.predict(export_dir=...) forwards peak_threshold to refined-peaks
    exports, and flip_test=True raises a clear ValueError."""
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.run import _is_refined_peaks_export, predict as run_predict

    pose_exp = tmp_path / "pose_refined"
    res = CliRunner().invoke(
        export_cmd,
        [
            str(minimal_instance_centered_instance_ckpt),
            "-o",
            str(pose_exp),
            "--format",
            "onnx",
            "--peak-refinement",
            "window_soft_argmax",
        ],
    )
    assert res.exit_code == 0, res.output
    assert _is_refined_peaks_export(pose_exp) is True

    seen_calls = []
    orig_from_export_dir = Predictor.from_export_dir.__func__

    @classmethod
    def spy_from_export_dir(cls, export_dir, **kwargs):
        seen_calls.append(dict(kwargs))
        return orig_from_export_dir(cls, export_dir, **kwargs)

    monkeypatch.setattr(Predictor, "from_export_dir", spy_from_export_dir)

    crops = np.zeros((2, 96, 96, 1), dtype=np.uint8)
    labels_high = run_predict(
        crops,
        export_dir=str(pose_exp),
        device="cpu",
        runtime="onnx",
        peak_threshold=0.9999,
    )
    assert seen_calls[-1]["peak_conf_threshold"] == pytest.approx(0.9999)
    for lf in labels_high.labeled_frames:
        for inst in lf.instances:
            assert np.isnan(inst.numpy()).all()

    labels_low = run_predict(
        crops,
        export_dir=str(pose_exp),
        device="cpu",
        runtime="onnx",
        peak_threshold=0.0,
    )
    assert seen_calls[-1]["peak_conf_threshold"] == pytest.approx(0.0)
    assert any(
        np.isfinite(inst.numpy()).any()
        for lf in labels_low.labeled_frames
        for inst in lf.instances
    )

    # flip_test=True with refined-peaks export raises a clear ValueError.
    with pytest.raises(ValueError, match="flip_test"):
        Predictor.from_model_paths([str(pose_exp)], device="cpu", flip_test=True)
