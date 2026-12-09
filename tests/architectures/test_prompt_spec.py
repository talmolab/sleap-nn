"""Config-driven spatial prompts: node/edge parsing, neighbours, inference wiring."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.prompt_adapter import (
    PromptAugConfig,
    PromptSpec,
    SpatialPromptAdapter,
    augment_neighbor_prompt_keypoints,
    augment_prompt_keypoints,
    check_named_points,
    normalize_prompt_mode,
    render_frame_neighbor_prompts,
    render_spatial_prompt,
    render_spatial_prompt_with_neighbors,
)
from sleap_nn.config.data_config import check_spatial_crop_options
from sleap_nn.config.model_config import (
    CenteredInstanceConfig,
    CenteredInstanceConfMapsConfig,
    PretrainedConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.data.oriented_crop import OrientedCropSpec, oriented_crop_affines_torch

EDGE = [["a", ["b", "c"]], "d"]


def test_build_parses_nodes_and_edges():
    spec = PromptSpec.build(["a", ["b", "b_alt"], "c", "d"], [EDGE])
    assert spec.nodes == (("a",), ("b", "b_alt"), ("c",), ("d",))
    assert spec.edges[0].start == ((0,), (1, 2)) and spec.edges[0].end == ((3,),)
    assert spec.channels == 5
    nbr = PromptSpec.build(["a", "b", "c", "d"], [EDGE], neighbors=True)
    assert nbr.channels == 10 and nbr.channels_per_instance == 5
    # An endpoint may use an alternative name of an entry.
    assert PromptSpec.build(["a", ["b", "b2"]], [["a", "b2"]]).edges[0].end == ((1,),)
    with pytest.raises(ValueError, match="not in prompt_nodes"):
        PromptSpec.build(["a", "b"], [["a", "z"]])
    with pytest.raises(ValueError, match="more than one"):
        PromptSpec.build(["a", ["a", "b"]])
    with pytest.raises(ValueError, match="at least one"):
        PromptSpec.build([])
    with pytest.raises(ValueError, match=r"\[start, end\]"):
        PromptSpec.build(["a", "b"], [["a", "b", "a"]])


def test_from_preprocessing_modes_and_errors():
    assert PromptSpec.from_preprocessing({"prompt_mode": None}) is None
    assert normalize_prompt_mode("kpt4") == "keypoints"
    assert normalize_prompt_mode("kpt4_nbr") == "keypoints_neighbors"
    with pytest.raises(ValueError, match="prompt_mode must be"):
        normalize_prompt_mode("points")
    pre = {"prompt_mode": "kpt4_nbr", "prompt_nodes": ["a", "b", "c", "d"]}
    pre["prompt_edges"] = [EDGE]
    assert PromptSpec.from_preprocessing(pre).channels == 10
    with pytest.raises(
        ValueError, match="needs data_config.preprocessing.prompt_nodes"
    ):
        PromptSpec.from_preprocessing({"prompt_mode": "kpt4"})
    with pytest.raises(ValueError, match="prompt_role_nodes is no longer supported"):
        PromptSpec.from_preprocessing(
            {"prompt_mode": "kpt4", "prompt_role_nodes": {"x": ["a"]}}
        )


def test_node_index_and_flip_idx():
    spec = PromptSpec.build([["a", "a2"], "l", "r", "d"])
    assert spec.node_index(["v/d", "a2", "v/l", "q"]).tolist() == [1, 2, -1, 0]
    assert spec.flip_idx([("v/l", "v/r")]).tolist() == [0, 2, 1, 3]
    assert spec.flip_idx([]).tolist() == [0, 1, 2, 3]


def test_edge_alternatives_need_every_member():
    """The midpoint alternative is used only when all its nodes are present."""
    spec = PromptSpec.build(["a", "b", "c", "d"], [EDGE])
    nan = float("nan")
    kpts = torch.tensor(
        [
            [[nan, nan], [20.0, 10.0], [20.0, 30.0], [60.0, 20.0]],
            [[nan, nan], [20.0, 10.0], [nan, nan], [60.0, 20.0]],
        ]
    )
    vis = torch.tensor([[0.0, 0.6, 0.8, 0.5], [0.0, 0.6, 0.0, 0.5]])
    out = render_spatial_prompt(kpts, vis, (40, 80), sigma=4.0, edges=spec.edges)
    # Midpoint (20, 20) -> (60, 20): weight sqrt(min(0.6, 0.8) * 0.5).
    assert float(out[0, 4, 20, 40]) == pytest.approx(np.sqrt(0.6 * 0.5), abs=1e-5)
    assert float(out[1, 4].abs().max()) == 0.0
    # Points only (no edges) -> one channel per node.
    assert render_spatial_prompt(kpts, vis, (40, 80)).shape == (2, 4, 40, 80)


def test_neighbor_channels():
    spec = PromptSpec.build(["a", "b", "c", "d"], [EDGE])
    k = torch.tensor([[[10.0, 10.0], [12, 8], [12, 12], [30, 10]]])
    v = torch.ones(1, 4)
    alone = render_spatial_prompt_with_neighbors(
        k, v, None, None, (32, 48), sigma=3.0, edges=spec.edges
    )
    assert alone.shape == (1, 10, 32, 48) and float(alone[:, 5:].abs().max()) == 0.0
    target = render_spatial_prompt(k, v, (32, 48), sigma=3.0, edges=spec.edges)
    torch.testing.assert_close(alone[:, :5], target)
    nk = torch.stack([k[0] + 10.0, k[0] + 20.0])[None]  # (1, 2, 4, 2)
    nv = torch.ones(1, 2, 4)
    out = render_spatial_prompt_with_neighbors(
        k, v, nk, nv, (32, 48), sigma=3.0, edges=spec.edges
    )
    each = render_spatial_prompt(nk[0], nv[0], (32, 48), sigma=3.0, edges=spec.edges)
    torch.testing.assert_close(out[0, 5:], each.amax(dim=0))


def test_frame_neighbor_prompts_same_frame_and_overlap_only():
    spec = PromptSpec.build(["a", "b", "c", "d"], [EDGE])
    boxes = torch.tensor(
        [
            [0.0, 0.0, 40.0, 40.0],
            [20.0, 0.0, 60.0, 40.0],  # overlaps box 0
            [200.0, 200.0, 240.0, 240.0],  # far away
            [0.0, 0.0, 40.0, 40.0],  # same place as box 0, other frame
        ]
    )
    k = torch.rand(4, 4, 2) * 40 + boxes[:, None, :2]
    M = torch.zeros(4, 2, 3)
    M[:, 0, 0] = M[:, 1, 1] = 1.0
    M[:, :, 2] = -boxes[:, :2]
    out = render_frame_neighbor_prompts(
        boxes,
        k,
        None,
        M,
        (48, 48),
        sigma=3.0,
        sample_inds=torch.tensor([0, 0, 0, 1]),
        edges=spec.edges,
    )
    assert out.shape == (4, 10, 48, 48)
    assert float(out[0, 5:].max()) > 0.5  # box 1 is its neighbour
    assert float(out[2, 5:].abs().max()) == 0.0  # no overlap
    assert float(out[3, 5:].abs().max()) == 0.0  # other frame


def test_augment_generic_point_count_and_mirror_swap():
    base = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 30.0]], np.float32)
    clean, vis = augment_prompt_keypoints(base, (64, 64), None, apply_aug=False)
    np.testing.assert_array_equal(clean, base)
    assert vis.tolist() == [1.0, 1.0, 1.0]
    cfg = PromptAugConfig(
        dropout_p=0.0,
        kpt_drop_p=0.0,
        jitter_sigma=0.0,
        jitter_tail_sigma=0.0,
        single_corrupt_p=1.0,
    )
    swapped = 0
    for seed in range(200):
        got, _ = augment_prompt_keypoints(
            base,
            (64, 64),
            np.random.default_rng(seed),
            aug_cfg=cfg,
            flip_idx=[0, 2, 1],
        )
        swapped += bool(np.allclose(got[1], base[2]) and np.allclose(got[2], base[1]))
    assert 20 < swapped < 120  # half of the corruptions of points 1 / 2
    nk, nv = augment_neighbor_prompt_keypoints(
        base[None] + 5.0, 3, (64, 64), None, apply_aug=False
    )
    assert nk.shape == (8, 3, 2) and nv[0].tolist() == [1.0, 1.0, 1.0]
    nk, nv = augment_neighbor_prompt_keypoints(None, 3, (64, 64), None)
    assert nk.shape == (8, 3, 2) and not nv.any()


def test_adapter_pads_a_target_only_prompt():
    adapter = SpatialPromptAdapter(in_channels=10, embed_dim=8, patch_size=4)
    with torch.no_grad():
        adapter.proj.weight.normal_()
    p5 = torch.rand(2, 5, 16, 16)
    p10 = torch.cat([p5, torch.zeros(2, 5, 16, 16)], dim=1)
    torch.testing.assert_close(adapter(p5), adapter(p10))


def _config(**pre):
    cfg = OmegaConf.structured(TrainingJobConfig())
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = PretrainedConfig()
    cfg.model_config.head_configs.centered_instance = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(part_names=["a", "b", "c", "d"])
    )
    cfg.data_config.preprocessing.crop_pipeline = "warp"
    cfg.data_config.preprocessing.crop_mode = "bbox"
    for k, v in pre.items():
        cfg.data_config.preprocessing[k] = v
    return cfg


def test_check_spatial_crop_options():
    check_spatial_crop_options(_config())  # nothing set
    pre = dict(prompt_mode="keypoints", prompt_nodes=["a", "b", "c", "d"])
    pre["prompt_edges"] = [EDGE]
    cfg = _config(**pre)
    with pytest.raises(ValueError, match="prompt_channels: 5"):
        check_spatial_crop_options(cfg)
    cfg.model_config.backbone_config.pretrained.prompt_channels = 5
    check_spatial_crop_options(cfg)
    cfg.data_config.preprocessing.crop_pipeline = "legacy"
    with pytest.raises(ValueError, match="crop_pipeline: warp"):
        check_spatial_crop_options(cfg)
    with pytest.raises(ValueError, match="prompt_nodes"):
        check_spatial_crop_options(_config(prompt_mode="kpt4_nbr"))
    cfg = _config()
    cfg.model_config.backbone_config.pretrained.prompt_channels = 5
    with pytest.raises(ValueError, match="prompt_mode is not set"):
        check_spatial_crop_options(cfg)
    with pytest.raises(ValueError, match="oriented_crop_anterior_indices"):
        check_spatial_crop_options(_config(oriented_crop=True))


def test_inference_layer_oriented_neighbor_prompts_and_fallback(tmp_path: Path):
    """Detector points are reordered by name; fallback crops get no prompt."""
    from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
    from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
    from sleap_nn.inference.layers.topdown import TopDownLayer
    from sleap_nn.inference.predictor import _attach_keypoint_crop_options
    from tests.architectures.test_spatial_prompt_adapter import (
        _FakeBBoxStage1,
        _make_prompted_lm,
        _tiny_dinov3_dir,
    )

    lm = _make_prompted_lm(_tiny_dinov3_dir(tmp_path), prompt_channels=10).eval()
    ci = CenteredInstanceLayer(
        backend=TorchBackend(model=lm, device="cpu"),
        output_stride=4,
        max_stride=32,
        preprocess_config=PreprocessConfig(),
        postprocess_config=PostprocessConfig(peak_threshold=-1e9),
    )
    # The detector predicts [d, x, b, c, a]: prompts/axis need a, b, c, d.
    det_names = ["d", "x", "b", "c", "a"]
    boxes = torch.tensor(
        [[[20.0, 20.0, 120.0, 90.0], [60.0, 40.0, 160.0, 110.0]]]
    )  # overlapping
    pts = {
        "a": [[110.0, 55.0], [150.0, 75.0]],
        "b": [[95.0, 45.0], [135.0, 65.0]],
        "c": [[95.0, 65.0], [135.0, 85.0]],
        "d": [[30.0, 55.0], [70.0, 75.0]],
        "x": [[60.0, 55.0], [100.0, 75.0]],
    }
    kpts = torch.tensor([[pts[n][i] for n in det_names] for i in range(2)])[None]
    vis = torch.ones(1, 2, 5)
    cfg = OmegaConf.create(
        {
            "data_config": {
                "preprocessing": {
                    "prompt_mode": "keypoints_neighbors",
                    "prompt_nodes": ["a", "b", "c", "d"],
                    "prompt_edges": [EDGE],
                    "oriented_crop": True,
                    "oriented_crop_anterior_indices": ["a", ["b", "c"]],
                    "oriented_crop_anterior_scales": [1.0, 1.3],
                    "oriented_crop_posterior_indices": ["d"],
                }
            }
        }
    )
    td = TopDownLayer(
        centroid_layer=_FakeBBoxStage1(kpts, vis, boxes=boxes),
        centered_instance_layer=ci,
        crop_size=(64, 64),
    )
    detector = SimpleNamespace(skeletons=[sio.Skeleton(nodes=det_names)])
    _attach_keypoint_crop_options(td, cfg, detector)
    assert td.prompt_point_idx.tolist() == [4, 2, 3, 0]
    assert td.oriented_point_idx.tolist() == [4, 2, 3, 0]

    seen = {}
    orig = td._predict_crops

    def spy(crops, valid_mask, prompts=None):
        seen["prompts"] = prompts
        return orig(crops, valid_mask, prompts=prompts)

    td._predict_crops = spy
    img = np.random.default_rng(0).integers(0, 255, (180, 200, 3), dtype=np.uint8)
    out = td.predict(img)
    p = seen["prompts"]
    assert p.shape == (2, 10, 64, 64)
    assert float(p[:, :5].max()) > 0.5 and float(p[:, 5:].max()) > 0.1
    assert torch.isfinite(out.pred_keypoints).all()

    # The prompt equals the one drawn from the name-ordered points.
    ordered = kpts[0][:, [4, 2, 3, 0]]
    M, _, fb, _ = oriented_crop_affines_torch(
        boxes[0], ordered, vis[0, :, :4], (64, 64), td.oriented_crop
    )
    assert not fb.any()
    ref = render_frame_neighbor_prompts(
        boxes[0],
        ordered,
        vis[0, :, :4],
        M,
        (64, 64),
        sigma=ci.prompt_sigma,
        sample_inds=torch.zeros(2, dtype=torch.long),
        edges=td.prompt_spec.edges,
    )
    torch.testing.assert_close(p, ref, atol=1e-5, rtol=0)

    # A crop whose axis cannot be found falls back and gets an all-zero prompt.
    kpts_fb = kpts.clone()
    kpts_fb[0, 1, 0] = float("nan")  # instance 1 loses its back point (d)
    td.centroid_layer = _FakeBBoxStage1(kpts_fb, vis, boxes=boxes)
    td.predict(img)
    p = seen["prompts"]
    assert float(p[1].abs().max()) == 0.0 and float(p[0, :5].max()) > 0.5


def test_spec_types():
    assert isinstance(
        OrientedCropSpec.build(["a"], ["b"]).node_index(["a", "b"]), np.ndarray
    )


def _two_instance_labels(tmp_path: Path):
    import cv2

    img_path = tmp_path / "frame0.png"
    cv2.imwrite(str(img_path), np.full((200, 200, 3), 90, dtype=np.uint8))
    sk = sio.Skeleton(nodes=["a", "b", "c", "d"], symmetries=[("b", "c")])
    inst = [
        sio.Instance.from_numpy(
            np.array([[90, 60], [80, 50], [80, 70], [40, 60]], np.float32) + off,
            skeleton=sk,
        )
        for off in (0.0, 25.0)
    ]
    vid = sio.Video.from_filename([str(img_path)])
    lf = sio.LabeledFrame(video=vid, frame_idx=0, instances=inst)
    return sio.Labels(labeled_frames=[lf], videos=[vid], skeletons=[sk]), sk


def test_warp_dataset_neighbor_prompts_and_training_render(tmp_path: Path):
    from sleap_nn.config.model_config import CenteredInstanceConfMapsConfig
    from sleap_nn.data.instance_cropping import BBoxCropSpec
    from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset
    from sleap_nn.training.lightning_modules import (
        TopDownCenteredInstanceLightningModule as TopDown,
    )

    labels, sk = _two_instance_labels(tmp_path)
    spec = PromptSpec.build(["a", "b", "c", "d"], [EDGE], neighbors=True)
    head = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )

    def make(apply_aug, aug):
        return WarpCenteredInstanceDataset(
            labels=[labels],
            crop_size=64,
            confmap_head_config=head,
            max_stride=16,
            bbox_crop=BBoxCropSpec(aspect="square", padding=0.5),
            apply_aug=apply_aug,
            gpu_confmaps=True,
            prompt_spec=spec,
            prompt_aug=aug,
        )

    val = make(False, None)[0]
    assert val["prompt_kpts"].shape == (4, 2)
    assert val["neighbor_prompt_kpts"].shape == (8, 4, 2)
    assert val["neighbor_prompt_vis"][0].gt(0).any()  # the other instance
    assert not val["neighbor_prompt_vis"][1:].any()

    # A dropped target prompt drops the neighbours too (an all-zero prompt).
    dropped = make(True, PromptAugConfig(dropout_p=1.0, neighbor_dropout_p=0.0))[0]
    assert not dropped["prompt_vis"].any() and not dropped["neighbor_prompt_vis"].any()

    # The module draws target + neighbour channels from a collated batch.
    module = SimpleNamespace(
        model=SimpleNamespace(
            backbone=SimpleNamespace(
                prompt_channels=10, prompt_sigma=4.0, prompt_vis_power=1.0
            )
        ),
        prompt_spec=spec,
        _prompt_vis_power=1.0,
    )
    batch = {
        k: val[k][None]
        for k in (
            "prompt_kpts",
            "prompt_vis",
            "neighbor_prompt_kpts",
            "neighbor_prompt_vis",
        )
    }
    X = torch.zeros(1, 3, 64, 64)
    got = TopDown._prompt_from_batch(module, batch, X)
    ref = render_spatial_prompt_with_neighbors(
        batch["prompt_kpts"],
        batch["prompt_vis"],
        batch["neighbor_prompt_kpts"],
        batch["neighbor_prompt_vis"],
        (64, 64),
        sigma=4.0,
        edges=spec.edges,
    )
    torch.testing.assert_close(got, ref)
    assert float(got[0, 5:].max()) > 0.5


def test_ten_channel_prompted_onnx_export(tmp_path: Path):
    """A neighbour-prompt (10-channel) model exports a two-input graph (opset 17)."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.wrappers.network import PromptedNetworkONNXWrapper
    from tests.architectures.test_spatial_prompt_adapter import (
        _make_prompted_lm,
        _tiny_dinov3_dir,
    )

    lm = _make_prompted_lm(_tiny_dinov3_dir(tmp_path), prompt_channels=10).eval()
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.2)
    wrapper = PromptedNetworkONNXWrapper(
        lm.model, head_names=["CenteredInstanceConfmapsHead"]
    ).eval()
    path = export_to_onnx(
        wrapper,
        tmp_path / "model.onnx",
        input_shape=(1, 3, 64, 64),
        input_dtype=torch.float32,
        output_names=["CenteredInstanceConfmapsHead"],
        extra_inputs={"prompt_maps": ((1, 10, 64, 64), torch.float32)},
        opset_version=17,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    img = torch.rand(2, 3, 64, 64) * 255
    prompt = torch.rand(2, 10, 64, 64)
    with torch.no_grad():
        ref = wrapper(img, prompt)["CenteredInstanceConfmapsHead"].numpy()
    (got,) = session.run(None, {"image": img.numpy(), "prompt_maps": prompt.numpy()})
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        no_nbr = wrapper(
            img, torch.cat([prompt[:, :5], torch.zeros_like(prompt[:, 5:])], 1)
        )
    assert (
        float(np.abs(no_nbr["CenteredInstanceConfmapsHead"].numpy() - ref).max()) > 1e-4
    )


def test_nodes_by_index():
    names = ["a", "b", "c", "d"]
    by_name = PromptSpec.build(names, [EDGE])
    assert PromptSpec.build([0, 1, 2, 3], [[[0, [1, 2]], 3]]).bind(names) == by_name
    assert PromptSpec.build([0, 1, 2, 3], [EDGE], part_names=names) == by_name
    with pytest.raises(ValueError, match="bind"):
        PromptSpec.build([0, 1, 2, 3]).node_index(names)
    with pytest.raises(ValueError, match="not in prompt_nodes"):
        PromptSpec.build([0, 1], [["a", "b"]])  # names vs indices without part_names
    with pytest.raises(ValueError, match="out of range"):
        PromptSpec.build([9], part_names=names)


def _former_line_channel(kpts, vis, hw, sigma):
    """The earlier fixed line channel, by position: from point 0 (else the midpoint
    of points 1 and 2 when both are present) to point 3."""
    H, W = hw
    valid = torch.isfinite(kpts).all(-1) & (vis > 0)
    w = torch.where(valid, vis.clamp(0, 1), torch.zeros_like(vis))
    xy = torch.where(valid[..., None], kpts, torch.zeros_like(kpts))
    has_mid_pair = valid[:, 1] & valid[:, 2]
    mid = 0.5 * (xy[:, 1] + xy[:, 2])
    a = torch.where(valid[:, 0, None], xy[:, 0], mid)
    a_w = torch.where(
        valid[:, 0],
        w[:, 0],
        torch.where(has_mid_pair, torch.minimum(w[:, 1], w[:, 2]), 0.0),
    )
    w_line = torch.sqrt((a_w * w[:, 3]).clamp_min(0.0))
    ab = xy[:, 3] - a
    ab_sq = (ab * ab).sum(-1).clamp_min(1e-6)
    xs, ys = torch.arange(W, dtype=torch.float32), torch.arange(H, dtype=torch.float32)
    ap_x = xs[None, None, :] - a[:, 0:1, None]
    ap_y = ys[None, :, None] - a[:, 1:2, None]
    t = (
        (ap_x * ab[:, 0:1, None] + ap_y * ab[:, 1:2, None]) / ab_sq[:, None, None]
    ).clamp(0, 1)
    rx, ry = ap_x - t * ab[:, 0:1, None], ap_y - t * ab[:, 1:2, None]
    return w_line[:, None, None] * torch.exp((rx * rx + ry * ry) * (-0.5 / sigma**2))


def test_config_values_reproduce_the_former_line_channel():
    spec = PromptSpec.build(["a", "b", "c", "d"], [EDGE])
    g = torch.Generator().manual_seed(0)
    k = torch.rand(500, 4, 2, generator=g) * 80 - 10
    k[torch.rand(500, 4, generator=g) < 0.3] = float("nan")
    v = torch.rand(500, 4, generator=g)
    v[torch.rand(500, 4, generator=g) < 0.1] = 0.0
    got = render_spatial_prompt(k, v, (48, 64), sigma=6.0, edges=spec.edges)
    assert torch.equal(got[:, 4], _former_line_channel(k, v, (48, 64), 6.0))


def test_check_named_points_rejects_names_no_skeleton_has():
    from loguru import logger

    skeletons = [["a", "b", "view/c"], ["a", "x"]]
    # Exact names, "view/node" short names and alternatives all count.
    check_named_points(skeletons, [("a",), ("c",), ("zz", "x")], "prompt_nodes")
    with pytest.raises(ValueError, match=r"prompt_nodes: 'zz', \['yy', 'qq'\] match"):
        check_named_points(skeletons, [("a",), ("zz",), ("yy", "qq")], "prompt_nodes")

    # A name only some files have is allowed and logged.
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        check_named_points(skeletons, [("a",), ("b",)], "prompt_nodes")
    finally:
        logger.remove(sink)
    assert any("'b' (1 of 2)" in m for m in messages)


def test_warp_dataset_refuses_unknown_prompt_nodes(tmp_path: Path):
    from sleap_nn.config.model_config import CenteredInstanceConfMapsConfig
    from sleap_nn.data.instance_cropping import BBoxCropSpec
    from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset

    labels, sk = _two_instance_labels(tmp_path)
    head = OmegaConf.structured(
        CenteredInstanceConfMapsConfig(
            part_names=list(sk.node_names), sigma=2.0, output_stride=4
        )
    )
    with pytest.raises(ValueError, match="prompt_nodes: 'zz', 'yy' match"):
        WarpCenteredInstanceDataset(
            labels=[labels],
            crop_size=64,
            confmap_head_config=head,
            max_stride=16,
            bbox_crop=BBoxCropSpec(aspect="square", padding=0.5),
            gpu_confmaps=True,
            prompt_spec=PromptSpec.build(["a", "zz", "yy"]),
        )


def test_no_keypoint_stage_1_is_logged():
    """GT boxes or a keypoint-less box detector: one warning, then fallbacks."""
    from loguru import logger

    from sleap_nn.inference.predictor import _attach_keypoint_crop_options

    pre = {
        "prompt_mode": "keypoints",
        "prompt_nodes": ["a", "b", "c", "d"],
        "oriented_crop": True,
        "oriented_crop_anterior_indices": ["a"],
        "oriented_crop_posterior_indices": ["d"],
    }
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        for detector in (None, SimpleNamespace(skeletons=[])):
            layer = SimpleNamespace()
            cfg = OmegaConf.create({"data_config": {"preprocessing": pre}})
            _attach_keypoint_crop_options(layer, cfg, detector)
            assert layer.prompt_spec is not None and layer.oriented_crop is not None
        layer = SimpleNamespace()
        plain = OmegaConf.create({"data_config": {"preprocessing": {}}})
        _attach_keypoint_crop_options(layer, plain, None)
    finally:
        logger.remove(sink)
    hits = [m for m in messages if "predicts no keypoints" in m]
    assert len(hits) == 2
    assert "axis-aligned fallback" in hits[0] and "prompt is empty" in hits[0]


def test_prefixed_crop_nodes_match_unprefixed_detector():
    """Prefixed crop prompts and oriented-crop anchors match an unprefixed stage-1 detector."""
    from sleap_nn.architectures.prompt_adapter import resolve_named_points
    from sleap_nn.inference.predictor import _attach_keypoint_crop_options

    # Default resolve_named_points preserves strict prefix matching (training safety).
    strict = resolve_named_points(["a", "b", "c", "d"], [("shared/a",), ("shared/d",)])
    assert strict.tolist() == [-1, -1]

    # With match_short_query=True, prefixed queries fall back to unprefixed skeleton nodes.
    relaxed = resolve_named_points(
        ["a", "b", "c", "d"],
        [("shared/a",), ("shared/d",)],
        match_short_query=True,
    )
    assert relaxed.tolist() == [0, 3]

    # Exact prefixed match always wins over an unprefixed node of the same short name.
    exact_wins = resolve_named_points(
        ["a", "shared/a"], [("shared/a",)], match_short_query=True
    )
    assert exact_wins.tolist() == [1]

    # Never cross-match across two different prefixes.
    cross_prefix = resolve_named_points(
        ["other/a", "other/d"],
        [("shared/a",), ("shared/d",)],
        match_short_query=True,
    )
    assert cross_prefix.tolist() == [-1, -1]

    # End-to-end _attach_keypoint_crop_options with prefixed stage-2 + unprefixed stage-1.
    pre = {
        "prompt_mode": "keypoints_neighbors",
        "prompt_nodes": ["shared/a", "shared/b", "shared/c", "shared/d"],
        "prompt_edges": [[["shared/a", ["shared/b", "shared/c"]], "shared/d"]],
        "oriented_crop": True,
        "oriented_crop_anterior_indices": ["shared/a", ["shared/b", "shared/c"]],
        "oriented_crop_posterior_indices": ["shared/d"],
    }
    cfg = OmegaConf.create({"data_config": {"preprocessing": pre}})
    detector = SimpleNamespace(
        skeletons=[SimpleNamespace(node_names=["a", "b", "c", "d"])]
    )
    layer = SimpleNamespace()
    _attach_keypoint_crop_options(layer, cfg, detector)
    assert layer.prompt_point_idx.tolist() == [0, 1, 2, 3]
    assert layer.oriented_point_idx.tolist() == [0, 1, 2, 3]
