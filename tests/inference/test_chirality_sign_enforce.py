"""Tests for post-hoc 2D chirality sign enforcement (--chirality-sign-enforce)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import sleap_io as sio
import torch
from loguru import logger
from omegaconf import OmegaConf

from sleap_nn.architectures.probpose import enforce_chirality_sign_torch
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.node_filter import remap_chirality_head_config
from sleap_nn.inference.predictor import (
    _attach_chirality_geometry_from_skeleton,
    _bilateral_side,
    _load_export_chirality_cfg,
    _resolve_chirality_geometry,
    _resolve_chirality_geometry_from_skeleton,
)


class _MockBackend:
    """Refined-peaks backend emitting one fixed positive-handedness instance."""

    outputs_refined_peaks = True
    does_baked_postproc = True
    device = "cpu"
    dtype = torch.float32
    runtime = "mock"
    input_channels = 3

    def to(self, device=None, dtype=None):
        """Return self (no device moves)."""
        return self

    def warmup(self, input_shape):
        """No-op warmup."""

    def __call__(self, x):
        """Return fixed refined peaks for every crop."""
        peaks = torch.tensor(
            [[[32.0, 10.0], [42.0, 20.0], [22.0, 20.0], [32.0, 50.0]]],
            dtype=torch.float32,
        ).expand(x.shape[0], -1, -1)
        vals = torch.tensor([[0.9, 0.8, 0.7, 0.95]]).expand(x.shape[0], -1)
        return {"peaks_px": peaks, "peak_vals": vals}


def test_enforce_chirality_sign_torch_swaps_only_contradicting_instances():
    """Only instances whose 2D handedness contradicts the target are swapped."""
    # Image coords (y down): nose=(32, 10), tail_base=(32, 50) -> u = (0, -40).
    # Instance 0: left_ear=(42, 20), right_ear=(22, 20) -> v=(+20, 0), u x v = +800 > 0 (bottom view).
    # Instance 1: left_ear=(22, 20), right_ear=(42, 20) -> v=(-20, 0), u x v = -800 < 0 (top view).
    flip_idx = torch.tensor([0, 2, 1, 3], dtype=torch.long)
    peaks = torch.tensor(
        [
            [
                [[32.0, 10.0], [42.0, 20.0], [22.0, 20.0], [32.0, 50.0]],
                [[32.0, 10.0], [22.0, 20.0], [42.0, 20.0], [32.0, 50.0]],
            ]
        ],
        dtype=torch.float32,
    )
    vals = torch.tensor([[[0.9, 0.8, 0.7, 0.95], [0.9, 0.6, 0.5, 0.95]]])
    pp = torch.zeros((1, 2, 4, 3), dtype=torch.float32)
    pp[0, 0, 1, 1] = 0.2
    pp[0, 0, 2, 1] = 0.9
    vis = torch.tensor([[[True, False, True, True], [True, True, False, True]]])

    # Target "negative" (top view): swaps instance 0 (positive -> negative), leaves instance 1 intact.
    p_top, v_top, pp_top, vis_top = enforce_chirality_sign_torch(
        peaks,
        0,
        3,
        [(1, 2)],
        flip_idx,
        "negative",
        vals=vals,
        probpose=pp,
        point_visible=vis,
    )
    assert float(p_top[0, 0, 1, 0]) == 22.0 and float(p_top[0, 0, 2, 0]) == 42.0
    assert abs(float(v_top[0, 0, 1]) - 0.7) < 1e-5
    assert abs(float(v_top[0, 0, 2]) - 0.8) < 1e-5
    assert abs(float(pp_top[0, 0, 1, 1]) - 0.9) < 1e-5
    assert abs(float(pp_top[0, 0, 2, 1]) - 0.2) < 1e-5
    assert bool(vis_top[0, 0, 1]) is True and bool(vis_top[0, 0, 2]) is False
    assert torch.allclose(p_top[0, 1], peaks[0, 1])

    # Target "positive" (bottom view): leaves instance 0 intact, swaps instance 1.
    p_bot, _, _, _ = enforce_chirality_sign_torch(
        peaks, 0, 3, [(1, 2)], flip_idx, "positive"
    )
    assert torch.allclose(p_bot[0, 0], peaks[0, 0])
    assert float(p_bot[0, 1, 1, 0]) == 42.0 and float(p_bot[0, 1, 2, 0]) == 22.0


def test_resolve_chirality_geometry_prefixed_and_stripped():
    """Geometry resolves for ``<prefix>/<node>`` and prefix-stripped skeletons."""
    # Merged skeleton with ``<prefix>/<node>`` names: the axis resolves from the
    # unambiguous ``*/nose`` / ``*/tail_base`` leaves, and the inferred pairs
    # prefer the anterior node's namespace over another group's symmetries.
    names = [
        "body/nose",
        "body/right_ear",
        "body/left_ear",
        "body/tail_base",
        "other/left_paw",
        "other/right_paw",
    ]
    skel = sio.Skeleton(
        nodes=list(names),
        symmetries=[
            ("body/right_ear", "body/left_ear"),
            ("other/left_paw", "other/right_paw"),
        ],
    )
    assets = SimpleNamespace(skeletons=[skel], confmap_config=None)
    flip_idx, ant, post, pairs = _resolve_chirality_geometry(assets, names)
    assert flip_idx.tolist() == [0, 2, 1, 3, 5, 4]
    assert ant == 0 and post == 3
    assert pairs == [(2, 1)]

    # Stripped names (e.g. --node-prefix body/ --strip-prefix): a configured
    # prefixed name still resolves to its stripped node.
    stripped = ["nose", "left_ear", "right_ear", "tail_base"]
    skel_s = sio.Skeleton(
        nodes=list(stripped),
        symmetries=[("left_ear", "right_ear")],
    )
    cm_cfg = SimpleNamespace(
        chirality_anterior_node="body/nose",
        chirality_posterior_node="body/tail_base",
        chirality_bilateral_pairs=None,
    )
    flip_s, ant_s, post_s, pairs_s = _resolve_chirality_geometry_from_skeleton(
        skel_s, stripped, cm_cfg=cm_cfg
    )
    assert flip_s.tolist() == [0, 2, 1, 3]
    assert ant_s == 0 and post_s == 3
    assert pairs_s == [(1, 2)]


def test_resolve_chirality_geometry_ambiguous_leaf_fallback():
    """An ambiguous ``*/nose`` leaf fallback resolves to nothing."""
    # Two groups each with a ``nose``: the leaf fallback is ambiguous -> None.
    names = ["a/nose", "a/tail_base", "b/nose", "b/tail_base"]
    skel = sio.Skeleton(nodes=list(names))
    _, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(skel, names)
    assert ant is None and post is None and pairs is None


def test_resolve_chirality_geometry_honors_config_first():
    """Configured axis nodes and pairs (names or indices) win over fallbacks."""
    names = ["head", "left_ear", "right_ear", "tail_base", "nose", "rump"]
    skel = sio.Skeleton(nodes=list(names), symmetries=[("left_ear", "right_ear")])
    # Names override the generic ``nose`` / ``tail_base`` fallbacks.
    cm_cfg = SimpleNamespace(
        chirality_anterior_node="head",
        chirality_posterior_node="rump",
        chirality_bilateral_pairs=[["right_ear", "left_ear"]],
    )
    _, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(
        skel, names, cm_cfg=cm_cfg
    )
    assert (ant, post, pairs) == (0, 5, [(2, 1)])

    # Integer indices into part_names, as a DictConfig head config.
    cm_dict = OmegaConf.create(
        {
            "chirality_anterior_node": 0,
            "chirality_posterior_node": 5,
            "chirality_bilateral_pairs": [[1, 2]],
        }
    )
    _, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(
        skel, names, cm_cfg=cm_dict
    )
    assert (ant, post, pairs) == (0, 5, [(1, 2)])


def test_resolve_chirality_geometry_rejects_bool_and_out_of_range():
    """Bool and out-of-range configured indices are rejected with a warning."""
    names = ["nose", "left_ear", "right_ear", "tail_base"]
    skel = sio.Skeleton(nodes=list(names), symmetries=[("left_ear", "right_ear")])
    messages = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        cm_cfg = SimpleNamespace(
            chirality_anterior_node=True,
            chirality_posterior_node=99,
            chirality_bilateral_pairs=[[False, 2], [1, 7], [-1, 2]],
        )
        _, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(
            skel, names, cm_cfg=cm_cfg
        )
    finally:
        logger.remove(sink)
    # Invalid configured axis nodes are ignored; the generic leaves resolve.
    assert ant == 0 and post == 3
    # No valid configured pair survives (bool / out of range rejected).
    assert pairs is None
    assert any("True" in m for m in messages)
    assert any("out of range" in m for m in messages)


@pytest.mark.parametrize(
    "name,side",
    [
        ("left_ear", "left"),
        ("right_ear", "right"),
        ("L_ear", "left"),
        ("R_ear", "right"),
        ("l_wing", "left"),
        ("r-wing", "right"),
        ("earL", "left"),
        ("earR", "right"),
        ("LeftEar", "left"),
        ("forepaw_r", "right"),
        ("body/hind paw L", "left"),
        ("tail", None),
        ("ear", None),
        ("shoulder", None),
        ("brightness", None),
        ("earl", None),
        ("nose", None),
        ("hl", None),
    ],
)
def test_bilateral_side_tokens(name, side):
    """Left/right sides are read from whole leaf-name tokens only."""
    assert _bilateral_side(name) == side


def test_inferred_pairs_from_prefix_side_tokens():
    """Inferred pairs handle ``L_``/``R_`` prefixes and skip non-L/R symmetries."""
    names = ["nose", "R_ear", "L_ear", "tail_base", "tail", "shoulder"]
    skel = sio.Skeleton(
        nodes=list(names),
        symmetries=[("R_ear", "L_ear"), ("tail", "shoulder")],
    )
    _, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(skel, names)
    assert (ant, post) == (0, 3)
    # (left, right) order; the non-L/R symmetry is not a bilateral pair.
    assert pairs == [(2, 1)]


def test_enforce_chirality_sign_torch_noop_cases():
    """Empty, non-finite, degenerate and ambiguous inputs are left unchanged."""
    flip_idx = torch.tensor([0, 2, 1, 3], dtype=torch.long)
    # Instance with positive handedness (would be swapped for "negative").
    base = torch.tensor(
        [[[[32.0, 10.0], [42.0, 20.0], [22.0, 20.0], [32.0, 50.0]]]],
        dtype=torch.float32,
    )

    def run(peaks, fi=flip_idx):
        vals = torch.ones(peaks.shape[:3])
        vis = torch.ones(peaks.shape[:3], dtype=torch.bool)
        return enforce_chirality_sign_torch(
            peaks, 0, 3, [(1, 2)], fi, "negative", vals=vals, point_visible=vis
        )

    # Sanity: the base instance is swapped.
    assert float(run(base)[0][0, 0, 1, 0]) == 22.0

    # Empty batch.
    empty = torch.zeros((0, 1, 4, 2))
    p, v, pp, vis = run(empty)
    assert p.shape == (0, 1, 4, 2) and v.shape == (0, 1, 4) and vis.shape == (0, 1, 4)
    assert pp is None

    # NaN anterior node: axis undefined -> unchanged.
    nan_ax = base.clone()
    nan_ax[0, 0, 0] = float("nan")
    p, _, _, _ = run(nan_ax)
    assert torch.equal(torch.isnan(p), torch.isnan(nan_ax))
    assert torch.allclose(
        torch.nan_to_num(p, nan=-1.0), torch.nan_to_num(nan_ax, nan=-1.0)
    )

    # NaN in a bilateral node: no finite pair -> unchanged.
    nan_pair = base.clone()
    nan_pair[0, 0, 2] = float("nan")
    p, _, _, _ = run(nan_pair)
    assert torch.allclose(
        torch.nan_to_num(p, nan=-1.0), torch.nan_to_num(nan_pair, nan=-1.0)
    )

    # Degenerate axis (|u| <= 1 px) -> unchanged.
    short_axis = base.clone()
    short_axis[0, 0, 3] = torch.tensor([32.5, 10.5])
    p, _, _, _ = run(short_axis)
    assert torch.equal(p, short_axis)

    # Nearly collinear L/R vector (|mean sin| <= sin_min) -> unchanged.
    collinear = base.clone()
    collinear[0, 0, 1] = torch.tensor([32.5, 20.0])
    collinear[0, 0, 2] = torch.tensor([32.0, 40.0])
    p, _, _, _ = run(collinear)
    assert torch.equal(p, collinear)

    # flip_idx with the wrong number of entries -> unchanged.
    p, _, _, _ = run(base, fi=torch.tensor([0, 2, 1], dtype=torch.long))
    assert torch.equal(p, base)


def _write_export_dir(tmp_path, cm_extra):
    from sleap_io.io.skeleton import SkeletonYAMLEncoder
    import yaml

    names = ["body/nose", "body/left_ear", "body/right_ear", "body/tail_base", "x/a"]
    skel = sio.Skeleton(
        nodes=list(names),
        symmetries=[("body/left_ear", "body/right_ear")],
    )
    encoded = yaml.safe_load(SkeletonYAMLEncoder().encode([skel]))
    ((sk_name, entry),) = encoded.items()
    entry["name"] = sk_name
    cfg = {
        "data_config": {"skeletons": [entry]},
        "model_config": {
            "head_configs": {
                "centered_instance": {
                    "confmaps": {"part_names": list(names), **cm_extra}
                }
            }
        },
    }
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    OmegaConf.save(OmegaConf.create(cfg), export_dir / "training_config.yaml")
    return export_dir, skel


def test_load_export_chirality_cfg_and_attach(tmp_path):
    """An export's head config drives the geometry, remapped by a node filter."""
    # Indices into part_names: anterior=body/tail_base, posterior=body/nose
    # (reversed on purpose so the config visibly wins over the fallbacks).
    export_dir, skel = _write_export_dir(
        tmp_path,
        {
            "chirality_anterior_node": 3,
            "chirality_posterior_node": 0,
            "chirality_bilateral_pairs": [[1, 2]],
        },
    )
    cm_cfg, ch_names = _load_export_chirality_cfg(export_dir, "centered_instance")
    assert ch_names == [
        "body/nose",
        "body/left_ear",
        "body/right_ear",
        "body/tail_base",
        "x/a",
    ]
    assert cm_cfg.chirality_anterior_node == 3

    layer = CenteredInstanceLayer(backend=_MockBackend(), output_stride=1)
    _attach_chirality_geometry_from_skeleton(
        layer, skel, cm_cfg=cm_cfg, channel_names=ch_names
    )
    layer.ensure_chirality_geometry()  # deferred until enforcement is on
    assert layer.chirality_anterior_idx == 3
    assert layer.chirality_posterior_idx == 0
    assert layer.chirality_bilateral_pairs == [(1, 2)]

    # With a node filter (keep body/*, strip the prefix) the index references
    # are rewritten for the kept, renamed channels.
    from sleap_nn.inference.node_filter import NodeSelection

    cm_f, names_f = _load_export_chirality_cfg(
        export_dir,
        "centered_instance",
        node_filter=NodeSelection(prefixes=("body/",)),
        strip_prefix=True,
    )
    assert names_f == ["nose", "left_ear", "right_ear", "tail_base"]
    assert cm_f.chirality_anterior_node == "tail_base"
    assert cm_f.chirality_posterior_node == "nose"
    assert OmegaConf.to_container(cm_f.chirality_bilateral_pairs) == [
        ["left_ear", "right_ear"]
    ]
    skel_f = sio.Skeleton(nodes=list(names_f), symmetries=[("left_ear", "right_ear")])
    layer_f = CenteredInstanceLayer(backend=_MockBackend(), output_stride=1)
    _attach_chirality_geometry_from_skeleton(
        layer_f, skel_f, cm_cfg=cm_f, channel_names=names_f
    )
    layer_f.ensure_chirality_geometry()
    assert layer_f.chirality_anterior_idx == 3
    assert layer_f.chirality_posterior_idx == 0
    assert layer_f.chirality_bilateral_pairs == [(1, 2)]

    # Non-pose exports / missing configs.
    assert _load_export_chirality_cfg(export_dir, "centroid") == (None, None)
    assert _load_export_chirality_cfg(tmp_path, "centered_instance") == (None, None)


def test_from_export_dir_passes_export_chirality_cfg(tmp_path, monkeypatch):
    """``Predictor.from_export_dir`` feeds the export's head config to the layer."""
    import sleap_nn.inference.predictor as pred_mod

    seen = {}

    def _fake_attach(layer, skeleton, cm_cfg=None, channel_names=None):
        seen["cm_cfg"] = cm_cfg
        seen["channel_names"] = channel_names
        raise RuntimeError("stop")

    export_dir, _ = _write_export_dir(
        tmp_path,
        {"chirality_anterior_node": "body/nose", "chirality_posterior_node": 3},
    )
    meta = SimpleNamespace(model_type="centered_instance", node_names=None)
    monkeypatch.setattr(pred_mod, "_refuse_network_only_export_dir", lambda *a: None)
    from sleap_nn.export.metadata import ExportMetadata

    monkeypatch.setattr(ExportMetadata, "load", staticmethod(lambda p: meta))
    monkeypatch.setattr(
        pred_mod, "_resolve_export_runtime", lambda d, r, dev=None: ("onnx", d)
    )
    monkeypatch.setattr(pred_mod, "_build_export_backend", lambda *a: None)
    monkeypatch.setattr(pred_mod, "_select_export_layer", lambda **kw: object())
    monkeypatch.setattr(
        pred_mod, "_attach_chirality_geometry_from_skeleton", _fake_attach
    )
    (export_dir / "export_metadata.json").write_text("{}")
    with pytest.raises(RuntimeError, match="stop"):
        pred_mod.Predictor.from_export_dir(export_dir, device="cpu")
    assert seen["cm_cfg"].chirality_anterior_node == "body/nose"
    assert seen["cm_cfg"].chirality_posterior_node == 3
    assert seen["channel_names"][0] == "body/nose"


def test_sign_enforce_warns_when_geometry_unresolved():
    """Requested sign enforcement without geometry warns once and no-ops."""
    layer = CenteredInstanceLayer(
        backend=_MockBackend(),
        output_stride=1,
        postprocess_config=PostprocessConfig(chirality_sign_enforce="positive"),
    )
    peaks = torch.zeros((1, 1, 4, 2))
    vals = torch.ones((1, 1, 4))
    messages = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        out = layer._apply_chirality_sign_enforce(peaks, vals, None)
        layer._apply_chirality_sign_enforce(peaks, vals, None)
    finally:
        logger.remove(sink)
    assert out[0] is peaks and out[1] is vals
    hits = [m for m in messages if "chirality_sign_enforce='positive'" in m]
    assert len(hits) == 1  # warned once per layer, not per batch

    # "none" never warns.
    layer_none = CenteredInstanceLayer(backend=_MockBackend(), output_stride=1)
    messages.clear()
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        layer_none._apply_chirality_sign_enforce(peaks, vals, None)
    finally:
        logger.remove(sink)
    assert not messages


def test_remap_chirality_head_config_after_node_filter():
    """Chirality references are rewritten as kept names after a node filter."""
    head = OmegaConf.create(
        {
            "chirality_anterior_node": 1,
            "chirality_posterior_node": "A",
            "chirality_bilateral_pairs": [[0, 2], ["B", 3]],
            "chirality_view_factored": False,
        }
    )
    channels = ["A", "B", "C", "D"]
    # Keep B, C, D renamed with a "k_" prefix; A is dropped.
    rename = {"B": "k_B", "C": "k_C", "D": "k_D"}
    remap_chirality_head_config(head, channels, rename)
    assert head.chirality_anterior_node == "k_B"
    assert head.chirality_posterior_node is None
    assert OmegaConf.to_container(head.chirality_bilateral_pairs) == [["k_B", "k_D"]]

    with pytest.raises(ValueError, match="out of range"):
        remap_chirality_head_config(
            OmegaConf.create({"chirality_anterior_node": 9}), channels, rename
        )
    with pytest.raises(ValueError, match="name or index"):
        remap_chirality_head_config(
            OmegaConf.create({"chirality_anterior_node": True}), channels, rename
        )


def test_apply_node_filter_remaps_chirality_indices(
    minimal_instance_centered_instance_ckpt, tmp_path
):
    """Integer chirality references follow their nodes through a node filter."""
    import shutil

    from sleap_nn.inference.loaders import load_model_assets

    model_dir = tmp_path / "model"
    shutil.copytree(minimal_instance_centered_instance_ckpt, model_dir)
    cfg = OmegaConf.load(model_dir / "training_config.yaml")
    cm = cfg.model_config.head_configs.centered_instance.confmaps
    assert list(cm.part_names) == ["A", "B"]
    cm.chirality_anterior_node = 1
    cm.chirality_posterior_node = 0
    OmegaConf.save(cfg, model_dir / "training_config.yaml")

    filt, _ = load_model_assets([str(model_dir)], device="cpu", node_filter=["B"])
    cm_f = filt.confmap_config.model_config.head_configs.centered_instance.confmaps
    assert list(cm_f.part_names) == ["B"]
    # Index 1 (B) is now the name "B"; index 0 (A) was dropped.
    assert cm_f.chirality_anterior_node == "B"
    assert cm_f.chirality_posterior_node is None


def test_centered_instance_layer_chirality_sign_enforce_and_cli():
    """The layer applies sign enforcement and the CLI exposes the option."""
    skel = sio.Skeleton(
        nodes=["nose", "left_ear", "right_ear", "tail_base"],
        symmetries=[("left_ear", "right_ear")],
    )
    layer = CenteredInstanceLayer(
        backend=_MockBackend(),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0, chirality_sign_enforce="negative"
        ),
    )
    _attach_chirality_geometry_from_skeleton(layer, skel)
    out = layer.predict(torch.zeros((1, 3, 64, 64), dtype=torch.uint8))
    assert float(out.pred_keypoints[0, 0, 1, 0]) == 22.0
    assert float(out.pred_keypoints[0, 0, 2, 0]) == 42.0

    from sleap_nn.cli import cli

    opt_strings = {
        opt for p in cli.commands["predict"].params for opt in getattr(p, "opts", ())
    }
    assert "--chirality-sign-enforce" in opt_strings
    assert "--chirality_sign_enforce" in opt_strings


class _MockProbPoseBackend:
    """Backend emitting positive-handedness predictions + 3-ch ProbPose + E[OKS]."""

    device = "cpu"
    dtype = torch.float32
    runtime = "mock"
    input_channels = 3

    def __init__(self, *, refined_peaks: bool, probs: torch.Tensor, pts: torch.Tensor):
        self.outputs_refined_peaks = refined_peaks
        self.does_baked_postproc = refined_peaks
        self._probs = probs  # (N, 3) in (0, 1)
        self._pts = pts  # (N, 2) multiples of output_stride=4
        self._eoks = 0.84

    def to(self, device=None, dtype=None):
        """Return self (no device moves)."""
        return self

    def warmup(self, input_shape):
        """No-op warmup."""

    def __call__(self, x):
        """Return either refined-peaks dict or raw confmaps + ProbPoseHead logits."""
        B = x.shape[0]
        N = self._pts.shape[0]
        if self.outputs_refined_peaks:
            return {
                "peaks_px": self._pts.unsqueeze(0).expand(B, -1, -1).clone(),
                "peak_vals": torch.full((B, N), 0.9, dtype=torch.float32),
                "probpose": self._probs.unsqueeze(0).expand(B, -1, -1).clone(),
                "probpose_eoks": torch.full((B,), self._eoks, dtype=torch.float32),
            }
        # Raw confmap path: place sharp isolated peaks at (x/4, y/4) on a 16x16 grid.
        confmaps = torch.zeros((B, N, 16, 16), dtype=torch.float32)
        for ni in range(N):
            gx = int(round(float(self._pts[ni, 0]) / 4.0))
            gy = int(round(float(self._pts[ni, 1]) / 4.0))
            confmaps[:, ni, gy, gx] = 0.9
        pp_logits = torch.logit(self._probs.clamp(1e-4, 1.0 - 1e-4))
        eoks_logit = torch.logit(torch.tensor(self._eoks, dtype=torch.float32))
        return {
            "CenteredInstanceConfmapsHead": confmaps,
            "ProbPoseHead": pp_logits.unsqueeze(0).expand(B, -1, -1).clone(),
            "ProbPoseEOKS": eoks_logit.expand(B).clone(),
        }


@pytest.mark.parametrize("refined_peaks", [True, False])
def test_chirality_sign_enforce_swaps_probpose_and_visibility_in_lockstep(
    refined_peaks,
):
    """Swapping L/R moves coords, calibrated scores, Point.visible, and metadata together."""
    import json

    import numpy as np

    skel = sio.Skeleton(
        nodes=["nose", "left_ear", "right_ear", "tail_base"],
        symmetries=[("left_ear", "right_ear")],
    )
    # Multiples of stride=4 so raw peak finding matches exact pixel coords.
    # nose=(32, 8), tail_base=(32, 52) -> u=(0, -44); left_ear=(44, 20), right_ear=(20, 20)
    # -> v=(+24, 0), u x v = +1056 > 0 (positive handedness).
    pts = torch.tensor(
        [[32.0, 8.0], [44.0, 20.0], [20.0, 20.0], [32.0, 52.0]], dtype=torch.float32
    )
    # left_ear is occluded (p_vis=0.20 < 0.5), right_ear is visible (p_vis=0.88 >= 0.5).
    probs = torch.tensor(
        [
            [0.99, 0.97, 0.01],  # nose
            [0.91, 0.20, 0.04],  # left_ear (occluded)
            [0.96, 0.88, 0.02],  # right_ear (visible)
            [0.95, 0.93, 0.03],  # tail_base
        ],
        dtype=torch.float32,
    )

    def _run(sign_enforce: str):
        layer = CenteredInstanceLayer(
            backend=_MockProbPoseBackend(
                refined_peaks=refined_peaks, probs=probs, pts=pts
            ),
            output_stride=4,
            preprocess_config=PreprocessConfig(scale=1.0),
            postprocess_config=PostprocessConfig(
                peak_threshold=0.0,
                refinement="none",
                probpose_vis_threshold=0.5,
                probpose_score_mode="visible",
                probpose_save_metadata="all",
                chirality_sign_enforce=sign_enforce,
            ),
        )
        _attach_chirality_geometry_from_skeleton(layer, skel)
        out = layer.predict(torch.zeros((1, 3, 64, 64), dtype=torch.uint8))
        return out, out.to_instances(skeleton=skel)[0]

    # Target "negative": triggers L/R swap on all four outputs in lockstep.
    out_sw, inst_sw = _run("negative")
    xy_sw = inst_sw.numpy(invisible_as_nan=False)
    assert xy_sw[1, 0] == pytest.approx(20.0, abs=1e-3)
    assert xy_sw[2, 0] == pytest.approx(44.0, abs=1e-3)
    # Visibility flags swapped: left_ear is now visible, right_ear is now occluded.
    assert list(inst_sw.points["visible"]) == [True, True, False, True]
    assert list(out_sw.pred_point_visible[0, 0].tolist()) == [True, True, False, True]
    # Calibrated scores (p_visible) swapped alongside coordinates.
    assert np.allclose(inst_sw.points["score"], [0.97, 0.88, 0.20, 0.93], atol=1e-3)
    # ProbPose per-node JSON metadata arrays swapped in lockstep.
    assert np.allclose(
        json.loads(inst_sw.metadata["probpose_in_crop"]),
        [0.99, 0.96, 0.91, 0.95],
        atol=1e-3,
    )
    assert np.allclose(
        json.loads(inst_sw.metadata["probpose_visible"]),
        [0.97, 0.88, 0.20, 0.93],
        atol=1e-3,
    )
    assert np.allclose(
        json.loads(inst_sw.metadata["probpose_oob"]),
        [0.01, 0.02, 0.04, 0.03],
        atol=1e-3,
    )
    assert inst_sw.metadata["probpose_eoks"] == pytest.approx(0.84, abs=1e-3)

    # Control ("positive"): no swap; original order preserved.
    _, inst_keep = _run("positive")
    xy_keep = inst_keep.numpy(invisible_as_nan=False)
    assert xy_keep[1, 0] == pytest.approx(44.0, abs=1e-3)
    assert xy_keep[2, 0] == pytest.approx(20.0, abs=1e-3)
    assert list(inst_keep.points["visible"]) == [True, False, True, True]
    assert np.allclose(inst_keep.points["score"], [0.97, 0.20, 0.88, 0.93], atol=1e-3)
    assert np.allclose(
        json.loads(inst_keep.metadata["probpose_visible"]),
        [0.97, 0.20, 0.88, 0.93],
        atol=1e-3,
    )


def test_chirality_sign_enforce_lockstep_with_drop_occluded():
    """Dropped occluded NaN points swap to the opposite side with visibility & metadata."""
    import json

    import numpy as np

    skel = sio.Skeleton(
        nodes=[
            "nose",
            "left_ear",
            "right_ear",
            "left_paw",
            "right_paw",
            "tail_base",
        ],
        symmetries=[("left_ear", "right_ear"), ("left_paw", "right_paw")],
    )
    pts = torch.tensor(
        [
            [32.0, 8.0],  # nose
            [44.0, 20.0],  # left_ear (positive handedness)
            [20.0, 20.0],  # right_ear
            [40.0, 36.0],  # left_paw (occluded -> dropped to NaN)
            [24.0, 36.0],  # right_paw (visible)
            [32.0, 52.0],  # tail_base
        ],
        dtype=torch.float32,
    )
    probs = torch.tensor(
        [
            [0.99, 0.98, 0.01],
            [0.95, 0.92, 0.02],
            [0.94, 0.91, 0.03],
            [0.88, 0.15, 0.05],  # left_paw occluded
            [0.93, 0.86, 0.04],  # right_paw visible
            [0.97, 0.96, 0.01],
        ],
        dtype=torch.float32,
    )
    layer = CenteredInstanceLayer(
        backend=_MockProbPoseBackend(refined_peaks=True, probs=probs, pts=pts),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            probpose_vis_threshold=0.5,
            probpose_drop_occluded=True,
            probpose_score_mode="in_crop",
            probpose_save_metadata="all",
            chirality_sign_enforce="negative",
        ),
    )
    _attach_chirality_geometry_from_skeleton(layer, skel)
    out = layer.predict(torch.zeros((1, 3, 64, 64), dtype=torch.uint8))
    inst = out.to_instances(skeleton=skel)[0]
    xy = inst.numpy(invisible_as_nan=False)

    # After swap: left_paw gets right_paw's finite coords (24, 36) + visible=True;
    # right_paw gets left_paw's dropped NaN + visible=False + NaN score.
    assert np.allclose(xy[3], [24.0, 36.0], atol=1e-3)
    assert np.isnan(xy[4]).all()
    assert list(inst.points["visible"]) == [True, True, True, True, False, True]
    assert inst.points["score"][3] == pytest.approx(0.93, abs=1e-3)
    assert np.isnan(inst.points["score"][4])
    assert np.allclose(
        json.loads(inst.metadata["probpose_visible"]),
        [0.98, 0.91, 0.92, 0.86, 0.15, 0.96],
        atol=1e-3,
    )


def test_sign_enforce_off_never_resolves_geometry():
    """Building a layer with "none" ignores an ambiguous skeleton; turning it on fails clearly."""
    from sleap_nn.inference.predictor import (
        _build_centered_instance_layer,
        _check_pose_only_options,
    )

    # Node "a" has two symmetry partners: flip_idx_from_symmetries refuses it.
    skel = sio.Skeleton(nodes=["a", "b", "c", "d"], symmetries=[("a", "b"), ("a", "c")])
    assets = SimpleNamespace(skeletons=[skel], confmap_config=None)
    instance_model = SimpleNamespace(
        torch_model=torch.nn.Identity(),
        output_stride=2,
        max_stride=16,
        input_scale=1.0,
        flip_test=False,
        flip_idx=None,
        peak_threshold=0.2,
        refinement="integral",
        integral_patch_size=5,
        return_confmaps=False,
    )
    layer = _build_centered_instance_layer(instance_model, "cpu", assets=assets)
    assert layer.flip_idx is None and layer.chirality_flip_idx is None
    _check_pose_only_options(layer)  # "none": nothing resolved, nothing raised

    # A later override turning enforcement on resolves it and fails clearly.
    with pytest.raises(ValueError, match="chirality_bilateral_pairs"):
        _check_pose_only_options(layer, chirality_sign_enforce="negative")


def test_sign_enforce_swaps_with_configured_pairs():
    """Configured pairs, not the skeleton symmetries, define the swap."""
    names = ["nose", "left_ear", "right_ear", "tail_base", "lp", "rp"]
    # The symmetries cover another pair and give "lp" two partners.
    skel = sio.Skeleton(nodes=names, symmetries=[("lp", "rp"), ("lp", "nose")])
    cm_cfg = OmegaConf.create(
        {"chirality_bilateral_pairs": [["left_ear", "right_ear"]]}
    )
    flip_idx, ant, post, pairs = _resolve_chirality_geometry_from_skeleton(
        skel, names, cm_cfg=cm_cfg
    )
    assert flip_idx.tolist() == [0, 2, 1, 3, 4, 5]
    assert (ant, post, pairs) == (0, 3, [(1, 2)])

    peaks = torch.tensor(
        [[[[32.0, 8.0], [44.0, 20.0], [20.0, 20.0], [32.0, 52.0], [40, 30], [24, 30]]]]
    )
    out, *_ = enforce_chirality_sign_torch(
        peaks, ant, post, pairs, flip_idx, "negative"
    )
    assert out[0, 0, 1:3].tolist() == [[20.0, 20.0], [44.0, 20.0]]
    assert torch.equal(out[0, 0, 4:6], peaks[0, 0, 4:6])


def test_sign_enforce_swaps_returned_confmaps():
    """Returned confmaps get the same rows swapped as the keypoints."""
    pts = torch.tensor([[32.0, 8.0], [44.0, 20.0], [20.0, 20.0], [32.0, 52.0]])
    skel = sio.Skeleton(
        nodes=["nose", "left_ear", "right_ear", "tail_base"],
        symmetries=[("left_ear", "right_ear")],
    )
    layer = CenteredInstanceLayer(
        backend=_MockProbPoseBackend(
            refined_peaks=False, probs=torch.full((4, 3), 0.9), pts=pts
        ),
        output_stride=4,
        preprocess_config=PreprocessConfig(scale=1.0),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.0,
            refinement="none",
            chirality_sign_enforce="negative",
            return_confmaps=True,
        ),
    )
    _attach_chirality_geometry_from_skeleton(layer, skel)
    out = layer.predict(torch.zeros((1, 3, 64, 64), dtype=torch.uint8))
    assert out.pred_keypoints[0, 0, 1].tolist() == [20.0, 20.0]  # swapped
    cm = out.pred_confmaps[0]
    for node in range(4):
        i = int(cm[node].flatten().argmax())
        xy = [(i % cm.shape[-1]) * 4.0, (i // cm.shape[-1]) * 4.0]
        assert xy == out.pred_keypoints[0, 0, node].tolist()


def test_sign_enforce_warns_without_supporting_layer():
    """Sign enforcement on a model with no centered-instance layer warns."""
    from sleap_nn.inference.layers.single_instance import SingleInstanceLayer
    from sleap_nn.inference.predictor import _check_pose_only_options

    layer = SingleInstanceLayer(backend=_MockBackend(), output_stride=1)
    messages = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        _check_pose_only_options(layer, chirality_sign_enforce="positive")
        _check_pose_only_options(layer, chirality_sign_enforce="none")
    finally:
        logger.remove(sink)
    assert len([m for m in messages if "no layer of this model" in m]) == 1
