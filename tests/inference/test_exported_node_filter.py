"""Node selection on exported (ONNX) models at prediction time.

The exported graph runs whole and keeps the selected channels of its per-node
outputs, so the kept nodes' coordinates and scores equal the unfiltered
prediction of the same graph exactly.
"""

import json

import numpy as np
import pytest
import sleap_io as sio
import torch
from click.testing import CliRunner
from omegaconf import OmegaConf

from sleap_nn.inference.node_filter import NodeSelection
from sleap_nn.inference.predictor import Predictor
from tests.inference.test_node_filter import _renamed_model_dir

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

RENAME = {"A": "lab_a/A", "B": "lab_b/B"}


def _export(src, dst, *args):
    from sleap_nn.export.cli import export

    result = CliRunner().invoke(
        export, [str(src), "-o", str(dst), "--format", "onnx", *args]
    )
    assert result.exit_code == 0, result.output
    return dst


def _same(a, b):
    """Bit-identical tensors (NaN where the other has NaN)."""
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def _points(labels):
    return np.stack(
        [inst.numpy() for lf in labels.labeled_frames for inst in lf.instances]
    )


def _scores(labels):
    return np.stack(
        [
            inst.numpy(scores=True)[:, 2]
            for lf in labels.labeled_frames
            for inst in lf.instances
        ]
    )


@pytest.fixture
def ci_dir(minimal_instance_centered_instance_ckpt, tmp_path):
    return _renamed_model_dir(
        minimal_instance_centered_instance_ckpt, tmp_path / "ci", RENAME
    )


@pytest.fixture
def si_dir(minimal_instance_single_instance_ckpt, tmp_path):
    return _renamed_model_dir(
        minimal_instance_single_instance_ckpt, tmp_path / "si", RENAME
    )


def test_refined_peaks_export_keeps_exact_channels(ci_dir, tmp_path):
    """A refined-peaks graph (peaks found in the graph) keeps the selected nodes."""
    out = _export(ci_dir, tmp_path / "ref", "--peak-refinement", "window_soft_argmax")
    crops = np.random.default_rng(0).integers(0, 255, (3, 1, 96, 96), dtype=np.uint8)
    full = Predictor.from_export_dir(out, device="cpu", runtime="onnx")
    filt = Predictor.from_export_dir(
        out, device="cpu", runtime="onnx", node_filter="lab_b/"
    )
    assert filt.skeleton.node_names == ["lab_b/B"]
    assert full.skeleton.node_names == ["lab_a/A", "lab_b/B"]
    of = full.predict(crops, make_labels=False)[0]
    os_ = filt.predict(crops, make_labels=False)[0]
    assert os_.pred_keypoints.shape[-2] == 1
    _same(os_.pred_keypoints, of.pred_keypoints[..., [1], :])
    _same(os_.pred_peak_values, of.pred_peak_values[..., [1]])
    # The layer's node count follows the selection.
    assert filt.layer.backend.model.n_nodes == 1
    assert filt.layer.backend.model.graph_n_nodes == 2


def test_single_instance_export_selection_matches_full(si_dir, tmp_path):
    """A graph with peak finding inside keeps the selected nodes, bit for bit."""
    out = _export(si_dir, tmp_path / "si_exp")
    data = "tests/assets/datasets/minimal_instance.pkg.slp"
    kw = dict(device="cpu", runtime="onnx", peak_conf_threshold=0.0)
    full = Predictor.from_export_dir(out, **kw).predict(data)
    for node_filter, kept in (
        ("lab_b/", [1]),
        (["lab_a/A"], [0]),
        (NodeSelection(prefixes=("lab_a/", "lab_b/")), [0, 1]),
        (NodeSelection(nodes=("lab_b/B",), prefixes=("lab_a/",)), [0, 1]),
    ):
        filt = Predictor.from_export_dir(out, node_filter=node_filter, **kw).predict(
            data
        )
        assert filt.skeletons[0].node_names == [["lab_a/A", "lab_b/B"][i] for i in kept]
        np.testing.assert_array_equal(_points(filt), _points(full)[:, kept])
        np.testing.assert_array_equal(_scores(filt), _scores(full)[:, kept])


def test_export_selection_strip_prefix_and_written_file(si_dir, tmp_path):
    out = _export(si_dir, tmp_path / "si_exp")
    data = "tests/assets/datasets/minimal_instance.pkg.slp"
    pred = Predictor.from_export_dir(
        out,
        device="cpu",
        runtime="onnx",
        node_filter=NodeSelection(prefixes=("lab_a/", "lab_b/")),
        strip_prefix=True,
    )
    labels = pred.predict(data)
    path = tmp_path / "out.slp"
    labels.save(str(path))
    loaded = sio.load_slp(str(path))
    assert loaded.skeletons[0].node_names == ["A", "B"]
    assert all(len(i.numpy()) == 2 for lf in loaded for i in lf.instances)


def test_export_selection_refuses_colliding_strip(
    minimal_instance_single_instance_ckpt, tmp_path
):
    model_dir = _renamed_model_dir(
        minimal_instance_single_instance_ckpt,
        tmp_path / "si",
        {"A": "lab_a/x", "B": "lab_b/x"},
    )
    out = _export(model_dir, tmp_path / "si_exp")
    with pytest.raises(ValueError, match=r"'x' <- \['lab_a/x', 'lab_b/x'\]"):
        Predictor.from_export_dir(
            out,
            device="cpu",
            runtime="onnx",
            node_filter=NodeSelection(prefixes=("lab_a/", "lab_b/")),
            strip_prefix=True,
        )


def test_combined_topdown_export_selection(
    minimal_instance_centroid_ckpt, ci_dir, minimal_instance, tmp_path
):
    from sleap_nn.export.cli import export

    out = tmp_path / "td"
    result = CliRunner().invoke(
        export,
        [
            str(minimal_instance_centroid_ckpt),
            str(ci_dir),
            "-o",
            str(out),
            "--format",
            "onnx",
            "--no-verify",
        ],
    )
    assert result.exit_code == 0, result.output
    kw = dict(device="cpu", runtime="onnx", peak_conf_threshold=0.0)
    full = Predictor.from_export_dir(out, **kw).predict(str(minimal_instance))
    filt = Predictor.from_export_dir(out, node_filter=["lab_a/A"], **kw).predict(
        str(minimal_instance)
    )
    assert filt.skeletons[0].node_names == ["lab_a/A"]
    np.testing.assert_array_equal(_points(filt), _points(full)[:, [0]])


def test_network_only_export_in_checkpoint_pipeline(
    minimal_instance_centroid_ckpt, ci_dir, minimal_instance, tmp_path
):
    """A --network-only export standing in for its checkpoint takes the selection.

    Its confidence maps keep the selected channels; peak finding (on the host)
    then runs on those only.
    """
    ci = _export(ci_dir, tmp_path / "ci_net", "--network-only")
    paths = [str(minimal_instance_centroid_ckpt), str(ci)]
    kw = dict(device="cpu", export_runtime="onnx", peak_threshold=0.0)
    full = Predictor.from_model_paths(paths, **kw).predict(str(minimal_instance))
    filt = Predictor.from_model_paths(paths, node_filter="lab_b/", **kw).predict(
        str(minimal_instance)
    )
    assert filt.skeletons[0].node_names == ["lab_b/B"]
    np.testing.assert_array_equal(_points(filt), _points(full)[:, [1]])
    np.testing.assert_array_equal(_scores(filt), _scores(full)[:, [1]])


def test_export_selection_needs_training_config(si_dir, tmp_path):
    """An export without its training config is refused, not given a bare skeleton."""
    out = _export(si_dir, tmp_path / "si_exp")
    (out / "training_config.yaml").unlink()
    # Without a selection the export still loads.
    Predictor.from_export_dir(out, device="cpu", runtime="onnx")
    with pytest.raises(ValueError, match="training config"):
        Predictor.from_export_dir(
            out, device="cpu", runtime="onnx", node_filter="lab_a/"
        )


def test_export_selection_refuses_mismatched_channel_count(ci_dir, tmp_path):
    out = _export(ci_dir, tmp_path / "ref", "--peak-refinement", "window_soft_argmax")
    cfg = OmegaConf.load(out / "training_config.yaml")
    head = cfg.model_config.head_configs.centered_instance.confmaps
    head.part_names = ["lab_a/A"]
    OmegaConf.save(cfg, out / "training_config.yaml")
    with pytest.raises(ValueError, match="2 node channels"):
        Predictor.from_export_dir(
            out, device="cpu", runtime="onnx", node_filter="lab_a/"
        )


def test_export_selection_refuses_other_model_types(
    minimal_instance_centroid_ckpt, tmp_path
):
    out = _export(minimal_instance_centroid_ckpt, tmp_path / "c")
    with pytest.raises(ValueError, match="single_instance, centered_instance"):
        Predictor.from_export_dir(out, device="cpu", runtime="onnx", node_filter="A")


class _FakePeaksBackend:
    """Stands in for a refined-peaks graph with a chirality output."""

    def __init__(self, n_nodes, chirality):
        self.n_nodes = n_nodes
        self.chirality = chirality

    def __call__(self, x, extra_inputs=None):
        b = x.shape[0]
        g = torch.Generator().manual_seed(0)
        return {
            "peaks_px": torch.rand(b, self.n_nodes, 2, generator=g) * 50,
            "peak_vals": torch.rand(b, self.n_nodes, generator=g),
            "probpose": torch.rand(b, self.n_nodes, 3, generator=g),
            "probpose_eoks": torch.rand(b, 1, generator=g),
            "chirality": self.chirality[:b].reshape(b, 1),
        }


def _fake_view_factored_export(tmp_path, flip_idx):
    from sleap_nn.inference.exported_network import ExportedNetwork

    d = tmp_path / "fake"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"")
    (d / "export_metadata.json").write_text(
        json.dumps(
            {
                "model_type": "centered_instance",
                "n_nodes": len(flip_idx),
                "input_channels": 1,
                "input_dtype": "float32",
                "chirality_flip_idx": flip_idx,
                "peak_graph": {"chirality_view_factored": True},
            }
        )
    )
    chirality = torch.tensor([0.9, 0.1, 0.8])
    return lambda: ExportedNetwork(
        d,
        runtime="onnx",
        device="cpu",
        backend=_FakePeaksBackend(len(flip_idx), chirality),
    )


def test_selection_runs_after_the_left_right_swap(tmp_path):
    """Selecting one side of a pair gives the full prediction's coordinates.

    The view-factored swap exchanges paired channels per crop; it runs on all
    channels before the selection, so a left-only selection keeps the swapped
    (corrected) left channel, not the graph's raw one.
    """
    # Nodes: 0 center, 1 left, 2 right, 3 tail.
    make = _fake_view_factored_export(tmp_path, [0, 2, 1, 3])
    x = torch.zeros(3, 1, 32, 32)
    full = make()(x)
    raw = make().backend(x)
    # Crops 0 and 2 are swapped, crop 1 is not.
    assert torch.equal(full["peaks_px"][0, 1], raw["peaks_px"][0, 2])
    assert torch.equal(full["peaks_px"][1, 1], raw["peaks_px"][1, 1])

    left = make()
    left.select_nodes([1])
    out = left(x)
    for key in ("peaks_px", "peak_vals", "probpose"):
        assert torch.equal(out[key], full[key][:, [1]]), key
    # Per-crop outputs are kept as they are.
    assert torch.equal(out["probpose_eoks"], full["probpose_eoks"])
    assert torch.equal(out["chirality"], full["chirality"])

    both = make()
    both.select_nodes([3, 1])
    out = both(x)
    assert torch.equal(out["peaks_px"], full["peaks_px"][:, [3, 1]])


def test_select_nodes_validates_and_default_is_unchanged(tmp_path):
    make = _fake_view_factored_export(tmp_path, [0, 2, 1, 3])
    x = torch.zeros(3, 1, 32, 32)
    net = make()
    assert net.node_idx is None
    full = net._forward_full(x)
    out = net(x)
    assert out.keys() == full.keys()
    for k in full:
        assert torch.equal(out[k], full[k])
    with pytest.raises(ValueError, match="out of range"):
        net.select_nodes([4])
    with pytest.raises(ValueError, match="repeats"):
        net.select_nodes([1, 1])
    with pytest.raises(ValueError, match="keeps no channel"):
        net.select_nodes([])


def test_predict_cli_on_export_with_several_prefixes(si_dir, tmp_path):
    from sleap_nn.cli import cli

    out = _export(si_dir, tmp_path / "si_exp")
    data = "tests/assets/datasets/minimal_instance.pkg.slp"

    def run(path, *extra):
        return CliRunner().invoke(
            cli,
            [
                "predict",
                "--data_path",
                data,
                "--model_paths",
                str(out),
                "--device",
                "cpu",
                "--runtime",
                "onnx",
                "-o",
                str(path),
                *extra,
            ],
        )

    res = run(tmp_path / "full.slp")
    assert res.exit_code == 0, res.output
    full = sio.load_slp(str(tmp_path / "full.slp"))
    for name, extra, kept in (
        ("one", ["--node_prefix", "lab_b/"], [1]),
        ("two", ["--node_prefix", "lab_a/", "--node_prefix", "lab_b/"], [0, 1]),
        ("comma", ["--node_prefix", "lab_b/,lab_a/"], [0, 1]),
        ("mixed", ["--nodes", "lab_a/A", "--node_prefix", "lab_b/"], [0, 1]),
    ):
        res = run(tmp_path / f"{name}.slp", *extra)
        assert res.exit_code == 0, res.output
        got = sio.load_slp(str(tmp_path / f"{name}.slp"))
        assert got.skeletons[0].node_names == [["lab_a/A", "lab_b/B"][i] for i in kept]
        np.testing.assert_array_equal(_points(got), _points(full)[:, kept])

    res = run(
        tmp_path / "strip.slp",
        "--node_prefix",
        "lab_a/,lab_b/",
        "--strip_prefix",
    )
    assert res.exit_code == 0, res.output
    assert sio.load_slp(str(tmp_path / "strip.slp")).skeletons[0].node_names == [
        "A",
        "B",
    ]
    res = run(tmp_path / "bad.slp", "--node_prefix", "lab_c/")
    assert res.exit_code != 0
