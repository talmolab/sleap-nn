"""The refined-peaks centered-instance graph (`--peak-refinement window_soft_argmax`).

Float32 inputs with a dynamic batch on every input, static height / width and node
count, peaks refined in the graph by the same window soft-argmax as PyTorch, no
thresholds, optional ProbPose outputs and prompt input. Checked against
onnxruntime at opset 17; TensorRT is not exercised.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.export.exporters import export_to_onnx

from .conftest import requires_onnx, requires_onnxruntime

pytest.importorskip("transformers")

from sleap_nn.export.wrappers.refined_peaks import (  # noqa: E402
    RefinedPeaksONNXWrapper,
    pin_output_dims,
)
from sleap_nn.inference.ops.peaks import (  # noqa: E402
    find_global_peaks,
    window_soft_argmax_refinement,
)
from tests.export.test_pose_export_options import PARTS, _clip_dir, _model  # noqa: E402

pytestmark = [requires_onnx, requires_onnxruntime]


def _export(wrapper, path, hw=(64, 64), prompt_channels=0):
    """Export as `sleap-nn export --peak-refinement window_soft_argmax` does."""
    extra = (
        {"prompt_maps": ((1, prompt_channels) + hw, torch.float32)}
        if prompt_channels
        else None
    )
    path = export_to_onnx(
        wrapper,
        path,
        input_shape=(1, 3) + hw,
        input_dtype=torch.float32,
        opset_version=17,
        output_names=wrapper.output_names,
        dynamic_axes={
            n: {0: "batch"} for n in wrapper.input_names + wrapper.output_names
        },
        static_hw=True,
        extra_inputs=extra,
    )
    pin_output_dims(path, wrapper.output_shapes)
    return path


def _dims(value_info):
    return [d.dim_param or d.dim_value for d in value_info.type.tensor_type.shape.dim]


def test_graph_layout_and_parity(tmp_path):
    import onnx
    import onnxruntime as ort

    model = _model(
        _clip_dir(tmp_path),
        {"vit_detail_skip": True},
        {"probpose_head": True, "probpose_eoks_head": True, "cosine_head": True},
    )
    wrapper = RefinedPeaksONNXWrapper(model, n_nodes=len(PARTS), output_stride=4).eval()
    path = _export(wrapper, tmp_path / "model.onnx")
    proto = onnx.load(path.as_posix())
    k = len(PARTS)
    assert [i.name for i in proto.graph.input] == ["image"]
    assert _dims(proto.graph.input[0]) == ["batch", 3, 64, 64]
    outs = {o.name: _dims(o) for o in proto.graph.output}
    assert outs == {
        "peaks_px": ["batch", k, 2],
        "peak_vals": ["batch", k],
        "probpose": ["batch", k, 3],
        "probpose_eoks": ["batch", 1],
    }
    for o in proto.graph.output:
        assert o.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    # No data-dependent ops in the graph.
    assert not {n.op_type for n in proto.graph.node} & {"NonZero", "If", "Loop"}

    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    image = torch.rand(5, 3, 64, 64) * 255
    with torch.no_grad():
        ref = wrapper(image)
        cms = model(image / 255.0)["CenteredInstanceConfmapsHead"]
    got = dict(zip(wrapper.output_names, sess.run(None, {"image": image.numpy()})))
    err = np.abs(got["peaks_px"] - ref["peaks_px"].numpy())
    assert np.isfinite(got["peaks_px"]).all()
    assert np.median(err) < 1e-3 and err.max() < 1e-2
    np.testing.assert_allclose(got["peak_vals"], ref["peak_vals"].numpy(), atol=1e-4)
    np.testing.assert_allclose(got["probpose"], ref["probpose"].numpy(), atol=1e-3)
    np.testing.assert_allclose(
        got["probpose_eoks"], ref["probpose_eoks"].numpy(), atol=1e-3
    )
    # The graph's peaks are the PyTorch path's window soft-argmax peaks.
    pt_peaks, pt_vals = find_global_peaks(
        cms, threshold=-1e9, refinement="window_soft_argmax"
    )
    torch.testing.assert_close(ref["peaks_px"], pt_peaks * 4, atol=1e-5, rtol=0)
    torch.testing.assert_close(ref["peak_vals"], pt_vals, atol=1e-6, rtol=0)
    # No threshold in the graph: even a near-zero map gives a finite peak.
    assert torch.isfinite(ref["peaks_px"]).all()


def test_window_and_beta_are_used(tmp_path):
    model = _model(_clip_dir(tmp_path), {}, {})
    x = torch.rand(2, 3, 64, 64) * 255
    with torch.no_grad():
        cms = model(x / 255.0)["CenteredInstanceConfmapsHead"]
        out = RefinedPeaksONNXWrapper(model, len(PARTS), 4, window=3, beta=2.0)(x)
    flat = cms.reshape(2, len(PARTS), -1)
    idx = flat.argmax(-1)
    w = cms.shape[-1]
    rough = torch.stack([(idx % w).float(), (idx // w).float()], -1)
    want = window_soft_argmax_refinement(cms, rough, window=3, beta=2.0) * 4
    torch.testing.assert_close(out["peaks_px"], want)
    with pytest.raises(ValueError, match="odd"):
        RefinedPeaksONNXWrapper(model, len(PARTS), 4, window=4)


def test_prompted_two_input_graph(tmp_path):
    import onnx
    import onnxruntime as ort

    from tests.architectures.test_spatial_prompt_adapter import (
        _make_prompted_lm,
        _tiny_dinov3_dir,
    )

    lm = _make_prompted_lm(_tiny_dinov3_dir(tmp_path), prompt_channels=10).eval()
    with torch.no_grad():
        lm.model.backbone.prompt_adapter.proj.weight.normal_(0.0, 0.2)
    wrapper = RefinedPeaksONNXWrapper(
        lm.model, n_nodes=4, output_stride=4, prompt_channels=10
    ).eval()
    path = _export(wrapper, tmp_path / "model.onnx", prompt_channels=10)
    proto = onnx.load(path.as_posix())
    assert [_dims(i) for i in proto.graph.input] == [
        ["batch", 3, 64, 64],
        ["batch", 10, 64, 64],
    ]
    sess = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    for b in (1, 3):
        img = torch.rand(b, 3, 64, 64) * 255
        prompt = torch.rand(b, 10, 64, 64)
        with torch.no_grad():
            ref = wrapper(img, prompt)
        got = sess.run(None, {"image": img.numpy(), "prompt_maps": prompt.numpy()})
        assert np.abs(got[0] - ref["peaks_px"].numpy()).max() < 0.05
        np.testing.assert_allclose(got[1], ref["peak_vals"].numpy(), atol=1e-4)


def test_cli_and_metadata(tmp_path, minimal_instance_centered_instance_ckpt):
    import lightning as L
    import onnx
    from click.testing import CliRunner

    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.export.metadata import ExportMetadata
    from sleap_nn.training.lightning_modules import LightningModel

    run_dir = tmp_path / "run"
    shutil.copytree(minimal_instance_centered_instance_ckpt, run_dir)
    cfg = OmegaConf.load(run_dir / "training_config.yaml")
    cfg.model_config.head_configs.centered_instance.confmaps.probpose_head = True
    OmegaConf.save(cfg, run_dir / "training_config.yaml")
    lm = LightningModel.get_lightning_model_from_config(cfg).eval()
    torch.save(
        {"state_dict": lm.state_dict(), "pytorch-lightning_version": L.__version__},
        run_dir / "best.ckpt",
    )

    def run(*extra):
        return CliRunner().invoke(
            export_cmd,
            [str(run_dir), "-o", str(tmp_path / "out"), "--format", "onnx", *extra],
        )

    res = run("--peak-refinement", "window_soft_argmax", "--soft-argmax-beta", "6")
    assert res.exit_code == 0, res.output
    proto = onnx.load((tmp_path / "out" / "model.onnx").as_posix())
    assert [o.name for o in proto.graph.output] == ["peaks_px", "peak_vals", "probpose"]
    k = len(cfg.model_config.head_configs.centered_instance.confmaps.part_names)
    assert _dims(proto.graph.output[0]) == ["batch", k, 2]
    assert proto.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    meta = ExportMetadata.load(tmp_path / "out" / "export_metadata.json")
    assert meta.input_dtype == "float32"
    assert meta.peak_graph["thresholds_applied"] is False
    # No peak threshold is recorded for a graph that applies none.
    assert meta.peak_threshold is None
    assert meta.peak_graph["window"] == 5 and meta.peak_graph["beta"] == 6.0
    assert json.loads((tmp_path / "out" / "export_metadata.json").read_text())[
        "peak_graph"
    ]["outputs"] == ["peaks_px", "peak_vals", "probpose"]

    # Native Predictor.from_export_dir runs the refined-peaks graph directly.
    from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
    from sleap_nn.inference.predictor import Predictor

    pred = Predictor.from_export_dir(
        tmp_path / "out", device="cpu", probpose_threshold=0.25
    )
    assert isinstance(pred.layer, CenteredInstanceLayer)
    assert pred.layer.postprocess_config.probpose_threshold == pytest.approx(0.25)
    crops = np.zeros((2, 1, 96, 96), dtype=np.uint8)
    outs = pred.predict(crops, make_labels=False)
    assert len(outs) == 1
    assert outs[0].pred_keypoints.shape == (2, 1, k, 2)
    assert outs[0].pred_probpose.shape == (2, 1, k, 3)

    # Off by default: the standard graph, unchanged.
    shutil.rmtree(tmp_path / "out")
    assert run().exit_code == 0
    proto = onnx.load((tmp_path / "out" / "model.onnx").as_posix())
    assert [o.name for o in proto.graph.output] == ["peaks", "peak_vals"]
    standard = ExportMetadata.load(tmp_path / "out" / "export_metadata.json")
    assert standard.peak_graph is None and standard.peak_threshold is not None

    res = run("--peak-refinement", "window_soft_argmax", "--network-only")
    assert res.exit_code != 0 and "--network-only" in res.output
    res = run("--peak-refinement", "window_soft_argmax", "--input-dtype", "uint8")
    assert res.exit_code != 0 and "float32" in res.output
