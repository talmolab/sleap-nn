"""Export folders on the export-directory route and their runtime choice.

The folders are built by hand (metadata, a copied training config, empty graph
files); no ONNX runtime or GPU is needed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[1] / "assets"
CENTERED = ASSETS / "model_ckpts" / "minimal_instance_centered_instance"
SLP = ASSETS / "datasets" / "minimal_instance.pkg.slp"


def _folder(tmp_path, name, metadata, *, ckpt=False, graphs=("model.onnx",)):
    d = tmp_path / name
    d.mkdir()
    shutil.copy(CENTERED / "training_config.yaml", d / "training_config.yaml")
    if ckpt:
        shutil.copy(CENTERED / "best.ckpt", d / "best.ckpt")
    (d / "export_metadata.json").write_text(json.dumps(metadata))
    for g in graphs:
        (d / g).write_bytes(b"")
    return d


NETWORK_ONLY = {"model_type": "centered_instance", "network_only": True}


def test_export_dir_route_refuses_a_network_only_export(tmp_path):
    """A network-only export is a model path, not an export directory."""
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.run import predict

    alone = _folder(tmp_path, "net", NETWORK_ONLY)
    both = _folder(tmp_path, "both", NETWORK_ONLY, ckpt=True)
    for d in (alone, both):
        with pytest.raises(ValueError, match="model path"):
            Predictor.from_export_dir(d, device="cpu")
        with pytest.raises(ValueError, match="network-only export"):
            predict(str(SLP), export_dir=str(d), device="cpu")


def test_box_detector_exports_stay_on_the_export_dir_route(tmp_path):
    """Detector exports are network-only by type and keep their route."""
    from sleap_nn.inference.predictor import _refuse_network_only_export_dir

    for meta in ({"model_type": "bbox_centernet"}, {"model_type": "centroid"}):
        d = _folder(tmp_path, meta["model_type"], meta)
        _refuse_network_only_export_dir(d, d / "export_metadata.json")


def test_auto_runtime_off_cuda_takes_the_onnx_graph(tmp_path):
    """With both graph files, ``auto`` runs ONNX where an engine cannot run."""
    from sleap_nn.inference.predictor import _resolve_export_runtime

    d = _folder(
        tmp_path, "both_graphs", NETWORK_ONLY, graphs=("model.onnx", "model.trt")
    )
    for device in ("cpu", "mps"):
        assert _resolve_export_runtime(d, "auto", device) == ("onnx", d / "model.onnx")
    # On CUDA, and where no device is given, the engine is preferred as before.
    for device in ("cuda", "cuda:1", None):
        assert _resolve_export_runtime(d, "auto", device) == (
            "tensorrt",
            d / "model.trt",
        )
    # An explicit runtime is taken as given.
    assert _resolve_export_runtime(d, "tensorrt", "cpu")[0] == "tensorrt"


def test_auto_runtime_off_cuda_picks_onnx_on_both_routes(tmp_path, monkeypatch):
    """The model-path and the export-directory routes build the ONNX graph on CPU."""
    import sleap_nn.inference.predictor as predictor_mod
    from sleap_nn.inference.exported_network import ExportedNetwork

    built = []

    def backend(runtime, path, device):
        built.append((runtime, Path(path).name))
        raise RuntimeError("stop")

    monkeypatch.setattr(predictor_mod, "_build_export_backend", backend)
    net = _folder(tmp_path, "net", NETWORK_ONLY, graphs=("model.onnx", "model.trt"))
    with pytest.raises(RuntimeError, match="stop"):
        ExportedNetwork(net, runtime="auto", device="cpu")
    fused = _folder(
        tmp_path,
        "fused",
        {"model_type": "centered_instance"},
        graphs=("model.onnx", "model.trt"),
    )
    with pytest.raises(RuntimeError, match="stop"):
        predictor_mod.Predictor.from_export_dir(fused, device="cpu")
    assert built == [("onnx", "model.onnx"), ("onnx", "model.onnx")]


def test_an_engine_only_folder_off_cuda_gets_an_accurate_message(tmp_path):
    """No model.onnx to fall back to: the message does not point at ONNX."""
    from sleap_nn.inference.exported_network import ExportedNetwork
    from sleap_nn.inference.predictor import _resolve_export_runtime

    d = _folder(tmp_path, "engine_only", NETWORK_ONLY, graphs=("model.trt",))
    with pytest.raises(ValueError, match="holds only a TensorRT engine"):
        _resolve_export_runtime(d, "auto", "cpu")
    with pytest.raises(ValueError, match="has no model.onnx"):
        ExportedNetwork(d, runtime="tensorrt", device="cpu")
    both = _folder(tmp_path, "both", NETWORK_ONLY, graphs=("model.onnx", "model.trt"))
    with pytest.raises(ValueError, match="--runtime onnx"):
        ExportedNetwork(both, runtime="tensorrt", device="cpu")


# --------------------------------------------- prompt keys from the export's config


def _prompt_export(tmp_path, monkeypatch, pretrained=None, preprocessing=None):
    """A two-input (image + prompt) export whose metadata has no prompt keys.

    ``ExportedNetwork`` then reads ``prompt_channels`` / ``prompt_sigma`` /
    ``prompt_vis_power`` from the copied ``training_config.yaml``. The backend is
    stubbed, so no ONNX runtime is needed.
    """
    import types

    import yaml

    import sleap_nn.inference.predictor as predictor_mod

    monkeypatch.setattr(
        predictor_mod,
        "_build_export_backend",
        lambda runtime, path, device: types.SimpleNamespace(
            input_names=["image", "prompt_maps"]
        ),
    )
    d = _folder(tmp_path, "prompted", NETWORK_ONLY)
    cfg = yaml.safe_load((d / "training_config.yaml").read_text())
    if pretrained is not None:
        cfg["model_config"]["backbone_config"]["pretrained"] = pretrained
    if preprocessing is not None:
        cfg["data_config"]["preprocessing"].update(preprocessing)
    (d / "training_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return d


def test_prompt_keys_are_read_from_a_plain_export_config(tmp_path, monkeypatch):
    from sleap_nn.inference.exported_network import ExportedNetwork

    d = _prompt_export(
        tmp_path,
        monkeypatch,
        pretrained={"prompt_channels": 5, "prompt_sigma": 12.5, "prompt_vis_power": 2},
    )
    net = ExportedNetwork(d, runtime="onnx", device="cpu")
    assert net.prompt_channels == 5
    assert net.prompt_sigma == pytest.approx(12.5)
    assert net.prompt_vis_power == pytest.approx(2.0)


def test_prompt_vis_power_falls_back_to_preprocessing(tmp_path, monkeypatch):
    from sleap_nn.inference.exported_network import ExportedNetwork

    d = _prompt_export(
        tmp_path,
        monkeypatch,
        pretrained={"prompt_channels": 3},
        preprocessing={"prompt_vis_power": 3.0},
    )
    net = ExportedNetwork(d, runtime="onnx", device="cpu")
    assert net.prompt_channels == 3
    assert net.prompt_sigma == pytest.approx(16.0)  # the default
    assert net.prompt_vis_power == pytest.approx(3.0)


@pytest.mark.parametrize(
    "pretrained",
    [
        {"prompt_channels": "${oc.env:SLEAP_TEST_EXPORT_SECRET}"},
        {"prompt_channels": 5, "prompt_sigma": "${oc.env:SLEAP_TEST_EXPORT_SECRET}"},
        {
            "prompt_channels": 5,
            "prompt_vis_power": "${oc.env:SLEAP_TEST_EXPORT_SECRET}",
        },
    ],
    ids=["prompt_channels", "prompt_sigma", "prompt_vis_power"],
)
def test_export_config_interpolations_are_refused_not_resolved(
    tmp_path, monkeypatch, pretrained
):
    """A shared export's ``${oc.env:...}`` is never evaluated (load_saved_config)."""
    from sleap_nn.inference.exported_network import ExportedNetwork

    monkeypatch.setenv("SLEAP_TEST_EXPORT_SECRET", "7")
    d = _prompt_export(tmp_path, monkeypatch, pretrained=pretrained)
    with pytest.raises(ValueError, match="disallowed OmegaConf interpolation"):
        ExportedNetwork(d, runtime="onnx", device="cpu")


# ─────────────────────────────────────────────────────────────────────────
# View-factored chirality: the swap's index is moved to the outputs' device once
# ─────────────────────────────────────────────────────────────────────────

FLIP_IDX = [1, 0, 2]


def _chirality_export(tmp_path, refined, device="cpu"):
    """A view-factored export on a stand-in graph; ``(network, its raw outputs)``."""
    import torch

    from sleap_nn.inference.exported_network import ExportedNetwork

    d = _folder(
        tmp_path,
        "refined" if refined else "plain",
        {
            **NETWORK_ONLY,
            "n_nodes": len(FLIP_IDX),
            "input_dtype": "float32",
            "chirality_flip_idx": FLIP_IDX,
            "peak_graph": {"chirality_view_factored": True} if refined else None,
        },
    )
    g = torch.Generator().manual_seed(0)
    side = torch.tensor([[0.9], [0.1], [0.8], [0.2]])  # swap rows 0 and 2
    if refined:
        raw = {
            "peaks_px": torch.rand(4, 3, 2, generator=g),
            "peak_vals": torch.rand(4, 3, generator=g),
            "chirality": side,
        }
    else:
        raw = {
            "CenteredInstanceConfmapsHead": torch.rand(4, 3, 5, 5, generator=g),
            "ChiralityHead": side - 0.5,  # a logit
        }
    raw = {k: v.to(device) for k, v in raw.items()}
    net = ExportedNetwork(d, runtime="onnx", device=device, backend=lambda x: dict(raw))
    net.chirality_view_factored = True
    return net, raw


@pytest.mark.parametrize("refined", [False, True])
def test_chirality_swap(tmp_path, refined, monkeypatch):
    import torch

    import sleap_nn.architectures.probpose as probpose

    net, raw = _chirality_export(tmp_path, refined)
    indices = []
    swap = probpose.apply_view_factored_chirality_swap

    def spy(outputs, flip_idx, **kwargs):
        indices.append(flip_idx)
        return swap(outputs, flip_idx, **kwargs)

    monkeypatch.setattr(probpose, "apply_view_factored_chirality_swap", spy)
    image = torch.rand(4, 1, 8, 8)
    for _ in range(2):
        out = net(image)
        for key in ("peaks_px", "peak_vals", "CenteredInstanceConfmapsHead"):
            if key in raw:
                for row in range(4):
                    got = raw[key][row]
                    got = got[FLIP_IDX] if row in (0, 2) else got
                    assert torch.equal(out[key][row], got)
    assert indices[0] is indices[1] and indices[0].tolist() == FLIP_IDX
    assert not net.state_dict()


@pytest.mark.parametrize("refined", [False, True])
def test_chirality_swap_does_not_wait_for_the_gpu(tmp_path, refined):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    net, _ = _chirality_export(tmp_path, refined, device="cuda")
    image = torch.rand(4, 1, 8, 8, device="cuda")
    net(image)
    assert net._flip_idx_t.is_cuda
    torch.cuda.set_sync_debug_mode("error")
    try:
        net(image)
    finally:
        torch.cuda.set_sync_debug_mode("default")
