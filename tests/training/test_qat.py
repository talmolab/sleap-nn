"""NVFP4 quantization-aware training (`sleap_nn.training.qat`, `trainer_config.qat`).

The layer, statistics, config and checkpoint tests run everywhere; the ones on a
tiny CLIP encoder need `transformers` (the pretrained-backbones CI job).
"""

from __future__ import annotations

import importlib.util
import json

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sleap_nn.export.quantization import formats as Q
from sleap_nn.export.quantization.calibration import (
    AMAX_CHECKPOINT_KEY,
    AMAX_SIDECAR,
    find_saved_amax,
)
from sleap_nn.training.qat import (
    NVFP4LinearQAT,
    QATAmaxCheckpoint,
    collect_act_amax,
    load_act_amax,
    qat_layers,
    set_quant_enabled,
    unwrap_linears,
    wrap_linears_nvfp4,
)


def _linear(k=64, m=48, seed=0):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(k, m)
    with torch.no_grad():
        lin.weight.mul_(3.0)
    return lin


def test_qat_layer_keeps_the_linear_state_dict():
    lin = _linear()
    qat = NVFP4LinearQAT.from_linear(lin)
    assert qat.weight is lin.weight and qat.bias is lin.bias  # shared, not copied
    assert list(qat.state_dict()) == list(lin.state_dict()) == ["weight", "bias"]
    plain = torch.nn.Linear(64, 48)
    plain.load_state_dict(qat.state_dict(), strict=True)
    assert isinstance(qat.to_linear(), torch.nn.Linear)
    assert not isinstance(qat.to_linear(), NVFP4LinearQAT)
    with pytest.raises(ValueError, match="multiple of block_size"):
        NVFP4LinearQAT(20, 8)


def test_qat_forward_matches_the_engine_math_exactly():
    """eval-mode QAT output == linear(TRT activation quant, exported NVFP4 weight)."""
    lin = _linear()
    qat = NVFP4LinearQAT.from_linear(lin).eval()
    x = torch.randn(2, 7, 64) * 2
    x[:, :2] *= 40.0  # register-token-like spike
    amax = float(x.abs().max())
    qat.set_act_amax(amax)
    y = qat(x)
    # The exporter's weight bytes, decoded (what TensorRT multiplies with).
    packed, scales, g_w = Q.quantize_weight_nvfp4(lin.weight.detach().t().contiguous())
    w_engine = Q.dequantize_nvfp4(packed, scales, g_w, (64, 48)).t().contiguous()
    x_engine = Q.nvfp4_fake_quant(x, Q.nvfp4_global_scale(amax))
    # The QAT layer's operands are the engine's, bit for bit ...
    g_w32 = (lin.weight.detach().abs().amax() / Q.NVFP4_GLOBAL_DIV).clamp_min(1e-6)
    assert torch.equal(Q.nvfp4_fake_quant(lin.weight.detach(), g_w32), w_engine)
    g_a32 = (torch.tensor(amax) / Q.NVFP4_GLOBAL_DIV).clamp_min(1e-6)
    assert torch.equal(Q.nvfp4_fake_quant(x, g_a32), x_engine)
    # ... so is its output (same GEMM on the same operands).
    y_ref = F.linear(x_engine, w_engine, lin.bias)
    assert torch.equal(y, y_ref)


def test_qat_gradients_pass_straight_through():
    lin = _linear()
    qat = NVFP4LinearQAT.from_linear(lin).train()
    x = torch.randn(3, 64, requires_grad=True)
    qat(x).sum().backward()
    # d/dx linear(x, W_q) with STE: W_q^T applied to ones; d/dW: ones^T x_q.
    g_w = (qat.weight.detach().abs().amax() / Q.NVFP4_GLOBAL_DIV).clamp_min(1e-6)
    w_q = Q.nvfp4_fake_quant(qat.weight.detach(), g_w)
    assert torch.allclose(x.grad, torch.ones(3, 48) @ w_q, atol=1e-5)
    assert qat.weight.grad is not None and torch.isfinite(qat.weight.grad).all()


def test_qat_activation_statistics():
    qat = NVFP4LinearQAT.from_linear(_linear(), amax_ema_decay=0.5).train()
    assert qat.act_amax == 0.0
    qat(torch.full((1, 64), 2.0))
    assert qat.act_amax == 2.0
    qat(torch.full((1, 64), 8.0))
    qat(torch.full((1, 64), 1.0))
    assert qat.act_amax == 8.0  # running max
    assert float(qat._amax_ema) == pytest.approx(((2 * 0.5 + 8 * 0.5) * 0.5 + 0.5))
    qat.eval()
    big = torch.full((1, 64), 100.0)
    y = qat(big)  # eval: quantized with the running max, 8 (100 clips)
    g_w = (qat.weight.detach().abs().amax() / Q.NVFP4_GLOBAL_DIV).clamp_min(1e-6)
    w_q = Q.nvfp4_fake_quant(qat.weight.detach(), g_w)
    x_q = Q.nvfp4_fake_quant(big, Q.nvfp4_global_scale(8.0))
    assert float(x_q.max()) < 100.0
    assert torch.equal(y, F.linear(x_q, w_q, qat.bias))
    set_quant_enabled(qat, False)
    assert torch.equal(qat(big), F.linear(big, qat.weight, qat.bias))
    qat.reset_act_stats()
    assert qat.act_amax == 0.0


def test_non_finite_batches_leave_the_statistics_alone():
    """An inf / NaN training batch (an fp16 overflow) is left out of the amax, so
    the next batches are quantized as before (not zeroed), and it is reported."""
    torch.manual_seed(0)
    lin = _linear(32, 8)
    x = torch.randn(4, 32)
    ref = NVFP4LinearQAT.from_linear(lin).train()
    ref(x)
    for bad_value in (float("inf"), float("nan")):
        qat = NVFP4LinearQAT.from_linear(lin).train()
        qat(x)
        before = qat.act_amax
        bad = x.clone()
        bad[0, 0] = bad_value
        qat(bad)
        assert qat.act_amax == before
        y = qat(x)
        assert torch.isfinite(y).all() and not torch.allclose(y, lin.bias.expand_as(y))
        assert torch.equal(y, ref(x))  # as if the bad batch never happened
        ref.reset_act_stats()
        ref(x)
        assert qat.check_nonfinite("fc") == 1
    # A first batch that is non-finite leaves the layer unseeded.
    qat = NVFP4LinearQAT.from_linear(lin).train()
    bad = x.clone()
    bad[0, 0] = float("nan")
    qat(bad)
    assert qat.act_amax == 0.0
    qat(x)
    assert qat.act_amax == pytest.approx(float(x.abs().max()))
    model = torch.nn.Module()
    model.fc = qat
    assert collect_act_amax(model) == {"fc": qat.act_amax}  # still collected


def test_a_non_finite_amax_is_never_dropped():
    model = torch.nn.Module()
    model.fc = NVFP4LinearQAT.from_linear(_linear()).train()
    model.fc(torch.ones(2, 64))
    model.fc._amax_max = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        collect_act_amax(model)
    with pytest.raises(ValueError, match="finite"):
        model.fc.set_act_amax(float("inf"))


class _Encoder(torch.nn.Module):
    """Two linear layers, wrapped by name (no ViT needed)."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(32, 64)
        self.fc2 = torch.nn.Linear(64, 32)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_wrap_and_unwrap_by_target_globs():
    torch.manual_seed(0)
    model = _Encoder()
    keys = list(model.state_dict())
    x = torch.randn(3, 32)
    with torch.no_grad():
        before = model(x)
    assert wrap_linears_nvfp4(model, ["fc*"]) == ["fc1", "fc2"]
    assert list(model.state_dict()) == keys
    set_quant_enabled(model, False)
    with torch.no_grad():
        assert torch.equal(model(x), before)
    set_quant_enabled(model, True)
    model.train()
    model(x)
    amax = collect_act_amax(model)
    assert set(amax) == {"fc1", "fc2"}
    assert wrap_linears_nvfp4(model, ["fc*"]) == []  # idempotent
    assert unwrap_linears(model) == ["fc1", "fc2"]
    plain = _Encoder()
    plain.load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(ValueError, match="matches no nn.Linear"):
        wrap_linears_nvfp4(model, ["*.nothing"])


def test_gradient_checkpointing_is_refused():
    """A recomputed forward would update the statistics twice and quantize the
    backward pass with another scale: refused."""
    model = _Encoder()
    model.grad_checkpointing = True  # timm's flag (HF layers: gradient_checkpointing)
    with pytest.raises(ValueError, match="gradient checkpointing"):
        wrap_linears_nvfp4(model, ["fc*"])


def test_qat_config_defaults_and_validation(config):
    from sleap_nn.config.training_job_config import verify_training_cfg

    cfg = verify_training_cfg(config.copy())
    assert cfg.trainer_config.qat is None
    on = config.copy()
    on.trainer_config.qat = {"amax_ema_decay": 0.9}
    qat = verify_training_cfg(on).trainer_config.qat
    assert (qat.format, qat.block_size, qat.amax_ema_decay) == ("nvfp4", 16, 0.9)
    for bad in ({"format": "mxfp8"}, {"block_size": 32}, {"amax_ema_decay": 1.0}):
        cfg = config.copy()
        cfg.trainer_config.qat = bad
        with pytest.raises(Exception):
            verify_training_cfg(cfg)


def test_amax_checkpoint_callback_resumes(tmp_path):
    model = torch.nn.Module()
    model.fc = NVFP4LinearQAT.from_linear(_linear())
    model.fc.train()
    model.fc(torch.full((1, 64), 5.0))

    class _T:
        global_step = 7
        is_global_zero = True

    module = torch.nn.Module()
    module.model = model
    ckpt = {}
    QATAmaxCheckpoint(tmp_path).on_save_checkpoint(_T(), module, ckpt)
    assert ckpt[AMAX_CHECKPOINT_KEY]["amax"] == {"fc": 5.0}
    assert json.loads((tmp_path / AMAX_SIDECAR).read_text())["global_step"] == 7
    model.fc.reset_act_stats()
    QATAmaxCheckpoint().on_load_checkpoint(_T(), module, ckpt)
    assert model.fc.act_amax == 5.0


def test_the_saved_amax_is_the_maximum_over_ranks(tmp_path):
    """Under DDP each rank sees other batches: ranges seen on any of them are saved,
    layers that ran on another rank only included."""
    model = torch.nn.Module()
    for name in ("a", "b", "c"):
        setattr(model, name, NVFP4LinearQAT.from_linear(_linear()).train())
    model.a(torch.full((1, 64), 5.0))
    other_rank = torch.tensor([3.0, 7.0, 0.0])  # a, b, c

    class _Strategy:
        @staticmethod
        def reduce(t, reduce_op):
            assert reduce_op == "max"
            return torch.maximum(t, other_rank)

    class _T:
        global_step = 7
        is_global_zero = True
        world_size = 2
        strategy = _Strategy()

    module = torch.nn.Module()
    module.model, module.device = model, "cpu"
    ckpt = {}
    QATAmaxCheckpoint(tmp_path).on_save_checkpoint(_T(), module, ckpt)
    assert ckpt[AMAX_CHECKPOINT_KEY]["amax"] == {"a": 5.0, "b": 7.0}
    saved = json.loads((tmp_path / AMAX_SIDECAR).read_text())
    assert saved["amax"] == {"a": 5.0, "b": 7.0}
    assert collect_act_amax(model) == {"a": 5.0}  # this rank's own are untouched


@pytest.mark.parametrize("zipfile", [True, False], ids=["zip", "legacy"])
def test_safetensors_export_reads_the_checkpoint_once(
    tmp_path, monkeypatch, minimal_instance_centered_instance_ckpt, zipfile
):
    """The amax comes from the one load of the weights (which takes legacy non-zip
    checkpoints too), and only into its own file."""
    from safetensors import safe_open

    from sleap_nn.checkpoints import QAT_AMAX_KEY, export_safetensors

    assert QAT_AMAX_KEY == AMAX_CHECKPOINT_KEY
    src = tmp_path / "run"
    src.mkdir()
    cfg = minimal_instance_centered_instance_ckpt / "training_config.yaml"
    (src / cfg.name).write_text(cfg.read_text())
    amax = {"format": "nvfp4_act_amax", "amax": {"x.fc": 2.0}}
    ckpt = {"state_dict": {"model.w": torch.ones(2)}, "global_step": 3}
    real_load, loads = torch.load, []

    def load(*args, **kwargs):
        loads.append(args)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    for name, extra in (("plain", {}), ("qat", {AMAX_CHECKPOINT_KEY: amax})):
        torch.save(
            {**ckpt, **extra},
            src / "best.ckpt",
            _use_new_zipfile_serialization=zipfile,
        )
        loads.clear()
        out = export_safetensors(src, tmp_path / name)
        assert len(loads) == 1
        assert (out / AMAX_SIDECAR).exists() == bool(extra)
        with safe_open(out / "model.safetensors", framework="pt") as f:
            assert AMAX_CHECKPOINT_KEY not in f.metadata()
            assert f.metadata()["global_step"] == "3"
    assert json.loads((out / AMAX_SIDECAR).read_text()) == amax
    # `sleap-nn export --precision nvfp4` reads the checkpoint itself.
    found, source = find_saved_amax(src, src / "best.ckpt")
    assert found == amax["amax"] and source.endswith(AMAX_CHECKPOINT_KEY)


# ---------------------------------------------------------------------------
# A tiny CLIP vision encoder (needs transformers: the pretrained-backbones CI job)
# ---------------------------------------------------------------------------

requires_transformers = pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None,
    reason="needs transformers (the backbones extra)",
)


def _clip_cfg(config, tmp_path, **pretrained):
    from tests.training.test_pose_options import _clip_dir, _config

    cfg = _config(config, _clip_dir(tmp_path), all_on=False)
    for k, v in pretrained.items():
        cfg.model_config.backbone_config.pretrained[k] = v
    return cfg


def _lightning(cfg):
    from sleap_nn.training.lightning_modules import LightningModel

    return LightningModel.get_lightning_model_from_config(cfg)


@requires_transformers
def test_wrap_the_vit_encoder_by_default(tmp_path, config):
    lm = _lightning(_clip_cfg(config, tmp_path))
    keys = list(lm.state_dict())
    x = torch.randint(0, 255, (2, 3, 64, 64)).float()
    lm.eval()
    with torch.no_grad():
        before = lm(x)
    names = wrap_linears_nvfp4(lm.model)
    assert len(names) == 12 and all(".enc." in n for n in names)
    assert list(lm.state_dict()) == keys
    set_quant_enabled(lm.model, False)
    with torch.no_grad():
        assert torch.equal(lm(x), before)  # quantization off == the plain model
    set_quant_enabled(lm.model, True)
    lm.train()
    with torch.no_grad():
        lm(x)
    assert set(collect_act_amax(lm.model)) == set(names)


@requires_transformers
def test_vit_gradient_checkpointing_is_refused(tmp_path, config):
    lm = _lightning(_clip_cfg(config, tmp_path, gradient_checkpointing=True))
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        wrap_linears_nvfp4(lm.model)


@requires_transformers
def test_stage2_distillation_teacher_is_plain(tmp_path, config):
    """Stage 2 copies the student as its teacher: the copy of a QAT student is
    unwrapped (a plain model), the student stays quantized."""
    from sleap_nn.training.distillation import attach_distillation

    lm = _lightning(_clip_cfg(config, tmp_path))
    wrap_linears_nvfp4(lm.model)
    d = attach_distillation(lm, {"stage": 2, "trainable": ["all"]})
    assert not d.frozen_backbone  # the teacher keeps its own encoder
    assert not qat_layers(d.teacher) and len(qat_layers(lm.model)) == 12


@requires_transformers
def test_model_trainer_qat_run(config, tmp_path):
    """A QAT run with EMA: plain-Linear checkpoint keys, amax in the checkpoint and
    beside it, found by the exporter's lookup and kept by a safetensors export; a
    plain build loads it strictly."""
    from sleap_nn.checkpoints import export_safetensors
    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.training.model_trainer import ModelTrainer

    cfg = _clip_cfg(config, tmp_path)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    # A real run on the fixture labels: their own skeleton
    cfg.model_config.head_configs.centered_instance.confmaps.part_names = None
    t = cfg.trainer_config
    t.max_epochs = 1
    t.min_train_steps_per_epoch = 1
    t.train_steps_per_epoch = 1
    t.save_ckpt = True
    t.ckpt_dir = str(tmp_path)
    t.run_name = "qat"
    t.trainer_accelerator = "cpu"
    t.visualize_preds_during_training = False
    t.ema = {"enabled": True, "decay": 0.995, "warmup_steps": 0}
    t.qat = {"amax_ema_decay": 0.9}
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    layers = qat_layers(trainer.lightning_model.model)
    assert len(layers) == 12
    run = tmp_path / "qat"
    best = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    saved = best[AMAX_CHECKPOINT_KEY]
    assert saved["format"] == "nvfp4_act_amax" and set(saved["amax"]) == set(layers)
    assert all(v > 0 for v in saved["amax"].values())
    assert set(json.loads((run / AMAX_SIDECAR).read_text())["amax"]) == set(layers)
    plain_cfg = OmegaConf.load(run / "training_config.yaml")
    plain_cfg.trainer_config.qat = None  # a plain build of the trained model
    plain = _lightning(verify_training_cfg(plain_cfg))
    assert not qat_layers(plain.model)
    plain.load_state_dict(best["state_dict"], strict=True)
    amax, src = find_saved_amax(run, run / "best.ckpt")
    assert amax == saved["amax"] and src.endswith(AMAX_CHECKPOINT_KEY)
    st = export_safetensors(run, tmp_path / "st")
    amax_st, src_st = find_saved_amax(st, st / "model.safetensors")
    assert amax_st == amax and src_st.endswith(AMAX_SIDECAR)
