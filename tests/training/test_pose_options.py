"""Experimental top-down pose options in a centered-instance training step.

Every new module (ViT decoder / detail-skip options, ProbPose + EOKS, the cosine
head, the chain-loss suite with its TRACE head) must give every trainable
parameter a gradient on every batch, including degenerate ones (no labelled
point, no ProbPose targets): DDP with ``find_unused_parameters=False`` hangs
otherwise. Offline: a tiny random CLIP vision config is written locally.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf, open_dict

transformers = pytest.importorskip("transformers")

from sleap_nn.config.training_job_config import verify_training_cfg  # noqa: E402
from sleap_nn.training.lightning_modules import LightningModel  # noqa: E402

PARTS = ["a", "b", "c", "d"]
CROP = 64


def _clip_dir(tmp_path):
    config = transformers.CLIPVisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=224,
    )
    path = tmp_path / "clip"
    config.save_pretrained(path)
    return path.as_posix()


def _config(config, model_dir, all_on=True):
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_size = CROP
    cfg.data_config.preprocessing.ensure_rgb = True
    cfg.model_config.backbone_config.unet = None
    pretrained = {
        "model_name": model_dir,
        "weights": False,
        "in_channels": 3,
        "mode": "decoder",
        "vit_decoder": "classic",
        "vit_decoder_channels": 16,
        "output_stride": 4,
        "max_stride": 32,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.25, 0.25, 0.25],
    }
    confmaps = cfg.model_config.head_configs.centered_instance.confmaps
    confmaps.part_names = PARTS
    confmaps.output_stride = 4
    if all_on:
        pretrained.update(
            vit_decoder_norm="group",
            vit_decoder_upsample="pixelshuffle",
            vit_decoder_pepa_tcsu=True,
            vit_detail_skip=True,
            vit_detail_skip_strip=True,
            vit_detail_skip_anchor_gate=True,
        )
        confmaps.probpose_head = True
        confmaps.probpose_eoks_head = True
        confmaps.cosine_head = True
        confmaps.imcorr_head = True
        confmaps.chirality_head = True
        confmaps.chirality_view_factored = True
        confmaps.chirality_anterior_node = "a"
        confmaps.chirality_posterior_node = "d"
        confmaps.chirality_bilateral_pairs = [["b", "c"]]
        cfg.data_config.train_labels_path = ["ds0.slp", "ds1.slp"]
        cfg.trainer_config.dataset_residual_rank = 4
        cfg.trainer_config.dataset_residual_l2 = 0.001
        cfg.trainer_config.chain_losses = {
            "keypoint_chains": [["a", "b", "c", "d"]],
            "scale_pairs": [["a", "d"]],
            "s2hand_enabled": True,
            "blapose_enabled": True,
            "trace_enabled": True,
            "rspose_enabled": True,
            "fisher_split_enabled": True,
            "fisher_split_weight": 0.001,
            "fisher_split_blocks": 2,
            "fisher_split_ema": 0.9,
        }
    cfg.model_config.backbone_config.pretrained = pretrained
    return verify_training_cfg(cfg)


def _batch(b=2, empty=False, probpose=True):
    rng = np.random.default_rng(0)
    kpts = torch.tensor(
        rng.uniform(8, CROP - 8, (b, 1, len(PARTS), 2)), dtype=torch.float32
    )
    weights = torch.ones(b, 1, len(PARTS))
    if empty:
        kpts[:] = float("nan")
        weights[:] = 0.0
    from sleap_nn.data.topdown_warp import render_confmaps

    batch = {
        "instance_image": torch.randint(
            0, 255, (b, 1, 3, CROP, CROP), dtype=torch.uint8
        ),
        "instance": kpts,
        "confidence_maps": render_confmaps(kpts, CROP, 2.0, 4).unsqueeze(1),
        "node_weights": weights,
        "labels_idx": torch.arange(b, dtype=torch.long) % 2,
    }
    if probpose:
        inside = (~torch.isnan(kpts[:, 0, :, 0])).float()
        batch["probpose_targets"] = torch.stack(
            [inside, inside, torch.zeros_like(inside)], dim=1
        )
        batch["probpose_mask"] = weights[:, 0]
    return batch


def _step(module, batch):
    module.zero_grad(set_to_none=True)
    logged = {}
    module.log = lambda k, v, **kw: logged.__setitem__(k, v)
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss), loss
    loss.backward()
    missing = [
        n for n, p in module.named_parameters() if p.requires_grad and p.grad is None
    ]
    return loss, logged, missing


@pytest.mark.parametrize("kind", ["normal", "no_labelled_point", "no_probpose_targets"])
def test_every_parameter_gets_a_gradient(tmp_path, config, kind):
    module = LightningModel.get_lightning_model_from_config(
        _config(config, _clip_dir(tmp_path))
    ).train()
    assert module.model.probpose_head is not None
    assert module.chain_losses is not None and module.chain_losses.trace_head
    batch = _batch(
        empty=kind == "no_labelled_point", probpose=kind != "no_probpose_targets"
    )
    _, logged, missing = _step(module, batch)
    assert not missing, missing[:8]
    if kind == "normal":
        for key in (
            "train/probpose_loss",
            "train/imcorr_loss",
            "train/chirality_loss",
            "train/dataset_residual_l2",
            "train/trace_loss",
            "train/blapose_loss",
            "train/fisher_split_loss",
        ):
            assert any(k.startswith(key) for k in logged), (key, sorted(logged))


#: Keys this release adds to the confmaps head / pretrained backbone sections.
NEW_CONFMAPS_KEYS = (
    "probpose_head",
    "probpose_eoks_head",
    "probpose_loss_weight",
    "probpose_eoks_loss_weight",
    "cosine_head",
    "cosine_scale",
    "imcorr_head",
    "imcorr_proj_channels",
    "imcorr_window",
    "imcorr_hidden_dim",
    "imcorr_max_offset",
    "imcorr_loss_weight",
    "chirality_head",
    "chirality_view_factored",
    "chirality_loss_weight",
    "chirality_anterior_node",
    "chirality_posterior_node",
    "chirality_bilateral_pairs",
)
NEW_PRETRAINED_KEYS = (
    "vit_decoder_norm",
    "vit_decoder_upsample",
    "vit_decoder_pepa_tcsu",
    "vit_decoder_pepa_tcsu_norm",
    "vit_detail_skip",
    "vit_detail_skip_channels",
    "vit_detail_skip_norm",
    "vit_detail_skip_strip",
    "vit_detail_skip_anchor_gate",
    "vit_sage_layers",
    "vit_sage_bottleneck",
    "vit_sage_norm",
)


def test_options_off_leave_the_model_unchanged(tmp_path, config):
    """All options off: same parameters and outputs as a config without the keys."""
    model_dir = _clip_dir(tmp_path)
    off = _config(config, model_dir, all_on=False)
    # A plain (schema-less) copy, as a config saved before these keys reads.
    bare = OmegaConf.create(OmegaConf.to_container(off))
    confmaps = bare.model_config.head_configs.centered_instance.confmaps
    pretrained = bare.model_config.backbone_config.pretrained
    with open_dict(bare):
        for key in NEW_CONFMAPS_KEYS:
            confmaps.pop(key)
        for key in NEW_PRETRAINED_KEYS:
            pretrained.pop(key)
        bare.trainer_config.pop("chain_losses")
        bare.trainer_config.pop("dataset_residual_rank")
        bare.trainer_config.pop("dataset_residual_l2")
    models = []
    for cfg in (off, bare):
        torch.manual_seed(0)
        models.append(LightningModel.get_lightning_model_from_config(cfg).eval())
    plain, without = models
    assert plain.model.probpose_head is None and plain.chain_losses is None
    assert plain.dataset_residual_head is None
    assert plain.model.imcorr_head is None and plain.model.chirality_head is None
    assert not any(
        any(
            tok in n
            for tok in (
                "detail_skip",
                "probpose",
                "imcorr",
                "chirality",
                "dataset_residual",
            )
        )
        for n in plain.state_dict()
    )
    a, b = plain.state_dict(), without.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    x = torch.rand(2, 3, CROP, CROP, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out_a = plain.model(x)["CenteredInstanceConfmapsHead"]
        out_b = without.model(x)["CenteredInstanceConfmapsHead"]
    assert torch.equal(out_a, out_b)


def test_chain_losses_stay_out_of_the_model_state_dict(tmp_path, config):
    module = LightningModel.get_lightning_model_from_config(
        _config(config, _clip_dir(tmp_path))
    )
    with torch.no_grad():
        for p in module.chain_losses.parameters():
            p.fill_(0.5)
    ckpt = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(ckpt)
    assert not any(k.startswith("chain_losses.") for k in ckpt["state_dict"])
    assert ckpt["chain_losses"]
    fresh = LightningModel.get_lightning_model_from_config(
        _config(config, _clip_dir(tmp_path / "b"))
    )
    fresh.on_load_checkpoint(ckpt)  # what Lightning runs before loading
    fresh.load_state_dict(ckpt["state_dict"])
    for p in fresh.chain_losses.parameters():
        assert bool((p == 0.5).all())


def test_chain_losses_need_their_chains(tmp_path, config):
    cfg = _config(config, _clip_dir(tmp_path))
    cfg.trainer_config.chain_losses.keypoint_chains = None
    with pytest.raises(ValueError, match="keypoint_chains"):
        LightningModel.get_lightning_model_from_config(cfg)
    cfg = _config(config, _clip_dir(tmp_path))
    cfg.trainer_config.chain_losses.keypoint_chains = [["a", "zz"]]
    with pytest.raises(ValueError, match="zz"):
        LightningModel.get_lightning_model_from_config(cfg)


def test_older_section_names_fail_unless_listed(tmp_path, config):
    """Old section names are unknown keys; the rename table can accept them."""
    from omegaconf.errors import ConfigKeyError

    from sleap_nn.config.trainer_config import apply_legacy_trainer_sections

    cfg = OmegaConf.to_container(_config(config, _clip_dir(tmp_path)))
    old = cfg["trainer_config"].pop("chain_losses")
    old["chains"] = old.pop("keypoint_chains")
    cfg["trainer_config"]["old_losses"] = old
    with pytest.raises(ConfigKeyError, match="old_losses"):
        verify_training_cfg(OmegaConf.create(cfg))
    renamed = OmegaConf.create(cfg)
    table = {"old_losses": ("chain_losses", {"chains": "keypoint_chains"})}
    assert apply_legacy_trainer_sections(renamed, table)
    migrated = verify_training_cfg(renamed)
    assert migrated.trainer_config.chain_losses.keypoint_chains == [PARTS]


def test_chain_loss_weights_saved_under_another_name_are_recognized(tmp_path, config):
    """A checkpoint holding the suite's weights under another top-level name."""
    module = LightningModel.get_lightning_model_from_config(
        _config(config, _clip_dir(tmp_path))
    )
    sd = {k: v.clone() for k, v in module.state_dict().items()}
    moved = {}
    for k in [k for k in sd if k.startswith("chain_losses.")]:
        moved["older_suite." + k.split(".", 1)[1]] = sd.pop(k).fill_(0.25)
    ckpt = {"state_dict": {**sd, **moved}}
    module.on_load_checkpoint(ckpt)
    module.load_state_dict(ckpt["state_dict"], strict=True)
    assert all(bool((p == 0.25).all()) for p in module.chain_losses.parameters())
    # An inference module (no suite) drops them and still loads strictly.
    plain = LightningModel.get_lightning_model_from_config(
        _config(config, _clip_dir(tmp_path / "b"))
    )
    plain.chain_losses = None
    ckpt = {"state_dict": {**sd, **moved}}
    plain.on_load_checkpoint(ckpt)
    assert not any(k.startswith("older_suite.") for k in ckpt["state_dict"])


def test_chains_by_index(tmp_path, config):
    from sleap_nn.training.chain_losses import compile_chains

    by_name = compile_chains(PARTS, [["a", "b", "c"]], [["a", "d"]])
    by_index = compile_chains(PARTS, [[0, 1, 2]], [[0, 3]])
    for x, y in zip(by_name, by_index):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="out of range"):
        compile_chains(PARTS, [[0, 9]], None)


def test_window_soft_argmax_refinement_is_sub_pixel():
    from sleap_nn.inference.ops.peaks import (
        find_global_peaks,
        window_soft_argmax_refinement,
    )

    yy, xx = torch.meshgrid(torch.arange(32.0), torch.arange(40.0), indexing="ij")
    cms = torch.exp(-((xx - 12.3) ** 2 + (yy - 20.6) ** 2) / 2.0)[None, None]
    rough = torch.tensor([[[12.0, 21.0]]])
    out = window_soft_argmax_refinement(cms, rough)
    assert abs(float(out[0, 0, 0]) - 12.3) < 0.15
    assert abs(float(out[0, 0, 1]) - 20.6) < 0.15
    # Missing peaks stay NaN; a border peak is not pulled inward past the map.
    nan = window_soft_argmax_refinement(cms, torch.full((1, 1, 2), float("nan")))
    assert torch.isnan(nan).all()
    peaks, _ = find_global_peaks(cms, threshold=0.1, refinement="window_soft_argmax")
    torch.testing.assert_close(peaks, out)
    with pytest.raises(ValueError, match="odd"):
        window_soft_argmax_refinement(cms, rough, window=4)


def test_probpose_threshold_drops_points_outside_the_crop():
    from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
    from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig

    cms = torch.zeros(1, 2, 16, 16)
    cms[0, 0, 4, 5] = cms[0, 1, 10, 12] = 1.0
    logits = torch.tensor([[[4.0, 4.0, -4.0], [-4.0, 4.0, 4.0]]])  # node 1 outside

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return {"CenteredInstanceConfmapsHead": cms, "ProbPoseHead": logits}

    def layer(thr):
        return CenteredInstanceLayer(
            backend=TorchBackend(model=Fixed(), device="cpu"),
            output_stride=4,
            max_stride=4,
            preprocess_config=PreprocessConfig(),
            postprocess_config=PostprocessConfig(
                peak_threshold=0.1, refinement="none", probpose_threshold=thr
            ),
        )

    x = torch.zeros(1, 1, 64, 64)
    keep = layer(0.0).predict(x)
    drop = layer(0.5).predict(x)
    assert keep.pred_probpose.shape == (1, 1, 2, 3)
    assert torch.isfinite(keep.pred_keypoints).all()
    assert torch.isfinite(drop.pred_keypoints[0, 0, 0]).all()
    assert torch.isnan(drop.pred_keypoints[0, 0, 1]).all()


def test_dynamic_importance_weights():
    from sleap_nn.training.callbacks import DynamicImportanceSamplingCallback

    cb = DynamicImportanceSamplingCallback(
        ["f0", "f1", "f2"], gamma=1.0, min_mult=0.5, max_mult=3.0, ema=1.0
    )
    w, mult = cb.compute_updated_weights({"f0": 1.0, "f1": 2.0, "f2": 8.0})
    assert w.sum() == pytest.approx(1.0)
    assert mult.tolist() == pytest.approx([1.0 / 2.0, 1.0, 3.0])
    assert w[2] > w[1] > w[0]
    # gamma 0 keeps the configured weights.
    cb0 = DynamicImportanceSamplingCallback(["f0", "f1"], [3.0, 1.0], gamma=0.0)
    w0, _ = cb0.compute_updated_weights({"f0": 1.0, "f1": 5.0})
    assert w0.tolist() == pytest.approx([0.75, 0.25])


def test_saved_weights_reload_strictly_with_identical_outputs_and_losses(
    tmp_path, config
):
    """A checkpoint written with the suite under another name, loaded into a model
    built from the (edited) config: strict load, same outputs, same losses."""
    cfg = _config(config, _clip_dir(tmp_path))
    torch.manual_seed(1)
    src = LightningModel.get_lightning_model_from_config(cfg)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    sd = {k: v.clone() for k, v in src.state_dict().items()}
    for k in [k for k in sd if k.startswith("chain_losses.")]:
        sd["older_suite." + k.split(".", 1)[1]] = sd.pop(k)
    torch.manual_seed(2)
    dst = LightningModel.get_lightning_model_from_config(cfg)
    ckpt = {"state_dict": sd}
    dst.on_load_checkpoint(ckpt)
    dst.load_state_dict(ckpt["state_dict"], strict=True)

    batch = _batch()
    torch.manual_seed(3)
    loss_a, logged_a, _ = _step(src, batch)
    torch.manual_seed(3)
    loss_b, logged_b, _ = _step(dst, batch)
    assert torch.equal(loss_a, loss_b)
    assert {k: float(v) for k, v in logged_a.items()} == {
        k: float(v) for k, v in logged_b.items()
    }
    src.eval(), dst.eval()
    x = batch["instance_image"].float()
    with torch.no_grad():
        out_a, out_b = src(x), dst(x)
    for k in out_a:
        assert torch.equal(out_a[k], out_b[k]), k
