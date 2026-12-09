"""Per-file exemption from the view-factored left/right swap (`chirality_no_swap`).

`data_config.preprocessing.chirality_no_swap_files` lists training / validation
files whose crops keep their targets in labelled order (for cameras for which the
keypoints' handedness sign is not meaningful, such as a side view). Their samples
carry `chirality_no_swap`, the training module leaves them out of the swap and
trains the chirality logit towards the "do not swap" class for them.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.probpose import (
    apply_chirality_no_swap,
    apply_view_factored_chirality_swap,
    compute_chirality_loss,
    compute_chirality_targets,
)
from sleap_nn.config.data_config import PreprocessingConfig
from sleap_nn.config.training_job_config import verify_training_cfg
from sleap_nn.data.custom_datasets import (
    check_chirality_no_swap_files,
    get_train_val_datasets,
    resolve_chirality_no_swap,
)
from sleap_nn.data.skeleton_pool import config_for_saving
from sleap_nn.data.topdown_warp import WarpCenteredInstanceDataset, render_confmaps
from sleap_nn.training.lightning_modules import (
    LightningModel,
    TopDownCenteredInstanceLightningModule,
)

PARTS = ["nose", "left", "right", "tail"]
CROP = 64

#: One crop's keypoints, ``(K, 2)``: nose up, tail down, left ear at smaller x.
#: Its handedness sign is negative; with the ears exchanged it is positive.
NEG = [[32.0, 10.0], [22.0, 25.0], [42.0, 25.0], [32.0, 55.0]]
POS = [[32.0, 10.0], [42.0, 25.0], [22.0, 25.0], [32.0, 55.0]]
#: Left and right on top of each other (a side view): no sign.
FLAT = [[32.0, 10.0], [32.0, 30.0], [32.0, 30.5], [32.0, 55.0]]


# --------------------------------------------------------------------------- #
# Targets and loss
# --------------------------------------------------------------------------- #
def _targets(kpts):
    return compute_chirality_targets(
        torch.tensor(kpts, dtype=torch.float32), None, 0, 3, [(1, 2)]
    )


def test_apply_chirality_no_swap():
    tg, vm, sg = _targets([NEG, POS, POS, NEG, FLAT, FLAT])
    assert sg.tolist() == [-1.0, 1.0, 1.0, -1.0, 0.0, 0.0]
    assert vm.tolist() == [True, True, True, True, False, False]

    # Nothing exempt: the very same tensors back.
    out = apply_chirality_no_swap(tg, vm, sg, None)
    assert all(a is b for a, b in zip(out, (tg, vm, sg)))

    ex = torch.tensor([False, False, True, True, True, False])
    tg2, vm2, sg2 = apply_chirality_no_swap(tg, vm, sg, ex)
    # Exempt: "do not swap" target, always valid (also without a sign), prior 0.
    assert tg2.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert vm2.tolist() == [True, True, True, True, True, False]
    assert sg2.tolist() == [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def test_exempt_target_is_the_class_auto_does_not_swap():
    """The target exempt samples learn is the class `auto` leaves as predicted."""
    tg, vm, sg = apply_chirality_no_swap(*_targets([POS]), torch.tensor([True]))
    confmaps = torch.arange(4.0).reshape(1, 4, 1, 1)
    flip = torch.tensor([0, 2, 1, 3])
    # A logit on the trained side of the target.
    logit = torch.tensor([[-3.0 if tg.item() == 0.0 else 3.0]])
    out = apply_view_factored_chirality_swap(
        {"CenteredInstanceConfmapsHead": confmaps, "ChiralityHead": logit},
        flip,
        chirality_prior="auto",
    )
    assert torch.equal(out["CenteredInstanceConfmapsHead"], confmaps)
    # `positive` swaps it anyway, `negative` never does.
    pos = apply_view_factored_chirality_swap(
        {"CenteredInstanceConfmapsHead": confmaps}, flip, chirality_prior="positive"
    )
    assert pos["CenteredInstanceConfmapsHead"].flatten().tolist() == [0, 2, 1, 3]


def test_chirality_loss_reports_exempt_samples_apart():
    logits = torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0])
    tg = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0])
    vm = torch.ones(5, dtype=torch.bool)
    ex = torch.tensor([False, False, True, True, False])

    loss, m = compute_chirality_loss(logits, tg, vm, pos_weight=2.0)
    loss_ex, m_ex = compute_chirality_loss(logits, tg, vm, pos_weight=2.0, exempt=ex)
    # Exempt samples are in the loss...
    assert torch.equal(loss, loss_ex)
    assert "chirality_exempt_acc" not in m
    # ...but not in the handedness metrics.
    assert math.isclose(m_ex["chirality_acc"].item(), 2 / 3, rel_tol=1e-6)
    assert m_ex["chirality_pos_count"].item() == 2.0
    assert m_ex["chirality_neg_count"].item() == 1.0
    assert math.isclose(m_ex["chirality_pos_acc"].item(), 0.5)
    assert m_ex["chirality_exempt_count"].item() == 2.0
    assert math.isclose(m_ex["chirality_exempt_acc"].item(), 0.5)

    # No valid sample: the exempt keys are still there.
    _, m0 = compute_chirality_loss(
        logits, tg, torch.zeros(5, dtype=torch.bool), exempt=ex
    )
    assert m0["chirality_exempt_count"].item() == 0.0
    assert math.isnan(m0["chirality_exempt_acc"].item())


def _chirality_logger(no_swap_files, world_size=1, reduce=None):
    logged, stepped = {}, {}
    module = SimpleNamespace(
        stepped=stepped,
        model=SimpleNamespace(chirality_head=object()),
        device=torch.device("cpu"),
        trainer=SimpleNamespace(
            world_size=world_size, strategy=SimpleNamespace(reduce=reduce)
        ),
        _epoch_chirality={},
        _epoch_chirality_exempt={},
        _chirality_no_swap_files=no_swap_files,
        _log_epoch=lambda key, value: stepped.__setitem__(key, value),
        log=lambda key, value, **kw: logged.__setitem__(key, value),
    )
    for name in ("_log_chirality_metrics", "_log_epoch_chirality"):
        method = getattr(TopDownCenteredInstanceLightningModule, name)
        setattr(module, name, method.__get__(module))
    return module, logged


def test_exempt_accuracy_is_pooled_over_the_epoch():
    module, logged = _chirality_logger(True)
    for logits, targets, exempt in (
        ([1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [False, True, True]),
        ([1.0, 1.0, -1.0], [0.0, 0.0, 0.0], [False, True, False]),
    ):
        _, metrics = compute_chirality_loss(
            torch.tensor(logits),
            torch.tensor(targets),
            torch.ones(3, dtype=torch.bool),
            exempt=torch.tensor(exempt),
        )
        module._log_chirality_metrics("val", metrics)
    assert module.stepped == {}  # no per-step accuracy with exempt samples
    module._log_epoch_chirality("val")
    # The overall accuracy leaves the exempt samples out, pooled over the epoch.
    assert logged == {
        "val/chirality_acc": 2 / 3,
        "val/chirality_pos_acc": 1.0,
        "val/chirality_neg_acc": 0.5,
        "val/chirality_exempt_acc": 2 / 3,
    }


def test_exempt_accuracy_is_reduced_on_every_rank():
    """With exempt files, a rank without samples still reduces a (2, 3) tensor."""
    seen = []

    def reduce(x, reduce_op):
        seen.append(tuple(x.shape))
        return x + torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])

    module, logged = _chirality_logger(True, world_size=2, reduce=reduce)
    module._log_epoch_chirality("train")
    assert seen == [(2, 3)]
    assert logged == {"train/chirality_exempt_acc": 0.5}
    # Without exempt files the reduction is the (2, 2) one of before.
    seen.clear()
    module, logged = _chirality_logger(False, world_size=2, reduce=reduce_22)
    module._log_epoch_chirality("train")
    assert logged == {}


def reduce_22(x, reduce_op):
    assert tuple(x.shape) == (2, 2)
    return x


# --------------------------------------------------------------------------- #
# Training module
# --------------------------------------------------------------------------- #
def _module(config, view_factored=True):
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_size = CROP
    cfg.model_config.backbone_config.unet.output_stride = 2
    confmaps = cfg.model_config.head_configs.centered_instance.confmaps
    confmaps.part_names = PARTS
    confmaps.anchor_part = None
    confmaps.output_stride = 2
    confmaps.probpose_head = True
    confmaps.chirality_head = True
    confmaps.chirality_view_factored = view_factored
    confmaps.chirality_loss_weight = 0.5
    confmaps.chirality_anterior_node = "nose"
    confmaps.chirality_posterior_node = "tail"
    confmaps.chirality_bilateral_pairs = [["left", "right"]]
    cfg = verify_training_cfg(cfg)
    torch.manual_seed(0)
    return LightningModel.get_lightning_model_from_config(cfg).train()


def _batch(kpts, no_swap=None):
    """A fixed batch of ``len(kpts)`` crops (seeded images)."""
    g = torch.Generator().manual_seed(0)
    k = torch.tensor(kpts, dtype=torch.float32).unsqueeze(1)  # (B, 1, K, 2)
    b = k.shape[0]
    weights = torch.ones(b, 1, len(PARTS))
    # Node weights that differ per node (all > 0: every point counts as labelled).
    weights[:, 0, 2] = 0.5 + 0.25 * (torch.arange(b) % 2)
    batch = {
        "instance_image": torch.randint(
            0, 255, (b, 1, 1, CROP, CROP), dtype=torch.uint8, generator=g
        ),
        "instance": k,
        "confidence_maps": render_confmaps(k, CROP, 1.5, 2).unsqueeze(1),
        "node_weights": weights,
        "probpose_targets": torch.rand(b, 3, len(PARTS), generator=g),
        "probpose_mask": torch.rand(b, len(PARTS), generator=g),
        "labels_idx": torch.arange(b) % 2,
    }
    if no_swap is not None:
        batch["chirality_no_swap"] = torch.tensor(no_swap)
    return batch


def _spy(module):
    """Record what the confmap loss and the chirality loss see."""
    seen = {}
    loss_fn = module._compute_masked_confmap_loss
    extra_fn = module._extra_train_terms

    def masked_loss(y_preds, y, batch, **kw):
        seen["y"], seen["batch"] = y.detach().clone(), batch
        return loss_fn(y_preds, y, batch, **kw)

    def extra(*args, **kw):
        seen.update({k: kw[k] for k in ("ch_targets", "ch_valid", "ch_exempt")})
        return extra_fn(*args, **kw)

    module._compute_masked_confmap_loss = masked_loss
    module._extra_train_terms = extra
    module.log = lambda *a, **kw: None
    return seen


def test_exempt_crops_keep_labelled_order(config):
    module = _module(config)
    kpts = [NEG, POS, POS, NEG, FLAT, FLAT]
    exempt = [False, False, True, True, True, False]
    batch = _batch(kpts, no_swap=exempt)
    seen = _spy(module)
    module.training_step(batch, 0)

    flip = [0, 2, 1, 3]
    y0 = batch["confidence_maps"].squeeze(1)
    swapped = [1]  # the positive crop that is not exempt
    for i in range(len(kpts)):
        idx = flip if i in swapped else list(range(4))
        assert torch.equal(seen["y"][i], y0[i][idx]), i
        tb = seen["batch"]
        assert torch.equal(tb["instance"][i], batch["instance"][i][:, idx]), i
        assert torch.equal(tb["node_weights"][i], batch["node_weights"][i][:, idx]), i
        assert torch.equal(
            tb["probpose_targets"][i], batch["probpose_targets"][i][:, idx]
        ), i
        assert torch.equal(tb["probpose_mask"][i], batch["probpose_mask"][i][idx]), i

    # Chirality targets: exempt crops learn "do not swap", with or without a sign;
    # the others are as before (the flat one without an exemption has none).
    assert seen["ch_targets"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert seen["ch_valid"].tolist() == [True, True, True, True, True, False]
    assert seen["ch_exempt"].tolist() == exempt


def test_default_off_loss_is_bit_identical(config):
    """No key, or a key with nothing exempt, gives the same loss bit for bit."""
    kpts = [NEG, POS, POS, NEG, FLAT, FLAT]
    losses = []
    for no_swap in (None, [False] * len(kpts)):
        module = _module(config)
        module.log = lambda *a, **kw: None
        losses.append(module.training_step(_batch(kpts, no_swap), 0).detach())
    assert torch.equal(losses[0], losses[1])
    # And an exemption does change it (the positive crop is no longer swapped).
    module = _module(config)
    module.log = lambda *a, **kw: None
    exempt = module.training_step(_batch(kpts, [False, False, True] + [False] * 3), 0)
    assert not torch.equal(losses[0], exempt.detach())


def test_validation_reports_exempt_accuracy(config):
    module = _module(config).eval()
    module.log = lambda *a, **kw: None
    batch = _batch([NEG, POS, FLAT], no_swap=[False, False, True])
    with torch.no_grad():
        module.validation_step(batch, 0)
    sums = module._epoch_chirality_exempt["val"]
    assert sums[1].item() == 1.0  # one exempt sample counted


def test_simcc_exempt_crops_keep_labelled_order(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import sleap_nn.architectures.simcc_head as simcc_head
    from tests.architectures.test_simcc_and_chirality import (
        PARTS as SIMCC_PARTS,
        _simcc_module,
    )

    assert SIMCC_PARTS == ["nose", "left_ear", "right_ear", "tail_base"]
    lm = _simcc_module(tmp_path).train()
    lm.log = lambda *a, **kw: None
    # The module's config sets no body axis: give it one, so crops have a sign.
    lm._chirality_ant_idx, lm._chirality_post_idx = 0, 3
    seen = {}
    kl = simcc_head.compute_simcc_kl_loss

    def spy(x, y, inst, *a, **kw):
        seen["instance"] = inst.detach().clone()
        return kl(x, y, inst, *a, **kw)

    monkeypatch.setattr(simcc_head, "compute_simcc_kl_loss", spy)
    # 128 x 64 crops: both crops positive, the second exempt.
    inst = torch.tensor(
        [[[[32.0, 20.0], [42.0, 35.0], [22.0, 35.0], [32.0, 100.0]]]] * 2
    )
    batch = {
        "instance_image": torch.randint(0, 255, (2, 1, 3, 128, 64), dtype=torch.uint8),
        "instance": inst,
        "probpose_targets": torch.ones(2, 3, 4),
        "probpose_mask": torch.ones(2, 4),
        "chirality_no_swap": torch.tensor([False, True]),
    }
    lm.training_step(batch, 0)
    assert torch.equal(seen["instance"][0], inst[0][:, [0, 2, 1, 3]])
    assert torch.equal(seen["instance"][1], inst[1])


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_validation_and_saving():
    with pytest.raises(ValueError, match="list of file names"):
        PreprocessingConfig(chirality_no_swap_files="side.slp")
    with pytest.raises(ValueError, match="non-empty"):
        PreprocessingConfig(chirality_no_swap_files=["a", ""])
    PreprocessingConfig(chirality_no_swap_files=["a", "b.slp"])

    cfg = OmegaConf.create(
        {"data_config": {"preprocessing": {"chirality_no_swap_files": None}}}
    )
    assert (
        "chirality_no_swap_files"
        not in config_for_saving(cfg).data_config["preprocessing"]
    )
    cfg.data_config.preprocessing.chirality_no_swap_files = ["side"]
    assert config_for_saving(cfg) is cfg


# --------------------------------------------------------------------------- #
# Data path
# --------------------------------------------------------------------------- #
NODES = ["head", "left_hand", "right_hand", "tail"]


def _files(tmp_path, names=("top", "side_a", "side_b")):
    """Labels files saved to disk (so they know their file name)."""
    from tests.data.test_topdown_warp import _labels

    out = []
    for seed, name in enumerate(names):
        labels, _ = _labels(tmp_path, name, seed=seed)
        path = tmp_path / f"{name}.slp"
        labels.save(str(path))
        out.append(sio.load_slp(str(path)))
    return out


def test_resolve_and_check_file_names(tmp_path):
    labels = _files(tmp_path)
    assert resolve_chirality_no_swap(labels, None) is None
    assert resolve_chirality_no_swap(labels, ["side_a", "side_b.slp"]) == [
        False,
        True,
        True,
    ]
    full = str(tmp_path / "top.slp")
    assert resolve_chirality_no_swap(labels, [full]) == [True, False, False]
    check_chirality_no_swap_files(["side_a"], labels)
    with pytest.raises(ValueError, match="match no training or validation file"):
        check_chirality_no_swap_files(["front"], labels)
    other = tmp_path / "other"
    other.mkdir()
    twin = _files(other, names=("side_a",))
    with pytest.raises(ValueError, match="more than one file"):
        check_chirality_no_swap_files(["side_a"], labels, twin)


@pytest.mark.parametrize("flip_p", [0.0, 1.0])
def test_flag_reaches_the_batch_through_the_warp_path(tmp_path, flip_p):
    from sleap_nn.data.instance_cropping import BBoxCropSpec

    labels = _files(tmp_path)
    head = OmegaConf.create(
        {"part_names": NODES, "sigma": 1.5, "output_stride": 2, "anchor_part": None}
    )
    spec = BBoxCropSpec(padding=0.2, bbox_source="instances")
    kw = dict(bbox_crop=spec, gpu_confmaps=True, return_flip=True)
    geo = {"rotation_p": 0.0, "scale_p": 0.0, "flip_p": flip_p}
    ds = WarpCenteredInstanceDataset(
        labels,
        (64, 48),
        head,
        geometric_aug=geo,
        apply_aug=True,
        chirality_no_swap=[False, True, True],
        **kw,
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False)
    batch = next(iter(loader))
    assert batch["chirality_no_swap"].dtype == torch.bool
    assert torch.equal(batch["chirality_no_swap"], batch["labels_idx"] > 0)
    assert bool(batch["flipped"].all()) == (flip_p == 1.0)

    # A flip mirrors the crop and exchanges left and right: the handedness sign
    # of the keypoints stays what it was.
    plain = WarpCenteredInstanceDataset(labels, (64, 48), head, **kw)
    signs = [
        compute_chirality_targets(
            torch.stack([d[i]["instance"] for i in range(len(d))]),
            None,
            0,
            3,
            [(1, 2)],
        )[2]
        for d in (ds, plain)
    ]
    assert torch.equal(signs[0], signs[1])
    assert (signs[0].abs() > 0).any()

    # Without the setting the samples carry no key.
    assert "chirality_no_swap" not in plain[0]
    with pytest.raises(ValueError, match="entries for 3 labels files"):
        WarpCenteredInstanceDataset(
            labels, (64, 48), head, chirality_no_swap=[True], **kw
        )


def _warp_config(tmp_path, pytestconfig, files):
    from tests.data.test_topdown_warp import _two_file_warp_config

    cfg, _ = _two_file_warp_config(tmp_path, pytestconfig)
    paths = [str(tmp_path / f"{n}.slp") for n in files]
    cfg.data_config.train_labels_path = paths
    cfg.data_config.val_labels_path = paths
    cfg.data_config.preprocessing.chirality_no_swap_files = ["side_a", "side_b"]
    cfg.trainer_config.balanced_sampler = {"counts": [1, 1, 1]}
    cfg.trainer_config.train_data_loader.batch_size = 3
    cfg.trainer_config.val_data_loader.batch_size = 3
    cfg.trainer_config.eval = {"enabled": False}
    cfg.trainer_config.visualize_preds_during_training = False
    head = cfg.model_config.head_configs.centered_instance.confmaps
    head.chirality_head = True
    head.chirality_view_factored = True
    head.chirality_anterior_node = "head"
    head.chirality_posterior_node = "tail"
    head.chirality_bilateral_pairs = [["left_hand", "right_hand"]]
    return cfg


def test_get_train_val_datasets_resolves_the_files(tmp_path, pytestconfig):
    names = ("top", "side_a", "side_b")
    labels = _files(tmp_path, names)
    cfg = _warp_config(tmp_path, pytestconfig, names)
    cfg.model_config.head_configs.centered_instance.confmaps.part_names = NODES
    train, val = get_train_val_datasets(labels, labels, cfg)
    assert train.chirality_no_swap.tolist() == [False, True, True]
    assert val.chirality_no_swap.tolist() == [False, True, True]

    # Legacy crops carry it as well.
    cfg.data_config.preprocessing.crop_pipeline = "legacy"
    cfg.data_config.preprocessing.crop_size = 64
    train, _ = get_train_val_datasets(labels, labels, cfg)
    assert train.chirality_no_swap == [False, True, True]
    assert train[0]["chirality_no_swap"] is False

    # Refused where nothing reads it, and for a name that matches no file.
    cfg.data_config.preprocessing.crop_pipeline = "warp"
    cfg.data_config.preprocessing.crop_size = [64, 48]
    bad = cfg.copy()
    bad.data_config.preprocessing.chirality_no_swap_files = ["front"]
    with pytest.raises(ValueError, match="match no training"):
        get_train_val_datasets(labels, labels, bad)
    off = cfg.copy()
    off.model_config.head_configs.centered_instance.confmaps.chirality_view_factored = (
        False
    )
    with pytest.raises(ValueError, match="chirality_view_factored: true"):
        get_train_val_datasets(labels, labels, off)


def test_warp_training_dry_run_with_exempt_files(tmp_path, pytestconfig):
    """A dry run trains and validates on a mix of exempt and other files."""
    from tests.utils.dry_run import dry_run

    names = ("top", "side_a", "side_b")
    _files(tmp_path, names)
    cfg = _warp_config(tmp_path, pytestconfig, names)
    trainer = dry_run(cfg, tmp_path)
    module = trainer.lightning_model
    assert module._chirality_no_swap_files is True
    metrics = trainer.trainer.callback_metrics
    assert torch.isfinite(metrics["train/loss"])
    for stage in ("train", "val"):
        assert f"{stage}/chirality_exempt_acc" in metrics
        assert f"{stage}/chirality_acc" in metrics
