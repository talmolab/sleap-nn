"""Experimental ``bbox_detr`` training options (all off by default).

Gated cross-attention residual (``dca_gate``), keypoint visibility refinement
(``pose_lqe``), training-only denoising queries (``dn_*``), keypoint-aware class
targets (``ksvf_weight``, ``kpt_centerness_weight``), the keypoint matching cost
(``set_cost_kpt``) and its warmup, NWD / small-box weighting / repulsion losses.
Everything is synthetic and runs on the CPU in seconds.
"""

import copy

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sleap_nn.architectures.detr.decoder import DCAGate, DecoderLayer
from sleap_nn.architectures.detr.model import (
    BBoxDetrHead,
    PoseLQERefiner,
    build_bbox_detr_head,
)
from sleap_nn.config.get_config import get_head_configs
from sleap_nn.config.model_config import DetrHeadConfig, DetrKeypointsConfig
from sleap_nn.training.detr import SetCriterion, build_set_criterion
from sleap_nn.training.detr.matcher import HungarianMatcher

HEAD = dict(
    in_channels=8,
    hidden_dim=16,
    num_queries=6,
    group_detr=2,
    dec_layers=2,
    sa_nheads=2,
    ca_nheads=4,
    dim_feedforward=32,
)
ALL_ON = dict(
    pose_lqe=True,
    dn_enabled=True,
    dca_gate=True,
)


def _targets(n=(2, 0), k=3, seed=0):
    """Per-image target dicts with ``n[i]`` boxes and ``k`` keypoints each."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for count in n:
        centers = 0.25 + 0.5 * torch.rand(count, 2, generator=g)
        wh = 0.1 + 0.1 * torch.rand(count, 2, generator=g)
        boxes = torch.cat([centers, wh], dim=-1)
        kpts = (
            centers[:, None, :]
            + 0.3 * (torch.rand(count, k, 2, generator=g) - 0.5) * wh[:, None]
        )
        out.append(
            {
                "labels": torch.zeros(count, dtype=torch.long),
                "boxes": boxes,
                "keypoints": kpts,
                "keypoint_visible": torch.ones(count, k),
                "keypoint_weights": torch.ones(count, k),
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Head: new modules only when asked, identical default weights
# --------------------------------------------------------------------------- #
def test_options_add_only_their_modules_and_keep_default_draws():
    torch.manual_seed(0)
    plain = BBoxDetrHead(**HEAD, num_keypoints=3)
    torch.manual_seed(0)
    full = BBoxDetrHead(**HEAD, num_keypoints=3, **ALL_ON)
    p_sd, f_sd = plain.state_dict(), full.state_dict()
    extra = sorted(set(f_sd) - set(p_sd))
    assert set(p_sd) <= set(f_sd)
    prefixes = ("pose_lqe.", "dn_label_embed.", "dn_pose_embed.")
    assert all(n.startswith(prefixes) or ".dca_gate." in n for n in extra), extra
    assert any(".dca_gate.fc1.weight" in n for n in extra)
    assert {"pose_lqe.fc2.weight", "dn_label_embed.weight"} <= set(extra)
    # Without dca_gate the decoder draws the same weights; the others are built
    # after the existing modules.
    torch.manual_seed(0)
    no_gate = BBoxDetrHead(**HEAD, num_keypoints=3, pose_lqe=True, dn_enabled=True)
    for name, value in p_sd.items():
        assert torch.equal(value, no_gate.state_dict()[name]), name
    # Without keypoints, pose_lqe builds nothing and DN has no pose embedding.
    boxes_only = BBoxDetrHead(**HEAD, **ALL_ON)
    names = set(boxes_only.state_dict())
    assert not any(n.startswith(("pose_lqe.", "dn_pose_embed.")) for n in names)


def test_dca_gate_starts_as_an_equal_mix_and_learns():
    gate = DCAGate(16)
    h, ca = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    torch.testing.assert_close(gate(h, ca), 0.5 * h + 0.5 * ca)
    torch.nn.init.normal_(gate.fc2.weight)
    out = gate(h, ca)
    assert not torch.allclose(out, 0.5 * h + 0.5 * ca)
    out.sum().backward()
    assert gate.fc1.weight.grad.abs().sum() > 0
    # The layer without the gate is the plain residual (unchanged default).
    layer = DecoderLayer(d_model=16, sa_nheads=2, ca_nheads=4)
    assert layer.dca_gate is None


def test_pose_lqe_starts_as_identity_and_refines_visibility():
    refiner = PoseLQERefiner(16)
    feat = torch.randn(2, 16, 4, 4)
    hidden = torch.randn(3, 2, 5, 16)
    points = torch.rand(3, 2, 5, 4, 2)
    offsets = torch.randn(3, 2, 5, 4, 2)
    base = torch.randn(3, 2, 5, 4)
    torch.testing.assert_close(refiner(feat, hidden, points, offsets, base), base)
    torch.nn.init.normal_(refiner.fc2.weight)
    feat.requires_grad_()
    out = refiner(feat, hidden, points, offsets, base)
    assert not torch.allclose(out, base)
    out.sum().backward()
    assert feat.grad.abs().sum() > 0  # local evidence reaches the memory map


# --------------------------------------------------------------------------- #
# Denoising queries
# --------------------------------------------------------------------------- #
def test_prepare_dn_queries_layout_and_mask():
    torch.manual_seed(0)
    head = BBoxDetrHead(**HEAD, num_keypoints=3, dn_enabled=True, dn_num_groups=3)
    targets = _targets(n=(2, 1))
    queries, ref, mask, meta = head.prepare_dn_queries(
        targets, torch.device("cpu"), torch.float32
    )
    groups, pad = meta["num_groups"], meta["single_pad"]
    assert (groups, pad) == (3, 2)
    total = 2 * pad * groups
    assert queries.shape == (2, total, 16) and ref.shape == (2, total, 4)
    assert mask.shape == (2, 1, total, total) and mask.dtype == torch.bool
    # Block diagonal: no query attends to another group.
    gid = torch.arange(total) // (2 * pad)
    cross = gid[:, None] != gid[None, :]
    assert not mask[:, 0][:, cross].any()
    # Image 1 has one target: its padded slots are never attended to (except
    # each one by itself).
    pad_slots = ~meta["valid_mask"][1]
    assert not (
        mask[1, 0][:, pad_slots] & ~torch.eye(total, dtype=torch.bool)[:, pad_slots]
    ).any()
    # Positive indices point at the positive half of every group.
    q0, t0 = meta["pos_indices"][0]
    assert q0.tolist() == [0, 1, 4, 5, 8, 9] and t0.tolist() == [0, 1] * 3
    assert meta["neg_mask"][0].tolist() == ([False] * 2 + [True] * 2) * 3
    assert ((ref > 0) & (ref <= 1)).all()
    assert head.prepare_dn_queries(_targets(n=(0, 0)), "cpu", torch.float32) is None
    # The group count shrinks to respect dn_max_queries.
    small = BBoxDetrHead(**HEAD, dn_enabled=True, dn_num_groups=5, dn_max_queries=8)
    assert small.prepare_dn_queries(targets, "cpu", torch.float32)[3]["num_groups"] == 2


def test_dn_outputs_only_in_training_and_losses_train():
    torch.manual_seed(0)
    cfg = DetrHeadConfig(
        hidden_dim=16,
        num_queries=6,
        group_detr=2,
        dec_layers=2,
        sa_nheads=2,
        ca_nheads=4,
        dim_feedforward=32,
        dn_enabled=True,
        dca_gate=True,
        keypoints=DetrKeypointsConfig(part_names=["a", "b", "c"], pose_lqe=True),
    )
    head = build_bbox_detr_head(cfg, in_channels=8).train()
    criterion = build_set_criterion(cfg).train()
    feats = [torch.randn(2, 8, 4, 4)]
    targets = _targets(n=(2, 1))
    out = head(feats, targets=targets)
    assert "dn_outputs" in out and len(out["dn_outputs"]["aux_outputs"]) == 1
    losses = criterion(out, targets)
    dn_keys = {k for k in losses if k.startswith("loss_dn_")}
    assert {
        "loss_dn_ce",
        "loss_dn_bbox",
        "loss_dn_giou",
        "loss_dn_keypoints",
        "loss_dn_keypoint_vis",
        "loss_dn_ce_0",
    } <= dn_keys
    total = criterion.total_loss(losses)
    assert torch.isfinite(total)
    total.backward()
    assert head.dn_label_embed.weight.grad.abs().sum() > 0
    assert head.dn_pose_embed[0].weight.grad.abs().sum() > 0
    # An all-empty batch logs the same keys at zero.
    head.zero_grad()
    empty = _targets(n=(0, 0))
    out = head(feats, targets=empty)
    assert out["dn_outputs"]["dn_meta"] is None
    losses_empty = criterion(out, empty)
    assert {k for k in losses_empty if k.startswith("loss_dn_")} == dn_keys
    assert all(float(losses_empty[k]) == 0.0 for k in dn_keys)
    # Eval: no denoising pass, whatever the targets.
    head.eval()
    with torch.no_grad():
        assert "dn_outputs" not in head(feats, targets=targets)
    # Without dn_enabled the targets are ignored.
    plain = build_bbox_detr_head(DetrHeadConfig(**HEAD_CFG), in_channels=8).train()
    assert "dn_outputs" not in plain(feats, targets=targets)


HEAD_CFG = dict(
    hidden_dim=16,
    num_queries=6,
    group_detr=2,
    dec_layers=2,
    sa_nheads=2,
    ca_nheads=4,
    dim_feedforward=32,
)


# --------------------------------------------------------------------------- #
# Criterion terms
# --------------------------------------------------------------------------- #
def _one_match_outputs(pred_kpts, pred_box=(0.5, 0.5, 0.2, 0.2)):
    return {
        "pred_logits": torch.zeros(1, 1, 2),
        "pred_boxes": torch.tensor([[list(pred_box)]]),
        "pred_keypoints": pred_kpts[None, None],
        "pred_keypoint_logits": torch.zeros(1, 1, pred_kpts.shape[0]),
    }


def _crit(**attrs):
    crit = SetCriterion(1, losses=("labels", "boxes", "keypoints"))
    for k, v in attrs.items():
        setattr(crit, k, v)
    return crit


def test_keypoint_aware_class_targets():
    from sleap_nn.training.detr.criterion import _build_quality_target

    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        "keypoints": torch.tensor([[[0.45, 0.5], [0.55, 0.5]]]),
        "keypoint_visible": torch.ones(1, 2),
        "keypoint_weights": torch.ones(1, 2),
    }
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    idx = (torch.tensor([0]), torch.tensor([0]))
    iou = torch.tensor([0.5])
    prob = torch.tensor([0.4])
    outputs = _one_match_outputs(target["keypoints"][0].clone())
    args = (outputs, [target], indices, idx, target["boxes"], iou, prob, torch.float32)

    plain = _build_quality_target(_crit(), *args)
    alpha = 0.25
    torch.testing.assert_close(plain, prob**alpha * iou ** (1 - alpha))
    # Perfect keypoints: OKS = 1 and the box center is the points' centroid.
    ksvf = _build_quality_target(_crit(ksvf_weight=0.5), *args)
    torch.testing.assert_close(ksvf, torch.tensor([0.5 * 0.5 + 0.5 * 1.0]))
    ctr = _build_quality_target(_crit(kpt_centerness_weight=0.4), *args)
    torch.testing.assert_close(ctr, torch.tensor([0.6 * 0.5 + 0.4 * 1.0]))
    # Both on: weights scaled to sum to 0.9.
    both = _build_quality_target(
        _crit(ksvf_weight=0.6, kpt_centerness_weight=0.6), *args
    )
    torch.testing.assert_close(both, torch.tensor([0.1 * 0.5 + 0.9 * 1.0]))
    # Warmup turns them off.
    warm = _build_quality_target(_crit(ksvf_weight=0.5, kpt_warmup_active=True), *args)
    torch.testing.assert_close(warm, plain)
    # A target without labelled points keeps the IoU target.
    unl = dict(target, keypoint_weights=torch.zeros(1, 2))
    args_unl = (outputs, [unl], indices, idx, target["boxes"], iou, prob, torch.float32)
    torch.testing.assert_close(
        _build_quality_target(_crit(ksvf_weight=0.5), *args_unl), iou
    )


def test_nwd_and_small_box_weighting():
    from sleap_nn.training.detr.criterion import loss_boxes

    target = {
        "labels": torch.tensor([0, 0]),
        "boxes": torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.3, 0.3, 0.3, 0.3]]),
    }
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": torch.tensor([[[0.51, 0.5, 0.02, 0.02], [0.31, 0.3, 0.3, 0.3]]]),
    }
    indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    one = torch.tensor(1.0)
    base = loss_boxes(_crit(), outputs, [target], indices, one)
    assert set(base) == {"loss_bbox", "loss_giou"}
    nwd = loss_boxes(_crit(nwd_loss_coef=1.0), outputs, [target], indices, one)
    w2 = torch.tensor(0.01)
    expected = 2 * (1 - torch.exp(-torch.sqrt(w2**2 + 1e-8) / 0.035))
    torch.testing.assert_close(nwd["loss_nwd"], expected, atol=1e-5, rtol=1e-4)
    ugs = loss_boxes(_crit(ugs_box_weight_max=2.0), outputs, [target], indices, one)
    # The small box (area 4e-4) gets weight (0.01 / 4e-4) ** 0.25 = 2.24 -> 2.
    l1_small, l1_big = 0.01, 0.01
    torch.testing.assert_close(
        ugs["loss_bbox"],
        torch.tensor(2.0 * l1_small + 1.0 * l1_big),
        rtol=1e-4,
        atol=1e-6,
    )


def test_repulsion_only_for_collapsed_queries():
    from sleap_nn.training.detr.criterion import loss_repulsion

    targets = [
        {
            "labels": torch.tensor([0, 0]),
            "boxes": torch.tensor([[0.40, 0.5, 0.2, 0.2], [0.60, 0.5, 0.2, 0.2]]),
        }
    ]
    indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    crit = _crit().eval()
    apart = {"pred_boxes": targets[0]["boxes"][None].clone()}
    collapsed = {
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.51, 0.5, 0.2, 0.2]]])
    }
    collapsed["pred_boxes"].requires_grad_()
    one = torch.tensor(1.0)
    assert (
        float(loss_repulsion(crit, apart, targets, indices, one)["loss_repulsion"])
        == 0.0
    )
    loss = loss_repulsion(crit, collapsed, targets, indices, one)["loss_repulsion"]
    assert float(loss) > 0
    loss.backward()
    # The gradient pushes the two centers apart along x.
    gx = collapsed["pred_boxes"].grad[0, :, 0]
    assert gx[0] > 0 and gx[1] < 0
    # Matches to the same target in different query groups never repel.
    crit.train()
    crit.group_detr = 2
    grouped = {
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]]])
    }
    split = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    assert (
        float(loss_repulsion(crit, grouped, targets, split, one)["loss_repulsion"])
        == 0.0
    )


def test_build_set_criterion_defaults_and_options():
    plain = build_set_criterion(DetrHeadConfig())
    assert plain.losses == ["labels", "boxes", "cardinality"]
    assert set(plain.weight_dict) == {"loss_ce", "loss_bbox", "loss_giou"}
    assert plain.matcher.cost_kpt == 0.0 and not plain.kpt_warmup_active
    cfg = DetrHeadConfig(
        repulsion_loss_coef=0.5,
        nwd_loss_coef=2.0,
        ugs_box_weight_max=3.0,
        dn_enabled=True,
        dn_loss_weight=0.5,
        keypoints=DetrKeypointsConfig(
            part_names=["a"], set_cost_kpt=1.5, kpt_warmup_epochs=2, ksvf_weight=0.3
        ),
    )
    crit = build_set_criterion(OmegaConf.structured(cfg))
    assert "repulsion" in crit.losses
    assert crit.weight_dict["loss_nwd"] == 2.0
    assert crit.weight_dict["loss_dn_ce"] == 0.5 * cfg.cls_loss_coef
    assert crit.weight_dict["loss_dn_nwd"] == 1.0
    assert crit.ugs_box_weight_max == 3.0 and crit.ksvf_weight == 0.3
    assert crit.matcher.cost_kpt == 1.5
    assert crit.kpt_warmup_active and not crit.matcher.kpt_matching_active


def test_keypoint_matching_cost_changes_the_assignment():
    """Two queries with the same box: only their keypoints tell them apart."""
    box = [0.5, 0.5, 0.2, 0.2]
    good = torch.tensor([[0.45, 0.5], [0.55, 0.5]])
    bad = torch.tensor([[0.55, 0.5], [0.45, 0.5]])
    outputs = {
        "pred_logits": torch.tensor([[[1.0, -5.0], [1.01, -5.0]]]),
        "pred_boxes": torch.tensor([[box, box]]),
        "pred_keypoints": torch.stack([bad, good])[None],
    }
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([box]),
        "keypoints": good[None],
        "keypoint_visible": torch.ones(1, 2),
        "keypoint_weights": torch.ones(1, 2),
    }
    plain = HungarianMatcher()
    kpt = HungarianMatcher(cost_kpt=5.0)
    # Same layer twice: the stacked path is used.
    for matcher in (plain, kpt):
        [[(q, _)], [(q2, _)]] = matcher.match_layers([outputs, outputs], [target])
        assert q.tolist() == q2.tolist()
    # Make the box cost prefer the bad query; the keypoint cost overrides it.
    outputs["pred_logits"] = torch.tensor([[[1.5, -5.0], [1.0, -5.0]]])
    [[(q, _)]] = plain.match_layers([outputs], [target])
    assert q.tolist() == [0]
    [[(q, _)]] = kpt.match_layers([outputs], [target])
    assert q.tolist() == [1]
    kpt.kpt_matching_active = False
    [[(q, _)]] = kpt.match_layers([outputs], [target])
    assert q.tolist() == [0]


# --------------------------------------------------------------------------- #
# Model + LightningModule: training step, warmup, strict reload, export
# --------------------------------------------------------------------------- #
@pytest.fixture
def tiny_backbone():
    from sleap_nn.architectures.detr import DETR_BACKBONES, TinyDetrBackbone

    previous = DETR_BACKBONES.get("unet")
    DETR_BACKBONES["unet"] = lambda cfg: TinyDetrBackbone(
        in_channels=cfg.in_channels, out_channels=16, stride=16
    )
    yield
    if previous is None:
        DETR_BACKBONES.pop("unet", None)
    else:
        DETR_BACKBONES["unet"] = previous


def _model(**detr):
    from sleap_nn.architectures.model import Model

    if "keypoints" in detr:
        detr["keypoints"] = DetrKeypointsConfig(**detr["keypoints"])
    hc = OmegaConf.structured(get_head_configs("bbox_detr"))
    hc.bbox_detr.detr.update(
        categories=["a"],
        hidden_dim=32,
        num_queries=10,
        group_detr=2,
        dec_layers=2,
        sa_nheads=2,
        ca_nheads=4,
        dim_feedforward=64,
        num_select=10,
        **detr,
    )
    return Model(
        backbone_type="unet",
        backbone_config=OmegaConf.create({"in_channels": 1, "output_stride": 16}),
        head_configs=hc.bbox_detr,
        model_type="bbox_detr",
    )


def test_one_training_step_and_strict_reload(tiny_backbone):
    torch.manual_seed(0)
    kpts = {"part_names": ["a", "b"], "pose_lqe": True, "ksvf_weight": 0.3}
    model = _model(
        dn_enabled=True,
        dca_gate=True,
        nwd_loss_coef=1.0,
        ugs_box_weight_max=2.0,
        repulsion_loss_coef=0.5,
        keypoints=kpts,
    ).train()
    detr_cfg = model.head_configs.detr
    criterion = build_set_criterion(detr_cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.rand(2, 1, 64, 64)
    targets = _targets(n=(2, 1), k=2)
    out = model(x, detr_targets=targets)
    losses = criterion(out, targets)
    assert {"loss_nwd", "loss_repulsion", "loss_dn_ce", "loss_dn_nwd"} <= set(losses)
    loss = criterion.total_loss(losses)
    loss.backward()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt.step()
    changed = [
        k for k, v in model.state_dict().items() if not torch.equal(v, before[k])
    ]
    assert any(".dca_gate." in k for k in changed)
    assert any(k.startswith("detr.pose_lqe.") for k in changed)
    assert any(k.startswith("detr.dn_") for k in changed)
    # Strict reload into a freshly built model with the same options.
    fresh = _model(
        dn_enabled=True,
        dca_gate=True,
        nwd_loss_coef=1.0,
        ugs_box_weight_max=2.0,
        repulsion_loss_coef=0.5,
        keypoints=kpts,
    )
    fresh.load_state_dict(model.state_dict(), strict=True)
    model.eval(), fresh.eval()
    with torch.no_grad():
        a, b = model(x), fresh(x)
    assert torch.equal(a["pred_boxes"], b["pred_boxes"])
    assert torch.equal(a["pred_keypoint_logits"], b["pred_keypoint_logits"])
    # A default model does not load it strictly (and vice versa).
    with pytest.raises(RuntimeError):
        _model(keypoints={"part_names": ["a", "b"]}).load_state_dict(
            model.state_dict(), strict=True
        )


def test_inference_options_export_to_onnx(tiny_backbone, tmp_path):
    """dca_gate + pose_lqe (the options that run at inference) export at opset 17."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.wrappers.bbox import BBoxONNXWrapper

    torch.manual_seed(0)
    model = _model(
        dca_gate=True,
        dn_enabled=True,
        keypoints={"part_names": ["a", "b"], "pose_lqe": True},
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    wrapper = BBoxONNXWrapper(model, model_type="bbox_detr").eval()
    path = export_to_onnx(
        wrapper, tmp_path / "detr.onnx", input_shape=(1, 1, 64, 64), opset_version=17
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    assert names == wrapper.output_names
    x = torch.randint(0, 256, (2, 1, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        expected = wrapper(x)
    for name, value in zip(names, session.run(None, {"image": x.numpy()})):
        np.testing.assert_allclose(value, expected[name].numpy(), atol=1e-4, rtol=0)


def test_kpt_warmup_follows_the_epoch():
    from types import SimpleNamespace

    from sleap_nn.training.lightning_modules import BBoxDetrLightningModule

    crit = build_set_criterion(
        DetrHeadConfig(
            keypoints=DetrKeypointsConfig(part_names=["a"], kpt_warmup_epochs=2)
        )
    )
    fake = SimpleNamespace(kpt_warmup_epochs=2, criterion=crit)
    for epoch, active in ((0, True), (1, True), (2, False), (5, False)):
        BBoxDetrLightningModule._sync_kpt_warmup(fake, epoch)
        assert crit.kpt_warmup_active is active
        assert crit.matcher.kpt_matching_active is (not active)


def test_config_defaults_are_off():
    cfg = DetrHeadConfig()
    assert not cfg.dn_enabled and not cfg.dca_gate
    assert cfg.repulsion_loss_coef == cfg.nwd_loss_coef == 0.0
    assert cfg.ugs_box_weight_max == 1.0
    kp = DetrKeypointsConfig(part_names=["a"])
    assert not kp.pose_lqe and kp.set_cost_kpt == kp.ksvf_weight == 0.0
    assert kp.kpt_warmup_epochs == 0 and kp.kpt_centerness_weight == 0.0
    with pytest.raises(ValueError):
        DetrHeadConfig(ugs_box_weight_max=0.5)
    # A config saved before these keys existed still loads (defaults fill in).
    old = OmegaConf.create({"hidden_dim": 16})
    merged = OmegaConf.merge(OmegaConf.structured(DetrHeadConfig), old)
    assert merged.dn_enabled is False and merged.hidden_dim == 16
    assert copy.deepcopy(merged).dca_gate is False


def test_pretrained_vit_detector_runs_at_an_overridden_inference_size(tmp_path):
    """A RoPE ViT bbox_detr trained at 64x64 runs (and exports) at 48x64.

    ``max_height`` / ``max_width`` given at inference override the training
    config's (`_resolve_preprocess_config`); the RoPE position grid follows the
    token grid, so no retraining or weight change is needed.
    """
    pytest.importorskip("transformers")
    from sleap_nn.inference.bbox import BBoxDecoder
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.bbox import BBoxLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
    from sleap_nn.inference.loaders import _resolve_preprocess_config
    from tests.architectures.detr.test_pretrained_detr import (
        _module,
        _training_cfg,
        _write_config,
    )

    cfg = _training_cfg(_write_config(tmp_path, "dinov3"), tmp_path)
    cfg.data_config.preprocessing.resize_mode = "squash"
    model = _module(cfg).model.eval()
    resolved = _resolve_preprocess_config({"max_height": 48, "max_width": 64}, cfg)
    assert (resolved.max_height, resolved.max_width) == (48, 64)

    class _Native(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            out = self.model(x.squeeze(1) / 255.0)
            return {"pred_logits": out["pred_logits"], "pred_boxes": out["pred_boxes"]}

    decoder = BBoxDecoder.from_head_configs(
        "bbox_detr", cfg.model_config.head_configs, score_threshold=0.0
    )
    frame = torch.randint(0, 256, (1, 3, 96, 128), dtype=torch.uint8).float()
    boxes = {}
    for hw in ((64, 64), (48, 64)):
        layer = BBoxLayer(
            backend=TorchBackend(model=_Native(model), device="cpu"),
            decoder=decoder,
            output_stride=16,
            max_stride=32,
            preprocess_config=PreprocessConfig(
                max_height=hw[0], max_width=hw[1], resize_mode="squash"
            ),
            postprocess_config=PostprocessConfig(peak_threshold=0.0, max_instances=5),
        )
        out = layer.predict(frame)
        valid = torch.isfinite(out.pred_bbox_scores[0])
        assert valid.any()
        b = out.pred_bboxes[0][valid]
        assert b[:, [0, 2]].max() <= 127 and b[:, [1, 3]].max() <= 95
        boxes[hw] = b
    assert boxes[(64, 64)].shape[-1] == boxes[(48, 64)].shape[-1] == 4

    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.wrappers.bbox import BBoxONNXWrapper

    wrapper = BBoxONNXWrapper(model, model_type="bbox_detr").eval()
    path = export_to_onnx(
        wrapper, tmp_path / "detr.onnx", input_shape=(1, 3, 48, 64), opset_version=17
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randint(0, 256, (1, 3, 48, 64), dtype=torch.uint8)
    with torch.no_grad():
        expected = wrapper(x)
    for name, value in zip(
        [o.name for o in session.get_outputs()], session.run(None, {"image": x.numpy()})
    ):
        np.testing.assert_allclose(value, expected[name].numpy(), atol=1e-4, rtol=0)


# --------------------------------------------------------------------------- #
# Iterative reference-box refinement
# --------------------------------------------------------------------------- #
def test_iter_box_refine_matches_a_hand_computed_refinement():
    from sleap_nn.architectures.detr.decoder import MLP, Decoder, refine_boxes

    torch.manual_seed(0)
    dec = Decoder(
        num_layers=3, d_model=16, sa_nheads=2, ca_nheads=4, dim_feedforward=32
    )
    embed = MLP(16, 16, 4, num_layers=3)
    with torch.no_grad():
        for p in embed.parameters():
            p.normal_(0, 0.5)  # large deltas: exercise the clamps
    queries = torch.randn(2, 5, 16)
    ref0 = torch.tensor([0.5, 0.5, 0.2, 0.2]).expand(2, 5, 4).clone()
    memory = torch.randn(2, 16, 16)
    plain = dec(queries, ref0, memory, [(4, 4)])
    assert torch.is_tensor(plain)  # the default return is unchanged
    hidden, refs = dec(queries, ref0, memory, [(4, 4)], bbox_embed=embed)
    assert hidden.shape == (3, 2, 5, 16) and refs.shape == (3, 2, 5, 4)
    assert torch.equal(refs[0], ref0)
    torch.testing.assert_close(hidden[0], plain[0])  # layer 0 sees the same ref
    for i in (1, 2):
        d = embed(hidden[i - 1])
        d = torch.cat([d[..., :2], d[..., 2:].clamp(-5.0, 5.0)], dim=-1)
        r = refine_boxes(refs[i - 1], d)
        expected = torch.cat(
            [r[..., :2].clamp(1e-4, 1 - 1e-4), r[..., 2:].clamp(1e-4, 1.0)], dim=-1
        )
        torch.testing.assert_close(refs[i], expected)
        assert not torch.allclose(refs[i], refs[i - 1])
    assert not torch.allclose(hidden[-1], plain[-1])
    assert not refs.requires_grad  # references are detached


def test_iter_box_refine_head_outputs_dn_and_reload():
    torch.manual_seed(0)
    base = dict(**HEAD, num_keypoints=3, dn_enabled=True, pose_lqe=True)
    plain = BBoxDetrHead(**base)
    torch.manual_seed(0)
    refined = BBoxDetrHead(**base, iter_box_refine=True)
    # No parameters: identical keys and initial weights, strict loads both ways.
    assert plain.state_dict().keys() == refined.state_dict().keys()
    refined.load_state_dict(plain.state_dict(), strict=True)
    with torch.no_grad():
        for p in refined.bbox_embed.parameters():
            p.normal_(0, 0.3)
    plain.load_state_dict(refined.state_dict(), strict=True)
    feats = [torch.randn(2, 8, 4, 4)]
    targets = _targets(n=(2, 1))
    plain.train(), refined.train()
    torch.manual_seed(1)
    a = plain(feats, targets=targets)
    torch.manual_seed(1)
    b = refined(feats, targets=targets)
    # Layer 0 is the same; later layers attend around refined boxes.
    torch.testing.assert_close(
        a["aux_outputs"][0]["pred_boxes"], b["aux_outputs"][0]["pred_boxes"]
    )
    assert not torch.allclose(a["pred_boxes"], b["pred_boxes"])
    # The denoising pass refines the same way.
    torch.testing.assert_close(
        a["dn_outputs"]["aux_outputs"][0]["pred_boxes"],
        b["dn_outputs"]["aux_outputs"][0]["pred_boxes"],
    )
    assert not torch.allclose(
        a["dn_outputs"]["pred_boxes"], b["dn_outputs"]["pred_boxes"]
    )
    # The encoder proposals do not depend on it.
    torch.testing.assert_close(
        a["enc_outputs"]["pred_boxes"], b["enc_outputs"]["pred_boxes"]
    )
    crit = build_set_criterion(
        DetrHeadConfig(
            **HEAD_CFG,
            dn_enabled=True,
            iter_box_refine=True,
            keypoints=DetrKeypointsConfig(part_names=["a", "b", "c"]),
        )
    ).train()
    loss = crit.total_loss(crit(b, targets))
    loss.backward()
    assert torch.isfinite(loss)


def test_iter_box_refine_exports_to_onnx(tiny_backbone, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from sleap_nn.export.exporters.onnx_exporter import export_to_onnx
    from sleap_nn.export.wrappers.bbox import BBoxONNXWrapper

    torch.manual_seed(0)
    model = _model(
        iter_box_refine=True,
        dca_gate=True,
        keypoints={"part_names": ["a", "b"], "pose_lqe": True},
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    wrapper = BBoxONNXWrapper(model, model_type="bbox_detr").eval()
    path = export_to_onnx(
        wrapper, tmp_path / "detr.onnx", input_shape=(1, 1, 64, 64), opset_version=17
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randint(0, 256, (2, 1, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        expected = wrapper(x)
    names = [o.name for o in session.get_outputs()]
    for name, value in zip(names, session.run(None, {"image": x.numpy()})):
        np.testing.assert_allclose(value, expected[name].numpy(), atol=1e-4, rtol=0)


# --------------------------------------------------------------------------- #
# "Not visible" loss on unmatched queries
# --------------------------------------------------------------------------- #
def test_unmatched_visibility_loss_and_prior():
    from sleap_nn.training.detr.criterion import loss_keypoints

    kp = DetrKeypointsConfig(part_names=["a", "b"], unmatched_vis_weight=0.5)
    head = build_bbox_detr_head(DetrHeadConfig(**HEAD_CFG, keypoints=kp), in_channels=8)
    torch.testing.assert_close(
        head.keypoint_visibility_embed.bias,
        torch.full((2,), -float(np.log(0.95 / 0.05))),
    )
    plain_head = build_bbox_detr_head(
        DetrHeadConfig(
            **HEAD_CFG, keypoints=DetrKeypointsConfig(part_names=["a", "b"])
        ),
        in_channels=8,
    )
    assert not torch.allclose(
        plain_head.keypoint_visibility_embed.bias, head.keypoint_visibility_embed.bias
    )

    crit = build_set_criterion(DetrHeadConfig(dn_enabled=True, keypoints=kp))
    assert crit.unmatched_vis_weight == 0.5
    assert crit.weight_dict["loss_keypoint_vis_neg"] == 0.5
    assert crit.weight_dict["loss_dn_keypoint_vis_neg"] == 0.5
    logits = torch.tensor([[[2.0, -1.0], [0.0, 3.0]]], requires_grad=True)
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]]),
        "pred_keypoints": torch.rand(1, 2, 2, 2),
        "pred_keypoint_logits": logits,
    }
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        "keypoints": torch.rand(1, 2, 2),
        "keypoint_visible": torch.ones(1, 2),
        "keypoint_weights": torch.ones(1, 2),
    }
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    out = loss_keypoints(crit, outputs, [target], indices, torch.tensor(2.0))
    p = logits[0, 1].detach().sigmoid()
    expected = ((p**2) * torch.nn.functional.softplus(logits[0, 1].detach())).sum() / 4
    torch.testing.assert_close(out["loss_keypoint_vis_neg"], expected)
    out["loss_keypoint_vis_neg"].backward()
    assert logits.grad[0, 0].abs().sum() == 0 and logits.grad[0, 1].abs().sum() > 0
    # Off by default: no key.
    plain = build_set_criterion(
        DetrHeadConfig(keypoints=DetrKeypointsConfig(part_names=["a", "b"]))
    )
    assert "loss_keypoint_vis_neg" not in loss_keypoints(
        plain, outputs, [target], indices, torch.tensor(2.0)
    )


# --------------------------------------------------------------------------- #
# Saved configs from builds with options this release does not implement
# --------------------------------------------------------------------------- #
def _shipped_like_config():
    """A full saved bbox_detr config with the shipped detector's option set."""
    from sleap_nn.config.training_job_config import TrainingJobConfig

    cfg = OmegaConf.structured(TrainingJobConfig())
    hc = OmegaConf.structured(get_head_configs("bbox_detr"))
    hc.bbox_detr.detr.update(
        categories=["a"],
        **{k: v for k, v in HEAD_CFG.items()},
        num_select=6,
        dca_gate=True,
        dn_enabled=True,
        iter_box_refine=True,
        keypoints=DetrKeypointsConfig(
            part_names=["a", "b"], pose_lqe=True, unmatched_vis_weight=0.5
        ),
    )
    cfg.model_config.head_configs = hc
    from sleap_nn.config.model_config import UNetConfig

    cfg.model_config.backbone_config.unet = OmegaConf.structured(
        UNetConfig(in_channels=1, output_stride=16)
    )
    plain = OmegaConf.create(OmegaConf.to_container(cfg))
    detr = plain.model_config.head_configs.bbox_detr.detr
    detr.egss_loss_coef = 0.0
    detr.fsqi_p4_only = False
    return plain


def test_saved_config_with_unsupported_keys_off_loads(tiny_backbone, tmp_path, caplog):
    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.config.utils import load_saved_config
    from sleap_nn.inference.loaders import _load_training_config
    from sleap_nn.training.lightning_modules import LightningModel

    saved = _shipped_like_config()
    OmegaConf.save(saved, tmp_path / "training_config.yaml")
    loaded, _ = _load_training_config(str(tmp_path))
    assert loaded.model_config.head_configs.bbox_detr.detr.egss_loss_coef == 0.0
    verified = verify_training_cfg(load_saved_config(tmp_path / "training_config.yaml"))
    detr = verified.model_config.head_configs.bbox_detr.detr
    assert "egss_loss_coef" not in detr and "fsqi_p4_only" not in detr
    assert detr.iter_box_refine and detr.keypoints.unmatched_vis_weight == 0.5
    module = LightningModel.get_lightning_model_from_config(verified)
    head = module.model.detr
    assert head.iter_box_refine and head.dn_enabled and head.pose_lqe_enabled
    # A checkpoint of that model reloads strictly into one built from the
    # plain saved config (the inference path, which never merges the schema).
    from sleap_nn.architectures.model import Model

    rebuilt = Model(
        backbone_type="unet",
        backbone_config=loaded.model_config.backbone_config.unet,
        head_configs=loaded.model_config.head_configs.bbox_detr,
        model_type="bbox_detr",
    )
    rebuilt.load_state_dict(module.model.state_dict(), strict=True)
    # Pruned-ViT keys at their off value are accepted too.
    from sleap_nn.config.model_config import check_unsupported_saved_keys

    pre = OmegaConf.create(
        {"model_config": {"backbone_config": {"pretrained": {"vit_mlp_dim": None}}}}
    )
    assert check_unsupported_saved_keys(pre) == [
        "model_config.backbone_config.pretrained.vit_mlp_dim"
    ]


@pytest.mark.parametrize(
    "path,value",
    [
        ("model_config.head_configs.bbox_detr.detr.egss_loss_coef", 0.5),
        ("model_config.head_configs.bbox_detr.detr.fsqi_p4_only", True),
    ],
)
def test_saved_config_with_unsupported_keys_on_is_refused(tmp_path, path, value):
    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.inference.loaders import _load_training_config

    saved = _shipped_like_config()
    OmegaConf.update(saved, path, value)
    key = path.rsplit(".", 1)[1]
    with pytest.raises(ValueError, match=key):
        verify_training_cfg(saved)
    OmegaConf.save(saved, tmp_path / "training_config.yaml")
    with pytest.raises(ValueError, match=key):
        _load_training_config(str(tmp_path))
    with pytest.raises(ValueError, match=key):
        build_bbox_detr_head(
            saved.model_config.head_configs.bbox_detr.detr, in_channels=8
        )
    pruned = OmegaConf.create(
        {"model_config": {"backbone_config": {"pretrained": {"vit_num_heads": 3}}}}
    )
    from sleap_nn.config.model_config import check_unsupported_saved_keys

    with pytest.raises(ValueError, match="vit_num_heads"):
        check_unsupported_saved_keys(pruned)


# --------------------------------------------------------------------------- #
# DDP: every trainable parameter gets a gradient on every batch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [(0, 0), (2, 1)], ids=["no-targets", "targets"])
def test_every_parameter_gets_a_gradient(tiny_backbone, n):
    """DDP without find_unused_parameters needs a gradient for every parameter.

    With denoising on, a target-less batch has no denoising queries; its zero
    ``loss_dn_*`` terms are tied to the denoising parameters.
    """
    torch.manual_seed(0)
    model = _model(
        dn_enabled=True,
        dca_gate=True,
        iter_box_refine=True,
        keypoints={
            "part_names": ["a", "b"],
            "pose_lqe": True,
            "unmatched_vis_weight": 0.5,
        },
    ).train()
    criterion = build_set_criterion(model.head_configs.detr).train()
    targets = _targets(n=n, k=2)
    out = model(torch.rand(2, 1, 64, 64), detr_targets=targets)
    loss = criterion.total_loss(criterion(out, targets))
    loss.backward()
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, missing


def test_unknown_saved_detector_keys_warn_at_inference(tmp_path):
    from loguru import logger

    from sleap_nn.config.model_config import unknown_saved_keys
    from sleap_nn.inference.loaders import _load_training_config

    saved = _shipped_like_config()
    assert unknown_saved_keys(saved) == []
    saved.model_config.head_configs.bbox_detr.detr.some_future_option = True
    saved.model_config.head_configs.bbox_detr.detr.keypoints.other_option = 1
    OmegaConf.save(saved, tmp_path / "training_config.yaml")
    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        _load_training_config(str(tmp_path))
    finally:
        logger.remove(handler)
    text = "".join(messages)
    assert "some_future_option" in text and "keypoints.other_option" in text
    assert "IGNORED" in text


def test_predictor_load_warns_once_for_unsupported_and_unknown_keys(
    tiny_backbone, tmp_path
):
    """``Predictor.from_model_paths`` logs config-key warnings once per model."""
    import lightning as L
    from loguru import logger

    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.training.lightning_modules import LightningModel

    saved = _shipped_like_config()
    saved.data_config.preprocessing.max_height = 64
    saved.data_config.preprocessing.max_width = 64
    cfg = verify_training_cfg(saved)
    module = LightningModel.get_lightning_model_from_config(cfg).eval()

    run = tmp_path / "run_warn_once"
    run.mkdir()
    saved.model_config.head_configs.bbox_detr.detr.some_future_option = True
    OmegaConf.save(saved, run / "training_config.yaml")
    torch.save(
        {"state_dict": module.state_dict(), "pytorch-lightning_version": L.__version__},
        run / "best.ckpt",
    )

    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        Predictor.from_model_paths([str(run)], device="cpu")
    finally:
        logger.remove(handler)

    unsupported_logs = [m for m in messages if "egss_loss_coef" in m]
    unknown_logs = [m for m in messages if "some_future_option" in m]
    assert len(unsupported_logs) == 1, unsupported_logs
    assert len(unknown_logs) == 1, unknown_logs


def test_shipped_detector_options_export_through_the_cli_and_typed_graph(
    tiny_backbone, tmp_path
):
    """A bbox_detr model with iter_box_refine, dca_gate and pose_lqe exports through
    `sleap-nn export`, and its fp16 typed graph (what a strongly typed TensorRT
    build compiles) is valid and agrees with fp32 on the matched detections."""
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    import lightning as L
    from click.testing import CliRunner

    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.export.cli import export as export_cmd
    from sleap_nn.export.exporters.tensorrt_exporter import (
        BACKBONE_SCOPE,
        _write_typed_graph,
    )
    from sleap_nn.training.lightning_modules import LightningModel

    saved = _shipped_like_config()
    saved.data_config.preprocessing.max_height = 64
    saved.data_config.preprocessing.max_width = 64
    cfg = verify_training_cfg(saved)
    torch.manual_seed(0)
    module = LightningModel.get_lightning_model_from_config(cfg).eval()
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.1)
    run = tmp_path / "run"
    run.mkdir()
    OmegaConf.save(cfg, run / "training_config.yaml")
    torch.save(
        {"state_dict": module.state_dict(), "pytorch-lightning_version": L.__version__},
        run / "best.ckpt",
    )
    res = CliRunner().invoke(
        export_cmd, [str(run), "-o", str(tmp_path / "out"), "--format", "onnx"]
    )
    assert res.exit_code == 0, res.output
    path = tmp_path / "out" / "model.onnx"
    typed, info = _write_typed_graph(
        path, "fp16", scope=BACKBONE_SCOPE, fp32_islands="attention_logits"
    )
    assert info["graph_validity"] == "valid ONNX (full check)"
    fp32 = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    half = ort.InferenceSession(str(typed), providers=["CPUExecutionProvider"])
    inp = fp32.get_inputs()[0]
    x = np.random.default_rng(0).integers(0, 256, (2, 1, 64, 64))
    x = x.astype(np.float32 if "float" in inp.type else np.uint8)
    names = [o.name for o in fp32.get_outputs()]
    a = dict(zip(names, fp32.run(None, {inp.name: x})))
    b = dict(zip(names, half.run(None, {inp.name: x})))
    assert not any(np.isnan(v).any() for v in b.values())
    # Compare the confident detections, matched by box (raw query slots can
    # permute between precisions).
    for i in range(x.shape[0]):
        score = a["pred_logits"][i].max(-1)
        top = np.argsort(-score)[:3]
        for q in top:
            d = np.abs(b["pred_boxes"][i] - a["pred_boxes"][i][q]).sum(-1)
            assert d.min() < 0.05
