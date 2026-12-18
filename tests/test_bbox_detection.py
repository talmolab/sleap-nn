"""Tests for the bounding-box detection model types (``bbox_centernet``, ``bbox_ssd``).

Covers the config presets, ground-truth derivation through sleap-io, box geometry
through augmentation, both target encoders, the anchors/head layout contract, the
losses, the decoders (encode -> decode round trips), the COCO-style metrics, and a
train -> predict -> eval run per detection style.
"""

import math

import numpy as np
import pytest
import sleap_io as sio
import torch
from omegaconf import OmegaConf

from sleap_nn.config.get_config import get_head_configs
from sleap_nn.config.model_config import ssd_level_strides
from sleap_nn.data.bboxes import (
    CenterNetTargetEncoder,
    SSDTargetEncoder,
    add_bboxes_to_labels,
    auto_anchor_sizes,
    bboxes_to_corners,
    clip_bboxes,
    corners_to_bboxes,
    decode_boxes,
    encode_boxes,
    frame_bbox_arrays,
    gaussian_radius,
    labels_bbox_categories,
    make_anchors,
    match_anchors,
    resolve_bbox_source,
)
from sleap_nn.evaluation import compute_bbox_metrics
from sleap_nn.inference.bbox import BBoxDecoder, decode_centernet, decode_ssd


def _head_configs(model_type, **leaf_kwargs):
    hc = OmegaConf.structured(get_head_configs(model_type))
    leaf = hc[model_type]["center" if model_type == "bbox_centernet" else "ssd"]
    for k, v in leaf_kwargs.items():
        leaf[k] = v
    return hc


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_bbox_head_config_presets():
    """String and dict presets build the two detector head configs."""
    from sleap_nn.config.utils import get_model_type_from_cfg

    cn = get_head_configs("bbox_centernet")
    assert cn.bbox_centernet.center.output_stride == 4
    assert cn.bbox_centernet.size.loss_weight == 0.1
    assert cn.bbox_centernet.offset.loss_weight == 1.0

    ssd = get_head_configs({"bbox_ssd": {"ssd": {"num_levels": 2, "output_stride": 4}}})
    assert ssd.bbox_ssd.ssd.num_levels == 2
    assert ssd_level_strides(ssd.bbox_ssd.ssd) == [4, 8]
    # Tuple defaults land as lists in an OmegaConf config.
    s = OmegaConf.structured(ssd)
    assert list(s.bbox_ssd.ssd.aspect_ratios) == [0.5, 1.0, 2.0]

    for name, hc in (("bbox_centernet", cn), ("bbox_ssd", ssd)):
        cfg = OmegaConf.create(
            {"model_config": {"head_configs": OmegaConf.structured(hc)}}
        )
        assert get_model_type_from_cfg(cfg) == name


def _stride_cfg(model_type, max_stride, **leaf_kwargs):
    return OmegaConf.create(
        {
            "model_config": {
                "backbone_config": {
                    "unet": {"max_stride": max_stride, "output_stride": 1}
                },
                "head_configs": _head_configs(model_type, **leaf_kwargs),
            }
        }
    )


def test_check_output_strides_bbox():
    """SSD raises max_stride to its deepest level; CenterNet needs one stride."""
    from sleap_nn.config.utils import check_output_strides

    cfg = check_output_strides(
        _stride_cfg("bbox_ssd", 16, output_stride=8, num_levels=3)
    )
    assert cfg.model_config.backbone_config.unet.max_stride == 32
    assert cfg.model_config.backbone_config.unet.output_stride == 8

    cfg = _stride_cfg("bbox_centernet", 16)
    cfg.model_config.head_configs.bbox_centernet.size.output_stride = 2
    with pytest.raises(ValueError, match="share one output_stride"):
        check_output_strides(cfg)


def test_bbox_data_config_validates_source():
    """``bbox_source`` only accepts the known sources."""
    from sleap_nn.config.data_config import DataConfig

    assert DataConfig().bbox_source == "auto"
    with pytest.raises(ValueError):
        DataConfig(bbox_source="poses")


# --------------------------------------------------------------------------- #
# Ground truth from labels
# --------------------------------------------------------------------------- #
def test_add_bboxes_from_instances(minimal_instance):
    """Pose labels get one tight user box per instance (via sleap-io)."""
    labels = sio.load_slp(minimal_instance)
    assert resolve_bbox_source(labels, "auto") == "instances"
    assert add_bboxes_to_labels(labels, source="auto", padding=2.0) == "instances"
    lf = labels[0]
    assert len(lf.bboxes) == len(lf.user_instances) == 2
    for inst, box in zip(lf.user_instances, lf.bboxes):
        pts = inst.numpy()
        assert box.instance is inst
        np.testing.assert_allclose(
            box.xyxy, [*(pts.min(0) - 2.0), *(pts.max(0) + 2.0)], atol=1e-5
        )
    # Labels now carrying boxes resolve to them; re-deriving is a no-op.
    assert resolve_bbox_source(labels, "auto") == "bboxes"
    assert add_bboxes_to_labels(labels, source="auto") == "bboxes"
    assert len(labels[0].bboxes) == 2

    xyxy, classes = frame_bbox_arrays(lf, ["object"])
    assert xyxy.shape == (2, 4) and classes.tolist() == [0, 0]
    assert labels_bbox_categories([labels]) == ["object"]


def test_bbox_categories_and_masks(minimal_instance):
    """Box categories become classes; masks derive boxes from their extent."""
    labels = sio.load_slp(minimal_instance)
    lf = labels[0]
    lf.bboxes = [
        sio.UserBoundingBox.from_xyxy(10, 10, 50, 40, category="mouse"),
        sio.UserBoundingBox.from_xyxy(60, 10, 90, 40, category="fly"),
    ]
    assert labels_bbox_categories([labels]) == ["mouse", "fly"]
    xyxy, classes = frame_bbox_arrays(lf, ["fly", "mouse"])
    assert classes.tolist() == [1, 0]

    mask = np.zeros((384, 384), dtype=bool)
    mask[100:150, 20:80] = True
    lf.masks = [sio.UserSegmentationMask.from_numpy(mask)]
    add_bboxes_to_labels(labels, source="masks")
    assert len(lf.bboxes) == 1
    x1, y1, x2, y2 = lf.bboxes[0].xyxy
    assert (x1, y1) == (20, 100) and x2 >= 79 and y2 >= 149


def test_corners_roundtrip_and_clip():
    """Corners re-box to the same box; clipping drops out-of-frame boxes."""
    xyxy = np.array([[10, 20, 50, 80], [-30, 0, 10, 40]], dtype=np.float32)
    corners = torch.from_numpy(bboxes_to_corners(xyxy))
    assert corners.shape == (2, 4, 2)
    np.testing.assert_allclose(corners_to_bboxes(corners).numpy(), xyxy)

    boxes = torch.tensor([[10.0, 20, 50, 80], [-30, 0, 10, 40], [200, 0, 300, 10]])
    clipped, keep = clip_bboxes(boxes, (100, 100))
    assert keep.tolist() == [True, True, False]  # 1/4 visible -> kept; outside -> no
    assert clipped[1, 0] == 0
    _, keep = clip_bboxes(boxes, (100, 100), min_visible_fraction=0.3)
    assert keep.tolist() == [True, False, False]


# --------------------------------------------------------------------------- #
# Targets
# --------------------------------------------------------------------------- #
def test_gaussian_radius_grows_with_box():
    assert 0 < gaussian_radius(10, 10) < gaussian_radius(40, 40)


def test_centernet_targets():
    """A peak of exactly 1 at each center cell plus size/offset at that cell."""
    enc = CenterNetTargetEncoder(num_classes=2, output_stride=4)
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0], [100.0, 40.0, 140.0, 100.0]])
    t = enc(boxes, torch.tensor([0, 1]), (128, 160))
    assert t["center_heatmap"].shape == (2, 32, 40)
    # Box 0: center (30, 40) px -> (7.5, 10) cells -> cell (7, 10).
    assert t["center_heatmap"][0, 10, 7] == 1.0
    assert t["center_heatmap"][1, 10, 7] < 1.0
    torch.testing.assert_close(t["size_target"][:, 10, 7], torch.tensor([10.0, 10.0]))
    torch.testing.assert_close(t["offset_target"][:, 10, 7], torch.tensor([0.5, 0.0]))
    assert t["reg_mask"].sum() == 2
    assert (t["center_heatmap"] == 1.0).sum() == 2

    # A fixed sigma gives a narrower peak than CenterNet's adaptive radius here.
    narrow = CenterNetTargetEncoder(1, 4, sigma=1.0)(
        boxes[:1], torch.tensor([0]), (128, 160)
    )
    assert (narrow["center_heatmap"] > 0.1).sum() < (t["center_heatmap"][0] > 0.1).sum()


def test_anchor_layout_matches_ssd_head():
    """Anchors line up one-to-one with the SSD head's flattened predictions."""
    from sleap_nn.architectures.model import Model
    from sleap_nn.config.model_config import UNetConfig

    hc = _head_configs(
        "bbox_ssd", output_stride=8, num_levels=3, anchor_sizes=[16, 32, 64]
    )
    enc = SSDTargetEncoder(
        1,
        ssd_level_strides(hc.bbox_ssd.ssd),
        [16, 32, 64],
        [1.0, 1.26],
        [0.5, 1.0, 2.0],
    )
    hc.bbox_ssd.ssd.anchor_scales = [1.0, 1.26]
    backbone = OmegaConf.structured(
        UNetConfig(filters=8, max_stride=32, output_stride=8)
    )
    model = Model("unet", backbone, hc.bbox_ssd, "bbox_ssd")
    out = model(torch.rand(1, 1, 64, 96))["SSDHead"]
    anchors = enc.anchors((64, 96))
    assert out.shape == (1, anchors.shape[0], 2 + 4)
    # First level, first cell, first anchor shape: centered at (4, 4) px.
    a0 = anchors[0]
    assert ((a0[0] + a0[2]) / 2, (a0[1] + a0[3]) / 2) == (4.0, 4.0)
    assert enc.anchors_per_location == 6


def test_box_coding_roundtrip():
    anchors = torch.tensor([[0.0, 0.0, 20.0, 20.0], [10.0, 10.0, 50.0, 30.0]])
    boxes = torch.tensor([[2.0, 3.0, 18.0, 25.0], [12.0, 8.0, 60.0, 33.0]])
    deltas = encode_boxes(boxes, anchors, [0.1, 0.1, 0.2, 0.2])
    torch.testing.assert_close(
        decode_boxes(deltas, anchors, [0.1, 0.1, 0.2, 0.2]), boxes
    )


def test_match_anchors_forces_best_anchor():
    """A box overlapping every anchor poorly is still matched to its best anchor."""
    anchors = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 100.0, 100.0]])
    boxes = torch.tensor([[0.0, 0.0, 30.0, 30.0]])  # IoU 0.11 with anchor 0
    idx, state = match_anchors(boxes, anchors, 0.5, 0.4)
    assert state.tolist() == [1, 0]
    assert idx[0] == 0
    idx, state = match_anchors(torch.zeros((0, 4)), anchors)
    assert state.tolist() == [0, 0]

    # Two boxes sharing a best anchor: the better-fitting one keeps it, the other
    # takes its next-best anchor, so neither is left without a positive.
    anchors = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 14.0, 14.0]])
    boxes = torch.tensor([[0.0, 0.0, 9.0, 9.0], [0.0, 0.0, 11.0, 11.0]])
    idx, state = match_anchors(boxes, anchors, 0.99, 0.0)
    assert state.tolist() == [1, 1]
    assert sorted(idx.tolist()) == [0, 1]


def test_ssd_targets():
    enc = SSDTargetEncoder(2, [8], [16.0], [1.0], [1.0])
    t = enc(torch.tensor([[0.0, 0.0, 16.0, 16.0]]), torch.tensor([1]), (32, 32))
    cls = t["ssd_cls_target"]
    assert cls.shape == (16,)
    assert (cls == 2).sum() >= 1  # class 1 -> logit index 2
    pos = cls == 2
    decoded = decode_boxes(
        t["ssd_box_target"][pos], enc.anchors((32, 32))[pos], enc.variances
    )
    torch.testing.assert_close(
        decoded, torch.tensor([[0.0, 0.0, 16.0, 16.0]]).expand_as(decoded)
    )


def test_auto_anchor_sizes():
    sizes = auto_anchor_sizes(np.linspace(40, 200, 100), 3, [8, 16, 32])
    assert len(sizes) == 3 and sizes[0] < sizes[1] < sizes[2]
    assert sizes[0] == pytest.approx(48.0, rel=0.05)
    assert auto_anchor_sizes(np.zeros(0), 2, [8, 16]) == [32.0, 64.0]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model_type", ["bbox_centernet", "bbox_ssd"])
@pytest.mark.parametrize("augment", [False, True])
def test_bbox_dataset(minimal_instance, model_type, augment):
    """Samples carry padded GT boxes and the style's targets, also under aug."""
    from sleap_nn.data.bboxes import get_bbox_target_encoder
    from sleap_nn.data.custom_datasets import BBoxDataset

    labels = sio.load_slp(minimal_instance)
    add_bboxes_to_labels(labels)
    hc = _head_configs(model_type, categories=["object"])
    if model_type == "bbox_ssd":
        hc.bbox_ssd.ssd.anchor_sizes = [32.0, 64.0, 128.0]
    ds = BBoxDataset(
        labels=[labels],
        target_encoder=get_bbox_target_encoder(model_type, hc),
        categories=["object"],
        max_stride=32,
        geometric_aug=(
            {
                "rotation_min": -30.0,
                "rotation_max": 30.0,
                "affine_p": 1.0,
                "flip_p": 1.0,
            }
            if augment
            else None
        ),
        apply_aug=augment,
    )
    s = ds[0]
    assert s["image"].shape == (1, 1, 384, 384)
    assert s["bboxes"].shape == (2, 4) and s["num_instances"] == 2
    assert s["bbox_classes"].tolist() == [0, 0]
    boxes = s["bboxes"]
    assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()
    assert boxes.min() >= 0 and boxes.max() <= 383
    if not augment:
        gt = torch.from_numpy(frame_bbox_arrays(labels[0], ["object"])[0])
        torch.testing.assert_close(boxes, gt)
    if model_type == "bbox_centernet":
        assert s["center_heatmap"].shape == (1, 96, 96)
        assert s["reg_mask"].sum() == 2
    else:
        assert s["ssd_cls_target"].ndim == 1
        assert (s["ssd_cls_target"] > 0).sum() >= 2


# --------------------------------------------------------------------------- #
# Model + losses
# --------------------------------------------------------------------------- #
def test_centernet_model_heads():
    from sleap_nn.architectures.model import Model
    from sleap_nn.config.model_config import UNetConfig

    hc = _head_configs("bbox_centernet", categories=["a", "b"])
    backbone = OmegaConf.structured(
        UNetConfig(filters=8, max_stride=16, output_stride=4)
    )
    out = Model("unet", backbone, hc.bbox_centernet, "bbox_centernet")(
        torch.rand(2, 1, 64, 64)
    )
    assert out["BBoxCenterHead"].shape == (2, 2, 16, 16)
    assert out["BBoxSizeHead"].shape == (2, 2, 16, 16)
    assert out["BBoxOffsetHead"].shape == (2, 2, 16, 16)


def test_ssd_head_rejects_missing_strides():
    from sleap_nn.architectures.model import Model
    from sleap_nn.config.model_config import UNetConfig

    hc = _head_configs("bbox_ssd", output_stride=4, num_levels=4)
    backbone = OmegaConf.structured(
        UNetConfig(filters=8, max_stride=16, output_stride=4)
    )
    with pytest.raises(ValueError, match="missing"):
        Model("unet", backbone, hc.bbox_ssd, "bbox_ssd")


def test_bbox_losses():
    from sleap_nn.training.losses import (
        compute_centernet_focal_loss,
        compute_masked_l1,
        compute_ssd_loss,
    )

    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 3, 4] = 1.0
    perfect = torch.where(target > 0, torch.tensor(20.0), torch.tensor(-20.0))
    assert compute_centernet_focal_loss(perfect, target) < 1e-4
    assert compute_centernet_focal_loss(torch.zeros_like(target), target) > 0.1

    mask = torch.zeros(1, 1, 8, 8)
    mask[0, 0, 3, 4] = 1.0
    pred, gt = torch.zeros(1, 2, 8, 8), torch.zeros(1, 2, 8, 8)
    gt[0, :, 3, 4] = torch.tensor([2.0, 4.0])
    assert compute_masked_l1(pred, gt, mask) == pytest.approx(3.0, rel=1e-3)

    cls_t = torch.zeros(1, 10, dtype=torch.long)
    cls_t[0, 0] = 1
    cls_t[0, 9] = -1  # ignored
    raw = torch.zeros(1, 10, 2 + 4, requires_grad=True)
    loss, cls_loss, box_loss = compute_ssd_loss(raw, cls_t, torch.zeros(1, 10, 4))
    # 1 positive + 3 hard negatives, uniform logits: 4 * log(2) / 1 positive.
    assert cls_loss.item() == pytest.approx(4 * math.log(2), rel=1e-4)
    assert box_loss.item() == 0.0
    loss.backward()
    assert raw.grad[0, 9].abs().sum() == 0  # ignored anchors get no gradient


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
GT_BOXES = torch.tensor([[12.0, 20.0, 52.0, 68.0], [90.0, 30.0, 150.0, 70.0]])


def test_decode_centernet_inverts_targets():
    """Decoding perfect targets recovers the boxes (to sub-cell precision)."""
    t = CenterNetTargetEncoder(1, 4)(GT_BOXES, torch.tensor([0, 0]), (128, 160))
    boxes, scores, classes = decode_centernet(
        t["center_heatmap"][None],
        t["size_target"][None],
        t["offset_target"][None],
        output_stride=4,
        score_threshold=0.5,
        max_detections=10,
    )
    valid = torch.isfinite(scores[0])
    assert valid.sum() == 2
    got = boxes[0][valid]
    got = got[got[:, 0].argsort()]
    torch.testing.assert_close(got, GT_BOXES, atol=1e-4, rtol=0)
    assert classes[0][valid].tolist() == [0, 0]
    assert boxes.shape == (1, 10, 4) and torch.isnan(boxes[0][~valid]).all()


def test_decode_ssd_inverts_targets():
    """Perfect SSD logits/deltas decode (after NMS) to the GT boxes."""
    enc = SSDTargetEncoder(1, [8, 16], [32.0, 64.0], [1.0, 1.26], [0.5, 1.0, 2.0])
    t = enc(GT_BOXES, torch.tensor([0, 0]), (128, 160))
    cls = t["ssd_cls_target"]
    logits = torch.full((cls.shape[0], 2), -10.0)
    logits[cls <= 0, 0] = 10.0
    logits[cls == 1, 1] = 10.0
    raw = torch.cat([logits, t["ssd_box_target"]], dim=-1)[None]
    boxes, scores, _ = decode_ssd(
        raw,
        enc.anchors((128, 160)),
        enc.variances,
        score_threshold=0.5,
        iou_threshold=0.45,
    )
    valid = torch.isfinite(scores[0])
    assert valid.sum() == 2
    got = boxes[0][valid]
    got = got[got[:, 0].argsort()]
    torch.testing.assert_close(got, GT_BOXES, atol=1e-3, rtol=0)


def test_bbox_decoder_from_config():
    hc = _head_configs("bbox_ssd", categories=["a"], anchor_sizes=[32.0, 64.0, 128.0])
    dec = BBoxDecoder.from_head_configs("bbox_ssd", hc, score_threshold=0.3)
    assert dec.iou_threshold == 0.45 and dec.categories == ["a"]
    hc = _head_configs("bbox_centernet")
    dec = BBoxDecoder.from_head_configs("bbox_centernet", hc)
    assert dec.iou_threshold is None and dec.categories == ["object"]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _frame(gt, pred, scores, gt_cls=None, pred_cls=None):
    gt, pred = np.asarray(gt, float).reshape(-1, 4), np.asarray(pred, float).reshape(
        -1, 4
    )
    return {
        "gt_bboxes": gt,
        "gt_classes": np.zeros(len(gt), int) if gt_cls is None else np.asarray(gt_cls),
        "pred_bboxes": pred,
        "pred_scores": np.asarray(scores, float),
        "pred_classes": (
            np.zeros(len(pred), int) if pred_cls is None else np.asarray(pred_cls)
        ),
    }


def test_compute_bbox_metrics_perfect_and_misses():
    box = [0, 0, 10, 10]
    perfect = compute_bbox_metrics([_frame([box], [box], [0.9])])
    assert perfect["bbox_mAP"] == pytest.approx(1.0)
    assert perfect["bbox_f1"] == pytest.approx(1.0)
    assert perfect["bbox_mean_iou"] == pytest.approx(1.0)

    # One hit + one miss + one false positive (low score, ranked last).
    m = compute_bbox_metrics(
        [
            _frame([box, [20, 20, 30, 30]], [box, [50, 50, 60, 60]], [0.9, 0.1]),
        ]
    )
    assert m["bbox_n_tp"] == 1 and m["bbox_n_fn"] == 1
    assert m["bbox_n_fp"] == 0  # best-F1 threshold stops before the FP
    assert m["bbox_recall"] == pytest.approx(0.5)
    assert m["bbox_AP50"] == pytest.approx(0.5, abs=0.01)

    # A shifted box: IoU 0.68 counts at 0.5 but not at 0.75.
    shifted = compute_bbox_metrics([_frame([box], [[1, 1, 11, 11]], [0.9])])
    assert shifted["bbox_AP50"] == pytest.approx(1.0)
    assert shifted["bbox_AP75"] == pytest.approx(0.0)

    # A detection of the wrong class is a FP and a FN.
    wrong = compute_bbox_metrics(
        [_frame([box], [box], [0.9], gt_cls=[0], pred_cls=[1])], num_classes=2
    )
    assert wrong["bbox_AP50"] == pytest.approx(0.0)
    empty = compute_bbox_metrics([_frame([box], np.zeros((0, 4)), [])])
    assert empty["bbox_recall"] == 0.0 and empty["bbox_n_fn"] == 1


def test_run_evaluation_bbox(minimal_instance, tmp_path):
    """``match_method="bbox"`` scores predicted boxes against pose-derived GT."""
    from sleap_nn.evaluation import run_evaluation

    gt = sio.load_slp(minimal_instance)
    lf = gt[0]
    pred_boxes = []
    for inst in lf.user_instances:
        x1, y1, x2, y2 = inst.to_bbox().xyxy
        pred_boxes.append(
            sio.PredictedBoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, score=0.8)
        )
    pr = sio.Labels(
        videos=gt.videos,
        labeled_frames=[
            sio.LabeledFrame(video=lf.video, frame_idx=lf.frame_idx, bboxes=pred_boxes)
        ],
    )
    pred_path = tmp_path / "pred.slp"
    pr.save(pred_path.as_posix())
    m = run_evaluation(
        minimal_instance.as_posix(),
        pred_path.as_posix(),
        match_method="auto",
        save_metrics=(tmp_path / "metrics.npz").as_posix(),
    )
    assert m["bbox_mAP"] == pytest.approx(1.0)
    assert (tmp_path / "metrics.json").exists()


def test_outputs_to_bboxes_categories():
    from sleap_nn.inference.outputs import Outputs

    out = Outputs(
        pred_bboxes=torch.tensor([[[0.0, 0, 10, 10], [float("nan")] * 4]]),
        pred_bbox_scores=torch.tensor([[0.7, float("nan")]]),
        pred_bbox_classes=torch.tensor([[1, -1]]),
    )
    boxes = out.to_bboxes(0, categories=["mouse", "fly"])
    assert len(boxes) == 1 and boxes[0].category.name == "fly"
    assert boxes[0].score == pytest.approx(0.7)
    assert out.to_bboxes(0, categories=["object"])[0].category is None
    labels = out.to_labels(skeleton=None, bbox_categories=["mouse", "fly"])
    assert len(labels[0].bboxes) == 1 and labels.skeletons == []


# --------------------------------------------------------------------------- #
# Train -> predict -> eval
# --------------------------------------------------------------------------- #
def _bbox_train_config(config, model_type, tmp_path):
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_size = None
    cfg.data_config.augmentation_config.geometric["flip_p"] = 0.5
    cfg.model_config.backbone_config.unet.max_stride = 32
    cfg.model_config.backbone_config.unet.output_stride = 4
    cfg.model_config.head_configs = OmegaConf.structured(get_head_configs(model_type))
    if model_type == "bbox_ssd":
        cfg.model_config.head_configs.bbox_ssd.ssd.output_stride = 8
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.max_epochs = 2
    cfg.trainer_config.min_train_steps_per_epoch = 2
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = model_type
    cfg.trainer_config.visualize_preds_during_training = True
    cfg.trainer_config.eval = {"enabled": True, "frequency": 1}
    return cfg


@pytest.mark.parametrize("model_type", ["bbox_centernet", "bbox_ssd"])
def test_bbox_train_predict_eval(
    config, minimal_instance, tmp_path, model_type, capsys
):
    """Train on pose labels (boxes derived), reload, predict boxes, evaluate."""
    from sleap_nn.evaluation import _write_metrics, run_evaluation
    from sleap_nn.inference.layers.bbox import BBoxLayer
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.training.model_trainer import ModelTrainer

    cfg = _bbox_train_config(config, model_type, tmp_path)
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    # Eval is on, so the best checkpoint is picked on box mAP, not val loss.
    assert trainer.trainer.checkpoint_callback.monitor == "eval/val/bbox_mAP"
    run_dir = tmp_path / model_type
    assert (run_dir / "best.ckpt").exists()
    saved = OmegaConf.load(run_dir / "training_config.yaml")
    leaf = (
        saved.model_config.head_configs.bbox_centernet.center
        if model_type == "bbox_centernet"
        else saved.model_config.head_configs.bbox_ssd.ssd
    )
    assert list(leaf.categories) == ["object"]
    if model_type == "bbox_ssd":
        assert len(leaf.anchor_sizes) == leaf.num_levels  # auto-sized + saved
    log = (run_dir / "training_log.csv").read_text()
    assert "eval/val/bbox_mAP" in log

    pred = Predictor.from_model_paths(
        [run_dir.as_posix()], device="cpu", peak_threshold=0.0
    )
    assert isinstance(pred.layer, BBoxLayer)
    labels = pred.predict(minimal_instance.as_posix())
    assert len(labels) == 1
    boxes = labels[0].bboxes
    assert boxes and all(isinstance(b, sio.PredictedBoundingBox) for b in boxes)
    assert len(boxes) <= 100
    assert all(0 <= b.x1 < b.x2 <= 384 and 0 <= b.y1 < b.y2 <= 384 for b in boxes)
    out = tmp_path / "pred.slp"
    labels.save(out.as_posix())
    reloaded = sio.load_slp(out.as_posix())
    assert len(reloaded[0].bboxes) == len(boxes)

    m = run_evaluation(minimal_instance.as_posix(), out.as_posix(), match_method="bbox")
    assert m is not None and 0.0 <= m["bbox_mAP"] <= 1.0 and m["n_gt"] == 2

    # `sleap-nn model-info` shows the box head and box metrics.
    from sleap_nn.model_info import print_model_info

    _write_metrics(run_dir / "metrics.val.0.npz", m)
    capsys.readouterr()
    print_model_info(run_dir.as_posix())
    info = capsys.readouterr().out
    style = "CenterNet" if model_type == "bbox_centernet" else "SSD"
    assert f"Bounding Box ({style})" in info and f"{style} boxes" in info
    assert "AP50" in info and "mOKS" not in info

    # The legacy pose pipeline points at `sleap-nn predict` instead.
    from sleap_nn.legacy_predict import run_inference

    with pytest.raises(ValueError, match="Bounding-box models are not supported"):
        run_inference(
            data_path=minimal_instance.as_posix(),
            model_paths=[run_dir.as_posix()],
            make_labels=True,
        )

    # The NMS knob reaches the decoder; tracking runs on the boxes themselves.
    nms = Predictor.from_model_paths(
        [run_dir.as_posix()], device="cpu", bbox_nms_iou=0.3
    )
    assert nms.layer.decoder.iou_threshold == pytest.approx(0.3)
    default_iou = 0.45 if model_type == "bbox_ssd" else None
    assert pred.layer.decoder.iou_threshold == default_iou
    from sleap_nn.inference.tracking import TrackerConfig

    nms.tracker_config = TrackerConfig(
        features_explicit=False, scoring_method_explicit=False
    )
    tracked = nms.predict(minimal_instance.as_posix())
    boxes = [b for lf in tracked for b in lf.bboxes]
    assert all(b.track is not None for b in boxes)
    assert {b.track for b in boxes} <= set(tracked.tracks)

    _check_onnx_export_parity(run_dir, minimal_instance, labels, tmp_path)


@pytest.mark.parametrize("model_type", ["bbox_centernet", "bbox_ssd"])
def test_bbox_dry_run(config, tmp_path, model_type):
    """A dry run of a box detector takes one training and one validation batch
    through the configured image cache and leaves nothing behind."""
    from sleap_nn.training.lightning_modules import (
        BBoxCenterNetLightningModule,
        BBoxSSDLightningModule,
    )
    from tests.utils.dry_run import dry_run

    cfg = _bbox_train_config(config, model_type, tmp_path)
    cfg.data_config.data_pipeline_fw = "torch_dataset_cache_img_disk"
    cfg.data_config.cache_img_path = (tmp_path / "cache").as_posix()
    trainer = dry_run(cfg, tmp_path)
    expected = {
        "bbox_centernet": BBoxCenterNetLightningModule,
        "bbox_ssd": BBoxSSDLightningModule,
    }[model_type]
    assert isinstance(trainer.lightning_model, expected)
    assert torch.isfinite(trainer.trainer.callback_metrics["train/loss"])


def _box_only_labels(minimal_instance, boxes_on_frames):
    """Frames with user boxes and no pose instance, one per entry of
    ``boxes_on_frames`` (``False``: a frame without boxes)."""
    labels = sio.load_slp(minimal_instance.as_posix())
    lf = labels[0]
    corners = [
        (*np.nanmin(inst.numpy(), axis=0), *np.nanmax(inst.numpy(), axis=0))
        for inst in lf.instances
    ]
    frames = [
        sio.LabeledFrame(
            video=lf.video,
            frame_idx=lf.frame_idx,
            bboxes=[sio.UserBoundingBox.from_xyxy(*c) for c in corners if has_boxes],
        )
        for has_boxes in boxes_on_frames
    ]
    return sio.Labels(videos=labels.videos, labeled_frames=frames)


def test_bbox_dry_run_takes_its_batches_from_frames_with_boxes(
    config, minimal_instance, tmp_path
):
    """Box files may hold no pose instance, and frames without boxes. A dry run
    cuts every file to one batch of frames that have boxes. Cut to the file's
    first frames instead, such a file has no sample left for the balanced sampler
    (or, alone, for the dataset), although the whole file trains."""
    from sleap_nn.data.topdown_warp import BalancedDataLoader
    from tests.utils.dry_run import dry_run

    cfg = _bbox_train_config(config, "bbox_centernet", tmp_path)
    cfg.trainer_config.train_data_loader.batch_size = 2
    cfg.trainer_config.balanced_sampler = {"counts": [1, 1]}
    train = [
        sio.load_slp(minimal_instance.as_posix()),  # boxes derived from its poses
        _box_only_labels(minimal_instance, [False, False, True, True, True]),
    ]
    val = [_box_only_labels(minimal_instance, [False, True])]
    trainer = dry_run(cfg, tmp_path, train_labels=train, val_labels=val)
    loader = trainer.trainer.train_dataloader
    assert isinstance(loader, BalancedDataLoader)
    # One batch of frames per file, all with boxes: each is a sample.
    assert np.bincount(loader.dataset.labels_idx).tolist() == [1, 2]
    assert len(trainer.trainer.val_dataloaders.dataset) == 1


def _check_onnx_export_parity(run_dir, slp_path, torch_labels, tmp_path):
    """ONNX export decodes (with the shared BBoxDecoder) to the PyTorch boxes."""
    pytest.importorskip("onnxruntime")
    from click.testing import CliRunner

    from sleap_nn.evaluation import bbox_iou_matrix
    from sleap_nn.export.cli import export
    from sleap_nn.inference.layers.bbox import ExportedBBoxLayer
    from sleap_nn.inference.predictor import Predictor

    out_dir = tmp_path / "exported"
    result = CliRunner().invoke(
        export, [str(run_dir), "-o", str(out_dir), "--peak-threshold", "0.0"]
    )
    assert result.exit_code == 0, result.output
    meta = __import__("json").loads((out_dir / "export_metadata.json").read_text())
    assert meta["class_names"] == ["object"]

    pred = Predictor.from_export_dir(out_dir, runtime="onnx", device="cpu")
    assert isinstance(pred.layer, ExportedBBoxLayer)
    onnx_labels = pred.predict(slp_path.as_posix())
    a = np.array([b.xyxy for b in torch_labels[0].bboxes]).reshape(-1, 4)
    b = np.array([b.xyxy for b in onnx_labels[0].bboxes]).reshape(-1, 4)
    assert len(a) == len(b)
    if len(a):
        # Each exported box has a near-identical native box.
        assert (bbox_iou_matrix(b, a).max(axis=1) > 0.99).mean() >= 0.9


def _synthetic_two_class_labels(tmp_path, n_frames=6):
    """Image-sequence labels: a bright square ("a") and a dim one ("b") per frame,
    plus one user-confirmed negative frame with nothing in it."""
    from PIL import Image

    rng = np.random.default_rng(0)
    paths, lfs = [], []
    for i in range(n_frames + 1):
        img = rng.integers(0, 20, size=(128, 128), dtype=np.uint8)
        boxes = []
        if i < n_frames:
            for name, value in (("a", 250), ("b", 120)):
                x, y = rng.integers(5, 90, size=2)
                s = int(rng.integers(16, 30))
                img[y : y + s, x : x + s] = value
                boxes.append(
                    sio.UserBoundingBox.from_xyxy(
                        float(x),
                        float(y),
                        float(x + s - 1),
                        float(y + s - 1),
                        category=name,
                    )
                )
        path = tmp_path / f"frame_{i:02d}.png"
        Image.fromarray(img).save(path)
        paths.append(path.as_posix())
        lfs.append((i, boxes))
    video = sio.Video.from_filename(paths)
    frames = []
    for i, boxes in lfs:
        lf = sio.LabeledFrame(video=video, frame_idx=i, bboxes=boxes)
        if not boxes:
            lf.is_negative = True
        frames.append(lf)
    labels = sio.Labels(videos=[video], labeled_frames=frames)
    out = tmp_path / "boxes.slp"
    labels.save(out.as_posix())
    return out


@pytest.mark.parametrize("model_type", ["bbox_centernet", "bbox_ssd"])
def test_bbox_multiclass_and_negatives(config, tmp_path, model_type):
    """Categories become classes end to end; negative frames are background samples."""
    from sleap_nn.data.custom_datasets import get_train_val_datasets
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.training.model_trainer import ModelTrainer

    path = _synthetic_two_class_labels(tmp_path)
    cfg = _bbox_train_config(config, model_type, tmp_path)
    cfg.data_config.train_labels_path = [path.as_posix()]
    cfg.data_config.val_labels_path = [path.as_posix()]
    cfg.data_config.use_negative_frames = True
    cfg.data_config.augmentation_config = None
    cfg.trainer_config.max_epochs = 1
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    saved = OmegaConf.load(tmp_path / model_type / "training_config.yaml")
    leaf = (
        saved.model_config.head_configs.bbox_centernet.center
        if model_type == "bbox_centernet"
        else saved.model_config.head_configs.bbox_ssd.ssd
    )
    assert list(leaf.categories) == ["a", "b"]

    train_ds, _ = get_train_val_datasets(
        [sio.load_slp(path.as_posix())], [sio.load_slp(path.as_posix())], saved
    )
    assert len(train_ds) == 7  # 6 positives + 1 negative
    neg = train_ds[6]
    assert neg["num_instances"] == 0 and neg["is_negative"]
    pos = train_ds[0]
    assert sorted(pos["bbox_classes"][: pos["num_instances"]].tolist()) == [0, 1]
    if model_type == "bbox_centernet":
        assert pos["center_heatmap"].shape[0] == 2
        assert neg["center_heatmap"].sum() == 0
    else:
        assert (neg["ssd_cls_target"] > 0).sum() == 0
        assert set(pos["ssd_cls_target"].unique().tolist()) >= {0, 1, 2}

    pred = Predictor.from_model_paths(
        [(tmp_path / model_type).as_posix()], device="cpu", peak_threshold=0.0
    )
    assert pred.layer.categories == ["a", "b"]
    # Raw outputs: an untrained size head may regress ~0-size boxes, which the
    # decoder drops after clipping, so check class ids before box filtering.
    outputs = pred.predict(path.as_posix(), make_labels=False)
    classes = torch.cat([o.pred_bbox_classes.flatten() for o in outputs])
    scores = torch.cat([o.pred_bbox_scores.flatten() for o in outputs])
    assert set(classes[torch.isfinite(scores)].tolist()) <= {0, 1}


@pytest.mark.parametrize("n_classes", [1, 2])
def test_centernet_module_loss_is_per_sample(n_classes):
    """Perfect logits for a batch of DIFFERENT targets give ~zero losses.

    Guards against broadcasting a (B, h, w) target against (B, 1, h, w) logits,
    which scores every image against every other image's heatmap.
    """
    from sleap_nn.training.lightning_modules import BBoxCenterNetLightningModule

    cats = ["a", "b"][:n_classes]
    hc = _head_configs("bbox_centernet", categories=cats)
    module = BBoxCenterNetLightningModule(
        model_type="bbox_centernet",
        backbone_type="unet",
        backbone_config={"unet": {"filters": 8, "max_stride": 16, "output_stride": 4}},
        head_configs=hc,
    )
    enc = CenterNetTargetEncoder(n_classes, 4)
    targets = [
        enc(torch.tensor([[8.0, 8.0, 30.0, 30.0]]), torch.tensor([0]), (64, 64)),
        enc(
            torch.tensor([[34.0, 30.0, 60.0, 62.0]]),
            torch.tensor([n_classes - 1]),
            (64, 64),
        ),
    ]
    batch = {k: torch.stack([t[k] for t in targets]) for k in targets[0]}
    logits = torch.where(batch["center_heatmap"] == 1.0, 20.0, -20.0)
    raw = {
        "BBoxCenterHead": logits,
        "BBoxSizeHead": batch["size_target"],
        "BBoxOffsetHead": batch["offset_target"],
    }
    loss, terms = module._compute_losses(raw, batch)
    assert terms["center_loss"] < 1e-4
    assert loss < 1e-3


def _tiny_ssd_module():
    from sleap_nn.training.lightning_modules import BBoxSSDLightningModule

    hc = _head_configs(
        "bbox_ssd",
        categories=["object"],
        output_stride=8,
        num_levels=2,
        anchor_sizes=[24.0, 48.0],
    )
    torch.manual_seed(0)
    return BBoxSSDLightningModule(
        model_type="bbox_ssd",
        backbone_type="unet",
        backbone_config={"unet": {"filters": 8, "max_stride": 16, "output_stride": 8}},
        head_configs=hc,
    ).eval()


@pytest.mark.parametrize("max_hw", [(None, None), (200, 300)])
def test_exported_layer_matches_native_preprocessing(max_hw):
    """ExportedBBoxLayer reproduces the native layer, size matcher included.

    A frame that is not a stride multiple, at input_scale 0.5, optionally
    letterboxed by the size matcher: the export graph takes model-input-sized
    frames, so nothing is frozen to the trace size.
    """
    from sleap_nn.evaluation import bbox_iou_matrix
    from sleap_nn.export.wrappers.bbox import BBoxONNXWrapper
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.bbox import BBoxLayer, ExportedBBoxLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig

    module = _tiny_ssd_module()
    decoder = BBoxDecoder.from_head_configs(
        "bbox_ssd", module.head_configs, score_threshold=0.0, max_detections=20
    )
    frame = (np.random.default_rng(1).random((1, 1, 150, 230)) * 255).astype(np.uint8)
    kwargs = dict(
        decoder=decoder,
        output_stride=8,
        max_stride=16,
        preprocess_config=PreprocessConfig(
            scale=0.5, max_height=max_hw[0], max_width=max_hw[1]
        ),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, max_instances=20),
    )
    native = BBoxLayer(
        backend=TorchBackend(model=module, device="cpu"), **kwargs
    ).predict(torch.from_numpy(frame))
    wrapper = BBoxONNXWrapper(module.model, model_type="bbox_ssd").eval()
    exported = ExportedBBoxLayer(
        backend=TorchBackend(model=wrapper, device="cpu"), **kwargs
    ).predict(frame)
    a = native.pred_bboxes[0][torch.isfinite(native.pred_bbox_scores[0])].numpy()
    b = exported.pred_bboxes[0][torch.isfinite(exported.pred_bbox_scores[0])].numpy()
    assert len(a) and len(a) == len(b)
    assert (bbox_iou_matrix(b, a).max(axis=1) > 0.95).mean() >= 0.9
    for boxes in (a, b):  # clipped to the 150 x 230 frame, positive area
        assert boxes[:, [0, 2]].max() <= 229 and boxes[:, [1, 3]].max() <= 149
        assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()


def test_bbox_eval_single_named_class_and_unknown_video_shape():
    """A one-class detector named "mouse" scores against uncategorized GT; a
    matched video with no known shape still pairs its frames."""
    from sleap_nn.evaluation import bbox_frame_pairs

    video = sio.Video(filename="not_on_this_machine.mp4", open_backend=False)
    box = (10.0, 20.0, 60.0, 80.0)
    gt = sio.Labels(
        videos=[video],
        labeled_frames=[
            sio.LabeledFrame(
                video=video, frame_idx=3, bboxes=[sio.UserBoundingBox.from_xyxy(*box)]
            )
        ],
    )
    pr = sio.Labels(
        videos=[video],
        labeled_frames=[
            sio.LabeledFrame(
                video=video,
                frame_idx=3,
                bboxes=[sio.PredictedBoundingBox(*box, score=0.9, category="mouse")],
            )
        ],
    )
    frames, categories = bbox_frame_pairs(gt, pr)
    assert categories == ["object"] and len(frames) == 1
    assert len(frames[0]["pred_bboxes"]) == 1
    assert compute_bbox_metrics(frames)["bbox_mAP"] == pytest.approx(1.0)
    # Explicitly class-aware: the names differ, so nothing matches.
    frames, categories = bbox_frame_pairs(gt, pr, class_agnostic=False)
    assert compute_bbox_metrics(frames, num_classes=len(categories))["bbox_mAP"] == 0.0


@pytest.mark.parametrize(
    "eval_cfg, expected",
    [
        ({"enabled": True}, "bbox_mAP"),
        ({"enabled": False}, None),
        ({"enabled": True, "select_metric": "bbox_AP50"}, "bbox_AP50"),
        ({"enabled": True, "select_metric": "val_loss"}, None),
    ],
)
def test_bbox_select_metric(eval_cfg, expected):
    """Detectors select checkpoints on box mAP when eval is on, else on val loss."""
    from types import SimpleNamespace

    from sleap_nn.training.model_trainer import ModelTrainer

    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer_config": {"eval": eval_cfg}}),
        _BBOX_SELECT_METRICS=ModelTrainer._BBOX_SELECT_METRICS,
    )
    assert ModelTrainer._bbox_select_metric(trainer) == expected


@pytest.mark.parametrize(
    "eval_cfg, match",
    [
        ({"enabled": True, "select_metric": "auc"}, "not a valid selection metric"),
        ({"enabled": False, "select_metric": "bbox_mAP"}, "eval.enabled=true"),
    ],
)
def test_bbox_select_metric_errors(eval_cfg, match):
    from types import SimpleNamespace

    from sleap_nn.training.model_trainer import ModelTrainer

    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer_config": {"eval": eval_cfg}}),
        _BBOX_SELECT_METRICS=ModelTrainer._BBOX_SELECT_METRICS,
    )
    with pytest.raises(ValueError, match=match):
        ModelTrainer._bbox_select_metric(trainer)


def _eval_callback_trainer(is_global_zero, broadcast=None):
    """A stand-in Lightning trainer whose broadcast hands out ``broadcast``."""
    from types import SimpleNamespace

    strategy = SimpleNamespace(
        broadcast=lambda obj, src=0: obj if broadcast is None else broadcast,
        barrier=lambda: None,
    )
    return SimpleNamespace(
        current_epoch=0,
        sanity_checking=False,
        is_global_zero=is_global_zero,
        world_size=1,
        loggers=[],
        callback_metrics={},
        strategy=strategy,
    )


def _eval_callback_module(frames=()):
    from types import SimpleNamespace

    gts = [
        {
            "video_idx": 0,
            "frame_idx": i,
            "gt_bboxes": f["gt_bboxes"],
            "gt_classes": f["gt_classes"],
        }
        for i, f in enumerate(frames)
    ]
    preds = [
        {k: f[k] for k in ("pred_bboxes", "pred_scores", "pred_classes")}
        for f in frames
    ]
    return SimpleNamespace(
        val_ground_truth=gts,
        val_predictions=preds,
        categories=["object"],
        decoder=SimpleNamespace(max_detections=100),
        _collect_val_predictions=True,
    )


def test_bbox_eval_callback_always_fills_monitored_metrics():
    """Each rank gets every box metric on a scored epoch, also when the eval fails.

    The checkpointer may monitor ``eval/val/bbox_mAP`` on every DDP rank and raises
    on a missing key, so a failed eval falls back to each metric's worst value and
    the other ranks take rank 0's broadcast values.
    """
    from sleap_nn.training.callbacks import BBoxEvaluationCallback

    cb = BBoxEvaluationCallback(eval_frequency=1)
    box = [0, 0, 10, 10]

    trainer = _eval_callback_trainer(is_global_zero=True)
    cb.on_validation_epoch_end(
        trainer, _eval_callback_module([_frame(box, box, [0.9])])
    )
    assert float(trainer.callback_metrics["eval/val/bbox_mAP"]) == pytest.approx(1.0)

    # Nothing collected: worst values, never a missing key.
    trainer = _eval_callback_trainer(is_global_zero=True)
    module = _eval_callback_module()
    cb.on_validation_epoch_end(trainer, module)
    assert float(trainer.callback_metrics["eval/val/bbox_mAP"]) == 0.0
    assert math.isinf(float(trainer.callback_metrics["eval/val/bbox_n_fp"]))
    assert module.val_predictions == [] and not module._collect_val_predictions

    # A non-zero rank computes nothing itself and logs rank 0's values.
    trainer = _eval_callback_trainer(is_global_zero=False, broadcast={"bbox_mAP": 0.7})
    cb.on_validation_epoch_end(trainer, _eval_callback_module())
    assert float(trainer.callback_metrics["eval/val/bbox_mAP"]) == pytest.approx(0.7)
    assert float(trainer.callback_metrics["eval/val/bbox_AP50"]) == 0.0


def test_bbox_run_training_evaluates_every_split(config, minimal_instance, tmp_path):
    """`run_training` (the `sleap-nn train` path) evaluates each split with box metrics."""
    import json

    from sleap_nn.train import run_training

    cfg = _bbox_train_config(config, "bbox_centernet", tmp_path)
    cfg.data_config.test_file_path = (
        minimal_instance.as_posix()
    )  # pose GT: boxes derived
    run_training(cfg)
    run_dir = tmp_path / "bbox_centernet"
    for split in ("train.0", "val.0", "test.0"):
        metrics = json.loads((run_dir / f"metrics.{split}.json").read_text())
        assert 0.0 <= metrics["bbox_mAP"] <= 1.0 and metrics["predict_fps"] > 0
        pred = sio.load_slp((run_dir / f"labels_pr.{split}.slp").as_posix())
        assert any(lf.bboxes for lf in pred)


def test_bbox_split_eval_skips_without_boxes(monkeypatch, tmp_path):
    """A detector that predicts no boxes is skipped, not scored as all-misses."""
    import sleap_nn.inference.run as run_mod
    import sleap_nn.train as train_mod

    video = sio.Video(filename="video.mp4", open_backend=False)
    empty = sio.Labels(videos=[video], labeled_frames=[sio.LabeledFrame(video, 0)])
    monkeypatch.setattr(run_mod, "predict", lambda *args, **kwargs: empty)
    called = []
    monkeypatch.setattr(train_mod, "run_evaluation", lambda **kw: called.append(kw))

    metrics_path = tmp_path / "metrics.val.0.npz"
    out = train_mod._run_bbox_split_eval(
        config=OmegaConf.create({"trainer_config": {"use_wandb": False}}),
        d_name="val.0",
        path="gt.slp",
        run_path=tmp_path,
        pred_path=tmp_path / "labels_pr.val.0.slp",
        metrics_path=metrics_path,
        device="cpu",
    )
    assert out is None and not called and not metrics_path.exists()


def _tiny_ssd_layer(resize_mode="letterbox", max_hw=(128, 128)):
    from sleap_nn.inference.layers.backends import TorchBackend
    from sleap_nn.inference.layers.bbox import BBoxLayer
    from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig

    module = _tiny_ssd_module()
    decoder = BBoxDecoder.from_head_configs(
        "bbox_ssd", module.head_configs, score_threshold=0.0, max_detections=20
    )
    return BBoxLayer(
        backend=TorchBackend(model=module, device="cpu"),
        decoder=decoder,
        output_stride=8,
        max_stride=16,
        preprocess_config=PreprocessConfig(
            max_height=max_hw[0], max_width=max_hw[1], resize_mode=resize_mode
        ),
        postprocess_config=PostprocessConfig(peak_threshold=0.0, max_instances=20),
    )


def _png_labels(tmp_path, sizes):
    """One PNG image-list video per size (lossless, so no reduced decode)."""
    import imageio.v3 as iio

    rng = np.random.default_rng(0)
    videos, frames = [], []
    for v, hw in enumerate(sizes):
        img = (rng.random((*hw, 1)) * 255).astype(np.uint8)
        path = tmp_path / f"f{v}.png"
        iio.imwrite(path, img[..., 0])
        videos.append(sio.Video.from_filename([str(path)]))
        frames.append(img)
    lfs = [sio.LabeledFrame(video=v, frame_idx=0) for v in videos]
    return sio.Labels(videos=videos, labeled_frames=lfs), frames


@pytest.mark.parametrize("resize_mode", ["letterbox", "squash"])
def test_bbox_layer_on_prefit_frames_matches_native(tmp_path, resize_mode):
    """Frames fitted by the provider give the boxes the layer's own resize gives.

    Two frame sizes in one batch: each frame's boxes map back with its own scale
    and are clipped to its own size.
    """
    from sleap_nn.inference.providers import FrameFit

    layer = _tiny_ssd_layer(resize_mode)
    sizes = [(150, 230), (90, 60)]
    labels, frames = _png_labels(tmp_path, sizes)
    fit = FrameFit(128, 128, resize_mode)
    reads = [fit.read(v, 0) for v in labels.videos]
    fitted = layer.predict(
        np.stack([r[0] for r in reads]),
        frame_scales=np.stack([r[1] for r in reads]),
        frame_sizes=np.asarray([r[2] for r in reads]),
    )
    for b, (frame, (h, w)) in enumerate(zip(frames, sizes)):
        native = layer.predict(torch.from_numpy(frame[None]).permute(0, 3, 1, 2))
        ok = torch.isfinite(native.pred_bbox_scores[0])
        assert ok.any()
        torch.testing.assert_close(
            fitted.pred_bboxes[b][ok], native.pred_bboxes[0][ok], atol=1e-3, rtol=0
        )
        torch.testing.assert_close(
            fitted.pred_bbox_scores[b][ok], native.pred_bbox_scores[0][ok]
        )
        boxes = fitted.pred_bboxes[b][torch.isfinite(fitted.pred_bbox_scores[b])]
        assert boxes[:, [0, 2]].max() <= w - 1 and boxes[:, [1, 3]].max() <= h - 1


def test_bbox_layer_rejects_frame_scales_on_unfitted_frames():
    """``frame_scales`` with frames that still need resizing is an error."""
    layer = _tiny_ssd_layer()
    frame = np.zeros((1, 1, 90, 60), np.uint8)
    with pytest.raises(ValueError, match="not at the model input size"):
        layer.predict(
            frame, frame_scales=np.ones((1, 2)), frame_sizes=np.array([[90, 60]])
        )
    with pytest.raises(ValueError, match="frame_scales needs frame_sizes"):
        layer.predict(
            np.zeros((1, 1, 128, 128), np.uint8), frame_scales=np.ones((1, 2))
        )


def test_predictor_fits_detector_frames_on_cpu(tmp_path, monkeypatch):
    """``Predictor.predict`` reads a detector's frames fitted to the model input.

    Batches fill whatever the frame sizes, with the boxes of the layer's own fit.
    """
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.providers import FrameFit

    layer = _tiny_ssd_layer()
    sizes = [(150, 230), (90, 60), (128, 128), (70, 200)]
    labels, _ = _png_labels(tmp_path, sizes)

    batch_sizes = []
    predict = type(layer).predict

    def counting(self, image, frame_scales=None, frame_sizes=None):
        batch_sizes.append(image.shape[0])
        return predict(self, image, frame_scales, frame_sizes)

    monkeypatch.setattr(type(layer), "predict", counting)
    predictor = Predictor(layer=layer, batch_size=4)
    assert predictor._frame_fit() == FrameFit(128, 128, "letterbox")
    fitted = predictor.predict(labels)
    assert batch_sizes == [4]

    monkeypatch.setattr(Predictor, "_frame_fit", lambda self: None)
    batch_sizes.clear()
    native = predictor.predict(labels)
    assert batch_sizes == [1, 1, 1, 1]  # one frame per size

    for a, b in zip(fitted.labeled_frames, native.labeled_frames):
        assert (a.video, a.frame_idx) == (b.video, b.frame_idx)
        xa = np.array([bb.xyxy for bb in a.bboxes])
        xb = np.array([bb.xyxy for bb in b.bboxes])
        np.testing.assert_allclose(xa, xb, atol=1e-3)


def test_predictor_shares_one_category_per_class(tmp_path, monkeypatch):
    """The boxes of a class share one ``sio.Category``, whatever their batch.

    A category per box is a category per frame in the saved file: predictions of
    24k frames used to hold 24k categories of one name.
    """
    from sleap_nn.inference.predictor import Predictor
    from sleap_nn.inference.writer import IncrementalLabelsWriter

    layer = _tiny_ssd_layer()
    monkeypatch.setattr(layer.decoder, "categories", ["mouse"])
    labels, _ = _png_labels(tmp_path, [(128, 128)] * 3)
    predictor = Predictor(layer=layer, batch_size=1)  # One batch per frame.

    categories = predictor._bbox_categories()
    assert [(type(c), c.name) for c in categories] == [(sio.Category, "mouse")]

    pred = predictor.predict(labels)
    boxes = [b for lf in pred for b in lf.bboxes]
    assert len({id(lf) for lf in pred if lf.bboxes}) == 3
    assert {b.category.name for b in boxes} == {"mouse"}
    assert len({id(b.category) for b in boxes}) == 1
    assert [c.name for c in pred.categories] == ["mouse"]
    # Another run has objects of its own.
    assert predictor.predict(labels).categories[0] is not pred.categories[0]

    # The streaming writer resolves names once, for every batch it writes.
    outputs = predictor.predict(labels, make_labels=False)
    assert len(outputs) == 3
    out = tmp_path / "pred.slp"
    with IncrementalLabelsWriter(
        path=out.as_posix(), skeleton=None, bbox_categories=["mouse"]
    ) as writer:
        for batch in outputs:
            writer.write(batch)
        written = [b for lf in writer._buffer for b in lf.bboxes]
        assert len(written) == len(boxes)
        assert all(b.category is writer.bbox_categories[0] for b in written)
    assert [c.name for c in sio.load_slp(out.as_posix()).categories] == ["mouse"]

    predictor.predict_to_file(labels, (tmp_path / "streamed.slp").as_posix())
    streamed = sio.load_slp((tmp_path / "streamed.slp").as_posix())
    assert [c.name for c in streamed.categories] == ["mouse"]
    assert len(streamed.bboxes) == len(boxes)


def test_frame_fit_only_for_whole_frame_detectors_with_fixed_size():
    """No ``FrameFit`` without a fixed input size or for a non-detector layer."""
    from sleap_nn.inference.predictor import Predictor

    assert Predictor(layer=_tiny_ssd_layer(max_hw=(None, None)))._frame_fit() is None
    assert Predictor(layer=_tiny_ssd_layer(max_hw=(128, None)))._frame_fit() is None


# --------------------------------------------------------------------------- #
# Zoom-out (`augmentation_config.detr.zoom_out_*`) for CenterNet / SSD
# --------------------------------------------------------------------------- #
def _zoom_dataset(labels, model_type, apply_aug=True, **zoom):
    from sleap_nn.config.data_config import DetrAugmentationConfig
    from sleap_nn.data.bboxes import get_bbox_target_encoder
    from sleap_nn.data.custom_datasets import BBoxDataset

    hc = _head_configs(model_type, categories=["object"])
    if model_type == "bbox_ssd":
        hc.bbox_ssd.ssd.anchor_sizes = [32.0, 64.0, 128.0]
    return BBoxDataset(
        labels=[labels],
        target_encoder=get_bbox_target_encoder(model_type, hc),
        categories=["object"],
        max_stride=32,
        apply_aug=apply_aug,
        zoom_out_aug=OmegaConf.structured(DetrAugmentationConfig(**zoom)),
    )


@pytest.mark.parametrize("model_type", ["bbox_centernet", "bbox_ssd"])
def test_bbox_dataset_zoom_out_zero_canvas(minimal_instance, model_type):
    labels = sio.load_slp(minimal_instance)
    add_bboxes_to_labels(labels)
    gt = torch.from_numpy(frame_bbox_arrays(labels[0], ["object"])[0])
    ds = _zoom_dataset(
        labels, model_type, zoom_out_p=1.0, zoom_out_min=0.5, zoom_out_max=0.5
    )
    assert ds.zoom_out_aug is not None and ds.max_instances == 2
    torch.manual_seed(0)
    s = ds[0]
    boxes = s["bboxes"][: s["num_instances"]]
    assert s["num_instances"] == 2 and s["image"].shape == (1, 1, 384, 384)
    # Every box shrinks by the factor; one offset moves them all.
    torch.testing.assert_close(boxes[:, 2:] - boxes[:, :2], (gt[:, 2:] - gt[:, :2]) / 2)
    shift = boxes[:, :2] - gt[:, :2] / 2
    torch.testing.assert_close(shift[0], shift[1])
    # The frame fills a 192 x 192 window; the rest of the canvas is black.
    ox, oy = (int(round(float(v))) for v in shift[0])
    inside = torch.zeros(384, 384, dtype=torch.bool)
    inside[oy : oy + 192, ox : ox + 192] = True
    assert s["image"][0, 0][~inside].abs().sum() == 0
    if model_type == "bbox_centernet":
        assert s["reg_mask"].sum() == 2
    else:
        assert (s["ssd_cls_target"] > 0).sum() >= 2
    # Off without training augmentation (validation) and at p = 0.
    torch.manual_seed(0)
    off = _zoom_dataset(labels, model_type, apply_aug=False, zoom_out_p=1.0)
    assert off.zoom_out_aug is None
    torch.testing.assert_close(off[0]["bboxes"][:2], gt)
    assert _zoom_dataset(labels, model_type, zoom_out_p=0.0).zoom_out_aug is None


def test_bbox_dataset_zoom_out_frame_canvas(minimal_instance):
    labels = sio.load_slp(minimal_instance)
    add_bboxes_to_labels(labels)
    ds = _zoom_dataset(
        labels,
        "bbox_ssd",
        zoom_out_p=1.0,
        zoom_out_min=0.4,
        zoom_out_max=0.4,
        zoom_out_canvas="frame",
    )
    # A zoomed frame keeps the visible boxes of its canvas too.
    assert ds.max_instances == 4
    counts = []
    for seed in range(8):
        torch.manual_seed(seed)
        s = ds[0]
        n = int(s["num_instances"])
        counts.append(n)
        assert s["bboxes"].shape == (4, 4) and 2 <= n <= 4
        assert torch.isfinite(s["bboxes"][:n]).all()
        assert s["bbox_classes"][:n].tolist() == [0] * n
    assert max(counts) > 2  # some canvas boxes stay visible


def test_bbox_zoom_out_from_config(config, minimal_instance):
    from loguru import logger

    from sleap_nn.data.custom_datasets import box_zoom_out_aug, get_train_val_datasets

    labels = sio.load_slp(minimal_instance)
    add_bboxes_to_labels(labels)
    cfg = _bbox_train_config(config, "bbox_ssd", ".")
    cfg.model_config.head_configs.bbox_ssd.ssd.anchor_sizes = [32.0, 64.0, 128.0]
    assert box_zoom_out_aug(cfg) is None  # no `detr` section: no zoom-out
    train, val = get_train_val_datasets([labels], [labels], cfg)
    assert train.zoom_out_aug is None and val.zoom_out_aug is None

    cfg.data_config.augmentation_config.detr = {"zoom_out_p": 0.4, "crop_p": 0.3}
    from sleap_nn.config.training_job_config import verify_training_cfg

    cfg = verify_training_cfg(cfg)
    msgs = []
    sink = logger.add(lambda m: msgs.append(m.record["message"]), level="INFO")
    try:
        train, val = get_train_val_datasets([labels], [labels], cfg)
    finally:
        logger.remove(sink)
    assert train.zoom_out_aug.zoom_out_p == 0.4 and val.zoom_out_aug is None
    assert any("ignored: ['crop_p']" in m for m in msgs)
    assert any(m.startswith("Zoom-out on for training frames: p=0.4") for m in msgs)
    cfg.data_config.use_augmentations_train = False
    assert box_zoom_out_aug(cfg) is None


def test_bbox_ssd_trains_with_zoom_out(config, tmp_path, monkeypatch):
    from sleap_nn.data.custom_datasets import BBoxDataset
    from sleap_nn.training.model_trainer import ModelTrainer

    calls = []
    zoom = BBoxDataset._zoom_out_on_frame

    def counted(self, *args, **kwargs):
        calls.append(self.apply_aug)
        return zoom(self, *args, **kwargs)

    monkeypatch.setattr(BBoxDataset, "_zoom_out_on_frame", counted)

    cfg = _bbox_train_config(config, "bbox_ssd", tmp_path)
    cfg.trainer_config.eval = {"enabled": False}
    cfg.trainer_config.visualize_preds_during_training = False
    cfg.trainer_config.max_epochs = 1
    cfg.data_config.augmentation_config.detr = {
        "zoom_out_p": 1.0,
        "zoom_out_min": 0.3,
        "zoom_out_canvas": "frame",
    }
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    assert calls and all(calls)  # every training sample, never a validation one
    saved = OmegaConf.load(tmp_path / "bbox_ssd" / "training_config.yaml")
    assert saved.data_config.augmentation_config.detr.zoom_out_p == 1.0
