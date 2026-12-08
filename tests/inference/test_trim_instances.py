"""Top-down instance slots cut to what the batch uses (``trim_instances``)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import attrs
import numpy as np
import pytest
import sleap_io as sio
import torch
from click.testing import CliRunner
from torch import nn

from sleap_nn.inference.bbox import DEFAULT_MAX_DETECTIONS, BBoxDecoder
from sleap_nn.inference.layers.backends import TorchBackend
from sleap_nn.inference.layers.bbox import BBoxLayer, BBoxStageLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.layers.topdown import (
    _STAGE_1_SLOT_FIELDS,
    TopDownLayer,
    _keep_first_slots,
)
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.predictor import Predictor

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]
# Padding the detector does not name a cap for.
FULL = DEFAULT_MAX_DETECTIONS
Q = 120  # queries of the fake detector
HW = 128


class _Detector(nn.Module):
    """A keypoint DETR whose frames hold fixed boxes, scores descending.

    ``frames[b]`` lists the ``(cx, cy)`` (normalized) of frame ``b``'s detections.
    """

    def __init__(self, frames):
        super().__init__()
        self.frames = frames

    def forward(self, x):
        b = x.shape[0]
        logits = torch.full((b, Q, 2), -9.0, device=x.device)
        boxes = torch.full((b, Q, 4), 0.5, device=x.device)
        boxes[..., 2:] = 0.2
        for i, frame in enumerate(self.frames[:b]):
            for q, (cx, cy) in enumerate(frame):
                logits[i, q, 0] = 4.0 - 0.1 * q
                boxes[i, q, :2] = torch.tensor([cx, cy])
        points = boxes[:, :, None, :2].repeat(1, 1, 3, 1)
        points[:, :, 1] += 0.02
        return {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "pred_keypoints": points,
            "pred_keypoint_logits": torch.full((b, Q, 3), 3.0, device=x.device),
            "pred_query_features": torch.arange(Q * 5.0, device=x.device)
            .reshape(1, Q, 5)
            .repeat(b, 1, 1),
        }


class _Pose:
    """Stage 2: two nodes per crop, their place and score from the crop's pixels."""

    use_gt_peaks = False
    postprocess_config = PostprocessConfig()

    def __init__(self):
        self.crops = None

    def predict(self, crops, **_):
        self.crops = crops
        n = crops.shape[0]
        m = crops.float().reshape(n, -1).mean(dim=1)
        pts = torch.stack([m % 7, m % 5, m % 11, m % 3], dim=1).reshape(n, 1, 2, 2)
        return Outputs(
            pred_keypoints=pts,
            pred_peak_values=torch.stack([m, m + 1], dim=1)[:, None] / 300,
        )


def _layer(frames, *, device="cpu", max_instances=None, hw_post=None, **kwargs):
    stage_1 = BBoxStageLayer(
        backend=TorchBackend(_Detector(frames), device=device),
        decoder=BBoxDecoder("bbox_detr", categories=["object"], num_keypoints=3),
        output_stride=16,
        preprocess_config=hw_post or PreprocessConfig(),
        postprocess_config=PostprocessConfig(
            peak_threshold=0.2, max_instances=max_instances, return_features=True
        ),
    )
    return TopDownLayer(
        centroid_layer=stage_1,
        centered_instance_layer=_Pose(),
        crop_size=(32, 32),
        **kwargs,
    )


def _image(n, device="cpu", hw=HW):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(n, 3, hw, hw), dtype=np.uint8)
    return torch.from_numpy(frames).to(device)


FRAMES = {
    "mixed counts": [[(0.3, 0.3)], [(0.3, 0.3), (0.7, 0.7), (0.3, 0.7)], []],
    "one empty first": [[], [(0.5, 0.5)]],
    "all empty": [[], []],
    "one frame": [[(0.2, 0.2), (0.8, 0.8)]],
}


def _slot_fields(outputs):
    """``(B, I, ...)`` tensor fields of ``outputs``."""
    out = {}
    for f in attrs.fields(Outputs):
        v = getattr(outputs, f.name)
        if isinstance(v, torch.Tensor) and v.ndim >= 2:
            out[f.name] = v
    return out


def _assert_prefix(trimmed, full, n_slots):
    """``trimmed`` is ``full`` cut after ``n_slots``, and the rest was empty."""
    a, b = _slot_fields(trimmed), _slot_fields(full)
    assert a.keys() == b.keys() and "pred_bboxes" in a and "pred_keypoints" in a
    for name in a:
        assert a[name].shape[1] == n_slots, name
        assert b[name].shape[1] == FULL, name
        torch.testing.assert_close(
            a[name], b[name][:, :n_slots], rtol=0, atol=0, equal_nan=True
        )
        rest = b[name][:, n_slots:]
        empty = rest == -1 if not rest.is_floating_point() else torch.isnan(rest)
        assert empty.all(), name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", FRAMES)
def test_trimmed_outputs_are_the_full_ones_cut_short(name, device):
    """Every field keeps its slots; only empty ones are cut off the end."""
    frames = FRAMES[name]
    n_slots = max(1, max(len(f) for f in frames))
    image = _image(len(frames), device)
    layer = _layer(frames, device=device)  # trimming is the default
    padded = _layer(frames, device=device, trim_instances=False)
    on, off = layer.predict(image), padded.predict(image)
    _assert_prefix(on, off, n_slots)
    if name != "all empty":
        # The pose model is given the same crops in the same order.
        crops = [la.centered_instance_layer.crops for la in (layer, padded)]
        assert len(crops[0]) == sum(map(len, frames)) and torch.equal(*crops)
        assert {"pred_bbox_keypoints", "pred_query_features"} <= set(_slot_fields(on))
        assert on.instance_bboxes is not None and on.pred_crop_keypoints is not None


@pytest.mark.parametrize("device", DEVICES)
def test_no_boxes_left_over_threshold_in_the_cut_slots(device):
    """More animals than any small cap: nothing is dropped."""
    grid = np.linspace(0.15, 0.85, 8)
    frames = [[(x, y) for x in grid for y in grid], [(0.5, 0.5)]]  # scores 4.0 .. -2.3
    image = _image(2, device)
    on = _layer(frames, device=device).predict(image)
    off = _layer(frames, device=device, trim_instances=False).predict(image)
    n = int(torch.isfinite(off.pred_bbox_scores).sum(dim=1).max())
    assert n > 16 and on.n_instances == n
    _assert_prefix(on, off, n)


def test_every_stage_1_slot_field_is_trimmed():
    """No per-slot field of the detector stage is left at its old width.

    The detector's ``Outputs`` are given a tensor in every field, so this also
    catches a field that ``BBoxStageLayer`` starts to pass on later, whatever option
    it needs: add it to ``_STAGE_1_SLOT_FIELDS``.
    """
    other = {"preprocess_info", "pred_masks"}
    everything = Outputs(
        **{
            f.name: torch.zeros(3, FULL, 4)
            for f in attrs.fields(Outputs)
            if f.name not in other
        }
    )
    image = _image(3)
    stage_1 = _layer(FRAMES["mixed counts"]).centroid_layer
    with patch.object(BBoxLayer, "predict", return_value=everything):
        passed_on = stage_1.predict(image)
    for out in (stage_1.predict(image), passed_on):
        names = {k for k, v in _slot_fields(out).items() if v.shape[:2] == (3, FULL)}
        assert names == set(_STAGE_1_SLOT_FIELDS)
        trimmed = _slot_fields(_keep_first_slots(out, 2))
        assert {k for k, v in trimmed.items() if v.shape[:2] == (3, 2)} == names


def test_a_full_batch_is_left_alone():
    """Every slot used (no score threshold): the detector's default cap."""
    layer = _layer(FRAMES["one frame"])
    stage_1 = layer.centroid_layer
    stage_1.postprocess_config = attrs.evolve(
        stage_1.postprocess_config, peak_threshold=0.0
    )
    out = layer.predict(_image(1))
    assert out.n_instances == FULL and torch.isfinite(out.pred_bbox_scores).all()


def test_a_hole_before_the_last_box_stays_a_hole():
    """A box clipped away leaves an empty slot: the slots after it do not move."""
    # 128x100 frames letterboxed to 128x128: a box at x > 100 lies in the padding.
    frames = [[(0.3, 0.3), (0.95, 0.5), (0.4, 0.7)]]
    pre = PreprocessConfig(max_height=HW, max_width=HW)
    image = _image(1)[..., :100]
    on = _layer(frames, hw_post=pre).predict(image)
    off = _layer(frames, hw_post=pre, trim_instances=False).predict(image)
    assert torch.isfinite(on.pred_bbox_scores[0]).tolist() == [True, False, True]
    _assert_prefix(on, off, 3)


@pytest.mark.parametrize("max_instances", [2, 7])
def test_a_set_cap_is_the_width(max_instances):
    """``max_instances`` fixes the width, as for a centroid model and bottom-up."""
    frames = FRAMES["one frame"]
    out = _layer(frames, max_instances=max_instances).predict(_image(1))
    assert out.n_instances == max_instances


def test_per_call_cap_is_the_width():
    """Also when it is an override of one ``predict`` call."""
    predictor = Predictor(layer=_layer(FRAMES["one frame"]))
    image = _image(1).permute(0, 2, 3, 1).numpy()
    assert predictor.predict(image, make_labels=False)[0].n_instances == 2
    out = predictor.predict(image, make_labels=False, max_instances=9)[0]
    assert out.n_instances == 9


def test_given_and_gt_boxes_keep_their_slots():
    """The caller's boxes and instances are not trimmed: slot k stays box k of K."""
    boxes = torch.full((1, 6, 4), float("nan"))
    boxes[0, 1] = torch.tensor([10.0, 10.0, 50.0, 50.0])
    kwargs = dict(backend=TorchBackend(nn.Identity(), device="cpu"), decoder=None)
    layer = _layer(FRAMES["one frame"])
    layer.centroid_layer = BBoxStageLayer(use_given_boxes=True, **kwargs)
    assert not layer.centroid_layer.pads_instances
    out = layer.predict(_image(1), frame_boxes=boxes)
    assert out.n_instances == 6
    layer.centroid_layer = BBoxStageLayer(use_gt_boxes=True, **kwargs)
    assert not layer.centroid_layer.pads_instances
    out = layer.predict(_image(1), instances=boxes.reshape(1, 6, 2, 2))
    assert out.n_instances == 6


def test_centroid_nms_after_trimming():
    """Slots emptied by the centroid NMS do not change the width."""
    frames = [[(0.3, 0.3), (0.31, 0.3), (0.7, 0.7)]]
    on = _layer(frames, centroid_nms=True).predict(_image(1))
    off = _layer(frames, centroid_nms=True, trim_instances=False).predict(_image(1))
    assert on.n_instances == 3 and off.n_instances == FULL
    assert torch.isfinite(on.pred_bbox_scores[0]).tolist() == [True, False, True]
    torch.testing.assert_close(
        on.pred_keypoints, off.pred_keypoints[:, :3], rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize("trim", [True, False])
@pytest.mark.parametrize("nms", [None, 0.65])
def test_labels_are_the_same(trim, nms):
    """Saved predictions do not depend on the switch, pose NMS on or off."""
    one, several, _ = FRAMES["mixed counts"]
    frames = [one, several + [(0.71, 0.71)]]  # the last: a duplicate for the NMS
    layer = _layer(frames, trim_instances=trim)
    reference = _layer(frames, trim_instances=False)
    for la in (layer, reference):
        la.centered_instance_layer.postprocess_config = PostprocessConfig(
            pose_nms_oks_threshold=nms
        )
    skeleton = sio.Skeleton(["a", "b"])
    got, want = [
        la.predict(_image(2)).to_labels(skeleton, keep_empty_frames=True)
        for la in (layer, reference)
    ]
    n = [len(lf.instances) for lf in want]
    assert n == ([1, 3] if nms else [1, 4])
    for a, b in zip(got, want):
        assert len(a.instances) == len(b.instances) == len(a.bboxes) == len(b.bboxes)
        for i, j, p, q in zip(a.instances, b.instances, a.bboxes, b.bboxes):
            np.testing.assert_array_equal(i.numpy(scores=True), j.numpy(scores=True))
            assert i.score == j.score and p.xyxy == q.xyxy and p.score == q.score
            assert p.instance is i and q.instance is j


@pytest.mark.parametrize("device", DEVICES)
def test_one_readback_per_batch(device, monkeypatch):
    """Trimming reads back the slot mask; stage 2 then needs no ``nonzero``."""
    layer = _layer(FRAMES["mixed counts"], device=device)
    seen = []
    orig = TopDownLayer._run_stage_2

    def spy(self, image, centroids, vals, valid_mask, **kwargs):
        seen.append((valid_mask, kwargs.get("valid_idx")))
        return orig(self, image, centroids, vals, valid_mask, **kwargs)

    monkeypatch.setattr(TopDownLayer, "_run_stage_2", spy)
    layer.predict(_image(3, device))
    valid_mask, valid_idx = seen[0]
    assert valid_idx.device == valid_mask.device
    assert torch.equal(valid_idx, valid_mask.nonzero())


def test_embedding_and_mask_layers_take_the_indices():
    """The subclasses' own stage 2 gives the same with and without them."""
    from sleap_nn.inference.layers.embedding import TopDownEmbeddingLayer
    from sleap_nn.inference.layers.topdown_segmentation import TopDownSegmentationLayer

    centroids = torch.tensor([[[40.0, 40.0], [np.nan, np.nan], [80.0, 80.0]]])
    vals = torch.tensor([[0.9, np.nan, 0.8]])
    mask = ~torch.isnan(centroids).any(-1)

    class _Emb:
        embedding_dim = 4

        def predict(self, crops):
            m = crops.float().reshape(len(crops), -1)[:, :4]
            return Outputs(pred_embeddings=m[:, None])

    class _Seg:
        output_stride = 1
        preprocess_config = SimpleNamespace(scale=1.0)

        def predict(self, crops):
            return Outputs(crops=(crops[:, :1] > 127).float())

    for cls, inner in (
        (TopDownEmbeddingLayer, _Emb()),
        (TopDownSegmentationLayer, _Seg()),
    ):
        layer = cls.__new__(cls)
        layer.crop_size, layer.centered_instance_layer = (16, 16), inner
        a, b = [
            layer._run_stage_2(_image(1).float(), centroids, vals, mask, valid_idx=idx)
            for idx in (None, mask.nonzero())
        ]
        if a.pred_masks is None:
            assert torch.equal(a.instance_valid, b.instance_valid)
            torch.testing.assert_close(
                a.pred_embeddings, b.pred_embeddings, equal_nan=True
            )
        else:
            assert len(a.pred_masks[0]) == len(b.pred_masks[0]) == 2
            for x, y in zip(a.pred_masks[0], b.pred_masks[0]):
                np.testing.assert_array_equal(x["mask"], y["mask"])


# ── the switch ────────────────────────────────────────────────────────────


def test_predictor_factories_set_the_layer():
    """``from_model_paths(trim_instances=...)`` sets it; ``from_export_dir`` passes it."""
    assets = SimpleNamespace(skeletons=[], backbone_type="unet", inference_model=None)
    for given, expected in (({}, True), ({"trim_instances": False}, False)):
        layer = _layer(FRAMES["one frame"])
        with (
            patch(
                "sleap_nn.inference.loaders.load_model_assets",
                return_value=(assets, ["centroid", "centered_instance"]),
            ),
            patch("sleap_nn.inference.predictor._select_layer", return_value=layer),
        ):
            pred = Predictor.from_model_paths(["/a", "/b"], device="cpu", **given)
        assert pred.layer.trim_instances is expected


def test_from_export_dir_passes_the_switch(tmp_path):
    """A pair of export folders runs through ``from_model_paths``."""
    dirs = [tmp_path / "det", tmp_path / "pose"]
    for d in dirs:
        d.mkdir()
        (d / "export_metadata.json").write_text("{}")
    meta = SimpleNamespace(model_type="bbox_detr")
    for given, expected in (({}, True), ({"trim_instances": False}, False)):
        with (
            patch("sleap_nn.export.metadata.ExportMetadata.load", return_value=meta),
            patch("sleap_nn.inference.predictor._resolve_export_runtime"),
            patch.object(Predictor, "from_model_paths") as factory,
        ):
            Predictor.from_export_dir(dirs, device="cpu", **given)
        assert factory.call_args.kwargs["trim_instances"] is expected


@pytest.mark.parametrize("route", ["model_paths", "export_dir"])
def test_predict_passes_the_switch(route):
    """``predict(trim_instances=False)`` reaches either factory."""
    from sleap_nn.inference.run import predict

    factory = f"from_{route}"
    paths = ["/m"] if route == "model_paths" else "/m"
    for given, expected in (({}, True), ({"trim_instances": False}, False)):
        with patch.object(Predictor, factory, return_value=MagicMock()) as mock:
            predict("v.mp4", device="cpu", **{route: paths}, **given)
        assert mock.call_args.kwargs.get("trim_instances", True) is expected


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], True),
        (["--trim_instances"], True),
        (["--no-trim_instances"], False),
        (["--no-trim-instances"], False),
    ],
)
def test_cli_switch(args, expected, tmp_path):
    """``--no-trim_instances`` reaches ``predict``, and the streaming route."""
    from sleap_nn.cli import cli

    cmd = ["predict", "--data_path", "/fake/v.mp4", "--model_paths", "/fake/m", *args]
    with patch("sleap_nn.inference.run.predict", return_value=MagicMock()) as mock:
        result = CliRunner().invoke(cli, cmd)
    assert result.exit_code == 0, result.output
    assert mock.call_args.kwargs["trim_instances"] is expected

    with patch.object(
        Predictor, "from_model_paths", side_effect=RuntimeError("stop here")
    ) as factory:
        CliRunner().invoke(cli, cmd + ["--stream-to-file", str(tmp_path / "out.slp")])
    assert factory.call_args.kwargs["trim_instances"] is expected
