"""CPU-only tests for SAM3 through ONNX Runtime and the ``"boxes"`` prompt mode.

No model download and no onnxruntime run: :class:`Sam3OnnxBackend` gets fake
encoder / decoder sessions, so these check the wiring around the two graphs —
preprocessing, box scaling into SAM3's 1008-px input, one decoder call for all
of a frame's boxes (one per point prompt), upsampling, candidate pick, the
provider / encoder choice and file lookup — plus the ``"boxes"`` mode, where
each box in the file is a prompt and its mask keeps the box's name and category.
"""

from pathlib import Path

import numpy as np
import pytest

import sleap_io as sio

import sleap_nn.inference.sam.backends as backends
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.sam import get_mask_backend, run_sam_segmentation
from sleap_nn.inference.sam.backends import (
    SAM3_ONNX_REPO,
    SAM3_ONNX_SIZE,
    Sam3OnnxBackend,
    _sam3_onnx_encoder_variant,
    _sam3_onnx_files,
)
from sleap_nn.inference.sam.mask_layer import SamSegmentationLayer
from sleap_nn.inference.sam.prompts import FILE_BOXES_MODE, SamPrompt, file_box_prompt

LOW = 288  # the decoder's low-res mask side


class _IO:
    def __init__(self, name, type_="tensor(float)"):
        """Stash the input/output name and ONNX type string."""
        self.name, self.type = name, type_


class FakeEncoder:
    """Returns three embedding maps; records the pixel input."""

    def __init__(self):
        """Start with no recorded inputs."""
        self.inputs = []

    def get_inputs(self):
        """The encoder's one input."""
        return [_IO("pixel_values")]

    def get_outputs(self):
        """The three embedding outputs."""
        return [_IO(f"image_embeddings.{i}") for i in range(3)]

    def run(self, _names, feeds):
        """Record the pixels and return zero embeddings."""
        px = feeds["pixel_values"]
        self.inputs.append(px)
        b = px.shape[0]
        return [
            np.zeros((b, 32, 288, 288), np.float32),
            np.zeros((b, 64, 144, 144), np.float32),
            np.zeros((b, 256, 72, 72), np.float32),
        ]


class FakeDecoder:
    """Fake decoder: candidate 1 fills each object's box, scored highest.

    In the 288-px grid; candidates 0 and 2 are empty / the whole image, scored
    lower.
    """

    def __init__(self):
        """Start with no recorded calls."""
        self.calls = []

    def get_inputs(self):
        """The decoder's prompt and embedding inputs."""
        names = ["input_points", "input_labels", "input_boxes"] + [
            f"image_embeddings.{i}" for i in range(3)
        ]
        return [
            _IO(n, "tensor(int64)" if n == "input_labels" else "tensor(float)")
            for n in names
        ]

    def get_outputs(self):
        """The decoder's three outputs."""
        return [_IO("iou_scores"), _IO("pred_masks"), _IO("object_score_logits")]

    def run(self, _names, feeds):
        """Fill each object's box in candidate 1 and score it highest."""
        self.calls.append(
            {k: np.array(v) for k, v in feeds.items() if k.startswith("input_")}
        )
        boxes = feeds["input_boxes"][0]
        pts = feeds["input_points"][0, 0]
        regions = (
            list(boxes) if len(boxes) else [np.r_[pts.min(0) - 40, pts.max(0) + 40]]
        )
        n = len(regions)
        logits = np.full((1, n, 3, LOW, LOW), -10.0, np.float32)
        for k, (x1, y1, x2, y2) in enumerate(regions):
            f = LOW / SAM3_ONNX_SIZE
            logits[
                0,
                k,
                1,
                int(y1 * f) : int(np.ceil(y2 * f)),
                int(x1 * f) : int(np.ceil(x2 * f)),
            ] = 10.0
            logits[0, k, 2] = 10.0
        iou = np.tile(np.array([0.1, 0.9, 0.5], np.float32), (1, n, 1))
        return [iou, logits, np.zeros((1, n, 1), np.float32)]


def _backend(**kwargs):
    """A backend on fake sessions, CLAHE off."""
    return Sam3OnnxBackend(FakeEncoder(), FakeDecoder(), clahe=False, **kwargs)


# --------------------------------------------------------------------------- backend


def test_box_prompts_share_one_decoder_call_and_land_in_their_boxes():
    """All box prompts go in one decoder call, scaled to 1008 px; masks fill their boxes."""
    be = _backend()
    img = np.full((300, 400), 120, np.uint8)
    prompts = [
        file_box_prompt(np.array([40, 30, 140, 130]), img.shape),
        file_box_prompt(np.array([200, 100, 380, 280]), img.shape),
    ]
    masks, scores = be.masks(img, prompts)

    assert len(be.decoder.calls) == 1
    call = be.decoder.calls[0]
    assert call["input_points"].shape == (1, 1, 0, 2)
    assert call["input_labels"].shape == (1, 1, 0)
    # Boxes are scaled into the 1008 x 1008 model input, per axis.
    np.testing.assert_allclose(
        call["input_boxes"][0, 0],
        [40 * 1008 / 400, 30 * 1008 / 300, 140 * 1008 / 400, 130 * 1008 / 300],
        rtol=1e-5,
    )
    # The encoder saw one 1008-px, 3-channel image in [-1, 1].
    px = be.encoder.inputs[0]
    assert px.shape == (1, 3, SAM3_ONNX_SIZE, SAM3_ONNX_SIZE)
    assert -1.0 <= px.min() and px.max() <= 1.0

    assert scores == pytest.approx([0.9, 0.9])  # the best candidate that fits the box
    for m, (x1, y1, x2, y2) in zip(masks, [(40, 30, 140, 130), (200, 100, 380, 280)]):
        assert m.shape == img.shape and m.dtype == bool
        ys, xs = np.nonzero(m)
        assert abs(xs.min() - x1) <= 3 and abs(xs.max() + 1 - x2) <= 3
        assert abs(ys.min() - y1) <= 3 and abs(ys.max() + 1 - y2) <= 3


def test_point_prompts_run_one_decoder_call_each_and_empty_prompts_are_cheap():
    """Point prompts run one decoder call each; no prompts runs nothing."""
    be = _backend()
    img = np.full((200, 200), 90, np.uint8)
    p = SamPrompt(
        point_coords=np.array([[100, 100], [110, 105]], np.float32),
        point_labels=np.array([1, 0], np.int32),
        box=None,
        reject_box=np.array([0, 0, 200, 200], np.float32),
        mode="pose",
    )
    masks, scores = be.masks(img, [p, p])
    assert len(be.decoder.calls) == 2
    assert be.decoder.calls[0]["input_boxes"].shape == (1, 0, 4)
    assert be.decoder.calls[0]["input_labels"].tolist() == [[[1, 0]]]
    assert all(m.any() for m in masks)

    assert be.masks(img, []) == ([], [])


def test_providers_and_encoder_choice(monkeypatch):
    """CUDA when available, else CPU (never CoreML); int8 on CPU, fp16 on CUDA."""
    import onnxruntime as ort

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    # CoreML is never picked (it can't run the quantized encoder); "mps" means CPU.
    assert backends._sam3_onnx_providers("mps") == ["CPUExecutionProvider"]
    assert backends._sam3_onnx_providers("cuda") == ["CPUExecutionProvider"]
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert backends._sam3_onnx_providers("auto")[0] == "CUDAExecutionProvider"
    assert backends._sam3_onnx_providers("cpu") == ["CPUExecutionProvider"]

    assert _sam3_onnx_encoder_variant("auto", ["CPUExecutionProvider"]) == "int8"
    assert (
        _sam3_onnx_encoder_variant(
            "auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        == "fp16"
    )
    assert _sam3_onnx_encoder_variant("q4", ["CPUExecutionProvider"]) == "q4"
    with pytest.raises(ValueError):
        _sam3_onnx_encoder_variant("int4", ["CPUExecutionProvider"])


def test_files_from_a_local_directory(tmp_path):
    """A local directory's onnx/ files are used, and a missing one is an error."""
    (tmp_path / "onnx").mkdir()
    for name in (
        "vision_encoder_int8.onnx",
        "vision_encoder.onnx",
        "prompt_encoder_mask_decoder.onnx",
    ):
        (tmp_path / "onnx" / name).write_bytes(b"")
    enc, dec = _sam3_onnx_files(str(tmp_path), "int8")
    assert Path(enc).name == "vision_encoder_int8.onnx"
    assert Path(dec).name == "prompt_encoder_mask_decoder.onnx"
    assert (
        Path(_sam3_onnx_files(str(tmp_path), "fp32")[0]).name == "vision_encoder.onnx"
    )
    with pytest.raises(FileNotFoundError):
        _sam3_onnx_files(str(tmp_path), "q4")


def test_get_mask_backend_sam3_onnx_uses_the_onnx_repo_by_default(monkeypatch):
    """The gated repo default is swapped for the ONNX repo; other ids are kept."""
    seen = {}

    def fake_from_pretrained(
        cls, model_id=SAM3_ONNX_REPO, device="cpu", encoder="auto", **kwargs
    ):
        seen.update(model_id=model_id, device=device)
        return "backend"

    monkeypatch.setattr(
        Sam3OnnxBackend, "from_pretrained", classmethod(fake_from_pretrained)
    )
    # The CLI's --sam3_model_id default names the gated torch repo; it is replaced.
    assert (
        get_mask_backend("sam3-onnx", sam3_model_id="facebook/sam3", device="cpu")
        == "backend"
    )
    assert seen["model_id"] == SAM3_ONNX_REPO
    get_mask_backend("SAM3-ONNX", sam3_model_id="/models/sam3-onnx", device="cuda")
    assert seen == {"model_id": "/models/sam3-onnx", "device": "cuda"}


# --------------------------------------------------------------------------- "boxes" prompt mode


def test_file_box_prompt_clips_and_rejects_degenerate_boxes():
    """Boxes clip to the image, take corners in any order, and need area."""
    p = file_box_prompt(np.array([-10, 5, 50, 500]), (100, 80))
    assert p.mode == FILE_BOXES_MODE and p.point_coords is None
    np.testing.assert_allclose(p.box, [0, 5, 50, 100])
    np.testing.assert_allclose(p.reject_box, p.box)
    # Corners in either order.
    np.testing.assert_allclose(
        file_box_prompt(np.array([50, 60, 10, 20]), (100, 100)).box, [10, 20, 50, 60]
    )
    for bad in ([5, 5, 5, 40], [200, 200, 300, 300], [np.nan, 0, 10, 10]):
        with pytest.raises(ValueError):
            file_box_prompt(np.array(bad, np.float32), (100, 100))


class BoxBackend:
    """Fills each prompt's box; records the prompts."""

    def __init__(self):
        """Start with no recorded prompts."""
        self.prompts = []

    def masks(self, image, prompts):
        """Fill each prompt's box; score every mask 0.8."""
        image = np.asarray(image)
        self.prompts.extend(prompts)
        out = []
        for p in prompts:
            m = np.zeros(image.shape[:2], bool)
            x1, y1, x2, y2 = p.box.astype(int)
            m[y1:y2, x1:x2] = True
            out.append(m)
        return out, [0.8] * len(prompts)


def test_boxes_mode_prompts_from_the_frame_boxes_and_keeps_their_name_and_category():
    """Each box is a prompt; its mask keeps the box's name, category and track."""
    track = sio.Track("A")
    boxes = [
        sio.UserBoundingBox.from_xyxy(
            10, 10, 40, 30, name="samq:1", category="mouse", track=track
        ),
        sio.UserBoundingBox.from_xyxy(5, 5, 5, 20, name="samq:2"),  # no area: skipped
        sio.UserBoundingBox.from_xyxy(50, 40, 70, 60, name="samq:3"),
    ]
    be = BoxBackend()
    layer = SamSegmentationLayer(be, prompt_mode="boxes")
    out = layer.masks_for_frame(np.zeros((80, 100), np.uint8), [], boxes)

    assert [p.mode for p in be.prompts] == ["boxes", "boxes"]
    assert [d["name"] for d in out] == ["samq:1", "samq:3"]
    assert [d["category"] for d in out] == ["mouse", ""]
    assert out[0]["track"] is track and out[0]["source"] == "sam3"
    assert out[0]["mask"].sum() == 30 * 20

    masks = Outputs(pred_masks=[out]).to_masks(0)
    assert [(m.name, m.source) for m in masks] == [
        ("samq:1", "sam3"),
        ("samq:3", "sam3"),
    ]
    assert getattr(masks[0].category, "name", masks[0].category) == "mouse"


def test_boxes_mode_ignores_instances_and_other_modes_ignore_boxes():
    """The boxes mode prompts from boxes only; an unknown mode is refused."""
    inst = sio.PredictedInstance.from_numpy(
        points_data=np.array([[20.0, 20.0]]),
        skeleton=sio.Skeleton(["a"]),
        point_scores=np.ones(1),
        score=1.0,
    )
    box = sio.UserBoundingBox.from_xyxy(10, 10, 40, 30, name="samq:1")
    be = BoxBackend()
    assert (
        len(
            SamSegmentationLayer(be, prompt_mode="boxes").masks_for_frame(
                np.zeros((50, 50), np.uint8), [inst], []
            )
        )
        == 0
    )
    with pytest.raises(ValueError):
        SamSegmentationLayer(be, prompt_mode="segment-everything")


def test_run_sam_segmentation_boxes_mode_end_to_end(minimal_instance, tmp_path):
    """run_sam_segmentation writes a named predicted mask per box to the .slp."""
    src = sio.load_slp(str(minimal_instance))
    lf = src.labeled_frames[0]
    h, w = np.asarray(lf.image).shape[:2]
    box = sio.UserBoundingBox.from_xyxy(
        10, 10, w // 2, h // 2, name="samq:7", category="fly"
    )
    labels = sio.Labels(
        videos=list(src.videos),
        skeletons=list(src.skeletons),
        labeled_frames=[
            sio.LabeledFrame(video=lf.video, frame_idx=lf.frame_idx, bboxes=[box])
        ],
    )
    out_path = tmp_path / "out.slp"
    run_sam_segmentation(
        labels,
        "sam3-onnx",
        backend=BoxBackend(),
        prompt_mode="boxes",
        output_path=str(out_path),
    )

    back = sio.load_slp(str(out_path))
    masks = [m for f in back.labeled_frames for m in f.masks]
    assert len(masks) == 1
    m = masks[0]
    assert isinstance(m, sio.PredictedSegmentationMask)
    assert m.name == "samq:7" and m.source == "sam3"
    assert getattr(m.category, "name", m.category) == "fly"
    assert m.score == pytest.approx(0.8)
