"""Tests for the dataset preview cached next to the checkpoints (`sleap_nn.preview`)."""

import json

import cv2
import numpy as np
import pytest
import sleap_io as sio
from loguru import logger
from omegaconf import OmegaConf

import sleap_nn.preview as preview_mod
import sleap_nn.training.model_trainer as model_trainer_mod
from sleap_nn.preview import choose_frame, write_preview, write_preview_predictions
from sleap_nn.train import run_training
from sleap_nn.training.model_trainer import ModelTrainer

NAMES = ("preview.jpg", "preview.gt.json", "preview.pred.json")
HEIGHT, WIDTH = 1200, 2000
SCALE = 1024 / WIDTH


def _cfg(head=None, **data):
    return OmegaConf.create(
        {"data_config": data, "model_config": {"head_configs": head or {}}}
    )


@pytest.fixture
def video(tmp_path):
    """Three noise frames (the worst case for JPEG size), larger than the preview."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(3):
        path = tmp_path / f"img{i}.png"
        cv2.imwrite(path.as_posix(), rng.integers(0, 256, (HEIGHT, WIDTH, 3), "uint8"))
        paths.append(path.as_posix())
    return sio.Video.from_filename(paths)


def _labels(video, **per_frame):
    """Labels with `per_frame[kind][i]` on frame `i`."""
    frames = [
        sio.LabeledFrame(video, i, **{k: v[i] for k, v in per_frame.items()})
        for i in range(3)
    ]
    return sio.Labels(videos=[video], labeled_frames=frames)


def _load(path):
    def refuse(constant):
        raise AssertionError(f"{constant} in {path.name}")

    return json.loads(path.read_text(), parse_constant=refuse)


def _check_files(folder, names=NAMES):
    """Check the files against the server's limits and return the JSON documents."""
    assert sorted(p.name for p in folder.glob("preview*")) == sorted(names)
    data = (folder / "preview.jpg").read_bytes()
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    assert len(data) <= 2 * 1024 * 1024
    height, width = cv2.imdecode(np.frombuffer(data, "uint8"), 1).shape[:2]
    assert max(height, width) <= 1024
    docs = []
    for name in names:
        if not name.endswith(".json"):
            continue
        assert (folder / name).stat().st_size <= 512 * 1024
        doc = _load(folder / name)
        assert doc["version"] == 1
        assert doc["image"] == {"width": width, "height": height}
        assert len(doc["instances"]) <= 500
        for inst in doc["instances"]:
            if "points" in inst:
                assert len(inst["points"]) == len(doc["skeleton"]["nodes"])
                scores = inst.get("point_scores", inst["points"])
                assert len(scores) == len(inst["points"])
        docs.append(doc)
    return docs


@pytest.fixture
def out(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    return folder


@pytest.fixture
def skeleton():
    return sio.Skeleton(["a", "b", "c"], edges=[("a", "b"), ("b", "c")])


def _pose(skeleton, offset=0.0):
    points = np.array([[100, 200], [np.nan, np.nan], [1900, 1100]], "float64")
    return sio.Instance.from_numpy(points + offset, skeleton=skeleton)


def test_pose_preview(video, out, skeleton):
    # Frames 1 and 2 tie. Predictions and empty instances don't count as labels.
    empty = sio.Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skeleton)
    predicted = sio.PredictedInstance.from_numpy(
        np.zeros((3, 2)), skeleton=skeleton, score=1.0
    )
    labels = _labels(
        video,
        instances=[
            [_pose(skeleton), empty, predicted, predicted],
            [_pose(skeleton), _pose(skeleton, 50)],
            [_pose(skeleton), _pose(skeleton)],
        ],
    )
    cfg = _cfg(user_instances_only=True)
    preview = write_preview([], [labels], out, cfg, "centered_instance")
    assert (preview.split, preview.index, preview.frame.frame_idx) == ("val", 0, 1)

    pred = sio.PredictedInstance.from_numpy(
        np.array([[300, 400], [np.nan, np.nan], [1000, 600]], "float64"),
        skeleton=skeleton,
        point_scores=np.array([0.9, np.nan, 0.5]),
        score=0.7,
        track=sio.Track("fly"),
    )
    other = sio.PredictedInstance.from_numpy(
        np.ones((3, 2)), skeleton=skeleton, score=float("nan")
    )
    _labels(video, instances=[[other], [other, pred], []]).save(
        (out / "labels_pr.val.0.slp").as_posix()
    )
    assert write_preview_predictions(preview, out, "centered_instance")

    gt, pr = _check_files(out)
    assert gt["skeleton"] == {"nodes": ["a", "b", "c"], "edges": [[0, 1], [1, 2]]}
    assert len(gt["instances"]) == 2
    for inst, offset in zip(gt["instances"], (0, 50)):
        assert set(inst) == {"points"} and inst["points"][1] is None
        for point, xy in ((0, (100, 200)), (2, (1900, 1100))):
            expected = (np.array(xy) + offset) * SCALE
            np.testing.assert_allclose(inst["points"][point], expected, atol=0.6)
    # Highest score first; a NaN score is left out.
    best, rest = pr["instances"]
    np.testing.assert_allclose(best["points"][2], [512, 307.2], atol=0.6)
    assert best["points"][1] is None and best["point_scores"] == [0.9, None, 0.5]
    assert best["score"] == 0.7 and best["label"] == "fly"
    assert "score" not in rest


def test_box_preview(video, out):
    def box(x, cls=sio.UserBoundingBox, **kwargs):
        return cls(x1=x, y1=100, x2=x + 200, y2=300, **kwargs)

    labels = _labels(
        video,
        bboxes=[
            [box(0, category="animal")],
            [box(10, category="animal"), box(1000, category="other")],
            # More boxes, but of a class this detector is not trained on.
            [box(i, category="car") for i in range(5)],
        ],
    )
    head = {"bbox_centernet": {"center": {"categories": ["animal", "other"]}}}
    preview = write_preview([labels], [labels], out, _cfg(head), "bbox_centernet")
    assert preview.frame.frame_idx == 1

    predicted = [
        box(i, sio.PredictedBoundingBox, score=score, category="other")
        for i, score in enumerate([0.1, *np.linspace(0.3, 0.9, 600)])
    ]
    _labels(video, bboxes=[[], predicted, []]).save(
        (out / "labels_pr.val.0.slp").as_posix()
    )
    assert write_preview_predictions(preview, out, "bbox_centernet")

    gt, pr = _check_files(out)
    assert "skeleton" not in gt and "skeleton" not in pr
    assert [i["label"] for i in gt["instances"]] == ["animal", "other"]
    np.testing.assert_allclose(
        gt["instances"][1]["bbox"],
        np.array([1000, 100, 1200, 300]) * SCALE,
        atol=0.6,
    )
    scores = [i["score"] for i in pr["instances"]]
    assert len(scores) == 500 and scores == sorted(scores, reverse=True)
    assert scores[0] == 0.9 and set(pr["instances"][0]) == {"bbox", "score", "label"}


def test_centroid_preview(video, out, skeleton):
    labels = _labels(
        video,
        instances=[[_pose(skeleton)], [], []],
        centroids=[[], [], [sio.UserCentroid(x=1000, y=500)]],
    )
    head = {"centroid": {"confmaps": {"anchor_part": "c"}}}
    preview = write_preview([], [labels], out, _cfg(head), "centroid")
    assert preview.frame.frame_idx == 0

    one_node = sio.get_centroid_skeleton()
    pred = sio.PredictedInstance.from_numpy(
        np.array([[500.0, 500.0]]), one_node, point_scores=np.array([0.8]), score=0.8
    )
    _labels(video, instances=[[pred], [], []]).save(
        (out / "labels_pr.val.0.slp").as_posix()
    )
    assert write_preview_predictions(preview, out, "centroid")

    gt, pr = _check_files(out)
    for doc in (gt, pr):
        assert doc["skeleton"] == {"nodes": ["centroid"], "edges": []}
    anchor = gt["instances"][0]["points"]
    np.testing.assert_allclose(anchor, [[1900 * SCALE, 1100 * SCALE]], atol=0.6)
    assert pr["instances"] == [
        {
            "points": [[256.0, pytest.approx(256, abs=0.6)]],
            "point_scores": [0.8],
            "score": 0.8,
        }
    ]


def test_centroid_preview_targets(video, out, skeleton):
    """The fallback of a missing anchor node, and an annotated centroid."""
    cfg = _cfg({"centroid": {"confmaps": {"anchor_part": "b"}}})
    labels = _labels(video, instances=[[_pose(skeleton)], [], []])
    write_preview([], [labels], out, cfg, "centroid")
    (gt,) = _check_files(out, NAMES[:2])
    mean = [[1000 * SCALE, 650 * SCALE]]
    np.testing.assert_allclose(gt["instances"][0]["points"], mean, atol=0.6)

    labels = _labels(video, centroids=[[], [sio.UserCentroid(x=1000, y=500)], []])
    write_preview([], [labels], out, cfg, "centroid")
    (gt,) = _check_files(out, NAMES[:2])
    np.testing.assert_allclose(gt["instances"][0]["points"], [[512, 256]], atol=0.6)


def test_segmentation_preview(video, out):
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[100:300, 1000:1500] = True
    user = sio.UserSegmentationMask.from_numpy(mask)
    labels = _labels(video, masks=[[], [user], []])
    preview = write_preview([], [labels], out, _cfg(), "bottomup_segmentation")
    predicted = sio.PredictedSegmentationMask.from_numpy(mask, score=0.6)
    _labels(video, masks=[[], [predicted], []]).save(
        (out / "labels_pr.val.0.slp").as_posix()
    )
    assert write_preview_predictions(preview, out, "bottomup_segmentation")
    gt, pr = _check_files(out)
    box = np.array([1000, 100, 1500, 300]) * SCALE
    for doc in (gt, pr):
        np.testing.assert_allclose(doc["instances"][0]["bbox"], box, atol=0.6)
    assert pr["instances"][0]["score"] == 0.6

    # A whole-frame mask has no instances to draw: the image only, and the files of
    # an earlier preview are gone.
    preview = write_preview([], [labels], out, _cfg(), "semantic_segmentation")
    assert not write_preview_predictions(preview, out, "semantic_segmentation")
    _check_files(out, NAMES[:1])


def test_choose_frame(video, out, skeleton):
    cfg, pose = _cfg(), [_pose(skeleton)]
    none = _labels(video, instances=[[], [], []])
    one = _labels(video, instances=[[], pose, pose])
    two = _labels(video, instances=[pose, pose, pose * 2])
    for _ in range(2):  # the same every time
        found = choose_frame([two], [none, one, one], cfg, "bottomup")
        assert (found.split, found.index, found.frame.frame_idx) == ("val", 1, 1)
        found = choose_frame([one, two], [one, two], cfg, "bottomup")
        assert (found.split, found.index, found.frame.frame_idx) == ("val", 1, 2)
        for val in ([], [none]):
            found = choose_frame([none, two], val, cfg, "bottomup")
            assert (found.split, found.index, found.frame.frame_idx) == ("train", 1, 2)
    # Nothing labeled, nothing written.
    assert write_preview([none], [none], out, cfg, "bottomup") is None
    assert not list(out.iterdir())


def test_document_size_limit(video, out, monkeypatch):
    """Detections that don't fit in the JSON limit are cut, best first."""
    monkeypatch.setattr(preview_mod, "MAX_JSON_BYTES", 2000)
    skeleton = sio.Skeleton([f"n{i}" for i in range(10)])
    poses = [
        sio.Instance.from_numpy(np.full((10, 2), 10.0 * i), skeleton=skeleton)
        for i in range(40)
    ]
    labels = _labels(video, instances=[poses, [], []])
    write_preview([], [labels], out, _cfg(), "bottomup")
    (gt,) = _check_files(out, NAMES[:2])
    assert (out / NAMES[1]).stat().st_size <= 2000
    assert 0 < len(gt["instances"]) < 40
    assert gt["instances"][0]["points"][0] == [0, 0]


def _train_config(config, tmp_path):
    cfg = config.copy()
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.min_train_steps_per_epoch = 1
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.ckpt_dir = tmp_path.as_posix()
    cfg.trainer_config.run_name = "run"
    cfg.trainer_config.eval = {"post_train_splits": ["val"]}
    return cfg


@pytest.fixture
def logged():
    messages = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink)


def test_training_writes_preview(config, minimal_instance, tmp_path, logged):
    run_training(_train_config(config, tmp_path))
    gt, _ = _check_files(tmp_path / "run")
    assert not [m for m in logged if "preview" in m]
    lf = sio.load_slp(minimal_instance.as_posix())[0]
    assert gt["image"] == {"width": lf.image.shape[1], "height": lf.image.shape[0]}
    np.testing.assert_allclose(
        [inst["points"] for inst in gt["instances"]],
        [inst.numpy() for inst in lf.user_instances],
        atol=0.01,
    )


def test_training_survives_preview_errors(config, tmp_path, monkeypatch, logged):
    def fail(*args, **kwargs):
        raise RuntimeError("broken preview")

    with monkeypatch.context() as m:
        m.setattr(preview_mod, "_encode_jpeg", fail)
        run_training(_train_config(config, tmp_path))
    assert (tmp_path / "run" / "best.ckpt").exists()
    assert not list((tmp_path / "run").glob("preview*"))
    assert [m for m in logged if "preview: broken preview" in m]

    # Failing on the predictions keeps the image and the ground truth.
    trainer = ModelTrainer.get_model_trainer_from_config(
        _train_config(config, tmp_path / "other")
    )
    trainer._setup_model_ckpt_dir()
    trainer._write_preview()
    monkeypatch.setattr(model_trainer_mod, "write_preview_predictions", fail)
    trainer._write_preview_predictions()
    assert [m for m in logged if "predictions: broken preview" in m]
    _check_files(tmp_path / "other" / "run", NAMES[:2])


@pytest.mark.parametrize("case", ["off", "other_rank"])
def test_preview_not_written(config, tmp_path, monkeypatch, case):
    cfg = _train_config(config, tmp_path)
    if case == "off":
        cfg.trainer_config.save_preview = False
    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer._setup_model_ckpt_dir()
    if case == "other_rank":
        monkeypatch.setattr(model_trainer_mod, "RANK", 1)
    run_dir = tmp_path / "run"
    trainer._write_preview()
    (run_dir / "labels_gt.val.0.slp").rename(run_dir / "labels_pr.val.0.slp")
    trainer._write_preview_predictions()
    assert not list(run_dir.glob("preview*"))


@pytest.mark.parametrize(
    "dtype, top, shape",
    [
        ("uint8", 255, (60, 80)),
        ("uint16", 4095, (60, 80, 1)),
        ("float32", 1.0, (60, 80, 3)),
    ],
)
def test_encode_jpeg_image_types(dtype, top, shape):
    """Grayscale, 16-bit and float frames: bright stays bright, dark stays dark."""
    image = np.zeros(shape, dtype)
    image[:, 40:] = top
    data, size = preview_mod._encode_jpeg(image)
    assert size == (80, 60)
    decoded = cv2.imdecode(np.frombuffer(data, "uint8"), cv2.IMREAD_GRAYSCALE)
    assert decoded.shape == (60, 80)
    assert decoded[:, :30].mean() < 10 and decoded[:, 50:].mean() > 245


def test_predictions_of_another_frame_or_video_layout(video, out, skeleton, tmp_path):
    labels = _labels(video, instances=[[], [_pose(skeleton)], []])
    preview = write_preview([], [labels], out, _cfg(), "single_instance")
    assert preview.frame.frame_idx == 1
    pred = sio.PredictedInstance.from_numpy(
        np.full((3, 2), 10.0), skeleton=skeleton, score=0.5
    )
    path = (out / "labels_pr.val.0.slp").as_posix()

    # The predictions don't have the preview's frame.
    only_frame_0 = sio.LabeledFrame(video, 0, instances=[pred])
    sio.Labels(videos=[video], labeled_frames=[only_frame_0]).save(path)
    assert not write_preview_predictions(preview, out, "single_instance")
    assert not (out / "preview.pred.json").exists()

    # The predictions list one more video, so videos are matched, not counted.
    extra = tmp_path / "extra.png"
    cv2.imwrite(extra.as_posix(), np.zeros((8, 8, 3), "uint8"))
    predicted = _labels(video, instances=[[], [pred], []])
    predicted.videos.insert(0, sio.Video.from_filename([extra.as_posix()]))
    predicted.save(path)
    assert write_preview_predictions(preview, out, "single_instance")
    (doc,) = _check_files(out, NAMES)[1:]
    assert len(doc["instances"]) == 1 and doc["instances"][0]["score"] == 0.5
