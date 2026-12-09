"""Tests for uploading models to SLEAP Share (``sleap_nn.share``, ``sleap-nn share``)."""

import hashlib
import json
import os
import re
import shutil
import sys
import types
import zipfile
from pathlib import Path

from click.testing import CliRunner
import numpy as np
from omegaconf import OmegaConf
import pytest
import sleap_io as sio

import sleap_nn
from sleap_nn import model_sources
from sleap_nn.checkpoints import export_safetensors
from sleap_nn.cli import cli
from sleap_nn.evaluation import Evaluator
from sleap_nn.evaluation_coco import coco_keypoint_metrics
from sleap_nn.share import (
    MAX_MANIFEST_BYTES,
    ShareError,
    _manifest,
    SharedModel,
    build_archive,
    check_upload_name,
    flatten_metrics,
    folder_names,
    load_model_metrics,
    scrub_local_paths,
    share_models,
)

ASSETS = Path(__file__).parent / "assets" / "model_ckpts"
CENTROID = ASSETS / "minimal_instance_centroid"
CENTERED = ASSETS / "minimal_instance_centered_instance"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A safetensors export of the centroid model. Copy it before changing it."""
    return export_safetensors(CENTROID, tmp_path_factory.mktemp("exported") / "model")


def _build(model_dirs, work: Path):
    """Build an archive. Returns ``(zip path, manifest)``."""
    work.mkdir()
    archive = work / "models.zip"
    build_archive(model_dirs, archive, work)
    with zipfile.ZipFile(archive) as zf:
        return archive, json.loads(zf.read("manifest.json"))


def _read(archive: Path) -> dict:
    """Return the contents of an archive: name -> bytes."""
    with zipfile.ZipFile(archive) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


# -- Names -------------------------------------------------------------------------


def test_folder_names():
    long = "x" * 80
    sources = ["my model (v2)", "a/centroid", "b/Centroid", "c/centroid", ".hidden"]
    sources += [
        "a..b",
        "end.",
        "___",
        "manifest.json",
        long,
        f"d/{long}",
        "\u00e9t\u00e9",
    ]
    names = folder_names([Path(s) for s in sources])

    assert names[:8] == [
        "my_model_v2_",
        "centroid",
        "Centroid-2",
        "centroid-3",
        "hidden",
        "a.b",
        "end",
        "model",
    ]
    assert names[8] == "manifest.json-2"
    assert names[9:] == ["x" * 64, "x" * 62 + "-2", "t_"]
    # What the server asks of a folder name.
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", n) for n in names)
    assert len({n.lower() for n in names}) == len(names)


@pytest.mark.parametrize("name", ["animal-topdown", "a", "0.1_x", "x" * 64])
def test_upload_name_allowed(name):
    check_upload_name(name)


@pytest.mark.parametrize("name", ["", "Animal", "-a", "a b", "me/a", "x" * 65, "a\n"])
def test_upload_name_refused(name):
    with pytest.raises(ShareError, match="cannot be used as a name"):
        check_upload_name(name)


# -- Archive -----------------------------------------------------------------------


def test_export_is_byte_reproducible(tmp_path):
    """The header of a safetensors export does not change from export to export."""
    exports = [export_safetensors(CENTROID, tmp_path / str(i)) for i in range(4)]
    assert len({(e / "model.safetensors").read_bytes() for e in exports}) == 1


@pytest.mark.parametrize("model_dirs", [[CENTROID], [CENTROID, CENTERED]])
def test_archive(model_dirs, tmp_path):
    archive, manifest = _build(model_dirs, tmp_path / "a")
    again, _ = _build(model_dirs, tmp_path / "b")
    assert archive.read_bytes() == again.read_bytes()

    names = [d.name for d in model_dirs]
    files = ("model.safetensors", "training_config.yaml", "training_log.csv")
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == ["manifest.json"] + [
            f"{name}/{file}" for name in names for file in files
        ]
        assert {i.compress_type for i in zf.infolist()} == {zipfile.ZIP_STORED}
        assert {i.date_time for i in zf.infolist()} == {(1980, 1, 1, 0, 0, 0)}

    assert manifest["manifest_version"] == 1
    assert manifest["created_by"] == {
        "tool": "sleap-nn",
        "version": sleap_nn.__version__,
    }
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", manifest["created_at"])
    assert [m["name"] for m in manifest["models"]] == names


def test_manifest_entry(tmp_path):
    archive, manifest = _build([CENTROID], tmp_path / "a")
    (entry,) = manifest["models"]

    assert entry["model_type"] == "centroid"
    assert entry["backbone"] == "UNet (16 filters, 1.5x rate, stride 8)"
    assert entry["parameters"] == 127161
    assert entry["skeleton"] == {"nodes": ["A", "B"], "edges": [[0, 1]]}
    assert entry["metrics"] == {}
    # The config is the one in the archive.
    config = _read(archive)["minimal_instance_centroid/training_config.yaml"]
    assert entry["config"] == OmegaConf.to_container(OmegaConf.create(config.decode()))
    assert entry["config"]["data_config"]["train_labels_path"] is None

    summary = dict(entry["summary"])
    assert summary["Optimizer"] == "Adam (lr=0.0001)"
    assert "Best val loss" in summary
    assert not {"Model type", "Backbone", "Training data"} & set(summary)
    assert all(isinstance(v, str) for row in entry["summary"] for v in row)


def test_created_at_is_from_the_weights(exported, tmp_path):
    os.utime(
        shutil.copytree(exported, tmp_path / "m") / "model.safetensors", (1e9, 1e9)
    )
    _, manifest = _build([tmp_path / "m"], tmp_path / "a")
    assert manifest["created_at"] == "2001-09-09T01:46:40Z"


def test_archive_leaves_private_things_out(exported, tmp_path):
    """Of a folder that is already an export, only the model is shared."""
    model = shutil.copytree(exported, tmp_path / "model")
    config = OmegaConf.load(model / "training_config.yaml")
    config.trainer_config.wandb.api_key = "SECRET"
    config.trainer_config.ckpt_dir = "/home/PRIVATE/runs"
    OmegaConf.update(
        config,
        "data_config.augmentation_config.intensity.dhf_bank",
        "C:\\PRIVATE\\a.npz",
    )
    OmegaConf.save(config, model / "training_config.yaml")
    (model / "metrics.val.0.json").write_text(
        json.dumps(
            {"distance_metrics": {"avg": 2.5, "video_paths": ["/PRIVATE/a.mp4"]}}
        )
    )
    (model / "metrics.test.0.json").write_text('{"mOKS": {"mOKS": 0.5}}')
    (model / "README.md").write_text("PRIVATE")
    for name in ("preview.jpg", "preview.gt.json", "preview.pred.json", "best.ckpt"):
        (model / name).write_text("PRIVATE")
    for name in ("notes.txt", "metrics.csv"):
        (model / name).write_text("PRIVATE")
    for name in ("initial_config.yaml", ".hidden.json", "bad.json", "labels.slp"):
        (model / name).write_text("PRIVATE")
    (model / "wandb").mkdir()
    (model / "wandb" / "wandb-metadata.json").write_text('"PRIVATE"')

    archive, manifest = _build([model], tmp_path / "a")
    contents = _read(archive)
    assert set(contents) == {"manifest.json"} | {
        f"model/{name}"
        for name in (
            "metrics.test.0.json",
            "metrics.val.0.json",
            "model.safetensors",
            "training_config.yaml",
            "training_log.csv",
        )
    }
    for data in contents.values():
        assert b"PRIVATE" not in data and b"SECRET" not in data
    (entry,) = manifest["models"]
    intensity = entry["config"]["data_config"]["augmentation_config"]["intensity"]
    assert intensity["dhf_bank"] == "a.npz"
    assert json.loads(contents["model/metrics.val.0.json"])["distance_metrics"] == {
        "avg": 2.5,
        "video_paths": ["a.mp4"],
    }
    # The weights, and files with nothing to take out, are passed through as they are.
    for name in ("model.safetensors", "metrics.test.0.json"):
        assert contents[f"model/{name}"] == (model / name).read_bytes()


def test_scrub_local_paths():
    assert scrub_local_paths(
        {
            "a": [
                "C:\\x\\y.slp",
                "D:/x/",
                "/x/y",
                "~/z",
                "../w",
                "\\\\srv\\s",
                "file:/q",
            ],
            "/data/a.slp": 1,
            "keep": [
                "a/b",
                "facebook/dinov2-small",
                "https://x.y/z",
                "",
                "/",
                1.5,
                None,
            ],
        }
    ) == {
        "a": ["y.slp", "x", "y", "z", "w", "s", "q"],
        "a.slp": 1,
        "keep": ["a/b", "facebook/dinov2-small", "https://x.y/z", "", "/", 1.5, None],
    }


def test_config_with_infinity(exported, tmp_path):
    model = shutil.copytree(exported, tmp_path / "model")
    config = OmegaConf.load(model / "training_config.yaml")
    config.trainer_config.early_stopping.min_delta = float("inf")
    OmegaConf.save(config, model / "training_config.yaml")
    _, manifest = _build([model], tmp_path / "a")
    trainer_config = manifest["models"][0]["config"]["trainer_config"]
    assert trainer_config["early_stopping"]["min_delta"] == "inf"


def test_manifest_too_large():
    """A manifest over the server's limit drops the configs."""
    config = {"x": "y" * MAX_MANIFEST_BYTES}
    model = SharedModel("m", Path("m"), {"name": "m", "config": config})
    data = _manifest([model])
    assert len(data) < MAX_MANIFEST_BYTES
    assert json.loads(data)["models"] == [{"name": "m", "config": None}]


def test_not_a_model(tmp_path):
    for path in (tmp_path / "missing", tmp_path):
        with pytest.raises(ShareError):
            build_archive([path], tmp_path / "a.zip", tmp_path)
    with pytest.raises(ShareError, match="1 to 16 models"):
        build_archive([CENTROID] * 17, tmp_path / "a.zip", tmp_path)


def test_round_trip(tmp_path, monkeypatch):
    """`sleap-nn predict -m` finds the models in what `sleap-nn share` uploads."""
    archive, _ = _build([CENTROID, CENTERED], tmp_path / "a")
    monkeypatch.setattr(
        model_sources,
        "_download",
        lambda url, dest, *_: (
            dest.parent.mkdir(parents=True),
            shutil.copy(archive, dest),
        ),
    )
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", str(tmp_path / "cache"))
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = f"https://share.invalid/abc/models.zip#sha256={sha256}"

    both = model_sources.resolve_model_source(url, progress=False)
    assert [Path(p).name for p in both] == [CENTERED.name, CENTROID.name]
    one = model_sources.resolve_model_source(f"{url}&models={CENTROID.name}")
    assert [Path(p).name for p in one] == [CENTROID.name]

    from sleap_nn.inference.predictor import Predictor

    Predictor.from_model_paths(both, device="cpu")


# -- Metrics -----------------------------------------------------------------------


def test_flatten_metrics():
    assert flatten_metrics(
        {
            "voc_metrics": {
                "oks_voc.mAP": 0.8,
                "oks_voc.mAR": 0.9,
                "oks_voc.AP": 0,
                "pck_voc.precisions": [[1.0]],
            },
            "mOKS": {"mOKS": 0.7},
            "distance_metrics": {"avg": 2.0, "p50": float("nan"), "p75": None},
            "mask_voc_metrics": {"mask_voc.AR": 0.6, "mask_voc.size_scheme": "coco"},
            "visibility_metrics": {"tp": 4, "precision": float("inf")},
            "bbox_mAP": 0.5,
            "flag": True,
            "pr_curve": {"scores": [0.1]},
        }
    ) == {
        "oks_voc.mAP": 0.8,
        "oks_voc.mAR": 0.9,
        "mOKS": 0.7,
        "distance.avg": 2.0,
        "mask_voc.AR": 0.6,
        "visibility.tp": 4,
        "bbox_mAP": 0.5,
    }


def test_flatten_metrics_leaves_out_undefined_coco_metrics():
    """-1 means undefined in the COCO keypoint evaluation, and only there."""
    skeleton = sio.Skeleton(["a", "b"])
    nothing = sio.Labels(skeletons=[skeleton])
    coco = coco_keypoint_metrics(nothing, nothing, sigmas=[0.1, 0.1], images=[])
    assert coco["coco.AP_M"] == coco["coco.AR50"] == -1
    assert flatten_metrics({"coco_metrics": coco}) == {
        "coco.n_images": 0,
        "coco.n_gt": 0,
        "coco.n_gt_ignore": 0,
        "coco.n_dt": 0,
    }

    metrics = {"coco_metrics": {"coco.AP": 0.0, "coco.AP_M": -1.0}, "other": -1}
    assert flatten_metrics(metrics) == {"coco.AP": 0.0, "other": -1}


def test_flatten_metrics_of_a_centroid_model():
    """The localization errors, which the evaluation reports twice, are kept once."""
    evaluator = object.__new__(Evaluator)
    evaluator.positive_pairs = [None] * 3
    evaluator.false_positives = [None]
    evaluator.false_negatives = []
    evaluator.match_method = "centroid"
    evaluator.dists_dict = {
        "dists": np.array([1.0, 2.5, 4.0]),
        "frame_idxs": [0, 1, 2],
        "video_paths": ["a.mp4"] * 3,
    }
    metrics = evaluator.evaluate()
    errors = ("avg", "p50", "p75", "p90", "p95", "p99")
    for key in errors:
        # If these ever differ, both should be shown.
        assert metrics["detection_metrics"][key] == pytest.approx(
            metrics["distance_metrics"][key]
        )

    counts = ("precision", "recall", "f1", "n_tp", "n_fp", "n_fn")
    assert set(flatten_metrics(metrics)) == {f"distance.{key}" for key in errors} | {
        f"detection.{key}" for key in counts
    }
    # Segmentation models have no distances to repeat.
    assert flatten_metrics({"detection_metrics": {"f1": 0.5, "avg": float("nan")}}) == {
        "detection.f1": 0.5
    }


def test_load_model_metrics(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps({"mOKS": {"mOKS": value}}))

    write("metrics.val.0.json", 0.5)
    write("metrics.val.1.json", 0.6)
    write("metrics.test.0.json", None)  # Nothing to show.
    (tmp_path / "metrics.train.0.json").write_text("{")  # Broken.
    (tmp_path / "metrics.val.0.npz").write_bytes(b"not read: there is a .json")
    assert load_model_metrics(tmp_path) == {
        "val": {"mOKS": 0.5},
        "val.1": {"mOKS": 0.6},
    }


def test_pickled_metrics(exported, tmp_path):
    """Metrics of old versions are pickles: read only next to a pickled checkpoint."""
    source = ASSETS / "single_instance_with_metrics"
    _, manifest = _build([source], tmp_path / "a")
    metrics = manifest["models"][0]["metrics"]
    assert set(metrics) == {"train", "val", "test"}
    assert {"oks_voc.mAP", "mOKS", "distance.p50", "pck.mPCK"} <= set(metrics["val"])

    model = shutil.copytree(exported, tmp_path / "model")
    shutil.copy(source / "val_0_pred_metrics.npz", model)
    _, manifest = _build([model], tmp_path / "b")
    assert manifest["models"][0]["metrics"] == {}


# -- Command -----------------------------------------------------------------------


class _Server:
    """What the stand-in ``sleap_share`` client was asked to do, and how it answers."""

    def __init__(self):
        self.authenticated = True
        self.login_error = None
        self.uploads = []
        self.previews = []
        self.upload_error = None
        self.preview_error = None
        self.warning = None
        self.url = "https://share.invalid"


@pytest.fixture
def server(monkeypatch):
    """Put a stand-in for the ``sleap_share`` package in ``sys.modules``."""
    server = _Server()
    module = types.ModuleType("sleap_share")

    class SleapShareError(Exception):
        pass

    for name in ("AuthenticationError", "ModelNameTakenError", "InvalidModelNameError"):
        setattr(module, name, type(name, (SleapShareError,), {}))

    class SleapShareClient:
        @property
        def is_authenticated(self):
            return server.authenticated

        def whoami(self):
            if server.login_error is not None:
                raise server.login_error

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def upload_model(
            self, archive, *, name=None, sha256=None, progress_callback=None
        ):
            if server.upload_error is not None:
                raise server.upload_error
            data = Path(archive).read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha256
            progress_callback(len(data), len(data))
            server.uploads.append((name, sha256, sorted(_read(archive))))
            return types.SimpleNamespace(
                shortcode="aB3xYz",
                share_url=f"{server.url}/aB3xYz",
                archive_url=f"{server.url}/aB3xYz/models.zip",
                display_name=f"me/{name}" if name else "aB3xYz",
                warning=server.warning,
            )

        def upload_model_preview(
            self, shortcode, model, *, image=None, gt=None, pred=None
        ):
            if server.preview_error is not None:
                raise server.preview_error
            parts = {"image": image, "gt": gt, "pred": pred}
            sent = {k: Path(v).read_text() for k, v in parts.items() if v is not None}
            server.previews.append((shortcode, model, sent))

    module.SleapShareError = SleapShareError
    module.SleapShareClient = SleapShareClient
    server.module = module
    monkeypatch.setitem(sys.modules, "sleap_share", module)
    return server


@pytest.fixture
def model(exported, tmp_path):
    """A model folder with two of the three parts of a preview."""
    model = shutil.copytree(exported, tmp_path / "animal")
    (model / "preview.jpg").write_text("image")
    (model / "preview.pred.json").write_text('"pred"')
    return model


def _share(*args, ask=False, **kwargs):
    """Run the command, with --yes unless it should ``ask``."""
    yes = [] if ask else ["--yes"]
    return CliRunner().invoke(cli, ["share", *map(str, args), *yes], **kwargs)


def _message(result):
    """Return the output of a command with its line breaks and frame taken out.

    The frame is drawn with box characters, or with colored spaces where the
    terminal is taken to have color (GitHub Actions on Linux).
    """
    plain = re.sub(r"\x1b\[[?0-9;]*[a-zA-Z]", "", result.output)
    return " ".join(re.sub("[\u2500-\u257f]", " ", plain).split())


def test_share(server, model):
    result = _share(model, CENTERED, "--name", "animal-topdown")
    assert result.exit_code == 0, result.output

    ((name, sha256, files),) = server.uploads
    assert name == "animal-topdown"
    assert {f.split("/")[0] for f in files} == {
        "manifest.json",
        "animal",
        CENTERED.name,
    }
    assert not any("preview" in f for f in files)
    assert server.previews == [
        ("aB3xYz", "animal", {"image": "image", "pred": '"pred"'})
    ]
    assert "preview of animal (preview.jpg, preview.pred.json)" in result.output
    assert "me/animal-topdown: https://share.invalid/aB3xYz\n" in result.output
    # stdout only: an earlier test may have sent the log lines to stderr, which
    # the runner appends after the command's own output.
    assert result.stdout.rstrip().splitlines()[-2:] == [
        "sleap-nn predict -i video.mp4 -m https://share.invalid/aB3xYz/models.zip",
        f"To pin these exact files, append #sha256={sha256} to the model link.",
    ]


def test_share_prints_the_page_link_where_it_loads(server, model):
    """On SLEAP Share itself the link to the page is all ``-m`` needs."""
    server.url = "https://slp.sh"
    result = _share(model, "--name", "animal")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "sleap-nn predict -i video.mp4 -m https://slp.sh/aB3xYz" in lines
    assert "models.zip" not in result.stdout


def test_share_without_a_name_suggests_one(server, model):
    result = _share(model)
    assert result.exit_code == 0, result.output
    assert result.stdout.rstrip().splitlines()[-1] == (
        "Give the upload a --name to get a readable link."
    )


def test_share_no_preview(server, model):
    result = _share(model, "--no-preview")
    assert result.exit_code == 0, result.output
    assert len(server.uploads) == 1
    assert server.previews == []


def test_share_from_python_leaves_out_the_preview(server, model):
    """It uploads without asking, so an image of the data must be asked for."""
    lines = []
    share_models([model], echo=lines.append)
    assert len(server.uploads) == 1
    assert server.previews == []
    assert not any("preview" in line for line in lines)

    share_models([model], preview=True, echo=lines.append)
    assert len(server.previews) == 1


def test_share_failed_preview_is_a_warning(server, model):
    server.preview_error = RuntimeError("preview too large")
    result = _share(model)
    assert result.exit_code == 0, result.output
    assert "Warning: could not upload the preview of animal: preview too large" in (
        result.output
    )
    assert "sleap-nn predict" in result.output


def test_share_shows_the_warning_of_the_server(server, model):
    server.warning = "The name was taken."
    result = _share(model, "--name", "a")
    assert result.exit_code == 0, result.output
    assert "Warning: The name was taken." in result.output


def test_share_without_the_package(monkeypatch, model):
    monkeypatch.setitem(sys.modules, "sleap_share", None)
    result = _share(model)
    assert result.exit_code == 1
    assert 'pip install "sleap-nn[share]"' in _message(result)


def test_share_with_an_old_package(server, model):
    del server.module.SleapShareClient.upload_model
    result = _share(model)
    assert result.exit_code == 1
    assert "too old" in _message(result)
    assert 'pip install -U "sleap-share>=0.2.0"' in _message(result)


def test_share_not_logged_in(server, model):
    server.authenticated = False
    result = _share(model)
    assert result.exit_code == 1
    assert "sleap-share login" in _message(result)


@pytest.mark.parametrize(
    "error, message",
    [
        ("AuthenticationError", "Run `sleap-share login`"),
        ("ModelNameTakenError", "already have an upload named 'mine'"),
        ("InvalidModelNameError", "The name 'mine' was refused: why"),
        ("SleapShareError", "The upload failed: why"),
    ],
)
def test_share_refused(server, model, error, message):
    server.upload_error = getattr(server.module, error)("why")
    result = _share(model, "--name", "mine")
    assert result.exit_code == 1
    assert message in _message(result)
    assert server.previews == []


def test_share_invalid_name_is_refused_before_anything_else(monkeypatch):
    monkeypatch.setitem(sys.modules, "sleap_share", None)
    result = _share("no-such-model", "--name", "Not Valid")
    assert result.exit_code == 1
    assert "'Not Valid' cannot be used as a name" in _message(result)


def test_share_not_a_model(server, tmp_path):
    result = _share(tmp_path)
    assert result.exit_code == 1
    assert "is not a trained model" in _message(result)
    assert server.uploads == []


@pytest.mark.parametrize(
    "error, message",
    [
        ("AuthenticationError", "your login has expired. Run `sleap-share login`"),
        ("SleapShareError", "Could not check your SLEAP Share login: why"),
    ],
)
def test_share_checks_the_login_before_anything_else(server, tmp_path, error, message):
    """Not after all models are exported (this folder does not even hold one)."""
    server.login_error = getattr(server.module, error)("why")
    result = _share(tmp_path)
    assert result.exit_code == 1
    assert message in _message(result)


PREVIEW_LINES = (
    "animal, preview: preview.jpg, preview.pred.json",
    "A preview is an image from the training data",
)


@pytest.mark.parametrize("answer", ["y", "n", ""])
def test_share_asks_first(server, model, monkeypatch, answer):
    monkeypatch.setattr("sleap_nn.cli._stdin_is_terminal", lambda: True)
    result = _share(model, ask=True, input=f"{answer}\n")

    # Everything is listed, with the preview, before the question.
    listing, question, _ = result.output.partition("Upload? [y/N]")
    assert question
    files = "model.safetensors, training_config.yaml, training_log.csv"
    for line in (f"  animal: {files}", "manifest.json", *PREVIEW_LINES):
        assert line in listing
    uploads = 1 if answer == "y" else 0
    assert len(server.uploads) == len(server.previews) == uploads
    assert (result.exit_code == 0) == (answer == "y")


def test_share_without_a_terminal_needs_yes(server, model, tmp_path):
    result = _share(model, ask=True, input="y\n")
    assert result.exit_code == 2
    assert "Pass --yes" in _message(result)
    assert server.uploads == []


def test_share_dry_run(monkeypatch, model):
    """Lists the files, without a login and without the package."""
    monkeypatch.setitem(sys.modules, "sleap_share", None)
    result = _share(model, "--dry-run", ask=True)
    assert result.exit_code == 0, result.output
    assert all(line in result.output for line in PREVIEW_LINES)
    assert "nothing was uploaded" in result.output

    result = _share(model, "--dry-run", "--no-preview", ask=True)
    assert "model.safetensors" in result.output
    assert "preview" not in result.output


def test_share_leaves_out_a_preview_that_was_turned_off(server, model):
    """The files are from an earlier run in the same folder."""
    config = OmegaConf.load(model / "training_config.yaml")
    config.trainer_config.save_preview = False
    OmegaConf.save(config, model / "training_config.yaml")

    result = _share(model)
    assert result.exit_code == 0, result.output
    assert len(server.uploads) == 1
    assert server.previews == []
    assert not any(line in result.stdout for line in PREVIEW_LINES)
