"""Direct unit tests for ``sleap_nn.inference.run.predict`` (#584 coverage gap).

The CLI tests mock ``run.predict`` as the patch target, so its own body (the
two source guards, build-kwargs assembly, the from_export_dir branch, and the
output_path save) was never executed by fast tests. These tests run that body
with ``Predictor`` mocked so no checkpoints are loaded.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import sleap_io as sio
from _pytest.logging import LogCaptureFixture
from loguru import logger

from sleap_nn.inference.run import (
    _resolve_embed,
    _video_has_embedded_images,
    predict,
    save_analysis_h5_files,
    save_predictions,
)


@pytest.fixture
def caplog(caplog: LogCaptureFixture):
    """Route loguru records into pytest's ``caplog`` (project convention)."""
    handler_id = logger.add(
        caplog.handler,
        format="{message}",
        level=0,
        filter=lambda record: record["level"].no >= caplog.handler.level,
        enqueue=False,
    )
    yield caplog
    logger.remove(handler_id)


def _mock_predictor():
    """A Predictor stand-in whose predict() returns a MagicMock Labels."""
    predictor = MagicMock()
    predictor.predict.return_value = MagicMock(name="labels")
    return predictor


def test_predict_requires_exactly_one_source():
    """Both or neither of model_paths/export_dir is a ValueError."""
    with pytest.raises(ValueError, match="not both"):
        predict("x.mp4", model_paths=["m"], export_dir="d")
    with pytest.raises(ValueError, match="required"):
        predict("x.mp4")


def test_predict_model_paths_forwards_build_and_override_kwargs():
    """from_model_paths gets construction kwargs (incl. PAF knobs); predict gets
    the prediction-time overrides; conditional kwargs only when set (#584).
    """
    pred = _mock_predictor()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=pred,
    ) as mock_factory:
        predict(
            "video.mp4",
            model_paths=["/m"],
            device="cpu",
            batch_size=8,
            paf_workers=2,
            min_line_scores=0.4,
            n_points=7,
            peak_threshold=0.3,
            max_instances=2,
            return_pafs=True,
        )
    bk = mock_factory.call_args[1]
    assert bk["device"] == "cpu"
    assert bk["batch_size"] == 8
    assert bk["paf_workers"] == 2
    # PAF knobs threaded to construction.
    assert abs(bk["min_line_scores"] - 0.4) < 1e-9
    assert bk["n_points"] == 7
    # Conditional kwargs absent when not provided.
    assert "filter_config" not in bk
    assert "tracker_config" not in bk
    assert "anchor_part" not in bk
    # Prediction-time overrides forwarded to predict().
    pk = pred.predict.call_args[1]
    assert abs(pk["peak_threshold"] - 0.3) < 1e-9
    assert pk["max_instances"] == 2
    assert pk["return_pafs"] is True


def test_predict_forwards_conditional_kwargs_when_set():
    """filter_config / tracker_config / anchor_part / centroid_only forwarded
    only when non-None/truthy.
    """
    from sleap_nn.inference.filters import FilterConfig
    from sleap_nn.inference.tracking import TrackerConfig

    pred = _mock_predictor()
    fc, tc = FilterConfig(), TrackerConfig()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=pred,
    ) as mock_factory:
        predict(
            "video.mp4",
            model_paths=["/m"],
            device="cpu",
            filter_config=fc,
            tracker_config=tc,
            anchor_part="head",
            centroid_only=True,
        )
    bk = mock_factory.call_args[1]
    assert bk["filter_config"] is fc
    assert bk["tracker_config"] is tc
    assert bk["anchor_part"] == "head"
    assert bk["centroid_only"] is True


def test_predict_export_dir_branch():
    """export_dir routes to from_export_dir (not from_model_paths)."""
    pred = _mock_predictor()
    with (
        patch(
            "sleap_nn.inference.predictor.Predictor.from_export_dir",
            return_value=pred,
        ) as mock_export,
        patch("sleap_nn.inference.predictor.Predictor.from_model_paths") as mock_model,
    ):
        predict("video.mp4", export_dir="/exp", device="cpu")
    assert mock_export.called
    assert not mock_model.called


@pytest.mark.parametrize(
    "given, expected",
    [({}, False), (None, False), ("auto", "auto"), (False, False), (True, True)],
)
def test_predict_export_dir_uploads_only_when_asked(given, expected):
    """An exported model folder: off when unset, else what was given, as given."""
    kwargs = {} if given == {} else {"upload_batches": given, "pinned_decode": False}
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_export_dir",
        return_value=_mock_predictor(),
    ) as mock_export:
        predict("video.mp4", export_dir="/exp", device="cpu", **kwargs)
    got = mock_export.call_args.kwargs["upload_batches"]
    assert got == expected and type(got) is type(expected)
    assert mock_export.call_args.kwargs["pinned_decode"] is (given == {})


@pytest.mark.parametrize(
    "upload_batches, expected",
    [(None, False), ("auto", "auto"), (False, False), (True, True)],
)
def test_build_predictor_passes_upload_batches_to_an_export_dir(
    upload_batches, expected
):
    """The hop on its own: what ``from_export_dir`` gets for each value."""
    import inspect

    from sleap_nn.inference.run import _build_predictor, _predict_defaults

    defaults = _predict_defaults()
    build = {
        name: defaults.get(name)
        for name in inspect.signature(_build_predictor).parameters
    }
    build.update(
        model_paths=None,
        export_dir="/exp",
        device="cpu",
        box_mode=None,
        upload_batches=upload_batches,
    )
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_export_dir",
        return_value=_mock_predictor(),
    ) as mock_export:
        _build_predictor(**build)
    got = mock_export.call_args.kwargs["upload_batches"]
    assert got == expected and type(got) is type(expected)


@pytest.mark.parametrize(
    "given, upload_batches, memory_format",
    [
        ({}, None, "contiguous"),
        ({"upload_batches": "auto"}, "auto", "contiguous"),
        ({"upload_batches": False}, False, "contiguous"),
        ({"upload_batches": True}, True, "contiguous"),
        ({"memory_format": "channels_last"}, None, "channels_last"),
        (
            {"upload_batches": True, "memory_format": "channels_last"},
            True,
            "channels_last",
        ),
        ({"frames_on_gpu": True}, True, "contiguous"),  # the deprecated alias
    ],
)
def test_predict_passes_upload_batches_and_memory_format_to_the_factory(
    caplog, given, upload_batches, memory_format
):
    """``predict`` -> ``_build_predictor`` -> ``Predictor.from_model_paths``.

    Both options reach the factory with ``predict``'s values (unset / contiguous
    unless given). ``frames_on_gpu`` is resolved in ``predict``: the factory gets
    ``upload_batches=True``, never the old name, and one warning is logged.
    """
    pred = _mock_predictor()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=pred,
    ) as mock_factory:
        predict("video.mp4", model_paths=["/m"], device="cpu", **given)
    bk = mock_factory.call_args.kwargs
    assert bk["upload_batches"] == upload_batches
    assert type(bk["upload_batches"]) is type(upload_batches)
    assert bk["memory_format"] == memory_format
    assert bk["pinned_decode"] is True
    assert "frames_on_gpu" not in bk
    alias = "frames_on_gpu is now upload_batches"
    assert caplog.text.count(alias) == ("frames_on_gpu" in given)


def test_build_predictor_passes_upload_batches_and_memory_format():
    """The hop on its own: ``_build_predictor`` hands both to the factory."""
    import inspect

    from sleap_nn.inference.run import _build_predictor, _predict_defaults

    defaults = _predict_defaults()
    build = {
        name: defaults.get(name)
        for name in inspect.signature(_build_predictor).parameters
    }
    build.update(
        model_paths=["/m"],
        device="cpu",
        box_mode=None,
        upload_batches=True,
        memory_format="channels_last",
        pinned_decode=False,
    )
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=_mock_predictor(),
    ) as mock_factory:
        _build_predictor(**build)
    bk = mock_factory.call_args.kwargs
    assert bk["upload_batches"] is True and bk["memory_format"] == "channels_last"
    assert bk["pinned_decode"] is False


def test_predict_export_dir_ignores_memory_format_with_warning(caplog):
    """memory_format applies to trained checkpoints: an export dir warns, drops it."""
    pred = _mock_predictor()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_export_dir",
        return_value=pred,
    ) as mock_export:
        predict(
            "video.mp4", export_dir="/exp", device="cpu", memory_format="channels_last"
        )
    assert "memory_format" not in mock_export.call_args.kwargs
    assert "memory_format='channels_last' is ignored" in caplog.text


def test_predict_export_dir_refuses_precision():
    """An exported model keeps its exported precision: bf16 / fp16 raise, "32" runs."""
    pred = _mock_predictor()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_export_dir",
        return_value=pred,
    ) as mock_export:
        for precision in ("bf16", "fp16"):
            with pytest.raises(ValueError, match="precision is not available"):
                predict(
                    "video.mp4", export_dir="/exp", device="cpu", precision=precision
                )
        assert not mock_export.called
        predict("video.mp4", export_dir="/exp", device="cpu", precision="32")
    assert "precision" not in mock_export.call_args.kwargs


def test_predict_forwards_precision_to_from_model_paths():
    """precision reaches the checkpoint build only when it is not the default."""
    for kwargs, expected in (({}, None), ({"precision": "fp16"}, "fp16")):
        with patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths",
            return_value=_mock_predictor(),
        ) as mock_factory:
            predict("video.mp4", model_paths=["/m"], device="cpu", **kwargs)
        assert mock_factory.call_args.kwargs.get("precision") == expected


def test_predict_part_model_precision_follows_the_device():
    """The part model is built at the run's precision on CUDA; off CUDA at "32".

    Off CUDA the precision does nothing and the pose predictor's build has said
    so: building the part model with it would log the same warning again.
    """
    for device, expected in (("cuda", "bf16"), ("cuda:0", "bf16"), ("cpu", "32")):
        with (
            patch(
                "sleap_nn.inference.predictor.Predictor.from_model_paths",
                return_value=_mock_predictor(),
            ) as mock_factory,
            patch(
                "sleap_nn.inference.keypoint_crops.run_part_stage",
                return_value=MagicMock(name="merged"),
            ) as mock_part,
        ):
            predict(
                "video.mp4",
                model_paths=["/pose"],
                part_model_paths=["/part"],
                part_crop_rule={"rule": "stub"},
                device=device,
                precision="bf16",
            )
        assert mock_factory.call_args.kwargs["precision"] == "bf16"
        assert mock_part.call_args.kwargs["precision"] == expected


def test_predict_export_dir_forwards_runtime_and_knobs():
    """runtime + exported-model build knobs reach from_export_dir."""
    pred = _mock_predictor()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_export_dir",
        return_value=pred,
    ) as mock_export:
        predict(
            "video.mp4",
            export_dir="/exp",
            device="cpu",
            runtime="onnx",
            min_instance_peaks=3,
            min_line_scores=0.5,
            emit_centroid="centroid",
            max_instances=7,
        )
    bk = mock_export.call_args.kwargs
    assert bk["runtime"] == "onnx"
    assert bk["min_instance_peaks"] == 3
    assert bk["min_line_scores"] == 0.5
    assert bk["emit_centroid"] == "centroid"
    assert bk["max_instances"] == 7


def test_predict_saves_when_output_path_given(tmp_path):
    """output_path triggers labels.save."""
    pred = _mock_predictor()
    out = tmp_path / "out.slp"
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=pred,
    ):
        labels = predict(
            "video.mp4", model_paths=["/m"], device="cpu", output_path=str(out)
        )
    labels.save.assert_called_once()


def test_predict_device_auto_resolves(monkeypatch):
    """device='auto' resolves to cpu when no accelerator is available."""
    import torch

    pred = _mock_predictor()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=pred,
    ) as mock_factory:
        predict("video.mp4", model_paths=["/m"], device="auto")
    assert mock_factory.call_args[1]["device"] == "cpu"


# ── output_format / analysis HDF5 export ───────────────────────────────


def _toy_predicted_labels(video_filenames, frames_per_video):
    """Build a Labels with empty-instance frames for the given videos.

    ``frames_per_video[i]`` LabeledFrames are attached to video ``i``. The
    analysis-HDF5 path logic only counts frames per video (it does not inspect
    instances), so empty instance lists are sufficient for naming/skip tests.
    """
    skeleton = sio.Skeleton(["A", "B"])
    videos = [sio.Video.from_filename(fn) for fn in video_filenames]
    labeled_frames = []
    for vi, n in enumerate(frames_per_video):
        for frame_idx in range(n):
            labeled_frames.append(
                sio.LabeledFrame(video=videos[vi], frame_idx=frame_idx, instances=[])
            )
    return sio.Labels(
        videos=videos, skeletons=[skeleton], labeled_frames=labeled_frames
    )


def test_save_predictions_invalid_format_raises():
    """An unknown output_format raises ValueError before any write."""
    with pytest.raises(ValueError, match="Invalid output_format"):
        save_predictions(MagicMock(), "out.slp", output_format="csv")


def test_save_predictions_both_writes_slp_and_h5(minimal_instance, tmp_path):
    """A multi-format request writes both a .slp and an analysis .h5 that round-trip."""
    labels = sio.load_slp(minimal_instance.as_posix())
    out = tmp_path / "preds.slp"
    h5_written = save_predictions(labels, out, output_format=["slp", "analysis_h5"])
    assert out.exists()
    assert h5_written == [tmp_path / "preds.analysis.h5"]
    assert h5_written[0].exists()
    # Both files round-trip back to Labels.
    assert isinstance(sio.load_slp(out.as_posix()), sio.Labels)
    assert isinstance(sio.load_analysis_h5(h5_written[0].as_posix()), sio.Labels)


def test_save_predictions_logs_output_path_and_saved_confirmation(
    minimal_instance, tmp_path, caplog
):
    """Regression: legacy ``run_inference`` logs 'Predictions output path: ...'
    and 'Saved file at: ...' after writing -- the new pipeline's
    ``save_predictions`` previously logged nothing for the primary ``.slp``
    write (only the optional ``analysis_h5`` export got a log line)."""
    labels = sio.load_slp(minimal_instance.as_posix())
    out = tmp_path / "preds.slp"
    save_predictions(labels, out)
    assert f"Predictions output path: {out}" in caplog.text
    assert "Saved file at:" in caplog.text


def test_save_predictions_analysis_h5_only_does_not_log_slp_confirmation(
    minimal_instance, tmp_path, caplog
):
    """No .slp write -> no 'Predictions output path' / 'Saved file at' lines."""
    labels = sio.load_slp(minimal_instance.as_posix())
    out = tmp_path / "preds.slp"
    save_predictions(labels, out, output_format="analysis_h5")
    assert "Predictions output path:" not in caplog.text
    assert "Saved file at:" not in caplog.text


def test_save_predictions_analysis_h5_only_skips_slp(minimal_instance, tmp_path):
    """output_format='analysis_h5' writes only the .h5 (no .slp)."""
    labels = sio.load_slp(minimal_instance.as_posix())
    out = tmp_path / "preds.slp"
    h5_written = save_predictions(labels, out, output_format="analysis_h5")
    assert not out.exists()
    assert h5_written == [tmp_path / "preds.analysis.h5"]
    assert h5_written[0].exists()


def test_save_analysis_h5_files_one_per_video_with_names(tmp_path):
    """Multi-video predictions write one .h5 per video, with names embedded."""
    labels = _toy_predicted_labels(
        ["/data/sessionA.mp4", "/data/sessionB.mp4"], frames_per_video=[2, 3]
    )
    out = tmp_path / "out.predictions.slp"
    with patch("sleap_nn.inference.run.sio.save_analysis_h5") as mock_save:
        written = save_analysis_h5_files(labels, out)
    assert written == [
        tmp_path / "out.sessionA.analysis.h5",
        tmp_path / "out.sessionB.analysis.h5",
    ]
    assert [c.kwargs["video"] for c in mock_save.call_args_list] == [0, 1]


def test_save_analysis_h5_files_skips_empty_videos(tmp_path):
    """A video with no predicted frames is skipped; the single output is unnamed."""
    labels = _toy_predicted_labels(
        ["/data/sessionA.mp4", "/data/sessionB.mp4"], frames_per_video=[2, 0]
    )
    out = tmp_path / "out.predictions.slp"
    with patch("sleap_nn.inference.run.sio.save_analysis_h5") as mock_save:
        written = save_analysis_h5_files(labels, out)
    # Only the non-empty video 0 is written; single file -> no name embedded.
    assert written == [tmp_path / "out.analysis.h5"]
    assert mock_save.call_count == 1
    assert mock_save.call_args_list[0].kwargs["video"] == 0


def test_save_analysis_h5_files_disambiguates_colliding_names(tmp_path):
    """Videos sharing a filename stem get the video index appended for uniqueness."""
    labels = _toy_predicted_labels(
        ["/a/clip.mp4", "/b/clip.mp4"], frames_per_video=[1, 1]
    )
    out = tmp_path / "out.predictions.slp"
    with patch("sleap_nn.inference.run.sio.save_analysis_h5"):
        written = save_analysis_h5_files(labels, out)
    assert written == [
        tmp_path / "out.clip_0.analysis.h5",
        tmp_path / "out.clip_1.analysis.h5",
    ]
    assert len(set(written)) == 2


def test_predict_forwards_output_format(tmp_path):
    """predict() passes output_format through to save_predictions."""
    pred = _mock_predictor()
    out = tmp_path / "out.slp"
    with (
        patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths",
            return_value=pred,
        ),
        patch("sleap_nn.inference.run.save_predictions") as mock_save,
    ):
        predict(
            "video.mp4",
            model_paths=["/m"],
            device="cpu",
            output_path=str(out),
            output_format=["slp", "analysis_h5"],
        )
    assert mock_save.call_args.kwargs["output_format"] == ["slp", "analysis_h5"]


# --- embed / restore_source_videos controls (#652) -------------------------


def test_resolve_embed_bool_passthrough():
    """A bool ``embed`` passes through unchanged (no labels inspection)."""
    assert _resolve_embed(True, None) is True
    assert _resolve_embed(False, None) is False


def test_resolve_embed_string_true_false_case_insensitive():
    """``"true"``/``"false"`` resolve regardless of case/whitespace."""
    assert _resolve_embed("true", None) is True
    assert _resolve_embed("TRUE", None) is True
    assert _resolve_embed("  True  ", None) is True
    assert _resolve_embed("false", None) is False
    assert _resolve_embed("FALSE", None) is False


def test_resolve_embed_invalid_string_raises():
    """An unrecognized ``embed`` string is a ValueError."""
    with pytest.raises(ValueError, match="Invalid embed"):
        _resolve_embed("maybe", None)


def test_resolve_embed_auto_true_when_video_has_source():
    """``"auto"`` -> True when a video carries ``source_video`` provenance."""
    video = MagicMock()
    video.source_video = MagicMock(name="source")
    labels = MagicMock()
    labels.videos = [video]
    assert _resolve_embed("auto", labels) is True


def test_resolve_embed_auto_false_for_plain_media_video():
    """``"auto"`` -> False for a plain (non-embedded) MediaVideo labels.

    A ``Video.from_filename`` (no ``.pkg.slp`` provenance) has ``source_video``
    None and no embedded backend, so ``auto`` does not embed.
    """
    video = sio.Video.from_filename(
        "tests/data/json_format_v1/centered_pair_low_quality.mp4",
        open_backend=False,
    )
    assert video.source_video is None
    labels = sio.Labels(videos=[video], skeletons=[], labeled_frames=[])
    assert _resolve_embed("auto", labels) is False


def test_video_has_embedded_images_source_video_signal():
    """``source_video`` provenance is the primary embedded-images signal."""
    video = MagicMock()
    video.source_video = MagicMock(name="source")
    assert _video_has_embedded_images(video) is True


def test_video_has_embedded_images_backend_fallback():
    """Falls back to ``backend.has_embedded_images`` when no source provenance."""
    video = MagicMock()
    video.source_video = None
    video.backend.has_embedded_images = True
    assert _video_has_embedded_images(video) is True


def test_video_has_embedded_images_backend_access_guarded():
    """A backend that raises on access never propagates; returns False."""

    class _Raises:
        source_video = None

        @property
        def backend(self):
            raise RuntimeError("missing media")

    assert _video_has_embedded_images(_Raises()) is False


def test_video_has_embedded_images_plain_video_false():
    """No source, backend without the flag -> False."""
    video = MagicMock()
    video.source_video = None
    video.backend = MagicMock(spec=[])  # no has_embedded_images attribute
    assert _video_has_embedded_images(video) is False


def test_save_predictions_forwards_embed_and_restore_to_labels_save():
    """save_predictions forwards resolved embed + restore_original_videos."""
    labels = MagicMock()
    labels.videos = []
    save_predictions(
        labels,
        "out.slp",
        output_format="slp",
        embed="true",
        restore_source_videos=False,
    )
    assert labels.save.call_args.kwargs["embed"] is True
    assert labels.save.call_args.kwargs["restore_original_videos"] is False


def test_save_predictions_default_embed_false_restore_false():
    """Defaults: embed=False, restore_source_videos=False (PRESERVE_SOURCE)."""
    labels = MagicMock()
    labels.videos = []
    save_predictions(labels, "out.slp", output_format="slp")
    assert labels.save.call_args.kwargs["embed"] is False
    assert labels.save.call_args.kwargs["restore_original_videos"] is False


def test_save_predictions_embed_true_writes_self_contained_slp(
    minimal_instance, tmp_path
):
    """A real round-trip: embed='true' writes a larger self-contained .slp."""
    labels = sio.load_slp(minimal_instance.as_posix())
    out_false = tmp_path / "preds_false.slp"
    out_true = tmp_path / "preds_true.slp"
    save_predictions(labels, out_false, output_format="slp", embed="false")
    save_predictions(labels, out_true, output_format="slp", embed="true")
    assert out_false.exists()
    assert out_true.exists()
    # The embedded output carries pixel data and is strictly larger; it also
    # round-trips to Labels whose video reports embedded images.
    assert out_true.stat().st_size > out_false.stat().st_size
    reloaded = sio.load_slp(out_true.as_posix())
    assert any(_video_has_embedded_images(v) for v in reloaded.videos)


def test_predict_forwards_embed_and_restore_to_save_predictions(tmp_path):
    """predict() threads embed/restore_source_videos into save_predictions."""
    pred = _mock_predictor()
    out = tmp_path / "out.slp"
    with (
        patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths",
            return_value=pred,
        ),
        patch("sleap_nn.inference.run.save_predictions") as mock_save,
    ):
        predict(
            "video.mp4",
            model_paths=["/m"],
            device="cpu",
            output_path=str(out),
            embed="auto",
            restore_source_videos=False,
        )
    assert mock_save.call_args.kwargs["embed"] == "auto"
    assert mock_save.call_args.kwargs["restore_source_videos"] is False


def test_predict_default_embed_restore_forwarded(tmp_path):
    """Without overrides, predict() forwards the byte-for-byte defaults."""
    pred = _mock_predictor()
    out = tmp_path / "out.slp"
    with (
        patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths",
            return_value=pred,
        ),
        patch("sleap_nn.inference.run.save_predictions") as mock_save,
    ):
        predict(
            "video.mp4",
            model_paths=["/m"],
            device="cpu",
            output_path=str(out),
        )
    assert mock_save.call_args.kwargs["embed"] == "false"
    assert mock_save.call_args.kwargs["restore_source_videos"] is False


def test_predict_on_pkg_slp_default_references_pkg_slp_not_source_video(
    minimal_instance, tmp_path
):
    """Real end-to-end regression: a ``.pkg.slp`` input keeps referencing itself.

    ``VideoProvider``/``LabelsProvider`` close the shared ``sio.Video`` to make
    a cheap deepcopy for the prefetch thread (see
    ``providers._reopen_after_thread_local_copy``); left closed, the video's
    ``backend`` is ``None`` at save time, sleap-io's embedded-image detection
    in ``write_videos`` silently misses it, and the output re-serializes stale
    backend metadata whose ``filename: "."`` self-reference convention only
    holds inside the *original* file -- producing an output that (on reload)
    references itself instead of the ``.pkg.slp``. Locks that this is fixed:
    the backend is reopened before saving, so the output backreferences the
    input ``.pkg.slp`` (default ``restore_source_videos=False``), and its
    embedded image still loads.
    """
    ckpt_root = Path(__file__).resolve().parents[1] / "assets" / "model_ckpts"
    out_path = tmp_path / "out.predictions.slp"

    result = predict(
        str(minimal_instance),
        model_paths=[str(ckpt_root / "minimal_instance_single_instance")],
        device="cpu",
        output_path=str(out_path),
    )
    assert result.videos[0].backend is not None

    reloaded = sio.load_slp(out_path.as_posix())
    assert Path(reloaded.videos[0].filename).name == "minimal_instance.pkg.slp"
    # The embedded image must still be readable from the reloaded reference.
    assert reloaded[0].image is not None


# ── `output_path` over the input's frame source is refused BEFORE inference ────


class _ComputeRan(AssertionError):
    """Raised by the patched model/SAM entry points: the work was not refused."""


@pytest.fixture
def no_compute(monkeypatch):
    """Make every compute entry of ``predict()`` fail loudly if it is reached."""

    def _boom(*args, **kwargs):
        raise _ComputeRan("inference ran before the output path was checked")

    from sleap_nn.inference import sam
    from sleap_nn.inference.predictor import Predictor

    monkeypatch.setattr(Predictor, "from_model_paths", _boom)
    monkeypatch.setattr(Predictor, "from_export_dir", _boom)
    monkeypatch.setattr(sam, "run_sam_segmentation", _boom)


@pytest.mark.parametrize("route", ["model", "sam"])
def test_predict_refuses_output_over_input_pkg_slp_before_inference(
    route, minimal_instance, minimal_instance_centroid_ckpt, tmp_path, no_compute
):
    """`save_predictions` refused this, but only after the whole pass had run."""
    import shutil

    pkg = tmp_path / "in.pkg.slp"
    shutil.copy(minimal_instance, pkg)
    kwargs = (
        {"model_paths": [str(minimal_instance_centroid_ckpt)]}
        if route == "model"
        else {"mask_backend": "sam"}
    )

    with pytest.raises(ValueError, match="Refusing to write"):
        predict(str(pkg), device="cpu", output_path=str(pkg), **kwargs)
    assert sio.load_slp(str(pkg))[0].image is not None


def test_predict_early_check_refuses_no_more_than_the_save_check(
    minimal_instance_centroid_ckpt, tmp_path, no_compute
):
    """Overwriting an input `.slp` whose frames live in an external video is not a
    frame-source overwrite (the save-time check allows it), so inference proceeds."""
    video = Path(__file__).resolve().parents[1] / "assets/datasets/small_robot.mp4"
    labels_path = tmp_path / "external.slp"
    sio.Labels(videos=[sio.Video.from_filename(str(video))]).save(str(labels_path))

    with pytest.raises(_ComputeRan):
        predict(
            str(labels_path),
            model_paths=[str(minimal_instance_centroid_ckpt)],
            device="cpu",
            output_path=str(labels_path),
        )


@pytest.mark.parametrize("streaming", [False, True])
def test_part_stage_gets_memory_format_and_upload_batches(streaming):
    """The part model is built with the body run's ``memory_format``.

    The two-pass part stage reads its frames again, so it also gets
    ``upload_batches``; the streamed one cuts its crops from the frames the body
    predictor already uploaded, so it does not need it.
    """
    import sleap_nn.inference.keypoint_crops as kc

    seen = {}

    def factory(paths, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after the part model's factory call")

    with (
        patch.object(kc, "session_floors", return_value={}),
        patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths",
            side_effect=factory,
        ),
    ):
        with pytest.raises(RuntimeError, match="stop after"):
            if streaming:
                kc.build_streaming_part_stage(
                    MagicMock(),
                    ["/part"],
                    {"center": ["a"]},
                    device="cpu",
                    memory_format="channels_last",
                )
            else:
                kc.run_part_stage(
                    MagicMock(),
                    ["/part"],
                    {"center": ["a"]},
                    device="cpu",
                    memory_format="channels_last",
                    upload_batches=True,
                )
    assert seen["memory_format"] == "channels_last"
    assert seen["upload_batches"] is (not streaming)
