"""Tests for ``sleap-nn predict`` -- the unified inference command (PR 10 #518).

Coverage:

1. The command is registered and ``--help`` renders.
2. Every non-new flag from ``sleap-nn track`` is accepted by ``predict``
   (parity with the legacy command's option surface).
3. The four PR-10 new flags are accepted: ``--paf-workers``, the legacy
   alias ``--cpu-workers``, ``--stream-to-file``, ``--write-interval``,
   and the alias ``--peak-conf-threshold``.
4. ``predict()`` from ``sleap_nn.inference.run`` is invoked with the
   correct kwargs.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from sleap_nn.cli import cli


def test_predict_command_help_renders():
    """``sleap-nn predict --help`` exits 0 and lists the canonical flags."""
    runner = CliRunner()
    result = runner.invoke(cli, ["predict", "--help"])
    assert result.exit_code == 0, result.output
    # A handful of representative flags must appear in --help.
    for flag in [
        "--data_path",
        "--model_paths",
        "--device",
        "--batch_size",
        "--paf-workers",
        "--stream-to-file",
        "--write-interval",
    ]:
        assert flag in result.output, f"missing {flag} in `predict --help`"


def test_predict_accepts_legacy_track_flag_surface():
    """Every flag wired into ``track`` is accepted by ``predict`` too.

    Mocks ``predict()`` and asserts the right kwargs propagate through.
    """
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--device",
                "cpu",
                "--batch_size",
                "8",
                "--max_instances",
                "2",
                "--peak_threshold",
                "0.3",
                "--filter_overlapping",
                "--filter_overlapping_method",
                "oks",
                "--tracking",
                "--candidates_method",
                "local_queues",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        kw = mock_predict.call_args[1]
        assert kw["batch_size"] == 8
        assert kw["max_instances"] == 2
        assert abs(kw["peak_threshold"] - 0.3) < 1e-9
        # Tracker config came through with the right knob.
        assert kw["tracker_config"].candidates_method == "local_queues"
        # Filter config came through.
        assert kw["filter_config"].overlapping is True
        assert kw["filter_config"].overlapping_method == "oks"


def test_predict_peak_conf_threshold_alias():
    """``--peak-conf-threshold`` is an alias for ``--peak_threshold``."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--peak-conf-threshold",
                "0.42",
            ],
        )
        assert result.exit_code == 0, result.output
        assert abs(mock_predict.call_args[1]["peak_threshold"] - 0.42) < 1e-9


def test_predict_simple_case_uses_predict(tmp_path):
    """``sleap-nn predict`` without tracking/special flags routes to ``predict()``.

    PR 27 wires the simple case to ``sleap_nn.inference.run.predict(...)``
    instead of the legacy ``run_inference``. This test mocks ``predict()``
    and verifies that path is taken end-to-end.
    """
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with (
        patch(
            "sleap_nn.inference.run.predict",
            return_value=MagicMock(),
        ) as mock_predict,
        patch("sleap_nn.legacy_predict.run_inference") as mock_run_inference,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called, "predict() was not called for simple predict case"
    # Source is the first positional arg (a VideoProvider for .mp4 files
    # because the CLI default video_input_format="channels_last" is truthy).
    source = mock_predict.call_args[0][0]
    assert hasattr(source, "video") or isinstance(source, str)
    assert mock_predict.call_args[1]["output_path"] == str(out)
    # The legacy run_inference should NOT have been called for this case.
    assert not mock_run_inference.called


def test_predict_with_tracking_uses_predict(tmp_path):
    """``--tracking`` now routes through ``predict()`` (PR 27).

    The predict call receives a ``tracker_config`` and the legacy
    ``run_inference`` is NOT called.
    """
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with (
        patch(
            "sleap_nn.inference.run.predict",
            return_value=MagicMock(),
        ) as mock_predict,
        patch("sleap_nn.legacy_predict.run_inference") as mock_run,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--tracking",
                "--tracking_window_size",
                "7",
                "--candidates_method",
                "local_queues",
                "--max_tracks",
                "3",
                "--output_path",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        assert not mock_run.called
        cfg = mock_predict.call_args[1]["tracker_config"]
        assert cfg.window_size == 7
        assert cfg.candidates_method == "local_queues"
        assert cfg.max_tracks == 3


def test_predict_with_tracking_plus_filter_uses_predict(tmp_path):
    """``--tracking`` + ``--filter_*`` now route through ``predict()`` (PR 27).

    The call should receive both a ``tracker_config`` and a
    ``filter_config`` reflecting the CLI flags.
    """
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with (
        patch(
            "sleap_nn.inference.run.predict",
            return_value=MagicMock(),
        ) as mock_predict,
        patch("sleap_nn.legacy_predict.run_inference") as mock_run,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--tracking",
                "--filter_overlapping",
                "--filter_overlapping_method",
                "oks",
                "--filter_overlapping_threshold",
                "0.5",
                "--output_path",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        assert not mock_run.called
        kw = mock_predict.call_args[1]
        assert kw["tracker_config"] is not None
        assert kw["filter_config"] is not None
        fc = kw["filter_config"]
        assert fc.overlapping is True
        assert fc.overlapping_method == "oks"
        assert abs(fc.overlapping_threshold - 0.5) < 1e-9


def test_predict_with_filter_flags_builds_filter_config(tmp_path):
    """``--filter_min_visible_nodes`` etc. build a ``FilterConfig`` for the new flow."""
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--filter_min_visible_nodes",
                "3",
                "--filter_min_mean_node_score",
                "0.4",
                "--filter_min_instance_score",
                "0.6",
                "--output_path",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        fc = mock_predict.call_args[1]["filter_config"]
        assert fc.min_visible_nodes == 3
        assert abs(fc.min_mean_node_score - 0.4) < 1e-9
        assert abs(fc.min_instance_score - 0.6) < 1e-9


def test_predict_no_empty_frames_passes_clean_flag(tmp_path):
    """``--no_empty_frames`` propagates as ``clean_empty_frames=True`` to predict()."""
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--no_empty_frames",
                "--output_path",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        kw = mock_predict.call_args[1]
        assert kw["clean_empty_frames"] is True


def test_predict_only_suggested_frames_routes_to_predict(tmp_path):
    """``--only_suggested_frames`` goes through ``predict()`` + LabelsProvider."""
    out = tmp_path / "out.slp"
    runner = CliRunner()

    with (
        patch(
            "sleap_nn.inference.run.predict",
            return_value=MagicMock(),
        ) as mock_predict,
        patch("sleap_nn.inference.providers.LabelsProvider") as mock_provider,
        patch("sleap_nn.legacy_predict.run_inference") as mock_run,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.slp",
                "--model_paths",
                "/fake/model",
                "--only_suggested_frames",
                "--output_path",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        assert not mock_run.called
        # The source (first positional arg) should be the LabelsProvider instance.
        source = mock_predict.call_args[0][0]
        assert source == mock_provider.return_value
        provider_kwargs = mock_provider.call_args[1]
        assert provider_kwargs["only_suggested_frames"] is True
        # Frames are read one video after the other, not a reader per video (#965).
        assert provider_kwargs["group_by_shape"] is True


def test_predict_gui_emits_json_progress(tmp_path):
    """``--gui`` wires a JSON-progress callback through to ``predict()``."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--gui",
            ],
        )
        assert result.exit_code == 0, result.output
        cb = mock_predict.call_args[1]["progress_callback"]
        assert cb is not None
        # The callback should emit a JSON line on stdout (final 100%).
        import contextlib
        import io
        import json

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cb(10, 10)
        emitted = buf.getvalue().strip()
        parsed = json.loads(emitted)
        assert parsed["n_processed"] == 10
        assert parsed["n_total"] == 10


def test_predict_gui_redirects_logs_to_stderr(tmp_path):
    """``--gui`` redirects sleap_nn's log sink to stderr so plain-text log
    lines can't interleave with the JSON progress channel on stdout (#714
    follow-up: Bug 3)."""
    import contextlib
    import io

    from loguru import logger

    import sleap_nn

    marker = "marker-for-gui-stderr-redirect-test"
    runner = CliRunner()
    try:
        with patch("sleap_nn.inference.run.predict", return_value=MagicMock()):
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "--data_path",
                    "/fake/path.mp4",
                    "--model_paths",
                    "/fake/model",
                    "--gui",
                ],
            )
        assert result.exit_code == 0, result.output

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            logger.info(marker)
        assert marker not in out_buf.getvalue()
        assert marker in err_buf.getvalue()
    finally:
        # Loguru's sink is process-global state; restore the default stdout
        # sink so later tests in this session aren't affected.
        logger.remove()
        sleap_nn._add_default_sink("stdout")


def test_predict_without_gui_keeps_logs_on_stdout(tmp_path):
    """Without ``--gui``, the log sink stays on stdout (default, unaffected
    by the Bug 3 fix -- a human running the CLI directly expects to see logs
    on the terminal)."""
    import contextlib
    import io

    from loguru import logger

    import sleap_nn

    marker = "marker-for-no-gui-stdout-test"
    runner = CliRunner()
    try:
        with patch("sleap_nn.inference.run.predict", return_value=MagicMock()):
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "--data_path",
                    "/fake/path.mp4",
                    "--model_paths",
                    "/fake/model",
                ],
            )
        assert result.exit_code == 0, result.output

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            logger.info(marker)
        assert marker in out_buf.getvalue()
        assert marker not in err_buf.getvalue()
    finally:
        logger.remove()
        sleap_nn._add_default_sink("stdout")


def test_predict_without_gui_attaches_rich_progress_callback(tmp_path):
    """No ``--gui`` => ``predict()`` gets a (non-JSON) Rich progress callback (#583)."""
    import io
    import json
    from contextlib import redirect_stdout

    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
            ],
        )
        assert result.exit_code == 0, result.output
        cb = mock_predict.call_args[1].get("progress_callback")
        assert cb is not None and callable(cb)
        # It is the Rich callback, NOT the --gui JSON emitter: driving it must
        # not print a JSON line to stdout.
        buf = io.StringIO()
        with redirect_stdout(buf):
            cb(1, 4)
        out = buf.getvalue().strip()
        if out:
            with __import__("pytest").raises(json.JSONDecodeError):
                json.loads(out)


def test_predict_backbone_and_head_ckpt_paths_thread_to_predict(tmp_path):
    """``--backbone_ckpt_path`` / ``--head_ckpt_path`` reach ``predict()``."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--backbone_ckpt_path",
                "/fake/backbone.ckpt",
                "--head_ckpt_path",
                "/fake/head.ckpt",
            ],
        )
        assert result.exit_code == 0, result.output
        kw = mock_predict.call_args[1]
        assert kw["backbone_ckpt_path"] == "/fake/backbone.ckpt"
        assert kw["head_ckpt_path"] == "/fake/head.ckpt"


def test_predict_retrack_only_dispatches_to_predictor_retrack(tmp_path):
    """``--tracking`` + no ``model_paths`` + .slp data -> ``Predictor.retrack``."""
    runner = CliRunner()
    fake_labels = MagicMock()
    fake_labels.videos = []
    fake_labels.skeletons = []
    fake_labels.labeled_frames = []
    tracked = MagicMock()
    with (
        patch("sleap_io.load_slp", return_value=fake_labels),
        patch(
            "sleap_nn.inference.predictor.Predictor.retrack", return_value=tracked
        ) as mock_retrack,
        patch("sleap_nn.legacy_predict.run_inference") as mock_legacy,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.slp",
                "--tracking",
                "--tracking_window_size",
                "9",
                "--output_path",
                str(tmp_path / "out.slp"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_retrack.called
        assert not mock_legacy.called
        # Tracker config carried the right knob.
        cfg = mock_retrack.call_args[0][1]
        assert cfg.window_size == 9
        # The result was saved.
        tracked.save.assert_called_once()


def test_predict_retrack_only_gui_uses_run_guarded(tmp_path):
    """Retrack-only ``--gui`` mode also routes through ``_run_guarded`` (the
    ``_gui=True`` branch skips the Rich-progress ``.stop()`` call, which only
    applies to the non-gui path)."""
    runner = CliRunner()
    fake_labels = MagicMock()
    fake_labels.videos = []
    fake_labels.skeletons = []
    fake_labels.labeled_frames = []
    tracked = MagicMock()
    with (
        patch("sleap_io.load_slp", return_value=fake_labels),
        patch(
            "sleap_nn.inference.predictor.Predictor.retrack", return_value=tracked
        ) as mock_retrack,
        patch("sleap_nn.legacy_predict.run_inference") as mock_legacy,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.slp",
                "--tracking",
                "--gui",
                "--output_path",
                str(tmp_path / "out.slp"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_retrack.called
        assert not mock_legacy.called
        tracked.save.assert_called_once()


def test_predict_retrack_only_forwards_embed_and_restore(tmp_path):
    """Retrack-only save forwards ``--embed`` / ``--restore_source_videos`` (#652)."""
    runner = CliRunner()
    fake_labels = MagicMock()
    fake_labels.videos = []
    fake_labels.skeletons = []
    fake_labels.labeled_frames = []
    tracked = MagicMock()
    with (
        patch("sleap_io.load_slp", return_value=fake_labels),
        patch("sleap_nn.inference.predictor.Predictor.retrack", return_value=tracked),
        patch("sleap_nn.legacy_predict.run_inference") as mock_legacy,
        patch("sleap_nn.inference.run.save_predictions") as mock_save,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.slp",
                "--tracking",
                "--output_path",
                str(tmp_path / "out.slp"),
                "--embed",
                "true",
                "--no-restore_source_videos",
            ],
        )
        assert result.exit_code == 0, result.output
        assert not mock_legacy.called
        assert mock_save.called
        call_kwargs = mock_save.call_args[1]
        assert call_kwargs["embed"] == "true"
        assert call_kwargs["restore_source_videos"] is False


def test_predict_paf_workers_zero_no_warning(tmp_path):
    """``--paf-workers 0`` is the default, must not emit a warning."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "paf-workers > 0" not in result.output


# ─────────────────────────────────────────────────────────────────────────
# #582 — candidates_method defaulting (predict auto-switch + track regression)
# ─────────────────────────────────────────────────────────────────────────


def test_predict_max_tracks_auto_switches_to_local_queues():
    """`predict --max_tracks N` with no explicit method defaults to local_queues.

    Drives the real CLI wiring (#582): the predict option default is None so
    _build_tracker_config can switch fixed_window -> local_queues for max_tracks.
    """
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict", return_value=MagicMock()
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--tracking",
                "--max_tracks",
                "3",
            ],
        )
        assert result.exit_code == 0, result.output
        cfg = mock_predict.call_args[1]["tracker_config"]
        assert cfg.candidates_method == "local_queues"
        assert cfg.max_tracks == 3


def test_predict_explicit_fixed_window_with_max_tracks_switches_to_local_queues():
    """`--max_tracks` overrides an explicit `--candidates_method fixed_window`.

    sleap#2720: fixed_window silently ignores max_tracks, so requesting a track
    cap always wins and switches the method to local_queues (the only maker that
    honors the cap). This supersedes the earlier #582 escape-hatch behavior.
    """
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict", return_value=MagicMock()
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--tracking",
                "--candidates_method",
                "fixed_window",
                "--max_tracks",
                "3",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.call_args[1]["tracker_config"].candidates_method == (
            "local_queues"
        )


def test_track_command_candidates_method_defaults_fixed_window():
    """Legacy `track --tracking` keeps the fixed_window default (no None crash).

    Regression guard for #582: the new flow's option was changed to default
    None, which must NOT leak into the legacy `track` command (its option must
    stay 'fixed_window', else run_inference -> Tracker.from_config(None) crashes).
    """
    runner = CliRunner()
    with patch(
        "sleap_nn.legacy_predict.run_inference", return_value=MagicMock()
    ) as mock_run:
        result = runner.invoke(
            cli,
            [
                "track",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--tracking",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_run.call_args[1]["candidates_method"] == "fixed_window"


# ─────────────────────────────────────────────────────────────────────────
# #583 — CLI feature preservation
# ─────────────────────────────────────────────────────────────────────────


def test_track_gui_forwards_to_run_inference():
    """`track --gui` forwards gui=True to run_inference (no longer popped). #583."""
    runner = CliRunner()
    with patch(
        "sleap_nn.legacy_predict.run_inference", return_value=MagicMock()
    ) as mock_run:
        result = runner.invoke(
            cli,
            [
                "track",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--gui",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_run.call_args[1]["gui"] is True


def test_track_no_gui_defaults_false():
    """Without --gui, track forwards gui=False."""
    runner = CliRunner()
    with patch(
        "sleap_nn.legacy_predict.run_inference", return_value=MagicMock()
    ) as mock_run:
        result = runner.invoke(
            cli,
            ["track", "--data_path", "/fake/x.mp4", "--model_paths", "/fake/m"],
        )
        assert result.exit_code == 0, result.output
        assert mock_run.call_args[1]["gui"] is False


def test_track_gui_redirects_logs_to_stderr():
    """``track --gui`` also redirects logs to stderr (Bug 3 fix covers the
    legacy pipeline's ``--gui`` mode too, not just ``predict``)."""
    import contextlib
    import io

    from loguru import logger

    import sleap_nn

    marker = "marker-for-track-gui-stderr-redirect-test"
    runner = CliRunner()
    try:
        with patch("sleap_nn.legacy_predict.run_inference", return_value=MagicMock()):
            result = runner.invoke(
                cli,
                [
                    "track",
                    "--data_path",
                    "/fake/path.mp4",
                    "--model_paths",
                    "/fake/model",
                    "--gui",
                ],
            )
        assert result.exit_code == 0, result.output

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            logger.info(marker)
        assert marker not in out_buf.getvalue()
        assert marker in err_buf.getvalue()
    finally:
        logger.remove()
        sleap_nn._add_default_sink("stdout")


# ─────────────────────────────────────────────────────────────────────────
# Bug 2 -- structured error channel for --gui mode runtime failures
# ─────────────────────────────────────────────────────────────────────────


def test_run_guarded_gui_emits_error_and_reraises(capsys):
    """``_run_guarded(..., gui=True)`` prints a JSON error line matching the
    progress schema's style, then re-raises the original exception unchanged."""
    import json

    from sleap_nn.cli import _run_guarded

    def boom():
        raise ValueError("oops")

    with pytest.raises(ValueError, match="oops"):
        _run_guarded(boom, gui=True)

    parsed = json.loads(capsys.readouterr().out.strip())
    assert parsed == {"error": True, "type": "ValueError", "message": "oops"}


def test_run_guarded_non_gui_reraises_without_emitting(capsys):
    """``_run_guarded(..., gui=False)`` re-raises but prints nothing -- the
    default (non-``--gui``) raw-traceback behavior is unchanged."""
    from sleap_nn.cli import _run_guarded

    def boom():
        raise ValueError("oops")

    with pytest.raises(ValueError, match="oops"):
        _run_guarded(boom, gui=False)

    assert capsys.readouterr().out == ""


def test_run_guarded_success_passes_through():
    """``_run_guarded`` returns ``fn()``'s result unchanged on success,
    regardless of ``gui``."""
    from sleap_nn.cli import _run_guarded

    assert _run_guarded(lambda: 42, gui=True) == 42
    assert _run_guarded(lambda: 42, gui=False) == 42


def test_predict_gui_emits_json_error_on_failure():
    """End-to-end: ``predict --gui`` wires ``_run_guarded`` so a runtime
    failure in ``predict()`` emits a JSON error line on stdout before the
    CLI exits non-zero (Bug 2)."""
    import json

    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        side_effect=RuntimeError("boom"),
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--gui",
            ],
        )
    assert result.exit_code != 0
    error_lines = [
        json.loads(line)
        for line in result.output.splitlines()
        if line.strip().startswith("{")
    ]
    matches = [line for line in error_lines if line.get("error") is True]
    assert len(matches) == 1
    assert matches[0]["type"] == "RuntimeError"
    assert matches[0]["message"] == "boom"


def test_predict_without_gui_does_not_emit_json_error_on_failure():
    """Without ``--gui``, a runtime failure still raises (non-zero exit) but
    prints no JSON error line -- the machine-readable channel is ``--gui``-only."""
    import json

    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        side_effect=RuntimeError("boom"),
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
            ],
        )
    assert result.exit_code != 0
    error_lines = []
    for line in result.output.splitlines():
        if line.strip().startswith("{"):
            try:
                error_lines.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    assert not any(line.get("error") for line in error_lines)


def test_predict_paf_knobs_thread_to_predict():
    """The 5 bottom-up PAF knobs reach run.predict (no longer silent no-ops). #583."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict", return_value=MagicMock()
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--max_edge_length_ratio",
                "0.3",
                "--dist_penalty_weight",
                "2.0",
                "--n_points",
                "7",
                "--min_instance_peaks",
                "2",
                "--min_line_scores",
                "0.4",
            ],
        )
        assert result.exit_code == 0, result.output
        kw = mock_predict.call_args[1]
        assert abs(kw["max_edge_length_ratio"] - 0.3) < 1e-9
        assert abs(kw["dist_penalty_weight"] - 2.0) < 1e-9
        assert kw["n_points"] == 7
        assert kw["min_instance_peaks"] == 2
        assert abs(kw["min_line_scores"] - 0.4) < 1e-9


def test_predict_queue_maxsize_accepted_but_not_forwarded():
    """`--queue_maxsize` is accepted (compat) but never forwarded to predict. #583."""
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict", return_value=MagicMock()
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--queue_maxsize",
                "64",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "queue_maxsize" not in mock_predict.call_args[1]


def test_predict_queue_maxsize_hidden_in_help():
    """The no-op --queue_maxsize is hidden from `predict --help`. #583."""
    runner = CliRunner()
    result = runner.invoke(cli, ["predict", "--help"])
    assert result.exit_code == 0
    assert "--queue_maxsize" not in result.output


def test_predict_video_index_scopes_and_names_output():
    """`predict --video_index 1` scopes to that video + suffixes the output. #583."""
    import sleap_io as sio

    from sleap_nn.inference.providers import VideoSelection

    skel = sio.Skeleton(nodes=["a", "b"])
    v0 = sio.Video(filename="a.mp4")
    v1 = sio.Video(filename="b.mp4")
    fake = sio.Labels(videos=[v0, v1], skeletons=[skel], labeled_frames=[])

    runner = CliRunner()
    with (
        patch("sleap_io.load_slp", return_value=fake),
        patch("sleap_nn.inference.run.predict", return_value=MagicMock()) as mock_pred,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/x.slp",
                "--model_paths",
                "/fake/model",
                "--video_index",
                "1",
            ],
        )
        assert result.exit_code == 0, result.output
        source = mock_pred.call_args[0][0]
        # A file-backed video is predicted on its own frames (#762).
        assert isinstance(source, VideoSelection)
        assert source.video_index == 1 and source.video is v1
        # Output filename is suffixed with the scoped video's name (legacy parity).
        assert mock_pred.call_args[1]["output_path"].endswith("b.predictions.slp")


def test_predict_video_index_out_of_range_errors():
    """An out-of-range --video_index is a clear UsageError. #583."""
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["a", "b"])
    fake = sio.Labels(
        videos=[sio.Video(filename="a.mp4")], skeletons=[skel], labeled_frames=[]
    )
    runner = CliRunner()
    with (
        patch("sleap_io.load_slp", return_value=fake),
        patch("sleap_nn.inference.run.predict", return_value=MagicMock()),
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/x.slp",
                "--model_paths",
                "/fake/model",
                "--video_index",
                "5",
            ],
        )
        assert result.exit_code != 0
        assert "out of range" in result.output


def test_predict_retrack_only_sets_tracking_provenance(tmp_path):
    """Retrack-only writes tracking-only provenance to the saved .slp. #583."""
    import numpy as np
    import sleap_io as sio

    skel = sio.Skeleton(nodes=["head", "tail"])
    video = sio.Video(filename="d.mp4")
    pts = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    lfs = [
        sio.LabeledFrame(
            video=video,
            frame_idx=i,
            instances=[
                sio.PredictedInstance.from_numpy(
                    points_data=pts, skeleton=skel, score=0.9
                )
            ],
        )
        for i in range(3)
    ]
    fake = sio.Labels(
        videos=[video],
        skeletons=[skel],
        labeled_frames=lfs,
        provenance={"filename": "/path/preds.slp"},
    )
    out_path = tmp_path / "retracked.slp"
    runner = CliRunner()
    with patch("sleap_io.load_slp", return_value=fake):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/preds.slp",
                "--tracking",
                "--tracking_window_size",
                "9",
                "--output_path",
                str(out_path),
            ],
        )
        assert result.exit_code == 0, result.output
    reloaded = sio.load_slp(str(out_path))
    assert reloaded.provenance.get("pipeline_type") == "tracking_only"
    assert "sleap_nn_version" in reloaded.provenance
    assert "tracking_start_timestamp" in reloaded.provenance
    assert reloaded.provenance.get("tracking_config", {}).get("window_size") == 9


def test_predict_forwards_output_format(tmp_path):
    """Repeated ``--output_format`` propagates to ``predict()`` as a tuple."""
    out = tmp_path / "out.slp"
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
                "--output_format",
                "slp",
                "--output_format",
                "analysis_h5",
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called
    assert mock_predict.call_args[1]["output_format"] == ("slp", "analysis_h5")


def test_predict_stream_to_file_rejects_non_slp_format(tmp_path):
    """``--stream-to-file`` with a non-slp ``--output_format`` is a UsageError."""
    out = tmp_path / "out.slp"
    runner = CliRunner()
    # standalone_mode=False re-raises the UsageError instead of letting
    # rich-click render it to the terminal -- asserting on the exception object
    # avoids width-dependent line-wrapping of the message across CI runners.
    result = runner.invoke(
        cli,
        [
            "predict",
            "--data_path",
            "/fake/path.mp4",
            "--model_paths",
            "/fake/model",
            "--stream-to-file",
            str(out),
            "--output_format",
            "analysis_h5",
        ],
        standalone_mode=False,
    )
    assert isinstance(result.exception, click.UsageError)
    assert "only supports --output_format slp" in result.exception.message


def test_predict_stream_to_file_gui_uses_run_guarded(tmp_path, centered_instance_video):
    """``--stream-to-file --gui`` routes ``predict_to_file`` through
    ``_run_guarded`` (Bug 2 covers this dispatch path too, not just the
    in-memory and retrack-only ones)."""
    out = tmp_path / "out.slp"
    runner = CliRunner()
    mock_predictor = MagicMock()
    with patch(
        "sleap_nn.inference.predictor.Predictor.from_model_paths",
        return_value=mock_predictor,
    ):
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                # A real video: this path builds a VideoProvider, which now
                # refuses a video it cannot read.
                str(centered_instance_video),
                "--model_paths",
                "/fake/model",
                "--stream-to-file",
                str(out),
                "--gui",
            ],
        )
        assert result.exit_code == 0, result.output
        assert mock_predictor.predict_to_file.called
        assert mock_predictor.predict_to_file.call_args[1]["path"] == str(out)


def test_predict_forwards_embed_and_restore(tmp_path):
    """``--embed`` / ``--no-restore_source_videos`` propagate to ``predict()`` (#652)."""
    out = tmp_path / "out.slp"
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
                "--embed",
                "true",
                "--no-restore_source_videos",
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called
    call_kwargs = mock_predict.call_args[1]
    assert call_kwargs["embed"] == "true"
    assert call_kwargs["restore_source_videos"] is False


def test_predict_embed_restore_defaults(tmp_path):
    """Without the new flags, predict() gets the byte-for-byte defaults."""
    out = tmp_path / "out.slp"
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called
    call_kwargs = mock_predict.call_args[1]
    assert call_kwargs["embed"] == "false"
    assert call_kwargs["restore_source_videos"] is False


def test_predict_embed_restore_explicit_nondefault_accepted(tmp_path):
    """Explicitly requesting the non-default ``--restore_source_videos`` works.

    Unlike the bare-default test above (which would still pass if the options
    were deleted, because the kwargs fall back to the same defaults), this
    passes ``--embed false`` / ``--restore_source_videos`` explicitly, so it
    fails if the options are removed entirely (Click would reject them).
    """
    out = tmp_path / "out.slp"
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
                "--embed",
                "false",
                "--restore_source_videos",
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called
    call_kwargs = mock_predict.call_args[1]
    assert call_kwargs["embed"] == "false"
    assert call_kwargs["restore_source_videos"] is True


def test_predict_forwards_embed_auto(tmp_path):
    """``--embed auto`` reaches predict() verbatim for input-driven resolution (#652).

    ``auto`` is resolved to a concrete bool deep in the save path (against the
    loaded labels), so the CLI must forward the literal ``"auto"`` string rather
    than pre-resolving it. This guards that headline value end-to-end at the CLI
    layer (the other CLI tests only cover ``true``/``false``).
    """
    out = tmp_path / "out.slp"
    runner = CliRunner()
    with patch(
        "sleap_nn.inference.run.predict",
        return_value=MagicMock(),
    ) as mock_predict:
        result = runner.invoke(
            cli,
            [
                "predict",
                "--data_path",
                "/fake/path.mp4",
                "--model_paths",
                "/fake/model",
                "--output_path",
                str(out),
                "--embed",
                "auto",
            ],
        )
    assert result.exit_code == 0, result.output
    assert mock_predict.called
    assert mock_predict.call_args[1]["embed"] == "auto"


# ── `-o` naming the input .pkg.slp is refused BEFORE any inference ──────────────


def _flat_output(result) -> str:
    """ANSI-stripped, whitespace-collapsed CLI output (rich-click wraps by width)."""
    import re

    text = result.output + (str(result.exception) if result.exception else "")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).replace("│", " ")
    return " ".join(text.split())


@pytest.fixture
def input_pkg(minimal_instance, tmp_path):
    """A private copy of the embedded ``.pkg.slp`` (its frames live in the file)."""
    import shutil

    pkg = tmp_path / "in.pkg.slp"
    shutil.copy(minimal_instance, pkg)
    return pkg


def _fail_if_called(*args, **kwargs):
    raise AssertionError("the compute ran before the output path was checked")


@pytest.mark.parametrize("route", ["inference", "retrack", "stream", "fused"])
def test_predict_output_over_the_input_pkg_slp_is_refused_before_compute(
    route,
    input_pkg,
    minimal_instance_centroid_ckpt,
    minimal_embedding_model_dir,
    monkeypatch,
):
    """Since #750 `-o` was refused only in `save_predictions` (after the whole
    inference or tracking pass had run and been thrown away), and on the fused
    detect -> embed route only after the detection stack; `--stream-to-file` over
    the input was not refused at all (the frames were destroyed)."""
    import sleap_io as sio

    from sleap_nn.inference.predictor import Predictor

    monkeypatch.setattr(Predictor, "from_model_paths", _fail_if_called)
    monkeypatch.setattr(Predictor, "retrack", _fail_if_called)
    centroid = str(minimal_instance_centroid_ckpt)
    out = ["-o", str(input_pkg)]
    args = ["predict", "-i", str(input_pkg), "--device", "cpu"]
    args += {
        "inference": ["-m", centroid, *out],
        "retrack": ["-t", *out],
        "stream": ["-m", centroid, "--stream-to-file", str(input_pkg)],
        "fused": ["-m", centroid, "-m", str(minimal_embedding_model_dir), "-t", *out],
    }[route]

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 2, _flat_output(result)
    assert "Refusing to write" in _flat_output(result)
    assert sio.load_slp(str(input_pkg))[0].image is not None


def test_predict_default_output_matches_sleap_track(
    minimal_instance, minimal_instance_single_instance_ckpt, tmp_path
):
    """Without -o, predict writes `<data_path stem>.predictions.slp` next to the
    input, the name `sleap-track` gives (`labels.pkg.slp` -> `labels.pkg.predictions.slp`).
    """
    import shutil

    src = tmp_path / "labels.pkg.slp"
    shutil.copy(minimal_instance, src)
    result = CliRunner().invoke(
        cli,
        [
            "predict",
            "-i",
            str(src),
            "-m",
            str(minimal_instance_single_instance_ckpt),
            "-d",
            "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "labels.pkg.predictions.slp",
        "labels.pkg.slp",
    ]


# ── `--precision` reaches every model of a top-down pair (real checkpoints) ─────


@pytest.mark.parametrize(
    "precision,dtype_name,n_warnings",
    [(None, None, 0), ("bf16", "bfloat16", 1), ("fp16", "float16", 1)],
    ids=["default", "bf16", "fp16"],
)
def test_predict_precision_sets_autocast_on_both_top_down_models(
    precision,
    dtype_name,
    n_warnings,
    minimal_instance,
    minimal_instance_centroid_ckpt,
    minimal_instance_centered_instance_ckpt,
    tmp_path,
    monkeypatch,
):
    """`--precision` sets the autocast dtype of both models; without it, neither.

    On a device that is not CUDA the run is fp32 all the same, and a warning says
    so once (not once per model).
    """
    import torch
    from loguru import logger

    from sleap_nn.inference.predictor import Predictor, _torch_backends

    built = []
    real_factory = Predictor.from_model_paths

    def recording_factory(*args, **kwargs):
        built.append(real_factory(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(Predictor, "from_model_paths", recording_factory)
    out = tmp_path / "out.slp"
    args = [
        "predict",
        "-i",
        str(minimal_instance),
        "-m",
        str(minimal_instance_centroid_ckpt),
        "-m",
        str(minimal_instance_centered_instance_ckpt),
        "-d",
        "cpu",
        "-o",
        str(out),
    ]
    if precision is not None:
        args += ["--precision", precision]
    warnings_logged = []
    sink = logger.add(warnings_logged.append, format="{message}", level="WARNING")
    try:
        result = CliRunner().invoke(cli, args)
    finally:
        logger.remove(sink)
    assert result.exit_code == 0, result.output
    assert out.exists()

    (predictor,) = built
    expected = getattr(torch, dtype_name) if dtype_name else None
    backends = _torch_backends(predictor.layer)
    assert len(backends) == 2
    assert [b.autocast_dtype for b in backends] == [expected, expected]
    off_cuda = [m for m in warnings_logged if "has no effect on device=cpu" in m]
    assert len(off_cuda) == n_warnings
    if precision is not None:
        assert f"precision='{precision}'" in off_cuda[0]
