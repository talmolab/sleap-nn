"""Tests for the unified CLI functionality."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from omegaconf import OmegaConf
import os
import subprocess
import sys
from tests.utils.cli import cpu_only_env, sleap_nn_cli
from click.testing import CliRunner
from sleap_nn.legacy_predict import run_inference
from sleap_nn.cli import (
    cli,
    print_version,
    parse_path_map,
    show_training_help,
    _CommaFloatTuple,
)
from sleap_nn import __version__
import sleap_io as sio
import torch
import re


def _norm_cli_output(s: str) -> str:
    """Normalize rich-click output for substring checks.

    rich-click renders error messages inside a word-wrapped, bordered panel, so a
    multi-word phrase gets split across lines (with box-drawing chars + padding)
    at narrow terminal widths (e.g. CI's 80 cols). Strip ANSI + box-drawing
    characters and collapse whitespace so a phrase match is wrap-width-independent.
    """
    s = re.sub(r"\x1b\[[0-9;]*m", "", s)  # ANSI color codes
    s = re.sub(r"[│┃▏▕─━┌┐└┘╭╮╰╯┄┅|]", " ", s)  # panel box-drawing chars
    return re.sub(r"\s+", " ", s)


# =============================================================================
# CliRunner-based tests (in-process, tracked by coverage)
# =============================================================================


class TestCliVersion:
    """Tests for --version flag using CliRunner."""

    def test_version_long_flag(self):
        """Test --version flag displays version and exits."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert f"sleap-nn {__version__}" in result.output

    def test_version_short_flag(self):
        """Test -v short flag for version."""
        runner = CliRunner()
        result = runner.invoke(cli, ["-v"])
        assert result.exit_code == 0
        assert f"sleap-nn {__version__}" in result.output


class TestCliHelp:
    """Tests for CLI help output using CliRunner."""

    def test_main_help(self):
        """Test main CLI --help output."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "SLEAP-NN" in result.output
        assert "train" in result.output
        assert "track" in result.output
        assert "eval" in result.output
        assert "system" in result.output

    def test_train_help(self):
        """Test train command --help shows custom help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["train", "--help"])
        assert result.exit_code == 0
        assert "sleap-nn train" in result.output
        assert "Usage" in result.output  # Rich-click renders ## Usage as header
        assert "sleap.ai" in result.output

    def test_train_no_config_shows_help(self):
        """Test train without --config-name shows help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["train", "--config-dir", "."])
        assert result.exit_code == 0
        assert "sleap-nn train" in result.output
        assert "Usage" in result.output  # Rich-click renders ## Usage as header


class TestSystemCommand:
    """Tests for system command using CliRunner."""

    def test_system_command_runs(self):
        """Test system command executes and produces output."""
        runner = CliRunner()
        result = runner.invoke(cli, ["system"])
        assert result.exit_code == 0
        # Should contain system info sections
        assert "Python" in result.output or "sleap-nn" in result.output

    def test_system_command_shows_pytorch(self):
        """Test system command shows PyTorch info."""
        runner = CliRunner()
        result = runner.invoke(cli, ["system"])
        assert result.exit_code == 0
        assert "torch" in result.output.lower() or "pytorch" in result.output.lower()


class TestParsePathMap:
    """Tests for parse_path_map callback function."""

    def test_parse_path_map_empty(self):
        """Test parse_path_map with empty value returns None."""
        result = parse_path_map(None, None, None)
        assert result is None

        result = parse_path_map(None, None, ())
        assert result is None

        result = parse_path_map(None, None, [])
        assert result is None

    def test_parse_path_map_single_pair(self):
        """Test parse_path_map with single path pair."""
        result = parse_path_map(None, None, [("/old/path.mp4", "/new/path.mp4")])
        assert result == {"/old/path.mp4": "/new/path.mp4"}

    def test_parse_path_map_multiple_pairs(self):
        """Test parse_path_map with multiple path pairs."""
        pairs = [("/old1.mp4", "/new1.mp4"), ("/old2.mp4", "/new2.mp4")]
        result = parse_path_map(None, None, pairs)
        assert len(result) == 2
        assert result["/old1.mp4"] == "/new1.mp4"
        assert result["/old2.mp4"] == "/new2.mp4"

    def test_parse_path_map_normalizes_paths(self):
        """Test parse_path_map converts paths to posix format."""
        import sys

        # Test with a forward-slash path (works on all platforms)
        result = parse_path_map(None, None, [("/old", "/new/path")])
        assert result["/old"] == "/new/path"

        # On Windows, backslashes should be converted to forward slashes
        # On other platforms, backslashes are literal characters (not path separators)
        if sys.platform == "win32":
            result = parse_path_map(None, None, [("/old", "C:\\new\\path")])
            assert "\\" not in result["/old"]
            assert result["/old"] == "C:/new/path"


class TestCommaFloatTuple:
    """Tests for the ``--merge_thresholds`` comma-separated-float Click type."""

    def test_parses_comma_separated_floats(self):
        """A CLI string is parsed into a tuple of floats."""
        assert _CommaFloatTuple().convert("0.85,0.6,0.4", None, None) == (
            0.85,
            0.6,
            0.4,
        )

    def test_single_value_and_whitespace(self):
        """A single value parses to a 1-tuple; surrounding blanks are ignored."""
        assert _CommaFloatTuple().convert("0.5", None, None) == (0.5,)
        assert _CommaFloatTuple().convert("0.85, 0.4,", None, None) == (0.85, 0.4)

    def test_passthrough_default_tuple_and_none(self):
        """An already-parsed tuple/list (the option default) and ``None`` pass through."""
        t = _CommaFloatTuple()
        assert t.convert((0.85, 0.6, 0.4), None, None) == (0.85, 0.6, 0.4)
        assert t.convert([0.85, 0.6], None, None) == (0.85, 0.6)
        assert t.convert(None, None, None) is None

    def test_invalid_raises_bad_parameter(self):
        """A non-numeric token fails with a Click usage error."""
        import click

        with pytest.raises(click.exceptions.BadParameter):
            _CommaFloatTuple().convert("0.85,abc", None, None)


class TestShowTrainingHelp:
    """Tests for show_training_help function."""

    def test_show_training_help_output(self, capsys):
        """Test show_training_help outputs correct help text."""
        show_training_help()
        captured = capsys.readouterr()
        assert "sleap-nn train" in captured.out
        assert "Usage" in captured.out  # Rich-click renders ## Usage as header
        assert "config.yaml" in captured.out  # New positional arg usage
        assert "sleap.ai" in captured.out


class TestPrintVersion:
    """Tests for print_version callback function."""

    def test_print_version_with_resilient_parsing(self):
        """Test print_version returns early during resilient parsing."""
        ctx = MagicMock()
        ctx.resilient_parsing = True
        result = print_version(ctx, None, True)
        assert result is None
        ctx.exit.assert_not_called()

    def test_print_version_with_false_value(self):
        """Test print_version returns early when value is False."""
        ctx = MagicMock()
        ctx.resilient_parsing = False
        result = print_version(ctx, None, False)
        assert result is None
        ctx.exit.assert_not_called()


class TestTrackCommand:
    """Tests for track command argument handling using CliRunner."""

    def test_track_without_model_paths(self):
        """Test track command with no model paths sets None."""
        runner = CliRunner()
        # This will fail because data_path is required, but we can check the error
        result = runner.invoke(cli, ["track"])
        assert result.exit_code != 0
        assert (
            "data_path" in result.output.lower() or "required" in result.output.lower()
        )

    def test_track_without_frames(self):
        """Test track command with empty frames string."""
        runner = CliRunner()
        # Mock run_inference to avoid actual inference
        with patch("sleap_nn.legacy_predict.run_inference") as mock_inference:
            mock_inference.return_value = None
            result = runner.invoke(
                cli,
                [
                    "track",
                    "--data_path",
                    "/fake/path.mp4",
                    "--model_paths",
                    "/fake/model",
                ],
            )
            # Check that frames was set to None (empty string -> None)
            if mock_inference.called:
                call_kwargs = mock_inference.call_args[1]
                assert call_kwargs.get("frames") is None

    def test_track_forwards_kalman_flags(self):
        """track forwards Kalman flags (and parses --kf_node_indices) to run_inference (#572)."""
        runner = CliRunner()
        with patch("sleap_nn.legacy_predict.run_inference") as mock_inference:
            mock_inference.return_value = None
            result = runner.invoke(
                cli,
                [
                    "track",
                    "--data_path",
                    "/fake/path.mp4",
                    "--model_paths",
                    "/fake/model",
                    "--use_kalman",
                    "--kf_init_frame_count",
                    "3",
                    "--kf_node_indices",
                    "0,1",
                    "--kf_reset_gap_size",
                    "4",
                ],
            )
            assert mock_inference.called
            call_kwargs = mock_inference.call_args[1]
            assert call_kwargs["use_kalman"] is True
            assert call_kwargs["kf_init_frame_count"] == 3
            # The comma-separated string is parsed to a list of ints.
            assert call_kwargs["kf_node_indices"] == [0, 1]
            assert call_kwargs["kf_reset_gap_size"] == 4

    def test_track_and_infer_help_list_kalman_flags(self):
        """Both `track` and `infer` document the Kalman flags (#572)."""
        runner = CliRunner()
        for command in ("track", "predict"):
            result = runner.invoke(cli, [command, "--help"])
            assert result.exit_code == 0
            assert "--use_kalman" in result.output
            assert "--kf_node_indices" in result.output


class TestPredictSamBackend:
    """`predict --mask_backend` forwards SAM args to run.predict (§1.4).

    The SAM path is offline here: ``sleap_nn.inference.run.predict`` is patched
    to a capturing stub, so no SAM/torch weights are loaded.
    """

    def test_mask_backend_sam_forwards_args(self):
        """`--mask_backend sam` forwards mask_backend/sam_checkpoint/overlay_path."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.slp",
                    "--mask_backend",
                    "sam",
                    "--sam_checkpoint",
                    "c.pth",
                    "--overlay_path",
                    "o.png",
                ],
            )
            assert result.exit_code == 0, result.output
            assert mock_predict.called
            call_kwargs = mock_predict.call_args[1]
            assert call_kwargs["mask_backend"] == "sam"
            assert call_kwargs["sam_checkpoint"] == "c.pth"
            assert call_kwargs["overlay_path"] == "o.png"
            # The SAM path uses no trained seg model.
            assert call_kwargs["model_paths"] is None

    def test_mask_backend_with_tracking_errors(self):
        """`--mask_backend ... --tracking` fails loudly (not a silent no-op)."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                ["predict", "-i", "x.slp", "--mask_backend", "sam", "--tracking"],
            )
        # UsageError -> non-zero exit, a clear message, and predict never runs
        # (otherwise this would silently route into retrack and produce no masks).
        assert result.exit_code != 0
        assert "not supported with --mask_backend" in _norm_cli_output(result.output)
        assert not mock_predict.called

    @pytest.mark.parametrize(
        "flag",
        [
            "--only_labeled_frames",
            "--only_suggested_frames",
            "--exclude_user_labeled",
            "--only_predicted_frames",
        ],
    )
    def test_mask_backend_filter_flags_rejected(self, flag):
        """Label-status frame filters are rejected (not crashed) with --mask_backend."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli, ["predict", "-i", "x.slp", "--mask_backend", "sam", flag]
            )
        # Clear UsageError before any file load — not a TypeError deep in the SAM path.
        assert result.exit_code != 0
        assert "not supported with --mask_backend" in _norm_cli_output(result.output)
        assert not mock_predict.called

    def test_mask_backend_stream_to_file_rejected(self, tmp_path):
        """--mask_backend + --stream-to-file fails with a SAM-aware message."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.slp",
                    "--mask_backend",
                    "sam",
                    "--stream-to-file",
                    str(tmp_path / "out.slp"),
                ],
            )
        assert result.exit_code != 0
        assert "not supported with --stream-to-file" in _norm_cli_output(result.output)
        assert not mock_predict.called

    def test_mask_backend_video_index_passes_labels(self, minimal_instance):
        """--mask_backend + --video_index passes a scoped sio.Labels (no crash).

        Regression for the LabelsProvider-as-source TypeError: the SAM path takes a
        sio.Labels directly, so --video_index must hand it the scoped Labels rather
        than a LabelsProvider.
        """
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    str(minimal_instance),
                    "--mask_backend",
                    "sam",
                    "--sam_checkpoint",
                    "c.pth",
                    "--video_index",
                    "0",
                ],
            )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        source = mock_predict.call_args[0][0]
        assert isinstance(source, sio.Labels)

    def test_mask_backend_sam3_forwards_model_id(self):
        """`--mask_backend sam3 --sam3_model_id foo/bar` forwards sam3_model_id."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.slp",
                    "--mask_backend",
                    "sam3",
                    "--sam3_model_id",
                    "foo/bar",
                ],
            )
            assert result.exit_code == 0, result.output
            assert mock_predict.called
            call_kwargs = mock_predict.call_args[1]
            assert call_kwargs["mask_backend"] == "sam3"
            assert call_kwargs["sam3_model_id"] == "foo/bar"

    def test_mask_backend_dash_aliases_parse(self):
        """Dash-spelled SAM aliases parse and forward to run.predict."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.slp",
                    "--mask-backend",
                    "sam",
                    "--sam-checkpoint",
                    "c.pth",
                    "--sam-prompt-mode",
                    "centroid",
                    "--sam-anchor-ind",
                    "2",
                    "--sam-disjointify-masks",
                    "--overlay-path",
                    "o.png",
                ],
            )
            assert result.exit_code == 0, result.output
            assert mock_predict.called
            call_kwargs = mock_predict.call_args[1]
            assert call_kwargs["mask_backend"] == "sam"
            assert call_kwargs["sam_checkpoint"] == "c.pth"
            assert call_kwargs["sam_prompt_mode"] == "centroid"
            assert call_kwargs["sam_anchor_ind"] == 2
            assert call_kwargs["sam_disjointify_masks"] is True
            assert call_kwargs["overlay_path"] == "o.png"

    def test_no_mask_backend_omits_sam_args(self):
        """Without --mask_backend, no SAM args are forwarded (existing path)."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.slp",
                    "--model_paths",
                    "/fake/model",
                ],
            )
            assert result.exit_code == 0, result.output
            assert mock_predict.called
            call_kwargs = mock_predict.call_args[1]
            assert "mask_backend" not in call_kwargs

    def test_predict_help_lists_sam_flags(self):
        """`predict --help` documents the SAM flags (§1.4)."""
        runner = CliRunner()
        result = runner.invoke(cli, ["predict", "--help"])
        assert result.exit_code == 0
        assert "--mask_backend" in result.output
        assert "--sam_checkpoint" in result.output
        assert "--sam3_model_id" in result.output
        assert "--overlay_path" in result.output


class TestPredictFrameFilterFlagsWarnForNonSlpSource:
    """Label-status frame filters are inert (no-op) for a non-`.slp` source.

    They filter by annotation status, which doesn't exist for a raw video.
    Rather than silently ignoring them with no indication, a warning is
    logged and inference proceeds on all frames.
    """

    @pytest.mark.parametrize(
        "flag",
        [
            "--only_labeled_frames",
            "--only_suggested_frames",
            "--exclude_user_labeled",
            "--only_predicted_frames",
        ],
    )
    def test_in_memory_flow_warns_and_continues_for_video(self, flag):
        """A video --data_path + a label-status filter warns but still runs."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    "x.mp4",
                    "--model_paths",
                    "/fake/model",
                    flag,
                ],
            )
        assert result.exit_code == 0, result.output
        assert "require a `.slp`" in _norm_cli_output(result.output)
        assert "have no effect here" in _norm_cli_output(result.output)
        assert mock_predict.called

    @pytest.mark.parametrize(
        "flag",
        [
            "--only_labeled_frames",
            "--only_suggested_frames",
            "--exclude_user_labeled",
            "--only_predicted_frames",
        ],
    )
    def test_stream_to_file_warns_and_continues_for_video(
        self, flag, tmp_path, centered_instance_video
    ):
        """Same warning for --stream-to-file, logged before a model is loaded."""
        runner = CliRunner()
        with patch(
            "sleap_nn.inference.predictor.Predictor.from_model_paths"
        ) as mock_from_model_paths:
            mock_predictor = MagicMock()
            mock_predictor.predict_to_file.return_value = str(tmp_path / "out.slp")
            mock_from_model_paths.return_value = mock_predictor
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    centered_instance_video.as_posix(),
                    "--model_paths",
                    "/fake/model",
                    "--stream-to-file",
                    str(tmp_path / "out.slp"),
                    flag,
                ],
            )
        assert result.exit_code == 0, result.output
        assert "require a `.slp`" in _norm_cli_output(result.output)
        # Still logged before the model is loaded (fail/warn-fast ordering
        # unchanged), even though it's no longer fatal.
        assert mock_from_model_paths.called

    def test_slp_source_has_no_warning(self, minimal_instance):
        """A `.slp` --data_path accepts these flags with no warning logged."""
        runner = CliRunner()
        with patch("sleap_nn.inference.run.predict") as mock_predict:
            mock_predict.return_value = MagicMock()
            result = runner.invoke(
                cli,
                [
                    "predict",
                    "-i",
                    str(minimal_instance),
                    "--model_paths",
                    "/fake/model",
                    "--only_predicted_frames",
                ],
            )
        assert result.exit_code == 0, result.output
        assert mock_predict.called
        assert "require a `.slp`" not in _norm_cli_output(result.output)

    @staticmethod
    def _run_logging_frames_warnings(args):
        """Invoke ``args`` with ``run.predict`` mocked; the ``--frames`` warnings."""
        from loguru import logger

        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            with patch("sleap_nn.inference.run.predict") as mock_predict:
                mock_predict.return_value = MagicMock()
                result = CliRunner().invoke(cli, args)
        finally:
            logger.remove(handler)
        warned = [m for m in messages if "--frames is ignored" in m]
        return result, mock_predict, warned

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "flag",
        [
            "--only_labeled_frames",
            "--only_suggested_frames",
            "--exclude_user_labeled",
            "--only_predicted_frames",
        ],
    )
    def test_frames_with_slp_filter_warns(
        self, minimal_instance, tmp_path, flag, stream
    ):
        """--frames with a .slp filter (no --video_index) is reported as ignored."""
        args = ["predict", "-i", str(minimal_instance), "-m", "/fake/model"]
        args += ["--frames", "0", flag]
        if stream:
            args += ["--stream-to-file", str(tmp_path / "out.slp")]
        result, mock_predict, warned = self._run_logging_frames_warnings(args)
        assert len(warned) == 1 and flag in warned[0]
        if not stream:
            assert result.exit_code == 0, result.output
            assert mock_predict.called

    @pytest.mark.parametrize("stream", [False, True])
    def test_frames_with_slp_filter_and_video_index_no_warning(
        self, minimal_instance, tmp_path, stream
    ):
        """With --video_index, --frames and a filter combine: nothing is reported."""
        args = ["predict", "-i", str(minimal_instance), "-m", "/fake/model"]
        args += ["--frames", "0", "--only_labeled_frames", "--video_index", "0"]
        if stream:
            args += ["--stream-to-file", str(tmp_path / "out.slp")]
        result, mock_predict, warned = self._run_logging_frames_warnings(args)
        assert warned == []
        if not stream:
            assert result.exit_code == 0, result.output
            assert mock_predict.called

    def test_frames_with_stream_to_file_on_slp_warns(self, minimal_instance, tmp_path):
        """--stream-to-file on a .slp drops --frames even without a filter: reported."""
        args = ["predict", "-i", str(minimal_instance), "-m", "/fake/model"]
        args += ["--frames", "0", "--stream-to-file", str(tmp_path / "out.slp")]
        _, _, warned = self._run_logging_frames_warnings(args)
        assert len(warned) == 1 and "--stream-to-file" in warned[0]

    def test_frames_without_slp_filter_still_passed(self, minimal_instance):
        """--frames alone on a .slp still reaches predict(), with no warning."""
        result, mock_predict, warned = self._run_logging_frames_warnings(
            ["predict", "-i", str(minimal_instance), "-m", "/fake/model"]
            + ["--frames", "0"]
        )
        assert result.exit_code == 0, result.output
        assert mock_predict.call_args.kwargs["frames"] == [0]
        assert warned == []


class TestEvalCommand:
    """Tests for eval command using CliRunner."""

    def test_eval_missing_required_args(self):
        """Test eval command fails without required arguments."""
        runner = CliRunner()
        result = runner.invoke(cli, ["eval"])
        assert result.exit_code != 0
        assert (
            "ground_truth_path" in result.output.lower()
            or "required" in result.output.lower()
        )


class TestInfoCommand:
    """Tests for info command using CliRunner."""

    ASSETS = Path(__file__).parent / "assets" / "model_ckpts"
    MODEL_WITH_METRICS = ASSETS / "single_instance_with_metrics"
    MODEL_NO_METRICS = ASSETS / "minimal_instance_single_instance"

    def test_info_in_help(self):
        """Test that info command appears in main help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert "info" in result.output

    def test_info_help(self):
        """Test info command help output."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--help"])
        assert result.exit_code == 0
        assert "model directory" in result.output.lower()

    def test_info_model_dir(self):
        """Test info command on a legacy model dir with pickled .npz metrics."""
        runner = CliRunner()
        # Safe by default: skips legacy pickled .npz and tells the user how to opt in.
        result = runner.invoke(cli, ["info", str(self.MODEL_WITH_METRICS)])
        assert result.exit_code == 0
        assert "Single Instance" in result.output
        assert "UNet" in result.output
        assert "1.3M" in result.output
        assert "Training Results" in result.output
        assert "Evaluation Metrics" not in result.output
        assert "--allow-pickle" in result.output
        assert "Files" in result.output

        # Explicit opt-in loads the legacy pickled .npz metrics.
        result_opt_in = runner.invoke(
            cli, ["info", "--allow-pickle", str(self.MODEL_WITH_METRICS)]
        )
        assert result_opt_in.exit_code == 0
        assert "Evaluation Metrics" in result_opt_in.output

    def test_info_model_dir_json_metrics(self, tmp_path):
        """Test info command loads JSON metrics cleanly without --allow-pickle."""
        import json
        import shutil

        model_dir = tmp_path / "model_with_json"
        shutil.copytree(self.MODEL_NO_METRICS, model_dir)
        (model_dir / "metrics.val.0.json").write_text(
            json.dumps({"mOKS": {"mOKS": 0.91}, "mPCK": {"mPCK": 0.95}}),
            encoding="utf-8",
        )
        runner = CliRunner()
        result = runner.invoke(cli, ["info", str(model_dir)])
        assert result.exit_code == 0
        assert "Evaluation Metrics" in result.output
        assert "--allow-pickle" not in result.output

    def test_info_config_yaml(self):
        """Test info command on a config YAML file."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["info", str(self.MODEL_NO_METRICS / "training_config.yaml")],
        )
        assert result.exit_code == 0
        assert "Single Instance" in result.output
        assert "UNet" in result.output
        # Config-only mode should not show model-dir sections
        assert "Training Results" not in result.output
        assert "Files" not in result.output

    def test_info_model_dir_no_metrics(self):
        """Test info on model dir without metrics files."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", str(self.MODEL_NO_METRICS)])
        assert result.exit_code == 0
        assert "Single Instance" in result.output
        assert "Evaluation Metrics" not in result.output

    def test_info_nonexistent_path(self):
        """Test info command with nonexistent path fails."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "/nonexistent/path"])
        assert result.exit_code != 0


class TestConfigCommand:
    """Tests for `sleap-nn config` CLI surface (pipeline choices, output files)."""

    def test_pipeline_topdown_writes_paired_configs(self, minimal_instance, tmp_path):
        """`--pipeline topdown` produces both centroid and centered_instance configs."""
        out = tmp_path / "cfg.yaml"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "config",
                str(minimal_instance),
                "--auto",
                "--pipeline",
                "topdown",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (tmp_path / "cfg_centroid.yaml").exists()
        assert (tmp_path / "cfg_centered_instance.yaml").exists()

    def test_pipeline_multi_class_topdown_writes_paired_configs(
        self, minimal_instance, tmp_path
    ):
        """`--pipeline multi_class_topdown` also produces both configs."""
        out = tmp_path / "cfg.yaml"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "config",
                str(minimal_instance),
                "--auto",
                "--pipeline",
                "multi_class_topdown",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (tmp_path / "cfg_centroid.yaml").exists()
        assert (tmp_path / "cfg_centered_instance.yaml").exists()

    @pytest.mark.parametrize(
        "pipeline", ["single_instance", "bottomup", "multi_class_bottomup"]
    )
    def test_pipeline_single_stage_writes_one_config(
        self, minimal_instance, tmp_path, pipeline
    ):
        """Non-topdown pipelines write a single config file."""
        out = tmp_path / "cfg.yaml"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "config",
                str(minimal_instance),
                "--auto",
                "--pipeline",
                pipeline,
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out.exists()
        # Should not have produced split top-down files
        assert not (tmp_path / "cfg_centroid.yaml").exists()
        assert not (tmp_path / "cfg_centered_instance.yaml").exists()

    def test_pipeline_centroid_writes_single_standalone_config(
        self, minimal_instance, tmp_path
    ):
        """`--pipeline centroid` is the STANDALONE single-config centroid model.

        Unlike `topdown` (paired), it writes exactly ONE config that resolves to
        model_type 'centroid' (full-res, no crop_size).
        """
        from omegaconf import OmegaConf

        from sleap_nn.config.utils import get_model_type_from_cfg

        out = tmp_path / "cfg.yaml"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "config",
                str(minimal_instance),
                "--auto",
                "--pipeline",
                "centroid",
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out.exists()
        # No paired top-down split files.
        assert not (tmp_path / "cfg_centroid.yaml").exists()
        assert not (tmp_path / "cfg_centered_instance.yaml").exists()

        cfg = OmegaConf.load(str(out))
        assert get_model_type_from_cfg(cfg) == "centroid"
        assert cfg.data_config.preprocessing.scale == 1.0
        assert cfg.data_config.preprocessing.crop_size is None

    def test_internal_pipeline_names_not_exposed(self, minimal_instance, tmp_path):
        """Internal stage name ``centered_instance`` is not a valid CLI choice.

        (``centroid`` IS exposed now — it's the standalone single-config model;
        ``centered_instance`` remains an internal top-down stage only.)
        """
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "config",
                str(minimal_instance),
                "--auto",
                "--pipeline",
                "centered_instance",
                "-o",
                str(tmp_path / "cfg.yaml"),
            ],
        )
        assert result.exit_code != 0
        # Click rejects invalid choices with "Invalid value"
        assert (
            "Invalid value" in result.output
            or "invalid choice" in result.output.lower()
        )

    def test_config_help_lists_pipeline_choices(self):
        """`--help` lists the user-facing pipeline choices."""
        runner = CliRunner()
        result = runner.invoke(cli, ["config", "--help"], terminal_width=200)
        assert result.exit_code == 0
        for choice in [
            "single_instance",
            "centroid",
            "bottomup",
            "topdown",
            "multi_class_bottomup",
            "multi_class_topdown",
        ]:
            assert choice in result.output


# =============================================================================
# Subprocess-based tests (integration tests, run external process)
# =============================================================================


@pytest.fixture
def sample_config(tmp_path, minimal_instance):
    """Create a sample config file for testing."""
    config_data = OmegaConf.create(
        {
            "data_config": {
                "provider": "LabelsReader",
                "train_labels_path": [f"{minimal_instance}"],
                "val_labels_path": [f"{minimal_instance}"],
                "user_instances_only": True,
                "data_pipeline_fw": "torch_dataset",
                "cache_img_path": None,
                "use_existing_imgs": False,
                "delete_cache_imgs_after_training": True,
                "preprocessing": {
                    "ensure_rgb": False,
                    "ensure_grayscale": False,
                    "max_width": None,
                    "max_height": None,
                    "scale": 1.0,
                    "crop_size": 160,
                    "min_crop_size": None,
                },
                "use_augmentations_train": True,
                "augmentation_config": {
                    "intensity": {"contrast_p": 1.0},
                    "geometric": {
                        "rotation_max": 180.0,
                        "rotation_min": -180.0,
                        "scale_min": 1.0,
                        "scale_max": 1.0,
                        "translate_width": 0,
                        "translate_height": 0,
                        "affine_p": 0.5,
                    },
                },
            },
            "model_config": {
                "init_weights": "default",
                "pretrained_backbone_weights": None,
                "pretrained_head_weights": None,
                "backbone_config": {
                    "unet": {
                        "in_channels": 1,
                        "kernel_size": 3,
                        "filters": 16,
                        "filters_rate": 1.5,
                        "max_stride": 8,
                        "convs_per_block": 2,
                        "stacks": 1,
                        "stem_stride": None,
                        "middle_block": True,
                        "up_interpolate": False,
                        "output_stride": 2,
                    }
                },
                "head_configs": {
                    "single_instance": None,
                    "centroid": None,
                    "bottomup": None,
                    "centered_instance": {
                        "confmaps": {
                            "part_names": ["A", "B"],
                            "anchor_part": "B",
                            "sigma": 1.5,
                            "output_stride": 2,
                        }
                    },
                },
            },
            "trainer_config": {
                "train_data_loader": {
                    "batch_size": 1,
                    "shuffle": True,
                    "num_workers": 0,
                },
                "val_data_loader": {
                    "batch_size": 1,
                    "num_workers": 0,
                },
                "model_ckpt": {
                    "save_top_k": 1,
                    "save_last": True,
                },
                "early_stopping": {
                    "stop_training_on_plateau": True,
                    "min_delta": 1e-08,
                    "patience": 20,
                },
                "trainer_devices": 1,
                "trainer_device_indices": None,
                "trainer_accelerator": "cpu",
                "max_epochs": 1,
                "min_train_steps_per_epoch": 1,
                "seed": 42,
                "use_wandb": False,
                "save_ckpt": True,
                "ckpt_dir": str(tmp_path),
                "run_name": "test_ckpt",
                "resume_ckpt_path": None,
            },
        }
    )
    return config_data


def _strip_ansi_codes(text: str) -> str:
    """Remove ANSI escape codes from text.

    This is necessary because some libraries (PyTorch Lightning, Rich, tqdm)
    emit ANSI codes even when NO_COLOR is set, which breaks YAML parsing.
    """
    import re

    # Pattern matches ANSI escape sequences including:
    # - CSI sequences: \x1b[...X (e.g., colors, cursor movement)
    # - Private mode sequences: \x1b[?...X (e.g., cursor show/hide)
    # - OSC sequences: \x1b]...X (e.g., window title)
    ansi_pattern = re.compile(r"\x1b\[[?0-9;]*[a-zA-Z]|\x1b\][^\x07]*\x07")
    return ansi_pattern.sub("", text)


def test_main_cli(sample_config, tmp_path):
    cmd = [
        *sleap_nn_cli(),
        "train",
        "--help",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=cpu_only_env(),
    )
    # Exit code should be 0
    assert result.returncode == 0
    assert "Usage" in result.stdout  # Should show usage information
    assert "sleap.ai" in result.stdout  # should point user to read the documents

    # Now to test overrides and defaults

    sample_config.trainer_config.trainer_accelerator = (
        "cpu" if torch.mps.is_available() else "auto"
    )
    OmegaConf.save(sample_config, (Path(tmp_path) / "test_config.yaml").as_posix())

    import os
    import re

    # Environment to disable color output from rich/loguru/lightning
    no_color_env = {**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0"}

    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=cpu_only_env(no_color_env),
    )
    # Exit code should be 0
    assert result.returncode == 0
    # Try to parse the output back into the yaml, truncate the beginning (starts with "data_config")
    # Only keep stdout starting from "data_config" and ending at the next log timestamp
    # Strip ANSI codes first as some libraries emit them even with NO_COLOR
    stdout_clean = _strip_ansi_codes(result.stdout)
    stripped_out = stdout_clean[stdout_clean.find("data_config") :].strip()
    # Find the next log line (timestamp pattern: YYYY-MM-DD HH:MM:SS |)
    match = re.search(r"\n\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \|", stripped_out)
    if match:
        stripped_out = stripped_out[: match.start()]
    output = OmegaConf.create(stripped_out)
    assert output == sample_config

    # config override should work
    sample_config.trainer_config.max_epochs = 2
    sample_config.data_config.preprocessing.scale = 1.2
    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
        "trainer_config.max_epochs=2",
        "data_config.preprocessing.scale=1.2",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=cpu_only_env(no_color_env),
    )
    # Exit code should be 0
    assert result.returncode == 0
    stdout_clean = _strip_ansi_codes(result.stdout)
    stripped_out = stdout_clean[stdout_clean.find("data_config") :].strip()
    match = re.search(r"\n\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \|", stripped_out)
    if match:
        stripped_out = stripped_out[: match.start()]
    output = OmegaConf.create(stripped_out)
    assert output == sample_config

    # Test CLI with '--' to separate config overrides from positional args
    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
        "--",
        "trainer_config.max_epochs=1",
        "data_config.preprocessing.scale=1.5",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=cpu_only_env(no_color_env),
    )
    assert (
        Path(f"{sample_config.trainer_config.ckpt_dir}")
        / sample_config.trainer_config.run_name
    ).exists()
    assert Path(
        f"{sample_config.trainer_config.ckpt_dir}/{sample_config.trainer_config.run_name}/best.ckpt"
    ).exists()
    # Exit code should be 0
    assert result.returncode == 0
    # Check that overrides are applied
    stdout_clean = _strip_ansi_codes(result.stdout)
    stripped_out = stdout_clean[stdout_clean.find("data_config") :].strip()
    # Find the next log line (timestamp pattern: YYYY-MM-DD HH:MM:SS |)
    match = re.search(r"\n\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \|", stripped_out)
    if match:
        stripped_out = stripped_out[: match.start()]
    output = OmegaConf.create(stripped_out)
    assert output.trainer_config.max_epochs == 1
    assert output.data_config.preprocessing.scale == 1.5


def test_train_cli_with_video_paths(
    sample_config, tmp_path, small_robot_minimal, small_robot_minimal_video
):
    sample_config.trainer_config.trainer_accelerator = (
        "cpu" if torch.mps.is_available() else "auto"
    )
    sample_config.trainer_config.run_name = "test_small_robot_video_paths"
    sample_config.data_config.train_labels_path = [small_robot_minimal.as_posix()]
    sample_config.data_config.val_labels_path = None
    OmegaConf.save(sample_config, (Path(tmp_path) / "test_config.yaml").as_posix())

    # with video paths as list
    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
        "--video-paths",
        f"{small_robot_minimal_video.as_posix()}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=cpu_only_env())
    assert result.returncode == 0

    assert (
        Path(f"{sample_config.trainer_config.ckpt_dir}")
        / sample_config.trainer_config.run_name
    ).exists()
    assert Path(
        f"{sample_config.trainer_config.ckpt_dir}/{sample_config.trainer_config.run_name}/best.ckpt"
    ).exists()

    # with video paths as dictionary
    sample_config.trainer_config.run_name = "test_small_robot_video_paths_mapper"
    sample_config.data_config.train_labels_path = [small_robot_minimal.as_posix()]
    sample_config.data_config.val_labels_path = None
    OmegaConf.save(sample_config, (Path(tmp_path) / "test_config.yaml").as_posix())
    labels = sio.load_slp(small_robot_minimal)
    video_path = Path(labels.videos[0].filename).as_posix()

    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
        "--video-path-map",
        f"{video_path}",
        f"{small_robot_minimal_video.as_posix()}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=cpu_only_env())
    assert result.returncode == 0

    assert (
        Path(f"{sample_config.trainer_config.ckpt_dir}")
        / sample_config.trainer_config.run_name
    ).exists()
    assert Path(
        f"{sample_config.trainer_config.ckpt_dir}/{sample_config.trainer_config.run_name}/best.ckpt"
    ).exists()


def test_train_cli_with_prefix_map(
    sample_config, tmp_path, small_robot_minimal, small_robot_minimal_video
):
    """Test --prefix-map option for replacing path prefixes."""
    sample_config.trainer_config.trainer_accelerator = (
        "cpu" if torch.mps.is_available() else "auto"
    )
    sample_config.trainer_config.run_name = "test_small_robot_prefix_map"
    sample_config.data_config.train_labels_path = [small_robot_minimal.as_posix()]
    sample_config.data_config.val_labels_path = None
    OmegaConf.save(sample_config, (Path(tmp_path) / "test_config.yaml").as_posix())

    # Get the video path from labels and extract the prefix
    labels = sio.load_slp(small_robot_minimal)
    old_video_path = Path(labels.videos[0].filename)
    new_video_path = Path(small_robot_minimal_video)

    # Find the common suffix and determine prefixes
    old_prefix = old_video_path.parent.as_posix()
    new_prefix = new_video_path.parent.as_posix()

    cmd = [
        *sleap_nn_cli(),
        "train",
        "--config-dir",
        f"{tmp_path}",
        "--config-name",
        "test_config",
        "--prefix-map",
        f"{old_prefix}",
        f"{new_prefix}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=cpu_only_env())
    assert result.returncode == 0, f"stderr: {result.stderr}"

    assert (
        Path(f"{sample_config.trainer_config.ckpt_dir}")
        / sample_config.trainer_config.run_name
    ).exists()
    assert Path(
        f"{sample_config.trainer_config.ckpt_dir}/{sample_config.trainer_config.run_name}/best.ckpt"
    ).exists()


def test_track_command(
    centered_instance_video,
    minimal_instance_centered_instance_ckpt,
    minimal_instance_centroid_ckpt,
    tmp_path,
):
    import subprocess

    cmd = [
        *sleap_nn_cli(),
        "track",
        "--model_paths",
        minimal_instance_centroid_ckpt,
        "--model_paths",
        minimal_instance_centered_instance_ckpt,
        "--data_path",
        centered_instance_video.as_posix(),
        "--max_instances",
        "2",
        "--output_path",
        f"{tmp_path}/test.slp",
        "--frames",
        "0-99",
        "--device",
        "cpu",
    ]
    result = subprocess.run(
        cmd, check=True, capture_output=True, text=True, env=cpu_only_env()
    )
    assert Path(f"{tmp_path}/test.slp").exists()

    labels = sio.load_slp(f"{tmp_path}/test.slp")
    assert len(labels) == 100


def test_track_command_retrack_only_uses_new_flow(
    centered_instance_video,
    minimal_instance_centered_instance_ckpt,
    minimal_instance_centroid_ckpt,
    tmp_path,
):
    """End-to-end retrack-only: first produce predictions, then re-track."""
    import subprocess

    # Step 1: produce a tracked .slp via the inference + tracking path.
    pred_slp = f"{tmp_path}/preds.slp"
    inference_cmd = [
        *sleap_nn_cli(),
        "predict",
        "--model_paths",
        minimal_instance_centroid_ckpt,
        "--model_paths",
        minimal_instance_centered_instance_ckpt,
        "--data_path",
        centered_instance_video.as_posix(),
        "--max_instances",
        "2",
        "--output_path",
        pred_slp,
        "--frames",
        "0-9",
        "--device",
        "cpu",
    ]
    subprocess.run(
        inference_cmd, check=True, capture_output=True, text=True, env=cpu_only_env()
    )
    assert Path(pred_slp).exists()

    # Step 2: retrack with NO model_paths (pure tracking-only path).
    retracked_slp = f"{tmp_path}/retracked.slp"
    retrack_cmd = [
        *sleap_nn_cli(),
        "predict",
        "--data_path",
        pred_slp,
        "--tracking",
        "--tracking_window_size",
        "5",
        "--output_path",
        retracked_slp,
    ]
    subprocess.run(
        retrack_cmd, check=True, capture_output=True, text=True, env=cpu_only_env()
    )
    assert Path(retracked_slp).exists()

    out = sio.load_slp(retracked_slp)
    # Retrack preserves the frame count.
    assert len(out) == 10


def test_track_command_with_tracking_uses_new_flow(
    centered_instance_video,
    minimal_instance_centered_instance_ckpt,
    minimal_instance_centroid_ckpt,
    tmp_path,
):
    """End-to-end ``--tracking`` smoke test on the new flow (PR 14)."""
    import subprocess

    cmd = [
        *sleap_nn_cli(),
        "predict",
        "--model_paths",
        minimal_instance_centroid_ckpt,
        "--model_paths",
        minimal_instance_centered_instance_ckpt,
        "--data_path",
        centered_instance_video.as_posix(),
        "--max_instances",
        "2",
        "--tracking",
        "--tracking_window_size",
        "5",
        "--output_path",
        f"{tmp_path}/test_tracked.slp",
        "--frames",
        "0-49",
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, env=cpu_only_env())
    out = Path(f"{tmp_path}/test_tracked.slp")
    assert out.exists()

    labels = sio.load_slp(str(out))
    assert len(labels) == 50
    # At least one frame should have a tracked predicted instance.
    tracked_count = sum(
        1
        for lf in labels.labeled_frames
        for inst in lf.instances
        if getattr(inst, "track", None) is not None
    )
    assert tracked_count > 0, "no tracks were assigned by the new-flow tracker"


def test_eval_command(
    minimal_instance, tmp_path, minimal_instance_centered_instance_ckpt
):
    """Test eval command execution."""
    output = run_inference(
        model_paths=[minimal_instance_centered_instance_ckpt],
        data_path=minimal_instance.as_posix(),
        make_labels=True,
        max_instances=6,
        output_path=f"{tmp_path}/test.slp",
        device="cpu" if torch.backends.mps.is_available() else "auto",
    )
    cmd = [
        *sleap_nn_cli(),
        "eval",
        "--ground_truth_path",
        minimal_instance.as_posix(),
        "--predicted_path",
        f"{tmp_path}/test.slp",
        "--save_metrics",
        f"{tmp_path}/metrics_test.npz",
    ]
    # Run the command and check for errors
    result = subprocess.run(
        cmd, check=True, capture_output=True, text=True, env=cpu_only_env()
    )
    assert Path(f"{tmp_path}/metrics_test.npz").exists()


class TestTrainDryRun:
    """`sleap-nn train --dry-run`: setup + one train/val batch, nothing left on disk."""

    def test_dry_run_trains_nothing_and_leaves_nothing_behind(
        self, sample_config, tmp_path
    ):
        ckpt_dir = tmp_path / "runs"
        sample_config.trainer_config.ckpt_dir = ckpt_dir.as_posix()
        sample_config.trainer_config.run_name = "dry"
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())

        result = subprocess.run(
            [*sleap_nn_cli(), "train", config_path.as_posix(), "--dry-run"],
            capture_output=True,
            text=True,
            env=cpu_only_env(),
        )
        assert result.returncode == 0, result.stderr[-3000:]
        output = _strip_ansi_codes(result.stdout + result.stderr)
        assert "Dry run passed" in output
        assert f"{ckpt_dir.as_posix()}/dry" in output
        assert f"wrote configs and a checkpoint to {ckpt_dir.as_posix()}" in output
        # The write check created `ckpt_dir`, so it removed it again: no run
        # folder, checkpoint, config copy or log is left.
        assert not ckpt_dir.exists()

    def test_dry_run_surfaces_config_errors(self, sample_config, tmp_path):
        sample_config.trainer_config.ckpt_dir = (tmp_path / "runs").as_posix()
        sample_config.model_config.head_configs.centered_instance.confmaps.anchor_part = (
            "not_a_node"
        )
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())

        result = subprocess.run(
            [*sleap_nn_cli(), "train", config_path.as_posix(), "--dry-run"],
            capture_output=True,
            text=True,
            env=cpu_only_env(),
        )
        assert result.returncode != 0
        assert "not_a_node" in _strip_ansi_codes(result.stdout + result.stderr)
        assert not (tmp_path / "runs").exists()

    def test_dry_run_forces_one_device(self, sample_config):
        from sleap_nn.cli import _adjust_train_config

        sample_config.trainer_config.trainer_devices = 4
        sample_config.trainer_config.trainer_device_indices = [0, 1, 2, 3]
        cfg = _adjust_train_config(sample_config, [], None, dry_run=True)
        assert cfg.trainer_config.trainer_devices == 1
        assert cfg.trainer_config.trainer_device_indices is None

    @staticmethod
    def _two_frame_labels(minimal_instance):
        """`minimal_instance` with its frame twice, so a one-frame batch is a cut."""
        labels = sio.load_slp(minimal_instance)
        lf = labels[0]
        copy = sio.LabeledFrame(
            video=lf.video,
            frame_idx=lf.frame_idx,
            instances=[
                sio.Instance.from_numpy(inst.numpy(), skeleton=inst.skeleton)
                for inst in lf.instances
            ],
        )
        return sio.Labels(
            videos=labels.videos, skeletons=labels.skeletons, labeled_frames=[lf, copy]
        )

    def test_dry_run_uses_the_configs_pipeline_on_one_batch(
        self, sample_config, tmp_path, minimal_instance, monkeypatch
    ):
        """The batches come from the configured pipeline, on one batch's frames;
        the counts in the summary come from all of them."""
        import sleap_nn.training.model_trainer as model_trainer
        from sleap_nn.train import run_training

        built = []
        real = model_trainer.get_train_val_datasets

        def spy(train_labels, val_labels, config, rank=None, **kwargs):
            built.append(
                (
                    config.data_config.data_pipeline_fw,
                    sum(len(x) for x in train_labels),
                )
            )
            return real(train_labels, val_labels, config, rank=rank, **kwargs)

        monkeypatch.setattr(model_trainer, "get_train_val_datasets", spy)
        summaries = []
        monkeypatch.setattr(
            model_trainer.ModelTrainer,
            "_log_dry_run_summary",
            lambda self, train, val, steps: summaries.append(len(train)),
        )
        sample_config.trainer_config.ckpt_dir = (tmp_path / "runs").as_posix()
        sample_config.trainer_config.run_name = "dry"
        sample_config.trainer_config.train_data_loader.batch_size = 1
        sample_config.data_config.data_pipeline_fw = "torch_dataset_cache_img_disk"
        sample_config.data_config.cache_img_path = (tmp_path / "cache").as_posix()
        labels = self._two_frame_labels(minimal_instance)

        run_training(
            sample_config, train_labels=[labels], val_labels=[labels], dry_run=True
        )

        # Counted on all frames, uncached; the batch from one frame, as configured.
        assert built == [
            ("torch_dataset", 2),
            ("torch_dataset_cache_img_disk", 1),
        ]
        # The summary's samples are the full data's (2 frames x 2 instances).
        assert summaries == [4]
        # The cache went to a scratch folder in `cache_img_path`, and nothing is
        # left of it or of the run folder.
        assert not (tmp_path / "cache").exists()
        assert not (tmp_path / "runs").exists()

    def test_dry_run_with_the_default_disk_cache_leaves_nothing_behind(
        self, sample_config, tmp_path
    ):
        """Without `cache_img_path`, setup points the disk cache at the run folder;
        the dry run must neither create that folder nor leave `ckpt_dir` behind."""
        from sleap_nn.train import run_training

        ckpt_dir = tmp_path / "runs"
        sample_config.trainer_config.ckpt_dir = ckpt_dir.as_posix()
        sample_config.trainer_config.run_name = "dry"
        sample_config.data_config.data_pipeline_fw = "torch_dataset_cache_img_disk"
        sample_config.data_config.cache_img_path = None

        run_training(sample_config, dry_run=True)

        assert not ckpt_dir.exists()

    def test_dry_run_writes_configs_and_a_checkpoint_where_the_run_will(
        self, sample_config, tmp_path, monkeypatch
    ):
        import sleap_nn.training.model_trainer as model_trainer
        from sleap_nn.train import run_training

        trainers = []
        remove = model_trainer.ModelTrainer._remove_dry_run_dirs
        # Look at the scratch folder before it's removed.
        monkeypatch.setattr(
            model_trainer.ModelTrainer,
            "_remove_dry_run_dirs",
            lambda self: trainers.append(self),
        )
        ckpt_dir = tmp_path / "runs" / "nested"
        sample_config.trainer_config.ckpt_dir = ckpt_dir.as_posix()
        sample_config.trainer_config.run_name = "dry"

        run_training(sample_config, dry_run=True)

        (trainer,) = trainers
        (scratch,) = [path for path, _, _ in trainer._dry_run_dirs]
        assert scratch.parent == ckpt_dir and scratch.name.startswith(".dryrun-dry-")
        assert {p.name for p in scratch.iterdir()} >= {
            "initial_config.yaml",
            "training_config.yaml",
            "best.ckpt",
        }
        remove(trainer)
        # Both folders the dry run created are gone; `tmp_path` is untouched.
        assert not (tmp_path / "runs").exists()
        assert tmp_path.exists()

    @pytest.mark.skipif(
        sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs POSIX permissions, as a non-root user",
    )
    def test_dry_run_fails_when_the_run_folder_is_not_writable(
        self, sample_config, tmp_path
    ):
        from sleap_nn.train import run_training

        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            sample_config.trainer_config.ckpt_dir = (locked / "runs").as_posix()
            with pytest.raises(OSError, match="Cannot create a new folder"):
                run_training(sample_config, dry_run=True)
        finally:
            locked.chmod(0o700)


class TestTrainLabelsOption:
    """`sleap-nn train --labels` / `--val-labels`."""

    def test_labels_fill_a_config_without_them(
        self, sample_config, tmp_path, minimal_instance
    ):
        sample_config.data_config.train_labels_path = None
        sample_config.data_config.val_labels_path = None
        sample_config.trainer_config.ckpt_dir = (tmp_path / "runs").as_posix()
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())

        result = subprocess.run(
            [
                *sleap_nn_cli(),
                "train",
                config_path.as_posix(),
                "-l",
                f"{minimal_instance}",
                "--val-labels",
                f"{minimal_instance}",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env=cpu_only_env(),
        )
        assert result.returncode == 0, result.stderr[-3000:]
        output = _strip_ansi_codes(result.stdout + result.stderr)
        assert "Dry run passed" in output
        assert "Labeled frames:      1 train, 1 val" in output

    def test_paths_are_made_absolute(self, tmp_path, monkeypatch):
        from sleap_nn.cli import _resolve_labels_option

        (tmp_path / "labels.slp").touch()
        monkeypatch.chdir(tmp_path)
        assert _resolve_labels_option(
            ("labels.slp",), "--labels", "data_config.train_labels_path", []
        ) == [(tmp_path / "labels.slp").resolve().as_posix()]
        assert _resolve_labels_option((), "--labels", "key", []) == []

    def test_replaces_config_paths(self, sample_config):
        from sleap_nn.cli import _adjust_train_config

        cfg = _adjust_train_config(
            sample_config, [], None, False, ["/a/train.slp"], ["/a/val.slp"]
        )
        assert list(cfg.data_config.train_labels_path) == ["/a/train.slp"]
        assert list(cfg.data_config.val_labels_path) == ["/a/val.slp"]

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ([], "--labels file not found"),
            (["data_config.train_labels_path=[x.slp]"], "not both"),
        ],
        ids=["missing", "with-override"],
    )
    def test_errors(self, tmp_path, overrides, match):
        import click
        from sleap_nn.cli import _resolve_labels_option

        path = tmp_path / "labels.slp"
        if overrides:
            path.touch()
        with pytest.raises(click.UsageError, match=match):
            _resolve_labels_option(
                (path.as_posix(),),
                "--labels",
                "data_config.train_labels_path",
                overrides,
            )


class TestTrainResume:
    """`sleap-nn train --resume <run_dir | ckpt>`."""

    @staticmethod
    def _train(cmd_args):
        result = subprocess.run(
            [*sleap_nn_cli(), "train", *cmd_args],
            capture_output=True,
            text=True,
            env=cpu_only_env(),
        )
        assert result.returncode == 0, result.stderr[-3000:]
        return result

    def test_resume_writes_to_a_new_folder(self, sample_config, tmp_path):
        ckpt_dir = tmp_path / "runs"
        sample_config.trainer_config.ckpt_dir = ckpt_dir.as_posix()
        sample_config.trainer_config.run_name = "orig"
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())
        self._train([config_path.as_posix()])

        run_dir = ckpt_dir / "orig"
        best = run_dir / "best.ckpt"
        assert best.is_file()
        original_files = sorted(p.name for p in run_dir.iterdir())
        original_best = best.read_bytes()

        self._train(["--resume", run_dir.as_posix(), "trainer_config.max_epochs=2"])

        resumed_dir = ckpt_dir / "orig-1"
        assert (resumed_dir / "best.ckpt").is_file()
        resumed_cfg = OmegaConf.load(resumed_dir / "training_config.yaml")
        # A run folder resumes from its most recent epoch when it has one.
        expected = run_dir / "last.ckpt" if (run_dir / "last.ckpt").is_file() else best
        assert resumed_cfg.trainer_config.resume_ckpt_path == expected.as_posix()
        assert resumed_cfg.trainer_config.run_name == "orig-1"
        assert resumed_cfg.trainer_config.max_epochs == 2
        # The original run is untouched.
        assert sorted(p.name for p in run_dir.iterdir()) == original_files
        assert best.read_bytes() == original_best
        # The resumed run continued from epoch 1 rather than starting over.
        ckpt = torch.load(resumed_dir / "best.ckpt", weights_only=False)
        assert ckpt["epoch"] == 1

        # A dry run of a resume checks it (checkpoint loading included) but
        # creates no folder.
        result = self._train(
            ["--resume", run_dir.as_posix(), "trainer_config.max_epochs=2", "--dry-run"]
        )
        output = _strip_ansi_codes(result.stdout + result.stderr)
        assert "Dry run passed" in output and "Resumes from" in output
        assert sorted(p.name for p in ckpt_dir.iterdir()) == ["orig", "orig-1"]

        # Resuming the original again picks the next free name.
        self._train(["--resume", best.as_posix(), "trainer_config.max_epochs=2"])
        assert (ckpt_dir / "orig-2" / "best.ckpt").is_file()

        # A checkpoint that already reached max_epochs has nothing left to train.
        result = subprocess.run(
            [*sleap_nn_cli(), "train", "--resume", best.as_posix()],
            capture_output=True,
            text=True,
            env=cpu_only_env(),
        )
        assert result.returncode != 0
        assert "nothing left to train" in _norm_cli_output(
            _strip_ansi_codes(result.stdout + result.stderr)
        )
        assert not (ckpt_dir / "orig-3").exists()

    def test_dry_run_of_a_late_checkpoint_runs_one_batch(self, sample_config, tmp_path):
        from sleap_nn.training.model_trainer import ModelTrainer

        ckpt_dir = tmp_path / "runs"
        sample_config.trainer_config.ckpt_dir = ckpt_dir.as_posix()
        sample_config.trainer_config.run_name = "orig"
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())
        self._train([config_path.as_posix()])
        run_dir = ckpt_dir / "orig"

        # Make the checkpoint look like one saved late in a long run (Lightning
        # restores the epoch from the fit loop's progress). Restoring its trainer
        # state under `fast_dev_run` used to fail (Lightning refuses
        # current_epoch > max_epochs=1) or, from an early epoch, run no batch.
        ckpt = torch.load(run_dir / "best.ckpt", weights_only=False)
        ckpt["epoch"] = 5
        for counts in ckpt["loops"]["fit_loop"]["epoch_progress"].values():
            counts.update({k: 5 for k in counts})
        late = run_dir / "late.ckpt"
        torch.save(ckpt, late)

        def dry_run(ckpt_path):
            cfg = OmegaConf.load(run_dir / "training_config.yaml")
            cfg.trainer_config.resume_ckpt_path = ckpt_path.as_posix()
            cfg.trainer_config.max_epochs = 10
            cfg.trainer_config.run_name = "dry"
            cfg.trainer_config.trainer_accelerator = "cpu"
            trainer = ModelTrainer.get_model_trainer_from_config(cfg)
            trainer.train(dry_run=True)
            return trainer

        # Exactly one fresh step ran, from the checkpoint's weights.
        assert dry_run(late).trainer.global_step == 1
        assert not (ckpt_dir / "dry").exists()

        # Weights that don't fit the model fail the dry run.
        name = next(k for k, v in ckpt["state_dict"].items() if v.ndim == 4)
        ckpt["state_dict"][name] = ckpt["state_dict"][name][:1]
        bad = run_dir / "bad.ckpt"
        torch.save(ckpt, bad)
        with pytest.raises(RuntimeError, match="size mismatch"):
            dry_run(bad)


class TestResolveResumeTarget:
    """Argument handling for `--resume`, without training."""

    @staticmethod
    def _run_dir(tmp_path, ckpts=("best.ckpt",), config=True):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        for name in ckpts:
            torch.save({"epoch": 0}, run_dir / name)
        if config:
            (run_dir / "training_config.yaml").write_text("{}")
        return run_dir

    def test_run_dir_prefers_last_ckpt(self, tmp_path):
        from sleap_nn.cli import _resolve_resume_target

        run_dir = self._run_dir(tmp_path, ckpts=("best.ckpt", "last.ckpt"))
        assert _resolve_resume_target(run_dir.as_posix()) == (
            run_dir.resolve(),
            (run_dir / "last.ckpt").resolve(),
        )

    def test_run_dir_falls_back_to_best_ckpt(self, tmp_path):
        from sleap_nn.cli import _resolve_resume_target

        run_dir = self._run_dir(tmp_path)
        _, ckpt = _resolve_resume_target(run_dir.as_posix())
        assert ckpt.name == "best.ckpt"

    def test_ckpt_file(self, tmp_path):
        from sleap_nn.cli import _resolve_resume_target

        run_dir = self._run_dir(tmp_path, ckpts=("best.ckpt", "epoch3.ckpt"))
        _, ckpt = _resolve_resume_target((run_dir / "epoch3.ckpt").as_posix())
        assert ckpt.name == "epoch3.ckpt"

    @pytest.mark.parametrize(
        "kwargs,target,match",
        [
            ({}, "missing", "path not found"),
            ({"ckpts": ()}, "run", "No last.ckpt or best.ckpt"),
            ({"config": False}, "run", "No training_config.yaml"),
            ({}, "run/training_config.yaml", "expects a run folder or a .ckpt"),
        ],
        ids=["missing", "no-ckpt", "no-config", "not-a-ckpt"],
    )
    def test_errors(self, tmp_path, kwargs, target, match):
        import click
        from sleap_nn.cli import _resolve_resume_target

        self._run_dir(tmp_path, **kwargs)
        with pytest.raises(click.UsageError, match=match):
            _resolve_resume_target((tmp_path / target).as_posix())

    def test_resume_with_a_config_is_rejected(self, tmp_path):
        run_dir = self._run_dir(tmp_path)
        result = CliRunner().invoke(
            cli, ["train", "config.yaml", "--resume", run_dir.as_posix()]
        )
        assert result.exit_code != 0
        assert "don't pass a config too" in _norm_cli_output(result.output)

    def test_explicit_run_name_override_wins(self, tmp_path, sample_config):
        from sleap_nn.cli import _adjust_train_config

        run_dir = self._run_dir(tmp_path)
        target = (run_dir, run_dir / "best.ckpt")
        sample_config.trainer_config.max_epochs = 5
        cfg = _adjust_train_config(
            sample_config.copy(), ["trainer_config.run_name=mine"], target, False
        )
        assert cfg.trainer_config.ckpt_dir == tmp_path.as_posix()
        assert cfg.trainer_config.resume_ckpt_path == (run_dir / "best.ckpt").as_posix()
        # `sample_config` already says run_name=test_ckpt; an override would have
        # set it, so it's left alone.
        assert cfg.trainer_config.run_name == sample_config.trainer_config.run_name

        cfg = _adjust_train_config(sample_config.copy(), [], target, False)
        assert cfg.trainer_config.run_name == "run-1"

    def test_checkpoint_at_max_epochs_is_refused(self, tmp_path):
        import click
        from sleap_nn.cli import _check_epochs_left

        ckpt = tmp_path / "last.ckpt"
        torch.save({"epoch": 1}, ckpt)  # saved after the 2nd epoch
        _check_epochs_left(ckpt, 3)
        with pytest.raises(click.UsageError, match="nothing left to train"):
            _check_epochs_left(ckpt, 2)

    @pytest.mark.parametrize("original_name,expected", [(None, None), ("mine", "mine")])
    def test_wandb_name_follows_the_new_run_unless_set(
        self, tmp_path, original_name, expected
    ):
        from sleap_nn.cli import _adjust_train_config

        run_dir = self._run_dir(tmp_path)
        OmegaConf.save(
            {"trainer_config": {"wandb": {"name": original_name}}},
            run_dir / "initial_config.yaml",
        )
        # training_config.yaml carries the name the original run resolved to.
        cfg = OmegaConf.create(
            {
                "trainer_config": {
                    "ckpt_dir": None,
                    "run_name": "run",
                    "resume_ckpt_path": None,
                    "max_epochs": 5,
                    "wandb": {"name": original_name or "run"},
                }
            }
        )
        cfg = _adjust_train_config(cfg, [], (run_dir, run_dir / "best.ckpt"), False)
        assert cfg.trainer_config.wandb.name == expected


class TestTrainCommandInProcess:
    """The `train` command's option handling, in-process with `run_training`
    mocked (the end-to-end runs above use a subprocess)."""

    @staticmethod
    def _invoke(args):
        with patch("sleap_nn.train.run_training") as run_training:
            result = CliRunner().invoke(cli, ["train", *args])
        assert result.exit_code == 0, result.output
        return run_training.call_args.kwargs

    def test_labels_and_dry_run(self, sample_config, tmp_path, minimal_instance):
        sample_config.data_config.train_labels_path = None
        config_path = tmp_path / "config.yaml"
        OmegaConf.save(sample_config, config_path.as_posix())

        kwargs = self._invoke(
            [config_path.as_posix(), "-l", f"{minimal_instance}", "--dry-run"]
        )
        assert kwargs["dry_run"] is True
        cfg = kwargs["config"]
        assert list(cfg.data_config.train_labels_path) == [
            Path(minimal_instance).resolve().as_posix()
        ]
        # Without --val-labels, the config's validation labels are kept.
        assert list(cfg.data_config.val_labels_path) == [f"{minimal_instance}"]

    def test_resume(self, sample_config, tmp_path):
        run_dir = tmp_path / "orig"
        run_dir.mkdir()
        OmegaConf.save(sample_config, (run_dir / "training_config.yaml").as_posix())
        torch.save({"epoch": 0}, run_dir / "last.ckpt")

        kwargs = self._invoke(
            ["--resume", run_dir.as_posix(), "trainer_config.max_epochs=3"]
        )
        assert kwargs["dry_run"] is False
        cfg = kwargs["config"]
        assert cfg.trainer_config.resume_ckpt_path == (
            (run_dir / "last.ckpt").resolve().as_posix()
        )
        assert cfg.trainer_config.run_name == "orig-1"
        assert cfg.trainer_config.max_epochs == 3


def test_train_cli_prefix_map_loads_labels_without_open_readers(
    sample_config, tmp_path, small_robot_minimal, small_robot_minimal_video, monkeypatch
):
    """`--prefix-map` (like `--video-paths` / `--video-path-map`) loads the labels
    lazily: the videos point at the new files and no reader is left open."""
    import shutil

    import sleap_nn.cli as cli_module
    import sleap_nn.train as train_module

    from sleap_nn.cli import cli

    sample_config.data_config.train_labels_path = [small_robot_minimal.as_posix()]
    sample_config.data_config.val_labels_path = None
    sample_config.trainer_config.run_name = "lazy_prefix_map"
    OmegaConf.save(sample_config, (Path(tmp_path) / "test_config.yaml").as_posix())
    old = Path(small_robot_minimal_video)  # where `sio.load_slp` finds it
    new = tmp_path / "moved" / old.name
    new.parent.mkdir()
    shutil.copy(old, new)

    seen = {}
    monkeypatch.setattr(cli_module, "_get_num_devices_from_config", lambda cfg: 1)
    monkeypatch.setattr(
        train_module, "run_training", lambda **kw: seen.update(kw) or None
    )
    result = CliRunner().invoke(
        cli,
        [
            "train",
            "--config-dir",
            str(tmp_path),
            "--config-name",
            "test_config",
            "--prefix-map",
            old.parent.as_posix(),
            new.parent.as_posix(),
        ],
    )
    assert result.exit_code == 0, result.output
    (labels,) = seen["train_labels"]
    vid = labels.videos[0]
    assert Path(vid.filename).as_posix() == new.as_posix()
    assert vid.backend is None and vid.open_backend
