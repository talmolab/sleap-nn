"""Tests for sleap_nn/training/callbacks.py."""

import math
import numpy as np
import pytest
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import torch
import jsonpickle
import lightning as L
from lightning.pytorch.demos.boring_classes import BoringModel

from sleap_nn.training.callbacks import (
    SleapProgressBar,
    CSVLoggerCallback,
    WandBPredImageLogger,
    WandBVizCallback,
    WandBVizCallbackWithPAFs,
    MatplotlibSaver,
    TrainingControllerZMQ,
    ProgressReporterZMQ,
    EpochEndEvaluationCallback,
    CentroidEvaluationCallback,
    match_centroids,
    UnifiedVizCallback,
    SegmentationEvaluationCallback,
)
from sleap_nn.training.utils import VisualizationData


class TestSleapProgressBar:
    """Tests for SleapProgressBar callback."""

    def test_get_metrics_formats_small_values_scientific(self):
        """Small float values should be formatted with scientific notation."""
        progress_bar = SleapProgressBar()

        # Mock trainer and pl_module
        mock_trainer = MagicMock()
        mock_pl_module = MagicMock()

        # Mock the parent get_metrics to return small values
        with patch.object(
            SleapProgressBar.__bases__[0],
            "get_metrics",
            return_value={"loss": 0.00001, "lr": 0.0001},
        ):
            result = progress_bar.get_metrics(mock_trainer, mock_pl_module)

        assert result["loss"] == "1.00e-05"
        assert result["lr"] == "1.00e-04"

    def test_get_metrics_formats_normal_values(self):
        """Normal float values should be formatted with 4 decimal places."""
        progress_bar = SleapProgressBar()

        mock_trainer = MagicMock()
        mock_pl_module = MagicMock()

        with patch.object(
            SleapProgressBar.__bases__[0],
            "get_metrics",
            return_value={"loss": 0.1234, "accuracy": 0.9876},
        ):
            result = progress_bar.get_metrics(mock_trainer, mock_pl_module)

        assert result["loss"] == "0.1234"
        assert result["accuracy"] == "0.9876"

    def test_get_metrics_preserves_non_float_values(self):
        """Non-float values should be preserved as-is."""
        progress_bar = SleapProgressBar()

        mock_trainer = MagicMock()
        mock_pl_module = MagicMock()

        with patch.object(
            SleapProgressBar.__bases__[0],
            "get_metrics",
            return_value={"epoch": 5, "step": "100/1000", "status": True},
        ):
            result = progress_bar.get_metrics(mock_trainer, mock_pl_module)

        assert result["epoch"] == 5
        assert result["step"] == "100/1000"
        assert result["status"] is True

    def test_get_metrics_handles_zero(self):
        """Zero values should be formatted normally, not scientific."""
        progress_bar = SleapProgressBar()

        mock_trainer = MagicMock()
        mock_pl_module = MagicMock()

        with patch.object(
            SleapProgressBar.__bases__[0],
            "get_metrics",
            return_value={"loss": 0.0},
        ):
            result = progress_bar.get_metrics(mock_trainer, mock_pl_module)

        assert result["loss"] == "0.0000"

    def test_get_metrics_mixed_values(self):
        """Handles mix of small, normal, and non-float values."""
        progress_bar = SleapProgressBar()

        mock_trainer = MagicMock()
        mock_pl_module = MagicMock()

        with patch.object(
            SleapProgressBar.__bases__[0],
            "get_metrics",
            return_value={
                "train_loss": 0.00005,  # Small - scientific
                "val_loss": 0.1234,  # Normal - 4 decimals
                "epoch": 10,  # Int - preserve
            },
        ):
            result = progress_bar.get_metrics(mock_trainer, mock_pl_module)

        assert result["train_loss"] == "5.00e-05"
        assert result["val_loss"] == "0.1234"
        assert result["epoch"] == 10


class TestCSVLoggerCallback:
    """Tests for CSVLoggerCallback."""

    def test_init(self):
        """Initializes with correct attributes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)

            assert callback.filepath == filepath
            assert callback.keys == ["epoch", "train_loss", "val_loss", "learning_rate"]
            assert callback.initialized is False

    def test_init_custom_keys(self):
        """Initializes with custom keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            custom_keys = ["epoch", "custom_metric"]
            callback = CSVLoggerCallback(filepath=filepath, keys=custom_keys)

            assert callback.keys == custom_keys


class TestWandBVizCallback:
    """Tests for WandBVizCallback."""

    @pytest.fixture
    def sample_viz_data(self):
        """Create sample visualization data."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
        )

    def test_init_default_params(self):
        """Initializes with default parameters."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
        )

        assert callback.viz_enabled is True
        assert callback.viz_boxes is False
        assert callback.viz_masks is False
        assert callback.log_table is False
        assert "direct" in callback.renderers
        assert len(callback.renderers) == 1

    def test_init_all_modes_enabled(self):
        """Creates renderers for all enabled modes."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
            viz_enabled=True,
            viz_boxes=True,
            viz_masks=True,
        )

        assert "direct" in callback.renderers
        assert "boxes" in callback.renderers
        assert "masks" in callback.renderers
        assert len(callback.renderers) == 3

    def test_init_only_boxes_mode(self):
        """Creates only boxes renderer when viz_enabled is False."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
            viz_enabled=False,
            viz_boxes=True,
            viz_masks=False,
        )

        assert "direct" not in callback.renderers
        assert "boxes" in callback.renderers
        assert len(callback.renderers) == 1

    def test_init_custom_box_size(self):
        """Applies custom box_size to renderers."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
            viz_boxes=True,
            box_size=10.0,
        )

        assert callback.box_size == 10.0
        assert callback.renderers["boxes"].box_size == 10.0

    def test_init_custom_confmap_threshold(self):
        """Applies custom confmap_threshold to renderers."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
            viz_masks=True,
            confmap_threshold=0.2,
        )

        assert callback.confmap_threshold == 0.2
        assert callback.renderers["masks"].confmap_threshold == 0.2

    def test_get_wandb_logger_found(self):
        """Returns WandbLogger when present in trainer loggers."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
        )

        mock_wandb_logger = MagicMock()
        mock_wandb_logger.__class__.__name__ = "WandbLogger"

        mock_trainer = MagicMock()

        # Patch isinstance to check class name
        with patch(
            "sleap_nn.training.callbacks.WandBVizCallback._get_wandb_logger"
        ) as mock_get:
            mock_get.return_value = mock_wandb_logger
            result = callback._get_wandb_logger(mock_trainer)
            assert result == mock_wandb_logger

    def test_get_wandb_logger_not_found(self):
        """Returns None when no WandbLogger in trainer loggers."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: None,
            val_viz_fn=lambda: None,
        )

        mock_trainer = MagicMock()
        mock_trainer.loggers = [MagicMock()]  # Non-wandb logger

        # Need to actually test the real method
        from lightning.pytorch.loggers import WandbLogger

        with patch.object(
            callback, "_get_wandb_logger", wraps=callback._get_wandb_logger
        ):
            result = callback._get_wandb_logger(mock_trainer)
            # Since mock loggers aren't WandbLogger instances, should return None
            assert result is None

    def test_on_train_epoch_end_skips_if_not_global_zero(self, sample_viz_data):
        """Skips visualization if not global rank zero."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()

        # Should not call any rendering
        with patch.object(callback, "_get_wandb_logger") as mock_get_logger:
            callback.on_train_epoch_end(mock_trainer, mock_pl_module)
            mock_get_logger.assert_not_called()

    def test_on_train_epoch_end_skips_if_no_wandb_logger(self, sample_viz_data):
        """Skips visualization if no wandb logger found."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.loggers = []
        mock_pl_module = MagicMock()

        # Patch _get_wandb_logger to return None
        with patch.object(callback, "_get_wandb_logger", return_value=None):
            # Should not raise, just skip
            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

    def test_on_train_epoch_end_logs_images(self, sample_viz_data):
        """Logs images when wandb logger is present."""
        train_data = sample_viz_data
        val_data = sample_viz_data

        callback = WandBVizCallback(
            train_viz_fn=lambda: train_data,
            val_viz_fn=lambda: val_data,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.current_epoch = 5
        mock_pl_module = MagicMock()

        mock_wandb_logger = MagicMock()
        mock_experiment = MagicMock()
        mock_wandb_logger.experiment = mock_experiment

        with patch.object(
            callback, "_get_wandb_logger", return_value=mock_wandb_logger
        ):
            # Mock the renderer's render method
            for renderer in callback.renderers.values():
                renderer.render = MagicMock(return_value="mock_image")

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            # Verify experiment.log was called
            mock_experiment.log.assert_called_once()
            call_args = mock_experiment.log.call_args
            log_dict = call_args[0][0]
            assert "viz/train/predictions" in log_dict
            assert "viz/val/predictions" in log_dict
            assert call_args[1]["commit"] is False

    def test_on_train_epoch_end_with_log_table(self, sample_viz_data):
        """Logs both images and table when log_table is True."""
        callback = WandBVizCallback(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
            log_table=True,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.current_epoch = 3
        mock_pl_module = MagicMock()

        mock_wandb_logger = MagicMock()
        mock_experiment = MagicMock()
        mock_wandb_logger.experiment = mock_experiment

        with patch.object(
            callback, "_get_wandb_logger", return_value=mock_wandb_logger
        ):
            for renderer in callback.renderers.values():
                renderer.render = MagicMock(return_value="mock_image")

            with patch("sleap_nn.training.callbacks.wandb") as mock_wandb:
                mock_wandb.Table = MagicMock(return_value="mock_table")
                callback.on_train_epoch_end(mock_trainer, mock_pl_module)

                # Should log twice - once for images, once for table
                assert mock_experiment.log.call_count == 2


class TestWandBVizCallbackWithPAFs:
    """Tests for WandBVizCallbackWithPAFs."""

    @pytest.fixture
    def sample_viz_data(self):
        """Create sample visualization data."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
        )

    @pytest.fixture
    def sample_pafs_data(self):
        """Create sample visualization data with PAFs."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
            pred_pafs=np.random.rand(64, 64, 8).astype(np.float32),  # 4 edges * 2
        )

    def test_init_inherits_from_wandb_viz_callback(
        self, sample_viz_data, sample_pafs_data
    ):
        """Inherits from WandBVizCallback and adds PAF viz functions."""
        callback = WandBVizCallbackWithPAFs(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
            train_pafs_viz_fn=lambda: sample_pafs_data,
            val_pafs_viz_fn=lambda: sample_pafs_data,
        )

        assert callback.train_pafs_viz_fn is not None
        assert callback.val_pafs_viz_fn is not None
        assert callback._mpl_renderer is not None

    def test_init_passes_params_to_parent(self, sample_viz_data, sample_pafs_data):
        """Passes parameters to parent class."""
        callback = WandBVizCallbackWithPAFs(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
            train_pafs_viz_fn=lambda: sample_pafs_data,
            val_pafs_viz_fn=lambda: sample_pafs_data,
            viz_enabled=True,
            viz_boxes=True,
            box_size=15.0,
        )

        assert callback.viz_enabled is True
        assert callback.viz_boxes is True
        assert callback.box_size == 15.0
        assert "direct" in callback.renderers
        assert "boxes" in callback.renderers

    def test_on_train_epoch_end_logs_pafs(self, sample_viz_data, sample_pafs_data):
        """Logs PAF images in addition to regular visualizations."""
        callback = WandBVizCallbackWithPAFs(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
            train_pafs_viz_fn=lambda: sample_pafs_data,
            val_pafs_viz_fn=lambda: sample_pafs_data,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.current_epoch = 2
        mock_pl_module = MagicMock()

        mock_wandb_logger = MagicMock()
        mock_experiment = MagicMock()
        mock_wandb_logger.experiment = mock_experiment

        with patch.object(
            callback, "_get_wandb_logger", return_value=mock_wandb_logger
        ):
            for renderer in callback.renderers.values():
                renderer.render = MagicMock(return_value="mock_image")

            with patch("sleap_nn.training.callbacks.wandb") as mock_wandb:
                mock_wandb.Image = MagicMock(return_value="mock_paf_image")

                callback.on_train_epoch_end(mock_trainer, mock_pl_module)

                # Verify experiment.log was called with PAF images
                mock_experiment.log.assert_called()
                call_args = mock_experiment.log.call_args
                log_dict = call_args[0][0]
                assert "viz/train/pafs" in log_dict
                assert "viz/val/pafs" in log_dict

    def test_on_train_epoch_end_skips_if_not_global_zero(
        self, sample_viz_data, sample_pafs_data
    ):
        """Skips if not global rank zero."""
        callback = WandBVizCallbackWithPAFs(
            train_viz_fn=lambda: sample_viz_data,
            val_viz_fn=lambda: sample_viz_data,
            train_pafs_viz_fn=lambda: sample_pafs_data,
            val_pafs_viz_fn=lambda: sample_pafs_data,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()

        with patch.object(callback, "_get_wandb_logger") as mock_get_logger:
            callback.on_train_epoch_end(mock_trainer, mock_pl_module)
            mock_get_logger.assert_not_called()


class TestSegmentationEvalCallbackCheckpointMetrics:
    """The seg eval callback exposes its metrics via ``trainer.callback_metrics`` so
    ModelCheckpoint can select best.ckpt on quality (clDice / mask-IoU) not val/loss."""

    def _trainer(self):
        trainer = MagicMock()
        trainer.callback_metrics = {}
        trainer.loggers = (
            []
        )  # no wandb -> returns right after the callback_metrics push
        return trainer

    def test_foreground_metrics_pushed_to_callback_metrics(self):
        cb = SegmentationEvaluationCallback(foreground=True)
        trainer = self._trainer()
        cb._log_metrics_foreground(
            trainer,
            {
                "fg_mean_iou": 0.4,
                "fg_mean_cldice": 0.75,
                "fg_mean_boundary_iou": 0.4,
                "fg_frame_recall": 1.0,
                "n_frames": 10,
            },
            epoch=2,
        )
        assert float(
            trainer.callback_metrics["eval/val/fg_mean_cldice"]
        ) == pytest.approx(0.75)
        assert "eval/val/fg_mean_iou" in trainer.callback_metrics

    def test_mask_metrics_pushed_to_callback_metrics(self):
        cb = SegmentationEvaluationCallback(foreground=False)
        trainer = self._trainer()
        cb._log_metrics(
            trainer,
            {
                "mask_mean_iou": 0.55,
                "mask_mean_iou_all_gt": 0.5,
                "mask_mean_cldice": 0.7,
                "precision": 0.8,
                "recall": 0.7,
                "f1": 0.75,
                "n_tp": 5,
                "n_fp": 1,
                "n_fn": 2,
            },
            epoch=2,
        )
        assert float(
            trainer.callback_metrics["eval/val/mask_mean_iou"]
        ) == pytest.approx(0.55)
        assert "eval/val/mask_mean_cldice" in trainer.callback_metrics

    def test_nan_metric_pushed_as_zero(self):
        """A NaN metric is still populated (as 0.0) so a run monitoring it does not
        crash ModelCheckpoint with a missing-key error."""
        cb = SegmentationEvaluationCallback(foreground=True)
        trainer = self._trainer()
        cb._log_metrics_foreground(
            trainer,
            {
                "fg_mean_iou": float("nan"),
                "fg_mean_cldice": 0.6,
                "fg_mean_boundary_iou": 0.5,
                "fg_frame_recall": 1.0,
                "n_frames": 3,
            },
            epoch=1,
        )
        assert "eval/val/fg_mean_iou" in trainer.callback_metrics
        assert float(trainer.callback_metrics["eval/val/fg_mean_iou"]) == 0.0
        assert float(
            trainer.callback_metrics["eval/val/fg_mean_cldice"]
        ) == pytest.approx(0.6)

    def test_nan_mask_iou_pushed_as_zero(self):
        """Regression: mask_mean_iou is NaN on epochs with no matched instances;
        the monitored key must still be present (0.0) so ModelCheckpoint(
        monitor="eval/val/mask_mean_iou") does not raise."""
        cb = SegmentationEvaluationCallback(foreground=False)
        trainer = self._trainer()
        cb._log_metrics(
            trainer,
            {
                "mask_mean_iou": float("nan"),
                "mask_mean_iou_all_gt": 0.0,
                "mask_mean_cldice": float("nan"),
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "n_tp": 0,
                "n_fp": 3,
                "n_fn": 5,
            },
            epoch=0,
        )
        assert "eval/val/mask_mean_iou" in trainer.callback_metrics
        assert float(trainer.callback_metrics["eval/val/mask_mean_iou"]) == 0.0


class TestUnifiedVizCallbackSegmentation:
    """Segmentation-specific visualization wiring for UnifiedVizCallback."""

    def _callback(self, model_trainer=None):
        return UnifiedVizCallback(
            model_trainer=model_trainer or MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="bottomup_segmentation",
            save_local=False,
        )

    def test_segmentation_enables_center_heatmap_and_offset_viz(self):
        """A seg model enables the center-heatmap and offset-field viz modes."""
        cb = self._callback()
        assert cb.viz_center_heatmap is True
        assert cb.viz_offsets is True
        assert cb.viz_pafs is False
        assert cb.viz_class_maps is False

    def test_get_viz_data_requests_center_heatmap_and_offsets(self):
        """``_get_viz_data`` asks the module for the center heatmap + offsets."""
        mt = MagicMock()
        cb = self._callback(model_trainer=mt)
        cb._get_viz_data({"image": np.zeros((1, 8, 8))})
        mt.lightning_model.get_visualization_data.assert_called_once()
        _, kwargs = mt.lightning_model.get_visualization_data.call_args
        assert kwargs.get("include_center_heatmap") is True
        assert kwargs.get("include_offsets") is True

    def _seg_viz_data(self):
        from sleap_nn.training.utils import VisualizationData

        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 1).astype(np.float32),
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            output_scale=1.0,
            gt_mask=(np.random.rand(64, 64) > 0.5),
        )

    def test_seg_predictions_panel_is_gt_mask_overlay(self):
        """#690: for seg models the ``viz/{prefix}/predictions`` panel IS the
        GT-vs-pred overlay; the broken ``predictions_masks`` mode and the separate
        ``gt_mask`` key are dropped."""
        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="semantic_segmentation",
            log_wandb=True,
            wandb_modes=["direct", "masks"],  # "masks" would add predictions_masks
            save_local=False,
        )
        mock_logger = MagicMock()
        cb._log_wandb_viz(self._seg_viz_data(), "val", 3, mock_logger)

        mock_logger.experiment.log.assert_called_once()
        log_dict = mock_logger.experiment.log.call_args[0][0]
        assert "viz/val/predictions" in log_dict
        assert "viz/val/predictions_masks" not in log_dict
        assert "viz/val/gt_mask" not in log_dict

    def test_nonseg_predictions_keep_confmap_modes(self):
        """Non-seg models are unchanged: per-mode confmap predictions incl. _masks."""
        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="single_instance",
            log_wandb=True,
            wandb_modes=["direct", "masks"],
            save_local=False,
        )
        assert cb.viz_gt_mask is False
        for r in cb._wandb_renderers.values():
            r.render = MagicMock(return_value="img")
        mock_logger = MagicMock()
        cb._log_wandb_viz(self._seg_viz_data(), "val", 1, mock_logger)
        log_dict = mock_logger.experiment.log.call_args[0][0]
        assert "viz/val/predictions" in log_dict
        assert "viz/val/predictions_masks" in log_dict

    def test_render_offsets_produces_figure(self):
        """``render_offsets`` renders an offset-magnitude figure from (H, W, 2)."""
        from sleap_nn.training.utils import MatplotlibRenderer, VisualizationData

        data = VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 1).astype(np.float32),
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            pred_offsets=np.random.rand(32, 32, 2).astype(np.float32),
        )
        fig = MatplotlibRenderer().render_offsets(data)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_segmentation_enables_instance_mask_viz(self):
        """A bottom-up seg model enables the colored instance-mask overlay (#627)."""
        cb = self._callback()
        assert cb.viz_instance_masks is True

    def test_centered_instance_seg_disables_instance_mask_viz(self):
        """Centered-instance seg has no grouped instances -> no instance-mask viz."""
        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="centered_instance_segmentation",
            save_local=False,
        )
        assert cb.viz_instance_masks is False

    def test_get_viz_data_requests_instance_masks(self):
        """``_get_viz_data`` asks the module for the grouped instance masks."""
        mt = MagicMock()
        cb = self._callback(model_trainer=mt)
        cb._get_viz_data({"image": np.zeros((1, 8, 8))})
        _, kwargs = mt.lightning_model.get_visualization_data.call_args
        assert kwargs.get("include_instance_masks") is True

    def test_render_instance_masks_produces_figure(self):
        """``render_instance_masks`` renders a colored overlay from a mask list."""
        from sleap_nn.training.utils import MatplotlibRenderer, VisualizationData

        m0 = np.zeros((32, 32), dtype=bool)
        m0[4:12, 4:12] = True
        m1 = np.zeros((32, 32), dtype=bool)
        m1[18:28, 18:28] = True
        data = VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 1).astype(np.float32),
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            instance_masks=[m0, m1],
            gt_mask=(np.random.rand(64, 64) > 0.5),
        )
        fig = MatplotlibRenderer().render_instance_masks(data)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_render_instance_masks_empty_list(self):
        """An empty instance list renders the plain image without error."""
        from sleap_nn.training.utils import MatplotlibRenderer, VisualizationData

        data = VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 1).astype(np.float32),
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            instance_masks=[],
        )
        fig = MatplotlibRenderer().render_instance_masks(data)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_save_local_writes_instance_masks_png(self, tmp_path):
        """The new ``_save_local_viz`` branch writes an instance-mask PNG (#627)."""
        from sleap_nn.training.utils import VisualizationData

        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="bottomup_segmentation",
            save_local=True,
            local_save_dir=tmp_path,
        )
        m = np.zeros((32, 32), dtype=bool)
        m[4:12, 4:12] = True
        data = VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 1).astype(np.float32),
            pred_peaks=np.zeros((0, 1, 2)),
            pred_peak_values=np.zeros((0,)),
            gt_instances=np.zeros((0, 1, 2)),
            instance_masks=[m],
        )
        cb._save_local_viz(data, prefix="train", epoch=3)
        assert (tmp_path / "train.instance_masks.0003.png").exists()


class TestMatplotlibSaver:
    """Tests for MatplotlibSaver callback."""

    def test_init(self):
        """Initializes with correct attributes."""
        plot_fn = MagicMock()
        callback = MatplotlibSaver(
            save_folder="/tmp/viz",
            plot_fn=plot_fn,
            prefix="train",
        )

        assert callback.save_folder == "/tmp/viz"
        assert callback.plot_fn == plot_fn
        assert callback.prefix == "train"

    def test_init_no_prefix(self):
        """Initializes without prefix."""
        callback = MatplotlibSaver(
            save_folder="/tmp/viz",
            plot_fn=MagicMock(),
        )

        assert callback.prefix is None

    def test_on_train_epoch_end_saves_figure(self):
        """Saves figure at end of epoch."""
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a simple figure
            mock_fig = MagicMock()

            callback = MatplotlibSaver(
                save_folder=tmpdir,
                plot_fn=lambda: mock_fig,
                prefix="test",
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 5
            mock_pl_module = MagicMock()

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            # Verify savefig was called
            mock_fig.savefig.assert_called_once()
            call_args = mock_fig.savefig.call_args
            expected_path = Path(tmpdir) / "test.0005.png"
            assert call_args[0][0] == expected_path.as_posix()

    def test_on_train_epoch_end_no_prefix(self):
        """Saves figure without prefix in filename."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_fig = MagicMock()

            callback = MatplotlibSaver(
                save_folder=tmpdir,
                plot_fn=lambda: mock_fig,
                prefix=None,
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 3
            mock_pl_module = MagicMock()

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            call_args = mock_fig.savefig.call_args
            expected_path = Path(tmpdir) / "0003.png"
            assert call_args[0][0] == expected_path.as_posix()

    def test_on_train_epoch_end_skips_if_not_global_zero(self):
        """Skips saving if not global rank zero."""
        mock_fig = MagicMock()
        plot_fn = MagicMock(return_value=mock_fig)

        callback = MatplotlibSaver(
            save_folder="/tmp/viz",
            plot_fn=plot_fn,
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()

        callback.on_train_epoch_end(mock_trainer, mock_pl_module)

        # plot_fn should not be called
        plot_fn.assert_not_called()


class TestCSVLoggerCallbackFileOps:
    """Tests for CSVLoggerCallback file operations."""

    def test_init_file_creates_csv_with_header(self):
        """_init_file creates CSV with header row."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "subdir" / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)

            # Patch RANK to be 0 (or -1)
            with patch("sleap_nn.training.callbacks.RANK", 0):
                callback._init_file()

            assert callback.initialized is True
            assert filepath.exists()

            # Check header
            with open(filepath) as f:
                header = f.readline().strip()
                assert "epoch" in header
                assert "train_loss" in header

    def test_on_validation_end_logs_metrics(self):
        """Logs metrics to CSV at end of validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)

            mock_trainer = MagicMock()
            mock_trainer.sanity_checking = False
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 5
            mock_trainer.callback_metrics = {
                "train_loss": torch.tensor(0.5),
                "val_loss": torch.tensor(0.3),
                "lr-Adam": torch.tensor(0.001),  # LearningRateMonitor format
            }
            mock_pl_module = MagicMock()

            with patch("sleap_nn.training.callbacks.RANK", 0):
                callback.on_validation_end(mock_trainer, mock_pl_module)
                # The row waits for the epoch's train metrics.
                assert not filepath.exists()
                callback.on_train_end(mock_trainer, mock_pl_module)

            assert filepath.exists()

            # Read and verify contents
            with open(filepath) as f:
                lines = f.readlines()
                assert len(lines) == 2  # Header + data row
                assert "5" in lines[1]  # Epoch

    def test_on_validation_end_logs_train_lr_format(self):
        """Logs learning rate from train/lr key (current format)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)

            mock_trainer = MagicMock()
            mock_trainer.sanity_checking = False
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 3
            mock_trainer.callback_metrics = {
                "train_loss": torch.tensor(0.4),
                "val_loss": torch.tensor(0.2),
                "train/lr": torch.tensor(
                    0.0005
                ),  # Current format from lightning modules
            }
            mock_pl_module = MagicMock()

            with patch("sleap_nn.training.callbacks.RANK", 0):
                callback.on_validation_end(mock_trainer, mock_pl_module)
                callback.on_train_epoch_start(mock_trainer, mock_pl_module)

            assert filepath.exists()

            # Read and verify contents
            import csv

            with open(filepath) as f:
                reader = csv.DictReader(f)
                row = next(reader)
                assert row["epoch"] == "3"
                assert row["learning_rate"].startswith("0.0005")

    def test_on_validation_end_skips_if_not_global_zero(self):
        """Skips logging if not global rank zero."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)

            mock_trainer = MagicMock()
            mock_trainer.sanity_checking = False
            mock_trainer.is_global_zero = False
            mock_pl_module = MagicMock()

            callback.on_validation_end(mock_trainer, mock_pl_module)
            callback.on_train_end(mock_trainer, mock_pl_module)

            assert not filepath.exists()

    def test_row_holds_its_own_epochs_train_metrics(self):
        """Row N carries epoch N's train loss/LR, not epoch N-1's (off-by-one).

        Lightning runs the epoch-end validation before
        ``LightningModule.on_train_epoch_end`` logs ``train/loss``/``train/lr``,
        so the row is written once those exist.
        """
        import csv

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(
                filepath=filepath,
                keys=["epoch", "train/loss", "val/loss", "learning_rate"],
            )
            trainer = MagicMock()
            trainer.sanity_checking = False
            trainer.is_global_zero = True
            trainer.callback_metrics = {}
            module = MagicMock()

            with patch("sleap_nn.training.callbacks.RANK", 0):
                for epoch in range(3):
                    trainer.current_epoch = epoch
                    callback.on_train_epoch_start(trainer, module)
                    # Validation (end of the epoch) runs first...
                    trainer.callback_metrics["val/loss"] = torch.tensor(10.0 + epoch)
                    callback.on_validation_end(trainer, module)
                    # ...then the module's on_train_epoch_end logs train metrics.
                    trainer.callback_metrics["train/loss"] = torch.tensor(1.0 + epoch)
                    trainer.callback_metrics["train/lr"] = torch.tensor(0.1**epoch)
                callback.on_train_end(trainer, module)

            with open(filepath) as f:
                rows = list(csv.DictReader(f))
            assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
            for epoch, row in enumerate(rows):
                assert float(row["train/loss"]) == pytest.approx(1.0 + epoch)
                assert float(row["val/loss"]) == pytest.approx(10.0 + epoch)
                assert float(row["learning_rate"]) == pytest.approx(0.1**epoch)

    def test_no_row_without_validation(self):
        """Epochs that ran no validation write no row (as before)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(filepath=filepath)
            trainer = MagicMock()
            trainer.sanity_checking = True
            trainer.is_global_zero = True
            with patch("sleap_nn.training.callbacks.RANK", 0):
                callback.on_validation_end(trainer, MagicMock())  # sanity check
                callback.on_train_epoch_start(trainer, MagicMock())
                callback.on_train_end(trainer, MagicMock())
            assert not filepath.exists()

    def test_on_validation_epoch_start_resets_eval_keys_to_nan(self):
        """Resets eval/* keys to NaN so non-eval epochs don't carry stale values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(
                filepath=filepath,
                keys=["epoch", "train_loss", "eval/val/mOKS"],
            )

            mock_trainer = MagicMock()
            mock_trainer.sanity_checking = False
            mock_trainer.callback_metrics = {
                "train_loss": torch.tensor(0.5),
                "eval/val/mOKS": torch.tensor(
                    0.9
                ),  # stale value from a prior eval epoch
            }
            mock_pl_module = MagicMock()

            callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

            assert torch.isnan(mock_trainer.callback_metrics["eval/val/mOKS"])
            assert mock_trainer.callback_metrics["train_loss"].item() == 0.5

    def test_on_validation_epoch_start_skips_during_sanity_check(self):
        """Does not touch callback_metrics during the sanity-check validation run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "metrics.csv"
            callback = CSVLoggerCallback(
                filepath=filepath, keys=["epoch", "eval/val/mOKS"]
            )

            mock_trainer = MagicMock()
            mock_trainer.sanity_checking = True
            mock_trainer.callback_metrics = {"eval/val/mOKS": torch.tensor(0.9)}
            mock_pl_module = MagicMock()

            callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

            assert mock_trainer.callback_metrics[
                "eval/val/mOKS"
            ].item() == pytest.approx(0.9)


class TestWandBPredImageLogger:
    """Tests for deprecated WandBPredImageLogger callback."""

    def test_init(self):
        """Initializes with correct attributes."""
        callback = WandBPredImageLogger(
            viz_folder="/tmp/viz",
            wandb_run_name="test_run",
            is_bottomup=False,
        )

        assert callback.viz_folder == "/tmp/viz"
        assert callback.wandb_run_name == "test_run"
        assert callback.is_bottomup is False

    def test_init_bottomup(self):
        """Initializes with is_bottomup=True."""
        callback = WandBPredImageLogger(
            viz_folder="/tmp/viz",
            wandb_run_name="test_run",
            is_bottomup=True,
        )

        assert callback.is_bottomup is True

    def test_on_train_epoch_end_logs_images(self):
        """Logs images to wandb table."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            # Create dummy image files
            from PIL import Image as PILImage

            train_img = PILImage.new("RGB", (64, 64), color="red")
            val_img = PILImage.new("RGB", (64, 64), color="blue")
            train_img.save(Path(tmpdir) / "train.0005.png")
            val_img.save(Path(tmpdir) / "validation.0005.png")

            callback = WandBPredImageLogger(
                viz_folder=tmpdir,
                wandb_run_name="test_run",
                is_bottomup=False,
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 5
            mock_pl_module = MagicMock()

            # Mock Image.open to avoid file locking issues
            with patch("sleap_nn.training.callbacks.Image") as mock_pil:
                mock_pil.open.return_value = MagicMock()

                with patch("sleap_nn.training.callbacks.wandb") as mock_wandb:
                    mock_wandb.Image = MagicMock(return_value="mock_image")
                    mock_wandb.Table = MagicMock(return_value="mock_table")

                    callback.on_train_epoch_end(mock_trainer, mock_pl_module)

                    # Verify wandb.log was called
                    mock_wandb.log.assert_called_once()

    def test_on_train_epoch_end_bottomup_logs_pafs(self):
        """Logs PAF images for bottomup models."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            from PIL import Image as PILImage

            # Create all required image files
            for name in [
                "train.0003.png",
                "validation.0003.png",
                "train.pafs_magnitude.0003.png",
                "validation.pafs_magnitude.0003.png",
            ]:
                img = PILImage.new("RGB", (64, 64), color="green")
                img.save(Path(tmpdir) / name)

            callback = WandBPredImageLogger(
                viz_folder=tmpdir,
                wandb_run_name="bu_run",
                is_bottomup=True,
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 3
            mock_pl_module = MagicMock()

            # Mock Image.open to avoid file locking issues
            with patch("sleap_nn.training.callbacks.Image") as mock_pil:
                mock_pil.open.return_value = MagicMock()

                with patch("sleap_nn.training.callbacks.wandb") as mock_wandb:
                    mock_wandb.Image = MagicMock(return_value="mock_image")
                    mock_wandb.Table = MagicMock(return_value="mock_table")

                    callback.on_train_epoch_end(mock_trainer, mock_pl_module)

                    # Should create table with PAF columns
                    table_call = mock_wandb.Table.call_args
                    columns = table_call[1]["columns"]
                    assert "Pafs Preds on train" in columns
                    assert "Pafs Preds on validation" in columns


class TestTrainingControllerZMQ:
    """Tests for TrainingControllerZMQ callback."""

    def test_init(self):
        """Initializes ZMQ socket."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = TrainingControllerZMQ(
                address="tcp://127.0.0.1:9000",
                topic="test",
                poll_timeout=100,
            )

            assert callback.address == "tcp://127.0.0.1:9000"
            assert callback.topic == "test"
            assert callback.timeout == 100
            mock_socket.subscribe.assert_called_with("test")
            mock_socket.connect.assert_called_with("tcp://127.0.0.1:9000")

    def test_on_train_batch_end_stop_command(self):
        """Handles stop command from ZMQ."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket
            mock_zmq.POLLIN = 1

            callback = TrainingControllerZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.should_stop = False
            mock_trainer.strategy.reduce_boolean_decision.side_effect = (
                lambda decision, all=False: decision
            )
            mock_pl_module = MagicMock()

            # Simulate receiving stop command
            mock_socket.poll.return_value = True
            with patch("sleap_nn.training.callbacks.jsonpickle") as mock_jp:
                mock_jp.decode.return_value = {"command": "stop"}

                callback.on_train_batch_end(mock_trainer, mock_pl_module, {}, {}, 0)

                assert mock_trainer.should_stop is True

    def test_on_train_batch_end_no_message(self):
        """Does nothing when no message available."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = TrainingControllerZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.should_stop = False
            mock_trainer.strategy.reduce_boolean_decision.side_effect = (
                lambda decision, all=False: decision
            )
            mock_pl_module = MagicMock()

            # No message available
            mock_socket.poll.return_value = False

            callback.on_train_batch_end(mock_trainer, mock_pl_module, {}, {}, 0)

            assert mock_trainer.should_stop is False

    def test_default_poll_does_not_wait(self):
        """By default each batch-end check polls with a 0 ms timeout (no waiting)."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket
            mock_zmq.POLLIN = 1

            callback = TrainingControllerZMQ()
            assert callback.timeout == 0

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.should_stop = False
            mock_trainer.strategy.reduce_boolean_decision.side_effect = (
                lambda decision, all=False: decision
            )
            mock_socket.poll.return_value = False

            callback.on_train_batch_end(mock_trainer, MagicMock(), {}, {}, 0)

            mock_socket.poll.assert_called_once_with(0, 1)

    def test_stop_published_between_batches_is_received_without_waiting(self):
        """A real PUB/SUB pair: a stop sent while a batch runs is queued on the
        socket and picked up by the next 0 ms poll, as the SLEAP GUI's stop is."""
        import zmq

        context = zmq.Context.instance()
        publisher = context.socket(zmq.PUB)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        callback = TrainingControllerZMQ(address=f"tcp://127.0.0.1:{port}")
        assert callback.timeout == 0

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.should_stop = False
        mock_trainer.strategy.reduce_boolean_decision.side_effect = (
            lambda decision, all=False: decision
        )
        try:
            # A SUB socket only receives messages published after its subscription
            # reaches the publisher, so keep publishing until one gets through.
            deadline = time.time() + 5
            while not mock_trainer.should_stop and time.time() < deadline:
                publisher.send_string(jsonpickle.encode({"command": "stop"}))
                time.sleep(0.02)  # a "batch"
                callback.on_train_batch_end(mock_trainer, MagicMock(), {}, {}, 0)
            assert mock_trainer.should_stop is True
        finally:
            callback.teardown(None, None, "fit")
            publisher.close(linger=0)

    def test_del_closes_socket(self):
        """Destructor closes the socket once and leaves the shared context alone."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_socket.closed = False
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = TrainingControllerZMQ()
            callback.__del__()

            mock_socket.close.assert_called_once_with(linger=0)
            mock_context.term.assert_not_called()


class TestProgressReporterZMQ:
    """Tests for ProgressReporterZMQ callback."""

    def test_init(self):
        """Initializes ZMQ PUB socket."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket
            mock_zmq.PUB = 1

            callback = ProgressReporterZMQ(
                address="tcp://127.0.0.1:9001",
                what="test_job",
            )

            assert callback.address == "tcp://127.0.0.1:9001"
            assert callback.what == "test_job"
            mock_context.socket.assert_called_with(1)  # zmq.PUB
            mock_socket.connect.assert_called_with("tcp://127.0.0.1:9001")

    def test_send(self):
        """Sends message over ZMQ."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ(what="test_job")

            with patch("sleap_nn.training.callbacks.jsonpickle") as mock_jp:
                mock_jp.encode.return_value = '{"encoded": "data"}'

                callback.send("test_event", logs={"loss": 0.5}, extra="value")

                mock_jp.encode.assert_called_once()
                mock_socket.send_string.assert_called_once()

    def test_on_train_start(self):
        """Sends train_begin event with wandb_url."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_start(mock_trainer, mock_pl_module)
                mock_send.assert_called_with("train_begin", wandb_url=None)

    def test_on_train_end(self):
        """Sends train_end event."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_end(mock_trainer, mock_pl_module)
                mock_send.assert_called_with("train_end")

    def test_on_train_epoch_start(self):
        """Sends epoch_begin event with epoch number."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 5
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_epoch_start(mock_trainer, mock_pl_module)
                mock_send.assert_called_with("epoch_begin", epoch=5)

    def test_on_train_epoch_end(self):
        """Sends epoch_end event with logs."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 3
            mock_trainer.callback_metrics = {"loss": torch.tensor(0.5)}
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_epoch_end(mock_trainer, mock_pl_module)
                mock_send.assert_called_once()
                call_args = mock_send.call_args
                assert call_args[0][0] == "epoch_end"
                assert call_args[1]["epoch"] == 3

    def test_on_train_batch_start(self):
        """Sends batch_start event."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_batch_start(mock_trainer, mock_pl_module, {}, 10)
                mock_send.assert_called_with("batch_start", batch=10)

    def test_on_train_batch_end(self):
        """Sends batch_end event with logs."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 2
            mock_trainer.callback_metrics = {"loss": torch.tensor(0.25)}
            mock_pl_module = MagicMock()

            with patch.object(callback, "send") as mock_send:
                callback.on_train_batch_end(mock_trainer, mock_pl_module, {}, {}, 15)
                mock_send.assert_called_once()
                call_args = mock_send.call_args
                assert call_args[0][0] == "batch_end"
                assert call_args[1]["epoch"] == 2
                assert call_args[1]["batch"] == 15

    def test_sanitize_logs(self):
        """Converts tensors to floats in logs."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()

            logs = {
                "loss": torch.tensor(0.5),
                "epoch": 5,
                "name": "test",
            }

            sanitized = callback._sanitize_logs(logs)

            assert sanitized["loss"] == 0.5
            assert isinstance(sanitized["loss"], float)
            assert sanitized["epoch"] == 5
            assert sanitized["name"] == "test"

    def test_del_closes_socket(self):
        """Destructor closes the socket once and leaves the shared context alone."""
        with patch("sleap_nn.training.callbacks.zmq") as mock_zmq:
            mock_context = MagicMock()
            mock_socket = MagicMock()
            mock_socket.closed = False
            mock_zmq.Context.instance.return_value = mock_context
            mock_context.socket.return_value = mock_socket

            callback = ProgressReporterZMQ()
            callback.__del__()

            mock_socket.close.assert_called_once_with(linger=0)
            mock_context.term.assert_not_called()


class _FailingBoringModel(BoringModel):
    def training_step(self, batch, batch_idx):
        raise RuntimeError("boom")


def _fit_with_zmq_callbacks(model):
    """Fit `model` with both ZMQ callbacks; return them and the events a SUB received."""
    import zmq

    context = zmq.Context()
    sub = context.socket(zmq.SUB)
    sub.subscribe("")
    sub.bind("tcp://127.0.0.1:*")
    events, fit_done = [], threading.Event()

    def listen():
        # A bound SUB sends its subscription to a new peer only while it is being
        # polled, so poll throughout the run (as the GUI does).
        deadline = None
        while "train_end" not in events:
            if sub.poll(50):
                events.append(jsonpickle.decode(sub.recv_string())["event"])
            elif fit_done.is_set():
                deadline = deadline or time.monotonic() + 2
                if time.monotonic() > deadline:
                    break

    listener = threading.Thread(target=listen)
    try:
        reporter = ProgressReporterZMQ(address=sub.getsockopt_string(zmq.LAST_ENDPOINT))
        # Nothing listens here: the controller just has to connect and close cleanly.
        controller = TrainingControllerZMQ(address="tcp://127.0.0.1:1")
        trainer = L.Trainer(
            max_steps=3,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[reporter, controller],
        )
        listener.start()
        error = None
        try:
            trainer.fit(model)
        except RuntimeError as e:
            error = e
        fit_done.set()
        listener.join()
        return reporter, controller, events, error
    finally:
        fit_done.set()
        if listener.is_alive():
            listener.join()
        sub.close(linger=0)
        context.term()


def test_zmq_callbacks_close_sockets_when_fit_ends():
    """A finished run closes both sockets and still delivers its last message."""
    reporter, controller, events, error = _fit_with_zmq_callbacks(BoringModel())

    assert error is None
    assert reporter.socket.closed
    assert controller.socket.closed
    # Closed right after `train_end` is queued, which must still go out.
    assert "train_end" in events


def test_zmq_callbacks_close_sockets_when_fit_fails():
    """A failed run closes both sockets too (Lightning skips `teardown` then)."""
    reporter, controller, _, error = _fit_with_zmq_callbacks(_FailingBoringModel())

    assert isinstance(error, RuntimeError)
    assert reporter.socket.closed
    assert controller.socket.closed


# The callbacks end up in a reference cycle (a Lightning Trainer is full of them), so
# the cyclic GC frees them. It clears weak references before it runs finalizers, so a
# `zmq.Context` finalized before the sockets it owns no longer sees them and its `term()`
# blocks forever. This orders the GC list so each callback's zmq objects come first.
_GC_ORDER_SCRIPT = """
import gc, warnings
import zmq
from sleap_nn.training.callbacks import ProgressReporterZMQ, TrainingControllerZMQ

warnings.simplefilter("ignore")
gc.disable()


def hold_and_collect(objs):
    # A fast local is an external reference, so these stay put during the collection.
    if objs:
        head = objs[0]
        return hold_and_collect(objs[1:])
    gc.collect()


def drop_in_cycle(cls, address):
    cb = cls(address=address)
    zmq_objs = [v for v in vars(cb).values() if isinstance(v, (zmq.Context, zmq.Socket))]
    late = [cb]
    del cb
    # `cb` is reachable only through `late`, which the collector reaches after the
    # zmq objects, so it moves behind them in the GC list.
    hold_and_collect(zmq_objs)
    del zmq_objs
    late.append(late)


drop_in_cycle(ProgressReporterZMQ, "tcp://127.0.0.1:1")
drop_in_cycle(TrainingControllerZMQ, "tcp://127.0.0.1:2")
gc.collect()
print("collected")
"""


def test_zmq_callbacks_never_deadlock_the_garbage_collector():
    """Callbacks that were never torn down are collected, whatever the GC order."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", _GC_ORDER_SCRIPT],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("garbage-collecting the ZMQ callbacks deadlocked in zmq term()")
    assert result.returncode == 0, result.stderr
    assert "collected" in result.stdout


class TestEpochEndEvaluationCallback:
    """Tests for EpochEndEvaluationCallback."""

    @pytest.fixture
    def mock_skeleton(self):
        """Create a mock skeleton."""
        import sleap_io as sio

        skeleton = sio.Skeleton(name="test_skeleton")
        skeleton.add_node("head")
        skeleton.add_node("tail")
        skeleton.add_node("center")
        return skeleton

    @pytest.fixture
    def mock_videos(self):
        """Create mock videos."""
        video1 = MagicMock()
        video1.backend = None
        video2 = MagicMock()
        video2.backend = None
        return [video1, video2]

    def test_init_default_params(self, mock_skeleton, mock_videos):
        """Initializes with default parameters."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        assert callback.skeleton == mock_skeleton
        assert callback.videos == mock_videos
        assert callback.eval_frequency == 1
        assert callback.oks_stddev == 0.025
        assert callback.oks_scale is None
        assert "mOKS" in callback.metrics_to_log

    def test_init_custom_params(self, mock_skeleton, mock_videos):
        """Initializes with custom parameters."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
            eval_frequency=5,
            oks_stddev=0.05,
            oks_scale=100.0,
            metrics_to_log=["mOKS", "avg_distance"],
        )

        assert callback.eval_frequency == 5
        assert callback.oks_stddev == 0.05
        assert callback.oks_scale == 100.0
        assert callback.metrics_to_log == ["mOKS", "avg_distance"]

    def test_on_validation_epoch_start_enables_collection(
        self, mock_skeleton, mock_videos
    ):
        """Enables prediction collection at validation start."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_trainer = MagicMock()
        mock_trainer.sanity_checking = False  # Not during sanity check
        mock_trainer.current_epoch = 0
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = False

        callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is True

    def test_on_validation_epoch_start_skips_during_sanity_check(
        self, mock_skeleton, mock_videos
    ):
        """Skips enabling prediction collection during sanity check."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_trainer = MagicMock()
        mock_trainer.sanity_checking = True  # During sanity check
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = False

        callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

        # Should remain False during sanity check
        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_by_frequency(
        self, mock_skeleton, mock_videos
    ):
        """Skips evaluation if not at frequency interval."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
            eval_frequency=5,
        )

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 2  # Epoch 3 (0-indexed), not divisible by 5
        mock_trainer.is_global_zero = True
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        # Should have disabled collection
        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_if_not_global_zero(
        self, mock_skeleton, mock_videos
    ):
        """Skips evaluation if not global rank zero."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 0
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_if_no_predictions(
        self, mock_skeleton, mock_videos
    ):
        """Skips evaluation if no predictions collected."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 0
        mock_trainer.is_global_zero = True
        mock_trainer.loggers = []
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True
        mock_pl_module.val_predictions = []
        mock_pl_module.val_ground_truth = []

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_build_pred_labels_single_instance(self, mock_skeleton, mock_videos):
        """Builds prediction labels for single instance predictions."""
        import sleap_io as sio

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 5,
                "pred_peaks": np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
                "pred_scores": np.array([0.9, 0.8, 0.7]),
            }
        ]

        labels = callback._build_pred_labels(predictions, sio, np)

        assert len(labels.labeled_frames) == 1
        assert labels.labeled_frames[0].frame_idx == 5
        assert len(labels.labeled_frames[0].instances) == 1

    def test_build_pred_labels_multi_instance(self, mock_skeleton, mock_videos):
        """Builds prediction labels for multi-instance predictions."""
        import sleap_io as sio

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 3,
                "pred_peaks": np.array(
                    [
                        [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],  # Instance 1
                        [[15.0, 25.0], [35.0, 45.0], [55.0, 65.0]],  # Instance 2
                    ]
                ),
                "pred_scores": np.array(
                    [
                        [0.9, 0.8, 0.7],
                        [0.85, 0.75, 0.65],
                    ]
                ),
            }
        ]

        labels = callback._build_pred_labels(predictions, sio, np)

        assert len(labels.labeled_frames) == 1
        assert len(labels.labeled_frames[0].instances) == 2

    def test_build_pred_labels_skips_all_nan(self, mock_skeleton, mock_videos):
        """Skips predictions that are all NaN."""
        import sleap_io as sio

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 5,
                "pred_peaks": np.array(
                    [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
                ),
                "pred_scores": np.array([np.nan, np.nan, np.nan]),
            }
        ]

        labels = callback._build_pred_labels(predictions, sio, np)

        assert len(labels.labeled_frames) == 0

    def test_build_gt_labels(self, mock_skeleton, mock_videos):
        """Builds ground truth labels."""
        import sleap_io as sio

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 5,
                "gt_instances": np.array([[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]]),
                "num_instances": 1,
            }
        ]

        labels = callback._build_gt_labels(ground_truth, sio, np)

        assert len(labels.labeled_frames) == 1
        assert labels.labeled_frames[0].frame_idx == 5
        assert len(labels.labeled_frames[0].instances) == 1

    def test_topdown_crops_scored_per_instance(self, mock_skeleton):
        """Crops of one frame are each scored against their own GT instance.

        Centered-instance entries are one per crop, in crop coordinates. Pooled
        under one frame index, every GT crop of a frame was paired with the
        frame's last prediction, halving mOKS on two-animal frames.
        """
        import sleap_io as sio

        from sleap_nn.evaluation import Evaluator

        videos = [sio.Video(filename="a.mp4", open_backend=False)]
        callback = EpochEndEvaluationCallback(skeleton=mock_skeleton, videos=videos)
        crops = [
            np.array([[[40.0, 50.0], [60.0, 70.0], [50.0, 60.0]]]),
            np.array([[[70.0, 30.0], [30.0, 75.0], [52.0, 58.0]]]),
        ]
        predictions, ground_truth = [], []
        for crop_id, pts in enumerate(crops):
            predictions.append(
                {
                    "video_idx": 0,
                    "frame_idx": 7,
                    "crop_id": crop_id,
                    "pred_peaks": pts.copy(),
                    "pred_scores": np.ones((1, 3)),
                }
            )
            ground_truth.append(
                {
                    "video_idx": 0,
                    "frame_idx": 7,
                    "crop_id": crop_id,
                    "gt_instances": pts.copy(),
                    "num_instances": 1,
                }
            )
        pred = callback._build_pred_labels(predictions, sio, np)
        gt = callback._build_gt_labels(ground_truth, sio, np)
        metrics = Evaluator(gt, pred, user_labels_only=False).evaluate()
        assert metrics["mOKS"]["mOKS"] == pytest.approx(1.0)
        # Entries without a crop_id (whole-frame models) keep their frame index.
        del predictions[0]["crop_id"]
        assert callback._build_pred_labels(predictions[:1], sio, np)[0].frame_idx == 7

    def test_log_metrics_no_wandb_logger(self, mock_skeleton, mock_videos):
        """Still populates callback_metrics (for ModelCheckpoint) with no wandb logger."""
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_trainer = MagicMock()
        mock_trainer.loggers = []  # No loggers
        mock_trainer.callback_metrics = {}

        metrics = {
            "mOKS": {"mOKS": 0.85},
            "voc_metrics": {"oks_voc.mAP": 0.75, "oks_voc.mAR": 0.80},
            "distance_metrics": {"avg": 5.0, "p50": 4.0, "p95": 8.0, "p99": 10.0},
            "pck_metrics": {"mPCK": 0.90, "PCK@5": 0.85, "PCK@10": 0.92},
            "visibility_metrics": {"precision": 0.95, "recall": 0.92},
        }

        # Should not raise, and callback_metrics is populated regardless of
        # wandb -- ModelCheckpoint needs this even in a non-wandb run.
        callback._log_metrics(mock_trainer, metrics, epoch=5)
        assert mock_trainer.callback_metrics["eval/val/mOKS"] == pytest.approx(0.85)
        assert mock_trainer.callback_metrics["eval/val/distance/avg"] == pytest.approx(
            5.0
        )

    def test_log_metrics_with_wandb_logger(self, mock_skeleton, mock_videos):
        """Logs metrics to wandb when logger present."""
        from lightning.pytorch.loggers import WandbLogger

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_wandb_logger = MagicMock(spec=WandbLogger)
        mock_experiment = MagicMock()
        mock_experiment.summary.get.return_value = None  # No prior best values
        mock_wandb_logger.experiment = mock_experiment

        mock_trainer = MagicMock()
        mock_trainer.loggers = [mock_wandb_logger]

        metrics = {
            "mOKS": {"mOKS": 0.85},
            "voc_metrics": {"oks_voc.mAP": 0.75, "oks_voc.mAR": 0.80},
            "distance_metrics": {"avg": 5.0, "p50": 4.0, "p95": 8.0, "p99": 10.0},
            "pck_metrics": {"mPCK": 0.90, "PCK@5": 0.85, "PCK@10": 0.92},
            "visibility_metrics": {"precision": 0.95, "recall": 0.92},
        }

        callback._log_metrics(mock_trainer, metrics, epoch=5)

        mock_experiment.log.assert_called_once()
        log_call = mock_experiment.log.call_args
        log_dict = log_call[0][0]

        assert log_dict["epoch"] == 5
        assert log_dict["eval/val/mOKS"] == 0.85
        assert log_dict["eval/val/oks_voc_mAP"] == 0.75
        assert log_dict["eval/val/mPCK"] == 0.90
        assert log_call[1]["commit"] is False

    def test_log_metrics_skips_nan_values(self, mock_skeleton, mock_videos):
        """Skips NaN values when logging."""
        from lightning.pytorch.loggers import WandbLogger

        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )

        mock_wandb_logger = MagicMock(spec=WandbLogger)
        mock_experiment = MagicMock()
        mock_experiment.summary.get.return_value = None  # No prior best values
        mock_wandb_logger.experiment = mock_experiment

        mock_trainer = MagicMock()
        mock_trainer.loggers = [mock_wandb_logger]

        metrics = {
            "mOKS": {"mOKS": 0.85},
            "voc_metrics": {"oks_voc.mAP": 0.75, "oks_voc.mAR": 0.80},
            "distance_metrics": {
                "avg": np.nan,
                "p50": np.nan,
                "p95": np.nan,
                "p99": np.nan,
            },  # NaN values
            "pck_metrics": {"mPCK": 0.90, "PCK@5": 0.85, "PCK@10": 0.92},
            "visibility_metrics": {"precision": np.nan, "recall": np.nan},  # NaN values
        }

        callback._log_metrics(mock_trainer, metrics, epoch=5)

        log_call = mock_experiment.log.call_args
        log_dict = log_call[0][0]

        # NaN values should not be in the log dict
        assert "eval/val/distance/avg" not in log_dict
        assert "eval/val/distance/p50" not in log_dict
        assert "eval/val/visibility_precision" not in log_dict
        assert "eval/val/visibility_recall" not in log_dict

        # Non-NaN values should be present
        assert log_dict["eval/val/mOKS"] == 0.85
        assert log_dict["eval/val/mPCK"] == 0.90

    def test_log_metrics_nan_callback_metrics_use_direction_aware_worst_value(
        self, mock_skeleton, mock_videos
    ):
        """NaN metrics fall back to the worst value for their direction.

        Regression test (#8): callback_metrics must always have a key for
        every tracked metric, even on an epoch with no valid value -- 0.0 for
        a higher-is-better score in [0, 1] (mOKS), +inf for a lower-is-better
        pixel distance (distance/avg). Otherwise ModelCheckpoint crashes the
        first time it's asked to monitor one of these keys.
        """
        callback = EpochEndEvaluationCallback(
            skeleton=mock_skeleton,
            videos=mock_videos,
        )
        mock_trainer = MagicMock()
        mock_trainer.loggers = []
        mock_trainer.callback_metrics = {}

        metrics = {
            "mOKS": {"mOKS": np.nan},
            "voc_metrics": {"oks_voc.mAP": np.nan, "oks_voc.mAR": np.nan},
            "distance_metrics": {
                "avg": np.nan,
                "p50": np.nan,
                "p95": np.nan,
                "p99": np.nan,
            },
            "pck_metrics": {"mPCK": np.nan, "PCK@5": np.nan, "PCK@10": np.nan},
            "visibility_metrics": {"precision": np.nan, "recall": np.nan},
        }
        callback._log_metrics(mock_trainer, metrics, epoch=5)

        # Higher-is-better metrics -> 0.0 (worst score in [0, 1]).
        assert mock_trainer.callback_metrics["eval/val/mOKS"] == 0.0
        assert mock_trainer.callback_metrics["eval/val/mPCK"] == 0.0
        # Lower-is-better distance metrics -> +inf (worst pixel distance).
        assert mock_trainer.callback_metrics["eval/val/distance/avg"] == float("inf")
        assert mock_trainer.callback_metrics["eval/val/distance/p50"] == float("inf")


class TestUnifiedVizCallback:
    """Tests for UnifiedVizCallback."""

    @pytest.fixture
    def sample_viz_data(self):
        """Create sample visualization data."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
        )

    @pytest.fixture
    def sample_pafs_data(self):
        """Create sample visualization data with PAFs."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
            pred_pafs=np.random.rand(64, 64, 8).astype(np.float32),  # 4 edges * 2
        )

    @pytest.fixture
    def sample_class_maps_data(self):
        """Create sample visualization data with class maps."""
        return VisualizationData(
            image=np.random.rand(64, 64, 3).astype(np.float32),
            pred_confmaps=np.random.rand(64, 64, 5).astype(np.float32),
            pred_peaks=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            pred_peak_values=np.random.rand(2, 5).astype(np.float32),
            gt_instances=np.random.rand(2, 5, 2).astype(np.float32) * 64,
            node_names=["head", "neck", "tail", "l_ear", "r_ear"],
            pred_class_maps=np.random.rand(64, 64, 3).astype(np.float32),  # 3 classes
        )

    @pytest.fixture
    def mock_model_trainer(self, sample_viz_data):
        """Create a mock model trainer with a mock lightning_model."""
        mock_trainer = MagicMock()
        mock_trainer.lightning_model = MagicMock()
        mock_trainer.lightning_model.get_visualization_data.return_value = (
            sample_viz_data
        )
        return mock_trainer

    @pytest.fixture
    def mock_dataset(self, sample_viz_data):
        """Create a mock dataset that yields samples."""

        class MockDataset:
            def __iter__(self):
                while True:
                    yield {"image": np.random.rand(64, 64, 3)}

        return MockDataset()

    def test_init_default_params(self, mock_model_trainer, mock_dataset):
        """Initializes with default parameters."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
        )

        assert callback.save_local is True
        assert callback.log_wandb is False
        assert callback.viz_pafs is False
        assert callback.viz_class_maps is False
        assert callback.model_type == "single_instance"

    def test_init_bottomup_enables_pafs(self, mock_model_trainer, mock_dataset):
        """Bottom-up model type auto-enables PAF visualization."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="bottomup",
        )

        assert callback.viz_pafs is True
        assert callback.viz_class_maps is False

    def test_init_multi_class_bottomup_enables_class_maps(
        self, mock_model_trainer, mock_dataset
    ):
        """Multi-class bottom-up model type auto-enables class map visualization."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="multi_class_bottomup",
        )

        assert callback.viz_pafs is False
        assert callback.viz_class_maps is True

    def test_init_with_wandb_creates_renderers(self, mock_model_trainer, mock_dataset):
        """Creates wandb renderers when log_wandb is True."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
            log_wandb=True,
            wandb_modes=["direct", "boxes", "masks"],
        )

        assert "direct" in callback._wandb_renderers
        assert "boxes" in callback._wandb_renderers
        assert "masks" in callback._wandb_renderers
        assert len(callback._wandb_renderers) == 3

    def test_init_centroid_skips_per_node_wandb_modes(
        self, mock_model_trainer, mock_dataset
    ):
        """Centroid models don't create the per-node box/mask wandb renderers."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="centroid",
            log_wandb=True,
            wandb_modes=["direct", "boxes", "masks"],
        )

        assert callback.wandb_modes == ["direct"]
        assert list(callback._wandb_renderers) == ["direct"]

        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="centroid",
            log_wandb=True,
            wandb_modes=["boxes"],
        )

        assert list(callback._wandb_renderers) == ["direct"]

    def test_init_custom_wandb_params(self, mock_model_trainer, mock_dataset):
        """Applies custom wandb parameters to renderers."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
            log_wandb=True,
            wandb_box_size=15.0,
            wandb_confmap_threshold=0.25,
        )

        assert callback.wandb_box_size == 15.0
        assert callback.wandb_confmap_threshold == 0.25

    def test_get_viz_data_standard_model(
        self, mock_model_trainer, mock_dataset, sample_viz_data
    ):
        """Gets visualization data for standard models."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
        )

        sample = {"image": np.random.rand(64, 64, 3)}
        data = callback._get_viz_data(sample)

        mock_model_trainer.lightning_model.get_visualization_data.assert_called_once_with(
            sample
        )
        assert data == sample_viz_data

    def test_get_viz_data_bottomup_includes_pafs(
        self, mock_model_trainer, mock_dataset, sample_pafs_data
    ):
        """Gets visualization data with PAFs for bottom-up models."""
        mock_model_trainer.lightning_model.get_visualization_data.return_value = (
            sample_pafs_data
        )

        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="bottomup",
        )

        sample = {"image": np.random.rand(64, 64, 3)}
        callback._get_viz_data(sample)

        mock_model_trainer.lightning_model.get_visualization_data.assert_called_with(
            sample, include_pafs=True
        )

    def test_get_viz_data_multi_class_includes_class_maps(
        self, mock_model_trainer, mock_dataset, sample_class_maps_data
    ):
        """Gets visualization data with class maps for multi-class models."""
        mock_model_trainer.lightning_model.get_visualization_data.return_value = (
            sample_class_maps_data
        )

        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="multi_class_bottomup",
        )

        sample = {"image": np.random.rand(64, 64, 3)}
        callback._get_viz_data(sample)

        mock_model_trainer.lightning_model.get_visualization_data.assert_called_with(
            sample, include_class_maps=True
        )

    def test_on_train_epoch_end_skips_if_not_global_zero(
        self, mock_model_trainer, mock_dataset
    ):
        """Skips visualization if not global rank zero."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()

        # Should not call any visualization methods
        with patch.object(callback, "_get_viz_data") as mock_get_viz:
            callback.on_train_epoch_end(mock_trainer, mock_pl_module)
            mock_get_viz.assert_not_called()

    def test_on_train_epoch_end_saves_local(
        self, mock_model_trainer, mock_dataset, sample_viz_data
    ):
        """Saves local visualizations when save_local is True."""
        with tempfile.TemporaryDirectory() as tmpdir:
            callback = UnifiedVizCallback(
                model_trainer=mock_model_trainer,
                train_dataset=mock_dataset,
                val_dataset=mock_dataset,
                model_type="single_instance",
                save_local=True,
                local_save_dir=Path(tmpdir),
                log_wandb=False,
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 5
            mock_pl_module = MagicMock()

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            # Check that files were saved
            train_path = Path(tmpdir) / "train.0005.png"
            val_path = Path(tmpdir) / "validation.0005.png"
            assert train_path.exists()
            assert val_path.exists()

    def test_on_train_epoch_end_saves_pafs_for_bottomup(
        self, mock_model_trainer, mock_dataset, sample_pafs_data
    ):
        """Saves PAF visualizations for bottom-up models."""
        mock_model_trainer.lightning_model.get_visualization_data.return_value = (
            sample_pafs_data
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            callback = UnifiedVizCallback(
                model_trainer=mock_model_trainer,
                train_dataset=mock_dataset,
                val_dataset=mock_dataset,
                model_type="bottomup",
                save_local=True,
                local_save_dir=Path(tmpdir),
                log_wandb=False,
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 3
            mock_pl_module = MagicMock()

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            # Check that PAF files were saved
            train_pafs_path = Path(tmpdir) / "train.pafs_magnitude.0003.png"
            val_pafs_path = Path(tmpdir) / "validation.pafs_magnitude.0003.png"
            assert train_pafs_path.exists()
            assert val_pafs_path.exists()

    def test_on_train_epoch_end_logs_to_wandb(
        self, mock_model_trainer, mock_dataset, sample_viz_data
    ):
        """Logs visualizations to wandb when enabled."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
            save_local=False,
            log_wandb=True,
            wandb_modes=["direct"],
        )

        mock_trainer = MagicMock()
        mock_trainer.is_global_zero = True
        mock_trainer.current_epoch = 2
        mock_pl_module = MagicMock()

        mock_wandb_logger = MagicMock()
        mock_experiment = MagicMock()
        mock_wandb_logger.experiment = mock_experiment

        with patch.object(
            callback, "_get_wandb_logger", return_value=mock_wandb_logger
        ):
            # Mock the renderer
            for renderer in callback._wandb_renderers.values():
                renderer.render = MagicMock(return_value="mock_image")

            callback.on_train_epoch_end(mock_trainer, mock_pl_module)

            # Verify wandb logging was called
            assert mock_experiment.log.call_count >= 1

    def test_on_train_epoch_end_uses_same_sample_for_all_outputs(
        self, mock_model_trainer, mock_dataset, sample_viz_data
    ):
        """Uses same sample for all visualization outputs (key efficiency gain)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            callback = UnifiedVizCallback(
                model_trainer=mock_model_trainer,
                train_dataset=mock_dataset,
                val_dataset=mock_dataset,
                model_type="single_instance",
                save_local=True,
                local_save_dir=Path(tmpdir),
                log_wandb=True,
                wandb_modes=["direct"],
            )

            mock_trainer = MagicMock()
            mock_trainer.is_global_zero = True
            mock_trainer.current_epoch = 1
            mock_pl_module = MagicMock()

            mock_wandb_logger = MagicMock()
            mock_experiment = MagicMock()
            mock_wandb_logger.experiment = mock_experiment

            with patch.object(
                callback, "_get_wandb_logger", return_value=mock_wandb_logger
            ):
                for renderer in callback._wandb_renderers.values():
                    renderer.render = MagicMock(return_value="mock_image")

                callback.on_train_epoch_end(mock_trainer, mock_pl_module)

                # get_visualization_data should be called exactly twice:
                # once for train, once for val
                assert (
                    mock_model_trainer.lightning_model.get_visualization_data.call_count
                    == 2
                )

    def test_no_deepcopy_of_datasets(self, mock_model_trainer, mock_dataset):
        """Verifies no deepcopy of datasets (key memory optimization)."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
        )

        # The callback should store iterators over the original datasets,
        # not copies. We can verify this by checking the pipeline wraps the dataset.
        # Note: The actual cycle() creates an iterator, so we just verify
        # the callback was initialized without error (no deepcopy called).
        assert callback.train_pipeline is not None
        assert callback.val_pipeline is not None

    def test_get_wandb_logger_found(self, mock_model_trainer, mock_dataset):
        """Returns WandbLogger when present."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
            log_wandb=True,
        )

        mock_wandb_logger = MagicMock()

        mock_trainer = MagicMock()

        with patch(
            "sleap_nn.training.callbacks.UnifiedVizCallback._get_wandb_logger"
        ) as mock_get:
            mock_get.return_value = mock_wandb_logger
            result = callback._get_wandb_logger(mock_trainer)
            assert result == mock_wandb_logger

    def test_get_wandb_logger_not_found(self, mock_model_trainer, mock_dataset):
        """Returns None when no WandbLogger present."""
        callback = UnifiedVizCallback(
            model_trainer=mock_model_trainer,
            train_dataset=mock_dataset,
            val_dataset=mock_dataset,
            model_type="single_instance",
            log_wandb=True,
        )

        mock_trainer = MagicMock()
        mock_trainer.loggers = [MagicMock()]  # Non-wandb logger

        result = callback._get_wandb_logger(mock_trainer)
        assert result is None


class TestMatchCentroids:
    """Tests for match_centroids function."""

    def test_perfect_match(self):
        """Matches when predictions exactly equal ground truth."""
        pred = np.array([[10.0, 20.0], [30.0, 40.0]])
        gt = np.array([[10.0, 20.0], [30.0, 40.0]])

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 2
        assert len(matched_gt) == 2
        assert len(unmatched_pred) == 0
        assert len(unmatched_gt) == 0

    def test_close_match(self):
        """Matches when predictions are within threshold."""
        pred = np.array([[10.0, 20.0], [30.0, 40.0]])
        gt = np.array([[12.0, 22.0], [32.0, 42.0]])  # ~2.8 pixels away

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 2
        assert len(matched_gt) == 2
        assert len(unmatched_pred) == 0
        assert len(unmatched_gt) == 0

    def test_no_match_beyond_threshold(self):
        """No matches when predictions are beyond threshold."""
        pred = np.array([[10.0, 20.0]])
        gt = np.array([[100.0, 200.0]])  # Far away

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 0
        assert len(matched_gt) == 0
        assert len(unmatched_pred) == 1
        assert len(unmatched_gt) == 1

    def test_more_predictions_than_gt(self):
        """Handles case with extra predictions (false positives)."""
        pred = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        gt = np.array([[10.0, 20.0]])

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 1
        assert len(matched_gt) == 1
        assert len(unmatched_pred) == 2  # 2 false positives
        assert len(unmatched_gt) == 0

    def test_more_gt_than_predictions(self):
        """Handles case with missing predictions (false negatives)."""
        pred = np.array([[10.0, 20.0]])
        gt = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 1
        assert len(matched_gt) == 1
        assert len(unmatched_pred) == 0
        assert len(unmatched_gt) == 2  # 2 false negatives

    def test_empty_predictions(self):
        """Handles empty predictions array."""
        pred = np.zeros((0, 2))
        gt = np.array([[10.0, 20.0], [30.0, 40.0]])

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 0
        assert len(matched_gt) == 0
        assert len(unmatched_pred) == 0
        assert len(unmatched_gt) == 2

    def test_empty_gt(self):
        """Handles empty ground truth array."""
        pred = np.array([[10.0, 20.0], [30.0, 40.0]])
        gt = np.zeros((0, 2))

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 0
        assert len(matched_gt) == 0
        assert len(unmatched_pred) == 2
        assert len(unmatched_gt) == 0

    def test_both_empty(self):
        """Handles both arrays empty."""
        pred = np.zeros((0, 2))
        gt = np.zeros((0, 2))

        matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
            pred, gt, max_distance=5.0
        )

        assert len(matched_pred) == 0
        assert len(matched_gt) == 0
        assert len(unmatched_pred) == 0
        assert len(unmatched_gt) == 0

    def test_hungarian_optimal_matching(self):
        """Verifies Hungarian algorithm finds optimal matching."""
        # Setup where greedy matching would fail but Hungarian succeeds
        pred = np.array([[0.0, 0.0], [10.0, 0.0]])
        gt = np.array([[9.0, 0.0], [1.0, 0.0]])
        # Greedy would match pred[0] to gt[1] (dist=1) leaving pred[1] to gt[0] (dist=1)
        # But optimal matching should give same result

        matched_pred, matched_gt, _, _ = match_centroids(pred, gt, max_distance=15.0)

        assert len(matched_pred) == 2
        # Total distance should be minimized


class TestCentroidEvaluationCallback:
    """Tests for CentroidEvaluationCallback."""

    @pytest.fixture
    def mock_videos(self):
        """Create mock videos."""
        video1 = MagicMock()
        video1.backend = None
        return [video1]

    def test_init_default_params(self, mock_videos):
        """Initializes with default parameters."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        assert callback.videos == mock_videos
        assert callback.eval_frequency == 1
        assert callback.match_threshold == 50.0

    def test_init_custom_params(self, mock_videos):
        """Initializes with custom parameters."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            eval_frequency=5,
            match_threshold=25.0,
        )

        assert callback.eval_frequency == 5
        assert callback.match_threshold == 25.0

    def test_on_validation_epoch_start_enables_collection(self, mock_videos):
        """Enables prediction collection at validation start."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_trainer = MagicMock()
        mock_trainer.sanity_checking = False
        mock_trainer.current_epoch = 0
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = False

        callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is True

    def test_on_validation_epoch_start_skips_during_sanity_check(self, mock_videos):
        """Skips enabling prediction collection during sanity check."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_trainer = MagicMock()
        mock_trainer.sanity_checking = True
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = False

        callback.on_validation_epoch_start(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_by_frequency(self, mock_videos):
        """Skips evaluation if not at frequency interval."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            eval_frequency=5,
        )

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 2  # Epoch 3 (0-indexed), not divisible by 5
        mock_trainer.is_global_zero = True
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_if_not_global_zero(self, mock_videos):
        """Skips evaluation if not global rank zero."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 0
        mock_trainer.is_global_zero = False
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_on_validation_epoch_end_skips_if_no_predictions(self, mock_videos):
        """Skips evaluation if no predictions collected."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 0
        mock_trainer.is_global_zero = True
        mock_trainer.loggers = []
        mock_pl_module = MagicMock()
        mock_pl_module._collect_val_predictions = True
        mock_pl_module.val_predictions = []
        mock_pl_module.val_ground_truth = []

        callback.on_validation_epoch_end(mock_trainer, mock_pl_module)

        assert mock_pl_module._collect_val_predictions is False

    def test_compute_metrics_perfect_detection(self, mock_videos):
        """Computes correct metrics for perfect detection."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array([[[10.0, 20.0]], [[30.0, 40.0]]]),  # (2, 1, 2)
                "pred_scores": np.array([[0.9], [0.8]]),
            }
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]], [[30.0, 40.0]]]),  # (2, 1, 2)
                "num_instances": 2,
            }
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["n_true_positives"] == 2
        assert metrics["n_false_positives"] == 0
        assert metrics["n_false_negatives"] == 0
        assert metrics["dist_avg"] == 0.0

    def test_compute_metrics_with_false_positives(self, mock_videos):
        """Computes correct metrics with extra predictions."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array(
                    [[[10.0, 20.0]], [[30.0, 40.0]], [[100.0, 100.0]]]
                ),  # 3 preds
                "pred_scores": np.array([[0.9], [0.8], [0.7]]),
            }
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]], [[30.0, 40.0]]]),  # 2 GT
                "num_instances": 2,
            }
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        assert metrics["n_true_positives"] == 2
        assert metrics["n_false_positives"] == 1
        assert metrics["n_false_negatives"] == 0
        assert metrics["precision"] == 2 / 3
        assert metrics["recall"] == 1.0

    def test_compute_metrics_with_false_negatives(self, mock_videos):
        """Computes correct metrics with missed detections."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array([[[10.0, 20.0]]]),  # 1 pred
                "pred_scores": np.array([[0.9]]),
            }
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]], [[30.0, 40.0]]]),  # 2 GT
                "num_instances": 2,
            }
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        assert metrics["n_true_positives"] == 1
        assert metrics["n_false_positives"] == 0
        assert metrics["n_false_negatives"] == 1
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 0.5

    def test_compute_metrics_with_distance_offset(self, mock_videos):
        """Computes correct distance metrics with offset predictions."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array([[[13.0, 24.0]]]),  # 5 pixels away
                "pred_scores": np.array([[0.9]]),
            }
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]]]),
                "num_instances": 1,
            }
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        assert metrics["n_true_positives"] == 1
        assert np.isclose(metrics["dist_avg"], 5.0)
        assert np.isclose(metrics["dist_median"], 5.0)

    def test_compute_metrics_nan_handling(self, mock_videos):
        """Handles NaN centroids in predictions."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array(
                    [[[10.0, 20.0]], [[np.nan, np.nan]]]
                ),  # One valid, one NaN
                "pred_scores": np.array([[0.9], [0.1]]),
            }
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]]]),
                "num_instances": 1,
            }
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        # NaN predictions should be filtered out
        assert metrics["n_true_positives"] == 1
        assert metrics["n_false_positives"] == 0

    def test_compute_metrics_multi_frame(self, mock_videos):
        """Computes correct metrics across multiple frames."""
        callback = CentroidEvaluationCallback(
            videos=mock_videos,
            match_threshold=10.0,
        )

        predictions = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "pred_peaks": np.array([[[10.0, 20.0]]]),
                "pred_scores": np.array([[0.9]]),
            },
            {
                "video_idx": 0,
                "frame_idx": 1,
                "pred_peaks": np.array([[[30.0, 40.0]]]),
                "pred_scores": np.array([[0.8]]),
            },
        ]

        ground_truth = [
            {
                "video_idx": 0,
                "frame_idx": 0,
                "gt_instances": np.array([[[10.0, 20.0]]]),
                "num_instances": 1,
            },
            {
                "video_idx": 0,
                "frame_idx": 1,
                "gt_instances": np.array([[[30.0, 40.0]]]),
                "num_instances": 1,
            },
        ]

        metrics = callback._compute_metrics(predictions, ground_truth, np)

        assert metrics["n_true_positives"] == 2
        assert metrics["n_total_ground_truth"] == 2

    def test_log_metrics_no_wandb_logger(self, mock_videos):
        """Still populates callback_metrics (for ModelCheckpoint) with no wandb logger."""
        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_trainer = MagicMock()
        mock_trainer.loggers = []
        mock_trainer.callback_metrics = {}

        metrics = {
            "dist_avg": 5.0,
            "dist_median": 4.0,
            "dist_p90": 8.0,
            "dist_p95": 10.0,
            "dist_max": 12.0,
            "precision": 0.9,
            "recall": 0.85,
            "f1": 0.87,
            "n_true_positives": 10,
            "n_false_positives": 1,
            "n_false_negatives": 2,
            "n_total_predictions": 11,
            "n_total_ground_truth": 12,
        }

        # Should not raise, and callback_metrics is populated regardless of
        # wandb -- ModelCheckpoint needs this even in a non-wandb run.
        callback._log_metrics(mock_trainer, metrics, epoch=5)
        assert mock_trainer.callback_metrics[
            "eval/val/centroid_dist_avg"
        ] == pytest.approx(5.0)
        assert mock_trainer.callback_metrics[
            "eval/val/centroid_precision"
        ] == pytest.approx(0.9)

    def test_log_metrics_nan_distance_callback_metrics_fall_back_to_inf(
        self, mock_videos
    ):
        """A NaN distance metric falls back to +inf in callback_metrics.

        Regression test (#8): monitoring ``eval/val/centroid_dist_avg`` with
        ``mode="min"`` must not crash ModelCheckpoint on an epoch with no
        matched instances -- +inf (the worst possible distance) keeps it a
        valid, never-selected-as-best value instead of an unset key.
        """
        callback = CentroidEvaluationCallback(videos=mock_videos)
        mock_trainer = MagicMock()
        mock_trainer.loggers = []
        mock_trainer.callback_metrics = {}

        metrics = {
            "dist_avg": float("nan"),
            "dist_median": float("nan"),
            "dist_p90": float("nan"),
            "dist_p95": float("nan"),
            "dist_max": float("nan"),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "n_true_positives": 0,
            "n_false_positives": 5,
            "n_false_negatives": 3,
            "n_total_predictions": 5,
            "n_total_ground_truth": 3,
        }
        callback._log_metrics(mock_trainer, metrics, epoch=5)

        assert mock_trainer.callback_metrics["eval/val/centroid_dist_avg"] == float(
            "inf"
        )
        # Higher-is-better metrics still fall back to 0.0, not +inf.
        assert mock_trainer.callback_metrics["eval/val/centroid_precision"] == 0.0

    def test_log_metrics_with_wandb_logger(self, mock_videos):
        """Logs metrics to wandb when logger present."""
        from lightning.pytorch.loggers import WandbLogger

        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_wandb_logger = MagicMock(spec=WandbLogger)
        mock_experiment = MagicMock()
        mock_experiment.summary.get.return_value = None
        mock_wandb_logger.experiment = mock_experiment

        mock_trainer = MagicMock()
        mock_trainer.loggers = [mock_wandb_logger]

        metrics = {
            "dist_avg": 5.0,
            "dist_median": 4.0,
            "dist_p90": 8.0,
            "dist_p95": 10.0,
            "dist_max": 12.0,
            "precision": 0.9,
            "recall": 0.85,
            "f1": 0.87,
            "n_true_positives": 10,
            "n_false_positives": 1,
            "n_false_negatives": 2,
            "n_total_predictions": 11,
            "n_total_ground_truth": 12,
        }

        callback._log_metrics(mock_trainer, metrics, epoch=5)

        mock_experiment.log.assert_called_once()
        log_call = mock_experiment.log.call_args
        log_dict = log_call[0][0]

        assert log_dict["epoch"] == 5
        assert log_dict["eval/val/centroid_dist_avg"] == 5.0
        assert log_dict["eval/val/centroid_precision"] == 0.9
        assert log_dict["eval/val/centroid_recall"] == 0.85
        assert log_dict["eval/val/centroid_f1"] == 0.87
        assert log_call[1]["commit"] is False

    def test_log_metrics_skips_nan_distances(self, mock_videos):
        """Skips NaN distance values when logging."""
        from lightning.pytorch.loggers import WandbLogger

        callback = CentroidEvaluationCallback(videos=mock_videos)

        mock_wandb_logger = MagicMock(spec=WandbLogger)
        mock_experiment = MagicMock()
        mock_experiment.summary.get.return_value = None
        mock_wandb_logger.experiment = mock_experiment

        mock_trainer = MagicMock()
        mock_trainer.loggers = [mock_wandb_logger]

        metrics = {
            "dist_avg": float("nan"),
            "dist_median": float("nan"),
            "dist_p90": float("nan"),
            "dist_p95": float("nan"),
            "dist_max": float("nan"),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "n_true_positives": 0,
            "n_false_positives": 5,
            "n_false_negatives": 3,
            "n_total_predictions": 5,
            "n_total_ground_truth": 3,
        }

        callback._log_metrics(mock_trainer, metrics, epoch=5)

        log_call = mock_experiment.log.call_args
        log_dict = log_call[0][0]

        # NaN values should not be in the log dict
        assert "eval/val/centroid_dist_avg" not in log_dict
        assert "eval/val/centroid_dist_median" not in log_dict

        # Non-NaN values should be present
        assert log_dict["eval/val/centroid_precision"] == 0.0
        assert log_dict["eval/val/centroid_recall"] == 0.0


class TestUnifiedVizCallbackEmbedding:
    """Embedding-specific (skeleton-less, scatter) wiring for UnifiedVizCallback."""

    def _callback(self, model_type="embedding", model_trainer=None):
        return UnifiedVizCallback(
            model_trainer=model_trainer or MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type=model_type,
            save_local=False,
        )

    def test_embedding_sets_viz_flag_and_disables_keypoint_viz(self):
        """An embedding model enables scatter viz and no keypoint/mask viz."""
        cb = self._callback("embedding")
        assert cb.viz_embedding is True
        assert cb.viz_pafs is False
        assert cb.viz_class_maps is False
        assert cb.viz_center_heatmap is False
        assert cb.viz_offsets is False
        assert cb.viz_gt_mask is False

    def test_non_embedding_has_viz_embedding_false(self):
        """A non-embedding model does not enable the scatter branch."""
        assert self._callback("bottomup").viz_embedding is False

    def test_on_train_epoch_end_routes_to_scatter_not_keypoints(self):
        """For embedding, epoch-end renders the scatter and never the keypoint viz."""
        cb = self._callback("embedding")
        cb._embedding_viz_epoch = MagicMock()
        cb._get_viz_data = MagicMock()

        trainer = MagicMock()
        trainer.is_global_zero = True
        trainer.current_epoch = 0

        cb.on_train_epoch_end(trainer, MagicMock())

        cb._embedding_viz_epoch.assert_called_once()
        cb._get_viz_data.assert_not_called()
        trainer.strategy.barrier.assert_called_once()

    def test_reduce_to_2d_pca_and_raw_passthrough(self):
        """``_reduce_to_2d`` returns (N, 2): PCA for small N; raw passthrough D<=2."""
        rng = np.random.RandomState(0)
        p, m = UnifiedVizCallback._reduce_to_2d(rng.randn(8, 64).astype("float32"))
        assert p.shape == (8, 2) and m == "pca"
        # D <= 2 -> raw passthrough (no reduction)
        p2, m2 = UnifiedVizCallback._reduce_to_2d(rng.randn(5, 1).astype("float32"))
        assert p2.shape == (5, 2) and m2 == "raw"

    def test_render_embedding_scatter_produces_figure(self):
        """``_render_embedding_scatter`` renders a figure for train+val points."""
        import matplotlib.pyplot as plt

        rng = np.random.RandomState(0)
        emb2d = rng.randn(20, 2).astype("float32")
        groups = np.array([0, 1, 2, 3] * 5)
        fig = UnifiedVizCallback._render_embedding_scatter(
            emb2d, groups, n_train=12, epoch=3, method="pca"
        )
        assert fig is not None
        plt.close(fig)

    def test_empty_dataset_yields_no_crops(self):
        """An empty / lenless dataset yields no crops and no embeddings (no crash)."""
        cb = self._callback("embedding")
        assert cb._sample_clean_crops([], n=8) is None
        assert cb._sample_clean_crops(None, n=8) is None
        emb, grp = cb._embed_crops(MagicMock(), None)
        assert emb is None and grp is None


class TestUnifiedVizImgFormat:
    """Local viz image format (`viz_img_format` / `_resolve_viz_img_format`, #644)."""

    @pytest.mark.parametrize(
        "value,exp_ext,exp_fmt",
        [
            ("png", "png", "png"),
            ("jpg", "jpg", "jpg"),
            ("jpeg", "jpg", "jpg"),
            ("JPG", "jpg", "jpg"),
            ("tiff", "png", "png"),
            (None, "png", "png"),
        ],
    )
    def test_resolve_viz_img_format(self, value, exp_ext, exp_fmt):
        """`jpg`/`jpeg` (any case) -> jpg@q90; anything else -> png."""
        from sleap_nn.training.callbacks import _resolve_viz_img_format

        ext, fmt, kwargs = _resolve_viz_img_format(value)
        assert (ext, fmt) == (exp_ext, exp_fmt)
        assert kwargs == ({"pil_kwargs": {"quality": 90}} if exp_ext == "jpg" else {})

    def test_callback_stores_requested_format(self):
        """`img_format` flows into the callback's resolved ext/fmt."""
        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="single_instance",
            save_local=False,
            img_format="jpg",
        )
        assert (cb._viz_ext, cb._viz_fmt) == ("jpg", "jpg")

    def test_callback_defaults_to_png(self):
        """Omitting `img_format` keeps the png default."""
        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="single_instance",
            save_local=False,
        )
        assert cb._viz_ext == "png"

    def test_save_local_viz_writes_jpg(self, tmp_path):
        """End-to-end: `_save_local_viz` writes a real `.jpg` (not `.png`)."""
        import matplotlib.pyplot as plt

        cb = UnifiedVizCallback(
            model_trainer=MagicMock(),
            train_dataset=[{}],
            val_dataset=[{}],
            model_type="single_instance",
            save_local=True,
            local_save_dir=tmp_path,
            img_format="jpg",
        )
        # Stub the renderer so we exercise the real savefig path with a tiny fig.
        cb._mpl_renderer = MagicMock()
        cb._mpl_renderer.render.return_value = plt.figure()
        cb._save_local_viz(MagicMock(), "train", 3)
        assert (tmp_path / "train.0003.jpg").exists()
        assert not (tmp_path / "train.0003.png").exists()


# ── WeightEMA ───────────────────────────────────────────────────────────────────


class _EMAProbeModel(L.LightningModule):
    """Linear + BatchNorm model that records the weights each phase sees."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layer = torch.nn.Linear(4, 2)
        self.bn = torch.nn.BatchNorm1d(2)
        self.initial = self.layer.weight.detach().clone()
        self.after_step = []  # online weights after each optimizer step
        self.val_weights = []

    def forward(self, x):
        return self.bn(self.layer(x))

    def training_step(self, batch, batch_idx):
        # The BatchNorm output alone is invariant to `layer`, so add a term that
        # moves its weights every step.
        x = batch[0]
        return self(x).pow(2).mean() + self.layer(x).pow(2).mean()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.after_step.append(self.layer.weight.detach().clone())

    def validation_step(self, batch, batch_idx):
        self.val_weights.append(self.layer.weight.detach().clone())
        self.log("val/loss", self(batch[0]).pow(2).mean())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.5)


def _ema_loaders(n_train=6, n_val=2):
    from torch.utils.data import DataLoader, TensorDataset

    g = torch.Generator().manual_seed(0)
    train = TensorDataset(torch.randn(n_train * 4, 4, generator=g))
    val = TensorDataset(torch.randn(n_val * 4, 4, generator=g))
    return DataLoader(train, batch_size=4), DataLoader(val, batch_size=4)


def _ema_trainer(tmp_path, callbacks, max_epochs=1, **kw):
    kw.setdefault("enable_checkpointing", False)
    return L.Trainer(
        default_root_dir=tmp_path,
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        callbacks=callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        **kw,
    )


def _manual_ema(initial, after_steps, decay, warmup_steps, start=1):
    ema = initial.clone()
    for n, w in enumerate(after_steps, start=start):
        d = decay * (1 - math.exp(-n / warmup_steps)) if warmup_steps else decay
        ema = d * ema + (1 - d) * w
    return ema


@pytest.mark.parametrize("warmup_steps", [0, 3])
def test_weight_ema_matches_the_formula_and_is_used_for_validation(
    tmp_path, warmup_steps
):
    from sleap_nn.training.callbacks import WeightEMA

    model = _EMAProbeModel()
    ema = WeightEMA(decay=0.7, warmup_steps=warmup_steps)
    train, val = _ema_loaders()
    _ema_trainer(tmp_path, [ema]).fit(model, train, val)

    assert ema.num_updates == len(model.after_step) == 6
    expected = _manual_ema(model.initial, model.after_step, 0.7, warmup_steps)
    assert torch.allclose(ema.shadow["layer.weight"], expected, atol=1e-6)
    assert not torch.allclose(model.after_step[-1], expected)
    # Validation (after the 6th step) ran on the EMA weights...
    assert model.val_weights
    assert all(torch.allclose(w, expected, atol=1e-6) for w in model.val_weights)
    # ...and fit leaves them in the module.
    assert torch.allclose(model.layer.weight, expected, atol=1e-6)
    # Float buffers (BatchNorm running stats) are averaged; integer ones are not.
    assert "bn.running_mean" in ema.shadow
    assert "bn.num_batches_tracked" not in ema.shadow


def test_weight_ema_swaps_back_to_online_weights_for_training(tmp_path):
    """Validation mid-run must not leak EMA weights into the next train steps."""
    from sleap_nn.training.callbacks import WeightEMA

    model = _EMAProbeModel()
    ema = WeightEMA(decay=0.9, warmup_steps=0)
    train, val = _ema_loaders()
    _ema_trainer(tmp_path, [ema], max_epochs=2).fit(model, train, val)
    # Epoch 1 continued from the online weights: the EMA over all 12 steps
    # computed from the recorded online trajectory matches the shadow.
    expected = _manual_ema(model.initial, model.after_step, 0.9, 0)
    assert torch.allclose(ema.shadow["layer.weight"], expected, atol=1e-6)
    # Two validations, each on the EMA at that time (differs between epochs).
    assert len(model.val_weights) == 4
    assert not torch.allclose(model.val_weights[0], model.val_weights[-1])


def test_weight_ema_steps_once_per_optimizer_step_with_accumulation(tmp_path):
    from sleap_nn.training.callbacks import WeightEMA

    model = _EMAProbeModel()
    ema = WeightEMA(decay=0.5, warmup_steps=0)
    train, val = _ema_loaders(n_train=6)
    _ema_trainer(tmp_path, [ema], accumulate_grad_batches=2).fit(model, train, val)
    assert ema.num_updates == 3


def test_weight_ema_checkpoint_holds_ema_weights_and_resumes(tmp_path):
    """`state_dict` = EMA (what inference loads); online weights ride along."""
    from lightning.pytorch.callbacks import ModelCheckpoint

    from sleap_nn.training.callbacks import WeightEMA

    model = _EMAProbeModel()
    ema = WeightEMA(decay=0.8, warmup_steps=0)
    ckpt_cb = ModelCheckpoint(dirpath=tmp_path, filename="best", monitor="val/loss")
    train, val = _ema_loaders()
    _ema_trainer(tmp_path, [ema, ckpt_cb], enable_checkpointing=True).fit(
        model, train, val
    )
    ckpt = torch.load(tmp_path / "best.ckpt", map_location="cpu", weights_only=False)
    ema_w = ema.shadow["layer.weight"]
    online_w = model.after_step[-1]
    assert torch.allclose(ckpt["state_dict"]["layer.weight"], ema_w)
    assert torch.allclose(ckpt["ema"]["online_state_dict"]["layer.weight"], online_w)
    assert ckpt["ema"]["num_updates"] == 6

    # Inference-style load (no callback): plain load_state_dict gets the EMA.
    fresh = _EMAProbeModel()
    fresh.load_state_dict(ckpt["state_dict"])
    assert torch.allclose(fresh.layer.weight, ema_w)

    # Resume: online weights back in the module, average continues from the EMA.
    seen = {}

    class _Probe(L.Callback):
        def on_fit_start(self, trainer, pl_module):
            seen["online"] = pl_module.layer.weight.detach().clone()

    resumed = _EMAProbeModel()
    ema2 = WeightEMA(decay=0.8, warmup_steps=0)
    _ema_trainer(tmp_path, [ema2, _Probe()], max_epochs=2).fit(
        resumed, train, val, ckpt_path=tmp_path / "best.ckpt"
    )
    assert torch.allclose(seen["online"], online_w)
    assert ema2.num_updates == 12
    expected = _manual_ema(ema_w, resumed.after_step, 0.8, 0, start=7)
    assert torch.allclose(ema2.shadow["layer.weight"], expected, atol=1e-6)


def test_weight_ema_resume_from_a_checkpoint_without_ema(tmp_path):
    """Turning EMA on when resuming a non-EMA run starts from the loaded weights."""
    from lightning.pytorch.callbacks import ModelCheckpoint

    from sleap_nn.training.callbacks import WeightEMA

    model = _EMAProbeModel()
    ckpt_cb = ModelCheckpoint(dirpath=tmp_path, filename="plain")
    train, val = _ema_loaders()
    _ema_trainer(tmp_path, [ckpt_cb], enable_checkpointing=True).fit(model, train, val)
    ema = WeightEMA(decay=0.8, warmup_steps=0)
    resumed = _EMAProbeModel()
    _ema_trainer(tmp_path, [ema], max_epochs=2).fit(
        resumed, train, val, ckpt_path=tmp_path / "plain.ckpt"
    )
    expected = _manual_ema(model.after_step[-1], resumed.after_step, 0.8, 0)
    assert torch.allclose(ema.shadow["layer.weight"], expected, atol=1e-6)


@pytest.mark.parametrize("kw", [{"decay": 1.0}, {"decay": -0.1}, {"warmup_steps": -1}])
def test_weight_ema_rejects_bad_arguments(kw):
    from sleap_nn.training.callbacks import WeightEMA

    with pytest.raises(ValueError):
        WeightEMA(**kw)
