"""Custom Callback modules for Lightning Trainer."""

import math
import random
import zmq
import jsonpickle
import numpy as np
import torch
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.callbacks.progress import TQDMProgressBar
from loguru import logger
import matplotlib

matplotlib.use(
    "Agg"
)  # Use non-interactive backend to avoid tkinter issues on Windows CI
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import wandb
import csv
import time
from sleap_nn import RANK


class SleapProgressBar(TQDMProgressBar):
    """Custom progress bar with better formatting for small metric values.

    The default TQDMProgressBar truncates small floats like 1e-5 to "0.000".
    This subclass formats metrics using scientific notation when appropriate.
    """

    def get_metrics(
        self, trainer, pl_module
    ) -> dict[str, Union[int, str, float, dict[str, float]]]:
        """Override to format metrics with scientific notation for small values."""
        items = super().get_metrics(trainer, pl_module)
        formatted = {}
        for k, v in items.items():
            if isinstance(v, float):
                # Use scientific notation for very small values
                if v != 0 and abs(v) < 0.001:
                    formatted[k] = f"{v:.2e}"
                else:
                    # Use 4 decimal places for normal values
                    formatted[k] = f"{v:.4f}"
            else:
                formatted[k] = v
        return formatted


class CSVLoggerCallback(Callback):
    """Callback for logging metrics to csv.

    One row is written per training epoch that ran validation, holding that
    epoch's train loss/LR (logged in ``LightningModule.on_train_epoch_end``)
    and its latest validation and eval metrics.

    Lightning runs the epoch-end validation loop *before*
    ``on_train_epoch_end``, so a row written at the end of validation would
    carry the previous epoch's ``train/loss`` and ``train/lr``. The row is
    therefore marked pending when validation ends and written once the epoch's
    train metrics have been logged: at the start of the next train epoch, or
    at the end of training for the last one.

    Attributes:
        filepath: Path to save the csv file.
        keys: List of field names to be logged in the csv.
    """

    def __init__(
        self,
        filepath: Path,
        keys: list = ["epoch", "train_loss", "val_loss", "learning_rate"],
    ):
        """Initialize attributes."""
        super().__init__()
        self.filepath = filepath
        self.keys = keys
        self.initialized = False
        # Epoch whose row is waiting for its train metrics (see class docstring).
        self._pending_epoch = None

    def _init_file(self):
        """Create the .csv file."""
        if RANK in [0, -1]:  # Global rank 0 or -1 (non-distributed)
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(self.filepath, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.keys)
                writer.writeheader()
        self.initialized = True

    def on_validation_epoch_start(self, trainer, pl_module):
        """Reset eval-callback keys to NaN before this epoch's eval callback runs.

        EpochEndEvaluationCallback / SegmentationEvaluationCallback /
        CentroidEvaluationCallback only write their ``eval/val/*`` keys into
        ``trainer.callback_metrics`` on epochs gated by ``eval_frequency``, and
        Lightning never clears ``callback_metrics`` between epochs (it's reset
        once at the start of ``fit()``, not per-epoch). Without this reset, a
        non-eval epoch's CSV row would silently repeat the last-computed eval
        value instead of showing that eval did not run this epoch.
        """
        if trainer.sanity_checking:
            return
        import torch

        for key in self.keys:
            if key.startswith("eval/"):
                trainer.callback_metrics[key] = torch.tensor(float("nan"))

    def on_validation_end(self, trainer, pl_module):
        """Mark this epoch's row as pending.

        Runs on ``on_validation_end`` (not ``on_validation_epoch_end``) so it
        comes *after* every callback's ``on_validation_epoch_end`` hook --
        including the eval callbacks -- regardless of callback registration
        order. The row itself is written by :meth:`_write_pending_row` once the
        epoch's train metrics exist.
        """
        if trainer.sanity_checking:
            return
        self._pending_epoch = trainer.current_epoch

    def on_train_epoch_start(self, trainer, pl_module):
        """Write the previous epoch's row (its train metrics are logged now)."""
        self._write_pending_row(trainer)

    def on_train_end(self, trainer, pl_module):
        """Write the last epoch's row."""
        self._write_pending_row(trainer)

    def _write_pending_row(self, trainer):
        """Append the pending epoch's row, if any, to the csv."""
        if self._pending_epoch is None:
            return
        epoch, self._pending_epoch = self._pending_epoch, None
        # Access callback_metrics BEFORE the is_global_zero guard so all
        # ranks participate in the implicit all_reduce that fires when
        # sync_dist=True metrics are first read.  Only rank 0 does I/O.
        metrics = trainer.callback_metrics
        if trainer.is_global_zero:
            if not self.initialized:
                self._init_file()
            log_data = {}
            for key in self.keys:
                if key == "epoch":
                    log_data["epoch"] = epoch
                elif key == "learning_rate":
                    # Handle multiple formats:
                    # 1. Direct "learning_rate" key
                    # 2. "train/lr" key (current format from lightning modules)
                    # 3. "lr-*" keys from LearningRateMonitor (legacy)
                    value = metrics.get(key, None)
                    if value is None:
                        value = metrics.get("train/lr", None)
                    if value is None:
                        # Look for lr-* keys from LearningRateMonitor (legacy)
                        for metric_key in metrics.keys():
                            if metric_key.startswith("lr-"):
                                value = metrics[metric_key]
                                break
                    log_data[key] = value.item() if value is not None else None
                else:
                    value = metrics.get(key, None)
                    log_data[key] = value.item() if value is not None else None

            with open(self.filepath, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.keys)
                writer.writerow(log_data)

        # Sync all processes after file I/O
        trainer.strategy.barrier()


class WandBPredImageLogger(Callback):
    """Callback for writing image predictions to wandb as a Table.

    .. deprecated::
        This callback logs images to a wandb.Table which doesn't support
        step sliders. Use WandBVizCallback instead for better UX.

    Attributes:
        viz_folder: Path to viz directory.
        wandb_run_name: WandB run name.
        is_bottomup: If the model type is bottomup or not.
    """

    def __init__(
        self,
        viz_folder: str,
        wandb_run_name: str,
        is_bottomup: bool = False,
    ):
        """Initialize attributes."""
        self.viz_folder = viz_folder
        self.wandb_run_name = wandb_run_name
        self.is_bottomup = is_bottomup
        # Callback initialization
        super().__init__()

    def on_train_epoch_end(self, trainer, pl_module):
        """Called at the end of each epoch."""
        if trainer.is_global_zero:
            epoch_num = trainer.current_epoch
            train_img_path = (
                Path(self.viz_folder) / f"train.{epoch_num:04d}.png"
            ).as_posix()
            val_img_path = (
                Path(self.viz_folder) / f"validation.{epoch_num:04d}.png"
            ).as_posix()
            train_img = Image.open(train_img_path)
            val_img = Image.open(val_img_path)

            column_names = [
                "Run name",
                "Epoch",
                "Preds on train",
                "Preds on validation",
            ]
            data = [
                [
                    f"{self.wandb_run_name}",
                    f"{epoch_num}",
                    wandb.Image(train_img),
                    wandb.Image(val_img),
                ]
            ]
            if self.is_bottomup:
                column_names.extend(["Pafs Preds on train", "Pafs Preds on validation"])
                data = [
                    [
                        f"{self.wandb_run_name}",
                        f"{epoch_num}",
                        wandb.Image(train_img),
                        wandb.Image(val_img),
                        wandb.Image(
                            Image.open(
                                (
                                    Path(self.viz_folder)
                                    / f"train.pafs_magnitude.{epoch_num:04d}.png"
                                ).as_posix()
                            )
                        ),
                        wandb.Image(
                            Image.open(
                                (
                                    Path(self.viz_folder)
                                    / f"validation.pafs_magnitude.{epoch_num:04d}.png"
                                ).as_posix()
                            )
                        ),
                    ]
                ]
            table = wandb.Table(columns=column_names, data=data)
            # Use commit=False to accumulate with other metrics in this step
            wandb.log({f"{self.wandb_run_name}": table}, commit=False)

        # Sync all processes after wandb logging
        trainer.strategy.barrier()


class WandBVizCallback(Callback):
    """Callback for logging visualization images directly to wandb with slider support.

    This callback logs images using wandb.log() which enables step slider navigation
    in the wandb UI. Multiple visualization modes can be enabled simultaneously:
    - viz_enabled: Pre-render with matplotlib (same as disk viz)
    - viz_boxes: Interactive keypoint boxes with filtering
    - viz_masks: Confidence map overlay with per-node toggling

    Attributes:
        train_viz_fn: Function that returns VisualizationData for training sample.
        val_viz_fn: Function that returns VisualizationData for validation sample.
        viz_enabled: Whether to log pre-rendered matplotlib images.
        viz_boxes: Whether to log interactive keypoint boxes.
        viz_masks: Whether to log confidence map overlay masks.
        box_size: Size of keypoint boxes in pixels (for viz_boxes).
        confmap_threshold: Threshold for confmap masks (for viz_masks).
        log_table: Whether to also log to a wandb.Table (backwards compat).
    """

    def __init__(
        self,
        train_viz_fn: Callable,
        val_viz_fn: Callable,
        viz_enabled: bool = True,
        viz_boxes: bool = False,
        viz_masks: bool = False,
        box_size: float = 5.0,
        confmap_threshold: float = 0.1,
        log_table: bool = False,
    ):
        """Initialize the callback.

        Args:
            train_viz_fn: Callable that returns VisualizationData for a training sample.
            val_viz_fn: Callable that returns VisualizationData for a validation sample.
            viz_enabled: If True, log pre-rendered matplotlib images.
            viz_boxes: If True, log interactive keypoint boxes.
            viz_masks: If True, log confidence map overlay masks.
            box_size: Size of keypoint boxes in pixels (for viz_boxes).
            confmap_threshold: Threshold for confmap mask generation (for viz_masks).
            log_table: If True, also log images to a wandb.Table (for backwards compat).
        """
        super().__init__()
        self.train_viz_fn = train_viz_fn
        self.val_viz_fn = val_viz_fn
        self.viz_enabled = viz_enabled
        self.viz_boxes = viz_boxes
        self.viz_masks = viz_masks
        self.log_table = log_table

        # Import here to avoid circular imports
        from sleap_nn.training.utils import WandBRenderer

        self.box_size = box_size
        self.confmap_threshold = confmap_threshold

        # Create renderers for each enabled mode
        self.renderers = {}
        if viz_enabled:
            self.renderers["direct"] = WandBRenderer(
                mode="direct", box_size=box_size, confmap_threshold=confmap_threshold
            )
        if viz_boxes:
            self.renderers["boxes"] = WandBRenderer(
                mode="boxes", box_size=box_size, confmap_threshold=confmap_threshold
            )
        if viz_masks:
            self.renderers["masks"] = WandBRenderer(
                mode="masks", box_size=box_size, confmap_threshold=confmap_threshold
            )

    def _get_wandb_logger(self, trainer):
        """Get the WandbLogger from trainer's loggers."""
        from lightning.pytorch.loggers import WandbLogger

        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                return logger
        return None

    def on_train_epoch_end(self, trainer, pl_module):
        """Log visualization images at end of each epoch."""
        if trainer.is_global_zero:
            epoch = trainer.current_epoch

            # Get the wandb logger to use its experiment for logging
            wandb_logger = self._get_wandb_logger(trainer)

            # Only do visualization work if wandb logger is available
            if wandb_logger is not None:
                # Get visualization data
                train_data = self.train_viz_fn()
                val_data = self.val_viz_fn()

                # Render and log for each enabled mode
                # Use the logger's experiment to let Lightning manage step tracking
                log_dict = {}
                for mode_name, renderer in self.renderers.items():
                    suffix = "" if mode_name == "direct" else f"_{mode_name}"
                    train_img = renderer.render(
                        train_data, caption=f"Train Epoch {epoch}"
                    )
                    val_img = renderer.render(val_data, caption=f"Val Epoch {epoch}")
                    log_dict[f"viz/train/predictions{suffix}"] = train_img
                    log_dict[f"viz/val/predictions{suffix}"] = val_img

                if log_dict:
                    # Include epoch so wandb can use it as x-axis (via define_metric)
                    log_dict["epoch"] = epoch
                    # Use commit=False to accumulate with other metrics in this step
                    # Lightning will commit when it logs its own metrics
                    wandb_logger.experiment.log(log_dict, commit=False)

                # Optionally also log to table for backwards compat
                if self.log_table and "direct" in self.renderers:
                    train_img = self.renderers["direct"].render(
                        train_data, caption=f"Train Epoch {epoch}"
                    )
                    val_img = self.renderers["direct"].render(
                        val_data, caption=f"Val Epoch {epoch}"
                    )
                    table = wandb.Table(
                        columns=["Epoch", "Train", "Validation"],
                        data=[[epoch, train_img, val_img]],
                    )
                    wandb_logger.experiment.log(
                        {"predictions_table": table}, commit=False
                    )

        # Sync all processes - barrier must be reached by ALL ranks
        trainer.strategy.barrier()


class WandBVizCallbackWithPAFs(WandBVizCallback):
    """Extended WandBVizCallback that also logs PAF visualizations for bottom-up models."""

    def __init__(
        self,
        train_viz_fn: Callable,
        val_viz_fn: Callable,
        train_pafs_viz_fn: Callable,
        val_pafs_viz_fn: Callable,
        viz_enabled: bool = True,
        viz_boxes: bool = False,
        viz_masks: bool = False,
        box_size: float = 5.0,
        confmap_threshold: float = 0.1,
        log_table: bool = False,
    ):
        """Initialize the callback.

        Args:
            train_viz_fn: Callable returning VisualizationData for training sample.
            val_viz_fn: Callable returning VisualizationData for validation sample.
            train_pafs_viz_fn: Callable returning VisualizationData with PAFs for training.
            val_pafs_viz_fn: Callable returning VisualizationData with PAFs for validation.
            viz_enabled: If True, log pre-rendered matplotlib images.
            viz_boxes: If True, log interactive keypoint boxes.
            viz_masks: If True, log confidence map overlay masks.
            box_size: Size of keypoint boxes in pixels.
            confmap_threshold: Threshold for confmap mask generation.
            log_table: If True, also log images to a wandb.Table.
        """
        super().__init__(
            train_viz_fn=train_viz_fn,
            val_viz_fn=val_viz_fn,
            viz_enabled=viz_enabled,
            viz_boxes=viz_boxes,
            viz_masks=viz_masks,
            box_size=box_size,
            confmap_threshold=confmap_threshold,
            log_table=log_table,
        )
        self.train_pafs_viz_fn = train_pafs_viz_fn
        self.val_pafs_viz_fn = val_pafs_viz_fn

        # Import here to avoid circular imports
        from sleap_nn.training.utils import MatplotlibRenderer

        self._mpl_renderer = MatplotlibRenderer()

    def on_train_epoch_end(self, trainer, pl_module):
        """Log visualization images including PAFs at end of each epoch."""
        if trainer.is_global_zero:
            epoch = trainer.current_epoch

            # Get the wandb logger to use its experiment for logging
            wandb_logger = self._get_wandb_logger(trainer)

            # Only do visualization work if wandb logger is available
            if wandb_logger is not None:
                # Get visualization data
                train_data = self.train_viz_fn()
                val_data = self.val_viz_fn()
                train_pafs_data = self.train_pafs_viz_fn()
                val_pafs_data = self.val_pafs_viz_fn()

                # Render and log for each enabled mode
                # Use the logger's experiment to let Lightning manage step tracking
                log_dict = {}
                for mode_name, renderer in self.renderers.items():
                    suffix = "" if mode_name == "direct" else f"_{mode_name}"
                    train_img = renderer.render(
                        train_data, caption=f"Train Epoch {epoch}"
                    )
                    val_img = renderer.render(val_data, caption=f"Val Epoch {epoch}")
                    log_dict[f"viz/train/predictions{suffix}"] = train_img
                    log_dict[f"viz/val/predictions{suffix}"] = val_img

                # Render PAFs (always use matplotlib/direct for PAFs)
                from io import BytesIO
                import matplotlib.pyplot as plt
                from PIL import Image

                train_pafs_fig = self._mpl_renderer.render_pafs(train_pafs_data)
                buf = BytesIO()
                train_pafs_fig.savefig(
                    buf, format="png", bbox_inches="tight", pad_inches=0
                )
                buf.seek(0)
                plt.close(train_pafs_fig)
                train_pafs_pil = Image.open(buf)
                log_dict["viz/train/pafs"] = wandb.Image(
                    train_pafs_pil, caption=f"Train PAFs Epoch {epoch}"
                )

                val_pafs_fig = self._mpl_renderer.render_pafs(val_pafs_data)
                buf = BytesIO()
                val_pafs_fig.savefig(
                    buf, format="png", bbox_inches="tight", pad_inches=0
                )
                buf.seek(0)
                plt.close(val_pafs_fig)
                val_pafs_pil = Image.open(buf)
                log_dict["viz/val/pafs"] = wandb.Image(
                    val_pafs_pil, caption=f"Val PAFs Epoch {epoch}"
                )

                if log_dict:
                    # Include epoch so wandb can use it as x-axis (via define_metric)
                    log_dict["epoch"] = epoch
                    # Use commit=False to accumulate with other metrics in this step
                    # Lightning will commit when it logs its own metrics
                    wandb_logger.experiment.log(log_dict, commit=False)

                # Optionally also log to table
                if self.log_table and "direct" in self.renderers:
                    train_img = self.renderers["direct"].render(
                        train_data, caption=f"Train Epoch {epoch}"
                    )
                    val_img = self.renderers["direct"].render(
                        val_data, caption=f"Val Epoch {epoch}"
                    )
                    table = wandb.Table(
                        columns=[
                            "Epoch",
                            "Train",
                            "Validation",
                            "Train PAFs",
                            "Val PAFs",
                        ],
                        data=[
                            [
                                epoch,
                                train_img,
                                val_img,
                                log_dict["viz/train/pafs"],
                                log_dict["viz/val/pafs"],
                            ]
                        ],
                    )
                    wandb_logger.experiment.log(
                        {"predictions_table": table}, commit=False
                    )

        # Sync all processes - barrier must be reached by ALL ranks
        trainer.strategy.barrier()


def _resolve_viz_img_format(img_format: str):
    """Resolve a viz image-format string to ``(extension, savefig_format, kwargs)``.

    ``"jpg"`` / ``"jpeg"`` (case-insensitive) map to JPEG at quality 90, which
    yields much smaller files when training a battery of models on the same
    dataset (#644). Any other value falls back to ``"png"``.
    """
    if str(img_format).lower() in ("jpg", "jpeg"):
        return "jpg", "jpg", {"pil_kwargs": {"quality": 90}}
    return "png", "png", {}


def _restrict_viz_nodes(data, node_idx: Sequence[int]):
    """``data`` (a ``VisualizationData``) on the channels ``node_idx`` only.

    A head trained on several files with different skeletons predicts every
    file's channels on every crop; the training viz of one sample draws only the
    nodes of the sample's own file (its confmaps, peaks, GT points and names).
    """
    import dataclasses

    import numpy as np

    idx = np.asarray(node_idx, dtype=int)
    return dataclasses.replace(
        data,
        pred_confmaps=data.pred_confmaps[..., idx],
        pred_peaks=data.pred_peaks[..., idx, :],
        pred_peak_values=data.pred_peak_values[..., idx],
        gt_instances=data.gt_instances[..., idx, :],
        node_names=[data.node_names[i] for i in idx] if data.node_names else [],
    )


def _dataset_labels_idx(dataset):
    """Each sample's labels-file index (``table.labels_idx``), or ``None``."""
    import numpy as np

    table = getattr(dataset, "table", None)
    labels_idx = getattr(table, "labels_idx", None)
    return None if labels_idx is None else np.asarray(labels_idx)


class UnifiedVizCallback(Callback):
    """Unified callback for all visualization outputs during training.

    This callback consolidates all visualization functionality into a single callback,
    eliminating redundant dataset copies and inference runs. It handles:
    - Local disk saving (matplotlib figures)
    - WandB logging (multiple modes: direct, boxes, masks)
    - Model-specific visualizations (PAFs for bottomup, class maps for multi_class_bottomup)

    Benefits over separate callbacks:
    - Uses ONE sample per epoch for all visualizations (no dataset deepcopy)
    - Runs inference ONCE per sample (vs 4-8x in previous implementation)
    - Outputs to multiple destinations from the same data
    - Simpler code with less duplication

    Attributes:
        model_trainer: Reference to the ModelTrainer (for lazy access to lightning_model).
        train_pipeline: Iterator over training visualization dataset.
        val_pipeline: Iterator over validation visualization dataset.
        model_type: Type of model (affects which visualizations are enabled).
        save_local: Whether to save matplotlib figures to disk.
        local_save_dir: Directory for local visualization saves.
        log_wandb: Whether to log visualizations to wandb.
        wandb_modes: List of wandb rendering modes ("direct", "boxes", "masks").
        wandb_box_size: Size of keypoint boxes in pixels (for "boxes" mode).
        wandb_confmap_threshold: Threshold for confmap masks (for "masks" mode).
        log_wandb_table: Whether to also log to a wandb.Table.
    """

    def __init__(
        self,
        model_trainer,
        train_dataset,
        val_dataset,
        model_type: str,
        save_local: bool = True,
        local_save_dir: Optional[Path] = None,
        log_wandb: bool = False,
        wandb_modes: Optional[list] = None,
        wandb_box_size: float = 5.0,
        wandb_confmap_threshold: float = 0.1,
        log_wandb_table: bool = False,
        img_format: str = "png",
        train_file_nodes: Optional[List[List[int]]] = None,
        val_file_nodes: Optional[List[List[int]]] = None,
        val_file_names: Optional[List[str]] = None,
    ):
        """Initialize the unified visualization callback.

        Args:
            model_trainer: ModelTrainer instance (lightning_model accessed lazily).
            train_dataset: Training visualization dataset (will be cycled).
            val_dataset: Validation visualization dataset (will be cycled).
            model_type: Model type string (e.g., "bottomup", "multi_class_bottomup").
            save_local: If True, save matplotlib figures to local_save_dir.
            local_save_dir: Path to directory for saving visualization images.
            log_wandb: If True, log visualizations to wandb.
            wandb_modes: List of wandb rendering modes. Defaults to ["direct"].
            wandb_box_size: Size of keypoint boxes in pixels.
            wandb_confmap_threshold: Threshold for confidence map masks.
            log_wandb_table: If True, also log to a wandb.Table.
            img_format: Image format for figures saved to ``local_save_dir`` --
                ``"png"`` (default) or ``"jpg"`` (smaller files; #644). Unknown
                values fall back to ``"png"``.
            train_file_nodes: For a head trained on files with different
                skeletons: per training labels file, the channel indices of its
                nodes. Each training sample is drawn on its own file's nodes only.
                ``None`` draws every channel.
            val_file_nodes: The same per validation labels file.
            val_file_names: Display names of the validation files. With
                ``val_file_nodes``, every epoch draws one validation sample of
                EACH file (a different one each epoch), logged as
                ``viz/val/<name>/*`` and saved as ``validation.<name>.<epoch>.*``,
                so every dataset's head is seen each epoch; one crop per file is
                a forward pass and a figure each, small next to a training epoch.
        """
        super().__init__()
        from itertools import cycle

        self.model_trainer = model_trainer
        self.train_pipeline = cycle(train_dataset)
        self.val_pipeline = cycle(val_dataset)
        # Raw (un-cycled) dataset refs — the embedding scatter samples them by index
        # to spread points across the whole set (the per-sample image viz uses the
        # cycles above).
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.model_type = model_type
        self.train_file_nodes = train_file_nodes
        self.val_file_nodes = val_file_nodes
        self.val_file_names = val_file_names
        # Per val file, the indices of its samples in `val_dataset` (one is drawn
        # per file per epoch), or None to draw one pooled sample.
        self._val_file_samples = None
        labels_idx = _dataset_labels_idx(val_dataset)
        if val_file_nodes is not None and val_file_names and labels_idx is not None:
            import numpy as np

            self._val_file_samples = [
                np.flatnonzero(labels_idx == f) for f in range(len(val_file_names))
            ]

        # Local disk config
        self.save_local = save_local
        self.local_save_dir = local_save_dir
        # Local viz image format: jpg yields much smaller files for batteries of
        # models on the same dataset (#644); png is the default.
        self._viz_ext, self._viz_fmt, self._viz_savefig_kwargs = (
            _resolve_viz_img_format(img_format)
        )

        # WandB config
        self.log_wandb = log_wandb
        self.wandb_modes = wandb_modes or ["direct"]
        # Box and mask overlays are per-node views; a centroid model only predicts
        # one center point per instance, so skip them there.
        if model_type == "centroid":
            per_node_modes = [m for m in self.wandb_modes if m in ("boxes", "masks")]
            if per_node_modes:
                logger.warning(
                    f"Skipping wandb viz modes {per_node_modes} for the centroid "
                    "model: they are per-node visualizations."
                )
                self.wandb_modes = [
                    m for m in self.wandb_modes if m not in per_node_modes
                ] or ["direct"]
        self.wandb_box_size = wandb_box_size
        self.wandb_confmap_threshold = wandb_confmap_threshold
        self.log_wandb_table = log_wandb_table

        # Auto-enable model-specific visualizations
        self.viz_pafs = model_type == "bottomup"
        self.viz_class_maps = model_type == "multi_class_bottomup"
        self.viz_center_heatmap = model_type == "bottomup_segmentation"
        self.viz_offsets = model_type == "bottomup_segmentation"
        # Colored grouped per-instance mask overlay (bottom-up seg only; the
        # grouped masks come from the offset-grouping in get_visualization_data).
        self.viz_instance_masks = model_type == "bottomup_segmentation"
        # GT-vs-prediction mask overlay for all segmentation model types.
        self.viz_gt_mask = model_type in (
            "bottomup_segmentation",
            "centered_instance_segmentation",
            "semantic_segmentation",
        )
        # The `embedding` model is skeleton-less (crop -> vector): the per-sample
        # keypoint/confmap viz makes no sense (and would crash on the missing
        # `get_visualization_data`). Instead render a 2D embedding-scatter panel
        # (SPEC §9), handled by a dedicated branch in `on_train_epoch_end`.
        self.viz_embedding = model_type == "embedding"
        # Max points per split in the scatter (spread across the set).
        self.embedding_scatter_n = 256
        # Crops per forward pass when the scatter embeds crops itself.
        self.embedding_scatter_batch_size = 32
        # Memory budget for the clean crops the scatter keeps between epochs (large
        # crops -> fewer, still evenly spaced, points).
        self.embedding_scatter_cache_bytes = 128 * 2**20
        # Clean crops per split, decoded on first use: {"train"/"val": crops | None}.
        self._embedding_crops = {}

        # Initialize renderers
        from sleap_nn.training.utils import MatplotlibRenderer, WandBRenderer

        self._mpl_renderer = MatplotlibRenderer()

        # Create wandb renderers for each enabled mode
        self._wandb_renderers = {}
        if log_wandb:
            for mode in self.wandb_modes:
                self._wandb_renderers[mode] = WandBRenderer(
                    mode=mode,
                    box_size=wandb_box_size,
                    confmap_threshold=wandb_confmap_threshold,
                )

    def _get_wandb_logger(self, trainer):
        """Get the WandbLogger from trainer's loggers."""
        from lightning.pytorch.loggers import WandbLogger

        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                return log
        return None

    def _get_viz_data(self, sample, split: str = "train"):
        """Get visualization data with all needed fields based on model type.

        Args:
            sample: A sample from the visualization dataset.
            split: ``"train"`` or ``"val"``: which per-file node sets restrict the
                sample to its own file's nodes (see ``train_file_nodes``).

        Returns:
            VisualizationData with appropriate fields populated.
        """
        # Build kwargs based on model type
        kwargs = {}
        if self.viz_pafs:
            kwargs["include_pafs"] = True
        if self.viz_class_maps:
            kwargs["include_class_maps"] = True
        if self.viz_center_heatmap:
            kwargs["include_center_heatmap"] = True
        if self.viz_offsets:
            kwargs["include_offsets"] = True
        if self.viz_gt_mask:
            kwargs["include_gt_mask"] = True
        if self.viz_instance_masks:
            kwargs["include_instance_masks"] = True

        # Access lightning_model lazily from model_trainer
        data = self.model_trainer.lightning_model.get_visualization_data(
            sample, **kwargs
        )
        node_sets = self.train_file_nodes if split == "train" else self.val_file_nodes
        if node_sets is not None and "labels_idx" in sample:
            data = _restrict_viz_nodes(data, node_sets[int(sample["labels_idx"])])
        return data

    def _save_local_viz(self, data, prefix: str, epoch: int):
        """Save visualization to local disk.

        Args:
            data: VisualizationData object.
            prefix: Filename prefix (e.g., "train", "validation").
            epoch: Current epoch number.
        """
        if not self.save_local or self.local_save_dir is None:
            return

        # Confmaps visualization
        fig = self._mpl_renderer.render(data)
        fig_path = self.local_save_dir / f"{prefix}.{epoch:04d}.{self._viz_ext}"
        fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
        plt.close(fig)

        # PAFs visualization (for bottomup models)
        if self.viz_pafs and data.pred_pafs is not None:
            fig = self._mpl_renderer.render_pafs(data)
            fig_path = (
                self.local_save_dir
                / f"{prefix}.pafs_magnitude.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

        # Class maps visualization (for multi_class_bottomup models)
        if self.viz_class_maps and data.pred_class_maps is not None:
            fig = self._render_class_maps(data)
            fig_path = (
                self.local_save_dir / f"{prefix}.class_maps.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

        # Center heatmap visualization (for segmentation models)
        if self.viz_center_heatmap and data.pred_center_heatmap is not None:
            fig = self._render_center_heatmap(data)
            fig_path = (
                self.local_save_dir
                / f"{prefix}.center_heatmap.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

        # Center-offset field visualization (for segmentation models)
        if self.viz_offsets and data.pred_offsets is not None:
            fig = self._mpl_renderer.render_offsets(data)
            fig_path = (
                self.local_save_dir / f"{prefix}.offsets.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

        # GT-vs-prediction foreground mask overlay (for segmentation models)
        if self.viz_gt_mask and data.gt_mask is not None:
            fig = self._mpl_renderer.render_gt_mask(data)
            fig_path = (
                self.local_save_dir / f"{prefix}.gt_mask.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

        # Colored grouped per-instance mask overlay (bottom-up segmentation)
        if self.viz_instance_masks and data.instance_masks is not None:
            fig = self._mpl_renderer.render_instance_masks(data)
            fig_path = (
                self.local_save_dir
                / f"{prefix}.instance_masks.{epoch:04d}.{self._viz_ext}"
            )
            fig.savefig(fig_path, format=self._viz_fmt, **self._viz_savefig_kwargs)
            plt.close(fig)

    def _render_class_maps(self, data):
        """Render class maps visualization.

        Args:
            data: VisualizationData with pred_class_maps populated.

        Returns:
            A matplotlib Figure object.
        """
        from sleap_nn.training.utils import plot_img, plot_confmaps

        img = data.image
        scale = 1.0
        if img.shape[0] < 512:
            scale = 2.0
        if img.shape[0] < 256:
            scale = 4.0

        fig = plot_img(img, dpi=72 * scale, scale=scale)
        plot_confmaps(
            data.pred_class_maps,
            output_scale=data.pred_class_maps.shape[0] / img.shape[0],
        )
        return fig

    def _render_center_heatmap(self, data):
        """Render center heatmap visualization for segmentation models.

        Args:
            data: VisualizationData with pred_center_heatmap populated.

        Returns:
            A matplotlib Figure object.
        """
        from sleap_nn.training.utils import plot_img, plot_confmaps

        img = data.image
        scale = 1.0
        if img.shape[0] < 512:
            scale = 2.0
        if img.shape[0] < 256:
            scale = 4.0

        fig = plot_img(img, dpi=72 * scale, scale=scale)
        plot_confmaps(
            data.pred_center_heatmap,
            output_scale=data.pred_center_heatmap.shape[0] / img.shape[0],
        )
        return fig

    def _log_wandb_viz(self, data, prefix: str, epoch: int, wandb_logger):
        """Log visualization to wandb.

        Args:
            data: VisualizationData object.
            prefix: Log prefix (e.g., "train", "val").
            epoch: Current epoch number.
            wandb_logger: WandbLogger instance.
        """
        if not self.log_wandb or wandb_logger is None:
            return

        from io import BytesIO
        from PIL import Image as PILImage

        log_dict = {}

        # Predictions panel. For segmentation models this IS the GT-vs-prediction
        # foreground overlay (issue #690): it is strictly more informative than the
        # bare prediction, and the confmap "masks" mode ("predictions_masks") does
        # not render for seg. So for seg we log ONLY that overlay under the standard
        # "predictions" key and skip the confmap modes and the separate "gt_mask"
        # key. Non-seg models keep the per-mode confmap renderers as before.
        if self.viz_gt_mask and data.gt_mask is not None:
            gt_mask_fig = self._mpl_renderer.render_gt_mask(data)
            buf = BytesIO()
            gt_mask_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(gt_mask_fig)
            gt_mask_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/predictions"] = wandb.Image(
                gt_mask_pil, caption=f"{prefix.title()} GT vs Pred Mask Epoch {epoch}"
            )
        else:
            # Render confmaps for each enabled mode
            for mode_name, renderer in self._wandb_renderers.items():
                suffix = "" if mode_name == "direct" else f"_{mode_name}"
                img = renderer.render(data, caption=f"{prefix.title()} Epoch {epoch}")
                log_dict[f"viz/{prefix}/predictions{suffix}"] = img

        # PAFs visualization (for bottomup models)
        if self.viz_pafs and data.pred_pafs is not None:
            pafs_fig = self._mpl_renderer.render_pafs(data)
            buf = BytesIO()
            pafs_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(pafs_fig)
            pafs_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/pafs"] = wandb.Image(
                pafs_pil, caption=f"{prefix.title()} PAFs Epoch {epoch}"
            )

        # Class maps visualization (for multi_class_bottomup models)
        if self.viz_class_maps and data.pred_class_maps is not None:
            class_fig = self._render_class_maps(data)
            buf = BytesIO()
            class_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(class_fig)
            class_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/class_maps"] = wandb.Image(
                class_pil, caption=f"{prefix.title()} Class Maps Epoch {epoch}"
            )

        # Center heatmap visualization (for segmentation models)
        if self.viz_center_heatmap and data.pred_center_heatmap is not None:
            center_fig = self._render_center_heatmap(data)
            buf = BytesIO()
            center_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(center_fig)
            center_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/center_heatmap"] = wandb.Image(
                center_pil,
                caption=f"{prefix.title()} Center Heatmap Epoch {epoch}",
            )

        # Center-offset field visualization (for segmentation models)
        if self.viz_offsets and data.pred_offsets is not None:
            offsets_fig = self._mpl_renderer.render_offsets(data)
            buf = BytesIO()
            offsets_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(offsets_fig)
            offsets_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/offsets"] = wandb.Image(
                offsets_pil,
                caption=f"{prefix.title()} Offset Direction Epoch {epoch}",
            )

        # (issue #690) The GT-vs-prediction overlay is now logged above under the
        # "predictions" key for segmentation models — no separate "gt_mask" panel.

        # Colored grouped per-instance mask overlay (bottom-up segmentation)
        if self.viz_instance_masks and data.instance_masks is not None:
            inst_fig = self._mpl_renderer.render_instance_masks(data)
            buf = BytesIO()
            inst_fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            buf.seek(0)
            plt.close(inst_fig)
            inst_pil = PILImage.open(buf)
            log_dict[f"viz/{prefix}/instance_masks"] = wandb.Image(
                inst_pil,
                caption=f"{prefix.title()} Instance Masks Epoch {epoch}",
            )

        if log_dict:
            log_dict["epoch"] = epoch
            wandb_logger.experiment.log(log_dict, commit=False)

        # Optionally log to table for backwards compatibility
        if self.log_wandb_table and "direct" in self._wandb_renderers:
            train_img = self._wandb_renderers["direct"].render(
                data, caption=f"{prefix.title()} Epoch {epoch}"
            )
            table_data = [[epoch, train_img]]
            columns = ["Epoch", prefix.title()]

            if self.viz_pafs and data.pred_pafs is not None:
                columns.append(f"{prefix.title()} PAFs")
                table_data[0].append(log_dict.get(f"viz/{prefix}/pafs"))

            if self.viz_class_maps and data.pred_class_maps is not None:
                columns.append(f"{prefix.title()} Class Maps")
                table_data[0].append(log_dict.get(f"viz/{prefix}/class_maps"))

            if self.viz_center_heatmap and data.pred_center_heatmap is not None:
                columns.append(f"{prefix.title()} Center Heatmap")
                table_data[0].append(log_dict.get(f"viz/{prefix}/center_heatmap"))

            if self.viz_offsets and data.pred_offsets is not None:
                columns.append(f"{prefix.title()} Offsets")
                table_data[0].append(log_dict.get(f"viz/{prefix}/offsets"))

            # (issue #690) gt_mask is now the "predictions" panel for seg; no
            # separate GT Mask table column.

            if self.viz_instance_masks and data.instance_masks is not None:
                columns.append(f"{prefix.title()} Instance Masks")
                table_data[0].append(log_dict.get(f"viz/{prefix}/instance_masks"))

            table = wandb.Table(columns=columns, data=table_data)
            wandb_logger.experiment.log(
                {f"predictions_table_{prefix}": table}, commit=False
            )

    def on_train_epoch_end(self, trainer, pl_module):
        """Generate and output all visualizations at epoch end.

        Args:
            trainer: PyTorch Lightning trainer.
            pl_module: Lightning module (not used, we use self.lightning_module).
        """
        if trainer.is_global_zero:
            epoch = trainer.current_epoch
            wandb_logger = self._get_wandb_logger(trainer) if self.log_wandb else None

            if self.viz_embedding:
                # Skeleton-less embedder: render a 2D embedding-scatter panel instead
                # of the per-sample keypoint viz (which has no meaning here and would
                # crash on the missing `get_visualization_data`).
                self._embedding_viz_epoch(epoch, wandb_logger, trainer=trainer)
            else:
                # Get ONE sample for train visualization
                train_sample = next(self.train_pipeline)
                # Run inference ONCE with all needed data
                train_data = self._get_viz_data(train_sample, "train")
                # Output to all destinations
                self._save_local_viz(train_data, "train", epoch)
                self._log_wandb_viz(train_data, "train", epoch, wandb_logger)

                if self._val_file_samples is not None:
                    # One validation sample of each file, a different one each
                    # epoch, on that file's nodes.
                    for name, samples in zip(
                        self.val_file_names, self._val_file_samples
                    ):
                        if not len(samples):
                            continue
                        i = int(samples[(epoch * 7919) % len(samples)])
                        val_data = self._get_viz_data(self.val_dataset[i], "val")
                        self._save_local_viz(val_data, f"validation.{name}", epoch)
                        self._log_wandb_viz(
                            val_data, f"val/{name}", epoch, wandb_logger
                        )
                else:
                    # Same for validation
                    val_sample = next(self.val_pipeline)
                    val_data = self._get_viz_data(val_sample, "val")
                    self._save_local_viz(val_data, "validation", epoch)
                    self._log_wandb_viz(val_data, "val", epoch, wandb_logger)

        # Sync all processes - barrier must be reached by ALL ranks
        trainer.strategy.barrier()

    # ── embedding-scatter viz (SPEC §9) ─────────────────────────────────────
    # Val points are the embeddings the validation pass just computed (kept by
    # `EmbeddingEvaluationCallback`), so plotting them costs no decode and no forward.
    # Train points (and val points on an epoch with no validation pass to reuse) are
    # embedded from clean crops, decoded once and kept, in chunks.
    @staticmethod
    def _evenly_spaced(total: int, n: int):
        """Up to ``n`` unique indices spread evenly over ``range(total)``.

        The index order may cluster by identity, so a prefix would not span the set.
        """
        import numpy as np

        return np.unique(np.linspace(0, total - 1, min(int(n), total)).astype(int))

    @classmethod
    def _sample_clean_crops(cls, dataset, n: int, max_bytes: Optional[int] = None):
        """Decode up to ``n`` un-augmented crops spread evenly across ``dataset``.

        The training dataset emits augmented contrastive views; the scatter reads a
        shallow copy with augmentation off, so it shows what the model embeds at
        eval / inference time. ``max_bytes`` caps the kept crops (fewer points for
        large crops).

        Returns:
            ``(images (M, C, H, W) float32, masks (M, 1, H, W) bool, groups (M,))``,
            or ``None`` if no crop could be read.
        """
        import copy

        import numpy as np
        import torch

        if dataset is None or not hasattr(dataset, "__len__") or len(dataset) == 0:
            return None
        if getattr(dataset, "apply_aug", False):
            dataset = copy.copy(dataset)
            dataset.apply_aug = False
        crop_size = getattr(dataset, "crop_size", None)
        if max_bytes is not None and crop_size:
            channels = 3 if getattr(dataset, "ensure_rgb", False) else 1
            per_crop = crop_size * crop_size * (4 * channels + 1)  # float32 + bool
            n = max(1, min(int(n), int(max_bytes) // per_crop))

        images, masks, groups = [], [], []
        for i in cls._evenly_spaced(len(dataset), n):
            try:
                sample = dataset[int(i)]
            except Exception:  # noqa: BLE001 — skip an unreadable crop, keep going
                continue
            images.append(sample["instance_image"].to(torch.float32))
            masks.append(sample["instance_mask"] > 0.5)
            # Color by the same global identity the retrieval metric evaluates on
            # (track name), not the training group_id (which may be a per-video
            # tracklet), so the scatter matches the reported rank1/mAP.
            groups.append(int(sample.get("global_group_id", sample["group_id"])))
        if not images:
            return None
        return torch.cat(images, 0), torch.cat(masks, 0), np.asarray(groups)

    def _clean_crops(self, split: str):
        """:meth:`_sample_clean_crops` of a split's viz dataset, decoded on first use."""
        if split not in self._embedding_crops:
            dataset = self.train_dataset if split == "train" else self.val_dataset
            self._embedding_crops[split] = self._sample_clean_crops(
                dataset, self.embedding_scatter_n, self.embedding_scatter_cache_bytes
            )
        return self._embedding_crops[split]

    def _embed_crops(self, module, crops):
        """Embed ``crops`` in chunks, as the val pass does (pre-projection).

        Returns ``(embeddings (M, D) float32, groups (M,))``, or ``(None, None)``.
        """
        import torch

        if crops is None:
            return None, None
        images, masks, groups = crops
        out = []
        was_training = module.training
        module.eval()
        try:
            with torch.no_grad():
                for start in range(0, len(images), self.embedding_scatter_batch_size):
                    chunk = slice(start, start + self.embedding_scatter_batch_size)
                    x = module._build_input(
                        images[chunk].to(device=module.device),
                        masks[chunk].to(device=module.device, dtype=torch.float32),
                    )
                    out.append(module.model(x)["EmbeddingHead"].float().cpu())
        finally:
            if was_training:
                module.train()
        return torch.cat(out, 0).numpy(), groups

    def _collected_val_embeddings(self, trainer, epoch: int):
        """This epoch's val-pass embeddings (evenly subsampled), or ``(None, None)``."""
        for callback in getattr(trainer, "callbacks", None) or []:
            if not isinstance(callback, EmbeddingEvaluationCallback):
                continue
            last = callback.last_val_embeddings
            if last is not None and last["epoch"] == epoch:
                idx = self._evenly_spaced(len(last["label"]), self.embedding_scatter_n)
                return last["embedding"][idx], last["label"][idx]
        return None, None

    @staticmethod
    def _reduce_to_2d(x):
        """Reduce ``(N, D)`` embeddings to ``(N, 2)`` (UMAP if available, else PCA)."""
        import numpy as np

        if x.shape[1] <= 2:
            out = np.zeros((x.shape[0], 2), dtype=np.float32)
            out[:, : x.shape[1]] = x
            return out, "raw"
        if x.shape[0] >= 10:
            try:
                import umap  # optional dependency

                reducer = umap.UMAP(
                    n_components=2,
                    n_neighbors=min(15, x.shape[0] - 1),
                    random_state=0,
                )
                return reducer.fit_transform(x).astype(np.float32), "umap"
            except Exception:  # noqa: BLE001 — fall back to dependency-free PCA
                pass
        import torch

        t = torch.from_numpy(x.astype("float32"))
        t = t - t.mean(0, keepdim=True)
        q = min(2, t.shape[0], t.shape[1])
        _, _, v = torch.pca_lowrank(t, q=q)
        proj = (t @ v[:, :2]).numpy()
        if proj.shape[1] < 2:  # degenerate (1 sample / 1 dim)
            proj = np.pad(proj, ((0, 0), (0, 2 - proj.shape[1])))
        return proj.astype(np.float32), "pca"

    def _embedding_viz_epoch(self, epoch: int, wandb_logger, trainer=None):
        """Render + save/log the 2D embedding scatter for this epoch."""
        import numpy as np

        module = self.model_trainer.lightning_model
        tr_emb, tr_grp = self._embed_crops(module, self._clean_crops("train"))
        va_emb, va_grp = self._collected_val_embeddings(trainer, epoch)
        if va_emb is None:
            # No validation pass this epoch to reuse.
            va_emb, va_grp = self._embed_crops(module, self._clean_crops("val"))
        parts = [
            (e, g) for e, g in ((tr_emb, tr_grp), (va_emb, va_grp)) if e is not None
        ]
        if not parts:
            logger.warning("Embedding viz: no crops to embed; skipping scatter.")
            return

        all_emb = np.concatenate([e for e, _ in parts], axis=0)
        all_grp = np.concatenate([g for _, g in parts], axis=0)
        n_train = tr_emb.shape[0] if tr_emb is not None else 0
        emb2d, method = self._reduce_to_2d(all_emb)

        fig = self._render_embedding_scatter(emb2d, all_grp, n_train, epoch, method)

        if self.save_local and self.local_save_dir is not None:
            fig_path = self.local_save_dir / f"embedding_scatter.{epoch:04d}.png"
            fig.savefig(fig_path, format="png", bbox_inches="tight")

        if self.log_wandb and wandb_logger is not None:
            from io import BytesIO
            from PIL import Image as PILImage

            buf = BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
            buf.seek(0)
            wandb_logger.experiment.log(
                {
                    "viz/embedding_scatter": wandb.Image(
                        PILImage.open(buf),
                        caption=f"Embedding ({method}) — epoch {epoch}",
                    )
                },
                commit=False,
            )
        plt.close(fig)

    @staticmethod
    def _render_embedding_scatter(emb2d, groups, n_train: int, epoch: int, method: str):
        """Scatter of 2D embeddings colored by identity (train faint, val bold)."""
        import numpy as np

        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        uniq = sorted(set(int(g) for g in groups.tolist()))
        cmap = plt.get_cmap("tab20")
        color_of = {g: cmap(i % 20) for i, g in enumerate(uniq)}
        colors = np.array([color_of[int(g)] for g in groups])

        tr = slice(0, n_train)
        va = slice(n_train, None)
        if n_train > 0:
            ax.scatter(
                emb2d[tr, 0],
                emb2d[tr, 1],
                c=colors[tr],
                s=12,
                alpha=0.35,
                linewidths=0,
            )
        if n_train < len(groups):
            ax.scatter(
                emb2d[va, 0],
                emb2d[va, 1],
                c=colors[va],
                s=44,
                alpha=0.95,
                edgecolors="black",
                linewidths=0.5,
            )
        n_val = len(groups) - n_train
        ax.set_title(
            f"Embedding ({method}) — epoch {epoch}\n"
            f"{len(uniq)} ids · train○ {n_train} · val● {n_val}"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        return fig


class WandBGalleryCallback(Callback):
    """W&B prediction gallery for box detectors, top-down and bottom-up pose models.

    On by default whenever W&B logging is on (``trainer_config.wandb.gallery``).
    At the end of a validation epoch (rank 0 only, no barrier) it logs:

    * ``viz/gallery/val``: a fixed panel of validation samples with ground truth and
      predictions. The panel is chosen once (on the first event) from the val
      dataset's sample metadata by :func:`~sleap_nn.training.gallery.select_panel`
      (stratified by val file, a seeded "typical" draw plus the "hard" samples), and
      the same images are logged at every event, so the W&B step slider shows the
      same samples improving. Detectors: frames with native W&B boxes
      (``ground_truth`` / ``predictions`` with scores, toggled and filtered in the
      viewer). Pose: crops drawn with OpenCV on the crop's own skeleton (its file's
      nodes and edges), with the median error in the caption. Bottom-up pose
      (``"instances"``): whole frames with the grouped predicted animals over the
      ground truth, drawn with sleap-io's renderer (Skia), with the ground-truth and
      predicted animal counts and the median error of greedily paired animals in
      the caption; the "hard" samples are the frames with the most animals.
    * ``viz/gallery/train``: the first samples of the first training batch after the
      previous validation, exactly as the loader produced them (augmented), with
      their targets; ``bbox_detr`` frames are resized to that step's multi-scale size
      as the model received them.
    * ``viz/gallery/seconds`` (wall time of the event) and ``viz/gallery/bytes``
      (JPEG bytes logged so far).

    Cost: one no-grad forward over the panel per event, in chunks of
    ``batch_size``, eager even when the model is compiled (no recompilation for a new
    batch size), under the trainer's precision context, with the weights the
    validation pass used (EMA swaps out at ``on_validation_end``, after this hook).
    Events are capped at about ``max_logs`` per run (a stride over the planned
    validations) and by a time budget: an event is skipped while the gallery's
    running time would exceed ``max_fraction`` of the training time so far (runs that
    validate every few seconds). The first and the last planned validation always
    log. Panel frames are decoded, downscaled and JPEG-encoded once; each event
    only re-encodes the boxes (detectors) or the drawn crops / frames (pose).

    It never changes training: Python, NumPy, torch CPU and CUDA RNG states and every
    submodule's train/eval mode are restored after each hook, and the panel and
    training samples are drawn without touching the training loaders. Any error
    inside the gallery is logged once as a warning and turns the gallery off for the
    rest of the run; training continues.

    Attributes:
        kind: ``"bbox"`` (box detectors), ``"keypoints"`` (centered instance) or
            ``"instances"`` (bottom-up models: whole frames, grouped animals).
        size: Maximum validation panel size.
        max_logs: Approximate maximum number of logging events per run.
        train_size: Training samples shown per event.
        frame_long_side: Whole frames (detectors, bottom-up) are downscaled to this
            long side.
        max_fraction: Time budget of the events, as a fraction of training time.
        enabled: False after an error (or when W&B is not configured).
    """

    def __init__(
        self,
        kind: str,
        val_names: Sequence[str],
        train_names: Sequence[str],
        val_labs: Optional[Sequence[Optional[str]]] = None,
        train_labs: Optional[Sequence[Optional[str]]] = None,
        val_file_nodes: Optional[List[List[int]]] = None,
        train_file_nodes: Optional[List[List[int]]] = None,
        val_edges: Optional[List[list]] = None,
        train_edges: Optional[List[list]] = None,
        categories: Optional[Sequence[str]] = None,
        size: int = 64,
        max_logs: int = 50,
        train_size: int = 8,
        frame_long_side: int = 640,
        max_fraction: float = 0.01,
    ):
        """Initialize the gallery.

        Args:
            kind: ``"bbox"``, ``"keypoints"`` or ``"instances"``.
            val_names: Display name of every validation labels file.
            train_names: Display name of every training labels file.
            val_labs: Optional lab (or other group) per validation file, shown in
                captions.
            train_labs: The same per training file.
            val_file_nodes: Per validation file, the model channels of its nodes
                (multi-skeleton pose heads); ``None``: every channel.
            train_file_nodes: The same per training file.
            val_edges: Per validation file, skeleton edges as model channel pairs.
            train_edges: The same per training file.
            categories: Box class names (detectors); default: the module's
                ``categories``.
            size: Maximum validation panel size.
            max_logs: Approximate maximum number of logging events per run.
            train_size: Training samples shown per event.
            frame_long_side: Whole frames (detectors, bottom-up) are downscaled to
                this long side.
            max_fraction: Time budget: skip an event while the events so far plus
                the last event's time would exceed this fraction of the elapsed
                training time (the one-time panel load is not counted).
        """
        super().__init__()
        if kind not in ("bbox", "keypoints", "instances"):
            raise ValueError(f"Unknown gallery kind {kind!r}.")
        self.kind = kind
        self.val_names = list(val_names)
        self.train_names = list(train_names)
        self.val_labs = list(val_labs or [None] * len(self.val_names))
        self.train_labs = list(train_labs or [None] * len(self.train_names))
        self.val_file_nodes = val_file_nodes
        self.train_file_nodes = train_file_nodes
        self.val_edges = val_edges
        self.train_edges = train_edges
        self.categories = list(categories) if categories else None
        self.size = int(size)
        self.max_logs = max(1, int(max_logs))
        self.train_size = int(train_size)
        self.frame_long_side = int(frame_long_side)
        self.max_fraction = float(max_fraction)
        self.enabled = True
        self._panel = None  # list of panel sample dicts (CPU)
        self._panel_images = None  # (N, 1, C, H, W) uint8 CPU
        self._train = None  # captured training samples (pinned CPU) + event
        self._need_train = True
        self._val_count = 0  # validation epochs seen (sanity check excluded)
        self._stride = None
        self._planned = None
        self._events = 0
        self._bytes = 0
        #: Wall time of every logging event (seconds; the first includes the
        #: panel load, also kept in ``panel_seconds``).
        self.event_seconds = []
        self.panel_seconds = 0.0
        self.skipped_for_budget = 0
        self._t0 = None
        self._cache_dir = None

    # ── hooks ──────────────────────────────────────────────────────────────
    def on_train_start(self, trainer, pl_module):
        """Start the clock of the time budget."""
        self._t0 = time.perf_counter()

    def teardown(self, trainer, pl_module, stage):
        """Remove the cached panel JPEGs."""
        import shutil

        if self._cache_dir is not None:
            shutil.rmtree(self._cache_dir, ignore_errors=True)
            self._cache_dir = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Copy the first samples of the first batch after a validation (async)."""
        if not (self.enabled and self._need_train and trainer.is_global_zero):
            return
        self._need_train = False
        self._guarded(self._capture_train, trainer, pl_module, batch)

    def on_validation_end(self, trainer, pl_module):
        """Capture the next training batch."""
        if not trainer.sanity_checking:
            self._need_train = True

    def on_validation_epoch_end(self, trainer, pl_module):
        """Log the gallery (rank 0, capped frequency)."""
        if not self.enabled or trainer.sanity_checking or not trainer.is_global_zero:
            return
        count = self._val_count
        self._val_count += 1
        if not self._should_log(trainer, count):
            return
        if self._over_budget(count):
            self.skipped_for_budget += 1
            return
        self._guarded(self._log_event, trainer, pl_module)

    # ── scheduling ─────────────────────────────────────────────────────────
    def _planned_validations(self, trainer) -> Optional[int]:
        max_epochs = getattr(trainer, "max_epochs", None)
        if max_epochs is None or max_epochs < 0:
            return None
        every = getattr(trainer, "check_val_every_n_epoch", None) or 1
        per_epoch = 1
        interval = getattr(trainer, "val_check_interval", 1.0)
        if isinstance(interval, float) and 0 < interval < 1:
            per_epoch = int(math.floor(1.0 / interval))
        return max(1, int(math.ceil(max_epochs / every)) * per_epoch)

    def _should_log(self, trainer, count: int) -> bool:
        if self._stride is None:
            self._planned = self._planned_validations(trainer)
            self._stride = (
                1
                if self._planned is None
                else max(1, math.ceil(self._planned / self.max_logs))
            )
        if self._planned is None and self._events >= self.max_logs:
            # Unknown run length: halve the rate each time the cap is reached.
            self._stride *= 2
            self.max_logs *= 2
        return count % self._stride == 0 or self._is_last(count)

    def _is_last(self, count: int) -> bool:
        return self._planned is not None and count == self._planned - 1

    def _over_budget(self, count: int) -> bool:
        """Would this event push the events' time over ``max_fraction``?"""
        if not self.event_seconds or self._t0 is None or self._is_last(count):
            return False
        spent = sum(self.event_seconds) - self.panel_seconds
        last = self.event_seconds[-1]
        if len(self.event_seconds) == 1:
            last -= self.panel_seconds
        elapsed = time.perf_counter() - self._t0
        return spent + last > self.max_fraction * elapsed

    # ── safety ─────────────────────────────────────────────────────────────
    def _guarded(self, fn, trainer, pl_module, *args):
        """Run ``fn`` with RNG states and module modes restored; never raise."""
        import random

        import numpy as np

        device = getattr(pl_module, "device", None)
        cuda = device is not None and device.type == "cuda"
        states = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if cuda else None,
        )
        modes = [(m, m.training) for m in pl_module.modules()]
        try:
            fn(trainer, pl_module, *args)
        except Exception as e:  # noqa: BLE001 -- the gallery must never stop training
            self.enabled = False
            logger.warning(
                f"W&B gallery turned off for this run after an error: "
                f"{type(e).__name__}: {e}"
            )
        finally:
            for m, mode in modes:
                m.training = mode
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            if cuda:
                torch.cuda.set_rng_state(states[3], device)

    @staticmethod
    def _wandb_logger(trainer):
        from lightning.pytorch.loggers import WandbLogger

        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                return log
        return None

    @staticmethod
    def _val_dataset(trainer):
        loaders = trainer.val_dataloaders
        if isinstance(loaders, (list, tuple)):
            loaders = loaders[0]
        return getattr(loaders, "dataset", None), getattr(loaders, "batch_size", None)

    @property
    def _image_key(self) -> str:
        """The batch key of the model input: whole frames or instance crops."""
        return "instance_image" if self.kind == "keypoints" else "image"

    # ── training samples ───────────────────────────────────────────────────
    def _capture_train(self, trainer, pl_module, batch):
        key = self._image_key
        if not isinstance(batch, dict) or key not in batch:
            return
        k = min(self.train_size, int(batch[key].shape[0]))
        if k <= 0:
            return
        keys = [key, "labels_idx", "video_idx", "frame_idx"]
        keys += {
            "bbox": ["bboxes", "bbox_classes", "num_instances"],
            "keypoints": ["instance", "node_weights"],
            "instances": ["instances", "num_instances"],
        }[self.kind]
        out = {}
        for name in keys:
            t = batch.get(name)
            if not isinstance(t, torch.Tensor):
                continue
            t = t[:k]
            if t.is_cuda:
                dst = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                dst.copy_(t, non_blocking=True)
                out[name] = dst
            else:
                out[name] = t.clone()
        event = None
        if out[key].is_pinned():
            event = torch.cuda.Event()
            event.record()
        size = None
        sizes = getattr(pl_module, "multi_scale_sizes", None)
        if self.kind == "bbox" and sizes:
            from sleap_nn.data.detr_augmentation import batch_scale

            # `_train_input` resizes this step's batch to this size.
            size = tuple(batch_scale(trainer.global_step, sizes))
        self._train = {"tensors": out, "event": event, "size": size}

    def _train_images(self, categories) -> list:
        import numpy as np

        from sleap_nn.training import gallery

        if self._train is None:
            return []
        if self._train["event"] is not None:
            self._train["event"].synchronize()
        t = self._train["tensors"]
        key = self._image_key
        images = []
        for i in range(t[key].shape[0]):
            img = gallery.to_rgb_uint8(t[key][i])
            f = int(t["labels_idx"][i]) if "labels_idx" in t else 0
            name = self.train_names[f] if f < len(self.train_names) else f"train{f}"
            lab = self.train_labs[f] if f < len(self.train_labs) else None
            v = int(t["video_idx"][i]) if "video_idx" in t else -1
            fr = int(t["frame_idx"][i]) if "frame_idx" in t else -1
            if self.kind == "bbox":
                n = int(t["num_instances"][i]) if "num_instances" in t else None
                boxes = t["bboxes"][i].float().numpy()[:n]
                classes = (
                    t["bbox_classes"][i].numpy()[:n] if "bbox_classes" in t else None
                )
                h, w = img.shape[:2]
                extra = f"input {h}x{w}"
                size = self._train["size"]
                if size is not None and tuple(size) != (h, w):
                    sy, sx = size[0] / h, size[1] / w
                    img = gallery.cv2.resize(
                        img, (size[1], size[0]), interpolation=gallery.cv2.INTER_LINEAR
                    )
                    boxes = boxes * np.array([sx, sy, sx, sy], dtype=np.float32)
                    extra = f"input {size[0]}x{size[1]} (multi-scale)"
                cap = gallery.caption(name, lab, v, fr, f"{extra}, {n} boxes")
                images.append(
                    gallery.bbox_wandb_image(
                        img,
                        boxes,
                        cap,
                        categories,
                        gt_classes=classes,
                        long_side=self.frame_long_side,
                    )
                )
            elif self.kind == "instances":
                gt = self._frame_instances(t["instances"][i], t.get("num_instances"), i)
                gt = self._only_nodes(gt, self._nodes(self.train_file_nodes, f, None))
                edges = self.train_edges[f] if self.train_edges else []
                drawn = gallery.draw_instances(
                    img, edges, gt=gt, long_side=self.frame_long_side
                )
                h, w = img.shape[:2]
                cap = gallery.caption(
                    name, lab, v, fr, f"input {h}x{w}, {len(gt)} instances"
                )
                images.append(gallery.keypoint_wandb_image(drawn, cap))
            else:
                kpts = t["instance"][i].reshape(-1, 2).float().numpy()
                nodes = self._nodes(self.train_file_nodes, f, kpts.shape[0])
                if "node_weights" in t:
                    w = t["node_weights"][i].reshape(-1).float().numpy()
                    nodes = [n for n in nodes if w[n] > 0]
                edges = self.train_edges[f] if self.train_edges else []
                drawn = gallery.draw_keypoints(img, nodes, edges, gt=kpts)
                cap = gallery.caption(name, lab, v, fr, f"{len(nodes)} target nodes")
                images.append(gallery.keypoint_wandb_image(drawn, cap))
        self._train = None
        return images

    def _categories(self, pl_module) -> list:
        return self.categories or list(
            getattr(pl_module, "categories", None) or ["object"]
        )

    @staticmethod
    def _nodes(file_nodes, f: int, k: Optional[int]) -> Optional[list]:
        if file_nodes is not None and f < len(file_nodes):
            return list(file_nodes[f])
        return None if k is None else list(range(k))

    @staticmethod
    def _frame_instances(instances, num_instances=None, i: int = 0):
        """``(n, K, 2)`` numpy instances of one sample's ``instances`` tensor."""
        import numpy as np

        arr = instances.float().cpu().numpy()
        arr = arr.reshape(-1, arr.shape[-2], 2)
        if num_instances is not None:
            n = num_instances[i] if getattr(num_instances, "ndim", 0) else num_instances
            arr = arr[: int(n)]
        return arr[np.isfinite(arr).all(axis=-1).any(axis=-1)]

    @staticmethod
    def _only_nodes(instances, nodes: Optional[list]):
        """``instances`` with the nodes outside ``nodes`` set to NaN (``None``: all)."""
        import numpy as np

        if nodes is None:
            return instances
        out = np.full_like(instances, np.nan)
        out[:, nodes] = instances[:, nodes]
        return out

    # ── validation panel ───────────────────────────────────────────────────
    def _panel_metadata(self, dataset):
        """``(groups, hardness)`` of the val dataset's samples, from metadata only."""
        import numpy as np

        from sleap_nn.training import gallery

        table = getattr(dataset, "table", None)
        if self.kind == "keypoints" and table is not None and hasattr(table, "box"):
            return (
                np.asarray(table.labels_idx),
                gallery.instance_hardness(table.box, table.labels_idx),
            )
        samples = getattr(dataset, "lf_idx_list", None)
        if samples is None:
            n = len(dataset)
            return np.zeros(n, dtype=int), None
        groups, boxes, counts = [], [], []
        for i in range(len(samples)):
            s = samples[i]
            groups.append(int(s.get("labels_idx", 0)))
            boxes.append(s.get("bboxes", np.zeros((0, 4))))
            if self.kind == "instances":
                counts.append(self._sample_count(dataset, s))
        groups = np.asarray(groups)
        hardness = None
        if self.kind == "bbox":
            hardness = gallery.box_hardness(boxes, groups)
        elif self.kind == "instances" and all(c is not None for c in counts):
            hardness = gallery.instance_count_hardness(counts)
        return np.asarray(groups), hardness

    @staticmethod
    def _sample_count(dataset, sample) -> Optional[int]:
        """Number of labeled animals in a whole-frame sample (``None``: unknown).

        From the sample's cached instances, else from its labeled frame.
        """
        if sample.get("is_negative", False):
            return 0
        instances = sample.get("instances")
        if instances is None:
            labels_list = getattr(dataset, "labels_list", None)
            try:
                lf = labels_list[sample["labels_idx"]][sample["lf_idx"]]
            except (TypeError, KeyError, IndexError):
                return None
            instances = lf.instances
        return sum(1 for inst in instances if not inst.is_empty)

    def _build_panel(self, trainer):
        from sleap_nn.training import gallery

        dataset, batch_size = self._val_dataset(trainer)
        if dataset is None or len(dataset) == 0:
            raise RuntimeError("no validation dataset to draw a gallery from")
        self._batch_size = max(1, int(batch_size or 16))
        groups, hardness = self._panel_metadata(dataset)
        names = self.val_names or ["val"]
        picks = gallery.select_panel(groups, names, self.size, hardness)
        key = self._image_key
        if self.kind == "bbox":
            import tempfile

            self._cache_dir = tempfile.mkdtemp(prefix="sleap_nn_gallery_")
        panel, images = [], []
        for idx, role in picks:
            s = dataset[idx]
            img = s[key]
            images.append(img if img.dim() == 4 else img.unsqueeze(0))
            item = {
                "file": int(s.get("labels_idx", 0)),
                "video": int(s.get("video_idx", -1)),
                "frame": int(s.get("frame_idx", -1)),
                "role": role,
            }
            if self.kind == "bbox":
                n = int(s["num_instances"])
                item["gt"] = s["bboxes"][:n].float().numpy()
                item["gt_classes"] = s["bbox_classes"][:n].numpy()
                # The frame never changes: downscale and encode it once.
                path = f"{self._cache_dir}/val_{len(panel):03d}.jpg"
                scale, _ = gallery.encode_display_jpeg(
                    gallery.to_rgb_uint8(img), path, self.frame_long_side
                )
                item["cached"] = (path, scale)
            elif self.kind == "instances":
                item["gt"] = self._frame_instances(
                    s["instances"], s.get("num_instances")
                )
            else:
                item["gt"] = s["instance"].reshape(-1, 2).float().numpy()
            panel.append(item)
        self._panel = panel
        self._panel_images = torch.stack(images, 0)
        logger.info(
            f"W&B gallery: {len(panel)} validation samples from "
            f"{len(set(p['file'] for p in panel))} file(s); stride "
            f"{self._stride} over {self._planned} planned validations."
        )

    def _val_images(self, trainer, pl_module) -> list:
        import contextlib

        import numpy as np

        from sleap_nn.training import gallery

        pl_module.eval()
        preds = []
        with contextlib.ExitStack() as stack:
            # Eager even if the network is compiled: a new batch size would
            # recompile it. `set_stance` takes effect when called, so it is entered
            # into the stack at once (its exit restores the previous stance).
            set_stance = getattr(torch.compiler, "set_stance", None)
            if set_stance is not None:
                stack.enter_context(set_stance("force_eager"))
            plugin = getattr(trainer, "precision_plugin", None)
            if plugin is not None and hasattr(plugin, "forward_context"):
                stack.enter_context(plugin.forward_context())
            stack.enter_context(torch.no_grad())
            for start in range(0, len(self._panel), self._batch_size):
                x = self._panel_images[start : start + self._batch_size].to(
                    pl_module.device, non_blocking=True
                )
                if self.kind == "bbox":
                    preds += gallery.predict_boxes(pl_module, x)
                elif self.kind == "instances":
                    preds += gallery.predict_instances(pl_module, x)
                else:
                    pts, vals = gallery.predict_keypoints(pl_module, x)
                    preds += list(zip(pts, vals))

        categories = self._categories(pl_module)
        images = []
        for item, img_t, pred in zip(self._panel, self._panel_images, preds):
            f = item["file"]
            name = self.val_names[f] if f < len(self.val_names) else f"val{f}"
            lab = self.val_labs[f] if f < len(self.val_labs) else None
            if self.kind == "bbox":
                boxes, scores = pred
                extra = f"GT {len(item['gt'])}, pred>=0.5 {int((scores >= 0.5).sum())}"
                cap = gallery.caption(
                    name, lab, item["video"], item["frame"], extra, item["role"]
                )
                images.append(
                    gallery.bbox_wandb_image(
                        None,
                        item["gt"],
                        cap,
                        categories,
                        pred_boxes=boxes,
                        pred_scores=scores,
                        gt_classes=item["gt_classes"],
                        cached=item["cached"],
                    )
                )
            elif self.kind == "instances":
                img = gallery.to_rgb_uint8(img_t)
                pts, _ = pred
                nodes = self._nodes(self.val_file_nodes, f, None)
                gt = self._only_nodes(item["gt"], nodes)
                pts = self._only_nodes(pts, nodes)
                edges = self.val_edges[f] if self.val_edges else []
                err = gallery.instance_error(gt, pts)
                # Count animals with a found node: class-map grouping returns one
                # slot per class, found or not.
                n_pred = int(np.isfinite(pts).all(-1).any(-1).sum()) if pts.size else 0
                extra = f"GT {len(gt)}, pred {n_pred}"
                if np.isfinite(err):
                    extra += f", err {err:.1f}px"
                drawn = gallery.draw_instances(
                    img, edges, gt=gt, pred=pts, long_side=self.frame_long_side
                )
                cap = gallery.caption(
                    name, lab, item["video"], item["frame"], extra, item["role"]
                )
                images.append(gallery.keypoint_wandb_image(drawn, cap))
            else:
                img = gallery.to_rgb_uint8(img_t)
                pts, vals = pred
                nodes = self._nodes(self.val_file_nodes, f, pts.shape[0])
                edges = self.val_edges[f] if self.val_edges else []
                err = gallery.keypoint_error(item["gt"], pts, nodes)
                side = max(img.shape[:2])
                extra = (
                    f"err {err:.1f}px ({100 * err / side:.1f}% crop)"
                    if np.isfinite(err)
                    else "no GT"
                )
                drawn = gallery.draw_keypoints(
                    img, nodes, edges, gt=item["gt"], pred=pts, pred_values=vals
                )
                cap = gallery.caption(
                    name, lab, item["video"], item["frame"], extra, item["role"]
                )
                images.append(gallery.keypoint_wandb_image(drawn, cap))
        return images

    def _log_event(self, trainer, pl_module):
        import os

        wandb_logger = self._wandb_logger(trainer)
        if wandb_logger is None:
            self.enabled = False
            return
        t0 = time.perf_counter()
        if self._panel is None:
            self._build_panel(trainer)
            self.panel_seconds = time.perf_counter() - t0
        val_images = self._val_images(trainer, pl_module)
        train_images = self._train_images(self._categories(pl_module))
        for img in val_images + train_images:
            path = getattr(img, "_path", None)
            if path and os.path.exists(path):
                self._bytes += os.path.getsize(path)
        log = {"viz/gallery/val": val_images, "epoch": trainer.current_epoch}
        if train_images:
            log["viz/gallery/train"] = train_images
        wandb_logger.experiment.log(log, commit=False)
        # The event's time includes the log call (W&B copies the media files there).
        seconds = time.perf_counter() - t0
        self.event_seconds.append(seconds)
        self._events += 1
        wandb_logger.experiment.log(
            {"viz/gallery/seconds": seconds, "viz/gallery/bytes": self._bytes},
            commit=False,
        )
        logger.info(
            f"W&B gallery: event {self._events} ({len(val_images)} val, "
            f"{len(train_images)} train images) in {seconds:.2f} s; "
            f"{self._bytes / 2**20:.1f} MiB logged so far."
        )


class MatplotlibSaver(Callback):
    """Callback for saving images rendered with matplotlib during training.

    This is useful for saving visualizations of the training to disk. It will be called
    at the end of each epoch.

    Attributes:
        plot_fn: Function with no arguments that returns a matplotlib figure handle.
        save_folder: Path to a directory to save images to.
        prefix: String that will be prepended to the filenames. This is useful for
            indicating which dataset the visualization was sampled from.

    Notes:
        This will save images with the naming pattern:
            "{save_folder}/{prefix}.{epoch}.png"
        or:
            "{save_folder}/{epoch}.png"
        if a prefix is not specified.
    """

    def __init__(
        self,
        save_folder: str,
        plot_fn: Callable[[], matplotlib.figure.Figure],
        prefix: Optional[str] = None,
    ):
        """Initialize callback."""
        self.save_folder = save_folder
        self.plot_fn = plot_fn
        self.prefix = prefix
        super().__init__()

    def on_train_epoch_end(self, trainer, pl_module):
        """Save figure at the end of each epoch."""
        if trainer.is_global_zero:
            # Call plotting function.
            figure = self.plot_fn()

            # Build filename.
            prefix = ""
            if self.prefix is not None:
                prefix = self.prefix + "."
            figure_path = (
                Path(self.save_folder) / f"{prefix}{trainer.current_epoch:04d}.png"
            ).as_posix()

            # Save rendered figure.
            figure.savefig(figure_path, format="png")
            plt.close(figure)

        # Sync all processes after file I/O
        trainer.strategy.barrier()


def _close_zmq_socket(callback: Callback, linger: int) -> None:
    """Close a ZMQ callback's socket once; safe to repeat and to call from `__del__`."""
    socket = getattr(callback, "socket", None)
    if socket is not None and not socket.closed:
        socket.close(linger=linger)


class TrainingControllerZMQ(Callback):
    """Lightning callback to receive control commands during training via ZMQ.

    This is typically used to allow SLEAP GUI interface (SLEAP LossViewer)
    to dynamically control the training process (stopping early) by publishing commands to a ZMQ socket.

    Attributes:
        address: ZMQ socket address to subscribe to.
        topic: Topic filter for messages.
        timeout: Poll timeout in milliseconds (pyzmq's unit) when checking for new
            messages after each training batch. The default, 0, checks without
            waiting: a message published since the last check is already queued on
            the socket, so nothing is missed, and training never sits idle here.
    """

    def __init__(self, address="tcp://127.0.0.1:9000", topic="", poll_timeout=0):
        """Initialize the controller callback by connecting to the specified ZMQ PUB socket."""
        super().__init__()
        self.address = address
        self.topic = topic
        self.timeout = poll_timeout

        # One process-wide context (the ZMQ convention), never terminated here. A
        # context owned by this callback is finalized by the cyclic GC together with
        # the Trainer that holds the callback. The GC clears the context's weak socket
        # registry before running finalizers, so when the context's finalizer runs
        # first, its `term()` waits forever for a socket it can no longer close.
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.subscribe(self.topic)
        self.socket.connect(self.address)
        logger.info(
            f"Training controller subscribed to: {self.address} (topic: {self.topic})"
        )

    def teardown(self, trainer, pl_module, stage):
        """Close the socket when the run ends."""
        _close_zmq_socket(self, linger=0)

    def on_exception(self, trainer, pl_module, exception):
        """Close the socket when the run fails (Lightning skips `teardown` then)."""
        _close_zmq_socket(self, linger=0)

    def __del__(self):
        """Close the socket if the run never got to close it."""
        _close_zmq_socket(self, linger=0)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Called at the end of each training batch."""
        if trainer.is_global_zero:
            if self.socket.poll(self.timeout, zmq.POLLIN):
                msg = jsonpickle.decode(self.socket.recv_string())
                logger.info(f"Received control message: {msg}")

                # Stop training
                if msg.get("command") == "stop":
                    trainer.should_stop = True

        # Propagate should_stop to all ranks via all_reduce so every rank
        # exits the training loop together.  trainer.strategy.barrier()
        # synchronises execution position but does not copy the value of
        # should_stop; reduce_boolean_decision performs an all_reduce so
        # every rank receives the same True/False decision.  For single-GPU
        # training this is a no-op identical to the previous behaviour.
        trainer.should_stop = trainer.strategy.reduce_boolean_decision(
            trainer.should_stop, all=False
        )

    #         # Adjust learning rate # TODO: check if we need lr
    #         elif msg.get("command") == "set_lr":
    #             self.set_lr(trainer, pl_module, msg["lr"])

    # def set_lr(self, trainer, pl_module, new_lr):
    #     """Set learning rate for all parameter groups."""
    #     optimizer = trainer.optimizers[0]  # Assuming single optimizer
    #     if not isinstance(new_lr, (float, np.float32, np.float64)):
    #         new_lr = float(np.array(new_lr).astype(np.float64))

    #     logger.info(f"Setting learning rate to {new_lr}")
    #     for param_group in optimizer.param_groups:
    #         param_group["lr"] = new_lr


class ProgressReporterZMQ(Callback):
    """Callback to publish training progress events to a ZMQ PUB socket.

    This is used to publish training metrics to the given socket.

    Attributes:
        address: The ZMQ address to publish to, e.g., "tcp://127.0.0.1:9001".
        what: Identifier tag for the type of training job (e.g., model name or job type).
    """

    def __init__(self, address="tcp://127.0.0.1:9001", what=""):
        """Initialize the progress reporter callback by connecting to the specified ZMQ PUB socket."""
        super().__init__()
        self.address = address
        self.what = what

        # Process-wide context; see `TrainingControllerZMQ.__init__` for why.
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.connect(self.address)

        logger.info(
            f"ProgressReporterZMQ publishing to {self.address} for '{self.what}'"
        )

    # How long the shared context keeps delivering queued messages (e.g. "train_end")
    # in the background after the socket is closed at the end of a run.
    flush_ms = 1000

    def teardown(self, trainer, pl_module, stage):
        """Close the socket when the run ends; queued messages still go out."""
        _close_zmq_socket(self, linger=self.flush_ms)

    def on_exception(self, trainer, pl_module, exception):
        """Close the socket when the run fails (Lightning skips `teardown` then)."""
        _close_zmq_socket(self, linger=self.flush_ms)

    def __del__(self):
        """Close the socket if the run never got to close it."""
        _close_zmq_socket(self, linger=0)

    def send(self, event: str, logs=None, **kwargs):
        """Send a message over ZMQ."""
        msg = dict(what=self.what, event=event, logs=logs, **kwargs)
        self.socket.send_string(jsonpickle.encode(msg))

    def on_train_start(self, trainer, pl_module):
        """Called at the beginning of training process."""
        if trainer.is_global_zero:
            # Include WandB URL if available
            wandb_url = None
            if wandb.run is not None:
                wandb_url = wandb.run.url
            self.send("train_begin", wandb_url=wandb_url)
        trainer.strategy.barrier()

    def on_train_end(self, trainer, pl_module):
        """Called at the end of training process."""
        if trainer.is_global_zero:
            self.send("train_end")
        trainer.strategy.barrier()

    def on_train_epoch_start(self, trainer, pl_module):
        """Called at the beginning of each epoch."""
        if trainer.is_global_zero:
            self.send("epoch_begin", epoch=trainer.current_epoch)
        trainer.strategy.barrier()

    def on_train_epoch_end(self, trainer, pl_module):
        """Called at the end of each epoch."""
        # Access callback_metrics BEFORE the is_global_zero guard so all
        # ranks participate in the implicit all_reduce that fires when
        # sync_dist=True metrics are first read.  Only rank 0 sends ZMQ.
        logs = trainer.callback_metrics
        if trainer.is_global_zero:
            self.send(
                "epoch_end", epoch=trainer.current_epoch, logs=self._sanitize_logs(logs)
            )
        trainer.strategy.barrier()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Called at the beginning of each training batch."""
        if trainer.is_global_zero:
            self.send("batch_start", batch=batch_idx)
        trainer.strategy.barrier()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Called at the end of each training batch."""
        # Access callback_metrics BEFORE the is_global_zero guard so all
        # ranks participate in the implicit all_reduce that fires when
        # sync_dist=True metrics are first read.  Only rank 0 sends ZMQ.
        logs = trainer.callback_metrics
        if trainer.is_global_zero:
            self.send(
                "batch_end",
                epoch=trainer.current_epoch,
                batch=batch_idx,
                logs=self._sanitize_logs(logs),
            )
        trainer.strategy.barrier()

    def _sanitize_logs(self, logs):
        """Convert any torch tensors to Python floats for serialization."""
        return {
            k: float(v.item()) if hasattr(v, "item") else v for k, v in logs.items()
        }


def _is_eval_epoch(trainer, eval_frequency: int) -> bool:
    """Whether this validation epoch is scored (every ``eval_frequency`` epochs)."""
    return (
        trainer.current_epoch + 1
    ) % eval_frequency == 0 and not trainer.sanity_checking


def _val_sampler(trainer):
    """The sampler of the (first) val dataloader, or None."""
    dataloaders = trainer.val_dataloaders
    if isinstance(dataloaders, (list, tuple)):
        dataloaders = dataloaders[0] if dataloaders else None
    return getattr(dataloaders, "sampler", None)


def _gather_val_entries(trainer, gts: list, preds: list):
    """Every rank's collected val entries, in val-set order.

    A collective under DDP: every rank must call it. DDP shards the val set with a
    ``DistributedSampler``, so each rank holds only its shard and scoring rank 0's
    lists alone measured ``1 / world_size`` of the val set. Validation steps append
    one ``(gt, pred)`` pair per val sample, in sampler order, and an unshuffled
    sampler deals sample ``i`` to rank ``i % world_size``; interleaving the ranks'
    lists therefore restores val-set order, and the padding the sampler appends to
    even out the shards (repeats of the first samples) is whatever lies past
    ``len(dataset)``. When the lists do not line up one-to-one with the sampler (e.g.
    the tiling sampler) the ranks' lists are concatenated as they are.

    Top-down entries carry a ``crop_id`` counted per rank; the gathered entries are
    renumbered so every crop stays its own pseudo-frame (:func:`_eval_frame_idx`).
    A single process returns its own lists.
    """
    import torch.distributed as dist
    from torch.utils.data import DistributedSampler

    if not (dist.is_available() and dist.is_initialized()) or (trainer.world_size <= 1):
        return gts, preds
    gathered = [None] * trainer.world_size
    dist.all_gather_object(gathered, (gts, preds))
    sampler = _val_sampler(trainer)
    aligned = (
        isinstance(sampler, DistributedSampler)
        and not sampler.shuffle
        and all(
            len(rank_gts) == len(rank_preds) == sampler.num_samples
            for rank_gts, rank_preds in gathered
        )
    )
    if aligned:
        n = len(sampler.dataset)
        out_gts = [r[0][i] for i in range(sampler.num_samples) for r in gathered][:n]
        out_preds = [r[1][i] for i in range(sampler.num_samples) for r in gathered][:n]
    else:
        out_gts = [gt for rank_gts, _ in gathered for gt in rank_gts]
        out_preds = [pred for _, rank_preds in gathered for pred in rank_preds]
    if len(out_gts) == len(out_preds):
        out_gts = [
            {**gt, "crop_id": i} if "crop_id" in gt else gt
            for i, gt in enumerate(out_gts)
        ]
        out_preds = [
            {**pred, "crop_id": i} if "crop_id" in pred else pred
            for i, pred in enumerate(out_preds)
        ]
    return out_gts, out_preds


def _eval_frame_idx(entry: dict) -> int:
    """The frame index an epoch-end eval entry is scored under.

    Top-down (centered-instance) entries are one per crop, in that crop's own
    coordinates, and tagged with a ``crop_id`` shared by the prediction and its GT
    instance. Each crop is scored as its own pseudo-frame so it is matched only
    against its own instance: pooling a frame's crops under one ``frame_idx`` made
    every GT crop of a frame pair with that frame's LAST prediction (``sio.Labels``
    keeps the last of duplicate frames), halving mOKS on multi-animal data.
    """
    crop_id = entry.get("crop_id")
    return int(crop_id) if crop_id is not None else int(entry["frame_idx"])


@dataclass
class ValFile:
    """One validation labels file, for per-file epoch-end evaluation.

    Attributes:
        name: Display name; metrics are logged as ``eval/<name>/*``.
        videos: The file's own ``labels.videos`` (val entries' ``video_idx``
            indexes them).
        node_names: The model nodes this file is scored on, in model order.
    """

    name: str
    videos: list
    node_names: List[str]


def select_nodes(
    node_names: Sequence[str], spec: Union[str, Sequence[str], None]
) -> List[str]:
    """The nodes of ``node_names`` a node spec picks, in ``node_names`` order.

    ``spec`` is a list of node names, or a string prefix (e.g. ``"lab_a/"``)
    selecting every node whose name starts with it; ``None`` selects every node.

    Raises:
        ValueError: If a listed node is not in ``node_names`` or nothing is
            selected.
    """
    if spec is None:
        return list(node_names)
    if isinstance(spec, str):
        out = [n for n in node_names if n.startswith(spec)]
        if not out:
            raise ValueError(f"No node name starts with the prefix {spec!r}.")
        return out
    spec = list(spec)
    missing = [n for n in spec if n not in node_names]
    if missing:
        raise ValueError(f"Nodes {missing} are not model nodes.")
    if not spec:
        raise ValueError("An empty node list selects no node.")
    keep = set(spec)
    return [n for n in node_names if n in keep]


class EpochEndEvaluationCallback(Callback):
    """Callback to run full evaluation metrics at end of validation epochs.

    This callback collects predictions and ground truth during validation,
    then runs the full evaluation pipeline (OKS, mAP, PCK, etc.) and logs
    metrics to WandB.

    Attributes:
        skeleton: sio.Skeleton for creating instances.
        videos: List of sio.Video objects.
        eval_frequency: Run evaluation every N epochs (default: 1).
        oks_stddev: OKS standard deviation (default: 0.025).
        oks_scale: Optional OKS scale override.
        metrics_to_log: List of metric keys to log.
    """

    # The nested `Evaluator.evaluate()` scalars `_log_metrics` reads.
    _LOGGED_METRICS = {
        "mOKS": ("mOKS",),
        "voc_metrics": ("oks_voc.mAP", "oks_voc.mAR"),
        "distance_metrics": ("avg", "p50", "p95", "p99"),
        "pck_metrics": ("mPCK", "PCK@5", "PCK@10"),
        "visibility_metrics": ("precision", "recall"),
        # Present only with ``norm_scale`` (Evaluator's opt-in metrics).
        "normalized_distance_metrics": ("p50", "p95", "miss_rate"),
    }

    def __init__(
        self,
        skeleton: "sio.Skeleton",
        videos: list,
        eval_frequency: int = 1,
        oks_stddev: float = 0.025,
        oks_scale: Optional[float] = None,
        metrics_to_log: Optional[list] = None,
        val_files: Optional[List["ValFile"]] = None,
        norm_scale: Optional[str] = None,
        norm_missing_error: float = 1.0,
        norm_pad_frac: float = 0.0,
    ):
        """Initialize the callback.

        Args:
            skeleton: sio.Skeleton for creating instances.
            videos: List of sio.Video objects (of the first val file when there
                are several; ``val_files`` then carries every file's own).
            eval_frequency: Run evaluation every N epochs (default: 1).
            oks_stddev: OKS standard deviation (default: 0.025).
            oks_scale: Optional OKS scale override.
            metrics_to_log: List of metric keys to log. If None, logs all available.
            val_files: One :class:`ValFile` per validation labels file, when there
                are several. Entries carrying ``labels_idx`` are then keyed by
                ``(labels_idx, video_idx, frame_idx)`` against their own file's
                videos; the pooled ``eval/val/*`` metrics cover every file on the
                full skeleton, and each file is also scored alone on its own nodes
                (``eval/<name>/*``) with the unweighted mean over files logged as
                ``eval/macro/*``.
            norm_scale: Opt-in error relative to instance size (``"bbox"`` /
                ``"points"``, see :meth:`Evaluator.normalized_distance_metrics`), logged
                as ``<prefix>/norm_distance/p50``, ``p95`` and ``miss_rate``. ``None``
                (default) logs nothing new.
            norm_missing_error: Error of an unpredicted labeled point (scale units).
            norm_pad_frac: Padding of a points box, fraction of its longest side.
        """
        import numpy as np
        import sleap_io as sio

        super().__init__()
        self.skeleton = skeleton
        self.videos = videos
        self.val_files = list(val_files) if val_files and len(val_files) > 1 else None
        if self.val_files is not None:
            # Pooled labels hold every file's videos: file `f`'s video `v` is
            # `self.videos[self._video_offsets[f] + v]`.
            self._video_offsets = np.cumsum(
                [0] + [len(f.videos) for f in self.val_files[:-1]]
            ).tolist()
            self.videos = [v for f in self.val_files for v in f.videos]
            self._file_node_idx = [
                [skeleton.node_names.index(n) for n in f.node_names]
                for f in self.val_files
            ]
            self._file_skeletons = [
                sio.Skeleton(nodes=list(f.node_names), name=f.name)
                for f in self.val_files
            ]
        self.eval_frequency = eval_frequency
        self.oks_stddev = oks_stddev
        self.oks_scale = oks_scale
        self.norm_scale = norm_scale
        self.norm_missing_error = norm_missing_error
        self.norm_pad_frac = norm_pad_frac
        self.metrics_to_log = metrics_to_log or [
            "mOKS",
            "oks_voc.mAP",
            "oks_voc.mAR",
            "distance/avg",
            "distance/p50",
            "distance/p95",
            "distance/p99",
            "mPCK",
            "PCK@5",
            "PCK@10",
            "visibility_precision",
            "visibility_recall",
        ]
        if norm_scale is not None and metrics_to_log is None:
            self.metrics_to_log += ["norm/p50", "norm/p95", "norm/miss_rate"]

    def on_validation_epoch_start(self, trainer, pl_module):
        """Enable prediction collection on scored epochs (not the sanity check)."""
        if trainer.sanity_checking:
            return
        pl_module._collect_val_predictions = _is_eval_epoch(
            trainer, self.eval_frequency
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        """Run evaluation and log metrics at end of validation epoch.

        Under DDP every rank's val shard is gathered and rank 0 scores the whole val
        set; its metrics are then broadcast so every rank exposes the same values to
        ``ModelCheckpoint`` / ``EarlyStopping`` (which run, and must agree, on every
        rank).
        """
        scored = _is_eval_epoch(trainer, self.eval_frequency)
        gts, preds = pl_module.val_ground_truth, pl_module.val_predictions
        if scored:
            gts, preds = _gather_val_entries(trainer, gts, preds)
        metrics = file_metrics = None
        if scored and trainer.is_global_zero:
            metrics = self._evaluate(gts, preds, trainer.current_epoch)
            if self.val_files is not None:
                file_metrics = self._evaluate_files(gts, preds, trainer.current_epoch)
        if scored:
            metrics = trainer.strategy.broadcast(metrics, src=0)
            self._log_metrics(trainer, metrics or {}, trainer.current_epoch)
            if self.val_files is not None:
                file_metrics = trainer.strategy.broadcast(file_metrics, src=0)
                self._log_file_metrics(
                    trainer, file_metrics or {}, trainer.current_epoch
                )

        # Every rank clears its own lists (they only fill on scored epochs).
        pl_module._collect_val_predictions = False
        pl_module.val_predictions = []
        pl_module.val_ground_truth = []

        # Sync all processes - barrier must be reached by ALL ranks
        trainer.strategy.barrier()

    def _evaluate(
        self,
        gts: list,
        preds: list,
        epoch: int,
        file_idx: Optional[int] = None,
    ) -> Optional[dict]:
        """Score the val entries; the metrics ``_log_metrics`` reads, or None.

        With ``file_idx`` the entries are one val file's, scored on that file's
        nodes only (:class:`ValFile`).
        """
        import sleap_io as sio
        import numpy as np
        from sleap_nn.evaluation import Evaluator

        where = "" if file_idx is None else f" ({self.val_files[file_idx].name})"
        if not preds or not gts:
            logger.warning(f"No predictions collected for epoch-end evaluation{where}")
            return None
        try:
            # Build sio.Labels from accumulated predictions and ground truth
            pred_labels = self._build_pred_labels(preds, sio, np, file_idx)
            gt_labels = self._build_gt_labels(gts, sio, np, file_idx)

            # Check if we have valid frames to evaluate
            if len(pred_labels) == 0:
                logger.warning(
                    "No valid predictions for epoch-end evaluation "
                    "(all predictions may be empty or NaN)"
                )
                return None
            evaluator = Evaluator(
                ground_truth_instances=gt_labels,
                predicted_instances=pred_labels,
                oks_stddev=self.oks_stddev,
                oks_scale=self.oks_scale,
                user_labels_only=False,  # All validation frames are "user" frames
                norm_scale=self.norm_scale,
                norm_missing_error=self.norm_missing_error,
                norm_pad_frac=self.norm_pad_frac,
            )
            metrics = evaluator.evaluate()
            logger.info(
                f"Epoch {epoch} evaluation{where}: "
                f"PCK@5={metrics['pck_metrics']['PCK@5']:.4f}, "
                f"mOKS={metrics['mOKS']['mOKS']:.4f}, "
                f"mAP={metrics['voc_metrics']['oks_voc.mAP']:.4f}"
            )
        except Exception as e:
            logger.warning(f"Epoch-end evaluation failed{where}: {e}")
            return None
        # Only the scalars `_log_metrics` reads cross the broadcast (the full result
        # also holds per-instance arrays).
        return {
            group: {key: metrics[group][key] for key in keys}
            for group, keys in self._LOGGED_METRICS.items()
            if group in metrics
        }

    def _evaluate_files(self, gts: list, preds: list, epoch: int) -> Optional[dict]:
        """Score each val file alone: ``{name: metrics or None}``, or None.

        Only entries that carry ``labels_idx`` can be attributed to a file; when
        none does (a pipeline that does not emit it), only the pooled metrics are
        logged.
        """
        if not any("labels_idx" in g for g in gts):
            if not getattr(self, "_warned_no_labels_idx", False):
                logger.warning(
                    "Per-file epoch-end evaluation needs `labels_idx` in the val "
                    "batches (the warp centered-instance pipeline emits it); logging "
                    "pooled eval/val/* metrics only."
                )
                self._warned_no_labels_idx = True
            return None
        out = {}
        for f, val_file in enumerate(self.val_files):
            f_gts = [g for g in gts if g.get("labels_idx") == f]
            f_preds = [p for p in preds if p.get("labels_idx") == f]
            out[val_file.name] = (
                self._evaluate(f_gts, f_preds, epoch, file_idx=f) if f_gts else None
            )
        return out

    def _entry_video(self, entry: dict):
        """The ``sio.Video`` of an entry: its own file's when it has ``labels_idx``."""
        v = int(entry["video_idx"])
        if self.val_files is not None:
            v += self._video_offsets[int(entry.get("labels_idx", 0))]
        return self.videos[v]

    def _file_skeleton(self, file_idx: Optional[int]):
        """The skeleton entries are scored on: a val file's nodes, or all."""
        return self.skeleton if file_idx is None else self._file_skeletons[file_idx]

    def _file_view(self, points, file_idx: Optional[int], skeleton):
        """``(points, skeleton)`` restricted to a val file's nodes (last axis -2)."""
        if file_idx is None or points is None:
            return points, skeleton
        return (
            points[..., self._file_node_idx[file_idx], :],
            self._file_skeletons[file_idx],
        )

    def _build_pred_labels(
        self, predictions: list, sio, np, file_idx: Optional[int] = None
    ) -> "sio.Labels":
        """Convert prediction dicts to sio.Labels (on one file's nodes if given)."""
        skeleton = self.skeleton
        labeled_frames = []
        for pred in predictions:
            pred_peaks = pred["pred_peaks"]
            pred_scores = pred["pred_scores"]
            if file_idx is not None and pred_peaks is not None:
                node_idx = self._file_node_idx[file_idx]
                pred_peaks, skeleton = self._file_view(pred_peaks, file_idx, skeleton)
                if pred_scores is not None:
                    pred_scores = pred_scores[..., node_idx]

            # Handle NaN/missing predictions
            if pred_peaks is None or (
                isinstance(pred_peaks, np.ndarray) and np.isnan(pred_peaks).all()
            ):
                continue

            # Handle multi-instance predictions (bottomup)
            if len(pred_peaks.shape) == 2:
                # Single instance: (n_nodes, 2) -> (1, n_nodes, 2)
                pred_peaks = pred_peaks.reshape(1, -1, 2)
                pred_scores = pred_scores.reshape(1, -1)

            instances = []
            for inst_idx in range(len(pred_peaks)):
                inst_points = pred_peaks[inst_idx]
                inst_scores = pred_scores[inst_idx] if pred_scores is not None else None

                # Skip if all NaN
                if np.isnan(inst_points).all():
                    continue

                inst = sio.PredictedInstance.from_numpy(
                    points_data=inst_points,
                    skeleton=skeleton,
                    point_scores=(
                        inst_scores
                        if inst_scores is not None
                        else np.ones(len(inst_points))
                    ),
                    score=(
                        float(np.nanmean(inst_scores))
                        if inst_scores is not None
                        else 1.0
                    ),
                )
                instances.append(inst)

            if instances:
                lf = sio.LabeledFrame(
                    video=self._entry_video(pred),
                    frame_idx=_eval_frame_idx(pred),
                    instances=instances,
                )
                labeled_frames.append(lf)

        return sio.Labels(
            videos=self.videos,
            skeletons=[self._file_skeleton(file_idx)],
            labeled_frames=labeled_frames,
        )

    def _build_gt_labels(
        self, ground_truth: list, sio, np, file_idx: Optional[int] = None
    ) -> "sio.Labels":
        """Convert ground truth dicts to sio.Labels (on one file's nodes if given)."""
        skeleton = self.skeleton
        labeled_frames = []
        for gt in ground_truth:
            instances = []
            gt_instances, skeleton = self._file_view(
                gt["gt_instances"], file_idx, self.skeleton
            )

            # Handle shape variations
            if len(gt_instances.shape) == 2:
                # (n_nodes, 2) -> (1, n_nodes, 2)
                gt_instances = gt_instances.reshape(1, -1, 2)

            for i in range(min(gt["num_instances"], len(gt_instances))):
                inst_data = gt_instances[i]
                if np.isnan(inst_data).all():
                    continue
                inst = sio.Instance.from_numpy(
                    points_data=inst_data,
                    skeleton=skeleton,
                )
                instances.append(inst)

            if instances:
                lf = sio.LabeledFrame(
                    video=self._entry_video(gt),
                    frame_idx=_eval_frame_idx(gt),
                    instances=instances,
                )
                labeled_frames.append(lf)

        return sio.Labels(
            videos=self.videos,
            skeletons=[self._file_skeleton(file_idx)],
            labeled_frames=labeled_frames,
        )

    def _log_file_metrics(self, trainer, file_metrics: dict, epoch: int):
        """Log each val file's metrics as ``eval/<name>/*`` and their mean.

        ``eval/macro/*`` is the unweighted mean over the files that were scored
        (NaN values skipped), so each file counts once whatever its size. A file
        whose evaluation failed or was empty gets the worst values under its own
        name and is left out of the mean.
        """
        import numpy as np

        scored = []
        for val_file in self.val_files:
            m = file_metrics.get(val_file.name)
            self._log_metrics(trainer, m or {}, epoch, prefix=f"eval/{val_file.name}")
            if m:
                scored.append(m)
        macro = {}
        for group, keys in self._LOGGED_METRICS.items():
            macro[group] = {}
            for key in keys:
                vals = [
                    float(m[group][key])
                    for m in scored
                    if m.get(group, {}).get(key) is not None
                    and np.isfinite(m[group][key])
                ]
                macro[group][key] = float(np.mean(vals)) if vals else float("nan")
        self._log_metrics(trainer, macro if scored else {}, epoch, prefix="eval/macro")

    def _log_metrics(self, trainer, metrics: dict, epoch: int, prefix="eval/val"):
        """Populate callback_metrics for ModelCheckpoint, then log to WandB.

        Runs on every rank (each rank's checkpointer reads ``callback_metrics``);
        wandb logging happens on rank 0 only. An empty ``metrics`` (a failed or
        empty evaluation) sets every tracked key to its worst value. Keys are
        ``<prefix>/<metric>`` (``eval/val/mOKS``, ...).
        """
        import numpy as np
        import torch
        from lightning.pytorch.loggers import WandbLogger

        def _get(metrics, group, key):
            return metrics.get(group, {}).get(key)

        # (metrics_to_log name, callback/wandb key, raw value, higher_is_better)
        candidates = [
            ("mOKS", f"{prefix}/mOKS", _get(metrics, "mOKS", "mOKS"), True),
            (
                "oks_voc.mAP",
                f"{prefix}/oks_voc_mAP",
                _get(metrics, "voc_metrics", "oks_voc.mAP"),
                True,
            ),
            (
                "oks_voc.mAR",
                f"{prefix}/oks_voc_mAR",
                _get(metrics, "voc_metrics", "oks_voc.mAR"),
                True,
            ),
            (
                "distance/avg",
                f"{prefix}/distance/avg",
                _get(metrics, "distance_metrics", "avg"),
                False,
            ),
            (
                "distance/p50",
                f"{prefix}/distance/p50",
                _get(metrics, "distance_metrics", "p50"),
                False,
            ),
            (
                "distance/p95",
                f"{prefix}/distance/p95",
                _get(metrics, "distance_metrics", "p95"),
                False,
            ),
            (
                "distance/p99",
                f"{prefix}/distance/p99",
                _get(metrics, "distance_metrics", "p99"),
                False,
            ),
            ("mPCK", f"{prefix}/mPCK", _get(metrics, "pck_metrics", "mPCK"), True),
            ("PCK@5", f"{prefix}/PCK_5", _get(metrics, "pck_metrics", "PCK@5"), True),
            (
                "PCK@10",
                f"{prefix}/PCK_10",
                _get(metrics, "pck_metrics", "PCK@10"),
                True,
            ),
            (
                "visibility_precision",
                f"{prefix}/visibility_precision",
                _get(metrics, "visibility_metrics", "precision"),
                True,
            ),
            (
                "visibility_recall",
                f"{prefix}/visibility_recall",
                _get(metrics, "visibility_metrics", "recall"),
                True,
            ),
            # Opt-in (``norm_scale``): error / instance scale, missing points counted.
            # "distance" in the key keeps the W&B best-summary direction lower-is-better.
            (
                "norm/p50",
                f"{prefix}/norm_distance/p50",
                _get(metrics, "normalized_distance_metrics", "p50"),
                False,
            ),
            (
                "norm/p95",
                f"{prefix}/norm_distance/p95",
                _get(metrics, "normalized_distance_metrics", "p95"),
                False,
            ),
            (
                "norm/miss_rate",
                f"{prefix}/norm_distance/miss_rate",
                _get(metrics, "normalized_distance_metrics", "miss_rate"),
                False,
            ),
        ]
        tracked = [c for c in candidates if c[0] in self.metrics_to_log]

        # Expose every tracked metric to ModelCheckpoint/EarlyStopping via
        # callback_metrics (this runs in on_validation_epoch_end, before the
        # ModelCheckpoint save in on_validation_end, so the value is
        # available). ALWAYS populate the key -- a NaN/missing value (no
        # matched instances this epoch) falls back to the worst possible
        # value for that metric's direction (0.0 for higher-is-better scores
        # in [0, 1]; +inf for lower-is-better pixel distances) instead of
        # leaving the key unset, which would crash ModelCheckpoint on the
        # first epoch a run monitors it.
        for _name, ck_key, raw_value, higher_is_better in tracked:
            worst = 0.0 if higher_is_better else float("inf")
            fv = (
                worst
                if (raw_value is None or np.isnan(raw_value))
                else float(raw_value)
            )
            trainer.callback_metrics[ck_key] = torch.as_tensor(fv)

        wandb_logger = None
        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                wandb_logger = log
                break

        if wandb_logger is None or not trainer.is_global_zero:
            return

        log_dict = {"epoch": epoch}
        for _name, ck_key, raw_value, _higher_is_better in tracked:
            if raw_value is not None and not np.isnan(raw_value):
                log_dict[ck_key] = raw_value

        wandb_logger.experiment.log(log_dict, commit=False)

        # Update best metrics in summary (excluding epoch)
        for key, value in log_dict.items():
            if key == "epoch":
                continue
            # Create summary key like "best/eval/val/mOKS"
            summary_key = f"best/{key}"
            current_best = wandb_logger.experiment.summary.get(summary_key)
            # For distance metrics, lower is better; for others, higher is better
            is_distance = "distance" in key
            if current_best is None:
                wandb_logger.experiment.summary[summary_key] = value
            elif is_distance and value < current_best:
                wandb_logger.experiment.summary[summary_key] = value
            elif not is_distance and value > current_best:
                wandb_logger.experiment.summary[summary_key] = value


# `match_centroids` now lives in `sleap_nn.evaluation` (centroid-only distance
# evaluation subsystem). Re-exported here so existing callback imports/tests
# keep working.
from sleap_nn.evaluation import match_centroids  # noqa: E402


class SegmentationEvaluationCallback(Callback):
    """Per-epoch instance-level mask-IoU evaluation for segmentation models.

    Mirrors :class:`CentroidEvaluationCallback`: it flips
    ``pl_module._collect_val_predictions`` on at validation start so the
    segmentation ``validation_step`` collects per-instance predicted and
    ground-truth masks on a shared preprocessed grid (recovered by grouping the
    predicted/GT heads for bottom-up, or the single centered-crop mask for
    top-down), then matches them with the SAME IoU matcher used by the
    post-training mask evaluator (:func:`sleap_nn.evaluation.match_masks`) and logs
    instance-level mask-IoU + detection metrics to wandb. This complements the
    coarse ``val/fg_iou`` with a metric that is sensitive to instance grouping
    (over-/under-segmentation surfaces as false positives/negatives).

    The callback is a no-op unless ``trainer_config.eval.enabled`` is set (it is
    only attached then), so default runs are unaffected.

    Attributes:
        eval_frequency: Run evaluation every N epochs (default: 1).
        match_threshold: IoU threshold in (0, 1] for a matched mask pair to count
            as a true positive (default: 0.5).
    """

    def __init__(
        self,
        eval_frequency: int = 1,
        match_threshold: float = 0.5,
        foreground: bool = False,
    ):
        """Initialize the callback.

        Args:
            eval_frequency: Run evaluation every N epochs (default: 1).
            match_threshold: IoU threshold in (0, 1] for a matched mask pair to
                count as a true positive. The shared
                ``trainer_config.eval.match_threshold`` defaults to 50.0 (a
                centroid pixel distance), which is never a valid IoU, so any value
                outside (0, 1] falls back to 0.5. Ignored when ``foreground`` is
                True (semantic mode does not match, so there is no threshold).
            foreground: If True, run whole-frame foreground (semantic
                segmentation) evaluation instead of instance matching: union each
                image's masks into one foreground mask and score IoU / clDice /
                boundary-IoU directly, with NO Hungarian matching and no IoU
                threshold. Used for the ``semantic_segmentation`` model type.
        """
        super().__init__()
        self.eval_frequency = eval_frequency
        self.foreground = bool(foreground)
        if match_threshold is None or not (0.0 < float(match_threshold) <= 1.0):
            match_threshold = 0.5
        self.match_threshold = float(match_threshold)

    def on_validation_epoch_start(self, trainer, pl_module):
        """Enable prediction collection on scored epochs (not the sanity check)."""
        if trainer.sanity_checking:
            return
        pl_module._collect_val_predictions = _is_eval_epoch(
            trainer, self.eval_frequency
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        """Run mask-IoU evaluation and log metrics at end of validation epoch.

        Under DDP every rank's val shard is gathered, rank 0 scores the whole val
        set, and its metrics are broadcast so every rank's checkpointer sees them.
        """
        scored = _is_eval_epoch(trainer, self.eval_frequency)
        gts, preds = pl_module.val_ground_truth, pl_module.val_predictions
        if scored:
            gts, preds = _gather_val_entries(trainer, gts, preds)
        metrics = None
        if scored and trainer.is_global_zero:
            metrics = self._evaluate(gts, preds, trainer.current_epoch)
        if scored:
            metrics = trainer.strategy.broadcast(metrics, src=0) or {}
            if self.foreground:
                self._log_metrics_foreground(trainer, metrics, trainer.current_epoch)
            else:
                self._log_metrics(trainer, metrics, trainer.current_epoch)

        # Every rank clears its own lists (they only fill on scored epochs).
        pl_module._collect_val_predictions = False
        pl_module.val_predictions = []
        pl_module.val_ground_truth = []

        trainer.strategy.barrier()

    def _evaluate(self, gts: list, preds: list, epoch: int) -> Optional[dict]:
        """Score the val entries (foreground or instance mode), or None."""
        if not preds or not gts:
            logger.warning(
                "No predictions collected for segmentation epoch-end evaluation"
            )
            return None
        try:
            if self.foreground:
                metrics = self._compute_metrics_foreground(preds, gts)
                logger.info(
                    f"Epoch {epoch} semantic (foreground) "
                    f"evaluation: fg_mean_iou={metrics['fg_mean_iou']:.4f}, "
                    f"fg_mean_cldice={metrics['fg_mean_cldice']:.4f}, "
                    f"fg_mean_boundary_iou="
                    f"{metrics['fg_mean_boundary_iou']:.4f}, "
                    f"frames={metrics['n_frames']}"
                )
            else:
                metrics = self._compute_metrics(preds, gts)
                logger.info(
                    f"Epoch {epoch} segmentation evaluation: "
                    f"mask_mean_iou={metrics['mask_mean_iou']:.4f}, "
                    f"mask_mean_cldice={metrics['mask_mean_cldice']:.4f}, "
                    f"precision={metrics['precision']:.4f}, "
                    f"recall={metrics['recall']:.4f}"
                )
        except Exception as e:
            logger.warning(f"Segmentation epoch-end evaluation failed: {e}")
            return None
        return metrics

    def _compute_metrics(self, predictions: list, ground_truth: list) -> dict:
        """Match collected per-instance masks by IoU and aggregate metrics.

        ``predictions`` and ``ground_truth`` are appended in lockstep by the
        seg ``validation_step``; each entry is ``{"masks": [bool (H, W), ...]}``
        for one image/crop, with predicted and GT masks on the SAME grid.
        """
        import numpy as np
        from sleap_nn.evaluation import mask_cldice, match_masks

        ious: list = []
        cldices: list = []
        tp = fp = fn = 0
        n_gt = 0
        for pred, gt in zip(predictions, ground_truth):
            pred_masks = pred.get("masks", [])
            gt_masks = gt.get("masks", [])
            n_gt += len(gt_masks)
            matched_pred, matched_gt, unmatched_pred, unmatched_gt, pair_ious = (
                match_masks(pred_masks, gt_masks, min_iou=self.match_threshold)
            )
            ious.extend(float(x) for x in pair_ious)
            # Centerline Dice over the matched pairs (connectivity/width-aware,
            # fairer than IoU for thin structures). NaN (scikit-image missing) skipped.
            for pi, gj in zip(matched_pred, matched_gt):
                cd = mask_cldice(pred_masks[pi], gt_masks[gj])
                if not np.isnan(cd):
                    cldices.append(cd)
            tp += len(pair_ious)
            fp += len(unmatched_pred)
            fn += len(unmatched_gt)

        mask_mean_iou = float(np.mean(ious)) if ious else float("nan")
        mask_mean_cldice = float(np.mean(cldices)) if cldices else float("nan")
        # Misses (unmatched GT) contribute IoU 0 -> a recall-sensitive mean.
        mask_mean_iou_all_gt = (float(np.sum(ious)) / n_gt) if n_gt else float("nan")
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "mask_mean_iou": mask_mean_iou,
            "mask_mean_iou_all_gt": mask_mean_iou_all_gt,
            "mask_mean_cldice": mask_mean_cldice,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_tp": tp,
            "n_fp": fp,
            "n_fn": fn,
        }

    @staticmethod
    def _union_masks(masks: list):
        """Union a list of boolean masks into one foreground mask.

        Masks are already on the same (stride) grid, but are OR-ed onto a
        max-H/W canvas defensively. Returns ``None`` for an empty list.
        """
        import numpy as np

        arrs = [np.asarray(m, dtype=bool) for m in masks]
        if not arrs:
            return None
        h = max(a.shape[0] for a in arrs)
        w = max(a.shape[1] for a in arrs)
        canvas = np.zeros((h, w), dtype=bool)
        for a in arrs:
            canvas[: a.shape[0], : a.shape[1]] |= a
        return canvas

    def _compute_metrics_foreground(
        self, predictions: list, ground_truth: list
    ) -> dict:
        """Whole-frame foreground metrics (semantic mode) — no matching.

        Unions each collected image's predicted and GT masks into one foreground
        mask, then scores IoU / clDice / boundary-IoU directly. Images whose GT
        foreground is empty are skipped (nothing to score), mirroring the
        post-training ``match_method="semantic"`` evaluator. Predicted-but-empty
        foregrounds still count (a missed frame scores IoU/clDice 0 against a
        non-empty GT). ``fg_frame_recall`` is the fraction of scored frames on
        which the model predicted ANY foreground.
        """
        import numpy as np
        from sleap_nn.evaluation import _boundary_iou, _mask_iou, mask_cldice

        ious: list = []
        cldices: list = []
        bious: list = []
        n_frames = 0
        n_pred_present = 0
        for pred, gt in zip(predictions, ground_truth):
            gt_fg = self._union_masks(gt.get("masks", []))
            if gt_fg is None or not gt_fg.any():
                continue
            pred_fg = self._union_masks(pred.get("masks", []))
            if pred_fg is None:
                pred_fg = np.zeros_like(gt_fg)
            n_frames += 1
            if pred_fg.any():
                n_pred_present += 1
            ious.append(_mask_iou(pred_fg, gt_fg))
            cd = mask_cldice(pred_fg, gt_fg)
            if not np.isnan(cd):
                cldices.append(cd)
            bious.append(_boundary_iou(pred_fg, gt_fg))

        return {
            "fg_mean_iou": float(np.mean(ious)) if ious else float("nan"),
            "fg_mean_cldice": float(np.mean(cldices)) if cldices else float("nan"),
            "fg_mean_boundary_iou": float(np.mean(bious)) if bious else float("nan"),
            "fg_frame_recall": (
                (n_pred_present / n_frames) if n_frames else float("nan")
            ),
            "n_frames": n_frames,
        }

    def _log_metrics_foreground(self, trainer, metrics: dict, epoch: int):
        """Log whole-frame foreground (semantic) metrics to WandB."""
        import numpy as np
        import torch
        from lightning.pytorch.loggers import WandbLogger

        # Expose the full-eval metrics to ModelCheckpoint/EarlyStopping via
        # callback_metrics, so a run can select best.ckpt on quality
        # (model_ckpt.monitor="eval/val/fg_mean_cldice", mode="max") instead of the
        # coarse val/loss. This runs in on_validation_epoch_end (before the
        # ModelCheckpoint save in on_validation_end), so the value is available.
        # Runs on every rank with rank 0's (broadcast) values, so every rank's
        # checkpointer agrees. ALWAYS populate the key (0.0 for NaN/missing) so a run that monitors it does
        # not crash ModelCheckpoint on an epoch with no valid metric; these are all
        # in [0, 1] and higher-is-better, so 0.0 is the correct worst value.
        for src_key, ck_key in (
            ("fg_mean_iou", "eval/val/fg_mean_iou"),
            ("fg_mean_cldice", "eval/val/fg_mean_cldice"),
            ("fg_mean_boundary_iou", "eval/val/fg_mean_boundary_iou"),
            ("fg_frame_recall", "eval/val/fg_frame_recall"),
        ):
            v = metrics.get(src_key)
            fv = 0.0 if (v is None or np.isnan(v)) else float(v)
            trainer.callback_metrics[ck_key] = torch.as_tensor(fv)

        wandb_logger = None
        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                wandb_logger = log
                break
        if wandb_logger is None or not trainer.is_global_zero or not metrics:
            return

        log_dict = {"epoch": epoch}
        for src_key, wandb_key in (
            ("fg_mean_iou", "eval/val/fg_mean_iou"),
            ("fg_mean_cldice", "eval/val/fg_mean_cldice"),
            ("fg_mean_boundary_iou", "eval/val/fg_mean_boundary_iou"),
            ("fg_frame_recall", "eval/val/fg_frame_recall"),
        ):
            if not np.isnan(metrics[src_key]):
                log_dict[wandb_key] = metrics[src_key]

        wandb_logger.experiment.log(log_dict, commit=False)

        # Update best metrics in summary (higher is better for all fg metrics).
        for key, value in log_dict.items():
            if key == "epoch":
                continue
            summary_key = f"best/{key}"
            current_best = wandb_logger.experiment.summary.get(summary_key)
            if current_best is None or value > current_best:
                wandb_logger.experiment.summary[summary_key] = value

    def _log_metrics(self, trainer, metrics: dict, epoch: int):
        """Log mask evaluation metrics to WandB."""
        import numpy as np
        import torch
        from lightning.pytorch.loggers import WandbLogger

        # Expose per-instance mask metrics to ModelCheckpoint/EarlyStopping via
        # callback_metrics so instance-seg runs can select best.ckpt on
        # eval/val/mask_mean_iou (mode="max") instead of val/loss. Runs on every
        # rank with rank 0's (broadcast) values. ALWAYS populate the key
        # (0.0 for NaN/missing): mask_mean_iou is NaN on epochs with no matched
        # instances (common early in training / on sparse-instance datasets), and a
        # missing monitored key crashes ModelCheckpoint. These metrics are in [0, 1]
        # higher-is-better, so 0.0 is the correct worst value.
        for src_key, ck_key in (
            ("mask_mean_iou", "eval/val/mask_mean_iou"),
            ("mask_mean_iou_all_gt", "eval/val/mask_mean_iou_all_gt"),
            ("mask_mean_cldice", "eval/val/mask_mean_cldice"),
            ("precision", "eval/val/mask_precision"),
            ("recall", "eval/val/mask_recall"),
            ("f1", "eval/val/mask_f1"),
        ):
            v = metrics.get(src_key)
            fv = (
                0.0
                if (v is None or (isinstance(v, float) and np.isnan(v)))
                else float(v)
            )
            trainer.callback_metrics[ck_key] = torch.as_tensor(fv)

        wandb_logger = None
        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                wandb_logger = log
                break
        if wandb_logger is None or not trainer.is_global_zero or not metrics:
            return

        log_dict = {"epoch": epoch}
        if not np.isnan(metrics["mask_mean_iou"]):
            log_dict["eval/val/mask_mean_iou"] = metrics["mask_mean_iou"]
        if not np.isnan(metrics["mask_mean_iou_all_gt"]):
            log_dict["eval/val/mask_mean_iou_all_gt"] = metrics["mask_mean_iou_all_gt"]
        if not np.isnan(metrics["mask_mean_cldice"]):
            log_dict["eval/val/mask_mean_cldice"] = metrics["mask_mean_cldice"]
        log_dict["eval/val/mask_precision"] = metrics["precision"]
        log_dict["eval/val/mask_recall"] = metrics["recall"]
        log_dict["eval/val/mask_f1"] = metrics["f1"]
        log_dict["eval/val/mask_n_tp"] = metrics["n_tp"]
        log_dict["eval/val/mask_n_fp"] = metrics["n_fp"]
        log_dict["eval/val/mask_n_fn"] = metrics["n_fn"]

        wandb_logger.experiment.log(log_dict, commit=False)

        # Update best metrics in summary (higher is better for IoU/precision/etc.).
        for key, value in log_dict.items():
            if key == "epoch" or key.endswith(("n_tp", "n_fp", "n_fn")):
                continue
            summary_key = f"best/{key}"
            current_best = wandb_logger.experiment.summary.get(summary_key)
            if current_best is None or value > current_best:
                wandb_logger.experiment.summary[summary_key] = value


class CentroidEvaluationCallback(Callback):
    """Callback to run centroid-specific evaluation metrics at end of validation epochs.

    This callback is designed specifically for centroid models, which predict a single
    point (centroid) per instance rather than full pose skeletons. It computes
    distance-based metrics and detection metrics that are more appropriate for
    point detection tasks than OKS/PCK metrics.

    Metrics computed:
        - Distance metrics: mean, median, p90, p95, max Euclidean distance
        - Detection metrics: precision, recall, F1 score
        - Counts: true positives, false positives, false negatives

    Attributes:
        videos: List of sio.Video objects.
        eval_frequency: Run evaluation every N epochs (default: 1).
        match_threshold: Maximum distance (pixels) for matching pred to GT (default: 50.0).
    """

    def __init__(
        self,
        videos: list,
        eval_frequency: int = 1,
        match_threshold: float = 50.0,
    ):
        """Initialize the callback.

        Args:
            videos: List of sio.Video objects.
            eval_frequency: Run evaluation every N epochs (default: 1).
            match_threshold: Maximum distance in pixels for a prediction to be
                considered a match to a ground truth centroid (default: 50.0).
        """
        super().__init__()
        self.videos = videos
        self.eval_frequency = eval_frequency
        self.match_threshold = match_threshold

    def on_validation_epoch_start(self, trainer, pl_module):
        """Enable prediction collection on scored epochs (not the sanity check)."""
        if trainer.sanity_checking:
            return
        pl_module._collect_val_predictions = _is_eval_epoch(
            trainer, self.eval_frequency
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        """Run centroid evaluation and log metrics at end of validation epoch.

        Under DDP every rank's val shard is gathered, rank 0 scores the whole val
        set, and its metrics are broadcast so every rank's checkpointer sees them.
        """
        import numpy as np

        scored = _is_eval_epoch(trainer, self.eval_frequency)
        gts, preds = pl_module.val_ground_truth, pl_module.val_predictions
        metrics = None
        if scored:
            gts, preds = _gather_val_entries(trainer, gts, preds)
        if scored and trainer.is_global_zero:
            if not preds or not gts:
                logger.warning(
                    "No predictions collected for centroid epoch-end evaluation"
                )
            else:
                try:
                    metrics = self._compute_metrics(preds, gts, np)
                    logger.info(
                        f"Epoch {trainer.current_epoch} centroid evaluation: "
                        f"precision={metrics['precision']:.4f}, "
                        f"recall={metrics['recall']:.4f}, "
                        f"dist_avg={metrics['dist_avg']:.2f}px"
                    )
                except Exception as e:
                    metrics = None
                    logger.warning(f"Centroid epoch-end evaluation failed: {e}")
        if scored:
            metrics = trainer.strategy.broadcast(metrics, src=0)
            self._log_metrics(trainer, metrics or {}, trainer.current_epoch)

        # Every rank clears its own lists (they only fill on scored epochs).
        pl_module._collect_val_predictions = False
        pl_module.val_predictions = []
        pl_module.val_ground_truth = []

        # Sync all processes - barrier must be reached by ALL ranks
        trainer.strategy.barrier()

    def _compute_metrics(self, predictions: list, ground_truth: list, np) -> dict:
        """Compute centroid-specific metrics.

        Args:
            predictions: List of prediction dicts with "pred_peaks" key.
            ground_truth: List of ground truth dicts with "gt_instances" key.
            np: NumPy module.

        Returns:
            Dictionary of computed metrics.
        """
        all_distances = []
        total_tp = 0
        total_fp = 0
        total_fn = 0

        # Group predictions and GT by frame
        pred_by_frame = {}
        for pred in predictions:
            key = (pred["video_idx"], pred["frame_idx"])
            if key not in pred_by_frame:
                pred_by_frame[key] = []
            # pred_peaks shape: (n_inst, 1, 2) -> extract centroids as (n_inst, 2)
            centroids = pred["pred_peaks"].reshape(-1, 2)
            # Filter out NaN centroids
            valid_mask = ~np.isnan(centroids).any(axis=1)
            pred_by_frame[key].append(centroids[valid_mask])

        gt_by_frame = {}
        for gt in ground_truth:
            key = (gt["video_idx"], gt["frame_idx"])
            if key not in gt_by_frame:
                gt_by_frame[key] = []
            # gt_instances shape: (n_inst, 1, 2) -> extract centroids as (n_inst, 2)
            centroids = gt["gt_instances"].reshape(-1, 2)
            # Filter out NaN centroids
            valid_mask = ~np.isnan(centroids).any(axis=1)
            gt_by_frame[key].append(centroids[valid_mask])

        # Process each frame
        all_frames = set(pred_by_frame.keys()) | set(gt_by_frame.keys())
        for frame_key in all_frames:
            # Concatenate all predictions for this frame
            if frame_key in pred_by_frame:
                frame_preds = np.concatenate(pred_by_frame[frame_key], axis=0)
            else:
                frame_preds = np.zeros((0, 2))

            # Concatenate all GT for this frame
            if frame_key in gt_by_frame:
                frame_gt = np.concatenate(gt_by_frame[frame_key], axis=0)
            else:
                frame_gt = np.zeros((0, 2))

            # Match predictions to ground truth
            matched_pred, matched_gt, unmatched_pred, unmatched_gt = match_centroids(
                frame_preds, frame_gt, max_distance=self.match_threshold
            )

            # Compute distances for matched pairs
            if len(matched_pred) > 0:
                matched_pred_points = frame_preds[matched_pred]
                matched_gt_points = frame_gt[matched_gt]
                distances = np.linalg.norm(
                    matched_pred_points - matched_gt_points, axis=1
                )
                all_distances.extend(distances.tolist())

            # Update counts
            total_tp += len(matched_pred)
            total_fp += len(unmatched_pred)
            total_fn += len(unmatched_gt)

        # Compute aggregate metrics
        all_distances = np.array(all_distances)

        # Distance metrics (only if we have matches)
        if len(all_distances) > 0:
            dist_avg = float(np.mean(all_distances))
            dist_median = float(np.median(all_distances))
            dist_p90 = float(np.percentile(all_distances, 90))
            dist_p95 = float(np.percentile(all_distances, 95))
            dist_max = float(np.max(all_distances))
        else:
            dist_avg = dist_median = dist_p90 = dist_p95 = dist_max = float("nan")

        # Detection metrics
        precision = (
            total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        )
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "dist_avg": dist_avg,
            "dist_median": dist_median,
            "dist_p90": dist_p90,
            "dist_p95": dist_p95,
            "dist_max": dist_max,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_true_positives": total_tp,
            "n_false_positives": total_fp,
            "n_false_negatives": total_fn,
            "n_total_predictions": total_tp + total_fp,
            "n_total_ground_truth": total_tp + total_fn,
        }

    def _log_metrics(self, trainer, metrics: dict, epoch: int):
        """Populate callback_metrics for ModelCheckpoint, then log to WandB.

        Runs on every rank; wandb logging happens on rank 0 only. An empty
        ``metrics`` (a failed or empty evaluation) sets every key to its worst value.
        """
        import numpy as np
        import torch
        from lightning.pytorch.loggers import WandbLogger

        # (callback/wandb key, raw value, higher_is_better)
        tracked = [
            ("eval/val/centroid_dist_avg", metrics.get("dist_avg"), False),
            ("eval/val/centroid_dist_median", metrics.get("dist_median"), False),
            ("eval/val/centroid_dist_p90", metrics.get("dist_p90"), False),
            ("eval/val/centroid_dist_p95", metrics.get("dist_p95"), False),
            ("eval/val/centroid_dist_max", metrics.get("dist_max"), False),
            ("eval/val/centroid_precision", metrics.get("precision"), True),
            ("eval/val/centroid_recall", metrics.get("recall"), True),
            ("eval/val/centroid_f1", metrics.get("f1"), True),
            ("eval/val/centroid_n_tp", metrics.get("n_true_positives"), True),
            ("eval/val/centroid_n_fp", metrics.get("n_false_positives"), True),
            ("eval/val/centroid_n_fn", metrics.get("n_false_negatives"), True),
        ]

        # Expose every metric to ModelCheckpoint/EarlyStopping via
        # callback_metrics (mirrors EpochEndEvaluationCallback -- see its
        # _log_metrics for the full rationale). ALWAYS populate the key: a
        # NaN/missing distance metric (no matched instances this epoch) falls
        # back to +inf (the worst value for a lower-is-better pixel distance)
        # instead of leaving the key unset, which would crash ModelCheckpoint
        # on the first epoch a run monitors it.
        for ck_key, raw_value, higher_is_better in tracked:
            worst = 0.0 if higher_is_better else float("inf")
            fv = (
                worst
                if (raw_value is None or np.isnan(raw_value))
                else float(raw_value)
            )
            trainer.callback_metrics[ck_key] = torch.as_tensor(fv)

        wandb_logger = None
        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                wandb_logger = log
                break

        if wandb_logger is None or not trainer.is_global_zero:
            return

        log_dict = {"epoch": epoch}
        for ck_key, raw_value, _higher_is_better in tracked:
            if raw_value is not None and not np.isnan(raw_value):
                log_dict[ck_key] = raw_value

        wandb_logger.experiment.log(log_dict, commit=False)

        # Update best metrics in summary
        for key, value in log_dict.items():
            if key == "epoch":
                continue
            summary_key = f"best/{key}"
            current_best = wandb_logger.experiment.summary.get(summary_key)
            # For distance metrics, lower is better; for others, higher is better
            is_distance = "dist" in key
            if current_best is None:
                wandb_logger.experiment.summary[summary_key] = value
            elif is_distance and value < current_best:
                wandb_logger.experiment.summary[summary_key] = value
            elif not is_distance and value > current_best:
                wandb_logger.experiment.summary[summary_key] = value


class BBoxEvaluationCallback(Callback):
    """COCO-style box metrics at the end of validation epochs (``bbox_*`` models).

    Turns on the LightningModule's val-time detection collection (detections are
    decoded by the same ``BBoxDecoder`` the predictor uses, down to a low score
    threshold so the precision-recall curve is nearly complete), then scores them
    with :func:`sleap_nn.evaluation.compute_bbox_metrics` and logs
    ``eval/val/bbox_*`` (``mAP`` @[.5:.95], ``AP50``, ``AP75``, ``AR``, and the
    IoU-0.5 best-F1 operating point) to ``callback_metrics`` (CSV log,
    ``ModelCheckpoint``) and wandb, with ``best/`` summaries. Boxes are compared in
    model-input pixels (IoU is scale-invariant).

    Attributes:
        eval_frequency: Run evaluation every N epochs.
    """

    # Lower-is-better keys (counts of errors); everything else is higher-is-better.
    _LOWER_IS_BETTER = ("bbox_n_fp", "bbox_n_fn", "bbox_false_per_frame")

    def __init__(self, eval_frequency: int = 1, cover_metrics: bool = False):
        """Initialize the callback."""
        super().__init__()
        self.eval_frequency = eval_frequency
        self.cover_metrics = cover_metrics

    def on_validation_epoch_start(self, trainer, pl_module):
        """Enable detection collection on scored epochs (not the sanity check)."""
        if trainer.sanity_checking:
            return
        # Decoding every val batch costs time; only collect when this epoch scores.
        pl_module._collect_val_predictions = (
            trainer.current_epoch + 1
        ) % self.eval_frequency == 0

    def on_validation_epoch_end(self, trainer, pl_module):
        """Score the collected detections and log the metrics."""
        from sleap_nn.evaluation import (
            BBOX_COVER_LOG_KEYS,
            BBOX_EVAL_LOG_KEYS,
            compute_bbox_cover_metrics,
            compute_bbox_metrics,
        )

        scored = (
            trainer.current_epoch + 1
        ) % self.eval_frequency == 0 and not trainer.sanity_checking
        gts, preds = pl_module.val_ground_truth, pl_module.val_predictions
        if scored:
            gts, preds = self._gather(trainer, gts, preds)
        metrics = None
        if scored and trainer.is_global_zero:
            if not gts:
                logger.warning("No detections collected for bbox epoch-end evaluation")
            else:
                try:
                    frames = [{**gt, **pred} for gt, pred in zip(gts, preds)]
                    # Ignore boxes (experimental): the loss's ignore rule.
                    rule = getattr(pl_module, "ignore_metric_rule", None) or {}
                    metrics = compute_bbox_metrics(
                        frames,
                        num_classes=len(pl_module.categories),
                        max_detections=pl_module.decoder.max_detections,
                        **rule,
                    )
                    if self.cover_metrics:
                        metrics.update(compute_bbox_cover_metrics(frames, **rule))
                    logger.info(
                        f"Epoch {trainer.current_epoch} bbox evaluation: "
                        f"mAP={metrics['bbox_mAP']:.4f}, "
                        f"AP50={metrics['bbox_AP50']:.4f}, "
                        f"F1@0.5={metrics['bbox_f1']:.4f}"
                    )
                except Exception as e:
                    metrics = None
                    logger.warning(f"Bbox epoch-end evaluation failed: {e}")
        if scored:
            # `ModelCheckpoint` / `EarlyStopping` run on every rank and may monitor a
            # box metric (`eval.select_metric`); the checkpointer raises on a missing
            # monitor, so every rank gets rank 0's values, even after a failed eval.
            values = None
            if metrics is not None:
                keys = BBOX_EVAL_LOG_KEYS + (
                    BBOX_COVER_LOG_KEYS if self.cover_metrics else ()
                )
                values = {key: metrics.get(key) for key in keys}
            values = trainer.strategy.broadcast(values, src=0)
            self._log_metrics(trainer, values or {}, trainer.current_epoch)

        # Every rank clears its own lists (they only fill on scored epochs).
        pl_module._collect_val_predictions = False
        pl_module.val_predictions = []
        pl_module.val_ground_truth = []
        trainer.strategy.barrier()

    @staticmethod
    def _gather(trainer, gts: list, preds: list):
        """All ranks' val detections (DDP shards the val set), de-duplicated.

        A collective: every rank must call it. The distributed sampler pads the
        last shard by repeating frames, so frames are kept once by
        ``(video_idx, frame_idx)``. A single process returns its own lists.
        """
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or (
            trainer.world_size <= 1
        ):
            return gts, preds
        gathered = [None] * trainer.world_size
        dist.all_gather_object(gathered, (gts, preds))
        seen, out_gts, out_preds = set(), [], []
        for rank_gts, rank_preds in gathered:
            for gt, pred in zip(rank_gts, rank_preds):
                key = (gt["video_idx"], gt["frame_idx"])
                if key not in seen:
                    seen.add(key)
                    out_gts.append(gt)
                    out_preds.append(pred)
        return out_gts, out_preds

    def _log_metrics(self, trainer, metrics: dict, epoch: int):
        """Expose metrics to callback_metrics (every rank) and log them to wandb.

        Every ``BBOX_EVAL_LOG_KEYS`` key lands in ``callback_metrics``; a missing or
        NaN value becomes the metric's worst value, so a monitored key never goes
        missing and a failed evaluation is never selected as best.
        """
        import numpy as np
        import torch
        from lightning.pytorch.loggers import WandbLogger
        from sleap_nn.evaluation import BBOX_COVER_LOG_KEYS, BBOX_EVAL_LOG_KEYS

        log_dict = {}
        keys = BBOX_EVAL_LOG_KEYS + (BBOX_COVER_LOG_KEYS if self.cover_metrics else ())
        for key in keys:
            raw_value = metrics.get(key, float("nan"))
            lower_is_better = key in self._LOWER_IS_BETTER
            if raw_value is None or np.isnan(raw_value):
                fv = float("inf") if lower_is_better else 0.0
            else:
                fv = float(raw_value)
                log_dict[f"eval/val/{key}"] = fv
            trainer.callback_metrics[f"eval/val/{key}"] = torch.as_tensor(fv)

        wandb_logger = next(
            (log for log in trainer.loggers if isinstance(log, WandbLogger)), None
        )
        if wandb_logger is None or not trainer.is_global_zero or not log_dict:
            return
        wandb_logger.experiment.log({"epoch": epoch, **log_dict}, commit=False)
        summary = wandb_logger.experiment.summary
        for key, value in log_dict.items():
            if key.endswith("_threshold"):
                continue
            summary_key = f"best/{key}"
            current = summary.get(summary_key)
            better = (
                (
                    value < current
                    if key.split("/")[-1] in self._LOWER_IS_BETTER
                    else value > current
                )
                if current is not None
                else True
            )
            if better:
                summary[summary_key] = value


class TilingEpochCallback(Callback):
    """Propagate the current epoch to the tiling sampler + dataset each epoch.

    Registered only when ``data_config.preprocessing.tiling.enabled``. Tiled
    training reseeds tile positions / halo augmentations per epoch via a
    ``FrameGroupedTileSampler`` (whose block order is a function of the epoch)
    and a shared-memory ``_epoch`` tensor on the dataset (read by persistent
    workers). This callback keeps both in sync at the start of every train and
    validation epoch.

    The sampler chain follows the ``InfiniteDataLoader`` composition::

        dl.batch_sampler        -> _RepeatSampler
        dl.batch_sampler.sampler -> BatchSampler
        dl.batch_sampler.sampler.sampler -> FrameGroupedTileSampler
    """

    @staticmethod
    def _iter_dataloaders(dataloaders):
        """Yield individual dataloaders from Lightning's (possibly nested) handle."""
        if dataloaders is None:
            return
        if isinstance(dataloaders, (list, tuple)):
            for dl in dataloaders:
                yield from TilingEpochCallback._iter_dataloaders(dl)
        else:
            yield dataloaders

    @staticmethod
    def _set_loader_epoch(dl, epoch: int) -> None:
        """Set the epoch on a dataloader's tile sampler and shared epoch tensor."""
        # Sampler: dl.batch_sampler.sampler.sampler.set_epoch(epoch).
        sampler = getattr(
            getattr(getattr(dl, "batch_sampler", None), "sampler", None),
            "sampler",
            None,
        )
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        # Shared epoch tensor read by persistent workers.
        dataset = getattr(dl, "dataset", None)
        epoch_tensor = getattr(dataset, "_epoch", None)
        if epoch_tensor is not None:
            epoch_tensor.fill_(epoch)

    def on_train_epoch_start(self, trainer, pl_module):
        """Sync the epoch on the train dataloader(s)."""
        epoch = int(trainer.current_epoch)
        for dl in self._iter_dataloaders(trainer.train_dataloader):
            self._set_loader_epoch(dl, epoch)

    def on_validation_epoch_start(self, trainer, pl_module):
        """Sync the epoch on the val dataloader(s)."""
        epoch = int(trainer.current_epoch)
        for dl in self._iter_dataloaders(trainer.val_dataloaders):
            self._set_loader_epoch(dl, epoch)


class AugmentationStageCallback(Callback):
    """Switch the warp dataset's augmentation stage at an epoch or global step.

    The RTMPose "stage-2 pipeline switch" (mmdet ``PipelineSwitchHook``) for
    ``crop_pipeline="warp"``: from ``start_epoch`` (or ``start_step``) on, the
    training dataset uses its second :class:`~sleap_nn.data.topdown_warp.WarpAug`
    (``augmentation_config.stage2``). mmdet rebuilds the pipeline and restarts the
    workers; here the dataset holds both stages and reads a shared-memory
    ``aug_stage`` tensor per sample, so persistent workers switch without a
    restart. The rule is stateless (a function of epoch / step), so resuming from a
    checkpoint lands in the right stage. Batches prefetched before the switch (at
    most ``num_workers * prefetch_factor``) still carry stage-1 augmentation.

    Attributes:
        start_epoch: First (0-based) epoch of stage 2, or ``None``.
        start_step: First global step of stage 2 (when ``start_epoch`` is ``None``).
    """

    def __init__(
        self, start_epoch: Optional[int] = None, start_step: Optional[int] = None
    ):
        """Initialize with the epoch or step at which stage 2 starts."""
        if start_epoch is None and start_step is None:
            raise ValueError(
                "AugmentationStageCallback needs start_epoch or start_step."
            )
        self.start_epoch = start_epoch
        self.start_step = start_step
        self._stage = None

    def stage_at(self, epoch: int, step: int) -> int:
        """The augmentation stage (0 or 1) at an epoch / global step."""
        if self.start_epoch is not None:
            return int(epoch >= self.start_epoch)
        return int(step >= self.start_step)

    @staticmethod
    def _datasets(trainer):
        for dl in TilingEpochCallback._iter_dataloaders(trainer.train_dataloader):
            ds = getattr(dl, "dataset", None)
            if ds is not None and hasattr(ds, "set_aug_stage"):
                yield ds

    def _sync(self, trainer, step: int) -> None:
        stage = self.stage_at(int(trainer.current_epoch), int(step))
        if stage == self._stage:
            return
        for ds in self._datasets(trainer):
            ds.set_aug_stage(stage)
        if self._stage is not None or stage:
            logger.info(
                f"Augmentation stage {stage + 1} from epoch {trainer.current_epoch}, "
                f"step {step}."
            )
        self._stage = stage

    def on_train_epoch_start(self, trainer, pl_module):
        """Set the stage for this epoch."""
        self._sync(trainer, trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        """Switch before the next epoch's batches are prefetched."""
        if (
            self.start_epoch is not None
            and trainer.current_epoch + 1 >= self.start_epoch
        ):
            for ds in self._datasets(trainer):
                ds.set_aug_stage(1)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Step-based switch."""
        if self.start_step is not None and self.start_epoch is None:
            self._sync(trainer, trainer.global_step)


class EvalCadenceEarlyStopping(EarlyStopping):
    """``EarlyStopping`` that checks only on eval epochs, so patience counts evaluations.

    A metric computed every ``eval_frequency`` epochs (the embedding retrieval metric)
    is re-logged on the epochs in between -- NaN before the first eval, the last value
    after it -- so that ``ModelCheckpoint`` always finds its key. A stock
    ``EarlyStopping`` reads those placeholders as "no improvement", which made
    ``patience`` mean roughly ``patience / eval_frequency`` evaluations and, with
    ``eval_frequency > patience``, stopped the run before its first evaluation (so no
    ``best.ckpt`` was ever written). Here the check runs on the same epochs the
    metric is measured on (``(epoch + 1) % eval_frequency == 0``, the formula
    ``EmbeddingEvaluationCallback`` and the checkpointer use), and ``patience`` is the
    number of consecutive evaluations without improvement.

    Attributes:
        eval_frequency: Epochs between evaluations of the monitored metric.
    """

    def __init__(self, eval_frequency: int = 1, **kwargs):
        """Initialize the callback; remaining kwargs go to ``EarlyStopping``."""
        super().__init__(**kwargs)
        self.eval_frequency = max(1, int(eval_frequency))

    def _is_eval_epoch(self, trainer) -> bool:
        return (trainer.current_epoch + 1) % self.eval_frequency == 0

    def on_train_epoch_end(self, trainer, pl_module):
        """Check on eval epochs only (when checking at train-epoch end)."""
        if self._is_eval_epoch(trainer):
            super().on_train_epoch_end(trainer, pl_module)

    def on_validation_end(self, trainer, pl_module):
        """Check on eval epochs only (when checking at validation end)."""
        if self._is_eval_epoch(trainer):
            super().on_validation_end(trainer, pl_module)


class WeightEMA(Callback):
    """Exponential moving average (EMA) of the model weights.

    Keeps a float32 shadow copy of every trainable parameter and floating-point
    buffer, updated after each optimizer step as ``ema += (1 - d) * (w - ema)``
    with ``d = decay * (1 - exp(-n / warmup_steps))`` after ``n`` updates (mmdet /
    RTMPose ``ExpMomentumEMA``; ``warmup_steps=0`` uses ``decay`` throughout).

    * **Validation** runs on the EMA weights: they are swapped into the module on
      ``on_validation_start`` and the online weights swapped back on
      ``on_validation_end``, so ``val/loss``, epoch-end evaluation callbacks, LR
      plateau / early stopping and checkpoint selection all see the EMA model.
    * **Checkpoints** store the EMA weights as ``state_dict`` (so inference,
      export and ``pretrained_backbone_weights`` load them unchanged) and the
      online weights under ``checkpoint["ema"]["online_state_dict"]``; resuming
      with this callback restores both. Resuming a checkpoint saved without EMA
      starts the average from the loaded weights.
    * At the end of ``fit`` the EMA weights are left in the module.

    Each DDP rank keeps its own (identical) average of its (identical) replica,
    so no communication is needed. Sharded strategies (FSDP, DeepSpeed) are not
    supported. Under bf16/fp16 the shadow stays float32 (an EMA with decay near 1
    cannot be accumulated in bf16).

    Args:
        decay: EMA decay after warmup (``1 - momentum``). Default: 0.9998.
        warmup_steps: Time constant of the decay warmup, in optimizer steps;
            ``0`` disables it. Default: 2000.
    """

    CHECKPOINT_KEY = "ema"

    def __init__(self, decay: float = 0.9998, warmup_steps: int = 2000):
        """Initialize the callback. See the class docstring for the arguments."""
        super().__init__()
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        if warmup_steps < 0:
            raise ValueError(f"EMA warmup_steps must be >= 0, got {warmup_steps}")
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0
        self._shadow = None  # name -> float32 EMA tensor (on the param's device)
        self._backup = None  # name -> online tensor while the EMA is swapped in
        self._pending = None  # EMA tensors loaded before the shadow exists
        self._last_step = None

    # ------------------------------------------------------------------ state

    @staticmethod
    def _tensors(pl_module, trainable_only: bool = True):
        """Name -> tensor for the parameters (and float buffers) the EMA tracks."""
        out = {
            n: p
            for n, p in pl_module.named_parameters()
            if p.requires_grad or not trainable_only
        }
        for n, b in pl_module.named_buffers():
            if b.is_floating_point():
                out[n] = b
        return out

    def current_decay(self) -> float:
        """The decay applied by the latest update."""
        if self.warmup_steps <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-self.num_updates / self.warmup_steps))

    @property
    def shadow(self):
        """The EMA tensors (name -> float32 tensor), or ``None`` before fit."""
        return self._shadow

    @torch.no_grad()
    def update(self, pl_module) -> None:
        """Fold the module's current weights into the average (one step)."""
        if self._shadow is None:
            return
        self.num_updates += 1
        d = self.current_decay()
        tensors = self._tensors(pl_module, trainable_only=False)
        ema, cur = [], []
        for name, e in self._shadow.items():
            t = tensors.get(name)
            if t is None:
                continue
            ema.append(e)
            cur.append(t.detach().to(dtype=e.dtype, device=e.device))
        if ema:
            torch._foreach_lerp_(ema, cur, 1.0 - d)

    @torch.no_grad()
    def _copy_into(self, pl_module, values) -> None:
        tensors = self._tensors(pl_module, trainable_only=False)
        for name, v in values.items():
            t = tensors.get(name)
            if t is not None:
                t.copy_(v)

    @torch.no_grad()
    def swap_in(self, pl_module) -> None:
        """Load the EMA weights into the module, keeping the online ones aside."""
        if self._shadow is None or self._backup is not None:
            return
        tensors = self._tensors(pl_module, trainable_only=False)
        self._backup = {
            n: tensors[n].detach().clone() for n in self._shadow if n in tensors
        }
        self._copy_into(pl_module, self._shadow)

    @torch.no_grad()
    def swap_out(self, pl_module) -> None:
        """Restore the online weights saved by `swap_in`."""
        if self._backup is None:
            return
        self._copy_into(pl_module, self._backup)
        self._backup = None

    # ------------------------------------------------------------------ hooks

    def on_fit_start(self, trainer, pl_module) -> None:
        """Start the average from the current (possibly resumed) weights."""
        strategy = type(trainer.strategy).__name__
        if "FSDP" in strategy or "DeepSpeed" in strategy:
            raise ValueError(
                f"Weight EMA does not support sharded training ({strategy}); "
                "use DDP or a single device."
            )
        self._shadow = {
            n: t.detach().float().clone() for n, t in self._tensors(pl_module).items()
        }
        if self._pending is not None:
            for n, v in self._pending.items():
                if n in self._shadow:
                    self._shadow[n].copy_(v)
            self._pending = None
        self._last_step = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update after every optimizer step (skips gradient-accumulation steps)."""
        if trainer.global_step == self._last_step:
            return
        self._last_step = trainer.global_step
        self.update(pl_module)

    def on_validation_start(self, trainer, pl_module) -> None:
        """Validate the EMA weights."""
        self.swap_in(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        """Go back to the online weights for training."""
        self.swap_out(pl_module)

    def on_fit_end(self, trainer, pl_module) -> None:
        """Leave the EMA weights in the module."""
        self.swap_out(pl_module)
        if self._shadow is not None:
            self._copy_into(pl_module, self._shadow)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        """Save the EMA weights as the ``state_dict`` and the online ones aside."""
        if self._shadow is None:
            return
        sd = checkpoint["state_dict"]
        online = {}
        for name, e in self._shadow.items():
            if name not in sd:
                continue
            if self._backup is not None and name in self._backup:
                online[name] = self._backup[name].detach().clone()
            else:
                online[name] = sd[name].detach().clone()
            sd[name] = e.detach().to(dtype=sd[name].dtype).clone()
        checkpoint[self.CHECKPOINT_KEY] = {
            "online_state_dict": online,
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "num_updates": self.num_updates,
        }

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        """Resume: the module got the EMA ``state_dict``; put the online weights back.

        Lightning restores the module's ``state_dict`` before this hook runs.
        """
        state = checkpoint.get(self.CHECKPOINT_KEY)
        if not state:
            return
        sd = checkpoint["state_dict"]
        online = state["online_state_dict"]
        ema = {n: sd[n].detach().float().clone() for n in online if n in sd}
        self._copy_into(pl_module, online)
        self.num_updates = int(state.get("num_updates", 0))
        if self._shadow is not None:
            for n, v in ema.items():
                if n in self._shadow:
                    self._shadow[n].copy_(v)
        else:
            self._pending = ema


class LastEpochCheckpoint(ModelCheckpoint):
    """Write ``last.ckpt`` at the end of EVERY epoch.

    Lightning's ``ModelCheckpoint(save_last=True)`` only rewrites ``last.ckpt`` when it
    also saved a top-k checkpoint on that step, so ``last.ckpt`` stopped at the last
    *improving* epoch (or the last eval epoch, when the "best" checkpointer is pinned
    to an eval cadence) and resuming from it silently lost the epochs after that. This
    keeps no top-k set; it overwrites a single ``last.ckpt`` each epoch.
    """

    def __init__(self, dirpath: str):
        """Initialize the callback to write ``<dirpath>/last.ckpt``."""
        super().__init__(
            dirpath=dirpath,
            filename=self.CHECKPOINT_NAME_LAST,
            monitor=None,
            save_top_k=1,
            save_last=False,
            every_n_epochs=1,
            enable_version_counter=False,
        )


class BalancedSamplerResume(Callback):
    """Continue the balanced sampler's stream on a resume from an end-of-epoch checkpoint.

    :class:`~sleap_nn.data.topdown_warp.BalancedDataLoader` saves the number of
    batches it has delivered in every checkpoint (Lightning stores a train loader's
    ``state_dict`` with the fit loop), but Lightning loads it back only from a
    checkpoint written in the middle of an epoch (or with ``max_steps`` set).
    ``last.ckpt`` and ``best.ckpt`` are written once an epoch is over, so a run
    resumed from them started the stream over and trained on the first epochs'
    batches again. This loads the saved state at the start of training in that
    case too. It is the state Lightning itself loads from a mid-epoch checkpoint,
    so doing both changes nothing, and without a resume this does nothing.
    """

    def __init__(self):
        """Initialize with no state to restore."""
        super().__init__()
        self._states = None

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        """Keep the train loader states saved with the checkpoint's fit loop."""
        fit_loop = checkpoint.get("loops", {}).get("fit_loop", {})
        self._states = fit_loop.get("state_dict", {}).get("combined_loader")

    def on_train_start(self, trainer, pl_module) -> None:
        """Load the saved states (before the first batch is drawn)."""
        from sleap_nn.data.topdown_warp import BalancedDataLoader

        states, self._states = self._states, None
        if not states:
            return
        loaders = [
            dl
            for dl in TilingEpochCallback._iter_dataloaders(trainer.train_dataloader)
            if isinstance(dl, BalancedDataLoader)
        ]
        if len(loaders) != len(states):
            return
        for dl, state in zip(loaders, states):
            dl.load_state_dict(state)


class DynamicImportanceSamplingCallback(Callback):
    """Dynamic importance sampling: per-file sampling weights from validation loss.

    Experimental (``trainer_config.balanced_sampler.dynamic_importance_*``).
    After each validation (not the sanity check), reads every training file's
    ``val/<name>/loss``, updates an exponential moving average per file, and sets
    the ``BalancedBatchSampler`` weights to
    ``normalize(base_weights * clip((L_g / median(L)) ** gamma, min_mult,
    max_mult))``. The metrics are synced across ranks, so every rank sets the
    same weights.

    Args:
        train_names: The ``val/<name>/loss`` name of each training file, in the
            sampler's file order.
        base_weights: The configured per-file weights (default: uniform).
        gamma: Exponent of the loss ratio (``0``: no change).
        min_mult: Smallest multiplier.
        max_mult: Largest multiplier.
        ema: Weight of the newest loss in the moving average.
    """

    def __init__(
        self,
        train_names: Sequence[str],
        base_weights: Optional[Sequence[float]] = None,
        gamma: float = 0.5,
        min_mult: float = 0.5,
        max_mult: float = 3.0,
        ema: float = 0.7,
    ) -> None:
        """Store the options and the normalized base weights."""
        super().__init__()
        self.train_names = list(train_names)
        n = len(self.train_names)
        if base_weights is not None and len(base_weights) == n:
            w = np.asarray(base_weights, dtype=np.float64)
            w = w / max(float(w.sum()), 1e-12)
        else:
            w = np.full(n, 1.0 / max(n, 1), dtype=np.float64)
        self.base_weights = w
        self.gamma = float(gamma)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.ema = float(ema)
        self._running_loss: Dict[str, float] = {}
        self.last_multipliers: Optional[np.ndarray] = None

    def compute_updated_weights(
        self, val_losses: Dict[str, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update running val losses and return ``(new_weights, multipliers)``."""
        for name, val in val_losses.items():
            if val is None or not np.isfinite(val) or val <= 0.0:
                continue
            prev = self._running_loss.get(name)
            if prev is None:
                self._running_loss[name] = float(val)
            else:
                self._running_loss[name] = (
                    self.ema * float(val) + (1.0 - self.ema) * prev
                )

        known = [
            self._running_loss[n]
            for n in self.train_names
            if n in self._running_loss and self._running_loss[n] > 0.0
        ]
        if not known:
            mults = np.ones(len(self.train_names), dtype=np.float64)
            return self.base_weights.copy(), mults

        ref = float(np.median(known))
        mults = np.ones(len(self.train_names), dtype=np.float64)
        for i, name in enumerate(self.train_names):
            loss_i = self._running_loss.get(name)
            if loss_i is not None and loss_i > 0.0:
                raw_m = (loss_i / max(ref, 1e-12)) ** self.gamma
                mults[i] = float(np.clip(raw_m, self.min_mult, self.max_mult))

        w_new = self.base_weights * mults
        w_sum = float(w_new.sum())
        if w_sum > 0.0:
            w_new = w_new / w_sum
        else:
            w_new = self.base_weights.copy()
        self.last_multipliers = mults
        return w_new, mults

    def on_validation_end(self, trainer, pl_module) -> None:
        """Update ``BalancedBatchSampler.weights`` from per-dataset val losses.

        Uses ``on_validation_end`` (not ``on_validation_epoch_end``) because
        Lightning runs callback ``on_validation_epoch_end`` hooks *before*
        ``pl_module.on_validation_epoch_end()`` logs ``val/{name}/loss`` and
        flushes them into ``trainer.callback_metrics``.
        """
        if trainer.sanity_checking or self.gamma <= 0.0:
            return
        from sleap_nn.data.topdown_warp import BalancedDataLoader

        metrics = trainer.callback_metrics
        val_losses: Dict[str, float] = {}
        for name in self.train_names:
            v = metrics.get(f"val/{name}/loss", None)
            if v is not None:
                val_losses[name] = float(v.item() if hasattr(v, "item") else v)
        if not val_losses:
            return

        w_new, mults = self.compute_updated_weights(val_losses)
        loaders = [
            dl
            for dl in TilingEpochCallback._iter_dataloaders(trainer.train_dataloader)
            if isinstance(dl, BalancedDataLoader)
        ]
        for dl in loaders:
            sampler = getattr(dl, "batch_sampler", None)
            if sampler is not None and getattr(sampler, "weights", None) is not None:
                if len(sampler.weights) == len(w_new):
                    sampler.weights = w_new.copy()
        if trainer.is_global_zero:
            logger.info(
                f"Dynamic importance sampling: updated {len(w_new)} file weights from {len(val_losses)} val datasets "
                f"(gamma={self.gamma}, mult range=[{mults.min():.2f}x, {mults.max():.2f}x])."
            )


class ResumeReseed(Callback):
    """Seed the random generators for the resumed epoch when a run is resumed.

    On one device without an epoch-aware sampler, the train loader shuffles with
    the global torch random generator, and the augmentations draw from the global
    generators too. A resumed run seeds them again with ``trainer_config.seed``,
    so without this its first epoch replays the first epoch of the original run
    (same order, same augmentation draws), its second the second, and so on.

    Added when ``trainer_config.reseed_on_resume`` is on (off by default). When
    training starts from a checkpoint (``current_epoch`` above 0), this seeds
    ``random``, numpy and torch with ``seed + current_epoch``. The resumed epochs
    then differ from the ones already trained; they are not the ones an
    uninterrupted run would draw. A run that is not resumed is unchanged.
    """

    def __init__(self, seed: int):
        """Initialize with the run's ``trainer_config.seed``."""
        super().__init__()
        self.seed = int(seed)

    def on_train_start(self, trainer, pl_module) -> None:
        """Reseed before the first resumed epoch draws its order."""
        epoch = int(trainer.current_epoch)
        if epoch <= 0:
            return
        seed = (self.seed + epoch) % (2**32)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # also seeds every CUDA device


class EmbeddingEvaluationCallback(Callback):
    """Per-epoch retrieval evaluation for the ``embedding`` model type.

    Mirrors :class:`SegmentationEvaluationCallback`'s lifecycle: flips
    ``pl_module._collect_val_predictions`` on at validation start so the embedding
    ``validation_step`` collects per-crop ``{"embedding": vec}`` + ``{"label": id}``,
    then computes retrieval (rank-1 / mAP), verification (ROC-AUC / EER) and cosine-kNN
    accuracy over the val set (leave-self-out gallery == query; see
    :func:`sleap_nn.evaluation.embedding_leave_self_out_eval`). Crops whose identity
    has no other val crop are not scored; their count goes to wandb as
    ``eval/val/n_no_positive_queries``.

    Crucially it logs the selected metric BOTH via ``pl_module.log`` (so it lands in
    ``trainer.callback_metrics`` for ``ModelCheckpoint`` / ``EarlyStopping`` to select
    on a retrieval metric, NOT ``val/loss``) AND to wandb. The selection scalar is
    broadcast from rank 0 so every rank logs the same value (no DDP deadlock).

    Attributes:
        eval_frequency: Run evaluation every N epochs (default: 1).
        knn_k: k for the cosine-kNN accuracy.
        last_val_embeddings: The latest validation pass's embeddings (rank 0), which
            the embedding scatter viz reuses.
    """

    def __init__(self, eval_frequency: int = 1, knn_k: int = 7):
        """Initialize the callback.

        It logs every selection metric (rank1 / mAP / auc / eer / knn_acc); which one
        ModelCheckpoint and EarlyStopping monitor is ``trainer_config.eval.select_metric``.
        """
        super().__init__()
        self.eval_frequency = eval_frequency
        self.knn_k = knn_k
        # Last successfully computed metrics, re-logged on epochs that do not
        # evaluate so the monitored key is never ABSENT from
        # ``trainer.callback_metrics``. `ModelCheckpoint` raises
        # `MisconfigurationException: could not find the monitored key` the first
        # time it looks for a key that was never logged -- which, with
        # `eval.frequency > 1`, is the end of epoch 0.
        self._last_metrics = None
        # The val embeddings of the latest validation pass, as
        # ``{"epoch", "embedding" (N, D) float32, "label" (N,)}`` (rank 0 only). The
        # embedding scatter (`UnifiedVizCallback`) plots these instead of decoding and
        # embedding the val crops a second time.
        self.last_val_embeddings = None

    def _get_wandb_logger(self, trainer):
        from lightning.pytorch.loggers import WandbLogger

        for log in trainer.loggers:
            if isinstance(log, WandbLogger):
                return log
        return None

    def on_validation_epoch_start(self, trainer, pl_module):
        """Enable per-crop embedding collection on rank 0 (skip sanity check).

        Only rank 0 computes the metrics, and every rank runs the full val set (the
        embedding val loader is not sharded), so collecting on other ranks would only
        accumulate crops that nothing reads.
        """
        if trainer.sanity_checking:
            return
        pl_module._collect_val_predictions = bool(trainer.is_global_zero)

    @staticmethod
    def _stack_collected(predictions: list, ground_truth: list):
        """The collected per-crop dicts as ``(embeddings (N, D), labels (N,))``."""
        import numpy as np

        emb = np.stack([p["embedding"].numpy() for p in predictions])
        y = np.asarray([g["label"] for g in ground_truth])
        return emb, y

    def _compute_metrics(self, emb, y) -> dict:
        """Leave-self-out retrieval/verification/kNN over the collected val embeddings.

        Delegates to :func:`sleap_nn.evaluation.embedding_leave_self_out_eval` so the
        per-epoch selection metric and the post-training headline (train.py) use the
        exact same protocol.
        """
        from sleap_nn.evaluation import embedding_leave_self_out_eval

        return embedding_leave_self_out_eval(emb, y, k=self.knn_k)

    def on_validation_epoch_end(self, trainer, pl_module):
        """Compute retrieval metrics; log to callback_metrics (selection) + wandb."""
        # Nothing is collected during the sanity pass (see on_validation_epoch_start),
        # so evaluating there would only warn about an empty val set.
        should_evaluate = (
            (trainer.current_epoch + 1) % self.eval_frequency == 0
            and trainer.is_global_zero
            and not trainer.sanity_checking
        )

        collected = None
        if (
            trainer.is_global_zero
            and not trainer.sanity_checking
            and pl_module.val_predictions
            and pl_module.val_ground_truth
        ):
            # Rank 0 must reach the broadcasts below whatever happens here, or every
            # other rank waits on them; a failure only skips this epoch's eval.
            try:
                collected = self._stack_collected(
                    pl_module.val_predictions, pl_module.val_ground_truth
                )
            except Exception as e:
                logger.warning(f"Could not stack the val embeddings: {e}")
            else:
                self.last_val_embeddings = {
                    "epoch": trainer.current_epoch,
                    "embedding": collected[0],
                    "label": collected[1],
                }

        metrics = None
        if should_evaluate:
            if collected is None:
                logger.warning("No embeddings collected for embedding evaluation.")
            else:
                try:
                    metrics = self._compute_metrics(*collected)
                    n_no_positive = metrics.get("n_no_positive_queries", 0)
                    logger.info(
                        f"Epoch {trainer.current_epoch} embedding eval: "
                        f"rank1={metrics['rank1']:.4f} mAP={metrics['mAP']:.4f} "
                        f"auc={metrics['auc']} knn_acc={metrics['knn_acc']:.4f}"
                        + (
                            f" ({n_no_positive} val crops have no other crop of "
                            "their identity and are not scored)"
                            if n_no_positive
                            else ""
                        )
                    )
                    wandb_logger = self._get_wandb_logger(trainer)
                    if wandb_logger is not None:
                        # The selection metrics (rank1/mAP/auc/eer/knn_acc) are logged
                        # below via pl_module.log (which Lightning forwards to wandb), so
                        # only log any EXTRA keys here to avoid double-logging the series.
                        _selected = {"rank1", "mAP", "auc", "eer", "knn_acc"}
                        log_dict = {
                            f"eval/val/{k}": v
                            for k, v in metrics.items()
                            if k not in _selected
                        }
                        if log_dict:
                            log_dict["epoch"] = trainer.current_epoch
                            wandb_logger.experiment.log(log_dict, commit=False)
                except Exception as e:
                    logger.warning(f"Embedding epoch-end evaluation failed: {e}")

        # Whether metrics were actually computed this epoch is known only on rank 0
        # (eval cadence + data availability + a possibly-swallowed exception). Broadcast
        # the flag so EVERY rank takes the SAME logging branch — mismatched ``self.log``
        # calls across ranks would hang the DDP sync barrier.
        have_metrics = bool(trainer.strategy.broadcast(metrics is not None, src=0))
        if have_metrics and metrics is not None:
            self._last_metrics = metrics

        # Log on EVERY validation epoch, not only on eval epochs. Skipping the log
        # entirely left the key absent from ``callback_metrics`` until the first
        # eval epoch, and `ModelCheckpoint` raises rather than tolerating a missing
        # monitor -- so any `eval.frequency > 1` run died at the end of epoch 0
        # (`EarlyStopping` had been given `strict=False` for this; there is no such
        # escape hatch for the checkpointer). Non-eval epochs re-log the last
        # computed values, and before the first successful eval they log NaN, which
        # `ModelCheckpoint` can never select as "best". The checkpointer is also
        # pinned to the eval cadence (`every_n_epochs`) in `model_trainer`, so a
        # carried-forward value is never what a saved "best" was chosen on.
        source = metrics if metrics is not None else self._last_metrics
        for k in ("rank1", "mAP", "auc", "eer", "knn_acc"):
            v = (
                float(source[k])
                if (source is not None and source.get(k) is not None)
                else float("nan")
            )
            v = trainer.strategy.broadcast(v, src=0)
            pl_module.log(
                f"eval/val/{k}",
                v,
                on_epoch=True,
                sync_dist=False,
                rank_zero_only=False,
            )

        pl_module._collect_val_predictions = False
        # Clear on every rank, not only rank 0, so nothing can accumulate across
        # epochs on a rank whose collections are never consumed.
        pl_module.val_predictions = []
        pl_module.val_ground_truth = []
        trainer.strategy.barrier()


def _batch_num_samples(batch) -> int:
    """Best-effort number of samples in a collated training batch."""
    if isinstance(batch, dict):
        for key in ("instance_image", "image"):
            v = batch.get(key)
            if hasattr(v, "shape") and len(v.shape) > 0:
                return int(v.shape[0])
        for v in batch.values():
            if hasattr(v, "shape") and len(v.shape) > 0:
                return int(v.shape[0])
        if "frame_idx" in batch:
            return len(batch["frame_idx"])
    elif isinstance(batch, (list, tuple)) and len(batch):
        return _batch_num_samples(batch[0])
    elif hasattr(batch, "shape") and len(batch.shape) > 0:
        return int(batch.shape[0])
    return 0


class ThroughputMonitor(Callback):
    """Log training speed and input-pipeline stalls every ``log_every_n_steps``.

    Timing is measured over windows of ``log_every_n_steps`` training batches and
    is reset at the start of every train epoch and around validation, so the
    reported rates are *train-only* (unlike the epoch-level ``train/samples_per_sec``
    which historically included the validation loop).

    Host-side timings use ``time.perf_counter`` and add no device syncs. When the
    module runs on CUDA, a pair of CUDA events is also recorded around each step
    and read back once per window (a single sync on the last event), which gives
    the fraction of the window the GPU was actually idle -- the true cost of a
    slow dataloader, independent of how far the host runs ahead of the device.

    Logged keys (to every Lightning logger, at ``trainer.global_step``):

    * ``perf/samples_per_sec``: training samples (crops/frames) per second,
      summed over all ranks (per-rank batch x world size).
    * ``perf/steps_per_sec``, ``perf/iter_time_ms``: training batches per second
      and wall time per batch (a batch, not an optimizer step, under
      ``accumulate_grad_batches``).
    * ``perf/data_wait_ms``, ``perf/data_wait_frac``: host time between the end
      of one batch and the start of the next (dataloader fetch + host-to-device
      copy + loop overhead), per batch and as a fraction of wall time.
    * ``perf/compute_ms``: host time inside the step (forward/backward/optimizer
      launch; equals device time only if the step synchronizes).
    * ``perf/gpu_idle_frac``: fraction of the window the GPU stream was idle
      between steps (CUDA only). This is the stall metric to watch: when the
      step has no host sync the host runs ahead of the GPU, so
      ``data_wait_frac`` can be high while the GPU is still fully busy.
    * ``perf/max_mem_gb``, ``perf/max_mem_reserved_gb``: peak allocated/reserved
      CUDA memory on this rank since the start of training.
    * ``perf/lr/<group>``: learning rate of every optimizer param group (named by
      the group's ``"name"`` key when present, else its index).

    Args:
        log_every_n_steps: Window size (in training batches) between logs.
        log_to_console: Also emit a one-line ``loguru`` summary on rank 0.
        cuda_events: Measure GPU idle time with CUDA events (CUDA only).
    """

    def __init__(
        self,
        log_every_n_steps: int = 50,
        log_to_console: bool = True,
        cuda_events: bool = True,
    ):
        """Initialize the monitor."""
        super().__init__()
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.log_to_console = log_to_console
        self.cuda_events = cuda_events
        # Every window's metrics (rank-local), e.g. for tests and benchmarks.
        self.history = []
        self._reset()

    def _reset(self):
        self._window_start = None
        self._prev_end = None
        self._step_start = None
        self._wait = 0.0
        self._compute = 0.0
        self._n = 0
        self._samples = 0
        self._events = []

    def _use_events(self, pl_module) -> bool:
        import torch

        return (
            self.cuda_events
            and torch.cuda.is_available()
            and getattr(pl_module.device, "type", "cpu") == "cuda"
        )

    def on_train_epoch_start(self, trainer, pl_module):
        """Start a fresh window each epoch."""
        self._reset()

    def on_validation_start(self, trainer, pl_module):
        """Drop the partial window so validation never counts as train time."""
        self._reset()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Record the end of the data wait / start of compute."""
        now = time.perf_counter()
        if self._window_start is None:
            # First batch of a window opened by a reset: its wait is unknown.
            self._window_start = now
        elif self._prev_end is not None:
            self._wait += now - self._prev_end
        self._step_start = now
        if self._use_events(pl_module):
            import torch

            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._events.append([start, None])

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Accumulate the step and log once the window is full."""
        now = time.perf_counter()
        if self._step_start is None:
            return
        self._compute += now - self._step_start
        self._prev_end = now
        self._n += 1
        self._samples += _batch_num_samples(batch)
        if self._events and self._events[-1][1] is None:
            import torch

            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._events[-1][1] = end
        if self._n >= self.log_every_n_steps:
            self._log_window(trainer, pl_module, now)
            # Next window starts where this one ended (keeps the wait of its
            # first batch).
            self._window_start = now
            self._wait = self._compute = 0.0
            self._n = self._samples = 0
            self._events = []

    def _log_window(self, trainer, pl_module, now):
        import torch

        wall = max(now - self._window_start, 1e-9)
        world = int(getattr(trainer, "world_size", 1) or 1)
        metrics = {
            "perf/samples_per_sec": self._samples * world / wall,
            "perf/steps_per_sec": self._n / wall,
            "perf/iter_time_ms": 1000.0 * wall / self._n,
            "perf/data_wait_ms": 1000.0 * self._wait / self._n,
            "perf/data_wait_frac": self._wait / wall,
            "perf/compute_ms": 1000.0 * self._compute / self._n,
        }
        events = [e for e in self._events if e[1] is not None]
        if len(events) >= 2:
            events[-1][1].synchronize()
            busy = sum(s.elapsed_time(e) for s, e in events)
            span = events[0][0].elapsed_time(events[-1][1])
            if span > 0:
                metrics["perf/gpu_idle_frac"] = max(0.0, 1.0 - busy / span)
        if torch.cuda.is_available() and pl_module.device.type == "cuda":
            dev = pl_module.device
            metrics["perf/max_mem_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
            metrics["perf/max_mem_reserved_gb"] = (
                torch.cuda.max_memory_reserved(dev) / 1e9
            )
        for opt_idx, opt in enumerate(trainer.optimizers):
            for g_idx, group in enumerate(opt.param_groups):
                name = group.get("name", str(g_idx))
                prefix = "perf/lr" if opt_idx == 0 else f"perf/lr_opt{opt_idx}"
                metrics[f"{prefix}/{name}"] = float(group["lr"])
        self.history.append(metrics)
        if trainer.is_global_zero:
            for lg in trainer.loggers:
                lg.log_metrics(metrics, step=trainer.global_step)
            if self.log_to_console:
                idle = metrics.get("perf/gpu_idle_frac")
                logger.info(
                    f"[throughput] step {trainer.global_step}: "
                    f"{metrics['perf/samples_per_sec']:.1f} samples/s, "
                    f"iter {metrics['perf/iter_time_ms']:.1f} ms, "
                    f"data wait {metrics['perf/data_wait_ms']:.1f} ms "
                    f"({100 * metrics['perf/data_wait_frac']:.1f}%)"
                    + (f", GPU idle {100 * idle:.1f}%" if idle is not None else "")
                    + (
                        f", max mem {metrics['perf/max_mem_gb']:.1f} GB"
                        if "perf/max_mem_gb" in metrics
                        else ""
                    )
                )


class EncoderFreezeSchedule(Callback):
    """Freeze part of the model for the first ``unfreeze_at_step`` steps.

    The usual "warm up the new head on a frozen pretrained encoder, then fine-tune
    everything" recipe. Freezing happens in ``on_fit_start`` -- AFTER
    ``configure_optimizers`` -- so the frozen parameters are already in their
    optimizer groups (with their ``encoder_lr_scale`` / ``layer_decay`` LRs) and
    simply receive no gradient (Adam/AdamW skip parameters whose ``grad`` is
    ``None``, weight decay included) until they are unfrozen. Do NOT combine with
    the backbone's ``freeze: true``, which keeps the encoder out of the optimizer.

    Under DDP the model is wrapped before ``on_fit_start``, so DDP has registered
    the frozen parameters and would wait forever for their gradients. ``setup``
    therefore turns on ``find_unused_parameters`` for a ``DDPStrategy`` (and
    refuses an explicit ``find_unused_parameters=False`` / ``static_graph``, or
    any other multi-process strategy).

    Args:
        targets: Selectors of what to freeze (see
            `sleap_nn.training.weight_transfer.resolve_selector`): ``"encoder"``
            (default), ``"embeddings"``, ``"blocks[:6]"``, ``"backbone"``, globs.
            ``"encoder"`` also keeps the encoder in eval mode while frozen
            (BatchNorm statistics, stochastic depth), as ``freeze: true`` does.
        unfreeze_at_step: Global step at which to unfreeze. ``None`` keeps the
            targets frozen for the whole run (static partial freezing).
    """

    def __init__(
        self,
        targets: Optional[list] = None,
        unfreeze_at_step: Optional[int] = None,
    ):
        """Initialize the schedule."""
        super().__init__()
        self.targets = list(targets or ["encoder"])
        self.unfreeze_at_step = unfreeze_at_step
        self.frozen: list = []
        self._uses_mixin = False

    def _backbone(self, pl_module):
        return getattr(getattr(pl_module, "model", None), "backbone", None)

    def setup(self, trainer, pl_module, stage):
        """Make DDP tolerate parameters that get no gradient while frozen.

        Runs before the strategy wraps the model, so the flag reaches
        ``DistributedDataParallel``.
        """
        if stage != "fit":
            return
        from lightning.pytorch.strategies import DDPStrategy, ParallelStrategy

        strategy = trainer.strategy
        if isinstance(strategy, DDPStrategy):
            ddp_kwargs = strategy._ddp_kwargs
            if ddp_kwargs.get("find_unused_parameters") is False or ddp_kwargs.get(
                "static_graph"
            ):
                message = (
                    "trainer_config.freeze_schedule freezes parameters after DDP has "
                    "wrapped the model, which needs find_unused_parameters=True and "
                    "no static_graph. Use trainer_strategy 'ddp' or "
                    "'ddp_find_unused_parameters_true'."
                )
                logger.error(message)
                raise ValueError(message)
            if not ddp_kwargs.get("find_unused_parameters"):
                ddp_kwargs["find_unused_parameters"] = True
                logger.info(
                    "EncoderFreezeSchedule: enabled DDP find_unused_parameters "
                    "(frozen parameters get no gradient)."
                )
        elif isinstance(strategy, ParallelStrategy) and strategy.world_size > 1:
            message = (
                "trainer_config.freeze_schedule supports single-device and DDP "
                f"training only, not {type(strategy).__name__}."
            )
            logger.error(message)
            raise ValueError(message)

    def on_fit_start(self, trainer, pl_module):
        """Freeze the targets (after the optimizer has been built)."""
        from sleap_nn.training.weight_transfer import (
            select_params,
            set_requires_grad,
        )

        if self.unfreeze_at_step is not None and trainer.global_step >= (
            self.unfreeze_at_step
        ):
            return  # resumed past the unfreeze point
        if not select_params(pl_module, self.targets):
            message = f"freeze_schedule targets {self.targets} match no parameter."
            logger.error(message)
            raise ValueError(message)
        backbone = self._backbone(pl_module)
        if "encoder" in self.targets and hasattr(backbone, "freeze_encoder"):
            if getattr(backbone, "freeze", False) and self.unfreeze_at_step is not None:
                message = (
                    "freeze_schedule.unfreeze_at_step is set but the backbone is "
                    "frozen by its config (freeze: true), which keeps the encoder out "
                    "of the optimizer so it would never train. Set freeze: false."
                )
                logger.error(message)
                raise ValueError(message)
            self._uses_mixin = True
        self.frozen = set_requires_grad(pl_module, self.targets, False)
        if self._uses_mixin:
            # Eval mode for the frozen encoder (BatchNorm statistics, drop path).
            backbone.freeze_encoder()
        in_optim = {
            id(p)
            for opt in trainer.optimizers
            for g in opt.param_groups
            for p in g["params"]
        }
        params = dict(pl_module.named_parameters())
        outside = [n for n in self.frozen if id(params[n]) not in in_optim]
        if outside and self.unfreeze_at_step is not None:
            logger.warning(
                f"EncoderFreezeSchedule: {len(outside)} frozen parameters are not "
                "in the optimizer and will not train after unfreezing."
            )
        logger.info(
            f"EncoderFreezeSchedule: froze {len(self.frozen)} parameter tensors "
            f"({self.targets}) until step {self.unfreeze_at_step}."
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Unfreeze once ``global_step`` reaches ``unfreeze_at_step``."""
        if (
            not self.frozen
            or self.unfreeze_at_step is None
            or trainer.global_step < self.unfreeze_at_step
        ):
            return
        if self._uses_mixin:
            self._backbone(pl_module).unfreeze_encoder()
        # Only what this callback froze (not parameters excluded on purpose).
        params = dict(pl_module.named_parameters())
        for name in self.frozen:
            params[name].requires_grad_(True)
        logger.info(
            f"EncoderFreezeSchedule: unfroze {len(self.frozen)} parameter tensors "
            f"at step {trainer.global_step}."
        )
        self.frozen = []
