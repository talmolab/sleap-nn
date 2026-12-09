"""Model information display for trained models and configs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional, Tuple


def _format_param_count(count) -> str:
    """Format parameter count to human-readable string."""
    if count is None:
        return "N/A"
    count = int(count)
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def _format_model_type(model_type: Optional[str]) -> str:
    """Format model type to human-readable string."""
    if model_type is None:
        return "Unknown"
    if model_type in _MODEL_TYPE_NAMES:
        return _MODEL_TYPE_NAMES[model_type]
    return model_type.replace("_", " ").title()


# Display names that title-casing would mangle.
_MODEL_TYPE_NAMES = {
    "bbox_centernet": "Bounding Box (CenterNet)",
    "bbox_ssd": "Bounding Box (SSD)",
    "bbox_detr": "Bounding Box (DETR)",
}


def _format_file_size(size_bytes: int) -> str:
    """Format file size to human-readable string."""
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.1f} GB"
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.1f} MB"
    if size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.1f} KB"
    return f"{size_bytes} B"


def _shorten_path(path: str, max_len: int = 50) -> str:
    """Shorten a path for display, keeping the end."""
    if len(path) <= max_len:
        return path
    return "..." + path[-(max_len - 3) :]


def _format_backbone_summary(cfg, backbone_type: str) -> str:
    """Format backbone config as a one-line summary."""
    from omegaconf import OmegaConf

    if backbone_type is None:
        return "Unknown"

    bb = cfg.model_config.backbone_config[backbone_type]
    if bb is None:
        return backbone_type

    if backbone_type == "unet":
        parts = [f"{bb.filters} filters"]
        if hasattr(bb, "filters_rate") and bb.filters_rate is not None:
            parts.append(f"{bb.filters_rate}x rate")
        parts.append(f"stride {bb.max_stride}")
        return f"UNet ({', '.join(parts)})"
    elif backbone_type == "convnext":
        model_type = getattr(bb, "model_type", "custom")
        return f"ConvNeXt ({model_type}, stride {bb.max_stride})"
    elif backbone_type == "swint":
        model_type = getattr(bb, "model_type", "custom")
        return f"SwinT ({model_type}, stride {bb.max_stride})"
    else:
        return backbone_type


def _format_head_summary(cfg, model_type: str) -> str:
    """Format head config as a one-line summary."""
    if model_type is None:
        return "Unknown"

    head_cfg = cfg.model_config.head_configs[model_type]
    if head_cfg is None:
        return _format_model_type(model_type)

    if model_type == "bbox_detr" and head_cfg.detr is not None:
        leaf = head_cfg.detr
        n = len(leaf.categories or [])
        parts = [
            f"output_stride={leaf.output_stride}",
            f"{leaf.num_queries} queries",
            f"{leaf.dec_layers} decoder layers",
        ]
        if n:
            parts.append(f"{n} {'category' if n == 1 else 'categories'}")
        return f"DETR boxes ({', '.join(parts)})"

    if model_type in ("bbox_centernet", "bbox_ssd"):
        leaf = head_cfg.center if model_type == "bbox_centernet" else head_cfg.ssd
        if leaf is not None:
            n = len(leaf.categories or [])
            parts = [f"output_stride={leaf.output_stride}"]
            if model_type == "bbox_ssd":
                anchors = len(leaf.anchor_scales) * len(leaf.aspect_ratios)
                parts.append(f"{leaf.num_levels} levels, {anchors} anchors/cell")
            if n:
                parts.append(f"{n} {'category' if n == 1 else 'categories'}")
            style = "CenterNet" if model_type == "bbox_centernet" else "SSD"
            return f"{style} boxes ({', '.join(parts)})"

    parts = []

    # Confidence maps info
    confmaps = getattr(head_cfg, "confmaps", None)
    if confmaps is not None:
        parts.append(f"sigma={confmaps.sigma}")
        parts.append(f"output_stride={confmaps.output_stride}")
        part_names = getattr(confmaps, "part_names", None)
        if part_names is not None:
            parts.append(f"{len(part_names)} parts")

    # PAFs info (bottom-up models)
    pafs = getattr(head_cfg, "pafs", None)
    if pafs is not None:
        parts.append(f"PAFs (sigma={pafs.sigma}, stride={pafs.output_stride})")

    if parts:
        return f"ConfMaps ({', '.join(parts)})"
    return _format_model_type(model_type)


# Model types whose crops can be box-scaled (``preprocessing.crop_mode: bbox``).
_BBOX_CROP_MODEL_TYPES = ("centered_instance", "multi_class_topdown")


def _format_bbox_crop(pre) -> str:
    """Format the box-scaled crop settings of a preprocessing config as one line."""
    from omegaconf import OmegaConf

    def _value(key, default, unit=""):
        # A null min size is set from the training boxes when training starts.
        value = OmegaConf.select(pre, key, default=default)
        return "auto" if value is None else f"{value:g}{unit}"

    aspect = OmegaConf.select(pre, "crop_bbox_aspect", default="square")
    # The crop size is on the "Preprocessing" row.
    parts = [
        f"aspect={aspect}",
        f"padding={_value('crop_bbox_padding', 0.1)}",
        f"min_size={_value('crop_bbox_min_size', None, 'px')}",
    ]
    return f"bbox ({', '.join(parts)})"


# (metrics key, label) rows of the eval table for a bounding-box detector.
_BBOX_METRIC_ROWS = (
    ("bbox_mAP", "mAP@[.50:.95] (box IoU)"),
    ("bbox_AP50", "AP50"),
    ("bbox_AP75", "AP75"),
    ("bbox_AR", "AR"),
    ("bbox_f1", "Best F1 (IoU 0.5)"),
    ("bbox_precision", "Precision at best F1"),
    ("bbox_recall", "Recall at best F1"),
    ("bbox_f1_threshold", "Score threshold at best F1"),
)


def _load_training_log(model_dir: Path) -> Optional[dict]:
    """Load training_log.csv and extract summary stats."""
    log_path = model_dir / "training_log.csv"
    if not log_path.exists():
        return None

    with open(log_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return None

    # The trainer logs `train/loss` / `val/loss`; logs from older versions used
    # `train_loss` / `val_loss`. Prefer the current names and fall back to the old.
    train_loss_keys = ("train/loss", "train_loss")
    val_loss_keys = ("val/loss", "val_loss")

    def _safe_float(row, *keys):
        for key in keys:
            v = row.get(key, "")
            if v:
                try:
                    return float(v)
                except ValueError:
                    pass
        return None

    # Parse val loss values, skipping empty strings
    val_losses = []
    for row in rows:
        vl = _safe_float(row, *val_loss_keys)
        if vl is not None:
            try:
                val_losses.append((int(row["epoch"]), vl))
            except (ValueError, KeyError):
                continue

    last_row = rows[-1]
    best_val = min(val_losses, key=lambda x: x[1]) if val_losses else (None, None)

    return {
        "epochs_trained": int(last_row["epoch"]) + 1 if "epoch" in last_row else None,
        "final_train_loss": _safe_float(last_row, *train_loss_keys),
        "final_val_loss": _safe_float(last_row, *val_loss_keys),
        "best_val_loss": best_val[1],
        "best_val_epoch": best_val[0],
        "final_lr": _safe_float(last_row, "learning_rate"),
    }


# (metrics key, label) rows of the eval table for an embedding (re-ID) model.
_EMBEDDING_METRIC_ROWS = (
    ("rank1", "Rank-1"),
    ("mAP", "mAP"),
    ("auc", "ROC-AUC"),
    ("eer", "EER"),
    ("knn_acc", "kNN accuracy"),
)


def _load_available_metrics(
    model_dir: Path, *, allow_pickle: bool = False
) -> tuple[Optional[dict], str, Optional[str]]:
    """Try to load metrics safely.

    Returns:
        ``(metrics_dict, split_name, skipped_pickle_note)``. When a legacy
        pickled ``.npz`` is skipped because ``allow_pickle=False`` and no safe
        metrics file is found, ``skipped_pickle_note`` explains how to opt in.
    """
    from sleap_nn.evaluation import PickledMetricsError, load_metrics

    skipped_note: Optional[str] = None
    for split in ("val", "train"):
        try:
            metrics = load_metrics(
                str(model_dir),
                split=split,
                dataset_idx=0,
                allow_pickle=allow_pickle,
            )
            return metrics, split, None
        except FileNotFoundError:
            continue
        except PickledMetricsError as e:
            if skipped_note is None:
                skipped_note = str(e)
            continue
    return None, "", skipped_note


def model_rows(cfg) -> List[Tuple[str, str]]:
    """Return the ``(label, value)`` rows of the model table for ``cfg``."""
    from omegaconf import OmegaConf

    from sleap_nn.config.utils import (
        get_backbone_type_from_cfg,
        get_model_type_from_cfg,
    )

    model_type = get_model_type_from_cfg(cfg)
    backbone_type = get_backbone_type_from_cfg(cfg)
    rows: List[Tuple[str, str]] = []

    def add(label: str, value: str) -> None:
        rows.append((label, value))

    run_name = OmegaConf.select(cfg, "trainer_config.run_name", default=None)
    if run_name:
        add("Run name", str(run_name))

    description = OmegaConf.select(cfg, "description", default=None)
    if description:
        add("Description", str(description))

    version = OmegaConf.select(cfg, "sleap_nn_version", default=None)
    if version:
        add("sleap-nn version", str(version))

    add("Model type", _format_model_type(model_type))
    add("Backbone", _format_backbone_summary(cfg, backbone_type))
    add("Head", _format_head_summary(cfg, model_type))

    total_params = OmegaConf.select(cfg, "model_config.total_params", default=None)
    add("Total parameters", _format_param_count(total_params))

    # Skeleton info
    skeletons = OmegaConf.select(cfg, "data_config.skeletons", default=None)
    if skeletons and len(skeletons) > 0:
        skel = skeletons[0]
        nodes = OmegaConf.select(skel, "nodes", default=[])
        edges = OmegaConf.select(skel, "edges", default=[])
        node_names = [n.get("name", n) if hasattr(n, "get") else str(n) for n in nodes]
        n_nodes, n_edges = len(nodes), len(edges)
        add(
            "Skeleton",
            f"{n_nodes} {'node' if n_nodes == 1 else 'nodes'}, "
            f"{n_edges} {'edge' if n_edges == 1 else 'edges'}",
        )
        if node_names:
            add("Nodes", ", ".join(node_names))
        prefix_counts = _node_prefix_summary(node_names)
        if prefix_counts:
            add("Node prefixes", prefix_counts)

    return rows


def _node_prefix_summary(node_names) -> Optional[str]:
    """``"a/ (12), b/ (3), no prefix (2)"`` for prefixed node names, else ``None``.

    The prefixes are what ``sleap-nn predict --node_prefix`` selects by.
    """
    from sleap_nn.inference.node_filter import node_prefix_counts

    counts = node_prefix_counts([str(n) for n in node_names])
    if not any(prefix for prefix, _ in counts):
        return None
    return ", ".join(f"{prefix or 'no prefix'} ({n})" for prefix, n in counts)


def data_rows(cfg) -> List[Tuple[str, str]]:
    """Return the ``(label, value)`` rows of the data table for ``cfg``."""
    from omegaconf import OmegaConf

    from sleap_nn.config.utils import get_model_type_from_cfg

    model_type = get_model_type_from_cfg(cfg)
    rows: List[Tuple[str, str]] = []

    def add(label: str, value: str) -> None:
        rows.append((label, value))

    train_paths = OmegaConf.select(cfg, "data_config.train_labels_path", default=None)
    if train_paths:
        for tp in train_paths:
            add("Training data", _shorten_path(str(tp)))
    else:
        add("Training data", "N/A")

    val_paths = OmegaConf.select(cfg, "data_config.val_labels_path", default=None)
    if val_paths:
        for vp in val_paths:
            add("Validation data", _shorten_path(str(vp)))

    # Preprocessing summary
    pre = OmegaConf.select(cfg, "data_config.preprocessing", default=None)
    bbox_crop = (
        model_type in _BBOX_CROP_MODEL_TYPES
        and pre is not None
        and OmegaConf.select(pre, "crop_mode", default="fixed") == "bbox"
    )
    if pre is not None:
        scale = OmegaConf.select(pre, "scale", default=1.0)
        max_h = OmegaConf.select(pre, "max_height", default=None)
        max_w = OmegaConf.select(pre, "max_width", default=None)
        crop_size = OmegaConf.select(pre, "crop_size", default=None)

        parts = [f"scale={scale}"]
        if max_h is not None and max_w is not None:
            parts.append(f"{max_h}x{max_w}")
        if crop_size is not None:
            parts.append(f"crop={crop_size}")
        elif bbox_crop:
            # Sized from the training boxes when training starts.
            parts.append("crop=auto")
        else:
            parts.append("no crop")
        add("Preprocessing", ", ".join(parts))
    if bbox_crop:
        add("Crop mode", _format_bbox_crop(pre))
    if bbox_crop or model_type in ("bbox_centernet", "bbox_ssd", "bbox_detr"):
        # A detector and its box-scaled instance model must derive training boxes
        # the same way.
        source = OmegaConf.select(cfg, "data_config.bbox_source", default="auto")
        padding = OmegaConf.select(cfg, "data_config.bbox_padding", default=0.0)
        add("Training boxes", f"bbox_source={source}, bbox_padding={padding}")

    aug = OmegaConf.select(cfg, "data_config.use_augmentations_train", default=False)
    add("Augmentations", "Enabled" if aug else "Disabled")

    return rows


def training_rows(cfg) -> List[Tuple[str, str]]:
    """Return the ``(label, value)`` rows of the training table for ``cfg``."""
    from omegaconf import OmegaConf

    rows: List[Tuple[str, str]] = []

    def add(label: str, value: str) -> None:
        rows.append((label, value))

    opt_name = OmegaConf.select(cfg, "trainer_config.optimizer_name", default="Adam")
    lr = OmegaConf.select(cfg, "trainer_config.optimizer.lr", default=None)
    if lr is not None:
        add("Optimizer", f"{opt_name} (lr={lr})")
    else:
        add("Optimizer", str(opt_name))

    max_epochs = OmegaConf.select(cfg, "trainer_config.max_epochs", default=None)
    if max_epochs is not None:
        add("Max epochs", str(max_epochs))

    batch_size = OmegaConf.select(
        cfg, "trainer_config.train_data_loader.batch_size", default=None
    )
    if batch_size is not None:
        add("Batch size", str(batch_size))

    # LR scheduler
    step_lr = OmegaConf.select(cfg, "trainer_config.lr_scheduler.step_lr", default=None)
    reduce_lr = OmegaConf.select(
        cfg, "trainer_config.lr_scheduler.reduce_lr_on_plateau", default=None
    )
    from sleap_nn.config.trainer_config import fixed_length_lr_schedule

    fixed = fixed_length_lr_schedule(
        OmegaConf.select(cfg, "trainer_config.lr_scheduler", default=None)
    )
    if fixed is not None:
        # Chosen before step_lr / reduce_lr_on_plateau (the trainer's priority).
        add("LR scheduler", fixed)
    elif step_lr is not None:
        step_size = OmegaConf.select(step_lr, "step_size", default="?")
        gamma = OmegaConf.select(step_lr, "gamma", default="?")
        add("LR scheduler", f"StepLR (step={step_size}, gamma={gamma})")
    elif reduce_lr is not None:
        factor = OmegaConf.select(reduce_lr, "factor", default="?")
        patience = OmegaConf.select(reduce_lr, "patience", default="?")
        add("LR scheduler", f"ReduceLROnPlateau (factor={factor}, patience={patience})")
    else:
        add("LR scheduler", "None")

    # Early stopping
    es_enabled = OmegaConf.select(
        cfg, "trainer_config.early_stopping.stop_training_on_plateau", default=False
    )
    if es_enabled:
        patience = OmegaConf.select(
            cfg, "trainer_config.early_stopping.patience", default="?"
        )
        min_delta = OmegaConf.select(
            cfg, "trainer_config.early_stopping.min_delta", default="?"
        )
        add("Early stopping", f"patience={patience}, min_delta={min_delta}")
    else:
        add("Early stopping", "Disabled")

    return rows


def results_rows(log_stats: dict) -> List[Tuple[str, str]]:
    """Return the ``(label, value)`` rows of :func:`_load_training_log` stats."""
    rows: List[Tuple[str, str]] = []

    def add(label: str, value: str) -> None:
        rows.append((label, value))

    if log_stats["epochs_trained"] is not None:
        add("Epochs trained", str(log_stats["epochs_trained"]))
    if log_stats["final_train_loss"] is not None:
        add("Final train loss", f"{log_stats['final_train_loss']:.6f}")
    if log_stats["final_val_loss"] is not None:
        add("Final val loss", f"{log_stats['final_val_loss']:.6f}")
    if log_stats["best_val_loss"] is not None:
        add(
            "Best val loss",
            f"{log_stats['best_val_loss']:.6f} (epoch {log_stats['best_val_epoch']})",
        )
    if log_stats["final_lr"] is not None:
        add("Final LR", f"{log_stats['final_lr']}")

    return rows


def print_model_info(path: str, *, allow_pickle: bool = False) -> None:
    """Display model configuration and evaluation metrics.

    Args:
        path: Path to a trained model directory or a training config YAML file.
        allow_pickle: Allow unpickling legacy ``metrics.*.npz`` files that have
            no ``.json`` sibling. Default: ``False``.
    """
    from rich.console import Console
    from rich.table import Table

    from sleap_nn.config.utils import load_saved_config
    from sleap_nn.export.utils import load_training_config

    console = Console()
    p = Path(path)

    if not p.exists():
        console.print(f"[red]Error:[/red] Path not found: {path}")
        raise SystemExit(1)

    # Load config
    if p.is_dir():
        try:
            cfg = load_training_config(p)
        except FileNotFoundError:
            console.print(
                f"[red]Error:[/red] No training_config.yaml or .json found in {path}"
            )
            raise SystemExit(1)
        is_model_dir = True
        model_dir = p
    elif p.is_file() and p.suffix in (".yaml", ".yml"):
        cfg = load_saved_config(p)
        is_model_dir = False
        model_dir = None
    else:
        console.print(f"[red]Error:[/red] {path} is not a model directory or YAML file")
        raise SystemExit(1)

    # --- Table 1: Model Info ---
    table = Table(title="Model Info", show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    for label, value in model_rows(cfg):
        table.add_row(label, value)

    console.print(table)

    # --- Table 2: Data ---
    console.print()
    data_table = Table(title="Data", show_header=False)
    data_table.add_column("Property", style="cyan")
    data_table.add_column("Value", style="white")

    for label, value in data_rows(cfg):
        data_table.add_row(label, value)

    console.print(data_table)

    # --- Table 3: Training ---
    console.print()
    train_table = Table(title="Training", show_header=False)
    train_table.add_column("Property", style="cyan")
    train_table.add_column("Value", style="white")

    for label, value in training_rows(cfg):
        train_table.add_row(label, value)

    console.print(train_table)

    # Model-dir-only sections
    if not is_model_dir:
        return

    # --- Table 4: Training Results ---
    log_stats = _load_training_log(model_dir)
    if log_stats is not None:
        console.print()
        results_table = Table(title="Training Results", show_header=False)
        results_table.add_column("Property", style="cyan")
        results_table.add_column("Value", style="white")

        for label, value in results_rows(log_stats):
            results_table.add_row(label, value)

        console.print(results_table)

    # --- Table 5: Evaluation Metrics ---
    metrics, split, skipped_note = _load_available_metrics(
        model_dir, allow_pickle=allow_pickle
    )
    if metrics is not None:
        console.print()
        metrics_table = Table(title=f"Evaluation Metrics ({split})", show_header=False)
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="white")

        def _fmt(val, fmt=".4f"):
            if val is None:
                return "N/A"
            try:
                return f"{float(val):{fmt}}"
            except (TypeError, ValueError):
                return str(val)

        if "bbox_mAP" in metrics:
            # Bounding-box detector: COCO-style box metrics, no pose metrics.
            for key, label in _BBOX_METRIC_ROWS:
                metrics_table.add_row(label, _fmt(metrics.get(key)))
        elif "rank1" in metrics and "auc" in metrics:
            # Embedding (re-ID) retrieval metrics.
            for key, label in _EMBEDDING_METRIC_ROWS:
                metrics_table.add_row(label, _fmt(metrics.get(key)))
        else:
            # mOKS
            moks = metrics.get("mOKS", {})
            metrics_table.add_row("mOKS", _fmt(moks.get("mOKS")))

            # VOC metrics
            voc = metrics.get("voc_metrics", {})
            metrics_table.add_row("mAP (OKS)", _fmt(voc.get("oks_voc.mAP")))
            metrics_table.add_row("mAR (OKS)", _fmt(voc.get("oks_voc.mAR")))

            # Distance metrics
            dist = metrics.get("distance_metrics", {})
            metrics_table.add_row("Avg distance (px)", _fmt(dist.get("avg"), ".2f"))
            metrics_table.add_row("Median distance (px)", _fmt(dist.get("p50"), ".2f"))
            metrics_table.add_row("P95 distance (px)", _fmt(dist.get("p95"), ".2f"))

            # PCK metrics
            pck = metrics.get("pck_metrics", {})
            metrics_table.add_row("mPCK", _fmt(pck.get("mPCK")))
            metrics_table.add_row("PCK@5", _fmt(pck.get("PCK@5")))
            metrics_table.add_row("PCK@10", _fmt(pck.get("PCK@10")))

            # Visibility metrics
            vis = metrics.get("visibility_metrics", {})
            metrics_table.add_row("Vis. precision", _fmt(vis.get("precision")))
            metrics_table.add_row("Vis. recall", _fmt(vis.get("recall")))

        console.print(metrics_table)
    elif skipped_note is not None:
        console.print()
        console.print(f"[yellow]Note:[/yellow] {skipped_note}")

    # --- Table 6: Files ---
    console.print()
    files_table = Table(title="Files")
    files_table.add_column("File", style="cyan")
    files_table.add_column("Size", style="white", justify="right")

    files = sorted(
        [f for f in model_dir.iterdir() if f.is_file() and not f.name.startswith(".")],
        key=lambda f: f.name,
    )
    for f in files:
        files_table.add_row(f.name, _format_file_size(f.stat().st_size))

    console.print(files_table)
