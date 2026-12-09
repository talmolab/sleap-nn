"""Upload trained models to SLEAP Share (``sleap-nn share``).

One upload is one zip: a folder per model (``model.safetensors``,
``training_config.yaml``, metrics, training log) and a ``manifest.json`` with what
the model page shows. The same model files give the same bytes, so the archive's
SHA-256 identifies them. The URL of the upload goes straight into
``sleap-nn predict -m`` (see :mod:`sleap_nn.model_sources`).

Anyone with the link can download an upload, so what goes in is limited to model
files, and local paths are taken out of their configs and metrics. The upload
itself is done by the optional ``sleap-share`` package.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
import shutil
import tempfile
import time
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from loguru import logger
from omegaconf import DictConfig, OmegaConf

import sleap_nn
from sleap_nn.checkpoints import (
    SAFETENSORS_FILENAME,
    export_safetensors,
    resolve_weights_file,
    scrub_config_for_sharing,
)
from sleap_nn.config.utils import (
    get_backbone_type_from_cfg,
    get_model_type_from_cfg,
    load_saved_config,
    resolve_model_dir,
)
from sleap_nn.model_sources import SAFE_EXTENSIONS, normalize_model_source

CONFIG_FILENAME = "training_config.yaml"
MANIFEST_FILENAME = "manifest.json"

#: Limits of the server.
MAX_MODELS = 16
MAX_MANIFEST_BYTES = 1024 * 1024

#: What an upload may be named (shown as ``<github login>/<name>``).
UPLOAD_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")

#: The training log, which holds numbers only. Other text files may hold anything.
TRAINING_LOG_FILENAME = "training_log.csv"

#: Preview files of a model folder, by the part of the preview they are. They are
#: uploaded on their own, never in the archive.
PREVIEW_FILES = {
    "image": "preview.jpg",
    "gt": "preview.gt.json",
    "pred": "preview.pred.json",
}

#: Rows of ``sleap-nn info`` left out of the manifest's summary: fields of their own
#: in the manifest, and the paths of the training data.
_SUMMARY_SKIPPED = frozenset(
    {
        "Model type",
        "Backbone",
        "Total parameters",
        "Skeleton",
        "Nodes",
        "Training data",
        "Validation data",
    }
)

#: A string that is a local path: ``C:\...``, ``\\server\...``, ``/...``, ``~/...``,
#: ``./...``, ``../...``, ``file:...``.
_LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]|(~|\.\.?)?[\\/]\S|file:")

#: Timestamp of every archive entry (the earliest a zip can hold).
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)

_INSTALL_HINT = (
    "Uploading needs the sleap-share package. Install it with "
    '`pip install "sleap-nn[share]"`.'
)
_UPGRADE_HINT = (
    "The installed sleap-share is too old to upload models, which needs version 0.2.0 "
    'or newer. Update it with `pip install -U "sleap-share>=0.2.0"`.'
)
_LOGIN_HINT = (
    "You are not logged in to SLEAP Share, or your login has expired. Run "
    "`sleap-share login`, then try again."
)


class ShareError(Exception):
    """Models could not be shared. The message is for the user."""


@dataclass
class SharedModel:
    """One model of an upload.

    Attributes:
        name: Its folder in the archive.
        source: The model folder it came from.
        entry: Its entry in the manifest.
        files: Its files in the archive: name -> file on disk.
        preview: Its preview: part (see :data:`PREVIEW_FILES`) -> file on disk.
        modified: Modification time of its weights (seconds since the epoch).
    """

    name: str
    source: Path
    entry: Dict[str, Any] = field(default_factory=dict)
    files: Dict[str, Path] = field(default_factory=dict)
    preview: Dict[str, Path] = field(default_factory=dict)
    modified: float = 0.0


def check_upload_name(name: str) -> None:
    """Raise :class:`ShareError` unless ``name`` can name an upload."""
    if not UPLOAD_NAME_PATTERN.fullmatch(name):
        raise ShareError(
            f"'{name}' cannot be used as a name. Use up to 64 lowercase letters, "
            "digits, '.', '_' and '-', starting with a letter or digit."
        )


def folder_names(sources: Sequence[Path]) -> List[str]:
    """Return the archive folder of each model folder: valid and unique."""
    names: List[str] = []
    # Compared without case: the server and some file systems do.
    taken = {MANIFEST_FILENAME}
    for source in sources:
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name)
        base = re.sub(r"\.{2,}", ".", base).lstrip("._-")[:64].rstrip(".") or "model"
        name, n = base, 1
        while name.lower() in taken:
            n += 1
            name = f"{base[: 64 - len(f'-{n}')]}-{n}"
        taken.add(name.lower())
        names.append(name)
    return names


def scrub_local_paths(value: Any) -> Any:
    """Return JSON-like ``value`` with every local path cut to its last part."""
    if isinstance(value, str):
        if _LOCAL_PATH.match(value):
            return re.split(r"[\\/]", value.rstrip("\\/"))[-1]
        return value
    if isinstance(value, Mapping):
        return {scrub_local_paths(k): scrub_local_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_local_paths(v) for v in value]
    return value


def _json_safe(value: Any) -> Any:
    """Return ``value`` with NaN and infinity, which JSON does not have, as strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


# -- Manifest ----------------------------------------------------------------------


def flatten_metrics(metrics: Mapping[str, Any]) -> Dict[str, float]:
    """Return the finite numbers of an evaluation's metrics under flat keys.

    ``{"distance_metrics": {"p50": 1.2}}`` becomes ``{"distance.p50": 1.2}``. A key
    that already names its group (``oks_voc.mAP``, ``mOKS``) is kept as it is.
    Arrays, text and undefined values are left out.
    """
    flat: Dict[str, float] = {}

    def add(key: str, value: Any) -> None:
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            number = int(value) if isinstance(value, numbers.Integral) else float(value)
            # The COCO keypoint evaluation writes -1 for what is undefined.
            undefined = key.startswith("coco.") and number < 0
            if math.isfinite(number) and not undefined:
                flat[key] = number

    distances = metrics.get("distance_metrics") or {}
    for group, values in metrics.items():
        if not isinstance(values, Mapping):
            add(group, values)
            continue
        for key, value in values.items():
            if key.startswith(("oks_voc.", "pck_voc.")) and not key.endswith(
                (".mAP", ".mAR")
            ):
                continue  # Curves, which are 0 instead of arrays if nothing matched.
            if group == "detection_metrics" and key in distances:
                continue  # Centroid models: the same numbers twice.
            named = key == group or "." in key
            add(key if named else f"{group.removesuffix('_metrics')}.{key}", value)
    return flat


#: File names of evaluation outputs, the preferred form of a split's metrics last.
_METRICS_FILES = (
    re.compile(r"(?P<split>[a-z]+)(?:_(?P<idx>\d+))?_pred_metrics\.npz"),
    re.compile(r"metrics\.(?P<split>[a-z]+)\.(?P<idx>\d+)\.npz"),
    re.compile(r"metrics\.(?P<split>[a-z]+)\.(?P<idx>\d+)\.json"),
)


def load_model_metrics(
    model_dir: Path, *, allow_pickle: bool = False
) -> Dict[str, Dict[str, float]]:
    """Return the metrics of every evaluated split of a model folder.

    Splits are named ``train``, ``val`` and ``test``, and ``val.1``, ... for the
    further files of a split.

    Args:
        model_dir: The model folder.
        allow_pickle: Read pickled ``.npz`` metrics, which old versions wrote.
    """
    from sleap_nn.evaluation import PickledMetricsError, load_metrics

    found: Dict[Tuple[str, int], Path] = {}
    for pattern in _METRICS_FILES:
        for path in model_dir.iterdir():
            match = pattern.fullmatch(path.name)
            if match:
                found[match["split"], int(match["idx"] or 0)] = path

    metrics: Dict[str, Dict[str, float]] = {}
    for (split, idx), path in sorted(found.items()):
        try:
            flat = flatten_metrics(load_metrics(str(path), allow_pickle=allow_pickle))
        except PickledMetricsError:
            logger.info(f"Leaving out the metrics in {path}: the file is a pickle.")
            continue
        except Exception as e:  # noqa: BLE001 - metrics are only shown on the page.
            logger.warning(f"Could not read the metrics in {path}: {e}")
            continue
        if flat:
            metrics[split if idx == 0 else f"{split}.{idx}"] = flat
    return metrics


def _skeleton(cfg: DictConfig) -> Optional[Dict[str, Any]]:
    """Return the manifest's skeleton for a training config, ``None`` without one."""
    skeletons = OmegaConf.select(cfg, "data_config.skeletons", default=None)
    if not skeletons:
        return None
    skeleton = OmegaConf.to_container(skeletons, resolve=False)[0]

    def name(node: Any) -> str:
        return str(node["name"] if isinstance(node, Mapping) else node)

    nodes = [name(node) for node in skeleton.get("nodes") or []]
    edges = [
        [nodes.index(name(edge["source"])), nodes.index(name(edge["destination"]))]
        for edge in skeleton.get("edges") or []
    ]
    return {"nodes": nodes, "edges": edges}


def _summary(cfg: DictConfig, model_dir: Path) -> List[List[str]]:
    """Return the rows of ``sleap-nn info`` for the manifest's summary."""
    from sleap_nn import model_info

    rows = [
        *model_info.model_rows(cfg),
        *model_info.data_rows(cfg),
        *model_info.training_rows(cfg),
    ]
    stats = model_info._load_training_log(model_dir)
    if stats is not None:
        rows += model_info.results_rows(stats)
    # The server takes values of up to 4096 characters.
    return [[k, v[:4096]] for k, v in rows if k not in _SUMMARY_SKIPPED]


def _backbone(cfg: DictConfig) -> Optional[str]:
    """Return a short description of a training config's backbone."""
    from sleap_nn.model_info import _format_backbone_summary

    kind = get_backbone_type_from_cfg(cfg)
    if kind is None:
        return None
    hub_id = OmegaConf.select(
        cfg, f"model_config.backbone_config.{kind}.model_name", default=None
    )
    return str(hub_id or _format_backbone_summary(cfg, kind))[:256]


def manifest_entry(
    name: str, model_dir: Path, cfg: DictConfig, *, allow_pickle: bool = False
) -> Dict[str, Any]:
    """Return the manifest entry of one model.

    Args:
        name: The model's folder in the archive.
        model_dir: The model folder, for its training log and metrics.
        cfg: Its training config, as shared.
        allow_pickle: See :func:`load_model_metrics`.
    """
    entry: Dict[str, Any] = {"name": name}
    parts: Dict[str, Callable[[], Any]] = {
        "model_type": lambda: get_model_type_from_cfg(cfg),
        "backbone": lambda: _backbone(cfg),
        "parameters": lambda: OmegaConf.select(cfg, "model_config.total_params"),
        "skeleton": lambda: _skeleton(cfg),
        "summary": lambda: _summary(cfg, model_dir),
        "metrics": lambda: load_model_metrics(model_dir, allow_pickle=allow_pickle),
        "config": lambda: _json_safe(OmegaConf.to_container(cfg, resolve=False)),
    }
    for key, read in parts.items():
        try:
            entry[key] = read()
        except Exception as e:  # noqa: BLE001 - only shown on the page.
            logger.warning(f"Leaving '{key}' of the model '{name}' off its page: {e}")
    return entry


def _manifest(models: Sequence[SharedModel]) -> bytes:
    """Return the contents of ``manifest.json``."""
    # When the models were made, not when they were packed, so that packing them
    # again gives the same bytes.
    newest = time.gmtime(max(model.modified for model in models))
    manifest = {
        "manifest_version": 1,
        "created_by": {"tool": "sleap-nn", "version": sleap_nn.__version__},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", newest),
        "models": [model.entry for model in models],
    }

    def dump() -> bytes:
        return json.dumps(manifest, allow_nan=False, default=str).encode()

    data = dump()
    if len(data) > MAX_MANIFEST_BYTES:
        logger.warning("The training configs are too large to show on the model page.")
        manifest["models"] = [{**model.entry, "config": None} for model in models]
        data = dump()
    return data


# -- Archive -----------------------------------------------------------------------


def _write_json_scrubbed(src: Path, dest: Path) -> Optional[Path]:
    """Return a JSON file without local paths: ``src`` itself, or a copy at ``dest``.

    ``None`` if it cannot be read.
    """
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except ValueError:
        return None
    scrubbed = scrub_local_paths(data)
    if scrubbed == data:
        return src
    dest.write_bytes(json.dumps(scrubbed).encode())
    return dest


def _preview_files(source: Path, cfg: DictConfig) -> Dict[str, Path]:
    """Return the preview of a model folder: part -> file.

    Nothing if the model was trained with the preview turned off: what is there is
    then left over from an earlier run.
    """
    preview = {
        part: source / filename
        for part, filename in PREVIEW_FILES.items()
        if (source / filename).is_file()
    }
    on = OmegaConf.select(cfg, "trainer_config.save_preview", default=True)
    if preview and not on:
        logger.info(
            f"Leaving out the preview in {source}: this model was trained with "
            "trainer_config.save_preview off."
        )
        return {}
    return preview


def _prepare_model(name: str, source: Path, work: Path) -> SharedModel:
    """Collect one model's files, exporting it to safetensors if it is not yet."""
    bundle = source
    is_export = all(
        (source / f).is_file() for f in (SAFETENSORS_FILENAME, CONFIG_FILENAME)
    )
    if not is_export:
        bundle = work / "export" / name
        try:
            export_safetensors(source, bundle)
        except FileNotFoundError as e:
            raise ShareError(f"{source} is not a trained model: {e}") from e

    staged = work / "staged" / name
    staged.mkdir(parents=True)
    plain = OmegaConf.to_container(
        scrub_config_for_sharing(load_saved_config(bundle / CONFIG_FILENAME)),
        resolve=False,
    )
    cfg = OmegaConf.create(scrub_local_paths(plain))
    config_path = staged / CONFIG_FILENAME
    config_path.write_bytes(OmegaConf.to_yaml(cfg).encode())

    files: Dict[str, Path] = {CONFIG_FILENAME: config_path}
    # Not its subfolders: they hold run logs and the like, not the model.
    for path in sorted(bundle.iterdir()):
        suffix = path.suffix.lower()
        if (
            not path.is_file()
            or suffix not in SAFE_EXTENSIONS
            # Other YAML files are configs of the run, which may hold secrets.
            or suffix in (".yaml", ".yml")
            # Text that may hold local paths and the like.
            or (
                suffix in (".csv", ".md", ".txt") and path.name != TRAINING_LOG_FILENAME
            )
            or path.name in PREVIEW_FILES.values()
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._ -]*", path.name)
        ):
            continue
        shared: Optional[Path] = path
        if suffix == ".json":
            shared = _write_json_scrubbed(path, staged / path.name)
        if shared is None:
            logger.warning(f"Leaving out {path}: it is not valid JSON.")
        else:
            files[path.name] = shared

    return SharedModel(
        name=name,
        source=source,
        # Exporting a .ckpt has unpickled it already; a safetensors model may come
        # from someone else.
        entry=manifest_entry(name, source, cfg, allow_pickle=not is_export),
        files=files,
        preview=_preview_files(source, cfg),
        modified=resolve_weights_file(source).stat().st_mtime,
    )


def _write_zip(dest: Path, manifest: bytes, models: Sequence[SharedModel]) -> None:
    """Write the archive so that the same inputs give the same bytes."""

    def info(name: str, size: int) -> zipfile.ZipInfo:
        entry = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
        entry.compress_type = zipfile.ZIP_STORED
        entry.create_system = 3  # Unix, on every platform.
        entry.external_attr = 0o100644 << 16
        entry.file_size = size
        return entry

    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr(info(MANIFEST_FILENAME, len(manifest)), manifest)
        for model in models:
            for name, path in sorted(model.files.items()):
                entry = info(f"{model.name}/{name}", path.stat().st_size)
                with open(path, "rb") as src, zf.open(entry, "w") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)


def prepare_models(
    model_dirs: Sequence[Union[str, Path]], work: Path
) -> List[SharedModel]:
    """Collect what is uploaded of one or more models.

    Args:
        model_dirs: Trained model folders, or their safetensors exports.
        work: A folder for intermediate files.

    Returns:
        The models, in the order given.

    Raises:
        ShareError: If a folder is not a trained model, or there are too many.
    """
    if not 1 <= len(model_dirs) <= MAX_MODELS:
        raise ShareError(
            f"An upload holds 1 to {MAX_MODELS} models, not {len(model_dirs)}."
        )
    try:
        sources = [Path(resolve_model_dir(d)).resolve() for d in model_dirs]
    except (FileNotFoundError, ValueError) as e:
        raise ShareError(str(e)) from e
    return [
        _prepare_model(name, source, work)
        for name, source in zip(folder_names(sources), sources)
    ]


def build_archive(
    model_dirs: Sequence[Union[str, Path]], dest: Path, work: Path
) -> List[SharedModel]:
    """Write the archive of one or more models (see :func:`prepare_models`).

    Args:
        model_dirs: Trained model folders, or their safetensors exports.
        dest: The zip to write.
        work: A folder for intermediate files.
    """
    models = prepare_models(model_dirs, work)
    _write_zip(dest, _manifest(models), models)
    return models


# -- Upload ------------------------------------------------------------------------


def _load_client_package() -> Any:
    """Import ``sleap_share``, checking that it can upload models."""
    try:
        import sleap_share
    except ImportError as e:
        raise ShareError(_INSTALL_HINT) from e
    if not hasattr(sleap_share.SleapShareClient, "upload_model"):
        raise ShareError(_UPGRADE_HINT)
    return sleap_share


def _check_login(sleap_share: Any, client: Any) -> None:
    """Raise unless the server accepts the login, before any work is done."""
    if not client.is_authenticated:
        raise ShareError(_LOGIN_HINT)
    try:
        client.whoami()
    except sleap_share.AuthenticationError as e:
        raise ShareError(_LOGIN_HINT) from e
    except sleap_share.SleapShareError as e:
        raise ShareError(f"Could not check your SLEAP Share login: {e}") from e


def _show_upload(
    models: Sequence[SharedModel], preview: bool, echo: Callable[[str], Any]
) -> None:
    """Show the user every file of an upload, before it is one."""
    echo("Files to upload to SLEAP Share:")
    echo(f"  {MANIFEST_FILENAME} (what the model page shows)")
    for model in models:
        echo(f"  {model.name}: {', '.join(sorted(model.files))}")
    previews = [model for model in models if model.preview] if preview else []
    for model in previews:
        names = ", ".join(path.name for path in model.preview.values())
        echo(f"  {model.name}, preview: {names}")
    if previews:
        echo(
            "A preview is an image from the training data, with its labels and the "
            "model's predictions. To leave it out, use --no-preview."
        )
    echo("Anyone with the link can download all of this.")


def _upload(
    sleap_share: Any, client: Any, archive: Path, name: Optional[str], sha256: str
) -> Any:
    """Upload the archive, with a progress bar. Returns the ``ModelInfo``."""
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    columns = (BarColumn(), DownloadColumn(), TransferSpeedColumn())
    try:
        with Progress("Uploading", *columns, TimeRemainingColumn()) as progress:
            task = progress.add_task("Uploading", total=archive.stat().st_size)
            return client.upload_model(
                archive,
                name=name,
                sha256=sha256,
                progress_callback=lambda sent, total: progress.update(
                    task, completed=sent, total=total
                ),
            )
    except sleap_share.ModelNameTakenError as e:
        raise ShareError(
            f"You already have an upload named '{name}'. Choose another --name."
        ) from e
    except sleap_share.InvalidModelNameError as e:
        raise ShareError(f"The name '{name}' was refused: {e}") from e
    except sleap_share.AuthenticationError as e:
        raise ShareError(_LOGIN_HINT) from e
    except sleap_share.SleapShareError as e:
        raise ShareError(f"The upload failed: {e}") from e


def _upload_previews(
    client: Any, shortcode: str, models: Sequence[SharedModel], echo: Callable
) -> None:
    """Upload the previews of the models that have one. Failing is only a warning."""
    for model in models:
        if not model.preview:
            continue
        try:
            client.upload_model_preview(shortcode, model.name, **model.preview)
        except Exception as e:  # noqa: BLE001 - the model itself is up.
            echo(f"Warning: could not upload the preview of {model.name}: {e}")
        else:
            names = ", ".join(path.name for path in model.preview.values())
            echo(f"Uploaded the preview of {model.name} ({names})")


def _work_folder() -> tempfile.TemporaryDirectory:
    """Return a temporary folder to make an upload in."""
    return tempfile.TemporaryDirectory(
        prefix="sleap-nn-share-", ignore_cleanup_errors=True
    )


def _model_link(info: Any) -> str:
    """Return the shortest link ``-m`` loads the upload from.

    The link to its page, where that stands for the archive (SLEAP Share's
    own hosts, see ``normalize_model_source``); else the archive's URL.
    """
    if normalize_model_source(info.share_url) != info.share_url:
        return info.share_url
    return info.archive_url


def share_models(
    model_dirs: Sequence[Union[str, Path]],
    *,
    name: Optional[str] = None,
    preview: bool = False,
    dry_run: bool = False,
    confirm: Optional[Callable[[], bool]] = None,
    echo: Callable[[str], Any] = print,
) -> Any:
    """Upload one or more trained models to SLEAP Share as one upload.

    The files are listed with ``echo`` before any of them is uploaded.

    Args:
        model_dirs: Trained model folders, or their safetensors exports.
        name: A name for the upload, shown as ``<github login>/<name>``.
        preview: Also upload the preview each model folder may have: an image from
            the training data. Default: no, as nothing is asked here (the command
            does ask, and includes it unless given ``--no-preview``). Never that of
            a model trained with ``trainer_config.save_preview`` off.
        dry_run: List the files and stop. Needs no login.
        confirm: Called once the files are listed. Nothing is uploaded if it returns
            ``False``. Default: upload without asking.
        echo: Called with each line to show the user.

    Returns:
        The ``sleap_share.ModelInfo`` of the upload, ``None`` without one.

    Raises:
        ShareError: If the models could not be uploaded.
    """
    if name is not None:
        check_upload_name(name)
    if dry_run:
        with _work_folder() as tmp:
            _show_upload(prepare_models(model_dirs, Path(tmp)), preview, echo)
        echo("Dry run: nothing was uploaded.")
        return None

    sleap_share = _load_client_package()
    with _work_folder() as tmp, sleap_share.SleapShareClient() as client:
        _check_login(sleap_share, client)
        models = prepare_models(model_dirs, Path(tmp))
        _show_upload(models, preview, echo)
        if confirm is not None and not confirm():
            echo("Nothing was uploaded.")
            return None

        archive = Path(tmp) / "models.zip"
        _write_zip(archive, _manifest(models), models)
        with open(archive, "rb") as f:
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()

        info = _upload(sleap_share, client, archive, name, sha256)
        try:
            if info.warning:
                echo(f"Warning: {info.warning}")
            if preview:
                _upload_previews(client, info.shortcode, models, echo)
        finally:  # Show where it is even if interrupted: it is up.
            echo("")
            echo(f"{info.display_name}: {info.share_url}")
            echo("Anyone with this link can download the models. To run them:")
            echo(f"sleap-nn predict -i video.mp4 -m {_model_link(info)}")
            echo(
                f"To pin these exact files, append #sha256={sha256} to the model link."
            )
            if name is None:
                echo("Give the upload a --name to get a readable link.")
    return info
