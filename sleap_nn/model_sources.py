"""Resolve remote model sources (URLs) to local model directories.

``sleap-nn predict -m`` takes model *directories*. This module lets the same
option take a URL: the models behind it are fetched once into a local cache and
the URL is replaced by the model directories found there, so one URL can stand
for a whole model set (e.g. a centroid + centered-instance pair).

Supported sources:

- An archive URL (``.zip``, ``.tar``, ``.tar.gz``; detected by content, so a
  link without a file extension works). Every directory
  in it that holds a ``training_config.yaml`` (or an ``export_metadata.json``)
  is a model. ``#models=<name>,<name>`` on the URL picks some of them.
- A model directory served over HTTP or cloud storage: a URL ending in ``/``,
  or pointing at its ``model.safetensors`` / ``training_config.yaml``. The
  standard files are fetched from next to it.
- ``hf://<org>/<repo>[/<subdir>][@<revision>]`` on the Hugging Face Hub
  (requires ``huggingface_hub``).
- A SLEAP Share page link (``https://slp.sh/<owner>/<name>`` or
  ``https://slp.sh/<code>``, the scheme optional): the archive behind it.

Remote models are untrusted input. Only pickle-free files are fetched by
default (``model.safetensors``, configs, metrics, ONNX graphs): a ``.ckpt``
checkpoint is a pickle, and loading one runs whatever code it contains. Share
models with ``sleap-nn export <model dir> --format safetensors``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import lzma
import os
import re
import shutil
import tarfile
import time
import uuid
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote, urlparse, urlunparse

from loguru import logger

from sleap_nn.checkpoints import (
    CKPT_FILENAME,
    SAFETENSORS_FILENAME,
    has_weights_file,
    resolve_weights_file,
)
from sleap_nn.config.utils import BACKBONE_CONFIG_FILENAME, load_saved_config

#: URL schemes fetched through ``sleap_io.download``.
REMOTE_SCHEMES = frozenset({"http", "https", "s3", "gs", "gcs", "az", "abfs"})

#: Scheme of a Hugging Face Hub source.
HF_SCHEME = "hf"

#: Hosts of SLEAP Share, whose page links stand for the archive behind them.
SHARE_HOSTS = frozenset({"slp.sh", "staging.slp.sh"})

#: The path of a SLEAP Share page: ``/<code>`` or ``/<owner>/<name>`` (and not
#: ``/<code>/models.zip``, the archive itself).
_SHARE_PAGE_PATH = re.compile(
    r"/(?:[A-Za-z0-9]{6}"
    r"|[A-Za-z0-9-]{1,39}/(?!models\.zip$)[a-z0-9][a-z0-9._-]{0,63})"
)

#: Environment variable overriding the model cache directory.
CACHE_ENV_VAR = "SLEAP_NN_MODEL_CACHE"

#: Environment variable overriding the per-user SLEAP folder (shared by the
#: SLEAP tools; see ``sleap_io.home``).
SLEAP_HOME_ENV_VAR = "SLEAP_HOME"

#: Per-user SLEAP folder in the home directory.
SLEAP_HOME_DIRNAME = ".sleap"

#: Folder of the per-user SLEAP folder that holds the model cache.
MODELS_DIRNAME = "models"

#: File types fetched from a remote source. None of them can run code on load.
SAFE_EXTENSIONS = frozenset(
    {".safetensors", ".yaml", ".yml", ".json", ".csv", ".onnx", ".md", ".txt"}
)

#: Pickled checkpoints, fetched only with ``allow_pickle=True``.
PICKLE_EXTENSIONS = frozenset({".ckpt"})

#: Files that mark a directory as a model.
MODEL_MARKERS = ("training_config.yaml", "export_metadata.json")

#: Default cap on the total extracted size of one source (bytes).
DEFAULT_MAX_BYTES = 32 * 1024**3

#: Name of the record written into a finished cache entry.
_SOURCE_RECORD = "source.json"

#: Subdirectory of a cache entry holding the fetched files.
_CONTENT_DIR = "content"

#: What an archive that cannot be read raises.
_DAMAGED_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    tarfile.TarError,
    gzip.BadGzipFile,
    lzma.LZMAError,
    zlib.error,
    EOFError,
)

#: The end of an error message about a source that is something else.
_SOURCES_HINT = (
    "Pass an archive of one or more model directories, a URL ending in '/' (or "
    f"pointing at '{SAFETENSORS_FILENAME}' / 'training_config.yaml') for a model "
    "directory served as plain files, or an 'hf://<org>/<repo>' source."
)


class RemoteModelError(ValueError):
    """A remote model source could not be turned into local model directories."""


def normalize_model_source(source: str) -> str:
    """Return the archive URL of a SLEAP Share page link, else ``source``.

    ``https://slp.sh/<owner>/<name>`` and ``https://slp.sh/<code>`` (with or
    without a trailing ``/``, on any of :data:`SHARE_HOSTS`) become that link +
    ``/models.zip``, keeping the ``#`` options. Without a scheme, ``slp.sh/...``
    is taken as ``https://slp.sh/...`` unless a local path of that name exists.
    """
    url, sep, fragment = source.partition("#")
    host = url.split("/", 1)[0].lower()
    if host in SHARE_HOSTS and not os.path.exists(source):
        url = f"https://{url}"
    parts = urlparse(url)
    path = parts.path.rstrip("/")
    if (
        parts.scheme.lower() in ("http", "https")
        and parts.hostname in SHARE_HOSTS
        and not parts.query
        and _SHARE_PAGE_PATH.fullmatch(path)
    ):
        url = urlunparse(parts._replace(path=f"{path}/models.zip"))
    return url + sep + fragment


def is_remote_model_source(path: Union[str, os.PathLike]) -> bool:
    """Return ``True`` if ``path`` is a URL this module resolves.

    Single-letter schemes (a Windows ``C:`` drive) are not URLs, so absolute
    Windows paths stay local.
    """
    scheme = urlparse(normalize_model_source(os.fspath(path))).scheme.lower()
    return scheme in REMOTE_SCHEMES or scheme == HF_SCHEME


def model_cache_dir(cache_dir: Optional[Union[str, os.PathLike]] = None) -> Path:
    """Return the directory remote models are cached in.

    ``cache_dir`` if given, else ``$SLEAP_NN_MODEL_CACHE``, else ``models``
    in the per-user SLEAP folder: ``$SLEAP_HOME`` if set, else ``~/.sleap``.

    This is the ``models`` folder of the shared SLEAP home layout, which
    ``sleap_io.home`` defines. Blank variables are ignored and ``~`` is
    expanded, as there.
    """
    if cache_dir is not None:
        return Path(cache_dir)
    override = os.environ.get(CACHE_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    root = os.environ.get(SLEAP_HOME_ENV_VAR, "").strip()
    if root:
        return Path(root).expanduser() / MODELS_DIRNAME
    return Path.home() / SLEAP_HOME_DIRNAME / MODELS_DIRNAME


def redact_url(url: str) -> str:
    """Return ``url`` without credentials, query string or fragment.

    Signed URLs carry their secret in the query string, so this is the form
    that is logged and written to the cache record.
    """
    parts = urlparse(url)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunparse((parts.scheme, netloc, parts.path, "", "", ""))


def _split_fragment(source: str) -> Tuple[str, Optional[str], Optional[List[str]]]:
    """Split the options in the ``#`` fragment off ``source``.

    The fragment holds ``&``-separated options: ``sha256=<hex>`` pins an
    archive's checksum, ``models=<name>,<name>`` picks models out of a source
    that holds several (in that order).

    Returns:
        ``(url without fragment, lowercase hex digest or None, model names or
        None)``.
    """
    url, _, fragment = source.partition("#")
    pin: Optional[str] = None
    select: Optional[List[str]] = None
    for item in fragment.split("&") if fragment else []:
        key, _, value = item.partition("=")
        key = key.lower()
        names = [unquote(v).strip("/") for v in value.split(",") if v]
        is_hex = len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)
        if key == "sha256" and is_hex:
            pin = value.lower()
        elif key == "sha256":
            n = len(value)
            problem = f"has {n} characters" if n != 64 else "is not hexadecimal"
            raise RemoteModelError(
                f"The sha256 in '{redact_url(url)}#{fragment}' {problem}; it must "
                "be 64 hexadecimal characters. Copy it again, or "
                "leave '#sha256=...' off to load the model without pinning its "
                "checksum."
            )
        elif key == "models" and names:
            select = names
        else:
            raise RemoteModelError(
                f"Unsupported URL fragment '#{fragment}' in model source "
                f"'{redact_url(url)}'. Supported options, joined by '&': "
                "'sha256=<64 hex characters>' (pins the archive's checksum) and "
                "'models=<name>,<name>' (picks models out of the source)."
            )
    return url, pin, select


def _select_models(
    model_dirs: Sequence[Path],
    content: Path,
    select: Optional[Sequence[str]],
    source: str,
) -> List[Path]:
    """Return the models named in ``select``, in that order (all when ``None``).

    A name is a model directory's name, or its path inside the source.
    """
    if select is None:
        return list(model_dirs)
    paths = {d: d.relative_to(content).as_posix() for d in model_dirs}
    chosen: List[Path] = []
    for name in select:
        matches = [d for d in model_dirs if name in (d.name, paths[d])]
        if len(matches) != 1:
            problem = "is ambiguous" if matches else "does not exist"
            raise RemoteModelError(
                f"The model '{name}' {problem} in '{source}'. It holds: "
                f"{', '.join(sorted(paths.values()))}."
            )
        chosen.append(matches[0])
    return chosen


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of the file at ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _allowed_extensions(allow_pickle: bool) -> frozenset:
    """Return the file extensions fetched for the given pickle policy."""
    return SAFE_EXTENSIONS | PICKLE_EXTENSIONS if allow_pickle else SAFE_EXTENSIONS


def _member_target(name: str, source: str) -> Optional[PurePosixPath]:
    """Return the relative path an archive member is extracted to.

    ``None`` for OS metadata (``__MACOSX``, dotfiles), which is never
    extracted. Raises for a member that would land outside the extraction
    directory.
    """
    path = PurePosixPath(name.replace("\\", "/"))
    parts = [p for p in path.parts if p not in ("", ".")]
    if not parts:
        return None
    if path.is_absolute() or ".." in parts or ":" in parts[0]:
        raise RemoteModelError(
            f"Refusing to extract '{name}' from '{source}': the path points "
            "outside the archive."
        )
    if "__MACOSX" in parts or parts[-1].startswith("."):
        return None
    return PurePosixPath(*parts)


def _copy_capped(src, dst_path: Path, budget: int, source: str) -> int:
    """Copy file object ``src`` to ``dst_path``, at most ``budget`` bytes.

    Returns the number of bytes written. Raises when the member is larger than
    the remaining budget (an archive that expands past the size cap).
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(dst_path, "wb") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > budget:
                raise RemoteModelError(
                    f"'{source}' expands past the size limit for one model "
                    "source; refusing to extract it."
                )
            dst.write(chunk)
    return written


def _extract_archive(
    archive: Path,
    dest: Path,
    *,
    allowed: frozenset,
    max_bytes: int,
    source: str,
) -> List[str]:
    """Extract the allowed regular files of a zip or tar archive into ``dest``.

    Only regular files with an extension in ``allowed`` are written; links,
    devices and everything else are skipped. Member paths are checked so that
    nothing lands outside ``dest``.

    Returns:
        The names of the skipped file members (for error messages).

    Raises:
        RemoteModelError: If ``archive`` is neither a zip nor a tar archive,
            holds an unsafe path, or expands past ``max_bytes``.
    """
    skipped: List[str] = []
    budget = max_bytes

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                is_link = ((info.external_attr >> 16) & 0o170000) == 0o120000
                if info.is_dir():
                    continue
                target = _member_target(info.filename, source)
                if target is None:
                    continue
                if is_link or target.suffix.lower() not in allowed:
                    skipped.append(target.as_posix())
                    continue
                with zf.open(info) as src:
                    budget -= _copy_capped(src, dest / target, budget, source)
        return skipped

    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, mode="r:*") as tf:
            for member in tf:
                if member.isdir():
                    continue
                target = _member_target(member.name, source)
                if target is None:
                    continue
                if not member.isreg() or target.suffix.lower() not in allowed:
                    skipped.append(target.as_posix())
                    continue
                src = tf.extractfile(member)
                if src is None:
                    skipped.append(target.as_posix())
                    continue
                with src:
                    budget -= _copy_capped(src, dest / target, budget, source)
        return skipped

    raise RemoteModelError(f"'{source}' is not a zip or tar archive. {_SOURCES_HINT}")


def _download(url: str, dest: Path, headers: Optional[Dict[str, str]], progress: bool):
    """Download ``url`` to the exact path ``dest`` with ``sleap_io.download``."""
    import sleap_io as sio

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        return sio.download(
            url, dest, headers=headers, overwrite=True, progress=progress, retries=3
        )
    except ImportError as e:  # A cloud scheme: the message says what to install.
        raise RemoteModelError(f"Could not download '{redact_url(url)}': {e}") from e


def _check_config_file(path: Path, source: str) -> None:
    """Raise unless ``path`` is a training config, and not e.g. a web page."""
    try:
        valid = bool(load_saved_config(path))
        problem = "it is empty"
    except Exception as e:  # noqa: BLE001 - whatever is wrong with it.
        valid, problem = False, " ".join(str(e).split())[:200]
    if not valid:
        raise RemoteModelError(
            f"The {path.name} from '{source}' is not a training config: {problem}. "
            "The server may have sent a web page instead of the file (as a GitHub "
            f"'blob' link does; use the 'raw' link). {_SOURCES_HINT}"
        )


def _check_safetensors_file(path: Path, source: str) -> None:
    """Raise unless ``path`` starts like a safetensors file (header only)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        # 8 bytes: the length of the JSON header that follows.
        header = int.from_bytes(f.read(8), "little")
        valid = 2 <= header <= size - 8 and f.read(1) == b"{"
    if not valid:
        raise RemoteModelError(
            f"The {path.name} from '{source}' is not a safetensors file. The server "
            "may have sent a web page instead of the file (as a GitHub 'blob' link "
            "does; use the 'raw' link), or it is a Git LFS pointer or incomplete. "
            f"{_SOURCES_HINT}"
        )


def _sibling_url(url: str, filename: str) -> str:
    """Return ``url`` with the last path segment replaced by ``filename``."""
    parts = urlparse(url)
    base = parts.path.rsplit("/", 1)[0]
    return urlunparse(parts._replace(path=f"{base}/{filename}"))


def _is_directory_url(url: str) -> bool:
    """Return ``True`` if ``url`` names a model directory served as plain files."""
    path = urlparse(url).path
    name = path.rsplit("/", 1)[-1].lower()
    return path.endswith("/") or name in (
        SAFETENSORS_FILENAME,
        CKPT_FILENAME,
        "training_config.yaml",
    )


def _fetch_directory(
    url: str,
    content: Path,
    *,
    allow_pickle: bool,
    headers: Optional[Dict[str, str]],
    progress: bool,
) -> None:
    """Fetch the standard files of one model directory served as plain files.

    ``training_config.yaml`` is required. The weights are ``model.safetensors``;
    when that is absent, ``best.ckpt`` is tried only with ``allow_pickle``.
    ``backbone_config.json`` is fetched when present. Missing weights are
    reported by the caller.
    """
    import sleap_io as sio

    source = redact_url(url)
    try:
        _download(
            _sibling_url(url, "training_config.yaml"),
            content / "training_config.yaml",
            headers,
            False,
        )
    except sio.RemoteIOError as e:
        raise RemoteModelError(
            f"No training_config.yaml next to '{source}': {e}"
        ) from e
    # Before the (large) weights are fetched from what may not be a model.
    _check_config_file(content / "training_config.yaml", source)

    candidates = [SAFETENSORS_FILENAME] + ([CKPT_FILENAME] if allow_pickle else [])
    for name in candidates:
        try:
            _download(_sibling_url(url, name), content / name, headers, progress)
            break
        except sio.RemoteIOError:
            continue

    backbone_config = content / BACKBONE_CONFIG_FILENAME
    try:
        _download(
            _sibling_url(url, BACKBONE_CONFIG_FILENAME), backbone_config, headers, False
        )
        json.loads(backbone_config.read_bytes())
    except sio.RemoteIOError:
        pass
    except ValueError:  # A web page saying that there is no such file.
        backbone_config.unlink()


def _fetch_hf(source: str, content: Path, *, allow_pickle: bool) -> None:
    """Fetch an ``hf://<org>/<repo>[/<subdir>][@<revision>]`` source."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RemoteModelError(
            "Loading models from 'hf://' needs the 'huggingface_hub' package "
            "(e.g. `uvx --with huggingface_hub sleap-nn predict ...`)."
        ) from e

    spec = source[len(HF_SCHEME) + 3 :]
    spec, _, revision = spec.partition("@")
    parts = [p for p in spec.split("/") if p]
    if len(parts) < 2:
        raise RemoteModelError(
            f"'{source}' is not a Hugging Face source. Expected "
            "'hf://<org>/<repo>[/<subdir>][@<revision>]'."
        )
    repo_id = "/".join(parts[:2])
    prefix = "/".join(parts[2:])
    exts = sorted(_allowed_extensions(allow_pickle))
    patterns = [f"{prefix}/*{ext}" if prefix else f"*{ext}" for ext in exts]
    try:
        snapshot_download(
            repo_id=repo_id,
            revision=revision or None,
            allow_patterns=patterns,
            local_dir=content,
        )
    except Exception as e:  # noqa: BLE001 - the Hub client's many errors.
        raise RemoteModelError(
            f"Could not fetch '{source}' from the Hugging Face Hub: {e}\n"
            "Check the repository name and revision, that you are online, and, if "
            "the repository is private or gated, that your account has access to it "
            "and you are logged in (`hf auth login`)."
        ) from e
    # The Hub client keeps its own bookkeeping next to the files.
    shutil.rmtree(content / ".cache", ignore_errors=True)


def _find_model_dirs(content: Path) -> List[Path]:
    """Return the model directories under ``content``, outermost first.

    A model directory holds one of :data:`MODEL_MARKERS`. A model directory
    nested inside another one (e.g. ``<model>/exported``) is part of it and is
    not returned separately.
    """
    found = sorted(
        {p.parent for marker in MODEL_MARKERS for p in content.rglob(marker)},
        key=lambda p: (len(p.parts), p.as_posix()),
    )
    kept: List[Path] = []
    for d in found:
        if not any(parent in d.parents for parent in kept):
            kept.append(d)
    return sorted(kept, key=lambda p: p.as_posix())


def _check_model_dir(
    model_dir: Path, *, allow_pickle: bool, skipped: Sequence[str], source: str
) -> None:
    """Raise unless the loader can open ``model_dir`` under the pickle policy.

    What counts is the file the loader opens: the one ``resolve_weights_file``
    picks or, without weights, the graph of a directory that is itself an export
    (as ``cli._is_export_dir``). A graph anywhere else in it, such as
    ``<model>/exported/model.onnx``, does not keep the loader from ``best.ckpt``.
    """
    config = model_dir / "training_config.yaml"
    if config.is_file():
        _check_config_file(config, source)
    if has_weights_file(model_dir):
        weights = resolve_weights_file(model_dir)
        if weights.name == SAFETENSORS_FILENAME:
            _check_safetensors_file(weights, source)
            return
        if allow_pickle:
            return
    elif (model_dir / "export_metadata.json").is_file() and (
        model_dir / "model.onnx"
    ).is_file():
        return

    name = model_dir.name
    has_ckpt = any(model_dir.glob("*.ckpt"))
    if allow_pickle:
        raise RemoteModelError(
            f"The model '{name}' from '{source}' has no {SAFETENSORS_FILENAME}, "
            f"{CKPT_FILENAME} or ONNX export to load."
        )
    if has_ckpt or any(s.lower().endswith(".ckpt") for s in skipped):
        raise RemoteModelError(
            f"The model '{name}' from '{source}' only has a .ckpt checkpoint. A "
            ".ckpt is a pickle: loading it runs whatever code it contains, so it "
            "is not loaded from a remote source by default. Ask for a "
            f"pickle-free copy (`sleap-nn export <model dir> --format "
            f"safetensors`), or pass --allow_remote_pickle if you trust the source."
        )
    raise RemoteModelError(
        f"The model '{name}' from '{source}' has no {SAFETENSORS_FILENAME} "
        "(or ONNX graph) to load. If it only has a .ckpt checkpoint, ask for a "
        "pickle-free copy (`sleap-nn export <model dir> --format safetensors`), "
        "or pass --allow_remote_pickle if you trust the source."
    )


def _read_record(record_path: Path, source: str) -> Dict[str, Any]:
    """Return the record of a cache entry."""
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        raise RemoteModelError(
            f"The record of the cached copy of '{source}' is damaged ({record_path}: "
            f"{e}). Pass --refresh_models to fetch it again."
        ) from e
    return record


def _remove_entry(entry: Path, source: str) -> None:
    """Remove a cache entry, or raise and leave it whole if it is in use."""
    trash = entry.with_name(f"{entry.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        # Windows refuses this while a file in it is open, before anything is lost.
        entry.rename(trash)
    except OSError as e:
        raise RemoteModelError(
            f"Could not remove the cached copy of '{source}' ({entry}): {e}. Another "
            "process may be using it: close other sleap-nn runs and try again."
        ) from e
    shutil.rmtree(trash, ignore_errors=True)


def _file_hashes(content: Path) -> Dict[str, str]:
    """Return the SHA-256 of every file under ``content``: relative path -> hex."""
    return {
        path.relative_to(content).as_posix(): _sha256_file(path)
        for path in sorted(content.rglob("*"))
        if path.is_file()
    }


def _check_cached_files(
    model_dir: Path, content: Path, hashes: Dict[str, str], source: str
) -> None:
    """Raise if a model's files are not the ones its pinned archive held.

    ``hashes`` is the record made when the archive was extracted. A file that was
    added counts too, if the loader could pick it up.
    """
    prefix = model_dir.relative_to(content)
    loadable = SAFE_EXTENSIONS | PICKLE_EXTENSIONS | {".trt", ".h5"}
    expected = {
        p: h
        for p, h in hashes.items()
        if PurePosixPath(p).is_relative_to(prefix.as_posix())
    }
    found = {
        p.relative_to(content).as_posix()
        for p in model_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in loadable
    }
    changed = found - set(expected)
    for name, digest in expected.items():
        path = content / name
        if not path.is_file() or _sha256_file(path) != digest:
            changed.add(name)
    if changed:
        raise RemoteModelError(
            f"The cached copy of '{source}' was changed after it was downloaded "
            f"({', '.join(sorted(changed))}), so it does not match the sha256 pin. "
            "Pass --refresh_models to fetch it again."
        )


def resolve_model_source(
    source: Union[str, os.PathLike],
    *,
    cache_dir: Optional[Union[str, os.PathLike]] = None,
    allow_pickle: bool = False,
    refresh: bool = False,
    headers: Optional[Dict[str, str]] = None,
    progress: bool = True,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> List[str]:
    """Resolve one model source to local model directories.

    A local path is returned unchanged. A remote source is fetched into the
    cache on first use and reused afterwards.

    Args:
        source: A local model path, or a remote source (see the module
            docstring). The URL may end in ``#`` options joined by ``&``:
            ``sha256=<hex>`` pins an archive's checksum, and
            ``models=<name>,<name>`` picks models out of a source that holds
            several, in that order.
        cache_dir: Cache directory. Default: :func:`model_cache_dir`.
        allow_pickle: Also fetch and accept ``.ckpt`` checkpoints. Loading one
            runs arbitrary code; only for sources you trust. Default: ``False``.
        refresh: Fetch again even when the source is cached. Default: ``False``.
        headers: HTTP headers for ``http(s)`` downloads, e.g. an
            ``Authorization`` header.
        progress: Show a download progress bar. Default: ``True``.
        max_bytes: Cap on the total extracted size of an archive.

    Returns:
        The model directories: every model of the source sorted by path, or
        the ones picked with ``#models=`` in the order given.

    Raises:
        RemoteModelError: If the source cannot be fetched, is not a supported
            layout, fails its checksum, or holds no loadable model.
    """
    text = os.fspath(source)
    if not is_remote_model_source(text):
        return [text]
    text = normalize_model_source(text)

    url, pin, select = _split_fragment(text)
    is_hf = urlparse(url).scheme.lower() == HF_SCHEME
    shown = url if is_hf else redact_url(url)
    is_dir_url = not is_hf and _is_directory_url(url)
    if pin is not None and (is_hf or is_dir_url):
        raise RemoteModelError(
            f"A '#sha256=' pin applies to an archive URL, not to '{shown}'."
        )
    if select is not None and is_dir_url:
        raise RemoteModelError(
            f"'#models=' picks models out of an archive or repository; '{shown}' "
            "is a single model directory."
        )

    root = model_cache_dir(cache_dir)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    entry = root / key
    record_path = entry / _SOURCE_RECORD

    if refresh and entry.exists():
        _remove_entry(entry, shown)
    elif record_path.is_file():
        cached = _read_record(record_path, shown)
        left_out = [s for s in cached.get("skipped", []) if s.lower().endswith(".ckpt")]
        if allow_pickle and left_out and not cached.get("allow_pickle"):
            # Fetched without checkpoints, it has none to offer: fetch again.
            _remove_entry(entry, shown)
        elif (
            pin is not None
            and cached.get("sha256") == pin
            and not isinstance(cached.get("files"), dict)
        ):
            # From a version that did not record what a pin is checked against.
            _remove_entry(entry, shown)

    skipped: List[str] = []
    hashes: Optional[Dict[str, str]] = None
    if record_path.is_file():
        record = _read_record(record_path, shown)
        hashes = record.get("files")
        skipped = list(record.get("skipped", []))
        if pin is not None and record.get("sha256") != pin:
            raise RemoteModelError(
                f"The cached copy of '{shown}' does not match the sha256 pin. "
                "Pass --refresh_models to fetch it again."
            )
        logger.info(f"Using cached model(s) for {shown}: {entry}")
    else:
        logger.info(f"Fetching model(s) from {shown}")
        staging = root / f"{key}.tmp-{uuid.uuid4().hex[:8]}"
        content = staging / _CONTENT_DIR
        digest: Optional[str] = None
        try:
            content.mkdir(parents=True)
            if is_hf:
                _fetch_hf(url, content, allow_pickle=allow_pickle)
            elif is_dir_url:
                _fetch_directory(
                    url,
                    content,
                    allow_pickle=allow_pickle,
                    headers=headers,
                    progress=progress,
                )
            else:
                archive = staging / "download" / "archive"
                try:
                    _download(url, archive, headers, progress)
                except OSError as e:
                    raise RemoteModelError(f"Could not download '{shown}': {e}") from e
                digest = _sha256_file(archive)
                if pin is not None and digest != pin:
                    raise RemoteModelError(
                        f"Checksum mismatch for '{shown}': expected sha256 {pin}, "
                        f"got {digest}. The file changed or the download is corrupt."
                    )
                try:
                    skipped = _extract_archive(
                        archive,
                        content,
                        allowed=_allowed_extensions(allow_pickle),
                        max_bytes=max_bytes,
                        source=shown,
                    )
                except _DAMAGED_ARCHIVE_ERRORS as e:
                    raise RemoteModelError(
                        f"The archive '{shown}' is damaged or incomplete: {e}. Try "
                        "again; if that does not help, it has to be made again."
                    ) from e
                except RuntimeError as e:  # Encrypted, or an unknown compression.
                    raise RemoteModelError(
                        f"Could not extract '{shown}': {e}. Archives with a password "
                        "or an unusual compression are not supported: use a plain "
                        ".zip or .tar.gz."
                    ) from e
                shutil.rmtree(archive.parent, ignore_errors=True)

            model_dirs = _find_model_dirs(content)
            if not model_dirs:
                raise RemoteModelError(
                    f"No model found in '{shown}': no directory with a "
                    "training_config.yaml (or export_metadata.json)."
                )
            for d in _select_models(model_dirs, content, select, shown):
                _check_model_dir(
                    d, allow_pickle=allow_pickle, skipped=skipped, source=shown
                )

            record = {
                "source": shown,
                "sha256": digest,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "allow_pickle": bool(allow_pickle),
                "models": [d.relative_to(content).as_posix() for d in model_dirs],
                "skipped": skipped,
                "files": _file_hashes(content) if digest else {},
            }
            (staging / _SOURCE_RECORD).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            try:
                staging.rename(entry)
            except OSError:
                # Another process finished the same source first: use its copy.
                if not record_path.is_file():
                    raise
        except OSError as e:
            raise RemoteModelError(
                f"Could not store the model(s) from '{shown}' in the cache ({root}): "
                f"{e}. Check that the folder is writable and the disk is not full; "
                f"${CACHE_ENV_VAR} moves it."
            ) from e
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    content = entry / _CONTENT_DIR
    model_dirs = _find_model_dirs(content)
    if not model_dirs:
        raise RemoteModelError(
            f"The cache entry for '{shown}' ({entry}) holds no model. Pass "
            "--refresh_models to fetch it again."
        )
    chosen = _select_models(model_dirs, content, select, shown)
    # Re-checked on every use: an entry fetched with allow_pickle=True must not
    # hand a pickle to a later run that did not ask for one.
    for d in chosen:
        if pin is not None and hashes is not None:
            _check_cached_files(d, content, hashes, shown)
        _check_model_dir(d, allow_pickle=allow_pickle, skipped=skipped, source=shown)
    if select is None and len(model_dirs) > 1:
        names = ", ".join(d.name for d in model_dirs)
        logger.info(
            f"{shown} holds {len(model_dirs)} models, all used: {names}. Append "
            "'#models=<name>,<name>' to the URL to pick some of them."
        )
    return [d.as_posix() for d in chosen]


def resolve_model_paths(
    model_paths: Sequence[Union[str, os.PathLike]],
    *,
    cache_dir: Optional[Union[str, os.PathLike]] = None,
    allow_pickle: bool = False,
    refresh: bool = False,
    headers: Optional[Dict[str, str]] = None,
    progress: bool = True,
) -> List[str]:
    """Resolve a list of model paths, expanding remote sources in place.

    Local paths pass through unchanged and keep their position; each remote
    source is replaced by the model directories it holds (see
    :func:`resolve_model_source`).
    """
    resolved: List[str] = []
    for path in model_paths:
        resolved.extend(
            resolve_model_source(
                path,
                cache_dir=cache_dir,
                allow_pickle=allow_pickle,
                refresh=refresh,
                headers=headers,
                progress=progress,
            )
        )
    return resolved
