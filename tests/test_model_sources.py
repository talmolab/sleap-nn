"""Tests for remote model source resolution (``sleap_nn.model_sources``)."""

import functools
import hashlib
import http.server
import io
import json
import shutil
import sys
import tarfile
import threading
import types
import zipfile
from pathlib import Path

from click.testing import CliRunner
import pytest
import sleap_io as sio

from sleap_nn.checkpoints import export_safetensors
from sleap_nn.cli import cli
from sleap_nn.model_sources import (
    RemoteModelError,
    is_remote_model_source,
    model_cache_dir,
    redact_url,
    resolve_model_paths,
    resolve_model_source,
)


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Static file handler that records the requested paths."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.requests.append(self.path)
        super().do_GET()


@pytest.fixture
def served(tmp_path):
    """Serve ``tmp_path / "www"`` over HTTP; yields ``(root dir, base URL, requests)``."""
    root = tmp_path / "www"
    root.mkdir()
    handler = functools.partial(_Handler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}", server.requests
    server.shutdown()
    server.server_close()


@pytest.fixture
def bundles(
    tmp_path, minimal_instance_centroid_ckpt, minimal_instance_centered_instance_ckpt
):
    """Pickle-free exports of a centroid + centered-instance pair."""
    out = tmp_path / "bundles"
    export_safetensors(minimal_instance_centroid_ckpt, out / "centroid")
    export_safetensors(
        minimal_instance_centered_instance_ckpt, out / "centered_instance"
    )
    return out


def _zip_dir(src: Path, dest: Path, prefix: str = "") -> Path:
    """Zip the files under ``src`` into ``dest`` (member names under ``prefix``)."""
    with zipfile.ZipFile(dest, "w") as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                zf.write(f, f"{prefix}{f.relative_to(src).as_posix()}")
    return dest


def test_is_remote_model_source():
    assert is_remote_model_source("https://example.com/models.zip")
    assert is_remote_model_source("s3://bucket/models.zip")
    assert is_remote_model_source("hf://org/repo")
    assert not is_remote_model_source("models/centroid")
    assert not is_remote_model_source(r"C:\models\centroid")
    assert not is_remote_model_source(Path("models") / "centroid")


def test_redact_url_drops_secrets():
    url = "https://user:pw@host.example/a/models.zip?X-Amz-Signature=abc#sha256=00"
    assert redact_url(url) == "https://host.example/a/models.zip"


def test_model_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", str(tmp_path / "env"))
    monkeypatch.setenv("SLEAP_HOME", str(tmp_path / "home"))
    assert model_cache_dir() == tmp_path / "env"
    assert model_cache_dir(tmp_path / "arg") == tmp_path / "arg"

    # Without the cache variable, the cache is `models` in the SLEAP folder.
    monkeypatch.delenv("SLEAP_NN_MODEL_CACHE")
    assert model_cache_dir() == tmp_path / "home" / "models"
    monkeypatch.setenv("SLEAP_HOME", "~/elsewhere")
    assert model_cache_dir() == Path.home() / "elsewhere" / "models"

    # Blank variables are ignored.
    monkeypatch.setenv("SLEAP_HOME", "  ")
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", "")
    assert model_cache_dir() == Path.home() / ".sleap" / "models"
    monkeypatch.delenv("SLEAP_HOME")
    assert model_cache_dir() == Path.home() / ".sleap" / "models"


def test_local_paths_pass_through(tmp_path):
    assert resolve_model_source("models/centroid", cache_dir=tmp_path) == [
        "models/centroid"
    ]
    assert resolve_model_paths(["a", Path("b")], cache_dir=tmp_path) == ["a", "b"]
    assert not any(tmp_path.iterdir())


def test_zip_model_set_is_expanded_and_cached(tmp_path, served, bundles):
    root, base, requests = served
    _zip_dir(bundles, root / "models.zip", prefix="my_models/")
    cache = tmp_path / "cache"

    dirs = resolve_model_source(f"{base}/models.zip", cache_dir=cache, progress=False)

    assert [Path(d).name for d in dirs] == ["centered_instance", "centroid"]
    for d in dirs:
        assert (Path(d) / "model.safetensors").is_file()
        assert (Path(d) / "training_config.yaml").is_file()
    # The archive itself is not kept, and the entry records where it came from.
    entry = Path(dirs[0]).parents[2]
    assert not (entry / "download").exists()
    record = json.loads((entry / "source.json").read_text())
    assert record["source"] == f"{base}/models.zip"
    assert record["models"] == ["my_models/centered_instance", "my_models/centroid"]

    n_requests = len(requests)
    again = resolve_model_source(f"{base}/models.zip", cache_dir=cache, progress=False)
    assert again == dirs
    assert len(requests) == n_requests  # served from the cache

    resolve_model_source(
        f"{base}/models.zip", cache_dir=cache, progress=False, refresh=True
    )
    assert len(requests) > n_requests


def test_local_and_remote_paths_mix_in_order(tmp_path, served, bundles):
    root, base, _ = served
    _zip_dir(bundles / "centroid", root / "centroid.zip")

    paths = resolve_model_paths(
        ["local/first", f"{base}/centroid.zip", "local/last"],
        cache_dir=tmp_path / "cache",
        progress=False,
    )

    assert paths[0] == "local/first" and paths[-1] == "local/last"
    assert len(paths) == 3
    # A model at the archive root is the content directory itself.
    assert (Path(paths[1]) / "model.safetensors").is_file()


def test_tar_gz_archive(tmp_path, served, bundles):
    root, base, _ = served
    with tarfile.open(root / "models.tar.gz", "w:gz") as tf:
        tf.add(bundles / "centroid", arcname="centroid")

    dirs = resolve_model_source(
        f"{base}/models.tar.gz", cache_dir=tmp_path / "cache", progress=False
    )

    assert [Path(d).name for d in dirs] == ["centroid"]
    assert (Path(dirs[0]) / "model.safetensors").is_file()


def test_archive_without_extension_is_detected_by_content(tmp_path, served, bundles):
    root, base, _ = served
    _zip_dir(bundles / "centroid", root / "download")

    dirs = resolve_model_source(
        f"{base}/download?id=abc", cache_dir=tmp_path / "cache", progress=False
    )

    assert (Path(dirs[0]) / "model.safetensors").is_file()


def test_nested_export_dir_is_part_of_its_model(tmp_path, served, bundles):
    root, base, _ = served
    exported = bundles / "centroid" / "exported"
    exported.mkdir()
    (exported / "export_metadata.json").write_text("{}")
    (exported / "model.onnx").write_bytes(b"onnx")
    _zip_dir(bundles / "centroid", root / "m.zip", prefix="centroid/")

    dirs = resolve_model_source(
        f"{base}/m.zip", cache_dir=tmp_path / "cache", progress=False
    )

    assert [Path(d).name for d in dirs] == ["centroid"]
    assert (Path(dirs[0]) / "exported" / "model.onnx").is_file()


def test_remote_ckpt_is_refused_unless_allowed(
    tmp_path, served, minimal_instance_centroid_ckpt
):
    root, base, _ = served
    _zip_dir(minimal_instance_centroid_ckpt, root / "ckpt.zip", prefix="centroid/")
    cache = tmp_path / "cache"
    url = f"{base}/ckpt.zip"

    with pytest.raises(RemoteModelError, match="pickle"):
        resolve_model_source(url, cache_dir=cache, progress=False)
    # A refused source leaves nothing behind.
    assert not any(cache.iterdir())

    dirs = resolve_model_source(url, cache_dir=cache, progress=False, allow_pickle=True)
    model_dir = Path(dirs[0])
    assert (model_dir / "best.ckpt").is_file()
    # Training labels and other non-model files are never extracted.
    assert not list(model_dir.glob("*.slp"))

    # The cached pickle is not handed to a run that did not ask for one.
    with pytest.raises(RemoteModelError, match="pickle"):
        resolve_model_source(url, cache_dir=cache, progress=False)


def test_models_fragment_picks_models_in_order(tmp_path, served, bundles):
    root, base, requests = served
    shutil.copytree(bundles / "centroid", bundles / "centroid_b")
    _zip_dir(bundles, root / "models.zip", prefix="set/")
    cache = tmp_path / "cache"
    url = f"{base}/models.zip"

    dirs = resolve_model_source(
        f"{url}#models=centroid_b,centered_instance", cache_dir=cache, progress=False
    )
    assert [Path(d).name for d in dirs] == ["centroid_b", "centered_instance"]

    # Same archive, other models: nothing is downloaded again. A model is named
    # by its directory name or by its path inside the source.
    n_requests = len(requests)
    dirs = resolve_model_paths(
        [f"{url}#models=set/centroid", f"{url}#models=centered_instance"],
        cache_dir=cache,
        progress=False,
    )
    assert [Path(d).name for d in dirs] == ["centroid", "centered_instance"]
    assert len(requests) == n_requests
    assert len(resolve_model_source(url, cache_dir=cache)) == 3

    with pytest.raises(RemoteModelError, match="does not exist.*set/centroid_b"):
        resolve_model_source(f"{url}#models=pose", cache_dir=cache)
    with pytest.raises(RemoteModelError, match="single model directory"):
        resolve_model_source(f"{base}/centroid/#models=centroid", cache_dir=cache)


def test_models_fragment_with_sha256_pin(tmp_path, served, bundles):
    root, base, _ = served
    archive = _zip_dir(bundles, root / "models.zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    dirs = resolve_model_source(
        f"{base}/models.zip#sha256={digest}&models=centroid",
        cache_dir=tmp_path / "cache",
        progress=False,
    )

    assert [Path(d).name for d in dirs] == ["centroid"]


def test_models_fragment_skips_unusable_models(
    tmp_path, served, bundles, minimal_instance_centered_instance_ckpt
):
    """A pickle-only model in the bundle does not block the others."""
    root, base, _ = served
    shutil.rmtree(bundles / "centered_instance")
    shutil.copytree(minimal_instance_centered_instance_ckpt, bundles / "pickled")
    _zip_dir(bundles, root / "models.zip")
    cache = tmp_path / "cache"
    url = f"{base}/models.zip"

    with pytest.raises(RemoteModelError, match="pickle"):
        resolve_model_source(url, cache_dir=cache, progress=False)
    dirs = resolve_model_source(
        f"{url}#models=centroid", cache_dir=cache, progress=False
    )
    assert [Path(d).name for d in dirs] == ["centroid"]
    with pytest.raises(RemoteModelError, match="pickle"):
        resolve_model_source(f"{url}#models=pickled", cache_dir=cache, progress=False)

    # Asking for the checkpoint fetches the entry again, this time with it.
    dirs = resolve_model_source(
        f"{url}#models=pickled", cache_dir=cache, progress=False, allow_pickle=True
    )
    assert (Path(dirs[0]) / "best.ckpt").is_file()


def test_archive_path_traversal_is_refused(tmp_path, served):
    root, base, _ = served
    with zipfile.ZipFile(root / "evil.zip", "w") as zf:
        zf.writestr("model/training_config.yaml", "a: 1\n")
        zf.writestr("../../escaped.yaml", "a: 1\n")
    cache = tmp_path / "cache"

    with pytest.raises(RemoteModelError, match="outside the archive"):
        resolve_model_source(f"{base}/evil.zip", cache_dir=cache, progress=False)

    assert not list(tmp_path.rglob("escaped.yaml"))
    assert not any(cache.iterdir())


def test_tar_links_are_not_extracted(tmp_path, served, bundles):
    root, base, _ = served
    with tarfile.open(root / "links.tar", "w") as tf:
        tf.add(bundles / "centroid", arcname="centroid")
        link = tarfile.TarInfo("centroid/passwd.yaml")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)

    dirs = resolve_model_source(
        f"{base}/links.tar", cache_dir=tmp_path / "cache", progress=False
    )

    assert not (Path(dirs[0]) / "passwd.yaml").exists()


def test_archive_size_cap(tmp_path, served, bundles):
    root, base, _ = served
    _zip_dir(bundles / "centroid", root / "m.zip")

    with pytest.raises(RemoteModelError, match="size limit"):
        resolve_model_source(
            f"{base}/m.zip", cache_dir=tmp_path / "cache", progress=False, max_bytes=64
        )


def test_sha256_pin(tmp_path, served, bundles):
    root, base, _ = served
    archive = _zip_dir(bundles / "centroid", root / "m.zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    with pytest.raises(RemoteModelError, match="Checksum mismatch"):
        resolve_model_source(
            f"{base}/m.zip#sha256={'0' * 64}", cache_dir=cache, progress=False
        )
    dirs = resolve_model_source(
        f"{base}/m.zip#sha256={digest}", cache_dir=cache, progress=False
    )
    assert (Path(dirs[0]) / "model.safetensors").is_file()
    # The pin is not part of the cache key, and is checked against a cached copy.
    assert resolve_model_source(f"{base}/m.zip", cache_dir=cache) == dirs
    with pytest.raises(RemoteModelError, match="does not match the sha256 pin"):
        resolve_model_source(f"{base}/m.zip#sha256={'0' * 64}", cache_dir=cache)

    with pytest.raises(RemoteModelError, match="Unsupported URL fragment"):
        resolve_model_source(f"{base}/m.zip#md5=abc", cache_dir=cache)


@pytest.mark.parametrize("suffix", ["/", "/model.safetensors", "/training_config.yaml"])
def test_model_directory_served_as_files(tmp_path, served, bundles, suffix):
    root, base, _ = served
    shutil.copytree(bundles / "centroid", root / "centroid")

    dirs = resolve_model_source(
        f"{base}/centroid{suffix}", cache_dir=tmp_path / "cache", progress=False
    )

    assert len(dirs) == 1
    assert (Path(dirs[0]) / "model.safetensors").is_file()
    assert (Path(dirs[0]) / "training_config.yaml").is_file()


def test_model_directory_with_only_ckpt(
    tmp_path, served, minimal_instance_centroid_ckpt
):
    root, base, _ = served
    shutil.copytree(minimal_instance_centroid_ckpt, root / "centroid")
    cache = tmp_path / "cache"

    with pytest.raises(RemoteModelError, match="allow_remote_pickle"):
        resolve_model_source(f"{base}/centroid/", cache_dir=cache, progress=False)

    dirs = resolve_model_source(
        f"{base}/centroid/", cache_dir=cache, progress=False, allow_pickle=True
    )
    assert (Path(dirs[0]) / "best.ckpt").is_file()


def test_unusable_sources(tmp_path, served):
    root, base, _ = served
    (root / "notes.txt").write_text("not an archive")
    with zipfile.ZipFile(root / "empty.zip", "w") as zf:
        zf.writestr("readme.md", "no models here")
    cache = tmp_path / "cache"

    with pytest.raises(RemoteModelError, match="not a zip or tar archive"):
        resolve_model_source(f"{base}/notes.txt", cache_dir=cache, progress=False)
    with pytest.raises(RemoteModelError, match="No model found"):
        resolve_model_source(f"{base}/empty.zip", cache_dir=cache, progress=False)
    with pytest.raises(RemoteModelError, match="Could not download"):
        resolve_model_source(f"{base}/missing.zip", cache_dir=cache, progress=False)
    with pytest.raises(RemoteModelError, match="No training_config.yaml"):
        resolve_model_source(f"{base}/missing/", cache_dir=cache, progress=False)
    with pytest.raises(RemoteModelError, match="applies to an archive URL"):
        resolve_model_source(f"{base}/m/#sha256={'0' * 64}", cache_dir=cache)
    assert not any(cache.iterdir())


def test_hugging_face_source(tmp_path, bundles, monkeypatch):
    calls = []

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        calls.append((repo_id, revision, allow_patterns))
        shutil.copytree(bundles, Path(local_dir) / "sets" / "mice")
        (Path(local_dir) / ".cache").mkdir()

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    cache = tmp_path / "cache"

    dirs = resolve_model_source("hf://lab/models/sets/mice@v1", cache_dir=cache)

    assert [Path(d).name for d in dirs] == ["centered_instance", "centroid"]
    repo_id, revision, patterns = calls[0]
    assert (repo_id, revision) == ("lab/models", "v1")
    assert "sets/mice/*.safetensors" in patterns
    assert not any(pattern.endswith(".ckpt") for pattern in patterns)
    assert not list(cache.rglob(".cache"))

    # Cached: the Hub is not asked again. Without a revision or a subfolder,
    # the whole default branch is searched.
    assert resolve_model_source("hf://lab/models/sets/mice@v1", cache_dir=cache) == dirs
    assert len(calls) == 1
    resolve_model_source("hf://lab/models", cache_dir=cache, allow_pickle=True)
    repo_id, revision, patterns = calls[1]
    assert (repo_id, revision) == ("lab/models", None)
    assert "*.safetensors" in patterns and "*.ckpt" in patterns

    with pytest.raises(RemoteModelError, match="not a Hugging Face source"):
        resolve_model_source("hf://lab", cache_dir=cache)

    # Without the Hub client installed, the error says what to install.
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RemoteModelError, match="needs the 'huggingface_hub'"):
        resolve_model_source("hf://lab/other", cache_dir=cache)


def test_cli_info_on_url(tmp_path, served, bundles, monkeypatch):
    root, base, _ = served
    _zip_dir(bundles, root / "models.zip")
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", str(tmp_path / "cache"))

    result = CliRunner().invoke(cli, ["info", f"{base}/models.zip"])

    assert result.exit_code == 0, result.output
    assert "centroid" in result.output
    assert "centered_instance" in result.output


def test_cli_predict_on_url(tmp_path, served, bundles, minimal_instance, monkeypatch):
    """One URL stands for the whole top-down model set."""
    root, base, _ = served
    _zip_dir(bundles, root / "models.zip")
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", str(tmp_path / "cache"))
    out = tmp_path / "preds.slp"

    result = CliRunner().invoke(
        cli,
        [
            "predict",
            "-i",
            str(minimal_instance),
            "-m",
            f"{base}/models.zip",
            "-o",
            str(out),
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    labels = sio.load_slp(out.as_posix())
    assert len(labels) > 0
    assert all(len(lf.instances) > 0 for lf in labels)


def test_cli_predict_refuses_remote_ckpt(
    tmp_path, served, minimal_instance, minimal_instance_centroid_ckpt, monkeypatch
):
    root, base, _ = served
    _zip_dir(minimal_instance_centroid_ckpt, root / "ckpt.zip", prefix="centroid/")
    monkeypatch.setenv("SLEAP_NN_MODEL_CACHE", str(tmp_path / "cache"))

    result = CliRunner().invoke(
        cli,
        [
            "predict",
            "-i",
            str(minimal_instance),
            "-m",
            f"{base}/ckpt.zip",
            "-o",
            str(tmp_path / "preds.slp"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow_remote_pickle" in " ".join(result.output.split())
    assert not (tmp_path / "preds.slp").exists()
