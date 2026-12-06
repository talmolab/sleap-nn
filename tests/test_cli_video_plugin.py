"""`sleap-nn predict --video_plugin`: sets sleap-io's default plugin for the run."""

import pytest
import sleap_io as sio
from click.testing import CliRunner

from sleap_nn import cli as cli_module


@pytest.fixture
def restore_default_plugin():
    """Put back sleap-io's default video plugin after the test."""
    previous = sio.get_default_video_plugin()
    yield
    sio.set_default_video_plugin(previous)


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_default_video_plugin_sets_and_restores(plugin, restore_default_plugin):
    """The plugin is the default inside the block and the old one after it."""
    sio.set_default_video_plugin("opencv" if plugin == "pyav" else "pyav")
    before = sio.get_default_video_plugin()
    with cli_module._default_video_plugin(plugin):
        assert sio.get_default_video_plugin() == plugin
    assert sio.get_default_video_plugin() == before


def test_default_video_plugin_none_leaves_the_default(restore_default_plugin):
    """No plugin leaves sleap-io's default alone."""
    before = sio.get_default_video_plugin()
    with cli_module._default_video_plugin(None):
        assert sio.get_default_video_plugin() == before
    assert sio.get_default_video_plugin() == before


def test_default_video_plugin_restored_on_error(restore_default_plugin):
    """The old default comes back when the run raises."""
    sio.set_default_video_plugin("opencv")
    with pytest.raises(RuntimeError):
        with cli_module._default_video_plugin("pyav"):
            raise RuntimeError("boom")
    assert sio.get_default_video_plugin() == "opencv"


def test_predict_sets_the_plugin_for_the_run(monkeypatch, restore_default_plugin):
    """`predict --video_plugin` holds the plugin for the whole run, then restores it."""
    sio.set_default_video_plugin("opencv")
    seen = {}

    def fake_impl(**kwargs):
        seen["plugin"] = sio.get_default_video_plugin()
        seen["kwargs"] = kwargs

    monkeypatch.setattr(cli_module, "_run_inference_impl", fake_impl)
    result = CliRunner().invoke(
        cli_module.cli,
        ["predict", "-i", "video.mp4", "-m", "model_dir", "--video_plugin", "pyav"],
    )
    assert result.exit_code == 0, result.output
    assert seen["plugin"] == "pyav"
    assert "video_plugin" not in seen["kwargs"]
    assert sio.get_default_video_plugin() == "opencv"


def test_predict_rejects_an_unknown_plugin():
    """Only `opencv` and `pyav` are accepted."""
    result = CliRunner().invoke(
        cli_module.cli,
        ["predict", "-i", "video.mp4", "-m", "model_dir", "--video_plugin", "nope"],
    )
    assert result.exit_code != 0
