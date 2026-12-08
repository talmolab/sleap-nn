"""Inference does not load the training modules or their plotting libraries."""

import subprocess
import sys
from pathlib import Path

CKPT = (
    Path(__file__).resolve().parents[1]
    / "assets/model_ckpts/minimal_instance_single_instance"
)
# Lightning's torchmetrics imports matplotlib by itself when it is installed, so it
# can be in ``sys.modules`` whatever sleap_nn does. This records what sleap_nn's own
# modules import (seaborn, which nothing else loads, is checked in ``sys.modules`` too).
RECORD = """
import builtins, sys
asked, orig = [], builtins.__import__
def record(name, globals=None, *args, **kwargs):
    if name.split(".")[0] in ("seaborn", "matplotlib"):
        if (globals or {}).get("__name__", "").split(".")[0] == "sleap_nn":
            asked.append((globals["__name__"], name))
    return orig(name, globals, *args, **kwargs)
builtins.__import__ = record
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


ENTRY_POINTS = (
    "sleap_nn",
    "sleap_nn.cli",
    "sleap_nn.inference",
    "sleap_nn.inference.predictor",
    "sleap_nn.inference.run",
    "sleap_nn.inference.loaders",
)


def test_inference_entry_points_import_no_plotting_libraries():
    """Nor the training modules that use them."""
    result = _run(
        RECORD + f"import {', '.join(ENTRY_POINTS)}\n" + "assert not asked, asked\n"
        "for name in ('seaborn', 'sleap_nn.training.utils',\n"
        "             'sleap_nn.training.lightning_modules'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_predict_command_imports_no_training_modules():
    """The command up to ``run.predict`` (it only parses ``--frames`` before)."""
    code = (
        "import sys\n"
        "from unittest.mock import MagicMock, patch\n"
        "from click.testing import CliRunner\n"
        "from sleap_nn.cli import cli\n"
        "with patch('sleap_nn.inference.run.predict', return_value=MagicMock()) as m:\n"
        "    r = CliRunner().invoke(cli, ['predict', '-i', '/v.mp4', '-m', '/m',\n"
        "                                 '--frames', '2-4'])\n"
        "assert r.exit_code == 0, r.output\n"
        "assert m.call_args.kwargs['frames'] == [2, 3, 4]\n"
        "for name in ('seaborn', 'sleap_nn.training.lightning_modules',\n"
        "             'sleap_nn.legacy_predict'):\n"
        "    assert name not in sys.modules, name\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stdout + result.stderr


def test_loading_a_checkpoint_imports_no_seaborn():
    """A checkpoint loads (the training module is imported then), without seaborn."""
    code = (
        "import sys\n"
        "from sleap_nn.inference.loaders import load_model_assets\n"
        f"assets, types = load_model_assets([{str(CKPT)!r}], device='cpu')\n"
        "assert types == ['single_instance']\n"
        "assert 'sleap_nn.training.lightning_modules' in sys.modules\n"
        "assert 'seaborn' not in sys.modules\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stdout + result.stderr


def test_frame_list_is_still_in_legacy_predict():
    """``frame_list`` moved; its old place still has it."""
    from sleap_nn import legacy_predict
    from sleap_nn.inference.utils import frame_list

    assert legacy_predict.frame_list is frame_list
    assert frame_list("1-3") == [1, 2, 3] and frame_list("4,6") == [4, 6]
    assert frame_list("") is None


def test_load_lightning_module_takes_a_class_or_its_name():
    """Both forms give the same module."""
    from sleap_nn.inference.loaders import _load_lightning_module
    from sleap_nn.training.lightning_modules import SingleInstanceLightningModule

    for cls in (SingleInstanceLightningModule, "SingleInstanceLightningModule"):
        module, _, backbone = _load_lightning_module(
            cls, str(CKPT), model_type="single_instance", device="cpu"
        )
        assert type(module) is SingleInstanceLightningModule and backbone == "unet"
