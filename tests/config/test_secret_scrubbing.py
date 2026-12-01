"""Regression tests for scrubbing secrets (wandb.api_key) from saved/exported configs."""

import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from sleap_nn.config.model_config import config_to_save, scrub_config_secrets_text
from sleap_nn.export.cli import _copy_training_config
from sleap_nn.export.metadata import build_base_metadata, embed_metadata_in_onnx
from sleap_nn.training.model_trainer import ModelTrainer


class TestConfigSecretScrubbing:
    """Tests for config_to_save() and scrub_config_secrets_text()."""

    def test_config_to_save_scrubs_wandb_api_key_when_use_wandb_false(self):
        """Scrub wandb.api_key even when use_wandb is False without mutating input."""
        cfg = OmegaConf.create(
            {
                "trainer_config": {
                    "use_wandb": False,
                    "wandb": {"api_key": "wandb-secret-123", "project": "demo"},
                }
            }
        )
        saved = config_to_save(cfg)
        assert saved is not cfg
        assert saved.trainer_config.wandb.api_key == ""
        assert saved.trainer_config.wandb.project == "demo"
        # Input config is not mutated in place.
        assert cfg.trainer_config.wandb.api_key == "wandb-secret-123"

    def test_config_to_save_scrubs_unresolved_interpolation_without_resolving(
        self, monkeypatch
    ):
        """Scrub interpolation secrets without triggering env resolution."""
        monkeypatch.delenv("NONEXISTENT_WANDB_KEY_FOR_TEST", raising=False)
        cfg = OmegaConf.create(
            {
                "trainer_config": {
                    "use_wandb": False,
                    "wandb": {
                        "api_key": "${oc.env:NONEXISTENT_WANDB_KEY_FOR_TEST}",
                    },
                }
            }
        )
        saved = config_to_save(cfg)
        assert saved.trainer_config.wandb.api_key == ""
        assert "NONEXISTENT_WANDB_KEY_FOR_TEST" not in OmegaConf.to_yaml(saved)

    def test_config_to_save_leaves_null_or_empty_api_key_untouched(self):
        """Return cfg unchanged when api_key is already None or empty."""
        cfg_none = OmegaConf.create(
            {"trainer_config": {"use_wandb": False, "wandb": {"api_key": None}}}
        )
        assert config_to_save(cfg_none) is cfg_none

        cfg_empty = OmegaConf.create(
            {"trainer_config": {"use_wandb": False, "wandb": {"api_key": ""}}}
        )
        assert config_to_save(cfg_empty) is cfg_empty

    def test_scrub_config_secrets_text_yaml_and_multistage_json(self):
        """Scrub secrets in single YAML text and multi-stage JSON bundles."""
        clean_yaml = (
            "trainer_config:\n  use_wandb: false\n  wandb:\n    api_key: null\n"
        )
        assert scrub_config_secrets_text(clean_yaml) == clean_yaml

        leaked_yaml = (
            "trainer_config:\n  use_wandb: false\n  wandb:\n"
            "    api_key: super-secret-key\n    project: p\n"
        )
        scrubbed = scrub_config_secrets_text(leaked_yaml)
        assert "super-secret-key" not in scrubbed
        assert OmegaConf.create(scrubbed).trainer_config.wandb.api_key == ""

        bundle = json.dumps({"centroid": leaked_yaml, "centered_instance": clean_yaml})
        scrubbed_bundle = scrub_config_secrets_text(bundle)
        assert "super-secret-key" not in scrubbed_bundle
        parsed_bundle = json.loads(scrubbed_bundle)
        assert (
            OmegaConf.create(parsed_bundle["centroid"]).trainer_config.wandb.api_key
            == ""
        )
        assert parsed_bundle["centered_instance"] == clean_yaml

    def test_copy_training_config_scrubs_leaked_file_and_cfg(self, tmp_path):
        """Scrub leaked secrets during export config copy for both code paths."""
        src_dir = tmp_path / "model"
        src_dir.mkdir()
        (src_dir / "training_config.yaml").write_text(
            "trainer_config:\n  use_wandb: false\n  wandb:\n"
            "    api_key: leaked-on-disk-key\n"
        )

        # Direct copy path (cfg=None)
        export_dir_1 = tmp_path / "export1"
        export_dir_1.mkdir()
        copied = _copy_training_config(src_dir, export_dir_1, None, cfg=None)
        assert copied is not None
        assert "leaked-on-disk-key" not in copied.read_text()
        assert OmegaConf.load(copied).trainer_config.wandb.api_key == ""

        # Explicit cfg path (cfg!=None)
        export_dir_2 = tmp_path / "export2"
        export_dir_2.mkdir()
        cfg = OmegaConf.create(
            {
                "trainer_config": {
                    "use_wandb": False,
                    "wandb": {"api_key": "leaked-in-cfg"},
                }
            }
        )
        saved = _copy_training_config(src_dir, export_dir_2, None, cfg=cfg)
        assert saved is not None
        assert "leaked-in-cfg" not in saved.read_text()
        assert OmegaConf.load(saved).trainer_config.wandb.api_key == ""

    def test_embed_metadata_in_onnx_scrubs_leaked_training_config(self, tmp_path):
        """Defense-in-depth scrubbing when embedding training_config in ONNX."""
        onnx = pytest.importorskip("onnx")
        from onnx import TensorProto, helper

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])], "id", [x], [y]
        )
        onnx_path = tmp_path / "model.onnx"
        onnx.save(helper.make_model(graph), onnx_path.as_posix())

        meta = build_base_metadata(
            export_format="onnx",
            model_type="single_instance",
            model_name="m",
            checkpoint_path="/p",
            backbone="unet",
            n_nodes=2,
            n_edges=1,
            node_names=["a", "b"],
            edge_inds=[(0, 1)],
            input_scale=1.0,
            input_channels=1,
            output_stride=2,
            training_config_embedded=True,
        )
        leaked_yaml = (
            "trainer_config:\n  use_wandb: false\n  wandb:\n"
            "    api_key: secret-onnx-leak\n"
        )
        embed_metadata_in_onnx(onnx_path, meta, training_config_text=leaked_yaml)

        model = onnx.load(onnx_path.as_posix())
        props = {p.key: p.value for p in model.metadata_props}
        assert "training_config" in props
        assert "secret-onnx-leak" not in props["training_config"]
        assert (
            OmegaConf.create(props["training_config"]).trainer_config.wandb.api_key
            == ""
        )


def test_model_trainer_scrubs_wandb_api_key_when_use_wandb_false(
    config, minimal_instance, tmp_path
):
    """Training with use_wandb=False still scrubs wandb.api_key from saved YAMLs."""
    cfg = config.copy()
    cfg.data_config.train_labels_path = [minimal_instance]
    cfg.data_config.val_labels_path = [minimal_instance]
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.train_steps_per_epoch = 1
    cfg.trainer_config.use_wandb = False
    cfg.trainer_config.wandb.api_key = "plaintext-secret-must-not-leak"
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "no_wandb_scrub_test"
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.trainer_devices = 1

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    run_dir = Path(tmp_path) / "no_wandb_scrub_test"
    for fname in ("initial_config.yaml", "training_config.yaml"):
        text = (run_dir / fname).read_text()
        assert "plaintext-secret-must-not-leak" not in text
        loaded = OmegaConf.load(run_dir / fname)
        assert loaded.trainer_config.wandb.api_key == ""


def test_model_trainer_resolves_interpolations_and_scrubs_secret_on_save(
    config, minimal_instance, tmp_path, monkeypatch
):
    """Saved configs resolve non-secret interpolations while scrubbing secret ones."""
    from sleap_nn.config.utils import load_saved_config

    monkeypatch.setenv("SLEAP_TEST_WANDB_SECRET", "env-secret-must-not-leak")
    cfg = config.copy()
    cfg.data_config.train_labels_path = [minimal_instance]
    cfg.data_config.val_labels_path = [minimal_instance]
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.train_steps_per_epoch = 1
    cfg.trainer_config.seed = 42
    cfg.description = "seed=${trainer_config.seed}"
    cfg.trainer_config.use_wandb = False
    cfg.trainer_config.wandb.api_key = "${oc.env:SLEAP_TEST_WANDB_SECRET}"
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "interp_resolve_test"
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.trainer_devices = 1

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    run_dir = Path(tmp_path) / "interp_resolve_test"
    for fname in ("initial_config.yaml", "training_config.yaml"):
        text = (run_dir / fname).read_text()
        assert "env-secret-must-not-leak" not in text
        assert "${" not in text
        loaded = load_saved_config(run_dir / fname)
        assert loaded.description == "seed=42"
        assert loaded.trainer_config.wandb.api_key == ""
