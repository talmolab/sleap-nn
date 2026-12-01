"""Tests for native model.safetensors support, safe saved-config loading, and export."""

import json
from pathlib import Path

from click.testing import CliRunner
from omegaconf import OmegaConf
import pytest
import torch

import sleap_nn
from sleap_nn.checkpoints import (
    CKPT_FILENAME,
    SAFETENSORS_FILENAME,
    SAFETENSORS_FORMAT_VERSION,
    export_safetensors,
    load_state_dict_and_metadata,
    prepare_state_dict_for_safetensors,
    resolve_weights_file,
    save_safetensors,
)
from sleap_nn.cli import cli
from sleap_nn.config.get_config import get_trainer_config
from sleap_nn.config.model_config import (
    BackboneConfig,
    BBoxDetrConfig,
    CenteredInstanceConfMapsConfig,
    CenteredInstanceConfig,
    DetrHeadConfig,
    Dinov2WindowedConfig,
    EmbeddingConfig,
    EmbeddingHeadConfig,
    HeadConfig,
    ModelConfig,
    ObjectiveConfig,
    PretrainedConfig,
    SingleInstanceConfMapsConfig,
    SingleInstanceConfig,
    UNetConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.config.utils import (
    BACKBONE_CONFIG_FILENAME,
    load_saved_config,
    resolve_model_dir,
)
from sleap_nn.export import export_safetensors as export_safetensors_from_export
from sleap_nn.inference.predictor import Predictor
from sleap_nn.model_info import print_model_info
from sleap_nn.training.distillation import load_teacher_model
from sleap_nn.training.lightning_modules import (
    BBoxDetrLightningModule,
    EmbeddingLightningModule,
    SingleInstanceLightningModule,
    TopDownCenteredInstanceLightningModule,
)
from sleap_nn.training.model_trainer import ModelTrainer
from sleap_nn.training.weight_transfer import CHECKPOINT_HEADS_KEY, init_from_checkpoint


def _make_cfg(backbone_cfg: BackboneConfig, head_cfg: HeadConfig, *, rgb: bool = False):
    """Build a minimal valid TrainingJobConfig OmegaConf."""
    cfg = TrainingJobConfig(
        model_config=ModelConfig(
            init_weights="default",
            backbone_config=backbone_cfg,
            head_configs=head_cfg,
        ),
        trainer_config=get_trainer_config(max_epochs=1),
    ).to_sleap_nn_cfg()
    cfg.data_config.preprocessing.ensure_rgb = rgb
    cfg.data_config.preprocessing.ensure_grayscale = not rgb
    cfg.data_config.preprocessing.max_height = 64
    cfg.data_config.preprocessing.max_width = 64
    cfg.data_config.preprocessing.crop_size = 64
    cfg.data_config.skeletons = [
        {
            "name": "sk",
            "nodes": [{"name": "head"}, {"name": "tail"}],
            "edges": [{"source": {"name": "head"}, "destination": {"name": "tail"}}],
            "symmetries": [],
        }
    ]
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def _save_full_like_ckpt(
    module: torch.nn.Module,
    ckpt_path: Path,
    *,
    heads=None,
    epoch: int = 3,
    global_step: int = 42,
    extra: dict | None = None,
) -> None:
    """Save a Lightning-style checkpoint containing optimizer/callback bloat."""
    import lightning

    payload = {
        "state_dict": module.state_dict(),
        "pytorch-lightning_version": lightning.__version__,
        "epoch": epoch,
        "global_step": global_step,
        "optimizer_states": [
            {
                "state": {
                    0: {
                        "exp_avg": torch.zeros(1024),
                        "exp_avg_sq": torch.zeros(1024),
                    }
                }
            }
        ],
        "callbacks": {
            "ModelCheckpoint": {
                "dirpath": "/Users/private/secret_project/runs",
                "best_model_path": "/Users/private/secret_project/runs/best.ckpt",
            }
        },
    }
    if heads is not None:
        payload[CHECKPOINT_HEADS_KEY] = heads
    if extra:
        payload.update(extra)
    torch.save(payload, ckpt_path.as_posix())


class TestSavedConfigInterpolationSafety:
    """Tests that saved configs never evaluate OmegaConf interpolations."""

    def test_load_saved_config_rejects_oc_env_and_embedded_interpolations(
        self, tmp_path, monkeypatch
    ):
        """``load_saved_config`` blocks standalone, embedded, and key interpolations."""
        monkeypatch.setenv("SLEAP_TEST_SECRET_TOKEN", "top-secret-value")

        for idx, content in enumerate(
            [
                "description: ${oc.env:SLEAP_TEST_SECRET_TOKEN}\n",
                'model_name: "attacker/${oc.env:SLEAP_TEST_SECRET_TOKEN}"\n',
                "nested:\n  items:\n    - ${oc.select:foo,bar}\n",
                '"${oc.env:SLEAP_TEST_SECRET_TOKEN}": 1\n',
            ]
        ):
            p = tmp_path / f"bad_{idx}.yaml"
            p.write_text(content)
            with pytest.raises(ValueError, match="disallowed OmegaConf interpolation"):
                load_saved_config(p)

    def test_info_and_predictor_reject_interpolated_training_config(
        self, tmp_path, monkeypatch
    ):
        """``print_model_info`` and ``Predictor`` refuse untrusted ${oc.env:...} YAML."""
        monkeypatch.setenv("SLEAP_TEST_EXFIL", "leaked-env-val")
        bad_yaml = tmp_path / "training_config.yaml"
        bad_yaml.write_text(
            "description: ${oc.env:SLEAP_TEST_EXFIL}\n"
            "model_config:\n  backbone_config:\n    unet: {}\n"
        )
        with pytest.raises(ValueError, match="disallowed OmegaConf interpolation"):
            print_model_info(str(tmp_path))
        with pytest.raises(ValueError, match="disallowed OmegaConf interpolation"):
            Predictor.from_model_paths([str(tmp_path)], device="cpu")


class TestSafetensorsPrimitives:
    """Unit tests for safetensors state_dict preparation, metadata, and resolution."""

    def test_prepare_clones_aliased_views_and_drops_distiller_keys(self, tmp_path):
        """Shared tensor storages, non-contiguous views, and distiller keys are handled."""
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        sd = {
            "model.w1": base,
            "model.w1_alias": base.view(3, 4),
            "model.w2_transposed": base.t(),
            "distiller.proj.weight": torch.ones(2, 2),
        }
        prepared = prepare_state_dict_for_safetensors(sd)
        assert "distiller.proj.weight" not in prepared
        assert prepared["model.w2_transposed"].is_contiguous()
        assert (
            prepared["model.w1"].untyped_storage().data_ptr()
            != prepared["model.w1_alias"].untyped_storage().data_ptr()
        )

        out_file = save_safetensors(
            tmp_path / SAFETENSORS_FILENAME,
            sd,
            metadata={
                "sleap_nn_heads": [
                    {"name": "SingleInstanceConfmapsHead", "channel_names": ["a", "b"]}
                ],
                "epoch": 7,
                "global_step": 140,
            },
        )
        loaded_sd, meta = load_state_dict_and_metadata(out_file)
        assert set(loaded_sd.keys()) == {
            "model.w1",
            "model.w1_alias",
            "model.w2_transposed",
        }
        torch.testing.assert_close(loaded_sd["model.w1"], base)
        torch.testing.assert_close(loaded_sd["model.w1_alias"], base)
        torch.testing.assert_close(loaded_sd["model.w2_transposed"], base.t())
        assert meta["format"] == SAFETENSORS_FORMAT_VERSION
        assert meta["epoch"] == 7
        assert meta["global_step"] == 140
        assert meta["sleap_nn_heads"] == [
            {"name": "SingleInstanceConfmapsHead", "channel_names": ["a", "b"]}
        ]

    def test_prepare_drops_chain_loss_and_trace_head_keys(self):
        """Training-only chain_losses.* and *.trace_head.* keys are stripped."""
        sd = {
            "model.backbone.w": torch.ones(2, 2),
            "chain_losses.trace_head.conv.weight": torch.zeros(1, 4, 1, 1),
            "chain_losses.trace_head.conv.bias": torch.zeros(1),
            "chain_losses.extra": torch.ones(1),
            "legacy_losses.trace_head.conv.weight": torch.zeros(1, 4, 1, 1),
            "legacy_losses.trace_head.conv.bias": torch.zeros(1),
        }
        prepared = prepare_state_dict_for_safetensors(sd)
        assert list(prepared.keys()) == ["model.backbone.w"]

    def test_export_safetensors_strips_trace_head_and_reloads_strictly(
        self, tmp_path, monkeypatch
    ):
        """Exporting a ckpt with chain/trace aux keys reloads strictly via Predictor."""
        src_dir = tmp_path / "src_pose"
        src_dir.mkdir()
        cfg = _make_cfg(
            BackboneConfig(
                unet=UNetConfig(
                    in_channels=1,
                    filters=8,
                    max_stride=8,
                    output_stride=2,
                )
            ),
            HeadConfig(
                centered_instance=CenteredInstanceConfig(
                    confmaps=CenteredInstanceConfMapsConfig(
                        part_names=["a", "b"], anchor_part="a", output_stride=2
                    )
                )
            ),
            rgb=False,
        )
        cfg.data_config.skeletons = [
            {
                "name": "sk",
                "nodes": [{"name": "a"}, {"name": "b"}],
                "edges": [{"source": {"name": "a"}, "destination": {"name": "b"}}],
                "symmetries": [],
            }
        ]
        mod = TopDownCenteredInstanceLightningModule(
            model_type="centered_instance",
            backbone_type="unet",
            backbone_config=cfg.model_config.backbone_config,
            head_configs=cfg.model_config.head_configs,
            init_weights="default",
        ).eval()
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            expected = mod.model(x)["CenteredInstanceConfmapsHead"]

        OmegaConf.save(cfg, (src_dir / "training_config.yaml").as_posix())
        sd = dict(mod.state_dict())
        sd["chain_losses.trace_head.conv.weight"] = torch.ones(1, 8, 1, 1)
        sd["chain_losses.trace_head.conv.bias"] = torch.zeros(1)
        sd["legacy_losses.trace_head.conv.weight"] = torch.ones(1, 8, 1, 1)
        sd["legacy_losses.trace_head.conv.bias"] = torch.zeros(1)
        import lightning

        torch.save(
            {
                "state_dict": sd,
                "pytorch-lightning_version": lightning.__version__,
                "epoch": 1,
                "global_step": 10,
            },
            (src_dir / CKPT_FILENAME).as_posix(),
        )

        out_dir = tmp_path / "out_pose_st"
        export_safetensors(src_dir, out_dir)
        exported_sd, _ = load_state_dict_and_metadata(out_dir / SAFETENSORS_FILENAME)
        assert not any("trace_head" in k or "chain_losses" in k for k in exported_sd)

        monkeypatch.setattr(torch, "load", _forbid_torch_load)
        pred = Predictor.from_model_paths([out_dir.as_posix()], device="cpu")
        loaded_mod = pred.layer.centered_instance_layer.backend.model
        with torch.no_grad():
            actual = loaded_mod.model(x)["CenteredInstanceConfmapsHead"]
        torch.testing.assert_close(actual, expected)

    def test_resolve_weights_file_and_resolve_model_dir(self, tmp_path):
        """Directories prefer model.safetensors over best.ckpt; resolve_model_dir accepts both."""
        st = tmp_path / SAFETENSORS_FILENAME
        ck = tmp_path / CKPT_FILENAME
        ck.write_bytes(b"ckpt")
        assert resolve_weights_file(tmp_path) == ck

        st.write_bytes(b"st")
        assert resolve_weights_file(tmp_path) == st
        assert resolve_weights_file(tmp_path, prefer_safetensors=False) == ck
        assert resolve_model_dir(st) == tmp_path.as_posix()

    def test_public_exports_match(self):
        """export_safetensors is exposed on sleap_nn, sleap_nn.export, and sleap_nn.checkpoints."""
        assert sleap_nn.export_safetensors is export_safetensors
        assert export_safetensors_from_export is export_safetensors


def _forbid_torch_load(*args, **kwargs):
    raise AssertionError(f"torch.load must not be called for safetensors: {args}")


def test_export_safetensors_end_to_end_unet_and_cli(tmp_path, monkeypatch, capsys):
    """Export UNet checkpoint via API & CLI; run inference, info, ONNX, distillation, init_from without torch.load."""
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()

    cfg = _make_cfg(
        BackboneConfig(
            unet=UNetConfig(
                in_channels=1,
                filters=8,
                max_stride=8,
                output_stride=2,
            )
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["head", "tail"], output_stride=2
                )
            )
        ),
        rgb=False,
    )
    cfg.data_config.train_labels_path = ["/Users/private/data/train.slp"]
    cfg.data_config.val_labels_path = ["/Users/private/data/val.slp"]
    cfg.trainer_config.ckpt_dir = "/Users/private/runs"
    cfg.trainer_config.run_name = "demo_unet"
    cfg.trainer_config.wandb.api_key = "secret-key-must-be-scrubbed"
    cfg.trainer_config.wandb.entity = "private-lab"
    cfg.trainer_config.wandb.project = "private-proj"
    cfg.trainer_config.wandb.current_run_id = "abc123"

    mod = SingleInstanceLightningModule(
        model_type="single_instance",
        backbone_type="unet",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    mod.eval()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        expected = mod.model(x)["SingleInstanceConfmapsHead"]

    OmegaConf.save(cfg, (src_dir / "training_config.yaml").as_posix())
    _save_full_like_ckpt(mod, src_dir / "best.ckpt")
    (src_dir / "last.ckpt").write_bytes(b"unused-last")
    (src_dir / "initial_config.yaml").write_text("unused: true\n")
    (src_dir / "labels_gt.val.0.slp").write_bytes(b"unused-slp")
    (src_dir / "training_log.csv").write_text("epoch,train/loss,val/loss\n0,0.5,0.4\n")
    (src_dir / "metrics.val.0.json").write_text(
        json.dumps({"mOKS": {"mOKS": 0.91}, "distance_metrics": {"avg": 1.2}})
    )
    (src_dir / "metrics.val.0.npz").write_bytes(b"pickled-npz-must-not-be-copied")

    # Reject in-place export into source dir.
    with pytest.raises(ValueError, match="different directory"):
        export_safetensors(src_dir, src_dir)

    # Export via CLI (`sleap-nn export --format safetensors`).
    out_dir = tmp_path / "shared_model"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["export", str(src_dir), "-o", str(out_dir), "--format", "safetensors"],
    )
    assert res.exit_code == 0, res.output

    # Verify exact contents of the stripped directory.
    out_files = {p.name for p in out_dir.iterdir()}
    assert out_files == {
        SAFETENSORS_FILENAME,
        "training_config.yaml",
        "training_log.csv",
        "metrics.val.0.json",
    }

    # Verify secret + path scrubbing in exported training_config.yaml.
    exported_text = (out_dir / "training_config.yaml").read_text()
    assert "secret-key-must-be-scrubbed" not in exported_text
    assert "/Users/private" not in exported_text
    assert "private-lab" not in exported_text
    exported_cfg = load_saved_config(out_dir / "training_config.yaml")
    assert exported_cfg.trainer_config.wandb.api_key == ""
    assert exported_cfg.data_config.train_labels_path is None
    assert exported_cfg.data_config.val_labels_path is None
    assert exported_cfg.trainer_config.ckpt_dir == ""
    assert exported_cfg.trainer_config.run_name == "demo_unet"

    # Overwrite protection works; --no-scrub-paths keeps paths but still scrubs api_key.
    with pytest.raises(FileExistsError):
        export_safetensors(src_dir, out_dir)
    out_no_scrub = tmp_path / "no_scrub_model"
    res2 = runner.invoke(
        cli,
        [
            "export",
            str(src_dir),
            "-o",
            str(out_no_scrub),
            "--format",
            "safetensors",
            "--no-scrub-paths",
        ],
    )
    assert res2.exit_code == 0, res2.output
    ns_cfg = load_saved_config(out_no_scrub / "training_config.yaml")
    assert ns_cfg.trainer_config.wandb.api_key == ""
    assert list(ns_cfg.data_config.train_labels_path) == [
        "/Users/private/data/train.slp"
    ]

    # Now FORBID torch.load globally to prove 100% pickle-free loading!
    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    # 1. Inference via directory AND via direct model.safetensors file path.
    pred = Predictor.from_model_paths([out_dir.as_posix()], device="cpu")
    with torch.no_grad():
        actual = pred.layer.backend.model.model(x)["SingleInstanceConfmapsHead"]
    torch.testing.assert_close(actual, expected)

    pred_file = Predictor.from_model_paths(
        [(out_dir / SAFETENSORS_FILENAME).as_posix()], device="cpu"
    )
    with torch.no_grad():
        torch.testing.assert_close(
            pred_file.layer.backend.model.model(x)["SingleInstanceConfmapsHead"],
            expected,
        )

    # 2. Distillation teacher load.
    teacher, _ = load_teacher_model(out_dir.as_posix())
    with torch.no_grad():
        torch.testing.assert_close(teacher(x)["SingleInstanceConfmapsHead"], expected)

    # 3. init_from transfer learning with node remapping from safetensors __metadata__
    #    EVEN WITHOUT training_config.yaml next to the file!
    standalone_st = tmp_path / "standalone.safetensors"
    standalone_st.write_bytes((out_dir / SAFETENSORS_FILENAME).read_bytes())
    target_cfg = _make_cfg(
        BackboneConfig(
            unet=UNetConfig(in_channels=1, filters=8, max_stride=8, output_stride=2)
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["tail", "head"], output_stride=2  # swapped order!
                )
            )
        ),
        rgb=False,
    )
    target_mod = SingleInstanceLightningModule(
        model_type="single_instance",
        backbone_type="unet",
        backbone_config=target_cfg.model_config.backbone_config,
        head_configs=target_cfg.model_config.head_configs,
        init_weights="default",
    )
    report = init_from_checkpoint(
        target_mod, standalone_st.as_posix(), remap_nodes=True
    )
    assert report.loaded
    # Swapped output channels match!
    target_mod.eval()
    with torch.no_grad():
        swapped_out = target_mod.model(x)["SingleInstanceConfmapsHead"]
    torch.testing.assert_close(swapped_out[:, 0], expected[:, 1])
    torch.testing.assert_close(swapped_out[:, 1], expected[:, 0])

    # 4. pretrained_backbone_weights / pretrained_head_weights accept .safetensors.
    pb_mod = SingleInstanceLightningModule(
        model_type="single_instance",
        backbone_type="unet",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        pretrained_backbone_weights=standalone_st.as_posix(),
        pretrained_head_weights=standalone_st.as_posix(),
        init_weights="default",
    )
    pb_mod.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            pb_mod.model(x)["SingleInstanceConfmapsHead"], expected
        )

    # 5. sleap-nn info works cleanly on stripped dir.
    print_model_info(out_dir.as_posix())
    info_out = capsys.readouterr().out
    assert "Single Instance" in info_out
    assert "0.9100" in info_out
    assert "model.safetensors" in info_out

    # 6. sleap-nn train --resume gives a clear error on weights-only safetensors dir.
    res_resume = runner.invoke(cli, ["train", "--resume", str(out_dir)])
    assert res_resume.exit_code != 0
    assert "weights-only" in res_resume.output
    assert "init_from" in res_resume.output


def test_export_onnx_from_safetensors_model_dir(tmp_path, monkeypatch):
    """``sleap-nn export --format onnx`` works directly from ``model.safetensors`` without ``torch.load``."""
    pytest.importorskip("onnx")
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    cfg = _make_cfg(
        BackboneConfig(
            unet=UNetConfig(
                in_channels=1,
                filters=8,
                max_stride=8,
                output_stride=2,
            )
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["head", "tail"], output_stride=2
                )
            )
        ),
        rgb=False,
    )
    mod = SingleInstanceLightningModule(
        model_type="single_instance",
        backbone_type="unet",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    OmegaConf.save(cfg, (src_dir / "training_config.yaml").as_posix())
    _save_full_like_ckpt(mod, src_dir / "best.ckpt")

    st_dir = tmp_path / "st_model"
    export_safetensors(src_dir, st_dir)

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    onnx_dir = tmp_path / "onnx_from_st"
    runner = CliRunner()
    res_onnx = runner.invoke(
        cli,
        [
            "export",
            str(st_dir),
            "-o",
            str(onnx_dir),
            "--format",
            "onnx",
            "--no-verify",
        ],
    )
    assert res_onnx.exit_code == 0, res_onnx.output
    assert (onnx_dir / "model.onnx").is_file()


def test_export_safetensors_embedding_gem_and_projection(tmp_path, monkeypatch):
    """Embedding models with GeM2d buffer/param + projection head round-trip cleanly."""
    src_dir = tmp_path / "emb_src"
    src_dir.mkdir()
    cfg = _make_cfg(
        BackboneConfig(
            unet=UNetConfig(in_channels=1, filters=8, max_stride=8, output_stride=8)
        ),
        HeadConfig(
            embedding=EmbeddingConfig(
                embedding=EmbeddingHeadConfig(
                    embedding_dim=16,
                    output_stride=8,
                    pool="gem",
                    objective=ObjectiveConfig(use_projection=True, projection_dim=8),
                )
            )
        ),
        rgb=False,
    )
    mod = EmbeddingLightningModule(
        model_type="embedding",
        backbone_type="unet",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    assert mod.projection is not None
    mod.eval()
    x = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        expected = mod.model(x)["EmbeddingHead"]

    OmegaConf.save(cfg, (src_dir / "training_config.yaml").as_posix())
    _save_full_like_ckpt(mod, src_dir / "best.ckpt")

    out_dir = tmp_path / "emb_st"
    export_safetensors(src_dir, out_dir)

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    pred = Predictor.from_model_paths([out_dir.as_posix()], device="cpu")
    loaded = pred.layer.backend.model
    with torch.no_grad():
        torch.testing.assert_close(loaded(x)["EmbeddingHead"], expected)


def test_export_safetensors_pretrained_vit_100pct_offline_no_pickle(
    tmp_path, monkeypatch
):
    """Pretrained ViT checkpoint exports backbone_config.json and loads offline with no torch.load."""
    pytest.importorskip("transformers")
    from transformers import AutoConfig, AutoImageProcessor, AutoModel, Dinov2Config

    tiny_hf = Dinov2Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=16,
        image_size=64,
        num_channels=3,
    )
    fake_repo = "facebook/dinov3-safetensors-test-fake"
    orig_from_pretrained = AutoConfig.from_pretrained

    def _stub_auto_config(name, *args, **kwargs):
        if str(name) == fake_repo:
            return Dinov2Config.from_dict(tiny_hf.to_dict())
        return orig_from_pretrained(name, *args, **kwargs)

    cfg = _make_cfg(
        BackboneConfig(
            pretrained=PretrainedConfig(
                model_name=fake_repo,
                weights=False,
                in_channels=3,
                output_stride=4,
                max_stride=32,
                image_mean=[0.3, 0.4, 0.5],
                image_std=[0.2, 0.25, 0.3],
            )
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["head", "tail"], output_stride=4
                )
            )
        ),
        rgb=True,
    )
    with monkeypatch.context() as m:
        m.setattr(AutoConfig, "from_pretrained", staticmethod(_stub_auto_config))
        mod = SingleInstanceLightningModule(
            model_type="single_instance",
            backbone_type="pretrained",
            backbone_config=cfg.model_config.backbone_config,
            head_configs=cfg.model_config.head_configs,
            init_weights="default",
        )
    mod.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = mod.model(x)["SingleInstanceConfmapsHead"]

    src_dir = tmp_path / "vit_src"
    src_dir.mkdir()
    mod.model.backbone.save_backbone_config(src_dir / BACKBONE_CONFIG_FILENAME)
    cfg.model_config.backbone_config.pretrained.weights = True
    cfg.model_config.backbone_config.pretrained.image_mean = None
    cfg.model_config.backbone_config.pretrained.image_std = None
    OmegaConf.save(cfg, (src_dir / "training_config.yaml").as_posix())
    _save_full_like_ckpt(mod, src_dir / "best.ckpt")

    out_dir = tmp_path / "vit_st"
    export_safetensors(src_dir, out_dir)
    assert (out_dir / BACKBONE_CONFIG_FILENAME).is_file()
    assert (out_dir / SAFETENSORS_FILENAME).is_file()

    # Enforce 100% offline AND zero torch.load!
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    def _local_only(name, *args, **kwargs):
        assert Path(str(name)).is_file() and kwargs.get("local_files_only") is True
        return orig_from_pretrained(name, *args, **kwargs)

    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(_local_only))
    monkeypatch.setattr(
        AutoImageProcessor,
        "from_pretrained",
        staticmethod(
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network!"))
        ),
    )
    monkeypatch.setattr(
        AutoModel,
        "from_pretrained",
        staticmethod(
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network!"))
        ),
    )

    pred = Predictor.from_model_paths([out_dir.as_posix()], device="cpu")
    loaded = pred.layer.backend.model
    assert loaded.model.backbone.image_mean.flatten().tolist() == pytest.approx(
        [0.3, 0.4, 0.5]
    )
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.model(x)["SingleInstanceConfmapsHead"], expected
        )


def test_export_safetensors_bbox_detr_and_ema_weights(
    config, minimal_instance, tmp_path, monkeypatch
):
    """EMA training checkpoint strips online shadow + optimizer while preserving EMA weights."""
    cfg = config.copy()
    cfg.data_config.train_labels_path = [minimal_instance]
    cfg.data_config.val_labels_path = [minimal_instance]
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.train_steps_per_epoch = 2
    cfg.trainer_config.use_wandb = False
    OmegaConf.update(
        cfg, "trainer_config.ema", {"enabled": True, "decay": 0.5}, force_add=True
    )
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "ema_run"
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.trainer_devices = 1

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    run_dir = Path(tmp_path) / "ema_run"
    ckpt_size = (run_dir / "best.ckpt").stat().st_size

    # Reference predictions from best.ckpt (EMA weights).
    pred_ckpt = Predictor.from_model_paths([run_dir.as_posix()], device="cpu")
    x = torch.rand(1, 1, 96, 96)
    with torch.no_grad():
        expected = pred_ckpt.layer.centered_instance_layer.backend.model.model(x)[
            "CenteredInstanceConfmapsHead"
        ]

    out_dir = tmp_path / "ema_st"
    export_safetensors(run_dir, out_dir)
    st_size = (out_dir / SAFETENSORS_FILENAME).stat().st_size
    # Stripping optimizer states + EMA online shadow makes weights-only much smaller.
    assert st_size < ckpt_size * 0.5

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    pred_st = Predictor.from_model_paths([out_dir.as_posix()], device="cpu")
    with torch.no_grad():
        actual = pred_st.layer.centered_instance_layer.backend.model.model(x)[
            "CenteredInstanceConfmapsHead"
        ]
    torch.testing.assert_close(actual, expected)

    # Also verify bbox_detr (dinov2_windowed) round-trips without torch.load.
    monkeypatch.undo()
    detr_src = tmp_path / "detr_src"
    detr_src.mkdir()
    detr_cfg = _make_cfg(
        BackboneConfig(
            dinov2_windowed=Dinov2WindowedConfig(
                in_channels=3,
                hidden_size=32,
                num_layers=2,
                num_heads=2,
                mlp_ratio=2.0,
                patch_size=16,
                pos_embed_grid=4,
                out_indices=[1, 2],
                num_windows=1,
                window_block_indexes=[],
                weights=None,
            )
        ),
        HeadConfig(
            bbox_detr=BBoxDetrConfig(
                detr=DetrHeadConfig(
                    categories=["mouse"],
                    hidden_dim=32,
                    num_queries=4,
                    group_detr=1,
                    dec_layers=1,
                    sa_nheads=2,
                    ca_nheads=2,
                    dec_n_points=2,
                    dim_feedforward=64,
                    c2f_num_blocks=1,
                )
            )
        ),
        rgb=True,
    )
    detr_mod = BBoxDetrLightningModule(
        model_type="bbox_detr",
        backbone_type="dinov2_windowed",
        backbone_config=detr_cfg.model_config.backbone_config,
        head_configs=detr_cfg.model_config.head_configs,
        init_weights="default",
    )
    detr_mod.eval()
    x_rgb = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        detr_expected = detr_mod.model(x_rgb)["pred_logits"]
    OmegaConf.save(detr_cfg, (detr_src / "training_config.yaml").as_posix())
    _save_full_like_ckpt(detr_mod, detr_src / "best.ckpt")

    detr_st = tmp_path / "detr_st"
    export_safetensors(detr_src, detr_st)
    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    pred_detr = Predictor.from_model_paths([detr_st.as_posix()], device="cpu")
    with torch.no_grad():
        torch.testing.assert_close(
            pred_detr.layer.backend.model.model(x_rgb)["pred_logits"], detr_expected
        )
