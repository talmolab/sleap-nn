"""Tests for offline checkpoint loading, backbone_config.json, and skipping upstream downloads."""

import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch

from sleap_nn.config.get_config import get_trainer_config
from sleap_nn.config.model_config import (
    BackboneConfig,
    BBoxDetrConfig,
    ConvNextConfig,
    DetrHeadConfig,
    Dinov2WindowedConfig,
    HeadConfig,
    ModelConfig,
    PretrainedConfig,
    SingleInstanceConfMapsConfig,
    SingleInstanceConfig,
    SwinTConfig,
)
from sleap_nn.config.training_job_config import TrainingJobConfig
from sleap_nn.config.utils import (
    BACKBONE_CONFIG_FILENAME,
    backbone_config_for_checkpoint_load,
)
from sleap_nn.export.cli import _load_lightning_model
from sleap_nn.export.utils import resolve_backbone_source
from sleap_nn.inference.predictor import Predictor
from sleap_nn.training.distillation import load_teacher_model
from sleap_nn.training.lightning_modules import (
    BBoxDetrLightningModule,
    SingleInstanceLightningModule,
)
from sleap_nn.training.model_trainer import ModelTrainer


def _make_base_cfg(backbone_cfg: BackboneConfig, head_cfg: HeadConfig):
    """Build a minimal valid TrainingJobConfig OmegaConf for test checkpoints."""
    cfg = TrainingJobConfig(
        model_config=ModelConfig(
            init_weights="default",
            backbone_config=backbone_cfg,
            head_configs=head_cfg,
        ),
        trainer_config=get_trainer_config(max_epochs=1),
    ).to_sleap_nn_cfg()
    cfg.data_config.preprocessing.ensure_rgb = True
    cfg.data_config.preprocessing.ensure_grayscale = False
    cfg.data_config.preprocessing.max_height = 64
    cfg.data_config.preprocessing.max_width = 64
    cfg.data_config.skeletons = [
        {
            "name": "sk",
            "nodes": [{"name": "a"}, {"name": "b"}],
            "edges": [{"source": {"name": "a"}, "destination": {"name": "b"}}],
            "symmetries": [],
        }
    ]
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def _save_minimal_ckpt(module: torch.nn.Module, ckpt_path: Path) -> None:
    """Save a minimal Lightning-compatible checkpoint."""
    import lightning

    torch.save(
        {
            "state_dict": module.state_dict(),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 1,
            "global_step": 1,
        },
        ckpt_path.as_posix(),
    )


class TestBackboneConfigForCheckpointLoad:
    """Unit tests for backbone_config_for_checkpoint_load()."""

    def test_strips_weights_without_mutating_caller_config(self, tmp_path):
        """Copy clears upstream weights and attaches local backbone_config.json."""
        cfg = _make_base_cfg(
            BackboneConfig(
                pretrained=PretrainedConfig(
                    model_name="facebook/dinov3-vits16-pretrain-lvd1689m",
                    weights=True,
                )
            ),
            HeadConfig(
                single_instance=SingleInstanceConfig(
                    confmaps=SingleInstanceConfMapsConfig(
                        part_names=["a", "b"], output_stride=4
                    )
                )
            ),
        )
        local_json = tmp_path / BACKBONE_CONFIG_FILENAME
        local_json.write_text('{"model_type": "vit"}')

        stripped = backbone_config_for_checkpoint_load(
            cfg.model_config.backbone_config, "pretrained", ckpt_dir=tmp_path
        )
        assert stripped.pretrained.weights is False
        assert stripped.pretrained._skip_image_processor is True
        assert stripped.pretrained._hf_config_path == local_json.as_posix()

        # Original config is untouched so export metadata still records source.
        assert cfg.model_config.backbone_config.pretrained.weights is True
        assert (
            resolve_backbone_source(cfg)
            == "hf:facebook/dinov3-vits16-pretrain-lvd1689m"
        )

    def test_strips_convnext_swint_and_dinov2_windowed(self):
        """Clears torchvision pre_trained_weights and dinov2_windowed weights."""
        conv_cfg = OmegaConf.structured(
            BackboneConfig(
                convnext=ConvNextConfig(pre_trained_weights="ConvNeXt_Tiny_Weights")
            )
        )
        conv_stripped = backbone_config_for_checkpoint_load(conv_cfg, "convnext")
        assert conv_stripped.convnext.pre_trained_weights is None
        assert conv_cfg.convnext.pre_trained_weights == "ConvNeXt_Tiny_Weights"

        swin_cfg = OmegaConf.structured(
            BackboneConfig(swint=SwinTConfig(pre_trained_weights="Swin_T_Weights"))
        )
        swin_stripped = backbone_config_for_checkpoint_load(swin_cfg, "swint")
        assert swin_stripped.swint.pre_trained_weights is None
        assert swin_cfg.swint.pre_trained_weights == "Swin_T_Weights"

        dino_cfg = OmegaConf.structured(
            BackboneConfig(
                dinov2_windowed=Dinov2WindowedConfig(weights="facebook/dinov2-small")
            )
        )
        dino_stripped = backbone_config_for_checkpoint_load(dino_cfg, "dinov2_windowed")
        assert dino_stripped.dinov2_windowed.weights is None
        assert dino_cfg.dinov2_windowed.weights == "facebook/dinov2-small"


def test_convnext_checkpoint_loads_without_torchvision_download(tmp_path, monkeypatch):
    """Loading a trained ConvNeXt checkpoint never downloads ImageNet weights."""
    cfg = _make_base_cfg(
        BackboneConfig(
            convnext=ConvNextConfig(
                pre_trained_weights=None,
                model_type="tiny",
                arch={"depths": [1, 1, 1, 1], "channels": [16, 32, 64, 128]},
                in_channels=3,
                output_stride=4,
                max_stride=16,
            )
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["a", "b"], output_stride=4
                )
            )
        ),
    )
    mod = SingleInstanceLightningModule(
        model_type="single_instance",
        backbone_type="convnext",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    mod.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = mod.model(x)["SingleInstanceConfmapsHead"]

    # Record pre_trained_weights in saved config as a real training run would.
    cfg.model_config.backbone_config.convnext.pre_trained_weights = (
        "ConvNeXt_Tiny_Weights"
    )
    OmegaConf.save(cfg, (tmp_path / "training_config.yaml").as_posix())
    _save_minimal_ckpt(mod, tmp_path / "best.ckpt")

    # Forbid any torchvision weight download.
    from sleap_nn.training import lightning_modules as lm

    class _NoDownloadWeights:
        class DEFAULT:
            @staticmethod
            def get_state_dict(*args, **kwargs):
                raise AssertionError("Must not download torchvision weights on load!")

    monkeypatch.setitem(lm.MODEL_WEIGHTS, "ConvNeXt_Tiny_Weights", _NoDownloadWeights)

    # 1. Inference loader
    pred = Predictor.from_model_paths([tmp_path.as_posix()], device="cpu")
    loaded_mod = pred.layer.backend.model
    with torch.no_grad():
        actual = loaded_mod.model(x)["SingleInstanceConfmapsHead"]
    torch.testing.assert_close(actual, expected)

    # 2. Export loader
    exp_mod = _load_lightning_model(
        model_type="single_instance",
        backbone_type="convnext",
        cfg=cfg,
        ckpt_path=tmp_path / "best.ckpt",
        device="cpu",
    )
    exp_mod.eval()
    with torch.no_grad():
        actual_exp = exp_mod.model(x)["SingleInstanceConfmapsHead"]
    torch.testing.assert_close(actual_exp, expected)
    # Caller cfg was not mutated.
    assert (
        cfg.model_config.backbone_config.convnext.pre_trained_weights
        == "ConvNeXt_Tiny_Weights"
    )


def test_dinov2_windowed_checkpoint_loads_without_hf_download(tmp_path, monkeypatch):
    """Loading a trained dinov2_windowed bbox_detr checkpoint skips HF download."""
    cfg = _make_base_cfg(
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
    )
    mod = BBoxDetrLightningModule(
        model_type="bbox_detr",
        backbone_type="dinov2_windowed",
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        init_weights="default",
    )
    mod.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = mod.model(x)["pred_logits"]

    cfg.model_config.backbone_config.dinov2_windowed.weights = "facebook/dinov2-small"
    OmegaConf.save(cfg, (tmp_path / "training_config.yaml").as_posix())
    _save_minimal_ckpt(mod, tmp_path / "best.ckpt")

    monkeypatch.setattr(
        "sleap_nn.architectures.detr.dinov2_windowed.load_dinov2_weights",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Must not download DINOv2 weights on checkpoint load!")
        ),
    )

    pred = Predictor.from_model_paths([tmp_path.as_posix()], device="cpu")
    loaded = pred.layer.backend.model
    with torch.no_grad():
        actual = loaded.model(x)["pred_logits"]
    torch.testing.assert_close(actual, expected)

    exp_mod = _load_lightning_model(
        model_type="bbox_detr",
        backbone_type="dinov2_windowed",
        cfg=cfg,
        ckpt_path=tmp_path / "best.ckpt",
        device="cpu",
    )
    exp_mod.eval()
    with torch.no_grad():
        torch.testing.assert_close(exp_mod.model(x)["pred_logits"], expected)


@pytest.mark.parametrize("kind", ["convnextv2", "dinov2_vit", "timm_resnet"])
def test_pretrained_backbone_loads_100pct_offline_with_backbone_config_json(
    tmp_path, monkeypatch, kind
):
    """Saved backbone_config.json enables offline loading for HF/gated/timm models."""
    transformers = pytest.importorskip("transformers")
    from transformers import (
        AutoBackbone,
        AutoConfig,
        AutoImageProcessor,
        AutoModel,
        ConvNextV2Config,
        Dinov2Config,
        TimmWrapperConfig,
        TimmWrapperModel,
    )

    if kind == "convnextv2":
        tiny_hf_cfg = ConvNextV2Config(
            depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 64, 128],
            num_channels=3,
        )
        fake_repo = "facebook/gated-convnextv2-fake"
        max_stride = 32
        output_stride = 4
    elif kind == "dinov2_vit":
        tiny_hf_cfg = Dinov2Config(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=16,
            image_size=64,
            num_channels=3,
        )
        fake_repo = "facebook/dinov3-gated-fake"
        max_stride = 32
        output_stride = 4
    else:
        pytest.importorskip("timm")
        tiny_hf_cfg = TimmWrapperConfig(architecture="resnet18", model_args={})
        fake_repo = "timm/gated-resnet-fake"
        max_stride = 32
        output_stride = 4

    custom_mean = [0.25, 0.5, 0.75]
    custom_std = [0.2, 0.3, 0.4]

    # Build the "trained" model using a stubbed AutoConfig (no network).
    cfg = _make_base_cfg(
        BackboneConfig(
            pretrained=PretrainedConfig(
                model_name=fake_repo,
                weights=False,
                in_channels=3,
                output_stride=output_stride,
                max_stride=max_stride,
                image_mean=custom_mean,
                image_std=custom_std,
            )
        ),
        HeadConfig(
            single_instance=SingleInstanceConfig(
                confmaps=SingleInstanceConfMapsConfig(
                    part_names=["a", "b"], output_stride=output_stride
                )
            )
        ),
    )
    orig_from_pretrained = AutoConfig.from_pretrained

    def _build_only_auto_config(name, *args, **kwargs):
        if str(name) == fake_repo:
            return type(tiny_hf_cfg).from_dict(tiny_hf_cfg.to_dict())
        return orig_from_pretrained(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(AutoConfig, "from_pretrained", staticmethod(_build_only_auto_config))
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

    # Save checkpoint as a real training run with weights=True & null norm stats.
    mod.model.backbone.save_backbone_config(tmp_path / BACKBONE_CONFIG_FILENAME)
    saved_json = json.loads((tmp_path / BACKBONE_CONFIG_FILENAME).read_text())
    assert saved_json["sleap_nn_image_mean"] == pytest.approx(custom_mean)
    assert saved_json["sleap_nn_image_std"] == pytest.approx(custom_std)

    cfg.model_config.backbone_config.pretrained.weights = True
    cfg.model_config.backbone_config.pretrained.image_mean = None
    cfg.model_config.backbone_config.pretrained.image_std = None
    OmegaConf.save(cfg, (tmp_path / "training_config.yaml").as_posix())
    _save_minimal_ckpt(mod, tmp_path / "best.ckpt")

    # Now enforce 100% offline: forbid ANY remote HF/timm/processor call!
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _forbid(*args, **kwargs):
        raise AssertionError(f"Network/from_pretrained forbidden: {args} {kwargs}")

    def _local_only_auto_config(name, *args, **kwargs):
        if not Path(str(name)).is_file():
            raise AssertionError(f"Attempted remote AutoConfig lookup for {name!r}")
        assert kwargs.get("local_files_only") is True
        return orig_from_pretrained(name, *args, **kwargs)

    monkeypatch.setattr(
        AutoConfig, "from_pretrained", staticmethod(_local_only_auto_config)
    )
    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", staticmethod(_forbid))
    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_forbid))
    monkeypatch.setattr(AutoBackbone, "from_pretrained", staticmethod(_forbid))
    monkeypatch.setattr(TimmWrapperModel, "from_pretrained", staticmethod(_forbid))
    for cls_name in ("ConvNextV2Backbone", "Dinov2Model"):
        cls_obj = getattr(transformers, cls_name, None)
        if cls_obj is not None:
            monkeypatch.setattr(cls_obj, "from_pretrained", staticmethod(_forbid))

    # 1. Inference loader
    pred = Predictor.from_model_paths([tmp_path.as_posix()], device="cpu")
    loaded = pred.layer.backend.model
    assert loaded.model.backbone._pretrained_sd is None
    assert loaded.model.backbone.image_mean.flatten().tolist() == pytest.approx(
        custom_mean
    )
    assert loaded.model.backbone.image_std.flatten().tolist() == pytest.approx(
        custom_std
    )
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.model(x)["SingleInstanceConfmapsHead"], expected
        )

    # 2. Export loader
    exp_mod = _load_lightning_model(
        model_type="single_instance",
        backbone_type="pretrained",
        cfg=cfg,
        ckpt_path=tmp_path / "best.ckpt",
        device="cpu",
    )
    exp_mod.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            exp_mod.model(x)["SingleInstanceConfmapsHead"], expected
        )

    # 3. Distillation teacher loader
    teacher, _ = load_teacher_model(tmp_path.as_posix())
    with torch.no_grad():
        torch.testing.assert_close(teacher(x)["SingleInstanceConfmapsHead"], expected)

    # 4. Legacy checkpoint compatibility (no backbone_config.json): still skips
    #    weight downloads AND skips AutoImageProcessor.from_pretrained, while
    #    restoring trained image_mean/image_std buffers from best.ckpt!
    (tmp_path / BACKBONE_CONFIG_FILENAME).unlink()
    monkeypatch.setattr(
        AutoConfig, "from_pretrained", staticmethod(_build_only_auto_config)
    )
    pred_legacy = Predictor.from_model_paths([tmp_path.as_posix()], device="cpu")
    legacy_mod = pred_legacy.layer.backend.model
    assert legacy_mod.model.backbone.image_mean.flatten().tolist() == pytest.approx(
        custom_mean
    )
    assert legacy_mod.model.backbone.image_std.flatten().tolist() == pytest.approx(
        custom_std
    )
    with torch.no_grad():
        torch.testing.assert_close(
            legacy_mod.model(x)["SingleInstanceConfmapsHead"], expected
        )


def test_model_trainer_writes_backbone_config_json(
    config, minimal_instance, tmp_path, monkeypatch
):
    """Training a pretrained backbone saves backbone_config.json next to training_config.yaml."""
    pytest.importorskip("transformers")
    from transformers import AutoConfig, ConvNextV2Config

    tiny_hf = ConvNextV2Config(
        depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128], num_channels=3
    )
    fake_repo = "facebook/tiny-train-test-fake"
    orig_from_pretrained = AutoConfig.from_pretrained

    def _stub_auto_config(name, *args, **kwargs):
        if str(name) == fake_repo:
            return ConvNextV2Config.from_dict(tiny_hf.to_dict())
        return orig_from_pretrained(name, *args, **kwargs)

    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(_stub_auto_config))

    cfg = config.copy()
    cfg.data_config.train_labels_path = [minimal_instance]
    cfg.data_config.val_labels_path = [minimal_instance]
    cfg.data_config.preprocessing.ensure_rgb = True
    cfg.data_config.preprocessing.ensure_grayscale = False
    cfg.model_config.backbone_config = OmegaConf.structured(
        BackboneConfig(
            pretrained=PretrainedConfig(
                model_name=fake_repo,
                weights=False,
                in_channels=3,
                output_stride=4,
                max_stride=32,
                image_mean=[0.4, 0.45, 0.5],
                image_std=[0.2, 0.25, 0.3],
            )
        )
    )
    cfg.model_config.head_configs.centered_instance.confmaps.output_stride = 4
    cfg.trainer_config.max_epochs = 1
    cfg.trainer_config.train_steps_per_epoch = 1
    cfg.trainer_config.use_wandb = False
    cfg.trainer_config.ckpt_dir = str(tmp_path)
    cfg.trainer_config.run_name = "pretrained_offline_save"
    cfg.trainer_config.save_ckpt = True
    cfg.trainer_config.trainer_accelerator = "cpu"
    cfg.trainer_config.trainer_devices = 1

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()

    run_dir = Path(tmp_path) / "pretrained_offline_save"
    bb_json = run_dir / BACKBONE_CONFIG_FILENAME
    assert bb_json.exists()
    data = json.loads(bb_json.read_text())
    assert data["model_type"] == "convnextv2"
    assert data["sleap_nn_image_mean"] == pytest.approx([0.4, 0.45, 0.5])
    assert data["sleap_nn_image_std"] == pytest.approx([0.2, 0.25, 0.3])
