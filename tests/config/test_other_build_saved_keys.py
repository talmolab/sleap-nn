"""Saved configs of other sleap-nn builds.

* ``pretrained.vit_num_heads`` / ``vit_mlp_dim`` (structured pruning, not
  implemented here) are accepted at ``None`` or at the encoder's own value.
* Head options this version does not know raise a clear error instead of the
  head constructor's ``TypeError``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from sleap_nn.architectures.model import Model, get_head
from sleap_nn.config.model_config import (
    CenteredInstanceConfig,
    CenteredInstanceConfMapsConfig,
    PretrainedConfig,
    UNetConfig,
    check_unsupported_keys,
    check_unsupported_saved_keys,
)
from sleap_nn.config.training_job_config import TrainingJobConfig, verify_training_cfg
from sleap_nn.inference.loaders import _load_training_config

transformers = pytest.importorskip("transformers")

PRETRAINED = "model_config.backbone_config.pretrained"
SAVED = Path(__file__).resolve().parents[1] / "assets/model_ckpts/pixshuf_token_prompts"


def _tiny_dinov3_dir(tmp_path: Path) -> str:
    """A tiny timm DINOv3 config: 2 heads, hidden size 32, MLP 128."""
    pytest.importorskip("timm")
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    return _tiny_dinov3_dir(tmp_path)


def test_encoder_dims_of_timm_and_hf_configs(tmp_path):
    from sleap_nn.architectures.pretrained import encoder_dims

    assert encoder_dims(_tiny_dinov3_dir(tmp_path)) == {
        "num_heads": 2,
        "mlp_dim": 128,
        "embed_dim": 32,
    }
    clip = tmp_path / "clip"
    transformers.CLIPVisionConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64
    ).save_pretrained(clip)
    assert encoder_dims(str(clip)) == {"num_heads": 4, "mlp_dim": 64, "embed_dim": 32}
    dinov2 = tmp_path / "dinov2"
    transformers.Dinov2Config(
        hidden_size=48, num_hidden_layers=2, num_attention_heads=3, mlp_ratio=2
    ).save_pretrained(dinov2)
    assert encoder_dims(str(dinov2), hf_config_path=dinov2 / "config.json") == {
        "num_heads": 3,
        "mlp_dim": 96,
        "embed_dim": 48,
    }


def test_encoder_dims_of_swiglu_mlps(tmp_path):
    """Gated MLPs report the width their output projection reads.

    HF DINOv2's SwiGLU narrows ``hidden * mlp_ratio`` (256) to 176; a timm gated MLP
    (``GluMlp``: ``fc1`` 256 wide, ``fc2`` reading 128) reports 128. A saved
    ``vit_mlp_dim`` of that width is accepted.
    """
    pytest.importorskip("timm")
    from sleap_nn.architectures.pretrained import encoder_dims

    dinov2 = tmp_path / "dinov2_swiglu"
    transformers.Dinov2Config(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        mlp_ratio=4,
        use_swiglu_ffn=True,
    ).save_pretrained(dinov2)
    built = transformers.Dinov2Model(transformers.Dinov2Config.from_pretrained(dinov2))
    width = built.encoder.layer[0].mlp.weights_out.in_features
    assert width == 176
    assert encoder_dims(str(dinov2))["mlp_dim"] == width
    timm_glu = tmp_path / "timm_glu"
    transformers.TimmWrapperConfig(
        architecture="vit_base_patch16_dinov3",
        model_args={"embed_dim": 32, "depth": 1, "num_heads": 2, "swiglu_mlp": True},
    ).save_pretrained(timm_glu)
    assert encoder_dims(str(timm_glu))["mlp_dim"] == 128
    leaf = {"model_name": str(timm_glu), "vit_mlp_dim": 128}
    assert check_unsupported_keys(leaf, PRETRAINED) == [f"{PRETRAINED}.vit_mlp_dim"]
    with pytest.raises(ValueError, match=r"encoder's own value \(128\)"):
        check_unsupported_keys({**leaf, "vit_mlp_dim": 256}, PRETRAINED)


def test_pruning_keys_are_accepted_at_the_encoders_own_value(tmp_path):
    model_dir = _tiny_dinov3_dir(tmp_path)

    def cfg(**keys):
        return OmegaConf.create(
            {
                "model_config": {
                    "backbone_config": {"pretrained": {"model_name": model_dir, **keys}}
                }
            }
        )

    own = cfg(vit_num_heads=2, vit_mlp_dim=128)
    assert check_unsupported_saved_keys(own) == [
        f"{PRETRAINED}.vit_num_heads",
        f"{PRETRAINED}.vit_mlp_dim",
    ]
    check_unsupported_saved_keys(own, drop=True)
    assert "vit_num_heads" not in own.model_config.backbone_config.pretrained
    assert check_unsupported_saved_keys(cfg(vit_num_heads=None)) == [
        f"{PRETRAINED}.vit_num_heads"
    ]
    with pytest.raises(ValueError, match=r"encoder's own value \(2\)"):
        check_unsupported_saved_keys(cfg(vit_num_heads=3))
    with pytest.raises(
        ValueError, match=r"vit_mlp_dim: 64.*encoder's own value \(128\)"
    ):
        check_unsupported_saved_keys(cfg(vit_mlp_dim=64))
    # No readable encoder config: refused, saying why.
    leaf = {"model_name": str(tmp_path / "missing"), "vit_num_heads": 2}
    with pytest.raises(ValueError, match="could not be read"):
        check_unsupported_keys(leaf, PRETRAINED)


def _saved_pretrained_config(model_name: str, **pretrained):
    cfg = OmegaConf.structured(TrainingJobConfig())
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = PretrainedConfig(
        model_name=model_name, weights=False, mode="decoder", vit_decoder="pixshuf_s4"
    )
    cfg.model_config.head_configs.centered_instance = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(part_names=["a", "b"], output_stride=4)
    )
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    for k, v in pretrained.items():
        cfg.model_config.backbone_config.pretrained[k] = v
    return cfg


def test_loader_reads_the_folders_backbone_config_offline(tmp_path):
    """The model folder's backbone_config.json decides, even if the id is unknown."""
    shutil.copy(
        Path(_tiny_dinov3_dir(tmp_path)) / "config.json",
        tmp_path / "backbone_config.json",
    )
    cfg = _saved_pretrained_config("timm/not-a-model", vit_num_heads=2)
    OmegaConf.save(cfg, tmp_path / "training_config.yaml")
    loaded, _ = _load_training_config(str(tmp_path))
    assert loaded.model_config.backbone_config.pretrained.vit_num_heads == 2
    cfg.model_config.backbone_config.pretrained.vit_num_heads = 4
    OmegaConf.save(cfg, tmp_path / "training_config.yaml")
    with pytest.raises(ValueError, match=r"encoder's own value \(2\)"):
        _load_training_config(str(tmp_path))


def test_training_accepts_the_encoders_own_head_count(tmp_path):
    cfg = _saved_pretrained_config(
        _tiny_dinov3_dir(tmp_path), vit_num_heads=2, vit_mlp_dim=None
    )
    verified = verify_training_cfg(cfg)
    assert "vit_num_heads" not in verified.model_config.backbone_config.pretrained
    cfg.model_config.backbone_config.pretrained.vit_num_heads = 1
    with pytest.raises(ValueError, match="vit_num_heads"):
        verify_training_cfg(cfg)


def test_unknown_head_keys_raise_a_clear_error():
    head = OmegaConf.create(
        {
            "confmaps": {
                "part_names": ["a", "b"],
                "output_stride": 2,
                "num_datasets": 0,
                "dataset_residual_rank": 0,
            }
        }
    )
    match = (
        r"model_config\.head_configs\.centered_instance\.confmaps.*"
        r"\['num_datasets', 'dataset_residual_rank'\].*upgrading-0\.4\.md"
    )
    with pytest.raises(ValueError, match=match):
        get_head("centered_instance", head)
    unet = OmegaConf.structured(
        UNetConfig(in_channels=1, filters=8, max_stride=8, output_stride=2)
    )
    with pytest.raises(ValueError, match=match):
        Model(
            backbone_type="unet",
            backbone_config=unet,
            head_configs=head,
            model_type="centered_instance",
        )
    del head.confmaps["num_datasets"], head.confmaps["dataset_residual_rank"]
    assert get_head("centered_instance", head)[0].part_names == ["a", "b"]


def test_saved_config_with_the_encoders_own_head_count():
    """A config saved by another sleap-nn build, with `vit_num_heads: 12` and
    `vit_mlp_dim: 3072` (a ViT-B's own values), loads and verifies; the encoder's
    values are read offline from the folder's backbone_config.json, and any other
    value is refused."""
    from sleap_nn.config.utils import load_saved_config

    cfg, legacy = _load_training_config(str(SAVED))
    assert not legacy
    verify_training_cfg(cfg)
    saved = load_saved_config(SAVED / "training_config.yaml")
    found = check_unsupported_saved_keys(saved, ckpt_dir=SAVED)
    assert {f"{PRETRAINED}.vit_num_heads", f"{PRETRAINED}.vit_mlp_dim"} <= set(found)
    saved.model_config.backbone_config.pretrained.vit_num_heads = 8
    with pytest.raises(ValueError, match=r"encoder's own value \(12\)"):
        check_unsupported_saved_keys(saved, ckpt_dir=SAVED)
