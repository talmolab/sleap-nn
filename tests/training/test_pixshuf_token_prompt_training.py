"""A pixel-shuffle ViT pose model with token-space prompts trains end to end.

Runs the real trainer (warp crops, neighbour prompts drawn at crop resolution,
pooled to the token grid by the adapter) for a few CPU steps on a tiny random
DINOv3, then reloads the checkpoint through the inference loader.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("timm")


def test_pixshuf_token_prompt_model_trains_and_reloads(config, tmp_path):
    from sleap_nn.architectures.prompt_adapter import TokenSpacePromptAdapter
    from sleap_nn.architectures.vit_neck import PixelShufflePoseDecoder
    from sleap_nn.inference.loaders import _load_lightning_module
    from sleap_nn.training.lightning_modules import (
        TopDownCenteredInstanceLightningModule,
    )
    from sleap_nn.training.model_trainer import ModelTrainer
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    cfg = config.copy()
    pre = cfg.data_config.preprocessing
    pre.ensure_rgb = True
    pre.crop_size = 64
    pre.crop_mode = "bbox"
    pre.crop_pipeline = "warp"
    pre.prompt_mode = "keypoints_neighbors"
    pre.prompt_nodes = ["A", "B"]
    pre.prompt_sigma = 8.0
    cfg.model_config.backbone_config.unet = None
    cfg.model_config.backbone_config.pretrained = {
        "model_name": _tiny_dinov3_dir(tmp_path),
        "weights": False,
        "mode": "decoder",
        "output_stride": 4,
        "max_stride": 16,
        "vit_decoder": "pixshuf_s4_s8",
        "vit_decoder_channels": 32,
        "vit_detail_skip_channels": 16,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.25, 0.25, 0.25],
        "prompt_channels": 4,  # (2 nodes) x (target + neighbours)
    }
    head = cfg.model_config.head_configs.centered_instance.confmaps
    head.output_stride = 4
    head.anchor_part = None
    head.centroid_method = "bbox_center"
    tc = cfg.trainer_config
    tc.trainer_accelerator = "cpu"
    tc.max_epochs = 1
    tc.min_train_steps_per_epoch = 2
    tc.train_steps_per_epoch = 2
    tc.train_data_loader.batch_size = 2
    tc.optimizer = {"lr": 1e-3}
    tc.save_ckpt = True
    tc.ckpt_dir = str(tmp_path)
    tc.run_name = "pixshuf"

    trainer = ModelTrainer.get_model_trainer_from_config(cfg)
    trainer.train()
    run = tmp_path / "pixshuf"
    assert (run / "best.ckpt").exists()

    module, saved, _ = _load_lightning_module(
        TopDownCenteredInstanceLightningModule,
        str(run),
        model_type="centered_instance",
        device="cpu",
    )
    pretrained = saved.model_config.backbone_config.pretrained
    assert pretrained.vit_decoder == "pixshuf_s4_s8"
    assert pretrained.get("prompt_token_space") is None  # auto: token space
    bb = module.model.backbone
    assert isinstance(bb.vit_dec, PixelShufflePoseDecoder)
    assert isinstance(bb.prompt_adapter, TokenSpacePromptAdapter)
    weight = bb.prompt_adapter.proj.weight
    assert tuple(weight.shape) == (32, 4, 1, 1)
    # Training reached the zero-initialized adapter through the pooled prompts.
    assert weight.abs().max().item() > 0.0
    with torch.no_grad():
        out = module.model.eval()(
            torch.rand(2, 3, 64, 64), prompt=torch.rand(2, 4, 64, 64)
        )
    assert out["CenteredInstanceConfmapsHead"].shape == (2, 2, 16, 16)
