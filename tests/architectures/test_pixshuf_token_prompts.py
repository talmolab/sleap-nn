"""Pixel-shuffle ViT decoders (``vit_decoder: pixshuf_s4|pixshuf_s4_s8``) and
token-space prompts (``pretrained.prompt_token_space``).

Offline: a tiny random DINOv3 (timm) config is written locally; a saved config of
a DINOv3 ViT-B pose model (tests/assets/model_ckpts) is built on that encoder.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sleap_nn.architectures.model import Model
from sleap_nn.architectures.prompt_adapter import (
    PromptSpec,
    SpatialPromptAdapter,
    TokenSpacePromptAdapter,
)
from sleap_nn.config.model_config import (
    CenteredInstanceConfig,
    CenteredInstanceConfMapsConfig,
    PretrainedConfig,
)
from sleap_nn.architectures.vit_neck import (
    PixelShufflePoseDecoder,
    Stride8DetailStem,
    ViTPoseDecoder,
    fold_all_conv_bn_for_export,
)
from sleap_nn.training.utils import xavier_init_weights
from sleap_nn.training.weight_transfer import transfer_state_dict

pytest.importorskip("transformers")
pytest.importorskip("timm")

PARTS = ["p0", "p1", "p2", "p3"]
#: The four-node layout: points p0..p3 and a line from p0 (else p1-p2) to p3.
SPEC = PromptSpec.build(
    PARTS,
    [[["p0", ["p1", "p2"]], "p3"]],
    neighbors=True,
    symmetrize_pairs=[["p1", "p2"]],
)
HEAD = "CenteredInstanceConfmapsHead"


def _tiny_dinov3_dir(tmp_path: Path) -> str:
    from tests.architectures.test_spatial_prompt_adapter import _tiny_dinov3_dir

    return _tiny_dinov3_dir(tmp_path)


def _model(model_dir: str, **pretrained) -> Model:
    """A tiny DINOv3 ``centered_instance`` model (hidden size 32, patch 16)."""
    cfg = dict(
        source="hf",
        model_name=model_dir,
        weights=False,
        mode="decoder",
        output_stride=4,
        max_stride=16,
        vit_decoder="pixshuf_s4_s8",
        vit_detail_skip_channels=16,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        prompt_channels=10,
    )
    cfg.update(pretrained)
    head = CenteredInstanceConfig(
        confmaps=CenteredInstanceConfMapsConfig(
            part_names=PARTS, sigma=2.0, output_stride=4
        )
    )
    return Model(
        backbone_type="pretrained",
        backbone_config=OmegaConf.structured(PretrainedConfig(**cfg)),
        head_configs=OmegaConf.structured(head),
        model_type="centered_instance",
    )


def _randomize(model: torch.nn.Module, seed: int = 0) -> None:
    """Random weights and BatchNorm statistics everywhere (eval-mode outputs)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)


# --------------------------------------------------------------------------- #
# The decoder modules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("s8", [False, True], ids=["s4", "s4_s8"])
def test_pixshuf_decoder_shapes(s8):
    dec = PixelShufflePoseDecoder(
        in_channels=32,
        mid_channels=24,
        out_channels=16,
        use_s8_stem=s8,
        detail_channels=16,
    ).eval()
    tokens = torch.rand(2, 32, 6, 4)
    image = torch.rand(2, 3, 96, 64)
    out = dec(tokens, image)
    assert out.shape == (2, 16, 24, 16)
    assert dec.head_kernel_size == 1 and dec.out_channels == 16
    assert (dec.detail_stem is not None) == s8
    if s8:
        with pytest.raises(ValueError, match="needs the normalized image"):
            dec(tokens)
    else:
        torch.testing.assert_close(dec(tokens), out, rtol=0, atol=0)


def test_stride8_stem_gate_and_bn_folding():
    stem = Stride8DetailStem(in_channels=3, mid_channels=16, out_channels=8).eval()
    assert stem.stem[0].out_channels == 16  # max(16, 16 // 2)
    _randomize(stem, seed=1)
    with torch.no_grad():
        stem.anchor_gamma.fill_(0.3)
    image, feat = torch.rand(2, 3, 64, 48), torch.rand(2, 8, 8, 6)
    with torch.no_grad():
        before = stem(image, feat)
        gate = torch.sigmoid(stem.anchor_gamma)
        expected = feat + gate * (stem.proj(stem.stem(image)) - feat)
        torch.testing.assert_close(before, expected)
        assert stem.fuse_bn_for_export() == 3
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in stem.modules())
        torch.testing.assert_close(stem(image, feat), before, atol=1e-5, rtol=1e-5)
    stem.reset_zero_init()
    assert stem.anchor_gamma.item() == -3.0


def test_vitpose_decoder_still_refuses_pixshuf_kinds():
    with pytest.raises(ValueError, match="Unknown ViT decoder"):
        ViTPoseDecoder(in_channels=32, kind="pixshuf_s4")


# --------------------------------------------------------------------------- #
# The backbone
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "decoder,channels,mid,out",
    [
        ("pixshuf_s4", 256, 96, 48),
        ("pixshuf_s4_s8", 256, 96, 48),
        ("pixshuf_s4_s8", 64, 64, 32),
        ("pixshuf_s4", 40, 40, 32),
    ],
)
def test_pixshuf_backbone_shapes(tmp_path, decoder, channels, mid, out):
    model = _model(
        _tiny_dinov3_dir(tmp_path), vit_decoder=decoder, vit_decoder_channels=channels
    ).eval()
    bb = model.backbone
    assert isinstance(bb.vit_dec, PixelShufflePoseDecoder)
    assert bb.vit_dec.mid_channels == mid and bb.vit_dec.out_channels == out
    assert (bb.vit_dec.detail_stem is not None) == decoder.endswith("_s8")
    assert bb.max_stride == 16 and bb.head_kernel_size == 1
    assert bb.decoder_stride_to_filters == {4: out}
    assert bb.sage_fusion is None and bb.vit_detail_skip_net is None
    with torch.no_grad():
        feats = bb(torch.rand(2, 3, 96, 64))
        y = model(torch.rand(2, 3, 96, 64))[HEAD]
    assert feats["outputs"][0].shape == (2, out, 24, 16)
    assert feats["strides"] == [4] and feats["last_tap"].shape == (2, 32, 6, 4)
    assert y.shape == (2, 4, 24, 16)


@pytest.mark.parametrize(
    "kw", [{"output_stride": 2}, {"output_stride": 8}, {"token_stride": 8}]
)
def test_pixshuf_needs_output_stride_4_and_token_stride_16(tmp_path, kw):
    with pytest.raises(ValueError, match="needs output_stride 4 and token_stride 16"):
        _model(_tiny_dinov3_dir(tmp_path), **kw)


def test_pixshuf_stem_reads_the_normalized_image(tmp_path):
    bb = _model(_tiny_dinov3_dir(tmp_path)).backbone.eval()
    seen = []
    stem_forward = bb.vit_dec.detail_stem.forward
    bb.vit_dec.detail_stem.forward = lambda image, feat: (
        seen.append(image) or stem_forward(image, feat)
    )
    x = torch.rand(2, 3, 96, 64)
    with torch.no_grad():
        bb(x)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], bb._normalize(x), rtol=0, atol=0)


def test_pixshuf_ignored_knobs_warn(tmp_path):
    from loguru import logger

    msgs = []
    sink = logger.add(lambda m: msgs.append(str(m)), level="INFO")
    try:
        model = _model(
            _tiny_dinov3_dir(tmp_path),
            vit_detail_skip=True,
            vit_sage_layers=[1, 2],
            vit_decoder_channels=64,
        )
    finally:
        logger.remove(sink)
    text = "".join(msgs)
    assert "'vit_detail_skip'" in text and "'vit_sage_layers'" in text
    assert "ignored here" in text
    # Really ignored: one tap (the last layer), no SAGE, no detail skip.
    bb = model.backbone
    assert bb.layers == [2] and bb.sage_fusion is None
    assert bb.vit_detail_skip_net is None
    # The channel knob is used (not reported as ignored) and explained.
    assert "vit_decoder_channels do not apply" not in text
    assert "64 channels at stride 8" in text and "32 at stride 4" in text
    assert "stride-8 image stem 16 wide (vit_detail_skip_channels)" in text


def test_pixshuf_stem_gate_survives_xavier_init(tmp_path):
    model = _model(_tiny_dinov3_dir(tmp_path))
    bb = model.backbone
    with torch.no_grad():
        bb.vit_dec.detail_stem.anchor_gamma.fill_(2.0)
        bb.prompt_adapter.proj.weight.fill_(1.0)
    model.apply(xavier_init_weights)  # what LightningModel does first
    bb.reload_pretrained_weights()  # ...then this
    assert bb.vit_dec.detail_stem.anchor_gamma.item() == -3.0
    assert bb.prompt_adapter.proj.weight.abs().max().item() == 0.0


def test_pixshuf_bn_folding_keeps_eager_outputs(tmp_path):
    model = _model(_tiny_dinov3_dir(tmp_path)).eval()
    _randomize(model.backbone.vit_dec, seed=2)
    _randomize(model.backbone.prompt_adapter, seed=3)
    x, p = torch.rand(2, 3, 96, 64), torch.rand(2, 10, 96, 64)
    with torch.no_grad():
        before = model(x, prompt=p)[HEAD]
        assert model.fuse_bn_for_export() == 3
        after = model(x, prompt=p)[HEAD]
    assert not any(
        isinstance(m, torch.nn.BatchNorm2d) for m in model.backbone.vit_dec.modules()
    )
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)
    # Nothing left to fold.
    assert fold_all_conv_bn_for_export(model.backbone.vit_dec) == 0


# --------------------------------------------------------------------------- #
# Token-space prompts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "decoder,token_space,adapter,kernel",
    [
        ("pixshuf_s4_s8", None, TokenSpacePromptAdapter, (1, 1)),
        ("pixshuf_s4", None, TokenSpacePromptAdapter, (1, 1)),
        ("pixshuf_s4_s8", False, SpatialPromptAdapter, (16, 16)),
        ("classic", None, SpatialPromptAdapter, (16, 16)),
        ("classic", True, TokenSpacePromptAdapter, (1, 1)),
    ],
)
def test_prompt_token_space_auto_and_override(
    tmp_path, decoder, token_space, adapter, kernel
):
    model = _model(
        _tiny_dinov3_dir(tmp_path),
        vit_decoder=decoder,
        vit_decoder_channels=16,
        prompt_token_space=token_space,
    ).eval()
    bb = model.backbone
    assert type(bb.prompt_adapter) is adapter
    assert bb.prompt_token_space == (adapter is TokenSpacePromptAdapter)
    assert tuple(bb.prompt_adapter.proj.weight.shape) == (32, 10) + kernel
    _randomize(bb.prompt_adapter, seed=4)
    x, p = torch.rand(2, 3, 96, 64), torch.rand(2, 10, 96, 64)
    with torch.no_grad():
        assert model(x, prompt=p)[HEAD].shape == (2, 4, 24, 16)


def test_token_adapter_zero_init_identity(tmp_path):
    model = _model(_tiny_dinov3_dir(tmp_path)).eval()
    adapter = model.backbone.prompt_adapter
    assert isinstance(adapter, TokenSpacePromptAdapter)
    assert adapter.proj.weight.abs().max().item() == 0.0
    assert adapter.proj.bias.abs().max().item() == 0.0
    x, p = torch.rand(2, 3, 96, 64), torch.rand(2, 10, 96, 64)
    with torch.no_grad():
        y0 = model(x)[HEAD]
        assert torch.equal(model(x, prompt=p)[HEAD], y0)
        assert torch.equal(model(torch.cat([x, p], dim=1))[HEAD], y0)  # packed


def test_token_adapter_pools_full_resolution_prompts(tmp_path):
    adapter = TokenSpacePromptAdapter(in_channels=10, embed_dim=8, patch_size=16)
    _randomize(adapter, seed=5)
    tok = torch.rand(2, 10, 6, 4)
    full = tok.repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1)
    with torch.no_grad():
        on_grid = adapter(tok)
        torch.testing.assert_close(adapter(tok, token_hw=(6, 4)), on_grid)
        torch.testing.assert_close(adapter(full, token_hw=(6, 4)), on_grid)
        # Any full-resolution prompt: average-pooled per patch, then 1x1.
        rand = torch.rand(2, 10, 96, 64)
        torch.testing.assert_close(
            adapter(rand, token_hw=(6, 4)), adapter.proj(F.avg_pool2d(rand, 16))
        )
        # Sizes that are not a multiple of the grid are resized.
        assert adapter(torch.rand(2, 10, 50, 30), token_hw=(6, 4)).shape[-2:] == (6, 4)

    # Through the backbone: a token-resolution prompt gives the same output.
    model = _model(_tiny_dinov3_dir(tmp_path)).eval()
    _randomize(model.backbone.prompt_adapter, seed=6)
    x = torch.rand(2, 3, 96, 64)
    with torch.no_grad():
        torch.testing.assert_close(
            model(x, prompt=full)[HEAD], model(x, prompt=tok)[HEAD]
        )


def test_token_adapter_pads_a_target_only_prompt():
    adapter = TokenSpacePromptAdapter(in_channels=10, embed_dim=8, patch_size=16)
    _randomize(adapter, seed=7)
    p5 = torch.rand(2, 5, 96, 64)
    p10 = torch.cat([p5, torch.zeros_like(p5)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(
            adapter(p5, token_hw=(6, 4)), adapter(p10, token_hw=(6, 4))
        )
        torch.testing.assert_close(
            adapter(torch.cat([p10, p5], dim=1), token_hw=(6, 4)),
            adapter(p10, token_hw=(6, 4)),
        )


@pytest.mark.parametrize(
    "hw,max_stride", [((96, 64), 16), ((80, 48), 32), ((18, 40), 32)]
)
def test_token_grid_prompt_traced_like_eager(tmp_path, hw, max_stride):
    """A token-grid prompt under tracing is padded to the padded image's token grid.

    Traced graphs pad the image to ``max_stride`` in the graph. A prompt on the
    token grid (``H / 16``) is padded to that image's token grid, not to
    ``max_stride`` (6x4 -> 16x16, then resized by the adapter): the traced model
    with token-grid prompts gives the eager model's outputs for the full-resolution
    prompts they pool from, padded like the export (96x64: no padding; 80x48 with
    max_stride 32: image 96x64, prompt 5x3 -> 6x4; 18x40, which does not tile the
    token grid: image 32x64, prompt 2x3 -> 2x4).
    """
    from torch import nn

    from sleap_nn.architectures.model import padded_like_export

    model = _model(_tiny_dinov3_dir(tmp_path), max_stride=max_stride).eval()
    _randomize(model)
    h, w = hw
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 3, h, w, generator=g)
    full = torch.rand(2, 10, h, w, generator=g)
    gh, gw = -(-h // 16), -(-w // 16)  # cells that hold part of the image
    token = F.avg_pool2d(F.pad(full, (0, gw * 16 - w, 0, gh * 16 - h)), 16)
    with torch.no_grad(), padded_like_export():
        ref = model(x, prompt=full)[HEAD]

    class Confmaps(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, image, prompt):
            return self.model(image, prompt=prompt)[HEAD]

    with torch.no_grad():
        traced = torch.jit.trace(Confmaps(), (x, token), check_trace=False)
        got = traced(x, token)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)


def test_prompt_kernel_warm_start_between_image_and_token_space(tmp_path):
    model_dir = _tiny_dinov3_dir(tmp_path)
    spatial = _model(model_dir, prompt_token_space=False).eval()
    _randomize(spatial, seed=8)
    token = _model(model_dir).eval()
    report = transfer_state_dict(token, spatial.state_dict(), source="spatial")
    key = "backbone.prompt_adapter.proj.weight"
    assert key in report.resized and not report.skipped
    torch.testing.assert_close(
        token.state_dict()[key],
        spatial.state_dict()[key].sum(dim=(-2, -1), keepdim=True),
    )
    # Equal outputs for prompts that are constant within each 16x16 patch.
    x = torch.rand(2, 3, 96, 64)
    tok = torch.rand(2, 10, 6, 4)
    full = tok.repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(
            token(x, prompt=full)[HEAD],
            spatial(x, prompt=full)[HEAD],
            atol=1e-5,
            rtol=1e-4,
        )

    # Token -> image space spreads the kernel: equal for every prompt.
    back = _model(model_dir, prompt_token_space=False).eval()
    report = transfer_state_dict(back, token.state_dict(), source="token")
    assert key in report.resized and not report.skipped
    rand = torch.rand(2, 10, 96, 64)
    with torch.no_grad():
        torch.testing.assert_close(
            back(x, prompt=rand)[HEAD],
            token(x, prompt=rand)[HEAD],
            atol=1e-5,
            rtol=1e-4,
        )
    # Strict routes (`interpolate_pos_embed=False`) do not convert.
    report = transfer_state_dict(
        _model(model_dir), spatial.state_dict(), interpolate_pos_embed=False
    )
    assert key in report.skipped


# --------------------------------------------------------------------------- #
# A saved config of a DINOv3 ViT-B pose model with this decoder and prompts
# (tests/assets/model_ckpts/pixshuf_token_prompts: config, the encoder's HF config
# and the names and shapes of its non-encoder tensors; no weights)
# --------------------------------------------------------------------------- #
SAVED = Path(__file__).resolve().parents[1] / "assets/model_ckpts/pixshuf_token_prompts"


def test_saved_config_builds_the_checkpoint_layout(tmp_path):
    """A saved pixshuf / token-prompt config builds its checkpoint's layout.

    The ViT-B encoder is cut to two random blocks (no weights are fetched); every
    tensor outside the encoder has the name and shape recorded for the saved config.
    """
    import json

    import transformers

    from sleap_nn.config.training_job_config import verify_training_cfg
    from sleap_nn.inference.loaders import _load_training_config

    cfg, legacy = _load_training_config(str(SAVED), warn=False)
    assert not legacy
    verify_training_cfg(cfg)
    spec = PromptSpec.from_preprocessing(cfg.data_config.preprocessing)
    assert spec.channels == 10 and spec.edges == SPEC.edges
    assert spec.symmetrize_pairs == SPEC.symmetrize_pairs
    pretrained = cfg.model_config.backbone_config.pretrained
    assert pretrained.vit_decoder == "pixshuf_s4_s8"
    transformers.TimmWrapperConfig(
        architecture="vit_base_patch16_dinov3",
        model_args={"dynamic_img_size": True, "depth": 2},
    ).save_pretrained(tmp_path / "vit_b_2_blocks")
    pretrained.model_name = (tmp_path / "vit_b_2_blocks").as_posix()
    pretrained.weights = False
    model = Model(
        backbone_type="pretrained",
        backbone_config=pretrained,
        head_configs=cfg.model_config.head_configs.centered_instance,
        model_type="centered_instance",
    )
    assert isinstance(model.backbone.prompt_adapter, TokenSpacePromptAdapter)
    assert isinstance(model.backbone.vit_dec, PixelShufflePoseDecoder)
    assert model.backbone.vit_dec.detail_stem is not None
    assert tuple(model.backbone.prompt_adapter.proj.weight.shape) == (768, 10, 1, 1)
    # `vit_decoder_channels: 256` (the ViTPose default) means 96 mid channels here.
    assert pretrained.vit_decoder_channels == 256
    up1 = model.backbone.vit_dec.up1[0].weight  # before PixelShuffle(2)
    assert tuple(up1.shape) == (96 * 4, 768, 1, 1)
    want = json.loads((SAVED / "state_dict_shapes.json").read_text())
    got = {
        k: list(v.shape)
        for k, v in model.state_dict().items()
        if not k.startswith("backbone.enc.")
    }
    assert got == want
