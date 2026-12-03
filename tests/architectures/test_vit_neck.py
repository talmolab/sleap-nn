"""Unit tests for ViT neck/decoder extensions (SAGE, All-BN, BN folding, detail_s2)."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from sleap_nn.architectures.vit_neck import (
    PEPATCSUUpsample,
    SAGEMultiDepthFusion,
    ViTDetailSkip,
    ViTPoseDecoder,
    fold_conv2d_bn,
    fold_conv_transpose2d_bn,
)
from sleap_nn.config.model_config import PretrainedConfig
from sleap_nn.training.utils import xavier_init_weights


def _randomize_bn(module: nn.Module, seed: int = 0) -> None:
    """Populate every BatchNorm2d in ``module`` with non-trivial eval stats."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.BatchNorm2d):
                c = m.num_features
                m.running_mean.copy_(torch.randn(c, generator=gen) * 0.5)
                m.running_var.copy_(torch.rand(c, generator=gen) * 1.5 + 0.25)
                if m.weight is not None:
                    m.weight.copy_(torch.randn(c, generator=gen) * 0.4 + 1.0)
                if m.bias is not None:
                    m.bias.copy_(torch.randn(c, generator=gen) * 0.3)


def _count_norm_modules(module: nn.Module) -> int:
    """Count BatchNorm2d / GroupNorm / InstanceNorm2d modules in ``module``."""
    return sum(
        1
        for m in module.modules()
        if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d))
    )


def test_sage_multi_depth_fusion_state_dict_keys_and_identity_init():
    """SAGEMultiDepthFusion matches exact 17-key layout and zero-init identity."""
    sage = SAGEMultiDepthFusion(
        in_channels=768,
        num_aux_taps=2,
        bottleneck_channels=64,
        norm_type="batch",
    )
    sd = sage.state_dict()
    expected_keys = {"gates"}
    for i in (0, 1):
        expected_keys.update(
            {
                f"projs.{i}.0.weight",
                f"projs.{i}.1.weight",
                f"projs.{i}.1.bias",
                f"projs.{i}.1.running_mean",
                f"projs.{i}.1.running_var",
                f"projs.{i}.1.num_batches_tracked",
                f"projs.{i}.3.weight",
                f"projs.{i}.3.bias",
            }
        )
    assert len(expected_keys) == 17
    assert set(sd.keys()) == expected_keys
    assert tuple(sd["gates"].shape) == (2,)
    assert tuple(sd["projs.0.0.weight"].shape) == (64, 768, 1, 1)
    assert tuple(sd["projs.0.3.weight"].shape) == (768, 64, 1, 1)

    # Zero-init guarantees exact identity parity at step 0.
    taps = [torch.randn(2, 768, 4, 3) for _ in range(3)]
    sage.eval()
    with torch.no_grad():
        assert torch.equal(sage(taps), taps[-1])

    # Xavier init clobbers convs; reset_identity_init() restores exact identity.
    sage.apply(xavier_init_weights)
    with torch.no_grad():
        sage.gates.fill_(0.5)
        assert not torch.allclose(sage(taps), taps[-1])
    sage.reset_identity_init()
    with torch.no_grad():
        assert torch.equal(sage.gates, torch.zeros(2))
        for proj in sage.projs:
            assert torch.equal(proj[3].weight, torch.zeros_like(proj[3].weight))
            assert torch.equal(proj[3].bias, torch.zeros_like(proj[3].bias))
        assert torch.equal(sage(taps), taps[-1])

    # GroupNorm variant works; unsupported norms and bad args raise.
    sage_gn = SAGEMultiDepthFusion(
        in_channels=32, num_aux_taps=2, bottleneck_channels=16, norm_type="group"
    )
    assert isinstance(sage_gn.projs[0][1], nn.GroupNorm)
    with pytest.raises(ValueError, match="Unknown norm_type"):
        SAGEMultiDepthFusion(in_channels=32, norm_type="derf")
    with pytest.raises(ValueError, match="Expected 3 token taps"):
        sage(taps[:2])


def test_per_submodule_norms_on_decoder_and_detail_skip():
    """PEPATCSUUpsample and ViTDetailSkip support independent batch/group norms."""
    dec_mixed_a = ViTPoseDecoder(
        in_channels=64,
        kind="classic",
        upsample=4,
        channels=32,
        norm_type="batch",
        use_pepa_tcsu=True,
        pepa_tcsu_norm_type="group",
    )
    assert isinstance(dec_mixed_a.stages[0][1], nn.BatchNorm2d)
    assert isinstance(dec_mixed_a.pepa_tcsu.reduce[1], nn.GroupNorm)

    dec_mixed_b = ViTPoseDecoder(
        in_channels=64,
        kind="classic",
        upsample=4,
        channels=32,
        norm_type="group",
        use_pepa_tcsu=True,
        pepa_tcsu_norm_type="batch",
    )
    assert isinstance(dec_mixed_b.stages[0][1], nn.GroupNorm)
    assert isinstance(dec_mixed_b.pepa_tcsu.reduce[1], nn.BatchNorm2d)

    # None inherits norm_type.
    for inherited in ("batch", "group"):
        dec_inh = ViTPoseDecoder(
            in_channels=64,
            kind="classic",
            upsample=4,
            channels=32,
            norm_type=inherited,
            use_pepa_tcsu=True,
            pepa_tcsu_norm_type=None,
        )
        expected_cls = nn.BatchNorm2d if inherited == "batch" else nn.GroupNorm
        assert isinstance(dec_inh.pepa_tcsu.reduce[1], expected_cls)

    with pytest.raises(ValueError, match="pepa_tcsu_norm_type"):
        ViTPoseDecoder(
            in_channels=64,
            use_pepa_tcsu=True,
            pepa_tcsu_norm_type="derf",
        )


@pytest.mark.parametrize("anchor_gate", [False, True])
@pytest.mark.parametrize("use_strip_conv", [False, True])
def test_vit_detail_skip_exposes_stride2_feature(anchor_gate, use_strip_conv):
    """ViTDetailSkip exposes stride-2 stem features without recomputing the stem."""
    skip = ViTDetailSkip(
        in_channels=3,
        out_channels=64,
        mid_channels=64,
        norm_type="batch",
        use_strip_conv=use_strip_conv,
        anchor_gate=anchor_gate,
    ).eval()
    assert skip.stride2_channels == 32
    x = torch.randn(2, 3, 64, 48)
    f_vit = torch.randn(2, 64, 16, 12)
    with torch.no_grad():
        f_skip, detail_s2 = skip.forward_with_stride2(x)
        expected_s2 = skip.stem[2](skip.stem[1](skip.stem[0](x)))
        assert detail_s2.shape == (2, 32, 32, 24)
        assert torch.equal(detail_s2, expected_s2)
        assert torch.equal(f_skip, skip.forward(x))

        fused, detail_s2_fused = skip.fuse_with_stride2(f_vit, x)
        assert torch.equal(detail_s2_fused, expected_s2)
        assert torch.equal(fused, skip.fuse(f_vit, x))


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_fold_conv2d_and_conv_transpose2d_bn_numerical_equivalence(groups, bias):
    """Algebraic folding of Conv2d+BN and ConvTranspose2d+BN matches eval() < 1e-5."""
    torch.manual_seed(42)
    x = torch.randn(2, 16, 8, 6)

    conv = nn.Conv2d(16, 32, kernel_size=3, padding=1, groups=groups, bias=bias)
    bn_c = nn.BatchNorm2d(32)
    _randomize_bn(bn_c, seed=1)
    conv.eval()
    bn_c.eval()
    fused_c = fold_conv2d_bn(conv, bn_c).eval()
    with torch.no_grad():
        ref_c = bn_c(conv(x))
        got_c = fused_c(x)
    assert (ref_c - got_c).abs().max().item() < 1e-5

    deconv = nn.ConvTranspose2d(
        16, 32, kernel_size=4, stride=2, padding=1, groups=groups, bias=bias
    )
    bn_d = nn.BatchNorm2d(32)
    _randomize_bn(bn_d, seed=2)
    deconv.eval()
    bn_d.eval()
    fused_d = fold_conv_transpose2d_bn(deconv, bn_d).eval()
    with torch.no_grad():
        ref_d = bn_d(deconv(x))
        got_d = fused_d(x)
    assert (ref_d - got_d).abs().max().item() < 1e-5


def test_fuse_bn_for_export_all_bn_stack_folds_all_11_bns():
    """All-BN SAGE + PEPA-TCSU + ViTDetailSkip folds all 11 BNs with max_abs < 1e-5."""
    torch.manual_seed(7)
    sage = SAGEMultiDepthFusion(
        in_channels=128, num_aux_taps=2, bottleneck_channels=32, norm_type="batch"
    )
    dec = ViTPoseDecoder(
        in_channels=128,
        kind="classic",
        upsample=4,
        channels=64,
        norm_type="batch",
        upsample_type="deconv",
        use_pepa_tcsu=True,
        pepa_tcsu_norm_type="batch",
    )
    skip = ViTDetailSkip(
        in_channels=3,
        out_channels=64,
        mid_channels=64,
        norm_type="batch",
        use_strip_conv=False,
        anchor_gate=True,
    )

    # Activate all zero-initialized branches so every BN path affects the output.
    with torch.no_grad():
        sage.gates.copy_(torch.tensor([0.6, -0.4]))
        for proj in sage.projs:
            proj[3].weight.normal_(0.0, 0.05)
            proj[3].bias.normal_(0.0, 0.05)
        dec.pepa_tcsu.offset_head.weight.normal_(0.0, 0.05)
        dec.pepa_tcsu.offset_head.bias.normal_(0.0, 0.05)
        dec.pepa_tcsu.gate_head.weight.normal_(0.0, 0.05)
        dec.pepa_tcsu.gate_head.bias.fill_(0.5)
        skip.proj.weight.normal_(0.0, 0.05)
        skip.proj.bias.normal_(0.0, 0.05)
        skip.anchor_gamma.fill_(0.2)

    for idx, mod in enumerate((sage, dec, skip)):
        _randomize_bn(mod, seed=10 + idx)
        mod.eval()

    taps = [torch.randn(2, 128, 4, 3) for _ in range(3)]
    img = torch.randn(2, 3, 64, 48)
    with torch.no_grad():
        out_before, s2_before = skip.fuse_with_stride2(dec(sage(taps)), img)

    n_sage = sage.fuse_bn_for_export()
    n_dec = dec.fuse_bn_for_export()
    n_skip = skip.fuse_bn_for_export()
    assert (n_sage, n_dec, n_skip) == (2, 7, 2)
    assert n_sage + n_dec + n_skip == 11
    assert _count_norm_modules(sage) == 0
    assert _count_norm_modules(dec) == 0
    assert _count_norm_modules(skip) == 0

    with torch.no_grad():
        out_after, s2_after = skip.fuse_with_stride2(dec(sage(taps)), img)

    assert (out_before - out_after).abs().max().item() < 1e-5
    assert (s2_before - s2_after).abs().max().item() < 1e-5
    # Calling again is a clean no-op.
    assert sage.fuse_bn_for_export() == 0
    assert dec.fuse_bn_for_export() == 0
    assert skip.fuse_bn_for_export() == 0


def test_fuse_bn_for_export_classic_sequential_and_strip_conv():
    """Plain classic decoder (layers Sequential) and strip-conv detail skip fold cleanly."""
    torch.manual_seed(11)
    dec = ViTPoseDecoder(
        in_channels=64, kind="classic", upsample=4, channels=32, norm_type="batch"
    )
    skip = ViTDetailSkip(
        in_channels=3,
        out_channels=32,
        mid_channels=32,
        norm_type="batch",
        use_strip_conv=True,
        anchor_gate=False,
    )
    with torch.no_grad():
        skip.proj.weight.normal_(0.0, 0.05)
        skip.proj.bias.normal_(0.0, 0.05)
    _randomize_bn(dec, seed=20)
    _randomize_bn(skip, seed=21)
    dec.eval()
    skip.eval()

    tokens = torch.randn(2, 64, 4, 3)
    img = torch.randn(2, 3, 64, 48)
    with torch.no_grad():
        ref_dec = dec(tokens)
        ref_skip, ref_s2 = skip.forward_with_stride2(img)

    assert dec.fuse_bn_for_export() == 2
    assert skip.fuse_bn_for_export() == 4
    assert _count_norm_modules(dec) == 0
    assert _count_norm_modules(skip) == 0

    with torch.no_grad():
        got_dec = dec(tokens)
        got_skip, got_s2 = skip.forward_with_stride2(img)
    assert (ref_dec - got_dec).abs().max().item() < 1e-5
    assert (ref_skip - got_skip).abs().max().item() < 1e-5
    assert (ref_s2 - got_s2).abs().max().item() < 1e-5


def test_pepa_tcsu_standalone_fuse_bn_for_export():
    """PEPATCSUUpsample.fuse_bn_for_export folds all 5 internal BatchNorm2d layers."""
    torch.manual_seed(3)
    pepa = PEPATCSUUpsample(channels=32, norm_type="batch", mid_channels=16)
    with torch.no_grad():
        pepa.offset_head.weight.normal_(0.0, 0.05)
        pepa.gate_head.weight.normal_(0.0, 0.05)
        pepa.gate_head.bias.fill_(0.0)
    _randomize_bn(pepa, seed=30)
    pepa.eval()
    x_low = torch.randn(2, 32, 4, 3)
    x_up = torch.randn(2, 32, 8, 6)
    with torch.no_grad():
        ref = pepa(x_low, x_up)
    assert pepa.fuse_bn_for_export() == 5
    assert _count_norm_modules(pepa) == 0
    with torch.no_grad():
        got = pepa(x_low, x_up)
    assert (ref - got).abs().max().item() < 1e-5


def test_pretrained_config_new_fields_and_validators():
    """PretrainedConfig exposes SAGE and per-submodule norm fields with validation."""
    default_cfg = OmegaConf.structured(PretrainedConfig())
    assert default_cfg.vit_decoder_pepa_tcsu_norm is None
    assert default_cfg.vit_detail_skip_norm is None
    assert default_cfg.vit_sage_layers is None
    assert default_cfg.vit_sage_bottleneck == 64
    assert default_cfg.vit_sage_norm == "batch"

    valid = OmegaConf.structured(
        PretrainedConfig(
            vit_decoder_pepa_tcsu_norm="batch",
            vit_detail_skip_norm="group",
            vit_sage_layers=[3, 6, 9],
            vit_sage_bottleneck=64,
            vit_sage_norm="group",
        )
    )
    assert list(valid.vit_sage_layers) == [3, 6, 9]
    assert valid.vit_decoder_pepa_tcsu_norm == "batch"
    assert valid.vit_detail_skip_norm == "group"

    with pytest.raises(ValueError):
        PretrainedConfig(vit_sage_norm="derf")
    with pytest.raises(ValueError):
        PretrainedConfig(vit_decoder_pepa_tcsu_norm="derf")
    with pytest.raises(ValueError):
        PretrainedConfig(vit_detail_skip_norm="derf")
    with pytest.raises(ValueError):
        PretrainedConfig(vit_sage_bottleneck=0)
