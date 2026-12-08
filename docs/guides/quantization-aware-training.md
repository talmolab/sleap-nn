# Quantization-Aware Training (NVFP4)

!!! warning "Experimental"
    `trainer_config.qat` and the NVFP4 export it feeds (`sleap-nn export --precision
    nvfp4`, TensorRT 11 on Blackwell GPUs) may change without a deprecation period.
    The recipe below was worked out on DINOv3 ViT-B `bbox_detr` detectors and
    top-down pose models.

`sleap-nn export --precision nvfp4` runs the linear layers of a plain-ViT encoder as
FP4 GEMMs (see [MXFP8 and NVFP4](export.md#mxfp8-and-nvfp4-blackwell)). Exported
from an ordinary checkpoint, the 4-bit rounding costs accuracy. A short
**quantization-aware fine-tune** recovers most of it: the same layers train with
the engine's rounding in the forward pass, and the weights adapt to it.

## What it does

With `trainer_config.qat` set, every selected `nn.Linear` is swapped for
`NVFP4LinearQAT` (`sleap_nn/training/qat.py`) right after the model is built and
`model_config.init_from` applied, and before distillation, `torch.compile`, the
weight EMA and the optimizer are set up. In the forward pass it quantizes its input
and its weight to NVFP4 and dequantizes them again ("fake quantization"):

- blocks of 16 values along the input dimension, each with an FP8 E4M3 scale;
- values rounded to FP4 E2M1 (`0, 0.5, 1, 1.5, 2, 3, 4, 6`), ties to even;
- an fp32 global scale per tensor: `amax / 2688` (`2688 = 6 x 448`), from the
  weight's absolute maximum for the weight, and from a running activation `amax`
  for the input.

One implementation (`sleap_nn/export/quantization/formats.py`) serves training and
export: the quantized weights are bit for bit the exported TensorRT engine's, and so
are the quantized activations (for the same input) in fp32 training. Under
`16-mixed` / `bf16-mixed` the activations are rounded once more, to the autocast
type, in which the layer's product runs too. The gradient passes straight through the rounding.

Each layer tracks its input's absolute maximum over the whole tensor (every token,
including the class and register tokens of DINOv2 / v3 encoders, whose activations
can be much larger than the patch tokens'): training quantizes with
`max(batch amax, running EMA)`, evaluation with the running maximum, which is also
what gets exported. Every checkpoint stores it (`checkpoint["nvfp4_act_amax"]`), and
`nvfp4_act_amax.json` is written next to the checkpoints (and kept by `sleap-nn
export --format safetensors`). `sleap-nn export --precision nvfp4` reads it from the
checkpoint, else from that file, and takes the per-layer maximum with any
`--calibration` it runs at the export's input size.

The state dict does not change: same keys, same tensors (the statistics are not
module buffers, so the weight EMA, dtype casts and DDP leave them alone; under DDP
each process tracks its own and the maximum over them is saved). A QAT checkpoint therefore loads
into a model built without `qat`, and runs and exports like any other.

## Configuration

```yaml
trainer_config:
  qat:
    format: nvfp4          # the only format
    targets: null          # module-name globs; null = every linear layer of the
                           # plain-ViT encoder (what the exporter quantizes)
    block_size: 16         # TensorRT's NVFP4 block
    amax_ema_decay: 0.98   # running activation-amax EMA
```

`targets` takes `fnmatch` globs on module names (e.g.
`backbone.enc.timm_model.blocks.*.mlp.fc*`); export with the same
`--quant-targets` then.

## Recipe

Fine-tune the trained model briefly, with the quantized layers learning to absorb
the rounding while a copy of the full-precision model keeps the outputs where they
were:

1. **Start from the trained weights:** `model_config.init_from.path` = the
   finished run (its `best.ckpt`).
2. **Distill from the same model** where the model type supports it
   ([Distillation](distillation.md)): `trainer_config.distillation.teacher` = the
   same run, so the fp32 model teaches its NVFP4 copy. (Box distillation does not
   take `bbox_detr` students with keypoints. Without a teacher, init_from + EMA +
   the low learning rate still keep the model close.)
3. **Weight EMA** `trainer_config.ema` with `decay: 0.995`.
4. **A low learning rate**, about `3e-5` (AdamW; `5e-5` for detectors), cosine
   decay, short warmup.
5. **A few epochs.** About 3-4 epochs were enough for DINOv3 ViT-B detectors and
   pose models.
6. Train at the resolutions you will export (multi-scale for detectors exported at
   several sizes), so the saved `amax` covers them; `--calibration` at export adds
   the export size's own range on top.

```yaml
model_config:
  init_from:
    path: models/detector          # the finished full-precision run
trainer_config:
  max_epochs: 3
  optimizer_name: AdamW
  optimizer:
    lr: 3.0e-05
  ema:
    enabled: true
    decay: 0.995
  qat:
    format: nvfp4
```

Then export:

```bash
sleap-nn export models/detector_qat -o exports/det_nvfp4 --format tensorrt \
  --precision nvfp4 --device cuda --calibration labels.val.slp \
  --max-batch-size 32 --opt-batch-size 16 --workspace-size-gb 10
```

## Notes

- QAT runs slower than plain training (two extra quantize / dequantize passes per
  linear layer) and is untested with `trainer_config.compile`.
- QAT refuses gradient checkpointing
  (`backbone_config.pretrained.gradient_checkpointing`): the recomputed forward
  pass would update the activation statistics again and quantize the backward pass
  with another scale than the loss was computed with.
- A training batch whose input to a layer holds inf / NaN (an fp16 overflow under
  `16-mixed`) is left out of that layer's statistics, and a warning says how many
  were; one bad batch does not poison the layer's scale for the rest of the run.
- With distillation stage 2 (the student's own head as teacher), the teacher is a
  plain copy of the model, without the quantizers.
- MXFP8 needs no QAT: its engines track fp16 closely without it.
- Only the selected layers see quantization; attention products, normalizations,
  the patch embedding, decoders and heads stay in full precision, as in the
  engine.
