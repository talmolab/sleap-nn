# Inference Performance

Tune `sleap-nn` inference for throughput on GPUs. Numbers in this doc come
from a benchmark on an **NVIDIA A40 (sm_86, CUDA 12.8, torch 2.9.1)** using
the project's standard test fixtures. Treat them as **relative speedups**,
not absolute ceilings — your numbers will scale with backbone size, video
resolution, and GPU class.

The numbers come from an internal benchmark run; the script is not part of the
repository. Time your own setup (see [When to re-benchmark](#when-to-re-benchmark)).

---

## TL;DR

!!! success "Recommended defaults"
    ```bash
    sleap-nn predict -i video.mp4 -m models/my_model/ \
        --device cuda \
        --batch_size 4
    ```

    - **`--device cuda`** — the flag that matters most for large videos.
    - **`--batch_size 4`** is a good starting point; raise to 8 / 16 if
      VRAM allows.
    - **For speed on an NVIDIA GPU, add
      `--precision fp16 --memory_format channels_last`.** The default is
      strict fp32. Together, the two options ran a top-down pair of trained
      checkpoints 1.9× faster. Results change slightly, so check the
      accuracy on your own data (see
      [Recommended speed setting](#recommended-speed-setting-fp16-channels-last)).
    - **`torch.compile`** (`use_compile=True` on
      `Predictor.from_model_paths`, Python-only) ran a top-down pair
      1.4-1.9× faster on an RTX 6000 Ada, but compiling took ~30 s — only
      worth it on long videos (see [`torch.compile`](#torchcompile)).
    - **`paf_workers=0`** is the right default. Workers are a net loss
      for typical bottom-up workloads at fixture-checkpoint scale.
    - **Batches go to the GPU first** (`--upload_batches`, on by default
      with a CUDA device), so resizing and top-down cropping don't hold up
      the GPU: 2-3× on a top-down pair (see
      [Batches on the GPU](#batches-on-the-gpu-upload_batches)).
    - **Either option also works alone**: fp16 ran UNets ~1.5× faster on an
      A40 ([Reduced precision](#reduced-precision-precision)), and
      channels-last roughly doubled a top-down pair's speed on an A100
      without changing its accuracy
      ([Channels-last](#channels-last-memory_format)).

---

## Backbone-level throughput

Forward-pass latency measured on the A40 at `batch_size=4`,
`(B, 1, C, H, W)` input shape. Numbers are per-call (ms / batch).

| Model type | Eager | `torch.compile` | FP16 autocast | `fuse_layers` |
|---|---:|---:|---:|---:|
| `single_instance` | 1.20 ms | 0.93 ms (**1.29×**) | 0.84 ms (**1.43×**) | 1.20 ms (1.00×) |
| `centroid` | 2.48 ms | 1.96 ms (**1.27×**) | 1.61 ms (**1.54×**) | 2.48 ms (1.00×) |
| `bottomup` | 3.59 ms | 2.94 ms (**1.22×**) | 2.32 ms (**1.55×**) | 3.59 ms (1.00×) |
| `multi_class_bottomup` | 1.86 ms | 1.70 ms (1.10×) | 1.62 ms (1.15×) | 1.85 ms (1.01×) |

Headline observations:

- **FP16 wins across the board on UNet-based heads** — 1.43× to 1.55× on
  the three core model types at batch size 4. Results differ slightly
  from fp32, so check them on your own model first (see
  [Reduced precision](#reduced-precision-precision)).
- **`torch.compile` is consistently positive but adds a one-time
  compilation cost** (0.5–3 s per model). Long videos amortize that
  easily; short clips don't.
- **`fuse_layers` is a no-op** (1.00×) on these UNets. The shipped
  default (`use_fp16=False, use_compile=False, fuse_layers=False`) is
  fine for cold-start; revisit `fuse_layers` only if you've profiled
  Conv-BN fusion specifically helping your backbone.

---

## End-to-end throughput

Full `Predictor.predict_streaming(VideoProvider(small_robot.mp4))` on the
same A40, eager only, no opt-ins. Includes preprocessing, model forward,
postprocessing, and (for top-down) the second-stage centered-instance
inference.

| Model type | Frames | Wall time | fps | ms / frame |
|---|---:|---:|---:|---:|
| `single_instance` | 100 | 0.44 s | **228** | 4.4 |
| `centroid_only` | 100 | 0.43 s | **231** | 4.3 |
| `topdown` | 100 | 1.05 s | **95** | 10.5 |
| `bottomup` | 100 | 0.73 s | **137** | 7.3 |

!!! note "About these numbers"
    `small_robot.mp4` is a small 320×560 video and the fixture
    checkpoints are minimal UNets (~1-3 MB ckpts). On a production-sized
    backbone (deeper UNet / ConvNext / SwinT), absolute fps drops but
    relative speedups from FP16 + `torch.compile` are larger.

---

## Per-flag deep dive

### Recommended speed setting: fp16 + channels-last

```bash
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --device cuda --batch_size 16 --precision fp16 --memory_format channels_last
```

From Python: `precision="fp16", memory_format="channels_last"`. This is for trained
checkpoints on an NVIDIA GPU. Models with a ViT backbone have not been checked in fp16
(see [Reduced precision](#reduced-precision-precision)).

Neither option is on by default: the default stays strict fp32 because both change the
results slightly. Before relying on them, check the accuracy on your own data.

| Setting | fps | Speed vs fp32 | Median keypoint shift | Keypoints moved > 1 px | Frames with a different number of animals |
|---|---:|---:|---:|---:|---:|
| fp32 (default) | 244 | 1.00× | – | – | – |
| channels-last | 303 | 1.24× | 0.05 px | 1.0% | 1 of 3,000 |
| bf16 | 351 | 1.43× | 0.61 px | 21.6% | 6 of 3,000 |
| fp16 | 372 | 1.52× | 0.10 px | 1.4% | 2 of 3,000 |
| bf16 + channels-last | 470 | 1.92× | 0.61 px | 21.8% | 5 of 3,000 |
| **fp16 + channels-last** | **464** | **1.90×** | **0.10 px** | **1.5%** | **2 of 3,000** |
| fp16 + channels-last + [`torch.compile`](#torchcompile) | 655 | 2.68× | 0.09 px | 1.4% | 2 of 3,000 |

Measured on an **RTX PRO 6000 Blackwell** (torch 2.9.1+cu130) with a box detector
(MobileNetV4 backbone) and a prompted UNet pose model: 3,000 frames of a 1280×1024
grayscale video, 3 animals per frame, batch 16, median of 4 runs. The speed includes
decoding the video but not loading the models or saving, and not the 64 s that compiling
took. The last three columns compare predictions with fp32's. They show how close a
setting is to fp32, not how accurate it is. Keypoint shifts are over the frames where both
found the same number of animals in the same order (at least 97.8% of frames).

### Reduced precision (`precision`)

`sleap-nn predict --precision fp16` or `--precision bf16` (or
`precision="fp16"` on `Predictor.from_model_paths` /
`sleap_nn.inference.predict`) runs the forward pass of every model in the
composition (both models of a top-down pair, a part model, ...) under
`torch.autocast` with that dtype. The weights stay fp32 and the outputs are
cast back to fp32 before peak finding. The default, `32`, is strict fp32.

```bash
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --device cuda --batch_size 16 --memory_format channels_last --precision fp16
```

- **CUDA only.** On CPU and MPS the models run in fp32 as without the option,
  and a warning says so (on MPS the half-precision kernels exist but tensor
  cores don't, so there would be no speedup).
- **Results differ slightly from fp32.** See the note below; check the
  accuracy on your own data before relying on it.
- **It needs a large enough batch.** On the A40 above, fp16 ran the
  single-instance UNet at 0.65× the fp32 speed at batch size 1 and 1.5× at
  batch size 16: at small batches the tensor cores aren't saturated.
- **`bf16`** keeps fp32's range with fewer significant bits, and needs an
  Ampere or newer NVIDIA GPU. It is what a model trained with
  `trainer_config.precision: bf16-mixed` was validated under.
- **Trained checkpoints only.** An exported ONNX/TensorRT model keeps the
  precision it was exported with (`sleap-nn export --precision`), so `predict`
  refuses `--precision bf16` / `fp16` when no model is a checkpoint. In a
  pipeline that mixes checkpoints with network-only exports, the checkpoints
  run under it and a warning says how many models are exported. It is also
  refused for tracking-only runs, `--mask_backend` and `embedding` (re-ID)
  models, and `track` does not have it.

On the fixture models the confidence maps differ from fp32 by up
to ~4e-3 and the keypoints by at most 0.001 px. Always check your own
checkpoint before relying on reduced precision. A run with `bf16` or
`fp16` on CUDA records it in the output file's provenance
(`autocast_precision`); fp32 runs have no such key. ViT backbones have
not been checked in fp16 (`sleap-nn export` warns about fp16 for them);
prefer `bf16` there.

**Encoder only (experimental).** `--precision bf16-encoder` or `fp16-encoder`
(`precision="bf16-encoder"` from Python) runs only each model's encoder under
autocast; its outputs are cast to fp32 and every layer after it runs in fp32: the
decoder and heads, and for a `bbox_detr` detector the whole DETR head (projector,
transformer decoder, box and score heads). The encoder is the whole backbone of a
`bbox_detr` detector; the stem and down-sampling blocks of a UNet; the ConvNeXt
or Swin encoder; and the pretrained encoder (timm or HuggingFace, CNN or ViT,
with its tap norms) of a `pretrained` backbone. Use it when the backbone dominates
the cost and the heads are sensitive to reduced precision. The same rules as above
apply (CUDA only, trained checkpoints only; exported models in a mixed run keep
their own precision, with a warning); the output file records it as
`autocast_precision: bf16-encoder`. The request belongs to the thread that runs
the model: models run in other threads meanwhile are unaffected, and one thread at
a time can run encoder-only precision (a second thread's call raises until the
first returns).

| Reason to enable | Reason to skip |
|---|---|
| Long videos on CUDA at batch size 4 and up | CPU / Mac (MPS): no effect |
| VRAM-constrained: half-precision activations take half the memory | Results must match earlier fp32 runs |
| | Small batches (it can be slower at batch size 1) |

### `torch.compile`

`torch.compile` has no command-line option. `use_compile=True` on
`Predictor.from_model_paths` compiles every model in the composition (both
models of a top-down pair) with `torch.compile`, mode `reduce-overhead` (CUDA
graphs), `dynamic=False`. Not on MPS. It is refused together with an
encoder-only precision (`bf16-encoder` or `fp16-encoder`).

```python
predictor = Predictor.from_model_paths(
    ["models/centroid/", "models/centered_instance/"],
    device="cuda",
    max_instances=5,     # top-down: lets the instance model compile once
    use_compile=True,
)
```

On a built backend, `backend.use_compile = True` (and
`backend.compile_mode = ...`) compile it right away. A top-down predictor has
two models (`predictor.layer.centroid_layer` and
`predictor.layer.centered_instance_layer`), and a tiled model runs its inner
layer's backend. This helper turns compiling on for every backend of a
trained-checkpoint predictor; its precision and memory format stay as they
are, since nothing is rebuilt:

```python
from sleap_nn.inference import Predictor


def use_compiled_backends(predictor):
    """Turn on torch.compile for every model backend of `predictor`."""
    layer = predictor.layer
    stages = [
        getattr(layer, name)
        for name in ("centroid_layer", "centered_instance_layer")
        if hasattr(layer, name)
    ] or [layer]  # top-down has two stages; other model types have one
    for stage in stages:
        stage = getattr(stage, "inner", stage)  # tiled layers run `.inner.backend`
        stage.backend.use_compile = True


predictor = Predictor.from_model_paths(["models/my_model/"], device="cuda")
use_compiled_backends(predictor)
```

This is for models loaded from trained checkpoints. `torch.compile` does not
reach inside an exported (ONNX/TensorRT) model: `from_model_paths(use_compile=True)`
leaves exported models as they are, with a warning.

The models are compiled for fixed input shapes, so the backend pads every
batch with zeros to the largest batch it has seen and cuts the outputs back
to the real batch before peak finding: the pad samples never become
instances. A top-down pair sends the centered-instance model one crop per
animal found, a number that changes from batch to batch. The top-down
layer therefore reserves one crop per centroid slot (`batch_size ×
max_instances`) up front, and the instance model compiles once for the
whole run. A video's last, smaller batch is padded too, instead of
compiling again. Without `max_instances` the crops are padded to the
batch size times the most animals found in one frame so far (centroids,
or boxes from a box detector), so the instance model compiles again each
time that maximum rises. In the fp32 run below without
`max_instances`, it compiled twice (the second time when a frame first
held 6 detections) and then ran at 628 fps, against 709 with
`max_instances=5`: the crops were padded to 6 per frame instead of 5.

Measured on an **RTX 6000 Ada** (Windows, torch 2.14.1+cu130, Triton
3.8), same top-down pair as below, 3,600 frames of a 1280×1024 video with
5 animals, `max_instances=5`, batches already on the GPU. "Steady state"
is a second pass over the frames in the same process; the first pass
includes compiling:

| | eager fps | compiled, steady state | compiled, first pass | compiles |
|---|---:|---:|---:|---:|
| fp32, batch 16 | 370 | 709 | 107 | 1 per model |
| fp16 + channels-last, batch 64 | 997 | 1410 | 108 | 1 per model |
| fp32 TF32 off, batch 16 | 321 | 400 | 95 | 1 per model |

Compiling both models took ~29 s the first time (the first batch), and
2 s in a later process with the same compile cache (inductor caches
compiled kernels on disk). So with a cold cache, compiling paid off after
about 22,000 frames in fp32 and 100,000 frames in fp16 + channels-last.

!!! note "Before padding"
    Before batches were padded, the instance model compiled again for
    every new crop count. In the fp32 run above the crop count took 12
    different values (64-80), so it compiled 8 times (about 18 s each)
    before reaching torch's recompile limit; from then on, new counts ran
    uncompiled. The first pass ran at
    24 fps (fp32) and 29 fps (fp16 + channels-last).

**It changes results slightly.** Compiled kernels round differently from
eager ones. Same frames, compared with eager at the same precision: the
same animals were found in every case, and

| | keypoints moved > 1 px | keypoints bit-identical |
|---|---:|---:|
| fp32 TF32 off | 1 of 213,653 | 86% |
| fp32 (TF32 convolutions, PyTorch's default) | 0.37% | < 0.1% |
| fp16 + channels-last | 0.65% (and 3 keypoints found by one only) | < 0.1% |

For scale, turning TF32 off in eager moves 0.29% of keypoints by more than
1 px. The median keypoint moved 0.002 px. Padding alone (eager, every
batch padded) changes much less: with TF32 off no keypoint moved by more
than 0.0001 px; with TF32 on 11 keypoints (0.005%), and in fp16 80
(0.04%), moved by more than 1 px (a different batch size can run
different cuDNN kernels).

| Reason to enable | Reason to skip |
|---|---|
| Long videos, or several in one process (the compiled model is reused) | Short clips: compiling takes longer than it saves |
| A warm compile cache (same machine, same models) | Results must match eager bit for bit |

!!! warning "Static shapes"
    `dynamic=False` (not configurable) locks the compiled graph to one
    input shape. The batch dimension is padded (above), but a new frame
    size still recompiles. Frames of one video share a size, and setting
    `max_height` / `max_width` in the training config pads every frame to
    one size.

### Batches on the GPU (`upload_batches`)

With a CUDA device, each `uint8` batch from the provider is copied to the GPU the
(first) model runs on, before `layer.predict`. Without that the layer gets a numpy
batch, and the sizematcher, input scaling and top-down crop extraction run on the
CPU; only the networks run on the GPU.

The option is `upload_batches` on `Predictor.from_model_paths`,
`sleap_nn.inference.predict` and `sleap_nn.inference.open_stream`, and
`--upload_batches` / `--no-upload_batches` on `sleap-nn predict`:

| Python | Command line | Frames are uploaded |
|---|---|---|
| `None` or `"auto"` (default) | neither flag | with a CUDA device, if the batch takes at most 1/32 of the free GPU memory |
| `True` | `--upload_batches` | with a CUDA device, whatever the batch size (without one: no effect, with a warning) |
| `False` | `--no-upload_batches` | never |

The memory check keeps the default from running a job out of GPU memory: the resize
needs about 10 times the batch for a moment (as float32), and the uploaded frames stay
on the GPU while the networks run. A batch of 16 4K color frames (400 MB) is uploaded
with 13 GB free. Batches that are too large are resized on the CPU, with one line in the
log, and are not decoded into pinned memory (below).

It applies to every pipeline built from model paths in
`sleap-nn predict`: one-stage models, top-down pairs (a centroid model or a box
detector first), and network-only export folders passed as model paths. A
streamed part stage (`--part_streaming`) cuts its crops from the same GPU copy,
and `open_stream` uploads each pushed frame once in the same way.
For a single exported ONNX/TensorRT model directory (`Predictor.from_export_dir`) it is
off unless asked for: most exported graphs take the frames as they are. The legacy
`sleap-nn track` command has no such option.

Measured on an **NVIDIA A100 40 GB** (torch 2.6, sleap-nn 0.3.3) with a
top-down pair (centroid at input scale 0.25, output stride 2;
centered-instance on 320 px crops at scale 0.5, max stride 32, 24
filters), a 1280×1024 5-animal video, batch 16, fp32:

| | resize | crops | networks + peaks | total ms / frame | fps | GPU busy |
|---|---:|---:|---:|---:|---:|---:|
| numpy batch (`upload_batches=False`) | 3.79 | 1.42 | 4.78 | 10.0 | 100 | 38% |
| uint8 batch on the GPU | 0.04 | 0.07 | 4.50 | 4.6 | 226 | 89% |

Same animals found; 90% of keypoints bit-identical. The rest differ
because the GPU's `uint8` resize rounds differently from the CPU's: on an
RTX 6000 Ada, 5–13% of resized pixels came out 1 grey level apart (never
more). A detection near the score threshold can appear or disappear. Use
`--no-upload_batches` for the CPU resize's exact results, for example to compare with
predictions made before 0.4.

**Pinned decoding.** While batches are uploaded, video files are also decoded straight
into page-locked ("pinned") host memory, which the GPU reads directly, so each batch is
copied once less on the CPU. Predictions are the same. It needs sleap-io 0.10.0a2 or
newer (older versions decode as before), and does nothing for other sources (`.slp` with
embedded images, image files, HDF5). It holds up to 4 batches of pinned memory, which
the system can't swap out: about 130 MB for batches of 16 grayscale 1280×1024 frames,
2 GB for 16 4K color frames. On a machine short of memory, turn it off with
`--no-pinned_decode` (Python: `pinned_decode=False`) or lower the batch size.

### Waiting for TensorRT engines (`tensorrt_wait`)

`sleap-nn predict` starts a TensorRT engine and goes on preparing the next step while
the GPU computes, as it does with PyTorch models. The engine runs in order with the
PyTorch operations around it, so predictions are the same as when waiting for it.

`--tensorrt_wait` (Python: `tensorrt_wait=True` on `Predictor.from_model_paths`,
`Predictor.from_export_dir`, `sleap_nn.inference.predict` and
`sleap_nn.inference.open_stream`) waits for every engine to finish instead. Use it to
time the steps of a pipeline, or to see a GPU error at the engine that caused it.

Not waiting made a top-down pair of fp16 engines 6% faster on an RTX PRO 6000
(1280×1024 grayscale video, 3 animals, batch 16).

Code that calls `TensorRTBackend` itself gets its outputs while the engine may still be
running. Using them in PyTorch or reading them (`.cpu()`) needs no change; to time the
call, pass `wait=True` or call `torch.cuda.synchronize()` first.

### Video decoding (`video_plugin`)

`sleap-nn predict --video_plugin pyav` makes PyAV sleap-io's default video plugin
for the run, and restores the previous default afterwards. Without the option,
sleap-io picks the plugin: OpenCV, but PyAV for AV1 video when PyAV is installed.

```bash
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --device cuda --batch_size 16 --video_plugin pyav
```

It applies to a video file and to the videos of a `.slp`, except a video whose plugin
is saved in the `.slp` (`video.backend_metadata["plugin"]`): a plugin named for one
video wins over the default. It does not change how embedded images (`.pkg.slp`) or
image files are read.

From Python, set the default before opening the videos:

```python
import sleap_io as sio

sio.set_default_video_plugin("pyav")  # for videos opened after this
```

PyAV usually decodes faster than OpenCV, and the gap grows with frame size.
The two plugins can decode a few pixels differently (e.g. the chroma of a color
video), so predictions can differ slightly between them; with the same plugin,
predictions are unchanged.

### Channels-last (`memory_format`)

`sleap-nn predict --memory_format channels_last` (or
`memory_format="channels_last"` on `Predictor.from_model_paths` /
`sleap_nn.inference.predict`) stores the weights of every model in the
composition channels-last (both models of a top-down pair, a tiled layer's
inner model, ...). cuDNN's fastest convolution kernels on NVIDIA GPUs use
that layout; with channels-first weights the activations are converted
around every convolution. Trained checkpoints only: exported ONNX/TensorRT
models ignore it, with a warning.

```bash
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --device cuda --batch_size 16 --memory_format channels_last
```

It is also a `TorchBackend` field (`TorchBackend(memory_format=...)`), and
setting it on a built backend converts the model right away.

Same A100 and top-down pair as above, batches on the GPU, fps:

| | default layout | channels-last |
|---|---:|---:|
| fp32, batch 16 | 226 | 493 |
| fp32, batch 64 | 190 | 570 |
| fp32, batch 16, TF32 off | 191 | 251 |

**It changes results slightly.** On Ampere and newer NVIDIA GPUs, PyTorch
lets cuDNN run fp32 convolutions in TF32 by default
(`torch.backends.cudnn.allow_tf32`), so the default layout already uses
TF32, and the channels-last kernels round differently. Over 6,000 frames
(29,322 animals), compared with the default layout:

| | animals not found again | keypoints moved > 1 px | keypoints bit-identical |
|---|---:|---:|---:|
| channels-last | 18 | 3.7% | 0% |
| default layout with TF32 off | 22 | 3.7% | 0% |
| channels-last vs default layout, both TF32 off | 1 | 0.18% | 78% |

So channels-last changes results about as much as turning TF32 off does.
A keypoint that moves by more than 1 px moves by one confidence-map pixel
(about 3.4 px here); the median keypoint moves 0.006 px. Accuracy is the
same: on 100 hand-labelled frames, all four (either layout, TF32 on or
off) had a median error of 3.81–3.83 px and missed the same 8 animals.

There is no bit-identical channels-last mode. With TF32 off it is still
faster than the default layout with TF32 off (251 vs 191 fps) and much
closer to it, but not identical: with TF32 off, even changing the batch
size from 16 to 64 moves 1.8% of keypoints by more than 1 px (no animal
lost). To turn TF32 off, set `torch.backends.cudnn.allow_tf32 = False` in
Python before predicting, or run `NVIDIA_TF32_OVERRIDE=0 sleap-nn predict ...`
(an NVIDIA library setting: same speed as the Python setting, 99% of
keypoints bit-identical to it).

| Reason to enable | Reason to skip |
|---|---|
| NVIDIA GPUs (tensor-core convolutions) | Results must match earlier runs bit for bit |
| | AMD (ROCm): no difference measured |
| | CPU / MPS: not measured |

### `fuse_layers` (Conv-BN fusion)

Disabled by default. The post-PR-26 measurement on every fixture in this
repo shows a 1.00× speedup — i.e., **no measurable benefit on these
UNets**. Conv-BN fusion is valuable when:

- The backbone has many `Conv2d → BatchNorm2d` pairs in series (CARE-style
  decoders, large ConvNexts).
- Inference is so cheap that eager-mode Python overhead dominates.

Neither applies to the shipped sleap-nn UNets. Leave `fuse_layers=False`.

### `paf_workers` (bottom-up CPU grouping pool)

Enables a multi-process pool for the CPU-bound part of bottom-up
inference (PAF grouping after the GPU finishes peak finding and PAF
scoring).

| `paf_workers` | fps on the bench | Notes |
|---:|---:|---|
| **0** | **153** | Inline, no pool. The right default. |
| 2 | 28 | 5× slower — spawn + IPC overhead dominates |
| 4 | 25 | Worse, more workers, more overhead |

!!! warning "Workers help only when CPU grouping is the bottleneck"
    Workers help if:

    - The video is long enough to amortize spawn cost (`>=1000` frames)
    - The GPU stage produces many peaks per frame (dense scenes,
      crowded multi-animal videos)
    - The grouping stage measurably dominates wall time when serialized

    For the typical small-multi-animal pipeline benchmarked here, the
    GPU stage is the bottleneck and CPU grouping is well under 1 ms /
    frame — workers can't parallelize what isn't there to parallelize.

### Backbone fusion / `Conv-BN`

See `fuse_layers` above. Not the same as `torch.compile`'s graph fusion.

---

## Workflow recipes

### "I want the fastest correct predictions on a long video"

```python
from sleap_nn.inference import Predictor

predictor = Predictor.from_model_paths(
    ["models/centroid/", "models/centered_instance/"],
    device="cuda",
    batch_size=8,
    memory_format="channels_last",  # NVIDIA
    precision="fp16",  # CUDA
)
use_compiled_backends(predictor)  # helper from `torch.compile` above

labels = predictor.predict("long_video.mp4")
labels.save("predictions.slp")
```

Expected speedup vs eager-CPU: 20–50× on CUDA for a 5-minute video.

### "I want a quick sanity check on a 10-frame clip"

```bash
sleap-nn predict -i clip.mp4 -m models/my_model/ --device cuda --batch_size 4
```

Skip FP16 + compile — both add overhead that dominates short runs.

### "I'm on a Mac, MPS"

```bash
sleap-nn predict -i video.mp4 -m models/my_model/ --device mps --batch_size 4
```

FP16 has no effect on MPS (a warning says so). `torch.compile`
on MPS is unreliable — the new flow disables it for you with a clear
warning. Expect ~2-3× speedup over CPU; not 20× like CUDA.

### "Multi-animal bottom-up on a crowded video"

```python
predictor = Predictor.from_model_paths(
    ["models/bottomup/"],
    device="cuda",
    batch_size=4,
    paf_workers=4,   # try 2 / 4 / 8; measure on your data
)
```

`paf_workers > 0` is the one place you may need to experiment per
dataset. Start at 0; raise only if profiling shows CPU grouping
dominates GPU work.

---

## When to re-benchmark

The numbers above are from one A40 + fixture checkpoints. If you're
deploying to:

- **A different GPU class** (H100 / A100 / 3090 / 4090): FP16 speedup
  can be 1.7-2× on data-center cards with stronger tensor cores.
  Compile speedup roughly stays in the 1.2–1.4× band.
- **A production-sized backbone** (deeper UNet, ConvNext, SwinT): FP16
  gains grow; compile cost grows linearly with graph size; `fuse_layers`
  may finally start mattering.
- **Variable-resolution input** (different videos with different
  shapes): skip `torch.compile`. The backend compiles with `dynamic=False`
  (not configurable): the batch size is padded to one size, but every new
  frame size recompiles.

To compare settings on your own data, time `predictor.predict(...)` on a few
hundred frames of your video (after one warm-up call) with each setting.

---

## Parity guarantee

The new inference flow has been validated bit-exactly against the legacy
`Predictor.from_model_paths` flow on CUDA, MPS, and CPU across every
fixture model type × multiple sources:

| Fixture | Source | Max keypoint Δ vs legacy |
|---|---|---:|
| `single_instance` | `small_robot.mp4` | 0.000000 px |
| `single_instance` | `minimal_instance.pkg.slp` | 0.000000 px |
| `topdown` | `small_robot.mp4` | 0.000916 px |
| `topdown` | `minimal_instance.pkg.slp` | 0.000000 px |
| `bottomup` | `small_robot.mp4` | 0.000000 px |
| `bottomup` | `minimal_instance.pkg.slp` | 0.000000 px |

This parity is locked in by `tests/inference/test_parity_vs_legacy.py`,
which runs on every CI build.
