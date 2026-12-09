# Running Inference

Run predictions on videos and label files.

!!! info "`predict` is the unified inference command"
    `sleap-nn predict` is the canonical command for inference — it runs **both**
    trained checkpoints and exported ONNX/TensorRT models (auto-detected), and
    supports tracking. `sleap-nn track` is the older **legacy pipeline** (still
    supported), and `sleap-nn infer` is a deprecated alias for `predict` that
    emits a `DeprecationWarning`. Prefer `predict` for all new workflows.

!!! info "Using uv workflow"
    - If using `uvx`, no installation needed
    - If using `uv sync`, prefix commands with `uv run`:
      ```bash
      uv run sleap-nn predict ...
      ```

---

## Quick Start

!!! success "TL;DR - Just want predictions?"
    ```bash
    # Single model (single-instance or bottom-up)
    sleap-nn predict -i video.mp4 -m models/my_model/

    # Top-down (two models required)
    sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/
    ```

    **Output:** `video.predictions.slp` (next to the input; set `-o` to choose the name)

    **If results aren't great**, try these common fixes:

    - Too many false detections? Add `--filter_min_instance_score 0.3`
    - Duplicate detections on same animal? Add `--filter_overlapping`
    - Missing detections? Lower `--peak_threshold 0.1`
    - Known number of animals? Add `--max_instances N`
    - Want tracking IDs? Add `--tracking`

---

## Basic Inference

```bash
sleap-nn predict --data_path video.mp4 --model_paths models/my_model/
```

Output: `video.predictions.slp`, written next to the input (the input's extension replaced by `.predictions.slp`, as SLEAP 1.4's `sleap-track` and legacy `sleap-nn track` name it). Use `-o` to choose another path.

See the [CLI Reference](../reference/cli.md) for all available parameters.

### Running Exported Models (ONNX/TensorRT)

`sleap-nn predict` runs **both** trained checkpoints and exported ONNX/TensorRT
models through the same command. If `--model_paths`/`-m` points to an export
directory (`export_metadata.json` with `model.onnx` or `model.trt`, written by
[`sleap-nn export`](export.md)), `predict` auto-detects it and routes to the
exported-model runtime instead of loading a checkpoint (a network-only crop export
runs in the checkpoint pipeline instead; see [Export](export.md)):

```bash
# Auto-detected export directory
sleap-nn predict -i video.mp4 -m exports/my_model/ -o predictions.slp

# Pick the runtime explicitly
sleap-nn predict -i video.mp4 -m exports/my_model/ --runtime tensorrt
```

| Runtime | Behavior |
|---------|----------|
| `auto` (default) | Prefer TensorRT on a CUDA device; ONNX otherwise, or when there is no engine |
| `onnx` | Force the ONNX runtime |
| `tensorrt` | Force the TensorRT runtime |

`--runtime` is ignored for trained checkpoints. With an exported model these
options still apply: input/frame selection, output options, `--device`,
`--batch_size`, `--max_instances`, `--min_instance_peaks`, `--min_line_scores`,
`--centroid_output`, `--paf-workers`, the filters and tracking.

The other model options have no effect on an exported model. They are ignored
without a warning, because the value was baked in at export time or the exported
runtime has no such option:

- `--peak_threshold` / `--centroid_peak_threshold`, `--integral_refinement`,
  `--integral_patch_size`
- the preprocessing overrides (`--input_scale`, `--max_height` / `--max_width`,
  `--crop_size`, `--ensure_rgb` / `--ensure_grayscale`), `--anchor_part`,
  `--backbone_ckpt_path` / `--head_ckpt_path`, `--centroid_only`
- the bottom-up PAF options `--max_edge_length_ratio`, `--dist_penalty_weight`,
  `--n_points`
- the segmentation and box options (`--fg_threshold`, `--min_mask_area`,
  `--center_nms_kernel`, `--mask_cleanup*`, `--distance_gate_alpha`, `--merge_*`,
  `--full_res_masks`, `--mask_output`, `--polygon_epsilon`, `--bbox_nms_iou`)

One exception: an exported box detector passed alone takes a typed `--peak_threshold`
and `--bbox_nms_iou` (see [Export](export.md)).

`--memory_format` is ignored with a warning. Frames are uploaded to the GPU before
preprocessing only with an explicit `--upload_batches`.
`--precision bf16` / `fp16` is refused with an error: an exported model keeps the
precision it was exported with (see `sleap-nn export --precision`). To change a
baked-in value, re-export (see `sleap-nn export --peak-threshold`). For exporting
models and runtime details, see the [Export guide](export.md).

### Viewing Results

After inference, you'll have a `.slp` file containing predictions. To view them:

**Option 1: Open in SLEAP GUI**

```bash
sleap-label predictions.slp
```

This opens the predictions in the SLEAP labeling interface where you can visualize skeletons overlaid on video frames.

**Option 2: Quick inspection with Python**

```python
import sleap_io as sio

labels = sio.load_slp("video.predictions.slp")
print(f"Frames with predictions: {len(labels)}")
print(f"Total instances: {sum(len(lf.instances) for lf in labels)}")

# Check a specific frame
lf = labels[0]
print(f"Frame {lf.frame_idx}: {len(lf.instances)} instances")
for inst in lf.instances:
    print(f"  Score: {inst.score:.3f}, Points: {inst.numpy().shape}")
```

**Option 3: Write analysis formats**

Ask `predict` for a SLEAP Analysis HDF5 file (one `.analysis.h5` per video)
next to, or instead of, the `.slp`:

```bash
sleap-nn predict -i video.mp4 -m models/my_model/ \
    --output_format slp --output_format analysis_h5
```

To convert a `.slp` you already have:

```python
import sleap_io as sio

labels = sio.load_slp("video.predictions.slp")
sio.save_analysis_h5(labels, "predictions.analysis.h5")
```

For other formats, see the [sleap-io documentation](https://io.sleap.ai/).

### Choosing the file layout and frame format

Five options control how the `.slp` is written. Left unset, each takes
sleap-io's default, so the file is written exactly as without them.

| Option | What it does |
|--------|--------------|
| `--slp_version` | `v2` writes the SLP 2.x layout, which older sleap-io (before 0.10) and SLEAP releases can open; `v3` writes SLP 3.0, which they cannot. `auto` (sleap-io 0.10's default) writes the 2.x layout when the content fits and SLP 3.0 with a warning when it needs format 3.0. Unset saves as `auto` does. |
| `--unlabeled_as` | The 2.x layout cannot store a point marked as not labeled. With `v2`, `error` (sleap-io's default) refuses to write such a file, at the final save, with an error that names `--unlabeled_as absent`; `absent` writes those points as hidden points, with a warning. |
| `--compression` | `gzip` or `lzf` compress the file's tables: a smaller file that reads more slowly. |
| `--image_format` | With `--embed true` (or `auto` on an embedded input): store the embedded frames as `png`, `jpg` or `hdf5` (raw pixels). |
| `--image_quality` | For re-encoded embedded frames: JPEG quality `0`-`100` with `jpg`, PNG compression level `0`-`9` with `png`. |

```bash
# A file older SLEAP releases can open
sleap-nn predict -i video.mp4 -m models/my_model/ --slp_version v2

# A self-contained file with JPEG frames
sleap-nn predict -i labels.pkg.slp -m models/my_model/ \
    --embed true --image_format jpg --image_quality 90
```

`--image_format` and `--image_quality` only apply when frames are embedded.
With `--embed false` (the default) `predict` warns before any model loads and
the options change nothing; routes that never embed frames (`--stream-to-file`,
the re-ID embedding route, `track` and `detect-boxes`) refuse them. With only
`--output_format analysis_h5`, `predict` likewise warns up front that the save
options have no effect. `predict` takes `--slp_version`, `--compression` and
`--unlabeled_as` on every route that writes a `.slp` (including
`--stream-to-file`, track-only and the re-ID embedding route), as do `track` and
`detect-boxes`. `detect-boxes` offers only `v3` and `auto`, because each box
keeps a matching score that only SLP 3.0 stores. From Python, pass the same
names to `sleap_nn.inference.predict` (e.g.
`predict(..., output_path="out.slp", slp_version="v2")`); there, image options
without embedding warn at the save.

---

## Essential Parameters

| Parameter | Description | Values | Default |
|-----------|-------------|--------|---------|
| `--data_path` / `-i` | Video or labels file | `PATH` | Required |
| `--model_paths` / `-m` | Model dir, or its `best.ckpt` / `training_config.yaml` (repeat for top-down) | `PATH` | Required* |
| `--output_path` / `-o` | Output file path | `PATH` | `<input>.predictions.slp` |
| `--device` / `-d` | Compute device | `auto`, `cuda`, `cuda:0`, `cpu`, `mps` | `auto` |
| `--batch_size` / `-b` | Frames per batch | `INT` | `4` |
| `--max_instances` / `-n` | Max instances per frame (forward pass only) | `INT` | `None` |
| `--tracking` / `-t` | Enable tracking | Flag | `False` |
| `--peak_threshold` | Min confidence for peaks | `FLOAT` | `0.2` |

*Not required for track-only mode.

Each `--model_paths` entry may be a model **directory**, or a path to that model's `best.ckpt` or `training_config.yaml`/`.json` file — all three resolve to the model directory and load `best.ckpt`. (Pointing at a different checkpoint such as `last.ckpt` still loads `best.ckpt` and warns; use `--backbone_ckpt_path` / `--head_ckpt_path` to load a specific checkpoint.)

!!! tip "Device selection"
    The `--device` parameter accepts:

    - `auto` - Automatically detect best available device
    - `cuda` - Use default CUDA GPU
    - `cuda:0`, `cuda:1`, etc. - Use a specific GPU by index
    - `cpu` - Use CPU
    - `mps` - Use Apple Metal (macOS)

!!! note "Max instances"
    The `--max_instances` / `-n` parameter caps instances during the model forward pass. In **track-only mode** (without model inference) nothing is capped. The classic tracker still reads it, in both modes: without `--tracking_target_instance_count`, `--use_kalman`, `--tracking_pre_cull_to_target` and `--post_connect_single_breaks` take their target instance count from `-n`, and `--post_connect_single_breaks` without `--max_tracks` also uses it as `max_tracks`.

For all parameters including image pre-processing and data selection options, see the [CLI Reference](../reference/cli.md).

---

## Model Types

### Single Instance

For videos with exactly one animal:

```bash
sleap-nn predict -i video.mp4 -m models/single_instance/
```

**How parameters apply:**

- `--peak_threshold`: Keypoints below threshold become **NaN** (instance still exists, but with missing keypoints)
- `--max_instances`: Not applicable (always outputs one instance)
- Post-processing filters: Generally not needed, but can filter out frames with poor detection

### Bottom-Up

For multi-animal videos using part affinity fields:

```bash
sleap-nn predict -i video.mp4 -m models/bottomup/
```

**How parameters apply:**

- `--peak_threshold`: Peaks below threshold are **not detected** and won't be used for PAF grouping. Lower values detect more peaks but may create spurious instances.
- `--max_instances`: Limits instances **after** PAF grouping. Keeps the top N instances by instance score.
- Post-processing filters: Particularly useful for bottom-up models to clean up the output:
    - Use overlap filter (`--filter_overlapping`) to remove duplicate detections
    - Use node count filter to remove partial instances from grouping errors

!!! note "When max_instances applies in bottom-up"
    In bottom-up models, `--max_instances` is applied **after** PAF grouping assembles instances (not during peak detection). All peaks are detected, PAF grouping creates instances, then the top N instances by score are kept.

### Top-Down

For multi-animal videos using centroid + centered instance approach:

```bash
sleap-nn predict -i video.mp4 \
    -m models/centroid/ \
    -m models/centered_instance/
```

**How parameters apply:**

- `--peak_threshold`: Applies to **both** the centroid model and the centered instance model, but behaves differently:
    - **Centroid model**: Centroids below threshold are **removed entirely** (no instance created)
    - **Centered instance model**: Keypoints below threshold become **NaN** (instance still exists, but with missing keypoints)
- `--max_instances`: Limits the number of centroids (and thus instances). Takes the top N centroids by confidence score.
- Post-processing filters: Apply to assembled instances after centered instance prediction

!!! tip "Controlling instance count in top-down models"
    You have two ways to control how many instances are detected:

    1. **`--max_instances N`**: Hard limit on centroids. Only the top N highest-confidence centroids generate instances.
    2. **`--peak_threshold`**: Soft limit. Centroids below this confidence are not detected.

    Use `--max_instances` when you know exactly how many animals are in the video. Use `--peak_threshold` when the number varies.

!!! tip "Avoiding NaN keypoints in top-down predictions"
    When `--peak_threshold` is too high, good instances may have some keypoints set to NaN (below threshold).

    **Solution:** Keep `--peak_threshold` low enough to detect all keypoints, then use `--filter_min_instance_score` to remove low-quality instances entirely. This preserves complete skeletons for good instances.

    ```bash
    # Instead of raising peak_threshold (which creates NaN keypoints)
    sleap-nn predict -i video.mp4 -m models/centroid/ -m models/ci/ \
        --peak_threshold 0.1 \
        --filter_min_instance_score 0.3
    ```

#### Sub-pixel refinement and flip-test

Confidence maps are predicted at the model's output stride, so the highest pixel
of each map is only accurate to that grid. `--integral_refinement` picks how the
peak is refined to sub-pixel precision:

| Value | What it does | Used for |
|-------|--------------|----------|
| `auto` (default) | `dark` for top-down keypoints, `integral` everywhere else | all models |
| `dark` | [DARK](https://arxiv.org/abs/1910.06278): blurs the map with the head's training `sigma`, then takes one Newton step on the log map. Exact on a clean Gaussian | one peak per channel: top-down keypoints, single instance |
| `local` | Moves the peak a quarter pixel towards its higher neighbor | one peak per channel |
| `integral` | Integral regression over a 5×5 patch (`--integral_patch_size`) | all models |
| `window_soft_argmax` | Softmax-weighted mean over the 5×5 neighborhood around each global peak (`beta = 8`); static-shape, also used by refined-peaks exports | one peak per channel: top-down keypoints, single instance |
| `none` | Grid-aligned peaks | all models |

`dark` and `local` need exactly one peak per channel. On a top-down pipeline they
refine the keypoints, while the centroid stage keeps `integral`. Bottom-up models
reject them.

!!! warning "Changed in 0.4.0"
    Top-down keypoints (`centered_instance`, `multi_class_topdown`) now decode with
    DARK by default instead of integral regression, so predictions from existing
    top-down models shift by a fraction of an output-stride pixel. Pass
    `--integral_refinement integral` to get the previous decoding back. Other model
    types are unchanged.

On synthetic Gaussian maps (stride 4, σ 2, error in input pixels), integral 5×5
truncates the Gaussian and lands 0.90 px from the truth on clean maps, while DARK
is exact. On noisy maps the errors are 1.54 px and 0.72 px
(`scripts/benchmark_peak_refinement.py`).

`--flip_test` also runs the centered-instance model on the horizontally mirrored
crops. It swaps left/right channels using the skeleton's symmetries and averages
the two confidence maps before decoding:

```bash
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --flip_test
```

- It doubles the centered-instance compute.
- It helps models trained with flip augmentation (`flip_p > 0`). A model that
  never saw mirrored animals can get worse.
- It needs **skeleton symmetries** for any left/right node pairs. If the skeleton
  has none, the maps are averaged channel for channel and a warning is logged.
  That is only correct when no node has a left/right partner.
- For models with [spatial prompts](topdown-pose-options.md#spatial-prompts),
  the mirrored pass swaps the prompts' left/right channels too.
- It is available for `centered_instance` models only, including box-seeded
  top-down with a `bbox_*` detector. Other model types refuse the flag.

!!! note "Exported models"
    Standard ONNX/TensorRT exports bake grid peak finding into the graph and do
    no sub-pixel refinement; `centered_instance` models exported with
    `--peak-refinement window_soft_argmax` refine peaks in-graph and run
    natively in `sleap-nn predict`. `--integral_refinement` has no effect on
    exported models and `--flip_test` is refused.

#### Predicting a subset of nodes

A model trained on a merged skeleton, e.g. a shared node set `shared/<node>` plus one
channel block `<dataset>/<node>` for each of many datasets, predicts every channel by
default. `--nodes` (node names) and `--node_prefix` (every node whose name starts with
it) keep only some of them. Both repeat and take comma lists; given together, they
keep the union, in the model's channel order:

```bash
# One group, written without its prefix.
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --node_prefix lab_a/ --strip_prefix

# The shared nodes plus one dataset's group.
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --node_prefix shared/ --node_prefix dataset_a/

# The same, as a comma list, plus one more node by name.
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ \
    --node_prefix shared/,dataset_a/ --nodes dataset_b/left_paw
```

`sleap-nn info <model>` lists a model's prefixes and how many nodes each has
(`Node prefixes: shared/ (12), dataset_a/ (8), ...`).

- The confmap head's output convolution is sliced to the kept channels when the
  model is loaded, so the other confidence maps are never computed. Kept channels
  equal the same channels of the full model up to float rounding (bit-identical
  on Linux CPU), and so do their predictions.
- The output skeleton keeps the kept nodes, the edges and symmetries between them,
  and `--flip_test` swaps channels from the restricted symmetries. Flip-test needs
  both nodes of each kept symmetric pair.
- `--strip_prefix` writes the `--node_prefix` nodes under their own names
  (`lab_a/nose` -> `nose`; a name that starts with several of the prefixes loses the
  longest). When two kept nodes would get the same name (`shared/nose` and
  `dataset_a/nose`), it stops with an error that lists them, rather than write a
  skeleton with repeated names: keep the prefixes, or select other groups.
- Per-node scores are the full model's; an instance's overall score is computed
  from the kept nodes, as for a model trained on them only.
- For `single_instance` and `centered_instance` models (also the centered-instance
  stage of a top-down pipeline). Other model types refuse the flags.

On CPU, a 300-channel centered-instance head (UNet, 32 filters, 192x192 crops,
batch 16) filtered to 15 channels cuts the network forward from 3.07 s to 2.52 s
per batch on one thread (-18%) and DARK peak finding from 92 ms to 5 ms.

**Exported models (ONNX / TensorRT).** The same flags work on an export directory:
a standard export, a refined-peaks export (`--peak-refinement window_soft_argmax`),
a combined top-down bundle, or a `--network-only` export among several
`--model_paths`. An exported graph cannot be sliced, so it runs whole and the
selection keeps the chosen channels of its per-node outputs (peaks, peak values,
ProbPose and image-correlation outputs, confidence maps):

- after the graph's host-side left/right swap (`--chirality_view` on view-factored
  models), which therefore still sees both members of every pair: selecting only
  the left-side nodes gives the same coordinates as the full prediction;
- before host-side peak finding (a `--network-only` graph outputs confidence maps),
  which then runs on the kept channels only. Graphs with peak finding inside cost
  the same with or without a selection.

The kept nodes' coordinates and per-node scores equal those nodes in the unfiltered
prediction of the same export, bit for bit (it is the same graph run). The node
names, edges and symmetries come from the training config `sleap-nn export` writes
next to the graph; an export without it stops with an error. To compute only the
kept channels, export the model with the selection instead (`sleap-nn export
--nodes/--node-prefix`, see the [export guide](export.md)).

In Python: `Predictor.from_model_paths(..., node_filter="lab_a/",
strip_prefix=True)`, `Predictor.from_export_dir(..., node_filter=...)`,
`sleap_nn.inference.run.predict(..., node_filter=...)` or
`load_model_assets(..., node_filter=[...])`. `node_filter` is a prefix string, a
list of node names, or a `NodeSelection` for several prefixes and names:

```python
from sleap_nn.inference.node_filter import NodeSelection
from sleap_nn.inference.predictor import Predictor

predictor = Predictor.from_export_dir(
    "exports/centered_instance/",
    node_filter=NodeSelection(prefixes=("shared/", "dataset_a/")),
)
```

### Bottom-Up Segmentation

Bottom-up segmentation models predict a per-instance **mask** (plus instance-center
heatmap/offsets). The mask-specific prediction knobs are:

- `--fg_threshold` (default `0.5`): foreground probability threshold for binarizing the
  segmentation map.
- `--min_mask_area` (default `0`): drop masks smaller than this many **original-image** pixels
  (over-segmentation suppression). The filter is measured at output-stride resolution and converted
  from original-pixel units, so the threshold means the same thing regardless of stride.
- `--center_nms_kernel` (default `3`): odd window for instance-center peak NMS; larger merges
  nearby duplicate centers.
- `--mask_cleanup` / `--no-mask_cleanup` (default off): keep only each mask's largest connected
  component and fill interior holes (despeckle).
- `--mask_cleanup_radius` (default `0`): when `--mask_cleanup` is set, additionally apply a
  morphological open→close with an elliptical kernel of this radius (output-stride pixels) before
  keep-largest-CC. `0` keeps the keep-largest+fill behavior. Useful for boundary noise; for
  disconnected speckle/fragments, keep-largest-CC alone is usually sufficient.

**Mask encoding (output-stride by default).** Predicted masks are stored at the model's
output-stride resolution, carrying a sio `scale`/`offset` that maps mask coordinates to image
pixels (`image_coord = mask_coord / scale + offset`). This is **~`stride`× smaller** on disk and
**lossless at model resolution** — the stored mask *is* the model's native output. Decode a mask to
the original image grid with sio's `mask.resampled(*mask.image_extent).data` (eval, the training
data loader, and tracking do this automatically). Note `image_extent` can differ from the true
frame size by ±1 px (the mask resolution is `round(orig * scale)`), so clamp to the real frame size
when indexing an image.

- `--full_res_masks` (default off): encode masks at full original resolution instead (legacy
  behavior). Only needed for external consumers that read `mask.data` assuming original resolution.

**Polygon output (interop).** For polygon-based interop you can emit a Douglas-Peucker-simplified
`sio.PredictedROI` alongside (or instead of) the RLE mask:

- `--mask_output` (default `mask`): `mask` (RLE masks only), `polygon` (simplified ROIs only), or
  `both` (exact mask + simplified ROI). The stored mask is always **exact** — polygon simplification
  applies only to the emitted ROI, so eval/tracking are unaffected.
- `--polygon_epsilon` (default `0.01`): simplification tolerance as a fraction of each contour's
  perimeter (larger = coarser).

!!! warning "Polygon output is CPU-heavy on noisy masks — pair it with `--mask_cleanup`"
    Building a polygon walks the mask's boundary, so its cost scales with the number of RLE runs.
    A clean single-blob mask polygonizes in ~10&nbsp;ms; a fragmented/speckled mask (thousands of
    runs) can be ~10&times; slower per mask and dominate inference time. `--mask_output polygon`/`both`
    is therefore best paired with **`--mask_cleanup`** (keep-largest-CC removes the speckle, so each
    instance is a single component). The default `--mask_output mask` does no polygon work and is
    *cheaper* than the pre-#618 behavior (masks are encoded at output-stride resolution, not upsampled
    to full resolution first). Memory for the default path is unaffected.

```bash
# Smaller .slp via stride encoding (default) + despeckle + a polygon ROI for interop
sleap-nn predict -i video.mp4 -m models/bottomup_segmentation/ \
    --mask_cleanup --mask_cleanup_radius 2 \
    --mask_output both --polygon_epsilon 0.02
```

### Bounding Boxes

Box detectors (`bbox_centernet`, `bbox_ssd`) write `sio.PredictedBoundingBox` on
`LabeledFrame.bboxes`:

```bash
sleap-nn predict -i video.mp4 -m models/bbox_ssd/ --peak_threshold 0.3 --bbox_nms_iou 0.5
```

**How parameters apply:**

- `--peak_threshold`: detection score threshold
- `--max_instances`: boxes kept per frame (default 100)
- `--bbox_nms_iou`: class-wise IoU-NMS threshold (default 0.45 for SSD, off for CenterNet)
- Tracking and the instance filters do not apply to boxes. See the
  [Bounding-box detection guide](bbox-detection.md).

---

## Filtering Instances

Post-processing filters (node count, confidence score, overlap NMS) remove low-quality or duplicate predictions before tracking. See the dedicated guide:

[:octicons-arrow-right-24: Post-Processing Filters](post-processing-filters.md)

---

## Processing Order

!!! abstract "Deep dive"
    This section explains the internal pipeline in detail. **You don't need to read this to use inference** - the [Quick Start](#quick-start) and [Troubleshooting](#troubleshooting) sections cover most use cases. Read on if you want to understand exactly how parameters interact.

When running inference, operations are applied in a specific order. Understanding this order helps you choose the right parameters to control your predictions.

### Overview

```
1. Model Forward Pass
   ├── peak_threshold: Filter low-confidence peaks
   └── max_instances: Limit instances by score
       ├── Top-down: limits centroids before instance prediction
       └── Bottom-up: limits instances after PAF grouping

2. Post-processing Filters (in order)
   ├── Node count filter
   ├── Confidence score filter
   └── Overlap filter (NMS)

3. Tracking
   └── Instance identity assignment across frames
```

### Step 1: Model Forward Pass

The first filtering happens during the model's peak detection phase.

**`--peak_threshold`** (default: 0.2)

- Filters out peaks with confidence values below this threshold
- Applied during peak detection, before instances are assembled
- **Effect depends on what's being detected:**
    - **Centroids** (top-down): Below-threshold centroids are **removed** — no instance is created
    - **Keypoints**: Below-threshold keypoints become **NaN** — instance exists but with missing points

**`--max_instances`** (default: unlimited)

- Limits the number of instances per frame based on confidence score
- Keeps the top N highest-scoring instances, discards the rest
- **Top-down**: Limits centroids before centered instance model runs
- **Bottom-up**: Limits instances after PAF grouping assembles them
- **Single instance**: Not applicable (always outputs one instance)

### Step 2: Post-processing Filters

After instances are assembled, post-processing filters are applied **in this order**:

1. **Node Count Filter** → removes instances with too few keypoints
2. **Confidence Score Filter** → removes low-confidence instances
3. **Overlap Filter (NMS)** → removes duplicate detections

See [Post-Processing Filters](post-processing-filters.md) for detailed parameter documentation and examples.

### Step 3: Tracking

After filtering, tracking assigns consistent identities across frames. See [Tracking](tracking.md) for details.

!!! note "Why filtering happens before tracking"
    Filtering is applied **before** tracking to prevent spurious track creation. If low-quality instances were tracked first and then filtered out, their track IDs would be lost, causing track switches in subsequent frames.

In **track-only mode** (no model paths), the `--filter_*` options are **not** applied: they are accepted but ignored, and the existing predictions are tracked as they are.

---

## Python API

The unified entry point is `sleap_nn.inference.predict` — one call handles
checkpoints and exported models and returns a `sio.Labels`:

```python
from sleap_nn.inference import predict

# Trained checkpoint(s)
labels = predict(
    "video.mp4",
    model_paths=["models/my_model/"],
    output_path="predictions.slp",   # also writes the .slp
)

# Exported ONNX/TensorRT directory
labels = predict("video.mp4", export_dir="exports/my_model/", runtime="auto")
```

For the reusable `Predictor` class, streaming, raw `Outputs`, filtering, and
tracking from Python, see the [Inference API guide](inference-api.md).

!!! note "Legacy `run_inference`"
    `from sleap_nn.legacy_predict import run_inference` is the older legacy-pipeline
    entry point (it backs `sleap-nn track`). Calling it from Python is deprecated
    and will be removed in a future release; use `sleap_nn.inference.predict`.

---

## Provenance Metadata

Output files include metadata about how predictions were generated:

```python
import sleap_io as sio

labels = sio.load_slp("predictions.slp")
provenance = labels.provenance

print(f"sleap-nn version: {provenance.get('sleap_nn_version')}")
print(f"Model type: {provenance.get('model_type')}")
print(f"Runtime: {provenance.get('inference_runtime_seconds')}s")
print(f"Settings: {provenance.get('inference_config')}")
```

### Recorded Information

| Category | Keys |
|----------|------|
| **Timestamps** | `inference_start_timestamp`, `inference_end_timestamp` (ISO 8601), `inference_runtime_seconds` |
| **Versions** | `sleap_nn_version`, `sleap_io_version` (PyTorch version is under `system_info`) |
| **Model** | `model_paths`, `model_type` (the inference layer that ran, e.g. `"TopDownLayer"`, `"BottomUpLayer"`) |
| **Input** | `source_file`, when the input was given as a path (not for a `sio.Labels` / `sio.Video` passed from Python, or a `--video_index` run) |
| **Frames** | `frame_selection` (`frames_processed`: the number of frames in the output) |
| **Config** | `inference_config` — a dict of the settings that were set, e.g. `batch_size`, `peak_threshold`, `centroid_threshold` / `keypoint_threshold`, `integral_refinement`, `max_instances`, input scale, and top-down `centroid_scale` / `instance_scale` / `crop_size`. Which keys appear depends on the model type and on whether you ran the CLI or the Python `predict()` |
| **Tracking** | `tracking_config` when tracking ran; `tracking` (resolved parameters per video) for the [modern MOT trackers](tracking.md#modern-mot-trackers) |
| **System** | `device`, and `system_info` (`python_version`, `platform`, `pytorch_version`, `cuda_version`, `accelerator`, `gpu_count`, `gpus`) |

Keys whose value is unknown are left out, so read optional ones with `.get()`.

A track-only run (`sleap-nn predict -i labels.slp -t`, no model) writes a
different set: `pipeline_type` (`"tracking_only"`), `tracking_start_timestamp` /
`tracking_end_timestamp` / `tracking_runtime_seconds`, the versions,
`source_file`, `input_provenance` (the input's own provenance) and
`source_labels`, `frames_processed`, `tracking_config` and `system_info`.

---

## Legacy SLEAP Model Support

Run inference with SLEAP <=v1.4 models (UNet only):

```bash
sleap-nn predict -i video.mp4 -m /path/to/sleap_model/
```

The directory should contain:
- `best_model.h5`
- `training_config.json`

!!! warning "UNet only"
    Only UNet backbone models from SLEAP ≤1.4 are supported.

---

## Troubleshooting

### No Predictions / Empty Output

??? question "Getting zero predictions on all frames"
    **Possible causes and solutions:**

    1. **Peak threshold too high** - The model is detecting peaks but they're being filtered out
       ```bash
       sleap-nn predict -i video.mp4 -m models/ --peak_threshold 0.05
       ```

    2. **Wrong model type** - Using a single-instance model on multi-animal video (or vice versa)
       - Check your training config to confirm model type matches your data

    3. **Preprocessing mismatch** - Video has different properties than training data
       - Check if training used grayscale vs RGB: `--ensure_grayscale` or `--ensure_rgb`
       - Check if training used different input scaling: `--input_scale 0.5`

    4. **Model didn't train properly** - Check training loss curves and validation metrics

??? question "Getting predictions on some frames but not others"
    This is usually normal - frames without confident detections won't have predictions.

    To get predictions on more frames:
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --peak_threshold 0.1
    ```

    To keep empty frames in output (useful for analysis):
    ```bash
    # Empty frames are kept by default; use --no_empty_frames to remove them
    ```

### Too Many Predictions

??? question "Getting many false positive detections"
    **Solution 1:** Filter by instance confidence score
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --filter_min_instance_score 0.3
    ```

    **Solution 2:** Filter by number of visible keypoints
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --filter_min_visible_node_fraction 0.5
    ```

    **Solution 3:** If you know the exact number of animals
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --max_instances 3
    ```

??? question "Getting duplicate detections on the same animal"
    Enable overlap filtering with NMS:
    ```bash
    # Basic overlap filter
    sleap-nn predict -i video.mp4 -m models/ --filter_overlapping

    # More aggressive filtering
    sleap-nn predict -i video.mp4 -m models/ \
        --filter_overlapping \
        --filter_overlapping_threshold 0.5

    # Pose-aware filtering (better for overlapping animals)
    sleap-nn predict -i video.mp4 -m models/ \
        --filter_overlapping \
        --filter_overlapping_method oks
    ```

### Too Few Predictions

??? question "Missing animals that are clearly visible"
    **Solution 1:** Lower the peak threshold
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --peak_threshold 0.1
    ```

    **Solution 2:** For top-down models, check if centroids are being detected
    - The centroid model might be missing animals
    - Try lowering peak threshold significantly: `--peak_threshold 0.05`

??? question "Predictions have missing keypoints (NaN values)"
    This happens when individual keypoint confidence is below the peak threshold.

    **Solution:** Lower peak threshold and filter by instance score instead
    ```bash
    sleap-nn predict -i video.mp4 -m models/ \
        --peak_threshold 0.1 \
        --filter_min_instance_score 0.3
    ```

    This detects more keypoints while still removing low-quality instances.

### Wrong Predictions

??? question "Predictions are in the wrong location / shifted"
    **Possible causes:**

    1. **Input scaling mismatch** - Training used different scale than inference
       ```bash
       # Check training config for scale value, then match it
       sleap-nn predict -i video.mp4 -m models/ --input_scale 0.5
       ```

    2. **Crop size mismatch** (top-down only)
       ```bash
       # Check data_config.preprocessing.crop_size in the training config
       sleap-nn predict -i video.mp4 -m models/ --crop_size 256
       ```

??? question "Skeletons are jumbled / keypoints assigned to wrong body parts"
    This usually indicates a model training issue rather than inference settings.

    - Check if training data had consistent labeling
    - Verify skeleton definition matches between training and inference
    - Consider retraining with more data or data augmentation

### Performance Issues

??? question "Out of GPU memory (CUDA OOM)"
    **Solution 1:** Reduce batch size
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --batch_size 2
    ```

    **Solution 2:** Use CPU (slower but no memory limit)
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --device cpu
    ```

    **Solution 3:** Process fewer frames at once
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --frames 0-1000
    ```

??? question "Inference is very slow"
    **Check GPU is being used:**
    ```bash
    sleap-nn system  # Verify CUDA is available
    sleap-nn predict -i video.mp4 -m models/ --device cuda
    ```

    **Increase batch size** (if memory allows):
    ```bash
    sleap-nn predict -i video.mp4 -m models/ --batch_size 16
    ```

    **Tune opt-in flags** — see the [Inference Performance](inference-performance.md)
    guide for FP16 / `torch.compile` / `paf_workers` recommendations
    backed by benchmark data on each model type.

    **For production speed**, consider [ONNX/TensorRT export](export.md).

??? question "Progress bar not moving / seems stuck"
    - Large videos take time to process - check GPU utilization with `nvidia-smi`
    - The first batch is slower while the model loads and warms up
    - Try a smaller test: `--frames 0-100`

---

## Next Steps

- [:octicons-arrow-right-24: Performance](inference-performance.md) - Tune throughput on GPUs
- [:octicons-arrow-right-24: Evaluation](evaluation.md) - Assess model performance
- [:octicons-arrow-right-24: Tracking](tracking.md) - Assign IDs across frames
- [:octicons-arrow-right-24: Export](export.md) - Deploy models
