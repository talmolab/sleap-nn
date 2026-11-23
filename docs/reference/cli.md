# CLI Reference

Complete command-line interface documentation.

!!! tip "Reading the tables"
    In the **Values** column:

    - **Flag** = No argument needed; presence enables the option (e.g., `--tracking`)
    - **`INT`** / **`FLOAT`** = Numeric value (e.g., `--batch_size 8`)
    - **`PATH`** = File or directory path
    - **Comma-separated values** = Choose one (e.g., `auto`, `cuda`, `cpu`)

---

## Commands

| Command | Description |
|---------|-------------|
| [`sleap-nn train`](#sleap-nn-train) | Train models |
| [`sleap-nn predict`](#sleap-nn-predict) | Run inference and tracking on videos/labels (checkpoints or exported models) — **recommended** |
| [`sleap-nn track`](#sleap-nn-track) | Run inference/tracking (legacy pipeline) |
| [`sleap-nn eval`](#sleap-nn-eval) | Evaluate predictions |
| [`sleap-nn eval-tracking`](#sleap-nn-eval-tracking) | Evaluate identity persistence of tracked predictions |
| [`sleap-nn export`](#sleap-nn-export) | Export to ONNX/TensorRT |
| [`sleap-nn share`](#sleap-nn-share) | Upload trained models to SLEAP Share (experimental) |
| [`sleap-nn config`](#sleap-nn-config) | Generate training configs (experimental) |
| [`sleap-nn import-rfdetr`](#sleap-nn-import-rfdetr) | Import an RF-DETR checkpoint as a `bbox_detr` model |
| [`sleap-nn detect-boxes`](#sleap-nn-detect-boxes) | Write detector boxes into training labels (detector-box crops) |
| [`sleap-nn info`](#sleap-nn-info) | Inspect trained models |
| [`sleap-nn system`](#sleap-nn-system) | System diagnostics |

---

## `sleap-nn train`

Train pose estimation models.

```bash
sleap-nn train --config CONFIG_PATH [OPTIONS] [OVERRIDES]
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--config` | | Path to config YAML file |
| `--config-dir` | `-d` | Directory containing config file |
| `--config-name` | `-c` | Config file name (without .yaml) |
| `--video-paths` | `-v` | Replace video paths (multiple allowed) |
| `--video-path-map` | | Map old path to new (OLD NEW) |
| `--prefix-map` | | Map path prefix (OLD_PREFIX NEW_PREFIX) |
| `--labels` | `-l` | Training labels `.slp`, replacing `data_config.train_labels_path` (multiple allowed) |
| `--val-labels` | | Validation labels `.slp`, replacing `data_config.val_labels_path` (multiple allowed) |
| `--resume` | | Resume a run from its folder or a `.ckpt` file (writes to a new `<run_name>-1` folder) |
| `--dry-run` | | Check the config and data (setup + one train/val batch on one batch of frames, with the config's settings), check the run can write to `ckpt_dir` (leaving nothing behind), print a summary |

### Examples

```bash
# Simple
sleap-nn train --config config.yaml

# With directory/name
sleap-nn train -d /configs -c my_config

# Override values
sleap-nn train --config config.yaml trainer_config.max_epochs=200

# Train a config on a different labels file
sleap-nn train config.yaml --labels labels.slp
sleap-nn train config.yaml -l train.slp --val-labels val.slp

# Remap video paths
sleap-nn train --config config.yaml --prefix-map /old/data /new/data

# Check a config before a long run
sleap-nn train --config config.yaml --dry-run

# Resume a run (and train it longer)
sleap-nn train --resume models/my_run trainer_config.max_epochs=200
```

---

## `sleap-nn predict`

Run inference on videos or labels files, and optionally track. This is the
recommended inference command: it runs trained checkpoints **and** exported
ONNX/TensorRT models (auto-detected), every model type, and all trackers.

```bash
sleap-nn predict --data_path INPUT --model_paths MODEL [OPTIONS]
```

!!! note "`sleap-nn infer` is deprecated"
    `sleap-nn infer` still works as a hidden alias for `predict` but emits a
    `DeprecationWarning`. Use `sleap-nn predict` instead.

Options with two spellings (e.g. `--fg_threshold` / `--fg-threshold`) accept
either. Boolean options shown as `--x` / `--no-x` take either form.

### Essential Options

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--data_path` | `-i` | Video or labels (`.slp`) file, or a remote URL (`http(s)://`, `s3://`, `gs://`, `gcs://`, `az://`, `abfs://`) that sleap-io can load | `PATH` / `URL` | Required |
| `--model_paths` | `-m` | Model dir, or its `best.ckpt` / `training_config.yaml`; an exported-model dir; or a URL (see [Models from a URL](#models-from-a-url)). Repeat for top-down | `PATH` / `URL` | Required* |
| `--output_path` | `-o` | Output file path | `PATH` | `<input>.predictions.slp` |
| `--device` | `-d` | Compute device | `auto`, `cuda`, `cuda:0`, `cpu`, `mps` | `auto` |
| `--batch_size` | `-b` | Frames per batch | `INT` | `4` |
| `--max_instances` | `-n` | Max instances per frame in the forward pass. The classic tracker also uses it as the target count when `--tracking_target_instance_count` is unset (see [Tracking](#tracking)) | `INT` | None |
| `--peak_threshold` | | Minimum confidence-map value for a peak (alias `--peak-conf-threshold`). For box detectors, the score threshold | `FLOAT` | `0.2` |
| `--tracking` | `-t` | Track the predictions | Flag | `false` |

*Not needed for track-only mode (a `.slp` input with `-t`) or for SAM masks
(`--mask_backend`).

Each `--model_paths` entry may be a model **directory**, or a path to that
model's `best.ckpt` or `training_config.yaml`/`.json` file — all three resolve
to the model directory and load `best.ckpt`. (A different checkpoint such as
`last.ckpt` still loads `best.ckpt` and warns; use `--backbone_ckpt_path` /
`--head_ckpt_path` for a specific checkpoint.)

#### Models from a URL

!!! warning "Experimental"
    This feature is experimental and may change in future releases.

A `--model_paths` entry may also be a URL. The models are downloaded once into a
local cache and the URL is replaced by the model directories found there, so one
URL can stand for a whole model set (e.g. a centroid + centered-instance pair):

```bash
uvx sleap-nn predict -i video.mp4 -m https://slp.sh/talmo/mouse-topdown
```

| Source | Form |
|--------|------|
| A [SLEAP Share](#sleap-nn-share) link | `https://slp.sh/<owner>/<name>` or `https://slp.sh/<code>` (`https://` optional): the models of that upload |
| Archive of one or more model directories | `https://…/models.zip` (`.zip`, `.tar`, `.tar.gz`; detected by content, so a link without a file extension works). Also `s3://`, `gs://`, `gcs://`, `az://`, `abfs://` |
| One model directory served as plain files | A URL ending in `/`, or pointing at its `model.safetensors` / `training_config.yaml` |
| Hugging Face Hub | `hf://<org>/<repo>[/<subdir>][@<revision>]` (needs `huggingface_hub`) |

Every directory holding a `training_config.yaml` is one model. Make the files to
share with `sleap-nn export <model dir> --format safetensors`: remote models load
only from `model.safetensors` (or an ONNX export), because a `.ckpt` checkpoint is
a pickle and loading one runs whatever code it contains. Only model files are
taken from an archive (weights, configs, metrics); training labels and anything
else in it are skipped.

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--allow_remote_pickle` | Also load `.ckpt` checkpoints from a remote `--model_paths` URL. Only for sources you trust | Flag | `false` |
| `--refresh_models` | Download remote `--model_paths` URLs again instead of using the cached copy | Flag | `false` |

When a source holds more models than one run needs (say a detector and two pose
variants), pick them by directory name with `#models=`, in the order to load:

```bash
uvx sleap-nn predict -i video.mp4 -m "https://example.com/animal_models.zip#models=detector,pose_fast"
```

Optionally, append `#sha256=<hex>` (64 hexadecimal characters) to an archive URL
or SLEAP Share link to pin its checksum (join options with `&`:
`#sha256=<hex>&models=detector,pose_fast`). A cached copy with a file changed
since it was downloaded fails the pin too. The cache is `~/.sleap/models`. Set
`SLEAP_NN_MODEL_CACHE` to move it, or `SLEAP_HOME` to move the whole per-user SLEAP
folder (the cache is then `$SLEAP_HOME/models`).
`sleap-nn info` accepts the same URLs.

The default output replaces the input's extension with `.predictions.slp`, next
to the input (`video.mp4` → `video.predictions.slp`, `labels.pkg.slp` →
`labels.pkg.predictions.slp`), as SLEAP 1.4's `sleap-track` and legacy `sleap-nn track` name it. With
`--video_index`, the video's name is inserted (`project.slp` →
`project.<video>.predictions.slp`). A remote input writes to the current directory under the
URL's file name.

### Input and Frame Selection

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--frames` | Frames to predict: a comma list or **one** range (`0-100`). Ranges cannot be mixed with commas | `1,2,3` or `0-100` | All frames |
| `--video_index` | With a `.slp` input: predict on **every** frame of this video (or `--frames`, as source frame indices). `--exclude_user_labeled` / `--only_*` then filter those frames by the `.slp`'s annotations. A video embedded in a `.pkg.slp` is limited to its labeled frames | `INT` | Unset (predict on the `.slp`'s frames) |
| `--only_labeled_frames` | Only frames with user labels | Flag | `false` |
| `--only_suggested_frames` | Only unlabeled suggested frames | Flag | `false` |
| `--exclude_user_labeled` | Skip frames with user-labeled instances | Flag | `false` |
| `--only_predicted_frames` | Only frames that already have predictions | Flag | `false` |
| `--video_dataset` | Dataset name inside an HDF5 video | `STR` | None |
| `--video_input_format` | Axis order of an HDF5 video | `channels_last`, `channels_first` | `channels_last` |
| `--headers` | JSON object of HTTP headers for a remote `--data_path`, e.g. `'{"Authorization": "Bearer <token>"}'` | `JSON` | None |
| `--stream-mode` | How a remote `--data_path` is read (passed to sleap-io), e.g. `auto`, `stream`, `download` | `STR` | sleap-io default |

### Output Options

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--output_format` | Output file format; repeat to write several. `analysis_h5` writes one `.analysis.h5` per video | `slp`, `analysis_h5` | `slp` |
| `--no_empty_frames` | Drop frames with no predictions before saving | Flag | `false` |
| `--embed` | Embed images in the `.slp`: `true` (self-contained `.pkg.slp`-style file), `auto` (only if the input was an embedded `.pkg.slp`), `false` (reference the source media) | `auto`, `true`, `false` | `false` |
| `--restore_source_videos` | When a `.pkg.slp` input is not re-embedded, reference the original source videos instead of the `.pkg.slp` | Flag | `false` |
| `--save_embeddings` | Write each detection's re-ID vector into the `.slp` (see [Embedding tracking](../guides/embedding-tracking.md)) | `none`, `slp` | `none` |
| `--slp_version` | File layout of the `.slp`: `v2` (the SLP 2.x layout older sleap-io and SLEAP releases open), `v3` (SLP 3.0) or `auto`. `auto` (sleap-io 0.10's default) writes the 2.x layout when the content fits and SLP 3.0 with a warning when it needs format 3.0. See [Choosing the file layout and frame format](../guides/inference-guide.md#choosing-the-file-layout-and-frame-format) | `auto`, `v2`, `v3` | unset (as `auto`) |
| `--image_format` | Format of embedded frames (with `--embed true` or `auto`). With `--embed false` it warns before any model loads and has no effect; `--stream-to-file` and the re-ID embedding route, which never embed frames, refuse it | `png`, `jpg`, `jpeg`, `hdf5` | sleap-io's default |
| `--image_quality` | Quality of re-encoded embedded frames: JPEG quality with `--image_format jpg`, PNG compression level with `--image_format png`. Applies, warns or is refused as `--image_format` | `0`-`100` (jpg), `0`-`9` (png) | sleap-io's default |
| `--compression` | Compress the `.slp` tables (smaller file, slower reads) | `gzip`, `lzf` | sleap-io's default (none) |
| `--unlabeled_as` | With `--slp_version v2`: what to do with points that are not labeled, which that layout cannot store: `error` refuses to write, `absent` writes them as hidden points (with a warning) | `error`, `absent` | sleap-io's default (`error`) |
| `--stream-to-file` | Stream predictions to this `.slp` path, dropping heavy tensors per batch (lower memory). Not combinable with `--tracking` or exported models | `PATH` | None |
| `--write-interval` | With `--stream-to-file`: frames buffered between conversions | `INT` | `500` |
| `--gui` | Print JSON progress lines (for the SLEAP GUI) instead of a progress bar | Flag | `false` |

### Preprocessing Overrides

Unset values come from the model's training config.

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--input_scale` | Scale applied to each frame | `FLOAT` | Training config |
| `--max_height` / `--max_width` | Size frames are padded to | `INT` | Training config |
| `--crop_size` | Top-down crop size | `INT` | Training config |
| `--ensure_rgb` / `--no-ensure_rgb` | Force 3-channel input | Flag | Training config |
| `--ensure_grayscale` / `--no-ensure_grayscale` | Force 1-channel input | Flag | Training config |
| `--anchor_part` | Node used as the centroid anchor | `STR` | Training config |
| `--backbone_ckpt_path` / `--head_ckpt_path` | Load the backbone / head weights from these `.ckpt` files | `PATH` | None |

### Peak Finding and Model-Specific Options

| Option | Applies to | Description | Values | Default |
|--------|-----------|-------------|--------|---------|
| `--integral_refinement` | Keypoint models | Sub-pixel peak refinement. `auto` = `dark` for top-down keypoints, `integral` otherwise. `dark`/`local` need one peak per channel: the centroid stage keeps `integral`, bottom-up rejects them | `auto`, `dark`, `integral`, `local`, `window_soft_argmax`, `none` | `auto` |
| `--integral_patch_size` | Keypoint models | Patch size for `integral` refinement | `INT` | `5` |
| `--flip_test` | Top-down | Top-down `centered_instance` only: average the confidence maps of the crops and their mirror (left/right nodes swapped from the skeleton symmetries) | Flag | `false` |
| `--nodes` | Keypoint models | `single_instance` / `centered_instance` only: predict only these nodes (repeat or comma-separate). The confmap head is sliced to their channels; an exported model runs whole and keeps their outputs. With `--node_prefix`: the union | `TEXT` | all nodes |
| `--node_prefix` | Keypoint models | Like `--nodes`, for every node whose name starts with the prefix (e.g. `lab_a/`); repeat or comma-separate for several groups (the union, in model order). `sleap-nn info` lists a model's prefixes | `TEXT` | `None` |
| `--strip_prefix` | Keypoint models | Write the `--node_prefix` nodes without the prefix; refused, with the clashing names listed, when two nodes would get the same name | Flag | `false` |
| `--centroid_peak_threshold` | Top-down | Peak threshold for the centroid stage only | `FLOAT` | `--peak_threshold` |
| `--centroid_only` | Top-down | Output centroids only, from a centroid + centered-instance pair (a lone centroid model is detected automatically). See [Centroid-only](../guides/centroid-only-inference.md) | Flag | `false` |
| `--centroid_output` | Centroid-only | `instance` (single-node instance), `centroid` (`sio.PredictedCentroid`), or `both` | `instance`, `centroid`, `both` | `instance` |
| `--max_edge_length_ratio` | Bottom-up | Longest expected edge, as a fraction of image size; longer connections are penalized | `FLOAT` | `0.25` |
| `--dist_penalty_weight` | Bottom-up | Weight of that distance penalty | `FLOAT` | `1.0` |
| `--n_points` | Bottom-up | Points sampled along each PAF line integral | `INT` | `10` |
| `--min_instance_peaks` | Bottom-up | Drop instances with fewer peaks than this | `FLOAT` | `0` |
| `--min_line_scores` | Bottom-up | Minimum line score (−1 to 1) to connect two peaks | `FLOAT` | `0.25` |
| `--bbox_nms_iou` | Box detectors | Class-wise IoU-NMS threshold; `1.0` disables. See [Bounding boxes](../guides/bbox-detection.md) | `FLOAT` | `0.45` (SSD), off (CenterNet) |
| `--bbox_vis_beta` | Box detectors | Visibility rescoring exponent for keypoint DETR detectors: rescales detection scores by `mean(kpt_vis) ** beta` before thresholding and NMS (alias `--bbox-vis-beta`) | `FLOAT` | `0.0` (off) |
| `--probpose_threshold` | Top-down | Minimum ProbPose in-crop probability to retain predicted keypoints for `centered_instance` models with a ProbPose head; lower ones become `NaN`. `0` turns it off (alias `--probpose-threshold`) | `FLOAT` | off; `0.5` when `--probpose_vis_threshold` or `--probpose_drop_occluded` is set |
| `--probpose_vis_threshold` | Top-down | ProbPose visibility probability threshold (`p_visible >= threshold`) used to populate per-keypoint `Point.visible` flags for `centered_instance` models whose ProbPose head has a visibility channel. Occluded points keep their coordinates with `visible=False`; absent / out-of-crop points (`p_in_crop < 0.5`, unless `--probpose_threshold` is given) become `NaN`. On models trained with sleap-nn 0.4.0a5 or earlier the channel means "labelled", not "visible" (alias `--probpose-vis-threshold`) | `FLOAT` | off (`0.5` when `--probpose_drop_occluded` is set) |
| `--probpose_drop_occluded` | Top-down | Drop keypoints predicted as self-occluded (`p_visible < --probpose_vis_threshold`) to `NaN` instead of keeping imputed coordinates with `visible=False` (alias `--probpose-drop-occluded`) | Flag | `false` |
| `--probpose_score_mode` | Top-down | Source for saved per-keypoint `PredictedPoint.score` values on ProbPose models: `peak` (raw heatmap peak, legacy default), `in_crop` (`p_in_crop`), `visible` (`p_visible`), or `peak_x_in_crop` (`peak * p_in_crop`). Replaces only the point scores, not the instance score (alias `--probpose-score-mode`) | `peak`, `in_crop`, `visible`, `peak_x_in_crop` | `peak` |
| `--probpose_save_metadata` | Top-down | Save ProbPose predictions into `PredictedInstance.metadata`: `none` (disabled), `eoks` (scalar `probpose_eoks` when available), or `all` (`probpose_eoks` plus JSON-encoded per-node `probpose_in_crop`, `probpose_visible`, and `probpose_oob` arrays, for the channels the head provides; **experimental**: this JSON layout will move to per-point columns). Saved metadata makes a default save write SLP format 3.0 (alias `--probpose-save-metadata`) | `none`, `eoks`, `all` | `none` |
| `--chirality_view` | Top-down | Handedness prior for view-factored chirality models: `auto` uses the predicted chirality; `positive` or `negative` forces that view prior (alias `--chirality-view`) | `auto`, `positive`, `negative` | `auto` |
| `--chirality_sign_enforce` | Top-down | Optional post-hoc 2D handedness guard on bilateral keypoints: `none` (default, off), `positive` (camera below the animal, ventral view), or `negative` (camera above, dorsal view). Swaps the left/right channels of an instance only when its observed 2D cross-product sign contradicts the target. The pairs are the head config's `chirality_bilateral_pairs` (`[left, right]`) when set, else the skeleton symmetries whose nodes are named left/right; the body axis is `chirality_anterior_node` / `chirality_posterior_node`, else `nose` / `tail_base` (alias `--chirality-sign-enforce`) | `none`, `positive`, `negative` | `none` |
| `--pose_nms_oks_threshold` | Top-down | Stage-2 Pose-OKS duplicate NMS threshold in `[0, 1]` for top-down inference (alias `--pose-nms-oks-threshold`) | `FLOAT` | None (off) |
| `--pose_nms_box_iou` | Top-down | Box-IoU threshold in `[0, 1]` for unconditional duplicate suppression when `--pose_nms_oks_threshold` is enabled (alias `--pose-nms-box-iou`) | `FLOAT` | `0.60` |
| `--trim_instances` / `--no-trim_instances` | Top-down with a box detector | Carry only the instance slots each batch of frames uses, instead of padding every frame to the detector's default cap of 100; no effect with `--max_instances`. Same predictions either way, trimming is faster (alias `--trim-instances` / `--no-trim-instances`) | Flag | `true` |
| `--boxes` | Top-down | Seed a top-down crop model (pass it alone) from boxes instead of a centroid model or detector: `gt`, a COCO detection results `.json`, or a `.slp` whose frames carry `PredictedBoundingBox`es (a `bbox_*` detector's output, or the input itself). Needs a `.slp` input. Without `--rescore`, a pose instance's score is its box's score (1 with `gt`); `--rescore` multiplies it by the mean keypoint score. See [COCO-Style Evaluation](../guides/coco-evaluation.md) | `gt`, `PATH` | None (off) |
| `--box_score_threshold` | Top-down | With `--boxes <file>`: drop boxes scoring below this | `FLOAT` | `0` |
| `--part_model` | Part stage | A part model (centered-instance crop model) run after the pose model on square crops built from each predicted instance's keypoints by `--part_crop_rule`; its points are appended to that instance. The `--probpose_*` and `--chirality_sign_enforce` options apply to the main model only. See [Part stage](../guides/part-stage.md) | `PATH` | None (no part stage) |
| `--part_crop_rule` | Part stage | A `.json` / `.yaml` crop rule for `--part_model`: `center`, `reference`, `reference_fallback`, `scale`, `fallback`, `fallback_scale`, `min_half_side`, and the per-video floor `session_floor` / `session_min_boxes` (see [The crop rule](../guides/part-stage.md#the-crop-rule)) | `PATH` | None |
| `--part_node_prefix` | Part stage | Predict only the part model's nodes with this name prefix | `STR` | None |
| `--part_peak_threshold` | Part stage | Peak threshold of `--part_model` | `FLOAT` | The model's own |
| `--part_prefix` | Part stage | Prefix for the part nodes in the merged skeleton | `STR` | None |
| `--part_streaming` | Part stage | **Experimental.** Run `--part_model` on each batch right after the pose stage (no second read of the frames), with a running crop floor instead of the whole-video floor; with `session_floor`, results depend on `--batch_size` (see [Streaming part stage](../guides/part-stage.md#streaming-part-stage-part_streaming)) | Flag | `false` |

Standard exported models bake grid peak finding into the graph and do no
sub-pixel refinement; refined-peaks `centered_instance` exports
(`--peak-refinement window_soft_argmax`) refine peaks in-graph and run natively
in `sleap-nn predict`. Exported models refuse `--flip_test`. See
[Sub-pixel refinement and flip-test](../guides/inference-guide.md#sub-pixel-refinement-and-flip-test).
See [Predicting a subset of nodes](../guides/inference-guide.md#predicting-a-subset-of-nodes)
for `--nodes` / `--node_prefix`.

Segmentation models (see [Running Inference](../guides/inference-guide.md#bottom-up-segmentation),
[Semantic segmentation](../guides/semantic-segmentation.md)):

| Option | Applies to | Description | Values | Default |
|--------|-----------|-------------|--------|---------|
| `--fg_threshold` | Bottom-up / semantic | Foreground probability threshold | `FLOAT` | `0.5` |
| `--min_mask_area` | Bottom-up / semantic | Drop masks smaller than this many original-image pixels | `INT` | `0` |
| `--mask_output` | Bottom-up / semantic | `mask` (RLE masks), `polygon` (simplified ROIs only), or `both` | `mask`, `polygon`, `both` | `mask` |
| `--polygon_epsilon` | Bottom-up | Polygon simplification tolerance, as a fraction of contour perimeter | `FLOAT` | `0.01` |
| `--center_nms_kernel` | Bottom-up | Odd window for instance-center NMS | `INT` | `3` |
| `--mask_cleanup` / `--no-mask_cleanup` | Bottom-up | Keep each mask's largest component and fill holes | Flag | `false` |
| `--mask_cleanup_radius` | Bottom-up | With `--mask_cleanup`: open→close radius (output-stride px) | `INT` | `0` |
| `--full_res_masks` / `--no-full_res_masks` | Bottom-up | Store masks at full image resolution instead of output stride | Flag | `false` |
| `--distance_gate_alpha` | Bottom-up | Drop pixels whose predicted center is farther than `alpha·sqrt(area/π)` from their instance's center | `FLOAT` | Unset (off) |
| `--merge_fragments` / `--no-merge_fragments` | Bottom-up | Re-join over-segmented pieces of one animal | Flag | `false` |
| `--merge_method` | Bottom-up | Merge algorithm (with `--merge_fragments`) | `greedy`, `multicut` | `greedy` |
| `--merge_thresholds` | Bottom-up | Decreasing affinity thresholds, comma-separated | `FLOATS` | `0.85,0.6,0.4` |
| `--merge_w_valley` / `--merge_w_offset` | Bottom-up | Weights of the center-valley / offset-agreement affinity terms | `FLOAT` | `1.0` / `0.25` |
| `--merge_dilate` | Bottom-up | Dilation iterations for the contact test (min 1) | `INT` | `1` |

SAM-prompted masks from existing poses (no trained segmentation model; see
[SAM-Prompted Segmentation](../guides/sam-inference-segmentation.md)):

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--mask_backend` | Make instance masks from the input `.slp`'s poses. Do not pass `--model_paths` | `sam`, `sam3` | None (off) |
| `--sam_checkpoint` | SAM1 checkpoint (required for `sam`) | `PATH` | None |
| `--sam_model_type` | SAM1 model type | `vit_h`, `vit_l`, `vit_b` | `vit_h` |
| `--sam3_model_id` | Hugging Face id of the gated SAM3 model | `STR` | `facebook/sam3` |
| `--sam_prompt_mode` | Prompt from all keypoints, one anchor point, or the instance box | `pose`, `centroid`, `box` | `pose` |
| `--sam_anchor_ind` | Anchor node index for `--sam_prompt_mode centroid` | `INT` | None |
| `--sam_disjointify_masks` | Make a frame's masks non-overlapping | Flag | `false` |
| `--overlay_path` | Write a review overlay PNG | `PATH` | None |

On a `.slp` without `--video_index`, `--frames` is ignored when one of the four
annotation filters above is given, and always with `--stream-to-file` (the command
says so). With `--video_index N` they combine: `--frames` are frame indices of
video `N`, and the filters keep those of them that match.

### Filtering

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--filter_min_visible_nodes` | Min visible keypoints required | `INT` | `0` |
| `--filter_min_visible_node_fraction` | Min fraction of skeleton nodes visible | `FLOAT` (0.0-1.0) | `0.0` |
| `--filter_min_mean_node_score` | Min mean confidence across visible nodes | `FLOAT` (0.0-1.0) | `0.0` |
| `--filter_min_instance_score` | Min overall instance score | `FLOAT` (0.0-1.0) | `0.0` |
| `--filter_overlapping` | Remove duplicate instances (greedy NMS) | Flag | `false` |
| `--filter_overlapping_method` | Overlap measure | `iou`, `oks` | `iou` |
| `--filter_overlapping_threshold` | Similarity above which the lower-scoring instance is dropped | `FLOAT` (0.0-1.0) | `0.8` |
| `--filter_min_centroid_distance` | Centroid-only de-duplication radius in pixels (use instead of `--filter_overlapping` for centroids) | `FLOAT` | `0` (off) |
| `--rescore` / `--no-rescore` | Instance score = stage-1 score (box score / centroid value) × mean of keypoint scores above `--rescore_threshold` (the COCO/mmpose protocol for `--boxes` runs) | Flag | off, also with `--boxes` |
| `--rescore_threshold` | Keypoint-score threshold for `--rescore` | `FLOAT` | `0.2` |
| `--oks_nms` | Drop an instance whose OKS with a higher-scoring instance in the frame exceeds this (mmpose `oks_nms`, per-node sigmas, mean crop-window area) | `FLOAT` | `0` (off) |
| `--oks_sigmas` | Per-node sigmas for `--oks_nms` | `coco`, `crowdpose`, `ochuman`, `FLOAT` or a comma list | by node name |

!!! note "Processing order"
    `--max_instances` (forward pass) → rescoring (`--rescore`) → node count filter → confidence filter → OKS-NMS (`--oks_nms`) → overlap filter → centroid-distance filter → tracking. In track-only mode the `--filter_*` options are accepted but **not** applied; the existing predictions are tracked as they are. See [Post-Processing Filters](../guides/post-processing-filters.md).

### Tracking

These are the options of the default `classic` tracker. See the [tracking
guide](../guides/tracking.md#tracking-parameters) for details.

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--tracking_window_size` | Frames (or, with `local_queues`, instances per track) to match against | `INT` | `5` |
| `--candidates_method` | Candidate selection method | `fixed_window`, `local_queues` | `fixed_window` (`local_queues` for `--features embeddings`, mask tracking, or with `--max_tracks`) |
| `--max_tracks` | Maximum track count (auto-selects `local_queues`) | `INT` | None |
| `--features` | Features for matching. Unset: `centroids` for single-node skeletons, `masks` for segmentation-only output | `keypoints`, `centroids`, `bboxes`, `masks`, `embeddings` | `keypoints` |
| `--scoring_method` | Similarity scoring method. Unset: `euclidean_dist` for single-node skeletons, `mask_iou` for masks, `cosine_sim` for `--features embeddings` | `oks`, `cosine_sim`, `iou`, `mask_iou`, `euclidean_dist` | `oks` |
| `--scoring_reduction` | How several scores for one track are combined | `mean`, `max`, `robust_quantile` | `mean` |
| `--robust_best_instance` | Quantile for a robust track score; `1` uses the max | `FLOAT` (0-1] | `1.0` |
| `--track_matching_method` | Assignment algorithm | `hungarian`, `greedy` | `hungarian` |
| `--min_new_track_points` | Don't start a track for an instance with fewer points | `INT` | `0` |
| `--min_match_points` | Minimum non-NaN points for a match candidate | `INT` | `0` |
| `--oks_stddev` | OKS keypoint spread | `FLOAT` | `0.025` |
| `--appearance_weight` | Blend re-ID appearance into the geometric score ([details](../guides/embedding-tracking.md#blending-appearance-with-geometry)) | `FLOAT` in `[0, 1]` | `0.0` |
| `--euclidean_scale` | Pixel scale for blending appearance into `euclidean_dist` | `FLOAT` | None |
| `--link_tracklets` | Identity linking after tracking each video ([details](../guides/tracking.md#identity-linking-long-term-identity-memory)) | Flag | `false` |
| `--use_flow` | Optical-flow motion model | Flag | `false` |
| `--of_img_scale` / `--of_window_size` / `--of_max_levels` | Optical-flow image scale, window size and pyramid levels | `FLOAT` / `INT` / `INT` | `1.0` / `21` / `3` |
| `--use_kalman` | Kalman-filter motion model (needs a target instance count: `--tracking_target_instance_count`, else `--max_instances`) | Flag | `false` |
| `--kf_track_features` | What the Kalman filter tracks | `centroid`, `keypoints` | `centroid` |
| `--kf_init_frame_count` | Warm-up frames before the filters are fit | `INT` | `10` |
| `--kf_node_indices` | Node indices to track (comma-separated) | `STR` | All nodes |
| `--kf_reset_gap_size` | Missed frames after which a track's filter is reset | `INT` | `5` |
| `--tracking_target_instance_count` | Target instances per frame. Unset: `--max_instances` is used by `--use_kalman`, `--tracking_pre_cull_to_target` and `--post_connect_single_breaks` | `INT` | None |
| `--tracking_pre_cull_to_target` | Cull instances above the target count before tracking | `INT` | `0` |
| `--tracking_pre_cull_iou_threshold` | IoU for that pre-tracking cull | `FLOAT` | `0` |
| `--tracking_clean_instance_count` | Target instance count for cleaning after tracking | `INT` | `0` |
| `--tracking_clean_iou_threshold` | IoU for that post-tracking cull | `FLOAT` | `0` |
| `--post_connect_single_breaks` | Join a break where exactly one track is lost and one new track starts (needs a target count: `--tracking_target_instance_count`, else `--max_instances`; without `--max_tracks`, `--max_instances` also sets `max_tracks`) | Flag | `false` |

!!! note "`--max_tracks` requires `local_queues`"
    With the classic tracker, `--max_tracks` is honored only by `local_queues`;
    `fixed_window` ignores it. Setting it auto-selects `candidates_method
    local_queues` (logged at INFO), so you do not need to set
    `--candidates_method` yourself.

#### Modern MOT trackers

`--tracker` selects one of the [modern MOT
trackers](../guides/tracking.md#modern-mot-trackers). These options apply only to
those trackers. Unset options take the tracker's preset value (`animal` preset
shown). Giving a classic-only option to a MOT tracker, or a MOT-only option to
`classic`, is an error; the one exception is `--mot_param time_base=...` /
`body_size=...` with `classic --link_tracklets`, which its identity linking reads.

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--tracker` | Tracking algorithm | `classic`, `sort`, `deepsort`, `strongsort`, `bytetrack`, `botsort`, `ocsort`, `deepocsort` | `classic` |
| `--track_buffer` | Steps a lost track is kept for re-association | `INT` | `30` (`paper` preset: `1` for `sort`) |
| `--min_hits` | Matches before a track is confirmed (earlier detections then labeled) | `INT` | `3` (`2` for `bytetrack`, `botsort`) |
| `--track_high_threshold` | Score above which a detection is high-confidence | `FLOAT` in `[0, 1]` | per tracker |
| `--track_low_threshold` | Detections scoring at or below this are ignored | `FLOAT` in `[0, 1]` | `0.1` |
| `--new_track_threshold` | Minimum score to start a track | `FLOAT` in `[0, 1]` | per tracker |
| `--min_match_similarity` | Minimum geometric similarity for a first-stage match | `FLOAT` in `[0, 1]` | `0.3` (`0.2` for `bytetrack`, `botsort`) |
| `--appearance_threshold` | Appearance trackers (`deepsort`, `strongsort`, `botsort`, `deepocsort`): minimum cosine, or `auto` (calibrated per video) | `auto`, `FLOAT` in `[-1, 1]` | `auto` |
| `--link_tracklets` | Identity linking after tracking each video | Flag | `false` |
| `--max_tracks` | Known number of animals: closed-set identity linking, at most N tracks per video | `INT` | `None` |
| `--mot_param` | Override any MOT parameter, e.g. `preset=paper`, `score_mode=none`, `use_byte=true`, `normalize_scores=false` (thresholds on raw scores instead of per-video normalized ones), `body_size=40` (animal size in px, e.g. for centroid-only models) (repeatable). With `classic`: only `time_base` / `body_size`, with `--link_tracklets` | `KEY=VALUE` | — |
| `--scoring_method` | Geometric similarity | `iou`, `oks`, `euclidean_dist` (centroid) | auto |
| `--oks_stddev` | OKS spread for `--scoring_method oks` (refused with any other similarity) | `FLOAT` | `0.1` |
| `--features` | Carrier to track (one the labels do not hold is an error) | `keypoints`, `masks` | auto |

### Volumetric 3D (`centered_volume`)

With a `centered_volume` model in `-m`, `predict` reads an `.slp` with a recording
session (calibrated cameras and their videos) and writes 3D: a `PredictedInstance3D` on
every instance group of the output `.slp`, and LUC3D's `.vol3d.h5`. Add
`-m centroid -m centered_instance` to run 2D on frames that have no instance groups;
`--max_instances` then caps the animals matched per frame. See
[Volumetric 3D](../guides/volumetric-3d.md).

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--vol3d` | Path of the `.vol3d.h5` (one file per session when there are several) | `PATH` | next to `-o` |
| `--volume_passes` | Volume passes; `auto` is 2 when the cube is centred on other nodes than the 2D model's anchor, else 1 | `auto`, `1`, `2` | `auto` |
| `--allow_other_ci` | Accept a centered-instance model other than the one the volume was trained on (a retrained 2D model of the same rig) | Flag | `false` |
| `--chains` | JSON file of skeleton chains for LUC3D's skeleton check, written into the `.vol3d.h5` | `PATH` | None |
| `--cov_scale` | Write this `cov_scale` instead of measuring it on the run | `FLOAT` | measured |
| `--volume_batch_size` | Animals per batch of the 3D network (fixed; the last batch is padded) | `INT` | `16` |

### Exported Models and Performance

`predict` auto-detects exported models: if `--model_paths`/`-m` points to a
directory containing `model.onnx` or `model.trt`, it runs the exported-model
runtime instead of loading a trained checkpoint.

On a standard exported model, the peak threshold and refinement, preprocessing
overrides, checkpoint paths, `--anchor_part`, `--centroid_only`, the PAF options
`--max_edge_length_ratio` / `--dist_penalty_weight` / `--n_points`, and the
segmentation options and `--bbox_nms_iou` were baked in at export time or do not
exist there: they are ignored without a warning. Refined-peaks
`centered_instance` exports (`--peak-refinement window_soft_argmax`, alone or
paired with an exported detector/centroid directory) run natively and honor
`--peak_threshold`, `--probpose_threshold`, `--probpose_vis_threshold`,
`--probpose_drop_occluded`, `--probpose_score_mode`, `--probpose_save_metadata`,
`--chirality_view`, `--chirality_sign_enforce`, `--pose_nms_oks_threshold`, and `--pose_nms_box_iou` post-graph; exported
keypoint `bbox_detr` detectors also honor `--bbox_vis_beta`, `--peak_threshold`,
and `--bbox_nms_iou`. `--nodes` / `--node_prefix` keep the selected nodes of the
full graph's outputs (`single_instance`, `centered_instance` and combined top-down
exports). `--boxes` and `--flip_test` stop with an error on an exported model
directory;
`--memory_format` is ignored with a warning, and frames are uploaded to the GPU only
with an explicit `--upload_batches`. `--max_instances`, `--min_instance_peaks`,
`--min_line_scores`, `--centroid_output`, `--paf-workers`, the filters and tracking
still apply. `--precision bf16` / `fp16` is refused: an exported model keeps the
precision it was exported with. See [Running exported models](../guides/inference-guide.md#running-exported-models-onnxtensorrt).

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--runtime` | Exported-model runtime; `auto` prefers TensorRT on a CUDA device and takes ONNX otherwise (ignored for checkpoints) | `auto`, `onnx`, `tensorrt` | `auto` |
| `--upload_batches` / `--no-upload_batches` | CUDA: copy each batch of frames to the GPU before preprocessing, so the resize / letterbox, the crops' frame-size match and the cropping run there instead of on the CPU. Every pipeline built from `--model_paths` (checkpoints and network-only export folders); with `--part_streaming` the part model cuts its crops from the same GPU copy. Results are not bit-identical to the CPU resize, which `--no-upload_batches` gives. See [Performance](../guides/inference-performance.md#batches-on-the-gpu-upload_batches) | Flag | On with a CUDA device, unless a batch takes more than 1/32 of the free GPU memory (`--upload_batches`: whatever its size); off for a single exported model directory |
| `--pinned_decode` / `--no-pinned_decode` | While batches are uploaded, decode video files straight into page-locked (pinned) host memory, which saves a copy. Same results. Holds up to 4 batches of memory that can't be swapped out. See [Performance](../guides/inference-performance.md#batches-on-the-gpu-upload_batches) | Flag | `true` |
| `--tensorrt_wait` | Wait for each TensorRT engine to finish before going on, instead of going on while the GPU computes. Same results, a little slower; for timing or debugging. See [Performance](../guides/inference-performance.md#waiting-for-tensorrt-engines-tensorrt_wait) | Flag | `false` |
| `--video_plugin` | sleap-io's default video plugin for the run: decodes the videos that do not name a plugin of their own, as a video saved in a `.slp` may. PyAV usually decodes faster than OpenCV; the two can decode some pixels differently, so predictions can differ slightly. From Python: `sio.set_default_video_plugin("pyav")`. See [Performance](../guides/inference-performance.md#video-decoding-video_plugin) | `opencv`, `pyav` | sleap-io's choice (OpenCV, but PyAV for AV1 video when PyAV is installed) |
| `--memory_format` | Model weight layout of every checkpoint model, the part model included; `channels_last` is faster on NVIDIA GPUs (ignored, with a warning, for an exported model directory) | `contiguous`, `channels_last` | `contiguous` |
| `--precision` | CUDA: `bf16` / `fp16` run every model's forward pass under `torch.autocast` (weights and outputs stay fp32); `32` is strict fp32. Results differ slightly from fp32. No effect on CPU / MPS, with a warning. Checkpoints only: refused when every model is exported (an exported model keeps the precision it was exported with). Experimental: `bf16-encoder` / `fp16-encoder` run only each model's encoder under autocast and the decoder and heads in fp32. See [Performance](../guides/inference-performance.md#reduced-precision-precision) | `32`, `bf16`, `fp16`, `bf16-encoder`, `fp16-encoder` | `32` |
| `--paf-workers` | CPU worker processes for bottom-up PAF grouping (`0` = in-process). `--cpu-workers` is a deprecated alias | `INT` | `0` |

### Examples

```bash
# Single model (single-instance or bottom-up)
sleap-nn predict -i video.mp4 -m models/bottomup/

# Top-down (two models)
sleap-nn predict -i video.mp4 -m models/centroid/ -m models/centered_instance/ -o predictions.slp

# With tracking
sleap-nn predict -i video.mp4 -m models/bottomup/ -t

# Track-only (no inference)
sleap-nn predict -i labels.slp -t

# Filter overlapping + tracking
sleap-nn predict -i video.mp4 -m models/bottomup/ --filter_overlapping -t

# Modern MOT tracker: retrack existing predictions with ByteTrack
sleap-nn predict -i labels.slp -t --tracker bytetrack

# Exported model directory (auto-detected) with TensorRT
sleap-nn predict -m exports/model -i video.mp4 --runtime tensorrt -o predictions.slp

# Also write a SLEAP Analysis HDF5 file
sleap-nn predict -i video.mp4 -m models/bottomup/ --output_format slp --output_format analysis_h5
```

---

## `sleap-nn track`

!!! warning "Legacy pipeline"
    `sleap-nn track` runs the older legacy inference pipeline (`sleap_nn.legacy_predict.run_inference`).
    It is still supported, but [`sleap-nn predict`](#sleap-nn-predict) is the
    recommended command.

```bash
sleap-nn track --data_path INPUT --model_paths MODEL [OPTIONS]
```

`track` accepts a subset of `predict`'s options, with the same meanings: the
essential, input/frame-selection, preprocessing, peak-finding, bottom-up PAF
grouping, filtering and classic-tracker options above, plus `--gui` and
`--queue_maxsize` (size of the frame-buffer queue, default `32`). It does
**not** support:

- exported ONNX/TensorRT models (`--runtime`), `--upload_batches`, `--pinned_decode`, `--tensorrt_wait`, `--memory_format`, `--precision`, `--paf-workers`, `--stream-to-file`
- `--centroid_peak_threshold`, the `--peak-conf-threshold` alias (use `--peak_threshold`) and `--filter_min_centroid_distance`
- centroid-only output, segmentation, box detectors and SAM masks
- the modern MOT trackers (`--tracker` and its options), `--link_tracklets`, `--appearance_weight` / `--euclidean_scale`
- `--output_format`, `--embed`, `--restore_source_videos`, `--save_embeddings`, remote inputs (`--headers`, `--stream-mode`)

It does take the `.slp` save options `--slp_version`, `--compression` and
`--unlabeled_as` (see [Output Options](#output-options)). It refuses
`--image_format` and `--image_quality`, since `track` never embeds frames.

The default output name is the same as `predict`'s (`video.mp4` →
`video.predictions.slp`). Differences in behavior:

- The classic-tracker defaults are fixed (`--candidates_method fixed_window`, `--features keypoints`, `--scoring_method oks`) instead of being chosen from the model type.
- In track-only mode (a `.slp` input with `-t` and no `-m`), `track` applies the `--filter_*` options (node count, confidence, overlap) to the existing predictions before tracking; `predict` currently does not.

---

## `sleap-nn eval`

Evaluate predictions against ground truth.

```bash
sleap-nn eval --ground_truth_path GT --predicted_path PRED [OPTIONS]
```

### Options

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--ground_truth_path` | `-g` | Ground truth labels | `PATH` | Required |
| `--predicted_path` | `-p` | Predicted labels | `PATH` | Required |
| `--save_metrics` | `-s` | Save metrics to .npz | `PATH` | None |
| `--oks_stddev` | | OKS standard deviation | `FLOAT` | `0.025` |
| `--oks_scale` | | Scale factor for OKS calculation | `FLOAT` | None |
| `--match_threshold` | | Instance matching threshold | `FLOAT` | `0.0` |
| `--match_method` | | Matcher: `oks` (full skeleton), `centroid` (point distance), `mask` (mask IoU), `semantic` (whole-frame foreground), `bbox` (COCO-style box AP), `auto` (from the prediction type) | `CHOICE` | `auto` |
| `--anchor_part` | | Centroid mode: GT node used as the ground-truth centroid | `STR` | None |
| `--centroid_method` | | Centroid mode: how GT centroids are computed (pass the model's own setting) | `center_of_mass`, `bbox_center`, `geometric_median`, `anchor` | anchor node if `--anchor_part`, else mean of visible nodes |
| `--centroid_fallback` | | Centroid mode: method used when the `--anchor_part` node is not visible | `center_of_mass`, `bbox_center`, `geometric_median` | `center_of_mass` |
| `--bbox_source` | | Box mode: where GT boxes come from (pass the model's `data_config.bbox_source`) | `auto`, `bboxes`, `instances`, `masks` | `auto` |
| `--bbox_padding` | | Box mode: padding (px) on GT boxes derived from poses or masks | `FLOAT` | `0.0` |
| `--user_labels_only` / `--no-user_labels_only` | | Only evaluate user-labeled | Flag | `True` |
| `--count_unmatched_as_fp` / `--no-count_unmatched_as_fp` | | Count unmatched predictions as false positives in `oks_voc.*` | Flag | off |
| `--coco` / `--no-coco` | | Also compute the `coco.*` metrics (saved under `metrics["coco_metrics"]`). See [COCO-Style Evaluation](../guides/coco-evaluation.md) | Flag | off |
| `--oks_sigmas` | | Per-node sigmas: `coco`, `crowdpose`, `ochuman`, `provenance` (the GT file's `node_sigmas`), `auto`, one float, or a comma-separated list (one per node). Also replaces `--oks_stddev` in the legacy metrics | `STR` | by node name |
| `--coco_protocol` | | Dataset protocol preset for `--coco`: `auto` (from the GT file's provenance `dataset`), `coco`, `ochuman`, `crowdpose`, or `none` | `auto`, `coco`, `ochuman`, `crowdpose`, `none` | `auto` |
| `--coco_area_source` | | GT area for `--coco`: `meta`, `bbox` (0.53 × box), `keypoints`, `auto` (meta → bbox → keypoints) | `auto`, `meta`, `bbox`, `keypoints` | the protocol's |

### Example

```bash
sleap-nn eval -g ground_truth.slp -p predictions.slp -s metrics.npz
```

---

## `sleap-nn eval-tracking`

Score whether tracks keep the right identity, against tracked ground truth. It
reports sleap-nn's identity metrics (ID switches, IDF1, MT/PT/ML, fragmentation,
purity, coverage). It also reports TrackEval-faithful CLEAR-MOT, IDF1 and HOTA,
saved under the `"mot"` key. See [Evaluating Identity
Persistence](../guides/tracking.md#evaluating-identity-persistence).

```bash
sleap-nn eval-tracking --ground_truth_path GT --predicted_path PRED [OPTIONS]
```

### Options

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--ground_truth_path` | `-g` | Tracked ground-truth labels | `PATH` | Required |
| `--predicted_path` | `-p` | Tracked predicted labels | `PATH` | Required |
| `--save_metrics` | `-s` | Save metrics to .json | `PATH` | None |
| `--carrier` | | What carries identity | `auto`, `pose`, `mask` | `auto` |
| `--match_threshold` | | Minimum OKS / mask IoU to match; maximum centroid distance (px) for single-node skeletons | `FLOAT` | `0.5` (`50` px) |
| `--mt_threshold` / `--ml_threshold` | | Coverage cuts for mostly-tracked / mostly-lost (legacy identity block; the `mot` block keeps TrackEval's fixed 0.8 / 0.2) | `FLOAT` | `0.8` / `0.2` |
| `--oks_stddev` | | OKS keypoint spread used to match poses | `FLOAT` > 0, finite | `0.025` |
| `--user_labels_only` / `--no-user_labels_only` | | Drop predicted detections from the ground-truth side | Flag | `False` |
| `--global_identity` / `--per_video_identity` | | Score track names as identities shared across videos | Flag | per video |

### Example

```bash
sleap-nn eval-tracking -g ground_truth.slp -p tracked.slp -s tracking_metrics.json
```

---

## `sleap-nn export`

Export models to ONNX, TensorRT, or a stripped, pickle-free `safetensors` weights-only directory.

```bash
sleap-nn export MODEL_PATH [MODEL_PATH_2] [-o OUTPUT_DIR] [OPTIONS]
```

### Options

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--output` | `-o` | Output directory | `PATH` | `<model dir>/exported` (top-down: `<centroid dir>/exported_topdown`; safetensors: `<model dir>_safetensors`) |
| `--format` | `-f` | Export format | `onnx`, `tensorrt`, `both`, `safetensors` | `onnx` |
| `--precision` | | TensorRT precision. `mxfp8` / `nvfp4` are **experimental** block-scaled precisions for Blackwell GPUs (TensorRT >= 11, compute capability >= 10.0; `--format tensorrt` or `both`) that quantize the plain-ViT encoder's linear layers (see [MXFP8 and NVFP4](../guides/export.md#mxfp8-and-nvfp4-blackwell)) | `fp32`, `fp16`, `tf32`, `bf16`, `mxfp8`, `nvfp4` | `fp16` |
| `--calibration` | | `--precision nvfp4`: labels (`.slp`, repeatable) whose frames calibrate each quantized layer's activation range at the export's input size (box detectors). Use held-out labels. Max-merged with a QAT model's saved ranges | `PATH` | none |
| `--calibration-frames` | | With `--calibration`: frames used, evenly spaced over the files | `INT` | `16` |
| `--act-amax` | | `--precision nvfp4`: JSON of per-layer activation ranges, e.g. the `nvfp4_act_amax.json` written by [quantization-aware training](../guides/quantization-aware-training.md) | `PATH` | the model's own (checkpoint entry, else `nvfp4_act_amax.json` beside it) |
| `--quant-targets` | | `--precision mxfp8` / `nvfp4`: glob(s) on module names of the linear layers to quantize (repeatable), e.g. `backbone.enc.*.mlp.fc*` | `STR` | every linear layer of the plain-ViT encoder |
| `--max-instances` | | Max instances per frame | `INT` | `20` |
| `--peak-refinement` | | **Experimental**, `centered_instance` (not `--network-only`): `window_soft_argmax` exports a float32 graph that refines each node's peak in the graph (`peaks_px`, `peak_vals`, plus `imcorr_xy`, `probpose`, `probpose_eoks`, `chirality` when present; no threshold applied in-graph). Runs natively in `sleap-nn predict` / `Predictor.from_export_dir`. See [Refined-peaks graph](../guides/topdown-pose-options.md#refined-peaks-graph) | `none`, `window_soft_argmax` | `none` |
| `--soft-argmax-window` / `--soft-argmax-beta` | | Its window side and inverse temperature | `INT` / `FLOAT` | `5` / `8.0` |
| `--fuse-bn` / `--no-fuse-bn` | | Fold `Conv2d`/`ConvTranspose2d` + `BatchNorm2d` pairs before ONNX tracing so exported graphs contain zero `BatchNormalization` nodes | Flag | `--fuse-bn` |
| `--export-confmaps` | | With `--peak-refinement window_soft_argmax`: also emit raw confidence maps (`confmaps`) for external scorers | Flag | `false` |
| `--export-query-features` | | `bbox_detr` only: also emit final decoder query embeddings (`pred_query_features`, shape `(batch, num_queries, hidden_dim)`) for external scorers | Flag | `false` |
| `--max-batch-size` | | Max batch size | `INT` | `8` |
| `--opt-batch-size` | | TensorRT: batch the engine's kernels are tuned for (profile `opt`; for throughput, the batch you run); ignored for `--format onnx` (noted in the metadata). Unset, the engine is tuned for batch 1 | `INT` | unset |
| `--strongly-typed` | | **Experimental.** TensorRT 10.x: build fp16 / bf16 strongly typed, with the precision in the graph, as TensorRT 11 always does (see [Precision](../guides/export.md#tensorrt-precision)) | Flag | `false` |
| `--force-precision` | | Build fp16 / bf16 even for a family whose reduced-precision engines fail its fp32 graph (multi-class bottom-up; see [Precision](../guides/export.md#tensorrt-precision)) | Flag | `false` |
| `--fp32-attention-logits` / `--no-fp32-attention-logits` | | **Experimental.** With `--precision fp16`, strongly typed: keep each attention block's logits product (Q.K^T) in fp32 (see [fp16 for ViT backbones](../guides/export.md#fp16-for-vit-backbones-fp32-attention-logits)) | Flag | on for plain-ViT backbones, off otherwise |
| `--input-dtype` | | Box detectors and `--network-only` exports: dtype of the graph's image input (`float32` receives the checkpoint path's own input; `auto` = `float32` for `bbox_detr`, `uint8` otherwise) | `auto`, `uint8`, `float32` | `auto` |
| `--network-only` | | `centered_instance` only: export the network alone (crop in, raw confidence maps out; no peak finding baked in), for `sleap-nn predict` to load in place of the checkpoint (see [network-only exports](../guides/export.md#detector-box-scaled-top-down-part-stage-network-only-exports)) | Flag | `false` |
| `--peak-threshold` | | Peak threshold: baked into the graph for pose and centroid models; for box detectors the score threshold, stored in `export_metadata.json` and applied on the host | `FLOAT` | `0.2` |
| `--device` | | Device used for export | `STR` | `cpu` |
| `--verify` / `--no-verify` | | Validate the exported ONNX graph (`onnx.checker`) | Flag | `--verify` |
| `--opset-version` | | ONNX opset | `INT` | `17` |
| `--input-scale` | | Input scale (unset: training config) | `FLOAT` | None |
| `--input-height` / `--input-width` | | Fixed input size (`bbox_detr`: validated as positive multiples of the detector token stride) | `INT` | None |
| `--crop-size` | | Top-down crop size (unset: training config) | `INT` | None |
| `--max-peaks-per-node` | | Bottom-up: peak candidates kept per node | `INT` | `20` |
| `--n-line-points` | | Bottom-up: points sampled along each PAF line | `INT` | `10` |
| `--max-edge-length-ratio` | | Bottom-up: longest expected edge, as a fraction of image size | `FLOAT` | `0.25` |
| `--dist-penalty-weight` | | Bottom-up: weight of the edge-length penalty | `FLOAT` | `1.0` |
| `--workspace-size-gb` | | TensorRT builder workspace (GB) | `FLOAT` | exporter default |
| `--scrub-paths` / `--no-scrub-paths` | | Safetensors export: scrub local filesystem paths and private W&B run identifiers from exported `training_config.yaml` (secrets like `wandb.api_key` are always removed) | Flag | `--scrub-paths` |
| `--overwrite` | | Safetensors export: replace an existing `model.safetensors` in the output directory | Flag | `false` |

### Examples

```bash
# ONNX only
sleap-nn export models/bottomup -o exports/ --format onnx

# Both formats
sleap-nn export models/bottomup -o exports/ --format both

# Top-down (two models)
sleap-nn export models/centroid models/instance -o exports/

# Stripped, pickle-free weights-only directory for sharing
sleap-nn export models/my_run -o shared_model/ --format safetensors
```

!!! note "Running exported models"
    Inference on exported ONNX/TensorRT models is handled by `sleap-nn predict` — pass the export directory via `-m` and pick the runtime with `--runtime`. See [`sleap-nn predict`](#sleap-nn-predict) above.

---

## `sleap-nn share`

!!! warning "Experimental"
    This feature is experimental and may change in future releases.

Upload trained models to [SLEAP Share](https://slp.sh). The models given become one
upload with one URL, which goes straight into
[`sleap-nn predict -m`](#models-from-a-url).

```bash
sleap-nn share MODEL_DIR [MODEL_DIR ...] [--name NAME] [--no-preview] [--yes] [--dry-run]
```

It needs the `sleap-share` package and a login:

```bash
pip install "sleap-nn[share]"
sleap-share login
```

### Options

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--name` | Name for the upload, shown as `<your GitHub login>/<name>`: up to 64 lowercase letters, digits, `.`, `_` and `-` | `STR` | No name |
| `--no-preview` | Do not upload the preview (`preview.jpg`, `preview.gt.json`, `preview.pred.json`) a model directory may have: an image from the training data, with its labels and the model's predictions | Flag | `false` |
| `--yes`, `-y` | Upload without asking. Needed where there is no terminal to ask in, such as in a script | Flag | `false` |
| `--dry-run` | List the files that would be uploaded and stop. Needs no login | Flag | `false` |

Each `MODEL_DIR` is a trained model directory, or its
[safetensors export](#sleap-nn-export). The weights, training config, metrics and
training log are uploaded; checkpoints, training labels files, other text files and
subfolders are not. All files are listed, and you are asked, before anything is
uploaded.

!!! warning "The preview is an image from your data"
    Training saves a [dataset preview](../configuration/trainer.md#dataset-preview) in
    the model directory: one frame of the validation or training data, with its labels
    and the model's predictions. It is uploaded with the model and shown on the model
    page. Use `--no-preview` to leave it out. It is also left out if the model was
    trained with `trainer_config.save_preview: false`.

    From Python, `sleap_nn.share.share_models` uploads without asking, and leaves the
    preview out unless called with `preview=True`.

!!! warning "Anyone with the link can download the models"
    Local paths and private W&B identifiers are removed from the training config, and
    local paths from the metrics. The rest of the config, such as the run name and the
    skeleton, is shown on the model page.

### Example

```bash
sleap-nn share models/centroid models/centered_instance --name animal-topdown
```

It ends with the link to share and the line that runs the models:

```
talmo/animal-topdown: https://slp.sh/talmo/animal-topdown
Anyone with this link can download the models. To run them:
sleap-nn predict -i video.mp4 -m https://slp.sh/talmo/animal-topdown
To pin these exact files, append #sha256=<hex> to the model link.
```

The link to the page is the model link: `-m` loads the archive behind it
(`<link>/models.zip`, which sleap-nn before 0.4.0a4 has to be given in full).
Without `--name`, the link is a short code (`https://slp.sh/<code>`).

---

## `sleap-nn config`

!!! warning "Experimental"
    This feature is experimental and may change in future releases.

Generate training configuration files interactively or automatically.

```bash
sleap-nn config SLP_PATH [OPTIONS]
```

### Options

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--output` | `-o` | Output path for config file(s) | `PATH` | `<slp_name>_config.yaml` |
| `--auto` | | Auto-generate without interactive TUI | Flag | `false` |
| `--pipeline` | | Model pipeline type | `single_instance`, `bottomup`, `topdown`, `multi_class_bottomup`, `multi_class_topdown`, `centroid`, `bbox_centernet`, `bbox_ssd`, `bbox_detr`, `topdown_bbox_centernet`, `topdown_bbox_ssd`, `topdown_bbox_detr` | Auto-detected |
| `--gpu_memory_gb` | | GPU memory of the training machine, or `auto` to read the first visible GPU. With it, multi-animal top-down data whose `bbox_detr` run fits is recommended `topdown_bbox_detr` (the TUI always reads the GPU) | `FLOAT`, `auto` | Not considered |
| `--show-yaml` | | Print YAML to stdout instead of saving | Flag | `false` |

### Modes

#### Interactive TUI

Launch an interactive terminal UI to configure training:

```bash
sleap-nn config labels.slp
```

#### Auto Mode

Generate a config with smart defaults based on your data:

```bash
sleap-nn config labels.slp --auto -o config.yaml
```

### Examples

```bash
# Interactive configuration
sleap-nn config labels.slp

# Auto-generate with defaults
sleap-nn config labels.slp --auto

# Auto-generate with custom output
sleap-nn config labels.slp --auto -o my_config.yaml

# Auto-generate with overrides
sleap-nn config labels.slp --auto --pipeline bottomup

# DETR box detector + box-scaled centered-instance pair
sleap-nn config labels.slp --auto --pipeline topdown_bbox_detr -o animals.yaml

# Let the recommender consider this machine's GPU (may pick topdown_bbox_detr)
sleap-nn config labels.slp --auto --gpu_memory_gb auto

# Preview YAML without saving
sleap-nn config labels.slp --auto --show-yaml
```

### Output

For **top-down** pipelines, two config files are generated:

- `<name>_centroid.yaml` - Centroid model config
- `<name>_centered_instance.yaml` - Centered instance model config

The box-detector top-down pipelines (`topdown_bbox_centernet` / `topdown_bbox_ssd` /
`topdown_bbox_detr`) write `<name>_bbox_centernet.yaml` (or `<name>_bbox_ssd.yaml`,
`<name>_bbox_detr.yaml`) and a `<name>_centered_instance.yaml` with box-scaled crops.

For other pipelines, a single config file is generated.

See the [Config Generator Guide](../guides/config-generator.md) for detailed usage.

---

## `sleap-nn import-rfdetr`

Convert an RF-DETR detection checkpoint into a `bbox_detr` model directory
(`training_config.yaml` + `best.ckpt`) that `predict` loads like a trained model
and `init_from` can fine-tune. See the [DETR box detector guide](../guides/bbox-detr.md#import-rf-detr).

```bash
sleap-nn import-rfdetr MODEL -o OUTPUT_DIR [OPTIONS]
```

`MODEL` is a size, `nano`, `small`, `medium` or `large` (the Apache-2.0
`Roboflow/rf-detr-*` checkpoints on the HF Hub), an HF Hub id, or a local directory
with `config.json` and `model.safetensors`. The model keeps RF-DETR's 91 COCO-id
classes and its square squash resize at the checkpoint's resolution. Needs
`huggingface_hub` and `safetensors` (`sleap-nn[backbones]`).

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--output` | `-o` | Model directory to write | `PATH` | Required |
| `--revision` | | HF Hub revision of the checkpoint | `TEXT` | `None` |
| `--overwrite` | | Replace an existing model in the directory | Flag | `false` |

```bash
sleap-nn import-rfdetr medium -o models/rfdetr-medium
sleap-nn predict -m models/rfdetr-medium -i video.mp4
```

---

## `sleap-nn detect-boxes`

!!! warning "Experimental"
    Training on detector-box crops (`sleap-nn detect-boxes`, then
    `crop_bbox_source: detector`) may change or be removed without a deprecation
    period. In the developers' test its gain over ground-truth-box crops was within
    noise.

Run a `bbox_*` detector over every labeled frame (or read existing detections),
match the detections to each frame's ground-truth animals and write a copy of the
labels with one `PredictedBoundingBox` per detection, linked to its matched
instance. Train a centered-instance model on the result with
`preprocessing.crop_bbox_source: detector` so its training crops look like
inference crops ([Detector-box crops](../guides/warp-data-path.md#detector-box-crops)).

```bash
sleap-nn detect-boxes -i LABELS.slp (-m MODEL | --detections DETS.json | --detection_chunks DIR) [OPTIONS]
```

Matching: Hungarian on IoU per frame between detections scoring at least
`--score_threshold` and the ground truth (non-crowd user boxes of `--category`,
plus the keypoint extent of pose instances without a linked box); pairs with IoU
above `--min_iou` are kept. Match statistics go into
`provenance["detector_boxes"]` and `<output>.json`.

| Option | Short | Description | Values | Default |
|--------|-------|-------------|--------|---------|
| `--data_path` | `-i` | Input labels | `PATH` | Required |
| `--output_path` | `-o` | Output labels | `PATH` | `<input>.<tag>.slp` |
| `--model_path` | `-m` | `bbox_*` model directory to run | `PATH` | `None` |
| `--detections` | | COCO detection-results JSON, matched to frames by `file_name` or `image_id` | `PATH` | `None` |
| `--detection_chunks` | | Directory of `chunk_*.npz` files from an earlier detector pass (with `--image_list`) | `PATH` | `None` |
| `--image_list` | | Image list (one path per line) the chunks were made from | `PATH` | `None` |
| `--detector_id` | | The boxes' `source` | `TEXT` | Model dir name, JSON stem or chunk model id |
| `--tag` | | Output name tag | `TEXT` | `bboxdetr` (model), `dets` (otherwise) |
| `--category` | | Ground-truth category, detector class and the new boxes' category. A single-class detector's class is used as this category | `TEXT` | `person` |
| `--score_threshold` | | Detections scoring at least this are matched and stored | `FLOAT` | `0.3` |
| `--min_iou` | | Matched pairs with IoU above this are kept | `FLOAT` | `0.1` |
| `--json_category_id` | | COCO category id kept from `--detections` | `INT` | `1` |
| `--device` | | Device for a model run | `auto`, `cuda`, `cpu`, ... | `auto` |
| `--batch_size` | | Frames (or tiles) per forward pass | `INT` | `8` |
| `--min_score` | | Detector score floor (what `--save_detections` keeps) | `FLOAT` | `0.01` |
| `--max_detections` | | Detections per image (per tile and per merged frame) | `INT` | `300` |
| `--tile_width` | | Detect in full-height tiles this wide (very wide frames, e.g. panoramas) | `INT` | Off |
| `--tile_stride` | | Horizontal tile stride | `INT` | `390` |
| `--tile_nms_iou` | | Tile merge: suppress boxes with IoU above this with a kept box | `FLOAT` | `0.6` |
| `--tile_contain` | | Tile merge: suppress inner-edge boxes this much inside a kept box | `FLOAT` | `0.7` |
| `--replace_predicted` | | Remove existing predicted boxes first (re-boxing a file) | Flag | `false` |
| `--save_detections` | | Also write the raw detections as a COCO results JSON | `PATH` | `None` |
| `--dry_run` | | Print match statistics only | Flag | `false` |
| `--overwrite` | | Replace an existing output | Flag | `false` |
| `--slp_version` | | File layout of the output: `v3` or `auto`, both SLP 3.0. `v2` is not offered: each box keeps its matching score as box metadata, which only SLP 3.0 stores | `auto`, `v3` | unset (SLP 3.0) |
| `--compression` | | Compress the output's tables | `gzip`, `lzf` | sleap-io's default (none) |
| `--image_format` | | Refused: the output embeds no frames | `png`, `jpg`, `jpeg`, `hdf5` | unset |
| `--image_quality` | | Refused, as `--image_format` | `INT` | unset |
| `--unlabeled_as` | | Only matters for a 2.x save, so it has no effect here | `error`, `absent` | sleap-io's default |

```bash
# A box detector over a pose project's labels (boxes named "animal")
sleap-nn detect-boxes -i train.pkg.slp -m models/detector --category animal

# Person detections already in a COCO results JSON
sleap-nn detect-boxes -i coco_val2017.slp --detections dets.json

# Panoramas in 640-px full-height tiles
sleap-nn detect-boxes -i jrdb_train.slp -m models/person --tile_width 640
```

---

## `sleap-nn info`

Inspect a trained model directory or training config file. Shows model architecture, data settings, training configuration, training results, evaluation metrics, and files.

```bash
sleap-nn info PATH [--allow-pickle] [--allow_remote_pickle] [--refresh_models]
```

`PATH` can be either:

- A **trained model directory** — shows full summary including training results, evaluation metrics, and files
- A **training config YAML file** — shows config summary only

### Options

| Option | Description | Values | Default |
|--------|-------------|--------|---------|
| `--allow-pickle` | Allow unpickling legacy `metrics.*.npz` files when no pure-JSON `metrics.*.json` sibling exists (only use on trusted checkpoints) | Flag | `false` |
| `--allow_remote_pickle` | For a [URL](#models-from-a-url): also fetch `.ckpt` checkpoints. Nothing in them is run to show the model | Flag | `false` |
| `--refresh_models` | For a [URL](#models-from-a-url): download it again instead of using the cached copy | Flag | `false` |

### Output Sections

| Section | Shown when |
|---------|------------|
| **Model Info** | Always — model type, backbone, head, parameters, skeleton; for node names with a `/` prefix, each prefix and its node count (what `predict --node_prefix` selects) |
| **Data** | Always — training/val data paths, preprocessing, augmentations |
| **Training** | Always — optimizer, epochs, batch size, LR scheduler, early stopping |
| **Training Results** | Model directory with `training_log.csv` — epochs trained, losses |
| **Evaluation Metrics** | Model directory with `metrics.*.json` (or pure-numeric `.npz`, or pickled `.npz` with `--allow-pickle`) — mOKS, mAP, distances, PCK, retrieval metrics |
| **Files** | Model directory — file listing with sizes |

### Examples

```bash
# Inspect a trained model
sleap-nn info models/my_training_run/

# View config only
sleap-nn info training_config.yaml
```

---

## `sleap-nn system`

Display system information and GPU diagnostics.

```bash
sleap-nn system
```

Shows:
- Python version
- PyTorch version and build
- CUDA/cuDNN versions
- GPU details (name, memory, compute capability)
- Driver compatibility
- Installed package versions

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `CUDA_VISIBLE_DEVICES` | Control visible GPUs |
| `WANDB_API_KEY` | WandB API key |

---

## Global Options

```bash
sleap-nn --version  # Show version
sleap-nn --help     # Show help
```
