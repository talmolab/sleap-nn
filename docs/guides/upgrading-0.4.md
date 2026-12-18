# Upgrading from 0.3

This page lists every default and output of sleap-nn 0.4 that differs from v0.3.5,
with who is affected and how to get the old behaviour where there is a switch. New
features that are off by default are listed only where they replace or extend an
existing option; for the rest, see the release notes.

Saved configs from 0.3 train and predict as before, except where an item below says
otherwise.

!!! warning "Requirements & Platform Notes"
    - **Python 3.11–3.13** is required (`>=3.11,<3.14`; Python 3.10 is no longer supported, and Python 3.14 is not yet supported).
    - **`sleap-io >= 0.10.0a3, < 0.11.0`** is required for SLP format 3.0 support.
    - **macOS (Apple Silicon) and PyAV:** `sleap-io[pyav]` pins `av >= 18.1.1` (avoiding `av 19.0.0–19.0.2`), whose prebuilt Apple Silicon (`arm64`) wheels target **macOS 14 (Sonoma) or newer** (`macosx_14_0_arm64`). On **macOS 13 (Ventura) or older on Apple Silicon**, `sleap-nn` automatically skips the `pyav` extra and installs cleanly using OpenCV for local video decoding—no OS upgrade or source build is required. If you need PyAV on macOS 13 or older on Apple Silicon (for AV1 decoding or remote HTTP/S3 video streaming), either install FFmpeg and build PyAV from source (`brew install ffmpeg pkg-config && pip install "sleap-io[pyav]>=0.10.0a2"`), or upgrade to macOS 14+. Intel Macs (`x86_64`), Linux, and Windows include `pyav` automatically.

## Files and dependencies

- **sleap-io 0.10 is required** (was `>=0.9.3,<0.10`).
  sleap-io 0.10 introduces SLP format 3.0, which stores separate *labelled* and
  *visible* flags per point, and reads both 3.0 and the 2.x layout written by
  SLEAP 1.x and sleap-io 0.9. By default (`--slp_version auto` or unset), a file whose content
  fits the 2.x layout is written in 2.x, so SLEAP 1.x and sleap-io 0.9 can open it,
  and a file that needs format 3.0 is written as 3.0 with a warning; `--slp_version
  v2` forces the 2.x layout and `--slp_version v3` forces 3.0. `sleap-nn
  detect-boxes` always writes 3.0, because each box keeps its matching score.
- **Save options.** `predict`, `track` and `detect-boxes` take `--slp_version`
  (`auto`, `v2`, `v3`; `detect-boxes`: `auto` or `v3`), `--compression` and
  `--unlabeled_as`; `predict` also takes `--image_format` and `--image_quality` for
  the frames it embeds. Left unset, `--slp_version` saves as `auto` (sleap-io 0.10's
  default: 2.x when the content fits, else 3.0 with a warning).
- **Default output name of `sleap-nn predict`.** Without `-o`, `sleap-nn predict -i
  video.mp4` now writes `video.predictions.slp`, as SLEAP's `sleap-track` does (0.3.5
  wrote `video.mp4.slp`, and `labels.slp.slp` for a `labels.slp` input). Who:
  scripts that look for the old name. Old behaviour: pass `-o` explicitly.

## Prediction

- **`--integral_refinement local` works.** It used to do nothing (grid peaks); it now
  applies SLEAP's quarter-pixel step towards the higher neighbour. `local` (and
  `dark`) with a bottom-up model raises, and an unknown refinement name raises a
  `ValueError` instead of silently giving grid peaks. Who: anyone who passed `local`
  or a misspelled name.
- **Top-down keypoints use DARK refinement.** `--integral_refinement` defaults to
  `auto`: DARK sub-pixel refinement for the centered-instance stage of top-down models
  (`centered_instance`, `multi_class_topdown`), integral refinement for every other
  model, as before. Keypoints of top-down models move by a fraction of a pixel. The
  epoch-end and post-training evaluation of centered-instance models decode with DARK
  too. Old behaviour: `--integral_refinement integral` (Python:
  `integral_refinement="integral"`). The legacy `sleap-nn track` command keeps
  `integral`. Standard exported ONNX / TensorRT models do no sub-pixel
  refinement, so they now differ a little more from checkpoint output than
  before (`centered_instance` models exported with
  `--peak-refinement window_soft_argmax` refine peaks in-graph and run natively
  in `sleap-nn predict` and `Predictor.from_export_dir`). See [Sub-pixel
  refinement and flip-test](inference-guide.md#sub-pixel-refinement-and-flip-test).
- **Top-down crops are cut on the GPU** when the centered-instance model runs on
  CUDA. Fixed-size crops are identical; crops that are resized (box-scaled crops) can
  differ by one grey level on about 0.1% of pixels. Who: top-down users on a GPU. No
  switch.
- **Frames are resized on the GPU by default with a CUDA device**, so predictions
  change slightly. Each batch of frames is copied to the GPU before it is resized
  (0.3.5 resized on the CPU), which makes top-down prediction 2-3 times faster. The GPU
  rounds some pixels one grey level differently, so keypoints move by a fraction of a
  pixel and a detection near the score threshold can appear or disappear. Who: everyone
  predicting on an NVIDIA GPU, whatever the model. A batch that takes more than 1/32 of
  the free GPU memory is still resized on the CPU. Old behaviour: `--no-upload_batches`
  (Python: `upload_batches=False`). Predictions on the CPU and on Apple GPUs, by a
  single exported model folder, and by `sleap-nn track` are unchanged. See [Batches on the
  GPU](inference-performance.md#batches-on-the-gpu-upload_batches).
- **Videos are decoded into pinned memory** while frames are uploaded to the GPU. Same
  predictions, faster; up to 4 batches of host memory can't be swapped out meanwhile.
  Old behaviour: `--no-pinned_decode` (Python: `pinned_decode=False`).
- **Box detectors with a fixed input size** (`max_height` and `max_width` set) read
  `.slp` frames already fitted to that size on the CPU, decoding large JPEGs at reduced
  size. Box coordinates can differ very slightly from 0.3.5. Who: `bbox_centernet` /
  `bbox_ssd` users predicting on `.slp` files. No switch.
- **Centroid-only output.** When centroid-only output keeps a multi-node skeleton, the
  nodes the centroid model does not predict are written as not labelled
  (`labeled=False`) rather than as hidden points. The default single-node `centroid`
  output is unchanged.
- **Exported models.** Predictions from export folders add the export (file, runtime,
  precision) to the `.slp` provenance (`exported_models`); every TensorRT build records
  more metadata (`tensorrt_version`, `typing`, `precision_by_scope`); exporting a ViT
  keypoint model as a plain fp16 engine prints an accuracy warning. Additive only.
- **New `--precision {32,bf16,fp16}` for `sleap-nn predict`**: half-precision
  inference of checkpoint models (`32` / `fp32`, `bf16` and `fp16`, in any case). The
  default, `32`, is the 0.3.5 behaviour. A `bf16` or `fp16` run on CUDA records
  `autocast_precision` in the output file's provenance; fp32 runs have no such key.
- **Labelled boxes follow the model's box rule on every frame source.** A top-down
  model run on labelled boxes (`--boxes gt`, or a box-scaled crop model given alone)
  crops each labelled instance with the box its training crops used (its linked user
  box, else the padded box of its located keypoints) and crops user instances only,
  also when a `.slp` frame filter (`--only_labeled_frames`, `--only_predicted_frames`,
  `--exclude_user_labeled`, `--only_suggested_frames`) or `--stream-to-file` is given,
  and also for a `LabelsProvider` or `VideoSelection` passed in Python (0.3.5 and
  development builds of 0.4 cropped tight boxes of the visible keypoints on those
  routes, and could crop predicted instances). Who: users of a box-scaled crop model
  or `--boxes gt` with a frame filter or `--stream-to-file`, and callers that build
  their own provider; a caller who wants other boxes can set `instance_box_fn` on the
  provider.
- **`--frames` ignored with a frame filter now warns.** On a `.slp` without
  `--video_index`, `--frames` given together with one of the four frame filters above,
  or with `--stream-to-file`, is ignored; `sleap-nn predict` now says so and points
  to `--video_index N`, where both combine. The frames that run are
  unchanged.
- **`--frames_on_gpu` is a deprecated alias of `--upload_batches`** (Python:
  `frames_on_gpu=`), which moves each batch of frames to the GPU for every pipeline,
  one-stage models included (the GPU resize is not bit-identical to the CPU one). Who:
  users of development builds of 0.4 that had `--frames_on_gpu`. It is now on by
  default with a CUDA device (above); use `--upload_batches` to force it.
- **`torch.compile` compiles each model once** (Python only: `TorchBackend.use_compile`).
  While a backend is compiled, every batch is padded with zeros to the largest batch it
  has seen and the outputs are cut back, so a smaller batch (a video's last one, or
  fewer top-down crops) reuses the compiled model instead of compiling it again.
  `Predictor.from_model_paths(..., use_compile=True)` compiles every checkpoint model of
  the composition (set `max_instances` so a top-down instance model compiles once), and
  setting `use_compile` or `compile_mode` on a built backend now compiles at once
  (0.3.5 applied it only when the backend was built). Refused together with an
  `*-encoder` precision. Who: Python users of `use_compile`. Compiled results still
  differ slightly from eager ones. No switch.
- **Rescoring is off unless asked for, also with `--boxes`.** `sleap-nn predict
  --boxes ...` keeps each instance's box score (1 with `--boxes gt`), as Python's
  `predict(..., boxes=...)` does; `--rescore` gives the COCO/mmpose instance scores
  (stage-1 score times the mean of keypoint scores above `--rescore_threshold`,
  default 0.2) that development builds of 0.4 gave by default (0.3.5 had no
  `--boxes`). A `--rescore_threshold` given without `--rescore` only logs a warning.
- **A lone exported box detector takes `--peak_threshold` and `--bbox_nms_iou`.**
  `sleap-nn predict -m <exported detector>` (ONNX or TensorRT, without a pose model)
  now cuts its boxes at a typed `--peak_threshold` and suppresses overlaps at a typed
  `--bbox_nms_iou` (Python: `predict(export_dir=..., bbox_nms_iou=...)`); it used to
  keep the threshold stored at export and the detector style's default suppression
  (0.45 for SSD, none for CenterNet and DETR), as it still does when the flags are
  not given. Old behaviour: leave the two flags
  out.
- **Hidden points of old files are not used as boxes.** Boxes from labelled keypoints
  (`--boxes gt`, or a box-scaled crop model given alone) ignore the stored coordinates
  of hidden points in files older than format 3.0, as 0.3.5 did (see Training below).
- **Frame-size messages.** At prediction, frames fitted to a model's `max_height` /
  `max_width` log one info line per size instead of a warning; the box-padding warning
  for a detector and a crop model trained with different `bbox_padding` says what the
  difference does. Predictions are unchanged.

## Training

- **Loading `.ckpt` weights.** `model_config.pretrained_backbone_weights` and
  `pretrained_head_weights` behave as in 0.3.5: a tensor whose shape does not match
  raises, and head channels are copied by position. The new `model_config.init_from`
  is lenient by default: shape mismatches are skipped with a warning and head channels
  are matched by node name (see [Init from another model](init-from.md)). To give the
  old keys that behaviour, set `init_from.remap_nodes: true` (match head channels by
  node name) and `init_from.strict: false` (skip mismatched shapes). With the default
  strict loading, a learned positional-embedding table of another size raises, as in
  0.3.5; with `init_from.strict: false` it is resized. When a run is resumed,
  `init_from.path` and `reinit` are skipped, but `strict` and `remap_nodes` still apply
  to the old keys. The error a shape mismatch raises is now a `ValueError` (0.3.5
  raised PyTorch's `RuntimeError`); code that catches the old type needs updating.
- **Early stopping is unchanged.** It stays on by default under every learning-rate
  schedule, as in 0.3.5. Turn it off with
  `trainer_config.early_stopping.stop_training_on_plateau: false`, for example with a
  fixed-length cosine or linear-decay schedule that it could cut short.
- **Sample order on one device.** Training on a single device draws the same split
  and the same per-epoch permutations as 0.3.5, shifted by one epoch, so the first
  epoch's order differs and a run does not reproduce 0.3.5 bit for bit. It is
  statistically the same. (The training data loader now starts its iterator on first
  use, so resumed runs and epoch-aware samplers start at the right epoch.) No switch.
- **Seeding a resumed run.** By default a resumed run is seeded with `seed` again, as
  in earlier releases, so on one device without `balanced_sampler` its first resumed
  epoch repeats the order of the original first epoch. The new
  `trainer_config.reseed_on_resume: true` (default `false`) seeds `random`, numpy and
  torch with `seed + epoch` at the first resumed epoch instead.
- **Data loading.** `prefetch_factor` defaults to `2` (0.3.5 used the batch size,
  which could exhaust host or shared memory with large batches), and
  `num_workers: auto` may pick up to 16 workers (was 4); its memory bound now also
  applies when there are no validation labels (0.3.5's cache estimate counted
  nothing then). Who: every training with workers. Old behaviour: set
  `train_data_loader.prefetch_factor` to the batch size and `num_workers` to a number.
- **Legacy hard keypoint mining** (`per_sample: false`) no longer turns into plain
  MSE when one channel's loss is 0: the easiest-keypoint reference ignores zero-loss
  channels. Results are unchanged when every channel's loss is positive.
- **Online hard keypoint mining ranks per sample.** With `online_mining: true`,
  `online_hard_keypoint_mining.per_sample` defaults to `true`: each sample's nodes are
  ranked separately. Old behaviour: `per_sample: false` (ranking over the batch).
- **Post-training evaluation** predicts the splits in the order val, test, train, at
  the training precision (bf16 autocast for `precision: bf16-mixed` models) and with
  the validation batch size, so reported metrics can shift slightly. Old behaviour for
  the precision: `trainer_config.eval.post_train_precision: "32"`. Large training sets
  can be skipped or sampled (`post_train_splits`, `post_train_max_train_frames`).
- **Multi-GPU training is corrected** in five places: the epoch-end evaluation scores
  the whole validation set, `best.ckpt` keeps updating when it tracks an evaluation
  metric, early stopping follows the checkpoint monitor, each GPU draws its own
  augmentation, and each epoch gets a new shuffle. Multi-GPU runs do not reproduce
  0.3.5; single-GPU training is unchanged. No switch.
- **The training rank is read from `RANK`, `LOCAL_RANK`, `SLURM_PROCID` or
  `JSM_NAMESPACE_RANK`**, in that order, as PyTorch Lightning does, so processes
  started by `srun` are no longer all the main process. Independent trainings started
  as the tasks of one `srun` should set `trainer_config.trainer_devices: 1`; each then
  runs as its own main process.
- **Validation with several files.** The pooled `eval/val/*` metrics are now computed
  correctly (they were keyed to the first file's videos), and each file is also scored
  on its own (`val/<name>/loss`, `eval/<name>/*`). Who: runs with several validation
  files and `eval.enabled`.
- **Centroid models hold out the same validation frames** as the other model types
  trained on the same labels, `validation_fraction` and seed, so a top-down pair can be
  scored on frames neither model trained on. `use_negative_frames` now works for
  centroid models (0.3.5 dropped every negative frame from their split). Who: anyone
  comparing centroid validation numbers with 0.3.5. No switch.
- **Node order is checked.** Every training and validation labels file must have
  the same nodes in the same order as the first training file; a file with the same
  nodes in another order now raises a `ValueError` (0.3.5 accepted it and trained
  every channel on the wrong node, and did not check validation files). Reorder with
  sleap-io's `Labels.reorder_nodes`. The warp data path (`crop_pipeline: warp`)
  matches nodes by name and is not affected.
- **Per-epoch warmup no longer starts at LR 0.** With `cosine_annealing_warmup` or
  `linear_warmup_linear_decay` warming up per epoch, epoch 0 used to train at
  `warmup_start_lr` (default 0); warmup epoch `e` now trains at `(e + 1) /
  (warmup_epochs + 1)` of the way to the base LR. Who: runs with an epoch-based
  warmup. No switch.
- **Config checks at training start.** Explicit `pafs.edges` that differ from the
  skeleton's edges (in order or direction), a PAF head with no edges, and a track name
  used by a training or validation instance with no class in `classes` now raise
  before training starts instead of failing later or training on mismatched targets.
  Inferred ID `classes` are sorted, so the class-to-channel order is the same on every
  run. Who: bottom-up and identity models with hand-written edges or classes.
- **Box models** (`bbox_*`) drop COCO crowd boxes (`metadata["iscrowd"]`) from their
  training targets, and a single-class box model skips boxes of other categories
  (0.3.5 trained them as class 0). Their saved config has `data_config.skeletons: []`,
  and their training files may carry any skeletons.
- **Hidden points of old files are cleared before training.** In `.slp` files older
  than format 3.0 a hidden point keeps the coordinates it had when it was hidden.
  Whether or not sleap-io loads such files as stored, sleap-nn clears those
  coordinates (and marks visible points without coordinates as hidden) on the
  training and validation
  labels, on test files in post-training evaluation and on the ground truth of
  `sleap-nn eval`, so they are read as absent, as in 0.3.5. Labels from format 3.0
  files and labels built in memory are left as they are. `Labels` passed to the
  trainer or to `run_evaluation` are changed in place. No switch.
- **A node mask that matches no node stops training.** When the
  `provenance["labeled_nodes"]` entries of every training file name no node of the
  skeleton (for example after the nodes were renamed), training raises a `ValueError`
  that names the entries and the nodes, instead of training every node at zero loss.
  A new warning names nodes that are labelled in every instance of a file but located
  in none.
- **Zoom-out for CenterNet and SSD detectors.** The `zoom_out_*` keys of
  `augmentation_config.detr` (new in 0.4) apply to `bbox_centernet` and `bbox_ssd` as
  to `bbox_detr`, so a config that sets `zoom_out_p` above 0 for them zooms out; with
  `zoom_out_canvas: frame` each training sample holds up to twice as many boxes. Who:
  configs written for development builds of 0.4, which ignored these keys for those
  models. Off by default (`zoom_out_p: 0`).
- **Balanced batches for frame models (experimental).**
  `trainer_config.balanced_sampler` (new in 0.4) now also drives `bottomup`,
  `centroid` and `single_instance` training (tiled single-instance ignores it, with a
  warning). Who: configs written for development builds of 0.4 that set it for these
  models, where it was ignored.
- **`geometric.mixup_p > 0` warns** that mixup is not implemented (0.3.5 ignored it
  silently); `crop_pipeline: warp` raises on it.

- **Training saves a dataset preview.** One labelled frame of your data
  (`preview.jpg`), its labels and the model's predictions on it are saved in the model
  folder. Training uploads nothing, but the frame goes along when the folder is copied,
  and [`sleap-nn share`](../reference/cli.md#sleap-nn-share) includes it unless told
  not to (it lists the files and asks first). Who: every training. Old behaviour:
  `trainer_config.save_preview: false`. See
  [Dataset preview](../configuration/trainer.md#dataset-preview).

## Logging

- **W&B prediction gallery.** With W&B on, `trainer_config.wandb.gallery: true` (the
  default) logs a fixed panel of validation predictions next to the ground truth at
  every validation, for box detectors, centered-instance and bottom-up models, plus a
  few augmented training samples (new `viz/gallery/*` keys and uploads). Turn it off
  with `gallery: false`. See [WandB logging](../configuration/trainer.md#wandb-logging).
- **Throughput metrics.** Training logs `perf/*` (samples per second, data wait, GPU
  idle share, peak memory, learning rates) every 50 steps; set
  `trainer_config.throughput_log_every_n_steps: 0` to turn it off. Rows of
  `training_log.csv` are no longer one epoch off.

## Export

- **fp16 engines of plain-ViT backbones keep their attention logits in fp32.** With
  the default `--precision fp16`, a model (or a top-down bundle) with a plain-ViT
  backbone (DINOv2 / v3, CLIP, SigLIP, MAE ..., and the windowed DINOv2 backbone of
  `bbox_detr`) keeps each attention block's logits product in fp32, because plain
  fp16 engines of DINOv3 ViT-B models were measured to move keypoints and lose boxes
  (other ViTs are untested). On TensorRT 10 such a
  build is strongly typed: the export folder also holds
  `tensorrt_graph/model.fp16.onnx`, and `model.trt.metadata.json` says `typing:
  strong` and gains keys. Below TensorRT 10.13, or on a GPU without fast fp16, the old
  build is kept (with a warning below 10.13). Old behaviour:
  `--no-fp32-attention-logits` (experimental). See
  [fp16 for ViT backbones](export.md#fp16-for-vit-backbones-fp32-attention-logits).
- **TensorRT 10 fp16 engines of models that find peaks** (centroid, bottom-up,
  top-down bundles) hold -1e9 in the empty slots of their value outputs, as the ONNX
  graph and TensorRT 11 engines do (0.3.5's engines could return -65504 or -inf). A
  few small layers run in fp32 (`fp16_fp32_layers` in the metadata). Points are
  unchanged.
- **Multi-class bottom-up engines on TensorRT 10 build fp32** when fp16 or bf16 is
  asked for, with a warning, because their reduced-precision engines do not reproduce
  the fp32 graph. Old behaviour: `--force-precision`.
- **Models with an input scale other than 1 resize as checkpoint inference does.**
  The exported graph of a single-instance, centroid, centered-instance, bottom-up,
  multi-class or top-down model resizes each frame, and each top-down crop, to its own
  scaled size with an antialiased resize that matches torch's. 0.3.5's graphs resized
  every frame to the size traced at export, and all but the single-instance graphs did
  so without antialiasing, so frames of other sizes gave wrong coordinates.
  Re-exported models give different outputs from earlier exports, also at the frame
  size they were exported at; at the training frame size they match checkpoint
  inference up to rounding (checkpoint inference resizes whole grey levels).
  Single-instance models with such a scale now also build TensorRT engines. The
  resize costs time: about 2–7% with TensorRT fp16 on the GPU and 4–20% on the CPU
  for typical models, more for very small ones. For scales such as 0.7 the size can be
  one pixel larger than `int(size * scale)`, with a warning at export. Models with an
  input scale of 1 get no resize, as before; box detectors scale on the host and
  `--network-only` graphs take crops already resized, so neither changes here.
  Existing export folders are not changed; to keep their outputs, do not re-export.
- **UNet, ConvNeXt, SwinT and `pretrained`-backbone graphs pad to the max stride.**
  The exported graph zero-pads the network input (the frame or crop after the input
  scale) at the bottom and right to a multiple of the backbone's `max_stride`, as
  checkpoint inference does, instead of fixing its padding at the size it was traced
  at. Such graphs now run at frame sizes that need other padding than the traced size
  (they usually failed there in a decoder `Concat`), and there their confidence maps
  and PAFs equal the checkpoint network's on the same input. (Checkpoint inference
  first fits each frame to the training `max_height` x `max_width`, which exported
  graphs do not, so at other frame sizes the two still differ.) Apart from the resize
  change above, a graph whose network input at the traced size is a multiple of
  `max_stride` gives identical outputs wherever the network input is a multiple. A
  graph whose traced network input is not a multiple changes at every size, the
  traced one included: it now computes what checkpoint inference computes on that
  input, and its confidence maps grow to the padded size (for example from 540 to 544
  rows for 1080-row frames at an input scale of 0.5). `sleap-nn export` traces frame
  models and top-down bundles at `--input-height` / `--input-width` (default: the
  training `max_height` x `max_width`) and crop models at the crop size; multiply by
  the input scale to see which case yours is (`--network-only` graphs are always
  traced at a multiple). The pad's measured cost is within run-to-run noise on ONNX
  Runtime and on fixed-shape TensorRT engines (engines with a dynamic profile were not
  timed). Embedding and `bbox_detr` graphs are not padded. Still not working: a
  `pretrained` CNN encoder at `output_stride: 2` (that backbone's default) cannot be
  exported (the trace fails in the decoder; checkpoint inference works), and top-down
  bundles still size their crops for the frame size they were traced at (see
  [Limitations](export.md#limitations)). Existing export folders are not changed; to
  keep their outputs, do not re-export.
- **`--runtime tensorrt --device cuda:N`** is accepted (it was refused); `cuda` and
  `auto` bind the engine to the device that is current when it is loaded.
- **BatchNorm export folding is on by default (`--fuse-bn`).** `sleap-nn export`
  algebraically folds `Conv2d`/`ConvTranspose2d + BatchNorm2d` pairs before ONNX
  tracing so exported direct ViT decoders emit zero `BatchNormalization` ops.
  Pass `--no-fuse-bn` to keep unfused BatchNorm layers.
- **Safetensors export strips training-only auxiliary keys.** `sleap-nn export
  --format safetensors` strips training-only `distiller.*`, `chain_losses.*`,
  `*.trace_head.*`, and `*.dataset_residual_head.*` keys so checkpoints reload
  strictly (`strict=True`).

## Between 0.4 pre-releases

- **Top-down `Outputs` after a box detector are only as wide as each batch needs.** Up
  to 0.4.0a3, without `max_instances`, their instance dimension was always 100. Who:
  Python code that joins `predict(make_labels=False)` batches along the frames. The
  old width: `trim_instances=False` (`--no-trim_instances`), or set `max_instances`.
  Predictions do not change. See
  [The instance dimension](inference-api.md#the-instance-dimension).
- **`SPDAdamW` (experimental) follows the paper from 0.4.0a3.** Selective Projection
  Decay pulls an encoder weight matrix back toward its pretrained value only when its
  gradient points back there. 0.4.0a2 had that condition but sized the pull by the
  length of the whole step, so it also pulled on steps that did not move away. From
  0.4.0a3 the pull removes the fraction `optimizer.spd_lambda` of the step's increase
  in distance, and nothing otherwise. Who: runs with `optimizer_name: SPDAdamW`, which
  do not reproduce 0.4.0a2; a good `spd_lambda` may differ. No switch. See
  [SPDAdamW](topdown-pose-options.md#spdadamw-and-gram-anchoring).
- **Models and configs saved by 0.4.0a3 do not all work in 0.4.0a2.** A saved config
  lists every option, at its off value when unused, and 0.4.0a2 does not have the new
  ones: `trainer_config.qat` and `save_preview`, `backbone_config.unet.prompt_*`,
  `backbone_config.pretrained.prompt_token_space` and
  `head_configs.centered_instance.confmaps.chirality_feature_source` /
  `chirality_pos_weight`. 0.4.0a2 refuses to train from any config saved by 0.4.0a3
  (`Key 'qat' not in 'TrainerConfig'`, or another of these keys), and cannot predict
  with a `centered_instance` model trained by 0.4.0a3; other model types predict. Who:
  anyone who trains on one machine and runs the model, or continues training, on
  another, such as a remote worker. Upgrade both; or, when the options are unused,
  delete these keys from a copy of `training_config.yaml`. The other direction works:
  0.4.0a3 reads what 0.4.0a2 saved.
- **Some models export differently from 0.4.0a3.** Two kinds of models give a different
  graph or engine when they are exported again: `timm/` backbones with rotary position
  embeddings (DINOv3, EVA, PE), and fp16 engines made with `--peak-refinement
  window_soft_argmax` that ran wholly in fp16, whose keypoints can move slightly. Both
  changes are for accuracy. Existing export folders are not changed; to keep their
  outputs, do not re-export. No switch. See [Export](export.md).
- **Learning-rate metrics of `bbox_detr` are renamed in 0.4.0a3.** With
  `optimizer.weight_decay` set, the `perf/lr/<group>` names were those of single
  parameters; they are now those of the learning-rate groups (`base/decay`,
  `decoder/decay`, ...). Training is unchanged. Who: dashboards that read the old names.
- **TensorRT engines no longer hold up the steps after them, from 0.4.0a3.** Prediction
  goes on while the engine runs; predictions are the same, and faster. Who: code that
  times `TensorRTBackend` calls, which now return before the engine is done. Old
  behaviour: `--tensorrt_wait` (Python: `tensorrt_wait=True`, or
  `TensorRTBackend(wait=True)`). See [Waiting for TensorRT
  engines](inference-performance.md#waiting-for-tensorrt-engines-tensorrt_wait).
- **`sleap-nn share` prints the page link as the model link from 0.4.0a4.** The line
  it prints to run the models is `sleap-nn predict -i video.mp4 -m
  https://slp.sh/<owner>/<name>`, with no `models.zip` and no `#sha256=`; the checksum
  pin is optional. `-m` and `sleap-nn info` accept such page links, with or without
  `https://`. Who: anyone sent that line who runs 0.4.0a3 or older, which needs
  `<link>/models.zip` in full. A `#sha256=` value that is not 64 hexadecimal
  characters now gets its own error instead of "Unsupported URL fragment". See
  [`sleap-nn share`](../reference/cli.md#sleap-nn-share).
- **Node selection works on exported models from 0.4.0a4.** `sleap-nn predict
  --nodes` / `--node_prefix` on an ONNX or TensorRT export folder used to stop with
  "export it filtered"; it now runs the whole graph and keeps the chosen nodes, whose
  coordinates and scores equal the unfiltered prediction. It needs the
  `training_config.yaml` that `sleap-nn export` writes. `--node_prefix` (and `export
  --node-prefix`) can be repeated or take a comma list, and `--nodes` together with
  `--node_prefix` selects the union (it was refused). Without a selection nothing
  changes. See [Predicting a subset of nodes](inference-guide.md#predicting-a-subset-of-nodes).
- **Prefixed stage-2 nodes find an unprefixed stage-1 detector from 0.4.0a4.** A
  centered-instance model with oriented crops or spatial prompts, trained on prefixed
  node names (`group/head`), paired with a stage-1 keypoint detector whose nodes are
  unprefixed (`head`), now looks those nodes up by their unprefixed name. Up to
  0.4.0a3 it found none and silently fell back to axis-aligned crops and empty prompts,
  so predictions of such pairs change. Exact names still win, and a node is never
  matched under another prefix. Training is unchanged. No switch.
- **Distillation configs saved by 0.4.0a4 do not work in 0.4.0a3.** With
  `trainer_config.distillation` set, the saved config also lists the new
  `distillation.node_groups` and `probpose_node_weights`, which 0.4.0a3 does not have.
  Who: anyone who continues a distillation run on a machine with 0.4.0a3. Upgrade
  both; or, when the options are unused, delete the two keys from a copy of
  `training_config.yaml`. The other new training options
  (`data_config.node_group_weights`,
  `online_hard_keypoint_mining.node_prefixes`,
  `preprocessing.chirality_no_swap_files`) are saved only when set.
- **sleap-io 0.10.0a3 is required from 0.4.0a5, and its format 3.0 files need it to
  be read.** From sleap-io 0.10.0a3, a format 3.0 `.slp` file stores its skeletons in
  a `/skeletons_json` dataset. Who: anyone who opens format 3.0 files written by
  0.4.0a5 with 0.4.0a4 or older, or with sleap-io 0.10.0a2 or older, which stop with
  "requires SLP features this version of sleap-io doesn't support (skeletons_json)".
  Upgrade the reader; files in the 2.x layout, the default for predictions, are not
  affected. 0.4.0a5 reads every file the older pre-releases wrote, and the format 3.0
  files the SLEAP app saves with sleap-io.js 0.6.0-alpha.6 or newer.
- **Predictions with very large skeletons can be saved from 0.4.0a5.** A skeleton of
  a few hundred nodes with many edges did not fit the 2.x layout, and saving stopped
  with "Unable to fit Labels metadata within HDF5's 64000-byte attribute limit". Such
  predictions are now saved in format 3.0, with a warning; `--slp_version v2` is
  refused for them with a message that says to save as format 3.0.
- **ProbPose heads (experimental) are trained on different targets from 0.4.0a6.** The
  second channel is now "visible and inside the crop"; it was "has a location, inside
  or outside the crop". Points without coordinates train only that channel, where
  0.4.0a5 trained all three of them to 0. In files older than SLP format 3.0, that is
  every point without a location. Who: anyone who trains a model with `probpose_head:
  true`, which does not reproduce 0.4.0a5. Two effects on prediction:
  `--probpose_threshold` removes fewer absent points with a model trained by 0.4.0a6,
  so use `--probpose_vis_threshold` or `--probpose_drop_occluded` for those; and those
  two options do not measure visibility with a model trained by 0.4.0a5 or older.
  Avoid distilling from a ProbPose teacher trained by an older version. No switch. See
  [ProbPose head](topdown-pose-options.md#probpose-head).
- **New ProbPose and left/right options at prediction in 0.4.0a6.** They are off by
  default, and predictions without them do not change. Who: anyone who turns them on.
  `--probpose_vis_threshold` and `--probpose_save_metadata` make a default save write
  SLP format 3.0, which SLEAP 1.x and sleap-io older than 0.10 cannot open.
  `--chirality_sign_enforce` needs the side the camera is on: `positive` for a camera
  below the animal, `negative` for one above.
- **Fewer videos are kept open from 0.4.0a6.** Predicting on a `.slp` reads one video
  after the other with at most 8 open, where 0.4.0a5 kept every video open and could
  run out of memory on projects with hundreds of videos. Training no longer opens
  every video at the start, only when it first reads a frame from it. Predictions and
  their order do not change. The video shape and frame rate saved with predictions are
  now those recorded in the input `.slp`. Who: training with `crop_pipeline: warp` on
  more than 64 videos, which closes and reopens videos as it reads and can be slower.
- **`balanced_sampler.frame_weight_key` works with `crop_pipeline: warp` from
  0.4.0a6**, and is no longer ignored when `data_config.split` is set. Who: configs
  that set both, whose sampling changes.
- **Configs that use two new options do not work in 0.4.0a5:**
  `data_config.supervise_occluded_exclude_nodes` and
  `data_config.preprocessing.probpose_vis_ignore_files`. They are saved only when set.
- **Training keeps few videos open from 0.4.0a7.** Training that reads frames from the
  videos as it goes (no image cache) keeps at most 32 videos open per data loader
  worker; the one read longest ago is closed and reopens on its next read. Filling the
  memory or disk cache reads one video after the other and closes them all at the
  end. 0.4.0a6 kept every video it read open, and could run out of memory on projects
  with hundreds of videos. Samples do not change. Who: training without a cache on
  more than 32 videos, which can be slower; a warning says so the first time a video
  is closed, and suggests caching the images. `data_config.max_open_videos` changes
  the limit, also the 64 of `crop_pipeline: warp`. It is saved only when set, and a
  config that sets it does not work in 0.4.0a6.
- **The boxes of a detector share one category per class from 0.4.0a7.** Up to
  0.4.0a6, every predicted box had a `Category` object of its own, so predictions of
  24,000 frames listed 24,000 categories of one name, and with sleap-io up to
  0.10.0a4 the saved file stored as many. Who: Python code that counts
  `labels.categories` of predictions, which now holds one per class, or that changes
  the `category` object of one box, which the other boxes of that class now share.
  Files written by older versions are not changed: sleap-io 0.10.0a5 or newer loads
  them with each category once.

## Configs saved by other builds

A config saved by another sleap-nn build (a development branch or a fork)
can carry options this release does not have. What happens to them:

- **Unknown keys** of `backbone_config.pretrained` and `head_configs.bbox_detr.detr`
  are logged at prediction ("IGNORED") and refused at training; unknown keys of a
  head (`model_config.head_configs.<model type>.<head>`, e.g.
  `centered_instance.confmaps.num_datasets`) now stop model construction with a
  `ValueError` naming the keys, instead of the head constructor's `TypeError`
  ("unexpected keyword argument"). Remove keys that are at their off value; a key
  that is on means the model needs the build that trained it.
- **Options this release lacks** are accepted at their off value and refused
  otherwise: `bbox_detr.detr.egss_loss_coef` (`0`) and `fsqi_p4_only` (`false`),
  and the structured-pruning keys `pretrained.vit_num_heads` / `vit_mlp_dim`
  (`null`, or the encoder's own value, e.g. `vit_num_heads: 12` / `vit_mlp_dim:
  3072` for a ViT-B, which change nothing). The encoder's own values are read from
  its config without loading weights (offline from a model folder's
  `backbone_config.json`).
- **Renamed top-down options** (`prompt_role_nodes`, `prompt_bilateral_merge`,
  oriented crops without node lists, the earlier chain-loss section): see
  [Upgrading configs written for earlier versions of these options](topdown-pose-options.md#upgrading-configs-written-for-earlier-versions-of-these-options).
- **Pixel-shuffle decoders and token-space prompts** (`vit_decoder: pixshuf_s4` /
  `pixshuf_s4_s8`, a `(hidden, C, 1, 1)` `prompt_adapter.proj.weight`) are
  supported (see [Pretrained backbones](pretrained-backbones.md#vit-knobs)); such
  configs need no new key, since `prompt_token_space` defaults to token space for
  those decoders.

To bring such a model over, edit its `training_config.yaml` once (rename as in the
table linked above, drop the keys that are off), keep the weights as they are, and
check that the checkpoint loads strictly: the model then predicts as it did in the
build that trained it.
