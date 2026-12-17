# Top-down pose options (experimental)

Options for the second stage of a top-down pipeline (`centered_instance`): spatial
keypoint prompts from a keypoint detector, crops oriented along each instance, a
ProbPose head, image-correlated sub-pixel refinement (`ImCorrRefinementHead`),
a handedness head (`ChiralityHead`) with view-factored bilateral permutation,
more ViT decoder choices (including SAGE multi-depth fusion, per-submodule norms,
BatchNorm export folding, and physical `timm` ViT block truncation), sub-pixel
refinement, chain and diagonal-Fisher regularizers, a training-only per-dataset
residual head, Stage-2 Pose-OKS duplicate NMS, and per-file importance sampling.
Every option is **off by default**: a config that sets
none of them trains and predicts exactly as before. Configs saved by this version
do not load in earlier versions (see
[Upgrading](#upgrading-configs-written-for-earlier-versions-of-these-options)).

Most of them need the [warp data path](warp-data-path.md)
(`crop_pipeline: warp`, `crop_mode: bbox`); the prompt adapter and the decoder
options need a plain-ViT [pretrained backbone](pretrained-backbones.md). Nothing
is inferred from node names: every option lists its nodes, by name or by index
into the head's `part_names`. The examples use a neutral skeleton with nodes `a` to
`f`, where `b` and `c` are a left/right pair.

## Spatial prompts

A [box detector with keypoints](bbox-detr.md) (`detr.keypoints`) already predicts a
few points per instance. With spatial prompts, stage 2 sees those points as extra
input maps, drawn into the crop, and learns to use them to pick *which* instance in
a crowded crop to pose. The maps go through a zero-initialized adapter into the
ViT's patch tokens, so a new adapter (and an all-zero prompt) leaves the model's
output unchanged.

```yaml
data_config:
  preprocessing:
    crop_pipeline: warp
    crop_mode: bbox
    prompt_mode: keypoints_neighbors   # or: keypoints
    prompt_nodes: [a, b, c, d]
    prompt_edges:
      - [[a, [b, c]], d]
    prompt_sigma: 16.0
model_config:
  backbone_config:
    pretrained:
      prompt_channels: 10   # (4 nodes + 1 edge) x 2 with neighbours
```

- `prompt_nodes`: one channel per entry, a Gaussian at the point weighted by its
  visibility. An entry is a node name, an index into `part_names`, or a list of
  alternatives (the first one a skeleton has is used), so files that name a node
  differently share a channel.
- `prompt_edges`: one line channel per `[start, end]` pair, a soft ridge along the
  segment weighted by `sqrt(w_start * w_end)`. An endpoint is a prompted node or a
  list of alternatives tried in order; an alternative that is itself a list is the
  midpoint of those nodes and needs all of them (its weight is their smallest). The
  edge above runs from `a`, or from the midpoint of `b` and `c` when `a` is
  missing, to `d`.
- `prompt_mode: keypoints_neighbors` adds the same channels for the other
  instances overlapping the crop (box IoU > 0.05, their element-wise maximum),
  doubling the channel count.
- `prompt_symmetrize_pairs`: optional list of `[node_a, node_b]` pairs (by name
  or index into `part_names`, matching entries in `prompt_nodes`) whose rendered
  Gaussian channels are replaced by their element-wise maximum (`torch.maximum`)
  on both target and neighbour channels, preserving the exact channel count.
  Useful when left and right stage-1 prompt keypoints should be treated
  symmetrically.
- `model_config.backbone_config.pretrained.prompt_channels` must equal the number
  of channels drawn; a mismatch is an error at config load.
- Training checks every `prompt_nodes` entry against the training files'
  skeletons: an entry that matches no node of any file (a typo, for example) is an
  error. An entry that only some files have is allowed, with a warning: the other
  files' instances get an empty channel for it.

Training draws the prompts from the ground truth and corrupts them like detector
output (`prompt_dropout_p`, `prompt_kpt_drop_p`, the `prompt_jitter_*` keys,
`prompt_single_corrupt_p`, `prompt_neighbor_dropout_p`, `prompt_max_neighbors`;
see the [data config reference](../configuration/data.md)). A dropped prompt is
all zeros, which keeps prompt-free (box-only) inference working. A horizontal flip
swaps prompt channels by the skeleton's symmetries, like the keypoints.

At inference, `sleap-nn predict -m <detector> -m <centered_instance>` matches the
detector's keypoints to `prompt_nodes` **by name** (a node the detector does not
predict is an empty channel), raises visibilities to `prompt_vis_power`, and draws
neighbours only from the detections that passed the detector's score threshold.
With `--flip_test`, the mirrored pass also swaps the prompts' left/right channels by
the symmetries of the crop model's skeleton, as training flips do: point channels,
line channels (a line whose mirror image is not one of the `prompt_edges` is only
mirrored, and a warning is logged) and neighbour channels.

Only neighbours with a point to draw are rendered, in training and at inference, so the
time and memory spent on neighbour channels grow with the number of overlapping animals,
not with `prompt_max_neighbors`.

**Token-space prompts.** By default the adapter projects the full-resolution
maps into the patch tokens with a `patch × patch` strided conv. With
`pretrained.prompt_token_space: true` (the default for the
[pixel-shuffle decoders](pretrained-backbones.md#vit-knobs), `vit_decoder:
pixshuf_*`) it instead average-pools the maps to the token grid (one cell per
patch) and applies a zero-initialized 1×1 conv: `patch²` times fewer adapter
weights and FLOPs, the same result for maps that are constant within each patch,
and the adapter also accepts maps drawn at token resolution `(H/16, W/16)`, which
refined-peaks exports take as a 256× smaller input (see
[Refined-peaks graph](#refined-peaks-graph)). Prompts are still drawn at crop
resolution in training and inference; nothing else changes. `init_from` converts
the adapter's kernel between the two forms (see the
[pretrained backbones guide](pretrained-backbones.md#vit-knobs)).

## Oriented crops

`oriented_crop: true` rotates every crop so the axis from a *back* point to a
*front* point is fixed (`+x`, or `-y` in a portrait crop), and sizes it by the
instance's body length instead of its box, so elongated instances fill the crop in
every orientation.

```yaml
data_config:
  preprocessing:
    oriented_crop: true
    oriented_crop_anterior_indices: [a, [b, c]]
    oriented_crop_anterior_scales: [1.0, 1.3]
    oriented_crop_posterior_indices: [d]
    oriented_crop_anterior: 1.6     # reach in front of the back point (body lengths)
    oriented_crop_posterior: 2.25   # reach behind it
```

- A front group's point is the mean of its present members; the front point is
  the mean of the present groups; the back point is the mean of the present
  `oriented_crop_posterior_indices`.
- The body length is `|front - back|` times the mean `oriented_crop_anterior_scales`
  factor of the present groups (a group that sits short of the true front gets a
  factor above 1), floored at `oriented_crop_min_scale_ratio` x the box's longer side.
- With no front group or no back point, or an axis shorter than
  `oriented_crop_min_trunk_ratio` x the box's longer side, the crop falls back to an
  axis-aligned square of `oriented_crop_fallback_scale` x the box's longer side.
- The nodes are checked like `prompt_nodes`: a node that no training file has is
  an error; one that only some files have is a warning, and those files'
  instances use the remaining nodes (or the fallback).
- Training uses the ground-truth points, jittered (`oriented_crop_kpt_jitter`),
  forces the fallback with probability `oriented_crop_fallback_p` (then rotating a
  full circle), optionally rotates non-fallback oriented crops by 180 degrees
  with probability `oriented_crop_heading_flip_180_p` (default `0.0`, updating
  spatial prompt channels from `OrientedCropSpec`, `PromptSpec`, and skeleton
  symmetries to make stage 2 robust to inverted stage-1 headings), and mirrors
  across the crop's axis. Validation samples carry the crop's inverse affine, so
  their predictions map back to the frame exactly.
- Inference needs a keypoint detector (its points are matched to the configured
  nodes by name and used when their visibility is at least
  `oriented_crop_vis_threshold`). Training (`cv2.warpAffine`) and inference
  (`grid_sample`) crops use the same pixel-center affine. By default a fallback
  crop gets an all-zero spatial prompt (its keypoints were not usable); set
  `oriented_crop_zero_target_prompt_on_fallback: true` to zero only the target
  prompt channels while keeping neighbour prompt channels (applied identically in
  warp training, checkpoint inference, and exported inference).

## Border-truncating crops

`crop_truncate_p` zooms some training crops in (by `1 / U(crop_truncate_scale_min,
crop_truncate_scale_max)`) and shifts them (up to `crop_truncate_shift` x the crop
size) so the crop border cuts the instance; a crop is kept only when at least two
labelled points stay inside. With oriented crops the shift pushes the back of the
instance out of the crop. Pairs with ProbPose, which learns which points are
outside the crop.

### Warp crop augmentations

Two additional warp-path augmentations live under `augmentation_config.geometric`
(both off by default, `crop_pipeline: warp` only):

- `distractor_curve_p` (`0.0`), `distractor_curve_width_min` (`2`),
  `distractor_curve_width_max` (`5`): draws an anti-aliased cubic Bezier
  distractor curve across the crop (supports RGB, grayscale, and dual-resolution
  distillation teacher crops).
- `curled_chain_warp_p` (`0.0`), `curled_chain_warp_amp` (`0.14`): requires
  `oriented_crop: true`; applies an invertible C1 bend warp to the distal half of
  the crop (peak transverse displacement as a fraction of crop width), warping
  both pixels and finite keypoints analytically.

## ProbPose head

`head_configs.centered_instance.confmaps.probpose_head: true` adds a small head
predicting, per node, whether the point is inside the crop, visible and inside
the crop, and outside the crop (ProbPose, Purkrabek and Matas, CVPR 2025), trained with a binary
cross-entropy weighted by `probpose_loss_weight`. `probpose_eoks_head: true` also
predicts each crop's expected OKS (`probpose_eoks_loss_weight`). The warp dataset
emits the targets, so these heads need `crop_pipeline: warp`: with the legacy
crop pipeline they get no targets and train with no loss (no warning yet). At
inference the probabilities are returned per instance (`Outputs.pred_probpose`
and `Outputs.pred_probpose_eoks`), and `--probpose_threshold` /
`--probpose-threshold` (Python: `PostprocessConfig.probpose_threshold > 0` or
`probpose_threshold=`) drops points whose in-crop probability falls below the
threshold on both checkpoints and exported models.

Channel 1 means "visible and inside the crop" since sleap-nn 0.4.0a6 (PR 969).
Models trained with 0.4.0a5 or earlier predict "labelled, has a location" on it,
so on them the visibility options below do not threshold visibility.

More inference options (all off by default; checkpoints, `--flip_test` and
refined-peaks exports; they apply to the main model only, not to a
`--part_model` stage):

- `--probpose_vis_threshold T` (`probpose_vis_threshold=`): `points["visible"]`
  is `p_visible >= T`. Occluded points keep their coordinates with
  `visible=False`. Absent / out-of-crop points (`p_in_crop < 0.5`) become `NaN`
  unless `--probpose_threshold` is given (`0` keeps them).
- `--probpose_drop_occluded`: occluded points become `NaN` too (threshold `0.5`
  when `--probpose_vis_threshold` is not set).
- `--probpose_score_mode {peak,in_crop,visible,peak_x_in_crop}`: the source of
  the point scores. Only point scores change; instance scores stay the same.
- `--probpose_save_metadata {none,eoks,all}`: write `probpose_eoks` (and, with
  `all`, JSON per-point `probpose_in_crop` / `probpose_visible` /
  `probpose_oob`) to `PredictedInstance.metadata`. `all` is **experimental**:
  its JSON layout will move to per-point columns.

`visible=False` points with coordinates, and saved metadata, make a default
`Labels.save` write SLP format 3.0, which sleap-io < 0.10 cannot open (pass
`slp_version="v2"` for the older layout, which loses them). `Instance.numpy()`
returns `NaN` for such points unless called with `invisible_as_nan=False`. These
options on a model with no ProbPose output log a warning and do nothing.

`cosine_head: true` replaces the confidence-map head's output convolution with a
cosine-similarity one (`cosine_scale`).

Two training options adjust what the ProbPose head and the confidence maps
learn from occluded points. `data_config.preprocessing.probpose_vis_ignore_files` lists
training or validation files (matched as `file_scales` keys are) whose visibility
flags are not meaningful, for example 3D reprojections: their `visible` target
gets no loss, while in-crop and out-of-crop stay trained. Each entry must match
exactly one file. `data_config.supervise_occluded_exclude_nodes` lists node name
patterns (`fnmatch` wildcards such as `"*paw*"`, matched against the whole name)
whose occluded points with estimated coordinates get no confidence-map loss, for
nodes whose estimates are unreliable; the ProbPose head still trains on them, and
they still count for the crop box and `instance_filter`. It needs
`node_loss_mask: true`, and a pattern that matches no node is warned about. Both
are experimental, need `crop_pipeline: warp`, and are saved to
`training_config.yaml` only when set.

## ImCorr sub-pixel refinement head

`head_configs.centered_instance.confmaps.imcorr_head: true` adds
`ImCorrRefinementHead` (`model.imcorr_head`), a local sub-pixel coordinate
refinement head that samples a static `imcorr_window x imcorr_window` patch
(default `5`, odd) from stride-2 detail features (`detail_s2` exposed by
`vit_detail_skip`, with fallback to decoder-stride features) around detached
coarse windowed soft-argmax peaks via a single
`F.grid_sample(..., align_corners=False)` call, and predicts a bounded offset
(`imcorr_max_offset`, default `4.0` crop pixels; `imcorr_proj_channels: 16`,
`imcorr_hidden_dim: 32`).

- Zero-initialized (preserved after Xavier initialization) so initial offsets are
  zero.
- Trained with a masked normalized Smooth-L1 coordinate loss weighted by
  `imcorr_loss_weight` (default `0.01`).
- Supports `--nodes` / `--node_prefix` slicing (`slice_nodes`).
- At inference (both checkpoint and refined-peaks export), `ImCorrCoords`
  (`imcorr_xy` in refined-peaks exports) replaces the coarse peaks in
  `CenteredInstanceLayer.postprocess`.

## Chirality head and view-factored handedness

`head_configs.centered_instance.confmaps.chirality_head: true` adds a global
average-plus-max pooled 1-logit 2D handedness head (`model.chirality_head`)
supervised by BCE loss (`chirality_loss_weight`, default `0.0005`) from explicit
config-driven geometry (nothing is inferred from node names):

```yaml
model_config:
  head_configs:
    centered_instance:
      confmaps:
        chirality_head: true
        chirality_view_factored: true
        chirality_loss_weight: 0.0005
        chirality_anterior_node: a
        chirality_posterior_node: d
        chirality_bilateral_pairs: [[b, c]]
```

- `chirality_anterior_node` / `chirality_posterior_node`: directed axis nodes
  (by name or index into `part_names`).
- `chirality_bilateral_pairs`: explicit `[left, right]` node pairs (by name or
  index into `part_names`) defining the signed cross-product handedness target
  and bilateral channel swap.
- `chirality_feature_source`: `decoder` (default) or `encoder`. `encoder` reads the
  last encoder feature map, detached, so the chirality loss trains only the head.
- `chirality_pos_weight`: BCE weight of the positive class (default `1.0`); raise it
  when positive-handedness samples are rare.
- With `chirality_view_factored: true`, training algebraically swaps targets
  (heatmaps, keypoints, `node_weights`, and ProbPose targets/masks) into
  canonical negative-handedness order while supervising `ChiralityHead` on the
  original handedness.
- At inference, `apply_view_factored_chirality_swap` permutes bilateral channels
  on `CenteredInstanceConfmapsHead`, `ImCorrCoords`, `ImCorrDelta`, and
  `ProbPoseHead` (and their refined-peaks export equivalents) according to
  `--chirality_view` / `--chirality-view` (Python: `chirality_prior=`):
  `auto` (default, follows predicted chirality), `positive`, or `negative`.
  Predictions also expose `Outputs.pred_chirality`. In-graph permutation is
  skipped during training and ONNX/JIT tracing so exported graphs stay
  static-shape and caller-controllable post-graph.

### Post-hoc chirality sign enforcement

For models without a view-factored chirality head, `--chirality_sign_enforce`
(Python: `chirality_sign_enforce=`, `PostprocessConfig.chirality_sign_enforce`)
fixes left/right swaps when the camera side is known: `positive` = camera below
the animal (ventral view), `negative` = camera above (dorsal view), `none`
(default) does nothing. Per instance, the mean signed sine of
`(anterior - posterior) x (left - right)` over the bilateral pairs is compared
with the target, and the bilateral channels (keypoints, scores, ProbPose
outputs, visibility and returned confmaps) are swapped when it contradicts it.
The pairs are `chirality_bilateral_pairs` (`[left, right]`) when the head config
sets them, and the swap then uses exactly those pairs; otherwise the measured
pairs are the skeleton symmetries whose nodes carry left/right tokens and the
swap uses all symmetries. The axis is `chirality_anterior_node` /
`chirality_posterior_node`, else nodes named `nose` / `tail_base`. Missing
geometry logs a warning and disables it; a skeleton where a node has two
symmetry partners (and no configured pairs) raises. It applies to top-down
centered-instance models (main model only, not a `--part_model` stage); on other
models it logs a warning and does nothing.

### Files exempt from the swap

The handedness sign is meaningful when the camera looks down or up at the
animal: it tells which of the two views a crop shows. When a model trains on a
merged skeleton across datasets from several camera views, some views do not
fit that rule. In a side view the left and right landmarks nearly coincide in
the image, so the sign is set by labelling noise and can change from one frame
to the next for the same animal; the swap would then present the same image
with left and right exchanged at random. List such files in
`data_config.preprocessing.chirality_no_swap_files` (off by default):

```yaml
data_config:
  train_labels_path: [top_a.slp, top_b.slp, side_a.slp, side_b.slp]
  val_labels_path: [top_a.val.slp, side_a.val.slp]
  preprocessing:
    crop_pipeline: warp
    chirality_no_swap_files: [side_a, side_a.val, side_b.slp]
```

- Entries match training and validation files as `file_scales` keys do: by path,
  file name, or file name up to the first `.`; a validation split of a training
  file matches that file. An entry that matches no file, or more than one, is an
  error. It needs `chirality_view_factored: true` and a `centered_instance`
  model (warp or legacy crop pipeline).
- The samples of listed files carry a `chirality_no_swap` flag. Their targets,
  keypoints, `node_weights` and ProbPose targets stay in labelled order, and
  the chirality logit is trained towards the "do not swap" class (target `0`)
  for every one of them, also when their keypoints give no sign. Other files
  train exactly as before.
- `{train,val}/chirality_acc` and `chirality_{pos,neg}_acc` leave the exempt
  samples out; their accuracy is logged as `{train,val}/chirality_exempt_acc`.
- A horizontal flip (`flip_p`) mirrors the crop and exchanges the symmetric
  nodes' labels, which leaves the sign of a crop as it was; an exempt crop stays
  exempt after a flip.
- Distillation forwards the teacher with `chirality_prior="negative"` (never
  swap). For exempt crops the student's targets are in labelled order, so the
  teacher's outputs match them when the teacher was trained with the same files
  exempt (or without the view-factored swap).
- Prediction needs no option: with `--chirality_view auto` the logit decides
  per animal, and for an animal from an exempt kind of view it was trained to
  leave the predictions as they are. `negative` never swaps, which is also what
  exempt views trained on; `positive` swaps every animal, which exchanges left
  and right for animals from exempt views. For a model trained on several kinds
  of view, use `auto` when a video may show any of them, and `negative` to take
  the logit out of the decision for a camera of an exempt kind.

## ViT decoder options

For `vit_decoder: classic` (ViTPose's deconvolution decoder):

- `vit_decoder_norm`: `batch` (default) or `group` normalization.
- `vit_decoder_upsample`: `deconv` (default) or `pixelshuffle`.
- `vit_decoder_pepa_tcsu`: a zero-initialized learned-offset upsampler;
  `vit_decoder_pepa_tcsu_norm` (`batch` | `group` | `null`, default `null`)
  overrides its normalization independently of `vit_decoder_norm`.
- `vit_detail_skip` (`output_stride: 4` only): a light convolutional skip from the
  input image added to the decoder output, zero-initialized
  (`vit_detail_skip_channels`, `vit_detail_skip_norm` inheriting
  `vit_decoder_norm` when `null`, `vit_detail_skip_strip` for 1x7 + 7x1 strip
  convolutions, `vit_detail_skip_anchor_gate` for a learned scalar gate). Also
  exposes intermediate stride-2 stem features (`detail_s2`) for
  `ImCorrRefinementHead` without recomputing the stem.
- **SAGE multi-depth token fusion** (`SAGEMultiDepthFusion`,
  `model.backbone.sage_fusion`): `vit_sage_layers` (1-indexed list of at least
  two ViT layers, e.g. `[6, 9, 12]` or `[3, 6, 9]`; overrides `layers` when set),
  `vit_sage_bottleneck` (default `64`), and `vit_sage_norm` (`batch` | `group`,
  default `batch`). Fuses shallower tapped layers into the deepest tap via
  zero-initialized 1x1 bottleneck projections and learnable per-tap `tanh`
  residual gates.
- **Physical `timm` ViT block truncation**: when the deepest tapped layer is
  shallower than the full ViT depth (for example `vit_sage_layers: [3, 6, 9]` on
  a 12-layer ViT), unused tail blocks (`blocks[last:]`) are physically removed
  from `timm_model.blocks` so inference and export carry no dead blocks. A
  `load_state_dict` pre-hook ignores dead `blocks.{>=last}.*` keys when loading
  older untruncated checkpoints under `strict=True`.
- **Algebraic BatchNorm folding (`fuse_bn_for_export`)**:
  `Conv2d`/`ConvTranspose2d + BatchNorm2d` pairs across `ViTPoseDecoder`,
  `PEPATCSUUpsample`, `ViTDetailSkip`, `SAGEMultiDepthFusion` and the
  pixel-shuffle decoder's stride-8 stem fold in place
  before ONNX tracing (`sleap-nn export --fuse-bn`, on by default; disable with
  `--no-fuse-bn`), leaving zero `BatchNormalization` ops in exported direct
  decoders.

`vit_decoder: pixshuf_s4` / `pixshuf_s4_s8` (`PixelShufflePoseDecoder`) is a
lighter alternative to `classic`: two `1x1 conv + PixelShuffle(2) + GELU` stages
from stride 16 to stride 4, with an optional stride-8 image stem (`_s8`,
`vit_detail_skip_channels` wide) gated into the stride-8 map. The options above
except BatchNorm folding do not apply to it, and it defaults to token-space
prompts (see [Spatial prompts](#spatial-prompts) and the
[pretrained backbones guide](pretrained-backbones.md#vit-knobs)).

## Window soft-argmax refinement

`sleap-nn predict --integral_refinement window_soft_argmax` refines each global
peak with a softmax-weighted mean over its 5 x 5 neighborhood (`beta = 8`). It uses
static shapes only, so it also runs inside exported graphs (below).

## Stage-2 Pose-OKS duplicate NMS

Opt-in greedy Box-IoU + Pose-OKS duplicate suppression (`pose_oks_duplicate_nms`)
on top-down inference outputs (off by default):

```bash
sleap-nn predict -i video.mp4 -m models/detector -m models/pose \
    --pose_nms_oks_threshold 0.5 --pose_nms_box_iou 0.6
```

- `--pose_nms_oks_threshold` / `--pose-nms-oks-threshold` (default `None`, off;
  in `[0, 1]`): enables Stage-2 duplicate suppression.
- `--pose_nms_box_iou` / `--pose-nms-box-iou` (default `0.60`): unconditionally
  suppresses lower-scoring overlapping detections whose box IoU exceeds this
  threshold.
- Lower-scoring detections with box IoU at least `pose_nms_min_box_iou` (`0.20`)
  are also suppressed when Pose-OKS (scale `pose_nms_oks_sigma: 0.10`) over at
  least `pose_nms_min_shared_kpts` (`3`) shared keypoints with confidence at
  least `pose_nms_min_kpt_conf` (`0.25`) meets or exceeds
  `pose_nms_oks_threshold` (all configurable on `PostprocessConfig`).
- Works identically on checkpoint and exported top-down pipelines (see
  [Post-Processing Filters](post-processing-filters.md#stage-2-pose-oks-duplicate-nms-top-down)).

## Chain losses

`trainer_config.chain_losses` adds auxiliary losses on ordered node chains (for
example a spine or a limb) and diagonal-Fisher regularization, all off by default
and all requiring explicit node names where chains or scales are used:

```yaml
trainer_config:
  chain_losses:
    keypoint_chains: [[d, e, f]]   # names or part indices, anchor node first
    scale_pairs: [[a, d]]
    s2hand_enabled: true           # bone-vector directions along each chain
    blapose_enabled: true          # penalties on too-long hops and sharp bends
    trace_enabled: true            # a training-only polyline head on the decoder features
    rspose_enabled: true           # ranking loss on the labelled channels
    fisher_split_enabled: true     # diagonal-Fisher subspace decorrelation + stability anchor
    fisher_split_weight: 0.01      # defaults to 0.0; set > 0 alongside fisher_split_enabled: true
    fisher_split_blocks: 3         # final transformer blocks tracked
    fisher_split_ema: 0.95
```

S2HAND, BLAPose and TRACE need `keypoint_chains`; BLAPose also needs `scale_pairs`
(node pairs whose distance is the body scale). `DiagonalFisherBlockSplit`
(`fisher_split_*`; `fisher_split_weight` defaults to `0.0`, so set a positive
weight such as `0.01` alongside `fisher_split_enabled: true`) applies channel
subspace decorrelation and a last-block Fisher-weighted parameter stability
anchor updated before each optimizer step.
The TRACE head, chain losses, and `DatasetResidualHead` below are all
training-only: they are excluded from inference and stripped on safetensors
export (`--format safetensors`), so checkpoints reload strictly (`strict=True`).

**Training-only per-dataset residual head (`DatasetResidualHead`):** set
`trainer_config.dataset_residual_rank > 0` (default `0`, off) and optional
`trainer_config.dataset_residual_l2` (default `0.0`) on multi-dataset
`centered_instance` runs to attach a low-rank per-dataset residual offset head
(auto-sized from `len(data_config.train_labels_path)`) on the Lightning module
only. Its weights are saved outside `state_dict` (in
`checkpoint["dataset_residual_head"]`), restored on resume, and stripped on
inference and safetensors export for zero inference overhead.

## Dynamic importance sampling

With a [balanced sampler](warp-data-path.md#mixing-datasets) (`per_sample: true`)
and one validation file per training file,
`trainer_config.balanced_sampler.dynamic_importance_gamma > 0` re-weights each
file after every validation by `clip((L_file / median(L)) ** gamma,
dynamic_importance_min_mult, dynamic_importance_max_mult)` on an exponential
moving average (`dynamic_importance_ema`) of its validation loss, so files the
model does worse on are drawn more often.

## SPDAdamW and Gram anchoring

`optimizer_name: SPDAdamW` and `trainer_config.gram_anchoring` (see the
[DETR guide](bbox-detr.md#more-training-options-experimental)) also work for
`centered_instance` models with a pretrained ViT backbone (SPDAdamW works with any
model whose backbone has a `pretrained` encoder; Gram anchoring needs a timm ViT
and is limited to `bbox_detr` and `centered_instance`). SPDAdamW holds back the
decayed weight matrices of the encoder (the decay halves of its per-depth groups;
not biases, norms, positional embeddings or tokens): when a step moves one further
from its pretrained value although the gradient points back toward that value
(momentum carried it on), the increase in distance is cut by the fraction
`optimizer.spd_lambda`. Steps that the gradient supports are left alone.
Those anchors are the backbone's snapshot of its loaded pretrained weights, or,
when the backbone was built without pretrained weights (for example warm-started
with `init_from`), the pretrained Gram teacher's encoder, matched by parameter name
and shape (the same model when the teacher is the backbone's own model name). A
parameter without a matching anchor is left alone; with no anchor at all, or
without `optimizer.weight_decay`, SPDAdamW warns and trains as AdamW.

## Export

Every option above exports to ONNX (tested against onnxruntime at opset 17), with
`Conv2d`/`ConvTranspose2d + BatchNorm2d` folding enabled by default (`--fuse-bn`;
pass `--no-fuse-bn` to disable). A model with spatial prompts exports a two-input
graph (`image`, `prompt_maps`) with `--network-only`; auxiliary heads
(`ProbPoseHead`, `ProbPoseEOKS`, `ImCorrCoords`, `ChiralityHead`) ride along
there, so `sleap-nn predict` with the exported network gets the same head outputs
and applies `--probpose_threshold`, `--chirality_view`, and Stage-2 Pose-NMS as
with the checkpoint.

### Refined-peaks graph

`sleap-nn export <centered_instance dir> --peak-refinement window_soft_argmax`
exports a static-shape graph that finds and refines the peaks in-graph, runnable
both from external runtimes and natively through `sleap-nn predict` /
`Predictor.from_export_dir`:

- inputs, `float32`, dynamic batch on every input, static height and width:
  `image` `(batch, C, H, W)` in `[0, 255]` (scaled in the graph), and, for a
  model with spatial prompts, `prompt_maps` drawn by the caller:
  `(batch, prompt_channels, H, W)`, or, for a model with
  [token-space prompts](#spatial-prompts) (`pretrained.prompt_token_space`, the
  pixel-shuffle decoders' default), `(batch, prompt_channels, H/16, W/16)`: the
  maps drawn at crop size, average-pooled over each 16×16 patch (the token
  grid; the crop must be a multiple of 16 there, else the graph takes crop-size
  prompts and pools them itself);
- outputs, `float32`:
  - `peaks_px` `(batch, nodes, 2)`: each node's global confidence-map maximum
    refined by a window soft-argmax (`--soft-argmax-window`, default 5;
    `--soft-argmax-beta`, default 8), in crop pixels;
  - `peak_vals` `(batch, nodes)`: each node's maximum confidence-map value;
  - `imcorr_xy` `(batch, nodes, 2)`: image-correlated refined coordinates in crop
    pixels (only when `imcorr_head: true`);
  - `probpose` `(batch, nodes, 3)` (sigmoid: in crop, visible and in crop,
    outside the crop)
    and `probpose_eoks` `(batch, 1)` (sigmoid), when the ProbPose heads are
    present;
  - `chirality` `(batch, 1)` (sigmoid), when `chirality_head: true` (in-graph
    view-factored chirality swapping is skipped so the graph stays static-shape
    and caller-controllable via `--chirality_view` / `chirality_prior`);
  - `confmaps` `(batch, nodes, H_cm, W_cm)`: optional raw confidence maps when
    exported with `--export-confmaps` (off by default).

**No threshold is applied in the graph**: peak-confidence thresholding,
`probpose_threshold`, and view-factored bilateral channel swapping are applied
post-graph by the caller (and automatically by `sleap-nn predict` /
`Predictor.from_export_dir`). The node count is static and the graph has no
data-dependent ops. `export_metadata.json` records the layout under `peak_graph`
(refinement, window, beta, stride, inputs, outputs, auxiliary head flags,
`bn_layers_fused`, `thresholds_applied: false`) as well as
`chirality_flip_idx`, `prompt_symmetrize_pairs`,
`oriented_crop_zero_target_prompt_on_fallback`, and where the prompt input lives:
`prompt_space` (`image` or `token`), `prompt_hw` (its height and width) and
`prompt_stride` (16 for `token`, 1 for `image`). `--nodes` / `--node-prefix`
slice the model first. `--opt-batch-size` / `--max-batch-size` shape the
TensorRT profile of every input (a token-space `prompt_maps` keeps its token
grid). The decode (peak search, soft-argmax, output scaling, sigmoids) is the
graph's `wsa_decode` submodule: under strongly typed `--precision fp16`, pose
graphs with auxiliary or cosine heads use multi-scope FP16-E precision scoping,
which keeps it in fp32 (see [TensorRT precision](export.md#tensorrt-precision)).

The graph's peaks match `sleap-nn predict --integral_refinement
window_soft_argmax` except on exact ties of a node's maximum: the graph takes
the first maximum in row-major order, while the Python peak finder takes x and y
from separate reductions, so with two tied maxima it can report the x of one and
the y of the other.

`sleap-nn predict` and `Predictor.from_export_dir` run refined-peaks ONNX and
TensorRT exports natively — both alone (`Predictor.from_export_dir("exports/pose")`)
and composed as a two-stage pipeline (`sleap-nn predict -m exports/detector -m
exports/pose` or `Predictor.from_export_dir(["exports/detector", "exports/pose"])`).
When `imcorr_xy` is present, it replaces `peaks_px` as the refined peak
coordinates; `--peak_threshold`, `--probpose_threshold`, `--chirality_view`,
`--pose_nms_oks_threshold`, and `--pose_nms_box_iou` all apply post-graph.
`--flip_test` is refused for refined-peaks exports (use a checkpoint or
`--network-only` export for flip-test), and the legacy `sleap-nn track` command
runs no exported models. TensorRT engines of these graphs are not tested in CI.
For a token-space graph the runtime average-pools the prompts it draws at crop
size to `prompt_hw` (a prompt already of that size passes as it is), and a crop
without prompts gets zeros of that size, as do the ONNX Runtime and TensorRT
backends for an omitted prompt input (they size it from the graph's own static
height and width).

## Upgrading configs written for earlier versions of these options

Earlier versions of these options found their nodes from built-in node-name lists.
Those lists are gone, so a config written for them is refused with an error naming
the key to set (or, for a renamed section, the generic unknown-key error) instead
of training or predicting differently. Edit it once: for each feature it uses, add
the keys below with **your own skeleton's** node names (or indices into
`part_names`). The model's weights need no change: a checkpoint saved before the
edit loads strictly into the edited config.

| Earlier key | Current keys |
|-------------|--------------|
| `prompt_mode: kpt4` / `kpt4_nbr` | still read, as `keypoints` / `keypoints_neighbors`; add `prompt_nodes` and `prompt_edges` |
| `prompt_role_nodes` (or no node list at all) | `prompt_nodes` (the four role nodes, in role order) and `prompt_edges` |
| `prompt_bilateral_merge: true` (in `preprocessing` or `pretrained`) | `prompt_symmetrize_pairs: [[b, c]]` (the second and third role nodes) |
| `oriented_crop: true` without node lists | add `oriented_crop_anterior_indices`, `oriented_crop_anterior_scales`, `oriented_crop_posterior_indices` |
| the earlier chain-loss section, its chain list and its scale-pair list | `trainer_config.chain_losses`, `keypoint_chains` and `scale_pairs` |

With the four former prompt roles on nodes `a`, `b`, `c`, `d` (in role order),
these values reproduce the earlier channels and crops exactly:

```yaml
data_config:
  preprocessing:
    prompt_nodes: [a, b, c, d]
    prompt_edges: [[[a, [b, c]], d]]      # the former line channel
    oriented_crop_anterior_indices: [a, [b, c]]
    oriented_crop_anterior_scales: [1.0, 1.3]
    oriented_crop_posterior_indices: [d]
trainer_config:
  chain_losses:          # the earlier chain-loss section, renamed
    keypoint_chains: ... # its chain list
    scale_pairs: ...     # its scale-pair list
```

Earlier configs that relied on the name lists to find their chains must list
them now (`keypoint_chains`, `scale_pairs`).

The other direction does not work (a forward-compatibility break): a config
saved by this version lists every option above, at its off value when unused,
and earlier versions refuse those keys. Models and configs saved by 0.4.0a1 or
later therefore do not load in 0.4.0a0, even with every option off; load them
with the version they were trained with, or a later one. The same goes
for 0.4.0a3 and 0.4.0a2: see
[Between 0.4 pre-releases](upgrading-0.4.md#between-04-pre-releases).
