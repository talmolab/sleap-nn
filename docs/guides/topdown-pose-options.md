# Top-down pose options (experimental)

Options for the second stage of a top-down pipeline (`centered_instance`): spatial
keypoint prompts from a keypoint detector, crops oriented along each instance, a
ProbPose head, more ViT decoder choices, sub-pixel refinement, chain losses and
per-file importance sampling. Every option is **off by default**: a config that sets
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
  full circle), and mirrors across the crop's axis. Validation samples carry the
  crop's inverse affine, so their predictions map back to the frame exactly.
- Inference needs a keypoint detector (its points are matched to the configured
  nodes by name and used when their visibility is at least
  `oriented_crop_vis_threshold`). Training (`cv2.warpAffine`) and inference
  (`grid_sample`) crops use the same pixel-center affine. A fallback crop gets an
  all-zero spatial prompt (its keypoints were not usable).

## Border-truncating crops

`crop_truncate_p` zooms some training crops in (by `1 / U(crop_truncate_scale_min,
crop_truncate_scale_max)`) and shifts them (up to `crop_truncate_shift` x the crop
size) so the crop border cuts the instance; a crop is kept only when at least two
labelled points stay inside. With oriented crops the shift pushes the back of the
instance out of the crop. Pairs with ProbPose, which learns which points are
outside the crop.

## ProbPose head

`head_configs.centered_instance.confmaps.probpose_head: true` adds a small head
predicting, per node, whether the point is inside the crop, labelled, and outside
the crop (ProbPose, Purkrabek and Matas, CVPR 2025), trained with a binary
cross-entropy weighted by `probpose_loss_weight`. `probpose_eoks_head: true` also
predicts each crop's expected OKS (`probpose_eoks_loss_weight`). The warp dataset
emits the targets, so these heads need `crop_pipeline: warp`: with the legacy
crop pipeline they get no targets and train with no loss (no warning yet). At inference the probabilities are returned per instance
(`Outputs.pred_probpose`), and `PostprocessConfig.probpose_threshold > 0` drops the
points whose in-crop probability is below it (Python API).

`cosine_head: true` replaces the confidence-map head's output convolution with a
cosine-similarity one (`cosine_scale`).

## ViT decoder options

For `vit_decoder: classic` (ViTPose's deconvolution decoder):

- `vit_decoder_norm`: `batch` (default) or `group` normalization.
- `vit_decoder_upsample`: `deconv` (default) or `pixelshuffle`.
- `vit_decoder_pepa_tcsu`: a zero-initialized learned-offset upsampler.
- `vit_detail_skip` (`output_stride: 4` only): a light convolutional skip from the
  input image added to the decoder output, zero-initialized
  (`vit_detail_skip_channels`, `vit_detail_skip_strip` for 1x7 + 7x1 strip
  convolutions, `vit_detail_skip_anchor_gate` for a learned scalar gate).

## Window soft-argmax refinement

`sleap-nn predict --integral_refinement window_soft_argmax` refines each global
peak with a softmax-weighted mean over its 5 x 5 neighborhood (`beta = 8`). It uses
static shapes only, so it also runs inside exported graphs (below).

## Chain losses

`trainer_config.chain_losses` adds auxiliary losses on ordered node chains (for
example a spine or a limb), all off by default and all requiring explicit node
names:

```yaml
trainer_config:
  chain_losses:
    keypoint_chains: [[d, e, f]]   # names or part indices, anchor node first
    scale_pairs: [[a, d]]
    s2hand_enabled: true    # bone-vector directions along each chain
    blapose_enabled: true   # penalties on too-long hops and sharp bends
    trace_enabled: true     # a training-only polyline head on the decoder features
    rspose_enabled: true    # ranking loss on the labelled channels
```

S2HAND, BLAPose and TRACE need `keypoint_chains`; BLAPose also needs `scale_pairs`
(node pairs whose distance is the body scale). The TRACE head is training-only: it
is saved outside the model's `state_dict`, so the checkpoint loads into a plain
model.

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
and is limited to `bbox_detr` and `centered_instance`). SPDAdamW projects the
decayed weight matrices of the encoder (the decay halves of its per-depth groups;
not biases, norms, positional embeddings or tokens) toward their pretrained values.
Those anchors are the backbone's snapshot of its loaded pretrained weights, or,
when the backbone was built without pretrained weights (for example warm-started
with `init_from`), the pretrained Gram teacher's encoder, matched by parameter name
and shape (the same model when the teacher is the backbone's own model name). A
parameter without a matching anchor is not projected; with no anchor at all, or
without `optimizer.weight_decay`, SPDAdamW warns and trains as AdamW.

## Export

Every option above exports to ONNX (tested against onnxruntime at opset 17). A
model with spatial prompts exports a two-input graph (`image`, `prompt_maps`) with
`--network-only`; a model with a ProbPose head also returns the head's raw outputs
(`ProbPoseHead`, `ProbPoseEOKS`) there, so `sleap-nn predict` with the exported
network gets the same probabilities and applies `probpose_threshold` as with the
checkpoint.

### Refined-peaks graph

`sleap-nn export <centered_instance dir> --peak-refinement window_soft_argmax`
exports a graph that finds and refines the peaks itself, for runtimes that
cannot run the Python peak finder:

- inputs, `float32`, dynamic batch on every input, static height and width:
  `image` `(batch, C, H, W)` in `[0, 255]` (scaled in the graph), and, for a
  model with spatial prompts, `prompt_maps` `(batch, prompt_channels, H, W)`
  drawn by the caller;
- outputs, `float32`: `peaks_px` `(batch, nodes, 2)`, each node's global
  confidence-map maximum refined by a window soft-argmax
  (`--soft-argmax-window`, default 5; `--soft-argmax-beta`, default 8), in crop
  pixels; `peak_vals` `(batch, nodes)`, each node's maximum value; with a
  ProbPose head, `probpose` `(batch, nodes, 3)` (sigmoid: in crop, labelled,
  outside the crop) and, with its expected-OKS output, `probpose_eoks`
  `(batch, 1)`.

**No threshold is applied in the graph**: drop peaks below your peak threshold,
and points whose in-crop probability is below your ProbPose threshold, yourself
(the PyTorch path applies `probpose_threshold`; this graph only reports the
probabilities). The node count is static and the graph has no data-dependent ops.
`export_metadata.json` records the layout under `peak_graph` (refinement,
window, beta, stride, inputs, outputs, `thresholds_applied: false`). `--nodes` /
`--node-prefix` slice the model first. `--opt-batch-size` / `--max-batch-size`
shape the TensorRT profile of every input.

The graph's peaks match `sleap-nn predict --integral_refinement
window_soft_argmax` except on exact ties of a node's maximum: the graph takes
the first maximum in row-major order, while the Python peak finder takes x and y
from separate reductions, so with two tied maxima it can report the x of one and
the y of the other.

`sleap-nn predict` does not run this graph yet and refuses such an export
directory (`sleap-nn track` runs no exported models); use it from your own
runtime, or export without `--peak-refinement` to predict with sleap-nn. TensorRT engines of these graphs are not tested in CI.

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
with the version they were trained with, or a later one.
