# Sample Configs

Ready-to-use configuration templates for common scenarios.

---

## By Model Type

### Single Instance

One animal per frame.

| Config | Backbone | Receptive Field |
|--------|----------|-----------------|
| [single_instance_unet_medium](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_single_instance_unet_medium_rf.yaml) | UNet | Medium |
| [single_instance_unet_large](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_single_instance_unet_large_rf.yaml) | UNet | Large |

### Top-Down

Two-stage: centroid detection + pose estimation.

| Config | Backbone | Notes |
|--------|----------|-------|
| [centroid_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_centroid_unet.yaml) | UNet | Stage 1 |
| [centroid_swint](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_centroid_swint.yaml) | Swin-T | Stage 1 |
| [centered_instance_unet_medium](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_topdown_centered_instance_unet_medium_rf.yaml) | UNet | Stage 2, Medium |
| [centered_instance_unet_large](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_topdown_centered_instance_unet_large_rf.yaml) | UNet | Stage 2, Large |
| [centered_instance_pretrained_vit](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_topdown_centered_instance_pretrained_vit.yaml) | Pretrained (DINOv3 ViT-S/16 via timm) | Stage 2; plain ViT + feature-pyramid neck; see the [Pretrained Backbones guide](../guides/pretrained-backbones.md) |

### Centroid-Only (points)

First-class single-stage "animals-as-points" model: one centroid per animal, no
per-keypoint pose. This is a **standalone** centroid model — distinct from the
top-down stage-1 centroid configs above, which are paired with a
centered-instance model and trained on downscaled whole frames. Trains at full
resolution; inference collapses to a single-node `'centroid'` skeleton. See the
[Centroid-Only Inference guide](../guides/centroid-only-inference.md).

| Config | Backbone | Notes |
|--------|----------|-------|
| [centroid_unet_standalone](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_centroid_unet_standalone.yaml) | UNet | Standalone, full-res, NOT top-down stage-1 |

### Volumetric 3D (multi-camera)

A 3D UNet over a trained, frozen centered-instance model's maps, unprojected into a
cube per animal across calibrated cameras. Trains on `.slp` files with recording
sessions. See the [Volumetric 3D guide](../guides/volumetric-3d.md).

| Config | Backbone | Notes |
|--------|----------|-------|
| [centered_volume_unet3d](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_centered_volume_unet3d.yaml) | 3D UNet | After a centered-instance model; the 2026-11 study's recipe |

### Bottom-Up

Single-stage multi-instance.

| Config | Backbone | Receptive Field |
|--------|----------|-----------------|
| [bottomup_unet_medium](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bottomup_unet_medium_rf.yaml) | UNet | Medium |
| [bottomup_unet_large](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bottomup_unet_large_rf.yaml) | UNet | Large |
| [bottomup_convnext](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bottomup_convnext.yaml) | ConvNeXt | - |

### Multi-Class (Identity)

With supervised identity tracking.

| Config | Model Type | Backbone |
|--------|-----------|----------|
| [multi_class_bottomup](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_multi_class_bottomup_unet.yaml) | Bottom-Up | UNet |
| [multi_class_topdown](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_topdown_multi_class_centered_instance_unet.yaml) | Top-Down | UNet |

### Segmentation (masks)

Masks instead of keypoints. `fg_threshold` / `min_mask_area` are inference-time
args; train at `scale: 1.0`.

| Config | Backbone | Notes |
|--------|----------|-------|
| [bottomup_segmentation_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bottomup_segmentation_unet.yaml) | UNet | Foreground + center + offsets heads |
| [bottomup_segmentation_pretrained](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bottomup_segmentation_pretrained.yaml) | Pretrained (HuggingFace ConvNeXtV2) | Reuse an external pretrained encoder; see the [Pretrained Backbones guide](../guides/pretrained-backbones.md) |
| [centered_instance_segmentation_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_topdown_centered_instance_segmentation_unet.yaml) | UNet | Top-down stage 2: the centered instance's mask on a centroid crop; pair with a `centroid` model. See the [Top-down segmentation guide](../guides/topdown-segmentation.md) |
| [semantic_segmentation_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_semantic_segmentation_unet.yaml) | UNet | Whole-frame foreground/background map, no instances. See the [Semantic segmentation guide](../guides/semantic-segmentation.md) |

### Embedding (appearance / re-ID)

Maps each instance crop to an appearance vector for embedding-based tracking. See
the [Embedding tracking guide](../guides/embedding-tracking.md).

| Config | Backbone | Notes |
|--------|----------|-------|
| [embedding_convnext](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_embedding_convnext.yaml) | ConvNeXt-Tiny (ImageNet weights) | SupCon over global identities (`positives.scope: global_id`), P x K sampler; deliberately gentle augmentation |

### Bounding boxes

Box detectors trained on the labels' boxes, or on boxes derived from poses / masks
(`data_config.bbox_source`). See the [Bounding-box detection guide](../guides/bbox-detection.md).

| Config | Backbone | Notes |
|--------|----------|-------|
| [bbox_centernet_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_centernet_unet.yaml) | UNet | CenterNet-style: center heatmap + size + offset at stride 4 |
| [bbox_ssd_unet](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_ssd_unet.yaml) | UNet | SSD-style: anchors over strides 8/16/32, auto-sized from the training boxes |
| [bbox_detr_dinov3_s_animals](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_detr_dinov3_s_animals.yaml) | DINOv3 ViT-S (pretrained) | `bbox_detr` for animals: fresh decoder, one class, 100 queries, token-width input size, 200 epochs ([guide](../guides/bbox-detr.md)) |
| [bbox_detr_dinov3_b_person](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_detr_dinov3_b_person.yaml) | DINOv3 ViT-B (pretrained) | Human detector, stage 1: Objects365 + Open Images person boxes, 704 px |
| [bbox_detr_dinov3_b_person_stage2](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_detr_dinov3_b_person_stage2.yaml) | DINOv3 ViT-B | Human detector, stage 2: from stage 1 on 5 pose datasets mixed per sample |
| [bbox_detr_rfdetr_m_person](https://github.com/talmolab/sleap-nn/blob/main/docs/sample_configs/config_bbox_detr_rfdetr_m_person.yaml) | RF-DETR-M (imported) | Fine-tune an imported RF-DETR-M to one class (`sleap-nn import-rfdetr medium` first) |

---

## Quick Start Templates

### Minimal Single Instance

```yaml
data_config:
  train_labels_path:
    - train.slp

model_config:
  backbone_config:
    unet:
      filters: 32
      max_stride: 16
  head_configs:
    single_instance:
      confmaps:
        sigma: 5.0

trainer_config:
  max_epochs: 100
  save_ckpt: true
  ckpt_dir: models
  run_name: single_instance
```

### Minimal Bottom-Up

```yaml
data_config:
  train_labels_path:
    - train.slp

model_config:
  backbone_config:
    unet:
      filters: 32
      max_stride: 32
      output_stride: 4
  head_configs:
    bottomup:
      confmaps:
        sigma: 2.5
        output_stride: 4
      pafs:
        sigma: 75.0
        output_stride: 8

trainer_config:
  max_epochs: 200
  save_ckpt: true
  ckpt_dir: models
  run_name: bottomup
```

### Minimal Top-Down (Centroid)

```yaml
data_config:
  train_labels_path:
    - train.slp

model_config:
  backbone_config:
    unet:
      filters: 32
      max_stride: 16
  head_configs:
    centroid:
      confmaps:
        sigma: 5.0

trainer_config:
  max_epochs: 100
  save_ckpt: true
  ckpt_dir: models
  run_name: centroid
```

### Minimal Top-Down (Instance)

```yaml
data_config:
  train_labels_path:
    - train.slp
  preprocessing:
    crop_size: 256

model_config:
  backbone_config:
    unet:
      filters: 32
      max_stride: 16
  head_configs:
    centered_instance:
      confmaps:
        sigma: 5.0

trainer_config:
  max_epochs: 100
  save_ckpt: true
  ckpt_dir: models
  run_name: centered_instance
```

---

## Download All Samples

```bash
# Clone the repo
git clone https://github.com/talmolab/sleap-nn.git

# Configs are in docs/sample_configs/
ls sleap-nn/docs/sample_configs/
```

---

## Customize a Sample

1. Download a sample config
2. Update `train_labels_path` and `val_labels_path`
3. Adjust `ckpt_dir` and `run_name`
4. Run training:

```bash
sleap-nn train --config my_config.yaml
```

---

## Tips

!!! tip "Start with medium receptive field"
    Medium RF configs are a good balance of speed and accuracy.

!!! tip "Use augmentation"
    All sample configs set `use_augmentations_train: true`; disable it with `use_augmentations_train: false` for debugging. One exception in practice: `config_bottomup_segmentation_pretrained.yaml` leaves `geometric: null` and every intensity probability at `0.0`, so no transform runs until you add a geometric block or raise a `*_p`.

!!! tip "Check your data first"
    Open your `.slp` file in SLEAP to verify labels before training.
