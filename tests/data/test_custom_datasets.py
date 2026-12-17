import io
import sys

from omegaconf import DictConfig, OmegaConf
import sleap_io as sio
import torch
import pytest
from sleap_nn.data import custom_datasets
from sleap_nn.data.custom_datasets import (
    BottomUpDataset,
    BottomUpMultiClassDataset,
    CenteredInstanceDataset,
    TopDownCenteredInstanceMultiClassDataset,
    CentroidDataset,
    SingleInstanceDataset,
    InfiniteDataLoader,
    get_steps_per_epoch,
    labels_have_user_centroids,
    resolve_centroid_source,
)
from sleap_nn.data.instance_centroids import generate_centroids


def test_bottomup_dataset(minimal_instance, tmp_path):
    """Test BottomUpDataset class."""
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    pafs_head = DictConfig({"sigma": 4, "output_stride": 4})

    dataset = BottomUpDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=base_bottom_config.use_augmentations_train,
    )

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "part_affinity_fields",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["confidence_maps"].shape == (1, 2, 192, 192)
    assert sample["part_affinity_fields"].shape == (2, 96, 96)

    # with scaling
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 0.5,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    dataset = BottomUpDataset(
        max_stride=32,
        scale=0.5,
        ensure_rgb=True,
        ensure_grayscale=False,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[sio.load_slp(minimal_instance)],
        cache_img="memory",
        apply_aug=base_bottom_config.use_augmentations_train,
    )
    dataset._fill_cache([sio.load_slp(minimal_instance)])

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "part_affinity_fields",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 3, 192, 192)
    assert sample["confidence_maps"].shape == (1, 2, 96, 96)
    assert sample["part_affinity_fields"].shape == (2, 48, 48)

    # with padding
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                    "mixup_p": 0.5,
                },
            },
        }
    )

    dataset = BottomUpDataset(
        max_stride=256,
        scale=1.0,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=base_bottom_config.use_augmentations_train,
    )

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "part_affinity_fields",
        "labels_idx",
        "eff_scale",
    ]

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 512, 512)
    assert sample["confidence_maps"].shape == (1, 2, 256, 256)
    assert sample["part_affinity_fields"].shape == (2, 128, 128)

    ## test with disk caching
    dataset = BottomUpDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=base_bottom_config.use_augmentations_train,
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache([sio.load_slp(minimal_instance)])

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "part_affinity_fields",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["confidence_maps"].shape == (1, 2, 192, 192)
    assert sample["part_affinity_fields"].shape == (2, 96, 96)


def test_bottomup_multiclass_dataset(minimal_instance, tmp_path):
    """Test BottomUpDataset class."""
    tracked_labels = sio.load_slp(minimal_instance)
    tracks = 0
    for lf in tracked_labels:
        for instance in lf.instances:
            instance.track = sio.Track(f"{tracks}")
            tracks += 1
    tracked_labels.update()
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    class_maps_head = DictConfig(
        {
            "sigma": 4,
            "output_stride": 4,
            "classes": [x.name for x in tracked_labels.tracks],
        }
    )

    dataset = BottomUpMultiClassDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        class_maps_head_config=class_maps_head,
        labels=[tracked_labels],
        apply_aug=base_bottom_config.use_augmentations_train,
    )

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "class_maps",
        "labels_idx",
        "num_tracks",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["confidence_maps"].shape == (1, 2, 192, 192)
    assert sample["class_maps"].shape == (1, 2, 96, 96)

    # with scaling
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 0.5,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    dataset = BottomUpMultiClassDataset(
        max_stride=32,
        scale=0.5,
        ensure_rgb=True,
        ensure_grayscale=False,
        confmap_head_config=confmap_head,
        class_maps_head_config=class_maps_head,
        labels=[tracked_labels],
        cache_img="memory",
        apply_aug=base_bottom_config.use_augmentations_train,
    )
    dataset._fill_cache([tracked_labels])

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 3, 192, 192)
    assert sample["confidence_maps"].shape == (1, 2, 96, 96)
    assert sample["class_maps"].shape == (1, 2, 48, 48)

    # with padding
    base_bottom_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )
    dataset = BottomUpMultiClassDataset(
        max_stride=256,
        scale=1.0,
        confmap_head_config=confmap_head,
        class_maps_head_config=class_maps_head,
        labels=[tracked_labels],
        apply_aug=base_bottom_config.use_augmentations_train,
    )

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 512, 512)
    assert sample["confidence_maps"].shape == (1, 2, 256, 256)
    assert sample["class_maps"].shape == (1, 2, 128, 128)

    ## test with disk caching
    dataset = BottomUpMultiClassDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        class_maps_head_config=class_maps_head,
        labels=[tracked_labels],
        apply_aug=base_bottom_config.use_augmentations_train,
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache([tracked_labels])

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["confidence_maps"].shape == (1, 2, 192, 192)
    assert sample["class_maps"].shape == (1, 2, 96, 96)


def test_centered_instance_dataset(minimal_instance, tmp_path):
    """Test the CenteredInstanceDataset."""
    crop_size = 160
    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        },
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    ## save imgs
    dataset = CenteredInstanceDataset(
        max_stride=16,
        scale=1.0,
        confmap_head_config=confmap_head,
        crop_size=crop_size,
        labels=[
            sio.load_slp(minimal_instance),
            sio.load_slp(minimal_instance),
            sio.load_slp(minimal_instance),
        ],
        apply_aug=base_topdown_data_config.use_augmentations_train,
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache(
        [
            sio.load_slp(minimal_instance),
            sio.load_slp(minimal_instance),
            sio.load_slp(minimal_instance),
        ]
    )

    gt_sample_keys = [
        "centroid",
        "instance",
        "instance_bbox",
        "instance_image",
        "confidence_maps",
        "frame_idx",
        "video_idx",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)
    assert len(dataset) == 6

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 160, 160)
    assert sample["confidence_maps"].shape == (1, 2, 80, 80)

    ## memory caching

    dataset = CenteredInstanceDataset(
        max_stride=16,
        scale=1.0,
        confmap_head_config=confmap_head,
        crop_size=crop_size,
        labels=[sio.load_slp(minimal_instance)],
        cache_img="memory",
        apply_aug=base_topdown_data_config.use_augmentations_train,
    )
    dataset._fill_cache([sio.load_slp(minimal_instance)])

    gt_sample_keys = [
        "centroid",
        "instance",
        "instance_bbox",
        "instance_image",
        "confidence_maps",
        "frame_idx",
        "video_idx",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 160, 160)
    assert sample["confidence_maps"].shape == (1, 2, 80, 80)

    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = CenteredInstanceDataset(
        max_stride=8,
        scale=1.0,
        ensure_rgb=True,
        ensure_grayscale=False,
        confmap_head_config=confmap_head,
        crop_size=100,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=base_topdown_data_config.use_augmentations_train,
    )

    gt_sample_keys = [
        "centroid",
        "instance",
        "instance_bbox",
        "instance_image",
        "confidence_maps",
        "frame_idx",
        "video_idx",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 3, 104, 104)
    assert sample["confidence_maps"].shape == (1, 2, 52, 52)

    # Test with resizing and padding
    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 2.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = CenteredInstanceDataset(
        max_stride=16,
        scale=2.0,
        confmap_head_config=confmap_head,
        crop_size=100,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=base_topdown_data_config.use_augmentations_train,
        intensity_aug=base_topdown_data_config.augmentation_config.intensity,
        geometric_aug=base_topdown_data_config.augmentation_config.geometric,
    )

    gt_sample_keys = [
        "centroid",
        "instance",
        "instance_bbox",
        "instance_image",
        "confidence_maps",
        "frame_idx",
        "video_idx",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]

    sample = next(iter(dataset))
    assert len(dataset) == 2
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 208, 208)
    assert sample["confidence_maps"].shape == (1, 2, 104, 104)


def test_single_instance_dataset_filters_out_of_frame(minimal_instance):
    """Nodes pushed off-frame by augmentation get an empty confmap."""
    labels = sio.load_slp(minimal_instance)
    for lf in labels:
        lf.instances = lf.instances[:1]

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})

    # Deterministic 4x zoom about the image center pushes the off-center node
    # outside the 384x384 frame; all other augmentations are disabled.
    geometric_aug = {
        "scale_min": 4.0,
        "scale_max": 4.0,
        "scale_p": 1.0,
    }
    dataset = SingleInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=confmap_head,
        labels=[labels],
        apply_aug=True,
        geometric_aug=geometric_aug,
        cache_img="memory",
    )
    dataset._fill_cache([labels])
    sample = next(iter(dataset))

    instances = sample["instances"][0]  # (n_instances, n_nodes, 2)
    cms = sample["confidence_maps"][0]  # (n_nodes, h, w)

    oob = torch.isnan(instances[0]).any(dim=-1)  # single instance
    assert oob.any()  # at least one node was pushed off-frame and masked
    for n in range(oob.shape[0]):
        if oob[n]:
            assert cms[n].sum() == 0  # empty target for off-frame node


def test_centered_instance_dataset_filters_out_of_crop(minimal_instance):
    """Nodes outside the crop get an empty confmap; in-crop nodes are preserved."""
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    def build(crop_size):
        dataset = CenteredInstanceDataset(
            max_stride=2,
            scale=1.0,
            confmap_head_config=confmap_head,
            crop_size=crop_size,
            labels=[sio.load_slp(minimal_instance)],
            apply_aug=False,
            cache_img="memory",
        )
        dataset._fill_cache([sio.load_slp(minimal_instance)])
        return next(iter(dataset))

    # Tiny crop: both nodes (~30px from the centroid) fall outside the crop, so they
    # are masked to NaN and their confidence maps are empty (all-zero).
    small = build(20)
    inst_s = small["instance"][0]  # (n_nodes, 2)
    cms_s = small["confidence_maps"][0]  # (n_nodes, h, w)
    oob = torch.isnan(inst_s).any(dim=-1)
    assert oob.any()
    for n in range(inst_s.shape[0]):
        if oob[n]:
            assert cms_s[n].sum() == 0

    # Large crop: both nodes stay inside, so nothing is masked and every node has a
    # non-empty confidence map.
    large = build(160)
    inst_l = large["instance"][0]
    cms_l = large["confidence_maps"][0]
    assert not torch.isnan(inst_l).any()
    assert (cms_l.sum(dim=(-1, -2)) > 0).all()


def test_centered_multiclass_dataset(minimal_instance, tmp_path):
    """Test the TopDownCenteredInstanceMultiClassDataset."""
    tracked_labels = sio.load_slp(minimal_instance)
    tracks = 0
    for lf in tracked_labels:
        for instance in lf.instances:
            instance.track = sio.Track(f"{tracks}")
            tracks += 1
    tracked_labels.update()

    crop_size = 160
    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        },
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})
    class_vectors_head = DictConfig(
        {"classes": [x.name for x in tracked_labels.tracks]}
    )

    ## save imgs
    dataset = TopDownCenteredInstanceMultiClassDataset(
        max_stride=16,
        scale=1.0,
        confmap_head_config=confmap_head,
        class_vectors_head_config=class_vectors_head,
        crop_size=crop_size,
        labels=[
            tracked_labels,
            tracked_labels,
            tracked_labels,
        ],
        apply_aug=base_topdown_data_config.use_augmentations_train,
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache([tracked_labels, tracked_labels, tracked_labels])

    gt_sample_keys = [
        "centroid",
        "instance",
        "instance_bbox",
        "instance_image",
        "confidence_maps",
        "frame_idx",
        "video_idx",
        "orig_size",
        "num_instances",
        "labels_idx",
        "class_vectors",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)
    assert len(dataset) == 6

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 160, 160)
    assert sample["confidence_maps"].shape == (1, 2, 80, 80)
    assert sample["class_vectors"].shape == (2,)

    ## memory caching

    dataset = TopDownCenteredInstanceMultiClassDataset(
        max_stride=16,
        scale=1.0,
        confmap_head_config=confmap_head,
        class_vectors_head_config=class_vectors_head,
        crop_size=crop_size,
        labels=[tracked_labels],
        cache_img="memory",
        apply_aug=base_topdown_data_config.use_augmentations_train,
    )
    dataset._fill_cache([tracked_labels])

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 160, 160)
    assert sample["confidence_maps"].shape == (1, 2, 80, 80)

    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = TopDownCenteredInstanceMultiClassDataset(
        max_stride=8,
        scale=1.0,
        ensure_rgb=True,
        ensure_grayscale=False,
        confmap_head_config=confmap_head,
        class_vectors_head_config=class_vectors_head,
        crop_size=100,
        labels=[tracked_labels],
        apply_aug=base_topdown_data_config.use_augmentations_train,
    )

    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 3, 104, 104)
    assert sample["confidence_maps"].shape == (1, 2, 52, 52)

    # Test with resizing and padding
    base_topdown_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 2.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = TopDownCenteredInstanceMultiClassDataset(
        max_stride=16,
        scale=2.0,
        confmap_head_config=confmap_head,
        class_vectors_head_config=class_vectors_head,
        crop_size=100,
        labels=[tracked_labels],
        apply_aug=base_topdown_data_config.use_augmentations_train,
        intensity_aug=["uniform_noise", "gaussian_noise"],
    )

    sample = next(iter(dataset))
    assert len(dataset) == 2
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["instance_image"].shape == (1, 1, 208, 208)
    assert sample["confidence_maps"].shape == (1, 2, 104, 104)
    assert sample["class_vectors"].shape == (2,)


def test_centroid_dataset(minimal_instance, tmp_path):
    """Test CentroidDataset class."""
    base_centroid_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    ## save imgs
    dataset = CentroidDataset(
        max_stride=32,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=base_centroid_data_config.use_augmentations_train,
        labels=[sio.load_slp(minimal_instance)],
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache([sio.load_slp(minimal_instance)])

    gt_sample_keys = [
        "image",
        "instances",
        "centroids",
        "video_idx",
        "frame_idx",
        "centroids_confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 3, 384, 384)
    assert sample["centroids_confidence_maps"].shape == (1, 1, 192, 192)

    ## no saving imgs

    dataset = CentroidDataset(
        max_stride=32,
        ensure_rgb=False,
        ensure_grayscale=True,
        scale=1.0,
        confmap_head_config=confmap_head,
        cache_img="memory",
        apply_aug=base_centroid_data_config.use_augmentations_train,
        labels=[sio.load_slp(minimal_instance)],
    )
    dataset._fill_cache([sio.load_slp(minimal_instance)])

    gt_sample_keys = [
        "image",
        "instances",
        "centroids",
        "video_idx",
        "frame_idx",
        "centroids_confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]
    sample = next(iter(dataset))
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["centroids_confidence_maps"].shape == (1, 1, 192, 192)

    base_centroid_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = CentroidDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=base_centroid_data_config.use_augmentations_train,
        labels=[sio.load_slp(minimal_instance)],
        intensity_aug=base_centroid_data_config.augmentation_config.intensity,
        geometric_aug=base_centroid_data_config.augmentation_config.geometric,
    )

    gt_sample_keys = [
        "image",
        "instances",
        "centroids",
        "video_idx",
        "frame_idx",
        "centroids_confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]

    sample = next(iter(dataset))
    assert len(dataset) == 1
    assert len(sample.keys()) == len(gt_sample_keys)

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["centroids_confidence_maps"].shape == (1, 1, 192, 192)


@pytest.mark.parametrize("parallel_caching", [False, True])
def test_cache_progress_with_non_utf8_stdout(
    minimal_instance, monkeypatch, parallel_caching
):
    """Caching must not crash when stdout cannot encode Unicode.

    Output redirected to a file on Windows defaults to cp1252, which has no
    glyphs for the Braille frames of Rich's default spinner.
    """
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    # One labeled frame: let the parallel path run anyway.
    monkeypatch.setattr(custom_datasets, "MIN_SAMPLES_FOR_PARALLEL_CACHING", 1)
    buffer = io.BytesIO()
    monkeypatch.setattr(
        sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252", write_through=True)
    )

    dataset = CentroidDataset(
        labels=[sio.load_slp(minimal_instance)],
        confmap_head_config=DictConfig(
            {"sigma": 1.5, "output_stride": 2, "anchor_part": None}
        ),
        max_stride=32,
        cache_img="memory",
        parallel_caching=parallel_caching,
    )

    assert len(dataset.cache) == 1
    assert "Caching images to memory" in buffer.getvalue().decode("cp1252")


def test_centroid_dataset_user_centroids(minimal_instance):
    """CentroidDataset targets first-class user centroids, else falls back.

    When a frame carries ``sio.UserCentroid`` annotations, the centroid target
    (and its confidence map) must be built at those *annotated* locations, not
    at the instance-keypoint-derived centroid. Frames without user centroids
    must still fall back to the anchor/mean-of-visible-nodes path.
    """
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    # --- Frame WITH user centroids: annotated points far from the pose means.
    # minimal_instance has 2 instances with keypoint means ~ (122, 180) and
    # (242, 195); pick centroids clearly distinct from those.
    user_xy = [[50.0, 60.0], [300.0, 320.0]]
    labels = sio.load_slp(minimal_instance)
    labels[0].centroids = [
        sio.UserCentroid(x=user_xy[0][0], y=user_xy[0][1]),
        sio.UserCentroid(x=user_xy[1][0], y=user_xy[1][1]),
    ]

    dataset = CentroidDataset(
        max_stride=32,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=False,
        labels=[labels],
    )
    sample = next(iter(dataset))

    # No extra keys leak into the sample (parity with test_centroid_dataset).
    assert set(sample.keys()) == {
        "image",
        "instances",
        "centroids",
        "video_idx",
        "frame_idx",
        "centroids_confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    }

    eff_scale = float(sample["eff_scale"])
    expected = torch.tensor(user_xy, dtype=torch.float32) * eff_scale

    # num_instances tracks the user-centroid count.
    assert sample["num_instances"] == 2
    # Target sits at the ANNOTATED centroids, not the instance-keypoint means.
    produced = sample["centroids"][0, :2]
    assert torch.allclose(produced, expected, atol=1e-4)
    # Sanity: annotated centroids are far from the instance-derived fallback.
    fallback = generate_centroids(sample["instances"], anchor_ind=None)[0, :2]
    assert not torch.allclose(produced, fallback, atol=5.0)

    # The confidence map peaks at each annotated centroid (in stride coords).
    output_stride = confmap_head["output_stride"]
    cmap = sample["centroids_confidence_maps"][0, 0]
    for cx, cy in expected.tolist():
        r = int(round(cy / output_stride))
        c = int(round(cx / output_stride))
        assert cmap[r, c] > 0.9

    # --- Frame WITHOUT user centroids: fall back to the anchor/mean path.
    labels_fallback = sio.load_slp(minimal_instance)
    assert labels_fallback[0].centroids == []
    dataset_fb = CentroidDataset(
        max_stride=32,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=False,
        labels=[labels_fallback],
    )
    sample_fb = next(iter(dataset_fb))
    fb_expected = generate_centroids(sample_fb["instances"], anchor_ind=None)
    assert torch.allclose(
        sample_fb["centroids"], fb_expected, atol=1e-4, equal_nan=True
    )
    # The fallback target differs from the annotated-centroid target.
    assert not torch.allclose(sample_fb["centroids"][0, :2], expected, atol=5.0)


def test_centroid_dataset_centroid_only_frame(minimal_instance):
    """CentroidDataset keeps frames with user centroids but NO pose instances.

    Pure-centroid seeding: a frame annotated only with ``sio.UserCentroid``
    (no pose instance) is dropped by the instance-required filter for every
    other model, but the centroid model keeps it and targets the annotated
    centroids. The placeholder ``instances`` tensor stays node-consistent so a
    batch that mixes these with normal frames still collates.
    """
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    user_xy = [[70.0, 90.0], [260.0, 300.0]]
    labels = sio.load_slp(minimal_instance)
    # Strip every pose instance, then annotate one frame with user centroids
    # only -> the other frames (no instances, no centroids) are dropped.
    for lf in labels:
        lf.instances = []
    labels[0].centroids = [
        sio.UserCentroid(x=user_xy[0][0], y=user_xy[0][1]),
        sio.UserCentroid(x=user_xy[1][0], y=user_xy[1][1]),
    ]

    dataset = CentroidDataset(
        max_stride=32,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=False,
        labels=[labels],
    )

    # The centroid-only frame is kept (every other dataset would drop it).
    assert len(dataset.lf_idx_list) == 1
    sample = next(iter(dataset))

    # Same schema as a normal centroid sample.
    assert set(sample.keys()) == {
        "image",
        "instances",
        "centroids",
        "video_idx",
        "frame_idx",
        "centroids_confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    }

    eff_scale = float(sample["eff_scale"])
    expected = torch.tensor(user_xy, dtype=torch.float32) * eff_scale
    assert sample["num_instances"] == 2
    produced = sample["centroids"][0, :2]
    assert torch.allclose(produced, expected, atol=1e-4)

    # Placeholder instances: all-NaN, shaped to the pose skeleton's node count
    # so batches collate uniformly with instance-bearing frames.
    n_nodes = len(labels.skeletons[0].nodes)
    assert tuple(sample["instances"].shape[1:]) == (dataset.max_instances, n_nodes, 2)
    assert torch.isnan(sample["instances"]).all()

    # Confmap peaks at each annotated centroid (stride coords).
    output_stride = confmap_head["output_stride"]
    cmap = sample["centroids_confidence_maps"][0, 0]
    for cx, cy in expected.tolist():
        r = int(round(cy / output_stride))
        c = int(round(cx / output_stride))
        assert cmap[r, c] > 0.9


def test_resolve_centroid_source(minimal_instance):
    """The centroid source resolves to ONE dataset-wide mode; unset -> inferred."""
    labels_plain = sio.load_slp(minimal_instance)  # no user centroids
    labels_user = sio.load_slp(minimal_instance)
    labels_user[0].centroids = [sio.UserCentroid(x=10.0, y=20.0)]

    # Explicit config wins regardless of what the labels contain.
    assert resolve_centroid_source("user", [labels_plain]) is True
    assert resolve_centroid_source("computed", [labels_user]) is False
    assert resolve_centroid_source("anchor", [labels_user]) is False  # alias
    assert resolve_centroid_source(" User ", [labels_plain]) is True  # normalized

    # Unset -> inferred from the (train) labels.
    assert resolve_centroid_source(None, [labels_user]) is True
    assert resolve_centroid_source(None, [labels_plain]) is False

    # A non-empty unrecognized value is a hard error, not a silent fallback.
    with pytest.raises(ValueError):
        resolve_centroid_source("centroid", [labels_plain])

    # Detection helper agrees.
    assert labels_have_user_centroids([labels_user]) is True
    assert labels_have_user_centroids([labels_plain]) is False


def test_centroid_dataset_source_overrides_per_frame(minimal_instance):
    """The dataset-wide source wins over any per-frame user centroid.

    A frame carrying ``UserCentroid`` annotations must still produce the
    COMPUTED target in computed mode (no per-frame preference) and the user
    target in user mode.
    """
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})
    user_xy = [[50.0, 60.0], [300.0, 320.0]]

    def _labels_with_user_centroids():
        lbls = sio.load_slp(minimal_instance)
        lbls[0].centroids = [
            sio.UserCentroid(x=user_xy[0][0], y=user_xy[0][1]),
            sio.UserCentroid(x=user_xy[1][0], y=user_xy[1][1]),
        ]
        return lbls

    common = dict(
        max_stride=32,
        ensure_rgb=True,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=False,
    )

    # Computed mode ignores the user centroids -> target is the keypoint-derived
    # centroid, NOT the annotated one.
    ds_computed = CentroidDataset(
        labels=[_labels_with_user_centroids()], use_user_centroids=False, **common
    )
    assert ds_computed.use_user_centroids is False
    s = next(iter(ds_computed))
    fb = generate_centroids(s["instances"], anchor_ind=None)
    assert torch.allclose(s["centroids"], fb, atol=1e-4, equal_nan=True)
    user_target = torch.tensor(user_xy, dtype=torch.float32) * float(s["eff_scale"])
    assert not torch.allclose(s["centroids"][0, :2], user_target, atol=5.0)

    # User mode -> target sits at the annotated centroids.
    ds_user = CentroidDataset(
        labels=[_labels_with_user_centroids()], use_user_centroids=True, **common
    )
    assert ds_user.use_user_centroids is True
    s2 = next(iter(ds_user))
    user_target2 = torch.tensor(user_xy, dtype=torch.float32) * float(s2["eff_scale"])
    assert torch.allclose(s2["centroids"][0, :2], user_target2, atol=1e-4)


def test_centroid_dataset_no_mix_frame_dropping(minimal_instance):
    """No mix-and-match: frames that can't supply the chosen target are dropped.

    Two single-frame Labels (each an embedded-image copy of the fixture) let us
    control which frames carry user centroids vs. only pose instances.
    """
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    def _pose_only():
        return sio.load_slp(minimal_instance)  # 2 pose instances, no centroids

    def _with_centroids():
        lbls = sio.load_slp(minimal_instance)  # pose instances + a user centroid
        lbls[0].centroids = [sio.UserCentroid(x=50.0, y=60.0)]
        return lbls

    def _centroid_only():
        lbls = sio.load_slp(minimal_instance)  # user centroid, no pose instance
        for lf in lbls:
            lf.instances = []
        lbls[0].centroids = [sio.UserCentroid(x=50.0, y=60.0)]
        return lbls

    common = dict(
        max_stride=32,
        ensure_rgb=True,
        scale=1.0,
        confmap_head_config=confmap_head,
        apply_aug=False,
    )

    # User mode: the pose-only frame (no user centroid) is dropped.
    ds_user = CentroidDataset(
        labels=[_with_centroids(), _pose_only()], use_user_centroids=True, **common
    )
    assert len(ds_user.lf_idx_list) == 1
    assert all(e.get("user_centroids") for e in ds_user.lf_idx_list)

    # Computed mode: the centroid-only frame (no pose) is dropped, and the
    # surviving frame's user centroid is ignored in favor of a computed target.
    ds_computed = CentroidDataset(
        labels=[_with_centroids(), _centroid_only()], use_user_centroids=False, **common
    )
    assert len(ds_computed.lf_idx_list) == 1
    assert all(e.get("has_pose_instances") for e in ds_computed.lf_idx_list)
    s = next(iter(ds_computed))
    assert not torch.isnan(s["centroids"][0, :2]).all()


def test_single_instance_dataset(minimal_instance, tmp_path):
    """Test the SingleInstanceDataset."""
    labels = sio.load_slp(minimal_instance)

    # Making our minimal 2-instance example into a single instance example.
    for lf in labels:
        lf.instances = lf.instances[:1]

    base_singleinstance_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 2.0,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})

    ## saving imgs
    dataset = SingleInstanceDataset(
        max_stride=8,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=2.0,
        confmap_head_config=confmap_head,
        labels=[labels, labels, labels],
        apply_aug=base_singleinstance_data_config.use_augmentations_train,
        cache_img="disk",
        cache_img_path=f"{tmp_path}/cache_imgs",
    )
    dataset._fill_cache([labels, labels, labels])
    sample = next(iter(dataset))
    assert len(dataset) == 3

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "num_instances",
        "confidence_maps",
        "orig_size",
        "labels_idx",
        "eff_scale",
    ]

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 3, 768, 768)
    assert sample["confidence_maps"].shape == (1, 2, 384, 384)

    ## no saving imgs

    dataset = SingleInstanceDataset(
        max_stride=8,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=2.0,
        confmap_head_config=confmap_head,
        labels=[labels],
        cache_img="memory",
        apply_aug=base_singleinstance_data_config.use_augmentations_train,
    )
    dataset._fill_cache([labels])

    sample = next(iter(dataset))
    assert len(dataset) == 1

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "num_instances",
        "confidence_maps",
        "orig_size",
        "labels_idx",
        "eff_scale",
    ]

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 3, 768, 768)
    assert sample["confidence_maps"].shape == (1, 2, 384, 384)

    base_singleinstance_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 1.0,
                "ensure_rgb": False,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": True,
            "augmentation_config": {
                "intensity": {
                    "uniform_noise_min": 0.0,
                    "uniform_noise_max": 0.04,
                    "uniform_noise_p": 0.5,
                    "gaussian_noise_mean": 0.02,
                    "gaussian_noise_std": 0.004,
                    "gaussian_noise_p": 0.5,
                    "contrast_min": 0.5,
                    "contrast_max": 2.0,
                    "contrast_p": 0.5,
                    "brightness_min": 1.0,
                    "brightness_max": 1.0,
                    "brightness_p": 0.5,
                },
                "geometric": {
                    "rotation_min": -15.0,
                    "rotation_max": 15.0,
                    "scale_min": 0.05,
                    "scale_max": 0.05,
                    "translate_width": 0.02,
                    "translate_height": 0.02,
                    "affine_p": 0.5,
                    "erase_scale_min": 0.0001,
                    "erase_scale_max": 0.01,
                    "erase_ratio_min": 1,
                    "erase_ratio_max": 1,
                    "erase_p": 0.5,
                    "mixup_lambda_min": 0.01,
                    "mixup_lambda_max": 0.05,
                },
            },
        }
    )

    dataset = SingleInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=confmap_head,
        labels=[labels],
        apply_aug=base_singleinstance_data_config.use_augmentations_train,
        intensity_aug="uniform_noise",
        geometric_aug="rotation",
    )

    sample = next(iter(dataset))

    gt_sample_keys = [
        "image",
        "instances",
        "video_idx",
        "frame_idx",
        "confidence_maps",
        "orig_size",
        "num_instances",
        "labels_idx",
        "eff_scale",
    ]

    for gt_key, key in zip(sorted(gt_sample_keys), sorted(sample.keys())):
        assert gt_key == key
    assert sample["image"].shape == (1, 1, 384, 384)
    assert sample["confidence_maps"].shape == (1, 2, 192, 192)
    assert sample["instances"].shape == (1, 1, 2, 2)


def test_infinite_dataloader(minimal_instance, tmp_path):
    labels = sio.load_slp(minimal_instance)

    # Making our minimal 2-instance example into a single instance example.
    for lf in labels:
        lf.instances = lf.instances[:1]

    base_singleinstance_data_config = OmegaConf.create(
        {
            "user_instances_only": True,
            "preprocessing": {
                "max_height": None,
                "max_width": None,
                "scale": 2.0,
                "ensure_rgb": True,
                "ensure_grayscale": False,
            },
            "use_augmentations_train": False,
        }
    )

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    dataset = SingleInstanceDataset(
        max_stride=8,
        ensure_rgb=True,
        ensure_grayscale=False,
        scale=2.0,
        confmap_head_config=confmap_head,
        labels=[labels],
        apply_aug=base_singleinstance_data_config.use_augmentations_train,
        cache_img=None,
    )

    assert len(list(iter(dataset))) == 1

    dl = InfiniteDataLoader(dataset=dataset, batch_size=1, num_workers=0)
    loader = iter(dl)

    for _ in range(10):
        _ = next(loader)

    assert get_steps_per_epoch(dataset=dataset, batch_size=1) == 1
    assert len(dl) == 1

    dl = InfiniteDataLoader(dataset=dataset, batch_size=1, len_dataloader=15)
    assert len(dl) == 15


class _IndexDataset(torch.utils.data.Dataset):
    """Returns its index (module level so spawn-start workers can pickle it)."""

    def __len__(self):
        return 16

    def __getitem__(self, index):
        return index


@pytest.mark.parametrize("num_workers", [0, 2])
def test_infinite_dataloader_new_order_every_epoch(num_workers):
    """Each epoch gets its own DistributedSampler order, even with prefetching."""
    dataset = _IndexDataset()
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
    reference = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
    # Resumed at epoch 2: Lightning sets the epoch before the first iteration.
    sampler.set_epoch(2)
    dl = InfiniteDataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=4,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        len_dataloader=4,
    )
    for epoch in range(2, 6):
        sampler.set_epoch(epoch)  # as Lightning does at each epoch start
        it = iter(dl)
        order = torch.cat([next(it) for _ in range(len(dl))]).tolist()
        reference.set_epoch(epoch)
        assert order == list(reference), f"epoch {epoch}"


class _EpochBatchSampler:
    """Batch sampler with its own ``set_epoch``: batches of 4, permuted by epoch."""

    def __init__(self):
        self.epoch = 0
        self.epochs_seen = []

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.epochs_seen.append(epoch)

    def __len__(self):
        return 4

    def __iter__(self):
        order = torch.randperm(16, generator=torch.Generator().manual_seed(self.epoch))
        return iter(order.view(4, 4).tolist())


def test_infinite_dataloader_advances_epoch_each_pass():
    """Pass k uses the starting epoch + k without set_epoch from outside."""
    dataset = _IndexDataset()
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
    sampler.set_epoch(3)
    dl = InfiniteDataLoader(dataset=dataset, sampler=sampler, batch_size=4)
    assert dl.iterator is None
    assert isinstance(dl.batch_sampler.sampler, torch.utils.data.BatchSampler)
    assert dl.batch_sampler.sampler.sampler is sampler
    assert len(dl) == 4

    it = iter(dl)
    assert iter(dl) is it is dl.iterator
    reference = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
    for epoch in (3, 4, 5):
        order = torch.cat([next(it) for _ in range(4)]).tolist()
        reference.set_epoch(epoch)
        assert order == list(reference), f"epoch {epoch}"


def test_infinite_dataloader_with_batch_sampler_and_reset():
    """A ``batch_sampler=`` caller is wrapped too; reset() starts over."""
    batch_sampler = _EpochBatchSampler()
    batch_sampler.set_epoch(7)
    dl = InfiniteDataLoader(
        dataset=_IndexDataset(), batch_sampler=batch_sampler, len_dataloader=2
    )
    assert dl.batch_sampler.sampler is batch_sampler
    assert len(dl) == 2
    it = iter(dl)
    batches = [next(it).tolist() for _ in range(8)]
    assert batch_sampler.epochs_seen == [7, 7, 8]
    expected = [
        torch.randperm(16, generator=torch.Generator().manual_seed(e)).view(4, 4)
        for e in (7, 8)
    ]
    assert batches == torch.cat(expected).tolist()

    dl.reset()
    assert dl.iterator is None
    fresh = iter(dl)
    assert fresh is not it
    # The new iterator starts from the sampler's current epoch (8).
    assert next(fresh).tolist() == expected[1][0].tolist()


def test_infinite_dataloader_cleanup():
    """Deleting or resetting the loader shuts its iterator's workers down.

    A stub stands in for the multi-worker iterator: real worker processes cost
    seconds to spawn on Windows/macOS.
    """
    import gc

    class _StubIterator:
        def __init__(self):
            self.shutdowns = 0

        def _shutdown_workers(self):
            self.shutdowns += 1

    unraisable = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        dl = InfiniteDataLoader(dataset=_IndexDataset(), batch_size=4)
        stub = dl.iterator = _StubIterator()
        dl.reset()
        assert stub.shutdowns == 1 and dl.iterator is None

        stub = dl.iterator = _StubIterator()
        del dl
        gc.collect()
        assert stub.shutdowns == 1

        # Never iterated, and construction failures.
        dl = InfiniteDataLoader(dataset=_IndexDataset(), batch_size=4)
        del dl
        with pytest.raises(ValueError):
            InfiniteDataLoader(dataset=_IndexDataset(), batch_size=None)
        with pytest.raises(TypeError):
            InfiniteDataLoader(dataset=_IndexDataset(), not_an_argument=1)
        gc.collect()
    finally:
        sys.unraisablehook = old_hook
    assert unraisable == []


def test_uint8_pipeline_bottomup(minimal_instance):
    """Test that BottomUpDataset returns uint8 images for GPU normalization."""
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    pafs_head = DictConfig({"sigma": 4, "output_stride": 4})

    dataset = BottomUpDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=False,
    )

    sample = next(iter(dataset))
    # Image should be uint8 for GPU normalization (4x bandwidth savings)
    assert (
        sample["image"].dtype == torch.uint8
    ), f"Expected uint8 image for GPU normalization, got {sample["image"].dtype}"


def test_uint8_pipeline_singleinstance(minimal_instance):
    """Test that SingleInstanceDataset returns uint8 images for GPU normalization."""
    labels = sio.load_slp(minimal_instance)
    for lf in labels:
        lf.instances = lf.instances[:1]

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    dataset = SingleInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=confmap_head,
        labels=[labels],
        apply_aug=False,
    )

    sample = next(iter(dataset))
    assert (
        sample["image"].dtype == torch.uint8
    ), f"Expected uint8 image for GPU normalization, got {sample["image"].dtype}"


def test_uint8_pipeline_centroid(minimal_instance):
    """Test that CentroidDataset returns uint8 images for GPU normalization."""
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    dataset = CentroidDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=confmap_head,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=False,
    )

    sample = next(iter(dataset))
    assert (
        sample["image"].dtype == torch.uint8
    ), f"Expected uint8 image for GPU normalization, got {sample["image"].dtype}"


def test_uint8_pipeline_centered_instance(minimal_instance):
    """Test that CenteredInstanceDataset returns uint8 images for GPU normalization."""
    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2, "anchor_part": None})

    dataset = CenteredInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=confmap_head,
        crop_size=100,
        labels=[sio.load_slp(minimal_instance)],
        apply_aug=False,
    )

    sample = next(iter(dataset))
    assert (
        sample["instance_image"].dtype == torch.uint8
    ), f"Expected uint8 image for GPU normalization, got {sample["instance_image"].dtype}"


def test_flip_augmentation_resolves_symmetries(minimal_instance):
    """BottomUpDataset resolves symmetric_inds and applies flip end-to-end."""
    labels = sio.load_slp(minimal_instance)
    # Add a symmetry between the two nodes of the minimal skeleton.
    skel = labels.skeletons[0]
    node_names = [n.name for n in skel.nodes]
    skel.add_symmetry(node_names[0], node_names[1])

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    pafs_head = DictConfig({"sigma": 4, "output_stride": 4})

    dataset = BottomUpDataset(
        max_stride=32,
        scale=1.0,
        confmap_head_config=confmap_head,
        pafs_head_config=pafs_head,
        labels=[labels],
        geometric_aug=DictConfig({"flip_p": 1.0, "affine_p": 0.0}),
        apply_aug=True,
    )

    # Symmetric pair resolved from the raw skeleton.
    assert sorted(tuple(sorted(p)) for p in dataset.symmetric_inds) == [(0, 1)]

    # Sample is produced without error and image is the expected shape.
    sample = next(iter(dataset))
    assert sample["image"].shape == (1, 1, 384, 384)


def test_flip_augmentation_warns_without_symmetries(minimal_instance):
    """A warning is emitted when flip is enabled but skeleton has no symmetries."""
    from loguru import logger

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    pafs_head = DictConfig({"sigma": 4, "output_stride": 4})

    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        dataset = BottomUpDataset(
            max_stride=32,
            scale=1.0,
            confmap_head_config=confmap_head,
            pafs_head_config=pafs_head,
            labels=[sio.load_slp(minimal_instance)],
            geometric_aug=DictConfig({"flip_p": 1.0, "affine_p": 0.0}),
            apply_aug=True,
        )
    finally:
        logger.remove(sink_id)

    assert dataset.symmetric_inds == []
    assert any("no symmetries" in m for m in messages)


def test_empty_dataset_raises_clear_error(minimal_instance):
    """Building a dataset with no usable samples raises a clear ValueError.

    Regression: a labels file with no user-labeled instances (e.g. only
    predictions, suggestions, or standalone centroid annotations) produced an
    empty ``lf_idx_list``. Training then crashed with a cryptic
    ``IndexError: list index out of range`` the first time ``train_dataset[0]``
    was accessed (the trainer's "Input image shape" log line). Construction now
    fails fast with an actionable message instead.
    """
    labels = sio.load_slp(minimal_instance)
    # Drop every user instance so no frame yields a training sample.
    for lf in labels:
        lf.instances = []

    confmap_head = DictConfig({"sigma": 1.5, "output_stride": 2})
    pafs_head = DictConfig({"sigma": 4, "output_stride": 4})

    with pytest.raises(ValueError, match="no training samples"):
        BottomUpDataset(
            max_stride=32,
            scale=1.0,
            confmap_head_config=confmap_head,
            pafs_head_config=pafs_head,
            labels=[labels],
            apply_aug=False,
        )


@pytest.mark.parametrize("num_workers, expected", [(0, None), (4, 2)])
def test_dataloader_prefetch_factor_is_small_constant(
    monkeypatch, num_workers, expected
):
    """Workers prefetch 2 batches each, not ``batch_size`` batches.

    ``prefetch_factor=batch_size`` queued ``num_workers x batch_size`` batches
    (e.g. 16 x 128 = 2048 batches of crops + confmaps) in host memory.
    """
    captured = {}

    class _Recorder:
        def __init__(self, dataset, **kwargs):
            captured[dataset] = kwargs

    monkeypatch.setattr(custom_datasets, "InfiniteDataLoader", _Recorder)
    config = OmegaConf.create(
        {
            "data_config": {"preprocessing": {}},
            "trainer_config": {
                "seed": 0,
                "train_data_loader": {
                    "batch_size": 128,
                    "shuffle": True,
                    "num_workers": num_workers,
                },
                "val_data_loader": {
                    "batch_size": 64,
                    "shuffle": False,
                    "num_workers": num_workers,
                },
            },
        }
    )
    custom_datasets.get_train_val_dataloaders(
        "train", "val", config, train_steps_per_epoch=1, val_steps_per_epoch=1
    )
    assert captured["train"]["prefetch_factor"] == expected
    assert captured["val"]["prefetch_factor"] == expected


def test_frame_weight_key_none_ignores_dataset_frame_weights():
    """``frame_weight_key=None`` must ignore a dataset's ``.frame_weights``.

    Regression test: ``get_train_val_dataloaders`` previously read
    ``train_dataset.frame_weights`` unconditionally whenever present, even when
    ``balanced_sampler.frame_weight_key`` was ``None`` (silently applying those
    weights and logging ``frame metadata 'None'``).
    """
    import numpy as np
    from loguru import logger

    class _WeightedDataset(custom_datasets.BBoxDataset):
        num_files = 1
        labels_idx = np.array([0, 0, 0], dtype=np.int64)
        frame_weights = np.array([20.0, 1.0, 0.05], dtype=np.float64)

        def __init__(self):
            pass

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            return {"idx": idx}

    ds = _WeightedDataset()

    def _run(frame_weight_key):
        cfg = OmegaConf.create(
            {
                "trainer_config": {
                    "seed": 0,
                    "train_data_loader": {"batch_size": 4, "num_workers": 0},
                    "val_data_loader": {"batch_size": 2, "num_workers": 0},
                    "balanced_sampler": {
                        "per_sample": True,
                        "weights": [1.0],
                        "frame_weight_key": frame_weight_key,
                    },
                }
            }
        )
        messages = []
        hid = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
        try:
            train_loader, _ = custom_datasets.get_train_val_dataloaders(
                ds, ds, cfg, train_steps_per_epoch=300
            )
        finally:
            logger.remove(hid)
        draws = np.concatenate(list(train_loader.batch_sampler))
        freqs = [float(np.mean(draws == i)) for i in range(3)]
        return freqs, messages

    freqs_off, logs_off = _run(None)
    assert all(
        0.25 < f < 0.42 for f in freqs_off
    ), f"OFF should be ~uniform: {freqs_off}"
    assert not any("Per-frame sampling weights" in m for m in logs_off), logs_off

    freqs_on, logs_on = _run("w")
    assert (
        freqs_on[0] > 0.85 and freqs_on[2] < 0.02
    ), f"ON should favor frame 0: {freqs_on}"
    assert any(
        "Per-frame sampling weights from frame metadata 'w'" in m for m in logs_on
    ), logs_on


# --- Open video readers while streaming and caching (many-video projects) ---------


def _single_instance(labels, **kwargs) -> SingleInstanceDataset:
    """A plain `SingleInstanceDataset` over ``labels`` (a list of `sio.Labels`)."""
    return SingleInstanceDataset(
        max_stride=8,
        scale=1.0,
        confmap_head_config=DictConfig({"sigma": 1.5, "output_stride": 2}),
        labels=labels,
        apply_aug=False,
        **kwargs,
    )


def _expected_cache(samples, video_path) -> dict:
    """``{(labels_idx, lf_idx): frame}`` the image cache holds, in sample order.

    Every video of the project is a copy of ``video_path``, so a frame is read from
    it directly.
    """
    import numpy as np

    video = sio.load_video(str(video_path))
    expected = {}
    for sample in samples:
        img = video[sample["frame_idx"]]
        expected[(sample["labels_idx"], sample["lf_idx"])] = (
            np.squeeze(img) if img.shape[-1] == 1 else img
        )
    video.close()
    return expected


def test_streaming_keeps_few_videos_open(video_readers, many_videos_slp):
    """Streaming keeps at most `video_limit.max_open` videos open, same samples."""
    import pickle
    import random

    from loguru import logger

    ref = _single_instance(
        [sio.load_slp(str(many_videos_slp))], use_negative_frames=True
    )
    expected = [ref[i]["image"] for i in range(len(ref))]
    ref.video_limit.close()
    assert video_readers.open == 0

    dataset = _single_instance(
        [sio.load_slp(str(many_videos_slp))], use_negative_frames=True
    )
    assert any(s["is_negative"] for s in dataset.lf_idx_list)
    dataset.video_limit.max_open = 3
    order = list(range(len(dataset)))
    random.Random(0).shuffle(order)
    video_readers.opened = video_readers.peak = 0
    messages = []
    sink_id = logger.add(
        lambda m: messages.append(m.record["message"]), level="WARNING"
    )
    try:
        for i in order + order:
            assert torch.equal(dataset[i]["image"], expected[i])
            assert video_readers.open <= 3
    finally:
        logger.remove(sink_id)
    assert video_readers.peak <= 3
    assert video_readers.opened > len(dataset.labels_list[0].videos)  # Reopened.
    warnings = [m for m in messages if "keeps open at once" in m]
    assert len(warnings) == 1 and "torch_dataset_cache_img_memory" in warnings[0]

    # DataLoader workers on spawn platforms get a pickled dataset.
    clone = pickle.loads(pickle.dumps(dataset))
    assert (clone.video_limit.max_open, len(clone.video_limit)) == (3, 0)
    assert torch.equal(clone[order[0]]["image"], expected[order[0]])
    clone.video_limit.close()
    dataset.video_limit.close()
    assert video_readers.open == 0


@pytest.mark.parametrize("max_open", [None, 3, 40])
def test_max_open_videos_config(config, video_readers, many_videos_slp, max_open):
    """`data_config.max_open_videos` sets how many videos each dataset keeps open."""
    cfg = config.copy()
    heads = cfg.model_config.head_configs
    heads.single_instance = {
        "confmaps": {"part_names": None, "sigma": 1.5, "output_stride": 2}
    }
    heads.centered_instance = None
    if max_open is not None:  # Older configs do not have the key.
        cfg.data_config.max_open_videos = max_open
    train, val = custom_datasets.get_train_val_datasets(
        [sio.load_slp(str(many_videos_slp))],
        [sio.load_slp(str(many_videos_slp))],
        cfg,
    )
    expected = custom_datasets.MAX_OPEN_VIDEOS if max_open is None else max_open
    for dataset in (train, val):
        assert dataset.video_limit.max_open == expected
        n_videos = len(dataset.labels_list[0].videos)
        before = video_readers.open
        for i in range(len(dataset)):
            dataset[i]
        assert video_readers.open - before <= min(expected, n_videos)
        assert (dataset.video_limit.n_closed > 0) == (expected < n_videos)
        dataset.video_limit.close()


def test_max_open_videos_config_warp(config, minimal_instance):
    """The warp pipeline has its own default, and the same setting."""
    cfg = config.copy()
    cfg.data_config.preprocessing.crop_mode = "bbox"
    cfg.data_config.preprocessing.crop_pipeline = "warp"
    cfg.model_config.head_configs.centered_instance.confmaps.anchor_part = None
    for max_open, expected in [(None, 64), (3, 3)]:
        cfg.data_config.max_open_videos = max_open
        datasets = custom_datasets.get_train_val_datasets(
            [sio.load_slp(str(minimal_instance))],
            [sio.load_slp(str(minimal_instance))],
            cfg,
        )
        assert [d._max_open_videos for d in datasets] == [expected, expected]


def test_max_open_videos_is_validated_and_saved_only_when_set(config):
    """Below 1 is an error; releases without the key read a config not using it."""
    from sleap_nn.config.data_config import DataConfig
    from sleap_nn.config.training_job_config import (
        config_without_unused_keys,
        verify_training_cfg,
    )

    assert DataConfig().max_open_videos is None
    cfg = verify_training_cfg(config)
    assert cfg.data_config.max_open_videos is None
    assert "max_open_videos" not in config_without_unused_keys(cfg).data_config

    cfg = config.copy()
    cfg.data_config.max_open_videos = 100
    cfg = verify_training_cfg(cfg)
    assert config_without_unused_keys(cfg).data_config.max_open_videos == 100

    with pytest.raises(ValueError):
        DataConfig(max_open_videos=0)
    cfg = config.copy()
    cfg.data_config.max_open_videos = 0
    with pytest.raises(ValueError):
        verify_training_cfg(cfg)


def test_streaming_under_the_cap_closes_nothing(video_readers, many_videos_slp):
    """With no more videos than the cap, every video is opened once and kept open."""
    labels = sio.load_slp(str(many_videos_slp))
    dataset = _single_instance([labels], use_negative_frames=True)
    assert dataset.video_limit.max_open == custom_datasets.MAX_OPEN_VIDEOS
    assert len(labels.videos) < custom_datasets.MAX_OPEN_VIDEOS
    video_readers.opened = 0
    for _ in range(2):
        for i in range(len(dataset)):
            dataset[i]
    assert video_readers.opened == video_readers.open == len(labels.videos)
    assert dataset.video_limit.n_closed == 0
    dataset.video_limit.close()
    assert video_readers.open == 0


def test_streaming_lazily_loaded_videos_keeps_few_open(video_readers, many_videos_slp):
    """Videos loaded as training loads them (no backend yet) count against the cap."""
    import random

    from sleap_nn.training.model_trainer import ModelTrainer

    ref = _single_instance([sio.load_slp(str(many_videos_slp))])
    expected = [ref[i]["image"] for i in range(len(ref))]
    ref.video_limit.close()

    labels = ModelTrainer._load_lazy(str(many_videos_slp))
    assert all(video.backend is None for video in labels.videos)
    dataset = _single_instance([labels])
    dataset.video_limit.max_open = 3
    order = list(range(len(dataset)))
    random.Random(0).shuffle(order)
    video_readers.peak = video_readers.open
    for i in order:
        assert torch.equal(dataset[i]["image"], expected[i])
        assert video_readers.open <= 3
    assert video_readers.peak <= 3
    dataset.video_limit.close()
    assert video_readers.open == 0


def test_streaming_embedded_videos_through_the_limit(minimal_instance):
    """Frames embedded in a `.pkg.slp` (HDF5) read the same when closed in between."""
    dataset = _single_instance(
        [sio.load_slp(str(minimal_instance)), sio.load_slp(str(minimal_instance))]
    )
    dataset.video_limit.max_open = 1
    first, second = (labels.videos[0] for labels in dataset.labels_list)
    expected = dataset[0]["image"]
    for i in [1, 0, 1]:
        assert torch.equal(dataset[i]["image"], expected)
    assert first.backend._open_reader is None
    assert second.backend._open_reader is not None
    assert dataset.video_limit.n_closed == 3
    dataset.video_limit.close()
    assert second.backend._open_reader is None


@pytest.mark.parametrize("cache_img", ["memory", "disk"])
def test_sequential_cache_fill_reads_one_video_at_a_time(
    video_readers, many_videos_slp, small_robot_minimal_video, tmp_path, cache_img
):
    """Each video is opened once and closed after its last sample; same cache."""
    import io

    from PIL import Image

    labels = sio.load_slp(str(many_videos_slp))
    video_readers.opened = video_readers.peak = 0
    dataset = _single_instance(
        [labels],
        use_negative_frames=True,
        cache_img=cache_img,
        cache_img_path=str(tmp_path / "imgs"),
        parallel_caching=False,
    )
    assert video_readers.opened == len(labels.videos)
    assert (video_readers.peak, video_readers.open) == (1, 0)

    expected = _expected_cache(dataset.lf_idx_list, small_robot_minimal_video)
    if cache_img == "memory":
        assert list(dataset.cache) == list(expected)  # In the order of the samples.
        for key, img in expected.items():
            assert (dataset.cache[key] == img).all()
    else:
        names = {f"sample_{li}_{lf}.jpg": (li, lf) for li, lf in expected}
        assert sorted(p.name for p in (tmp_path / "imgs").iterdir()) == sorted(names)
        for name, key in names.items():
            jpeg = io.BytesIO()
            Image.fromarray(expected[key]).save(jpeg, format="JPEG")
            assert (tmp_path / "imgs" / name).read_bytes() == jpeg.getvalue()


def test_parallel_cache_fill_keeps_few_copies_open(
    video_readers, many_videos_slp, small_robot_minimal_video
):
    """Each thread keeps 2 copies open at most; each video is read by one thread."""
    labels = sio.load_slp(str(many_videos_slp))
    samples = _single_instance([labels], use_negative_frames=True).lf_idx_list
    assert len(samples) >= custom_datasets.MIN_SAMPLES_FOR_PARALLEL_CACHING
    filler = custom_datasets.ParallelCacheFiller(
        labels=[labels], lf_idx_list=samples, cache_type="memory", num_workers=4
    )
    video_readers.opened = video_readers.peak = 0
    progress = []
    cache, errors = filler.fill_cache(progress.append)

    assert errors == []
    assert progress == list(range(1, len(samples) + 1))
    # A video has fewer samples than a run, so one thread reads it, once.
    assert video_readers.opened == len(labels.videos)
    assert video_readers.peak <= 4 * custom_datasets._OPEN_COPIES_PER_CACHE_THREAD
    assert video_readers.open == 0
    expected = _expected_cache(samples, small_robot_minimal_video)
    assert set(cache) == set(expected)
    for key, img in expected.items():
        assert (cache[key] == img).all()
    assert all(video.backend is not None for video in labels.videos)  # Restored.


def test_parallel_cache_fill_of_one_video_uses_several_threads(
    video_readers, small_robot_minimal_video, tmp_path
):
    """The frames of a single video are still read by several threads."""
    import threading

    path = tmp_path / "one.mp4"
    path.write_bytes(small_robot_minimal_video.read_bytes())
    video = sio.Video.from_filename(str(path))
    labels = sio.Labels(
        [sio.LabeledFrame(video=video, frame_idx=i) for i in range(32)],
        videos=[video],
    )
    samples = [{"labels_idx": 0, "lf_idx": i} for i in range(32)]
    filler = custom_datasets.ParallelCacheFiller(
        labels=[labels], lf_idx_list=samples, cache_type="memory", num_workers=4
    )
    threads = set()
    process_run = filler._process_run

    def spy(run):
        threads.add(threading.get_ident())
        return process_run(run)

    filler._process_run = spy
    video_readers.opened = video_readers.peak = 0
    cache, errors = filler.fill_cache()

    assert errors == [] and len(cache) == 32
    assert len(threads) > 1
    assert video_readers.opened == len(threads)  # One copy per thread.
    assert video_readers.open == 0
    expected = _expected_cache(
        [{"labels_idx": 0, "lf_idx": i, "frame_idx": i} for i in range(32)],
        small_robot_minimal_video,
    )
    for key, img in expected.items():
        assert (cache[key] == img).all()


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_cache_fill_closes_readers_when_a_sample_fails(
    video_readers, many_videos_slp, parallel
):
    """A sample that cannot be read fails the fill and leaves no reader open."""
    dataset = _single_instance([sio.load_slp(str(many_videos_slp))])
    dataset.cache_img = "memory"
    bad = dict(dataset.lf_idx_list[5], is_negative=True, lf_idx="bad")
    bad["frame_idx"] = 100_000
    dataset.lf_idx_list.insert(6, bad)
    assert len(dataset.lf_idx_list) >= custom_datasets.MIN_SAMPLES_FOR_PARALLEL_CACHING
    with pytest.raises(RuntimeError, match="Failed to cache 1/"):
        dataset._fill_cache(dataset.labels_list, parallel=parallel, num_workers=4)
    assert video_readers.opened > 0
    assert video_readers.open == 0
