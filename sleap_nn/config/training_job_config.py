"""Serializable configuration classes for specifying all training job parameters.

These configuration classes are intended to specify all the parameters required to run
a training job or perform inference from a serialized one.

They are explicitly not intended to implement any of the underlying functionality that
they parametrize. This serves two purposes:

    1. Parameter specification through simple attributes. These can be read/edited by a
        human, as well as easily be serialized/deserialized to/from simple dictionaries
        and YAML.

    2. Decoupling from the implementation. This makes it easier to design functional
        modules with attributes/parameters that contain objects that may not be easily
        serializable or may implement additional logic that relies on runtime
        information or other parameters.

In general, classes that implement the actual functionality related to these
configuration classes should provide a classmethod for instantiation from the
configuration class instances. This makes it easier to implement other logic not related
to the high level parameters at creation time.

Conveniently, this format also provides a single location where all user-facing
parameters are aggregated and documented for end users (as opposed to developers).
"""

import copy
from attrs import define, asdict, field
from typing import Text, Optional
from omegaconf import DictConfig, OmegaConf
import sleap_nn
import json
from sleap_nn.config.data_config import DataConfig
from sleap_nn.config.data_config import check_spatial_crop_options, data_mapper
from sleap_nn.config.model_config import ModelConfig
from sleap_nn.config.model_config import (
    UNSUPPORTED_SAVED_KEYS,
    check_unsupported_saved_keys,
    drop_removed_embedding_keys,
    model_mapper,
    normalize_anchor_part,
)
from sleap_nn.config.trainer_config import (
    TrainerConfig,
    apply_legacy_trainer_sections,
    LEGACY_TRAINER_SECTIONS,
)
from sleap_nn.config.trainer_config import trainer_mapper
from sleap_nn.config.utils import check_volume_config, get_output_strides_from_heads


@define
class TrainingJobConfig:
    """Configuration of a training job.

    Attributes:
        data_config: Configuration options related to the training data.
        model_config: Configuration options related to the model architecture.
        trainer_config: Configuration ooptions related to model training.
        outputs: Configuration options related to outputs during training.
        name: Optional name for this configuration profile.
        description: Optional description of the configuration.
        sleap_nn_version: Version of SLEAP that generated this configuration.
        filename: Path to this config file if it was loaded from disk.
    """

    data_config: DataConfig = field(factory=DataConfig)
    model_config: ModelConfig = field(factory=ModelConfig)
    trainer_config: TrainerConfig = field(factory=TrainerConfig)
    name: Optional[Text] = ""
    description: Optional[Text] = ""
    sleap_nn_version: Optional[Text] = sleap_nn.__version__
    filename: Optional[Text] = ""

    def to_sleap_nn_cfg(self) -> DictConfig:
        """Convert the attrs class to OmegaConf object."""
        config = OmegaConf.structured(self)
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        return config

    @classmethod
    def load_sleap_config(cls, json_file_path: str) -> OmegaConf:
        """Load a SLEAP configuration from a JSON file and convert it to OmegaConf.

        Args:
            cls: The class to instantiate with the loaded configuration.
            json_file_path: Path to a JSON file containing the SLEAP configuration.

        Returns:
            An OmegaConf instance with the loaded configuration.
        """
        with open(json_file_path, "r") as f:
            old_config = json.load(f)

        return cls.load_sleap_config_from_json(old_config)

    @classmethod
    def load_sleap_config_from_json(cls, json_str: str) -> OmegaConf:
        """Load a SLEAP configuration from a JSON string and convert it to OmegaConf.

        Args:
            cls: The class to instantiate with the loaded configuration.
            json_str: JSON-formatted string containing the SLEAP configuration.

        Returns:
            An OmegaConf instance with the loaded configuration.
        """
        data_config = data_mapper(json_str)
        model_config = model_mapper(json_str)
        trainer_config = trainer_mapper(json_str)

        config = cls(
            data_config=data_config,
            model_config=model_config,
            trainer_config=trainer_config,
        )

        schema = OmegaConf.structured(config)
        config_omegaconf = OmegaConf.merge(schema, OmegaConf.create(asdict(config)))
        OmegaConf.to_container(config_omegaconf, resolve=True, throw_on_missing=True)

        return config_omegaconf


#: Newer keys left out of a saved config while they hold their default, as
#: ``(parent path, key, default)``: a config that does not use them saves the same
#: ``training_config.yaml`` / ``initial_config.yaml`` as before they existed, so
#: releases without them can still read it.
UNSAVED_DEFAULT_KEYS = (
    ("data_config", "val_negative_frames", False),
    ("data_config", "ignore_box_category", None),
    ("data_config", "ignore_box_min_cover", 0.5),
    ("trainer_config.balanced_sampler", "frame_weight_key", None),
    ("data_config", "node_group_weights", None),
    ("data_config", "max_open_videos", None),
    ("trainer_config.online_hard_keypoint_mining", "node_prefixes", None),
)


def config_without_unused_keys(config: DictConfig) -> DictConfig:
    """``config`` without the :data:`UNSAVED_DEFAULT_KEYS` that hold their default.

    For writing a config to disk. Returns ``config`` itself when there is nothing
    to leave out; otherwise a plain (unstructured) copy.
    """
    drop = [
        (parent, key)
        for parent, key, default in UNSAVED_DEFAULT_KEYS
        if (node := OmegaConf.select(config, parent, default=None)) is not None
        and key in node
        and node[key] == default
    ]
    if not drop:
        return config
    out = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    for parent, key in drop:
        del OmegaConf.select(out, parent)[key]
    return out


def verify_training_cfg(cfg: DictConfig) -> DictConfig:
    """Get sleap-nn training config from a DictConfig object.

    Keys the schema no longer has but older saved configs carry (see
    :func:`~sleap_nn.config.model_config.drop_removed_embedding_keys`), and
    keys this release does not implement at their "off" value (see
    :func:`~sleap_nn.config.model_config.check_unsupported_saved_keys`), are dropped
    with a warning; ``cfg`` itself is not modified.
    """
    leaf_path = "model_config.head_configs.embedding.embedding"
    if not isinstance(cfg, DictConfig):
        cfg = OmegaConf.create(cfg)
    if OmegaConf.select(cfg, leaf_path, default=None) is not None:
        cfg = copy.deepcopy(cfg)
        drop_removed_embedding_keys(OmegaConf.select(cfg, leaf_path))
    trainer = OmegaConf.select(cfg, "trainer_config", default=None)
    if trainer is not None and any(old in trainer for old in LEGACY_TRAINER_SECTIONS):
        cfg = copy.deepcopy(cfg)
        apply_legacy_trainer_sections(cfg)
    if any(
        key in node
        for where, keys in UNSUPPORTED_SAVED_KEYS.items()
        if (node := OmegaConf.select(cfg, where, default=None)) is not None
        and hasattr(node, "keys")
        for key in keys
    ):
        cfg = copy.deepcopy(cfg)
        check_unsupported_saved_keys(cfg, drop=True)
    schema = OmegaConf.structured(TrainingJobConfig())
    config = OmegaConf.merge(schema, cfg)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    # The centroid `anchor_part` is typed `Any` (it may be a list, experimental),
    # so the merge no longer turns a scalar into a string; do it here, as before.
    centroid = OmegaConf.select(
        config, "model_config.head_configs.centroid.confmaps", default=None
    )
    if centroid is not None and centroid.get("anchor_part") is not None:
        centroid.anchor_part = normalize_anchor_part(centroid.anchor_part)

    # Verify configs with @oneof class is valid
    _ = OmegaConf.to_object(config)

    # Prompt / oriented-crop options need their node lists.
    check_spatial_crop_options(config)

    # Verify required fields are set
    check_must_be_set(config)
    check_volume_config(config)
    return config


def check_must_be_set(config: DictConfig) -> None:
    """Check that all required fields are set in the BackboneConfig and HeadConfig."""
    backbone_config = config.model_config.backbone_config
    head_config = config.model_config.head_configs

    backbone_attributes = [k for k, v in backbone_config.items() if v is not None]

    head_config_attributes = [k for k, v in head_config.items() if v is not None]

    if len(backbone_attributes) == 0:
        message = "BackboneConfig: At least one attribute of this class must be set."
        raise ValueError(message)

    if len(head_config_attributes) == 0:
        message = "HeadConfig: At least one attribute of this class must be set."
        raise ValueError(message)
