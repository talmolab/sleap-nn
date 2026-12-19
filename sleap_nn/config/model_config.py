"""Serializable configuration classes for specifying all model config parameters.

These configuration classes are intended to specify all
the parameters required to initialize the model config.
"""

from attrs import asdict, define, field, validators
from sleap_nn.config.utils import oneof
from typing import Any, Dict, Optional, List
from loguru import logger
from omegaconf import ListConfig


# Define configuration for each backbone type (unet, convnext, swint) configurations
@define
class UNetConfig:
    """UNet config for backbone.

    Attributes:
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters: (int) Base number of filters in the network. *Default*: `32`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `1.5`.
        max_stride: (int) Scalar integer specifying the maximum stride that the image must be divisible by. *Default*: `16`.
        stem_stride: (int) If not None, will create additional "down" blocks for initial downsampling based on the stride. These will be configured identically to the down blocks below. *Default*: `None`.
        middle_block: (bool) If True, add an additional block at the end of the encoder. *Default*: `True`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        stacks: (int) Number of upsampling blocks in the decoder. *Default*: `1`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
        prompt_channels: (int) **Experimental.** Input channels of the zero-initialized spatial prompt adapter (`centered_instance` models); must equal the number of channels the `data_config.preprocessing` prompt settings draw. `0` builds no adapter. *Default*: `0`.
        prompt_sigma: (float) Gaussian width of the prompt maps in crop pixels at inference. Must be positive. *Default*: `16.0`.
        prompt_vis_power: (float) Power applied to stage-1 visibilities before drawing them at inference (`1.0`: use the data config's value). Must be positive. *Default*: `1.0`.
    """

    in_channels: int = 1
    kernel_size: int = 3
    filters: int = 32
    filters_rate: float = 1.5
    max_stride: int = 16
    stem_stride: Optional[int] = None
    middle_block: bool = True
    up_interpolate: bool = True
    stacks: int = 1
    convs_per_block: int = 2
    output_stride: int = 1
    prompt_channels: int = field(default=0, validator=validators.ge(0))
    prompt_sigma: float = field(default=16.0, validator=validators.gt(0))
    prompt_vis_power: float = field(default=1.0, validator=validators.gt(0))


@define
class UNetLargeRFConfig(UNetConfig):
    """UNet config for backbone with large receptive field.

    Attributes:
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters: (int) Base number of filters in the network. *Default*: `24`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `1.5`.
        max_stride: (int) Scalar integer specifying the maximum stride that the image must be divisible by. *Default*: `32`.
        stem_stride: (int) If not None, will create additional "down" blocks for initial downsampling based on the stride. These will be configured identically to the down blocks below. *Default*: `None`.
        middle_block: (bool) If True, add an additional block at the end of the encoder. *Default*: `True`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        stacks: (int) Number of upsampling blocks in the decoder. *Default*: `1`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
        prompt_channels: (int) **Experimental.** Input channels of the zero-initialized spatial prompt adapter (`centered_instance` models); must equal the number of channels the `data_config.preprocessing` prompt settings draw. `0` builds no adapter. *Default*: `0`.
        prompt_sigma: (float) Gaussian width of the prompt maps in crop pixels at inference. Must be positive. *Default*: `16.0`.
        prompt_vis_power: (float) Power applied to stage-1 visibilities before drawing them at inference (`1.0`: use the data config's value). Must be positive. *Default*: `1.0`.
    """

    in_channels: int = 1
    kernel_size: int = 3
    filters: int = 24
    filters_rate: float = 1.5
    max_stride: int = 32
    stem_stride: Optional[int] = None
    middle_block: bool = True
    up_interpolate: bool = True
    stacks: int = 1
    convs_per_block: int = 2
    output_stride: int = 1
    prompt_channels: int = field(default=0, validator=validators.ge(0))
    prompt_sigma: float = field(default=16.0, validator=validators.gt(0))
    prompt_vis_power: float = field(default=1.0, validator=validators.gt(0))


@define
class UNetMediumRFConfig(UNetConfig):
    """UNet config for backbone with medium receptive field.

    Attributes:
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters: (int) Base number of filters in the network. *Default*: `32`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `2`.
        max_stride: (int) Scalar integer specifying the maximum stride that the image must be divisible by. *Default*: `16`.
        stem_stride: (int) If not None, will create additional "down" blocks for initial downsampling based on the stride. These will be configured identically to the down blocks below. *Default*: `None`.
        middle_block: (bool) If True, add an additional block at the end of the encoder. *Default*: `True`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        stacks: (int) Number of upsampling blocks in the decoder. *Default*: `1`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
        prompt_channels: (int) **Experimental.** Input channels of the zero-initialized spatial prompt adapter (`centered_instance` models); must equal the number of channels the `data_config.preprocessing` prompt settings draw. `0` builds no adapter. *Default*: `0`.
        prompt_sigma: (float) Gaussian width of the prompt maps in crop pixels at inference. Must be positive. *Default*: `16.0`.
        prompt_vis_power: (float) Power applied to stage-1 visibilities before drawing them at inference (`1.0`: use the data config's value). Must be positive. *Default*: `1.0`.
    """

    in_channels: int = 1
    kernel_size: int = 3
    filters: int = 32
    filters_rate: float = 2
    max_stride: int = 16
    stem_stride: Optional[int] = None
    middle_block: bool = True
    up_interpolate: bool = True
    stacks: int = 1
    convs_per_block: int = 2
    output_stride: int = 1
    prompt_channels: int = field(default=0, validator=validators.ge(0))
    prompt_sigma: float = field(default=16.0, validator=validators.gt(0))
    prompt_vis_power: float = field(default=1.0, validator=validators.gt(0))


@define
class ConvNextConfig:
    """Convnext configuration for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            ConvNext backbones. For ConvNext, one of ["ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights", "ConvNeXt_Small_Weights", "ConvNeXt_Large_Weights"].
        arch: (Default is Tiny architecture config. No need to provide if model_type is provided)
            depths: (List[int]) Number of layers in each block. *Default*: `[3, 3, 9, 3]`.
            channels: (List[int]) Number of channels in each block. *Default*: `[96, 192, 384, 768]`.
        model_type: (str) One of the ConvNext architecture types: ["tiny", "small", "base", "large"]. *Default*: `"tiny"`.
        stem_patch_kernel: (int) Size of the convolutional kernels in the stem layer. *Default*: `4`.
        stem_patch_stride: (int) Convolutional stride in the stem layer. *Default*: `2`.
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `2`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
        max_stride: (int) Factor by which input image size is reduced through the layers. This is always `32` for all convnext architectures. *Default*: `32`.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = "tiny"  # Options: tiny, small, base, large
    arch: Optional[dict] = None
    stem_patch_kernel: int = 4
    stem_patch_stride: int = 2
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1
    max_stride: int = 32

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        convnext_weights are one of
        (
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        )
        """
        if value is None:
            return

        convnext_weights = [
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        ]

        if value not in convnext_weights:
            message = f"Invalid pre-trained weights for ConvNext. Must be one of {convnext_weights}"
            logger.error(message)
            raise ValueError(message)


@define
class ConvNextSmallConfig(ConvNextConfig):
    """Convnext configuration for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            ConvNext backbones. For ConvNext, one of ["ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights", "ConvNeXt_Small_Weights", "ConvNeXt_Large_Weights"].
        arch: (Default is Tiny architecture config. No need to provide if model_type
            is provided)
            depths: (List(int)) Number of layers in each block. Default: [3, 3, 9, 3].
            channels: (List(int)) Number of channels in each block. Default:
                [96, 192, 384, 768].
        model_type: (str) One of the ConvNext architecture types:
            ["tiny", "small", "base", "large"]. Default: "tiny".
        stem_patch_kernel: (int) Size of the convolutional kernels in the stem layer.
            Default is 4.
        stem_patch_stride: (int) Convolutional stride in the stem layer. Default is 2.
        in_channels: (int) Number of input channels. Default is 1.
        kernel_size: (int) Size of the convolutional kernels. Default is 3.
        filters_rate: (float) Factor to adjust the number of filters per block.
            Default is 2.
        convs_per_block: (int) Number of convolutional layers per block. Default is 2.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed
            convolutions for upsampling. Interpolation is faster but transposed
            convolutions may be able to learn richer or more complex upsampling to
            recover details from higher scales. Default: True.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output stride
            of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        max_stride: Factor by which input image size is reduced through the layers.
            This is always `32` for all convnext architectures.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = "small"  # Options: tiny, small, base, large
    arch: Optional[dict] = None
    stem_patch_kernel: int = 4
    stem_patch_stride: int = 2
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1
    max_stride: int = 32

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        convnext_weights are one of
        (
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        )
        """
        if value is None:
            return

        convnext_weights = [
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        ]

        if value not in convnext_weights:
            message = f"Invalid pre-trained weights for ConvNext. Must be one of {convnext_weights}"
            logger.error(message)
            raise ValueError(message)


@define
class ConvNextBaseConfig(ConvNextConfig):
    """Convnext configuration for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            ConvNext backbones. For ConvNext, one of ["ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights", "ConvNeXt_Small_Weights", "ConvNeXt_Large_Weights"].
        arch: (Default is Tiny architecture config. No need to provide if model_type
            is provided)
            depths: (List(int)) Number of layers in each block. Default: [3, 3, 9, 3].
            channels: (List(int)) Number of channels in each block. Default:
                [96, 192, 384, 768].
        model_type: (str) One of the ConvNext architecture types:
            ["tiny", "small", "base", "large"]. Default: "tiny".
        stem_patch_kernel: (int) Size of the convolutional kernels in the stem layer.
            Default is 4.
        stem_patch_stride: (int) Convolutional stride in the stem layer. Default is 2.
        in_channels: (int) Number of input channels. Default is 1.
        kernel_size: (int) Size of the convolutional kernels. Default is 3.
        filters_rate: (float) Factor to adjust the number of filters per block.
            Default is 2.
        convs_per_block: (int) Number of convolutional layers per block. Default is 2.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed
            convolutions for upsampling. Interpolation is faster but transposed
            convolutions may be able to learn richer or more complex upsampling to
            recover details from higher scales. Default: True.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output stride
            of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        max_stride: Factor by which input image size is reduced through the layers.
            This is always `32` for all convnext architectures.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = "base"  # Options: tiny, small, base, large
    arch: Optional[dict] = None
    stem_patch_kernel: int = 4
    stem_patch_stride: int = 2
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1
    max_stride: int = 32

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        convnext_weights are one of
        (
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        )
        """
        if value is None:
            return

        convnext_weights = [
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        ]

        if value not in convnext_weights:
            message = f"Invalid pre-trained weights for ConvNext. Must be one of {convnext_weights}"
            logger.error(message)
            raise ValueError(message)


@define
class ConvNextLargeConfig(ConvNextConfig):
    """Convnext configuration for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            ConvNext backbones. For ConvNext, one of ["ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights", "ConvNeXt_Small_Weights", "ConvNeXt_Large_Weights"].
        arch: (Default is Tiny architecture config. No need to provide if model_type
            is provided)
            depths: (List(int)) Number of layers in each block. Default: [3, 3, 9, 3].
            channels: (List(int)) Number of channels in each block. Default:
                [96, 192, 384, 768].
        model_type: (str) One of the ConvNext architecture types:
            ["tiny", "small", "base", "large"]. Default: "tiny".
        stem_patch_kernel: (int) Size of the convolutional kernels in the stem layer.
            Default is 4.
        stem_patch_stride: (int) Convolutional stride in the stem layer. Default is 2.
        in_channels: (int) Number of input channels. Default is 1.
        kernel_size: (int) Size of the convolutional kernels. Default is 3.
        filters_rate: (float) Factor to adjust the number of filters per block.
            Default is 2.
        convs_per_block: (int) Number of convolutional layers per block. Default is 2.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed
            convolutions for upsampling. Interpolation is faster but transposed
            convolutions may be able to learn richer or more complex upsampling to
            recover details from higher scales. Default: True.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output stride
            of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        max_stride: Factor by which input image size is reduced through the layers.
            This is always `32` for all convnext architectures.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = "large"  # Options: tiny, small, base, large
    arch: Optional[dict] = None
    stem_patch_kernel: int = 4
    stem_patch_stride: int = 2
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1
    max_stride: int = 32

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        convnext_weights are one of
        (
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        )
        """
        if value is None:
            return

        convnext_weights = [
            "ConvNeXt_Base_Weights",
            "ConvNeXt_Tiny_Weights",
            "ConvNeXt_Small_Weights",
            "ConvNeXt_Large_Weights",
        ]

        if value not in convnext_weights:
            message = f"Invalid pre-trained weights for ConvNext. Must be one of {convnext_weights}"
            logger.error(message)
            raise ValueError(message)


@define
class SwinTConfig:
    """SwinT configuration (tiny) for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            SwinT backbones. For SwinT, one of ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"].
        model_type: (str) One of the SwinT architecture types: ["tiny", "small", "base"]. *Default*: `"tiny"`.
        arch: Dictionary of embed dimension, depths and number of heads in each layer. Default is "Tiny architecture". {'embed': 96, 'depths': [2,2,6,2], 'channels':[3, 6, 12, 24]}. *Default*: `None`.
        max_stride: (int) Factor by which input image size is reduced through the layers. This is always `32` for all swint architectures. *Default*: `32`.
        patch_size: (int) Patch size for the stem layer of SwinT. *Default*: `4`.
        stem_patch_stride: (int) Stride for the patch. *Default*: `2`.
        window_size: (int) Window size. *Default*: `7`.
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `2`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = field(
        default="tiny",
        validator=lambda instance, attr, value: instance.validate_model_type(value),
    )
    arch: Optional[dict] = None
    max_stride: int = 32
    patch_size: int = 4
    stem_patch_stride: int = 2
    window_size: int = 7
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1

    def validate_model_type(self, value):
        """Validate model_type.

        Ensure model_type is one of "tiny", "small", or "base".
        """
        valid_types = ["tiny", "small", "base"]
        if value not in valid_types:
            message = f"Invalid model_type. Must be one of {valid_types}"
            logger.error(message)
            raise ValueError(message)

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        swint_weights are one of
        (
            "Swin_T_Weights",
            "Swin_S_Weights",
            "Swin_B_Weights"
        )
        """
        if value is None:
            return

        swint_weights = ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"]

        if value not in swint_weights:
            message = (
                f"Invalid pre-trained weights for SwinT. Must be one of {swint_weights}"
            )
            logger.error(message)
            raise ValueError(message)


@define
class SwinTSmallConfig(SwinTConfig):
    """SwinT configuration (small) for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            SwinT backbones. For SwinT, one of ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"].
        model_type: (str) One of the SwinT architecture types: ["tiny", "small", "base"]. *Default*: `"small"`.
        arch: Dictionary of embed dimension, depths and number of heads in each layer. Default is "Tiny architecture". {'embed': 96, 'depths': [2,2,6,2], 'channels':[3, 6, 12, 24]}. *Default*: `None`.
        max_stride: (int) Factor by which input image size is reduced through the layers. This is always `32` for all swint architectures. *Default*: `32`.
        patch_size: (int) Patch size for the stem layer of SwinT. *Default*: `4`.
        stem_patch_stride: (int) Stride for the patch. *Default*: `2`.
        window_size: (int) Window size. *Default*: `7`.
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `2`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.
    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = field(
        default="small",
        validator=lambda instance, attr, value: instance.validate_model_type(value),
    )
    arch: Optional[dict] = None
    max_stride: int = 32
    patch_size: int = 4
    stem_patch_stride: int = 2
    window_size: int = 7
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1

    def validate_model_type(self, value):
        """Validate model_type.

        Ensure model_type is one of "tiny", "small", or "base".
        """
        valid_types = ["tiny", "small", "base"]
        if value not in valid_types:
            message = f"Invalid model_type. Must be one of {valid_types}"
            logger.error(message)
            raise ValueError(message)

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        swint_weights are one of
        (
            "Swin_T_Weights",
            "Swin_S_Weights",
            "Swin_B_Weights"
        )
        """
        if value is None:
            return

        swint_weights = ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"]

        if value not in swint_weights:
            message = (
                f"Invalid pre-trained weights for SwinT. Must be one of {swint_weights}"
            )
            logger.error(message)
            raise ValueError(message)


@define
class SwinTBaseConfig(SwinTConfig):
    """SwinT configuration for backbone.

    Attributes:
        pre_trained_weights: (str) Pretrained weights file name supported only for
            SwinT backbones. For SwinT, one of ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"].
        model_type: (str) One of the SwinT architecture types: ["tiny", "small", "base"]. *Default*: `"base"`.
        arch: Dictionary of embed dimension, depths and number of heads in each layer. Default is "Tiny architecture". {'embed': 96, 'depths': [2,2,6,2], 'channels':[3, 6, 12, 24]}. *Default*: `None`.
        max_stride: (int) Factor by which input image size is reduced through the layers. This is always `32` for all swint architectures. *Default*: `32`.
        patch_size: (int) Patch size for the stem layer of SwinT. *Default*: `4`.
        stem_patch_stride: (int) Stride for the patch. *Default*: `2`.
        window_size: (int) Window size. *Default*: `7`.
        in_channels: (int) Number of input channels. *Default*: `1`.
        kernel_size: (int) Size of the convolutional kernels. *Default*: `3`.
        filters_rate: (float) Factor to adjust the number of filters per block. *Default*: `2`.
        convs_per_block: (int) Number of convolutional layers per block. *Default*: `2`.
        up_interpolate: (bool) If True, use bilinear interpolation instead of transposed convolutions for upsampling. Interpolation is faster but transposed convolutions may be able to learn richer or more complex upsampling to recover details from higher scales. *Default*: `True`.
        output_stride: (int) The stride of the output confidence maps relative to the input image. This is the reciprocal of the resolution, e.g., an output stride of 2 results in confidence maps that are 0.5x the size of the input. Increasing this value can considerably speed up model performance and decrease memory requirements, at the cost of decreased spatial resolution. *Default*: `1`.

    """

    pre_trained_weights: Optional[str] = field(
        default=None,
        validator=lambda instance, attr, value: instance.validate_pre_trained_weights(
            value
        ),
    )
    model_type: str = field(
        default="base",
        validator=lambda instance, attr, value: instance.validate_model_type(value),
    )
    arch: Optional[dict] = None
    max_stride: int = 32
    patch_size: int = 4
    stem_patch_stride: int = 2
    window_size: int = 7
    in_channels: int = 1
    kernel_size: int = 3
    filters_rate: float = 2
    convs_per_block: int = 2
    up_interpolate: bool = True
    output_stride: int = 1

    def validate_model_type(self, value):
        """Validate model_type.

        Ensure model_type is one of "tiny", "small", or "base".
        """
        valid_types = ["tiny", "small", "base"]
        if value not in valid_types:
            message = f"Invalid model_type. Must be one of {valid_types}"
            logger.error(message)
            raise ValueError(message)

    def validate_pre_trained_weights(self, value):
        """Validate pre_trained_weights.

        Check:
        swint_weights are one of
        (
            "Swin_T_Weights",
            "Swin_S_Weights",
            "Swin_B_Weights"
        )
        """
        if value is None:
            return

        swint_weights = ["Swin_T_Weights", "Swin_S_Weights", "Swin_B_Weights"]

        if value not in swint_weights:
            message = (
                f"Invalid pre-trained weights for SwinT. Must be one of {swint_weights}"
            )
            logger.error(message)
            raise ValueError(message)


@define
class SingleInstanceConfMapsConfig:
    """Single Instance configuration map.

    Attributes:
        part_names: (List[str]) None if nodes from sio.Labels file can be used directly.
            Else provide text name of the body parts (nodes) that the head will be
            configured to produce. The number of parts determines the number of channels
            in the output. If not specified, all body parts in the skeleton will be used.
            This config does not apply for 'PartAffinityFieldsHead'.
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as a
            scalar float. Smaller values are more precise but may be difficult to learn
            as they have a lower density within the image space. Larger values are
            easier to learn but are less precise with respect to the peak coordinate.
            This spread is in units of pixels of the model input image,
            i.e., the image resolution after any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output
            stride of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
    """

    part_names: Optional[List[str]] = None
    sigma: float = 5.0
    output_stride: int = 1


def normalize_anchor_part(value):
    """A centroid ``anchor_part`` as a node name, or a list of names (experimental).

    ``None`` stays ``None``. A scalar becomes its string, as the field's former
    ``str`` type did (``1`` -> ``"1"``). A list or tuple becomes a list of strings.

    Raises:
        ValueError: For an empty list, or a value that is neither a scalar nor a
            list of names.
    """
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple, ListConfig)):
        names = list(value)
        if not names:
            raise ValueError(
                "anchor_part is an empty list; give at least one node name, or null."
            )
        if not all(isinstance(n, (str, int, float)) for n in names):
            raise ValueError(f"anchor_part must list node names, got {value!r}.")
        return [str(n) for n in names]
    raise ValueError(
        f"anchor_part must be a node name or a list of node names, got {value!r}."
    )


@define
class CentroidConfMapsConfig:
    """Centroid configuration map.

    Attributes:
        anchor_part: (str) Node name to use as the anchor point. If None, the
            NaN-ignoring mean of all visible instance nodes will be used as the
            anchor. The same mean-of-visible-nodes fallback is used when the
            anchor part is specified but not visible in the instance. Setting a
            reliable anchor point can significantly improve topdown model
            accuracy as they benefit from a consistent geometry of the body parts
            relative to the center of the image. A scalar is read as a node
            name (`1` -> `"1"`). **Experimental:** a non-empty list of node names,
            in order of preference. Only the listed nodes a file labels count
            (its `labeled_nodes`, set by `data_config.merge_skeletons`; all of
            them without one): each instance is anchored on the first of those it
            has located, else on `centroid_fallback`, as with one node. Frames of
            a file that labels none of them get no centroids and zero loss,
            instead of a centroid at a fallback location. Prediction treats the
            first listed node as the anchor; the post-training evaluation uses
            each file's first labeled one. Default is None.
        centroid_method: (str) How the centroid is derived from the instance's
            points, spelled as in ``sio.Instance.to_centroid``:
            ``"center_of_mass"`` (mean of visible nodes), ``"bbox_center"``
            (midpoint of the visible nodes' bounding box), ``"geometric_median"``
            (Weiszfeld median — the least affected by a MISLOCALIZED node; measured
            on real pose data, one node off by a body length moves it ~1.7x less
            than the mean and ~5x less than the bbox midpoint. Not more stable
            than the mean under node dropout), or ``"anchor"``
            (the ``anchor_part`` node). ``None`` (default) infers it: ``"anchor"``
            when ``anchor_part`` is set, else ``"center_of_mass"`` — i.e. exactly
            the historical behavior, so existing configs are unchanged. Setting
            both ``anchor_part`` and a non-anchor ``centroid_method`` is an error
            (they name different centroids); use ``centroid_fallback`` for that.
            Default is None.
        centroid_fallback: (str) The reduce method used when ``anchor_part`` is
            configured but that node is not visible: ``"center_of_mass"``
            (default), ``"bbox_center"`` or ``"geometric_median"``. Only
            meaningful for the anchor method. Unlike ``sio``'s ``fallback=None``,
            sleap-nn always falls back rather than emitting a NaN centroid.
            Default is None (= ``"center_of_mass"``).
        centroid_source: (str) Which centroid the model is trained to predict.
            The centroid head must use ONE source for the whole dataset —
            mixing user-annotated and computed centroids trains the head against
            two conflicting definitions of "centroid". Options:
            - ``"user"``: train on first-class ``UserCentroid`` annotations;
              frames with pose instances but no user centroid are dropped.
            - ``"computed"``: derive every centroid from instance keypoints
              (the ``anchor_part`` node, else the mean of visible nodes); any
              ``UserCentroid`` annotations are ignored.
            - ``None`` (default): infer the source from the training labels
              (user centroids present -> ``"user"``, else ``"computed"``) and
              emit a loud warning, since a silently-chosen target is a training
              footgun. Set this explicitly to silence the warning.
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as a
            scalar float. Smaller values are more precise but may be difficult to learn as
            they have a lower density within the image space. Larger values are easier to
            learn but are less precise with respect to the peak coordinate. This spread is
            in units of pixels of the model input image, i.e., the image resolution after
            any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output
            stride of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        use_sigmoid_activation: (bool) If `True`, applies a sigmoid activation to the
            head's output so it is a calibrated `(0, 1)` probability rather than
            raw/unbounded regression output. Required when training with
            `focal_loss_alpha` (a focal-style loss needs `Ŷ ∈ (0, 1)` for its log
            terms, and `peak_threshold`-based inference stays meaningful only if the
            raw output is already a probability). Default `False` -- no change from
            existing behavior for plain MSE training.
        focal_loss_alpha: (float) If nonzero, replaces the plain MSE train loss with a
            CenterNet/CornerNet-style penalty-reduced pixelwise focal loss (see
            `sleap_nn.training.losses.compute_centroid_focal_loss`) -- down-weights
            already-confident pixels on both the positive (near a true peak) and
            negative side, focusing training on ambiguous pixels (e.g. where two
            animals' peaks are close together). Requires `use_sigmoid_activation:
            true` so the head's output is a calibrated `(0, 1)` probability. `0`
            disables this (plain MSE, matching every other config). *Default*: `0.0`.
        focal_loss_beta: (float) Penalty-reduction exponent for negative pixels near a
            true peak. Only has an effect when `focal_loss_alpha != 0`. *Default*:
            `4.0` (standard CenterNet value).
        focal_loss_pos_threshold: (float) Minimum target confmap value for a pixel to
            count as "positive" (near a true peak) in the focal loss. sleap-nn's
            Gaussian confmap targets are continuous (sub-pixel), so the peak pixel's
            value is rarely exactly `1.0` -- unlike the original CenterNet
            formulation's integer-snapped peaks -- hence a threshold rather than exact
            equality. Only has an effect when `focal_loss_alpha != 0`. *Default*:
            `0.5`.
    """

    anchor_part: Optional[Any] = field(default=None, converter=normalize_anchor_part)
    centroid_method: Optional[str] = None
    centroid_fallback: Optional[str] = None
    centroid_source: Optional[str] = None
    sigma: float = 5.0
    output_stride: int = 1
    use_sigmoid_activation: bool = False
    focal_loss_alpha: float = field(default=0.0, validator=validators.ge(0))
    focal_loss_beta: float = field(default=4.0, validator=validators.ge(0))
    focal_loss_pos_threshold: float = field(default=0.5, validator=validators.ge(0))


@define
class CenteredInstanceConfMapsConfig:
    """Centered Instance configuration map.

    Attributes:
        part_names: (List[str]) None if nodes from sio.Labels file can be used directly.
            Else provide text name of the body parts (nodes) that the head will be
            configured to produce. The number of parts determines the number of channels
            in the output. If not specified, all body parts in the skeleton will be used.
            This config does not apply for 'PartAffinityFieldsHead'.
        anchor_part: (str) Node name to use as the anchor point. If None, the
            NaN-ignoring mean of all visible instance nodes will be used as the
            anchor. The same mean-of-visible-nodes fallback is used when the
            anchor part is specified but not visible in the instance. Setting a
            reliable anchor point can significantly improve topdown model
            accuracy as they benefit from a consistent geometry of the body parts
            relative to the center of the image. Default is None.
        centroid_method: (str) How the crop center is derived from the instance's
            points, spelled as in ``sio.Instance.to_centroid``:
            ``"center_of_mass"`` (mean of visible nodes), ``"bbox_center"``
            (midpoint of the visible nodes' bounding box), ``"geometric_median"``
            (Weiszfeld median — the least affected by a MISLOCALIZED node; measured
            on real pose data, one node off by a body length moves it ~1.7x less
            than the mean and ~5x less than the bbox midpoint. Not more stable
            than the mean under node dropout), or ``"anchor"``
            (the ``anchor_part`` node). ``None`` (default) infers it: ``"anchor"``
            when ``anchor_part`` is set, else ``"center_of_mass"`` — i.e. exactly
            the historical behavior, so existing configs are unchanged. Setting
            both ``anchor_part`` and a non-anchor ``centroid_method`` is an error
            (they name different centroids); use ``centroid_fallback`` for that.
            Default is None.
        centroid_fallback: (str) The reduce method used when ``anchor_part`` is
            configured but that node is not visible: ``"center_of_mass"``
            (default), ``"bbox_center"`` or ``"geometric_median"``. Only
            meaningful for the anchor method. Unlike ``sio``'s ``fallback=None``,
            sleap-nn always falls back rather than emitting a NaN centroid.
            Default is None (= ``"center_of_mass"``).
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as a
            scalar float. Smaller values are more precise but may be difficult to learn
            as they have a lower density within the image space. Larger values are
            easier to learn but are less precise with respect to the peak coordinate.
            This spread is in units of pixels of the model input image, i.e., the image
            resolution after any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output
            stride of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Increase this to encourage the optimization to focus on
            improving this specific output in multi-head models.
        probpose_head: (bool) Experimental. Add a ProbPose head (Purkrabek &
            Matas, CVPR 2025; module ``probpose_head``): per node, calibrated
            probabilities that the point is visible inside the crop, visible at
            all, and outside the crop, from the decoder features pooled under the
            (detached) confidence maps. Trained with a masked BCE; at inference
            ``probpose_threshold`` can drop points it calls absent.
            *Default*: ``False``.
        probpose_loss_weight: (float) Weight of the ProbPose BCE.
            *Default*: ``0.002``.
        probpose_eoks_head: (bool) Experimental, with ``probpose_head``: also
            predict one expected-OKS score per crop, regressed (smooth L1) to the
            OKS of the crop's own argmax peaks. *Default*: ``False``.
        probpose_eoks_loss_weight: (float) Weight of the expected-OKS loss.
            *Default*: ``0.002``.
        cosine_head: (bool) Experimental. Use a cosine-similarity 1x1 head
            (L2-normalized features and weights, per-node scale and bias) instead
            of a plain convolution. *Default*: ``False``.
        cosine_scale: (float) Initial per-node scale of the cosine head.
            *Default*: ``1.5``.
        imcorr_head: (bool) Experimental. Add a local stride-2 sub-pixel
            coordinate refinement head (``imcorr_head``) sampling a small patch
            around coarse windowed soft-argmax peaks. *Default*: ``False``.
        imcorr_proj_channels: (int) Projected feature channels for the ImCorr
            head. *Default*: ``16``.
        imcorr_window: (int) Odd patch window side length for the ImCorr head.
            *Default*: ``5``.
        imcorr_hidden_dim: (int) Hidden MLP dimension for the ImCorr head.
            *Default*: ``32``.
        imcorr_max_offset: (float) Maximum predicted refinement offset magnitude
            in crop pixels. *Default*: ``4.0``.
        imcorr_loss_weight: (float) Weight of the ImCorr coordinate refinement
            loss during training. *Default*: ``0.01``.
        chirality_head: (bool) Experimental. Add a 1-logit 2D handedness
            (chirality) head (``chirality_head``) pooled from stride-4 decoder
            features. *Default*: ``False``.
        chirality_view_factored: (bool) Experimental, with ``chirality_head``
            and ``chirality_bilateral_pairs``: factor training targets into
            canonical negative-handedness order and apply exact eval-time
            bilateral channel permutation governed by ``chirality_prior``.
            *Default*: ``False``.
        chirality_loss_weight: (float) Weight of the chirality BCE loss during
            training. *Default*: ``0.0005``.
        chirality_anterior_node: (str or int) Front-axis node (by name or index
            into ``part_names``) defining the directed body axis for chirality
            supervision. *Default*: ``None``.
        chirality_posterior_node: (str or int) Back-axis node (by name or index
            into ``part_names``) defining the directed body axis for chirality
            supervision. *Default*: ``None``.
        chirality_bilateral_pairs: (List[List[str or int]]) Explicit symmetric
            ``[left_node, right_node]`` pairs (by name or index into
            ``part_names``) used for chirality supervision and view-factored
            bilateral channel permutation. *Default*: ``None``.
        chirality_feature_source: (str) Feature map fed into ``ChiralityHead``:
            ``"decoder"`` (stride-4 decoder features, legacy default) or
            ``"encoder"`` (detached encoder features: a plain ViT's last tap, else
            the bottleneck). *Default*: ``"decoder"``.
        chirality_pos_weight: (float) Positive-class BCE weight for
            ``ChiralityHead``, to balance rare positive-handedness samples.
            *Default*: ``1.0``.
    """

    part_names: Optional[List[str]] = None
    anchor_part: Optional[str] = None
    centroid_method: Optional[str] = None
    centroid_fallback: Optional[str] = None
    sigma: float = 5.0
    output_stride: int = 1
    loss_weight: float = 1.0
    probpose_head: bool = False
    probpose_loss_weight: float = field(default=0.002, validator=validators.ge(0))
    probpose_eoks_head: bool = False
    probpose_eoks_loss_weight: float = field(default=0.002, validator=validators.ge(0))
    cosine_head: bool = False
    cosine_scale: float = field(default=1.5, validator=validators.gt(0))
    imcorr_head: bool = False
    imcorr_proj_channels: int = field(default=16, validator=validators.gt(0))
    imcorr_window: int = field(default=5, validator=validators.gt(0))
    imcorr_hidden_dim: int = field(default=32, validator=validators.gt(0))
    imcorr_max_offset: float = field(default=4.0, validator=validators.gt(0))
    imcorr_loss_weight: float = field(default=0.01, validator=validators.ge(0))
    chirality_head: bool = False
    chirality_view_factored: bool = False
    chirality_loss_weight: float = field(default=0.0005, validator=validators.ge(0))
    chirality_anterior_node: Optional[Any] = None
    chirality_posterior_node: Optional[Any] = None
    chirality_bilateral_pairs: Optional[List[List[Any]]] = None
    chirality_feature_source: str = field(
        default="decoder", validator=validators.in_(["decoder", "encoder"])
    )
    chirality_pos_weight: float = field(default=1.0, validator=validators.gt(0))


@define
class BottomUpConfMapsConfig:
    """Bottomup configuration map.

    Attributes:
        part_names: (List[str]) None if nodes from sio.Labels file can be used directly.
            Else provide text name of the body parts (nodes) that the head will be
            configured to produce. The number of parts determines the number of channels
            in the output. If not specified, all body parts in the skeleton will be used.
            This config does not apply for 'PartAffinityFieldsHead'.
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as a
            scalar float. Smaller values are more precise but may be difficult to learn
            as they have a lower density within the image space. Larger values are easier
            to learn but are less precise with respect to the peak coordinate. This spread
            is in units of pixels of the model input image, i.e., the image resolution
            after any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to the
            input image. This is the reciprocal of the resolution, e.g., an output stride
            of 2 results in confidence maps that are 0.5x the size of the input.
            Increasing this value can considerably speed up model performance and
            decrease memory requirements, at the cost of decreased spatial resolution.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Increase this to encourage the optimization to focus on
            improving this specific output in multi-head models.
    """

    part_names: Optional[List[str]] = None
    sigma: float = 5.0
    output_stride: int = 1
    loss_weight: Optional[float] = None


@define
class PAFConfig:
    """PAF configuration map.

    Attributes:
        edges: (List[str]) None if edges from sio.Labels file can be used directly.
            Note: Only for 'PartAffinityFieldsHead'. List of indices (src, dest) that
            form an edge.
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as
            a scalar float. Smaller values are more precise but may be difficult to
            learn as they have a lower density within the image space. Larger values
            are easier to learn but are less precise with respect to the peak
            coordinate. This spread is in units of pixels of the model input image,
            i.e., the image resolution after any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to
            the input image. This is the reciprocal of the resolution, e.g., an output
            stride of 2 results in confidence maps that are 0.5x the size of the
            input. Increasing this value can considerably speed up model performance
            and decrease memory requirements, at the cost of decreased spatial
            resolution.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Increase this to encourage the optimization to focus on
            improving this specific output in multi-head models.
    """

    edges: Optional[List[List[str]]] = None
    sigma: float = 15.0
    output_stride: int = 1
    loss_weight: Optional[float] = None


@define
class ClassMapConfig:
    """Class map head config.

    Attributes:
        classes: (List[str]) List of class (track) names. Default is `None`. When `None`, these are inferred from the track names in the labels file.
        class_output: (str) How a predicted class is interpreted as an `sleap_io`
            object at inference. One of ``"track"`` (default) — emit only a
            video-local `sio.Track` per class (the classification-as-tracking
            output) — or ``"identity"`` — ALSO stamp a global
            `sio.Identity(name=<class name>)`, for classes that enumerate unique
            individuals (e.g. named animals for re-ID). The `sio.Track` is always
            emitted regardless. Only set ``"identity"`` when each class is a
            distinct animal; otherwise the shared identity name would falsely
            claim all instances of a class are the same animal. The simplified
            sleap-io `Identity` matches by NAME, so the class name is the
            canonical cross-file key and nothing per-class is frozen at train time.
        sigma: (float) Spread of the Gaussian distribution of the confidence maps as
            a scalar float. Smaller values are more precise but may be difficult to
            learn as they have a lower density within the image space. Larger values
            are easier to learn but are less precise with respect to the peak
            coordinate. This spread is in units of pixels of the model input image,
            i.e., the image resolution after any input scaling is applied.
        output_stride: (int) The stride of the output confidence maps relative to
            the input image. This is the reciprocal of the resolution, e.g., an output
            stride of 2 results in confidence maps that are 0.5x the size of the
            input. Increasing this value can considerably speed up model performance
            and decrease memory requirements, at the cost of decreased spatial
            resolution.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Increase this to encourage the optimization to focus on
            improving this specific output in multi-head models.
    """

    classes: Optional[List[str]] = None
    class_output: str = field(
        default="track", validator=validators.in_(("track", "identity"))
    )
    sigma: float = 5.0
    output_stride: int = 1
    loss_weight: Optional[float] = None


@define
class ClassVectorsConfig:
    """Configurations for class vectors heads.

    These heads are used in top-down multi-instance models that classify detected
    points using a fixed set of learned classes (e.g., animal identities).

    Attributes:
        classes: List of string names of the classes that this head will predict.
        class_output: How a predicted class is interpreted as an ``sleap_io`` object
            at inference. One of ``"track"`` (default) — emit only a video-local
            ``sio.Track`` per class (classification-as-tracking) — or
            ``"identity"`` — ALSO stamp a global ``sio.Identity(name=<class
            name>)``, for classes that enumerate unique individuals (e.g. named
            animals for re-ID). The ``sio.Track`` is always emitted. Only set
            ``"identity"`` when each class is a distinct animal; a shared identity
            name otherwise falsely claims all instances of a class are the same
            animal. The simplified sleap-io ``Identity`` matches by NAME, so the
            class name is the canonical cross-file key and nothing per-class is
            frozen at train time.
        num_fc_layers: Number of fully-connected layers before the classification output
            layer. These can help in transforming general image features into
            classification-specific features.
        num_fc_units: Number of units (dimensions) in the fully-connected layers before
            classification. Increasing this can improve the representational capacity in
            the pre-classification layers.
        output_stride: (Ideally this should be same as the backbone's maxstride).
            The stride of the output class maps relative to the input image.
            This is the reciprocal of the resolution, e.g., an output stride of 2
            results in maps that are 0.5x the size of the input. This should be the same
            size as the confidence maps they are associated with.
        loss_weight: Scalar float used to weigh the loss term for this head during
            training. Increase this to encourage the optimization to focus on improving
            this specific output in multi-head models.
    """

    classes: Optional[List[str]] = None
    class_output: str = field(
        default="track", validator=validators.in_(("track", "identity"))
    )
    num_fc_layers: int = 1
    num_fc_units: int = 64
    global_pool: bool = True
    output_stride: int = 1
    loss_weight: float = 1.0


@define
class SegmentationHeadConfig:
    """Configuration for the foreground segmentation head.

    Shared by ``bottomup_segmentation`` and ``semantic_segmentation`` (both a
    plain foreground head). The loss / target knobs default to the historical
    behavior, so an unset config trains exactly as before.

    Attributes:
        output_stride: (int) The stride of the output segmentation maps relative to the
            input image. Default: 2. Setting ``1`` (dense, full-resolution) avoids the
            stride-downsample of the foreground target and lets the decoder draw sharp
            thin structures — recommended for thin/high-res objects (e.g. plant roots).
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Default: 1.0.
        bce_weight: (float) Weight of the BCE term in the bce-dice foreground loss.
            Default: 0.5. Tilt toward Dice (e.g. 0.3 BCE / 0.7 Dice) to reduce the
            easy-background/thick-object dominance for thin foreground.
        dice_weight: (float) Weight of the Dice term in the bce-dice loss. Default: 0.5.
        bce_pos_weight: (Optional[float]) Positive-class weight for the BCE term. For
            thin/rare foreground (<1% of pixels), a value >1 (e.g. ~5-20) up-weights
            the foreground so the head stays confident on faint thin structures.
            ``None`` (default) leaves BCE unweighted.
        target_maxpool: (bool) Downsample the foreground target with max-pool
            semantics (any foreground pixel in a stride cell -> foreground) instead of
            area-average + 0.5 threshold. Default: ``False``. Set ``True`` when
            ``output_stride`` > 1 to keep thin structures that would otherwise erode
            below 50% cell coverage. Inert at ``output_stride=1`` (no downsample).
    """

    output_stride: int = 2
    loss_weight: float = 1.0
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    bce_pos_weight: Optional[float] = None
    target_maxpool: bool = False


@define
class InstanceCenterConfig:
    """Configuration for the instance center heatmap head.

    This config is used exclusively by the ``bottomup_segmentation`` head; it does
    not affect centroid (``CentroidConfMapsConfig.sigma``) or bottom-up pose
    (``BottomUpConfMapsConfig``) models.

    Attributes:
        sigma: (float) Standard deviation of the Gaussian distribution used to generate
            center heatmaps, in pixels at original image resolution. Default: 4.0.

            Caveat: 4.0 was validated empirically on mice only (compact bodies; it cut
            learned center over-detection from 60.75 to 14.2 peaks/frame relative to the
            old default of 10.0, which over-fires badly on elongated bodies). It is the
            better general default than 10.0, but the optimal value is dataset-dependent:
            elongated/large animals may want a larger sigma, tiny animals smaller. The
            target Gaussian is always isotropic (anisotropic targets were tested and
            performed worse). Because this is a per-head config field, users can tune it
            per dataset without affecting any other model type.
        output_stride: (int) The stride of the output center heatmaps relative to the
            input image. Default: 2.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Default: 1.0.
    """

    sigma: float = 4.0
    output_stride: int = 2
    loss_weight: float = 1.0


@define
class CenterOffsetConfig:
    """Configuration for the center offset head.

    Attributes:
        output_stride: (int) The stride of the output offset maps relative to the
            input image. Default: 2.
        loss_weight: (float) Scalar float used to weigh the loss term for this head
            during training. Default: 0.1.
    """

    output_stride: int = 2
    loss_weight: float = 0.1


@define
class SingleInstanceConfig:
    """single instance head_config."""

    confmaps: Optional[SingleInstanceConfMapsConfig] = None


@define
class CentroidConfig:
    """centroid head_config."""

    confmaps: Optional[CentroidConfMapsConfig] = None


@define
class CenteredInstanceConfig:
    """centered_instance head_config."""

    confmaps: Optional[CenteredInstanceConfMapsConfig] = None


@define
class BottomUpConfig:
    """bottomup head_config."""

    confmaps: Optional[BottomUpConfMapsConfig] = None
    pafs: Optional[PAFConfig] = None


@define
class BottomUpMultiClassConfig:
    """Head config for BottomUp Id models."""

    confmaps: Optional[BottomUpConfMapsConfig] = None
    class_maps: Optional[ClassMapConfig] = None


@define
class TopDownCenteredInstanceMultiClassConfig:
    """Head config for TopDown centered instance ID models."""

    confmaps: Optional[CenteredInstanceConfMapsConfig] = None
    class_vectors: Optional[ClassVectorsConfig] = None


@define
class BottomUpSegmentationConfig:
    """Head config for bottom-up instance segmentation models."""

    segmentation: Optional[SegmentationHeadConfig] = None
    center: Optional[InstanceCenterConfig] = None
    offsets: Optional[CenterOffsetConfig] = None


@define
class CenteredInstanceSegmentationHeadConfig:
    """Foreground-mask head config for top-down crop-centered segmentation.

    The bottom-up ``SegmentationHeadConfig`` fields plus ``anchor_part``. Keeping
    ``anchor_part`` INSIDE the head leaf (rather than as a sibling of
    ``segmentation``) matches ``centered_instance``'s ``confmaps.anchor_part`` and
    the codebase invariant that every per-type head config is a dict of head-leaf
    configs each carrying ``output_stride`` — so model/config code that iterates
    head leaves (loss weights, output strides, etc.) never trips over it.

    Attributes:
        output_stride: (int) Stride of the output mask relative to the input
            crop. Default: 2.
        loss_weight: (float) Scalar weight for the bce-dice loss term. Default: 1.0.
        anchor_part: (str) Optional node name used to center crops during
            training. ``None`` (default) centers on the mean of each instance's
            visible nodes.
        centroid_method: (str) How the centroid is derived from the instance's
            points, spelled as in ``sio.Instance.to_centroid``:
            ``"center_of_mass"`` (mean of visible nodes), ``"bbox_center"``
            (midpoint of the visible nodes' bounding box), ``"geometric_median"``
            (Weiszfeld median — the least affected by a MISLOCALIZED node; measured
            on real pose data, one node off by a body length moves it ~1.7x less
            than the mean and ~5x less than the bbox midpoint. Not more stable
            than the mean under node dropout), or ``"anchor"``
            (the ``anchor_part`` node). ``None`` (default) infers it: ``"anchor"``
            when ``anchor_part`` is set, else ``"center_of_mass"`` — i.e. exactly
            the historical behavior, so existing configs are unchanged. Setting
            both ``anchor_part`` and a non-anchor ``centroid_method`` is an error
            (they name different centroids); use ``centroid_fallback`` for that.
            Default is None.
        centroid_fallback: (str) The reduce method used when ``anchor_part`` is
            configured but that node is not visible: ``"center_of_mass"``
            (default), ``"bbox_center"`` or ``"geometric_median"``. Only
            meaningful for the anchor method. Unlike ``sio``'s ``fallback=None``,
            sleap-nn always falls back rather than emitting a NaN centroid.
            Default is None (= ``"center_of_mass"``).
    """

    output_stride: int = 2
    loss_weight: float = 1.0
    anchor_part: Optional[str] = None
    centroid_method: Optional[str] = None
    centroid_fallback: Optional[str] = None


@define
class CenteredInstanceSegmentationConfig:
    """Head config for top-down crop-centered instance segmentation models.

    A single foreground-mask head predicting the *centered* instance's mask on a
    centroid crop (the segmentation analog of ``centered_instance``; composed
    with a ``centroid`` model for full top-down inference).
    """

    segmentation: Optional[CenteredInstanceSegmentationHeadConfig] = None


@define
class CenteredVolumeHeadConfig:
    """Head config of the volumetric 3D model (``centered_volume``).

    A cube is placed around each animal, every voxel is projected into every camera,
    the frozen centered-instance model's confidence maps are read there and averaged
    over the cameras, and a 3D UNet (backbone ``unet3d``) gives one probability volume
    per body part. See ``docs/guides/volumetric-3d.md``.

    Attributes:
        centered_instance_model: (str) Folder of the trained centered-instance model
            whose maps the volume reads. It is frozen and referenced, not copied.
        centered_instance_sha256: (str) sha256 of that model's ``best.ckpt``, written at
            training. Inference refuses another 2D model unless told otherwise.
        part_names: (List[str]) Body parts, in channel order: the volume reads these maps
            from the 2D model (picked by name) and predicts these parts. ``None``: the 2D
            model's parts that have 3D targets. *Default*: ``None``.
        center_nodes: (List[str]) The cube is centred on the mean of these nodes. It must
            be where the 2D model centres its crops: ``None`` is the 2D model's
            ``anchor_part`` (give the nodes when that anchor has no 3D targets, as an
            added midpoint node). *Default*: ``None``.
        n_voxels: (int) Voxels per cube side. *Default*: ``96``.
        cube_size: (float or "auto") Cube side in world units (the calibration's). It must
            be set. The study used 384 on SLAP (its calibration unit is about 0.62 mm, so
            about 236 mm) and 249.6 mm on DoublePoke; it compared only 320 and 384 on SLAP.
            ``"auto"`` is twice the largest per-node 99th-percentile distance of the
            training targets from the centre, rounded up to a tenth of a unit per voxel and
            written back. It is untested: on the study's data it gives larger cubes than the
            study's (SLAP 412.8, DoublePoke 268.8). *Default*: ``None`` (an error).
        ce_weight: (float) Weight of the cross-entropy term against the L1 term. At 0.01
            the study's pilot did not learn from scratch. *Default*: ``1.0``.
        ce_sigma_voxels: (float) Sigma of the cross-entropy's target Gaussian, in voxels.
            *Default*: ``1.5``.
        weight_decay: (float) AdamW weight decay. *Default*: ``1e-4``.
        grad_clip_norm: (float) Gradient norm clipping. *Default*: ``1.0``.
        accumulate_grad_batches: (int) Batches whose gradients are summed into one optimizer
            step: ``train_data_loader.batch_size`` 4 with 2 trains as batch 8 does on one GPU
            (the 3D UNet's GroupNorm has no batch statistics), for a cube too large for batch
            8 in the GPU's memory. Steps per epoch and the learning-rate schedule still count
            optimizer steps, so the run takes this many times the batches. *Default*: ``1``.
        image_decode: (str) ``"full"``: frames decoded at full resolution and cropped,
            resized and padded by sleap-nn's top-down code, as ``sleap-nn predict``
            feeds the 2D model. ``"reduced"``: JPEG frames decoded at the 2D model's input
            scale and cropped there (the 2026-11 study's input). *Default*: ``"full"``.
        validation_cov_scale: (float) The covariance scale measured on the validation set
            at the end of training. Inference measures it on each run; this is the
            fallback. Written at training. *Default*: ``None``.
        output_stride: (int) Required on every sleap-nn head; 1 means voxels.
            *Default*: ``1``.
    """

    centered_instance_model: Optional[str] = None
    centered_instance_sha256: Optional[str] = None
    part_names: Optional[List[str]] = None
    center_nodes: Optional[List[str]] = None
    n_voxels: int = field(default=96, validator=validators.ge(8))
    cube_size: Any = None
    ce_weight: float = field(default=1.0, validator=validators.ge(0))
    ce_sigma_voxels: float = field(default=1.5, validator=validators.gt(0))
    weight_decay: float = field(default=1e-4, validator=validators.ge(0))
    grad_clip_norm: Optional[float] = 1.0
    accumulate_grad_batches: int = field(default=1, validator=validators.ge(1))
    image_decode: str = field(
        default="full", validator=validators.in_(("full", "reduced"))
    )
    validation_cov_scale: Optional[float] = None
    output_stride: int = 1

    def __attrs_post_init__(self):
        """Validate ``cube_size``."""
        cs = self.cube_size
        if (
            cs is not None
            and cs != "auto"
            and not (isinstance(cs, (int, float)) and cs > 0)
        ):
            raise ValueError(
                f"centered_volume.volume.cube_size must be 'auto' or a positive number; "
                f"got {cs!r}."
            )


@define
class CenteredVolumeConfig:
    """Head config for the volumetric 3D model type (``centered_volume``)."""

    volume: Optional[CenteredVolumeHeadConfig] = None


@define
class SemanticSegmentationConfig:
    """Head config for whole-frame semantic (foreground) segmentation models.

    A single foreground-mask head predicting one binary foreground/background mask
    over the *whole frame* — no instance grouping, no center/offset heads. It is
    the whole-frame analog of ``centered_instance_segmentation`` (which runs the
    same fg-only ``SegmentationHead`` on a centroid crop) and the group-free
    sibling of ``bottomup_segmentation`` (which adds center + offset heads to group
    the foreground into instances). Tiling-compatible.

    Reuses the bottom-up ``SegmentationHeadConfig`` leaf (``output_stride`` +
    ``loss_weight``); it carries no ``anchor_part`` because there is no crop.
    """

    segmentation: Optional[SegmentationHeadConfig] = None


# ---------------------------------------------------------------------------
# Embedding (crop -> vector) head config. The training OBJECTIVE is a pluggable
# strategy nested INSIDE the leaf head config (3 orthogonal axes:
# positives x negatives x loss). Adding a new objective therefore touches no
# dispatch points. See docs/guides (SPEC §4).
# ---------------------------------------------------------------------------
# The objective's option vocabularies. Each consumer branches on these strings
# (`build_contrastive_masks`, `get_contrastive_loss`, `GroupAwareBatchSampler`,
# `EmbeddingDataset`), so an unknown value would otherwise train silently on the
# wrong pairs (a misspelled scope keeps only aug-view positives; a misspelled
# source leaves no negatives at all).
EMBEDDING_POSITIVE_SCOPES = ("aug_view", "tracklet", "global_id")
EMBEDDING_NEGATIVE_SOURCES = ("same_frame", "in_batch")
EMBEDDING_LOSSES = ("supcon", "infonce", "triplet")
EMBEDDING_SAMPLER_KINDS = ("pk", "within_video", "random")


# Keys the embedding config carried but nothing read (the head's `loss_weight`: a
# single-head model has no loss to weigh against; `negatives.proximity_filter_px`:
# "reserved"). Removed in emb-review F9. Training wrote every field into
# `training_config.yaml`, so every config saved before then still has them: loading
# drops them with a warning (`drop_removed_embedding_keys`) instead of failing.
REMOVED_EMBEDDING_HEAD_KEYS = ("loss_weight",)
REMOVED_EMBEDDING_NEGATIVES_KEYS = ("proximity_filter_px",)
_EMBEDDING_LEAF = "model_config.head_configs.embedding.embedding"


def drop_removed_embedding_keys(leaf, where: str = _EMBEDDING_LEAF):
    """Remove the removed embedding keys from an embedding head leaf, in place.

    Logs a warning per key removed.

    Args:
        leaf: The ``head_configs.embedding.embedding`` node (a ``dict`` or
            ``DictConfig``), or ``None``.
        where: The leaf's config path, for the warning.

    Returns:
        The names of the keys removed (full config paths).
    """
    from omegaconf import DictConfig, open_dict

    if leaf is None:
        return []
    removed = []

    def pop(node, keys, path):
        if node is None:
            return
        for key in keys:
            if key in node:
                if isinstance(node, DictConfig):
                    with open_dict(node):
                        node.pop(key)
                else:
                    node.pop(key)
                removed.append(f"{path}.{key}")

    pop(leaf, REMOVED_EMBEDDING_HEAD_KEYS, where)
    objective = leaf.get("objective") if hasattr(leaf, "get") else None
    negatives = objective.get("negatives") if hasattr(objective, "get") else None
    pop(negatives, REMOVED_EMBEDDING_NEGATIVES_KEYS, f"{where}.objective.negatives")
    for key in removed:
        logger.warning(
            f"Ignoring `{key}`: this option was never used and has been removed "
            "(an embedding config saved by an older sleap-nn still carries it). "
            "Delete it from the config to silence this warning."
        )
    return removed


#: Keys that saved configs from other sleap-nn builds may carry but this release
#: does not implement, by parent path, with the value that leaves each off. A key
#: at that value is accepted and ignored (dropped before a schema merge); any other
#: value is refused, since the model or its training would not be what was saved.
UNSUPPORTED_SAVED_KEYS = {
    "model_config.head_configs.bbox_detr.detr": {
        "egss_loss_coef": 0.0,
        "fsqi_p4_only": False,
    },
    "model_config.backbone_config.pretrained": {
        "vit_num_heads": None,
        "vit_mlp_dim": None,
    },
}
_DETR_LEAF = "model_config.head_configs.bbox_detr.detr"

#: :data:`UNSUPPORTED_SAVED_KEYS` that are also accepted at the encoder's own
#: value, where they change nothing: builds with structured pruning of a plain
#: ViT saved its head count and MLP width (``vit_num_heads: 12`` for a ViT-B).
#: Key -> the :func:`~sleap_nn.architectures.pretrained.encoder_dims` entry it
#: must equal.
ENCODER_NATIVE_SAVED_KEYS = {
    "model_config.backbone_config.pretrained": {
        "vit_num_heads": "num_heads",
        "vit_mlp_dim": "mlp_dim",
    },
}


def _encoder_native_value(leaf, dim: str, ckpt_dir=None):
    """The ``pretrained`` leaf's encoder's own ``dim`` (see `encoder_dims`)."""
    from pathlib import Path

    from sleap_nn.architectures.pretrained import encoder_dims
    from sleap_nn.config.utils import BACKBONE_CONFIG_FILENAME

    hf_config_path = leaf.get("_hf_config_path")
    if hf_config_path is None and ckpt_dir is not None:
        local = Path(ckpt_dir) / BACKBONE_CONFIG_FILENAME
        if local.is_file():
            hf_config_path = local
    return encoder_dims(
        leaf.get("model_name"),
        revision=leaf.get("revision"),
        hf_config_path=hf_config_path,
    )[dim]


def check_unsupported_keys(
    leaf, where: str, drop: bool = False, quiet: bool = False, ckpt_dir=None
):
    """Accept the :data:`UNSUPPORTED_SAVED_KEYS` of ``where`` when off, refuse them on.

    The :data:`ENCODER_NATIVE_SAVED_KEYS` are also accepted when they equal the
    encoder's own value (read from its config, without weights).

    Args:
        leaf: The config node at ``where`` (``dict``, ``DictConfig`` or attrs
            object), or ``None``.
        where: The node's config path (a key of :data:`UNSUPPORTED_SAVED_KEYS`).
        drop: Also remove the keys found (in place), so the config merges into
            the schema.
        quiet: Do not log the warning for keys found (only refuse).
        ckpt_dir: The model folder the config came from, if any; its
            ``backbone_config.json`` is read for the encoder's own values
            (offline).

    Returns:
        The full paths of the keys found.

    Raises:
        ValueError: If one of them holds anything but its "off" value (or, for
            :data:`ENCODER_NATIVE_SAVED_KEYS`, the encoder's own value).
    """
    from omegaconf import DictConfig, open_dict

    keys = UNSUPPORTED_SAVED_KEYS.get(where, {})
    if leaf is None or not hasattr(leaf, "get") or not keys:
        return []
    natives = ENCODER_NATIVE_SAVED_KEYS.get(where, {})
    found = []
    for key, off in keys.items():
        if key not in leaf:
            continue
        value = leaf.get(key)
        if value != off and key in natives:
            try:
                own = _encoder_native_value(leaf, natives[key], ckpt_dir)
            except Exception as e:  # noqa: BLE001 - re-raised with context
                raise ValueError(
                    f"`{where}.{key}: {value}` must be `{off}` or the encoder's own "
                    f"value, which could not be read ({type(e).__name__}: {e})."
                ) from e
            if own is None:
                # The encoder's config does not determine it (e.g. a gated MLP of
                # an unknown layout): not checked; a mismatch fails at weight load.
                logger.warning(
                    f"`{where}.{key}: {value}`: the encoder's own value could not be "
                    "determined from its config; accepted without checking."
                )
            elif value != own:
                raise ValueError(
                    f"`{where}.{key}: {value}` is not supported by this version of "
                    f"sleap-nn: only `{off}` or the encoder's own value ({own}) are "
                    "(structured pruning of the encoder is not implemented). This "
                    "config was saved by a build with that option; remove the key "
                    "or set it to one of those values."
                )
        elif value != off:
            raise ValueError(
                f"`{where}.{key}: {value}` is not supported by this version of "
                f"sleap-nn (only `{off}`, which turns it off). This config was saved "
                "by a build with that option; remove the key or set it to that value."
            )
        found.append(f"{where}.{key}")
        if drop:
            if isinstance(leaf, DictConfig):
                with open_dict(leaf):
                    leaf.pop(key)
            else:
                leaf.pop(key)
    if found and not quiet:
        logger.warning(
            f"Ignoring {found}: options this version of sleap-nn does not implement, "
            "set to their 'off' value (or to the encoder's own value)."
        )
    return found


def check_unsupported_detr_keys(leaf, quiet: bool = True):
    """Refuse enabled unsupported keys of a ``bbox_detr`` ``detr`` leaf.

    See :func:`check_unsupported_keys`; quiet by default (the loaders warn).
    """
    return check_unsupported_keys(leaf, _DETR_LEAF, quiet=quiet)


def check_unsupported_saved_keys(
    cfg, drop: bool = False, quiet: bool = False, ckpt_dir=None
):
    """:func:`check_unsupported_keys` on every path of a full saved config.

    Args:
        cfg: A full training config (``DictConfig``).
        drop: Remove the keys found (in place).
        quiet: Do not log the warning for keys found (only refuse).
        ckpt_dir: The model folder the config came from, if any (see
            :func:`check_unsupported_keys`).

    Returns:
        The full paths of the keys found.
    """
    from omegaconf import OmegaConf

    found = []
    for where in UNSUPPORTED_SAVED_KEYS:
        node = OmegaConf.select(cfg, where, default=None)
        found += check_unsupported_keys(
            node, where, drop=drop, quiet=quiet, ckpt_dir=ckpt_dir
        )
    return found


def unknown_saved_keys(cfg) -> List[str]:
    """Keys of a saved config's detector / pretrained-backbone sections unknown here.

    Checks ``head_configs.bbox_detr.detr`` (and its ``keypoints``) and
    ``backbone_config.pretrained`` against this version's schema. Inference reads
    saved configs without the schema, so an option this version does not know
    would otherwise be dropped without a word while the saved model relied on it.
    The :data:`UNSUPPORTED_SAVED_KEYS` are not listed (they are checked by
    :func:`check_unsupported_saved_keys`).

    Args:
        cfg: A full saved config (``DictConfig``).

    Returns:
        The full paths of the unknown keys.
    """
    import attrs
    from omegaconf import OmegaConf

    sections = (
        ("model_config.head_configs.bbox_detr.detr", DetrHeadConfig),
        ("model_config.head_configs.bbox_detr.detr.keypoints", DetrKeypointsConfig),
        ("model_config.backbone_config.pretrained", PretrainedConfig),
    )
    unknown = []
    for where, schema in sections:
        node = OmegaConf.select(cfg, where, default=None)
        if node is None or not hasattr(node, "keys"):
            continue
        known = {f.name for f in attrs.fields(schema)}
        known |= set(UNSUPPORTED_SAVED_KEYS.get(where, {}))
        unknown += [f"{where}.{k}" for k in node.keys() if k not in known]
    return unknown


def _objective_option(section: str, options: tuple, many: bool = False):
    """Attrs validator: the value (each entry, if ``many``) must be one of ``options``.

    Raises a ``ValueError`` naming the full config key, instead of attrs' ``in_``
    error, which carries the whole attribute repr.
    """

    def check(instance, attribute, value):
        key = f"head_configs.embedding.embedding.objective.{section}.{attribute.name}"
        if many and not isinstance(value, (list, tuple)):
            raise ValueError(f"{key} must be a list (got {value!r}).")
        for v in value if many else [value]:
            if v not in options:
                raise ValueError(
                    f"{key}={value!r}: {v!r} is not one of {'|'.join(options)}."
                )

    return check


@define
class PositivesConfig:
    """Positive-pair sampling for the embedding objective.

    Attributes:
        scope: Which crops are positives of an anchor. One of
            ``aug_view`` (only the anchor's own augmented views — self-supervised:
            every detection is a sample and its own group, so unlabeled data trains;
            needs two DIFFERENT views, i.e. ``use_augmentations_train`` with some
            augmentation configured, and pairs best with ``sampler.kind='random'``),
            ``tracklet`` (same ``(video, track)`` — video-local identity; cross-video
            pairs are UNKNOWN and excluded from the loss), or ``global_id`` (same
            global identity across all videos: a ``sio.Identity`` when the detection
            carries one, else its track name, which then must be globally consistent
            -- declared by ``data_config.identity.track_names_are_global``).
        aug_views: Number of augmented views of each anchor (always positives).
            Fixed at 2 (the standard two-view contrastive setup the ``training_step``
            implements); any other value is unsupported in P1 and raises a
            ``ValueError`` at model construction rather than being silently ignored.
    """

    scope: str = field(
        default="global_id",
        validator=_objective_option("positives", EMBEDDING_POSITIVE_SCOPES),
    )
    aug_views: int = 2


@define
class NegativesConfig:
    """Negative-pair eligibility for the embedding objective.

    A negative must be a KNOWN-different pair, never merely "not known-positive".

    Attributes:
        sources: List of negative sources. ``in_batch`` = any other crop in the
            batch; ``same_frame`` = crops in the same frame (hard negatives;
            asserts ``detections_deduplicated``). Default is both,
            ``["same_frame", "in_batch"]``.
        exclude_same_track: Drop same-``(video, track)`` pairs from the negatives.
        restrict_same_video: Restrict negatives to same-video pairs. REQUIRED for
            ``scope=tracklet`` (video-local ids): cross-video pairs are unknown and
            must not be used as negatives (avoids false negatives that push the same
            animal apart across videos).
    """

    # A tuple, not `field(factory=...)`: OmegaConf builds this class from its type
    # when merging a partial `negatives:` block and cannot call an attrs Factory.
    # It lands as a list in every config (OmegaConf copies it into a ListConfig).
    sources: List[str] = field(
        default=EMBEDDING_NEGATIVE_SOURCES,
        validator=_objective_option("negatives", EMBEDDING_NEGATIVE_SOURCES, many=True),
    )
    exclude_same_track: bool = True
    restrict_same_video: bool = False


@define
class LossConfig:
    """Contrastive loss for the embedding objective (the loss axis).

    Attributes:
        name: One of ``supcon`` | ``infonce`` | ``triplet``.
        temperature: Softmax temperature for ``supcon`` / ``infonce``.
        margin: Margin for ``triplet``.
    """

    name: str = field(
        default="supcon", validator=_objective_option("loss", EMBEDDING_LOSSES)
    )
    temperature: float = 0.1
    margin: float = 0.2


@define
class SamplerConfig:
    """Group-aware batch sampler that realizes the objective.

    Attributes:
        kind: ``pk`` (P groups x K crops) | ``within_video`` (one video per batch, so
            cross-video pairs never co-occur — the correct video-local sampler; a
            batch holds ``min(P, groups in that video) x K`` crops) |
            ``random`` (aug-view-only / self-supervised).
        groups_per_batch: P — number of groups (identities/tracklets) per batch.
        samples_per_group: K — crops per group per batch. The effective batch size is
            ``P x K`` (``min(P, groups in the video) x K`` for ``within_video``), then
            doubled by two-view aug. The steps in an epoch are counted with that size,
            so an epoch is one pass over the crops.
    """

    kind: str = field(
        default="pk", validator=_objective_option("sampler", EMBEDDING_SAMPLER_KINDS)
    )
    groups_per_batch: int = field(default=8, validator=validators.ge(1))
    samples_per_group: int = field(default=16, validator=validators.ge(1))


@define
class ObjectiveConfig:
    """Pluggable training objective = positives x negatives x loss.

    The sampler composes the batch, a mask-builder turns each item's
    ``(video, frame, group, item_id)`` into ``(pos_mask, neg_mask)``, and the loss
    consumes ``(embeddings, pos_mask, neg_mask)``.

    Attributes:
        positives: Positive-pair sampling config.
        negatives: Negative-pair eligibility config.
        loss: Contrastive loss config.
        sampler: Group-aware batch sampler config.
        use_projection: Add a train-only projection head (discarded at inference)
            for ``supcon`` / ``infonce``.
        projection_dim: Width of the projection head.
    """

    # Nested configs default to None (idiomatic for OmegaConf merge from a plain dict;
    # `field(factory=...)` defaults break structured-schema instantiation). The string
    # factory + the LightningModule fill them with defaults when absent.
    positives: Optional[PositivesConfig] = None
    negatives: Optional[NegativesConfig] = None
    loss: Optional[LossConfig] = None
    sampler: Optional[SamplerConfig] = None
    use_projection: bool = True
    projection_dim: int = 128


def resolve_embedding_objective(objective) -> ObjectiveConfig:
    """Return the embedding objective with every sub-config filled in and validated.

    The single reading of ``head_configs.embedding.embedding.objective`` shared by
    the ``EmbeddingLightningModule``, the identity validator and the batch sampler, so
    they cannot disagree about a default (``negatives.sources`` defaulting to ``None``
    once meant "both sources" to one reader and "no negatives" to another). The
    defaults are the attrs defaults above.

    Args:
        objective: The ``objective`` node: a ``DictConfig``, a plain ``dict``, an
            ``ObjectiveConfig``, or ``None`` (all defaults). Absent or ``None``
            sub-configs and fields take their defaults.

    Returns:
        A fully-populated ``ObjectiveConfig``.

    Raises:
        ValueError: If a field has an unknown value (e.g. a misspelled
            ``positives.scope``, ``negatives.sources`` entry, ``loss.name`` or
            ``sampler.kind``) or the node has an unknown key.
    """
    from omegaconf import DictConfig, OmegaConf

    if isinstance(objective, ObjectiveConfig):
        objective = asdict(objective)
    elif isinstance(objective, DictConfig):
        objective = OmegaConf.to_container(objective, resolve=True)
    objective = dict(objective or {})

    def build(cls, value):
        if value is None:
            return cls()
        if not isinstance(value, dict):
            value = asdict(value)
        return cls(**{k: v for k, v in value.items() if v is not None})

    negatives = objective.pop("negatives", None)
    if isinstance(negatives, dict):
        # A config saved before the removal still carries the removed keys.
        negatives = {
            k: v
            for k, v in negatives.items()
            if k not in REMOVED_EMBEDDING_NEGATIVES_KEYS
        }
    try:
        return ObjectiveConfig(
            positives=build(PositivesConfig, objective.pop("positives", None)),
            negatives=build(NegativesConfig, negatives),
            loss=build(LossConfig, objective.pop("loss", None)),
            sampler=build(SamplerConfig, objective.pop("sampler", None)),
            **{k: v for k, v in objective.items() if v is not None},
        )
    except (TypeError, ValueError) as e:
        message = str(e)
        if not message.startswith("head_configs."):  # not already a named key
            message = f"Invalid head_configs.embedding.embedding.objective: {message}"
        raise ValueError(message) from e


@define
class EmbeddingHeadConfig:
    """Configuration for the embedding head (the adapter on a pooled encoder feature).

    Shape mirrors ``ClassVectorsConfig``: ``[pool] -> Flatten -> N x (Linear+ReLU) ->
    Linear(embedding_dim) -> [L2Norm]``. The training objective is nested here.

    Attributes:
        embedding_dim: Output embedding dimensionality.
        num_fc_layers: Number of FC layers before the embedding output.
        num_fc_units: Units in the pre-embedding FC layers.
        pool: Pooling over the encoder feature map. One of ``gem`` (generalized-mean,
            learnable exponent), ``max``, ``avg``, or ``None`` (default) for the
            backbone's default, resolved at training setup and written into the
            saved config: ``avg`` for a FROZEN ``pretrained`` encoder
            (``pretrained.freeze`` or ``freeze_backbone``), ``gem`` otherwise. GeM
            pools only the positive part of each channel, and a frozen pretrained
            encoder's LayerNorm output is about half negative: on the gerbil re-ID
            set avg beat GeM by +0.04 val rank-1 on frozen DINOv2 and ConvNeXtV2
            (8 seeds each, p < 0.02) and tied when the encoder was fine-tuned (see
            ``sleap_nn.architectures.heads.default_embedding_pool``). Configs saved
            before this default existed carry an explicit ``gem`` and are
            unchanged.
        normalize: L2-normalize the embedding (applied identically train + inference).
        output_stride: Stride of the pooled feature. Should equal the backbone
            ``max_stride`` so the decoder is empty and the head taps ``middle_output``.
        freeze_backbone: (bool) Freeze the backbone's PRETRAINED ENCODER and train
            only what sits on top of it. The encoder is the part pretrained weights
            load into: the HuggingFace model of a ``pretrained`` backbone (the same
            thing ``backbone_config.pretrained.freeze`` freezes), the ImageNet
            encoder of a native ``convnext`` / ``swint`` with
            ``pre_trained_weights``, the stem + encoder blocks of a ``unet``. The
            frozen encoder gets no gradient AND stays in eval mode for the whole run,
            so BatchNorm keeps its pretrained running statistics and dropout /
            stochastic depth are off. Everything else stays trainable: the randomly
            initialized middle blocks of a native ``convnext`` / ``swint``, any
            decoder, the embedding head and the train-only projection head. Setting
            it without pretrained weights (no ``pretrained.weights``, no
            ``pre_trained_weights``, no ``model_config.pretrained_backbone_weights``)
            logs a warning: the encoder would then stay at its random
            initialization. Default is False.
        anchor_part: (str) Node name used to center the re-ID crop. ``None``
            (default) centers on the mean of each instance's visible nodes.
        centroid_method: (str) How the crop center is derived from the instance's
            points, spelled as in ``sio.Instance.to_centroid``:
            ``"center_of_mass"`` (mean of visible nodes), ``"bbox_center"``
            (midpoint of the visible nodes' bounding box), ``"geometric_median"``
            (Weiszfeld median — the least affected by a MISLOCALIZED node; measured
            on real pose data, one node off by a body length moves it ~1.7x less
            than the mean and ~5x less than the bbox midpoint. Not more stable
            than the mean under node dropout), or ``"anchor"``
            (the ``anchor_part`` node). ``None`` (default) infers it: ``"anchor"``
            when ``anchor_part`` is set, else ``"center_of_mass"`` — i.e. exactly
            the historical behavior, so existing configs are unchanged. Setting
            both ``anchor_part`` and a non-anchor ``centroid_method`` is an error
            (they name different centroids); use ``centroid_fallback`` for that.
            Only used in the pose detection mode — a mask-driven embedding dataset
            crops on the mask's own center of mass. Default is None.
        detection_mode: (str) The detection carrier the model crops: ``"pose"``
            (``lf.instances``, crop on the pose centroid) or ``"mask"`` (``lf.masks``,
            crop on the mask center, carrying the mask for ``burn_in``). ``None``
            (default) lets training pick: ``"mask"`` under
            ``data_config.preprocessing.burn_in``, else the carrier holding more
            training samples (ties go to masks). Training WRITES the carrier it used
            here, and inference embeds that carrier whenever a file holds it -- a
            top-down segmentation output holds both. Set it to force a carrier.
        centroid_fallback: (str) The reduce method used when ``anchor_part`` is
            configured but that node is not visible: ``"center_of_mass"``
            (default), ``"bbox_center"`` or ``"geometric_median"``. Only
            meaningful for the anchor method. Unlike ``sio``'s ``fallback=None``,
            sleap-nn always falls back rather than emitting a NaN centroid.
            Default is None (= ``"center_of_mass"``).
        objective: The pluggable training objective (positives x negatives x loss).
    """

    embedding_dim: int = 128
    num_fc_layers: int = 1
    num_fc_units: int = 256
    pool: Optional[str] = None
    normalize: bool = True
    output_stride: int = 32
    freeze_backbone: bool = False
    anchor_part: Optional[str] = None
    centroid_method: Optional[str] = None
    centroid_fallback: Optional[str] = None
    detection_mode: Optional[str] = field(
        default=None, validator=validators.optional(validators.in_(("pose", "mask")))
    )
    objective: Optional[ObjectiveConfig] = None


@define
class EmbeddingConfig:
    """Head config for the ``embedding`` (crop -> vector, re-ID) model type.

    A single pooled-encoder head producing a per-instance embedding vector. Wraps
    one leaf head config (mirrors ``CenteredInstanceSegmentationConfig``).
    """

    embedding: Optional[EmbeddingHeadConfig] = None


# ---------------------------------------------------------------------------
# Bounding-box detection head configs (the `bbox_*` model family). The detection
# styles share one data pipeline (`sleap_nn.data.bboxes`), one output type
# (`sio.PredictedBoundingBox` on `LabeledFrame.bboxes`) and one COCO-style eval
# (`match_method="bbox"`); they differ only in their heads, targets and decoder.
# ---------------------------------------------------------------------------
BBOX_MODEL_TYPES = ("bbox_centernet", "bbox_ssd", "bbox_detr")

# Class name given to boxes that carry no `sio.Category`.
DEFAULT_BBOX_CATEGORY = "object"


@define
class BBoxCenterHeadConfig:
    """Center-heatmap head of a ``bbox_centernet`` model.

    One sigmoid heatmap channel per category with a Gaussian peak at each box
    center (CenterNet, Zhou et al. 2019), trained with the penalty-reduced pixelwise
    focal loss of CornerNet/CenterNet.

    Attributes:
        categories: (List[str]) Ordered class names; one heatmap channel per entry.
            ``None`` (default) is filled in at training setup from the categories of
            the training boxes, in first-seen order; boxes without a category belong
            to the single class ``"object"``.
        sigma: (float) Fixed Gaussian sigma in input pixels. ``None`` (default) uses
            CenterNet's size-adaptive radius instead: the largest radius at which a
            box whose corners move by that much still has IoU >= ``min_overlap``
            with the GT box, and ``sigma = (2 * radius + 1) / 6``.
        min_overlap: (float) IoU used by the size-adaptive radius. *Default*: ``0.7``.
        output_stride: (int) Stride of the heatmap relative to the input image.
            Must equal the ``size`` and ``offset`` strides. *Default*: ``4``.
        loss_weight: (float) Weight of the heatmap focal loss. *Default*: ``1.0``.
        focal_alpha: (float) Focal exponent on the prediction error. *Default*:
            ``2.0``.
        focal_beta: (float) Exponent of the penalty reduction around GT peaks.
            *Default*: ``4.0``.
    """

    categories: Optional[List[str]] = None
    sigma: Optional[float] = None
    min_overlap: float = 0.7
    output_stride: int = 4
    loss_weight: float = 1.0
    focal_alpha: float = 2.0
    focal_beta: float = 4.0


@define
class BBoxSizeHeadConfig:
    """Box-size regression head of a ``bbox_centernet`` model.

    Two channels (width, height) regressed at each box's center cell, in units of
    output-grid cells, with an L1 loss masked to center cells.

    Attributes:
        output_stride: (int) Must equal the center head's stride. *Default*: ``4``.
        loss_weight: (float) Weight of the size L1 loss. *Default*: ``0.1``
            (CenterNet's value; sizes are large numbers next to the focal loss).
    """

    output_stride: int = 4
    loss_weight: float = 0.1


@define
class BBoxOffsetHeadConfig:
    """Sub-cell center offset head of a ``bbox_centernet`` model.

    Two channels recovering the center's position inside its output-grid cell,
    i.e. the quantization error of the stride, with an L1 loss masked to center
    cells.

    Attributes:
        output_stride: (int) Must equal the center head's stride. *Default*: ``4``.
        loss_weight: (float) Weight of the offset L1 loss. *Default*: ``1.0``.
    """

    output_stride: int = 4
    loss_weight: float = 1.0


@define
class BBoxCenterNetConfig:
    """Head config for the ``bbox_centernet`` (CenterNet-style) model type.

    A whole-frame, anchor-free detector: a center heatmap plus per-center size and
    offset regression. Decoding takes the heatmap's local maxima as detections and
    reads each one's box from the size/offset maps (no anchors, no grouping).
    """

    center: Optional[BBoxCenterHeadConfig] = None
    size: Optional[BBoxSizeHeadConfig] = None
    offset: Optional[BBoxOffsetHeadConfig] = None


@define
class SSDHeadConfig:
    """Multi-scale anchor head of a ``bbox_ssd`` (SSD-style) model.

    Binds to ``num_levels`` feature maps of the backbone at strides
    ``output_stride * 2**i`` (the decoder's top-down path is the feature pyramid;
    the bottleneck supplies the deepest level). Each level runs a small conv tower
    and predicts, for each of its anchors, ``len(categories) + 1`` class logits
    (index 0 is background) and 4 box deltas in SSD's ``(cx, cy, w, h)`` encoding.
    Training matches anchors to boxes by IoU and uses softmax cross-entropy with
    hard negative mining plus smooth-L1 on the positives (Liu et al. 2016).

    Attributes:
        categories: (List[str]) Ordered class names (background excluded). ``None``
            (default) is filled in at training setup, as for ``bbox_centernet``.
        output_stride: (int) Stride of the finest pyramid level. *Default*: ``8``.
        num_levels: (int) Number of pyramid levels. The deepest one,
            ``output_stride * 2**(num_levels - 1)``, must not exceed the backbone's
            ``max_stride`` (it is raised to fit, as for any head stride). *Default*:
            ``3``.
        anchor_sizes: (List[float]) Base anchor size (sqrt of the area, in input
            pixels) per level, finest first. ``None`` (default) sizes them at
            training setup from the training boxes: geometrically spaced between the
            5th and 95th percentile of ``sqrt(w * h)``. The resolved sizes are
            written into the saved config so inference uses the same anchors.
        anchor_scales: (List[float]) Multipliers on each level's base size.
            *Default*: ``(1.0, 1.26, 1.587)`` (``2 ** (0, 1/3, 2/3)``).
        aspect_ratios: (List[float]) Anchor ``h / w`` ratios. *Default*:
            ``(0.5, 1.0, 2.0)``.
        pos_iou_threshold: (float) An anchor with IoU >= this with some box is a
            positive for it. Each box's best anchor is always a positive too.
            *Default*: ``0.5``.
        neg_iou_threshold: (float) Anchors whose best IoU is below this are
            background; those in between are ignored. *Default*: ``0.4``.
        neg_pos_ratio: (float) Hard negative mining keeps this many of the
            highest-loss background anchors per positive. *Default*: ``3.0``.
        box_variances: (List[float]) SSD's ``(cx, cy, w, h)`` encoding variances.
            *Default*: ``(0.1, 0.1, 0.2, 0.2)``.
        head_channels: (int) Channels of each level's conv tower. *Default*:
            ``128``.
        head_convs: (int) 3x3 conv + ReLU layers in each level's tower before the
            predictors. *Default*: ``1``.
        loss_weight: (float) Weight of the box regression loss relative to the
            classification loss. *Default*: ``1.0``.
    """

    categories: Optional[List[str]] = None
    output_stride: int = 8
    num_levels: int = field(default=3, validator=validators.ge(1))
    anchor_sizes: Optional[List[float]] = None
    # Tuples, not `field(factory=...)`: OmegaConf cannot call an attrs Factory when
    # it builds this class from its type (see `NegativesConfig.sources`).
    anchor_scales: List[float] = (1.0, 1.26, 1.587)
    aspect_ratios: List[float] = (0.5, 1.0, 2.0)
    pos_iou_threshold: float = 0.5
    neg_iou_threshold: float = 0.4
    neg_pos_ratio: float = 3.0
    box_variances: List[float] = (0.1, 0.1, 0.2, 0.2)
    head_channels: int = 128
    head_convs: int = 1
    loss_weight: float = 1.0


def ssd_level_strides(ssd_config) -> List[int]:
    """Pyramid level strides of an ``SSDHeadConfig`` (or its DictConfig), finest first."""
    return [
        int(ssd_config.output_stride) * 2**i for i in range(int(ssd_config.num_levels))
    ]


@define
class BBoxSSDConfig:
    """Head config for the ``bbox_ssd`` (SSD-style, anchor-based) model type.

    Wraps the single multi-scale ``ssd`` leaf (mirrors ``SemanticSegmentationConfig``).
    """

    ssd: Optional[SSDHeadConfig] = None


@define
class DetrKeypointsConfig:
    """Keypoints per query of a ``bbox_detr`` model (experimental).

    With this section set, the detector predicts boxes and poses in one pass: each
    decoder query also regresses ``K`` keypoints as offsets from its predicted box
    center in units of the box's width and height, and ``K`` visibility logits, from
    the query embedding (box-relative keypoint queries as in ED-Pose, Yang et al.
    2023, and the keypoint heads of PETR, Shi et al. 2022). Hungarian matching stays
    on boxes; each matched query gets an L1 loss on its located points (normalized
    by the target box size) and a binary cross-entropy visibility loss (target:
    the point is labelled with a location in the input), both weighted by the
    per-node weights of partial labels and averaged over the summed weights. Boxes
    without a linked pose instance train boxes only. Prediction writes one instance
    per query (its best category) on the model's skeleton, linked to its box. Not
    exportable to ONNX/TensorRT.

    Attributes:
        part_names: (List[str]) Nodes to predict, matched by name in every training
            file (a node a file does not have is unlabeled there). ``None``
            (default) takes the nodes of the first training file's skeleton. The
            model's skeleton is these nodes with every edge and symmetry the files
            have between them.
        loss_weight: (float) Weight of the keypoint L1 loss. *Default*: ``5.0``.
        visibility_loss_weight: (float) Weight of the visibility loss.
            *Default*: ``1.0``.
        visibility_threshold: (float) At prediction, a point whose visibility
            probability is below this is written as missing. *Default*: ``0.5``.
        set_cost_kpt: (float) Experimental. Matcher weight of a keypoint cost: the
            mean over the target's labelled, visible points of the L1 distance to
            the query's point, divided by the target box size (0 for targets with
            no such point). ``0`` keeps matching on boxes only. *Default*: ``0.0``.
        kpt_warmup_epochs: (int) Experimental. For this many epochs, the
            keypoint matching cost (``set_cost_kpt``) and the keypoint-aware
            class targets (``ksvf_weight``, ``kpt_centerness_weight``) are off.
            The switch applies to validation too, so ``val/loss`` steps when
            the warmup ends. *Default*: ``0``.
        ksvf_weight: (float) Experimental. Keypoint-similarity varifocal target
            (KSVF, DETRPose): the class loss's soft target of a matched query with
            labelled points becomes ``(1 - w) * IoU + w * OKS`` (OKS of its points
            with a single ``ksvf_oks_sigma``, scaled by the target box area)
            instead of RF-DETR's IoU-aware target. ``0`` disables it.
            *Default*: ``0.0``.
        ksvf_oks_sigma: (float) Per-point sigma of the KSVF OKS. *Default*:
            ``0.10``.
        kpt_centerness_weight: (float) Experimental. Like ``ksvf_weight``, with
            ``exp(-d^2 / 2)`` instead of OKS, ``d`` the distance from the
            predicted box center to the centroid of the target's labelled points
            in units of half the box size. When both are on, their weights are
            scaled down to sum to at most 0.9. ``0`` disables it. *Default*:
            ``0.0``.
        unmatched_vis_weight: (float) Experimental, training only. Weight of a
            focal "not visible" loss on the keypoints of queries matched to no
            target (``loss_keypoint_vis_neg``; with denoising, also on the hard
            negatives). When ``> 0``, the visibility bias also starts at prior
            0.05. ``0`` disables it. *Default*: ``0.0``.
        pose_lqe: (bool) Experimental. Refine each point's visibility logit from
            the memory sampled at the predicted point (Pose-LQE, DETRPose; module
            ``pose_lqe``, zero-initialized). Runs at inference too. *Default*:
            ``False``.
    """

    part_names: Optional[List[str]] = None
    loss_weight: float = field(default=5.0, validator=validators.ge(0))
    visibility_loss_weight: float = field(default=1.0, validator=validators.ge(0))
    visibility_threshold: float = field(
        default=0.5, validator=[validators.ge(0), validators.le(1)]
    )
    set_cost_kpt: float = field(default=0.0, validator=validators.ge(0))
    kpt_warmup_epochs: int = field(default=0, validator=validators.ge(0))
    ksvf_weight: float = field(
        default=0.0, validator=[validators.ge(0), validators.le(1)]
    )
    ksvf_oks_sigma: float = field(default=0.10, validator=validators.gt(0))
    kpt_centerness_weight: float = field(
        default=0.0, validator=[validators.ge(0), validators.le(1)]
    )
    unmatched_vis_weight: float = field(default=0.0, validator=validators.ge(0))
    pose_lqe: bool = False


#: Config keys that are left out of a saved config while they are unset, so a
#: config that does not use them saves exactly as before they existed.
UNSET_KEYS_NOT_SAVED = ("model_config.head_configs.bbox_detr.detr.keypoints",)

#: Config keys holding secrets/credentials that must never be persisted to disk,
#: logged, or embedded into exported artifacts. Any non-empty value (including
#: unresolved OmegaConf interpolations) is scrubbed to ``""``.
SECRET_KEYS_SCRUBBED = ("trainer_config.wandb.api_key",)


def _is_non_empty_secret(cfg, parent: str, key: str) -> bool:
    """Return True if ``parent.key`` holds a non-empty value or interpolation."""
    from omegaconf import OmegaConf

    node = OmegaConf.select(cfg, parent, default=None)
    if node is None or key not in node:
        return False
    if OmegaConf.is_config(node) and OmegaConf.is_interpolation(node, key):
        return True
    val = node[key]
    return val is not None and val != ""


def config_to_save(cfg):
    """Return ``cfg`` safe for saving, logging, or embedding.

    Drops unset keys in :data:`UNSET_KEYS_NOT_SAVED` and unconditionally scrubs
    non-empty values (including unresolved interpolations) of
    :data:`SECRET_KEYS_SCRUBBED` to ``""``, without mutating ``cfg``.

    Returns ``cfg`` itself when nothing needs to be dropped or scrubbed;
    otherwise a plain (schema-free) copy. Loading the saved file through the
    schema fills unset keys in again with their defaults.
    """
    from omegaconf import OmegaConf

    drop = []
    for path in UNSET_KEYS_NOT_SAVED:
        parent, key = path.rsplit(".", 1)
        node = OmegaConf.select(cfg, parent, default=None)
        if (
            node is not None
            and key in node
            and not (
                OmegaConf.is_config(node) and OmegaConf.is_interpolation(node, key)
            )
            and node[key] is None
        ):
            drop.append((parent, key))

    scrub = []
    for path in SECRET_KEYS_SCRUBBED:
        parent, key = path.rsplit(".", 1)
        if _is_non_empty_secret(cfg, parent, key):
            scrub.append((parent, key))

    if not drop and not scrub:
        return cfg
    plain = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    for parent, key in drop:
        del OmegaConf.select(plain, parent)[key]
    for parent, key in scrub:
        OmegaConf.select(plain, parent)[key] = ""
    return plain


def _scrub_secret_keys_in_mapping(data) -> bool:
    """In-place scrub :data:`SECRET_KEYS_SCRUBBED` in a plain nested dict.

    Returns True if any key was modified.
    """
    if not isinstance(data, dict):
        return False
    changed = False
    for path in SECRET_KEYS_SCRUBBED:
        parts = path.split(".")
        cur = data
        for part in parts[:-1]:
            if not isinstance(cur, dict) or part not in cur:
                cur = None
                break
            cur = cur[part]
        leaf = parts[-1]
        if isinstance(cur, dict) and leaf in cur:
            val = cur[leaf]
            if val is not None and val != "":
                cur[leaf] = ""
                changed = True
    return changed


def scrub_config_secrets_text(text: str) -> str:
    """Scrub :data:`SECRET_KEYS_SCRUBBED` from serialized YAML/JSON config text.

    Handles single training configs (YAML or JSON) as well as multi-stage JSON
    bundles mapping stage names to serialized YAML strings (as embedded in
    combined top-down ONNX models). Returns ``text`` unchanged when no secret
    key holds a non-empty value, preserving exact formatting and file hashes.
    """
    import json
    import yaml

    if not text:
        return text

    # Check JSON first (multi-stage bundles like {"centroid": "<yaml>", ...}
    # or legacy training_config.json).
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            changed = _scrub_secret_keys_in_mapping(obj)
            for k, v in list(obj.items()):
                if isinstance(v, str) and v:
                    scrubbed_v = scrub_config_secrets_text(v)
                    if scrubbed_v != v:
                        obj[k] = scrubbed_v
                        changed = True
            return json.dumps(obj) if changed else text

    try:
        parsed = yaml.safe_load(text)
    except Exception:
        return text
    if not _scrub_secret_keys_in_mapping(parsed):
        return text
    return yaml.safe_dump(parsed, sort_keys=False)


@define
class DetrHeadConfig:
    """Detector of a ``bbox_detr`` (RF-DETR-style set prediction) model.

    Everything after the backbone: a projector from the backbone's tapped token
    maps to one ``hidden_dim`` map, two-stage proposals (every token proposes a
    box; the top ``num_queries`` seed the queries), a deformable-attention decoder
    and shared class/box heads, trained with Hungarian matching and the RF-DETR set
    loss (``sleap_nn.training.detr``). Defaults are RF-DETR's.

    Attributes:
        categories: (List[str]) Ordered class names. ``None`` (default) is filled
            in at training setup, as for ``bbox_centernet``. The class head has
            ``len(categories) + 1`` sigmoid logits (the last is never a positive).
        output_stride: (int) Stride of the backbone's token maps (the patch size).
            *Default*: ``16``.
        hidden_dim: (int) Width of the projected map and the queries.
            *Default*: ``256``.
        num_queries: (int) Queries per group; at inference, the candidates per
            image that ``num_select`` picks from. *Default*: ``300``.
        group_detr: (int) Query groups in training (Group DETR); inference uses
            one. *Default*: ``13``.
        dec_layers: (int) Decoder layers. *Default*: ``3``.
        sa_nheads: (int) Decoder self-attention heads. *Default*: ``8``.
        ca_nheads: (int) Decoder deformable cross-attention heads. *Default*:
            ``16``.
        dec_n_points: (int) Sampling points per cross-attention head.
            *Default*: ``2``.
        dim_feedforward: (int) Decoder FFN width. *Default*: ``2048``.
        dropout: (float) Decoder dropout. *Default*: ``0.0``.
        c2f_num_blocks: (int) Bottlenecks in the projector's C2f block.
            *Default*: ``3``.
        c2f_expansion: (float) C2f hidden width as a fraction of ``hidden_dim``.
            *Default*: ``0.5``.
        num_select: (int) Detections kept per image by the set decoder (top-K over
            queries x classes). *Default*: ``300``.
        cls_loss_coef: (float) Weight of the IoU-aware BCE class loss.
            *Default*: ``1.0``.
        bbox_loss_coef: (float) Weight of the L1 box loss. *Default*: ``5.0``.
        giou_loss_coef: (float) Weight of the GIoU loss. *Default*: ``2.0``.
        set_cost_class: (float) Matcher weight of the focal class cost.
            *Default*: ``2.0``.
        set_cost_bbox: (float) Matcher weight of the L1 box cost. *Default*:
            ``5.0``.
        set_cost_giou: (float) Matcher weight of the GIoU cost. *Default*: ``2.0``.
        focal_alpha: (float) Alpha of the matcher's focal cost and of the IA-BCE
            soft target. *Default*: ``0.25``.
        focal_gamma: (float) Gamma of the matcher's focal cost and of the IA-BCE
            negative weight. *Default*: ``2.0``.
        lr_component_decay: (float) RF-DETR's ``lr_component_decay``: the decoder
            trains at ``lr * lr_component_decay`` and the backbone at
            ``lr * encoder_lr_scale * lr_component_decay ** 2`` (times its layer
            decay); everything else (projector, proposals, queries, heads) at
            ``lr``. *Default*: ``0.7``.
        keypoints: (DetrKeypointsConfig) Experimental: also predict keypoints per
            query, boxes and poses in one pass (see `DetrKeypointsConfig`).
            ``None`` (default): a box detector only. Left out of the saved config
            while unset. *Default*: ``None``.
        dn_enabled: (bool) Experimental, training only. Denoising queries
            (DN-DETR / DINO, with keypoint cues and hard negatives as in
            DETRPose): noised copies of the targets decoded in a separate pass
            with known matches, plus shifted / merged-neighbour boxes supervised
            as background. Adds ``dn_label_embed`` (and, with keypoints,
            ``dn_pose_embed``); no inference cost. *Default*: ``False``.
        dn_num_groups: (int) Denoising groups per batch. *Default*: ``5``.
        dn_max_queries: (int) Most denoising queries per image (fewer groups
            when needed). *Default*: ``100``.
        dn_box_noise_scale: (float) Box jitter of positive denoising queries, as a
            fraction of the box size. *Default*: ``0.4``.
        dn_kpt_noise_scale: (float) Keypoint jitter of positive denoising
            queries, in box-relative units. *Default*: ``0.25``.
        dn_label_noise_ratio: (float) Fraction of positive denoising queries with
            a random label. *Default*: ``0.25``.
        dn_loss_weight: (float) Multiplies the matching loss weights for the
            denoising losses (``loss_dn_*``). *Default*: ``1.0``.
        dca_gate: (bool) Experimental. Fuse each decoder query with its
            cross-attention output by a learned softmax gate (``DCAGate``,
            zero-initialized to an equal mix) instead of a residual sum.
            *Default*: ``False``.
        repulsion_loss_coef: (float) Experimental. Weight of a repulsion loss
            between queries matched to different targets in the same image and
            query group: penalizes predicted centers closer than
            ``min(r_i + r_j, 0.9 * d_ij)`` (``r = repulsion_margin_scale / 2`` x
            the box's shorter side, ``d_ij`` the targets' center distance) and
            predicted IoU above ``max(IoU_targets + 0.1, 0.5)``. ``0`` disables
            it. *Default*: ``0.0``.
        repulsion_margin_scale: (float) Scale of the repulsion radius.
            *Default*: ``0.55``.
        nwd_loss_coef: (float) Experimental. Weight of a normalized Wasserstein
            distance box loss (``1 - exp(-W2 / nwd_constant)`` with boxes as 2-D
            Gaussians), which stays informative for small boxes. ``0`` disables
            it. *Default*: ``0.0``.
        nwd_constant: (float) Normalizing constant of the NWD loss, in
            normalized box units. *Default*: ``0.035``.
        iter_box_refine: (bool) Refine the decoder's reference boxes layer by
            layer with the shared box head (Deformable DETR / DINO) instead of
            attending every layer around the same boxes (RF-DETR's default). No
            parameters, but it changes the decoder's outputs, so a model must
            run with the value it was trained with. *Default*: ``False``.
        ugs_box_weight_max: (float) Experimental. Upweight the L1, GIoU (and NWD)
            box losses of small targets by ``(0.01 / area) ** 0.25`` (area in
            normalized units), clipped to ``[1, ugs_box_weight_max]``. ``1``
            disables it. *Default*: ``1.0``.
    """

    categories: Optional[List[str]] = None
    output_stride: int = 16
    hidden_dim: int = 256
    num_queries: int = 300
    group_detr: int = field(default=13, validator=validators.ge(1))
    dec_layers: int = field(default=3, validator=validators.ge(1))
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    dim_feedforward: int = 2048
    dropout: float = 0.0
    c2f_num_blocks: int = 3
    c2f_expansion: float = 0.5
    num_select: int = 300
    cls_loss_coef: float = 1.0
    bbox_loss_coef: float = 5.0
    giou_loss_coef: float = 2.0
    set_cost_class: float = 2.0
    set_cost_bbox: float = 5.0
    set_cost_giou: float = 2.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    lr_component_decay: float = field(
        default=0.7, validator=[validators.gt(0), validators.le(1)]
    )
    keypoints: Optional[DetrKeypointsConfig] = None
    dn_enabled: bool = False
    dn_num_groups: int = field(default=5, validator=validators.ge(1))
    dn_max_queries: int = field(default=100, validator=validators.ge(2))
    dn_box_noise_scale: float = field(default=0.4, validator=validators.ge(0))
    dn_kpt_noise_scale: float = field(default=0.25, validator=validators.ge(0))
    dn_label_noise_ratio: float = field(
        default=0.25, validator=[validators.ge(0), validators.le(1)]
    )
    dn_loss_weight: float = field(default=1.0, validator=validators.ge(0))
    dca_gate: bool = False
    repulsion_loss_coef: float = field(default=0.0, validator=validators.ge(0))
    repulsion_margin_scale: float = field(default=0.55, validator=validators.gt(0))
    nwd_loss_coef: float = field(default=0.0, validator=validators.ge(0))
    nwd_constant: float = field(default=0.035, validator=validators.gt(0))
    ugs_box_weight_max: float = field(default=1.0, validator=validators.ge(1.0))
    iter_box_refine: bool = False


@define
class BBoxDetrConfig:
    """Head config for the ``bbox_detr`` (RF-DETR-style, set prediction) model type.

    Wraps the single ``detr`` leaf (mirrors ``BBoxSSDConfig``).
    """

    detr: Optional[DetrHeadConfig] = None


@oneof
@define
class HeadConfig:
    """Configurations related to the model output head type.

    Only one attribute of this class can be set, which defines the model output type.

    Attributes:
        single_instance: An instance of `SingleInstanceConfmapsHeadConfig`.
        centroid: An instance of `CentroidsHeadConfig`.
        centered_instance: An instance of `CenteredInstanceConfmapsHeadConfig`.
        bottomup: An instance of `BottomUpConfig`.
        multi_class_bottomup: An instance of `BottomUpMultiClassConfig`.
        multi_class_topdown: An instance of `TopDownCenteredInstanceMultiClassConfig`.
        bottomup_segmentation: An instance of `BottomUpSegmentationConfig`.
        centered_instance_segmentation: An instance of
            `CenteredInstanceSegmentationConfig`.
        semantic_segmentation: An instance of `SemanticSegmentationConfig`.
        embedding: An instance of `EmbeddingConfig`.
        bbox_centernet: An instance of `BBoxCenterNetConfig`.
        bbox_ssd: An instance of `BBoxSSDConfig`.
        bbox_detr: An instance of `BBoxDetrConfig`.
    """

    single_instance: Optional[SingleInstanceConfig] = None
    centroid: Optional[CentroidConfig] = None
    centered_instance: Optional[CenteredInstanceConfig] = None
    bottomup: Optional[BottomUpConfig] = None
    multi_class_bottomup: Optional[BottomUpMultiClassConfig] = None
    multi_class_topdown: Optional[TopDownCenteredInstanceMultiClassConfig] = None
    bottomup_segmentation: Optional[BottomUpSegmentationConfig] = None
    centered_instance_segmentation: Optional[CenteredInstanceSegmentationConfig] = None
    semantic_segmentation: Optional[SemanticSegmentationConfig] = None
    embedding: Optional[EmbeddingConfig] = None
    centered_volume: Optional[CenteredVolumeConfig] = None
    bbox_centernet: Optional[BBoxCenterNetConfig] = None
    bbox_ssd: Optional[BBoxSSDConfig] = None
    bbox_detr: Optional[BBoxDetrConfig] = None


@define
class PretrainedConfig:
    """Configuration for an external pretrained backbone (HuggingFace).

    Reuses an external pretrained image encoder from the HuggingFace Hub as the
    model backbone: hierarchical encoders (ConvNeXtV2, ResNet, Swinv2, DINOv3
    ConvNeXt, ...) via `transformers` `AutoBackbone`, and plain ViTs (DINOv2/v3,
    CLIP, SigLIP, MAE, ...) via `AutoModel` hidden states; ``timm/...`` ids load
    through transformers' `TimmWrapperModel`. See
    ``sleap_nn.architectures.pretrained.PretrainedBackbone`` for the three
    integration surfaces (hierarchical decoder, encoder-only pooled, plain ViT +
    pyramid neck + decoder).

    Attributes:
        source: (str) Backbone source. Only ``"hf"`` (HuggingFace `transformers`)
            is currently supported. *Default*: ``"hf"``.
        model_name: (str) HuggingFace model id, e.g.
            ``"facebook/convnextv2-nano-22k-224"``, ``"microsoft/resnet-50"``,
            ``"facebook/dinov2-with-registers-base"``.
        weights: (bool) If ``True``, download and load the pretrained weights; if
            ``False``, build the architecture with random init from the model
            config (no network) — useful for tests and cold-start training.
            *Default*: ``True``.
        mode: (str) One of ``"auto"``, ``"decoder"`` (Case A: hierarchical encoder
            + sleap decoder; Case C for a plain ViT: pyramid neck + decoder),
            ``"encoder"`` (Case B: encoder-only pooled bottleneck for
            class-vectors/embedding heads). ``"auto"`` picks the decoder whenever
            the model has a spatial head. *Default*: ``"auto"``.
        freeze: (bool) If ``True``, freeze the pretrained encoder (feature
            extraction; only the decoder/head train). *Default*: ``False``.
        revision: (str) Optional HuggingFace revision (commit sha / tag) to pin for
            reproducibility. *Default*: ``None``.
        normalize: (bool) If ``True``, apply model-specific per-channel mean/std
            normalization inside the backbone forward (the data pipeline only
            rescales to ``[0, 1]``). *Default*: ``True``.
        image_mean: (List[float]) Optional explicit per-channel mean (length 3). If
            ``None`` and ``normalize`` is set, read from the model's
            `AutoImageProcessor`, falling back to ImageNet stats. *Default*: ``None``.
        image_std: (List[float]) Optional explicit per-channel std (length 3).
            *Default*: ``None``.
        out_indices: (List[int]) Optional explicit stage indices to tap (Case A).
            If ``None``, all stages are requested and deduplicated by stride.
            Indices follow the source: an HF backbone's ``stage_names`` (``0`` is
            the stem, so a ConvNeXt's stages are ``[1, 2, 3, 4]``) or a
            ``timm/...`` checkpoint's ``feature_info`` (``0`` is the first stage).
            *Default*: ``None``.
        in_channels: (int) Number of input channels the stem expects. Pretrained
            stems are 3-channel; grayscale is replicated upstream. *Default*: ``3``.
        filters_rate: (float) Decoder filter growth factor (Case A). *Default*: ``2.0``.
        convs_per_block: (int) Refinement convs per decoder block (Case A).
            *Default*: ``2``.
        kernel_size: (int) Decoder conv kernel size (Case A). *Default*: ``3``.
        up_interpolate: (bool) Bilinear upsampling (vs. transposed conv) in the
            decoder (Case A). *Default*: ``True``.
        output_stride: (int) Stride of the finest decoder output (Case A).
            *Default*: ``2``.
        max_stride: (int) Deepest stride the encoder reaches (``32`` for
            hierarchical CNN/Swin; twice the token stride for a plain ViT, i.e.
            ``32`` at the default token stride of 16). *Default*: ``32``.
        layers: (List[int]) Plain-ViT layers to tap for the feature-pyramid neck,
            1-indexed (negative counts from the last). ``None`` taps 4 evenly
            spaced layers ending at the last (``vit_neck: dpt``) or the last layer
            (``sfp``). ``dpt`` takes one tap per pyramid level the model builds
            (levels finer than ``output_stride`` are left out), or 4 taps, one per
            level of the full pyramid, of which the shallowest (those of the levels
            left out) are then dropped: ``[3, 6, 9, 12]`` at ``output_stride: 8``
            and token stride 16 uses ``[6, 9, 12]``. *Default*: ``None``.
        vit_neck: (str) How a plain ViT's single-stride token maps become the
            stride ``s/4..2s`` pyramid the decoder needs: ``"dpt"`` (one tapped
            layer per level) or ``"sfp"`` (ViTDet Simple Feature Pyramid from the
            last tapped layer). *Default*: ``"dpt"``.
        neck_channels: (List[int]) Channels of the 4 neck levels, finest first.
            ``None`` uses ``[h/8, h/4, h/2, h]`` for ViT hidden size ``h``.
            *Default*: ``None``.
        token_stride: (int) Effective stride of a plain ViT's token grid; the
            input is resampled so the grid is ``H / token_stride`` tokens tall
            whatever the patch size (power of two). ``None`` uses the power of two
            nearest the patch size (16 for a patch-14 DINOv2). Use ``8`` for a
            finer grid at ~4x encoder cost (then ``max_stride: 16`` suffices).
            *Default*: ``None``.
        gradient_checkpointing: (bool) Enable gradient checkpointing in the
            encoder while training (less memory, slower). *Default*: ``False``.
        encoder_lr_scale: (float) **Deprecated**: use
            ``trainer_config.optimizer.encoder_lr_scale``. Still read, with a
            warning, when that is unset; training moves it there in the saved
            config. *Default*: ``1.0``.
        layer_decay: (float) **Deprecated**: use
            ``trainer_config.optimizer.layer_decay``. Still read, with a warning,
            when that is unset; training moves it there in the saved config.
            *Default*: ``None`` (off).
        detail_stem: (bool) Add a light conv stream on the image whose stride
            2/4/8 features join a plain ViT's pyramid as decoder skips (real
            high-resolution detail below the token stride). *Default*: ``False``.
        detail_channels: (List[int]) Detail-stem channels at strides 2, 4, 8
            (exactly three). ``None`` uses ``[32, 64, 128]``. *Default*: ``None``.
        drop_path_rate: (float) Stochastic depth rate of the pretrained encoder,
            ramped linearly over the blocks from ``0`` (first) to this value (last),
            as in timm and the ViTPose/MAE recipes. Passed to timm models as
            ``drop_path_rate`` and set on HF configs that have the field (DINOv2/v3,
            ConvNeXtV2, Swinv2, BEiT, ...); ignored with a warning otherwise (CLIP,
            SigLIP, ViT, MAE). HF families that apply the rate uniformly to every
            block (DINOv2, DINOv2-with-registers, DINOv3 ViT) are converted to the linear ramp,
            so the same value means the same regularization across families.
            Active in training only.
            ``None`` keeps the checkpoint's own setting. *Default*: ``None``.
        vit_decoder: (str) How a plain ViT's tokens are decoded to the output
            stride: ``"unet"`` (``vit_neck`` pyramid + sleap UNet decoder),
            ``"classic"`` (ViTPose: ``log2(token_stride / output_stride)`` blocks
            of deconv 4x4/s2 + BatchNorm + ReLU on the last tapped layer) or
            ``"simple"`` (ViTPose: ReLU + bilinear upsampling, no parameters,
            and the heads' output conv becomes 3x3 as in ViTPose), or
            ``"pixshuf_s4"`` / ``"pixshuf_s4_s8"`` (two ``1x1 conv +
            PixelShuffle(2) + GELU`` stages with a depthwise 3x3 between them, no
            transposed convs or norms; ``_s8`` also gates a 3-stage stride-8 conv
            stem on the image into the stride-8 map; need ``output_stride: 4``
            and token stride 16, and default to token-space prompts, see
            ``prompt_token_space``), or (experimental, ``centered_instance``)
            ``"simcc_a:HxW"`` / ``"simcc_b:HxW"``: 1D coordinate classification at
            ``output_stride`` 16 / 8 for crops of exactly ``HxW`` pixels.
            The direct decoders take one tapped layer (default: the last) and
            ignore ``vit_neck``, ``neck_channels`` and ``detail_stem``; use
            ``output_stride: 4`` as in ViTPose. The pixel-shuffle decoders also
            ignore the other ``vit_decoder_*``, the ``vit_detail_skip*`` (except
            ``vit_detail_skip_channels``) and the ``vit_sage_*`` options.
            *Default*: ``"unet"``.
        vit_decoder_channels: (int) Channels of the ``"classic"`` deconv blocks.
            For the pixel-shuffle decoders, the channels at stride 8 (``256``
            means 96), with ``max(32, channels // 2)`` at stride 4.
            *Default*: ``256``.
        vit_final_norm: (bool) Normalize the last-layer tap with the encoder's own
            pretrained final norm (as ViTPose does) instead of a fresh LayerNorm.
            ``None`` turns it on for ``vit_decoder: classic|simple`` and off for
            ``"unet"``. *Default*: ``None``.
        vit_decoder_norm: (str) Experimental. Norm of the ``"classic"`` decoder
            blocks and the detail skip: ``"batch"`` (BatchNorm2d) or ``"group"``
            (GroupNorm with up to 16 groups). *Default*: ``"batch"``.
        vit_decoder_upsample: (str) Experimental. ``"classic"`` decoder 2x
            stages: ``"deconv"`` (4x4 stride-2 transposed conv) or
            ``"pixelshuffle"`` (3x3 conv to 4x channels + pixel shuffle).
            ``"deconv"`` without ``vit_decoder_pepa_tcsu`` keeps the module
            layout of earlier checkpoints. *Default*: ``"deconv"``.
        vit_decoder_pepa_tcsu: (bool) Experimental. Refine the ``"classic"``
            decoder's last 2x stage by resampling the coarser map along predicted
            offsets (strip context; ``PEPATCSUUpsample``), for thin structures.
            *Default*: ``False``.
        vit_decoder_pepa_tcsu_norm: (str) Experimental. Norm override for
            ``PEPATCSUUpsample``: ``"batch"`` or ``"group"``. ``None`` inherits
            ``vit_decoder_norm``. *Default*: ``None``.
        vit_detail_skip: (bool) Experimental. Add a stride-4 detail map computed
            from the image by a small conv stem (module ``vit_detail_skip_net``)
            to a direct decoder's output, zero-initialized; needs
            ``output_stride: 4``. *Default*: ``False``.
        vit_detail_skip_channels: (int) Hidden channels of the detail skip; also
            the width of the ``"pixshuf_s4_s8"`` stride-8 stem. *Default*: ``64``.
        vit_detail_skip_norm: (str) Experimental. Norm override for
            ``ViTDetailSkip``: ``"batch"`` or ``"group"``. ``None`` inherits
            ``vit_decoder_norm``. *Default*: ``None``.
        vit_detail_skip_strip: (bool) Add orthogonal 1x7 + 7x1 strip
            convolutions to the detail skip. *Default*: ``False``.
        vit_detail_skip_anchor_gate: (bool) Fuse the detail skip through a learned
            scalar gate (``sigmoid(gamma)``, ``gamma`` starts at -4) instead of a
            zero-initialized sum. *Default*: ``False``.
        vit_sage_layers: (List[int]) Experimental. 1-indexed ViT layers to tap
            and fuse via :class:`~sleap_nn.architectures.vit_neck.SAGEMultiDepthFusion`
            before a direct ViT decoder (e.g. ``[6, 9, 12]`` or ``[3, 6, 9]``).
            Requires at least two taps; overrides ``layers`` when set.
            *Default*: ``None`` (off).
        vit_sage_bottleneck: (int) Hidden channel width of each 1x1 bottleneck
            projection in ``SAGEMultiDepthFusion``. *Default*: ``64``.
        vit_sage_norm: (str) Normalization inside ``SAGEMultiDepthFusion``:
            ``"batch"`` (BatchNorm2d) or ``"group"`` (GroupNorm).
            *Default*: ``"batch"``.
        prompt_channels: (int) Input channels of the zero-initialized spatial
            prompt adapter (plain ViT backbones); must equal the channels the
            ``data_config.preprocessing`` prompt settings draw. ``0`` disables
            it. *Default*: ``0``.
        prompt_sigma: (float) Gaussian width of the prompt maps in crop pixels
            at inference. *Default*: ``16.0``.
        prompt_vis_power: (float) Power applied to stage-1 visibilities before
            drawing them at inference (``1.0``: use the data config's value).
            *Default*: ``1.0``.
        prompt_token_space: (bool) Which prompt adapter: ``true`` average-pools
            the prompt to the token grid and projects it with a zero-initialized
            ``1x1`` conv (``TokenSpacePromptAdapter``, weight ``(hidden,
            prompt_channels, 1, 1)``); ``false`` projects the full-resolution
            prompt with a ``patch x patch`` strided conv
            (``SpatialPromptAdapter``, weight ``(hidden, prompt_channels, P,
            P)``). Prompts are drawn at crop resolution either way. ``None``:
            token space for ``vit_decoder: pixshuf_*``, image space otherwise.
            *Default*: ``None``.
    """

    source: str = "hf"
    model_name: str = "facebook/convnextv2-nano-22k-224"
    weights: bool = True
    mode: str = "auto"
    freeze: bool = False
    revision: Optional[str] = None
    normalize: bool = True
    image_mean: Optional[List[float]] = None
    image_std: Optional[List[float]] = None
    out_indices: Optional[List[int]] = None
    in_channels: int = 3
    filters_rate: float = 2.0
    convs_per_block: int = 2
    kernel_size: int = 3
    up_interpolate: bool = True
    output_stride: int = 2
    max_stride: int = 32
    layers: Optional[List[int]] = None
    vit_neck: str = "dpt"
    neck_channels: Optional[List[int]] = None
    token_stride: Optional[int] = None
    gradient_checkpointing: bool = False
    encoder_lr_scale: float = 1.0
    layer_decay: Optional[float] = None
    detail_stem: bool = False
    detail_channels: Optional[List[int]] = None
    drop_path_rate: Optional[float] = None
    vit_decoder: str = "unet"
    vit_decoder_channels: int = 256
    vit_final_norm: Optional[bool] = None
    vit_decoder_norm: str = field(
        default="batch", validator=validators.in_(("batch", "group"))
    )
    vit_decoder_upsample: str = field(
        default="deconv", validator=validators.in_(("deconv", "pixelshuffle"))
    )
    vit_decoder_pepa_tcsu: bool = False
    vit_decoder_pepa_tcsu_norm: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(("batch", "group"))),
    )
    vit_detail_skip: bool = False
    vit_detail_skip_channels: int = field(default=64, validator=validators.ge(16))
    vit_detail_skip_norm: Optional[str] = field(
        default=None,
        validator=validators.optional(validators.in_(("batch", "group"))),
    )
    vit_detail_skip_strip: bool = False
    vit_detail_skip_anchor_gate: bool = False
    vit_sage_layers: Optional[List[int]] = None
    vit_sage_bottleneck: int = field(default=64, validator=validators.ge(1))
    vit_sage_norm: str = field(
        default="batch", validator=validators.in_(("batch", "group"))
    )
    prompt_channels: int = 0
    prompt_sigma: float = 16.0
    prompt_vis_power: float = 1.0
    prompt_token_space: Optional[bool] = None


@define
class Dinov2WindowedConfig:
    """RF-DETR's windowed DINOv2 backbone, for ``bbox_detr`` models only.

    A DINOv2 ViT on a stride-16 token grid (DINOv2's 14x14 patch embedding
    resampled to 16x16) with windowed attention in the blocks between taps, whose
    tapped token maps feed the DETR projector
    (``sleap_nn.architectures.detr.dinov2_windowed``). This is the backbone of
    RF-DETR's Apache checkpoints (``sleap-nn import-rfdetr``); defaults are
    RF-DETR-M's (DINOv2-S at 576 px).

    Attributes:
        in_channels: (int) Input channels. *Default*: ``3``.
        hidden_size: (int) Token width: 384 (ViT-S) or 768 (ViT-B).
            *Default*: ``384``.
        num_layers: (int) Transformer blocks. *Default*: ``12``.
        num_heads: (int) Attention heads (6 for ViT-S, 12 for ViT-B).
            *Default*: ``6``.
        mlp_ratio: (float) MLP width as a multiple of ``hidden_size``.
            *Default*: ``4.0``.
        patch_size: (int) Patch size (the token stride). *Default*: ``16``.
        pos_embed_grid: (int) Side of the square token grid the learned position
            embedding covers (RF-DETR: training resolution / ``patch_size``); it is
            interpolated for other inputs. *Default*: ``36``.
        out_indices: (List[int]) Tapped hidden states (0 is the embedding output,
            ``i`` the output of block ``i``). *Default*: ``[3, 6, 9, 12]``.
        num_windows: (int) Attention windows per side (1 = global attention
            everywhere). Input sides must be multiples of ``patch_size *
            num_windows``. *Default*: ``2``.
        window_block_indexes: (List[int]) Blocks (0-based) that attend within
            windows. ``None``: every block up to the last tap except the tapped
            indices, as RF-DETR. *Default*: ``None``.
        drop_path_rate: (float) Stochastic depth, ramped over the blocks.
            *Default*: ``0.0``.
        weights: (str) Initialize from a plain DINOv2 checkpoint: an HF Hub id
            (``facebook/dinov2-small`` / ``facebook/dinov2-base``) or a local
            directory. The patch embedding is resampled to ``patch_size`` and the
            position embedding resized to ``pos_embed_grid``. ``None``: random
            init (e.g. when a whole checkpoint is loaded afterwards).
            *Default*: ``None``.
        revision: (str) HF Hub revision of ``weights``. *Default*: ``None``.
        output_stride: (int) Stride of the token maps (= ``patch_size``).
            *Default*: ``16``.
        max_stride: (int) Inputs are padded to multiples of this (``patch_size *
            num_windows``). *Default*: ``32``.
    """

    in_channels: int = 3
    hidden_size: int = 384
    num_layers: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    patch_size: int = 16
    pos_embed_grid: int = 36
    # A tuple, not `field(factory=...)` (see `NegativesConfig.sources`).
    out_indices: List[int] = (3, 6, 9, 12)
    num_windows: int = field(default=2, validator=validators.ge(1))
    window_block_indexes: Optional[List[int]] = None
    drop_path_rate: float = 0.0
    weights: Optional[str] = None
    revision: Optional[str] = None
    output_stride: int = 16
    max_stride: int = 32


@define
class UNet3DConfig:
    """3D UNet backbone of the volumetric model (``centered_volume`` only).

    Attributes:
        in_channels: (int) Input channels; set from the head's ``part_names`` at training.
            *Default*: ``None``.
        filters: (int) Filters of the first block. *Default*: ``32``.
        filters_rate: (float) Filter growth per block. *Default*: ``2.0``.
        max_stride: (int) A power of 2; the network has ``log2(max_stride)`` down blocks.
            The cube's ``n_voxels`` must be divisible by it. *Default*: ``8``.
        norm: (str) ``group`` (GroupNorm, the largest count of at most 8 groups
            that divides the channels), ``instance`` or
            ``none``. *Default*: ``"group"``.
        convs_per_block: (int) Convolutions per block. *Default*: ``2``.
        output_stride: (int) Set from the head (1). *Default*: ``1``.
    """

    in_channels: Optional[int] = None
    filters: int = 32
    filters_rate: float = 2.0
    max_stride: int = 8
    norm: str = field(
        default="group", validator=validators.in_(("group", "instance", "none"))
    )
    convs_per_block: int = 2
    output_stride: int = 1


@oneof
@define
class BackboneConfig:
    """Configurations related to model backbone configuration.

    Attributes:
        unet: An instance of `UNetConfig`.
        convnext: An instance of `ConvNextConfig`.
        swint: An instance of `SwinTConfig`.
        pretrained: An instance of `PretrainedConfig` (external HuggingFace
            pretrained backbone).
        dinov2_windowed: An instance of `Dinov2WindowedConfig` (RF-DETR's windowed
            DINOv2; `bbox_detr` models only).
        unet3d: An instance of `UNet3DConfig` (the `centered_volume` model only).
    """

    unet: Optional[UNetConfig] = None
    convnext: Optional[ConvNextConfig] = None
    swint: Optional[SwinTConfig] = None
    pretrained: Optional[PretrainedConfig] = None
    dinov2_windowed: Optional[Dinov2WindowedConfig] = None
    unet3d: Optional[UNet3DConfig] = None


@define
class InitFromConfig:
    """Initialize a model from another sleap-nn checkpoint, tolerating differences.

    Unlike ``trainer_config.resume_ckpt_path`` (a full resume that needs an
    identical architecture), this copies what fits: tensors with matching keys
    and shapes, per-node head channels by node name (a COCO-17 checkpoint seeds a
    46-node union head: shared nodes copied, new nodes fresh), and learned
    positional embeddings resized to the target grid. Everything else keeps its
    init and is listed in the logged report. Applied after ``init_weights``, the
    backbone's pretrained weights and ``pretrained_backbone_weights`` /
    ``pretrained_head_weights``.

    Attributes:
        path: (str) A ``.ckpt``, raw state-dict file or model directory
            (``best.ckpt``). ``None``: no loading (``reinit`` still applies).
        include: (List[str]) Selectors of target weights to load: ``all``,
            ``backbone``, ``encoder``, ``embeddings``, ``neck``, ``decoder``,
            ``head``, ``blocks[a:b]`` or globs on state-dict keys.
            *Default*: ``None`` (everything).
        exclude: (List[str]) Selectors to leave at their init. *Default*: ``None``.
        remap_nodes: (bool) Copy per-node head channels by node name, using the
            source skeleton saved in the checkpoint (or its
            ``training_config.yaml``). ``None`` means each route's own default:
            ``path`` here copies by name (``True``), while the ``.ckpt`` form of
            ``pretrained_head_weights`` copies by position (``False``), as it did
            before ``init_from`` existed, so a head whose node count differs
            raises there. Set ``True`` or ``False`` to apply one rule to both.
            *Default*: ``None``.
        node_map: (Dict[str, str]) ``{target node: source node}`` overrides, e.g.
            to seed a new node from a related source node. For ``bbox_detr`` the
            class heads' rows (``categories`` plus the never-positive extra logit,
            named ``__extra__``) are matched by class name the same way, so a
            subset of the source classes keeps their rows and the extra logit
            takes the source's own. Leave ``__extra__`` unmapped: seeding it from
            a real class (e.g. ``{__extra__: person}``) makes it score like that
            class, and the loss then fights it at every object.
            *Default*: ``None``.
        source_part_names: (List[str]) Source node names, for checkpoints that do
            not record them. *Default*: ``None``.
        interpolate_pos_embed: (bool) Resize learned positional embeddings on a
            different grid instead of skipping them, and convert a spatial-prompt
            adapter's kernel between image space (``P x P``) and token space
            (``1x1``, ``prompt_token_space``). *Default*: ``True``.
        reinit: (List[str]) Selectors re-initialized AFTER loading, e.g.
            ``["head"]`` or ``["blocks[-2:]", "neck", "decoder", "head"]``.
            *Default*: ``None``.
        reinit_layer_scale: (float) LayerScale value for re-initialized ViT blocks
            (small = block starts near identity). *Default*: ``1e-5``.
        strict: (bool) Raise if any selected source tensor had to be skipped
            for a shape mismatch. ``None`` means each route's own default:
            ``path`` here warns and skips (``False``), while the ``.ckpt`` forms
            of ``pretrained_backbone_weights`` / ``pretrained_head_weights``
            raise (``True``), as they did before ``init_from`` existed. Set
            ``True`` or ``False`` to apply one rule to both. *Default*: ``None``.
    """

    path: Optional[str] = None
    include: Optional[List[str]] = None
    exclude: Optional[List[str]] = None
    remap_nodes: Optional[bool] = None
    node_map: Optional[Dict[str, str]] = None
    source_part_names: Optional[List[str]] = None
    interpolate_pos_embed: bool = True
    reinit: Optional[List[str]] = None
    reinit_layer_scale: float = 1e-5
    strict: Optional[bool] = None


@define
class ModelConfig:
    """Configurations related to model architecture.

    Attributes:
        init_weights: (str) model weights initialization method. "default" uses kaiming
            uniform initialization and "xavier" uses Xavier initialization method.
        pretrained_backbone_weights: Path of the `ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file with which the backbone
            is initialized. If `None`, random init is used.
        pretrained_head_weights: Path of the `ckpt` (or `.h5` file from SLEAP - only UNet backbone is supported) file with which the head layers
            are initialized. If `None`, random init is used.
        backbone_config: initialize either UNetConfig, ConvNextConfig, or SwinTConfig
            based on input from backbone_type
        head_configs: (Dict) Dictionary with the following keys having head configs for
            the model to be trained. Note: Configs should be provided only for the model
            to train and others should be None
        total_params: (int) Total number of parameters in the model. This is automatically
            computed when the training starts.
        init_from: (InitFromConfig) Shape-tolerant, skeleton-aware initialization
            from another checkpoint, plus optional re-initialization.
    """

    init_weights: str = "default"
    pretrained_backbone_weights: Optional[str] = None
    pretrained_head_weights: Optional[str] = None
    init_from: Optional[InitFromConfig] = None
    backbone_config: BackboneConfig = field(factory=BackboneConfig)
    head_configs: HeadConfig = field(factory=HeadConfig)
    total_params: Optional[int] = None


def model_mapper(legacy_config: dict) -> ModelConfig:
    """Map the legacy model configuration to the new model configuration.

    Args:
        legacy_config: A dictionary containing the legacy model configuration.

    Returns:
        An instance of `ModelConfig` with the mapped configuration.
    """
    legacy_config_model = legacy_config.get("model", {})
    backbone_cfg_args = {}
    head_cfg_args = {}
    if legacy_config_model.get("backbone", {}).get("unet", None) is not None:
        backbone_cfg_args["unet"] = UNetConfig(
            filters=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("filters", 32),
            filters_rate=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("filters_rate", 1.5),
            max_stride=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("max_stride", 16),
            stem_stride=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("stem_stride", 16),
            middle_block=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("middle_block", True),
            up_interpolate=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("up_interpolate", True),
            stacks=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("stacks", 1),
            output_stride=legacy_config_model.get("backbone", {})
            .get("unet", {})
            .get("output_stride", 1),
        )

    backbone_cfg = BackboneConfig(**backbone_cfg_args)

    if legacy_config_model.get("heads", {}).get("single_instance", None) is not None:
        head_cfg_args["single_instance"] = SingleInstanceConfig(
            confmaps=SingleInstanceConfMapsConfig(
                part_names=legacy_config_model.get("heads", {})
                .get("single_instance", {})
                .get("part_names", None),
                sigma=legacy_config_model.get("heads", {})
                .get("single_instance", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("single_instance", {})
                .get("output_stride", 1),
            )
        )
    if legacy_config_model.get("heads", {}).get("centroid", None) is not None:
        head_cfg_args["centroid"] = CentroidConfig(
            confmaps=CentroidConfMapsConfig(
                anchor_part=legacy_config_model.get("heads", {})
                .get("centroid", {})
                .get("anchor_part", None),
                sigma=legacy_config_model.get("heads", {})
                .get("centroid", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("centroid", {})
                .get("output_stride", 1),
            )
        )
    if legacy_config_model.get("heads", {}).get("centered_instance", None) is not None:
        head_cfg_args["centered_instance"] = CenteredInstanceConfig(
            confmaps=CenteredInstanceConfMapsConfig(
                anchor_part=legacy_config_model.get("heads", {})
                .get("centered_instance", {})
                .get("anchor_part", None),
                sigma=legacy_config_model.get("heads", {})
                .get("centered_instance", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("centered_instance", {})
                .get("output_stride", 1),
                part_names=legacy_config_model.get("heads", {})
                .get("centered_instance", {})
                .get("part_names", None),
            )
        )
    if legacy_config_model.get("heads", {}).get("multi_instance", None) is not None:
        head_cfg_args["bottomup"] = BottomUpConfig(
            confmaps=BottomUpConfMapsConfig(
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("confmaps", {})
                .get("loss_weight", 1.0),
                sigma=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("confmaps", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("confmaps", {})
                .get("output_stride", 1),
                part_names=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("confmaps", {})
                .get("part_names", None),
            ),
            pafs=PAFConfig(
                edges=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("pafs", {})
                .get("edges", None),
                sigma=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("pafs", {})
                .get("sigma", 15.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("pafs", {})
                .get("output_stride", 1),
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_instance", {})
                .get("pafs", {})
                .get("loss_weight", 1.0),
            ),
        )
    if (
        legacy_config_model.get("heads", {}).get("multi_class_bottomup", None)
        is not None
    ):
        head_cfg_args["multi_class_bottomup"] = BottomUpMultiClassConfig(
            confmaps=BottomUpConfMapsConfig(
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("confmaps", {})
                .get("loss_weight", 1.0),
                sigma=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("confmaps", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("confmaps", {})
                .get("output_stride", 1),
                part_names=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("confmaps", {})
                .get("part_names", None),
            ),
            class_maps=ClassMapConfig(
                sigma=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("class_maps", {})
                .get("sigma", 15.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("class_maps", {})
                .get("output_stride", 1),
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("class_maps", {})
                .get("loss_weight", 1.0),
                classes=legacy_config_model.get("heads", {})
                .get("multi_class_bottomup", {})
                .get("class_maps", {})
                .get("classes", None),
            ),
        )

    if (
        legacy_config_model.get("heads", {}).get("multi_class_topdown", None)
        is not None
    ):
        head_cfg_args["multi_class_topdown"] = TopDownCenteredInstanceMultiClassConfig(
            confmaps=CenteredInstanceConfMapsConfig(
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("confmaps", {})
                .get("loss_weight", 1.0),
                sigma=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("confmaps", {})
                .get("sigma", 5.0),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("confmaps", {})
                .get("output_stride", 1),
                anchor_part=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("confmaps", {})
                .get("anchor_part", None),
                part_names=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("confmaps", {})
                .get("part_names", None),
            ),
            class_vectors=ClassVectorsConfig(
                classes=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("classes", None),
                num_fc_layers=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("num_fc_layers", 2),
                num_fc_units=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("num_fc_units", 1024),
                global_pool=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("global_pool", True),
                output_stride=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("output_stride", 1),
                loss_weight=legacy_config_model.get("heads", {})
                .get("multi_class_topdown", {})
                .get("class_vectors", {})
                .get("loss_weight", 1.0),
            ),
        )

    head_cfg = HeadConfig(**head_cfg_args)

    trained_weights_path = legacy_config_model.get("base_checkpoint", None)

    return ModelConfig(
        backbone_config=backbone_cfg,
        head_configs=head_cfg,
        pretrained_backbone_weights=trained_weights_path,
        pretrained_head_weights=trained_weights_path,
    )
