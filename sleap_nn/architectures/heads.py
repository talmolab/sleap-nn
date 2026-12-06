"""Model head definitions for defining model output types."""

from typing import Any, List, Optional, Sequence, Text, Tuple

import torch
import torch.nn.functional as F
from omegaconf.dictconfig import DictConfig
from torch import nn
from loguru import logger
from sleap_nn.architectures.utils import get_act_fn
from collections import OrderedDict


class Head:
    """Base class for model output heads.

    Attributes:
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(self, output_stride: int = 1, loss_weight: float = 1.0) -> None:
        """Initialize the object with the specified attributes."""
        self.output_stride = output_stride
        self.loss_weight = loss_weight

    @property
    def name(self) -> str:
        """Name of the head."""
        return type(self).__name__

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        message = "Subclasses must implement this method."
        logger.error(message)
        raise NotImplementedError(message)

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "identity"

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "mse"

    def make_head(self, x_in: int, kernel_size: int = 1) -> nn.Sequential:
        """Make head output tensor from input feature tensor.

        Args:
            x_in: An int input for the input channels.
            kernel_size: Kernel size of the output conv. 1 (the default) for every
                backbone except those that ask for more (a ViTPose ``simple``
                decoder ends in a 3x3 conv, see `PretrainedBackbone`).

        Returns:
            A `nn.Sequential` with the correct shape for the head.
        """
        module_dict = OrderedDict()
        module_dict[self.name] = nn.Sequential(
            nn.Conv2d(
                in_channels=x_in,
                out_channels=self.channels,
                kernel_size=kernel_size,
                stride=1,
                padding="same",
            ),
            get_act_fn(self.activation),
        )

        return nn.Sequential(module_dict)


class SingleInstanceConfmapsHead(Head):
    """Head for specifying single instance confidence maps.

    Attributes:
        part_names: List of strings specifying the part names associated with channels.
        sigma: Spread of the confidence maps.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        part_names: List[Text],
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.part_names = part_names
        self.sigma = sigma

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.part_names)

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        part_names: Optional[List[Text]] = None,
    ) -> "SingleInstanceConfmapsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head
                parameters.
            part_names: Text name of the body parts (nodes) that the head will be
                configured to produce. The number of parts determines the number of
                channels in the output. This must be provided if the `part_names`
                attribute of the configuration is not set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.part_names is not None:
            part_names = config.part_names
        elif part_names is None:
            message = "Required attribute 'part_names' is missing in the configuration or in `from_config` input."
            logger.error(message)
            raise ValueError(message)
        return cls(
            part_names=part_names,
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
        )


class CentroidConfmapsHead(Head):
    """Head for specifying instance centroid confidence maps.

    Attributes:
        anchor_part: Name of the part to use as an anchor node. If not specified, the
            bounding box centroid will be used.
        centroid_source: Data-pipeline setting for which centroid the model is
            trained to predict (``"user"`` / ``"computed"`` / ``None`` to infer).
            The head output is identical regardless; it is stored here only so
            the head can be built from the confmaps config, which co-locates it
            with ``anchor_part``. See ``CentroidConfMapsConfig`` and
            ``resolve_centroid_source``.
        centroid_method: How the centroid is derived from the instance's points --
            ``"center_of_mass"``, ``"bbox_center"``, ``"geometric_median"`` or
            ``"anchor"``; ``None`` infers it from ``anchor_part``. Data-pipeline
            metadata only (does not affect the head tensor); stored here so it
            rides the checkpoint and inference can reproduce the training
            geometry. See ``sleap_nn.data.instance_centroids``.
        centroid_fallback: Reduce method used when ``anchor_part`` is not visible.
            Passthrough metadata, as ``centroid_method``.
        sigma: Spread of the confidence maps.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
        use_sigmoid_activation: If `True`, applies a sigmoid activation to the head's
            output so it is a calibrated `(0, 1)` probability rather than raw/unbounded
            regression output -- required when training with a focal-style loss (see
            `CentroidConfMapsConfig.focal_loss_alpha`), which needs `Ŷ ∈ (0, 1)` for its
            `log(Ŷ)`/`log(1-Ŷ)` terms, and so that `peak_threshold`-based inference
            (which compares raw confmap values against a fixed cutoff) stays meaningful.
            Default `False` (plain "identity" activation, i.e. no change from existing
            behavior) -- same opt-in pattern already used by `SegmentationHead`.
        focal_loss_alpha: Training-loss metadata only (does not affect the head
            tensor); kept so the head is constructible from
            ``**head_config.confmaps``. See ``CentroidConfMapsConfig.focal_loss_alpha``
            -- actually consumed by ``CentroidLightningModule``, not this head.
        focal_loss_beta: Same as ``focal_loss_alpha`` -- passthrough only.
        focal_loss_pos_threshold: Same as ``focal_loss_alpha`` -- passthrough only.
    """

    def __init__(
        self,
        anchor_part: Optional[Text] = None,
        centroid_source: Optional[Text] = None,
        centroid_method: Optional[Text] = None,
        centroid_fallback: Optional[Text] = None,
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
        use_sigmoid_activation: bool = False,
        focal_loss_alpha: float = 0.0,
        focal_loss_beta: float = 4.0,
        focal_loss_pos_threshold: float = 0.5,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.anchor_part = anchor_part
        # Data-pipeline metadata only (does not affect the head tensor); kept so
        # the head is constructible from ``**head_config.confmaps``.
        self.centroid_source = centroid_source
        self.centroid_method = centroid_method
        self.centroid_fallback = centroid_fallback
        self.sigma = sigma
        self.use_sigmoid_activation = use_sigmoid_activation
        # Training-loss metadata only (consumed by `CentroidLightningModule`, not
        # this head) -- kept here purely so the head is constructible from
        # `**head_config.confmaps`, which co-locates them with `use_sigmoid_activation`.
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_beta = focal_loss_beta
        self.focal_loss_pos_threshold = focal_loss_pos_threshold

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 1

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "sigmoid" if self.use_sigmoid_activation else "identity"

    @classmethod
    def from_config(cls, config: DictConfig) -> "CentroidConfmapsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head parameters.

        Returns:
            The instantiated head with the specified configuration options.
        """
        return cls(
            anchor_part=config.anchor_part,
            centroid_source=config.get("centroid_source", None),
            centroid_method=config.get("centroid_method", None),
            centroid_fallback=config.get("centroid_fallback", None),
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
            use_sigmoid_activation=getattr(config, "use_sigmoid_activation", False),
            focal_loss_alpha=getattr(config, "focal_loss_alpha", 0.0),
            focal_loss_beta=getattr(config, "focal_loss_beta", 4.0),
            focal_loss_pos_threshold=getattr(config, "focal_loss_pos_threshold", 0.5),
        )


class CosineConv2d(nn.Module):
    """Cosine-similarity heatmap projection (L2-normalized features and weights).

    Computes ``scale * conv(normalize(F), normalize(W)) + bias``, with the
    features normalized over channels per pixel and each output channel's
    kernel normalized; ``scale`` is per channel and clamped to ``[0.1, 10]``.
    The output range is bounded, so peak heights stay comparable across nodes.

    Exposes ``.weight`` ``(out_channels, in_channels, k, k)``, ``.bias`` and
    ``.scale`` ``(out_channels,)``, so per-node channel remapping (``init_from``)
    and node filtering (``apply_node_filter``) treat it like a ``Conv2d``.
    Exports to ONNX (plain ops).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        init_scale: float = 1.5,
        eps: float = 1e-6,
    ) -> None:
        """Initialize ``weight`` (Kaiming uniform), ``bias`` (0) and ``scale``."""
        super().__init__()
        k = int(kernel_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (k, k)
        self.stride = (1, 1)
        self.padding = k // 2
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, k, k))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.scale = nn.Parameter(torch.full((out_channels,), float(init_scale)))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply L2-normalized cosine 1x1 conv with bounded positive per-channel scale."""
        x_norm = F.normalize(x, p=2, dim=1, eps=self.eps)
        w_flat = self.weight.reshape(self.out_channels, -1)
        w_norm = F.normalize(w_flat, p=2, dim=1, eps=self.eps).reshape_as(self.weight)
        cos_map = F.conv2d(x_norm, w_norm, bias=None, stride=1, padding=self.padding)
        s = self.scale.clamp(min=0.1, max=10.0).view(1, self.out_channels, 1, 1)
        b = self.bias.view(1, self.out_channels, 1, 1)
        return cos_map * s + b


class DatasetResidualHead(nn.Module):
    """Training-only low-rank per-dataset residual offset head.

    Decomposes keypoint heatmap prediction into a shared canonical 1x1 head
    (kept on ``Model.head_layers``) plus a zero-initialized, L2-regularized
    per-dataset low-rank residual ``Delta_{d,k}(F) = W_{d,k} P(F) + b_{d,k}``
    active strictly when ``dataset_id`` is provided during training.

    At inference and export (``dataset_id=None``), this module is omitted/stripped
    for zero inference overhead. Any individual dataset residual can also be
    folded algebraically into a static 1x1 conv via :meth:`bake_to_conv`.
    """

    def __init__(
        self,
        in_channels: int,
        num_nodes: int,
        num_datasets: int,
        rank: int = 16,
    ) -> None:
        """Initialize the projection conv and zero-initialized per-dataset offsets."""
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.num_datasets = int(num_datasets)
        self.rank = max(1, int(rank))
        self.proj = nn.Conv2d(
            self.in_channels, self.rank, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.dataset_weight = nn.Parameter(
            torch.zeros(self.num_datasets, self.num_nodes, self.rank)
        )
        self.dataset_bias = nn.Parameter(torch.zeros(self.num_datasets, self.num_nodes))
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        """Zero-initialize per-dataset weights and biases for an exact canonical start."""
        nn.init.zeros_(self.dataset_weight)
        nn.init.zeros_(self.dataset_bias)

    def slice_nodes(self, idx: Sequence[int]) -> None:
        """Restrict per-node residual parameters in place to channel subset ``idx``."""
        sel = torch.as_tensor(
            list(idx), dtype=torch.long, device=self.dataset_weight.device
        )
        with torch.no_grad():
            new_w = self.dataset_weight.index_select(1, sel).clone()
            new_b = self.dataset_bias.index_select(1, sel).clone()
        self.dataset_weight = nn.Parameter(new_w)
        self.dataset_bias = nn.Parameter(new_b)
        self.num_nodes = len(idx)

    def residual_l2_loss(self) -> torch.Tensor:
        """L2 shrinkage penalty keeping systematic signal in the canonical head."""
        return (
            self.dataset_weight.float().pow(2).mean()
            + self.dataset_bias.float().pow(2).mean()
            + 0.01 * self.proj.weight.float().pow(2).mean()
        )

    def bake_to_conv(
        self,
        canonical_conv: nn.Conv2d,
        dataset_id: Optional[int] = None,
    ) -> nn.Conv2d:
        """Fold canonical 1x1 conv (and optional dataset residual) into a static Conv2d."""
        if canonical_conv.kernel_size != (1, 1):
            raise ValueError(
                f"bake_to_conv requires a 1x1 canonical conv, got {canonical_conv.kernel_size}."
            )
        baked = nn.Conv2d(
            canonical_conv.in_channels,
            canonical_conv.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
            device=canonical_conv.weight.device,
            dtype=canonical_conv.weight.dtype,
        )
        with torch.no_grad():
            w = canonical_conv.weight.detach().clone()
            b = (
                canonical_conv.bias.detach().clone()
                if canonical_conv.bias is not None
                else torch.zeros(
                    canonical_conv.out_channels,
                    device=w.device,
                    dtype=w.dtype,
                )
            )
            if dataset_id is not None and 0 <= int(dataset_id) < self.num_datasets:
                d = int(dataset_id)
                p_mat = self.proj.weight.detach().reshape(self.rank, self.in_channels)
                w_res = (self.dataset_weight[d].detach() @ p_mat).reshape_as(w)
                w = w + w_res.to(dtype=w.dtype)
                b = b + self.dataset_bias[d].detach().to(dtype=b.dtype)
            baked.weight.copy_(w)
            baked.bias.copy_(b)
        return baked

    def forward(
        self, feat: torch.Tensor, dataset_id: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute ``(B, K, h, w)`` per-dataset residual heatmaps (zeros if None/OOB)."""
        if dataset_id is None:
            return feat.new_zeros(
                (feat.shape[0], self.num_nodes, feat.shape[-2], feat.shape[-1])
            )
        did = dataset_id.to(device=feat.device, dtype=torch.long).reshape(-1)
        valid = (did >= 0) & (did < self.num_datasets)
        did_safe = did.clamp(0, self.num_datasets - 1)
        z = self.proj(feat)  # (B, R, h, w)
        w_d = self.dataset_weight[did_safe].to(dtype=z.dtype)  # (B, K, R)
        b_d = self.dataset_bias[did_safe].to(dtype=z.dtype)  # (B, K)
        delta = torch.einsum("bkr,brhw->bkhw", w_d, z) + b_d[:, :, None, None]
        return delta * valid.to(dtype=delta.dtype)[:, None, None, None]


class CenteredInstanceConfmapsHead(Head):
    """Head for specifying centered instance confidence maps.

    Attributes:
        part_names: List of strings specifying the part names associated with channels.
        anchor_part: Name of the part to use as an anchor node. If not specified, the
            bounding box centroid will be used.
        centroid_method: How the centroid is derived from the instance's points --
            ``"center_of_mass"``, ``"bbox_center"``, ``"geometric_median"`` or
            ``"anchor"``; ``None`` infers it from ``anchor_part``. Data-pipeline
            metadata only (does not affect the head tensor); stored here so it
            rides the checkpoint and inference can reproduce the training
            geometry. See ``sleap_nn.data.instance_centroids``.
        centroid_fallback: Reduce method used when ``anchor_part`` is not visible.
            Passthrough metadata, as ``centroid_method``.
        sigma: Spread of the confidence maps.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
        probpose_head: Attach a ProbPose head (per-node in-crop / visible /
            out-of-crop probabilities; built by ``Model`` as ``probpose_head``).
        probpose_loss_weight: Loss weight of the ProbPose BCE.
        probpose_eoks_head: Also predict one expected-OKS score per crop.
        probpose_eoks_loss_weight: Loss weight of the expected-OKS regression.
        cosine_head: Use a :class:`CosineConv2d` instead of a ``Conv2d``.
        cosine_scale: Initial scale of the :class:`CosineConv2d`.
    """

    def __init__(
        self,
        part_names: List[Text],
        anchor_part: Optional[Text] = None,
        centroid_method: Optional[Text] = None,
        centroid_fallback: Optional[Text] = None,
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
        probpose_head: bool = False,
        probpose_loss_weight: float = 0.002,
        probpose_eoks_head: bool = False,
        probpose_eoks_loss_weight: float = 0.002,
        cosine_head: bool = False,
        cosine_scale: float = 1.5,
        imcorr_head: bool = False,
        imcorr_proj_channels: int = 16,
        imcorr_window: int = 5,
        imcorr_hidden_dim: int = 32,
        imcorr_max_offset: float = 4.0,
        imcorr_loss_weight: float = 0.01,
        chirality_head: bool = False,
        chirality_view_factored: bool = False,
        chirality_loss_weight: float = 0.0005,
        chirality_anterior_node: Optional[Any] = None,
        chirality_posterior_node: Optional[Any] = None,
        chirality_bilateral_pairs: Optional[Sequence[Sequence[Any]]] = None,
        chirality_feature_source: str = "decoder",
        chirality_pos_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.part_names = part_names
        self.anchor_part = anchor_part
        # Data-pipeline metadata only (does not affect the head tensor); see
        # `CentroidConfmapsHead` and `sleap_nn.data.instance_centroids`.
        self.centroid_method = centroid_method
        self.centroid_fallback = centroid_fallback
        self.sigma = sigma
        self.probpose_head = bool(probpose_head)
        self.probpose_loss_weight = float(probpose_loss_weight)
        self.probpose_eoks_head = bool(probpose_eoks_head)
        self.probpose_eoks_loss_weight = float(probpose_eoks_loss_weight)
        self.cosine_head = bool(cosine_head)
        self.cosine_scale = float(cosine_scale)
        self.imcorr_head = bool(imcorr_head)
        self.imcorr_proj_channels = int(imcorr_proj_channels or 16)
        self.imcorr_window = int(imcorr_window or 5)
        self.imcorr_hidden_dim = int(imcorr_hidden_dim or 32)
        self.imcorr_max_offset = float(imcorr_max_offset)
        self.imcorr_loss_weight = float(imcorr_loss_weight)
        self.chirality_head = bool(chirality_head)
        self.chirality_view_factored = bool(chirality_view_factored)
        self.chirality_loss_weight = float(chirality_loss_weight)
        self.chirality_anterior_node = chirality_anterior_node
        self.chirality_posterior_node = chirality_posterior_node
        self.chirality_bilateral_pairs = (
            [list(p) for p in chirality_bilateral_pairs]
            if chirality_bilateral_pairs is not None
            else None
        )
        self.chirality_feature_source = str(chirality_feature_source or "decoder")
        self.chirality_pos_weight = float(chirality_pos_weight)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.part_names)

    def make_head(self, x_in: int, kernel_size: int = 1) -> nn.Sequential:
        """Build the standard ``Conv2d`` head or, with ``cosine_head``, a cosine one."""
        if not self.cosine_head:
            return super().make_head(x_in=x_in, kernel_size=kernel_size)
        module_dict = OrderedDict()
        module_dict[self.name] = nn.Sequential(
            CosineConv2d(
                in_channels=x_in,
                out_channels=self.channels,
                kernel_size=kernel_size,
                init_scale=self.cosine_scale,
            ),
            get_act_fn(self.activation),
        )
        return nn.Sequential(module_dict)

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        part_names: Optional[List[Text]] = None,
    ) -> "CenteredInstanceConfmapsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head
                parameters.
            part_names: Text name of the body parts (nodes) that the head will be
                configured to produce. The number of parts determines the number of
                channels in the output. This must be provided if the `part_names`
                attribute of the configuration is not set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.part_names is not None:
            part_names = config.part_names
        elif part_names is None:
            message = "Required attribute 'part_names' is missing in the configuration or in `from_config` input."
            logger.error(message)
            raise ValueError(message)
        return cls(
            part_names=part_names,
            anchor_part=config.anchor_part,
            centroid_method=config.get("centroid_method", None),
            centroid_fallback=config.get("centroid_fallback", None),
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
            probpose_head=bool(config.get("probpose_head", False)),
            probpose_loss_weight=float(config.get("probpose_loss_weight", 0.002)),
            probpose_eoks_head=bool(config.get("probpose_eoks_head", False)),
            probpose_eoks_loss_weight=float(
                config.get("probpose_eoks_loss_weight", 0.002)
            ),
            cosine_head=bool(config.get("cosine_head", False)),
            cosine_scale=float(config.get("cosine_scale", 1.5)),
            imcorr_head=bool(config.get("imcorr_head", False)),
            imcorr_proj_channels=int(config.get("imcorr_proj_channels", 16) or 16),
            imcorr_window=int(config.get("imcorr_window", 5) or 5),
            imcorr_hidden_dim=int(config.get("imcorr_hidden_dim", 32) or 32),
            imcorr_max_offset=float(config.get("imcorr_max_offset", 4.0)),
            imcorr_loss_weight=float(config.get("imcorr_loss_weight", 0.01)),
            chirality_head=bool(config.get("chirality_head", False)),
            chirality_view_factored=bool(config.get("chirality_view_factored", False)),
            chirality_loss_weight=float(config.get("chirality_loss_weight", 0.0005)),
            chirality_anterior_node=config.get("chirality_anterior_node", None),
            chirality_posterior_node=config.get("chirality_posterior_node", None),
            chirality_bilateral_pairs=config.get("chirality_bilateral_pairs", None),
            chirality_feature_source=str(
                config.get("chirality_feature_source", "decoder") or "decoder"
            ),
            chirality_pos_weight=float(config.get("chirality_pos_weight", 1.0) or 1.0),
        )


class MultiInstanceConfmapsHead(Head):
    """Head for specifying multi-instance confidence maps.

    Attributes:
        part_names: List of strings specifying the part names associated with channels.
        sigma: Spread of the confidence maps.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        part_names: List[Text],
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.part_names = part_names
        self.sigma = sigma

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.part_names)

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        part_names: Optional[List[Text]] = None,
    ) -> "MultiInstanceConfmapsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head
                parameters.
            part_names: Text name of the body parts (nodes) that the head will be
                configured to produce. The number of parts determines the number of
                channels in the output. This must be provided if the `part_names`
                attribute of the configuration is not set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.part_names is not None:
            part_names = config.part_names
        elif part_names is None:
            message = "Required attribute 'part_names' is missing in the configuration or in `from_config` input."
            logger.error(message)
            raise ValueError(message)
        return cls(
            part_names=part_names,
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
        )


class PartAffinityFieldsHead(Head):
    """Head for specifying multi-instance part affinity fields.

    Attributes:
        edges: List of tuples of `(source, destination)` node names.
        sigma: Spread of the part affinity fields.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        edges: Sequence[Tuple[Text, Text]],
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.edges = edges
        self.sigma = sigma

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return int(len(self.edges) * 2)

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        edges: Optional[Sequence[Tuple[Text, Text]]] = None,
    ) -> "PartAffinityFieldsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head
                parameters.
            edges: List of 2-tuples of the form `(source_node, destination_node)` that
                define pairs of text names of the directed edges of the graph. This must
                be set if the `edges` attribute of the configuration is not set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.edges is not None:
            edges = config.edges
        return cls(
            edges=edges,
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
        )


class ClassMapsHead(Head):
    """Head for specifying class identity maps.

    Attributes:
        classes: List of string names of the classes.
        sigma: Spread of the class maps around each node.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
        class_output: How the classes map to sleap-io objects (``"track"`` /
            ``"identity"``). Carried through verbatim from the head config; unused
            by the architecture/loss. Accepted so the config can be splatted into
            the constructor. Appended AFTER the pre-existing arguments so a
            positional ``ClassMapsHead(classes, 5.0)`` still binds ``sigma``.
    """

    def __init__(
        self,
        classes: List[Text],
        sigma: float = 5.0,
        output_stride: int = 1,
        loss_weight: float = 1.0,
        class_output: str = "track",
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.classes = classes
        self.class_output = class_output
        self.sigma = sigma

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.classes)

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "sigmoid"

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        classes: Optional[List[Text]] = None,
    ) -> "ClassMapsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head parameters.
            classes: List of string names of the classes that this head will predict.
                This must be set if the `classes` attribute of the configuration is not
                set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.classes is not None:
            classes = config.classes
        return cls(
            classes=classes,
            sigma=config.sigma,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
        )


class ClassVectorsHead(Head):
    """Head for specifying classification heads.

    Attributes:
        classes: List of string names of the classes.
        num_fc_layers: Number of fully connected layers after flattening input features.
        num_fc_units: Number of units (dimensions) in fully connected layers prior to
            classification output.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
        class_output: How the classes map to sleap-io objects (``"track"`` /
            ``"identity"``). Carried through verbatim from the head config; unused
            by the architecture/loss. Accepted so the config can be splatted into
            the constructor. Appended AFTER the pre-existing arguments so a
            positional ``ClassVectorsHead(classes, 2)`` still binds
            ``num_fc_layers``.
    """

    def __init__(
        self,
        classes: List[Text],
        num_fc_layers: int = 1,
        num_fc_units: int = 64,
        global_pool: bool = True,
        output_stride: int = 1,
        loss_weight: float = 1.0,
        class_output: str = "track",
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.classes = classes
        self.class_output = class_output
        self.num_fc_layers = num_fc_layers
        self.num_fc_units = num_fc_units
        self.global_pool = global_pool

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.classes)

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "softmax"

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "categorical_crossentropy"

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        classes: Optional[List[Text]] = None,
    ) -> "ClassVectorsHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head parameters.
            classes: List of string names of the classes that this head will predict.
                This must be set if the `classes` attribute of the configuration is not
                set.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if config.classes is not None:
            classes = config.classes
        return cls(
            classes=classes,
            num_fc_layers=config.num_fc_layers,
            num_fc_units=config.num_fc_units,
            global_pool=config.global_pool,
            output_stride=config.output_stride,
            loss_weight=config.loss_weight,
        )

    def make_head(self, x_in: int) -> nn.Sequential:
        """Make head output tensor from input feature tensor.

        Args:
            x_in: An int for the input shape after applying AdaptiveMaxPool2d on dim=1, assuming inputs of shape (B, C, H, W).

        Returns:
            A `nn.Sequential` with the correct shape for the head.
        """
        from collections import OrderedDict

        module_dict = OrderedDict()

        if self.global_pool:
            module_dict[f"pre_classification_global_pool"] = nn.AdaptiveMaxPool2d(1)

        module_dict[f"pre_classification_flatten"] = nn.Flatten(start_dim=1)

        for i in range(self.num_fc_layers):
            if i == 0:
                module_dict[f"pre_classification{i}_fc"] = nn.Linear(
                    x_in, self.num_fc_units
                )
            else:
                module_dict[f"pre_classification{i}_fc"] = nn.Linear(
                    self.num_fc_units, self.num_fc_units
                )
            module_dict[f"pre_classification{i}_relu"] = get_act_fn("relu")

        module_dict[f"ClassVectorsHead"] = nn.Linear(self.num_fc_units, self.channels)
        module_dict[f"softmax"] = get_act_fn("softmax")

        return nn.Sequential(module_dict)


#: The range of GeM exponents the forward pass uses. ``p = 1`` is average pooling and
#: ``p -> inf`` approaches max pooling. The floor keeps ``1/p`` finite and the mean a
#: mean (``p <= 0`` explodes or inverts it). The cap is set by float32 underflow: a
#: channel that is non-positive everywhere pools ``eps^p`` (``eps = 1e-6``), which
#: leaves the normal float32 range (1.2e-38) above ``p ~ 6.3`` and flushes to 0 above
#: ~7.5 -- and at 0 the gradient of the ``1/p``-th root is ``0 * log(0) = NaN``, which
#: poisons ``p`` and then every weight (measured: ``p = 10`` gave a NaN ``p`` within
#: one epoch). Every embedding checkpoint trained so far learned ``p`` within 0.07 of
#: its initial 3.0.
GEM_P_MIN = 1.0
GEM_P_MAX = 6.0


class _ClampStraightThrough(torch.autograd.Function):
    """``p.clamp(lo, hi)`` whose gradient can always bring ``p`` back into range.

    A plain clamp has zero gradient outside ``[lo, hi]``, so a learnable exponent that
    steps below the floor never moves again. This passes the gradient straight
    through instead, except the part that would push an out-of-range ``p`` further
    out: a descent step moves ``p`` by ``-grad``, so below ``lo`` only a negative
    gradient passes and above ``hi`` only a positive one. ``p`` therefore cannot drift
    away while its clamped value is in use, and returns as soon as the loss asks.
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        """Clamp ``p`` to ``[lo, hi]``."""
        ctx.save_for_backward(p)
        ctx.lo, ctx.hi = lo, hi
        return p.clamp(lo, hi)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        """Pass ``grad`` unless it would push an out-of-range ``p`` further out."""
        (p,) = ctx.saved_tensors
        outward = ((p < ctx.lo) & (grad > 0)) | ((p > ctx.hi) & (grad < 0))
        return grad.masked_fill(outward, 0.0), None, None


class GeM(nn.Module):
    """Generalized-mean pooling: ``(mean(x.clamp(min=eps)^p))^(1/p)`` over HxW.

    The exponent ``p`` is learnable (init 3.0). The ``clamp(min=eps)`` BEFORE the
    fractional power guards against NaNs (a fractional power of a negative/zero base).
    Returns a flattened ``[B, C]`` tensor.

    The forward pass uses ``p`` clamped to ``[GEM_P_MIN, GEM_P_MAX]``; the stored
    parameter is the raw exponent (same state-dict key and meaning as before the
    upper bound existed, so a checkpoint whose ``p`` lies in that range produces
    exactly the output it did). During training the clamp passes its gradient
    straight through (``_ClampStraightThrough``), so ``p`` cannot get stuck at a
    bound.

    The ``eps`` floor also means a NEGATIVE activation contributes as if it were
    ``eps``: GeM pools only the positive part of each channel. That is what the
    native backbones feed it (their bottleneck ends in a ReLU). A pretrained encoder
    ends in a LayerNorm instead (about half its activations are negative); when it
    is fine-tuned it adapts and GeM costs nothing, but a FROZEN one cannot, so the
    default pool for a frozen pretrained encoder is ``avg`` -- see
    ``default_embedding_pool``.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        """Initialize the pooling layer.

        Args:
            p: Initial generalized-mean exponent (``p=1`` averages, larger ``p``
                approaches max-pooling).
            eps: Small floor applied to the activation before the power to avoid a
                fractional power of a non-positive value.
            learnable: If ``True``, ``p`` is a trainable parameter; otherwise it is a
                fixed buffer.
        """
        super().__init__()
        if learnable:
            self.p = nn.Parameter(torch.tensor(float(p)))
        else:
            self.register_buffer("p", torch.tensor(float(p)))
        self.eps = eps

    def exponent(self) -> torch.Tensor:
        """The exponent the forward pass uses: ``p`` clamped to the valid range.

        Training (train mode, autograd on, learnable ``p``) routes the clamp through
        ``_ClampStraightThrough``; everywhere else it is a plain clamp with the same
        value, which is also what ONNX export traces.
        """
        if self.training and torch.is_grad_enabled() and self.p.requires_grad:
            return _ClampStraightThrough.apply(self.p, GEM_P_MIN, GEM_P_MAX)
        return self.p.clamp(GEM_P_MIN, GEM_P_MAX)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, C, H, W]`` to ``[B, C]`` by the generalized mean over ``HxW``."""
        p = self.exponent()
        xp = x.clamp(min=self.eps).pow(p)
        return F.adaptive_avg_pool2d(xp, 1).pow(1.0 / p).flatten(1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load as usual; warn if a stored exponent lies above the forward cap."""
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        stored = state_dict.get(prefix + "p")
        if stored is not None and float(stored) > GEM_P_MAX:
            logger.warning(
                f"GeM exponent p={float(stored):.4g} in this checkpoint is above the "
                f"cap {GEM_P_MAX}; pooling now uses p={GEM_P_MAX}, so its embeddings "
                "differ from the ones it was trained with."
            )


def embedding_encoder_is_frozen(
    backbone_type: str, backbone_config, embedding_config
) -> bool:
    """Whether an `embedding` model's pooled feature comes from a frozen pretrained encoder.

    Args:
        backbone_type: The backbone type (``unet`` / ``convnext`` / ``swint`` /
            ``pretrained``).
        backbone_config: That backbone's config leaf.
        embedding_config: The ``head_configs.embedding.embedding`` leaf.

    Returns:
        ``True`` for a ``pretrained`` (HuggingFace) backbone frozen by
        ``backbone_config.pretrained.freeze`` or by the head's ``freeze_backbone``.
        The native backbones always return ``False``: their pooled feature is the
        output of randomly initialized, trainable middle blocks ending in a ReLU,
        frozen encoder or not.
    """
    from omegaconf import OmegaConf

    if backbone_type != "pretrained":
        return False
    return bool(OmegaConf.select(backbone_config, "freeze", default=False)) or bool(
        OmegaConf.select(embedding_config, "freeze_backbone", default=False)
    )


def default_embedding_pool(encoder_frozen: bool) -> str:
    """The pooling an `embedding` head uses when its config leaves ``pool`` unset.

    ``avg`` for a frozen pretrained encoder, ``gem`` for everything else. GeM floors
    its input at ``eps``, so it pools only the positive part of each channel; a
    pretrained encoder's bottleneck is LayerNorm output (DINOv2-with-registers-base
    50% negative, ConvNeXtV2-nano 55%), and a frozen one cannot adapt to that.
    Measured on the gerbil re-ID set (8 paired seeds, 3 epochs, val rank-1,
    avg - gem): frozen DINOv2-reg-base +0.042 (7/8 seeds, paired t p=0.007), frozen
    ConvNeXtV2-nano +0.046 (7/8, p=0.015); fine-tuned ConvNeXtV2-nano -0.001
    (p=0.87) and fine-tuned DINOv2-reg-base -0.035 (p=0.31; one avg seed trained
    to 0.65 against GeM's 0.91) -- so fine-tuned pretrained encoders keep GeM, as
    do the native backbones, whose bottleneck ends in a ReLU.

    Args:
        encoder_frozen: ``embedding_encoder_is_frozen(...)`` for the model.

    Returns:
        ``"avg"`` or ``"gem"``.
    """
    return "avg" if encoder_frozen else "gem"


class L2Norm(nn.Module):
    """L2-normalize along ``dim`` (so embeddings live on the unit hypersphere)."""

    def __init__(self, dim: int = 1):
        """Initialize the layer.

        Args:
            dim: Dimension along which to L2-normalize.
        """
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalize ``x`` along ``dim``."""
        return F.normalize(x, dim=self.dim)


class EmbeddingHead(Head):
    """Head for crop -> embedding-vector (re-ID) models.

    Mirrors ``ClassVectorsHead`` (a pooled, non-spatial head): ``[pool] -> Flatten ->
    num_fc_layers x (Linear+ReLU) -> Linear(embedding_dim) -> [L2Norm]``. The pooled
    feature comes from the backbone's ``middle_output`` (lone head, empty decoder).

    Attributes:
        embedding_dim: Output embedding dimensionality.
        num_fc_layers: Number of FC layers before the embedding output.
        num_fc_units: Units in the pre-embedding FC layers.
        pool: Pooling over the encoder feature map: ``gem`` | ``max`` | ``avg``.
            ``None`` means "the default for this backbone"; `Model` resolves it
            with ``default_embedding_pool`` before building the head.
        normalize: L2-normalize the output embedding.
        output_stride: Should equal the backbone max_stride (so the decoder is empty
            and the head taps ``middle_output``).
        loss_weight: Weight of the loss term for this head.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_fc_layers: int = 1,
        num_fc_units: int = 256,
        pool: str = "gem",
        normalize: bool = True,
        output_stride: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.embedding_dim = embedding_dim
        self.num_fc_layers = num_fc_layers
        self.num_fc_units = num_fc_units
        self.pool = pool
        self.normalize = normalize

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return self.embedding_dim

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "identity"

    @property
    def loss_function(self) -> str:
        """Return the loss-function name (informational).

        The contrastive loss is batch-level and is driven by the embedding
        LightningModule's ``objective``, not by this string.
        """
        return "supcon"

    @classmethod
    def from_config(cls, config: DictConfig) -> "EmbeddingHead":
        """Create this head from a head-leaf configuration."""
        return cls(
            embedding_dim=config.embedding_dim,
            num_fc_layers=config.num_fc_layers,
            num_fc_units=config.num_fc_units,
            pool=config.pool,
            normalize=config.normalize,
            output_stride=config.output_stride,
        )

    def make_head(self, x_in: int) -> nn.Sequential:
        """Make the head output module from the pooled-feature input channels.

        Args:
            x_in: Number of channels of the encoder feature map (its channel dim).

        Returns:
            An ``nn.Sequential`` mapping ``[B, x_in, H, W] -> [B, embedding_dim]``.
        """
        module_dict = OrderedDict()
        if self.pool == "gem":
            module_dict["pre_embedding_pool"] = GeM()
        elif self.pool == "max":
            module_dict["pre_embedding_pool"] = nn.AdaptiveMaxPool2d(1)
        elif self.pool == "avg":
            module_dict["pre_embedding_pool"] = nn.AdaptiveAvgPool2d(1)
        else:
            message = f"Unknown pool '{self.pool}'; choose one of gem|max|avg."
            logger.error(message)
            raise ValueError(message)

        module_dict["pre_embedding_flatten"] = nn.Flatten(start_dim=1)

        d_in = x_in
        for i in range(self.num_fc_layers):
            module_dict[f"pre_embedding{i}_fc"] = nn.Linear(d_in, self.num_fc_units)
            module_dict[f"pre_embedding{i}_relu"] = get_act_fn("relu")
            d_in = self.num_fc_units

        module_dict["EmbeddingHead"] = nn.Linear(d_in, self.embedding_dim)
        if self.normalize:
            module_dict["l2norm"] = L2Norm(dim=1)

        return nn.Sequential(module_dict)


class OffsetRefinementHead(Head):
    """Head for specifying offset refinement maps.

    Attributes:
        part_names: List of strings specifying the part names associated with channels.
        sigma_threshold: Threshold of confidence map values to use for defining the
            boundary of the offset maps.
        output_stride: Stride of the output head tensor. The input tensor is expected to
            be at the same stride.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        part_names: List[Text],
        sigma_threshold: float = 0.2,
        output_stride: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.part_names = part_names
        self.sigma_threshold = sigma_threshold

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return int(len(self.part_names) * 2)

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        part_names: Optional[List[Text]] = None,
        sigma_threshold: float = 0.2,
        loss_weight: float = 1.0,
    ) -> "OffsetRefinementHead":
        """Create this head from a set of configurations.

        Attributes:
            config: A `DictConfig` instance specifying the head parameters.
            part_names: Text name of the body parts (nodes) that the head will be
                configured to produce. The number of parts determines the number of
                channels in the output. This must be provided if the `part_names`
                attribute of the configuration is not set.
            sigma_threshold: Minimum confidence map value below which offsets will be
                replaced with zeros.
            loss_weight: Weight of the loss associated with this head.

        Returns:
            The instantiated head with the specified configuration options.
        """
        if hasattr(config, "part_names"):
            if config.part_names is not None:
                part_names = config.part_names
        elif hasattr(config, "anchor_part"):
            part_names = [config.anchor_part]
        else:
            message = "Required attribute 'part_names' is missing in the configuration."
            logger.error(message)
            raise ValueError(message)
        return cls(
            part_names=part_names,
            output_stride=config.output_stride,
            sigma_threshold=sigma_threshold,
            loss_weight=loss_weight,
        )


class SegmentationHead(Head):
    """Head for predicting binary foreground segmentation masks.

    Outputs a single-channel map with sigmoid activation representing the
    probability that each pixel belongs to any instance (foreground).

    Attributes:
        output_stride: Stride of the output head tensor.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        output_stride: int = 2,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 1

    @property
    def activation(self) -> str:
        """Return the activation function of the head output layer."""
        return "identity"

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "bce_dice"


class InstanceCenterHead(Head):
    """Head for predicting instance center heatmaps.

    Outputs a single-channel Gaussian heatmap with peaks at each instance's
    mask centroid. Similar to CentroidConfmapsHead but for mask-derived centers.

    Attributes:
        sigma: Standard deviation of the Gaussian in pixels.
        output_stride: Stride of the output head tensor.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        sigma: float = 4.0,
        output_stride: int = 2,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.sigma = sigma

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 1


class CenterOffsetHead(Head):
    """Head for predicting per-pixel offset vectors to instance centers.

    Outputs a 2-channel map where each pixel's value is (dx, dy) pointing
    from the pixel to its instance's center. Only meaningful on foreground pixels.

    Attributes:
        output_stride: Stride of the output head tensor.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        output_stride: int = 2,
        loss_weight: float = 0.1,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 2

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "smooth_l1"


class BBoxCenterHead(Head):
    """Center heatmap head of a ``bbox_centernet`` (CenterNet-style) detector.

    One channel per box category; outputs logits (the sigmoid is applied by the
    loss and the inference forward) so the bias can take the focal-loss prior
    initialization.

    Attributes:
        categories: Ordered class names, one channel each.
        output_stride: Stride of the output head tensor.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(
        self,
        categories: Sequence[Text],
        output_stride: int = 4,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)
        self.categories = list(categories)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return len(self.categories)

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "centernet_focal"


class BBoxSizeHead(Head):
    """Box size (width, height in output-grid cells) head of a ``bbox_centernet``."""

    def __init__(self, output_stride: int = 4, loss_weight: float = 0.1) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 2

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "masked_l1"


class BBoxOffsetHead(Head):
    """Sub-cell center offset head of a ``bbox_centernet``."""

    def __init__(self, output_stride: int = 4, loss_weight: float = 1.0) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_stride, loss_weight)

    @property
    def channels(self) -> int:
        """Return the number of channels in the tensor output by this head."""
        return 2

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "masked_l1"


class MultiScaleHead(Head):
    """Base class for heads that read several backbone strides at once.

    ``Model`` binds a ``MultiScaleHead`` to the feature map at every stride in
    ``output_strides`` (decoder outputs, plus the bottleneck for the deepest one)
    and calls its layer with the list of those maps, finest first.
    ``output_stride`` is the finest of them.

    Attributes:
        output_strides: Feature strides to read, finest first.
        loss_weight: Weight of the loss term for this head during optimization.
    """

    def __init__(self, output_strides: Sequence[int], loss_weight: float = 1.0):
        """Initialize the object with the specified attributes."""
        self.output_strides = sorted(int(s) for s in output_strides)
        super().__init__(self.output_strides[0], loss_weight)

    def make_head(self, x_in: Sequence[int]) -> nn.Module:
        """Make the head from the input channels of each stride, finest first."""
        message = "Subclasses must implement this method."
        logger.error(message)
        raise NotImplementedError(message)


class _SSDPredictor(nn.Module):
    """Per-level conv towers + class/box predictors of an ``SSDHead``."""

    def __init__(
        self,
        in_channels: Sequence[int],
        anchors_per_location: int,
        num_logits: int,
        head_channels: int,
        head_convs: int,
    ) -> None:
        super().__init__()
        self.anchors_per_location = anchors_per_location
        self.num_logits = num_logits
        self.towers = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.box_preds = nn.ModuleList()
        for c_in in in_channels:
            layers = []
            for i in range(head_convs):
                layers += [
                    nn.Conv2d(
                        c_in if i == 0 else head_channels, head_channels, 3, 1, 1
                    ),
                    nn.ReLU(inplace=True),
                ]
            c_out = head_channels if head_convs > 0 else c_in
            self.towers.append(nn.Sequential(*layers))
            self.cls_preds.append(
                nn.Conv2d(c_out, anchors_per_location * num_logits, 3, 1, 1)
            )
            self.box_preds.append(nn.Conv2d(c_out, anchors_per_location * 4, 3, 1, 1))

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """``[(B, C_l, h_l, w_l)]`` -> ``(B, A_total, num_logits + 4)``.

        Per level, predictions are flattened in (row, column, anchor) order, the
        order :func:`sleap_nn.data.bboxes.make_anchors` lays anchors out in.
        """
        outputs = []
        for feat, tower, cls_pred, box_pred in zip(
            features, self.towers, self.cls_preds, self.box_preds
        ):
            x = tower(feat)
            b = x.shape[0]
            cls = cls_pred(x).permute(0, 2, 3, 1).reshape(b, -1, self.num_logits)
            box = box_pred(x).permute(0, 2, 3, 1).reshape(b, -1, 4)
            outputs.append(torch.cat([cls, box], dim=-1))
        return torch.cat(outputs, dim=1)


class SSDHead(MultiScaleHead):
    """Multi-scale anchor head of a ``bbox_ssd`` (SSD-style) detector.

    At every pyramid level, a small conv tower feeds two 3x3 predictors: per anchor,
    ``len(categories) + 1`` class logits (index 0 is background) and 4 box deltas.
    The layer outputs one ``(B, A_total, len(categories) + 5)`` tensor with all
    levels' anchors concatenated (finest level first).

    Attributes:
        categories: Ordered class names (background excluded).
        anchors_per_location: Anchors at each feature-map cell.
        output_strides: Pyramid level strides, finest first.
        head_channels: Channels of each level's conv tower.
        head_convs: 3x3 conv + ReLU layers per tower.
        loss_weight: Weight of the box regression loss.
    """

    def __init__(
        self,
        categories: Sequence[Text],
        anchors_per_location: int,
        output_strides: Sequence[int],
        head_channels: int = 128,
        head_convs: int = 1,
        loss_weight: float = 1.0,
    ) -> None:
        """Initialize the object with the specified attributes."""
        super().__init__(output_strides, loss_weight)
        self.categories = list(categories)
        self.anchors_per_location = int(anchors_per_location)
        self.head_channels = int(head_channels)
        self.head_convs = int(head_convs)

    @property
    def num_logits(self) -> int:
        """Class logits per anchor (background included)."""
        return len(self.categories) + 1

    @property
    def channels(self) -> int:
        """Values predicted per anchor (class logits + 4 box deltas)."""
        return self.num_logits + 4

    @property
    def loss_function(self) -> str:
        """Return the name of the loss function to use for this head."""
        return "ssd_multibox"

    def make_head(self, x_in: Sequence[int]) -> nn.Module:
        """Make the per-level predictor from each level's input channels."""
        return _SSDPredictor(
            in_channels=list(x_in),
            anchors_per_location=self.anchors_per_location,
            num_logits=self.num_logits,
            head_channels=self.head_channels,
            head_convs=self.head_convs,
        )
