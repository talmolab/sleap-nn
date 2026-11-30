"""``CenteredInstanceLayer`` — predicts keypoints from instance-centered crops.

Single-stage layer that runs a centered-instance model on
per-instance crops and decodes keypoints. Used either standalone
(testing / analysis) or composed with :class:`CentroidLayer` to form
:class:`TopDownLayer`.

The ``use_gt_peaks=True`` flag skips the centered-instance model and
instead matches each centroid to its nearest ground-truth instance,
returning the GT keypoints. Used for top-down inference when only the
centroid model is available.

The two GT fallback paths:

* :attr:`CentroidLayer.use_gt_centroids` — GT *centroids* feed cropping
  for a real centered_instance model.
* :attr:`CenteredInstanceLayer.use_gt_peaks` — GT *keypoints* fill stage
  2 when only a centroid model is available.

Each lives on the layer that owns the role the GT data plays.
"""

from __future__ import annotations

from typing import Optional

import attrs
import torch

from sleap_nn.inference.layers.backends.base import ModelBackend
from sleap_nn.inference.layers.base import ImageInput, InferenceLayer
from sleap_nn.inference.layers.configs import PostprocessConfig, PreprocessConfig
from sleap_nn.inference.ops.coord import undo_eff_scale, undo_input_scale, undo_stride
from sleap_nn.inference.ops.peaks import find_global_peaks, fuse_flip_confmaps
from sleap_nn.inference.outputs import Outputs
from sleap_nn.inference.preprocess_info import PreprocInfo


class CenteredInstanceLayer(InferenceLayer):
    """Centered-instance keypoint prediction layer.

    Args:
        backend: Runtime backend wrapping the centered-instance model.
            Required even when ``use_gt_peaks=True`` (the layer keeps the
            backend interface uniform; it just doesn't call it on the GT
            path).
        output_stride: Confmap → input-pixel stride from the head config.
        max_stride: Maximum stride the model requires the input to be
            divisible by. Padding applied bottom-right after the
            preprocess input-scale resize.
        use_gt_peaks: When ``True``, skip the model and return the GT
            keypoints from the nearest matched instance.
        flip_test: When ``True``, also run the model on the horizontally
            mirrored crops and average the two confmaps (see
            :func:`~sleap_nn.inference.ops.peaks.fuse_flip_confmaps`) before
            peak finding. Doubles the model compute.
        flip_idx: ``(n_nodes,)`` channel permutation swapping left/right nodes
            for the mirrored pass (see
            :func:`~sleap_nn.inference.ops.peaks.flip_idx_from_symmetries`).
            ``None`` keeps the channel order.
        preprocess_config / postprocess_config: Standard knobs.
    """

    _HEAD_OUTPUT_KEY: str = "CenteredInstanceConfmapsHead"

    def __init__(
        self,
        backend: ModelBackend,
        output_stride: int,
        max_stride: int = 1,
        use_gt_peaks: bool = False,
        preprocess_config: Optional[PreprocessConfig] = None,
        postprocess_config: Optional[PostprocessConfig] = None,
        flip_test: bool = False,
        flip_idx: Optional[torch.Tensor] = None,
    ) -> None:
        """Compose the layer with default empty configs when omitted."""
        super().__init__(
            backend=backend,
            preprocess_config=preprocess_config or PreprocessConfig(),
            postprocess_config=postprocess_config or PostprocessConfig(),
            output_stride=output_stride,
            max_stride=max_stride,
        )
        self.use_gt_peaks = use_gt_peaks
        self.flip_test = flip_test
        self.flip_idx = flip_idx

    @property
    def prompt_channels(self) -> int:
        """Number of spatial prompt channels expected by the wrapped model (0 if off)."""
        m = getattr(self.backend, "model", None)
        direct = getattr(m, "prompt_channels", None)
        if direct is not None:
            return int(direct or 0)
        net = getattr(m, "model", m)
        bb = getattr(net, "backbone", None)
        return int(getattr(bb, "prompt_channels", 0) or 0)

    @property
    def prompt_sigma(self) -> float:
        """Spatial prompt Gaussian sigma (crop pixels) of the wrapped model."""
        m = getattr(self.backend, "model", None)
        direct = getattr(m, "prompt_sigma", None)
        if direct is not None:
            return float(direct or 16.0)
        net = getattr(m, "model", m)
        bb = getattr(net, "backbone", None)
        return float(getattr(bb, "prompt_sigma", 16.0) or 16.0)

    @property
    def prompt_vis_power(self) -> float:
        """Visibility power applied to Stage-1 keypoint visibilities for prompts."""
        m = getattr(self.backend, "model", None)
        direct = getattr(m, "prompt_vis_power", None)
        if direct is not None:
            return float(direct or 1.0)
        net = getattr(m, "model", m)
        bb = getattr(net, "backbone", None)
        return float(getattr(bb, "prompt_vis_power", 1.0) or 1.0)

    # ──────────────────────────────────────────────────────────────────
    # predict(): model path or GT path
    # ──────────────────────────────────────────────────────────────────

    def _pack_with_prompts(
        self, x: torch.Tensor, prompts: torch.Tensor
    ) -> torch.Tensor:
        """Concatenate ``[0, 255]`` crops ``(N, 1, C, H, W)`` with ``[0, 1]`` prompts."""
        x_f = x.float()
        p = prompts.to(device=x_f.device, dtype=x_f.dtype)
        if p.ndim == 4:
            p = p.unsqueeze(1)  # (N, 1, Cp, Hp, Wp)
        if p.shape[-2:] != x_f.shape[-2:]:
            th, tw = x_f.shape[-2], x_f.shape[-1]
            ph, pw = p.shape[-2], p.shape[-1]
            if ph <= th and pw <= tw:
                p = torch.nn.functional.pad(p, (0, tw - pw, 0, th - ph))
            else:
                p4 = torch.nn.functional.interpolate(
                    p.squeeze(1), size=(th, tw), mode="bilinear", align_corners=False
                )
                p = p4.unsqueeze(1)
        return torch.cat([x_f, p], dim=2)

    def predict(
        self,
        crops: ImageInput,
        centroids: Optional[torch.Tensor] = None,
        instances: Optional[torch.Tensor] = None,
        centroid_vals: Optional[torch.Tensor] = None,
        prompts: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Run keypoint prediction.

        Args:
            crops: Per-instance crops, ``(N, C, cH, cW)`` or any shape
                accepted by :meth:`InferenceLayer._to_4d_float_tensor`.
                Ignored on the GT path (``use_gt_peaks=True``).
            centroids: ``(B, max_inst, 2)`` predicted centroids. Required
                on the GT path so the layer can match each one to its
                nearest GT instance.
            instances: ``(B, max_inst, n_nodes, 2)`` GT keypoints from a
                LabelsReader. Required on the GT path.
            centroid_vals: ``(B, max_inst)`` centroid confidences from the
                centroid model. Carried through as the instance score on the
                GT path (legacy parity — legacy reported ``score=centroid_val``);
                falls back to all-ones when not provided.
            prompts: Optional ``(N, Cp, cH, cW)`` spatial prompt tensor for
                prompt-conditioned ViT pose models.

        Returns:
            ``Outputs`` populated with ``pred_keypoints`` and
            ``pred_peak_values`` (and optionally ``pred_confmaps``).
        """
        if self.use_gt_peaks:
            if centroids is None or instances is None:
                raise ValueError(
                    "use_gt_peaks=True requires `centroids` and `instances` "
                    "to be passed (the layer matches each centroid to its "
                    "nearest GT instance)."
                )
            return self._predict_from_gt(centroids, instances, centroid_vals)
        if prompts is None:
            if not self.flip_test:
                return super().predict(crops)
            x, info = self.preprocess(crops)
            cms = self._extract_confmaps(self.backend(x))
            cms_flipped = self._extract_confmaps(self.backend(torch.flip(x, dims=[-1])))
            fused = fuse_flip_confmaps(
                cms,
                cms_flipped,
                flip_idx=self.flip_idx,
                output_stride=self.output_stride,
                input_width=x.shape[-1],
            )
            return self.postprocess({self._TORCH_OUTPUT_KEY: fused}, info)

        x, info = self.preprocess(crops)
        packed = self._pack_with_prompts(x, prompts)
        if not self.flip_test:
            return self.postprocess(self.backend(packed), info)
        cms = self._extract_confmaps(self.backend(packed))
        p_flip = torch.flip(prompts, dims=[-1])
        if p_flip.shape[-3] == 5:
            p_flip = p_flip[:, [0, 2, 1, 3, 4]]
        packed_flip = self._pack_with_prompts(torch.flip(x, dims=[-1]), p_flip)
        cms_flipped = self._extract_confmaps(self.backend(packed_flip))
        fused = fuse_flip_confmaps(
            cms,
            cms_flipped,
            flip_idx=self.flip_idx,
            output_stride=self.output_stride,
            input_width=x.shape[-1],
        )
        return self.postprocess({self._TORCH_OUTPUT_KEY: fused}, info)

    # ──────────────────────────────────────────────────────────────────
    # GT path
    # ──────────────────────────────────────────────────────────────────

    def _predict_from_gt(
        self,
        centroids: torch.Tensor,
        instances: torch.Tensor,
        centroid_vals: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Match each centroid to its nearest GT instance; return GT keypoints.

        Mirrors the legacy ``FindInstancePeaksGroundTruth.forward`` matching:
        for each centroid, find the GT instance whose nearest keypoint to
        the centroid is closest, then emit that instance's keypoints.

        When ``centroid_vals`` is given, those confidences are reported as the
        per-instance score (and ``pred_centroid_values``), matching legacy
        ``score=centroid_val``; otherwise both fall back to all-ones.
        """
        # ``centroids``: (B, max_inst, 2) — already in image-space.
        # ``instances``: (B, max_inst, n_nodes, 2) — GT keypoints.
        B, max_inst, _ = centroids.shape
        _B, _, n_nodes, _ = instances.shape

        # Distance from each centroid to each (instance, node) pair, then
        # min over nodes → distance from centroid to its nearest keypoint
        # in each candidate GT instance. Match each centroid to argmin.
        cents = centroids.unsqueeze(2).unsqueeze(3)  # (B, max_inst, 1, 1, 2)
        insts = instances.unsqueeze(1)  # (B, 1, max_inst, n_nodes, 2)
        sq = ((cents - insts) ** 2).sum(dim=-1)  # (B, max_inst, max_inst, n_nodes)
        # NaN keypoints (missing) → infinite distance so they don't win argmin.
        sq = torch.where(torch.isnan(sq), torch.full_like(sq, float("inf")), sq)
        nearest_node_dist = sq.min(dim=-1).values  # (B, max_inst_centroid, max_inst_gt)
        match_idx = nearest_node_dist.argmin(dim=-1)  # (B, max_inst_centroid)

        # Gather matched GT instance keypoints + assign full-confidence values.
        # Allocate b_idx + matched_vals on the centroids' device so the gather
        # + ``torch.where`` below don't trip the device check on cuda / mps.
        device = centroids.device
        b_idx = torch.arange(B, device=device).view(B, 1).expand(B, max_inst)
        matched_kpts = instances[b_idx, match_idx]  # (B, max_inst, n_nodes, 2)
        matched_vals = torch.ones(B, max_inst, n_nodes, device=device)

        # Centroids that were NaN-padded shouldn't pull a real GT instance —
        # mark their matched outputs back as NaN to preserve the "no peak"
        # sentinel through the final Outputs.
        nan_centroid = torch.isnan(centroids).any(dim=-1)  # (B, max_inst)
        matched_kpts = torch.where(
            nan_centroid.unsqueeze(-1).unsqueeze(-1),
            torch.full_like(matched_kpts, float("nan")),
            matched_kpts,
        )
        matched_vals = torch.where(
            nan_centroid,
            torch.full_like(matched_vals, float("nan")),
            matched_vals,
        )

        # Report the real centroid confidence as the instance score (legacy
        # parity — legacy used score=centroid_val). Fall back to all-ones when
        # the caller didn't supply centroid_vals. NaN-padded centroid slots get
        # a NaN score so empty slots don't report a spurious value.
        if centroid_vals is not None:
            cvals = centroid_vals.to(device=device, dtype=torch.float32)
        else:
            cvals = torch.ones(B, max_inst, device=device)
        cvals = torch.where(nan_centroid, torch.full_like(cvals, float("nan")), cvals)

        return Outputs(
            pred_keypoints=matched_kpts,
            pred_peak_values=matched_vals,
            pred_centroids=centroids,
            pred_centroid_values=cvals,
            instance_scores=cvals,
        )

    # ──────────────────────────────────────────────────────────────────
    # Model path: postprocess (preprocess inherited from InferenceLayer)
    # ──────────────────────────────────────────────────────────────────

    def postprocess(self, raw_out: dict, info: PreprocInfo) -> Outputs:
        """Decode confmaps → keypoints; un-scale; reshape to canonical shape.

        Centered-instance returns one keypoint set per crop. The Outputs
        canonical shape is ``(B, I=1, N, 2)`` where ``I=1`` because the
        crop is per-instance. Always runs the torch decode path: this layer
        is only built with a ``TorchBackend``; the exported path uses
        :class:`ExportedCenteredInstanceLayer` (no double coord ladder; #584).
        """
        confmaps = self._extract_confmaps(raw_out)
        peaks, vals = find_global_peaks(
            confmaps.detach(),
            threshold=self.postprocess_config.peak_threshold,
            refinement=self.postprocess_config.resolve_refinement(auto="dark"),
            dark_blur_sigma=self.postprocess_config.dark_blur_sigma,
            integral_patch_size=self.postprocess_config.integral_patch_size,
        )

        peaks = undo_stride(peaks, info.output_stride)
        peaks = undo_input_scale(peaks, info.input_scale)
        peaks = undo_eff_scale(
            peaks, info.eff_scale, eff_scale_is_identity=info.eff_scale_is_identity
        )

        peaks_BIN2 = peaks.unsqueeze(1)
        vals_BIN = vals.unsqueeze(1)

        # Experimental ProbPose head: per-node probabilities, and (with
        # `probpose_threshold > 0`) points it calls not in the crop are dropped.
        pred_probpose = None
        if isinstance(raw_out, dict) and "ProbPoseHead" in raw_out:
            pp_logits = raw_out["ProbPoseHead"].detach().float()
            pred_probpose = torch.sigmoid(pp_logits).unsqueeze(1)  # (B, 1, N, 3)
            pp_thr = float(self.postprocess_config.probpose_threshold or 0.0)
            if pp_thr > 0.0:
                absent = pred_probpose[..., 0] < pp_thr  # (B, 1, N)
                peaks_BIN2 = peaks_BIN2.masked_fill(absent.unsqueeze(-1), float("nan"))
                vals_BIN = vals_BIN.masked_fill(absent, float("nan"))

        outputs = Outputs(
            pred_keypoints=peaks_BIN2,
            pred_peak_values=vals_BIN,
            pred_probpose=pred_probpose,
            preprocess_info=info,
        )
        if self.postprocess_config.return_confmaps and confmaps is not None:
            outputs = attrs.evolve(outputs, pred_confmaps=confmaps.detach())
        return outputs
