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
from loguru import logger

from sleap_nn.architectures.model import chirality_prior_context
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
        prompt_flip_idx: ``(Cp,)`` spatial prompt channel permutation for the
            mirrored pass (see
            :meth:`~sleap_nn.architectures.prompt_adapter.PromptSpec.flip_channel_idx`;
            the predictor sets it from the model's config). ``None`` keeps the
            channel order.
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
        prompt_flip_idx: Optional[torch.Tensor] = None,
        chirality_anterior_idx: Optional[int] = None,
        chirality_posterior_idx: Optional[int] = None,
        chirality_bilateral_pairs: Optional[list] = None,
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
        self.prompt_flip_idx = prompt_flip_idx
        self.chirality_anterior_idx = chirality_anterior_idx
        self.chirality_posterior_idx = chirality_posterior_idx
        self.chirality_bilateral_pairs = chirality_bilateral_pairs
        # Sign-enforcement channel permutation (falls back to ``flip_idx``), and
        # an optional deferred resolver returning ``(chirality_flip_idx,
        # anterior_idx, posterior_idx, bilateral_pairs)``: the predictor sets it
        # so the geometry is only resolved once enforcement is turned on.
        self.chirality_flip_idx: Optional[torch.Tensor] = None
        self.chirality_geometry_fn = None

    def ensure_chirality_geometry(self) -> None:
        """Run the deferred chirality geometry resolver, if any (raises on errors)."""
        fn = self.chirality_geometry_fn
        if fn is None:
            return
        perm, ant, post, pairs = fn()
        self.chirality_flip_idx = perm
        self.chirality_anterior_idx = ant
        self.chirality_posterior_idx = post
        self.chirality_bilateral_pairs = pairs
        self.chirality_geometry_fn = None

    def _apply_chirality_sign_enforce(
        self,
        peaks_BIN2: torch.Tensor,
        vals_BIN: torch.Tensor,
        pred_probpose: Optional[torch.Tensor],
        pred_point_visible: Optional[torch.Tensor] = None,
        confmaps: Optional[torch.Tensor] = None,
    ):
        """Apply optional post-hoc 2D chirality sign enforcement.

        ``confmaps`` (``(B, N, H, W)``, one crop per instance) get the same rows
        swapped as the keypoints.
        """
        sign_mode = getattr(self.postprocess_config, "chirality_sign_enforce", "none")
        if sign_mode not in ("positive", "negative"):
            return peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, confmaps
        self.ensure_chirality_geometry()
        perm = (
            self.chirality_flip_idx
            if self.chirality_flip_idx is not None
            else self.flip_idx
        )
        missing = [
            name
            for name, value in (
                ("flip_idx (bilateral pairs or skeleton symmetries)", perm),
                ("anterior node", self.chirality_anterior_idx),
                ("posterior node", self.chirality_posterior_idx),
                ("bilateral pairs", self.chirality_bilateral_pairs or None),
            )
            if value is None
        ]
        if missing:
            if not getattr(self, "_warned_chirality_sign_geometry", False):
                self._warned_chirality_sign_geometry = True
                logger.warning(
                    f"chirality_sign_enforce={sign_mode!r} requested but the "
                    f"chirality geometry could not be resolved (missing: "
                    f"{', '.join(missing)}); sign enforcement is disabled. Set "
                    "chirality_anterior_node / chirality_posterior_node / "
                    "chirality_bilateral_pairs in the confmap head config, or "
                    "name nodes 'nose' / 'tail_base' with left/right symmetries."
                )
            return peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, confmaps
        from sleap_nn.architectures.probpose import enforce_chirality_sign_torch

        peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, swapped = (
            enforce_chirality_sign_torch(
                peaks_BIN2,
                anterior_idx=int(self.chirality_anterior_idx),
                posterior_idx=int(self.chirality_posterior_idx),
                bilateral_pairs=self.chirality_bilateral_pairs,
                flip_idx=perm,
                target_sign=sign_mode,
                vals=vals_BIN,
                probpose=pred_probpose,
                point_visible=pred_point_visible,
                return_swapped=True,
            )
        )
        if swapped is not None and confmaps is not None:
            idx = torch.as_tensor(perm, dtype=torch.long, device=confmaps.device)
            sw = swapped[:, 0].to(confmaps.device)[:, None, None, None]
            confmaps = torch.where(sw, confmaps.index_select(1, idx), confmaps)
        return peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, confmaps

    def _apply_probpose(
        self,
        peaks_BIN2: torch.Tensor,
        vals_BIN: torch.Tensor,
        pred_probpose: Optional[torch.Tensor],
    ):
        """Apply ProbPose in_crop/visible gating and optional calibrated point scoring."""
        pred_point_visible = None
        cfg = self.postprocess_config
        vis_thr = cfg.probpose_vis_threshold
        if vis_thr is None and bool(cfg.probpose_drop_occluded):
            vis_thr = 0.5
        has_vis = pred_probpose is not None and pred_probpose.shape[-1] >= 2
        wants_vis = vis_thr is not None or cfg.probpose_score_mode == "visible"
        if (pred_probpose is None or (wants_vis and not has_vis)) and (
            wants_vis
            or bool(cfg.probpose_threshold)
            or cfg.probpose_score_mode != "peak"
            or cfg.probpose_save_metadata != "none"
        ):
            if not getattr(self, "_warned_probpose_unusable", False):
                self._warned_probpose_unusable = True
                logger.warning(
                    "ProbPose options are set but the model gives no "
                    + (
                        "ProbPose output"
                        if pred_probpose is None
                        else "ProbPose visibility channel"
                    )
                    + "; they are ignored for it."
                )
        if pred_probpose is not None:
            # Channel 1 (p_visible) is absent on single-channel heads; skip the
            # visibility gating and the "visible" score mode there.
            pp_thr = cfg.probpose_threshold
            if pp_thr is None:
                # Not given: with a visibility threshold, absent / out-of-crop
                # points (p_in_crop < 0.5) are dropped rather than reported as
                # occluded points with finite coordinates.
                pp_thr = 0.5 if vis_thr is not None and has_vis else 0.0
            pp_thr = float(pp_thr)
            if pp_thr > 0.0:
                absent = pred_probpose[..., 0] < pp_thr
                peaks_BIN2 = peaks_BIN2.masked_fill(absent.unsqueeze(-1), float("nan"))
                vals_BIN = vals_BIN.masked_fill(absent, float("nan"))
            if vis_thr is not None and has_vis:
                pred_point_visible = (
                    pred_probpose[..., 1] >= float(vis_thr)
                ) & torch.isfinite(peaks_BIN2).all(dim=-1)
                if bool(cfg.probpose_drop_occluded):
                    occl = ~pred_point_visible
                    peaks_BIN2 = peaks_BIN2.masked_fill(
                        occl.unsqueeze(-1), float("nan")
                    )
                    vals_BIN = vals_BIN.masked_fill(occl, float("nan"))
            score_mode = cfg.probpose_score_mode
            if score_mode != "peak":
                finite_xy = torch.isfinite(peaks_BIN2).all(dim=-1)
                if score_mode == "in_crop":
                    scored = pred_probpose[..., 0]
                elif score_mode == "visible" and has_vis:
                    scored = pred_probpose[..., 1]
                elif score_mode == "peak_x_in_crop":
                    scored = vals_BIN * pred_probpose[..., 0]
                else:
                    scored = vals_BIN
                vals_BIN = torch.where(
                    finite_xy, scored, torch.full_like(scored, float("nan"))
                )
        meta_mode = cfg.probpose_save_metadata
        probpose_metadata_mode = meta_mode if meta_mode != "none" else None
        return (
            peaks_BIN2,
            vals_BIN,
            pred_probpose,
            pred_point_visible,
            probpose_metadata_mode,
        )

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

    def _flip_packed(self, packed: torch.Tensor, n_image: int) -> torch.Tensor:
        """Mirror packed crops + prompts and swap the prompts' left/right channels.

        Args:
            packed: ``(N, 1, C + Cp, H, W)`` from :meth:`_pack_with_prompts`.
            n_image: The number of image channels ``C``.
        """
        flipped = torch.flip(packed, dims=[-1])
        index = self.prompt_flip_idx
        if index is None:
            return flipped
        n_prompt = packed.shape[2] - n_image
        if index.numel() != n_prompt:
            raise ValueError(
                f"prompt_flip_idx has {index.numel()} entries for {n_prompt} prompt "
                "channels."
            )
        if index.device != packed.device:
            # Moved once: a copy per batch would wait for all queued GPU work.
            index = self.prompt_flip_idx = index.to(packed.device)
        return torch.cat(
            [flipped[:, :, :n_image], flipped[:, :, n_image:].index_select(2, index)],
            dim=2,
        )

    def _fuse_flips(
        self, cms: torch.Tensor, cms_flipped: torch.Tensor, input_width: int
    ) -> torch.Tensor:
        """Average the confmaps of the crops and of the mirrored crops."""
        if self.flip_idx is not None and self.flip_idx.device != cms.device:
            # Moved once: a copy per batch would wait for all queued GPU work.
            self.flip_idx = self.flip_idx.to(cms.device)
        return fuse_flip_confmaps(
            cms,
            cms_flipped,
            flip_idx=self.flip_idx,
            output_stride=self.output_stride,
            input_width=input_width,
        )

    #: Per-instance auxiliary head outputs kept from the unflipped pass under
    #: flip_test (already in the unflipped pass's channel order, like the fused
    #: confmaps). Coordinate outputs (ImCorr, SimCC) are not: the fused confmaps
    #: decide the coordinates.
    _FLIP_TEST_AUX_KEYS = ("ProbPoseHead", "ProbPoseEOKS", "ChiralityHead")

    def _flip_test_outputs(self, raw: dict, fused: torch.Tensor) -> dict:
        """The fused confmaps plus the unflipped pass's auxiliary head outputs."""
        out = {self._TORCH_OUTPUT_KEY: fused}
        if isinstance(raw, dict):
            out.update({k: raw[k] for k in self._FLIP_TEST_AUX_KEYS if k in raw})
        return out

    def _run_backend(
        self, x: torch.Tensor, chirality_prior: Optional[str] = None
    ) -> dict:
        """Run ``self.backend(x)`` under the effective ``chirality_prior`` context."""
        prior = (
            chirality_prior
            if chirality_prior is not None
            else self.postprocess_config.chirality_prior
        )
        with chirality_prior_context(prior):
            return self.backend(x)

    def predict(
        self,
        crops: ImageInput,
        centroids: Optional[torch.Tensor] = None,
        instances: Optional[torch.Tensor] = None,
        centroid_vals: Optional[torch.Tensor] = None,
        prompts: Optional[torch.Tensor] = None,
        chirality_prior: Optional[str] = None,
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
            chirality_prior: Optional override for
                ``postprocess_config.chirality_prior`` (``"auto"``,
                ``"positive"``, or ``"negative"``).

        Returns:
            ``Outputs`` populated with ``pred_keypoints`` and
            ``pred_peak_values`` (and optionally ``pred_confmaps``,
            ``pred_probpose``, ``pred_probpose_eoks``, ``pred_chirality``).
        """
        if self.use_gt_peaks:
            if centroids is None or instances is None:
                raise ValueError(
                    "use_gt_peaks=True requires `centroids` and `instances` "
                    "to be passed (the layer matches each centroid to its "
                    "nearest GT instance)."
                )
            return self._predict_from_gt(centroids, instances, centroid_vals)

        prior = (
            chirality_prior
            if chirality_prior is not None
            else self.postprocess_config.chirality_prior
        )
        flip_prior = {"positive": "negative", "negative": "positive"}.get(prior, prior)
        if self.flip_test and getattr(
            getattr(self.backend, "model", None), "is_refined_peaks", False
        ):
            raise ValueError(
                "flip_test=True is not supported for refined-peaks exports "
                "(--peak-refinement window_soft_argmax), which refine peaks in-graph. "
                "Use a checkpoint or --network-only export for flip_test."
            )

        net = getattr(getattr(self.backend, "model", None), "model", None)
        if self.flip_test and getattr(net, "simcc_head", None) is not None:
            raise ValueError(
                "flip_test averages confidence maps, which a SimCC model (vit_decoder "
                "'simcc_*') does not have; turn flip_test off."
            )

        if prompts is None:
            x, info = self.preprocess(crops)
            if not self.flip_test:
                return self.postprocess(
                    self._run_backend(x, chirality_prior=prior), info
                )
            raw = self._run_backend(x, chirality_prior=prior)
            cms_flipped = self._extract_confmaps(
                self._run_backend(torch.flip(x, dims=[-1]), chirality_prior=flip_prior)
            )
            fused = self._fuse_flips(
                self._extract_confmaps(raw), cms_flipped, x.shape[-1]
            )
            return self.postprocess(self._flip_test_outputs(raw, fused), info)

        x, info = self.preprocess(crops)
        packed = self._pack_with_prompts(x, prompts)
        if not self.flip_test:
            return self.postprocess(
                self._run_backend(packed, chirality_prior=prior), info
            )
        raw = self._run_backend(packed, chirality_prior=prior)
        cms_flipped = self._extract_confmaps(
            self._run_backend(
                self._flip_packed(packed, x.shape[2]), chirality_prior=flip_prior
            )
        )
        fused = self._fuse_flips(self._extract_confmaps(raw), cms_flipped, x.shape[-1])
        return self.postprocess(self._flip_test_outputs(raw, fused), info)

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

    def _simcc_peak_scale(self) -> float:
        """Factor mapping SimCC softmax peaks to ``[0, 1]`` (`simcc_peak_scale`)."""
        from sleap_nn.architectures.simcc_head import simcc_peak_scale

        m = getattr(self.backend, "model", None)
        sigma_bins = getattr(m, "_simcc_sigma_bins", None)
        if sigma_bins is None:
            net = getattr(m, "model", m)
            spec = getattr(net, "simcc_spec", None)
            split_ratio = float(getattr(spec, "split_ratio", 2.0) or 2.0)
            sigma = float(self.postprocess_config.dark_blur_sigma or 3.0)
            sigma_bins = sigma * split_ratio
        return simcc_peak_scale(sigma_bins)

    def postprocess(self, raw_out: dict, info: PreprocInfo) -> Outputs:
        """Decode confmaps (or refined-peaks export outputs) → keypoints.

        Centered-instance returns one keypoint set per crop. The Outputs
        canonical shape is ``(B, I=1, N, 2)`` where ``I=1`` because the
        crop is per-instance. Supports both raw PyTorch / ``--network-only``
        head outputs (PascalCase logits) and exported ``RefinedPeaksONNXWrapper``
        outputs (``peaks_px``, ``peak_vals``, optional ``imcorr_xy``,
        already-sigmoided ``probpose`` / ``probpose_eoks`` / ``chirality``,
        optional ``confmaps``).
        """
        if isinstance(raw_out, dict) and "peaks_px" in raw_out:
            # RefinedPeaks exported graph: peaks_px / imcorr_xy are already in
            # crop pixel coordinates (output_stride and input_scale applied in-graph),
            # and probpose / probpose_eoks / chirality are already sigmoided.
            confmaps = raw_out.get("confmaps")
            raw_vals = raw_out["peak_vals"].detach().float()
            peaks_src = (
                raw_out["imcorr_xy"] if "imcorr_xy" in raw_out else raw_out["peaks_px"]
            )
            peaks = peaks_src.detach().float()
            thr = self.postprocess_config.peak_threshold
            if thr is not None:
                below = raw_vals < thr
                peaks = torch.where(
                    below.unsqueeze(-1).expand_as(peaks),
                    torch.full_like(peaks, float("nan")),
                    peaks,
                )
                vals = torch.where(below, torch.zeros_like(raw_vals), raw_vals)
            else:
                vals = raw_vals
            peaks = undo_eff_scale(
                peaks, info.eff_scale, eff_scale_is_identity=info.eff_scale_is_identity
            )
            peaks_BIN2 = peaks.unsqueeze(1)
            vals_BIN = vals.unsqueeze(1)

            pred_probpose = None
            if "probpose" in raw_out:
                pred_probpose = raw_out["probpose"].detach().float().unsqueeze(1)
            (
                peaks_BIN2,
                vals_BIN,
                pred_probpose,
                pred_point_visible,
                probpose_metadata_mode,
            ) = self._apply_probpose(peaks_BIN2, vals_BIN, pred_probpose)
            (
                peaks_BIN2,
                vals_BIN,
                pred_probpose,
                pred_point_visible,
                confmaps,
            ) = self._apply_chirality_sign_enforce(
                peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, confmaps
            )

            pred_probpose_eoks = None
            if "probpose_eoks" in raw_out:
                eoks_p = raw_out["probpose_eoks"].detach().float()
                if eoks_p.ndim == 1:
                    eoks_p = eoks_p.unsqueeze(-1)
                pred_probpose_eoks = eoks_p.unsqueeze(1)

            pred_chirality = None
            if "chirality" in raw_out:
                ch_p = raw_out["chirality"].detach().float()
                if ch_p.ndim == 1:
                    ch_p = ch_p.unsqueeze(-1)
                pred_chirality = ch_p.unsqueeze(1)

            outputs = Outputs(
                pred_keypoints=peaks_BIN2,
                pred_peak_values=vals_BIN,
                pred_probpose=pred_probpose,
                pred_point_visible=pred_point_visible,
                pred_probpose_eoks=pred_probpose_eoks,
                probpose_metadata_mode=probpose_metadata_mode,
                pred_chirality=pred_chirality,
                preprocess_info=info,
            )
            if self.postprocess_config.return_confmaps and confmaps is not None:
                outputs = attrs.evolve(outputs, pred_confmaps=confmaps.detach())
            return outputs

        if isinstance(raw_out, dict) and "SimCCCoords" in raw_out:
            # SimCCCoords are already refined in model-input crop pixel units.
            # Scale 1D softmax peak probability by sqrt(2*pi)*sigma_bins so a
            # peak matching the training 1D Gaussian maps to ~1.0, consistent
            # with 2D Gaussian confmap peak_threshold semantics.
            confmaps = None
            raw_vals = (
                raw_out["SimCCPeakVals"].detach().float() * self._simcc_peak_scale()
            ).clamp(0.0, 1.0)
            peaks = raw_out["SimCCCoords"].detach().float()
            thr = self.postprocess_config.peak_threshold
            if thr is not None:
                below = raw_vals < thr
                peaks = torch.where(
                    below.unsqueeze(-1).expand_as(peaks),
                    torch.full_like(peaks, float("nan")),
                    peaks,
                )
                vals = torch.where(below, torch.zeros_like(raw_vals), raw_vals)
            else:
                vals = raw_vals
        else:
            confmaps = self._extract_confmaps(raw_out)
            if isinstance(raw_out, dict) and "ImCorrCoords" in raw_out:
                # ImCorrCoords are already refined in model-input crop pixel units
                # (stride already applied); apply peak_threshold via confmap maxima.
                cm_det = confmaps.detach()
                raw_max = cm_det.reshape(cm_det.shape[0], cm_det.shape[1], -1).amax(
                    dim=-1
                )
                below = raw_max < self.postprocess_config.peak_threshold
                peaks = raw_out["ImCorrCoords"].detach().float()
                peaks = torch.where(
                    below.unsqueeze(-1).expand_as(peaks),
                    torch.full_like(peaks, float("nan")),
                    peaks,
                )
                vals = torch.where(below, torch.zeros_like(raw_max), raw_max)
            else:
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

        # Experimental ProbPose head: per-node probabilities, visibility flags,
        # optional calibrated scoring, and absent/occluded gating.
        pred_probpose = None
        if isinstance(raw_out, dict) and "ProbPoseHead" in raw_out:
            pp_logits = raw_out["ProbPoseHead"].detach().float()
            pred_probpose = torch.sigmoid(pp_logits).unsqueeze(1)  # (B, 1, N, 3)
        (
            peaks_BIN2,
            vals_BIN,
            pred_probpose,
            pred_point_visible,
            probpose_metadata_mode,
        ) = self._apply_probpose(peaks_BIN2, vals_BIN, pred_probpose)
        (
            peaks_BIN2,
            vals_BIN,
            pred_probpose,
            pred_point_visible,
            confmaps,
        ) = self._apply_chirality_sign_enforce(
            peaks_BIN2, vals_BIN, pred_probpose, pred_point_visible, confmaps
        )

        pred_probpose_eoks = None
        if isinstance(raw_out, dict) and "ProbPoseEOKS" in raw_out:
            eoks_logits = raw_out["ProbPoseEOKS"].detach().float()
            if eoks_logits.ndim == 1:
                eoks_logits = eoks_logits.unsqueeze(-1)
            pred_probpose_eoks = torch.sigmoid(eoks_logits).unsqueeze(1)  # (B, 1, 1)

        pred_chirality = None
        if isinstance(raw_out, dict) and "ChiralityHead" in raw_out:
            ch_logits = raw_out["ChiralityHead"].detach().float()
            if ch_logits.ndim == 1:
                ch_logits = ch_logits.unsqueeze(-1)
            pred_chirality = torch.sigmoid(ch_logits).unsqueeze(1)  # (B, 1, 1)

        outputs = Outputs(
            pred_keypoints=peaks_BIN2,
            pred_peak_values=vals_BIN,
            pred_probpose=pred_probpose,
            pred_point_visible=pred_point_visible,
            pred_probpose_eoks=pred_probpose_eoks,
            probpose_metadata_mode=probpose_metadata_mode,
            pred_chirality=pred_chirality,
            preprocess_info=info,
        )
        if self.postprocess_config.return_confmaps and confmaps is not None:
            outputs = attrs.evolve(outputs, pred_confmaps=confmaps.detach())
        return outputs
