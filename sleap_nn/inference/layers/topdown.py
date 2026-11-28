"""``TopDownLayer`` — composes ``CentroidLayer`` + ``CenteredInstanceLayer``.

Two-stage layer that detects instances by centroid, crops around each
centroid, runs a centered-instance model on the crops, and lifts the
crop-local keypoints back into image space via :func:`add_crop_offset`.

Stage layout:

* **Stage A** — :class:`CentroidLayer` decides which centroids survive
  (peak threshold + max_instances cap).
* **Stage B** — this class optionally NaN-prunes centroid slots before
  stage 2 (avoids running the model on garbage crops) and optionally
  applies bbox-IoU NMS on close-together centroids (``centroid_nms``).
* **Stage C** — :class:`CenteredInstanceLayer` predicts keypoints per
  crop. Crop-local peaks are then added to the bbox top-left to land in
  full-image coordinates.

Stage 1 can also be a box detector
(:class:`~sleap_nn.inference.layers.bbox.BBoxStageLayer`), which reports box
centers as centroids. Crops are then either the usual fixed-size windows centered
on the box centers, or -- with ``bbox_crop`` (``preprocessing.crop_mode="bbox"``)
-- each box resized to the crop by the same rule the centered-instance model was
trained with (:class:`~sleap_nn.data.instance_cropping.BBoxCropSpec`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import attrs
import torch

from sleap_nn.data.instance_cropping import (
    BBoxCropSpec,
    crop_windows,
    letterbox_crops,
    make_centered_bboxes,
    points_from_crop,
    points_to_crop,
    window_corners,
)
from sleap_nn.inference.layers.backends.torch_backend import TorchBackend
from sleap_nn.inference.layers.base import ImageInput, InferenceLayer
from sleap_nn.inference.layers.centered_instance import CenteredInstanceLayer
from sleap_nn.inference.layers.centroid import CentroidLayer
from sleap_nn.inference.ops.coord import add_crop_offset
from sleap_nn.inference.ops.crops import crop_bboxes
from sleap_nn.inference.outputs import Outputs


class TopDownLayer:
    """Composed centroid + centered-instance two-stage inference layer.

    Args:
        centroid_layer: Pre-built :class:`CentroidLayer`.
        centered_instance_layer: Pre-built :class:`CenteredInstanceLayer`.
        crop_size: ``(crop_h, crop_w)`` of the per-instance crop. Must
            match the centered_instance model's training crop size.
        centroid_nms: When ``True``, deduplicate overlapping centroids by
            bbox IoU before running stage 2. Useful for close-together
            animals where the centroid model emits two centroids per
            animal.
        centroid_nms_threshold: bbox-IoU threshold for the centroid NMS.
        return_crops: When ``True``, store the per-instance crops on
            ``Outputs.crops`` as a ``(B, I, C, cH, cW)`` tensor.
            Disabled by default to save memory.
        bbox_crop: Box-scaled crops (``preprocessing.crop_mode="bbox"``): resize
            each stage-1 box to ``crop_size`` by this rule instead of cutting a
            fixed window around its center. Needs a stage 1 that reports boxes
            (:class:`~sleap_nn.inference.layers.bbox.BBoxStageLayer`).
        crop_max_hw: ``(max_height, max_width)`` the frame is size-matched to
            before cropping -- the crop-consuming model's training target. When
            ``None``, stage 1's own size matcher is reused (the historical
            centroid behavior).

    Notes:
        Not an :class:`InferenceLayer` subclass — composes two layers
        rather than wrapping a single backend. Same ``predict()`` /
        ``__call__`` surface; no ``preprocess`` / ``postprocess`` because
        the inner layers own those.
    """

    def __init__(
        self,
        centroid_layer: CentroidLayer,
        centered_instance_layer: CenteredInstanceLayer,
        crop_size: Tuple[int, int],
        centroid_nms: bool = False,
        centroid_nms_threshold: float = 0.5,
        return_crops: bool = False,
        bbox_crop: Optional[BBoxCropSpec] = None,
        crop_max_hw: Optional[Tuple[Optional[int], Optional[int]]] = None,
        prompt_vis_power: Optional[float] = None,
    ) -> None:
        """Stash the inner layers and crop knobs."""
        self.centroid_layer = centroid_layer
        self.centered_instance_layer = centered_instance_layer
        self.crop_size = crop_size
        self.centroid_nms = centroid_nms
        self.centroid_nms_threshold = centroid_nms_threshold
        self.return_crops = return_crops
        self.bbox_crop = bbox_crop
        self.crop_max_hw = crop_max_hw
        if prompt_vis_power is None:
            prompt_vis_power = float(
                getattr(centered_instance_layer, "prompt_vis_power", 1.0) or 1.0
            )
        self.prompt_vis_power = float(prompt_vis_power)

    # Defaults for subclasses whose __init__ does not take the box-stage knobs (the
    # predictor sets them on the instance when stage 1 is a box detector).
    bbox_crop: Optional[BBoxCropSpec] = None
    crop_max_hw: Optional[Tuple[Optional[int], Optional[int]]] = None
    prompt_vis_power: float = 1.0

    def predict(
        self,
        image: ImageInput,
        instances: Optional[torch.Tensor] = None,
        instance_boxes: Optional[torch.Tensor] = None,
        frame_boxes: Optional[torch.Tensor] = None,
        frame_box_scores: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Run stage 1 → stage B → stage 2 → coord lift.

        Args:
            image: Full-image input. Same shape contract as
                :class:`InferenceLayer._to_4d_float_tensor`.
            instances: Optional GT instances. Required when either inner
                layer has its corresponding ``use_gt_*`` flag set.
            instance_boxes: Optional ``(B, max_inst, 4)`` GT boxes aligned with
                ``instances``, for a GT-box stage 1 (derived from ``instances``
                when absent).
            frame_boxes: Optional ``(B, K, 4)`` xyxy boxes per frame for a
                given-box stage 1 (``BBoxStageLayer(use_given_boxes=True)``).
            frame_box_scores: Optional ``(B, K)`` scores of ``frame_boxes``.

        Returns:
            ``Outputs`` populated with ``pred_keypoints`` (image-space),
            ``pred_peak_values``, ``pred_centroids``,
            ``pred_centroid_values``, and ``instance_bboxes``.
        """
        # Stage 1: centroids.
        if getattr(self.centroid_layer, "use_given_boxes", False):
            centroid_out = self.centroid_layer.predict(
                image, boxes=frame_boxes, box_scores=frame_box_scores
            )
        elif not self.centroid_layer.use_gt_centroids:
            centroid_out = self.centroid_layer.predict(image)
        elif getattr(self.centroid_layer, "use_gt_boxes", False):
            centroid_out = self.centroid_layer.predict(
                image, instances=instances, boxes=instance_boxes
            )
        else:
            centroid_out = self.centroid_layer.predict(image, instances=instances)
        centroids = centroid_out.pred_centroids
        centroid_vals = centroid_out.pred_centroid_values
        if centroids is None:
            return Outputs()

        B, max_inst, _ = centroids.shape

        # Stage B.1: drop NaN centroids (no model time on garbage crops).
        valid_mask = ~torch.isnan(centroids).any(dim=-1)  # (B, max_inst)

        # Stage B.2: optional centroid-NMS.
        if self.centroid_nms:
            valid_mask = valid_mask & self._centroid_nms_mask(
                centroids, centroid_vals, valid_mask
            )

        # Branch: GT-keypoints path doesn't need a real centered_instance
        # forward — it just matches centroids to GT and emits matched kpts.
        if self.centered_instance_layer.use_gt_peaks:
            if instances is None:
                raise ValueError(
                    "TopDownLayer with use_gt_peaks=True requires `instances`."
                )
            return self.centered_instance_layer.predict(
                crops=None,
                centroids=centroids,
                instances=instances,
                centroid_vals=centroid_vals,
            )

        # Stage 2: crop + run centered-instance model + un-crop.
        # Crops must be extracted from the **sized** image
        # (post-centroid sizematcher),
        # not from the raw frame, because the centered_instance model was
        # trained on crops from sized frames. The same applies to centroid
        # coordinates used for bbox construction.
        #
        # Steps:
        # 1. Re-apply the centroid layer's sizematcher to the raw image to
        #    obtain ``x_sized`` and per-sample ``eff_scale``.
        # 2. Convert ``centroids`` (in original-image space) back to sized
        #    space by multiplying by ``eff_scale``.
        # 3. Crop + run stage 2 in sized space.
        # 4. Divide final keypoints + bboxes by ``eff_scale`` to land in
        #    original-image space.
        x_raw = self.centroid_layer._to_4d_tensor(image)
        x_sized, eff_scale = self._sizematch_like_centroid_layer(x_raw)
        crop_device = self._crop_device()
        if crop_device is not None:
            # Crop on the stage-2 GPU: cutting crops out of full CPU frames was
            # ~10x slower than the rest of top-down inference on COCO.
            x_sized = x_sized.to(crop_device, non_blocking=True)
        sized_centroids = centroids * eff_scale.view(-1, 1, 1).to(centroids.device)
        boxes = centroid_out.pred_bboxes
        stage_2_kwargs = {}
        if self.bbox_crop is not None:
            if boxes is None:
                raise ValueError(
                    "Box-scaled crops (crop_mode='bbox') need a stage 1 that reports "
                    "boxes: a bbox_centernet / bbox_ssd detector, or GT boxes."
                )
            stage_2_kwargs["boxes"] = boxes * eff_scale.view(-1, 1, 1).to(boxes.device)
        if (
            getattr(self.centered_instance_layer, "prompt_channels", 0) > 0
            and centroid_out.pred_bbox_keypoints is not None
        ):
            stage_2_kwargs["bbox_keypoints"] = (
                centroid_out.pred_bbox_keypoints
                * eff_scale.view(-1, 1, 1, 1).to(
                    centroid_out.pred_bbox_keypoints.device
                )
            )
            stage_2_kwargs["bbox_keypoint_vis"] = centroid_out.pred_bbox_keypoint_vis
        out = self._run_stage_2(
            x_sized,
            sized_centroids,
            centroid_vals,
            valid_mask,
            eff_scale=eff_scale,
            **stage_2_kwargs,
        )
        if boxes is not None and not self.centroid_layer.use_gt_centroids:
            # Keep the detections that seeded the crops (packaged as
            # PredictedBoundingBox, linked to the instances they produced),
            # plus any canonical detector keypoints/visibilities for downstream use.
            device = (
                out.pred_keypoints.device
                if out.pred_keypoints is not None
                else boxes.device
            )
            keep = valid_mask.to(boxes.device)
            extra = {}
            if centroid_out.pred_bbox_keypoints is not None:
                extra["pred_bbox_keypoints"] = (
                    centroid_out.pred_bbox_keypoints.masked_fill(
                        ~keep[..., None, None], float("nan")
                    ).to(device)
                )
            if centroid_out.pred_bbox_keypoint_vis is not None:
                extra["pred_bbox_keypoint_vis"] = (
                    centroid_out.pred_bbox_keypoint_vis.masked_fill(
                        ~keep[..., None], float("nan")
                    ).to(device)
                )
            out = attrs.evolve(
                out,
                pred_bboxes=boxes.masked_fill(~keep[..., None], float("nan")).to(
                    device
                ),
                pred_bbox_scores=centroid_out.pred_bbox_scores.masked_fill(
                    ~keep, float("nan")
                ).to(device),
                pred_bbox_classes=centroid_out.pred_bbox_classes.masked_fill(
                    ~keep, -1
                ).to(device),
                **extra,
            )
        return out

    def _crop_device(self) -> Optional[torch.device]:
        """The CUDA device to cut stage-2 crops on, or ``None`` to crop in place.

        The sized frame moves to the device the stage-2 PyTorch model runs on,
        so cropping (a gather, or ``grid_sample`` for box-scaled crops) runs
        there and the crops are already where the model needs them. ``None``
        (crop wherever the frame is, as before) when stage 2 is not a CUDA
        :class:`TorchBackend` (CPU, MPS, exported models), and when stage 2
        resamples its crops (``scale`` / ``max_height`` / ``max_width`` in its
        preprocessing): a ``uint8`` resize on the GPU rounds some pixels 1
        grey level differently than on the CPU, which would change outputs.
        """
        backend = getattr(self.centered_instance_layer, "backend", None)
        if not isinstance(backend, TorchBackend):
            return None
        device = torch.device(backend.device)
        if device.type != "cuda":
            return None
        cfg = getattr(self.centered_instance_layer, "preprocess_config", None)
        if cfg is not None and (
            cfg.scale != 1.0 or cfg.max_height is not None or cfg.max_width is not None
        ):
            return None
        return device

    def _sizematch_like_centroid_layer(
        self, x_raw: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Re-apply the centroid layer's sizematcher to a raw image.

        Returns ``(x_sized, eff_scale)`` where ``eff_scale`` is the per-
        sample scale factor used by the centroid layer's preprocess. If
        ``max_height``/``max_width`` aren't set on the centroid layer's
        ``preprocess_config``, this is a no-op (eff_scale=1).
        """
        from sleap_nn.data.resizing import apply_sizematcher

        if self.crop_max_hw is not None:
            max_height, max_width = self.crop_max_hw
        else:
            cfg = self.centroid_layer.preprocess_config
            max_height, max_width = cfg.max_height, cfg.max_width
        B = x_raw.shape[0]
        if max_height is None and max_width is None:
            return x_raw, torch.ones(B, dtype=torch.float32, device=x_raw.device)

        x_sized, scale = apply_sizematcher(
            x_raw, max_height, max_width, warn="info"
        )
        eff_scale = torch.full(
            (B,), float(scale), dtype=torch.float32, device=x_sized.device
        )
        return x_sized, eff_scale

    # ──────────────────────────────────────────────────────────────────
    # Stage 2: crop extraction + centered-instance forward + un-crop
    # ──────────────────────────────────────────────────────────────────

    def _run_stage_2(
        self,
        image_4d: torch.Tensor,
        centroids: torch.Tensor,
        centroid_vals: torch.Tensor,
        valid_mask: torch.Tensor,
        eff_scale: Optional[torch.Tensor] = None,
        boxes: Optional[torch.Tensor] = None,
        bbox_keypoints: Optional[torch.Tensor] = None,
        bbox_keypoint_vis: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Crop around valid centroids, run model, lift back to image space.

        ``image_4d`` and ``centroids`` are expected in **sized** space (after
        the centroid layer's sizematcher). After cropping + stage-2 forward,
        the final keypoints + bboxes are divided by per-sample ``eff_scale``
        to land in original-image space. ``pred_centroids`` on the returned
        ``Outputs`` is in original space too (callers pass the sized
        centroids in for cropping; we store the original-space version).

        With ``self.bbox_crop``, ``boxes`` (``(B, max_inst, 4)``, sized space) are
        resized to the crop instead (:class:`BBoxCropSpec`), and keypoints are
        mapped back through the same window.
        """
        B, max_inst, _ = centroids.shape
        crop_h, crop_w = self.crop_size

        # Flatten valid (b, i) pairs into per-crop indices.
        valid_idx = valid_mask.nonzero(as_tuple=False)  # (n_valid, 2) — (b, i)
        n_valid = valid_idx.shape[0]

        if eff_scale is None:
            eff_scale = torch.ones(B, dtype=torch.float32, device=centroids.device)
        else:
            eff_scale = eff_scale.to(centroids.device)

        # Centroids passed in are in sized space (so cropping is correct);
        # store the original-space centroids on the ``Outputs`` for downstream
        # callers (matches the legacy ``pred_centroids`` contract).
        centroids_in_image_space = centroids / eff_scale.view(-1, 1, 1)

        if n_valid == 0:
            # Nothing to crop. Return all-NaN keypoints with the right shape.
            n_nodes = self._infer_n_nodes()
            return Outputs(
                pred_keypoints=torch.full(
                    (B, max_inst, n_nodes, 2), float("nan"), device=centroids.device
                ),
                pred_peak_values=torch.full(
                    (B, max_inst, n_nodes), float("nan"), device=centroids.device
                ),
                pred_centroids=centroids_in_image_space,
                pred_centroid_values=centroid_vals,
                instance_scores=centroid_vals,
            )

        # Per-crop centroid coords (n_valid, 2) — sized space, for cropping.
        valid_centroids = centroids[valid_idx[:, 0], valid_idx[:, 1]]
        sample_inds = valid_idx[:, 0]  # (n_valid,)
        # Per-crop eff_scale, for converting final keypoints to image space.
        per_crop_eff_scale = eff_scale[sample_inds]  # (n_valid,)

        # Build bboxes (n_valid, 4, 2) and crop the source image.
        windows = scales = None
        if self.bbox_crop is not None:
            valid_boxes = boxes[valid_idx[:, 0], valid_idx[:, 1]].float()
            # Non-square crops (`crop_size: [h, w]`) use the same window rule as
            # training (`bbox_crop_windows`), so pass both sides.
            windows, scales, keep_half = self.bbox_crop.windows(
                valid_boxes, (crop_h, crop_w)
            )
            crops = crop_windows(image_4d, windows, sample_inds, (crop_h, crop_w))
            if self.bbox_crop.aspect == "letterbox":
                crops = letterbox_crops(crops, keep_half)
            if not torch.is_floating_point(image_4d):
                # Quantize like the (uint8) training crops.
                crops = crops.round().clamp(0, 255).to(image_4d.dtype)
            # Crop corners in keypoint coordinates, for `instance_bboxes`.
            bboxes = window_corners(windows) - 0.5
        else:
            bboxes = make_centered_bboxes(valid_centroids, crop_h, crop_w)
            crops = crop_bboxes(
                image_4d, bboxes, sample_inds, crop_size=(crop_h, crop_w)
            )

        # Optional spatial prompt rendering from Stage-1 canonical keypoints.
        prompts = None
        if (
            bbox_keypoints is not None
            and getattr(self.centered_instance_layer, "prompt_channels", 0) > 0
        ):
            from sleap_nn.architectures.prompt_adapter import render_spatial_prompt

            valid_kpts = bbox_keypoints[valid_idx[:, 0], valid_idx[:, 1]].to(
                device=crops.device, dtype=torch.float32
            )
            if bbox_keypoint_vis is not None:
                valid_vis = bbox_keypoint_vis[valid_idx[:, 0], valid_idx[:, 1]].to(
                    device=crops.device, dtype=torch.float32
                )
            else:
                valid_vis = None
            if windows is not None:
                crop_kpts = points_to_crop(
                    valid_kpts,
                    windows.to(device=crops.device, dtype=torch.float32),
                    scales.to(device=crops.device, dtype=torch.float32),
                )
            else:
                crop_kpts = valid_kpts - bboxes[:, 0:1, :].to(
                    device=crops.device, dtype=torch.float32
                )
            vis_power = float(getattr(self, "prompt_vis_power", 1.0) or 1.0)
            if valid_vis is not None and vis_power != 1.0:
                valid_vis = valid_vis.clamp(0.0, 1.0).pow(vis_power)
            prompts = render_spatial_prompt(
                crop_kpts,
                valid_vis,
                (crop_h, crop_w),
                sigma=self.centered_instance_layer.prompt_sigma,
            )

        # Run centered-instance model on the crops.
        stage2_out = self._predict_crops(crops, valid_mask, prompts=prompts)

        # All downstream arithmetic + scatter must run on the device where the
        # centered-instance model actually executed. In the GT-centroid path the
        # centroids / eff_scale / valid_mask arrive on CPU while the model runs on
        # cuda (or mps), so normalize every metadata tensor onto the model device
        # here to avoid cross-device RuntimeErrors (#530 audit F-CUDA: crashes at
        # the per_crop_eff_scale divide and the instance_scores scatter).
        device = stage2_out.pred_keypoints.device
        valid_idx = valid_idx.to(device)
        per_crop_eff_scale = per_crop_eff_scale.to(device)
        centroid_vals = centroid_vals.to(device)
        centroids_in_image_space = centroids_in_image_space.to(device)
        bboxes = bboxes.to(device)

        # ``stage2_out.pred_keypoints`` shape: ``(n_valid, 1, n_nodes, 2)``;
        # squeeze the ``I=1`` instance dim so ``add_crop_offset`` (which is
        # written for ``(N, n_nodes, 2)``) broadcasts cleanly.
        stage2_kpts_3d = stage2_out.pred_keypoints.squeeze(1)  # (n_valid, n_nodes, 2)
        if windows is not None:
            stage2_kpts_sized = points_from_crop(
                stage2_kpts_3d, windows.to(device), scales.to(device)
            )
        else:
            crop_topleft = bboxes[:, 0, :]  # (n_valid, 2)
            stage2_kpts_sized = add_crop_offset(stage2_kpts_3d, crop_topleft)

        # Sized-space → image-space.
        stage2_kpts_img = stage2_kpts_sized / per_crop_eff_scale.view(-1, 1, 1)
        bboxes_img = bboxes / per_crop_eff_scale.view(-1, 1, 1)

        # Scatter (n_valid, ...) back into (B, max_inst, ...). Invalid slots
        # stay NaN (the canonical "no peak" sentinel). Allocate on the model's
        # device so the scatter from device-resident stage-2 tensors doesn't
        # raise on non-CPU runtimes (cuda / mps).
        device = stage2_kpts_img.device
        n_nodes = stage2_kpts_img.shape[-2]
        full_kpts = torch.full((B, max_inst, n_nodes, 2), float("nan"), device=device)
        full_crop_kpts = torch.full(
            (B, max_inst, n_nodes, 2), float("nan"), device=device
        )
        full_vals = torch.full((B, max_inst, n_nodes), float("nan"), device=device)
        full_kpts[valid_idx[:, 0], valid_idx[:, 1]] = stage2_kpts_img
        full_crop_kpts[valid_idx[:, 0], valid_idx[:, 1]] = stage2_kpts_3d
        full_vals[valid_idx[:, 0], valid_idx[:, 1]] = (
            stage2_out.pred_peak_values.squeeze(1)
        )

        # Reshape bboxes back to (B, max_inst, 4, 2) for downstream debug.
        full_bboxes = torch.full((B, max_inst, 4, 2), float("nan"), device=device)
        full_bboxes[valid_idx[:, 0], valid_idx[:, 1]] = bboxes_img

        # Optionally scatter crops into (B, max_inst, C, cH, cW).
        full_crops = None
        if self.return_crops:
            C = crops.shape[1]
            crops_on_device = crops.to(device)
            full_crops = torch.zeros(
                (B, max_inst, C, crop_h, crop_w),
                dtype=crops.dtype,
                device=device,
            )
            full_crops[valid_idx[:, 0], valid_idx[:, 1]] = crops_on_device

        # Instance scores: use stage-2 instance_scores when present, otherwise
        # fall back to centroid confidence. For multi-class top-down the inner
        # layer leaves ``instance_scores`` unset (so we land in the centroid
        # fallback here — legacy ``score = centroid_val``,
        # predictors.py:3808-3880) and instead carries the class probability in
        # ``instance_tracking_scores`` (scattered below as the tracking score).
        if stage2_out.instance_scores is not None:
            full_instance_scores = torch.full(
                (B, max_inst), float("nan"), device=device
            )
            full_instance_scores[valid_idx[:, 0], valid_idx[:, 1]] = (
                stage2_out.instance_scores.squeeze(1).to(device)
            )
        else:
            full_instance_scores = centroid_vals

        # Multi-class identity: scatter the per-instance class index and the
        # class-probability tracking score into the (B, max_inst, ...) layout.
        # Plain top-down leaves both ``None`` (no class fields).
        #
        # CRITICAL parity detail: the class assignment (Hungarian matching in
        # ``get_class_inds_from_vectors``) must run PER FRAME, not jointly over
        # all crops in the batch. Legacy ``TopDownMultiClass`` classifies each
        # frame's crops independently (topdown.py:723-733 invoked once per
        # frame). The composed multi-class inner layer instead hands us the raw
        # per-crop class vectors in ``pred_class_probs`` (shape
        # ``(n_valid, 1, n_classes)``); we group those by frame (``sample_inds``)
        # and classify each group here so cross-frame crops never compete for
        # the same class slot.
        full_class_inds = None
        full_tracking_scores = None
        full_class_vectors = None
        # Whether the caller requested the raw class vectors on the output
        # (predict-time return_class_vectors override, #583). Without scattering
        # them here, the composed top-down output silently dropped them.
        want_class_vectors = getattr(
            getattr(self.centered_instance_layer, "postprocess_config", None),
            "return_class_vectors",
            False,
        )
        if stage2_out.pred_class_probs is not None:
            from sleap_nn.inference.ops.identity import get_class_inds_from_vectors

            n_cls_nodes = full_vals.shape[-1]
            full_class_inds = torch.full(
                (B, max_inst, n_cls_nodes), -1, dtype=torch.int64, device=device
            )
            full_tracking_scores = torch.full(
                (B, max_inst), float("nan"), device=device
            )
            # Raw per-crop softmax vectors aligned with ``valid_idx`` rows.
            crop_class_vectors = stage2_out.pred_class_probs.squeeze(1)  # (n_valid, C)
            if want_class_vectors:
                n_classes = int(crop_class_vectors.shape[-1])
                full_class_vectors = torch.full(
                    (B, max_inst, n_classes), float("nan"), device=device
                )
            crop_b = valid_idx[:, 0]
            crop_i = valid_idx[:, 1]
            for b in torch.unique(crop_b):
                rows = (crop_b == b).nonzero(as_tuple=False).flatten()
                vecs = crop_class_vectors[rows]  # (n_crops_in_frame, C)
                cls_inds, cls_probs = get_class_inds_from_vectors(vecs)
                cls_inds = cls_inds.to(device)
                cls_probs = cls_probs.to(device)
                inst_slots = crop_i[rows]
                # Per-instance class index, broadcast across the node axis to
                # match the ``(B, I, N)`` ``pred_class_inds`` contract.
                full_class_inds[b, inst_slots] = cls_inds.view(-1, 1).expand(
                    -1, n_cls_nodes
                )
                full_tracking_scores[b, inst_slots] = cls_probs
                if full_class_vectors is not None:
                    full_class_vectors[b, inst_slots] = vecs.to(device)

        return Outputs(
            pred_keypoints=full_kpts,
            pred_crop_keypoints=full_crop_kpts,
            pred_peak_values=full_vals,
            pred_centroids=centroids_in_image_space,
            pred_centroid_values=centroid_vals,
            instance_scores=full_instance_scores,
            instance_tracking_scores=full_tracking_scores,
            instance_bboxes=full_bboxes,
            pred_class_inds=full_class_inds,
            pred_class_vectors=full_class_vectors,
            crops=full_crops,
        )

    def _predict_crops(
        self,
        crops: torch.Tensor,
        valid_mask: torch.Tensor,
        prompts: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Run the stage-2 model on ``crops`` (one per valid stage-1 slot).

        A compiled ``TorchBackend`` automatically pads each crop batch to the
        tightest power-of-2 bucket in its bucket ladder (no monotonic floor and
        no per-batch host sync on ``valid_mask``), cutting the pad crops off
        again inside the backend so they never produce instances.
        """
        _ = valid_mask
        if prompts is not None:
            return self.centered_instance_layer.predict(crops, prompts=prompts)
        return self.centered_instance_layer.predict(crops)

    # ──────────────────────────────────────────────────────────────────
    # Stage B: optional centroid NMS
    # ──────────────────────────────────────────────────────────────────

    def _centroid_nms_mask(
        self,
        centroids: torch.Tensor,
        centroid_vals: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Greedy bbox-IoU NMS on per-batch centroids, returns a kept-mask."""
        B, max_inst, _ = centroids.shape
        crop_h, crop_w = self.crop_size
        keep = torch.ones_like(valid_mask)

        for b in range(B):
            valid_b = valid_mask[b].nonzero(as_tuple=False).flatten()
            if valid_b.numel() <= 1:
                continue
            ctr_b = centroids[b, valid_b]  # (k, 2)
            val_b = centroid_vals[b, valid_b]  # (k,)
            order = val_b.argsort(descending=True)
            ordered = valid_b[order]
            ordered_ctr = ctr_b[order]
            kept_local: list[int] = []
            kept_ctr: list[torch.Tensor] = []
            for i, ci in enumerate(ordered_ctr):
                if any(
                    self._bbox_iou(ci, kc, crop_h, crop_w) > self.centroid_nms_threshold
                    for kc in kept_ctr
                ):
                    keep[b, ordered[i]] = False
                    continue
                kept_ctr.append(ci)
                kept_local.append(int(ordered[i].item()))
        return keep

    @staticmethod
    def _bbox_iou(c1: torch.Tensor, c2: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """IoU between two centered bboxes of shape ``(h, w)``."""
        half_h, half_w = h / 2.0, w / 2.0
        a_y1, a_x1 = c1[1] - half_h, c1[0] - half_w
        a_y2, a_x2 = c1[1] + half_h, c1[0] + half_w
        b_y1, b_x1 = c2[1] - half_h, c2[0] - half_w
        b_y2, b_x2 = c2[1] + half_h, c2[0] + half_w
        inter_h = (torch.minimum(a_y2, b_y2) - torch.maximum(a_y1, b_y1)).clamp(min=0)
        inter_w = (torch.minimum(a_x2, b_x2) - torch.maximum(a_x1, b_x1)).clamp(min=0)
        inter = inter_h * inter_w
        union = 2.0 * (h * w) - inter
        return inter / union

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    def _infer_n_nodes(self) -> int:
        """Best-effort guess of the skeleton node count from the inner model.

        Reads the output channels of the confmap head (the model's first
        ``head_layers`` entry): scanning the whole model would hit the backbone
        first (a ViT's patch embedding has ``embed_dim`` channels). Falls back to
        1 so any "no detections" early-return still has a valid 4D shape.
        """
        try:
            model = self.centered_instance_layer.backend.model
            head = next(
                (
                    m.head_layers[0]
                    for m in model.modules()
                    if hasattr(m, "head_layers")
                ),
                model,
            )
            channels = [
                int(m.out_channels)
                for m in head.modules()
                if hasattr(m, "out_channels") and m.out_channels > 1
            ]
            if channels:
                # The head's output conv is its last; the whole-model fallback
                # keeps the historical first match.
                return channels[-1] if head is not model else channels[0]
        except Exception:
            pass
        return 1

    def __call__(
        self,
        image: ImageInput,
        instances: Optional[torch.Tensor] = None,
        instance_boxes: Optional[torch.Tensor] = None,
        frame_boxes: Optional[torch.Tensor] = None,
        frame_box_scores: Optional[torch.Tensor] = None,
    ) -> Outputs:
        """Alias for :meth:`predict`."""
        return self.predict(
            image,
            instances=instances,
            instance_boxes=instance_boxes,
            frame_boxes=frame_boxes,
            frame_box_scores=frame_box_scores,
        )
