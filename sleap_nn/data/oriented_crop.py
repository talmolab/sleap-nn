"""Oriented crops: rotate each instance so its front-back axis is fixed in the crop.

The axis runs from a *back* point to a *front* point computed from configured
nodes (``data_config.preprocessing``):

- ``oriented_crop_anterior_indices``: groups of nodes for the front. An entry is
  a node (by name, or by index into the head's ``part_names``) or a list of
  nodes; a group's point is the mean of its present members, and the front
  point is the mean of the present groups.
- ``oriented_crop_anterior_scales``: one factor per group. The body length used
  for the crop size is ``|front - back|`` times the mean factor of the present
  groups (a group that sits short of the true front gets a factor > 1).
- ``oriented_crop_posterior_indices``: nodes (names or indices) whose present
  mean is the back point.

The crop is centered on the axis and spans ``oriented_crop_anterior`` body
lengths in front of the back point and ``oriented_crop_posterior`` behind it
(``+x`` points forward in a square/landscape crop, ``-y`` in a portrait one).
When the axis cannot be found (no present front group or back node), or it is
shorter than ``min_trunk_ratio * max(box_w, box_h)``, the crop falls back to an
axis-aligned square of ``fallback_scale * max(box_w, box_h)`` on the box.

Coordinate convention:
    Pixel centers sit at integer coordinates. ``cv2.warpAffine`` (training) and
    ``F.grid_sample(..., align_corners=False)`` (inference) sample the same
    pixel centers under the same 2x3 affine ``M`` (frame -> crop) and its exact
    inverse ``M_inv``, so training and inference crops match.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sleap_nn.architectures.prompt_adapter import pick_columns
from sleap_nn.data.instance_cropping import _uses_4d_grid_sample, crop_hw


@dataclass(frozen=True)
class OrientedCropSpec:
    """Parameters of oriented cropping (see the module docstring).

    Attributes:
        nodes: The node names whose points the functions below take, in order
            (keypoint arrays are ``(..., len(nodes), 2)``).
        front_groups: Front groups as positions into ``nodes``.
        front_scales: Body-length factor of each front group.
        back_nodes: Back nodes as positions into ``nodes``.
        anterior: Reach in front of the back point, in body lengths.
        posterior: Reach behind the back point, in body lengths.
        min_trunk_ratio: Shortest axis, as a fraction of ``max(box_w, box_h)``,
            that is oriented; shorter ones fall back.
        min_scale_ratio: Floor of the body length, as a fraction of
            ``max(box_w, box_h)``.
        fallback_scale: Side of the fallback crop in units of
            ``max(box_w, box_h)``.
        vis_threshold: Smallest visibility of a usable point (inference).
        fallback_p: Training only: probability of forcing the fallback crop.
        kpt_jitter: Training only: Gaussian jitter of the points, as a fraction
            of ``max(box_w, box_h)``, before the axis is computed.
        zero_target_prompt_on_fallback: When ``True`` and a crop falls back to
            the axis-aligned crop, zero only the target spatial prompt channels
            while preserving neighbour prompt channels. When ``False`` (default),
            fallback crops keep existing full-prompt zeroing at inference.
        heading_flip_180_p: Training only: probability of rotating a
            non-fallback oriented crop by 180 degrees.
    """

    nodes: Tuple[Any, ...]
    front_groups: Tuple[Tuple[int, ...], ...]
    front_scales: Tuple[float, ...]
    back_nodes: Tuple[int, ...]
    anterior: float = 1.60
    posterior: float = 2.25
    min_trunk_ratio: float = 0.25
    min_scale_ratio: float = 0.55
    fallback_scale: float = 2.5
    vis_threshold: float = 0.25
    fallback_p: float = 0.15
    kpt_jitter: float = 0.08
    zero_target_prompt_on_fallback: bool = False
    heading_flip_180_p: float = 0.0

    @classmethod
    def build(
        cls,
        anterior_nodes: Sequence[Any],
        posterior_nodes: Sequence[Any],
        anterior_scales: Optional[Sequence[float]] = None,
        part_names: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> "OrientedCropSpec":
        """Spec from nodes given by name or index (see the module docstring).

        With ``part_names`` (the model's nodes) indices become names; without,
        they stay indices until :meth:`bind`.
        """
        from sleap_nn.architectures.prompt_adapter import _is_single, node_ref

        if not anterior_nodes or not posterior_nodes:
            raise ValueError(
                "oriented_crop needs data_config.preprocessing."
                "oriented_crop_anterior_indices and oriented_crop_posterior_indices."
            )
        nodes: list = []

        def pos(value: Any) -> int:
            ref = node_ref(value, part_names)
            if ref not in nodes:
                nodes.append(ref)
            return nodes.index(ref)

        groups = tuple(
            (pos(g),) if _is_single(g) else tuple(pos(n) for n in g)
            for g in anterior_nodes
        )
        if any(len(g) == 0 for g in groups):
            raise ValueError("An oriented_crop_anterior_indices group is empty.")
        if _is_single(posterior_nodes):
            posterior_nodes = [posterior_nodes]
        back = tuple(pos(n) for n in posterior_nodes)
        scales = (
            tuple(float(s) for s in anterior_scales)
            if anterior_scales is not None
            else (1.0,) * len(groups)
        )
        if len(scales) != len(groups):
            raise ValueError(
                f"oriented_crop_anterior_scales has {len(scales)} values for "
                f"{len(groups)} oriented_crop_anterior_indices groups."
            )
        if any(s <= 0 for s in scales):
            raise ValueError("oriented_crop_anterior_scales must be > 0.")
        return cls(
            nodes=tuple(nodes),
            front_groups=groups,
            front_scales=scales,
            back_nodes=back,
            **kwargs,
        )

    @classmethod
    def from_config(cls, cfg) -> Optional["OrientedCropSpec"]:
        """Build from a training config if ``preprocessing.oriented_crop`` is set."""
        from omegaconf import OmegaConf

        pre = OmegaConf.select(cfg, "data_config.preprocessing", default=None)
        if pre is None or not bool(pre.get("oriented_crop", False)):
            return None

        def lst(key):
            v = pre.get(key, None)
            return OmegaConf.to_container(v) if OmegaConf.is_config(v) else v

        part_names = OmegaConf.select(
            cfg, "model_config.head_configs.centered_instance.confmaps.part_names"
        )
        return cls.build(
            lst("oriented_crop_anterior_indices"),
            lst("oriented_crop_posterior_indices"),
            lst("oriented_crop_anterior_scales"),
            part_names=list(part_names) if part_names is not None else None,
            anterior=float(pre.get("oriented_crop_anterior", 1.60)),
            posterior=float(pre.get("oriented_crop_posterior", 2.25)),
            min_trunk_ratio=float(pre.get("oriented_crop_min_trunk_ratio", 0.25)),
            min_scale_ratio=float(pre.get("oriented_crop_min_scale_ratio", 0.55)),
            fallback_scale=float(pre.get("oriented_crop_fallback_scale", 2.5)),
            vis_threshold=float(pre.get("oriented_crop_vis_threshold", 0.25)),
            fallback_p=float(pre.get("oriented_crop_fallback_p", 0.15)),
            kpt_jitter=float(pre.get("oriented_crop_kpt_jitter", 0.08)),
            zero_target_prompt_on_fallback=bool(
                pre.get("oriented_crop_zero_target_prompt_on_fallback", False)
            ),
            heading_flip_180_p=float(
                pre.get("oriented_crop_heading_flip_180_p", 0.0) or 0.0
            ),
        )

    def bind(self, part_names: Sequence[str]) -> "OrientedCropSpec":
        """This spec with nodes given by index replaced by their names."""
        from dataclasses import replace

        from sleap_nn.architectures.prompt_adapter import node_ref

        return replace(self, nodes=tuple(node_ref(n, part_names) for n in self.nodes))

    def node_index(
        self, skeleton_node_names: Sequence[str], *, match_short_query: bool = False
    ) -> np.ndarray:
        """Each of ``nodes``' index in a skeleton (``-1`` where absent)."""
        from sleap_nn.architectures.prompt_adapter import (
            _require_names,
            resolve_named_points,
        )

        entries = [(n,) for n in self.nodes]
        _require_names(entries, "oriented_crop")
        return resolve_named_points(
            skeleton_node_names, entries, match_short_query=match_short_query
        )


def _affine_from_frame(
    cx: float,
    cy: float,
    cos_a: float,
    sin_a: float,
    span_x: float,
    span_y: float,
    crop_h: int,
    crop_w: int,
    portrait: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact pixel-center 3x3 ``M`` (frame -> crop) and ``M_inv`` (crop -> frame).

    When ``portrait=False`` (square or landscape ``crop_w >= crop_h``): maps
    ``(cx, cy)`` to ``((W-1)/2, (H-1)/2)``, heading ``u = (cos_a, sin_a)`` to
    ``+x``, and right perpendicular ``v = (-sin_a, cos_a)`` to ``+y``.

    When ``portrait=True`` (rectangular portrait ``crop_h > crop_w``, e.g.
    ``H=384, W=256``): maps heading ``u = (cos_a, sin_a)`` to ``-y`` (top of
    crop = front, bottom = back) and right perpendicular
    ``v = (-sin_a, cos_a)`` to ``+x`` (pure rotation with ``det = +sx*sy > 0``).
    """
    sx = float(crop_w) / max(float(span_x), 1e-6)
    sy = float(crop_h) / max(float(span_y), 1e-6)
    ccx = 0.5 * (crop_w - 1)
    ccy = 0.5 * (crop_h - 1)

    if portrait:
        # x_c - ccx = sx * (-sin_a * dx + cos_a * dy)
        # y_c - ccy = sy * (-cos_a * dx - sin_a * dy)
        a00 = -sx * sin_a
        a01 = sx * cos_a
        a10 = -sy * cos_a
        a11 = -sy * sin_a
    else:
        a00 = sx * cos_a
        a01 = sx * sin_a
        a10 = -sy * sin_a
        a11 = sy * cos_a
    tx = ccx - (a00 * cx + a01 * cy)
    ty = ccy - (a10 * cx + a11 * cy)

    M = np.array(
        [[a00, a01, tx], [a10, a11, ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    inv_sx = 1.0 / sx
    inv_sy = 1.0 / sy
    if portrait:
        b00 = -sin_a * inv_sx
        b01 = -cos_a * inv_sy
        b10 = cos_a * inv_sx
        b11 = -sin_a * inv_sy
    else:
        b00 = cos_a * inv_sx
        b01 = -sin_a * inv_sy
        b10 = sin_a * inv_sx
        b11 = cos_a * inv_sy
    itx = cx - (b00 * ccx + b01 * ccy)
    ity = cy - (b10 * ccx + b11 * ccy)

    M_inv = np.array(
        [[b00, b01, itx], [b10, b11, ity], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return M, M_inv


def _mean_present(pts: np.ndarray, ok: np.ndarray) -> Optional[np.ndarray]:
    """Mean of the present points (``None`` when none is)."""
    if not ok.any():
        return None
    return pts[ok].sum(axis=0) / float(ok.sum())


def oriented_crop_affine_np(
    box: np.ndarray,
    kpts: Optional[np.ndarray],
    vis: Optional[np.ndarray],
    crop_size,
    spec: OrientedCropSpec,
    force_fallback: bool = False,
) -> Tuple[np.ndarray, np.ndarray, bool, np.ndarray]:
    """One sample's oriented (or fallback) 3x3 affine.

    Args:
        box: ``(4,)`` xyxy box in frame pixels.
        kpts: ``(len(spec.nodes), 2)`` points in frame pixels (NaN where
            missing), or ``None``.
        vis: ``(len(spec.nodes),)`` visibilities in ``[0, 1]``, or ``None``
            (every finite point is usable).
        crop_size: Crop ``(H, W)`` or int.
        spec: :class:`OrientedCropSpec`.
        force_fallback: Emit the fallback crop (training augmentation).

    Returns:
        ``(M, M_inv, is_fallback, box_wh)``: ``(3, 3)`` float64 frame -> crop and
        crop -> frame affines, whether the fallback was used, and the box size
        in crop pixels ``(2,)`` (the unit of translation augmentation).
    """
    ch, cw = crop_hw(crop_size)
    box = np.asarray(box, dtype=np.float64)
    bw = max(float(box[2] - box[0]), 1.0)
    bh = max(float(box[3] - box[1]), 1.0)
    long_s = max(bw, bh)
    bcx = 0.5 * float(box[0] + box[2])
    bcy = 0.5 * float(box[1] + box[3])

    is_portrait_crop = ch > cw
    use_fallback = bool(force_fallback) or kpts is None
    cx, cy = bcx, bcy
    cos_a, sin_a = 1.0, 0.0
    if is_portrait_crop:
        span_x = spec.fallback_scale * long_s
        span_y = span_x * (ch / float(cw))
    else:
        span_y = spec.fallback_scale * long_s
        span_x = span_y * (cw / float(ch))

    if not use_fallback:
        kp = np.asarray(kpts, dtype=np.float64)
        ok = np.isfinite(kp).all(axis=-1)
        if vis is not None:
            ok = ok & (np.asarray(vis, dtype=np.float64) >= spec.vis_threshold)

        front_pts, front_scales = [], []
        for group, scale in zip(spec.front_groups, spec.front_scales):
            g = list(group)
            p = _mean_present(kp[g], ok[g])
            if p is not None:
                front_pts.append(p)
                front_scales.append(scale)
        back_idx = list(spec.back_nodes)
        back = _mean_present(kp[back_idx], ok[back_idx])

        if front_pts and back is not None:
            head = sum(front_pts[1:], front_pts[0]) / float(len(front_pts))
            scale_k = sum(front_scales) / float(len(front_scales))
            dx = float(head[0] - back[0])
            dy = float(head[1] - back[1])
            L_raw = math.hypot(dx, dy)
            if L_raw >= spec.min_trunk_ratio * long_s and L_raw > 1e-6:
                cos_a = dx / L_raw
                sin_a = dy / L_raw
                L_eff = max(L_raw * scale_k, spec.min_scale_ratio * long_s)
                if is_portrait_crop:
                    span_y = (spec.anterior + spec.posterior) * L_eff
                    span_x = span_y * (cw / float(ch))
                else:
                    span_x = (spec.anterior + spec.posterior) * L_eff
                    span_y = span_x * (ch / float(cw))
                shift = 0.5 * (spec.anterior - spec.posterior) * L_eff
                cx = float(back[0]) + shift * cos_a
                cy = float(back[1]) + shift * sin_a
                use_fallback = False
            else:
                use_fallback = True
        else:
            use_fallback = True

    M, M_inv = _affine_from_frame(
        cx,
        cy,
        cos_a,
        sin_a,
        span_x,
        span_y,
        ch,
        cw,
        portrait=(is_portrait_crop and not use_fallback),
    )
    ref_w = float(cw) * (long_s / max(span_x, 1e-6))
    ref_h = float(ch) * (long_s / max(span_y, 1e-6))
    return M, M_inv, use_fallback, np.array([ref_w, ref_h], dtype=np.float32)


def _masked_mean(
    pts: torch.Tensor, ok: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean of the present points along dim 1, and whether any is present."""
    n = ok.sum(dim=1)
    total = torch.where(ok.unsqueeze(-1), pts, torch.zeros_like(pts)).sum(dim=1)
    return total / n.clamp_min(1).unsqueeze(-1).to(pts.dtype), n > 0


@lru_cache(maxsize=32)
def _crop_corners(ch: int, cw: int, device: torch.device) -> torch.Tensor:
    """``(4, 2)`` crop corners (TL, TR, BR, BL) in crop pixel-center coordinates.

    Cached per crop size and device, since building it copies host memory to the
    GPU and so waits for all queued GPU work. Callers must not modify it.
    """
    # A normal tensor even when first built inside an inference-mode block.
    with torch.inference_mode(False):
        return torch.tensor(
            [[-0.5, -0.5], [cw - 0.5, -0.5], [cw - 0.5, ch - 0.5], [-0.5, ch - 0.5]],
            dtype=torch.float32,
            device=device,
        )


def oriented_crop_affines_torch(
    boxes: torch.Tensor,
    kpts: Optional[torch.Tensor],
    vis: Optional[torch.Tensor],
    crop_size,
    spec: OrientedCropSpec,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched, sync-free :func:`oriented_crop_affine_np`.

    Args:
        boxes: ``(N, 4)`` xyxy boxes in frame pixels.
        kpts: ``(N, len(spec.nodes), 2)`` points in frame pixels, or ``None``
            (every crop falls back).
        vis: ``(N, len(spec.nodes))`` visibilities, or ``None``.
        crop_size: Crop ``(H, W)`` or int.
        spec: :class:`OrientedCropSpec`.

    Returns:
        ``(M, M_inv, is_fallback, corners)``: ``(N, 2, 3)`` float32 frame -> crop
        and crop -> frame affines, ``(N,)`` bool fallback mask, and the crop
        corners in frame pixels ``(N, 4, 2)`` (TL, TR, BR, BL).
    """
    ch, cw = crop_hw(crop_size)
    boxes = boxes.float()
    device = boxes.device
    n = boxes.shape[0]
    if n == 0:
        return (
            torch.zeros((0, 2, 3), dtype=torch.float32, device=device),
            torch.zeros((0, 2, 3), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.bool, device=device),
            torch.zeros((0, 4, 2), dtype=torch.float32, device=device),
        )

    bw = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    bh = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
    long_s = torch.maximum(bw, bh)
    bcx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    bcy = 0.5 * (boxes[:, 1] + boxes[:, 3])

    is_portrait_crop = ch > cw
    if is_portrait_crop:
        fb_span_x = spec.fallback_scale * long_s
        fb_span_y = fb_span_x * (float(ch) / float(cw))
    else:
        fb_span_y = spec.fallback_scale * long_s
        fb_span_x = fb_span_y * (float(cw) / float(ch))

    cx = bcx
    cy = bcy
    cos_a = torch.ones(n, dtype=torch.float32, device=device)
    sin_a = torch.zeros(n, dtype=torch.float32, device=device)
    span_x = fb_span_x
    span_y = fb_span_y
    is_fallback = torch.ones(n, dtype=torch.bool, device=device)

    if kpts is not None:
        kp = kpts.to(device=device, dtype=torch.float32)
        fin = torch.isfinite(kp).all(dim=-1)  # (N, P)
        if vis is not None:
            v = vis.to(device=device, dtype=torch.float32)
            ok = fin & torch.isfinite(v) & (v >= spec.vis_threshold)
        else:
            ok = fin
        kp_safe = torch.where(fin.unsqueeze(-1), kp, torch.zeros_like(kp))

        g_pts, g_ok = [], []
        for group in spec.front_groups:
            p, has = _masked_mean(pick_columns(kp_safe, group), pick_columns(ok, group))
            g_pts.append(p)
            g_ok.append(has)
        g_pts_t = torch.stack(g_pts, dim=1)  # (N, G, 2)
        g_ok_t = torch.stack(g_ok, dim=1)  # (N, G)
        head, has_head = _masked_mean(g_pts_t, g_ok_t)
        # Scaled by Python floats: a tensor of them would be copied to the GPU.
        scale_k = torch.stack(
            [g.to(torch.float32) * float(s) for g, s in zip(g_ok, spec.front_scales)],
            dim=1,
        ).sum(dim=1) / g_ok_t.sum(dim=1).clamp_min(1).to(torch.float32)
        tb, has_tb = _masked_mean(
            pick_columns(kp_safe, spec.back_nodes), pick_columns(ok, spec.back_nodes)
        )

        dx = head[:, 0] - tb[:, 0]
        dy = head[:, 1] - tb[:, 1]
        L_raw = torch.hypot(dx, dy)
        valid_ori = (
            has_head
            & has_tb
            & (L_raw >= spec.min_trunk_ratio * long_s)
            & (L_raw > 1e-6)
        )

        L_safe = L_raw.clamp_min(1e-6)
        u_x = dx / L_safe
        u_y = dy / L_safe
        L_eff = torch.maximum(L_raw * scale_k, spec.min_scale_ratio * long_s)
        if is_portrait_crop:
            ori_span_y = (spec.anterior + spec.posterior) * L_eff
            ori_span_x = ori_span_y * (float(cw) / float(ch))
        else:
            ori_span_x = (spec.anterior + spec.posterior) * L_eff
            ori_span_y = ori_span_x * (float(ch) / float(cw))
        shift = 0.5 * (spec.anterior - spec.posterior) * L_eff
        ori_cx = tb[:, 0] + shift * u_x
        ori_cy = tb[:, 1] + shift * u_y

        is_fallback = ~valid_ori
        cx = torch.where(valid_ori, ori_cx, bcx)
        cy = torch.where(valid_ori, ori_cy, bcy)
        cos_a = torch.where(valid_ori, u_x, cos_a)
        sin_a = torch.where(valid_ori, u_y, sin_a)
        span_x = torch.where(valid_ori, ori_span_x, fb_span_x)
        span_y = torch.where(valid_ori, ori_span_y, fb_span_y)

    sx = float(cw) / span_x.clamp_min(1e-6)
    sy = float(ch) / span_y.clamp_min(1e-6)
    ccx = 0.5 * (cw - 1)
    ccy = 0.5 * (ch - 1)

    use_portrait = (~is_fallback) if is_portrait_crop else torch.zeros_like(is_fallback)
    a00 = torch.where(use_portrait, -sx * sin_a, sx * cos_a)
    a01 = torch.where(use_portrait, sx * cos_a, sx * sin_a)
    a10 = torch.where(use_portrait, -sy * cos_a, -sy * sin_a)
    a11 = torch.where(use_portrait, -sy * sin_a, sy * cos_a)
    tx = ccx - (a00 * cx + a01 * cy)
    ty = ccy - (a10 * cx + a11 * cy)

    M = torch.stack(
        [
            torch.stack([a00, a01, tx], dim=-1),
            torch.stack([a10, a11, ty], dim=-1),
        ],
        dim=-2,
    )

    inv_sx = 1.0 / sx
    inv_sy = 1.0 / sy
    b00 = torch.where(use_portrait, -sin_a * inv_sx, cos_a * inv_sx)
    b01 = torch.where(use_portrait, -cos_a * inv_sy, -sin_a * inv_sy)
    b10 = torch.where(use_portrait, cos_a * inv_sx, sin_a * inv_sx)
    b11 = torch.where(use_portrait, -sin_a * inv_sy, cos_a * inv_sy)
    itx = cx - (b00 * ccx + b01 * ccy)
    ity = cy - (b10 * ccx + b11 * ccy)

    M_inv = torch.stack(
        [
            torch.stack([b00, b01, itx], dim=-1),
            torch.stack([b10, b11, ity], dim=-1),
        ],
        dim=-2,
    )

    # Crop corners in frame pixel-center coordinates: TL, TR, BR, BL
    c_local = _crop_corners(ch, cw, device)  # (4, 2)
    corners = apply_affine_points(c_local.unsqueeze(0).expand(n, -1, -1), M_inv)
    return M, M_inv, is_fallback, corners


def apply_affine_points(pts: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Apply per-instance ``(N, 2, 3)`` affine ``M`` to ``(N, ..., 2)`` points.

    Preserves NaNs cleanly without producing unintended warnings.
    """
    orig_shape = pts.shape
    pts_f = pts.reshape(orig_shape[0], -1, 2).to(dtype=M.dtype, device=M.device)
    A = M[:, :, :2]  # (N, 2, 2)
    t = M[:, :, 2:3].transpose(1, 2)  # (N, 1, 2)
    out = torch.bmm(pts_f, A.transpose(1, 2)) + t
    return out.reshape(orig_shape)


def crop_oriented_windows(
    images: torch.Tensor,
    M_inv: torch.Tensor,
    sample_inds: torch.Tensor,
    crop_size,
) -> torch.Tensor:
    """Extract ``(N, C, H, W)`` oriented crops matching ``cv2.warpAffine(..., BORDER_CONSTANT=0)``.

    Uses exact pixel-center mapping with ``F.grid_sample(..., align_corners=False)``,
    and 5D single-kernel ``grid_sample`` on CUDA/CPU for multi-frame batches
    (zero GPU->CPU syncs, zero frame duplication).
    """
    ch, cw = crop_hw(crop_size)
    n = M_inv.shape[0]
    c = images.shape[1]
    h_img, w_img = images.shape[-2], images.shape[-1]
    if n == 0:
        return torch.zeros((0, c, ch, cw), dtype=torch.float32, device=images.device)

    M_inv = M_inv.to(device=images.device, dtype=torch.float32)
    sample_inds = sample_inds.to(device=images.device, dtype=torch.long)

    # Pixel-center grid in crop coordinates: x in [0..cw-1], y in [0..ch-1]
    ys = torch.arange(ch, device=images.device, dtype=torch.float32)
    xs = torch.arange(cw, device=images.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (ch, cw)

    # Source pixel-center coords: x_s = b00*gx + b01*gy + itx
    b00 = M_inv[:, 0, 0].view(n, 1, 1)
    b01 = M_inv[:, 0, 1].view(n, 1, 1)
    itx = M_inv[:, 0, 2].view(n, 1, 1)
    b10 = M_inv[:, 1, 0].view(n, 1, 1)
    b11 = M_inv[:, 1, 1].view(n, 1, 1)
    ity = M_inv[:, 1, 2].view(n, 1, 1)

    xs_src = b00 * gx.unsqueeze(0) + b01 * gy.unsqueeze(0) + itx
    ys_src = b10 * gx.unsqueeze(0) + b11 * gy.unsqueeze(0) + ity

    # align_corners=False maps normalized g to (g + 1) * W / 2 - 0.5 = x_src
    # => g = 2 * (x_src + 0.5) / W - 1
    grid = torch.stack(
        [
            2.0 * (xs_src + 0.5) / float(w_img) - 1.0,
            2.0 * (ys_src + 0.5) / float(h_img) - 1.0,
        ],
        dim=-1,
    )  # (N, ch, cw, 2)

    frames = images.float()
    b_frames = frames.shape[0]
    if b_frames == 1:
        g = grid.reshape(1, n * ch, cw, 2)
        sampled = F.grid_sample(
            frames,
            g,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return sampled.reshape(c, n, ch, cw).transpose(0, 1).contiguous()
    if _uses_4d_grid_sample(frames.device):
        out = frames.new_empty(n, c, ch, cw)
        for b in torch.unique(sample_inds).tolist():
            sel = (sample_inds == b).nonzero(as_tuple=False).squeeze(1)
            m = sel.numel()
            g = grid[sel].reshape(1, m * ch, cw, 2)
            sampled = F.grid_sample(
                frames[b : b + 1],
                g,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            out[sel] = sampled.reshape(c, m, ch, cw).transpose(0, 1)
        return out

    # Single-launch 5D grid_sample across all B frames (exact slice centers, zero syncs)
    vol = frames.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, B, H, W)
    zs = (2.0 * (sample_inds.float() + 0.5) / float(b_frames) - 1.0).view(n, 1, 1, 1)
    grid_3d = torch.cat([grid, zs.expand(n, ch, cw, 1)], dim=-1).unsqueeze(
        0
    )  # (1, N, ch, cw, 3)
    sampled = F.grid_sample(
        vol,
        grid_3d,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )  # (1, C, N, ch, cw)
    return sampled.squeeze(0).permute(1, 0, 2, 3).contiguous()
