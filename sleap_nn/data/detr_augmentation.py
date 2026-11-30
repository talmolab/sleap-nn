"""Resizing and augmentation of ``bbox_detr`` training frames (RF-DETR's recipe).

RF-DETR (``rfdetr`` @ d7d7e4c, ``datasets/coco.py`` + ``training/module_model.py``)
trains its detectors with:

1. **Resize or resize + crop**, picked 50/50 per sample: either the frame is
   resized straight to the training size, or its shortest side is resized to one
   of 400/500/600 px, a random square of side 384..600 px (at most the frame) is
   cropped out, and the crop is resized to the training size. Boxes are clipped
   to the crop; boxes left with no area are dropped.
2. **Horizontal flip** with probability 0.5.
   Not in RF-DETR, off by default: a **vertical flip** (``vflip_p``) and a
   **90 degree rotation** (``rot90_p``, clockwise or counterclockwise at random),
   exact for boxes, for overhead footage where every orientation is equally
   likely. With both flips and ``rot90_p=0.5`` every one of the 8 symmetries of
   the frame is equally likely.
3. **Per-batch multi-scale**: every sample is made at the largest scale and the
   collated batch is resized to one scale per optimizer step, drawn from the
   base resolution +/- 5 steps of ``patch_size * num_windows`` (the backbone's
   ``max_stride``) with ``random.Random(global_step)``, so every rank draws the
   same scale.

The "resize to the training size" is ``squash`` (RF-DETR's square resize, both
axes scaled independently) or ``letterbox`` (one scale to fit, padded on the
bottom/right), per ``data_config.preprocessing.resize_mode``. Boxes are
``(x1, y1, x2, y2)`` edge coordinates in pixels.

Keypoints (the experimental keypoint branch of ``bbox_detr``) ride along: every
function here takes optional ``points`` ``(n, K, C)`` (``x``, ``y`` in pixels and
any further channels, such as a per-node weight, carried unchanged), moves them
with the pixels, and returns them as an extra last element. Points follow sleap-io's
convention (pixel centers at integer coordinates, as the stock flip assumes), so the
mirror flips and rotations map ``x`` to ``W - 1 - x``. Points that leave the frame
(outside a crop) become NaN. The mirror flips reorder the nodes by
``mirror_order`` (the skeleton's symmetric pairs swapped); rotations keep left and
right. With ``points=None`` every function computes and returns exactly what it
did before (the same random draws).
"""

import math
import random
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as tvf

from sleap_nn.data.resizing import apply_sizematcher, compute_squash_scale

#: RF-DETR's pre-crop shortest sides and crop side range.
SHORTEST_SIDES = (400, 500, 600)
CROP_RANGE = (384, 600)


def _affine_points(
    points: torch.Tensor, scale: Tuple[float, float], offset: Tuple[float, float]
) -> torch.Tensor:
    """``xy * scale + offset`` on the first two channels of ``(..., C)`` points."""
    xy = points[..., :2] * points.new_tensor(scale) + points.new_tensor(offset)
    return torch.cat([xy, points[..., 2:]], dim=-1)


def drop_points_outside(points: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    """Points off a ``(H, W)`` frame set to NaN (``x``, ``y``).

    On the frame is ``[-0.5, W - 0.5] x [-0.5, H - 0.5]``: the pixels' extent with
    pixel centers at integer coordinates.
    """
    h, w = hw
    x, y = points[..., 0], points[..., 1]
    inside = (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
    xy = points[..., :2].masked_fill(~inside[..., None], float("nan"))
    return torch.cat([xy, points[..., 2:]], dim=-1)


def mirror_order(
    num_nodes: int, symmetric_pairs: Sequence[Tuple[int, int]]
) -> List[int]:
    """Node order after a mirror flip: each symmetric pair swapped."""
    order = list(range(num_nodes))
    for a, b in symmetric_pairs:
        order[a], order[b] = order[b], order[a]
    return order


def multi_scale_sizes(
    base_hw: Tuple[int, int], block: int, steps: int = 5
) -> List[Tuple[int, int]]:
    """Training sizes of per-batch multi-scale: ``base +/- steps`` blocks per axis.

    RF-DETR's ``compute_multi_scale_scales(expanded_scales=True)``: each side is
    rounded down to a multiple of ``block`` and offset by ``-steps..steps`` blocks;
    sizes with a side under ``2 * block`` are left out.

    Args:
        base_hw: The base ``(height, width)`` (the inference size).
        block: The size step (``patch_size * num_windows``; the backbone's
            ``max_stride``).
        steps: Blocks to step up and down.

    Returns:
        Increasing ``(height, width)`` sizes.
    """
    base_h, base_w = base_hw[0] // block, base_hw[1] // block
    sizes = []
    for k in range(-steps, steps + 1):
        h, w = (base_h + k) * block, (base_w + k) * block
        if min(h, w) >= 2 * block:
            sizes.append((h, w))
    return sizes


def batch_scale(step: int, sizes: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """The multi-scale size of optimizer step ``step``, the same on every rank."""
    return tuple(random.Random(step).choice(list(sizes)))


def resize_batch(image: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize a ``(B, C, H, W)`` batch to ``size`` (normalized boxes keep)."""
    if tuple(image.shape[-2:]) == tuple(size):
        return image
    dtype = image.dtype
    out = F.interpolate(
        image.float(), size=tuple(size), mode="bilinear", align_corners=False
    )
    return out.to(dtype) if not dtype.is_floating_point else out


def resize_frame(
    image: torch.Tensor,
    boxes: torch.Tensor,
    out_hw: Tuple[int, int],
    mode: str,
    points: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[float, float]]:
    """Fit a frame to ``out_hw`` by ``squash`` or ``letterbox``, with its boxes.

    Boxes are first clipped to the frame (a box left with no area stays, with zero
    width or height, for ``BBoxDataset`` to drop). Later clipping is to the
    training size, which under ``letterbox`` includes the padding, so a box
    reaching past the frame's right or bottom edge (an animal outside a random
    crop, or a padded keypoint box at the frame edge) would otherwise be kept
    over blank padding.

    Args:
        image: ``(..., C, H, W)`` image.
        boxes: ``(n, 4)`` xyxy boxes in the frame's pixels.
        out_hw: Output ``(height, width)``.
        mode: ``"squash"`` (resize each axis to fit exactly) or ``"letterbox"``
            (one scale to fit, zero-padded on the bottom/right).
        points: Optional ``(n, K, C)`` points; those outside the frame become NaN
            before the resize (as boxes are clipped to it).

    Returns:
        ``(image, boxes, (scale_x, scale_y))``, plus the points when given.
    """
    in_hw = tuple(image.shape[-2:])
    h, w = in_hw
    boxes = torch.stack(
        [
            boxes[:, 0].clamp(0, w),
            boxes[:, 1].clamp(0, h),
            boxes[:, 2].clamp(0, w),
            boxes[:, 3].clamp(0, h),
        ],
        dim=-1,
    )
    if mode == "squash":
        sx, sy = compute_squash_scale(in_hw, out_hw)
        if in_hw != tuple(out_hw):
            image = tvf.resize(image, size=[int(out_hw[0]), int(out_hw[1])])
    elif mode == "letterbox":
        # Fitting every frame to `out_hw` is the design here, not a slow path.
        image, eff = apply_sizematcher(
            image, max_height=int(out_hw[0]), max_width=int(out_hw[1]), warn=False
        )
        sx = sy = float(eff)
    else:
        raise ValueError(f"resize mode must be squash or letterbox, got {mode!r}.")
    boxes = boxes * boxes.new_tensor([sx, sy, sx, sy])
    if points is not None:
        points = _affine_points(drop_points_outside(points, in_hw), (sx, sy), (0, 0))
        return image, boxes, (sx, sy), points
    return image, boxes, (sx, sy)


def shortest_side_size(height: int, width: int, size: int) -> Tuple[int, int]:
    """Size with the shortest side at ``size`` and the aspect kept (RF-DETR rounding)."""
    if (width <= height and width == size) or (height <= width and height == size):
        return height, width
    if width < height:
        return int(round(size * height / width)), size
    return size, int(round(size * width / height))


def random_resize_crop(
    image: torch.Tensor,
    boxes: torch.Tensor,
    shortest_sides: Sequence[int] = SHORTEST_SIDES,
    crop_range: Tuple[int, int] = CROP_RANGE,
    points: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RF-DETR's resize + random square crop (``RandomResize`` + ``RandomSizedCrop``).

    The shortest side is resized to a random entry of ``shortest_sides``; then a
    square of a random side in ``crop_range`` (capped by both sides) is cropped at
    a random position. Boxes move with the crop; clipping and dropping boxes left
    outside happen afterwards (see ``BBoxDataset``).

    Args:
        image: ``(..., C, H, W)`` image.
        boxes: ``(n, 4)`` xyxy boxes.
        shortest_sides: Candidate shortest sides of the pre-crop resize.
        crop_range: Inclusive ``(min, max)`` crop side.
        points: Optional ``(n, K, C)`` points, moved with the crop (those outside
            it become NaN).

    Returns:
        ``(crop, boxes in crop pixels)``, plus the points when given.
    """
    height, width = image.shape[-2:]
    side = int(shortest_sides[int(torch.randint(len(shortest_sides), ()))])
    new_h, new_w = shortest_side_size(height, width, side)
    if (new_h, new_w) != (height, width):
        image = tvf.resize(image, size=[new_h, new_w])
        boxes = boxes * boxes.new_tensor(
            [new_w / width, new_h / height, new_w / width, new_h / height]
        )
        if points is not None:
            points = _affine_points(points, (new_w / width, new_h / height), (0, 0))
    height, width = new_h, new_w

    min_crop, max_crop = int(crop_range[0]), int(crop_range[1])
    max_crop = min(max_crop, height, width)
    min_crop = min(min_crop, max_crop)
    crop = (
        int(torch.randint(min_crop, max_crop + 1, ()))
        if max_crop > min_crop
        else max_crop
    )
    crop_h, crop_w = min(crop, height), min(crop, width)
    top = int(torch.randint(0, height - crop_h + 1, ())) if height > crop_h else 0
    left = int(torch.randint(0, width - crop_w + 1, ())) if width > crop_w else 0
    image = image[..., top : top + crop_h, left : left + crop_w]
    boxes = boxes - boxes.new_tensor([left, top, left, top])
    if points is not None:
        points = _affine_points(points, (1.0, 1.0), (-left, -top))
        return image, boxes, drop_points_outside(points, (crop_h, crop_w))
    return image, boxes


def hflip(
    image: torch.Tensor,
    boxes: torch.Tensor,
    points: Optional[torch.Tensor] = None,
    order: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mirror an image and its xyxy edge-coordinate boxes left-right.

    Optional ``(n, K, C)`` ``points`` are mirrored too and their nodes reordered by
    ``order`` (:func:`mirror_order`; ``None`` keeps them), then returned last.
    """
    width = image.shape[-1]
    image = image.flip(-1)
    boxes = torch.stack(
        [width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], dim=-1
    )
    if points is not None:
        points = _affine_points(points, (-1.0, 1.0), (width - 1, 0))
        if order is not None:
            points = points[:, list(order)]
        return image, boxes, points
    return image, boxes


def vflip(
    image: torch.Tensor,
    boxes: torch.Tensor,
    points: Optional[torch.Tensor] = None,
    order: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mirror an image and its xyxy edge-coordinate boxes top-bottom.

    Optional ``points`` as for :func:`hflip` (a top-bottom mirror swaps left and
    right too).
    """
    height = image.shape[-2]
    image = image.flip(-2)
    boxes = torch.stack(
        [boxes[:, 0], height - boxes[:, 3], boxes[:, 2], height - boxes[:, 1]], dim=-1
    )
    if points is not None:
        points = _affine_points(points, (1.0, -1.0), (0, height - 1))
        if order is not None:
            points = points[:, list(order)]
        return image, boxes, points
    return image, boxes


def rot90(
    image: torch.Tensor,
    boxes: torch.Tensor,
    clockwise: bool,
    points: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate an image by 90 degrees with its xyxy edge-coordinate boxes.

    The output is ``W x H``. Counterclockwise, the point ``(x, y)`` goes to
    ``(y, W - x)``; clockwise, to ``(H - y, x)``. Optional ``(n, K, C)`` points
    (pixel centers at integer coordinates) go to ``(y, W - 1 - x)`` and
    ``(H - 1 - y, x)`` (no node swap) and are returned last.
    """
    height, width = image.shape[-2:]
    x1, y1, x2, y2 = boxes.unbind(-1)
    if clockwise:
        image = image.rot90(-1, dims=(-2, -1))
        boxes = torch.stack([height - y2, x1, height - y1, x2], dim=-1)
    else:
        image = image.rot90(1, dims=(-2, -1))
        boxes = torch.stack([y1, width - x2, y2, width - x1], dim=-1)
    if points is not None:
        x, y = points[..., 0], points[..., 1]
        xy = (
            torch.stack([height - 1 - y, x], dim=-1)
            if clockwise
            else torch.stack([y, width - 1 - x], dim=-1)
        )
        return image, boxes, torch.cat([xy, points[..., 2:]], dim=-1)
    return image, boxes


def zoom_out(
    image: torch.Tensor,
    boxes: torch.Tensor,
    factor: float,
    offset: Tuple[float, float],
    points: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shrink a fitted frame by ``factor`` onto a zero canvas of the same size.

    Args:
        image: ``(..., C, H, W)`` frame at the training size.
        boxes: ``(n, 4)`` xyxy boxes in its pixels.
        factor: Scale in ``(0, 1]``.
        offset: ``(y, x)`` in ``[0, 1]``: where the shrunk frame sits in the free
            space (0 = top / left).
        points: Optional ``(n, K, C)`` points, moved with the frame.

    Returns:
        ``(image, boxes)``, same size as the input, plus the points when given.
    """
    height, width = image.shape[-2:]
    h = max(1, int(round(height * factor)))
    w = max(1, int(round(width * factor)))
    if (h, w) == (height, width):
        return (image, boxes) if points is None else (image, boxes, points)
    small = tvf.resize(image, size=[h, w], antialias=True)
    canvas = torch.zeros_like(image)
    oy = int(round(offset[0] * (height - h)))
    ox = int(round(offset[1] * (width - w)))
    canvas[..., oy : oy + h, ox : ox + w] = small
    sx, sy = w / width, h / height
    boxes = boxes * boxes.new_tensor([sx, sy, sx, sy]) + boxes.new_tensor(
        [ox, oy, ox, oy]
    )
    if points is not None:
        return canvas, boxes, _affine_points(points, (sx, sy), (ox, oy))
    return canvas, boxes


def detr_train_transform(
    image: torch.Tensor,
    boxes: torch.Tensor,
    out_hw: Tuple[int, int],
    mode: str,
    crop_p: float = 0.5,
    shortest_sides: Sequence[int] = SHORTEST_SIDES,
    crop_range: Tuple[int, int] = CROP_RANGE,
    flip_p: float = 0.5,
    vflip_p: float = 0.0,
    rot90_p: float = 0.0,
    zoom_out_p: float = 0.0,
    zoom_out_range: Tuple[float, float] = (0.4, 1.0),
    points: Optional[torch.Tensor] = None,
    flip_order: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RF-DETR's training geometry: resize or resize + crop to ``out_hw``, and flip.

    The flip is applied before the final resize (RF-DETR flips after it; the
    distribution is the same) so a letterboxed frame keeps its padding on the
    bottom/right, as at inference.

    Args:
        image: ``(..., C, H, W)`` frame.
        boxes: ``(n, 4)`` xyxy boxes in frame pixels.
        out_hw: Training ``(height, width)``.
        mode: ``"squash"`` or ``"letterbox"`` (see :func:`resize_frame`).
        crop_p: Probability of the resize + crop branch.
        shortest_sides: Pre-crop shortest sides.
        crop_range: Crop side range.
        flip_p: Horizontal flip probability.
        vflip_p: Vertical flip probability.
        rot90_p: Probability of a 90 degree rotation (either direction, 50/50),
            applied before the final resize, so a rotated frame is fitted to
            ``out_hw`` like any other.
        zoom_out_p: Probability of :func:`zoom_out` after the fit, by a factor
            drawn log-uniformly from ``zoom_out_range``, at a uniform offset.
        zoom_out_range: ``(min, max)`` zoom-out factor.
        points: Optional ``(n, K, C)`` points of the boxes' instances (keypoint
            branch), moved with the frame through every step; those outside a crop
            or the frame become NaN.
        flip_order: Node order after a mirror flip (:func:`mirror_order`).

    Returns:
        ``(image, boxes)`` at ``out_hw`` (boxes unclipped), plus the points when
        given. The random draws are the same with or without points.
    """
    pts = () if points is None else (points,)
    order = () if points is None else (flip_order,)
    if crop_p > 0 and float(torch.rand(())) < crop_p:
        image, boxes, *pts = random_resize_crop(
            image, boxes, shortest_sides, crop_range, *pts
        )
    if flip_p > 0 and float(torch.rand(())) < flip_p:
        image, boxes, *pts = hflip(image, boxes, *pts, *order)
    if vflip_p > 0 and float(torch.rand(())) < vflip_p:
        image, boxes, *pts = vflip(image, boxes, *pts, *order)
    if rot90_p > 0 and float(torch.rand(())) < rot90_p:
        image, boxes, *pts = rot90(
            image, boxes, bool(float(torch.rand(())) < 0.5), *pts
        )
    image, boxes, _, *pts = resize_frame(image, boxes, out_hw, mode, *pts)
    if zoom_out_p > 0 and float(torch.rand(())) < zoom_out_p:
        lo, hi = (math.log(float(v)) for v in zoom_out_range)
        factor = math.exp(lo + (hi - lo) * float(torch.rand(())))
        offset = (float(torch.rand(())), float(torch.rand(())))
        image, boxes, *pts = zoom_out(image, boxes, factor, offset, *pts)
    if points is None:
        return image, boxes
    return image, boxes, pts[0]


def hull_mask(
    hull: "np.ndarray",
    size_hw: Tuple[int, int],
    dilate_px: float,
    feather_px: float,
) -> torch.Tensor:
    """Soft mask of a polygon (an animal's point hull) on a patch, for copy-paste.

    The polygon is filled, dilated by ``dilate_px`` (a square max filter) and its
    edge blurred by a Gaussian of radius ``feather_px``.

    Args:
        hull: ``(k, 2)`` polygon vertices in patch pixels (NaN rows are ignored).
        size_hw: Patch ``(height, width)``.
        dilate_px: Dilation in pixels.
        feather_px: Gaussian blur radius in pixels.

    Returns:
        ``(height, width)`` float32 mask in ``[0, 1]``.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    h, w = int(size_hw[0]), int(size_hw[1])
    pts = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(1)]
    canvas = Image.new("L", (w, h), 0)
    if len(pts) >= 3:
        ImageDraw.Draw(canvas).polygon([tuple(p) for p in pts.tolist()], fill=255)
    size = 2 * int(round(dilate_px)) + 1
    if size > 1:
        canvas = canvas.filter(ImageFilter.MaxFilter(size))
    if feather_px > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(float(feather_px)))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)


def apply_translucent_shelter_or_jacket(
    image: torch.Tensor,
    boxes: torch.Tensor,
    alpha_range: Tuple[float, float] = (0.25, 0.58),
    rng: Optional["np.random.Generator"] = None,
    mode: Optional[str] = None,
) -> torch.Tensor:
    """Synthetic translucent dome or narrow occluding band augmentation.

    Lightweight training-only appearance augmentation with two balanced modes:
      - Mode A (``"shelter"``, 55%): Translucent tinted ellipse with feathered edges
        overlaid on a bounding box on positive frames, or a random frame region on
        negative/empty frames.
      - Mode B (``"band"``, 45%): Narrow angled occluding band crossing 1-2 bounding
        boxes on positive frames, or 1-2 random box-scale regions on negative/empty
        frames so neither mode becomes a positive-only cue.

    Args:
        image: ``(C, H, W)`` or ``(1, C, H, W)`` image tensor (uint8 or float).
        boxes: ``(n, 4)`` xyxy bounding boxes in image pixel coordinates.
        alpha_range: ``(min_alpha, max_alpha)`` for translucent dome tint blending.
        rng: Optional ``np.random.Generator`` (falls back to ``np.random.default_rng()``).
        mode: Optional explicit mode override (``"shelter"`` or ``"band"``); ``None`` draws
            translucent dome 55% / occluding band 45% identically on positive and negative
            frames.

    Returns:
        Augmented image tensor with identical shape and dtype as ``image``.
    """
    import cv2
    import numpy as np

    if rng is None:
        rng = np.random.default_rng()

    squeeze_batch = image.ndim == 4
    x = image[0] if squeeze_batch else image
    C, H, W = x.shape
    orig_dtype = x.dtype
    is_float = orig_dtype.is_floating_point
    hwc = x.permute(1, 2, 0).contiguous().numpy()
    scale_255 = 1.0 if (not is_float or float(hwc.max()) > 1.5) else 255.0
    img_f = hwc.astype(np.float32) * (1.0 if scale_255 == 1.0 else 255.0)

    # Filter valid positive boxes with positive area
    if boxes is not None and boxes.numel() > 0:
        b_np = boxes.detach().cpu().numpy().reshape(-1, 4)
        valid = (
            np.all(np.isfinite(b_np), axis=-1)
            & ((b_np[:, 2] - b_np[:, 0]) > 4.0)
            & ((b_np[:, 3] - b_np[:, 1]) > 4.0)
        )
        b_np = b_np[valid]
    else:
        b_np = np.zeros((0, 4), dtype=np.float32)

    has_boxes = len(b_np) > 0
    if mode is not None:
        if mode not in ("shelter", "band"):
            raise ValueError(f"mode must be 'shelter', 'band', or None; got {mode!r}")
        use_shelter = mode == "shelter"
    else:
        # Balanced 55% shelter / 45% fabric band on BOTH positive and negative frames
        use_shelter = bool(rng.random() < 0.55)

    mask = np.zeros((H, W), dtype=np.float32)
    if use_shelter:
        if has_boxes:
            bi = int(rng.integers(0, len(b_np)))
            x1, y1, x2, y2 = b_np[bi]
            bw, bh = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
            cx = 0.5 * (x1 + x2) + float(rng.uniform(-0.35, 0.35)) * bw
            cy = 0.5 * (y1 + y2) + float(rng.uniform(-0.35, 0.35)) * bh
            rx = max(12, int(round(float(rng.uniform(0.85, 1.75)) * 0.5 * max(bw, bh))))
            ry = max(12, int(round(float(rng.uniform(0.75, 1.55)) * 0.5 * max(bw, bh))))
        else:
            cx = float(rng.uniform(0.15 * W, 0.85 * W))
            cy = float(rng.uniform(0.15 * H, 0.85 * H))
            base = float(rng.uniform(0.08, 0.22)) * min(H, W)
            rx = max(12, int(round(base * float(rng.uniform(0.8, 1.3)))))
            ry = max(12, int(round(base * float(rng.uniform(0.8, 1.3)))))

        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(
            mask,
            (int(round(cx)), int(round(cy))),
            (rx, ry),
            angle,
            0.0,
            360.0,
            1.0,
            thickness=-1,
        )
        # Soft translucent rim feathering
        k = max(3, int(round(0.15 * min(rx, ry))) | 1)
        k = min(k, 31)
        mask = cv2.GaussianBlur(mask, (k, k), 0)

        # Translucent tinted palette (red, deep crimson, amber, neutral gray, blue)
        palettes = [
            (185.0, 22.0, 22.0),
            (150.0, 15.0, 20.0),
            (175.0, 80.0, 20.0),
            (70.0, 70.0, 75.0),
            (35.0, 65.0, 130.0),
        ]
        p_idx = int(rng.choice(len(palettes), p=[0.35, 0.20, 0.15, 0.20, 0.10]))
        tint_rgb = np.array(palettes[p_idx], dtype=np.float32) * float(
            rng.uniform(0.8, 1.15)
        )
        tint = tint_rgb[:C] if C <= 3 else np.pad(tint_rgb, (0, C - 3))
        if C == 1:
            tint = np.array([float(np.mean(tint_rgb))], dtype=np.float32)
        alpha = float(rng.uniform(alpha_range[0], alpha_range[1]))
        blend_w = (alpha * mask)[..., None]
        img_f = (1.0 - blend_w) * img_f + blend_w * tint[None, None, :]
    else:
        # Mode B: Narrow angled occluding band across 1..2 boxes on positive frames,
        # or 1..2 random box-scale regions on empty/negative frames.
        if has_boxes:
            n_pick = min(len(b_np), int(rng.integers(1, 3)))
            chosen = rng.choice(len(b_np), size=n_pick, replace=False)
            targets = []
            for bi in chosen:
                x1, y1, x2, y2 = b_np[int(bi)]
                bw, bh = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
                cx = 0.5 * (x1 + x2) + float(rng.uniform(-0.15, 0.15)) * bw
                cy = 0.5 * (y1 + y2) + float(rng.uniform(-0.15, 0.15)) * bh
                targets.append((cx, cy, bw, bh))
        else:
            n_pick = int(rng.integers(1, 3))
            targets = []
            for _ in range(n_pick):
                cx = float(rng.uniform(0.15 * W, 0.85 * W))
                cy = float(rng.uniform(0.15 * H, 0.85 * H))
                base = max(16.0, float(rng.uniform(0.06, 0.16)) * min(H, W))
                bw = base * float(rng.uniform(0.75, 1.35))
                bh = base * float(rng.uniform(0.75, 1.35))
                targets.append((cx, cy, bw, bh))

        j_palettes = [
            (220.0, 220.0, 225.0),
            (145.0, 145.0, 150.0),
            (45.0, 45.0, 50.0),
            (55.0, 95.0, 165.0),
            (165.0, 55.0, 55.0),
        ]
        for cx, cy, bw, bh in targets:
            band_len = float(rng.uniform(0.75, 1.15)) * max(bw, bh)
            band_w = max(3.0, float(rng.uniform(0.14, 0.28)) * min(bw, bh))
            theta = float(rng.uniform(0.0, math.pi))
            dx, dy = math.cos(theta) * 0.5 * band_len, math.sin(theta) * 0.5 * band_len
            nx, ny = -math.sin(theta) * 0.5 * band_w, math.cos(theta) * 0.5 * band_w
            poly = np.array(
                [
                    [cx - dx - nx, cy - dy - ny],
                    [cx + dx - nx, cy + dy - ny],
                    [cx + dx + nx, cy + dy + ny],
                    [cx - dx + nx, cy - dy + ny],
                ],
                dtype=np.int32,
            )
            local_m = np.zeros((H, W), dtype=np.float32)
            cv2.fillConvexPoly(local_m, poly, 1.0)
            local_m = cv2.GaussianBlur(local_m, (3, 3), 0)
            j_rgb = np.array(
                j_palettes[int(rng.integers(0, len(j_palettes)))], dtype=np.float32
            ) * float(rng.uniform(0.85, 1.15))
            j_col = j_rgb[:C] if C <= 3 else np.pad(j_rgb, (0, C - 3))
            if C == 1:
                j_col = np.array([float(np.mean(j_rgb))], dtype=np.float32)
            alpha = float(rng.uniform(0.55, 0.90))
            bw_m = (alpha * local_m)[..., None]
            img_f = (1.0 - bw_m) * img_f + bw_m * j_col[None, None, :]

    img_f = np.clip(img_f, 0.0, 255.0)
    if is_float:
        out_np = (img_f / scale_255).astype(hwc.dtype)
    else:
        out_np = np.rint(img_f).astype(np.uint8)
    out_t = (
        torch.from_numpy(np.ascontiguousarray(out_np)).permute(2, 0, 1).to(orig_dtype)
    )
    return out_t[None] if squeeze_batch else out_t


#: Loaded patch banks by path (shared by every ``HardFixtureCopyPaste`` of a worker).
_HARD_FIXTURE_CACHE = {}

#: Arrays a hard-negative patch bank must hold.
HARD_FIXTURE_BANK_ARRAYS = ("patch_data", "patch_offsets", "patch_shapes", "rel_wh")


def _soft_fixture_mask(h: int, w: int, feather: float = 0.18):
    """``(h, w)`` float32 alpha in ``[0, 1]``: a superellipse feathered to 0 at the edge.

    The superellipse (exponent 4) keeps a rectangular patch's inside opaque while
    its corners and border fade out over ``feather`` of the half-size (cosine
    ramp, then a small Gaussian blur).
    """
    import cv2
    import numpy as np

    ys = np.linspace(-1.0, 1.0, max(h, 1), dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, max(w, 1), dtype=np.float32)[None, :]
    r = (np.abs(xs) ** 4 + np.abs(ys) ** 4) ** 0.25
    edge = max(float(feather), 1e-3)
    inner = max(0.0, 1.0 - 2.0 * edge)
    t = np.clip((1.0 - r) / max(1.0 - inner, 1e-3), 0.0, 1.0)
    mask = 0.5 - 0.5 * np.cos(math.pi * t)
    if feather > 0.0 and min(h, w) >= 5:
        k = min(max(3, int(round(0.25 * feather * min(h, w))) | 1), 15)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


class HardFixtureCopyPaste:
    """Paste hard-negative patches onto the background of a training frame.

    Experimental (``augmentation_config.detr.hard_fixture_*``). Each call (with
    probability ``p``) pastes ``min_patches..max_patches`` patches drawn from a
    bank of image patches, typically cut from frames without any target (objects
    the detector mistakes for targets), into places that do not overlap any
    target box (padded by ``margin_px``) or an earlier patch. Patches are flipped
    and rotated by multiples of 90 degrees at random, sized from their stored
    relative size times a log-uniform ``scale_range`` factor (capped at 0.32 of
    the frame's shorter side), brightness-matched 30% of the way toward the spot
    they cover, and blended with a feathered mask. No boxes are added, so the
    pasted patches are background. Black letterbox padding at the bottom/right is
    left alone (patches go inside the non-zero content).

    The bank is a ``.npz`` (loaded with ``allow_pickle=False``) with
    ``patch_data`` (uint8, every RGB patch flattened and concatenated),
    ``patch_offsets`` (``N + 1`` int64 start offsets into ``patch_data``),
    ``patch_shapes`` (``(N, 3)`` int32 ``(h, w, 3)``) and ``rel_wh`` (``(N, 2)``
    float32 patch width and height relative to the frame they came from).

    Args:
        bank_path: Path to the ``.npz`` bank.
        p: Probability of pasting on a frame.
        min_patches: Fewest patches per pasted frame.
        max_patches: Most patches per pasted frame.
        scale_range: Log-uniform size factor range.
        feather: Mask feather (fraction of the half-size).
        margin_px: Padding of the target boxes the patches must avoid.
        max_tries: Placement attempts per patch.
    """

    def __init__(
        self,
        bank_path: str,
        p: float = 0.35,
        min_patches: int = 1,
        max_patches: int = 3,
        scale_range: Tuple[float, float] = (0.6, 1.4),
        feather: float = 0.18,
        margin_px: float = 2.0,
        max_tries: int = 25,
    ):
        """Check the bank and store the options; the bank loads on first use."""
        from sleap_nn.data.photometric_extra import validate_npz_bank

        validate_npz_bank(bank_path, HARD_FIXTURE_BANK_ARRAYS, "hard_fixture_bank")
        self.bank_path = str(bank_path)
        self.p = float(p)
        self.min_patches = max(1, int(min_patches))
        self.max_patches = max(self.min_patches, int(max_patches))
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.feather = float(feather)
        self.margin_px = float(margin_px)
        self.max_tries = int(max_tries)
        self._loaded = None

    def _ensure_loaded(self):
        import numpy as np

        if self._loaded is not None:
            return self._loaded
        cached = _HARD_FIXTURE_CACHE.get(self.bank_path)
        if cached is None:
            with np.load(self.bank_path, allow_pickle=False) as data:
                cached = {
                    "patch_data": np.ascontiguousarray(data["patch_data"]),
                    "patch_offsets": np.asarray(data["patch_offsets"], dtype=np.int64),
                    "patch_shapes": np.asarray(data["patch_shapes"], dtype=np.int32),
                    "rel_wh": np.asarray(data["rel_wh"], dtype=np.float32),
                }
            cached["n"] = int(len(cached["patch_shapes"]))
            _HARD_FIXTURE_CACHE[self.bank_path] = cached
        self._loaded = cached
        return cached

    def get_patch(self, idx: int):
        """Patch ``idx`` as an ``(h, w, 3)`` uint8 array and its ``(rel_w, rel_h)``."""
        bank = self._ensure_loaded()
        lo = int(bank["patch_offsets"][idx])
        hi = int(bank["patch_offsets"][idx + 1])
        shape = tuple(int(v) for v in bank["patch_shapes"][idx])
        patch = bank["patch_data"][lo:hi].reshape(shape)
        return patch, (float(bank["rel_wh"][idx, 0]), float(bank["rel_wh"][idx, 1]))

    def __call__(
        self,
        image: torch.Tensor,
        boxes: Optional[torch.Tensor],
        rng=None,
        return_placed_boxes: bool = False,
    ):
        """Paste patches into the background of ``image``.

        Args:
            image: ``(C, H, W)`` or ``(1, C, H, W)`` image, uint8 or float (in
                ``[0, 255]`` or ``[0, 1]``).
            boxes: ``(N, 4)`` target boxes, ``xyxy`` pixels (not modified).
            rng: ``np.random.Generator`` (default: a fresh one).
            return_placed_boxes: Also return the pasted ``(x1, y1, x2, y2)``.

        Returns:
            The image (same shape and dtype), or ``(image, placed boxes)``.
        """
        import cv2
        import numpy as np

        if rng is None:
            rng = np.random.default_rng()
        if self.p <= 0.0 or float(rng.random()) >= self.p:
            return (image, []) if return_placed_boxes else image
        bank = self._ensure_loaded()
        if bank["n"] <= 0:
            return (image, []) if return_placed_boxes else image

        squeeze_batch = image.ndim == 4
        x = image[0] if squeeze_batch else image
        C = x.shape[0]
        orig_dtype = x.dtype
        is_float = orig_dtype.is_floating_point
        hwc = x.permute(1, 2, 0).contiguous().numpy()
        scale_255 = 1.0 if (not is_float or float(hwc.max()) > 1.5) else 255.0
        img_f = hwc.astype(np.float32) * scale_255

        # Paste inside the non-zero content (letterbox padding is bottom/right).
        nz = np.any(img_f > 0.5, axis=-1)
        if np.any(nz):
            Hc = int(np.flatnonzero(nz.any(axis=1))[-1]) + 1
            Wc = int(np.flatnonzero(nz.any(axis=0))[-1]) + 1
        else:
            Hc, Wc = img_f.shape[:2]

        if boxes is not None and boxes.numel() > 0:
            forbidden = boxes.detach().cpu().numpy().reshape(-1, 4).astype(np.float32)
            valid = (
                np.all(np.isfinite(forbidden), axis=-1)
                & ((forbidden[:, 2] - forbidden[:, 0]) > 0.0)
                & ((forbidden[:, 3] - forbidden[:, 1]) > 0.0)
            )
            forbidden = forbidden[valid]
        else:
            forbidden = np.zeros((0, 4), dtype=np.float32)
        if len(forbidden) > 0 and self.margin_px > 0.0:
            forbidden[:, :2] -= self.margin_px
            forbidden[:, 2:] += self.margin_px

        n_paste = int(rng.integers(self.min_patches, self.max_patches + 1))
        placed: List[Tuple[int, int, int, int]] = []
        max_side = max(24, int(round(0.32 * min(Hc, Wc))))
        lo_s, hi_s = math.log(self.scale_range[0]), math.log(self.scale_range[1])

        for _ in range(n_paste):
            patch, (rel_w, rel_h) = self.get_patch(int(rng.integers(0, bank["n"])))
            if rng.random() < 0.5:
                patch = patch[:, ::-1]
            if rng.random() < 0.5:
                patch = patch[::-1, :]
            turns = int(rng.integers(0, 4))
            if turns:
                patch = np.rot90(patch, turns)
                if turns % 2 == 1:
                    rel_w, rel_h = rel_h, rel_w

            sc = math.exp(lo_s + (hi_s - lo_s) * float(rng.random()))
            tw = int(round(max(rel_w * Wc, 20.0) * sc))
            th = int(round(max(rel_h * Hc, 20.0) * sc))
            if max(th, tw) > max_side:
                r = max_side / float(max(th, tw))
                th = max(12, int(round(th * r)))
                tw = max(12, int(round(tw * r)))
            th = min(max(th, 12), Hc)
            tw = min(max(tw, 12), Wc)
            if th >= Hc or tw >= Wc:
                continue

            found = None
            for _try in range(self.max_tries):
                ox = int(rng.integers(0, Wc - tw + 1))
                oy = int(rng.integers(0, Hc - th + 1))
                x2, y2 = ox + tw, oy + th
                if len(forbidden) > 0:
                    apart = (
                        (x2 <= forbidden[:, 0])
                        | (ox >= forbidden[:, 2])
                        | (y2 <= forbidden[:, 1])
                        | (oy >= forbidden[:, 3])
                    )
                    if not bool(np.all(apart)):
                        continue
                found = (ox, oy, x2, y2)
                break
            if found is None:
                continue

            ox, oy, x2, y2 = found
            resized = cv2.resize(
                np.ascontiguousarray(patch), (tw, th), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
            if C == 1:
                gray = cv2.cvtColor(
                    np.clip(resized, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
                )
                resized = gray[:, :, None].astype(np.float32)
            elif C != 3:
                resized = resized[:, :, :C]

            dst = img_f[oy:y2, ox:x2]
            src_mean = float(resized.mean())
            dst_mean = float(dst.mean())
            if src_mean > 1.0 and dst_mean > 1.0:
                gain = float(np.clip((dst_mean / src_mean) ** 0.30, 0.70, 1.45))
                resized = np.clip(resized * gain, 0.0, 255.0)

            alpha = _soft_fixture_mask(th, tw, feather=self.feather)[..., None]
            img_f[oy:y2, ox:x2] = alpha * resized + (1.0 - alpha) * dst
            placed.append(found)
            forbidden = np.concatenate(
                [forbidden, np.array([found], dtype=np.float32)], axis=0
            )

        img_f = np.clip(img_f, 0.0, 255.0)
        if is_float:
            out_np = (img_f / scale_255).astype(hwc.dtype)
        else:
            out_np = np.rint(img_f).astype(np.uint8)
        out_t = (
            torch.from_numpy(np.ascontiguousarray(out_np))
            .permute(2, 0, 1)
            .to(orig_dtype)
        )
        out_t = out_t[None] if squeeze_batch else out_t
        return (out_t, placed) if return_placed_boxes else out_t
