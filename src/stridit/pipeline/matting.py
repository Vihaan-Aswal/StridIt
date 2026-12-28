"""Headless matting crop planner, chunking, and full-res paste-back (M5-01/02/05, D-05/06/08).

Implements bounding-box union crop planning within the 0.42 MP (or 0.94 MP High
detail) pixel budget (docs/06 §4), waste-based chunk splitting, optional fast
guided edge refinement (D-08, default off), and seam-free full-resolution alpha
paste-back (docs/06 §6).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.core.errors import BadInputError

DEFAULT_MATTING_BUDGET_MP = 0.42
HIGH_DETAIL_MATTING_BUDGET_MP = 0.94
ULTRA_MATTING_BUDGET_MP = 2.07
MAX_MATTING_PIXELS = 1_000_000  # D-06: default safe matting pixel cap (<= 0.94 MP)
MAX_MATTING_PIXELS_ULTRA = 2_100_000  # CR-09: MatAnyone-E Ultra / Native cap (<= 2.07 MP)
DEFAULT_CROP_MARGIN = 0.12
DEFAULT_WASTE_SPLIT_THRESHOLD = 1.65
DEFAULT_SINGLE_CHUNK_WASTE_LIMIT = 1.5
DEFAULT_CHUNK_LENGTH = 48
DEFAULT_CHUNK_OVERLAP = 4
MIN_SPLIT_CHUNK_FRAMES = 8
DEFAULT_SEAM_FEATHER_PX = 8


@dataclass(frozen=True)
class CropBox:
    """Full-resolution crop rectangle ``[x0, y0, x1, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass(frozen=True)
class MattingChunkPlan:
    """Planned matting chunk over ``[start_frame, end_frame]`` inclusive."""

    chunk_index: int
    start_frame: int
    end_frame: int
    seed_frame: int
    empty: bool
    crop_box: CropBox | None
    matte_w: int
    matte_h: int
    scale: float
    crop_waste: float
    overlap_prev: int = 0

    @property
    def count(self) -> int:
        return self.end_frame - self.start_frame + 1


def mask_bbox_xyxy(mask_u8: NDArray[np.uint8]) -> tuple[int, int, int, int] | None:
    """Return ``(x0, y0, x1, y1)`` bounding box of ``mask_u8 > 127`` or ``None`` if empty."""
    if mask_u8.ndim != 2:
        raise BadInputError(f"Expected 2D mask, got shape {mask_u8.shape}")
    binary = mask_u8 > 127
    rows = binary.any(axis=1)
    if not bool(rows.any()):
        return None
    cols = binary.any(axis=0)
    y_idx = np.flatnonzero(rows)
    x_idx = np.flatnonzero(cols)
    return int(x_idx[0]), int(y_idx[0]), int(x_idx[-1]) + 1, int(y_idx[-1]) + 1


def scale_and_pad_box(
    proxy_box: tuple[int, int, int, int],
    proxy_w: int,
    proxy_h: int,
    full_w: int,
    full_h: int,
    margin: float = DEFAULT_CROP_MARGIN,
) -> CropBox:
    """Scale proxy box to full resolution, add ``margin`` each side, and clamp."""
    if proxy_w <= 0 or proxy_h <= 0 or full_w < 2 or full_h < 2:
        raise BadInputError("Frame dimensions must be valid and >= 2")
    px0, py0, px1, py1 = proxy_box
    if px1 <= px0 or py1 <= py0:
        raise BadInputError(f"Invalid proxy box: {proxy_box}")

    sx = full_w / float(proxy_w)
    sy = full_h / float(proxy_h)

    fx0 = px0 * sx
    fy0 = py0 * sy
    fx1 = px1 * sx
    fy1 = py1 * sy

    bw = max(1.0, fx1 - fx0)
    bh = max(1.0, fy1 - fy0)
    pad_x = bw * margin
    pad_y = bh * margin

    x0 = max(0, int(math.floor(fx0 - pad_x)))
    y0 = max(0, int(math.floor(fy0 - pad_y)))
    x1 = min(full_w, int(math.ceil(fx1 + pad_x)))
    y1 = min(full_h, int(math.ceil(fy1 + pad_y)))

    if x1 - x0 < 2:
        x0 = max(0, min(full_w - 2, x0))
        x1 = min(full_w, x0 + 2)
    if y1 - y0 < 2:
        y0 = max(0, min(full_h - 2, y0))
        y1 = min(full_h, y0 + 2)

    return CropBox(x0=x0, y0=y0, x1=x1, y1=y1)


def compute_matting_size(
    crop_w: int,
    crop_h: int,
    budget_mp: float = DEFAULT_MATTING_BUDGET_MP,
    *,
    max_pixels: int | None = None,
) -> tuple[int, int, float]:
    """Compute even matting input dimensions within ``budget_mp`` without upscaling.

    Implements ``docs/06 §4``:
    ``s = min(1, sqrt(budget_px / (crop_w * crop_h)))``, rounded to even ints.
    """
    if crop_w < 2 or crop_h < 2:
        raise BadInputError(f"Crop dimensions must be >= 2, got {crop_w}x{crop_h}")
    if budget_mp <= 0:
        raise BadInputError(f"budget_mp must be > 0, got {budget_mp}")

    cap_px = (
        max_pixels
        if max_pixels is not None
        else (MAX_MATTING_PIXELS_ULTRA if budget_mp > 1.0 else MAX_MATTING_PIXELS)
    )
    budget_px = min(float(cap_px), float(budget_mp) * 1_000_000.0)
    crop_area = float(crop_w * crop_h)
    scale = min(1.0, math.sqrt(budget_px / crop_area))

    def _even_down(val: float, limit: int) -> int:
        even = (int(math.floor(val)) // 2) * 2
        if even < 2:
            even = 2
        return min(limit if limit % 2 == 0 else limit - 1, even)

    limit_w = crop_w if crop_w % 2 == 0 else crop_w - 1
    limit_h = crop_h if crop_h % 2 == 0 else crop_h - 1
    out_w = max(2, _even_down(crop_w * scale, max(2, limit_w)))
    out_h = max(2, _even_down(crop_h * scale, max(2, limit_h)))

    # Ensure rounding never exceeds budget_px
    while out_w * out_h > int(budget_px) and (out_w > 2 or out_h > 2):
        if out_w >= out_h and out_w > 2:
            out_w -= 2
        elif out_h > 2:
            out_h -= 2
        else:
            break

    actual_scale = min(out_w / float(crop_w), out_h / float(crop_h))
    return out_w, out_h, actual_scale


def _summarize_span(
    start_frame: int,
    end_frame: int,
    boxes: dict[int, CropBox],
    proxy_w: int,
    proxy_h: int,
    full_w: int,
    full_h: int,
    *,
    budget_mp: float,
    margin: float,
) -> MattingChunkPlan:
    # Compute union over raw boxes by converting back or taking min/max of padded boxes
    # Using union of per-frame padded boxes keeps margin invariant; compute union from
    # raw proxy boxes if available, or directly from CropBox min/max.
    ux0 = min(boxes[f].x0 for f in range(start_frame, end_frame + 1))
    uy0 = min(boxes[f].y0 for f in range(start_frame, end_frame + 1))
    ux1 = max(boxes[f].x1 for f in range(start_frame, end_frame + 1))
    uy1 = max(boxes[f].y1 for f in range(start_frame, end_frame + 1))
    union_box = CropBox(x0=ux0, y0=uy0, x1=ux1, y1=uy1)

    mean_area = sum(boxes[f].area for f in range(start_frame, end_frame + 1)) / float(
        end_frame - start_frame + 1
    )
    crop_waste = union_box.area / max(1.0, mean_area)
    matte_w, matte_h, scale = compute_matting_size(
        union_box.width, union_box.height, budget_mp=budget_mp
    )
    return MattingChunkPlan(
        chunk_index=0,
        start_frame=start_frame,
        end_frame=end_frame,
        seed_frame=start_frame,
        empty=False,
        crop_box=union_box,
        matte_w=matte_w,
        matte_h=matte_h,
        scale=scale,
        crop_waste=crop_waste,
    )


def _split_chunk_recursive(
    start_frame: int,
    end_frame: int,
    raw_boxes: dict[int, tuple[int, int, int, int]],
    padded_boxes: dict[int, CropBox],
    proxy_w: int,
    proxy_h: int,
    full_w: int,
    full_h: int,
    *,
    budget_mp: float,
    margin: float,
    waste_split_threshold: float,
) -> list[MattingChunkPlan]:
    # Compute exact union box from raw proxy boxes + margin (docs/06 §4 step 1-2)
    rx0 = min(raw_boxes[f][0] for f in range(start_frame, end_frame + 1))
    ry0 = min(raw_boxes[f][1] for f in range(start_frame, end_frame + 1))
    rx1 = max(raw_boxes[f][2] for f in range(start_frame, end_frame + 1))
    ry1 = max(raw_boxes[f][3] for f in range(start_frame, end_frame + 1))
    union_box = scale_and_pad_box(
        (rx0, ry0, rx1, ry1), proxy_w, proxy_h, full_w, full_h, margin=margin
    )

    n = end_frame - start_frame + 1
    mean_area = sum(padded_boxes[f].area for f in range(start_frame, end_frame + 1)) / float(n)
    crop_waste = union_box.area / max(1.0, mean_area)

    if crop_waste > waste_split_threshold and n >= 2 * MIN_SPLIT_CHUNK_FRAMES:
        mid = start_frame + (n // 2) - 1
        left = _split_chunk_recursive(
            start_frame,
            mid,
            raw_boxes,
            padded_boxes,
            proxy_w,
            proxy_h,
            full_w,
            full_h,
            budget_mp=budget_mp,
            margin=margin,
            waste_split_threshold=waste_split_threshold,
        )
        right = _split_chunk_recursive(
            mid + 1,
            end_frame,
            raw_boxes,
            padded_boxes,
            proxy_w,
            proxy_h,
            full_w,
            full_h,
            budget_mp=budget_mp,
            margin=margin,
            waste_split_threshold=waste_split_threshold,
        )
        return [*left, *right]

    matte_w, matte_h, scale = compute_matting_size(
        union_box.width, union_box.height, budget_mp=budget_mp
    )
    return [
        MattingChunkPlan(
            chunk_index=0,
            start_frame=start_frame,
            end_frame=end_frame,
            seed_frame=start_frame,
            empty=False,
            crop_box=union_box,
            matte_w=matte_w,
            matte_h=matte_h,
            scale=scale,
            crop_waste=crop_waste,
        )
    ]


def plan_matting_chunks(
    start_frame: int,
    end_frame: int,
    get_mask: Callable[[int], NDArray[np.uint8] | None],
    proxy_w: int,
    proxy_h: int,
    full_w: int,
    full_h: int,
    *,
    budget_mp: float = DEFAULT_MATTING_BUDGET_MP,
    margin: float = DEFAULT_CROP_MARGIN,
    chunk_length: int = DEFAULT_CHUNK_LENGTH,
    single_chunk_waste_limit: float = DEFAULT_SINGLE_CHUNK_WASTE_LIMIT,
    waste_split_threshold: float = DEFAULT_WASTE_SPLIT_THRESHOLD,
    overlap_frames: int = DEFAULT_CHUNK_OVERLAP,
) -> list[MattingChunkPlan]:
    """Plan matting chunks and crop boxes over ``[start_frame, end_frame]`` inclusive.

    Separates empty/lost-track frames into ``empty=True`` chunks (which skip GPU
    matting and emit black mattes) so every non-empty chunk starts on a valid
    seed frame. Non-empty spans stay as a single chunk when ``crop_waste <=
    single_chunk_waste_limit``, otherwise partition into ``chunk_length``
    chunks and recursively split chunks with ``crop_waste > waste_split_threshold``.
    """
    if start_frame < 0 or end_frame < start_frame:
        raise BadInputError(f"Invalid frame range [{start_frame}, {end_frame}]")
    if chunk_length < 1:
        raise BadInputError(f"chunk_length must be >= 1, got {chunk_length}")

    raw_boxes: dict[int, tuple[int, int, int, int]] = {}
    padded_boxes: dict[int, CropBox] = {}
    for fidx in range(start_frame, end_frame + 1):
        mask = get_mask(fidx)
        if mask is None:
            continue
        bbox = mask_bbox_xyxy(mask)
        if bbox is None:
            continue
        raw_boxes[fidx] = bbox
        padded_boxes[fidx] = scale_and_pad_box(
            bbox, proxy_w, proxy_h, full_w, full_h, margin=margin
        )

    # Group contiguous empty vs non-empty spans
    spans: list[tuple[bool, int, int]] = []
    cur_empty = start_frame not in raw_boxes
    cur_start = start_frame
    for fidx in range(start_frame + 1, end_frame + 1):
        is_empty = fidx not in raw_boxes
        if is_empty != cur_empty:
            spans.append((cur_empty, cur_start, fidx - 1))
            cur_empty = is_empty
            cur_start = fidx
    spans.append((cur_empty, cur_start, end_frame))

    plans: list[MattingChunkPlan] = []
    for is_empty, sp_start, sp_end in spans:
        if is_empty:
            plans.append(
                MattingChunkPlan(
                    chunk_index=0,
                    start_frame=sp_start,
                    end_frame=sp_end,
                    seed_frame=sp_start,
                    empty=True,
                    crop_box=None,
                    matte_w=0,
                    matte_h=0,
                    scale=0.0,
                    crop_waste=0.0,
                )
            )
            continue

        # Check whole non-empty span waste (docs/06 §4 P-05 rule)
        rx0 = min(raw_boxes[f][0] for f in range(sp_start, sp_end + 1))
        ry0 = min(raw_boxes[f][1] for f in range(sp_start, sp_end + 1))
        rx1 = max(raw_boxes[f][2] for f in range(sp_start, sp_end + 1))
        ry1 = max(raw_boxes[f][3] for f in range(sp_start, sp_end + 1))
        whole_union = scale_and_pad_box(
            (rx0, ry0, rx1, ry1), proxy_w, proxy_h, full_w, full_h, margin=margin
        )
        whole_n = sp_end - sp_start + 1
        whole_mean_area = sum(padded_boxes[f].area for f in range(sp_start, sp_end + 1)) / float(
            whole_n
        )
        whole_waste = whole_union.area / max(1.0, whole_mean_area)

        if whole_waste <= single_chunk_waste_limit:
            matte_w, matte_h, scale = compute_matting_size(
                whole_union.width, whole_union.height, budget_mp=budget_mp
            )
            plans.append(
                MattingChunkPlan(
                    chunk_index=0,
                    start_frame=sp_start,
                    end_frame=sp_end,
                    seed_frame=sp_start,
                    empty=False,
                    crop_box=whole_union,
                    matte_w=matte_w,
                    matte_h=matte_h,
                    scale=scale,
                    crop_waste=whole_waste,
                )
            )
        else:
            pos = sp_start
            while pos <= sp_end:
                sub_end = min(sp_end, pos + chunk_length - 1)
                plans.extend(
                    _split_chunk_recursive(
                        pos,
                        sub_end,
                        raw_boxes,
                        padded_boxes,
                        proxy_w,
                        proxy_h,
                        full_w,
                        full_h,
                        budget_mp=budget_mp,
                        margin=margin,
                        waste_split_threshold=waste_split_threshold,
                    )
                )
                pos = sub_end + 1

    indexed: list[MattingChunkPlan] = []
    for idx, p in enumerate(plans):
        ov = 0
        s_frame = p.start_frame
        seed_f = p.seed_frame
        c_box = p.crop_box
        mw, mh, sc, waste = p.matte_w, p.matte_h, p.scale, p.crop_waste

        if (
            overlap_frames > 0
            and idx > 0
            and not p.empty
            and not plans[idx - 1].empty
            and plans[idx - 1].end_frame + 1 == p.start_frame
        ):
            prev_p = plans[idx - 1]
            ov = min(overlap_frames, prev_p.count, p.count)
            if ov > 0:
                s_frame = p.start_frame - ov
                seed_f = s_frame
                rx0 = min(raw_boxes[f][0] for f in range(s_frame, p.end_frame + 1))
                ry0 = min(raw_boxes[f][1] for f in range(s_frame, p.end_frame + 1))
                rx1 = max(raw_boxes[f][2] for f in range(s_frame, p.end_frame + 1))
                ry1 = max(raw_boxes[f][3] for f in range(s_frame, p.end_frame + 1))
                c_box = scale_and_pad_box(
                    (rx0, ry0, rx1, ry1), proxy_w, proxy_h, full_w, full_h, margin=margin
                )
                n_ov = p.end_frame - s_frame + 1
                mean_area = sum(
                    padded_boxes[f].area for f in range(s_frame, p.end_frame + 1)
                ) / float(n_ov)
                waste = c_box.area / max(1.0, mean_area)
                mw, mh, sc = compute_matting_size(c_box.width, c_box.height, budget_mp=budget_mp)

        indexed.append(
            MattingChunkPlan(
                chunk_index=idx,
                start_frame=s_frame,
                end_frame=p.end_frame,
                seed_frame=seed_f,
                empty=p.empty,
                crop_box=c_box,
                matte_w=mw,
                matte_h=mh,
                scale=sc,
                crop_waste=waste,
                overlap_prev=ov,
            )
        )
    return indexed


def select_dirty_matting_chunks(
    chunks: list[MattingChunkPlan],
    dirty_frames: set[int],
) -> list[MattingChunkPlan]:
    """Return only non-empty chunks whose frame span intersects ``dirty_frames`` (v0.2-B).

    Includes any immediately following chunk whose ``overlap_prev`` region touches
    a dirty frame so chunk boundary crossfades remain consistent.
    """
    if not dirty_frames:
        return []
    sorted_dirty = sorted(dirty_frames)
    selected: list[MattingChunkPlan] = []
    for plan in chunks:
        if plan.empty or plan.crop_box is None:
            continue
        pos = bisect.bisect_left(sorted_dirty, plan.start_frame)
        if pos < len(sorted_dirty) and sorted_dirty[pos] <= plan.end_frame:
            selected.append(plan)
    return selected


def prepare_first_mask_crop(
    proxy_mask_u8: NDArray[np.uint8],
    crop_box: CropBox,
    matte_w: int,
    matte_h: int,
    full_w: int,
    full_h: int,
) -> NDArray[np.uint8]:
    """Extract and resize the chunk seed binary mask ``(0/255)`` to ``(matte_h, matte_w)``."""
    if proxy_mask_u8.ndim != 2:
        raise BadInputError(f"Expected 2D proxy mask, got {proxy_mask_u8.shape}")
    proxy_h, proxy_w = proxy_mask_u8.shape
    sx = proxy_w / float(max(1, full_w))
    sy = proxy_h / float(max(1, full_h))
    px0 = max(0, min(proxy_w - 1, int(math.floor(crop_box.x0 * sx))))
    py0 = max(0, min(proxy_h - 1, int(math.floor(crop_box.y0 * sy))))
    px1 = max(px0 + 1, min(proxy_w, int(math.ceil(crop_box.x1 * sx))))
    py1 = max(py0 + 1, min(proxy_h, int(math.ceil(crop_box.y1 * sy))))
    cropped = proxy_mask_u8[py0:py1, px0:px1]
    resized = cv2.resize(cropped, (matte_w, matte_h), interpolation=cv2.INTER_NEAREST)
    binary = ((resized > 127).astype(np.uint8)) * np.uint8(255)
    return np.ascontiguousarray(binary, dtype=np.uint8)


def prepare_seed_alpha_crop(
    full_alpha_u8: NDArray[np.uint8],
    crop_box: CropBox,
    matte_w: int,
    matte_h: int,
) -> NDArray[np.uint8]:
    """Crop and resize a refined full-res soft alpha ``(0–255)`` to ``(matte_h, matte_w)``."""
    if full_alpha_u8.ndim != 2:
        raise BadInputError(f"Expected 2D full alpha, got {full_alpha_u8.shape}")
    cropped = full_alpha_u8[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
    if cropped.shape == (matte_h, matte_w):
        return np.ascontiguousarray(cropped, dtype=np.uint8)
    interp = (
        cv2.INTER_AREA
        if (matte_w <= crop_box.width and matte_h <= crop_box.height)
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(cropped, (matte_w, matte_h), interpolation=interp)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def blend_overlap_alpha(
    prev_alpha_u8: NDArray[np.uint8],
    curr_alpha_u8: NDArray[np.uint8],
    overlap_index: int,
    overlap_count: int,
) -> NDArray[np.uint8]:
    """Linearly crossfade two full-res alpha mattes across ``overlap_count`` frames."""
    if prev_alpha_u8.shape != curr_alpha_u8.shape:
        raise BadInputError(
            f"Overlap alpha shape mismatch: {prev_alpha_u8.shape} vs {curr_alpha_u8.shape}"
        )
    w = (overlap_index + 1) / float(max(1, overlap_count) + 1)
    blended = cv2.addWeighted(prev_alpha_u8, 1.0 - w, curr_alpha_u8, w, 0.0)
    return np.ascontiguousarray(blended, dtype=np.uint8)


def refine_alpha_guided(
    alpha_f32: NDArray[np.float32],
    guide_gray_f32: NDArray[np.float32],
    *,
    upscale_factor: float,
    eps: float = 2e-4,
    subsample: int = 2,
) -> NDArray[np.float32]:
    """Fast guided filter on float32 ``[0, 1]`` alpha using grayscale guide (D-08)."""
    radius = int(np.clip(round(2.0 * max(1.0, upscale_factor)), 4, 24))
    h, w = alpha_f32.shape
    sub = max(1, subsample)
    sh = max(2, h // sub)
    sw = max(2, w // sub)
    r_sub = max(1, radius // sub)
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    p_sub = cv2.resize(alpha_f32, (sw, sh), interpolation=cv2.INTER_AREA)
    i_sub = cv2.resize(guide_gray_f32, (sw, sh), interpolation=cv2.INTER_AREA)

    mean_i = cv2.boxFilter(i_sub, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(i_sub * i_sub, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(i_sub * p_sub, cv2.CV_32F, ksize)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a_sub = cov_ip / (var_i + eps)
    b_sub = mean_p - a_sub * mean_i

    mean_a: NDArray[np.float32] = np.asarray(
        cv2.resize(a_sub, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )
    mean_b: NDArray[np.float32] = np.asarray(
        cv2.resize(b_sub, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )
    mean_a *= guide_gray_f32
    mean_a += mean_b
    np.clip(mean_a, 0.0, 1.0, out=mean_a)
    return mean_a


def paste_alpha_to_full_frame(
    alpha_crop_u8: NDArray[np.uint8] | None,
    crop_box: CropBox | None,
    full_w: int,
    full_h: int,
    *,
    seam_feather_px: int = DEFAULT_SEAM_FEATHER_PX,
    full_rgb: NDArray[np.uint8] | None = None,
    refine_edges: bool = False,
) -> NDArray[np.uint8]:
    """Upscale crop alpha and paste into a full-res black matte without border seams."""
    if full_w < 2 or full_h < 2:
        raise BadInputError(f"Invalid full frame size {full_w}x{full_h}")

    full_matte: NDArray[np.uint8] = np.zeros((full_h, full_w), dtype=np.uint8)
    if alpha_crop_u8 is None or crop_box is None or crop_box.width <= 0 or crop_box.height <= 0:
        return full_matte

    if crop_box.x0 < 0 or crop_box.y0 < 0 or crop_box.x1 > full_w or crop_box.y1 > full_h:
        raise BadInputError(f"CropBox {crop_box} out of bounds for {full_w}x{full_h}")

    if not (refine_edges and full_rgb is not None):
        dst = full_matte[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
        if alpha_crop_u8.shape != (crop_box.height, crop_box.width):
            cv2.resize(
                alpha_crop_u8,
                (crop_box.width, crop_box.height),
                interpolation=cv2.INTER_CUBIC,
                dst=dst,
            )
        else:
            dst[:] = alpha_crop_u8

        # Taper only thin interior border slices so crop edges never show seams.
        if seam_feather_px > 0:
            fx = min(seam_feather_px, crop_box.width // 4)
            fy = min(seam_feather_px, crop_box.height // 4)
            if fx > 0:
                ramp_x = np.linspace(0.0, 1.0, fx, endpoint=False, dtype=np.float32)
                if crop_box.x0 > 0:
                    dst[:, :fx] = np.rint(
                        dst[:, :fx].astype(np.float32) * ramp_x[np.newaxis, :]
                    ).astype(np.uint8)
                if crop_box.x1 < full_w:
                    dst[:, -fx:] = np.rint(
                        dst[:, -fx:].astype(np.float32) * ramp_x[::-1][np.newaxis, :]
                    ).astype(np.uint8)
            if fy > 0:
                ramp_y = np.linspace(0.0, 1.0, fy, endpoint=False, dtype=np.float32)
                if crop_box.y0 > 0:
                    dst[:fy, :] = np.rint(
                        dst[:fy, :].astype(np.float32) * ramp_y[:, np.newaxis]
                    ).astype(np.uint8)
                if crop_box.y1 < full_h:
                    dst[-fy:, :] = np.rint(
                        dst[-fy:, :].astype(np.float32) * ramp_y[::-1, np.newaxis]
                    ).astype(np.uint8)
        return full_matte

    alpha_f = alpha_crop_u8.astype(np.float32) / 255.0
    if alpha_f.shape != (crop_box.height, crop_box.width):
        alpha_f = cv2.resize(
            alpha_f,
            (crop_box.width, crop_box.height),
            interpolation=cv2.INTER_CUBIC,
        ).astype(np.float32)
    alpha_f = np.clip(alpha_f, 0.0, 1.0)

    crop_rgb = full_rgb[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1]
    guide_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    upscale_factor = max(
        crop_box.width / float(max(1, alpha_crop_u8.shape[1])),
        crop_box.height / float(max(1, alpha_crop_u8.shape[0])),
    )
    alpha_f = refine_alpha_guided(alpha_f, guide_gray, upscale_factor=upscale_factor)

    # Taper only sides strictly interior to the full frame so crop edges never show seams.
    if seam_feather_px > 0:
        fx = min(seam_feather_px, crop_box.width // 4)
        fy = min(seam_feather_px, crop_box.height // 4)
        if fx > 0:
            ramp_x = np.linspace(0.0, 1.0, fx, endpoint=False, dtype=np.float32)
            if crop_box.x0 > 0:
                alpha_f[:, :fx] *= ramp_x[np.newaxis, :]
            if crop_box.x1 < full_w:
                alpha_f[:, -fx:] *= ramp_x[::-1][np.newaxis, :]
        if fy > 0:
            ramp_y = np.linspace(0.0, 1.0, fy, endpoint=False, dtype=np.float32)
            if crop_box.y0 > 0:
                alpha_f[:fy, :] *= ramp_y[:, np.newaxis]
            if crop_box.y1 < full_h:
                alpha_f[-fy:, :] *= ramp_y[::-1, np.newaxis]

    full_matte[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1] = (
        np.rint(alpha_f * 255.0).clip(0, 255).astype(np.uint8)
    )
    return full_matte
