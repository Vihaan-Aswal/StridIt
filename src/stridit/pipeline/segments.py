"""Segment planner for <= 300-frame tracker segments with 1-frame mask hand-off.

Satisfies M3-03, P-10, D-20, and docs/04 §8.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from stridit.core.errors import BadInputError

DEFAULT_MAX_SEGMENT_FRAMES = 300


@dataclass(frozen=True)
class SegmentPlan:
    """One tracker segment with optional 1-frame overlap hand-off from the prior segment."""

    segment_index: int
    start_frame: int
    end_frame: int  # inclusive
    direction: str  # "forward" | "backward"
    handoff_from_frame: int | None = None

    @property
    def count(self) -> int:
        return self.end_frame - self.start_frame + 1


def plan_segments(
    start_frame: int,
    end_frame: int,
    *,
    anchor_frame: int,
    max_segment_frames: int = DEFAULT_MAX_SEGMENT_FRAMES,
) -> list[SegmentPlan]:
    """Split ``[start_frame, end_frame]`` around ``anchor_frame`` into <= N-frame segments.

    Each continuation segment overlaps the previous segment's boundary frame by 1
    frame so the last mask of segment ``k`` seeds frame 0 (or last frame) of
    segment ``k + 1`` via ``add_new_mask``.
    """
    if start_frame < 0 or end_frame < start_frame:
        raise BadInputError(f"Invalid frame range [{start_frame}, {end_frame}]")
    if anchor_frame < start_frame or anchor_frame > end_frame:
        raise BadInputError(f"anchor_frame {anchor_frame} outside [{start_frame}, {end_frame}]")
    if max_segment_frames < 2:
        raise BadInputError(f"max_segment_frames must be >= 2, got {max_segment_frames}")

    plans: list[SegmentPlan] = []
    seg_idx = 0

    # 1. Forward segments from anchor_frame -> end_frame
    # Skip emitting a redundant 1-frame forward segment when we only need to track backward.
    if anchor_frame < end_frame or anchor_frame == start_frame:
        cur_start = anchor_frame
        handoff: int | None = None
        while True:
            cur_end = min(end_frame, cur_start + max_segment_frames - 1)
            plans.append(
                SegmentPlan(
                    segment_index=seg_idx,
                    start_frame=cur_start,
                    end_frame=cur_end,
                    direction="forward",
                    handoff_from_frame=handoff,
                )
            )
            seg_idx += 1
            if cur_end >= end_frame:
                break
            handoff = cur_end
            cur_start = cur_end  # 1-frame overlap

    # 2. Backward segments from anchor_frame -> start_frame (if anchor > start)
    if anchor_frame > start_frame:
        cur_end = anchor_frame
        b_handoff: int | None = anchor_frame if plans else None
        while True:
            cur_start = max(start_frame, cur_end - max_segment_frames + 1)
            plans.append(
                SegmentPlan(
                    segment_index=seg_idx,
                    start_frame=cur_start,
                    end_frame=cur_end,
                    direction="backward",
                    handoff_from_frame=b_handoff,
                )
            )
            seg_idx += 1
            if cur_start <= start_frame:
                break
            b_handoff = cur_start
            cur_end = cur_start  # 1-frame overlap

    return plans


def collect_handoff_seeds(
    seed_frame: int,
    obj_ids: Iterable[int],
    has_seed: Callable[[int, int], bool],
) -> dict[int, int]:
    """Return ``{obj_id: seed_frame}`` for every tracked obj seeded at ``seed_frame``.

    Multi-subject handoff rule (Stage 3B): across a <=300-frame segment
    boundary, *all* subjects with a mask/prompt on the 1-frame overlap seed
    the next segment — one subject missing at the overlap never drops the
    others (and never aborts the segment while at least one seed exists).
    """
    seeds: dict[int, int] = {}
    for obj_id in obj_ids:
        if not isinstance(obj_id, int) or isinstance(obj_id, bool) or obj_id < 1:
            continue
        if obj_id not in seeds and has_seed(obj_id, seed_frame):
            seeds[obj_id] = seed_frame
    return seeds


def compute_correction_span(
    anchor_frame: int,
    range_start: int,
    range_end: int,
    *,
    locked_frames: Iterable[int] = (),
    scene_cuts: Iterable[int] = (),
    direction: str = "both",
) -> tuple[int, int]:
    """Compute span ``[span_start, span_end]`` around ``anchor_frame`` (M4-02, T-Q06).

    Stops strictly before any upstream/downstream ``locked`` keyframe (excluding
    ``anchor_frame`` itself) and any detected hard scene cut (``P-14``).
    """
    if range_start < 0 or range_end < range_start:
        raise BadInputError(f"Invalid range [{range_start}, {range_end}]")
    if anchor_frame < range_start or anchor_frame > range_end:
        raise BadInputError(f"anchor_frame {anchor_frame} outside [{range_start}, {range_end}]")
    if direction not in ("forward", "backward", "both"):
        raise BadInputError(f"Invalid direction {direction!r}")

    span_start = anchor_frame if direction == "forward" else range_start
    span_end = anchor_frame if direction == "backward" else range_end

    other_locked = [f for f in locked_frames if f != anchor_frame]
    cuts = list(scene_cuts)

    if direction in ("backward", "both"):
        for lf in other_locked:
            if span_start <= lf < anchor_frame:
                span_start = max(span_start, lf + 1)
        for cut in cuts:
            if span_start < cut <= anchor_frame:
                span_start = max(span_start, cut)

    if direction in ("forward", "both"):
        for lf in other_locked:
            if anchor_frame < lf <= span_end:
                span_end = min(span_end, lf - 1)
        for cut in cuts:
            if anchor_frame < cut <= span_end:
                span_end = min(span_end, cut - 1)

    return span_start, span_end


@dataclass(frozen=True)
class GapFillPlan:
    """One contiguous empty gap span inside an active range and its adjacent seed frame."""

    gap_start: int
    gap_end: int  # inclusive
    seed_frame: int
    direction: str  # "forward" | "backward"

    @property
    def count(self) -> int:
        return self.gap_end - self.gap_start + 1


def find_mask_gaps(
    range_start: int,
    range_end: int,
    masked_frames: Iterable[int],
    *,
    total_frames: int,
) -> list[GapFillPlan]:
    """Find contiguous empty frame gaps in ``[range_start, range_end]`` with an adjacent seed."""
    if total_frames <= 0:
        return []
    lo = max(0, range_start)
    hi = min(total_frames - 1, range_end)
    if hi < lo:
        return []
    masked_set = set(masked_frames)
    sorted_in_range = sorted(f for f in masked_set if lo <= f <= hi)

    plans: list[GapFillPlan] = []
    cursor = lo
    for fidx in sorted_in_range:
        if cursor < fidx:
            g_start = cursor
            g_end = fidx - 1
            if g_start - 1 >= 0 and (g_start - 1) in masked_set:
                plans.append(
                    GapFillPlan(
                        gap_start=g_start,
                        gap_end=g_end,
                        seed_frame=g_start - 1,
                        direction="forward",
                    )
                )
            elif g_end + 1 < total_frames and (g_end + 1) in masked_set:
                plans.append(
                    GapFillPlan(
                        gap_start=g_start,
                        gap_end=g_end,
                        seed_frame=g_end + 1,
                        direction="backward",
                    )
                )
        cursor = fidx + 1

    if cursor <= hi:
        g_start = cursor
        g_end = hi
        if g_start - 1 >= 0 and (g_start - 1) in masked_set:
            plans.append(
                GapFillPlan(
                    gap_start=g_start,
                    gap_end=g_end,
                    seed_frame=g_start - 1,
                    direction="forward",
                )
            )
        elif g_end + 1 < total_frames and (g_end + 1) in masked_set:
            plans.append(
                GapFillPlan(
                    gap_start=g_start,
                    gap_end=g_end,
                    seed_frame=g_end + 1,
                    direction="backward",
                )
            )
    return plans
