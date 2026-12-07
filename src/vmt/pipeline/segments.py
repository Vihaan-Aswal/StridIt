"""Segment planner for <= 300-frame tracker segments with 1-frame mask hand-off.

Satisfies M3-03, P-10, D-20, and docs/04 §8.
"""

from __future__ import annotations

from dataclasses import dataclass

from vmt.core.errors import BadInputError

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
        b_handoff: int | None = anchor_frame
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
