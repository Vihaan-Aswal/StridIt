"""Clean-room training-free occlusion & black-frame dropout memory gating for EdgeTAM (v0.3-B).

Prevents black-frame dropouts (e.g., C10 f71) and sudden confidence/area collapses from
polluting EdgeTAM's non-conditioning memory bank during video propagation.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_BLACK_FRAME_LUMA = 4.0
DEFAULT_COLLAPSE_RATIO = 0.10


@dataclass
class MemoryGateState:
    """Running EMA subject statistics for clean-room memory admission gating."""

    ema_area: float = 0.0
    admitted_count: int = 0
    rejected_count: int = 0


def should_admit_to_memory(
    *,
    frame_luma_mean: float | None,
    area_px: int,
    max_logit: float,
    state: MemoryGateState,
    black_luma_threshold: float = DEFAULT_BLACK_FRAME_LUMA,
    collapse_ratio: float = DEFAULT_COLLAPSE_RATIO,
) -> tuple[bool, str]:
    """Return ``(admit, reason)`` for whether the current frame should stay in tracker memory."""
    if frame_luma_mean is not None and frame_luma_mean < black_luma_threshold:
        state.rejected_count += 1
        return False, "black_frame"

    if area_px <= 0 or max_logit < 0.0:
        state.rejected_count += 1
        return False, "empty_or_low_logit"

    if state.ema_area > 0.0 and float(area_px) < state.ema_area * collapse_ratio:
        state.rejected_count += 1
        return False, "area_collapse"

    if state.ema_area <= 0.0:
        state.ema_area = float(area_px)
    else:
        state.ema_area = 0.8 * state.ema_area + 0.2 * float(area_px)
    state.admitted_count += 1
    return True, "ok"


class PerObjectMemoryGate:
    """Per-``obj_id`` memory-gate states (v0.4 Stage 3B).

    Each subject keeps its own EMA area baseline, so one subject occluding or
    exiting never rejects another subject's frames. A single-subject run uses
    only ``obj_id=1`` and behaves identically to :func:`should_admit_to_memory`.
    """

    def __init__(self) -> None:
        self._states: dict[int, MemoryGateState] = {}

    def state_for(self, obj_id: int) -> MemoryGateState:
        if not isinstance(obj_id, int) or isinstance(obj_id, bool) or obj_id < 1:
            raise ValueError(f"obj_id must be >= 1, got {obj_id!r}")
        state = self._states.get(obj_id)
        if state is None:
            state = MemoryGateState()
            self._states[obj_id] = state
        return state

    def should_admit(
        self,
        obj_id: int,
        *,
        frame_luma_mean: float | None,
        area_px: int,
        max_logit: float,
        black_luma_threshold: float = DEFAULT_BLACK_FRAME_LUMA,
        collapse_ratio: float = DEFAULT_COLLAPSE_RATIO,
    ) -> tuple[bool, str]:
        return should_admit_to_memory(
            frame_luma_mean=frame_luma_mean,
            area_px=area_px,
            max_logit=max_logit,
            state=self.state_for(obj_id),
            black_luma_threshold=black_luma_threshold,
            collapse_ratio=collapse_ratio,
        )

    def obj_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._states))
