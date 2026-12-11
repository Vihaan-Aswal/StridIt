"""Unit tests for v0.3-B: clean-room memory gating and GpuWorker CR-10 mutual exclusion."""

from __future__ import annotations

from vmt.core.supervisor import GPU_ROLES
from vmt.pipeline.memory_gate import MemoryGateState, should_admit_to_memory


def test_memory_gate_rejects_black_frame_and_collapse_and_recovers() -> None:
    st = MemoryGateState()
    admit, reason = should_admit_to_memory(
        frame_luma_mean=42.0, area_px=10_000, max_logit=3.5, state=st
    )
    assert admit is True and reason == "ok"
    assert st.ema_area == 10_000.0

    # Black-frame dropout (e.g., C10 f71)
    admit_b, reason_b = should_admit_to_memory(
        frame_luma_mean=0.2, area_px=500, max_logit=1.0, state=st
    )
    assert admit_b is False and reason_b == "black_frame"
    assert st.ema_area == 10_000.0  # EMA unchanged

    # Sudden >90% area collapse
    admit_c, reason_c = should_admit_to_memory(
        frame_luma_mean=45.0, area_px=200, max_logit=2.0, state=st
    )
    assert admit_c is False and reason_c == "area_collapse"

    # Recovery on next valid frame
    admit_r, reason_r = should_admit_to_memory(
        frame_luma_mean=44.0, area_px=9_800, max_logit=4.0, state=st
    )
    assert admit_r is True and reason_r == "ok"
    assert st.admitted_count == 2
    assert st.rejected_count == 2


def test_gpu_role_registered_in_supervisor_gpu_roles() -> None:
    assert "gpu" in GPU_ROLES
