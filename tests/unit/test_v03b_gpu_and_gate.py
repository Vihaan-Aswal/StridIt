"""Unit tests for v0.3-B: clean-room memory gating and GpuWorker CR-10 mutual exclusion."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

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


def _run_tracker_snippet(code: str) -> dict[str, Any]:
    """Run a torch/tracker snippet in a subprocess and parse its JSON stdout.

    ``vmt.workers.tracker`` imports torch at module level; importing it in this
    process would pollute ``sys.modules`` and break
    ``test_hardware_module_does_not_import_torch`` (tests/unit/test_hardware.py).
    The snippet prints one JSON object on its last stdout line.
    """
    src_dir = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    result: dict[str, Any] = json.loads(lines[-1])
    return result


_LUMA_SNIPPET = """
import json
import torch
from vmt.pipeline.memory_gate import MemoryGateState, should_admit_to_memory
from vmt.workers.tracker import _true_luma_mean


def normalized_constant(pixel_255):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return ((pixel_255 / 255.0) - mean) / std * torch.ones(3, 4, 5)


black = normalized_constant(0.0)
luma = _true_luma_mean(black)
admit, reason = should_admit_to_memory(
    frame_luma_mean=luma, area_px=500, max_logit=1.0, state=MemoryGateState()
)
print(json.dumps({
    "black_luma": luma,
    "old_proxy_std_x100": float(black.std().item()) * 100.0,
    "gray_luma": _true_luma_mean(normalized_constant(128.0)),
    "admit": admit,
    "reason": reason,
}))
"""


def test_true_luma_of_normalized_pure_black_is_zero_and_gate_rejects_black_frame() -> None:
    out = _run_tracker_snippet(_LUMA_SNIPPET)
    # Regression guard: the old std*100 proxy reads ~13.3 for black (> 4.0 threshold).
    assert float(out["old_proxy_std_x100"]) > 4.0
    assert abs(float(out["black_luma"])) < 0.01
    assert out["admit"] is False and out["reason"] == "black_frame"
    # Scale sanity: constant mid-gray un-normalizes back to ~128 on the 0..255 scale.
    assert abs(float(out["gray_luma"]) - 128.0) < 0.1


_EVICT_SNIPPET = """
import json
from vmt.workers.tracker import _evict_rejected_noncond_frame


state = {
    "output_dict": {
        "cond_frame_outputs": {0: "cond"},
        "non_cond_frame_outputs": {0: "x", 7: "bad", 8: "keep"},
    },
    "output_dict_per_obj": {
        0: {
            "cond_frame_outputs": {0: "cond"},
            "non_cond_frame_outputs": {7: "bad", 8: "keep"},
        }
    },
    "consolidated_frame_inds": {
        "cond_frame_outputs": {0},
        "non_cond_frame_outputs": {7, 8},
    },
    "frames_already_tracked": {7: {"reverse": False}},
}
_evict_rejected_noncond_frame(state, 7)
after7 = {
    "out_noncond_has7": 7 in state["output_dict"]["non_cond_frame_outputs"],
    "perobj_noncond_has7": 7 in state["output_dict_per_obj"][0]["non_cond_frame_outputs"],
    "consol_noncond_has7": 7 in state["consolidated_frame_inds"]["non_cond_frame_outputs"],
    "out_cond0": state["output_dict"]["cond_frame_outputs"].get(0),
    "perobj_cond0": state["output_dict_per_obj"][0]["cond_frame_outputs"].get(0),
    "out_noncond_has8": 8 in state["output_dict"]["non_cond_frame_outputs"],
    "consol_noncond_has8": 8 in state["consolidated_frame_inds"]["non_cond_frame_outputs"],
    "tracked_has7": 7 in state["frames_already_tracked"],
}
_evict_rejected_noncond_frame(state, 0)  # conditioning frame: never evicted
after7["out_cond0_after_cond_evict"] = state["output_dict"]["cond_frame_outputs"].get(0)
after7["out_noncond_has0_after_cond_evict"] = 0 in state["output_dict"]["non_cond_frame_outputs"]
print(json.dumps(after7))
"""


def test_evict_rejected_noncond_frame_removes_both_stores_but_keeps_cond() -> None:
    out = _run_tracker_snippet(_EVICT_SNIPPET)
    assert out["out_noncond_has7"] is False
    assert out["perobj_noncond_has7"] is False
    assert out["consol_noncond_has7"] is False
    # Conditioning entries and neighbouring frames survive untouched.
    assert out["out_cond0"] == "cond"
    assert out["perobj_cond0"] == "cond"
    assert out["out_noncond_has8"] is True
    assert out["consol_noncond_has8"] is True
    # Indexing state (not memory) is kept so later interaction logic is unaffected.
    assert out["tracked_has7"] is True
    # A conditioning frame is never evicted.
    assert out["out_cond0_after_cond_evict"] == "cond"
    assert out["out_noncond_has0_after_cond_evict"] is True
