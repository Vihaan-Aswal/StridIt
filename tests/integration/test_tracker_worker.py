"""Real GPU integration tests for EdgeTAM TrackerWorker via WorkerSupervisor.

Satisfies M3-01..M3-06, D-04, D-07, P-10, T-P01, T-P02, T-R01, T-R02, T-U02.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stridit.core.errors import ErrorCode, GpuOomError
from stridit.core.models import resolve_model_path
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, ShmSenderChannel, read_shm_frame
from stridit.core.supervisor import GpuWorkerConflictError, WorkerSupervisor
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.segments import plan_segments

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]

logger = logging.getLogger(__name__)

CLIPS_DIR = Path(r".stridit_dev\fixtures\clips")
C9_CLIP = CLIPS_DIR / "C9_person_1080p.mp4"
C8_CLIP = CLIPS_DIR / "C8_overlap.mp4"

# Stored frame-0 prompts from catalog.json (1920x1080 source coordinates)
C9_PROMPT_SRC = (930.0, 466.0)
C8_PROMPT_SRC = (919.0, 496.0)


def _require_gpu_and_clips() -> None:
    if resolve_model_path("edgetam") is None or not C9_CLIP.exists() or not C8_CLIP.exists():
        pytest.skip("EdgeTAM weights or C9/C8 clips not accessible")


def _mask_iou(
    a: np.ndarray[Any, np.dtype[np.uint8]], b: np.ndarray[Any, np.dtype[np.uint8]]
) -> float:
    ma = a > 127
    mb = b > 127
    inter = int(np.count_nonzero(ma & mb))
    union = int(np.count_nonzero(ma | mb))
    return (inter / union) if union > 0 else 1.0


def test_tracker_worker_c9_multisegment_c8_cancel_and_vram_guard(
    tmp_path: Path,
    stridit_data_dir: Path,
) -> None:
    _require_gpu_and_clips()

    done_event = threading.Event()
    done_payload: dict[str, Any] = {}
    error_payload: dict[str, Any] = {}
    received_masks: dict[int, np.ndarray[Any, np.dtype[np.uint8]]] = {}
    received_areas: dict[int, int] = {}
    mask_count_lock = threading.Lock()
    active_sup: list[WorkerSupervisor] = []

    def _on_event(role: str, msg: Message) -> None:
        if role != "tracker":
            return
        if msg.name == "track.mask":
            desc = FrameDescriptor.from_dict(msg.payload["mask"])
            raw = read_shm_frame(desc)
            if active_sup:
                active_sup[0].send_command("tracker", "shm.ack", {"shm": desc.shm})
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((desc.h, desc.w)).copy()
            fidx = int(msg.payload["frame"])
            with mask_count_lock:
                received_masks[fidx] = arr
                received_areas[fidx] = int(msg.payload["area_px"])
        elif msg.name == "track.done":
            done_payload.clear()
            done_payload.update(msg.payload)
            done_event.set()
        elif msg.name == "track.error":
            error_payload.clear()
            error_payload.update(msg.payload)
            done_event.set()

    with WorkerSupervisor(on_event=_on_event) as sup:
        active_sup.append(sup)
        sup.start_worker("media", handshake_timeout=10.0)
        sup.start_worker("tracker", handshake_timeout=15.0)

        # D-07 GPU mutual exclusion: matting cannot start while tracker is running
        with pytest.raises(GpuWorkerConflictError):
            sup.start_worker("matting")

        # Load EdgeTAM FP32 under 3.2 GB VRAM guard
        load_res = sup.send_command("tracker", "track.load", {"session_id": "m3test"}).result(
            timeout=60.0
        )
        assert load_res.payload["vram_bytes"] > 0

        # --- 1. C9 multi-segment (0..58 split into two 30-frame segments with hand-off at 29) ---
        session_dir = stridit_data_dir / "sessions" / "m3_c9"
        session_dir.mkdir(parents=True, exist_ok=True)
        c9_info = (
            sup.send_command(
                "media",
                "media.open",
                {"path": str(C9_CLIP), "session_id": "m3c9", "session_dir": str(session_dir)},
            )
            .result(timeout=30.0)
            .payload
        )

        scale_x = 1280.0 / float(c9_info["display_w"])
        scale_y = 720.0 / float(c9_info["display_h"])
        px, py = C9_PROMPT_SRC[0] * scale_x, C9_PROMPT_SRC[1] * scale_y

        segments = plan_segments(0, 58, anchor_frame=0, max_segment_frames=30)
        assert len(segments) == 2

        store = MaskStore(session_dir, width=1280, height=720, chunk_size=32, cache_key="c9_k1")
        c9_peak_vram = 0
        c9_nvml = 0
        c9_med_ms = 0.0
        c9_p95_ms = 0.0
        c9_prompt_ms = 0.0

        with ShmSenderChannel("m3ho", "parent") as ho_chan:
            for seg in segments:
                seg_dir = session_dir / f"track_seg_{seg.segment_index}"
                sup.send_command(
                    "media",
                    "media.proxy_segment",
                    {"start": seg.start_frame, "count": seg.count, "dir": str(seg_dir)},
                ).result(timeout=30.0)

                sup.send_command(
                    "tracker",
                    "track.open_segment",
                    {"dir": str(seg_dir), "start": seg.start_frame, "count": seg.count},
                ).result(timeout=30.0)

                if seg.handoff_from_frame is None:
                    p_res = sup.send_command(
                        "tracker",
                        "track.prompt",
                        {
                            "frame": seg.start_frame,
                            "points": [{"x": px, "y": py, "label": 1}],
                        },
                    ).result(timeout=15.0)
                    c9_prompt_ms = float(p_res.payload["latency_ms"])
                else:
                    ho_mask = store.get_mask(seg.handoff_from_frame)
                    assert ho_mask is not None
                    in_desc = ho_chan.send_frame(ho_mask.tobytes(), w=1280, h=720, fmt="gray8")
                    p_res = sup.send_command(
                        "tracker",
                        "track.prompt",
                        {"frame": seg.handoff_from_frame, "mask": in_desc.to_dict()},
                    ).result(timeout=15.0)
                    ho_chan.ack(in_desc.shm)

                p_desc = FrameDescriptor.from_dict(p_res.payload["mask"])
                _ = read_shm_frame(p_desc)
                sup.send_command("tracker", "shm.ack", {"shm": p_desc.shm}).result(timeout=5.0)
                assert p_res.payload["area_px"] > 0

                done_event.clear()
                received_masks.clear()
                received_areas.clear()
                sup.send_command(
                    "tracker",
                    "track.propagate",
                    {"from": seg.start_frame, "to": seg.end_frame, "direction": "forward"},
                ).result(timeout=5.0)
                assert done_event.wait(timeout=25.0), (
                    f"C9 propagation timed out (seg={seg.segment_index}, "
                    f"received={len(received_masks)}, done={done_payload}, err={error_payload})"
                )
                assert not error_payload, f"C9 track error: {error_payload}"
                assert done_payload["cancelled"] is False

                for fidx, mask_arr in received_masks.items():
                    store.put_mask(fidx, mask_arr, key_flag="ai")
                    assert received_areas[fidx] > 0

                c9_peak_vram = max(c9_peak_vram, int(done_payload["peak_vram_bytes"]))
                c9_nvml = max(c9_nvml, int(done_payload["nvml_used_bytes"]))
                if seg.segment_index == 0:
                    c9_med_ms = float(done_payload["med_ms"])
                    c9_p95_ms = float(done_payload["p95_ms"])

                sup.send_command("tracker", "track.close_segment", {}).result(timeout=10.0)

        m29 = store.get_mask(29)
        m30 = store.get_mask(30)
        assert m29 is not None and m30 is not None
        boundary_iou = _mask_iou(m29, m30)
        assert boundary_iou >= 0.70, f"Low segment boundary IoU: {boundary_iou:.3f}"
        assert c9_peak_vram <= 1024**3, f"Tracker PyTorch VRAM > 1 GB: {c9_peak_vram}"
        assert c9_nvml <= int(3.2 * 1024**3), f"NVML VRAM > 3.2 GB: {c9_nvml}"
        logger.info(
            "E-M27 C9: prompt=%.1fms med=%.1fms/f (%.2f fps) p95=%.1fms/f "
            "peak_alloc=%.1fMB nvml=%.1fMB boundary_iou=%.3f mask_disk=%.1fKB",
            c9_prompt_ms,
            c9_med_ms,
            1000.0 / c9_med_ms if c9_med_ms > 0 else 0.0,
            c9_p95_ms,
            c9_peak_vram / 1024**2,
            c9_nvml / 1024**2,
            boundary_iou,
            store.disk_usage_bytes() / 1024.0,
        )

        # --- 2. C8 overlap (30 frames) + cooperative cancel ---
        c8_dir = stridit_data_dir / "sessions" / "m3_c8"
        c8_seg = c8_dir / "track_seg_0"
        c8_info = (
            sup.send_command(
                "media",
                "media.open",
                {"path": str(C8_CLIP), "session_id": "m3c8", "session_dir": str(c8_dir)},
            )
            .result(timeout=30.0)
            .payload
        )
        sup.send_command(
            "media",
            "media.proxy_segment",
            {"start": 0, "count": 30, "dir": str(c8_seg)},
        ).result(timeout=30.0)
        sup.send_command(
            "tracker", "track.open_segment", {"dir": str(c8_seg), "start": 0, "count": 30}
        ).result(timeout=30.0)

        c8_px = C8_PROMPT_SRC[0] * (1280.0 / float(c8_info["display_w"]))
        c8_py = C8_PROMPT_SRC[1] * (720.0 / float(c8_info["display_h"]))
        p_c8 = sup.send_command(
            "tracker",
            "track.prompt",
            {"frame": 0, "points": [{"x": c8_px, "y": c8_py, "label": 1}]},
        ).result(timeout=15.0)
        p_c8_desc = FrameDescriptor.from_dict(p_c8.payload["mask"])
        _ = read_shm_frame(p_c8_desc)
        sup.send_command("tracker", "shm.ack", {"shm": p_c8_desc.shm}).result(timeout=5.0)
        assert p_c8.payload["area_px"] > 0

        done_event.clear()
        received_masks.clear()
        received_areas.clear()
        sup.send_command(
            "tracker", "track.propagate", {"from": 0, "to": 29, "direction": "forward"}
        ).result(timeout=5.0)
        assert done_event.wait(timeout=60.0)
        assert len(received_masks) == 30
        assert all(a > 0 for a in received_areas.values())
        c8_med_ms = float(done_payload["med_ms"])
        c8_p95_ms = float(done_payload["p95_ms"])
        c8_peak = int(done_payload["peak_vram_bytes"])
        c8_nvml = int(done_payload["nvml_used_bytes"])
        assert c8_peak <= 1024**3
        logger.info(
            "E-M27 C8: prompt=%.1fms med=%.1fms/f (%.2f fps) p95=%.1fms/f "
            "peak_alloc=%.1fMB nvml=%.1fMB",
            float(p_c8.payload["latency_ms"]),
            c8_med_ms,
            1000.0 / c8_med_ms if c8_med_ms > 0 else 0.0,
            c8_p95_ms,
            c8_peak / 1024**2,
            c8_nvml / 1024**2,
        )

        # Cooperative cancel (T-U02 <= 1 s)
        done_event.clear()
        received_masks.clear()
        sup.send_command(
            "tracker", "track.propagate", {"from": 0, "to": 29, "direction": "forward"}
        ).result(timeout=5.0)
        deadline = time.perf_counter() + 10.0
        while len(received_masks) < 3 and time.perf_counter() < deadline:
            time.sleep(0.02)
        t_cancel0 = time.perf_counter()
        sup.send_command("tracker", "track.cancel", {}).result(timeout=5.0)
        cancel_s = time.perf_counter() - t_cancel0
        assert cancel_s <= 1.0, f"Cancel took {cancel_s:.2f}s (> 1.0s)"
        assert done_event.wait(timeout=2.0)
        assert done_payload["cancelled"] is True

        # --- 3. T-R02 VRAM guard OOM hook (<= 1 s, worker stays alive) ---
        t_oom0 = time.perf_counter()
        with pytest.raises(GpuOomError) as oom_exc:
            sup.send_command("tracker", "track.test_oom", {"mb": 4096}).result(timeout=5.0)
        assert oom_exc.value.code is ErrorCode.E_OOM_GPU
        assert (time.perf_counter() - t_oom0) <= 1.0
        hb = sup.send_command("tracker", "sys.heartbeat", {}).result(timeout=3.0)
        assert hb.payload["ok"] is True

        sup.send_command("tracker", "track.unload", {}).result(timeout=10.0)
        sup.send_command("media", "media.close", {}).result(timeout=5.0)
