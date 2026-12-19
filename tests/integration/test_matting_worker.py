"""Real GPU integration test for MattingWorker sequential pipeline on C1_hair.mp4.

Tests D-04 (FP32), D-05 (0.42 MP crop), D-06 (no whole-frame), D-07 (GPU mutual
exclusion), T-R02 (matte.test_oom), cooperative matte.cancel (<= 2 s), and
soft-alpha quality + export fidelity on C1_hair.mp4.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stridit.core.errors import GpuOomError, ModelMissingError
from stridit.core.identity import shm_block_name
from stridit.core.ipc_schemas import MatteRunChunkShmCmd, MediaCropChunkShmCmd
from stridit.core.models import resolve_model_path, verify_model_weights
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, ShmChunkBuffer, ShmSenderChannel, read_shm_frame
from stridit.core.supervisor import GpuWorkerConflictError, WorkerSupervisor
from stridit.pipeline.fidelity import verify_fidelity
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.matting import (
    paste_alpha_to_full_frame,
    plan_matting_chunks,
    prepare_first_mask_crop,
)

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]

CLIPS_DIR = Path(r".stridit_dev\fixtures\clips")
C1_CLIP = CLIPS_DIR / "C1_hair.mp4"
C1_PROMPT_SRC = (1051.0, 543.0)  # catalog.json frame-0 prompt on 1920x1080


def _require_gpu_and_c1() -> None:
    if resolve_model_path("edgetam") is None or not C1_CLIP.is_file():
        pytest.skip("EdgeTAM weights or C1_hair.mp4 not accessible")
    try:
        verify_model_weights("matanyone_e")
    except ModelMissingError:
        pytest.skip("MatAnyone 2 cached model.safetensors not accessible")


def test_sequential_pipeline_c1_hair_vram_seams_cancel_and_oom(
    tmp_path: Path,
    stridit_data_dir: Path,
) -> None:
    _require_gpu_and_c1()

    num_frames = 24
    session_dir = stridit_data_dir / "sessions" / "m4_c1_it"
    session_dir.mkdir(parents=True, exist_ok=True)

    track_done = threading.Event()
    track_err: dict[str, Any] = {}
    matte_done = threading.Event()
    matte_done_payload: dict[str, Any] = {}
    matte_err: dict[str, Any] = {}
    tracked_masks: dict[int, np.ndarray[Any, np.dtype[np.uint8]]] = {}
    mask_lock = threading.Lock()
    active_sup: list[WorkerSupervisor] = []

    def _on_event(role: str, msg: Message) -> None:
        if role == "tracker":
            if msg.name == "track.mask":
                desc = FrameDescriptor.from_dict(msg.payload["mask"])
                raw = read_shm_frame(desc)
                if active_sup:
                    active_sup[0].send_command("tracker", "shm.ack", {"shm": desc.shm})
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((desc.h, desc.w)).copy()
                with mask_lock:
                    tracked_masks[int(msg.payload["frame"])] = arr
            elif msg.name == "track.done":
                track_done.set()
            elif msg.name == "track.error":
                track_err.update(msg.payload)
                track_done.set()
        elif role == "matting":
            if msg.name == "matte.done":
                matte_done_payload.clear()
                matte_done_payload.update(msg.payload)
                matte_done.set()
            elif msg.name == "matte.error":
                matte_err.clear()
                matte_err.update(msg.payload)
                matte_done.set()

    with WorkerSupervisor(on_event=_on_event) as sup:
        active_sup.append(sup)
        sup.start_worker("media", handshake_timeout=10.0)
        sup.start_worker("tracker", handshake_timeout=15.0)

        # D-07: matting cannot start while tracker is alive
        with pytest.raises(GpuWorkerConflictError):
            sup.start_worker("matting")

        info = (
            sup.send_command(
                "media",
                "media.open",
                {"path": str(C1_CLIP), "session_id": "m4c1", "session_dir": str(session_dir)},
            )
            .result(timeout=30.0)
            .payload
        )
        full_w = int(info["display_w"])
        full_h = int(info["display_h"])

        # 1. Track 24 frames on proxy
        sup.send_command("tracker", "track.load", {"session_id": "m4c1"}).result(timeout=60.0)
        seg_dir = session_dir / "track_seg_0"
        sup.send_command(
            "media",
            "media.proxy_segment",
            {"start": 0, "count": num_frames, "dir": str(seg_dir)},
        ).result(timeout=30.0)
        open_seg = (
            sup.send_command(
                "tracker",
                "track.open_segment",
                {"dir": str(seg_dir), "start": 0, "count": num_frames},
            )
            .result(timeout=30.0)
            .payload
        )
        proxy_w = int(open_seg["w"])
        proxy_h = int(open_seg["h"])

        sup.send_command(
            "tracker",
            "track.prompt",
            {
                "frame": 0,
                "points": [
                    {
                        "x": C1_PROMPT_SRC[0] * (proxy_w / float(full_w)),
                        "y": C1_PROMPT_SRC[1] * (proxy_h / float(full_h)),
                        "label": 1,
                    }
                ],
            },
        ).result(timeout=30.0)
        sup.send_command(
            "tracker",
            "track.propagate",
            {"from": 0, "to": num_frames - 1, "direction": "forward"},
        ).result(timeout=10.0)
        assert track_done.wait(timeout=60.0), "Tracker timed out"
        assert not track_err, f"Tracker error: {track_err}"
        assert len(tracked_masks) == num_frames

        # Stop tracker before starting matting (D-07)
        sup.stop_worker("tracker")
        assert sup.active_gpu_role() is None

        # 2. Plan crop & run MattingWorker
        chunks = plan_matting_chunks(
            0,
            num_frames - 1,
            lambda idx: tracked_masks.get(idx),
            proxy_w,
            proxy_h,
            full_w,
            full_h,
        )
        assert len(chunks) == 1
        plan = chunks[0]
        assert not plan.empty and plan.crop_box is not None
        assert plan.matte_w * plan.matte_h <= 420_000

        sup.start_worker("matting", handshake_timeout=15.0)
        load_res = sup.send_command("matting", "matte.load", {}).result(timeout=120.0).payload
        assert load_res["vram_bytes"] > 0

        seed_crop = prepare_first_mask_crop(
            tracked_masks[plan.seed_frame],
            plan.crop_box,
            plan.matte_w,
            plan.matte_h,
            full_w,
            full_h,
        )

        in_bytes = plan.count * plan.matte_w * plan.matte_h * 3
        seed_bytes = plan.matte_w * plan.matte_h
        out_bytes = plan.count * plan.matte_w * plan.matte_h
        with (
            ShmChunkBuffer(
                shm_block_name("m4c1", "mi0", plan.chunk_index), in_bytes, create=True
            ) as in_buf,
            ShmChunkBuffer(
                shm_block_name("m4c1", "ms0", plan.chunk_index), seed_bytes, create=True
            ) as seed_buf,
            ShmChunkBuffer(
                shm_block_name("m4c1", "mo0", plan.chunk_index), out_bytes, create=True
            ) as out_buf,
        ):
            np.ndarray((plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=seed_buf.buf)[:] = (
                seed_crop
            )
            sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=plan.start_frame,
                    count=plan.count,
                    box=(plan.crop_box.x0, plan.crop_box.y0, plan.crop_box.x1, plan.crop_box.y1),
                    out_w=plan.matte_w,
                    out_h=plan.matte_h,
                    shm_name=in_buf.name,
                ).to_dict(),
            ).result(timeout=60.0)

            sup.send_command(
                "matting",
                "matte.run_chunk_shm",
                MatteRunChunkShmCmd(
                    in_shm=in_buf.name,
                    seed_shm=seed_buf.name,
                    out_shm=out_buf.name,
                    w=plan.matte_w,
                    h=plan.matte_h,
                    count=plan.count,
                    warmup=2,
                ).to_dict(),
            ).result(timeout=10.0)
            assert matte_done.wait(timeout=90.0), "Matting timed out"
            assert not matte_err, f"Matting error: {matte_err}"
            assert matte_done_payload["cancelled"] is False

            vram_cap_bytes = int(3.2 * (1024**3))
            assert matte_done_payload["peak_vram_bytes"] <= vram_cap_bytes
            assert matte_done_payload["nvml_used_bytes"] <= vram_cap_bytes

            # Verify soft alpha, semi-transparent hair pixels, and zero interior seams
            semi_counts: list[int] = []
            full_mattes: list[np.ndarray[Any, np.dtype[np.uint8]]] = []
            out_view = np.ndarray(
                (plan.count, plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=out_buf.buf
            )
            for idx in range(num_frames):
                alpha_crop = np.ascontiguousarray(out_view[idx], dtype=np.uint8)
                full_alpha = paste_alpha_to_full_frame(alpha_crop, plan.crop_box, full_w, full_h)
                semi_counts.append(int(np.count_nonzero((full_alpha > 0) & (full_alpha < 255))))
                # Interior crop borders must be 0 so no visible seam exists
                if plan.crop_box.x0 > 0:
                    assert int(np.max(full_alpha[:, plan.crop_box.x0])) == 0
                if plan.crop_box.x1 < full_w:
                    assert int(np.max(full_alpha[:, plan.crop_box.x1 - 1])) == 0
                if plan.crop_box.y0 > 0:
                    assert int(np.max(full_alpha[plan.crop_box.y0, :])) == 0
                if plan.crop_box.y1 < full_h:
                    assert int(np.max(full_alpha[plan.crop_box.y1 - 1, :])) == 0
                full_mattes.append(full_alpha)

        store = MaskStore(session_dir, width=full_w, height=full_h, chunk_size=32)
        store.put_alpha(0, full_mattes[0])
        loaded_0 = store.get_alpha(0)
        assert loaded_0 is not None and np.array_equal(loaded_0, full_mattes[0])
        assert min(semi_counts) > 500, f"Expected soft hair pixels, got {semi_counts}"

        # 3. T-R02: matte.test_oom raises GpuOomError and worker stays alive
        with pytest.raises(GpuOomError):
            sup.send_command("matting", "matte.test_oom", {"mb": 4096}).result(timeout=15.0)
        assert sup.is_running("matting")

        # 4. Cooperative matte.cancel <= 2.0 s (SHM chunk)
        matte_done.clear()
        with (
            ShmChunkBuffer(
                shm_block_name("m4c1", "mi1", plan.chunk_index), in_bytes, create=True
            ) as in_buf,
            ShmChunkBuffer(
                shm_block_name("m4c1", "ms1", plan.chunk_index), seed_bytes, create=True
            ) as seed_buf,
            ShmChunkBuffer(
                shm_block_name("m4c1", "mo1", plan.chunk_index), out_bytes, create=True
            ) as out_buf,
        ):
            np.ndarray((plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=seed_buf.buf)[:] = (
                seed_crop
            )
            sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=plan.start_frame,
                    count=plan.count,
                    box=(plan.crop_box.x0, plan.crop_box.y0, plan.crop_box.x1, plan.crop_box.y1),
                    out_w=plan.matte_w,
                    out_h=plan.matte_h,
                    shm_name=in_buf.name,
                ).to_dict(),
            ).result(timeout=60.0)
            sup.send_command(
                "matting",
                "matte.run_chunk_shm",
                MatteRunChunkShmCmd(
                    in_shm=in_buf.name,
                    seed_shm=seed_buf.name,
                    out_shm=out_buf.name,
                    w=plan.matte_w,
                    h=plan.matte_h,
                    count=plan.count,
                    warmup=2,
                ).to_dict(),
            ).result(timeout=10.0)
            time.sleep(0.35)
            t_c0 = time.perf_counter()
            sup.send_command("matting", "matte.cancel", {}).result(timeout=5.0)
            cancel_s = time.perf_counter() - t_c0
            assert cancel_s <= 2.0, f"Cancel took {cancel_s:.2f}s"
            assert matte_done.wait(timeout=5.0)
            assert bool(matte_done_payload.get("cancelled")) is True

        sup.stop_worker("matting")

        # 5. ExportWorker sequential round-trip
        sup.start_worker("export", handshake_timeout=10.0)
        dest_mov = tmp_path / "c1_24f_matte.mov"
        sup.send_command(
            "export",
            "export.start",
            {
                "preset": "prores422hq_gray",
                "dest": str(dest_mov),
                "w": full_w,
                "h": full_h,
                "fps_num": 30,
                "fps_den": 1,
                "frame_count": num_frames,
                "mode": "matte",
                "session_id": "m4exp",
            },
        ).result(timeout=20.0)

        with ShmSenderChannel("m4exp", "parent") as exp_shm:
            for idx, matte in enumerate(full_mattes):
                desc = exp_shm.send_frame(
                    matte.tobytes(), w=full_w, h=full_h, fmt="gray8", timeout_sec=10.0
                )
                sup.send_command(
                    "export",
                    "export.frame",
                    {"index": idx, "frame": desc.to_dict()},
                ).result(timeout=15.0)
                exp_shm.ack(desc.shm)

        sup.send_command("export", "export.finish", {}).result(timeout=30.0)
        sup.stop_worker("export")
        sup.stop_worker("media")

        fid = verify_fidelity(
            info,
            dest_mov,
            expected_frame_count=num_frames,
        )
        assert fid.passed, f"Export fidelity failed: {fid.mismatches}"
