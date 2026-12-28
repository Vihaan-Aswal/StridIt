"""Integration tests for ExportWorker via WorkerSupervisor (M2-11, M2-13, T-D02, T-D05)."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import DiskFullError
from stridit.core.protocol import Message
from stridit.core.shm import ShmSenderChannel
from stridit.core.supervisor import WorkerSupervisor
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.fidelity import probe_export_fidelity


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")


def test_export_worker_prores_and_png_sequence_via_supervisor(tmp_path: Path) -> None:
    _require_ffmpeg()
    w, h, n_frames = 320, 180, 6
    frame_bytes = np.full((h, w), 180, dtype=np.uint8).tobytes()
    progress_events: list[dict[str, object]] = []

    def _on_event(_role: str, msg: Message) -> None:
        if msg.name == "progress":
            progress_events.append(dict(msg.payload))

    with WorkerSupervisor(on_event=_on_event) as sup, ShmSenderChannel("exp1", "export") as chan:
        hs = sup.start_worker("export")
        assert hs["role"] == "export"

        # 1. ProRes 422 HQ gray
        dest_mov = tmp_path / "out.mov"
        start_res = sup.send_command(
            "export",
            "export.start",
            {
                "mode": "matte",
                "preset": "prores422hq_gray",
                "dest": str(dest_mov),
                "w": w,
                "h": h,
                "fps_num": 24,
                "fps_den": 1,
                "frame_count": n_frames,
            },
        ).result(timeout=10.0)
        assert Path(start_res.payload["partial_path"]).name == "out.partial.mov"

        for i in range(n_frames):
            desc = chan.send_frame(frame_bytes, w=w, h=h, fmt="gray8")
            ack = sup.send_command(
                "export", "export.frame", {"index": i, "frame": desc.to_dict()}
            ).result(timeout=10.0)
            assert chan.ack(ack.payload["ack"]) is True

        fin = sup.send_command("export", "export.finish", {}).result(timeout=15.0)
        assert fin.payload["frames"] == n_frames
        assert dest_mov.is_file()
        assert not Path(start_res.payload["partial_path"]).exists()
        assert len(progress_events) >= 2
        assert progress_events[0]["done"] == 1
        assert progress_events[-1]["done"] == n_frames

        ft = probe_export_fidelity(dest_mov)
        assert (ft.frame_count, ft.display_w, ft.display_h) == (n_frames, w, h)

        # 2. PNG sequence
        dest_png = tmp_path / "out_pngs"
        sup.send_command(
            "export",
            "export.start",
            {
                "mode": "matte",
                "preset": "png_sequence",
                "dest": str(dest_png),
                "w": w,
                "h": h,
                "fps_num": 24,
                "fps_den": 1,
                "frame_count": 3,
            },
        ).result(timeout=10.0)
        for i in range(3):
            desc = chan.send_frame(frame_bytes, w=w, h=h, fmt="gray8")
            ack = sup.send_command(
                "export", "export.frame", {"index": i, "frame": desc.to_dict()}
            ).result(timeout=10.0)
            chan.ack(ack.payload["ack"])
        sup.send_command("export", "export.finish", {}).result(timeout=15.0)
        assert len(list(dest_png.glob("*.png"))) == 3


def test_export_worker_abort_and_disk_full_preflight(tmp_path: Path) -> None:
    _require_ffmpeg()
    w, h = 320, 180
    frame_bytes = np.full((h, w), 120, dtype=np.uint8).tobytes()

    with WorkerSupervisor() as sup, ShmSenderChannel("exp2", "export") as chan:
        sup.start_worker("export")

        # DiskFullError preflight (T-D05)
        with pytest.raises(DiskFullError):
            sup.send_command(
                "export",
                "export.start",
                {
                    "mode": "matte",
                    "preset": "prores422hq_gray",
                    "dest": str(tmp_path / "blocked.mov"),
                    "w": w,
                    "h": h,
                    "fps_num": 24,
                    "fps_den": 1,
                    "frame_count": 10,
                    "reserve_bytes": 10**15,
                },
            ).result(timeout=10.0)

        # Abort removes .partial within <= 2 s (M2-11)
        dest_abort = tmp_path / "aborted.mov"
        start_res = sup.send_command(
            "export",
            "export.start",
            {
                "mode": "matte",
                "preset": "prores422hq_gray",
                "dest": str(dest_abort),
                "w": w,
                "h": h,
                "fps_num": 24,
                "fps_den": 1,
                "frame_count": 10,
            },
        ).result(timeout=10.0)
        partial = Path(start_res.payload["partial_path"])
        for i in range(2):
            desc = chan.send_frame(frame_bytes, w=w, h=h, fmt="gray8")
            sup.send_command(
                "export", "export.frame", {"index": i, "frame": desc.to_dict()}
            ).result(timeout=10.0)
            chan.ack(desc.shm)

        t0 = time.perf_counter()
        sup.send_command("export", "export.abort", {}).result(timeout=5.0)
        assert (time.perf_counter() - t0) <= 2.0
        assert not partial.exists()
        assert not dest_abort.exists()


def test_td02_kill_during_real_export_and_relaunch_cleanup(
    tmp_path: Path,
    stridit_data_dir: Path,
    kill_process: Callable[[int], None],
) -> None:
    """T-D02 (M2-13): Killing export worker mid-export leaves .partial swept on relaunch."""
    _require_ffmpeg()
    w, h = 320, 180
    frame_bytes = np.full((h, w), 90, dtype=np.uint8).tobytes()
    dest = tmp_path / "killed_export.mov"

    ws = WorkspaceManager(data_root=stridit_data_dir)
    session = ws.create_session(media_identity={"name": "test.mp4"})

    with WorkerSupervisor() as sup, ShmSenderChannel("td02", "export") as chan:
        sup.start_worker("export")
        start_res = sup.send_command(
            "export",
            "export.start",
            {
                "mode": "matte",
                "preset": "prores422hq_gray",
                "dest": str(dest),
                "w": w,
                "h": h,
                "fps_num": 24,
                "fps_den": 1,
                "frame_count": 20,
            },
        ).result(timeout=10.0)
        partial = Path(start_res.payload["partial_path"])
        session.register_partial(partial)

        for i in range(3):
            desc = chan.send_frame(frame_bytes, w=w, h=h, fmt="gray8")
            sup.send_command(
                "export", "export.frame", {"index": i, "frame": desc.to_dict()}
            ).result(timeout=10.0)
            chan.ack(desc.shm)

        pid = sup.get_pid("export")
        assert pid is not None
        kill_process(pid)
        time.sleep(0.3)

    # Simulate app relaunch after crash: lock is released, sweep_orphans deletes partial & session
    session.release_lock()
    report = WorkspaceManager(data_root=stridit_data_dir).sweep_orphans()
    assert not partial.exists()
    assert not dest.exists()
    assert list(ws.sessions_dir.iterdir()) == []
    assert any(p == session.session_dir for p in report.removed_sessions)
