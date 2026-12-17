"""Integration test for T-D08 / P-12: Final export kill at ~50%, orphan sweep, clean re-export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stridit.core.shm import ShmSenderChannel
from stridit.core.supervisor import WorkerSupervisor
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.decoder import FrameDecoder
from stridit.pipeline.exporter import compute_partial_path
from stridit.pipeline.fidelity import verify_fidelity
from stridit.pipeline.metrics import compute_binary_iou
from stridit.pipeline.presets import select_export_frame_rate
from stridit.pipeline.sourceinfo import probe_source
from tests.conftest import kill_process_tree

C9_PATH = Path(r".stridit_dev\fixtures\clips\C9_person_1080p.mp4")


def _make_soft_alpha_frames(w: int, h: int, count: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for i in range(count):
        arr = np.zeros((h, w), dtype=np.uint8)
        x0 = 200 + i * 4
        arr[120:900, x0 : x0 + 480] = 255
        arr[100:120, x0 : x0 + 480] = 160  # soft-alpha hair/edge band
        frames.append(arr)
    return frames


def _export_via_worker(
    sup: WorkerSupervisor,
    dest: Path,
    frames: list[np.ndarray],
    fps_num: int,
    fps_den: int,
    *,
    kill_after: int | None = None,
) -> None:
    h, w = frames[0].shape
    sup.send_command(
        "export",
        "export.start",
        {
            "mode": "matte",
            "preset": "prores422hq_gray",
            "dest": str(dest),
            "w": w,
            "h": h,
            "fps_num": fps_num,
            "fps_den": fps_den,
            "frame_count": len(frames),
            "overwrite": True,
        },
    ).result(timeout=15.0)

    with ShmSenderChannel("td08sess", "ex") as chan:
        for idx, frame in enumerate(frames):
            desc = chan.send_frame(frame.tobytes(), w=w, h=h, fmt="gray8", timeout_sec=10.0)
            sup.send_command(
                "export", "export.frame", {"index": idx, "frame": desc.to_dict()}
            ).result(timeout=15.0)
            chan.ack(desc.shm)
            if kill_after is not None and (idx + 1) >= kill_after:
                proc = sup._workers["export"].proc  # noqa: SLF001
                assert proc is not None
                kill_process_tree(proc.pid)
                return

    sup.send_command("export", "export.finish", {}).result(timeout=30.0)


@pytest.mark.gpu
def test_td08_final_export_kill_and_clean_reexport(tmp_path: Path) -> None:
    """T-D08 (P-12): Kill at ~50% leaves no final file; sweep deletes .partial; IoU >= 0.98."""
    if not C9_PATH.is_file():
        pytest.skip("C9_person_1080p.mp4 unavailable")

    src_info = probe_source(C9_PATH)
    fps_num, fps_den = select_export_frame_rate(src_info)
    n = 24
    frames = _make_soft_alpha_frames(src_info.display_w, src_info.display_h, n)

    ref_mov = tmp_path / "ref_final.mov"
    interrupted_mov = tmp_path / "interrupted_final.mov"
    restarted_mov = tmp_path / "restarted_final.mov"
    partial_mov = compute_partial_path(interrupted_mov, is_sequence=False)

    # 1. Uninterrupted reference Final export
    with WorkerSupervisor() as sup:
        sup.start_worker("export", handshake_timeout=15.0)
        _export_via_worker(sup, ref_mov, frames, fps_num, fps_den)
    assert ref_mov.is_file()

    # 2. Kill ExportWorker at 50% (12/24 frames) with partial registered in WorkspaceManager
    ws = WorkspaceManager(data_root=tmp_path / "data")
    sess = ws.create_session()
    sess.register_partial(partial_mov)
    with WorkerSupervisor() as sup:
        sup.start_worker("export", handshake_timeout=15.0)
        _export_via_worker(sup, interrupted_mov, frames, fps_num, fps_den, kill_after=12)

    assert not interrupted_mov.exists(), "Corrupt final file must not exist after mid-export kill"
    assert partial_mov.is_file(), "Expected .partial file to exist before orphan sweep"

    # Simulate relaunch: release lock (as OS does on app crash) and run orphan sweep
    sess.release_lock()
    swept = ws.sweep_orphans()
    assert len(swept.removed_sessions) >= 1
    assert not partial_mov.exists(), "Orphan sweep must delete recorded .partial export file"
    assert not interrupted_mov.exists()

    # 3. Clean restart re-export -> identical frame count/size and IoU >= 0.98 vs uninterrupted run
    with WorkerSupervisor() as sup:
        sup.start_worker("export", handshake_timeout=15.0)
        _export_via_worker(sup, restarted_mov, frames, fps_num, fps_den)
    assert restarted_mov.is_file()

    rep_ref = verify_fidelity(src_info, ref_mov, expected_frame_count=n)
    rep_res = verify_fidelity(src_info, restarted_mov, expected_frame_count=n)
    assert rep_ref.passed and rep_res.passed
    assert rep_ref.actual.frame_count == rep_res.actual.frame_count == n
    assert rep_ref.actual.display_w == rep_res.actual.display_w
    assert rep_ref.actual.display_h == rep_res.actual.display_h

    with FrameDecoder(ref_mov) as dec_ref, FrameDecoder(restarted_mov) as dec_res:
        for check_idx in (0, 11, 23):
            f_ref = dec_ref.decode_frame(check_idx)[:, :, 0]
            f_res = dec_res.decode_frame(check_idx)[:, :, 0]
            iou = compute_binary_iou(f_ref, f_res)
            assert iou >= 0.98, f"Frame {check_idx} IoU {iou:.4f} < 0.98"
