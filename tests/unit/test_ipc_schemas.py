"""Unit tests for typed IPC command/event schemas (v0.2-A)."""

from __future__ import annotations

import pytest

from stridit.core.errors import BadInputError
from stridit.core.ipc_schemas import (
    ExportStartCmd,
    MatteDoneEvent,
    MatteLoadCmd,
    MatteRunChunkShmCmd,
    MediaCropChunkShmCmd,
    MediaFullFrameCmd,
    MediaOpenCmd,
    MediaProxySegmentCmd,
    ProgressEvent,
    TrackDoneEvent,
    TrackLoadCmd,
    TrackOpenSegmentCmd,
    TrackPropagateCmd,
)


def test_media_schemas_round_trip() -> None:
    open_cmd = MediaOpenCmd(path="D:/clip.mp4", session_dir="D:/sess", session_id="s1")
    assert MediaOpenCmd.from_dict(open_cmd.to_dict()) == open_cmd

    full_cmd = MediaFullFrameCmd(index=12)
    assert MediaFullFrameCmd.from_dict(full_cmd.to_dict()) == full_cmd

    seg_cmd = MediaProxySegmentCmd(start=0, count=24, dir="D:/seg", max_h=720)
    assert MediaProxySegmentCmd.from_dict(seg_cmd.to_dict()) == seg_cmd

    crop_cmd = MediaCropChunkShmCmd(
        start=4,
        count=8,
        box=(10, 20, 210, 320),
        out_w=200,
        out_h=300,
        shm_name="vmt_chunk_in",
        frame_offset=4,
    )
    assert MediaCropChunkShmCmd.from_dict(crop_cmd.to_dict()) == crop_cmd


def test_tracker_matting_export_and_progress_round_trip() -> None:
    t_load = TrackLoadCmd(vram_cap_gb=3.2, session_id="s1")
    assert TrackLoadCmd.from_dict(t_load.to_dict()) == t_load

    t_seg = TrackOpenSegmentCmd(dir="D:/seg", start_frame=0, count=50, proxy_w=1280, proxy_h=720)
    assert TrackOpenSegmentCmd.from_dict(t_seg.to_dict()) == t_seg

    t_prop = TrackPropagateCmd(from_frame=0, to_frame=49, direction="forward")
    assert TrackPropagateCmd.from_dict(t_prop.to_dict()) == t_prop

    t_done = TrackDoneEvent(count=50, cancelled=False)
    assert TrackDoneEvent.from_dict(t_done.to_dict()) == t_done

    m_load = MatteLoadCmd(vram_cap_gb=3.2, budget_mp=0.94)
    assert MatteLoadCmd.from_dict(m_load.to_dict()) == m_load

    m_chunk = MatteRunChunkShmCmd(
        in_shm="vmt_in", seed_shm="vmt_seed", out_shm="vmt_out", w=640, h=480, count=24, warmup=2
    )
    assert MatteRunChunkShmCmd.from_dict(m_chunk.to_dict()) == m_chunk

    m_done = MatteDoneEvent(count=24, cancelled=True, med_ms=120.5, nvml_used_bytes=1024)
    assert MatteDoneEvent.from_dict(m_done.to_dict()) == m_done

    exp = ExportStartCmd(
        mode="matte",
        preset="prores422hq_gray",
        dest="D:/out.mov",
        w=1920,
        h=1080,
        fps_num=24,
        fps_den=1,
        frame_count=24,
    )
    assert ExportStartCmd.from_dict(exp.to_dict()) == exp

    prog = ProgressEvent.from_dict(
        {"done": 5, "total": 24, "eta_s": 3.2, "stage_ms": {"gpu": 145.0}}
    )
    assert prog == ProgressEvent(done=5, total=24, eta_s=3.2, gpu_ms=145.0)


def test_ipc_schema_validation_rejects_bad_inputs() -> None:
    with pytest.raises(BadInputError):
        MediaFullFrameCmd.from_dict({"index": -1})
    with pytest.raises(BadInputError):
        MediaCropChunkShmCmd.from_dict(
            {
                "start": 0,
                "count": 4,
                "box": [0, 0, 10],
                "out_w": 10,
                "out_h": 10,
                "shm_name": "vmt_chunk_in",
            }
        )
    with pytest.raises(BadInputError):
        TrackPropagateCmd.from_dict({"from": 0, "to": 10, "direction": "sideways"})
    with pytest.raises(BadInputError):
        MatteRunChunkShmCmd.from_dict(
            {
                "in_shm": "vmt_in",
                "seed_shm": "vmt_seed",
                "out_shm": "vmt_out",
                "w": 640,
                "h": 480,
                "count": 0,
            }
        )


def test_proxy_and_track_segment_shm_schemas_roundtrip() -> None:
    from stridit.core.ipc_schemas import MediaProxySegmentShmCmd, TrackOpenSegmentShmCmd

    m_cmd = MediaProxySegmentShmCmd(start=10, count=32, shm_name="vmt_seg", frame_offset=0)
    assert MediaProxySegmentShmCmd.from_dict(m_cmd.to_dict()) == m_cmd

    t_cmd = TrackOpenSegmentShmCmd(
        shm_name="vmt_seg",
        start=10,
        count=32,
        total_count=64,
        frame_offset=0,
        w=1280,
        h=720,
        finalize=False,
    )
    assert TrackOpenSegmentShmCmd.from_dict(t_cmd.to_dict()) == t_cmd

    with pytest.raises(BadInputError):
        TrackOpenSegmentShmCmd.from_dict(
            {
                "shm_name": "vmt_seg",
                "start": 0,
                "count": 40,
                "total_count": 32,
                "frame_offset": 0,
                "w": 1280,
                "h": 720,
            }
        )
