"""Integration tests for media worker (M1-05, docs/04 §2.1) and T-F04 source guard (FR-M04)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from stridit.core.errors import BadInputError
from stridit.core.identity import shm_block_name
from stridit.core.ipc_schemas import MediaCropChunkShmCmd
from stridit.core.shm import FrameDescriptor, ShmChunkBuffer, read_shm_frame
from stridit.core.supervisor import WorkerSupervisor


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_snapshot(folder: Path) -> list[tuple[str, int, int]]:
    entries: list[tuple[str, int, int]] = []
    for item in sorted(folder.iterdir(), key=lambda p: p.name):
        st = item.stat()
        entries.append((item.name, st.st_size, st.st_mtime_ns))
    return entries


def test_media_worker_full_lifecycle_and_errors(
    tmp_path: Path,
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    clip = synthetic_clip_factory(
        name="clip_1080.mp4", width=1280, height=720, fps=24, duration_sec=0.5
    )
    session_dir = stridit_data_dir / "sessions" / "sess_mw"
    seg_dir = session_dir / "track_seg_0"

    with WorkerSupervisor() as sup:
        hs = sup.start_worker("media")
        assert hs["role"] == "media"

        # Command before media.open must fail cleanly with BadInputError
        with pytest.raises(BadInputError, match="No media file"):
            sup.send_command("media", "media.frame", {"index": 0}).result(timeout=5.0)

        # media.open
        info_res = sup.send_command(
            "media",
            "media.open",
            {
                "path": str(clip),
                "session_id": "sessmw",
                "session_dir": str(session_dir),
                "proxy_max_h": 480,
            },
        ).result(timeout=30.0)
        assert info_res.payload["display_w"] == 1280
        assert info_res.payload["display_h"] == 720
        assert info_res.payload["frame_count"] == 12

        # media.frame (proxy RGB24 over SHM)
        f_res = sup.send_command("media", "media.frame", {"index": 0}).result(timeout=10.0)
        desc = FrameDescriptor.from_dict(f_res.payload)
        assert (desc.w, desc.h, desc.fmt) == (854, 480, "rgb24")
        raw_proxy = read_shm_frame(desc)
        assert len(raw_proxy) == 854 * 480 * 3
        ack_res = sup.send_command("media", "shm.ack", {"shm": desc.shm}).result(timeout=5.0)
        assert ack_res.payload["acked"] is True

        # media.full_frame (full displayed-size RGB24 over SHM)
        ff_res = sup.send_command("media", "media.full_frame", {"index": 3}).result(timeout=10.0)
        ff_desc = FrameDescriptor.from_dict(ff_res.payload)
        assert (ff_desc.w, ff_desc.h, ff_desc.fmt) == (1280, 720, "rgb24")
        raw_full = read_shm_frame(ff_desc)
        assert len(raw_full) == 1280 * 720 * 3
        sup.send_command("media", "shm.ack", {"shm": ff_desc.shm}).result(timeout=5.0)

        # media.proxy_segment (q95 JPEGs into dir)
        seg_res = sup.send_command(
            "media",
            "media.proxy_segment",
            {"start": 2, "count": 4, "dir": str(seg_dir)},
        ).result(timeout=15.0)
        assert seg_res.payload["count"] == 4
        jpegs = sorted(seg_dir.glob("*.jpg"))
        assert [p.name for p in jpegs] == ["00000.jpg", "00001.jpg", "00002.jpg", "00003.jpg"]
        img0 = cv2.imread(str(jpegs[0]))
        assert img0 is not None and img0.shape == (480, 854, 3)

        # media.crop_chunk_shm (cropped/resized frames into caller-owned SHM buffer)
        crop_bytes = 3 * 300 * 200 * 3
        with ShmChunkBuffer(
            shm_block_name("sessmw", "ci0", 0), crop_bytes, create=True
        ) as crop_buf:
            crop_res = sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=0,
                    count=3,
                    box=(100, 50, 700, 450),
                    out_w=300,
                    out_h=200,
                    shm_name=crop_buf.name,
                ).to_dict(),
            ).result(timeout=15.0)
            assert crop_res.payload["count"] == 3
            crop_view = np.ndarray((3, 200, 300, 3), dtype=np.uint8, buffer=crop_buf.buf)
            assert crop_view.shape == (3, 200, 300, 3)
            assert int(np.count_nonzero(crop_view[0])) > 0

        # Invalid index and invalid crop box -> BadInputError
        with pytest.raises(BadInputError, match="out of range"):
            sup.send_command("media", "media.frame", {"index": 999}).result(timeout=5.0)
        with (
            pytest.raises(BadInputError, match="out of bounds"),
            ShmChunkBuffer(
                shm_block_name("sessmw", "ci1", 0), 100 * 100 * 3, create=True
            ) as bad_buf,
        ):
            sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=0,
                    count=1,
                    box=(0, 0, 9999, 100),
                    out_w=100,
                    out_h=100,
                    shm_name=bad_buf.name,
                ).to_dict(),
            ).result(timeout=5.0)

        # media.close
        sup.send_command("media", "media.close", {}).result(timeout=5.0)


def test_tf04_source_file_and_folder_untouched(
    tmp_path: Path,
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    """T-F04 (FR-M04): Source SHA-256 and parent directory listing are identical before & after."""
    source_dir = tmp_path / "source_footage"
    source_dir.mkdir(parents=True, exist_ok=True)
    generated = synthetic_clip_factory(
        name="tmp_gen.mp4", width=640, height=360, fps=24, duration_sec=0.5
    )
    source_clip = source_dir / "source_clip.mp4"
    source_clip.write_bytes(generated.read_bytes())

    sha_before = _sha256_file(source_clip)
    listing_before = _dir_snapshot(source_dir)

    session_dir = stridit_data_dir / "sessions" / "sess_tf04"
    with WorkerSupervisor() as sup:
        sup.start_worker("media")
        sup.send_command(
            "media",
            "media.open",
            {"path": str(source_clip), "session_id": "tf04", "session_dir": str(session_dir)},
        ).result(timeout=30.0)

        # Scrub multiple proxy frames
        for idx in (0, 5, 11, 3, 8):
            res = sup.send_command("media", "media.frame", {"index": idx}).result(timeout=10.0)
            desc = FrameDescriptor.from_dict(res.payload)
            _ = read_shm_frame(desc)
            sup.send_command("media", "shm.ack", {"shm": desc.shm}).result(timeout=5.0)

        # Full-res frame
        ff = sup.send_command("media", "media.full_frame", {"index": 4}).result(timeout=10.0)
        ff_desc = FrameDescriptor.from_dict(ff.payload)
        _ = read_shm_frame(ff_desc)
        sup.send_command("media", "shm.ack", {"shm": ff_desc.shm}).result(timeout=5.0)

        # Proxy segment & SHM crop chunk written strictly into session-scoped buffers
        sup.send_command(
            "media",
            "media.proxy_segment",
            {"start": 0, "count": 4, "dir": str(session_dir / "seg")},
        ).result(timeout=15.0)
        with ShmChunkBuffer(
            shm_block_name("tf04", "ci0", 0), 2 * 150 * 100 * 3, create=True
        ) as crop_buf:
            sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=0,
                    count=2,
                    box=(10, 10, 310, 210),
                    out_w=150,
                    out_h=100,
                    shm_name=crop_buf.name,
                ).to_dict(),
            ).result(timeout=15.0)

        sup.send_command("media", "media.close", {}).result(timeout=5.0)

    sha_after = _sha256_file(source_clip)
    listing_after = _dir_snapshot(source_dir)
    assert sha_after == sha_before
    assert listing_after == listing_before
