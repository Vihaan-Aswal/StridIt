"""Unit tests for M4 Batch 1 headless matting core, MaskStore soft alpha, and MattingWorker."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stridit.core.errors import BadInputError, ModelMissingError
from stridit.core.ipc_schemas import MatteRunChunkShmCmd
from stridit.core.models import verify_model_weights
from stridit.core.protocol import Message, make_command
from stridit.core.shm import ShmChunkBuffer
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.matting import (
    DEFAULT_MATTING_BUDGET_MP,
    CropBox,
    blend_overlap_alpha,
    compute_matting_size,
    mask_bbox_xyxy,
    paste_alpha_to_full_frame,
    plan_matting_chunks,
    prepare_first_mask_crop,
    prepare_seed_alpha_crop,
    scale_and_pad_box,
)
from stridit.workers.matting import MatAnyoneEMatter, MattingWorker
from stridit.workers.vram_guard import VramGuard


def test_scale_and_pad_box_clamps_and_compute_matting_size_respects_budget() -> None:
    # Proxy box near top-left edge should clamp to 0
    box = scale_and_pad_box((2, 3, 202, 303), 1280, 720, 1920, 1080, margin=0.12)
    assert box.x0 == 0
    assert box.y0 == 0
    assert box.x1 <= 1920
    assert box.y1 <= 1080

    # Large 4K crop should scale down to <= 0.42 MP, even dims, preserving aspect ratio
    out_w, out_h, scale = compute_matting_size(2400, 1800, budget_mp=DEFAULT_MATTING_BUDGET_MP)
    assert out_w % 2 == 0 and out_h % 2 == 0
    assert out_w * out_h <= 420_000
    assert 0.0 < scale < 1.0
    assert abs((out_w / out_h) - (2400 / 1800)) < 0.03

    # Small crop must never upscale (s <= 1.0)
    sw, sh, s_small = compute_matting_size(300, 200, budget_mp=DEFAULT_MATTING_BUDGET_MP)
    assert sw == 300 and sh == 200 and s_small == 1.0


def test_plan_matting_chunks_handles_empty_spans_and_high_waste_splits() -> None:
    masks: dict[int, np.ndarray[Any, np.dtype[np.uint8]]] = {}
    for f in range(0, 60):
        m = np.zeros((180, 320), dtype=np.uint8)
        if 20 <= f <= 24:
            # Lost-track empty span in the middle
            masks[f] = m
            continue
        # Moving subject on later frames to trigger waste > 2.0
        cx = 40 + f * 4
        m[40:100, min(260, cx) : min(300, cx + 30)] = 255
        masks[f] = m

    chunks = plan_matting_chunks(
        0,
        59,
        lambda idx: masks.get(idx),
        320,
        180,
        1920,
        1080,
        chunk_length=48,
        overlap_frames=4,
    )
    assert len(chunks) >= 3
    empty_chunks = [c for c in chunks if c.empty]
    assert len(empty_chunks) == 1
    assert empty_chunks[0].start_frame == 20 and empty_chunks[0].end_frame == 24

    for idx, c in enumerate(chunks):
        if not c.empty:
            assert c.crop_box is not None
            assert c.matte_w % 2 == 0 and c.matte_h % 2 == 0
            assert c.matte_w * c.matte_h <= 420_000
            assert mask_bbox_xyxy(masks[c.seed_frame]) is not None
            if idx > 0 and chunks[idx - 1].empty:
                # Must not overlap across an empty span
                assert c.overlap_prev == 0
            elif idx > 0 and not chunks[idx - 1].empty:
                assert c.overlap_prev > 0
                assert c.start_frame == chunks[idx - 1].end_frame + 1 - c.overlap_prev
                assert c.seed_frame == c.start_frame


def test_seed_alpha_crop_and_overlap_crossfade() -> None:
    full_alpha = np.zeros((1080, 1920), dtype=np.uint8)
    full_alpha[100:500, 200:700] = 180
    full_alpha[200:400, 300:600] = 255
    crop_box = CropBox(x0=150, y0=80, x1=750, y1=520)
    seed_crop = prepare_seed_alpha_crop(full_alpha, crop_box, 300, 220)
    assert seed_crop.shape == (220, 300)
    assert seed_crop.dtype == np.uint8
    assert int(np.count_nonzero((seed_crop > 0) & (seed_crop < 255))) > 0

    prev_a = np.full((32, 32), 0, dtype=np.uint8)
    curr_a = np.full((32, 32), 255, dtype=np.uint8)
    b0 = blend_overlap_alpha(prev_a, curr_a, 0, 4)
    b1 = blend_overlap_alpha(prev_a, curr_a, 1, 4)
    b2 = blend_overlap_alpha(prev_a, curr_a, 2, 4)
    b3 = blend_overlap_alpha(prev_a, curr_a, 3, 4)
    assert int(b0[0, 0]) < int(b1[0, 0]) < int(b2[0, 0]) < int(b3[0, 0])
    assert int(b0[0, 0]) == 51 and int(b3[0, 0]) == 204


def test_paste_alpha_to_full_frame_seams_borders_and_empty_fallback() -> None:
    # Empty fallback returns all-black uint8
    empty_out = paste_alpha_to_full_frame(None, None, 320, 180)
    assert empty_out.shape == (180, 320)
    assert empty_out.dtype == np.uint8
    assert int(np.max(empty_out)) == 0

    # Solid white alpha inside an interior crop box should taper to 0 at interior edges
    crop_box = CropBox(x0=40, y0=30, x1=200, y1=150)
    white_crop = np.full((60, 80), 255, dtype=np.uint8)
    full = paste_alpha_to_full_frame(white_crop, crop_box, 320, 180, seam_feather_px=8)
    assert full.shape == (180, 320)
    assert int(np.max(full[:, :40])) == 0
    assert int(np.max(full[:, 200:])) == 0
    assert int(np.max(full[:30, :])) == 0
    assert int(np.max(full[150:, :])) == 0
    # Outer border pixel of interior crop is tapered to 0 -> zero hard step seam
    assert int(full[90, 40]) == 0
    assert int(full[90, 199]) == 0
    assert int(full[90, 120]) == 255

    # Crop touching frame left/top border (x0=0, y0=0) must NOT taper on frame edge
    edge_box = CropBox(x0=0, y0=0, x1=160, y1=120)
    edge_full = paste_alpha_to_full_frame(white_crop, edge_box, 320, 180, seam_feather_px=8)
    assert int(edge_full[0, 0]) == 255
    assert int(edge_full[60, 159]) == 0

    # Optional guided filter path runs cleanly
    rgb = np.full((180, 320, 3), 128, dtype=np.uint8)
    refined = paste_alpha_to_full_frame(
        white_crop, crop_box, 320, 180, full_rgb=rgb, refine_edges=True
    )
    assert refined.shape == (180, 320) and refined.dtype == np.uint8


def test_prepare_first_mask_crop_outputs_binary_uint8() -> None:
    proxy_mask = np.zeros((180, 320), dtype=np.uint8)
    proxy_mask[30:90, 50:120] = 255
    crop_box = scale_and_pad_box((50, 30, 120, 90), 320, 180, 1920, 1080)
    out = prepare_first_mask_crop(proxy_mask, crop_box, 256, 220, 1920, 1080)
    assert out.shape == (220, 256)
    assert out.dtype == np.uint8
    assert set(np.unique(out).tolist()).issubset({0, 255})
    assert int(np.count_nonzero(out)) > 0


def test_mask_store_soft_alpha_roundtrip_coexistence_and_integrity(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    store = MaskStore(session_dir, width=64, height=48, chunk_size=16, cache_key="k1")

    bin_mask = np.zeros((48, 64), dtype=np.uint8)
    bin_mask[10:30, 15:45] = 255
    assert store.put_mask(0, bin_mask, key_flag="locked") is True

    # Soft alpha with full 0..255 gradient values
    grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))
    store.put_alpha(0, grad)
    assert store.has_alpha(0) is True

    # Reopen from disk and verify lossless 8-bit values + binary mask coexistence
    reopened = MaskStore(session_dir, width=64, height=48, chunk_size=16, cache_key="k1")
    loaded_alpha = reopened.get_alpha(0)
    assert loaded_alpha is not None
    assert np.array_equal(loaded_alpha, grad)

    loaded_bin = reopened.get_mask(0)
    assert loaded_bin is not None
    assert np.array_equal(loaded_bin, bin_mask)
    assert reopened.get_key_flag(0) == "locked"

    # Corrupt alpha chunk -> SHA-256 mismatch discards it cleanly
    alpha_chunk = session_dir / "masks" / "alpha_chunk_0000.vmk"
    assert alpha_chunk.is_file()
    raw = bytearray(alpha_chunk.read_bytes())
    raw[-1] ^= 0xFF
    alpha_chunk.write_bytes(bytes(raw))
    # Bump mtime past NTFS coarse tick granularity so same-size corruption bypasses stat cache.
    import os

    st = alpha_chunk.stat()
    os.utime(alpha_chunk, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert reopened.get_alpha(0) is None
    assert reopened.has_alpha(0) is False


def test_verify_matanyone_e_missing_or_corrupt_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.pth"
    with pytest.raises(ModelMissingError):
        verify_model_weights("matanyone_e", override_path=missing)

    corrupt = tmp_path / "matanyone_e.pth"
    corrupt.write_bytes(b"corrupt-weights")
    with pytest.raises(ModelMissingError):
        verify_model_weights("matanyone_e", override_path=corrupt)


def test_matanyone_e_matter_rejects_whole_frame_exceeding_d06() -> None:
    matter = MatAnyoneEMatter(guard=VramGuard())
    matter._model = object()  # bypass GPU load to test D-06 guard directly
    with pytest.raises(BadInputError, match="D-06"):
        matter.run_chunk_shm("in", "seed", "out", 1600, 1600, 1)


def test_matting_worker_protocol_lifecycle_with_dummy_matter(tmp_path: Path) -> None:
    events: list[Message] = []

    class _DummyMatter:
        name = "dummy"
        budget_mp = 0.42

        def __init__(self) -> None:
            self.loaded = False

        def vram_estimate_bytes(self, w: int, h: int) -> int:
            return 1024

        def load(self) -> None:
            self.loaded = True

        def run_chunk_shm(
            self,
            in_shm: str,
            seed_shm: str,
            out_shm: str,
            w: int,
            h: int,
            count: int,
            *,
            warmup: int = 2,
            cancel_event: threading.Event | None = None,
            on_frame: Any = None,
        ) -> None:
            with ShmChunkBuffer(out_shm, create=False) as out_buf:
                out_view = np.ndarray((count, h, w), dtype=np.uint8, buffer=out_buf.buf)
                for idx in range(count):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    time.sleep(0.02)
                    out_view[idx] = 128
                    if on_frame is not None:
                        on_frame(idx + 1, count, 20.0)

        def unload(self) -> None:
            self.loaded = False

    worker = MattingWorker(
        matter_factory=lambda _b, _c, _g: _DummyMatter(),
        stdin=None,
    )
    worker.emit_event = lambda name, payload=None: events.append(  # type: ignore[method-assign]
        Message(v=1, id="evt", kind="evt", name=name, payload=payload or {})
    )

    res_load = worker._handle_load(make_command("matte.load", {}))
    assert "vram_bytes" in res_load

    in_bytes = 3 * 16 * 16 * 3
    seed_bytes = 16 * 16
    out_bytes = 3 * 16 * 16
    tag = uuid.uuid4().hex[:8]
    with (
        ShmChunkBuffer(f"m4dummy{tag}in", in_bytes, create=True) as in_buf,
        ShmChunkBuffer(f"m4dummy{tag}seed", seed_bytes, create=True) as seed_buf,
        ShmChunkBuffer(f"m4dummy{tag}out", out_bytes, create=True) as out_buf,
    ):
        res_run = worker._handle_run_chunk_shm(
            make_command(
                "matte.run_chunk_shm",
                MatteRunChunkShmCmd(
                    in_shm=in_buf.name,
                    seed_shm=seed_buf.name,
                    out_shm=out_buf.name,
                    w=16,
                    h=16,
                    count=3,
                ).to_dict(),
            )
        )
        assert res_run["started"] is True
        assert worker._chunk_thread is not None
        worker._chunk_thread.join(timeout=2.0)

        out_view = np.ndarray((3, 16, 16), dtype=np.uint8, buffer=out_buf.buf)
        assert int(np.count_nonzero(out_view)) == 3 * 16 * 16
    assert any(e.name == "progress" for e in events)
    done_evts = [e for e in events if e.name == "matte.done"]
    assert len(done_evts) == 1
    assert done_evts[0].payload["cancelled"] is False

    # Test cooperative cancel
    events.clear()
    cancel_in_bytes = 20 * 16 * 16 * 3
    cancel_out_bytes = 20 * 16 * 16
    tag2 = uuid.uuid4().hex[:8]
    with (
        ShmChunkBuffer(f"m4dummy{tag2}in", cancel_in_bytes, create=True) as in_buf2,
        ShmChunkBuffer(f"m4dummy{tag2}seed", seed_bytes, create=True) as seed_buf2,
        ShmChunkBuffer(f"m4dummy{tag2}out", cancel_out_bytes, create=True) as out_buf2,
    ):
        worker._handle_run_chunk_shm(
            make_command(
                "matte.run_chunk_shm",
                MatteRunChunkShmCmd(
                    in_shm=in_buf2.name,
                    seed_shm=seed_buf2.name,
                    out_shm=out_buf2.name,
                    w=16,
                    h=16,
                    count=20,
                ).to_dict(),
            )
        )
        time.sleep(0.03)
        res_cancel = worker._handle_cancel(make_command("matte.cancel", {}))
        assert res_cancel["cancelled"] is True
        done_cancel = [e for e in events if e.name == "matte.done"]
        assert len(done_cancel) == 1
        assert done_cancel[0].payload["cancelled"] is True

    assert worker._handle_unload(make_command("matte.unload", {})) == {}
