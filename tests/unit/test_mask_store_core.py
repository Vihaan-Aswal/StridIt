"""Unit tests for M3 Batch 1 core: models, MaskStore, segments, and VramGuard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import ErrorCode, ModelMissingError, VramGuardError
from stridit.core.models import (
    resolve_model_path,
    verify_model_weights,
)
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.segments import plan_segments
from stridit.workers.vram_guard import TRACKER_ESTIMATE_BYTES, VramGuard, VramSnapshot


def test_models_missing_and_corrupt_raise_model_missing_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(ModelMissingError) as exc_missing:
        verify_model_weights("edgetam", override_path=missing)
    assert exc_missing.value.code is ErrorCode.E_MODEL_MISSING

    corrupt = tmp_path / "corrupt_edgetam.pt"
    corrupt.write_bytes(b"not real weights")
    with pytest.raises(ModelMissingError) as exc_corrupt:
        verify_model_weights("edgetam", override_path=corrupt)
    assert exc_corrupt.value.code is ErrorCode.E_MODEL_MISSING
    assert "SHA-256 mismatch" in exc_corrupt.value.detail


def test_models_real_edgetam_and_matanyone_e_sha256_verify() -> None:
    if resolve_model_path("edgetam") is None:
        pytest.skip("Real model weights on D:\\ not accessible")
    et_path = verify_model_weights("edgetam")
    assert et_path.is_file()

    ma_path = resolve_model_path("matanyone_e")
    if ma_path is not None:
        verified_ma = verify_model_weights("matanyone_e")
        assert verified_ma.is_file()


def test_mask_store_roundtrip_locked_protection_and_corruption_discard(tmp_path: Path) -> None:
    store = MaskStore(tmp_path, width=64, height=36, chunk_size=16, cache_key="k1")
    m0 = np.zeros((36, 64), dtype=np.uint8)
    m0[10:20, 15:40] = 255
    m1 = np.full((36, 64), 255, dtype=np.uint8)

    assert store.put_mask(0, m0, key_flag="ai") is True
    assert store.put_mask(1, m1, key_flag="locked") is True

    # FR-C04: AI propagation cannot overwrite a locked key
    assert store.put_mask(1, m0, key_flag="ai") is False
    got1 = store.get_mask(1)
    assert got1 is not None and np.array_equal(got1, m1)
    assert store.get_key_flag(1) == "locked"

    # Re-open from disk and verify exact round-trip
    reloaded = MaskStore(tmp_path, width=64, height=36, chunk_size=16, cache_key="k1")
    got0 = reloaded.get_mask(0)
    assert got0 is not None and np.array_equal(got0, m0)
    assert reloaded.disk_usage_bytes() > 0

    # Corrupt chunk file -> SHA-256 mismatch discards it cleanly
    chunk_file = tmp_path / "masks" / "chunk_0000.vmk"
    chunk_file.write_bytes(b"corrupted" * 8)
    assert reloaded.get_mask(0) is None
    assert not chunk_file.exists()

    # Cache key change clears chunks
    reloaded.put_mask(5, m0, key_flag="ai")
    assert reloaded.invalidate_if_key_changed("k2") is True
    assert reloaded.get_mask(5) is None


def test_mask_store_chunk_cache_avoids_redundant_reads_and_invalidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MaskStore(tmp_path, width=64, height=36, chunk_size=32, cache_key="k_cache")
    batch: dict[int, tuple[np.ndarray, str]] = {}
    for fidx in range(32):
        m = np.zeros((36, 64), dtype=np.uint8)
        m[fidx % 30 : fidx % 30 + 4, 10:30] = 255
        batch[fidx] = (m, "ai")
    assert store.put_masks_batch(batch) == 32  # type: ignore[arg-type]

    reloaded = MaskStore(tmp_path, width=64, height=36, chunk_size=32, cache_key="k_cache")
    read_calls = 0
    orig_read_bytes = Path.read_bytes

    def _counting_read_bytes(self: Path) -> bytes:
        nonlocal read_calls
        if self.suffix == ".vmk":
            read_calls += 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    for fidx in range(32):
        got = reloaded.get_mask(fidx)
        assert got is not None and np.array_equal(got, batch[fidx][0])
    assert read_calls == 1

    # Clearing evicts the cache cleanly
    reloaded.clear()
    assert reloaded.get_mask(0) is None


def test_plan_segments_forward_backward_and_overlap() -> None:
    # Single segment
    s1 = plan_segments(0, 59, anchor_frame=0, max_segment_frames=300)
    assert len(s1) == 1
    assert (s1[0].start_frame, s1[0].end_frame, s1[0].handoff_from_frame) == (0, 59, None)

    # Multi-segment forward (0..650 with 300-frame cap -> 0..299, 299..598, 598..650)
    fwd = plan_segments(0, 650, anchor_frame=0, max_segment_frames=300)
    assert [(s.start_frame, s.end_frame, s.handoff_from_frame) for s in fwd] == [
        (0, 299, None),
        (299, 598, 299),
        (598, 650, 598),
    ]
    assert all(s.count <= 300 for s in fwd)

    # Bidirectional from anchor=50 across [0..100] with max_segment_frames=30
    bi = plan_segments(0, 100, anchor_frame=50, max_segment_frames=30)
    fwd_segs = [s for s in bi if s.direction == "forward"]
    bwd_segs = [s for s in bi if s.direction == "backward"]
    assert fwd_segs[0].start_frame == 50 and fwd_segs[-1].end_frame == 100
    assert bwd_segs[0].end_frame == 50 and bwd_segs[-1].start_frame == 0
    assert all(s.count <= 30 for s in bi)


def test_vram_guard_refuses_when_free_vram_below_need_plus_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        set_per_process_memory_fraction=lambda _f, _d: None,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    guard = VramGuard(cap_gb=3.2)
    low_snap = VramSnapshot(
        total_bytes=4 * 1024**3,
        used_bytes=int(3.5 * 1024**3),
        free_bytes=int(0.5 * 1024**3),  # 0.5 GB < 0.5 GB + 500 MB
        torch_allocated_bytes=0,
        torch_reserved_bytes=0,
        torch_peak_allocated_bytes=0,
    )
    monkeypatch.setattr(guard, "query_snapshot", lambda: low_snap)
    with pytest.raises(VramGuardError) as exc_info:
        guard.pre_load_check(TRACKER_ESTIMATE_BYTES)
    assert exc_info.value.code is ErrorCode.E_VRAM_GUARD


def test_mask_store_legacy_v2_index_loads_and_upgrades_to_v3_rle(tmp_path: Path) -> None:
    import json

    store = MaskStore(tmp_path, width=32, height=16, chunk_size=8, cache_key="k_v2")
    m = np.full((16, 32), 255, dtype=np.uint8)
    a = np.full((16, 32), 180, dtype=np.uint8)
    store.put_mask(0, m, key_flag="locked")
    store.put_mask(1, m, key_flag="ai")
    store.put_alpha(2, a)

    idx_path = store.masks_dir / "index.json"
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    v2_data = {
        "version": 2,
        "width": data["width"],
        "height": data["height"],
        "chunk_size": data["chunk_size"],
        "cache_key": "k_v2",
        "chunks": data["chunks"],
        "states": {"1:0": "locked", "1:1": "ai"},
        "alpha_frames": [[1, 2]],
        "crop_alpha_frames": [],
        "nonzero_masks": [[1, 0], [1, 1]],
    }
    idx_path.write_text(json.dumps(v2_data), encoding="utf-8")

    reloaded = MaskStore(tmp_path, width=32, height=16, chunk_size=8, cache_key="k_v2")
    assert reloaded.get_key_flag(0) == "locked"
    assert reloaded.get_key_flag(1) == "ai"
    assert reloaded.has_alpha(2) is True
    assert reloaded.list_nonzero_mask_frames(0, 10) == [0, 1]
    assert reloaded.has_any_mask(0, 10) is True

    reloaded.put_mask(2, m, key_flag="ai")
    upgraded = json.loads(idx_path.read_text(encoding="utf-8"))
    assert upgraded["version"] == 3
    assert upgraded["states_rle"] == {"1": [[0, 0, "locked"], [1, 2, "ai"]]}
    assert upgraded["nonzero_masks_rle"] == {"1": [[0, 2]]}


def test_mask_store_alpha_cache_byte_budget_eviction(tmp_path: Path) -> None:
    # Each 32x16 alpha frame is 512 bytes; budget of 1200 bytes holds at most 2 chunks.
    store = MaskStore(
        tmp_path,
        width=32,
        height=16,
        chunk_size=1,
        cache_key="k_budget",
        alpha_cache_max_bytes=1200,
    )
    a0 = np.full((16, 32), 10, dtype=np.uint8)
    a1 = np.full((16, 32), 20, dtype=np.uint8)
    a2 = np.full((16, 32), 30, dtype=np.uint8)
    store.put_alpha(0, a0)
    store.put_alpha(1, a1)
    assert len(store._alpha_chunk_cache) == 2
    assert store._alpha_cache_bytes == 1024

    store.put_alpha(2, a2)
    assert len(store._alpha_chunk_cache) == 2
    assert store._alpha_cache_bytes <= 1200
    assert ("alpha", 1, 0) not in store._alpha_chunk_cache
    # Evicted chunk still reloads cleanly from disk.
    got0 = store.get_alpha(0)
    assert got0 is not None and np.array_equal(got0, a0)
