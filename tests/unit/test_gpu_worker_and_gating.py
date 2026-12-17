"""Unit tests for v0.3-B: clean-room memory gating and GpuWorker CR-10 mutual exclusion."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from stridit.core.errors import BadInputError
from stridit.core.protocol import Message, make_command, read_message, write_message
from stridit.core.shm import MAX_SHM_CHUNK_BYTES, plan_shm_frame_count
from stridit.core.supervisor import GPU_ROLES
from stridit.pipeline.memory_gate import MemoryGateState, should_admit_to_memory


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
from stridit.pipeline.memory_gate import MemoryGateState, should_admit_to_memory
from stridit.workers.tracker import _true_luma_mean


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
from stridit.workers.tracker import _evict_rejected_noncond_frame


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


_GPU_CANCEL_SNIPPET = """
import sys
import time

from stridit.workers.gpu import GpuWorker

gw = GpuWorker()
gw._matting._matter = object()
gw._matting._guard = object()


def fake_sync(cmd, *, clear_cancel=True):
    if clear_cancel:
        gw._matting._cancel_event.clear()
    sys.stderr.write("FAKE_LOOP_STARTED\\n")
    sys.stderr.flush()
    ran = 0
    if not gw._matting._cancel_event.is_set():
        deadline = time.time() + 30.0
        while time.time() < deadline:
            if gw._matting._cancel_event.is_set():
                break
            ran += 1
            time.sleep(0.01)
    gw.emit_event(
        "matte.done",
        {
            "out_shm": cmd.out_shm,
            "count": 0 if (gw._matting._cancel_event.is_set() and ran == 0) else cmd.count,
            "cancelled": bool(gw._matting._cancel_event.is_set()),
            "med_ms": 0.0,
            "p95_ms": 0.0,
            "peak_vram_bytes": 0,
            "nvml_used_bytes": 0,
        },
    )


gw._matting._run_chunk_shm_sync = fake_sync
raise SystemExit(gw.run())
"""


def test_gpu_worker_run_reads_matte_cancel_while_chunk_blocked() -> None:
    """Real GpuWorker.run(): matte.cancel fast-path replies mid-chunk.

    Parent speaks base framing over the child's real stdin/stdout pipes.
    Sequence: handshake -> matte.run_chunk_shm (fake sync loop) -> matte.cancel
    ack while chunk still blocked -> matte.done cancelled=True -> run_chunk_shm
    result -> heartbeat (same pid) -> EOF stdin -> child exits 0.
    """
    src_dir = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    proc = subprocess.Popen(
        [sys.executable, "-c", _GPU_CANCEL_SNIPPET],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    inbox: queue.Queue[Message] = queue.Queue()
    stderr_lines: list[str] = []
    loop_started = threading.Event()

    def _reader() -> None:
        while True:
            try:
                msg = read_message(proc.stdout)  # type: ignore[arg-type]
            except Exception:
                return
            if msg is None:
                return
            inbox.put(msg)

    def _stderr_reader() -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace")
            stderr_lines.append(line)
            if "FAKE_LOOP_STARTED" in line:
                loop_started.set()

    threading.Thread(target=_reader, daemon=True).start()
    threading.Thread(target=_stderr_reader, daemon=True).start()

    def _send(name: str, payload: dict[str, Any]) -> Message:
        cmd = make_command(name, payload)
        write_message(proc.stdin, cmd)  # type: ignore[arg-type]
        return cmd

    def _wait_for(kind: str, name: str, timeout_s: float = 15.0) -> Message:
        deadline = time.monotonic() + timeout_s
        seen: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            assert remaining > 0, (
                f"timed out waiting {kind}/{name}; seen={seen} stderr_tail={stderr_lines[-5:]}"
            )
            msg = inbox.get(timeout=remaining)
            seen.append(f"{msg.kind}/{msg.name}")
            if msg.kind == kind and msg.name == name:
                return msg

    try:
        hs = _send("sys.handshake", {})
        reply = _wait_for("res", "sys.handshake")
        assert reply.reply_to == hs.id
        worker_pid = reply.payload.get("pid")
        assert isinstance(worker_pid, int) and worker_pid > 0

        run_cmd = _send(
            "matte.run_chunk_shm",
            {
                "in_shm": "in",
                "seed_shm": "seed",
                "out_shm": "out",
                "w": 8,
                "h": 8,
                "count": 4,
                "warmup": 0,
            },
        )
        run_reply = _wait_for("res", "matte.run_chunk_shm")
        assert run_reply.reply_to == run_cmd.id
        assert run_reply.payload.get("started") is True

        assert loop_started.wait(timeout=15.0), (
            f"fake loop never started; stderr={stderr_lines[-5:]}"
        )

        _send("matte.cancel", {})
        cancel_reply = _wait_for("res", "matte.cancel")
        assert cancel_reply.payload.get("cancelled") is True

        done = _wait_for("evt", "matte.done")
        assert done.payload.get("cancelled") is True

        _send("sys.heartbeat", {})
        pong = _wait_for("res", "sys.heartbeat")
        assert pong.payload.get("ok") is True and pong.payload.get("pid") == worker_pid

        proc.stdin.close()
        rc = proc.wait(timeout=15.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


def test_plan_shm_frame_count_caps_huge_crop_and_preserves_ultra_fit() -> None:
    # Huge crop: 4000x3000 -> per-frame in+out = 48,000,000 B, seed = 12,000,000 B.
    capped = plan_shm_frame_count(4000, 3000, 48)
    assert 1 <= capped < 48
    assert capped == (MAX_SHM_CHUNK_BYTES - 4000 * 3000) // (4000 * 3000 * 4)
    seed_bytes = 4000 * 3000
    assert seed_bytes + capped * (4000 * 3000 * 3 + 4000 * 3000) <= MAX_SHM_CHUNK_BYTES
    # Ultra tier (~2.07 MP): desired 48 fits unadapted under the 512 MiB cap.
    assert plan_shm_frame_count(1440, 1438, 48) == 48
    # Odd dimensions: 1921x1081 still obeys in+out+seed <= MAX_SHM_CHUNK_BYTES.
    odd_cap = plan_shm_frame_count(1921, 1081, 128)
    assert odd_cap >= 1
    assert (1921 * 1081) + odd_cap * (1921 * 1081 * 4) <= MAX_SHM_CHUNK_BYTES
    # When max_bytes is smaller than a single frame, still returns 1 cleanly.
    assert plan_shm_frame_count(1920, 1080, 32, max_bytes=1024) == 1
    # Single-frame desire is always honoured.
    assert plan_shm_frame_count(4000, 3000, 1) == 1
    with pytest.raises(BadInputError):
        plan_shm_frame_count(0, 100, 48)
    with pytest.raises(BadInputError):
        plan_shm_frame_count(100, 0, 48)
    with pytest.raises(BadInputError):
        plan_shm_frame_count(100, 100, 0)


_GPU_CANCEL_BEFORE_DISPATCH_SNIPPET = """
import sys
import time

from stridit.workers.gpu import GpuWorker

gw = GpuWorker()
gw._matting._matter = object()
gw._matting._guard = object()


def slow_ping(_msg):
    sys.stderr.write("BLOCKING_HANDLER\\n")
    sys.stderr.flush()
    time.sleep(0.25)
    return {"ok": True}


def fake_sync(cmd, *, clear_cancel=True):
    if clear_cancel:
        gw._matting._cancel_event.clear()
    cancelled = bool(gw._matting._cancel_event.is_set())
    gw.emit_event(
        "matte.done",
        {
            "out_shm": cmd.out_shm,
            "count": 0 if cancelled else cmd.count,
            "cancelled": cancelled,
            "med_ms": 0.0,
            "p95_ms": 0.0,
            "peak_vram_bytes": 0,
            "nvml_used_bytes": 0,
        },
    )


gw.register("test.block", slow_ping)
gw._matting._run_chunk_shm_sync = fake_sync
raise SystemExit(gw.run())
"""


def test_gpu_worker_cancel_before_dispatch_and_shutdown_drops_queued() -> None:
    """Cancel arriving while matte.run_chunk_shm is queued is never cleared on dispatch,
    and sys.shutdown exits cleanly without executing trailing queued commands."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    proc = subprocess.Popen(
        [sys.executable, "-c", _GPU_CANCEL_BEFORE_DISPATCH_SNIPPET],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    inbox: queue.Queue[Message] = queue.Queue()
    blocked_started = threading.Event()

    def _reader() -> None:
        while True:
            try:
                msg = read_message(proc.stdout)  # type: ignore[arg-type]
            except Exception:
                return
            if msg is None:
                return
            inbox.put(msg)

    def _stderr_reader() -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            if "BLOCKING_HANDLER" in raw.decode("utf-8", errors="replace"):
                blocked_started.set()

    threading.Thread(target=_reader, daemon=True).start()
    threading.Thread(target=_stderr_reader, daemon=True).start()

    def _send(name: str, payload: dict[str, Any]) -> Message:
        cmd = make_command(name, payload)
        write_message(proc.stdin, cmd)  # type: ignore[arg-type]
        return cmd

    def _wait_for(kind: str, name: str, timeout_s: float = 15.0) -> Message:
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            assert remaining > 0, f"timed out waiting {kind}/{name}"
            msg = inbox.get(timeout=remaining)
            if msg.kind == kind and msg.name == name:
                return msg

    try:
        _send("test.block", {})
        assert blocked_started.wait(timeout=15.0)
        # Queue matte.run_chunk_shm and immediately cancel it BEFORE main thread pops it.
        _send(
            "matte.run_chunk_shm",
            {
                "in_shm": "in",
                "seed_shm": "seed",
                "out_shm": "out",
                "w": 8,
                "h": 8,
                "count": 4,
                "warmup": 0,
            },
        )
        _send("matte.cancel", {})
        cancel_reply = _wait_for("res", "matte.cancel")
        assert cancel_reply.payload.get("cancelled") is True

        done = _wait_for("evt", "matte.done")
        assert done.payload.get("cancelled") is True
        assert done.payload.get("count") == 0

        # Queue another command then immediately sys.shutdown -> exits 0 promptly.
        _send("sys.shutdown", {})
        sd = _wait_for("res", "sys.shutdown")
        assert sd.payload.get("ok") is True
        assert proc.wait(timeout=15.0) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


def test_mask_store_concurrent_rlock_safety(tmp_path: Path) -> None:
    """Concurrent alpha/crop_alpha/delete/clear calls on MaskStore stay thread-safe."""
    import numpy as np

    from stridit.pipeline.mask_store import CropAlphaEntry, MaskStore

    store = MaskStore(tmp_path / "sess", width=16, height=16)
    alpha = np.full((16, 16), 128, dtype=np.uint8)
    crop_entry = CropAlphaEntry(
        alpha_u8=np.full((8, 8), 200, dtype=np.uint8),
        crop_box=(0, 0, 8, 8),
        full_w=16,
        full_h=16,
    )
    errors: list[BaseException] = []

    def _writer() -> None:
        try:
            for i in range(25):
                f = i % 6
                store.put_alpha(f, alpha)
                store.put_crop_alphas_batch({f: crop_entry})
                if i % 5 == 0:
                    store.delete_frames_batch((f,))
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for i in range(40):
                f = i % 6
                _ = store.has_alpha(f)
                _ = store.get_alpha(f)
                _ = store.has_crop_alpha(f)
                _ = store.get_crop_alpha(f)
                _ = store.disk_usage_bytes()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert errors == []
    store.clear_alpha()
    assert store.has_alpha(0) is False


def test_true_luma_mean_zero_alloc_exactness() -> None:
    """Run in subprocess so the main unit-test process never imports torch."""
    code = (
        "import torch\n"
        "from stridit.workers.tracker import _SAM2_IMG_MEAN, _SAM2_IMG_STD, _true_luma_mean\n"
        "mean = torch.tensor(_SAM2_IMG_MEAN, dtype=torch.float32)[:, None, None]\n"
        "std = torch.tensor(_SAM2_IMG_STD, dtype=torch.float32)[:, None, None]\n"
        "black_norm = (torch.zeros((3, 16, 16), dtype=torch.float32) - mean) / std\n"
        "white_norm = (torch.ones((3, 16, 16), dtype=torch.float32) - mean) / std\n"
        "assert abs(_true_luma_mean(black_norm) - 0.0) < 1e-4\n"
        "assert abs(_true_luma_mean(white_norm) - 255.0) < 1e-4\n"
        "raw = torch.rand((3, 32, 32), dtype=torch.float32)\n"
        "norm = (raw - mean) / std\n"
        "assert abs(_true_luma_mean(norm) - float(raw.mean().item()) * 255.0) < 1e-3\n"
    )
    src_dir = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_vram_guard_nvml_init_called_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from stridit.workers import vram_guard

    init_calls = 0

    def _init() -> None:
        nonlocal init_calls
        init_calls += 1

    fake_pynvml = types.SimpleNamespace(
        nvmlInit=_init,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _i: object(),
        nvmlDeviceGetMemoryInfo=lambda _h: types.SimpleNamespace(total=4000, used=1000, free=3000),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    monkeypatch.setattr(vram_guard, "_NVML_INITIALIZED", False)

    assert vram_guard._query_nvml_bytes(0) == (4000, 1000, 3000)
    assert vram_guard._query_nvml_bytes(0) == (4000, 1000, 3000)
    assert vram_guard._query_nvml_bytes(0) == (4000, 1000, 3000)
    assert init_calls == 1


def test_tracker_open_segment_shm_multibatch_ingestion() -> None:
    """Run in subprocess so the main unit-test process never imports torch."""
    code = (
        "import os, sys, types, numpy as np, torch\n"
        "try:\n"
        "    import sam2.sam2_video_predictor  # noqa: F401\n"
        "except ImportError:\n"
        "    sam2_pkg = types.ModuleType('sam2')\n"
        "    sam2_vp_mod = types.ModuleType('sam2.sam2_video_predictor')\n"
        "    sam2_vp_mod.load_video_frames = lambda **_kw: None\n"
        "    sam2_pkg.sam2_video_predictor = sam2_vp_mod\n"
        "    sys.modules['sam2'] = sam2_pkg\n"
        "    sys.modules['sam2.sam2_video_predictor'] = sam2_vp_mod\n"
        "from stridit.core.protocol import make_command\n"
        "from stridit.core.shm import ShmChunkBuffer\n"
        "from stridit.workers.tracker import TrackerWorker\n"
        "from stridit.workers.vram_guard import VramGuard\n"
        "worker = TrackerWorker()\n"
        "captured = {}\n"
        "class _FakePredictor:\n"
        "    image_size = 16\n"
        "    def init_state(self, *, video_path, offload_video_to_cpu):\n"
        "        from sam2 import sam2_video_predictor as sam2_vp\n"
        "        imgs, h, w = sam2_vp.load_video_frames(video_path=video_path)\n"
        "        captured['images'] = imgs\n"
        "        captured['hw'] = (h, w)\n"
        "        captured['offload'] = offload_video_to_cpu\n"
        "        return {'images': imgs, 'num_frames': len(imgs)}\n"
        "worker._predictor = _FakePredictor()\n"
        "worker._guard = VramGuard()\n"
        "worker._guard.release_cache = lambda: None\n"
        "w, h = 16, 16\n"
        "shm_name = f'vmt_test_seg_{os.getpid()}'\n"
        "with ShmChunkBuffer(shm_name, 2 * h * w * 3, create=True) as buf:\n"
        "    view = np.ndarray((2, h, w, 3), dtype=np.uint8, buffer=buf.buf)\n"
        "    view[0] = 0; view[1] = 255\n"
        "    r1 = worker._handle_open_segment_shm(make_command('track.open_segment_shm', {\n"
        "        'shm_name': buf.name, 'start': 10, 'count': 2, 'total_count': 3,\n"
        "        'frame_offset': 0, 'w': w, 'h': h, 'finalize': False}))\n"
        "    assert r1['finalized'] is False\n"
        "    view[0] = 128\n"
        "    r2 = worker._handle_open_segment_shm(make_command('track.open_segment_shm', {\n"
        "        'shm_name': buf.name, 'start': 10, 'count': 1, 'total_count': 3,\n"
        "        'frame_offset': 2, 'w': w, 'h': h, 'finalize': True}))\n"
        "    assert r2['finalized'] is True\n"
        "imgs = captured['images']\n"
        "assert len(imgs) == 3 and tuple(imgs.shape) == (3, 3, 16, 16)\n"
        "f0 = imgs[0]\n"
        "assert isinstance(f0, torch.Tensor) and tuple(f0.shape) == (3, 16, 16)\n"
        "assert f0.dtype == torch.float32\n"
        "assert imgs._frames.dtype == np.uint8\n"
        "assert captured['hw'] == (16, 16)\n"
        "assert worker._seg_start == 10 and worker._seg_count == 3\n"
    )
    src_dir = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) + (os.pathsep + existing if existing else "")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
