"""Unified PyInstaller frozen launcher for UI and worker roles.

Lives outside ``src/stridit/app/`` so the UI package remains 100% free of
``stridit.workers``, ``torch``, ``sam2``, ``edgetam``, and ``matanyone_e``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from stridit.core.identity import APP_NAME, APP_VERSION, DATA_DIR_ENV_VAR
from stridit.core.paths import resolve_portable_data_root


def _sweep_portable_tmp(tmp_dir: Path) -> None:
    """Best-effort cleanup of stale files/folders inside portable ``tmp/``."""
    try:
        for entry in list(tmp_dir.iterdir()):
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                continue
    except OSError:
        pass


def _apply_portable_env() -> None:
    """Propagate ``portable.json`` data root and temp dir before any worker spawns."""
    if os.environ.get(DATA_DIR_ENV_VAR, "").strip():
        return
    portable = resolve_portable_data_root()
    if portable is None:
        return
    os.environ[DATA_DIR_ENV_VAR] = str(portable)
    tmp_dir = portable / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _sweep_portable_tmp(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)


def _write_json(path: Path | None, data: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_smoke_launch(report_path: Path | None) -> int:
    t0 = time.perf_counter()
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from stridit.app.main_window import MainWindow, apply_dark_palette, load_app_icon
    from stridit.core.config import load_config
    from stridit.core.logging_setup import configure_logging, shutdown_logging

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.executable])
    app.setApplicationName(APP_NAME)
    icon = load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    apply_dark_palette(app)

    cfg = load_config()
    configure_logging(cfg)
    try:
        window = MainWindow(config=cfg, show_error_dialogs=False)
        window.show()
        startup_s = time.perf_counter() - t0
        torch_loaded = "torch" in sys.modules
        workers_loaded = any(
            m == "stridit.workers" or m.startswith("stridit.workers.") for m in sys.modules
        )
        QTimer.singleShot(150, window.close)
        rc = app.exec()
    finally:
        shutdown_logging()

    report = {
        "ok": rc == 0 and not torch_loaded and not workers_loaded,
        "frozen": bool(getattr(sys, "frozen", False)),
        "pid": os.getpid(),
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "startup_s": round(startup_s, 4),
        "torch_loaded": torch_loaded,
        "workers_loaded": workers_loaded,
        "exit_code": rc,
    }
    _write_json(report_path, report)
    return 0 if report["ok"] else 1


def _run_smoke_gpu(
    clip_path: Path,
    num_frames: int,
    out_dir: Path,
    report_path: Path | None,
    prompt_x: float | None,
    prompt_y: float | None,
) -> int:
    import numpy as np
    import pynvml  # type: ignore[import-untyped]

    from stridit.core.identity import shm_block_name
    from stridit.core.ipc_schemas import MatteRunChunkShmCmd, MediaCropChunkShmCmd
    from stridit.core.protocol import Message
    from stridit.core.shm import (
        FrameDescriptor,
        ShmChunkBuffer,
        ShmSenderChannel,
        plan_shm_frame_count,
        read_shm_frame,
    )
    from stridit.core.supervisor import WorkerSupervisor, build_worker_command
    from stridit.pipeline.fidelity import verify_fidelity
    from stridit.pipeline.matting import (
        blend_overlap_alpha,
        paste_alpha_to_full_frame,
        plan_matting_chunks,
        prepare_first_mask_crop,
        prepare_seed_alpha_crop,
    )
    from stridit.pipeline.presets import select_export_frame_rate

    vram_cap_bytes = int(3.2 * (1024**3))
    work_dir = out_dir / "work"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    export_path = out_dir / "frozen_c1_matte.mov"
    if export_path.exists():
        export_path.unlink()

    pynvml.nvmlInit()
    nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    peak_nvml_bytes = 0
    stop_poll = threading.Event()

    def _poll_nvml() -> None:
        nonlocal peak_nvml_bytes
        while not stop_poll.is_set():
            try:
                used = int(pynvml.nvmlDeviceGetMemoryInfo(nvml_handle).used)
                if used > peak_nvml_bytes:
                    peak_nvml_bytes = used
            except Exception:
                pass
            stop_poll.wait(0.1)

    poll_thread = threading.Thread(target=_poll_nvml, daemon=True)
    poll_thread.start()

    track_done = threading.Event()
    track_err: dict[str, Any] = {}
    matte_done = threading.Event()
    matte_err: dict[str, Any] = {}
    tracked_masks: dict[int, np.ndarray[Any, np.dtype[np.uint8]]] = {}
    mask_lock = threading.Lock()
    active_sup: list[WorkerSupervisor] = []

    def _on_event(role: str, msg: Message) -> None:
        if role == "gpu":
            if msg.name == "track.mask":
                desc = FrameDescriptor.from_dict(msg.payload["mask"])
                raw = read_shm_frame(desc)
                if active_sup:
                    active_sup[0].send_command("gpu", "shm.ack", {"shm": desc.shm})
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((desc.h, desc.w)).copy()
                with mask_lock:
                    tracked_masks[int(msg.payload["frame"])] = arr
            elif msg.name == "track.done":
                track_done.set()
            elif msg.name == "track.error":
                track_err.update(msg.payload)
                track_done.set()
            elif msg.name == "matte.done":
                matte_done.set()
            elif msg.name == "matte.error":
                matte_err.update(msg.payload)
                matte_done.set()

    t_total = time.perf_counter()
    worker_pids: dict[str, int | None] = {}
    try:
        with WorkerSupervisor(on_event=_on_event) as sup:
            active_sup.append(sup)
            sup.start_worker("media", handshake_timeout=15.0)
            worker_pids["media"] = sup.get_pid("media")

            info = (
                sup.send_command("media", "media.open", {"path": str(clip_path)})
                .result(timeout=30.0)
                .payload
            )
            src_w = int(info["display_w"])
            src_h = int(info["display_h"])
            total_frames = min(num_frames, int(info["frame_count"]))

            # Export proxy segment
            seg_dir = work_dir / "seg_0"
            sup.send_command(
                "media",
                "media.proxy_segment",
                {"start": 0, "count": total_frames, "dir": str(seg_dir)},
            ).result(timeout=60.0)

            # Unified persistent GPU worker (CR-10 / D-07: single model loaded at a time)
            t_track = time.perf_counter()
            sup.start_worker("gpu", handshake_timeout=30.0)
            worker_pids["gpu"] = sup.get_pid("gpu")
            sup.send_command("gpu", "track.load", {"session_id": "m6ftrk"}).result(timeout=120.0)
            open_seg = (
                sup.send_command(
                    "gpu",
                    "track.open_segment",
                    {"dir": str(seg_dir), "start": 0, "count": total_frames},
                )
                .result(timeout=60.0)
                .payload
            )
            proxy_w = int(open_seg["w"])
            proxy_h = int(open_seg["h"])

            px = (
                float(prompt_x) * (proxy_w / float(src_w))
                if prompt_x is not None
                else proxy_w * 0.5
            )
            py = (
                float(prompt_y) * (proxy_h / float(src_h))
                if prompt_y is not None
                else proxy_h * 0.5
            )
            p_res = (
                sup.send_command(
                    "gpu",
                    "track.prompt",
                    {"frame": 0, "points": [{"x": px, "y": py, "label": 1}]},
                )
                .result(timeout=30.0)
                .payload
            )
            p_desc = FrameDescriptor.from_dict(p_res["mask"])
            p_raw = read_shm_frame(p_desc)
            sup.send_command("gpu", "shm.ack", {"shm": p_desc.shm}).result(timeout=5.0)
            tracked_masks[0] = (
                np.frombuffer(p_raw, dtype=np.uint8).reshape((p_desc.h, p_desc.w)).copy()
            )

            track_done.clear()
            sup.send_command(
                "gpu",
                "track.propagate",
                {"from": 0, "to": total_frames - 1, "direction": "forward"},
            ).result(timeout=15.0)
            if not track_done.wait(timeout=180.0):
                raise RuntimeError("Tracker propagation timed out")
            if track_err:
                raise RuntimeError(f"Tracker error: {track_err}")
            sup.send_command("gpu", "track.close_segment", {}).result(timeout=10.0)
            track_s = time.perf_counter() - t_track

            # Plan matting chunks with dynamic 512 MiB SHM cap
            plans = plan_matting_chunks(
                0,
                total_frames - 1,
                tracked_masks.get,
                proxy_w,
                proxy_h,
                src_w,
                src_h,
                budget_mp=0.42,
                chunk_length=32,
            )
            worst = max(
                (c for c in plans if not c.empty and c.crop_box is not None),
                key=lambda c: c.matte_w * c.matte_h,
                default=None,
            )
            if worst is not None:
                capped = plan_shm_frame_count(worst.matte_w, worst.matte_h, 32)
                if capped < 32:
                    plans = plan_matting_chunks(
                        0,
                        total_frames - 1,
                        tracked_masks.get,
                        proxy_w,
                        proxy_h,
                        src_w,
                        src_h,
                        budget_mp=0.42,
                        chunk_length=capped,
                    )

            # Matting on the SAME persistent GPU worker (CR-10 in-place EdgeTAM unload)
            t_matte = time.perf_counter()
            sup.send_command("gpu", "matte.load", {"budget_mp": 0.42}).result(timeout=120.0)

            full_alphas: dict[int, np.ndarray[Any, np.dtype[np.uint8]]] = {}
            for cidx, plan in enumerate(plans):
                if plan.empty or plan.crop_box is None:
                    for fidx in range(plan.start_frame, plan.end_frame + 1):
                        full_alphas[fidx] = paste_alpha_to_full_frame(None, None, src_w, src_h)
                    continue

                if plan.overlap_prev > 0 and plan.seed_frame in full_alphas:
                    seed = prepare_seed_alpha_crop(
                        full_alphas[plan.seed_frame], plan.crop_box, plan.matte_w, plan.matte_h
                    )
                else:
                    seed = prepare_first_mask_crop(
                        tracked_masks[plan.seed_frame],
                        plan.crop_box,
                        plan.matte_w,
                        plan.matte_h,
                        src_w,
                        src_h,
                    )

                in_bytes = plan.count * plan.matte_w * plan.matte_h * 3
                seed_bytes = plan.matte_w * plan.matte_h
                out_bytes = plan.count * plan.matte_w * plan.matte_h
                with (
                    ShmChunkBuffer(
                        shm_block_name("m6fmat", f"mi{cidx}", plan.chunk_index),
                        in_bytes,
                        create=True,
                    ) as in_buf,
                    ShmChunkBuffer(
                        shm_block_name("m6fmat", f"ms{cidx}", plan.chunk_index),
                        seed_bytes,
                        create=True,
                    ) as seed_buf,
                    ShmChunkBuffer(
                        shm_block_name("m6fmat", f"mo{cidx}", plan.chunk_index),
                        out_bytes,
                        create=True,
                    ) as out_buf,
                ):
                    np.ndarray((plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=seed_buf.buf)[
                        :
                    ] = seed
                    sup.send_command(
                        "media",
                        "media.crop_chunk_shm",
                        MediaCropChunkShmCmd(
                            start=plan.start_frame,
                            count=plan.count,
                            box=(
                                plan.crop_box.x0,
                                plan.crop_box.y0,
                                plan.crop_box.x1,
                                plan.crop_box.y1,
                            ),
                            out_w=plan.matte_w,
                            out_h=plan.matte_h,
                            shm_name=in_buf.name,
                        ).to_dict(),
                    ).result(timeout=180.0)

                    matte_done.clear()
                    matte_err.clear()
                    sup.send_command(
                        "gpu",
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
                    ).result(timeout=15.0)
                    if not matte_done.wait(timeout=180.0):
                        raise RuntimeError("Matting chunk timed out")
                    if matte_err:
                        raise RuntimeError(f"Matting error: {matte_err}")

                    out_view = np.ndarray(
                        (plan.count, plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=out_buf.buf
                    )
                    for local_i in range(plan.count):
                        g_idx = plan.start_frame + local_i
                        pasted = paste_alpha_to_full_frame(
                            np.ascontiguousarray(out_view[local_i], dtype=np.uint8),
                            plan.crop_box,
                            src_w,
                            src_h,
                        )
                        if local_i < plan.overlap_prev and g_idx in full_alphas:
                            pasted = blend_overlap_alpha(
                                full_alphas[g_idx], pasted, local_i, plan.overlap_prev
                            )
                        full_alphas[g_idx] = pasted

            matte_s = time.perf_counter() - t_matte
            sup.stop_worker("gpu")

            # Export ProRes 422 HQ gray
            t_exp = time.perf_counter()
            sup.start_worker("export", handshake_timeout=15.0)
            worker_pids["export"] = sup.get_pid("export")
            fps_num, fps_den = select_export_frame_rate(info)
            sup.send_command(
                "export",
                "export.start",
                {
                    "mode": "matte",
                    "preset": "prores422hq_gray",
                    "dest": str(export_path),
                    "w": src_w,
                    "h": src_h,
                    "fps_num": fps_num,
                    "fps_den": fps_den,
                    "frame_count": total_frames,
                    "session_id": "m6fexp",
                    "overwrite": True,
                },
            ).result(timeout=30.0)

            with ShmSenderChannel("m6fexp", "app") as sender:
                for fidx in range(total_frames):
                    desc = sender.send_frame(
                        full_alphas[fidx].tobytes(), w=src_w, h=src_h, fmt="gray8"
                    )
                    sup.send_command(
                        "export",
                        "export.frame",
                        {"index": fidx, "frame": desc.to_dict()},
                    ).result(timeout=15.0)
                    sender.ack(desc.shm)

            sup.send_command("export", "export.finish", {}).result(timeout=60.0)
            export_s = time.perf_counter() - t_exp
            sup.stop_worker("export")
            sup.stop_worker("media")

            still_running = [r for r in ("media", "gpu", "export") if sup.is_running(r)]

        fidelity = verify_fidelity(
            info,
            export_path,
            expected_frame_count=total_frames,
        )
        semi_counts = [int(np.count_nonzero((a > 0) & (a < 255))) for a in full_alphas.values()]
        total_s = time.perf_counter() - t_total
        report = {
            "ok": (
                fidelity.passed
                and peak_nvml_bytes <= vram_cap_bytes
                and not still_running
                and min(semi_counts) > 0
            ),
            "frozen": bool(getattr(sys, "frozen", False)),
            "worker_cmd_sample": build_worker_command("gpu"),
            "worker_pids": worker_pids,
            "still_running_workers": still_running,
            "frames": total_frames,
            "track_s": round(track_s, 3),
            "matte_s": round(matte_s, 3),
            "export_s": round(export_s, 3),
            "total_s": round(total_s, 3),
            "peak_nvml_mb": round(peak_nvml_bytes / (1024**2), 1),
            "vram_cap_mb": round(vram_cap_bytes / (1024**2), 1),
            "fidelity_ok": fidelity.passed,
            "fidelity_mismatches": list(fidelity.mismatches),
            "min_semi_transparent_px": min(semi_counts) if semi_counts else 0,
            "export_path": str(export_path),
        }
        _write_json(report_path, report)
        return 0 if report["ok"] else 1
    finally:
        stop_poll.set()
        poll_thread.join(timeout=1.0)
        pynvml.nvmlShutdown()
        shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("QT_MEDIA_BACKEND", "windows")
    if os.name == "nt":
        try:
            import ctypes

            from stridit.core.identity import APP_USER_MODEL_ID

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
    _apply_portable_env()
    args = list(sys.argv[1:] if argv is None else argv)

    if len(args) >= 2 and args[0] == "--worker-role":
        try:
            from stridit.workers.__main__ import main as worker_main

            return worker_main([args[1]])
        except Exception:
            import traceback

            traceback.print_exc(file=sys.stderr)
            return 1

    if args and args[0] == "--version":
        sys.stdout.write(f"{APP_NAME} {APP_VERSION}\n")
        return 0

    if args and args[0] == "--smoke-launch":
        parser = argparse.ArgumentParser()
        parser.add_argument("--report", type=Path, default=None)
        parsed = parser.parse_args(args[1:])
        return _run_smoke_launch(parsed.report)

    if args and args[0] == "--smoke-gpu":
        parser = argparse.ArgumentParser()
        parser.add_argument("--clip", type=Path, required=True)
        parser.add_argument("--frames", type=int, default=24)
        parser.add_argument("--out-dir", type=Path, required=True)
        parser.add_argument("--report", type=Path, default=None)
        parser.add_argument("--prompt-x", type=float, default=None)
        parser.add_argument("--prompt-y", type=float, default=None)
        parsed = parser.parse_args(args[1:])
        try:
            return _run_smoke_gpu(
                parsed.clip,
                parsed.frames,
                parsed.out_dir,
                parsed.report,
                parsed.prompt_x,
                parsed.prompt_y,
            )
        except Exception as exc:
            _write_json(parsed.report, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            sys.stderr.write(f"smoke-gpu failed: {type(exc).__name__}: {exc}\n")
            return 1

    from stridit.app.__main__ import main as app_main

    return app_main([sys.executable, *args])


if __name__ == "__main__":
    raise SystemExit(main())
