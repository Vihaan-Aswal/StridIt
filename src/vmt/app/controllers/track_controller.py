"""EdgeTAM tracker loading, interactive prompting, and segmented propagation (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from vmt.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from vmt.core.jobs import JobContext
from vmt.core.shm import FrameDescriptor, ShmSenderChannel, read_shm_frame
from vmt.core.workspace import SessionHandle
from vmt.pipeline.segments import (
    SegmentPlan,
    compute_correction_span,
    plan_segments,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from vmt.app.main_window import MainWindow


class TrackController:
    """EdgeTAM tracker loading, interactive prompting, and segmented propagation (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _ensure_tracker_loaded(self, session: SessionHandle) -> None:
        with self._win._tracker_load_lock:
            if self._win._tracker_loaded and self._win.supervisor.is_running("tracker"):
                return
            # D-07: stop matting GPU worker before starting tracker
            if self._win.supervisor.is_running("matting"):
                self._win._status_msg_sig.emit("JOBS: Stopping matting worker (D-07)...")
                self._win.supervisor.stop_worker("matting", timeout=2.0)
                self._win._matting_loaded = False
            self._win._tracker_loaded = False
            self._win._loaded_tracker_seg = None
            self._win._status_msg_sig.emit("JOBS: Loading EdgeTAM model (first run)...")
            if not self._win.supervisor.is_running("tracker"):
                self._win.supervisor.start_worker("tracker", handshake_timeout=30.0)
            self._win.supervisor.send_command(
                "tracker",
                "track.load",
                {"vram_cap_gb": self._win.config.vram_cap_gb, "session_id": session.session_id},
            ).result(timeout=90.0)
            self._win._tracker_loaded = True

    def _run_prompt_async(self, frame_idx: int) -> None:
        if (
            self._win.current_source_info is None
            or self._win._active_session is None
            or self._win._mask_store is None
        ):
            return
        session = self._win._active_session
        store = self._win._mask_store
        pts_init, box_init = self._win._frame_prompts.get(frame_idx, ([], None))
        if not pts_init and box_init is None:
            return

        with self._win._prompt_lock:
            if self._win._prompt_inflight:
                self._win._pending_prompt_frame = frame_idx
                return
            self._win._prompt_inflight = True
            self._win._pending_prompt_frame = None

        def _worker_prompt() -> None:
            target_frame: int | None = frame_idx
            try:
                while target_frame is not None:
                    if self._win._cleaned_up or self._win._active_session is not session:
                        break
                    try:
                        pts, box = self._win._frame_prompts.get(target_frame, ([], None))
                        if pts or box is not None:
                            self._win._ensure_tracker_loaded(session)
                            seg = self._win._loaded_tracker_seg
                            if seg != (target_frame, 1):
                                seg_dir = session.session_dir / f"track_prompt_{target_frame}"
                                self._win._status_msg_sig.emit("JOBS: Preparing frame...")
                                self._win.supervisor.send_command(
                                    "media",
                                    "media.proxy_segment",
                                    {
                                        "start": target_frame,
                                        "count": 1,
                                        "dir": str(seg_dir),
                                    },
                                ).result(timeout=90.0)
                                self._win._status_msg_sig.emit("JOBS: Initializing tracker...")
                                self._win.supervisor.send_command(
                                    "tracker",
                                    "track.open_segment",
                                    {
                                        "dir": str(seg_dir),
                                        "start": target_frame,
                                        "count": 1,
                                    },
                                ).result(timeout=90.0)
                                self._win._loaded_tracker_seg = (target_frame, 1)

                            pts, box = self._win._frame_prompts.get(target_frame, ([], None))
                            if pts or box is not None:
                                self._win._status_msg_sig.emit("JOBS: Computing mask...")
                                reset_logits = target_frame in self._win._prompt_reset_frames
                                self._win._prompt_reset_frames.discard(target_frame)
                                payload: dict[str, Any] = {
                                    "frame": target_frame,
                                    "clear_old_points": True,
                                    "reset_frame_logits": reset_logits,
                                }
                                if pts:
                                    payload["points"] = [
                                        {"x": x, "y": y, "label": lbl} for x, y, lbl in pts
                                    ]
                                if box is not None:
                                    payload["box"] = [box[0], box[1], box[2], box[3]]

                                seed_arr = self._win._frame_seed_masks.get(target_frame)
                                if seed_arr is not None:
                                    with ShmSenderChannel(
                                        session.session_id, "prompt_seed"
                                    ) as seed_chan:
                                        s_desc = seed_chan.send_frame(
                                            seed_arr.tobytes(),
                                            w=seed_arr.shape[1],
                                            h=seed_arr.shape[0],
                                            fmt="gray8",
                                        )
                                        payload["seed_mask"] = s_desc.to_dict()
                                        res = self._win.supervisor.send_command(
                                            "tracker", "track.prompt", payload
                                        ).result(timeout=30.0)
                                        seed_chan.ack(s_desc.shm)
                                else:
                                    res = self._win.supervisor.send_command(
                                        "tracker", "track.prompt", payload
                                    ).result(timeout=30.0)
                                desc = FrameDescriptor.from_dict(res.payload["mask"])
                                raw = read_shm_frame(desc)
                                self._win.supervisor.send_command(
                                    "tracker", "shm.ack", {"shm": desc.shm}
                                )
                                mask_u8 = (
                                    np.frombuffer(raw, dtype=np.uint8)
                                    .reshape((desc.h, desc.w))
                                    .copy()
                                )
                                self._win._prompt_mask_sig.emit(target_frame, mask_u8)
                                self._win._status_msg_sig.emit("JOBS: idle")
                                store.put_mask(target_frame, mask_u8, key_flag="locked", force=True)
                    except VmtError as exc:
                        self._win._prompt_failed_sig.emit(format_error_for_user(exc))
                    except Exception as exc:
                        self._win._prompt_failed_sig.emit(
                            format_error_for_user(exception_to_vmt_error(exc))
                        )

                    with self._win._prompt_lock:
                        if (
                            self._win._pending_prompt_frame is not None
                            and not self._win._cleaned_up
                            and self._win._active_session is session
                        ):
                            target_frame = self._win._pending_prompt_frame
                            self._win._pending_prompt_frame = None
                        else:
                            target_frame = None
            finally:
                with self._win._prompt_lock:
                    self._win._prompt_inflight = False
                    self._win._pending_prompt_frame = None

        threading.Thread(target=_worker_prompt, name="vmt-prompt", daemon=True).start()

    def start_tracking(
        self,
        mode: Literal["smart", "forward", "backward", "range", "full", "span"] = "smart",
    ) -> str:
        """Run segmented EdgeTAM propagation on ``JobManager`` (M3-11, M4-02, FR-T02, FR-T03)."""
        if not self._win.hardware.ai_ready:
            self._win._show_error(
                "AI Unavailable", self._win.ai_disabled_reason or "GPU unavailable."
            )
            return ""
        if (
            self._win.current_source_info is None
            or self._win._active_session is None
            or self._win._mask_store is None
        ):
            raise RuntimeError("No open clip session for tracking")

        info = dict(self._win.current_source_info)
        store = self._win._mask_store
        total_frames = int(info["frame_count"])
        cur = self._win.playback.current_frame
        has_io_range = self._win.in_frame is not None or self._win.out_frame is not None
        write_lo, write_hi = (
            (0, total_frames - 1) if mode == "full" else self._win._active_range_bounds()
        )
        if write_hi < write_lo:
            return ""

        if mode == "forward":
            target_lo = max(write_lo, cur) if write_lo <= cur <= write_hi else write_lo
            target_hi = write_hi
        elif mode == "backward":
            target_lo = write_lo
            target_hi = min(write_hi, cur) if write_lo <= cur <= write_hi else write_hi
        else:
            target_lo, target_hi = write_lo, write_hi

        def _has_seed(fidx: int) -> bool:
            if fidx < 0 or fidx >= total_frames:
                return False
            pts_f, box_f = self._win._frame_prompts.get(fidx, ([], None))
            if pts_f or box_f is not None:
                return True
            m = store.get_mask(fidx)
            return m is not None and int(np.count_nonzero(m)) > 0

        anchor_f: int | None = None
        if write_lo <= cur <= write_hi:
            if _has_seed(cur):
                anchor_f = cur
            else:
                candidates = [f for f in range(target_lo, target_hi + 1) if _has_seed(f)]
                if candidates:
                    anchor_f = min(candidates, key=lambda f: abs(f - cur))
                else:
                    adj = [b for b in (write_lo - 1, write_hi + 1) if _has_seed(b)]
                    if mode == "forward" and (write_lo - 1) in adj:
                        anchor_f = write_lo - 1
                    elif mode == "backward" and (write_hi + 1) in adj:
                        anchor_f = write_hi + 1
                    elif adj:
                        anchor_f = min(adj, key=lambda b: (abs(b - cur), b))
                    else:
                        self._win._show_error(
                            "No Prompts",
                            "Add at least one prompt point, box, or mask before tracking.",
                        )
                        return ""
        else:
            if (cur == write_lo - 1 or cur == write_hi + 1) and _has_seed(cur):
                anchor_f = cur
            else:
                candidates = [f for f in range(target_lo, target_hi + 1) if _has_seed(f)]
                if candidates:
                    anchor_f = min(candidates, key=lambda f: abs(f - cur))
                elif has_io_range:
                    self._win._show_error(
                        "Playhead Outside Range",
                        f"Playhead (frame {cur}) is outside active Range "
                        f"{write_lo}–{write_hi}. Move inside the range or click Clear Range.",
                    )
                    return ""
                else:
                    self._win._show_error(
                        "No Prompts",
                        "Add at least one prompt point, box, or mask before tracking.",
                    )
                    return ""

        assert anchor_f is not None
        plan_lo = min(target_lo, anchor_f)
        plan_hi = max(target_hi, anchor_f)

        # M4-02: Bound span-limited re-propagation by other locked keyframes & scene cuts
        if mode in ("smart", "span", "forward", "backward"):
            locked_keys = [
                f
                for f, flag in store.list_states().items()
                if flag == "locked" and write_lo <= f <= write_hi
            ]
            if anchor_f < write_lo:
                span_dir = "forward"
            elif anchor_f > write_hi:
                span_dir = "backward"
            elif mode == "forward":
                span_dir = "forward"
            elif mode == "backward":
                span_dir = "backward"
            else:
                span_dir = "both"
            plan_lo, plan_hi = compute_correction_span(
                anchor_f,
                plan_lo,
                plan_hi,
                locked_frames=locked_keys,
                scene_cuts=self._win._scene_cuts,
                direction=span_dir,
            )

        eff_lo = max(write_lo, plan_lo)
        eff_hi = min(write_hi, plan_hi)
        if eff_hi < eff_lo:
            return ""

        segments = plan_segments(plan_lo, plan_hi, anchor_frame=anchor_f, max_segment_frames=300)
        steps = [(seg, anchor_f, (eff_lo, eff_hi)) for seg in segments]
        return self._win._launch_tracking_job(f"Track {mode}", steps, eff_hi - eff_lo + 1)

    def _launch_tracking_job(
        self,
        job_name: str,
        steps: list[tuple[SegmentPlan, int, tuple[int, int]]],
        total_display_frames: int,
    ) -> str:
        """Execute planned ``(SegmentPlan, anchor_frame, write_bounds)`` steps on ``JobManager``."""
        if self._win._active_session is None or self._win._mask_store is None or not steps:
            return ""
        session = self._win._active_session
        store = self._win._mask_store

        self._win._track_run_seq += 1
        run_id = self._win._track_run_seq
        self._win._active_track_run_id = run_id
        self._win._cancelling_track = False
        self._win._last_track_preview_t = 0.0

        self._win.tools_panel.set_tracking_active(True)
        self._win.export_progress_bar.setRange(0, max(1, total_display_frames))
        self._win.export_progress_bar.setValue(0)
        self._win.export_progress_bar.setVisible(True)
        self._win.cancel_job_btn.setText("Cancel")
        self._win.cancel_job_btn.setEnabled(True)
        self._win.cancel_job_btn.setVisible(True)
        self._win.jobs_label.setText("JOBS: Tracking (0%)")

        def _force_cancel() -> None:
            if self._win.supervisor.is_running("tracker"):
                with contextlib.suppress(Exception):
                    self._win.supervisor.send_command("tracker", "track.cancel", {}).result(
                        timeout=1.0
                    )
                if not self._win._track_done_event.wait(timeout=0.5):
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("tracker", timeout=0.5)
                    self._win._tracker_loaded = False
                    self._win._loaded_tracker_seg = None
                    self._win._track_done_event.set()

        def _run_track(ctx: JobContext) -> None:
            total_tracked = 0
            was_cancelled = False
            try:
                ctx.check_cancelled()
                self._win._ensure_tracker_loaded(session)
                ctx.check_cancelled()
                with ShmSenderChannel(session.session_id, "track_ho") as ho_chan:
                    for step_idx, (seg, anchor_f, write_bounds) in enumerate(steps):
                        ctx.check_cancelled()
                        self._win._active_track_write_bounds = write_bounds
                        seg_dir = session.session_dir / f"track_seg_{step_idx}_{seg.segment_index}"
                        self._win.supervisor.send_command(
                            "media",
                            "media.proxy_segment",
                            {"start": seg.start_frame, "count": seg.count, "dir": str(seg_dir)},
                        ).result(timeout=90.0)
                        ctx.check_cancelled()
                        self._win.supervisor.send_command(
                            "tracker",
                            "track.open_segment",
                            {"dir": str(seg_dir), "start": seg.start_frame, "count": seg.count},
                        ).result(timeout=90.0)
                        self._win._loaded_tracker_seg = (seg.start_frame, seg.count)
                        ctx.check_cancelled()

                        seed_frame = (
                            seg.handoff_from_frame
                            if seg.handoff_from_frame is not None
                            else anchor_f
                        )
                        ho_mask = store.get_mask(seed_frame)
                        if ho_mask is not None and int(np.count_nonzero(ho_mask)) > 0:
                            in_desc = ho_chan.send_frame(
                                ho_mask.tobytes(), w=store.width, h=store.height, fmt="gray8"
                            )
                            p_res = self._win.supervisor.send_command(
                                "tracker",
                                "track.prompt",
                                {"frame": seed_frame, "mask": in_desc.to_dict()},
                            ).result(timeout=30.0)
                            ho_chan.ack(in_desc.shm)
                        elif seg.handoff_from_frame is not None:
                            logger.warning(
                                "Stopping multi-segment track: empty handoff mask at frame %d",
                                seed_frame,
                            )
                            break
                        else:
                            pts, box = self._win._frame_prompts.get(seed_frame, ([], None))
                            if not pts and box is None:
                                logger.warning(
                                    "Skipping segment: no prompt or mask at seed frame %d",
                                    seed_frame,
                                )
                                break
                            payload: dict[str, Any] = {"frame": seed_frame}
                            if pts:
                                payload["points"] = [
                                    {"x": x, "y": y, "label": lbl} for x, y, lbl in pts
                                ]
                            if box is not None:
                                payload["box"] = [box[0], box[1], box[2], box[3]]
                            p_res = self._win.supervisor.send_command(
                                "tracker", "track.prompt", payload
                            ).result(timeout=30.0)
                        p_desc = FrameDescriptor.from_dict(p_res.payload["mask"])
                        _ = read_shm_frame(p_desc)
                        self._win.supervisor.send_command("tracker", "shm.ack", {"shm": p_desc.shm})
                        ctx.check_cancelled()

                        prop_from = seg.start_frame if seg.direction == "forward" else seg.end_frame
                        prop_to = seg.end_frame if seg.direction == "forward" else seg.start_frame
                        self._win._track_done_event.clear()
                        self._win._track_error_msg = None
                        self._win.supervisor.send_command(
                            "tracker",
                            "track.propagate",
                            {"from": prop_from, "to": prop_to, "direction": seg.direction},
                        ).result(timeout=5.0)

                        while not self._win._track_done_event.wait(timeout=0.05):
                            if ctx.cancelled:
                                with contextlib.suppress(Exception):
                                    self._win.supervisor.send_command(
                                        "tracker", "track.cancel", {}
                                    ).result(timeout=1.0)
                                if not self._win._track_done_event.wait(timeout=0.5):
                                    with contextlib.suppress(Exception):
                                        self._win.supervisor.stop_worker("tracker", timeout=0.5)
                                    self._win._tracker_loaded = False
                                was_cancelled = True
                                break

                        if self._win._track_error_msg:
                            raise RuntimeError(self._win._track_error_msg)
                        total_tracked += seg.count
                        if self._win.supervisor.is_running("tracker"):
                            with contextlib.suppress(Exception):
                                self._win.supervisor.send_command(
                                    "tracker", "track.close_segment", {}
                                ).result(timeout=5.0)
                        self._win._loaded_tracker_seg = None
                        if was_cancelled or ctx.cancelled:
                            was_cancelled = True
                            break
                self._win._active_track_write_bounds = None
                self._win._track_done_sig.emit(run_id, total_tracked, was_cancelled)
            except CancelledError:
                self._win._loaded_tracker_seg = None
                self._win._active_track_write_bounds = None
                if self._win.supervisor.is_running("tracker"):
                    with contextlib.suppress(Exception):
                        self._win.supervisor.send_command(
                            "tracker", "track.close_segment", {}
                        ).result(timeout=2.0)
                self._win._track_done_sig.emit(run_id, total_tracked, True)
                raise
            except VmtError as exc:
                self._win._loaded_tracker_seg = None
                self._win._active_track_write_bounds = None
                self._win._track_failed_sig.emit(
                    run_id, "Tracking Failed", format_error_for_user(exc)
                )
                raise
            except Exception as exc:
                self._win._loaded_tracker_seg = None
                self._win._active_track_write_bounds = None
                err = exception_to_vmt_error(exc)
                self._win._track_failed_sig.emit(
                    run_id, "Tracking Failed", format_error_for_user(err)
                )
                raise

        job_id = self._win.jobs.submit(
            job_name,
            _run_track,
            uses_gpu=True,
            on_force_cancel=_force_cancel,
        )
        self._win._active_job_id = job_id
        return job_id

    def _on_prompt_mask_ui(self, frame_idx: int, mask_obj: object) -> None:
        mask_u8: NDArray[np.uint8] = mask_obj  # type: ignore[assignment]
        self._win._strip_states[frame_idx] = "locked"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == frame_idx:
            self._win.viewer_panel.set_mask(mask_u8)

    def _on_track_mask_ui(
        self, run_id: int, frame_idx: int, mask_obj: object, area_px: int
    ) -> None:
        if run_id != self._win._active_track_run_id or self._win._cancelling_track:
            return
        if area_px <= 0:
            self._win._strip_states[frame_idx] = "lost"
        elif (
            self._win._mask_store is not None
            and self._win._mask_store.get_key_flag(frame_idx) == "locked"
        ):
            self._win._strip_states[frame_idx] = "locked"
        else:
            self._win._strip_states[frame_idx] = "ai"

        now = time.perf_counter()
        if now - self._win._last_track_preview_t >= 0.11:
            self._win._last_track_preview_t = now
            self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
            self._win.playback.set_current_frame(frame_idx, emit=False)
            self._win.timeline_bar.set_current_frame(frame_idx)
            self._win.media_bridge.request_frame(frame_idx)

    def _on_track_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        if run_id != self._win._active_track_run_id or self._win._cancelling_track:
            return
        self._win.export_progress_bar.setMaximum(max(1, total))
        self._win.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self._win.jobs_label.setText(f"JOBS: Tracking {pct}% · {eta_text}")

    def _on_track_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        if run_id != self._win._active_track_run_id:
            return
        self._win._active_track_run_id = None
        self._win._active_track_write_bounds = None
        self._win._cancelling_track = False
        self._win.tools_panel.set_tracking_active(False)
        self._win._reset_export_bar()
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.current_source_info is not None:
            self._win.media_bridge.request_frame(self._win.playback.current_frame)
        self._win.jobs_label.setText(
            "JOBS: Track cancelled" if cancelled else "JOBS: Tracking done"
        )

    def _on_track_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._win._active_track_run_id:
            return
        was_cancelling = self._win._cancelling_track
        self._win._active_track_run_id = None
        self._win._active_track_write_bounds = None
        self._win._cancelling_track = False
        self._win.tools_panel.set_tracking_active(False)
        self._win._reset_export_bar()
        if was_cancelling:
            self._win.jobs_label.setText("JOBS: Track cancelled")
            return
        self._win._show_error(title, message)
