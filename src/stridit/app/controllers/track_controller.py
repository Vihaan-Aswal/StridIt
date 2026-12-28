"""EdgeTAM tracker loading, interactive prompting, and segmented propagation (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from stridit.app.controllers.common import (
    active_obj_id as _win_active_obj_id,
)
from stridit.app.controllers.common import (
    await_cancellable_future,
)
from stridit.app.controllers.common import (
    win_layers as _win_layers_helper,
)
from stridit.app.controllers.job_state import UiJobState
from stridit.app.controllers.shell_builder import flush_track_mask_buffer
from stridit.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from stridit.core.identity import shm_block_name
from stridit.core.ipc_schemas import (
    MediaProxySegmentShmCmd,
    TrackLoadCmd,
    TrackOpenSegmentShmCmd,
    TrackPromptCmd,
    TrackPropagateCmd,
)
from stridit.core.jobs import JobContext
from stridit.core.models import inspect_model_status
from stridit.core.shm import FrameDescriptor, ShmChunkBuffer, ShmSenderChannel, open_shm_frame
from stridit.core.workspace import SessionHandle
from stridit.pipeline.metrics import detect_area_jump_frames
from stridit.pipeline.project import SubjectLayer, locked_layer_obj_ids
from stridit.pipeline.segments import (
    SegmentPlan,
    collect_handoff_seeds,
    compute_correction_span,
    plan_segments,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow


class TrackController:
    """EdgeTAM tracker loading, interactive prompting, and segmented propagation (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _active_obj_id(self) -> int:
        return _win_active_obj_id(self._win)

    def _win_layers(self) -> tuple[SubjectLayer, ...]:
        return _win_layers_helper(self._win)

    def _locked_layer_ids(self) -> frozenset[int]:
        return locked_layer_obj_ids(self._win_layers())

    def _trackable_obj_ids(self, store: Any, active_obj_id: int) -> tuple[int, ...]:
        """Active first, then other stored objs; locked layers never tracked."""
        locked = self._locked_layer_ids()
        others = sorted(
            oid for oid in store.list_obj_ids() if oid != active_obj_id and oid not in locked
        )
        if active_obj_id in locked:
            return tuple(others)
        return (active_obj_id, *others)

    def _ensure_tracker_loaded(
        self,
        session: SessionHandle,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        with self._win._tracker_load_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Tracker load cancelled")
            if self._win._tracker_loaded and self._win.supervisor.is_running("gpu"):
                return
            # CR-10 / D-07: GpuWorker unloads MatAnyone-E before loading EdgeTAM
            self._win._matting_loaded = False
            self._win._matting_loaded_budget_mp = None
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Tracker load cancelled")
            self._win._tracker_loaded = False
            self._win._loaded_tracker_seg = None
            self._win._status_msg_sig.emit("Loading AI tracker…")
            if not self._win.supervisor.is_running("gpu"):
                self._win.supervisor.start_worker(
                    "gpu",
                    handshake_timeout=30.0,
                    cancel_event=cancel_event,
                )
            if cancel_event is not None and cancel_event.is_set():
                with contextlib.suppress(Exception):
                    self._win.supervisor.stop_worker("gpu", timeout=0.3)
                raise CancelledError("Tracker load cancelled")
            fut = self._win.supervisor.send_command(
                "gpu",
                "track.load",
                TrackLoadCmd(
                    vram_cap_gb=self._win.config.vram_cap_gb,
                    session_id=session.session_id,
                ).to_dict(),
            )

            def _abort_load() -> None:
                with contextlib.suppress(Exception):
                    self._win.supervisor.stop_worker("gpu", timeout=0.3)
                self._win._tracker_loaded = False
                self._win._loaded_tracker_seg = None

            await_cancellable_future(
                fut,
                timeout_s=90.0,
                cancel_event=cancel_event,
                on_cancel=_abort_load,
                cancel_message="Tracker load cancelled",
                timeout_message="Timed out loading EdgeTAM model",
            )
            self._win._tracker_loaded = True

    def start_prewarm(self, session: SessionHandle) -> bool:
        """Asynchronously pre-warm ``TrackerWorker`` on clip open (v0.2-B, D-07 safe)."""
        if (
            not self._win._enable_prewarm
            or not self._win.hardware.ai_ready
            or self._win._cleaned_up
            or self._win._active_session is not session
            or self._win.job_state.is_busy
            or self._win._tracker_loaded
            or self._win._matting_loaded
        ):
            return False
        existing = self._win._prewarm_thread
        if existing is not None and existing.is_alive():
            return False
        if inspect_model_status("edgetam", verify_hash=False).state != "verified":
            return False

        cancel_ev = threading.Event()
        self._win._prewarm_cancel_event = cancel_ev
        self._win.job_state.begin_prewarming("Preparing AI tracker…")

        def _prewarm_worker() -> None:
            ok = False
            try:
                if cancel_ev.is_set() or self._win._cleaned_up:
                    return
                if self._win._active_session is not session:
                    return
                self._ensure_tracker_loaded(session, cancel_event=cancel_ev)
                ok = not cancel_ev.is_set()
            except CancelledError:
                logger.debug("Tracker pre-warm cancelled cleanly")
            except Exception as exc:
                logger.debug("Tracker pre-warm skipped/failed: %s", exc)
            finally:
                if not self._win._cleaned_up:
                    self._win._prewarm_done_sig.emit(ok)

        t = threading.Thread(target=_prewarm_worker, name="vmt-prewarm", daemon=True)
        self._win._prewarm_thread = t
        t.start()
        return True

    def cancel_prewarm(self, wait_timeout: float = 2.0) -> None:
        """Abort any in-flight background tracker pre-warm cleanly (D-07 safe)."""
        self._win._prewarm_cancel_event.set()
        t = self._win._prewarm_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=wait_timeout)
        self._win._prewarm_thread = None
        if self._win.job_state.state == UiJobState.PREWARMING:
            self._win.job_state.finish("Ready")

    def _on_prewarm_done_ui(self, _ok: bool) -> None:
        if self._win.job_state.state == UiJobState.PREWARMING:
            self._win.job_state.finish("Ready")

    def _open_tracker_segment_shm(
        self,
        session: SessionHandle,
        store: Any,
        start: int,
        count: int,
        *,
        ctx: JobContext | None = None,
    ) -> None:
        """Stream ``[start, start + count)`` proxy frames from MediaWorker to GpuWorker via SHM."""
        frame_bytes = max(1, int(store.width) * int(store.height) * 3)
        max_shm_bytes = 192 * 1024 * 1024
        batch_frames = min(count, max(1, max_shm_bytes // frame_bytes))
        buf_bytes = batch_frames * frame_bytes
        tag = uuid.uuid4().hex[:6]
        shm_name = shm_block_name(session.session_id, f"ts{tag}", start)

        with ShmChunkBuffer(shm_name, buf_bytes, create=True) as shm_buf:
            for offset in range(0, count, batch_frames):
                if ctx is not None:
                    ctx.check_cancelled()
                batch_n = min(batch_frames, count - offset)
                self._win.supervisor.send_command(
                    "media",
                    "media.proxy_segment_shm",
                    MediaProxySegmentShmCmd(
                        start=start + offset,
                        count=batch_n,
                        shm_name=shm_buf.name,
                        frame_offset=0,
                    ).to_dict(),
                ).result(timeout=90.0)
                if ctx is not None:
                    ctx.check_cancelled()
                self._win.supervisor.send_command(
                    "gpu",
                    "track.open_segment_shm",
                    TrackOpenSegmentShmCmd(
                        shm_name=shm_buf.name,
                        start=start,
                        count=batch_n,
                        total_count=count,
                        frame_offset=offset,
                        w=int(store.width),
                        h=int(store.height),
                        finalize=(offset + batch_n >= count),
                    ).to_dict(),
                ).result(timeout=90.0)

    def _run_prompt_async(self, frame_idx: int) -> None:
        if (
            self._win.current_source_info is None
            or self._win._active_session is None
            or self._win._mask_store is None
        ):
            return
        session = self._win._active_session
        store = self._win._mask_store
        active_obj_id = self._active_obj_id()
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
                                self._win._status_msg_sig.emit("Preparing frame…")
                                self._open_tracker_segment_shm(session, store, target_frame, 1)
                                self._win._loaded_tracker_seg = (target_frame, 1)

                            pts, box = self._win._frame_prompts.get(target_frame, ([], None))
                            if pts or box is not None:
                                self._win._status_msg_sig.emit("Computing mask…")
                                reset_logits = target_frame in self._win._prompt_reset_frames
                                self._win._prompt_reset_frames.discard(target_frame)
                                payload: dict[str, Any] = TrackPromptCmd(
                                    frame=target_frame,
                                    obj_id=active_obj_id,
                                    points=tuple(pts),
                                    box=box,
                                ).to_dict()
                                payload["clear_old_points"] = True
                                payload["reset_frame_logits"] = reset_logits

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
                                            "gpu", "track.prompt", payload
                                        ).result(timeout=30.0)
                                        seed_chan.ack(s_desc.shm)
                                else:
                                    res = self._win.supervisor.send_command(
                                        "gpu", "track.prompt", payload
                                    ).result(timeout=30.0)
                                desc = FrameDescriptor.from_dict(res.payload["mask"])
                                with open_shm_frame(desc) as raw_view:
                                    mask_u8 = (
                                        np.frombuffer(raw_view, dtype=np.uint8)
                                        .reshape((desc.h, desc.w))
                                        .copy()
                                    )
                                self._win.supervisor.send_command(
                                    "gpu", "shm.ack", {"shm": desc.shm}
                                )
                                self._win._prompt_mask_sig.emit(target_frame, mask_u8)
                                self._win._status_msg_sig.emit("Ready")
                                store.put_mask(
                                    target_frame,
                                    mask_u8,
                                    key_flag="locked",
                                    force=True,
                                    obj_id=active_obj_id,
                                )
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

    def lock_and_retrack_span(self) -> str:
        """Lock the active layer's current mask and re-track its span (Shift+R, Stage 3B)."""
        if self._win._mask_store is None or self._win.current_source_info is None:
            return ""
        active_obj_id = self._active_obj_id()
        if active_obj_id in self._locked_layer_ids():
            self._win.statusBar().showMessage(
                "Active layer is locked; unlock it before Lock & Re-Track.", 3500
            )
            return ""
        cur = self._win.playback.current_frame
        mask = self._win._mask_store.get_mask(cur, obj_id=active_obj_id)
        if mask is None or int(np.count_nonzero(mask)) == 0:
            self._win.statusBar().showMessage(f"No mask on frame {cur} to lock and re-track.", 3500)
            return ""
        self._win._mask_store.put_mask(
            cur, mask, key_flag="locked", force=True, obj_id=active_obj_id
        )
        self._win._strip_states[cur] = "locked"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        return self.start_tracking("span")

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

        active_obj_id = self._active_obj_id()
        if active_obj_id in self._locked_layer_ids():
            self._win.statusBar().showMessage(
                "Active layer is locked; unlock it before tracking.", 3500
            )
            return ""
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
            m = store.get_mask(fidx, obj_id=active_obj_id)
            return m is not None and int(np.count_nonzero(m)) > 0

        def _seed_candidates(lo: int, hi: int) -> list[int]:
            cands = set(store.list_nonzero_mask_frames(lo, hi, obj_id=active_obj_id))
            for fidx in self._win._frame_prompts:
                if lo <= fidx <= hi and _has_seed(fidx):
                    cands.add(fidx)
            return sorted(cands)

        anchor_f: int | None = None
        if write_lo <= cur <= write_hi:
            if _has_seed(cur):
                anchor_f = cur
            else:
                candidates = _seed_candidates(target_lo, target_hi)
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
                candidates = _seed_candidates(target_lo, target_hi)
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
                for f, flag in store.list_states(obj_id=active_obj_id).items()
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
        if (
            mode in ("forward", "backward")
            and eff_lo == eff_hi == anchor_f
            and store.get_key_flag(anchor_f, obj_id=active_obj_id) == "locked"
        ):
            self._win.statusBar().showMessage(
                f"Nothing to track {mode} from frame {anchor_f} (at range/locked boundary).",
                3500,
            )
            return ""

        segments = plan_segments(plan_lo, plan_hi, anchor_frame=anchor_f, max_segment_frames=300)
        steps = [(seg, anchor_f, (eff_lo, eff_hi)) for seg in segments]
        return self._win._launch_tracking_job(
            f"Track {mode}", steps, eff_hi - eff_lo + 1, active_obj_id=active_obj_id
        )

    def _launch_tracking_job(
        self,
        job_name: str,
        steps: list[tuple[SegmentPlan, int, tuple[int, int]]],
        total_display_frames: int,
        *,
        active_obj_id: int = 1,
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
        with self._win._track_buffer_lock:
            self._win._track_mask_buffer.clear()
        self._win._live_track_preview_mask = None
        self._win.viewer_panel.set_show_unmasked_hint(False)

        self._win.job_state.begin_tracking(total_display_frames, "Tracking (0%)")

        def _force_cancel() -> None:
            if self._win.supervisor.is_running("gpu"):
                with contextlib.suppress(Exception):
                    self._win.supervisor.send_command("gpu", "track.cancel", {}).result(timeout=1.0)
                if not self._win._track_done_event.wait(timeout=0.5):
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("gpu", timeout=0.5)
                    self._win._tracker_loaded = False
                    self._win._matting_loaded = False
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
                    for _step_idx, (seg, anchor_f, write_bounds) in enumerate(steps):
                        ctx.check_cancelled()
                        self._win._active_track_write_bounds = write_bounds
                        self._open_tracker_segment_shm(
                            session, store, seg.start_frame, seg.count, ctx=ctx
                        )
                        self._win._loaded_tracker_seg = (seg.start_frame, seg.count)
                        ctx.check_cancelled()

                        seed_frame = (
                            seg.handoff_from_frame
                            if seg.handoff_from_frame is not None
                            else anchor_f
                        )

                        seed_cache: dict[int, NDArray[np.uint8] | None] = {}

                        def _get_seed_mask(
                            oid: int,
                            fidx: int,
                            _cache: dict[int, NDArray[np.uint8] | None] = seed_cache,
                        ) -> NDArray[np.uint8] | None:
                            if oid not in _cache:
                                _cache[oid] = store.get_mask(fidx, obj_id=oid)
                            return _cache[oid]

                        def _seed_present(oid: int, fidx: int) -> bool:
                            m = _get_seed_mask(oid, fidx)
                            return m is not None and int(np.count_nonzero(m)) > 0

                        # Stage 3B: seed ALL tracked obj_ids present on the
                        # overlap frame; one missing subject never drops the
                        # others or aborts the segment (only zero seeds stop).
                        trackable = self._trackable_obj_ids(store, active_obj_id)
                        seeds = collect_handoff_seeds(seed_frame, trackable, _seed_present)
                        seeded_obj_ids: list[int] = []
                        p_res: Any = None
                        for oid in trackable:
                            if oid in seeds:
                                ho_mask = _get_seed_mask(oid, seed_frame)
                                assert ho_mask is not None
                                in_desc = ho_chan.send_frame(
                                    ho_mask.tobytes(), w=store.width, h=store.height, fmt="gray8"
                                )
                                p_res = self._win.supervisor.send_command(
                                    "gpu",
                                    "track.prompt",
                                    TrackPromptCmd(frame=seed_frame, obj_id=oid).to_dict()
                                    | {"mask": in_desc.to_dict()},
                                ).result(timeout=30.0)
                                ho_chan.ack(in_desc.shm)
                                seeded_obj_ids.append(oid)
                            elif oid == active_obj_id and seg.handoff_from_frame is None:
                                pts, box = self._win._frame_prompts.get(seed_frame, ([], None))
                                if pts or box is not None:
                                    p_res = self._win.supervisor.send_command(
                                        "gpu",
                                        "track.prompt",
                                        TrackPromptCmd(
                                            frame=seed_frame,
                                            obj_id=oid,
                                            points=tuple(pts),
                                            box=box,
                                        ).to_dict(),
                                    ).result(timeout=30.0)
                                    seeded_obj_ids.append(oid)
                        if not seeded_obj_ids:
                            logger.warning(
                                "Stopping multi-segment track: no seed mask/prompt "
                                "for any tracked obj at frame %d",
                                seed_frame,
                            )
                            break
                        assert p_res is not None
                        p_desc = FrameDescriptor.from_dict(p_res.payload["mask"])
                        with open_shm_frame(p_desc):
                            pass
                        self._win.supervisor.send_command("gpu", "shm.ack", {"shm": p_desc.shm})
                        ctx.check_cancelled()

                        prop_from = seg.start_frame if seg.direction == "forward" else seg.end_frame
                        prop_to = seg.end_frame if seg.direction == "forward" else seg.start_frame
                        self._win._track_done_event.clear()
                        self._win._track_error_msg = None
                        self._win.supervisor.send_command(
                            "gpu",
                            "track.propagate",
                            TrackPropagateCmd(
                                from_frame=prop_from,
                                to_frame=prop_to,
                                direction=seg.direction,
                                obj_ids=tuple(seeded_obj_ids),
                            ).to_dict(),
                        ).result(timeout=5.0)

                        while not self._win._track_done_event.wait(timeout=0.05):
                            if ctx.cancelled:
                                with contextlib.suppress(Exception):
                                    self._win.supervisor.send_command(
                                        "gpu", "track.cancel", {}
                                    ).result(timeout=1.0)
                                if not self._win._track_done_event.wait(timeout=0.5):
                                    with contextlib.suppress(Exception):
                                        self._win.supervisor.stop_worker("gpu", timeout=0.5)
                                    self._win._tracker_loaded = False
                                    self._win._matting_loaded = False
                                was_cancelled = True
                                break

                        flush_track_mask_buffer(self._win)
                        if self._win._track_error_msg:
                            raise RuntimeError(self._win._track_error_msg)
                        total_tracked += seg.count
                        if self._win.supervisor.is_running("gpu"):
                            with contextlib.suppress(Exception):
                                self._win.supervisor.send_command(
                                    "gpu", "track.close_segment", {}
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
                if self._win.supervisor.is_running("gpu"):
                    with contextlib.suppress(Exception):
                        self._win.supervisor.send_command("gpu", "track.close_segment", {}).result(
                            timeout=2.0
                        )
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
        self._win.viewer_panel.set_show_unmasked_hint(False)
        self._win._strip_states[frame_idx] = "locked"
        self._win._dirty_matte_frames.add((self._active_obj_id(), frame_idx))
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == frame_idx:
            self._win.viewer_panel.set_mask(mask_u8)

    def _on_track_mask_ui(
        self, run_id: int, frame_idx: int, mask_obj: object, area_px: int
    ) -> None:
        if run_id != self._win._active_track_run_id or self._win._cancelling_track:
            return
        self._win.viewer_panel.set_show_unmasked_hint(False)
        active_oid = self._active_obj_id()
        self._win._dirty_matte_frames.add((active_oid, frame_idx))
        self._win._tracked_areas[frame_idx] = int(area_px)
        if area_px <= 0:
            self._win._strip_states[frame_idx] = "lost"
        elif (
            self._win._mask_store is not None
            and self._win._mask_store.get_key_flag(frame_idx, obj_id=active_oid) == "locked"
        ):
            self._win._strip_states[frame_idx] = "locked"
        else:
            self._win._strip_states[frame_idx] = "ai"

        if mask_obj is not None:
            mask_u8: NDArray[np.uint8] = mask_obj  # type: ignore[assignment]
            self._win._live_track_preview_mask = (active_oid, frame_idx, mask_u8)
            if self._win.playback.current_frame == frame_idx:
                self._win.viewer_panel.set_mask(mask_u8)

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
        self._win.jobs_label.setText(f"Tracking {pct}% · {eta_text}")

    def _on_track_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        if run_id != self._win._active_track_run_id:
            return
        self._win._active_track_run_id = None
        self._win._active_track_write_bounds = None
        self._win._cancelling_track = False
        self._win._live_track_preview_mask = None
        self._win._active_job_id = None
        self._win.job_state.finish("Tracking cancelled" if cancelled else "Tracking complete")
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        self._win._flagged_frames = detect_area_jump_frames(self._win._tracked_areas)
        self._win.timeline_bar.strip.set_flagged_frames(self._win._flagged_frames)
        if self._win.current_source_info is not None:
            self._win.media_bridge.request_frame(self._win.playback.current_frame)

    def _on_track_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._win._active_track_run_id:
            return
        was_cancelling = self._win._cancelling_track
        self._win._active_track_run_id = None
        self._win._active_track_write_bounds = None
        self._win._cancelling_track = False
        self._win._live_track_preview_mask = None
        self._win._active_job_id = None
        self._win.job_state.finish("Tracking cancelled" if was_cancelling else "Ready")
        if was_cancelling:
            return
        self._win._show_error(title, message)
