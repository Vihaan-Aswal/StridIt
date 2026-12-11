"""MatAnyone 2 chunk matting, 24f preview, and cooperative cancel control (v0.2-A)."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import shutil
import time
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from vmt.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from vmt.core.ipc_schemas import MatteLoadCmd, MatteRunChunkCmd, MediaCropChunkCmd
from vmt.core.jobs import JobContext
from vmt.core.shm import FrameDescriptor, read_shm_frame
from vmt.core.workspace import SessionHandle
from vmt.pipeline.mask_store import MaskStore
from vmt.pipeline.matting import (
    DEFAULT_CHUNK_OVERLAP,
    blend_overlap_alpha,
    paste_alpha_to_full_frame,
    plan_matting_chunks,
    prepare_first_mask_crop,
    prepare_seed_alpha_crop,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from vmt.app.main_window import MainWindow


class MatteController:
    """MatAnyone 2 chunk matting, 24f preview, and cooperative cancel control (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _force_stop_matting_worker(self) -> None:
        """Stop or kill the matting worker promptly so cancel never hangs (T-U02)."""
        if not self._win.supervisor.is_running("matting"):
            self._win._matting_loaded = False
            self._win._matting_loaded_budget_mp = None
            self._win._matte_done_event.set()
            return
        if self._win._matting_loaded:
            with contextlib.suppress(Exception):
                self._win.supervisor.send_command("matting", "matte.cancel", {}).result(timeout=0.6)
            if self._win._matte_done_event.wait(timeout=0.5):
                return
        with contextlib.suppress(Exception):
            self._win.supervisor.stop_worker("matting", timeout=0.4)
        self._win._matting_loaded = False
        self._win._matting_loaded_budget_mp = None
        self._win._matte_done_event.set()

    def _ensure_matting_loaded(
        self,
        budget_mp: float,
        *,
        ctx: JobContext | None = None,
    ) -> None:
        with self._win._matting_load_lock:
            if ctx is not None:
                ctx.check_cancelled()
            if (
                self._win._matting_loaded
                and self._win.supervisor.is_running("matting")
                and self._win._matting_loaded_budget_mp is not None
                and abs(self._win._matting_loaded_budget_mp - float(budget_mp)) < 1e-6
            ):
                return
            # D-07: stop tracker GPU worker before starting matting
            if self._win.supervisor.is_running("tracker"):
                self._win._status_msg_sig.emit("JOBS: Stopping tracker worker (D-07)...")
                self._win.supervisor.stop_worker("tracker", timeout=2.0)
                self._win._tracker_loaded = False
                self._win._loaded_tracker_seg = None
            if ctx is not None:
                ctx.check_cancelled()
            self._win._matting_loaded = False
            self._win._matting_loaded_budget_mp = None
            self._win._status_msg_sig.emit("JOBS: Loading matting model...")
            if not self._win.supervisor.is_running("matting"):
                self._win.supervisor.start_worker(
                    "matting",
                    handshake_timeout=30.0,
                    cancel_event=ctx.cancel_event if ctx is not None else None,
                )
            if ctx is not None:
                ctx.check_cancelled()
            fut = self._win.supervisor.send_command(
                "matting",
                "matte.load",
                MatteLoadCmd(
                    vram_cap_gb=self._win.config.vram_cap_gb,
                    budget_mp=budget_mp,
                ).to_dict(),
            )
            deadline = time.monotonic() + 120.0
            while True:
                if ctx is not None and ctx.cancelled:
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("matting", timeout=0.3)
                    self._win._matting_loaded = False
                    self._win._matting_loaded_budget_mp = None
                    raise CancelledError("Matting cancelled during model load")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("matting", timeout=0.3)
                    self._win._matting_loaded = False
                    self._win._matting_loaded_budget_mp = None
                    raise FutureTimeoutError("Timed out loading matting model")
                try:
                    fut.result(timeout=min(0.05, remaining))
                    break
                except FutureTimeoutError:
                    continue
            self._win._matting_loaded = True
            self._win._matting_loaded_budget_mp = float(budget_mp)

    def _on_matting_quality_changed(self, budget_mp: float) -> None:
        self._win.config = dataclasses.replace(self._win.config, matting_budget_mp=float(budget_mp))

    def _run_matting_range_blocking(
        self,
        ctx: JobContext,
        session: SessionHandle,
        store: MaskStore,
        start_f: int,
        end_f: int,
        full_w: int,
        full_h: int,
        budget_mp: float,
        *,
        run_id: int | None = None,
    ) -> tuple[int, bool]:
        """Run planned MatAnyone 2 chunks sequentially on ``[start_f, end_f]``."""
        chunks = plan_matting_chunks(
            start_f,
            end_f,
            lambda idx: store.get_mask(idx),
            store.width,
            store.height,
            full_w,
            full_h,
            budget_mp=budget_mp,
        )
        non_empty = [c for c in chunks if not c.empty and c.crop_box is not None]
        if not non_empty:
            return 0, False

        self._win._ensure_matting_loaded(budget_mp, ctx=ctx)
        total_refined = 0
        was_cancelled = False
        tail_full_alphas: dict[int, NDArray[np.uint8]] = {}

        for plan in chunks:
            ctx.check_cancelled()
            if plan.empty or plan.crop_box is None:
                tail_full_alphas.clear()
                continue

            matte_dir = session.session_dir / f"matte_{plan.chunk_index}"
            in_dir = matte_dir / "in"
            out_dir = matte_dir / "out"
            matte_dir.mkdir(parents=True, exist_ok=True)
            first_mask_png = matte_dir / "first_mask.png"

            try:
                if plan.overlap_prev > 0 and plan.seed_frame in tail_full_alphas:
                    seed_crop = prepare_seed_alpha_crop(
                        tail_full_alphas[plan.seed_frame],
                        plan.crop_box,
                        plan.matte_w,
                        plan.matte_h,
                    )
                else:
                    seed_mask = store.get_mask(plan.seed_frame)
                    if seed_mask is None:
                        continue
                    seed_crop = prepare_first_mask_crop(
                        seed_mask,
                        plan.crop_box,
                        plan.matte_w,
                        plan.matte_h,
                        full_w,
                        full_h,
                    )
                cv2.imwrite(str(first_mask_png), seed_crop)

                crop_batch_size = 4
                for sub_offset in range(0, plan.count, crop_batch_size):
                    ctx.check_cancelled()
                    batch_n = min(crop_batch_size, plan.count - sub_offset)
                    crop_fut = self._win.supervisor.send_command(
                        "media",
                        "media.crop_chunk",
                        MediaCropChunkCmd(
                            start=plan.start_frame + sub_offset,
                            count=batch_n,
                            box=(
                                plan.crop_box.x0,
                                plan.crop_box.y0,
                                plan.crop_box.x1,
                                plan.crop_box.y1,
                            ),
                            out_w=plan.matte_w,
                            out_h=plan.matte_h,
                            dir=str(in_dir),
                            file_offset=sub_offset,
                        ).to_dict(),
                    )
                    crop_deadline = time.monotonic() + 180.0
                    while True:
                        if ctx.cancelled:
                            raise CancelledError("Matting cancelled during crop preparation")
                        rem = crop_deadline - time.monotonic()
                        if rem <= 0.0:
                            raise FutureTimeoutError("Timed out preparing matting crop chunk")
                        try:
                            crop_fut.result(timeout=min(0.05, rem))
                            break
                        except FutureTimeoutError:
                            continue
                ctx.check_cancelled()

                self._win._matte_done_event.clear()
                self._win._matte_error_msg = None
                self._win.supervisor.send_command(
                    "matting",
                    "matte.run_chunk",
                    MatteRunChunkCmd(
                        in_dir=str(in_dir),
                        first_mask_png=str(first_mask_png),
                        out_dir=str(out_dir),
                        count=plan.count,
                        warmup=2,
                    ).to_dict(),
                ).result(timeout=10.0)

                while not self._win._matte_done_event.wait(timeout=0.05):
                    if ctx.cancelled:
                        self._win._force_stop_matting_worker()
                        was_cancelled = True
                        break

                if self._win._matte_error_msg:
                    raise RuntimeError(self._win._matte_error_msg)
                if was_cancelled or ctx.cancelled:
                    was_cancelled = True
                    break

                for offset in range(plan.count):
                    ctx.check_cancelled()
                    alpha_crop_raw = cv2.imread(
                        str(out_dir / f"{offset:05d}.png"), cv2.IMREAD_GRAYSCALE
                    )
                    if alpha_crop_raw is None:
                        continue
                    alpha_crop = np.ascontiguousarray(alpha_crop_raw, dtype=np.uint8)
                    full_rgb: NDArray[np.uint8] | None = None
                    if self._win.config.refine_edges:
                        f_desc = FrameDescriptor.from_dict(
                            self._win.supervisor.send_command(
                                "media", "media.full_frame", {"index": plan.start_frame + offset}
                            )
                            .result(timeout=30.0)
                            .payload
                        )
                        f_raw = read_shm_frame(f_desc)
                        self._win.supervisor.send_command("media", "shm.ack", {"shm": f_desc.shm})
                        full_rgb = (
                            np.frombuffer(f_raw, dtype=np.uint8)
                            .reshape((f_desc.h, f_desc.w, 3))
                            .copy()
                        )
                    full_alpha = paste_alpha_to_full_frame(
                        alpha_crop,
                        plan.crop_box,
                        full_w,
                        full_h,
                        full_rgb=full_rgb,
                        refine_edges=self._win.config.refine_edges,
                    )
                    fidx = plan.start_frame + offset
                    if offset < plan.overlap_prev and fidx in tail_full_alphas:
                        full_alpha = blend_overlap_alpha(
                            tail_full_alphas[fidx],
                            full_alpha,
                            offset,
                            plan.overlap_prev,
                        )
                    tail_full_alphas[fidx] = full_alpha
                    if full_alpha.shape != (store.height, store.width):
                        resized = cv2.resize(
                            full_alpha,
                            (store.width, store.height),
                            interpolation=cv2.INTER_AREA,
                        )
                        proxy_alpha = np.ascontiguousarray(resized, dtype=np.uint8)
                    else:
                        proxy_alpha = full_alpha
                    store.put_alpha(fidx, proxy_alpha)
                    total_refined += 1
                    if run_id is not None:
                        self._win._matte_frame_sig.emit(run_id, fidx, proxy_alpha)
                # Keep only the tail frames needed to seed/crossfade the next chunk
                keep_start = max(plan.start_frame, plan.end_frame - DEFAULT_CHUNK_OVERLAP + 1)
                tail_full_alphas = {k: v for k, v in tail_full_alphas.items() if k >= keep_start}
            finally:
                shutil.rmtree(matte_dir, ignore_errors=True)

        return total_refined, was_cancelled

    def preview_matte_24f(
        self,
        *,
        count: int = 24,
        budget_mp: float | None = None,
    ) -> str:
        """Run a 1-click Final Quality preview over ``count`` frames from playhead (FR-F05)."""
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
            return ""
        total_frames = int(self._win.current_source_info.get("frame_count", 0))
        if total_frames <= 0:
            return ""
        start_f = max(0, min(self._win.playback.current_frame, total_frames - 1))
        end_f = min(total_frames - 1, start_f + max(1, count) - 1)
        return self._win.start_matting(start_frame=start_f, end_frame=end_f, budget_mp=budget_mp)

    def start_matting(
        self,
        start_frame: int | None = None,
        end_frame: int | None = None,
        *,
        budget_mp: float | None = None,
    ) -> str:
        """Run Final Quality MatAnyone 2 refinement on tracked frames (M5-04, D-07)."""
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
            raise RuntimeError("No open clip session for matting")

        info = dict(self._win.current_source_info)
        session = self._win._active_session
        store = self._win._mask_store
        total_frames = int(info["frame_count"])
        full_w = int(info["display_w"])
        full_h = int(info["display_h"])

        if start_frame is not None and end_frame is not None:
            start_f, end_f = start_frame, end_frame
        elif self._win.in_frame is not None or self._win.out_frame is not None:
            lo = (
                0
                if self._win.in_frame is None
                else max(0, min(self._win.in_frame, total_frames - 1))
            )
            hi = (
                total_frames - 1
                if self._win.out_frame is None
                else max(0, min(self._win.out_frame, total_frames - 1))
            )
            start_f, end_f = min(lo, hi), max(lo, hi)
        else:
            start_f, end_f = 0, total_frames - 1

        has_masks = any(
            (m := store.get_mask(f)) is not None and int(np.count_nonzero(m)) > 0
            for f in range(start_f, end_f + 1)
        )
        if not has_masks:
            self._win._show_error(
                "No Tracked Masks",
                "Track a subject first before running Final Quality matting.",
            )
            return ""

        resolved_budget = (
            float(budget_mp)
            if budget_mp is not None
            else self._win.tools_panel.selected_matting_budget_mp()
        )

        self._win._matte_run_seq += 1
        run_id = self._win._matte_run_seq
        self._win._active_matte_run_id = run_id
        self._win._cancelling_matte = False
        self._win._thermal_monitor.reset()

        self._win.tools_panel.set_matting_active(True)
        self._win.export_progress_bar.setRange(0, max(1, end_f - start_f + 1))
        self._win.export_progress_bar.setValue(0)
        self._win.export_progress_bar.setVisible(True)
        self._win.cancel_job_btn.setText("Cancel")
        self._win.cancel_job_btn.setEnabled(True)
        self._win.cancel_job_btn.setVisible(True)
        self._win.jobs_label.setText("JOBS: Matting (0%)")

        def _run_matte(ctx: JobContext) -> None:
            total_refined = 0
            emitted = False
            try:
                total_refined, was_cancelled = self._win._run_matting_range_blocking(
                    ctx,
                    session,
                    store,
                    start_f,
                    end_f,
                    full_w,
                    full_h,
                    resolved_budget,
                    run_id=run_id,
                )
                emitted = True
                self._win._matte_done_sig.emit(run_id, total_refined, was_cancelled)
            except CancelledError:
                emitted = True
                self._win._matte_done_sig.emit(run_id, total_refined, True)
                raise
            except VmtError as exc:
                emitted = True
                self._win._matte_failed_sig.emit(
                    run_id, "Matting Failed", format_error_for_user(exc)
                )
                raise
            except Exception as exc:
                err = exception_to_vmt_error(exc)
                emitted = True
                self._win._matte_failed_sig.emit(
                    run_id, "Matting Failed", format_error_for_user(err)
                )
                raise
            finally:
                if not emitted:
                    self._win._matte_done_sig.emit(run_id, total_refined, True)

        job_id = self._win.jobs.submit(
            "Refine Matte",
            _run_matte,
            uses_gpu=True,
            on_force_cancel=self._win._force_stop_matting_worker,
        )
        self._win._active_job_id = job_id
        return job_id

    def _on_matte_frame_ui(self, run_id: int, frame_idx: int, alpha_obj: object) -> None:
        if run_id != self._win._active_matte_run_id or self._win._cancelling_matte:
            return
        alpha_u8: NDArray[np.uint8] = alpha_obj  # type: ignore[assignment]
        self._win._strip_states[frame_idx] = "refined"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == frame_idx:
            self._win.viewer_panel.set_mask(alpha_u8)

    def _on_matte_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        if run_id != self._win._active_matte_run_id or self._win._cancelling_matte:
            return
        self._win.export_progress_bar.setMaximum(max(1, total))
        self._win.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self._win.jobs_label.setText(f"JOBS: Matting {pct}% · {eta_text}")

    def _on_matte_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        if run_id != self._win._active_matte_run_id:
            return
        self._win._active_matte_run_id = None
        self._win._cancelling_matte = False
        self._win.tools_panel.set_matting_active(False)
        self._win._reset_export_bar()
        self._win.jobs_label.setText(
            "JOBS: Matting cancelled" if cancelled else "JOBS: Matting done"
        )

    def _on_matte_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._win._active_matte_run_id:
            return
        was_cancelling = self._win._cancelling_matte
        self._win._active_matte_run_id = None
        self._win._cancelling_matte = False
        self._win.tools_panel.set_matting_active(False)
        self._win._reset_export_bar()
        if was_cancelling:
            self._win.jobs_label.setText("JOBS: Matting cancelled")
            return
        self._win._show_error(title, message)
