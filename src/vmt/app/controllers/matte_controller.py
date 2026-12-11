"""MatAnyone 2 chunk matting, 24f preview, and cooperative cancel control (v0.2-A)."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import shutil
import time
import uuid
from collections.abc import Callable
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
from vmt.core.identity import shm_block_name
from vmt.core.ipc_schemas import (
    MatteLoadCmd,
    MatteRunChunkCmd,
    MatteRunChunkShmCmd,
    MediaCropChunkCmd,
    MediaCropChunkShmCmd,
)
from vmt.core.jobs import JobContext
from vmt.core.shm import MAX_SHM_CHUNK_BYTES, FrameDescriptor, ShmChunkBuffer, read_shm_frame
from vmt.core.workspace import SessionHandle
from vmt.pipeline.mask_hygiene import clean_seed_mask_for_matting
from vmt.pipeline.mask_store import CropAlphaEntry, MaskStore
from vmt.pipeline.matting import (
    DEFAULT_CHUNK_OVERLAP,
    CropBox,
    MattingChunkPlan,
    blend_overlap_alpha,
    paste_alpha_to_full_frame,
    plan_matting_chunks,
    prepare_first_mask_crop,
    prepare_seed_alpha_crop,
    select_dirty_matting_chunks,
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
            engine = self._win.config.matting_engine
            eff_budget = min(float(budget_mp), 0.94) if engine == "matanyone2" else float(budget_mp)
            if (
                self._win._matting_loaded
                and self._win.supervisor.is_running("matting")
                and self._win._matting_loaded_budget_mp is not None
                and abs(self._win._matting_loaded_budget_mp - eff_budget) < 1e-6
                and getattr(self._win, "_matting_loaded_engine", None) == engine
            ):
                return
            # D-07: abort any background tracker pre-warm before stopping tracker
            self._win.track_ctrl.cancel_prewarm(wait_timeout=2.0)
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
                    budget_mp=eff_budget,
                    engine=engine,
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
            self._win._matting_loaded_budget_mp = eff_budget
            self._win._matting_loaded_engine = engine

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
        on_finalized_frame: Callable[[int, NDArray[np.uint8]], None] | None = None,
        chunk_local_dirty: bool = False,
    ) -> tuple[int, bool]:
        """Run planned MatAnyone 2 chunks sequentially on ``[start_f, end_f]``."""
        all_chunks = plan_matting_chunks(
            start_f,
            end_f,
            lambda idx: store.get_mask(idx),
            store.width,
            store.height,
            full_w,
            full_h,
            budget_mp=budget_mp,
        )
        non_empty = [c for c in all_chunks if not c.empty and c.crop_box is not None]
        if not non_empty:
            if on_finalized_frame is not None:
                black = np.zeros((full_h, full_w), dtype=np.uint8)
                for fidx in range(start_f, end_f + 1):
                    ctx.check_cancelled()
                    on_finalized_frame(fidx, black)
            return 0, False

        chunks: list[MattingChunkPlan] = all_chunks
        if (
            chunk_local_dirty
            and on_finalized_frame is None
            and self._win._last_matted_budget_mp is not None
            and abs(self._win._last_matted_budget_mp - float(budget_mp)) < 1e-6
        ):
            has_existing_alpha = any(store.has_alpha(f) for f in range(start_f, end_f + 1))
            if has_existing_alpha:
                dirty_or_missing = {
                    f
                    for f in range(start_f, end_f + 1)
                    if f in self._win._dirty_matte_frames
                    or (
                        not store.has_alpha(f)
                        and (m := store.get_mask(f)) is not None
                        and int(np.count_nonzero(m)) > 0
                    )
                }
                affected = select_dirty_matting_chunks(all_chunks, dirty_or_missing)
                if affected and len(affected) < len(non_empty):
                    chunks = affected
                    lo_a = min(c.start_frame for c in affected)
                    hi_a = max(c.end_frame for c in affected)
                    edited_in_range = sorted(
                        f for f in self._win._dirty_matte_frames if start_f <= f <= end_f
                    )
                    if edited_in_range:
                        e_lo, e_hi = edited_in_range[0], edited_in_range[-1]
                        e_str = f"{e_lo}" if e_lo == e_hi else f"{e_lo}–{e_hi}"
                        self._win._status_msg_sig.emit(
                            f"JOBS: Re-matting chunk {lo_a}–{hi_a} (for edited frames {e_str})..."
                        )
                    else:
                        self._win._status_msg_sig.emit(
                            f"JOBS: Re-matting {len(affected)}/{len(non_empty)} "
                            f"affected chunk(s) (frames {lo_a}–{hi_a})..."
                        )

        self._win._ensure_matting_loaded(budget_mp, ctx=ctx)
        total_refined = 0
        was_cancelled = False
        tail_full_alphas: dict[int, NDArray[np.uint8]] = {}
        pending_export_alphas: dict[int, NDArray[np.uint8]] = {}
        next_emit_frame = start_f

        def _flush_export_up_to(limit_frame: int) -> None:
            nonlocal next_emit_frame
            if on_finalized_frame is None:
                return
            while next_emit_frame <= limit_frame:
                ctx.check_cancelled()
                arr = pending_export_alphas.pop(next_emit_frame, None)
                if arr is None:
                    arr = np.zeros((full_h, full_w), dtype=np.uint8)
                on_finalized_frame(next_emit_frame, arr)
                next_emit_frame += 1

        def _seed_from_existing_store(seed_f: int) -> NDArray[np.uint8] | None:
            ce = store.get_crop_alpha(seed_f)
            if ce is not None and (ce.full_w, ce.full_h) == (full_w, full_h):
                return paste_alpha_to_full_frame(ce.alpha_u8, CropBox(*ce.crop_box), full_w, full_h)
            pa = store.get_alpha(seed_f)
            if pa is not None:
                if pa.shape != (full_h, full_w):
                    return np.ascontiguousarray(
                        cv2.resize(pa, (full_w, full_h), interpolation=cv2.INTER_CUBIC),
                        dtype=np.uint8,
                    )
                return pa
            return None

        for idx_in_list, plan in enumerate(chunks):
            ctx.check_cancelled()
            if plan.empty or plan.crop_box is None:
                tail_full_alphas.clear()
                _flush_export_up_to(plan.end_frame)
                continue

            if plan.overlap_prev > 0 and plan.seed_frame in tail_full_alphas:
                seed_crop = prepare_seed_alpha_crop(
                    tail_full_alphas[plan.seed_frame],
                    plan.crop_box,
                    plan.matte_w,
                    plan.matte_h,
                )
            elif (
                plan.overlap_prev > 0
                and (existing_seed := _seed_from_existing_store(plan.seed_frame)) is not None
            ):
                tail_full_alphas[plan.seed_frame] = existing_seed
                seed_crop = prepare_seed_alpha_crop(
                    existing_seed,
                    plan.crop_box,
                    plan.matte_w,
                    plan.matte_h,
                )
            else:
                seed_mask = store.get_mask(plan.seed_frame)
                if seed_mask is None:
                    _flush_export_up_to(plan.end_frame)
                    continue
                if store.get_key_flag(plan.seed_frame) != "locked":
                    seed_mask = clean_seed_mask_for_matting(seed_mask)
                seed_crop = prepare_first_mask_crop(
                    seed_mask,
                    plan.crop_box,
                    plan.matte_w,
                    plan.matte_h,
                    full_w,
                    full_h,
                )

            in_bytes = plan.count * plan.matte_w * plan.matte_h * 3
            use_shm = in_bytes <= MAX_SHM_CHUNK_BYTES

            alpha_crops: list[NDArray[np.uint8] | None] = []
            if use_shm:
                tag = uuid.uuid4().hex[:6]
                in_name = shm_block_name(session.session_id, f"mi{tag}", plan.chunk_index)
                seed_name = shm_block_name(session.session_id, f"ms{tag}", plan.chunk_index)
                out_name = shm_block_name(session.session_id, f"mo{tag}", plan.chunk_index)
                seed_bytes = plan.matte_w * plan.matte_h
                out_bytes = plan.count * plan.matte_w * plan.matte_h
                with (
                    ShmChunkBuffer(in_name, in_bytes, create=True) as in_buf,
                    ShmChunkBuffer(seed_name, seed_bytes, create=True) as seed_buf,
                    ShmChunkBuffer(out_name, out_bytes, create=True) as out_buf,
                ):
                    seed_view = np.ndarray(
                        (plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=seed_buf.buf
                    )
                    seed_view[:] = seed_crop

                    crop_batch_size = 4
                    for sub_offset in range(0, plan.count, crop_batch_size):
                        ctx.check_cancelled()
                        batch_n = min(crop_batch_size, plan.count - sub_offset)
                        crop_fut = self._win.supervisor.send_command(
                            "media",
                            "media.crop_chunk_shm",
                            MediaCropChunkShmCmd(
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
                                shm_name=in_buf.name,
                                frame_offset=sub_offset,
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

                    out_view = np.ndarray(
                        (plan.count, plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=out_buf.buf
                    )
                    alpha_crops = [out_view[offset].copy() for offset in range(plan.count)]
            else:
                matte_dir = session.session_dir / f"matte_{plan.chunk_index}"
                in_dir = matte_dir / "in"
                out_dir = matte_dir / "out"
                matte_dir.mkdir(parents=True, exist_ok=True)
                first_mask_png = matte_dir / "first_mask.png"
                try:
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
                        raw_img = cv2.imread(
                            str(out_dir / f"{offset:05d}.png"), cv2.IMREAD_GRAYSCALE
                        )
                        alpha_crops.append(
                            np.ascontiguousarray(raw_img, dtype=np.uint8)
                            if raw_img is not None
                            else None
                        )
                finally:
                    shutil.rmtree(matte_dir, ignore_errors=True)

            proxy_batch: dict[int, NDArray[np.uint8]] = {}
            crop_batch: dict[int, CropAlphaEntry] = {}
            box_tuple = (
                plan.crop_box.x0,
                plan.crop_box.y0,
                plan.crop_box.x1,
                plan.crop_box.y1,
            )

            for offset, alpha_crop in enumerate(alpha_crops):
                ctx.check_cancelled()
                if alpha_crop is None:
                    continue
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
                        np.frombuffer(f_raw, dtype=np.uint8).reshape((f_desc.h, f_desc.w, 3)).copy()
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
                stored_crop = alpha_crop
                if offset < plan.overlap_prev and fidx in tail_full_alphas:
                    full_alpha = blend_overlap_alpha(
                        tail_full_alphas[fidx],
                        full_alpha,
                        offset,
                        plan.overlap_prev,
                    )
                    stored_crop = prepare_seed_alpha_crop(
                        full_alpha, plan.crop_box, plan.matte_w, plan.matte_h
                    )
                elif self._win.config.refine_edges:
                    stored_crop = np.ascontiguousarray(
                        full_alpha[
                            plan.crop_box.y0 : plan.crop_box.y1,
                            plan.crop_box.x0 : plan.crop_box.x1,
                        ],
                        dtype=np.uint8,
                    )
                tail_full_alphas[fidx] = full_alpha
                if on_finalized_frame is not None:
                    pending_export_alphas[fidx] = full_alpha

                if full_alpha.shape != (store.height, store.width):
                    resized = cv2.resize(
                        full_alpha,
                        (store.width, store.height),
                        interpolation=cv2.INTER_AREA,
                    )
                    proxy_alpha = np.ascontiguousarray(resized, dtype=np.uint8)
                else:
                    proxy_alpha = full_alpha

                proxy_batch[fidx] = proxy_alpha
                crop_batch[fidx] = CropAlphaEntry(
                    alpha_u8=stored_crop,
                    crop_box=box_tuple,
                    full_w=full_w,
                    full_h=full_h,
                )
                self._win._dirty_matte_frames.discard(fidx)
                total_refined += 1
                if run_id is not None:
                    self._win._matte_frame_sig.emit(run_id, fidx, proxy_alpha)

            if proxy_batch:
                store.put_alphas_batch(proxy_batch)
            if crop_batch:
                store.put_crop_alphas_batch(crop_batch)

            # Flush finalized frames to overlapped export pipeline before starting next GPU chunk
            next_plan = chunks[idx_in_list + 1] if idx_in_list + 1 < len(chunks) else None
            if next_plan is not None and not next_plan.empty and next_plan.overlap_prev > 0:
                safe_end = next_plan.start_frame - 1
            else:
                safe_end = plan.end_frame
            _flush_export_up_to(safe_end)

            # Keep only the tail frames needed to seed/crossfade the next chunk
            keep_start = max(plan.start_frame, plan.end_frame - DEFAULT_CHUNK_OVERLAP + 1)
            tail_full_alphas = {k: v for k, v in tail_full_alphas.items() if k >= keep_start}

        if not was_cancelled:
            _flush_export_up_to(end_f)
            self._win._last_matted_budget_mp = float(budget_mp)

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
        self._win._last_matte_preview_t = 0.0
        self._win._matte_user_scrubbed = False
        self._win._thermal_monitor.reset()

        self._win.job_state.begin_matting(end_f - start_f + 1, "JOBS: Matting (0%)")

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
                    chunk_local_dirty=(start_frame is None and end_frame is None),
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
        if self._win.playback.current_frame == frame_idx:
            self._win.viewer_panel.set_mask(alpha_u8)

        now = time.perf_counter()
        if now - self._win._last_matte_preview_t >= 0.11:
            self._win._last_matte_preview_t = now
            self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
            if not self._win._matte_user_scrubbed:
                self._win.playback.set_current_frame(frame_idx, emit=False)
                self._win.timeline_bar.set_current_frame(frame_idx)
                self._win.media_bridge.request_frame(frame_idx)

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
        self._win._matte_user_scrubbed = False
        self._win._active_job_id = None
        self._win.job_state.finish("JOBS: Matting cancelled" if cancelled else "JOBS: Matting done")
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.current_source_info is not None:
            self._win.media_bridge.request_frame(self._win.playback.current_frame)

    def _on_matte_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._win._active_matte_run_id:
            return
        was_cancelling = self._win._cancelling_matte
        self._win._active_matte_run_id = None
        self._win._cancelling_matte = False
        self._win._active_job_id = None
        self._win.job_state.finish("JOBS: Matting cancelled" if was_cancelling else "JOBS: idle")
        if was_cancelling:
            return
        self._win._show_error(title, message)
