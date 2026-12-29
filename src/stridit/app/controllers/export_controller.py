"""Export dialog, streaming ExportWorker job, and status bar lifecycle (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.app.controllers.common import active_obj_id as _win_active_obj_id
from stridit.app.controllers.common import win_layers as _win_layers_helper
from stridit.app.export_dialog import ExportDialog, ExportRequest
from stridit.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from stridit.core.ipc_schemas import ExportStartCmd
from stridit.core.jobs import JobContext
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, PixelFormat, ShmSenderChannel, open_shm_frame
from stridit.pipeline.compositing import (
    apply_alpha_mode_rgba,
    apply_edge_finishing_f32,
    apply_edge_finishing_u8,
    apply_edge_finishing_u16,
    combine_alphas,
    estimate_foreground_rgb,
    estimate_foreground_rgb_f32,
    pack_gbrapf32le,
    separate_output_paths,
    srgb_to_linear_f32,
    validate_layer_scope,
)
from stridit.pipeline.matting import CropBox, paste_alpha_to_full_frame
from stridit.pipeline.presets import (
    check_free_space,
    estimate_export,
    get_preset_spec,
    select_export_frame_rate,
)
from stridit.pipeline.project import SubjectLayer, visible_layer_obj_ids

logger = logging.getLogger(__name__)

_MAX_INFLIGHT_EXPORT_FRAMES = 3


if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow


def _defringe_crop_bounds(
    alpha_f32: NDArray[np.float32], fw: int, fh: int, pad: int = 24
) -> tuple[int, int, int, int] | None:
    """Return padded ``(y0, y1, x0, x1)`` ROI around non-zero alpha, or ``None`` if empty."""
    ys, xs = np.nonzero(alpha_f32 > 0.004)
    if ys.size == 0:
        return None
    y0 = max(0, int(np.min(ys)) - pad)
    y1 = min(fh, int(np.max(ys)) + pad + 1)
    x0 = max(0, int(np.min(xs)) - pad)
    x1 = min(fw, int(np.max(xs)) + pad + 1)
    return (y0, y1, x0, x1)


class ExportController:
    """Export dialog, streaming ExportWorker job, and status bar lifecycle (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _active_obj_id(self) -> int:
        return _win_active_obj_id(self._win)

    def _win_layers(self) -> tuple[SubjectLayer, ...]:
        return _win_layers_helper(self._win)

    def _resolve_export_obj_ids(
        self, scope: str, active_obj_id: int, target_obj_ids: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Obj_ids for a scope: active=[active]; combined/separate=visible layers."""
        if scope == "active":
            return (active_obj_id,)
        layers = self._win_layers()
        visible = visible_layer_obj_ids(layers, target_obj_ids)
        if visible:
            return visible
        store = self._win._mask_store
        if store is not None:
            stored = tuple(
                oid for oid in store.list_obj_ids() if not target_obj_ids or oid in target_obj_ids
            )
            if stored:
                return stored
        return (active_obj_id,)

    def _on_export_dialog(self) -> None:
        if self._win.current_source_info is None:
            return
        has_mattes = False
        mask_store = self._win._mask_store
        if mask_store is not None:
            active_oid = self._active_obj_id()
            check_oids = (active_oid,) + tuple(
                oid for oid in visible_layer_obj_ids(self._win_layers()) if oid != active_oid
            )
            for oid in check_oids:
                if mask_store.has_any_mask(
                    0, max(0, self._win.playback.frame_count - 1), obj_id=oid
                ):
                    has_mattes = True
                    break
        dlg = ExportDialog(
            self._win.current_source_info,
            in_frame=self._win.in_frame,
            out_frame=self._win.out_frame,
            default_preset=self._win.config.matte_preset_default,
            default_quality=self._win.config.quality_default,
            default_budget_mp=self._win.tools_panel.selected_matting_budget_mp(),
            default_dir=(
                self._win.config.resolved_default_export_dir()
                if self._win.config.default_export_dir
                else None
            ),
            parent=self._win,
            project_path=self._win._project_path,
            has_mattes=has_mattes,
            add_to_queue_handler=self._win._add_to_batch_queue,
            default_layer_scope="active",
            active_obj_id=self._active_obj_id(),
            visible_obj_ids=visible_layer_obj_ids(self._win_layers()),
            refine_all_layers_handler=self._win.refine_all_layers,
        )
        if dlg.exec() == ExportDialog.DialogCode.Accepted and dlg.request is not None:
            self._win.start_export(dlg.request)

    def start_export(
        self,
        request: ExportRequest,
        *,
        frame_provider: Callable[[int, int, int, str], bytes] | None = None,
    ) -> str:
        """Queue an asynchronous export job on ``JobManager`` + ``ExportWorker`` (M2-11, FR-Y08)."""
        if self._win.current_source_info is None or self._win._active_session is None:
            raise RuntimeError("No open clip session for export")

        info = dict(self._win.current_source_info)
        session = self._win._active_session
        w = int(info["display_w"])
        h = int(info["display_h"])
        fps_num, fps_den = select_export_frame_rate(info)
        is_png16 = request.mode == "matte" and request.preset == "png16_sequence"
        is_exr_gray = request.mode == "matte" and request.preset == "exr_sequence"
        is_exr_rgba = request.mode == "matte" and request.preset == "exr_rgba_sequence"
        fmt: PixelFormat = (
            "grayf32"
            if is_exr_gray
            else "gbrapf32"
            if is_exr_rgba
            else "gray16"
            if is_png16
            else (
                "gray8"
                if request.mode == "matte"
                else ("rgb24" if request.mode == "composite" else "rgba32")
            )
        )
        edge_proxy = self._win.inspector_panel.edge_settings()
        proxy_h = self._win._mask_store.height if self._win._mask_store is not None else h
        edge_full = edge_proxy.scaled(h / max(1, proxy_h))
        do_defringe = bool(request.defringe_enabled)
        layer_scope = validate_layer_scope(request.layer_scope)
        if isinstance(request.active_obj_id, int) and request.active_obj_id >= 1:
            active_obj_id = request.active_obj_id
        else:
            active_obj_id = self._active_obj_id()
        export_obj_ids = self._resolve_export_obj_ids(
            layer_scope, active_obj_id, tuple(request.target_obj_ids)
        )
        layer_names = {layer.obj_id: layer.name for layer in self._win_layers()}

        def _try_load_full_alpha_u8(
            idx: int, fw: int, fh: int, obj_id: int
        ) -> NDArray[np.uint8] | None:
            if self._win._mask_store is None:
                return None
            if request.quality == "final":
                crop_entry = self._win._mask_store.get_crop_alpha(idx, obj_id=obj_id)
                if crop_entry is not None and (crop_entry.full_w, crop_entry.full_h) == (
                    fw,
                    fh,
                ):
                    return paste_alpha_to_full_frame(
                        crop_entry.alpha_u8,
                        CropBox(*crop_entry.crop_box),
                        fw,
                        fh,
                    )
                alpha = self._win._mask_store.get_alpha(idx, obj_id=obj_id)
                if alpha is not None:
                    if alpha.shape != (fh, fw):
                        up = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_CUBIC)
                        return np.ascontiguousarray(up, dtype=np.uint8)
                    return alpha
            stored = self._win._mask_store.get_mask(idx, obj_id=obj_id)
            if stored is not None:
                if stored.shape != (fh, fw):
                    up = cv2.resize(stored, (fw, fh), interpolation=cv2.INTER_LINEAR)
                    return np.ascontiguousarray(up, dtype=np.uint8)
                return stored
            return None

        def _load_full_alpha_u8(
            idx: int, fw: int, fh: int, obj_id: int = 1, combined_ids: tuple[int, ...] = ()
        ) -> NDArray[np.uint8]:
            if combined_ids:
                # Combined scope: np.maximum union BEFORE edge finishing /
                # de-fringe (applied downstream on the combined alpha).
                combined = combine_alphas(
                    _try_load_full_alpha_u8(idx, fw, fh, oid) for oid in combined_ids
                )
                if combined is not None:
                    return combined
                return np.full((fh, fw), 255, dtype=np.uint8)
            loaded = _try_load_full_alpha_u8(idx, fw, fh, obj_id)
            return loaded if loaded is not None else np.full((fh, fw), 255, dtype=np.uint8)

        def _make_default_provider(
            obj_id: int, combined_ids: tuple[int, ...] = ()
        ) -> Callable[[int, int, int, str], bytes]:
            def _default_provider(idx: int, fw: int, fh: int, pfmt: str) -> bytes:
                alpha_u8 = _load_full_alpha_u8(idx, fw, fh, obj_id, combined_ids)
                return _finish_frame(idx, fw, fh, pfmt, alpha_u8)

            return _default_provider

        def _finish_frame(
            idx: int, fw: int, fh: int, pfmt: str, alpha_u8: NDArray[np.uint8]
        ) -> bytes:
            if pfmt == "grayf32":
                return (
                    apply_edge_finishing_f32(
                        alpha_u8,
                        feather_px=edge_full.feather_px,
                        choke_px=edge_full.choke_px,
                        gamma=edge_full.matte_gamma,
                    )
                    .astype("<f4")
                    .tobytes()
                )
            if pfmt == "gray16":
                return apply_edge_finishing_u16(
                    alpha_u8,
                    feather_px=edge_full.feather_px,
                    choke_px=edge_full.choke_px,
                    gamma=edge_full.matte_gamma,
                ).tobytes()
            if pfmt == "gray8":
                if not edge_full.is_alpha_identity:
                    alpha_u8 = apply_edge_finishing_u8(
                        alpha_u8,
                        feather_px=edge_full.feather_px,
                        choke_px=edge_full.choke_px,
                        gamma=edge_full.matte_gamma,
                    )
                return alpha_u8.tobytes()

            # composite (rgb24) or alpha_video (rgba32): fetch full-res RGB from MediaWorker
            alpha_f32 = apply_edge_finishing_f32(
                alpha_u8,
                feather_px=edge_full.feather_px,
                choke_px=edge_full.choke_px,
                gamma=edge_full.matte_gamma,
            )
            f_res = self._win.supervisor.send_command(
                "media", "media.full_frame", {"index": idx}
            ).result(timeout=30.0)
            f_desc = FrameDescriptor.from_dict(f_res.payload)
            with open_shm_frame(f_desc) as f_view:
                rgb_u8 = (
                    np.frombuffer(f_view, dtype=np.uint8).reshape((f_desc.h, f_desc.w, 3)).copy()
                )
            self._win.supervisor.send_command("media", "shm.ack", {"shm": f_desc.shm})
            if pfmt == "gbrapf32":
                # Float EXR: decontaminate in float sRGB (crop-local), then EOTF
                # to linear and pack with ffmpeg-premultiply compensation.
                if do_defringe:
                    fg_srgb_f32 = rgb_u8.astype(np.float32) * (1.0 / 255.0)
                    roi = _defringe_crop_bounds(alpha_f32, fw, fh)
                    if roi is not None:
                        y0, y1, x0, x1 = roi
                        fg_srgb_f32[y0:y1, x0:x1] = estimate_foreground_rgb_f32(
                            rgb_u8[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1]
                        )
                    rgb_lin = srgb_to_linear_f32(fg_srgb_f32)
                else:
                    rgb_lin = srgb_to_linear_f32(rgb_u8)
                return pack_gbrapf32le(rgb_lin, alpha_f32, request.alpha_mode)
            if do_defringe:
                # Crop-local foreground color decontamination on un-multiplied RGB first
                roi = _defringe_crop_bounds(alpha_f32, fw, fh)
                if roi is not None:
                    y0, y1, x0, x1 = roi
                    rgb_u8[y0:y1, x0:x1] = estimate_foreground_rgb(
                        rgb_u8[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1]
                    )
            if pfmt == "rgba32":
                return apply_alpha_mode_rgba(
                    rgb_u8, alpha_f32, alpha_mode=request.alpha_mode
                ).tobytes()
            # composite (rgb24) over black
            if edge_full.is_alpha_identity:
                comp_u8 = (
                    (rgb_u8.astype(np.uint16) * alpha_u8[:, :, None] + np.uint16(127))
                    // np.uint16(255)
                ).astype(np.uint8)
                return bytes(comp_u8.tobytes())
            tmp_f = rgb_u8.astype(np.float32)
            tmp_f *= alpha_f32[:, :, None]
            np.rint(tmp_f, out=tmp_f)
            np.clip(tmp_f, 0.0, 255.0, out=tmp_f)
            return tmp_f.astype(np.uint8).tobytes()

        try:
            is_sequence_preset = (
                request.mode == "matte" and get_preset_spec(request.preset).is_sequence
            )
        except Exception:
            is_sequence_preset = False
        if layer_scope == "separate":
            existing: list[Path] = []
            parent_dir = request.dest.parent
            if parent_dir.is_dir():
                existing = [p for p in parent_dir.iterdir() if p.name.startswith(request.dest.stem)]
            separate_dests = separate_output_paths(
                request.dest,
                [(oid, layer_names.get(oid, f"Subject {oid}")) for oid in export_obj_ids],
                is_sequence=is_sequence_preset,
                existing=existing,
            )
            export_plan: list[
                tuple[Path, Callable[[int, int, int, str], bytes], tuple[int, ...], bool]
            ] = [
                (
                    dest,
                    frame_provider if frame_provider is not None else _make_default_provider(oid),
                    (oid,),
                    False,
                )
                for oid, dest in zip(export_obj_ids, separate_dests, strict=True)
            ]
        elif layer_scope == "combined":
            export_plan = [
                (
                    request.dest,
                    frame_provider
                    if frame_provider is not None
                    else _make_default_provider(active_obj_id, export_obj_ids),
                    export_obj_ids,
                    False,
                )
            ]
        else:
            export_plan = [
                (
                    request.dest,
                    frame_provider
                    if frame_provider is not None
                    else _make_default_provider(active_obj_id),
                    (active_obj_id,),
                    frame_provider is None,
                )
            ]

        self._win.last_error_message = None
        self._win.last_export_path = None
        self._win.reveal_export_btn.setVisible(False)
        self._win.job_state.begin_exporting(
            request.frame_count, f"Exporting {request.dest.name} (0%)"
        )

        def _force_cancel() -> None:
            if self._win.supervisor.is_running("gpu"):
                self._win._force_stop_matting_worker()
            if self._win.supervisor.is_running("export"):
                try:
                    self._win.supervisor.send_command("export", "export.abort", {}).result(
                        timeout=0.8
                    )
                except Exception:
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("export", timeout=0.4)

        def _run_export(ctx: JobContext) -> None:
            emitted = False
            try:
                # FR-E04 cumulative disk preflight (separate = N outputs).
                est = estimate_export(
                    request.preset,
                    w,
                    h,
                    request.frame_count,
                    fps=fps_num / float(fps_den) if fps_den > 0 else 24.0,
                    mode=request.mode,
                )
                check_free_space(
                    request.dest.parent,
                    est.bytes_est * len(export_plan),
                    reserve_bytes=request.reserve_bytes,
                )
                final_path_str = ""
                for dest, provider, matte_ids, overlapped_ok in export_plan:
                    ctx.check_cancelled()
                    final_path_str = _run_export_one(ctx, dest, provider, matte_ids, overlapped_ok)
                emitted = True
                self._win._export_done_sig.emit(final_path_str)
            except CancelledError:
                emitted = True
                self._win._export_cancelled_sig.emit()
                raise
            except VmtError as exc:
                emitted = True
                self._win._export_failed_sig.emit("Export Failed", format_error_for_user(exc))
                raise
            except Exception as exc:
                emitted = True
                err = exception_to_vmt_error(exc)
                self._win._export_failed_sig.emit("Export Failed", format_error_for_user(err))
                raise
            finally:
                if not emitted:
                    self._win._export_cancelled_sig.emit()

        def _run_export_one(
            ctx: JobContext,
            dest: Path,
            provider: Callable[[int, int, int, str], bytes],
            matte_obj_ids: tuple[int, ...],
            overlapped_ok: bool,
        ) -> str:
            partial_path: Path | None = None
            t0 = time.perf_counter()
            try:
                needs_matte = False
                end_f = request.start_frame + request.frame_count - 1
                if (
                    request.quality == "final"
                    and frame_provider is None
                    and self._win._mask_store is not None
                    and self._win.hardware.ai_ready
                ):
                    store_ref = self._win._mask_store
                    for oid in matte_obj_ids:
                        alpha_set = set(store_ref.list_alpha_frames(obj_id=oid))
                        nonzero_frames = store_ref.list_nonzero_mask_frames(
                            request.start_frame, end_f, obj_id=oid
                        )
                        if any(f not in alpha_set for f in nonzero_frames):
                            needs_matte = True
                            break

                if not self._win.supervisor.is_running("export"):
                    self._win.supervisor.start_worker("export", handshake_timeout=10.0)
                start_res = self._win.supervisor.send_command(
                    "export",
                    "export.start",
                    ExportStartCmd(
                        mode=request.mode,
                        preset=request.preset,
                        dest=str(dest),
                        w=w,
                        h=h,
                        fps_num=fps_num,
                        fps_den=fps_den,
                        frame_count=request.frame_count,
                        source_path=str(info["path"]) if info.get("path") is not None else None,
                        timecode=str(info["timecode"])
                        if info.get("timecode") is not None
                        else None,
                        color_tags=dict(info["color"])
                        if isinstance(info.get("color"), dict)
                        else None,
                        sample_aspect_ratio=str(info["sample_aspect_ratio"])
                        if info.get("sample_aspect_ratio") is not None
                        else None,
                        source_audio_codec=(
                            str(info["audio"][0]["codec"])
                            if isinstance(info.get("audio"), list)
                            and info["audio"]
                            and isinstance(info["audio"][0], dict)
                            and info["audio"][0].get("codec")
                            else None
                        ),
                        overwrite=request.overwrite,
                        reserve_bytes=request.reserve_bytes,
                        layer_scope=layer_scope,
                        target_obj_ids=tuple(export_obj_ids),
                    ).to_dict(),
                ).result(timeout=15.0)
                partial_path = Path(str(start_res.payload["partial_path"]))
                session.register_partial(partial_path)

                if (
                    overlapped_ok
                    and needs_matte
                    and request.mode == "matte"
                    and self._win._mask_store is not None
                ):
                    # Overlapped GPU matting + CPU FFmpeg export (v0.2-B, D-07 single GPU worker)
                    self._win._status_msg_sig.emit("Refining matte & exporting…")
                    frame_q: queue.Queue[tuple[int, NDArray[np.uint8]] | None] = queue.Queue(
                        maxsize=8
                    )
                    consumer_err: list[BaseException] = []

                    def _export_consumer() -> None:
                        try:
                            with ShmSenderChannel(session.session_id, "export") as chan:
                                inflight: deque[tuple[int, Future[Message]]] = deque()

                                def _drain_one() -> None:
                                    done_offset, fut = inflight.popleft()
                                    ack_res = fut.result(timeout=15.0)
                                    chan.ack(str(ack_res.payload["ack"]))
                                    done = done_offset + 1
                                    elapsed = max(1e-6, time.perf_counter() - t0)
                                    eta_s = (elapsed / done) * (request.frame_count - done)
                                    ctx.report_progress(done, request.frame_count, eta_s=eta_s)
                                    self._win._export_progress_sig.emit(
                                        done, request.frame_count, f"ETA {eta_s:.1f}s"
                                    )

                                while True:
                                    if ctx.cancelled:
                                        return
                                    try:
                                        item = frame_q.get(timeout=0.05)
                                    except queue.Empty:
                                        continue
                                    if item is None:
                                        while inflight and not ctx.cancelled:
                                            _drain_one()
                                        return
                                    offset, full_alpha = item
                                    if is_png16:
                                        payload_bytes = apply_edge_finishing_u16(
                                            full_alpha,
                                            feather_px=edge_full.feather_px,
                                            choke_px=edge_full.choke_px,
                                            gamma=edge_full.matte_gamma,
                                        ).tobytes()
                                    else:
                                        if not edge_full.is_alpha_identity:
                                            full_alpha = apply_edge_finishing_u8(
                                                full_alpha,
                                                feather_px=edge_full.feather_px,
                                                choke_px=edge_full.choke_px,
                                                gamma=edge_full.matte_gamma,
                                            )
                                        payload_bytes = full_alpha.tobytes()
                                    desc = chan.send_frame(
                                        payload_bytes, w=w, h=h, fmt=fmt, timeout_sec=5.0
                                    )
                                    fut = self._win.supervisor.send_command(
                                        "export",
                                        "export.frame",
                                        {"index": offset, "frame": desc.to_dict()},
                                    )
                                    inflight.append((offset, fut))
                                    while len(inflight) >= _MAX_INFLIGHT_EXPORT_FRAMES:
                                        _drain_one()
                        except BaseException as exc:
                            consumer_err.append(exc)

                    consumer_thread = threading.Thread(
                        target=_export_consumer, name="vmt-export-pipe", daemon=True
                    )
                    consumer_thread.start()

                    def _on_finalized(fidx: int, full_alpha: NDArray[np.uint8]) -> None:
                        offset = fidx - request.start_frame
                        while not ctx.cancelled and not consumer_err:
                            try:
                                frame_q.put((offset, full_alpha), timeout=0.05)
                                return
                            except queue.Full:
                                continue
                        if consumer_err:
                            raise consumer_err[0]
                        raise CancelledError("Export cancelled during matting")

                    try:
                        _cnt, cancelled_matte = self._win._run_matting_range_blocking(
                            ctx,
                            session,
                            self._win._mask_store,
                            request.start_frame,
                            end_f,
                            w,
                            h,
                            request.matting_budget_mp,
                            on_finalized_frame=_on_finalized,
                            obj_id=matte_obj_ids[0] if matte_obj_ids else active_obj_id,
                        )
                        if cancelled_matte or ctx.cancelled:
                            raise CancelledError("Export cancelled during matting")
                        while not ctx.cancelled and not consumer_err:
                            try:
                                frame_q.put(None, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                    finally:
                        if ctx.cancelled or consumer_err:
                            with contextlib.suppress(queue.Empty):
                                while True:
                                    frame_q.get_nowait()
                            with contextlib.suppress(queue.Full):
                                frame_q.put_nowait(None)
                        consumer_thread.join(timeout=30.0)
                    if consumer_err:
                        raise consumer_err[0]
                else:
                    if needs_matte and self._win._mask_store is not None:
                        self._win._status_msg_sig.emit("Refining matte…")
                        for oid in matte_obj_ids:
                            _cnt, cancelled_matte = self._win._run_matting_range_blocking(
                                ctx,
                                session,
                                self._win._mask_store,
                                request.start_frame,
                                end_f,
                                w,
                                h,
                                request.matting_budget_mp,
                                obj_id=oid,
                            )
                            if cancelled_matte or ctx.cancelled:
                                raise CancelledError("Export cancelled during matting")

                    with ShmSenderChannel(session.session_id, "export") as chan:
                        inflight_std: deque[tuple[int, Future[Message]]] = deque()
                        last_prog_emit = 0.0

                        def _drain_std_one() -> None:
                            nonlocal last_prog_emit
                            done_offset, fut = inflight_std.popleft()
                            ack_res = fut.result(timeout=15.0)
                            chan.ack(str(ack_res.payload["ack"]))
                            done = done_offset + 1
                            now_p = time.perf_counter()
                            if done == request.frame_count or (now_p - last_prog_emit) >= 0.065:
                                last_prog_emit = now_p
                                elapsed = max(1e-6, now_p - t0)
                                eta_s = (elapsed / done) * (request.frame_count - done)
                                ctx.report_progress(done, request.frame_count, eta_s=eta_s)
                                self._win._export_progress_sig.emit(
                                    done, request.frame_count, f"ETA {eta_s:.1f}s"
                                )

                        for offset in range(request.frame_count):
                            ctx.check_cancelled()
                            raw = provider(request.start_frame + offset, w, h, fmt)
                            desc = chan.send_frame(raw, w=w, h=h, fmt=fmt, timeout_sec=5.0)
                            fut = self._win.supervisor.send_command(
                                "export",
                                "export.frame",
                                {"index": offset, "frame": desc.to_dict()},
                            )
                            inflight_std.append((offset, fut))
                            while len(inflight_std) >= _MAX_INFLIGHT_EXPORT_FRAMES:
                                _drain_std_one()

                        while inflight_std:
                            ctx.check_cancelled()
                            _drain_std_one()

                ctx.check_cancelled()
                fin = self._win.supervisor.send_command("export", "export.finish", {}).result(
                    timeout=30.0
                )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                return str(fin.payload["path"])
            except BaseException:
                with contextlib.suppress(Exception):
                    if self._win.supervisor.is_running("export"):
                        self._win.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                raise

        job_id = self._win.jobs.submit(
            f"Export {request.dest.name}",
            _run_export,
            on_force_cancel=_force_cancel,
        )
        self._win._active_job_id = job_id
        return job_id

    def cancel_active_job(self) -> None:
        job_id = self._win._active_job_id
        if job_id is None:
            return
        self._win._cancelling_track = True
        self._win._cancelling_matte = True
        self._win.job_state.begin_cancelling()
        threading.Thread(
            target=lambda: self._win.jobs.cancel(job_id, kill_timeout_sec=0.6),
            name="vmt-cancel",
            daemon=True,
        ).start()

    def _on_export_progress_ui(self, done: int, total: int, eta_text: str) -> None:
        self._win.export_progress_bar.setMaximum(max(1, total))
        self._win.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self._win.jobs_label.setText(f"Exporting {pct}% · {eta_text}")

    def _reset_export_bar(self) -> None:
        self._win._active_job_id = None
        self._win.job_state.finish("Ready")

    def _on_export_done_ui(self, final_path_str: str) -> None:
        self._win.last_export_path = Path(final_path_str)
        self._win._reset_export_bar()
        self._win.reveal_export_btn.setVisible(True)
        self._win.jobs_label.setText(f"Exported {self._win.last_export_path.name}")

    def _on_export_cancelled_ui(self) -> None:
        self._win._reset_export_bar()
        self._win.jobs_label.setText("Export cancelled")

    def _on_export_failed_ui(self, title: str, message: str) -> None:
        self._win._reset_export_bar()
        self._win._show_error(title, message)
