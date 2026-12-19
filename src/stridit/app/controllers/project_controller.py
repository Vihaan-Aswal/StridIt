"""Project save/load/relink and crash-safe autosave controller (v0.2-A)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtWidgets import (
    QFileDialog,
)

from stridit.core.errors import (
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from stridit.core.ipc_schemas import parse_obj_id
from stridit.pipeline.compositing import EdgeSettings
from stridit.pipeline.mask_store import KeyFlag
from stridit.pipeline.project import (
    ProjectLockedKey,
    ProjectMediaRef,
    ProjectPrompt,
    ProjectSettings,
    VmtProject,
    autosave_path,
    decode_mask_b64,
    encode_mask_b64,
    find_autosave,
    load_project,
    relink_project_media,
    save_project,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow


class ProjectController:
    """Project save/load/relink and crash-safe autosave controller (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def build_project(self) -> VmtProject:
        """Build a ``VmtProject`` snapshot from the active clip, prompts, and locked keys."""
        if self._win.current_source_info is None:
            raise RuntimeError("No open clip for project save")
        src_path = Path(str(self._win.current_source_info["path"]))
        if self._win._cached_media_ref is None or self._win._cached_media_ref.path != str(src_path):
            self._win._cached_media_ref = ProjectMediaRef.from_file(src_path)
        media_ref = self._win._cached_media_ref

        active_obj_id = parse_obj_id(getattr(self._win, "_active_obj_id", 1))

        prompts: list[ProjectPrompt] = []
        prompts_by_obj: dict[
            int,
            dict[
                int, tuple[list[tuple[float, float, int]], tuple[float, float, float, float] | None]
            ],
        ] = {active_obj_id: self._win._frame_prompts}
        prompts_by_obj.update(getattr(self._win, "_prompts_by_obj", {}) or {})
        for oid in sorted(prompts_by_obj):
            for fidx, (pts, box) in sorted(prompts_by_obj[oid].items()):
                prompts.append(ProjectPrompt(frame=fidx, points=tuple(pts), box=box, obj_id=oid))

        locked_keys: list[ProjectLockedKey] = []
        if self._win._mask_store is not None:
            layer_obj_ids = [
                layer.obj_id for layer in getattr(self._win, "_subject_layers", ()) or ()
            ]
            obj_ids = sorted(set(layer_obj_ids) | set(self._win._mask_store.list_obj_ids()))
            for oid in obj_ids:
                for fidx, flag in sorted(self._win._mask_store.list_states(obj_id=oid).items()):
                    if flag != "locked":
                        continue
                    mask_u8 = self._win._mask_store.get_mask(fidx, obj_id=oid)
                    if mask_u8 is None:
                        continue
                    locked_keys.append(
                        ProjectLockedKey(
                            frame=fidx,
                            width=self._win._mask_store.width,
                            height=self._win._mask_store.height,
                            mask_rle_zlib_base64=encode_mask_b64(mask_u8),
                            obj_id=oid,
                        )
                    )

        es = self._win.inspector_panel.edge_settings()
        settings = ProjectSettings(
            quality=self._win.config.quality_default,
            preset=self._win.config.matte_preset_default,
            matting_budget_mp=self._win.tools_panel.selected_matting_budget_mp(),
            refine_edges=self._win.config.refine_edges,
            in_frame=self._win.in_frame,
            out_frame=self._win.out_frame,
            edge_feather_px=es.feather_px,
            edge_choke_px=es.choke_px,
            matte_gamma=es.matte_gamma,
            defringe_enabled=es.defringe_enabled,
        )
        layers = tuple(getattr(self._win, "_subject_layers", ()) or ())
        return VmtProject(
            version=2,
            media=media_ref,
            prompts=tuple(prompts),
            locked_keys=tuple(locked_keys),
            settings=settings,
            layers=layers,
            active_obj_id=active_obj_id,
        )

    def save_project_file(self, path: Path) -> Path:
        """Atomically save the current session to ``path`` (M4-06, FR-S03)."""
        proj = self._win.build_project()
        save_project(path, proj)
        self._win._project_path = path
        self._win._project_dirty = False
        self._win.jobs_label.setText(f"Saved {path.name}")
        return path

    def _apply_project_data(self, proj: VmtProject) -> None:
        # Restore v2 layers/active first so prompt/strip dicts route per-object.
        self._win._set_subject_layers(proj.effective_layers, proj.active_obj_id, mark_dirty=False)
        active_obj_id = parse_obj_id(getattr(self._win, "_active_obj_id", 1))
        self._win._frame_prompts.clear()
        self._win._prompts_by_obj.clear()
        for p in proj.prompts:
            target = (
                self._win._frame_prompts
                if p.obj_id == active_obj_id
                else self._win._prompts_by_obj.setdefault(p.obj_id, {})
            )
            target[p.frame] = (list(p.points), p.box)

        if self._win._mask_store is not None and proj.locked_keys:
            batch_by_obj: dict[int, dict[int, tuple[NDArray[np.uint8], KeyFlag]]] = {}
            for lk in proj.locked_keys:
                w = lk.width if lk.width > 0 else self._win._mask_store.width
                h = lk.height if lk.height > 0 else self._win._mask_store.height
                mask_u8 = decode_mask_b64(lk.mask_rle_zlib_base64, width=w, height=h)
                if mask_u8.shape != (self._win._mask_store.height, self._win._mask_store.width):
                    mask_u8 = np.ascontiguousarray(
                        cv2.resize(
                            mask_u8,
                            (self._win._mask_store.width, self._win._mask_store.height),
                            interpolation=cv2.INTER_NEAREST,
                        ),
                        dtype=np.uint8,
                    )
                batch_by_obj.setdefault(lk.obj_id, {})[lk.frame] = (mask_u8, "locked")
                if lk.obj_id == active_obj_id:
                    self._win._strip_states[lk.frame] = "locked"
            for oid, batch_put in batch_by_obj.items():
                self._win._mask_store.put_masks_batch(batch_put, force=True, obj_id=oid)
            self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)

        self._win.in_frame = proj.settings.in_frame
        self._win.out_frame = proj.settings.out_frame
        self._win.playback.set_range(self._win.in_frame, self._win.out_frame)
        self._win.timeline_bar.set_range(self._win.in_frame, self._win.out_frame)
        self._win.tools_panel.set_matting_budget_mp(proj.settings.matting_budget_mp)
        self._win.inspector_panel.set_edge_settings(
            EdgeSettings(
                feather_px=proj.settings.edge_feather_px,
                choke_px=proj.settings.edge_choke_px,
                matte_gamma=proj.settings.matte_gamma,
                defringe_enabled=proj.settings.defringe_enabled,
            ),
            emit=True,
        )

    def _finish_load_project(
        self,
        proj: VmtProject,
        path: Path,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        media_path = Path(proj.media.path)
        if not media_path.is_file():
            resolved: Path | None = None
            if relink_resolver is not None:
                resolved = relink_resolver(proj)
            elif self._win._show_error_dialogs:
                chosen, _ = QFileDialog.getOpenFileName(
                    self._win,
                    f"Relink Missing Media ({media_path.name})",
                    "",
                    "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All Files (*)",
                )
                if chosen:
                    resolved = Path(chosen)
            if resolved is None or not relink_project_media(proj, resolved):
                self._win._show_error(
                    "Missing Media",
                    f"Source video '{media_path.name}' was not found or did not match.",
                )
                return False
            media_path = resolved

        self._win._pending_project = proj
        self._win._project_path = (
            path if path != autosave_path(self._win.workspace.data_root) else None
        )
        self._win.open_video(media_path)
        return True

    def load_project_file(
        self,
        path: Path,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        """Load a ``.vmt.json`` project, relinking missing media if needed (M4-06, T-U05)."""
        try:
            proj = load_project(path)
        except VmtError as exc:
            self._win._show_error("Cannot Open Project", format_error_for_user(exc))
            return False
        return self._win._finish_load_project(proj, path, relink_resolver=relink_resolver)

    def load_project_file_async(self, path: Path) -> None:
        """Parse ``.vmt.json`` off the Qt main thread before opening media (M4-06)."""
        self._win.jobs_label.setText(f"Opening {path.name}…")

        def _bg() -> None:
            try:
                proj = load_project(path)
                self._win._project_loaded_sig.emit(proj, str(path))
            except VmtError as exc:
                self._win._project_load_failed_sig.emit(
                    "Cannot Open Project", format_error_for_user(exc)
                )
            except Exception as exc:
                self._win._project_load_failed_sig.emit(
                    "Cannot Open Project", format_error_for_user(exception_to_vmt_error(exc))
                )

        threading.Thread(target=_bg, name="vmt-open-project", daemon=True).start()

    def _on_project_loaded_ui(self, proj_obj: object, path_str: str) -> None:
        proj: VmtProject = proj_obj  # type: ignore[assignment]
        self._win._finish_load_project(proj, Path(path_str))

    def _on_project_load_failed_ui(self, title: str, message: str) -> None:
        self._win.jobs_label.setText("Ready")
        self._win._show_error(title, message)

    def write_autosave(self) -> Path | None:
        """Write crash-safe autosave under ``data_root/autosave/`` (M4-06)."""
        if self._win.current_source_info is None:
            return None
        p = autosave_path(self._win.workspace.data_root)
        proj = self._win.build_project()
        save_project(p, proj)
        self._win._project_dirty = False
        return p

    def _on_autosave_timer(self) -> None:
        if self._win._project_dirty and self._win.current_source_info is not None:
            try:
                self._win.write_autosave()
            except Exception:
                logger.warning("Autosave failed", exc_info=True)

    def has_recoverable_autosave(self) -> bool:
        return find_autosave(self._win.workspace.data_root) is not None

    def recover_autosave(
        self,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        p = find_autosave(self._win.workspace.data_root)
        if p is None:
            return False
        return self._win.load_project_file(p, relink_resolver=relink_resolver)
