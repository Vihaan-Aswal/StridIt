"""Prompt capture, brush/eraser commits, undo/redo, and range mask edits (v0.2-A)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.app.ui.dialogs_base import show_confirm
from stridit.app.viewer import ToolMode
from stridit.core.ipc_schemas import parse_obj_id
from stridit.pipeline.mask_edit import (
    BatchMaskEdit,
    DirtyRoi,
    MaskPatchEdit,
    PromptEdit,
    apply_patch,
    make_mask_patch_edit,
)
from stridit.pipeline.mask_store import KeyFlag
from stridit.pipeline.segments import (
    SegmentPlan,
    find_mask_gaps,
    plan_segments,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow


class EditController:
    """Prompt capture, brush/eraser commits, undo/redo, and range mask edits (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _active_obj_id(self) -> int:
        return parse_obj_id(getattr(self._win, "_active_obj_id", 1))

    def _active_layer_name(self) -> str:
        for layer in self._win._subject_layers:
            if layer.obj_id == self._active_obj_id():
                return str(layer.name)
        return "Active layer"

    def _active_layer_locked(self) -> bool:
        for layer in self._win._subject_layers:
            if layer.obj_id == self._active_obj_id():
                return bool(layer.locked)
        return False

    def _block_if_active_locked(self) -> bool:
        """Reject prompt/brush edits on a locked active layer with status feedback."""
        if not self._active_layer_locked():
            return False
        message = f"Layer '{self._active_layer_name()}' is locked. Unlock it to edit."
        self._win.statusBar().showMessage(message, 4000)
        self._win.viewer_panel.last_locked_block_message = message
        return True

    def _on_tool_selected(self, mode_str: str) -> None:
        mode: ToolMode = mode_str  # type: ignore[assignment]
        self._win.viewer_panel.set_tool_mode(mode)
        self._win.tools_panel.set_tool_mode(mode)

    def _on_point_prompted(self, px: float, py: float, label: int) -> None:
        if self._block_if_active_locked():
            return
        if not self._win.hardware.ai_ready:
            self._win._show_error(
                "AI Unavailable", self._win.ai_disabled_reason or "GPU unavailable."
            )
            return
        if self._win.current_source_info is None or self._win._mask_store is None:
            return
        idx = self._win.playback.current_frame
        active_obj_id = self._active_obj_id()
        pts, box = self._win._frame_prompts.get(idx, ([], None))
        if not pts and box is None and idx not in self._win._frame_seed_masks:
            existing = self._win._mask_store.get_mask(idx, obj_id=active_obj_id)
            if existing is not None and int(np.count_nonzero(existing)) > 0:
                self._win._frame_seed_masks[idx] = existing.copy()
        new_pts = [*pts, (px, py, label)]
        self._win._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(new_pts),
                after_box=box,
                obj_id=active_obj_id,
            )
        )
        self._win._update_undo_redo_actions()
        self._win._frame_prompts[idx] = (new_pts, box)
        self._win.viewer_panel.set_show_unmasked_hint(False)
        self._win.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
        self._win._run_prompt_async(idx)

    def _on_prompt_stroke_finished(self, sampled_obj: object, label: int) -> None:
        if self._block_if_active_locked():
            return
        if not self._win.hardware.ai_ready:
            self._win._show_error(
                "AI Unavailable", self._win.ai_disabled_reason or "GPU unavailable."
            )
            return
        if self._win.current_source_info is None or self._win._mask_store is None:
            return
        sampled: list[tuple[float, float]] = sampled_obj  # type: ignore[assignment]
        if not sampled:
            return
        idx = self._win.playback.current_frame
        active_obj_id = self._active_obj_id()
        pts, box = self._win._frame_prompts.get(idx, ([], None))
        if not pts and box is None and idx not in self._win._frame_seed_masks:
            existing = self._win._mask_store.get_mask(idx, obj_id=active_obj_id)
            if existing is not None and int(np.count_nonzero(existing)) > 0:
                self._win._frame_seed_masks[idx] = existing.copy()
        new_pts = [*pts, *[(x, y, label) for x, y in sampled]]
        self._win._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(new_pts),
                after_box=box,
                obj_id=active_obj_id,
            )
        )
        self._win._update_undo_redo_actions()
        self._win._frame_prompts[idx] = (new_pts, box)
        self._win.viewer_panel.set_show_unmasked_hint(False)
        self._win.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
        self._win._run_prompt_async(idx)

    def _on_box_prompted(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if self._block_if_active_locked():
            return
        if not self._win.hardware.ai_ready:
            self._win._show_error(
                "AI Unavailable", self._win.ai_disabled_reason or "GPU unavailable."
            )
            return
        if self._win.current_source_info is None or self._win._mask_store is None:
            return
        idx = self._win.playback.current_frame
        pts, box = self._win._frame_prompts.get(idx, ([], None))
        new_box = (x0, y0, x1, y1)
        self._win._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(pts),
                after_box=new_box,
                obj_id=self._active_obj_id(),
            )
        )
        self._win._update_undo_redo_actions()
        self._win._frame_prompts[idx] = (pts, new_box)
        self._win.viewer_panel.set_show_unmasked_hint(False)
        self._win.viewer_panel.set_prompts(pts, new_box, frame_index=idx)
        self._win._run_prompt_async(idx)

    def _on_brush_stroke_started(self) -> None:
        if self._win._mask_store is None:
            return
        if self._block_if_active_locked():
            self._win._pre_stroke_mask = None
            return
        self._win.viewer_panel.set_show_unmasked_hint(False)
        idx = self._win.playback.current_frame
        active_obj_id = self._active_obj_id()
        self._win._pre_stroke_obj_id = active_obj_id
        alpha = self._win._mask_store.get_alpha(idx, obj_id=active_obj_id)
        if alpha is not None:
            self._win._pre_stroke_mask = alpha.copy()
            self._win._pre_stroke_target = "alpha"
            self._win._pre_stroke_had_alpha = True
        else:
            existing = self._win._mask_store.get_mask(idx, obj_id=active_obj_id)
            self._win._pre_stroke_mask = (
                existing.copy()
                if existing is not None
                else np.zeros(
                    (self._win._mask_store.height, self._win._mask_store.width), dtype=np.uint8
                )
            )
            self._win._pre_stroke_target = "mask"
            self._win._pre_stroke_had_alpha = False
        self._win._pre_stroke_key_flag = self._win._mask_store.get_key_flag(
            idx, obj_id=active_obj_id
        )
        self._win._pre_stroke_strip_state = self._win._strip_states.get(idx)
        cur_vm = self._win.viewer_panel._mask_u8
        if cur_vm is None or cur_vm.shape != self._win._pre_stroke_mask.shape:
            self._win.viewer_panel.set_mask(self._win._pre_stroke_mask.copy())

    def _on_brush_stroke_finished(self, edited_obj: object, roi_obj: object) -> None:
        if self._win._mask_store is None or self._win._pre_stroke_mask is None:
            return
        idx = self._win.playback.current_frame
        edited_u8: NDArray[np.uint8] = edited_obj  # type: ignore[assignment]
        roi: DirtyRoi = roi_obj  # type: ignore[assignment]
        before_u8 = self._win._pre_stroke_mask
        if edited_u8.shape != before_u8.shape:
            edited_u8 = np.ascontiguousarray(
                cv2.resize(
                    edited_u8,
                    (before_u8.shape[1], before_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.uint8,
            )
        stroke_obj_id = parse_obj_id(getattr(self._win, "_pre_stroke_obj_id", 1))
        patch = make_mask_patch_edit(
            idx,
            self._win._pre_stroke_target,
            before_u8,
            edited_u8,
            roi,
            prev_key_flag=self._win._pre_stroke_key_flag,
            prev_strip_state=self._win._pre_stroke_strip_state,
            had_alpha_before=self._win._pre_stroke_had_alpha,
            obj_id=stroke_obj_id,
        )
        self._win._undo_stack.push(patch)
        self._win._update_undo_redo_actions()
        self._win._pre_stroke_mask = None

        if self._win._pre_stroke_target == "alpha":
            self._win._mask_store.put_alpha(idx, edited_u8, obj_id=stroke_obj_id)
            self._win._mask_store.delete_crop_alpha(idx, obj_id=stroke_obj_id)
            bin_u8 = np.ascontiguousarray((edited_u8 > 127).astype(np.uint8) * np.uint8(255))
            self._win._mask_store.put_mask(
                idx, bin_u8, key_flag="locked", force=True, obj_id=stroke_obj_id
            )
        else:
            self._win._mask_store.put_mask(
                idx, edited_u8, key_flag="locked", force=True, obj_id=stroke_obj_id
            )
            self._win._mask_store.delete_alpha(idx, obj_id=stroke_obj_id)

        self._win._dirty_matte_frames.add((stroke_obj_id, idx))
        self._win._strip_states[idx] = "locked"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)

    def _prompts_for_obj(
        self, obj_id: int
    ) -> dict[int, tuple[list[tuple[float, float, int]], tuple[float, float, float, float] | None]]:
        if obj_id == self._active_obj_id():
            return self._win._frame_prompts
        return self._win._prompts_by_obj.setdefault(obj_id, {})

    def _seeds_for_obj(self, obj_id: int) -> dict[int, NDArray[np.uint8]]:
        if obj_id == self._active_obj_id():
            return self._win._frame_seed_masks
        return self._win._seeds_by_obj.setdefault(obj_id, {})

    def _apply_prompt_state(
        self,
        idx: int,
        pts: list[tuple[float, float, int]],
        box: tuple[float, float, float, float] | None,
        *,
        obj_id: int | None = None,
    ) -> None:
        target_obj_id = self._active_obj_id() if obj_id is None else parse_obj_id(obj_id)
        is_active = target_obj_id == self._active_obj_id()
        prompts = self._prompts_for_obj(target_obj_id)
        if pts or box is not None:
            prompts[idx] = (pts, box)
            self._win._prompt_reset_frames.add(idx)
            if is_active:
                self._win.viewer_panel.set_prompts(pts, box, frame_index=idx)
                if self._win.hardware.ai_ready:
                    self._win._run_prompt_async(idx)
        else:
            prompts.pop(idx, None)
            self._win._prompt_reset_frames.add(idx)
            if is_active:
                self._win.viewer_panel.set_prompts([], None, frame_index=idx)
            seed = self._seeds_for_obj(target_obj_id).pop(idx, None)
            if seed is not None and self._win._mask_store is not None:
                self._win._mask_store.put_mask(
                    idx, seed, key_flag="ai", force=True, obj_id=target_obj_id
                )
                if is_active:
                    self._win._strip_states[idx] = "ai"
                    self._win.viewer_panel.set_mask(seed)
            else:
                if is_active:
                    self._win.viewer_panel.set_mask(None)
                if self._win._mask_store is not None:
                    self._win._mask_store.delete_mask(idx, obj_id=target_obj_id)
                if is_active:
                    self._win._strip_states.pop(idx, None)
            if is_active:
                self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)

    def _apply_patch_record(
        self,
        rec: MaskPatchEdit,
        *,
        reverse: bool,
    ) -> tuple[bool, NDArray[np.uint8] | None]:
        """Apply a single patch edit to its own ``obj_id``; returns ``(applied, mask)``."""
        if self._win._mask_store is None:
            return False, None
        idx = rec.frame_idx
        rec_obj_id = parse_obj_id(rec.obj_id)
        is_active = rec_obj_id == self._active_obj_id()
        self._win._dirty_matte_frames.add((rec_obj_id, idx))
        target_flag_raw = rec.prev_key_flag if reverse else rec.new_key_flag
        target_state = rec.prev_strip_state if reverse else rec.new_strip_state

        if target_flag_raw is None:
            self._win._mask_store.delete_mask(idx, obj_id=rec_obj_id)
            if is_active:
                self._win._strip_states.pop(idx, None)
            return True, None

        patch_bytes = rec.before_zlib if reverse else rec.after_zlib
        kflag: KeyFlag = "locked" if target_flag_raw == "locked" else "ai"
        if rec.target == "alpha":
            cur = self._win._mask_store.get_alpha(idx, obj_id=rec_obj_id)
            base = (
                cur
                if cur is not None
                else np.zeros(
                    (self._win._mask_store.height, self._win._mask_store.width), dtype=np.uint8
                )
            )
            restored = apply_patch(base, rec.roi, patch_bytes)
            self._win._mask_store.put_alpha(idx, restored, obj_id=rec_obj_id)
            bin_u8 = np.ascontiguousarray((restored > 127).astype(np.uint8) * np.uint8(255))
            self._win._mask_store.put_mask(
                idx, bin_u8, key_flag=kflag, force=True, obj_id=rec_obj_id
            )
        else:
            cur = self._win._mask_store.get_mask(idx, obj_id=rec_obj_id)
            base = (
                cur
                if cur is not None
                else np.zeros(
                    (self._win._mask_store.height, self._win._mask_store.width), dtype=np.uint8
                )
            )
            restored = apply_patch(base, rec.roi, patch_bytes)
            self._win._mask_store.put_mask(
                idx, restored, key_flag=kflag, force=True, obj_id=rec_obj_id
            )
            self._win._mask_store.delete_alpha(idx, obj_id=rec_obj_id)

        if is_active:
            if target_state is None:
                self._win._strip_states.pop(idx, None)
            else:
                self._win._strip_states[idx] = target_state
        return True, restored

    def _apply_batch_edit(self, rec: BatchMaskEdit, *, reverse: bool) -> None:
        if self._win._mask_store is None:
            return
        items = tuple(reversed(rec.edits)) if reverse else rec.edits
        cur_f = self._win.playback.current_frame
        active_obj_id = self._active_obj_id()
        cur_touched = False
        cur_inactive_touched = False
        cur_viewer_mask: NDArray[np.uint8] | None = None
        to_delete_by_obj: dict[int, list[int]] = {}
        to_put_by_obj: dict[int, dict[int, tuple[NDArray[np.uint8], KeyFlag]]] = {}
        h, w = self._win._mask_store.height, self._win._mask_store.width

        for item in items:
            idx = item.frame_idx
            item_obj_id = parse_obj_id(item.obj_id)
            is_active = item_obj_id == active_obj_id
            self._win._dirty_matte_frames.add((item_obj_id, idx))
            if not is_active and idx == cur_f:
                cur_inactive_touched = True
            target_flag_raw = item.prev_key_flag if reverse else item.new_key_flag
            target_state = item.prev_strip_state if reverse else item.new_strip_state
            if target_flag_raw is None:
                to_delete_by_obj.setdefault(item_obj_id, []).append(idx)
                if is_active:
                    self._win._strip_states.pop(idx, None)
                    if idx == cur_f:
                        cur_touched = True
                        cur_viewer_mask = None
                continue
            if item.target == "alpha":
                ok, res = self._win._apply_patch_record(item, reverse=reverse)
                if ok and is_active and idx == cur_f:
                    cur_touched = True
                    cur_viewer_mask = res
                continue
            patch_bytes = item.before_zlib if reverse else item.after_zlib
            base = np.zeros((h, w), dtype=np.uint8)
            restored = apply_patch(base, item.roi, patch_bytes)
            kflag: KeyFlag = "locked" if target_flag_raw == "locked" else "ai"
            to_put_by_obj.setdefault(item_obj_id, {})[idx] = (restored, kflag)
            if is_active:
                if target_state is None:
                    self._win._strip_states.pop(idx, None)
                else:
                    self._win._strip_states[idx] = target_state
                if idx == cur_f:
                    cur_touched = True
                    cur_viewer_mask = restored

        for oid, frames_to_delete in to_delete_by_obj.items():
            self._win._mask_store.delete_frames_batch(frames_to_delete, obj_id=oid)
        for oid, masks_to_put in to_put_by_obj.items():
            items_list = list(masks_to_put.items())
            for offset in range(0, len(items_list), 64):
                chunk = dict(items_list[offset : offset + 64])
                self._win._mask_store.put_masks_batch(
                    chunk, force=True, delete_alpha=True, obj_id=oid
                )
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if cur_inactive_touched:
            self._win._refresh_viewer_layers_current()
        elif cur_touched:
            self._win.viewer_panel.set_mask(cur_viewer_mask)

    def _apply_history_step(self, *, redo: bool) -> bool:
        """Apply one undo (``redo=False``) or redo (``redo=True``) record."""
        rec = self._win._undo_stack.redo() if redo else self._win._undo_stack.undo()
        if rec is None:
            return False
        if isinstance(rec, PromptEdit):
            if self._win.playback.current_frame != rec.frame_idx:
                self._win.playback.set_current_frame(rec.frame_idx, emit=True)
            pts = list(rec.after_points) if redo else list(rec.before_points)
            box = rec.after_box if redo else rec.before_box
            self._win._apply_prompt_state(rec.frame_idx, pts, box, obj_id=rec.obj_id)
            self._win._project_dirty = True
            return True

        if isinstance(rec, BatchMaskEdit):
            self._win._apply_batch_edit(rec, reverse=not redo)
            self._win._project_dirty = True
            return True

        ok, restored = self._win._apply_patch_record(rec, reverse=not redo)
        if not ok:
            return False
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == rec.frame_idx:
            if parse_obj_id(rec.obj_id) == self._active_obj_id():
                self._win.viewer_panel.set_mask(restored)
            else:
                self._win._refresh_viewer_layers_current()
        self._win._project_dirty = True
        return True

    def undo_edit(self) -> bool:
        """Revert the most recent mask brush/eraser, range, or prompt edit (M4-04, T-U03)."""
        ok = self._apply_history_step(redo=False)
        self._win._update_undo_redo_actions()
        self._win.statusBar().showMessage("Undid last edit." if ok else "Nothing to undo.", 2500)
        return ok

    def redo_edit(self) -> bool:
        """Re-apply the most recently undone mask, range, or prompt edit (M4-04, T-U03)."""
        ok = self._apply_history_step(redo=True)
        self._win._update_undo_redo_actions()
        self._win.statusBar().showMessage("Redid edit." if ok else "Nothing to redo.", 2500)
        return ok

    def _active_range_bounds(self) -> tuple[int, int]:
        total = (
            int(self._win.current_source_info.get("frame_count", 0))
            if self._win.current_source_info
            else 0
        )
        if total <= 0:
            return 0, -1
        lo = 0 if self._win.in_frame is None else max(0, min(self._win.in_frame, total - 1))
        hi = (
            total - 1
            if self._win.out_frame is None
            else max(0, min(self._win.out_frame, total - 1))
        )
        return (lo, hi) if lo <= hi else (hi, lo)

    def clear_frame_mask(self, frame_idx: int | None = None) -> bool:
        """Delete binary mask, soft alpha, key flag, and prompts on ``frame_idx`` (M4-05)."""
        if self._win._mask_store is None:
            return False
        if self._block_if_active_locked():
            return False
        active_obj_id = self._active_obj_id()
        idx = self._win.playback.current_frame if frame_idx is None else frame_idx
        h, w = self._win._mask_store.height, self._win._mask_store.width
        before = self._win._mask_store.get_mask(idx, obj_id=active_obj_id)
        prev_flag = self._win._mask_store.get_key_flag(idx, obj_id=active_obj_id)
        prev_strip = self._win._strip_states.get(idx)
        before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
        after_u8 = np.zeros((h, w), dtype=np.uint8)
        patch = make_mask_patch_edit(
            idx,
            "mask",
            before_u8,
            after_u8,
            (0, 0, w, h),
            prev_key_flag=prev_flag,
            prev_strip_state=prev_strip,
            new_key_flag=None,
            new_strip_state=None,
            obj_id=active_obj_id,
        )
        self._win._undo_stack.push(patch)
        self._win._update_undo_redo_actions()
        self._win._mask_store.delete_mask(idx, obj_id=active_obj_id)
        self._win._frame_prompts.pop(idx, None)
        self._win._frame_seed_masks.pop(idx, None)
        self._win._strip_states.pop(idx, None)
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == idx:
            self._win.viewer_panel.set_prompts([], None, frame_index=idx)
            self._win.viewer_panel.set_mask(None)
        self._win._project_dirty = True
        return True

    def invert_frame_mask(self, frame_idx: int | None = None) -> bool:
        """Invert the active layer's current frame mask (``255 - mask``), undoable."""
        if self._win._mask_store is None:
            return False
        if self._block_if_active_locked():
            return False
        active_obj_id = self._active_obj_id()
        idx = self._win.playback.current_frame if frame_idx is None else frame_idx
        h, w = self._win._mask_store.height, self._win._mask_store.width
        before = self._win._mask_store.get_mask(idx, obj_id=active_obj_id)
        prev_flag = self._win._mask_store.get_key_flag(idx, obj_id=active_obj_id)
        prev_strip = self._win._strip_states.get(idx)
        before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
        after_u8 = (np.uint8(255) - before_u8).astype(np.uint8)
        patch = make_mask_patch_edit(
            idx,
            "mask",
            before_u8,
            after_u8,
            (0, 0, w, h),
            prev_key_flag=prev_flag,
            prev_strip_state=prev_strip,
            obj_id=active_obj_id,
        )
        self._win._undo_stack.push(patch)
        self._win._update_undo_redo_actions()
        self._win._mask_store.put_mask(
            idx, after_u8, key_flag="locked", force=True, obj_id=active_obj_id
        )
        self._win._mask_store.delete_alpha(idx, obj_id=active_obj_id)
        self._win._strip_states[idx] = "locked"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        if self._win.playback.current_frame == idx:
            self._win.viewer_panel.set_mask(after_u8)
        self._win._project_dirty = True
        self._win.statusBar().showMessage(f"Inverted mask on frame {idx}.", 2500)
        return True

    def copy_mask_from_neighbor(self, delta: int = -1) -> bool:
        """Copy mask from ``current_frame + delta`` to current frame, undoable (M4-05)."""
        if self._win._mask_store is None or self._win.current_source_info is None:
            return False
        if self._block_if_active_locked():
            return False
        active_obj_id = self._active_obj_id()
        total = int(self._win.current_source_info.get("frame_count", 0))
        cur = self._win.playback.current_frame
        src_idx = cur + delta
        if src_idx < 0 or src_idx >= total:
            return False
        src_mask = self._win._mask_store.get_mask(src_idx, obj_id=active_obj_id)
        if src_mask is None:
            return False
        h, w = self._win._mask_store.height, self._win._mask_store.width
        before = self._win._mask_store.get_mask(cur, obj_id=active_obj_id)
        before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
        after_u8 = src_mask.copy()
        patch = make_mask_patch_edit(
            cur,
            "mask",
            before_u8,
            after_u8,
            (0, 0, w, h),
            prev_key_flag=self._win._mask_store.get_key_flag(cur, obj_id=active_obj_id),
            prev_strip_state=self._win._strip_states.get(cur),
            obj_id=active_obj_id,
        )
        self._win._undo_stack.push(patch)
        self._win._update_undo_redo_actions()
        self._win._mask_store.put_mask(
            cur, after_u8, key_flag="locked", force=True, obj_id=active_obj_id
        )
        self._win._mask_store.delete_alpha(cur, obj_id=active_obj_id)
        self._win._strip_states[cur] = "locked"
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        self._win.viewer_panel.set_mask(after_u8)
        self._win._project_dirty = True
        return True

    def clear_masks_in_range(self, *, confirm_full: bool = False) -> int:
        """Delete masks, alpha, and key flags in the active In/Out range in one batch (M4-05)."""
        if self._win._mask_store is None:
            return 0
        if self._block_if_active_locked():
            return 0
        active_obj_id = self._active_obj_id()
        if (
            self._win.in_frame is None
            and self._win.out_frame is None
            and confirm_full
            and self._win._show_error_dialogs
        ):
            confirmed = show_confirm(
                self._win,
                "Clear All Masks?",
                "No In/Out range is set. Clear all masks across the entire clip?",
                confirm_text="Clear All",
                cancel_text="Cancel",
                danger=True,
            )
            if not confirmed:
                return 0
        lo, hi = self._win._active_range_bounds()
        if hi < lo:
            return 0
        h, w = self._win._mask_store.height, self._win._mask_store.width
        empty_u8 = np.zeros((h, w), dtype=np.uint8)
        states_map = self._win._mask_store.list_states(obj_id=active_obj_id)
        alpha_set = set(self._win._mask_store.list_alpha_frames(obj_id=active_obj_id))
        edits: list[MaskPatchEdit] = []
        to_delete: list[int] = []
        seen_mask_frames: set[int] = set()
        for idx, before in self._win._mask_store.iter_masks_in_range(lo, hi, obj_id=active_obj_id):
            seen_mask_frames.add(idx)
            prev_flag = states_map.get(idx)
            rows = (before > 127).any(axis=1)
            if bool(rows.any()):
                cols = (before > 127).any(axis=0)
                y_nz = np.flatnonzero(rows)
                x_nz = np.flatnonzero(cols)
                roi = (int(x_nz[0]), int(y_nz[0]), int(x_nz[-1]) + 1, int(y_nz[-1]) + 1)
            else:
                roi = (0, 0, 1, 1)
            edits.append(
                make_mask_patch_edit(
                    idx,
                    "mask",
                    before,
                    empty_u8,
                    roi,
                    prev_key_flag=prev_flag,
                    prev_strip_state=self._win._strip_states.get(idx),
                    new_key_flag=None,
                    new_strip_state=None,
                    obj_id=active_obj_id,
                )
            )
            to_delete.append(idx)
            self._win._frame_prompts.pop(idx, None)
            self._win._frame_seed_masks.pop(idx, None)
            self._win._strip_states.pop(idx, None)
        extra_frames = sorted(
            idx
            for idx in (set(states_map.keys()) | alpha_set)
            if lo <= idx <= hi and idx not in seen_mask_frames
        )
        for idx in extra_frames:
            prev_flag = states_map.get(idx)
            edits.append(
                make_mask_patch_edit(
                    idx,
                    "mask",
                    empty_u8,
                    empty_u8,
                    (0, 0, 1, 1),
                    prev_key_flag=prev_flag,
                    prev_strip_state=self._win._strip_states.get(idx),
                    new_key_flag=None,
                    new_strip_state=None,
                    obj_id=active_obj_id,
                )
            )
            to_delete.append(idx)
            self._win._frame_prompts.pop(idx, None)
            self._win._frame_seed_masks.pop(idx, None)
            self._win._strip_states.pop(idx, None)
        if not edits:
            return 0
        self._win._mask_store.delete_frames_batch(to_delete, obj_id=active_obj_id)
        self._win._undo_stack.push(BatchMaskEdit(tuple(edits)))
        self._win._update_undo_redo_actions()
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
        cur = self._win.playback.current_frame
        if lo <= cur <= hi:
            self._win.viewer_panel.set_prompts([], None, frame_index=cur)
            self._win.viewer_panel.set_mask(None)
        self._win._project_dirty = True
        return len(edits)

    def fill_mask_gaps_in_range(self) -> int:
        """AI-track empty contiguous mask gaps inside the active In/Out range (M4-05)."""
        if self._block_if_active_locked():
            return 0
        if self._win._mask_store is None or self._win.current_source_info is None:
            return 0
        if not self._win.hardware.ai_ready:
            self._win._show_error(
                "AI Unavailable",
                self._win.ai_disabled_reason or "GPU unavailable for AI gap tracking.",
            )
            return 0
        lo, hi = self._win._active_range_bounds()
        if hi < lo:
            return 0
        active_obj_id = parse_obj_id(getattr(self._win, "_active_obj_id", 1))
        total_frames = int(self._win.current_source_info["frame_count"])
        scan_lo = max(0, lo - 1)
        scan_hi = min(total_frames - 1, hi + 1)
        non_empty = self._win._mask_store.list_nonzero_mask_frames(
            scan_lo, scan_hi, obj_id=active_obj_id
        )
        gaps = find_mask_gaps(lo, hi, non_empty, total_frames=total_frames)
        if not gaps:
            self._win.jobs_label.setText("No fillable mask gaps in range")
            return 0

        steps: list[tuple[SegmentPlan, int, tuple[int, int]]] = []
        total_gap_frames = 0
        for gap in gaps:
            total_gap_frames += gap.count
            p_lo = min(gap.seed_frame, gap.gap_start)
            p_hi = max(gap.seed_frame, gap.gap_end)
            segs = plan_segments(p_lo, p_hi, anchor_frame=gap.seed_frame, max_segment_frames=300)
            for seg in segs:
                steps.append((seg, gap.seed_frame, (gap.gap_start, gap.gap_end)))

        self._win._launch_tracking_job(
            "Fill Mask Gaps", steps, total_gap_frames, active_obj_id=active_obj_id
        )
        return total_gap_frames

    def undo_prompt(self) -> None:
        if self._win.undo_edit():
            return
        idx = self._win.playback.current_frame
        pts, box = self._win._frame_prompts.get(idx, ([], None))
        if pts:
            new_pts = pts[:-1]
            if new_pts or box is not None:
                self._win._frame_prompts[idx] = (new_pts, box)
                self._win._prompt_reset_frames.add(idx)
                self._win.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
                self._win._run_prompt_async(idx)
            else:
                self._win.clear_frame_prompts()
        elif box is not None:
            self._win.clear_frame_prompts()

    def clear_frame_prompts(self) -> None:
        if self._block_if_active_locked():
            return
        idx = self._win.playback.current_frame
        self._win._frame_prompts.pop(idx, None)
        self._win._frame_seed_masks.pop(idx, None)
        self._win._prompt_reset_frames.add(idx)
        self._win.viewer_panel.set_prompts([], None, frame_index=idx)
        self._win.viewer_panel.set_mask(None)
        if self._win._mask_store is not None:
            self._win._mask_store.delete_mask(idx, obj_id=self._active_obj_id())
        self._win._strip_states.pop(idx, None)
        self._win.timeline_bar.strip.set_frame_states(self._win._strip_states)
