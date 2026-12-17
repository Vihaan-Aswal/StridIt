"""Single-source-of-truth keyboard shortcut registry and text-input focus guard (FR-Y09)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
)


@dataclass(frozen=True)
class ShortcutSpec:
    """Metadata for a single keyboard shortcut."""

    key: str
    label: str
    category: str
    description: str
    single_key: bool = False


SHORTCUT_SPECS: tuple[ShortcutSpec, ...] = (
    # File & Project
    ShortcutSpec("Ctrl+O", "Open Video", "File", "Open a video clip"),
    ShortcutSpec("Ctrl+Shift+O", "Open Project", "File", "Open a saved project"),
    ShortcutSpec("Ctrl+S", "Save Project", "File", "Save current project"),
    ShortcutSpec("Ctrl+Shift+S", "Save Project As", "File", "Save project to a new path"),
    ShortcutSpec("Ctrl+W", "Close Clip", "File", "Close the active clip"),
    ShortcutSpec("Ctrl+E", "Export", "File", "Open Export dialog"),
    ShortcutSpec("Ctrl+Shift+M", "Export Markers", "File", "Export timeline markers (XML/EDL)"),
    ShortcutSpec("Ctrl+Shift+Q", "Render Queue", "File", "Open Batch Render Queue"),
    ShortcutSpec("Ctrl+,", "Settings", "File", "Open Settings dialog"),
    # Edit
    ShortcutSpec("Ctrl+Z", "Undo", "Edit", "Undo last mask edit"),
    ShortcutSpec("Ctrl+Y", "Redo", "Edit", "Redo last undone mask edit"),
    ShortcutSpec("Ctrl+Shift+Z", "Redo (Alt)", "Edit", "Redo last undone mask edit"),
    ShortcutSpec("Ctrl+Shift+C", "Copy Previous Mask", "Edit", "Copy mask from previous frame"),
    ShortcutSpec(
        "Delete", "Clear Frame Mask", "Edit", "Clear active layer mask on current frame", True
    ),
    # Playback & Timeline
    ShortcutSpec("Space", "Play / Pause", "Playback", "Toggle video playback", True),
    ShortcutSpec("K", "Play / Pause (K)", "Playback", "Toggle video playback", True),
    ShortcutSpec("Left", "Previous Frame", "Playback", "Step backward 1 frame", True),
    ShortcutSpec("Right", "Next Frame", "Playback", "Step forward 1 frame", True),
    ShortcutSpec("J", "Step Back (J)", "Playback", "Step backward 1 frame", True),
    ShortcutSpec("L", "Step Forward (L)", "Playback", "Step forward 1 frame", True),
    ShortcutSpec(",", "Step Back (,)", "Playback", "Step backward 1 frame", True),
    ShortcutSpec(".", "Step Forward (.)", "Playback", "Step forward 1 frame", True),
    ShortcutSpec("Shift+Left", "Jump Back 10f", "Playback", "Step backward 10 frames"),
    ShortcutSpec("Shift+Right", "Jump Forward 10f", "Playback", "Step forward 10 frames"),
    ShortcutSpec("Home", "First Frame", "Playback", "Jump to first frame", True),
    ShortcutSpec("End", "Last Frame", "Playback", "Jump to last frame", True),
    ShortcutSpec("I", "Set In Point", "Playback", "Set range In point at playhead", True),
    ShortcutSpec("O", "Set Out Point", "Playback", "Set range Out point at playhead", True),
    ShortcutSpec("Ctrl+M", "Mute / Unmute", "Playback", "Toggle audio mute"),
    # Tools
    ShortcutSpec("P", "Point Tool", "Tools", "Select Point (+/−) prompting tool", True),
    ShortcutSpec("R", "Box Tool", "Tools", "Select Box prompting tool", True),
    ShortcutSpec("B", "Brush Tool", "Tools", "Select Brush refinement tool", True),
    ShortcutSpec("E", "Eraser Tool", "Tools", "Select Eraser refinement tool", True),
    ShortcutSpec("H", "Pan Tool", "Tools", "Select Pan tool", True),
    ShortcutSpec("[", "Smaller Brush", "Tools", "Decrease brush size by 4 px", True),
    ShortcutSpec("]", "Larger Brush", "Tools", "Increase brush size by 4 px", True),
    ShortcutSpec("Shift+[", "Softer Brush", "Tools", "Decrease brush hardness by 10%"),
    ShortcutSpec("Shift+]", "Harder Brush", "Tools", "Increase brush hardness by 10%"),
    # Tracking & Matting
    ShortcutSpec(
        "T", "Track Smart", "Pipeline", "Smart bidirectional track from current frame", True
    ),
    ShortcutSpec("Shift+T", "Track Backward", "Pipeline", "Track backward from current frame"),
    ShortcutSpec("Alt+T", "Track Forward", "Pipeline", "Track forward from current frame"),
    ShortcutSpec(
        "Shift+R", "Lock & Re-Track Span", "Pipeline", "Lock current frame and re-track span"
    ),
    ShortcutSpec("Ctrl+R", "Refine Matte", "Pipeline", "Run Final Quality Matting on active layer"),
    ShortcutSpec(
        "Ctrl+Right", "Next Flagged Frame", "Pipeline", "Jump to next flagged flicker frame"
    ),
    ShortcutSpec(
        "Ctrl+Left", "Prev Flagged Frame", "Pipeline", "Jump to previous flagged flicker frame"
    ),
    ShortcutSpec(
        "Alt+Right", "Next Flagged (Alt)", "Pipeline", "Jump to next flagged flicker frame"
    ),
    ShortcutSpec(
        "Alt+Left", "Prev Flagged (Alt)", "Pipeline", "Jump to previous flagged flicker frame"
    ),
    ShortcutSpec("Shift+Up", "Next Locked Key", "Pipeline", "Jump to next locked keyframe"),
    ShortcutSpec("Shift+Down", "Prev Locked Key", "Pipeline", "Jump to previous locked keyframe"),
    ShortcutSpec(
        "Escape", "Cancel Active Job", "Pipeline", "Cancel running track, matte, or export"
    ),
    # Layers
    ShortcutSpec("Ctrl+Shift+N", "Add Subject Layer", "Layers", "Create a new subject layer"),
    ShortcutSpec("F2", "Rename Layer", "Layers", "Rename the active subject layer"),
    ShortcutSpec("V", "Toggle Layer Visibility", "Layers", "Show or hide the active layer", True),
    ShortcutSpec("Shift+L", "Toggle Layer Lock", "Layers", "Lock or unlock the active layer"),
    # View & Help
    ShortcutSpec("Ctrl+0", "Zoom Fit", "View", "Fit video to viewport"),
    ShortcutSpec("F", "Zoom Fit (F)", "View", "Fit video to viewport", True),
    ShortcutSpec("Z", "Zoom Fit (Z)", "View", "Fit video to viewport", True),
    ShortcutSpec("1", "Zoom 100%", "View", "Set viewport zoom to 100%", True),
    ShortcutSpec("Ctrl+=", "Zoom In", "View", "Zoom in viewport"),
    ShortcutSpec("Ctrl++", "Zoom In (Numpad)", "View", "Zoom in viewport"),
    ShortcutSpec("Ctrl+-", "Zoom Out", "View", "Zoom out viewport"),
    ShortcutSpec("M", "Cycle Display Mode", "View", "Cycle matte QC backdrop mode", True),
    ShortcutSpec(
        "\\", "Peek Original (Hold)", "View", "Hold to preview original source frame", True
    ),
    ShortcutSpec("?", "Keyboard Shortcuts", "Help", "Show keyboard shortcuts reference", True),
    ShortcutSpec("F1", "Keyboard Shortcuts (F1)", "Help", "Show keyboard shortcuts reference"),
)


def is_text_input_focused() -> bool:
    """Return True if a text-entry widget currently holds keyboard focus."""
    focus = QApplication.focusWidget()
    return isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit))


def guard_single_key(callback: Callable[[], Any]) -> Callable[[], None]:
    """Wrap a single-key shortcut callback so it no-ops while typing in text inputs."""

    def _wrapped() -> None:
        if is_text_input_focused():
            return
        callback()

    return _wrapped
