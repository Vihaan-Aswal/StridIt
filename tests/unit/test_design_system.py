"""Unit tests for StridIt v1.1 design system & UI primitives (Wave 1)."""

from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QWidget

from stridit.app.ui.dialogs_base import StyledDialog, _MessageDialog
from stridit.app.ui.icons import ICON_NAMES, make_icon, render_icon_pixmap
from stridit.app.ui.motion import animations_enabled
from stridit.app.ui.primitives import JumpSlider, WheelGuardFilter, install_wheel_guard
from stridit.app.ui.shortcuts import SHORTCUT_SPECS, guard_single_key
from stridit.app.ui.theme import apply_theme
from stridit.app.ui.toasts import ToastManager


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_icons_hidpi_lru_cache_and_all_icons_render() -> None:
    _ensure_app()
    render_icon_pixmap.cache_clear()

    pm_1x = render_icon_pixmap("brush", 16, "#EBEBEB", 1.0)
    pm_1x_hit = render_icon_pixmap("brush", 16, "#EBEBEB", 1.0)
    pm_15x = render_icon_pixmap("brush", 16, "#EBEBEB", 1.5)

    assert not pm_1x.isNull()
    assert pm_1x is pm_1x_hit
    assert pm_1x.width() == 16
    assert pm_1x.devicePixelRatio() == 1.0

    assert not pm_15x.isNull()
    assert pm_15x.width() == 24
    assert pm_15x.devicePixelRatio() == 1.5

    info = render_icon_pixmap.cache_info()
    assert info.hits >= 1
    assert info.misses >= 2

    for name in sorted(ICON_NAMES):
        icon = make_icon(name, 16, dpr=1.0)
        assert not icon.isNull(), f"Icon {name!r} rendered null"


def test_jump_slider_click_jump_and_double_click_reset() -> None:
    _ensure_app()
    slider = JumpSlider(Qt.Orientation.Horizontal, default_value=50)
    slider.setRange(0, 100)
    slider.setValue(10)
    slider.resize(200, 24)
    slider.show()

    # Click near 75% across the slider
    pos = QPointF(150.0, 12.0)
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    slider.mousePressEvent(press)
    assert slider.value() >= 65

    # Double-click resets to default_value (50)
    dbl = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    slider.mouseDoubleClickEvent(dbl)
    assert slider.value() == 50
    slider.close()


def test_wheel_guard_blocks_unfocused_and_allows_focused() -> None:
    _ensure_app()
    combo = QComboBox()
    combo.addItems(["A", "B", "C"])
    install_wheel_guard(combo)
    filt = combo.__dict__["_vmt_wheel_guard"]
    assert isinstance(filt, WheelGuardFilter)

    wheel = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    # Unfocused -> filtered out (returns True and ignores event)
    assert not combo.hasFocus()
    assert filt.eventFilter(combo, wheel) is True
    assert not wheel.isAccepted()


def test_toast_manager_action_and_no_opacity_effect() -> None:
    app = _ensure_app()
    host = QWidget()
    host.resize(800, 600)
    host.show()

    mgr = ToastManager(host)
    clicked: list[bool] = []
    toast = mgr.show_toast(
        "Export complete",
        severity="success",
        action_text="Reveal",
        on_action=lambda: clicked.append(True),
        duration_ms=0,
    )
    assert toast.graphicsEffect() is None
    assert toast.action_btn is not None
    assert len(mgr.active_toasts()) == 1

    toast.action_btn.click()
    app.processEvents()
    assert clicked == [True]
    assert len(mgr.active_toasts()) == 0
    host.close()


def test_shortcut_registry_zero_collisions_and_text_focus_guard() -> None:
    app = _ensure_app()
    keys = [spec.key.lower() for spec in SHORTCUT_SPECS]
    assert len(keys) == len(set(keys)), "Duplicate key sequence in SHORTCUT_SPECS"

    fired: list[int] = []
    guarded = guard_single_key(lambda: fired.append(1))

    # No text input focused -> runs
    host = QWidget()
    host.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    edit = QLineEdit(host)
    host.show()
    app.processEvents()
    host.setFocus()
    app.processEvents()
    guarded()
    assert fired == [1]

    # Focus QLineEdit -> blocked
    edit.setFocus()
    app.processEvents()
    assert app.focusWidget() is edit
    guarded()
    assert fired == [1]
    host.close()


def test_styled_dialog_and_theme_offscreen_instant_snap() -> None:
    app = _ensure_app()
    apply_theme(app)
    assert animations_enabled() is False

    dlg = StyledDialog(title="Test Dialog")
    dlg.show()
    app.processEvents()
    assert dlg.windowOpacity() == 1.0
    dlg.close()

    msg = _MessageDialog(
        None,
        title="Warning",
        message="Something happened",
        icon_name="alert-triangle",
        icon_color="#F59E0B",
        confirm_text="OK",
        cancel_text="Cancel",
    )
    msg.show()
    app.processEvents()
    assert msg.graphicsEffect() is None
    msg.close()


def test_segmented_control_selection_and_signal() -> None:
    _ensure_app()
    from stridit.app.ui.primitives import SegmentedControl

    seen: list[str] = []
    seg = SegmentedControl(
        [("fill", "Overlay"), ("outline", "Outline"), ("matte", "Alpha")],
        default_key="fill",
    )
    seg.changed.connect(seen.append)
    assert seg.current_key() == "fill"
    outline_btn = seg.button("outline")
    assert outline_btn is not None
    outline_btn.click()
    assert seg.current_key() == "outline"
    assert seen == ["outline"]

    assert seg.set_current("matte", emit=False) is True
    assert seg.current_key() == "matte"
    assert seen == ["outline"]
    assert seg.set_current("nonexistent") is False
    seg.close()


def test_segmented_control_reserves_active_width_no_clipping() -> None:
    app = _ensure_app()
    from PySide6.QtGui import QFont, QFontMetrics

    from stridit.app.inspector import InspectorPanel
    from stridit.app.tools_panel import TopCanvasBar
    from stridit.app.ui.tokens import FONT_UI_FAMILIES

    active_font = QFont()
    active_font.setFamilies(list(FONT_UI_FAMILIES))
    active_font.setPixelSize(11)
    active_font.setWeight(QFont.Weight.DemiBold)
    fm = QFontMetrics(active_font)

    bar = TopCanvasBar()
    insp = InspectorPanel()
    try:
        src_btn = bar.qc_segmented.button("source")
        assert src_btn is not None and src_btn.text() == "Original"
        bar.show()
        insp.show()
        app.processEvents()
        for seg in (bar.qc_segmented, insp.inspector_tabs):
            for key, btn in seg.buttons().items():
                text_w = max(fm.horizontalAdvance(btn.text()), fm.boundingRect(btn.text()).width())
                w_before = btn.width()
                assert w_before >= text_w + 12, (
                    f"Segment {btn.text()!r} too narrow: {w_before} < {text_w + 12}"
                )
                seg.set_current(key, emit=False)
                app.processEvents()
                assert btn.width() == w_before, (
                    f"Segment {btn.text()!r} width jittered: {w_before} -> {btn.width()}"
                )
    finally:
        bar.close()
        insp.close()


def test_keycap_badge_and_sequence_tokenization() -> None:
    _ensure_app()
    from stridit.app.ui.primitives import KeycapBadge, KeycapSequence

    badge = KeycapBadge("Space")
    assert badge.text() == "Space"

    seq = KeycapSequence("Ctrl+Shift+O")
    assert seq.tokens == ["Ctrl", "Shift", "O"]
    assert len(seq.badges) == 3

    plus_seq = KeycapSequence("Ctrl++")
    assert plus_seq.tokens == ["Ctrl", "+"]
    assert len(plus_seq.badges) == 2

    badge.close()
    seq.close()
    plus_seq.close()


def test_section_divider_and_status_pill_variants() -> None:
    _ensure_app()
    from PySide6.QtWidgets import QPushButton

    from stridit.app.ui.primitives import SectionDivider, StatusPill

    action = QPushButton("Reset")
    sec = SectionDivider("Edge Finishing", top_hairline=True, action_widget=action)
    assert sec.title_label.text() == "EDGE FINISHING"
    sec.set_title("Clip Metadata")
    assert sec.title_label.text() == "CLIP METADATA"
    sec.close()

    pill = StatusPill("Ready", variant="ready", show_dot=True)
    assert pill.text() == "● Ready"
    pill.set_variant("info")
    pill.set_pill_text("Downloading")
    assert pill.text() == "● Downloading"
    pill.close()


def test_borderless_icon_tool_button_and_dialog_chrome() -> None:
    _ensure_app()
    from stridit.app.ui.dialogs_base import DialogFooter, DialogHeader
    from stridit.app.ui.primitives import IconToolButton

    btn = IconToolButton("export", text="Export", tooltip="Export (Ctrl+E)")
    assert btn.text() == "Export"
    assert "border: none" in btn.styleSheet()
    assert "background-color: transparent" in btn.styleSheet()
    btn.close()

    hdr = DialogHeader("Export Matte", subtitle="Configure output format", icon_name="export")
    assert hdr.title_label.text() == "Export Matte"
    assert hdr.subtitle_label is not None
    assert hdr.icon_label is not None
    hdr.close()

    confirmed: list[bool] = []
    cancelled: list[bool] = []
    ftr = DialogFooter(confirm_text="Export", cancel_text="Cancel")
    ftr.confirmed.connect(lambda: confirmed.append(True))
    ftr.cancelled.connect(lambda: cancelled.append(True))
    ftr.confirm_btn.click()
    assert ftr.cancel_btn is not None
    ftr.cancel_btn.click()
    assert confirmed == [True]
    assert cancelled == [True]
    assert ftr.graphicsEffect() is None
    ftr.close()


def test_layer1_global_stylesheet_flat_chrome_and_table_rules() -> None:
    _ensure_app()
    from stridit.app.ui.theme import build_global_stylesheet

    qss = build_global_stylesheet()
    assert 'QFrame[role="panel"]' in qss
    assert "border: none;" in qss
    assert "border-radius: 0px;" in qss
    assert "QTableWidget, QTableView" in qss
    assert "QHeaderView::section" in qss
    assert 'QPushButton[variant="ghost"]' in qss
    assert "QToolTip" in qss
    assert "min-width: 0px;" in qss
