"""GUI entry point: ``python -m stridit`` (M0-11, FR-Y09, v1.0.0)."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from stridit.app.first_run_dialog import FirstRunDialog, should_show_first_run
from stridit.app.main_window import MainWindow, apply_dark_palette, load_app_icon
from stridit.app.ui.dialogs_base import show_crash
from stridit.core.config import load_config, save_config
from stridit.core.identity import APP_NAME, APP_USER_MODEL_ID
from stridit.core.logging_setup import configure_logging, shutdown_logging
from stridit.core.paths import get_logs_dir, write_registry_storage_prefs
from stridit.pipeline.project import is_project_file

logger = logging.getLogger(__name__)


def set_windows_app_user_model_id() -> None:
    """Register the Windows AppUserModelID so taskbar pinning uses the app icon."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        logger.debug("Could not set Windows AppUserModelID", exc_info=True)


def parse_startup_open_path(argv: Sequence[str]) -> Path | None:
    """Return the first CLI file-path argument (video or project), if any."""
    for arg in list(argv)[1:]:
        if not arg or arg.startswith("-"):
            continue
        candidate = Path(arg).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    return None


def install_gui_excepthook(window: MainWindow) -> None:
    """Install a friendly crash dialog for interactive GUI sessions (skipped in tests)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return

    prev_hook = sys.excepthook

    def _hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            prev_hook(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled GUI exception:\n%s", tb_text)
        try:
            show_crash(
                window,
                f"{APP_NAME} Unexpected Error",
                f"{APP_NAME} encountered an unexpected error:\n{exc_value}",
                tb_text,
                on_copy=window.copy_diagnostics_to_clipboard,
                on_open_logs=lambda: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(get_logs_dir()))
                ),
            )
        except Exception:
            prev_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    set_windows_app_user_model_id()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(args)
    app.setApplicationName(APP_NAME)
    icon = load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    apply_dark_palette(app)

    cfg = load_config()
    configure_logging(cfg)
    try:
        window = MainWindow(config=cfg)
        install_gui_excepthook(window)
        window.show()

        if should_show_first_run(cfg):

            def _save_first_run_before_download() -> None:
                updated_pre = dlg.result_config()
                data_dir_pre = dlg.result_data_dir()
                if data_dir_pre is not None:
                    write_registry_storage_prefs(
                        data_dir=data_dir_pre,
                        models_dir=updated_pre.models_dir,
                        default_export_dir=updated_pre.default_export_dir,
                    )
                save_config(updated_pre)
                window.config = updated_pre
                window.show_model_manager_dialog()

            dlg = FirstRunDialog(
                config=cfg,
                on_download_models=_save_first_run_before_download,
                parent=window,
            )
            if dlg.exec() == FirstRunDialog.DialogCode.Accepted:
                updated = dlg.result_config()
                data_dir = dlg.result_data_dir()
                if data_dir is not None:
                    write_registry_storage_prefs(
                        data_dir=data_dir,
                        models_dir=updated.models_dir,
                        default_export_dir=updated.default_export_dir,
                    )
                save_config(updated)
                window.config = updated

        open_path = parse_startup_open_path(args)
        if open_path is not None:

            def _open_startup_target() -> None:
                if is_project_file(open_path):
                    window.load_project_file_async(open_path)
                else:
                    window.open_video(open_path)

            QTimer.singleShot(0, _open_startup_target)

        return app.exec()
    finally:
        shutdown_logging()


if __name__ == "__main__":
    raise SystemExit(main())
