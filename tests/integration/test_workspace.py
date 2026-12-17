"""Integration tests for M0-08 workspace lifecycle, T-D01, and stub T-D02."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from stridit.core.config import AppConfig, save_config
from stridit.core.logging_setup import configure_logging, shutdown_logging
from stridit.core.workspace import WorkspaceManager


def test_td01_normal_lifecycle_leaves_sessions_empty(stridit_data_dir: Path) -> None:
    """T-D01: Open, do work, close -> sessions/ empty; only config, models, logs remain."""
    save_config(AppConfig())
    (stridit_data_dir / "models").mkdir(exist_ok=True)
    log = configure_logging(AppConfig(), logger_name="stridit.test_td01")
    try:
        log.info("Starting T-D01 session")
        ws = WorkspaceManager()
        with ws.create_session(media_identity={"name": "clip.mp4"}) as session:
            assert session.session_dir.is_dir()
            assert session.lock_path.is_file()
            assert session.manifest_path.is_file()
            (session.session_dir / "track_seg_0").mkdir()
            (session.session_dir / "track_seg_0" / "00000.jpg").write_bytes(b"fake")
    finally:
        shutdown_logging(logger_name="stridit.test_td01")

    assert list(ws.sessions_dir.iterdir()) == []
    top_level = {p.name for p in stridit_data_dir.iterdir()}
    assert top_level <= {"config.json", "models", "logs", "sessions"}


def test_td02_stub_taskkill_orphan_and_partial_sweep(
    stridit_data_dir: Path,
    tmp_path: Path,
    kill_process: Callable[[int], None],
) -> None:
    """T-D02 (stub): taskkill /F child holding session.lock + .partial export, then sweep."""
    export_dir = tmp_path / "user_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    final_export = export_dir / "clip_matte_prores422hq_gray.mov"
    partial_export = export_dir / "clip_matte_prores422hq_gray.mov.partial"

    child_script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from stridit.core.workspace import WorkspaceManager\n"
        "ws = WorkspaceManager()\n"
        "session = ws.create_session(session_id='killed_sess')\n"
        f"partial = Path({str(partial_export)!r})\n"
        "session.register_partial(partial)\n"
        "partial.write_bytes(b'in-progress-export')\n"
        "print('READY', flush=True)\n"
        "time.sleep(60)\n"
    )

    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line == "READY", (
            f"Child failed to start: {proc.stderr.read() if proc.stderr else ''}"
        )

        ws = WorkspaceManager()
        # While child is alive, its session.lock is exclusively held -> sweep skips it
        live_report = ws.sweep_orphans()
        assert len(live_report.skipped_active_sessions) == 1
        assert partial_export.is_file()

        # Hard-kill child with taskkill /F
        kill_process(proc.pid)
        proc.wait(timeout=5.0)

        # Relaunch sweep removes both the orphan session folder and the .partial export file
        relaunch_report = ws.sweep_orphans()
        assert len(relaunch_report.removed_sessions) == 1
        assert partial_export.resolve() in [p.resolve() for p in relaunch_report.removed_partials]
        assert not (ws.sessions_dir / "killed_sess").exists()
        assert not partial_export.exists()
        assert not final_export.exists()
    finally:
        if proc.poll() is None:
            kill_process(proc.pid)
            proc.wait(timeout=5.0)
