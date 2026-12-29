"""Unit tests for v1.2.2 Tier A features (NLE tags, AAC fallback, HDR proxy, UX)."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from stridit.app.layers_panel import LayersPanel
from stridit.app.main_window import MainWindow
from stridit.core.updates import check_for_updates, parse_semver
from stridit.pipeline.exporter import ExportConfig, _audio_codec_args, build_ffmpeg_command
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.proxy import build_proxy_vf


def test_prores4444_alpha_and_alpha_video_emit_nclc_and_vendor_tags(tmp_path: Path) -> None:
    src = tmp_path / "in.mov"
    dst = tmp_path / "out.mov"

    cfg_matte = ExportConfig(
        mode="matte",
        preset="prores4444_alpha",
        dest=dst,
        w=320,
        h=180,
        fps_num=24,
        fps_den=1,
        frame_count=10,
    )
    cmd_matte = build_ffmpeg_command(cfg_matte, tmp_path / "out.partial.mov")
    assert "-vendor" in cmd_matte and cmd_matte[cmd_matte.index("-vendor") + 1] == "apl0"
    assert "-movflags" in cmd_matte and cmd_matte[cmd_matte.index("-movflags") + 1] == "+write_colr"
    assert "-color_primaries" in cmd_matte
    assert "-color_trc" in cmd_matte
    assert "-colorspace" in cmd_matte

    cfg_alpha = ExportConfig(
        mode="alpha_video",
        preset="prores4444_alpha",
        dest=dst,
        w=320,
        h=180,
        fps_num=24,
        fps_den=1,
        frame_count=10,
        source_path=src,
        color_tags={"primaries": "bt709", "transfer": "bt709", "matrix": "bt709"},
    )
    cmd_alpha = build_ffmpeg_command(cfg_alpha, tmp_path / "out.partial.mov")
    assert "-vendor" in cmd_alpha and cmd_alpha[cmd_alpha.index("-vendor") + 1] == "apl0"
    assert "-movflags" in cmd_alpha and cmd_alpha[cmd_alpha.index("-movflags") + 1] == "+write_colr"
    assert cmd_alpha[cmd_alpha.index("-color_primaries") + 1] == "bt709"


def test_audio_codec_args_copy_vs_aac_fallback() -> None:
    assert _audio_codec_args("aac", Path("out.mp4")) == ["-c:a", "copy"]
    assert _audio_codec_args("alac", Path("out.mov")) == ["-c:a", "copy"]
    assert _audio_codec_args("pcm_s16le", Path("out.mov")) == ["-c:a", "copy"]
    assert _audio_codec_args("opus", Path("out.mp4")) == ["-c:a", "aac", "-b:a", "256k"]
    assert _audio_codec_args("vorbis", Path("out.mov")) == ["-c:a", "aac", "-b:a", "256k"]
    assert _audio_codec_args("pcm_s24le", Path("out.mp4")) == ["-c:a", "aac", "-b:a", "256k"]
    assert _audio_codec_args("opus", Path("out.mkv")) == ["-c:a", "copy"]


def test_hdr_proxy_vf_tone_maps_pq_and_hlg_only_when_zscale_present() -> None:
    sdr = build_proxy_vf(1280, 720, "bt709", has_zscale=True)
    assert sdr == "scale=1280:720:flags=area"

    pq = build_proxy_vf(1280, 720, "smpte2084", has_zscale=True)
    assert "zscale=" in pq and "tonemap=hable" in pq and "scale=1280:720:flags=area" in pq

    hlg = build_proxy_vf(1280, 720, "arib-std-b67", has_zscale=True)
    assert "zscale=" in hlg and "tonemap=hable" in hlg

    fallback = build_proxy_vf(1280, 720, "smpte2084", has_zscale=False)
    assert fallback == "scale=1280:720:flags=area"


def test_layer_delete_confirm_cancel_and_accept(monkeypatch: pytest.MonkeyPatch) -> None:
    QApplication.instance() or QApplication([])
    panel = LayersPanel()
    panel.add_layer()
    assert len(panel.layers()) == 2

    monkeypatch.setattr("stridit.app.layers_panel.show_confirm", lambda *a, **kw: False)
    assert panel.delete_layer(confirm=True) is None
    assert len(panel.layers()) == 2

    monkeypatch.setattr("stridit.app.layers_panel.show_confirm", lambda *a, **kw: True)
    removed = panel.delete_layer(confirm=True)
    assert removed is not None
    assert len(panel.layers()) == 1


def test_invert_frame_mask_and_undo_redo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QApplication.instance() or QApplication([])
    win = MainWindow(show_error_dialogs=False)
    try:
        store = MaskStore(tmp_path / "sess", width=16, height=16, chunk_size=8, cache_key="inv")
        win._mask_store = store
        win.playback.configure(5, 24.0)
        win.playback.set_current_frame(0, emit=False)

        orig = np.zeros((16, 16), dtype=np.uint8)
        orig[2:8, 2:8] = 255
        store.put_mask(0, orig, key_flag="ai", obj_id=1)

        assert win.invert_frame_mask(0) is True
        inv = store.get_mask(0, obj_id=1)
        assert inv is not None
        np.testing.assert_array_equal(inv, (255 - orig).astype(np.uint8))

        assert win.undo_edit() is True
        undone = store.get_mask(0, obj_id=1)
        assert undone is not None
        np.testing.assert_array_equal(undone, orig)

        assert win.redo_edit() is True
        redone = store.get_mask(0, obj_id=1)
        assert redone is not None
        np.testing.assert_array_equal(redone, (255 - orig).astype(np.uint8))
    finally:
        win.close()


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        pass


def test_manual_update_checker_statuses() -> None:
    assert parse_semver("v1.2.2") == (1, 2, 2)
    assert parse_semver("1.3.0-rc1") == (1, 3, 0)
    assert parse_semver("invalid") is None

    up_to_date = check_for_updates(
        "1.2.2",
        opener=lambda _req, _t: _FakeResponse({"tag_name": "v1.2.2", "html_url": "https://x"}),
    )
    assert up_to_date.status == "up_to_date"
    assert up_to_date.latest_version == "1.2.2"

    newer = check_for_updates(
        "1.2.1",
        opener=lambda _req, _t: _FakeResponse(
            {"tag_name": "v1.3.0", "html_url": "https://github.com/Vihaan-Aswal/StridIt/releases"}
        ),
    )
    assert newer.status == "update_available"
    assert newer.latest_version == "1.3.0"

    def _raise_offline(_req: object, _t: float) -> Any:
        raise urllib.error.URLError("offline")

    offline = check_for_updates("1.2.2", opener=_raise_offline)
    assert offline.status == "error"
    assert offline.error_message is not None
