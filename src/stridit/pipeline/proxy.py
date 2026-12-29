"""720p proxy generation and cached scrub service (M1-05, P-01, FR-M02, NFR-P3, NFR-D1).

Per P-01 / E-M24, generates a short-lived 720p even-dimension ``INTER_AREA``
MJPEG (``-q:v 4``) proxy file inside ``sessions/<id>/proxy/`` paired with a
byte-budgeted LRU ``FrameCache``. Falls back to direct PyAV decode + resize +
RAM cache when no ``proxy_dir`` is provided or projected disk usage exceeds
the session proxy cap.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.core.atomic import replace_with_retry
from stridit.core.config import load_config
from stridit.pipeline.cache import FrameCache, compute_proxy_cache_budget_bytes
from stridit.pipeline.decoder import FrameDecoder
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool, tail_stderr

logger = logging.getLogger(__name__)

# E-M24 measured 74.7 MB/min on 4K C10; use 80 MB/min as conservative projection.
_PROJECTED_BYTES_PER_SEC = (80 * 1024 * 1024) / 60.0
DEFAULT_MAX_PROXY_DISK_BYTES = 350 * 1024 * 1024
PROXY_FILENAME = "proxy.mov"
PROXY_PARTIAL_FILENAME = "proxy.partial.mov"


def compute_proxy_dimensions(display_w: int, display_h: int, max_h: int = 720) -> tuple[int, int]:
    """Return even ``(proxy_w, proxy_h)`` capped at ``max_h`` (FR-M02, D-03)."""
    if display_w < 2 or display_h < 2 or max_h < 2:
        raise ValueError(
            f"Dimensions and max_h must be >= 2, got {display_w}x{display_h}, max_h={max_h}"
        )
    if display_h <= max_h:
        return max(2, display_w - (display_w % 2)), max(2, display_h - (display_h % 2))
    scale = max_h / float(display_h)
    w = max(2, int(round(display_w * scale / 2.0)) * 2)
    h = max(2, int(round(max_h / 2.0)) * 2)
    return w, h


_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})


@functools.lru_cache(maxsize=1)
def detect_zscale_available() -> bool:
    """Return True if the active FFmpeg build includes both ``zscale`` and ``tonemap``."""
    try:
        res = run_tool("ffmpeg", ["-hide_banner", "-filters"], timeout_s=10.0)
        if res.returncode != 0:
            return False
        text = res.stdout or ""
        return (" zscale " in text) and (" tonemap " in text)
    except Exception:
        return False


def build_proxy_vf(
    pw: int,
    ph: int,
    transfer: str | None = None,
    *,
    has_zscale: bool | None = None,
) -> str:
    """Build the 720p viewer proxy filtergraph, tone-mapping HDR PQ/HLG to SDR BT.709."""
    tr = (transfer or "").strip().lower()
    if tr in _HDR_TRANSFERS:
        ok = detect_zscale_available() if has_zscale is None else has_zscale
        if ok:
            return (
                "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,"
                f"format=yuv420p,scale={pw}:{ph}:flags=area"
            )
    return f"scale={pw}:{ph}:flags=area"


def resize_to_proxy(rgb: NDArray[np.uint8], target_w: int, target_h: int) -> NDArray[np.uint8]:
    """Resize RGB24 frame to ``(target_w, target_h)`` using ``INTER_AREA`` (docs/05 §2)."""
    if rgb.shape[1] == target_w and rgb.shape[0] == target_h:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


class ProxyService:
    """Context-managed 720p proxy provider backed by MJPEG file + LRU ``FrameCache``."""

    def __init__(
        self,
        source_decoder: FrameDecoder,
        *,
        proxy_dir: Path | None = None,
        max_h: int = 720,
        max_cache_bytes: int | None = None,
        max_proxy_disk_bytes: int = DEFAULT_MAX_PROXY_DISK_BYTES,
    ) -> None:
        self._source_decoder = source_decoder
        self._proxy_dir = proxy_dir
        self._max_h = max_h
        self._max_proxy_disk_bytes = max_proxy_disk_bytes

        if max_cache_bytes is None:
            cfg = load_config()
            max_cache_bytes = compute_proxy_cache_budget_bytes(cfg.ram_budget_gb)
        self.cache: FrameCache[tuple[int, int, int]] = FrameCache(max_bytes=max_cache_bytes)

        info = source_decoder.source_info
        self.proxy_dims: tuple[int, int] = compute_proxy_dimensions(
            info.display_w, info.display_h, max_h=max_h
        )
        self._proxy_file_path: Path | None = None
        self._proxy_decoder: FrameDecoder | None = None
        self._opened = False

    @property
    def using_proxy_file(self) -> bool:
        return self._proxy_decoder is not None

    @property
    def proxy_file_path(self) -> Path | None:
        return self._proxy_file_path

    def open(self) -> ProxyService:
        """Prepare the proxy file (if within disk budget) and open its decoder."""
        if self._opened:
            return self
        self._opened = True

        if self._proxy_dir is None:
            return self

        dur = max(0.0, self._source_decoder.source_info.duration_s)
        projected = dur * _PROJECTED_BYTES_PER_SEC
        if projected > float(self._max_proxy_disk_bytes):
            logger.info(
                "Skipping disk proxy (projected %.1f MB > cap %.1f MB); using RAM fallback",
                projected / (1024 * 1024),
                self._max_proxy_disk_bytes / (1024 * 1024),
            )
            return self

        self._proxy_dir.mkdir(parents=True, exist_ok=True)
        partial_path = self._proxy_dir / PROXY_PARTIAL_FILENAME
        final_path = self._proxy_dir / PROXY_FILENAME
        pw, ph = self.proxy_dims

        res = run_tool(
            "ffmpeg",
            [
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                ffmpeg_path_arg(self._source_decoder.path),
                "-an",
                "-fps_mode",
                "passthrough",
                "-vf",
                build_proxy_vf(pw, ph, self._source_decoder.source_info.color.transfer),
                "-c:v",
                "mjpeg",
                "-q:v",
                "4",
                ffmpeg_path_arg(partial_path),
            ],
            timeout_s=300.0,
        )
        if res.returncode != 0 or not partial_path.exists():
            with contextlib.suppress(OSError):
                partial_path.unlink()
            logger.warning(
                "MJPEG proxy build failed (%s); falling back to direct source decode",
                tail_stderr(res.stderr, max_lines=3),
            )
            return self

        replace_with_retry(partial_path, final_path)
        self._proxy_file_path = final_path
        src_info = self._source_decoder.source_info
        from dataclasses import replace as dc_replace

        proxy_info = dc_replace(
            src_info,
            path=str(final_path),
            coded_w=pw,
            coded_h=ph,
            display_w=pw,
            display_h=ph,
            rotation=0,
            codec="mjpeg",
        )
        self._proxy_decoder = FrameDecoder(final_path, source_info=proxy_info).open()
        logger.info(
            "Built MJPEG proxy %s (%dx%d, %.2f MB)",
            final_path.name,
            pw,
            ph,
            final_path.stat().st_size / (1024 * 1024),
        )
        return self

    def get_frame(self, index: int, *, max_h: int | None = None) -> NDArray[np.uint8]:
        """Return contiguous RGB24 proxy frame for 0-based ``index``."""
        if not self._opened:
            self.open()

        info = self._source_decoder.source_info
        eff_max_h = self._max_h if max_h is None else max_h
        tw, th = (
            self.proxy_dims
            if eff_max_h == self._max_h
            else compute_proxy_dimensions(info.display_w, info.display_h, max_h=eff_max_h)
        )

        key = (index, tw, th)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        if self._proxy_decoder is not None:
            base = self._proxy_decoder.decode_frame(index)
            frame = resize_to_proxy(base, tw, th)
        else:
            full = self._source_decoder.decode_frame(index)
            frame = resize_to_proxy(full, tw, th)

        self.cache.put(key, frame)
        return frame

    def close(self) -> None:
        """Close proxy decoder, clear cache, and remove ephemeral proxy file."""
        if self._proxy_decoder is not None:
            with contextlib.suppress(Exception):
                self._proxy_decoder.close()
            self._proxy_decoder = None

        self.cache.clear()

        if self._proxy_file_path is not None:
            with contextlib.suppress(OSError):
                self._proxy_file_path.unlink()
            self._proxy_file_path = None

        self._opened = False

    def __enter__(self) -> ProxyService:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
