"""Streaming FFmpeg exporter with atomic .partial writes (M2-02, M2-03, M2-05, M2-08, M2-10).

Supports all 5 matte presets (ProRes 422 HQ gray default, PNG sequence,
ProRes 4444 alpha, FFV1 lossless, x264 preview) and both video-with-matte modes
(NVENC/x264 composite with audio copy, ProRes 4444 alpha video).
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Literal

from stridit.core.atomic import replace_with_retry
from stridit.core.errors import BadInputError, DiskFullError, FfmpegError
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, find_executable, windows_creationflags
from stridit.pipeline.presets import detect_nvenc_available, get_preset_spec

logger = logging.getLogger(__name__)

ExportMode = Literal["matte", "composite", "alpha_video"]

_BYTES_PER_PIXEL: dict[ExportMode, int] = {
    "matte": 1,
    "composite": 3,
    "alpha_video": 4,
}
_RAW_PIX_FMT: dict[ExportMode, str] = {
    "matte": "gray",
    "composite": "rgb24",
    "alpha_video": "rgba",
}


@dataclass(frozen=True)
class ExportConfig:
    """Validated export job configuration."""

    mode: ExportMode
    preset: str
    dest: Path
    w: int
    h: int
    fps_num: int
    fps_den: int
    frame_count: int
    source_path: Path | None = None
    timecode: str | None = None
    color_tags: dict[str, str | None] | None = None
    sample_aspect_ratio: str | None = None
    source_audio_codec: str | None = None
    overwrite: bool = False
    prefer_nvenc: bool = True


def compute_partial_path(dest: Path, *, is_sequence: bool) -> Path:
    """Return same-directory ``.partial`` path preserving container extension."""
    if is_sequence:
        return dest.with_name(f"{dest.name}.partial")
    return dest.with_name(f"{dest.stem}.partial{dest.suffix}")


def _sar_filter(sar: str | None) -> str | None:
    if not sar or sar in {"1:1", "0:1", "N/A"}:
        return None
    parts = sar.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and parts[0] != parts[1]:
        return f"setsar={parts[0]}/{parts[1]}"
    return None


_SAFE_COLOR_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SAFE_TIMECODE_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[:;]\d{2}$")


def _safe_timecode(timecode: str | None) -> str | None:
    if not isinstance(timecode, str):
        return None
    cleaned = timecode.strip()
    if not cleaned:
        return None
    if _SAFE_TIMECODE_RE.match(cleaned):
        return cleaned
    logger.warning("Ignoring malformed timecode metadata: %r", cleaned)
    return None


_MP4_COMPAT_AUDIO = frozenset({"aac", "alac", "mp3", "ac3", "eac3", "flac"})
_MOV_COMPAT_AUDIO = frozenset({"aac", "alac", "mp3", "ac3", "eac3", "flac"})


def _audio_codec_args(source_audio_codec: str | None, dest: Path) -> list[str]:
    """Copy compatible audio streams; fall back to AAC for Opus/Vorbis/etc. in MP4/MOV."""
    if not source_audio_codec:
        return ["-c:a", "copy"]
    codec = source_audio_codec.strip().lower()
    ext = dest.suffix.lower()
    if ext == ".mov":
        if codec in _MOV_COMPAT_AUDIO or codec.startswith("pcm_"):
            return ["-c:a", "copy"]
        return ["-c:a", "aac", "-b:a", "256k"]
    if ext in {".mp4", ".m4v"}:
        if codec in _MP4_COMPAT_AUDIO:
            return ["-c:a", "copy"]
        return ["-c:a", "aac", "-b:a", "256k"]
    return ["-c:a", "copy"]


def _prores_color_tag_args(color_tags: dict[str, str | None] | None) -> list[str]:
    """Emit NCLC color metadata for ProRes 4444 (defaults to Rec.709 when untagged)."""
    explicit = _color_tag_args(color_tags)
    present_flags = {explicit[i] for i in range(0, len(explicit), 2)}
    out = list(explicit)
    for flag, default_val in (
        ("-colorspace", "bt709"),
        ("-color_trc", "bt709"),
        ("-color_primaries", "bt709"),
    ):
        if flag not in present_flags:
            out.extend([flag, default_val])
    return out


def _color_tag_args(color_tags: dict[str, str | None] | None) -> list[str]:
    if not color_tags:
        return []
    args: list[str] = []
    mapping = (
        ("range", "-color_range"),
        ("matrix", "-colorspace"),
        ("transfer", "-color_trc"),
        ("primaries", "-color_primaries"),
    )
    for key, flag in mapping:
        val = color_tags.get(key)
        if isinstance(val, str):
            cleaned = val.strip()
            if (
                cleaned
                and cleaned.lower() != "unknown"
                and not cleaned.startswith("-")
                and _SAFE_COLOR_TAG_RE.match(cleaned)
            ):
                args.extend([flag, cleaned])
    return args


def build_ffmpeg_command(
    cfg: ExportConfig,
    partial_path: Path,
    *,
    use_nvenc: bool = False,
) -> list[str]:
    """Construct an explicit FFmpeg argument list (never a shell string)."""
    exe = find_executable("ffmpeg")
    if cfg.mode == "matte" and cfg.preset == "png16_sequence":
        raw_fmt = "gray16le"
    elif cfg.mode == "matte" and cfg.preset == "exr_sequence":
        raw_fmt = "grayf32le"
    elif cfg.mode == "matte" and cfg.preset == "exr_rgba_sequence":
        raw_fmt = "gbrapf32le"
    else:
        raw_fmt = _RAW_PIX_FMT[cfg.mode]
    fps_str = f"{cfg.fps_num}/{cfg.fps_den}"

    cmd: list[str] = [
        exe,
        "-hide_banner",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        raw_fmt,
        "-s",
        f"{cfg.w}x{cfg.h}",
        "-r",
        fps_str,
        "-i",
        "-",
    ]

    if cfg.mode in ("composite", "alpha_video") and cfg.source_path is not None:
        cmd.extend(
            [
                "-i",
                ffmpeg_path_arg(cfg.source_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                *_audio_codec_args(cfg.source_audio_codec, cfg.dest),
            ]
        )
    else:
        cmd.append("-an")

    cmd.extend(["-fps_mode", "passthrough"])
    sar_f = _sar_filter(cfg.sample_aspect_ratio)

    if cfg.mode == "matte":
        spec = get_preset_spec(cfg.preset)
        if spec.preset_id == "prores422hq_gray":
            vf = "scale=in_range=full:out_range=full,format=yuv422p10le"
            if sar_f:
                vf = f"{sar_f},{vf}"
            cmd.extend(["-vf", vf, "-color_range", "pc", "-c:v", "prores_ks", "-profile:v", "3"])
            safe_tc = _safe_timecode(cfg.timecode)
            if safe_tc:
                cmd.extend(["-timecode", safe_tc])
            cmd.append(ffmpeg_path_arg(partial_path))
        elif spec.preset_id == "png_sequence":
            if sar_f:
                cmd.extend(["-vf", sar_f])
            escaped_dir = ffmpeg_path_arg(partial_path).replace("%", "%%")
            cmd.extend(["-pix_fmt", "gray", f"{escaped_dir}/%05d.png"])
        elif spec.preset_id == "png16_sequence":
            if sar_f:
                cmd.extend(["-vf", sar_f])
            escaped_dir = ffmpeg_path_arg(partial_path).replace("%", "%%")
            cmd.extend(["-pix_fmt", "gray16be", f"{escaped_dir}/%05d.png"])
        elif spec.preset_id == "exr_sequence":
            if sar_f:
                cmd.extend(["-vf", sar_f])
            escaped_dir = ffmpeg_path_arg(partial_path).replace("%", "%%")
            cmd.extend(
                [
                    "-c:v",
                    "exr",
                    "-pix_fmt",
                    "grayf32le",
                    "-compression",
                    "zip16",
                    f"{escaped_dir}/frame_%06d.exr",
                ]
            )
        elif spec.preset_id == "exr_rgba_sequence":
            if sar_f:
                cmd.extend(["-vf", sar_f])
            escaped_dir = ffmpeg_path_arg(partial_path).replace("%", "%%")
            cmd.extend(
                [
                    "-c:v",
                    "exr",
                    "-pix_fmt",
                    "gbrapf32le",
                    "-compression",
                    "zip16",
                    f"{escaped_dir}/frame_%06d.exr",
                ]
            )
        elif spec.preset_id == "prores4444_alpha":
            tail = f"{sar_f},format=yuva444p10le" if sar_f else "format=yuva444p10le"
            fc = f"[0:v]format=gray,split[a][b];[a]lut=y=255[w];[w][b]alphamerge,{tail}"
            cmd.extend(
                [
                    "-filter_complex",
                    fc,
                    "-color_range",
                    "pc",
                    *_prores_color_tag_args(cfg.color_tags),
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "4444",
                    "-alpha_bits",
                    "16",
                    "-vendor",
                    "apl0",
                    "-movflags",
                    "+write_colr",
                ]
            )
            safe_tc = _safe_timecode(cfg.timecode)
            if safe_tc:
                cmd.extend(["-timecode", safe_tc])
            cmd.append(ffmpeg_path_arg(partial_path))
        elif spec.preset_id == "ffv1_gray":
            if sar_f:
                cmd.extend(["-vf", sar_f])
            cmd.extend(["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray"])
            cmd.append(ffmpeg_path_arg(partial_path))
        elif spec.preset_id == "x264_preview":
            vf = "scale=in_range=full:out_range=full,format=yuv420p"
            if sar_f:
                vf = f"{sar_f},{vf}"
            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-color_range",
                    "pc",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "12",
                    ffmpeg_path_arg(partial_path),
                ]
            )
        return cmd

    if cfg.mode == "composite":
        if sar_f:
            cmd.extend(["-vf", sar_f])
        if use_nvenc:
            cmd.extend(
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p5",
                    "-rc",
                    "vbr",
                    "-cq",
                    "16",
                    "-b:v",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(
                ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
            )
        cmd.extend(_color_tag_args(cfg.color_tags))
        safe_tc = _safe_timecode(cfg.timecode)
        if safe_tc:
            cmd.extend(["-timecode", safe_tc])
        cmd.append(ffmpeg_path_arg(partial_path))
        return cmd

    # alpha_video
    if sar_f:
        cmd.extend(["-vf", sar_f])
    cmd.extend(
        [
            *_prores_color_tag_args(cfg.color_tags),
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-alpha_bits",
            "16",
            "-pix_fmt",
            "yuva444p10le",
            "-vendor",
            "apl0",
            "-movflags",
            "+write_colr",
        ]
    )
    safe_tc = _safe_timecode(cfg.timecode)
    if safe_tc:
        cmd.extend(["-timecode", safe_tc])
    cmd.append(ffmpeg_path_arg(partial_path))
    return cmd


class ExportSession:
    """Context-managed streaming FFmpeg export with atomic ``.partial`` lifecycle."""

    def __init__(self, config: ExportConfig) -> None:
        if config.w <= 0 or config.h <= 0 or config.frame_count <= 0:
            raise BadInputError("Export width, height, and frame_count must be positive")
        if config.fps_num <= 0 or config.fps_den <= 0:
            raise BadInputError("Export fps_num and fps_den must be positive")
        self.config = config
        self.is_sequence = config.mode == "matte" and get_preset_spec(config.preset).is_sequence
        self.partial_path = compute_partial_path(config.dest, is_sequence=self.is_sequence)
        if config.mode == "matte" and config.preset == "png16_sequence":
            bpp = 2
        elif config.mode == "matte" and config.preset == "exr_sequence":
            bpp = 4
        elif config.mode == "matte" and config.preset == "exr_rgba_sequence":
            bpp = 16
        else:
            bpp = _BYTES_PER_PIXEL[config.mode]
        self.expected_frame_bytes = config.w * config.h * bpp

        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_thread: threading.Thread | None = None
        self._frames_written = 0
        self._closed = False

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def start(self) -> Path:
        """Spawn FFmpeg writing to ``self.partial_path`` and return ``self.partial_path``."""
        if self._proc is not None:
            return self.partial_path

        self.config.dest.parent.mkdir(parents=True, exist_ok=True)
        if self.is_sequence:
            if self.partial_path.exists():
                shutil.rmtree(self.partial_path, ignore_errors=True)
            self.partial_path.mkdir(parents=True, exist_ok=True)

        use_nvenc = (
            self.config.mode == "composite"
            and self.config.prefer_nvenc
            and detect_nvenc_available()
        )
        cmd = build_ffmpeg_command(self.config, self.partial_path, use_nvenc=use_nvenc)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=4 * 1024 * 1024,
            creationflags=windows_creationflags(),
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc.stderr,),
            name="vmt-ffmpeg-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        return self.partial_path

    def _drain_stderr(self, pipe: IO[bytes] | None) -> None:
        if pipe is None:
            return
        for raw_line in pipe:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_lines.append(line)

    def _tail_stderr(self, max_lines: int = 20) -> str:
        lines = list(self._stderr_lines)[-max_lines:]
        return "\n".join(lines)

    def _cleanup_partial(self) -> None:
        if not self.partial_path.exists():
            return
        if self.partial_path.is_dir():
            shutil.rmtree(self.partial_path, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                self.partial_path.unlink()

    def write_frame(self, data: bytes | bytearray | memoryview) -> None:
        """Stream one raw frame into FFmpeg stdin."""
        if self._proc is None or self._proc.stdin is None:
            raise BadInputError("ExportSession has not been started")
        if len(data) != self.expected_frame_bytes:
            raise BadInputError(
                f"Export frame size mismatch: expected {self.expected_frame_bytes}, got {len(data)}"
            )
        try:
            self._proc.stdin.write(data)
            self._frames_written += 1
        except OSError as exc:
            tail = self._tail_stderr()
            self.abort()
            if exc.errno == errno.ENOSPC or "No space left" in tail:
                raise DiskFullError("Disk full while writing export frame.") from exc
            raise FfmpegError(f"FFmpeg pipe write failed: {exc}", details=tail) from exc

    def finish(self) -> tuple[Path, int, int]:
        """Close stdin, wait for FFmpeg exit, fsync, and atomically rename to ``dest``."""
        if self._proc is None:
            raise BadInputError("ExportSession has not been started")
        proc = self._proc
        self._proc = None

        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.flush()
            with contextlib.suppress(OSError):
                proc.stdin.close()

        rc = proc.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
            self._stderr_thread = None

        if rc != 0:
            tail = self._tail_stderr()
            self._cleanup_partial()
            if "No space left on device" in tail:
                raise DiskFullError("Disk full during FFmpeg export.")
            raise FfmpegError(f"FFmpeg exited with code {rc}", details=tail)

        if self.is_sequence:
            if self.config.dest.exists() and self.config.overwrite:
                shutil.rmtree(self.config.dest)
            replace_with_retry(self.partial_path, self.config.dest)
            suffix = (
                ".exr" if self.config.preset in {"exr_sequence", "exr_rgba_sequence"} else ".png"
            )
            total_bytes = sum(p.stat().st_size for p in self.config.dest.glob(f"*{suffix}"))
        else:
            with self.partial_path.open("r+b") as fh:
                os.fsync(fh.fileno())
            replace_with_retry(self.partial_path, self.config.dest)
            total_bytes = self.config.dest.stat().st_size

        self._closed = True
        return self.config.dest, total_bytes, self._frames_written

    def abort(self) -> None:
        """Terminate FFmpeg cleanly (<= 2 s) and delete this run's ``.partial`` output."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=1.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
            self._stderr_thread = None
        self._cleanup_partial()
        self._closed = True

    def __enter__(self) -> ExportSession:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if not self._closed:
            self.abort()
