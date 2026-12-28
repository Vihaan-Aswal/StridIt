"""Typed error model and user-message catalogue (M0-10, docs/04 §2.6, docs/07 §9)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Canonical IPC and application error codes from docs/04 §2.6."""

    E_BAD_INPUT = "E_BAD_INPUT"
    E_OOM_GPU = "E_OOM_GPU"
    E_VRAM_GUARD = "E_VRAM_GUARD"
    E_DISK_FULL = "E_DISK_FULL"
    E_FFMPEG = "E_FFMPEG"
    E_MODEL_MISSING = "E_MODEL_MISSING"
    E_CANCELLED = "E_CANCELLED"
    E_INTERNAL = "E_INTERNAL"


class VmtError(Exception):
    """Base typed exception mapped 1-to-1 to an ``ErrorCode``."""

    code: ErrorCode = ErrorCode.E_INTERNAL

    def __init__(self, detail: str = "", **context: Any) -> None:
        super().__init__(detail or self.code.value)
        self.detail = detail
        self.context: dict[str, Any] = dict(context)


class BadInputError(VmtError):
    code = ErrorCode.E_BAD_INPUT


class GpuOomError(VmtError):
    code = ErrorCode.E_OOM_GPU


class VramGuardError(VmtError):
    code = ErrorCode.E_VRAM_GUARD


class DiskFullError(VmtError):
    code = ErrorCode.E_DISK_FULL


class FfmpegError(VmtError):
    code = ErrorCode.E_FFMPEG


class ModelMissingError(VmtError):
    code = ErrorCode.E_MODEL_MISSING


class CancelledError(VmtError):
    code = ErrorCode.E_CANCELLED


class InternalError(VmtError):
    code = ErrorCode.E_INTERNAL


ERROR_CODE_TO_CLASS: dict[ErrorCode, type[VmtError]] = {
    ErrorCode.E_BAD_INPUT: BadInputError,
    ErrorCode.E_OOM_GPU: GpuOomError,
    ErrorCode.E_VRAM_GUARD: VramGuardError,
    ErrorCode.E_DISK_FULL: DiskFullError,
    ErrorCode.E_FFMPEG: FfmpegError,
    ErrorCode.E_MODEL_MISSING: ModelMissingError,
    ErrorCode.E_CANCELLED: CancelledError,
    ErrorCode.E_INTERNAL: InternalError,
}


def exception_to_vmt_error(exc: BaseException) -> VmtError:
    """Convert any exception into a ``VmtError`` (unknown -> ``E_INTERNAL``)."""
    if isinstance(exc, VmtError):
        return exc
    if isinstance(exc, TimeoutError):
        return InternalError(
            str(exc) or "Operation timed out waiting for the worker. Please try again."
        )
    return InternalError(str(exc) or exc.__class__.__name__)


def error_from_code(code: str | ErrorCode, detail: str = "", **context: Any) -> VmtError:
    """Instantiate the typed ``VmtError`` for ``code`` (unknown -> ``InternalError``)."""
    try:
        parsed = ErrorCode(code)
    except ValueError:
        return InternalError(detail or f"Unknown error code: {code}", **context)
    cls = ERROR_CODE_TO_CLASS[parsed]
    return cls(detail, **context)


class MessageKey(StrEnum):
    """Exact user-facing message triggers from docs/07 §9."""

    VFR_SOURCE = "vfr_source"
    ROTATION_TAG = "rotation_tag"
    HDR_LOG_OR_10BIT = "hdr_log_or_10bit"
    NO_COLOUR_TAGS = "no_colour_tags"
    NO_SUPPORTED_GPU = "no_supported_gpu"
    DRIVER_TOO_OLD = "driver_too_old"
    OUTPUT_EXISTS = "output_exists"
    VRAM_GUARD_REFUSED = "vram_guard_refused"
    GPU_OUT_OF_MEMORY = "gpu_out_of_memory"
    DISK_WOULD_FILL = "disk_would_fill"
    DISK_FULL_DURING_EXPORT = "disk_full_during_export"
    FFMPEG_ERROR = "ffmpeg_error"
    MODEL_MISSING_OR_CORRUPT = "model_missing_or_corrupt"
    WORKER_CRASHED = "worker_crashed"
    FINAL_STARTED = "final_started"


# Exact wording from docs/07_UI_UX_Spec.md §9
USER_MESSAGE_TEMPLATES: dict[MessageKey, str] = {
    MessageKey.VFR_SOURCE: (
        "This video has a variable frame rate. "
        "The matte will have one frame per source frame at a constant rate."
    ),
    MessageKey.ROTATION_TAG: (
        "This video is rotated by {deg}°. The matte uses the displayed orientation ({w} x {h})."
    ),
    MessageKey.HDR_LOG_OR_10BIT: (
        "This video is {kind}. The preview is approximate; the matte is not affected."
    ),
    MessageKey.NO_COLOUR_TAGS: "This video has no colour information.",
    MessageKey.NO_SUPPORTED_GPU: (
        "AI features need an NVIDIA GPU with at least 4 GB of memory. Found: {gpu}."
    ),
    MessageKey.DRIVER_TOO_OLD: (
        "The NVIDIA driver is older than {min}. Update the driver to use AI features."
    ),
    MessageKey.OUTPUT_EXISTS: (
        "A file named {name} already exists. Choose another name, or confirm replacing it."
    ),
    MessageKey.VRAM_GUARD_REFUSED: (
        "Not enough free GPU memory ({free} GB free, {need} GB needed). "
        "Close other programs that use the GPU and try again."
    ),
    MessageKey.GPU_OUT_OF_MEMORY: (
        "The GPU ran out of memory. The job was stopped. Close other GPU programs and try again."
    ),
    MessageKey.DISK_WOULD_FILL: (
        "This export needs about {size}. Only {free} is free. "
        "Free some space or choose a lighter preset."
    ),
    MessageKey.DISK_FULL_DURING_EXPORT: (
        "The disk is full. The export was stopped and the incomplete file was removed."
    ),
    MessageKey.FFMPEG_ERROR: "Export failed. Details: {details}",
    MessageKey.MODEL_MISSING_OR_CORRUPT: ("A model file is missing or damaged. Download it again?"),
    MessageKey.WORKER_CRASHED: (
        "The {role} process stopped unexpectedly. Your prompts and edits are safe. Restart it?"
    ),
    MessageKey.FINAL_STARTED: (
        "Final quality takes about {eta}. You can keep reviewing while it runs."
    ),
}


def format_user_message(key: MessageKey, **kwargs: Any) -> str:
    """Format an exact docs/07 §9 user-facing message."""
    return USER_MESSAGE_TEMPLATES[key].format(**kwargs)


def format_error_for_user(error: VmtError) -> str:
    """Map a ``VmtError`` to its user-facing message."""
    ctx = error.context
    if error.code is ErrorCode.E_OOM_GPU:
        return format_user_message(MessageKey.GPU_OUT_OF_MEMORY)
    if error.code is ErrorCode.E_VRAM_GUARD:
        return format_user_message(
            MessageKey.VRAM_GUARD_REFUSED,
            free=ctx.get("free", "?"),
            need=ctx.get("need", "?"),
        )
    if error.code is ErrorCode.E_DISK_FULL:
        return format_user_message(MessageKey.DISK_FULL_DURING_EXPORT)
    if error.code is ErrorCode.E_FFMPEG:
        return format_user_message(
            MessageKey.FFMPEG_ERROR,
            details=ctx.get("details", error.detail),
        )
    if error.code is ErrorCode.E_MODEL_MISSING:
        return format_user_message(MessageKey.MODEL_MISSING_OR_CORRUPT)
    if error.code is ErrorCode.E_CANCELLED:
        return "Cancelled."
    if error.code is ErrorCode.E_BAD_INPUT:
        return f"Invalid input: {error.detail}"
    if "timed out" in error.detail.lower():
        return "The operation timed out. Please try again."
    return (
        "An unexpected error occurred. Check Help → Open Logs Folder or "
        "Help → Copy Diagnostics for details."
    )
