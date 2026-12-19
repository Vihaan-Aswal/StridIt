"""Unit tests for M0-10 typed error model and docs/07 §9 user-message catalogue."""

from __future__ import annotations

from stridit.core.errors import (
    ERROR_CODE_TO_CLASS,
    ErrorCode,
    FfmpegError,
    GpuOomError,
    InternalError,
    MessageKey,
    VramGuardError,
    error_from_code,
    exception_to_vmt_error,
    format_error_for_user,
    format_user_message,
)


def test_every_error_code_maps_1_to_1_to_exception_class() -> None:
    assert set(ERROR_CODE_TO_CLASS.keys()) == set(ErrorCode)
    for code, cls in ERROR_CODE_TO_CLASS.items():
        err = cls("sample")
        assert err.code is code
        assert format_error_for_user(err)


def test_unknown_exception_maps_to_e_internal() -> None:
    converted = exception_to_vmt_error(RuntimeError("boom"))
    assert isinstance(converted, InternalError)
    assert converted.code is ErrorCode.E_INTERNAL
    assert "boom" in converted.detail


def test_unknown_error_code_maps_to_e_internal() -> None:
    err = error_from_code("E_DOES_NOT_EXIST", "weird")
    assert isinstance(err, InternalError)
    assert err.code is ErrorCode.E_INTERNAL


def test_docs_07_exact_user_messages() -> None:
    assert format_user_message(MessageKey.VFR_SOURCE) == (
        "This video has a variable frame rate. "
        "The matte will have one frame per source frame at a constant rate."
    )
    assert format_user_message(MessageKey.ROTATION_TAG, deg=90, w=1080, h=1920) == (
        "This video is rotated by 90°. The matte uses the displayed orientation (1080 x 1920)."
    )
    assert format_user_message(MessageKey.DRIVER_TOO_OLD, min="560.94") == (
        "The NVIDIA driver is older than 560.94. Update the driver to use AI features."
    )
    assert format_error_for_user(GpuOomError()) == (
        "The GPU ran out of memory. The job was stopped. Close other GPU programs and try again."
    )
    assert format_error_for_user(VramGuardError(free="1.2", need="2.5")) == (
        "Not enough free GPU memory (1.2 GB free, 2.5 GB needed). "
        "Close other programs that use the GPU and try again."
    )
    assert "line 20" in format_error_for_user(FfmpegError("line 20"))
