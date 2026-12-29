"""Strictly manual, user-triggered GitHub Releases update checker (v1.2.2).

Pure Python with zero PySide6/torch imports and zero background polling or
telemetry. Only called when the user explicitly clicks Help -> Check for Updates.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from stridit.core.identity import APP_NAME, APP_VERSION

UpdateStatus = Literal["up_to_date", "update_available", "error"]

_SEMVER_RE = re.compile(r"^\s*v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")
DEFAULT_RELEASES_API_URL = f"https://api.github.com/repos/Vihaan-Aswal/{APP_NAME}/releases/latest"
DEFAULT_RELEASES_PAGE_URL = f"https://github.com/Vihaan-Aswal/{APP_NAME}/releases"


@dataclass(frozen=True)
class UpdateCheckResult:
    """Outcome of a single manual release-version check."""

    status: UpdateStatus
    current_version: str
    latest_version: str | None = None
    release_url: str = DEFAULT_RELEASES_PAGE_URL
    error_message: str | None = None


def parse_semver(tag: str) -> tuple[int, int, int] | None:
    """Parse ``vX.Y.Z`` or ``X.Y.Z`` into a 3-tuple of ints, or ``None`` if invalid."""
    m = _SEMVER_RE.match(tag)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _default_urlopen(req: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def check_for_updates(
    current_version: str = APP_VERSION,
    *,
    timeout_s: float = 5.0,
    api_url: str = DEFAULT_RELEASES_API_URL,
    opener: Callable[[urllib.request.Request, float], Any] | None = None,
) -> UpdateCheckResult:
    """Perform a single HTTPS GET to GitHub Releases API and compare versions."""
    cur_tuple = parse_semver(current_version)
    if cur_tuple is None:
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            error_message=f"Could not parse current version '{current_version}'.",
        )

    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"{APP_NAME}/{APP_VERSION}",
        },
        method="GET",
    )
    open_fn = opener if opener is not None else _default_urlopen
    try:
        with open_fn(req, timeout_s) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            error_message=f"Could not reach GitHub Releases ({exc}).",
        )

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            error_message=f"Received an invalid response from GitHub ({exc}).",
        )

    if not isinstance(payload, dict):
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            error_message="Unexpected release metadata format.",
        )

    tag = payload.get("tag_name")
    latest_tuple = parse_semver(tag) if isinstance(tag, str) else None
    if latest_tuple is None:
        return UpdateCheckResult(
            status="error",
            current_version=current_version,
            error_message="Latest release tag could not be parsed.",
        )

    html_url = payload.get("html_url")
    release_url = (
        html_url
        if isinstance(html_url, str) and html_url.startswith("https://")
        else DEFAULT_RELEASES_PAGE_URL
    )
    latest_str = f"{latest_tuple[0]}.{latest_tuple[1]}.{latest_tuple[2]}"

    if latest_tuple > cur_tuple:
        return UpdateCheckResult(
            status="update_available",
            current_version=current_version,
            latest_version=latest_str,
            release_url=release_url,
        )
    return UpdateCheckResult(
        status="up_to_date",
        current_version=current_version,
        latest_version=latest_str,
        release_url=release_url,
    )
