"""Application identity and all external/internal identifiers (PB-05, P-17, D-13, FR-Y01).

Every identifier (app name, data folder, executables, installer ID, registry keys,
log/config/project filenames, and shared-memory prefix) is defined exclusively here so
that adopting the final name before M6B-02 requires editing only this module.
"""

from typing import Final

APP_NAME: Final[str] = "VMT"
APP_SLUG: Final[str] = "vmt"
APP_TITLE: Final[str] = "VMT"
APP_VERSION: Final[str] = "0.2.0"
NON_COMMERCIAL_NOTICE: Final[str] = "Non-commercial use only."

DATA_DIR_NAME: Final[str] = "VMT"
DATA_DIR_ENV_VAR: Final[str] = "VMT_DATA_DIR"
EDGETAM_CKPT_ENV_VAR: Final[str] = "VMT_EDGETAM_CKPT"
MATANYONE_E_CKPT_ENV_VAR: Final[str] = "VMT_MATANYONE_E_CKPT"
MATANYONE2_CKPT_ENV_VAR: Final[str] = "VMT_MATANYONE2_CKPT"
FFMPEG_DIR_ENV_VAR: Final[str] = "VMT_FFMPEG_DIR"

UI_EXECUTABLE_NAME: Final[str] = "VMT.exe"
WORKER_EXECUTABLE_NAME: Final[str] = "vmt-worker.exe"
THIRD_PARTY_LICENSES_FILENAME: Final[str] = "THIRD_PARTY_LICENSES.txt"
PORTABLE_CONFIG_FILENAME: Final[str] = "portable.json"

LOG_FILENAME: Final[str] = "vmt.log"
CONFIG_FILENAME: Final[str] = "config.json"
LOCK_FILENAME: Final[str] = "session.lock"
MANIFEST_FILENAME: Final[str] = "manifest.json"
PROJECT_FILE_EXTENSION: Final[str] = ".vmt.json"

SHM_PREFIX: Final[str] = "vmt"

INSTALLER_APP_ID: Final[str] = "VMT"
REGISTRY_KEY_PATH: Final[str] = r"Software\VMT"
SHORTCUT_NAME: Final[str] = "VMT"


def shm_block_name(session_id: str, role: str, seq: int) -> str:
    """Return the canonical shared-memory block name: ``vmt-<session>-<role>-<seq>``.

    Raises:
        ValueError: If ``session_id`` or ``role`` is empty, or ``seq`` is negative.
    """
    if not session_id or not role:
        raise ValueError("session_id and role must be non-empty")
    if seq < 0:
        raise ValueError("seq must be non-negative")
    return f"{SHM_PREFIX}-{session_id}-{role}-{seq:04d}"
