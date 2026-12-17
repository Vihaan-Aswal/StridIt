"""Application identity and all external/internal identifiers (PB-05, P-17, D-13, FR-Y01).

Every identifier (app name, data folder, executables, installer ID, registry keys,
log/config/project filenames, and shared-memory prefix) is defined exclusively here so
that branding changes require editing only this module.
"""

from typing import Final

APP_NAME: Final[str] = "StridIt"
APP_SLUG: Final[str] = "stridit"
APP_TITLE: Final[str] = "StridIt"
APP_VERSION: Final[str] = "1.1.0"
NON_COMMERCIAL_NOTICE: Final[str] = "Non-commercial use only."

DATA_DIR_NAME: Final[str] = "StridIt"
DATA_DIR_ENV_VAR: Final[str] = "STRIDIT_DATA_DIR"
LEGACY_DATA_DIR_ENV_VAR: Final[str] = "STRIDIT_DATA_DIR"
EDGETAM_CKPT_ENV_VAR: Final[str] = "STRIDIT_EDGETAM_CKPT"
MATANYONE_E_CKPT_ENV_VAR: Final[str] = "STRIDIT_MATANYONE_E_CKPT"
FFMPEG_DIR_ENV_VAR: Final[str] = "STRIDIT_FFMPEG_DIR"

UI_EXECUTABLE_NAME: Final[str] = "StridIt.exe"
WORKER_EXECUTABLE_NAME: Final[str] = "stridit-worker.exe"
THIRD_PARTY_LICENSES_FILENAME: Final[str] = "THIRD_PARTY_LICENSES.txt"
PORTABLE_CONFIG_FILENAME: Final[str] = "portable.json"

LOG_FILENAME: Final[str] = "stridit.log"
CONFIG_FILENAME: Final[str] = "config.json"
LOCK_FILENAME: Final[str] = "session.lock"
MANIFEST_FILENAME: Final[str] = "manifest.json"
PROJECT_FILE_EXTENSION: Final[str] = ".stridit.json"
LEGACY_PROJECT_FILE_EXTENSION: Final[str] = ".vmt.json"
PROJECT_FILE_EXTENSIONS: Final[tuple[str, ...]] = (
    ".stridit",
    PROJECT_FILE_EXTENSION,
    LEGACY_PROJECT_FILE_EXTENSION,
)

SHM_PREFIX: Final[str] = "stridit"

INSTALLER_APP_ID: Final[str] = "StridIt"
REGISTRY_KEY_PATH: Final[str] = r"Software\StridIt"
SHORTCUT_NAME: Final[str] = "StridIt"
APP_USER_MODEL_ID: Final[str] = "StridIt.Desktop.App"
DEFAULT_EXPORTS_DIR_NAME: Final[str] = "StridIt Exports"


def shm_block_name(session_id: str, role: str, seq: int) -> str:
    """Return the canonical shared-memory block name: ``<prefix>-<session>-<role>-<seq>``.

    Raises:
        ValueError: If ``session_id`` or ``role`` is empty, or ``seq`` is negative.
    """
    if not session_id or not role:
        raise ValueError("session_id and role must be non-empty")
    if seq < 0:
        raise ValueError("seq must be non-negative")
    return f"{SHM_PREFIX}-{session_id}-{role}-{seq:04d}"
