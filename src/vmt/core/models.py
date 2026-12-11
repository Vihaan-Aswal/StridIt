"""Model weight resolution and SHA-256 integrity verification (M3-01, P-07, FR-Y01).

Verifies ``edgetam.pt`` and MatAnyone 2 ``model.safetensors`` against recorded
SHA-256 digests (E-M11 / requirements.lock) and raises ``ModelMissingError``
(``E_MODEL_MISSING``) when weights are absent or corrupt.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vmt.core.config import load_config
from vmt.core.errors import BadInputError, CancelledError, ModelMissingError
from vmt.core.identity import (
    APP_NAME,
    APP_VERSION,
    EDGETAM_CKPT_ENV_VAR,
    MATANYONE2_CKPT_ENV_VAR,
    MATANYONE_E_CKPT_ENV_VAR,
)

logger = logging.getLogger(__name__)

DEV_EDGETAM_DEFAULT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")
DEV_MATANYONE_E_DEFAULT = Path(
    r"D:\Video Masking Project Downloads\models\matanyone_e\matanyone_e.pth"
)
DEV_HF_HOME_DEFAULT = Path(r"D:\Video Masking Project Downloads\cache\hf")


@dataclass(frozen=True)
class ModelSpec:
    """Canonical model weight metadata and expected SHA-256 digest (P-07)."""

    name: str
    filename: str
    sha256: str
    env_var: str
    subdir: str
    url: str = ""
    size_bytes: int = 0
    licence_id: str = ""


def _default_model_specs() -> dict[str, ModelSpec]:
    return {
        "edgetam": ModelSpec(
            name="edgetam",
            filename="edgetam.pt",
            sha256="ED2D4850B8792C239689B043C47046EC239B6E808A3D9B6AE676C803FD8780DF",
            env_var=EDGETAM_CKPT_ENV_VAR,
            subdir="edgetam",
            url="https://github.com/facebookresearch/EdgeTAM/raw/main/checkpoints/edgetam.pt",
            size_bytes=56116523,
            licence_id="Apache-2.0",
        ),
        "matanyone_e": ModelSpec(
            name="matanyone_e",
            filename="matanyone_e.pth",
            sha256="196FAA531F16065E1033E2A1B68996CBDA10E9543F891E870D77B0D3A7055C8F",
            env_var=MATANYONE_E_CKPT_ENV_VAR,
            subdir="matanyone_e",
            url="https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth",
            size_bytes=125662094,
            licence_id="S-Lab-1.0 (Non-commercial use only)",
        ),
        "matanyone2": ModelSpec(
            name="matanyone2",
            filename="model.safetensors",
            sha256="70D3BF1D85D0AAF2020F9EF3577239F4F83B77C2BA47FCA1EEBAAF872F9AD40F",
            env_var=MATANYONE2_CKPT_ENV_VAR,
            subdir="matanyone2",
            url="https://huggingface.co/PeiqingYang/MatAnyone2/resolve/main/model.safetensors",
            size_bytes=141199924,
            licence_id="S-Lab-1.0 (Non-commercial use only)",
        ),
    }


def _find_manifest_path() -> Path | None:
    candidates = [Path(__file__).resolve().parent / "models.json"]
    meipass: object = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        candidates.append(Path(meipass) / "vmt" / "core" / "models.json")
        candidates.append(Path(meipass) / "models.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_model_manifest(manifest_path: Path | None = None) -> dict[str, ModelSpec]:
    """Load model manifest from bundled ``models.json`` (falls back to built-in defaults)."""
    path = manifest_path if manifest_path is not None else _find_manifest_path()
    if path is None or not path.is_file():
        return _default_model_specs()
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("models", [])
        specs: dict[str, ModelSpec] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            name = str(item["name"])
            specs[name] = ModelSpec(
                name=name,
                filename=str(item["filename"]),
                sha256=str(item["sha256"]).upper(),
                env_var=str(item["env_var"]),
                subdir=str(item["subdir"]),
                url=str(item.get("url", "")),
                size_bytes=int(item.get("size_bytes", 0)),
                licence_id=str(item.get("licence_id", "")),
            )
        if specs:
            return specs
    except Exception:
        logger.warning("Failed to parse models.json at %s; using built-in defaults", path)
    return _default_model_specs()


MODEL_SPECS: dict[str, ModelSpec] = load_model_manifest()


def compute_file_sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """Return uppercase hex SHA-256 of ``path`` using streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _find_hf_matanyone2_safetensors() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", str(DEV_HF_HOME_DEFAULT)))
    snapshots_dir = hf_home / "hub" / "models--PeiqingYang--MatAnyone2" / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    for snap in sorted(snapshots_dir.iterdir(), reverse=True):
        candidate = snap / "model.safetensors"
        if candidate.is_file():
            return candidate
    return None


def resolve_model_path(
    model_name: str,
    *,
    override_path: str | Path | None = None,
) -> Path | None:
    """Resolve the local filesystem path for ``model_name`` without verifying its hash."""
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise BadInputError(f"Unknown model {model_name!r}; expected one of {sorted(MODEL_SPECS)}")

    if override_path is not None:
        p = Path(override_path)
        return p if p.is_file() else None

    env_val = os.environ.get(spec.env_var, "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_file() else None

    models_dir = load_config().resolved_models_dir()
    for cfg_candidate in (models_dir / spec.subdir / spec.filename, models_dir / spec.filename):
        if cfg_candidate.is_file():
            return cfg_candidate

    if model_name == "edgetam":
        if DEV_EDGETAM_DEFAULT.is_file():
            return DEV_EDGETAM_DEFAULT
        return None

    if model_name == "matanyone_e":
        if DEV_MATANYONE_E_DEFAULT.is_file():
            return DEV_MATANYONE_E_DEFAULT
        return None

    if model_name == "matanyone2":
        return _find_hf_matanyone2_safetensors()

    return None


def verify_model_weights(
    model_name: str,
    *,
    override_path: str | Path | None = None,
) -> Path:
    """Resolve and verify SHA-256 of ``model_name`` weights, raising ``ModelMissingError``."""
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise BadInputError(f"Unknown model {model_name!r}; expected one of {sorted(MODEL_SPECS)}")

    path = resolve_model_path(model_name, override_path=override_path)
    if path is None or not path.is_file():
        raise ModelMissingError(f"Model '{model_name}' weights ({spec.filename}) not found.")

    actual_sha = compute_file_sha256(path)
    if actual_sha != spec.sha256:
        raise ModelMissingError(
            f"Model '{model_name}' SHA-256 mismatch at '{path.name}': "
            f"expected {spec.sha256[:12]}..., got {actual_sha[:12]}..."
        )

    logger.info("Verified %s weights: %s (SHA-256 OK)", model_name, path.name)
    return path


@dataclass(frozen=True)
class ModelStatus:
    """Offline verification status for a single model weight file (M6A-02, FR-Y01)."""

    name: str
    filename: str
    expected_sha256: str
    resolved_path: Path | None
    state: Literal["verified", "missing", "corrupt"]
    size_bytes: int
    detail: str


def inspect_model_status(
    model_name: str,
    *,
    verify_hash: bool = True,
    override_path: str | Path | None = None,
) -> ModelStatus:
    """Inspect local model weight status strictly offline without raising."""
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise BadInputError(f"Unknown model {model_name!r}; expected one of {sorted(MODEL_SPECS)}")

    path = resolve_model_path(model_name, override_path=override_path)
    if path is None or not path.is_file():
        return ModelStatus(
            name=spec.name,
            filename=spec.filename,
            expected_sha256=spec.sha256,
            resolved_path=None,
            state="missing",
            size_bytes=0,
            detail=f"Expected {spec.filename} in models directory.",
        )

    size_bytes = path.stat().st_size
    if not verify_hash:
        return ModelStatus(
            name=spec.name,
            filename=spec.filename,
            expected_sha256=spec.sha256,
            resolved_path=path,
            state="verified",
            size_bytes=size_bytes,
            detail="Found (hash check skipped).",
        )

    actual_sha = compute_file_sha256(path)
    if actual_sha != spec.sha256:
        return ModelStatus(
            name=spec.name,
            filename=spec.filename,
            expected_sha256=spec.sha256,
            resolved_path=path,
            state="corrupt",
            size_bytes=size_bytes,
            detail=f"SHA-256 mismatch (got {actual_sha[:12]}..., expected {spec.sha256[:12]}...).",
        )

    return ModelStatus(
        name=spec.name,
        filename=spec.filename,
        expected_sha256=spec.sha256,
        resolved_path=path,
        state="verified",
        size_bytes=size_bytes,
        detail="SHA-256 verified.",
    )


def inspect_all_models(*, verify_hash: bool = True) -> list[ModelStatus]:
    """Return offline status for all registered models."""
    return [inspect_model_status(name, verify_hash=verify_hash) for name in MODEL_SPECS]


def _validate_download_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        return url
    if scheme == "http" and host in {"127.0.0.1", "localhost"}:
        return url
    raise BadInputError(f"Unsupported or insecure model download URL: {url!r}")


def _replace_with_retry(src: Path, dst: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1)


def download_model_weights(
    model_name: str,
    *,
    dest_dir: Path | None = None,
    url_override: str | None = None,
    expected_sha256_override: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout_s: float = 30.0,
) -> Path:
    """Explicit user-initiated model download with HTTP Range resume and SHA-256 check.

    Strictly never called automatically; only invoked when the user explicitly clicks
    Download/Resume in ``ModelManagerDialog`` (FR-Y01, FR-Y06, T-I02).
    """
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise BadInputError(f"Unknown model {model_name!r}; expected one of {sorted(MODEL_SPECS)}")

    url = _validate_download_url(url_override if url_override is not None else spec.url)
    expected_sha = (
        expected_sha256_override.upper() if expected_sha256_override is not None else spec.sha256
    )
    root_dir = dest_dir if dest_dir is not None else load_config().resolved_models_dir()
    target_dir = root_dir / spec.subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / spec.filename
    partial_path = target_dir / f"{spec.filename}.partial"

    existing_bytes = partial_path.stat().st_size if partial_path.is_file() else 0
    headers: dict[str, str] = {"User-Agent": f"{APP_NAME}/{APP_VERSION}"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    mode = "wb"
    downloaded = 0
    total_bytes = spec.size_bytes

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            if status == 206 and existing_bytes > 0:
                mode = "ab"
                downloaded = existing_bytes
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range:
                    raw_total = content_range.rsplit("/", 1)[-1].strip()
                    if raw_total.isdigit():
                        total_bytes = int(raw_total)
            else:
                mode = "wb"
                downloaded = 0
                raw_len = resp.headers.get("Content-Length", "")
                if raw_len.isdigit():
                    total_bytes = int(raw_len)

            if on_progress is not None:
                on_progress(downloaded, total_bytes)

            with partial_path.open(mode) as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        fh.flush()
                        os.fsync(fh.fileno())
                        raise CancelledError("Model download cancelled by user.")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        on_progress(downloaded, total_bytes)
                fh.flush()
                os.fsync(fh.fileno())
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and partial_path.is_file():
            # Partial file may already be complete; verify below or restart if corrupt.
            pass
        else:
            raise ModelMissingError(f"Download failed for '{model_name}': HTTP {exc.code}") from exc
    except CancelledError:
        raise
    except OSError as exc:
        raise ModelMissingError(
            f"Download interrupted for '{model_name}': {exc}. Click Download / Resume to continue."
        ) from exc

    actual_sha = compute_file_sha256(partial_path)
    if actual_sha != expected_sha:
        with contextlib.suppress(OSError):
            partial_path.unlink()
        raise ModelMissingError(
            f"SHA-256 mismatch for '{model_name}' (got {actual_sha[:12]}..., "
            f"expected {expected_sha[:12]}...). Partial file deleted; click Download to retry."
        )

    _replace_with_retry(partial_path, final_path)
    logger.info("Downloaded and verified %s -> %s", model_name, final_path)
    return final_path
