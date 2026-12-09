"""Model weight resolution and SHA-256 integrity verification (M3-01, P-07, FR-Y01).

Verifies ``edgetam.pt`` and MatAnyone 2 ``model.safetensors`` against recorded
SHA-256 digests (E-M11 / requirements.lock) and raises ``ModelMissingError``
(``E_MODEL_MISSING``) when weights are absent or corrupt.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vmt.core.config import load_config
from vmt.core.errors import BadInputError, ModelMissingError
from vmt.core.identity import EDGETAM_CKPT_ENV_VAR, MATANYONE2_CKPT_ENV_VAR

logger = logging.getLogger(__name__)

DEV_EDGETAM_DEFAULT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")
DEV_HF_HOME_DEFAULT = Path(r"D:\Video Masking Project Downloads\cache\hf")


@dataclass(frozen=True)
class ModelSpec:
    """Canonical model weight metadata and expected SHA-256 digest (P-07)."""

    name: str
    filename: str
    sha256: str
    env_var: str
    subdir: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "edgetam": ModelSpec(
        name="edgetam",
        filename="edgetam.pt",
        sha256="ED2D4850B8792C239689B043C47046EC239B6E808A3D9B6AE676C803FD8780DF",
        env_var=EDGETAM_CKPT_ENV_VAR,
        subdir="edgetam",
    ),
    "matanyone2": ModelSpec(
        name="matanyone2",
        filename="model.safetensors",
        sha256="70D3BF1D85D0AAF2020F9EF3577239F4F83B77C2BA47FCA1EEBAAF872F9AD40F",
        env_var=MATANYONE2_CKPT_ENV_VAR,
        subdir="matanyone2",
    ),
}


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
