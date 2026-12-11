"""Third-party component inventory and notice generation (M6A-03, FR-Y03, T-I04, docs/11 §2 & §9).

Provides the authoritative list of bundled/runtime third-party components,
resolves ``third_party/licenses/`` in both dev and PyInstaller frozen modes,
and builds ``THIRD_PARTY_LICENSES.txt`` for packaging and the About dialog.
"""

from __future__ import annotations

import importlib.metadata
import sys
from dataclasses import dataclass
from pathlib import Path

from vmt.core.identity import (
    APP_NAME,
    APP_VERSION,
    NON_COMMERCIAL_NOTICE,
    THIRD_PARTY_LICENSES_FILENAME,
)


@dataclass(frozen=True)
class ThirdPartyComponent:
    """Metadata for a third-party library or external executable (docs/11 §2)."""

    name: str
    package_name: str | None
    license_name: str
    license_file: str
    notes: str = ""


COMPONENTS: tuple[ThirdPartyComponent, ...] = (
    ThirdPartyComponent(
        name="EdgeTAM (includes SAM 2 code)",
        package_name=None,
        license_name="Apache-2.0",
        license_file="EdgeTAM_Apache-2.0.txt",
        notes="Code and checkpoints under Apache-2.0.",
    ),
    ThirdPartyComponent(
        name="MatAnyone-E",
        package_name=None,
        license_name="S-Lab License 1.0 (Non-commercial use only)",
        license_file="MatAnyone2_S-Lab-1.0.txt",
        notes="Default matting engine (CR-09); MMLab@NTU non-commercial S-Lab License 1.0.",
    ),
    ThirdPartyComponent(
        name="MatAnyone 2",
        package_name=None,
        license_name="S-Lab License 1.0 (Non-commercial use only)",
        license_file="MatAnyone2_S-Lab-1.0.txt",
        notes="Non-commercial use only; copyright notice retained.",
    ),
    ThirdPartyComponent(
        name="PySide6 (Qt for Python)",
        package_name="PySide6",
        license_name="LGPL-3.0-only",
        license_file="PySide6_LGPL-3.0.txt",
        notes="Dynamically linked.",
    ),
    ThirdPartyComponent(
        name="PyAV",
        package_name="av",
        license_name="BSD-3-Clause (with LGPL-2.1+ FFmpeg libraries)",
        license_file="PyAV_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="FFmpeg / FFprobe",
        package_name=None,
        license_name="GPL-3.0 (separate executable)",
        license_file="FFmpeg_GPL-3.0_Notice.txt",
        notes="Invoked out-of-process via subprocess; never linked into the app.",
    ),
    ThirdPartyComponent(
        name="PyTorch",
        package_name="torch",
        license_name="BSD-3-Clause / mixed permissive",
        license_file="PyTorch_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="TorchVision",
        package_name="torchvision",
        license_name="BSD-3-Clause",
        license_file="TorchVision_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="NVIDIA CUDA / cuDNN Runtime",
        package_name=None,
        license_name="NVIDIA EULA",
        license_file="NVIDIA_CUDA_EULA_Notice.txt",
        notes="Runtime DLLs bundled inside PyTorch wheel.",
    ),
    ThirdPartyComponent(
        name="OpenCV (opencv-python)",
        package_name="opencv-python",
        license_name="Apache-2.0",
        license_file="OpenCV_Apache-2.0.txt",
    ),
    ThirdPartyComponent(
        name="NumPy",
        package_name="numpy",
        license_name="BSD-3-Clause",
        license_file="NumPy_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="SciPy",
        package_name="scipy",
        license_name="BSD-3-Clause",
        license_file="SciPy_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="psutil",
        package_name="psutil",
        license_name="BSD-3-Clause",
        license_file="psutil_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="nvidia-ml-py",
        package_name="nvidia-ml-py",
        license_name="BSD-3-Clause",
        license_file="nvidia-ml-py_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="Hydra (hydra-core)",
        package_name="hydra-core",
        license_name="MIT",
        license_file="Hydra_MIT.txt",
    ),
    ThirdPartyComponent(
        name="OmegaConf",
        package_name="omegaconf",
        license_name="BSD-3-Clause",
        license_file="OmegaConf_BSD-3-Clause.txt",
    ),
    ThirdPartyComponent(
        name="einops",
        package_name="einops",
        license_name="MIT",
        license_file="einops_MIT.txt",
    ),
    ThirdPartyComponent(
        name="huggingface_hub",
        package_name="huggingface-hub",
        license_name="Apache-2.0",
        license_file="huggingface_hub_Apache-2.0.txt",
    ),
    ThirdPartyComponent(
        name="safetensors",
        package_name="safetensors",
        license_name="Apache-2.0",
        license_file="safetensors_Apache-2.0.txt",
    ),
    ThirdPartyComponent(
        name="ImageIO",
        package_name="imageio",
        license_name="BSD-2-Clause",
        license_file="ImageIO_BSD-2-Clause.txt",
    ),
    ThirdPartyComponent(
        name="requests",
        package_name="requests",
        license_name="Apache-2.0",
        license_file="requests_Apache-2.0.txt",
    ),
    ThirdPartyComponent(
        name="PyYAML",
        package_name="PyYAML",
        license_name="MIT",
        license_file="PyYAML_MIT.txt",
    ),
    ThirdPartyComponent(
        name="tqdm",
        package_name="tqdm",
        license_name="MIT",
        license_file="tqdm_MIT.txt",
    ),
    ThirdPartyComponent(
        name="timm",
        package_name="timm",
        license_name="Apache-2.0",
        license_file="timm_Apache-2.0.txt",
    ),
)


def _meipass_dir() -> Path | None:
    raw: object = getattr(sys, "_MEIPASS", None)
    if isinstance(raw, str) and raw:
        return Path(raw)
    return None


def resolve_licenses_dir() -> Path:
    """Return the directory containing third-party license text files."""
    if bool(getattr(sys, "frozen", False)):
        meipass = _meipass_dir()
        if meipass is not None:
            candidate = meipass / "third_party" / "licenses"
            if candidate.is_dir():
                return candidate
        exe_candidate = Path(sys.executable).resolve().parent / "third_party" / "licenses"
        if exe_candidate.is_dir():
            return exe_candidate
    return Path(__file__).resolve().parents[3] / "third_party" / "licenses"


def resolve_bundled_notices_file() -> Path | None:
    """Return the bundled ``THIRD_PARTY_LICENSES.txt`` path if present."""
    candidates: list[Path] = []
    if bool(getattr(sys, "frozen", False)):
        candidates.append(Path(sys.executable).resolve().parent / THIRD_PARTY_LICENSES_FILENAME)
        meipass = _meipass_dir()
        if meipass is not None:
            candidates.append(meipass / THIRD_PARTY_LICENSES_FILENAME)
    for path in candidates:
        if path.is_file():
            return path
    return None


def get_component_version(package_name: str | None) -> str:
    """Return installed distribution version or ``'bundled'`` if unavailable."""
    if not package_name:
        return "bundled"
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "bundled"


def load_license_text(component: ThirdPartyComponent, *, licenses_dir: Path | None = None) -> str:
    """Read the license text file for ``component``."""
    base = licenses_dir if licenses_dir is not None else resolve_licenses_dir()
    path = base / component.license_file
    if not path.is_file():
        return f"[License text file '{component.license_file}' not found in {base}]"
    return path.read_text(encoding="utf-8", errors="replace").strip()


def build_third_party_licenses_text(*, licenses_dir: Path | None = None) -> str:
    """Build the complete ``THIRD_PARTY_LICENSES.txt`` document (FR-Y03, T-I04)."""
    base = licenses_dir if licenses_dir is not None else resolve_licenses_dir()
    lines: list[str] = [
        f"{APP_NAME} v{APP_VERSION} — Third-Party Software Notices and Licenses",
        "=" * 72,
        NON_COMMERCIAL_NOTICE,
        "",
        "Component Summary:",
        "-" * 72,
    ]
    for comp in COMPONENTS:
        ver = get_component_version(comp.package_name)
        note_suffix = f" — {comp.notes}" if comp.notes else ""
        lines.append(f"- {comp.name} ({ver}): {comp.license_name}{note_suffix}")

    lines.append("")
    for comp in COMPONENTS:
        ver = get_component_version(comp.package_name)
        lines.extend(
            [
                "=" * 72,
                f"COMPONENT: {comp.name} ({ver})",
                f"LICENSE:   {comp.license_name}",
                "-" * 72,
                load_license_text(comp, licenses_dir=base),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"
