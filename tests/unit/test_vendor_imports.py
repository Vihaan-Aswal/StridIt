"""Guard tests for EdgeTAM (sam2) and MatAnyone-E transitive runtime dependencies."""

from __future__ import annotations

import importlib
import importlib.util
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_RUNTIME_DEPS = frozenset(
    {
        "pyside6",
        "numpy",
        "opencv-python-headless",
        "av",
        "psutil",
        "nvidia-ml-py",
        "hydra-core",
        "omegaconf",
        "pillow",
        "tqdm",
        "imageio",
        "requests",
        "huggingface-hub",
        "iopath",
    }
)
FORBIDDEN_BASE_DEPS = frozenset({"torch", "torchvision", "timm"})


def _normalize_dep_name(spec: str) -> str:
    m = re.match(r"^\s*([A-Za-z0-9._-]+)", spec)
    assert m is not None, f"Unparseable dependency spec: {spec!r}"
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def test_pyproject_declares_vendor_runtime_dependencies() -> None:
    """Ensure all non-torch/non-timm runtime deps for EdgeTAM & MatAnyone-E are declared."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {_normalize_dep_name(s) for s in data["project"]["dependencies"]}
    missing = sorted(REQUIRED_RUNTIME_DEPS - declared)
    assert not missing, f"Missing runtime dependencies in pyproject.toml: {missing}"
    forbidden = sorted(FORBIDDEN_BASE_DEPS & declared)
    assert not forbidden, (
        f"Do not put {forbidden} in [project.dependencies] "
        "(keeps CUDA cu126 / CPU CI torch installs safe)."
    )


def test_edgetam_runtime_entry_points_importable() -> None:
    """Verify every sam2 module imported by TrackerWorker resolves cleanly when installed."""
    if importlib.util.find_spec("sam2") is None:
        pytest.skip("sam2 (EdgeTAM) is not installed in this environment")
    for mod_name in (
        "sam2.build_sam",
        "sam2.sam2_video_predictor",
        "sam2.modeling.perceiver",
        "sam2.modeling.backbones.timm",
        "sam2.utils.misc",
    ):
        importlib.import_module(mod_name)


def test_matanyone_e_runtime_entry_points_importable() -> None:
    """Verify every matanyone_e module imported by MattingWorker resolves cleanly."""
    if importlib.util.find_spec("matanyone_e") is None:
        pytest.skip("matanyone_e (MatAnyone-E) is not installed in this environment")
    for mod_name in (
        "matanyone_e",
        "matanyone_e.model.matanyone_e",
        "matanyone_e.inference.inference_core",
        "matanyone_e.utils.get_default_model",
        "matanyone_e.utils.fuse_encoders",
    ):
        importlib.import_module(mod_name)
