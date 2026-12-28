"""Module boundary and single-source-of-truth identity checks (M0-01, P-17)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "stridit"
APP_ROOT = SRC_ROOT / "app"
IDENTITY_FILE = SRC_ROOT / "core" / "identity.py"

FORBIDDEN_APP_IMPORTS = frozenset(
    {
        "stridit.workers",
        "torch",
        "sam2",
        "edgetam",
        "matanyone2",
        "matanyone_e",
    }
)

IDENTITY_ONLY_LITERALS = frozenset(
    {
        "STRIDIT_DATA_DIR",
        "STRIDIT_EDGETAM_CKPT",
        "STRIDIT_MATANYONE_E_CKPT",
        "STRIDIT_FFMPEG_DIR",
        ".stridit.json",
        "stridit.log",
        "session.lock",
        "manifest.json",
        "config.json",
        "VMT_SHM_",
        "StridIt.exe",
        "stridit-worker.exe",
        "stridit.exe",
        "vmt-worker.exe",
    }
)


def _iter_imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_app_never_imports_workers_or_ai_libraries() -> None:
    """Fail if src/stridit/app/ imports stridit.workers, torch, sam2, edgetam, or matanyone_*."""
    violations: list[str] = []
    for py_file in sorted(APP_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for mod in _iter_imported_modules(tree):
            for forbidden in FORBIDDEN_APP_IMPORTS:
                if mod == forbidden or mod.startswith(f"{forbidden}."):
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} imports {mod}")
    assert not violations, "Forbidden UI imports found:\n" + "\n".join(violations)


def test_identity_literals_live_only_in_identity_module() -> None:
    """App identifiers and filenames must be defined only in core/identity.py."""
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        if py_file.resolve() == IDENTITY_FILE.resolve():
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in IDENTITY_ONLY_LITERALS
            ):
                violations.append(
                    f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} hardcodes {node.value!r}"
                )
    assert not violations, "Identity literals duplicated outside core/identity.py:\n" + "\n".join(
        violations
    )
