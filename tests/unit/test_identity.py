"""Unit tests for application identity isolation (PB-05, P-17)."""

from __future__ import annotations

import pathlib
import re
import unittest

from stridit.core import identity


class TestIdentity(unittest.TestCase):
    """Verify identity constants and helper behavior."""

    def test_constants_non_empty(self) -> None:
        constants = (
            identity.APP_NAME,
            identity.APP_SLUG,
            identity.APP_TITLE,
            identity.DATA_DIR_NAME,
            identity.DATA_DIR_ENV_VAR,
            identity.UI_EXECUTABLE_NAME,
            identity.WORKER_EXECUTABLE_NAME,
            identity.LOG_FILENAME,
            identity.CONFIG_FILENAME,
            identity.LOCK_FILENAME,
            identity.MANIFEST_FILENAME,
            identity.PROJECT_FILE_EXTENSION,
            identity.SHM_PREFIX,
            identity.INSTALLER_APP_ID,
            identity.REGISTRY_KEY_PATH,
            identity.SHORTCUT_NAME,
        )
        for value in constants:
            self.assertTrue(value, f"Expected non-empty identity constant, got {value!r}")

    def test_shm_block_name_format(self) -> None:
        name = identity.shm_block_name("ab12", "media", 7)
        self.assertEqual(name, f"{identity.SHM_PREFIX}-ab12-media-0007")

    def test_shm_block_name_validation(self) -> None:
        with self.assertRaises(ValueError):
            identity.shm_block_name("", "media", 0)
        with self.assertRaises(ValueError):
            identity.shm_block_name("ab12", "", 0)
        with self.assertRaises(ValueError):
            identity.shm_block_name("ab12", "media", -1)

    def test_no_hardcoded_app_name_outside_identity_module(self) -> None:
        src_root = pathlib.Path(__file__).resolve().parents[2] / "src" / "stridit"
        identity_path = src_root / "core" / "identity.py"
        for py_file in src_root.rglob("*.py"):
            if py_file == identity_path or py_file.name == "__init__.py":
                continue
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn(
                identity.APP_NAME,
                text,
                f"{py_file} must import identifiers from stridit.core.identity (P-17)",
            )

    def test_no_external_downloads_path_references(self) -> None:
        """Prevent regression to the removed external downloads directory."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        this_file = pathlib.Path(__file__).resolve()
        needle = "Video Masking Project" + " Downloads"
        roots = ("src", "tests", "scripts", "packaging", "docs", "README.md", "USER_GUIDE.md")
        hits: list[str] = []
        for root in roots:
            target = repo_root / root
            if not target.exists():
                continue
            files = (
                [target]
                if target.is_file()
                else [p for p in target.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
            )
            for p in files:
                if p.resolve() == this_file:
                    continue
                try:
                    text = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                if needle in text:
                    hits.append(str(p.relative_to(repo_root)))
        self.assertEqual(hits, [], f"Forbidden external downloads path found in: {hits}")

    def test_no_legacy_vmt_branding_or_imports(self) -> None:
        """Prevent legacy vmt imports, vmt_data paths, or VMT product branding regressions."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        roots = ("src", "packaging", "README.md", "USER_GUIDE.md")
        forbidden_patterns = (
            re.compile(r"\bfrom\s+vmt\b"),
            re.compile(r"\bimport\s+vmt\b"),
            re.compile(r"\bvmt_data\b"),
            re.compile(r"\bVMT\b"),
        )
        hits: list[str] = []
        for root in roots:
            target = repo_root / root
            if not target.exists():
                continue
            files = (
                [target]
                if target.is_file()
                else [p for p in target.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
            )
            for p in files:
                try:
                    text = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for pat in forbidden_patterns:
                    if pat.search(text):
                        hits.append(f"{p.relative_to(repo_root)} matched {pat.pattern}")
        self.assertEqual(hits, [], f"Legacy VMT references found: {hits}")
