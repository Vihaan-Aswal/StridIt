# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder (.onedir) release spec for VMT (M6B-01, D-13, P-16, P-17).

Strictly onedir (exclude_binaries=True + COLLECT); onefile is forbidden (D-13).
Executable name and bundle folder are sourced exclusively from src/vmt/core/identity.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vmt.core.identity import THIRD_PARTY_LICENSES_FILENAME, UI_EXECUTABLE_NAME

EXE_STEM = Path(UI_EXECUTABLE_NAME).stem
DOWNLOADS_ROOT = Path(r"D:\Video Masking Project Downloads")
FFMPEG_BIN = DOWNLOADS_ROOT / "tools" / "ffmpeg" / "bin"
LICENSES_FILE = Path(
    os.environ.get(
        "VMT_LICENSES_FILE",
        str(DOWNLOADS_ROOT / "build" / THIRD_PARTY_LICENSES_FILENAME),
    )
)

datas: list[tuple[str, str]] = [
    (str(REPO_ROOT / "third_party" / "licenses"), "third_party/licenses"),
    (str(SRC_DIR / "vmt" / "core" / "models.json"), "vmt/core"),
]
if LICENSES_FILE.is_file():
    datas.append((str(LICENSES_FILE), "."))

ICON_FILE = os.environ.get("VMT_ICON_FILE", "").strip()
VERSION_FILE = os.environ.get("VMT_VERSION_FILE", "").strip()
if ICON_FILE and Path(ICON_FILE).is_file():
    datas.append((ICON_FILE, "."))

datas += collect_data_files("sam2")
datas += collect_data_files("matanyone2")
datas += collect_data_files("hydra")
datas += collect_data_files("omegaconf")

binaries: list[tuple[str, str]] = []
binaries += collect_dynamic_libs("torchvision")
for tool_exe in ("ffmpeg.exe", "ffprobe.exe"):
    tool_path = FFMPEG_BIN / tool_exe
    if tool_path.is_file():
        binaries.append((str(tool_path), "bin"))

hiddenimports: list[str] = [
    "timm.models.repvit",
    "pynvml",
    "av",
    "scipy.ndimage",
]
hiddenimports += collect_submodules("vmt")
hiddenimports += collect_submodules("torchvision")
hiddenimports += collect_submodules("sam2")
hiddenimports += collect_submodules("matanyone2")

a = Analysis(
    [str(REPO_ROOT / "packaging" / "vmt_launcher.py")],
    pathex=[
        str(SRC_DIR),
        str(DOWNLOADS_ROOT / "src" / "EdgeTAM"),
        str(DOWNLOADS_ROOT / "src" / "MatAnyone2"),
    ],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "_tkinter",
        "matplotlib",
        "pytest",
        "IPython",
        "notebook",
        "jupyter",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=EXE_STEM,
    icon=ICON_FILE if ICON_FILE and Path(ICON_FILE).is_file() else None,
    version=VERSION_FILE if VERSION_FILE and Path(VERSION_FILE).is_file() else None,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=EXE_STEM,
)
