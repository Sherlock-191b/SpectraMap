# -*- mode: python ; coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""PyInstaller recipe: one folder holding the GUI and the command-line program.

Build from the project root, in an environment where SpectraMap is installed:

    python -m PyInstaller packaging/spectramap.spec --noconfirm --clean
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

HERE = Path(SPECPATH)
ICON = HERE.parent / "src" / "spectramap" / "resources" / "app_icon.ico"
ICON_ARGUMENT = str(ICON) if sys.platform == "win32" else None

DATAS = collect_data_files("spectramap")
HIDDEN_IMPORTS = [
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "matplotlib.backends.backend_ps",
]
EXCLUDES = ["tkinter", "pytest", "IPython", "jupyter_client"]


def analyse(script):
    return Analysis(
        [str(HERE / script)],
        pathex=[],
        binaries=[],
        datas=DATAS,
        hiddenimports=HIDDEN_IMPORTS,
        hookspath=[],
        runtime_hooks=[],
        excludes=EXCLUDES,
        noarchive=False,
    )


gui = analyse("entry_gui.py")
cli = analyse("entry_cli.py")

gui_exe = EXE(
    PYZ(gui.pure),
    gui.scripts,
    [],
    exclude_binaries=True,
    name="SpectraMap",
    console=False,
    icon=ICON_ARGUMENT,
    upx=False,
)
cli_exe = EXE(
    PYZ(cli.pure),
    cli.scripts,
    [],
    exclude_binaries=True,
    name="spectramap-cli",
    console=True,
    upx=False,
)

COLLECT(
    gui_exe,
    cli_exe,
    gui.binaries,
    gui.datas,
    cli.binaries,
    cli.datas,
    strip=False,
    upx=False,
    name="SpectraMap",
)