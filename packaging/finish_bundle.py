# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Complete a PyInstaller bundle: add notices and a readme, then pack the archive.

Usage: python packaging/finish_bundle.py <directory that contains the SpectraMap folder>
"""

import hashlib
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

from spectramap import __version__

ROOT = Path(__file__).resolve().parents[1]
BUILD_ONLY = {
    "pip", "setuptools", "wheel", "pyinstaller", "pyinstaller-hooks-contrib",
    "altgraph", "pefile", "pywin32-ctypes", "macholib",
}


def licence_of(distribution):
    meta = distribution.metadata
    text = " ".join((meta.get("License-Expression") or meta.get("License") or "").split())
    if not text or len(text) > 80:
        classifiers = [
            c.split("::")[-1].strip()
            for c in (meta.get_all("Classifier") or [])
            if c.startswith("License ::")
        ]
        text = "; ".join(classifiers) or (text[:77] + "..." if text else "not stated in the package metadata")
    return text


def write_notices(bundle):
    rows = []
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name and name.lower() not in BUILD_ONLY:
            rows.append((name, distribution.version, licence_of(distribution)))
    rows.sort(key=lambda row: row[0].lower())
    lines = [
        "SpectraMap is released under GPL-3.0-or-later (see LICENSE).",
        "This folder also contains the following Python packages, with the licences",
        "stated in their own metadata.",
        "",
        "Qt and PySide6 are used under the LGPL. SpectraMap does not modify them; they",
        "are separate files in the _internal folder. See https://pypi.org/project/PySide6/",
        "and https://www.qt.io/ for their licence texts and source.",
        "",
    ]
    lines += [f"{name:<32} {version:<16} {licence}" for name, version, licence in rows]
    (bundle / "THIRD_PARTY_NOTICES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def readme_text(system):
    lines = [
        f"SpectraMap {__version__}",
        "",
        "Raman and photoluminescence spectra: peak fitting, deconvolution and 2D map analysis.",
        "",
    ]
    if system == "Windows":
        lines += [
            "Start the program: double-click SpectraMap.exe.",
            "Command line: open a terminal in this folder and run  spectramap-cli.exe --help",
            "",
            "Windows may show a SmartScreen warning the first time, because the program is",
            "not code-signed. Choose 'More info', then 'Run anyway'.",
        ]
    else:
        lines += [
            "Start the program: ./SpectraMap",
            "Command line: ./spectramap-cli --help",
            "",
            "Built on Ubuntu 24.04; use that release or a newer distribution. Qt also needs one system library; on Debian and Ubuntu install it with:",
            "    sudo apt install libxcb-cursor0",
        ]
    lines += [
        "",
        "Keep all files in this folder together.",
        "Licence: GPL-3.0-or-later (LICENSE). How to cite: CITATION.cff.",
        "Third-party packages: THIRD_PARTY_NOTICES.txt.",
        "Project: https://github.com/Sherlock-191b/SpectraMap",
    ]
    return "\n".join(lines) + "\n"


def archive(dist_dir, system):
    machine = platform.machine()
    arch = {"AMD64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine, machine.lower())
    key = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(system, system.lower())
    base = dist_dir / f"SpectraMap-{key}-{arch}"
    fmt = "zip" if system == "Windows" else "gztar"
    return Path(shutil.make_archive(str(base), fmt, root_dir=str(dist_dir), base_dir="SpectraMap"))


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    dist_dir = Path(argv[1]).resolve()
    bundle = dist_dir / "SpectraMap"
    if not bundle.is_dir():
        sys.exit(f"No SpectraMap folder in {dist_dir}")
    system = platform.system()
    for name in ("LICENSE", "CITATION.cff"):
        shutil.copy2(ROOT / name, bundle / name)
    (bundle / "README_FIRST.txt").write_text(readme_text(system), encoding="utf-8")
    write_notices(bundle)
    path = archive(dist_dir, system)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    print(f"Archive: {path}")
    print(f"Size: {path.stat().st_size / 1e6:.1f} MB")
    print(f"SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))