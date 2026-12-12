# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Every source file carries the licence identifier named in pyproject.toml."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDENTIFIER = "SPDX-License-Identifier: GPL-3.0-or-later"


def _python_files():
    files = []

    for folder in ("src", "tests", "tools", "examples"):
        files.extend(
            path
            for path in sorted((ROOT / folder).rglob("*.py"))
            if "__pycache__" not in path.parts
        )

    files.append(ROOT / "main.py")

    return files


def test_every_python_file_names_its_licence():
    missing = [
        path.relative_to(ROOT).as_posix()
        for path in _python_files()
        if IDENTIFIER not in "\n".join(path.read_text(encoding="utf-8-sig").splitlines()[:6])
    ]

    assert missing == []


def test_the_identifier_matches_the_package_metadata():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert IDENTIFIER == "SPDX-License-Identifier: " + metadata["project"]["license"]
