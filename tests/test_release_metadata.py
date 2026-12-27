# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Consistency checks between the package, its metadata and the citation file."""

import ast
import re
import sys
from pathlib import Path

import pytest

import spectramap

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "spectramap"

# Import names that differ from the name of the distribution that provides them.
DISTRIBUTION_OF_IMPORT = {"pyside6": "pyside6-essentials"}


def _normalise(name):
    return name.lower().replace("_", "-")


def _read_project(tomllib):
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)["project"]


def _declared_dependencies(project):
    names = set()

    for requirement in project["dependencies"]:
        names.add(_normalise(re.split(r"[<>=!~;\[\s]", requirement.strip(), maxsplit=1)[0]))

    return names


def _imported_third_party_modules():
    found = set()

    for path in SOURCE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])

    return {
        name
        for name in found
        if name not in sys.stdlib_module_names and name != "spectramap"
    }


def test_version_is_semantic():
    assert re.fullmatch(r"\d+\.\d+\.\d+", spectramap.__version__)


def test_citation_file_version_matches_package():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r'^version:\s*"?([^"\s]+)"?\s*$', text, re.MULTILINE)

    assert match is not None
    assert match.group(1) == spectramap.__version__


def test_pyproject_core_metadata():
    project = _read_project(pytest.importorskip("tomllib"))

    assert project["name"] == "spectramap"
    assert project["license"] == "GPL-3.0-or-later"
    assert "version" in project["dynamic"]


def test_every_imported_third_party_package_is_declared():
    project = _read_project(pytest.importorskip("tomllib"))
    declared = _declared_dependencies(project)
    imported = {
        DISTRIBUTION_OF_IMPORT.get(_normalise(name), _normalise(name))
        for name in _imported_third_party_modules()
    }

    assert imported <= declared, sorted(imported - declared)


def test_launch_command_points_to_a_callable():
    import importlib

    project = _read_project(pytest.importorskip("tomllib"))
    module_name, function_name = project["gui-scripts"]["spectramap"].split(":")
    module = importlib.import_module(module_name)

    assert callable(getattr(module, function_name))


def test_command_line_entry_point_points_to_a_callable():
    import importlib

    project = _read_project(pytest.importorskip("tomllib"))
    module_name, function_name = project["scripts"]["spectramap-cli"].split(":")

    assert callable(getattr(importlib.import_module(module_name), function_name))
