# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Saving figures without Qt."""

import ast
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from spectramap.core.errors import ExportError
from spectramap.export import figure_saver
from spectramap.export.figure_saver import save_figure


def make_figure():
    figure = Figure()
    figure.add_subplot(111).plot([0, 1, 2], [0, 1, 4])

    return figure


@pytest.mark.parametrize("name", ["plot.png", "plot.pdf", "plot.svg"])
def test_a_figure_is_written_in_the_format_of_the_extension(tmp_path, name):
    path = save_figure(make_figure(), tmp_path / name, dpi=72)

    assert path == tmp_path / name and path.stat().st_size > 0


def test_the_path_may_be_given_as_text(tmp_path):
    assert save_figure(make_figure(), str(tmp_path / "text.png")) == tmp_path / "text.png"


def test_a_missing_folder_is_reported_as_an_export_error(tmp_path):
    with pytest.raises(ExportError, match="Could not save image to"):
        save_figure(make_figure(), tmp_path / "missing" / "plot.png")


def test_an_unknown_format_is_reported_as_an_export_error(tmp_path):
    with pytest.raises(ExportError):
        save_figure(make_figure(), tmp_path / "plot.notaformat")


def test_the_module_does_not_import_qt():
    tree = ast.parse(Path(figure_saver.__file__).read_text(encoding="utf-8"))
    imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]

    assert not any(name.startswith("PySide6") for name in imported)
