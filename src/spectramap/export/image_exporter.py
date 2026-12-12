# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from pathlib import Path

from PySide6.QtWidgets import QFileDialog

from ..core.constants import DEFAULT_DPI
from ..core.errors import ExportError
from .figure_saver import save_figure


def _selected_save_path(
    parent_widget,
    title="Save heat map image",
    default_name="",
):
    path, _ = QFileDialog.getSaveFileName(
        parent_widget,
        title,
        default_name,
        "Images (*.png *.tif *.tiff *.pdf *.svg *.eps);;All files (*)",
    )

    return Path(path) if path else None


def export_figure(
    figure,
    parent_widget=None,
    dpi: int = DEFAULT_DPI,
    title: str = "Save heat map image",
    default_name: str = "",
):
    output_path = _selected_save_path(
        parent_widget,
        title,
        default_name,
    )

    if output_path is None:
        return None

    return save_figure(figure, output_path, dpi)