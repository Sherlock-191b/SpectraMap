# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QProgressDialog,
)

def show_cell_value_warning(parent=None) -> bool:
    """Ask whether the user wants numerical values drawn in map cells."""
    result = QMessageBox.warning(
        parent,
        "Show values in map cells?",
        "This will place a numerical value inside every valid grid cell. "
        "For a dense grid, labels may overlap. You can zoom in and turn "
        "this option off at any time.",
        QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
        QMessageBox.StandardButton.Cancel,
    )
    return result == QMessageBox.StandardButton.Ok


def show_detection_override_dialog(parent, candidates):
    """Return a user-confirmed file assignment or None if cancelled."""
    message = "Automatic detection produced an ambiguous assignment.\n\n"
    message += "Please review the detected files in the import panel."
    result = QMessageBox.question(
        parent,
        "Review file assignment",
        message,
        QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Ok,
    )
    return candidates if result == QMessageBox.StandardButton.Ok else None


def show_save_image_dialog(parent=None):
    """Open an image save dialog and return a Path or None."""
    path, _ = QFileDialog.getSaveFileName(
        parent,
        "Save heat map image",
        "",
        "Images (*.png *.tif *.tiff *.pdf *.svg *.eps);;All files (*)",
    )
    return Path(path) if path else None


def show_save_csv_dialog(parent=None):
    """Open a CSV save dialog and return a Path or None."""
    path, _ = QFileDialog.getSaveFileName(
        parent,
        "Export complete data CSV",
        "",
        "CSV files (*.csv);;All files (*)",
    )
    return Path(path) if path else None


def show_error_dialog(parent, title: str, message: str):
    """Display a readable critical error dialog."""
    QMessageBox.critical(parent, title, message)

def show_busy_dialog(
    parent,
    message: str,
) -> QProgressDialog:
    """Create an indeterminate modal dialog for a blocking operation."""
    dialog = QProgressDialog(
        str(message),
        "",
        0,
        0,
        parent,
    )

    dialog.setWindowTitle(
        "Please wait"
    )

    dialog.setWindowModality(
        Qt.WindowModality.WindowModal
    )

    dialog.setCancelButton(
        None
    )

    dialog.setMinimumDuration(
        0
    )

    dialog.setAutoClose(
        False
    )

    dialog.setAutoReset(
        False
    )

    dialog.setMinimumWidth(
        360
    )

    return dialog