
from pathlib import Path

from ..core.constants import DEFAULT_DPI, DPI_OPTIONS
from ..core.errors import ExportError


def _selected_save_path(parent_widget):
    """Open a Qt save dialog and return the selected path, or None."""
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getSaveFileName(
        parent_widget,
        "Save heat map image",
        "",
        "Images (*.png *.tif *.tiff *.pdf *.svg *.eps);;All files (*)",
    )
    return Path(path) if path else None


def export_figure(figure, parent_widget=None, dpi: int = DEFAULT_DPI):
    """Save the visible figure using a standard save dialog and selected DPI."""
    if dpi not in DPI_OPTIONS:
        raise ValueError(f"DPI must be one of {DPI_OPTIONS}")
    output_path = _selected_save_path(parent_widget)
    if output_path is None:
        return None
    try:
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    except (OSError, ValueError) as exc:
        raise ExportError(f"Could not save image to {output_path}") from exc
    return output_path