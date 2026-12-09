from pathlib import Path

from PySide6.QtWidgets import QFileDialog

from ..core.constants import DEFAULT_DPI
from ..core.errors import ExportError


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

    try:
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    except (OSError, ValueError) as exc:
        raise ExportError(
            f"Could not save image to {output_path}"
        ) from exc

    return output_path