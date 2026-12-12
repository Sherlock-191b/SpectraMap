# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Save a Matplotlib figure to a file without any GUI."""

from __future__ import annotations

from pathlib import Path

from ..core.constants import DEFAULT_DPI
from ..core.errors import ExportError


def save_figure(figure, output_path, dpi: int = DEFAULT_DPI) -> Path:
    """Write the figure to output_path; the file extension sets the format.

    The folder must already exist. Raises ExportError when the file cannot
    be written or the format is not supported.
    """
    path = Path(output_path)

    try:
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
    except (OSError, ValueError) as exc:
        raise ExportError(
            f"Could not save image to {path}"
        ) from exc

    return path
