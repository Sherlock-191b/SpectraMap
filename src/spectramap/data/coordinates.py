# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from ..core.map_geometry import MapGeometry
from ..core.two_d_models import HeaderMetadata


def create_relative_coordinates(
    metadata: HeaderMetadata,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel-centre X/Y grids measured from the top-left scan corner.

    X increases to the right and Y increases downward, both starting at zero.
    """
    geometry = MapGeometry.from_metadata(metadata)

    x = (np.arange(geometry.size_x) + 0.5) * geometry.pitch_x
    y = (np.arange(geometry.size_y) + 0.5) * geometry.pitch_y

    return np.meshgrid(x, y, indexing="xy")


def create_absolute_coordinates(
    metadata: HeaderMetadata,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel-centre X/Y grids in the instrument's scan coordinates.

    The header's scan origin is the top-left corner. X increases to the
    right and Y decreases downward, matching MapGeometry.
    """
    return MapGeometry.from_metadata(metadata).center_grids()


def calculate_plot_extent(
    metadata: HeaderMetadata,
) -> tuple[float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax) for relative-coordinate plotting."""
    return (0.0, metadata.scan_width, 0.0, metadata.scan_height)


def calculate_pixel_spacing(metadata: HeaderMetadata) -> tuple[float, float]:
    """Return physical spacing between adjacent pixel centres."""
    geometry = MapGeometry.from_metadata(metadata)

    return (geometry.pitch_x, geometry.pitch_y)