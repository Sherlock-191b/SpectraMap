# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Map geometry and display orientation for 2D spectral maps.

Pure NumPy, no GUI imports, so it can be unit-tested on its own.

Conventions
-----------
* Data arrays have shape (size_y, size_x). Row 0 is the TOP row, column 0
  the LEFT column.
* The header's scan origin is the outer top-left corner of pixel (0, 0).
  X increases to the right, Y decreases downward.
* Pixel positions are pixel CENTRES.
* Orientation is a display-only transform. Fitted data and (row, column)
  indices always stay in the original data frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MapGeometry:
    size_x: int
    size_y: int
    pitch_x: float
    pitch_y: float
    origin_x: float
    origin_y: float
    unit: str = ""

    @classmethod
    def from_metadata(cls, metadata) -> "MapGeometry":
        size_x = int(metadata.size_x)
        size_y = int(metadata.size_y)

        return cls(
            size_x=size_x,
            size_y=size_y,
            pitch_x=float(metadata.scan_width) / size_x,
            pitch_y=float(metadata.scan_height) / size_y,
            origin_x=float(metadata.scan_origin_x),
            origin_y=float(metadata.scan_origin_y),
            unit=str(getattr(metadata, "scan_unit", "") or ""),
        )

    def pixel_center(self, row: int, column: int) -> tuple[float, float]:
        """Physical (x, y) of the centre of data pixel (row, column)."""
        return (
            self.origin_x + (column + 0.5) * self.pitch_x,
            self.origin_y - (row + 0.5) * self.pitch_y,
        )

    def center_grids(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical X and Y centre grids, each of shape (size_y, size_x)."""
        columns = np.arange(self.size_x)
        rows = np.arange(self.size_y)
        x_values = self.origin_x + (columns + 0.5) * self.pitch_x
        y_values = self.origin_y - (rows + 0.5) * self.pitch_y
        return (
            np.tile(x_values, (self.size_y, 1)),
            np.tile(y_values.reshape(-1, 1), (1, self.size_x)),
        )


@dataclass(frozen=True)
class DisplayAxes:
    """Description of what the two display axes show."""

    horizontal_name: str      # "X" or "Y"
    vertical_name: str        # "Y" or "X"
    horizontal_start: float   # left edge value
    horizontal_end: float     # right edge value
    vertical_start: float     # top edge value
    vertical_end: float       # bottom edge value
    horizontal_pitch: float
    vertical_pitch: float

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Matplotlib extent for imshow(origin='upper')."""
        return (
            self.horizontal_start,
            self.horizontal_end,
            self.vertical_end,
            self.vertical_start,
        )


@dataclass(frozen=True)
class Orientation:
    """Display orientation: optional mirror, then `turns` clockwise quarter turns.

    display = rot90_clockwise(mirror_lr(data) if mirrored else data, turns)
    All user operations act on what the user SEES.
    """

    turns: int = 0
    mirrored: bool = False

    def _normalised(self) -> "Orientation":
        return Orientation(self.turns % 4, bool(self.mirrored))

    def rotated_clockwise(self) -> "Orientation":
        return Orientation(self.turns + 1, self.mirrored)._normalised()

    def flipped_horizontally(self) -> "Orientation":
        # fliplr(rot_cw^t(A)) == rot_cw^-t(fliplr(A))
        return Orientation(-self.turns, not self.mirrored)._normalised()

    def flipped_vertically(self) -> "Orientation":
        # flipud(X) == fliplr(rot180(X))
        return Orientation(self.turns + 2, self.mirrored).flipped_horizontally()

    @property
    def is_identity(self) -> bool:
        return self._normalised() == Orientation(0, False)

    def apply(self, array: np.ndarray) -> np.ndarray:
        """Return the displayed version of a (rows, columns[, ...]) array."""
        result = np.asarray(array)

        if self.mirrored:
            result = np.fliplr(result)

        return np.rot90(result, k=-(self.turns % 4), axes=(0, 1))

    def swaps_axes(self) -> bool:
        return self.turns % 2 == 1

    def display_shape(self, size_y: int, size_x: int) -> tuple[int, int]:
        return (size_x, size_y) if self.swaps_axes() else (size_y, size_x)

    def display_to_data(
        self, size_y: int, size_x: int, display_row: int, display_column: int
    ) -> tuple[int, int]:
        """Map a clicked display cell back to the original (row, column)."""
        rows = np.tile(np.arange(size_y).reshape(-1, 1), (1, size_x))
        columns = np.tile(np.arange(size_x), (size_y, 1))
        return (
            int(self.apply(rows)[display_row, display_column]),
            int(self.apply(columns)[display_row, display_column]),
        )

    def data_to_display(
        self, size_y: int, size_x: int, row: int, column: int
    ) -> tuple[int, int]:
        """Map an original (row, column) to its display cell."""
        rows = np.tile(np.arange(size_y).reshape(-1, 1), (1, size_x))
        columns = np.tile(np.arange(size_x), (size_y, 1))
        display_rows = self.apply(rows)
        display_columns = self.apply(columns)
        hit = np.argwhere((display_rows == row) & (display_columns == column))
        return int(hit[0][0]), int(hit[0][1])

    def display_axes(self, geometry: MapGeometry) -> DisplayAxes:
        """Physical axis names, edges and pitches for the displayed map."""
        x_grid, y_grid = geometry.center_grids()
        x_display = self.apply(x_grid)
        y_display = self.apply(y_grid)

        if self.swaps_axes():
            horizontal, vertical = y_display, x_display
            h_name, v_name = "Y", "X"
            h_pitch, v_pitch = geometry.pitch_y, geometry.pitch_x
        else:
            horizontal, vertical = x_display, y_display
            h_name, v_name = "X", "Y"
            h_pitch, v_pitch = geometry.pitch_x, geometry.pitch_y

        h_first, h_last = horizontal[0, 0], horizontal[0, -1]
        v_first, v_last = vertical[0, 0], vertical[-1, 0]

        h_sign = 1.0 if h_last >= h_first else -1.0
        v_sign = 1.0 if v_last >= v_first else -1.0

        return DisplayAxes(
            horizontal_name=h_name,
            vertical_name=v_name,
            horizontal_start=float(h_first - h_sign * h_pitch / 2),
            horizontal_end=float(h_last + h_sign * h_pitch / 2),
            vertical_start=float(v_first - v_sign * v_pitch / 2),
            vertical_end=float(v_last + v_sign * v_pitch / 2),
            horizontal_pitch=float(h_pitch),
            vertical_pitch=float(v_pitch),
        )
