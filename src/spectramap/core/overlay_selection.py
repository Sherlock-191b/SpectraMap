# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Pixel selection model for overlay plots.

Pure NumPy and standard library, so it can be tested without a GUI.
Selection works in the DISPLAYED grid. The caller converts each displayed
cell to the original data (row, column) with Orientation.display_to_data().
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import (
    OVERLAY_DEFAULT_COLORS,
    OVERLAY_LEGEND_AUTO_OFF_COUNT,
    OVERLAY_MODE_LINE,
    OVERLAY_MODE_PIXELS,
    OVERLAY_WARNING_COUNT,
)


def pixels_along_line(
    start: tuple[float, float],
    end: tuple[float, float],
    grid_rows: int,
    grid_columns: int,
) -> list[tuple[int, int]]:
    """Return the cells nearest a straight line, one per step along it.

    start and end are (row, column) positions in continuous cell units,
    where the centre of cell (r, c) is at (r, c). Cells outside the grid
    are dropped. The result is ordered from start to end without repeats.
    """
    row_start, column_start = float(start[0]), float(start[1])
    row_end, column_end = float(end[0]), float(end[1])

    steps = int(max(abs(row_end - row_start), abs(column_end - column_start)))

    rows = np.linspace(row_start, row_end, steps + 1)
    columns = np.linspace(column_start, column_end, steps + 1)

    # Round half up, so a point exactly between two cells is deterministic.
    row_cells = np.floor(rows + 0.5).astype(int)
    column_cells = np.floor(columns + 0.5).astype(int)

    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for row, column in zip(row_cells.tolist(), column_cells.tolist()):
        if not (0 <= row < grid_rows and 0 <= column < grid_columns):
            continue

        if (row, column) in seen:  # pragma: no cover
            continue

        seen.add((row, column))
        cells.append((row, column))

    return cells


def default_colors(count: int) -> list[str]:
    """Return count distinct colours: a fixed palette, then a gradient."""
    count = int(count)

    if count <= len(OVERLAY_DEFAULT_COLORS):
        return list(OVERLAY_DEFAULT_COLORS[:count])

    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    colormap = colormaps["viridis"]

    return [
        to_hex(colormap(value)) for value in np.linspace(0.0, 0.95, count)
    ]


@dataclass
class OverlayEntry:
    """One selected pixel in the overlay list."""

    row: int
    column: int

    x_position: float
    y_position: float

    color: str = ""
    label: str = ""
    visible: bool = True

    custom_color: bool = False
    custom_label: bool = False

    @property
    def default_label(self) -> str:
        """Return the default legend name for this pixel."""
        return f"Row {self.row}, Col {self.column}"


@dataclass
class OverlaySelection:
    """The pixels chosen for an overlay plot (one mode at a time)."""

    mode: str = OVERLAY_MODE_PIXELS
    entries: list[OverlayEntry] = field(default_factory=list)

    @property
    def count(self) -> int:
        """Return how many pixels are selected."""
        return len(self.entries)

    def set_mode(self, mode: str) -> None:
        """Switch between single pixels and a line. This clears the list."""
        if mode not in (OVERLAY_MODE_PIXELS, OVERLAY_MODE_LINE):
            raise ValueError(f"Unknown overlay mode: {mode}")

        if mode != self.mode:
            self.entries = []
            self.mode = mode

    def index_of(self, row: int, column: int) -> int | None:
        """Return the list position of a pixel, or None."""
        for index, entry in enumerate(self.entries):
            if entry.row == row and entry.column == column:
                return index

        return None

    def toggle_pixel(
        self,
        row: int,
        column: int,
        x_position: float,
        y_position: float,
    ) -> bool:
        """Add the pixel, or remove it if already selected.

        Returns True when the pixel was added.
        """
        index = self.index_of(row, column)

        if index is not None:
            del self.entries[index]
            self._refresh_defaults()
            return False

        self.entries.append(
            OverlayEntry(
                row=int(row),
                column=int(column),
                x_position=float(x_position),
                y_position=float(y_position),
            )
        )

        self._refresh_defaults()
        return True

    def set_pixels(self, pixels) -> None:
        """Replace the list with (row, column, x, y) tuples.

        Pixels that were already listed keep their colour, name and switch.
        """
        previous = {(e.row, e.column): e for e in self.entries}

        entries: list[OverlayEntry] = []

        for row, column, x_position, y_position in pixels:
            key = (int(row), int(column))

            if key in previous:
                entries.append(previous[key])
                continue

            entries.append(
                OverlayEntry(
                    row=key[0],
                    column=key[1],
                    x_position=float(x_position),
                    y_position=float(y_position),
                )
            )

        self.entries = entries
        self._refresh_defaults()

    def clear(self) -> None:
        """Remove every selected pixel."""
        self.entries = []

    def remove_indices(self, indices) -> None:
        """Remove the entries at the given list positions."""
        for index in sorted(set(indices), reverse=True):
            if 0 <= index < len(self.entries):
                del self.entries[index]

        self._refresh_defaults()

    def set_color(self, index: int, color: str) -> None:
        """Set a custom colour for one entry."""
        self.entries[index].color = color
        self.entries[index].custom_color = True

    def set_label(self, index: int, label: str) -> None:
        """Set a custom legend name. An empty name restores the default."""
        entry = self.entries[index]
        text = str(label).strip()

        if text:
            entry.label = text
            entry.custom_label = True
        else:
            entry.label = entry.default_label
            entry.custom_label = False

    def visible_entries(self) -> list[OverlayEntry]:
        """Return the entries whose switch is on."""
        return [entry for entry in self.entries if entry.visible]

    def pixel_list(self) -> list[tuple[int, int]]:
        """Return (row, column) for every selected pixel."""
        return [(entry.row, entry.column) for entry in self.entries]

    @property
    def needs_large_selection_warning(self) -> bool:
        """Return whether the selection is large enough to warn about."""
        return self.count > OVERLAY_WARNING_COUNT

    @property
    def legend_visible_by_default(self) -> bool:
        """Return False when the selection is too large for a legend."""
        return self.count <= OVERLAY_LEGEND_AUTO_OFF_COUNT

    def _refresh_defaults(self) -> None:
        """Give every non-customised entry its default colour and name."""
        colors = default_colors(self.count)

        for index, entry in enumerate(self.entries):
            if not entry.custom_color:
                entry.color = colors[index]

            if not entry.custom_label:
                entry.label = entry.default_label