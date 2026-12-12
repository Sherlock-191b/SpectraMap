# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Adapter that lets the overlay picker use the heat-map canvas."""

from __future__ import annotations

import numpy as np

from ..core.overlay_selection import pixels_along_line
from ..visualization.heatmap_renderer import render_heatmap


class HeatmapOverlayAdapter:
    """Map picker services backed by a HeatmapCanvas."""

    def __init__(self, canvas):
        self.canvas = canvas

    def _layout(self):
        geometry = self.canvas.geometry
        orientation = self.canvas.orientation
        display = orientation.display_axes(geometry)
        rows, columns = orientation.display_shape(
            geometry.size_y,
            geometry.size_x,
        )

        return geometry, orientation, display, rows, columns

    def _fractions(self, x_value: float, y_value: float):
        _geometry, _orientation, display, _rows, _columns = self._layout()

        fraction_x = (x_value - display.horizontal_start) / (
            display.horizontal_end - display.horizontal_start
        )

        fraction_y = (y_value - display.vertical_start) / (
            display.vertical_end - display.vertical_start
        )

        return fraction_x, fraction_y

    def draw_map(self, axes):
        settings = self.canvas.plot_settings
        settings.orientation = self.canvas.orientation
        settings.geometry = self.canvas.geometry

        render_heatmap(
            axes,
            self.canvas.application_dataset,
            settings,
        )

    def pixel_at(self, x_value, y_value):
        geometry, orientation, _display, rows, columns = self._layout()

        fraction_x, fraction_y = self._fractions(x_value, y_value)

        if not (0.0 <= fraction_x <= 1.0 and 0.0 <= fraction_y <= 1.0):
            return None

        display_column = min(int(np.floor(fraction_x * columns)), columns - 1)
        display_row = min(int(np.floor(fraction_y * rows)), rows - 1)

        return orientation.display_to_data(
            geometry.size_y,
            geometry.size_x,
            display_row,
            display_column,
        )

    def position_of(self, row, column):
        geometry, orientation, display, rows, columns = self._layout()

        display_row, display_column = orientation.data_to_display(
            geometry.size_y,
            geometry.size_x,
            int(row),
            int(column),
        )

        x_value = display.horizontal_start + (
            (display_column + 0.5) / columns
        ) * (display.horizontal_end - display.horizontal_start)

        y_value = display.vertical_start + (
            (display_row + 0.5) / rows
        ) * (display.vertical_end - display.vertical_start)

        return float(x_value), float(y_value)

    def physical_position(self, row, column):
        x_value, y_value = self.canvas.geometry.pixel_center(
            int(row),
            int(column),
        )

        return float(x_value), float(y_value)

    def pixels_on_line(self, x0, y0, x1, y1):
        geometry, orientation, _display, rows, columns = self._layout()

        fraction_x0, fraction_y0 = self._fractions(x0, y0)
        fraction_x1, fraction_y1 = self._fractions(x1, y1)

        start = (fraction_y0 * rows - 0.5, fraction_x0 * columns - 0.5)
        end = (fraction_y1 * rows - 0.5, fraction_x1 * columns - 0.5)

        cells = pixels_along_line(start, end, rows, columns)

        data_rows = np.tile(
            np.arange(geometry.size_y).reshape(-1, 1),
            (1, geometry.size_x),
        )
        data_columns = np.tile(
            np.arange(geometry.size_x),
            (geometry.size_y, 1),
        )

        shown_rows = orientation.apply(data_rows)
        shown_columns = orientation.apply(data_columns)

        pixels = []

        for display_row, display_column in cells:
            row = int(shown_rows[display_row, display_column])
            column = int(shown_columns[display_row, display_column])

            x_value, y_value = geometry.pixel_center(row, column)

            pixels.append((row, column, float(x_value), float(y_value)))

        return pixels