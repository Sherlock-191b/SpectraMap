# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heatmap preview where clicking adds pixels to the overlay list.

The adapter supplies the map. It needs these methods:
    draw_map(axes)                    draw the heatmap on the given axes
    pixel_at(x, y)                    (row, column) under a click, or None
    position_of(row, column)          (x, y) of the pixel centre on the axes
    physical_position(row, column)    (x, y) stage position of the pixel
    pixels_on_line(x0, y0, x1, y1)    [(row, column, x, y), ...] along a
                                      line (only needed in line mode)
"""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .plot_tools import PlotToolbar, build_plot_panel

MAX_NUMBERED_MARKERS = 30


class PixelPickerDialog(QDialog):
    """Click the map to add pixels, or to draw a line. Stays open."""

    def __init__(
        self,
        adapter,
        selection,
        on_pick,
        parent=None,
        line_mode: bool = False,
        on_line=None,
    ):
        super().__init__(parent)

        self.adapter = adapter
        self.selection = selection
        self.on_pick = on_pick
        self.on_line = on_line
        self.line_mode = bool(line_mode)

        self._line_start = None
        self._line_end = None

        self.setWindowTitle(
            "Draw Line: click the start, then the end"
            if self.line_mode
            else "Add Pixels: click the map"
        )
        self.resize(760, 640)

        self.figure = Figure(figsize=(6, 5))
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)

        self.plot_toolbar = PlotToolbar(
            self.canvas,
            lambda: self.axes,
            self._draw,
            lambda: None,
        )

        self.plot_toolbar.set_pick_available(True)
        self.plot_toolbar.point_picked.connect(self._on_point_picked)

        self.status_label = QLabel(
            "Click where the line starts."
            if self.line_mode
            else "Click a pixel to add it. Use Zoom for precise picking."
        )
        self.status_label.setWordWrap(True)

        done_button = QPushButton("Done")
        done_button.clicked.connect(self.close)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(done_button)

        layout = QVBoxLayout(self)
        layout.addWidget(
            build_plot_panel(self.canvas, self.plot_toolbar, self),
            1,
        )
        layout.addWidget(self.status_label)
        layout.addLayout(button_row)

        self._draw()
        self.plot_toolbar.set_mode("pick")

    def _draw(self, *_):
        self.axes.clear()
        self.adapter.draw_map(self.axes)

        entries = self.selection.entries
        numbered = len(entries) <= MAX_NUMBERED_MARKERS

        for number, entry in enumerate(entries, start=1):
            x_value, y_value = self.adapter.position_of(
                entry.row,
                entry.column,
            )

            self.axes.plot(
                [x_value],
                [y_value],
                linestyle="None",
                marker="o",
                markersize=9 if numbered else 5,
                markerfacecolor="none",
                markeredgecolor=entry.color,
                markeredgewidth=2 if numbered else 1.2,
                scalex=False,
                scaley=False,
            )

            if numbered:
                self.axes.annotate(
                    str(number),
                    xy=(x_value, y_value),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=8,
                    color=entry.color,
                )

        self._draw_line_guide()

        self.plot_toolbar.reapply_view()
        self.canvas.draw_idle()

    def _draw_line_guide(self):
        if not self.line_mode or self._line_start is None:
            return

        x_start, y_start = self._line_start

        self.axes.plot(
            [x_start],
            [y_start],
            linestyle="None",
            marker="+",
            markersize=12,
            markeredgecolor="white",
            markeredgewidth=2,
            scalex=False,
            scaley=False,
        )

        if self._line_end is None:
            return

        x_end, y_end = self._line_end

        for color, width, style in (
            ("black", 3.0, "-"),
            ("white", 1.5, "--"),
        ):
            self.axes.plot(
                [x_start, x_end],
                [y_start, y_end],
                color=color,
                linewidth=width,
                linestyle=style,
                scalex=False,
                scaley=False,
            )

    def _on_point_picked(self, x_value: float, y_value: float):
        if self.adapter.pixel_at(x_value, y_value) is None:
            self.status_label.setText("Click inside the map.")
            return

        if self.line_mode:
            self._on_line_point(x_value, y_value)
            return

        row, column = self.adapter.pixel_at(x_value, y_value)

        if self.on_pick(row, column):
            self.status_label.setText(
                f"Added pixel (row {row}, column {column})."
            )
        else:
            self.status_label.setText(
                f"Pixel (row {row}, column {column}) is already in the list."
            )

        self._draw()

    def _on_line_point(self, x_value: float, y_value: float):
        if self._line_start is None or self._line_end is not None:
            self._line_start = (x_value, y_value)
            self._line_end = None

            self.status_label.setText("Now click where the line ends.")

            self._draw()
            return

        self._line_end = (x_value, y_value)

        pixels = self.adapter.pixels_on_line(
            self._line_start[0],
            self._line_start[1],
            x_value,
            y_value,
        )

        if not pixels or self.on_line is None:
            self.status_label.setText("The line does not cross the map.")
        else:
            count = self.on_line(pixels)

            self.status_label.setText(
                f"{count} pixels selected along the line. "
                "Click again to draw a new line."
            )

        self._draw()