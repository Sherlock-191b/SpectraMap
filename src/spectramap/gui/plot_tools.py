# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reusable vertical plot toolbar (zoom, back, fit, inspect, pick)."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MARKER_GID = "spectramap_screen_marker"


@contextmanager
def markers_hidden(figure):
    """Hide tagged screen markers while a figure is saved."""
    states = [
        (artist, artist.get_visible())
        for artist in figure.findobj()
        if artist.get_gid() == MARKER_GID
    ]

    for artist, _visible in states:
        artist.set_visible(False)

    try:
        yield

    finally:
        for artist, visible in states:
            artist.set_visible(visible)


_MODES = ("normal", "zoom", "inspect", "pick")

def _style(
    button,
    background,
    border,
    checked=None,
    checked_text="rgba(255, 255, 255, 225)",
):
    css = (
        f"QPushButton {{ background-color: {background}; "
        "color: rgba(255, 255, 255, 225); "
        f"border: 1px solid {border}; border-radius: 4px; "
        "font-weight: bold; }"
    )

    if checked is not None:
        css += (
            f"QPushButton:checked {{ background-color: {checked}; "
            f"color: {checked_text}; }}"
        )

    button.setStyleSheet(css)

class InspectReadout(QGroupBox):
    """Copyable clicked and nearest-sample coordinates (outside the figure)."""

    def __init__(self, parent=None):
        super().__init__("Coordinate inspection", parent)

        layout = QHBoxLayout(self)

        layout.setContentsMargins(6, 4, 6, 4)

        self.clicked_x = QLineEdit()
        self.clicked_y = QLineEdit()
        self.nearest_x = QLineEdit()
        self.nearest_y = QLineEdit()

        placeholders = (
            (self.clicked_x, "Clicked X"),
            (self.clicked_y, "Clicked Y"),
            (self.nearest_x, "Nearest X"),
            (self.nearest_y, "Nearest Y"),
        )

        for edit, text in placeholders:
            edit.setReadOnly(True)
            edit.setMinimumWidth(95)
            edit.setPlaceholderText(text)

        self.copy_button = QPushButton("Copy nearest sample")

        self.copy_button.clicked.connect(self._copy)

        layout.addWidget(QLabel("Clicked:"))
        layout.addWidget(self.clicked_x)
        layout.addWidget(self.clicked_y)
        layout.addSpacing(10)
        layout.addWidget(QLabel("Nearest sample:"))
        layout.addWidget(self.nearest_x)
        layout.addWidget(self.nearest_y)
        layout.addStretch(1)
        layout.addWidget(self.copy_button)

        self.setVisible(False)

    def show_values(self, cx, cy, nx=None, ny=None):
        self.clicked_x.setText(f"{cx:.8g}")
        self.clicked_y.setText(f"{cy:.8g}")
        self.nearest_x.setText("" if nx is None else f"{nx:.8g}")
        self.nearest_y.setText("" if ny is None else f"{ny:.8g}")

    def clear(self):
        for edit in (
            self.clicked_x,
            self.clicked_y,
            self.nearest_x,
            self.nearest_y,
        ):
            edit.clear()

    def _copy(self):
        text = f"{self.nearest_x.text()}\t{self.nearest_y.text()}"

        QApplication.clipboard().setText(text)


class PlotToolbar(QWidget):
    """Vertical toolbar acting on one matplotlib canvas.

    canvas: the FigureCanvasQTAgg widget.
    axes_getter: returns the current axes.
    redraw_callback: redraws the whole plot; it must call reapply_view()
        just before drawing.
    data_getter: returns (x, y) arrays used for nearest-sample readings.
    """

    mode_changed = Signal(str)
    point_picked = Signal(float, float)

    def __init__(
        self,
        canvas,
        axes_getter,
        redraw_callback=None,
        data_getter=None,
        parent=None,
    ):
        super().__init__(parent)

        self.canvas = canvas

        original_print_figure = canvas.print_figure

        def print_figure_without_markers(*args, **kwargs):
            with markers_hidden(canvas.figure):
                return original_print_figure(*args, **kwargs)

        canvas.print_figure = print_figure_without_markers

        self._axes_getter = axes_getter

        self._redraw_callback = redraw_callback

        self._data_getter = data_getter

        self.mode = "normal"

        self._view = None

        self._history = []

        self._selector = None

        self._pick_available = False

        self._marker_point = None

        self._marker_artists = []

        self.readout = InspectReadout()

        self.setFixedWidth(104)

        layout = QVBoxLayout(self)

        layout.setContentsMargins(2, 2, 2, 2)

        layout.setSpacing(6)

        self.zoom_button = QPushButton("Zoom")
        self.back_button = QPushButton("Back")
        self.fit_button = QPushButton("Fit")
        self.inspect_button = QPushButton("Inspect")
        self.pick_button = QPushButton("Pick")

        self.zoom_button.setToolTip(
            "Rectangle zoom: activate, then drag on the plot."
        )
        self.back_button.setToolTip(
            "Zoom out: restore the previous view, one step per click."
        )
        self.fit_button.setToolTip(
            "Fit: reset the plot to the full data range."
        )
        self.inspect_button.setToolTip(
            "Inspect: click the plot to read X/Y and the nearest sample."
        )
        self.pick_button.setToolTip(
            "Pick: click the plot to set a peak center."
        )

        for button in (
            self.zoom_button,
            self.inspect_button,
            self.pick_button,
        ):
            button.setCheckable(True)

        _style(
            self.zoom_button,
            "#030F4E",
            "#02C6F1",
            "rgba(2, 198, 241, 177)",
            "#030F4E",
        )
        _style(self.back_button, "#030F4E", "#F1C602")
        _style(self.fit_button, "#030F4E", "rgba(255, 255, 255, 177)")
        _style(self.inspect_button, "#030F4E", "#018E48", "#018E48")
        _style(self.pick_button, "#030F4E", "#8E48F5", "#8E48F5")

        self.zoom_button.clicked.connect(
            lambda: self.set_mode(
                "zoom" if self.zoom_button.isChecked() else "normal"
            )
        )

        self.inspect_button.clicked.connect(
            lambda: self.set_mode(
                "inspect" if self.inspect_button.isChecked() else "normal"
            )
        )

        self.pick_button.clicked.connect(
            lambda: self.set_mode(
                "pick" if self.pick_button.isChecked() else "normal"
            )
        )

        self.back_button.clicked.connect(self.zoom_back)

        self.fit_button.clicked.connect(self.fit_view)

        layout.addWidget(self.zoom_button)
        layout.addWidget(self.back_button)
        layout.addWidget(self.fit_button)
        layout.addWidget(self.inspect_button)
        layout.addWidget(self.pick_button)
        layout.addStretch(1)

        self.pick_button.setVisible(False)

        self.canvas.mpl_connect(
            "button_press_event",
            self._on_click,
        )

    # -- configuration ---------------------------------------------------

    def set_pick_available(self, available: bool):
        self._pick_available = bool(available)

        self.pick_button.setVisible(self._pick_available)

        if not self._pick_available and self.mode == "pick":
            self.set_mode("normal")

    def set_mode(self, mode: str):
        """Activate one exclusive interaction mode."""
        if mode not in _MODES:
            return

        if mode == "pick" and not self._pick_available:
            mode = "normal"

        self.mode = mode

        self.zoom_button.setChecked(mode == "zoom")
        self.inspect_button.setChecked(mode == "inspect")
        self.pick_button.setChecked(mode == "pick")

        self._stop_selector()

        if mode != "inspect" and self._marker_point is not None:
            self._marker_point = None

            self._remove_marker()

            self.readout.clear()

            self.canvas.draw_idle()

        if mode == "zoom":
            self._start_selector()

        if mode == "normal":
            self.canvas.unsetCursor()
        else:
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)

        self.canvas.roi_enabled = mode == "normal"

        self.readout.setVisible(mode == "inspect")

        self.mode_changed.emit(mode)

    # -- view handling ---------------------------------------------------

    def clear_view(self):
        """Forget the zoom and marker (call when a new dataset is loaded)."""
        self._view = None

        self._history.clear()

        self._marker_point = None

        self._remove_marker()

    def reapply_view(self):
        """Apply the stored zoom and marker; call just before drawing."""
        if self._view is not None:
            axes = self._axes_getter()

            axes.set_xlim(self._view[0], self._view[1])

            axes.set_ylim(self._view[2], self._view[3])

        self._draw_marker()

    def _remove_marker(self):
        for artist in self._marker_artists:
            try:
                artist.remove()

            except (ValueError, NotImplementedError, AttributeError):
                pass

        self._marker_artists = []

    def _draw_marker(self):
        """(Re)create the inspect marker on the current axes."""
        self._remove_marker()

        if self._marker_point is None:
            return

        axes = self._axes_getter()

        click_x, click_y, near_x, near_y = self._marker_point

        (clicked,) = axes.plot(
            [click_x],
            [click_y],
            marker="+",
            markersize=14,
            markeredgewidth=2,
            color="#d62728",
            linestyle="None",
            scalex=False,
            scaley=False,
            zorder=10,
        )

        artists = [clicked]

        if near_x is not None:
            (nearest,) = axes.plot(
                [near_x],
                [near_y],
                marker="o",
                markersize=8,
                markerfacecolor="none",
                markeredgecolor="#d62728",
                markeredgewidth=1.5,
                linestyle="None",
                scalex=False,
                scaley=False,
                zorder=10,
            )

            artists.append(nearest)

        for artist in artists:
            artist.set_gid(MARKER_GID)

        self._marker_artists = artists

    def _redraw(self):
        if self._redraw_callback is not None:
            self._redraw_callback()

            return

        axes = self._axes_getter()

        self._remove_marker()

        axes.relim()

        axes.autoscale_view()

        self._draw_marker()

        self.canvas.draw_idle()

    def fit_view(self):
        self._view = None

        self._history.clear()

        self._redraw()

    def zoom_back(self):
        if not self._history:
            if self._view is not None:
                self.fit_view()

            return

        self._view = self._history.pop()

        if self._view is None:
            self._redraw()

            return

        self.reapply_view()

        self.canvas.draw_idle()

    def _start_selector(self):
        self._selector = RectangleSelector(
            self._axes_getter(),
            self._on_zoom_selected,
            useblit=True,
            button=[1],
            minspanx=5,
            minspany=5,
            spancoords="pixels",
            interactive=False,
        )

    def _stop_selector(self):
        if self._selector is not None:
            self._selector.set_active(False)

            self._selector.disconnect_events()

            self._selector = None

    def _on_zoom_selected(self, press, release):
        if None in (
            press.xdata,
            release.xdata,
            press.ydata,
            release.ydata,
        ):
            return

        x0, x1 = sorted((float(press.xdata), float(release.xdata)))

        y0, y1 = sorted((float(press.ydata), float(release.ydata)))

        if x0 == x1 or y0 == y1:
            return

        self._history.append(self._view)

        self._view = (x0, x1, y0, y1)

        self.reapply_view()

        self.canvas.draw_idle()

    # -- clicks ----------------------------------------------------------

    def _on_click(self, event):
        if (
            event.button != 1
            or event.inaxes is not self._axes_getter()
            or event.xdata is None
            or event.ydata is None
        ):
            return

        if self.mode == "inspect":
            nearest_x = nearest_y = None

            data = (
                self._data_getter()
                if self._data_getter is not None
                else None
            )

            if data is not None:
                x = np.asarray(data[0], dtype=float).reshape(-1)

                y = np.asarray(data[1], dtype=float).reshape(-1)

                if x.size and x.size == y.size:
                    index = int(np.nanargmin(np.abs(x - event.xdata)))

                    nearest_x = float(x[index])

                    nearest_y = float(y[index])

            self.readout.show_values(
                float(event.xdata),
                float(event.ydata),
                nearest_x,
                nearest_y,
            )

            self._marker_point = (
                float(event.xdata),
                float(event.ydata),
                nearest_x,
                nearest_y,
            )

            self._draw_marker()

            self.canvas.draw_idle()

        elif self.mode == "pick":
            self.point_picked.emit(
                float(event.xdata),
                float(event.ydata),
            )


def build_plot_panel(canvas, toolbar, parent=None) -> QWidget:
    """Canvas with the toolbar on its right and the readout below."""
    panel = QWidget(parent)

    outer = QVBoxLayout(panel)

    outer.setContentsMargins(0, 0, 0, 0)

    row = QHBoxLayout()

    row.addWidget(canvas, 1)

    row.addWidget(toolbar, 0)

    outer.addLayout(row, 1)

    outer.addWidget(toolbar.readout, 0)

    return panel


if __name__ == "__main__":  # pragma: no cover
    import sys

    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    application = QApplication(sys.argv)

    x_data = np.linspace(0, 100, 600)

    y_data = (
        50 / (1 + ((x_data - 30) / 3) ** 2)
        + 30 / (1 + ((x_data - 60) / 5) ** 2)
        + np.random.default_rng(1).normal(0, 0.5, x_data.size)
    )

    figure = Figure()

    axes = figure.add_subplot(111)

    canvas = FigureCanvasQTAgg(figure)

    def redraw():
        axes.clear()

        axes.plot(x_data, y_data, color="black")

        toolbar.reapply_view()

        canvas.draw_idle()

    toolbar = PlotToolbar(
        canvas,
        lambda: axes,
        redraw,
        lambda: (x_data, y_data),
    )

    toolbar.set_pick_available(True)

    toolbar.point_picked.connect(
        lambda px, py: print("picked", round(px, 3), round(py, 3))
    )

    redraw()

    panel = build_plot_panel(canvas, toolbar)

    panel.resize(900, 600)

    panel.show()

    sys.exit(application.exec())