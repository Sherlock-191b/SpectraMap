# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

import time

import numpy as np

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


from ..core.two_d_data_models import (
    SpectralPeakCandidate,
)

from .plot_theme import (
    ROI_EDGE_COLOR,
    ROI_EDGE_WIDTH,
    ROI_FILL_ALPHA,
    ROI_FILL_COLOR,
)


class RepresentativeGridCanvas(FigureCanvasQTAgg):
    """Compact spatial grid used to select a representative pixel."""

    pixel_clicked = Signal(int, int)

    def __init__(self, parent=None):
        self.figure = Figure(
            figsize=(3.0, 3.0),
            tight_layout=True,
        )

        self.axes = self.figure.add_subplot(111)

        super().__init__(self.figure)
        self.setParent(parent)

        self.size_x = 0
        self.size_y = 0

        self.selected_row = None
        self.selected_column = None

        self._cells = []

        self.mpl_connect(
            "button_press_event",
            self._on_mouse_press,
        )

        self.clear_grid()

    def set_grid(
        self,
        size_x: int,
        size_y: int,
        mode: str,
        selected_pixel: tuple[int, int] | None = None,
    ):
        """Draw the compact representative grid."""
        size_x = int(size_x)
        size_y = int(size_y)

        if size_x < 1 or size_y < 1:
            self.clear_grid()
            return

        self.size_x = size_x
        self.size_y = size_y

        if selected_pixel is None:
            selected_pixel = (
                size_y // 2,
                size_x // 2,
            )

        self.selected_row = int(selected_pixel[0])
        self.selected_column = int(selected_pixel[1])

        self.axes.clear()
        self._cells.clear()
        self._highlight_patch = None

        face_color = (
            "white"
            if mode == "selected_pixel"
            else "#8ecae6"
        )

        self.axes.imshow(
            np.zeros((self.size_y, self.size_x)),
            cmap=ListedColormap([face_color]),
            extent=(0, self.size_x, 0, self.size_y),
            origin="lower",
            interpolation="nearest",
            aspect="equal",
        )
        self.axes.set_xticks([])
        self.axes.set_yticks([])

        if mode == "selected_pixel":
            self._highlight_selected_cell()

        title = {
            "mean": "Mean: all pixels",
            "median": "Median: all pixels",
            "selected_pixel": "Selected pixel",
        }.get(
            mode,
            "Representative pixels",
        )

        self.axes.set_title(
            title,
            fontsize=9,
            fontweight="bold",
        )

        self.figure.subplots_adjust(
            left=0.04,
            right=0.96,
            bottom=0.04,
            top=0.88,
        )

        self.draw_idle()

    def _highlight_selected_cell(self):
        """Highlight the currently selected grid cell."""
        if self.selected_row is None:
            return

        patch = getattr(self, "_highlight_patch", None)

        if patch is not None:
            try:
                patch.remove()
            except (ValueError, AttributeError):
                pass

        self._highlight_patch = Rectangle(
            (self.selected_column, self.selected_row),
            1.0,
            1.0,
            facecolor="#f1c602",
            edgecolor="#d00000",
            linewidth=1.8,
        )
        self.axes.add_patch(self._highlight_patch)

    def _on_mouse_press(self, event):
        """Convert a grid click into a row/column selection."""
        if event.inaxes is not self.axes:
            return

        if event.xdata is None:
            return

        if event.ydata is None:
            return

        column = int(event.xdata)
        row = int(event.ydata)

        if not (
            0 <= row < self.size_y
            and 0 <= column < self.size_x
        ):
            return

        self.selected_row = row
        self.selected_column = column

        self._highlight_selected_cell()
        self.draw_idle()

        self.pixel_clicked.emit(row, column)

    def clear_grid(self):
        """Clear the compact grid."""
        self.axes.clear()
        self.axes.set_axis_off()

        self.size_x = 0
        self.size_y = 0

        self.selected_row = None
        self.selected_column = None
        self._cells.clear()

        self.draw_idle()


class InitialPreviewPanel(QWidget):
    """Display the representative spectrum, tools, and compact grid."""

    representative_mode_changed = Signal(str)
    pixel_selected = Signal(int, int)

    roi_changed = Signal(float, float)
    roi_cleared = Signal()

    peak_clicked = Signal(float)
    deconvolution_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_metadata = None
        self.current_spectral_axis = None
        self.raw_spectral_axis = None
        self.current_spectra = None
        self._mean_spectrum = None
        self._median_spectrum = None
        self._last_drag_redraw = 0.0

        self.selected_pixel = None
        self.representative_mode = "median"
        self.axis_is_calibrated = False

        # ROI state
        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False

        self._active_drag_handle = None
        self._roi_hovering_handle = False

        # Peak state
        self.detected_peaks = []
        self.manual_peak_selection_active = False

        # Spectrum interaction state
        self.interaction_mode = "normal"
        self._zoom_history = []
        self._current_zoom_view = None

        self._zoom_rectangle = None
        self._zoom_press_data = None

        self._clicked_marker = None
        self._nearest_marker = None
        self._inspection_point = None

        self.figure = Figure(
            figsize=(8.0, 6.0),
            tight_layout=True,
        )

        self.canvas = FigureCanvasQTAgg(self.figure)
        self.spectrum_axes = self.figure.add_subplot(111)

        self.grid_canvas = RepresentativeGridCanvas(self)

        self._create_spectrum_tools()
        self._create_coordinate_readout()

        grid_group = QGroupBox("Representative grid")
        grid_layout = QVBoxLayout(grid_group)
        grid_layout.setContentsMargins(4, 4, 4, 4)
        grid_layout.addWidget(self.grid_canvas)

        spectrum_row = QWidget()
        spectrum_layout = QHBoxLayout(spectrum_row)
        spectrum_layout.setContentsMargins(0, 0, 0, 0)
        spectrum_layout.setSpacing(4)

        spectrum_layout.addWidget(
            self.canvas,
            stretch=1,
        )
        spectrum_layout.addWidget(
            self.tool_panel,
            stretch=0,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        layout.addWidget(
            spectrum_row,
            stretch=7,
        )
        layout.addWidget(
            self.coordinate_group,
            stretch=0,
        )
        layout.addWidget(
            grid_group,
            stretch=2,
        )

        self.grid_canvas.pixel_clicked.connect(
            self._on_pixel_clicked
        )

        self.canvas.mpl_connect(
            "button_press_event",
            self._on_plot_press,
        )
        self.canvas.mpl_connect(
            "motion_notify_event",
            self._on_plot_motion,
        )
        self.canvas.mpl_connect(
            "button_release_event",
            self._on_plot_release,
        )

        self.clear_preview()

    def _create_spectrum_tools(self):
        """Create the vertical spectrum interaction toolbar."""
        self.tool_panel = QWidget()
        self.tool_panel.setFixedWidth(104)

        tool_layout = QVBoxLayout(self.tool_panel)
        tool_layout.setContentsMargins(2, 2, 2, 2)
        tool_layout.setSpacing(6)

        self.zoom_in_button = QPushButton("🔍 Zoom")
        self.zoom_back_button = QPushButton("↩ Back")
        self.reset_view_button = QPushButton("⤢ Fit")
        self.inspect_button = QPushButton("🎯 Inspect")

        self.zoom_in_button.setToolTip(
            "Rectangle zoom\n\n"
            "Activate, then drag on the spectrum to zoom "
            "into the selected area."
        )
        self.zoom_back_button.setToolTip(
            "Zoom back\n\n"
            "Restore the previous spectrum view, one step "
            "per click."
        )
        self.reset_view_button.setToolTip(
            "Fit spectrum\n\n"
            "Reset the spectrum view to the full data range."
        )
        self.inspect_button.setToolTip(
            "Coordinate inspection\n\n"
            "Activate, then click the spectrum to read and "
            "copy the nearest measured X/intensity sample."
        )

        self.zoom_in_button.setCheckable(True)
        self.inspect_button.setCheckable(True)

        self.zoom_in_button.setStyleSheet(
            "QPushButton { background-color: #030F4E; "
            "color: rgba(255, 255, 255, 225); border: 1px solid #02C6F1; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:checked { background-color: rgba(2, 198, 241, 177); "
            "color: #030f4e; }"
        )
        self.zoom_back_button.setStyleSheet(
            "QPushButton { background-color: #030F4E; "
            "color: rgba(255, 255, 255, 225); border: 1px solid #F1C602; "
            "border-radius: 4px; font-weight: bold; }"
        )
        self.reset_view_button.setStyleSheet(
            "QPushButton { background-color: #030F4E; "
            "color: rgba(255, 255, 255, 225); "
            "border: 1px solid rgba(255, 255, 255, 177); "
            "border-radius: 4px; font-weight: bold; }"
        )
        self.inspect_button.setStyleSheet(
            "QPushButton { background-color: #030F4E; "
            "color: rgba(255, 255, 255, 225); border: 1px solid #018E48; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:checked { background-color: #018E48; }"
        )

        self.zoom_in_button.clicked.connect(
            self._on_zoom_in_toggled
        )
        self.zoom_back_button.clicked.connect(
            self.zoom_back
        )
        self.reset_view_button.clicked.connect(
            self.reset_view
        )
        self.inspect_button.clicked.connect(
            self._on_inspect_toggled
        )

        tool_layout.addWidget(self.zoom_in_button)
        tool_layout.addWidget(self.zoom_back_button)
        tool_layout.addWidget(self.reset_view_button)
        tool_layout.addWidget(self.inspect_button)
        tool_layout.addStretch(1)

    def _create_coordinate_readout(self):
        """Create copyable clicked and nearest-sample coordinate fields."""
        self.coordinate_group = QGroupBox(
            "Coordinate inspection"
        )

        readout_layout = QHBoxLayout(
            self.coordinate_group
        )
        readout_layout.setContentsMargins(6, 4, 6, 4)
        readout_layout.setSpacing(6)

        self.clicked_x_edit = QLineEdit()
        self.clicked_y_edit = QLineEdit()
        self.nearest_x_edit = QLineEdit()
        self.nearest_intensity_edit = QLineEdit()

        for edit in (
            self.clicked_x_edit,
            self.clicked_y_edit,
            self.nearest_x_edit,
            self.nearest_intensity_edit,
        ):
            edit.setReadOnly(True)
            edit.setMinimumWidth(105)

        self.clicked_x_edit.setPlaceholderText("Clicked X")
        self.clicked_y_edit.setPlaceholderText("Clicked Y")
        self.nearest_x_edit.setPlaceholderText("Nearest X")
        self.nearest_intensity_edit.setPlaceholderText(
            "Nearest intensity"
        )

        self.axis_state_label = QLabel("Axis: raw")
        self.axis_state_label.setStyleSheet(
            "font-weight: bold; color: RGBA(255, 255, 255, 177);"
        )

        self.copy_sample_button = QPushButton(
            "Copy nearest sample"
        )
        self.copy_sample_button.setToolTip(
            "Copy the nearest measured sample for pasting into an ROI or reference field"
        )
        self.copy_sample_button.clicked.connect(
            self._copy_nearest_sample
        )

        readout_layout.addWidget(QLabel("Clicked:"))
        readout_layout.addWidget(self.clicked_x_edit)
        readout_layout.addWidget(self.clicked_y_edit)
        readout_layout.addSpacing(10)
        readout_layout.addWidget(QLabel("Nearest sample:"))
        readout_layout.addWidget(self.nearest_x_edit)
        readout_layout.addWidget(
            self.nearest_intensity_edit
        )
        readout_layout.addSpacing(10)
        readout_layout.addWidget(self.axis_state_label)
        readout_layout.addStretch(1)
        readout_layout.addWidget(
            self.copy_sample_button
        )

    def _set_interaction_mode(self, mode: str):
        """Activate one exclusive spectrum interaction mode."""
        if mode not in {
            "normal",
            "zoom",
            "inspect",
        }:
            return

        self.interaction_mode = mode

        self.zoom_in_button.setChecked(
            mode == "zoom"
        )
        self.inspect_button.setChecked(
            mode == "inspect"
        )

        if mode in {"zoom", "inspect"}:
            self.canvas.setCursor(
                Qt.CursorShape.CrossCursor
            )
        else:
            self.canvas.setCursor(
                Qt.CursorShape.ArrowCursor
            )

        if mode != "zoom":
            self._cancel_zoom_rectangle()

        if mode != "inspect":
            self._clear_inspection_markers()

        if mode == "normal":
            self.manual_peak_selection_active = False

    def _on_zoom_in_toggled(self):
        """Enable or disable rectangle zoom."""
        if self.zoom_in_button.isChecked():
            self._set_interaction_mode("zoom")
        else:
            self._set_interaction_mode("normal")

    def _on_inspect_toggled(self):
        """Enable or disable coordinate inspection."""
        if self.inspect_button.isChecked():
            self._set_interaction_mode("inspect")
        else:
            self._set_interaction_mode("normal")

    def _capture_current_view(self):
        """Store the current spectrum view before changing it."""
        x_limits = self.spectrum_axes.get_xlim()
        y_limits = self.spectrum_axes.get_ylim()

        view = (
            float(x_limits[0]),
            float(x_limits[1]),
            float(y_limits[0]),
            float(y_limits[1]),
        )

        if (
            self._zoom_history
            and self._zoom_history[-1] == view
        ):
            return

        self._zoom_history.append(view)

    def zoom_back(self):
        """Restore the previous spectrum view, one step per click."""
        if not self._zoom_history:
            self._current_zoom_view = None
            self.update_representative_spectrum()
            return

        previous_view = self._zoom_history.pop()
        self._current_zoom_view = previous_view

        self.spectrum_axes.set_xlim(
            previous_view[0],
            previous_view[1],
        )
        self.spectrum_axes.set_ylim(
            previous_view[2],
            previous_view[3],
        )

        self.canvas.draw_idle()

    def reset_view(self):
        """Explicitly restore the complete spectrum view."""
        if self.current_spectral_axis is None:
            return

        self._capture_current_view()

        x_values = self.current_spectral_axis
        y_values = self._get_active_spectrum_values()

        if y_values is None:
            return

        y_values = np.asarray(y_values, dtype=float)

        finite_x = x_values[
            np.isfinite(x_values)
        ]
        finite_y = y_values[
            np.isfinite(y_values)
        ]

        if finite_x.size < 2 or finite_y.size < 1:
            return

        x_min = float(np.min(finite_x))
        x_max = float(np.max(finite_x))

        y_min = float(np.min(finite_y))
        y_max = float(np.max(finite_y))

        y_range = y_max - y_min

        padding = max(
            0.05 * y_range,
            np.finfo(float).eps,
        )

        self.spectrum_axes.set_xlim(
            x_min,
            x_max,
        )
        self.spectrum_axes.set_ylim(
            y_min - padding,
            y_max + padding,
        )

        self._current_zoom_view = (
            x_min,
            x_max,
            y_min - padding,
            y_max + padding,
        )

        self.canvas.draw_idle()

    def _start_zoom_rectangle(self, event):
        """Start a rectangle-zoom preview."""
        self._zoom_press_data = (
            float(event.xdata),
            float(event.ydata),
        )

        self._zoom_rectangle = Rectangle(
            (
                self._zoom_press_data[0],
                self._zoom_press_data[1],
            ),
            0.0,
            0.0,
            facecolor="#0077b6",
            alpha=0.18,
            edgecolor="#023e8a",
            linewidth=1.4,
            linestyle="--",
            zorder=10,
        )

        self.spectrum_axes.add_patch(
            self._zoom_rectangle
        )
        self.canvas.draw_idle()

    def _update_zoom_rectangle(self, event):
        """Update the rectangle preview while dragging."""
        if self._zoom_rectangle is None:
            return

        x0, y0 = self._zoom_press_data
        x1 = float(event.xdata)
        y1 = float(event.ydata)

        self._zoom_rectangle.set_xy(
            (min(x0, x1), min(y0, y1))
        )
        self._zoom_rectangle.set_width(
            abs(x1 - x0)
        )
        self._zoom_rectangle.set_height(
            abs(y1 - y0)
        )

        self.canvas.draw_idle()

    def _finish_zoom_rectangle(self, event):
        """Apply the rectangle zoom after mouse release."""
        if self._zoom_rectangle is None:
            return

        x0, y0 = self._zoom_press_data
        x1 = float(event.xdata)
        y1 = float(event.ydata)

        self._cancel_zoom_rectangle()

        if (
            abs(x1 - x0) < 1e-12
            or abs(y1 - y0) < 1e-12
        ):
            return

        self._capture_current_view()

        self.spectrum_axes.set_xlim(
            min(x0, x1),
            max(x0, x1),
        )
        self.spectrum_axes.set_ylim(
            min(y0, y1),
            max(y0, y1),
        )

        self._current_zoom_view = (
            min(x0, x1),
            max(x0, x1),
            min(y0, y1),
            max(y0, y1),
        )

        self.canvas.draw_idle()

    def _cancel_zoom_rectangle(self):
        """Remove the active zoom-preview rectangle."""
        if self._zoom_rectangle is not None:
            try:
                self._zoom_rectangle.remove()
            except (ValueError, AttributeError):
                pass

        self._zoom_rectangle = None
        self._zoom_press_data = None

    def _show_coordinate_inspection(self, event):
        """Display clicked coordinates and nearest measured sample."""
        x_values = self.current_spectral_axis
        y_values = self._get_active_spectrum_values()

        if x_values is None or y_values is None:
            return

        clicked_x = float(event.xdata)
        clicked_y = float(event.ydata)

        nearest_index = int(
            np.argmin(
                np.abs(x_values - clicked_x)
            )
        )

        nearest_x = float(
            x_values[nearest_index]
        )
        nearest_intensity = float(
            y_values[nearest_index]
        )

        self._inspection_point = (
            clicked_x,
            clicked_y,
            nearest_x,
            nearest_intensity,
        )

        self.clicked_x_edit.setText(
            f"{clicked_x:.6g}"
        )
        self.clicked_y_edit.setText(
            f"{clicked_y:.6g}"
        )
        self.nearest_x_edit.setText(
            f"{nearest_x:.6g}"
        )

        intensity_label = (
            self._get_intensity_field_label()
        )
        self.nearest_intensity_edit.setToolTip(
            intensity_label
        )
        self.nearest_intensity_edit.setText(
            f"{nearest_intensity:.6g}"
        )

        self._clear_inspection_markers()

        self._clicked_marker = (
            self.spectrum_axes.plot(
                clicked_x,
                clicked_y,
                marker="+",
                markersize=10,
                color="#d00000",
                linestyle="None",
                zorder=12,
            )[0]
        )

        self._nearest_marker = (
            self.spectrum_axes.plot(
                nearest_x,
                nearest_intensity,
                marker="o",
                markersize=6,
                color="#0077b6",
                markeredgecolor="white",
                markeredgewidth=0.8,
                linestyle="None",
                zorder=12,
            )[0]
        )

        self.canvas.draw_idle()

    def _get_active_spectrum_values(self):
        """Return the currently displayed representative Y values."""
        if self.current_spectra is None:
            return None

        if self.representative_mode == "mean":
            return self._mean_spectrum

        if self.representative_mode == "selected_pixel":
            if self.selected_pixel is None:
                return None

            row, column = self.selected_pixel
            return self.current_spectra[
                row, column, :
            ]

        return self._median_spectrum

    def _get_intensity_field_label(self) -> str:
        """Return an accurate intensity label for the active spectrum."""
        if self.representative_mode == "mean":
            return "Mean spectrum intensity"

        if self.representative_mode == "median":
            return "Median spectrum intensity"

        return "Selected-pixel intensity"

    def _clear_inspection_markers(self):
        """Remove coordinate-inspection markers."""
        for artist in (
            self._clicked_marker,
            self._nearest_marker,
        ):
            if artist is not None:
                try:
                    artist.remove()
                except (ValueError, AttributeError):
                    pass

        self._clicked_marker = None
        self._nearest_marker = None

    def _copy_nearest_sample(self):
        """Copy the nearest measured sample to the clipboard."""
        nearest_x = self.nearest_x_edit.text()
        nearest_intensity = (
            self.nearest_intensity_edit.text()
        )

        if not nearest_x or not nearest_intensity:
            return

        QGuiApplication.clipboard().setText(
            f"X = {nearest_x}, "
            f"Intensity = {nearest_intensity}"
        )

    def set_dataset(
        self,
        metadata,
        spectral_axis,
        spectra,
    ):
        """Load validated spectral data into the preview."""
        self.current_metadata = metadata

        self.current_spectral_axis = np.asarray(
            spectral_axis,
            dtype=float,
        ).reshape(-1)

        self.raw_spectral_axis = (
            self.current_spectral_axis.copy()
        )

        self.current_spectra = np.asarray(
            spectra,
            dtype=float,
        )

        if self.current_spectra.ndim != 3:
            raise ValueError(
                "Preview spectra must have shape "
                "(size_y, size_x, size_graph)."
            )

        size_y, size_x, spectral_count = (
            self.current_spectra.shape
        )

        if spectral_count != (
            self.current_spectral_axis.size
        ):
            raise ValueError(
                "The spectral-axis length does not match "
                "the spectrum length."
            )

        if size_x != metadata.size_x:
            raise ValueError(
                "Preview X dimension does not match "
                "header metadata."
            )

        if size_y != metadata.size_y:
            raise ValueError(
                "Preview Y dimension does not match "
                "header metadata."
            )

        self.selected_pixel = (
            size_y // 2,
            size_x // 2,
        )

        self._mean_spectrum = np.nanmean(
            self.current_spectra,
            axis=(0, 1),
        )
        self._median_spectrum = np.nanmedian(
            self.current_spectra,
            axis=(0, 1),
        )

        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False

        self.detected_peaks = []
        self.manual_peak_selection_active = False

        self.axis_is_calibrated = False
        self._zoom_history.clear()
        self._current_zoom_view = None
        self._inspection_point = None

        self._clear_coordinate_fields()
        self._update_axis_state_label()

        self._set_interaction_mode("normal")

        self.grid_canvas.set_grid(
            size_x=size_x,
            size_y=size_y,
            mode=self.representative_mode,
            selected_pixel=self.selected_pixel,
        )

        self.update_representative_spectrum()

    def set_representative_mode(self, mode: str):
        """Set the representative-spectrum source."""
        valid_modes = {
            "mean",
            "median",
            "selected_pixel",
        }

        if mode not in valid_modes:
            raise ValueError(
                f"Unknown representative mode: {mode}"
            )

        self.representative_mode = mode

        if self.current_spectra is not None:
            self.grid_canvas.set_grid(
                size_x=self.current_spectra.shape[1],
                size_y=self.current_spectra.shape[0],
                mode=mode,
                selected_pixel=self.selected_pixel,
            )

            self.update_representative_spectrum()

        self.representative_mode_changed.emit(mode)

    def _on_pixel_clicked(self, row: int, column: int):
        """Select a grid pixel and display its spectrum."""
        if self.current_spectra is None:
            return

        if not (
            0 <= row < self.current_spectra.shape[0]
            and 0 <= column
            < self.current_spectra.shape[1]
        ):
            return

        self.selected_pixel = (row, column)
        self.representative_mode = "selected_pixel"

        self.grid_canvas.set_grid(
            size_x=self.current_spectra.shape[1],
            size_y=self.current_spectra.shape[0],
            mode="selected_pixel",
            selected_pixel=self.selected_pixel,
        )

        self.update_representative_spectrum()

        self.pixel_selected.emit(row, column)
        self.representative_mode_changed.emit(
            "selected_pixel"
        )
    
    def _refresh_preserving_view(self):
        """Redraw the spectrum while preserving its current X/Y view."""
        x_limits = self.spectrum_axes.get_xlim()
        y_limits = self.spectrum_axes.get_ylim()

        self.update_representative_spectrum()

        if self._current_zoom_view is None:
            self.spectrum_axes.set_xlim(
                x_limits[0],
                x_limits[1],
            )
            self.spectrum_axes.set_ylim(
                y_limits[0],
                y_limits[1],
            )

        self.canvas.draw_idle()

    def update_representative_spectrum(self):
        """Display the active representative spectrum without changing a user zoom."""
        if (
            self.current_spectral_axis is None
            or self.current_spectra is None
        ):
            return

        spectrum = self._get_active_spectrum_values()

        if spectrum is None:
            return

        x_values = self.current_spectral_axis
        y_values = np.asarray(
            spectrum,
            dtype=float,
        )

        self.spectrum_axes.clear()

        self.spectrum_axes.plot(
            x_values,
            y_values,
            color="black",
            linewidth=1.0,
            label="Representative spectrum",
        )

        if self._current_zoom_view is not None:
            self.spectrum_axes.set_xlim(
                self._current_zoom_view[0],
                self._current_zoom_view[1],
            )
            self.spectrum_axes.set_ylim(
                self._current_zoom_view[2],
                self._current_zoom_view[3],
            )

        self._draw_roi_artists()
        self._draw_peak_artists()
        self._redraw_inspection_markers()

        self.spectrum_axes.set_title(
            "Representative spectrum",
            fontsize=11,
            fontweight="bold",
        )

        if self.current_metadata is not None:
            self.spectrum_axes.set_xlabel(
                self.current_metadata.x_axis_unit
            )
            self.spectrum_axes.set_ylabel(
                self.current_metadata.data_unit
            )
        else:
            self.spectrum_axes.set_xlabel("")
            self.spectrum_axes.set_ylabel(
                "Intensity"
            )

        self.spectrum_axes.grid(True, alpha=0.25)

        self.canvas.draw_idle()

    def _redraw_inspection_markers(self):
        """Redraw saved inspection markers after a spectrum redraw."""
        if self._inspection_point is None:
            return

        (
            clicked_x,
            clicked_y,
            nearest_x,
            nearest_intensity,
        ) = self._inspection_point

        self._clicked_marker = (
            self.spectrum_axes.plot(
                clicked_x,
                clicked_y,
                marker="+",
                markersize=10,
                color="#d00000",
                linestyle="None",
                zorder=12,
            )[0]
        )

        self._nearest_marker = (
            self.spectrum_axes.plot(
                nearest_x,
                nearest_intensity,
                marker="o",
                markersize=6,
                color="#0077b6",
                markeredgecolor="white",
                markeredgewidth=0.8,
                linestyle="None",
                zorder=12,
            )[0]
        )

    def set_roi(
        self,
        start: float,
        end: float,
        emit_signal: bool = True,
    ):
        """Set and display the spectral ROI while preserving the current zoom."""
        if self.current_spectral_axis is None:
            return

        x_min = float(
            np.min(self.current_spectral_axis)
        )
        x_max = float(
            np.max(self.current_spectral_axis)
        )

        start = min(
            max(float(start), x_min),
            x_max,
        )
        end = min(
            max(float(end), x_min),
            x_max,
        )

        if start > end:
            start, end = end, start

        if np.isclose(start, end):
            return

        self.roi_start = start
        self.roi_end = end
        self.roi_visible = True

        self._refresh_preserving_view()

        if emit_signal:
            self.roi_changed.emit(start, end)

    def clear_roi(self):
        """Clear the ROI; the current zoom is kept, as in 1D."""
        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False
        self._active_drag_handle = None

        self.update_representative_spectrum()
        self.roi_cleared.emit()

    def _default_roi_handles(self):
        """Return the default 10% and 90% boundary positions, or None."""
        axis = self.current_spectral_axis

        if axis is None or len(axis) == 0:
            return None

        x_min = float(np.min(axis))
        x_max = float(np.max(axis))
        span = x_max - x_min

        return (
            x_min + 0.10 * span,
            x_min + 0.90 * span,
        )

    def _draw_roi_artists(self):
        """Draw ROI boundaries and shading when the ROI is active."""
        if (
            self.roi_start is None
            or self.roi_end is None
        ):
            handles = self._default_roi_handles()

            if handles is None:
                return

            for position in handles:
                self.spectrum_axes.axvline(
                    position,
                    color=ROI_EDGE_COLOR,
                    linewidth=ROI_EDGE_WIDTH,
                    linestyle="--",
                    zorder=9,
                    picker=8,
                )

            return

        self.spectrum_axes.axvline(
            self.roi_start,
            color=ROI_EDGE_COLOR,
            linewidth=ROI_EDGE_WIDTH,
            linestyle="--",
            zorder=9,
            picker=8,
        )

        self.spectrum_axes.axvline(
            self.roi_end,
            color=ROI_EDGE_COLOR,
            linewidth=ROI_EDGE_WIDTH,
            linestyle="--",
            zorder=9,
            picker=8,
        )

        if self.roi_visible:
            self.spectrum_axes.axvspan(
                self.roi_start,
                self.roi_end,
                color=ROI_FILL_COLOR,
                alpha=ROI_FILL_ALPHA,
                zorder=0,
            )

    def _on_plot_press(self, event):
        """Handle zoom, inspection, peak selection, or ROI dragging."""
        if event.inaxes is not self.spectrum_axes:
            return

        if event.xdata is None:
            return

        if self.manual_peak_selection_active:
            self.peak_clicked.emit(
                float(event.xdata)
            )
            self.manual_peak_selection_active = False
            self._set_interaction_mode("normal")
            return

        if self.interaction_mode == "zoom":
            self._start_zoom_rectangle(event)
            return

        if self.interaction_mode == "inspect":
            self._show_coordinate_inspection(event)
            return

        if (
            self.roi_start is None
            or self.roi_end is None
        ):
            handles = self._default_roi_handles()

            if handles is None:
                return

            start_value, end_value = handles
        else:
            start_value = self.roi_start
            end_value = self.roi_end

        x_low, x_high = self.spectrum_axes.get_xlim()

        tolerance = max(
            abs(x_high - x_low) * 0.015,
            1e-12,
        )

        start_distance = abs(
            event.xdata - start_value
        )
        end_distance = abs(
            event.xdata - end_value
        )

        if min(start_distance, end_distance) > tolerance:
            return

        self.roi_start = start_value
        self.roi_end = end_value

        self._active_drag_handle = (
            "left"
            if start_distance <= end_distance
            else "right"
        )

    def _roi_handle_positions(self):
        """Return the current (start, end) handle positions, or None."""
        if (
            self.roi_start is not None
            and self.roi_end is not None
        ):
            return self.roi_start, self.roi_end

        return self._default_roi_handles()

    def _is_over_roi_handle(self, x_value: float) -> bool:
        """Return True when x_value is near an ROI boundary."""
        handles = self._roi_handle_positions()

        if handles is None:
            return False

        x_low, x_high = self.spectrum_axes.get_xlim()

        tolerance = max(
            abs(x_high - x_low) * 0.015,
            1e-12,
        )

        return min(
            abs(x_value - handles[0]),
            abs(x_value - handles[1]),
        ) <= tolerance

    def _update_roi_hover_cursor(self, event):
        """Show a resize cursor while hovering an ROI boundary."""
        hovering = (
            self.interaction_mode == "normal"
            and not self.manual_peak_selection_active
            and self._active_drag_handle is None
            and event.inaxes is self.spectrum_axes
            and event.xdata is not None
            and self._is_over_roi_handle(float(event.xdata))
        )

        if hovering == self._roi_hovering_handle:
            return

        self._roi_hovering_handle = hovering

        if hovering:
            self.canvas.setCursor(
                Qt.CursorShape.SizeHorCursor
            )
        elif self.interaction_mode in ("zoom", "inspect"):
            self.canvas.setCursor(
                Qt.CursorShape.CrossCursor
            )
        else:
            self.canvas.setCursor(
                Qt.CursorShape.ArrowCursor
            )

    def _on_plot_motion(self, event):
        """Update rectangle preview or move an ROI boundary."""
        self._update_roi_hover_cursor(event)
        if event.inaxes is not self.spectrum_axes:
            return

        if event.xdata is None:
            return

        if self.interaction_mode == "zoom":
            if (
                self._zoom_press_data
                is not None
            ):
                self._update_zoom_rectangle(
                    event
                )
            return

        if self._active_drag_handle is None:
            return

        if (
            self.current_spectral_axis is None
            or self.roi_start is None
            or self.roi_end is None
        ):
            return

        x_min = float(
            np.min(self.current_spectral_axis)
        )
        x_max = float(
            np.max(self.current_spectral_axis)
        )

        x_value = min(
            max(float(event.xdata), x_min),
            x_max,
        )

        if self._active_drag_handle == "left":
            self.roi_start = min(
                x_value,
                self.roi_end
                - np.finfo(float).eps,
            )
        else:
            self.roi_end = max(
                x_value,
                self.roi_start
                + np.finfo(float).eps,
            )

        self.roi_visible = True

        now = time.monotonic()

        if now - self._last_drag_redraw >= 0.03:
            self._last_drag_redraw = now
            self.update_representative_spectrum()

    def _on_plot_release(self, event):
        """Finish rectangle zoom or ROI dragging."""
        if self.interaction_mode == "zoom":
            if (
                self._zoom_press_data
                is not None
                and event.inaxes
                is self.spectrum_axes
                and event.xdata is not None
            ):
                self._finish_zoom_rectangle(
                    event
                )
            else:
                self._cancel_zoom_rectangle()

            return

        if self._active_drag_handle is not None:
            self._active_drag_handle = None
            self.update_representative_spectrum()

            if (
                self.roi_start is not None
                and self.roi_end is not None
            ):
                self.roi_changed.emit(
                    self.roi_start,
                    self.roi_end,
                )

            return

        self._active_drag_handle = None

    def apply_axis_calibration(
        self,
        calibration_map,
        selected_reference_peak_id: int | None = None,
        known_reference_position: float | None = None,
    ):
        """Calibrate the preview X axis and existing peak positions while preserving zoom."""
        if (
            self.raw_spectral_axis is None
            or self.current_spectra is None
            or calibration_map is None
        ):
            return

        if self.selected_pixel is None:
            return

        row, column = self.selected_pixel

        if (
            row
            >= calibration_map.offset.shape[0]
            or column
            >= calibration_map.offset.shape[1]
        ):
            return

        if (
            calibration_map.status[row, column]
            != "valid"
        ):
            return

        offset = float(
            calibration_map.offset[row, column]
        )

        if not np.isfinite(offset):
            return

        self.current_spectral_axis = (
            self.raw_spectral_axis + offset
        )
        self.axis_is_calibrated = True

        for peak in self.detected_peaks:
            if not hasattr(
                peak,
                "raw_x_position",
            ):
                peak.raw_x_position = float(
                    peak.x_position
                )

            peak.x_position = (
                peak.raw_x_position + offset
            )

        if (
            selected_reference_peak_id
            is not None
            and known_reference_position
            is not None
        ):
            for peak in self.detected_peaks:
                if (
                    peak.peak_id
                    == selected_reference_peak_id
                ):
                    peak.x_position = float(
                        known_reference_position
                    )
                    break

        self._update_axis_state_label()
        self._refresh_preserving_view()

    def undo_axis_calibration(self):
        """Restore the preview axis and peak positions to raw values while preserving zoom."""
        if self.raw_spectral_axis is None:
            return

        self.current_spectral_axis = (
            self.raw_spectral_axis.copy()
        )
        self.axis_is_calibrated = False

        for peak in self.detected_peaks:
            if hasattr(
                peak,
                "raw_x_position",
            ):
                peak.x_position = float(
                    peak.raw_x_position
                )

        self._update_axis_state_label()
        self._refresh_preserving_view()

    def _update_axis_state_label(self):
        """Show whether the preview axis is raw or calibrated."""
        if self.axis_is_calibrated:
            self.axis_state_label.setText(
                "Axis: calibrated"
            )
            self.axis_state_label.setStyleSheet(
                "font-weight: bold; color: #2a9d8f;"
            )
        else:
            self.axis_state_label.setText(
                "Axis: raw"
            )
            self.axis_state_label.setStyleSheet(
                "font-weight: bold; color: RGBA(255, 255, 255, 177);"
            )

    def _clear_coordinate_fields(self):
        """Clear all coordinate-inspection fields."""
        self.clicked_x_edit.clear()
        self.clicked_y_edit.clear()
        self.nearest_x_edit.clear()
        self.nearest_intensity_edit.clear()

    def set_detected_peaks(
        self,
        peaks: list[SpectralPeakCandidate],
    ):
        """Store and display detected peak markers."""
        self.detected_peaks = list(peaks)
        self.update_representative_spectrum()

    def _draw_peak_artists(self):
        """Draw approved peak markers and labels (same style as 1D)."""
        approved = [
            peak
            for peak in self.detected_peaks
            if peak.approved
        ]

        if not approved:
            return

        self.spectrum_axes.scatter(
            [peak.x_position for peak in approved],
            [peak.y_position for peak in approved],
            color="#8E48F5",
            marker="x",
            s=55,
            linewidths=1.8,
            zorder=10,
        )

        for peak in approved:
            self.spectrum_axes.annotate(
                f"P{peak.peak_id}",
                (
                    peak.x_position,
                    peak.y_position,
                ),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color="#8E48F5",
                fontweight="bold",
                fontsize=9,
            )

    def start_manual_peak_selection(self):
        """Enable click-to-add mode on the spectrum."""
        self._set_interaction_mode("normal")

        self.manual_peak_selection_active = True

    def clear_detected_peaks(self):
        """Clear detected peak candidates."""
        self.detected_peaks = []
        self.update_representative_spectrum()

    def clear_preview(self):
        """Clear the spectrum, grid, ROI, peak, and tool state."""
        self.current_metadata = None
        self.current_spectral_axis = None
        self.raw_spectral_axis = None
        self.current_spectra = None
        self._mean_spectrum = None
        self._median_spectrum = None

        self.selected_pixel = None
        self.representative_mode = "median"
        self.axis_is_calibrated = False

        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False
        self._active_drag_handle = None

        self.detected_peaks = []
        self.manual_peak_selection_active = False

        self.interaction_mode = "normal"
        self._zoom_history.clear()
        self._current_zoom_view = None
        self._inspection_point = None

        self._cancel_zoom_rectangle()
        self._clear_inspection_markers()
        self._clear_coordinate_fields()
        self._update_axis_state_label()

        self.spectrum_axes.clear()
        self.spectrum_axes.set_title(
            "Import a valid dataset to preview a spectrum"
        )
        self.spectrum_axes.set_xlabel("")
        self.spectrum_axes.set_ylabel("")
        self.spectrum_axes.grid(False)

        self.grid_canvas.clear_grid()
        self.canvas.draw_idle()