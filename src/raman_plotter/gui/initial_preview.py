from __future__ import annotations

import numpy as np

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QVBoxLayout,
    QWidget,
)

from ..core.two_d_data_models import (
    SpectralPeakCandidate,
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

        super().__init__(
            self.figure
        )

        self.setParent(
            parent
        )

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

        self.selected_row = int(
            selected_pixel[0]
        )

        self.selected_column = int(
            selected_pixel[1]
        )

        self.axes.clear()
        self._cells.clear()

        self.axes.set_xlim(
            0,
            self.size_x,
        )

        self.axes.set_ylim(
            0,
            self.size_y,
        )

        self.axes.set_aspect(
            "equal",
            adjustable="box",
        )

        self.axes.set_xticks([])
        self.axes.set_yticks([])

        for row in range(self.size_y):
            for column in range(self.size_x):
                if mode == "selected_pixel":
                    face_color = "white"
                    edge_color = "lightgray"
                    line_width = 0.35
                else:
                    face_color = "#8ecae6"
                    edge_color = "white"
                    line_width = 0.25

                rectangle = Rectangle(
                    (column, row),
                    1.0,
                    1.0,
                    facecolor=face_color,
                    edgecolor=edge_color,
                    linewidth=line_width,
                )

                self.axes.add_patch(
                    rectangle
                )

                self._cells.append(
                    (
                        row,
                        column,
                        rectangle,
                    )
                )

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

        for row, column, rectangle in self._cells:
            if (
                row == self.selected_row
                and column == self.selected_column
            ):
                rectangle.set_facecolor(
                    "#ffb703"
                )

                rectangle.set_edgecolor(
                    "#d00000"
                )

                rectangle.set_linewidth(
                    1.8
                )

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

        self.pixel_clicked.emit(
            row,
            column,
        )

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
    """Display the representative spectrum and compact grid."""

    representative_mode_changed = Signal(str)
    pixel_selected = Signal(int, int)

    roi_changed = Signal(float, float)
    roi_cleared = Signal()

    peak_clicked = Signal(float)

    def __init__(self, parent=None):
        super().__init__(
            parent
        )

        self.current_metadata = None
        self.current_spectral_axis = None
        self.current_spectra = None

        self.selected_pixel = None
        self.representative_mode = "median"

        # ROI state
        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False

        self._roi_left_line = None
        self._roi_right_line = None
        self._roi_span = None
        self._active_drag_handle = None

        # Peak state
        self.detected_peaks = []
        self._peak_artists = []
        self.manual_peak_selection_active = False

        self.figure = Figure(
            figsize=(8.0, 6.0),
            tight_layout=True,
        )

        self.canvas = FigureCanvasQTAgg(
            self.figure
        )

        self.spectrum_axes = (
            self.figure.add_subplot(111)
        )

        self.grid_canvas = (
            RepresentativeGridCanvas(self)
        )

        grid_group = QGroupBox(
            "Representative grid"
        )

        grid_layout = QVBoxLayout(
            grid_group
        )

        grid_layout.setContentsMargins(
            4,
            4,
            4,
            4,
        )

        grid_layout.addWidget(
            self.grid_canvas
        )

        layout = QVBoxLayout(
            self
        )

        layout.setContentsMargins(
            4,
            4,
            4,
            4,
        )

        layout.setSpacing(
            4
        )

        # Right side contains only spectrum and grid.
        layout.addWidget(
            self.canvas,
            stretch=7,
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

        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False

        self.detected_peaks = []
        self.manual_peak_selection_active = False

        self.grid_canvas.set_grid(
            size_x=size_x,
            size_y=size_y,
            mode=self.representative_mode,
            selected_pixel=self.selected_pixel,
        )

        self.update_representative_spectrum()

    def set_representative_mode(
        self,
        mode: str,
    ):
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

        self.representative_mode_changed.emit(
            mode
        )

    def _on_pixel_clicked(
        self,
        row: int,
        column: int,
    ):
        """Select a grid pixel and display its spectrum."""
        if self.current_spectra is None:
            return

        if not (
            0 <= row < self.current_spectra.shape[0]
            and 0 <= column < self.current_spectra.shape[1]
        ):
            return

        self.selected_pixel = (
            row,
            column,
        )

        self.representative_mode = (
            "selected_pixel"
        )

        self.grid_canvas.set_grid(
            size_x=self.current_spectra.shape[1],
            size_y=self.current_spectra.shape[0],
            mode="selected_pixel",
            selected_pixel=self.selected_pixel,
        )

        self.update_representative_spectrum()

        self.pixel_selected.emit(
            row,
            column,
        )

        self.representative_mode_changed.emit(
            "selected_pixel"
        )

    def update_representative_spectrum(self):
        """Display the active representative spectrum."""
        if (
            self.current_spectral_axis is None
            or self.current_spectra is None
        ):
            return

        spectra = self.current_spectra

        if self.representative_mode == "mean":
            spectrum = np.nanmean(
                spectra,
                axis=(0, 1),
            )

        elif self.representative_mode == "selected_pixel":
            if self.selected_pixel is None:
                return

            row, column = (
                self.selected_pixel
            )

            spectrum = spectra[
                row,
                column,
                :,
            ]

        else:
            spectrum = np.nanmedian(
                spectra,
                axis=(0, 1),
            )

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

        if (
            self.roi_visible
            and self.roi_start is not None
            and self.roi_end is not None
        ):
            display_mask = (
                (x_values >= self.roi_start)
                & (x_values <= self.roi_end)
            )

            if np.count_nonzero(display_mask) >= 2:
                self.spectrum_axes.set_xlim(
                    self.roi_start,
                    self.roi_end,
                )

                local_y = y_values[
                    display_mask
                ]

                finite_y = local_y[
                    np.isfinite(local_y)
                ]

                if finite_y.size:
                    y_min = float(
                        np.min(finite_y)
                    )

                    y_max = float(
                        np.max(finite_y)
                    )

                    y_range = y_max - y_min

                    padding = max(
                        0.05 * y_range,
                        np.finfo(float).eps,
                    )

                    self.spectrum_axes.set_ylim(
                        y_min - padding,
                        y_max + padding,
                    )

        self._draw_roi_artists()
        self._draw_peak_artists()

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

        self.spectrum_axes.grid(
            True,
            alpha=0.25,
        )

        self.canvas.draw_idle()

    def set_roi(
        self,
        start: float,
        end: float,
        emit_signal: bool = True,
    ):
        """Set and display the spectral ROI."""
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

        if np.isclose(
            start,
            end,
        ):
            return

        self.roi_start = start
        self.roi_end = end
        self.roi_visible = True

        self.update_representative_spectrum()

        if emit_signal:
            self.roi_changed.emit(
                start,
                end,
            )

    def clear_roi(self):
        """Clear the ROI and restore the full-spectrum view."""
        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False
        self._active_drag_handle = None

        self.update_representative_spectrum()
        self.roi_cleared.emit()

    def _draw_roi_artists(self):
        """Draw ROI boundaries (and shading only if zoomed)."""
        if (
            self.roi_start is None
            or self.roi_end is None
        ):
            return

        # Always draw vertical boundary lines
        self._roi_left_line = (
            self.spectrum_axes.axvline(
                self.roi_start,
                color="#d00000",
                linewidth=1.5,
                picker=8,
            )
        )

        self._roi_right_line = (
            self.spectrum_axes.axvline(
                self.roi_end,
                color="#d00000",
                linewidth=1.5,
                picker=8,
            )
        )

        # Only shade/zoom if ROI is active (after Show ROI)
        if self.roi_visible:
            self._roi_span = (
                self.spectrum_axes.axvspan(
                    self.roi_start,
                    self.roi_end,
                    color="#ffb703",
                    alpha=0.18,
                )
            )
    
    def set_pending_roi(
        self,
        start: float,
        end: float,
    ):
        """Set ROI values and draw boundary lines only (no zoom)."""
        if self.current_spectral_axis is None:
            return

        self.roi_start = start
        self.roi_end = end
        self.roi_visible = False

        self.update_representative_spectrum()

    def draw_pending_roi_lines(
        self,
        start: float,
        end: float,
    ):
        """Draw vertical ROI boundary lines without zooming."""
        if self.current_spectral_axis is None:
            return

        # Store pending ROI for drawing
        self.roi_start = start
        self.roi_end = end
        self.roi_visible = False  # not zoomed yet

        self.update_representative_spectrum()

    def _on_plot_press(self, event):
        """Handle manual peak clicks or start ROI dragging."""
        if event.inaxes is not self.spectrum_axes:
            return

        if event.xdata is None:
            return

        if self.manual_peak_selection_active:
            self.peak_clicked.emit(
                float(event.xdata)
            )

            self.manual_peak_selection_active = False
            return

        if not self.roi_visible:
            return

        if (
            self.roi_start is None
            or self.roi_end is None
        ):
            return

        roi_width = max(
            self.roi_end - self.roi_start,
            np.finfo(float).eps,
        )

        tolerance = 0.02 * roi_width

        if abs(
            event.xdata - self.roi_start
        ) <= tolerance:
            self._active_drag_handle = "left"

        elif abs(
            event.xdata - self.roi_end
        ) <= tolerance:
            self._active_drag_handle = "right"

    def _on_plot_motion(self, event):
        """Move the active ROI boundary while dragging."""
        if self._active_drag_handle is None:
            return

        if event.inaxes is not self.spectrum_axes:
            return

        if event.xdata is None:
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

        self.update_representative_spectrum()

        self.roi_changed.emit(
            self.roi_start,
            self.roi_end,
        )

    def _on_plot_release(self, event):
        """Stop dragging an ROI boundary."""
        self._active_drag_handle = None

    def apply_axis_calibration(
        self,
        calibration_map,
        selected_reference_peak_id: int | None = None,
        known_reference_position: float | None = None,
    ):
        """Calibrate the preview X axis and existing peak positions.

        Calibration is always calculated from the stored raw axis,
        so repeated application does not accumulate offsets.
        """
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
            row >= calibration_map.offset.shape[0]
            or column >= calibration_map.offset.shape[1]
        ):
            return

        if calibration_map.status[row, column] != "valid":
            return

        offset = float(
            calibration_map.offset[
                row,
                column,
            ]
        )

        if not np.isfinite(offset):
            return

        # Always calibrate from the original raw preview axis.
        self.current_spectral_axis = (
            self.raw_spectral_axis + offset
        )

        # Peak positions are calibrated from their stored raw positions.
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

        # The selected calibration reference must land exactly on the
        # user-entered known position. Its refined calibration center may
        # differ slightly from the table's originally detected position.
        if (
            selected_reference_peak_id is not None
            and known_reference_position is not None
        ):
            for peak in self.detected_peaks:
                if peak.peak_id == selected_reference_peak_id:
                    peak.x_position = float(
                        known_reference_position
                    )
                    break

        self.update_representative_spectrum()
    
    def undo_axis_calibration(self):
        """Restore the preview axis and peak positions to raw values."""
        if self.raw_spectral_axis is None:
            return

        self.current_spectral_axis = (
            self.raw_spectral_axis.copy()
        )

        for peak in self.detected_peaks:
            if hasattr(
                peak,
                "raw_x_position",
            ):
                peak.x_position = float(
                    peak.raw_x_position
                )

        self.update_representative_spectrum()

    def set_detected_peaks(
        self,
        peaks: list[SpectralPeakCandidate],
    ):
        """Store and display detected peak markers."""
        self.detected_peaks = list(
            peaks
        )

        self.update_representative_spectrum()

    def _draw_peak_artists(self):
        """Draw approved peak markers and labels."""
        if not self.detected_peaks:
            return

        for peak in self.detected_peaks:
            if not peak.approved:
                continue

            color = (
                "#2a9d8f"
                if peak.manually_added
                else "#0077b6"
            )

            self.spectrum_axes.axvline(
                peak.x_position,
                color=color,
                linewidth=1.2,
                linestyle="--",
            )

            self.spectrum_axes.plot(
                peak.x_position,
                peak.y_position,
                marker="o",
                markersize=5,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="None",
            )

            self.spectrum_axes.annotate(
                f"Peak {peak.peak_id}",
                xy=(
                    peak.x_position,
                    peak.y_position,
                ),
                xytext=(
                    4,
                    6,
                ),
                textcoords="offset points",
                color=color,
                fontsize=8,
                rotation=90,
                va="bottom",
                ha="left",
            )

    def start_manual_peak_selection(self):
        """Enable click-to-add mode on the spectrum."""
        self.manual_peak_selection_active = True

    def clear_detected_peaks(self):
        """Clear detected peak candidates."""
        self.detected_peaks = []
        self.update_representative_spectrum()

    def clear_preview(self):
        """Clear the spectrum, grid, ROI, and peak state."""
        self.current_metadata = None
        self.current_spectral_axis = None
        self.raw_spectral_axis = None
        self.current_spectra = None

        self.selected_pixel = None
        self.representative_mode = "median"

        self.roi_start = None
        self.roi_end = None
        self.roi_visible = False
        self._active_drag_handle = None

        self.detected_peaks = []
        self.manual_peak_selection_active = False

        self.spectrum_axes.clear()

        self.spectrum_axes.set_title(
            "Import a valid dataset to preview a spectrum"
        )

        self.spectrum_axes.set_xlabel("")
        self.spectrum_axes.set_ylabel("")
        self.spectrum_axes.grid(False)

        self.grid_canvas.clear_grid()

        self.canvas.draw_idle()