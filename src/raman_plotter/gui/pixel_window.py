
import csv
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QFileDialog,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .pixel_plot_canvas import PixelPlotCanvas
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..export.image_exporter import export_figure


class PixelWindow(QMainWindow):
    """Display the raw spectrum, fit, residual, and parameters for one pixel."""

    def __init__(
        self,
        pixel_selection,
        spectral_axis=None,
        application_dataset=None,
        parent=None,
    ):
        super().__init__(parent)

        self.pixel_selection = pixel_selection

        self.application_dataset = (
            application_dataset
        )
        if spectral_axis is None:
            spectral_axis = getattr(pixel_selection, "spectral_axis", None)
        if spectral_axis is None:
            raise ValueError("PixelWindow requires the spectral axis")
        self.spectral_axis = spectral_axis
        self.setWindowTitle("Selected pixel spectrum")
        self.resize(1180, 700)
        self._create_ui()
        self.refresh(pixel_selection)

    def _create_ui(self):
        self.canvas = PixelPlotCanvas(self.spectral_axis, parent=self)
        self.save_full_button = QPushButton(
            "Save Full Spectrum..."
        )

        self.save_zoom_button = QPushButton(
            "Save Zoomed Spectrum..."
        )

        self.save_residual_button = QPushButton(
            "Save Residual Spectrum..."
        )

        self.export_zoom_csv_button = QPushButton(
            "Export Zoomed Spectrum CSV..."
        )

        self.export_full_csv_button = QPushButton(
            "Export Full Spectrum CSV..."
        )

        self.save_full_button.clicked.connect(
            lambda: self.save_subplot_image(0)
        )

        self.save_zoom_button.clicked.connect(
            lambda: self.save_subplot_image(1)
        )

        self.save_residual_button.clicked.connect(
            lambda: self.save_subplot_image(2)
        )

        self.export_zoom_csv_button.clicked.connect(
            self.export_zoomed_spectrum_csv
        )

        self.export_full_csv_button.clicked.connect(
            self.export_full_spectrum_csv
        )

        self.info_label = QLabel()
        self.status_label = QLabel()
        self.parameters_table = QTableWidget(0, 2)
        self.parameters_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.parameters_table.horizontalHeader().setStretchLastSection(True)
        self.parameters_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectItems
        )

        self.parameters_table.setSelectionMode(
            QTableWidget.SelectionMode.ExtendedSelection
        )

        self.copy_table_shortcut = QShortcut(
            QKeySequence.StandardKey.Copy,
            self.parameters_table,
        )

        self.copy_table_shortcut.activated.connect(
            self.copy_selected_parameters
        )
        info_group = QGroupBox("Pixel information")
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(self.info_label)
        info_layout.addWidget(self.status_label)
        fit_group = QGroupBox("Fitted parameters")
        fit_layout = QVBoxLayout(fit_group)
        fit_layout.addWidget(self.parameters_table)
        right = QWidget()

        right.setMinimumWidth(
            380
        )

        right_layout = QVBoxLayout(right)
        right_layout.addWidget(info_group)
        right_layout.addWidget(fit_group)
        plot_container = QWidget()

        plot_layout = QVBoxLayout(
            plot_container
        )

        plot_layout.addWidget(
            self.canvas
        )

        plot_layout.addWidget(
            self.save_full_button
        )

        plot_layout.addWidget(
            self.save_zoom_button
        )

        plot_layout.addWidget(
            self.save_residual_button
        )

        plot_layout.addWidget(
            self.export_zoom_csv_button
        )

        plot_layout.addWidget(
            self.export_full_csv_button
        )

        splitter = QSplitter(Qt.Horizontal)

        splitter.addWidget(
            plot_container
        )

        splitter.addWidget(
            right
        )
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        splitter.setSizes(
            [
                720,
                430,
            ]
        )
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(splitter)
        self.setCentralWidget(central)

    def copy_selected_parameters(self):
        """Copy selected table rows as tab-separated text."""
        selected_items = (
            self.parameters_table.selectedItems()
        )

        if not selected_items:
            return

        selected_rows = sorted(
            {
                item.row()
                for item in selected_items
            }
        )

        copied_rows = []

        for row in selected_rows:
            parameter_item = (
                self.parameters_table.item(
                    row,
                    0,
                )
            )

            value_item = (
                self.parameters_table.item(
                    row,
                    1,
                )
            )

            parameter_text = (
                parameter_item.text()
                if parameter_item is not None
                else ""
            )

            value_text = (
                value_item.text()
                if value_item is not None
                else ""
            )

            copied_rows.append(
                f"{parameter_text}\t{value_text}"
            )

        QApplication.clipboard().setText(
            "\n".join(copied_rows)
        )

    def save_subplot_image(self, axes_index: int):
        """Save one Window 3 subplot through the normal save dialog."""
        source_axes = self.canvas.axes[
            axes_index
        ]

        export_figure_object = Figure(
            figsize=(7, 4),
            layout="tight",
        )

        FigureCanvasQTAgg(
            export_figure_object
        )

        export_axes = export_figure_object.add_subplot(
            111
        )

        for line in source_axes.lines:
            export_axes.plot(
                line.get_xdata(),
                line.get_ydata(),
                color=line.get_color(),
                linestyle=line.get_linestyle(),
                linewidth=line.get_linewidth(),
                marker=line.get_marker(),
                markersize=line.get_markersize(),
                label=line.get_label(),
            )

        export_axes.set_xlim(
            source_axes.get_xlim()
        )

        export_axes.set_ylim(
            source_axes.get_ylim()
        )

        export_axes.set_title(
            source_axes.get_title(),
            fontweight="bold",
        )

        export_axes.set_xlabel("")
        export_axes.set_ylabel("")

        for tick_label in (
            export_axes.get_xticklabels()
            + export_axes.get_yticklabels()
        ):
            tick_label.set_fontweight(
                "bold"
            )

        handles, labels = (
            export_axes.get_legend_handles_labels()
        )

        if handles:
            export_axes.legend(
                loc="best",
                frameon=False,
            )

        export_figure(
            export_figure_object,
            self,
            dpi=300,
        )

    def export_zoomed_spectrum_csv(self):
        """Export the selected pixel's local zoomed spectrum to CSV."""
        if self.application_dataset is None:
            raise RuntimeError(
                "Application metadata is unavailable "
                "for spectrum export"
            )

        pixel = self.pixel_selection
        fit_result = pixel.fit_result

        x_values = np.asarray(
            self.spectral_axis,
            dtype=float,
        )

        raw_values = np.asarray(
            pixel.raw_spectrum,
            dtype=float,
        )

        fitted_values = fit_result.fitted_curve

        if fitted_values is None:
            fitted_values = np.full(
                raw_values.shape,
                np.nan,
                dtype=float,
            )

        else:
            fitted_values = np.asarray(
                fitted_values,
                dtype=float,
            )

        fit_minimum = fit_result.fit_minimum
        fit_maximum = fit_result.fit_maximum

        if (
            fit_minimum is None
            or fit_maximum is None
        ):
            if (
                fit_result.peak_position is None
                or fit_result.fwhm is None
            ):
                raise RuntimeError(
                    "No valid local fitting range is "
                    "available for this pixel"
                )

            fit_minimum = (
                fit_result.peak_position
                - 3.0 * fit_result.fwhm
            )

            fit_maximum = (
                fit_result.peak_position
                + 3.0 * fit_result.fwhm
            )

        zoom_mask = (
            (x_values >= float(fit_minimum))
            & (x_values <= float(fit_maximum))
        )

        zoom_x = x_values[
            zoom_mask
        ]

        zoom_raw = raw_values[
            zoom_mask
        ]

        zoom_fit = fitted_values[
            zoom_mask
        ]

        if zoom_x.size == 0:
            raise RuntimeError(
                "The selected zoomed spectrum "
                "contains no data points"
            )

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export zoomed spectrum CSV",
            (
                f"pixel_r{pixel.row_index}"
                f"_c{pixel.column_index}"
                "_zoomed_spectrum.csv"
            ),
            "CSV files (*.csv)",
        )

        if not output_path:
            return

        path = Path(output_path)

        if path.suffix.lower() != ".csv":
            path = path.with_suffix(
                ".csv"
            )

        application_dataset = (
            self.application_dataset
        )

        dataset = (
            application_dataset
            .spectral_dataset
        )

        metadata = dataset.metadata

        fit_settings = dict(
            application_dataset.fit_settings
            or {}
        )

        try:
            with path.open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as handle:
                metadata_lines = [
                    (
                        "# 2D Spectral Map Plotter zoomed"
                        "spectrum export"
                    ),
                    "#",
                    "# Input dataset metadata:",
                    f"# Scan size X: {metadata.size_x}",
                    f"# Scan size Y: {metadata.size_y}",
                    (
                        "# Spectral points per spectrum: "
                        f"{metadata.size_graph}"
                    ),
                    (
                        f"# Scan width: "
                        f"{metadata.scan_width} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        f"# Scan height: "
                        f"{metadata.scan_height} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        "# Spectral-axis unit: "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Intensity unit: "
                        f"{metadata.data_unit}"
                    ),
                    "#",
                    "# Selected pixel metadata:",
                    (
                        f"# Pixel row index: "
                        f"{pixel.row_index}"
                    ),
                    (
                        f"# Pixel column index: "
                        f"{pixel.column_index}"
                    ),
                    (
                        f"# Pixel X position: "
                        f"{pixel.x_position} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        f"# Pixel Y position: "
                        f"{pixel.y_position} "
                        f"{metadata.scan_unit}"
                    ),
                    "#",
                    "# Fitting metadata:",
                    (
                        f"# Peak fitting model: "
                        f"{application_dataset.fit_model_name}"
                    ),
                    (
                        "# Baseline type: "
                        f"{fit_settings.get('baseline_type', 'Unknown')}"
                    ),
                    (
                        f"# Fit status: "
                        f"{fit_result.fit_status}"
                    ),
                    (
                        f"# Detected peak position: "
                        f"{fit_result.detected_peak_position} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Fitted peak position: "
                        f"{fit_result.peak_position} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Fitted FWHM: "
                        f"{fit_result.fwhm} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Fit minimum: "
                        f"{fit_minimum} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Fit maximum: "
                        f"{fit_maximum} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# RMSE: "
                        f"{fit_result.fit_residual} "
                        f"{metadata.data_unit}"
                    ),
                    (
                        f"# R²: "
                        f"{fit_result.r_squared}"
                    ),
                    "#",
                    "# CSV columns:",
                    (
                        "# spectral_x: spectral coordinate in "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# raw_data: measured intensity in "
                        f"{metadata.data_unit}"
                    ),
                    (
                        "# fitted_curve: fitted intensity in "
                        f"{metadata.data_unit}"
                    ),
                ]

                for line in metadata_lines:
                    handle.write(
                        f"{line}\n"
                    )

                handle.write("\n\n\n")

                writer = csv.writer(
                    handle,
                    lineterminator="\n",
                )

                writer.writerow(
                    [
                        "spectral_x",
                        "raw_data",
                        "fitted_curve",
                    ]
                )

                for x_value, raw_value, fit_value in zip(
                    zoom_x,
                    zoom_raw,
                    zoom_fit,
                ):
                    fitted_output = (
                        ""
                        if not np.isfinite(
                            fit_value
                        )
                        else fit_value
                    )

                    writer.writerow(
                        [
                            x_value,
                            raw_value,
                            fitted_output,
                        ]
                    )

        except OSError as exc:
            raise OSError(
                f"Could not export zoomed spectrum "
                f"to {path}"
            ) from exc

    def export_full_spectrum_csv(self):
        """Export the complete selected-pixel spectrum and local fitted curve."""
        if self.application_dataset is None:
            raise RuntimeError(
                "Application metadata is unavailable "
                "for full-spectrum export"
            )

        pixel = self.pixel_selection
        fit_result = pixel.fit_result

        x_values = np.asarray(
            self.spectral_axis,
            dtype=float,
        )

        raw_values = np.asarray(
            pixel.raw_spectrum,
            dtype=float,
        )

        fitted_values = fit_result.fitted_curve

        if fitted_values is None:
            fitted_values = np.full(
                raw_values.shape,
                np.nan,
                dtype=float,
            )

        else:
            fitted_values = np.asarray(
                fitted_values,
                dtype=float,
            )

        if x_values.size != raw_values.size:
            raise RuntimeError(
                "Spectral X and raw-data arrays "
                "have different lengths"
            )

        if x_values.size != fitted_values.size:
            raise RuntimeError(
                "Spectral X and fitted-data arrays "
                "have different lengths"
            )

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export full spectrum CSV",
            (
                f"pixel_r{pixel.row_index}"
                f"_c{pixel.column_index}"
                "_full_spectrum.csv"
            ),
            "CSV files (*.csv)",
        )

        if not output_path:
            return

        path = Path(output_path)

        if path.suffix.lower() != ".csv":
            path = path.with_suffix(
                ".csv"
            )

        application_dataset = (
            self.application_dataset
        )

        dataset = (
            application_dataset
            .spectral_dataset
        )

        metadata = dataset.metadata

        fit_settings = dict(
            application_dataset.fit_settings
            or {}
        )

        fit_minimum = fit_result.fit_minimum
        fit_maximum = fit_result.fit_maximum

        try:
            with path.open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as handle:
                metadata_lines = [
                    (
                        "# 2D Spectral Map Plotter full "
                        "spectrum export"
                    ),
                    "#",
                    "# Input dataset metadata:",
                    (
                        f"# Scan size X: "
                        f"{metadata.size_x}"
                    ),
                    (
                        f"# Scan size Y: "
                        f"{metadata.size_y}"
                    ),
                    (
                        "# Spectral points per spectrum: "
                        f"{metadata.size_graph}"
                    ),
                    (
                        f"# Scan width: "
                        f"{metadata.scan_width} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        f"# Scan height: "
                        f"{metadata.scan_height} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        "# Scan origin X: "
                        f"{metadata.scan_origin_x}"
                    ),
                    (
                        "# Scan origin Y: "
                        f"{metadata.scan_origin_y}"
                    ),
                    (
                        "# Scan origin Z: "
                        f"{metadata.scan_origin_z}"
                    ),
                    (
                        "# Spectral-axis unit: "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        f"# Intensity unit: "
                        f"{metadata.data_unit}"
                    ),
                    "#",
                    "# Input source files:",
                    (
                        "# Source header file: "
                        f"{application_dataset.source_files.get('header', '')}"
                    ),
                    (
                        "# Source X-axis file: "
                        f"{application_dataset.source_files.get('x', '')}"
                    ),
                    (
                        "# Source Y-data file: "
                        f"{application_dataset.source_files.get('y', '')}"
                    ),
                    "#",
                    "# Selected pixel metadata:",
                    (
                        "# Pixel row index: "
                        f"{pixel.row_index}"
                    ),
                    (
                        "# Pixel column index: "
                        f"{pixel.column_index}"
                    ),
                    (
                        "# Pixel X position: "
                        f"{pixel.x_position} "
                        f"{metadata.scan_unit}"
                    ),
                    (
                        "# Pixel Y position: "
                        f"{pixel.y_position} "
                        f"{metadata.scan_unit}"
                    ),
                    "#",
                    "# Fitting metadata:",
                    (
                        "# Peak fitting model: "
                        f"{application_dataset.fit_model_name}"
                    ),
                    (
                        "# Baseline type: "
                        f"{fit_settings.get('baseline_type', 'Unknown')}"
                    ),
                    (
                        "# Fit status: "
                        f"{fit_result.fit_status}"
                    ),
                    (
                        "# Detected peak position: "
                        f"{fit_result.detected_peak_position} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# Fitted peak position: "
                        f"{fit_result.peak_position} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# Peak amplitude: "
                        f"{fit_result.peak_amplitude} "
                        f"{metadata.data_unit}"
                    ),
                    (
                        "# Peak intensity: "
                        f"{fit_result.peak_intensity} "
                        f"{metadata.data_unit}"
                    ),
                    (
                        "# Fitted FWHM: "
                        f"{fit_result.fwhm} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# Peak area: "
                        f"{fit_result.peak_area} "
                        f"{metadata.data_unit} × "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# Local fit minimum: "
                        f"{fit_minimum} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# Local fit maximum: "
                        f"{fit_maximum} "
                        f"{metadata.x_axis_unit}"
                    ),
                    (
                        "# RMSE: "
                        f"{fit_result.fit_residual} "
                        f"{metadata.data_unit}"
                    ),
                    (
                        "# R²: "
                        f"{fit_result.r_squared}"
                    ),
                    "#",
                    "# CSV columns:",
                    (
                        "# spectral_x: complete spectral "
                        f"axis in {metadata.x_axis_unit}"
                    ),
                    (
                        "# raw_data: measured intensity "
                        f"in {metadata.data_unit}"
                    ),
                    (
                        "# fitted_curve: local fitted "
                        f"intensity in {metadata.data_unit}; "
                        "blank outside the final local "
                        "fit region"
                    ),
                ]

                for line in metadata_lines:
                    handle.write(
                        f"{line}\n"
                    )

                handle.write("\n\n\n")

                writer = csv.writer(
                    handle,
                    lineterminator="\n",
                )

                writer.writerow(
                    [
                        "spectral_x",
                        "raw_data",
                        "fitted_curve",
                    ]
                )

                for x_value, raw_value, fit_value in zip(
                    x_values,
                    raw_values,
                    fitted_values,
                ):
                    fitted_output = (
                        ""
                        if not np.isfinite(
                            fit_value
                        )
                        else fit_value
                    )

                    writer.writerow(
                        [
                            x_value,
                            raw_value,
                            fitted_output,
                        ]
                    )

        except OSError as exc:
            raise OSError(
                f"Could not export full spectrum "
                f"to {path}"
            ) from exc

    def show_pixel_information(self, pixel_selection):
        """Display array indices, physical coordinates, and fit status."""
        self.info_label.setText(
            f"Row: {pixel_selection.row_index}<br>"
            f"Column: {pixel_selection.column_index}<br>"
            f"X: {pixel_selection.x_position:.6g}<br>"
            f"Y: {pixel_selection.y_position:.6g}"
        )
        self.status_label.setText(f"Fit status: {pixel_selection.fit_result.fit_status}")

    def show_fit_parameters(self, fit_result):
        """Populate the parameter table for a selected fit result."""
        rows = [
            ("Peak position", fit_result.peak_position),
            ("Peak amplitude", fit_result.peak_amplitude),
            ("Peak intensity", fit_result.peak_intensity),
            ("FWHM", fit_result.fwhm),
            ("Peak area", fit_result.peak_area),
            ("Fit residual", fit_result.fit_residual),
            ("R²", fit_result.r_squared),
        ]
        self.parameters_table.setRowCount(len(rows))
        for row, (name, value) in enumerate(rows):
            self.parameters_table.setItem(row, 0, QTableWidgetItem(name))
            display = "Unavailable" if value is None else f"{value:.8g}"
            self.parameters_table.setItem(row, 1, QTableWidgetItem(display))

    def show_no_peak_message(self, fit_status: str):
        """Show a clear message when no valid peak was detected."""
        self.status_label.setText(f"No valid peak detected for this pixel ({fit_status}).")

    def refresh(self, pixel_selection):
        """Refresh the plot and details for another selected pixel."""
        self.pixel_selection = pixel_selection
        self.canvas.plot_pixel(pixel_selection)
        self.show_pixel_information(pixel_selection)
        self.show_fit_parameters(pixel_selection.fit_result)
        if pixel_selection.fit_result.fit_status != "valid":
            self.show_no_peak_message(pixel_selection.fit_result.fit_status)