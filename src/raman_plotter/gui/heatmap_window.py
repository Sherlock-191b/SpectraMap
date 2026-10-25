import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QScrollArea,
    QSplitter,
    QWidget,
)

from ..export.csv_exporter import (
    export_complete_csv,
)
from ..export.image_exporter import (
    export_figure,
)
from .dialogs import (
    show_save_csv_dialog,
)
from .heatmap_canvas import (
    HeatmapCanvas,
)
from .heatmap_controls import (
    HeatmapControls,
)


class HeatmapWindow(QMainWindow):
    """Coordinate Window 2 controls, rendering, interaction, and export."""

    def __init__(
        self,
        application_dataset,
        parent=None,
    ):
        super().__init__(parent)

        self.application_dataset = application_dataset
        self.plot_settings = None
        self.pixel_window = None

        self.setWindowTitle("Heat-map editor")
        self._create_ui()

    @property
    def dataset(self):
        return self.application_dataset

    def _create_ui(self):
        self.controls = HeatmapControls()

        self.plot_settings = (
            self.controls.collect_plot_settings()
        )

        metadata = (
            self.application_dataset
            .spectral_dataset
            .metadata
        )

        self.controls.settings.scalebar.unit = (
            metadata.scan_unit
        )

        maximum_length = max(
            float(metadata.scan_width),
            float(metadata.scan_height),
        )

        self.controls.scalebar_length.setMaximum(
            maximum_length
        )
        self.controls.scalebar_length.setSuffix(
            f" {metadata.scan_unit}"
        )

        if self.controls.scalebar_auto_label.isChecked():
            self.controls.scalebar_label_edit.setText(
                f"{self.controls.scalebar_length.value():g} "
                f"{metadata.scan_unit}"
            )

        self.canvas = HeatmapCanvas(
            self.application_dataset,
            self.plot_settings,
        )

        self.controls.plot_settings_changed.connect(
            self.on_plot_settings_changed
        )
        self.controls.property_changed.connect(
            self.on_property_changed
        )
        self.controls.selected_peak_changed.connect(
            self.on_selected_peak_changed
        )
        self.controls.reset_view_requested.connect(
            self.on_reset_view_requested
        )
        self.controls.save_image_requested.connect(
            self.on_save_image_requested
        )
        self.controls.export_csv_requested.connect(
            self.on_export_csv_requested
        )

        self.canvas.pixel_selected.connect(
            self.on_pixel_selected
        )
        self.canvas.pixel_context_menu_requested.connect(
            self.on_pixel_context_menu_requested
        )

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(self.controls)

        splitter = QSplitter()
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)

        if self.application_dataset.is_calibrated:
            data_source = (
                "Calibrated spectral data"
            )
        else:
            data_source = "Raw spectral data"

        status = QLabel(
            f"Ready — {data_source}"
        )

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(splitter)

        self.setCentralWidget(central)

        self.statusBar().addWidget(status)
        self._status_label = status

    def _ensure_mask_array(self) -> np.ndarray:
        """Create or return the current target-analysis mask array."""
        masked_pixels = getattr(
            self.application_dataset,
            "masked_pixels",
            None,
        )

        metadata = (
            self.application_dataset
            .spectral_dataset
            .metadata
        )

        expected_shape = (
            metadata.size_y,
            metadata.size_x,
        )

        if (
            masked_pixels is None
            or np.asarray(masked_pixels).shape
            != expected_shape
        ):
            masked_pixels = np.zeros(
                expected_shape,
                dtype=bool,
            )

            self.application_dataset.masked_pixels = (
                masked_pixels
            )

        return self.application_dataset.masked_pixels

    def _is_pixel_masked(
        self,
        row: int,
        column: int,
    ) -> bool:
        """Return whether one pixel is masked."""
        masked_pixels = getattr(
            self.application_dataset,
            "masked_pixels",
            None,
        )

        if masked_pixels is None:
            return False

        try:
            return bool(
                masked_pixels[row, column]
            )
        except (IndexError, TypeError):
            return False

    def _set_pixel_mask(
        self,
        row: int,
        column: int,
        masked: bool,
    ):
        """Set one pixel's mask state and refresh the map."""
        masked_pixels = self._ensure_mask_array()
        masked_pixels[row, column] = bool(masked)

        self.canvas.render()

        state = (
            "masked" if masked else "unmasked"
        )

        self.statusBar().showMessage(
            f"Pixel row {row}, column {column} "
            f"{state}."
        )

    def on_pixel_context_menu_requested(
        self,
        row: int,
        column: int,
    ):
        """Show the right-click review and masking menu."""
        menu = QMenu(self)

        show_spectrum_action = menu.addAction(
            "Show pixel spectrum…"
        )

        refit_action = menu.addAction(
            "Refit this pixel…"
        )

        menu.addSeparator()

        if self._is_pixel_masked(row, column):
            mask_action = menu.addAction(
                "Unmask pixel"
            )
        else:
            mask_action = menu.addAction(
                "Mask pixel"
            )

        restore_action = menu.addAction(
            "Restore automatic fit…"
        )

        menu.addSeparator()

        details_action = menu.addAction(
            "Show fit/review details…"
        )

        selected_action = menu.exec(
            QCursor.pos()
        )

        if selected_action is None:
            return

        if selected_action is show_spectrum_action:
            self._show_pixel_spectrum(row, column)

        elif selected_action is refit_action:
            self._show_pixel_spectrum(row, column)

        elif selected_action is mask_action:
            self._set_pixel_mask(
                row,
                column,
                not self._is_pixel_masked(
                    row, column
                ),
            )

        elif selected_action is restore_action:
            self._set_pixel_mask(row, column, False)

        elif selected_action is details_action:
            self._show_fit_review_details(
                row, column
            )

    def _show_pixel_spectrum(
        self,
        row: int,
        column: int,
    ):
        """Open Window 3 for one selected pixel."""
        pixel_selection = (
            self.canvas.get_pixel_selection(
                row,
                column,
            )
        )

        self.on_pixel_selected(pixel_selection)

    def _show_fit_review_details(
        self,
        row: int,
        column: int,
    ):
        """Display the current automatic fit and mask state."""
        fit_map = (
            self.canvas.get_selected_fit_result_map()
        )

        fit_status = str(
            fit_map.fit_status[row, column]
        )

        masked = self._is_pixel_masked(
            row, column
        )

        mask_state = (
            "masked" if masked else "not masked"
        )

        error_message = ""

        try:
            error_message = str(
                fit_map.error_message[row, column]
            )
        except (AttributeError, IndexError, TypeError):
            error_message = ""

        details = (
            f"Pixel row {row}, column {column}; "
            f"fit status: {fit_status}; "
            f"mask: {mask_state}."
        )

        if error_message:
            details += f" Details: {error_message}"

        self.statusBar().showMessage(details)

    def on_reset_view_requested(self):
        """Restore the heat map to its original full extent."""
        self.canvas.reset_view()

    def _property_title(self, property_name: str) -> str:
        """Return a clear map title for a fitted property."""
        titles = {
            "peak_position": "Peak Position",
            "peak_amplitude": "Peak Amplitude",
            "peak_intensity": "Peak Intensity",
            "fwhm": "FWHM",
            "peak_area": "Peak Area",
            "fit_residual": "Fit Residual",
            "r_squared": "R²",
        }

        return titles.get(
            property_name,
            property_name.replace("_", " ").title(),
        )

    def on_property_changed(self, property_name: str):
        """Update the selected map property and redraw."""
        self.plot_settings.quantity = property_name
        self.canvas.render()

    def on_selected_peak_changed(
        self,
        selected_peak_index: int,
    ):
        """Update the selected fitted peak and redraw the heat map."""
        self.plot_settings.selected_peak_index = (
            selected_peak_index
        )

        self.canvas.plot_settings = (
            self.plot_settings
        )

        self.canvas.render()

    def on_plot_settings_changed(self, settings):
        """Apply changed display settings and redraw the preview."""
        self.plot_settings = settings
        self.canvas.plot_settings = settings
        self.canvas.render()

    def on_pixel_selected(self, pixel_selection):
        """Open Window 3 for the selected pixel."""
        print(
            "Opening Window 3 for pixel:",
            pixel_selection.row_index,
            pixel_selection.column_index,
        )

        from .pixel_window import (
            PixelWindow,
        )

        calibrated_dataset = (
            self.application_dataset.calibrated_dataset
        )

        if (
            self.application_dataset.is_calibrated
            and calibrated_dataset is not None
        ):
            spectral_axis = (
                calibrated_dataset.calibrated_axes[
                    pixel_selection.row_index,
                    pixel_selection.column_index,
                    :,
                ]
            )
        else:
            spectral_axis = (
                self.application_dataset
                .spectral_dataset
                .spectral_axis
            )

        self.update_status_bar(pixel_selection)

        self.pixel_window = PixelWindow(
            pixel_selection,
            spectral_axis,
            application_dataset=(
                self.application_dataset
            ),
            parent=self,
        )

        self.pixel_window.show()
        self.pixel_window.raise_()
        self.pixel_window.activateWindow()

    def on_save_image_requested(self):
        """Save the current figure through the standard image dialog."""
        dpi = int(
            self.controls.dpi_combo.currentText()
        )

        export_figure(
            self.canvas.figure,
            self,
            dpi=dpi,
        )

    def on_export_csv_requested(self):
        """Save complete fitted data through a standard CSV dialog."""
        path = show_save_csv_dialog(self)

        if path:
            export_complete_csv(
                path,
                self.application_dataset,
            )

    def update_status_bar(self, pixel_selection):
        """Display selected-pixel coordinates, fit status, and data source."""
        if self.application_dataset.is_calibrated:
            data_source = (
                "Calibrated spectral data"
            )
        else:
            data_source = "Raw spectral data"

        masked = self._is_pixel_masked(
            pixel_selection.row_index,
            pixel_selection.column_index,
        )

        mask_state = (
            "; masked" if masked else ""
        )

        self._status_label.setText(
            f"x={pixel_selection.x_position:.3f}, "
            f"y={pixel_selection.y_position:.3f}; "
            f"status="
            f"{pixel_selection.fit_result.fit_status}; "
            f"{data_source}{mask_state}"
        )