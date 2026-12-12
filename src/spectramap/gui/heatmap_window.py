# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QGroupBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QMenu,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..export.csv_exporter import (
    export_complete_csv,
    export_multi_peak_csv,
)
from ..export.image_exporter import (
    export_figure,
)
from .dialogs import (
    show_error_dialog,
    show_save_csv_dialog,
)
from .heatmap_canvas import (
    HeatmapCanvas,
)
from ..core.constants import OVERLAY_MODE_PIXELS
from ..core.overlay_selection import OverlaySelection
from .heatmap_controls import (
    HeatmapControls,
)
from .heatmap_overlay_adapter import HeatmapOverlayAdapter
from .overlay_window import OverlayWindow
from .quality_filter_panel import (
    QualityFilterPanel,
)
from .overlay_fits import make_fit_provider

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
        self.overlay_selection = OverlaySelection()
        self.overlay_window = None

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
        self.plot_settings.minimum_r_squared = 0.9
        self.plot_settings.show_valid_only = False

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
        self.controls.rotate_requested.connect(
            self.canvas.rotate_clockwise
        )
        self.controls.flip_horizontal_requested.connect(
            self.canvas.flip_horizontally
        )
        self.controls.flip_vertical_requested.connect(
            self.canvas.flip_vertically
        )
        self.controls.reset_orientation_requested.connect(
            self.canvas.reset_orientation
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

        self.fit_review_button = QPushButton(
            "Review and refit flagged pixels..."
        )
        self.fit_review_button.clicked.connect(self.open_fit_review)

        self.overlay_button = QPushButton("Overlay spectra...")
        self.overlay_button.setToolTip(
            "Plot several pixel spectra together. "
            "Right-click a pixel to add it."
        )
        self.overlay_button.clicked.connect(self.open_overlay_window)

        self.quality_panel = QualityFilterPanel(self.plot_settings)

        self.quality_panel.detection_limit_changed.connect(
            self.on_detection_limit_changed
        )
        self.quality_panel.minimum_r_squared_changed.connect(
            self.on_minimum_r_squared_changed
        )
        self.quality_panel.valid_only_changed.connect(
            self.on_valid_only_toggled
        )
        self.canvas.visibility_changed.connect(
            self.quality_panel.set_summary
        )

        detection_values = getattr(
            self.canvas.get_selected_fit_result_map(),
            "detection_p_value",
            None,
        )

        self.quality_panel.set_detection_available(
            detection_values is not None
            and bool(np.any(np.isfinite(detection_values)))
        )
        self.quality_panel.set_summary(
            self.canvas.visibility_summary
        )

        self.labeling_group = QGroupBox("Component labeling")
        labeling_layout = QVBoxLayout(self.labeling_group)
        labeling_layout.setContentsMargins(6, 4, 6, 4)
        labeling_layout.setSpacing(4)

        self.labeling_combo = QComboBox()
        self.labeling_combo.addItem(
            "Closest to representative fit",
            "track",
        )
        self.labeling_combo.addItem(
            "Left to right",
            "left_to_right",
        )
        self.labeling_combo.setToolTip(
            "How interchangeable components (same model, nothing "
            "fixed) are labelled Peak 1, Peak 2, ... in every pixel."
        )

        labeled_maps = list(
            getattr(
                self.application_dataset,
                "peak_result_maps",
                None,
            )
            or []
        )
        used_labeling = (
            getattr(labeled_maps[0], "component_labeling", None)
            if labeled_maps
            else None
        )
        saved_labeling = str(
            used_labeling
            or (self.application_dataset.fit_settings or {}).get(
                "component_labeling",
                "track",
            )
        )

        if self.application_dataset.fit_settings is None:
            self.application_dataset.fit_settings = {}

        self.application_dataset.fit_settings[
            "component_labeling"
        ] = saved_labeling

        saved_index = self.labeling_combo.findData(saved_labeling)

        if saved_index >= 0:
            self.labeling_combo.setCurrentIndex(saved_index)

        self.apply_labeling_button = QPushButton(
            "Apply to current map"
        )
        self.apply_labeling_button.setToolTip(
            "Relabel pixels already fitted, without refitting."
        )

        labeling_layout.addWidget(self.labeling_combo)
        labeling_layout.addWidget(self.apply_labeling_button)

        self.labeling_combo.currentIndexChanged.connect(
            self.on_labeling_changed
        )
        self.apply_labeling_button.clicked.connect(
            self.on_apply_labeling_requested
        )
        self.labeling_group.setVisible(
            self._is_deconvolution_map()
        )

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        left_layout.addWidget(self.fit_review_button)
        left_layout.addWidget(self.overlay_button)
        left_layout.addWidget(self.quality_panel)
        left_layout.addWidget(self.labeling_group)
        left_layout.addWidget(left_scroll, 1)

        splitter = QSplitter()
        splitter.addWidget(left_panel)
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

        self.canvas.request_render()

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

        overlay_action = menu.addAction(
            "Remove from overlay plot"
            if self.overlay_selection.index_of(row, column) is not None
            else "Add to overlay plot"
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

        elif selected_action is overlay_action:
            self._toggle_overlay_pixel(row, column)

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
        self.canvas.plot_settings = self.plot_settings
        self.canvas.render()

        if self.pixel_window is not None:
            try:
                previous = self.pixel_window.pixel_selection

                self.pixel_window.refresh(
                    self.canvas.get_pixel_selection(
                        previous.row_index,
                        previous.column_index,
                    )
                )
            except (AttributeError, RuntimeError):
                pass

    def on_plot_settings_changed(self, settings):
        """Apply changed display settings and redraw the preview."""
        self.plot_settings = settings
        self.canvas.plot_settings = settings
        self.canvas.render()

    def _is_deconvolution_map(self) -> bool:
        """Return True when the displayed maps come from deconvolution."""
        maps = list(
            getattr(
                self.application_dataset,
                "peak_result_maps",
                None,
            )
            or []
        )

        return bool(maps) and bool(
            getattr(maps[0], "components", None)
        )

    def _labeling_mode(self) -> str:
        """Return the selected component-labeling rule."""
        return str(self.labeling_combo.currentData() or "track")

    def on_labeling_changed(self, *_):
        """Remember the rule for new fits, Window 3 and batch refits."""
        if self.application_dataset.fit_settings is None:
            self.application_dataset.fit_settings = {}

        self.application_dataset.fit_settings[
            "component_labeling"
        ] = self._labeling_mode()

        self.statusBar().showMessage(
            "Labeling rule saved for new fits and refits. "
            "Press 'Apply to current map' to relabel existing pixels."
        )

    def on_apply_labeling_requested(self):
        """Relabel the current deconvolution map without refitting."""
        from ..analysis.two_d_deconvolution import (
            repair_component_labels,
        )

        maps = list(
            getattr(
                self.application_dataset,
                "peak_result_maps",
                None,
            )
            or []
        )

        changed = repair_component_labels(
            maps,
            self._labeling_mode(),
        )

        self.canvas.render()

        if self.pixel_window is not None:
            try:
                previous = self.pixel_window.pixel_selection

                self.pixel_window.refresh(
                    self.canvas.get_pixel_selection(
                        previous.row_index,
                        previous.column_index,
                    )
                )
            except (AttributeError, RuntimeError):
                pass

        self.statusBar().showMessage(
            f"Component labels corrected in {changed} pixel(s)."
        )

    def on_detection_limit_changed(self, q_limit: float):
        """Apply the detection-confidence slider without refitting."""
        self.plot_settings.detection_q_limit = float(q_limit)
        self.canvas.plot_settings = self.plot_settings
        self.canvas.request_render()

    def on_minimum_r_squared_changed(self, value: float):
        """Apply the minimum-R² slider without refitting."""
        self.plot_settings.minimum_r_squared = float(value)
        self.canvas.plot_settings = self.plot_settings
        self.canvas.request_render()

    def on_valid_only_toggled(self, checked: bool):
        """Show only pixels that passed both status and R² checks."""
        self.plot_settings.show_valid_only = bool(checked)
        self.canvas.plot_settings = self.plot_settings
        self.canvas.render()

    def on_pixel_selected(self, pixel_selection):
        """Open Window 3 for the selected pixel."""
        from .pixel_window import (
            PixelWindow,
        )

        if self.pixel_window is not None:
            try:
                self.pixel_window.close()
                self.pixel_window.deleteLater()
            except RuntimeError:
                pass

            self.pixel_window = None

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
        self.canvas.flush_pending_render()

        dpi = int(
            self.controls.dpi_combo.currentText()
        )

        try:
            export_figure(self.canvas.figure, self, dpi=dpi)
        except Exception as exc:
            show_error_dialog(self, "Image export failed", str(exc))

    def on_export_csv_requested(self):
        """Save complete fitted data through a standard CSV dialog."""
        self.canvas.flush_pending_render()
        path = show_save_csv_dialog(self)

        if path:
            try:
                if len(self.application_dataset.peak_result_maps) > 1:
                    export_multi_peak_csv(path, self.application_dataset)
                else:
                    export_complete_csv(path, self.application_dataset)
            except Exception as exc:
                show_error_dialog(self, "CSV export failed", str(exc))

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

        self._status_label.setTextFormat(
            Qt.TextFormat.PlainText
        )

        self._status_label.setText(
            f"x={pixel_selection.x_position:.3f}, "
            f"y={pixel_selection.y_position:.3f}; "
            f"status="
            f"{pixel_selection.fit_result.fit_status}; "
            f"{data_source}{mask_state}"
        )

    def set_deconvolution_summary(self, result_map):
        """Show valid, skipped, and failed deconvolution counts."""
        statuses = np.asarray(
            result_map.fit_status,
            dtype=object,
        )

        valid_count = int(
            np.count_nonzero(statuses == "valid")
        )
        skipped_count = int(
            np.count_nonzero(statuses == "skipped")
        )
        no_peak_count = int(
            np.count_nonzero(statuses == "no_peak")
        )
        failed_count = int(
            np.count_nonzero(statuses == "failed")
        )
        unprocessed_count = int(
            np.count_nonzero(
                statuses == "not_processed"
            )
        )

        summary = (
            f"<span style='color:#2a9d8f;'>"
            f"&#9679; {valid_count} valid</span> "
            f"<span style='color:#6c757d;'>"
            f"&#9679; {no_peak_count} no peak</span> "
            f"<span style='color:#6c757d;'>"
            f"&#9679; {skipped_count} skipped</span> "
            f"<span style='color:#d00000;'>"
            f"&#9679; {failed_count} failed</span>"
        )

        if unprocessed_count > 0:
            summary = (
                f"{summary} "
                f"<span style='color:#495057;'>"
                f"&#9679; {unprocessed_count} not processed"
                f"</span>"
            )

        if getattr(
            result_map,
            "is_quick_validation",
            False,
        ):
            summary = (
                f"<span style='color:#bb6b00;'>"
                f"PARTIAL — </span>{summary}"
            )

        self._status_label.setText(summary)
        self._status_label.setTextFormat(
            Qt.TextFormat.RichText
        )

    def _overlay_labels(self) -> tuple[str, str]:
        """Return default X and Y labels for the overlay plot."""
        metadata = (
            self.application_dataset
            .spectral_dataset
            .metadata
        )

        axis_unit = str(
            getattr(metadata, "x_axis_unit", "") or ""
        ).strip()
        data_unit = str(
            getattr(metadata, "data_unit", "") or ""
        ).strip()

        if axis_unit.lower().replace(" ", "") in {
            "cm-1",
            "1/cm",
            "cm^-1",
            "cm\u207b\u00b9",
        }:
            x_label = "Raman Shift (cm\u207b\u00b9)"
        elif axis_unit:
            x_label = f"Spectral axis ({axis_unit})"
        else:
            x_label = "X"

        y_label = (
            f"Intensity ({data_unit})"
            if data_unit
            else "Intensity (a.u.)"
        )

        return x_label, y_label

    def _overlay_spectrum(self, row: int, column: int):
        """Return (spectral axis, intensities) for one pixel."""
        dataset = self.application_dataset.spectral_dataset
        calibrated = self.application_dataset.calibrated_dataset

        if (
            self.application_dataset.is_calibrated
            and calibrated is not None
        ):
            x_values = calibrated.calibrated_axes[row, column, :]
        else:
            x_values = dataset.spectral_axis

        return (
            np.asarray(x_values, dtype=float),
            np.asarray(dataset.spectra[row, column, :], dtype=float),
        )

    def _overlay_range(self, row: int, column: int):
        """Return the (low, high) fit window used for one pixel, or None."""
        fit_map = self.canvas.get_selected_fit_result_map()

        try:
            low = float(fit_map.fit_minimum[row, column])
            high = float(fit_map.fit_maximum[row, column])
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

        if not (np.isfinite(low) and np.isfinite(high) and high > low):
            return None

        return low, high

    def open_overlay_window(self):
        """Open (or refresh) the overlay plot window."""
        if self.overlay_window is not None:
            self.overlay_window.reload()
            self.overlay_window.show()
            self.overlay_window.raise_()
            self.overlay_window.activateWindow()
            return

        x_label, y_label = self._overlay_labels()

        window = OverlayWindow(
            self.overlay_selection,
            self._overlay_spectrum,
            x_label=x_label,
            y_label=y_label,
            picker_adapter=HeatmapOverlayAdapter(self.canvas),
            range_provider=self._overlay_range,
            fit_provider=make_fit_provider(self.application_dataset),
            parent=self,
        )

        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.destroyed.connect(self._on_overlay_closed)

        self.overlay_window = window

        window.show()
        window.raise_()
        window.activateWindow()

    def _on_overlay_closed(self, *_):
        self.overlay_window = None

    def _toggle_overlay_pixel(self, row: int, column: int):
        """Add a pixel to the overlay list, or remove it."""
        if self.overlay_selection.mode != OVERLAY_MODE_PIXELS:
            self.statusBar().showMessage(
                "The overlay is in line mode. Switch it to single "
                "pixels to add one pixel."
            )
            return

        x_position, y_position = self.canvas.geometry.pixel_center(
            row,
            column,
        )

        added = self.overlay_selection.toggle_pixel(
            row,
            column,
            x_position,
            y_position,
        )

        self.statusBar().showMessage(
            f"Pixel row {row}, column {column} "
            f"{'added to' if added else 'removed from'} the overlay."
        )

        self.open_overlay_window()

    def open_fit_review(self):
        """Open the batch review and refit dialog."""
        from .fit_review_dialog import FitReviewDialog

        dialog = getattr(self, "_fit_review_dialog", None)

        if dialog is None:
            dialog = FitReviewDialog(self)
            self._fit_review_dialog = dialog
        else:
            dialog.refresh_counts()

        dialog.show()
        dialog.raise_()
        dialog.activateWindow()