from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from dataclasses import replace
from matplotlib import rcParams

from .fill_style import (
    VIEW_COMPONENTS,
    VIEW_FIT,
    FillControls,
    draw_peak_fill,
    shows_components,
    shows_fit,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure

from ..analysis.fit_worker import (
    store_single_result,
)
from ..analysis.spectrum_fitter import (
    fit_single_spectrum,
)
from ..core.data_models import (
    PixelSelection,
    SingleFitResult,
)
from ..export.image_exporter import (
    export_figure,
)
from .pixel_plot_canvas import (
    PixelPlotCanvas,
)


class PixelWindow(QMainWindow):
    """Display selected-pixel ROI fit, zoom, residual, and parameters."""

    def __init__(
        self,
        pixel_selection,
        spectral_axis=None,
        application_dataset=None,
        parent=None,
    ):
        super().__init__(parent)

        self.pixel_selection = pixel_selection
        self.original_pixel_selection = pixel_selection
        self.trial_pixel_selection = None
        self._automatic_deconvolution_snapshot = None
        self._snapshot_pixel = None
        self._view_default_applied = False
        self._legend_visible = True
        self._component_visibility = {}
        self._component_visible = {}
        self.application_dataset = application_dataset

        if spectral_axis is None:
            spectral_axis = getattr(
                pixel_selection,
                "spectral_axis",
                None,
            )

        if spectral_axis is None:
            raise ValueError(
                "PixelWindow requires a spectral axis."
            )

        self.spectral_axis = np.asarray(
            spectral_axis,
            dtype=float,
        ).reshape(-1)

        self.setWindowTitle(
            "Selected pixel spectrum"
        )
        self.resize(1320, 880)

        self._create_ui()
        self.refresh(pixel_selection)

    def _create_ui(self):
        """Create the Window 3 plot, review controls, and information panel."""
        self.canvas = PixelPlotCanvas(
            self.spectral_axis,
            parent=self,
        )

        roi_settings = dict(
            getattr(self.application_dataset, "fit_settings", None)
            or {}
        )

        if (
            roi_settings.get("roi_minimum") is not None
            and roi_settings.get("roi_maximum") is not None
        ):
            self.canvas.roi_bounds = (
                float(roi_settings["roi_minimum"]),
                float(roi_settings["roi_maximum"]),
            )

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
            lambda: self._run_export(self.export_zoomed_spectrum_csv)
        )
        self.export_full_csv_button.clicked.connect(
            lambda: self._run_export(self.export_full_spectrum_csv)
        )

        self.info_label = QLabel()
        self.status_label = QLabel()
        self.review_label = QLabel()

        self.review_label.setWordWrap(True)

        self.mask_button = QPushButton(
            "Mask pixel"
        )
        self.restore_button = QPushButton(
            "Restore automatic fit"
        )
        self.trial_fit_button = QPushButton(
            "Run trial fit"
        )
        self.accept_trial_button = QPushButton(
            "Accept trial fit"
        )
        self.cancel_trial_button = QPushButton(
            "Cancel trial fit"
        )

        self.accept_trial_button.setEnabled(False)
        self.cancel_trial_button.setEnabled(False)

        self.mask_button.clicked.connect(
            self._toggle_mask
        )
        self.restore_button.clicked.connect(
            self._restore_automatic_fit
        )
        self.trial_fit_button.clicked.connect(
            self._run_trial_fit
        )
        self.accept_trial_button.clicked.connect(
            self._accept_trial_fit
        )
        self.cancel_trial_button.clicked.connect(
            self._cancel_trial_fit
        )

        self.parameters_table = QTableWidget(0, 2)

        self.parameters_table.setHorizontalHeaderLabels(
            ["Parameter", "Value"]
        )
        self.parameters_table.horizontalHeader().setStretchLastSection(
            True
        )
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

        self.parameters_table.setMinimumHeight(220)
        self.parameters_table.verticalHeader().setVisible(False)
        self.parameters_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.parameters_table.setAlternatingRowColors(True)

        info_group = QGroupBox(
            "Pixel information"
        )

        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(self.info_label)
        info_layout.addWidget(self.status_label)
        info_layout.addWidget(self.review_label)

        review_group = QGroupBox(
            "Review and manual actions"
        )

        review_layout = QGridLayout(review_group)
        review_layout.setContentsMargins(8, 12, 8, 8)
        review_layout.setHorizontalSpacing(8)
        review_layout.setVerticalSpacing(6)

        review_layout.addWidget(self.mask_button, 0, 0)
        review_layout.addWidget(self.restore_button, 0, 1)
        review_layout.addWidget(self.trial_fit_button, 1, 0, 1, 2)
        review_layout.addWidget(self.accept_trial_button, 2, 0)
        review_layout.addWidget(self.cancel_trial_button, 2, 1)

        self.prev_flagged_button = QPushButton("◀ Previous flagged")
        self.next_flagged_button = QPushButton("Next flagged ▶")
        self.auto_next_check = QCheckBox(
            "Go to next flagged pixel after Accept"
        )

        self.prev_flagged_button.clicked.connect(
            lambda: self._go_to_flagged(-1)
        )
        self.next_flagged_button.clicked.connect(
            lambda: self._go_to_flagged(1)
        )

        review_layout.addWidget(self.prev_flagged_button, 3, 0)
        review_layout.addWidget(self.next_flagged_button, 3, 1)
        review_layout.addWidget(self.auto_next_check, 4, 0, 1, 2)

        fit_group = QGroupBox(
            "Fitted parameters"
        )

        fit_layout = QVBoxLayout(fit_group)
        fit_layout.addWidget(
            self.parameters_table
        )

        seed_group = QGroupBox("Seed and refit")


        self.seed_center = QDoubleSpinBox()
        self.seed_center.setDecimals(6)
        self.seed_center.setRange(-1e12, 1e12)

        self.seed_fwhm = QDoubleSpinBox()
        self.seed_fwhm.setDecimals(6)
        self.seed_fwhm.setRange(1e-9, 1e12)

        self.seed_amplitude = QDoubleSpinBox()
        self.seed_amplitude.setDecimals(6)
        self.seed_amplitude.setRange(-1e12, 1e12)

        self.fix_center_check = QCheckBox("Fix center")
        self.fix_fwhm_check = QCheckBox("Fix FWHM")
        self.fix_amplitude_check = QCheckBox("Fix amplitude")

        self.use_current_seed_button = QPushButton(
            "Use current fit as seed"
        )
        self.refit_seed_button = QPushButton(
            "Refit with seeds"
        )
        self.refit_skipped_button = QPushButton(
            "Refit skipped pixel"
        )
        self.reset_automatic_button = QPushButton(
            "Reset to automatic fit"
        )
        self.show_legend_check = QCheckBox(
            "Show component legend"
        )
        self.show_legend_check.setChecked(True)

        self.fill_controls = FillControls()

        self.canvas.fill_provider = self._fill_context

        self.component_visibility_group = QGroupBox(
            "Visible components"
        )
        self.component_visibility_layout = QVBoxLayout(
            self.component_visibility_group
        )
        self.component_visibility_layout.setContentsMargins(
            4,
            4,
            4,
            4,
        )
        self.component_visibility_layout.setSpacing(2)

        seed_grid = QGridLayout(seed_group)
        seed_grid.setContentsMargins(8, 12, 8, 8)
        seed_grid.setHorizontalSpacing(8)
        seed_grid.setVerticalSpacing(6)
        seed_grid.setColumnStretch(1, 1)

        for row, (label, spin, check, text) in enumerate(
            (
                ("Center", self.seed_center, self.fix_center_check, "Fix"),
                ("FWHM", self.seed_fwhm, self.fix_fwhm_check, "Fix"),
                (
                    "Amplitude",
                    self.seed_amplitude,
                    self.fix_amplitude_check,
                    "Fix",
                ),
            )
        ):
            spin.setMinimumWidth(120)
            check.setText(text)
            seed_grid.addWidget(QLabel(label), row, 0)
            seed_grid.addWidget(spin, row, 1)
            seed_grid.addWidget(check, row, 2)

        seed_grid.addWidget(self.use_current_seed_button, 3, 0, 1, 3)

        refit_row = QHBoxLayout()
        refit_row.addWidget(self.refit_seed_button)
        refit_row.addWidget(self.refit_skipped_button)
        seed_grid.addLayout(refit_row, 4, 0, 1, 3)

        seed_grid.addWidget(self.reset_automatic_button, 5, 0, 1, 3)
        seed_grid.addWidget(self.show_legend_check, 6, 0, 1, 3)

        self.use_current_seed_button.clicked.connect(
            self._use_current_fit_as_seed
        )
        self.refit_seed_button.clicked.connect(
            self._refit_with_seeds
        )
        self.refit_skipped_button.clicked.connect(
            self._refit_skipped_pixel
        )
        self.reset_automatic_button.clicked.connect(
            self._reset_automatic_deconvolution
        )
        self.show_legend_check.toggled.connect(
            self._on_legend_toggled
        )
        self.fill_controls.changed.connect(
            self._on_fill_changed
        )
    
        right = QWidget()

        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(10)
        right_layout.addWidget(info_group)
        right_layout.addWidget(review_group)
        right_layout.addWidget(seed_group)
        right_layout.addWidget(self.component_visibility_group)
        right_layout.addWidget(self.fill_controls)
        right_layout.addWidget(fit_group)
        right_layout.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        right_scroll.setMinimumWidth(430)

        self.canvas.setMinimumHeight(520)

        button_grid = QGridLayout()
        button_grid.setHorizontalSpacing(8)
        button_grid.setVerticalSpacing(6)
        button_grid.addWidget(self.save_full_button, 0, 0)
        button_grid.addWidget(self.save_zoom_button, 0, 1)
        button_grid.addWidget(self.save_residual_button, 0, 2)
        button_grid.addWidget(self.export_zoom_csv_button, 1, 0, 1, 1)
        button_grid.addWidget(self.export_full_csv_button, 1, 1, 1, 2)

        plot_container = QWidget()

        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(6, 6, 6, 6)
        plot_layout.addWidget(self.canvas, 1)
        plot_layout.addLayout(button_grid)

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )
        splitter.addWidget(plot_container)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([840, 480])

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(splitter)

        self.setCentralWidget(central)


    def _rebuild_component_visibility(self, components):
        """Create one visibility checkbox per component."""
        while self.component_visibility_layout.count():
            item = self.component_visibility_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

        self._component_visibility = {}

        for index, component in enumerate(components):
            checkbox = QCheckBox(component.name)
            checkbox.setChecked(True)
            checkbox.toggled.connect(
                lambda checked, component_index=index:
                self._on_component_visibility_changed(
                    component_index,
                    checked,
                )
            )

            self.component_visibility_layout.addWidget(checkbox)
            self._component_visibility[index] = checkbox

    def _on_component_visibility_changed(
        self,
        component_index: int,
        checked: bool,
    ):
        """Redraw after a component is shown or hidden."""
        self._component_visible[component_index] = bool(checked)
        self.refresh(self.pixel_selection)

    def _use_current_fit_as_seed(self):
        """Copy the current fitted parameters into the seed fields."""
        fit = self.pixel_selection.fit_result

        if fit.peak_position is not None:
            self.seed_center.setValue(
                float(fit.peak_position)
            )

        if fit.fwhm is not None:
            self.seed_fwhm.setValue(
                float(fit.fwhm)
            )

        if fit.peak_amplitude is not None:
            self.seed_amplitude.setValue(
                float(fit.peak_amplitude)
            )

    def _refit_skipped_pixel(self):
        """Bypass pre-screening and force one deconvolution fit."""
        if not getattr(
            self._get_selected_fit_map(),
            "components",
            None,
        ):
            return

        self._run_deconvolution_trial_fit()

    def _refit_with_seeds(self):
        """Refit the selected pixel using the user seed values."""
        fit_map = self._get_selected_fit_map()

        if getattr(fit_map, "components", None):
            self._refit_deconvolution_with_seeds()
        else:
            self._refit_single_peak_with_seeds()

    def _refit_single_peak_with_seeds(self):
        """Refit one standard peak using the seed values."""
        if self.application_dataset is None:
            return

        fit_settings = dict(
            self.application_dataset.fit_settings or {}
        )

        center = float(self.seed_center.value())
        fwhm = float(self.seed_fwhm.value())

        fit_settings.update({
            "initial_peak_position": center,
            "initial_fwhm": fwhm,
            "target_peak_position": center,
            "user_seeded_refit": True,
            "fast_mode": False,
            "maximum_fev": 30000,
        })

        fixed = {}

        if self.fix_center_check.isChecked():
            fixed["center"] = center

        if self.fix_fwhm_check.isChecked():
            fixed["fwhm"] = fwhm

        if self.fix_amplitude_check.isChecked():
            fixed["amplitude"] = float(self.seed_amplitude.value())

        fit_settings["fixed_parameters"] = fixed

        result = fit_single_spectrum(
            self.spectral_axis,
            np.asarray(
                self.pixel_selection.raw_spectrum,
                dtype=float,
            ),
            self.application_dataset.fit_model_name,
            fit_settings,
        )

        print(
            "TRIAL",
            result.fit_status,
            "|",
            result.error_message,
            "|",
            result.peak_position,
            result.fwhm,
            result.r_squared,
        )
        print("TRIAL SETTINGS", fit_settings)

        self._apply_trial_result(result)

    def _refit_deconvolution_with_seeds(self):
        """Refit one pixel with seeded deconvolution components."""
        fit_map = self._get_selected_fit_map()
        components = list(fit_map.components)

        parent = self._get_heatmap_parent()

        if parent is not None:
            selected_index = int(
                parent.canvas.plot_settings
                .selected_peak_index
            )
        else:
            selected_index = 0

        selected_index = max(
            0,
            min(selected_index, len(components) - 1),
        )

        seeded = []

        for index, component in enumerate(components):
            if index == selected_index:
                seeded.append(
                    replace(
                        component,
                        center=float(self.seed_center.value()),
                        fwhm=float(self.seed_fwhm.value()),
                        amplitude=float(self.seed_amplitude.value()),
                        fixed_center=self.fix_center_check.isChecked(),
                        fixed_fwhm=self.fix_fwhm_check.isChecked(),
                        fixed_amplitude=self.fix_amplitude_check.isChecked(),
                    )
                )
            else:
                seeded.append(component)

        fit_settings = dict(
            self.application_dataset.fit_settings
            or {}
        )

        fit_settings.update({
            "fast_mode": False,
            "maximum_fev": 30000,
        })

        self._run_deconvolution_trial_fit(
            components=seeded,
            fit_settings=fit_settings,
        )


    def _get_heatmap_parent(self):
        """Return the HeatmapWindow parent when available."""
        parent = self.parent()

        if parent is not None and hasattr(
            parent,
            "canvas",
        ):
            return parent

        return None

    def _get_selected_fit_map(self):
        """Return the fit map currently displayed in Window 2."""
        heatmap_parent = self._get_heatmap_parent()

        if heatmap_parent is not None:
            return (
                heatmap_parent.canvas
                .get_selected_fit_result_map()
            )

        if self.application_dataset is not None:
            return (
                self.application_dataset
                .fit_result_map
            )

        return None

    def _is_pixel_masked(self) -> bool:
        """Return whether the current pixel is masked."""
        if self.application_dataset is None:
            return False

        masked_pixels = getattr(
            self.application_dataset,
            "masked_pixels",
            None,
        )

        if masked_pixels is None:
            return False

        row = self.pixel_selection.row_index
        column = (
            self.pixel_selection.column_index
        )

        try:
            return bool(
                masked_pixels[row, column]
            )
        except (IndexError, TypeError):
            return False

    def _toggle_mask(self):
        """Mask or unmask the current pixel."""
        if self.application_dataset is None:
            return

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

        row = self.pixel_selection.row_index
        column = (
            self.pixel_selection.column_index
        )

        new_state = not bool(
            masked_pixels[row, column]
        )

        masked_pixels[row, column] = new_state

        self.refresh(self.pixel_selection)

        heatmap_parent = self._get_heatmap_parent()

        if heatmap_parent is not None:
            heatmap_parent.canvas.render()

        state = (
            "masked"
            if new_state
            else "unmasked"
        )

        self.statusBar().showMessage(
            f"Pixel row {row}, column {column} "
            f"{state}."
        )

    def _restore_automatic_fit(self):
        """Restore the original automatic fit and clear the mask."""
        self._cancel_trial_fit()

        self.pixel_selection = (
            self.original_pixel_selection
        )

        if self.application_dataset is not None:
            masked_pixels = getattr(
                self.application_dataset,
                "masked_pixels",
                None,
            )

            if masked_pixels is not None:
                row = (
                    self.pixel_selection.row_index
                )
                column = (
                    self.pixel_selection
                    .column_index
                )

                try:
                    masked_pixels[
                        row, column
                    ] = False
                except (IndexError, TypeError):
                    pass

        self.refresh(self.pixel_selection)

        heatmap_parent = self._get_heatmap_parent()

        if heatmap_parent is not None:
            heatmap_parent.canvas.render()

        self.statusBar().showMessage(
            "Automatic fit restored and pixel unmasked."
        )

    def _run_trial_fit(self):
        """Run a trial refit using the current analysis settings."""
        fit_map = self._get_selected_fit_map()

        if getattr(fit_map, "components", None):
            self._run_deconvolution_trial_fit()
            return

        if self.application_dataset is None:
            self.statusBar().showMessage(
                "Application dataset is unavailable."
            )
            return

        fit_settings = dict(
            self.application_dataset.fit_settings or {}
        )

        fit_settings.update(
            self._forced_trial_settings(fit_settings)
        )

        result = fit_single_spectrum(
            self.spectral_axis,
            np.asarray(
                self.pixel_selection.raw_spectrum,
                dtype=float,
            ),
            self.application_dataset.fit_model_name,
            fit_settings,
        )

        self._apply_trial_result(result)

    @staticmethod
    def _estimate_trial_fwhm(
        x_values: np.ndarray,
        y_values: np.ndarray,
        center_index: int,
    ) -> float:
        """Estimate a start width from the half-height points of a peak."""
        baseline = float(np.median(y_values))
        height = float(y_values[center_index]) - baseline
        span = float(x_values[-1] - x_values[0])

        if not np.isfinite(height) or height == 0.0 or span <= 0.0:
            return max(span / 10.0, 1e-9)

        half = baseline + 0.5 * height
        sign = 1.0 if height > 0 else -1.0

        left = center_index

        while left > 0 and sign * (y_values[left] - half) > 0:
            left -= 1

        right = center_index

        while (
            right < len(y_values) - 1
            and sign * (y_values[right] - half) > 0
        ):
            right += 1

        width = float(abs(x_values[right] - x_values[left]))

        step = float(np.median(np.abs(np.diff(x_values))))

        if not np.isfinite(width) or width < 2.0 * step:
            width = max(span / 10.0, 2.0 * step)

        return width

    def _forced_trial_settings(self, base: dict) -> dict:
        """Seeded settings for 'Run trial fit', like the manual refit.

        The start position is the strongest feature in the ROI and the
        start width is measured from the data, so the fit does not depend
        on the automatic significance screening.
        """
        x_values = np.asarray(self.spectral_axis, dtype=float)
        y_values = np.asarray(
            self.pixel_selection.raw_spectrum,
            dtype=float,
        )

        usable = np.isfinite(x_values) & np.isfinite(y_values)

        low = base.get("roi_minimum")
        high = base.get("roi_maximum")

        if low is not None and high is not None:
            inside = (
                usable
                & (x_values >= min(low, high))
                & (x_values <= max(low, high))
            )

            if int(inside.sum()) >= 5:
                usable = inside

        settings = {
            "user_seeded_refit": True,
            "fast_mode": False,
            "maximum_fev": 30000,
            "return_fitted_curve": True,
            "fixed_parameters": {},
        }

        if int(usable.sum()) < 5:
            return settings

        x_use = x_values[usable]
        y_use = y_values[usable]

        direction = str(base.get("peak_direction", "Positive only"))

        if direction.startswith("Negative"):
            score = -y_use
        elif direction.startswith("Both"):
            score = np.abs(y_use - np.median(y_use))
        else:
            score = y_use

        index = int(np.argmax(score))

        target = base.get("target_peak_position")

        if target is not None:
            index = int(np.argmin(np.abs(x_use - float(target))))

        center = float(x_use[index])

        settings["initial_peak_position"] = center
        settings["target_peak_position"] = center
        settings["initial_fwhm"] = self._estimate_trial_fwhm(
            x_use,
            y_use,
            index,
        )

        return settings

    def _apply_trial_result(self, result):
        """Show one single-peak trial result and enable Accept/Cancel."""
        raw_values = np.asarray(
            self.pixel_selection.raw_spectrum,
            dtype=float,
        ).reshape(-1)

        residual = None

        if result.fitted_curve is not None:
            fitted = np.asarray(
                result.fitted_curve,
                dtype=float,
            ).reshape(-1)

            if fitted.size == raw_values.size:
                residual = np.full(
                    raw_values.shape,
                    np.nan,
                    dtype=float,
                )

                valid = (
                    np.isfinite(raw_values)
                    & np.isfinite(fitted)
                )
                residual[valid] = (
                    raw_values[valid] - fitted[valid]
                )

        self.trial_pixel_selection = PixelSelection(
            row_index=self.pixel_selection.row_index,
            column_index=self.pixel_selection.column_index,
            x_position=self.pixel_selection.x_position,
            y_position=self.pixel_selection.y_position,
            raw_spectrum=self.pixel_selection.raw_spectrum,
            fitted_spectrum=result.fitted_curve,
            residual=residual,
            fit_result=result,
        )

        self.refresh(self.trial_pixel_selection)

        self.accept_trial_button.setEnabled(True)
        self.cancel_trial_button.setEnabled(True)

        self.statusBar().showMessage(
            "Trial fit completed. Accept or cancel the result."
        )

    def _run_deconvolution_trial_fit(
        self,
        components=None,
        fit_settings=None,
    ):
        """Refit one pixel with the stored or user-seeded components."""
        if self.application_dataset is None:
            return

        from ..analysis.two_d_deconvolution import (
            _component_curve,
            fit_single_pixel_deconvolution,
        )

        fit_map = self._get_selected_fit_map()
        components = list(
            components or getattr(fit_map, "components", None) or []
        )

        if not components:
            self.statusBar().showMessage(
                "No deconvolution model is available."
            )
            return

        row = self.pixel_selection.row_index
        column = self.pixel_selection.column_index

        baseline_mode = (
            getattr(fit_map, "baseline_mode", None) or "Constant"
        )

        roi_start = getattr(fit_map, "roi_minimum", None)
        roi_end = getattr(fit_map, "roi_maximum", None)

        if roi_start is None or roi_end is None:
            lows = np.asarray(fit_map.fit_minimum, dtype=float)
            highs = np.asarray(fit_map.fit_maximum, dtype=float)
            lows = lows[np.isfinite(lows)]
            highs = highs[np.isfinite(highs)]

            if lows.size and highs.size:
                roi_start = float(lows.min())
                roi_end = float(highs.max())

        trial_settings = dict(fit_settings or {})
        trial_settings.setdefault(
            "component_labeling",
            str(
                (self.application_dataset.fit_settings or {}).get(
                    "component_labeling",
                    "track",
                )
            ),
        )

        try:
            result = fit_single_pixel_deconvolution(
                self.application_dataset,
                components,
                row,
                column,
                roi_start=roi_start,
                roi_end=roi_end,
                baseline_mode=baseline_mode,
                fit_settings=trial_settings,
            )
        except Exception as exc:
            self.statusBar().showMessage(
                f"Deconvolution refit failed: {exc}"
            )
            return

        self._deconvolution_trial_result = result
        self._deconvolution_trial_components = components

        heatmap_parent = self._get_heatmap_parent()
        selected_index = (
            int(heatmap_parent.canvas.plot_settings.selected_peak_index)
            if heatmap_parent is not None
            else 0
        )

        fitted_components = list(
            getattr(result, "components", None) or components
        )
        selected_index = max(
            0, min(selected_index, len(fitted_components) - 1)
        )
        selected = fitted_components[selected_index]

        full_x = np.asarray(
            self.spectral_axis, dtype=float
        ).reshape(-1)
        raw = np.asarray(
            self.pixel_selection.raw_spectrum, dtype=float
        ).reshape(-1)

        selected_curve = _component_curve(
            full_x,
            selected,
            selected.center,
            selected.fwhm,
            selected.amplitude,
        )

        _, total_curve = self._trial_curves(full_x)
        residual = raw - total_curve

        finite_residual = residual[np.isfinite(residual)]
        rmse = (
            float(np.sqrt(np.mean(finite_residual ** 2)))
            if finite_residual.size
            else None
        )

        r_squared = float(getattr(result, "r_squared", np.nan))

        fit_result = SingleFitResult(
            peak_position=float(selected.center),
            peak_amplitude=float(selected.amplitude),
            peak_intensity=float(selected.amplitude),
            fwhm=float(selected.fwhm),
            peak_area=None,
            fit_residual=rmse,
            r_squared=r_squared,
            detected_peak_position=float(selected.center),
            initial_fwhm=float(selected.fwhm),
            fit_minimum=float(np.min(result.x)),
            fit_maximum=float(np.max(result.x)),
            fitted_curve=selected_curve,
            fit_status=(
                "valid" if np.isfinite(r_squared) else "failed"
            ),
            error_message="",
            fit_source="manual",
        )

        self.trial_pixel_selection = PixelSelection(
            row_index=row,
            column_index=column,
            x_position=self.pixel_selection.x_position,
            y_position=self.pixel_selection.y_position,
            raw_spectrum=self.pixel_selection.raw_spectrum,
            fitted_spectrum=selected_curve,
            residual=residual,
            fit_result=fit_result,
        )

        self.refresh(self.trial_pixel_selection)

        self.accept_trial_button.setEnabled(True)
        self.cancel_trial_button.setEnabled(True)

        self.statusBar().showMessage(
            "Deconvolution trial fit completed. "
            "Accept or cancel the result."
        )

    def _accept_trial_fit(self):
        """Store an accepted trial fit in the current result map."""
        if self.trial_pixel_selection is None:
            return

        fit_map = self._get_selected_fit_map()

        if getattr(fit_map, "components", None):
            self._accept_deconvolution_trial_fit()
            return

        if fit_map is None:
            self.statusBar().showMessage(
                "No fit result map is available."
            )
            return

        self.trial_pixel_selection.fit_result.fit_source = "manual"

        store_single_result(
            self.trial_pixel_selection.fit_result,
            self.trial_pixel_selection.row_index,
            self.trial_pixel_selection.column_index,
            fit_map,
        )

        self.original_pixel_selection = (
            self.trial_pixel_selection
        )
        self.pixel_selection = (
            self.trial_pixel_selection
        )
        self.trial_pixel_selection = None

        self.accept_trial_button.setEnabled(False)
        self.cancel_trial_button.setEnabled(False)

        self.refresh(self.pixel_selection)

        heatmap_parent = self._get_heatmap_parent()

        if heatmap_parent is not None:
            heatmap_parent.canvas.render()

        self.statusBar().showMessage(
            "Trial fit accepted and stored."
        )

        if self.auto_next_check.isChecked():
            self._go_to_flagged(1)

    def _accept_deconvolution_trial_fit(self):
        """Store an accepted deconvolution refit in all component maps."""
        fit = getattr(
            self,
            "_deconvolution_trial_result",
            None,
        )
        components = getattr(
            self,
            "_deconvolution_trial_components",
            None,
        )

        if fit is None or components is None:
            return

        if self.application_dataset is None:
            return

        result_maps = (
            self.application_dataset.peak_result_maps
        )

        if not result_maps:
            return

        row = self.trial_pixel_selection.row_index
        column = self.trial_pixel_selection.column_index

        from ..analysis.two_d_deconvolution import (
            store_deconvolution_pixel_result,
        )

        store_deconvolution_pixel_result(
            fit,
            components,
            result_maps,
            row,
            column,
            np.asarray(self.spectral_axis, dtype=float),
        )

        for result_map in result_maps:
            if hasattr(result_map, "baseline_mode"):
                result_map.baseline_mode = getattr(
                    fit,
                    "baseline_mode",
                    result_map.baseline_mode,
                )

        self.original_pixel_selection = (
            self.trial_pixel_selection
        )
        self.pixel_selection = self.trial_pixel_selection
        self.trial_pixel_selection = None

        self.accept_trial_button.setEnabled(False)
        self.cancel_trial_button.setEnabled(False)

        self.refresh(self.pixel_selection)

        heatmap_parent = self._get_heatmap_parent()

        if heatmap_parent is not None:
            heatmap_parent.canvas.render()

        self.statusBar().showMessage(
            "Deconvolution trial fit accepted and stored."
        )

        if self.auto_next_check.isChecked():
            self._go_to_flagged(1)

    def _cancel_trial_fit(self):
        """Cancel the trial fit and restore the previous result."""
        if self.trial_pixel_selection is None:
            return

        self.trial_pixel_selection = None

        self.accept_trial_button.setEnabled(False)
        self.cancel_trial_button.setEnabled(False)

        self.refresh(self.original_pixel_selection)

        self.statusBar().showMessage(
            "Trial fit cancelled; previous result restored."
        )

    def copy_selected_parameters(self):
        """Copy selected parameter rows as tab-separated text."""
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
                    row, 0
                )
            )
            value_item = (
                self.parameters_table.item(
                    row, 1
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
        """Save the requested Window 3 subplot through the image dialog."""
        source_axes = self.canvas.axes[axes_index]

        export_figure_object = Figure(
            figsize=(7, 4),
            layout="tight",
        )

        FigureCanvasQTAgg(export_figure_object)

        export_axes = (
            export_figure_object.add_subplot(111)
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
                markerfacecolor=line.get_markerfacecolor(),
                markeredgecolor=line.get_markeredgecolor(),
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
        export_axes.tick_params(labelsize=9)

        for tick_label in (
            export_axes.get_xticklabels()
            + export_axes.get_yticklabels()
        ):
            tick_label.set_fontweight("bold")

        handles, labels = (
            export_axes.get_legend_handles_labels()
        )

        if handles:
            export_axes.legend(
                loc="best",
                frameon=False,
            )

        try:
            export_figure(
                export_figure_object,
                self,
                dpi=300,
                title="Save spectrum image",
            )
        except Exception as exc:
            self.statusBar().showMessage(f"Image export failed: {exc}")

    def _trial_curves(self, x_values):
        """Return (curves, total) for the active trial fit, or None."""
        from ..analysis.two_d_deconvolution import _component_curve

        result = getattr(self, "_deconvolution_trial_result", None)
        fitted = list(getattr(result, "components", None) or [])

        if not fitted:
            return None

        curves = [
            (
                component.name,
                _component_curve(
                    x_values,
                    component,
                    component.center,
                    component.fwhm,
                    component.amplitude,
                ),
            )
            for component in fitted
        ]

        total = np.sum([curve for _, curve in curves], axis=0)

        baseline = getattr(result, "baseline", None)
        roi_x = getattr(result, "x", None)

        if (
            baseline is not None
            and roi_x is not None
            and len(baseline) == len(roi_x)
        ):
            roi_x = np.asarray(roi_x, dtype=float)
            inside = (
                (x_values >= roi_x.min()) & (x_values <= roi_x.max())
            )
            total = np.where(
                inside,
                total + np.interp(
                    x_values, roi_x, np.asarray(baseline, dtype=float)
                ),
                np.nan,
            )

        return curves, total

    def _plot_deconvolution_pixel(
        self,
        pixel_selection,
        fit_result,
        components,
        selected_index,
    ):
        """Draw data/total/components, data/selected, and residuals."""
        from ..analysis.two_d_deconvolution import _component_curve

        axes = self.canvas.axes

        x_values = np.asarray(
            self.spectral_axis, dtype=float
        ).reshape(-1)
        raw_values = np.asarray(
            pixel_selection.raw_spectrum, dtype=float
        ).reshape(-1)

        row = pixel_selection.row_index
        column = pixel_selection.column_index

        result_maps = []

        if self.application_dataset is not None:
            result_maps = list(
                self.application_dataset.peak_result_maps or []
            )

        curves = None
        total_curve = None

        if (
            self.trial_pixel_selection is not None
            and pixel_selection is self.trial_pixel_selection
        ):
            trial = self._trial_curves(x_values)

            if trial is not None:
                curves, total_curve = trial

        if curves is None:
            curves = []

            for index, component in enumerate(components):
                curve = None

                if index < len(result_maps):
                    source = result_maps[index]
                    values = [
                        float(source.peak_position[row, column]),
                        float(source.fwhm[row, column]),
                        float(source.peak_amplitude[row, column]),
                    ]

                    if all(np.isfinite(values)):
                        curve = _component_curve(
                            x_values, component, *values
                        )

                curves.append((component.name, curve))

            if result_maps:
                stored = getattr(
                    result_maps[
                        min(selected_index, len(result_maps) - 1)
                    ],
                    "total_fitted_curves",
                    None,
                )

                if stored is not None:
                    candidate = np.asarray(
                        stored[row, column, :], dtype=float
                    )

                    if (
                        candidate.size == x_values.size
                        and np.any(np.isfinite(candidate))
                    ):
                        total_curve = candidate

            if total_curve is None:
                available = [
                    curve for _, curve in curves if curve is not None
                ]

                if available:
                    total_curve = np.sum(available, axis=0)

        roi_mask = self._deconvolution_roi_mask(x_values)

        curves = [
            (name, None if curve is None else curve[roi_mask])
            for name, curve in curves
        ]
        total_curve = (
            None if total_curve is None else total_curve[roi_mask]
        )
        x_values = x_values[roi_mask]
        raw_values = raw_values[roi_mask]

        view = self.fill_controls.settings().view

        axes[0].clear()
        axes[0].plot(
            x_values, raw_values, color="black",
            linewidth=1.0, label="Experimental",
        )

        if total_curve is not None and shows_fit(view):
            axes[0].plot(
                x_values, total_curve, color="red",
                linewidth=1.3, label="Total fit",
            )

        palette = rcParams["axes.prop_cycle"].by_key()["color"]
        fill_components = []
        fill_colors = []

        for index, (name, curve) in enumerate(curves):
            if curve is None:
                continue

            if (
                not self._component_visible.get(index, True)
                or not shows_components(view)
            ):
                continue

            color = palette[len(fill_components) % len(palette)]
            fill_components.append(curve)
            fill_colors.append(color)

            axes[0].plot(
                x_values, curve, color=color, linewidth=0.9,
                linestyle="--", label=name,
            )

        fill_baseline = None

        if total_curve is not None:
            available_curves = [
                curve for _, curve in curves if curve is not None
            ]

            if available_curves:
                fill_baseline = total_curve - np.sum(
                    available_curves, axis=0
                )

        draw_peak_fill(
            axes[0],
            x_values,
            fill_baseline,
            fill_components,
            fill_colors,
            total_curve=total_curve,
            total_color="red",
            settings=self.fill_controls.settings(),
        )

        axes[0].set_title(
            "Experimental, total fit, and components",
            fontweight="bold",
        )

        if self._legend_visible:
            axes[0].legend(loc="best", frameon=False, fontsize=8)

        selected_index = max(0, min(selected_index, len(curves) - 1))
        selected_name, selected_curve = curves[selected_index]

        axes[1].clear()
        axes[1].plot(
            x_values, raw_values, color="black",
            linewidth=1.0, label="Experimental",
        )

        if total_curve is not None and shows_fit(view):
            axes[1].plot(
                x_values, total_curve, color="red",
                linewidth=1.3, label="Total fit",
            )

        if selected_curve is not None and shows_components(view):
            axes[1].plot(
                x_values, selected_curve, color="tab:blue",
                linewidth=1.3, label=selected_name,
            )

        axes[1].set_title(
            f"Experimental and selected component: {selected_name}",
            fontweight="bold",
        )

        if self._legend_visible:
            axes[1].legend(loc="best", frameon=False, fontsize=8)

        axes[2].clear()

        if total_curve is not None:
            axes[2].plot(
                x_values, raw_values - total_curve,
                color="tab:red", linewidth=1.0,
            )

        axes[2].axhline(
            0.0, color="black", linewidth=0.8, linestyle=":"
        )
        axes[2].set_title("Residuals", fontweight="bold")

        for axis in axes:
            axis.grid(True, alpha=0.25)
            axis.set_xlabel("")
            axis.set_ylabel("")
            axis.tick_params(labelsize=9)

            for tick_label in (
                axis.get_xticklabels() + axis.get_yticklabels()
            ):
                tick_label.set_fontweight("bold")

        axes[1].set_title(
            f"Experimental and selected component: {selected_name}",
            fontsize=11,
            fontweight="bold",
        )

        self.canvas.draw_idle()

    def _selected_arrays(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Return full spectral arrays for the selected pixel and peak."""
        pixel = self.pixel_selection

        x_values = np.asarray(
            self.spectral_axis,
            dtype=float,
        ).reshape(-1)

        raw_values = np.asarray(
            pixel.raw_spectrum,
            dtype=float,
        ).reshape(-1)

        fitted_values = pixel.fitted_spectrum
        residual_values = pixel.residual

        deconvolution = self._deconvolution_export_arrays(
            pixel, x_values, raw_values
        )

        if deconvolution is not None:
            fitted_values, residual_values = deconvolution

        if x_values.size != raw_values.size:
            raise RuntimeError(
                "Spectral X and raw-data arrays "
                "have different lengths."
            )

        if fitted_values is None:
            fitted_array = np.full(
                raw_values.shape,
                np.nan,
                dtype=float,
            )
        else:
            fitted_array = np.asarray(
                fitted_values,
                dtype=float,
            ).reshape(-1)

            if (
                fitted_array.size
                != x_values.size
            ):
                raise RuntimeError(
                    "Spectral X and fitted-data arrays "
                    "have different lengths."
                )

        if residual_values is None:
            residual_array = np.full(
                raw_values.shape,
                np.nan,
                dtype=float,
            )
        else:
            residual_array = np.asarray(
                residual_values,
                dtype=float,
            ).reshape(-1)

            if (
                residual_array.size
                != x_values.size
            ):
                raise RuntimeError(
                    "Spectral X and residual arrays "
                    "have different lengths."
                )

        return (
            x_values,
            raw_values,
            fitted_array,
            residual_array,
        )

    def _roi_mask(
        self,
        x_values: np.ndarray,
        fitted_values: np.ndarray,
    ) -> np.ndarray:
        """Return the selected Window 1 ROI mask."""
        if getattr(self._get_selected_fit_map(), "components", None):
            return self._deconvolution_roi_mask(x_values)

        fitted_mask = np.isfinite(fitted_values)

        if np.count_nonzero(fitted_mask) >= 2:
            return fitted_mask

        if self.application_dataset is not None:
            fit_settings = dict(
                self.application_dataset.fit_settings
                or {}
            )

            roi_minimum = fit_settings.get(
                "roi_minimum"
            )
            roi_maximum = fit_settings.get(
                "roi_maximum"
            )

            if (
                roi_minimum is not None
                and roi_maximum is not None
            ):
                lower = min(
                    float(roi_minimum),
                    float(roi_maximum),
                )
                upper = max(
                    float(roi_minimum),
                    float(roi_maximum),
                )

                roi_mask = (
                    (x_values >= lower)
                    & (x_values <= upper)
                )

                if (
                    np.count_nonzero(roi_mask)
                    >= 2
                ):
                    return roi_mask

        fit_result = (
            self.pixel_selection.fit_result
        )

        if (
            fit_result.fit_minimum is not None
            and fit_result.fit_maximum is not None
        ):
            lower = min(
                float(fit_result.fit_minimum),
                float(fit_result.fit_maximum),
            )
            upper = max(
                float(fit_result.fit_minimum),
                float(fit_result.fit_maximum),
            )

            local_mask = (
                (x_values >= lower)
                & (x_values <= upper)
            )

            if (
                np.count_nonzero(local_mask)
                >= 2
            ):
                return local_mask

        return np.ones(
            x_values.shape,
            dtype=bool,
        )

    def _zoom_mask(
        self,
        x_values: np.ndarray,
    ) -> np.ndarray:
        """Return selected fitted-peak position ± 3 FWHM."""
        fit_result = (
            self.pixel_selection.fit_result
        )

        if (
            fit_result.peak_position is None
            or fit_result.fwhm is None
        ):
            raise RuntimeError(
                "No valid fitted peak is available "
                "for the zoomed export."
            )

        peak_position = float(
            fit_result.peak_position
        )
        fwhm = float(fit_result.fwhm)

        if (
            not np.isfinite(peak_position)
            or not np.isfinite(fwhm)
            or fwhm <= 0.0
        ):
            raise RuntimeError(
                "No valid fitted peak is available "
                "for the zoomed export."
            )

        x_min = peak_position - 3.0 * fwhm
        x_max = peak_position + 3.0 * fwhm

        zoom_mask = (
            (x_values >= x_min)
            & (x_values <= x_max)
        )

        if (
            np.count_nonzero(zoom_mask) < 2
        ):
            raise RuntimeError(
                "The selected peak's zoomed range "
                "contains too few data points."
            )

        return zoom_mask

    def _selected_peak_label(self) -> str:
        """Return the current selected peak label if one is available."""
        if self.application_dataset is None:
            return "Selected peak"

        peak_labels = list(
            self.application_dataset.peak_labels
        )

        parent = self.parent()

        selected_peak_index = 0

        if (
            parent is not None
            and hasattr(parent, "canvas")
        ):
            selected_peak_index = int(
                parent.canvas.plot_settings.selected_peak_index
            )

        if (
            0
            <= selected_peak_index
            < len(peak_labels)
        ):
            return peak_labels[
                selected_peak_index
            ]

        return f"Peak {selected_peak_index + 1}"

    def _write_spectrum_csv(
        self,
        output_path: Path,
        export_title: str,
        x_values: np.ndarray,
        raw_values: np.ndarray,
        fitted_values: np.ndarray,
        residual_values: np.ndarray,
        range_description: str,
    ):
        """Write one selected-pixel spectral export with metadata."""
        application_dataset = (
            self.application_dataset
        )

        if application_dataset is None:
            raise RuntimeError(
                "Application metadata is unavailable "
                "for spectrum export."
            )

        pixel = self.pixel_selection
        fit_result = pixel.fit_result

        dataset = (
            application_dataset.spectral_dataset
        )
        metadata = dataset.metadata

        fit_settings = dict(
            application_dataset.fit_settings or {}
        )

        peak_label = self._selected_peak_label()

        calibration_state = (
            "calibrated"
            if application_dataset.is_calibrated
            else "raw"
        )

        mask_state = (
            "masked"
            if self._is_pixel_masked()
            else "not masked"
        )

        error_message = (
            fit_result.error_message or ""
        )

        metadata_lines = [
            f"# 2D Spectral Map Plotter {export_title}",
            "#",
            "# Input dataset metadata:",
            f"# Scan size X: {metadata.size_x}",
            f"# Scan size Y: {metadata.size_y}",
            f"# Spectral points per spectrum: {metadata.size_graph}",
            f"# Scan width: {metadata.scan_width} {metadata.scan_unit}",
            f"# Scan height: {metadata.scan_height} {metadata.scan_unit}",
            f"# Scan origin X: {metadata.scan_origin_x}",
            f"# Scan origin Y: {metadata.scan_origin_y}",
            f"# Scan origin Z: {metadata.scan_origin_z}",
            f"# Spectral-axis unit: {metadata.x_axis_unit}",
            f"# Intensity unit: {metadata.data_unit}",
            "#",
            "# Input source files:",
            f"# Source header file: {application_dataset.source_files.get('header', '')}",
            f"# Source X-axis file: {application_dataset.source_files.get('x', '')}",
            f"# Source Y-data file: {application_dataset.source_files.get('y', '')}",
            "#",
            "# Selected pixel metadata:",
            f"# Pixel row index: {pixel.row_index}",
            f"# Pixel column index: {pixel.column_index}",
            f"# Pixel X position: {pixel.x_position} {metadata.scan_unit}",
            f"# Pixel Y position: {pixel.y_position} {metadata.scan_unit}",
            "#",
            "# Selected peak metadata:",
            f"# Selected peak: {peak_label}",
            f"# Export range: {range_description}",
            f"# Peak fitting model: {application_dataset.fit_model_name}",
            f"# Baseline type: {fit_settings.get('baseline_type', 'Unknown')}",
            f"# Fit status: {fit_result.fit_status}",
            f"# Calibration state: {calibration_state}",
            f"# Mask state: {mask_state}",
            f"# Review message: {error_message}",
            f"# Detected peak position: {fit_result.detected_peak_position} {metadata.x_axis_unit}",
            f"# Fitted peak position: {fit_result.peak_position} {metadata.x_axis_unit}",
            f"# Peak amplitude: {fit_result.peak_amplitude} {metadata.data_unit}",
            f"# Peak intensity: {fit_result.peak_intensity} {metadata.data_unit}",
            f"# Fitted FWHM: {fit_result.fwhm} {metadata.x_axis_unit}",
            f"# Peak area: {fit_result.peak_area} {metadata.data_unit} × {metadata.x_axis_unit}",
            f"# Local fit minimum: {fit_result.fit_minimum} {metadata.x_axis_unit}",
            f"# Local fit maximum: {fit_result.fit_maximum} {metadata.x_axis_unit}",
            f"# RMSE: {fit_result.fit_residual} {metadata.data_unit}",
            f"# R²: {fit_result.r_squared}",
            "#",
            "# CSV columns:",
            f"# spectral_x: spectral coordinate in {metadata.x_axis_unit}",
            f"# raw_data: measured intensity in {metadata.data_unit}",
            f"# fitted_curve: selected-peak fitted intensity in {metadata.data_unit}",
            f"# residual: raw_data minus fitted_curve in {metadata.data_unit}",
        ]

        try:
            with output_path.open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as handle:
                for line in metadata_lines:
                    handle.write(f"{line}\n")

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
                        "residual",
                    ]
                )

                for (
                    x_value,
                    raw_value,
                    fitted_value,
                    residual_value,
                ) in zip(
                    x_values,
                    raw_values,
                    fitted_values,
                    residual_values,
                ):
                    fitted_output = (
                        ""
                        if not np.isfinite(
                            fitted_value
                        )
                        else fitted_value
                    )

                    residual_output = (
                        ""
                        if not np.isfinite(
                            residual_value
                        )
                        else residual_value
                    )

                    writer.writerow(
                        [
                            x_value,
                            raw_value,
                            fitted_output,
                            residual_output,
                        ]
                    )

        except OSError as exc:
            raise OSError(
                "Could not export selected-pixel spectrum "
                f"to {output_path}."
            ) from exc

    def export_zoomed_spectrum_csv(self):
        """Export selected peak at fitted position ± 3 FWHM."""
        if self.application_dataset is None:
            raise RuntimeError(
                "Application metadata is unavailable "
                "for spectrum export."
            )

        (
            x_values,
            raw_values,
            fitted_values,
            residual_values,
        ) = self._selected_arrays()

        zoom_mask = self._zoom_mask(x_values)

        if not np.any(
            np.isfinite(
                fitted_values[zoom_mask]
            )
        ):
            raise RuntimeError(
                "No fitted curve is available for "
                "the selected peak at this pixel."
            )

        pixel = self.pixel_selection

        output_path, _ = (
            QFileDialog.getSaveFileName(
                self,
                "Export zoomed spectrum CSV",
                (
                    f"pixel_r{pixel.row_index}"
                    f"_c{pixel.column_index}"
                    "_zoomed_spectrum.csv"
                ),
                "CSV files (*.csv)",
            )
        )

        if not output_path:
            return

        path = Path(output_path)

        if path.suffix.lower() != ".csv":
            path = path.with_suffix(".csv")

        fit_result = pixel.fit_result

        x_min = (
            float(fit_result.peak_position)
            - 3.0 * float(fit_result.fwhm)
        )
        x_max = (
            float(fit_result.peak_position)
            + 3.0 * float(fit_result.fwhm)
        )

        self._write_spectrum_csv(
            path,
            "zoomed spectrum export",
            x_values[zoom_mask],
            raw_values[zoom_mask],
            fitted_values[zoom_mask],
            residual_values[zoom_mask],
            (
                "Selected fitted peak position "
                f"± 3 × FWHM: {x_min:.8g} to "
                f"{x_max:.8g}"
            ),
        )

    def export_full_spectrum_csv(self):
        """Export Window 1 ROI with raw, selected-peak fit, and residual."""
        if self.application_dataset is None:
            raise RuntimeError(
                "Application metadata is unavailable "
                "for spectrum export."
            )

        (
            x_values,
            raw_values,
            fitted_values,
            residual_values,
        ) = self._selected_arrays()

        roi_mask = self._roi_mask(
            x_values,
            fitted_values,
        )

        if (
            np.count_nonzero(roi_mask) < 2
        ):
            raise RuntimeError(
                "The selected ROI contains too few "
                "spectral data points."
            )

        pixel = self.pixel_selection

        output_path, _ = (
            QFileDialog.getSaveFileName(
                self,
                "Export ROI fitted spectrum CSV",
                (
                    f"pixel_r{pixel.row_index}"
                    f"_c{pixel.column_index}"
                    "_roi_fitted_spectrum.csv"
                ),
                "CSV files (*.csv)",
            )
        )

        if not output_path:
            return

        path = Path(output_path)

        if path.suffix.lower() != ".csv":
            path = path.with_suffix(".csv")

        roi_x = x_values[roi_mask]

        self._write_spectrum_csv(
            path,
            "ROI fitted spectrum export",
            roi_x,
            raw_values[roi_mask],
            fitted_values[roi_mask],
            residual_values[roi_mask],
            (
                "Window 1 ROI: "
                f"{float(np.min(roi_x)):.8g} to "
                f"{float(np.max(roi_x)):.8g}"
            ),
        )

    def show_pixel_information(
        self,
        pixel_selection,
    ):
        """Display coordinates, fit status, calibration, and mask state."""
        calibration_state = (
            "calibrated"
            if (
                self.application_dataset
                is not None
                and self.application_dataset.is_calibrated
            )
            else "raw"
        )

        mask_state = (
            "masked"
            if self._is_pixel_masked()
            else "not masked"
        )

        self.info_label.setText(
            f"Row: {pixel_selection.row_index}<br>"
            f"Column: {pixel_selection.column_index}<br>"
            f"X: {pixel_selection.x_position:.6g}<br>"
            f"Y: {pixel_selection.y_position:.6g}<br>"
            f"Axis: {calibration_state}<br>"
            f"Mask: {mask_state}"
        )

        self.status_label.setText(
            f"Fit status: "
            f"{pixel_selection.fit_result.fit_status}"
        )

        review_message = (
            pixel_selection.fit_result.error_message
        )

        if review_message:
            self.review_label.setText(
                f"Review: {review_message}"
            )
        else:
            self.review_label.setText(
                "Review: no rejection message."
            )

    def show_fit_parameters(self, fit_result):
        """Populate the parameter table for the selected peak."""

        def with_error(value, error=None):
            if value is None:
                return "Unavailable"

            text = f"{value:.8g}"

            if (
                error is not None
                and np.isfinite(error)
                and error > 0.0
            ):
                text += f" \u00b1 {error:.2g}"

            return text

        rows = [
            (
                "Peak position",
                with_error(
                    fit_result.peak_position,
                    getattr(fit_result, "peak_position_error", None),
                ),
            ),
            (
                "Peak amplitude",
                with_error(
                    fit_result.peak_amplitude,
                    getattr(fit_result, "peak_amplitude_error", None),
                ),
            ),
            (
                "Peak intensity",
                with_error(fit_result.peak_intensity),
            ),
            (
                "FWHM",
                with_error(
                    fit_result.fwhm,
                    getattr(fit_result, "fwhm_error", None),
                ),
            ),
            (
                "Peak area",
                with_error(
                    fit_result.peak_area,
                    getattr(fit_result, "peak_area_error", None),
                ),
            ),
            ("Fit residual", with_error(fit_result.fit_residual)),
            ("R\u00b2", with_error(fit_result.r_squared)),
        ]

        mixing = getattr(fit_result, "mixing", None)

        if mixing is not None and np.isfinite(mixing):
            rows.append(
                (
                    "Mixing (Lorentzian fraction)",
                    with_error(
                        mixing,
                        getattr(fit_result, "mixing_error", None),
                    ),
                )
            )

        polarity = getattr(fit_result, "peak_polarity", None)

        if polarity is not None and np.isfinite(polarity):
            rows.append(
                (
                    "Peak type",
                    "Dip" if polarity < 0 else "Peak",
                )
            )

        self.parameters_table.setRowCount(len(rows))

        for row, (name, display) in enumerate(rows):
            self.parameters_table.setItem(
                row, 0, QTableWidgetItem(name)
            )
            self.parameters_table.setItem(
                row, 1, QTableWidgetItem(display)
            )

    def show_no_peak_message(
        self,
        fit_status: str,
    ):
        """Show a clear message when no valid peak was detected."""
        if fit_status == "calibration_unavailable":
            message = (
                "Calibration was not accepted for this pixel, "
                "so no target-peak fit was attempted."
            )
        elif fit_status == "skipped":
            message = (
                "This pixel was skipped during pre-screening "
                "because no local signal was found above noise. "
                "Use 'Refit with seeds' to force a fit."
            )
        elif fit_status == "no_peak":
            message = (
                "No statistically significant peak was found in the "
                "ROI for this pixel, so it was left blank. Use 'Run "
                "trial fit' or 'Refit with seeds' to force a fit."
            )
        elif fit_status == "failed":
            message = (
                "The fit did not converge for this pixel. "
                "Use 'Refit with seeds' to try different "
                "starting values."
            )
        elif fit_status == "low_r_squared":
            message = (
                "The fit quality (R²) is below the configured "
                "minimum. Use 'Refit with seeds' to try different "
                "starting values."
            )
        else:
            message = (
                "No valid target peak detected for this pixel "
                f"({fit_status})."
            )

        self.status_label.setText(message)

    def refresh(self, pixel_selection):
        """Refresh the plot and details for another selected pixel."""
        self.pixel_selection = pixel_selection
        self._snapshot_automatic_deconvolution()

        fit_map = self._get_selected_fit_map()
        components = getattr(
            fit_map,
            "components",
            None,
        )

        is_deconvolution = bool(components)

        if not self._view_default_applied:
            self.fill_controls.set_view(
                VIEW_COMPONENTS
                if is_deconvolution
                else VIEW_FIT
            )
            self._view_default_applied = True

        self.component_visibility_group.setVisible(is_deconvolution)
        self.reset_automatic_button.setVisible(is_deconvolution)
        self.refit_skipped_button.setVisible(is_deconvolution)
        self.show_legend_check.setVisible(is_deconvolution)

        if components:
            if not self._component_visibility:
                self._rebuild_component_visibility(
                    components
                )

            parent = self._get_heatmap_parent()

            if parent is not None:
                selected_index = int(
                    parent.canvas.plot_settings
                    .selected_peak_index
                )
            else:
                selected_index = 0

            selected_index = max(
                0,
                min(selected_index, len(components) - 1),
            )

            self._plot_deconvolution_pixel(
                pixel_selection,
                pixel_selection.fit_result,
                components,
                selected_index,
            )
        else:
            self.canvas.plot_pixel(pixel_selection)
        self.show_pixel_information(
            pixel_selection
        )
        self.show_fit_parameters(
            pixel_selection.fit_result
        )

        if (
            pixel_selection.fit_result.fit_status
            != "valid"
        ):
            self.show_no_peak_message(
                pixel_selection.fit_result.fit_status
            )

    def _snapshot_automatic_deconvolution(self):
        """Keep the original automatic result for the current pixel."""
        parent = self._get_heatmap_parent()

        if parent is None:
            self._automatic_deconvolution_snapshot = None
            self._snapshot_pixel = None
            return

        result_maps = list(
            parent.application_dataset.peak_result_maps or []
        )

        if (
            not result_maps
            or not getattr(result_maps[0], "components", None)
        ):
            self._automatic_deconvolution_snapshot = None
            self._snapshot_pixel = None
            return

        row = self.pixel_selection.row_index
        column = self.pixel_selection.column_index

        if (
            self._snapshot_pixel == (row, column)
            and self._automatic_deconvolution_snapshot is not None
        ):
            return

        field_names = (
            "peak_position", "peak_amplitude", "peak_intensity",
            "fwhm", "peak_area", "fit_residual", "r_squared",
            "fit_status", "error_message", "baseline",
            "baseline_slope", "baseline_curvature", "fit_source",
            "peak_position_error", "peak_amplitude_error",
            "fwhm_error", "peak_area_error",
            "mixing", "mixing_error", "peak_polarity",
        )

        arrays = []
        totals = []

        for result_map in result_maps:
            values = {}

            for name in field_names:
                source = getattr(result_map, name, None)
                values[name] = (
                    None if source is None else source[row, column]
                )

            curves = getattr(result_map, "fitted_curves", None)
            values["fitted_curve"] = (
                None
                if curves is None
                else np.array(curves[row, column, :], copy=True)
            )
            arrays.append(values)

            total = getattr(result_map, "total_fitted_curves", None)
            totals.append(
                None
                if total is None
                else np.array(total[row, column, :], copy=True)
            )

        self._automatic_deconvolution_snapshot = {
            "arrays": arrays,
            "total_curves": totals,
        }
        self._snapshot_pixel = (row, column)

    def _reset_automatic_deconvolution(self):
        """Restore the automatic result for the current pixel."""
        snapshot = self._automatic_deconvolution_snapshot
        parent = self._get_heatmap_parent()

        if snapshot is None or parent is None:
            return

        result_maps = parent.application_dataset.peak_result_maps
        row = self.pixel_selection.row_index
        column = self.pixel_selection.column_index

        for index, result_map in enumerate(result_maps):
            if index >= len(snapshot["arrays"]):
                break

            for name, value in snapshot["arrays"][index].items():
                if value is None:
                    continue

                if name == "fitted_curve":
                    target = getattr(result_map, "fitted_curves", None)

                    if target is not None:
                        target[row, column, :] = value
                else:
                    target = getattr(result_map, name, None)

                    if target is not None:
                        target[row, column] = value

            total = snapshot["total_curves"][index]
            total_target = getattr(
                result_map, "total_fitted_curves", None
            )

            if total is not None and total_target is not None:
                total_target[row, column, :] = total

        parent.canvas.render()

        try:
            fresh = parent.canvas.get_pixel_selection(row, column)
        except Exception:
            fresh = None

        if fresh is not None:
            self.original_pixel_selection = fresh
            self.pixel_selection = fresh

        self.refresh(self.pixel_selection)

    def _fill_context(self):
        """Return the fill settings and the fit's baseline type."""
        settings = (
            dict(self.application_dataset.fit_settings or {})
            if self.application_dataset is not None
            else {}
        )

        return (
            self.fill_controls.settings(),
            str(settings.get("baseline_type", "Constant")),
        )

    def _on_fill_changed(self):
        """Redraw with the new fill-under-peaks settings."""
        self.refresh(self.pixel_selection)

    def _on_legend_toggled(self, checked: bool):
        """Show or hide component legends without refitting."""
        self._legend_visible = bool(checked)
        self.refresh(self.pixel_selection)

    def _run_export(self, action):
        """Run one export and report failures in the status bar."""
        try:
            action()
        except Exception as exc:
            self.statusBar().showMessage(f"Export failed: {exc}")

    def _deconvolution_roi_mask(self, x_values):
        """Return the Window 1 ROI mask for a deconvolution map."""
        fit_map = self._get_selected_fit_map()
        low = getattr(fit_map, "roi_minimum", None)
        high = getattr(fit_map, "roi_maximum", None)

        if low is None or high is None:
            return np.ones(x_values.shape, dtype=bool)

        lower, upper = sorted((float(low), float(high)))
        mask = (x_values >= lower) & (x_values <= upper)

        if np.count_nonzero(mask) < 2:
            return np.ones(x_values.shape, dtype=bool)

        return mask

    def _deconvolution_export_arrays(
        self, pixel, x_values, raw_values
    ):
        """Return (selected component curve, residual vs total fit)."""
        fit_map = self._get_selected_fit_map()
        components = getattr(fit_map, "components", None)

        if not components:
            return None

        from ..analysis.two_d_deconvolution import _component_curve

        parent = self._get_heatmap_parent()
        index = (
            int(parent.canvas.plot_settings.selected_peak_index)
            if parent is not None
            else 0
        )
        index = max(0, min(index, len(components) - 1))

        fitted = pixel.fitted_spectrum

        if fitted is None:
            row, column = pixel.row_index, pixel.column_index
            values = (
                float(fit_map.peak_position[row, column]),
                float(fit_map.fwhm[row, column]),
                float(fit_map.peak_amplitude[row, column]),
            )

            if not all(np.isfinite(values)):
                return None

            fitted = _component_curve(
                x_values, components[index], *values
            )

        total = None

        if (
            self.trial_pixel_selection is not None
            and pixel is self.trial_pixel_selection
        ):
            trial = self._trial_curves(x_values)

            if trial is not None:
                total = trial[1]
        else:
            stored = getattr(fit_map, "total_fitted_curves", None)

            if stored is not None:
                candidate = np.asarray(
                    stored[pixel.row_index, pixel.column_index, :],
                    dtype=float,
                )

                if (
                    candidate.size == x_values.size
                    and np.any(np.isfinite(candidate))
                ):
                    total = candidate

        residual = (
            pixel.residual if total is None else raw_values - total
        )

        return np.asarray(fitted, dtype=float), residual

    def _flagged_pixels(self):
        """Return flagged (row, column) pixels of the displayed map."""
        from ..analysis.batch_refit import (
            REVIEW_STATUSES,
            find_flagged_pixels,
        )

        fit_map = self._get_selected_fit_map()

        if fit_map is None:
            return []

        return find_flagged_pixels(
            fit_map,
            REVIEW_STATUSES,
            getattr(self.application_dataset, "masked_pixels", None),
        )

    def _go_to_flagged(self, step: int):
        """Jump to the next or previous flagged pixel (row-major, wraps)."""
        parent = self._get_heatmap_parent()

        if parent is None:
            return

        pixels = self._flagged_pixels()

        if not pixels:
            self.statusBar().showMessage("No flagged pixels remain.")
            return

        current = (
            self.pixel_selection.row_index,
            self.pixel_selection.column_index,
        )

        if step > 0:
            later = [pixel for pixel in pixels if pixel > current]
            target = later[0] if later else pixels[0]
        else:
            earlier = [pixel for pixel in pixels if pixel < current]
            target = earlier[-1] if earlier else pixels[-1]

        selection = parent.canvas.get_pixel_selection(*target)

        self._cancel_trial_fit()

        dataset = self.application_dataset

        if (
            dataset is not None
            and dataset.is_calibrated
            and dataset.calibrated_dataset is not None
        ):
            axis = np.asarray(
                dataset.calibrated_dataset.calibrated_axes[
                    target[0], target[1], :
                ],
                dtype=float,
            ).reshape(-1)
            self.spectral_axis = axis
            self.canvas.spectral_axis = axis

        self.original_pixel_selection = selection
        self.refresh(selection)

        self.statusBar().showMessage(
            f"Flagged pixel {pixels.index(target) + 1} of {len(pixels)}: "
            f"row {target[0]}, column {target[1]}."
        )