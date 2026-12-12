# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

import numpy as np

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.two_d_deconvolution import (
    DeconvolutionComponent,
    SUPPORTED_MODELS,
    fit_representative_spectrum,
)

from .plot_theme import (
    BASELINE_COLOR,
    SEED_COLORS,
    TOTAL_FIT_COLOR,
    TOTAL_FIT_WIDTH,
    ROI_FILL_ALPHA,
    ROI_FILL_COLOR,
)

from .plot_tools import PlotToolbar, build_plot_panel

class DeconvolutionCanvas(FigureCanvasQTAgg):
    """Display the representative spectrum and fitted components."""

    def __init__(self, parent=None):
        self.figure = Figure(figsize=(7.0, 5.0), tight_layout=True)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setParent(parent)

        self._seed_markers = []
        self._seed_labels = []
        self.view_hook = None

    def _finish_draw(self):
        """Apply the toolbar's stored view, then redraw."""
        if self.view_hook is not None:
            self.view_hook()

        self.draw_idle()

    def plot_spectrum(self, x, y, roi_start=None, roi_end=None):
        self.axes.clear()
        self.axes.plot(x, y, color="black", linewidth=1.0, label="Data")

        if roi_start is not None and roi_end is not None:
            self.axes.axvspan(
                min(roi_start, roi_end),
                max(roi_start, roi_end),
                color=ROI_FILL_COLOR,
                alpha=ROI_FILL_ALPHA,
                zorder=0,
                label="Fit range",
            )

        self.axes.set_xlabel("Spectral axis")
        self.axes.set_ylabel("Intensity")
        self.axes.grid(True, alpha=0.25)
        self.axes.legend(loc="best", fontsize=8)
        self._finish_draw()

    def draw_seed_markers(self, centers):
        """Draw one vertical marker for every seeded component center."""
        for marker in [*self._seed_markers, *self._seed_labels]:
            try:
                marker.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass

        self._seed_markers = []
        self._seed_labels = []

        colors = list(SEED_COLORS)

        for index, center in enumerate(centers):
            color = colors[index % len(colors)]

            marker = self.axes.axvline(
                float(center),
                color=color,
                linewidth=1.5,
                linestyle="--",
                label=f"Seed {index + 1}",
            )
            self._seed_markers.append(marker)

            number_label = self.axes.annotate(
                f"{index + 1}",
                xy=(float(center), 0.98),
                xycoords=("data", "axes fraction"),
                xytext=(3, 0),
                textcoords="offset points",
                color=color,
                fontsize=9,
                fontweight="bold",
                va="top",
            )

            self._seed_labels.append(
                number_label
            )

        self._finish_draw()

    def plot_fit(self, result):
        self.axes.clear()
        self.axes.plot(
            result.x, result.y, color="black", linewidth=1.0, label="Data"
        )
        self.axes.plot(
            result.x,
            result.total_fit,
            color=TOTAL_FIT_COLOR,
            linewidth=TOTAL_FIT_WIDTH,
            label="Total fit",
        )

        colors = list(SEED_COLORS)

        for index, (name, curve) in enumerate(
            result.component_curves.items()
        ):
            self.axes.plot(
                result.x,
                curve,
                linewidth=1.2,
                linestyle="--",
                color=colors[index % len(colors)],
                label=name,
            )

        self.axes.plot(
            result.x,
            result.baseline,
            color=BASELINE_COLOR,
            linewidth=1.0,
            linestyle=":",
            label="Baseline",
        )

        self.axes.set_xlabel("Spectral axis")
        self.axes.set_ylabel("Intensity")
        self.axes.set_title(
            f"Representative fit — R² = {result.r_squared:.4f}",
            fontsize=10,
            fontweight="bold",
        )
        self.axes.grid(True, alpha=0.25)
        self.axes.legend(loc="best", fontsize=8)
        self._finish_draw()

class DeconvolutionWorker(QThread):
    """Run full-grid deconvolution in the background."""

    progress_changed = Signal(int, int)
    completed = Signal(object, object)
    failed = Signal(str)

    def __init__(
        self,
        spectral_dataset,
        calibrated_dataset,
        is_calibrated,
        components,
        roi_start=None,
        roi_end=None,
        baseline_mode="Constant",
        fit_settings=None,
        row_limit=None,
        parent=None,
    ):
        super().__init__(parent)

        self.spectral_dataset = spectral_dataset
        self.calibrated_dataset = calibrated_dataset
        self.is_calibrated = is_calibrated
        self.components = components
        self.roi_start = roi_start
        self.roi_end = roi_end
        self.baseline_mode = str(baseline_mode)
        self.fit_settings = dict(fit_settings or {})
        self.row_limit = row_limit
        self._cancel_requested = False

    def request_cancel(self):
        """Request a cooperative stop after the current pixel."""
        self._cancel_requested = True

    def _emit_progress(self, completed, total):
        step = max(1, int(total) // 200)

        if completed == total or completed % step == 0:
            self.progress_changed.emit(completed, total)

    def run(self):
        from types import SimpleNamespace
        from ..analysis.two_d_deconvolution import fit_full_grid

        fitting_context = SimpleNamespace(
            spectral_dataset=self.spectral_dataset,
            calibrated_dataset=self.calibrated_dataset,
            is_calibrated=self.is_calibrated,
        )

        try:
            result_maps, labels = fit_full_grid(
                fitting_context,
                self.components,
                roi_start=self.roi_start,
                roi_end=self.roi_end,
                baseline_mode=self.baseline_mode,
                progress_callback=self._emit_progress,
                fit_settings=self.fit_settings,
                cancel_check=lambda: self._cancel_requested,
                row_limit=self.row_limit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        self.completed.emit(result_maps, labels)

class DeconvolutionWindow(QMainWindow):
    """Define components, fit a representative spectrum, and launch the map."""

    heatmap_requested = Signal(object, object)

    COLUMN_NAME = 0
    COLUMN_MODEL = 1
    COLUMN_CENTER = 2
    COLUMN_FWHM = 3
    COLUMN_AMPLITUDE = 4
    COLUMN_FIX_CENTER = 5
    COLUMN_FIX_FWHM = 6
    COLUMN_FIX_AMPLITUDE = 7
    COLUMN_MIN_CENTER = 8
    COLUMN_MAX_CENTER = 9
    COLUMN_MIN_FWHM = 10
    COLUMN_MAX_FWHM = 11
    COLUMN_MIN_AMPLITUDE = 12
    COLUMN_MAX_AMPLITUDE = 13
    COLUMN_MIXING = 14
    COLUMN_FIX_MIXING = 15
    COLUMN_MIN_MIXING = 16
    COLUMN_MAX_MIXING = 17

    def __init__(
        self,
        spectral_dataset,
        calibrated_dataset,
        is_calibrated,
        spectral_axis,
        spectrum,
        roi_start=None,
        roi_end=None,
        axis_is_calibrated=False,
        parent=None,
    ):
        super().__init__(parent)

        self.spectral_dataset = spectral_dataset
        self.calibrated_dataset = calibrated_dataset
        self.is_calibrated = bool(is_calibrated)
        self.spectral_axis = np.asarray(spectral_axis, dtype=float)
        self.spectrum = np.asarray(spectrum, dtype=float)
        self.roi_start = roi_start
        self.roi_end = roi_end
        self.axis_is_calibrated = bool(axis_is_calibrated)

        self.representative_result = None
        self.heatmap_window = None


        self.setWindowTitle("Deconvolution")
        self.resize(1180, 720)
        self._create_ui()
        self._add_default_component()
        self.canvas.plot_spectrum(
            self.spectral_axis,
            self.spectrum,
            self.roi_start,
            self.roi_end,
        )

    def _create_ui(self):
        self.table = QTableWidget(0, 18)
        self.table.setHorizontalHeaderLabels(
            [
                "Name",
                "Model",
                "Center",
                "FWHM",
                "Amplitude",
                "Fix C",
                "Fix W",
                "Fix A",
                "Min C",
                "Max C",
                "Min W",
                "Max W",
                "Min A",
                "Max A",
                "Mixing",
                "Fix M",
                "Min M",
                "Max M",
            ]
        )
        self.table.horizontalHeaderItem(
            self.COLUMN_MIXING
        ).setToolTip(
            "Lorentzian fraction from 0 to 1. "
            "Used by Pseudo-Voigt components only."
        )
        self.table.horizontalHeader().setStretchLastSection(True)

        self.add_button = QPushButton("Add component")
        self.remove_button = QPushButton("Remove selected")
        self.seed_button = QPushButton("Pick centers on spectrum")
        self.seed_button.setCheckable(True)
        self.seed_button.setText("Pick Centers on Preview")
        self.seed_button.setToolTip(
            "Click the preview to set the selected row's center. "
            "The selection then moves to the next row."
        )
        self.baseline_combo = QComboBox()
        self.baseline_combo.addItems(
            [
                "Constant",
                "Linear",
                "Polynomial degree 2",
            ]
        )
        self.baseline_combo.setCurrentText("Constant")

        self.fit_button = QPushButton("Fit representative spectrum")
        self.quick_validation_check = QCheckBox(
            "Quick validation — first 25 rows"
        )
        self.quick_validation_check.setChecked(False)
        self.quick_validation_check.setToolTip(
            "Fit only the first 25 spatial rows to check "
            "settings before running the complete map."
        )

        self.partial_result_label = QLabel(
            "Partial result: only the first 25 rows were fitted. "
            "Run the complete map before exporting."
        )
        self.partial_result_label.setWordWrap(True)
        self.partial_result_label.setStyleSheet(
            "background-color: #3D2800; "
            "border: 1px solid #F1C602; "
            "border-radius: 4px; "
            "padding: 6px; "
            "color: #F1C602;"
        )
        self.partial_result_label.setVisible(False)

        self.generate_button = QPushButton(
            "Generate heat map"
        )

        self.add_button.clicked.connect(self._add_default_component)
        self.remove_button.clicked.connect(self._remove_selected_component)
        self.seed_button.toggled.connect(self._on_seed_toggled)
        self.fit_button.clicked.connect(self._fit_representative)
        self.generate_button.clicked.connect(self._generate_heatmap)

        self.status_label = QLabel(
            "Axis: calibrated" if self.axis_is_calibrated else "Axis: raw"
        )
        self.status_label.setStyleSheet(
            "font-weight: bold; color: rgba(255, 255, 255, 177);"
        )

        button_row = QHBoxLayout()
        button_row.addWidget(self.add_button)
        button_row.addWidget(self.remove_button)
        button_row.addWidget(self.seed_button)
        button_row.addStretch(1)

        action_row = QHBoxLayout()
        action_row.addWidget(self.fit_button)
        action_row.addWidget(self.generate_button)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Components"))
        left_layout.addWidget(self.table, stretch=1)

        baseline_row = QHBoxLayout()
        baseline_row.addWidget(QLabel("Baseline:"))
        baseline_row.addWidget(self.baseline_combo)
        baseline_row.addStretch(1)
        left_layout.addLayout(baseline_row)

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

        labeling_row = QHBoxLayout()
        labeling_row.addWidget(QLabel("Component labeling:"))
        labeling_row.addWidget(self.labeling_combo)
        labeling_row.addStretch(1)
        left_layout.addLayout(labeling_row)

        left_layout.addLayout(button_row)
        left_layout.addLayout(action_row)
        left_layout.addWidget(self.status_label)

        self.fit_summary_label = QLabel(
            "Fitted component values appear here "
            "after a representative fit."
        )
        self.fit_summary_label.setWordWrap(True)
        self.fit_summary_label.setStyleSheet(
            "color: rgba(255, 255, 255, 177);"
        )
        left_layout.addWidget(self.fit_summary_label)

        self.canvas = DeconvolutionCanvas(self)

        self.plot_toolbar = PlotToolbar(
            self.canvas,
            lambda: self.canvas.axes,
            self._redraw_plot,
            self._plot_data,
        )
        self.canvas.view_hook = self.plot_toolbar.reapply_view
        self.plot_toolbar.set_pick_available(True)
        self.plot_toolbar.point_picked.connect(
            self._apply_picked_center
        )
        self.plot_toolbar.mode_changed.connect(
            self._on_toolbar_mode_changed
        )

        self.plot_panel = build_plot_panel(
            self.canvas,
            self.plot_toolbar,
            self,
        )

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.plot_panel)
        splitter.setStretchFactor(1, 1)

        self.setCentralWidget(splitter)

    def _default_component(self, index):
        x_values = self.spectral_axis
        y_values = self.spectrum

        if self.roi_start is not None and self.roi_end is not None:
            low, high = sorted(
                (float(self.roi_start), float(self.roi_end))
            )
            mask = (
                (x_values >= low)
                & (x_values <= high)
                & np.isfinite(y_values)
            )

            if np.count_nonzero(mask) >= 5:
                x_values = x_values[mask]
                y_values = y_values[mask]

        x_min = float(np.min(x_values))
        x_max = float(np.max(x_values))
        y_min = float(np.nanmin(y_values))
        y_max = float(np.nanmax(y_values))
        spacing = float(np.median(np.abs(np.diff(x_values))))

        return DeconvolutionComponent(
            name=f"Peak {index + 1}",
            model="Lorentzian",
            center=0.5 * (x_min + x_max),
            fwhm=max((x_max - x_min) / 20.0, 1e-9),
            amplitude=max(y_max - y_min, 1e-9),
            lower_center=x_min,
            upper_center=x_max,
            lower_fwhm=max(2.0 * spacing, 1e-9),
            upper_fwhm=max(x_max - x_min, 1e-9),
            lower_amplitude=0.0,
            upper_amplitude=max(10.0 * (y_max - y_min), 1e-9),
            lower_mixing=0.0,
            upper_mixing=1.0,
        )

    def _add_default_component(self):
        row = self.table.rowCount()
        self.table.insertRow(row)
        component = self._default_component(row)

        self.table.setItem(row, self.COLUMN_NAME, QTableWidgetItem(component.name))

        model_combo = QComboBox()
        model_combo.addItems(SUPPORTED_MODELS)
        model_combo.setCurrentText(component.model)
        self.table.setCellWidget(row, self.COLUMN_MODEL, model_combo)

        values = {
            self.COLUMN_CENTER: component.center,
            self.COLUMN_FWHM: component.fwhm,
            self.COLUMN_AMPLITUDE: component.amplitude,
            self.COLUMN_MIN_CENTER: component.lower_center,
            self.COLUMN_MAX_CENTER: component.upper_center,
            self.COLUMN_MIN_FWHM: component.lower_fwhm,
            self.COLUMN_MAX_FWHM: component.upper_fwhm,
            self.COLUMN_MIN_AMPLITUDE: component.lower_amplitude,
            self.COLUMN_MAX_AMPLITUDE: component.upper_amplitude,
            self.COLUMN_MIXING: component.mixing,
            self.COLUMN_MIN_MIXING: component.lower_mixing,
            self.COLUMN_MAX_MIXING: component.upper_mixing,
        }

        for column, value in values.items():
            self.table.setItem(
                row, column, QTableWidgetItem(f"{value:.6g}")
            )

        for column in (
            self.COLUMN_FIX_CENTER,
            self.COLUMN_FIX_FWHM,
            self.COLUMN_FIX_AMPLITUDE,
            self.COLUMN_FIX_MIXING,
        ):
            checkbox = QCheckBox()
            checkbox.setChecked(False)
            self.table.setCellWidget(row, column, checkbox)

    def _remove_selected_component(self):
        row = self.table.currentRow()
        if row >= 0 and self.table.rowCount() > 1:
            self.table.removeRow(row)

    def _on_seed_toggled(self, checked):
        self.plot_toolbar.set_mode(
            "pick" if checked else "normal"
        )

    def _on_toolbar_mode_changed(self, mode):
        self.seed_button.blockSignals(True)
        self.seed_button.setChecked(mode == "pick")
        self.seed_button.blockSignals(False)

    def _apply_picked_center(self, x_value, _y_value=0.0):
        """Set the selected row's center from a click on the preview."""
        if self.table.rowCount() == 0:
            self._add_default_component()

        row = max(self.table.currentRow(), 0)

        if row >= self.table.rowCount():
            return

        self.table.setItem(
            row,
            self.COLUMN_CENTER,
            QTableWidgetItem(f"{float(x_value):.6g}"),
        )

        self.table.setCurrentCell(
            min(row + 1, self.table.rowCount() - 1),
            self.COLUMN_NAME,
        )

        self._refresh_seed_markers()

    def _plot_data(self):
        """Return the x/y arrays for the toolbar's Inspect tool."""
        return self.spectral_axis, self.spectrum

    def _redraw_plot(self):
        """Redraw the plot that is showing, for the toolbar."""
        if self.representative_result is not None:
            self.canvas.plot_fit(self.representative_result)
        else:
            self.canvas.plot_spectrum(
                self.spectral_axis,
                self.spectrum,
                self.roi_start,
                self.roi_end,
            )

        self._refresh_seed_markers()

    def _refresh_seed_markers(self):
        """Read current centers and draw them on the spectrum."""
        centers = []

        for row in range(self.table.rowCount()):
            item = self.table.item(row, self.COLUMN_CENTER)

            if item is None:
                continue

            try:
                centers.append(float(item.text()))
            except ValueError:
                continue

        self.canvas.draw_seed_markers(centers)

    def _labeling_mode(self) -> str:
        """Return the selected component-labeling rule."""
        return str(self.labeling_combo.currentData() or "track")

    def _read_components(self):
        components = []

        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, self.COLUMN_NAME)
            name = (
                name_item.text().strip()
                if name_item is not None
                else f"Peak {row + 1}"
            )
            if not name:
                name = f"Peak {row + 1}"

            model_widget = self.table.cellWidget(row, self.COLUMN_MODEL)
            model = (
                model_widget.currentText()
                if isinstance(model_widget, QComboBox)
                else "Lorentzian"
            )

            def value(column, default):
                item = self.table.item(row, column)
                if item is None:
                    return default
                try:
                    return float(item.text())
                except ValueError:
                    return default

            def fixed(column):
                widget = self.table.cellWidget(row, column)
                return (
                    widget.isChecked()
                    if isinstance(widget, QCheckBox)
                    else False
                )

            components.append(
                DeconvolutionComponent(
                    name=name,
                    model=model,
                    center=value(self.COLUMN_CENTER, 0.0),
                    fwhm=value(self.COLUMN_FWHM, 1.0),
                    amplitude=value(self.COLUMN_AMPLITUDE, 1.0),
                    fixed_center=fixed(self.COLUMN_FIX_CENTER),
                    fixed_fwhm=fixed(self.COLUMN_FIX_FWHM),
                    fixed_amplitude=fixed(self.COLUMN_FIX_AMPLITUDE),
                    lower_center=value(self.COLUMN_MIN_CENTER, None),
                    upper_center=value(self.COLUMN_MAX_CENTER, None),
                    lower_fwhm=value(self.COLUMN_MIN_FWHM, None),
                    upper_fwhm=value(self.COLUMN_MAX_FWHM, None),
                    lower_amplitude=value(self.COLUMN_MIN_AMPLITUDE, None),
                    upper_amplitude=value(self.COLUMN_MAX_AMPLITUDE, None),
                    mixing=value(
                        self.COLUMN_MIXING,
                        DeconvolutionComponent().mixing,
                    ),
                    fixed_mixing=fixed(self.COLUMN_FIX_MIXING),
                    lower_mixing=value(self.COLUMN_MIN_MIXING, None),
                    upper_mixing=value(self.COLUMN_MAX_MIXING, None),
                )
            )

        return components

    def _fit_representative(self):
        try:
            components = self._read_components()
            result = fit_representative_spectrum(
                self.spectral_axis,
                self.spectrum,
                components,
                roi_start=self.roi_start,
                roi_end=self.roi_end,
                baseline_mode=self.baseline_combo.currentText(),
                labeling=self._labeling_mode(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Deconvolution", str(exc))
            return

        self.representative_result = result
        self.canvas.plot_fit(result)
        self._refresh_seed_markers()
        self.status_label.setText(
            f"Representative fit: R² = {result.r_squared:.4f}"
        )
        self.fit_summary_label.setText(
            self._format_fit_summary(result)
        )

    def _format_fit_summary(self, result) -> str:
        """Return fitted values with 1-sigma errors for each component."""
        errors = list(
            result.component_errors or []
        )

        def with_error(value, error):
            if value is None or not np.isfinite(value):
                return "—"

            if error is None or not np.isfinite(error):
                return f"{value:.6g}"

            return f"{value:.6g} ± {error:.2g}"

        lines = []

        for position, component in enumerate(result.components):
            component_error = (
                errors[position]
                if position < len(errors)
                else None
            ) or {}

            line = (
                f"{component.name}: "
                f"C = {with_error(component.center, component_error.get('center'))}, "
                f"W = {with_error(component.fwhm, component_error.get('fwhm'))}, "
                f"A = {with_error(component.amplitude, component_error.get('amplitude'))}"
            )

            if component.model == "Pseudo-Voigt":
                line += (
                    ", M = "
                    + with_error(
                        component.mixing,
                        component_error.get("mixing"),
                    )
                )

            lines.append(line)

        return "\n".join(lines) or "No fitted components."

    def _generate_heatmap(self):
        try:
            components = self._read_components()
            representative = fit_representative_spectrum(
                self.spectral_axis,
                self.spectrum,
                components,
                roi_start=self.roi_start,
                roi_end=self.roi_end,
                baseline_mode=self.baseline_combo.currentText(),
                labeling=self._labeling_mode(),
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Deconvolution",
                "The representative fit failed, so the map was not "
                f"started.\n\n{exc}",
            )
            return

        self.representative_result = representative
        self.canvas.plot_fit(representative)
        self._refresh_seed_markers()
        self.status_label.setText(
            f"Representative fit: R² = {representative.r_squared:.4f}. "
            "Fitting the map from this model..."
        )

        components = list(representative.components)

        self.generate_button.setEnabled(False)
        self.fit_button.setEnabled(False)
        self.partial_result_label.setVisible(False)

        row_limit = None

        if self.quick_validation_check.isChecked():
            row_limit = 25

        self._deconvolution_worker = DeconvolutionWorker(
            spectral_dataset=self.spectral_dataset,
            calibrated_dataset=self.calibrated_dataset,
            is_calibrated=self.is_calibrated,
            components=components,
            roi_start=self.roi_start,
            roi_end=self.roi_end,
            baseline_mode=self.baseline_combo.currentText(),
            fit_settings={
                "maximum_fev": 4000,
                "minimum_peak_snr": 3.0,
                "component_labeling": self._labeling_mode(),
            },
            row_limit=row_limit,
            parent=self,
        )

        self._progress_dialog = QProgressDialog(
            "Fitting deconvolution grid...",
            "Cancel",
            0,
            100,
            self,
        )

        self._progress_dialog.canceled.connect(
            self._deconvolution_worker.request_cancel
        )
        self._progress_dialog.setWindowTitle(
            "Deconvolution"
        )
        self._progress_dialog.setWindowModality(
            Qt.WindowModality.WindowModal
        )
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.setAutoClose(False)
        self._progress_dialog.setAutoReset(False)
        self._progress_dialog.show()

        self._deconvolution_worker.progress_changed.connect(
            self._on_deconvolution_progress
        )
        self._deconvolution_worker.completed.connect(
            self._on_deconvolution_finished
        )
        self._deconvolution_worker.failed.connect(
            self._on_deconvolution_failed
        )

        self._deconvolution_worker.start()

    def _on_deconvolution_progress(self, completed, total):
        """Update the progress dialog without per-pixel redraws."""
        if self._progress_dialog is None:
            return

        percent = int(
            100 * completed / max(total, 1)
        )

        if percent != self._progress_dialog.value():
            self._progress_dialog.setValue(percent)

    def _on_deconvolution_finished(self, result_maps, labels):
        """Close progress and hand the result maps to the heatmap."""
        if self._progress_dialog is not None:
            self._progress_dialog.setValue(100)
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None

        self.generate_button.setEnabled(True)
        self.fit_button.setEnabled(True)

        if result_maps:
            is_partial = bool(
                getattr(
                    result_maps[0],
                    "is_quick_validation",
                    False,
                )
            )

            self.partial_result_label.setVisible(
                is_partial
            )

            if is_partial:
                fitted_rows = int(
                    getattr(
                        result_maps[0],
                        "validation_row_limit",
                        0,
                    )
                )
                total_rows = int(
                    getattr(
                        result_maps[0],
                        "validation_total_rows",
                        fitted_rows,
                    )
                )

                self.partial_result_label.setText(
                    f"Partial result: rows 1–{fitted_rows} "
                    f"of {total_rows} were fitted. "
                    "Run the complete map before exporting."
                )

            statuses = np.asarray(
                result_maps[0].fit_status,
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

            run_label = (
                "Partial deconvolution"
                if is_partial
                else "Deconvolution complete"
            )

            summary = (
                f"{run_label}: "
                f"{valid_count} valid, "
                f"{no_peak_count} no peak, "
                f"{skipped_count} skipped, "
                f"{failed_count} failed"
            )

            if unprocessed_count > 0:
                summary = (
                    f"{summary}, "
                    f"{unprocessed_count} not processed"
                )

            self.status_label.setText(
                f"{summary}."
            )

            if hasattr(
                result_maps[0],
                "screened_pixel_count",
            ):
                result_maps[0].screened_pixel_count = (
                    valid_count + failed_count
                )

            if hasattr(
                result_maps[0],
                "skipped_pixel_count",
            ):
                result_maps[0].skipped_pixel_count = (
                    skipped_count
                )

        self.heatmap_requested.emit(result_maps, labels)

    def _on_deconvolution_failed(self, message):
        """Restore controls and report a fitting failure."""
        if self._progress_dialog is not None:
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None

        self.generate_button.setEnabled(True)
        self.fit_button.setEnabled(True)
        self.partial_result_label.setVisible(False)

        QMessageBox.critical(
            self,
            "Deconvolution",
            message,
        )