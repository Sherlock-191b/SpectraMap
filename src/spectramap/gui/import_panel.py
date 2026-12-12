# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


from ..core.constants import FITTING_MODELS


class ImportPanel(QWidget):
    auto_detection_requested = Signal(str)
    files_changed = Signal()
    generate_requested = Signal()
    deconvolution_requested = Signal()

    representative_mode_changed = Signal(str)

    roi_show_requested = Signal(float, float)
    roi_undo_requested = Signal()

    peak_detection_requested = Signal(dict)
    peak_clear_requested = Signal()
    peak_remove_requested = Signal(int)
    peak_manual_add_requested = Signal()
    peak_approval_changed = Signal(int, bool)

    target_peak_changed = Signal(int)

    calibration_method_changed = Signal(str)

    # Retained for compatibility with the existing main-window connections.
    known_reference_changed = Signal(int)

    known_reference_value_changed = Signal(float)
    reference_range_changed = Signal(float, float)

    calibration_apply_requested = Signal()
    calibration_clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.file_paths = {
            "header": None,
            "x": None,
            "y": None,
        }

        self.file_status_labels = {}

        self.validation_label = QLabel(
            "No dataset selected"
        )
        self.validation_label.setWordWrap(True)

        self.header_information_label = QLabel(
            "No dataset loaded"
        )
        self.header_information_label.setWordWrap(
            True
        )

        self._validation_is_valid = False

        # --------------------------------------------------
        # Representative spectrum
        # --------------------------------------------------

        self.representative_mode_combo = QComboBox()

        self.representative_mode_combo.addItems(
            [
                "Mean spectrum",
                "Median spectrum",
                "Selected pixel",
            ]
        )

        self.representative_mode_combo.setCurrentText(
            "Median spectrum"
        )

        self.representative_mode_combo.currentTextChanged.connect(
            self._representative_mode_changed
        )

        # --------------------------------------------------
        # ROI controls
        # --------------------------------------------------

        self.roi_start_spin = QDoubleSpinBox()
        self.roi_end_spin = QDoubleSpinBox()

        for spin_box in (
            self.roi_start_spin,
            self.roi_end_spin,
        ):
            spin_box.setDecimals(6)
            spin_box.setRange(
                -1_000_000_000.0,
                1_000_000_000.0,
            )
            spin_box.setEnabled(False)

        self.roi_start_spin.setToolTip(
            "Left ROI boundary. Changing this value moves "
            "the left vertical ROI line on the plot."
        )
        self.roi_end_spin.setToolTip(
            "Right ROI boundary. Changing this value moves "
            "the right vertical ROI line on the plot."
        )

        self._roi_full_range = None

        self.roi_undo_button = QPushButton(
            "Clear ROI"
        )
        self.roi_undo_button.setProperty(
            "danger",
            True,
        )
        self.roi_undo_button.setEnabled(False)

        self.roi_info_label = QLabel(
            "Enter Start and End values to create an ROI, "
            "or drag ROI boundaries on the plot."
        )
        self.roi_info_label.setWordWrap(True)
        self.roi_info_label.setStyleSheet(
            "color: rgba(255, 255, 255, 177); font-size: 10px;"
        )

        self.roi_start_spin.editingFinished.connect(
            self._request_show_roi
        )
        self.roi_end_spin.editingFinished.connect(
            self._request_show_roi
        )
        self.roi_undo_button.clicked.connect(
            self.roi_undo_requested.emit
        )

        # --------------------------------------------------
        # Peak detection controls
        # --------------------------------------------------

        self.peak_prominence_slider = QSlider(
            Qt.Orientation.Horizontal
        )
        self.peak_prominence_slider.setRange(0, 1000)
        self.peak_prominence_slider.setValue(0)
        self.peak_prominence_slider.setEnabled(False)

        self.peak_distance_slider = QSlider(
            Qt.Orientation.Horizontal
        )
        self.peak_distance_slider.setRange(1, 200)
        self.peak_distance_slider.setValue(1)
        self.peak_distance_slider.setEnabled(False)

        self.peak_width_slider = QSlider(
            Qt.Orientation.Horizontal
        )
        self.peak_width_slider.setRange(1, 100)
        self.peak_width_slider.setValue(1)
        self.peak_width_slider.setEnabled(False)

        self.detect_peaks_button = QPushButton(
            "Detect peaks"
        )
        self.detect_peaks_button.setEnabled(False)

        self.clear_peaks_button = QPushButton(
            "Clear peaks"
        )
        self.clear_peaks_button.setEnabled(False)

        self.peak_table = QTableWidget(0, 5)

        self.peak_table.setHorizontalHeaderLabels(
            [
                "Keep",
                "Peak",
                "Position",
                "Intensity",
                "Remove",
            ]
        )

        self.peak_table.setMinimumHeight(120)
        self.peak_table.setMaximumHeight(240)
        self.peak_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.peak_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.peak_table.setAlternatingRowColors(
            True
        )

        self.add_peak_button = QPushButton(
            "Add peak manually"
        )
        self.add_peak_button.setEnabled(False)

        self.detect_peaks_button.clicked.connect(
            self._request_peak_detection
        )
        self.clear_peaks_button.clicked.connect(
            self.peak_clear_requested.emit
        )
        self.add_peak_button.clicked.connect(
            self.peak_manual_add_requested.emit
        )

        # --------------------------------------------------
        # Single-target selection
        # --------------------------------------------------

        self.target_peak_combo = QComboBox()
        self.target_peak_combo.setEnabled(False)

        self.target_peak_combo.currentIndexChanged.connect(
            self._target_peak_changed
        )

        # --------------------------------------------------
        # Calibration controls
        # --------------------------------------------------

        self.calibration_method_combo = QComboBox()

        self.calibration_method_combo.addItems(
            [
                "None / Raw relative axis",
                "Rayleigh zero-reference",
                "Known reference within a range",
            ]
        )

        self.calibration_method_combo.setCurrentText(
            "None / Raw relative axis"
        )
        self.calibration_method_combo.setEnabled(False)

        self.reference_minimum_spin = QDoubleSpinBox()
        self.reference_maximum_spin = QDoubleSpinBox()
        self.known_reference_value = QDoubleSpinBox()

        for spin_box in (
            self.reference_minimum_spin,
            self.reference_maximum_spin,
            self.known_reference_value,
        ):
            spin_box.setDecimals(6)
            spin_box.setRange(
                -1_000_000_000.0,
                1_000_000_000.0,
            )
            spin_box.setEnabled(False)

        self.calibration_apply_button = QPushButton(
            "Apply calibration"
        )
        self.calibration_apply_button.setEnabled(False)

        self.calibration_clear_button = QPushButton(
            "Clear calibration"
        )
        self.calibration_clear_button.setEnabled(False)

        self.calibration_method_combo.currentTextChanged.connect(
            self._calibration_method_changed
        )

        self.reference_minimum_spin.valueChanged.connect(
            self._reference_range_changed
        )
        self.reference_maximum_spin.valueChanged.connect(
            self._reference_range_changed
        )

        self.known_reference_value.valueChanged.connect(
            self._known_reference_value_changed
        )

        self.calibration_apply_button.clicked.connect(
            self.calibration_apply_requested.emit
        )
        self.calibration_clear_button.clicked.connect(
            self.calibration_clear_requested.emit
        )

        # --------------------------------------------------
        # Peak model and baseline
        # --------------------------------------------------

        self.model_combo = QComboBox()
        self.model_combo.addItems(FITTING_MODELS)
        self.model_combo.currentTextChanged.connect(
            self.update_generate_button_state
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
        self.baseline_combo.currentTextChanged.connect(
            self.update_generate_button_state
        )

        # --------------------------------------------------
        # Heatmap generation
        # --------------------------------------------------

        self.generate_button = QPushButton(
            "Generate heat map"
        )
        self.generate_button.setEnabled(False)
        self.generate_button.setToolTip(
            "Generate a single-target heat map.\n\n"
            "If no target peak is selected, the strongest "
            "prominent peak in the active ROI is used "
            "automatically.\n"
            "If calibration is not applied, the raw relative "
            "axis is used."
        )


        self.generate_button.clicked.connect(
            self.generate_requested.emit
        )

        # --------------------------------------------------
        # Build interface
        # --------------------------------------------------

        self.workflow_status_label = QLabel(
            "Import data to begin."
        )
        self.workflow_status_label.setWordWrap(True)

        self._create_ui()

    def _create_ui(self):
        """Create the ordered scrollable workflow."""
        content = QWidget()

        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(6, 6, 6, 6)
        content_layout.setSpacing(8)

        self._create_import_group(content_layout)
        self._create_validation_group(content_layout)
        self._create_representative_group(content_layout)
        self._create_roi_group(content_layout)
        self._create_peak_detection_group(content_layout)
        self._create_target_group(content_layout)
        self._create_calibration_group(content_layout)
        self._create_fitting_group(content_layout)
        self._create_deconvolution_group(content_layout)

        content_layout.addStretch()

        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(content)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll_area)

        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Expanding,
        )

        self.setMinimumWidth(400)

    def _create_import_group(self, parent_layout):
        """Create file-import controls."""
        import_group = QGroupBox("1. Import")

        import_layout = QVBoxLayout(import_group)

        auto_button = QPushButton(
            "Auto-detect from folder"
        )
        manual_button = QPushButton(
            "Import files manually"
        )

        auto_button.clicked.connect(
            self.start_auto_detection
        )
        manual_button.clicked.connect(
            self.start_manual_import
        )

        import_layout.addWidget(auto_button)
        import_layout.addWidget(manual_button)

        self.file_rows_layout = QFormLayout()

        self._create_file_row("header", "Header file")
        self._create_file_row("x", "X-axis file")
        self._create_file_row("y", "Y-data file")

        import_layout.addLayout(
            self.file_rows_layout
        )

        parent_layout.addWidget(import_group)

    def _create_validation_group(self, parent_layout):
        """Create validation and header-information controls."""
        validation_group = QGroupBox(
            "2. Dataset validation"
        )

        validation_layout = QVBoxLayout(
            validation_group
        )

        validation_layout.addWidget(
            self.validation_label
        )

        header_title = QLabel(
            "<b>Header information</b>"
        )
        validation_layout.addWidget(header_title)
        validation_layout.addWidget(
            self.header_information_label
        )
        validation_layout.addWidget(
            self.workflow_status_label
        )

        parent_layout.addWidget(validation_group)

    def _create_representative_group(
        self,
        parent_layout,
    ):
        """Create representative-spectrum controls."""
        representative_group = QGroupBox(
            "3. Representative spectrum"
        )

        representative_layout = QFormLayout(
            representative_group
        )

        representative_layout.addRow(
            "Source:",
            self.representative_mode_combo,
        )

        help_label = QLabel(
            "Choose Mean, Median, or Selected pixel. "
            "The preview updates automatically."
        )
        help_label.setWordWrap(True)

        representative_layout.addRow(help_label)
        parent_layout.addWidget(representative_group)

    def _create_roi_group(self, parent_layout):
        """Create ROI fields and actions."""
        roi_group = QGroupBox("4. ROI selection")

        roi_layout = QFormLayout(roi_group)

        roi_layout.addRow(
            "Start:",
            self.roi_start_spin,
        )
        roi_layout.addRow(
            "End:",
            self.roi_end_spin,
        )
        roi_layout.addRow(
            "",
            self.roi_undo_button,
        )
        roi_layout.addRow(
            self.roi_info_label
        )

        parent_layout.addWidget(roi_group)

    def _create_peak_detection_group(
        self,
        parent_layout,
    ):
        """Create editable peak-detection controls."""
        peak_group = QGroupBox("5. Peak detection")

        peak_layout = QVBoxLayout(peak_group)

        settings_layout = QFormLayout()

        settings_layout.addRow(
            "Prominence:",
            self.peak_prominence_slider,
        )
        settings_layout.addRow(
            "Distance:",
            self.peak_distance_slider,
        )
        settings_layout.addRow(
            "Width:",
            self.peak_width_slider,
        )

        peak_layout.addLayout(settings_layout)
        peak_layout.addWidget(
            self.detect_peaks_button
        )
        peak_layout.addWidget(self.peak_table)
        peak_layout.addWidget(self.add_peak_button)
        peak_layout.addWidget(
            self.clear_peaks_button
        )

        parent_layout.addWidget(peak_group)

    def _create_target_group(self, parent_layout):
        """Create the single-target peak selection control."""
        target_group = QGroupBox(
            "6. Target peak"
        )

        target_layout = QFormLayout(target_group)

        target_layout.addRow(
            "Selected target:",
            self.target_peak_combo,
        )

        self.target_help_label = QLabel(
            "Optionally detect peaks and choose one confirmed "
            "target. If no target is selected, Generate heat map "
            "will automatically use the strongest prominent peak "
            "in the active ROI."
        )
        self.target_help_label.setWordWrap(True)

        target_layout.addRow(
            self.target_help_label
        )

        parent_layout.addWidget(target_group)

    def _create_calibration_group(
        self,
        parent_layout,
    ):
        """Create calibration controls below target selection."""
        calibration_group = QGroupBox(
            "7. Calibration"
        )

        calibration_layout = QFormLayout(
            calibration_group
        )

        self.reference_minimum_label = QLabel(
            "Reference xmin:"
        )
        self.reference_maximum_label = QLabel(
            "Reference xmax:"
        )
        self.known_reference_label = QLabel(
            "Known reference position:"
        )

        calibration_layout.addRow(
            "Method:",
            self.calibration_method_combo,
        )
        calibration_layout.addRow(
            self.reference_minimum_label,
            self.reference_minimum_spin,
        )
        calibration_layout.addRow(
            self.reference_maximum_label,
            self.reference_maximum_spin,
        )
        calibration_layout.addRow(
            self.known_reference_label,
            self.known_reference_value,
        )
        calibration_layout.addRow(
            self.calibration_apply_button,
        )
        calibration_layout.addRow(
            self.calibration_clear_button,
        )

        self._update_calibration_field_visibility()

        parent_layout.addWidget(calibration_group)

    def _create_fitting_group(self, parent_layout):
        """Create peak-model, baseline, and heat-map controls."""
        fitting_group = QGroupBox(
            "8. Peak model, baseline and heat map"
        )
        fitting_layout = QFormLayout(fitting_group)

        fitting_layout.addRow("Model:", self.model_combo)
        fitting_layout.addRow("Baseline:", self.baseline_combo)
        fitting_layout.addRow(self.generate_button)

        parent_layout.addWidget(fitting_group)

    def _create_deconvolution_group(self, parent_layout):
        """Create the separate multi-component deconvolution entry."""
        deconvolution_group = QGroupBox(
            "9. Deconvolution (separate workflow)"
        )
        deconvolution_layout = QVBoxLayout(deconvolution_group)

        help_label = QLabel(
            "Fit several overlapping components on the "
            "representative spectrum and generate one heat map "
            "per component. It uses its own component models and "
            "baseline, not the settings in section 8."
        )
        help_label.setWordWrap(True)

        self.deconvolution_button = QPushButton(
            "Open deconvolution..."
        )
        self.deconvolution_button.setToolTip(
            "Fit multiple components on the representative spectrum "
            "and generate component heat maps."
        )
        self.deconvolution_button.setEnabled(False)
        self.deconvolution_button.clicked.connect(
            self.deconvolution_requested.emit
        )

        deconvolution_layout.addWidget(help_label)
        deconvolution_layout.addWidget(self.deconvolution_button)

        parent_layout.addWidget(deconvolution_group)

    def _create_file_row(self, role: str, label: str):
        """Create one file-selection row."""
        button = QPushButton("Choose...")

        status = QLabel("Not selected")
        status.setWordWrap(True)

        button.clicked.connect(
            lambda: self._choose_file(role)
        )

        container = QWidget()

        container.setObjectName("fileRow")
        container.setStyleSheet(
            "QWidget#fileRow { background: transparent; }"
        )
        row_layout = QVBoxLayout(container)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(2)

        row_layout.addWidget(button)
        row_layout.addWidget(status)

        self.file_rows_layout.addRow(
            label,
            container,
        )

        self.file_status_labels[role] = status

    def _representative_mode_changed(self, text: str):
        """Emit the internal representative-spectrum mode."""
        mode = {
            "Mean spectrum": "mean",
            "Median spectrum": "median",
            "Selected pixel": "selected_pixel",
        }.get(text, "median")

        self.representative_mode_changed.emit(mode)

    def _request_show_roi(self):
        """Emit the current ROI for application."""
        start = self.roi_start_spin.value()
        end = self.roi_end_spin.value()

        if start > end:
            start, end = end, start

        self.roi_show_requested.emit(start, end)

    def set_roi_limits(self, start: float, end: float):
        """Set ROI fields and enable the ROI boxes."""
        start = float(start)
        end = float(end)

        start_blocked = (
            self.roi_start_spin.blockSignals(True)
        )
        end_blocked = (
            self.roi_end_spin.blockSignals(True)
        )

        self.roi_start_spin.setValue(start)
        self.roi_end_spin.setValue(end)

        self.roi_start_spin.blockSignals(
            start_blocked
        )
        self.roi_end_spin.blockSignals(
            end_blocked
        )

        self.roi_start_spin.setEnabled(True)
        self.roi_end_spin.setEnabled(True)

    def enable_roi_controls(
        self,
        x_min: float,
        x_max: float,
    ):
        """Enable ROI boxes with default values; no ROI is active yet."""
        x_min = float(x_min)
        x_max = float(x_max)

        if x_min > x_max:
            x_min, x_max = x_max, x_min

        self._roi_full_range = (x_min, x_max)

        self.roi_start_spin.setRange(x_min, x_max)
        self.roi_end_spin.setRange(x_min, x_max)

        self.reset_roi_defaults()

    def reset_roi_defaults(self):
        """Pre-fill 10% and 90% of the range and mark no ROI active."""
        if self._roi_full_range is None:
            return

        x_min, x_max = self._roi_full_range
        span = x_max - x_min

        self.set_roi_limits(
            x_min + 0.10 * span,
            x_min + 0.90 * span,
        )
        self.set_roi_active(False)

    def set_roi_active(self, active: bool):
        """Enable Clear ROI and update the hint, as in the 1D panel."""
        active = bool(active)

        self.roi_undo_button.setEnabled(active)

        self.roi_info_label.setText(
            "Drag the vertical boundaries or edit "
            "Start and End to adjust the selected ROI."
            if active
            else
            "Enter Start and End values to create an ROI, "
            "or drag ROI boundaries on the plot."
        )

    def disable_roi_controls(self):
        """Disable ROI controls."""
        self.roi_start_spin.setEnabled(False)
        self.roi_end_spin.setEnabled(False)
        self.roi_undo_button.setEnabled(False)

    def enable_peak_detection(self, enabled: bool):
        """Enable or disable peak-detection controls."""
        enabled = bool(enabled)

        self.peak_prominence_slider.setEnabled(enabled)
        self.peak_distance_slider.setEnabled(enabled)
        self.peak_width_slider.setEnabled(enabled)
        self.detect_peaks_button.setEnabled(enabled)

        if not enabled:
            self.add_peak_button.setEnabled(False)

    def _request_peak_detection(self):
        """Emit current peak-detection settings."""
        settings = {
            "prominence_fraction": (
                self.peak_prominence_slider.value()
                / 1000.0
            ),
            "minimum_distance_points": (
                self.peak_distance_slider.value()
            ),
            "minimum_width_points": (
                self.peak_width_slider.value()
            ),
        }

        self.peak_detection_requested.emit(settings)

    def set_detected_peaks(self, peaks):
        """Display editable detected peak candidates and target choices."""
        self.peak_table.setRowCount(0)

        self.target_peak_combo.blockSignals(True)
        self.target_peak_combo.clear()

        approved_peaks = [
            peak
            for peak in peaks
            if peak.approved
        ]

        for peak in approved_peaks:
            self.target_peak_combo.addItem(
                (
                    f"Peak {peak.peak_id} "
                    f"({peak.x_position:.6g})"
                ),
                peak.peak_id,
            )

        self.target_peak_combo.blockSignals(False)

        has_targets = bool(approved_peaks)
        self.target_peak_combo.setEnabled(has_targets)

        if not peaks:
            self.add_peak_button.setEnabled(False)
            self.clear_peaks_button.setEnabled(False)
            return

        self.peak_table.setRowCount(len(peaks))

        for row, peak in enumerate(peaks):
            keep_checkbox = QCheckBox()
            keep_checkbox.setChecked(
                bool(peak.approved)
            )

            keep_checkbox.stateChanged.connect(
                lambda state,
                peak_id=peak.peak_id:
                    self._peak_approval_changed(
                        peak_id,
                        state,
                    )
            )

            self.peak_table.setCellWidget(
                row,
                0,
                keep_checkbox,
            )

            self.peak_table.setItem(
                row,
                1,
                QTableWidgetItem(
                    f"Peak {peak.peak_id}"
                ),
            )

            self.peak_table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{peak.x_position:.6g}"
                ),
            )

            self.peak_table.setItem(
                row,
                3,
                QTableWidgetItem(
                    f"{peak.y_position:.6g}"
                ),
            )

            remove_button = QPushButton("Remove")

            remove_button.clicked.connect(
                lambda checked=False,
                peak_id=peak.peak_id:
                    self.peak_remove_requested.emit(
                        peak_id
                    )
            )

            self.peak_table.setCellWidget(
                row,
                4,
                remove_button,
            )

        self.peak_table.resizeColumnsToContents()

        self.add_peak_button.setEnabled(True)
        self.clear_peaks_button.setEnabled(True)

    def _peak_approval_changed(
        self,
        peak_id: int,
        state: int,
    ):
        """Emit a peak approval change."""
        approved = bool(
            state == Qt.CheckState.Checked.value
        )

        self.peak_approval_changed.emit(
            peak_id,
            approved,
        )

    def _target_peak_changed(self, index: int):
        """Emit the selected single-target peak ID."""
        if index < 0:
            return

        peak_id = (
            self.target_peak_combo.itemData(index)
        )

        if peak_id is None:
            return

        self.target_peak_changed.emit(int(peak_id))

    def get_selected_target_peak_id(
        self,
    ) -> int | None:
        """Return the selected target peak ID."""
        index = (
            self.target_peak_combo.currentIndex()
        )

        if index < 0:
            return None

        value = (
            self.target_peak_combo.itemData(index)
        )

        if value is None:
            return None

        return int(value)

    def enable_calibration_controls(
        self,
        enabled: bool,
    ):
        """Enable or disable calibration controls."""
        enabled = bool(enabled)

        self.calibration_method_combo.setEnabled(
            enabled
        )
        self.calibration_apply_button.setEnabled(
            enabled
        )
        self.calibration_clear_button.setEnabled(
            enabled
        )

        self._update_calibration_field_visibility()

    def set_reference_peak_candidates(self, peaks):
        """Populate the target-peak selector from approved candidates.

        This method is retained because the existing main window calls it.
        It no longer creates a calibration reference-peak selection.
        """
        self.set_detected_peaks(peaks)

    def _calibration_method_changed(self, method: str):
        """Update calibration-field visibility and emit the method."""
        self._update_calibration_field_visibility()

        self.calibration_method_changed.emit(method)

    def _update_calibration_field_visibility(self):
        """Show reference-range fields only for range-based calibration."""
        method = (
            self.calibration_method_combo.currentText()
        )

        range_mode = (
            method
            == "Known reference within a range"
        )

        controls_enabled = (
            self.calibration_method_combo.isEnabled()
        )

        show_fields = range_mode and controls_enabled

        for widget in (
            self.reference_minimum_label,
            self.reference_minimum_spin,
            self.reference_maximum_label,
            self.reference_maximum_spin,
            self.known_reference_label,
            self.known_reference_value,
        ):
            widget.setVisible(show_fields)
            widget.setEnabled(show_fields)

    def _reference_range_changed(self, *_):
        """Emit the selected raw-axis reference interval."""
        minimum = (
            self.reference_minimum_spin.value()
        )
        maximum = (
            self.reference_maximum_spin.value()
        )

        if minimum > maximum:
            minimum, maximum = (
                maximum,
                minimum,
            )

        self.reference_range_changed.emit(
            minimum,
            maximum,
        )

    def _known_reference_value_changed(
        self,
        value: float,
    ):
        """Emit the known reference position."""
        self.known_reference_value_changed.emit(
            float(value)
        )

    def get_selected_calibration_method(self) -> str:
        """Return the selected calibration method."""
        return (
            self.calibration_method_combo.currentText()
        )

    def get_selected_reference_peak_id(
        self,
    ) -> int | None:
        """Return None; reference-peak selection is no longer used."""
        return None

    def get_known_reference_position(self) -> float:
        """Return the known reference position."""
        return float(
            self.known_reference_value.value()
        )

    def get_reference_range(self) -> tuple[float, float]:
        """Return the selected raw-axis reference interval."""
        minimum = (
            self.reference_minimum_spin.value()
        )
        maximum = (
            self.reference_maximum_spin.value()
        )

        if minimum > maximum:
            minimum, maximum = (
                maximum,
                minimum,
            )

        return minimum, maximum

    def get_calibration_settings(self) -> dict:
        """Return the current calibration settings."""
        return {
            "method": (
                self.get_selected_calibration_method()
            ),
            "reference_minimum": (
                self.reference_minimum_spin.value()
            ),
            "reference_maximum": (
                self.reference_maximum_spin.value()
            ),
            "known_reference_position": (
                self.known_reference_value.value()
            ),
        }

    def set_selected_pixel_mode(self):
        """Synchronize selector after a grid-cell click."""
        self.representative_mode_combo.blockSignals(
            True
        )

        self.representative_mode_combo.setCurrentText(
            "Selected pixel"
        )

        self.representative_mode_combo.blockSignals(
            False
        )

    def set_header_information(self, metadata):
        """Display parsed header metadata."""
        text = (
            f"Spatial size: {metadata.size_x} × "
            f"{metadata.size_y} pixels<br>"
            f"Spectral points: {metadata.size_graph}<br>"
            f"Scan width: {metadata.scan_width:g} "
            f"{metadata.scan_unit}<br>"
            f"Scan height: {metadata.scan_height:g} "
            f"{metadata.scan_unit}<br>"
            f"Scan origin X: {metadata.scan_origin_x:g}<br>"
            f"Scan origin Y: {metadata.scan_origin_y:g}<br>"
            f"Scan origin Z: {metadata.scan_origin_z:g}<br>"
            f"Spectral unit: {metadata.x_axis_unit}<br>"
            f"Intensity unit: {metadata.data_unit}"
        )

        self.header_information_label.setText(text)

    def start_auto_detection(self):
        """Open a folder dialog and emit the selected folder."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select data folder",
        )

        if folder:
            self.auto_detection_requested.emit(
                folder
            )

    def start_manual_import(self):
        """Reset file rows for manual file selection."""
        self.file_paths = {
            "header": None,
            "x": None,
            "y": None,
        }

        self._validation_is_valid = False

        for role in self.file_status_labels:
            self.update_file_status(
                role,
                "Not selected",
                "",
            )

        self.validation_label.setText(
            "Select header, X-axis, and Y-data files"
        )
        self.header_information_label.setText(
            "No dataset loaded"
        )

        self.disable_roi_controls()
        self.enable_peak_detection(False)
        self.set_detected_peaks([])
        self.enable_calibration_controls(False)

        self.update_generate_button_state()

    def _choose_file(self, role: str):
        """Choose one input file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Choose {role} file",
        )

        if not path:
            return

        self.file_paths[role] = Path(path)

        self.update_file_status(
            role,
            "Reading",
            str(path),
        )

        self.files_changed.emit()

    def choose_header_file(self):
        """Open the header-file dialog."""
        self._choose_file("header")
        return self.file_paths["header"]

    def choose_x_file(self):
        """Open the X-axis-file dialog."""
        self._choose_file("x")
        return self.file_paths["x"]

    def choose_y_file(self):
        """Open the Y-data-file dialog."""
        self._choose_file("y")
        return self.file_paths["y"]

    def update_file_status(
        self,
        file_role: str,
        status: str,
        message: str = "",
    ):
        """Update one file row with status and detail."""
        if (
            file_role not in self.file_status_labels
        ):
            raise KeyError(
                f"Unknown file role: {file_role}"
            )

        prefix = {
            "Valid": "✓ ",
            "Invalid": "✗ ",
            "Warning": "⚠ ",
        }.get(status, "")

        if message:
            text = f"{prefix}{status}: {message}"
        else:
            text = f"{prefix}{status}"

        self.file_status_labels[
            file_role
        ].setText(text)

        self.update_generate_button_state()

    def update_validation_summary(self, report):
        """Display validation results."""
        lines = []

        for item in report.items:
            symbol = "✓" if item.valid else "✗"
            lines.append(f"{symbol} {item.message}")

        if lines:
            self.validation_label.setText(
                "<br>".join(lines)
            )
        else:
            self.validation_label.setText(
                "No validation results"
            )

        self._validation_is_valid = bool(
            report.is_valid
        )

        self.update_generate_button_state()

    def update_generate_button_state(self):
        files_ready = all(self.file_paths.values())
        validation_ready = bool(self._validation_is_valid)
        model_ready = bool(self.get_selected_fit_model())

        ready = files_ready and validation_ready and model_ready

        self.generate_button.setEnabled(ready)
        if hasattr(self, "deconvolution_button"):
            self.deconvolution_button.setEnabled(
                files_ready and validation_ready
            )

    def set_workflow_status(self, message: str):
        """Display the current workflow status."""
        self.workflow_status_label.setText(message)

    def get_selected_fit_model(self) -> str:
        """Return the selected fitting model."""
        return self.model_combo.currentText()

    def get_selected_baseline_type(self) -> str:
        """Return the selected baseline model."""
        return self.baseline_combo.currentText()