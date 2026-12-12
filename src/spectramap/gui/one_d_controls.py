# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from PySide6.QtCore import (
    QSignalBlocker,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..core.one_d_data_models import (
    OneDDataset,
)
from ..visualization.one_d_plot_settings import (
    OneDPlotSettings,
    default_one_d_plot_settings,
)
from .seed_table import SeedTable
from .fill_style import VIEW_FIT, FillControls

X_AXIS_LABEL_PRESETS = [
    "Raman shift (cm⁻¹)",
    "Wavenumber (cm⁻¹)",
    "Wavelength (nm)",
    "Wavelength (µm)",
    "Photon energy (eV)",
    "Energy (eV)",
    "Energy (meV)",
    "Frequency (THz)",
    "Frequency (Hz)",
    "Time (s)",
    "Distance (µm)",
    "Distance (mm)",
    "Raman shift (cm$^{-1}$)",
]

Y_AXIS_LABEL_PRESETS = [
    "Intensity (a.u.)",
    "Intensity (arb. units)",
    "Intensity (counts)",
    "Intensity (counts/s)",
    "Intensity (cps)",
    "Normalized intensity",
    "Relative intensity",
    "Raman intensity (a.u.)",
    "Raman intensity (counts)",
    "Signal (a.u.)",
    "Absorbance (a.u.)",
    "Transmittance (%)",
    "Reflectance (%)",
]

class OneDControls(QWidget):
    import_requested = Signal()
    separate_xy_import_requested = Signal()
    paste_data_requested = Signal()
    fit_seed_fill_requested = Signal(dict)
    fit_pick_toggled = Signal(bool)
    fit_seed_centers_changed = Signal(list)
    plot_settings_changed = Signal(object)
    fill_settings_changed = Signal(object)

    export_data_requested = Signal()

    export_figure_requested = Signal()

    export_peaks_requested = Signal()

    baseline_preview_requested = Signal(
        object
    )

    baseline_apply_requested = Signal(
        object
    )

    baseline_reset_requested = Signal()

    detect_peaks_requested = Signal(
        object
    )

    clear_peaks_requested = Signal()

    run_fit_requested = Signal(
        object
    )

    clear_fit_requested = Signal()

    open_deconvolution_requested = Signal()

    roi_bounds_changed = Signal(
        float,
        float,
    )

    clear_roi_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.settings = (
            default_one_d_plot_settings()
        )

        self._building = True

        self._axis_labels_dataset_id = None

        self._create_ui()

        self._building = False

    def _create_ui(self):
        """Create all first-stage left-panel sections."""
        layout = QVBoxLayout(
            self
        )

        layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        layout.setSpacing(10)

        layout.addWidget(
            self._create_project_section()
        )

        layout.addWidget(
            self._create_import_section()
        )

        layout.addWidget(
            self._create_roi_section()
        )

        layout.addWidget(
            self._create_fitting_section()
        )

        layout.addWidget(
            self._create_deconvolution_section()
        )

        layout.addWidget(
            self._create_peak_detection_section()
        )

        layout.addWidget(
            self._create_baseline_section()
        )

        layout.addWidget(
            self._create_plot_settings_section()
        )

        self.fill_controls = FillControls(view=VIEW_FIT)

        self.fill_controls.changed.connect(
            lambda: self.fill_settings_changed.emit(
                self.fill_controls.settings()
            )
        )

        layout.addWidget(
            self.fill_controls
        )

        layout.addWidget(
            self._create_export_section()
        )

        layout.addStretch(
            1
        )

        self.setLayout(
            layout
        )

        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.MinimumExpanding,
        )

        self.setMinimumWidth(
            300
        )

        self.setMinimumHeight(
            self.sizeHint().height()
        )

    def _create_project_section(
        self,
    ) -> QGroupBox:
        """Create project information display."""
        group = QGroupBox(
            "Project"
        )

        form = QFormLayout(
            group
        )

        self.filename_label = QLabel(
            "No data loaded"
        )

        self.point_count_label = QLabel(
            "—"
        )

        self.x_range_label = QLabel(
            "—"
        )

        self.y_range_label = QLabel(
            "—"
        )

        self.status_label = QLabel(
            "Ready to import X-Y data."
        )

        self.status_label.setWordWrap(
            True
        )

        form.addRow(
            "Dataset:",
            self.filename_label,
        )

        form.addRow(
            "Data points:",
            self.point_count_label,
        )

        form.addRow(
            "X range:",
            self.x_range_label,
        )

        form.addRow(
            "Y range:",
            self.y_range_label,
        )

        form.addRow(
            "Status:",
            self.status_label,
        )

        return group

    def _create_import_section(
        self,
    ) -> QGroupBox:
        """Create import-data controls."""
        group = QGroupBox(
            "Import Data"
        )

        layout = QVBoxLayout(
            group
        )

        self.import_button = QPushButton(
            "Import Data"
        )

        self.import_button.setProperty(
            "primary",
            True,
        )

        self.import_button.clicked.connect(
            self.import_requested.emit
        )

        self.import_separate_xy_button = QPushButton(
            "Import Separate X + Y"
        )

        self.import_separate_xy_button.setProperty(
            "primary",
            True,
        )

        self.import_separate_xy_button.setToolTip(
            "Import X values and Y values from two separate files."
        )

        self.import_separate_xy_button.clicked.connect(
            self.separate_xy_import_requested.emit
        )

        self.paste_data_button = QPushButton(
            "Paste Data"
        )

        self.paste_data_button.setProperty(
            "primary",
            True,
        )

        self.paste_data_button.setToolTip(
            "Type or paste X and Y values into a two-column grid."
        )

        self.paste_data_button.clicked.connect(
            self.paste_data_requested.emit
        )

        description = QLabel(
            "Use Import Data for a file containing both X and Y "
            "columns. Use Import Separate X + Y when X and Y "
            "values are stored in two different single-column files. "
            "Use Paste Data to type or paste values into a grid. "
            "Supported formats: CSV, TXT, DAT, and TSV."
        )

        description.setWordWrap(
            True
        )

        layout.addWidget(
            self.import_button
        )

        layout.addWidget(
            self.import_separate_xy_button
        )

        layout.addWidget(
            self.paste_data_button
        )

        layout.addWidget(
            description
        )

        return group

    def _create_roi_section(
        self,
    ) -> QGroupBox:
        """Create synchronized numeric controls for the selected ROI."""
        group = QGroupBox(
            "ROI"
        )

        form = QFormLayout(
            group
        )

        self.roi_start_spin = QDoubleSpinBox()

        self.roi_end_spin = QDoubleSpinBox()

        for spin in (
            self.roi_start_spin,
            self.roi_end_spin,
        ):
            spin.setRange(
                0.0,
                1.0,
            )

            spin.setDecimals(
                6
            )

            spin.setSingleStep(
                0.1
            )

            spin.setEnabled(
                False
            )

        self.roi_start_spin.setToolTip(
            "Left ROI boundary. Changing this value moves "
            "the left vertical ROI line on the plot."
        )

        self.roi_end_spin.setToolTip(
            "Right ROI boundary. Changing this value moves "
            "the right vertical ROI line on the plot."
        )

        self.roi_clear_button = QPushButton(
            "Clear ROI"
        )

        self.roi_clear_button.setProperty(
            "danger",
            True,
        )

        self.roi_clear_button.setEnabled(
            False
        )

        self.roi_info_label = QLabel(
            "Import data, then drag the ROI boundaries "
            "on the plot or enter Start and End values."
        )

        self.roi_info_label.setWordWrap(
            True
        )

        self.roi_info_label.setStyleSheet(
            "color: rgba(255, 255, 255, 177); font-size: 10px;"
        )

        self.roi_start_spin.editingFinished.connect(
            self._request_roi_bounds_change
        )

        self.roi_end_spin.editingFinished.connect(
            self._request_roi_bounds_change
        )

        self.roi_clear_button.clicked.connect(
            self.clear_roi_requested.emit
        )

        form.addRow(
            "Start:",
            self.roi_start_spin,
        )

        form.addRow(
            "End:",
            self.roi_end_spin,
        )

        form.addRow(
            "",
            self.roi_clear_button,
        )

        form.addRow(
            self.roi_info_label
        )

        return group

    def _request_roi_bounds_change(
        self,
        *_,
    ):
        """Emit current ROI numeric bounds after user adjustment."""
        if not (
            self.roi_start_spin.isEnabled()
            and self.roi_end_spin.isEnabled()
        ):
            return

        self.roi_bounds_changed.emit(
            float(
                self.roi_start_spin.value()
            ),
            float(
                self.roi_end_spin.value()
            ),
        )

    def _create_plot_settings_section(
        self,
    ) -> QGroupBox:
        """Create live 1D plot-style controls."""
        group = QGroupBox(
            "Plot Settings"
        )

        form = QFormLayout(
            group
        )

        self.plot_type_combo = QComboBox()

        self.plot_type_combo.addItems(
            [
                "Line",
                "Scatter",
                "Line + Scatter",
            ]
        )

        self.plot_type_combo.setCurrentText(
            self.settings.plot_type
        )

        self.title_edit = QLineEdit(
            self.settings.title
        )

        self.x_label_edit = QComboBox()

        self.x_label_edit.setEditable(
            True
        )

        self.x_label_edit.addItem(
            self.settings.x_label
        )

        for label in X_AXIS_LABEL_PRESETS:
            if label != self.settings.x_label:
                self.x_label_edit.addItem(
                    label
                )

        self.x_label_edit.setCurrentText(
            self.settings.x_label
        )


        self.y_label_edit = QComboBox()

        self.y_label_edit.setEditable(
            True
        )

        self.y_label_edit.addItem(
            self.settings.y_label
        )

        for label in Y_AXIS_LABEL_PRESETS:
            if label != self.settings.y_label:
                self.y_label_edit.addItem(
                    label
                )

        self.y_label_edit.setCurrentText(
            self.settings.y_label
        )

        self.mathtext_hint_label = QLabel(
            "Choose a common label or type your own. "
            "Presets change label text only; they do not "
            "convert the plotted data or units. Math text: "
            "cm$^{-1}$, CO$_2$, $\\lambda$ (nm)."
        )

        self.mathtext_hint_label.setWordWrap(
            True
        )

        self.mathtext_hint_label.setStyleSheet(
            "color: #666666; font-size: 10px;"
        )

        self.line_color_button = QPushButton(
            self.settings.line_color
        )

        self._set_color_button(
            self.line_color_button,
            self.settings.line_color,
        )

        self.line_width_spin = QDoubleSpinBox()

        self.line_width_spin.setRange(
            0.1,
            20.0,
        )

        self.line_width_spin.setDecimals(
            1
        )

        self.line_width_spin.setSingleStep(
            0.1
        )

        self.line_width_spin.setValue(
            self.settings.line_width
        )

        self.marker_color_button = QPushButton(
            self.settings.marker_color
        )

        self._set_color_button(
            self.marker_color_button,
            self.settings.marker_color,
        )

        self.marker_size_spin = QDoubleSpinBox()

        self.marker_size_spin.setRange(
            1.0,
            50.0,
        )

        self.marker_size_spin.setDecimals(
            1
        )

        self.marker_size_spin.setSingleStep(
            0.5
        )

        self.marker_size_spin.setValue(
            self.settings.marker_size
        )

        self.grid_check = QCheckBox(
            "Show grid"
        )

        self.settings.grid_visible = False

        self.grid_check.setChecked(
            False
        )

        self.legend_check = QCheckBox(
            "Show legend"
        )

        self.legend_check.setChecked(
            self.settings.legend_visible
        )

        self.plot_type_combo.currentTextChanged.connect(
            self._settings_changed
        )

        self.title_edit.textChanged.connect(
            self._settings_changed
        )

        self.x_label_edit.currentTextChanged.connect(
            self._settings_changed
        )

        self.y_label_edit.currentTextChanged.connect(
            self._settings_changed
        )

        self.line_color_button.clicked.connect(
            lambda: self._choose_color(
                "line"
            )
        )

        self.line_width_spin.valueChanged.connect(
            self._settings_changed
        )

        self.marker_color_button.clicked.connect(
            lambda: self._choose_color(
                "marker"
            )
        )

        self.marker_size_spin.valueChanged.connect(
            self._settings_changed
        )

        self.grid_check.stateChanged.connect(
            self._settings_changed
        )

        self.legend_check.stateChanged.connect(
            self._settings_changed
        )

        form.addRow(
            "Plot type:",
            self.plot_type_combo,
        )

        form.addRow(
            "Title:",
            self.title_edit,
        )

        form.addRow(
            "X label:",
            self.x_label_edit,
        )

        form.addRow(
            "Y label:",
            self.y_label_edit,
        )

        form.addRow(
            self.mathtext_hint_label
        )

        form.addRow(
            "Line color:",
            self.line_color_button,
        )

        form.addRow(
            "Line width:",
            self.line_width_spin,
        )

        form.addRow(
            "Marker color:",
            self.marker_color_button,
        )

        form.addRow(
            "Marker size:",
            self.marker_size_spin,
        )

        form.addRow(
            self.grid_check
        )

        form.addRow(
            self.legend_check
        )

        return group

    def _update_baseline_control_visibility(
        self,
        method: str,
    ):
        """Show controls applicable to the selected baseline method."""
        is_polynomial = method == "Polynomial"

        is_als = method == "ALS"

        self.baseline_degree_spin.setVisible(
            is_polynomial
        )

        self.als_lambda_spin.setVisible(
            is_als
        )

        self.als_asymmetry_spin.setVisible(
            is_als
        )

        self.als_iterations_spin.setVisible(
            is_als
        )


    def _get_baseline_options(
        self,
    ) -> dict:
        """Return all current baseline settings in one serializable dictionary."""
        return {
            "method": (
                self.baseline_method_combo.currentText()
            ),
            "scope": (
                self.baseline_scope_combo.currentText()
            ),
            "degree": int(
                self.baseline_degree_spin.value()
            ),
            "lambda": float(
                self.als_lambda_spin.value()
            ),
            "asymmetry": float(
                self.als_asymmetry_spin.value()
            ),
            "iterations": int(
                self.als_iterations_spin.value()
            ),
        }


    def _request_baseline_preview(
        self,
    ):
        """Request non-destructive baseline preview."""
        self.baseline_preview_requested.emit(
            self._get_baseline_options()
        )


    def _request_baseline_apply(
        self,
    ):
        """Request baseline application to the analysis state."""
        self.baseline_apply_requested.emit(
            self._get_baseline_options()
        )

    def _update_peak_control_labels(
        self,
        *_,
    ):
        """Display friendly descriptions for current peak-control settings."""
        height_value = (
            self.minimum_height_slider.value()
        )

        spacing_value = (
            self.peak_spacing_slider.value()
        )

        if height_value == 0:
            height_text = (
                "Automatic / no minimum"
            )

        else:
            height_text = (
                f"Strength: {height_value / 1000:.0%} "
                "of displayed Y range"
            )

        if spacing_value <= 10:
            spacing_text = (
                "Very close together"
            )

        elif spacing_value <= 35:
            spacing_text = (
                "Moderately separated"
            )

        elif spacing_value <= 70:
            spacing_text = (
                "Well separated"
            )

        else:
            spacing_text = (
                "Far apart"
            )

        self.minimum_height_value_label.setText(
            height_text
        )

        self.peak_spacing_value_label.setText(
            spacing_text
        )


    def _request_peak_detection(
        self,
    ):
        """Emit simplified peak-location detection options."""
        self.detect_peaks_requested.emit(
            {
                "scope": (
                    self.peak_scope_combo.currentText()
                ),
                "height_fraction": (
                    self.minimum_height_slider.value()
                    / 1000.0
                ),
                "spacing_level": int(
                    self.peak_spacing_slider.value()
                ),
                "ignore_sharp_noise": (
                    self.ignore_sharp_noise_check.isChecked()
                ),
            }
        )

    def _fit_options(self) -> dict:
        """Collect the visible ROI Peak Fitting options."""
        return {
            "model_name": (
                self.fit_model_combo.currentText()
            ),
            "fit_data_source": (
                self.fit_data_source_combo.currentText()
            ),
            "baseline_mode": (
                self.fit_baseline_combo.currentText()
            ),
            "peak_count": int(
                self.fit_peak_count_spin.value()
            ),
        }

    def _request_fit(
        self,
    ):
        """Emit fitting options, including manual seeds when chosen."""
        self.fit_pick_button.setChecked(
            False
        )

        options = self._fit_options()

        options["seeding"] = (
            self.fit_seeding_combo.currentText()
        )

        if options["seeding"] == "Manual":
            try:
                options["seed_parameters"] = (
                    self.fit_seed_table.read_seeds(
                        options["peak_count"],
                        options["model_name"] == "Pseudo-Voigt",
                    )
                )

            except ValueError as exc:
                options["seed_error"] = str(exc)

        self.run_fit_requested.emit(
            options
        )

    def _fit_seeding_changed(
        self,
        text: str,
    ):
        manual = text == "Manual"

        self.fit_seed_widget.setVisible(
            manual
        )

        if not manual:
            self.fit_pick_button.setChecked(
                False
            )

        if manual and self.fit_seed_table.rowCount() != int(
            self.fit_peak_count_spin.value()
        ):
            self._request_fit_seed_fill()

        self._emit_fit_seed_centers()

    def set_fit_seed_rows(
        self,
        seeds: list[dict],
    ):
        """Show automatic seeds in the table (called by the window)."""
        self.fit_seed_table.set_seeds(
            int(
                self.fit_peak_count_spin.value()
            ),
            seeds,
        )

        self._emit_fit_seed_centers()

    def _current_fit_seed_centers(self) -> list[float]:
        if self.fit_seeding_combo.currentText() != "Manual":
            return []

        centers = []

        for row in range(
            self.fit_seed_table.rowCount()
        ):
            item = self.fit_seed_table.item(
                row,
                0,
            )

            try:
                centers.append(
                    float(
                        item.text()
                    )
                )

            except (
                AttributeError,
                ValueError,
            ):
                continue

        return centers

    def _emit_fit_seed_centers(self):
        self.fit_seed_centers_changed.emit(
            self._current_fit_seed_centers()
        )

    def _fit_seed_item_changed(
        self,
        _item,
    ):
        if not self.fit_seed_table.syncing:
            self._emit_fit_seed_centers()

    def apply_picked_fit_center(
        self,
        x_value: float,
        _y_value: float = 0.0,
    ):
        """Set the selected row's center from a click on the preview."""
        table = self.fit_seed_table

        row = max(
            table.currentRow(),
            0,
        )

        if row >= table.rowCount():
            return

        table.syncing = True

        table.item(
            row,
            0,
        ).setText(
            f"{float(x_value):.6g}"
        )

        for column in (
            1,
            2,
        ):
            item = table.item(
                row,
                column,
            )

            if (
                item is not None
                and item.checkState()
                != Qt.CheckState.Checked
            ):
                item.setText(
                    ""
                )

        table.syncing = False

        table.setCurrentCell(
            min(
                row + 1,
                table.rowCount() - 1,
            ),
            0,
        )

        self._emit_fit_seed_centers()

    def set_fit_pick_checked(
        self,
        mode: str,
    ):
        """Keep the pick button in step with the toolbar mode."""
        self.fit_pick_button.blockSignals(
            True
        )

        self.fit_pick_button.setChecked(
            mode == "pick"
        )

        self.fit_pick_button.blockSignals(
            False
        )

    def _fit_seed_inputs_changed(
        self,
        *_args,
    ):
        if not self.fit_seed_widget.isHidden():
            self._request_fit_seed_fill()

    def _fit_model_changed_for_seeds(
        self,
        model_name: str,
    ):
        self.fit_seed_table.show_mixing(
            model_name == "Pseudo-Voigt"
        )

    def _request_fit_seed_fill(self):
        self.fit_seed_fill_requested.emit(
            self._fit_options()
        )

    def _create_baseline_section(
        self,
    ) -> QGroupBox:
        """Create baseline-correction controls."""
        group = QGroupBox(
            "Baseline Correction"
        )

        form = QFormLayout(
            group
        )

        self.baseline_method_combo = QComboBox()

        self.baseline_method_combo.addItems(
            [
                "None",
                "Linear",
                "Polynomial",
                "ALS",
            ]
        )

        self.baseline_scope_combo = QComboBox()

        self.baseline_scope_combo.addItems(
            [
                "Full Dataset",
                "Selected ROI",
            ]
        )

        self.baseline_degree_spin = QDoubleSpinBox()

        self.baseline_degree_spin.setRange(
            1,
            12,
        )

        self.baseline_degree_spin.setDecimals(
            0,
        )

        self.baseline_degree_spin.setValue(
            2,
        )

        self.als_lambda_spin = QDoubleSpinBox()

        self.als_lambda_spin.setRange(
            1.0,
            1e12,
        )

        self.als_lambda_spin.setDecimals(
            0,
        )

        self.als_lambda_spin.setValue(
            1e6,
        )

        self.als_lambda_spin.setSingleStep(
            1e5,
        )

        self.als_asymmetry_spin = QDoubleSpinBox()

        self.als_asymmetry_spin.setRange(
            0.0001,
            0.9999,
        )

        self.als_asymmetry_spin.setDecimals(
            4,
        )

        self.als_asymmetry_spin.setSingleStep(
            0.001,
        )

        self.als_asymmetry_spin.setValue(
            0.01,
        )

        self.als_iterations_spin = QDoubleSpinBox()

        self.als_iterations_spin.setRange(
            1,
            100,
        )

        self.als_iterations_spin.setDecimals(
            0,
        )

        self.als_iterations_spin.setValue(
            10,
        )

        self.baseline_preview_button = QPushButton(
            "Preview Baseline"
        )

        self.baseline_apply_button = QPushButton(
            "Apply Baseline"
        )

        self.baseline_apply_button.setProperty(
            "primary",
            True,
        )

        self.baseline_reset_button = QPushButton(
            "Reset Baseline"
        )

        self.baseline_reset_button.setProperty(
            "danger",
            True,
        )

        self.baseline_preview_button.setEnabled(
            False
        )

        self.baseline_apply_button.setEnabled(
            False
        )

        self.baseline_reset_button.setEnabled(
            False
        )

        self.baseline_info_label = QLabel(
            "Choose a method, preview it on the "
            "plot, then apply it to the analysis state."
        )

        self.baseline_info_label.setWordWrap(
            True
        )

        self.baseline_method_combo.currentTextChanged.connect(
            self._update_baseline_control_visibility
        )

        self.baseline_preview_button.clicked.connect(
            self._request_baseline_preview
        )

        self.baseline_apply_button.clicked.connect(
            self._request_baseline_apply
        )

        self.baseline_reset_button.clicked.connect(
            self.baseline_reset_requested.emit
        )

        form.addRow(
            "Method:",
            self.baseline_method_combo,
        )

        form.addRow(
            "Apply to:",
            self.baseline_scope_combo,
        )

        form.addRow(
            "Polynomial degree:",
            self.baseline_degree_spin,
        )

        form.addRow(
            "ALS lambda:",
            self.als_lambda_spin,
        )

        form.addRow(
            "ALS asymmetry:",
            self.als_asymmetry_spin,
        )

        form.addRow(
            "ALS iterations:",
            self.als_iterations_spin,
        )

        form.addRow(
            self.baseline_preview_button
        )

        form.addRow(
            self.baseline_apply_button
        )

        form.addRow(
            self.baseline_reset_button
        )

        form.addRow(
            self.baseline_info_label
        )

        self._update_baseline_control_visibility(
            self.baseline_method_combo.currentText()
        )

        return group


    def _create_peak_detection_section(
        self,
    ) -> QGroupBox:
        """Create plain-language peak-location detection controls."""
        group = QGroupBox(
            "Peak Detection"
        )

        layout = QVBoxLayout(
            group
        )

        description = QLabel(
            "Detects peak locations only. "
            "It does not fit any peak function."
        )

        description.setWordWrap(
            True
        )

        self.peak_scope_combo = QComboBox()

        self.peak_scope_combo.addItems(
            [
                "Full Dataset",
                "Selected ROI",
            ]
        )

        scope_form = QFormLayout()

        scope_form.addRow(
            "Detect in:",
            self.peak_scope_combo,
        )

        self.minimum_height_slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.minimum_height_slider.setRange(
            0,
            1000,
        )

        self.minimum_height_slider.setValue(
            0
        )

        self.minimum_height_value_label = QLabel(
            "Automatic / no minimum"
        )

        height_hint = QLabel(
            "Small bumps                 Tall spikes"
        )

        height_hint.setStyleSheet(
            "color: #666666; font-size: 10px;"
        )

        height_hint.setAlignment(
            Qt.AlignmentFlag.AlignHCenter
        )

        height_layout = QVBoxLayout()

        height_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        height_layout.addWidget(
            self.minimum_height_slider
        )

        height_layout.addWidget(
            height_hint
        )

        height_layout.addWidget(
            self.minimum_height_value_label
        )

        self.peak_spacing_slider = QSlider(
            Qt.Orientation.Horizontal
        )

        self.peak_spacing_slider.setRange(
            1,
            100,
        )

        self.peak_spacing_slider.setValue(
            1
        )

        self.peak_spacing_value_label = QLabel(
            "Very close together"
        )

        spacing_hint = QLabel(
            "Very close together          Far apart"
        )

        spacing_hint.setStyleSheet(
            "color: #666666; font-size: 10px;"
        )

        spacing_hint.setAlignment(
            Qt.AlignmentFlag.AlignHCenter
        )

        spacing_layout = QVBoxLayout()

        spacing_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        spacing_layout.addWidget(
            self.peak_spacing_slider
        )

        spacing_layout.addWidget(
            spacing_hint
        )

        spacing_layout.addWidget(
            self.peak_spacing_value_label
        )

        self.ignore_sharp_noise_check = QCheckBox(
            "Ignore sharp single-point noise spikes"
        )

        self.detect_peaks_button = QPushButton(
            "Detect Peaks"
        )

        self.detect_peaks_button.setProperty(
            "primary",
            True,
        )

        self.clear_peaks_button = QPushButton(
            "Clear Peaks"
        )

        self.clear_peaks_button.setProperty(
            "danger",
            True,
        )

        self.detect_peaks_button.setEnabled(
            False
        )

        self.clear_peaks_button.setEnabled(
            False
        )

        self.peak_count_label = QLabel(
            "No peaks detected."
        )

        self.peak_coordinates_label = QLabel(
            "Peak coordinates will appear here."
        )

        self.peak_coordinates_label.setWordWrap(
            True
        )

        self.peak_coordinates_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.minimum_height_slider.valueChanged.connect(
            self._update_peak_control_labels
        )

        self.peak_spacing_slider.valueChanged.connect(
            self._update_peak_control_labels
        )

        self.detect_peaks_button.clicked.connect(
            self._request_peak_detection
        )

        self.export_peaks_button = QPushButton(
            "Export Peaks CSV"
        )

        self.export_peaks_button.setEnabled(
            False
        )

        self.export_peaks_button.clicked.connect(
            self.export_peaks_requested.emit
        )

        self.clear_peaks_button.clicked.connect(
            self.clear_peaks_requested.emit
        )

        layout.addWidget(
            description
        )

        layout.addLayout(
            scope_form
        )

        layout.addWidget(
            QLabel(
                "Minimum Height"
            )
        )

        layout.addLayout(
            height_layout
        )

        layout.addWidget(
            QLabel(
                "Distance Between Peaks"
            )
        )

        layout.addLayout(
            spacing_layout
        )

        layout.addWidget(
            self.ignore_sharp_noise_check
        )

        layout.addWidget(
            self.detect_peaks_button
        )

        layout.addWidget(
            self.export_peaks_button
        )

        layout.addWidget(
            self.clear_peaks_button
        )

        layout.addWidget(
            self.peak_count_label
        )

        layout.addWidget(
            self.peak_coordinates_label
        )

        self._update_peak_control_labels()

        return group


    def _create_fitting_section(
        self,
    ) -> QGroupBox:
        """Create ROI peak-fitting controls independent of deconvolution."""
        group = QGroupBox(
            "ROI Peak Fitting"
        )

        form = QFormLayout(
            group
        )

        description = QLabel(
            "Fits selected ROI. If no ROI is active, "
            "the full dataset is fitted."
        )

        description.setWordWrap(
            True
        )

        self.fit_model_combo = QComboBox()

        self.fit_model_combo.addItems(
            [
                "Lorentzian",
                "Gaussian",
                "Pseudo-Voigt",
            ]
        )

        self.fit_data_source_combo = QComboBox()

        self.fit_data_source_combo.addItems(
            [
                "Raw ROI data",
                "Baseline-corrected ROI data",
            ]
        )

        self.fit_data_source_combo.setCurrentText(
            "Raw ROI data"
        )

        self.fit_data_source_hint = QLabel(
            "Raw ROI data fits a local baseline directly "
            "to the original signal. Baseline-corrected ROI "
            "data uses the currently applied main baseline "
            "correction first."
        )

        self.fit_data_source_hint.setWordWrap(
            True
        )

        self.fit_baseline_combo = QComboBox()

        self.fit_baseline_combo.addItems(
            [
                "Linear",
                "Constant",
                "None",
            ]
        )

        self.fit_baseline_combo.setCurrentText("Constant")

        self.fit_peak_count_spin = QDoubleSpinBox()

        self.fit_peak_count_spin.setRange(
            1,
            5,
        )

        self.fit_peak_count_spin.setDecimals(
            0,
        )

        self.fit_peak_count_spin.setValue(
            1,
        )

        self.fit_peak_count_label = QLabel(
            "Initial centers are selected from "
            "the strongest local peaks."
        )

        self.fit_peak_count_label.setWordWrap(
            True
        )

        self.fit_seeding_combo = QComboBox()

        self.fit_seeding_combo.addItems(
            [
                "Auto",
                "Manual",
            ]
        )

        self.fit_seed_widget = QWidget()

        fit_seed_layout = QVBoxLayout(
            self.fit_seed_widget
        )

        fit_seed_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        fit_seed_hint = QLabel(
            "Edit the starting values. Tick a cell to hold that "
            "value fixed. Blank height, FWHM or mixing values are "
            "estimated automatically."
        )

        fit_seed_hint.setWordWrap(
            True
        )

        self.fit_seed_table = SeedTable()

        self.fit_fill_seeds_button = QPushButton(
            "Fill Automatically"
        )

        fit_seed_layout.addWidget(
            fit_seed_hint
        )

        fit_seed_layout.addWidget(
            self.fit_seed_table
        )

        self.fit_pick_button = QPushButton(
            "Pick Centers on Preview"
        )

        self.fit_pick_button.setCheckable(
            True
        )

        self.fit_pick_button.toggled.connect(
            self.fit_pick_toggled.emit
        )

        self.fit_seed_table.itemChanged.connect(
            self._fit_seed_item_changed
        )

        fit_seed_layout.addWidget(
            self.fit_fill_seeds_button
        )

        fit_seed_layout.addWidget(
            self.fit_pick_button
        )

        self.fit_seed_widget.setVisible(
            False
        )

        self.fit_seeding_combo.currentTextChanged.connect(
            self._fit_seeding_changed
        )

        self.fit_peak_count_spin.valueChanged.connect(
            self._fit_seed_inputs_changed
        )

        self.fit_model_combo.currentTextChanged.connect(
            self._fit_model_changed_for_seeds
        )

        self.fit_fill_seeds_button.clicked.connect(
            self._request_fit_seed_fill
        )

        self._fit_model_changed_for_seeds(
            self.fit_model_combo.currentText()
        )

        self.run_fit_button = QPushButton(
            "Run ROI Fit"
        )

        self.run_fit_button.setProperty(
            "primary",
            True,
        )

        self.clear_fit_button = QPushButton(
            "Clear Fit"
        )

        self.clear_fit_button.setProperty(
            "danger",
            True,
        )

        self.run_fit_button.setEnabled(
            False
        )

        self.clear_fit_button.setEnabled(
            False
        )

        self.run_fit_button.clicked.connect(
            self._request_fit
        )

        self.clear_fit_button.clicked.connect(
            self.clear_fit_requested.emit
        )

        form.addRow(
            description
        )

        form.addRow(
            "Peak model:",
            self.fit_model_combo,
        )

        form.addRow(
            "Fit input:",
            self.fit_data_source_combo,
        )

        form.addRow(
            self.fit_data_source_hint
        )

        form.addRow(
            "Fit baseline:",
            self.fit_baseline_combo,
        )

        form.addRow(
            "Number of peaks:",
            self.fit_peak_count_spin,
        )

        form.addRow(
            self.fit_peak_count_label
        )

        form.addRow(
            "Seeding:",
            self.fit_seeding_combo,
        )

        form.addRow(
            self.fit_seed_widget
        )

        form.addRow(
            self.run_fit_button
        )

        form.addRow(
            self.clear_fit_button
        )

        return group

    def _create_deconvolution_section(
        self,
    ) -> QGroupBox:
        """Create entry point for the separate ROI deconvolution workbench."""
        group = QGroupBox(
            "Deconvolution"
        )

        layout = QVBoxLayout(
            group
        )

        description = QLabel(
            "Use the selected ROI to separate "
            "overlapping peaks in a dedicated "
            "deconvolution window."
        )

        description.setWordWrap(
            True
        )

        self.open_deconvolution_button = QPushButton(
            "Open ROI Deconvolution..."
        )

        self.open_deconvolution_button.setProperty(
            "primary",
            True,
        )

        self.open_deconvolution_button.setEnabled(
            False
        )

        self.deconvolution_status_label = QLabel(
            "Select an ROI on the main plot first."
        )

        self.deconvolution_status_label.setWordWrap(
            True
        )

        self.deconvolution_status_label.setStyleSheet(
            "color: #666666;"
        )

        self.open_deconvolution_button.clicked.connect(
            self.open_deconvolution_requested.emit
        )

        layout.addWidget(
            description
        )

        layout.addWidget(
            self.open_deconvolution_button
        )

        layout.addWidget(
            self.deconvolution_status_label
        )

        return group

    def _create_export_section(
        self,
    ) -> QGroupBox:
        """Create initial export buttons."""
        group = QGroupBox(
            "Export"
        )

        layout = QVBoxLayout(
            group
        )

        self.export_data_button = QPushButton(
            "Export Data CSV..."
        )

        self.export_figure_button = QPushButton(
            "Export Figure..."
        )

        self.export_data_button.setEnabled(
            False
        )

        self.export_figure_button.setEnabled(
            False
        )

        self.export_data_button.clicked.connect(
            self.export_data_requested.emit
        )

        self.export_figure_button.clicked.connect(
            self.export_figure_requested.emit
        )

        layout.addWidget(
            self.export_data_button
        )

        layout.addWidget(
            self.export_figure_button
        )

        return group

    def set_roi_controls(
        self,
        dataset: OneDDataset | None,
        start: float | None,
        end: float | None,
    ):
        """Synchronize ROI number fields with dataset range and analysis state."""
        if dataset is None:
            for spin in (
                self.roi_start_spin,
                self.roi_end_spin,
            ):
                blocker = QSignalBlocker(
                    spin
                )

                spin.setRange(
                    0.0,
                    1.0,
                )

                spin.setValue(
                    0.0
                )

                spin.setEnabled(
                    False
                )

                del blocker

            self.roi_clear_button.setEnabled(
                False
            )

            self.roi_info_label.setText(
                "Import data, then drag the ROI boundaries "
                "on the plot or enter Start and End values."
            )

            return

        x_min, x_max = dataset.x_range

        x_span = abs(
            x_max - x_min
        )

        if x_span == 0.0:
            step = 1.0

        else:
            step = max(
                x_span / 1000.0,
                1e-12,
            )

        active = (
            start is not None
            and end is not None
        )

        for spin in (
            self.roi_start_spin,
            self.roi_end_spin,
        ):
            blocker = QSignalBlocker(
                spin
            )

            spin.setRange(
                x_min,
                x_max,
            )

            spin.setSingleStep(
                step
            )

            spin.setEnabled(
                True
            )

            del blocker

        if active:
            left = min(
                float(start),
                float(end),
            )

            right = max(
                float(start),
                float(end),
            )

            self.roi_start_spin.blockSignals(
                True
            )

            self.roi_start_spin.setValue(
                left
            )

            self.roi_start_spin.blockSignals(
                False
            )

            self.roi_end_spin.blockSignals(
                True
            )

            self.roi_end_spin.setValue(
                right
            )

            self.roi_end_spin.blockSignals(
                False
            )

            self.roi_clear_button.setEnabled(
                True
            )

            self.roi_info_label.setText(
                "Drag the vertical boundaries or edit "
                "Start and End to adjust the selected ROI."
            )

        else:
            default_start = (
                x_min + 0.10 * (x_max - x_min)
            )

            default_end = (
                x_min + 0.90 * (x_max - x_min)
            )

            self.roi_start_spin.blockSignals(
                True
            )

            self.roi_start_spin.setValue(
                default_start
            )

            self.roi_start_spin.blockSignals(
                False
            )

            self.roi_end_spin.blockSignals(
                True
            )

            self.roi_end_spin.setValue(
                default_end
            )

            self.roi_end_spin.blockSignals(
                False
            )

            self.roi_clear_button.setEnabled(
                False
            )

            self.roi_info_label.setText(
                "Enter Start and End values to create an ROI, "
                "or drag ROI boundaries on the plot."
            )

    def set_dataset_summary(
        self,
        dataset: OneDDataset | None,
    ):
        """Update project summary and enable analysis tools after import."""
        if dataset is None:
            self.set_roi_controls(
                None,
                None,
                None,
            )

            self.filename_label.setText(
                "No data loaded"
            )

            self.point_count_label.setText(
                "—"
            )

            self.x_range_label.setText(
                "—"
            )

            self.y_range_label.setText(
                "—"
            )

            self.baseline_preview_button.setEnabled(
                False
            )

            self.baseline_apply_button.setEnabled(
                False
            )

            self.baseline_reset_button.setEnabled(
                False
            )

            self.detect_peaks_button.setEnabled(
                False
            )

            self.clear_peaks_button.setEnabled(
                False
            )

            self.run_fit_button.setEnabled(
                False
            )

            self.clear_fit_button.setEnabled(
                False
            )

            self.set_deconvolution_available(
                False,
                "Import data, then select an ROI on the plot.",
            )

            self.export_data_button.setEnabled(
                False
            )

            self.export_figure_button.setEnabled(
                False
            )

            self.set_peak_results(
                []
            )

            return

        dataset_identity = id(
            dataset
        )

        if (
            dataset_identity
            != self._axis_labels_dataset_id
        ):
            self.set_axis_label_defaults(
                dataset.x_label,
                dataset.y_label,
            )

            self._axis_labels_dataset_id = (
                dataset_identity
            )

        source_name = (
            dataset.dataset_name
            or "Untitled dataset"
        )

        self.filename_label.setText(
            source_name
        )

        self.point_count_label.setText(
            str(
                dataset.point_count
            )
        )

        x_min, x_max = dataset.x_range

        y_min, y_max = dataset.y_range

        x_unit = (
            f" {dataset.x_unit}"
            if dataset.x_unit
            else ""
        )

        y_unit = (
            f" {dataset.y_unit}"
            if dataset.y_unit
            else ""
        )

        self.x_range_label.setText(
            f"{x_min:.6g} to {x_max:.6g}"
            f"{x_unit}"
        )

        self.y_range_label.setText(
            f"{y_min:.6g} to {y_max:.6g}"
            f"{y_unit}"
        )

        self.baseline_preview_button.setEnabled(
            True
        )

        self.baseline_apply_button.setEnabled(
            True
        )

        self.baseline_reset_button.setEnabled(
            True
        )

        self.detect_peaks_button.setEnabled(
            True
        )

        self.clear_peaks_button.setEnabled(
            True
        )

        self.run_fit_button.setEnabled(
            True
        )

        self.clear_fit_button.setEnabled(
            False
        )

        self.set_deconvolution_available(
            False,
            "Drag both ROI boundaries to define "
            "a fitting region.",
        )

        self.export_data_button.setEnabled(
            True
        )

        self.export_figure_button.setEnabled(
            True
        )

        self.set_status(
            "X-Y data loaded successfully. "
            "Drag ROI boundaries directly on the plot."
        )

    def set_deconvolution_available(
        self,
        available: bool,
        message: str,
    ):
        """Enable ROI deconvolution only when a usable ROI exists."""
        self.open_deconvolution_button.setEnabled(
            bool(available)
        )

        self.deconvolution_status_label.setText(
            str(message)
        )

    def set_peak_results(
        self,
        peaks,
    ):
        """Display detected peak locations as ordered X-Y coordinate pairs."""
        peak_list = list(
            peaks or []
        )

        self.export_peaks_button.setEnabled(
            bool(peak_list)
        )

        if not peak_list:
            self.peak_count_label.setText(
                "No peaks detected."
            )

            self.peak_coordinates_label.setText(
                "Peak coordinates will appear here."
            )

            return

        self.peak_count_label.setText(
            f"Detected {len(peak_list)} peak(s)"
        )

        coordinate_lines = []

        for number, peak in enumerate(
            peak_list,
            start=1,
        ):
            coordinate_lines.append(
                f"P{number}: "
                f"({peak.x_position:.6g}, "
                f"{peak.y_position:.6g})"
            )

        self.peak_coordinates_label.setText(
            "\n".join(
                coordinate_lines
            )
        )

    def _set_editable_combo_text(
        self,
        combo: QComboBox,
        text: str,
    ):
        """Select or add text in an editable axis-label combo box."""
        label = str(
            text
        ).strip()

        if not label:
            return

        index = combo.findText(
            label
        )

        if index < 0:
            combo.insertItem(
                0,
                label,
            )

        combo.setCurrentText(
            label
        )

        self._settings_changed()


    def set_axis_label_defaults(
        self,
        x_label: str,
        y_label: str,
    ):
        """Set axis labels from the newly imported dataset."""
        self._set_editable_combo_text(
            self.x_label_edit,
            x_label,
        )

        self._set_editable_combo_text(
            self.y_label_edit,
            y_label,
        )

    def get_plot_settings(
        self,
    ) -> OneDPlotSettings:
        """Return current live 1D plot settings."""
        return self.settings

    def _settings_changed(self, *_):
        """Update stored settings and emit a live redraw signal."""
        self.settings.plot_type = (
            self.plot_type_combo.currentText()
        )

        self.settings.title = (
            self.title_edit.text()
        )

        self.settings.x_label = (
            self.x_label_edit.currentText().strip()
        )

        self.settings.y_label = (
            self.y_label_edit.currentText().strip()
        )

        self.settings.line_width = (
            self.line_width_spin.value()
        )

        self.settings.marker_size = (
            self.marker_size_spin.value()
        )

        self.settings.grid_visible = (
            self.grid_check.isChecked()
        )

        self.settings.legend_visible = (
            self.legend_check.isChecked()
        )

        self._emit_plot_settings()

    def _set_color_button(
        self,
        button: QPushButton,
        color: str,
    ):
        """Store and visibly display one selected color."""
        button.setProperty(
            "color_value",
            color,
        )

        button.setText(
            color
        )

        button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {color};
                border: 1px solid #555555;
                min-height: 24px;
            }}
            """
        )

    def _choose_color(
        self,
        target: str,
    ):
        """Open a color dialog for a line or marker color."""
        if target == "line":
            button = self.line_color_button

        elif target == "marker":
            button = self.marker_color_button

        else:
            raise ValueError(
                f"Unknown color target: {target}"
            )

        current_color = (
            button.property("color_value")
            or "black"
        )

        selected = QColorDialog.getColor(
            QColor(current_color),
            self,
            "Choose plot color",
        )

        if not selected.isValid():
            return

        color = selected.name()

        self._set_color_button(
            button,
            color,
        )

        if target == "line":
            self.settings.line_color = color

        else:
            self.settings.marker_color = color

        self._emit_plot_settings()

    def _emit_plot_settings(self):
        """Emit plot settings unless controls are still building."""
        if self._building:
            return

        self.plot_settings_changed.emit(
            self.settings
        )

    def set_status(
        self,
        message: str,
    ):
        """Update project processing-state text."""
        self.status_label.setText(
            message
        )