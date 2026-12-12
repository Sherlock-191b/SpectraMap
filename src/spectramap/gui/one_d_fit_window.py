# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import csv
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QColor,
    QFont,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QColorDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from matplotlib.colors import is_color_like
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure

from ..core.one_d_data_models import (
    OneDPeakFitResult,
)

from .fill_style import (
    VIEW_FIT,
    FillControls,
    FillSettings,
    draw_peak_fill,
    shows_components,
    shows_fit,
)

from .plot_tools import PlotToolbar, build_plot_panel

from .one_d_controls import (
    X_AXIS_LABEL_PRESETS,
    Y_AXIS_LABEL_PRESETS,
)


class OneDFitWindow(QMainWindow):
    """Show one fit result with live publication-style plot controls."""

    def __init__(
        self,
        x_values,
        y_values,
        fit_result: OneDPeakFitResult,
        x_label: str,
        y_label: str,
        title: str,
        roi_bounds: tuple[float, float] | None = None,
        baseline_mode: str = "None",
        x_unit: str = "",
        y_unit: str = "",
        parent=None,
    ):
        super().__init__(parent)

        self.x_values = np.asarray(
            x_values,
            dtype=float,
        ).reshape(-1)

        self.y_values = np.asarray(
            y_values,
            dtype=float,
        ).reshape(-1)

        self.fit_result = fit_result

        self.default_title = str(
            title
        )

        self.default_x_label = str(
            x_label
        )

        self.default_y_label = str(
            y_label
        )

        self.roi_bounds = (
            (
                float(
                    min(
                        roi_bounds
                    )
                ),
                float(
                    max(
                        roi_bounds
                    )
                ),
            )
            if roi_bounds is not None
            else None
        )

        self.baseline_mode = str(
            baseline_mode
        ).strip()

        self.x_unit = str(
            x_unit
        ).strip()

        self.y_unit = str(
            y_unit
        ).strip()


        self.setWindowTitle(
            "ROI Peak Fit Results"
        )

        self.resize(
            1180,
            780,
        )

        self._create_ui()

        self._draw_plot()

    def _create_ui(self):
        """Create plot, scrollable settings, and fit-summary panels."""
        central = QWidget(
            self
        )

        layout = QVBoxLayout(
            central
        )

        layout.setContentsMargins(
            6,
            6,
            6,
            6,
        )

        layout.setSpacing(
            6
        )

        splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        self.figure = Figure(
            figsize=(8, 6),
            layout="tight",
        )

        self.axes = self.figure.add_subplot(
            111
        )

        self.canvas = FigureCanvasQTAgg(
            self.figure
        )

        self.plot_toolbar = PlotToolbar(
            self.canvas,
            lambda: self.axes,
            self._draw_plot,
            lambda: (self.x_values, self.y_values),
        )

        self.settings_scroll_area = QScrollArea(
            self
        )

        self.settings_scroll_area.setWidgetResizable(
            True
        )

        self.settings_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.settings_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.settings_panel = self._create_settings_panel()

        self.settings_scroll_area.setWidget(
            self.settings_panel
        )

        splitter.addWidget(
            build_plot_panel(
                self.canvas,
                self.plot_toolbar,
            )
        )

        splitter.addWidget(
            self.settings_scroll_area
        )

        splitter.setStretchFactor(
            0,
            1,
        )

        splitter.setStretchFactor(
            1,
            0,
        )

        splitter.setSizes(
            [
                830,
                350,
            ]
        )

        layout.addWidget(
            splitter,
            1,
        )

        layout.addWidget(
            self._create_results_panel()
        )

        self.setCentralWidget(
            central
        )

    def _create_settings_panel(
        self,
    ) -> QWidget:
        """Create all scrollable figure-style and export sections."""
        panel = QWidget()

        layout = QVBoxLayout(
            panel
        )

        layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        layout.setSpacing(
            8
        )

        layout.addWidget(
            self._create_text_axes_group()
        )

        layout.addWidget(
            self._create_legend_group()
        )

        layout.addWidget(
            self._create_data_group()
        )

        self.fill_controls = FillControls(view=VIEW_FIT)

        self.fill_controls.changed.connect(
            self._draw_plot
        )

        layout.addWidget(
            self.fill_controls
        )

        layout.addWidget(
            self._create_total_fit_group()
        )

        layout.addWidget(
            self._create_components_group()
        )

        layout.addWidget(
            self._create_baseline_residual_group()
        )

        layout.addWidget(
            self._create_export_group()
        )

        layout.addStretch(
            1
        )

        return panel

    def _create_color_picker(
        self,
        initial_color: str,
    ):
        """Create a text field and clickable swatch for a plot color."""
        container = QWidget()

        layout = QHBoxLayout(
            container
        )

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        layout.setSpacing(
            4
        )

        color_edit = QLineEdit(
            initial_color
        )

        color_button = QPushButton()

        color_button.setFixedWidth(
            34
        )

        color_button.setToolTip(
            "Choose color"
        )

        self._update_color_button(
            color_button,
            initial_color,
        )

        color_button.clicked.connect(
            lambda: self._choose_color(
                color_edit,
                color_button,
            )
        )

        color_edit.textChanged.connect(
            lambda value: self._update_color_button(
                color_button,
                value,
            )
        )

        layout.addWidget(
            color_edit,
            1,
        )

        layout.addWidget(
            color_button,
            0,
        )

        return container, color_edit, color_button


    def _choose_color(
        self,
        color_edit: QLineEdit,
        color_button: QPushButton,
    ):
        """Open a palette dialog and apply one selected color."""
        current_color = QColor(
            color_edit.text().strip()
        )

        if not current_color.isValid():
            current_color = QColor(
                "#120601"
            )

        selected = QColorDialog.getColor(
            current_color,
            self,
            "Choose Plot Color",
        )

        if not selected.isValid():
            return

        color_edit.setText(
            selected.name()
        )

        self._update_color_button(
            color_button,
            selected.name(),
        )

        self._draw_plot()


    def _update_color_button(
        self,
        button: QPushButton,
        color_text: str,
    ):
        """Display selected valid color on its palette swatch button."""
        candidate = QColor(
            str(
                color_text
            ).strip()
        )

        if not candidate.isValid():
            candidate = QColor(
                "#FFFFFF"
            )

        button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {candidate.name()};
                border: 1px solid #555555;
                min-width: 28px;
                min-height: 22px;
            }}
            """
        )

    def _create_text_axes_group(
        self,
    ) -> QGroupBox:
        """Create title, axes, ticks, and grid controls."""
        group = QGroupBox(
            "Text and Axes"
        )

        form = QFormLayout(
            group
        )

        self.title_edit = QLineEdit(
            self.default_title
        )

        self.x_label_edit = QComboBox()

        self.x_label_edit.setEditable(
            True
        )

        self.x_label_edit.addItem(
            self.default_x_label
        )

        for label in X_AXIS_LABEL_PRESETS:
            if label != self.default_x_label:
                self.x_label_edit.addItem(
                    label
                )

        self.x_label_edit.setCurrentText(
            self.default_x_label
        )


        self.y_label_edit = QComboBox()

        self.y_label_edit.setEditable(
            True
        )

        self.y_label_edit.addItem(
            self.default_y_label
        )

        for label in Y_AXIS_LABEL_PRESETS:
            if label != self.default_y_label:
                self.y_label_edit.addItem(
                    label
                )

        self.y_label_edit.setCurrentText(
            self.default_y_label
        )

        self.mathtext_help_label = QLabel(
            "Math text supported: use $...$ around "
            "expressions. Examples: cm$^{-1}$, "
            "CO$_2$, $\\lambda$ (nm), $I_{max}$."
        )

        self.mathtext_help_label.setWordWrap(
            True
        )

        self.mathtext_help_label.setStyleSheet(
            "color: #666666; font-size: 10px;"
        )

        self.title_font_size_spin = QDoubleSpinBox()

        self.title_font_size_spin.setRange(
            6,
            48,
        )

        self.title_font_size_spin.setValue(
            16,
        )

        self.title_bold_check = QCheckBox(
            "Bold title"
        )

        self.title_bold_check.setChecked(
            True
        )

        self.title_italic_check = QCheckBox(
            "Italic title"
        )

        self.x_label_font_size_spin = QDoubleSpinBox()

        self.x_label_font_size_spin.setRange(
            6,
            40,
        )

        self.x_label_font_size_spin.setValue(
            12,
        )

        self.y_label_font_size_spin = QDoubleSpinBox()

        self.y_label_font_size_spin.setRange(
            6,
            40,
        )

        self.y_label_font_size_spin.setValue(
            12,
        )

        self.axis_label_bold_check = QCheckBox(
            "Bold X and Y labels"
        )

        self.tick_font_size_spin = QDoubleSpinBox()

        self.tick_font_size_spin.setRange(
            6,
            32,
        )

        self.tick_font_size_spin.setValue(
            10,
        )

        self.tick_bold_check = QCheckBox(
            "Bold axis numbers"
        )

        (
            self.frame_color_picker,
            self.frame_color_edit,
            self.frame_color_button,
        ) = self._create_color_picker(
            "#120601"
        )

        self.frame_width_spin = QDoubleSpinBox()

        self.frame_width_spin.setRange(
            0.1,
            8.0,
        )

        self.frame_width_spin.setValue(
            1.0,
        )

        self.grid_check = QCheckBox(
            "Show grid"
        )

        self.grid_check.setChecked(
            False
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
            self.mathtext_help_label
        )

        form.addRow(
            "Title size:",
            self.title_font_size_spin,
        )

        form.addRow(
            self.title_bold_check
        )

        form.addRow(
            self.title_italic_check
        )

        form.addRow(
            "X label size:",
            self.x_label_font_size_spin,
        )

        form.addRow(
            "Y label size:",
            self.y_label_font_size_spin,
        )

        form.addRow(
            self.axis_label_bold_check
        )

        form.addRow(
            "Axis-number size:",
            self.tick_font_size_spin,
        )

        form.addRow(
            self.tick_bold_check
        )

        form.addRow(
            "Frame color:",
            self.frame_color_picker,
        )

        form.addRow(
            "Frame thickness:",
            self.frame_width_spin,
        )

        form.addRow(
            self.grid_check
        )

        self._connect_redraw_signals(
            [
                self.title_edit,
                self.x_label_edit,
                self.y_label_edit,
                self.title_font_size_spin,
                self.title_bold_check,
                self.title_italic_check,
                self.x_label_font_size_spin,
                self.y_label_font_size_spin,
                self.axis_label_bold_check,
                self.tick_font_size_spin,
                self.tick_bold_check,
                self.frame_color_edit,
                self.frame_width_spin,
                self.grid_check,
            ]
        )

        return group

    def _create_legend_group(
        self,
    ) -> QGroupBox:
        """Create legend controls."""
        group = QGroupBox(
            "Legend"
        )

        form = QFormLayout(
            group
        )

        self.legend_check = QCheckBox(
            "Show legend"
        )

        self.legend_check.setChecked(
            True
        )

        self.legend_position_combo = QComboBox()

        self.legend_position_combo.addItems(
            [
                "Best",
                "Upper Right",
                "Upper Left",
                "Lower Right",
                "Lower Left",
                "Center Right",
                "Center Left",
                "Upper Center",
                "Lower Center",
            ]
        )

        self.legend_font_size_spin = QDoubleSpinBox()

        self.legend_font_size_spin.setRange(
            6,
            30,
        )

        self.legend_font_size_spin.setValue(
            9,
        )

        self.legend_bold_check = QCheckBox(
            "Bold legend text"
        )

        form.addRow(
            self.legend_check
        )

        form.addRow(
            "Position:",
            self.legend_position_combo,
        )

        form.addRow(
            "Text size:",
            self.legend_font_size_spin,
        )

        form.addRow(
            self.legend_bold_check
        )

        self._connect_redraw_signals(
            [
                self.legend_check,
                self.legend_position_combo,
                self.legend_font_size_spin,
                self.legend_bold_check,
            ]
        )

        return group

    def _create_data_group(
        self,
    ) -> QGroupBox:
        """Create original-data display controls."""
        group = QGroupBox(
            "Original Data"
        )

        form = QFormLayout(
            group
        )

        self.data_visible_check = QCheckBox(
            "Show original data"
        )

        self.data_visible_check.setChecked(
            True
        )

        self.data_marker_combo = QComboBox()

        self.data_marker_combo.addItems(
            [
                "Circle",
                "Square",
                "Triangle Up",
                "Triangle Down",
                "Diamond",
                "Plus",
                "Cross",
                "No Marker",
            ]
        )

        self.data_marker_size_spin = QDoubleSpinBox()

        self.data_marker_size_spin.setRange(
            1,
            30,
        )

        self.data_marker_size_spin.setValue(
            4,
        )

        (
            self.data_color_picker,
            self.data_color_edit,
            self.data_color_button,
        ) = self._create_color_picker(
            "#120601"
        )

        self.data_line_check = QCheckBox(
            "Connect data points"
        )

        self.data_line_check.setChecked(
            True
        )

        self.data_line_style_combo = QComboBox()

        self.data_line_style_combo.addItems(
            [
                "Dotted",
                "Dashed",
                "Dash-dot",
                "Solid",
                "No Line",
            ]
        )

        self.data_line_width_spin = QDoubleSpinBox()

        self.data_line_width_spin.setRange(
            0.1,
            10.0,
        )

        self.data_line_width_spin.setValue(
            1.2,
        )

        form.addRow(
            self.data_visible_check
        )

        form.addRow(
            "Marker:",
            self.data_marker_combo,
        )

        form.addRow(
            "Marker size:",
            self.data_marker_size_spin,
        )

        form.addRow(
            "Data color:",
            self.data_color_picker,
        )

        form.addRow(
            self.data_line_check
        )

        form.addRow(
            "Line type:",
            self.data_line_style_combo,
        )

        form.addRow(
            "Line thickness:",
            self.data_line_width_spin,
        )

        self._connect_redraw_signals(
            [
                self.data_visible_check,
                self.data_marker_combo,
                self.data_marker_size_spin,
                self.data_color_edit,
                self.data_line_check,
                self.data_line_style_combo,
                self.data_line_width_spin,
            ]
        )

        return group

    def _create_total_fit_group(
        self,
    ) -> QGroupBox:
        """Create total-fit display controls."""
        group = QGroupBox(
            "Total Fit"
        )

        form = QFormLayout(
            group
        )

        self.total_fit_visible_check = QCheckBox(
            "Show total fit"
        )

        self.total_fit_visible_check.setChecked(
            True
        )

        (
            self.total_fit_color_picker,
            self.total_fit_color_edit,
            self.total_fit_color_button,
        ) = self._create_color_picker(
            "#D62728"
        )

        self.total_fit_line_style_combo = QComboBox()

        self.total_fit_line_style_combo.addItems(
            [
                "Solid",
                "Dashed",
                "Dash-dot",
                "Dotted",
            ]
        )

        self.total_fit_line_width_spin = QDoubleSpinBox()

        self.total_fit_line_width_spin.setRange(
            0.1,
            12.0,
        )

        self.total_fit_line_width_spin.setValue(
            2.2,
        )

        form.addRow(
            self.total_fit_visible_check
        )

        form.addRow(
            "Fit color:",
            self.total_fit_color_picker,
        )

        form.addRow(
            "Line type:",
            self.total_fit_line_style_combo,
        )

        form.addRow(
            "Line thickness:",
            self.total_fit_line_width_spin,
        )

        self._connect_redraw_signals(
            [
                self.total_fit_visible_check,
                self.total_fit_color_edit,
                self.total_fit_line_style_combo,
                self.total_fit_line_width_spin,
            ]
        )

        return group

    def _create_components_group(
        self,
    ) -> QGroupBox:
        """Create individual peak-component display controls."""
        group = QGroupBox(
            "Individual Peaks"
        )

        form = QFormLayout(
            group
        )

        self.components_visible_check = QCheckBox(
            "Show individual peaks"
        )

        self.components_visible_check.setChecked(
            False
        )

        self.components_color_combo = QComboBox()

        self.components_color_combo.addItems(
            [
                "Automatic Colors",
                "Blue",
                "Green",
                "Purple",
                "Orange",
                "Gray",
                "Black",
            ]
        )

        self.components_line_style_combo = QComboBox()

        self.components_line_style_combo.addItems(
            [
                "Dashed",
                "Solid",
                "Dash-dot",
                "Dotted",
            ]
        )

        self.components_line_width_spin = QDoubleSpinBox()

        self.components_line_width_spin.setRange(
            0.1,
            10.0,
        )

        self.components_line_width_spin.setValue(
            1.4,
        )

        form.addRow(
            self.components_visible_check
        )

        form.addRow(
            "Color scheme:",
            self.components_color_combo,
        )

        form.addRow(
            "Line type:",
            self.components_line_style_combo,
        )

        form.addRow(
            "Line thickness:",
            self.components_line_width_spin,
        )

        self._connect_redraw_signals(
            [
                self.components_visible_check,
                self.components_color_combo,
                self.components_line_style_combo,
                self.components_line_width_spin,
            ]
        )

        return group

    def _create_baseline_residual_group(
        self,
    ) -> QGroupBox:
        """Create fit-baseline and residual display controls."""
        group = QGroupBox(
            "Baseline and Residual"
        )

        form = QFormLayout(
            group
        )

        self.baseline_visible_check = QCheckBox(
            "Show fit baseline"
        )

        self.baseline_visible_check.setChecked(
            True
        )

        (
            self.baseline_color_picker,
            self.baseline_color_edit,
            self.baseline_color_button,
        ) = self._create_color_picker(
            "#E67E22"
        )

        self.baseline_line_style_combo = QComboBox()

        self.baseline_line_style_combo.addItems(
            [
                "Dotted",
                "Dashed",
                "Solid",
                "Dash-dot",
            ]
        )

        self.baseline_line_width_spin = QDoubleSpinBox()

        self.baseline_line_width_spin.setRange(
            0.1,
            10.0,
        )

        self.baseline_line_width_spin.setValue(
            1.4,
        )

        self.residual_check = QCheckBox(
            "Show residual"
        )

        self.residual_check.setChecked(
            False
        )

        (
            self.residual_color_picker,
            self.residual_color_edit,
            self.residual_color_button,
        ) = self._create_color_picker(
            "#777777"
        )

        self.residual_line_style_combo = QComboBox()

        self.residual_line_style_combo.addItems(
            [
                "Dotted",
                "Dashed",
                "Solid",
                "Dash-dot",
            ]
        )

        self.residual_line_width_spin = QDoubleSpinBox()

        self.residual_line_width_spin.setRange(
            0.1,
            10.0,
        )

        self.residual_line_width_spin.setValue(
            1.2,
        )

        form.addRow(
            self.baseline_visible_check
        )

        form.addRow(
            "Baseline color:",
            self.baseline_color_picker,
        )

        form.addRow(
            "Baseline line type:",
            self.baseline_line_style_combo,
        )

        form.addRow(
            "Baseline thickness:",
            self.baseline_line_width_spin,
        )

        form.addRow(
            self.residual_check
        )

        form.addRow(
            "Residual color:",
            self.residual_color_picker,
        )

        form.addRow(
            "Residual line type:",
            self.residual_line_style_combo,
        )

        form.addRow(
            "Residual thickness:",
            self.residual_line_width_spin,
        )

        self._connect_redraw_signals(
            [
                self.baseline_visible_check,
                self.baseline_color_edit,
                self.baseline_line_style_combo,
                self.baseline_line_width_spin,
                self.residual_check,
                self.residual_color_edit,
                self.residual_line_style_combo,
                self.residual_line_width_spin,
            ]
        )

        return group

    def _create_export_group(
        self,
    ) -> QGroupBox:
        """Create fit-preview and fit-data export controls."""
        group = QGroupBox(
            "Export"
        )

        form = QFormLayout(
            group
        )

        self.export_dpi_spin = QSpinBox()

        self.export_dpi_spin.setRange(
            100,
            1200,
        )

        self.export_dpi_spin.setSingleStep(
            50,
        )

        self.export_dpi_spin.setValue(
            300,
        )

        self.export_figure_button = QPushButton(
            "Export Current Preview..."
        )

        self.export_csv_button = QPushButton(
            "Export Fit Data CSV..."
        )

        self.export_figure_button.clicked.connect(
            self._export_current_figure_safely
        )

        self.export_csv_button.clicked.connect(
            self._export_fit_csv_safely
        )

        form.addRow(
            "Image DPI:",
            self.export_dpi_spin,
        )

        form.addRow(
            self.export_figure_button
        )

        form.addRow(
            self.export_csv_button
        )

        return group

    def _connect_redraw_signals(
        self,
        widgets,
    ):
        """Connect supported Qt widgets to a live plot redraw."""
        for widget in widgets:
            if isinstance(
                widget,
                QLineEdit,
            ):
                widget.textChanged.connect(
                    self._draw_plot
                )

            elif isinstance(
                widget,
                QComboBox,
            ):
                widget.currentTextChanged.connect(
                    self._draw_plot
                )

            elif isinstance(
                widget,
                QDoubleSpinBox,
            ):
                widget.valueChanged.connect(
                    self._draw_plot
                )

            elif isinstance(
                widget,
                QCheckBox,
            ):
                widget.stateChanged.connect(
                    self._draw_plot
                )

    def _create_results_panel(
        self,
    ) -> QWidget:
        """Create one readable and copyable fit-results report."""
        panel = QWidget()

        layout = QVBoxLayout(
            panel
        )

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        layout.setSpacing(
            6
        )

        header_layout = QHBoxLayout()

        report_title = QLabel(
            "Fit Results"
        )

        report_title.setStyleSheet(
            "font-weight: bold;"
        )

        self.copy_results_button = QPushButton(
            "Copy Results to Clipboard"
        )

        self.copy_results_button.setProperty(
            "primary",
            True,
        )

        self.copy_results_button.clicked.connect(
            self._copy_fit_results
        )

        header_layout.addWidget(
            report_title
        )

        header_layout.addStretch(
            1
        )

        header_layout.addWidget(
            self.copy_results_button
        )

        self.fit_report_text = QPlainTextEdit()

        self.fit_report_text.setReadOnly(
            True
        )

        self.fit_report_text.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.NoWrap
        )

        self.fit_report_text.setFont(
            QFont(
                "Consolas",
                10,
            )
        )

        self.fit_report_text.setPlainText(
            self._build_fit_report()
        )

        layout.addLayout(
            header_layout
        )

        layout.addWidget(
            self.fit_report_text
        )

        return panel

    def _copy_fit_results(
        self,
    ):
        """Copy the complete plain-text fit report to the system clipboard."""
        report = self._build_fit_report()

        QApplication.clipboard().setText(
            report
        )

        self.copy_results_button.setText(
            "Copied"
        )

        self.statusBar().showMessage(
            "Fit results copied to clipboard.",
            3000,
        )


    def _build_fit_report(
        self,
    ) -> str:
        """Build a readable plain-text report for the current fit."""
        divider = (
            "═" * 51
        )

        section_divider = (
            "─" * 51
        )

        x_unit = self._report_unit(
            self.x_unit,
            self.default_x_label,
        )

        y_unit = self._report_unit(
            self.y_unit,
            self.default_y_label,
        )

        lines = [
            divider,
            "FIT RESULTS",
            divider,
            "",
            (
                "Selected Region: "
                f"{self._format_region(x_unit)}"
            ),
            (
                "Data Points: "
                f"{self.x_values.size}"
            ),
            (
                "Baseline: "
                f"{self.baseline_mode or 'None'}"
            ),
            (
                "Peak Model: "
                f"{self.fit_result.model_name or 'Unavailable'}"
            ),
            (
                "Overall Fit R²: "
                f"{self._format_fixed(
                    self.fit_result.r_squared,
                    4,
                )}"
            ),
        ]

        if self.fit_result.rmse is not None:
            lines.append(
                (
                    "RMSE: "
                    f"{self._format_number(
                        self.fit_result.rmse
                    )}"
                )
            )

        if self.fit_result.aic is not None:
            lines.append(
                (
                    "AIC: "
                    f"{self._format_number(
                        self.fit_result.aic
                    )}"
                )
            )

        if self.fit_result.bic is not None:
            lines.append(
                (
                    "BIC: "
                    f"{self._format_number(
                        self.fit_result.bic
                    )}"
                )
            )

        for peak in self.fit_result.peak_results:
            lines.extend(
                [
                    "",
                    section_divider,
                    f"Peak {peak.peak_number}",
                    section_divider,
                    (
                        "Position:  "
                        f"{self._format_number(
                            peak.center
                        )}"
                        f"{self._with_unit(x_unit)}"
                    ),
                    (
                        "Height:    "
                        f"{self._format_number(
                            peak.height
                        )}"
                        f"{self._with_unit(y_unit)}"
                    ),
                    (
                        "FWHM:      "
                        f"{self._format_number(
                            peak.fwhm
                        )}"
                        f"{self._with_unit(x_unit)}"
                    ),
                    (
                        "Area:      "
                        f"{self._format_number(
                            peak.area
                        )}"
                        f"{self._area_unit(
                            x_unit,
                            y_unit,
                        )}"
                    ),
                    (
                        "Equation:  "
                        f"{self._peak_equation(
                            peak
                        )}"
                    ),
                ]
            )

        warnings = list(
            self.fit_result.warnings
        )

        if self.fit_result.error_message:
            warnings.append(
                self.fit_result.error_message
            )

        if warnings:
            lines.extend(
                [
                    "",
                    section_divider,
                    "Warnings",
                    section_divider,
                ]
            )

            lines.extend(
                f"• {warning}"
                for warning in warnings
            )

        lines.extend(
            [
                "",
                divider,
            ]
        )

        return "\n".join(
            lines
        )


    def _format_region(
        self,
        x_unit: str,
    ) -> str:
        """Return selected X range in a compact readable form."""
        if self.roi_bounds is not None:
            start, end = self.roi_bounds

        elif self.x_values.size:
            start = float(
                np.min(
                    self.x_values
                )
            )

            end = float(
                np.max(
                    self.x_values
                )
            )

        else:
            return "Unavailable"

        return (
            f"{self._format_number(start)} – "
            f"{self._format_number(end)}"
            f"{self._with_unit(x_unit)}"
        )


    @staticmethod
    def _report_unit(
        explicit_unit: str,
        label: str,
    ) -> str:
        """Choose a report unit from explicit unit or label text."""
        unit = str(
            explicit_unit
        ).strip()

        if unit:
            return unit

        text = str(
            label
        )

        if "cm⁻¹" in text:
            return "cm⁻¹"

        if "cm$^{-1}$" in text:
            return "cm⁻¹"

        if "counts/s" in text:
            return "counts/s"

        if "counts" in text:
            return "counts"

        if "a.u." in text:
            return "a.u."

        if "meV" in text:
            return "meV"

        if "eV" in text:
            return "eV"

        if "µm" in text:
            return "µm"

        if "nm" in text:
            return "nm"

        if "%" in text:
            return "%"

        return ""


    @staticmethod
    def _with_unit(
        unit: str,
    ) -> str:
        """Return one optional leading-space unit suffix."""
        if not unit:
            return ""

        return (
            f" {unit}"
        )


    @staticmethod
    def _area_unit(
        x_unit: str,
        y_unit: str,
    ) -> str:
        """Return area units from Y and X axis units."""
        if y_unit and x_unit:
            return (
                f" {y_unit}·{x_unit}"
            )

        if y_unit:
            return (
                f" {y_unit}·X"
            )

        if x_unit:
            return (
                f" Y·{x_unit}"
            )

        return ""


    @staticmethod
    def _format_number(
        value,
    ) -> str:
        """Format a finite result value for a compact scientific report."""
        if value is None:
            return "Unavailable"

        try:
            numeric_value = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):
            return "Unavailable"

        if not np.isfinite(
            numeric_value
        ):
            return "Unavailable"

        return f"{numeric_value:.6g}"


    @staticmethod
    def _format_fixed(
        value,
        decimals: int,
    ) -> str:
        """Format a finite value with a fixed requested decimal count."""
        if value is None:
            return "Unavailable"

        try:
            numeric_value = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):
            return "Unavailable"

        if not np.isfinite(
            numeric_value
        ):
            return "Unavailable"

        return (
            f"{numeric_value:.{int(decimals)}f}"
        )


    def _peak_equation(
        self,
        peak,
    ) -> str:
        """Return the peak equation matching the fitted model definition."""
        model_name = str(
            self.fit_result.model_name
        ).strip()

        center = self._format_number(
            peak.center
        )

        height = self._format_number(
            peak.height
        )

        fwhm = self._format_number(
            peak.fwhm
        )

        if model_name == "Lorentzian":
            gamma = self._format_number(
                (
                    float(
                        peak.fwhm
                    )
                    / 2.0
                )
                if peak.fwhm is not None
                else None
            )

            return (
                f"Lorentzian: y = {height} × "
                f"({gamma}² / ((x − {center})² + "
                f"{gamma}²))"
            )

        if model_name == "Gaussian":
            return (
                f"Gaussian: y = {height} × exp("
                f"−4 ln(2) × ((x − {center}) / "
                f"{fwhm})²)"
            )

        if model_name == "Pseudo-Voigt":
            return (
                f"Pseudo-Voigt: y = {height} × "
                f"[0.5 exp(−4 ln(2) × "
                f"((x − {center}) / {fwhm})²) + "
                f"0.5 / (1 + 4 × "
                f"((x − {center}) / {fwhm})²)]"
            )

        return (
            f"{model_name or 'Peak'}: "
            "equation unavailable"
        )

    def _fill_settings(self) -> FillSettings:
        """Return the current view and fill settings."""
        controls = getattr(self, "fill_controls", None)

        if controls is None:
            return FillSettings(view=VIEW_FIT)

        return controls.settings()

    def _draw_fill_layers(self, settings: FillSettings):
        """Fill under the total fit and/or the peaks (off by default)."""
        if settings.mode == "Off":
            return

        size = self.x_values.size
        total = None

        if self.total_fit_visible_check.isChecked():
            total = _plot_array_if_matching(
                self.fit_result.total_fitted_curve,
                size,
            )

        components = []
        colors = []

        if self.components_visible_check.isChecked():
            palette = _component_colors(
                self.components_color_combo.currentText()
            )

            for index, component in enumerate(
                self.fit_result.component_curves,
                start=1,
            ):
                values = _plot_array_if_matching(component, size)

                if values is None:
                    continue

                components.append(values)
                colors.append(palette[(index - 1) % len(palette)])

        baseline = None

        if self.fit_result.baseline_curve is not None:
            baseline = _plot_array_if_matching(
                self.fit_result.baseline_curve,
                size,
            )

        draw_peak_fill(
            self.axes,
            self.x_values,
            baseline,
            components,
            colors,
            total_curve=total,
            total_color=_safe_color(
                self.total_fit_color_edit.text(),
                "#D62728",
            ),
            settings=settings,
        )

    def _draw_plot(
        self,
        *_,
    ):
        """Redraw data, total fit, components, baseline, and residual."""
        self.axes.clear()

        fill_settings = self._fill_settings()
        view = fill_settings.view

        self._draw_fill_layers(fill_settings)

        if self.data_visible_check.isChecked():
            line_style = _line_style_code(
                self.data_line_style_combo.currentText()
            )

            if not self.data_line_check.isChecked():
                line_style = "None"

            self.axes.plot(
                self.x_values,
                self.y_values,
                color=_safe_color(
                    self.data_color_edit.text(),
                    "#120601",
                ),
                marker=_marker_code(
                    self.data_marker_combo.currentText()
                ),
                markersize=float(
                    self.data_marker_size_spin.value()
                ),
                linestyle=line_style,
                linewidth=float(
                    self.data_line_width_spin.value()
                ),
                label="Data",
            )

        if (
            self.total_fit_visible_check.isChecked()
            and shows_fit(view)
        ):
            fitted = _plot_array_if_matching(
                self.fit_result.total_fitted_curve,
                self.x_values.size,
            )

            if fitted is not None:
                self.axes.plot(
                    self.x_values,
                    fitted,
                    color=_safe_color(
                        self.total_fit_color_edit.text(),
                        "#D62728",
                    ),
                    linestyle=_line_style_code(
                        self.total_fit_line_style_combo.currentText()
                    ),
                    linewidth=float(
                        self.total_fit_line_width_spin.value()
                    ),
                    label="Total Fit",
                )

        if (
            self.components_visible_check.isChecked()
            and shows_components(view)
        ):
            colors = _component_colors(
                self.components_color_combo.currentText()
            )

            for index, component in enumerate(
                self.fit_result.component_curves,
                start=1,
            ):
                values = _plot_array_if_matching(
                    component,
                    self.x_values.size,
                )

                if values is None:
                    continue

                self.axes.plot(
                    self.x_values,
                    values,
                    color=colors[
                        (index - 1)
                        % len(colors)
                    ],
                    linestyle=_line_style_code(
                        self.components_line_style_combo.currentText()
                    ),
                    linewidth=float(
                        self.components_line_width_spin.value()
                    ),
                    label=f"Peak {index}",
                )

        if (
            self.baseline_visible_check.isChecked()
            and self.fit_result.baseline_curve
            is not None
        ):
            baseline = _plot_array_if_matching(
                self.fit_result.baseline_curve,
                self.x_values.size,
            )

            if baseline is not None:
                self.axes.plot(
                    self.x_values,
                    baseline,
                    color=_safe_color(
                        self.baseline_color_edit.text(),
                        "#E67E22",
                    ),
                    linestyle=_line_style_code(
                        self.baseline_line_style_combo.currentText()
                    ),
                    linewidth=float(
                        self.baseline_line_width_spin.value()
                    ),
                    label="Fit Baseline",
                )

        if (
            self.residual_check.isChecked()
            and self.fit_result.residual
            is not None
        ):
            residual = _plot_array_if_matching(
                self.fit_result.residual,
                self.x_values.size,
            )

            if residual is not None:
                self.axes.plot(
                    self.x_values,
                    residual,
                    color=_safe_color(
                        self.residual_color_edit.text(),
                        "#777777",
                    ),
                    linestyle=_line_style_code(
                        self.residual_line_style_combo.currentText()
                    ),
                    linewidth=float(
                        self.residual_line_width_spin.value()
                    ),
                    label="Residual",
                )

                self.axes.axhline(
                    0.0,
                    color="#999999",
                    linewidth=0.8,
                    alpha=0.8,
                )

            self.axes.axhline(
                0.0,
                color="#999999",
                linewidth=0.8,
                alpha=0.8,
            )

        title_weight = (
            "bold"
            if self.title_bold_check.isChecked()
            else "normal"
        )

        title_style = (
            "italic"
            if self.title_italic_check.isChecked()
            else "normal"
        )

        axis_weight = (
            "bold"
            if self.axis_label_bold_check.isChecked()
            else "normal"
        )

        frame_color = _safe_color(
            self.frame_color_edit.text(),
            "#120601",
        )

        self.axes.set_title(
            _apply_mathtext_bold(
                self.title_edit.text(),
                self.title_bold_check.isChecked(),
            ),
            fontsize=float(
                self.title_font_size_spin.value()
            ),
            fontweight=title_weight,
            fontstyle=title_style,
        )

        self.axes.set_xlabel(
            _apply_mathtext_bold(
                self.x_label_edit.currentText().strip(),
                self.axis_label_bold_check.isChecked(),
            ),
            fontsize=float(
                self.x_label_font_size_spin.value()
            ),
            fontweight=axis_weight,
        )


        self.axes.set_ylabel(
            _apply_mathtext_bold(
                self.y_label_edit.currentText().strip(),
                self.axis_label_bold_check.isChecked(),
            ),
            fontsize=float(
                self.y_label_font_size_spin.value()
            ),
            fontweight=axis_weight,
        )

        self.axes.tick_params(
            labelsize=float(
                self.tick_font_size_spin.value()
            ),
            colors=frame_color,
        )

        for tick in (
            self.axes.get_xticklabels()
            + self.axes.get_yticklabels()
        ):
            tick.set_fontweight(
                "bold"
                if self.tick_bold_check.isChecked()
                else "normal"
            )

        for spine in self.axes.spines.values():
            spine.set_color(
                frame_color
            )

            spine.set_linewidth(
                float(
                    self.frame_width_spin.value()
                )
            )

        self.axes.grid(
            False
        )

        if self.grid_check.isChecked():
            self.axes.grid(
                True,
                alpha=0.25,
                color="#999999",
                linewidth=0.7,
            )

        handles, labels = (
            self.axes.get_legend_handles_labels()
        )

        if (
            self.legend_check.isChecked()
            and handles
        ):
            legend = self.axes.legend(
                loc=_legend_location_code(
                    self.legend_position_combo.currentText()
                ),
                frameon=False,
                fontsize=float(
                    self.legend_font_size_spin.value()
                ),
            )

            if self.legend_bold_check.isChecked():
                for text in legend.get_texts():
                    text.set_fontweight(
                        "bold"
                    )

        self.plot_toolbar.reapply_view()

        self.canvas.draw_idle()

    def _update_result_text(self):
        """Display parameters, fitting statistics, and diagnostics."""
        peak_lines = []

        for peak in self.fit_result.peak_results:
            peak_lines.append(
                f"P{peak.peak_number}: "
                f"Center={_format_value(peak.center)}, "
                f"Height={_format_value(peak.height)}, "
                f"FWHM={_format_value(peak.fwhm)}, "
                f"Area={_format_value(peak.area)}"
            )

        self.peak_summary_label.setText(
            "\n".join(
                peak_lines
            )
            or "No fitted peaks."
        )

        self.statistics_label.setText(
            "\n".join(
                [
                    (
                        "R²: "
                        f"{_format_value(self.fit_result.r_squared)}"
                    ),
                    (
                        "RSS: "
                        f"{_format_value(self.fit_result.rss)}"
                    ),
                    (
                        "RMSE: "
                        f"{_format_value(self.fit_result.rmse)}"
                    ),
                    (
                        "Reduced χ²: "
                        f"{_format_value(self.fit_result.reduced_chi_squared)}"
                    ),
                    (
                        "AIC: "
                        f"{_format_value(self.fit_result.aic)}"
                    ),
                    (
                        "BIC: "
                        f"{_format_value(self.fit_result.bic)}"
                    ),
                ]
            )
        )

        if self.fit_result.warnings:
            self.warning_label.setText(
                "\n".join(
                    self.fit_result.warnings
                )
            )

        else:
            self.warning_label.setText(
                "No warnings."
            )

    def _export_current_figure_safely(self):
        """Export current fit preview to a selected image format."""
        default_name = (
            _safe_filename(
                self.title_edit.text()
            )
            + ".png"
        )

        path, selected_filter = (
            QFileDialog.getSaveFileName(
                self,
                "Export Fit Figure",
                default_name,
                (
                    "PNG Image (*.png);;"
                    "TIFF Image (*.tiff *.tif);;"
                    "SVG Vector (*.svg);;"
                    "PDF Document (*.pdf)"
                ),
            )
        )

        if not path:
            return

        output_path = _ensure_figure_extension(
            path,
            selected_filter,
        )

        try:
            self.figure.savefig(
                output_path,
                dpi=int(
                    self.export_dpi_spin.value()
                ),
                bbox_inches="tight",
            )

            QMessageBox.information(
                self,
                "Fit Figure Exported",
                (
                    "The current fit preview was "
                    f"exported successfully.\n\n{output_path}"
                ),
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Fit Figure Export Failed",
                str(exc),
            )

    def _export_fit_csv_safely(self):
        """Export displayed fit curves as a CSV table."""
        default_name = (
            _safe_filename(
                self.title_edit.text()
            )
            + "_fit.csv"
        )

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Fit Data CSV",
            default_name,
            "CSV files (*.csv)",
        )

        if not path:
            return

        output_path = Path(
            path
        )

        if output_path.suffix.lower() != ".csv":
            output_path = output_path.with_suffix(
                ".csv"
            )

        try:
            columns = [
                (
                    "X",
                    self.x_values,
                ),
                (
                    "Data",
                    self.y_values,
                ),
                (
                    "Total Fit",
                    _export_array_or_nan(
                        self.fit_result.total_fitted_curve,
                        self.x_values.size,
                    ),
                ),
                (
                    "Fit Baseline",
                    _export_array_or_nan(
                        self.fit_result.baseline_curve,
                        self.x_values.size,
                    ),
                ),
                (
                    "Residual",
                    _export_array_or_nan(
                        self.fit_result.residual,
                        self.x_values.size,
                    ),
                ),
            ]

            for index, component in enumerate(
                self.fit_result.component_curves,
                start=1,
            ):
                columns.append(
                    (
                        f"Peak {index}",
                        _export_array_or_nan(
                            component,
                            self.x_values.size,
                        ),
                    )
                )

            with output_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as handle:
                writer = csv.writer(
                    handle
                )

                writer.writerow(
                    [
                        name
                        for name, _ in columns
                    ]
                )

                for row in zip(
                    *[
                        values
                        for _, values in columns
                    ]
                ):
                    writer.writerow(
                        row
                    )

            QMessageBox.information(
                self,
                "Fit Data Exported",
                (
                    "Fit data were exported "
                    f"successfully.\n\n{output_path}"
                ),
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Fit Data Export Failed",
                str(exc),
            )


def _line_style_code(
    display_name: str,
) -> str:
    """Convert readable line style text to Matplotlib style codes."""
    mapping = {
        "Solid": "-",
        "Dashed": "--",
        "Dash-dot": "-.",
        "Dotted": ":",
        "No Line": "None",
    }

    return mapping.get(
        display_name,
        "-",
    )


def _marker_code(
    display_name: str,
) -> str:
    """Convert readable marker text to Matplotlib marker codes."""
    mapping = {
        "Circle": "o",
        "Square": "s",
        "Triangle Up": "^",
        "Triangle Down": "v",
        "Diamond": "D",
        "Plus": "+",
        "Cross": "x",
        "No Marker": "None",
    }

    return mapping.get(
        display_name,
        "o",
    )


def _legend_location_code(
    display_name: str,
) -> str:
    """Convert readable legend position into a Matplotlib location."""
    mapping = {
        "Best": "best",
        "Upper Right": "upper right",
        "Upper Left": "upper left",
        "Lower Right": "lower right",
        "Lower Left": "lower left",
        "Center Right": "center right",
        "Center Left": "center left",
        "Upper Center": "upper center",
        "Lower Center": "lower center",
    }

    return mapping.get(
        display_name,
        "best",
    )


def _component_colors(
    scheme: str,
) -> list[str]:
    """Return component colors for an automatic or unified scheme."""
    automatic = ["#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD", "#8C564B"]

    mapping = {
        "Blue": ["#1F77B4"],
        "Green": ["#2CA02C"],
        "Purple": ["#9467BD"],
        "Orange": ["#FF7F0E"],
        "Gray": ["#666666"],
        "Black": ["#120601"],
    }

    if scheme == "Automatic Colors":
        return automatic

    return mapping.get(
        scheme,
        automatic,
    )

def _safe_mathtext(
    value: str,
) -> str:
    """Return text suitable for Matplotlib Mathtext rendering."""
    text = str(
        value
    )

    dollar_count = text.count(
        "$"
    )

    if dollar_count % 2 != 0:
        return text.replace(
            "$",
            "",
        )

    return text

def _apply_mathtext_bold(
    text: str,
    bold: bool,
) -> str:
    """Make Mathtext segments bold when the UI bold option is enabled."""
    safe_text = _safe_mathtext(
        text
    )

    if not bold:
        return safe_text

    parts = safe_text.split(
        "$"
    )

    for index in range(
        1,
        len(parts),
        2,
    ):
        expression = parts[
            index
        ].strip()

        if expression:
            parts[index] = (
                r"\mathbf{"
                + expression
                + "}"
            )

    return "$".join(
        parts
    )

def _safe_color(
    value: str,
    fallback: str,
) -> str:
    """Return valid color text, or the fallback if it is empty or not a color."""
    color = str(
        value
    ).strip()

    if color and is_color_like(color):
        return color

    return fallback


def _safe_filename(
    text: str,
) -> str:
    """Create a file-safe default name from a title."""
    safe = "".join(
        character
        if (
            character.isalnum()
            or character in (
                "-",
                "_",
            )
        )
        else "_"
        for character in str(
            text
        ).strip()
    )

    return safe.strip(
        "_"
    ) or "fit_result"


def _ensure_figure_extension(
    path: str,
    selected_filter: str,
) -> str:
    """Append an appropriate image extension when needed."""
    lower_path = path.lower()

    extensions = (
        ".png",
        ".tif",
        ".tiff",
        ".svg",
        ".pdf",
    )

    if lower_path.endswith(
        extensions
    ):
        return path

    selected = selected_filter.lower()

    if "tiff" in selected:
        return path + ".tiff"

    if "svg" in selected:
        return path + ".svg"

    if "pdf" in selected:
        return path + ".pdf"

    return path + ".png"

def _plot_array_if_matching(
    values,
    length: int,
):
    """Return numeric plot data only when it matches the X-axis length."""
    if values is None:
        return None

    array = np.asarray(
        values,
        dtype=float,
    ).reshape(-1)

    if array.size != length:
        return None

    return array

def _export_array_or_nan(
    values,
    length: int,
) -> np.ndarray:
    """Return a matching array or a NaN-filled placeholder."""
    if values is None:
        return np.full(
            length,
            np.nan,
            dtype=float,
        )

    array = np.asarray(
        values,
        dtype=float,
    ).reshape(-1)

    if array.size != length:
        return np.full(
            length,
            np.nan,
            dtype=float,
        )

    return array


def _format_value(
    value,
) -> str:
    """Format optional numeric values for compact display."""
    if value is None:
        return "—"

    try:
        return f"{float(value):.6g}"

    except Exception:
        return str(value)