from copy import deepcopy
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QColorDialog,
    QFileDialog,
    QLineEdit,
    QSpinBox,
    QCheckBox,
    QFormLayout,
    QMessageBox,
    QGroupBox,
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QLabel,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QProgressDialog

from .workers import CallableWorker

from .app_theme import (
    apply_normal_spinbox_cursors,
)
from PySide6.QtGui import QColor

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure

from ..analysis.one_d_peak_fitting import (
    derivative_seed_centers,
    fit_multiple_peaks,
    peak_overlap_ratios,
    residual_seed_centers,
    split_peak_center_sets,
    automatic_seed_parameters,
)
from ..core.one_d_data_models import (
    OneDPeakFitResult,
)
from ..analysis.one_d_model_selection import (
    f_test_p_value,
    next_best_candidate,
    residual_structure_message,
    select_peak_count,
)

from ..core.constants import (
    DEFAULT_PEAK_DIRECTION,
    PEAK_DIRECTIONS,
)
from .fill_style import (
    FillControls,
    VIEW_COMPONENTS,
    draw_peak_fill,
    shows_components,
    shows_fit,
)
from .plot_tools import PlotToolbar, build_plot_panel
from .one_d_controls import (
    X_AXIS_LABEL_PRESETS,
    Y_AXIS_LABEL_PRESETS,
)


class OneDDeconvolutionWindow(QMainWindow):
    """Provide ROI-only multistart automatic and peak-count fitting."""

    fit_accepted = Signal(object)

    def __init__(
        self,
        x_values,
        y_values,
        x_label: str,
        y_label: str,
        roi_text: str,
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

        self.x_label = str(
            x_label
        )

        self.y_label = str(
            y_label
        )

        self.roi_text = str(
            roi_text
        )

        self.current_fit_result: (
            OneDPeakFitResult | None
        ) = None

        self.auto_results: dict[
            int,
            OneDPeakFitResult,
        ] = {}

        self.recommended_peak_count: (
            int | None
        ) = None

        self.selection_note = ""

        self.plot_style = {
            "original_data": {
                "visible": True,
                "color": "#120601",
                "linewidth": 1.3,
                "linestyle": "-",
                "marker": "None",
            },
            "total_fit": {
                "visible": True,
                "color": "#D62728",
                "linewidth": 2.2,
                "linestyle": "-",
            },
            "peaks": {
                "visible": True,
                "color": "#1F77B4",
                "linewidth": 1.4,
                "linestyle": "--",
            },
            "baseline": {
                "visible": True,
                "color": "#E67E22",
                "linewidth": 1.3,
                "linestyle": ":",
            },
            "residual": {
                "visible": True,
                "color": "#777777",
                "linewidth": 1.0,
                "linestyle": ":",
            },
            "title": {
                "text": "ROI Deconvolution Preview",
                "size": 12,
                "bold": True,
                "color": "#120601",
            },
            "x_label": {
                "text": self.x_label,
                "size": 10,
                "bold": False,
            },
            "y_label": {
                "text": self.y_label,
                "size": 10,
                "bold": False,
            },
            "ticks": {
                "size": 9,
                "bold": False,
            },
            "frame": {
                "linewidth": 1.0,
            },
        }

        self.setWindowTitle(
            "ROI Deconvolution Workbench"
        )

        self.resize(
            1240,
            830,
        )

        self._create_ui()

        self._draw_plot()

    def _create_ui(self):
        """Create ROI plot, fitting controls, and fit-result summaries."""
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
            facecolor="#FFFFFF",
        )

        self.axes = self.figure.add_subplot(
            111
        )

        self.axes.set_facecolor(
            "#FFFFFF"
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

        splitter.addWidget(
            build_plot_panel(
                self.canvas,
                self.plot_toolbar,
            )
        )

        self.controls_scroll_area = QScrollArea(
            self
        )

        self.controls_scroll_area.setWidgetResizable(
            True
        )

        self.controls_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.controls_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.controls_scroll_area.setFrameShape(
            QFrame.Shape.NoFrame
        )

        self.controls_panel = self._create_controls_panel()

        self.controls_scroll_area.setWidget(
            self.controls_panel
        )

        splitter.addWidget(
            self.controls_scroll_area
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
                860,
                360,
            ]
        )

        layout.addWidget(
            splitter,
            1,
        )

        self.results_scroll_area = QScrollArea(
            self
        )

        self.results_scroll_area.setWidgetResizable(
            True
        )

        self.results_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.results_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.results_scroll_area.setFrameShape(
            QFrame.Shape.NoFrame
        )

        self.results_panel = self._create_bottom_panel()

        self.results_scroll_area.setWidget(
            self.results_panel
        )

        self.results_scroll_area.setMinimumHeight(
            185
        )

        self.results_scroll_area.setMaximumHeight(
            280
        )

        layout.addWidget(
            self.results_scroll_area,
            0,
        )

        self.setCentralWidget(
            central
        )

        apply_normal_spinbox_cursors(
            self
        )

    def _create_controls_panel(
        self,
    ) -> QWidget:
        """Create model, mode, baseline, and run controls."""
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

        roi_group = QGroupBox(
            "Selected ROI"
        )

        roi_layout = QVBoxLayout(
            roi_group
        )

        roi_layout.addWidget(
            QLabel(
                self.roi_text
            )
        )

        roi_layout.addWidget(
            QLabel(
                f"{self.x_values.size} data points"
            )
        )

        settings_group = QGroupBox(
            "Deconvolution Settings"
        )

        form = QFormLayout(
            settings_group
        )

        self.mode_combo = QComboBox()

        self.mode_combo.addItems(
            [
                "Auto Select 1–5 Peaks",
                "Manual Peak Count",
            ]
        )

        self.model_combo = QComboBox()

        self.model_combo.addItems(
            [
                "Lorentzian",
                "Gaussian",
                "Pseudo-Voigt",
            ]
        )

        self.baseline_combo = QComboBox()

        self.baseline_combo.addItems(
            [
                "None",
                "Constant",
                "Linear",
            ]
        )

        self.baseline_combo.setCurrentText("Constant")

        self.direction_combo = QComboBox()

        self.direction_combo.addItems(
            list(
                PEAK_DIRECTIONS
            )
        )

        self.direction_combo.setCurrentText(
            DEFAULT_PEAK_DIRECTION
        )

        self.direction_combo.setToolTip(
            "Positive only: peaks rise above the baseline.\n"
            "Negative only: dips fall below the baseline.\n"
            "Positive and negative: both are allowed."
        )

        self.peak_count_spin = QDoubleSpinBox()

        self.peak_count_spin.setRange(
            1,
            5,
        )

        self.peak_count_spin.setDecimals(
            0,
        )

        self.peak_count_spin.setValue(
            2,
        )

        self.peak_count_spin.setEnabled(
            False
        )

        self.mode_combo.currentTextChanged.connect(
            self._update_mode_controls
        )

        form.addRow(
            "Mode:",
            self.mode_combo,
        )

        form.addRow(
            "Peak model:",
            self.model_combo,
        )

        form.addRow(
            "Fit baseline:",
            self.baseline_combo,
        )

        form.addRow(
            "Peak direction:",
            self.direction_combo,
        )

        form.addRow(
            "Peak count:",
            self.peak_count_spin,
        )

        self._create_seeding_controls(
            form
        )

        action_group = QGroupBox(
            "Actions"
        )

        action_layout = QVBoxLayout(
            action_group
        )

        self.run_button = QPushButton(
            "Run Deconvolution"
        )

        self.run_button.setProperty(
            "primary",
            True,
        )

        self.accept_button = QPushButton(
            "Accept Fit in Main Plotter"
        )

        self.accept_button.setProperty(
            "primary",
            True,
        )

        self.clear_button = QPushButton(
            "Clear Deconvolution"
        )

        self.clear_button.setProperty(
            "danger",
            True,
        )

        self.close_button = QPushButton(
            "Close"
        )

        self.accept_button.setEnabled(
            False
        )

        self.clear_button.setEnabled(
            False
        )

        self.run_button.clicked.connect(
            self.run_deconvolution
        )

        self.accept_button.clicked.connect(
            self.accept_current_fit
        )

        self.clear_button.clicked.connect(
            self.clear_deconvolution
        )

        self.close_button.clicked.connect(
            self.close
        )

        action_layout.addWidget(
            self.run_button
        )

        action_layout.addWidget(
            self.accept_button
        )

        action_layout.addWidget(
            self.clear_button
        )

        action_layout.addWidget(
            self.close_button
        )

        self.status_label = QLabel(
            "Choose automatic or manual mode, "
            "then run deconvolution."
        )

        self.status_label.setWordWrap(
            True
        )

        self.status_label.setStyleSheet(
            "color: #9CA3AF;"
        )

        layout.addWidget(
            roi_group
        )

        layout.addWidget(
            settings_group
        )

        layout.addWidget(
            action_group
        )

        self.appearance_group = self._create_appearance_group()

        layout.addWidget(
            self.appearance_group
        )

        layout.addWidget(
            self.status_label
        )

        layout.addStretch(
            1
        )

        panel.setMinimumWidth(
            320
        )

        panel.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.MinimumExpanding,
        )

        return panel

    def _create_appearance_group(
        self,
    ) -> QGroupBox:
        """Create post-fit preview styling and export controls."""
        group = QGroupBox(
            "Plot Appearance & Export"
        )

        layout = QVBoxLayout(
            group
        )

        layout.setSpacing(
            6
        )

        title_group = QGroupBox(
            "Title"
        )

        title_form = QFormLayout(
            title_group
        )

        self.title_text_edit = QLineEdit()

        self.title_text_edit.setText(
            self.plot_style["title"]["text"]
        )

        self.title_text_edit.setMaximumHeight(
            48
        )

        self.title_size_spin = QSpinBox()

        self.title_size_spin.setRange(
            6,
            48,
        )

        self.title_size_spin.setValue(
            self.plot_style["title"]["size"]
        )

        self.title_bold_check = QCheckBox(
            "Bold"
        )

        self.title_bold_check.setChecked(
            self.plot_style["title"]["bold"]
        )

        self.title_color_button = QPushButton(
            "Choose Title Color"
        )

        self.title_color_button.setStyleSheet(
            (
                "background-color: "
                f"{self.plot_style['title']['color']};"
            )
        )

        self.title_color_button.clicked.connect(
            lambda: self._choose_color(
                "title",
                self.title_color_button,
            )
        )

        title_form.addRow(
            "Text:",
            self.title_text_edit,
        )

        title_form.addRow(
            "Size:",
            self.title_size_spin,
        )

        title_form.addRow(
            "",
            self.title_bold_check,
        )

        title_form.addRow(
            "Color:",
            self.title_color_button,
        )

        legend_group = QGroupBox(
            "Legend"
        )

        legend_form = QFormLayout(
            legend_group
        )

        self.legend_visible_check = QCheckBox(
            "Show legend"
        )

        self.legend_visible_check.setChecked(
            True
        )

        self.legend_position_combo = QComboBox()

        self.legend_position_combo.addItems(
            [
                "Best",
                "Upper right",
                "Upper left",
                "Lower right",
                "Lower left",
                "Center right",
                "Center left",
                "Upper center",
                "Lower center",
            ]
        )

        self.legend_font_size_spin = QSpinBox()

        self.legend_font_size_spin.setRange(
            6,
            24,
        )

        self.legend_font_size_spin.setValue(
            9,
        )

        self.legend_bold_check = QCheckBox(
            "Bold legend text"
        )

        legend_form.addRow(
            self.legend_visible_check
        )

        legend_form.addRow(
            "Position:",
            self.legend_position_combo,
        )

        legend_form.addRow(
            "Font size:",
            self.legend_font_size_spin,
        )

        legend_form.addRow(
            self.legend_bold_check,
        )

        layout.addWidget(
            legend_group
        )

        axis_group = QGroupBox(
            "Axis Labels and Numbers"
        )

        axis_form = QFormLayout(
            axis_group
        )

        self.x_label_edit = QComboBox()

        self.x_label_edit.setEditable(
            True
        )

        self.x_label_edit.addItem(
            self.x_label
        )

        for label in X_AXIS_LABEL_PRESETS:
            if label != self.x_label:
                self.x_label_edit.addItem(
                    label
                )

        self.x_label_edit.setCurrentText(
            self.x_label
        )


        self.y_label_edit = QComboBox()

        self.y_label_edit.setEditable(
            True
        )

        self.y_label_edit.addItem(
            self.y_label
        )

        for label in Y_AXIS_LABEL_PRESETS:
            if label != self.y_label:
                self.y_label_edit.addItem(
                    label
                )

        self.y_label_edit.setCurrentText(
            self.y_label
        )

        self.axis_label_size_spin = QSpinBox()

        self.axis_label_size_spin.setRange(
            6,
            36,
        )

        self.axis_label_size_spin.setValue(
            self.plot_style["x_label"]["size"]
        )

        self.axis_label_bold_check = QCheckBox(
            "Bold axis labels"
        )

        self.axis_label_bold_check.setChecked(
            self.plot_style["x_label"]["bold"]
        )

        self.tick_size_spin = QSpinBox()

        self.tick_size_spin.setRange(
            6,
            30,
        )

        self.tick_size_spin.setValue(
            self.plot_style["ticks"]["size"]
        )

        self.tick_bold_check = QCheckBox(
            "Bold axis numbers"
        )

        self.tick_bold_check.setChecked(
            self.plot_style["ticks"]["bold"]
        )

        self.frame_width_spin = QDoubleSpinBox()

        self.frame_width_spin.setRange(
            0.0,
            8.0,
        )

        self.frame_width_spin.setSingleStep(
            0.1
        )

        self.frame_width_spin.setValue(
            self.plot_style["frame"]["linewidth"]
        )

        self.frame_width_spin.setSuffix(
            " pt"
        )

        axis_form.addRow(
            "X label:",
            self.x_label_edit,
        )

        axis_form.addRow(
            "Y label:",
            self.y_label_edit,
        )

        axis_hint_label = QLabel(
            "Choose a common label or type your own. "
            "Presets change label text only; they do not "
            "convert plotted data or units."
        )

        axis_hint_label.setWordWrap(
            True
        )

        axis_hint_label.setStyleSheet(
            "color: #9CA3AF; font-size: 10px;"
        )

        axis_form.addRow(
            axis_hint_label
        )


        axis_form.addRow(
            "Label size:",
            self.axis_label_size_spin,
        )

        axis_form.addRow(
            "",
            self.axis_label_bold_check,
        )

        axis_form.addRow(
            "Number size:",
            self.tick_size_spin,
        )

        axis_form.addRow(
            "",
            self.tick_bold_check,
        )

        axis_form.addRow(
            "Frame thickness:",
            self.frame_width_spin,
        )

        curves_group = QGroupBox(
            "Curves"
        )

        curves_layout = QVBoxLayout(
            curves_group
        )

        curves_layout.setSpacing(
            6
        )

        self.curve_controls = {}

        curve_rows = [
            (
                "original_data",
                "Original Data",
                True,
            ),
            (
                "total_fit",
                "Total Fit",
                False,
            ),
            (
                "peaks",
                "Individual Peaks (auto colors)",
                False,
            ),
            (
                "baseline",
                "Baseline",
                False,
            ),
            (
                "residual",
                "Residual",
                False,
            ),
        ]

        line_options = [
            (
                "Solid",
                "-",
            ),
            (
                "Dashed",
                "--",
            ),
            (
                "Dotted",
                ":",
            ),
            (
                "Dash-dot",
                "-.",
            ),
        ]

        for key, label, supports_marker in curve_rows:
            row_group = QGroupBox(
                label
            )

            row_form = QFormLayout(
                row_group
            )

            visible_check = QCheckBox(
                "Show"
            )

            visible_check.setChecked(
                self.plot_style[key]["visible"]
            )

            color_button = QPushButton(
                "Choose color"
            )

            color_button.setStyleSheet(
                (
                    "background-color: "
                    f"{self.plot_style[key]['color']};"
                )
            )

            color_button.clicked.connect(
                lambda checked=False, style_key=key,
                button=color_button: self._choose_color(
                    style_key,
                    button,
                )
            )

            width_spin = QDoubleSpinBox()

            width_spin.setRange(
                0.1,
                10.0,
            )

            width_spin.setSingleStep(
                0.1
            )

            width_spin.setValue(
                self.plot_style[key]["linewidth"]
            )

            line_combo = QComboBox()

            for option_name, option_value in line_options:
                line_combo.addItem(
                    option_name,
                    option_value,
                )

            current_line_index = line_combo.findData(
                self.plot_style[key]["linestyle"]
            )

            line_combo.setCurrentIndex(
                max(
                    current_line_index,
                    0,
                )
            )

            row_form.addRow(
                visible_check
            )

            row_form.addRow(
                "Color:",
                color_button,
            )

            row_form.addRow(
                "Width:",
                width_spin,
            )

            row_form.addRow(
                "Line:",
                line_combo,
            )

            controls = {
                "visible": visible_check,
                "color": color_button,
                "width": width_spin,
                "line": line_combo,
            }

            if supports_marker:
                marker_combo = QComboBox()

                marker_combo.addItem(
                    "Line only",
                    "None",
                )

                marker_combo.addItem(
                    "Points",
                    "o",
                )

                marker_combo.addItem(
                    "Line + points",
                    "o",
                )

                current_marker_index = marker_combo.findData(
                    self.plot_style[key].get(
                        "marker",
                        "None",
                    )
                )

                marker_combo.setCurrentIndex(
                    max(
                        current_marker_index,
                        0,
                    )
                )

                row_form.addRow(
                    "Data style:",
                    marker_combo,
                )

                controls["marker"] = marker_combo

            self.curve_controls[key] = controls

            curves_layout.addWidget(
                row_group
            )

        self.fill_controls = FillControls(view=VIEW_COMPONENTS)

        self.fill_controls.changed.connect(
            self._apply_plot_appearance
        )

        curves_layout.addWidget(
            self.fill_controls
        )

        export_group = QGroupBox(
            "Export"
        )

        export_form = QFormLayout(
            export_group
        )

        self.export_dpi_spin = QSpinBox()

        self.export_dpi_spin.setRange(
            72,
            1200,
        )

        self.export_dpi_spin.setSingleStep(
            50
        )

        self.export_dpi_spin.setValue(
            300
        )

        self.export_image_button = QPushButton(
            "Export Preview Image..."
        )

        self.export_image_button.setProperty(
            "primary",
            True,
        )

        self.export_csv_button = QPushButton(
            "Export Fit CSV..."
        )

        self.export_csv_button.setProperty(
            "primary",
            True,
        )

        self.export_image_button.clicked.connect(
            self._export_preview_image
        )

        self.export_csv_button.clicked.connect(
            self._export_fit_csv
        )

        export_form.addRow(
            "Image DPI:",
            self.export_dpi_spin,
        )

        export_form.addRow(
            "",
            self.export_image_button,
        )

        export_form.addRow(
            "",
            self.export_csv_button,
        )

        layout.addWidget(
            title_group
        )

        layout.addWidget(
            legend_group
        )

        layout.addWidget(
            axis_group
        )

        layout.addWidget(
            curves_group
        )

        layout.addWidget(
            export_group
        )

        appearance_controls = [
            self.title_size_spin,
            self.title_bold_check,
            self.axis_label_size_spin,
            self.axis_label_bold_check,
            self.tick_size_spin,
            self.tick_bold_check,
            self.frame_width_spin,
            self.legend_visible_check,
            self.legend_position_combo,
            self.legend_font_size_spin,
            self.legend_bold_check,
        ]

        for controls in self.curve_controls.values():
            appearance_controls.extend(
                [
                    controls["visible"],
                    controls["width"],
                    controls["line"],
                ]
            )

            if "marker" in controls:
                appearance_controls.append(
                    controls["marker"]
                )

        for control in appearance_controls:
            if isinstance(
                control,
                QCheckBox,
            ):
                control.toggled.connect(
                    self._apply_plot_appearance
                )

            elif isinstance(
                control,
                QComboBox,
            ):
                control.currentTextChanged.connect(
                    self._apply_plot_appearance
                )

            else:
                control.valueChanged.connect(
                    self._apply_plot_appearance
                )

        self.title_text_edit.textChanged.connect(
            self._apply_plot_appearance
        )

        self.x_label_edit.currentTextChanged.connect(
            self._apply_plot_appearance
        )

        self.y_label_edit.currentTextChanged.connect(
            self._apply_plot_appearance
        )

        return group

    def _create_bottom_panel(
        self,
    ) -> QWidget:
        """Create peak parameters, model comparison, and diagnostics panels."""
        panel = QWidget()

        layout = QHBoxLayout(
            panel
        )

        peak_group = QGroupBox(
            "Peak Parameters"
        )

        peak_layout = QVBoxLayout(
            peak_group
        )

        self.peak_results_label = QPlainTextEdit()

        self.peak_results_label.setReadOnly(
            True
        )

        self.peak_results_label.setUndoRedoEnabled(
            False
        )

        self.peak_results_label.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )

        self.peak_results_label.setMinimumHeight(
            120
        )

        self.peak_results_label.setPlainText(
            "Run deconvolution to view peak parameters."
        )

        peak_layout.addWidget(
            self.peak_results_label
        )

        comparison_group = QGroupBox(
            "Model Comparison"
        )

        comparison_layout = QVBoxLayout(
            comparison_group
        )

        self.comparison_table = QTableWidget(
            0,
            15,
        )

        self.comparison_table.setWordWrap(
            False
        )

        self.comparison_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.comparison_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.comparison_table.setMinimumHeight(
            120
        )

        self.comparison_table.setMaximumHeight(
            165
        )

        self.comparison_table.setHorizontalHeaderLabels(
            [
                "Peaks",
                "Status",
                "R²",
                "Adj. R²",
                "RSS",
                "Norm. RSS",
                "Reduced χ²",
                "AIC",
                "AICc",
                "BIC",
                "ΔBIC",
                "F-test p",
                "Valid Peaks",
                "Warnings",
                "Unresolved pairs",
            ]
        )

        self.comparison_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.comparison_table.setSelectionMode(
            QTableWidget.SelectionMode.ContiguousSelection
        )

        self.comparison_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectItems
        )

        self.comparison_table.setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )

        self.comparison_table.keyPressEvent = (
            self._comparison_table_key_press
        )

        self.comparison_table.setAlternatingRowColors(
            True
        )

        self.comparison_table.verticalHeader().setVisible(
            False
        )

        header = self.comparison_table.horizontalHeader()

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )

        header.setStretchLastSection(
            False
        )

        self.recommendation_label = QPlainTextEdit()

        self.recommendation_label.setReadOnly(
            True
        )

        self.recommendation_label.setUndoRedoEnabled(
            False
        )

        self.recommendation_label.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )

        self.recommendation_label.setMaximumHeight(
            110
        )

        comparison_layout.addWidget(
            self.comparison_table
        )

        comparison_layout.addWidget(
            self.recommendation_label
        )

        diagnostics_group = QGroupBox(
            "Diagnostics"
        )

        diagnostics_layout = QVBoxLayout(
            diagnostics_group
        )

        self.diagnostics_label = QPlainTextEdit()

        self.diagnostics_label.setReadOnly(
            True
        )

        self.diagnostics_label.setUndoRedoEnabled(
            False
        )

        self.diagnostics_label.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )

        self.diagnostics_label.setMinimumHeight(
            120
        )

        self.diagnostics_label.setPlainText(
            "Warnings and fit diagnostics appear here."
        )

        diagnostics_layout.addWidget(
            self.diagnostics_label
        )

        layout.addWidget(
            peak_group,
            2,
        )

        layout.addWidget(
            comparison_group,
            1,
        )

        layout.addWidget(
            diagnostics_group,
            1,
        )

        panel.setMinimumWidth(
            900
        )

        panel.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding,
            QSizePolicy.Policy.MinimumExpanding,
        )

        return panel

    def _update_mode_controls(
        self,
        mode_text: str,
    ):
        """Configure simple automatic or manual deconvolution workflow."""
        manual_mode = (
            mode_text == "Manual Peak Count"
        )

        self.peak_count_spin.setEnabled(
            manual_mode
        )

        if manual_mode:
            self.run_button.setText(
                "Run Manual Deconvolution"
            )

            self.accept_button.setText(
                "Accept Result in Main Plotter"
            )

            self.status_label.setText(
                "Choose the number of peaks, then run "
                "multistart deconvolution. Several "
                "automatic initializations are tested."
            )

        else:
            self.run_button.setText(
                "Run Automatic Comparison"
            )

            self.accept_button.setText(
                "Accept Recommended Result"
            )

            self.status_label.setText(
                "Automatic mode fits one through five peaks, "
                "then adds peaks one at a time. A peak is "
                "accepted only if it improves BIC, is "
                "significant against the estimated noise, is "
                "separable from its neighbors, and removes "
                "most of the remaining misfit. Selection stops "
                "at the first count that fails."
            )

        self._refresh_seeding_visibility()

    def _create_seeding_controls(
        self,
        form: QFormLayout,
    ):
        """Add the Auto/Manual seeding dropdown and the manual seed table."""

        self._seed_table_syncing = False

        self.seeding_combo = QComboBox()

        self.seeding_combo.addItems(
            [
                "Auto",
                "Manual",
            ]
        )

        self.seeding_combo.setEnabled(
            False
        )

        self.seeding_combo.setToolTip(
            "Auto starts from automatic guesses. Manual lets you "
            "edit the starting values."
        )

        self.seed_widget = QWidget()

        seed_layout = QVBoxLayout(
            self.seed_widget
        )

        seed_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        hint = QLabel(
            "Edit the starting values or click centers on the "
            "preview. Tick a cell to hold that value fixed. Blank "
            "height, FWHM or mixing values are estimated "
            "automatically."
        )

        hint.setWordWrap(
            True
        )

        self.seed_table = QTableWidget(
            0,
            4,
        )

        self.seed_table.setHorizontalHeaderLabels(
            [
                "Center",
                "Height",
                "FWHM",
                "Mixing",
            ]
        )

        self.seed_table.setMinimumHeight(
            140
        )

        self.seed_table.setMaximumHeight(
            190
        )

        self.seed_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        button_row = QHBoxLayout()

        self.fill_seeds_button = QPushButton(
            "Fill Automatically"
        )

        self.pick_centers_button = QPushButton(
            "Pick Centers on Preview"
        )

        self.pick_centers_button.setCheckable(
            True
        )

        button_row.addWidget(
            self.fill_seeds_button
        )

        button_row.addWidget(
            self.pick_centers_button
        )

        seed_layout.addWidget(
            hint
        )

        seed_layout.addWidget(
            self.seed_table
        )

        seed_layout.addLayout(
            button_row
        )

        self.seed_widget.setVisible(
            False
        )

        form.addRow(
            "Seeding:",
            self.seeding_combo,
        )

        form.addRow(
            self.seed_widget
        )

        self.seeding_combo.currentTextChanged.connect(
            lambda _text: self._refresh_seeding_visibility()
        )

        self.peak_count_spin.valueChanged.connect(
            self._seed_inputs_changed
        )

        self.direction_combo.currentTextChanged.connect(
            self._seed_inputs_changed
        )

        self.model_combo.currentTextChanged.connect(
            self._model_changed_for_seeds
        )

        self.seed_table.itemChanged.connect(
            self._seed_item_changed
        )

        self.fill_seeds_button.clicked.connect(
            self._fill_seeds_automatically
        )

        self.pick_centers_button.toggled.connect(
            self._toggle_pick_centers
        )

        self._model_changed_for_seeds(
            self.model_combo.currentText()
        )

        self.plot_toolbar.point_picked.connect(
            self._on_seed_pick
        )

        self.plot_toolbar.mode_changed.connect(
            self._on_toolbar_mode_changed
        )

    def _redraw_for_seeds(self):
        if self.isVisible():
            self._draw_plot()

    def _refresh_seeding_visibility(self):
        """Show the seed table only for manual seeding in manual mode."""
        if not hasattr(
            self,
            "seeding_combo",
        ):
            return

        manual_mode = (
            self.mode_combo.currentText()
            == "Manual Peak Count"
        )

        manual_seeds = (
            manual_mode
            and self.seeding_combo.currentText()
            == "Manual"
        )

        self.seeding_combo.setEnabled(
            manual_mode
        )

        self.seed_widget.setVisible(
            manual_seeds
        )

        self.plot_toolbar.set_pick_available(
            manual_seeds
        )

        if manual_seeds:
            if self.seed_table.rowCount() != int(
                round(
                    self.peak_count_spin.value()
                )
            ):
                self._fill_seeds_automatically()

            else:
                self._redraw_for_seeds()

        else:
            self._stop_picking_centers()

            self._redraw_for_seeds()

    def _seed_inputs_changed(
        self,
        *_args,
    ):
        """Refill the seed table when the peak count or direction changes."""
        if hasattr(
            self,
            "seed_widget",
        ) and not self.seed_widget.isHidden():
            self._fill_seeds_automatically()

    def _model_changed_for_seeds(
        self,
        model_name: str,
    ):
        self.seed_table.setColumnHidden(
            3,
            model_name != "Pseudo-Voigt",
        )

    def _set_seed_row(
        self,
        row: int,
        center,
        height,
        fwhm,
        mixing,
    ):
        for column, value in enumerate(
            (
                center,
                height,
                fwhm,
                mixing,
            )
        ):
            item = QTableWidgetItem(
                ""
                if value is None
                else f"{float(value):.6g}"
            )

            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEditable
            )

            item.setCheckState(
                Qt.CheckState.Unchecked
            )

            self.seed_table.setItem(
                row,
                column,
                item,
            )

    def _fill_seeds_automatically(self):
        """Fill the seed table with the automatic starting values."""
        count = int(
            round(
                self.peak_count_spin.value()
            )
        )

        try:
            seeds = automatic_seed_parameters(
                self.x_values,
                self.y_values,
                count,
                self.direction_combo.currentText(),
            )

        except Exception:
            seeds = []

        self._seed_table_syncing = True

        self.seed_table.clearContents()

        self.seed_table.setRowCount(
            count
        )

        for row in range(
            count
        ):
            seed = (
                seeds[row]
                if row < len(seeds)
                else {}
            )

            self._set_seed_row(
                row,
                seed.get("center"),
                seed.get("height"),
                seed.get("fwhm"),
                seed.get("mixing"),
            )

        self._seed_table_syncing = False

        self._redraw_for_seeds()

    def _seed_item_changed(
        self,
        _item,
    ):
        if not self._seed_table_syncing:
            self._redraw_for_seeds()

    def _toggle_pick_centers(
        self,
        checked: bool,
    ):
        if checked:
            if self.seed_table.currentRow() < 0:
                self.seed_table.setCurrentCell(
                    0,
                    0,
                )

            self.plot_toolbar.set_mode(
                "pick"
            )

            self.status_label.setText(
                "Click the preview to set peak centers, one row "
                "at a time. Click the button again to finish."
            )

        else:
            self.plot_toolbar.set_mode(
                "normal"
            )

    def _stop_picking_centers(self):
        if self.plot_toolbar.mode == "pick":
            self.plot_toolbar.set_mode(
                "normal"
            )

    def _on_toolbar_mode_changed(
        self,
        mode: str,
    ):
        self.pick_centers_button.blockSignals(
            True
        )

        self.pick_centers_button.setChecked(
            mode == "pick"
        )

        self.pick_centers_button.blockSignals(
            False
        )

        self._redraw_for_seeds()

    def _on_seed_pick(
        self,
        x_value: float,
        _y_value: float,
    ):
        row = max(
            self.seed_table.currentRow(),
            0,
        )

        if row >= self.seed_table.rowCount():
            return

        self._seed_table_syncing = True

        self.seed_table.item(
            row,
            0,
        ).setText(
            f"{float(x_value):.6g}"
        )

        for column in (
            1,
            2,
        ):
            item = self.seed_table.item(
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

        self._seed_table_syncing = False

        self.seed_table.setCurrentCell(
            min(
                row + 1,
                self.seed_table.rowCount() - 1,
            ),
            0,
        )

        self._redraw_for_seeds()

    def _read_seed_parameters(self) -> list[dict]:
        """Read and validate the seed table; raise ValueError with a reason."""
        count = int(
            round(
                self.peak_count_spin.value()
            )
        )

        if self.seed_table.rowCount() != count:
            raise ValueError(
                "The seed table does not match the peak count. "
                "Click Fill Automatically."
            )

        x_min = float(
            np.min(
                self.x_values
            )
        )

        x_max = float(
            np.max(
                self.x_values
            )
        )

        uses_mixing = (
            self.model_combo.currentText()
            == "Pseudo-Voigt"
        )

        names = (
            "center",
            "height",
            "fwhm",
            "mixing",
        )

        entries = []

        for row in range(
            count
        ):
            entry = {}

            for column, name in enumerate(
                names
            ):
                if name == "mixing" and not uses_mixing:
                    continue

                item = self.seed_table.item(
                    row,
                    column,
                )

                text = (
                    item.text().strip()
                    if item is not None
                    else ""
                )

                fixed = (
                    item is not None
                    and item.checkState()
                    == Qt.CheckState.Checked
                )

                if not text:
                    if name == "center":
                        raise ValueError(
                            f"Peak {row + 1} needs a center."
                        )

                    if fixed:
                        raise ValueError(
                            f"Peak {row + 1}: the fixed {name} "
                            "needs a value."
                        )

                    continue

                try:
                    value = float(
                        text
                    )

                except ValueError:
                    raise ValueError(
                        f"Peak {row + 1}: '{text}' is not a "
                        f"number for {name}."
                    ) from None

                if not np.isfinite(
                    value
                ):
                    raise ValueError(
                        f"Peak {row + 1}: the {name} must be "
                        "a finite number."
                    )

                if name == "center" and not (
                    x_min <= value <= x_max
                ):
                    raise ValueError(
                        f"Peak {row + 1}: the center {value:g} "
                        f"is outside the ROI "
                        f"({x_min:g} to {x_max:g})."
                    )

                if name == "fwhm" and value <= 0.0:
                    raise ValueError(
                        f"Peak {row + 1}: the FWHM must be "
                        "positive."
                    )

                if name == "mixing" and not (
                    0.0 <= value <= 1.0
                ):
                    raise ValueError(
                        f"Peak {row + 1}: the mixing must be "
                        "between 0 and 1."
                    )

                entry[name] = value

                if fixed:
                    entry[f"fixed_{name}"] = True

            entries.append(
                entry
            )

        return entries

    def _draw_seed_markers(self):
        """Show seed centers while setting them (not on fitted results)."""
        if not hasattr(
            self,
            "seed_table",
        ):
            return

        if (
            self.mode_combo.currentText()
            != "Manual Peak Count"
            or self.seeding_combo.currentText()
            != "Manual"
        ):
            return

        if (
            self.current_fit_result is not None
            and not self.pick_centers_button.isChecked()
        ):
            return

        for row in range(
            self.seed_table.rowCount()
        ):
            item = self.seed_table.item(
                row,
                0,
            )

            try:
                center = float(
                    item.text()
                )

            except (
                AttributeError,
                ValueError,
            ):
                continue

            self.axes.plot(
                [center, center],
                [0.0, 1.0],
                transform=self.axes.get_xaxis_transform(),
                color="#2CA02C",
                linestyle="-.",
                linewidth=1.0,
                scalex=False,
                scaley=False,
                zorder=3,
            )

            self.axes.annotate(
                str(row + 1),
                xy=(center, 1.0),
                xycoords=(
                    "data",
                    "axes fraction",
                ),
                xytext=(0, -2),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=8,
                color="#2CA02C",
            )

    def run_deconvolution(self):
        """Run the selected fit on a worker thread with progress and cancel."""
        if getattr(self, "_fit_thread", None) is not None:
            return

        model_name = (
            self.model_combo.currentText()
        )

        baseline_mode = (
            self.baseline_combo.currentText()
        )

        peak_direction = (
            self.direction_combo.currentText()
        )

        auto_mode = (
            self.mode_combo.currentText()
            == "Auto Select 1–5 Peaks"
        )

        seed_parameters = None

        if auto_mode:
            def job(report, is_cancelled):
                return self._run_auto_selection(
                    model_name,
                    baseline_mode,
                    peak_direction,
                    report,
                    is_cancelled,
                )

        else:
            peak_count = int(
                self.peak_count_spin.value()
            )

            seed_parameters = None

            if self.seeding_combo.currentText() == "Manual":
                self._stop_picking_centers()

                try:
                    seed_parameters = self._read_seed_parameters()

                except ValueError as exc:
                    QMessageBox.warning(
                        self,
                        "Manual Seeding",
                        str(exc),
                    )

                    return

            def job(report, is_cancelled):
                fit_result = fit_multiple_peaks(
                    self.x_values,
                    self.y_values,
                    model_name=model_name,
                    baseline_mode=baseline_mode,
                    peak_count=peak_count,
                    peak_direction=peak_direction,
                    seed_parameters=seed_parameters,
                )

                if fit_result.fit_status != "success":
                    raise RuntimeError(
                        fit_result.error_message
                        or "Fit did not converge."
                    )

                return {
                    "result": fit_result,
                    "selection_note": "",
                    "auto_results": {},
                    "auto_decisions": {},
                    "recommended_peak_count": None,
                }

        self._pending_fit_settings = {
            "mode": (
                "Auto Select 1-5 Peaks"
                if auto_mode
                else "Manual Peak Count"
            ),
            "baseline": baseline_mode,
            "seeding": (
                "Manual"
                if seed_parameters is not None
                else "Auto"
            ),
            "seeds": seed_parameters,
        }

        self.run_button.setEnabled(
            False
        )

        self.status_label.setText(
            "Running deconvolution..."
        )

        self._fit_progress = QProgressDialog(
            "Running deconvolution...",
            "Cancel",
            0,
            0,
            self,
        )

        self._fit_progress.setWindowTitle(
            "Deconvolution"
        )

        self._fit_progress.setWindowModality(
            Qt.WindowModality.WindowModal
        )

        self._fit_progress.setMinimumDuration(
            0
        )

        self._fit_progress.setAutoClose(
            False
        )

        self._fit_progress.setAutoReset(
            False
        )

        self._fit_thread = QThread(
            self
        )

        self._fit_worker = CallableWorker(
            job
        )

        self._fit_worker.moveToThread(
            self._fit_thread
        )

        self._fit_thread.started.connect(
            self._fit_worker.run
        )

        self._fit_worker.status_changed.connect(
            self._fit_progress.setLabelText
        )

        self._fit_worker.progress_changed.connect(
            self._on_fit_progress
        )

        self._fit_worker.completed.connect(
            self._on_fit_completed
        )

        self._fit_worker.failed.connect(
            self._on_fit_failed
        )

        self._fit_worker.cancelled.connect(
            self._on_fit_cancelled
        )

        self._fit_progress.canceled.connect(
            self._fit_worker.request_cancel
        )

        self._fit_progress.canceled.connect(
            self._on_cancel_requested
        )

        self._fit_progress.show()

        self._fit_thread.start()

    def _on_fit_progress(
        self,
        completed: int,
        total: int,
    ):
        progress = getattr(
            self,
            "_fit_progress",
            None,
        )

        if progress is None:
            return

        progress.setRange(
            0,
            int(total),
        )

        progress.setValue(
            int(completed)
        )

    def _on_cancel_requested(self):
        self.status_label.setText(
            "Cancelling after the current fit finishes..."
        )

    def _finish_fit_job(self):
        """Stop the worker thread and close the progress dialog."""
        progress = getattr(self, "_fit_progress", None)
        thread = getattr(self, "_fit_thread", None)
        worker = getattr(self, "_fit_worker", None)

        self._fit_progress = None
        self._fit_thread = None
        self._fit_worker = None

        if progress is not None:
            progress.canceled.disconnect()
            progress.close()
            progress.deleteLater()

        if thread is not None:
            thread.quit()
            thread.wait()
            thread.deleteLater()

        if worker is not None:
            worker.deleteLater()

        self.run_button.setEnabled(
            True
        )

    def _apply_fit_outcome(
        self,
        outcome: dict,
    ):
        self.selection_note = outcome["selection_note"]

        self.auto_results = outcome["auto_results"]

        self.auto_decisions = outcome["auto_decisions"]

        self.recommended_peak_count = outcome[
            "recommended_peak_count"
        ]

        self.current_fit_result = outcome["result"]

        self.fit_settings_used = dict(
            getattr(
                self,
                "_pending_fit_settings",
                {},
            )
        )

    def _on_fit_completed(
        self,
        outcome,
    ):
        self._finish_fit_job()

        try:
            self._apply_fit_outcome(
                outcome
            )

            self.accept_button.setEnabled(
                True
            )

            self.clear_button.setEnabled(
                True
            )

            self.appearance_group.setEnabled(
                True
            )

            self._update_result_panels()

            self._draw_plot()

            self.status_label.setText(
                "Deconvolution completed successfully."
            )

        except Exception as exc:
            self._on_fit_failed(
                str(exc)
            )

    def _on_fit_failed(
        self,
        message: str,
    ):
        self._finish_fit_job()

        self.current_fit_result = None

        self.accept_button.setEnabled(
            False
        )

        self.clear_button.setEnabled(
            False
        )

        self.appearance_group.setEnabled(
            False
        )

        self.status_label.setText(
            f"Deconvolution failed: {message}"
        )

        QMessageBox.critical(
            self,
            "Deconvolution Failed",
            message,
        )

    def _on_fit_cancelled(self):
        self._finish_fit_job()

        self.status_label.setText(
            "Deconvolution cancelled. The previous result was kept."
        )

    def closeEvent(self, event):
        """Stop a running fit cleanly before the window closes."""
        worker = getattr(self, "_fit_worker", None)

        if worker is not None:
            worker.request_cancel()

            self._finish_fit_job()

        super().closeEvent(
            event
        )

    def _limit_seed_center_sets(
        self,
        seed_center_sets: list[list[float]] | None,
        maximum_sets: int = 6,
    ) -> list[list[float]] | None:
        """Keep a small, diverse set of automatic multistart center seeds."""
        if not seed_center_sets:
            return None

        x_sorted = np.sort(
            self.x_values
        )

        x_steps = np.diff(
            x_sorted
        )

        positive_steps = x_steps[
            x_steps > 0
        ]

        if positive_steps.size:
            center_tolerance = max(
                3.0
                * float(
                    np.median(
                        positive_steps
                    )
                ),
                np.finfo(float).eps,
            )

        else:
            center_tolerance = 1e-12

        unique_sets = []

        for centers in seed_center_sets:
            numeric_centers = np.asarray(
                centers,
                dtype=float,
            ).reshape(-1)

            if not np.all(
                np.isfinite(
                    numeric_centers
                )
            ):
                continue

            numeric_centers = np.sort(
                numeric_centers
            )

            if any(
                np.allclose(
                    numeric_centers,
                    previous,
                    rtol=0.0,
                    atol=center_tolerance,
                )
                for previous in unique_sets
            ):
                continue

            unique_sets.append(
                numeric_centers
            )

            if len(
                unique_sets
            ) >= maximum_sets:
                break

        return [
            centers.tolist()
            for centers in unique_sets
        ]

    def _annotate_auto_candidate(
        self,
        result: OneDPeakFitResult,
        previous_result: OneDPeakFitResult | None,
    ):
        """Attach the BIC improvement over the previous candidate."""
        if (
            previous_result is None
            or previous_result.bic is None
            or result.bic is None
            or not np.isfinite(
                previous_result.bic
            )
            or not np.isfinite(
                result.bic
            )
        ):
            result.bic_improvement = None

            return

        result.bic_improvement = float(
            previous_result.bic - result.bic
        )

        if (
            previous_result is None
            or previous_result.bic is None
            or result.bic is None
            or not np.isfinite(
                previous_result.bic
            )
            or not np.isfinite(
                result.bic
            )
        ):
            result.bic_improvement = None

            return

        result.bic_improvement = float(
            previous_result.bic - result.bic
        )

    def _run_auto_selection(
        self,
        model_name: str,
        baseline_mode: str,
        peak_direction: str = DEFAULT_PEAK_DIRECTION,
        report=None,
        is_cancelled=None,
    ) -> dict | None:
        """Fit one through five peaks and recommend lowest finite-BIC result."""
        all_results: dict[
            int,
            OneDPeakFitResult,
        ] = {}

        successful_results: dict[
            int,
            OneDPeakFitResult,
        ] = {}

        previous_result = None

        for peak_count in range(
            1,
            6,
        ):
            if is_cancelled is not None and is_cancelled():
                return None

            if report is not None:
                report(
                    peak_count - 1,
                    5,
                    f"Fitting {peak_count} peak(s)...",
                )

            seed_centers = None

            seed_center_sets = None

            if (
                previous_result is not None
                and previous_result.fit_status == "success"
                and previous_result.residual is not None
            ):
                existing_centers = [
                    peak.center
                    for peak in previous_result.peak_results
                    if peak.center is not None
                ]

                residual_candidates = residual_seed_centers(
                    self.x_values,
                    previous_result.residual,
                    existing_centers,
                    maximum_candidates=2,
                    direction=peak_direction,
                )

                derivative_candidates = derivative_seed_centers(
                    self.x_values,
                    self.y_values,
                    existing_centers,
                    maximum_candidates=2,
                    direction=peak_direction,
                )

                candidate_centers = []

                x_sorted = np.sort(
                    self.x_values
                )

                x_steps = np.diff(
                    x_sorted
                )

                positive_steps = x_steps[
                    x_steps > 0
                ]

                if positive_steps.size:
                    duplicate_tolerance = (
                        3.0
                        * float(
                            np.median(
                                positive_steps
                            )
                        )
                    )

                else:
                    duplicate_tolerance = 1e-12

                for center in (
                    residual_candidates
                    + derivative_candidates
                ):
                    if not any(
                        np.isclose(
                            center,
                            existing,
                            rtol=0.0,
                            atol=duplicate_tolerance,
                        )
                        for existing in candidate_centers
                    ):
                        candidate_centers.append(
                            center
                        )

                if candidate_centers:
                    seed_center_sets = [
                        [
                            *existing_centers,
                            candidate_center,
                        ]
                        for candidate_center in candidate_centers
                    ]

                    seed_centers = seed_center_sets[0]

                split_center_sets = split_peak_center_sets(
                    previous_result.peak_results,
                    self.x_values,
                    peak_count,
                )

                if split_center_sets:
                    if seed_center_sets is None:
                        seed_center_sets = []

                    seed_center_sets.extend(
                        split_center_sets
                    )

                seed_center_sets = self._limit_seed_center_sets(
                    seed_center_sets,
                    maximum_sets=6,
                )

                if seed_center_sets:
                    seed_centers = seed_center_sets[0]

            result = fit_multiple_peaks(
                self.x_values,
                self.y_values,
                model_name=model_name,
                baseline_mode=baseline_mode,
                peak_count=peak_count,
                seed_centers=seed_centers,
                seed_center_sets=seed_center_sets,
                peak_direction=peak_direction,
            )

            if result.fit_status == "success":
                self._annotate_auto_candidate(
                    result,
                    previous_result,
                )

            all_results[peak_count] = result

            if result.fit_status != "success":
                continue

            if result.bic is None:
                continue

            if not np.isfinite(
                result.bic
            ):
                continue

            successful_results[peak_count] = result

            previous_result = result

        if is_cancelled is not None and is_cancelled():
            return None

        if report is not None:
            report(
                5,
                5,
                "Selecting the best model...",
            )

        if not successful_results:
            raise RuntimeError(
                "No candidate peak model converged."
            )

        recommended_count, decisions, noise_sigma = select_peak_count(
            self.x_values,
            self.y_values,
            successful_results,
        )

        recommended_result = successful_results[recommended_count]

        rejected = [
            decision
            for decision in decisions
            if not decision.accepted
        ]

        if recommended_result.selection_status != "valid":
            selection_note = (
                "No fully valid candidate was found. "
                "The simplest successful model is shown provisionally."
            )

        elif rejected:
            selection_note = (
                f"Selection stopped before {rejected[0].peak_count} peaks: "
                f"{rejected[0].reason}. "
                f"Estimated noise level: {noise_sigma:.4g} (data units)."
            )

        else:
            selection_note = (
                "All tested peak counts passed the sequential tests. "
                f"Estimated noise level: {noise_sigma:.4g} (data units)."
            )

        return {
            "result": recommended_result,
            "selection_note": selection_note,
            "auto_results": all_results,
            "auto_decisions": {
                decision.peak_count: decision
                for decision in decisions
            },
            "recommended_peak_count": recommended_count,
        }

    def _choose_color(
        self,
        style_key: str,
        button: QPushButton,
    ):
        """Open a palette dialog and store the selected plot color."""
        if style_key == "title":
            current_color = self.plot_style[
                "title"
            ]["color"]

        else:
            current_color = self.plot_style[
                style_key
            ]["color"]

        selected = QColorDialog.getColor(
            QColor(
                current_color
            ),
            self,
            "Choose Plot Color",
        )

        if not selected.isValid():
            return

        color_name = selected.name()

        if style_key == "title":
            self.plot_style["title"][
                "color"
            ] = color_name

        else:
            self.plot_style[style_key][
                "color"
            ] = color_name

        button.setStyleSheet(
            (
                "background-color: "
                f"{color_name};"
            )
        )

        self._apply_plot_appearance()


    def _apply_plot_appearance(
        self,
        *_,
    ):
        """Read style controls and redraw the preview immediately."""
        self.plot_style["title"]["text"] = (
            self.title_text_edit.text()
        )

        self.plot_style["title"]["size"] = (
            self.title_size_spin.value()
        )

        self.plot_style["title"]["bold"] = (
            self.title_bold_check.isChecked()
        )

        self.plot_style["x_label"]["text"] = (
            self.x_label_edit.currentText().strip()
        )

        self.plot_style["x_label"]["size"] = (
            self.axis_label_size_spin.value()
        )

        self.plot_style["x_label"]["bold"] = (
            self.axis_label_bold_check.isChecked()
        )

        self.plot_style["y_label"]["text"] = (
            self.y_label_edit.currentText().strip()
        )

        self.plot_style["y_label"]["size"] = (
            self.axis_label_size_spin.value()
        )

        self.plot_style["y_label"]["bold"] = (
            self.axis_label_bold_check.isChecked()
        )

        self.plot_style["ticks"]["size"] = (
            self.tick_size_spin.value()
        )

        self.plot_style["ticks"]["bold"] = (
            self.tick_bold_check.isChecked()
        )

        self.plot_style["frame"]["linewidth"] = (
            self.frame_width_spin.value()
        )

        for style_key, controls in self.curve_controls.items():
            self.plot_style[style_key]["visible"] = (
                controls["visible"].isChecked()
            )

            self.plot_style[style_key]["linewidth"] = (
                controls["width"].value()
            )

            self.plot_style[style_key]["linestyle"] = (
                controls["line"].currentData()
            )

            if "marker" in controls:
                self.plot_style[style_key]["marker"] = (
                    controls["marker"].currentData()
                )

        self._draw_plot()


    def _export_preview_image(
        self,
    ):
        """Save the currently customized preview figure to an image file."""
        if self.current_fit_result is None:
            QMessageBox.warning(
                self,
                "No Fit Available",
                "Run deconvolution before exporting.",
            )

            return

        file_path, selected_filter = (
            QFileDialog.getSaveFileName(
                self,
                "Export Deconvolution Preview",
                "deconvolution_preview.png",
                (
                    "PNG Image (*.png);;"
                    "JPEG Image (*.jpg *.jpeg);;"
                    "TIFF Image (*.tif *.tiff);;"
                    "PDF Document (*.pdf);;"
                    "SVG Vector Image (*.svg)"
                ),
            )
        )

        if not file_path:
            return

        if not Path(
            file_path
        ).suffix:
            selected_extensions = {
                "PNG Image (*.png)": ".png",
                "JPEG Image (*.jpg *.jpeg)": ".jpg",
                "TIFF Image (*.tif *.tiff)": ".tiff",
                "PDF Document (*.pdf)": ".pdf",
                "SVG Vector Image (*.svg)": ".svg",
            }

            file_path += selected_extensions.get(
                selected_filter,
                ".png",
            )

        dpi = self.export_dpi_spin.value()

        try:
            self.figure.savefig(
                file_path,
                dpi=dpi,
                bbox_inches="tight",
            )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Image Export Failed",
                str(exc),
            )

            return

        QMessageBox.information(
            self,
            "Image Exported",
            (
                "The customized preview was exported "
                f"at {dpi} DPI."
            ),
        )


    def _export_fit_csv(
        self,
    ):
        """Export fit metadata followed by original and fitted curves as CSV."""
        result = self.current_fit_result

        if result is None:
            QMessageBox.warning(
                self,
                "No Fit Available",
                "Run deconvolution before exporting.",
            )

            return

        file_path, selected_filter = (
            QFileDialog.getSaveFileName(
                self,
                "Export Deconvolution CSV",
                "deconvolution_fit.csv",
                "CSV Files (*.csv)",
            )
        )

        if not file_path:
            return

        if not file_path.lower().endswith(
            ".csv"
        ):
            file_path += ".csv"

        try:
            with open(
                file_path,
                "w",
                encoding="utf-8",
                newline="",
            ) as csv_file:
                csv_file.write(
                    "# ROI Deconvolution Export\n"
                )

                csv_file.write(
                    f"# Model,{result.model_name}\n"
                )

                csv_file.write(
                    f"# Peak direction,{result.peak_direction}\n"
                )

                settings = getattr(
                    self,
                    "fit_settings_used",
                    {},
                )

                csv_file.write(
                    f"# Mode,{settings.get('mode', '')}\n"
                )

                csv_file.write(
                    f"# Baseline,{settings.get('baseline', '')}\n"
                )

                csv_file.write(
                    f"# Seeding,{settings.get('seeding', '')}\n"
                )

                for number, seed in enumerate(
                    settings.get("seeds") or [],
                    start=1,
                ):
                    csv_file.write(
                        f"# Seed P{number},{_seed_text(seed)}\n"
                    )

                csv_file.write(
                    f"# ROI,{self.roi_text}\n"
                )

                csv_file.write(
                    f"# X label,{self.x_label}\n"
                )

                csv_file.write(
                    f"# Y label,{self.y_label}\n"
                )

                csv_file.write(
                    f"# Fit status,{result.fit_status}\n"
                )

                csv_file.write(
                    f"# R squared,{result.r_squared}\n"
                )

                csv_file.write(
                    f"# RSS,{result.rss}\n"
                )

                csv_file.write(
                    f"# Normalized RSS,{result.normalized_rss}\n"
                )

                csv_file.write(
                    f"# RMSE,{result.rmse}\n"
                )

                csv_file.write(
                    (
                        "# Reduced chi squared,"
                        f"{result.reduced_chi_squared}\n"
                    )
                )

                csv_file.write(
                    f"# AIC,{result.aic}\n"
                )

                csv_file.write(
                    f"# AICc,{result.aicc}\n"
                )

                csv_file.write(
                    f"# BIC,{result.bic}\n"
                )

                csv_file.write(
                    (
                        "# Adjusted R squared,"
                        f"{result.adjusted_r_squared}\n"
                    )
                )

                csv_file.write(
                    (
                        "# Recommended peak count,"
                        f"{self.recommended_peak_count}\n"
                    )
                )

                csv_file.write(
                    (
                        "# Selection status,"
                        f"{result.selection_status}\n"
                    )
                )

                csv_file.write(
                    (
                        "# Valid peak count,"
                        f"{result.valid_peak_count}\n"
                    )
                )

                csv_file.write(
                    (
                        "# Warnings,"
                        f"{' | '.join(result.warnings)}\n"
                    )
                )

                csv_file.write(
                    "# Peak properties\n"
                )

                csv_file.write(
                    (
                        "# Peak,Center,Center Error,"
                        "Height,Height Error,FWHM,"
                        "FWHM Error,Area,Area Error,"
                        "Mixing,Mixing Error,Polarity\n"
                    )
                )

                for peak in result.peak_results:
                    mixing_value = (
                        ""
                        if peak.mixing is None
                        else peak.mixing
                    )

                    mixing_error_value = (
                        ""
                        if peak.mixing_error is None
                        else peak.mixing_error
                    )

                    csv_file.write(
                        (
                            f"# P{peak.peak_number},"
                            f"{peak.center},"
                            f"{peak.center_error},"
                            f"{peak.height},"
                            f"{peak.height_error},"
                            f"{peak.fwhm},"
                            f"{peak.fwhm_error},"
                            f"{peak.area},"
                            f"{peak.area_error},"
                            f"{mixing_value},"
                            f"{mixing_error_value},"
                            f"{peak.polarity}\n"
                        )
                    )

                csv_file.write(
                    "\n"
                )

                column_names = [
                    self.x_label or "X",
                    "Original Data",
                    "Total Fit",
                    "Baseline",
                    "Residual",
                ]

                component_arrays = list(
                    result.component_curves or []
                )

                for index in range(
                    len(component_arrays)
                ):
                    column_names.append(
                        f"Peak {index + 1}"
                    )

                csv_file.write(
                    ",".join(
                        _csv_value(
                            name
                        )
                        for name in column_names
                    )
                    + "\n"
                )

                total_fit = (
                    result.total_fitted_curve
                    if result.total_fitted_curve is not None
                    else np.full_like(
                        self.y_values,
                        np.nan,
                        dtype=float,
                    )
                )

                baseline = (
                    result.baseline_curve
                    if result.baseline_curve is not None
                    else np.full_like(
                        self.y_values,
                        np.nan,
                        dtype=float,
                    )
                )

                residual = (
                    result.residual
                    if result.residual is not None
                    else np.full_like(
                        self.y_values,
                        np.nan,
                        dtype=float,
                    )
                )

                for row_index in range(
                    self.x_values.size
                ):
                    row_values = [
                        self.x_values[row_index],
                        self.y_values[row_index],
                        total_fit[row_index],
                        baseline[row_index],
                        residual[row_index],
                    ]

                    for component in component_arrays:
                        row_values.append(
                            component[row_index]
                        )

                    csv_file.write(
                        ",".join(
                            _csv_value(
                                value
                            )
                            for value in row_values
                        )
                        + "\n"
                    )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "CSV Export Failed",
                str(exc),
            )

            return

        QMessageBox.information(
            self,
            "CSV Exported",
            "Fit metadata and fitted curve data were exported.",
        )

    def clear_deconvolution(self):
        """Clear current fit display without closing ROI workspace."""
        self.current_fit_result = None

        self.auto_results = {}

        self.recommended_peak_count = None

        self.selection_note = ""

        self.accept_button.setEnabled(
            False
        )

        self.clear_button.setEnabled(
            False
        )

        self.peak_results_label.setPlainText(
            "Run deconvolution to view peak parameters."
        )

        self.comparison_table.setRowCount(
            0
        )

        self.recommendation_label.setPlainText(
            "Auto mode compares 1–5 peak models "
            "using BIC, AIC, and reduced χ²."
        )

        self.diagnostics_label.setPlainText(
            "Warnings and fit diagnostics appear here."
        )

        self.status_label.setText(
            "Deconvolution cleared."
        )

        self._draw_plot()

    def accept_current_fit(self):
        """Emit accepted ROI-fit result back to the main 1D workbench."""
        if self.current_fit_result is None:
            return

        payload = {
            "fit_result": deepcopy(
                self.current_fit_result
            ),
            "model_name": (
                self.model_combo.currentText()
            ),
            "baseline_mode": (
                self.baseline_combo.currentText()
            ),
            "peak_count": len(
                self.current_fit_result.peak_results
            ),
            "mode": (
                self.mode_combo.currentText()
            ),
            "recommended_peak_count": (
                self.recommended_peak_count
            ),
        }

        self.fit_accepted.emit(
            payload
        )

        self.status_label.setText(
            "Fit accepted in the main plotter."
        )

    def _comparison_table_key_press(
        self,
        event,
    ):
        """Support Ctrl+C for selected comparison-table cells."""
        if (
            event.key()
            == Qt.Key.Key_C
            and event.modifiers()
            & Qt.KeyboardModifier.ControlModifier
        ):
            self._copy_comparison_table()

            return

        QTableWidget.keyPressEvent(
            self.comparison_table,
            event,
        )

    def _copy_comparison_table(
        self,
    ):
        """Copy the visible comparison table as tab-separated text."""
        selected = self.comparison_table.selectedItems()

        if not selected:
            return

        rows = sorted(
            {
                item.row()
                for item in selected
            }
        )

        columns = sorted(
            {
                item.column()
                for item in selected
            }
        )

        lines = []

        header_values = []

        for column in columns:
            header_values.append(
                self.comparison_table.horizontalHeaderItem(
                    column
                ).text()
            )

        lines.append(
            "\t".join(
                header_values
            )
        )

        for row in rows:
            values = []

            for column in columns:
                item = self.comparison_table.item(
                    row,
                    column,
                )

                values.append(
                    item.text()
                    if item is not None
                    else ""
                )

            lines.append(
                "\t".join(
                    values
                )
            )

        QApplication.clipboard().setText(
            "\n".join(
                lines
            )
        )

    @staticmethod
    def _candidate_status_text(candidate, decision) -> str:
        """Return the table status for one automatic candidate."""
        if decision is not None:
            verdict = "Accepted" if decision.accepted else "Rejected"

            return f"{verdict}: {decision.reason}"

        if candidate.selection_status == "valid":
            return "Valid"

        return (
            "Excluded: "
            f"{candidate.weak_peak_count} weak, "
            f"{candidate.boundary_peak_count} edge, "
            f"{candidate.narrow_peak_count} narrow, "
            f"{candidate.broad_peak_count} broad"
        )

    def _update_result_panels(self):
        """Refresh parameters, comparison output, and diagnostics."""
        result = self.current_fit_result

        if result is None:
            return

        peak_lines = []

        for peak in result.peak_results:
            fixed_items = []

            if peak.fixed_center:
                fixed_items.append(
                    "center fixed"
                )

            if peak.fixed_height:
                fixed_items.append(
                    "height fixed"
                )

            if peak.fixed_fwhm:
                fixed_items.append(
                    "FWHM fixed"
                )

            if peak.fixed_mixing:
                fixed_items.append(
                    "mixing fixed"
                )

            fixed_text = (
                f" [{', '.join(fixed_items)}]"
                if fixed_items
                else ""
            )

            polarity_text = (
                " (dip)"
                if peak.polarity < 0
                else ""
            )

            mixing_text = (
                ", Mixing="
                f"{_format_value(peak.mixing)} "
                f"± {_format_value(peak.mixing_error)}"
                if peak.mixing is not None
                else ""
            )

            peak_lines.append(
                f"P{peak.peak_number}{polarity_text}: "
                f"Center={_format_value(peak.center)} "
                f"± {_format_value(peak.center_error)}, "
                f"Height={_format_value(peak.height)} "
                f"± {_format_value(peak.height_error)}, "
                f"FWHM={_format_value(peak.fwhm)} "
                f"± {_format_value(peak.fwhm_error)}"
                f"{mixing_text}, "
                f"Area={_format_value(peak.area)} "
                f"± {_format_value(peak.area_error)}"
                f"{fixed_text}"
            )

        self.peak_results_label.setPlainText(
            "\n".join(
                peak_lines
            )
            or "No peak parameters available."
        )

        self.comparison_table.setRowCount(
            0
        )

        if self.auto_results:
            decisions = getattr(
                self,
                "auto_decisions",
                {},
            )

            point_count = int(
                np.asarray(
                    self.y_values
                ).size
            )

            for peak_count in range(
                1,
                6,
            ):
                candidate = self.auto_results.get(
                    peak_count
                )

                row = self.comparison_table.rowCount()

                self.comparison_table.insertRow(
                    row
                )

                if (
                    candidate is None
                    or candidate.fit_status != "success"
                ):
                    values = [
                        str(peak_count),
                        "Failed",
                        *["—"] * 11,
                        "Fit failed",
                        "—",
                    ]

                else:
                    values = [
                        str(peak_count),
                        self._candidate_status_text(
                            candidate,
                            decisions.get(peak_count),
                        ),
                        _format_value(
                            candidate.r_squared
                        ),
                        _format_value(
                            candidate.adjusted_r_squared
                        ),
                        _format_value(
                            candidate.rss
                        ),
                        _format_value(
                            candidate.normalized_rss
                        ),
                        _format_value(
                            candidate.reduced_chi_squared
                        ),
                        _format_value(
                            candidate.aic
                        ),
                        _format_value(
                            candidate.aicc
                        ),
                        _format_value(
                            candidate.bic
                        ),
                        _format_value(
                            candidate.bic_improvement
                        ),
                        _format_value(
                            f_test_p_value(
                                self.auto_results.get(
                                    peak_count - 1
                                ),
                                candidate,
                                point_count,
                            )
                        ),
                        _format_value(
                            candidate.valid_peak_count
                        ),
                        str(
                            len(
                                candidate.warnings
                            )
                        ),
                        str(
                            candidate.unresolved_overlap_count
                        ),
                    ]

                for column, value in enumerate(
                    values
                ):
                    item = QTableWidgetItem(
                        value
                    )

                    if (
                        candidate is not None
                        and peak_count
                        == self.recommended_peak_count
                    ):
                        item.setBackground(
                            Qt.GlobalColor.yellow
                        )

                    self.comparison_table.setItem(
                        row,
                        column,
                        item,
                    )

            recommended = self.auto_results.get(
                self.recommended_peak_count
            )

            if recommended is None:
                self.recommendation_label.setPlainText(
                    "No recommended model is available."
                )

                return

            recommendation_status = (
                "PROVISIONAL"
                if self.selection_note.startswith(
                    "No fully valid"
                )
                else "VALID"
            )

            next_best = next_best_candidate(
                self.auto_results,
                decisions,
                self.recommended_peak_count,
            )

            if next_best is None:
                next_best_text = (
                    "Next best model: none passes the validity checks."
                )

            else:
                next_count, bic_difference, next_reason = next_best

                next_best_text = (
                    f"Next best model: {next_count} peak(s), "
                    f"BIC {bic_difference:+.1f} relative to the "
                    "recommendation"
                    + (
                        f" ({next_reason})"
                        if next_reason
                        else ""
                    )
                )

            self.recommendation_label.setPlainText(
                (
                    f"Recommendation ({recommendation_status}): "
                    f"{self.recommended_peak_count} peak(s)\n"
                    f"{self.selection_note}\n"
                    f"BIC = {_format_value(recommended.bic)}\n"
                    f"Valid components = "
                    f"{_format_value(recommended.valid_peak_count)} "
                    f"of {self.recommended_peak_count}\n"
                    "ΔBIC from simpler model = "
                    f"{_format_value(recommended.bic_improvement)}\n"
                    f"{next_best_text}\n"
                    "Note: The Status column shows why each "
                    "candidate was accepted or rejected."
                )
            )

        else:
            self.comparison_table.setRowCount(
                0
            )

            self.recommendation_label.setPlainText(
                "Manual fit\n"
                f"R² = {_format_value(result.r_squared)}\n"
                f"RSS = {_format_value(result.rss)}\n"
                "Reduced χ² = "
                f"{_format_value(result.reduced_chi_squared)}\n"
                f"AIC = {_format_value(result.aic)}\n"
                f"BIC = {_format_value(result.bic)}"
            )

        diagnostic_lines = [
            _fit_confidence_message(
                result
            )
        ]

        diagnostic_lines.extend(
            result.warnings
        )

        structure_message = residual_structure_message(
            result
        )

        if structure_message is not None:
            diagnostic_lines.append(
                structure_message
            )

        overlap_results = peak_overlap_ratios(
            result.peak_results
        )

        if overlap_results:
            diagnostic_lines.append(
                ""
            )

            diagnostic_lines.append(
                "Peak overlap:"
            )

            for overlap in overlap_results:
                diagnostic_lines.append(
                    (
                        f"P{overlap['left_peak']}–"
                        f"P{overlap['right_peak']}: "
                        f"ratio={_format_value(overlap['ratio'])} "
                        f"({overlap['level']})"
                    )
                )

        if not diagnostic_lines:
            diagnostic_lines.append(
                "No warnings."
            )

        self.diagnostics_label.setPlainText(
            "\n".join(
                diagnostic_lines
            )
        )

    def _legend_location(
        self,
    ) -> str:
        """Map legend UI labels to Matplotlib legend locations."""
        locations = {
            "Best": "best",
            "Upper right": "upper right",
            "Upper left": "upper left",
            "Lower right": "lower right",
            "Lower left": "lower left",
            "Center right": "center right",
            "Center left": "center left",
            "Upper center": "upper center",
            "Lower center": "lower center",
        }

        return locations.get(
            self.legend_position_combo.currentText(),
            "best",
        )

    def _draw_fill_layers(self, result):
        """Fill under the total fit and/or the peaks (off by default)."""
        settings = self.fill_controls.settings()

        if settings.mode == "Off":
            return

        palette = [
            "#1F77B4",
            "#D62728",
            "#2CA02C",
            "#9467BD",
            "#FF7F0E",
        ]

        components = (
            list(result.component_curves)
            if self.plot_style["peaks"]["visible"]
            else []
        )

        colors = [
            palette[index % len(palette)]
            for index in range(len(components))
        ]

        total = (
            result.total_fitted_curve
            if self.plot_style["total_fit"]["visible"]
            else None
        )

        draw_peak_fill(
            self.axes,
            self.x_values,
            result.baseline_curve,
            components,
            colors,
            total_curve=total,
            total_color=self.plot_style["total_fit"]["color"],
            settings=settings,
        )

    def _draw_plot(self):
        """Draw the ROI preview using the current appearance settings."""
        self.axes.clear()

        self.figure.set_facecolor(
            "#FFFFFF"
        )

        self.axes.set_facecolor(
            "#FFFFFF"
        )

        original_style = self.plot_style[
            "original_data"
        ]

        if original_style["visible"]:
            self.axes.plot(
                self.x_values,
                self.y_values,
                color=original_style["color"],
                linewidth=original_style["linewidth"],
                linestyle=original_style["linestyle"],
                marker=original_style["marker"],
                markersize=max(
                    2.0,
                    original_style["linewidth"] * 2.0,
                ),
                label="Original Data",
            )

        result = self.current_fit_result

        if result is not None:
            self._draw_fill_layers(result)

            view = self.fill_controls.settings().view

            total_style = self.plot_style[
                "total_fit"
            ]

            if (
                total_style["visible"]
                and shows_fit(view)
                and result.total_fitted_curve is not None
            ):
                self.axes.plot(
                    self.x_values,
                    result.total_fitted_curve,
                    color=total_style["color"],
                    linewidth=total_style["linewidth"],
                    linestyle=total_style["linestyle"],
                    label="Total Fit",
                )

            peak_style = self.plot_style[
                "peaks"
            ]

            if peak_style["visible"] and shows_components(view):
                component_colors = [
                    "#1F77B4",
                    "#D62728",
                    "#2CA02C",
                    "#9467BD",
                    "#FF7F0E",
                ]

                for index, component in enumerate(
                    result.component_curves,
                    start=1,
                ):
                    peak_color = component_colors[
                        (index - 1)
                        % len(component_colors)
                    ]

                    self.axes.plot(
                        self.x_values,
                        component,
                        color=peak_color,
                        linestyle=peak_style["linestyle"],
                        linewidth=peak_style["linewidth"],
                        label=f"Peak {index}",
                    )

            baseline_style = self.plot_style[
                "baseline"
            ]

            if (
                baseline_style["visible"]
                and result.baseline_curve is not None
            ):
                self.axes.plot(
                    self.x_values,
                    result.baseline_curve,
                    color=baseline_style["color"],
                    linestyle=baseline_style["linestyle"],
                    linewidth=baseline_style["linewidth"],
                    label="Fit Baseline",
                )

            residual_style = self.plot_style[
                "residual"
            ]

            if (
                residual_style["visible"]
                and result.residual is not None
            ):
                self.axes.plot(
                    self.x_values,
                    result.residual,
                    color=residual_style["color"],
                    linestyle=residual_style["linestyle"],
                    linewidth=residual_style["linewidth"],
                    label="Residual",
                )

                self.axes.axhline(
                    0.0,
                    color=residual_style["color"],
                    alpha=0.45,
                    linewidth=max(
                        0.5,
                        residual_style["linewidth"] * 0.7,
                    ),
                )

        title_style = self.plot_style["title"]

        self.axes.set_title(
            title_style["text"],
            fontsize=title_style["size"],
            fontweight=(
                "bold"
                if title_style["bold"]
                else "normal"
            ),
            color=title_style["color"],
        )

        x_style = self.plot_style["x_label"]

        self.axes.set_xlabel(
            x_style["text"],
            fontsize=x_style["size"],
            fontweight=(
                "bold"
                if x_style["bold"]
                else "normal"
            ),
        )

        y_style = self.plot_style["y_label"]

        self.axes.set_ylabel(
            y_style["text"],
            fontsize=y_style["size"],
            fontweight=(
                "bold"
                if y_style["bold"]
                else "normal"
            ),
        )

        tick_style = self.plot_style["ticks"]

        for tick_label in (
            self.axes.get_xticklabels()
            + self.axes.get_yticklabels()
        ):
            tick_label.set_fontsize(
                tick_style["size"]
            )

            tick_label.set_fontweight(
                (
                    "bold"
                    if tick_style["bold"]
                    else "normal"
                )
            )

        self.axes.grid(
            False
        )

        frame_style = self.plot_style[
            "frame"
        ]

        for spine in self.axes.spines.values():
            spine.set_linewidth(
                frame_style["linewidth"]
            )

        handles, labels = (
            self.axes.get_legend_handles_labels()
        )

        if (
            handles
            and self.legend_visible_check.isChecked()
        ):
            self.axes.legend(
                loc=self._legend_location(),
                frameon=False,
                prop={
                    "size": self.legend_font_size_spin.value(),
                    "weight": (
                        "bold"
                        if self.legend_bold_check.isChecked()
                        else "normal"
                    ),
                },
            )

        self._draw_seed_markers()

        self.plot_toolbar.reapply_view()

        self.canvas.draw_idle()


def _fit_confidence_message(
    result: OneDPeakFitResult,
) -> str:
    """Return one concise, user-facing fit-confidence summary."""
    if result.fit_status != "success":
        return "Fit confidence: unavailable."

    if result.selection_status == "invalid":
        if result.broad_peak_count:
            return (
                "Fit confidence: low — one or more "
                "components are too broad relative to "
                "the selected ROI."
            )

        return (
            "Fit confidence: low — one or more "
            "components failed plausibility checks."
        )

    overlap_results = peak_overlap_ratios(
        result.peak_results
    )

    if any(
        overlap["ratio"] < 0.75
        for overlap in overlap_results
    ):
        return (
            "Fit confidence: moderate — strong peak "
            "overlap makes individual height and area "
            "estimates less certain."
        )

    if any(
        overlap["ratio"] < 1.25
        for overlap in overlap_results
    ):
        return (
            "Fit confidence: good — moderate peak "
            "overlap is present."
        )

    if result.warnings:
        return (
            "Fit confidence: moderate — review "
            "diagnostic warnings."
        )

    if len(
        result.peak_results
    ) == 1:
        return (
            "Fit confidence: moderate — this is the "
            "simplest valid model. Review residuals if "
            "a hidden shoulder is expected."
        )

    return (
        "Fit confidence: good — components are "
        "well separated with no major warnings."
    )

def _csv_value(
    value,
) -> str:
    """Safely format one CSV value."""
    text = str(
        value
    )

    if (
        ","
        in text
        or '"'
        in text
        or "\n"
        in text
    ):
        text = (
            '"'
            + text.replace(
                '"',
                '""',
            )
            + '"'
        )

    return text

def _seed_text(seed: dict) -> str:
    """Format one seed dictionary for the CSV metadata block."""
    return "; ".join(
        f"{key}={value}"
        for key, value in seed.items()
    )

def _format_value(
    value,
) -> str:
    """Format optional floating values for a compact scientific display."""
    if value is None:
        return "—"

    try:
        return f"{float(value):.6g}"

    except Exception:
        return str(value)