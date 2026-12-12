# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Overlay window: several pixel spectra on one set of axes."""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.constants import OVERLAY_MODE_LINE, OVERLAY_MODE_PIXELS
from ..core.overlay_selection import OverlaySelection
from ..visualization.overlay_style import (
    LEGEND_LOCATIONS,
    LINE_STYLES,
    MARKER_STYLES,
    NORMALIZATIONS,
    NORMALIZED_Y_LABEL,
    PLOT_TYPES,
    TICK_DIRECTIONS,
    X_LABEL_PRESETS,
    Y_LABEL_PRESETS,
    OverlayStyle,
    available_font_families,
    draw_overlay,
    parse_optional_float,
    prepared_curves,
)
from .pixel_picker_dialog import PixelPickerDialog
from .plot_tools import PlotToolbar, build_plot_panel
from .fill_style import FillControls
from .overlay_fits import draw_overlay_fits, prepared_fits

COLUMN_SHOW = 0
COLUMN_COLOR = 1
COLUMN_NAME = 2
COLUMN_ROW = 3
COLUMN_COLUMN = 4


DATA_ROI = "ROI"
DATA_ENTIRE = "Entire data"
DATA_RANGES = (DATA_ROI, DATA_ENTIRE)


class ColorButton(QPushButton):
    """A small swatch button that opens a color chooser."""

    color_changed = Signal(str)

    def __init__(self, color: str):
        super().__init__("")

        self._color = color
        self.setFixedWidth(52)
        self._refresh()
        self.clicked.connect(self._choose)

    @property
    def color(self) -> str:
        return self._color

    def set_color(self, color: str) -> None:
        self._color = color
        self._refresh()

    def _refresh(self) -> None:
        self.setStyleSheet(
            f"background-color: {self._color}; border: 1px solid #888;"
        )

    def _choose(self) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._color),
            self,
            "Choose color",
        )

        if chosen.isValid():
            self.set_color(chosen.name())
            self.color_changed.emit(self._color)


class OverlayWindow(QMainWindow):
    """Plot the spectra of an OverlaySelection together."""

    selection_changed = Signal()

    def __init__(
        self,
        selection: OverlaySelection,
        spectrum_provider,
        x_label: str = "X",
        y_label: str = "Intensity (a.u.)",
        picker_adapter=None,
        range_provider=None,
        parent=None,
        fit_provider=None,
    ):
        super().__init__(parent)

        self.fit_provider = fit_provider

        self.selection = selection
        self.spectrum_provider = spectrum_provider
        self.x_label = x_label
        self.y_label = y_label
        self.picker_adapter = picker_adapter
        self.range_provider = range_provider

        self._picker = None
        self._loading = False
        self._loading_mode = False
        self._loading_style = False
        self._style_ready = False
        self._last_signature = None
        self._title_color = "#000000"

        self.style = OverlayStyle(
            x_label=x_label,
            y_label=y_label,
            legend_visible=selection.legend_visible_by_default,
        )

        self.setWindowTitle("Overlay Plot")
        self.resize(1300, 760)

        self._create_ui()
        self._load_style(self.style)
        self.reload()

    @staticmethod
    def _double_spin(minimum, maximum, step, decimals):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        return spin

    def _create_ui(self):
        self.figure = Figure(figsize=(7, 5))
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)

        self.plot_toolbar = PlotToolbar(
            self.canvas,
            lambda: self.axes,
            self.refresh_plot,
            self._inspect_data,
        )

        plot_panel = build_plot_panel(
            self.canvas,
            self.plot_toolbar,
            self,
        )

        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Single pixels", OVERLAY_MODE_PIXELS)
        self.mode_combo.addItem("Line across map", OVERLAY_MODE_LINE)
        self.mode_combo.setToolTip(
            "Choose pixels one by one, or every pixel along a line."
        )
        self.mode_combo.currentIndexChanged.connect(
            self._on_mode_changed
        )

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Selection"))
        mode_row.addWidget(self.mode_combo, 1)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Show", "Color", "Name", "Row", "Column"]
        )
        self.table.setMinimumHeight(170)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.horizontalHeader().setSectionResizeMode(
            COLUMN_NAME,
            QHeaderView.ResizeMode.Stretch,
        )
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(
            self._on_cell_double_clicked
        )

        self.add_button = QPushButton("Add Pixels from Map...")
        self.add_button.clicked.connect(self._open_picker)

        self.remove_button = QPushButton("Remove Selected")
        self.remove_button.clicked.connect(self._remove_selected)

        self.clear_button = QPushButton("Clear All")
        self.clear_button.clicked.connect(self._clear_all)

        button_row = QHBoxLayout()
        button_row.addWidget(self.remove_button)
        button_row.addWidget(self.clear_button)

        self._build_style_controls()

        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)

        self.export_width_spin = self._double_spin(0.0, 40.0, 0.5, 1)
        self.export_height_spin = self._double_spin(0.0, 40.0, 0.5, 1)

        for spin in (self.export_width_spin, self.export_height_spin):
            spin.setSpecialValueText("as shown")

        size_row = QHBoxLayout()
        size_row.addWidget(self.export_width_spin)
        size_row.addWidget(QLabel("x"))
        size_row.addWidget(self.export_height_spin)

        self.export_image_button = QPushButton("Export Image")
        self.export_image_button.clicked.connect(self.export_image)

        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.clicked.connect(self.export_csv)

        export_form = QFormLayout()
        export_form.addRow("Image DPI", self.dpi_spin)
        export_form.addRow("Size (inches)", size_row)

        side_layout = QVBoxLayout()
        side_layout.addWidget(self.info_label)
        side_layout.addLayout(mode_row)
        side_layout.addWidget(self.table)
        side_layout.addWidget(self.add_button)
        side_layout.addLayout(button_row)

        for group in (
            self.lines_group,
            self.text_group,
            self.axes_group,
            self.legend_group,
            self.data_group,
            self.appearance_group,
        ):
            side_layout.addWidget(group)

        side_layout.addWidget(self.reset_style_button)
        side_layout.addLayout(export_form)
        side_layout.addWidget(self.export_image_button)
        side_layout.addWidget(self.export_csv_button)
        side_layout.addStretch(1)

        side_panel = QWidget()
        side_panel.setLayout(side_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll_area.setWidget(side_panel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll_area)
        splitter.addWidget(plot_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([420, 900])

        self.setCentralWidget(splitter)

    def _make_group(
        self,
        title: str,
        form: QFormLayout,
        expanded: bool = True,
    ) -> QGroupBox:
        """Return a group that expands and collapses with its checkbox."""
        group = QGroupBox(title)
        group.setCheckable(True)
        group.setChecked(expanded)
        group.setToolTip("Tick to expand, untick to collapse.")

        body = QWidget()
        body.setLayout(form)
        body.setVisible(expanded)

        outer = QVBoxLayout(group)
        outer.setContentsMargins(8, 4, 8, 8)
        outer.addWidget(body)

        group.toggled.connect(body.setVisible)

        return group

    def _build_style_controls(self):
        self.plot_type_combo = QComboBox()
        self.plot_type_combo.addItems(list(PLOT_TYPES))

        self.line_style_combo = QComboBox()
        self.line_style_combo.addItems(list(LINE_STYLES))

        self.width_spin = self._double_spin(0.2, 6.0, 0.1, 2)
        self.width_spin.setValue(1.2)

        self.marker_combo = QComboBox()
        self.marker_combo.addItems(list(MARKER_STYLES))

        self.marker_size_spin = self._double_spin(1.0, 20.0, 0.5, 1)
        self.marker_size_spin.setValue(4.0)

        self.alpha_spin = QSpinBox()
        self.alpha_spin.setRange(10, 100)
        self.alpha_spin.setSuffix(" %")
        self.alpha_spin.setValue(100)

        lines_form = QFormLayout()
        lines_form.addRow("Plot type", self.plot_type_combo)
        lines_form.addRow("Line style", self.line_style_combo)
        lines_form.addRow("Line width", self.width_spin)
        lines_form.addRow("Marker", self.marker_combo)
        lines_form.addRow("Marker size", self.marker_size_spin)
        lines_form.addRow("Opacity", self.alpha_spin)

        self.fill_check = QCheckBox("Fill under spectra")
        self.fill_check.setToolTip(
            "Shade each spectrum down to its own lowest point, "
            "in the spectrum's colour."
        )

        self.fill_opacity_spin = QSpinBox()
        self.fill_opacity_spin.setRange(5, 100)
        self.fill_opacity_spin.setSuffix(" %")
        self.fill_opacity_spin.setValue(25)

        lines_form.addRow(self.fill_check)
        lines_form.addRow("Fill opacity", self.fill_opacity_spin)

        self.fill_controls = FillControls()
        self.fill_controls.setVisible(self.fit_provider is not None)
        lines_form.addRow(self.fill_controls)

        self.lines_group = self._make_group("Lines", lines_form)

        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("No title")

        self.title_size_spin = QSpinBox()
        self.title_size_spin.setRange(6, 40)
        self.title_size_spin.setValue(14)

        self.title_bold_check = QCheckBox("Bold")

        self.title_color_button = QPushButton("Choose Color")
        self.title_color_button.clicked.connect(self._choose_title_color)
        self._show_title_color()

        x_presets = [self.x_label] + [
            text for text in X_LABEL_PRESETS if text != self.x_label
        ]

        y_presets = [self.y_label] + [
            text for text in Y_LABEL_PRESETS if text != self.y_label
        ]

        self.x_label_combo = QComboBox()
        self.x_label_combo.setEditable(True)
        self.x_label_combo.addItems(x_presets)
        self.x_label_combo.setCurrentText(self.x_label)

        self.y_label_combo = QComboBox()
        self.y_label_combo.setEditable(True)
        self.y_label_combo.addItems(y_presets)
        self.y_label_combo.setCurrentText(self.y_label)

        self.label_size_spin = QSpinBox()
        self.label_size_spin.setRange(6, 30)
        self.label_size_spin.setValue(12)

        self.label_bold_check = QCheckBox("Bold")

        self.tick_size_spin = QSpinBox()
        self.tick_size_spin.setRange(6, 30)
        self.tick_size_spin.setValue(10)

        self.tick_bold_check = QCheckBox("Bold")

        self.font_combo = QComboBox()
        self.font_combo.addItems(available_font_families())

        title_row = QHBoxLayout()
        title_row.addWidget(self.title_size_spin)
        title_row.addWidget(self.title_bold_check)

        label_row = QHBoxLayout()
        label_row.addWidget(self.label_size_spin)
        label_row.addWidget(self.label_bold_check)

        tick_row = QHBoxLayout()
        tick_row.addWidget(self.tick_size_spin)
        tick_row.addWidget(self.tick_bold_check)

        text_form = QFormLayout()
        text_form.addRow("Font", self.font_combo)
        text_form.addRow("Title", self.title_edit)
        text_form.addRow("Title size", title_row)
        text_form.addRow("Title color", self.title_color_button)
        text_form.addRow("X label", self.x_label_combo)
        text_form.addRow("Y label", self.y_label_combo)
        text_form.addRow("Label size", label_row)
        text_form.addRow("Number size", tick_row)

        self.text_group = self._make_group("Title and Labels", text_form)

        self.grid_check = QCheckBox("Show grid")
        self.invert_x_check = QCheckBox("Invert X axis")

        self.show_y_check = QCheckBox("Show Y axis numbers")
        self.show_y_check.setChecked(True)

        self.tick_direction_combo = QComboBox()
        self.tick_direction_combo.addItems(list(TICK_DIRECTIONS))

        self.x_min_edit = QLineEdit()
        self.x_max_edit = QLineEdit()
        self.y_min_edit = QLineEdit()
        self.y_max_edit = QLineEdit()

        for edit in (
            self.x_min_edit,
            self.x_max_edit,
            self.y_min_edit,
            self.y_max_edit,
        ):
            edit.setPlaceholderText("auto")
            edit.editingFinished.connect(self.refresh_plot)

        x_limit_row = QHBoxLayout()
        x_limit_row.addWidget(self.x_min_edit)
        x_limit_row.addWidget(self.x_max_edit)

        y_limit_row = QHBoxLayout()
        y_limit_row.addWidget(self.y_min_edit)
        y_limit_row.addWidget(self.y_max_edit)

        self.data_range_combo = QComboBox()
        self.data_range_combo.addItems(list(DATA_RANGES))
        self.data_range_combo.setToolTip(
            "ROI: only the spectral window that was used to build the "
            "heat map.\n"
            "Entire data: the whole spectrum, so widening the axis "
            "limits shows the data outside the ROI.\n"
            "Fit curves always stay inside the ROI. Normalization and "
            "offset follow the X min / max limits."
        )

        if self.range_provider is None:
            self.data_range_combo.setCurrentText(DATA_ENTIRE)
            self.data_range_combo.setEnabled(False)

        axes_form = QFormLayout()
        axes_form.addRow(self.grid_check)
        axes_form.addRow(self.invert_x_check)
        axes_form.addRow(self.show_y_check)
        axes_form.addRow("Tick direction", self.tick_direction_combo)
        axes_form.addRow("X min / max", x_limit_row)
        axes_form.addRow("Y min / max", y_limit_row)
        axes_form.addRow("Data shown", self.data_range_combo)

        self.axes_group = self._make_group(
            "Axes and Grid",
            axes_form,
            expanded=False,
        )

        self.legend_check = QCheckBox("Show legend")

        self.legend_location_combo = QComboBox()
        self.legend_location_combo.addItems(list(LEGEND_LOCATIONS))

        self.legend_size_spin = QSpinBox()
        self.legend_size_spin.setRange(6, 24)
        self.legend_size_spin.setValue(9)

        self.legend_frame_check = QCheckBox("Legend frame")
        self.legend_frame_check.setChecked(True)

        legend_form = QFormLayout()
        legend_form.addRow(self.legend_check)
        legend_form.addRow("Location", self.legend_location_combo)
        legend_form.addRow("Font size", self.legend_size_spin)
        legend_form.addRow(self.legend_frame_check)

        self.legend_group = self._make_group(
            "Legend",
            legend_form,
            expanded=False,
        )

        self.normalization_combo = QComboBox()
        self.normalization_combo.addItems(list(NORMALIZATIONS))
        self.normalization_combo.setToolTip(
            "Each spectrum is scaled on its own.\n"
            "Maximum = 1: highest point becomes 1.\n"
            "Min-Max: lowest point becomes 0 and highest 1, "
            "so all peaks get the same height."
        )

        self.offset_spin = self._double_spin(-100.0, 100.0, 0.1, 2)
        self.offset_spin.setToolTip(
            "Vertical shift between spectra, as a multiple of the "
            "tallest spectrum's height. 1.0 stacks them one height apart."
        )

        data_form = QFormLayout()
        data_form.addRow("Normalize", self.normalization_combo)
        data_form.addRow("Offset (x height)", self.offset_spin)

        self.data_group = self._make_group(
            "Data",
            data_form,
            expanded=False,
        )

        self.background_button = ColorButton("#FFFFFF")
        self.frame_button = ColorButton("#000000")

        self.frame_width_spin = self._double_spin(0.0, 5.0, 0.1, 1)
        self.frame_width_spin.setValue(1.0)
        self.frame_width_spin.setToolTip("0 hides the plot frame.")

        appearance_form = QFormLayout()
        appearance_form.addRow("Background", self.background_button)
        appearance_form.addRow("Frame color", self.frame_button)
        appearance_form.addRow("Frame width", self.frame_width_spin)

        self.appearance_group = self._make_group(
            "Appearance",
            appearance_form,
            expanded=False,
        )

        self.reset_style_button = QPushButton("Reset Style")
        self.reset_style_button.clicked.connect(self._reset_style)

        self.normalization_combo.currentTextChanged.connect(
            self._on_normalization_changed
        )

        for combo in (
            self.plot_type_combo,
            self.line_style_combo,
            self.marker_combo,
            self.legend_location_combo,
            self.x_label_combo,
            self.y_label_combo,
            self.normalization_combo,
            self.font_combo,
            self.tick_direction_combo,
            self.data_range_combo,
        ):
            combo.currentTextChanged.connect(self.refresh_plot)

        for spin in (
            self.width_spin,
            self.marker_size_spin,
            self.alpha_spin,
            self.title_size_spin,
            self.label_size_spin,
            self.tick_size_spin,
            self.legend_size_spin,
            self.offset_spin,
            self.frame_width_spin,
        ):
            spin.valueChanged.connect(self.refresh_plot)

        for check in (
            self.title_bold_check,
            self.label_bold_check,
            self.tick_bold_check,
            self.grid_check,
            self.invert_x_check,
            self.show_y_check,
            self.legend_check,
            self.legend_frame_check,
        ):
            check.toggled.connect(self.refresh_plot)

        self.title_edit.textChanged.connect(self.refresh_plot)
        self.fill_check.toggled.connect(self.refresh_plot)
        self.fill_controls.changed.connect(self.refresh_plot)
        self.fill_opacity_spin.valueChanged.connect(self.refresh_plot)
        self.background_button.color_changed.connect(self.refresh_plot)
        self.frame_button.color_changed.connect(self.refresh_plot)

    def _show_title_color(self):
        self.title_color_button.setStyleSheet(
            f"background-color: {self._title_color};"
            "color: white;"
        )

    def _choose_title_color(self):
        color = QColorDialog.getColor(
            QColor(self._title_color),
            self,
            "Choose title color",
        )

        if not color.isValid():
            return

        self._title_color = color.name()

        self._show_title_color()
        self.refresh_plot()

    def _on_normalization_changed(self, text: str):
        """Switch the default Y label to and from 'Normalized'."""
        if self._loading_style:
            return

        current = self.y_label_combo.currentText()

        if text != NORMALIZATIONS[0] and current == self.y_label:
            self.y_label_combo.setCurrentText(NORMALIZED_Y_LABEL)

        elif text == NORMALIZATIONS[0] and current == NORMALIZED_Y_LABEL:
            self.y_label_combo.setCurrentText(self.y_label)

    def _current_style(self) -> OverlayStyle:
        """Read every style control into an OverlayStyle."""
        return replace(
            self.style,
            plot_type=self.plot_type_combo.currentText(),
            line_style=self.line_style_combo.currentText(),
            line_width=self.width_spin.value(),
            alpha=self.alpha_spin.value() / 100.0,
            marker=self.marker_combo.currentText(),
            marker_size=self.marker_size_spin.value(),
            title=self.title_edit.text().strip(),
            title_size=self.title_size_spin.value(),
            title_bold=self.title_bold_check.isChecked(),
            title_color=self._title_color,
            x_label=self.x_label_combo.currentText(),
            y_label=self.y_label_combo.currentText(),
            label_size=self.label_size_spin.value(),
            label_bold=self.label_bold_check.isChecked(),
            tick_size=self.tick_size_spin.value(),
            tick_bold=self.tick_bold_check.isChecked(),
            tick_direction=self.tick_direction_combo.currentText(),
            show_y_ticks=self.show_y_check.isChecked(),
            font_family=self.font_combo.currentText(),
            grid_visible=self.grid_check.isChecked(),
            invert_x=self.invert_x_check.isChecked(),
            x_min=parse_optional_float(self.x_min_edit.text()),
            x_max=parse_optional_float(self.x_max_edit.text()),
            y_min=parse_optional_float(self.y_min_edit.text()),
            y_max=parse_optional_float(self.y_max_edit.text()),
            legend_visible=self.legend_check.isChecked(),
            legend_location=self.legend_location_combo.currentText(),
            legend_size=self.legend_size_spin.value(),
            legend_frame=self.legend_frame_check.isChecked(),
            normalization=self.normalization_combo.currentText(),
            offset=self.offset_spin.value(),
            fill_under=self.fill_check.isChecked(),
            fill_opacity=self.fill_opacity_spin.value() / 100.0,
            frame_color=self.frame_button.color,
            frame_width=self.frame_width_spin.value(),
            background_color=self.background_button.color,
        )

    def _load_style(self, style: OverlayStyle) -> None:
        """Show a style in the controls without redrawing."""
        self._loading_style = True

        self.plot_type_combo.setCurrentText(style.plot_type)
        self.line_style_combo.setCurrentText(style.line_style)
        self.width_spin.setValue(style.line_width)
        self.alpha_spin.setValue(int(round(style.alpha * 100)))
        self.marker_combo.setCurrentText(style.marker)
        self.marker_size_spin.setValue(style.marker_size)

        self.title_edit.setText(style.title)
        self.title_size_spin.setValue(int(style.title_size))
        self.title_bold_check.setChecked(style.title_bold)
        self._title_color = style.title_color
        self._show_title_color()

        self.font_combo.setCurrentText(style.font_family)
        self.x_label_combo.setCurrentText(style.x_label)
        self.y_label_combo.setCurrentText(style.y_label)
        self.label_size_spin.setValue(int(style.label_size))
        self.label_bold_check.setChecked(style.label_bold)
        self.tick_size_spin.setValue(int(style.tick_size))
        self.tick_bold_check.setChecked(style.tick_bold)

        self.grid_check.setChecked(style.grid_visible)
        self.invert_x_check.setChecked(style.invert_x)
        self.show_y_check.setChecked(style.show_y_ticks)
        self.tick_direction_combo.setCurrentText(style.tick_direction)

        for edit, value in (
            (self.x_min_edit, style.x_min),
            (self.x_max_edit, style.x_max),
            (self.y_min_edit, style.y_min),
            (self.y_max_edit, style.y_max),
        ):
            edit.setText("" if value is None else f"{value:g}")

        self.legend_check.setChecked(style.legend_visible)
        self.legend_location_combo.setCurrentText(style.legend_location)
        self.legend_size_spin.setValue(int(style.legend_size))
        self.legend_frame_check.setChecked(style.legend_frame)

        self.normalization_combo.setCurrentText(style.normalization)
        self.offset_spin.setValue(style.offset)
        self.fill_check.setChecked(style.fill_under)
        self.fill_opacity_spin.setValue(
            int(round(style.fill_opacity * 100))
        )

        self.frame_button.set_color(style.frame_color)
        self.frame_width_spin.setValue(style.frame_width)
        self.background_button.set_color(style.background_color)

        self._loading_style = False
        self._style_ready = True

    def _reset_style(self):
        """Restore every style control to its default."""
        defaults = OverlayStyle(
            x_label=self.x_label,
            y_label=self.y_label,
            legend_visible=self.selection.legend_visible_by_default,
        )

        self._load_style(defaults)

        self.plot_toolbar.clear_view()
        self.refresh_plot()

    def _sync_mode_combo(self):
        self._loading_mode = True

        index = self.mode_combo.findData(self.selection.mode)

        if index >= 0:
            self.mode_combo.setCurrentIndex(index)

        self._loading_mode = False

    def _on_mode_changed(self, _index: int):
        if self._loading_mode:
            return

        mode = self.mode_combo.currentData()

        if mode == self.selection.mode:
            return

        if self.selection.count:
            answer = QMessageBox.question(
                self,
                "Change selection mode",
                "Changing the mode clears the current spectra list. "
                "Continue?",
            )

            if answer != QMessageBox.StandardButton.Yes:
                self._sync_mode_combo()
                return

        self.selection.set_mode(mode)

        self.reload()
        self.selection_changed.emit()

    def reload(self):
        """Refresh the list and the plot after the selection changed."""
        self._populate_table()
        self._sync_mode_combo()

        text = f"{self.selection.count} spectra selected."

        if self.selection.needs_large_selection_warning:
            text += " Large selection: plotting may be slow."

        self.info_label.setText(text)

        line_mode = self.selection.mode == OVERLAY_MODE_LINE

        can_draw_lines = hasattr(self.picker_adapter, "pixels_on_line")

        self.mode_combo.setEnabled(
            self.picker_adapter is not None and can_draw_lines
        )

        self.add_button.setText(
            "Draw Line on Map..."
            if line_mode
            else "Add Pixels from Map..."
        )

        self.add_button.setEnabled(
            self.picker_adapter is not None
            and (can_draw_lines or not line_mode)
        )

        self.refresh_plot()

    def _populate_table(self):
        self._loading = True

        self.table.setRowCount(0)
        self.table.setRowCount(len(self.selection.entries))

        read_only = (
            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        )

        for index, entry in enumerate(self.selection.entries):
            show_item = QTableWidgetItem()
            show_item.setFlags(
                read_only | Qt.ItemFlag.ItemIsUserCheckable
            )
            show_item.setCheckState(
                Qt.CheckState.Checked
                if entry.visible
                else Qt.CheckState.Unchecked
            )
            self.table.setItem(index, COLUMN_SHOW, show_item)

            color_item = QTableWidgetItem("")
            color_item.setFlags(read_only)
            color_item.setBackground(QColor(entry.color))
            self.table.setItem(index, COLUMN_COLOR, color_item)

            name_item = QTableWidgetItem(entry.label)
            name_item.setFlags(read_only | Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(index, COLUMN_NAME, name_item)

            for column, value in (
                (COLUMN_ROW, entry.row),
                (COLUMN_COLUMN, entry.column),
            ):
                item = QTableWidgetItem(str(value))
                item.setFlags(read_only)
                self.table.setItem(index, column, item)

        self.table.resizeColumnToContents(COLUMN_SHOW)
        self.table.resizeColumnToContents(COLUMN_COLOR)

        self._loading = False

    def _on_item_changed(self, item):
        if self._loading:
            return

        index = item.row()

        if not 0 <= index < self.selection.count:
            return

        if item.column() == COLUMN_SHOW:
            self.selection.entries[index].visible = (
                item.checkState() == Qt.CheckState.Checked
            )

        elif item.column() == COLUMN_NAME:
            self.selection.set_label(index, item.text())

            self._loading = True
            item.setText(self.selection.entries[index].label)
            self._loading = False

        else:
            return

        self.refresh_plot()

    def _on_cell_double_clicked(self, row: int, column: int):
        if column != COLUMN_COLOR:
            return

        if not 0 <= row < self.selection.count:
            return

        color = QColorDialog.getColor(
            QColor(self.selection.entries[row].color),
            self,
            "Choose spectrum color",
        )

        if not color.isValid():
            return

        self.selection.set_color(row, color.name())

        self._populate_table()
        self.refresh_plot()

    def _remove_selected(self):
        rows = {
            index.row()
            for index in self.table.selectionModel().selectedRows()
        }

        if not rows:
            return

        self.selection.remove_indices(rows)

        self.reload()
        self.selection_changed.emit()

    def _clear_all(self):
        self.selection.clear()

        self.reload()
        self.selection_changed.emit()

    def _open_picker(self):
        if self.picker_adapter is None:
            return

        if self._picker is not None:
            self._picker.raise_()
            self._picker.activateWindow()
            return

        self._picker = PixelPickerDialog(
            self.picker_adapter,
            self.selection,
            self._add_pixel,
            self,
            line_mode=self.selection.mode == OVERLAY_MODE_LINE,
            on_line=self._set_line_pixels,
        )

        self._picker.finished.connect(self._picker_closed)
        self._picker.show()

    def _picker_closed(self, *_):
        self._picker = None

    def _add_pixel(self, row: int, column: int) -> bool:
        """Add a picked pixel. Returns False when already listed."""
        if self.selection.mode != OVERLAY_MODE_PIXELS:
            return False

        if self.selection.index_of(row, column) is not None:
            return False

        x_position, y_position = self.picker_adapter.physical_position(
            row,
            column,
        )

        self.selection.toggle_pixel(
            row,
            column,
            x_position,
            y_position,
        )

        self.reload()
        self.selection_changed.emit()

        return True

    def _set_line_pixels(self, pixels) -> int:
        """Replace the list with the pixels along a drawn line."""
        self.selection.set_pixels(pixels)

        self.legend_check.setChecked(
            self.selection.legend_visible_by_default
        )

        self.reload()
        self.selection_changed.emit()

        return self.selection.count

    def closeEvent(self, event):
        if self._picker is not None:
            self._picker.close()

        super().closeEvent(event)

    def _roi_only(self) -> bool:
        """Return whether spectra are cut to their fit range."""
        return (
            self.range_provider is not None
            and self.data_range_combo.currentText() == DATA_ROI
        )

    def _plotted_spectrum(self, row: int, column: int):
        """Return one pixel's spectrum, cut to its fit range if wanted."""
        x_values, y_values = self.spectrum_provider(row, column)

        if not self._roi_only():
            return x_values, y_values

        bounds = self.range_provider(row, column)

        if bounds is None:
            return x_values, y_values

        x_array = np.asarray(x_values, dtype=float)
        y_array = np.asarray(y_values, dtype=float)

        inside = (x_array >= bounds[0]) & (x_array <= bounds[1])

        if int(inside.sum()) < 2:
            return x_values, y_values

        return x_array[inside], y_array[inside]

    def _plotted_fit(self, row: int, column: int):
        """Return one pixel's fit curves, always cut to its fit range."""
        if self.fit_provider is None:
            return None

        fit = self.fit_provider(row, column)

        if fit is None:
            return None

        if self.range_provider is None:
            return fit

        bounds = self.range_provider(row, column)

        if bounds is None:
            return fit

        x_array = np.asarray(fit["x"], dtype=float)
        inside = (x_array >= bounds[0]) & (x_array <= bounds[1])

        if int(inside.sum()) < 2:
            return fit

        def cut(values):
            if values is None:
                return None

            return np.asarray(values, dtype=float)[inside]

        return {
            "x": x_array[inside],
            "total": cut(fit.get("total")),
            "baseline": cut(fit.get("baseline")),
            "components": [
                cut(curve) for curve in (fit.get("components") or [])
            ],
        }

    def _inspect_data(self):
        """Give the Inspect tool the first visible spectrum."""
        visible = self.selection.visible_entries()

        if not visible:
            return None

        return self._plotted_spectrum(
            visible[0].row,
            visible[0].column,
        )

    def _data_signature(self):
        """Describe everything that changes the data range."""
        style = self.style

        return (
            style.normalization,
            round(style.offset, 6),
            style.x_min,
            style.x_max,
            style.y_min,
            style.y_max,
            style.invert_x,
            self.data_range_combo.currentText(),
            tuple(
                (entry.row, entry.column)
                for entry in self.selection.visible_entries()
            ),
        )

    def refresh_plot(self, *_):
        """Redraw every visible spectrum with the current style."""
        if self._loading_style or not self._style_ready:
            return

        self.style = self._current_style()

        signature = self._data_signature()

        if signature != self._last_signature:
            self.plot_toolbar.clear_view()
            self._last_signature = signature

        curves = prepared_curves(
            self.selection.visible_entries(),
            self._plotted_spectrum,
            self.style,
        )

        draw_overlay(self.axes, curves, self.style)

        if self.fit_provider is not None:
            draw_overlay_fits(
                self.axes,
                prepared_fits(
                    self.selection.visible_entries(),
                    self._plotted_spectrum,
                    self._plotted_fit,
                    self.style,
                ),
                self.style,
                self.fill_controls.settings(),
            )

        self.plot_toolbar.reapply_view()
        self.canvas.draw_idle()

    def export_image(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Overlay Image",
            "overlay.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;"
            "TIFF (*.tif *.tiff);;JPEG (*.jpg *.jpeg)",
        )

        if not file_path:
            return

        path = Path(file_path)

        if not path.suffix:
            path = path.with_suffix(".png")

        width = self.export_width_spin.value()
        height = self.export_height_spin.value()

        old_size = self.figure.get_size_inches().copy()

        if width > 0 and height > 0:
            self.figure.set_size_inches(width, height, forward=False)

        try:
            self.figure.savefig(
                path,
                dpi=self.dpi_spin.value(),
                bbox_inches="tight",
                facecolor=self.figure.get_facecolor(),
            )

        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

        finally:
            self.figure.set_size_inches(
                old_size[0],
                old_size[1],
                forward=False,
            )

            self.canvas.draw_idle()

    def export_csv(self):
        entries = self.selection.visible_entries()

        if not entries:
            QMessageBox.information(
                self,
                "Nothing to export",
                "There are no visible spectra.",
            )
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Overlay CSV",
            "overlay.csv",
            "CSV Files (*.csv)",
        )

        if not file_path:
            return

        path = Path(file_path)

        if path.suffix.lower() != ".csv":
            path = path.with_suffix(".csv")

        curves = prepared_curves(
            entries,
            self._plotted_spectrum,
            self.style,
        )

        columns = []

        for entry, x_values, y_values in curves:
            columns.append((f"{entry.label} X", x_values))
            columns.append((f"{entry.label} Y", y_values))

        length = max(values.size for _, values in columns)

        try:
            with path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as handle:
                handle.write("# Application: SpectraMap\n")
                handle.write(
                    "# Exported: "
                    f"{datetime.now():%Y-%m-%d %H:%M:%S}\n"
                )
                handle.write(f"# Overlay mode: {self.selection.mode}\n")
                handle.write(f"# Spectra: {len(entries)}\n")
                handle.write(f"# X label: {self.style.x_label}\n")
                handle.write(f"# Y label: {self.style.y_label}\n")
                handle.write(
                    f"# Data shown: {self.data_range_combo.currentText()}\n"
                )
                handle.write(
                    f"# Normalization: {self.style.normalization}\n"
                )
                handle.write(
                    f"# Offset (x height): {self.style.offset:g}\n"
                )

                for number, entry in enumerate(entries, start=1):
                    handle.write(
                        f"# Spectrum {number}: {entry.label} "
                        f"(row {entry.row}, column {entry.column}, "
                        f"x {entry.x_position:g}, "
                        f"y {entry.y_position:g})\n"
                    )

                writer = csv.writer(handle)

                writer.writerow([name for name, _ in columns])

                for index in range(length):
                    writer.writerow(
                        [
                            ""
                            if index >= values.size
                            else values[index]
                            for _, values in columns
                        ]
                    )

        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))


class _DemoAdapter:
    """A fake 8 x 8 map for testing the picker."""

    def __init__(self):
        self.image = np.random.default_rng(1).random((8, 8))

    def draw_map(self, axes):
        axes.imshow(
            self.image,
            origin="upper",
            extent=(0, 8, 8, 0),
        )

    def pixel_at(self, x_value, y_value):
        column = int(x_value)
        row = int(y_value)

        if 0 <= row < 8 and 0 <= column < 8:
            return row, column

        return None

    def position_of(self, row, column):
        return column + 0.5, row + 0.5

    def physical_position(self, row, column):
        return float(column), float(row)

    def pixels_on_line(self, x0, y0, x1, y1):
        from ..core.overlay_selection import pixels_along_line

        cells = pixels_along_line(
            (y0 - 0.5, x0 - 0.5),
            (y1 - 0.5, x1 - 0.5),
            8,
            8,
        )

        return [
            (row, column, float(column), float(row))
            for row, column in cells
        ]


if __name__ == "__main__":  # pragma: no cover
    import sys

    from PySide6.QtWidgets import QApplication

    application = QApplication(sys.argv)

    demo_axis = np.linspace(100, 1000, 600)

    demo_selection = OverlaySelection()

    for number in range(3):
        demo_selection.toggle_pixel(number, number, 0.0, 0.0)

    def demo_provider(row, column):
        center = 300 + 60 * row + 20 * column
        height = 1000.0 * (1 + row)
        return (
            demo_axis,
            height * np.exp(-((demo_axis - center) ** 2) / (2 * 20.0**2))
            + 50.0 * (1 + column),
        )

    def demo_range(row, column):
        center = 300 + 60 * row + 20 * column
        return center - 120.0, center + 120.0

    window = OverlayWindow(
        demo_selection,
        demo_provider,
        x_label="Raman Shift (cm\u207b\u00b9)",
        picker_adapter=_DemoAdapter(),
        range_provider=demo_range,
    )

    window.show()
    sys.exit(application.exec())