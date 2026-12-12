# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from PySide6.QtCore import QSize, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


from ..core.constants import (
    DPI_OPTIONS,
    MAPPED_PROPERTIES,
)
from ..visualization.colormap_manager import (
    get_builtin_colormap,
    search_colormaps,
)
from ..visualization.plot_settings import (
    PlotSettings,
    default_plot_settings,
)
from .dialogs import (
    show_cell_value_warning,
)


_ICON_CACHE: dict = {}


def create_colormap_preview_icon(
    colormap_name: str,
    width: int = 100,
    height: int = 18,
) -> QIcon:
    """Create a horizontal preview strip for a Matplotlib colormap."""
    key = (colormap_name, width, height)

    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    colormap = get_builtin_colormap(
        colormap_name
    )

    colors = (
        np.asarray(
            colormap(np.linspace(0.0, 1.0, width))
        )
        * 255.0
    ).round().astype(np.uint8)

    strip = np.ascontiguousarray(
        np.repeat(
            colors[np.newaxis, :, :],
            height,
            axis=0,
        )
    )

    image = QImage(
        strip.data,
        width,
        height,
        width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()

    icon = QIcon(QPixmap.fromImage(image))
    _ICON_CACHE[key] = icon

    return icon


class HeatmapControls(QWidget):
    """Controls for selecting and customizing the Window 2 heat map."""

    property_changed = Signal(str)
    selected_peak_changed = Signal(int)
    plot_settings_changed = Signal(object)
    reset_view_requested = Signal()
    rotate_requested = Signal()
    flip_horizontal_requested = Signal()
    flip_vertical_requested = Signal()
    reset_orientation_requested = Signal()
    save_image_requested = Signal()
    export_csv_requested = Signal()


    def __init__(
        self,
        initial_settings: PlotSettings | None = None,
        parent=None,
    ):
        super().__init__(
            parent
        )

        self.settings = (
            initial_settings
            or default_plot_settings()
        )

        self._building = True

        self._create_ui()

        self._building = False


    def _create_ui(self):
        layout = QVBoxLayout(
            self
        )

        for section in (
            self.create_property_controls(),
            self.create_spatial_controls(),
            self.create_color_controls(),
            self.create_no_peak_controls(),
            self.create_colorbar_controls(),
            self.create_annotation_controls(),
            self.create_text_controls(),
            self.create_frame_controls(),
            self.create_scalebar_controls(),
            self.create_export_controls(),
        ):
            layout.addWidget(
                section
            )

        layout.addStretch()


    def create_property_controls(self):
        group = QGroupBox(
            "Map property"
        )

        form = QFormLayout(
            group
        )

        self.property_combo = QComboBox()

        self.property_combo.addItems(
            MAPPED_PROPERTIES
        )

        self.property_combo.setCurrentText(
            self.settings.quantity
        )

        self.property_combo.currentTextChanged.connect(
            self._property_changed
        )

        form.addRow(
            "Quantity:",
            self.property_combo,
        )

        self.selected_peak_combo = QComboBox()

        self.selected_peak_combo.addItem(
            "Peak 1",
            0,
        )

        selected_peak_index = (
            self.settings.selected_peak_index
        )

        if selected_peak_index < 0:
            selected_peak_index = 0

        if (
            selected_peak_index
            >= self.selected_peak_combo.count()
        ):
            selected_peak_index = (
                self.selected_peak_combo.count()
                - 1
            )

        self.selected_peak_combo.setCurrentIndex(
            selected_peak_index
        )

        self.selected_peak_combo.currentIndexChanged.connect(
            self._selected_peak_changed
        )

        form.addRow(
            "Selected peak:",
            self.selected_peak_combo,
        )

        return group


    def set_available_peaks(
        self,
        peak_count: int,
        labels: list[str] | None = None,
    ):
        """Update the available peak choices after fitting."""
        if peak_count < 1:
            peak_count = 1

        current_index = (
            self.selected_peak_combo.currentIndex()
        )

        self.selected_peak_combo.blockSignals(True)
        self.selected_peak_combo.clear()

        for peak_index in range(peak_count):
            label = (
                labels[peak_index]
                if labels is not None
                and peak_index < len(labels)
                else f"Peak {peak_index + 1}"
            )

            self.selected_peak_combo.addItem(
                label,
                peak_index,
            )

        if current_index >= peak_count:
            current_index = peak_count - 1

        self.selected_peak_combo.setCurrentIndex(
            current_index
        )

        self.settings.selected_peak_index = (
            current_index
        )

        self.selected_peak_combo.blockSignals(
            False
        )

        self.selected_peak_changed.emit(
            current_index
        )

        self._emit_settings()


    def _property_display_title(
        self,
        property_name: str,
    ) -> str:
        """Return a readable automatic title for a map property."""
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
            property_name.replace(
                "_",
                " ",
            ).title(),
        )


    def _property_changed(
        self,
        value,
    ):
        """Update map property and its automatic preview title."""
        title = self._property_display_title(
            value
        )


        self.settings.quantity = value


        self.settings.text.title_text = title


        if hasattr(
            self,
            "title_edit",
        ):
            self.title_edit.blockSignals(
                True
            )


            self.title_edit.setText(
                title
            )


            self.title_edit.blockSignals(
                False
            )


        self.property_changed.emit(
            value
        )


        self._emit_settings()


    def _selected_peak_changed(
        self,
        index: int,
    ):
        """Update the selected fitted peak and request a map redraw."""
        self.settings.selected_peak_index = (
            index
        )

        self.selected_peak_changed.emit(
            index
        )

        self._emit_settings()


    def create_spatial_controls(self):
        group = QGroupBox(
            "Spatial presentation"
        )

        form = QFormLayout(
            group
        )

        self.spatial_combo = QComboBox()

        self.spatial_combo.addItem(
            "Micron-axis heatmap",
            "micron_axes",
        )

        self.spatial_combo.addItem(
            "Scale-bar heatmap",
            "scale_bar",
        )

        index = self.spatial_combo.findData(
            self.settings.spatial_mode
        )

        self.spatial_combo.setCurrentIndex(
            max(index, 0)
        )

        self.spatial_combo.currentIndexChanged.connect(
            self._spatial_changed
        )

        form.addRow(
            "Mode:",
            self.spatial_combo,
        )

        self.reset_view_button = QPushButton(
            "Reset map view"
        )

        self.reset_view_button.clicked.connect(
            self.reset_view_requested.emit
        )

        form.addRow(
            self.reset_view_button
        )

        self.rotate_button = QPushButton("Rotate 90° ↻")
        self.reset_orientation_button = QPushButton(
            "Reset orientation"
        )
        self.flip_horizontal_button = QPushButton("Flip ↔")
        self.flip_vertical_button = QPushButton("Flip ↕")

        self.rotate_button.setToolTip(
            "Turn the whole map 90° clockwise; click again to keep turning."
        )
        self.flip_horizontal_button.setToolTip(
            "Mirror the whole map left to right."
        )
        self.flip_vertical_button.setToolTip(
            "Mirror the whole map top to bottom."
        )
        self.reset_orientation_button.setToolTip(
            "Return the map to its original orientation."
        )

        self.rotate_button.clicked.connect(
            self.rotate_requested.emit
        )
        self.flip_horizontal_button.clicked.connect(
            self.flip_horizontal_requested.emit
        )
        self.flip_vertical_button.clicked.connect(
            self.flip_vertical_requested.emit
        )
        self.reset_orientation_button.clicked.connect(
            self.reset_orientation_requested.emit
        )

        orientation_row_one = QHBoxLayout()
        orientation_row_one.addWidget(self.rotate_button)
        orientation_row_one.addWidget(self.reset_orientation_button)

        orientation_row_two = QHBoxLayout()
        orientation_row_two.addWidget(self.flip_horizontal_button)
        orientation_row_two.addWidget(self.flip_vertical_button)

        form.addRow(orientation_row_one)
        form.addRow(orientation_row_two)

        return group


    def _spatial_changed(
        self,
        index,
    ):
        self.settings.spatial_mode = (
            self.spatial_combo.itemData(
                index
            )
        )

        self._emit_settings()


    def create_color_controls(self):
        group = QGroupBox(
            "Colors"
        )

        layout = QVBoxLayout(
            group
        )

        source_form = QFormLayout()

        self.palette_source_combo = QComboBox()

        self.palette_source_combo.addItem(
            "Built-in Matplotlib palette",
            "builtin",
        )

        self.palette_source_combo.addItem(
            "Custom palette",
            "custom",
        )

        source_index = (
            self.palette_source_combo.findData(
                self.settings.color.palette_source
            )
        )

        if source_index >= 0:
            self.palette_source_combo.setCurrentIndex(
                source_index
            )

        source_form.addRow(
            "Palette source:",
            self.palette_source_combo,
        )

        layout.addLayout(
            source_form
        )


        self.builtin_palette_widget = QWidget()

        builtin_form = QFormLayout(
            self.builtin_palette_widget
        )

        self.palette_combo = QComboBox()

        self.palette_combo.setIconSize(
            QSize(
                100,
                18,
            )
        )

        for name in search_colormaps(
            ""
        ):
            self.palette_combo.addItem(
                create_colormap_preview_icon(
                    name
                ),
                name,
                name,
            )

        index = self.palette_combo.findData(
            self.settings.color.palette_name
        )

        if index >= 0:
            self.palette_combo.setCurrentIndex(
                index
            )

        builtin_form.addRow(
            "Palette:",
            self.palette_combo,
        )

        layout.addWidget(
            self.builtin_palette_widget
        )


        self.custom_palette_widget = QWidget()

        custom_form = QFormLayout(
            self.custom_palette_widget
        )

        self.custom_color_count = QComboBox()

        self.custom_color_count.addItem(
            "2 colors",
            2,
        )

        self.custom_color_count.addItem(
            "3 colors",
            3,
        )

        count_index = (
            self.custom_color_count.findData(
                3
                if len(
                    self.settings.color.custom_colors
                )
                >= 3
                else 2
            )
        )

        self.custom_color_count.setCurrentIndex(
            max(count_index, 0)
        )

        custom_form.addRow(
            "Number of colors:",
            self.custom_color_count,
        )

        self.custom_color_buttons = []

        for index in range(3):
            button = QPushButton()

            button.setMinimumWidth(
                130
            )

            color = (
                self.settings.color.custom_colors[
                    index
                ]
                if index
                < len(
                    self.settings.color.custom_colors
                )
                else "#FFFFFF"
            )

            self._set_color_button(
                button,
                color,
            )

            button.clicked.connect(
                lambda checked=False, i=index: self.choose_custom_color(
                    i
                )
            )

            self.custom_color_buttons.append(
                button
            )

            custom_form.addRow(
                f"Color {index + 1}:",
                button,
            )

        self.middle_color_position = QDoubleSpinBox()

        self.middle_color_position.setRange(
            0.01,
            0.99,
        )

        self.middle_color_position.setDecimals(
            2
        )

        self.middle_color_position.setSingleStep(
            0.01
        )

        self.middle_color_position.setValue(
            self.settings.color.middle_color_position
        )

        custom_form.addRow(
            "Middle color position:",
            self.middle_color_position,
        )

        layout.addWidget(
            self.custom_palette_widget
        )


        self.reverse_check = QCheckBox(
            "Reverse color mapping"
        )

        self.reverse_check.setChecked(
            self.settings.color.reverse
        )

        layout.addWidget(
            self.reverse_check
        )

        self.palette_source_combo.currentIndexChanged.connect(
            self._palette_source_changed
        )

        self.palette_combo.currentIndexChanged.connect(
            self._color_changed
        )

        self.custom_color_count.currentIndexChanged.connect(
            self._custom_palette_changed
        )

        self.middle_color_position.valueChanged.connect(
            self._custom_palette_changed
        )

        self.reverse_check.stateChanged.connect(
            self._color_changed
        )

        self._update_palette_source_visibility()

        return group


    def _set_color_button(
        self,
        button,
        color,
    ):
        button.setProperty(
            "color_value",
            color,
        )

        button.setText(
            color
        )

        button.setStyleSheet(
            f"QPushButton {{ background-color: {color}; border: 1px solid rgba(255, 255, 255, 177); min-height: 24px; }}"
        )


    def choose_custom_color(
        self,
        index,
    ):
        if index >= len(
            self.custom_color_buttons
        ):
            return

        button = self.custom_color_buttons[
            index
        ]

        current = (
            button.property(
                "color_value"
            )
            or "#FFFFFF"
        )

        selected = QColorDialog.getColor(
            QColor(current),
            self,
            f"Choose custom color {index + 1}",
        )

        if not selected.isValid():
            return

        color = selected.name()

        self._set_color_button(
            button,
            color,
        )

        while len(
            self.settings.color.custom_colors
        ) <= index:
            self.settings.color.custom_colors.append(
                "#FFFFFF"
            )

        self.settings.color.custom_colors[
            index
        ] = color

        self._set_palette_source(
            "custom"
        )

        self._custom_palette_changed()


    def _set_palette_source(
        self,
        source,
    ):
        self.settings.color.palette_source = (
            source
        )

        index = (
            self.palette_source_combo.findData(
                source
            )
        )

        if (
            index >= 0
            and self.palette_source_combo.currentIndex()
            != index
        ):
            self.palette_source_combo.blockSignals(
                True
            )


            self.palette_source_combo.setCurrentIndex(
                index
            )


            self.palette_source_combo.blockSignals(
                False
            )

        self._update_palette_source_visibility()


    def _palette_source_changed(
        self,
        index,
    ):
        self._set_palette_source(
            self.palette_source_combo.itemData(
                index
            )
        )

        self._emit_settings()


    def _update_palette_source_visibility(
        self,
    ):
        builtin = (
            self.settings.color.palette_source
            == "builtin"
        )

        self.builtin_palette_widget.setVisible(
            builtin
        )

        self.custom_palette_widget.setVisible(
            not builtin
        )


    def _custom_palette_changed(
        self,
        *_,
    ):
        count = int(
            self.custom_color_count.currentData()
        )

        self.settings.color.custom_colors = [
            self.custom_color_buttons[
                i
            ].property(
                "color_value"
            )
            or "#FFFFFF"
            for i in range(count)
        ]

        self.settings.color.middle_color_position = (
            self.middle_color_position.value()
        )

        self._set_palette_source(
            "custom"
        )

        self._emit_settings()


    def _color_changed(
        self,
        *_,
    ):
        self.settings.color.palette_name = (
            self.palette_combo.currentData()
        )

        self.settings.color.reverse = (
            self.reverse_check.isChecked()
        )

        self._emit_settings()


    def create_no_peak_controls(self):
        group = QGroupBox(
            "No-peak data"
        )

        form = QFormLayout(
            group
        )

        self.no_peak_button = QPushButton(
            self.settings.color.no_peak_color
        )

        self._set_color_button(
            self.no_peak_button,
            self.settings.color.no_peak_color,
        )

        self.no_peak_button.clicked.connect(
            self._choose_no_peak_color
        )

        form.addRow(
            "No-peak color:",
            self.no_peak_button,
        )

        return group


    def _choose_no_peak_color(self):
        selected = QColorDialog.getColor(
            QColor(
                self.settings.color.no_peak_color
            ),
            self,
            "Choose no-peak color",
        )

        if selected.isValid():
            color = selected.name()

            self.settings.color.no_peak_color = (
                color
            )

            self._set_color_button(
                self.no_peak_button,
                color,
            )

            self._emit_settings()


    def create_colorbar_controls(self):
        """Create position-only color-bar controls and typography controls."""
        group = QGroupBox(
            "Color bar"
        )

        form = QFormLayout(
            group
        )

        self.colorbar_check = QCheckBox(
            "Show color bar"
        )

        self.colorbar_check.setChecked(
            self.settings.colorbar.visible
        )

        self.colorbar_position = QComboBox()

        self.colorbar_position.addItems(
            [
                "left",
                "right",
                "top",
                "bottom",
            ]
        )

        self.colorbar_position.setCurrentText(
            self.settings.colorbar.position
        )

        self.colorbar_heading = QLineEdit(
            self.settings.colorbar.heading
        )

        self.colorbar_heading_size = QSpinBox()

        self.colorbar_heading_size.setRange(
            6,
            48,
        )

        self.colorbar_heading_size.setValue(
            self.settings.colorbar.heading_size
        )

        self.colorbar_heading_weight = QComboBox()

        self.colorbar_heading_weight.addItems(
            [
                "normal",
                "bold",
            ]
        )

        self.colorbar_heading_weight.setCurrentText(
            self.settings.colorbar.heading_weight
        )

        self.colorbar_tick_count = QSpinBox()

        self.colorbar_tick_count.setRange(
            2,
            20,
        )

        self.colorbar_tick_count.setValue(
            self.settings.colorbar.major_tick_count
        )

        self.colorbar_tick_size = QSpinBox()

        self.colorbar_tick_size.setRange(
            6,
            32,
        )

        self.colorbar_tick_size.setValue(
            self.settings.colorbar.tick_label_size
        )

        self.colorbar_tick_weight = QComboBox()

        self.colorbar_tick_weight.addItems(
            [
                "normal",
                "bold",
            ]
        )

        self.colorbar_tick_weight.setCurrentText(
            self.settings.colorbar.tick_label_weight
        )

        self.colorbar_tick_side = QComboBox()

        self.colorbar_tick_side.addItems(
            [
                "same",
                "opposite",
                "both",
                "hidden",
            ]
        )

        self.colorbar_tick_side.setCurrentText(
            self.settings.colorbar.tick_label_side
        )

        self.colorbar_gap = QDoubleSpinBox()

        self.colorbar_gap.setRange(
            0.0,
            100.0,
        )

        self.colorbar_gap.setDecimals(
            1
        )

        self.colorbar_gap.setValue(
            self.settings.colorbar.distance_from_map
        )


        self.colorbar_check.stateChanged.connect(
            self._colorbar_changed
        )

        self.colorbar_position.currentTextChanged.connect(
            self._colorbar_changed
        )

        self.colorbar_heading.editingFinished.connect(
            self._colorbar_text_changed
        )

        for widget in (
            self.colorbar_heading_weight,
            self.colorbar_tick_side,
            self.colorbar_tick_weight,
        ):
            widget.currentTextChanged.connect(
                self._colorbar_text_changed
            )

        for widget in (
            self.colorbar_heading_size,
            self.colorbar_tick_count,
            self.colorbar_tick_size,
            self.colorbar_gap,
        ):
            widget.valueChanged.connect(
                self._colorbar_text_changed
            )


        form.addRow(
            self.colorbar_check
        )

        form.addRow(
            "Position:",
            self.colorbar_position,
        )

        form.addRow(
            "Heading:",
            self.colorbar_heading,
        )

        form.addRow(
            "Heading size:",
            self.colorbar_heading_size,
        )

        form.addRow(
            "Heading weight:",
            self.colorbar_heading_weight,
        )

        form.addRow(
            "Number of ticks:",
            self.colorbar_tick_count,
        )

        form.addRow(
            "Tick-label size:",
            self.colorbar_tick_size,
        )

        form.addRow(
            "Tick-number weight:",
            self.colorbar_tick_weight,
        )

        form.addRow(
            "Tick-label side:",
            self.colorbar_tick_side,
        )

        form.addRow(
            "Distance from map:",
            self.colorbar_gap,
        )

        return group


    def _colorbar_changed(
        self,
        *_,
    ):
        self.settings.colorbar.visible = (
            self.colorbar_check.isChecked()
        )

        self.settings.colorbar.position = (
            self.colorbar_position.currentText()
        )

        self._emit_settings()


    def _colorbar_text_changed(
        self,
        *_,
    ):
        self.settings.colorbar.heading = (
            self.colorbar_heading.text()
        )

        self.settings.colorbar.heading_size = (
            self.colorbar_heading_size.value()
        )

        self.settings.colorbar.heading_weight = (
            self.colorbar_heading_weight.currentText()
        )

        self.settings.colorbar.major_tick_count = (
            self.colorbar_tick_count.value()
        )

        self.settings.colorbar.tick_label_size = (
            self.colorbar_tick_size.value()
        )

        self.settings.colorbar.tick_label_weight = (
            self.colorbar_tick_weight.currentText()
        )

        self.settings.colorbar.tick_label_side = (
            self.colorbar_tick_side.currentText()
        )

        self.settings.colorbar.distance_from_map = (
            self.colorbar_gap.value()
        )

        self._emit_settings()


    def create_annotation_controls(self):
        group = QGroupBox(
            "Value annotations"
        )

        form = QFormLayout(
            group
        )

        self.annotation_check = QCheckBox(
            "Show values in map cells"
        )

        self.annotation_check.setChecked(
            self.settings.annotation.visible
        )

        self.annotation_decimals = QSpinBox()

        self.annotation_decimals.setRange(
            0,
            8,
        )

        self.annotation_decimals.setValue(
            self.settings.annotation.decimal_places
        )

        self.annotation_check.stateChanged.connect(
            self._annotation_changed
        )

        self.annotation_decimals.valueChanged.connect(
            self._annotation_changed
        )

        form.addRow(
            self.annotation_check
        )

        form.addRow(
            "Decimal places:",
            self.annotation_decimals,
        )

        return group


    def _annotation_changed(
        self,
        *_,
    ):
        """Update annotation settings and warn before showing all values."""
        requested_visible = (
            self.annotation_check.isChecked()
        )


        was_visible = (
            self.settings.annotation.visible
        )


        # Show the warning only when values are being turned on.
        if (
            requested_visible
            and not was_visible
        ):
            confirmed = (
                show_cell_value_warning(
                    self
                )
            )


            if not confirmed:
                self.annotation_check.blockSignals(
                    True
                )


                self.annotation_check.setChecked(
                    False
                )


                self.annotation_check.blockSignals(
                    False
                )


                return


        self.settings.annotation.visible = (
            requested_visible
        )


        self.settings.annotation.decimal_places = (
            self.annotation_decimals.value()
        )


        self._emit_settings()


    def create_text_controls(self):
        """Create title and axis-label controls."""
        group = QGroupBox(
            "Text and labels"
        )

        form = QFormLayout(
            group
        )


        self.title_edit = QLineEdit(
            self.settings.text.title_text
        )


        self.title_size = QSpinBox()

        self.title_size.setRange(
            6,
            72,
        )

        self.title_size.setValue(
            self.settings.text.title_size
        )


        self.title_color_button = QPushButton(
            self.settings.text.title_color
        )


        self._set_color_button(
            self.title_color_button,
            self.settings.text.title_color,
        )


        self.title_weight = QComboBox()

        self.title_weight.addItems(
            [
                "normal",
                "bold",
            ]
        )


        self.title_weight.setCurrentText(
            self.settings.text.title_weight
        )


        self.title_alignment = QComboBox()

        self.title_alignment.addItems(
            [
                "left",
                "center",
                "right",
            ]
        )


        self.title_alignment.setCurrentText(
            self.settings.text.title_alignment
        )


        self.title_visible = QCheckBox(
            "Show title"
        )


        self.title_visible.setChecked(
            self.settings.text.title_visible
        )


        self.title_edit.editingFinished.connect(
            self._text_changed
        )


        self.title_size.valueChanged.connect(
            self._text_changed
        )


        self.title_weight.currentTextChanged.connect(
            self._text_changed
        )


        self.title_alignment.currentTextChanged.connect(
            self._text_changed
        )


        self.title_visible.stateChanged.connect(
            self._text_changed
        )


        self.title_color_button.clicked.connect(
            self._choose_title_color
        )


        form.addRow(
            self.title_visible
        )


        form.addRow(
            "Title:",
            self.title_edit,
        )


        form.addRow(
            "Title size:",
            self.title_size,
        )


        form.addRow(
            "Title color:",
            self.title_color_button,
        )


        form.addRow(
            "Title weight:",
            self.title_weight,
        )


        form.addRow(
            "Title alignment:",
            self.title_alignment,
        )


        return group


    def _text_changed(
        self,
        *_,
    ):
        """Update title text and title styling."""
        self.settings.text.title_text = (
            self.title_edit.text()
        )


        self.settings.text.title_size = (
            self.title_size.value()
        )


        self.settings.text.title_weight = (
            self.title_weight.currentText()
        )


        self.settings.text.title_alignment = (
            self.title_alignment.currentText()
        )


        self.settings.text.title_visible = (
            self.title_visible.isChecked()
        )


        self._emit_settings()


    def _choose_title_color(self):
        """Choose the title color."""
        current_color = (
            self.settings.text.title_color
        )


        selected = QColorDialog.getColor(
            QColor(current_color),
            self,
            "Choose title color",
        )


        if not selected.isValid():
            return


        color = selected.name()


        self.settings.text.title_color = (
            color
        )


        self._set_color_button(
            self.title_color_button,
            color,
        )


        self._emit_settings()


    def create_frame_controls(self):
        """Create outer-frame visibility and styling controls."""
        group = QGroupBox(
            "Outer frame"
        )

        form = QFormLayout(
            group
        )


        self.frame_check = QCheckBox(
            "Show outer frame"
        )


        self.frame_check.setChecked(
            self.settings.frame.visible
        )


        self.frame_color_button = QPushButton(
            self.settings.frame.color
        )


        self._set_color_button(
            self.frame_color_button,
            self.settings.frame.color,
        )


        self.frame_width = QDoubleSpinBox()

        self.frame_width.setRange(
            0.1,
            20.0,
        )

        self.frame_width.setDecimals(
            1
        )

        self.frame_width.setValue(
            self.settings.frame.width
        )


        self.frame_style = QComboBox()

        self.frame_style.addItems(
            [
                "solid",
                "dashed",
                "dotted",
                "dashdot",
            ]
        )


        self.frame_style.setCurrentText(
            self.settings.frame.style
        )


        self.frame_opacity = QDoubleSpinBox()

        self.frame_opacity.setRange(
            0.0,
            1.0,
        )

        self.frame_opacity.setDecimals(
            2
        )

        self.frame_opacity.setSingleStep(
            0.05
        )

        self.frame_opacity.setValue(
            self.settings.frame.opacity
        )


        self.frame_check.stateChanged.connect(
            self._frame_changed
        )


        self.frame_color_button.clicked.connect(
            self._choose_frame_color
        )


        self.frame_width.valueChanged.connect(
            self._frame_changed
        )


        self.frame_style.currentTextChanged.connect(
            self._frame_changed
        )


        self.frame_opacity.valueChanged.connect(
            self._frame_changed
        )


        form.addRow(
            self.frame_check
        )


        form.addRow(
            "Frame color:",
            self.frame_color_button,
        )


        form.addRow(
            "Frame width:",
            self.frame_width,
        )


        form.addRow(
            "Frame style:",
            self.frame_style,
        )


        form.addRow(
            "Frame opacity:",
            self.frame_opacity,
        )


        return group


    def _frame_changed(
        self,
        *_,
    ):
        """Update outer-frame visibility and styling."""
        self.settings.frame.visible = (
            self.frame_check.isChecked()
        )


        self.settings.frame.width = (
            self.frame_width.value()
        )


        self.settings.frame.style = (
            self.frame_style.currentText()
        )


        self.settings.frame.opacity = (
            self.frame_opacity.value()
        )


        self._emit_settings()


    def _choose_frame_color(self):
        """Choose the outer-frame color."""
        current_color = (
            self.settings.frame.color
        )


        selected = QColorDialog.getColor(
            QColor(current_color),
            self,
            "Choose outer-frame color",
        )


        if not selected.isValid():
            return


        color = selected.name()


        self.settings.frame.color = color


        self._set_color_button(
            self.frame_color_button,
            color,
        )


        self._emit_settings()


    def create_scalebar_controls(self):
        """Create scale-bar position, length, label, and style controls."""
        group = QGroupBox(
            "Scale bar"
        )

        form = QFormLayout(
            group
        )


        self.scalebar_check = QCheckBox(
            "Show scale bar"
        )


        self.scalebar_check.setChecked(
            self.settings.scalebar.visible
        )


        self.scalebar_position = QComboBox()


        self.scalebar_position.addItems(
            [
                "inside bottom-left",
                "inside bottom-center",
                "inside bottom-right",
                "inside top-left",
                "inside top-center",
                "inside top-right",
                "inside center-left",
                "inside center",
                "inside center-right",
                "outside top",
                "outside bottom",
                "outside left",
                "outside right",
            ]
        )


        self.scalebar_position.setCurrentText(
            self.settings.scalebar.position
        )


        self.scalebar_length = QDoubleSpinBox()

        self.scalebar_length.setRange(
            0.001,
            100000.0,
        )


        self.scalebar_length.setDecimals(
            3
        )


        self.scalebar_length.setValue(
            self.settings.scalebar.length
        )


        self.scalebar_width = QDoubleSpinBox()

        self.scalebar_width.setRange(
            0.1,
            20.0,
        )


        self.scalebar_width.setDecimals(
            1
        )


        self.scalebar_width.setValue(
            self.settings.scalebar.width
        )


        self.scalebar_color_button = QPushButton(
            self.settings.scalebar.color
        )


        self._set_color_button(
            self.scalebar_color_button,
            self.settings.scalebar.color,
        )


        self.scalebar_label_check = QCheckBox(
            "Show length label"
        )


        self.scalebar_label_check.setChecked(
            self.settings.scalebar.label_visible
        )


        self.scalebar_auto_label = QCheckBox(
            "Automatic label from length"
        )


        self.scalebar_auto_label.setChecked(
            self.settings.scalebar.auto_label
        )


        self.scalebar_label_edit = QLineEdit(
            self.settings.scalebar.label
        )


        self.scalebar_label_size = QSpinBox()

        self.scalebar_label_size.setRange(
            6,
            48,
        )


        self.scalebar_label_size.setValue(
            self.settings.scalebar.label_size
        )


        self.scalebar_label_weight = QComboBox()


        self.scalebar_label_weight.addItems(
            [
                "normal",
                "bold",
            ]
        )


        self.scalebar_label_weight.setCurrentText(
            self.settings.scalebar.label_weight
        )


        self.scalebar_label_color_button = QPushButton(
            self.settings.scalebar.label_color
        )


        self._set_color_button(
            self.scalebar_label_color_button,
            self.settings.scalebar.label_color,
        )


        self.scalebar_label_position = QComboBox()


        self.scalebar_label_position.addItems(
            [
                "above",
                "below",
                "left",
                "right",
            ]
        )


        self.scalebar_label_position.setCurrentText(
            self.settings.scalebar.label_position
        )


        self.scalebar_check.stateChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_position.currentTextChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_length.valueChanged.connect(
            self._scalebar_length_changed
        )


        self.scalebar_width.valueChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_color_button.clicked.connect(
            self._choose_scalebar_color
        )


        self.scalebar_label_check.stateChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_auto_label.stateChanged.connect(
            self._scalebar_auto_label_changed
        )


        self.scalebar_label_edit.textChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_label_size.valueChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_label_weight.currentTextChanged.connect(
            self._scalebar_settings_changed
        )


        self.scalebar_label_color_button.clicked.connect(
            self._choose_scalebar_label_color
        )


        self.scalebar_label_position.currentTextChanged.connect(
            self._scalebar_settings_changed
        )


        form.addRow(
            self.scalebar_check
        )


        form.addRow(
            "Position:",
            self.scalebar_position,
        )


        form.addRow(
            "Length:",
            self.scalebar_length,
        )


        form.addRow(
            "Bar width:",
            self.scalebar_width,
        )


        form.addRow(
            "Bar color:",
            self.scalebar_color_button,
        )


        form.addRow(
            self.scalebar_label_check
        )


        form.addRow(
            self.scalebar_auto_label
        )


        form.addRow(
            "Label:",
            self.scalebar_label_edit,
        )


        form.addRow(
            "Label size:",
            self.scalebar_label_size,
        )


        form.addRow(
            "Label weight:",
            self.scalebar_label_weight,
        )


        form.addRow(
            "Label color:",
            self.scalebar_label_color_button,
        )


        form.addRow(
            "Label position:",
            self.scalebar_label_position,
        )


        self._update_scalebar_label_state()


        return group


    def _scalebar_settings_changed(
        self,
        *_,
    ):
        """Update all scale-bar settings."""
        self.settings.scalebar.visible = (
            self.scalebar_check.isChecked()
        )


        self.settings.scalebar.position = (
            self.scalebar_position.currentText()
        )


        self.settings.scalebar.length = (
            self.scalebar_length.value()
        )


        self.settings.scalebar.width = (
            self.scalebar_width.value()
        )


        self.settings.scalebar.label_visible = (
            self.scalebar_label_check.isChecked()
        )


        self.settings.scalebar.auto_label = (
            self.scalebar_auto_label.isChecked()
        )


        self.settings.scalebar.label = (
            self.scalebar_label_edit.text()
        )


        self.settings.scalebar.label_size = (
            self.scalebar_label_size.value()
        )


        self.settings.scalebar.label_weight = (
            self.scalebar_label_weight.currentText()
        )


        self.settings.scalebar.label_position = (
            self.scalebar_label_position.currentText()
        )


        self._emit_settings()


    def _scalebar_length_changed(
        self,
        *_,
    ):
        """Update scale-bar length and automatic label text."""
        length = (
            self.scalebar_length.value()
        )


        if self.scalebar_auto_label.isChecked():
            unit = (
                self.settings.scalebar.unit
            )


            self.scalebar_label_edit.blockSignals(
                True
            )


            self.scalebar_label_edit.setText(
                f"{length:g} {unit}"
            )


            self.scalebar_label_edit.blockSignals(
                False
            )


        self._scalebar_settings_changed()



    def _scalebar_auto_label_changed(
        self,
        *_,
    ):
        """Enable or disable manual label editing."""
        self._update_scalebar_label_state()

        self._scalebar_length_changed()



    def _update_scalebar_label_state(self):
        """Disable text editing when automatic label is enabled."""
        automatic = (
            self.scalebar_auto_label.isChecked()
        )


        self.scalebar_label_edit.setEnabled(
            not automatic
        )



    def _choose_scalebar_color(self):
        """Choose a scale-bar line color."""
        selected = QColorDialog.getColor(
            QColor(
                self.settings.scalebar.color
            ),
            self,
            "Choose scale-bar color",
        )


        if not selected.isValid():
            return


        color = selected.name()


        self.settings.scalebar.color = (
            color
        )


        self._set_color_button(
            self.scalebar_color_button,
            color,
        )


        self._emit_settings()



    def _choose_scalebar_label_color(self):
        """Choose a scale-bar label color."""
        selected = QColorDialog.getColor(
            QColor(
                self.settings.scalebar.label_color
            ),
            self,
            "Choose scale-bar label color",
        )


        if not selected.isValid():
            return


        color = selected.name()


        self.settings.scalebar.label_color = (
            color
        )


        self._set_color_button(
            self.scalebar_label_color_button,
            color,
        )


        self._emit_settings()


    def create_export_controls(self):
        group = QGroupBox(
            "Export"
        )

        layout = QVBoxLayout(
            group
        )

        self.dpi_combo = QComboBox()

        self.dpi_combo.addItems(
            [
                str(value)
                for value in DPI_OPTIONS
            ]
        )

        self.dpi_combo.setCurrentText(
            "300"
        )

        self.save_button = QPushButton(
            "Save image..."
        )

        self.csv_button = QPushButton(
            "Export complete data CSV..."
        )

        self.save_button.clicked.connect(
            self.save_image_requested.emit
        )

        self.csv_button.clicked.connect(
            self.export_csv_requested.emit
        )

        layout.addWidget(
            QLabel("DPI:")
        )

        layout.addWidget(
            self.dpi_combo
        )

        layout.addWidget(
            self.save_button
        )

        layout.addWidget(
            self.csv_button
        )

        return group


    def collect_plot_settings(
        self,
    ) -> PlotSettings:
        return self.settings


    def _emit_settings(self):
        if not self._building:
            self.plot_settings_changed.emit(
                self.settings
            )