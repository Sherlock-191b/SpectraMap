# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from dataclasses import dataclass, field

from ..core.constants import (
    DEFAULT_NO_PEAK_COLOR,
    DEFAULT_PALETTE_NAME,
    DEFAULT_SPATIAL_MODE,
)


@dataclass
class ColorSettings:
    palette_source: str = "builtin"
    palette_name: str = DEFAULT_PALETTE_NAME
    custom_colors: list[str] = field(
        default_factory=lambda: [
            "#0103A9",
            "#FFFF00",
            "#261005",
        ]
    )
    middle_color_position: float = 0.5
    reverse: bool = False
    automatic_range: bool = True
    minimum: float | None = None
    maximum: float | None = None
    no_peak_color: str = DEFAULT_NO_PEAK_COLOR


@dataclass
class ColorbarSettings:
    visible: bool = True
    position: str = "right"
    tick_label_side: str = "same"
    heading: str = ""
    heading_color: str = "black"
    heading_size: float = 11
    heading_weight: str = "normal"
    heading_rotation: str = "auto"
    heading_alignment: str = "center"
    length: float = 1.0
    thickness: float = 12.0
    distance_from_map: float = 10.0
    padding: float = 8.0
    tick_mode: str = "automatic"
    major_tick_count: int = 5
    minor_tick_count: int = 0
    decimal_places: int = 2
    tick_label_size: float = 9
    tick_label_color: str = "black"
    tick_label_weight: str = "normal"
    tick_length: float = 4.0
    tick_width: float = 1.0
    tick_color: str = "black"
    tick_direction: str = "out"
    outline_visible: bool = True
    outline_color: str = "black"
    outline_width: float = 1.0


@dataclass
class AnnotationSettings:
    visible: bool = False
    decimal_places: int = 2
    text_color_mode: str = "automatic"
    text_color: str = "black"
    text_size: float = 9
    text_weight: str = "normal"


@dataclass
class TextSettings:
    title_visible: bool = True
    title_text: str = "Peak position"
    title_size: float = 16
    title_color: str = "black"
    title_weight: str = "normal"
    title_alignment: str = "center"
    x_label: str = "X position (µm)"
    y_label: str = "Y position (µm)"
    axis_label_size: float = 12
    axis_label_color: str = "black"
    axis_label_weight: str = "normal"
    tick_label_size: float = 10
    tick_label_color: str = "black"
    tick_label_weight: str = "normal"
    show_x_axis: bool = True
    show_y_axis: bool = True
    show_ticks: bool = True
    show_tick_labels: bool = True


@dataclass
class FrameSettings:
    visible: bool = True
    color: str = "black"
    width: float = 1.5
    style: str = "solid"
    opacity: float = 1.0


@dataclass
class ScalebarSettings:
    visible: bool = False
    position: str = "inside bottom-right"
    length: float = 5.0
    auto_label: bool = True
    unit: str = "µm"
    color: str = "black"
    width: float = 3.0
    style: str = "solid"
    opacity: float = 1.0
    label_visible: bool = True
    label: str = "5 µm"
    label_size: float = 10
    label_color: str = "black"
    label_weight: str = "normal"
    label_position: str = "below"
    background: str = "none"


@dataclass
class PlotSettings:
    quantity: str = "peak_position"
    selected_peak_index: int = 0
    show_valid_only: bool = False
    spatial_mode: str = DEFAULT_SPATIAL_MODE
    color: ColorSettings = field(
        default_factory=ColorSettings
    )
    colorbar: ColorbarSettings = field(
        default_factory=ColorbarSettings
    )
    annotation: AnnotationSettings = field(
        default_factory=AnnotationSettings
    )
    text: TextSettings = field(
        default_factory=TextSettings
    )
    frame: FrameSettings = field(
        default_factory=FrameSettings
    )
    scalebar: ScalebarSettings = field(
        default_factory=ScalebarSettings
    )
    minimum_r_squared: float = 0.85
    detection_q_limit: float | None = 0.01

    # Display orientation. Clicks always map back to the original pixels.
    rotation_quarter_turns: int = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False


def default_plot_settings() -> PlotSettings:
    """Return a new set of default heat-map settings."""
    return PlotSettings()