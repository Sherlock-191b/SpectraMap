# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import math
from dataclasses import dataclass

from matplotlib.colors import is_color_like


VALID_PLOT_TYPES = {
    "Line",
    "Scatter",
    "Line + Scatter",
}


@dataclass
class OneDPlotSettings:
    """Store display-only settings for one 1D plot."""

    plot_type: str = "Line"

    title: str = ""

    x_label: str = "X"
    y_label: str = "Y"

    line_color: str = "black"
    line_width: float = 1.5

    marker_color: str = "black"
    marker_size: float = 4.0

    grid_visible: bool = False
    legend_visible: bool = True

    raw_visible: bool = True
    baseline_visible: bool = True
    corrected_visible: bool = True
    peaks_visible: bool = True
    fit_visible: bool = True
    components_visible: bool = True
    residual_visible: bool = True
    roi_visible: bool = True

    def __post_init__(self) -> None:
        """Validate initial display settings."""
        self.plot_type = validate_plot_type(
            self.plot_type
        )

        self.line_color = validate_color(
            self.line_color
        )

        self.marker_color = validate_color(
            self.marker_color
        )

        self.line_width = float(
            self.line_width
        )

        self.marker_size = float(
            self.marker_size
        )

        if not math.isfinite(
            self.line_width
        ):
            raise ValueError(
                "Line width must be finite"
            )

        if not math.isfinite(
            self.marker_size
        ):
            raise ValueError(
                "Marker size must be finite"
            )

        if self.line_width <= 0:
            raise ValueError(
                "Line width must be positive"
            )

        if self.marker_size <= 0:
            raise ValueError(
                "Marker size must be positive"
            )


def default_one_d_plot_settings() -> OneDPlotSettings:
    """Return a new independent 1D plot-settings object."""
    return OneDPlotSettings()


def validate_plot_type(
    plot_type: str,
) -> str:
    """Validate and return a supported 1D plot type."""
    value = str(
        plot_type
    ).strip()

    if value not in VALID_PLOT_TYPES:
        raise ValueError(
            "Plot type must be one of: "
            "Line, Scatter, Line + Scatter"
        )

    return value


def validate_color(
    color: str,
) -> str:
    """Validate and return a Matplotlib-compatible color string."""
    value = str(
        color
    ).strip()

    if not value:
        raise ValueError(
            "Color cannot be empty"
        )

    if not is_color_like(
        value
    ):
        raise ValueError(
            f"Invalid Matplotlib color: {value}"
        )

    return value