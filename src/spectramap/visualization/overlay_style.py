# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Display settings and drawing helpers for overlay plots (no Qt)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.collections import PolyCollection

PLOT_TYPES = ("Line", "Scatter", "Line + Scatter")

LINE_STYLES = {
    "Solid": "-",
    "Dashed": "--",
    "Dotted": ":",
    "Dash-dot": "-.",
}

MARKER_STYLES = {
    "Circle": "o",
    "Square": "s",
    "Triangle": "^",
    "Diamond": "D",
    "Cross": "x",
    "Plus": "+",
    "Dot": ".",
}

LEGEND_LOCATIONS = (
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "center right",
    "center left",
    "lower center",
    "upper center",
    "center",
)

NORMALIZATIONS = (
    "None",
    "Maximum = 1",
    "Min-Max (0 to 1)",
)

TICK_DIRECTIONS = ("out", "in")

NORMALIZED_Y_LABEL = "Normalized Intensity (a.u.)"

X_LABEL_PRESETS = (
    "Raman Shift (cm\u207b\u00b9)",
    "Wavenumber (cm\u207b\u00b9)",
    "Wavelength (nm)",
    "Energy (eV)",
    "Frequency (THz)",
    "2\u03b8 (\u00b0)",
    "X",
)

Y_LABEL_PRESETS = (
    "Intensity (a.u.)",
    NORMALIZED_Y_LABEL,
    "Intensity (counts)",
    "Counts",
    "Absorbance",
    "Transmittance (%)",
    "Reflectance (%)",
    "Y",
)

FONT_CANDIDATES = (
    "Arial",
    "Calibri",
    "Cambria",
    "Helvetica",
    "Times New Roman",
    "Verdana",
    "DejaVu Sans",
    "DejaVu Serif",
)


def available_font_families() -> list[str]:
    """Return 'Default' plus the candidate fonts installed on this PC."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}

    return ["Default"] + [
        name for name in FONT_CANDIDATES if name in installed
    ]


@dataclass
class OverlayStyle:
    """Every display setting of one overlay plot."""

    plot_type: str = "Line"
    line_style: str = "Solid"
    line_width: float = 1.2
    alpha: float = 1.0
    marker: str = "Circle"
    marker_size: float = 4.0

    title: str = ""
    title_size: int = 14
    title_bold: bool = True
    title_color: str = "#000000"

    x_label: str = "X"
    y_label: str = "Intensity (a.u.)"
    label_size: int = 12
    label_bold: bool = False
    tick_size: int = 10
    tick_bold: bool = False
    tick_direction: str = "out"
    show_y_ticks: bool = True
    font_family: str = "Default"

    grid_visible: bool = False
    invert_x: bool = False
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None

    legend_visible: bool = True
    legend_location: str = "best"
    legend_size: int = 9
    legend_frame: bool = True

    frame_color: str = "#000000"
    frame_width: float = 1.0
    background_color: str = "#FFFFFF"

    normalization: str = "None"
    offset: float = 0.0

    fill_under: bool = False
    fill_opacity: float = 0.25


def parse_optional_float(text) -> float | None:
    """Return a finite float, or None for empty or invalid text."""
    try:
        value = float(str(text).strip())
    except ValueError:
        return None

    return value if np.isfinite(value) else None


def _x_window(style):
    """Return the (low, high) X limits, None for an open side.

    Returns None when no usable X window is set.
    """
    low = getattr(style, "x_min", None)
    high = getattr(style, "x_max", None)

    if low is None and high is None:
        return None

    if low is not None and high is not None:
        low, high = min(low, high), max(low, high)

        if not low < high:
            return None

    return low, high


def scaling_basis(x_values, y_values, style) -> np.ndarray:
    """Return the finite Y values that normalization and offset use.

    These are the points inside the X min / max limits of the style.
    Without usable limits, or when no finite point lies inside them,
    every finite point counts.
    """
    y = np.asarray(y_values, dtype=float)
    x = np.asarray(x_values, dtype=float)
    finite = np.isfinite(y)
    window = _x_window(style)

    if window is not None and x.shape == y.shape:
        low, high = window
        inside = np.ones(y.shape, dtype=bool)

        if low is not None:
            inside &= x >= low

        if high is not None:
            inside &= x <= high

        windowed = finite & inside

        if windowed.any():
            return y[windowed]

    return y[finite]


def prepared_curves(entries, spectrum_provider, style: OverlayStyle):
    """Return (entry, x, y) with normalization and offset applied.

    Each spectrum is normalized on its own, using the points inside the
    X limits. The offset is a multiple of the tallest spectrum's height
    inside those limits, so it works for any intensity scale.
    """
    scaled = []

    for entry in entries:
        x_values, y_values = spectrum_provider(entry.row, entry.column)

        x_values = np.asarray(x_values, dtype=float)
        y_values = np.asarray(y_values, dtype=float).copy()

        basis = scaling_basis(x_values, y_values, style)

        if basis.size:
            if style.normalization == NORMALIZATIONS[1]:
                peak = float(np.max(np.abs(basis)))

                if peak > 0:
                    y_values = y_values / peak

            elif style.normalization == NORMALIZATIONS[2]:
                low = float(np.min(basis))
                high = float(np.max(basis))

                if high > low:
                    y_values = (y_values - low) / (high - low)

        scaled.append((entry, x_values, y_values))

    heights = []

    for _entry, x_values, y_values in scaled:
        visible = scaling_basis(x_values, y_values, style)

        if visible.size:
            heights.append(float(visible.max() - visible.min()))

    step = style.offset * (max(heights) if heights else 0.0)

    return [
        (entry, x_values, y_values + index * step)
        for index, (entry, x_values, y_values) in enumerate(scaled)
    ]


def _apply_limits(axes, style: OverlayStyle) -> None:
    x_low, x_high = axes.get_xlim()
    y_low, y_high = axes.get_ylim()

    x_given = style.x_min is not None or style.x_max is not None
    y_given = style.y_min is not None or style.y_max is not None

    if x_given or style.invert_x:
        if style.x_min is not None:
            x_low = style.x_min

        if style.x_max is not None:
            x_high = style.x_max

        x_low, x_high = min(x_low, x_high), max(x_low, x_high)

        if x_low < x_high:
            if style.invert_x:
                axes.set_xlim(x_high, x_low)
            else:
                axes.set_xlim(x_low, x_high)

    if y_given:
        if style.y_min is not None:
            y_low = style.y_min

        if style.y_max is not None:
            y_high = style.y_max

        y_low, y_high = min(y_low, y_high), max(y_low, y_high)

        if y_low < y_high:
            axes.set_ylim(y_low, y_high)

def _fill_under_curve(axes, x_values, y_values, color, opacity):
    """Shade between a spectrum and its own lowest point."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)

    if not finite.any():
        return

    floor = float(y[finite].min())

    axes.fill_between(
        x,
        floor,
        y,
        where=finite,
        interpolate=True,
        color=color,
        alpha=opacity,
        linewidth=0.0,
        zorder=1.2,
    )

def fit_y_to_x_window(axes, style) -> None:
    """Fit an automatic Y range to the points inside the X limits.

    Matplotlib fits the Y range to everything drawn, however far
    outside the X limits it lies. With X limits set, this fits only
    the visible part. Typed Y limits are kept.
    """
    if _x_window(style) is None:
        return

    y_min = getattr(style, "y_min", None)
    y_max = getattr(style, "y_max", None)

    if y_min is not None and y_max is not None:
        return

    x_low, x_high = sorted(axes.get_xlim())
    values = []

    for line in axes.get_lines():
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        inside = np.isfinite(y) & (x >= x_low) & (x <= x_high)
        values.append(y[inside])

    for collection in axes.collections:
        if not isinstance(collection, PolyCollection):
            continue

        for path in collection.get_paths():
            vertices = path.vertices
            inside = (
                np.isfinite(vertices).all(axis=1)
                & (vertices[:, 0] >= x_low)
                & (vertices[:, 0] <= x_high)
            )
            values.append(vertices[inside, 1])

    merged = np.concatenate(values) if values else np.empty(0)

    if merged.size == 0:
        return

    low = float(merged.min())
    high = float(merged.max())
    span = high - low

    if span > 0:
        pad = 0.05 * span
    else:
        pad = 0.05 * abs(low) if low else 1.0

    low, high = low - pad, high + pad

    if y_min is not None:
        low = y_min

    if y_max is not None:
        high = y_max

    if low < high:
        axes.set_ylim(low, high)


def draw_overlay(axes, curves, style: OverlayStyle) -> None:
    """Draw prepared curves on axes using the style."""
    axes.clear()

    family = (
        None
        if style.font_family in ("", "Default")
        else style.font_family
    )

    label_weight = "bold" if style.label_bold else "normal"
    tick_weight = "bold" if style.tick_bold else "normal"

    axes.figure.set_facecolor(style.background_color)
    axes.set_facecolor(style.background_color)

    line_style = (
        "None"
        if style.plot_type == "Scatter"
        else LINE_STYLES.get(style.line_style, "-")
    )

    marker = (
        "None"
        if style.plot_type == "Line"
        else MARKER_STYLES.get(style.marker, "o")
    )

    for entry, x_values, y_values in curves:
        if style.fill_under:
            _fill_under_curve(
                axes,
                x_values,
                y_values,
                entry.color,
                style.fill_opacity,
            )

        axes.plot(
            x_values,
            y_values,
            color=entry.color,
            linestyle=line_style,
            marker=marker,
            linewidth=style.line_width,
            markersize=style.marker_size,
            alpha=style.alpha,
            label=entry.label,
        )

    axes.set_xlabel(
        style.x_label,
        fontsize=style.label_size,
        fontweight=label_weight,
        fontfamily=family,
    )
    axes.set_ylabel(
        style.y_label,
        fontsize=style.label_size,
        fontweight=label_weight,
        fontfamily=family,
    )

    axes.set_title(
        style.title,
        fontsize=style.title_size,
        fontweight="bold" if style.title_bold else "normal",
        color=style.title_color,
        fontfamily=family,
    )

    axes.tick_params(
        labelsize=style.tick_size,
        color=style.frame_color,
        direction=style.tick_direction,
    )

    axes.tick_params(
        axis="y",
        left=style.show_y_ticks,
        labelleft=style.show_y_ticks,
    )

    if style.grid_visible:
        axes.grid(True, alpha=0.4)
    else:
        axes.grid(False)

    for spine in axes.spines.values():
        spine.set_visible(style.frame_width > 0)
        spine.set_linewidth(max(style.frame_width, 0.01))
        spine.set_edgecolor(style.frame_color)

    if not curves:
        axes.text(
            0.5,
            0.5,
            "No spectra to show",
            transform=axes.transAxes,
            ha="center",
            va="center",
            color="gray",
            fontfamily=family,
        )

        return

    _apply_limits(axes, style)
    fit_y_to_x_window(axes, style)

    for tick_label in (
        *axes.get_xticklabels(),
        *axes.get_yticklabels(),
    ):
        tick_label.set_fontweight(tick_weight)
        tick_label.set_fontfamily(family)

    handles, _labels = axes.get_legend_handles_labels()

    if style.legend_visible and handles:
        legend = axes.legend(
            loc=style.legend_location,
            fontsize=style.legend_size,
            frameon=style.legend_frame,
        )

        for text in legend.get_texts():
            text.set_fontfamily(family)