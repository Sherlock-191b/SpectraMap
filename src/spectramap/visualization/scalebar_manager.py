# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from matplotlib.lines import Line2D


def calculate_scalebar_coordinates(metadata, settings, view=None):
    """Return start and end data coordinates for a scale bar.

    view is (x_left, x_right, y_bottom, y_top) of the displayed axes.
    When omitted, the original 0..scan_width layout is used.
    """
    length = float(settings.length)

    if length <= 0:
        raise ValueError(
            "Scale-bar length must be positive"
        )

    if view is None:
        x_left, x_right = 0.0, float(metadata.scan_width)
        y_bottom, y_top = 0.0, float(metadata.scan_height)
    else:
        x_left, x_right, y_bottom, y_top = (
            float(value) for value in view
        )

    width = abs(x_right - x_left)
    height = abs(y_top - y_bottom)

    if width <= 0 or height <= 0:
        raise ValueError(
            "Scan dimensions must be positive"
        )

    if length > width:
        raise ValueError(
            "Scale-bar length cannot exceed the scan width"
        )

    x_sign = 1.0 if x_right >= x_left else -1.0
    y_sign = 1.0 if y_top >= y_bottom else -1.0

    def x_at(fraction):
        return x_left + x_sign * fraction * width

    def y_at(fraction):
        return y_bottom + y_sign * fraction * height

    bar_fraction = length / width
    margin = 0.04

    position = settings.position.lower()

    if position == "outside top":
        fx = (1.0 - bar_fraction) / 2.0
        fy = 1.0 + margin

    elif position == "outside bottom":
        fx = (1.0 - bar_fraction) / 2.0
        fy = -margin

    elif position == "outside left":
        fx = -bar_fraction - margin
        fy = margin

    elif position == "outside right":
        fx = 1.0 + margin
        fy = margin

    else:
        if "left" in position:
            fx = margin

        elif "right" in position:
            fx = 1.0 - margin - bar_fraction

        else:
            fx = (1.0 - bar_fraction) / 2.0

        if "top" in position:
            fy = 1.0 - margin

        elif "bottom" in position:
            fy = margin

        else:
            fy = 0.5

    return (
        (x_at(fx), y_at(fy)),
        (x_at(fx + bar_fraction), y_at(fy)),
    )


def draw_scalebar(axes, metadata, scalebar_settings):
    """Draw a visible physical scale bar inside the heat map."""
    view = (
        *axes.get_xlim(),
        *axes.get_ylim(),
    )

    start, end = calculate_scalebar_coordinates(
        metadata,
        scalebar_settings,
        view,
    )

    line = Line2D(
        [start[0], end[0]],
        [start[1], end[1]],
        color=scalebar_settings.color,
        linewidth=scalebar_settings.width,
        linestyle=scalebar_settings.style,
        alpha=scalebar_settings.opacity,
        transform=axes.transData,
        zorder=20,
        clip_on=False,
    )

    line._is_scalebar = True

    axes.add_line(line)

    label = None

    if scalebar_settings.label_visible:
        label = draw_scalebar_label(
            axes,
            line,
            scalebar_settings,
        )

    return line, label


def draw_scalebar_label(axes, bar_artist, settings):
    """Draw and return the scale-bar text label."""
    x_values = bar_artist.get_xdata()
    y_values = bar_artist.get_ydata()
    x = sum(x_values) / 2.0
    y = y_values[0]

    x_limits = axes.get_xlim()
    y_limits = axes.get_ylim()
    x_offset = 0.02 * (x_limits[1] - x_limits[0])
    y_offset = 0.02 * (y_limits[1] - y_limits[0])

    position = settings.label_position.lower()
    ha = "center"

    if position == "above":
        va, y = "bottom", y + y_offset
    elif position == "left":
        va = "center"
        x = x_values[0] - x_offset
        ha = "right"
    elif position == "right":
        va = "center"
        x = x_values[1] + x_offset
        ha = "left"
    else:
        va, y = "top", y - y_offset

    if position in {"above", "below"}:
        ha = "center"

    text = axes.text(
        x,
        y,
        settings.label,
        ha=ha,
        va=va,
        fontsize=settings.label_size,
        color=settings.label_color,
        fontweight=settings.label_weight,
        zorder=21,
        clip_on=False,
    )

    text._is_scalebar = True

    return text


def remove_scalebar(axes):
    """Remove previously drawn scale-bar artists from an axes."""
    for artist in list(axes.lines):
        if getattr(artist, "_is_scalebar", False):
            artist.remove()
    for text in list(axes.texts):
        if getattr(text, "_is_scalebar", False):
            text.remove()