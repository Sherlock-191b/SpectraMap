"""Create and manage a stable Matplotlib color bar."""

from matplotlib.ticker import (
    AutoMinorLocator,
    FixedLocator,
    FormatStrFormatter,
    MaxNLocator,
)


def _calculate_colorbar_box(
    axes,
    position: str,
    gap: float = 0.04,
    thickness: float = 0.035,
):
    """Calculate a color-bar box relative to the map axes."""
    map_box = axes.get_position()

    x0 = map_box.x0
    y0 = map_box.y0
    width = map_box.width
    height = map_box.height

    position = position.lower()

    if position == "right":
        return [
            x0 + width + gap,
            y0,
            thickness,
            height,
        ]

    if position == "left":
        return [
            x0 - gap - thickness,
            y0,
            thickness,
            height,
        ]

    if position == "top":
        return [
            x0,
            y0 + height + gap,
            width,
            thickness,
        ]

    if position == "bottom":
        return [
            x0,
            y0 - gap - thickness,
            width,
            thickness,
        ]

    raise ValueError(
        "Color-bar position must be left, right, top, or bottom"
    )


def create_colorbar(
    figure,
    axes,
    image_artist,
    colorbar_settings,
    quantity_name,
    quantity_unit,
):
    """Create a color bar in a dedicated axes."""
    if not colorbar_settings.visible:
        return None

    position = str(
        getattr(
            colorbar_settings,
            "position",
            "right",
        )
    ).lower()

    if position not in {
        "left",
        "right",
        "top",
        "bottom",
    }:
        position = "right"

    orientation = (
        "vertical"
        if position in {"left", "right"}
        else "horizontal"
    )

    gap = float(
        getattr(
            colorbar_settings,
            "distance_from_map",
            0.04,
        )
    )

    gap = max(0.01, min(gap / 100.0, 0.20))

    colorbar_box = _calculate_colorbar_box(
        axes=axes,
        position=position,
        gap=gap,
    )

    colorbar_axes = figure.add_axes(
        colorbar_box
    )

    colorbar = figure.colorbar(
        image_artist,
        cax=colorbar_axes,
        orientation=orientation,
    )

    # Store the axes only as a reference.
    colorbar._raman_colorbar_axes = colorbar_axes
    colorbar._raman_colorbar_position = position

    heading = colorbar_settings.heading

    if not heading:
        heading = (
            f"{quantity_name} "
            f"({quantity_unit})"
        )

    set_colorbar_heading(
        colorbar,
        colorbar_settings,
        heading,
    )

    set_colorbar_ticks(
        colorbar,
        colorbar_settings,
    )

    set_tick_label_side(
        colorbar,
        colorbar_settings.tick_label_side,
    )

    return colorbar


def remove_colorbar(colorbar):
    """Remove an existing color bar safely."""
    if colorbar is None:
        return

    colorbar_axes = getattr(
        colorbar,
        "_raman_colorbar_axes",
        None,
    )

    # Remove the Colorbar object only.
    # Do not call colorbar_axes.remove() afterwards.
    try:
        colorbar.remove()
    except (
        AttributeError,
        KeyError,
        ValueError,
    ):
        pass

    # Mark references as invalid.
    try:
        colorbar._raman_colorbar_axes = None
    except AttributeError:
        pass


def set_colorbar_position(colorbar, position):
    """Store a supported color-bar position."""
    if colorbar is None:
        return None

    position = str(position).lower()

    if position not in {
        "left",
        "right",
        "top",
        "bottom",
    }:
        raise ValueError(
            "Position must be left, right, top, or bottom"
        )

    colorbar._raman_colorbar_position = position

    return colorbar


def set_tick_label_side(colorbar, side):
    """Set color-bar labels to same, opposite, both, or hidden."""
    if colorbar is None:
        return

    side = str(side).lower()
    colorbar_axes = colorbar.ax

    if side == "hidden":
        colorbar_axes.tick_params(
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
        )
        return

    if colorbar.orientation == "horizontal":
        if side == "same":
            colorbar_axes.xaxis.set_ticks_position(
                "bottom"
            )
            colorbar_axes.tick_params(
                labelbottom=True,
                labeltop=False,
            )

        elif side == "opposite":
            colorbar_axes.xaxis.set_ticks_position(
                "top"
            )
            colorbar_axes.tick_params(
                labelbottom=False,
                labeltop=True,
            )

        elif side == "both":
            colorbar_axes.xaxis.set_ticks_position(
                "both"
            )
            colorbar_axes.tick_params(
                labelbottom=True,
                labeltop=True,
            )

    else:
        if side == "same":
            colorbar_axes.yaxis.set_ticks_position(
                "right"
            )
            colorbar_axes.tick_params(
                labelright=True,
                labelleft=False,
            )

        elif side == "opposite":
            colorbar_axes.yaxis.set_ticks_position(
                "left"
            )
            colorbar_axes.tick_params(
                labelright=False,
                labelleft=True,
            )

        elif side == "both":
            colorbar_axes.yaxis.set_ticks_position(
                "both"
            )
            colorbar_axes.tick_params(
                labelright=True,
                labelleft=True,
            )


def set_colorbar_heading(
    colorbar,
    settings,
    heading=None,
):
    """Apply color-bar heading text and typography."""
    if colorbar is None:
        return

    text = (
        heading
        if heading is not None
        else settings.heading
    )

    if colorbar.orientation == "horizontal":
        rotation = 0
    else:
        rotation = (
            90
            if settings.heading_rotation == "auto"
            else float(settings.heading_rotation)
        )

    colorbar.set_label(
        text,
        color=settings.heading_color,
        fontsize=settings.heading_size,
        fontweight=settings.heading_weight,
        rotation=rotation,
        labelpad=settings.distance_from_map,
    )


def set_colorbar_ticks(colorbar, settings):
    """Apply tick count, formatting, styling, and outline."""
    if colorbar is None:
        return

    axis = (
        colorbar.ax.xaxis
        if colorbar.orientation == "horizontal"
        else colorbar.ax.yaxis
    )

    if settings.tick_mode in {
        "automatic",
        "number",
    }:
        axis.set_major_locator(
            MaxNLocator(
                nbins=max(
                    2,
                    int(
                        settings.major_tick_count
                    ),
                )
            )
        )

    elif settings.tick_mode == "values":
        values = getattr(
            settings,
            "tick_values",
            None,
        )

        if values is not None:
            axis.set_major_locator(
                FixedLocator(values)
            )

    if settings.minor_tick_count > 0:
        axis.set_minor_locator(
            AutoMinorLocator(
                int(
                    settings.minor_tick_count
                ) + 1
            )
        )

    axis.set_major_formatter(
        FormatStrFormatter(
            f"%.{int(settings.decimal_places)}f"
        )
    )

    colorbar.ax.tick_params(
        which="major",
        length=settings.tick_length,
        width=settings.tick_width,
        colors=settings.tick_color,
        labelsize=settings.tick_label_size,
        direction=settings.tick_direction,
    )

    colorbar.ax.tick_params(
        which="minor",
        colors=settings.tick_color,
        direction=settings.tick_direction,
    )

    for label in axis.get_ticklabels():
        label.set_fontsize(
            settings.tick_label_size
        )

        label.set_color(
            settings.tick_label_color
        )

        label.set_fontweight(
            settings.tick_label_weight
        )

    colorbar.outline.set_visible(
        settings.outline_visible
    )

    if settings.outline_visible:
        colorbar.outline.set_edgecolor(
            settings.outline_color
        )

        colorbar.outline.set_linewidth(
            settings.outline_width
        )