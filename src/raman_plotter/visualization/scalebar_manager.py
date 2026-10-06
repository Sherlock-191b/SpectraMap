
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


def calculate_scalebar_coordinates(metadata, settings):
    """Return start and end data coordinates for a scale bar."""
    length = float(settings.length)
    width = float(metadata.scan_width)
    height = float(metadata.scan_height)

    if length <= 0:
        raise ValueError(
            "Scale-bar length must be positive"
        )

    if width <= 0 or height <= 0:
        raise ValueError(
            "Scan dimensions must be positive"
        )

    if length > width:
        raise ValueError(
            "Scale-bar length cannot exceed the scan width"
        )

    position = settings.position.lower()

    margin_x = 0.04 * width
    margin_y = 0.04 * height

    if position == "outside top":
        x0 = (width - length) / 2.0
        y0 = height + margin_y

    elif position == "outside bottom":
        x0 = (width - length) / 2.0
        y0 = -margin_y

    elif position == "outside left":
        x0 = -length - margin_x
        y0 = margin_y

    elif position == "outside right":
        x0 = width + margin_x
        y0 = margin_y

    else:
        if "left" in position:
            x0 = margin_x

        elif "right" in position:
            x0 = width - margin_x - length

        else:
            x0 = (width - length) / 2.0

        if "top" in position:
            y0 = height - margin_y

        elif "bottom" in position:
            y0 = margin_y

        else:
            y0 = height / 2.0

    return (
        (x0, y0),
        (x0 + length, y0),
    )


def draw_scalebar(axes, metadata, scalebar_settings):
    """Draw a visible physical scale bar inside the heat map."""
    start, end = calculate_scalebar_coordinates(
        metadata,
        scalebar_settings,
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
    offset = 0.02 * (axes.get_ylim()[1] - axes.get_ylim()[0])
    position = settings.label_position.lower()
    if position == "above":
        va, y = "bottom", y + offset
    elif position == "left":
        va, y = "center", y
        x = x_values[0] - offset
        ha = "right"
    elif position == "right":
        va, y = "center", y
        x = x_values[1] + offset
        ha = "left"
    else:
        va, y = "top", y - offset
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
    return text


def remove_scalebar(axes):
    """Remove previously drawn scale-bar artists from an axes."""
    for artist in list(axes.lines):
        if isinstance(artist, Line2D) and getattr(artist, "zorder", None) == 20:
            artist.remove()
    for text in list(axes.texts):
        if getattr(text, "zorder", None) == 21:
            text.remove()