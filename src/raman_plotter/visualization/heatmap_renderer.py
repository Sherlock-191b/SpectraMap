"""Render fitted spectroscopy parameters as a 2D heat map."""

import numpy as np

from ..core.data_models import (
    ApplicationDataset,
    FitResultMap,
)
from .colormap_manager import (
    apply_no_peak_color,
    create_custom_colormap,
    create_normalization,
    get_builtin_colormap,
)
from .plot_settings import PlotSettings

from .text_styling import (
    apply_axis_label_style,
    apply_tick_style,
    apply_title_style,
)


def get_parameter_array(
    fit_result_map: FitResultMap,
    property_name: str,
) -> np.ndarray:
    """Return the selected numerical 2D fitted-property array."""
    return np.asarray(
        fit_result_map.get_property(property_name),
        dtype=float,
    )


def get_selected_fit_result_map(
    application_dataset: ApplicationDataset,
    plot_settings: PlotSettings,
) -> FitResultMap:
    """Return the result map for the currently selected peak."""
    peak_result_maps = (
        application_dataset.peak_result_maps
    )

    if not peak_result_maps:
        return (
            application_dataset.fit_result_map
        )

    selected_peak_index = (
        plot_settings.selected_peak_index
    )

    if selected_peak_index < 0:
        selected_peak_index = 0

    if (
        selected_peak_index
        >= len(peak_result_maps)
    ):
        selected_peak_index = (
            len(peak_result_maps) - 1
        )

    return peak_result_maps[
        selected_peak_index
    ]


def get_user_mask(
    application_dataset: ApplicationDataset,
) -> np.ndarray | None:
    """Return the current target-analysis mask, when available."""
    masked_pixels = getattr(
        application_dataset,
        "masked_pixels",
        None,
    )

    if masked_pixels is None:
        return None

    masked_pixels = np.asarray(masked_pixels)

    if masked_pixels.ndim != 2:
        return None

    return masked_pixels.astype(bool)


def create_no_peak_mask(
    fit_result_map: FitResultMap,
    user_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return True for every pixel without a displayable fitted peak."""
    statuses = np.asarray(
        fit_result_map.fit_status,
        dtype=object,
    )

    mask = statuses != "valid"

    if user_mask is not None:
        mask = mask | user_mask

    return mask


def calculate_color_limits(
    values: np.ndarray,
    settings: PlotSettings,
) -> tuple[float, float]:
    """Calculate finite automatic or manual color limits."""
    values = np.asarray(values, dtype=float)

    valid_values = values[
        np.isfinite(values)
    ]

    if valid_values.size == 0:
        raise ValueError(
            "No finite values are available for the color scale"
        )

    if settings.color.automatic_range:
        minimum = float(np.min(valid_values))
        maximum = float(np.max(valid_values))
    else:
        minimum = settings.color.minimum
        maximum = settings.color.maximum

        if (
            minimum is None
            or maximum is None
        ):
            raise ValueError(
                "Manual color limits require minimum and maximum"
            )

        minimum = float(minimum)
        maximum = float(maximum)

    if minimum == maximum:
        padding = max(
            abs(minimum) * 0.01,
            1e-12,
        )

        minimum -= padding
        maximum += padding

    if minimum > maximum:
        minimum, maximum = (
            maximum,
            minimum,
        )

    return minimum, maximum


def _get_colormap(settings: PlotSettings):
    """Create the active built-in or custom colormap."""
    if (
        settings.color.palette_source
        == "custom"
    ):
        colors = list(
            settings.color.custom_colors
        )

        if len(colors) == 2:
            positions = [0.0, 1.0]
        elif len(colors) == 3:
            positions = [
                0.0,
                settings.color.middle_color_position,
                1.0,
            ]
        else:
            raise ValueError(
                "Custom palette must contain two or three colors"
            )

        cmap = create_custom_colormap(
            colors=colors,
            positions=positions,
            reverse=settings.color.reverse,
        )
    else:
        cmap = get_builtin_colormap(
            settings.color.palette_name,
            settings.color.reverse,
        )

    return apply_no_peak_color(
        cmap,
        settings.color.no_peak_color,
    )


def draw_outer_frame(axes, frame_settings) -> None:
    """Draw only the outer frame around the complete heat map."""
    for spine in axes.spines.values():
        spine.set_visible(
            frame_settings.visible
        )
        spine.set_color(frame_settings.color)
        spine.set_linewidth(
            frame_settings.width
        )
        spine.set_linestyle(
            frame_settings.style
        )
        spine.set_alpha(
            frame_settings.opacity
        )


def _annotation_color(
    value,
    minimum,
    maximum,
    settings,
):
    """Return automatic or user-selected annotation color."""
    if (
        settings.text_color_mode
        != "automatic"
    ):
        return settings.text_color

    fraction = (value - minimum) / (
        maximum - minimum
    )

    return (
        "white"
        if fraction < 0.45
        else "black"
    )


def draw_cell_values(
    axes,
    values,
    mask,
    annotation_settings,
    minimum,
    maximum,
    extent,
):
    """Draw valid cell values using physical map coordinates."""
    if not annotation_settings.visible:
        return

    x_min, x_max, y_min, y_max = extent

    rows, columns = values.shape

    pixel_width = (
        (x_max - x_min) / columns
    )

    pixel_height = (
        (y_max - y_min) / rows
    )

    x_positions = (
        x_min
        + (np.arange(columns) + 0.5)
        * pixel_width
    )

    y_positions = (
        y_min
        + (np.arange(rows) + 0.5)
        * pixel_height
    )

    valid_rows, valid_columns = np.where(
        ~mask
    )

    for row, column in zip(
        valid_rows,
        valid_columns,
    ):
        value = values[row, column]

        if not np.isfinite(value):
            continue

        text = (
            f"{value:.{annotation_settings.decimal_places}f}"
        )

        axes.text(
            x_positions[column],
            y_positions[row],
            text,
            ha="center",
            va="center",
            fontsize=annotation_settings.text_size,
            color=_annotation_color(
                value,
                minimum,
                maximum,
                annotation_settings,
            ),
            fontweight=annotation_settings.text_weight,
            clip_on=True,
        )


def render_heatmap(
    axes,
    application_dataset: ApplicationDataset,
    plot_settings: PlotSettings,
):
    """Render the selected fitted parameter as a heat map."""
    fit_map = get_selected_fit_result_map(
        application_dataset,
        plot_settings,
    )

    values = get_parameter_array(
        fit_map,
        plot_settings.quantity,
    )

    user_mask = get_user_mask(
        application_dataset
    )

    no_peak_mask = (
        create_no_peak_mask(
            fit_map,
            user_mask,
        )
        | ~np.isfinite(values)
    )

    masked_values = np.ma.array(
        values,
        mask=no_peak_mask,
    )

    minimum, maximum = (
        calculate_color_limits(
            values[~no_peak_mask],
            plot_settings,
        )
    )

    cmap = _get_colormap(plot_settings)

    norm = create_normalization(
        minimum,
        maximum,
    )

    axes.clear()

    metadata = (
        application_dataset
        .spectral_dataset
        .metadata
    )

    extent = metadata.scan_extent

    if (
        metadata.size_x <= 0
        or metadata.size_y <= 0
    ):
        raise ValueError(
            "Map dimensions must be positive"
        )

    pixel_box_aspect = (
        metadata.size_y / metadata.size_x
    )

    axes.set_box_aspect(pixel_box_aspect)

    image = axes.imshow(
        masked_values,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )

    draw_outer_frame(
        axes,
        plot_settings.frame,
    )

    draw_cell_values(
        axes,
        values,
        no_peak_mask,
        plot_settings.annotation,
        minimum,
        maximum,
        extent,
    )

    if (
        plot_settings.spatial_mode
        == "micron_axes"
    ):
        apply_axis_label_style(
            axes,
            plot_settings.text,
        )
        apply_tick_style(
            axes,
            plot_settings.text,
        )
    else:
        axes.set_xlabel("")
        axes.set_ylabel("")
        axes.set_xticks([])
        axes.set_yticks([])

    apply_title_style(
        axes,
        plot_settings.text,
    )

    return image