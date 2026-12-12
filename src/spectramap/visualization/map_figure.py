# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heat-map figures without the graphical interface."""

from __future__ import annotations

from matplotlib.figure import Figure

from .colorbar_manager import create_colorbar
from .heatmap_renderer import render_heatmap
from .plot_settings import default_plot_settings
from .quantity_labels import quantity_heading, quantity_label, quantity_unit
from .scalebar_manager import draw_scalebar

FIGURE_SIZE = (7.0, 6.0)
MAP_AXES_BOX = [0.12, 0.12, 0.70, 0.76]


def make_heatmap_figure(
    application_dataset,
    quantity: str = "peak_position",
    *,
    peak_index: int = 0,
    settings=None,
    figure_size=FIGURE_SIZE,
) -> Figure:
    """Draw one fitted property of a map the way the heat-map window does.

    Without settings, the defaults are used with the quantity's name as the
    title and its name and unit as the colour-bar heading. Settings that are
    passed in are used as they are, except for the quantity and the peak.
    """
    metadata = application_dataset.spectral_dataset.metadata

    if settings is None:
        settings = default_plot_settings()
        settings.text.title_text = quantity_label(quantity)
        settings.colorbar.heading = quantity_heading(quantity, metadata)

    settings.quantity = quantity
    settings.selected_peak_index = peak_index

    figure = Figure(figsize=figure_size, layout=None)
    axes = figure.add_axes(MAP_AXES_BOX)

    image = render_heatmap(axes, application_dataset, settings)

    if image is not None and settings.colorbar.visible:
        create_colorbar(
            figure=figure,
            axes=axes,
            image_artist=image,
            colorbar_settings=settings.colorbar,
            quantity_name=quantity,
            quantity_unit=quantity_unit(quantity, metadata),
        )

    if image is not None and settings.scalebar.visible:
        draw_scalebar(axes, metadata, settings.scalebar)

    return figure
