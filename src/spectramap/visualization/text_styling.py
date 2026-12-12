# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

def apply_title_style(axes, settings):
    """Apply title text, visibility, font, color, weight, and alignment."""
    alignment = str(settings.title_alignment).lower()

    if alignment not in {"left", "center", "right"}:
        alignment = "center"

    for location in ("left", "center", "right"):
        axes.set_title("", loc=location)

    title = axes.set_title(settings.title_text, loc=alignment)
    title.set_visible(settings.title_visible)
    title.set_fontsize(settings.title_size)
    title.set_color(settings.title_color)
    title.set_fontweight(settings.title_weight)
    return title


def apply_axis_label_style(axes, settings):
    """Apply X/Y label text and typography."""
    axes.set_xlabel(settings.x_label if settings.show_x_axis else "")
    axes.set_ylabel(settings.y_label if settings.show_y_axis else "")
    for label in (axes.xaxis.label, axes.yaxis.label):
        label.set_fontsize(settings.axis_label_size)
        label.set_color(settings.axis_label_color)
        label.set_fontweight(settings.axis_label_weight)
    return axes.xaxis.label, axes.yaxis.label


def apply_tick_style(axes, settings):
    """Apply tick visibility, size, color, and weight."""
    axes.tick_params(
        labelsize=settings.tick_label_size,
        colors=settings.tick_label_color,
        bottom=settings.show_ticks,
        left=settings.show_ticks,
        labelbottom=settings.show_tick_labels and settings.show_x_axis,
        labelleft=settings.show_tick_labels and settings.show_y_axis,
    )
    for label in axes.get_xticklabels() + axes.get_yticklabels():
        label.set_fontweight(settings.tick_label_weight)
    return axes


def apply_annotation_style(text_object, settings):
    """Apply font settings to one cell-value annotation."""
    text_object.set_fontsize(settings.text_size)
    text_object.set_fontweight(settings.text_weight)
    if settings.text_color_mode != "automatic":
        text_object.set_color(settings.text_color)
    return text_object