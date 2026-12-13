# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Applying title, label, tick and annotation styles to Matplotlib objects."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from spectramap.visualization.text_styling import (
    apply_annotation_style,
    apply_axis_label_style,
    apply_tick_style,
    apply_title_style,
)


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


def settings(**overrides):
    values = dict(
        title_text="Map", title_alignment="center", title_visible=True, title_size=14, title_color="red", title_weight="bold",
        x_label="X (um)", y_label="Y (um)", show_x_axis=True, show_y_axis=True, axis_label_size=11, axis_label_color="blue",
        axis_label_weight="bold", tick_label_size=9, tick_label_color="green", tick_label_weight="bold", show_ticks=True,
        show_tick_labels=True, text_size=8, text_weight="bold", text_color_mode="custom", text_color="purple")
    values.update(overrides)
    return SimpleNamespace(**values)


class TestTitle:
    def test_text_font_and_colour(self, axes):
        title = apply_title_style(axes, settings())

        assert axes.get_title() == "Map" and title.get_fontsize() == 14 and title.get_color() == "red"
        assert title.get_fontweight() == "bold" and title.get_visible()

    @pytest.mark.parametrize("alignment, location", [("left", "left"), ("RIGHT", "right"), ("Center", "center"), ("sideways", "center")])
    def test_alignment(self, axes, alignment, location):
        apply_title_style(axes, settings(title_alignment=alignment))

        assert axes.get_title(loc=location) == "Map"
        assert [axes.get_title(loc=other) for other in ("left", "center", "right") if other != location] == ["", ""]

    def test_a_title_in_another_place_is_cleared(self, axes):
        axes.set_title("Old", loc="left")

        apply_title_style(axes, settings(title_alignment="right"))

        assert axes.get_title(loc="left") == "" and axes.get_title(loc="right") == "Map"

    def test_the_title_can_be_hidden(self, axes):
        assert apply_title_style(axes, settings(title_visible=False)).get_visible() is False


class TestAxisLabels:
    def test_text_and_typography(self, axes):
        x_label, y_label = apply_axis_label_style(axes, settings())

        assert (x_label.get_text(), y_label.get_text()) == ("X (um)", "Y (um)")
        for label in (x_label, y_label):
            assert label.get_fontsize() == 11 and label.get_color() == "blue" and label.get_fontweight() == "bold"

    def test_hidden_axes_lose_their_label(self, axes):
        x_label, y_label = apply_axis_label_style(axes, settings(show_x_axis=False))

        assert x_label.get_text() == "" and y_label.get_text() == "Y (um)"
        assert apply_axis_label_style(axes, settings(show_y_axis=False))[1].get_text() == ""


class TestTicks:
    def test_size_colour_and_weight(self, axes):
        apply_tick_style(axes, settings())
        axes.figure.canvas.draw()

        label = axes.get_xticklabels()[0]
        assert label.get_fontsize() == 9 and label.get_color() == "green" and label.get_fontweight() == "bold"

    def test_ticks_and_labels_can_be_hidden_separately(self, axes):
        apply_tick_style(axes, settings(show_ticks=False))
        assert not axes.xaxis.get_major_ticks()[0].tick1line.get_visible() and not axes.yaxis.get_major_ticks()[0].tick1line.get_visible()
        assert axes.xaxis.get_major_ticks()[0].label1.get_visible()

        apply_tick_style(axes, settings(show_tick_labels=False))
        assert not axes.xaxis.get_major_ticks()[0].label1.get_visible() and not axes.yaxis.get_major_ticks()[0].label1.get_visible()

    def test_a_hidden_axis_hides_its_tick_labels(self, axes):
        apply_tick_style(axes, settings(show_x_axis=False))

        assert not axes.xaxis.get_major_ticks()[0].label1.get_visible() and axes.yaxis.get_major_ticks()[0].label1.get_visible()

    def test_the_axes_are_returned(self, axes):
        assert apply_tick_style(axes, settings()) is axes


class TestAnnotations:
    def test_font_and_custom_colour(self, axes):
        text = axes.text(0, 0, "1.5")

        assert apply_annotation_style(text, settings()) is text
        assert text.get_fontsize() == 8 and text.get_fontweight() == "bold" and text.get_color() == "purple"

    def test_automatic_colour_leaves_the_colour_alone(self, axes):
        text = axes.text(0, 0, "1.5", color="orange")

        apply_annotation_style(text, settings(text_color_mode="automatic"))

        assert text.get_color() == "orange" and text.get_fontsize() == 8
