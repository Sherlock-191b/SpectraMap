# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Colour-bar creation, headings and tick formatting."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FormatStrFormatter, MaxNLocator

from spectramap.visualization.colorbar_manager import (
    create_colorbar,
    set_colorbar_heading,
    set_colorbar_ticks,
)


def bar_settings(**overrides):
    values = dict(
        visible=True, position="right", distance_from_map=4.0, heading="", heading_color="navy", heading_size=11,
        heading_weight="bold", heading_rotation="auto", tick_label_side="same", tick_mode="automatic", major_tick_count=6,
        tick_values=None, minor_tick_count=0, decimal_places=2, tick_length=5.0, tick_width=1.5, tick_color="red",
        tick_label_size=9, tick_label_color="green", tick_label_weight="bold", tick_direction="in", outline_visible=True,
        outline_color="purple", outline_width=2.0)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def figure_axes():
    figure = plt.figure()
    axes = figure.add_axes([0.1, 0.1, 0.6, 0.8])
    axes.imshow(np.linspace(0.0, 1000.0, 16).reshape(4, 4), aspect="auto")
    yield figure, axes
    plt.close(figure)


def make_bar(figure_axes, **overrides):
    figure, axes = figure_axes
    return create_colorbar(figure, axes, axes.images[0], bar_settings(**overrides), "Peak position", "1/cm")


class TestCreate:
    def test_a_hidden_colour_bar_is_not_created(self, figure_axes):
        figure, _ = figure_axes
        count = len(figure.axes)

        assert make_bar(figure_axes, visible=False) is None and len(figure.axes) == count

    def test_a_vertical_bar_beside_the_map(self, figure_axes):
        figure, axes = figure_axes

        colorbar = make_bar(figure_axes)

        assert colorbar.orientation == "vertical" and colorbar._raman_colorbar_position == "right"
        assert colorbar._raman_colorbar_axes is colorbar.ax and colorbar.ax in figure.axes
        box = colorbar.ax.get_position()
        assert box.x0 == pytest.approx(0.7 + 0.04) and box.width == pytest.approx(0.035) and box.height == pytest.approx(0.8)

    @pytest.mark.parametrize("position, orientation", [("left", "vertical"), ("TOP", "horizontal"), ("bottom", "horizontal")])
    def test_other_sides(self, figure_axes, position, orientation):
        colorbar = make_bar(figure_axes, position=position)

        assert colorbar.orientation == orientation and colorbar._raman_colorbar_position == position.lower()

    def test_an_unknown_position_falls_back_to_the_right(self, figure_axes):
        colorbar = make_bar(figure_axes, position="diagonal")

        assert colorbar.orientation == "vertical" and colorbar._raman_colorbar_position == "right"

    @pytest.mark.parametrize("distance, gap", [(4.0, 0.04), (0.0, 0.01), (50.0, 0.20), (10.0, 0.10)])
    def test_the_distance_is_converted_and_limited(self, figure_axes, distance, gap):
        colorbar = make_bar(figure_axes, distance_from_map=distance)

        assert colorbar.ax.get_position().x0 == pytest.approx(0.7 + gap)

    def test_the_default_heading_names_the_quantity_and_unit(self, figure_axes):
        colorbar = make_bar(figure_axes, heading="")

        assert colorbar.ax.yaxis.label.get_text() == "Peak position (1/cm)"

    def test_a_custom_heading_is_used(self, figure_axes):
        assert make_bar(figure_axes, heading="Shift").ax.yaxis.label.get_text() == "Shift"

    def test_the_tick_settings_are_applied(self, figure_axes):
        colorbar = make_bar(figure_axes, tick_label_side="opposite", decimal_places=1)

        params = colorbar.ax.yaxis.get_tick_params()
        assert params["labelleft"] is True and params["labelright"] is False
        assert colorbar.ax.yaxis.get_major_formatter()(12.34) == "12.3"


class TestHeading:
    def colorbar(self, figure_axes, position="right"):
        return make_bar(figure_axes, position=position)

    def test_text_and_font(self, figure_axes):
        colorbar = self.colorbar(figure_axes)

        set_colorbar_heading(colorbar, bar_settings(heading_size=13, heading_color="red", heading_weight="normal"), "New")

        label = colorbar.ax.yaxis.label
        assert (label.get_text(), label.get_fontsize(), label.get_color(), label.get_fontweight()) == ("New", 13, "red", "normal")
        assert colorbar.ax.yaxis.labelpad == 4.0

    def test_the_settings_heading_is_used_when_none_is_given(self, figure_axes):
        colorbar = self.colorbar(figure_axes)

        set_colorbar_heading(colorbar, bar_settings(heading="From settings"))

        assert colorbar.ax.yaxis.label.get_text() == "From settings"

    def test_vertical_rotation(self, figure_axes):
        colorbar = self.colorbar(figure_axes)

        set_colorbar_heading(colorbar, bar_settings(), "A")
        assert colorbar.ax.yaxis.label.get_rotation() == 90

        set_colorbar_heading(colorbar, bar_settings(heading_rotation="270"), "A")
        assert colorbar.ax.yaxis.label.get_rotation() == 270

    def test_horizontal_bars_are_never_rotated(self, figure_axes):
        colorbar = self.colorbar(figure_axes, "top")

        set_colorbar_heading(colorbar, bar_settings(heading_rotation="45"), "A")

        assert colorbar.ax.xaxis.label.get_rotation() == 0 and colorbar.ax.xaxis.label.get_text() == "A"

    def test_no_colour_bar(self):
        assert set_colorbar_heading(None, bar_settings()) is None


class TestTicks:
    def axis(self, colorbar):
        return colorbar.ax.yaxis

    def test_automatic_and_number_modes_limit_the_tick_count(self, figure_axes):
        for mode in ("automatic", "number"):
            colorbar = make_bar(figure_axes, tick_mode=mode, major_tick_count=4)

            locator = self.axis(colorbar).get_major_locator()
            assert isinstance(locator, MaxNLocator) and locator._nbins == 4

    def test_at_least_two_ticks_are_requested(self, figure_axes):
        colorbar = make_bar(figure_axes, major_tick_count=0)

        assert self.axis(colorbar).get_major_locator()._nbins == 2

    def test_explicit_tick_values(self, figure_axes):
        colorbar = make_bar(figure_axes, tick_mode="values", tick_values=[0.0, 500.0, 1000.0])

        locator = self.axis(colorbar).get_major_locator()
        assert isinstance(locator, FixedLocator) and list(locator.locs) == [0.0, 500.0, 1000.0]

    def test_values_mode_without_values_keeps_the_existing_ticks(self, figure_axes):
        default = make_bar(figure_axes, tick_mode="automatic", major_tick_count=6)
        untouched = make_bar(figure_axes, tick_mode="values", tick_values=None)

        assert type(self.axis(untouched).get_major_locator()) is not FixedLocator
        assert untouched.ax.yaxis.get_major_locator() is not default.ax.yaxis.get_major_locator()

    def test_minor_ticks(self, figure_axes):
        with_minor = make_bar(figure_axes, minor_tick_count=4)
        without = make_bar(figure_axes, minor_tick_count=0)

        assert isinstance(self.axis(with_minor).get_minor_locator(), AutoMinorLocator)
        assert not isinstance(self.axis(without).get_minor_locator(), AutoMinorLocator)

    @pytest.mark.parametrize("places, text", [(0, "13"), (1, "12.6"), (3, "12.568")])
    def test_the_number_format(self, figure_axes, places, text):
        colorbar = make_bar(figure_axes, decimal_places=places)

        formatter = self.axis(colorbar).get_major_formatter()
        assert isinstance(formatter, FormatStrFormatter) and formatter(12.5678) == text

    def test_tick_marks_and_labels_are_styled(self, figure_axes):
        colorbar = make_bar(figure_axes)

        params = self.axis(colorbar).get_tick_params(which="major")
        assert (params["length"], params["width"], params["color"], params["labelsize"], params["direction"]) == (
            5.0, 1.5, "red", 9, "in")
        label = self.axis(colorbar).get_ticklabels()[0]
        assert label.get_fontsize() == 9 and label.get_color() == "green" and label.get_fontweight() == "bold"

    def test_the_outline(self, figure_axes):
        shown = make_bar(figure_axes)
        hidden = make_bar(figure_axes, outline_visible=False)

        assert shown.outline.get_visible() and shown.outline.get_edgecolor()[:3] == pytest.approx((0.5, 0.0, 0.5), abs=0.01)
        assert shown.outline.get_linewidth() == 2.0 and hidden.outline.get_visible() is False

    def test_horizontal_bars_use_the_x_axis(self, figure_axes):
        colorbar = make_bar(figure_axes, position="bottom", major_tick_count=3, decimal_places=0)

        assert colorbar.ax.xaxis.get_major_locator()._nbins == 3 and colorbar.ax.xaxis.get_major_formatter()(2.6) == "3"

    def test_no_colour_bar(self):
        assert set_colorbar_ticks(None, bar_settings()) is None
