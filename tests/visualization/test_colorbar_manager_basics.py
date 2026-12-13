# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Colour-bar placement, removal and tick-label sides."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectramap.visualization.colorbar_manager import (
    _calculate_colorbar_box,
    remove_colorbar,
    set_colorbar_position,
    set_tick_label_side,
)


@pytest.fixture
def figure_axes():
    figure = plt.figure()
    axes = figure.add_axes([0.1, 0.1, 0.6, 0.8])
    axes.imshow(np.arange(9.0).reshape(3, 3), aspect="auto")
    yield figure, axes
    plt.close(figure)


def make_colorbar(figure_axes, orientation="vertical"):
    figure, axes = figure_axes
    box = [0.8, 0.1, 0.04, 0.8] if orientation == "vertical" else [0.1, 0.02, 0.6, 0.04]
    colorbar_axes = figure.add_axes(box)
    return figure.colorbar(axes.images[0], cax=colorbar_axes, orientation=orientation)


class TestBox:
    @pytest.mark.parametrize("position, expected", [
        ("right", [0.74, 0.1, 0.035, 0.8]),
        ("LEFT", [0.1 - 0.04 - 0.035, 0.1, 0.035, 0.8]),
        ("top", [0.1, 0.94, 0.6, 0.035]),
        ("bottom", [0.1, 0.1 - 0.04 - 0.035, 0.6, 0.035]),
    ])
    def test_each_side(self, figure_axes, position, expected):
        assert _calculate_colorbar_box(figure_axes[1], position) == pytest.approx(expected)

    def test_gap_and_thickness_are_adjustable(self, figure_axes):
        assert _calculate_colorbar_box(figure_axes[1], "right", gap=0.1, thickness=0.05) == pytest.approx([0.8, 0.1, 0.05, 0.8])

    def test_a_fixed_aspect_ratio_changes_the_map_box(self, figure_axes):
        figure, axes = figure_axes
        axes.set_xlim(0.0, 10.0)
        axes.set_ylim(0.0, 1.0)
        axes.set_aspect("equal")

        box = _calculate_colorbar_box(axes, "right")

        actual = axes.get_position()
        assert box == pytest.approx([actual.x1 + 0.04, actual.y0, 0.035, actual.height])
        assert actual.height < 0.8 and actual.width == pytest.approx(0.6)

    def test_an_unknown_position(self, figure_axes):
        with pytest.raises(ValueError, match="left, right, top, or bottom"):
            _calculate_colorbar_box(figure_axes[1], "middle")


class TestRemovalAndPosition:
    def test_removing_a_colour_bar_takes_its_axes_away(self, figure_axes):
        figure, _ = figure_axes
        colorbar = make_colorbar(figure_axes)
        colorbar_axes = colorbar.ax

        remove_colorbar(colorbar)

        assert colorbar_axes not in figure.axes and colorbar._raman_colorbar_axes is None

    def test_removing_twice_or_removing_nothing_is_harmless(self, figure_axes):
        colorbar = make_colorbar(figure_axes)

        remove_colorbar(colorbar)
        remove_colorbar(colorbar)
        remove_colorbar(None)

    def test_the_position_is_stored_in_lower_case(self, figure_axes):
        colorbar = make_colorbar(figure_axes)

        assert set_colorbar_position(colorbar, "TOP") is colorbar and colorbar._raman_colorbar_position == "top"

    def test_nothing_to_position_and_bad_positions(self, figure_axes):
        assert set_colorbar_position(None, "left") is None
        with pytest.raises(ValueError, match="left, right, top, or bottom"):
            set_colorbar_position(make_colorbar(figure_axes), "centre")


class TestTickLabelSide:
    @pytest.mark.parametrize("side, left, right", [("same", False, True), ("Opposite", True, False), ("both", True, True), ("hidden", False, False)])
    def test_vertical_bars(self, figure_axes, side, left, right):
        colorbar = make_colorbar(figure_axes, "vertical")

        set_tick_label_side(colorbar, side)

        params = colorbar.ax.yaxis.get_tick_params()
        assert (params["labelleft"], params["labelright"]) == (left, right)

    @pytest.mark.parametrize("side, bottom, top", [("same", True, False), ("opposite", False, True), ("both", True, True), ("hidden", False, False)])
    def test_horizontal_bars(self, figure_axes, side, bottom, top):
        colorbar = make_colorbar(figure_axes, "horizontal")

        set_tick_label_side(colorbar, side)

        tick = colorbar.ax.xaxis.get_major_ticks()[0]
        assert (tick.label1.get_visible(), tick.label2.get_visible()) == (bottom, top)

    def test_an_unknown_side_changes_nothing(self, figure_axes):
        colorbar = make_colorbar(figure_axes)
        before = dict(colorbar.ax.yaxis.get_tick_params())

        set_tick_label_side(colorbar, "diagonal")

        assert colorbar.ax.yaxis.get_tick_params() == before

    def test_no_colour_bar(self):
        assert set_tick_label_side(None, "same") is None
