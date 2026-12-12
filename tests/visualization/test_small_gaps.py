# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Remaining small branches in the visualization package."""

import pytest

from spectramap.visualization.colorbar_manager import remove_colorbar
from spectramap.visualization.plot_settings import PlotSettings, default_plot_settings


class SlottedColorbar:
    """A colour bar that refuses new attributes."""

    __slots__ = ("removed",)

    def __init__(self):
        self.removed = False

    def remove(self):
        self.removed = True


class FailingColorbar:
    def __init__(self, error):
        self.error = error

    def remove(self):
        raise self.error


class TestRemoveColorbar:
    def test_a_colour_bar_that_cannot_store_the_marker_is_still_removed(self):
        colorbar = SlottedColorbar()

        remove_colorbar(colorbar)

        assert colorbar.removed is True

    @pytest.mark.parametrize("error", [AttributeError("x"), KeyError("x"), ValueError("x")])
    def test_expected_removal_errors_are_swallowed(self, error):
        colorbar = FailingColorbar(error)

        remove_colorbar(colorbar)

        assert colorbar._raman_colorbar_axes is None

    def test_unexpected_errors_are_not_hidden(self):
        with pytest.raises(RuntimeError):
            remove_colorbar(FailingColorbar(RuntimeError("bug")))


class TestDefaultPlotSettings:
    def test_a_new_default_object_each_time(self):
        first, second = default_plot_settings(), default_plot_settings()

        assert isinstance(first, PlotSettings) and first is not second
        assert (first.rotation_quarter_turns, first.flip_horizontal, first.flip_vertical) == (0, False, False)

    @pytest.mark.parametrize("group", ["color", "frame", "annotation", "text"])
    def test_the_nested_settings_are_not_shared(self, group):
        first, second = default_plot_settings(), default_plot_settings()

        assert getattr(first, group) is not getattr(second, group)
