# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Conversion between map coordinates, cells and stage positions for the overlay picker."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.gui import heatmap_overlay_adapter as module
from spectramap.gui.heatmap_overlay_adapter import HeatmapOverlayAdapter


class Orientation:
    """A 2 x 3 map shown unchanged, or with its columns mirrored."""

    def __init__(self, mirrored=False):
        self.mirrored = mirrored

    def display_axes(self, geometry):
        return SimpleNamespace(horizontal_start=0.0, horizontal_end=3.0, vertical_start=0.0, vertical_end=2.0)

    def display_shape(self, size_y, size_x):
        return size_y, size_x

    def display_to_data(self, size_y, size_x, row, column):
        return (row, size_x - 1 - column) if self.mirrored else (row, column)

    def data_to_display(self, size_y, size_x, row, column):
        return (row, size_x - 1 - column) if self.mirrored else (row, column)

    def apply(self, array):
        return array[:, ::-1] if self.mirrored else array


def make_adapter(mirrored=False):
    geometry = SimpleNamespace(size_y=2, size_x=3, pixel_center=lambda row, column: (10.0 + column, 20.0 + row))
    canvas = SimpleNamespace(
        geometry=geometry,
        orientation=Orientation(mirrored),
        plot_settings=SimpleNamespace(),
        application_dataset="dataset",
    )

    return HeatmapOverlayAdapter(canvas), canvas


class TestPixelAt:
    @pytest.mark.parametrize("x, y, cell", [
        (0.5, 0.5, (0, 0)),
        (1.5, 0.5, (0, 1)),
        (2.9, 1.9, (1, 2)),
        (0.0, 0.0, (0, 0)),
        (3.0, 2.0, (1, 2)),
    ])
    def test_a_point_inside_the_map_gives_its_cell(self, x, y, cell):
        assert make_adapter()[0].pixel_at(x, y) == cell

    @pytest.mark.parametrize("x, y", [(-0.1, 0.5), (3.1, 0.5), (0.5, -0.1), (0.5, 2.1)])
    def test_a_point_outside_the_map_gives_nothing(self, x, y):
        assert make_adapter()[0].pixel_at(x, y) is None

    def test_the_display_orientation_is_translated_back_to_the_data(self):
        assert make_adapter(mirrored=True)[0].pixel_at(0.5, 0.5) == (0, 2)


class TestPositions:
    def test_the_centre_of_a_cell_on_the_axes(self):
        adapter = make_adapter()[0]

        assert adapter.position_of(0, 0) == (0.5, 0.5)
        assert adapter.position_of(1, 2) == (2.5, 1.5)

    def test_positions_respect_the_orientation(self):
        assert make_adapter(mirrored=True)[0].position_of(0, 0) == (2.5, 0.5)

    def test_positions_and_pixels_agree(self):
        adapter = make_adapter(mirrored=True)[0]

        for row in range(2):
            for column in range(3):
                assert adapter.pixel_at(*adapter.position_of(row, column)) == (row, column)

    def test_the_stage_position_comes_from_the_geometry(self):
        assert make_adapter()[0].physical_position(1, 2) == (12.0, 21.0)


class TestPixelsOnLine:
    def test_a_line_along_a_row_lists_the_pixels_in_order_with_their_stage_positions(self):
        pixels = make_adapter()[0].pixels_on_line(0.5, 0.5, 2.5, 0.5)

        assert pixels == [(0, 0, 10.0, 20.0), (0, 1, 11.0, 20.0), (0, 2, 12.0, 20.0)]

    def test_mirrored_maps_report_the_data_columns(self):
        pixels = make_adapter(mirrored=True)[0].pixels_on_line(0.5, 0.5, 2.5, 0.5)

        assert [(row, column) for row, column, _, _ in pixels] == [(0, 2), (0, 1), (0, 0)]

    def test_a_line_outside_the_map_has_no_pixels(self):
        assert make_adapter()[0].pixels_on_line(5.0, 5.0, 8.0, 5.0) == []


class TestDrawMap:
    def test_the_current_view_is_given_to_the_renderer(self, monkeypatch):
        calls = []
        monkeypatch.setattr(module, "render_heatmap", lambda *args: calls.append(args))
        adapter, canvas = make_adapter()

        adapter.draw_map("axes")

        assert calls == [("axes", "dataset", canvas.plot_settings)]
        assert canvas.plot_settings.orientation is canvas.orientation
        assert canvas.plot_settings.geometry is canvas.geometry
