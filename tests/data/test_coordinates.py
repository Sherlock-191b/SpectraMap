# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Pixel coordinate grids built from the header."""

import numpy as np
import pytest

from spectramap.data.coordinates import (
    calculate_pixel_spacing,
    calculate_plot_extent,
    create_absolute_coordinates,
    create_relative_coordinates,
)


def test_relative_grids_have_one_value_per_pixel(metadata):
    x_grid, y_grid = create_relative_coordinates(metadata)

    assert x_grid.shape == y_grid.shape == (3, 4)


def test_relative_x_values_are_pixel_centres(metadata):
    x_grid, _ = create_relative_coordinates(metadata)

    assert x_grid[0] == pytest.approx([1.0, 3.0, 5.0, 7.0])
    assert np.all(x_grid == x_grid[0])


def test_relative_y_steps_by_one_pixel_pitch(metadata):
    _, y_grid = create_relative_coordinates(metadata)

    assert abs(y_grid[0, 0]) == pytest.approx(0.25)
    assert np.abs(np.diff(y_grid[:, 0])) == pytest.approx([0.5, 0.5])
    assert np.all(y_grid == y_grid[:, [0]])


def test_absolute_x_adds_the_scan_origin(metadata):
    x_grid, y_grid = create_absolute_coordinates(metadata)

    assert x_grid[0] == pytest.approx([11.0, 13.0, 15.0, 17.0])
    assert y_grid.shape == (3, 4)
    assert np.abs(np.diff(y_grid[:, 0])) == pytest.approx([0.5, 0.5])


def test_absolute_y_stays_near_the_scan_origin(metadata):
    _, y_grid = create_absolute_coordinates(metadata)

    assert np.all(np.abs(y_grid - 20.0) < 1.5)


def test_plot_extent_spans_the_scan(metadata):
    extent = calculate_plot_extent(metadata)

    assert len(extent) == 4
    assert extent[:2] == pytest.approx((0.0, 8.0))
    assert abs(extent[3] - extent[2]) == pytest.approx(1.5)


def test_pixel_spacing(metadata):
    assert calculate_pixel_spacing(metadata) == pytest.approx((2.0, 0.5))
