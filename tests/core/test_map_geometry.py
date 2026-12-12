# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Map geometry and display orientation (pure NumPy, no GUI)."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.core.map_geometry import MapGeometry, Orientation

ALL_ORIENTATIONS = [
    Orientation(turns, mirrored)
    for turns in range(4)
    for mirrored in (False, True)
]


def orientation_id(orientation):
    return f"turns{orientation.turns}-mirrored{orientation.mirrored}"


@pytest.fixture
def geometry():
    return MapGeometry(
        size_x=4, size_y=3, pitch_x=2.0, pitch_y=0.5,
        origin_x=10.0, origin_y=20.0, unit="um",
    )


@pytest.fixture
def data_array():
    return np.arange(12).reshape(3, 4)


class TestMapGeometry:
    def test_from_metadata_computes_pitch_from_scan_size(self):
        metadata = SimpleNamespace(
            size_x=4, size_y=3, scan_width=8.0, scan_height=1.5,
            scan_origin_x=10.0, scan_origin_y=20.0, scan_unit="um",
        )

        geometry = MapGeometry.from_metadata(metadata)

        assert geometry.pitch_x == pytest.approx(2.0)
        assert geometry.pitch_y == pytest.approx(0.5)
        assert (geometry.origin_x, geometry.origin_y) == (10.0, 20.0)
        assert geometry.unit == "um"

    def test_pixel_center_x_grows_and_y_falls(self, geometry):
        assert geometry.pixel_center(0, 0) == pytest.approx((11.0, 19.75))
        assert geometry.pixel_center(2, 3) == pytest.approx((17.0, 18.75))

    def test_center_grids_match_pixel_center(self, geometry):
        x_grid, y_grid = geometry.center_grids()

        assert x_grid.shape == y_grid.shape == (3, 4)

        for row in range(3):
            for column in range(4):
                expected = geometry.pixel_center(row, column)
                assert (x_grid[row, column], y_grid[row, column]) == \
                    pytest.approx(expected)

    def test_geometry_is_immutable(self, geometry):
        with pytest.raises(FrozenInstanceError):
            geometry.size_x = 99


class TestOrientationOperations:
    def test_default_is_identity(self, data_array):
        assert Orientation().is_identity
        assert np.array_equal(Orientation().apply(data_array), data_array)

    def test_four_turns_return_to_identity(self):
        orientation = Orientation()

        for _ in range(4):
            orientation = orientation.rotated_clockwise()

        assert orientation.is_identity

    def test_turns_are_normalised_for_identity(self):
        assert Orientation(4, False).is_identity
        assert not Orientation(0, True).is_identity

    def test_one_clockwise_turn_of_a_known_array(self):
        array = np.array([[1, 2], [3, 4]])

        turned = Orientation(turns=1).apply(array)

        assert np.array_equal(turned, [[3, 1], [4, 2]])

    def test_mirror_flips_columns(self):
        array = np.array([[1, 2], [3, 4]])

        assert np.array_equal(Orientation(mirrored=True).apply(array), [[2, 1], [4, 3]])

    @pytest.mark.parametrize("start", ALL_ORIENTATIONS, ids=orientation_id)
    def test_operations_act_on_what_the_user_sees(self, start, data_array):
        shown = start.apply(data_array)

        assert np.array_equal(
            start.rotated_clockwise().apply(data_array), np.rot90(shown, -1)
        )
        assert np.array_equal(
            start.flipped_horizontally().apply(data_array), np.fliplr(shown)
        )
        assert np.array_equal(
            start.flipped_vertically().apply(data_array), np.flipud(shown)
        )

    @pytest.mark.parametrize("start", ALL_ORIENTATIONS, ids=orientation_id)
    def test_flips_undo_themselves(self, start):
        assert start.flipped_horizontally().flipped_horizontally() == start
        assert start.flipped_vertically().flipped_vertically() == start

    def test_apply_keeps_extra_trailing_dimensions(self):
        cube = np.arange(24).reshape(2, 3, 4)

        assert Orientation(turns=1).apply(cube).shape == (3, 2, 4)


class TestOrientationShapes:
    @pytest.mark.parametrize("turns, swapped", [(0, False), (1, True), (2, False), (3, True)])
    def test_swaps_axes_only_on_odd_turns(self, turns, swapped):
        assert Orientation(turns).swaps_axes() is swapped

    def test_display_shape_swaps_rows_and_columns(self):
        assert Orientation(0).display_shape(3, 4) == (3, 4)
        assert Orientation(1).display_shape(3, 4) == (4, 3)

    @pytest.mark.parametrize("orientation", ALL_ORIENTATIONS, ids=orientation_id)
    def test_display_shape_matches_applied_array(self, orientation, data_array):
        assert orientation.apply(data_array).shape == orientation.display_shape(3, 4)


class TestClickMapping:
    @pytest.mark.parametrize("orientation", ALL_ORIENTATIONS, ids=orientation_id)
    def test_display_to_data_finds_the_same_value(self, orientation, data_array):
        shown = orientation.apply(data_array)

        for display_row in range(shown.shape[0]):
            for display_column in range(shown.shape[1]):
                row, column = orientation.display_to_data(
                    3, 4, display_row, display_column
                )
                assert data_array[row, column] == shown[display_row, display_column]

    @pytest.mark.parametrize("orientation", ALL_ORIENTATIONS, ids=orientation_id)
    def test_data_and_display_mapping_are_inverse(self, orientation):
        for row in range(3):
            for column in range(4):
                display = orientation.data_to_display(3, 4, row, column)

                assert orientation.display_to_data(3, 4, *display) == (row, column)


class TestDisplayAxes:
    def test_unrotated_axes_and_extent(self, geometry):
        axes = Orientation().display_axes(geometry)

        assert (axes.horizontal_name, axes.vertical_name) == ("X", "Y")
        assert axes.extent == pytest.approx((10.0, 18.0, 18.5, 20.0))
        assert axes.horizontal_pitch == pytest.approx(2.0)
        assert axes.vertical_pitch == pytest.approx(0.5)

    def test_one_turn_swaps_axis_names_and_pitches(self, geometry):
        axes = Orientation(turns=1).display_axes(geometry)

        assert (axes.horizontal_name, axes.vertical_name) == ("Y", "X")
        assert axes.horizontal_pitch == pytest.approx(0.5)
        assert axes.vertical_pitch == pytest.approx(2.0)

    @pytest.mark.parametrize("orientation", ALL_ORIENTATIONS, ids=orientation_id)
    def test_axis_spans_equal_the_scan_size(self, orientation, geometry):
        axes = orientation.display_axes(geometry)
        scan_x = geometry.size_x * geometry.pitch_x
        scan_y = geometry.size_y * geometry.pitch_y
        horizontal = abs(axes.horizontal_end - axes.horizontal_start)
        vertical = abs(axes.vertical_end - axes.vertical_start)

        if orientation.swaps_axes():
            assert (horizontal, vertical) == pytest.approx((scan_y, scan_x))
        else:
            assert (horizontal, vertical) == pytest.approx((scan_x, scan_y))
