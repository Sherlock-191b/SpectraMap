# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The region of interest shared by the 1D and 2D workspaces."""

import numpy as np
import pytest

from spectramap.core.errors import DataValidationError
from spectramap.core.roi import ROI, ROISelection, SpectralROI


@pytest.fixture
def x_values():
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0])


class TestBounds:
    def test_new_roi_is_inactive(self):
        roi = ROI()

        assert not roi.active
        assert roi.normalized_bounds() is None

    def test_set_bounds_activates(self):
        roi = ROI()

        roi.set_bounds(2.0, 4.0)

        assert roi.active
        assert roi.normalized_bounds() == (2.0, 4.0)

    def test_bounds_may_be_given_in_either_order(self):
        roi = ROI()

        roi.set_bounds(5.0, 2.0)

        assert (roi.start, roi.end) == (2.0, 5.0)

    def test_limits_clamp_the_bounds(self):
        roi = ROI()

        roi.set_bounds(-10.0, 50.0, limits=(0.0, 20.0))

        assert roi.normalized_bounds() == (0.0, 20.0)

    def test_limits_accept_a_reversed_pair_of_values_inside_them(self):
        roi = ROI()

        roi.set_bounds(15.0, 5.0, limits=(0.0, 20.0))

        assert roi.normalized_bounds() == (5.0, 15.0)

    def test_equal_bounds_are_rejected(self):
        with pytest.raises(DataValidationError):
            ROI().set_bounds(3.0, 3.0)

    def test_range_outside_the_limits_is_rejected(self):
        with pytest.raises(DataValidationError):
            ROI().set_bounds(30.0, 40.0, limits=(0.0, 20.0))

    def test_a_rejected_range_keeps_the_previous_roi(self):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        with pytest.raises(DataValidationError):
            roi.set_bounds(3.0, 3.0)

        assert roi.normalized_bounds() == (2.0, 4.0)

    def test_stored_values_are_floats(self):
        roi = ROI()

        roi.set_bounds(2, 4)

        assert isinstance(roi.start, float) and isinstance(roi.end, float)

    def test_clear(self):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        roi.clear()

        assert (roi.start, roi.end, roi.active) == (None, None, False)

    def test_inactive_roi_ignores_its_stored_values(self):
        assert ROI(start=1.0, end=2.0, active=False).normalized_bounds() is None

    def test_active_roi_with_a_missing_end_has_no_bounds(self):
        assert ROI(start=1.0, end=None, active=True).normalized_bounds() is None

    def test_bounds_are_ordered_even_if_stored_reversed(self):
        assert ROI(start=5.0, end=2.0, active=True).normalized_bounds() == (2.0, 5.0)


class TestMask:
    def test_inactive_roi_keeps_every_point(self, x_values):
        assert ROI().mask(x_values).all()

    def test_edges_are_included(self, x_values):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        assert roi.mask(x_values).tolist() == [False, True, True, True, False]

    def test_contains_is_the_same_as_mask(self, x_values):
        roi = ROI()
        roi.set_bounds(2.5, 4.5)

        assert np.array_equal(roi.contains(x_values), roi.mask(x_values))

    def test_accepts_a_plain_list(self):
        roi = ROI()
        roi.set_bounds(1.5, 2.5)

        mask = roi.mask([1, 2, 3])

        assert isinstance(mask, np.ndarray)
        assert mask.tolist() == [False, True, False]

    def test_works_on_decreasing_axes(self):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        assert roi.mask([5.0, 4.0, 3.0, 2.0, 1.0]).tolist() == [False, True, True, True, False]

    def test_point_count(self, x_values):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        assert roi.point_count(x_values) == 3

    def test_point_count_without_roi_is_everything(self, x_values):
        assert ROI().point_count(x_values) == 5

    def test_has_enough_points_at_the_boundary(self, x_values):
        roi = ROI()
        roi.set_bounds(2.0, 4.0)

        assert roi.has_enough_points(x_values, 3)
        assert not roi.has_enough_points(x_values, 4)

    def test_roi_covering_no_points(self, x_values):
        roi = ROI()
        roi.set_bounds(10.0, 20.0)

        assert roi.point_count(x_values) == 0


def test_older_names_point_to_the_same_class():
    assert ROISelection is ROI
    assert SpectralROI is ROI
