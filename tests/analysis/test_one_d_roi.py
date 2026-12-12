# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Region-of-interest helpers for 1D spectra."""

import numpy as np
import pytest

from spectramap.analysis.one_d_roi import (
    ROIValidationResult,
    create_roi_mask,
    extract_roi,
    full_dataset_roi,
    normalize_roi,
    validate_roi,
)
from spectramap.core.one_d_data_models import ROISelection

X = np.arange(0.0, 11.0)
Y = X ** 2


def active(start, end):
    return ROISelection(start=start, end=end, active=True)


def inactive():
    return ROISelection(start=3.0, end=6.0, active=False)


class TestNormalizeAndMask:
    def test_bounds_are_put_in_order(self):
        assert normalize_roi(5, 2) == (2.0, 5.0)
        assert normalize_roi(2, 5) == (2.0, 5.0)
        assert normalize_roi(3, 3) == (3.0, 3.0)

    def test_strings_and_integers_become_floats(self):
        low, high = normalize_roi("1.5", 4)

        assert (low, high) == (1.5, 4.0) and isinstance(low, float)

    def test_the_mask_is_inclusive(self):
        assert create_roi_mask(X, 3, 6).nonzero()[0].tolist() == [3, 4, 5, 6]

    def test_reversed_bounds_give_the_same_mask(self):
        assert create_roi_mask(X, 6, 3).tolist() == create_roi_mask(X, 3, 6).tolist()

    def test_a_roi_outside_the_data_selects_nothing(self):
        assert not create_roi_mask(X, 50, 60).any()

    def test_multidimensional_input_is_flattened(self):
        assert create_roi_mask(X.reshape(1, -1), 3, 6).shape == (11,)

    def test_empty_input(self):
        assert create_roi_mask([], 0, 1).size == 0

    def test_a_single_point_roi(self):
        assert create_roi_mask(X, 4.0, 4.0).sum() == 1


class TestExtractRoi:
    def test_returns_the_points_inside(self):
        x, y = extract_roi(X, Y, active(3, 6))

        assert x.tolist() == [3.0, 4.0, 5.0, 6.0]
        assert y.tolist() == [9.0, 16.0, 25.0, 36.0]

    def test_an_inactive_roi_returns_everything(self):
        x, y = extract_roi(X, Y, inactive())

        assert x.tolist() == X.tolist() and y.tolist() == Y.tolist()

    def test_a_reversed_roi_works(self):
        assert extract_roi(X, Y, active(6, 3))[0].tolist() == [3.0, 4.0, 5.0, 6.0]

    def test_the_original_order_is_kept(self):
        x, y = extract_roi(X[::-1], Y[::-1], active(3, 6))

        assert x.tolist() == [6.0, 5.0, 4.0, 3.0]
        assert y.tolist() == [36.0, 25.0, 16.0, 9.0]

    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            extract_roi(X, Y[:-1], active(3, 6))

    def test_nothing_inside(self):
        x, y = extract_roi(X, Y, active(50, 60))

        assert x.size == 0 and y.size == 0

    def test_results_are_float_arrays(self):
        x, y = extract_roi([1, 2, 3], [4, 5, 6], active(1, 2))

        assert x.dtype == y.dtype == float


class TestValidateRoi:
    def test_an_empty_dataset(self):
        result = validate_roi(active(1, 2), [])

        assert not result.valid and result.point_count == 0
        assert "dataset is empty" in result.message

    def test_an_inactive_roi_is_valid_and_uses_everything(self):
        result = validate_roi(inactive(), X)

        assert result.valid and result.point_count == X.size
        assert "inactive" in result.message
        assert result.start is None and result.end is None

    def test_enough_points(self):
        result = validate_roi(active(3, 6), X)

        assert result.valid and result.point_count == 4
        assert result.message == "ROI contains 4 data points"
        assert (result.start, result.end) == (3.0, 6.0)

    def test_too_few_points(self):
        result = validate_roi(active(3, 4), X)

        assert not result.valid and result.point_count == 2
        assert result.message == "ROI contains only 2 data points; at least 3 are required"

    def test_the_minimum_can_be_changed(self):
        assert validate_roi(active(3, 4), X, minimum_points=2).valid
        assert not validate_roi(active(3, 6), X, minimum_points=5).valid

    def test_exactly_the_minimum_is_enough(self):
        assert validate_roi(active(3, 5), X, minimum_points=3).valid

    def test_a_reversed_roi_is_normalised(self):
        result = validate_roi(active(6, 3), X)

        assert (result.start, result.end) == (3.0, 6.0) and result.point_count == 4

    def test_a_roi_outside_the_data(self):
        result = validate_roi(active(50, 60), X)

        assert not result.valid and result.point_count == 0

    def test_the_result_object_defaults(self):
        result = ROIValidationResult(valid=True, message="ok", point_count=3)

        assert result.start is None and result.end is None


class TestFullDatasetRoi:
    def test_spans_the_whole_axis(self):
        roi = full_dataset_roi(X)

        assert roi.active and (roi.start, roi.end) == (0.0, 10.0)

    def test_order_of_the_data_does_not_matter(self):
        roi = full_dataset_roi([5.0, 1.0, 9.0, 3.0])

        assert (roi.start, roi.end) == (1.0, 9.0)

    def test_it_keeps_every_point(self):
        x, y = extract_roi(X, Y, full_dataset_roi(X))

        assert x.size == X.size and validate_roi(full_dataset_roi(X), X).point_count == X.size

    def test_an_empty_axis(self):
        with pytest.raises(ValueError, match="empty X array"):
            full_dataset_roi([])
