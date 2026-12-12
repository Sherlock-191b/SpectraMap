# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Structural checks run before a 2D dataset is accepted."""

from dataclasses import replace

import numpy as np
import pytest

from spectramap.data.data_validator import (
    validate_dataset,
    validate_header,
    validate_x_axis,
    validate_y_data,
)


@pytest.fixture
def good_x():
    return np.linspace(100.0, 500.0, 5)


@pytest.fixture
def good_y():
    return np.arange(60, dtype=float)


class TestValidateHeader:
    def test_valid_metadata(self, metadata):
        assert validate_header(metadata).valid

    @pytest.mark.parametrize("field", ["size_x", "size_y", "size_graph"])
    def test_zero_size_is_invalid(self, metadata, field):
        assert not validate_header(replace(metadata, **{field: 0})).valid

    @pytest.mark.parametrize("field", ["scan_width", "scan_height"])
    def test_negative_scan_size_is_invalid(self, metadata, field):
        assert not validate_header(replace(metadata, **{field: -1.0})).valid


class TestValidateDataset:
    def test_good_dataset(self, metadata, good_x, good_y):
        report = validate_dataset(metadata, good_x, good_y)

        assert report.is_valid
        assert report.errors == []
        assert report.dimensions_compatible

    def test_decreasing_x_axis_is_allowed(self, metadata, good_x, good_y):
        assert validate_dataset(metadata, good_x[::-1], good_y).is_valid

    def test_wrong_x_length(self, metadata, good_y):
        report = validate_dataset(metadata, np.arange(4.0), good_y)

        assert not report.is_valid
        assert not report.x_length_valid
        assert not report.dimensions_compatible

    def test_wrong_y_length(self, metadata, good_x):
        report = validate_dataset(metadata, good_x, np.zeros(59))

        assert not report.is_valid
        assert not report.y_length_valid
        assert not report.dimensions_compatible

    def test_x_axis_must_be_strictly_monotonic(self, metadata, good_y):
        report = validate_dataset(metadata, [1.0, 3.0, 2.0, 4.0, 5.0], good_y)

        assert not report.is_valid
        assert not report.x_monotonic

    def test_repeated_x_value_is_not_strictly_monotonic(self, metadata, good_y):
        report = validate_dataset(metadata, [1.0, 2.0, 2.0, 3.0, 4.0], good_y)

        assert not report.x_monotonic

    def test_nan_in_y_data(self, metadata, good_x, good_y):
        good_y[10] = np.nan

        assert not validate_dataset(metadata, good_x, good_y).is_valid

    def test_infinity_in_x_axis(self, metadata, good_y):
        x_axis = np.array([1.0, 2.0, np.inf, 4.0, 5.0])

        assert not validate_dataset(metadata, x_axis, good_y).is_valid

    def test_every_error_has_a_message(self, metadata):
        report = validate_dataset(metadata, np.arange(4.0), np.zeros(59))

        assert len(report.errors) >= 2
        assert all(isinstance(message, str) and message for message in report.errors)


class TestSingleChecks:
    def test_x_axis_items_report_each_check(self, metadata, good_x):
        items = validate_x_axis(good_x, metadata)

        assert items and all(item.valid for item in items)

    def test_two_dimensional_x_axis_is_rejected(self, metadata):
        items = validate_x_axis(np.zeros((5, 1)), metadata)

        assert not all(item.valid for item in items)

    def test_y_items_report_each_check(self, metadata, good_y):
        items = validate_y_data(good_y, metadata)

        assert items and all(item.valid for item in items)
