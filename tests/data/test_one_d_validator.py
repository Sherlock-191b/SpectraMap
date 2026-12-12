# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Validation of 1D X-Y data before it becomes a dataset."""

import numpy as np
import pytest

from spectramap.data.one_d_validator import (
    FITTING_POINT_WARNING_LIMIT,
    OneDValidationItem,
    build_one_d_validation_report,
    validate_dataset_name,
    validate_minimum_point_count,
    validate_one_d_dataset,
    validate_x_monotonic,
    validate_xy_arrays,
)


def by_name(items):
    return {item.name: item for item in items}


class TestMinimumPointCount:
    def test_enough_points(self):
        assert validate_minimum_point_count([1, 2, 3, 4, 5]).valid

    def test_single_point_is_too_few(self):
        assert not validate_minimum_point_count([1]).valid

    def test_custom_minimum(self):
        assert not validate_minimum_point_count([1, 2], minimum_points=3).valid
        assert validate_minimum_point_count([1, 2, 3], minimum_points=3).valid

    def test_message_names_the_counts(self):
        message = validate_minimum_point_count([1, 2], 5).message

        assert "2" in message and "5" in message


class TestXMonotonic:
    def test_increasing(self):
        item = validate_x_monotonic([1, 2, 3])

        assert item.valid
        assert "ascending" in item.message

    def test_decreasing(self):
        item = validate_x_monotonic([3, 2, 1])

        assert item.valid
        assert "descending" in item.message

    @pytest.mark.parametrize("values", [
        [1, 3, 2],
        [1, 2, 2, 3],
        [1],
        [],
        [1, np.nan, 3],
        [1, np.inf, 3],
    ])
    def test_invalid_axes(self, values):
        assert not validate_x_monotonic(values).valid


class TestDatasetName:
    @pytest.mark.parametrize("name", ["", "   "])
    def test_empty_name_is_only_a_warning(self, name):
        item = validate_dataset_name(name)

        assert not item.valid
        assert item.severity == "warning"

    def test_normal_name(self):
        assert validate_dataset_name("sample 1").valid


class TestXYArrays:
    def test_good_arrays(self):
        items = validate_xy_arrays([1, 2, 3], [4, 5, 6])

        assert all(item.valid for item in items)

    def test_unequal_lengths(self):
        items = by_name(validate_xy_arrays([1, 2, 3], [4, 5]))

        assert not items["equal_length"].valid
        assert "3" in items["equal_length"].message

    def test_two_dimensional_input(self):
        items = by_name(validate_xy_arrays(np.zeros((3, 2)), [1, 2, 3]))

        assert not items["x_length"].valid

    def test_empty_arrays(self):
        items = by_name(validate_xy_arrays([], []))

        assert not items["x_length"].valid
        assert not items["y_length"].valid

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_values(self, bad):
        items = by_name(validate_xy_arrays([1, 2, 3], [1, bad, 3]))

        assert not items["finite_values"].valid

    def test_text_values(self):
        items = by_name(validate_xy_arrays(["a", "b"], [1, 2]))

        assert not items["finite_values"].valid


class TestBuildReport:
    def test_errors_and_warnings_are_separated(self):
        items = [
            OneDValidationItem("x_length", False, "bad x"),
            OneDValidationItem("dataset_name", False, "no name", severity="warning"),
            OneDValidationItem("y_length", True, "fine"),
        ]

        report = build_one_d_validation_report(items)

        assert report.errors == ["bad x"]
        assert report.warnings == ["no name"]
        assert not report.is_valid
        assert report.items == items

    def test_warnings_alone_do_not_invalidate(self):
        items = [OneDValidationItem("dataset_name", False, "no name", severity="warning")]

        assert build_one_d_validation_report(items).is_valid

    def test_missing_checks_count_as_failed_flags(self):
        report = build_one_d_validation_report([])

        assert report.is_valid
        assert not report.x_length_valid
        assert not report.minimum_point_count_valid


class TestValidateDataset:
    def test_good_dataset(self):
        x = np.linspace(0.0, 10.0, FITTING_POINT_WARNING_LIMIT + 10)

        report = validate_one_d_dataset(x, x**2, "squares")

        assert report.is_valid
        assert report.errors == [] and report.warnings == []
        assert report.x_monotonic and report.minimum_point_count_valid

    def test_few_points_give_a_fitting_warning(self):
        report = validate_one_d_dataset([1, 2, 3, 4], [1, 4, 9, 16], "squares")

        assert report.is_valid
        assert report.warnings

    def test_one_point_is_invalid(self):
        report = validate_one_d_dataset([1], [1], "tiny")

        assert not report.is_valid
        assert not report.minimum_point_count_valid

    def test_unsorted_x_is_a_warning_not_an_error(self):
        report = validate_one_d_dataset([1, 3, 2], [1, 2, 3], "unsorted")

        assert report.is_valid
        assert not report.x_monotonic
        assert report.warnings

    def test_missing_name_is_valid_with_one_warning(self):
        x = np.linspace(0.0, 10.0, FITTING_POINT_WARNING_LIMIT + 10)

        report = validate_one_d_dataset(x, x)

        assert report.is_valid
        assert len(report.warnings) == 1

    def test_non_numeric_x_does_not_crash(self):
        report = validate_one_d_dataset(["a", "b", "c"], [1, 2, 3], "text")

        assert not report.is_valid
        assert not report.finite_values_valid

    def test_custom_minimum_points(self):
        report = validate_one_d_dataset([1, 2, 3], [1, 2, 3], "n", minimum_points=5)

        assert not report.is_valid
