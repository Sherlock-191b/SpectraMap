# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Building the exported record of one pixel."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.export import csv_exporter as module
from spectramap.export.csv_exporter import (
    COLUMNS,
    MULTI_PEAK_COLUMNS,
    _get_error_message,
    _get_fit_source,
    _is_masked,
    build_multi_peak_result_row,
    build_result_row,
)

SHAPE = (2, 3)
REQUIRED = ["peak_position", "peak_amplitude", "peak_intensity", "fwhm", "peak_area", "fit_residual", "r_squared",
            "baseline", "baseline_slope", "baseline_curvature", "detected_peak_position", "initial_fwhm",
            "fit_minimum", "fit_maximum"]


def make_map(**extra):
    values = {name: np.arange(6, dtype=float).reshape(SHAPE) + 10.0 * index for index, name in enumerate(REQUIRED)}
    values["fit_status"] = np.full(SHAPE, "valid", dtype=object)
    values.update(extra)
    return SimpleNamespace(**values)


GEOMETRY = SimpleNamespace(pixel_center=lambda row, column: (100.0 + column, 200.0 + 10.0 * row))
DATASET = SimpleNamespace(metadata=SimpleNamespace(tag="meta"))


class TestMaskState:
    def test_masked_and_unmasked_pixels(self):
        mask = np.array([[True, False, False], [False, False, True]])

        assert _is_masked(mask, 0, 0) is True and _is_masked(mask, 0, 1) is False and _is_masked(mask, 1, 2) is True

    def test_no_mask_or_a_bad_index(self):
        assert _is_masked(None, 0, 0) is False
        assert _is_masked(np.zeros((2, 2), bool), 5, 5) is False
        assert _is_masked(np.array([True, True]), 0, 0) is False


class TestReviewMessageAndSource:
    def test_messages_are_made_single_line(self):
        messages = np.full(SHAPE, "", dtype=object)
        messages[0, 1] = "first\nsecond\r\nthird"
        messages[1, 0] = 42
        result_map = SimpleNamespace(error_message=messages)

        assert _get_error_message(result_map, 0, 1) == "first second  third"
        assert _get_error_message(result_map, 1, 0) == "42" and _get_error_message(result_map, 0, 0) == ""

    def test_missing_messages(self):
        assert _get_error_message(SimpleNamespace(), 0, 0) == ""
        assert _get_error_message(SimpleNamespace(error_message=None), 0, 0) == ""
        assert _get_error_message(SimpleNamespace(error_message=np.full(SHAPE, "x", dtype=object)), 9, 9) == ""
        assert _get_error_message(SimpleNamespace(error_message=np.array([[None]], dtype=object)), 0, 0) == ""

    def test_the_fit_source(self):
        sources = np.array([["manual", None]], dtype=object)

        assert _get_fit_source(SimpleNamespace(fit_source=sources), 0, 0) == "manual"
        assert _get_fit_source(SimpleNamespace(fit_source=sources), 0, 1) == "automatic"
        assert _get_fit_source(SimpleNamespace(fit_source=sources), 4, 4) == "automatic"
        assert _get_fit_source(SimpleNamespace(), 0, 0) == "automatic"
        assert _get_fit_source(SimpleNamespace(fit_source=None), 0, 0) == "automatic"


class TestResultRow:
    def test_the_record_has_exactly_the_export_columns_in_order(self):
        row = build_result_row(DATASET, make_map(), {}, 1, 2, geometry=GEOMETRY)

        assert list(row) == COLUMNS

    def test_values_come_from_the_right_pixel(self):
        row = build_result_row(DATASET, make_map(), {"baseline_type": "Linear"}, 1, 2, geometry=GEOMETRY)

        assert (row["x_index"], row["y_index"]) == (2, 1)
        assert (row["x_position"], row["y_position"]) == (102.0, 210.0)
        assert row["peak_position"] == 5.0 and row["peak_amplitude"] == 15.0 and row["fit_maximum"] == 135.0
        assert row["baseline_type"] == "Linear" and row["fit_status"] == "valid"
        assert row["fit_source"] == "automatic" and row["calibration_state"] == "raw"
        assert row["mask_state"] == "not masked" and row["review_message"] == ""

    def test_the_baseline_type_defaults_to_unknown(self):
        assert build_result_row(DATASET, make_map(), {}, 0, 0, geometry=GEOMETRY)["baseline_type"] == "Unknown"

    def test_non_finite_values_are_blank(self):
        result_map = make_map()
        result_map.fwhm[0, 1] = np.nan
        result_map.r_squared[0, 1] = np.inf

        row = build_result_row(DATASET, result_map, {}, 0, 1, geometry=GEOMETRY)

        assert row["fwhm"] == "" and row["r_squared"] == ""

    def test_the_status_mask_and_calibration_are_reported(self):
        result_map = make_map(fit_status=np.full(SHAPE, "low_r_squared", dtype=object))
        mask = np.zeros(SHAPE, bool)
        mask[0, 0] = True

        row = build_result_row(DATASET, result_map, {}, 0, 0, user_mask=mask, calibration_state="calibrated", geometry=GEOMETRY)

        assert row["fit_status"] == "low_r_squared" and row["mask_state"] == "masked" and row["calibration_state"] == "calibrated"

    def test_review_message_and_source_are_taken_from_the_map(self):
        messages = np.full(SHAPE, "", dtype=object)
        messages[0, 0] = "fit window\ntoo small"
        sources = np.full(SHAPE, "automatic", dtype=object)
        sources[0, 0] = "user_refit"

        row = build_result_row(DATASET, make_map(error_message=messages, fit_source=sources), {}, 0, 0, geometry=GEOMETRY)

        assert row["review_message"] == "fit window too small" and row["fit_source"] == "user_refit"

    def test_optional_columns_are_blank_when_the_map_does_not_have_them(self):
        row = build_result_row(DATASET, make_map(), {}, 0, 0, geometry=GEOMETRY)

        for name in ["peak_position_error", "peak_amplitude_error", "fwhm_error", "peak_area_error", "mixing",
                     "mixing_error", "peak_polarity", "detection_p_value", "detection_q_value"]:
            assert row[name] == "", name

    def test_optional_columns_are_filled_when_available(self):
        extras = {name: np.full(SHAPE, 0.5 + index) for index, name in enumerate(
            ["peak_position_error", "peak_amplitude_error", "fwhm_error", "peak_area_error", "mixing", "mixing_error",
             "peak_polarity", "detection_p_value"])}
        detection_q = np.full(SHAPE, 0.03)

        row = build_result_row(DATASET, make_map(**extras), {}, 1, 1, geometry=GEOMETRY, detection_q=detection_q)

        assert row["peak_position_error"] == 0.5 and row["peak_polarity"] == 6.5 and row["detection_p_value"] == 7.5
        assert row["detection_q_value"] == 0.03

    def test_the_geometry_is_built_from_the_dataset_when_none_is_given(self, monkeypatch):
        seen = []

        class FakeGeometry:
            @classmethod
            def from_metadata(cls, metadata):
                seen.append(metadata)
                return GEOMETRY

        monkeypatch.setattr(module, "MapGeometry", FakeGeometry)

        row = build_result_row(DATASET, make_map(), {}, 1, 0)

        assert seen == [DATASET.metadata] and row["y_position"] == 210.0

    def test_a_supplied_geometry_is_used_without_looking_at_the_dataset(self, monkeypatch):
        monkeypatch.setattr(module, "MapGeometry", SimpleNamespace(from_metadata=lambda m: pytest.fail("unexpected")))

        build_result_row(DATASET, make_map(), {}, 0, 0, geometry=GEOMETRY)


class TestMultiPeakRow:
    def test_the_peak_identity_comes_first(self):
        row = build_multi_peak_result_row(DATASET, make_map(), {"baseline_type": "Constant"}, 2, "Peak B", 1, 1,
                                          user_mask=np.ones(SHAPE, bool), calibration_state="calibrated",
                                          geometry=GEOMETRY, detection_q=np.full(SHAPE, 0.2))

        assert list(row) == MULTI_PEAK_COLUMNS
        assert (row["peak_index"], row["peak_label"]) == (2, "Peak B")
        assert row["mask_state"] == "masked" and row["calibration_state"] == "calibrated"
        assert row["baseline_type"] == "Constant" and row["detection_q_value"] == 0.2
        assert row["peak_position"] == 4.0
