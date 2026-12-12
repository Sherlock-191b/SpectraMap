# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Value formatting helpers used by the 2D CSV exporter."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis.peak_evidence import benjamini_hochberg
from spectramap.export.csv_exporter import (
    COLUMNS,
    MULTI_PEAK_COLUMNS,
    _csv_value,
    _detection_q_values,
    _get_user_mask,
    _optional_value,
    _q_value,
)


class TestColumns:
    def test_the_column_lists(self):
        assert len(set(COLUMNS)) == len(COLUMNS)
        assert COLUMNS[:4] == ["x_index", "y_index", "x_position", "y_position"]
        assert {"peak_position", "fwhm", "r_squared", "fit_status", "detection_q_value"} <= set(COLUMNS)
        assert MULTI_PEAK_COLUMNS == ["peak_index", "peak_label", *COLUMNS]


class TestCsvValue:
    @pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf, np.float32("nan"), np.float64("inf")])
    def test_missing_and_non_finite_values_become_blank(self, value):
        assert _csv_value(value) == ""

    @pytest.mark.parametrize("value", [0, 3, 1.5, -2.25, "valid", "", True, np.int64(4), np.float32(2.5), 0.0])
    def test_everything_else_is_unchanged(self, value):
        assert _csv_value(value) == value and type(_csv_value(value)) is type(value)


class TestOptionalValue:
    def test_values_are_read_from_the_array(self):
        result_map = SimpleNamespace(mixing=np.array([[0.1, 0.2], [0.3, np.nan]]))

        assert _optional_value(result_map, "mixing", 0, 1) == 0.2
        assert _optional_value(result_map, "mixing", 1, 1) == ""

    def test_missing_or_unusable_arrays_give_blank(self):
        result_map = SimpleNamespace(mixing=np.zeros((2, 2)), scalar=3.0, nothing=None)

        assert _optional_value(result_map, "absent", 0, 0) == ""
        assert _optional_value(result_map, "nothing", 0, 0) == ""
        assert _optional_value(result_map, "mixing", 5, 5) == ""
        assert _optional_value(result_map, "scalar", 0, 0) == ""

    def test_text_arrays_are_supported(self):
        result_map = SimpleNamespace(fit_source=np.array([["automatic", "manual"]], dtype=object))

        assert _optional_value(result_map, "fit_source", 0, 1) == "manual"


class TestDetectionQValues:
    def test_q_values_come_from_the_benjamini_hochberg_procedure(self):
        p_values = np.array([[0.01, 0.04], [0.03, 0.005]])

        q = _detection_q_values(SimpleNamespace(detection_p_value=p_values))

        assert q == pytest.approx(np.array([[0.02, 0.04], [0.04, 0.02]]))
        assert q == pytest.approx(benjamini_hochberg(p_values))

    def test_maps_without_p_values_have_no_q_values(self):
        assert _detection_q_values(SimpleNamespace()) is None
        assert _detection_q_values(SimpleNamespace(detection_p_value=None)) is None

    def test_single_values(self):
        q = np.array([[0.02, np.nan]])

        assert _q_value(q, 0, 0) == 0.02
        assert _q_value(q, 0, 1) == "" and _q_value(q, 4, 4) == "" and _q_value(None, 0, 0) == ""


class TestUserMask:
    def test_a_two_dimensional_mask_is_returned_as_booleans(self):
        mask = _get_user_mask(SimpleNamespace(masked_pixels=[[0, 1], [2, 0]]))

        assert mask.dtype == bool and mask.tolist() == [[False, True], [True, False]]

    @pytest.mark.parametrize("value", [None, [1, 0, 1], np.zeros((2, 2, 2)), 5])
    def test_missing_or_wrongly_shaped_masks_give_none(self, value):
        assert _get_user_mask(SimpleNamespace(masked_pixels=value)) is None

    def test_a_dataset_without_a_mask(self):
        assert _get_user_mask(SimpleNamespace()) is None
