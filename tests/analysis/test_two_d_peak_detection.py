# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak candidates for the 2D ROI (thin wrapper around the shared detector)."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import two_d_peak_detection as module
from spectramap.analysis.two_d_peak_detection import detect_roi_peaks, renumber_peak_candidates


@pytest.fixture
def captured(monkeypatch):
    """Replace the shared detector so the arguments it receives can be inspected."""
    calls = {}

    def fake_detect(x, y, **kwargs):
        calls.update(kwargs, x=x, y=y)
        return ["detected"]

    monkeypatch.setattr(module, "detect_spectrum_peaks", fake_detect)
    monkeypatch.setattr(module, "as_spectral_candidates", lambda found: ("converted", found))
    return calls


X = np.linspace(0.0, 10.0, 21)
Y = np.linspace(0.0, 10.0, 21)


class TestInputChecks:
    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            detect_roi_peaks(X, Y[:-1])

    @pytest.mark.parametrize("size", [0, 1, 2])
    def test_at_least_three_points(self, size):
        with pytest.raises(ValueError, match="three ROI points"):
            detect_roi_peaks(X[:size], Y[:size])

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_x_must_be_finite(self, bad):
        x = X.copy()
        x[3] = bad

        with pytest.raises(ValueError, match="finite X"):
            detect_roi_peaks(x, Y)

    @pytest.mark.parametrize("bad", [np.nan, -np.inf])
    def test_y_must_be_finite(self, bad):
        y = Y.copy()
        y[3] = bad

        with pytest.raises(ValueError, match="finite Y"):
            detect_roi_peaks(X, y)

    def test_a_degenerate_axis(self):
        with pytest.raises(ValueError, match="axis spacing"):
            detect_roi_peaks(np.full(10, 5.0), np.arange(10.0))

    def test_inputs_may_be_plain_lists(self, captured):
        detect_roi_peaks(X.tolist(), Y.tolist())

        assert captured["x"].shape == (21,)


class TestArgumentsPassedToTheDetector:
    def test_defaults(self, captured):
        detect_roi_peaks(X, Y)

        assert captured["direction"] == "Positive only"
        assert captured["minimum_prominence_percent"] == 0.0
        assert captured["minimum_separation"] == pytest.approx(0.5 * 0.5)
        assert captured["minimum_width"] == pytest.approx(0.5)

    def test_the_result_is_converted_by_the_shared_helper(self, captured):
        assert detect_roi_peaks(X, Y) == ("converted", ["detected"])

    def test_prominence_becomes_a_percentage_of_the_data_range(self, captured):
        detect_roi_peaks(X, Y, minimum_prominence=2.0)

        assert captured["minimum_prominence_percent"] == pytest.approx(20.0)

    def test_negative_prominence_is_treated_as_zero(self, captured):
        detect_roi_peaks(X, Y, minimum_prominence=-5.0)

        assert captured["minimum_prominence_percent"] == 0.0

    def test_flat_data_has_no_prominence_threshold(self, captured):
        detect_roi_peaks(X, np.full_like(X, 3.0), minimum_prominence=2.0)

        assert captured["minimum_prominence_percent"] == 0.0

    @pytest.mark.parametrize("samples, expected", [(1, 0.25), (5, 2.25), (0, 0.25), (-3, 0.25)])
    def test_distance_in_samples_becomes_axis_units(self, captured, samples, expected):
        detect_roi_peaks(X, Y, minimum_distance_points=samples)

        assert captured["minimum_separation"] == pytest.approx(expected)

    @pytest.mark.parametrize("samples, expected", [(1.0, 0.5), (4.0, 2.0), (0.2, 0.5)])
    def test_width_in_samples_becomes_axis_units(self, captured, samples, expected):
        detect_roi_peaks(X, Y, minimum_width_points=samples)

        assert captured["minimum_width"] == pytest.approx(expected)

    def test_spacing_is_the_median_step_and_ignores_the_axis_direction(self, captured):
        x = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0])

        detect_roi_peaks(x[::-1], np.arange(6.0))

        assert captured["minimum_width"] == pytest.approx(1.0)

    def test_the_direction_is_passed_on(self, captured):
        detect_roi_peaks(X, Y, direction="Negative only")

        assert captured["direction"] == "Negative only"

    def test_direction_is_keyword_only(self):
        with pytest.raises(TypeError):
            detect_roi_peaks(X, Y, 0.0, 1, 1.0, "Negative only")


class TestWithTheRealDetector:
    @pytest.fixture
    def spectrum(self):
        x = np.linspace(0.0, 100.0, 1001)
        y = (10.0 * np.exp(-0.5 * ((x - 30.0) / 2.5) ** 2)
             + 4.0 * np.exp(-0.5 * ((x - 70.0) / 2.5) ** 2))
        return x, y

    def test_finds_both_peaks_in_axis_order(self, spectrum):
        found = detect_roi_peaks(*spectrum)

        assert [round(p.x_position) for p in found] == [30, 70]

    def test_a_prominence_limit_in_y_units_drops_the_small_peak(self, spectrum):
        found = detect_roi_peaks(*spectrum, minimum_prominence=6.0)

        assert [round(p.x_position) for p in found] == [30]

    def test_dips_need_the_negative_direction(self, spectrum):
        x, y = spectrum

        dips = [round(p.x_position) for p in detect_roi_peaks(x, -y, direction="Negative only")]

        assert dips == [30, 70]
        assert not {30, 70} & {round(p.x_position) for p in detect_roi_peaks(x, -y, minimum_prominence=1.0)}

    def test_a_large_distance_limit_keeps_only_one_of_two_close_peaks(self):
        x = np.linspace(0.0, 100.0, 1001)
        y = (10.0 * np.exp(-0.5 * ((x - 48.0) / 1.0) ** 2)
             + 8.0 * np.exp(-0.5 * ((x - 52.0) / 1.0) ** 2))

        assert len(detect_roi_peaks(x, y)) == 2
        assert [round(p.x_position) for p in detect_roi_peaks(x, y, minimum_distance_points=100)] == [48]

    def test_a_featureless_ramp_has_no_peaks(self):
        x = np.linspace(0.0, 10.0, 200)

        assert detect_roi_peaks(x, x) == []


class TestRenumbering:
    @staticmethod
    def peaks(*positions):
        return [SimpleNamespace(x_position=p, peak_id=99) for p in positions]

    def test_numbers_follow_the_axis_order(self):
        ordered = renumber_peak_candidates(self.peaks(70.0, 10.0, 40.0))

        assert [p.x_position for p in ordered] == [10.0, 40.0, 70.0]
        assert [p.peak_id for p in ordered] == [1, 2, 3]

    def test_the_input_objects_are_updated_in_place(self):
        peaks = self.peaks(70.0, 10.0)

        renumber_peak_candidates(peaks)

        assert [p.peak_id for p in peaks] == [2, 1]

    def test_the_input_list_order_is_kept(self):
        peaks = self.peaks(70.0, 10.0)

        renumber_peak_candidates(peaks)

        assert [p.x_position for p in peaks] == [70.0, 10.0]

    def test_empty(self):
        assert renumber_peak_candidates([]) == []

    def test_equal_positions_keep_their_relative_order(self):
        first, second = self.peaks(5.0, 5.0)

        renumber_peak_candidates([first, second])

        assert (first.peak_id, second.peak_id) == (1, 2)
