# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared peak and dip detection for 1D and 2D spectra."""

import numpy as np
import pytest

from spectramap.analysis.peak_detection import (
    PeakCandidate,
    as_detected_peaks,
    as_spectral_candidates,
    detect_spectrum_peaks,
    peak_prominence_value,
)
from spectramap.core.peaks import DetectedPeak, SpectralPeakCandidate


class TestFindingPeaks:
    def test_single_peak(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        peaks = detect_spectrum_peaks(x, y)

        assert len(peaks) == 1
        assert peaks[0].x_position == pytest.approx(50.0, abs=0.1)
        assert peaks[0].y_position == pytest.approx(10.0, rel=1e-3)
        assert peaks[0].prominence == pytest.approx(10.0, rel=1e-2)
        assert peaks[0].estimated_fwhm == pytest.approx(6.0, abs=0.3)
        assert peaks[0].polarity == 1

    def test_lorentzian_width(self, make_spectrum):
        x, y = make_spectrum([("lorentzian", 40.0, 5.0, 8.0)])

        peak = detect_spectrum_peaks(x, y)[0]

        assert peak.estimated_fwhm == pytest.approx(5.0, abs=0.3)

    def test_several_peaks_are_returned_in_x_order(self, make_spectrum):
        x, y = make_spectrum([
            ("gaussian", 70.0, 4.0, 5.0),
            ("gaussian", 20.0, 4.0, 12.0),
            ("gaussian", 45.0, 4.0, 8.0),
        ])

        peaks = detect_spectrum_peaks(x, y)

        assert [round(p.x_position) for p in peaks] == [20, 45, 70]

    def test_index_points_into_the_input_arrays(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 5.0), ("gaussian", 60.0, 4.0, 9.0)])

        for peak in detect_spectrum_peaks(x, y):
            assert x[peak.index] == peak.x_position
            assert y[peak.index] == peak.y_position

    def test_flat_data_has_no_peaks(self):
        assert detect_spectrum_peaks(np.arange(50.0), np.full(50, 3.0)) == []

    def test_baseline_offset_does_not_matter(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], baseline=1000.0)

        peaks = detect_spectrum_peaks(x, y)

        assert len(peaks) == 1
        assert peaks[0].prominence == pytest.approx(10.0, rel=1e-2)


class TestInputOrder:
    def test_unsorted_input_keeps_original_indices(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 5.0), ("gaussian", 60.0, 4.0, 9.0)])
        order = np.random.default_rng(2).permutation(x.size)
        x_shuffled, y_shuffled = x[order], y[order]

        peaks = detect_spectrum_peaks(x_shuffled, y_shuffled)

        assert [round(p.x_position) for p in peaks] == [30, 60]
        for peak in peaks:
            assert x_shuffled[peak.index] == peak.x_position

    def test_decreasing_axis(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 5.0)])

        peaks = detect_spectrum_peaks(x[::-1], y[::-1])

        assert len(peaks) == 1
        assert peaks[0].x_position == pytest.approx(30.0, abs=0.1)
        assert x[::-1][peaks[0].index] == peaks[0].x_position


class TestThresholds:
    def test_minimum_prominence_percent_hides_small_peaks(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 20.0), ("gaussian", 70.0, 4.0, 2.0)])

        assert len(detect_spectrum_peaks(x, y, minimum_prominence_percent=2.0)) == 2
        assert len(detect_spectrum_peaks(x, y, minimum_prominence_percent=15.0)) == 1

    def test_minimum_height_percent(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 20.0), ("gaussian", 70.0, 4.0, 8.0)])

        peaks = detect_spectrum_peaks(x, y, minimum_height_percent=60.0)

        assert [round(p.x_position) for p in peaks] == [30]

    def test_minimum_separation_keeps_the_more_prominent_peak(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 1.5, 10.0), ("gaussian", 55.0, 1.5, 6.0)])

        assert len(detect_spectrum_peaks(x, y, minimum_separation=0.0)) == 2

        peaks = detect_spectrum_peaks(x, y, minimum_separation=10.0)

        assert len(peaks) == 1
        assert peaks[0].x_position == pytest.approx(50.0, abs=0.1)

    def test_minimum_width_in_x_units(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 1.0, 10.0), ("gaussian", 70.0, 8.0, 10.0)])

        peaks = detect_spectrum_peaks(x, y, minimum_width=3.0)

        assert [round(p.x_position) for p in peaks] == [70]

    def test_sharp_single_sample_spikes_can_be_ignored(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 6.0, 10.0)])
        y[700] += 5.0

        assert len(detect_spectrum_peaks(x, y)) == 2
        assert len(detect_spectrum_peaks(x, y, ignore_sharp_noise=True)) == 1

    def test_noise_peaks_are_removed_by_the_prominence_threshold(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)], noise=0.3)

        peaks = detect_spectrum_peaks(x, y, minimum_prominence_percent=30.0)

        assert len(peaks) == 1
        assert peaks[0].x_position == pytest.approx(50.0, abs=0.5)

    def test_negative_thresholds_behave_like_zero(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        peaks = detect_spectrum_peaks(
            x, y, minimum_prominence_percent=-5.0, minimum_height_percent=-5.0,
            minimum_separation=-1.0, minimum_width=-1.0,
        )

        assert len(peaks) == 1


class TestDirections:
    @pytest.fixture
    def peak_and_dip(self, make_spectrum):
        return make_spectrum([("gaussian", 30.0, 4.0, 10.0), ("gaussian", 70.0, 4.0, -8.0)])

    def test_positive_only_ignores_dips(self, peak_and_dip):
        x, y = peak_and_dip

        peaks = detect_spectrum_peaks(x, y, direction="Positive only")

        assert [round(p.x_position) for p in peaks] == [30]

    def test_negative_only_finds_dips_with_their_real_y_value(self, peak_and_dip):
        x, y = peak_and_dip

        peaks = detect_spectrum_peaks(x, y, direction="Negative only")

        assert [round(p.x_position) for p in peaks] == [70]
        assert peaks[0].polarity == -1
        assert peaks[0].y_position == pytest.approx(-8.0, rel=1e-3)
        assert peaks[0].prominence > 0

    def test_both_directions_report_each_with_its_polarity(self, peak_and_dip):
        x, y = peak_and_dip

        peaks = detect_spectrum_peaks(x, y, direction="Positive and negative")

        assert [(round(p.x_position), p.polarity) for p in peaks] == [(30, 1), (70, -1)]

    def test_flat_gap_between_two_peaks_is_not_a_dip(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 30.0, 4.0, 10.0), ("gaussian", 70.0, 4.0, 12.0)])

        peaks = detect_spectrum_peaks(x, y, direction="Positive and negative")

        assert [p.polarity for p in peaks] == [1, 1]

    def test_unknown_direction(self, make_spectrum):
        x, y = make_spectrum([("gaussian", 50.0, 6.0, 10.0)])

        with pytest.raises(ValueError, match="Unknown peak direction"):
            detect_spectrum_peaks(x, y, direction="sideways")


class TestInputChecks:
    def test_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            detect_spectrum_peaks([1, 2, 3], [1, 2])

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="three data points"):
            detect_spectrum_peaks([1, 2], [1, 2])

    @pytest.mark.parametrize("which", ["x", "y"])
    def test_non_finite_values(self, which):
        x, y = np.arange(5.0), np.arange(5.0)
        (x if which == "x" else y)[2] = np.nan

        with pytest.raises(ValueError, match="finite"):
            detect_spectrum_peaks(x, y)

    def test_repeated_x_values(self):
        with pytest.raises(ValueError, match="strictly monotonic"):
            detect_spectrum_peaks([1, 2, 2, 3], [1, 5, 1, 2])


class TestHelpers:
    def test_peak_prominence_value(self):
        signal = np.array([0.0, 3.0, 1.0, 2.0, 0.0])

        assert peak_prominence_value(signal, 1) == pytest.approx(3.0)
        assert peak_prominence_value(signal, 3) == pytest.approx(1.0)

    def test_candidate_default_polarity(self):
        assert PeakCandidate(1, 2.0, 3.0, 4.0, 5.0).polarity == 1

    def test_as_detected_peaks(self):
        candidates = [PeakCandidate(4, 2.0, 7.0, 6.0, 1.5), PeakCandidate(9, 5.0, 3.0, 2.0, None)]

        peaks = as_detected_peaks(candidates)

        assert all(isinstance(peak, DetectedPeak) for peak in peaks)
        assert (peaks[0].index, peaks[0].x_position, peaks[0].y_position) == (4, 2.0, 7.0)
        assert (peaks[0].prominence, peaks[0].estimated_fwhm) == (6.0, 1.5)
        assert peaks[1].estimated_fwhm is None

    def test_as_spectral_candidates_numbers_peaks_from_one(self):
        candidates = [PeakCandidate(4, 2.0, 7.0, 6.0, 1.5), PeakCandidate(9, 5.0, 3.0, 2.0, 2.5)]

        peaks = as_spectral_candidates(candidates)

        assert all(isinstance(peak, SpectralPeakCandidate) for peak in peaks)
        assert [peak.peak_id for peak in peaks] == [1, 2]
        assert all(peak.approved and not peak.manually_added for peak in peaks)
        assert peaks[1].index == 9

    def test_no_candidates(self):
        assert as_detected_peaks([]) == []
        assert as_spectral_candidates([]) == []
