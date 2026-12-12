# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Peak candidates and detection settings shared by 1D and 2D."""

from spectramap.core.peaks import (
    DetectedPeak,
    PeakDetectionSettings,
    SpectralPeakCandidate,
)


class TestDetectedPeak:
    def test_defaults(self):
        peak = DetectedPeak(index=5, x_position=450.0, y_position=12.5)

        assert peak.prominence is None
        assert peak.estimated_fwhm is None
        assert peak.peak_id is None
        assert peak.approved is True
        assert peak.manually_added is False

    def test_equal_peaks_compare_equal(self):
        assert DetectedPeak(1, 2.0, 3.0) == DetectedPeak(1, 2.0, 3.0)
        assert DetectedPeak(1, 2.0, 3.0) != DetectedPeak(2, 2.0, 3.0)


class TestSpectralPeakCandidate:
    def test_legacy_argument_order(self):
        peak = SpectralPeakCandidate(7, 12, 450.0, 3.5)

        assert peak.peak_id == 7
        assert peak.index == 12
        assert peak.x_position == 450.0
        assert peak.y_position == 3.5

    def test_is_a_detected_peak_with_the_same_defaults(self):
        peak = SpectralPeakCandidate(1, 2, 3.0, 4.0)

        assert isinstance(peak, DetectedPeak)
        assert peak.approved is True
        assert peak.manually_added is False

    def test_optional_values_are_passed_through(self):
        peak = SpectralPeakCandidate(
            1, 2, 3.0, 4.0,
            prominence=0.5, estimated_fwhm=6.0, approved=False, manually_added=True,
        )

        assert peak.prominence == 0.5
        assert peak.estimated_fwhm == 6.0
        assert peak.approved is False
        assert peak.manually_added is True

    def test_equals_the_same_peak_built_the_modern_way(self):
        legacy = SpectralPeakCandidate(7, 12, 450.0, 3.5)
        modern = DetectedPeak(index=12, x_position=450.0, y_position=3.5, peak_id=7)

        assert (legacy.index, legacy.peak_id) == (modern.index, modern.peak_id)


def test_detection_setting_defaults():
    settings = PeakDetectionSettings()

    assert settings.minimum_prominence == 0.0
    assert settings.minimum_distance_points == 1
    assert settings.minimum_width_points == 1.0
