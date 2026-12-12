# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Per-pixel outcomes of calibrate_dataset, driven by a stubbed reference-peak search."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import two_d_calibration as module
from spectramap.analysis.two_d_calibration import calibrate_dataset


def dataset():
    return SimpleNamespace(
        metadata=SimpleNamespace(size_y=1, size_x=2),
        spectral_axis=np.linspace(0.0, 100.0, 101),
        spectra=np.zeros((1, 2, 101)),
    )


RANGE = dict(reference_minimum=40.0, reference_maximum=60.0)


class TestPerPixelOutcomes:
    def test_a_valid_reference_gives_the_offset_to_the_known_position(self, monkeypatch):
        monkeypatch.setattr(module, "find_reference_peak_in_range", lambda *a, **k: 50.0)

        result = calibrate_dataset(dataset(), "Known reference within a range", known_reference_position=52.0, **RANGE)

        assert list(result.status[0]) == ["valid", "valid"]
        assert list(result.offset[0]) == [2.0, 2.0] and list(result.reference_position[0]) == [50.0, 50.0]

    @pytest.mark.parametrize("position, known", [(np.nan, 520.0), (-1e308, 1e308)])
    def test_a_non_finite_centre_or_offset_marks_the_pixel_failed(self, monkeypatch, position, known):
        monkeypatch.setattr(module, "find_reference_peak_in_range", lambda *a, **k: position)

        result = calibrate_dataset(dataset(), "Known reference within a range", known_reference_position=known, **RANGE)

        assert list(result.status[0]) == ["failed", "failed"]
        assert result.error_message[0, 0] == "Reference center or calibration offset is non-finite."
        assert np.isnan(result.offset[0, 0])

    def test_an_offset_beyond_the_limit_marks_the_pixel_failed(self, monkeypatch):
        monkeypatch.setattr(module, "find_reference_peak_in_range", lambda *a, **k: 50.0)

        result = calibrate_dataset(
            dataset(), "Known reference within a range", known_reference_position=60.0,
            maximum_absolute_offset=1.0, **RANGE,
        )

        assert list(result.status[0]) == ["failed", "failed"]
        assert "exceeds the configured maximum absolute offset" in result.error_message[0, 0]

    def test_the_rayleigh_method_without_a_range_uses_the_strongest_peak(self, monkeypatch):
        monkeypatch.setattr(module, "find_strongest_full_spectrum_peak", lambda x, y: (50.0, 1.0))

        result = calibrate_dataset(dataset(), "Rayleigh zero-reference")

        assert list(result.status[0]) == ["valid", "valid"] and list(result.offset[0]) == [-50.0, -50.0]

    def test_the_raw_axis_method_needs_no_reference(self):
        result = calibrate_dataset(dataset(), "None / Raw relative axis")

        assert list(result.status[0]) == ["valid", "valid"] and list(result.offset[0]) == [0.0, 0.0]
