# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Result writing and progress reporting of the full-grid deconvolution loop."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis import two_d_deconvolution as module
from spectramap.analysis.two_d_deconvolution import _write_pixel_result, fit_full_grid


def result_map(shape=(2, 3)):
    names = [
        "peak_position", "peak_amplitude", "peak_intensity", "fwhm", "peak_area",
        "fit_residual", "r_squared", "baseline", "baseline_slope", "baseline_curvature",
        "detected_peak_position", "initial_fwhm", "fit_minimum", "fit_maximum",
    ]
    target = SimpleNamespace(**{name: np.full(shape, np.nan) for name in names})
    for name in ("fit_status", "error_message", "fit_source"):
        setattr(target, name, np.full(shape, "", dtype=object))
    return target


class TestWritePixelResultWithoutOptionalArrays:
    def test_maps_without_error_or_polarity_arrays_are_still_filled(self):
        x_fit = np.linspace(0.0, 10.0, 21)
        fit = SimpleNamespace(
            x=x_fit,
            baseline=np.full(21, 1.0),
            total_fit=np.full(21, 3.0),
            residual=np.full(21, 0.1),
            r_squared=0.99,
            components=None,
        )
        component = SimpleNamespace(center=5.0, fwhm=2.0, amplitude=4.0, mixing=0.5, model="Gaussian")
        target = result_map()

        _write_pixel_result([target], fit, [component], 1, 2, x_fit, "deconvolution")

        assert target.peak_position[1, 2] == 5.0
        assert target.peak_amplitude[1, 2] == 4.0
        assert target.peak_intensity[1, 2] == pytest.approx(5.0)
        assert target.fit_residual[1, 2] == pytest.approx(0.1)
        assert target.fit_minimum[1, 2] == 0.0 and target.fit_maximum[1, 2] == 10.0
        assert target.baseline_slope[1, 2] == pytest.approx(0.0, abs=1e-9)
        assert (target.fit_status[1, 2], target.fit_source[1, 2]) == ("valid", "deconvolution")
        assert np.isnan(target.peak_position[0, 0])


def dataset(status=None, columns=2):
    axis = np.arange(5.0)
    spectral = SimpleNamespace(
        metadata=SimpleNamespace(size_y=1, size_x=columns),
        spectra=np.ones((1, columns, 5)),
        spectral_axis=axis,
    )

    if status is None:
        return SimpleNamespace(spectral_dataset=spectral, is_calibrated=False, calibrated_dataset=None)

    calibrated = SimpleNamespace(
        calibrated_axes=np.tile(axis, (1, columns, 1)),
        calibration_map=SimpleNamespace(status=np.array([status])),
    )

    return SimpleNamespace(spectral_dataset=spectral, is_calibrated=True, calibrated_dataset=calibrated)


SETTINGS = {"detect_before_fit": False, "constrain_to_representative_fit": False}


def components():
    return [SimpleNamespace(name="Peak 1")]


class TestProgressReporting:
    def test_pixels_with_rejected_calibration_are_skipped_and_reported(self):
        calls = []

        maps, labels = fit_full_grid(
            dataset(["invalid", "invalid"]), components(), fit_settings=SETTINGS,
            progress_callback=lambda done, total: calls.append((done, total)),
        )

        assert calls == [(1, 2), (2, 2)]
        assert labels == ["Peak 1"]
        assert list(maps[0].fit_status[0]) == ["skipped", "skipped"]
        assert "Calibration was not accepted" in maps[0].error_message[0, 0]

    def test_pixels_without_a_peak_are_marked_and_reported(self, monkeypatch):
        monkeypatch.setattr(module, "screen_pixel_for_deconvolution", lambda *a, **k: (False, "too weak"))
        calls = []

        maps, _ = fit_full_grid(
            dataset(), components(), fit_settings=SETTINGS,
            progress_callback=lambda done, total: calls.append((done, total)),
        )

        assert calls == [(1, 2), (2, 2)]
        assert list(maps[0].fit_status[0]) == ["no_peak", "no_peak"]
        assert maps[0].error_message[0, 1] == "too weak"

    def test_a_failing_fit_is_recorded_and_reported(self, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(module, "screen_pixel_for_deconvolution", lambda *a, **k: (True, ""))
        monkeypatch.setattr(module, "replace", lambda component: component)
        monkeypatch.setattr(module, "_seed_components_from_previous", lambda items, seed: items)
        monkeypatch.setattr(module, "_scale_amplitudes_to_pixel", lambda items, *args: items)
        monkeypatch.setattr(module, "fit_representative_spectrum", explode)
        calls = []

        maps, _ = fit_full_grid(
            dataset(), components(), fit_settings=SETTINGS,
            progress_callback=lambda done, total: calls.append((done, total)),
        )

        assert calls == [(1, 2), (2, 2)]
        assert list(maps[0].fit_status[0]) == ["failed", "failed"]
        assert maps[0].error_message[0, 0] == "boom"
