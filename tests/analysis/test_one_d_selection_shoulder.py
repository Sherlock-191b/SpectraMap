# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Automatic peak-count selection with an unresolvable shoulder and a separate peak."""

from types import SimpleNamespace

import pytest

from spectramap.analysis import one_d_model_selection as selection
from spectramap.analysis.one_d_auto_selection import run_auto_selection
from spectramap.synthetic_1d import make_pl_spectrum


def _model(rss):
    return SimpleNamespace(rss=rss)


@pytest.fixture(scope="module")
def chosen():
    spectrum = make_pl_spectrum("mos2_on_sio2", seed=2127)

    return run_auto_selection(spectrum.x, spectrum.y, "Lorentzian", "Constant")


def test_a_separate_peak_next_to_an_unresolvable_shoulder_is_found(chosen):
    centers = [peak.center for peak in chosen["result"].peak_results]

    assert chosen["recommended_peak_count"] >= 2
    assert any(center == pytest.approx(1.857, abs=0.015) for center in centers)
    assert any(center == pytest.approx(2.0, abs=0.03) for center in centers)


def test_a_close_peak_must_remove_most_of_the_misfit():
    reason = selection._misfit_problem(_model(1000.0), _model(700.0), 1.0, 100, require_removal=True)

    assert "removes only 33%" in reason


def test_a_separate_peak_is_not_held_to_that_share():
    assert selection._misfit_problem(_model(1000.0), _model(700.0), 1.0, 100, require_removal=False) is None


def test_nothing_is_added_when_the_previous_model_fits_within_the_noise():
    reason = selection._misfit_problem(_model(105.0), _model(100.0), 1.0, 100, require_removal=False)

    assert "within the noise" in reason


def _peak(center, fwhm):
    return SimpleNamespace(center=center, fwhm=fwhm)


def _candidate(*peaks):
    return SimpleNamespace(peak_results=list(peaks))


def test_a_pair_two_linewidths_apart_is_well_separated():
    assert selection._well_separated(_candidate(_peak(1.857, 0.069), _peak(2.011, 0.053)))


def test_a_close_pair_is_not_well_separated():
    assert not selection._well_separated(_candidate(_peak(1.832, 0.070), _peak(1.865, 0.060)))


def test_a_single_peak_or_an_unusable_peak_is_not_well_separated():
    assert not selection._well_separated(_candidate(_peak(1.857, 0.069)))
    assert not selection._well_separated(_candidate(_peak(1.857, 0.069), _peak(2.011, None)))
