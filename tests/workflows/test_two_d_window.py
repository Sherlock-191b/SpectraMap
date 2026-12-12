# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The local fit window follows its multiplier; a neighbouring peak biases wide windows."""

import numpy as np
import pytest

from spectramap.synthetic import make_tmd_map
from spectramap.workflows import two_d

ROI = (390.0, 420.0)


@pytest.fixture(scope="module")
def synthetic():
    return make_tmd_map(8, 6, seed=5, drift_amplitude=0.0)


def fit(synthetic, multiplier):
    application = two_d.fit_map(
        synthetic.dataset, ROI, peak_positions=[404.5], settings={"local_window_multiplier": multiplier}
    )
    fit_map = application.fit_result_map
    selected = synthetic.truth["flake"] & (np.asarray(fit_map.fit_status, dtype=object) == "valid")
    width = np.median((np.asarray(fit_map.fit_maximum, float) - np.asarray(fit_map.fit_minimum, float))[selected])
    ratio = np.median((np.asarray(fit_map.fwhm, float) / synthetic.truth["fwhm"])[selected])

    return application, float(width), float(ratio)


@pytest.fixture(scope="module")
def runs(synthetic):
    return {multiplier: fit(synthetic, multiplier) for multiplier in (1.5, 3.0, 8.0)}


def test_a_smaller_multiplier_gives_a_narrower_window(runs):
    assert 12.0 < runs[1.5][1] < 20.0 < runs[3.0][1]


def test_wide_multipliers_are_limited_by_the_region(runs):
    assert 28.0 < runs[3.0][1] <= 30.0 + 1e-9
    assert runs[8.0][1] == pytest.approx(30.0, abs=0.01)


def test_a_narrower_window_reduces_the_width_bias_from_the_neighbouring_peak(runs):
    assert runs[3.0][2] < 0.97 < runs[1.5][2] < 1.01


def test_the_summary_reports_the_window_that_was_used(runs):
    narrow = two_d.build_map_summary(runs[1.5][0])["fit"]["peaks"][0]["fit_window"]
    wide = two_d.build_map_summary(runs[8.0][0])["fit"]["peaks"][0]["fit_window"]

    assert 12.0 < narrow["maximum"]["mean"] - narrow["minimum"]["mean"] < 20.0
    assert wide["minimum"]["mean"] == pytest.approx(390.0) and wide["maximum"]["mean"] == pytest.approx(420.0)
