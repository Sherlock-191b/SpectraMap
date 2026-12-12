# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The explanation given for a fit that is not valid."""

from spectramap.analysis.spectrum_fitter import _status_message


def test_a_valid_fit_has_no_message():
    assert _status_message("valid", {"r_squared": 0.99}, {}) is None


def test_a_low_r_squared_names_the_value_and_the_limit():
    message = _status_message("low_r_squared", {"r_squared": 0.7512}, {"minimum_r_squared": 0.6})

    assert message == "R squared 0.751 is below the minimum 0.6."


def test_the_default_limit_is_named_when_none_is_set():
    assert _status_message("low_r_squared", {"r_squared": 0.5}, {}) == "R squared 0.500 is below the minimum 0.85."


def test_other_statuses_keep_their_name():
    assert _status_message("low_signal", {}, {}) == "Fit classified as low_signal"
