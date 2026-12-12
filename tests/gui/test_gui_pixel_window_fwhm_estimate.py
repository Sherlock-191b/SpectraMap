# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The start-width estimate of the pixel window."""

import numpy as np
import pytest

from spectramap.gui import pixel_window as module

pytestmark = pytest.mark.gui


def estimate():
    owner = next(item for item in vars(module).values() if isinstance(item, type) and "_estimate_trial_fwhm" in vars(item))

    return owner._estimate_trial_fwhm


def test_the_width_is_measured_at_half_height():
    x = np.arange(101.0)
    y = 10.0 * np.exp(-(((x - 50.0) / 5.0) ** 2))

    assert estimate()(x, y, 50) == pytest.approx(10.0)


def test_a_peak_at_the_edge_falls_back_to_a_tenth_of_the_span():
    x = np.arange(100.0)
    y = np.zeros(100)
    y[0] = 10.0

    assert estimate()(x, y, 0) == pytest.approx(9.9)


def test_a_flat_spectrum_falls_back_to_a_tenth_of_the_span():
    x = np.arange(100.0)

    assert estimate()(x, np.ones(100), 50) == pytest.approx(9.9)
