# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared pytest setup: headless Qt, headless Matplotlib, synthetic data."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for the whole test session (needs no display)."""
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def rng():
    """A seeded random generator so noisy tests are repeatable."""
    return np.random.default_rng(12345)


def _lorentzian(x, center, fwhm, height):
    half = fwhm / 2.0
    return height * half**2 / ((x - center) ** 2 + half**2)


def _gaussian(x, center, fwhm, height):
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


@pytest.fixture
def make_spectrum():
    """Build x, y for a sum of peaks; heights are peak maxima.

    peaks: list of (shape, center, fwhm, height), shape is
    "lorentzian" or "gaussian".
    """

    def build(peaks, x_min=0.0, x_max=100.0, points=1001,
              baseline=0.0, noise=0.0, seed=1):
        x = np.linspace(x_min, x_max, points)
        y = np.full_like(x, float(baseline))
        shapes = {"lorentzian": _lorentzian, "gaussian": _gaussian}

        for shape, center, fwhm, height in peaks:
            y = y + shapes[shape](x, center, fwhm, height)

        if noise:
            y = y + np.random.default_rng(seed).normal(0.0, noise, x.size)

        return x, y

    return build