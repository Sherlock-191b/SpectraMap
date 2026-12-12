# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Placing a partial fit onto the whole dataset."""

import numpy as np
import pytest

from spectramap.analysis.one_d_fit_expansion import expand_fit_result
from spectramap.core.one_d_models import OneDPeakFitResult

MASK = np.array([False, True, True, True, False, False])


def make_fit(residual=True, baseline=True):
    return OneDPeakFitResult(
        model_name="Lorentzian",
        total_fitted_curve=[1.0, 2.0, 3.0],
        residual=[0.1, 0.2, 0.3] if residual else None,
        component_curves=[[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]],
        baseline_curve=[9.0, 9.0, 9.0] if baseline else None,
        fit_status="success",
    )


def test_every_curve_is_placed_at_the_fitted_points_and_nan_elsewhere():
    expanded = expand_fit_result(make_fit(), MASK)

    for curve in [expanded.total_fitted_curve, expanded.residual, expanded.baseline_curve, *expanded.component_curves]:
        assert curve.shape == (6,) and np.all(np.isnan(curve[~MASK]))

    assert list(expanded.total_fitted_curve[MASK]) == [1.0, 2.0, 3.0]
    assert list(expanded.residual[MASK]) == [0.1, 0.2, 0.3]
    assert list(expanded.component_curves[1][MASK]) == [0.5, 0.5, 0.5]
    assert list(expanded.baseline_curve[MASK]) == [9.0, 9.0, 9.0]


def test_the_original_result_is_left_unchanged():
    fit = make_fit()

    expanded = expand_fit_result(fit, MASK)

    assert expanded is not fit and fit.total_fitted_curve.size == 3 and fit.fit_status == "success"
    assert expanded.model_name == "Lorentzian"


def test_a_missing_residual_becomes_an_all_nan_array_and_a_missing_baseline_stays_missing():
    expanded = expand_fit_result(make_fit(residual=False, baseline=False), MASK)

    assert expanded.residual.shape == (6,) and np.all(np.isnan(expanded.residual))
    assert expanded.baseline_curve is None


def test_a_curve_of_the_wrong_length_is_rejected():
    fit = make_fit()
    fit.total_fitted_curve = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="does not match the number of fitted points"):
        expand_fit_result(fit, MASK)
