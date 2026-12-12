# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Place a fit made on part of a dataset onto the whole dataset."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..core.one_d_models import OneDPeakFitResult


def _padded(values, mask: np.ndarray) -> np.ndarray:
    """Return a full-length array holding values at the masked points."""
    curve = np.asarray(values, dtype=float).reshape(-1)

    if curve.size != int(np.count_nonzero(mask)):
        raise ValueError(
            "A fitted curve does not match the number of fitted points."
        )

    full = np.full(mask.shape, np.nan, dtype=float)
    full[mask] = curve

    return full


def expand_fit_result(
    fit_result: OneDPeakFitResult,
    mask,
) -> OneDPeakFitResult:
    """Return a copy of fit_result whose curves cover the whole dataset.

    mask is a Boolean array over the full dataset that marks the points
    which were fitted. Outside the mask every curve is NaN, exactly as in
    the interactive workbench.
    """
    selected = np.asarray(mask, dtype=bool).reshape(-1)
    expanded = deepcopy(fit_result)

    expanded.total_fitted_curve = _padded(
        fit_result.total_fitted_curve, selected
    )

    expanded.residual = (
        np.full(selected.shape, np.nan, dtype=float)
        if fit_result.residual is None
        else _padded(fit_result.residual, selected)
    )

    expanded.component_curves = [
        _padded(curve, selected) for curve in fit_result.component_curves
    ]

    expanded.baseline_curve = (
        None
        if fit_result.baseline_curve is None
        else _padded(fit_result.baseline_curve, selected)
    )

    return expanded
