# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared least-squares fit statistics for 1D and 2D fitting.

All functions work in the data's own units and accept array-likes.
Information criteria use the least-squares form n*ln(RSS/n) + penalty.
"""

from __future__ import annotations

import math

import numpy as np


def validate_fit_arrays(y_raw, y_fit) -> tuple[np.ndarray, np.ndarray]:
    """Return matching finite one-dimensional raw and fitted arrays."""
    raw = np.asarray(y_raw, dtype=float).reshape(-1)
    fitted = np.asarray(y_fit, dtype=float).reshape(-1)

    if raw.size != fitted.size:
        raise ValueError("Raw and fitted arrays must have the same length")

    if raw.size == 0:
        raise ValueError("Raw and fitted arrays cannot be empty")

    if not np.all(np.isfinite(raw)):
        raise ValueError("Raw data contain non-finite values")

    if not np.all(np.isfinite(fitted)):
        raise ValueError("Fitted data contain non-finite values")

    return raw, fitted


def calculate_residual(y_raw, y_fit) -> np.ndarray:
    """Return pointwise measured-minus-fitted residuals."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    return raw - fitted


def calculate_rss(y_raw, y_fit) -> float:
    """Return the residual sum of squares."""
    residual = calculate_residual(y_raw, y_fit)
    return float(np.sum(residual ** 2))


def calculate_rmse(y_raw, y_fit) -> float:
    """Return the root mean square error."""
    residual = calculate_residual(y_raw, y_fit)
    return float(np.sqrt(np.mean(residual ** 2)))


def calculate_r_squared(y_raw, y_fit) -> float:
    """Return R squared, or NaN when the raw data have zero variance."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    total = float(np.sum((raw - np.mean(raw)) ** 2))

    if total <= 0.0:
        return float("nan")

    return float(1.0 - np.sum((raw - fitted) ** 2) / total)


def calculate_adjusted_r_squared(y_raw, y_fit, parameter_count: int) -> float:
    """Return R squared adjusted for the number of fitted parameters."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    r_squared = calculate_r_squared(raw, fitted)
    degrees_of_freedom = raw.size - int(parameter_count)

    if not np.isfinite(r_squared) or degrees_of_freedom <= 0:
        return float("nan")

    return float(1.0 - (1.0 - r_squared) * (raw.size - 1) / degrees_of_freedom)


def calculate_residual_variance(y_raw, y_fit, parameter_count: int) -> float:
    """Return RSS divided by the degrees of freedom (unweighted)."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    degrees_of_freedom = raw.size - int(parameter_count)

    if degrees_of_freedom <= 0:
        return float("nan")

    return float(calculate_rss(raw, fitted) / degrees_of_freedom)


def calculate_reduced_chi_squared(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> float:
    """Return reduced chi squared; NaN unless uncertainties are supplied."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)

    if uncertainties is None:
        return float("nan")

    degrees_of_freedom = raw.size - int(parameter_count)

    if degrees_of_freedom <= 0:
        return float("nan")

    sigma = np.asarray(uncertainties, dtype=float).reshape(-1)

    if sigma.size != raw.size:
        raise ValueError("Uncertainty array must match the raw data length")

    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError("Uncertainties must be finite and positive")

    return float(np.sum(((raw - fitted) / sigma) ** 2) / degrees_of_freedom)


def calculate_aic(y_raw, y_fit, parameter_count: int) -> float:
    """Return the Akaike information criterion for a least-squares fit."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    rss = calculate_rss(raw, fitted)

    if rss <= 0.0:
        return float("-inf")

    return float(
        raw.size * math.log(rss / raw.size) + 2.0 * int(parameter_count)
    )


def calculate_aicc(y_raw, y_fit, parameter_count: int) -> float:
    """Return AIC with the small-sample correction; NaN if undefined."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    k = int(parameter_count)
    denominator = raw.size - k - 1

    if denominator <= 0:
        return float("nan")

    aic = calculate_aic(raw, fitted, k)

    if not np.isfinite(aic):
        return aic

    return float(aic + 2.0 * k * (k + 1) / denominator)


def calculate_bic(y_raw, y_fit, parameter_count: int) -> float:
    """Return the Bayesian information criterion for a least-squares fit."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    rss = calculate_rss(raw, fitted)

    if rss <= 0.0:
        return float("-inf")

    return float(
        raw.size * math.log(rss / raw.size)
        + int(parameter_count) * math.log(raw.size)
    )


def calculate_durbin_watson(y_raw, y_fit) -> float:
    """Return the Durbin-Watson statistic (about 2 means uncorrelated)."""
    residual = calculate_residual(y_raw, y_fit)
    denominator = float(np.sum(residual ** 2))

    if residual.size < 2 or denominator <= 0.0:
        return float("nan")

    return float(np.sum(np.diff(residual) ** 2) / denominator)


def estimate_residual_noise(y_raw, y_fit) -> float:
    """Return a robust (MAD-based) noise estimate of the residuals."""
    residual = calculate_residual(y_raw, y_fit)
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    return float(1.4826 * mad)


def calculate_fit_statistics(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> dict[str, float | int]:
    """Return every standard fit statistic in one dictionary."""
    raw, fitted = validate_fit_arrays(y_raw, y_fit)
    k = int(parameter_count)

    return {
        "point_count": int(raw.size),
        "parameter_count": k,
        "degrees_of_freedom": int(raw.size - k),
        "rss": calculate_rss(raw, fitted),
        "rmse": calculate_rmse(raw, fitted),
        "r_squared": calculate_r_squared(raw, fitted),
        "adjusted_r_squared": calculate_adjusted_r_squared(raw, fitted, k),
        "residual_variance": calculate_residual_variance(raw, fitted, k),
        "reduced_chi_squared": calculate_reduced_chi_squared(
            raw, fitted, k, uncertainties
        ),
        "aic": calculate_aic(raw, fitted, k),
        "aicc": calculate_aicc(raw, fitted, k),
        "bic": calculate_bic(raw, fitted, k),
        "durbin_watson": calculate_durbin_watson(raw, fitted),
        "residual_noise": estimate_residual_noise(raw, fitted),
    }