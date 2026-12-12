# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Plain-language review of a 1D fit: which results should not be trusted."""

from __future__ import annotations

import math

import numpy as np

from .one_d_model_selection import estimate_noise

MINIMUM_R_SQUARED = 0.85
MAXIMUM_RELATIVE_WIDTH_ERROR = 0.30
MINIMUM_HEIGHT_TO_NOISE = 5.0


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _noise_level(fit) -> float:
    """Noise sigma from the point-to-point scatter of the residual.

    A smooth misfit, such as an unfitted shoulder, does not inflate it as it
    would inflate the residual RMSE. Without a usable residual the RMSE is used.
    """
    residual = getattr(fit, "residual", None)

    if residual is not None:
        values = np.asarray(residual, dtype=float).reshape(-1)
        values = values[np.isfinite(values)]

        if values.size >= 5:
            return float(estimate_noise(np.arange(values.size), values))

    return _number(getattr(fit, "rmse", None))


def review_fit(fit) -> list[str]:
    """Return warnings for a fitted result; empty when nothing needs attention."""
    messages = []

    if fit.selection_status == "invalid":
        messages.append("The fit is classified as invalid.")

    r_squared = _number(fit.r_squared)

    if math.isfinite(r_squared) and r_squared < MINIMUM_R_SQUARED:
        messages.append(f"R squared {r_squared:.3f} is below {MINIMUM_R_SQUARED:g}.")

    noise = _noise_level(fit)

    for index, peak in enumerate(fit.peak_results, start=1):
        width, width_error, height = _number(peak.fwhm), _number(peak.fwhm_error), _number(peak.height)

        if math.isfinite(width) and width > 0 and math.isfinite(width_error):
            ratio = width_error / width

            if ratio > MAXIMUM_RELATIVE_WIDTH_ERROR:
                messages.append(f"Peak {index}: the FWHM uncertainty is {100 * ratio:.0f}% of the width.")

        if math.isfinite(height) and math.isfinite(noise) and noise > 0:
            ratio = abs(height) / noise

            if ratio < MINIMUM_HEIGHT_TO_NOISE:
                messages.append(
                    f"Peak {index}: the height is {ratio:.1f} times the noise level, "
                    f"below {MINIMUM_HEIGHT_TO_NOISE:g}."
                )

    return messages
