"""One-dimensional fit statistics (compatibility module).

The calculations live in fit_statistics.py. This module keeps the names
that older code imports.
"""

import numpy as np

from .fit_statistics import (
    calculate_aic,
    calculate_aicc,
    calculate_adjusted_r_squared,
    calculate_bic,
    calculate_durbin_watson,
    calculate_r_squared,
    calculate_residual_variance,
    calculate_rmse,
    calculate_rss,
)
from .fit_statistics import (
    calculate_fit_statistics as _calculate_fit_statistics,
    calculate_reduced_chi_squared as _calculate_reduced_chi_squared,
)


__all__ = [
    "calculate_aic",
    "calculate_aicc",
    "calculate_adjusted_r_squared",
    "calculate_bic",
    "calculate_durbin_watson",
    "calculate_fit_statistics",
    "calculate_r_squared",
    "calculate_reduced_chi_squared",
    "calculate_residual_variance",
    "calculate_rmse",
    "calculate_rss",
    "compare_candidate_models",
]


def calculate_reduced_chi_squared(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> float:
    """Return reduced chi squared.

    Without pointwise uncertainties this is the unweighted residual
    variance (RSS divided by the degrees of freedom), as before.
    """
    if uncertainties is None:
        return calculate_residual_variance(
            y_raw,
            y_fit,
            parameter_count,
        )

    return _calculate_reduced_chi_squared(
        y_raw,
        y_fit,
        parameter_count,
        uncertainties,
    )


def calculate_fit_statistics(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> dict[str, float | int]:
    """Return all standard one-dimensional fit-quality statistics."""
    statistics = _calculate_fit_statistics(
        y_raw,
        y_fit,
        parameter_count,
        uncertainties,
    )

    statistics["reduced_chi_squared"] = calculate_reduced_chi_squared(
        y_raw,
        y_fit,
        parameter_count,
        uncertainties,
    )

    return statistics


_ACCEPTED_FIT_STATUSES = {
    "valid",
    "success",
}


def compare_candidate_models(
    results,
):
    """Return the successful candidate result with the lowest finite BIC."""
    valid_results = []

    for result in results:
        if result is None:
            continue

        fit_status = getattr(
            result,
            "fit_status",
            None,
        )

        bic = getattr(
            result,
            "bic",
            None,
        )

        if fit_status not in _ACCEPTED_FIT_STATUSES:
            continue

        if bic is None:
            continue

        if not np.isfinite(
            bic
        ):
            continue

        valid_results.append(
            result
        )

    if not valid_results:
        return None

    return min(
        valid_results,
        key=lambda result: result.bic,
    )