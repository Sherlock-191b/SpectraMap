import math

import numpy as np


def _validate_fit_arrays(
    y_raw,
    y_fit,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching finite one-dimensional raw and fitted arrays."""
    raw = np.asarray(
        y_raw,
        dtype=float,
    ).reshape(-1)

    fitted = np.asarray(
        y_fit,
        dtype=float,
    ).reshape(-1)

    if raw.size != fitted.size:
        raise ValueError(
            "Raw and fitted arrays must have "
            "the same length"
        )

    if raw.size == 0:
        raise ValueError(
            "Raw and fitted arrays cannot be empty"
        )

    if not np.all(
        np.isfinite(raw)
    ):
        raise ValueError(
            "Raw data contain non-finite values"
        )

    if not np.all(
        np.isfinite(fitted)
    ):
        raise ValueError(
            "Fitted data contain non-finite values"
        )

    return raw, fitted


def calculate_rss(
    y_raw,
    y_fit,
) -> float:
    """Return residual sum of squares."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    residual = raw - fitted

    return float(
        np.sum(
            residual ** 2
        )
    )


def calculate_rmse(
    y_raw,
    y_fit,
) -> float:
    """Return root mean square error."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    residual = raw - fitted

    return float(
        np.sqrt(
            np.mean(
                residual ** 2
            )
        )
    )


def calculate_r_squared(
    y_raw,
    y_fit,
) -> float:
    """Return coefficient of determination R²."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    total_sum_of_squares = np.sum(
        (
            raw
            - np.mean(raw)
        ) ** 2
    )

    if total_sum_of_squares <= 0:
        return float("nan")

    residual_sum_of_squares = np.sum(
        (
            raw - fitted
        ) ** 2
    )

    return float(
        1.0
        - residual_sum_of_squares
        / total_sum_of_squares
    )


def calculate_reduced_chi_squared(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> float:
    """Return reduced chi² using optional pointwise uncertainties."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    parameter_count = int(
        parameter_count
    )

    degrees_of_freedom = (
        raw.size
        - parameter_count
    )

    if degrees_of_freedom <= 0:
        return float("nan")

    residual = raw - fitted

    if uncertainties is None:
        numerator = np.sum(
            residual ** 2
        )

    else:
        sigma = np.asarray(
            uncertainties,
            dtype=float,
        ).reshape(-1)

        if sigma.size != raw.size:
            raise ValueError(
                "Uncertainty array must have "
                "the same length as raw data"
            )

        if not np.all(
            np.isfinite(sigma)
        ):
            raise ValueError(
                "Uncertainties must be finite"
            )

        if np.any(sigma <= 0):
            raise ValueError(
                "Uncertainties must be positive"
            )

        numerator = np.sum(
            (
                residual / sigma
            ) ** 2
        )

    return float(
        numerator
        / degrees_of_freedom
    )


def calculate_aic(
    y_raw,
    y_fit,
    parameter_count: int,
) -> float:
    """Return Akaike information criterion for a least-squares fit."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    parameter_count = int(
        parameter_count
    )

    point_count = raw.size

    rss = calculate_rss(
        raw,
        fitted,
    )

    if rss <= 0:
        return float("-inf")

    return float(
        point_count
        * math.log(
            rss / point_count
        )
        + 2.0 * parameter_count
    )


def calculate_bic(
    y_raw,
    y_fit,
    parameter_count: int,
) -> float:
    """Return Bayesian information criterion for a least-squares fit."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    parameter_count = int(
        parameter_count
    )

    point_count = raw.size

    rss = calculate_rss(
        raw,
        fitted,
    )

    if rss <= 0:
        return float("-inf")

    return float(
        point_count
        * math.log(
            rss / point_count
        )
        + parameter_count
        * math.log(
            point_count
        )
    )


def calculate_fit_statistics(
    y_raw,
    y_fit,
    parameter_count: int,
    uncertainties=None,
) -> dict[str, float | int]:
    """Return all standard one-dimensional fit-quality statistics."""
    raw, fitted = _validate_fit_arrays(
        y_raw,
        y_fit,
    )

    parameter_count = int(
        parameter_count
    )

    return {
        "point_count": int(
            raw.size
        ),

        "parameter_count": parameter_count,

        "degrees_of_freedom": int(
            raw.size
            - parameter_count
        ),

        "rss": calculate_rss(
            raw,
            fitted,
        ),

        "rmse": calculate_rmse(
            raw,
            fitted,
        ),

        "r_squared": calculate_r_squared(
            raw,
            fitted,
        ),

        "reduced_chi_squared": (
            calculate_reduced_chi_squared(
                raw,
                fitted,
                parameter_count,
                uncertainties,
            )
        ),

        "aic": calculate_aic(
            raw,
            fitted,
            parameter_count,
        ),

        "bic": calculate_bic(
            raw,
            fitted,
            parameter_count,
        ),
    }


def compare_candidate_models(
    results,
):
    """Return the valid candidate result with the lowest finite BIC."""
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

        if fit_status != "valid":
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