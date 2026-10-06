import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..core.one_d_data_models import (
    BaselineResult,
)


def calculate_baseline(
    x_values,
    y_values,
    method: str,
    parameters: dict | None = None,
) -> BaselineResult:
    """Calculate baseline and corrected values for generic 1D data."""
    x = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    y = np.asarray(
        y_values,
        dtype=float,
    ).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "X and Y arrays must have equal length."
        )

    if x.size < 2:
        raise ValueError(
            "At least two data points are required."
        )

    if not np.all(
        np.isfinite(x)
    ) or not np.all(
        np.isfinite(y)
    ):
        raise ValueError(
            "Baseline calculation requires finite X and Y values."
        )

    selected_method = str(
        method
    ).strip()

    options = dict(
        parameters or {}
    )

    if selected_method == "None":
        baseline = np.zeros_like(
            y
        )

    elif selected_method == "Linear":
        baseline = _linear_baseline(
            x,
            y,
        )

    elif selected_method == "Polynomial":
        degree = int(
            options.get(
                "degree",
                2,
            )
        )

        baseline = _polynomial_baseline(
            x,
            y,
            degree,
        )

    elif selected_method == "ALS":
        smoothness = float(
            options.get(
                "lambda",
                1e6,
            )
        )

        asymmetry = float(
            options.get(
                "asymmetry",
                0.01,
            )
        )

        iterations = int(
            options.get(
                "iterations",
                10,
            )
        )

        baseline = _als_baseline(
            y,
            smoothness,
            asymmetry,
            iterations,
        )

    else:
        raise ValueError(
            f"Unsupported baseline method: {selected_method}"
        )

    return BaselineResult(
        method=selected_method,
        baseline_values=baseline,
        corrected_values=y - baseline,
        parameters=options,
    )


def _linear_baseline(
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Estimate a straight baseline from the first and last samples."""
    if x[0] == x[-1]:
        return np.full_like(
            y,
            np.mean(
                [
                    y[0],
                    y[-1],
                ]
            ),
        )

    slope = (
        y[-1] - y[0]
    ) / (
        x[-1] - x[0]
    )

    return y[0] + slope * (
        x - x[0]
    )


def _polynomial_baseline(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Estimate a polynomial baseline across the complete selected range."""
    maximum_degree = max(
        1,
        min(
            int(degree),
            x.size - 1,
        ),
    )

    coefficients = np.polyfit(
        x,
        y,
        maximum_degree,
    )

    return np.polyval(
        coefficients,
        x,
    )


def _als_baseline(
    y: np.ndarray,
    smoothness: float,
    asymmetry: float,
    iterations: int,
) -> np.ndarray:
    """Estimate asymmetric least-squares baseline."""
    point_count = y.size

    if point_count < 3:
        return _linear_baseline(
            np.arange(
                point_count,
                dtype=float,
            ),
            y,
        )

    if smoothness <= 0:
        raise ValueError(
            "ALS lambda must be greater than zero."
        )

    if not 0 < asymmetry < 1:
        raise ValueError(
            "ALS asymmetry must be between 0 and 1."
        )

    if iterations < 1:
        raise ValueError(
            "ALS iterations must be at least 1."
        )

    difference = sparse.diags(
        [
            np.ones(
                point_count - 2,
            ),
            -2
            * np.ones(
                point_count - 2,
            ),
            np.ones(
                point_count - 2,
            ),
        ],
        [
            0,
            1,
            2,
        ],
        shape=(
            point_count - 2,
            point_count,
        ),
    )

    penalty = smoothness * (
        difference.T @ difference
    )

    weights = np.ones(
        point_count
    )

    baseline = y.copy()

    for _ in range(iterations):
        weight_matrix = sparse.spdiags(
            weights,
            0,
            point_count,
            point_count,
        )

        baseline = spsolve(
            weight_matrix + penalty,
            weights * y,
        )

        weights = (
            asymmetry
            * (y > baseline)
            + (1.0 - asymmetry)
            * (y <= baseline)
        )

    return np.asarray(
        baseline,
        dtype=float,
    )