# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


from ..core.one_d_data_models import (
    BaselineResult,
)
from .fitting_models import (
    normalize_peak_direction,
)


_ASLS_NAMES = {
    "ALS",
    "AsLS",
}


def calculate_baseline(
    x_values,
    y_values,
    method: str,
    parameters: dict | None = None,
) -> BaselineResult:
    """Calculate baseline and corrected values for generic 1D data.

    Methods: "None", "Linear", "Polynomial" and "AsLS" ("ALS" is accepted
    as an older name). Optional parameters:

    - Linear: edge_points (samples averaged at each end).
    - Polynomial: degree, iterative (default True), iterations,
      tolerance, direction.
    - AsLS: lambda, asymmetry, iterations, direction.

    direction is "Positive only" (peaks rise above the baseline, the
    default), "Negative only" (dips fall below it) or
    "Positive and negative".
    """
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


    direction = normalize_peak_direction(
        options.get(
            "direction",
            "Positive only",
        )
    )


    if selected_method == "None":
        baseline = np.zeros_like(
            y
        )


    elif selected_method == "Linear":
        baseline = _linear_baseline(
            x,
            y,
            edge_points=options.get(
                "edge_points",
                None,
            ),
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
            iterative=bool(
                options.get(
                    "iterative",
                    True,
                )
            ),
            iterations=int(
                options.get(
                    "iterations",
                    100,
                )
            ),
            tolerance=float(
                options.get(
                    "tolerance",
                    1e-3,
                )
            ),
            direction=direction,
        )


    elif selected_method in _ASLS_NAMES:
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
            x,
            y,
            smoothness,
            asymmetry,
            iterations,
            direction,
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
    edge_points: int | None = None,
) -> np.ndarray:
    """Estimate a straight baseline from the two ends of the data.

    The average of a few samples at each end is used, so noise on a
    single end point does not tilt the line.
    """
    order = np.argsort(
        x,
        kind="stable",
    )

    sorted_x = x[order]
    sorted_y = y[order]

    if edge_points is None:
        edge_points = int(
            np.clip(
                round(0.01 * x.size),
                1,
                10,
            )
        )

    count = int(
        max(
            1,
            min(
                int(edge_points),
                x.size // 2,
            ),
        )
    )

    left_x = float(np.mean(sorted_x[:count]))
    right_x = float(np.mean(sorted_x[-count:]))
    left_y = float(np.mean(sorted_y[:count]))
    right_y = float(np.mean(sorted_y[-count:]))

    if right_x == left_x:
        return np.full_like(
            y,
            np.mean(
                [
                    left_y,
                    right_y,
                ]
            ),
        )

    slope = (
        right_y - left_y
    ) / (
        right_x - left_x
    )

    return left_y + slope * (
        x - left_x
    )



def _normalized_axis(
    x: np.ndarray,
) -> np.ndarray:
    """Map X linearly onto [-1, 1] for a well-conditioned polynomial fit."""
    low = float(np.min(x))
    span = float(np.max(x)) - low

    if span <= 0.0:
        return np.zeros_like(
            x,
            dtype=float,
        )

    return 2.0 * (x - low) / span - 1.0



def _polynomial_baseline(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    iterative: bool = True,
    iterations: int = 100,
    tolerance: float = 1e-3,
    direction: str = "Positive only",
) -> np.ndarray:
    """Estimate a polynomial baseline across the selected range.

    With iterative=True the fit is repeated while the data are clipped to
    the current fit (above it for peaks, below it for dips), so strong
    peaks do not pull the baseline toward them.
    """
    maximum_degree = max(
        0,
        min(
            int(degree),
            x.size - 1,
        ),
    )

    axis = _normalized_axis(
        x
    )

    coefficients = np.polyfit(
        axis,
        y,
        maximum_degree,
    )

    baseline = np.polyval(
        coefficients,
        axis,
    )

    if not iterative or direction == "Positive and negative":
        return baseline

    working = y.copy()

    for _ in range(max(1, int(iterations))):
        if direction == "Negative only":
            working = np.maximum(
                working,
                baseline,
            )

        else:
            working = np.minimum(
                working,
                baseline,
            )

        coefficients = np.polyfit(
            axis,
            working,
            maximum_degree,
        )

        updated = np.polyval(
            coefficients,
            axis,
        )

        change = np.linalg.norm(
            updated - baseline
        )

        scale = max(
            np.linalg.norm(
                baseline
            ),
            np.finfo(float).eps,
        )

        baseline = updated

        if change / scale < float(tolerance):
            break

    return baseline



def _als_baseline(
    x: np.ndarray,
    y: np.ndarray,
    smoothness: float,
    asymmetry: float,
    iterations: int,
    direction: str = "Positive only",
) -> np.ndarray:
    """Estimate an asymmetric least-squares (AsLS) baseline.

    Data with unevenly spaced X values are resampled onto an even grid
    for the calculation and the result is interpolated back.
    """
    point_count = y.size


    if point_count < 3:
        return _linear_baseline(
            x,
            y,
        )


    if smoothness <= 0:
        raise ValueError(
            "AsLS lambda must be greater than zero."
        )


    if not 0 < asymmetry < 1:
        raise ValueError(
            "AsLS asymmetry must be between 0 and 1."
        )


    if iterations < 1:
        raise ValueError(
            "AsLS iterations must be at least 1."
        )


    order = np.argsort(
        x,
        kind="stable",
    )

    sorted_x = x[order]
    sorted_y = y[order]

    spacing = np.diff(
        sorted_x
    )

    median_spacing = float(
        np.median(spacing)
    )

    uniform = bool(
        median_spacing > 0.0
        and np.max(
            np.abs(
                spacing - median_spacing
            )
        )
        <= 1e-3 * median_spacing
    )

    if uniform:
        grid_x = sorted_x
        grid_y = sorted_y

    else:
        grid_x = np.linspace(
            sorted_x[0],
            sorted_x[-1],
            point_count,
        )

        grid_y = np.interp(
            grid_x,
            sorted_x,
            sorted_y,
        )

    grid_baseline = _als_uniform(
        grid_y,
        smoothness,
        asymmetry,
        iterations,
        direction,
    )

    if uniform:
        sorted_baseline = grid_baseline

    else:
        sorted_baseline = np.interp(
            sorted_x,
            grid_x,
            grid_baseline,
        )

    baseline = np.empty_like(
        sorted_baseline
    )

    baseline[order] = sorted_baseline

    return baseline



def _als_uniform(
    y: np.ndarray,
    smoothness: float,
    asymmetry: float,
    iterations: int,
    direction: str,
) -> np.ndarray:
    """Run the AsLS iterations on evenly spaced data."""
    point_count = y.size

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

    for _ in range(int(iterations)):
        system = (
            sparse.diags(
                weights,
                0,
                format="csc",
            )
            + penalty
        ).tocsc()

        baseline = spsolve(
            system,
            weights * y,
        )

        if direction == "Negative only":
            new_weights = (
                asymmetry
                * (y < baseline)
                + (1.0 - asymmetry)
                * (y >= baseline)
            )

        elif direction == "Positive and negative":
            new_weights = np.full(
                point_count,
                0.5,
            )

        else:
            new_weights = (
                asymmetry
                * (y > baseline)
                + (1.0 - asymmetry)
                * (y <= baseline)
            )

        if np.array_equal(
            new_weights,
            weights,
        ):
            break

        weights = new_weights

    return np.asarray(
        baseline,
        dtype=float,
    )