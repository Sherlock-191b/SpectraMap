from collections.abc import Mapping

import numpy as np

from scipy.optimize import curve_fit

from ..core.one_d_data_models import (
    BaselineResult,
    DetectedPeak,
    OneDDataset,
    OneDPeakFitResult,
    OneDPeakResult,
    ROISelection,
)
from .fitting_models import (
    gaussian,
    lorentzian,
    pseudo_voigt,
)
from .one_d_roi import (
    extract_roi,
    validate_roi,
)
from .one_d_statistics import (
    calculate_fit_statistics,
)


VALID_ONE_D_MODELS = {
    "Gaussian",
    "Lorentzian",
    "Pseudo-Voigt",
}

VALID_ONE_D_BASELINES = {
    "None",
    "Constant",
    "Linear",
    "Polynomial degree 1",
    "Polynomial degree 2",
}


def _validate_xy_arrays(
    x_values,
    y_values,
    minimum_points: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate finite one-dimensional fitting arrays."""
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
            "X and Y arrays must have the same length"
        )

    if x.size < int(minimum_points):
        raise ValueError(
            f"At least {minimum_points} data points "
            "are required for fitting"
        )

    if not np.all(
        np.isfinite(x)
    ):
        raise ValueError(
            "X values must be finite"
        )

    if not np.all(
        np.isfinite(y)
    ):
        raise ValueError(
            "Y values must be finite"
        )

    if np.any(
        np.diff(x) == 0
    ):
        raise ValueError(
            "X values must not contain duplicates"
        )

    return x, y


def _sort_xy_if_needed(
    x_values,
    y_values,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X/Y data sorted in increasing X order."""
    x, y = _validate_xy_arrays(
        x_values,
        y_values,
    )

    order = np.argsort(
        x
    )

    return (
        x[order],
        y[order],
    )


def _validate_model_name(
    model_name: str,
) -> str:
    """Validate and return a supported peak model name."""
    value = str(
        model_name
    ).strip()

    if value not in VALID_ONE_D_MODELS:
        raise ValueError(
            f"Unsupported peak model: {value}"
        )

    return value


def _validate_baseline_type(
    baseline_type: str,
) -> str:
    """Validate and return a supported fitting baseline type."""
    value = str(
        baseline_type
    ).strip()

    if value not in VALID_ONE_D_BASELINES:
        raise ValueError(
            f"Unsupported fitting baseline: {value}"
        )

    return value


def select_fit_data(
    dataset: OneDDataset,
    roi: ROISelection | None = None,
    baseline_result: BaselineResult | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X/Y data for full dataset or active ROI fitting."""
    if dataset is None:
        raise ValueError(
            "A dataset is required for fitting"
        )

    x_values = dataset.x_values
    y_values = dataset.y_values

    if (
        baseline_result is not None
        and baseline_result.corrected_values is not None
    ):
        corrected = np.asarray(
            baseline_result.corrected_values,
            dtype=float,
        ).reshape(-1)

        if corrected.size != dataset.point_count:
            raise ValueError(
                "Corrected data length does not match "
                "the imported dataset"
            )

        y_values = corrected

    if roi is None:
        return _sort_xy_if_needed(
            x_values,
            y_values,
        )

    validation = validate_roi(
        roi,
        x_values,
        minimum_points=5,
    )

    if not validation.valid:
        raise ValueError(
            validation.message
        )

    selected_x, selected_y = extract_roi(
        x_values,
        y_values,
        roi,
    )

    return _sort_xy_if_needed(
        selected_x,
        selected_y,
    )


def _evaluate_baseline(
    x_values,
    center: float,
    baseline_type: str,
    baseline: float = 0.0,
    slope: float = 0.0,
    curvature: float = 0.0,
) -> np.ndarray:
    """Evaluate a local baseline centered on the fitted peak center."""
    x = np.asarray(
        x_values,
        dtype=float,
    )

    relative_x = x - float(center)

    if baseline_type == "None":
        return