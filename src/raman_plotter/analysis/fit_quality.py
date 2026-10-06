
import numpy as np


def calculate_residual(y_raw, y_fit) -> np.ndarray:
    """Return pointwise measured-minus-fitted residuals."""
    raw = np.asarray(y_raw, dtype=float)
    fitted = np.asarray(y_fit, dtype=float)
    if raw.shape != fitted.shape:
        raise ValueError("Raw and fitted arrays must have the same shape")
    return raw - fitted


def calculate_rmse(residual) -> float:
    """Return root mean square error of residuals."""
    values = np.asarray(residual, dtype=float)
    return float(np.sqrt(np.mean(values ** 2)))


def calculate_r_squared(y_raw, y_fit) -> float:
    """Return coefficient of determination, or NaN for zero-variance data."""
    raw = np.asarray(y_raw, dtype=float)
    fitted = np.asarray(y_fit, dtype=float)
    if raw.shape != fitted.shape:
        raise ValueError("Raw and fitted arrays must have the same shape")
    total = np.sum((raw - np.mean(raw)) ** 2)
    if total == 0:
        return float("nan")
    return float(1.0 - np.sum((raw - fitted) ** 2) / total)


def validate_fit_parameters(parameters) -> bool:
    """Check that the fitted one-peak result is physically usable."""

    required = (
        "peak_amplitude",
        "peak_position",
        "fwhm",
        "peak_area",
    )

    if not all(key in parameters for key in required):
        return False

    if not all(
        np.isfinite(parameters[key])
        for key in required
    ):
        return False

    return (
        parameters["peak_amplitude"] > 0
        and parameters["fwhm"] > 0
        and parameters["peak_area"] > 0
    )


def classify_fit_status(
    parameters,
    metrics=None,
    thresholds=None,
) -> str:
    """Classify a fitted local peak."""
    metrics = metrics or {}
    thresholds = thresholds or {}

    if parameters is None:
        return "fit_failed"

    if not validate_fit_parameters(
        parameters
    ):
        return "invalid_parameters"

    minimum_amplitude = thresholds.get(
        "minimum_amplitude"
    )

    if (
        minimum_amplitude is not None
        and parameters["amplitude"]
        < float(minimum_amplitude)
    ):
        return "low_signal"

    r_squared = metrics.get(
        "r_squared"
    )

    if r_squared is None:
        return "fit_failed"

    if not np.isfinite(r_squared):
        return "fit_failed"

    minimum_r_squared = float(
        thresholds.get(
            "minimum_r_squared",
            0.85,
        )
    )

    if r_squared < minimum_r_squared:
        return "low_r_squared"

    return "valid"