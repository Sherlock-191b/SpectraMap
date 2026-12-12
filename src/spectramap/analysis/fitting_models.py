# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np


# ---------------------------------------------------------------------------
# Shared names and defaults
# ---------------------------------------------------------------------------

DEFAULT_MIXING = 0.5

_GAUSSIAN_AREA_FACTOR = float(np.sqrt(np.pi / (4.0 * np.log(2.0))))
_LORENTZIAN_AREA_FACTOR = float(np.pi / 2.0)

_BASELINE_ALIASES = {
    "none": "None",
    "constant": "Constant",
    "linear": "Linear",
    "polynomial degree 1": "Linear",
    "quadratic": "Polynomial degree 2",
    "polynomial degree 2": "Polynomial degree 2",
}


def normalize_baseline_name(baseline_type) -> str:
    """Return the canonical baseline name used by the analysis code.

    Accepts the user-facing names ("Quadratic") and the older internal
    names ("Polynomial degree 2", "Polynomial degree 1").
    """
    key = str(baseline_type).strip().lower()

    if key not in _BASELINE_ALIASES:
        raise ValueError(
            f"Unknown baseline type: {baseline_type}"
        )

    return _BASELINE_ALIASES[key]


def normalize_peak_direction(direction) -> str:
    """Return "Positive only", "Negative only" or "Positive and negative"."""
    key = str(direction).strip().lower()

    if key in {"positive only", "positive", "pos"}:
        return "Positive only"

    if key in {"negative only", "negative", "neg"}:
        return "Negative only"

    if key in {"positive and negative", "both", "auto"}:
        return "Positive and negative"

    raise ValueError(
        f"Unknown peak direction: {direction}"
    )


def direction_signs(direction) -> tuple[int, ...]:
    """Return the allowed peak signs (+1 for peaks, -1 for dips)."""
    name = normalize_peak_direction(direction)

    if name == "Positive only":
        return (1,)

    if name == "Negative only":
        return (-1,)

    return (1, -1)


def height_bounds(direction, limit: float) -> tuple[float, float]:
    """Return (lower, upper) bounds for a signed peak height."""
    limit = abs(float(limit))
    name = normalize_peak_direction(direction)

    if name == "Positive only":
        return 0.0, limit

    if name == "Negative only":
        return -limit, 0.0

    return -limit, limit


# ---------------------------------------------------------------------------
# Peak shapes: one FWHM, signed height, optional Lorentzian fraction
# ---------------------------------------------------------------------------

def peak_profile(
    x,
    shape: str,
    center: float,
    height: float,
    fwhm: float,
    mixing: float = DEFAULT_MIXING,
):
    """Evaluate one zero-baseline peak with a signed height.

    A negative height gives a dip. For "Pseudo-Voigt", mixing is the
    Lorentzian fraction (0 = Gaussian, 1 = Lorentzian) and both parts
    share the same FWHM.
    """
    x_values = np.asarray(x, dtype=float)
    width = max(abs(float(fwhm)), np.finfo(float).eps)
    offset = (x_values - float(center)) / width

    gaussian_part = np.exp(-4.0 * np.log(2.0) * offset ** 2)
    lorentzian_part = 1.0 / (1.0 + 4.0 * offset ** 2)

    if shape == "Gaussian":
        return float(height) * gaussian_part

    if shape == "Lorentzian":
        return float(height) * lorentzian_part

    if shape == "Pseudo-Voigt":
        eta = float(np.clip(mixing, 0.0, 1.0))
        return float(height) * (
            eta * lorentzian_part + (1.0 - eta) * gaussian_part
        )

    raise ValueError(
        f"Unknown fitting model: {shape}"
    )


def _area_per_height_and_width(shape: str, mixing: float) -> float:
    """Return area divided by (height * FWHM) for a peak shape."""
    if shape == "Gaussian":
        return _GAUSSIAN_AREA_FACTOR

    if shape == "Lorentzian":
        return _LORENTZIAN_AREA_FACTOR

    if shape == "Pseudo-Voigt":
        eta = float(np.clip(mixing, 0.0, 1.0))
        return (
            eta * _LORENTZIAN_AREA_FACTOR
            + (1.0 - eta) * _GAUSSIAN_AREA_FACTOR
        )

    raise ValueError(
        f"Unknown fitting model: {shape}"
    )


def peak_area(
    shape: str,
    height: float,
    fwhm: float,
    mixing: float = DEFAULT_MIXING,
) -> float:
    """Return the analytical signed area of one peak above its baseline."""
    return float(
        float(height)
        * abs(float(fwhm))
        * _area_per_height_and_width(shape, mixing)
    )


def peak_area_error(
    shape: str,
    height: float,
    fwhm: float,
    mixing: float,
    covariance,
):
    """Propagate the fit covariance into a 1-sigma area uncertainty.

    covariance is the covariance of (height, fwhm) as a 2x2 array, or of
    (height, fwhm, mixing) as a 3x3 array when the mixing is a free
    parameter. Returns None when it cannot be calculated.
    """
    if covariance is None:
        return None

    cov = np.asarray(covariance, dtype=float)

    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        return None

    if cov.shape[0] not in (2, 3) or not np.all(np.isfinite(cov)):
        return None

    width = abs(float(fwhm))
    factor = _area_per_height_and_width(shape, mixing)

    gradient = [
        width * factor,
        float(height) * factor,
    ]

    if cov.shape[0] == 3:
        if shape == "Pseudo-Voigt":
            gradient.append(
                float(height)
                * width
                * (_LORENTZIAN_AREA_FACTOR - _GAUSSIAN_AREA_FACTOR)
            )
        else:
            gradient.append(0.0)

    gradient = np.asarray(gradient, dtype=float)
    variance = float(gradient @ cov @ gradient)

    if not np.isfinite(variance) or variance < 0.0:
        return None

    return float(np.sqrt(variance))


# ---------------------------------------------------------------------------
# Legacy peak functions (kept until every caller uses peak_profile)
# ---------------------------------------------------------------------------

def lorentzian(x, amplitude, center, fwhm, baseline):
    """Evaluate a Lorentzian peak with the specified FWHM."""
    x = np.asarray(x, dtype=float)
    width = max(float(fwhm), np.finfo(float).eps)
    return baseline + amplitude / (1.0 + (2.0 * (x - center) / width) ** 2)


def gaussian(x, amplitude, center, fwhm, baseline):
    """Evaluate a Gaussian peak with the specified FWHM."""
    x = np.asarray(x, dtype=float)
    width = max(float(fwhm), np.finfo(float).eps)
    return baseline + amplitude * np.exp(-4.0 * np.log(2.0) * ((x - center) / width) ** 2)


def pseudo_voigt(x, amplitude, center, gaussian_width, lorentzian_width, mixing_parameter, baseline):
    """Evaluate a weighted Gaussian/Lorentzian pseudo-Voigt peak (legacy two-width form)."""
    eta = float(np.clip(mixing_parameter, 0.0, 1.0))
    gaussian_part = gaussian(x, amplitude, center, gaussian_width, 0.0)
    lorentzian_part = lorentzian(x, amplitude, center, lorentzian_width, 0.0)
    return baseline + eta * lorentzian_part + (1.0 - eta) * gaussian_part


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def evaluate_baseline(
    x,
    center: float,
    baseline_type: str,
    baseline: float = 0.0,
    slope: float = 0.0,
    curvature: float = 0.0,
):
    """Evaluate a baseline expressed relative to a reference position."""
    x_values = np.asarray(
        x,
        dtype=float,
    )

    relative_x = x_values - float(center)

    name = normalize_baseline_name(baseline_type)

    if name == "None":
        return np.zeros_like(
            x_values,
            dtype=float,
        )

    if name == "Constant":
        return np.full_like(
            x_values,
            float(baseline),
            dtype=float,
        )

    if name == "Linear":
        return (
            float(baseline)
            + float(slope) * relative_x
        )

    return (
        float(baseline)
        + float(slope) * relative_x
        + float(curvature) * relative_x ** 2
    )


def baseline_parameter_names(
    baseline_type: str,
) -> list[str]:
    """Return fitted baseline parameter names."""
    name = normalize_baseline_name(baseline_type)

    if name == "None":
        return []

    if name == "Constant":
        return [
            "baseline",
        ]

    if name == "Linear":
        return [
            "baseline",
            "baseline_slope",
        ]

    return [
        "baseline",
        "baseline_slope",
        "baseline_curvature",
    ]


# ---------------------------------------------------------------------------
# Legacy FWHM and area (two-width pseudo-Voigt; removed after migration)
# ---------------------------------------------------------------------------

def calculate_fwhm(parameters, model_name: str) -> float:
    """Return the full width at half maximum of a fitted peak."""
    if model_name in {"Lorentzian", "Gaussian"}:
        value = float(parameters["fwhm"])

        if value <= 0:
            raise ValueError(
                "FWHM must be positive"
            )

        return value

    if model_name != "Pseudo-Voigt":
        raise ValueError(
            f"Unknown fitting model: {model_name}"
        )

    amplitude = float(parameters["amplitude"])
    center = float(parameters["center"])
    gaussian_width = float(
        parameters["gaussian_width"]
    )
    lorentzian_width = float(
        parameters["lorentzian_width"]
    )
    mixing_parameter = float(
        parameters["mixing_parameter"]
    )
    baseline = float(parameters["baseline"])

    if amplitude <= 0:
        raise ValueError(
            "Pseudo-Voigt amplitude must be positive"
        )

    if gaussian_width <= 0:
        raise ValueError(
            "Gaussian width must be positive"
        )

    if lorentzian_width <= 0:
        raise ValueError(
            "Lorentzian width must be positive"
        )

    maximum_width = max(
        gaussian_width,
        lorentzian_width,
    )

    x_values = np.linspace(
        center - 5.0 * maximum_width,
        center + 5.0 * maximum_width,
        4001,
    )

    y_values = pseudo_voigt(
        x_values,
        amplitude,
        center,
        gaussian_width,
        lorentzian_width,
        mixing_parameter,
        baseline,
    )

    half_maximum = baseline + amplitude / 2.0

    above_half_maximum = (
        y_values >= half_maximum
    )

    indices = np.flatnonzero(
        above_half_maximum
    )

    if indices.size < 2:
        raise ValueError(
            "Could not determine pseudo-Voigt FWHM"
        )

    left_index = indices[0]
    right_index = indices[-1]

    left_x = np.interp(
        half_maximum,
        y_values[:left_index + 1],
        x_values[:left_index + 1],
    )

    right_x = np.interp(
        half_maximum,
        y_values[right_index:][::-1],
        x_values[right_index:][::-1],
    )

    fwhm = float(right_x - left_x)

    if fwhm <= 0 or not np.isfinite(fwhm):
        raise ValueError(
            "Pseudo-Voigt FWHM must be positive"
        )

    return fwhm


def calculate_peak_area(parameters, model_name: str) -> float:
    """Return analytical area above baseline for a fitted peak."""
    amplitude = float(parameters["amplitude"])
    if model_name == "Lorentzian":
        return float(np.pi * amplitude * parameters["fwhm"] / 2.0)
    if model_name == "Gaussian":
        return float(amplitude * parameters["fwhm"] * np.sqrt(np.pi / (4.0 * np.log(2.0))))
    if model_name == "Pseudo-Voigt":
        eta = float(np.clip(parameters["mixing_parameter"], 0.0, 1.0))
        lorentz_area = np.pi * amplitude * parameters["lorentzian_width"] / 2.0
        gaussian_area = amplitude * parameters["gaussian_width"] * np.sqrt(np.pi / (4.0 * np.log(2.0)))
        return float(eta * lorentz_area + (1.0 - eta) * gaussian_area)
    raise ValueError(f"Unknown fitting model: {model_name}")