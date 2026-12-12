# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import warnings as python_warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks

from ..core.constants import MAXIMUM_MANUAL_PEAKS
from ..core.one_d_models import (
    OneDPeakFitResult,
    OneDPeakResult,
)
from .fit_statistics import (
    calculate_adjusted_r_squared,
    calculate_durbin_watson,
    estimate_residual_noise,
)
from .fitting_models import (
    DEFAULT_MIXING,
    direction_signs,
    height_bounds,
    normalize_baseline_name,
    normalize_peak_direction,
    peak_area,
    peak_area_error,
    peak_profile,
)


_EPS = np.finfo(float).eps

_PEAK_MODELS = (
    "Gaussian",
    "Lorentzian",
    "Pseudo-Voigt",
)


# ---------------------------------------------------------------------------
# Parameter layout
#
# Each peak uses 3 values (center, height, fwhm), or 4 for the Pseudo-Voigt
# shape (center, height, fwhm, mixing). The baseline coefficients follow the
# peaks. The baseline is written in a scaled coordinate
# u = (x - x0) / half_span, which runs from -1 to 1 across the fitted range.
# ---------------------------------------------------------------------------

def _stride(model_name: str) -> int:
    """Return the number of parameters used by one peak."""
    return 4 if model_name == "Pseudo-Voigt" else 3


def _baseline_axis(x: np.ndarray) -> tuple[float, float]:
    """Return the centre and half-span used for the baseline coordinate."""
    x_min = float(np.min(x))
    x_max = float(np.max(x))

    return (
        0.5 * (x_min + x_max),
        max(0.5 * (x_max - x_min), _EPS),
    )


def _baseline_values(
    x,
    coefficients,
    baseline_mode: str,
    x0: float,
    half: float,
) -> np.ndarray:
    """Evaluate the baseline from its coefficients."""
    u = (np.asarray(x, dtype=float) - x0) / half

    if baseline_mode == "None":
        return np.zeros_like(u)

    if baseline_mode == "Constant":
        return np.full_like(u, float(coefficients[0]))

    if baseline_mode == "Linear":
        return float(coefficients[0]) + float(coefficients[1]) * u

    if baseline_mode == "Polynomial degree 2":
        return (
            float(coefficients[0])
            + float(coefficients[1]) * u
            + float(coefficients[2]) * u ** 2
        )

    raise ValueError(
        f"Unsupported baseline mode: {baseline_mode}"
    )


def _evaluate_model(
    x,
    parameters,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
    x0: float,
    half: float,
) -> np.ndarray:
    """Evaluate the sum of all peaks and the baseline."""
    x_values = np.asarray(x, dtype=float)
    stride = _stride(model_name)
    result = np.zeros_like(x_values)

    for index in range(peak_count):
        offset = index * stride
        mixing = (
            parameters[offset + 3]
            if stride == 4
            else DEFAULT_MIXING
        )

        result += peak_profile(
            x_values,
            model_name,
            parameters[offset],
            parameters[offset + 1],
            parameters[offset + 2],
            mixing,
        )

    result += _baseline_values(
        x_values,
        parameters[peak_count * stride:],
        baseline_mode,
        x0,
        half,
    )

    return result


def _jacobian(
    x,
    parameters,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
    x0: float,
    half: float,
) -> np.ndarray:
    """Return the analytical Jacobian of the model (points x parameters)."""
    x_values = np.asarray(x, dtype=float)
    stride = _stride(model_name)
    matrix = np.zeros((x_values.size, len(parameters)))
    ln2 = np.log(2.0)

    for index in range(peak_count):
        offset = index * stride
        center = parameters[offset]
        height = parameters[offset + 1]
        width = max(abs(parameters[offset + 2]), _EPS)

        if model_name == "Gaussian":
            eta = 0.0
        elif model_name == "Lorentzian":
            eta = 1.0
        else:
            eta = float(np.clip(parameters[offset + 3], 0.0, 1.0))

        u = (x_values - center) / width
        gaussian = np.exp(-4.0 * ln2 * u ** 2)
        lorentzian = 1.0 / (1.0 + 4.0 * u ** 2)

        shape = eta * lorentzian + (1.0 - eta) * gaussian

        d_center = (
            eta * lorentzian ** 2 * 8.0 * u / width
            + (1.0 - eta) * gaussian * 8.0 * ln2 * u / width
        )
        d_width = (
            eta * lorentzian ** 2 * 8.0 * u ** 2 / width
            + (1.0 - eta) * gaussian * 8.0 * ln2 * u ** 2 / width
        )

        matrix[:, offset] = height * d_center
        matrix[:, offset + 1] = shape
        matrix[:, offset + 2] = height * d_width

        if stride == 4:
            matrix[:, offset + 3] = height * (lorentzian - gaussian)

    start = peak_count * stride
    u_base = (x_values - x0) / half

    if baseline_mode in ("Constant", "Linear", "Polynomial degree 2"):
        matrix[:, start] = 1.0

    if baseline_mode in ("Linear", "Polynomial degree 2"):
        matrix[:, start + 1] = u_base

    if baseline_mode == "Polynomial degree 2":
        matrix[:, start + 2] = u_base ** 2

    return matrix


def _peak_profile(
    x: np.ndarray,
    center: float,
    height: float,
    fwhm: float,
    model_name: str,
    mixing: float = DEFAULT_MIXING,
) -> np.ndarray:
    """Evaluate one height-based peak profile."""
    return peak_profile(
        x,
        model_name,
        center,
        height,
        fwhm,
        mixing,
    )


def _peak_area(
    height: float,
    fwhm: float,
    model_name: str,
    mixing: float = DEFAULT_MIXING,
) -> float:
    """Calculate analytical area for the height/FWHM peak parameterization."""
    try:
        return peak_area(model_name, height, fwhm, mixing)

    except ValueError:
        return float("nan")


def _baseline_from_parameters(
    x: np.ndarray,
    parameters,
    baseline_mode: str,
    peak_count: int,
    stride: int = 3,
    x0: float | None = None,
    half: float | None = None,
) -> np.ndarray:
    """Evaluate the fitting baseline from the trailing parameters."""
    x_values = np.asarray(x, dtype=float)

    if x0 is None or half is None:
        x0, half = _baseline_axis(x_values)

    return _baseline_values(
        x_values,
        parameters[peak_count * stride:],
        normalize_baseline_name(baseline_mode),
        x0,
        half,
    )


def _combined_model_function(
    model_name: str,
    baseline_mode: str,
    peak_count: int,
    x0: float | None = None,
    half: float | None = None,
):
    """Return a callable sum of the selected peak components and baseline."""
    mode = normalize_baseline_name(baseline_mode)

    def model(x, *parameters):
        x_values = np.asarray(x, dtype=float)

        if x0 is None or half is None:
            centre, span = _baseline_axis(x_values)
        else:
            centre, span = x0, half

        return _evaluate_model(
            x_values,
            parameters,
            model_name,
            mode,
            peak_count,
            centre,
            span,
        )

    return model


def _component_curves(
    x: np.ndarray,
    parameters,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
) -> list[np.ndarray]:
    """Return individually evaluated fitted peak curves."""
    stride = _stride(model_name)
    curves = []

    for index in range(peak_count):
        offset = index * stride
        mixing = (
            parameters[offset + 3]
            if stride == 4
            else DEFAULT_MIXING
        )

        curves.append(
            _peak_profile(
                x,
                parameters[offset],
                parameters[offset + 1],
                parameters[offset + 2],
                model_name,
                mixing,
            )
        )

    return curves


def _baseline_curve(
    x: np.ndarray,
    parameters,
    baseline_mode: str,
    peak_count: int,
    stride: int = 3,
    x0: float | None = None,
    half: float | None = None,
) -> np.ndarray:
    """Return the fitting baseline curve."""
    return _baseline_from_parameters(
        x,
        parameters,
        baseline_mode,
        peak_count,
        stride,
        x0,
        half,
    )


# ---------------------------------------------------------------------------
# Main fitting entry point
# ---------------------------------------------------------------------------

def fit_multiple_peaks(
    x_values,
    y_values,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
    seed_centers: list[float] | None = None,
    seed_center_sets: list[list[float]] | None = None,
    *,
    peak_direction: str = "Positive only",
    seed_parameters: list[dict] | None = None,
    maximum_evaluations: int = 600,
) -> OneDPeakFitResult:
    """Fit one shared peak shape to a 1D region.

    seed_centers / seed_center_sets work as before. seed_parameters is an
    optional list with one dictionary per peak, using the keys center
    (required), height, fwhm, mixing and the flags fixed_center,
    fixed_height, fixed_fwhm and fixed_mixing. A fixed value is held
    constant during the fit.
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

    if x.size < 8:
        raise ValueError(
            "At least eight points are required for fitting."
        )

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError(
            "Fitting requires finite X and Y values."
        )

    requested_count = int(peak_count)

    if requested_count < 1 or requested_count > MAXIMUM_MANUAL_PEAKS:
        raise ValueError(
            "Peak count must be between 1 and "
            f"{MAXIMUM_MANUAL_PEAKS}."
        )

    selected_model = str(model_name).strip()

    if selected_model not in _PEAK_MODELS:
        raise ValueError(
            f"Unsupported peak model: {selected_model}"
        )

    requested_baseline = str(baseline_mode).strip()
    selected_baseline = normalize_baseline_name(requested_baseline)
    direction = normalize_peak_direction(peak_direction)

    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]

    stride = _stride(selected_model)
    x0, half = _baseline_axis(x)

    mixings = None
    fixed_flags = None

    if seed_parameters is not None:
        guesses, mixings, fixed_flags = _guesses_from_seed_parameters(
            x,
            y,
            seed_parameters,
            requested_count,
            direction,
        )

    elif seed_centers is not None:
        guesses = _guesses_from_seed_centers(
            x,
            y,
            seed_centers,
            requested_count,
            direction,
        )

    else:
        guesses = _initial_peak_guesses(
            x,
            y,
            requested_count,
            direction,
        )

    initial_parameters, lower_bounds, upper_bounds = (
        _initial_parameters_and_bounds(
            x,
            y,
            guesses,
            selected_baseline,
            selected_model,
            direction,
            mixings,
        )
    )

    parameter_count = len(initial_parameters)

    if x.size <= parameter_count:
        raise ValueError(
            "Not enough points for the requested "
            "number of peaks."
        )

    free_mask = np.ones(parameter_count, dtype=bool)

    if fixed_flags is not None:
        names = ("center", "height", "fwhm", "mixing")[:stride]

        for index, flags in enumerate(fixed_flags):
            for position, name in enumerate(names):
                if flags[name]:
                    free_mask[index * stride + position] = False

    free_count = int(np.count_nonzero(free_mask))

    def model_function(x_data, *parameters):
        return _evaluate_model(
            x_data,
            parameters,
            selected_model,
            selected_baseline,
            requested_count,
            x0,
            half,
        )

    def jacobian_function(x_data, *parameters):
        return _jacobian(
            x_data,
            parameters,
            selected_model,
            selected_baseline,
            requested_count,
            x0,
            half,
        )

    try:
        optimal_parameters, covariance = _multistart_curve_fit(
            model_function=model_function,
            x=x,
            y=y,
            initial_parameters=initial_parameters,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            peak_count=requested_count,
            model_name=selected_model,
            baseline_mode=selected_baseline,
            seed_center_sets=seed_center_sets,
            direction=direction,
            jacobian=jacobian_function,
            free_mask=free_mask,
            maximum_evaluations=maximum_evaluations,
        )

    except Exception as exc:
        return OneDPeakFitResult(
            model_name=selected_model,
            fit_status="failed",
            error_message=str(exc),
            warnings=[
                "Optimization did not converge."
            ],
            baseline_mode=requested_baseline,
            peak_direction=direction,
        )

    permutation = _peak_order(
        optimal_parameters,
        requested_count,
        stride,
    )

    optimal_parameters = optimal_parameters[permutation]
    free_mask = free_mask[permutation]

    if covariance is not None:
        covariance = covariance[np.ix_(permutation, permutation)]

    fitted_curve = model_function(
        x,
        *optimal_parameters,
    )

    component_curves = _component_curves(
        x,
        optimal_parameters,
        selected_model,
        selected_baseline,
        requested_count,
    )

    baseline_curve = _baseline_curve(
        x,
        optimal_parameters,
        selected_baseline,
        requested_count,
        stride,
        x0,
        half,
    )

    residual = y - fitted_curve

    peak_results = _peak_results(
        optimal_parameters,
        covariance,
        selected_model,
        requested_count,
        free_mask,
    )

    statistics = _fit_statistics(
        y,
        fitted_curve,
        free_count,
    )

    warnings = _fit_warnings(
        covariance,
        peak_results,
    )

    unresolved_overlap_count = _unresolved_overlap_count(
        peak_results
    )

    quality = _evaluate_peak_quality(
        x,
        y,
        peak_results,
        statistics,
    )

    warnings.extend(quality["warnings"])

    return OneDPeakFitResult(
        model_name=selected_model,
        peak_results=peak_results,
        total_fitted_curve=fitted_curve,
        component_curves=component_curves,
        baseline_curve=baseline_curve,
        residual=residual,
        r_squared=statistics["r_squared"],
        rss=statistics["rss"],
        normalized_rss=statistics["normalized_rss"],
        rmse=statistics["rmse"],
        reduced_chi_squared=statistics["reduced_chi_squared"],
        aic=statistics["aic"],
        bic=statistics["bic"],
        parameter_count=free_count,
        degrees_of_freedom=statistics["degrees_of_freedom"],
        valid_peak_count=quality["valid_peak_count"],
        weak_peak_count=quality["weak_peak_count"],
        boundary_peak_count=quality["boundary_peak_count"],
        narrow_peak_count=quality["narrow_peak_count"],
        broad_peak_count=quality["broad_peak_count"],
        unresolved_overlap_count=unresolved_overlap_count,
        model_score=quality["model_score"],
        selection_status=quality["selection_status"],
        fit_status="success",
        warnings=warnings,
        adjusted_r_squared=statistics["adjusted_r_squared"],
        aicc=statistics["aicc"],
        durbin_watson=statistics["durbin_watson"],
        noise_estimate=statistics["noise_estimate"],
        baseline_mode=requested_baseline,
        peak_direction=direction,
    )


def _peak_order(
    parameters: np.ndarray,
    peak_count: int,
    stride: int,
) -> np.ndarray:
    """Return the index order that lists the peaks from left to right."""
    centers = [
        parameters[index * stride]
        for index in range(peak_count)
    ]

    permutation = []

    for peak_index in np.argsort(centers, kind="stable"):
        start = int(peak_index) * stride
        permutation.extend(range(start, start + stride))

    permutation.extend(range(peak_count * stride, len(parameters)))

    return np.asarray(permutation, dtype=int)


# ---------------------------------------------------------------------------
# Starting values and bounds
# ---------------------------------------------------------------------------

def _signed_height(
    y: np.ndarray,
    index: int,
    direction: str,
) -> float:
    """Return a signed starting height for a peak at one sample."""
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    value = float(y[index])
    name = normalize_peak_direction(direction)

    if name == "Positive only":
        return max(value - y_min, _EPS)

    if name == "Negative only":
        return min(value - y_max, -_EPS)

    if value >= float(np.median(y)):
        return max(value - y_min, _EPS)

    return min(value - y_max, -_EPS)


def _baseline_start(
    x: np.ndarray,
    y: np.ndarray,
    baseline_mode: str,
    direction: str,
    x0: float,
    half: float,
) -> list[float]:
    """Return starting baseline coefficients from the edges of the data."""
    if baseline_mode == "None":
        return []

    name = normalize_peak_direction(direction)
    edge = max(3, int(0.1 * x.size))
    edge_index = np.concatenate(
        [
            np.arange(edge),
            np.arange(x.size - edge, x.size),
        ]
    )

    u_edge = (x[edge_index] - x0) / half
    y_edge = y[edge_index]

    if baseline_mode == "Constant":
        if name == "Positive only":
            return [float(np.min(y))]

        if name == "Negative only":
            return [float(np.max(y))]

        return [float(np.median(y_edge))]

    if baseline_mode == "Linear":
        slope, intercept = np.polyfit(u_edge, y_edge, 1)
        return [float(intercept), float(slope)]

    curvature, slope, intercept = np.polyfit(u_edge, y_edge, 2)
    return [float(intercept), float(slope), float(curvature)]


def _initial_parameters_and_bounds(
    x: np.ndarray,
    y: np.ndarray,
    guesses: list[tuple[float, float, float]],
    baseline_mode: str,
    model_name: str = "Gaussian",
    direction: str = "Positive only",
    mixings: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create bounded initial parameters for all peaks and the baseline."""
    mode = normalize_baseline_name(baseline_mode)
    stride = _stride(model_name)

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    y_min = float(np.min(y))
    y_max = float(np.max(y))

    y_span = max(y_max - y_min, _EPS)
    x_span = max(x_max - x_min, _EPS)

    average_step = _average_x_step(x)
    x0, half = _baseline_axis(x)

    height_low, height_high = height_bounds(direction, y_span * 10.0)

    parameters = []
    lower = []
    upper = []

    for position, (center, height, width) in enumerate(guesses):
        parameters.extend([center, height, width])

        lower.extend(
            [
                x_min,
                height_low,
                max(average_step * 0.1, _EPS),
            ]
        )

        upper.extend(
            [
                x_max,
                height_high,
                x_span,
            ]
        )

        if stride == 4:
            mixing = (
                DEFAULT_MIXING
                if mixings is None
                else float(np.clip(mixings[position], 0.0, 1.0))
            )

            parameters.append(mixing)
            lower.append(0.0)
            upper.append(1.0)

    coefficients = _baseline_start(
        x,
        y,
        mode,
        direction,
        x0,
        half,
    )

    parameters.extend(coefficients)

    level_low = y_min - y_span * 5.0
    level_high = y_max + y_span * 5.0
    slope_limit = y_span * 10.0

    for position in range(len(coefficients)):
        if position == 0:
            lower.append(level_low)
            upper.append(level_high)

        else:
            lower.append(-slope_limit)
            upper.append(slope_limit)

    return (
        np.asarray(parameters, dtype=float),
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
    )


def _guesses_from_seed_parameters(
    x: np.ndarray,
    y: np.ndarray,
    seed_parameters,
    peak_count: int,
    direction: str,
):
    """Create starting guesses and fixed flags from per-peak seeds."""
    entries = list(seed_parameters)

    if len(entries) != peak_count:
        raise ValueError(
            "The number of seed parameter sets must equal "
            "the peak count."
        )

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_span = max(x_max - x_min, _EPS)

    localized_width = max(
        3.0 * _average_x_step(x),
        0.08 * x_span,
    )

    guesses = []
    mixings = []
    fixed_flags = []

    for number, entry in enumerate(entries, start=1):
        if entry.get("center") is None:
            raise ValueError(
                f"Peak {number} needs a seed center."
            )

        center = float(np.clip(float(entry["center"]), x_min, x_max))
        index = int(np.argmin(np.abs(x - center)))

        flags = {
            "center": bool(entry.get("fixed_center", False)),
            "height": bool(entry.get("fixed_height", False)),
            "fwhm": bool(entry.get("fixed_fwhm", False)),
            "mixing": bool(entry.get("fixed_mixing", False)),
        }

        height = entry.get("height")

        if height is None:
            if flags["height"]:
                raise ValueError(
                    f"Peak {number} fixes its height without a value."
                )

            height = _signed_height(y, index, direction)

        fwhm = entry.get("fwhm")

        if fwhm is None or not np.isfinite(float(fwhm)) or float(fwhm) <= 0:
            if flags["fwhm"]:
                raise ValueError(
                    f"Peak {number} fixes its FWHM without a valid value."
                )

            fwhm = localized_width

        mixing = entry.get("mixing")

        if mixing is None:
            if flags["mixing"]:
                raise ValueError(
                    f"Peak {number} fixes its mixing without a value."
                )

            mixing = DEFAULT_MIXING

        guesses.append((center, float(height), float(fwhm)))
        mixings.append(float(np.clip(float(mixing), 0.0, 1.0)))
        fixed_flags.append(flags)

    return guesses, mixings, fixed_flags


def _guesses_from_seed_centers(
    x: np.ndarray,
    y: np.ndarray,
    seed_centers,
    peak_count: int,
    direction: str = "Positive only",
) -> list[tuple[float, float, float]]:
    """Create localized initial guesses from supplied center seeds."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    centers = np.asarray(seed_centers, dtype=float).reshape(-1)
    centers = centers[np.isfinite(centers)]

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_span = max(x_max - x_min, _EPS)

    centers = np.clip(centers, x_min, x_max)
    centers = np.unique(centers)

    if centers.size < peak_count:
        fallback = _initial_peak_guesses(
            x,
            y,
            peak_count,
            direction,
        )

        fallback_centers = np.asarray(
            [guess[0] for guess in fallback],
            dtype=float,
        )

        centers = np.unique(
            np.concatenate([centers, fallback_centers])
        )

    if centers.size < peak_count:
        centers = np.linspace(
            x_min + 0.10 * x_span,
            x_max - 0.10 * x_span,
            peak_count,
        )

    if centers.size > peak_count:
        nearest_indices = np.asarray(
            [
                int(np.argmin(np.abs(x - center)))
                for center in centers
            ],
            dtype=int,
        )

        strength = np.abs(
            y[nearest_indices] - float(np.median(y))
        )

        order = np.argsort(strength)[::-1]
        centers = centers[order[:peak_count]]

    centers = np.sort(centers)

    localized_width = max(
        3.0 * _average_x_step(x),
        0.08 * x_span,
    )

    guesses = []

    for center in centers:
        nearest_index = int(np.argmin(np.abs(x - center)))

        guesses.append(
            (
                float(center),
                _signed_height(y, nearest_index, direction),
                localized_width,
            )
        )

    return guesses


def _guesses_from_centers(
    x: np.ndarray,
    y: np.ndarray,
    centers: np.ndarray,
    direction: str = "Positive only",
) -> list[tuple[float, float, float]]:
    """Create bounded peak guesses from candidate centers."""
    average_step = _average_x_step(x)

    x_span = max(float(x[-1] - x[0]), _EPS)

    default_width = max(
        3.0 * average_step,
        x_span / max(8.0, centers.size * 3.0),
    )

    guesses = []

    for center in np.asarray(centers, dtype=float):
        nearest_index = int(np.argmin(np.abs(x - center)))

        guesses.append(
            (
                float(center),
                _signed_height(y, nearest_index, direction),
                default_width,
            )
        )

    return guesses


def _residual_peak_indices(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
) -> np.ndarray:
    """Find separated peak seeds by iteratively suppressing selected maxima."""
    working_y = np.asarray(y, dtype=float).copy()

    selected = []

    x_span = max(float(x[-1] - x[0]), _EPS)
    average_step = _average_x_step(x)

    edge_margin = max(3.0 * average_step, 0.02 * x_span)

    allowed = (
        (x >= x[0] + edge_margin)
        & (x <= x[-1] - edge_margin)
    )

    for _ in range(peak_count):
        candidate_values = np.where(allowed, working_y, -np.inf)

        index = int(np.argmax(candidate_values))

        if not np.isfinite(candidate_values[index]):
            break

        selected.append(index)

        suppression_width = max(
            x_span / (peak_count * 3.0),
            4.0 * average_step,
        )

        suppression = np.exp(
            -4.0
            * np.log(2.0)
            * ((x - x[index]) / suppression_width) ** 2
        )

        height = max(
            working_y[index] - np.min(working_y[allowed]),
            0.0,
        )

        working_y -= height * suppression

    return np.asarray(selected, dtype=int)


def _positive_peak_guesses(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
    allow_fallback: bool = True,
) -> list[tuple[float, float, float, float]]:
    """Return (center, height, width, prominence) guesses for positive peaks.

    With allow_fallback=False only real, prominent peaks are returned, so the
    result may contain fewer than peak_count guesses.
    """
    y_min = float(np.min(y))
    y_span = max(float(np.max(y) - y_min), _EPS)
    x_span = max(float(x[-1] - x[0]), _EPS)

    average_step = _average_x_step(x)

    minimum_distance_samples = max(
        2,
        int(x.size / max(peak_count * 4, 8)),
    )

    candidate_indices, properties = find_peaks(
        y,
        prominence=max(y_span * 0.03, _EPS),
        width=2,
        distance=minimum_distance_samples,
    )

    selected = np.array([], dtype=int)
    selected_widths = np.array([], dtype=float)
    selected_prominences = np.array([], dtype=float)

    if candidate_indices.size:
        widths_in_samples = properties.get(
            "widths",
            np.full(candidate_indices.size, 3.0, dtype=float),
        )

        prominences = properties.get(
            "prominences",
            y[candidate_indices] - y_min,
        )

        interior_margin = max(3.0 * average_step, 0.02 * x_span)

        interior_mask = (
            (x[candidate_indices] >= x[0] + interior_margin)
            & (x[candidate_indices] <= x[-1] - interior_margin)
        )

        candidate_indices = candidate_indices[interior_mask]
        widths_in_samples = widths_in_samples[interior_mask]
        prominences = prominences[interior_mask]

        if candidate_indices.size:
            ranking = np.argsort(prominences)[::-1]

            candidate_indices = candidate_indices[ranking]
            widths_in_samples = widths_in_samples[ranking]
            prominences = prominences[ranking]

            selected = candidate_indices[:peak_count]
            selected_widths = widths_in_samples[:peak_count] * average_step
            selected_prominences = prominences[:peak_count]

    default_width = max(
        3.0 * average_step,
        x_span / max(8.0, peak_count * 4.0),
    )

    if allow_fallback and selected.size < peak_count:
        residual_indices = _residual_peak_indices(x, y, peak_count)

        if residual_indices.size:
            selected = residual_indices
            selected_widths = np.full(selected.size, default_width)
            selected_prominences = np.zeros(selected.size)

    if allow_fallback and selected.size < peak_count:
        selected = np.linspace(
            max(1, int(0.05 * x.size)),
            min(x.size - 2, int(0.95 * x.size)),
            peak_count,
            dtype=int,
        )

        selected_widths = np.full(peak_count, default_width)
        selected_prominences = np.zeros(peak_count)

    order = np.argsort(x[selected])

    selected = selected[order]
    selected_widths = selected_widths[order]
    selected_prominences = selected_prominences[order]

    guesses = []

    for index, width, prominence in zip(
        selected,
        selected_widths,
        selected_prominences,
    ):
        guesses.append(
            (
                float(x[index]),
                max(float(y[index] - y_min), _EPS),
                max(float(width), average_step * 1.5),
                float(prominence),
            )
        )

    return guesses


def _initial_peak_guesses(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
    direction: str = "Positive only",
) -> list[tuple[float, float, float]]:
    """Generate stable initial guesses from significant interior extrema."""
    signs = direction_signs(direction)

    if len(signs) == 1:
        sign = signs[0]

        return [
            (center, sign * height, width)
            for center, height, width, _ in _positive_peak_guesses(
                x,
                sign * y,
                peak_count,
            )
        ]

    real_peaks = []
    fallback_guesses = []

    for sign in signs:
        for allow_fallback, target in (
            (False, real_peaks),
            (True, fallback_guesses),
        ):
            for center, height, width, prominence in _positive_peak_guesses(
                x,
                sign * y,
                peak_count,
                allow_fallback=allow_fallback,
            ):
                target.append((prominence, sign, center, height, width))

    real_peaks.sort(key=lambda item: item[0], reverse=True)
    fallback_guesses.sort(key=lambda item: item[0], reverse=True)

    # Real peaks and dips of either sign come first; the padded fallback
    # guesses only fill the gaps.
    pooled = real_peaks + fallback_guesses

    separation = max(
        3.0 * _average_x_step(x),
        0.02 * max(float(x[-1] - x[0]), _EPS),
    )

    chosen = []

    for item in pooled:
        if all(abs(item[2] - other[2]) >= separation for other in chosen):
            chosen.append(item)

        if len(chosen) == peak_count:
            break

    for item in pooled:
        if len(chosen) >= peak_count:
            break

        if item not in chosen:
            chosen.append(item)

    chosen.sort(key=lambda item: item[2])

    return [
        (center, sign * height, width)
        for _, sign, center, height, width in chosen
    ]


# ---------------------------------------------------------------------------
# Multistart optimisation
# ---------------------------------------------------------------------------

def split_peak_center_sets(
    peak_results: list[OneDPeakResult],
    x: np.ndarray,
    target_peak_count: int,
) -> list[list[float]]:
    """Create free-parameter starts by splitting the broadest fitted component."""
    if target_peak_count < 2:
        return []

    if not peak_results:
        return []

    x = np.asarray(x, dtype=float)

    if x.size < 2:
        return []

    x_min = float(np.min(x))
    x_max = float(np.max(x))

    valid_peaks = [
        peak
        for peak in peak_results
        if (
            peak.center is not None
            and peak.fwhm is not None
            and np.isfinite(peak.center)
            and np.isfinite(peak.fwhm)
            and peak.fwhm > 0
        )
    ]

    if not valid_peaks:
        return []

    broadest_peak = max(
        valid_peaks,
        key=lambda peak: float(peak.fwhm),
    )

    remaining_centers = [
        float(peak.center)
        for peak in valid_peaks
        if peak is not broadest_peak
    ]

    center = float(broadest_peak.center)
    width = float(broadest_peak.fwhm)

    candidate_sets = []

    for fraction in (0.20, 0.35, 0.50, 0.70):
        offset = fraction * width

        left_center = np.clip(center - offset, x_min, x_max)
        right_center = np.clip(center + offset, x_min, x_max)

        centers = [
            *remaining_centers,
            float(left_center),
            float(right_center),
        ]

        if len(centers) != target_peak_count:
            continue

        centers = sorted(centers)

        if len(np.unique(np.asarray(centers, dtype=float))) != target_peak_count:
            continue

        candidate_sets.append(centers)

    return candidate_sets


def _candidate_center_sets(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
    direction: str = "Positive only",
) -> list[np.ndarray]:
    """Return deterministic center combinations for multistart fitting."""
    average_step = _average_x_step(x)
    x_span = max(float(x[-1] - x[0]), _EPS)
    y_span = max(float(np.max(y) - np.min(y)), _EPS)

    minimum_distance = max(
        4.0 * average_step,
        0.015 * x_span,
    )

    entries = []

    for sign in direction_signs(direction):
        signal = sign * y

        indices, properties = find_peaks(
            signal,
            prominence=max(0.01 * y_span, _EPS),
            distance=max(
                2,
                int(minimum_distance / max(average_step, _EPS)),
            ),
        )

        prominences = properties.get(
            "prominences",
            signal[indices] - np.min(signal),
        )

        entries.extend(
            (float(prominence), int(index))
            for prominence, index in zip(prominences, indices)
        )

    entries.sort(key=lambda item: item[0], reverse=True)

    prominence_by_index = {
        index: prominence
        for prominence, index in entries
    }

    ranked_indices = [index for _, index in entries]

    candidates = []

    for offset in range(min(len(ranked_indices), 4)):
        selected = [ranked_indices[offset]]

        while len(selected) < peak_count:
            available = [
                index
                for index in ranked_indices
                if all(
                    abs(x[index] - x[chosen]) >= minimum_distance
                    for chosen in selected
                )
            ]

            if not available:
                break

            selected.append(
                max(
                    available,
                    key=lambda index: prominence_by_index[index],
                )
            )

        if len(selected) == peak_count:
            candidates.append(
                np.sort(x[np.asarray(selected, dtype=int)])
            )

    if peak_count == 2:
        for fractions in (
            np.array([0.35, 0.65]),
            np.array([0.45, 0.55]),
        ):
            candidates.append(x[0] + fractions * x_span)

    unique_candidates = []

    for candidate in candidates:
        if not any(
            np.allclose(
                candidate,
                previous,
                rtol=0.0,
                atol=average_step,
            )
            for previous in unique_candidates
        ):
            unique_candidates.append(candidate)

    return unique_candidates


def _diverse_parameter_starts(
    starts: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    maximum_starts: int = 12,
    stride: int = 3,
    peak_count: int | None = None,
) -> list[np.ndarray]:
    """Remove near-duplicate starts and retain a bounded diverse set."""
    x_span = max(float(np.max(x) - np.min(x)), _EPS)
    y_span = max(float(np.max(y) - np.min(y)), _EPS)

    average_step = _average_x_step(x)

    peak_block = None if peak_count is None else peak_count * stride

    unique_starts = []

    for start in starts:
        candidate = np.asarray(start, dtype=float).reshape(-1)

        if not np.all(np.isfinite(candidate)):
            continue

        duplicate = False

        for previous in unique_starts:
            if candidate.size != previous.size:
                continue

            difference = np.abs(candidate - previous)

            comparable = True

            for parameter_index in range(candidate.size):
                if peak_block is not None and parameter_index >= peak_block:
                    tolerance = max(0.05 * y_span, _EPS)

                else:
                    parameter_type = parameter_index % stride

                    if parameter_type == 0:
                        tolerance = max(
                            2.0 * average_step,
                            0.005 * x_span,
                        )

                    elif parameter_type == 1:
                        tolerance = max(0.01 * y_span, _EPS)

                    elif parameter_type == 2:
                        tolerance = max(
                            2.0 * average_step,
                            0.01 * x_span,
                        )

                    else:
                        tolerance = 0.1

                if difference[parameter_index] > tolerance:
                    comparable = False
                    break

            if comparable:
                duplicate = True
                break

        if duplicate:
            continue

        unique_starts.append(candidate)

        if len(unique_starts) >= maximum_starts:
            break

    return unique_starts


def _multistart_curve_fit(
    model_function,
    x: np.ndarray,
    y: np.ndarray,
    initial_parameters: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    peak_count: int,
    model_name: str,
    baseline_mode: str,
    seed_center_sets: list[list[float]] | None = None,
    *,
    direction: str = "Positive only",
    jacobian=None,
    free_mask: np.ndarray | None = None,
    maximum_evaluations: int = 600,
):
    """Run several deterministic starts and keep the lowest-RSS solution.

    The search stops early once the best solution has been reached from
    three different starts. Fixed parameters keep their initial values.
    """
    initial = np.asarray(initial_parameters, dtype=float)
    lower = np.asarray(lower_bounds, dtype=float)
    upper = np.asarray(upper_bounds, dtype=float)
    count = initial.size

    if free_mask is None:
        free_mask = np.ones(count, dtype=bool)

    free_index = np.flatnonzero(free_mask)

    if free_index.size == 0:
        return initial, np.zeros((count, count))

    stride = _stride(model_name)

    def start_from(guesses):
        return _initial_parameters_and_bounds(
            x,
            y,
            guesses,
            baseline_mode,
            model_name,
            direction,
        )[0]

    starts = [initial]

    automatic_guesses = _initial_peak_guesses(
        x,
        y,
        peak_count,
        direction,
    )

    if len(automatic_guesses) == peak_count:
        starts.append(start_from(automatic_guesses))

    for seed_index, centers in enumerate(seed_center_sets or []):
        if len(centers) != peak_count:
            continue

        localized_guesses = _guesses_from_seed_centers(
            x,
            y,
            centers,
            peak_count,
            direction,
        )

        starts.append(start_from(localized_guesses))

        if seed_index >= 2:
            continue

        medium_width_guesses = [
            (
                center,
                height,
                max(width, 0.20 * (np.max(x) - np.min(x))),
            )
            for center, height, width in localized_guesses
        ]

        starts.append(start_from(medium_width_guesses))

    for centers in _candidate_center_sets(x, y, peak_count, direction):
        starts.append(
            start_from(
                _guesses_from_centers(
                    x,
                    y,
                    centers,
                    direction,
                )
            )
        )

    starts = _diverse_parameter_starts(
        starts,
        x,
        y,
        maximum_starts=12,
        stride=stride,
        peak_count=peak_count,
    )

    def assemble(free_values):
        full = initial.copy()
        full[free_index] = free_values
        return full

    def free_model(x_data, *free_values):
        return model_function(x_data, *assemble(free_values))

    if jacobian is not None:
        def free_jacobian(x_data, *free_values):
            return jacobian(x_data, *assemble(free_values))[:, free_index]
    else:
        free_jacobian = None

    best_parameters = None
    best_covariance = None
    best_rss = np.inf
    agreement = 0
    successful_attempts = 0

    for start in starts:
        start = np.where(free_mask, start, initial)
        start = np.minimum(np.maximum(start, lower), upper)

        try:
            with python_warnings.catch_warnings():
                python_warnings.simplefilter("ignore", OptimizeWarning)

                free_values, covariance = curve_fit(
                    free_model,
                    x,
                    y,
                    p0=start[free_index],
                    bounds=(lower[free_index], upper[free_index]),
                    jac=free_jacobian,
                    x_scale="jac",
                    max_nfev=int(maximum_evaluations),
                )

            fitted_values = free_model(x, *free_values)

            rss = float(np.sum((y - fitted_values) ** 2))

        except Exception:
            continue

        if not np.isfinite(rss):
            continue

        successful_attempts += 1

        improved = False
        matched = False

        if best_parameters is None:
            improved = True

        else:
            tolerance = 1e-6 * max(best_rss, np.finfo(float).tiny)

            if rss < best_rss - tolerance:
                improved = True

            elif abs(rss - best_rss) <= tolerance:
                matched = True

        if improved:
            best_rss = rss
            best_parameters = assemble(free_values)

            full_covariance = np.zeros((count, count))
            full_covariance[np.ix_(free_index, free_index)] = covariance
            best_covariance = full_covariance

            agreement = 1

        elif matched:
            agreement += 1

        if agreement >= 3:
            break

    if best_parameters is None or successful_attempts == 0:
        raise RuntimeError(
            "All multistart optimization attempts failed."
        )

    return (
        best_parameters,
        best_covariance,
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _peak_results(
    parameters,
    covariance,
    model_name: str,
    peak_count: int,
    free_mask: np.ndarray | None = None,
) -> list[OneDPeakResult]:
    """Create user-facing peak parameters and estimated uncertainties."""
    stride = _stride(model_name)

    errors = _parameter_errors(covariance, len(parameters))

    if free_mask is None:
        free_mask = np.ones(len(parameters), dtype=bool)

    results = []

    for index in range(peak_count):
        offset = index * stride

        center = float(parameters[offset])
        height = float(parameters[offset + 1])
        fwhm = abs(float(parameters[offset + 2]))

        mixing = None
        mixing_error = None

        if stride == 4:
            mixing = float(parameters[offset + 3])
            mixing_error = errors[offset + 3]

        mixing_value = DEFAULT_MIXING if mixing is None else mixing

        area = _peak_area(height, fwhm, model_name, mixing_value)

        area_error = None

        if covariance is not None:
            columns = [offset + 1, offset + 2]

            if stride == 4:
                columns.append(offset + 3)

            try:
                area_error = peak_area_error(
                    model_name,
                    height,
                    fwhm,
                    mixing_value,
                    np.asarray(covariance)[np.ix_(columns, columns)],
                )

            except ValueError:
                area_error = None

        results.append(
            OneDPeakResult(
                peak_number=index + 1,
                center=center,
                height=height,
                fwhm=fwhm,
                area=area,
                center_error=errors[offset],
                height_error=errors[offset + 1],
                fwhm_error=errors[offset + 2],
                area_error=area_error,
                fixed_center=not bool(free_mask[offset]),
                fixed_height=not bool(free_mask[offset + 1]),
                fixed_fwhm=not bool(free_mask[offset + 2]),
                mixing=mixing,
                mixing_error=mixing_error,
                fixed_mixing=(
                    stride == 4 and not bool(free_mask[offset + 3])
                ),
                polarity=-1 if height < 0 else 1,
            )
        )

    return results


def _parameter_errors(
    covariance,
    parameter_count: int,
) -> list[float | None]:
    """Return standard errors from covariance diagonal when available."""
    if covariance is None:
        return [None] * parameter_count

    try:
        diagonal = np.diag(covariance)

        errors = np.sqrt(np.maximum(diagonal, 0.0))

        return [
            float(error) if np.isfinite(error) else None
            for error in errors
        ]

    except Exception:
        return [None] * parameter_count


# ---------------------------------------------------------------------------
# Seed helpers used by the automatic model survey
# ---------------------------------------------------------------------------

def _derivative_candidates(
    x: np.ndarray,
    y: np.ndarray,
    existing_centers: list[float] | None,
) -> list[tuple[float, float]]:
    """Return (prominence, center) pairs from curvature maxima of y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size or x.size < 11:
        return []

    finite = np.isfinite(x) & np.isfinite(y)

    if int(finite.sum()) < 11:
        return []

    x = x[finite]
    y = y[finite]

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_span = max(x_max - x_min, _EPS)

    average_step = _average_x_step(x)

    if average_step <= 0:  # pragma: no cover
        return []

    window_size = min(
        max(5, int(np.ceil(0.01 * x.size))),
        21,
    )

    if window_size % 2 == 0:
        window_size += 1

    kernel = np.ones(window_size, dtype=float)
    kernel /= np.sum(kernel)

    smoothed = np.convolve(y, kernel, mode="same")

    first_derivative = np.gradient(smoothed, x)
    second_derivative = np.gradient(first_derivative, x)

    curvature = np.maximum(-second_derivative, 0.0)

    positive_curvature = curvature[curvature > 0]

    if positive_curvature.size == 0:
        return []

    curvature_noise = max(
        1.4826
        * np.median(
            np.abs(positive_curvature - np.median(positive_curvature))
        ),
        _EPS,
    )

    minimum_prominence = max(
        3.0 * curvature_noise,
        0.02 * float(np.max(curvature)),
    )

    minimum_distance = max(
        2,
        int(
            np.ceil(
                max(3.0 * average_step, 0.04 * x_span)
                / average_step
            )
        ),
    )

    indices, properties = find_peaks(
        curvature,
        prominence=minimum_prominence,
        distance=minimum_distance,
        width=2,
    )

    if indices.size == 0:
        return []

    edge_margin = max(3.0 * average_step, 0.02 * x_span)
    center_separation = max(3.0 * average_step, 0.04 * x_span)

    existing = [
        float(center)
        for center in (existing_centers or [])
        if center is not None and np.isfinite(center)
    ]

    prominences = properties.get("prominences", curvature[indices])

    candidates = []

    for index, prominence in zip(indices, prominences):
        center = float(x[index])

        if center < x_min + edge_margin or center > x_max - edge_margin:
            continue

        if any(abs(center - previous) < center_separation for previous in existing):
            continue

        candidates.append((float(prominence), center))

    return candidates


def derivative_seed_centers(
    x: np.ndarray,
    y: np.ndarray,
    existing_centers: list[float] | None = None,
    maximum_candidates: int = 6,
    direction: str = "Positive only",
) -> list[float]:
    """Return center candidates from the curvature of a smoothed signal."""
    y_values = np.asarray(y, dtype=float)

    pooled = []

    for sign in direction_signs(direction):
        pooled.extend(
            _derivative_candidates(
                x,
                sign * y_values,
                existing_centers,
            )
        )

    pooled.sort(key=lambda item: item[0], reverse=True)

    return [center for _, center in pooled[:maximum_candidates]]


def _residual_candidates(
    x: np.ndarray,
    residual: np.ndarray,
    existing_centers: list[float],
) -> list[tuple[float, float, float]]:
    """Return (prominence, width, center) of broad positive residual humps."""
    x = np.asarray(x, dtype=float)
    residual = np.asarray(residual, dtype=float)

    if x.size != residual.size or x.size < 8:
        return []

    finite = np.isfinite(x) & np.isfinite(residual)

    if int(finite.sum()) < 8:
        return []

    x = x[finite]
    residual = residual[finite]

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_span = max(x_max - x_min, _EPS)

    average_step = _average_x_step(x)
    edge_margin = max(3.0 * average_step, 0.02 * x_span)

    positive_residual = np.maximum(residual, 0.0)

    if not np.any(positive_residual > 0):
        return []

    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    kernel /= np.sum(kernel)

    smoothed = np.convolve(positive_residual, kernel, mode="same")

    residual_noise = max(
        1.4826
        * np.median(np.abs(residual - np.median(residual))),
        _EPS,
    )

    minimum_prominence = max(
        3.0 * residual_noise,
        0.02 * float(np.max(smoothed)),
    )

    minimum_distance = max(
        2,
        int(
            np.ceil(
                max(3.0 * average_step, 0.04 * x_span)
                / max(average_step, _EPS)
            )
        ),
    )

    indices, properties = find_peaks(
        smoothed,
        prominence=minimum_prominence,
        distance=minimum_distance,
        width=2,
    )

    if indices.size == 0:
        return []

    prominences = properties.get("prominences", smoothed[indices])

    center_separation = max(3.0 * average_step, 0.05 * x_span)

    candidates = []

    for index, prominence in zip(indices, prominences):
        peak_height = float(smoothed[index])

        threshold = max(0.25 * peak_height, residual_noise)

        left = index

        while left > 0 and smoothed[left - 1] >= threshold:
            left -= 1

        right = index

        while right < smoothed.size - 1 and smoothed[right + 1] >= threshold:
            right += 1

        segment_x = x[left:right + 1]
        segment_weights = positive_residual[left:right + 1]

        weight_sum = float(np.sum(segment_weights))

        if weight_sum <= 0:  # pragma: no cover
            continue

        center = float(np.sum(segment_x * segment_weights) / weight_sum)

        if center < x_min + edge_margin or center > x_max - edge_margin:
            continue

        if any(
            abs(center - float(old_center)) < center_separation
            for old_center in existing_centers
            if old_center is not None
        ):
            continue

        width = float(segment_x[-1] - segment_x[0])

        if width < 2.0 * average_step:  # pragma: no cover
            continue

        candidates.append((float(prominence), width, center))

    return candidates


def residual_seed_centers(
    x: np.ndarray,
    residual: np.ndarray,
    existing_centers: list[float],
    maximum_candidates: int = 4,
    direction: str = "Positive only",
) -> list[float]:
    """Return weighted centers of broad residual humps (or dips)."""
    residual_values = np.asarray(residual, dtype=float)

    pooled = []

    for sign in direction_signs(direction):
        pooled.extend(
            _residual_candidates(
                x,
                sign * residual_values,
                existing_centers,
            )
        )

    pooled.sort(key=lambda item: (item[0], item[1]), reverse=True)

    return [center for _, _, center in pooled[:maximum_candidates]]


# ---------------------------------------------------------------------------
# Statistics, quality checks and warnings
# ---------------------------------------------------------------------------

def _fit_statistics(
    y: np.ndarray,
    fitted: np.ndarray,
    parameter_count: int,
) -> dict:
    """Calculate fit diagnostics for model comparison and reporting."""
    residual = y - fitted

    rss = float(np.sum(residual ** 2))

    tss = float(np.sum((y - np.mean(y)) ** 2))

    r_squared = None if tss <= 0 else float(1.0 - rss / tss)

    point_count = int(y.size)

    degrees_of_freedom = point_count - parameter_count

    reduced_chi_squared = (
        rss / degrees_of_freedom
        if degrees_of_freedom > 0
        else None
    )

    safe_rss = max(rss, np.finfo(float).tiny)

    aic = float(
        point_count * np.log(safe_rss / point_count)
        + 2 * parameter_count
    )

    bic = float(
        point_count * np.log(safe_rss / point_count)
        + parameter_count * np.log(point_count)
    )

    correction_denominator = point_count - parameter_count - 1

    aicc = (
        float(
            aic
            + 2.0 * parameter_count * (parameter_count + 1)
            / correction_denominator
        )
        if correction_denominator > 0
        else None
    )

    rmse = float(np.sqrt(rss / point_count))

    y_span = max(float(np.max(y) - np.min(y)), _EPS)

    normalized_rss = float(rss / (y.size * y_span * y_span))

    adjusted = calculate_adjusted_r_squared(y, fitted, parameter_count)
    durbin_watson = calculate_durbin_watson(y, fitted)

    return {
        "r_squared": r_squared,
        "rss": rss,
        "normalized_rss": normalized_rss,
        "rmse": rmse,
        "reduced_chi_squared": reduced_chi_squared,
        "aic": aic,
        "bic": bic,
        "degrees_of_freedom": degrees_of_freedom,
        "aicc": aicc,
        "adjusted_r_squared": (
            float(adjusted) if np.isfinite(adjusted) else None
        ),
        "durbin_watson": (
            float(durbin_watson) if np.isfinite(durbin_watson) else None
        ),
        "noise_estimate": float(estimate_residual_noise(y, fitted)),
    }


def _evaluate_peak_quality(
    x: np.ndarray,
    y: np.ndarray,
    peak_results: list[OneDPeakResult],
    statistics: dict,
) -> dict:
    """Evaluate fitted components using scale-independent plausibility checks."""
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_span = max(x_max - x_min, _EPS)

    if not peak_results:
        return {
            "valid_peak_count": 0,
            "weak_peak_count": 0,
            "boundary_peak_count": 0,
            "narrow_peak_count": 0,
            "broad_peak_count": 0,
            "model_score": float("inf"),
            "selection_status": "invalid",
            "warnings": [
                "No fitted peak components were returned."
            ],
        }

    heights = [abs(float(peak.height or 0.0)) for peak in peak_results]
    areas = [abs(float(peak.area or 0.0)) for peak in peak_results]

    strongest_height = max(max(heights), _EPS)
    strongest_area = max(max(areas), _EPS)

    average_step = _average_x_step(x)

    weak_peak_count = 0
    boundary_peak_count = 0
    narrow_peak_count = 0
    broad_peak_count = 0
    valid_peak_count = 0

    warnings = []

    minimum_relative_height = 0.05
    minimum_relative_area = 0.02
    boundary_margin_fraction = 0.03

    minimum_width = max(average_step * 1.5, x_span * 0.002)
    maximum_width = 0.75 * x_span

    for peak in peak_results:
        height = abs(float(peak.height or 0.0))
        area = abs(float(peak.area or 0.0))

        center = float(peak.center) if peak.center is not None else np.nan
        fwhm = float(peak.fwhm) if peak.fwhm is not None else np.nan

        relative_height = height / strongest_height
        relative_area = area / strongest_area

        is_weak = (
            relative_height < minimum_relative_height
            or relative_area < minimum_relative_area
        )

        is_boundary_peak = (
            not np.isfinite(center)
            or (center - x_min < boundary_margin_fraction * x_span)
            or (x_max - center < boundary_margin_fraction * x_span)
        )

        is_narrow = not np.isfinite(fwhm) or fwhm < minimum_width
        is_broad = not np.isfinite(fwhm) or fwhm > maximum_width

        if is_weak:
            weak_peak_count += 1

        if is_boundary_peak:
            boundary_peak_count += 1

        if is_narrow:
            narrow_peak_count += 1

        if is_broad:
            broad_peak_count += 1

        if not (is_weak or is_boundary_peak or is_narrow or is_broad):
            valid_peak_count += 1

    if weak_peak_count:
        warnings.append(
            f"{weak_peak_count} weak component(s) detected."
        )

    if boundary_peak_count:
        warnings.append(
            f"{boundary_peak_count} component(s) lie too close "
            "to an ROI boundary."
        )

    if narrow_peak_count:
        warnings.append(
            f"{narrow_peak_count} component(s) are narrower "
            "than the data resolution."
        )

    if broad_peak_count:
        warnings.append(
            f"{broad_peak_count} component(s) are too broad "
            "relative to the selected ROI and may be "
            "absorbing baseline or broad-shape structure."
        )

    bic = float(statistics.get("bic", np.inf))
    normalized_rss = float(statistics.get("normalized_rss", np.inf))

    invalid_component_count = len(peak_results) - valid_peak_count

    penalty_factor = max(5.0, abs(bic) * 0.05)

    model_score = bic + penalty_factor * invalid_component_count

    selection_status = (
        "valid" if valid_peak_count == len(peak_results) else "invalid"
    )

    if not np.isfinite(normalized_rss):
        selection_status = "invalid"
        model_score = float("inf")

        warnings.append(
            "Normalized residual error is not finite."
        )

    return {
        "valid_peak_count": valid_peak_count,
        "weak_peak_count": weak_peak_count,
        "boundary_peak_count": boundary_peak_count,
        "narrow_peak_count": narrow_peak_count,
        "broad_peak_count": broad_peak_count,
        "model_score": float(model_score),
        "selection_status": selection_status,
        "warnings": warnings,
    }


def peak_overlap_ratios(
    peak_results: list[OneDPeakResult],
) -> list[dict]:
    """Return overlap ratios for neighbouring fitted components."""
    valid_peaks = [
        peak
        for peak in peak_results
        if (
            peak.center is not None
            and peak.fwhm is not None
            and np.isfinite(peak.center)
            and np.isfinite(peak.fwhm)
            and peak.fwhm > 0
        )
    ]

    if len(valid_peaks) < 2:
        return []

    ratios = []

    for left, right in zip(valid_peaks[:-1], valid_peaks[1:]):
        spacing = abs(float(right.center) - float(left.center))

        mean_fwhm = (float(left.fwhm) + float(right.fwhm)) / 2.0

        ratio = spacing / max(mean_fwhm, _EPS)

        if ratio < 0.75:
            level = "strong overlap"

        elif ratio < 1.25:
            level = "moderate overlap"

        else:
            level = "well separated"

        ratios.append(
            {
                "left_peak": left.peak_number,
                "right_peak": right.peak_number,
                "spacing": spacing,
                "mean_fwhm": mean_fwhm,
                "ratio": ratio,
                "level": level,
            }
        )

    return ratios


def _unresolved_overlap_count(
    peak_results: list[OneDPeakResult],
) -> int:
    """Count adjacent fitted peak pairs with strong unresolved overlap."""
    usable_peaks = [
        peak
        for peak in peak_results
        if (
            peak.center is not None
            and peak.fwhm is not None
            and np.isfinite(peak.center)
            and np.isfinite(peak.fwhm)
            and peak.fwhm > 0
        )
    ]

    if len(usable_peaks) < 2:
        return 0

    usable_peaks.sort(key=lambda peak: float(peak.center))

    unresolved_count = 0

    for left_peak, right_peak in zip(usable_peaks[:-1], usable_peaks[1:]):
        center_spacing = abs(
            float(right_peak.center) - float(left_peak.center)
        )

        mean_fwhm = (
            float(left_peak.fwhm) + float(right_peak.fwhm)
        ) / 2.0

        overlap_ratio = center_spacing / max(mean_fwhm, _EPS)

        if overlap_ratio < 0.75:
            unresolved_count += 1

    return unresolved_count


def _fit_warnings(
    covariance,
    peak_results: list[OneDPeakResult],
) -> list[str]:
    """Generate conservative diagnostics for unstable fits."""
    warnings = []

    if covariance is None:
        warnings.append(
            "Parameter uncertainty estimates are unavailable."
        )

    elif not np.all(np.isfinite(covariance)):
        warnings.append(
            "Parameter covariance is poorly defined."
        )

    centers = [
        peak.center
        for peak in peak_results
        if peak.center is not None
    ]

    widths = [
        peak.fwhm
        for peak in peak_results
        if peak.fwhm is not None
    ]

    for left in range(len(centers)):
        for right in range(left + 1, len(centers)):
            spacing = abs(centers[left] - centers[right])

            reference_width = min(widths[left], widths[right])

            if spacing < reference_width:
                warning = (
                    "Peak overlap detected between "
                    f"P{left + 1} and P{right + 1}."
                )

                if warning not in warnings:
                    warnings.append(warning)

    return warnings


def _average_x_step(
    x: np.ndarray,
) -> float:
    """Return a robust positive spacing estimate."""
    differences = np.diff(x)

    positive = np.abs(differences[np.isfinite(differences)])

    positive = positive[positive > 0]

    if positive.size == 0:
        return 1.0

    return float(np.median(positive))

def automatic_seed_parameters(
    x_values,
    y_values,
    peak_count: int,
    direction: str = "Positive only",
) -> list[dict]:
    """Return the automatic starting values as seed_parameters entries."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    guesses = _initial_peak_guesses(
        x,
        y,
        int(peak_count),
        direction,
    )

    return [
        {
            "center": float(center),
            "height": float(height),
            "fwhm": float(width),
            "mixing": float(DEFAULT_MIXING),
        }
        for center, height, width in guesses
    ]