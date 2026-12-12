# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping

import numpy as np

from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths

from ..core.constants import FITTING_MODELS
from ..core.data_models import SingleFitResult
from .fit_quality import (
    calculate_residual,
    calculate_rmse,
    calculate_r_squared,
    classify_fit_status,
)
from .fitting_models import (
    DEFAULT_MIXING,
    baseline_parameter_names,
    direction_signs,
    evaluate_baseline,
    normalize_baseline_name,
    normalize_peak_direction,
    peak_area,
    peak_area_error,
    peak_profile,
)


_RESULT_FIELDS = {
    field.name
    for field in dataclasses.fields(SingleFitResult)
}


def _build_result(**values) -> SingleFitResult:
    """Create a SingleFitResult, skipping fields the data model lacks."""
    return SingleFitResult(
        **{
            name: value
            for name, value in values.items()
            if name in _RESULT_FIELDS
        }
    )

_CLASSIFY_ACCEPTS_DIRECTION = (
    "direction"
    in inspect.signature(classify_fit_status).parameters
)


def _classify_status(
    parameters,
    metrics,
    settings,
    direction,
    sign,
) -> str:
    """Classify a fit using the amplitude and area in their original sign."""
    signed_parameters = dict(parameters)

    for key in ("peak_amplitude", "peak_intensity", "peak_area"):
        if signed_parameters.get(key) is not None:
            signed_parameters[key] = sign * signed_parameters[key]

    quality_settings = dict(settings)
    quality_settings["peak_direction"] = direction

    if _CLASSIFY_ACCEPTS_DIRECTION:
        return classify_fit_status(
            signed_parameters,
            metrics,
            quality_settings,
            direction=direction,
        )

    return classify_fit_status(
        signed_parameters,
        metrics,
        quality_settings,
    )

def _validate_arrays(x_values, y_values):
    """Return valid one-dimensional X and Y arrays."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "X and Y arrays must have the same length"
        )

    if x.size < 9:
        raise ValueError(
            "At least nine spectral points are required"
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "X values contain non-finite values"
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Y values contain non-finite values"
        )

    if np.any(np.diff(x) == 0):
        raise ValueError(
            "X values must not contain duplicates"
        )

    if np.all(np.diff(x) < 0):
        x = x[::-1].copy()
        y = y[::-1].copy()

    if not np.all(np.diff(x) > 0):
        raise ValueError(
            "X values must be monotonic"
        )

    return x, y


def _estimate_detection_baseline(y_values):
    """Return a robust preliminary baseline for peak detection."""
    return float(np.percentile(y_values, 10))


def _estimate_noise(signal):
    """Estimate noise using median absolute deviation."""
    median = float(np.median(signal))

    mad = float(
        np.median(np.abs(signal - median))
    )

    return max(
        1.4826 * mad,
        np.finfo(float).eps,
    )


def detect_primary_peak(
    x_values,
    y_values,
    fit_settings: Mapping,
):
    """Locate the strongest physically plausible local (upward) peak."""
    x, y = _validate_arrays(x_values, y_values)

    baseline = _estimate_detection_baseline(y)
    signal = y - baseline

    amplitude_range = max(
        float(np.max(signal)),
        np.finfo(float).eps,
    )

    noise = _estimate_noise(signal)

    prominence_ratio = float(
        fit_settings.get(
            "minimum_peak_prominence_ratio",
            0.05,
        )
    )

    minimum_prominence = max(
        amplitude_range * prominence_ratio,
        noise * 3.0,
    )

    minimum_width_points = float(
        fit_settings.get(
            "minimum_peak_width_points",
            1.5,
        )
    )

    peak_indices, properties = find_peaks(
        signal,
        prominence=minimum_prominence,
        width=minimum_width_points,
    )

    if peak_indices.size == 0:
        raise ValueError(
            "No meaningful local peak was detected"
        )

    prominences = properties["prominences"]

    best_position = int(
        np.argmax(prominences)
    )
    peak_index = int(
        peak_indices[best_position]
    )

    widths, _, left_ips, right_ips = peak_widths(
        signal,
        np.asarray([peak_index], dtype=int),
        rel_height=0.5,
    )

    spacing = float(np.median(np.diff(x)))

    estimated_fwhm = max(
        float(widths[0]) * spacing,
        2.0 * spacing,
    )

    left_index = int(np.floor(left_ips[0]))
    right_index = int(np.ceil(right_ips[0]))

    left_index = max(0, left_index)
    right_index = min(x.size - 1, right_index)

    return {
        "peak_index": peak_index,
        "peak_position": float(x[peak_index]),
        "peak_amplitude": float(
            signal[peak_index]
        ),
        "initial_fwhm": estimated_fwhm,
        "detection_baseline": baseline,
        "left_index": left_index,
        "right_index": right_index,
        "prominence": float(
            prominences[best_position]
        ),
    }


def estimate_peak_width(
    x_values,
    y_values,
    approved_peak_position: float,
) -> float:
    """Estimate an initial FWHM near an approved (upward) peak position."""
    x, y = _validate_arrays(x_values, y_values)

    baseline = _estimate_detection_baseline(y)
    signal = y - baseline

    spacing = float(np.median(np.diff(x)))

    nearby_mask = (
        np.abs(x - approved_peak_position)
        <= 10.0 * spacing
    )

    nearby_indices = np.where(nearby_mask)[0]

    if nearby_indices.size == 0:
        return max(
            4.0 * spacing,
            np.finfo(float).eps,
        )

    local_maximum_index = int(
        nearby_indices[
            np.argmax(signal[nearby_mask])
        ]
    )

    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="some peaks have a",
        )

        widths, _, left_ips, right_ips = peak_widths(
            signal,
            np.asarray(
                [local_maximum_index],
                dtype=int,
            ),
            rel_height=0.5,
        )

    estimated_fwhm = max(
        float(widths[0]) * spacing,
        2.0 * spacing,
    )

    return estimated_fwhm


def _select_sign(
    x,
    y,
    direction: str,
    settings: Mapping,
    target_position,
) -> int:
    """Choose +1 (peak) or -1 (dip) for this spectrum."""
    signs = direction_signs(direction)

    if len(signs) == 1:
        return int(signs[0])

    fixed_amplitude = (
        settings.get("fixed_parameters") or {}
    ).get("amplitude")

    if fixed_amplitude is not None and float(fixed_amplitude) != 0.0:
        return 1 if float(fixed_amplitude) > 0.0 else -1

    if target_position is not None:
        spacing = float(np.median(np.diff(x)))

        nearby = np.abs(x - float(target_position)) <= 10.0 * spacing

        if not np.any(nearby):
            return 1

        level = float(np.median(y))

        upward = float(np.max(y[nearby])) - level
        downward = level - float(np.min(y[nearby]))

        return 1 if upward >= downward else -1

    scores = []

    for sign in (1, -1):
        try:
            peak = detect_primary_peak(x, sign * y, settings)

        except ValueError:
            continue

        scores.append((peak["prominence"], sign))

    if not scores:
        return 1

    return max(scores)[1]


def _create_fit_window(
    x_values,
    center,
    fwhm,
    multiplier,
    minimum_points,
    roi_minimum=None,
    roi_maximum=None,
):
    """Create a clipped local fitting mask around a peak."""
    x = np.asarray(x_values, dtype=float)

    spacing = float(np.median(np.diff(x)))

    half_width = max(
        float(multiplier) * float(fwhm),
        4.0 * spacing,
    )

    fit_minimum = max(
        float(x[0]),
        float(center) - half_width,
    )
    fit_maximum = min(
        float(x[-1]),
        float(center) + half_width,
    )

    if roi_minimum is not None:
        fit_minimum = max(
            fit_minimum,
            float(roi_minimum),
        )

    if roi_maximum is not None:
        fit_maximum = min(
            fit_maximum,
            float(roi_maximum),
        )

    if fit_minimum >= fit_maximum:
        raise ValueError(
            "The target fit window does not intersect "
            "the analysis ROI."
        )

    mask = (
        (x >= fit_minimum)
        & (x <= fit_maximum)
    )

    if (
        int(np.count_nonzero(mask))
        < int(minimum_points)
    ):
        raise ValueError(
            "Automatic local fitting region "
            "contains too few data points"
        )

    return (
        mask,
        fit_minimum,
        fit_maximum,
    )


def _baseline_names(baseline_type) -> list[str]:
    """Return baseline parameter names (empty when there is no baseline)."""
    if baseline_type == "None":
        return []

    return list(baseline_parameter_names(baseline_type))


def _baseline_initial_values(
    x_values,
    y_values,
    center,
    baseline_type,
):
    """Estimate baseline parameters using local-edge data."""
    if baseline_type == "None":
        return {}

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    edge_count = max(
        2,
        min(x.size // 5, 10),
    )

    edge_x = np.concatenate(
        [x[:edge_count], x[-edge_count:]]
    )
    edge_y = np.concatenate(
        [y[:edge_count], y[-edge_count:]]
    )

    relative_x = edge_x - float(center)

    if baseline_type == "Constant":
        return {
            "baseline": float(
                np.median(edge_y)
            ),
        }

    if baseline_type == "Linear":
        slope, baseline = np.polyfit(
            relative_x,
            edge_y,
            1,
        )

        return {
            "baseline": float(baseline),
            "baseline_slope": float(slope),
        }

    if baseline_type == "Polynomial degree 2":
        curvature, slope, baseline = np.polyfit(
            relative_x,
            edge_y,
            2,
        )

        return {
            "baseline": float(baseline),
            "baseline_slope": float(slope),
            "baseline_curvature": float(
                curvature
            ),
        }

    raise ValueError(
        f"Unknown baseline type: {baseline_type}"
    )


def _baseline_curve(
    x_values,
    center,
    baseline_type,
    values,
):
    """Evaluate the selected baseline (zeros when there is none)."""
    x = np.asarray(x_values, dtype=float)

    if baseline_type == "None":
        return np.zeros_like(x)

    return evaluate_baseline(
        x,
        center,
        baseline_type,
        values.get("baseline", 0.0),
        values.get("baseline_slope", 0.0),
        values.get("baseline_curvature", 0.0),
    )


def _evaluate_peak(
    x_values,
    model_name,
    parameters,
):
    """Evaluate a zero-baseline peak component."""
    return peak_profile(
        x_values,
        model_name,
        parameters["center"],
        parameters["amplitude"],
        parameters["fwhm"],
        parameters.get("mixing", DEFAULT_MIXING),
    )


def _evaluate_complete_model(
    x_values,
    model_name,
    baseline_type,
    parameters,
):
    """Evaluate peak and selected baseline together."""
    peak = _evaluate_peak(
        x_values,
        model_name,
        parameters,
    )

    background = _baseline_curve(
        x_values,
        parameters["center"],
        baseline_type,
        parameters,
    )

    return peak + background


def _parameter_names(
    model_name,
    baseline_type,
):
    """Return model and baseline parameter names."""
    if model_name in {
        "Lorentzian",
        "Gaussian",
    }:
        peak_names = [
            "amplitude",
            "center",
            "fwhm",
        ]

    elif model_name == "Pseudo-Voigt":
        peak_names = [
            "amplitude",
            "center",
            "fwhm",
            "mixing",
        ]

    else:
        raise ValueError(
            f"Unsupported fitting model: {model_name}"
        )

    return peak_names + _baseline_names(baseline_type)


def _fit_local_model(
    x_values,
    y_values,
    model_name,
    baseline_type,
    initial_center,
    initial_fwhm,
    max_fev=30000,
    fixed_parameters=None,
    initial_mixing=None,
):
    """Fit one model and baseline over one local spectrum.

    Parameters named in fixed_parameters (amplitude, center, fwhm, and
    mixing for Pseudo-Voigt) are held constant and are not optimised.
    """
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    baseline_values = _baseline_initial_values(
        x,
        y,
        initial_center,
        baseline_type,
    )

    preliminary_baseline = _baseline_curve(
        x,
        initial_center,
        baseline_type,
        baseline_values,
    )

    amplitude = max(
        float(
            np.max(y - preliminary_baseline)
        ),
        np.finfo(float).eps,
    )

    span = max(
        float(np.ptp(x)),
        np.finfo(float).eps,
    )

    spacing = float(np.median(np.diff(x)))

    minimum_width = max(
        1.25 * spacing,
        np.finfo(float).eps,
    )

    maximum_width = max(
        span,
        minimum_width * 2.0,
    )

    names = _parameter_names(
        model_name,
        baseline_type,
    )

    start_width = max(
        float(initial_fwhm),
        minimum_width,
    )

    p0 = [
        amplitude,
        float(initial_center),
        start_width,
    ]

    lower = [
        0.0,
        float(x[0]),
        minimum_width,
    ]

    upper = [
        np.inf,
        float(x[-1]),
        maximum_width,
    ]

    if model_name == "Pseudo-Voigt":
        start_mixing = (
            DEFAULT_MIXING
            if initial_mixing is None
            else float(np.clip(initial_mixing, 0.0, 1.0))
        )

        p0.append(start_mixing)
        lower.append(0.0)
        upper.append(1.0)

    for parameter_name in _baseline_names(baseline_type):
        p0.append(
            baseline_values.get(
                parameter_name,
                0.0,
            )
        )
        lower.append(-np.inf)
        upper.append(np.inf)

    p0 = np.asarray(p0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    free_mask = np.ones(p0.size, dtype=bool)

    for fixed_name, fixed_value in dict(
        fixed_parameters or {}
    ).items():
        if fixed_name not in names[:p0.size]:
            continue

        if fixed_name not in {
            "amplitude",
            "center",
            "fwhm",
            "mixing",
        }:
            continue

        index = names.index(fixed_name)
        value = float(fixed_value)

        if fixed_name == "mixing":
            value = float(np.clip(value, 0.0, 1.0))

        p0[index] = value
        free_mask[index] = False

    free_index = np.flatnonzero(free_mask)

    def assemble(free_values):
        full = p0.copy()
        full[free_index] = free_values
        return full

    def wrapped_model(local_x, *free_values):
        parameters = dict(
            zip(names, assemble(free_values))
        )

        return _evaluate_complete_model(
            local_x,
            model_name,
            baseline_type,
            parameters,
        )

    if free_index.size == 0:
        optimized_values = p0.copy()
        covariance = np.zeros((p0.size, p0.size))

    else:
        start = np.minimum(
            np.maximum(p0, lower),
            upper,
        )

        free_values, free_covariance = curve_fit(
            wrapped_model,
            x,
            y,
            p0=start[free_index],
            bounds=(
                lower[free_index],
                upper[free_index],
            ),
            maxfev=int(max_fev),
        )

        optimized_values = assemble(free_values)

        covariance = np.zeros((p0.size, p0.size))
        covariance[
            np.ix_(free_index, free_index)
        ] = free_covariance

    optimized = dict(
        zip(names, optimized_values)
    )

    fitted = _evaluate_complete_model(
        x,
        model_name,
        baseline_type,
        optimized,
    )

    return (
        optimized,
        fitted,
        covariance,
    )


def _extract_parameters(parameters, model_name):
    """Return common peak parameters for all models."""
    amplitude = float(parameters["amplitude"])
    center = float(parameters["center"])
    fwhm = abs(float(parameters["fwhm"]))
    baseline = float(parameters.get("baseline", 0.0))

    mixing = (
        float(parameters["mixing"])
        if model_name == "Pseudo-Voigt"
        else DEFAULT_MIXING
    )

    return {
        "peak_position": center,
        "peak_amplitude": amplitude,
        "peak_intensity": amplitude + baseline,
        "fwhm": fwhm,
        "peak_area": peak_area(
            model_name,
            amplitude,
            fwhm,
            mixing,
        ),
        "mixing": (
            mixing
            if model_name == "Pseudo-Voigt"
            else None
        ),
    }


def _parameter_errors(
    covariance,
    model_name,
    baseline_type,
    fixed_names=(),
):
    """Return 1-sigma errors for center, amplitude, FWHM and mixing."""
    errors = {
        "center": None,
        "amplitude": None,
        "fwhm": None,
        "mixing": None,
    }

    covariance = np.asarray(covariance, dtype=float)
    names = _parameter_names(model_name, baseline_type)

    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or covariance.shape[0] != len(names)
    ):
        return errors

    variances = np.diag(covariance)

    for index, name in enumerate(names):
        if name not in errors or name in fixed_names:
            continue

        variance = variances[index]

        if np.isfinite(variance) and variance >= 0.0:
            errors[name] = float(np.sqrt(variance))

    return errors


def _area_error(
    covariance,
    model_name,
    baseline_type,
    parameters,
):
    """Return the 1-sigma uncertainty of the peak area, or None."""
    covariance = np.asarray(covariance, dtype=float)
    names = _parameter_names(model_name, baseline_type)

    if (
        covariance.ndim != 2
        or covariance.shape[0] != len(names)
        or covariance.shape[1] != len(names)
    ):
        return None

    columns = [
        names.index("amplitude"),
        names.index("fwhm"),
    ]

    if model_name == "Pseudo-Voigt":
        columns.append(names.index("mixing"))

    sub_covariance = covariance[np.ix_(columns, columns)]

    if not np.all(np.isfinite(sub_covariance)):
        return None

    return peak_area_error(
        model_name,
        float(parameters["amplitude"]),
        abs(float(parameters["fwhm"])),
        float(parameters.get("mixing", DEFAULT_MIXING)),
        sub_covariance,
    )


def _no_peak_result(
    message: str,
    fitted_curve=None,
) -> SingleFitResult:
    """Return an explicit no-peak result."""
    return _build_result(
        fit_status="no_peak",
        error_message=message,
        fitted_curve=fitted_curve,
        fit_source="automatic",
    )


def _status_message(status, metrics, settings):
    """Explain why a fitted peak is not valid (None for a valid one)."""
    if status == "valid":
        return None

    if status == "low_r_squared":
        minimum = float(settings.get("minimum_r_squared", 0.85))

        return f"R squared {metrics['r_squared']:.3f} is below the minimum {minimum:g}."

    return f"Fit classified as {status}"


def fit_single_spectrum(
    x_values,
    y_values,
    model_name: str,
    fit_settings: Mapping | None = None,
) -> SingleFitResult:
    """Fit one selected target peak and evaluate it across its ROI.

    Settings of note: baseline_type, peak_direction ("Positive only",
    "Negative only" or "Positive and negative"), fixed_parameters
    (amplitude, center, fwhm, mixing) and initial_mixing.
    """
    settings = dict(fit_settings or {})

    try:
        if model_name not in FITTING_MODELS:
            raise ValueError(
                "Unsupported fitting model: "
                f"{model_name}"
            )

        baseline_type = normalize_baseline_name(
            settings.get(
                "baseline_type",
                "Constant",
            )
        )

        direction = normalize_peak_direction(
            settings.get(
                "peak_direction",
                "Positive only",
            )
        )

        x, y = _validate_arrays(x_values, y_values)

        target_position = settings.get(
            "target_peak_position"
        )

        approved_peak_position = settings.get(
            "initial_peak_position"
        )

        if target_position is not None:
            approved_peak_position = float(
                target_position
            )
        elif settings.get(
            "skip_automatic_peak_detection",
            False,
        ):
            if approved_peak_position is None:
                raise ValueError(
                    "An approved peak position is required."
                )

            approved_peak_position = float(
                approved_peak_position
            )

        sign = _select_sign(
            x,
            y,
            direction,
            settings,
            approved_peak_position,
        )

        # From here on the spectrum is analysed as an upward peak. Results
        # are converted back to the original sign at the end.
        y = sign * y

        fixed_parameters = dict(
            settings.get("fixed_parameters") or {}
        )

        if "amplitude" in fixed_parameters:
            fixed_parameters["amplitude"] = (
                sign * float(fixed_parameters["amplitude"])
            )

        def to_original(values):
            return sign * np.asarray(values, dtype=float)

        if approved_peak_position is not None:
            if (
                approved_peak_position
                < float(x[0])
                or approved_peak_position
                > float(x[-1])
            ):
                raise ValueError(
                    "The target peak position is outside "
                    "the spectral axis."
                )

            initial_fwhm = estimate_peak_width(
                x,
                y,
                approved_peak_position,
            )

            peak = {
                "peak_index": None,
                "peak_position": approved_peak_position,
                "peak_amplitude": None,
                "initial_fwhm": initial_fwhm,
                "detection_baseline": (
                    _estimate_detection_baseline(y)
                ),
                "left_index": None,
                "right_index": None,
                "prominence": None,
            }
        else:
            peak = detect_primary_peak(
                x,
                y,
                settings,
            )

        if bool(settings.get("user_seeded_refit", False)):
            user_center = settings.get("initial_peak_position")
            user_fwhm = settings.get("initial_fwhm")

            if user_center is None or user_fwhm is None:
                raise ValueError(
                    "A seeded refit requires a seed position "
                    "and a seed FWHM."
                )

            user_center = float(user_center)
            user_fwhm = float(user_fwhm)

            if (
                not np.isfinite(user_center)
                or not np.isfinite(user_fwhm)
                or user_fwhm <= 0.0
                or user_center < float(x[0])
                or user_center > float(x[-1])
            ):
                raise ValueError(
                    "The seed must lie inside the spectral axis "
                    "and have a positive FWHM."
                )

            peak["peak_position"] = user_center
            peak["initial_fwhm"] = user_fwhm
            target_position = user_center

        multiplier = float(
            settings.get(
                "local_window_multiplier",
                3.0,
            )
        )

        minimum_points = int(
            settings.get(
                "minimum_local_fit_points",
                9,
            )
        )

        roi_minimum = settings.get("roi_minimum")
        roi_maximum = settings.get("roi_maximum")

        if roi_minimum is not None:
            roi_minimum = float(roi_minimum)

        if roi_maximum is not None:
            roi_maximum = float(roi_maximum)

        if (
            roi_minimum is not None
            and roi_maximum is not None
            and roi_minimum > roi_maximum
        ):
            roi_minimum, roi_maximum = (
                roi_maximum,
                roi_minimum,
            )

        first_mask, _, _ = _create_fit_window(
            x,
            peak["peak_position"],
            peak["initial_fwhm"],
            multiplier,
            minimum_points,
            roi_minimum,
            roi_maximum,
        )

        first_x = x[first_mask]
        first_y = y[first_mask]

        fast_mode = bool(
            settings.get("fast_mode", False)
        )

        seed_fwhm = settings.get("initial_fwhm")
        seed_center = settings.get("initial_peak_position")
        seed_mixing = settings.get("initial_mixing")

        if (
            fast_mode
            and seed_fwhm is not None
            and seed_center is not None
        ):
            first_parameters = {
                "center": float(seed_center),
                "fwhm": float(seed_fwhm),
                "amplitude": float(
                    peak.get("peak_amplitude") or 1.0
                ),
            }

            if seed_mixing is not None:
                first_parameters["mixing"] = float(seed_mixing)

            first_fwhm = float(seed_fwhm)

        else:
            first_parameters, _, _ = _fit_local_model(
                first_x,
                first_y,
                model_name,
                baseline_type,
                peak["peak_position"],
                peak["initial_fwhm"],
                max_fev=settings.get("maximum_fev", 30000),
                fixed_parameters=fixed_parameters,
                initial_mixing=seed_mixing,
            )

            first_fwhm = float(first_parameters["fwhm"])

        (
            second_mask,
            fit_minimum,
            fit_maximum,
        ) = _create_fit_window(
            x,
            first_parameters["center"],
            first_fwhm,
            multiplier,
            minimum_points,
            roi_minimum,
            roi_maximum,
        )

        local_x = x[second_mask]
        local_y = y[second_mask]

        (
            final_parameters,
            fitted_local,
            covariance,
        ) = _fit_local_model(
            local_x,
            local_y,
            model_name,
            baseline_type,
            first_parameters["center"],
            first_fwhm,
            max_fev=settings.get(
                "maximum_fev",
                4000 if fast_mode else 30000,
            ),
            fixed_parameters=fixed_parameters,
            initial_mixing=first_parameters.get(
                "mixing",
                seed_mixing,
            ),
        )

        return_fitted_curve = bool(
            settings.get(
                "return_fitted_curve",
                True,
            )
        )

        fitted_full = None

        if return_fitted_curve:
            fitted_full = np.full(
                y.shape,
                np.nan,
                dtype=float,
            )

            if (
                roi_minimum is not None
                and roi_maximum is not None
            ):
                roi_mask = (
                    (x >= roi_minimum)
                    & (x <= roi_maximum)
                )
            else:
                roi_mask = second_mask.copy()

            if np.count_nonzero(roi_mask) > 0:
                fitted_full[roi_mask] = (
                    _evaluate_complete_model(
                        x[roi_mask],
                        model_name,
                        baseline_type,
                        final_parameters,
                    )
                )

            fitted_full = to_original(fitted_full)

        residual = calculate_residual(
            local_y,
            fitted_local,
        )

        metrics = {
            "rmse": calculate_rmse(residual),
            "r_squared": calculate_r_squared(
                local_y,
                fitted_local,
            ),
        }

        parameters = _extract_parameters(
            final_parameters,
            model_name,
        )

        fixed_names = tuple(fixed_parameters)

        parameter_errors = _parameter_errors(
            covariance,
            model_name,
            baseline_type,
            fixed_names,
        )

        area_uncertainty = _area_error(
            covariance,
            model_name,
            baseline_type,
            final_parameters,
        )

        # Identity: the fitted center must remain at the selected target.
        if target_position is not None:
            target_position = float(
                target_position
            )

            maximum_shift = settings.get(
                "maximum_target_shift"
            )

            if maximum_shift is None:
                maximum_shift = max(
                    2.0 * float(
                        peak["initial_fwhm"]
                    ),
                    5.0
                    * float(
                        np.median(np.diff(x))
                    ),
                )

            maximum_shift = float(maximum_shift)

            if (
                abs(
                    parameters["peak_position"]
                    - target_position
                )
                > maximum_shift
            ):
                return _no_peak_result(
                    "Fitted center moved away from the "
                    "selected target peak.",
                    fitted_full,
                )

        # Presence: require a peak above local noise in the allowed direction.
        minimum_peak_snr = float(
            settings.get(
                "minimum_peak_snr",
                3.0,
            )
        )

        local_noise = _estimate_noise(
            local_y - fitted_local
        )

        if parameters["peak_amplitude"] <= 0.0:
            return _no_peak_result(
                "The fitted peak amplitude has the wrong "
                "sign or is zero.",
                fitted_full,
            )

        if (
            parameters["peak_amplitude"]
            < minimum_peak_snr * local_noise
        ):
            return _no_peak_result(
                "The target peak does not meet the minimum "
                "signal-to-noise requirement.",
                fitted_full,
            )

        # Width: apply optional user-configured physical limits.
        minimum_fwhm = settings.get(
            "minimum_fwhm"
        )
        maximum_fwhm = settings.get(
            "maximum_fwhm"
        )

        if minimum_fwhm is not None:
            if parameters["fwhm"] < float(minimum_fwhm):
                return _no_peak_result(
                    "The fitted FWHM is below the configured minimum.",
                    fitted_full,
                )

        if maximum_fwhm is not None:
            if parameters["fwhm"] > float(maximum_fwhm):
                return _no_peak_result(
                    "The fitted FWHM is above the configured maximum.",
                    fitted_full,
                )

        # Model support: peak-plus-baseline must improve on baseline only.
        minimum_improvement = float(
            settings.get(
                "minimum_model_improvement",
                0.02,
            )
        )

        baseline_only_values = (
            _baseline_initial_values(
                local_x,
                local_y,
                peak["peak_position"],
                baseline_type,
            )
        )

        baseline_only_curve = _baseline_curve(
            local_x,
            peak["peak_position"],
            baseline_type,
            baseline_only_values,
        )

        baseline_only_rmse = calculate_rmse(
            calculate_residual(
                local_y,
                baseline_only_curve,
            )
        )

        if baseline_only_rmse > 0.0:
            required_model_rmse = (
                baseline_only_rmse
                * (1.0 - minimum_improvement)
            )

            if metrics["rmse"] > required_model_rmse:
                return _no_peak_result(
                    "Peak-plus-baseline does not meaningfully "
                    "improve on baseline only.",
                    fitted_full,
                )

        status = _classify_status(
            parameters,
            metrics,
            settings,
            direction,
            sign,
        )

        def signed(value):
            return None if value is None else sign * value

        return _build_result(
            peak_position=parameters["peak_position"],
            peak_amplitude=sign * parameters["peak_amplitude"],
            peak_intensity=sign * parameters["peak_intensity"],
            fwhm=parameters["fwhm"],
            peak_area=sign * parameters["peak_area"],
            fit_residual=metrics["rmse"],
            r_squared=metrics["r_squared"],
            baseline_type=baseline_type,
            baseline=signed(
                final_parameters.get("baseline")
            ),
            baseline_slope=signed(
                final_parameters.get("baseline_slope")
            ),
            baseline_curvature=signed(
                final_parameters.get("baseline_curvature")
            ),
            detected_peak_position=peak["peak_position"],
            initial_fwhm=peak["initial_fwhm"],
            fit_minimum=fit_minimum,
            fit_maximum=fit_maximum,
            fitted_curve=fitted_full,
            fit_status=status,
            error_message=_status_message(status, metrics, settings),
            fit_source="automatic",
            peak_position_error=parameter_errors["center"],
            peak_amplitude_error=parameter_errors["amplitude"],
            fwhm_error=parameter_errors["fwhm"],
            peak_area_error=area_uncertainty,
            mixing=parameters["mixing"],
            mixing_error=parameter_errors["mixing"],
            peak_polarity=sign,
        )

    except (
        ValueError,
        RuntimeError,
        ArithmeticError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        return _build_result(
            fit_status="fit_failed",
            error_message=str(exc),
            fit_source="automatic",
        )
