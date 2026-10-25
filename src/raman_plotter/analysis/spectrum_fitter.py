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
    validate_fit_parameters,
)
from .fitting_models import (
    baseline_parameter_names,
    calculate_fwhm,
    calculate_peak_area,
    evaluate_baseline,
    gaussian,
    lorentzian,
    pseudo_voigt,
)


_PEAK_FUNCTIONS = {
    "Lorentzian": lorentzian,
    "Gaussian": gaussian,
}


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
    """Locate the strongest physically plausible local peak."""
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
    """Estimate an initial FWHM near an approved peak position."""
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


def _baseline_initial_values(
    x_values,
    y_values,
    center,
    baseline_type,
):
    """Estimate baseline parameters using local-edge data."""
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


def _evaluate_peak(
    x_values,
    model_name,
    parameters,
):
    """Evaluate a zero-baseline peak component."""
    if model_name in _PEAK_FUNCTIONS:
        return _PEAK_FUNCTIONS[model_name](
            x_values,
            parameters["amplitude"],
            parameters["center"],
            parameters["fwhm"],
            0.0,
        )

    if model_name == "Pseudo-Voigt":
        return pseudo_voigt(
            x_values,
            parameters["amplitude"],
            parameters["center"],
            parameters["gaussian_width"],
            parameters["lorentzian_width"],
            parameters["mixing_parameter"],
            0.0,
        )

    raise ValueError(
        f"Unsupported fitting model: {model_name}"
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

    background = evaluate_baseline(
        x_values,
        parameters["center"],
        baseline_type,
        parameters["baseline"],
        parameters.get("baseline_slope", 0.0),
        parameters.get(
            "baseline_curvature",
            0.0,
        ),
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
            "gaussian_width",
            "lorentzian_width",
            "mixing_parameter",
        ]
    else:
        raise ValueError(
            f"Unsupported fitting model: {model_name}"
        )

    return (
        peak_names
        + baseline_parameter_names(baseline_type)
    )


def _fit_local_model(
    x_values,
    y_values,
    model_name,
    baseline_type,
    initial_center,
    initial_fwhm,
):
    """Fit one model and baseline over one local spectrum."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    baseline_values = _baseline_initial_values(
        x,
        y,
        initial_center,
        baseline_type,
    )

    preliminary_baseline = evaluate_baseline(
        x,
        initial_center,
        baseline_type,
        baseline_values["baseline"],
        baseline_values.get(
            "baseline_slope",
            0.0,
        ),
        baseline_values.get(
            "baseline_curvature",
            0.0,
        ),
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

    if model_name in {
        "Lorentzian",
        "Gaussian",
    }:
        p0 = [
            amplitude,
            float(initial_center),
            max(
                float(initial_fwhm),
                minimum_width,
            ),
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
    else:
        p0 = [
            amplitude,
            float(initial_center),
            max(
                float(initial_fwhm),
                minimum_width,
            ),
            max(
                float(initial_fwhm),
                minimum_width,
            ),
            0.5,
        ]

        lower = [
            0.0,
            float(x[0]),
            minimum_width,
            minimum_width,
            0.0,
        ]

        upper = [
            np.inf,
            float(x[-1]),
            maximum_width,
            maximum_width,
            1.0,
        ]

    for parameter_name in (
        baseline_parameter_names(baseline_type)
    ):
        p0.append(
            baseline_values.get(
                parameter_name,
                0.0,
            )
        )
        lower.append(-np.inf)
        upper.append(np.inf)

    def wrapped_model(local_x, *parameter_values):
        parameters = dict(
            zip(names, parameter_values)
        )

        return _evaluate_complete_model(
            local_x,
            model_name,
            baseline_type,
            parameters,
        )

    optimized_values, covariance = curve_fit(
        wrapped_model,
        x,
        y,
        p0=p0,
        bounds=(lower, upper),
        maxfev=30000,
    )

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
    area_parameters = dict(parameters)

    if model_name in {
        "Lorentzian",
        "Gaussian",
    }:
        area_parameters["fwhm"] = parameters[
            "fwhm"
        ]

    fwhm = calculate_fwhm(
        area_parameters,
        model_name,
    )

    area = calculate_peak_area(
        area_parameters,
        model_name,
    )

    amplitude = float(parameters["amplitude"])
    center = float(parameters["center"])
    baseline = float(parameters["baseline"])

    return {
        "peak_position": center,
        "peak_amplitude": amplitude,
        "peak_intensity": amplitude + baseline,
        "fwhm": fwhm,
        "peak_area": area,
    }


def _no_peak_result(
    message: str,
    fitted_curve=None,
) -> SingleFitResult:
    """Return an explicit no-peak result."""
    return SingleFitResult(
        fit_status="no_peak",
        error_message=message,
        fitted_curve=fitted_curve,
        fit_source="automatic",
    )


def fit_single_spectrum(
    x_values,
    y_values,
    model_name: str,
    fit_settings: Mapping | None = None,
) -> SingleFitResult:
    """Fit one selected target peak and evaluate it across its ROI."""
    settings = dict(fit_settings or {})

    try:
        if model_name not in FITTING_MODELS:
            raise ValueError(
                "Unsupported fitting model: "
                f"{model_name}"
            )

        baseline_type = settings.get(
            "baseline_type",
            "Constant",
        )

        if baseline_type not in {
            "Constant",
            "Linear",
            "Polynomial degree 2",
        }:
            raise ValueError(
                "Unsupported baseline type: "
                f"{baseline_type}"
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

        first_parameters, _, _ = _fit_local_model(
            first_x,
            first_y,
            model_name,
            baseline_type,
            peak["peak_position"],
            peak["initial_fwhm"],
        )

        first_fwhm = calculate_fwhm(
            first_parameters,
            model_name,
        )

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
            _,
        ) = _fit_local_model(
            local_x,
            local_y,
            model_name,
            baseline_type,
            first_parameters["center"],
            first_fwhm,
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

            if (
                np.count_nonzero(roi_mask)
                > 0
            ):
                fitted_full[roi_mask] = (
                    _evaluate_complete_model(
                        x[roi_mask],
                        model_name,
                        baseline_type,
                        final_parameters,
                    )
                )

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

        # Presence: require a positive peak above local noise.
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
                "The fitted peak amplitude is not positive.",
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
            if (
                parameters["fwhm"]
                < float(minimum_fwhm)
            ):
                return _no_peak_result(
                    "The fitted FWHM is below the configured minimum.",
                    fitted_full,
                )

        if maximum_fwhm is not None:
            if (
                parameters["fwhm"]
                > float(maximum_fwhm)
            ):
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

        baseline_only_curve = evaluate_baseline(
            local_x,
            peak["peak_position"],
            baseline_type,
            baseline_only_values["baseline"],
            baseline_only_values.get(
                "baseline_slope",
                0.0,
            ),
            baseline_only_values.get(
                "baseline_curvature",
                0.0,
            ),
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

        status = classify_fit_status(
            parameters,
            metrics,
            settings,
        )

        return SingleFitResult(
            peak_position=parameters[
                "peak_position"
            ],
            peak_amplitude=parameters[
                "peak_amplitude"
            ],
            peak_intensity=parameters[
                "peak_intensity"
            ],
            fwhm=parameters["fwhm"],
            peak_area=parameters["peak_area"],
            fit_residual=metrics["rmse"],
            r_squared=metrics["r_squared"],
            baseline_type=baseline_type,
            baseline=final_parameters.get(
                "baseline"
            ),
            baseline_slope=final_parameters.get(
                "baseline_slope"
            ),
            baseline_curvature=final_parameters.get(
                "baseline_curvature"
            ),
            detected_peak_position=peak[
                "peak_position"
            ],
            initial_fwhm=peak["initial_fwhm"],
            fit_minimum=fit_minimum,
            fit_maximum=fit_maximum,
            fitted_curve=fitted_full,
            fit_status=status,
            error_message=(
                None
                if status == "valid"
                else f"Fit classified as {status}"
            ),
            fit_source="automatic",
        )

    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
    ) as exc:
        return SingleFitResult(
            fit_status="fit_failed",
            error_message=str(exc),
            fit_source="automatic",
        )