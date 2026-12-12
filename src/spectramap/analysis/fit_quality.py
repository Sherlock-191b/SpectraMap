# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from .fit_statistics import (
    calculate_r_squared,
    calculate_residual,
)
from .fitting_models import direction_signs


__all__ = [
    "calculate_residual",
    "calculate_rmse",
    "calculate_r_squared",
    "validate_fit_parameters",
    "classify_fit_status",
    "calculate_quality_flags",
    "calculate_rejection_reasons",
    "evaluate_fit_quality",
]


def _value(parameters, *names):
    """Return the first available parameter among several accepted names."""
    for name in names:
        if name in parameters and parameters[name] is not None:
            return parameters[name]

    return None


def calculate_rmse(residual) -> float:
    """Return root mean square error of residuals."""
    values = np.asarray(residual, dtype=float)
    return float(
        np.sqrt(np.mean(values ** 2))
    )


def validate_fit_parameters(
    parameters,
    direction: str = "Positive only",
) -> bool:
    """Check that the fitted one-peak result is physically usable.

    The amplitude sign must match the allowed peak direction, the FWHM
    must be positive, and the area must have the same sign as the
    amplitude.
    """
    amplitude = _value(parameters, "peak_amplitude", "amplitude")
    position = _value(parameters, "peak_position", "center")
    fwhm = _value(parameters, "fwhm")
    area = _value(parameters, "peak_area", "area")

    values = (amplitude, position, fwhm, area)

    if any(value is None for value in values):
        return False

    if not all(np.isfinite(value) for value in values):
        return False

    sign = int(np.sign(amplitude))

    if sign not in direction_signs(direction):
        return False

    return bool(
        fwhm > 0
        and area * amplitude > 0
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

    direction = thresholds.get(
        "peak_direction",
        "Positive only",
    )

    if not validate_fit_parameters(parameters, direction):
        return "invalid_parameters"

    minimum_amplitude = thresholds.get(
        "minimum_amplitude"
    )

    amplitude_value = _value(
        parameters,
        "peak_amplitude",
        "amplitude",
    )

    if (
        minimum_amplitude is not None
        and amplitude_value is not None
        and abs(amplitude_value) < float(minimum_amplitude)
    ):
        return "low_signal"

    r_squared = metrics.get("r_squared")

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


def calculate_quality_flags(
    parameters,
    metrics=None,
    thresholds=None,
    local_noise: float | None = None,
) -> list[str]:
    """Return non-fatal review flags for a fitted peak."""
    metrics = metrics or {}
    thresholds = thresholds or {}

    flags: list[str] = []

    if parameters is None:
        flags.append("missing parameters")
        return flags

    amplitude = _value(parameters, "peak_amplitude", "amplitude")
    center = _value(parameters, "peak_position", "center")
    fwhm = _value(parameters, "fwhm")

    direction = thresholds.get(
        "peak_direction",
        "Positive only",
    )

    if amplitude is None or not np.isfinite(amplitude):
        flags.append("unstable amplitude")
    elif amplitude == 0.0:
        flags.append("zero amplitude")
    elif int(np.sign(amplitude)) not in direction_signs(direction):
        flags.append("peak direction not allowed")

    if center is None or not np.isfinite(center):
        flags.append("unstable center")

    if fwhm is None or not np.isfinite(fwhm):
        flags.append("unstable width")
    elif fwhm <= 0.0:
        flags.append("non-positive width")

    minimum_fwhm = thresholds.get(
        "minimum_fwhm"
    )
    maximum_fwhm = thresholds.get(
        "maximum_fwhm"
    )

    if (
        fwhm is not None
        and np.isfinite(fwhm)
        and minimum_fwhm is not None
        and fwhm < float(minimum_fwhm)
    ):
        flags.append("unusual narrow width")

    if (
        fwhm is not None
        and np.isfinite(fwhm)
        and maximum_fwhm is not None
        and fwhm > float(maximum_fwhm)
    ):
        flags.append("unusual broad width")

    r_squared = metrics.get("r_squared")

    if (
        r_squared is not None
        and np.isfinite(r_squared)
        and r_squared
        < float(
            thresholds.get(
                "minimum_r_squared",
                0.85,
            )
        )
    ):
        flags.append("low R²")

    if local_noise is not None and np.isfinite(
        local_noise
    ):
        minimum_peak_snr = float(
            thresholds.get(
                "minimum_peak_snr",
                3.0,
            )
        )

        if (
            amplitude is not None
            and np.isfinite(amplitude)
            and abs(amplitude)
            < minimum_peak_snr * local_noise
        ):
            flags.append("weak signal")

    return flags


def calculate_rejection_reasons(
    parameters,
    metrics=None,
    thresholds=None,
    target_position: float | None = None,
    local_noise: float | None = None,
) -> list[str]:
    """Return reasons why a fit would normally be flagged for review.

    These reasons are informational. They no longer turn a fitted pixel
    into "no_peak"; only the detection test does that.
    """
    metrics = metrics or {}
    thresholds = thresholds or {}

    reasons: list[str] = []

    if parameters is None:
        reasons.append("missing fitted parameters")
        return reasons

    direction = thresholds.get(
        "peak_direction",
        "Positive only",
    )

    if not validate_fit_parameters(parameters, direction):
        reasons.append(
            "invalid or non-physical fitted parameters"
        )

    amplitude = _value(parameters, "peak_amplitude", "amplitude")
    center = _value(parameters, "peak_position", "center")
    fwhm = _value(parameters, "fwhm")

    minimum_amplitude = thresholds.get(
        "minimum_amplitude"
    )

    if (
        minimum_amplitude is not None
        and amplitude is not None
        and np.isfinite(amplitude)
        and abs(amplitude) < float(minimum_amplitude)
    ):
        reasons.append(
            "peak amplitude below minimum"
        )

    if (
        amplitude is not None
        and np.isfinite(amplitude)
        and local_noise is not None
        and np.isfinite(local_noise)
    ):
        minimum_peak_snr = float(
            thresholds.get(
                "minimum_peak_snr",
                3.0,
            )
        )

        if (
            abs(amplitude)
            < minimum_peak_snr * local_noise
        ):
            reasons.append(
                "peak signal-to-noise below minimum"
            )

    if (
        fwhm is not None
        and np.isfinite(fwhm)
    ):
        minimum_fwhm = thresholds.get(
            "minimum_fwhm"
        )
        maximum_fwhm = thresholds.get(
            "maximum_fwhm"
        )

        if (
            minimum_fwhm is not None
            and fwhm < float(minimum_fwhm)
        ):
            reasons.append(
                "FWHM below configured minimum"
            )

        if (
            maximum_fwhm is not None
            and fwhm > float(maximum_fwhm)
        ):
            reasons.append(
                "FWHM above configured maximum"
            )

    r_squared = metrics.get("r_squared")

    if r_squared is None:
        reasons.append("missing R²")
    elif not np.isfinite(r_squared):
        reasons.append("non-finite R²")
    elif r_squared < float(
        thresholds.get(
            "minimum_r_squared",
            0.85,
        )
    ):
        reasons.append(
            "R² below configured minimum"
        )

    if (
        target_position is not None
        and center is not None
        and np.isfinite(center)
    ):
        maximum_shift = thresholds.get(
            "maximum_target_shift"
        )

        if maximum_shift is not None:
            maximum_shift = float(
                maximum_shift
            )

            if (
                abs(center - float(target_position))
                > maximum_shift
            ):
                reasons.append(
                    "fitted center moved away from "
                    "the selected target"
                )

    return reasons


def evaluate_fit_quality(
    parameters,
    metrics=None,
    thresholds=None,
    target_position: float | None = None,
    local_noise: float | None = None,
) -> dict:
    """Return the fit status, review reasons, and review flags.

    The status always comes from classify_fit_status, so a real peak with
    a poor fit is reported as "low_r_squared" or "low_signal" and is never
    relabelled as "no_peak".
    """
    metrics = metrics or {}
    thresholds = thresholds or {}

    rejection_reasons = (
        calculate_rejection_reasons(
            parameters,
            metrics,
            thresholds,
            target_position,
            local_noise,
        )
    )

    quality_flags = calculate_quality_flags(
        parameters,
        metrics,
        thresholds,
        local_noise,
    )

    status = classify_fit_status(
        parameters,
        metrics,
        thresholds,
    )

    return {
        "status": status,
        "rejection_reasons": rejection_reasons,
        "quality_flags": quality_flags,
    }