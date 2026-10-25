import numpy as np


def calculate_residual(y_raw, y_fit) -> np.ndarray:
    """Return pointwise measured-minus-fitted residuals."""
    raw = np.asarray(y_raw, dtype=float)
    fitted = np.asarray(y_fit, dtype=float)

    if raw.shape != fitted.shape:
        raise ValueError(
            "Raw and fitted arrays must have the same shape"
        )

    return raw - fitted


def calculate_rmse(residual) -> float:
    """Return root mean square error of residuals."""
    values = np.asarray(residual, dtype=float)
    return float(
        np.sqrt(np.mean(values ** 2))
    )


def calculate_r_squared(y_raw, y_fit) -> float:
    """Return coefficient of determination, or NaN for zero-variance data."""
    raw = np.asarray(y_raw, dtype=float)
    fitted = np.asarray(y_fit, dtype=float)

    if raw.shape != fitted.shape:
        raise ValueError(
            "Raw and fitted arrays must have the same shape"
        )

    total = np.sum(
        (raw - np.mean(raw)) ** 2
    )

    if total == 0:
        return float("nan")

    return float(
        1.0
        - np.sum((raw - fitted) ** 2)
        / total
    )


def validate_fit_parameters(parameters) -> bool:
    """Check that the fitted one-peak result is physically usable."""
    required = (
        "peak_amplitude",
        "peak_position",
        "fwhm",
        "peak_area",
    )

    if not all(
        key in parameters for key in required
    ):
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

    if not validate_fit_parameters(parameters):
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

    amplitude = parameters.get("amplitude")
    center = parameters.get("center")
    fwhm = parameters.get("fwhm")

    if amplitude is None or not np.isfinite(
        amplitude
    ):
        flags.append("unstable amplitude")
    elif amplitude <= 0.0:
        flags.append("non-positive amplitude")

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
            and amplitude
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
    """Return reasons why an automatic target fit was rejected."""
    metrics = metrics or {}
    thresholds = thresholds or {}

    reasons: list[str] = []

    if parameters is None:
        reasons.append("missing fitted parameters")
        return reasons

    if not validate_fit_parameters(parameters):
        reasons.append(
            "invalid or non-physical fitted parameters"
        )

    amplitude = parameters.get("amplitude")
    center = parameters.get("center")
    fwhm = parameters.get("fwhm")

    minimum_amplitude = thresholds.get(
        "minimum_amplitude"
    )

    if (
        minimum_amplitude is not None
        and amplitude is not None
        and np.isfinite(amplitude)
        and amplitude < float(minimum_amplitude)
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
            amplitude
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
    """Return automatic status, rejection reasons, and review flags."""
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

    if rejection_reasons:
        status = "no_peak"
    else:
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