
import numpy as np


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
    """Evaluate a weighted Gaussian/Lorentzian pseudo-Voigt peak."""
    eta = float(np.clip(mixing_parameter, 0.0, 1.0))
    gaussian_part = gaussian(x, amplitude, center, gaussian_width, 0.0)
    lorentzian_part = lorentzian(x, amplitude, center, lorentzian_width, 0.0)
    return baseline + eta * lorentzian_part + (1.0 - eta) * gaussian_part

def evaluate_baseline(
    x,
    center: float,
    baseline_type: str,
    baseline: float,
    slope: float = 0.0,
    curvature: float = 0.0,
):
    """Evaluate a baseline centered around the fitted peak center."""
    x_values = np.asarray(
        x,
        dtype=float,
    )

    relative_x = x_values - float(center)

    if baseline_type == "Constant":
        return np.full_like(
            x_values,
            float(baseline),
            dtype=float,
        )

    if baseline_type == "Linear":
        return (
            float(baseline)
            + float(slope) * relative_x
        )

    if baseline_type == "Polynomial degree 2":
        return (
            float(baseline)
            + float(slope) * relative_x
            + float(curvature) * relative_x ** 2
        )

    raise ValueError(
        f"Unknown baseline type: {baseline_type}"
    )


def baseline_parameter_names(
    baseline_type: str,
) -> list[str]:
    """Return fitted baseline parameter names."""
    if baseline_type == "Constant":
        return [
            "baseline",
        ]

    if baseline_type == "Linear":
        return [
            "baseline",
            "baseline_slope",
        ]

    if baseline_type == "Polynomial degree 2":
        return [
            "baseline",
            "baseline_slope",
            "baseline_curvature",
        ]

    raise ValueError(
        f"Unknown baseline type: {baseline_type}"
    )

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
        20001,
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