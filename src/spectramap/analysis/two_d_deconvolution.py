# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations


from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import curve_fit, linear_sum_assignment

from .fitting_models import (
    DEFAULT_MIXING,
    normalize_baseline_name,
    normalize_peak_direction,
    peak_area,
    peak_area_error,
)
from .peak_evidence import evaluate_map_evidence



SUPPORTED_MODELS = (
    "Gaussian",
    "Lorentzian",
    "Pseudo-Voigt",
)



@dataclass
class DeconvolutionComponent:
    """One user-defined spectral component."""


    name: str = "Peak 1"
    model: str = "Lorentzian"


    center: float = 0.0
    fwhm: float = 1.0
    amplitude: float = 1.0


    fixed_center: bool = False
    fixed_fwhm: bool = False
    fixed_amplitude: bool = False


    lower_center: float | None = None
    upper_center: float | None = None


    lower_fwhm: float | None = None
    upper_fwhm: float | None = None


    lower_amplitude: float | None = None
    upper_amplitude: float | None = None


    # Pseudo-Voigt only: fraction of Lorentzian character (0 to 1). These
    # fields come last so existing positional construction keeps working.
    mixing: float = DEFAULT_MIXING
    fixed_mixing: bool = False
    lower_mixing: float | None = None
    upper_mixing: float | None = None



@dataclass
class RepresentativeFitResult:
    """Result of fitting one representative spectrum."""


    x: np.ndarray
    y: np.ndarray
    total_fit: np.ndarray
    baseline: np.ndarray
    residual: np.ndarray
    component_curves: dict[str, np.ndarray]
    components: list[DeconvolutionComponent]
    r_squared: float
    success: bool
    message: str = ""
    component_errors: list | None = None



class DeconvolutionResultMap:
    """Per-pixel deconvolution result compatible with the heat-map renderer.

    Component curves are not stored. They are evaluated on demand from the
    per-pixel center, FWHM, amplitude and mixing. Only the total fitted
    curve is stored, in one float32 array shared by every component map.
    """


    PROPERTY_NAMES = (
        "peak_position",
        "peak_amplitude",
        "peak_intensity",
        "fwhm",
        "peak_area",
        "fit_residual",
        "r_squared",
        "mixing",
        "mixing_error",
    )


    def __init__(
        self,
        shape: tuple[int, int],
        n_points: int,
        shared_total_curves=None,
    ):
        self.shape = shape
        self.n_points = int(n_points)


        self.peak_position = np.full(shape, np.nan, dtype=float)
        self.peak_amplitude = np.full(shape, np.nan, dtype=float)
        self.peak_intensity = np.full(shape, np.nan, dtype=float)
        self.fwhm = np.full(shape, np.nan, dtype=float)
        self.peak_area = np.full(shape, np.nan, dtype=float)
        self.fit_residual = np.full(shape, np.nan, dtype=float)
        self.r_squared = np.full(shape, np.nan, dtype=float)


        self.fit_status = np.full(shape, "not_processed", dtype=object)
        self.error_message = np.full(shape, "", dtype=object)


        self.baseline = np.full(shape, np.nan, dtype=float)
        self.baseline_slope = np.full(shape, np.nan, dtype=float)
        self.baseline_curvature = np.zeros(shape, dtype=float)


        self.detected_peak_position = np.full(shape, np.nan, dtype=float)
        self.initial_fwhm = np.full(shape, np.nan, dtype=float)


        self.fit_minimum = np.full(shape, np.nan, dtype=float)
        self.fit_maximum = np.full(shape, np.nan, dtype=float)


        self.fit_source = np.full(
            shape,
            "deconvolution",
            dtype=object,
        )

        self.detection_p_value = np.full(shape, np.nan, dtype=float)
        self.detection_score = np.full(shape, np.nan, dtype=float)

        self.peak_position_error = np.full(shape, np.nan, dtype=float)
        self.peak_amplitude_error = np.full(shape, np.nan, dtype=float)
        self.fwhm_error = np.full(shape, np.nan, dtype=float)

        self.peak_area_error = np.full(shape, np.nan, dtype=float)
        self.mixing = np.full(shape, np.nan, dtype=float)
        self.mixing_error = np.full(shape, np.nan, dtype=float)
        self.peak_polarity = np.full(shape, np.nan, dtype=float)

        # Per-component curves are evaluated on demand; this stays None.
        self.fitted_curves = None
        self.total_fitted_curves = shared_total_curves


        self.components = []
        self.component_labels = []
        self.baseline_mode = "Constant"


        self.roi_minimum = None
        self.roi_maximum = None


        self.screened_pixel_count = 0
        self.skipped_pixel_count = 0


        self.is_quick_validation = False
        self.validation_row_limit = None
        self.validation_total_rows = int(shape[0])


    def get_property(self, property_name: str) -> np.ndarray:
        if property_name not in self.PROPERTY_NAMES:
            raise ValueError(
                f"Unknown deconvolution property: {property_name}"
            )

        values = getattr(self, property_name, None)

        if values is None:
            raise KeyError(
                f"Property is not available: {property_name}"
            )

        return np.asarray(values, dtype=float)



def _gaussian(x, center, fwhm, amplitude):
    width = max(float(fwhm), np.finfo(float).eps)
    return amplitude * np.exp(
        -4.0 * np.log(2.0) * ((x - center) / width) ** 2
    )



def _lorentzian(x, center, fwhm, amplitude):
    width = max(float(fwhm), np.finfo(float).eps)
    return amplitude / (
        1.0 + (2.0 * (x - center) / width) ** 2
    )



def _pseudo_voigt(
    x,
    center,
    fwhm,
    amplitude,
    mixing=DEFAULT_MIXING,
):
    eta = float(np.clip(mixing, 0.0, 1.0))

    return (1.0 - eta) * _gaussian(
        x, center, fwhm, amplitude
    ) + eta * _lorentzian(
        x, center, fwhm, amplitude
    )



def _component_curve(
    x,
    component,
    center,
    fwhm,
    amplitude,
    mixing=None,
):
    if component.model == "Gaussian":
        return _gaussian(x, center, fwhm, amplitude)


    if component.model == "Pseudo-Voigt":
        return _pseudo_voigt(
            x,
            center,
            fwhm,
            amplitude,
            component.mixing if mixing is None else mixing,
        )


    return _lorentzian(x, center, fwhm, amplitude)



def _component_area(
    component,
    center,
    fwhm,
    amplitude,
    mixing=None,
):
    width = max(abs(float(fwhm)), np.finfo(float).eps)

    return peak_area(
        component.model,
        float(amplitude),
        width,
        component.mixing if mixing is None else float(mixing),
    )



def evaluate_pixel_components(
    result_maps,
    row,
    column,
    x_values,
):
    """Return [(name, curve or None), ...] for one pixel.

    Each curve is evaluated from the stored per-pixel center, FWHM,
    amplitude and mixing, so no per-component curve storage is required.
    """
    x_values = np.asarray(x_values, dtype=float)
    curves = []


    for result_map in result_maps:
        components = getattr(result_map, "components", None) or []
        index = len(curves)


        if index >= len(components):
            break


        component = components[index]


        center = float(result_map.peak_position[row, column])
        fwhm = float(result_map.fwhm[row, column])
        amplitude = float(result_map.peak_amplitude[row, column])


        if not (
            np.isfinite(center)
            and np.isfinite(fwhm)
            and np.isfinite(amplitude)
        ):
            curves.append((component.name, None))
            continue


        mixing = None
        mixing_array = getattr(result_map, "mixing", None)

        if mixing_array is not None:
            stored = float(mixing_array[row, column])

            if np.isfinite(stored):
                mixing = stored


        curves.append(
            (
                component.name,
                _component_curve(
                    x_values,
                    component,
                    center,
                    fwhm,
                    amplitude,
                    mixing,
                ),
            )
        )


    return curves



def _build_parameter_layout(components, baseline_mode="Constant"):
    """Return parameter names, initial values, and bounds."""
    mode = normalize_baseline_name(baseline_mode)

    names = []
    initial = []
    lower = []
    upper = []


    for index, component in enumerate(components):
        prefix = f"c{index}"


        if not component.fixed_center:
            names.append(f"{prefix}_center")
            initial.append(float(component.center))
            lower.append(
                float(component.lower_center)
                if component.lower_center is not None
                else -np.inf
            )
            upper.append(
                float(component.upper_center)
                if component.upper_center is not None
                else np.inf
            )


        if not component.fixed_fwhm:
            names.append(f"{prefix}_fwhm")
            initial.append(max(float(component.fwhm), 1e-12))
            lower.append(
                float(component.lower_fwhm)
                if component.lower_fwhm is not None
                else 1e-12
            )
            upper.append(
                float(component.upper_fwhm)
                if component.upper_fwhm is not None
                else np.inf
            )


        if not component.fixed_amplitude:
            names.append(f"{prefix}_amplitude")
            initial.append(float(component.amplitude))
            lower.append(
                float(component.lower_amplitude)
                if component.lower_amplitude is not None
                else -np.inf
            )
            upper.append(
                float(component.upper_amplitude)
                if component.upper_amplitude is not None
                else np.inf
            )


        if (
            component.model == "Pseudo-Voigt"
            and not component.fixed_mixing
        ):
            names.append(f"{prefix}_mixing")
            initial.append(
                float(np.clip(component.mixing, 0.0, 1.0))
            )
            lower.append(
                max(float(component.lower_mixing), 0.0)
                if component.lower_mixing is not None
                else 0.0
            )
            upper.append(
                min(float(component.upper_mixing), 1.0)
                if component.upper_mixing is not None
                else 1.0
            )


    baseline_names = []


    if mode != "None":
        baseline_names.append("baseline_offset")


    if mode in ("Linear", "Polynomial degree 2"):
        baseline_names.append("baseline_slope")


    if mode == "Polynomial degree 2":
        baseline_names.append("baseline_curvature")


    names.extend(baseline_names)
    initial.extend([0.0] * len(baseline_names))
    lower.extend([-np.inf] * len(baseline_names))
    upper.extend([np.inf] * len(baseline_names))


    return names, np.asarray(initial, dtype=float), (
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
    )



def _unpack_parameters(parameters, names, components):
    """Return per-component (center, fwhm, amplitude, mixing) and baseline."""
    values = dict(zip(names, parameters))
    unpacked = []


    for index, component in enumerate(components):
        prefix = f"c{index}"


        center = (
            float(component.center)
            if component.fixed_center
            else float(values[f"{prefix}_center"])
        )
        fwhm = (
            float(component.fwhm)
            if component.fixed_fwhm
            else float(values[f"{prefix}_fwhm"])
        )
        amplitude = (
            float(component.amplitude)
            if component.fixed_amplitude
            else float(values[f"{prefix}_amplitude"])
        )
        mixing = (
            float(values[f"{prefix}_mixing"])
            if f"{prefix}_mixing" in values
            else float(component.mixing)
        )


        unpacked.append((center, fwhm, amplitude, mixing))


    return (
        unpacked,
        float(values.get("baseline_offset", 0.0)),
        float(values.get("baseline_slope", 0.0)),
        float(values.get("baseline_curvature", 0.0)),
    )



def _baseline_values(x, offset, slope, curvature, x_reference, mode):
    """Evaluate the baseline for a normalized baseline mode."""
    centered = x - x_reference


    if mode == "None":
        return np.zeros_like(x, dtype=float)


    if mode == "Constant":
        return np.full_like(x, offset, dtype=float)


    if mode == "Polynomial degree 2":
        return offset + slope * centered + curvature * centered ** 2


    return offset + slope * centered



def _model_function(
    x,
    *parameters,
    names,
    components,
    x_reference,
    baseline_mode,
):
    unpacked, offset, slope, curvature = _unpack_parameters(
        parameters, names, components
    )


    total = _baseline_values(
        x,
        offset,
        slope,
        curvature,
        x_reference,
        baseline_mode,
    )


    for component, (center, fwhm, amplitude, mixing) in zip(
        components, unpacked
    ):
        total = total + _component_curve(
            x, component, center, fwhm, amplitude, mixing
        )


    return total



def _prepare_spectrum(x_values, y_values):
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)


    if x.size != y.size:
        raise ValueError("X and Y arrays must have equal length.")


    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]


    if x.size < 5:
        raise ValueError("At least five finite points are required.")


    order = np.argsort(x)
    return x[order], y[order]



def screen_pixel_for_deconvolution(
    x_values,
    y_values,
    components,
    roi_start=None,
    roi_end=None,
    minimum_snr=3.0,
    minimum_dynamic_range_ratio=0.01,
):
    """Return whether a pixel contains enough structure to justify a fit."""
    try:
        x, y = _prepare_spectrum(x_values, y_values)
    except ValueError as exc:
        return False, str(exc)


    if roi_start is not None and roi_end is not None:
        lower = min(float(roi_start), float(roi_end))
        upper = max(float(roi_start), float(roi_end))
        mask = (x >= lower) & (x <= upper)
        x = x[mask]
        y = y[mask]


    if x.size < 10:
        return False, "Too few finite points in the fitting range."


    baseline = float(np.percentile(y, 10))
    signal = y - baseline
    dynamic_range = float(np.ptp(signal))


    numerical_floor = (
        np.finfo(float).eps
        * max(1.0, float(np.max(np.abs(y))))
    )


    differences = np.diff(signal)
    difference_median = float(np.median(differences))
    difference_mad = float(
        np.median(
            np.abs(differences - difference_median)
        )
    )


    noise = max(
        1.4826 * difference_mad / np.sqrt(2.0),
        numerical_floor,
    )


    if dynamic_range <= max(
        minimum_snr * noise,
        numerical_floor,
    ):
        return False, "No significant spectral structure above noise."


    if dynamic_range < minimum_dynamic_range_ratio * max(
        abs(float(np.max(y))),
        numerical_floor,
    ):
        return False, "Signal dynamic range is too small."


    component_signal_found = False


    for component in components:
        center = float(component.center)
        width = max(float(component.fwhm), np.finfo(float).eps)


        window = np.abs(x - center) <= 2.0 * width


        if np.count_nonzero(window) < 5:
            continue


        local_signal = signal[window]


        if float(np.max(local_signal)) >= minimum_snr * noise:
            component_signal_found = True
            break


    if not component_signal_found:
        return (
            False,
            "No component has structure above noise.",
        )


    return True, ""


def _component_errors(names, covariance, components, unpacked=None):
    """Return one dict of 1-sigma errors per component (None if unknown).

    Keys: center, fwhm, amplitude, mixing and area. The area error uses the
    covariance between amplitude, FWHM (and mixing); fixed parameters count
    as exactly known.
    """
    result = [
        {
            "center": None,
            "fwhm": None,
            "amplitude": None,
            "mixing": None,
            "area": None,
        }
        for _ in components
    ]

    covariance = np.asarray(covariance, dtype=float)

    if (
        covariance.ndim != 2
        or covariance.shape[0] != len(names)
        or covariance.shape[1] != len(names)
    ):
        return result

    variances = np.diag(covariance)

    for index, name in enumerate(names):
        prefix, _, key = name.partition("_")

        if not (
            prefix.startswith("c")
            and prefix[1:].isdigit()
        ):
            continue

        if key not in ("center", "fwhm", "amplitude", "mixing"):
            continue

        component_index = int(prefix[1:])

        if component_index >= len(result):
            continue

        variance = variances[index]

        if np.isfinite(variance) and variance >= 0.0:
            result[component_index][key] = float(
                np.sqrt(variance)
            )

    if unpacked is None:
        return result

    position_of = {name: position for position, name in enumerate(names)}

    for index, component in enumerate(components):
        if index >= len(unpacked):
            break

        keys = ["amplitude", "fwhm"]

        if component.model == "Pseudo-Voigt":
            keys.append("mixing")

        sub = np.zeros((len(keys), len(keys)))

        for a, key_a in enumerate(keys):
            column_a = position_of.get(f"c{index}_{key_a}")

            for b, key_b in enumerate(keys):
                column_b = position_of.get(f"c{index}_{key_b}")

                if column_a is not None and column_b is not None:
                    sub[a, b] = covariance[column_a, column_b]

        if not np.all(np.isfinite(sub)):
            continue

        _, width, amplitude, mixing = unpacked[index]

        result[index]["area"] = peak_area_error(
            component.model,
            float(amplitude),
            abs(float(width)),
            float(mixing),
            sub,
        )

    return result

def _fits_slot(component, values):
    """Return True if fitted (center, fwhm, amplitude) respect this slot's bounds."""
    center, fwhm, amplitude = values[:3]

    for value, lower, upper in (
        (center, component.lower_center, component.upper_center),
        (fwhm, component.lower_fwhm, component.upper_fwhm),
        (amplitude, component.lower_amplitude, component.upper_amplitude),
    ):
        if lower is not None and value < float(lower) - 1e-9:
            return False

        if upper is not None and value > float(upper) + 1e-9:
            return False

    return True


def _align_component_results(
    components,
    reference,
    unpacked,
    labeling="track",
):
    """Give fitted components a consistent label order.

    Same-model components with no fixed parameters are interchangeable in
    the total curve, so the optimizer may return them in swapped order.
    'track' assigns each label to the fitted component closest to the
    reference (centre distance in FWHM units plus a width term, solved
    optimally). 'left_to_right' orders them by position. Components with
    different models or fixed parameters are never moved.

    Returns (unpacked_in_label_order, order) where order[i] is the index
    of the fitted result now stored in slot i.
    """
    count = len(components)
    order = list(range(count))

    if labeling == "off" or count < 2:
        return list(unpacked), order

    groups = {}

    for index, component in enumerate(components):
        if (
            component.fixed_center
            or component.fixed_fwhm
            or component.fixed_amplitude
            or component.fixed_mixing
        ):
            continue

        groups.setdefault(component.model, []).append(index)

    for slots in groups.values():
        if len(slots) < 2:
            continue

        if labeling == "left_to_right":
            ranked = sorted(slots, key=lambda i: unpacked[i][0])
            assignment = dict(zip(slots, ranked))
        else:
            cost = np.zeros((len(slots), len(slots)))

            for a, slot in enumerate(slots):
                reference_center, reference_width = reference[slot]
                reference_width = max(
                    abs(float(reference_width)),
                    1e-12,
                )

                for b, source in enumerate(slots):
                    center, width = unpacked[source][:2]

                    cost[a, b] = (
                        abs(center - reference_center) / reference_width
                        + 0.5
                        * abs(
                            np.log(
                                max(width, 1e-12) / reference_width
                            )
                        )
                    )

            rows, columns = linear_sum_assignment(cost)
            assignment = {
                slots[a]: slots[b] for a, b in zip(rows, columns)
            }

        if all(
            _fits_slot(components[slot], unpacked[source])
            for slot, source in assignment.items()
        ):
            for slot, source in assignment.items():
                order[slot] = source

    return [unpacked[index] for index in order], order

# Per-component arrays that must move together when labels are corrected.
_PER_COMPONENT_FIELDS = (
    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",
    "peak_position_error",
    "peak_amplitude_error",
    "fwhm_error",
    "peak_area_error",
    "mixing",
    "mixing_error",
    "peak_polarity",
    "detection_p_value",
    "detection_score",
    "fit_status",
    "error_message",
)


def repair_component_labels(result_maps, labeling="track"):
    """Relabel an already-fitted map in place, without refitting.

    Only pixels where every component has a finite fit are examined.
    Returns the number of pixels whose labels were changed.
    """
    if not result_maps or len(result_maps) < 2:
        return 0

    primary = result_maps[0]
    components = list(getattr(primary, "components", None) or [])

    if len(components) != len(result_maps):
        return 0

    reference = [
        (float(item.center), float(item.fwhm))
        for item in components
    ]

    size_y, size_x = np.asarray(primary.peak_position).shape
    identity = list(range(len(result_maps)))
    changed = 0

    for row in range(size_y):
        for column in range(size_x):
            unpacked = []

            for result_map in result_maps:
                center = float(result_map.peak_position[row, column])
                width = float(result_map.fwhm[row, column])
                amplitude = float(
                    result_map.peak_amplitude[row, column]
                )

                if not (
                    np.isfinite(center)
                    and np.isfinite(width)
                    and np.isfinite(amplitude)
                ):
                    unpacked = None
                    break

                unpacked.append((center, width, amplitude))

            if unpacked is None:
                continue

            _, order = _align_component_results(
                components,
                reference,
                unpacked,
                labeling,
            )

            if order == identity:
                continue

            for name in _PER_COMPONENT_FIELDS:
                arrays = [
                    getattr(result_map, name, None)
                    for result_map in result_maps
                ]

                if any(array is None for array in arrays):
                    continue

                values = [array[row, column] for array in arrays]

                for slot, source in enumerate(order):
                    arrays[slot][row, column] = values[source]

            changed += 1

    return changed

def fit_representative_spectrum(
    x_values,
    y_values,
    components: list[DeconvolutionComponent],
    roi_start: float | None = None,
    roi_end: float | None = None,
    baseline_mode: str = "Constant",
    maximum_fev: int = 100000,
    tolerance: float = 1e-8,
    reference_components=None,
    labeling: str = "track",
) -> RepresentativeFitResult:
    """Fit the representative spectrum with all defined components.

    The caller's component objects are never modified. The fitted values
    are returned in ``result.components``.
    """
    if not components:
        raise ValueError("Define at least one component.")


    baseline_mode = normalize_baseline_name(baseline_mode)


    reference_source = (
        reference_components
        if reference_components is not None
        and len(reference_components) == len(components)
        else components
    )
    reference = [
        (float(item.center), float(item.fwhm))
        for item in reference_source
    ]

    components = [replace(component) for component in components]

    x, y = _prepare_spectrum(x_values, y_values)


    if roi_start is not None and roi_end is not None:
        lower = min(float(roi_start), float(roi_end))
        upper = max(float(roi_start), float(roi_end))
        mask = (x >= lower) & (x <= upper)
        x = x[mask]
        y = y[mask]


    if x.size < 5:
        raise ValueError("The fitting range contains too few points.")


    x_reference = float(np.mean(x))


    for component in components:
        if component.lower_center is None:
            component.lower_center = float(np.min(x))
        if component.upper_center is None:
            component.upper_center = float(np.max(x))


    names, initial, bounds = _build_parameter_layout(
        components, baseline_mode
    )


    if "baseline_offset" in names:
        initial[names.index("baseline_offset")] = float(
            np.percentile(y, 10)
        )

    initial = np.clip(initial, bounds[0], bounds[1])


    def model(values, *params):
        return _model_function(
            values,
            *params,
            names=names,
            components=components,
            x_reference=x_reference,
            baseline_mode=baseline_mode,
        )


    try:
        parameters, covariance = curve_fit(
            model,
            x,
            y,
            p0=initial,
            bounds=bounds,
            method="trf",
            maxfev=int(maximum_fev),
            x_scale="jac",
            ftol=float(tolerance),
            xtol=float(tolerance),
        )
    except Exception as exc:
        raise ValueError(f"Representative fit failed: {exc}") from exc


    unpacked, offset, slope, curvature = _unpack_parameters(
        parameters, names, components
    )

    raw_unpacked = list(unpacked)

    unpacked, component_order = _align_component_results(
        components,
        reference,
        unpacked,
        labeling,
    )

    baseline = _baseline_values(
        x,
        offset,
        slope,
        curvature,
        x_reference,
        baseline_mode,
    )


    total_fit = baseline.copy()
    component_curves = {}


    for component, (center, fwhm, amplitude, mixing) in zip(
        components, unpacked
    ):
        curve = _component_curve(
            x, component, center, fwhm, amplitude, mixing
        )
        component_curves[component.name] = curve
        total_fit = total_fit + curve


        component.center = center
        component.fwhm = fwhm
        component.amplitude = amplitude
        component.mixing = mixing


    residual = y - total_fit
    sum_squares = float(np.sum(residual ** 2))
    total_variance = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = (
        1.0 - sum_squares / total_variance
        if total_variance > 0.0
        else 0.0
    )

    component_errors = _component_errors(
        names,
        covariance,
        components,
        raw_unpacked,
    )
    component_errors = [
        component_errors[source] for source in component_order
    ]

    return RepresentativeFitResult(
        x=x,
        y=y,
        total_fit=total_fit,
        baseline=baseline,
        residual=residual,
        component_curves=component_curves,
        components=components,
        r_squared=r_squared,
        success=True,
        component_errors=component_errors,
    )



def _seed_components_from_previous(
    components,
    previous_seed,
):
    """Return components seeded from the last valid pixel."""
    if not previous_seed:
        return components


    seeded = []


    for index, component in enumerate(components):
        if index >= len(previous_seed):
            seeded.append(component)
            continue


        center, fwhm = previous_seed[index]


        seeded.append(
            replace(
                component,
                center=float(center),
                fwhm=float(fwhm),
            )
        )


    return seeded



def _scale_amplitudes_to_pixel(
    components,
    x_values,
    y_values,
    roi_start,
    roi_end,
):
    """Scale starting amplitudes to this pixel's local signal range.

    The strongest free component is matched to the pixel's dynamic range;
    the others keep their relative strength.
    """
    try:
        x, y = _prepare_spectrum(x_values, y_values)
    except ValueError:
        return components


    if roi_start is not None and roi_end is not None:
        low = min(float(roi_start), float(roi_end))
        high = max(float(roi_start), float(roi_end))
        mask = (x >= low) & (x <= high)
        y = y[mask]


    if y.size < 5:
        return components


    local_range = float(np.max(y) - np.percentile(y, 10))


    reference = max(
        (
            abs(float(component.amplitude))
            for component in components
            if not component.fixed_amplitude
        ),
        default=0.0,
    )


    if (
        not np.isfinite(local_range)
        or local_range <= 0.0
        or reference <= 0.0
    ):
        return components


    scale = local_range / reference
    scaled = []


    for component in components:
        if component.fixed_amplitude:
            scaled.append(component)
            continue


        upper = component.upper_amplitude


        scaled.append(
            replace(
                component,
                amplitude=float(component.amplitude) * scale,
                upper_amplitude=(
                    None
                    if upper is None
                    else float(upper) * max(scale, 1.0)
                ),
            )
        )


    return scaled



def _write_pixel_result(
    result_maps,
    fit,
    components,
    row,
    column,
    x_values,
    source,
    component_indices=None,
    dropped_components=None,
):
    """Store one fitted pixel in every component map.

    component_indices maps each fitted component to its result-map index
    (needed when some components were dropped). dropped_components maps a
    result-map index to the BIC improvement it was giving; those maps are
    blanked for this pixel.
    """
    x_fit = np.asarray(fit.x, dtype=float)

    if x_fit.size >= 3:
        coefficients = np.polyfit(x_fit, fit.baseline, 2)
        baseline_curvature_value = float(coefficients[0])
        baseline_slope_value = float(coefficients[1])
    elif x_fit.size >= 2:
        baseline_slope_value = float(
            np.polyfit(x_fit, fit.baseline, 1)[0]
        )
        baseline_curvature_value = 0.0
    else:
        baseline_slope_value = 0.0
        baseline_curvature_value = 0.0

    x_values = np.asarray(x_values, dtype=float)
    total_curve = np.full(x_values.shape, np.nan, dtype=float)

    if x_fit.size >= 2:
        inside = np.flatnonzero(
            (x_values >= float(np.min(x_fit)))
            & (x_values <= float(np.max(x_fit)))
        )

        if inside.size == fit.total_fit.size:
            order = np.argsort(x_values[inside])
            total_curve[inside[order]] = fit.total_fit

    for result_map in result_maps:
        target = getattr(result_map, "total_fitted_curves", None)

        if target is not None:
            target[row, column, :] = total_curve

    fitted_components = (
        fit.components
        if getattr(fit, "components", None)
        else components
    )

    rmse = float(np.sqrt(np.mean(fit.residual ** 2)))

    for position, fitted_component in enumerate(fitted_components):
        map_index = (
            position
            if component_indices is None
            else component_indices[position]
        )

        if map_index >= len(result_maps):
            break

        result_map = result_maps[map_index]

        center = float(fitted_component.center)
        fwhm = float(fitted_component.fwhm)
        amplitude = float(fitted_component.amplitude)
        mixing = float(fitted_component.mixing)
        is_pseudo_voigt = fitted_component.model == "Pseudo-Voigt"

        baseline_at_center = float(
            np.interp(center, x_fit, fit.baseline)
        )

        result_map.peak_position[row, column] = center
        result_map.peak_amplitude[row, column] = amplitude
        result_map.peak_intensity[row, column] = (
            amplitude + baseline_at_center
        )
        result_map.fwhm[row, column] = fwhm
        result_map.peak_area[row, column] = _component_area(
            fitted_component, center, fwhm, amplitude, mixing
        )
        result_map.fit_residual[row, column] = rmse
        result_map.r_squared[row, column] = fit.r_squared
        result_map.fit_status[row, column] = "valid"
        result_map.error_message[row, column] = ""
        result_map.baseline[row, column] = baseline_at_center
        result_map.baseline_slope[row, column] = baseline_slope_value
        result_map.baseline_curvature[row, column] = (
            baseline_curvature_value
        )
        result_map.detected_peak_position[row, column] = center
        result_map.initial_fwhm[row, column] = fwhm
        result_map.fit_minimum[row, column] = float(np.min(x_fit))
        result_map.fit_maximum[row, column] = float(np.max(x_fit))
        result_map.fit_source[row, column] = source

        polarity_array = getattr(result_map, "peak_polarity", None)

        if polarity_array is not None:
            polarity_array[row, column] = (
                -1.0 if amplitude < 0.0 else 1.0
            )

        mixing_array = getattr(result_map, "mixing", None)

        if mixing_array is not None:
            mixing_array[row, column] = (
                mixing if is_pseudo_voigt else np.nan
            )

        component_errors = getattr(fit, "component_errors", None)

        for array_name, error_key in (
            ("peak_position_error", "center"),
            ("fwhm_error", "fwhm"),
            ("peak_amplitude_error", "amplitude"),
            ("peak_area_error", "area"),
            ("mixing_error", "mixing"),
        ):
            target_array = getattr(result_map, array_name, None)

            if target_array is None:
                continue

            error_value = None

            if (
                component_errors is not None
                and position < len(component_errors)
                and (is_pseudo_voigt or error_key != "mixing")
            ):
                error_value = component_errors[position].get(
                    error_key
                )

            target_array[row, column] = (
                np.nan
                if error_value is None
                else float(error_value)
            )

    for map_index, delta in (dropped_components or {}).items():
        if map_index >= len(result_maps):
            continue

        result_map = result_maps[map_index]

        for name in (
            "peak_position",
            "peak_amplitude",
            "peak_intensity",
            "fwhm",
            "peak_area",
            "fit_residual",
            "r_squared",
            "baseline",
            "baseline_slope",
            "detected_peak_position",
            "initial_fwhm",
            "fit_minimum",
            "fit_maximum",
            "peak_position_error",
            "peak_amplitude_error",
            "fwhm_error",
            "peak_area_error",
            "mixing",
            "mixing_error",
            "peak_polarity",
        ):
            blank_array = getattr(result_map, name, None)

            if blank_array is not None:
                blank_array[row, column] = np.nan

        result_map.baseline_curvature[row, column] = 0.0
        result_map.fit_status[row, column] = "no_peak"
        result_map.error_message[row, column] = (
            "This component is not statistically significant in "
            f"this pixel (BIC improvement {delta:.1f})."
        )
        result_map.fit_source[row, column] = source

def _free_parameter_count(components, baseline_mode) -> int:
    """Return the number of free fit parameters for a component set."""
    names, _, _ = _build_parameter_layout(
        components, baseline_mode
    )
    return len(names)


def _bayesian_information(residual, n_points, parameter_count) -> float:
    """Return the Bayesian information criterion for a fit."""
    rss = max(float(np.sum(np.asarray(residual) ** 2)), 1e-300)
    return (
        n_points * np.log(rss / n_points)
        + parameter_count * np.log(n_points)
    )


def prune_insignificant_components(
    fit,
    fit_function,
    baseline_mode,
    minimum_delta_bic=10.0,
):
    """Drop components that are not statistically justified.

    fit_function(components) must return a fit result with .x, .residual
    and .components. Returns (final_fit, kept_indices, dropped) where
    kept_indices refer to the ORIGINAL component list and dropped maps an
    original index to the BIC improvement that component was giving.
    """
    kept = list(range(len(fit.components)))
    current = fit
    dropped = {}

    while len(kept) > 1:
        n_points = int(current.x.size)

        bic_full = _bayesian_information(
            current.residual,
            n_points,
            _free_parameter_count(
                current.components,
                baseline_mode,
            ),
        )

        weakest = None

        for position, original_index in enumerate(kept):
            if current.components[position].fixed_amplitude:
                continue

            reduced_components = [
                replace(component)
                for index, component in enumerate(
                    current.components
                )
                if index != position
            ]

            try:
                reduced = fit_function(reduced_components)
            except Exception:
                continue

            delta = _bayesian_information(
                reduced.residual,
                n_points,
                _free_parameter_count(
                    reduced.components,
                    baseline_mode,
                ),
            ) - bic_full

            if weakest is None or delta < weakest[0]:
                weakest = (
                    delta,
                    position,
                    original_index,
                    reduced,
                )

        if weakest is None or weakest[0] >= minimum_delta_bic:
            break

        delta, position, original_index, reduced = weakest

        dropped[original_index] = float(delta)
        kept.pop(position)
        current = reduced

    return current, kept, dropped

def apply_representative_bounds(
    components,
    center_window_fwhm=1.0,
    fwhm_range_factor=4.0,
):
    """Return copies whose bounds are tightened around the representative fit.

    Centre may move by +/- center_window_fwhm x FWHM, FWHM may range from
    1/fwhm_range_factor to fwhm_range_factor times its fitted value, and
    amplitude keeps the sign it had in the representative fit. Bounds you
    set yourself are never exceeded: the final bound is the tighter of your
    value and the representative window. Fixed parameters get none.
    """

    def tighten(lower, upper, window_lower, window_upper):
        new_lower = (
            window_lower
            if lower is None
            else max(float(lower), window_lower)
        )
        new_upper = (
            window_upper
            if upper is None
            else min(float(upper), window_upper)
        )

        if new_lower > new_upper:
            return lower, upper

        return new_lower, new_upper

    bounded = []

    for component in components:
        updates = {}

        center = float(component.center)
        fwhm = max(float(component.fwhm), 1e-12)
        amplitude = float(component.amplitude)

        if not component.fixed_center:
            lower, upper = tighten(
                component.lower_center,
                component.upper_center,
                center - center_window_fwhm * fwhm,
                center + center_window_fwhm * fwhm,
            )
            updates["lower_center"] = lower
            updates["upper_center"] = upper

        if not component.fixed_fwhm:
            lower, upper = tighten(
                component.lower_fwhm,
                component.upper_fwhm,
                fwhm / fwhm_range_factor,
                fwhm * fwhm_range_factor,
            )
            updates["lower_fwhm"] = lower
            updates["upper_fwhm"] = upper

        if not component.fixed_amplitude:
            if amplitude > 0.0:
                lower, upper = tighten(
                    component.lower_amplitude,
                    component.upper_amplitude,
                    0.0,
                    np.inf,
                )
                updates["lower_amplitude"] = lower
                updates["upper_amplitude"] = (
                    component.upper_amplitude
                    if upper == np.inf
                    else upper
                )
            elif amplitude < 0.0:
                lower, upper = tighten(
                    component.lower_amplitude,
                    component.upper_amplitude,
                    -np.inf,
                    0.0,
                )
                updates["lower_amplitude"] = (
                    component.lower_amplitude
                    if lower == -np.inf
                    else lower
                )
                updates["upper_amplitude"] = upper

        bounded.append(replace(component, **updates))

    return bounded


def _detection_direction(components, settings) -> str:
    """Return the peak direction used for the map detection test.

    An explicit peak_direction setting wins. Otherwise the direction is
    inferred from the signs of the component amplitudes, so a model made of
    dips is screened for dips and a mixed model for both.
    """
    requested = settings.get("peak_direction")

    if requested is not None:
        return normalize_peak_direction(requested)

    signs = {
        1 if float(component.amplitude) > 0.0 else -1
        for component in components
        if float(component.amplitude) != 0.0
    }

    if signs == {-1}:
        return "Negative only"

    if signs == {1} or not signs:
        return "Positive only"

    return "Positive and negative"



def fit_full_grid(
    application_dataset,
    components: list[DeconvolutionComponent],
    roi_start: float | None = None,
    roi_end: float | None = None,
    baseline_mode: str = "Constant",
    progress_callback=None,
    fit_settings: dict | None = None,
    cancel_check=None,
    row_limit: int | None = None,
) -> tuple[list[DeconvolutionResultMap], list[str]]:
    """Fit every pixel and return one result map per component."""
    if not components:
        raise ValueError("Define at least one component.")


    baseline_mode = normalize_baseline_name(baseline_mode)

    metadata = application_dataset.spectral_dataset.metadata


    settings = dict(fit_settings or {})


    maximum_fev = int(
        settings.get("maximum_fev", 4000)
    )


    minimum_snr = float(
        settings.get("minimum_peak_snr", 3.0)
    )


    tolerance = float(
        settings.get("tolerance", 1e-6)
    )

    labeling = str(
        settings.get("component_labeling", "track")
    )


    store_total_curves = bool(
        settings.get("store_total_curves", True)
    )

    prune_components = bool(
        settings.get("prune_insignificant_components", True)
    )

    minimum_delta_bic = float(
        settings.get("component_minimum_delta_bic", 10.0)
    )

    bounded_components = (
        apply_representative_bounds(
            components,
            center_window_fwhm=float(
                settings.get("center_window_fwhm", 1.0)
            ),
            fwhm_range_factor=float(
                settings.get("fwhm_range_factor", 4.0)
            ),
        )
        if bool(
            settings.get("constrain_to_representative_fit", True)
        )
        else list(components)
    )

    row_end = metadata.size_y


    if row_limit is not None:
        row_end = min(
            metadata.size_y,
            max(0, int(row_limit)),
        )


    spectra = np.asarray(
        application_dataset.spectral_dataset.spectra,
        dtype=float,
    )


    raw_axis = np.asarray(
        application_dataset.spectral_dataset.spectral_axis,
        dtype=float,
    ).reshape(-1)


    calibrated_axes = None
    calibration_status = None


    if (
        application_dataset.is_calibrated
        and application_dataset.calibrated_dataset is not None
    ):
        calibrated_axes = np.asarray(
            application_dataset.calibrated_dataset.calibrated_axes,
            dtype=float,
        )

        calibration_status = getattr(
            getattr(
                application_dataset.calibrated_dataset,
                "calibration_map",
                None,
            ),
            "status",
            None,
        )


    shape = (metadata.size_y, metadata.size_x)


    shared_total_curves = (
        np.full(
            (*shape, raw_axis.size),
            np.nan,
            dtype=np.float32,
        )
        if store_total_curves
        else None
    )


    result_maps = [
        DeconvolutionResultMap(
            shape,
            raw_axis.size,
            shared_total_curves,
        )
        for _ in components
    ]
    labels = [component.name for component in components]


    for result_map in result_maps:
        result_map.components = components
        result_map.component_labels = labels
        result_map.component_labeling = labeling
        result_map.roi_minimum = roi_start
        result_map.roi_maximum = roi_end
        result_map.baseline_mode = baseline_mode


        result_map.is_quick_validation = (
            row_limit is not None
            and row_end < metadata.size_y
        )
        result_map.validation_row_limit = row_end
        result_map.validation_total_rows = metadata.size_y


    total_pixels = row_end * metadata.size_x
    completed = 0
    previous_seed = None
    previous_row_start_seed = None
    skipped_count = 0
    screened_count = 0


    def finish():
        for result_map in result_maps:
            result_map.screened_pixel_count = screened_count
            result_map.skipped_pixel_count = skipped_count

        return result_maps, labels

    detection = None

    if bool(settings.get("detect_before_fit", True)):
        detection = evaluate_map_evidence(
            spectra,
            spectral_axis=raw_axis,
            calibrated_axes=calibrated_axes,
            roi_minimum=roi_start,
            roi_maximum=roi_end,
            baseline_type=baseline_mode,
            valid_mask=(
                None
                if calibration_status is None
                else np.asarray(calibration_status) == "valid"
            ),
            peak_direction=_detection_direction(components, settings),
        )

    detection_floor = float(
        settings.get("detection_fdr_floor", 0.10)
    )

    for row in range(row_end):
        previous_seed = previous_row_start_seed
        current_row_start_seed = None


        for column in range(metadata.size_x):
            if cancel_check is not None and cancel_check():
                return finish()


            if (
                calibration_status is not None
                and calibration_status[row, column] != "valid"
            ):
                skipped_count += 1

                for result_map in result_maps:
                    result_map.fit_status[row, column] = "skipped"
                    result_map.error_message[row, column] = (
                        "Calibration was not accepted for this pixel."
                    )

                completed += 1

                if progress_callback is not None:
                    progress_callback(completed, total_pixels)

                continue


            y_values = spectra[row, column, :]


            if calibrated_axes is not None:
                x_values = calibrated_axes[row, column, :]
            else:
                x_values = raw_axis


            if detection is not None:
                p_here = detection["p_value"][row, column]
                q_here = detection["q_value"][row, column]

                for result_map in result_maps:
                    result_map.detection_p_value[row, column] = p_here
                    result_map.detection_score[row, column] = (
                        detection["t_score"][row, column]
                    )

                is_candidate = bool(
                    np.isfinite(q_here)
                    and q_here <= detection_floor
                )

                screen_reason = (
                    ""
                    if is_candidate
                    else (
                        detection["reason"][row, column]
                        or (
                            "No statistically significant peak in the ROI"
                            + (
                                f" (p = {p_here:.2g})."
                                if p_here < 0.999
                                else " (no peak-shaped feature found)."
                            )
                        )
                    )
                )
            else:
                is_candidate, screen_reason = (
                    screen_pixel_for_deconvolution(
                        x_values,
                        y_values,
                        components,
                        roi_start=roi_start,
                        roi_end=roi_end,
                        minimum_snr=minimum_snr,
                    )
                )

            if not is_candidate:
                skipped_count += 1

                for result_map in result_maps:
                    result_map.fit_status[row, column] = "no_peak"
                    result_map.error_message[row, column] = (
                        screen_reason
                    )


                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total_pixels)
                continue


            screened_count += 1


            kept_indices = list(range(len(components)))
            dropped_components = {}

            try:
                pixel_components = [
                    replace(component)
                    for component in bounded_components
                ]

                pixel_components = _seed_components_from_previous(
                    pixel_components,
                    previous_seed,
                )

                pixel_components = _scale_amplitudes_to_pixel(
                    pixel_components,
                    x_values,
                    y_values,
                    roi_start,
                    roi_end,
                )

                fit = fit_representative_spectrum(
                    x_values,
                    y_values,
                    pixel_components,
                    roi_start=roi_start,
                    roi_end=roi_end,
                    baseline_mode=baseline_mode,
                    maximum_fev=maximum_fev,
                    tolerance=tolerance,
                    reference_components=components,
                    labeling=labeling,
                )

                if prune_components and len(pixel_components) > 1:
                    fit, kept_indices, dropped_components = (
                        prune_insignificant_components(
                            fit,
                            lambda reduced_components: (
                                fit_representative_spectrum(
                                    x_values,
                                    y_values,
                                    reduced_components,
                                    roi_start=roi_start,
                                    roi_end=roi_end,
                                    baseline_mode=baseline_mode,
                                    maximum_fev=maximum_fev,
                                    tolerance=tolerance,
                                    labeling=labeling,
                                )
                            ),
                            baseline_mode,
                            minimum_delta_bic,
                        )
                    )
            except Exception as exc:
                previous_seed = None

                for result_map in result_maps:
                    result_map.fit_status[row, column] = "failed"
                    result_map.error_message[row, column] = str(exc)

                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total_pixels)
                continue

            _write_pixel_result(
                result_maps,
                fit,
                pixel_components,
                row,
                column,
                x_values,
                "deconvolution",
                component_indices=kept_indices,
                dropped_components=dropped_components,
            )

            fitted_by_index = {
                index: (
                    float(component.center),
                    float(component.fwhm),
                )
                for index, component in zip(
                    kept_indices,
                    fit.components,
                )
            }

            previous_seed = [
                fitted_by_index.get(
                    index,
                    (
                        float(components[index].center),
                        float(components[index].fwhm),
                    ),
                )
                for index in range(len(components))
            ]


            if current_row_start_seed is None:
                current_row_start_seed = previous_seed


            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total_pixels)


        if current_row_start_seed is not None:
            previous_row_start_seed = current_row_start_seed


    return finish()



def fit_single_pixel_deconvolution(
    application_dataset,
    components,
    row,
    column,
    roi_start=None,
    roi_end=None,
    baseline_mode="Constant",
    fit_settings=None,
    prune_components=False,
):
    """Fit one pixel using the stored deconvolution component model.

    With prune_components=True the fit uses the same representative-fit
    bounds and significance pruning as the full-grid run, and the result
    carries kept_indices and dropped_components.
    """
    baseline_mode = normalize_baseline_name(baseline_mode)

    metadata = application_dataset.spectral_dataset.metadata

    if not (
        0 <= row < metadata.size_y
        and 0 <= column < metadata.size_x
    ):
        raise ValueError("Pixel index is outside the dataset.")

    spectra = np.asarray(
        application_dataset.spectral_dataset.spectra,
        dtype=float,
    )

    raw_axis = np.asarray(
        application_dataset.spectral_dataset.spectral_axis,
        dtype=float,
    ).reshape(-1)

    if (
        application_dataset.is_calibrated
        and application_dataset.calibrated_dataset is not None
    ):
        x_values = np.asarray(
            application_dataset.calibrated_dataset
            .calibrated_axes[row, column, :],
            dtype=float,
        )
    else:
        x_values = raw_axis

    y_values = spectra[row, column, :]

    settings = dict(fit_settings or {})

    maximum_fev = int(settings.get("maximum_fev", 30000))
    tolerance = float(settings.get("tolerance", 1e-8))
    labeling = str(settings.get("component_labeling", "track"))

    def fit_function(trial_components):
        return fit_representative_spectrum(
            x_values,
            y_values,
            trial_components,
            roi_start=roi_start,
            roi_end=roi_end,
            baseline_mode=baseline_mode,
            maximum_fev=maximum_fev,
            tolerance=tolerance,
            reference_components=components,
            labeling=labeling,
        )

    if prune_components and bool(
        settings.get("constrain_to_representative_fit", True)
    ):
        working_components = apply_representative_bounds(
            components,
            center_window_fwhm=float(
                settings.get("center_window_fwhm", 1.0)
            ),
            fwhm_range_factor=float(
                settings.get("fwhm_range_factor", 4.0)
            ),
        )
    else:
        working_components = components

    fit = fit_function(working_components)

    if prune_components and len(working_components) > 1:
        fit, kept_indices, dropped = (
            prune_insignificant_components(
                fit,
                fit_function,
                baseline_mode,
                float(
                    settings.get("component_minimum_delta_bic", 10.0)
                ),
            )
        )

        fit.kept_indices = kept_indices
        fit.dropped_components = dropped

    return fit



def store_deconvolution_pixel_result(
    fit,
    components,
    result_maps,
    row,
    column,
    x_values,
    component_indices=None,
    dropped_components=None,
):
    """Store one accepted deconvolution pixel into every component map."""
    if component_indices is None:
        component_indices = getattr(fit, "kept_indices", None)

    if dropped_components is None:
        dropped_components = getattr(
            fit,
            "dropped_components",
            None,
        )

    _write_pixel_result(
        result_maps,
        fit,
        components,
        row,
        column,
        x_values,
        "manual",
        component_indices=component_indices,
        dropped_components=dropped_components,
    )
