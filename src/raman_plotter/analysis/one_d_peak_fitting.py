import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.signal import peak_widths

from ..core.one_d_data_models import (
    OneDPeakFitResult,
    OneDPeakResult,
)


def fit_multiple_peaks(
    x_values,
    y_values,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
    seed_centers: list[float] | None = None,
    seed_center_sets: list[list[float]] | None = None,
) -> OneDPeakFitResult:
    """Fit one shared peak model to a 1D region using automatic guesses."""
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

    if not np.all(
        np.isfinite(x)
    ) or not np.all(
        np.isfinite(y)
    ):
        raise ValueError(
            "Fitting requires finite X and Y values."
        )

    requested_count = int(
        peak_count
    )

    if requested_count < 1 or requested_count > 5:
        raise ValueError(
            "Peak count must be between 1 and 5."
        )

    selected_model = str(
        model_name
    ).strip()

    selected_baseline = str(
        baseline_mode
    ).strip()

    x_order = np.argsort(
        x
    )

    x = x[x_order]

    y = y[x_order]

    if seed_centers is not None:
        guesses = _guesses_from_seed_centers(
            x,
            y,
            seed_centers,
            requested_count,
        )

    else:
        guesses = _initial_peak_guesses(
            x,
            y,
            requested_count,
        )

    model_function = _combined_model_function(
        selected_model,
        selected_baseline,
        requested_count,
    )

    initial_parameters, lower_bounds, upper_bounds = (
        _initial_parameters_and_bounds(
            x,
            y,
            guesses,
            selected_baseline,
        )
    )

    parameter_count = len(
        initial_parameters
    )

    if x.size <= parameter_count:
        raise ValueError(
            "Not enough points for the requested "
            "number of peaks."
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
        )

    except Exception as exc:
        return OneDPeakFitResult(
            model_name=selected_model,
            fit_status="failed",
            error_message=str(exc),
            warnings=[
                "Optimization did not converge."
            ],
        )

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
    )

    residual = y - fitted_curve

    peak_results = _peak_results(
        optimal_parameters,
        covariance,
        selected_model,
        requested_count,
    )

    statistics = _fit_statistics(
        y,
        fitted_curve,
        parameter_count,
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

    warnings.extend(
        quality["warnings"]
    )

    return OneDPeakFitResult(
        model_name=selected_model,
        peak_results=peak_results,
        total_fitted_curve=fitted_curve,
        component_curves=component_curves,
        baseline_curve=baseline_curve,
        residual=residual,
        r_squared=statistics["r_squared"],
        rss=statistics["rss"],
        normalized_rss=statistics[
            "normalized_rss"
        ],
        rmse=statistics["rmse"],
        reduced_chi_squared=statistics[
            "reduced_chi_squared"
        ],
        aic=statistics["aic"],
        bic=statistics["bic"],
        parameter_count=parameter_count,
        degrees_of_freedom=statistics[
            "degrees_of_freedom"
        ],
        valid_peak_count=quality[
            "valid_peak_count"
        ],
        weak_peak_count=quality[
            "weak_peak_count"
        ],
        boundary_peak_count=quality[
            "boundary_peak_count"
        ],
        narrow_peak_count=quality[
            "narrow_peak_count"
        ],
        broad_peak_count=quality[
            "broad_peak_count"
        ],
        unresolved_overlap_count=(
            unresolved_overlap_count
        ),
        model_score=quality[
            "model_score"
        ],
        selection_status=quality[
            "selection_status"
        ],
        fit_status="success",
        warnings=warnings,
        )

def _residual_peak_indices(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
) -> np.ndarray:
    """Find separated peak seeds by iteratively suppressing selected maxima."""
    working_y = np.asarray(
        y,
        dtype=float,
    ).copy()

    selected = []

    x_span = max(
        float(
            x[-1] - x[0]
        ),
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    edge_margin = max(
        3.0 * average_step,
        0.02 * x_span,
    )

    allowed = (
        x >= x[0] + edge_margin
    ) & (
        x <= x[-1] - edge_margin
    )

    for _ in range(
        peak_count
    ):
        candidate_values = np.where(
            allowed,
            working_y,
            -np.inf,
        )

        index = int(
            np.argmax(
                candidate_values
            )
        )

        if not np.isfinite(
            candidate_values[index]
        ):
            break

        selected.append(
            index
        )

        suppression_width = max(
            x_span / (
                peak_count * 3.0
            ),
            4.0 * average_step,
        )

        suppression = np.exp(
            -4.0
            * np.log(2.0)
            * (
                (
                    x - x[index]
                )
                / suppression_width
            )
            ** 2
        )

        height = max(
            working_y[index]
            - np.min(
                working_y[allowed]
            ),
            0.0,
        )

        working_y -= height * suppression

    return np.asarray(
        selected,
        dtype=int,
    )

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

    x = np.asarray(
        x,
        dtype=float,
    )

    if x.size < 2:
        return []

    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    valid_peaks = [
        peak
        for peak in peak_results
        if (
            peak.center is not None
            and peak.fwhm is not None
            and np.isfinite(
                peak.center
            )
            and np.isfinite(
                peak.fwhm
            )
            and peak.fwhm > 0
        )
    ]

    if not valid_peaks:
        return []

    broadest_peak = max(
        valid_peaks,
        key=lambda peak: float(
            peak.fwhm
        ),
    )

    remaining_centers = [
        float(
            peak.center
        )
        for peak in valid_peaks
        if peak is not broadest_peak
    ]

    center = float(
        broadest_peak.center
    )

    width = float(
        broadest_peak.fwhm
    )

    fractions = [
        0.20,
        0.35,
        0.50,
        0.70,
    ]

    candidate_sets = []

    for fraction in fractions:
        offset = fraction * width

        left_center = np.clip(
            center - offset,
            x_min,
            x_max,
        )

        right_center = np.clip(
            center + offset,
            x_min,
            x_max,
        )

        centers = [
            *remaining_centers,
            float(
                left_center
            ),
            float(
                right_center
            ),
        ]

        if len(
            centers
        ) != target_peak_count:
            continue

        centers = sorted(
            centers
        )

        if len(
            np.unique(
                np.asarray(
                    centers,
                    dtype=float,
                )
            )
        ) != target_peak_count:
            continue

        candidate_sets.append(
            centers
        )

    return candidate_sets

def _candidate_center_sets(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
) -> list[np.ndarray]:
    """Return deterministic center combinations for multistart fitting."""
    y_min = float(
        np.min(y)
    )

    y_span = max(
        float(
            np.max(y) - y_min
        ),
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    x_span = max(
        float(
            x[-1] - x[0]
        ),
        np.finfo(float).eps,
    )

    minimum_distance = max(
        4.0 * average_step,
        0.015 * x_span,
    )

    indices, properties = find_peaks(
        y,
        prominence=max(
            0.01 * y_span,
            np.finfo(float).eps,
        ),
        distance=max(
            2,
            int(
                minimum_distance
                / max(
                    average_step,
                    np.finfo(float).eps,
                )
            ),
        ),
    )

    candidates = []

    if indices.size:
        prominences = properties.get(
            "prominences",
            y[indices] - y_min,
        )

        order = np.argsort(
            prominences
        )[::-1]

        ranked_indices = indices[
            order
        ]

        for offset in range(
            min(
                ranked_indices.size,
                4,
            )
        ):
            selected = [
                int(
                    ranked_indices[offset]
                )
            ]

            while len(
                selected
            ) < peak_count:
                available = [
                    index
                    for index in ranked_indices
                    if all(
                        abs(
                            x[index] - x[chosen]
                        )
                        >= minimum_distance
                        for chosen in selected
                    )
                ]

                if not available:
                    break

                next_index = max(
                    available,
                    key=lambda index: y[index],
                )

                selected.append(
                    int(
                        next_index
                    )
                )

            if len(
                selected
            ) == peak_count:
                candidates.append(
                    np.sort(
                        x[
                            np.asarray(
                                selected,
                                dtype=int,
                            )
                        ]
                    )
                )

    if peak_count == 2:
        quantile_sets = [
            np.array(
                [
                    0.35,
                    0.65,
                ]
            ),
            np.array(
                [
                    0.45,
                    0.55,
                ]
            ),
        ]

        for fractions in quantile_sets:
            candidates.append(
                x[0]
                + fractions * x_span
            )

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
            unique_candidates.append(
                candidate
            )

    return unique_candidates

def _guesses_from_centers(
    x: np.ndarray,
    y: np.ndarray,
    centers: np.ndarray,
) -> list[tuple[float, float, float]]:
    """Create bounded peak guesses from candidate centers."""
    y_min = float(
        np.min(y)
    )

    average_step = _average_x_step(
        x
    )

    x_span = max(
        float(
            x[-1] - x[0]
        ),
        np.finfo(float).eps,
    )

    default_width = max(
        3.0 * average_step,
        x_span / max(
            8.0,
            centers.size * 3.0,
        ),
    )

    guesses = []

    for center in np.asarray(
        centers,
        dtype=float,
    ):
        nearest_index = int(
            np.argmin(
                np.abs(
                    x - center
                )
            )
        )

        height = max(
            float(
                y[nearest_index] - y_min
            ),
            np.finfo(float).eps,
        )

        guesses.append(
            (
                float(
                    center
                ),
                height,
                default_width,
            )
        )

    return guesses

def _diverse_parameter_starts(
    starts: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    maximum_starts: int = 12,
) -> list[np.ndarray]:
    """Remove near-duplicate starts and retain a bounded diverse set."""
    x_span = max(
        float(
            np.max(x) - np.min(x)
        ),
        np.finfo(float).eps,
    )

    y_span = max(
        float(
            np.max(y) - np.min(y)
        ),
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    unique_starts = []

    for start in starts:
        candidate = np.asarray(
            start,
            dtype=float,
        ).reshape(-1)

        if not np.all(
            np.isfinite(
                candidate
            )
        ):
            continue

        duplicate = False

        for previous in unique_starts:
            if candidate.size != previous.size:
                continue

            difference = np.abs(
                candidate - previous
            )

            comparable = True

            for parameter_index in range(
                candidate.size
            ):
                parameter_type = parameter_index % 3

                if parameter_type == 0:
                    tolerance = max(
                        2.0 * average_step,
                        0.005 * x_span,
                    )

                elif parameter_type == 1:
                    tolerance = max(
                        0.01 * y_span,
                        np.finfo(float).eps,
                    )

                else:
                    tolerance = max(
                        2.0 * average_step,
                        0.01 * x_span,
                    )

                if difference[
                    parameter_index
                ] > tolerance:
                    comparable = False

                    break

            if comparable:
                duplicate = True

                break

        if duplicate:
            continue

        unique_starts.append(
            candidate
        )

        if len(
            unique_starts
        ) >= maximum_starts:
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
):
    """Run several deterministic starts and keep the lowest-RSS solution."""
    starts = [
        np.asarray(
            initial_parameters,
            dtype=float,
        )
    ]

    automatic_guesses = _initial_peak_guesses(
        x,
        y,
        peak_count,
    )

    if len(
        automatic_guesses
    ) == peak_count:
        alternate_parameters, _, _ = (
            _initial_parameters_and_bounds(
                x,
                y,
                automatic_guesses,
                baseline_mode,
            )
        )

        starts.append(
            alternate_parameters
        )

    for seed_index, centers in enumerate(
        seed_center_sets or []
    ):
        if len(
            centers
        ) != peak_count:
            continue

        localized_guesses = _guesses_from_seed_centers(
            x,
            y,
            centers,
            peak_count,
        )

        localized_parameters, _, _ = (
            _initial_parameters_and_bounds(
                x,
                y,
                localized_guesses,
                baseline_mode,
            )
        )

        starts.append(
            localized_parameters
        )

        if seed_index >= 2:
            continue

        medium_width_guesses = [
            (
                center,
                height,
                max(
                    width,
                    0.20
                    * (
                        np.max(x)
                        - np.min(x)
                    ),
                ),
            )
            for center, height, width
            in localized_guesses
        ]

        medium_width_parameters, _, _ = (
            _initial_parameters_and_bounds(
                x,
                y,
                medium_width_guesses,
                baseline_mode,
            )
        )

        starts.append(
            medium_width_parameters
        )

    center_candidates = _candidate_center_sets(
        x,
        y,
        peak_count,
    )

    for centers in center_candidates:
        guesses = _guesses_from_centers(
            x,
            y,
            centers,
        )

        parameters, _, _ = (
            _initial_parameters_and_bounds(
                x,
                y,
                guesses,
                baseline_mode,
            )
        )

        starts.append(
            parameters
        )

    starts = _diverse_parameter_starts(
        starts,
        x,
        y,
        maximum_starts=12,
    )

    best_parameters = None

    best_covariance = None

    best_rss = np.inf

    successful_attempts = 0

    for start in starts:
        start = np.asarray(
            start,
            dtype=float,
        )

        start = np.maximum(
            start,
            lower_bounds,
        )

        start = np.minimum(
            start,
            upper_bounds,
        )

        try:
            fitted_parameters, covariance = curve_fit(
                model_function,
                x,
                y,
                p0=start,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=100000,
            )

            fitted_values = model_function(
                x,
                *fitted_parameters,
            )

            residual = y - fitted_values

            rss = float(
                np.sum(
                    residual ** 2
                )
            )

            if (
                np.isfinite(rss)
                and rss < best_rss
            ):
                best_rss = rss
                best_parameters = (
                    fitted_parameters
                )
                best_covariance = covariance

            successful_attempts += 1

        except Exception:
            continue

    if (
        best_parameters is None
        or successful_attempts == 0
    ):
        raise RuntimeError(
            "All multistart optimization attempts failed."
        )

    return (
        best_parameters,
        best_covariance,
    )

def _guesses_from_seed_centers(
    x: np.ndarray,
    y: np.ndarray,
    seed_centers,
    peak_count: int,
) -> list[tuple[float, float, float]]:
    """Create localized initial guesses from supplied center seeds."""
    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    centers = np.asarray(
        seed_centers,
        dtype=float,
    ).reshape(-1)

    centers = centers[
        np.isfinite(
            centers
        )
    ]

    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    x_span = max(
        x_max - x_min,
        np.finfo(float).eps,
    )

    centers = np.clip(
        centers,
        x_min,
        x_max,
    )

    centers = np.unique(
        centers
    )

    if centers.size < peak_count:
        fallback = _initial_peak_guesses(
            x,
            y,
            peak_count,
        )

        fallback_centers = np.asarray(
            [
                guess[0]
                for guess in fallback
            ],
            dtype=float,
        )

        centers = np.unique(
            np.concatenate(
                [
                    centers,
                    fallback_centers,
                ]
            )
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
                int(
                    np.argmin(
                        np.abs(
                            x - center
                        )
                    )
                )
                for center in centers
            ],
            dtype=int,
        )

        order = np.argsort(
            y[
                nearest_indices
            ]
        )[::-1]

        centers = centers[
            order[
                :peak_count
            ]
        ]

    centers = np.sort(
        centers
    )

    y_min = float(
        np.min(y)
    )

    average_step = _average_x_step(
        x
    )

    localized_width = max(
        3.0 * average_step,
        0.08 * x_span,
    )

    guesses = []

    for center in centers:
        nearest_index = int(
            np.argmin(
                np.abs(
                    x - center
                )
            )
        )

        height = max(
            float(
                y[nearest_index] - y_min
            ),
            np.finfo(float).eps,
        )

        guesses.append(
            (
                float(
                    center
                ),
                height,
                localized_width,
            )
        )

    return guesses

def _initial_peak_guesses(
    x: np.ndarray,
    y: np.ndarray,
    peak_count: int,
) -> list[tuple[float, float, float]]:
    """Generate stable initial guesses from significant interior maxima."""
    y_min = float(
        np.min(y)
    )

    y_span = max(
        float(
            np.max(y) - y_min
        ),
        np.finfo(float).eps,
    )

    x_span = max(
        float(
            x[-1] - x[0]
        ),
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    minimum_width_samples = max(
        2,
        int(
            np.ceil(
                1.5
            )
        ),
    )

    minimum_distance_samples = max(
        2,
        int(
            x.size
            / max(
                peak_count * 4,
                8,
            )
        ),
    )

    candidate_indices, properties = find_peaks(
        y,
        prominence=max(
            y_span * 0.03,
            np.finfo(float).eps,
        ),
        width=minimum_width_samples,
        distance=minimum_distance_samples,
    )

    if candidate_indices.size:
        widths_in_samples = properties.get(
            "widths",
            np.full(
                candidate_indices.size,
                3.0,
                dtype=float,
            ),
        )

        prominences = properties.get(
            "prominences",
            y[candidate_indices] - y_min,
        )

        interior_margin = max(
            3.0 * average_step,
            0.02 * x_span,
        )

        interior_mask = (
            x[candidate_indices]
            >= x[0] + interior_margin
        ) & (
            x[candidate_indices]
            <= x[-1] - interior_margin
        )

        candidate_indices = candidate_indices[
            interior_mask
        ]

        widths_in_samples = widths_in_samples[
            interior_mask
        ]

        prominences = prominences[
            interior_mask
        ]

    else:
        widths_in_samples = np.array(
            [],
            dtype=float,
        )

        prominences = np.array(
            [],
            dtype=float,
        )

    if candidate_indices.size:
        ranking = np.argsort(
            prominences
        )[::-1]

        candidate_indices = candidate_indices[
            ranking
        ]

        widths_in_samples = widths_in_samples[
            ranking
        ]

        selected = candidate_indices[
            :peak_count
        ]

        selected_widths = widths_in_samples[
            :peak_count
        ] * average_step

    else:
        selected = np.array(
            [],
            dtype=int,
        )

        selected_widths = np.array(
            [],
            dtype=float,
        )

    default_width = max(
        3.0 * average_step,
        x_span / max(
            8.0,
            peak_count * 4.0,
        ),
    )

    if selected.size < peak_count:
        residual_indices = _residual_peak_indices(
            x,
            y,
            peak_count,
        )

        if residual_indices.size:
            selected = residual_indices

            selected_widths = np.full(
                selected.size,
                default_width,
                dtype=float,
            )

    if selected.size < peak_count:
        fallback_indices = np.linspace(
            max(
                1,
                int(
                    0.05 * x.size
                ),
            ),
            min(
                x.size - 2,
                int(
                    0.95 * x.size
                ),
            ),
            peak_count,
            dtype=int,
        )

        selected = fallback_indices

        selected_widths = np.full(
            peak_count,
            default_width,
            dtype=float,
        )

    order = np.argsort(
        x[selected]
    )

    selected = selected[order]

    selected_widths = selected_widths[order]

    guesses = []

    for index, width in zip(
        selected,
        selected_widths,
    ):
        guesses.append(
            (
                float(
                    x[index]
                ),
                max(
                    float(
                        y[index] - y_min
                    ),
                    np.finfo(float).eps,
                ),
                max(
                    float(
                        width
                    ),
                    average_step * 1.5,
                ),
            )
        )

    return guesses

def _initial_parameters_and_bounds(
    x: np.ndarray,
    y: np.ndarray,
    guesses: list[tuple[float, float, float]],
    baseline_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create bounded initial parameters for all peaks and baseline."""
    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    y_min = float(
        np.min(y)
    )

    y_max = float(
        np.max(y)
    )

    y_span = max(
        y_max - y_min,
        np.finfo(float).eps,
    )

    x_span = max(
        x_max - x_min,
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    parameters = []

    lower = []

    upper = []

    for center, height, width in guesses:
        parameters.extend(
            [
                center,
                height,
                width,
            ]
        )

        lower.extend(
            [
                x_min,
                0.0,
                max(
                    average_step * 0.1,
                    np.finfo(float).eps,
                ),
            ]
        )

        upper.extend(
            [
                x_max,
                y_span * 10.0,
                x_span,
            ]
        )

    if baseline_mode == "Constant":
        parameters.append(
            y_min
        )

        lower.append(
            y_min - y_span * 5.0
        )

        upper.append(
            y_max + y_span * 5.0
        )

    elif baseline_mode == "Linear":
        slope = (
            (y[-1] - y[0])
            / x_span
        )

        intercept = y[0] - slope * x[0]

        parameters.extend(
            [
                slope,
                intercept,
            ]
        )

        lower.extend(
            [
                -np.inf,
                y_min - y_span * 10.0,
            ]
        )

        upper.extend(
            [
                np.inf,
                y_max + y_span * 10.0,
            ]
        )

    return (
        np.asarray(
            parameters,
            dtype=float,
        ),
        np.asarray(
            lower,
            dtype=float,
        ),
        np.asarray(
            upper,
            dtype=float,
        ),
    )

def _combined_model_function(
    model_name: str,
    baseline_mode: str,
    peak_count: int,
):
    """Return a callable sum of selected peak components and baseline."""

    def model(
        x,
        *parameters,
    ):
        x = np.asarray(
            x,
            dtype=float,
        )

        result = np.zeros_like(
            x,
            dtype=float,
        )

        for index in range(
            peak_count
        ):
            offset = index * 3

            center = parameters[
                offset
            ]

            height = parameters[
                offset + 1
            ]

            fwhm = parameters[
                offset + 2
            ]

            result += _peak_profile(
                x,
                center,
                height,
                fwhm,
                model_name,
            )

        result += _baseline_from_parameters(
            x,
            parameters,
            baseline_mode,
            peak_count,
        )

        return result

    return model


def _peak_profile(
    x: np.ndarray,
    center: float,
    height: float,
    fwhm: float,
    model_name: str,
) -> np.ndarray:
    """Evaluate one normalized height-based peak profile."""
    safe_fwhm = max(
        abs(
            float(fwhm)
        ),
        np.finfo(float).eps,
    )

    if model_name == "Gaussian":
        return height * np.exp(
            -4.0
            * np.log(2.0)
            * (
                (
                    x - center
                )
                / safe_fwhm
            )
            ** 2
        )

    if model_name == "Lorentzian":
        return height / (
            1.0
            + 4.0
            * (
                (
                    x - center
                )
                / safe_fwhm
            )
            ** 2
        )

    if model_name == "Pseudo-Voigt":
        gaussian = np.exp(
            -4.0
            * np.log(2.0)
            * (
                (
                    x - center
                )
                / safe_fwhm
            )
            ** 2
        )

        lorentzian = 1.0 / (
            1.0
            + 4.0
            * (
                (
                    x - center
                )
                / safe_fwhm
            )
            ** 2
        )

        return height * (
            0.5 * gaussian
            + 0.5 * lorentzian
        )

    raise ValueError(
        f"Unsupported peak model: {model_name}"
    )


def _baseline_from_parameters(
    x: np.ndarray,
    parameters,
    baseline_mode: str,
    peak_count: int,
) -> np.ndarray:
    """Evaluate fitting baseline from trailing parameter values."""
    baseline_offset = peak_count * 3

    if baseline_mode == "None":
        return np.zeros_like(
            x,
            dtype=float,
        )

    if baseline_mode == "Constant":
        return np.full_like(
            x,
            parameters[
                baseline_offset
            ],
            dtype=float,
        )

    if baseline_mode == "Linear":
        slope = parameters[
            baseline_offset
        ]

        intercept = parameters[
            baseline_offset + 1
        ]

        return slope * x + intercept

    raise ValueError(
        f"Unsupported baseline mode: {baseline_mode}"
    )


def _component_curves(
    x: np.ndarray,
    parameters,
    model_name: str,
    baseline_mode: str,
    peak_count: int,
) -> list[np.ndarray]:
    """Return individually evaluated fitted peak curves."""
    curves = []

    for index in range(
        peak_count
    ):
        offset = index * 3

        curves.append(
            _peak_profile(
                x,
                parameters[
                    offset
                ],
                parameters[
                    offset + 1
                ],
                parameters[
                    offset + 2
                ],
                model_name,
            )
        )

    return curves


def _baseline_curve(
    x: np.ndarray,
    parameters,
    baseline_mode: str,
    peak_count: int,
) -> np.ndarray:
    """Return the fitting baseline curve."""
    return _baseline_from_parameters(
        x,
        parameters,
        baseline_mode,
        peak_count,
    )


def _peak_results(
    parameters,
    covariance,
    model_name: str,
    peak_count: int,
) -> list[OneDPeakResult]:
    """Create user-facing peak parameters and estimated uncertainties."""
    errors = _parameter_errors(
        covariance,
        len(parameters),
    )

    results = []

    for index in range(
        peak_count
    ):
        offset = index * 3

        center = float(
            parameters[offset]
        )

        height = float(
            parameters[offset + 1]
        )

        fwhm = float(
            parameters[offset + 2]
        )

        center_error = errors[
            offset
        ]

        height_error = errors[
            offset + 1
        ]

        fwhm_error = errors[
            offset + 2
        ]

        area = _peak_area(
            height,
            fwhm,
            model_name,
        )

        area_error = None

        results.append(
            OneDPeakResult(
                peak_number=index + 1,
                center=center,
                height=height,
                fwhm=fwhm,
                area=area,
                center_error=center_error,
                height_error=height_error,
                fwhm_error=fwhm_error,
                area_error=area_error,
            )
        )

    return results


def _parameter_errors(
    covariance,
    parameter_count: int,
) -> list[float | None]:
    """Return standard errors from covariance diagonal when available."""
    if covariance is None:
        return [
            None
        ] * parameter_count

    try:
        diagonal = np.diag(
            covariance
        )

        errors = np.sqrt(
            np.maximum(
                diagonal,
                0.0,
            )
        )

        return [
            float(error)
            if np.isfinite(
                error
            )
            else None
            for error in errors
        ]

    except Exception:
        return [
            None
        ] * parameter_count


def _peak_area(
    height: float,
    fwhm: float,
    model_name: str,
) -> float:
    """Calculate analytical area for the height/FWHM peak parameterization."""
    if model_name == "Gaussian":
        return float(
            height
            * fwhm
            * np.sqrt(
                np.pi
                / (
                    4.0
                    * np.log(2.0)
                )
            )
        )

    if model_name == "Lorentzian":
        return float(
            height
            * fwhm
            * np.pi
            / 2.0
        )

    if model_name == "Pseudo-Voigt":
        gaussian_area = (
            height
            * fwhm
            * np.sqrt(
                np.pi
                / (
                    4.0
                    * np.log(2.0)
                )
            )
        )

        lorentzian_area = (
            height
            * fwhm
            * np.pi
            / 2.0
        )

        return float(
            0.5 * gaussian_area
            + 0.5 * lorentzian_area
        )

    return float("nan")

def derivative_seed_centers(
    x: np.ndarray,
    y: np.ndarray,
    existing_centers: list[float] | None = None,
    maximum_candidates: int = 6,
) -> list[float]:
    """Return center candidates from negative minima of a smoothed second derivative."""
    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    if x.size != y.size or x.size < 11:
        return []

    finite = (
        np.isfinite(
            x
        )
        & np.isfinite(
            y
        )
    )

    if int(
        finite.sum()
    ) < 11:
        return []

    x = x[finite]

    y = y[finite]

    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    x_span = max(
        x_max - x_min,
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    if average_step <= 0:
        return []

    window_size = max(
        5,
        int(
            np.ceil(
                0.01
                * x.size
            )
        ),
    )

    window_size = min(
        window_size,
        21,
    )

    if window_size % 2 == 0:
        window_size += 1

    if window_size >= x.size:
        window_size = (
            x.size - 1
            if x.size % 2 == 0
            else x.size - 2
        )

    if window_size < 5:
        return []

    kernel = np.ones(
        window_size,
        dtype=float,
    )

    kernel /= np.sum(
        kernel
    )

    smoothed = np.convolve(
        y,
        kernel,
        mode="same",
    )

    first_derivative = np.gradient(
        smoothed,
        x,
    )

    second_derivative = np.gradient(
        first_derivative,
        x,
    )

    curvature = np.maximum(
        -second_derivative,
        0.0,
    )

    positive_curvature = curvature[
        curvature > 0
    ]

    if positive_curvature.size == 0:
        return []

    curvature_noise = max(
        1.4826
        * np.median(
            np.abs(
                positive_curvature
                - np.median(
                    positive_curvature
                )
            )
        ),
        np.finfo(float).eps,
    )

    minimum_prominence = max(
        3.0 * curvature_noise,
        0.02 * float(
            np.max(
                curvature
            )
        ),
    )

    minimum_distance = max(
        2,
        int(
            np.ceil(
                max(
                    3.0 * average_step,
                    0.04 * x_span,
                )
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

    edge_margin = max(
        3.0 * average_step,
        0.02 * x_span,
    )

    center_separation = max(
        3.0 * average_step,
        0.04 * x_span,
    )

    existing = [
        float(
            center
        )
        for center in (
            existing_centers or []
        )
        if center is not None
        and np.isfinite(
            center
        )
    ]

    prominences = properties.get(
        "prominences",
        curvature[
            indices
        ],
    )

    candidates = []

    for index, prominence in zip(
        indices,
        prominences,
    ):
        center = float(
            x[index]
        )

        if (
            center < x_min + edge_margin
            or center > x_max - edge_margin
        ):
            continue

        if any(
            abs(
                center - previous
            )
            < center_separation
            for previous in existing
        ):
            continue

        candidates.append(
            (
                float(
                    prominence
                ),
                center,
            )
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return [
        center
        for _, center in candidates[
            :maximum_candidates
        ]
    ]

def residual_seed_centers(
    x: np.ndarray,
    residual: np.ndarray,
    existing_centers: list[float],
    maximum_candidates: int = 4,
) -> list[float]:
    """Return weighted centers of broad positive residual humps."""
    x = np.asarray(
        x,
        dtype=float,
    )

    residual = np.asarray(
        residual,
        dtype=float,
    )

    if x.size != residual.size or x.size < 8:
        return []

    finite = (
        np.isfinite(
            x
        )
        & np.isfinite(
            residual
        )
    )

    if int(
        finite.sum()
    ) < 8:
        return []

    x = x[finite]

    residual = residual[finite]

    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    x_span = max(
        x_max - x_min,
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    edge_margin = max(
        3.0 * average_step,
        0.02 * x_span,
    )

    positive_residual = np.maximum(
        residual,
        0.0,
    )

    if not np.any(
        positive_residual > 0
    ):
        return []

    kernel = np.array(
        [
            1.0,
            2.0,
            3.0,
            2.0,
            1.0,
        ],
        dtype=float,
    )

    kernel /= np.sum(
        kernel
    )

    smoothed = np.convolve(
        positive_residual,
        kernel,
        mode="same",
    )

    residual_noise = max(
        1.4826
        * np.median(
            np.abs(
                residual
                - np.median(
                    residual
                )
            )
        ),
        np.finfo(float).eps,
    )

    minimum_prominence = max(
        3.0 * residual_noise,
        0.02
        * float(
            np.max(
                smoothed
            )
        ),
    )

    minimum_distance = max(
        2,
        int(
            np.ceil(
                max(
                    3.0 * average_step,
                    0.04 * x_span,
                )
                / max(
                    average_step,
                    np.finfo(float).eps,
                )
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

    prominences = properties.get(
        "prominences",
        smoothed[
            indices
        ],
    )

    center_separation = max(
        3.0 * average_step,
        0.05 * x_span,
    )

    candidates = []

    for index, prominence in zip(
        indices,
        prominences,
    ):
        peak_height = float(
            smoothed[index]
        )

        threshold = max(
            0.25 * peak_height,
            residual_noise,
        )

        left = index

        while (
            left > 0
            and smoothed[left - 1] >= threshold
        ):
            left -= 1

        right = index

        while (
            right < smoothed.size - 1
            and smoothed[right + 1] >= threshold
        ):
            right += 1

        segment_x = x[
            left:right + 1
        ]

        segment_weights = positive_residual[
            left:right + 1
        ]

        weight_sum = float(
            np.sum(
                segment_weights
            )
        )

        if weight_sum <= 0:
            continue

        center = float(
            np.sum(
                segment_x
                * segment_weights
            )
            / weight_sum
        )

        if (
            center < x_min + edge_margin
            or center > x_max - edge_margin
        ):
            continue

        if any(
            abs(
                center - float(
                    old_center
                )
            )
            < center_separation
            for old_center in existing_centers
            if old_center is not None
        ):
            continue

        width = float(
            segment_x[-1]
            - segment_x[0]
        )

        if width < 2.0 * average_step:
            continue

        candidates.append(
            (
                float(
                    prominence
                ),
                width,
                center,
            )
        )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    return [
        center
        for _, _, center in candidates[
            :maximum_candidates
        ]
    ]

def _fit_statistics(
    y: np.ndarray,
    fitted: np.ndarray,
    parameter_count: int,
) -> dict:
    """Calculate fit diagnostics for model comparison and reporting."""
    residual = y - fitted

    rss = float(
        np.sum(
            residual ** 2
        )
    )

    tss = float(
        np.sum(
            (
                y - np.mean(y)
            )
            ** 2
        )
    )

    if tss <= 0:
        r_squared = None

    else:
        r_squared = float(
            1.0 - rss / tss
        )

    point_count = int(
        y.size
    )

    degrees_of_freedom = (
        point_count - parameter_count
    )

    if degrees_of_freedom > 0:
        reduced_chi_squared = (
            rss / degrees_of_freedom
        )

    else:
        reduced_chi_squared = None

    safe_rss = max(
        rss,
        np.finfo(float).tiny,
    )

    aic = float(
        point_count
        * np.log(
            safe_rss / point_count
        )
        + 2 * parameter_count
    )

    bic = float(
        point_count
        * np.log(
            safe_rss / point_count
        )
        + parameter_count
        * np.log(
            point_count
        )
    )

    rmse = float(
        np.sqrt(
            rss / point_count
        )
    )

    y_span = max(
        float(
            np.max(y) - np.min(y)
        ),
        np.finfo(float).eps,
    )

    normalized_rss = float(
        rss
        / (
            y.size
            * y_span
            * y_span
        )
    )

    return {
        "r_squared": r_squared,
        "rss": rss,
        "normalized_rss": normalized_rss,
        "rmse": rmse,
        "reduced_chi_squared": (
            reduced_chi_squared
        ),
        "aic": aic,
        "bic": bic,
        "degrees_of_freedom": (
            degrees_of_freedom
        ),
    }

def _evaluate_peak_quality(
    x: np.ndarray,
    y: np.ndarray,
    peak_results: list[OneDPeakResult],
    statistics: dict,
) -> dict:
    """Evaluate fitted components using scale-independent plausibility checks."""
    x_min = float(
        np.min(x)
    )

    x_max = float(
        np.max(x)
    )

    x_span = max(
        x_max - x_min,
        np.finfo(float).eps,
    )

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

    heights = [
        max(
            float(
                peak.height or 0.0
            ),
            0.0,
        )
        for peak in peak_results
    ]

    areas = [
        max(
            float(
                peak.area or 0.0
            ),
            0.0,
        )
        for peak in peak_results
    ]

    strongest_height = max(
        max(
            heights
        ),
        np.finfo(float).eps,
    )

    strongest_area = max(
        max(
            areas
        ),
        np.finfo(float).eps,
    )

    average_step = _average_x_step(
        x
    )

    weak_peak_count = 0

    boundary_peak_count = 0

    narrow_peak_count = 0

    broad_peak_count = 0

    valid_peak_count = 0

    warnings = []

    minimum_relative_height = 0.05

    minimum_relative_area = 0.02

    boundary_margin_fraction = 0.03

    minimum_width = max(
        average_step * 1.5,
        x_span * 0.002,
    )

    maximum_width = 0.75 * x_span

    for peak in peak_results:
        height = max(
            float(
                peak.height or 0.0
            ),
            0.0,
        )

        area = max(
            float(
                peak.area or 0.0
            ),
            0.0,
        )

        center = (
            float(
                peak.center
            )
            if peak.center is not None
            else np.nan
        )

        fwhm = (
            float(
                peak.fwhm
            )
            if peak.fwhm is not None
            else np.nan
        )

        relative_height = (
            height / strongest_height
        )

        relative_area = (
            area / strongest_area
        )

        is_weak = (
            relative_height
            < minimum_relative_height
            or relative_area
            < minimum_relative_area
        )

        is_boundary_peak = (
            not np.isfinite(
                center
            )
            or (
                center - x_min
                < boundary_margin_fraction * x_span
            )
            or (
                x_max - center
                < boundary_margin_fraction * x_span
            )
        )

        is_narrow = (
            not np.isfinite(
                fwhm
            )
            or fwhm < minimum_width
        )

        is_broad = (
            not np.isfinite(
                fwhm
            )
            or fwhm > maximum_width
        )

        if is_weak:
            weak_peak_count += 1

        if is_boundary_peak:
            boundary_peak_count += 1

        if is_narrow:
            narrow_peak_count += 1

        if is_broad:
            broad_peak_count += 1

        if not (
            is_weak
            or is_boundary_peak
            or is_narrow
            or is_broad
        ):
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

    bic = float(
        statistics.get(
            "bic",
            np.inf,
        )
    )

    normalized_rss = float(
        statistics.get(
            "normalized_rss",
            np.inf,
        )
    )

    invalid_component_count = (
        len(peak_results)
        - valid_peak_count
    )

    penalty_factor = max(
        5.0,
        abs(bic) * 0.05,
    )

    model_score = (
        bic
        + penalty_factor
        * invalid_component_count
    )

    if valid_peak_count == len(
        peak_results
    ):
        selection_status = "valid"

    else:
        selection_status = "invalid"

    if (
        not np.isfinite(
            normalized_rss
        )
    ):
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
        "model_score": float(
            model_score
        ),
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
            and np.isfinite(
                peak.center
            )
            and np.isfinite(
                peak.fwhm
            )
            and peak.fwhm > 0
        )
    ]

    if len(
        valid_peaks
    ) < 2:
        return []

    ratios = []

    for left, right in zip(
        valid_peaks[:-1],
        valid_peaks[1:],
    ):
        spacing = abs(
            float(
                right.center
            )
            - float(
                left.center
            )
        )

        mean_fwhm = (
            float(
                left.fwhm
            )
            + float(
                right.fwhm
            )
        ) / 2.0

        ratio = (
            spacing
            / max(
                mean_fwhm,
                np.finfo(float).eps,
            )
        )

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
            and np.isfinite(
                peak.center
            )
            and np.isfinite(
                peak.fwhm
            )
            and peak.fwhm > 0
        )
    ]

    if len(
        usable_peaks
    ) < 2:
        return 0

    usable_peaks.sort(
        key=lambda peak: float(
            peak.center
        )
    )

    unresolved_count = 0

    for left_peak, right_peak in zip(
        usable_peaks[:-1],
        usable_peaks[1:],
    ):
        center_spacing = abs(
            float(
                right_peak.center
            )
            - float(
                left_peak.center
            )
        )

        mean_fwhm = (
            float(
                left_peak.fwhm
            )
            + float(
                right_peak.fwhm
            )
        ) / 2.0

        overlap_ratio = (
            center_spacing
            / max(
                mean_fwhm,
                np.finfo(float).eps,
            )
        )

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
            "Parameter uncertainty estimates "
            "are unavailable."
        )

    elif not np.all(
        np.isfinite(
            covariance
        )
    ):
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

    for left in range(
        len(centers)
    ):
        for right in range(
            left + 1,
            len(centers),
        ):
            spacing = abs(
                centers[left]
                - centers[right]
            )

            reference_width = min(
                widths[left],
                widths[right],
            )

            if spacing < reference_width:
                warning = (
                    "Peak overlap detected between "
                    f"P{left + 1} and P{right + 1}."
                )

                if warning not in warnings:
                    warnings.append(
                        warning
                    )

    return warnings


def _average_x_step(
    x: np.ndarray,
) -> float:
    """Return a robust positive spacing estimate."""
    differences = np.diff(
        x
    )

    positive = np.abs(
        differences[
            np.isfinite(
                differences
            )
        ]
    )

    positive = positive[
        positive > 0
    ]

    if positive.size == 0:
        return 1.0

    return float(
        np.median(
            positive
        )
    )