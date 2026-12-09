from collections.abc import Callable, Mapping


import numpy as np


from ..core.two_d_models import (
    FitResultMap,
    HeaderMetadata,
    SingleFitResult,
    SpectralDataset,
)
from .fitting_models import (
    direction_signs,
)
from .peak_evidence import (
    evaluate_map_evidence,
)
from .spectrum_fitter import (
    fit_single_spectrum,
)


# Per-pixel result values stored beyond the main fitted properties. Each name
# is a SingleFitResult attribute and a FitResultMap array of the same name.
_EXTRA_RESULT_FIELDS = (
    "peak_position_error",
    "peak_amplitude_error",
    "fwhm_error",
    "peak_area_error",
    "mixing",
    "mixing_error",
    "peak_polarity",
)



def create_empty_fit_result_map(
    metadata: HeaderMetadata,
    spectral_point_count: int | None = None,
) -> FitResultMap:
    """Create correctly shaped arrays for all fit outputs."""
    shape = (
        metadata.size_y,
        metadata.size_x,
    )


    fitted_curves = None


    if spectral_point_count is not None:
        fitted_curves = np.full(
            (
                metadata.size_y,
                metadata.size_x,
                spectral_point_count,
            ),
            np.nan,
            dtype=np.float32,
        )


    return FitResultMap(
        peak_position=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        peak_amplitude=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        peak_intensity=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        fwhm=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        peak_area=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        fit_residual=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        r_squared=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        baseline=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        baseline_slope=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        baseline_curvature=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        detected_peak_position=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        initial_fwhm=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        fit_minimum=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        fit_maximum=np.full(
            shape,
            np.nan,
            dtype=np.float32,
        ),
        fit_status=np.full(
            shape,
            "fit_failed",
            dtype=object,
        ),
        fitted_curves=fitted_curves,
        error_message=np.full(
            shape,
            "",
            dtype=object,
        ),
        fit_source=np.full(
            shape,
            "automatic",
            dtype=object,
        ),
        detection_p_value=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        detection_score=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        peak_position_error=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        peak_amplitude_error=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        fwhm_error=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        peak_area_error=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        mixing=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        mixing_error=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
        peak_polarity=np.full(
            shape,
            np.nan,
            dtype=float,
        ),
    )



def _finite_or_nan(value) -> float:
    """Return a finite float or NaN for a missing numeric fit result."""
    if value is None:
        return np.nan


    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return np.nan


    return (
        numeric_value
        if np.isfinite(numeric_value)
        else np.nan
    )



def _safe_error_message(value) -> str:
    """Return a single-line error or review message."""
    if value is None:
        return ""


    return (
        str(value)
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )



def store_single_result(
    result: SingleFitResult,
    row: int,
    column: int,
    result_map: FitResultMap,
) -> FitResultMap:
    """Store one pixel's complete fitted result in a result map."""
    result_map.peak_position[
        row, column
    ] = _finite_or_nan(result.peak_position)


    result_map.peak_amplitude[
        row, column
    ] = _finite_or_nan(result.peak_amplitude)


    result_map.peak_intensity[
        row, column
    ] = _finite_or_nan(result.peak_intensity)


    result_map.fwhm[
        row, column
    ] = _finite_or_nan(result.fwhm)


    result_map.peak_area[
        row, column
    ] = _finite_or_nan(result.peak_area)


    result_map.fit_residual[
        row, column
    ] = _finite_or_nan(result.fit_residual)


    result_map.r_squared[
        row, column
    ] = _finite_or_nan(result.r_squared)


    result_map.baseline[
        row, column
    ] = _finite_or_nan(result.baseline)


    result_map.baseline_slope[
        row, column
    ] = _finite_or_nan(result.baseline_slope)


    result_map.baseline_curvature[
        row, column
    ] = _finite_or_nan(
        result.baseline_curvature
    )


    result_map.detected_peak_position[
        row, column
    ] = _finite_or_nan(
        result.detected_peak_position
    )


    result_map.initial_fwhm[
        row, column
    ] = _finite_or_nan(result.initial_fwhm)


    result_map.fit_minimum[
        row, column
    ] = _finite_or_nan(result.fit_minimum)


    result_map.fit_maximum[
        row, column
    ] = _finite_or_nan(result.fit_maximum)


    result_map.fit_status[
        row, column
    ] = result.fit_status


    if result_map.error_message is not None:
        result_map.error_message[
            row, column
        ] = _safe_error_message(
            result.error_message
        )


    if result_map.fit_source is not None:
        result_map.fit_source[
            row, column
        ] = str(
            getattr(
                result,
                "fit_source",
                "automatic",
            )
        )


    for field_name in _EXTRA_RESULT_FIELDS:
        field_target = getattr(
            result_map,
            field_name,
            None,
        )


        if field_target is not None:
            field_target[row, column] = _finite_or_nan(
                getattr(result, field_name, None)
            )


    if result_map.fitted_curves is not None:
        expected_points = (
            result_map.fitted_curves.shape[-1]
        )


        if result.fitted_curve is not None:
            fitted_curve = np.asarray(
                result.fitted_curve,
                dtype=float,
            ).reshape(-1)


            if (
                fitted_curve.size
                == expected_points
            ):
                result_map.fitted_curves[
                    row, column, :
                ] = fitted_curve


    source = str(getattr(result, "fit_source", "automatic"))

    if source != "automatic" and result.fit_status == "valid":
        detection = getattr(result_map, "detection_p_value", None)

        if detection is not None:
            detection[row, column] = 0.0

    source = str(getattr(result, "fit_source", "automatic"))

    if source != "automatic" and result.fit_status == "valid":
        detection = getattr(result_map, "detection_p_value", None)

        if detection is not None:
            detection[row, column] = 0.0

    return result_map




def report_progress(
    completed: int,
    total: int,
    callback: Callable[[int, int], None] | None,
) -> None:
    """Invoke a progress callback if one was supplied."""
    if callback is not None:
        callback(completed, total)



def is_cancelled(
    cancel_callback: Callable[[], bool] | None,
) -> bool:
    """Return whether cancellation was requested."""
    return bool(
        cancel_callback and cancel_callback()
    )



def get_pixel_spectral_axis(
    dataset: SpectralDataset,
    row: int,
    column: int,
) -> np.ndarray:
    """Return the calibrated axis for one pixel when available."""
    calibrated_axes = getattr(
        dataset,
        "calibrated_axes",
        None,
    )


    if calibrated_axes is not None:
        return np.asarray(
            calibrated_axes[row, column, :],
            dtype=float,
        )


    return np.asarray(
        dataset.spectral_axis,
        dtype=float,
    )



def _is_pixel_calibration_valid(
    dataset: SpectralDataset,
    row: int,
    column: int,
) -> bool:
    """Return whether this pixel has accepted calibration."""
    calibration_map = getattr(
        dataset,
        "calibration_map",
        None,
    )


    if calibration_map is None:
        return True


    try:
        status = calibration_map.status[
            row, column
        ]
    except (IndexError, TypeError):
        return False


    return status == "valid"



def _fit_one_pixel(
    dataset: SpectralDataset,
    row: int,
    column: int,
    model_name: str,
    settings: Mapping,
) -> SingleFitResult:
    """Fit one pixel using its raw spectrum and calibrated axis if available."""
    settings = dict(settings)


    requires_calibration = bool(
        settings.get(
            "require_valid_calibration",
            False,
        )
    )


    if (
        requires_calibration
        and not _is_pixel_calibration_valid(
            dataset,
            row,
            column,
        )
    ):
        return SingleFitResult(
            fit_status="calibration_unavailable",
            error_message=(
                "Calibration was not accepted for this pixel."
            ),
            fit_source="automatic",
        )


    raw_spectrum = np.asarray(
        dataset.spectra[row, column, :],
        dtype=float,
    )


    pixel_axis = get_pixel_spectral_axis(
        dataset,
        row,
        column,
    )


    return fit_single_spectrum(
        pixel_axis,
        raw_spectrum,
        model_name,
        settings,
    )



def _record_status(
    result: SingleFitResult,
    status_counts: dict,
    error_examples: dict,
) -> None:
    """Record fit status counts and one example error per status."""
    status = result.fit_status


    status_counts[status] = (
        status_counts.get(status, 0) + 1
    )


    if (
        status not in error_examples
        and result.error_message
    ):
        error_examples[status] = (
            result.error_message
        )



def _print_fit_summary(
    title: str,
    status_counts: dict,
    error_examples: dict,
) -> None:
    """Print a compact summary of fitting outcomes."""
    print(f"\n{title}")


    for status, count in sorted(
        status_counts.items()
    ):
        print(f"{status}: {count}")


    print("\nFIT ERROR EXAMPLES")


    for status, message in sorted(
        error_examples.items()
    ):
        print(f"{status}: {message}")



def fit_dataset(
    dataset: SpectralDataset,
    model_name: str,
    fit_settings: Mapping | None = None,
    progress_callback: (
        Callable[[int, int], None] | None
    ) = None,
    cancel_callback: (
        Callable[[], bool] | None
    ) = None,
) -> FitResultMap:
    """Fit every spectrum in a dataset and return one complete result map."""
    settings = dict(fit_settings or {})


    store_fitted_curves = bool(
        settings.get(
            "store_fitted_curves",
            False,
        )
    )


    settings["return_fitted_curve"] = (
        store_fitted_curves
    )


    result_map = create_empty_fit_result_map(
        dataset.metadata,
        (
            int(np.asarray(dataset.spectra).shape[-1])
            if store_fitted_curves
            else None
        ),
    )


    total = dataset.metadata.pixel_count
    completed = 0
    status_counts = {}
    error_examples = {}


    for row in range(dataset.metadata.size_y):
        for column in range(
            dataset.metadata.size_x
        ):
            if is_cancelled(cancel_callback):
                return result_map


            result = _fit_one_pixel(
                dataset,
                row,
                column,
                model_name,
                settings,
            )


            store_single_result(
                result,
                row,
                column,
                result_map,
            )


            _record_status(
                result,
                status_counts,
                error_examples,
            )


            completed += 1


            report_progress(
                completed,
                total,
                progress_callback,
            )


    _print_fit_summary(
        "FIT STATUS SUMMARY",
        status_counts,
        error_examples,
    )


    return result_map


def _score_map_detection(
    dataset: SpectralDataset,
    settings: Mapping,
) -> dict:
    """Score every pixel for a statistically real peak inside the ROI."""
    valid_mask = None


    if bool(settings.get("require_valid_calibration", False)):
        valid_mask = np.array(
            [
                [
                    _is_pixel_calibration_valid(
                        dataset,
                        row,
                        column,
                    )
                    for column in range(dataset.metadata.size_x)
                ]
                for row in range(dataset.metadata.size_y)
            ],
            dtype=bool,
        )


    return evaluate_map_evidence(
        np.asarray(dataset.spectra, dtype=float),
        spectral_axis=dataset.spectral_axis,
        calibrated_axes=getattr(
            dataset,
            "calibrated_axes",
            None,
        ),
        roi_minimum=settings.get("roi_minimum"),
        roi_maximum=settings.get("roi_maximum"),
        baseline_type=settings.get(
            "baseline_type",
            "Constant",
        ),
        valid_mask=valid_mask,
        peak_direction=settings.get(
            "peak_direction",
            "Positive only",
        ),
    )


def fit_dataset_for_peaks(
    dataset: SpectralDataset,
    model_name: str,
    approved_peak_positions: list[float],
    fit_settings: Mapping | None = None,
    progress_callback: (
        Callable[[int, int], None] | None
    ) = None,
    cancel_callback: (
        Callable[[], bool] | None
    ) = None,
) -> list[FitResultMap]:
    """Fit one or more explicitly supplied target peaks in every pixel.



    For the current single-target workflow, the main window supplies
    exactly one selected target position.
    """
    if not approved_peak_positions:
        raise ValueError(
            "At least one approved peak position "
            "is required for target fitting."
        )


    settings = dict(fit_settings or {})


    store_fitted_curves = bool(
        settings.get(
            "store_fitted_curves",
            False,
        )
    )


    spectral_point_count = int(
        np.asarray(dataset.spectra).shape[-1]
    )


    peak_result_maps = [
        create_empty_fit_result_map(
            dataset.metadata,
            (
                spectral_point_count
                if store_fitted_curves
                else None
            ),
        )
        for _ in approved_peak_positions
    ]


    total = (
        dataset.metadata.pixel_count
        * len(approved_peak_positions)
    )


    completed = 0
    status_counts = {}
    error_examples = {}


    use_seeding = bool(settings.get("fast_mode", False))
    peak_count = len(approved_peak_positions)
    seeds = [None] * peak_count
    row_start_seeds = [None] * peak_count


    # When both peaks and dips are allowed, the detection test decides the
    # direction of each pixel and the fit is told to follow it.
    follow_detection_sign = (
        len(
            direction_signs(
                settings.get("peak_direction", "Positive only")
            )
        )
        > 1
    )


    detection = (
        _score_map_detection(dataset, settings)
        if bool(settings.get("detect_before_fit", True))
        else None
    )
    detection_floor = float(
        settings.get("detection_fdr_floor", 0.10)
    )


    for row in range(dataset.metadata.size_y):
        seeds = list(row_start_seeds)
        new_row_start = [None] * peak_count


        for column in range(
            dataset.metadata.size_x
        ):
            if is_cancelled(cancel_callback):
                return peak_result_maps


            for (
                peak_index,
                approved_peak_position,
            ) in enumerate(
                approved_peak_positions
            ):
                if detection is not None:
                    peak_map = peak_result_maps[peak_index]
                    p_here = detection["p_value"][row, column]
                    q_here = detection["q_value"][row, column]


                    peak_map.detection_p_value[row, column] = p_here
                    peak_map.detection_score[row, column] = (
                        detection["t_score"][row, column]
                    )


                    if not (
                        np.isfinite(q_here)
                        and q_here <= detection_floor
                    ):
                        blank = SingleFitResult(
                            fit_status="no_peak",
                            error_message=(
                                detection["reason"][row, column]
                                or (
                                    "No statistically significant "
                                    "peak in the ROI"
                                    + (
                                        f" (p = {p_here:.2g})."
                                        if p_here < 0.999
                                        else " (no peak-shaped feature found)."
                                    )
                                )
                            ),
                            fit_source="automatic",
                        )


                        seeds[peak_index] = None


                        store_single_result(
                            blank,
                            row,
                            column,
                            peak_map,
                        )


                        _record_status(
                            blank,
                            status_counts,
                            error_examples,
                        )


                        completed += 1


                        report_progress(
                            completed,
                            total,
                            progress_callback,
                        )


                        continue


                spectrum_settings = dict(
                    settings
                )


                spectrum_settings[
                    "return_fitted_curve"
                ] = store_fitted_curves


                spectrum_settings[
                    "target_peak_position"
                ] = float(
                    approved_peak_position
                )


                spectrum_settings[
                    "initial_peak_position"
                ] = float(
                    approved_peak_position
                )


                spectrum_settings[
                    "skip_automatic_peak_detection"
                ] = True


                if detection is not None and follow_detection_sign:
                    spectrum_settings["peak_direction"] = (
                        "Negative only"
                        if detection["peak_sign"][row, column] < 0
                        else "Positive only"
                    )


                seed = seeds[peak_index] if use_seeding else None


                if seed is not None:
                    spectrum_settings["initial_peak_position"] = seed[0]
                    spectrum_settings["initial_fwhm"] = seed[1]


                result = _fit_one_pixel(
                    dataset,
                    row,
                    column,
                    model_name,
                    spectrum_settings,
                )


                if seed is not None and result.fit_status != "valid":
                    retry_settings = dict(spectrum_settings)
                    retry_settings.pop("initial_fwhm", None)
                    retry_settings["initial_peak_position"] = float(
                        approved_peak_position
                    )


                    result = _fit_one_pixel(
                        dataset,
                        row,
                        column,
                        model_name,
                        retry_settings,
                    )


                if (
                    use_seeding
                    and result.fit_status == "valid"
                    and result.peak_position is not None
                    and result.fwhm is not None
                ):
                    seeds[peak_index] = (
                        float(result.peak_position),
                        float(result.fwhm),
                    )


                    if new_row_start[peak_index] is None:
                        new_row_start[peak_index] = seeds[peak_index]
                else:
                    seeds[peak_index] = None


                store_single_result(
                    result,
                    row,
                    column,
                    peak_result_maps[peak_index],
                )


                _record_status(
                    result,
                    status_counts,
                    error_examples,
                )


                completed += 1


                report_progress(
                    completed,
                    total,
                    progress_callback,
                )


        for index in range(peak_count):
            if new_row_start[index] is not None:
                row_start_seeds[index] = new_row_start[index]


    _print_fit_summary(
        "TARGET FIT STATUS SUMMARY",
        status_counts,
        error_examples,
    )


    return peak_result_maps
