from collections.abc import Callable, Mapping

import numpy as np


from ..core.data_models import (
    FitResultMap,
    HeaderMetadata,
    SingleFitResult,
    SpectralDataset,
)
from .spectrum_fitter import (
    fit_single_spectrum,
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

    curves = None

    if spectral_point_count is not None:
        curves = np.full(
            (
                *shape,
                spectral_point_count,
            ),
            np.nan,
            dtype=float,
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
        ),


        initial_fwhm=np.full(
            shape,
            np.nan,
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


        fitted_curves=curves,
    )



def store_single_result(
    result: SingleFitResult,
    row: int,
    column: int,
    result_map: FitResultMap,
) -> FitResultMap:
    """Store one pixel's fitted result in the corresponding map cells."""
    result_map.peak_position[
        row,
        column,
    ] = (
        np.nan
        if result.peak_position is None
        else result.peak_position
    )

    result_map.peak_amplitude[
        row,
        column,
    ] = (
        np.nan
        if result.peak_amplitude is None
        else result.peak_amplitude
    )

    result_map.peak_intensity[
        row,
        column,
    ] = (
        np.nan
        if result.peak_intensity is None
        else result.peak_intensity
    )

    result_map.fwhm[
        row,
        column,
    ] = (
        np.nan
        if result.fwhm is None
        else result.fwhm
    )

    result_map.peak_area[
        row,
        column,
    ] = (
        np.nan
        if result.peak_area is None
        else result.peak_area
    )

    result_map.fit_residual[
        row,
        column,
    ] = (
        np.nan
        if result.fit_residual is None
        else result.fit_residual
    )


    result_map.r_squared[
        row,
        column,
    ] = (
        np.nan
        if result.r_squared is None
        else result.r_squared
    )


    result_map.baseline[
        row,
        column,
    ] = (
        np.nan
        if result.baseline is None
        else result.baseline
    )


    result_map.baseline_slope[
        row,
        column,
    ] = (
        np.nan
        if result.baseline_slope is None
        else result.baseline_slope
    )


    result_map.baseline_curvature[
        row,
        column,
    ] = (
        np.nan
        if result.baseline_curvature is None
        else result.baseline_curvature
    )


    result_map.detected_peak_position[
        row,
        column,
    ] = (
        np.nan
        if result.detected_peak_position is None
        else result.detected_peak_position
    )


    result_map.initial_fwhm[
        row,
        column,
    ] = (
        np.nan
        if result.initial_fwhm is None
        else result.initial_fwhm
    )


    result_map.fit_minimum[
        row,
        column,
    ] = (
        np.nan
        if result.fit_minimum is None
        else result.fit_minimum
    )


    result_map.fit_maximum[
        row,
        column,
    ] = (
        np.nan
        if result.fit_maximum is None
        else result.fit_maximum
    )


    result_map.fit_status[
        row,
        column,
    ] = result.fit_status

    if (
        result_map.fitted_curves is not None
        and result.fitted_curve is not None
    ):
        result_map.fitted_curves[
            row,
            column,
            :,
        ] = result.fitted_curve

    return result_map



def report_progress(
    completed: int,
    total: int,
    callback: Callable[
        [int, int],
        None,
    ]
    | None,
) -> None:
    """Invoke a progress callback if one was supplied."""
    if callback is not None:
        callback(
            completed,
            total,
        )



def is_cancelled(
    cancel_callback: Callable[
        [],
        bool,
    ]
    | None,
) -> bool:
    """Return whether cancellation was requested."""
    return bool(
        cancel_callback
        and cancel_callback()
    )



def get_pixel_spectral_axis(
    dataset: SpectralDataset,
    row: int,
    column: int,
) -> np.ndarray:
    """Return the calibrated axis for one pixel when available."""
    if hasattr(
        dataset,
        "calibrated_axes",
    ):
        return dataset.calibrated_axes[
            row,
            column,
            :,
        ]

    return dataset.spectral_axis



def fit_dataset(
    dataset: SpectralDataset,
    model_name: str,
    fit_settings: Mapping | None = None,
    progress_callback: Callable[
        [int, int],
        None,
    ]
    | None = None,
    cancel_callback: Callable[
        [],
        bool,
    ]
    | None = None,
) -> FitResultMap:
    """Fit every spectrum in a dataset and return the primary result map."""
    settings = dict(
        fit_settings or {}
    )

    store_fitted_curves = bool(
        settings.get(
            "store_fitted_curves",
            False,
        )
    )


    result_map = create_empty_fit_result_map(
        dataset.metadata,
        (
            dataset.spectral_point_count
            if store_fitted_curves
            else None
        ),
    )

    total = dataset.metadata.pixel_count

    completed = 0

    status_counts = {}

    error_examples = {}


    for row in range(
        dataset.metadata.size_y
    ):
        for column in range(
            dataset.metadata.size_x
        ):
            if is_cancelled(
                cancel_callback
            ):
                return result_map


            raw_spectrum = dataset.spectra[
                row,
                column,
                :,
            ]


            pixel_x = get_pixel_spectral_axis(
                dataset,
                row,
                column,
            )


            spectrum_settings = dict(
                settings
            )


            spectrum_settings[
                "return_fitted_curve"
            ] = store_fitted_curves


            result = fit_single_spectrum(
                pixel_x,
                raw_spectrum,
                model_name,
                spectrum_settings,
            )


            store_single_result(
                result,
                row,
                column,
                result_map,
            )


            if (
                row
                == dataset.metadata.size_y
                // 2
                and column
                == dataset.metadata.size_x
                // 2
            ):
                print(
                    "\nCENTER PIXEL FIT REPORT"
                )


                print(
                    "Pixel:",
                    f"({row}, {column})",
                )


                print(
                    "Status:",
                    result.fit_status,
                )


                print(
                    "Error:",
                    result.error_message,
                )


                print(
                    "Detected peak:",
                    result.detected_peak_position,
                )


                print(
                    "Initial FWHM:",
                    result.initial_fwhm,
                )


                print(
                    "Final peak position:",
                    result.peak_position,
                )


                print(
                    "Final FWHM:",
                    result.fwhm,
                )


                print(
                    "Peak amplitude:",
                    result.peak_amplitude,
                )


                print(
                    "RMSE:",
                    result.fit_residual,
                )


                print(
                    "R squared:",
                    result.r_squared,
                )


                print(
                    "Fit range:",
                    result.fit_minimum,
                    result.fit_maximum,
                )


            status = result.fit_status


            status_counts[status] = (
                status_counts.get(
                    status,
                    0,
                )
                + 1
            )


            if (
                status
                not in error_examples
                and result.error_message
            ):
                error_examples[status] = (
                    result.error_message
                )


            completed += 1


            report_progress(
                completed,
                total,
                progress_callback,
            )


    print(
        "\nFIT STATUS SUMMARY"
    )


    for status, count in sorted(
        status_counts.items()
    ):
        print(
            f"{status}: {count}"
        )


    print(
        "\nFIT ERROR EXAMPLES"
    )


    for status, message in sorted(
        error_examples.items()
    ):
        print(
            f"{status}: {message}"
        )


    return result_map



def fit_dataset_for_peaks(
    dataset: SpectralDataset,
    model_name: str,
    approved_peak_positions: list[float],
    fit_settings: Mapping | None = None,
    progress_callback: Callable[
        [int, int],
        None,
    ]
    | None = None,
    cancel_callback: Callable[
        [],
        bool,
    ]
    | None = None,
) -> list[FitResultMap]:
    """Fit every approved peak independently in every spatial pixel."""
    if not approved_peak_positions:
        raise ValueError(
            "At least one approved peak position "
            "is required for multi-peak fitting."
        )

    settings = dict(
        fit_settings or {}
    )

    store_fitted_curves = bool(
        settings.get(
            "store_fitted_curves",
            False,
        )
    )


    peak_result_maps = [
        create_empty_fit_result_map(
            dataset.metadata,
            (
                dataset.spectral_point_count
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


    for row in range(
        dataset.metadata.size_y
    ):
        for column in range(
            dataset.metadata.size_x
        ):
            if is_cancelled(
                cancel_callback
            ):
                return peak_result_maps


            raw_spectrum = dataset.spectra[
                row,
                column,
                :,
            ]


            pixel_x = get_pixel_spectral_axis(
                dataset,
                row,
                column,
            )


            for peak_index, approved_peak_position in enumerate(
                approved_peak_positions
            ):
                spectrum_settings = dict(
                    settings
                )


                spectrum_settings[
                    "return_fitted_curve"
                ] = store_fitted_curves


                spectrum_settings[
                    "initial_peak_position"
                ] = float(
                    approved_peak_position
                )


                spectrum_settings[
                    "skip_automatic_peak_detection"
                ] = True


                result = fit_single_spectrum(
                    pixel_x,
                    raw_spectrum,
                    model_name,
                    spectrum_settings,
                )


                store_single_result(
                    result,
                    row,
                    column,
                    peak_result_maps[
                        peak_index
                    ],
                )


                status = (
                    result.fit_status
                )


                status_counts[status] = (
                    status_counts.get(
                        status,
                        0,
                    )
                    + 1
                )


                if (
                    status
                    not in error_examples
                    and result.error_message
                ):
                    error_examples[
                        status
                    ] = result.error_message


                completed += 1


                report_progress(
                    completed,
                    total,
                    progress_callback,
                )


    print(
        "\nMULTI-PEAK FIT STATUS SUMMARY"
    )


    for status, count in sorted(
        status_counts.items()
    ):
        print(
            f"{status}: {count}"
        )


    print(
        "\nMULTI-PEAK FIT ERROR EXAMPLES"
    )


    for status, message in sorted(
        error_examples.items()
    ):
        print(
            f"{status}: {message}"
        )


    return peak_result_maps