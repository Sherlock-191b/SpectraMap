import csv
from pathlib import Path


import numpy as np



from .metadata_writer import (
    build_column_descriptions,
    build_dataset_metadata,
    build_fit_metadata,
)



COLUMNS = [
    "x_index",
    "y_index",
    "x_position",
    "y_position",


    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",


    "fit_residual",
    "r_squared",


    "baseline_type",
    "baseline",
    "baseline_slope",
    "baseline_curvature",


    "detected_peak_position",
    "initial_fwhm",


    "fit_minimum",
    "fit_maximum",


    "fit_status",
]



MULTI_PEAK_COLUMNS = [
    "peak_index",
    "peak_label",
    "x_index",
    "y_index",
    "x_position",
    "y_position",


    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",


    "fit_residual",
    "r_squared",


    "baseline_type",
    "baseline",
    "baseline_slope",
    "baseline_curvature",


    "detected_peak_position",
    "initial_fwhm",


    "fit_minimum",
    "fit_maximum",


    "fit_status",
]



def _csv_value(value):
    """Convert unavailable or non-finite values to blank CSV fields."""
    if value is None:
        return ""


    if isinstance(
        value,
        (float, np.floating),
    ) and not np.isfinite(value):
        return ""


    return value



def build_result_row(
    dataset,
    fit_result_map,
    fit_settings,
    row: int,
    column: int,
) -> dict:
    """Build one complete exported record for one spatial pixel."""
    return {
        "x_index": column,
        "y_index": row,


        "x_position": _csv_value(
            dataset.x_coordinates[
                row,
                column,
            ]
        ),


        "y_position": _csv_value(
            dataset.y_coordinates[
                row,
                column,
            ]
        ),


        "peak_position": _csv_value(
            fit_result_map.peak_position[
                row,
                column,
            ]
        ),


        "peak_amplitude": _csv_value(
            fit_result_map.peak_amplitude[
                row,
                column,
            ]
        ),


        "peak_intensity": _csv_value(
            fit_result_map.peak_intensity[
                row,
                column,
            ]
        ),


        "fwhm": _csv_value(
            fit_result_map.fwhm[
                row,
                column,
            ]
        ),


        "peak_area": _csv_value(
            fit_result_map.peak_area[
                row,
                column,
            ]
        ),


        "fit_residual": _csv_value(
            fit_result_map.fit_residual[
                row,
                column,
            ]
        ),


        "r_squared": _csv_value(
            fit_result_map.r_squared[
                row,
                column,
            ]
        ),


        "baseline_type": str(
            fit_settings.get(
                "baseline_type",
                "Unknown",
            )
        ),


        "baseline": _csv_value(
            fit_result_map.baseline[
                row,
                column,
            ]
        ),


        "baseline_slope": _csv_value(
            fit_result_map.baseline_slope[
                row,
                column,
            ]
        ),


        "baseline_curvature": _csv_value(
            fit_result_map.baseline_curvature[
                row,
                column,
            ]
        ),


        "detected_peak_position": _csv_value(
            fit_result_map.detected_peak_position[
                row,
                column,
            ]
        ),


        "initial_fwhm": _csv_value(
            fit_result_map.initial_fwhm[
                row,
                column,
            ]
        ),


        "fit_minimum": _csv_value(
            fit_result_map.fit_minimum[
                row,
                column,
            ]
        ),


        "fit_maximum": _csv_value(
            fit_result_map.fit_maximum[
                row,
                column,
            ]
        ),


        "fit_status": str(
            fit_result_map.fit_status[
                row,
                column,
            ]
        ),
    }



def build_multi_peak_result_row(
    dataset,
    fit_result_map,
    fit_settings,
    peak_index: int,
    peak_label: str,
    row: int,
    column: int,
) -> dict:
    """Build one exported record for one pixel and one selected peak."""
    result_row = build_result_row(
        dataset,
        fit_result_map,
        fit_settings,
        row,
        column,
    )


    return {
        "peak_index": peak_index,
        "peak_label": peak_label,
        **result_row,
    }



def export_complete_csv(
    output_path,
    application_dataset,
) -> Path:
    """Export metadata and one full fitted-parameter row per map pixel."""
    path = Path(output_path)


    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    dataset = (
        application_dataset
        .spectral_dataset
    )


    fit_map = (
        application_dataset
        .fit_result_map
    )


    fit_settings = dict(
        application_dataset.fit_settings
        or {}
    )


    metadata_lines = build_dataset_metadata(
        application_dataset
    )


    metadata_lines.extend(
        build_fit_metadata(
            fit_map,
            application_dataset.fit_model_name,
            fit_settings,
        )
    )


    metadata_lines.extend(
        build_column_descriptions(
            dataset.metadata
        )
    )


    try:
        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            for line in metadata_lines:
                handle.write(
                    f"{line}\n"
                )


            handle.write(
                "\n\n\n"
            )


            writer = csv.DictWriter(
                handle,
                fieldnames=COLUMNS,
                lineterminator="\n",
            )


            writer.writeheader()


            for row in range(
                dataset.metadata.size_y
            ):
                for column in range(
                    dataset.metadata.size_x
                ):
                    writer.writerow(
                        build_result_row(
                            dataset,
                            fit_map,
                            fit_settings,
                            row,
                            column,
                        )
                    )


    except OSError as exc:
        raise OSError(
            "Could not export CSV to "
            f"{path}"
        ) from exc


    return path



def export_multi_peak_csv(
    output_path,
    application_dataset,
) -> Path:
    """Export one fitted-parameter record for every pixel and approved peak."""
    path = Path(output_path)


    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    peak_result_maps = (
        application_dataset.peak_result_maps
    )


    if not peak_result_maps:
        raise ValueError(
            "No multi-peak fitting results are "
            "available for export."
        )


    dataset = (
        application_dataset
        .spectral_dataset
    )


    fit_settings = dict(
        application_dataset.fit_settings
        or {}
    )


    peak_labels = list(
        application_dataset.peak_labels
    )


    while len(peak_labels) < len(
        peak_result_maps
    ):
        peak_labels.append(
            f"Peak {len(peak_labels) + 1}"
        )


    try:
        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            handle.write(
                "# 2D Spectral Map Plotter multi-peak fitted-data export\n"
            )

            handle.write(
                "# One row contains the fitted results for one spatial pixel and one approved peak.\n"
            )

            handle.write(
                "\n\n\n"
            )


            writer = csv.DictWriter(
                handle,
                fieldnames=MULTI_PEAK_COLUMNS,
                lineterminator="\n",
            )


            writer.writeheader()


            for peak_index, fit_result_map in enumerate(
                peak_result_maps
            ):
                peak_label = peak_labels[
                    peak_index
                ]


                for row in range(
                    dataset.metadata.size_y
                ):
                    for column in range(
                        dataset.metadata.size_x
                    ):
                        writer.writerow(
                            build_multi_peak_result_row(
                                dataset,
                                fit_result_map,
                                fit_settings,
                                peak_index,
                                peak_label,
                                row,
                                column,
                            )
                        )


    except OSError as exc:
        raise OSError(
            "Could not export multi-peak CSV to "
            f"{path}"
        ) from exc


    return path