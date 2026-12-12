# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from ..core.one_d_data_models import (
    DetectedPeak,
    OneDAnalysisState,
    OneDDataset,
)


def export_one_d_csv(
    output_path: str | Path,
    dataset: OneDDataset,
    analysis_state: OneDAnalysisState | None = None,
) -> Path:
    """Export raw X-Y data and available derived 1D results to CSV."""
    if dataset is None:
        raise ValueError(
            "A dataset is required for CSV export."
        )

    path = Path(
        output_path
    )

    if path.suffix.lower() != ".csv":
        path = path.with_suffix(
            ".csv"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    x_values = np.asarray(
        dataset.x_values,
        dtype=float,
    ).reshape(-1)

    y_values = np.asarray(
        dataset.y_values,
        dtype=float,
    ).reshape(-1)

    if x_values.size != y_values.size:
        raise ValueError(
            "Dataset X and Y values have "
            "different lengths."
        )

    columns: list[
        tuple[str, np.ndarray]
    ] = [
        (
            dataset.x_label or "X",
            x_values,
        ),
        (
            dataset.y_label or "Y",
            y_values,
        ),
    ]

    if (
        analysis_state is not None
        and analysis_state.baseline_result
        is not None
    ):
        baseline_result = (
            analysis_state.baseline_result
        )

        baseline_values = (
            baseline_result.baseline_values
        )

        corrected_values = (
            baseline_result.corrected_values
        )

        if (
            baseline_values is not None
            and baseline_values.size
            == dataset.point_count
        ):
            columns.append(
                (
                    "Estimated Baseline",
                    np.asarray(
                        baseline_values,
                        dtype=float,
                    ),
                )
            )

        if (
            corrected_values is not None
            and corrected_values.size
            == dataset.point_count
        ):
            columns.append(
                (
                    "Baseline Corrected",
                    np.asarray(
                        corrected_values,
                        dtype=float,
                    ),
                )
            )

    if (
        analysis_state is not None
        and analysis_state.fit_result
        is not None
    ):
        fit_result = (
            analysis_state.fit_result
        )

        total_fit = (
            fit_result.total_fitted_curve
        )

        residual = fit_result.residual

        if (
            total_fit is not None
            and total_fit.size
            == dataset.point_count
        ):
            columns.append(
                (
                    "Total Fit",
                    np.asarray(
                        total_fit,
                        dtype=float,
                    ),
                )
            )

        if (
            residual is not None
            and residual.size
            == dataset.point_count
        ):
            columns.append(
                (
                    "Residual",
                    np.asarray(
                        residual,
                        dtype=float,
                    ),
                )
            )

        for number, component in enumerate(
            fit_result.component_curves,
            start=1,
        ):
            if component.size != dataset.point_count:
                continue

            columns.append(
                (
                    f"Peak Component {number}",
                    np.asarray(
                        component,
                        dtype=float,
                    ),
                )
            )

    header = [
        name
        for name, _ in columns
    ]

    arrays = [
        values
        for _, values in columns
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        for line in _metadata_lines(
            dataset,
            analysis_state,
            header,
        ):
            handle.write(
                line + "\n"
            )

        writer = csv.writer(
            handle
        )

        writer.writerow(
            header
        )

        for row_values in zip(
            *arrays
        ):
            writer.writerow(
                row_values
            )

    return path

def _metadata_lines(
    dataset: OneDDataset,
    analysis_state: OneDAnalysisState | None,
    column_names: list[str],
) -> list[str]:
    """Build '# key: value' header lines describing the export."""
    x_min, x_max = dataset.x_range

    entries = [
        ("Application", "SpectraMap"),
        (
            "Exported",
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        ),
        ("Dataset", dataset.dataset_name),
        ("Points", dataset.point_count),
        ("X label", dataset.x_label or "X"),
        ("Y label", dataset.y_label or "Y"),
        ("X range", f"{x_min:.8g} to {x_max:.8g}"),
    ]

    if analysis_state is not None:
        roi = analysis_state.roi

        if roi is not None and roi.active:
            entries.append(
                (
                    "ROI",
                    f"{roi.start:.8g} to {roi.end:.8g}",
                )
            )

        if analysis_state.baseline_result is not None:
            entries.append(
                ("Baseline correction", "applied")
            )

        if analysis_state.fit_result is not None:
            entries.append(
                (
                    "Fitted peaks",
                    len(
                        analysis_state.fit_result.component_curves
                    ),
                )
            )

    entries.append(
        ("Columns", ", ".join(column_names))
    )

    return [
        f"# {key}: "
        f"{str(value).replace(chr(10), ' ')}"
        for key, value in entries
    ]

def export_detected_peaks_csv(
    output_path: str | Path,
    peaks: list[DetectedPeak],
    dataset: OneDDataset | None = None,
) -> Path:
    """Export detected peak coordinates and properties as CSV."""
    path = Path(
        output_path
    )

    if path.suffix.lower() != ".csv":
        path = path.with_suffix(
            ".csv"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        column_names = [
            "Peak",
            "Index",
            "X Position",
            "Y Position",
            "Prominence",
            "Estimated FWHM",
        ]

        if dataset is not None:
            for line in _metadata_lines(
                dataset,
                None,
                column_names,
            ):
                handle.write(
                    line + "\n"
                )

            handle.write(
                f"# Detected peaks: {len(peaks)}\n"
            )

        writer = csv.writer(
            handle
        )

        writer.writerow(
            [
                "Peak",
                "Index",
                "X Position",
                "Y Position",
                "Prominence",
                "Estimated FWHM",
            ]
        )

        for number, peak in enumerate(
            peaks,
            start=1,
        ):
            writer.writerow(
                [
                    number,
                    peak.index,
                    peak.x_position,
                    peak.y_position,
                    peak.prominence,
                    peak.estimated_fwhm,
                ]
            )

    return path