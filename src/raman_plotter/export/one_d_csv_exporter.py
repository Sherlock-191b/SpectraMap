import csv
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

def export_detected_peaks_csv(
    output_path: str | Path,
    peaks: list[DetectedPeak],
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