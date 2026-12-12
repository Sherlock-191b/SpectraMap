# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from pathlib import Path

import numpy as np

from ..core.errors import DataShapeError
from ..core.two_d_models import HeaderMetadata, SpectralDataset
from .coordinates import create_relative_coordinates
from .data_validator import validate_dataset
from .header_parser import parse_header
from .text_io import parse_numbers, read_text_file


def _load_numeric_column(file_path: str | Path) -> np.ndarray:
    """Load a text file of numbers separated by spaces, tabs, or commas."""
    path = Path(file_path).expanduser()

    text = read_text_file(path, DataShapeError, "data file")

    try:
        return parse_numbers(text)
    except ValueError as error:
        raise DataShapeError(
            f"Could not read numbers from:\n{path}\n\n{error}"
        ) from error


def load_x_axis(file_path: str | Path) -> np.ndarray:
    """Load the one-dimensional spectral axis."""
    return _load_numeric_column(file_path)


def load_y_data(file_path: str | Path) -> np.ndarray:
    """Load the flattened intensity column."""
    return _load_numeric_column(file_path)


def reshape_y_data(
    y_values,
    metadata: HeaderMetadata,
    ordering: str = "spectrum_per_pixel",
) -> np.ndarray:
    """Reshape flat Y data to (size_y, size_x, size_graph).

    ``spectrum_per_pixel`` means each pixel contributes one complete spectrum
    before the next pixel is stored. ``spectral_point_per_scan`` means all
    pixels for one spectral point are stored before the next spectral point.
    """
    values = np.asarray(y_values, dtype=float).reshape(-1)
    expected = metadata.expected_y_values

    if values.size != expected:
        raise DataShapeError(
            f"Expected {expected} Y values, found {values.size}"
        )

    if ordering == "spectrum_per_pixel":
        return values.reshape(
            metadata.size_y, metadata.size_x, metadata.size_graph
        )

    if ordering == "spectral_point_per_scan":
        return values.reshape(
            metadata.size_graph, metadata.size_y, metadata.size_x
        ).transpose(1, 2, 0)

    raise ValueError(f"Unknown Y-data ordering: {ordering}")


def describe_spectrum_blocks(
    x_values,
    spectra,
    metadata,
    ordering="spectrum_per_pixel",
) -> list[dict[str, float | int | None]]:
    """Return diagnostic information for representative pixel spectra."""
    x_axis = np.asarray(x_values, dtype=float).reshape(-1)

    if x_axis.size != metadata.size_graph:
        raise DataShapeError(
            f"Diagnostic X-axis length is {x_axis.size}; "
            f"expected {metadata.size_graph}"
        )

    sample_pixels = [
        (0, 0),
        (0, metadata.size_x - 1),
        (metadata.size_y - 1, 0),
        (metadata.size_y - 1, metadata.size_x - 1),
        (metadata.size_y // 2, metadata.size_x // 2),
    ]

    diagnostics = []

    for row, column in sample_pixels:
        spectrum = spectra[row, column, :]

        peak_index = int(np.argmax(spectrum))

        if ordering == "spectrum_per_pixel":
            flat_start = (row * metadata.size_x + column) * metadata.size_graph
            flat_end = flat_start + metadata.size_graph - 1
        else:
            flat_start = None
            flat_end = None

        diagnostics.append(
            {
                "row": row,
                "column": column,
                "flat_start": flat_start,
                "flat_end": flat_end,
                "point_count": int(spectrum.size),
                "minimum": float(np.min(spectrum)),
                "maximum": float(np.max(spectrum)),
                "mean": float(np.mean(spectrum)),
                "peak_index": peak_index,
                "peak_x": float(x_axis[peak_index]),
            }
        )

    return diagnostics


def load_complete_dataset(
    header_path: str | Path,
    x_path: str | Path,
    y_path: str | Path,
    ordering: str = "spectrum_per_pixel",
) -> SpectralDataset:
    """Load, validate, reshape, and package the complete raw dataset."""
    metadata = parse_header(header_path)
    x_values = load_x_axis(x_path)
    y_values = load_y_data(y_path)

    report = validate_dataset(metadata, x_values, y_values)

    if not report.is_valid:
        raise DataShapeError(
            "The dataset cannot be used:\n- " + "\n- ".join(report.errors)
        )

    spectra = reshape_y_data(y_values, metadata, ordering)

    expected_shape = (
        metadata.size_y,
        metadata.size_x,
        metadata.size_graph,
    )

    if spectra.shape != expected_shape:
        raise DataShapeError(
            f"Reshaped spectral-data shape is {spectra.shape}; "
            f"expected {expected_shape}"
        )

    x_coordinates, y_coordinates = create_relative_coordinates(metadata)

    return SpectralDataset(
        metadata=metadata,
        spectral_axis=x_values,
        spectra=spectra,
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        source_files={
            "header": str(header_path),
            "x": str(x_path),
            "y": str(y_path),
        },
    )