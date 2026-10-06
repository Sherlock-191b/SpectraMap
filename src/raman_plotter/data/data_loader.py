from pathlib import Path
import numpy as np

from ..core.data_models import HeaderMetadata, SpectralDataset
from ..core.errors import DataShapeError
from .coordinates import create_relative_coordinates
from .data_validator import validate_dataset
from .header_parser import parse_header


def _load_numeric_column(file_path: str | Path) -> np.ndarray:
    """Load a numeric text file using common instrument encodings."""
    path = Path(file_path).expanduser()

    if not path.exists():
        raise DataShapeError(f"Data file does not exist:\n{path}")

    if not path.is_file():
        raise DataShapeError(f"Selected data path is not a file:\n{path}")

    encodings = [
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "cp1252",
        "latin-1",
    ]

    last_error = None

    for encoding in encodings:
        try:
            text = path.read_text(encoding=encoding)

            # Support whitespace-separated and comma-separated numbers.
            text = text.replace(",", " ")

            tokens = text.split()

            values = np.fromstring(
                text,
                sep=" ",
            )

            if values.size == 0:
                raise ValueError(
                    "No numeric values were found"
                )

            if values.size != len(tokens):
                raise ValueError(
                    "Could not parse every numeric value in "
                    f"{path.name}: parsed {values.size} values "
                    f"from {len(tokens)} tokens"
                )

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    "Non-finite numeric value found"
                )

            return values.astype(float)

        except (UnicodeDecodeError, OSError, ValueError) as error:
            last_error = error

    raise DataShapeError(
        f"Could not read numeric data file:\n{path}\n\n"
        f"Tried encodings: {', '.join(encodings)}"
    ) from last_error


def load_x_axis(file_path: str | Path) -> np.ndarray:
    """Load the one-dimensional spectral axis."""
    return _load_numeric_column(file_path)


def load_y_data(file_path: str | Path) -> np.ndarray:
    """Load the flattened intensity column."""
    return _load_numeric_column(file_path)


def reshape_y_data(y_values, metadata: HeaderMetadata, ordering: str = "spectrum_per_pixel") -> np.ndarray:
    """Reshape flat Y data to (size_y, size_x, size_graph).

    ``spectrum_per_pixel`` means each pixel contributes one complete spectrum
    before the next pixel is stored. ``spectral_point_per_scan`` means all
    pixels for one spectral point are stored before the next spectral point.
    """
    values = np.asarray(y_values, dtype=float).reshape(-1)
    expected = metadata.expected_y_values
    if values.size != expected:
        raise DataShapeError(f"Expected {expected} Y values, found {values.size}")
    if ordering == "spectrum_per_pixel":
        return values.reshape(metadata.size_y, metadata.size_x, metadata.size_graph)
    if ordering == "spectral_point_per_scan":
        return values.reshape(metadata.size_graph, metadata.size_y, metadata.size_x).transpose(1, 2, 0)
    raise ValueError(f"Unknown Y-data ordering: {ordering}")

def describe_spectrum_blocks(
    x_values,
    y_values,
    metadata: HeaderMetadata,
    ordering: str = "spectrum_per_pixel",
) -> list[dict[str, float | int | None]]:
    """Return diagnostic information for representative pixel spectra."""
    x_axis = np.asarray(
        x_values,
        dtype=float,
    ).reshape(-1)

    if x_axis.size != metadata.size_graph:
        raise DataShapeError(
            "Diagnostic X-axis length is "
            f"{x_axis.size}; expected "
            f"{metadata.size_graph}"
        )

    spectra = reshape_y_data(
        y_values,
        metadata,
        ordering,
    )

    sample_pixels = [
        (0, 0),
        (0, metadata.size_x - 1),
        (metadata.size_y - 1, 0),
        (
            metadata.size_y - 1,
            metadata.size_x - 1,
        ),
        (
            metadata.size_y // 2,
            metadata.size_x // 2,
        ),
    ]

    diagnostics = []

    for row, column in sample_pixels:
        spectrum = spectra[
            row,
            column,
            :,
        ]

        peak_index = int(
            np.argmax(spectrum)
        )

        if ordering == "spectrum_per_pixel":
            flat_start = (
                (row * metadata.size_x + column)
                * metadata.size_graph
            )

            flat_end = (
                flat_start
                + metadata.size_graph
                - 1
            )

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
                "peak_x": float(
                    x_axis[peak_index]
                ),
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
        raise DataShapeError("Dataset validation failed: " + "; ".join(report.errors))
    spectra = reshape_y_data(
        y_values,
        metadata,
        ordering,
    )

    expected_shape = (
        metadata.size_y,
        metadata.size_x,
        metadata.size_graph,
    )

    if spectra.shape != expected_shape:
        raise DataShapeError(
            "Reshaped spectral-data shape is "
            f"{spectra.shape}; expected "
            f"{expected_shape}"
        )

    diagnostics = describe_spectrum_blocks(
        x_values,
        y_values,
        metadata,
        ordering,
    )

    for item in diagnostics:
        if item["flat_start"] is None:
            flat_range = (
                "flat_values=non-contiguous"
            )
        else:
            flat_range = (
                f"flat_values={item['flat_start']}"
                f"..{item['flat_end']}"
            )

        print(
            "SPECTRUM BLOCK:",
            f"pixel=({item['row']}, "
            f"{item['column']})",
            flat_range,
            f"points={item['point_count']}",
            f"min={item['minimum']:.3f}",
            f"max={item['maximum']:.3f}",
            f"mean={item['mean']:.3f}",
            f"peak_index={item['peak_index']}",
            f"peak_x={item['peak_x']:.4f}",
        )

    x_coordinates, y_coordinates = (
        create_relative_coordinates(
            metadata
        )
    )
    return SpectralDataset(
        metadata=metadata,
        spectral_axis=x_values,
        spectra=spectra,
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        source_files={"header": str(header_path), "x": str(x_path), "y": str(y_path)},
    )