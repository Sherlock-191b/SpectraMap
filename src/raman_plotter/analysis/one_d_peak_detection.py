import numpy as np
from scipy.signal import find_peaks
from scipy.signal import peak_widths

from ..core.one_d_data_models import (
    DetectedPeak,
)


def detect_peaks(
    x_values,
    y_values,
    minimum_height: float | None = None,
    minimum_distance: int | None = None,
    ignore_sharp_noise: bool = False,
) -> list[DetectedPeak]:
    """Detect local peak locations in generic 1D X-Y data."""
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

    if x.size < 3:
        raise ValueError(
            "At least three data points are required "
            "for peak detection."
        )

    if not np.all(
        np.isfinite(x)
    ):
        raise ValueError(
            "Peak detection requires finite X values."
        )

    if not np.all(
        np.isfinite(y)
    ):
        raise ValueError(
            "Peak detection requires finite Y values."
        )

    kwargs = {}

    if minimum_height is not None:
        height_value = float(
            minimum_height
        )

        if np.isfinite(
            height_value
        ):
            kwargs["height"] = height_value

    if minimum_distance is not None:
        distance_value = max(
            1,
            int(minimum_distance),
        )

        kwargs["distance"] = distance_value

    if ignore_sharp_noise:
        kwargs["width"] = 2

    indices, properties = find_peaks(
        y,
        **kwargs,
    )

    if indices.size == 0:
        return []

    width_values = peak_widths(
        y,
        indices,
        rel_height=0.5,
    )[0]

    peak_heights = properties.get(
        "peak_heights",
    )

    if peak_heights is None:
        peak_heights = y[
            indices
        ]

    peaks: list[DetectedPeak] = []

    for position, index in enumerate(
        indices
    ):
        estimated_fwhm = _width_samples_to_x_units(
            x,
            float(
                width_values[
                    position
                ]
            ),
        )

        peaks.append(
            DetectedPeak(
                index=int(index),
                x_position=float(
                    x[index]
                ),
                y_position=float(
                    y[index]
                ),
                prominence=None,
                estimated_fwhm=estimated_fwhm,
            )
        )

    return peaks


def _width_samples_to_x_units(
    x_values: np.ndarray,
    width_in_samples: float,
) -> float | None:
    """Convert approximate peak width from samples into X-axis units."""
    if x_values.size < 2:
        return None

    spacings = np.diff(
        x_values
    )

    finite_spacings = spacings[
        np.isfinite(
            spacings
        )
    ]

    if finite_spacings.size == 0:
        return None

    spacing = float(
        np.median(
            np.abs(
                finite_spacings
            )
        )
    )

    if not np.isfinite(
        spacing
    ):
        return None

    return float(
        width_in_samples
        * spacing
    )