# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Shared application constants.

Names and values that older modules already import are kept unchanged.
New constants are added below them.
"""

# ---------------------------------------------------------------- application
APP_NAME = "SpectraMap"
WINDOW_TITLE_SELECTOR = "SpectraMap"
WINDOW_TITLE_1D = "SpectraMap - 1D Plotter"
WINDOW_TITLE_2D = "SpectraMap - 2D Plotter"

# --------------------------------------------------------------- image export
DPI_OPTIONS = (
    72,
    96,
    150,
    200,
    300,
    400,
    600,
    1200,
)

DEFAULT_DPI = 300

# (label shown to the user, file extension) for every supported image format.
IMAGE_FORMATS = (
    ("PNG", "png"),
    ("JPEG", "jpg"),
    ("TIFF", "tiff"),
    ("WebP", "webp"),
    ("PDF (vector)", "pdf"),
    ("SVG (vector)", "svg"),
    ("SVG compressed (vector)", "svgz"),
    ("EPS (vector)", "eps"),
    ("PostScript (vector)", "ps"),
)

DEFAULT_IMAGE_FORMAT = "png"

VECTOR_IMAGE_EXTENSIONS = frozenset(
    {"pdf", "svg", "svgz", "eps", "ps"}
)

# ------------------------------------------------------------------- fitting
DEFAULT_NO_PEAK_COLOR = "#D3D3D3"

FITTING_MODELS = (
    "Lorentzian",
    "Gaussian",
    "Pseudo-Voigt",
)

MAPPED_PROPERTIES = (
    "peak_position",
    "peak_amplitude",
    "peak_intensity",
    "fwhm",
    "peak_area",
    "fit_residual",
    "mixing",
    "mixing_error",
)
FIT_STATUSES = (
    "valid",
    "no_peak",
    "low_signal",
    "fit_failed",
    "invalid_parameters",
    "low_r_squared",
    "failed",
    "skipped",
    "calibration_unavailable",
)

FIT_STATUS_DESCRIPTIONS = {
    "valid": "Fit accepted",
    "no_peak": "No statistically supported peak or component",
    "low_signal": "Peak amplitude below the minimum",
    "fit_failed": "Fit window too small or fit did not converge",
    "invalid_parameters": "Fit gave non-physical parameters",
    "low_r_squared": "Fit converged but R\u00b2 is below the minimum",
    "failed": "Deconvolution fit did not converge",
    "skipped": "Excluded before fitting",
    "calibration_unavailable": "Calibration could not be applied",
}

FIT_INPUT_RAW = "raw"
FIT_INPUT_BASELINE_CORRECTED = "baseline_corrected"

BASELINE_FIT_MODES = (
    "None",
    "Constant",
    "Linear",
    "Quadratic",
)

BASELINE_CORRECTION_METHODS = (
    "Polynomial",
    "AsLS",
)

MAXIMUM_AUTO_PEAKS = 5


MAXIMUM_MANUAL_PEAKS = 8


PEAK_DIRECTIONS = (
    "Positive only",
    "Negative only",
    "Positive and negative",
)


DEFAULT_PEAK_DIRECTION = "Positive only"


COMPONENT_LABELING_TRACK = "track"
COMPONENT_LABELING_LEFT_TO_RIGHT = "left_to_right"


COMPONENT_LABELING_OPTIONS = (
    COMPONENT_LABELING_TRACK,
    COMPONENT_LABELING_LEFT_TO_RIGHT,
)
COMPONENT_LABELING_LEFT_TO_RIGHT = "left_to_right"

COMPONENT_LABELING_OPTIONS = (
    COMPONENT_LABELING_TRACK,
    COMPONENT_LABELING_LEFT_TO_RIGHT,
)

# ------------------------------------------------------------ 1D data import
DUPLICATE_X_ERROR = "error"
DUPLICATE_X_AVERAGE = "average"

# --------------------------------------------------------------- 2D heat map
DEFAULT_SELECTED_PROPERTY = "peak_position"

DEFAULT_SPATIAL_MODE = "micron_axes"

DEFAULT_PALETTE_SOURCE = "builtin"

DEFAULT_PALETTE_NAME = "viridis"

# ------------------------------------------------------------ overlay plots
OVERLAY_MODE_PIXELS = "pixels"
OVERLAY_MODE_LINE = "line"

OVERLAY_LEGEND_AUTO_OFF_COUNT = 10
OVERLAY_WARNING_COUNT = 100

OVERLAY_DEFAULT_COLORS = (
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#7F7F7F",
    "#BCBD22",
    "#17BECF",
)