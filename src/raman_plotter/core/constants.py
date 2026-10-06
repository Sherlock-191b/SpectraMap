"""Shared application constants."""

DPI_OPTIONS = (
    150,
    300,
    600,
    1200,
)

DEFAULT_DPI = 300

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
)


FIT_STATUSES = (
    "valid",
    "no_peak",
    "low_signal",
    "fit_failed",
    "invalid_parameters",
)


DEFAULT_SELECTED_PROPERTY = "peak_position"

DEFAULT_SPATIAL_MODE = "micron_axes"

DEFAULT_PALETTE_SOURCE = "builtin"

DEFAULT_PALETTE_NAME = "viridis"