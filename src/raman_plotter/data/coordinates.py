import numpy as np

from ..core.data_models import HeaderMetadata


def create_relative_coordinates(metadata: HeaderMetadata) -> tuple[np.ndarray, np.ndarray]:
    """Return X/Y coordinate grids from zero to the scan dimensions."""
    x = np.linspace(0.0, metadata.scan_width, metadata.size_x)
    y = np.linspace(0.0, metadata.scan_height, metadata.size_y)
    return np.meshgrid(x, y, indexing="xy")


def create_absolute_coordinates(metadata: HeaderMetadata) -> tuple[np.ndarray, np.ndarray]:
    """Return coordinate grids offset by the instrument scan origin."""
    x = np.linspace(metadata.scan_origin_x, metadata.scan_origin_x + metadata.scan_width, metadata.size_x)
    y = np.linspace(metadata.scan_origin_y, metadata.scan_origin_y + metadata.scan_height, metadata.size_y)
    return np.meshgrid(x, y, indexing="xy")


def calculate_plot_extent(metadata: HeaderMetadata) -> tuple[float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax) for relative-coordinate plotting."""
    return (0.0, metadata.scan_width, 0.0, metadata.scan_height)


def calculate_pixel_spacing(metadata: HeaderMetadata) -> tuple[float, float]:
    """Return physical spacing between adjacent coordinate samples."""
    return metadata.pixel_size_x, metadata.pixel_size_y