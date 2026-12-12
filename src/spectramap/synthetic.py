# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Synthetic spectral maps with known truth, for tests, validation and demos.

The maps imitate a Raman scan of a flake of a transition-metal dichalcogenide
on a silicon substrate: an E2g-like and an A1g-like peak inside the flake,
the silicon line everywhere, a smooth fluorescence-like baseline, noise, and
a smooth per-pixel drift of the spectral axis. The true parameters are
returned next to the data so that an analysis can be checked against them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core.two_d_models import HeaderMetadata, SpectralDataset
from .data.coordinates import create_relative_coordinates

SILICON_POSITION = 520.7


def lorentzian(axis, center, fwhm, height):
    """Lorentzian line with the given full width at half maximum and height."""
    half = 0.5 * np.asarray(fwhm, dtype=float)

    return height * half**2 / ((axis - center) ** 2 + half**2)


@dataclass
class SyntheticMap:
    """A generated map, the true parameters behind it, and how it was made."""

    dataset: SpectralDataset
    truth: dict
    parameters: dict


def make_tmd_map(
    size_x: int = 10,
    size_y: int = 8,
    *,
    points: int = 521,
    axis_range: tuple[float, float] = (300.0, 560.0),
    e2g_position: float = 384.5,
    a1g_position: float = 404.5,
    position_variation: float = 1.5,
    e2g_height: float = 400.0,
    a1g_height: float = 600.0,
    fwhm: float = 5.5,
    silicon_position: float = SILICON_POSITION,
    silicon_height: float = 3000.0,
    silicon_fwhm: float = 4.0,
    drift_amplitude: float = 1.0,
    noise: float = 3.0,
    baseline: float = 50.0,
    baseline_slope: float = 0.05,
    pixel_size: float = 1.0,
    seed: int = 0,
) -> SyntheticMap:
    """Generate a Raman map of a flake on silicon with known parameters.

    Positions are in cm-1. drift_amplitude is the scale of the axis drift in
    cm-1: every peak of a pixel, silicon included, appears shifted by that
    pixel's drift. truth holds the unshifted ("true") parameters, the drift,
    and the Boolean flake mask.
    """
    if size_x < 2 or size_y < 2:
        raise ValueError("The map must be at least 2 by 2 pixels.")

    if points < 50:
        raise ValueError("At least 50 spectral points are required.")

    if not axis_range[1] > axis_range[0]:
        raise ValueError("The spectral range must increase.")

    if fwhm <= 0 or silicon_fwhm <= 0:
        raise ValueError("Peak widths must be positive.")

    if noise < 0:
        raise ValueError("The noise level cannot be negative.")

    rng = np.random.default_rng(seed)

    axis = np.linspace(axis_range[0], axis_range[1], points)
    columns, rows = np.meshgrid(
        np.linspace(0.0, 1.0, size_x), np.linspace(0.0, 1.0, size_y)
    )

    flake = ((columns - 0.5) / 0.5) ** 2 + ((rows - 0.5) / 0.47) ** 2 <= 1.0
    flake_weight = flake.astype(float)

    e2g_true = e2g_position + 0.5 * position_variation * (columns - 0.5)
    a1g_true = a1g_position + position_variation * (rows - 0.5)
    width = fwhm * (1.0 + 0.1 * (rows - 0.5))
    scale = 0.8 + 0.4 * columns
    drift = drift_amplitude * (
        columns - 0.5 + 0.5 * (rows - 0.5) + 0.1 * rng.standard_normal(columns.shape)
    )

    axis3 = axis[np.newaxis, np.newaxis, :]

    def line(center, line_width, height):
        return lorentzian(
            axis3,
            np.asarray(center)[..., np.newaxis],
            np.asarray(line_width)[..., np.newaxis],
            np.asarray(height)[..., np.newaxis],
        )

    silicon_apparent = silicon_position + drift
    e2g_heights = e2g_height * scale * flake_weight
    a1g_heights = a1g_height * scale * flake_weight

    spectra = (
        baseline
        + baseline_slope * (axis3 - axis[0])
        + line(silicon_apparent, silicon_fwhm, silicon_height * (1.0 - 0.1 * flake_weight))
        + line(e2g_true + drift, width, e2g_heights)
        + line(a1g_true + drift, width, a1g_heights)
    )

    if noise > 0:
        spectra = spectra + rng.normal(0.0, noise, spectra.shape)

    metadata = HeaderMetadata(
        size_x=size_x,
        size_y=size_y,
        size_graph=points,
        scan_width=size_x * pixel_size,
        scan_height=size_y * pixel_size,
        scan_origin_x=0.0,
        scan_origin_y=0.0,
        scan_origin_z=0.0,
        scan_unit="um",
        x_axis_unit="1/cm",
        data_unit="counts",
    )

    x_coordinates, y_coordinates = create_relative_coordinates(metadata)

    dataset = SpectralDataset(
        metadata=metadata,
        spectral_axis=axis,
        spectra=spectra,
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        source_files={},
    )

    truth = {
        "flake": flake,
        "e2g_position": e2g_true,
        "a1g_position": a1g_true,
        "separation": a1g_true - e2g_true,
        "e2g_height": e2g_heights,
        "a1g_height": a1g_heights,
        "fwhm": width,
        "drift": drift,
        "silicon_apparent_position": silicon_apparent,
    }

    parameters = {
        "size_x": size_x,
        "size_y": size_y,
        "points": points,
        "axis_range": list(axis_range),
        "e2g_position": e2g_position,
        "a1g_position": a1g_position,
        "position_variation": position_variation,
        "e2g_height": e2g_height,
        "a1g_height": a1g_height,
        "fwhm": fwhm,
        "silicon_position": silicon_position,
        "silicon_height": silicon_height,
        "silicon_fwhm": silicon_fwhm,
        "drift_amplitude": drift_amplitude,
        "noise": noise,
        "baseline": baseline,
        "baseline_slope": baseline_slope,
        "pixel_size": pixel_size,
        "seed": seed,
    }

    return SyntheticMap(dataset=dataset, truth=truth, parameters=parameters)


def write_map_files(
    synthetic_map: SyntheticMap,
    directory,
    stem: str = "synthetic_map",
) -> dict[str, Path]:
    """Write the map as header, X-axis and Y-data files the application reads."""
    dataset = synthetic_map.dataset
    metadata = dataset.metadata
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    paths = {
        "header": folder / f"{stem}_header.txt",
        "x": folder / f"{stem}_x.txt",
        "y": folder / f"{stem}_y.txt",
    }

    header_lines = [
        "# Synthetic map generated by SpectraMap",
        "[Header]",
        f"SizeX = {metadata.size_x}",
        f"SizeY = {metadata.size_y}",
        f"SizeGraph = {metadata.size_graph}",
        f"ScanUnit = {metadata.scan_unit}",
        f"ScanWidth = {metadata.scan_width}",
        f"ScanHeight = {metadata.scan_height}",
        f"ScanOriginX = {metadata.scan_origin_x}",
        f"ScanOriginY = {metadata.scan_origin_y}",
        f"ScanOriginZ = {metadata.scan_origin_z}",
        f"XAxisUnit = {metadata.x_axis_unit}",
        f"DataUnit = {metadata.data_unit}",
        "",
    ]

    paths["header"].write_text("\n".join(header_lines), encoding="utf-8")
    np.savetxt(paths["x"], dataset.spectral_axis, fmt="%.10g")
    np.savetxt(paths["y"], np.asarray(dataset.spectra).reshape(-1), fmt="%.8g")

    return paths
