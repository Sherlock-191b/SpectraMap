# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np


def list_builtin_colormaps() -> dict[str, list[str]]:
    """Return all available Matplotlib colormaps grouped by category."""
    names = sorted(
        name for name in mpl.colormaps
        if not name.endswith("_r")
    )

    perceptually_uniform = [
        name for name in names
        if name in {
            "viridis",
            "plasma",
            "inferno",
            "magma",
            "cividis",
        }
    ]

    sequential = [
        name for name in names
        if name not in perceptually_uniform
        and name in {
            "Greys",
            "Purples",
            "Blues",
            "Greens",
            "Oranges",
            "Reds",
            "YlOrBr",
            "YlOrRd",
            "OrRd",
            "PuRd",
            "RdPu",
            "BuPu",
            "GnBu",
            "PuBu",
            "YlGnBu",
            "PuBuGn",
            "BuGn",
            "YlGn",
            "binary",
            "gist_yarg",
            "gist_gray",
            "gray",
            "bone",
            "pink",
            "spring",
            "summer",
            "autumn",
            "winter",
            "cool",
            "Wistia",
            "hot",
            "afmhot",
            "gist_heat",
            "copper",
        }
    ]

    diverging = [
        name for name in names
        if name in {
            "PiYG",
            "PRGn",
            "BrBG",
            "PuOr",
            "RdGy",
            "RdBu",
            "RdYlBu",
            "Spectral",
            "RdYlGn",
            "coolwarm",
            "bwr",
            "seismic",
        }
    ]

    cyclic = [
        name for name in names
        if name in {
            "twilight",
            "twilight_shifted",
            "hsv",
        }
    ]

    qualitative = [
        name for name in names
        if name in {
            "Pastel1",
            "Pastel2",
            "Paired",
            "Accent",
            "Dark2",
            "Set1",
            "Set2",
            "Set3",
            "tab10",
            "tab20",
            "tab20b",
            "tab20c",
        }
    ]

    assigned = set(
        perceptually_uniform
        + sequential
        + diverging
        + cyclic
        + qualitative
    )

    miscellaneous = [
        name for name in names
        if name not in assigned
    ]

    return {
        "Perceptually uniform sequential": sorted(perceptually_uniform),
        "Sequential": sorted(sequential),
        "Diverging": sorted(diverging),
        "Cyclic": sorted(cyclic),
        "Qualitative": sorted(qualitative),
        "Miscellaneous": sorted(miscellaneous),
    }


def search_colormaps(search_text: str) -> list[str]:
    """Return built-in colormap names containing the search text."""
    query = search_text.strip().lower()
    return sorted(name for name in mpl.colormaps if query in name.lower())


def get_builtin_colormap(name: str, reverse: bool = False):
    """Return a Matplotlib colormap, optionally reversed."""
    cmap = mpl.colormaps.get_cmap(name)
    return cmap.reversed() if reverse else cmap


def create_custom_colormap(
    colors,
    positions=None,
    reverse=False,
):
    """Create a two- or three-color interpolated palette."""
    if len(colors) not in (2, 3):
        raise ValueError(
            "Custom palettes must contain two or three colors"
        )

    if positions is None:
        positions = np.linspace(
            0.0,
            1.0,
            len(colors),
        )

    positions = [float(position) for position in positions]

    if len(positions) != len(colors):
        raise ValueError(
            "Positions must have the same length as colors"
        )

    if any(
        position < 0.0 or position > 1.0
        for position in positions
    ):
        raise ValueError(
            "Color positions must lie between 0 and 1"
        )

    if any(
        first >= second
        for first, second in zip(
            positions,
            positions[1:],
        )
    ):
        raise ValueError(
            "Color positions must be strictly increasing"
        )

    stops = list(zip(positions, colors))

    if positions[0] > 0.0:
        stops.insert(0, (0.0, colors[0]))

    if positions[-1] < 1.0:
        stops.append((1.0, colors[-1]))

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom_palette",
        stops,
        N=256,
    )

    if reverse:
        cmap = cmap.reversed("custom_palette_r")

    return cmap

def apply_no_peak_color(colormap, color: str):
    """Return a copy of a colormap using color for masked/no-peak values."""
    return colormap.with_extremes(
        bad=mcolors.to_rgba(color, 1.0)
    )


def create_normalization(minimum: float, maximum: float):
    """Create a normalization object for the displayed numerical range."""
    minimum, maximum = float(minimum), float(maximum)
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
        raise ValueError("Color limits must be finite and minimum must be less than maximum")
    return mcolors.Normalize(vmin=minimum, vmax=maximum)