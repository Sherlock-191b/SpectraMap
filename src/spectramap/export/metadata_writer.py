# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from collections.abc import Mapping


def build_dataset_metadata(
    application_dataset,
) -> list[str]:
    """Return concise publication-ready scan metadata."""
    dataset = (
        application_dataset
        .spectral_dataset
    )

    metadata = dataset.metadata

    return [
        "# 2D Spectral Map Plotter complete fitted-data export",
        "#",
        "# Acquisition metadata:",
        f"# Scan size X: {metadata.size_x}",
        f"# Scan size Y: {metadata.size_y}",
        (
            "# Spectral points per spectrum: "
            f"{metadata.size_graph}"
        ),
        (
            f"# Scan width: {metadata.scan_width} "
            f"{metadata.scan_unit}"
        ),
        (
            f"# Scan height: {metadata.scan_height} "
            f"{metadata.scan_unit}"
        ),
        (
            f"# Scan origin X: "
            f"{metadata.scan_origin_x}"
        ),
        (
            f"# Scan origin Y: "
            f"{metadata.scan_origin_y}"
        ),
        (
            f"# Scan origin Z: "
            f"{metadata.scan_origin_z}"
        ),
        f"# Scan unit: {metadata.scan_unit}",
        (
            "# Spectral-axis unit: "
            f"{metadata.x_axis_unit}"
        ),
        (
            f"# Intensity unit: "
            f"{metadata.data_unit}"
        ),
    ]


def build_fit_metadata(
    fit_result_map,
    model_name: str,
    fit_settings: Mapping | None = None,
) -> list[str]:
    """Return concise publication-ready fitting metadata."""
    settings = dict(
        fit_settings or {}
    )

    baseline_type = settings.get(
        "baseline_type",
        "Unknown",
    )

    local_multiplier = settings.get(
        "local_window_multiplier",
        3.0,
    )

    baseline_type = (
        getattr(fit_result_map, "baseline_mode", None)
        or baseline_type
    )

    lines = [
        "#",
        "# Fitting metadata:",
        f"# Peak model: {model_name}",
        f"# Baseline model: {baseline_type}",
    ]

    roi_minimum = settings.get("roi_minimum")
    roi_maximum = settings.get("roi_maximum")

    if roi_minimum is not None and roi_maximum is not None:
        lines.append(
            f"# Analysis ROI: {float(roi_minimum):.8g} "
            f"to {float(roi_maximum):.8g}"
        )

    components = getattr(fit_result_map, "components", None)

    if components:
        lines.append(
            "# Fitting method: simultaneous multi-component "
            "deconvolution over the ROI"
        )

        for index, component in enumerate(components, start=1):
            lines.append(
                f"# Component {index}: {component.name}, "
                f"{component.model}, starting center "
                f"{component.center:.6g}, starting FWHM "
                f"{component.fwhm:.6g}"
            )
    else:
        target = settings.get("target_peak_position")

        if target is not None:
            lines.append(
                "# Peak region: selected target peak near "
                f"{float(target):.6g}"
            )
        else:
            lines.append(
                "# Peak region: automatically detected "
                "dominant local peak"
            )

        lines.append(
            "# Final fitting range: fitted peak center "
            f"± {local_multiplier:g} × fitted FWHM, "
            "limited to the ROI"
        )

    lines.append(
        "# Fit quality metric: r_squared "
        "(coefficient of determination)"
    )

    return lines


def build_column_descriptions(
    metadata,
) -> list[str]:
    """Return one concise metadata line before the CSV table."""
    return [
        "#",
        (
            "# Data table columns are listed in the "
            "CSV header below; units follow the "
            "acquisition metadata above."
        ),
    ]