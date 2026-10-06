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

    return [
        "#",
        "# Fitting metadata:",
        f"# Peak model: {model_name}",
        f"# Baseline model: {baseline_type}",
        (
            "# Peak region: automatically detected "
            "dominant local peak"
        ),
        (
            "# Final fitting range: fitted peak center "
            f"± {local_multiplier:g} × fitted FWHM"
        ),
        (
            "# Fit quality metric: r_squared "
            "(coefficient of determination)"
        ),
    ]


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