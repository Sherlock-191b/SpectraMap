# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Metadata lines written at the top of exported CSV files."""

from types import SimpleNamespace

import pytest

from spectramap.export.metadata_writer import build_column_descriptions, build_dataset_metadata, build_fit_metadata


def application_dataset():
    metadata = SimpleNamespace(
        size_x=20, size_y=10, size_graph=1024, scan_width=40.0, scan_height=20.0,
        scan_origin_x=1.5, scan_origin_y=-2.5, scan_origin_z=0.0, scan_unit="um",
        x_axis_unit="1/cm", data_unit="counts")
    return SimpleNamespace(spectral_dataset=SimpleNamespace(metadata=metadata))


class TestDatasetMetadata:
    def test_acquisition_lines(self):
        assert build_dataset_metadata(application_dataset()) == [
            "# 2D Spectral Map Plotter complete fitted-data export",
            "#",
            "# Acquisition metadata:",
            "# Scan size X: 20",
            "# Scan size Y: 10",
            "# Spectral points per spectrum: 1024",
            "# Scan width: 40.0 um",
            "# Scan height: 20.0 um",
            "# Scan origin X: 1.5",
            "# Scan origin Y: -2.5",
            "# Scan origin Z: 0.0",
            "# Scan unit: um",
            "# Spectral-axis unit: 1/cm",
            "# Intensity unit: counts",
        ]

    def test_every_line_is_a_comment(self):
        assert all(line.startswith("#") for line in build_dataset_metadata(application_dataset()))


class TestFitMetadata:
    def test_a_target_peak_fit(self):
        lines = build_fit_metadata(SimpleNamespace(), "Lorentzian", {
            "baseline_type": "Linear", "roi_minimum": 100.0, "roi_maximum": 200.123456789,
            "target_peak_position": 150.5, "local_window_multiplier": 2.5})

        assert lines == [
            "#",
            "# Fitting metadata:",
            "# Peak model: Lorentzian",
            "# Baseline model: Linear",
            "# Analysis ROI: 100 to 200.12346",
            "# Peak region: selected target peak near 150.5",
            "# Final fitting range: fitted peak center ± 2.5 × fitted FWHM, limited to the ROI",
            "# Fit quality metric: r_squared (coefficient of determination)",
        ]

    def test_defaults_without_settings(self):
        lines = build_fit_metadata(SimpleNamespace(), "Gaussian")

        assert "# Baseline model: Unknown" in lines
        assert "# Peak region: automatically detected dominant local peak" in lines
        assert "# Final fitting range: fitted peak center ± 3 × fitted FWHM, limited to the ROI" in lines
        assert not any("Analysis ROI" in line for line in lines)

    @pytest.mark.parametrize("settings", [{"roi_minimum": 1.0}, {"roi_maximum": 2.0}])
    def test_a_half_defined_roi_is_not_reported(self, settings):
        assert not any("Analysis ROI" in line for line in build_fit_metadata(SimpleNamespace(), "Gaussian", settings))

    def test_the_maps_own_baseline_mode_wins(self):
        lines = build_fit_metadata(SimpleNamespace(baseline_mode="Constant"), "Gaussian", {"baseline_type": "Linear"})

        assert "# Baseline model: Constant" in lines

    def test_a_deconvolution_lists_its_components(self):
        components = [SimpleNamespace(name="Peak A", model="Gaussian", center=520.123456789, fwhm=4.5),
                      SimpleNamespace(name="Peak B", model="Lorentzian", center=1000.0, fwhm=12.0)]
        result_map = SimpleNamespace(components=components, baseline_mode="Linear")

        lines = build_fit_metadata(result_map, "Deconvolution", {"target_peak_position": 1.0})

        assert "# Fitting method: simultaneous multi-component deconvolution over the ROI" in lines
        assert "# Component 1: Peak A, Gaussian, starting center 520.123, starting FWHM 4.5" in lines
        assert "# Component 2: Peak B, Lorentzian, starting center 1000, starting FWHM 12" in lines
        assert not any("Peak region" in line or "Final fitting range" in line for line in lines)
        assert lines[-1] == "# Fit quality metric: r_squared (coefficient of determination)"

    def test_an_empty_component_list_counts_as_a_single_peak_fit(self):
        lines = build_fit_metadata(SimpleNamespace(components=[]), "Gaussian")

        assert any("Peak region" in line for line in lines)

    def test_the_settings_are_not_modified(self):
        settings = {"baseline_type": "Linear"}

        build_fit_metadata(SimpleNamespace(), "Gaussian", settings)

        assert settings == {"baseline_type": "Linear"}


def test_the_column_description_is_two_comment_lines():
    lines = build_column_descriptions(None)

    assert lines[0] == "#" and len(lines) == 2 and lines[1].startswith("# Data table columns")
