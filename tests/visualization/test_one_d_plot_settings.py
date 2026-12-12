# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Display settings of the 1D plot and their validation."""

import numpy as np
import pytest

from spectramap.visualization.one_d_plot_settings import (
    VALID_PLOT_TYPES,
    OneDPlotSettings,
    default_one_d_plot_settings,
    validate_color,
    validate_plot_type,
)


class TestDefaults:
    def test_default_values(self):
        settings = OneDPlotSettings()

        assert (settings.plot_type, settings.title, settings.x_label, settings.y_label) == ("Line", "", "X", "Y")
        assert (settings.line_color, settings.line_width, settings.marker_color, settings.marker_size) == ("black", 1.5, "black", 4.0)
        assert settings.grid_visible is False and settings.legend_visible is True
        assert all(getattr(settings, name) for name in (
            "raw_visible", "baseline_visible", "corrected_visible", "peaks_visible", "fit_visible",
            "components_visible", "residual_visible", "roi_visible"))

    def test_the_factory_returns_independent_objects(self):
        first, second = default_one_d_plot_settings(), default_one_d_plot_settings()
        first.title = "changed"

        assert second.title == "" and first is not second


class TestValidation:
    @pytest.mark.parametrize("plot_type", sorted(VALID_PLOT_TYPES))
    def test_supported_plot_types(self, plot_type):
        assert validate_plot_type(f"  {plot_type} ") == plot_type
        assert OneDPlotSettings(plot_type=plot_type).plot_type == plot_type

    @pytest.mark.parametrize("plot_type", ["line", "Bar", "", "Line+Scatter", None])
    def test_unsupported_plot_types(self, plot_type):
        with pytest.raises(ValueError, match="Plot type must be one of"):
            validate_plot_type(plot_type)
        with pytest.raises(ValueError):
            OneDPlotSettings(plot_type=plot_type)

    @pytest.mark.parametrize("color", ["red", "#ff8800", "C3", "tab:blue", "0.5", " black "])
    def test_valid_colours_are_returned_trimmed(self, color):
        assert validate_color(color) == color.strip()

    @pytest.mark.parametrize("color", ["", "   ", "not-a-colour", "#12", "300"])
    def test_invalid_colours(self, color):
        with pytest.raises(ValueError):
            validate_color(color)

    def test_colours_are_checked_on_creation(self):
        with pytest.raises(ValueError, match="Invalid Matplotlib color"):
            OneDPlotSettings(line_color="nonsense")
        with pytest.raises(ValueError, match="Color cannot be empty"):
            OneDPlotSettings(marker_color="")

    def test_colours_must_be_given_as_text(self):
        with pytest.raises(ValueError):
            validate_color((1.0, 0.0, 0.0))

    def test_sizes_are_converted_to_numbers(self):
        settings = OneDPlotSettings(line_width="2", marker_size=3)

        assert settings.line_width == 2.0 and settings.marker_size == 3.0
        assert isinstance(settings.line_width, float) and isinstance(settings.marker_size, float)

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_non_finite_sizes(self, value):
        with pytest.raises(ValueError, match="Line width must be finite"):
            OneDPlotSettings(line_width=value)
        with pytest.raises(ValueError, match="Marker size must be finite"):
            OneDPlotSettings(marker_size=value)

    @pytest.mark.parametrize("value", [0, -1.0])
    def test_non_positive_sizes(self, value):
        with pytest.raises(ValueError, match="Line width must be positive"):
            OneDPlotSettings(line_width=value)
        with pytest.raises(ValueError, match="Marker size must be positive"):
            OneDPlotSettings(marker_size=value)
