# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Overlay plot style: curve preparation and drawing."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectramap.visualization.overlay_style import (
    FONT_CANDIDATES,
    LEGEND_LOCATIONS,
    LINE_STYLES,
    MARKER_STYLES,
    NORMALIZATIONS,
    NORMALIZED_Y_LABEL,
    PLOT_TYPES,
    X_LABEL_PRESETS,
    Y_LABEL_PRESETS,
    OverlayStyle,
    _apply_limits,
    available_font_families,
    draw_overlay,
    parse_optional_float,
    prepared_curves,
)


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


def entry(index=0, color="red", label=None):
    return SimpleNamespace(row=0, column=index, color=color, label=label or f"S{index}")


X = np.linspace(0.0, 10.0, 11)


class TestConstants:
    def test_option_lists(self):
        assert PLOT_TYPES == ("Line", "Scatter", "Line + Scatter")
        assert NORMALIZATIONS == ("None", "Maximum = 1", "Min-Max (0 to 1)")
        assert LINE_STYLES["Solid"] == "-" and LINE_STYLES["Dash-dot"] == "-."
        assert set(MARKER_STYLES.values()) == {"o", "s", "^", "D", "x", "+", "."}
        assert NORMALIZED_Y_LABEL in Y_LABEL_PRESETS and X_LABEL_PRESETS[-1] == "X" and Y_LABEL_PRESETS[-1] == "Y"

    @pytest.mark.parametrize("location", LEGEND_LOCATIONS)
    def test_every_legend_location_is_valid(self, axes, location):
        axes.plot([0, 1], [0, 1], label="a")

        assert axes.legend(loc=location) is not None

    def test_font_list_starts_with_the_default_and_only_names_candidates(self):
        families = available_font_families()

        assert families[0] == "Default" and set(families[1:]) <= set(FONT_CANDIDATES)

    def test_defaults(self):
        style = OverlayStyle()

        assert (style.plot_type, style.line_style, style.marker, style.normalization, style.offset) == ("Line", "Solid", "Circle", "None", 0.0)
        assert style.legend_visible and style.legend_location == "best" and not style.fill_under and not style.invert_x
        assert (style.x_min, style.x_max, style.y_min, style.y_max) == (None, None, None, None)


class TestParseOptionalFloat:
    @pytest.mark.parametrize("text, expected", [("1.5", 1.5), (" 2 ", 2.0), ("1e3", 1000.0), ("-0.25", -0.25), (3, 3.0), (2.5, 2.5)])
    def test_numbers(self, text, expected):
        assert parse_optional_float(text) == expected

    @pytest.mark.parametrize("text", ["", "   ", "abc", "nan", "inf", "-inf", None, "1,5"])
    def test_everything_else_is_none(self, text):
        assert parse_optional_float(text) is None


class TestPreparedCurves:
    def provider(self, data):
        return lambda row, column: (X, data[column])

    def run(self, data, **style):
        entries = [entry(i) for i in range(len(data))]
        return prepared_curves(entries, self.provider(data), OverlayStyle(**style))

    def test_without_normalization_the_data_is_unchanged(self):
        data = [np.arange(11.0), np.arange(11.0) * 2.0]

        curves = self.run(data)

        assert [c[0].label for c in curves] == ["S0", "S1"] and curves[1][1].tolist() == X.tolist()
        assert curves[1][2].tolist() == data[1].tolist()

    def test_the_input_arrays_are_never_modified(self):
        data = [np.arange(11.0) + 5.0]

        self.run(data, normalization="Maximum = 1", offset=2.0)

        assert data[0].tolist() == (np.arange(11.0) + 5.0).tolist()

    def test_maximum_normalization_keeps_the_sign_of_the_largest_value(self):
        curves = self.run([np.array([1.0, -4.0, 2.0]), np.array([0.5, 1.0, 0.25])], normalization="Maximum = 1")

        assert curves[0][2].tolist() == [0.25, -1.0, 0.5] and curves[1][2].tolist() == [0.5, 1.0, 0.25]

    def test_min_max_normalization(self):
        curves = self.run([np.array([2.0, 4.0, 6.0])], normalization="Min-Max (0 to 1)")

        assert curves[0][2].tolist() == [0.0, 0.5, 1.0]

    @pytest.mark.parametrize("normalization", ["Maximum = 1", "Min-Max (0 to 1)"])
    def test_flat_or_empty_spectra_are_left_alone(self, normalization):
        flat = self.run([np.zeros(4), np.full(4, 3.0)], normalization=normalization)

        assert flat[0][2].tolist() == [0.0] * 4
        assert flat[1][2].tolist() == ([1.0] * 4 if normalization == "Maximum = 1" else [3.0] * 4)

    def test_non_finite_points_are_ignored_when_scaling(self):
        curve = self.run([np.array([1.0, np.nan, 3.0, np.inf])], normalization="Min-Max (0 to 1)")[0][2]

        assert curve[0] == 0.0 and curve[2] == 1.0 and np.isnan(curve[1]) and np.isinf(curve[3])

    def test_an_all_nan_spectrum_passes_through(self):
        curves = self.run([np.full(3, np.nan)], normalization="Maximum = 1", offset=1.0)

        assert np.isnan(curves[0][2]).all()

    def test_the_offset_is_a_multiple_of_the_tallest_spectrum(self):
        data = [np.array([0.0, 10.0]), np.array([0.0, 4.0]), np.array([0.0, 2.0])]

        curves = self.run(data, offset=0.5)

        assert curves[0][2].tolist() == [0.0, 10.0]
        assert curves[1][2].tolist() == [5.0, 9.0] and curves[2][2].tolist() == [10.0, 12.0]

    def test_the_offset_uses_the_normalized_height(self):
        curves = self.run([np.array([0.0, 100.0]), np.array([0.0, 1.0])], normalization="Maximum = 1", offset=1.0)

        assert curves[1][2].tolist() == [1.0, 2.0]

    def test_no_entries(self):
        assert prepared_curves([], lambda r, c: (X, X), OverlayStyle(offset=1.0)) == []

    def test_the_spectrum_provider_gets_the_row_and_column(self):
        seen = []
        item = SimpleNamespace(row=3, column=7, color="red", label="p")

        prepared_curves([item], lambda row, column: seen.append((row, column)) or (X, X), OverlayStyle())

        assert seen == [(3, 7)]


class TestLimits:
    @pytest.fixture
    def data_axes(self, axes):
        axes.plot([0.0, 10.0], [0.0, 100.0])
        return axes

    def test_nothing_changes_without_limits(self, data_axes):
        before = data_axes.get_xlim(), data_axes.get_ylim()

        _apply_limits(data_axes, OverlayStyle())

        assert (data_axes.get_xlim(), data_axes.get_ylim()) == before

    def test_one_sided_limits_keep_the_other_end(self, data_axes):
        high = data_axes.get_xlim()[1]

        _apply_limits(data_axes, OverlayStyle(x_min=2.0))

        assert data_axes.get_xlim() == (2.0, high)

    def test_swapped_limits_are_sorted(self, data_axes):
        _apply_limits(data_axes, OverlayStyle(x_min=8.0, x_max=2.0, y_min=50.0, y_max=10.0))

        assert data_axes.get_xlim() == (2.0, 8.0) and data_axes.get_ylim() == (10.0, 50.0)

    def test_equal_limits_are_ignored(self, data_axes):
        before = data_axes.get_xlim(), data_axes.get_ylim()

        _apply_limits(data_axes, OverlayStyle(x_min=3.0, x_max=3.0, y_min=5.0, y_max=5.0))

        assert (data_axes.get_xlim(), data_axes.get_ylim()) == before

    def test_inverting_the_x_axis(self, data_axes):
        _apply_limits(data_axes, OverlayStyle(invert_x=True))
        assert data_axes.get_xlim()[0] > data_axes.get_xlim()[1]

    def test_inverting_together_with_limits(self, data_axes):
        _apply_limits(data_axes, OverlayStyle(invert_x=True, x_min=2.0, x_max=8.0))

        assert data_axes.get_xlim() == (8.0, 2.0)


class TestDrawing:
    def curves(self, count=2):
        return [(entry(i, color=("red", "blue", "green")[i]), X, X * (i + 1)) for i in range(count)]

    def test_each_curve_is_drawn_with_its_own_colour_and_label(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(line_width=2.5, alpha=0.7, marker_size=6.0))

        assert [(l.get_color(), l.get_label()) for l in axes.lines] == [("red", "S0"), ("blue", "S1")]
        assert all(l.get_linewidth() == 2.5 and l.get_alpha() == 0.7 for l in axes.lines)

    @pytest.mark.parametrize("plot_type, line, marker", [("Line", "-", "None"), ("Scatter", "None", "o"), ("Line + Scatter", "-", "o")])
    def test_plot_types(self, axes, plot_type, line, marker):
        draw_overlay(axes, self.curves(1), OverlayStyle(plot_type=plot_type))

        assert axes.lines[0].get_linestyle() == line and axes.lines[0].get_marker() == marker

    def test_line_and_marker_names_are_translated(self, axes):
        draw_overlay(axes, self.curves(1), OverlayStyle(plot_type="Line + Scatter", line_style="Dashed", marker="Diamond", marker_size=7.0))

        line = axes.lines[0]
        assert line.get_linestyle() == "--" and line.get_marker() == "D" and line.get_markersize() == 7.0

    def test_unknown_names_fall_back_to_a_solid_line_and_circles(self, axes):
        draw_overlay(axes, self.curves(1), OverlayStyle(plot_type="Line + Scatter", line_style="Wavy", marker="Star"))

        assert axes.lines[0].get_linestyle() == "-" and axes.lines[0].get_marker() == "o"

    def test_titles_labels_and_fonts(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(
            title="Overlay", title_size=16, title_bold=False, title_color="#ff0000", x_label="Shift", y_label="Counts",
            label_size=13, label_bold=True))

        assert axes.get_title() == "Overlay" and axes.title.get_fontsize() == 16 and axes.title.get_fontweight() == "normal"
        assert axes.title.get_color() == "#ff0000"
        assert (axes.get_xlabel(), axes.get_ylabel()) == ("Shift", "Counts")
        assert axes.xaxis.label.get_fontsize() == 13 and axes.xaxis.label.get_fontweight() == "bold"

    def test_a_chosen_font_family_is_applied_and_default_leaves_it_alone(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(font_family="DejaVu Serif", title="T"))
        assert axes.title.get_fontfamily() == ["DejaVu Serif"] and axes.get_legend().get_texts()[0].get_fontfamily() == ["DejaVu Serif"]

        draw_overlay(axes, self.curves(), OverlayStyle(font_family="Default", title="T"))
        assert axes.title.get_fontfamily() != ["DejaVu Serif"]

    def test_ticks(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(tick_size=8, tick_bold=True, tick_direction="in", frame_color="#00ff00"))

        params = axes.xaxis.get_tick_params()
        assert params["labelsize"] == 8 and params["direction"] == "in" and params["color"] == "#00ff00"
        assert axes.get_xticklabels()[0].get_fontweight() == "bold"

    def test_the_y_ticks_can_be_hidden(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(show_y_ticks=False))

        params = axes.yaxis.get_tick_params()
        assert params["left"] is False and params["labelleft"] is False

    @pytest.mark.parametrize("visible", [True, False])
    def test_the_grid(self, axes, visible):
        draw_overlay(axes, self.curves(), OverlayStyle(grid_visible=visible))

        assert axes.xaxis.get_gridlines()[0].get_visible() is visible

    def test_the_frame_and_background(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(frame_width=2.0, frame_color="#0000ff", background_color="#eeeeee"))

        assert all(s.get_visible() and s.get_linewidth() == 2.0 and s.get_edgecolor()[:3] == (0.0, 0.0, 1.0) for s in axes.spines.values())
        assert axes.get_facecolor()[:3] == pytest.approx((238 / 255,) * 3) and axes.figure.get_facecolor()[:3] == pytest.approx((238 / 255,) * 3)

    def test_a_zero_frame_width_hides_the_frame(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(frame_width=0.0))

        assert not any(s.get_visible() for s in axes.spines.values())

    def test_the_legend(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(legend_size=7, legend_frame=False))

        legend = axes.get_legend()
        assert [t.get_text() for t in legend.get_texts()] == ["S0", "S1"]
        assert legend.get_texts()[0].get_fontsize() == 7 and legend.get_frame_on() is False

    def test_the_legend_can_be_hidden(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(legend_visible=False))

        assert axes.get_legend() is None

    def test_fill_under_the_curves(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(fill_under=True, fill_opacity=0.4))
        filled = len(axes.collections)
        draw_overlay(axes, self.curves(), OverlayStyle(fill_under=False))

        assert filled == 2 and len(axes.collections) == 0

    def test_a_curve_without_finite_points_is_not_filled(self, axes):
        draw_overlay(axes, [(entry(0), X, np.full(X.size, np.nan))], OverlayStyle(fill_under=True))

        assert len(axes.collections) == 0

    def test_limits_are_applied(self, axes):
        draw_overlay(axes, self.curves(), OverlayStyle(x_min=2.0, x_max=6.0, invert_x=True))

        assert axes.get_xlim() == (6.0, 2.0)

    def test_drawing_again_replaces_the_previous_content(self, axes):
        draw_overlay(axes, self.curves(2), OverlayStyle())
        draw_overlay(axes, self.curves(1), OverlayStyle())

        assert len(axes.lines) == 1

    def test_without_curves_a_notice_is_shown_and_there_is_no_legend(self, axes):
        draw_overlay(axes, [], OverlayStyle(title="Empty"))

        assert [t.get_text() for t in axes.texts] == ["No spectra to show"] and axes.get_legend() is None
        assert axes.get_title() == "Empty"
