# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Fill-under-peaks drawing and the view helpers of the shared plot settings."""

import dataclasses

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectramap.gui.fill_style import (
    FILL_MODES,
    VIEW_COMPONENTS,
    VIEW_FIT,
    VIEW_MODES,
    VIEW_ORIGINAL,
    FillSettings,
    _baseline_array,
    draw_peak_fill,
    shows_components,
    shows_fit,
)

X = np.linspace(0.0, 10.0, 11)
COMPONENTS = [np.ones(11), 2.0 * np.ones(11)]
COLORS = ["#111111", "#222222"]
TOTAL = 3.0 * np.ones(11)


@pytest.fixture
def axes():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


def settings(mode, view=VIEW_COMPONENTS, opacity=0.4):
    return FillSettings(mode=mode, opacity=opacity, view=view)


def draw(axes, mode, view=VIEW_COMPONENTS, opacity=0.4, **overrides):
    options = dict(baseline=None, components=COMPONENTS, colors=COLORS, total_curve=TOTAL)
    options.update(overrides)

    return draw_peak_fill(
        axes, X, options["baseline"], options["components"], options["colors"],
        total_curve=options["total_curve"], settings=settings(mode, view, opacity),
        **{key: value for key, value in options.items() if key == "zorder"},
    )


class TestViewHelpers:
    @pytest.mark.parametrize("view, fit, components", [
        (VIEW_ORIGINAL, False, False),
        (VIEW_FIT, True, False),
        (VIEW_COMPONENTS, True, True),
        ("anything else", False, False),
    ])
    def test_what_each_view_shows(self, view, fit, components):
        assert shows_fit(view) is fit and shows_components(view) is components

    def test_the_available_choices_and_their_order(self):
        assert VIEW_MODES == (VIEW_ORIGINAL, VIEW_FIT, VIEW_COMPONENTS)
        assert FILL_MODES == ("Off", "Components", "Total fit", "Both")

    def test_default_settings_are_frozen(self):
        defaults = FillSettings()

        assert (defaults.mode, defaults.opacity, defaults.view) == ("Off", 0.25, VIEW_ORIGINAL)

        with pytest.raises(dataclasses.FrozenInstanceError):
            defaults.mode = "Both"


class TestBaselineArray:
    def test_no_baseline_means_zero(self):
        assert _baseline_array(None, X).tolist() == [0.0] * 11

    @pytest.mark.parametrize("baseline", [2.5, np.array(2.5)])
    def test_a_single_number_applies_everywhere(self, baseline):
        assert _baseline_array(baseline, X).tolist() == [2.5] * 11

    def test_a_matching_array_is_used_flattened(self):
        assert _baseline_array(np.arange(11.0).reshape(11, 1), X).tolist() == list(np.arange(11.0))

    def test_a_wrong_length_falls_back_to_zero(self):
        assert _baseline_array(np.ones(5), X).tolist() == [0.0] * 11


class TestDrawPeakFill:
    def test_nothing_is_drawn_without_settings_or_when_off(self, axes):
        assert draw_peak_fill(axes, X, None, COMPONENTS, COLORS, total_curve=TOTAL) == []
        assert draw(axes, "Off") == []

    @pytest.mark.parametrize("mode", ["Components", "Total fit", "Both"])
    def test_the_original_data_view_has_no_fill(self, axes, mode):
        assert draw(axes, mode, view=VIEW_ORIGINAL) == []

    @pytest.mark.parametrize("mode", ["Components", "Total fit", "Both"])
    def test_a_fit_only_view_fills_just_the_total(self, axes, mode):
        artists = draw(axes, mode, view=VIEW_FIT)

        assert len(artists) == 1 and artists[0].get_alpha() == pytest.approx(0.4)

    def test_a_fit_only_view_without_a_total_curve_has_nothing_to_fill(self, axes):
        assert draw(axes, "Total fit", view=VIEW_FIT, total_curve=None) == []

    def test_components_are_filled_one_by_one_above_the_total(self, axes):
        artists = draw(axes, "Components")

        assert len(artists) == 2
        assert [a.get_alpha() for a in artists] == [pytest.approx(0.4)] * 2
        assert [a.get_zorder() for a in artists] == [pytest.approx(1.3)] * 2

    def test_the_total_fit_alone_uses_the_full_opacity(self, axes):
        artists = draw(axes, "Total fit")

        assert len(artists) == 1
        assert artists[0].get_alpha() == pytest.approx(0.4) and artists[0].get_zorder() == pytest.approx(1.2)

    def test_both_shades_the_total_lightly_under_the_components(self, axes):
        artists = draw(axes, "Both")

        assert [a.get_alpha() for a in artists] == pytest.approx([0.24, 0.4, 0.4])
        assert [a.get_zorder() for a in artists] == pytest.approx([1.2, 1.3, 1.3])

    def test_the_layer_order_follows_the_zorder_argument(self, axes):
        artists = draw(axes, "Both", zorder=5.0)

        assert [a.get_zorder() for a in artists] == pytest.approx([5.0, 5.1, 5.1])

    @pytest.mark.parametrize("opacity, expected", [(3.0, 1.0), (-1.0, 0.0)])
    def test_the_opacity_is_limited_to_the_valid_range(self, axes, opacity, expected):
        assert draw(axes, "Total fit", opacity=opacity)[0].get_alpha() == pytest.approx(expected)

    def test_curves_of_the_wrong_length_or_missing_are_skipped(self, axes):
        components = [None, np.ones(5), np.ones(11)]

        artists = draw(axes, "Components", components=components, colors=["a", "b", "c"], total_curve=np.ones(5))

        assert len(artists) == 1

    def test_a_total_curve_of_the_wrong_length_is_skipped(self, axes):
        assert draw(axes, "Total fit", total_curve=np.ones(5)) == []

    def test_components_without_a_colour_are_not_drawn(self, axes):
        assert len(draw(axes, "Components", colors=["#111111"])) == 1

    def test_the_fill_lies_between_the_baseline_and_the_baseline_plus_the_peak(self, axes):
        artist = draw(axes, "Components", baseline=5.0, components=[np.ones(11)], colors=["#111111"])[0]

        heights = np.concatenate([path.vertices[:, 1] for path in artist.get_paths()])

        assert heights.min() == pytest.approx(5.0) and heights.max() == pytest.approx(6.0)

    def test_non_finite_values_do_not_break_the_drawing(self, axes):
        total = TOTAL.copy()
        total[3] = np.nan

        assert len(draw(axes, "Total fit", total_curve=total)) == 1
