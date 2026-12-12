# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heat-map renderer helpers: result selection, masks, colour limits and palettes."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from spectramap.visualization.heatmap_renderer import (
    _annotation_color,
    _get_colormap,
    calculate_color_limits,
    create_no_peak_mask,
    draw_outer_frame,
    get_parameter_array,
    get_selected_fit_result_map,
    get_user_mask,
)


class FakeMap:
    def __init__(self, label="map", properties=None, error=None, shape=(2, 3), statuses=None):
        self.label = label
        self.peak_position = np.arange(float(shape[0] * shape[1])).reshape(shape)
        self.fit_status = np.full(shape, "valid", dtype=object) if statuses is None else statuses
        self._properties = properties or {}
        self._error = error

    def get_property(self, name):
        if self._error is not None:
            raise self._error
        return self._properties[name]


def application(**values):
    base = dict(fit_result_map=FakeMap("single"), peak_result_maps=None, masked_pixels=None)
    base.update(values)
    return SimpleNamespace(**base)


def color_settings(**overrides):
    values = dict(automatic_range=True, minimum=None, maximum=None, palette_source="builtin", palette_name="viridis",
                  reverse=False, custom_colors=["red", "blue"], middle_color_position=0.5, no_peak_color="#808080")
    values.update(overrides)
    return SimpleNamespace(color=SimpleNamespace(**values))


class TestParameterArray:
    def test_the_requested_property_is_returned_as_floats(self):
        fit_map = FakeMap(properties={"fwhm": [[1, 2, 3], [4, 5, 6]]})

        values = get_parameter_array(fit_map, "fwhm")

        assert values.dtype == float and values.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

    @pytest.mark.parametrize("error", [AttributeError("x"), KeyError("x"), ValueError("x")])
    def test_a_missing_property_gives_an_all_nan_array_of_the_map_shape(self, error):
        values = get_parameter_array(FakeMap(error=error, shape=(2, 3)), "mixing")

        assert values.shape == (2, 3) and np.isnan(values).all()

    def test_other_errors_are_not_hidden(self):
        with pytest.raises(TypeError):
            get_parameter_array(FakeMap(error=TypeError("bug")), "fwhm")


class TestSelectedMap:
    def maps(self):
        return [FakeMap("first"), FakeMap("second"), FakeMap("third")]

    def test_the_single_result_is_used_without_peak_maps(self):
        for empty in (None, []):
            chosen = get_selected_fit_result_map(application(peak_result_maps=empty), SimpleNamespace(selected_peak_index=2))

            assert chosen.label == "single"

    @pytest.mark.parametrize("index, label", [(0, "first"), (1, "second"), (2, "third"), (-3, "first"), (7, "third")])
    def test_the_index_is_clamped_to_the_available_peaks(self, index, label):
        chosen = get_selected_fit_result_map(application(peak_result_maps=self.maps()), SimpleNamespace(selected_peak_index=index))

        assert chosen.label == label


class TestMasks:
    def test_the_user_mask(self):
        assert get_user_mask(application(masked_pixels=None)) is None
        assert get_user_mask(SimpleNamespace()) is None

        mask = get_user_mask(application(masked_pixels=[[1, 0], [0, 2]]))

        assert mask.dtype == bool and mask.tolist() == [[True, False], [False, True]]

    @pytest.mark.parametrize("bad", [[1, 0, 1], np.zeros((2, 2, 2)), True])
    def test_a_mask_that_is_not_two_dimensional_is_ignored(self, bad):
        assert get_user_mask(application(masked_pixels=bad)) is None

    def test_only_valid_fits_are_displayable(self):
        statuses = np.array([["valid", "fit_failed", "valid"], [None, "no_peak", "valid"]], dtype=object)

        mask = create_no_peak_mask(FakeMap(statuses=statuses))

        assert mask.tolist() == [[False, True, False], [True, True, False]]

    def test_the_user_mask_is_added(self):
        user = np.array([[True, False, False], [False, False, True]])

        mask = create_no_peak_mask(FakeMap(), user)

        assert mask.tolist() == [[True, False, False], [False, False, True]]
        assert create_no_peak_mask(FakeMap()).any() == False


class TestColorLimits:
    def test_automatic_limits_use_the_finite_values(self):
        values = np.array([[2.0, np.nan, 8.0], [np.inf, -np.inf, 5.0]])

        assert calculate_color_limits(values, color_settings()) == (2.0, 8.0)

    def test_manual_limits(self):
        settings = color_settings(automatic_range=False, minimum=1, maximum="9")

        assert calculate_color_limits(np.array([2.0, 3.0]), settings) == (1.0, 9.0)

    def test_swapped_manual_limits_are_put_in_order(self):
        settings = color_settings(automatic_range=False, minimum=9.0, maximum=1.0)

        assert calculate_color_limits(np.array([2.0]), settings) == (1.0, 9.0)

    @pytest.mark.parametrize("low, high", [(None, 5.0), (1.0, None), (None, None)])
    def test_incomplete_manual_limits(self, low, high):
        with pytest.raises(ValueError, match="Manual color limits require"):
            calculate_color_limits(np.array([1.0, 2.0]), color_settings(automatic_range=False, minimum=low, maximum=high))

    @pytest.mark.parametrize("value, low, high", [(5.0, 4.95, 5.05), (-200.0, -202.0, -198.0), (0.0, -1e-12, 1e-12)])
    def test_a_flat_map_gets_a_small_range(self, value, low, high):
        limits = calculate_color_limits(np.full((2, 2), value), color_settings())

        assert limits == pytest.approx((low, high), abs=1e-12) and limits[0] < limits[1]

    def test_equal_manual_limits_are_padded_too(self):
        limits = calculate_color_limits(np.array([1.0]), color_settings(automatic_range=False, minimum=10.0, maximum=10.0))

        assert limits == pytest.approx((9.9, 10.1))

    @pytest.mark.parametrize("values", [np.full((2, 2), np.nan), np.array([np.inf, -np.inf]), np.array([])])
    def test_no_finite_values(self, values):
        with pytest.raises(ValueError, match="No finite values"):
            calculate_color_limits(values, color_settings())

    def test_manual_limits_still_need_some_finite_data(self):
        settings = color_settings(automatic_range=False, minimum=0.0, maximum=1.0)

        with pytest.raises(ValueError, match="No finite values"):
            calculate_color_limits(np.full(3, np.nan), settings)


class TestColormap:
    def test_a_builtin_palette_and_its_reversal(self):
        normal = _get_colormap(color_settings(palette_name="viridis"))
        reversed_map = _get_colormap(color_settings(palette_name="viridis", reverse=True))

        assert normal(0.0)[:3] == pytest.approx(to_rgba("#440154")[:3], abs=0.01)
        assert reversed_map(0.0) == pytest.approx(normal(1.0))

    def test_the_no_peak_colour_is_used_for_masked_values(self):
        cmap = _get_colormap(color_settings(no_peak_color="#ff0000"))

        assert cmap(np.ma.masked) == (1.0, 0.0, 0.0, 1.0)

    def test_two_colour_custom_palettes(self):
        cmap = _get_colormap(color_settings(palette_source="custom", custom_colors=["red", "blue"]))

        assert cmap(0.0) == pytest.approx(to_rgba("red")) and cmap(1.0) == pytest.approx(to_rgba("blue"))

    def test_three_colour_palettes_use_the_middle_position(self):
        cmap = _get_colormap(color_settings(palette_source="custom", custom_colors=["red", "white", "blue"], middle_color_position=0.25))

        assert cmap(0.25)[:3] == pytest.approx((1.0, 1.0, 1.0), abs=0.02)
        assert cmap(0.0) == pytest.approx(to_rgba("red")) and cmap(1.0) == pytest.approx(to_rgba("blue"))

    def test_custom_palettes_can_be_reversed(self):
        cmap = _get_colormap(color_settings(palette_source="custom", custom_colors=["red", "blue"], reverse=True))

        assert cmap(0.0) == pytest.approx(to_rgba("blue")) and cmap(1.0) == pytest.approx(to_rgba("red"))

    @pytest.mark.parametrize("colors", [["red"], ["a", "b", "c", "d"], []])
    def test_a_custom_palette_needs_two_or_three_colours(self, colors):
        with pytest.raises(ValueError, match="two or three colors"):
            _get_colormap(color_settings(palette_source="custom", custom_colors=colors))


class TestFrameAndAnnotationColour:
    def test_the_frame_style_is_applied_to_every_side(self):
        figure, axes = plt.subplots()
        try:
            draw_outer_frame(axes, SimpleNamespace(visible=True, color="red", width=3.0, style="--", opacity=0.5))

            for spine in axes.spines.values():
                assert spine.get_visible() and spine.get_linewidth() == 3.0 and spine.get_linestyle() == "--"
                assert spine.get_alpha() == 0.5 and spine.get_edgecolor()[:3] == (1.0, 0.0, 0.0)

            draw_outer_frame(axes, SimpleNamespace(visible=False, color="red", width=1.0, style="-", opacity=1.0))
            assert not any(spine.get_visible() for spine in axes.spines.values())
        finally:
            plt.close(figure)

    @pytest.mark.parametrize("value, expected", [(0.0, "white"), (4.0, "white"), (5.0, "black"), (10.0, "black")])
    def test_automatic_text_is_light_on_dark_cells(self, value, expected):
        assert _annotation_color(value, 0.0, 10.0, SimpleNamespace(text_color_mode="automatic", text_color="red")) == expected

    def test_a_chosen_colour_is_always_used(self):
        assert _annotation_color(1.0, 0.0, 10.0, SimpleNamespace(text_color_mode="custom", text_color="purple")) == "purple"
