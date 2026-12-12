# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Colormap lists, search, custom palettes and normalization."""

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.colors import Normalize, to_rgba

from spectramap.visualization.colormap_manager import (
    apply_no_peak_color,
    create_custom_colormap,
    create_normalization,
    get_builtin_colormap,
    list_builtin_colormaps,
    search_colormaps,
)


class TestBuiltinLists:
    def test_the_categories(self):
        groups = list_builtin_colormaps()

        assert list(groups) == ["Perceptually uniform sequential", "Sequential", "Diverging", "Cyclic", "Qualitative", "Miscellaneous"]
        assert {"viridis", "plasma", "inferno", "magma", "cividis"} <= set(groups["Perceptually uniform sequential"])
        assert {"Blues", "gray", "hot"} <= set(groups["Sequential"])
        assert {"coolwarm", "RdBu", "seismic"} <= set(groups["Diverging"])
        assert {"twilight", "hsv"} <= set(groups["Cyclic"])
        assert {"tab10", "Set1", "Paired"} <= set(groups["Qualitative"])

    def test_every_map_is_listed_exactly_once_and_reversed_copies_are_left_out(self):
        groups = list_builtin_colormaps()
        listed = [name for names in groups.values() for name in names]

        assert len(listed) == len(set(listed))
        assert set(listed) == {name for name in mpl.colormaps if not name.endswith("_r")}
        assert all(names == sorted(names) for names in groups.values())

    def test_the_miscellaneous_group_holds_only_the_leftovers(self):
        groups = list_builtin_colormaps()
        assigned = {n for key, names in groups.items() if key != "Miscellaneous" for n in names}

        assert not assigned & set(groups["Miscellaneous"])
        assert "jet" in groups["Miscellaneous"] or "turbo" in groups["Miscellaneous"]


class TestSearch:
    def test_case_and_whitespace_are_ignored(self):
        assert "viridis" in search_colormaps("  ViRi ") and "viridis_r" in search_colormaps("viri")
        assert search_colormaps("VIRIDIS") == search_colormaps("viridis")

    def test_results_are_sorted_and_an_empty_query_lists_everything(self):
        found = search_colormaps("blue")

        assert found == sorted(found) and all("blue" in name.lower() for name in found)
        assert set(search_colormaps("")) == set(mpl.colormaps)

    def test_no_match(self):
        assert search_colormaps("no-such-map") == []


class TestBuiltinColormap:
    def test_lookup_and_reversal(self):
        normal, reversed_map = get_builtin_colormap("viridis"), get_builtin_colormap("viridis", reverse=True)

        assert normal.name == "viridis" and reversed_map.name == "viridis_r"
        assert reversed_map(0.0) == normal(1.0) and reversed_map(1.0) == normal(0.0)

    def test_unknown_names(self):
        with pytest.raises((ValueError, KeyError)):
            get_builtin_colormap("no-such-map")


class TestCustomColormap:
    def test_two_colours_run_from_one_to_the_other(self):
        cmap = create_custom_colormap(["red", "blue"])

        assert cmap(0.0) == pytest.approx(to_rgba("red")) and cmap(1.0) == pytest.approx(to_rgba("blue"))
        assert cmap(0.5)[:3] == pytest.approx((0.5, 0.0, 0.5), abs=0.01) and cmap.name == "custom_palette"

    def test_three_colours_with_a_movable_middle(self):
        cmap = create_custom_colormap(["red", "white", "blue"], [0.0, 0.25, 1.0])

        assert cmap(0.25)[:3] == pytest.approx((1.0, 1.0, 1.0), abs=0.02)
        assert cmap(0.0) == pytest.approx(to_rgba("red")) and cmap(1.0) == pytest.approx(to_rgba("blue"))

    def test_reversing_flips_the_palette(self):
        cmap = create_custom_colormap(["red", "blue"], reverse=True)

        assert cmap(0.0) == pytest.approx(to_rgba("blue")) and cmap(1.0) == pytest.approx(to_rgba("red"))
        assert cmap.name == "custom_palette_r"

    @pytest.mark.parametrize("colors", [["red"], ["red", "green", "blue", "black"], []])
    def test_two_or_three_colours_are_required(self, colors):
        with pytest.raises(ValueError, match="two or three colors"):
            create_custom_colormap(colors)

    def test_the_positions_are_checked(self):
        with pytest.raises(ValueError, match="same length"):
            create_custom_colormap(["red", "blue"], [0.0, 0.5, 1.0])
        with pytest.raises(ValueError, match="between 0 and 1"):
            create_custom_colormap(["red", "blue"], [-0.1, 1.0])
        with pytest.raises(ValueError, match="between 0 and 1"):
            create_custom_colormap(["red", "blue"], [0.0, 1.5])
        with pytest.raises(ValueError, match="strictly increasing"):
            create_custom_colormap(["red", "white", "blue"], [0.0, 0.5, 0.5])
        with pytest.raises(ValueError, match="strictly increasing"):
            create_custom_colormap(["red", "white", "blue"], [0.0, 0.8, 0.3])

    def test_positions_that_do_not_span_the_whole_range_still_give_a_usable_palette(self):
        cmap = create_custom_colormap(["red", "blue"], [0.2, 0.8])

        assert cmap(0.0) == pytest.approx(to_rgba("red")) and cmap(1.0) == pytest.approx(to_rgba("blue"))
        assert cmap(0.5)[:3] == pytest.approx((0.5, 0.0, 0.5), abs=0.01)


class TestNoPeakColourAndNormalization:
    def test_masked_values_get_the_chosen_colour_without_changing_the_original(self):
        base = get_builtin_colormap("viridis")

        coloured = apply_no_peak_color(base, "red")

        assert coloured(np.ma.masked) == (1.0, 0.0, 0.0, 1.0)
        assert base(np.ma.masked) == (0.0, 0.0, 0.0, 0.0) and coloured is not base
        assert coloured(0.3) == base(0.3)

    def test_the_normalization_maps_the_displayed_range_to_zero_one(self):
        norm = create_normalization("2", 10)

        assert isinstance(norm, Normalize) and (norm.vmin, norm.vmax) == (2.0, 10.0)
        assert norm(6.0) == pytest.approx(0.5)

    @pytest.mark.parametrize("low, high", [(1, 1), (5, 1), (np.nan, 1), (0, np.inf), (-np.inf, 0)])
    def test_invalid_limits(self, low, high):
        with pytest.raises(ValueError, match="Color limits"):
            create_normalization(low, high)
