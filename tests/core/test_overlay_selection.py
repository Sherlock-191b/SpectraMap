# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Pixel selection model behind the overlay plots."""

import pytest

from spectramap.core.constants import (
    OVERLAY_DEFAULT_COLORS,
    OVERLAY_LEGEND_AUTO_OFF_COUNT,
    OVERLAY_MODE_LINE,
    OVERLAY_MODE_PIXELS,
    OVERLAY_WARNING_COUNT,
)
from spectramap.core.overlay_selection import (
    OverlayEntry,
    OverlaySelection,
    default_colors,
    pixels_along_line,
)


def pixels(count):
    return [(0, index, float(index), 0.0) for index in range(count)]


class TestPixelsAlongLine:
    def test_horizontal_line(self):
        assert pixels_along_line((0, 0), (0, 3), 1, 4) == [(0, 0), (0, 1), (0, 2), (0, 3)]

    def test_order_follows_the_drag_direction(self):
        assert pixels_along_line((0, 3), (0, 0), 1, 4) == [(0, 3), (0, 2), (0, 1), (0, 0)]

    def test_diagonal_line(self):
        assert pixels_along_line((0, 0), (2, 2), 3, 3) == [(0, 0), (1, 1), (2, 2)]

    def test_single_point(self):
        assert pixels_along_line((1, 1), (1, 1), 3, 3) == [(1, 1)]

    def test_cells_outside_the_grid_are_dropped(self):
        assert pixels_along_line((0, -2), (0, 2), 1, 5) == [(0, 0), (0, 1), (0, 2)]

    def test_line_entirely_outside_gives_nothing(self):
        assert pixels_along_line((10, 10), (12, 12), 3, 3) == []

    def test_a_point_between_two_cells_rounds_up(self):
        assert pixels_along_line((0, 0.5), (0, 0.5), 1, 3) == [(0, 1)]

    def test_steep_line_has_one_cell_per_step_and_no_repeats(self):
        cells = pixels_along_line((0, 0), (2, 6), 3, 7)

        assert len(cells) == 7
        assert len(set(cells)) == 7
        assert cells[0] == (0, 0) and cells[-1] == (2, 6)
        assert [column for _, column in cells] == list(range(7))


class TestDefaultColors:
    def test_zero_colours(self):
        assert default_colors(0) == []

    def test_small_counts_use_the_fixed_palette_in_order(self):
        assert default_colors(3) == list(OVERLAY_DEFAULT_COLORS[:3])

    def test_the_whole_palette(self):
        assert default_colors(len(OVERLAY_DEFAULT_COLORS)) == list(OVERLAY_DEFAULT_COLORS)

    def test_larger_counts_switch_to_a_distinct_gradient(self):
        count = len(OVERLAY_DEFAULT_COLORS) + 15

        colors = default_colors(count)

        assert len(colors) == count
        assert len(set(colors)) == count
        assert all(color.startswith("#") for color in colors)


def test_default_label_names_the_pixel():
    assert OverlayEntry(2, 5, 1.0, 2.0).default_label == "Row 2, Col 5"


class TestToggleAndDefaults:
    def test_toggle_adds_then_removes(self):
        selection = OverlaySelection()

        assert selection.toggle_pixel(1, 2, 0.5, 0.5) is True
        assert selection.count == 1
        assert selection.toggle_pixel(1, 2, 0.5, 0.5) is False
        assert selection.count == 0

    def test_new_entries_get_palette_colours_and_default_names(self):
        selection = OverlaySelection()
        selection.toggle_pixel(0, 0, 0.0, 0.0)
        selection.toggle_pixel(0, 1, 1.0, 0.0)

        assert [entry.color for entry in selection.entries] == list(OVERLAY_DEFAULT_COLORS[:2])
        assert [entry.label for entry in selection.entries] == ["Row 0, Col 0", "Row 0, Col 1"]

    def test_removing_an_entry_recolours_the_rest(self):
        selection = OverlaySelection()

        for column in range(3):
            selection.toggle_pixel(0, column, float(column), 0.0)

        selection.toggle_pixel(0, 0, 0.0, 0.0)

        assert selection.pixel_list() == [(0, 1), (0, 2)]
        assert [entry.color for entry in selection.entries] == list(OVERLAY_DEFAULT_COLORS[:2])

    def test_index_of(self):
        selection = OverlaySelection()
        selection.toggle_pixel(3, 4, 0.0, 0.0)

        assert selection.index_of(3, 4) == 0
        assert selection.index_of(9, 9) is None

    def test_entries_store_plain_numbers(self):
        selection = OverlaySelection()
        selection.toggle_pixel(1.0, 2.0, 3, 4)

        entry = selection.entries[0]

        assert (entry.row, entry.column) == (1, 2)
        assert isinstance(entry.x_position, float)


class TestCustomisation:
    @pytest.fixture
    def selection(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(3))
        return selection

    def test_custom_colour_survives_later_changes(self, selection):
        selection.set_color(0, "#123456")

        selection.toggle_pixel(5, 5, 0.0, 0.0)

        assert selection.entries[0].color == "#123456"
        assert selection.entries[0].custom_color

    def test_custom_label_is_trimmed(self, selection):
        selection.set_label(1, "  Peak A  ")

        assert selection.entries[1].label == "Peak A"
        assert selection.entries[1].custom_label

    @pytest.mark.parametrize("empty", ["", "   "])
    def test_empty_label_restores_the_default(self, selection, empty):
        selection.set_label(1, "Peak A")

        selection.set_label(1, empty)

        assert selection.entries[1].label == "Row 0, Col 1"
        assert not selection.entries[1].custom_label

    def test_visible_entries(self, selection):
        selection.entries[1].visible = False

        assert [entry.column for entry in selection.visible_entries()] == [0, 2]


class TestSetPixelsAndRemove:
    def test_set_pixels_replaces_the_list(self):
        selection = OverlaySelection()

        selection.set_pixels(pixels(4))

        assert selection.pixel_list() == [(0, 0), (0, 1), (0, 2), (0, 3)]

    def test_known_pixels_keep_their_customisation_and_new_order(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(2))
        selection.set_label(0, "keep me")

        selection.set_pixels([(0, 1, 1.0, 0.0), (0, 0, 0.0, 0.0), (0, 2, 2.0, 0.0)])

        assert selection.pixel_list() == [(0, 1), (0, 0), (0, 2)]
        assert selection.entries[1].label == "keep me"

    def test_pixels_missing_from_the_new_list_are_dropped(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(3))

        selection.set_pixels(pixels(1))

        assert selection.count == 1

    def test_remove_indices_ignores_bad_and_repeated_positions(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(4))

        selection.remove_indices([0, 0, 99, -1])

        assert selection.pixel_list() == [(0, 1), (0, 2), (0, 3)]

    def test_remove_several_at_once(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(5))

        selection.remove_indices([1, 3])

        assert selection.pixel_list() == [(0, 0), (0, 2), (0, 4)]

    def test_clear(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(3))

        selection.clear()

        assert selection.count == 0


class TestModes:
    def test_default_mode_is_single_pixels(self):
        assert OverlaySelection().mode == OVERLAY_MODE_PIXELS

    def test_changing_mode_clears_the_list(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(3))

        selection.set_mode(OVERLAY_MODE_LINE)

        assert selection.mode == OVERLAY_MODE_LINE
        assert selection.count == 0

    def test_setting_the_same_mode_keeps_the_list(self):
        selection = OverlaySelection()
        selection.set_pixels(pixels(3))

        selection.set_mode(OVERLAY_MODE_PIXELS)

        assert selection.count == 3

    def test_unknown_mode(self):
        with pytest.raises(ValueError):
            OverlaySelection().set_mode("freehand")


class TestLargeSelections:
    def test_warning_threshold(self):
        selection = OverlaySelection()

        selection.set_pixels(pixels(OVERLAY_WARNING_COUNT))
        assert not selection.needs_large_selection_warning

        selection.set_pixels(pixels(OVERLAY_WARNING_COUNT + 1))
        assert selection.needs_large_selection_warning

    def test_legend_threshold(self):
        selection = OverlaySelection()

        selection.set_pixels(pixels(OVERLAY_LEGEND_AUTO_OFF_COUNT))
        assert selection.legend_visible_by_default

        selection.set_pixels(pixels(OVERLAY_LEGEND_AUTO_OFF_COUNT + 1))
        assert not selection.legend_visible_by_default

    def test_empty_selection_shows_a_legend(self):
        assert OverlaySelection().legend_visible_by_default
