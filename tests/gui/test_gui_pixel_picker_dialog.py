# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Clicking pixels or drawing a line on the heat-map preview."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QPushButton

from spectramap.gui.pixel_picker_dialog import MAX_NUMBERED_MARKERS, PixelPickerDialog

pytestmark = pytest.mark.gui


class FakeAdapter:
    """A 2 x 3 map: x in 0..3 is the column, y in 0..2 the row."""

    def __init__(self):
        self.line_pixels = [(0, 0, 1.0, 1.0), (0, 1, 2.0, 1.0), (0, 2, 3.0, 1.0)]
        self.line_requests = []

    def draw_map(self, axes):
        axes.imshow(np.zeros((2, 3)), extent=(0, 3, 2, 0))

    def pixel_at(self, x, y):
        if 0 <= x < 3 and 0 <= y < 2:
            return int(y), int(x)

        return None

    def position_of(self, row, column):
        return column + 0.5, row + 0.5

    def pixels_on_line(self, x0, y0, x1, y1):
        self.line_requests.append((x0, y0, x1, y1))
        return self.line_pixels


def selection(count=0):
    entries = [SimpleNamespace(row=0, column=index % 3, color="#ff0000") for index in range(count)]

    return SimpleNamespace(entries=entries)


def make_dialog(qtbot, entries=0, line_mode=False, on_pick=None, on_line=None, adapter=None):
    dialog = PixelPickerDialog(
        adapter or FakeAdapter(), selection(entries), on_pick or (lambda row, column: True),
        line_mode=line_mode, on_line=on_line,
    )
    qtbot.addWidget(dialog)

    return dialog


class TestPixelMode:
    def test_title_and_instruction(self, qtbot):
        dialog = make_dialog(qtbot)

        assert dialog.windowTitle() == "Add Pixels: click the map"
        assert dialog.status_label.text() == "Click a pixel to add it. Use Zoom for precise picking."

    def test_a_click_outside_the_map_is_refused(self, qtbot):
        picked = []
        dialog = make_dialog(qtbot, on_pick=lambda r, c: picked.append((r, c)) or True)

        dialog._on_point_picked(5.0, 5.0)

        assert picked == [] and dialog.status_label.text() == "Click inside the map."

    def test_a_new_pixel_is_added(self, qtbot):
        picked = []
        dialog = make_dialog(qtbot, on_pick=lambda r, c: picked.append((r, c)) or True)

        dialog._on_point_picked(2.5, 1.5)

        assert picked == [(1, 2)] and dialog.status_label.text() == "Added pixel (row 1, column 2)."

    def test_a_pixel_already_in_the_list_is_reported(self, qtbot):
        dialog = make_dialog(qtbot, on_pick=lambda r, c: False)

        dialog._on_point_picked(0.5, 0.5)

        assert dialog.status_label.text() == "Pixel (row 0, column 0) is already in the list."

    def test_selected_pixels_are_marked_and_numbered(self, qtbot):
        dialog = make_dialog(qtbot, entries=3)

        assert len(dialog.axes.lines) == 3
        assert [text.get_text() for text in dialog.axes.texts] == ["1", "2", "3"]

    def test_large_selections_get_small_unnumbered_markers(self, qtbot):
        dialog = make_dialog(qtbot, entries=MAX_NUMBERED_MARKERS + 1)

        assert len(dialog.axes.lines) == MAX_NUMBERED_MARKERS + 1 and len(dialog.axes.texts) == 0

    def test_the_limit_for_numbering_is_included(self, qtbot):
        dialog = make_dialog(qtbot, entries=MAX_NUMBERED_MARKERS)

        assert len(dialog.axes.texts) == MAX_NUMBERED_MARKERS

    def test_the_done_button_closes_the_dialog(self, qtbot):
        dialog = make_dialog(qtbot)
        dialog.show()

        next(b for b in dialog.findChildren(QPushButton) if b.text() == "Done").click()

        assert not dialog.isVisible()


class TestLineMode:
    def test_title_and_instruction(self, qtbot):
        dialog = make_dialog(qtbot, line_mode=True)

        assert dialog.windowTitle() == "Draw Line: click the start, then the end"
        assert dialog.status_label.text() == "Click where the line starts."
        assert len(dialog.axes.lines) == 0

    def test_the_first_click_marks_the_start(self, qtbot):
        dialog = make_dialog(qtbot, line_mode=True)

        dialog._on_point_picked(0.5, 0.5)

        assert dialog.status_label.text() == "Now click where the line ends."
        assert len(dialog.axes.lines) == 1

    def test_the_second_click_selects_the_pixels_along_the_line(self, qtbot):
        adapter = FakeAdapter()
        received = []
        dialog = make_dialog(qtbot, line_mode=True, adapter=adapter, on_line=lambda pixels: received.append(pixels) or len(pixels))

        dialog._on_point_picked(0.5, 0.5)
        dialog._on_point_picked(2.5, 0.5)

        assert adapter.line_requests == [(0.5, 0.5, 2.5, 0.5)]
        assert received == [adapter.line_pixels]
        assert dialog.status_label.text() == "3 pixels selected along the line. Click again to draw a new line."
        assert len(dialog.axes.lines) == 3

    def test_a_click_after_a_finished_line_starts_a_new_one(self, qtbot):
        dialog = make_dialog(qtbot, line_mode=True, on_line=lambda pixels: len(pixels))
        dialog._on_point_picked(0.5, 0.5)
        dialog._on_point_picked(2.5, 0.5)

        dialog._on_point_picked(1.5, 1.5)

        assert dialog.status_label.text() == "Now click where the line ends."
        assert len(dialog.axes.lines) == 1

    def test_a_line_that_misses_the_map_selects_nothing(self, qtbot):
        adapter = FakeAdapter()
        adapter.line_pixels = []
        called = []
        dialog = make_dialog(qtbot, line_mode=True, adapter=adapter, on_line=lambda pixels: called.append(pixels))

        dialog._on_point_picked(0.5, 0.5)
        dialog._on_point_picked(2.5, 0.5)

        assert called == [] and dialog.status_label.text() == "The line does not cross the map."

    def test_without_a_line_handler_nothing_is_selected(self, qtbot):
        dialog = make_dialog(qtbot, line_mode=True)

        dialog._on_point_picked(0.5, 0.5)
        dialog._on_point_picked(2.5, 0.5)

        assert dialog.status_label.text() == "The line does not cross the map."

    def test_clicks_outside_the_map_are_refused_in_line_mode_too(self, qtbot):
        dialog = make_dialog(qtbot, line_mode=True)

        dialog._on_point_picked(9.0, 9.0)

        assert dialog.status_label.text() == "Click inside the map." and len(dialog.axes.lines) == 0
