# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Line sampling on the pixel grid."""

import pytest

from spectramap.core.overlay_selection import pixels_along_line


class TestPixelsAlongLine:
    def test_a_line_inside_one_cell_gives_that_cell_once(self):
        assert pixels_along_line((0.0, 0.0), (0.2, 0.2), 5, 5) == [(0, 0)]

    def test_no_cell_is_listed_twice(self):
        cells = pixels_along_line((0.0, 0.0), (3.0, 3.0), 5, 5)

        assert len(cells) == len(set(cells)) and cells[0] == (0, 0) and cells[-1] == (3, 3)

    def test_cells_outside_the_grid_are_dropped(self):
        cells = pixels_along_line((0.0, 0.0), (0.0, 10.0), 3, 4)

        assert cells[0] == (0, 0) and (0, 3) in cells
        assert all(0 <= row < 3 and 0 <= column < 4 for row, column in cells)

    def test_a_line_entirely_outside_the_grid(self):
        assert pixels_along_line((10.0, 10.0), (12.0, 12.0), 3, 3) == []
