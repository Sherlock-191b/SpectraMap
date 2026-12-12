# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Scale-bar artists must be removable again."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from spectramap.visualization.scalebar_manager import draw_scalebar, draw_scalebar_label, remove_scalebar

METADATA = SimpleNamespace(scan_width=100.0, scan_height=50.0)


def bar_settings(**overrides):
    values = dict(length=20.0, position="bottom left", color="black", width=3.0, style="-", opacity=1.0, label_visible=True,
                  label="20 um", label_position="below", label_size=9, label_color="black", label_weight="normal")
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    axes.set_xlim(0.0, 100.0)
    axes.set_ylim(0.0, 50.0)
    yield axes
    plt.close(figure)


class TestRemoval:
    def test_a_drawn_scale_bar_can_be_removed(self, axes):
        draw_scalebar(axes, METADATA, bar_settings())
        other_line, = axes.plot([0, 1], [0, 1])
        other_text = axes.text(1, 1, "keep")

        remove_scalebar(axes)

        assert list(axes.lines) == [other_line] and list(axes.texts) == [other_text]

    def test_the_label_alone_is_marked_too(self, axes):
        line, _ = draw_scalebar(axes, METADATA, bar_settings(label_visible=False))

        label = draw_scalebar_label(axes, line, bar_settings())
        remove_scalebar(axes)

        assert label not in axes.texts
