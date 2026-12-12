# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Scale-bar geometry, drawing and labels."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from spectramap.visualization.scalebar_manager import (
    calculate_scalebar_coordinates,
    draw_scalebar,
    draw_scalebar_label,
    remove_scalebar,
)

METADATA = SimpleNamespace(scan_width=100.0, scan_height=50.0)


def bar_settings(**overrides):
    values = dict(length=20.0, position="bottom left", color="black", width=3.0, style="--", opacity=0.8,
                  label_visible=True, label="20 um", label_position="below", label_size=9, label_color="navy",
                  label_weight="bold")
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    axes.set_xlim(0.0, 100.0)
    axes.set_ylim(0.0, 50.0)
    yield axes
    plt.close(figure)


class TestCoordinates:
    @pytest.mark.parametrize("position, start, end", [
        ("bottom left", (4.0, 2.0), (24.0, 2.0)),
        ("Bottom Right", (76.0, 2.0), (96.0, 2.0)),
        ("top left", (4.0, 48.0), (24.0, 48.0)),
        ("top right", (76.0, 48.0), (96.0, 48.0)),
        ("top center", (40.0, 48.0), (60.0, 48.0)),
        ("bottom center", (40.0, 2.0), (60.0, 2.0)),
        ("center left", (4.0, 25.0), (24.0, 25.0)),
        ("center right", (76.0, 25.0), (96.0, 25.0)),
        ("center", (40.0, 25.0), (60.0, 25.0)),
        ("outside top", (40.0, 52.0), (60.0, 52.0)),
        ("outside bottom", (40.0, -2.0), (60.0, -2.0)),
        ("outside left", (-24.0, 2.0), (-4.0, 2.0)),
        ("outside right", (104.0, 2.0), (124.0, 2.0)),
        ("somewhere", (40.0, 25.0), (60.0, 25.0)),
    ])
    def test_positions_without_a_view(self, position, start, end):
        result = calculate_scalebar_coordinates(METADATA, bar_settings(position=position))

        assert result[0] == pytest.approx(start) and result[1] == pytest.approx(end)

    def test_the_view_replaces_the_scan_size(self):
        result = calculate_scalebar_coordinates(METADATA, bar_settings(length=10.0), view=(20.0, 70.0, 10.0, 30.0))

        assert result[0] == pytest.approx((22.0, 10.8)) and result[1] == pytest.approx((32.0, 10.8))

    def test_inverted_axes_keep_the_bar_in_the_visual_corner(self):
        inverted_y = calculate_scalebar_coordinates(METADATA, bar_settings(), view=(0.0, 100.0, 50.0, 0.0))
        inverted_x = calculate_scalebar_coordinates(METADATA, bar_settings(), view=(100.0, 0.0, 0.0, 50.0))

        assert inverted_y[0] == pytest.approx((4.0, 48.0)) and inverted_y[1] == pytest.approx((24.0, 48.0))
        assert inverted_x[0] == pytest.approx((96.0, 2.0)) and inverted_x[1] == pytest.approx((76.0, 2.0))

    @pytest.mark.parametrize("length", [0, -5.0])
    def test_the_length_must_be_positive(self, length):
        with pytest.raises(ValueError, match="length must be positive"):
            calculate_scalebar_coordinates(METADATA, bar_settings(length=length))

    def test_the_bar_cannot_be_longer_than_the_scan(self):
        with pytest.raises(ValueError, match="cannot exceed the scan width"):
            calculate_scalebar_coordinates(METADATA, bar_settings(length=100.1))
        assert calculate_scalebar_coordinates(METADATA, bar_settings(length=100.0, position="center"))[0][0] == pytest.approx(0.0)

    @pytest.mark.parametrize("view", [(0.0, 0.0, 0.0, 10.0), (0.0, 10.0, 5.0, 5.0)])
    def test_a_degenerate_view_is_refused(self, view):
        with pytest.raises(ValueError, match="dimensions must be positive"):
            calculate_scalebar_coordinates(METADATA, bar_settings(length=1.0), view=view)

    def test_a_missing_scan_size_is_refused(self):
        with pytest.raises(ValueError, match="dimensions must be positive"):
            calculate_scalebar_coordinates(SimpleNamespace(scan_width=0.0, scan_height=5.0), bar_settings(length=1.0))


class TestDrawing:
    def test_the_bar_and_label_are_added_with_their_style(self, axes):
        line, label = draw_scalebar(axes, METADATA, bar_settings())

        assert line in axes.lines and label in axes.texts
        assert line.get_xdata() == pytest.approx([4.0, 24.0]) and line.get_ydata() == pytest.approx([2.0, 2.0])
        assert (line.get_color(), line.get_linewidth(), line.get_linestyle(), line.get_alpha()) == ("black", 3.0, "--", 0.8)
        assert line.get_zorder() == 20 and line.get_clip_on() is False
        assert label.get_text() == "20 um" and label.get_fontsize() == 9 and label.get_color() == "navy"
        assert label.get_fontweight() == "bold" and label.get_zorder() == 21

    def test_the_bar_follows_the_current_zoom(self, axes):
        axes.set_xlim(20.0, 70.0)
        axes.set_ylim(10.0, 30.0)

        line, _ = draw_scalebar(axes, METADATA, bar_settings(length=10.0))

        assert line.get_xdata() == pytest.approx([22.0, 32.0]) and line.get_ydata()[0] == pytest.approx(10.8)

    def test_the_label_can_be_left_out(self, axes):
        line, label = draw_scalebar(axes, METADATA, bar_settings(label_visible=False))

        assert label is None and len(axes.texts) == 0

    def test_an_impossible_bar_raises(self, axes):
        with pytest.raises(ValueError):
            draw_scalebar(axes, METADATA, bar_settings(length=500.0))


class TestLabelPlacement:
    @pytest.mark.parametrize("where, x, y, ha, va", [
        ("above", 14.0, 3.0, "center", "bottom"),
        ("Below", 14.0, 1.0, "center", "top"),
        ("left", 2.0, 2.0, "right", "center"),
        ("right", 26.0, 2.0, "left", "center"),
        ("anything else", 14.0, 1.0, "center", "top"),
    ])
    def test_positions(self, axes, where, x, y, ha, va):
        line, _ = draw_scalebar(axes, METADATA, bar_settings(label_visible=False))

        label = draw_scalebar_label(axes, line, bar_settings(label_position=where))

        assert label.get_position() == pytest.approx((x, y), abs=1e-9)
        assert (label.get_ha(), label.get_va()) == (ha, va)

    def test_above_stays_above_on_an_inverted_axis(self, axes):
        axes.set_ylim(50.0, 0.0)
        line, _ = draw_scalebar(axes, METADATA, bar_settings(label_visible=False))

        above = draw_scalebar_label(axes, line, bar_settings(label_position="above"))
        below = draw_scalebar_label(axes, line, bar_settings(label_position="below"))

        assert above.get_position()[1] < line.get_ydata()[0] < below.get_position()[1]


class TestRemoval:
    def test_only_marked_artists_are_removed(self, axes):
        line, label = draw_scalebar(axes, METADATA, bar_settings())
        line._is_scalebar = True
        label._is_scalebar = True
        other_line, = axes.plot([0, 1], [0, 1])
        other_text = axes.text(1, 1, "keep")

        remove_scalebar(axes)

        assert line not in axes.lines and label not in axes.texts
        assert other_line in axes.lines and other_text in axes.texts

    def test_nothing_to_remove(self, axes):
        remove_scalebar(axes)
