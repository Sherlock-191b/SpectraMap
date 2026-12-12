# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The vertical plot toolbar: modes, zoom history, inspection readout, picking."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

from spectramap.gui.plot_tools import MARKER_GID, InspectReadout, PlotToolbar, build_plot_panel, markers_hidden

pytestmark = pytest.mark.gui

DATA_X = np.array([0.0, 1.0, 2.0, 3.0])
DATA_Y = np.array([10.0, 20.0, 30.0, 40.0])


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))
    return received


def click(axes, x, y, button=1):
    return SimpleNamespace(button=button, inaxes=axes, xdata=x, ydata=y)


class TestMarkersHidden:
    def test_tagged_markers_are_hidden_only_while_saving(self):
        figure = Figure()
        axes = figure.add_subplot(111)
        (marker,) = axes.plot([1], [1], marker="+")
        (hidden_marker,) = axes.plot([2], [2], marker="+")
        (data,) = axes.plot([0, 1], [0, 1])
        marker.set_gid(MARKER_GID)
        hidden_marker.set_gid(MARKER_GID)
        hidden_marker.set_visible(False)

        with markers_hidden(figure):
            assert not marker.get_visible() and data.get_visible()

        assert marker.get_visible() and not hidden_marker.get_visible()

    def test_the_markers_come_back_after_an_error(self):
        figure = Figure()
        (marker,) = figure.add_subplot(111).plot([1], [1])
        marker.set_gid(MARKER_GID)

        with pytest.raises(RuntimeError):
            with markers_hidden(figure):
                raise RuntimeError("saving failed")

        assert marker.get_visible()


class TestInspectReadout:
    @pytest.fixture
    def readout(self, qtbot):
        widget = InspectReadout()
        qtbot.addWidget(widget)
        return widget

    def test_it_starts_hidden_with_read_only_fields(self, readout):
        assert readout.title() == "Coordinate inspection" and readout.isHidden()
        edits = (readout.clicked_x, readout.clicked_y, readout.nearest_x, readout.nearest_y)
        assert all(edit.isReadOnly() for edit in edits)
        assert [edit.placeholderText() for edit in edits] == ["Clicked X", "Clicked Y", "Nearest X", "Nearest Y"]

    def test_values_are_shown_with_up_to_eight_significant_digits(self, readout):
        readout.show_values(1.23456789012, 2.0, 3.5, 4.25)

        assert [e.text() for e in (readout.clicked_x, readout.clicked_y, readout.nearest_x, readout.nearest_y)] == [
            "1.2345679", "2", "3.5", "4.25",
        ]

    def test_without_a_nearest_sample_those_fields_are_blank(self, readout):
        readout.show_values(1.0, 2.0)

        assert readout.nearest_x.text() == "" and readout.nearest_y.text() == ""

    def test_clear_empties_everything(self, readout):
        readout.show_values(1.0, 2.0, 3.0, 4.0)

        readout.clear()

        assert [e.text() for e in (readout.clicked_x, readout.clicked_y, readout.nearest_x, readout.nearest_y)] == [""] * 4

    @pytest.mark.parametrize("values, expected", [((1.0, 2.0, 3.0, 4.0), "3\t4"), ((1.0, 2.0), "\t")])
    def test_the_nearest_sample_is_copied_as_tab_separated_text(self, readout, values, expected):
        readout.show_values(*values)

        readout.copy_button.click()

        assert QApplication.clipboard().text() == expected


@pytest.fixture
def setup(qtbot):
    figure = Figure()
    axes = figure.add_subplot(111)
    axes.plot(DATA_X, DATA_Y)
    canvas = FigureCanvasQTAgg(figure)
    qtbot.addWidget(canvas)
    state = SimpleNamespace(axes=axes, canvas=canvas, redraws=[], data=(DATA_X, DATA_Y))

    def redraw():
        state.redraws.append(True)
        state.toolbar.reapply_view()

    state.toolbar = PlotToolbar(canvas, lambda: axes, redraw, lambda: state.data)
    qtbot.addWidget(state.toolbar)
    qtbot.addWidget(state.toolbar.readout)

    return state


class TestModes:
    def test_initial_state(self, setup):
        toolbar = setup.toolbar

        assert toolbar.mode == "normal" and toolbar.minimumWidth() == toolbar.maximumWidth() == 104
        assert toolbar.pick_button.isHidden() and toolbar.readout.isHidden()
        assert [b.text() for b in (toolbar.zoom_button, toolbar.back_button, toolbar.fit_button, toolbar.inspect_button, toolbar.pick_button)] == [
            "Zoom", "Back", "Fit", "Inspect", "Pick",
        ]
        assert [b.isCheckable() for b in (toolbar.zoom_button, toolbar.back_button, toolbar.fit_button, toolbar.inspect_button, toolbar.pick_button)] == [
            True, False, False, True, True,
        ]

    def test_picking_can_be_made_available_and_withdrawn(self, setup):
        toolbar = setup.toolbar

        toolbar.set_pick_available(True)
        assert not toolbar.pick_button.isHidden()

        toolbar.set_mode("pick")
        assert toolbar.mode == "pick"

        toolbar.set_pick_available(False)
        assert toolbar.pick_button.isHidden() and toolbar.mode == "normal"

    def test_the_pick_mode_needs_picking_to_be_available(self, setup):
        setup.toolbar.set_mode("pick")

        assert setup.toolbar.mode == "normal"

    def test_unknown_modes_are_ignored(self, setup):
        received = record(setup.toolbar.mode_changed)

        setup.toolbar.set_mode("draw")

        assert setup.toolbar.mode == "normal" and received == []

    def test_modes_are_exclusive_and_announced(self, setup):
        toolbar = setup.toolbar
        toolbar.set_pick_available(True)
        received = record(toolbar.mode_changed)

        for mode in ("zoom", "inspect", "pick", "normal"):
            toolbar.set_mode(mode)

            checked = [toolbar.zoom_button.isChecked(), toolbar.inspect_button.isChecked(), toolbar.pick_button.isChecked()]
            assert checked == [mode == "zoom", mode == "inspect", mode == "pick"]

        assert received == [("zoom",), ("inspect",), ("pick",), ("normal",)]

    def test_the_cursor_and_roi_flag_follow_the_mode(self, setup):
        toolbar = setup.toolbar

        toolbar.set_mode("zoom")
        assert setup.canvas.cursor().shape() == Qt.CursorShape.CrossCursor and setup.canvas.roi_enabled is False

        toolbar.set_mode("normal")
        assert setup.canvas.cursor().shape() == Qt.CursorShape.ArrowCursor and setup.canvas.roi_enabled is True

    def test_the_zoom_selector_exists_only_in_zoom_mode(self, setup):
        toolbar = setup.toolbar

        toolbar.set_mode("zoom")
        assert toolbar._selector is not None

        toolbar.set_mode("inspect")
        assert toolbar._selector is None

    def test_the_readout_is_visible_only_while_inspecting(self, setup):
        toolbar = setup.toolbar

        toolbar.set_mode("inspect")
        assert toolbar.readout.isVisible()

        toolbar.set_mode("normal")
        assert not toolbar.readout.isVisible()

    def test_the_buttons_switch_the_modes_on_and_off(self, setup):
        toolbar = setup.toolbar
        toolbar.set_pick_available(True)

        for button, mode in ((toolbar.zoom_button, "zoom"), (toolbar.inspect_button, "inspect"), (toolbar.pick_button, "pick")):
            button.click()
            assert toolbar.mode == mode

            button.click()
            assert toolbar.mode == "normal"


class TestZoomHistory:
    def test_a_selected_rectangle_becomes_the_view(self, setup):
        toolbar = setup.toolbar

        toolbar._on_zoom_selected(SimpleNamespace(xdata=2.0, ydata=30.0), SimpleNamespace(xdata=1.0, ydata=10.0))

        assert toolbar._view == (1.0, 2.0, 10.0, 30.0) and toolbar._history == [None]
        assert setup.axes.get_xlim() == (1.0, 2.0) and setup.axes.get_ylim() == (10.0, 30.0)

    @pytest.mark.parametrize("press, release", [
        (SimpleNamespace(xdata=1.0, ydata=1.0), SimpleNamespace(xdata=1.0, ydata=2.0)),
        (SimpleNamespace(xdata=1.0, ydata=1.0), SimpleNamespace(xdata=2.0, ydata=1.0)),
        (SimpleNamespace(xdata=None, ydata=1.0), SimpleNamespace(xdata=2.0, ydata=2.0)),
        (SimpleNamespace(xdata=1.0, ydata=1.0), SimpleNamespace(xdata=2.0, ydata=None)),
    ])
    def test_empty_or_off_plot_rectangles_are_ignored(self, setup, press, release):
        setup.toolbar._on_zoom_selected(press, release)

        assert setup.toolbar._view is None and setup.toolbar._history == []

    def test_back_returns_to_the_previous_views_one_step_at_a_time(self, setup):
        toolbar = setup.toolbar
        toolbar._on_zoom_selected(SimpleNamespace(xdata=0.0, ydata=0.0), SimpleNamespace(xdata=3.0, ydata=40.0))
        toolbar._on_zoom_selected(SimpleNamespace(xdata=1.0, ydata=10.0), SimpleNamespace(xdata=2.0, ydata=20.0))

        toolbar.zoom_back()

        assert toolbar._view == (0.0, 3.0, 0.0, 40.0) and setup.axes.get_xlim() == (0.0, 3.0) and setup.redraws == []

        toolbar.zoom_back()

        assert toolbar._view is None and setup.redraws == [True]

    def test_back_with_nothing_to_undo_does_nothing(self, setup):
        setup.toolbar.zoom_back()

        assert setup.redraws == []

    def test_back_from_a_view_without_history_resets_the_view(self, setup):
        setup.toolbar._view = (0.0, 1.0, 0.0, 1.0)

        setup.toolbar.zoom_back()

        assert setup.toolbar._view is None and setup.redraws == [True]

    def test_fit_forgets_the_zoom_and_redraws(self, setup):
        toolbar = setup.toolbar
        toolbar._on_zoom_selected(SimpleNamespace(xdata=1.0, ydata=10.0), SimpleNamespace(xdata=2.0, ydata=20.0))

        toolbar.fit_button.click()

        assert toolbar._view is None and toolbar._history == [] and setup.redraws == [True]

    def test_without_a_redraw_callback_the_axes_are_rescaled(self, qtbot):
        figure = Figure()
        axes = figure.add_subplot(111)
        axes.plot(DATA_X, DATA_Y)
        axes.set_xlim(10, 20)
        axes.set_autoscale_on(True)
        toolbar = PlotToolbar(FigureCanvasQTAgg(figure), lambda: axes)
        qtbot.addWidget(toolbar)
        qtbot.addWidget(toolbar.readout)

        toolbar.fit_view()

        assert axes.get_xlim()[0] <= 0.0 and axes.get_xlim()[1] >= 3.0

    def test_clear_view_forgets_zoom_and_history(self, setup):
        toolbar = setup.toolbar
        toolbar._on_zoom_selected(SimpleNamespace(xdata=1.0, ydata=10.0), SimpleNamespace(xdata=2.0, ydata=20.0))

        toolbar.clear_view()

        assert toolbar._view is None and toolbar._history == [] and toolbar._marker_point is None


class TestInspecting:
    def test_a_click_shows_the_position_and_the_nearest_sample_with_markers(self, setup):
        toolbar = setup.toolbar
        toolbar.set_mode("inspect")

        toolbar._on_click(click(setup.axes, 2.2, 25.0))

        readout = toolbar.readout
        assert [e.text() for e in (readout.clicked_x, readout.clicked_y, readout.nearest_x, readout.nearest_y)] == ["2.2", "25", "2", "30"]
        assert [artist.get_gid() for artist in toolbar._marker_artists] == [MARKER_GID, MARKER_GID]

    def test_samples_with_missing_x_values_are_skipped(self, setup):
        setup.data = (np.array([np.nan, 1.0, 2.0]), np.array([5.0, 6.0, 7.0]))
        setup.toolbar.set_mode("inspect")

        setup.toolbar._on_click(click(setup.axes, 1.9, 6.5))

        assert setup.toolbar.readout.nearest_x.text() == "2" and setup.toolbar.readout.nearest_y.text() == "7"

    @pytest.mark.parametrize("data", [None, (np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0]))])
    def test_without_usable_data_only_the_click_is_marked(self, setup, data):
        setup.data = data
        setup.toolbar.set_mode("inspect")

        setup.toolbar._on_click(click(setup.axes, 1.0, 2.0))

        assert setup.toolbar.readout.nearest_x.text() == "" and len(setup.toolbar._marker_artists) == 1

    def test_leaving_the_inspect_mode_removes_the_marker_and_the_values(self, setup):
        toolbar = setup.toolbar
        toolbar.set_mode("inspect")
        toolbar._on_click(click(setup.axes, 1.0, 2.0))

        toolbar.set_mode("normal")

        assert toolbar._marker_artists == [] and toolbar._marker_point is None and toolbar.readout.clicked_x.text() == ""

    def test_the_marker_survives_a_redraw(self, setup):
        toolbar = setup.toolbar
        toolbar.set_mode("inspect")
        toolbar._on_click(click(setup.axes, 1.0, 2.0))
        setup.axes.clear()

        toolbar.reapply_view()

        assert len(toolbar._marker_artists) == 2 and all(artist in setup.axes.lines for artist in toolbar._marker_artists)

    @pytest.mark.parametrize("button, inside, x, y", [
        (3, True, 1.0, 1.0),
        (1, False, 1.0, 1.0),
        (1, True, None, 1.0),
        (1, True, 1.0, None),
    ])
    def test_clicks_outside_the_plot_or_with_other_buttons_are_ignored(self, setup, button, inside, x, y):
        setup.toolbar.set_mode("inspect")
        event = SimpleNamespace(button=button, inaxes=setup.axes if inside else None, xdata=x, ydata=y)

        setup.toolbar._on_click(event)

        assert setup.toolbar._marker_point is None and setup.toolbar.readout.clicked_x.text() == ""

    def test_the_saved_figure_does_not_contain_the_markers(self, qtbot):
        figure = Figure()
        axes = figure.add_subplot(111)
        canvas = FigureCanvasQTAgg(figure)
        seen = []
        holder = {}

        def fake_save(*args, **kwargs):
            seen.append([artist.get_visible() for artist in holder["toolbar"]._marker_artists])
            return "saved"

        canvas.print_figure = fake_save
        toolbar = holder["toolbar"] = PlotToolbar(canvas, lambda: axes)
        qtbot.addWidget(toolbar)
        qtbot.addWidget(toolbar.readout)
        toolbar.set_mode("inspect")
        toolbar._on_click(click(axes, 1.0, 1.0))

        assert canvas.print_figure() == "saved"
        assert seen == [[False]] and toolbar._marker_artists[0].get_visible()


class TestPicking:
    def test_a_click_in_pick_mode_announces_the_point(self, setup):
        toolbar = setup.toolbar
        toolbar.set_pick_available(True)
        toolbar.set_mode("pick")
        received = record(toolbar.point_picked)

        toolbar._on_click(click(setup.axes, 1.5, 22.0))

        assert received == [(1.5, 22.0)]

    def test_clicks_in_normal_mode_pick_nothing(self, setup):
        received = record(setup.toolbar.point_picked)

        setup.toolbar._on_click(click(setup.axes, 1.5, 22.0))

        assert received == []


class TestPanel:
    def test_the_canvas_the_toolbar_and_the_readout_share_one_panel(self, setup, qtbot):
        panel = setup.panel = build_plot_panel(setup.canvas, setup.toolbar)
        qtbot.addWidget(panel)

        assert isinstance(panel, QWidget)
        assert setup.canvas.parent() is panel and setup.toolbar.parent() is panel and setup.toolbar.readout.parent() is panel
