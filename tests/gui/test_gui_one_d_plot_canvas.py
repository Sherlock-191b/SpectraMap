# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D plot canvas: data layers, fit overlays, seed markers and ROI dragging."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from spectramap.core.one_d_data_models import (
    BaselineResult,
    DetectedPeak,
    OneDAnalysisState,
    OneDDataset,
    OneDPeakFitResult,
)
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, VIEW_ORIGINAL, FillSettings
from spectramap.gui.one_d_plot_canvas import OneDPlotCanvas
from spectramap.gui.plot_theme import SEED_COLORS
from spectramap.gui.plot_tools import MARKER_GID
from spectramap.visualization.one_d_plot_settings import default_one_d_plot_settings

pytestmark = pytest.mark.gui

X = np.linspace(0.0, 10.0, 101)
Y = 5.0 * np.exp(-(((X - 5.0) / 1.0) ** 2)) + 1.0

EVERYTHING_ON = dict(
    raw_visible=True, baseline_visible=True, corrected_visible=True, roi_visible=True, peaks_visible=True,
    fit_visible=True, components_visible=True, residual_visible=True, legend_visible=True, plot_type="Line",
    title="", x_label="", y_label="", grid_visible=False,
)


def settings(**changes):
    values = dict(EVERYTHING_ON)
    values.update(changes)
    base = default_one_d_plot_settings()

    try:
        return dataclasses.replace(base, **values)
    except TypeError:
        for name, value in values.items():
            setattr(base, name, value)

        return base


def make_dataset(x=None, y=None, **fields):
    values = dict(dataset_name="Sample", x_label="Raman shift", y_label="Intensity", x_unit="cm-1", y_unit="counts")
    values.update(fields)

    return OneDDataset(
        x_values=X.copy() if x is None else np.asarray(x, dtype=float),
        y_values=Y.copy() if y is None else np.asarray(y, dtype=float),
        **values,
    )


def make_fit(**changes):
    values = dict(
        model_name="Gaussian", total_fitted_curve=Y.copy(), component_curves=[0.5 * Y, 0.5 * Y],
        baseline_curve=np.ones(X.size), residual=np.zeros(X.size),
    )
    values.update(changes)

    return OneDPeakFitResult(**values)


@pytest.fixture
def canvas(qtbot):
    widget = OneDPlotCanvas()
    qtbot.addWidget(widget)
    widget.set_plot_settings(settings(), redraw=False)

    return widget


@pytest.fixture
def loaded(canvas):
    canvas.set_dataset(make_dataset())

    return canvas


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def labels(canvas):
    return [line.get_label() for line in canvas.axes.lines if not line.get_label().startswith("_")]


def texts(canvas):
    return [text.get_text() for text in canvas.axes.texts]


class TestDataAndSettings:
    def test_the_empty_canvas_invites_an_import(self, canvas):
        assert canvas.axes.get_title() == "1D Live Plot Area"
        assert (canvas.axes.get_xlabel(), canvas.axes.get_ylabel()) == ("X", "Y")
        assert "Import an X-Y dataset to begin visualizing data." in texts(canvas)
        assert canvas.roi_enabled is True and (canvas.minimumWidth(), canvas.minimumHeight()) == (640, 440)
        assert canvas._initial_limits is None

    def test_a_dataset_creates_the_analysis_state_and_is_drawn(self, canvas):
        dataset = make_dataset()

        canvas.set_dataset(dataset)

        assert canvas.analysis_state.dataset is dataset and labels(canvas) == ["Raw Data"]
        assert canvas._initial_limits is not None

    def test_a_second_dataset_keeps_the_same_state(self, loaded):
        state = loaded.analysis_state
        second = make_dataset(dataset_name="Second")

        loaded.set_dataset(second)

        assert loaded.analysis_state is state and state.dataset is second and loaded.axes.get_title() == "Second"

    def test_removing_the_dataset_restores_the_empty_plot(self, loaded):
        loaded.set_dataset(None)

        assert loaded.dataset is None and loaded.axes.get_title() == "1D Live Plot Area" and loaded._initial_limits is None

    def test_rendering_without_a_dataset_shows_the_empty_plot(self, canvas):
        canvas.render()

        assert canvas.axes.get_title() == "1D Live Plot Area"

    def test_an_analysis_state_supplies_the_dataset(self, canvas):
        state = OneDAnalysisState(dataset=make_dataset())

        canvas.set_analysis_state(state, redraw=False)

        assert canvas.dataset is state.dataset and len(canvas.axes.lines) == 0

        canvas.set_analysis_state(state)

        assert labels(canvas) == ["Raw Data"]

    def test_clearing_the_state_keeps_the_dataset(self, loaded):
        dataset = loaded.dataset

        loaded.set_analysis_state(None)

        assert loaded.analysis_state is None and loaded.dataset is dataset

    def test_new_plot_settings_are_applied(self, loaded):
        loaded.set_plot_settings(settings(raw_visible=False))

        assert labels(loaded) == []

    def test_settings_can_be_stored_without_redrawing(self, loaded):
        loaded.set_plot_settings(settings(raw_visible=False), redraw=False)

        assert labels(loaded) == ["Raw Data"]

    @pytest.mark.parametrize("plot_type, lines, collections", [("Line", 1, 0), ("Scatter", 0, 1), ("Line + Scatter", 1, 1)])
    def test_the_raw_data_follows_the_plot_type(self, loaded, plot_type, lines, collections):
        loaded.set_plot_settings(settings(plot_type=plot_type))

        assert len(loaded.axes.lines) == lines and len(loaded.axes.collections) == collections

    def test_the_view_hook_runs_after_every_render(self, loaded):
        calls = []
        loaded.view_hook = lambda: calls.append(True)

        loaded.render()
        loaded.render()

        assert calls == [True, True]


class TestBaseline:
    def baseline(self, canvas, **changes):
        values = dict(method="ALS", baseline_values=np.full(X.size, 1.0), corrected_values=Y - 1.0)
        values.update(changes)
        canvas.analysis_state.baseline_result = BaselineResult(**values)
        canvas.render()

    def test_baseline_and_corrected_data_are_drawn(self, loaded):
        self.baseline(loaded)

        assert labels(loaded) == ["Raw Data", "Baseline (ALS)", "Baseline Corrected"]
        assert loaded.axes.lines[1].get_color() == "#E67E22" and loaded.axes.lines[1].get_linestyle() == "--"

    @pytest.mark.parametrize("hidden, gone", [("baseline_visible", "Baseline (ALS)"), ("corrected_visible", "Baseline Corrected")])
    def test_each_layer_can_be_hidden(self, loaded, hidden, gone):
        loaded.set_plot_settings(settings(**{hidden: False}), redraw=False)

        self.baseline(loaded)

        assert gone not in labels(loaded) and len(labels(loaded)) == 2

    def test_layers_of_the_wrong_length_are_skipped(self, loaded):
        self.baseline(loaded, baseline_values=np.ones(5), corrected_values=np.ones(5))

        assert labels(loaded) == ["Raw Data"]

    def test_missing_arrays_are_skipped(self, loaded):
        self.baseline(loaded, baseline_values=None)

        assert labels(loaded) == ["Raw Data", "Baseline Corrected"]

        self.baseline(loaded, corrected_values=None)

        assert labels(loaded) == ["Raw Data", "Baseline (ALS)"]

    def test_no_baseline_result_means_no_layers(self, loaded):
        assert labels(loaded) == ["Raw Data"]

    def test_without_an_analysis_state_nothing_extra_is_drawn(self, loaded):
        loaded.analysis_state = None

        loaded.render()

        assert labels(loaded) == ["Raw Data"]


class TestRegionAndPeaks:
    def test_the_roi_is_shaded_with_two_boundary_lines(self, loaded):
        loaded.analysis_state.roi.set_bounds(8.0, 2.0)

        loaded.render()

        assert loaded._roi_span is not None
        assert list(loaded._roi_start_line.get_xdata()) == [2.0, 2.0] and list(loaded._roi_end_line.get_xdata()) == [8.0, 8.0]

    def test_a_hidden_or_unset_roi_is_not_drawn(self, loaded):
        loaded.render()
        assert loaded._roi_span is None and loaded._roi_start_line is None

        loaded.analysis_state.roi.set_bounds(2.0, 8.0)
        loaded.set_plot_settings(settings(roi_visible=False))

        assert loaded._roi_span is None and loaded._roi_end_line is None

    def test_detected_peaks_are_marked_and_numbered(self, loaded):
        loaded.analysis_state.detected_peaks = [DetectedPeak(index=50, x_position=5.0, y_position=6.0), DetectedPeak(index=20, x_position=2.0, y_position=1.5)]

        loaded.render()

        assert len(loaded.axes.collections) == 1 and texts(loaded) == ["P1", "P2"]
        assert loaded.axes.collections[0].get_label() == "Detected Peaks"

    def test_peaks_can_be_hidden_and_none_means_no_markers(self, loaded):
        loaded.render()
        assert len(loaded.axes.collections) == 0

        loaded.analysis_state.detected_peaks = [DetectedPeak(index=50, x_position=5.0, y_position=6.0)]
        loaded.set_plot_settings(settings(peaks_visible=False))

        assert len(loaded.axes.collections) == 0 and texts(loaded) == []


class TestFitLayers:
    def with_fit(self, canvas, **changes):
        canvas.analysis_state.fit_result = make_fit(**changes)
        canvas.render()

    def test_by_default_everything_is_shown(self, loaded):
        self.with_fit(loaded)

        assert labels(loaded) == ["Raw Data", "Total Fit", "Peak 1", "Peak 2", "Residual"]
        total = loaded.axes.lines[1]
        assert total.get_color() == "red" and total.get_zorder() == 8 and loaded.axes.lines[2].get_linestyle() == "--"

    def test_the_original_data_view_hides_fit_and_components_but_not_the_residual(self, loaded):
        loaded.fill_settings = FillSettings(view=VIEW_ORIGINAL)

        self.with_fit(loaded)

        assert labels(loaded) == ["Raw Data", "Residual"]

    def test_the_fit_view_hides_the_components(self, loaded):
        loaded.fill_settings = FillSettings(view=VIEW_FIT)

        self.with_fit(loaded)

        assert labels(loaded) == ["Raw Data", "Total Fit", "Residual"]

    @pytest.mark.parametrize("hidden, gone", [
        ("fit_visible", ["Total Fit"]),
        ("components_visible", ["Peak 1", "Peak 2"]),
        ("residual_visible", ["Residual"]),
    ])
    def test_each_layer_can_be_hidden(self, loaded, hidden, gone):
        loaded.set_plot_settings(settings(**{hidden: False}), redraw=False)

        self.with_fit(loaded)

        assert all(name not in labels(loaded) for name in gone) and len(labels(loaded)) == 5 - len(gone)

    def test_curves_of_the_wrong_length_are_skipped_but_keep_their_numbers(self, loaded):
        self.with_fit(loaded, total_fitted_curve=np.ones(5), component_curves=[np.ones(5), 0.5 * Y], residual=np.ones(5))

        assert labels(loaded) == ["Raw Data", "Peak 2"]

    def test_missing_curves_are_skipped(self, loaded):
        self.with_fit(loaded, total_fitted_curve=None, residual=None, component_curves=[])

        assert labels(loaded) == ["Raw Data"]

    def test_the_residual_has_a_zero_line(self, loaded):
        self.with_fit(loaded)

        assert any(list(line.get_ydata()) == [0.0, 0.0] for line in loaded.axes.lines)

    def test_no_fit_result_means_no_fit_layers(self, loaded):
        loaded.render()

        assert labels(loaded) == ["Raw Data"]


class TestFill:
    def with_fit(self, canvas, fill, **changes):
        canvas.analysis_state.fit_result = make_fit(**changes)
        canvas.set_fill_settings(fill)

    def test_the_settings_are_stored_and_the_plot_redrawn(self, loaded):
        fill = FillSettings(mode="Total fit", view=VIEW_FIT)

        loaded.set_fill_settings(fill)

        assert loaded.fill_settings is fill

    def test_nothing_is_filled_when_the_fill_is_off(self, loaded):
        self.with_fit(loaded, FillSettings(mode="Off", view=VIEW_COMPONENTS))

        assert len(loaded.axes.collections) == 0

    def test_the_total_fit_is_filled(self, loaded):
        self.with_fit(loaded, FillSettings(mode="Total fit", view=VIEW_FIT))

        assert len(loaded.axes.collections) == 1

    def test_components_are_filled_one_by_one(self, loaded):
        self.with_fit(loaded, FillSettings(mode="Components", view=VIEW_COMPONENTS))

        assert len(loaded.axes.collections) == 2

    def test_both_fills_the_total_and_the_components(self, loaded):
        self.with_fit(loaded, FillSettings(mode="Both", view=VIEW_COMPONENTS))

        assert len(loaded.axes.collections) == 3

    def test_hidden_layers_are_not_filled(self, loaded):
        loaded.set_plot_settings(settings(fit_visible=False, components_visible=False), redraw=False)

        self.with_fit(loaded, FillSettings(mode="Both", view=VIEW_COMPONENTS))

        assert len(loaded.axes.collections) == 0

    def test_a_baseline_of_the_wrong_length_is_ignored(self, loaded):
        self.with_fit(loaded, FillSettings(mode="Total fit", view=VIEW_FIT), baseline_curve=np.ones(5))

        assert len(loaded.axes.collections) == 1

    def test_without_a_fit_there_is_nothing_to_fill(self, loaded):
        loaded.set_fill_settings(FillSettings(mode="Both", view=VIEW_COMPONENTS))

        assert len(loaded.axes.collections) == 0


class TestStyle:
    def test_titles_and_labels_come_from_the_dataset_with_units(self, loaded):
        assert loaded.axes.get_title() == "Sample"
        assert loaded.axes.get_xlabel() == "Raman shift (cm-1)" and loaded.axes.get_ylabel() == "Intensity (counts)"

    def test_custom_texts_replace_the_dataset_ones(self, loaded):
        loaded.set_plot_settings(settings(title="  My plot ", x_label="Shift", y_label="Signal"))

        assert loaded.axes.get_title() == "My plot"
        assert loaded.axes.get_xlabel() == "Shift (cm-1)" and loaded.axes.get_ylabel() == "Signal (counts)"

    def test_labels_without_units_have_no_brackets(self, canvas):
        canvas.set_dataset(make_dataset(x_unit="", y_unit=""))

        assert canvas.axes.get_xlabel() == "Raman shift" and canvas.axes.get_ylabel() == "Intensity"

    def test_the_grid_follows_the_setting(self, loaded):
        assert not any(line.get_visible() for line in loaded.axes.get_xgridlines())

        loaded.set_plot_settings(settings(grid_visible=True))

        assert all(line.get_visible() for line in loaded.axes.get_xgridlines())

    def test_the_legend_lists_the_layers_unless_hidden(self, loaded):
        assert [text.get_text() for text in loaded.axes.get_legend().get_texts()] == ["Raw Data"]

        loaded.set_plot_settings(settings(legend_visible=False))

        assert loaded.axes.get_legend() is None


class TestSeedMarkers:
    def test_seed_centres_are_marked_with_numbered_lines(self, loaded):
        loaded.set_seed_centers([2, 4.5])

        markers = [artist for artist in loaded.axes.lines if artist.get_gid() == MARKER_GID]
        numbers = [text for text in loaded.axes.texts if text.get_gid() == MARKER_GID]

        assert loaded.seed_centers == [2.0, 4.5]
        assert [list(line.get_xdata()) for line in markers] == [[2.0, 2.0], [4.5, 4.5]]
        assert [text.get_text() for text in numbers] == ["1", "2"]

    def test_the_colours_repeat_after_the_palette(self, loaded):
        count = len(SEED_COLORS) + 1

        loaded.set_seed_centers(range(1, count + 1))

        markers = [artist for artist in loaded.axes.lines if artist.get_gid() == MARKER_GID]
        assert markers[0].get_color() == SEED_COLORS[0] and markers[-1].get_color() == SEED_COLORS[0]
        assert markers[1].get_color() == SEED_COLORS[1]

    def test_no_dataset_means_no_drawing_but_the_centres_are_kept(self, canvas):
        canvas.set_seed_centers([1.0])

        assert canvas.seed_centers == [1.0] and len(canvas.axes.lines) == 0

    def test_clearing_the_centres_removes_the_markers(self, loaded):
        loaded.set_seed_centers([2.0])

        loaded.set_seed_centers([])

        assert not any(artist.get_gid() == MARKER_GID for artist in loaded.axes.lines)


class TestFitToData:
    def test_the_view_gets_a_margin_around_the_data(self, loaded):
        loaded.fit_to_data()

        assert loaded.axes.get_xlim() == pytest.approx((-0.3, 10.3))
        assert loaded.axes.get_ylim() == pytest.approx((Y.min() - 0.05 * np.ptp(Y), Y.max() + 0.05 * np.ptp(Y)))

    def test_constant_data_gets_a_fixed_margin(self, canvas):
        canvas.set_dataset(make_dataset(x=[2.0, 2.0, 2.0], y=[3.0, 3.0, 3.0]))

        canvas.fit_to_data()

        assert canvas.axes.get_xlim() == pytest.approx((1.0, 3.0)) and canvas.axes.get_ylim() == pytest.approx((2.0, 4.0))

    def test_without_a_dataset_the_view_is_unchanged(self, canvas):
        before = canvas.axes.get_xlim()

        canvas.fit_to_data()

        assert canvas.axes.get_xlim() == before


def event(canvas, x, button=1, inside=True):
    return SimpleNamespace(button=button, inaxes=canvas.axes if inside else None, xdata=x)


@pytest.fixture
def with_roi(loaded):
    loaded.analysis_state.roi.set_bounds(2.0, 8.0)
    loaded.render()

    return loaded


class TestRoiBoundaries:
    def test_the_tolerance_is_a_small_fraction_of_the_visible_range(self, with_roi):
        low, high = with_roi.axes.get_xlim()

        assert with_roi._roi_drag_tolerance() == pytest.approx(0.015 * abs(high - low))

    def test_boundaries_are_found_near_either_edge_only(self, with_roi):
        tolerance = with_roi._roi_drag_tolerance()

        assert with_roi._nearest_roi_boundary(2.0 + tolerance / 2) == "start"
        assert with_roi._nearest_roi_boundary(8.0 - tolerance / 2) == "end"
        assert with_roi._nearest_roi_boundary(5.0) is None

    def test_no_state_or_no_roi_means_no_boundary(self, canvas, loaded):
        assert canvas._nearest_roi_boundary(1.0) is None
        assert loaded._nearest_roi_boundary(2.0) is None

    def test_the_artists_can_be_moved_in_either_order(self, with_roi):
        with_roi._set_roi_artists(5.0, 3.0)

        assert list(with_roi._roi_start_line.get_xdata()) == [3.0, 3.0] and list(with_roi._roi_end_line.get_xdata()) == [5.0, 5.0]

    def test_the_selected_region_follows_the_boundaries(self, with_roi):
        with_roi._set_roi_artists(3.0, 5.0)

        span = with_roi._roi_span

        # axvspan returns a Polygon before matplotlib 3.9 and a Rectangle from 3.9 on
        if hasattr(span, "get_width"):
            left, right = span.get_x(), span.get_x() + span.get_width()
        else:
            xs = [point[0] for point in span.get_xy()]
            left, right = min(xs), max(xs)

        assert left == pytest.approx(3.0) and right == pytest.approx(5.0)


class TestRoiMouse:
    def test_pressing_near_a_boundary_starts_a_drag(self, with_roi):
        with_roi._on_mouse_press(event(with_roi, 2.05))

        assert with_roi._roi_drag_target == "start" and (with_roi._roi_drag_start, with_roi._roi_drag_end) == (2.0, 8.0)
        assert with_roi.cursor().shape() == Qt.CursorShape.SizeHorCursor

    @pytest.mark.parametrize("kwargs", [
        dict(x=5.0),
        dict(x=2.0, button=3),
        dict(x=2.0, inside=False),
        dict(x=None),
    ])
    def test_other_presses_do_nothing(self, with_roi, kwargs):
        with_roi._on_mouse_press(event(with_roi, **kwargs))

        assert with_roi._roi_drag_target is None

    def test_a_disabled_roi_cannot_be_dragged(self, with_roi):
        with_roi.roi_enabled = False

        with_roi._on_mouse_press(event(with_roi, 2.0))
        with_roi._on_mouse_move(event(with_roi, 2.0))

        assert with_roi._roi_drag_target is None and with_roi._roi_hovering_boundary is False

    def test_hovering_highlights_the_boundaries_and_leaving_restores_them(self, with_roi):
        with_roi._on_mouse_move(event(with_roi, 2.05))

        assert with_roi._roi_hovering_boundary is True and with_roi.cursor().shape() == Qt.CursorShape.SizeHorCursor
        assert with_roi._roi_start_line.get_linewidth() == 2.8 and with_roi._roi_end_line.get_linewidth() == 2.8

        with_roi._on_mouse_move(event(with_roi, 5.0))

        assert with_roi._roi_hovering_boundary is False and with_roi.cursor().shape() == Qt.CursorShape.ArrowCursor
        assert with_roi._roi_start_line.get_linewidth() == 2.2 and with_roi._roi_end_line.get_linewidth() == 2.2

    def test_moving_far_from_the_boundaries_changes_nothing(self, with_roi):
        with_roi._on_mouse_move(event(with_roi, 5.0))
        with_roi._on_mouse_move(event(with_roi, 5.0, inside=False))

        assert with_roi._roi_hovering_boundary is False and with_roi._roi_start_line.get_linewidth() == 2.2

    def test_dragging_moves_the_chosen_boundary(self, with_roi):
        with_roi._on_mouse_press(event(with_roi, 2.0))

        with_roi._on_mouse_move(event(with_roi, 3.0))

        assert with_roi._roi_drag_start == 3.0 and list(with_roi._roi_start_line.get_xdata()) == [3.0, 3.0]
        assert list(with_roi._roi_end_line.get_xdata()) == [8.0, 8.0]

    def test_dragging_is_limited_to_the_data_range(self, with_roi):
        with_roi._on_mouse_press(event(with_roi, 8.0))

        with_roi._on_mouse_move(event(with_roi, 50.0))

        assert with_roi._roi_drag_end == 10.0

    def test_dragging_past_the_other_boundary_swaps_their_roles(self, with_roi):
        with_roi._on_mouse_press(event(with_roi, 2.0))

        with_roi._on_mouse_move(event(with_roi, 9.0))

        assert list(with_roi._roi_start_line.get_xdata()) == [8.0, 8.0] and list(with_roi._roi_end_line.get_xdata()) == [9.0, 9.0]

    @pytest.mark.parametrize("kwargs", [dict(x=3.0, inside=False), dict(x=None)])
    def test_moves_outside_the_plot_are_ignored_while_dragging(self, with_roi, kwargs):
        with_roi._on_mouse_press(event(with_roi, 2.0))

        with_roi._on_mouse_move(event(with_roi, **kwargs))

        assert with_roi._roi_drag_start == 2.0

    def test_releasing_announces_the_new_region_once(self, with_roi):
        received = record(with_roi.roi_changed)
        with_roi._on_mouse_press(event(with_roi, 2.0))
        with_roi._on_mouse_move(event(with_roi, 3.0))

        with_roi._on_mouse_release(event(with_roi, 3.0))
        with_roi._on_mouse_release(event(with_roi, 3.0))

        assert received == [(3.0, 8.0)]
        assert with_roi._roi_drag_target is None and with_roi.cursor().shape() == Qt.CursorShape.ArrowCursor

    def test_a_swapped_region_is_announced_in_increasing_order(self, with_roi):
        received = record(with_roi.roi_changed)
        with_roi._on_mouse_press(event(with_roi, 2.0))
        with_roi._on_mouse_move(event(with_roi, 9.0))

        with_roi._on_mouse_release(event(with_roi, 9.0))

        assert received == [(8.0, 9.0)]

    def test_releasing_without_a_drag_does_nothing(self, with_roi):
        received = record(with_roi.roi_changed)

        with_roi._on_mouse_release(event(with_roi, 5.0))

        assert received == []


class TestDrawingWithoutADataset:
    @pytest.mark.parametrize("method, field", [
        ("_draw_raw_data", "raw_visible"), ("_draw_baseline", "baseline_visible"),
        ("_draw_corrected_data", "corrected_visible"), ("_draw_residual", "residual_visible"),
    ])
    def test_a_layer_without_a_dataset_draws_nothing(self, canvas, method, field):
        canvas.set_plot_settings(settings(**{field: True}), redraw=False)

        getattr(canvas, method)()

        assert canvas.axes.get_lines() == []

    def test_the_fit_needs_a_dataset(self, canvas, monkeypatch):
        from spectramap.gui import one_d_plot_canvas as canvas_module

        monkeypatch.setattr(canvas_module, "shows_fit", lambda view: True)
        canvas.set_plot_settings(settings(fit_visible=True), redraw=False)

        canvas._draw_fit()

        assert canvas.axes.get_lines() == []

    def test_the_components_need_a_dataset(self, canvas, monkeypatch):
        from spectramap.gui import one_d_plot_canvas as canvas_module

        monkeypatch.setattr(canvas_module, "shows_components", lambda view: True)
        canvas.set_plot_settings(settings(components_visible=True), redraw=False)

        canvas._draw_components()

        assert canvas.axes.get_lines() == []

    def test_the_roi_needs_a_dataset(self, canvas):
        canvas._draw_roi()

        assert canvas._roi_span is None and canvas._roi_start_line is None and canvas._roi_end_line is None

    def test_the_style_needs_a_dataset(self, canvas):
        before = canvas.axes.get_title()

        canvas._apply_plot_style()

        assert canvas.axes.get_title() == before

    def test_the_fill_needs_a_dataset(self, canvas):
        from types import SimpleNamespace

        canvas.fill_settings = SimpleNamespace(mode="Total fit")

        canvas._draw_fill()

        assert len(canvas.axes.collections) == 0

    def test_no_boundary_is_found_without_an_analysis_state(self, canvas):
        canvas.analysis_state = None

        assert canvas._nearest_roi_boundary(1.0) is None

    def test_a_drag_without_a_dataset_changes_nothing(self, canvas):
        from types import SimpleNamespace

        canvas.roi_enabled = True
        canvas._roi_drag_target = "start"
        before = canvas._roi_drag_start

        canvas._on_mouse_move(SimpleNamespace(inaxes=canvas.axes, xdata=1.0))

        assert canvas._roi_drag_target == "start" and canvas._roi_drag_start == before
