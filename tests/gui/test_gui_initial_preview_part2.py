# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The initial preview, last part: spectrum drawing, ROI editing, mouse handling, calibration and peaks."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from PySide6.QtCore import Qt

from spectramap.gui import initial_preview as module
from spectramap.gui.initial_preview import InitialPreviewPanel
from spectramap.gui.plot_theme import ROI_EDGE_COLOR

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 11)
SPECTRUM_LABEL = "Representative spectrum"


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def make_spectra():
    spectra = np.arange(2 * 3 * 11, dtype=float).reshape(2, 3, 11)
    spectra[0, 0, :] += 1000.0

    return spectra


def metadata():
    return SimpleNamespace(size_x=3, size_y=2, size_graph=11, x_axis_unit="cm-1", data_unit="counts")


def event(panel, x, y=1.0, inside=True):
    return SimpleNamespace(inaxes=panel.spectrum_axes if inside else object(), xdata=x, ydata=y)


def peak(peak_id, x, y=5.0, approved=True):
    return SimpleNamespace(peak_id=peak_id, x_position=x, y_position=y, approved=approved)


def calibration(offset=5.0, status="valid", shape=(2, 3)):
    return SimpleNamespace(offset=np.full(shape, offset), status=np.full(shape, status, dtype=object))


@pytest.fixture
def panel(qtbot):
    widget = InitialPreviewPanel()
    qtbot.addWidget(widget)

    return widget


@pytest.fixture
def loaded(panel, monkeypatch):
    panel.updates = []
    monkeypatch.setattr(panel, "update_representative_spectrum", lambda: panel.updates.append(True))
    panel.set_dataset(metadata(), AXIS, make_spectra())
    panel.updates.clear()
    panel.spectrum_axes.set_xlim(100.0, 200.0)

    return panel


@pytest.fixture
def drawn(panel):
    panel.set_dataset(metadata(), AXIS, make_spectra())

    return panel


def other_lines(panel):
    return [line for line in panel.spectrum_axes.get_lines() if line.get_label() != SPECTRUM_LABEL]


class TestSpectrumDrawing:
    def test_nothing_is_drawn_without_data(self, panel):
        panel.update_representative_spectrum()

        assert panel.spectrum_axes.get_lines() == [] and panel.spectrum_axes.get_title() == "Import a valid dataset to preview a spectrum"

    def test_the_median_spectrum_is_drawn_by_default(self, drawn):
        line = drawn.spectrum_axes.get_lines()[0]

        assert line.get_label() == SPECTRUM_LABEL and line.get_xdata().tolist() == AXIS.tolist()
        assert np.allclose(line.get_ydata(), np.median(make_spectra(), axis=(0, 1)))
        assert line.get_color() == "black" and line.get_linewidth() == 1.0

    def test_the_labels_and_grid(self, drawn):
        axes = drawn.spectrum_axes

        assert axes.get_title() == SPECTRUM_LABEL and axes.get_xlabel() == "cm-1" and axes.get_ylabel() == "counts"
        assert any(gridline.get_visible() for gridline in axes.get_xgridlines())

    def test_without_metadata_the_axes_get_default_labels(self, drawn):
        drawn.current_metadata = None

        drawn.update_representative_spectrum()

        assert drawn.spectrum_axes.get_xlabel() == "" and drawn.spectrum_axes.get_ylabel() == "Intensity"

    @pytest.mark.parametrize("mode", ["mean", "median"])
    def test_the_mode_selects_the_drawn_spectrum(self, drawn, mode):
        drawn.representative_mode = mode

        drawn.update_representative_spectrum()

        expected = np.mean(make_spectra(), axis=(0, 1)) if mode == "mean" else np.median(make_spectra(), axis=(0, 1))
        assert np.allclose(drawn.spectrum_axes.get_lines()[0].get_ydata(), expected)

    def test_the_selected_pixel_spectrum_can_be_drawn(self, drawn):
        drawn.representative_mode = "selected_pixel"
        drawn.selected_pixel = (1, 2)

        drawn.update_representative_spectrum()

        assert np.array_equal(drawn.spectrum_axes.get_lines()[0].get_ydata(), make_spectra()[1, 2, :])

    def test_a_missing_pixel_leaves_the_plot_alone(self, drawn):
        drawn.representative_mode = "selected_pixel"
        drawn.selected_pixel = None
        drawn.spectrum_axes.set_title("keep")

        drawn.update_representative_spectrum()

        assert drawn.spectrum_axes.get_title() == "keep"

    def test_a_user_zoom_is_kept(self, drawn):
        drawn._current_zoom_view = (120.0, 140.0, 1.0, 50.0)

        drawn.update_representative_spectrum()

        assert drawn.spectrum_axes.get_xlim() == (120.0, 140.0) and drawn.spectrum_axes.get_ylim() == (1.0, 50.0)

    def test_the_default_roi_handles_are_drawn_without_a_roi(self, drawn):
        handles = other_lines(drawn)

        assert sorted(float(line.get_xdata()[0]) for line in handles) == pytest.approx([110.0, 190.0])
        assert all(np.allclose(to_rgba(line.get_color()), to_rgba(ROI_EDGE_COLOR)) and line.get_linestyle() == "--" for line in handles)
        assert len(drawn.spectrum_axes.patches) == 0

    def test_a_visible_roi_is_drawn_with_shading(self, drawn):
        drawn.roi_start, drawn.roi_end, drawn.roi_visible = 120.0, 160.0, True

        drawn.update_representative_spectrum()

        assert sorted(float(line.get_xdata()[0]) for line in other_lines(drawn)) == [120.0, 160.0] and len(drawn.spectrum_axes.patches) == 1

    def test_a_hidden_roi_has_no_shading(self, drawn):
        drawn.roi_start, drawn.roi_end, drawn.roi_visible = 120.0, 160.0, False

        drawn.update_representative_spectrum()

        assert len(other_lines(drawn)) == 2 and len(drawn.spectrum_axes.patches) == 0

    def test_only_approved_peaks_are_marked(self, drawn):
        drawn.detected_peaks = [peak(1, 120.0), peak(2, 140.0, approved=False), peak(3, 160.0)]

        drawn.update_representative_spectrum()

        assert [text.get_text() for text in drawn.spectrum_axes.texts] == ["P1", "P3"]
        assert drawn.spectrum_axes.collections[0].get_offsets().tolist() == [[120.0, 5.0], [160.0, 5.0]]

    def test_without_approved_peaks_nothing_is_marked(self, drawn):
        drawn.detected_peaks = [peak(1, 120.0, approved=False)]

        drawn.update_representative_spectrum()

        assert len(drawn.spectrum_axes.texts) == 0 and len(drawn.spectrum_axes.collections) == 0

    def test_inspection_markers_survive_a_redraw(self, drawn):
        drawn._inspection_point = (110.0, 5.0, 110.0, 6.0)

        drawn.update_representative_spectrum()

        assert drawn._clicked_marker.get_marker() == "+" and drawn._nearest_marker.get_marker() == "o"
        assert len(drawn.spectrum_axes.get_lines()) == 5

    def test_without_an_inspection_nothing_is_added(self, drawn):
        drawn._redraw_inspection_markers()

        assert drawn._clicked_marker is None


class TestRefreshPreservingView:
    def test_the_view_is_restored_after_the_redraw(self, loaded, monkeypatch):
        monkeypatch.setattr(loaded, "update_representative_spectrum", lambda: loaded.spectrum_axes.set_xlim(0, 1))
        loaded.spectrum_axes.set_xlim(100.0, 200.0)
        loaded.spectrum_axes.set_ylim(5.0, 50.0)

        loaded._refresh_preserving_view()

        assert loaded.spectrum_axes.get_xlim() == (100.0, 200.0) and loaded.spectrum_axes.get_ylim() == (5.0, 50.0)

    def test_an_explicit_zoom_is_left_to_the_redraw(self, loaded, monkeypatch):
        monkeypatch.setattr(loaded, "update_representative_spectrum", lambda: loaded.spectrum_axes.set_xlim(0, 1))
        loaded._current_zoom_view = (150.0, 160.0, 1.0, 2.0)

        loaded._refresh_preserving_view()

        assert loaded.spectrum_axes.get_xlim() == (0.0, 1.0)

    def test_the_canvas_is_refreshed(self, loaded, monkeypatch):
        calls = []
        monkeypatch.setattr(loaded.canvas, "draw_idle", lambda: calls.append(True))

        loaded._refresh_preserving_view()

        assert loaded.updates == [True] and calls == [True]


class TestRoiEditing:
    @pytest.fixture
    def roi(self, loaded, monkeypatch):
        loaded.refreshes = []
        monkeypatch.setattr(loaded, "_refresh_preserving_view", lambda: loaded.refreshes.append(True))

        return loaded

    def test_without_data_nothing_happens(self, panel):
        received = record(panel.roi_changed)

        panel.set_roi(1.0, 2.0)

        assert panel.roi_start is None and received == []

    def test_an_roi_is_stored_shown_and_announced(self, roi):
        received = record(roi.roi_changed)

        roi.set_roi(120.0, 160.0)

        assert (roi.roi_start, roi.roi_end, roi.roi_visible) == (120.0, 160.0, True) and roi.refreshes == [True] and received == [(120.0, 160.0)]

    def test_reversed_bounds_are_put_in_order(self, roi):
        roi.set_roi(160.0, 120.0)

        assert (roi.roi_start, roi.roi_end) == (120.0, 160.0)

    def test_bounds_are_clamped_to_the_axis(self, roi):
        roi.set_roi(50.0, 500.0)

        assert (roi.roi_start, roi.roi_end) == (100.0, 200.0)

    def test_an_empty_roi_is_ignored(self, roi):
        received = record(roi.roi_changed)

        roi.set_roi(150.0, 150.0)

        assert roi.roi_start is None and roi.refreshes == [] and received == []

    def test_the_signal_can_be_suppressed(self, roi):
        received = record(roi.roi_changed)

        roi.set_roi(120.0, 160.0, emit_signal=False)

        assert roi.roi_start == 120.0 and received == []

    def test_clearing_the_roi_resets_it_and_announces_it(self, loaded):
        loaded.roi_start, loaded.roi_end, loaded.roi_visible, loaded._active_drag_handle = 120.0, 160.0, True, "left"
        received = record(loaded.roi_cleared)

        loaded.clear_roi()

        assert (loaded.roi_start, loaded.roi_end, loaded.roi_visible, loaded._active_drag_handle) == (None, None, False, None)
        assert loaded.updates == [True] and received == [()]

    def test_the_default_handles_sit_at_ten_and_ninety_percent(self, loaded, panel):
        assert loaded._default_roi_handles() == pytest.approx((110.0, 190.0))

    def test_there_are_no_default_handles_without_data(self, panel):
        assert panel._default_roi_handles() is None and panel._roi_handle_positions() is None

    def test_the_handle_positions_prefer_the_stored_roi(self, loaded):
        assert loaded._roi_handle_positions() == pytest.approx((110.0, 190.0))

        loaded.roi_start, loaded.roi_end = 130.0, 170.0

        assert loaded._roi_handle_positions() == (130.0, 170.0)

    @pytest.mark.parametrize("x, over", [(110.0, True), (111.4, True), (115.0, False), (188.7, True), (150.0, False)])
    def test_a_boundary_is_hit_within_one_and_a_half_percent_of_the_view(self, loaded, x, over):
        assert bool(loaded._is_over_roi_handle(x)) is over

    def test_there_is_no_handle_to_hit_without_data(self, panel):
        assert panel._is_over_roi_handle(110.0) is False


class TestHoverCursor:
    def cursor(self, panel):
        return panel.canvas.cursor().shape()

    def test_hovering_a_boundary_shows_a_resize_cursor(self, loaded):
        loaded._update_roi_hover_cursor(event(loaded, 111.0))

        assert bool(loaded._roi_hovering_handle) is True and self.cursor(loaded) == Qt.CursorShape.SizeHorCursor

    def test_leaving_it_restores_the_normal_cursor(self, loaded):
        loaded._update_roi_hover_cursor(event(loaded, 111.0))

        loaded._update_roi_hover_cursor(event(loaded, 150.0))

        assert bool(loaded._roi_hovering_handle) is False and self.cursor(loaded) == Qt.CursorShape.ArrowCursor

    def test_leaving_it_in_zoom_mode_restores_the_cross(self, loaded):
        loaded._roi_hovering_handle = True
        loaded.interaction_mode = "zoom"

        loaded._update_roi_hover_cursor(event(loaded, 150.0))

        assert self.cursor(loaded) == Qt.CursorShape.CrossCursor

    @pytest.mark.parametrize("change", [
        lambda p: setattr(p, "interaction_mode", "zoom"),
        lambda p: setattr(p, "manual_peak_selection_active", True),
        lambda p: setattr(p, "_active_drag_handle", "left"),
    ])
    def test_hovering_is_ignored_in_other_states(self, loaded, change):
        change(loaded)

        loaded._update_roi_hover_cursor(event(loaded, 111.0))

        assert bool(loaded._roi_hovering_handle) is False

    def test_hovering_outside_the_plot_is_ignored(self, loaded):
        loaded._update_roi_hover_cursor(event(loaded, 111.0, inside=False))
        loaded._update_roi_hover_cursor(event(loaded, None))

        assert bool(loaded._roi_hovering_handle) is False

    def test_an_unchanged_state_does_not_touch_the_cursor(self, loaded):
        loaded.canvas.setCursor(Qt.CursorShape.WaitCursor)

        loaded._update_roi_hover_cursor(event(loaded, 150.0))

        assert self.cursor(loaded) == Qt.CursorShape.WaitCursor


class TestMousePress:
    def test_clicks_outside_the_plot_are_ignored(self, loaded):
        received = record(loaded.peak_clicked)
        loaded.manual_peak_selection_active = True

        loaded._on_plot_press(event(loaded, 150.0, inside=False))
        loaded._on_plot_press(event(loaded, None))

        assert received == [] and loaded.manual_peak_selection_active is True

    def test_a_manual_peak_click_is_announced_once(self, loaded):
        received = record(loaded.peak_clicked)
        loaded.manual_peak_selection_active = True

        loaded._on_plot_press(event(loaded, 151.0))

        assert received == [(151.0,)] and loaded.manual_peak_selection_active is False and loaded.interaction_mode == "normal"

    def test_zoom_mode_starts_a_rectangle(self, loaded):
        loaded._set_interaction_mode("zoom")

        loaded._on_plot_press(event(loaded, 150.0, 5.0))

        assert loaded._zoom_press_data == (150.0, 5.0)

    def test_inspect_mode_shows_the_coordinates(self, loaded, monkeypatch):
        calls = []
        monkeypatch.setattr(loaded, "_show_coordinate_inspection", calls.append)
        loaded._set_interaction_mode("inspect")
        click = event(loaded, 150.0)

        loaded._on_plot_press(click)

        assert calls == [click]

    @pytest.mark.parametrize("x, handle", [(111.0, "left"), (189.0, "right"), (110.0, "left"), (190.0, "right")])
    def test_pressing_a_default_boundary_starts_dragging_it(self, loaded, x, handle):
        loaded._on_plot_press(event(loaded, x))

        assert loaded._active_drag_handle == handle
        assert (loaded.roi_start, loaded.roi_end) == pytest.approx((110.0, 190.0))

    def test_pressing_elsewhere_does_nothing(self, loaded):
        loaded._on_plot_press(event(loaded, 150.0))

        assert loaded._active_drag_handle is None and loaded.roi_start is None

    def test_a_stored_roi_can_be_dragged(self, loaded):
        loaded.roi_start, loaded.roi_end = 130.0, 170.0

        loaded._on_plot_press(event(loaded, 171.0))

        assert loaded._active_drag_handle == "right" and (loaded.roi_start, loaded.roi_end) == (130.0, 170.0)

    def test_the_nearer_boundary_wins(self, loaded):
        loaded.roi_start, loaded.roi_end = 130.0, 131.0

        loaded._on_plot_press(event(loaded, 130.8))

        assert loaded._active_drag_handle == "right"

    def test_nothing_can_be_dragged_without_data(self, panel):
        panel._on_plot_press(event(panel, 150.0))

        assert panel._active_drag_handle is None


class TestMouseMotion:
    @pytest.fixture
    def dragging(self, loaded, monkeypatch):
        loaded.roi_start, loaded.roi_end = 130.0, 170.0
        loaded._active_drag_handle = "left"
        loaded.clock = [10.0]
        monkeypatch.setattr(module.time, "monotonic", lambda: loaded.clock[0])

        return loaded

    def test_the_left_boundary_follows_the_mouse(self, dragging):
        dragging._on_plot_motion(event(dragging, 140.0))

        assert dragging.roi_start == 140.0 and dragging.roi_visible is True and dragging.updates == [True]

    def test_the_right_boundary_follows_the_mouse(self, dragging):
        dragging._active_drag_handle = "right"

        dragging._on_plot_motion(event(dragging, 180.0))

        assert dragging.roi_end == 180.0

    @pytest.mark.parametrize("handle, x, attribute, expected", [("left", -5.0, "roi_start", 100.0), ("right", 999.0, "roi_end", 200.0)])
    def test_the_boundaries_stay_within_the_axis(self, dragging, handle, x, attribute, expected):
        dragging._active_drag_handle = handle

        dragging._on_plot_motion(event(dragging, x))

        assert getattr(dragging, attribute) == expected

    def test_the_boundaries_cannot_cross(self, dragging):
        dragging._on_plot_motion(event(dragging, 185.0))

        assert dragging.roi_start == pytest.approx(170.0) and dragging.roi_start <= dragging.roi_end

        dragging._active_drag_handle = "right"
        dragging._on_plot_motion(event(dragging, 120.0))

        assert dragging.roi_end == pytest.approx(dragging.roi_start)

    def test_redraws_are_throttled(self, dragging):
        dragging._on_plot_motion(event(dragging, 140.0))
        dragging.clock[0] = 10.01
        dragging._on_plot_motion(event(dragging, 141.0))

        assert dragging.updates == [True] and dragging.roi_start == 141.0

        dragging.clock[0] = 10.1
        dragging._on_plot_motion(event(dragging, 142.0))

        assert dragging.updates == [True, True]

    def test_without_a_drag_nothing_moves(self, dragging):
        dragging._active_drag_handle = None

        dragging._on_plot_motion(event(dragging, 140.0))

        assert dragging.roi_start == 130.0 and dragging.updates == []

    def test_motion_outside_the_plot_is_ignored(self, dragging):
        dragging._on_plot_motion(event(dragging, 140.0, inside=False))
        dragging._on_plot_motion(event(dragging, None))

        assert dragging.roi_start == 130.0

    def test_a_drag_without_a_roi_is_ignored(self, dragging):
        dragging.roi_start = None

        dragging._on_plot_motion(event(dragging, 140.0))

        assert dragging.updates == []

    def test_the_zoom_rectangle_follows_the_mouse(self, loaded, monkeypatch):
        calls = []
        monkeypatch.setattr(loaded, "_update_zoom_rectangle", calls.append)
        loaded.interaction_mode = "zoom"
        move = event(loaded, 140.0)

        loaded._on_plot_motion(move)
        loaded._zoom_press_data = (1.0, 1.0)
        loaded._on_plot_motion(move)

        assert calls == [move]

    def test_motion_updates_the_hover_cursor(self, loaded):
        loaded._on_plot_motion(event(loaded, 111.0))

        assert bool(loaded._roi_hovering_handle) is True


class TestMouseRelease:
    def test_a_zoom_release_inside_the_plot_applies_the_zoom(self, loaded, monkeypatch):
        finished, cancelled = [], []
        monkeypatch.setattr(loaded, "_finish_zoom_rectangle", finished.append)
        monkeypatch.setattr(loaded, "_cancel_zoom_rectangle", lambda: cancelled.append(True))
        loaded.interaction_mode = "zoom"
        loaded._zoom_press_data = (1.0, 1.0)
        release = event(loaded, 150.0)

        loaded._on_plot_release(release)

        assert finished == [release] and cancelled == []

    @pytest.mark.parametrize("press, inside, x", [(None, True, 150.0), ((1.0, 1.0), False, 150.0), ((1.0, 1.0), True, None)])
    def test_other_zoom_releases_cancel_the_rectangle(self, loaded, monkeypatch, press, inside, x):
        finished, cancelled = [], []
        monkeypatch.setattr(loaded, "_finish_zoom_rectangle", finished.append)
        monkeypatch.setattr(loaded, "_cancel_zoom_rectangle", lambda: cancelled.append(True))
        loaded.interaction_mode = "zoom"
        loaded._zoom_press_data = press

        loaded._on_plot_release(event(loaded, x, inside=inside))

        assert finished == [] and cancelled == [True]

    def test_releasing_a_dragged_boundary_announces_the_roi(self, loaded):
        received = record(loaded.roi_changed)
        loaded.roi_start, loaded.roi_end, loaded._active_drag_handle = 130.0, 170.0, "left"

        loaded._on_plot_release(event(loaded, 150.0))

        assert loaded._active_drag_handle is None and loaded.updates == [True] and received == [(130.0, 170.0)]

    def test_releasing_a_drag_without_a_roi_announces_nothing(self, loaded):
        received = record(loaded.roi_changed)
        loaded._active_drag_handle = "left"

        loaded._on_plot_release(event(loaded, 150.0))

        assert loaded._active_drag_handle is None and received == []

    def test_an_idle_release_does_nothing(self, loaded):
        loaded._on_plot_release(event(loaded, 150.0))

        assert loaded.updates == []


class TestCalibration:
    @pytest.fixture
    def calibrating(self, loaded, monkeypatch):
        loaded.refreshes = []
        monkeypatch.setattr(loaded, "_refresh_preserving_view", lambda: loaded.refreshes.append(True))

        return loaded

    def test_a_valid_offset_shifts_the_axis(self, calibrating):
        calibrating.apply_axis_calibration(calibration(5.0))

        assert calibrating.current_spectral_axis.tolist() == (AXIS + 5.0).tolist() and calibrating.axis_is_calibrated is True
        assert calibrating.raw_spectral_axis.tolist() == AXIS.tolist() and calibrating.axis_state_label.text() == "Axis: calibrated"
        assert calibrating.refreshes == [True]

    @pytest.mark.parametrize("prepare", [
        lambda p: setattr(p, "selected_pixel", None),
        lambda p: setattr(p, "current_spectra", None),
        lambda p: setattr(p, "raw_spectral_axis", None),
    ])
    def test_missing_state_is_a_no_op(self, calibrating, prepare):
        prepare(calibrating)

        calibrating.apply_axis_calibration(calibration(5.0))

        assert calibrating.axis_is_calibrated is False and calibrating.refreshes == []

    def test_a_missing_map_is_a_no_op(self, calibrating):
        calibrating.apply_axis_calibration(None)

        assert calibrating.axis_is_calibrated is False

    @pytest.mark.parametrize("cal", [calibration(5.0, status="failed"), calibration(np.nan), calibration(5.0, shape=(1, 1)), calibration(5.0, shape=(2, 1))])
    def test_unusable_calibrations_are_ignored(self, calibrating, cal):
        calibrating.apply_axis_calibration(cal)

        assert calibrating.axis_is_calibrated is False and calibrating.current_spectral_axis.tolist() == AXIS.tolist()

    def test_the_peak_positions_move_with_the_axis(self, calibrating):
        first, second = peak(1, 150.0), peak(2, 170.0)
        calibrating.detected_peaks = [first, second]

        calibrating.apply_axis_calibration(calibration(5.0))

        assert (first.x_position, second.x_position) == (155.0, 175.0) and (first.raw_x_position, second.raw_x_position) == (150.0, 170.0)

    def test_calibrating_again_does_not_add_the_offsets(self, calibrating):
        first = peak(1, 150.0)
        calibrating.detected_peaks = [first]

        calibrating.apply_axis_calibration(calibration(5.0))
        calibrating.apply_axis_calibration(calibration(10.0))

        assert first.x_position == 160.0 and calibrating.current_spectral_axis.tolist() == (AXIS + 10.0).tolist()

    def test_a_reference_peak_is_pinned_to_its_known_position(self, calibrating):
        first, second = peak(1, 150.0), peak(2, 170.0)
        calibrating.detected_peaks = [first, second]

        calibrating.apply_axis_calibration(calibration(5.0), selected_reference_peak_id=2, known_reference_position=171.5)

        assert (first.x_position, second.x_position) == (155.0, 171.5)

    def test_both_reference_values_are_needed_to_pin_a_peak(self, calibrating):
        first = peak(1, 150.0)
        calibrating.detected_peaks = [first]

        calibrating.apply_axis_calibration(calibration(5.0), selected_reference_peak_id=1)

        assert first.x_position == 155.0

    def test_undoing_restores_the_raw_axis_and_peaks(self, calibrating):
        first, second = peak(1, 150.0), peak(2, 170.0)
        calibrating.detected_peaks = [first, second]
        calibrating.apply_axis_calibration(calibration(5.0))
        calibrating.refreshes.clear()

        calibrating.undo_axis_calibration()

        assert calibrating.current_spectral_axis.tolist() == AXIS.tolist() and calibrating.current_spectral_axis is not calibrating.raw_spectral_axis
        assert calibrating.axis_is_calibrated is False and (first.x_position, second.x_position) == (150.0, 170.0)
        assert calibrating.axis_state_label.text() == "Axis: raw" and calibrating.refreshes == [True]

    def test_undoing_leaves_uncalibrated_peaks_alone(self, calibrating):
        first = peak(1, 150.0)
        calibrating.detected_peaks = [first]

        calibrating.undo_axis_calibration()

        assert first.x_position == 150.0 and not hasattr(first, "raw_x_position")

    def test_undoing_without_data_does_nothing(self, panel):
        panel.undo_axis_calibration()

        assert panel.current_spectral_axis is None

    def test_the_axis_label_reflects_the_state(self, panel):
        panel.axis_is_calibrated = True
        panel._update_axis_state_label()

        assert panel.axis_state_label.text() == "Axis: calibrated" and "#2a9d8f" in panel.axis_state_label.styleSheet()

        panel.axis_is_calibrated = False
        panel._update_axis_state_label()

        assert panel.axis_state_label.text() == "Axis: raw" and "RGBA" in panel.axis_state_label.styleSheet()


class TestPeaksAndClearing:
    def test_detected_peaks_are_stored_as_a_copy_and_drawn(self, loaded):
        peaks = [peak(1, 150.0)]

        loaded.set_detected_peaks(peaks)

        assert loaded.detected_peaks == peaks and loaded.detected_peaks is not peaks and loaded.updates == [True]

    def test_the_peaks_can_be_cleared(self, loaded):
        loaded.detected_peaks = [peak(1, 150.0)]

        loaded.clear_detected_peaks()

        assert loaded.detected_peaks == [] and loaded.updates == [True]

    def test_manual_peak_selection_can_be_started(self, loaded):
        loaded.start_manual_peak_selection()

        assert loaded.manual_peak_selection_active is True

    def test_manual_selection_starts_in_normal_mode(self, loaded):
        loaded.start_manual_peak_selection()

        assert loaded.interaction_mode == "normal" and loaded.manual_peak_selection_active is True

    def test_a_click_adds_a_peak_and_ends_the_selection(self, loaded):
        from types import SimpleNamespace

        received = []
        loaded.peak_clicked.connect(received.append)
        loaded.start_manual_peak_selection()

        loaded._on_plot_press(SimpleNamespace(inaxes=loaded.spectrum_axes, xdata=1500.0))

        assert received == [1500.0] and loaded.manual_peak_selection_active is False and loaded.interaction_mode == "normal"

    def test_a_click_outside_the_plot_keeps_the_selection_waiting(self, loaded):
        from types import SimpleNamespace

        received = []
        loaded.peak_clicked.connect(received.append)
        loaded.start_manual_peak_selection()

        loaded._on_plot_press(SimpleNamespace(inaxes=None, xdata=None))

        assert received == [] and loaded.manual_peak_selection_active is True

    def test_returning_to_normal_mode_cancels_the_selection(self, loaded):
        loaded.start_manual_peak_selection()

        loaded._set_interaction_mode("normal")

        assert loaded.manual_peak_selection_active is False

    def test_starting_manual_selection_leaves_zoom_mode(self, loaded):
        loaded._set_interaction_mode("zoom")

        loaded.start_manual_peak_selection()

        assert loaded.interaction_mode == "normal" and not loaded.zoom_in_button.isChecked()

    def test_the_coordinate_fields_can_be_cleared(self, panel):
        for edit in (panel.clicked_x_edit, panel.clicked_y_edit, panel.nearest_x_edit, panel.nearest_intensity_edit):
            edit.setText("1")

        panel._clear_coordinate_fields()

        assert all(edit.text() == "" for edit in (panel.clicked_x_edit, panel.clicked_y_edit, panel.nearest_x_edit, panel.nearest_intensity_edit))

    def test_turning_inspection_off_returns_to_normal_mode(self, panel):
        panel.inspect_button.setChecked(True)
        panel._on_inspect_toggled()

        assert panel.interaction_mode == "inspect"

        panel.inspect_button.setChecked(False)
        panel._on_inspect_toggled()

        assert panel.interaction_mode == "normal"

    def test_resetting_the_view_without_spectrum_values_changes_nothing(self, panel, monkeypatch):
        import numpy as np

        panel.current_spectral_axis = np.arange(5.0)
        monkeypatch.setattr(panel, "_get_active_spectrum_values", lambda: None)
        before = panel.spectrum_axes.get_xlim()

        panel.reset_view()

        assert panel.spectrum_axes.get_xlim() == before

    @pytest.mark.parametrize("error", [ValueError, AttributeError])
    def test_a_zoom_rectangle_that_cannot_be_removed_is_dropped(self, panel, error):
        from types import SimpleNamespace

        def remove():
            raise error("gone")

        panel._zoom_rectangle = SimpleNamespace(remove=remove)
        panel._zoom_press_data = (1.0, 2.0)

        panel._cancel_zoom_rectangle()

        assert panel._zoom_rectangle is None and panel._zoom_press_data is None

    def test_no_roi_handles_are_drawn_without_a_spectrum(self, panel, monkeypatch):
        panel.roi_start = None
        panel.roi_end = None
        monkeypatch.setattr(panel, "_default_roi_handles", lambda: None)

        panel._draw_roi_artists()

        assert panel.spectrum_axes.get_lines() == []

    def test_the_preview_can_be_cleared(self, drawn):
        drawn.roi_start, drawn.roi_end, drawn.roi_visible, drawn._active_drag_handle = 120.0, 160.0, True, "left"
        drawn.detected_peaks = [peak(1, 150.0)]
        drawn.axis_is_calibrated = True
        drawn.representative_mode = "mean"
        drawn._zoom_history.append((1, 2, 3, 4))
        drawn._current_zoom_view = (1, 2, 3, 4)
        drawn._inspection_point = (1, 2, 3, 4)
        drawn.clicked_x_edit.setText("5")
        drawn._set_interaction_mode("zoom")

        drawn.clear_preview()

        assert drawn.current_spectra is None and drawn.current_spectral_axis is None and drawn.raw_spectral_axis is None
        assert drawn.current_metadata is None and drawn._mean_spectrum is None and drawn._median_spectrum is None
        assert drawn.selected_pixel is None and drawn.representative_mode == "median" and drawn.axis_is_calibrated is False
        assert (drawn.roi_start, drawn.roi_end, drawn.roi_visible, drawn._active_drag_handle) == (None, None, False, None)
        assert drawn.detected_peaks == [] and drawn.interaction_mode == "normal" and drawn._zoom_history == []
        assert drawn._current_zoom_view is None and drawn._inspection_point is None and drawn.clicked_x_edit.text() == ""
        assert drawn.axis_state_label.text() == "Axis: raw" and drawn.spectrum_axes.get_lines() == []
        assert drawn.spectrum_axes.get_title() == "Import a valid dataset to preview a spectrum"
        assert (drawn.grid_canvas.size_x, drawn.grid_canvas.size_y) == (0, 0)

    def test_picking_a_pixel_announces_the_mode_change(self, loaded):
        received = record(loaded.representative_mode_changed)

        loaded._on_pixel_clicked(0, 2)

        assert received == [("selected_pixel",)]
