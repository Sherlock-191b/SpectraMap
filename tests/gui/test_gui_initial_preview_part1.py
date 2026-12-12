# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The initial preview, first part: the representative grid canvas, interaction modes, zoom, inspection and dataset loading."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

from spectramap.gui.initial_preview import InitialPreviewPanel, RepresentativeGridCanvas

pytestmark = pytest.mark.gui

AXIS = np.linspace(100.0, 200.0, 11)


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))

    return received


def make_spectra():
    spectra = np.arange(2 * 3 * 11, dtype=float).reshape(2, 3, 11)
    spectra[0, 0, :] += 1000.0

    return spectra


def metadata(size_x=3, size_y=2):
    return SimpleNamespace(size_x=size_x, size_y=size_y, size_graph=11, x_axis_unit="cm-1", data_unit="counts")


@pytest.fixture
def grid(qtbot):
    canvas = RepresentativeGridCanvas()
    qtbot.addWidget(canvas)

    return canvas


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

    return panel


class TestGridCanvas:
    def test_it_starts_empty(self, grid):
        assert (grid.size_x, grid.size_y, grid.selected_row, grid.selected_column) == (0, 0, None, None) and not grid.axes.axison

    def test_a_grid_selects_its_centre_cell_by_default(self, grid):
        grid.set_grid(5, 3, "median")

        assert (grid.size_x, grid.size_y) == (5, 3) and (grid.selected_row, grid.selected_column) == (1, 2)

    def test_the_image_covers_the_grid(self, grid):
        grid.set_grid(5, 3, "median")

        assert tuple(grid.axes.images[0].get_extent()) == (0, 5, 0, 3)
        assert grid.axes.get_xticks().size == 0 and grid.axes.get_yticks().size == 0

    @pytest.mark.parametrize("mode, title", [
        ("mean", "Mean: all pixels"), ("median", "Median: all pixels"), ("selected_pixel", "Selected pixel"), ("other", "Representative pixels"),
    ])
    def test_the_title_names_the_mode(self, grid, mode, title):
        grid.set_grid(4, 4, mode)

        assert grid.axes.get_title() == title

    def test_selected_pixel_mode_is_white_with_a_highlighted_cell(self, grid):
        grid.set_grid(4, 3, "selected_pixel", (2, 1))

        patch = grid.axes.patches[0]
        assert np.allclose(grid.axes.images[0].get_cmap()(0), to_rgba("white")) and len(grid.axes.patches) == 1
        assert isinstance(patch, Rectangle) and patch.get_xy() == (1, 2) and (patch.get_width(), patch.get_height()) == (1.0, 1.0)

    def test_other_modes_are_tinted_without_a_highlight(self, grid):
        grid.set_grid(4, 3, "mean")

        assert np.allclose(grid.axes.images[0].get_cmap()(0), to_rgba("#8ecae6")) and len(grid.axes.patches) == 0

    @pytest.mark.parametrize("size_x, size_y", [(0, 3), (3, 0), (-1, -1)])
    def test_an_empty_grid_clears_the_canvas(self, grid, size_x, size_y):
        grid.set_grid(4, 4, "mean")

        grid.set_grid(size_x, size_y, "mean")

        assert (grid.size_x, grid.size_y, grid.selected_row) == (0, 0, None) and not grid.axes.axison

    def test_sizes_may_be_given_as_numbers_in_text(self, grid):
        grid.set_grid("4", "3", "mean")

        assert (grid.size_x, grid.size_y) == (4, 3)

    def test_highlighting_again_replaces_the_old_patch(self, grid):
        grid.set_grid(4, 3, "selected_pixel", (2, 1))
        grid.selected_row, grid.selected_column = 0, 3

        grid._highlight_selected_cell()

        assert len(grid.axes.patches) == 1 and grid.axes.patches[0].get_xy() == (3, 0)

    @pytest.mark.parametrize("error", [ValueError, AttributeError])
    def test_a_highlight_that_cannot_be_removed_is_replaced(self, grid, error):
        from types import SimpleNamespace

        def remove():
            raise error("gone")

        grid.selected_row, grid.selected_column = 1, 2
        grid._highlight_patch = SimpleNamespace(remove=remove)

        grid._highlight_selected_cell()

        assert len(grid.axes.patches) == 1 and grid.axes.patches[0].get_xy() == (2, 1)

    def test_nothing_is_highlighted_without_a_selection(self, grid):
        grid._highlight_selected_cell()

        assert len(grid.axes.patches) == 0

    def click(self, grid, x, y, inside=True):
        return SimpleNamespace(inaxes=grid.axes if inside else object(), xdata=x, ydata=y)

    def test_a_click_selects_the_cell_and_announces_it(self, grid):
        grid.set_grid(4, 3, "mean")
        received = record(grid.pixel_clicked)

        grid._on_mouse_press(self.click(grid, 2.7, 1.2))

        assert received == [(1, 2)] and (grid.selected_row, grid.selected_column) == (1, 2)
        assert len(grid.axes.patches) == 1 and grid.axes.patches[0].get_xy() == (2, 1)

    @pytest.mark.parametrize("x, y, inside", [(2.0, 1.0, False), (None, 1.0, True), (2.0, None, True), (4.5, 1.0, True), (1.0, 3.2, True)])
    def test_clicks_outside_the_grid_are_ignored(self, grid, x, y, inside):
        grid.set_grid(4, 3, "mean")
        received = record(grid.pixel_clicked)

        grid._on_mouse_press(self.click(grid, x, y, inside))

        assert received == [] and (grid.selected_row, grid.selected_column) == (1, 2)

    def test_clearing_resets_the_selection(self, grid):
        grid.set_grid(4, 3, "mean")

        grid.clear_grid()

        assert (grid.size_x, grid.size_y, grid.selected_row, grid.selected_column) == (0, 0, None, None)


class TestConstruction:
    def test_the_initial_state(self, panel):
        assert panel.representative_mode == "median" and panel.interaction_mode == "normal" and panel.axis_is_calibrated is False
        assert (panel.roi_start, panel.roi_end, panel.roi_visible) == (None, None, False)
        assert panel.detected_peaks == [] and panel.manual_peak_selection_active is False and panel.selected_pixel is None
        assert isinstance(panel.grid_canvas, RepresentativeGridCanvas)

    def test_the_tool_buttons(self, panel):
        assert panel.tool_panel.minimumWidth() == 104 and panel.tool_panel.maximumWidth() == 104
        assert panel.zoom_in_button.isCheckable() and panel.inspect_button.isCheckable()
        assert not panel.zoom_back_button.isCheckable() and not panel.reset_view_button.isCheckable()
        assert "Zoom" in panel.zoom_in_button.text() and "Back" in panel.zoom_back_button.text()
        assert "Fit" in panel.reset_view_button.text() and "Inspect" in panel.inspect_button.text()
        assert "Rectangle zoom" in panel.zoom_in_button.toolTip() and "Zoom back" in panel.zoom_back_button.toolTip()
        assert "Fit spectrum" in panel.reset_view_button.toolTip() and "Coordinate inspection" in panel.inspect_button.toolTip()

    def test_the_coordinate_fields(self, panel):
        edits = (panel.clicked_x_edit, panel.clicked_y_edit, panel.nearest_x_edit, panel.nearest_intensity_edit)

        assert all(edit.isReadOnly() and edit.minimumWidth() == 105 for edit in edits)
        assert [edit.placeholderText() for edit in edits] == ["Clicked X", "Clicked Y", "Nearest X", "Nearest intensity"]
        assert panel.coordinate_group.title() == "Coordinate inspection" and "Axis" in panel.axis_state_label.text()
        assert panel.copy_sample_button.text() == "Copy nearest sample"


class TestInteractionModes:
    def cursor(self, panel):
        return panel.canvas.cursor().shape()

    def test_zoom_mode_is_exclusive_and_uses_a_cross_cursor(self, panel):
        panel._set_interaction_mode("zoom")

        assert panel.interaction_mode == "zoom" and panel.zoom_in_button.isChecked() and not panel.inspect_button.isChecked()
        assert self.cursor(panel) == Qt.CursorShape.CrossCursor

    def test_inspect_mode_is_exclusive_and_uses_a_cross_cursor(self, panel):
        panel._set_interaction_mode("inspect")

        assert panel.interaction_mode == "inspect" and panel.inspect_button.isChecked() and not panel.zoom_in_button.isChecked()
        assert self.cursor(panel) == Qt.CursorShape.CrossCursor

    def test_normal_mode_restores_the_arrow_and_stops_peak_picking(self, panel):
        panel._set_interaction_mode("zoom")
        panel.manual_peak_selection_active = True

        panel._set_interaction_mode("normal")

        assert panel.interaction_mode == "normal" and self.cursor(panel) == Qt.CursorShape.ArrowCursor
        assert not panel.zoom_in_button.isChecked() and panel.manual_peak_selection_active is False

    def test_unknown_modes_are_ignored(self, panel):
        panel._set_interaction_mode("zoom")

        panel._set_interaction_mode("draw")

        assert panel.interaction_mode == "zoom"

    def test_the_buttons_toggle_their_modes(self, panel):
        panel.zoom_in_button.click()

        assert panel.interaction_mode == "zoom"

        panel.zoom_in_button.click()

        assert panel.interaction_mode == "normal"

        panel.inspect_button.click()
        panel.zoom_in_button.click()

        assert panel.interaction_mode == "zoom" and not panel.inspect_button.isChecked()

    def test_leaving_zoom_removes_the_preview_rectangle(self, panel):
        removed = []
        panel._zoom_rectangle = SimpleNamespace(remove=lambda: removed.append(True))
        panel._zoom_press_data = (1.0, 2.0)

        panel._set_interaction_mode("inspect")

        assert removed == [True] and panel._zoom_rectangle is None and panel._zoom_press_data is None

    def test_leaving_inspect_removes_the_markers(self, panel):
        removed = []
        panel._clicked_marker = SimpleNamespace(remove=lambda: removed.append("clicked"))
        panel._nearest_marker = SimpleNamespace(remove=lambda: removed.append("nearest"))

        panel._set_interaction_mode("zoom")

        assert removed == ["clicked", "nearest"] and panel._clicked_marker is None and panel._nearest_marker is None

    def test_markers_that_cannot_be_removed_are_forgotten(self, panel):
        def fail():
            raise ValueError("already gone")

        panel._clicked_marker = SimpleNamespace(remove=fail)

        panel._clear_inspection_markers()

        assert panel._clicked_marker is None


class TestZoomHistory:
    def test_the_current_view_is_stored_once(self, panel):
        panel.spectrum_axes.set_xlim(10, 20)
        panel.spectrum_axes.set_ylim(1, 2)

        panel._capture_current_view()
        panel._capture_current_view()

        assert panel._zoom_history == [(10.0, 20.0, 1.0, 2.0)]

    def test_zooming_back_restores_the_previous_view(self, panel):
        panel.spectrum_axes.set_xlim(10, 20)
        panel.spectrum_axes.set_ylim(1, 2)
        panel._capture_current_view()
        panel.spectrum_axes.set_xlim(30, 40)
        panel.spectrum_axes.set_ylim(5, 6)

        panel.zoom_back()

        assert panel.spectrum_axes.get_xlim() == (10.0, 20.0) and panel.spectrum_axes.get_ylim() == (1.0, 2.0)
        assert panel._current_zoom_view == (10.0, 20.0, 1.0, 2.0) and panel._zoom_history == []

    def test_zooming_back_without_history_redraws_the_whole_spectrum(self, panel, monkeypatch):
        calls = []
        monkeypatch.setattr(panel, "update_representative_spectrum", lambda: calls.append(True))
        panel._current_zoom_view = (1, 2, 3, 4)

        panel.zoom_back()

        assert calls == [True] and panel._current_zoom_view is None

    def test_the_back_button_steps_back(self, panel):
        panel.spectrum_axes.set_xlim(10, 20)
        panel._capture_current_view()
        panel.spectrum_axes.set_xlim(30, 40)

        panel.zoom_back_button.click()

        assert panel.spectrum_axes.get_xlim() == (10.0, 20.0)

    def test_fitting_without_data_does_nothing(self, panel):
        panel.reset_view()

        assert panel._zoom_history == [] and panel._current_zoom_view is None

    def test_fitting_shows_the_whole_spectrum_with_padding(self, loaded):
        loaded.reset_view()

        spectrum = loaded._median_spectrum
        low, high = float(spectrum.min()), float(spectrum.max())
        padding = 0.05 * (high - low)
        assert loaded.spectrum_axes.get_xlim() == (100.0, 200.0)
        assert loaded.spectrum_axes.get_ylim() == pytest.approx((low - padding, high + padding))
        assert loaded._current_zoom_view == pytest.approx((100.0, 200.0, low - padding, high + padding)) and len(loaded._zoom_history) == 1

    def test_the_fit_button_resets_the_view(self, loaded):
        loaded.spectrum_axes.set_xlim(120, 130)

        loaded.reset_view_button.click()

        assert loaded.spectrum_axes.get_xlim() == (100.0, 200.0)

    def test_nothing_is_fitted_without_finite_data(self, loaded):
        loaded._median_spectrum = np.full(11, np.nan)

        loaded.reset_view()

        assert loaded._current_zoom_view is None


class TestRectangleZoom:
    def event(self, x, y):
        return SimpleNamespace(xdata=x, ydata=y)

    def test_pressing_starts_a_preview_rectangle(self, panel):
        panel._start_zoom_rectangle(self.event(1.0, 2.0))

        assert panel._zoom_press_data == (1.0, 2.0) and isinstance(panel._zoom_rectangle, Rectangle) and panel._zoom_rectangle in panel.spectrum_axes.patches

    def test_dragging_resizes_the_rectangle_in_any_direction(self, panel):
        panel._start_zoom_rectangle(self.event(5.0, 5.0))

        panel._update_zoom_rectangle(self.event(2.0, 9.0))

        assert panel._zoom_rectangle.get_xy() == (2.0, 5.0) and (panel._zoom_rectangle.get_width(), panel._zoom_rectangle.get_height()) == (3.0, 4.0)

    def test_dragging_without_a_start_does_nothing(self, panel):
        panel._update_zoom_rectangle(self.event(1.0, 1.0))
        panel._finish_zoom_rectangle(self.event(1.0, 1.0))

        assert panel._zoom_rectangle is None and panel._current_zoom_view is None

    def test_releasing_zooms_to_the_rectangle(self, panel):
        panel.spectrum_axes.set_xlim(0, 100)
        panel.spectrum_axes.set_ylim(0, 10)
        panel._start_zoom_rectangle(self.event(40.0, 8.0))

        panel._finish_zoom_rectangle(self.event(20.0, 2.0))

        assert panel.spectrum_axes.get_xlim() == (20.0, 40.0) and panel.spectrum_axes.get_ylim() == (2.0, 8.0)
        assert panel._current_zoom_view == (20.0, 40.0, 2.0, 8.0) and panel._zoom_history == [(0.0, 100.0, 0.0, 10.0)]
        assert panel._zoom_rectangle is None and len(panel.spectrum_axes.patches) == 0

    @pytest.mark.parametrize("end", [(40.0, 2.0), (20.0, 8.0)])
    def test_a_flat_rectangle_does_not_zoom(self, panel, end):
        panel.spectrum_axes.set_xlim(0, 100)
        panel.spectrum_axes.set_ylim(0, 10)
        panel._start_zoom_rectangle(self.event(40.0, 8.0))

        panel._finish_zoom_rectangle(self.event(*end))

        assert panel.spectrum_axes.get_xlim() == (0.0, 100.0) and panel._current_zoom_view is None and panel._zoom_rectangle is None

    def test_cancelling_removes_the_rectangle(self, panel):
        panel._start_zoom_rectangle(self.event(1.0, 1.0))

        panel._cancel_zoom_rectangle()

        assert panel._zoom_rectangle is None and panel._zoom_press_data is None and len(panel.spectrum_axes.patches) == 0


class TestActiveSpectrum:
    def test_without_data_there_is_no_spectrum(self, panel):
        assert panel._get_active_spectrum_values() is None

    def test_each_mode_returns_its_own_spectrum(self, loaded):
        spectra = make_spectra()

        loaded.representative_mode = "mean"
        assert np.allclose(loaded._get_active_spectrum_values(), np.mean(spectra, axis=(0, 1)))

        loaded.representative_mode = "median"
        assert np.allclose(loaded._get_active_spectrum_values(), np.median(spectra, axis=(0, 1)))

        loaded.representative_mode = "selected_pixel"
        loaded.selected_pixel = (1, 2)
        assert np.array_equal(loaded._get_active_spectrum_values(), spectra[1, 2, :])

    def test_a_missing_pixel_gives_nothing(self, loaded):
        loaded.representative_mode = "selected_pixel"
        loaded.selected_pixel = None

        assert loaded._get_active_spectrum_values() is None

    @pytest.mark.parametrize("mode, label", [("mean", "Mean spectrum intensity"), ("median", "Median spectrum intensity"), ("selected_pixel", "Selected-pixel intensity")])
    def test_the_intensity_label_names_the_spectrum(self, panel, mode, label):
        panel.representative_mode = mode

        assert panel._get_intensity_field_label() == label


class TestInspection:
    def event(self, x=151.0, y=33.3):
        return SimpleNamespace(xdata=x, ydata=y)

    def test_without_data_nothing_is_shown(self, panel):
        panel._show_coordinate_inspection(self.event())

        assert panel.clicked_x_edit.text() == "" and panel._inspection_point is None

    def test_the_nearest_sample_is_shown_with_markers(self, loaded):
        median = loaded._median_spectrum

        loaded._show_coordinate_inspection(self.event())

        assert (loaded.clicked_x_edit.text(), loaded.clicked_y_edit.text(), loaded.nearest_x_edit.text()) == ("151", "33.3", "150")
        assert loaded.nearest_intensity_edit.text() == f"{median[5]:.6g}" and loaded.nearest_intensity_edit.toolTip() == "Median spectrum intensity"
        assert loaded._inspection_point == (151.0, 33.3, 150.0, float(median[5]))
        assert loaded._clicked_marker.get_marker() == "+" and loaded._nearest_marker.get_marker() == "o" and len(loaded.spectrum_axes.get_lines()) == 2

    def test_a_new_inspection_replaces_the_markers(self, loaded):
        loaded._show_coordinate_inspection(self.event())

        loaded._show_coordinate_inspection(self.event(x=100.2))

        assert len(loaded.spectrum_axes.get_lines()) == 2 and loaded.nearest_x_edit.text() == "100"

    def test_the_selected_pixel_spectrum_is_used_in_that_mode(self, loaded):
        loaded.representative_mode = "selected_pixel"
        loaded.selected_pixel = (1, 2)

        loaded._show_coordinate_inspection(self.event(x=100.0))

        assert loaded.nearest_intensity_edit.text() == f"{make_spectra()[1, 2, 0]:.6g}" and loaded.nearest_intensity_edit.toolTip() == "Selected-pixel intensity"

    def test_copying_without_a_sample_leaves_the_clipboard_alone(self, panel):
        QGuiApplication.clipboard().setText("unchanged")

        panel._copy_nearest_sample()

        assert QGuiApplication.clipboard().text() == "unchanged"

    def test_the_nearest_sample_can_be_copied(self, panel):
        panel.nearest_x_edit.setText("150")
        panel.nearest_intensity_edit.setText("3.5")

        panel.copy_sample_button.click()

        assert QGuiApplication.clipboard().text() == "X = 150, Intensity = 3.5"


class TestSetDataset:
    def test_the_data_is_stored_as_float_arrays(self, loaded):
        assert loaded.current_spectral_axis.tolist() == AXIS.tolist() and loaded.raw_spectral_axis.tolist() == AXIS.tolist()
        assert loaded.raw_spectral_axis is not loaded.current_spectral_axis and loaded.current_spectra.shape == (2, 3, 11)
        assert loaded.current_metadata.size_x == 3

    def test_the_centre_pixel_is_selected(self, loaded):
        assert loaded.selected_pixel == (1, 1)

    def test_the_representative_spectra_are_computed(self, loaded):
        spectra = make_spectra()

        assert np.allclose(loaded._mean_spectrum, np.mean(spectra, axis=(0, 1))) and np.allclose(loaded._median_spectrum, np.median(spectra, axis=(0, 1)))

    def test_earlier_analysis_state_is_reset(self, panel, monkeypatch):
        monkeypatch.setattr(panel, "update_representative_spectrum", lambda: None)
        panel.roi_start, panel.roi_end, panel.roi_visible = 1.0, 2.0, True
        panel.detected_peaks = ["peak"]
        panel.manual_peak_selection_active = True
        panel.axis_is_calibrated = True
        panel._zoom_history.append((1, 2, 3, 4))
        panel._current_zoom_view = (1, 2, 3, 4)
        panel._inspection_point = (1, 2, 3, 4)

        panel.set_dataset(metadata(), AXIS, make_spectra())

        assert (panel.roi_start, panel.roi_end, panel.roi_visible) == (None, None, False) and panel.detected_peaks == []
        assert panel.manual_peak_selection_active is False and panel.axis_is_calibrated is False
        assert panel._zoom_history == [] and panel._current_zoom_view is None and panel._inspection_point is None
        assert panel.interaction_mode == "normal"

    def test_the_grid_and_spectrum_are_redrawn(self, panel, monkeypatch):
        calls = []
        monkeypatch.setattr(panel, "update_representative_spectrum", lambda: calls.append(True))

        panel.set_dataset(metadata(), AXIS, make_spectra())

        assert (panel.grid_canvas.size_x, panel.grid_canvas.size_y) == (3, 2) and (panel.grid_canvas.selected_row, panel.grid_canvas.selected_column) == (1, 1)
        assert panel.grid_canvas.axes.get_title() == "Median: all pixels" and calls == [True]

    def test_the_coordinate_fields_are_cleared(self, panel, monkeypatch):
        monkeypatch.setattr(panel, "update_representative_spectrum", lambda: None)
        panel.clicked_x_edit.setText("5")
        panel.nearest_intensity_edit.setText("6")

        panel.set_dataset(metadata(), AXIS, make_spectra())

        assert panel.clicked_x_edit.text() == "" and panel.nearest_intensity_edit.text() == ""

    @pytest.mark.parametrize("spectra, axis, meta, text", [
        (np.zeros((6, 11)), AXIS, metadata(), "Preview spectra must have shape"),
        (np.zeros((2, 3, 11)), AXIS[:5], metadata(), "spectral-axis length does not match the spectrum length"),
        (np.zeros((2, 3, 11)), AXIS, metadata(size_x=4), "Preview X dimension does not match header metadata"),
        (np.zeros((2, 3, 11)), AXIS, metadata(size_y=5), "Preview Y dimension does not match header metadata"),
    ])
    def test_inconsistent_data_is_rejected(self, panel, spectra, axis, meta, text):
        with pytest.raises(ValueError, match=text):
            panel.set_dataset(meta, axis, spectra)


class TestRepresentativeMode:
    def test_an_unknown_mode_is_rejected(self, panel):
        with pytest.raises(ValueError, match="Unknown representative mode: max"):
            panel.set_representative_mode("max")

    def test_the_mode_is_announced_even_without_data(self, panel):
        received = record(panel.representative_mode_changed)

        panel.set_representative_mode("mean")

        assert panel.representative_mode == "mean" and received == [("mean",)]

    def test_with_data_the_grid_and_spectrum_follow_the_mode(self, loaded):
        loaded.set_representative_mode("selected_pixel")

        assert loaded.grid_canvas.axes.get_title() == "Selected pixel" and loaded.updates == [True]
        assert len(loaded.grid_canvas.axes.patches) == 1


class TestPixelSelection:
    def test_without_data_a_click_is_ignored(self, panel):
        received = record(panel.pixel_selected)

        panel._on_pixel_clicked(0, 0)

        assert received == [] and panel.selected_pixel is None

    @pytest.mark.parametrize("row, column", [(-1, 0), (2, 0), (0, 3), (0, -1)])
    def test_clicks_outside_the_data_are_ignored(self, loaded, row, column):
        received = record(loaded.pixel_selected)

        loaded._on_pixel_clicked(row, column)

        assert received == [] and loaded.selected_pixel == (1, 1) and loaded.representative_mode == "median"

    def test_a_click_selects_the_pixel_and_switches_mode(self, loaded):
        received = record(loaded.pixel_selected)

        loaded._on_pixel_clicked(0, 2)

        assert loaded.selected_pixel == (0, 2) and loaded.representative_mode == "selected_pixel" and received == [(0, 2)]
        assert loaded.updates == [True] and loaded.grid_canvas.axes.get_title() == "Selected pixel"
        assert loaded.grid_canvas.axes.patches[0].get_xy() == (2, 0)

    def test_the_grid_canvas_drives_the_selection(self, loaded):
        received = record(loaded.pixel_selected)

        loaded.grid_canvas.pixel_clicked.emit(1, 0)

        assert received == [(1, 0)] and loaded.selected_pixel == (1, 0)
