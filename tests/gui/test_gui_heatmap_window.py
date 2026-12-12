# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The heat-map window: wiring of controls, canvas and quality panel, masking, overlay, export and Window 3."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

from spectramap.analysis import two_d_deconvolution
from spectramap.core.constants import OVERLAY_MODE_PIXELS
from spectramap.gui import fit_review_dialog as review_module
from spectramap.gui import heatmap_canvas as canvas_module
from spectramap.gui import heatmap_window as module
from spectramap.gui import pixel_window as pixel_module
from spectramap.gui.heatmap_window import HeatmapWindow

pytestmark = pytest.mark.gui

SHAPE = (2, 3)
ELLIPSIS = "\u2026"


class FakeSignal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)


class FakePanel(QWidget):
    detection_limit_changed = Signal(float)
    minimum_r_squared_changed = Signal(float)
    valid_only_changed = Signal(bool)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.summaries = []
        self.available = None

    def set_summary(self, summary):
        self.summaries.append(summary)

    def set_detection_available(self, available):
        self.available = available


class FakeAction:
    def __init__(self, text):
        self.text = text


class FakeMenu:
    choice = None
    last = None

    def __init__(self, parent=None):
        self.parent = parent
        self.actions = []
        FakeMenu.last = self

    def addAction(self, text):
        action = FakeAction(text)
        self.actions.append(action)

        return action

    def addSeparator(self):
        pass

    def exec(self, position):
        return next((a for a in self.actions if a.text == FakeMenu.choice), None)


class FakeSelection:
    def __init__(self):
        self.mode = OVERLAY_MODE_PIXELS
        self.pixels = {}
        self.toggles = []

    def index_of(self, row, column):
        return 0 if (row, column) in self.pixels else None

    def toggle_pixel(self, row, column, x_position, y_position):
        self.toggles.append((row, column, x_position, y_position))

        if (row, column) in self.pixels:
            del self.pixels[(row, column)]

            return False

        self.pixels[(row, column)] = (x_position, y_position)

        return True


class FakePixelWindow:
    instances = []
    raise_on_close = False

    def __init__(self, selection, axis, application_dataset=None, parent=None):
        self.pixel_selection = selection
        self.axis, self.application_dataset, self.parent = axis, application_dataset, parent
        self.closed = self.deleted = self.shown = False
        self.refreshed = []
        FakePixelWindow.instances.append(self)

    def show(self):
        self.shown = True

    def raise_(self):
        pass

    def activateWindow(self):
        pass

    def close(self):
        if FakePixelWindow.raise_on_close:
            raise RuntimeError("already deleted")

        self.closed = True

    def deleteLater(self):
        self.deleted = True

    def refresh(self, selection):
        self.refreshed.append(selection)


class FakeOverlayWindow:
    instances = []

    def __init__(self, selection, spectrum_provider, **kwargs):
        self.args = (selection, spectrum_provider)
        self.kwargs = kwargs
        self.destroyed = FakeSignal()
        self.attributes, self.calls = [], []
        FakeOverlayWindow.instances.append(self)

    def setAttribute(self, attribute):
        self.attributes.append(attribute)

    def show(self):
        self.calls.append("show")

    def raise_(self):
        self.calls.append("raise")

    def activateWindow(self):
        self.calls.append("activate")

    def reload(self):
        self.calls.append("reload")


class FakeReviewDialog:
    instances = []

    def __init__(self, parent):
        self.parent = parent
        self.calls = []
        FakeReviewDialog.instances.append(self)

    def refresh_counts(self):
        self.calls.append("refresh_counts")

    def show(self):
        self.calls.append("show")

    def raise_(self):
        self.calls.append("raise")

    def activateWindow(self):
        self.calls.append("activate")


def full(value):
    return np.full(SHAPE, value, dtype=float)


def make_fit_map(**overrides):
    values = dict(
        fit_status=np.full(SHAPE, "valid", dtype=object), error_message=np.full(SHAPE, "", dtype=object),
        fit_minimum=full(10.0), fit_maximum=full(20.0),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def make_dataset(**overrides):
    metadata = SimpleNamespace(
        size_x=3, size_y=2, scan_width=3.0, scan_height=2.0, scan_origin_x=0.0, scan_origin_y=2.0,
        scan_unit="um", x_axis_unit="cm-1", data_unit="counts",
    )
    values = dict(
        spectral_dataset=SimpleNamespace(metadata=metadata, spectra=np.arange(24, dtype=float).reshape(2, 3, 4), spectral_axis=np.arange(4.0)),
        fit_result_map=make_fit_map(), peak_result_maps=[], masked_pixels=None, fit_settings={}, is_calibrated=False,
        calibrated_dataset=None,
    )
    values.update(overrides)

    return SimpleNamespace(**values)


@pytest.fixture
def env(qtbot, monkeypatch):
    state = SimpleNamespace(renders=[], exports=[], errors=[], csv_path=None, menu=FakeMenu, summary={"shown": 6})
    FakePixelWindow.instances, FakePixelWindow.raise_on_close = [], False
    FakeOverlayWindow.instances, FakeReviewDialog.instances = [], []
    FakeMenu.choice = None

    def render(axes, dataset, settings):
        state.renders.append(settings)
        axes.visibility_summary = state.summary

        return None

    monkeypatch.setattr(canvas_module, "render_heatmap", render)
    monkeypatch.setattr(canvas_module, "remove_scalebar", lambda axes: None)
    monkeypatch.setattr(module, "QualityFilterPanel", FakePanel)
    monkeypatch.setattr(module, "QMenu", FakeMenu)
    monkeypatch.setattr(module, "QCursor", SimpleNamespace(pos=lambda: "position"))
    monkeypatch.setattr(module, "OverlayWindow", FakeOverlayWindow)
    monkeypatch.setattr(module, "HeatmapOverlayAdapter", lambda canvas: ("adapter", canvas))
    monkeypatch.setattr(module, "make_fit_provider", lambda dataset: ("fit provider", dataset))
    monkeypatch.setattr(module, "export_figure", lambda figure, parent, dpi: state.exports.append(("figure", figure, parent, dpi)))
    monkeypatch.setattr(module, "export_complete_csv", lambda path, dataset: state.exports.append(("single", path, dataset)))
    monkeypatch.setattr(module, "export_multi_peak_csv", lambda path, dataset: state.exports.append(("multi", path, dataset)))
    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: state.errors.append((parent, title, message)))
    monkeypatch.setattr(module, "show_save_csv_dialog", lambda parent: state.csv_path)
    monkeypatch.setattr(pixel_module, "PixelWindow", FakePixelWindow)
    monkeypatch.setattr(review_module, "FitReviewDialog", FakeReviewDialog)

    def make(dataset=None):
        window = HeatmapWindow(dataset or make_dataset())
        qtbot.addWidget(window)
        state.window = window
        qtbot.addWidget(window, before_close_func=lambda w: w.canvas._render_timer.stop())

        return window

    state.make = make

    return state


@pytest.fixture
def window(env):
    return env.make()


def message(window):
    return window.statusBar().currentMessage()


class TestConstruction:
    def test_title_dataset_and_settings(self, window):
        assert window.windowTitle() == "Heat-map editor" and window.dataset is window.application_dataset
        assert window.plot_settings is window.controls.settings and window.canvas.plot_settings is window.plot_settings
        assert window.plot_settings.minimum_r_squared == 0.9 and window.plot_settings.show_valid_only is False

    def test_the_scale_bar_controls_follow_the_scan(self, window):
        controls = window.controls

        assert controls.settings.scalebar.unit == "um" and controls.scalebar_length.maximum() == 3.0
        assert controls.scalebar_length.suffix() == " um"
        assert controls.scalebar_label_edit.text() == f"{controls.scalebar_length.value():g} um"

    @pytest.mark.parametrize("calibrated, text", [(False, "Ready \u2014 Raw spectral data"), (True, "Ready \u2014 Calibrated spectral data")])
    def test_the_status_names_the_data_source(self, env, calibrated, text):
        assert env.make(make_dataset(is_calibrated=calibrated))._status_label.text() == text

    def test_the_map_is_rendered_once_at_start(self, env, window):
        assert len(env.renders) == 1

    @pytest.mark.parametrize("p_values, expected", [
        (np.array([[np.nan, 0.01]]), True),
        (np.array([[np.nan, np.nan]]), False),
        (None, False),
    ])
    def test_the_quality_panel_learns_whether_detection_values_exist(self, env, p_values, expected):
        fit_map = make_fit_map() if p_values is None else make_fit_map(detection_p_value=p_values)

        window = env.make(make_dataset(fit_result_map=fit_map))

        assert window.quality_panel.available is expected and window.quality_panel.summaries[0] == {"shown": 6}


class TestLabeling:
    def test_labeling_is_hidden_without_a_deconvolution_map(self, window):
        assert window._is_deconvolution_map() is False and window.labeling_group.isHidden()
        assert window.application_dataset.fit_settings["component_labeling"] == "track"

    @pytest.mark.parametrize("maps, expected", [
        ([SimpleNamespace(components=[1])], True),
        ([SimpleNamespace(components=[])], False),
        ([SimpleNamespace()], False),
    ])
    def test_only_maps_with_components_count_as_deconvolution(self, env, maps, expected):
        window = env.make(make_dataset(peak_result_maps=maps))

        assert window._is_deconvolution_map() is expected and window.labeling_group.isHidden() is not expected

    def test_a_saved_rule_is_selected(self, env):
        window = env.make(make_dataset(fit_settings={"component_labeling": "left_to_right"}))

        assert window._labeling_mode() == "left_to_right"

    def test_the_rule_stored_in_the_map_wins(self, env):
        maps = [SimpleNamespace(components=[1], component_labeling="left_to_right")]

        window = env.make(make_dataset(peak_result_maps=maps, fit_settings={"component_labeling": "track"}))

        assert window._labeling_mode() == "left_to_right"
        assert window.application_dataset.fit_settings["component_labeling"] == "left_to_right"

    def test_missing_settings_are_created(self, env):
        window = env.make(make_dataset(fit_settings=None))

        assert window.application_dataset.fit_settings == {"component_labeling": "track"}

    def test_choosing_a_rule_saves_it_for_later_fits(self, window):
        window.labeling_combo.setCurrentIndex(1)

        assert window.application_dataset.fit_settings["component_labeling"] == "left_to_right"
        assert message(window).startswith("Labeling rule saved for new fits and refits.")

    def test_applying_the_rule_relabels_existing_pixels(self, env, monkeypatch):
        maps = [SimpleNamespace(components=[1])]
        window = env.make(make_dataset(peak_result_maps=maps))
        calls = []
        monkeypatch.setattr(two_d_deconvolution, "repair_component_labels", lambda given, mode: calls.append((given, mode)) or 4)
        window.labeling_combo.setCurrentIndex(1)
        before = len(env.renders)

        window.apply_labeling_button.click()

        assert calls == [(maps, "left_to_right")] and len(env.renders) == before + 1
        assert message(window) == "Component labels corrected in 4 pixel(s)."

    def test_applying_the_rule_refreshes_an_open_pixel_window(self, env, monkeypatch):
        window = env.make(make_dataset(peak_result_maps=[SimpleNamespace(components=[1])]))
        monkeypatch.setattr(two_d_deconvolution, "repair_component_labels", lambda maps, mode: 0)
        monkeypatch.setattr(window.canvas, "get_pixel_selection", lambda row, column: ("selection", row, column))
        window.pixel_window = FakePixelWindow(SimpleNamespace(row_index=1, column_index=2), None)

        window.on_apply_labeling_requested()

        assert window.pixel_window.refreshed == [("selection", 1, 2)]


class TestSettingsWiring:
    def test_choosing_a_property_redraws_the_map(self, env, window):
        before = len(env.renders)

        window.controls.property_combo.setCurrentText("fwhm")

        assert window.plot_settings.quantity == "fwhm" and len(env.renders) > before

    def test_choosing_a_peak_redraws_and_refreshes_window_3(self, env, window, monkeypatch):
        monkeypatch.setattr(window.canvas, "get_pixel_selection", lambda row, column: ("selection", row, column))
        window.pixel_window = FakePixelWindow(SimpleNamespace(row_index=0, column_index=1), None)
        before = len(env.renders)

        window.on_selected_peak_changed(2)

        assert window.plot_settings.selected_peak_index == 2 and len(env.renders) == before + 1
        assert window.pixel_window.refreshed == [("selection", 0, 1)]

    @pytest.mark.parametrize("error", [AttributeError, RuntimeError])
    def test_a_window_3_that_cannot_refresh_is_tolerated(self, window, monkeypatch, error):
        def fail(*args):
            raise error("gone")

        monkeypatch.setattr(window.canvas, "get_pixel_selection", fail)
        window.pixel_window = FakePixelWindow(SimpleNamespace(row_index=0, column_index=1), None)

        window.on_selected_peak_changed(1)

        assert window.plot_settings.selected_peak_index == 1

    def test_changed_display_settings_replace_the_old_ones(self, env, window):
        replacement = SimpleNamespace(
            colorbar=SimpleNamespace(visible=False), scalebar=SimpleNamespace(visible=False), quantity="fwhm", selected_peak_index=0,
        )
        before = len(env.renders)

        window.on_plot_settings_changed(replacement)

        assert window.plot_settings is replacement and window.canvas.plot_settings is replacement and len(env.renders) == before + 1

    def test_the_quality_sliders_update_the_map_without_refitting(self, window):
        window.quality_panel.detection_limit_changed.emit(0.05)
        window.quality_panel.minimum_r_squared_changed.emit(0.7)

        assert window.plot_settings.detection_q_limit == 0.05 and window.plot_settings.minimum_r_squared == 0.7
        assert window.canvas._render_timer.isActive()

    def test_valid_only_redraws_at_once(self, env, window):
        before = len(env.renders)

        window.quality_panel.valid_only_changed.emit(True)

        assert window.plot_settings.show_valid_only is True and len(env.renders) == before + 1

    def test_new_visibility_counts_reach_the_quality_panel(self, env, window):
        env.summary = {"shown": 4}

        window.canvas.render()

        assert window.quality_panel.summaries[-1] == {"shown": 4}

    def test_the_orientation_and_view_buttons_drive_the_canvas(self, window, monkeypatch):
        controls = window.controls
        views = []
        monkeypatch.setattr(window.canvas, "reset_view", lambda: views.append(True))

        controls.rotate_button.click()
        assert window.canvas.orientation.turns == 1

        controls.flip_horizontal_button.click()
        assert window.canvas.orientation.mirrored is True

        controls.reset_orientation_button.click()
        assert window.canvas.orientation.is_identity

        controls.flip_vertical_button.click()
        assert not window.canvas.orientation.is_identity

        controls.reset_view_button.click()
        assert views == [True]


class TestMasks:
    def test_without_a_mask_nothing_is_masked(self, window):
        assert window._is_pixel_masked(0, 0) is False

    @pytest.mark.parametrize("masked", [np.zeros((1, 1), dtype=bool), 5])
    def test_unusable_masks_mask_nothing(self, window, masked):
        window.application_dataset.masked_pixels = masked

        assert window._is_pixel_masked(1, 2) is False

    def test_a_missing_or_misshapen_mask_is_created(self, window):
        window.application_dataset.masked_pixels = np.zeros((1, 1), dtype=bool)

        created = window._ensure_mask_array()

        assert created.shape == SHAPE and created.dtype == bool and not created.any()
        assert window.application_dataset.masked_pixels is created

    def test_a_valid_mask_is_kept(self, window):
        mask = np.zeros(SHAPE, dtype=bool)
        window.application_dataset.masked_pixels = mask

        assert window._ensure_mask_array() is mask

    def test_masking_and_unmasking_a_pixel(self, window):
        window._set_pixel_mask(0, 1, True)

        assert window._is_pixel_masked(0, 1) is True and message(window) == "Pixel row 0, column 1 masked."
        assert window.canvas._render_timer.isActive()

        window._set_pixel_mask(0, 1, False)

        assert window._is_pixel_masked(0, 1) is False and message(window) == "Pixel row 0, column 1 unmasked."


class TestContextMenu:
    def open(self, window, choice, row=1, column=2):
        FakeMenu.choice = choice
        window.on_pixel_context_menu_requested(row, column)

        return FakeMenu.last

    def test_the_menu_offers_every_review_action(self, window):
        menu = self.open(window, None)

        assert [a.text for a in menu.actions] == [
            f"Show pixel spectrum{ELLIPSIS}", "Add to overlay plot", f"Refit this pixel{ELLIPSIS}", "Mask pixel",
            f"Restore automatic fit{ELLIPSIS}", f"Show fit/review details{ELLIPSIS}",
        ]
        assert menu.parent is window

    def test_the_menu_adapts_to_the_pixel_state(self, window):
        window.overlay_selection = FakeSelection()
        window.overlay_selection.pixels[(1, 2)] = (0.0, 0.0)
        window._set_pixel_mask(1, 2, True)

        texts = [a.text for a in self.open(window, None).actions]

        assert "Remove from overlay plot" in texts and "Unmask pixel" in texts

    def test_closing_the_menu_does_nothing(self, window):
        self.open(window, None)

        assert window.pixel_window is None and not window._is_pixel_masked(1, 2)

    @pytest.mark.parametrize("choice", [f"Show pixel spectrum{ELLIPSIS}", f"Refit this pixel{ELLIPSIS}"])
    def test_the_spectrum_actions_open_window_3_for_the_pixel(self, window, monkeypatch, choice):
        opened = []
        monkeypatch.setattr(window.canvas, "get_pixel_selection", lambda row, column: ("selection", row, column))
        monkeypatch.setattr(window, "on_pixel_selected", opened.append)

        self.open(window, choice)

        assert opened == [("selection", 1, 2)]

    def test_masking_toggles_the_pixel(self, window):
        self.open(window, "Mask pixel")
        assert window._is_pixel_masked(1, 2)

        self.open(window, "Unmask pixel")
        assert not window._is_pixel_masked(1, 2)

    def test_restoring_the_automatic_fit_unmasks_the_pixel(self, window):
        window._set_pixel_mask(1, 2, True)

        self.open(window, f"Restore automatic fit{ELLIPSIS}")

        assert not window._is_pixel_masked(1, 2)

    def test_the_overlay_action_toggles_the_pixel(self, window, monkeypatch):
        window.overlay_selection = FakeSelection()
        opened = []
        monkeypatch.setattr(window, "open_overlay_window", lambda: opened.append(True))

        self.open(window, "Add to overlay plot")

        assert window.overlay_selection.toggles == [(1, 2, *window.canvas.geometry.pixel_center(1, 2))]
        assert message(window) == "Pixel row 1, column 2 added to the overlay." and opened == [True]

        self.open(window, "Remove from overlay plot")

        assert message(window) == "Pixel row 1, column 2 removed from the overlay."

    def test_the_overlay_needs_the_single_pixel_mode(self, window, monkeypatch):
        window.overlay_selection = FakeSelection()
        window.overlay_selection.mode = "line"
        opened = []
        monkeypatch.setattr(window, "open_overlay_window", lambda: opened.append(True))

        window._toggle_overlay_pixel(0, 0)

        assert message(window).startswith("The overlay is in line mode.") and opened == [] and window.overlay_selection.toggles == []

    def test_the_details_show_status_mask_and_error(self, window):
        fit_map = window.application_dataset.fit_result_map
        fit_map.fit_status[1, 2] = "fit_failed"
        fit_map.error_message[1, 2] = "singular matrix"
        window._set_pixel_mask(1, 2, True)

        self.open(window, f"Show fit/review details{ELLIPSIS}")

        assert message(window) == "Pixel row 1, column 2; fit status: fit_failed; mask: masked. Details: singular matrix"

    def test_the_details_without_an_error_message(self, window):
        self.open(window, f"Show fit/review details{ELLIPSIS}")

        assert message(window) == "Pixel row 1, column 2; fit status: valid; mask: not masked."

    def test_the_details_survive_missing_message_arrays(self, window):
        del window.application_dataset.fit_result_map.error_message

        window._show_fit_review_details(0, 0)

        assert message(window) == "Pixel row 0, column 0; fit status: valid; mask: not masked."


def selection(row=1, column=2):
    return SimpleNamespace(
        row_index=row, column_index=column, x_position=2.5, y_position=0.5, fit_result=SimpleNamespace(fit_status="valid"),
    )


class TestWindow3:
    def test_a_selected_pixel_opens_window_3_with_the_raw_axis(self, window):
        chosen = selection()

        window.on_pixel_selected(chosen)

        opened = FakePixelWindow.instances[0]
        assert window.pixel_window is opened and opened.pixel_selection is chosen and opened.shown
        assert opened.axis is window.application_dataset.spectral_dataset.spectral_axis
        assert opened.application_dataset is window.application_dataset and opened.parent is window

    def test_a_calibrated_dataset_gives_the_pixels_own_axis(self, env):
        axes = np.arange(24, dtype=float).reshape(2, 3, 4) * 2.0
        window = env.make(make_dataset(is_calibrated=True, calibrated_dataset=SimpleNamespace(calibrated_axes=axes)))

        window.on_pixel_selected(selection(1, 2))

        assert list(FakePixelWindow.instances[0].axis) == list(axes[1, 2, :])

    def test_calibration_without_a_calibrated_dataset_uses_the_raw_axis(self, env):
        window = env.make(make_dataset(is_calibrated=True, calibrated_dataset=None))

        window.on_pixel_selected(selection())

        assert FakePixelWindow.instances[0].axis is window.application_dataset.spectral_dataset.spectral_axis

    def test_a_previous_window_3_is_closed_first(self, window):
        window.on_pixel_selected(selection())
        first = window.pixel_window

        window.on_pixel_selected(selection(0, 0))

        assert first.closed and first.deleted and window.pixel_window is not first

    def test_a_window_3_that_is_already_gone_is_tolerated(self, window):
        window.on_pixel_selected(selection())
        FakePixelWindow.raise_on_close = True

        window.on_pixel_selected(selection(0, 0))

        assert window.pixel_window is FakePixelWindow.instances[1]

    def test_the_status_bar_describes_the_selected_pixel(self, window):
        window.on_pixel_selected(selection())

        assert window._status_label.text() == "x=2.500, y=0.500; status=valid; Raw spectral data"
        assert window._status_label.textFormat() == Qt.TextFormat.PlainText

    def test_a_masked_pixel_is_flagged_in_the_status(self, env):
        mask = np.zeros(SHAPE, dtype=bool)
        mask[1, 2] = True
        window = env.make(make_dataset(masked_pixels=mask, is_calibrated=True))

        window.update_status_bar(selection())

        assert window._status_label.text() == "x=2.500, y=0.500; status=valid; Calibrated spectral data; masked"


class TestDeconvolutionSummary:
    def result(self, statuses, **extra):
        return SimpleNamespace(fit_status=np.array(statuses, dtype=object), **extra)

    def test_the_counts_are_listed_with_coloured_dots(self, window):
        window.set_deconvolution_summary(self.result([["valid", "valid", "no_peak"], ["skipped", "failed", "valid"]]))

        text = window._status_label.text()
        assert "&#9679; 3 valid" in text and "&#9679; 1 no peak" in text and "&#9679; 1 skipped" in text and "&#9679; 1 failed" in text
        assert "not processed" not in text and window._status_label.textFormat() == Qt.TextFormat.RichText

    def test_unprocessed_pixels_are_added(self, window):
        window.set_deconvolution_summary(self.result([["valid", "not_processed"]]))

        assert "&#9679; 1 not processed" in window._status_label.text()

    def test_a_partial_run_is_flagged(self, window):
        window.set_deconvolution_summary(self.result([["valid"]], is_quick_validation=True))

        assert "PARTIAL \u2014 " in window._status_label.text()


class TestOverlayHelpers:
    @pytest.mark.parametrize("axis_unit, expected", [
        ("cm-1", "Raman Shift (cm\u207b\u00b9)"),
        ("1/cm", "Raman Shift (cm\u207b\u00b9)"),
        (" cm^-1 ", "Raman Shift (cm\u207b\u00b9)"),
        ("cm\u207b\u00b9", "Raman Shift (cm\u207b\u00b9)"),
        ("nm", "Spectral axis (nm)"),
        ("", "X"),
    ])
    def test_the_x_label_follows_the_axis_unit(self, window, axis_unit, expected):
        window.application_dataset.spectral_dataset.metadata.x_axis_unit = axis_unit

        assert window._overlay_labels()[0] == expected

    @pytest.mark.parametrize("data_unit, expected", [("counts", "Intensity (counts)"), ("", "Intensity (a.u.)")])
    def test_the_y_label_follows_the_data_unit(self, window, data_unit, expected):
        window.application_dataset.spectral_dataset.metadata.data_unit = data_unit

        assert window._overlay_labels()[1] == expected

    def test_a_pixel_spectrum_uses_the_raw_axis(self, window):
        x_values, y_values = window._overlay_spectrum(1, 2)

        assert x_values.tolist() == [0.0, 1.0, 2.0, 3.0] and y_values.tolist() == [20.0, 21.0, 22.0, 23.0]

    def test_a_calibrated_pixel_spectrum_uses_its_own_axis(self, env):
        axes = np.arange(24, dtype=float).reshape(2, 3, 4) + 0.5
        window = env.make(make_dataset(is_calibrated=True, calibrated_dataset=SimpleNamespace(calibrated_axes=axes)))

        x_values, _ = window._overlay_spectrum(0, 1)

        assert x_values.tolist() == axes[0, 1, :].tolist()

    def test_the_fit_window_of_a_pixel_is_its_range(self, window):
        assert window._overlay_range(1, 1) == (10.0, 20.0)

    @pytest.mark.parametrize("lower, upper", [(np.nan, 20.0), (10.0, np.nan), (20.0, 10.0), (10.0, 10.0)])
    def test_unusable_fit_windows_give_no_range(self, window, lower, upper):
        fit_map = window.application_dataset.fit_result_map
        fit_map.fit_minimum[:] = lower
        fit_map.fit_maximum[:] = upper

        assert window._overlay_range(0, 0) is None

    def test_a_map_without_fit_windows_gives_no_range(self, window):
        del window.application_dataset.fit_result_map.fit_minimum

        assert window._overlay_range(0, 0) is None

    def test_a_pixel_outside_the_map_gives_no_range(self, window):
        assert window._overlay_range(9, 9) is None


class TestOverlayWindow:
    def test_the_overlay_is_created_wired_and_shown(self, window):
        window.open_overlay_window()

        overlay = FakeOverlayWindow.instances[0]
        assert window.overlay_window is overlay and overlay.args[0] is window.overlay_selection
        assert overlay.args[1] == window._overlay_spectrum
        assert overlay.kwargs == dict(
            x_label="Raman Shift (cm\u207b\u00b9)", y_label="Intensity (counts)", picker_adapter=("adapter", window.canvas),
            range_provider=window._overlay_range, fit_provider=("fit provider", window.application_dataset), parent=window,
        )
        assert overlay.attributes == [Qt.WidgetAttribute.WA_DeleteOnClose] and overlay.calls == ["show", "raise", "activate"]
        assert overlay.destroyed.slots == [window._on_overlay_closed]

    def test_opening_again_refreshes_the_same_overlay(self, window):
        window.open_overlay_window()

        window.open_overlay_window()

        assert len(FakeOverlayWindow.instances) == 1
        assert FakeOverlayWindow.instances[0].calls == ["show", "raise", "activate", "reload", "show", "raise", "activate"]

    def test_a_closed_overlay_is_forgotten(self, window):
        window.open_overlay_window()

        window._on_overlay_closed()

        assert window.overlay_window is None

        window.open_overlay_window()

        assert len(FakeOverlayWindow.instances) == 2

    def test_the_overlay_button_opens_it(self, window):
        window.overlay_button.click()

        assert window.overlay_window is FakeOverlayWindow.instances[0]


class TestFitReview:
    def test_the_review_dialog_is_created_once_and_refreshed_afterwards(self, window):
        window.fit_review_button.click()
        dialog = FakeReviewDialog.instances[0]

        assert dialog.parent is window and dialog.calls == ["show", "raise", "activate"]

        window.fit_review_button.click()

        assert len(FakeReviewDialog.instances) == 1 and dialog.calls[3:] == ["refresh_counts", "show", "raise", "activate"]


class TestExport:
    def test_the_figure_is_saved_at_the_chosen_dpi(self, env, window):
        window.canvas.request_render()
        window.controls.dpi_combo.setCurrentText("600")

        window.controls.save_button.click()

        assert env.exports == [("figure", window.canvas.figure, window, 600)] and not window.canvas._render_timer.isActive()

    def test_an_image_export_failure_is_reported(self, env, window, monkeypatch):
        def fail(figure, parent, dpi):
            raise OSError("disk full")

        monkeypatch.setattr(module, "export_figure", fail)

        window.on_save_image_requested()

        assert env.errors == [(window, "Image export failed", "disk full")]

    def test_one_peak_is_exported_as_a_complete_csv(self, env, window):
        env.csv_path = "map.csv"

        window.controls.csv_button.click()

        assert env.exports == [("single", "map.csv", window.application_dataset)]

    def test_several_peaks_are_exported_together(self, env):
        window = env.make(make_dataset(peak_result_maps=[make_fit_map(), make_fit_map()]))
        env.csv_path = "peaks.csv"

        window.on_export_csv_requested()

        assert env.exports == [("multi", "peaks.csv", window.application_dataset)]

    def test_cancelling_the_save_dialog_exports_nothing(self, env, window):
        env.csv_path = None

        window.on_export_csv_requested()

        assert env.exports == [] and env.errors == []

    def test_a_csv_failure_is_reported(self, env, window, monkeypatch):
        def fail(path, dataset):
            raise ValueError("bad data")

        monkeypatch.setattr(module, "export_complete_csv", fail)
        env.csv_path = "map.csv"

        window.on_export_csv_requested()

        assert env.errors == [(window, "CSV export failed", "bad data")]


class TestPropertyTitles:
    @pytest.mark.parametrize("name, title", [
        ("peak_position", "Peak Position"), ("peak_amplitude", "Peak Amplitude"), ("peak_intensity", "Peak Intensity"), ("fwhm", "FWHM"),
        ("peak_area", "Peak Area"), ("fit_residual", "Fit Residual"), ("r_squared", "R\u00b2"),
    ])
    def test_known_properties_have_clear_titles(self, window, name, title):
        assert window._property_title(name) == title

    def test_other_properties_are_title_cased(self, window):
        assert window._property_title("some_new_value") == "Some New Value"


class TestLabelingRuleStorage:
    def test_the_rule_is_stored_even_without_earlier_fit_settings(self, window):
        window.application_dataset.fit_settings = None

        window.on_labeling_changed()

        assert window.application_dataset.fit_settings == {"component_labeling": window._labeling_mode()}
        assert message(window).startswith("Labeling rule saved")


class TestApplyLabelingTolerance:
    @pytest.mark.parametrize("error", [AttributeError, RuntimeError])
    def test_a_window_3_that_cannot_refresh_is_tolerated(self, env, monkeypatch, error):
        window = env.make(make_dataset(peak_result_maps=[SimpleNamespace(components=[1])]))
        monkeypatch.setattr(two_d_deconvolution, "repair_component_labels", lambda maps, mode: 4)

        def fail(row, column):
            raise error("gone")

        monkeypatch.setattr(window.canvas, "get_pixel_selection", fail)
        window.pixel_window = FakePixelWindow(SimpleNamespace(row_index=0, column_index=1), None)

        window.on_apply_labeling_requested()

        assert message(window) == "Component labels corrected in 4 pixel(s)."
