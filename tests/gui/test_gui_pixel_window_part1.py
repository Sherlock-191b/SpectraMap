# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The pixel window, first part: construction, seed fields, masking, trial fits and their helpers."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QGroupBox, QMainWindow, QTableWidget

from spectramap.analysis.two_d_deconvolution import DeconvolutionComponent
from spectramap.core.data_models import PixelSelection, SingleFitResult
from spectramap.gui import pixel_window as module
from spectramap.gui.fill_style import FillControls
from spectramap.gui.pixel_plot_canvas import PixelPlotCanvas
from spectramap.gui.pixel_window import PixelWindow

pytestmark = pytest.mark.gui

AXIS = np.linspace(0.0, 10.0, 101)
RAW = np.exp(-(((AXIS - 5.0) / 1.0) ** 2))


def make_selection(raw=None, row=1, column=2, **fit_values):
    values = dict(peak_position=5.0, fwhm=1.0, peak_amplitude=2.0)
    values.update(fit_values)

    return PixelSelection(
        row_index=row, column_index=column, x_position=2.5, y_position=0.5,
        raw_spectrum=RAW.copy() if raw is None else np.asarray(raw, dtype=float), fitted_spectrum=None, residual=None,
        fit_result=SingleFitResult(**values),
    )


def make_dataset(**overrides):
    values = dict(
        fit_settings={}, fit_model_name="Gaussian", masked_pixels=None,
        spectral_dataset=SimpleNamespace(metadata=SimpleNamespace(size_x=3, size_y=2)),
        fit_result_map=SimpleNamespace(components=None),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


class FakeHeatmapParent(QMainWindow):
    def __init__(self, fit_map=None, selected_peak_index=0):
        super().__init__()
        self.renders = []
        self.canvas = SimpleNamespace(
            render=lambda: self.renders.append(True), get_selected_fit_result_map=lambda: fit_map,
            plot_settings=SimpleNamespace(selected_peak_index=selected_peak_index),
        )


@pytest.fixture
def build(qtbot, monkeypatch):
    refreshes = []
    monkeypatch.setattr(PixelWindow, "refresh", lambda self, selection: refreshes.append(selection))

    def make(selection=None, axis=AXIS, dataset=None, parent=None):
        window = PixelWindow(selection or make_selection(), axis, application_dataset=dataset, parent=parent)
        window._parent_keepalive = parent
        qtbot.addWidget(window)

        return window

    make.refreshes = refreshes

    return make


def message(window):
    return window.statusBar().currentMessage()


class TestConstruction:
    def test_the_initial_state(self, build):
        selection = make_selection()

        window = build(selection)

        assert window.pixel_selection is selection and window.original_pixel_selection is selection
        assert window.trial_pixel_selection is None and window._legend_visible is True
        assert window.windowTitle() == "Selected pixel spectrum" and build.refreshes == [selection]

    def test_the_axis_is_flattened_to_floats(self, build):
        window = build(axis=[[1, 2, 3]])

        assert window.spectral_axis.tolist() == [1.0, 2.0, 3.0]

    def test_the_axis_may_come_from_the_selection(self, build):
        selection = make_selection()
        selection.spectral_axis = AXIS

        window = build(selection, axis=None)

        assert window.spectral_axis.size == AXIS.size

    def test_without_any_axis_the_window_cannot_open(self, build):
        with pytest.raises(ValueError, match="requires a spectral axis"):
            build(axis=None)

    def test_the_plot_is_a_pixel_canvas_with_a_fill_provider(self, build):
        window = build()

        assert isinstance(window.canvas, PixelPlotCanvas) and window.canvas.fill_provider == window._fill_context
        assert isinstance(window.fill_controls, FillControls) and window.canvas.minimumHeight() == 520

    @pytest.mark.parametrize("settings, expected", [
        ({"roi_minimum": 10, "roi_maximum": 20}, (10.0, 20.0)),
        ({"roi_minimum": 10}, None),
        ({}, None),
        (None, None),
    ])
    def test_the_analysis_roi_is_handed_to_the_plot(self, build, settings, expected):
        window = build(dataset=make_dataset(fit_settings=settings))

        assert window.canvas.roi_bounds == expected

    def test_no_dataset_means_no_roi(self, build):
        assert build().canvas.roi_bounds is None

    def test_the_review_buttons_start_in_their_idle_state(self, build):
        window = build()

        assert [b.text() for b in (window.mask_button, window.restore_button, window.trial_fit_button, window.accept_trial_button, window.cancel_trial_button)] == [
            "Mask pixel", "Restore automatic fit", "Run trial fit", "Accept trial fit", "Cancel trial fit",
        ]
        assert not window.accept_trial_button.isEnabled() and not window.cancel_trial_button.isEnabled()
        assert window.trial_fit_button.isEnabled() and not window.auto_next_check.isChecked()
        assert "Previous flagged" in window.prev_flagged_button.text() and "Next flagged" in window.next_flagged_button.text()
        assert window.auto_next_check.text() == "Go to next flagged pixel after Accept"

    def test_the_export_buttons(self, build):
        window = build()

        assert [b.text() for b in (window.save_full_button, window.save_zoom_button, window.save_residual_button, window.export_zoom_csv_button, window.export_full_csv_button)] == [
            "Save Full Spectrum...", "Save Zoomed Spectrum...", "Save Residual Spectrum...", "Export Zoomed Spectrum CSV...", "Export Full Spectrum CSV...",
        ]

    def test_the_save_buttons_pick_their_subplots(self, build, monkeypatch):
        window = build()
        saved = []
        monkeypatch.setattr(window, "save_subplot_image", saved.append)

        window.save_full_button.click()
        window.save_zoom_button.click()
        window.save_residual_button.click()

        assert saved == [0, 1, 2]

    def test_the_csv_buttons_run_their_exports(self, build, monkeypatch):
        window = build()
        runs = []
        monkeypatch.setattr(window, "_run_export", runs.append)

        window.export_zoom_csv_button.click()
        window.export_full_csv_button.click()

        assert runs == [window.export_zoomed_spectrum_csv, window.export_full_spectrum_csv]

    def test_the_flagged_buttons_step_in_both_directions(self, build, monkeypatch):
        window = build()
        steps = []
        monkeypatch.setattr(window, "_go_to_flagged", steps.append)

        window.prev_flagged_button.click()
        window.next_flagged_button.click()

        assert steps == [-1, 1]

    def test_the_parameter_table(self, build):
        window = build()
        table = window.parameters_table

        assert window.copy_table_shortcut.parent() is table and table.columnCount() == 2 and table.rowCount() == 0
        assert [table.horizontalHeaderItem(i).text() for i in range(2)] == ["Parameter", "Value"]
        assert table.minimumHeight() == 220 and not table.verticalHeader().isVisible() and table.alternatingRowColors()
        assert table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers
        assert table.selectionMode() == QTableWidget.SelectionMode.ExtendedSelection

    def test_the_sections_are_titled(self, build):
        titles = {group.title() for group in build().findChildren(QGroupBox)}

        assert {"Pixel information", "Review and manual actions", "Seed and refit", "Visible components", "Fitted parameters"} <= titles


class TestSeedFields:
    def test_the_seed_fields_and_buttons(self, build):
        window = build()

        assert all(isinstance(s, QDoubleSpinBox) and s.decimals() == 6 for s in (window.seed_center, window.seed_fwhm, window.seed_amplitude))
        assert (window.seed_center.minimum(), window.seed_center.maximum()) == (-1e12, 1e12)
        assert window.seed_fwhm.minimum() < 1e-6 and window.seed_fwhm.maximum() == 1e12
        assert [c.text() for c in (window.fix_center_check, window.fix_fwhm_check, window.fix_amplitude_check)] == ["Fix"] * 3
        assert [b.text() for b in (window.use_current_seed_button, window.refit_seed_button, window.refit_skipped_button, window.reset_automatic_button)] == [
            "Use current fit as seed", "Refit with seeds", "Refit skipped pixel", "Reset to automatic fit",
        ]
        assert window.show_legend_check.isChecked() and window.show_legend_check.text() == "Show component legend"

    def test_the_current_fit_becomes_the_seed(self, build):
        window = build(make_selection(peak_position=520.5, fwhm=12.25, peak_amplitude=7.5))

        window.use_current_seed_button.click()

        assert (window.seed_center.value(), window.seed_fwhm.value(), window.seed_amplitude.value()) == (520.5, 12.25, 7.5)

    def test_missing_fit_values_leave_the_seed_fields_alone(self, build):
        window = build(make_selection(peak_position=None, fwhm=None, peak_amplitude=None))
        window.seed_center.setValue(3.0)

        window.use_current_seed_button.click()

        assert window.seed_center.value() == 3.0


class TestComponentVisibility:
    def components(self, *names):
        return [SimpleNamespace(name=name) for name in names]

    def test_every_component_gets_a_checked_box(self, build):
        window = build()

        window._rebuild_component_visibility(self.components("A", "B"))

        boxes = window._component_visibility
        assert sorted(boxes) == [0, 1] and [boxes[i].text() for i in (0, 1)] == ["A", "B"]
        assert all(isinstance(b, QCheckBox) and b.isChecked() for b in boxes.values())
        assert window.component_visibility_layout.count() == 2

    def test_rebuilding_replaces_the_boxes(self, build):
        window = build()
        window._rebuild_component_visibility(self.components("A", "B"))

        window._rebuild_component_visibility(self.components("C"))

        assert list(window._component_visibility) == [0] and window.component_visibility_layout.count() == 1

    def test_hiding_a_component_redraws(self, build):
        window = build()
        window._rebuild_component_visibility(self.components("A", "B"))
        before = len(build.refreshes)

        window._component_visibility[1].setChecked(False)

        assert window._component_visible == {1: False} and build.refreshes[before:] == [window.pixel_selection]


class TestHeatmapParent:
    def test_a_plain_parent_is_not_a_heatmap_window(self, build, qtbot):
        plain = QMainWindow()
        qtbot.addWidget(plain)

        assert build(parent=plain)._get_heatmap_parent() is None and build()._get_heatmap_parent() is None

    def test_a_parent_with_a_canvas_is_the_heatmap_window(self, build, qtbot):
        parent = FakeHeatmapParent()
        qtbot.addWidget(parent)

        assert build(parent=parent)._get_heatmap_parent() is parent

    def test_the_fit_map_comes_from_the_heatmap_when_there_is_one(self, build, qtbot):
        fit_map = SimpleNamespace(components=None)
        parent = FakeHeatmapParent(fit_map)
        qtbot.addWidget(parent)

        assert build(parent=parent, dataset=make_dataset())._get_selected_fit_map() is fit_map

    def test_otherwise_it_comes_from_the_dataset(self, build):
        dataset = make_dataset()

        assert build(dataset=dataset)._get_selected_fit_map() is dataset.fit_result_map
        assert build()._get_selected_fit_map() is None


class TestRefitDispatch:
    @pytest.fixture
    def window(self, build, monkeypatch):
        window = build(dataset=make_dataset())
        window.calls = []
        monkeypatch.setattr(window, "_run_deconvolution_trial_fit", lambda **kwargs: window.calls.append(("trial", kwargs)))
        monkeypatch.setattr(window, "_refit_deconvolution_with_seeds", lambda: window.calls.append("deconvolution seeds"))
        monkeypatch.setattr(window, "_refit_single_peak_with_seeds", lambda: window.calls.append("single seeds"))

        return window

    def test_a_skipped_pixel_is_only_refitted_for_deconvolution_maps(self, window):
        window._refit_skipped_pixel()

        assert window.calls == []

        window.application_dataset.fit_result_map.components = [DeconvolutionComponent(name="A")]
        window._refit_skipped_pixel()

        assert window.calls == [("trial", {})]

    def test_seeded_refits_follow_the_kind_of_map(self, window):
        window.refit_seed_button.click()

        assert window.calls == ["single seeds"]

        window.application_dataset.fit_result_map.components = [DeconvolutionComponent(name="A")]
        window.refit_seed_button.click()

        assert window.calls[-1] == "deconvolution seeds"


class TestSingleSeededRefit:
    @pytest.fixture
    def fits(self, monkeypatch):
        calls = []
        result = SimpleNamespace(fit_status="valid", error_message="", peak_position=5.0, fwhm=1.0, r_squared=0.99)
        monkeypatch.setattr(module, "fit_single_spectrum", lambda *args: calls.append(args) or result)

        return SimpleNamespace(calls=calls, result=result)

    def test_without_a_dataset_nothing_happens(self, build, fits):
        window = build()

        window._refit_single_peak_with_seeds()

        assert fits.calls == []

    def test_the_seeds_and_fixed_parameters_are_passed_to_the_fit(self, build, fits, monkeypatch, capsys):
        window = build(dataset=make_dataset(fit_settings={"existing": 1}))
        applied = []
        monkeypatch.setattr(window, "_apply_trial_result", applied.append)
        window.seed_center.setValue(520.5)
        window.seed_fwhm.setValue(12.0)
        window.seed_amplitude.setValue(7.0)
        window.fix_center_check.setChecked(True)
        window.fix_amplitude_check.setChecked(True)

        window.refit_seed_button.click()

        axis, raw, model, settings = fits.calls[0]
        assert axis is window.spectral_axis and raw.tolist() == RAW.tolist() and model == "Gaussian"
        assert settings == {
            "existing": 1, "initial_peak_position": 520.5, "initial_fwhm": 12.0, "target_peak_position": 520.5,
            "user_seeded_refit": True, "fast_mode": False, "maximum_fev": 30000,
            "fixed_parameters": {"center": 520.5, "amplitude": 7.0},
        }
        assert applied == [fits.result] and capsys.readouterr().out == ""

    def test_a_fixed_width_is_passed_to_the_fit(self, build, fits, monkeypatch):
        window = build(dataset=make_dataset())
        monkeypatch.setattr(window, "_apply_trial_result", lambda result: None)
        window.seed_fwhm.setValue(12.0)
        window.fix_fwhm_check.setChecked(True)

        window.refit_seed_button.click()

        assert fits.calls[0][3]["fixed_parameters"] == {"fwhm": 12.0}

    def test_the_stored_settings_are_not_changed(self, build, fits, monkeypatch):
        dataset = make_dataset(fit_settings={"existing": 1})
        window = build(dataset=dataset)
        monkeypatch.setattr(window, "_apply_trial_result", lambda result: None)

        window._refit_single_peak_with_seeds()

        assert dataset.fit_settings == {"existing": 1}


class TestDeconvolutionSeededRefit:
    @pytest.fixture
    def components(self):
        return [DeconvolutionComponent(name="A"), DeconvolutionComponent(name="B"), DeconvolutionComponent(name="C")]

    def refit(self, build, qtbot, monkeypatch, components, selected=None):
        fit_map = SimpleNamespace(components=components)
        dataset = make_dataset(fit_settings={"existing": 1}, fit_result_map=fit_map)
        parent = None

        if selected is not None:
            parent = FakeHeatmapParent(fit_map, selected)
            qtbot.addWidget(parent)

        window = build(dataset=dataset, parent=parent)
        trials = []
        monkeypatch.setattr(window, "_run_deconvolution_trial_fit", lambda **kwargs: trials.append(kwargs))
        window.seed_center.setValue(123.5)
        window.seed_fwhm.setValue(4.5)
        window.seed_amplitude.setValue(6.5)
        window.fix_fwhm_check.setChecked(True)

        window._refit_deconvolution_with_seeds()

        return trials[0]

    def test_without_a_heatmap_window_the_first_component_is_seeded(self, build, qtbot, monkeypatch, components):
        trial = self.refit(build, qtbot, monkeypatch, components)

        seeded = trial["components"]
        assert (seeded[0].center, seeded[0].fwhm, seeded[0].amplitude) == (123.5, 4.5, 6.5)
        assert (seeded[0].fixed_center, seeded[0].fixed_fwhm, seeded[0].fixed_amplitude) == (False, True, False)
        assert seeded[1] is components[1] and seeded[2] is components[2]
        assert trial["fit_settings"] == {"existing": 1, "fast_mode": False, "maximum_fev": 30000}

    @pytest.mark.parametrize("selected, seeded_index", [(1, 1), (2, 2), (7, 2), (-3, 0)])
    def test_the_component_selected_in_the_heatmap_is_seeded(self, build, qtbot, monkeypatch, components, selected, seeded_index):
        seeded = self.refit(build, qtbot, monkeypatch, components, selected)["components"]

        assert [c.center == 123.5 for c in seeded] == [i == seeded_index for i in range(3)]


class TestMasking:
    def test_without_a_dataset_nothing_is_masked(self, build):
        window = build()

        assert window._is_pixel_masked() is False

        window._toggle_mask()

        assert len(build.refreshes) == 1

    def test_the_mask_state_of_the_pixel(self, build):
        mask = np.zeros((2, 3), dtype=bool)
        mask[1, 2] = True

        assert build(dataset=make_dataset(masked_pixels=mask))._is_pixel_masked() is True
        assert build(dataset=make_dataset())._is_pixel_masked() is False

    @pytest.mark.parametrize("masked", [np.zeros((1, 1), dtype=bool), 5])
    def test_unusable_masks_mean_not_masked(self, build, masked):
        assert build(dataset=make_dataset(masked_pixels=masked))._is_pixel_masked() is False

    def test_toggling_creates_the_mask_and_flips_the_pixel(self, build):
        dataset = make_dataset()
        window = build(dataset=dataset)

        window._toggle_mask()

        assert dataset.masked_pixels.shape == (2, 3) and dataset.masked_pixels[1, 2] and dataset.masked_pixels.sum() == 1
        assert message(window) == "Pixel row 1, column 2 masked." and build.refreshes[-1] is window.pixel_selection

        window._toggle_mask()

        assert not dataset.masked_pixels[1, 2] and message(window) == "Pixel row 1, column 2 unmasked."

    def test_a_misshapen_mask_is_replaced(self, build):
        dataset = make_dataset(masked_pixels=np.zeros((1, 1), dtype=bool))

        build(dataset=dataset)._toggle_mask()

        assert dataset.masked_pixels.shape == (2, 3)

    def test_the_heatmap_is_redrawn_after_masking(self, build, qtbot):
        parent = FakeHeatmapParent(None)
        qtbot.addWidget(parent)
        window = build(dataset=make_dataset(), parent=parent)

        window.mask_button.click()

        assert parent.renders == [True]


class TestRestore:
    def test_the_original_fit_comes_back_and_the_pixel_is_unmasked(self, build, qtbot, monkeypatch):
        mask = np.zeros((2, 3), dtype=bool)
        mask[1, 2] = True
        parent = FakeHeatmapParent(None)
        qtbot.addWidget(parent)
        original = make_selection()
        window = build(original, dataset=make_dataset(masked_pixels=mask), parent=parent)
        cancelled = []
        monkeypatch.setattr(window, "_cancel_trial_fit", lambda: cancelled.append(True))
        window.pixel_selection = make_selection(peak_position=9.0)

        window.restore_button.click()

        assert cancelled == [True] and window.pixel_selection is original and not mask[1, 2]
        assert build.refreshes[-1] is original and parent.renders == [True]
        assert message(window) == "Automatic fit restored and pixel unmasked."

    @pytest.mark.parametrize("masked", [None, np.zeros((1, 1), dtype=bool)])
    def test_missing_or_small_masks_are_tolerated(self, build, monkeypatch, masked):
        window = build(dataset=make_dataset(masked_pixels=masked))
        monkeypatch.setattr(window, "_cancel_trial_fit", lambda: None)

        window._restore_automatic_fit()

        assert message(window) == "Automatic fit restored and pixel unmasked."

    def test_it_works_without_a_dataset(self, build, monkeypatch):
        window = build()
        monkeypatch.setattr(window, "_cancel_trial_fit", lambda: None)

        window._restore_automatic_fit()

        assert message(window).startswith("Automatic fit restored")


class TestTrialFit:
    def test_a_deconvolution_map_uses_the_deconvolution_trial(self, build, monkeypatch):
        window = build(dataset=make_dataset(fit_result_map=SimpleNamespace(components=[DeconvolutionComponent(name="A")])))
        trials = []
        monkeypatch.setattr(window, "_run_deconvolution_trial_fit", lambda **kwargs: trials.append(kwargs))

        window.trial_fit_button.click()

        assert trials == [{}]

    def test_without_a_dataset_the_user_is_told(self, build):
        window = build()

        window.trial_fit_button.click()

        assert message(window) == "Application dataset is unavailable."

    def test_a_single_peak_trial_uses_forced_settings(self, build, monkeypatch):
        calls = []
        result = SimpleNamespace()
        monkeypatch.setattr(module, "fit_single_spectrum", lambda *args: calls.append(args) or result)
        dataset = make_dataset(fit_settings={"existing": 1})
        window = build(dataset=dataset)
        applied = []
        monkeypatch.setattr(window, "_apply_trial_result", applied.append)

        window.trial_fit_button.click()

        axis, raw, model, settings = calls[0]
        assert model == "Gaussian" and settings["existing"] == 1 and settings["user_seeded_refit"] is True
        assert settings["initial_peak_position"] == pytest.approx(5.0) and applied == [result] and dataset.fit_settings == {"existing": 1}


class TestStartWidth:
    def test_the_width_is_measured_between_the_half_height_points(self):
        assert PixelWindow._estimate_trial_fwhm(AXIS, RAW, 50) == pytest.approx(1.8, abs=0.05)

    def test_a_dip_is_measured_the_same_way(self):
        assert PixelWindow._estimate_trial_fwhm(AXIS, -RAW, 50) == pytest.approx(1.8, abs=0.05)

    def test_flat_data_falls_back_to_a_tenth_of_the_range(self):
        assert PixelWindow._estimate_trial_fwhm(AXIS, np.ones(AXIS.size), 50) == pytest.approx(1.0)


class TestForcedTrialSettings:
    def window(self, build, raw):
        return build(make_selection(raw=raw), dataset=make_dataset())

    def two_features(self):
        raw = np.zeros(AXIS.size)
        raw += 1.0 * np.exp(-(((AXIS - 3.0) / 0.5) ** 2))
        raw -= 2.0 * np.exp(-(((AXIS - 7.0) / 0.5) ** 2))

        return raw

    def test_the_strongest_positive_feature_seeds_the_fit(self, build):
        settings = self.window(build, RAW)._forced_trial_settings({})

        assert settings["initial_peak_position"] == pytest.approx(5.0) and settings["target_peak_position"] == pytest.approx(5.0)
        assert settings["initial_fwhm"] == pytest.approx(1.8, abs=0.05)
        assert (settings["user_seeded_refit"], settings["fast_mode"], settings["maximum_fev"]) == (True, False, 30000)
        assert settings["return_fitted_curve"] is True and settings["fixed_parameters"] == {}

    @pytest.mark.parametrize("direction, expected", [("Negative only", 7.0), ("Both directions", 7.0), ("Positive only", 3.0)])
    def test_the_peak_direction_decides_which_feature_is_used(self, build, direction, expected):
        settings = self.window(build, self.two_features())._forced_trial_settings({"peak_direction": direction})

        assert settings["initial_peak_position"] == pytest.approx(expected)

    def test_a_target_position_overrides_the_strongest_feature(self, build):
        settings = self.window(build, self.two_features())._forced_trial_settings({"target_peak_position": 3.04})

        assert settings["initial_peak_position"] == pytest.approx(3.0)

    def test_the_analysis_range_limits_the_search(self, build):
        raw = self.two_features()

        settings = self.window(build, raw)._forced_trial_settings({"roi_minimum": 2.0, "roi_maximum": 4.0})

        assert settings["initial_peak_position"] == pytest.approx(3.0)

    def test_a_range_with_too_few_points_is_ignored(self, build):
        settings = self.window(build, RAW)._forced_trial_settings({"roi_minimum": 5.0, "roi_maximum": 5.2})

        assert settings["initial_peak_position"] == pytest.approx(5.0)

    def test_too_little_usable_data_gives_only_the_forced_flags(self, build):
        raw = np.full(AXIS.size, np.nan)
        raw[:3] = 1.0

        settings = self.window(build, raw)._forced_trial_settings({})

        assert settings == {
            "user_seeded_refit": True, "fast_mode": False, "maximum_fev": 30000, "return_fitted_curve": True, "fixed_parameters": {},
        }


class TestTrialResult:
    def test_the_trial_is_shown_with_its_residual(self, build):
        window = build()
        fitted = RAW * 0.5
        result = SingleFitResult(peak_position=5.0, fitted_curve=fitted)

        window._apply_trial_result(result)

        trial = window.trial_pixel_selection
        assert (trial.row_index, trial.column_index, trial.x_position, trial.y_position) == (1, 2, 2.5, 0.5)
        assert trial.fit_result is result and np.array_equal(trial.fitted_spectrum, fitted)
        assert np.allclose(trial.residual, RAW - fitted) and build.refreshes[-1] is trial
        assert window.accept_trial_button.isEnabled() and window.cancel_trial_button.isEnabled()
        assert message(window) == "Trial fit completed. Accept or cancel the result."

    def test_invalid_points_have_no_residual(self, build):
        window = build()
        fitted = RAW.copy()
        fitted[3] = np.nan

        window._apply_trial_result(SingleFitResult(fitted_curve=fitted))

        assert np.isnan(window.trial_pixel_selection.residual[3]) and not np.isnan(window.trial_pixel_selection.residual[4])

    @pytest.mark.parametrize("curve", [None, np.ones(5)])
    def test_without_a_matching_curve_there_is_no_residual(self, build, curve):
        window = build()

        window._apply_trial_result(SingleFitResult(fitted_curve=curve))

        assert window.trial_pixel_selection.residual is None
