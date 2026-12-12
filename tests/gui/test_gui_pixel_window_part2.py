# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The pixel window, second part: deconvolution trial fits, accept and cancel, copy, image export and plot helpers."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMainWindow, QTableWidgetItem

from spectramap.analysis import two_d_deconvolution
from spectramap.analysis.two_d_deconvolution import DeconvolutionComponent, _component_curve
from spectramap.core.data_models import PixelSelection, SingleFitResult
from spectramap.gui import pixel_window as module
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, VIEW_ORIGINAL, FillSettings
from spectramap.gui.pixel_window import PixelWindow

pytestmark = pytest.mark.gui

AXIS = np.linspace(0.0, 10.0, 101)
RAW = np.exp(-(((AXIS - 5.0) / 1.0) ** 2))
COMP_A = DeconvolutionComponent(name="A", center=5.0, fwhm=1.0, amplitude=2.0)
COMP_B = DeconvolutionComponent(name="B", center=7.0, fwhm=1.5, amplitude=1.0)
FINITE_LABELS = lambda axes: [line.get_label() for line in axes.lines if not line.get_label().startswith("_")]


def make_selection(raw=None, row=1, column=2, fitted=None, residual=None, **fit_values):
    values = dict(peak_position=5.0, fwhm=1.0, peak_amplitude=2.0)
    values.update(fit_values)

    return PixelSelection(
        row_index=row, column_index=column, x_position=2.5, y_position=0.5,
        raw_spectrum=RAW.copy() if raw is None else np.asarray(raw, dtype=float), fitted_spectrum=fitted, residual=residual,
        fit_result=SingleFitResult(**values),
    )


def make_dataset(**overrides):
    values = dict(
        fit_settings={}, fit_model_name="Gaussian", masked_pixels=None, peak_labels=[], peak_result_maps=[], is_calibrated=False,
        spectral_dataset=SimpleNamespace(metadata=SimpleNamespace(size_x=3, size_y=2)),
        fit_result_map=SimpleNamespace(components=None),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def deconvolution_map(**extra):
    values = dict(
        components=[COMP_A, COMP_B], baseline_mode="Linear",
        fit_minimum=np.array([[2.0, 3.0], [np.nan, 4.0]]), fit_maximum=np.array([[8.0, 9.0], [np.nan, 7.0]]),
    )
    values.update(extra)

    return SimpleNamespace(**values)


def fitted_result(r_squared=0.95, baseline=True):
    x = AXIS[20:81]

    return SimpleNamespace(
        components=[
            DeconvolutionComponent(name="A", center=5.0, fwhm=1.0, amplitude=2.0),
            DeconvolutionComponent(name="B", center=7.0, fwhm=1.5, amplitude=1.0),
        ],
        r_squared=r_squared, x=x, baseline=np.zeros(x.size) if baseline else None,
    )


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


@pytest.fixture
def parent_for(qtbot):
    def make(fit_map=None, selected=0):
        parent = FakeHeatmapParent(fit_map, selected)
        qtbot.addWidget(parent)

        return parent

    return make


def message(window):
    return window.statusBar().currentMessage()


class TestDeconvolutionTrialFit:
    @pytest.fixture
    def fit(self, monkeypatch):
        calls = []
        state = SimpleNamespace(calls=calls, result=fitted_result(), error=None)

        def fake(*args, **kwargs):
            calls.append((args, kwargs))

            if state.error:
                raise state.error

            return state.result

        monkeypatch.setattr(two_d_deconvolution, "fit_single_pixel_deconvolution", fake)

        return state

    def make(self, build, fit_map=None, dataset_settings=None, parent=None):
        dataset = make_dataset(fit_settings=dataset_settings, fit_result_map=fit_map or deconvolution_map())

        return build(dataset=dataset, parent=parent), dataset

    def test_without_a_dataset_nothing_happens(self, build, fit):
        window = build()

        window._run_deconvolution_trial_fit()

        assert fit.calls == [] and window.trial_pixel_selection is None

    def test_without_any_components_the_user_is_told(self, build, fit):
        window = build(dataset=make_dataset())

        window._run_deconvolution_trial_fit()

        assert message(window) == "No deconvolution model is available." and fit.calls == []

    def test_the_fit_gets_the_pixel_the_range_and_the_labeling_rule(self, build, fit):
        window, dataset = self.make(build, dataset_settings={"component_labeling": "left_to_right"})

        window._run_deconvolution_trial_fit()

        (args, kwargs), = fit.calls
        assert args[0] is dataset and args[1] == [COMP_A, COMP_B] and args[2:] == (1, 2)
        assert (kwargs["roi_start"], kwargs["roi_end"], kwargs["baseline_mode"]) == (2.0, 9.0, "Linear")
        assert kwargs["fit_settings"] == {"component_labeling": "left_to_right"}

    def test_the_stored_range_wins_over_the_per_pixel_windows(self, build, fit):
        window, _ = self.make(build, deconvolution_map(roi_minimum=1.0, roi_maximum=10.0))

        window._run_deconvolution_trial_fit()

        assert (fit.calls[0][1]["roi_start"], fit.calls[0][1]["roi_end"]) == (1.0, 10.0)

    def test_without_any_fit_windows_the_range_is_left_open(self, build, fit):
        nothing = np.full((2, 2), np.nan)
        window, _ = self.make(build, deconvolution_map(fit_minimum=nothing, fit_maximum=nothing, baseline_mode=None))

        window._run_deconvolution_trial_fit()

        assert (fit.calls[0][1]["roi_start"], fit.calls[0][1]["roi_end"], fit.calls[0][1]["baseline_mode"]) == (None, None, "Constant")

    def test_explicit_components_and_settings_are_used(self, build, fit):
        window, _ = self.make(build, dataset_settings={"component_labeling": "left_to_right"})
        seeded = [DeconvolutionComponent(name="S", center=4.0)]

        window._run_deconvolution_trial_fit(components=seeded, fit_settings={"component_labeling": "track", "fast_mode": False})

        (args, kwargs), = fit.calls
        assert args[1] == seeded and kwargs["fit_settings"] == {"component_labeling": "track", "fast_mode": False}

    def test_the_default_labeling_rule_is_tracking(self, build, fit):
        window, _ = self.make(build, dataset_settings=None)

        window._run_deconvolution_trial_fit()

        assert fit.calls[0][1]["fit_settings"] == {"component_labeling": "track"}

    def test_the_first_component_is_shown_as_the_trial(self, build, fit):
        window, _ = self.make(build)

        window._run_deconvolution_trial_fit()

        trial = window.trial_pixel_selection
        result = trial.fit_result
        assert (trial.row_index, trial.column_index) == (1, 2) and build.refreshes[-1] is trial
        assert (result.peak_position, result.peak_amplitude, result.peak_intensity, result.fwhm) == (5.0, 2.0, 2.0, 1.0)
        assert (result.r_squared, result.fit_status, result.fit_source, result.error_message) == (0.95, "valid", "manual", "")
        assert (result.fit_minimum, result.fit_maximum) == (pytest.approx(2.0), pytest.approx(8.0)) and result.peak_area is None
        assert np.allclose(trial.fitted_spectrum, _component_curve(AXIS, fit.result.components[0], 5.0, 1.0, 2.0))
        assert np.isnan(trial.residual[0]) and np.isfinite(trial.residual[50]) and result.fit_residual > 0.0
        assert window.accept_trial_button.isEnabled() and window.cancel_trial_button.isEnabled()
        assert message(window) == "Deconvolution trial fit completed. Accept or cancel the result."
        assert window._deconvolution_trial_result is fit.result

    @pytest.mark.parametrize("selected, expected", [(1, 7.0), (5, 7.0), (-2, 5.0)])
    def test_the_component_selected_in_the_heatmap_is_shown(self, build, parent_for, fit, selected, expected):
        fit_map = deconvolution_map()
        window, _ = self.make(build, fit_map, parent=parent_for(fit_map, selected))

        window._run_deconvolution_trial_fit()

        assert window.trial_pixel_selection.fit_result.peak_position == expected

    def test_a_missing_r_squared_marks_the_fit_as_failed(self, build, fit):
        fit.result = fitted_result(r_squared=np.nan)
        window, _ = self.make(build)

        window._run_deconvolution_trial_fit()

        assert window.trial_pixel_selection.fit_result.fit_status == "failed"

    def test_a_failing_fit_is_reported(self, build, fit):
        fit.error = RuntimeError("boom")
        window, _ = self.make(build)

        window._run_deconvolution_trial_fit()

        assert message(window) == "Deconvolution refit failed: boom" and window.trial_pixel_selection is None


class TestAcceptAndCancel:
    def trial(self, window):
        window._apply_trial_result(SingleFitResult(peak_position=6.0))

        return window.trial_pixel_selection

    def test_accepting_without_a_trial_does_nothing(self, build, monkeypatch):
        stored = []
        monkeypatch.setattr(module, "store_single_result", lambda *args: stored.append(args))
        window = build(dataset=make_dataset())

        window._accept_trial_fit()

        assert stored == []

    def test_a_deconvolution_map_stores_through_the_deconvolution_path(self, build, monkeypatch):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map()))
        self.trial(window)
        called = []
        monkeypatch.setattr(window, "_accept_deconvolution_trial_fit", lambda: called.append(True))

        window.accept_trial_button.click()

        assert called == [True]

    def test_without_a_result_map_the_user_is_told(self, build):
        window = build()
        self.trial(window)

        window._accept_trial_fit()

        assert message(window) == "No fit result map is available." and window.trial_pixel_selection is not None

    def test_an_accepted_single_peak_trial_is_stored_and_becomes_the_result(self, build, parent_for, monkeypatch):
        stored = []
        monkeypatch.setattr(module, "store_single_result", lambda *args: stored.append(args))
        dataset = make_dataset()
        parent = parent_for(dataset.fit_result_map)
        window = build(dataset=dataset, parent=parent)
        trial = self.trial(window)

        window.accept_trial_button.click()

        assert stored == [(trial.fit_result, 1, 2, dataset.fit_result_map)] and trial.fit_result.fit_source == "manual"
        assert window.original_pixel_selection is trial and window.pixel_selection is trial and window.trial_pixel_selection is None
        assert not window.accept_trial_button.isEnabled() and not window.cancel_trial_button.isEnabled()
        assert build.refreshes[-1] is trial and parent.renders == [True] and message(window) == "Trial fit accepted and stored."

    def test_the_next_flagged_pixel_can_follow_automatically(self, build, monkeypatch):
        monkeypatch.setattr(module, "store_single_result", lambda *args: None)
        window = build(dataset=make_dataset())
        steps = []
        monkeypatch.setattr(window, "_go_to_flagged", steps.append)
        window.auto_next_check.setChecked(True)
        self.trial(window)

        window._accept_trial_fit()

        assert steps == [1]

    def test_cancelling_without_a_trial_does_nothing(self, build):
        window = build()
        before = len(build.refreshes)

        window._cancel_trial_fit()

        assert len(build.refreshes) == before

    def test_cancelling_restores_the_previous_result(self, build):
        original = make_selection()
        window = build(original)
        self.trial(window)

        window.cancel_trial_button.click()

        assert window.trial_pixel_selection is None and build.refreshes[-1] is original
        assert not window.accept_trial_button.isEnabled() and not window.cancel_trial_button.isEnabled()
        assert message(window) == "Trial fit cancelled; previous result restored."


class TestAcceptDeconvolutionTrial:
    @pytest.fixture
    def stored(self, monkeypatch):
        calls = []
        monkeypatch.setattr(two_d_deconvolution, "store_deconvolution_pixel_result", lambda *args: calls.append(args))

        return calls

    def window(self, build, maps, dataset_none=False):
        dataset = None if dataset_none else make_dataset(fit_result_map=deconvolution_map(), peak_result_maps=maps)
        window = build(dataset=dataset)
        window._apply_trial_result(SingleFitResult(peak_position=6.0))
        window._deconvolution_trial_result = SimpleNamespace(baseline_mode="Polynomial degree 2")
        window._deconvolution_trial_components = [COMP_A]

        return window

    def test_nothing_is_stored_without_a_trial_result(self, build, stored):
        window = build(dataset=make_dataset(peak_result_maps=[SimpleNamespace()]))
        window._apply_trial_result(SingleFitResult())

        window._accept_deconvolution_trial_fit()

        assert stored == []

    @pytest.mark.parametrize("maps, no_dataset", [([], False), ([SimpleNamespace()], True)])
    def test_nothing_is_stored_without_a_dataset_or_result_maps(self, build, stored, maps, no_dataset):
        window = self.window(build, maps, dataset_none=no_dataset)

        window._accept_deconvolution_trial_fit()

        assert stored == [] and window.trial_pixel_selection is not None

    def test_the_trial_is_written_to_every_component_map(self, build, stored, parent_for):
        with_mode, without_mode = SimpleNamespace(baseline_mode="Constant"), SimpleNamespace()
        window = self.window(build, [with_mode, without_mode])
        trial = window.trial_pixel_selection

        window.accept_trial_button.click()

        fit, components, maps, row, column, axis = stored[0]
        assert fit is window._deconvolution_trial_result and components == [COMP_A] and maps == [with_mode, without_mode]
        assert (row, column) == (1, 2) and np.array_equal(axis, AXIS)
        assert with_mode.baseline_mode == "Polynomial degree 2" and not hasattr(without_mode, "baseline_mode")
        assert window.pixel_selection is trial and window.original_pixel_selection is trial and window.trial_pixel_selection is None
        assert not window.accept_trial_button.isEnabled() and message(window) == "Deconvolution trial fit accepted and stored."

    def test_the_heatmap_is_redrawn_and_the_next_pixel_may_follow(self, build, stored, parent_for, monkeypatch):
        dataset = make_dataset(fit_result_map=deconvolution_map(), peak_result_maps=[SimpleNamespace(baseline_mode="x")])
        parent = parent_for(dataset.fit_result_map)
        window = build(dataset=dataset, parent=parent)
        window._apply_trial_result(SingleFitResult())
        window._deconvolution_trial_result = SimpleNamespace()
        window._deconvolution_trial_components = [COMP_A]
        steps = []
        monkeypatch.setattr(window, "_go_to_flagged", steps.append)
        window.auto_next_check.setChecked(True)

        window._accept_deconvolution_trial_fit()

        assert parent.renders == [True] and steps == [1] and dataset.peak_result_maps[0].baseline_mode == "x"


class TestCopyParameters:
    @pytest.fixture
    def window(self, build):
        window = build()
        table = window.parameters_table
        table.setRowCount(3)
        for row, (name, value) in enumerate((("Center", "5"), ("FWHM", "1.2"), ("Area", "3.4"))):
            table.setItem(row, 0, QTableWidgetItem(name))
            table.setItem(row, 1, QTableWidgetItem(value))

        return window

    def test_the_selected_rows_are_copied_as_tab_separated_text(self, window):
        window.parameters_table.item(0, 0).setSelected(True)
        window.parameters_table.item(2, 1).setSelected(True)

        window.copy_selected_parameters()

        assert QApplication.clipboard().text() == "Center\t5\nArea\t3.4"

    def test_a_missing_cell_is_copied_as_empty_text(self, window):
        window.parameters_table.takeItem(1, 1)
        window.parameters_table.item(1, 0).setSelected(True)

        window.copy_selected_parameters()

        assert QApplication.clipboard().text() == "FWHM\t"

    def test_without_a_selection_the_clipboard_is_left_alone(self, window):
        QApplication.clipboard().setText("unchanged")

        window.copy_selected_parameters()

        assert QApplication.clipboard().text() == "unchanged"


class TestImageExport:
    @pytest.fixture
    def exports(self, monkeypatch):
        state = SimpleNamespace(calls=[], error=None)

        def export(figure, parent, dpi, title):
            state.calls.append((figure, parent, dpi, title))

            if state.error:
                raise state.error

        monkeypatch.setattr(module, "export_figure", export)

        return state

    def test_the_chosen_subplot_is_redrawn_into_a_new_figure(self, build, exports):
        window = build()
        axes = window.canvas.axes[1]
        axes.plot([0, 1, 2], [1, 4, 9], color="red", linestyle="--", linewidth=2.0, label="Fit")
        axes.plot([0, 1, 2], [2, 3, 4])
        axes.set_title("Zoomed Spectrum")
        axes.set_xlim(0.5, 1.5)
        axes.set_ylim(0.0, 10.0)

        window.save_subplot_image(1)

        figure, parent, dpi, title = exports.calls[0]
        copied = figure.axes[0]
        assert parent is window and dpi == 300 and title == "Save spectrum image"
        assert [list(line.get_ydata()) for line in copied.lines] == [[1, 4, 9], [2, 3, 4]]
        assert copied.lines[0].get_color() == "red" and copied.lines[0].get_linestyle() == "--" and copied.lines[0].get_linewidth() == 2.0
        assert copied.get_title() == "Zoomed Spectrum" and copied.get_xlim() == (0.5, 1.5) and copied.get_ylim() == (0.0, 10.0)
        assert copied.get_xlabel() == "" and copied.get_ylabel() == ""
        assert [text.get_text() for text in copied.get_legend().get_texts()] == ["Fit"]

    def test_unlabelled_data_gets_no_legend(self, build, exports):
        window = build()
        window.canvas.axes[2].plot([0, 1], [1, 2])

        window.save_subplot_image(2)

        assert exports.calls[0][0].axes[0].get_legend() is None

    def test_an_export_failure_is_shown_in_the_status_bar(self, build, exports):
        exports.error = OSError("disk full")
        window = build()

        window.save_subplot_image(0)

        assert message(window) == "Image export failed: disk full"


class TestTrialCurves:
    def test_there_are_no_curves_without_a_trial_result(self, build):
        assert build()._trial_curves(AXIS) is None

    def test_the_total_is_limited_to_the_fitted_range_with_its_baseline(self, build):
        window = build()
        result = fitted_result()
        result.baseline = np.full(result.x.size, 0.5)
        window._deconvolution_trial_result = result

        curves, total = window._trial_curves(AXIS)

        parts = [_component_curve(AXIS, c, c.center, c.fwhm, c.amplitude) for c in result.components]
        assert [name for name, _ in curves] == ["A", "B"] and np.isnan(total[0]) and np.isnan(total[-1])
        assert total[50] == pytest.approx(parts[0][50] + parts[1][50] + 0.5)

    def test_without_a_baseline_the_total_is_the_plain_sum(self, build):
        window = build()
        window._deconvolution_trial_result = fitted_result(baseline=False)

        curves, total = window._trial_curves(AXIS)

        assert np.all(np.isfinite(total)) and np.allclose(total, curves[0][1] + curves[1][1])


class TestDeconvolutionPlot:
    def prepare(self, build, monkeypatch, view=VIEW_COMPONENTS, mask=None, stored_total=None):
        maps = [
            SimpleNamespace(peak_position=np.full((2, 3), c.center), fwhm=np.full((2, 3), c.fwhm), peak_amplitude=np.full((2, 3), c.amplitude))
            for c in (COMP_A, COMP_B)
        ]

        if stored_total is not None:
            maps[0].total_fitted_curves = np.full((2, 3, AXIS.size), stored_total)

        window = build(dataset=make_dataset(peak_result_maps=maps))
        window.fill_controls = SimpleNamespace(settings=lambda: FillSettings(mode="Off", view=view))
        monkeypatch.setattr(window, "_deconvolution_roi_mask", lambda x: np.ones(x.shape, dtype=bool) if mask is None else mask(x), raising=False)

        return window

    def draw(self, window, index=0):
        window._plot_deconvolution_pixel(window.pixel_selection, None, [COMP_A, COMP_B], index)

        return window.canvas.axes

    def test_everything_is_drawn_in_the_components_view(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)

        axes = self.draw(window)

        assert FINITE_LABELS(axes[0]) == ["Experimental", "Total fit", "A", "B"]
        assert FINITE_LABELS(axes[1]) == ["Experimental", "Total fit", "A"]
        assert axes[0].get_title() == "Experimental, total fit, and components" and axes[2].get_title() == "Residuals"
        assert axes[1].get_title() == "Experimental and selected component: A"
        assert len(axes[2].lines) == 2 and axes[0].get_legend() is not None

    def test_the_total_is_the_sum_of_the_component_curves_by_default(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)

        axes = self.draw(window)

        expected = sum(_component_curve(AXIS, c, c.center, c.fwhm, c.amplitude) for c in (COMP_A, COMP_B))
        total = next(line for line in axes[0].lines if line.get_label() == "Total fit")
        assert np.allclose(total.get_ydata(), expected)

    def test_a_stored_total_curve_is_preferred(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch, stored_total=0.125)

        axes = self.draw(window)

        total = next(line for line in axes[0].lines if line.get_label() == "Total fit")
        assert np.allclose(total.get_ydata(), 0.125)

    def test_the_original_data_view_shows_only_the_data_and_its_residual_axis(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch, view=VIEW_ORIGINAL)

        axes = self.draw(window)

        assert FINITE_LABELS(axes[0]) == ["Experimental"] and FINITE_LABELS(axes[1]) == ["Experimental"]
        assert len(axes[2].lines) == 2

    def test_the_fit_view_leaves_out_the_components(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch, view=VIEW_FIT)

        axes = self.draw(window)

        assert FINITE_LABELS(axes[0]) == ["Experimental", "Total fit"] and FINITE_LABELS(axes[1]) == ["Experimental", "Total fit"]

    def test_hidden_components_and_legends_are_respected(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)
        window._component_visible = {0: False}
        window._legend_visible = False

        axes = self.draw(window)

        assert FINITE_LABELS(axes[0]) == ["Experimental", "Total fit", "B"]
        assert axes[0].get_legend() is None and axes[1].get_legend() is None

    def test_a_component_without_finite_values_is_skipped(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)
        window.application_dataset.peak_result_maps[1].fwhm[:] = np.nan

        axes = self.draw(window)

        assert FINITE_LABELS(axes[0]) == ["Experimental", "Total fit", "A"]

    def test_the_selected_component_follows_the_index_within_range(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)

        assert self.draw(window, 1)[1].get_title() == "Experimental and selected component: B"
        assert self.draw(window, 9)[1].get_title() == "Experimental and selected component: B"

    def test_only_the_analysis_range_is_drawn(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch, mask=lambda x: (x >= 4.0) & (x <= 6.0))

        axes = self.draw(window)

        data = axes[0].lines[0].get_xdata()
        assert min(data) >= 4.0 - 1e-9 and max(data) <= 6.0 + 1e-9

    def test_a_trial_is_drawn_from_the_trial_result(self, build, monkeypatch):
        window = self.prepare(build, monkeypatch)
        window._apply_trial_result(SingleFitResult())
        window._deconvolution_trial_result = fitted_result()

        window._plot_deconvolution_pixel(window.trial_pixel_selection, None, [COMP_A, COMP_B], 0)

        total = next(line for line in window.canvas.axes[0].lines if line.get_label() == "Total fit")
        assert FINITE_LABELS(window.canvas.axes[0]) == ["Experimental", "Total fit", "A", "B"] and np.isnan(total.get_ydata()[0])


class TestExportArrays:
    @pytest.fixture
    def window(self, build, monkeypatch):
        window = build()
        monkeypatch.setattr(window, "_deconvolution_export_arrays", lambda pixel, x, raw: None, raising=False)

        return window

    def test_missing_curves_become_empty_columns(self, window):
        x, raw, fitted, residual = window._selected_arrays()

        assert np.array_equal(x, AXIS) and np.array_equal(raw, RAW) and np.all(np.isnan(fitted)) and np.all(np.isnan(residual))

    def test_stored_curves_are_returned_as_float_arrays(self, build, monkeypatch):
        window = build(make_selection(fitted=list(RAW * 0.5), residual=list(RAW * 0.5)))
        monkeypatch.setattr(window, "_deconvolution_export_arrays", lambda pixel, x, raw: None, raising=False)

        _, _, fitted, residual = window._selected_arrays()

        assert np.allclose(fitted, RAW * 0.5) and np.allclose(residual, RAW * 0.5)

    def test_a_deconvolution_pixel_supplies_its_own_curves(self, build, monkeypatch):
        window = build()
        monkeypatch.setattr(window, "_deconvolution_export_arrays", lambda pixel, x, raw: (np.ones(AXIS.size), np.zeros(AXIS.size)), raising=False)

        _, _, fitted, residual = window._selected_arrays()

        assert fitted.sum() == AXIS.size and residual.sum() == 0.0

    @pytest.mark.parametrize("change, text", [
        (dict(raw=np.ones(5)), "raw-data"),
        (dict(fitted=np.ones(5)), "fitted-data"),
        (dict(residual=np.ones(5)), "residual"),
    ])
    def test_arrays_of_the_wrong_length_are_rejected(self, build, monkeypatch, change, text):
        window = build(make_selection(**change))
        monkeypatch.setattr(window, "_deconvolution_export_arrays", lambda pixel, x, raw: None, raising=False)

        with pytest.raises(RuntimeError, match=f"Spectral X and {text} arrays have different lengths"):
            window._selected_arrays()


class TestMasksAndLabels:
    def test_a_deconvolution_map_uses_its_own_range(self, build, monkeypatch):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map()))
        sentinel = np.array([True, False])
        monkeypatch.setattr(window, "_deconvolution_roi_mask", lambda x: sentinel, raising=False)

        assert window._roi_mask(AXIS, np.full(AXIS.size, np.nan)) is sentinel

    def test_the_fitted_values_define_the_range_first(self, build):
        window = build(dataset=make_dataset())
        fitted = np.full(AXIS.size, np.nan)
        fitted[10:20] = 1.0

        assert np.flatnonzero(window._roi_mask(AXIS, fitted)).tolist() == list(range(10, 20))

    def test_then_the_analysis_range(self, build):
        window = build(dataset=make_dataset(fit_settings={"roi_minimum": 6.0, "roi_maximum": 2.0}))

        mask = window._roi_mask(AXIS, np.full(AXIS.size, np.nan))

        assert AXIS[mask].min() >= 2.0 - 1e-9 and AXIS[mask].max() <= 6.0 + 1e-9

    def test_then_the_fit_window_of_the_pixel(self, build):
        window = build(make_selection(fit_minimum=3.0, fit_maximum=4.0), dataset=make_dataset())

        mask = window._roi_mask(AXIS, np.full(AXIS.size, np.nan))

        assert AXIS[mask].min() >= 3.0 - 1e-9 and AXIS[mask].max() <= 4.0 + 1e-9

    def test_a_range_with_too_few_points_falls_through(self, build):
        window = build(make_selection(fit_minimum=3.0, fit_maximum=4.0), dataset=make_dataset(fit_settings={"roi_minimum": 5.0, "roi_maximum": 5.01}))

        mask = window._roi_mask(AXIS, np.full(AXIS.size, np.nan))

        assert AXIS[mask].max() <= 4.0 + 1e-9

    def test_finally_everything(self, build):
        window = build()

        assert window._roi_mask(AXIS, np.full(AXIS.size, np.nan)).all()

    def test_the_zoom_covers_three_widths_either_side(self, build):
        mask = build(make_selection(peak_position=5.0, fwhm=0.5))._zoom_mask(AXIS)

        assert AXIS[mask].min() >= 3.5 - 1e-9 and AXIS[mask].max() <= 6.5 + 1e-9 and mask.sum() > 20

    @pytest.mark.parametrize("fit_values", [dict(peak_position=None), dict(fwhm=None), dict(fwhm=0.0), dict(fwhm=-1.0), dict(peak_position=np.nan)])
    def test_no_valid_peak_means_no_zoomed_export(self, build, fit_values):
        with pytest.raises(RuntimeError, match="No valid fitted peak is available for the zoomed export"):
            build(make_selection(**fit_values))._zoom_mask(AXIS)

    def test_a_zoom_with_too_few_points_is_rejected(self, build):
        with pytest.raises(RuntimeError, match="too few data points"):
            build(make_selection(peak_position=5.0, fwhm=0.001))._zoom_mask(AXIS)

    def test_the_peak_label_defaults_without_a_dataset(self, build):
        assert build()._selected_peak_label() == "Selected peak"

    def test_the_peak_label_follows_the_heatmap_selection(self, build, parent_for):
        dataset = make_dataset(peak_labels=["Main", "Side"])

        assert build(dataset=dataset)._selected_peak_label() == "Main"
        assert build(dataset=dataset, parent=parent_for(None, 1))._selected_peak_label() == "Side"
        assert build(dataset=dataset, parent=parent_for(None, 3))._selected_peak_label() == "Peak 4"
