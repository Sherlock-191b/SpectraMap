# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D window, second part: analysis state, history, ROI, baseline, ROI fitting and seed helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.core.constants import DUPLICATE_X_ERROR
from spectramap.core.one_d_data_models import OneDAnalysisState
from spectramap.data.one_d_loader import create_one_d_dataset_from_arrays as real_create
from spectramap.gui import one_d_window as module
from spectramap.gui.one_d_window import OneDWindow

pytestmark = pytest.mark.gui


def make_dataset(n=11, name="demo"):
    x = np.linspace(100.0, 200.0, n)

    return real_create(
        x_values=x, y_values=x * 2.0, dataset_name=name, x_label="Raman shift", y_label="Intensity", source_path="demo.csv",
        metadata={}, duplicate_policy=DUPLICATE_X_ERROR,
    )


def start(window, dataset=None, roi=None):
    dataset = dataset or make_dataset()
    state = OneDAnalysisState(dataset=dataset)

    if roi is not None:
        state.roi.start, state.roi.end = roi
        state.roi.active = True

    window.analysis_state = state
    window.current_dataset = dataset

    return state


@pytest.fixture
def window(qtbot):
    widget = OneDWindow()
    qtbot.addWidget(widget)

    return widget


@pytest.fixture
def flow(window, monkeypatch):
    """Record status messages, error dialogs, history pushes and state applications."""
    record = SimpleNamespace(messages=[], errors=[], pushed=[], applied=[])
    monkeypatch.setattr(window, "set_status_message", record.messages.append)
    monkeypatch.setattr(module, "show_error_dialog", lambda parent, title, message: record.errors.append((title, message)))
    monkeypatch.setattr(window, "push_history_state", record.pushed.append)
    monkeypatch.setattr(window, "apply_analysis_state", lambda state, fit_to_data=False: record.applied.append(state))

    return record


class TestPlotData:
    def test_without_a_dataset_there_is_nothing_to_inspect(self, window):
        assert window._plot_data() is None

    def test_the_current_arrays_are_returned(self, window):
        dataset = make_dataset()
        window.current_dataset = dataset

        x_values, y_values = window._plot_data()

        assert x_values is dataset.x_values and y_values is dataset.y_values


class TestApplyAnalysisState:
    @pytest.fixture
    def linked(self, window, monkeypatch):
        calls = []

        def stub(owner, name):
            monkeypatch.setattr(owner, name, lambda *args, **kwargs: calls.append((name, args, kwargs)))

        for name in ("set_dataset_summary", "set_peak_results", "set_roi_controls", "set_deconvolution_available", "get_plot_settings"):
            stub(window.controls, name)

        for name in ("set_analysis_state", "set_plot_settings", "fit_to_data"):
            stub(window.canvas, name)

        stub(window, "refresh_history_panel")

        return SimpleNamespace(window=window, calls=calls, names=lambda: [call[0] for call in calls])

    def entries(self, linked, name):
        return [call for call in linked.calls if call[0] == name]

    def test_every_linked_widget_is_refreshed(self, linked):
        dataset = make_dataset()
        state = OneDAnalysisState(dataset=dataset)

        linked.window.apply_analysis_state(state)

        assert linked.window.analysis_state is state and linked.window.current_dataset is dataset
        assert self.entries(linked, "set_dataset_summary")[0][1] == (dataset,)
        assert self.entries(linked, "set_analysis_state")[0][1:] == ((state,), {"redraw": False})
        assert self.entries(linked, "set_plot_settings")[0][2] == {"redraw": True}
        assert self.entries(linked, "set_peak_results")[0][1] == (state.detected_peaks,)
        assert "refresh_history_panel" in linked.names()

    def test_fitting_the_view_is_optional(self, linked):
        state = OneDAnalysisState(dataset=make_dataset())

        linked.window.apply_analysis_state(state)

        assert self.entries(linked, "fit_to_data") == []

        linked.window.apply_analysis_state(state, fit_to_data=True)

        assert len(self.entries(linked, "fit_to_data")) == 1

    def test_without_an_roi_deconvolution_is_unavailable(self, linked):
        state = OneDAnalysisState(dataset=make_dataset())

        linked.window.apply_analysis_state(state)

        assert self.entries(linked, "set_roi_controls")[0][1] == (state.dataset, None, None)
        assert self.entries(linked, "set_deconvolution_available")[0][1] == (False, "Drag ROI boundaries on the plot first.")

    def test_a_large_enough_roi_enables_deconvolution(self, linked):
        dataset = make_dataset()
        state = start(linked.window, dataset, (110.0, 190.0))

        linked.window.apply_analysis_state(state)

        assert self.entries(linked, "set_roi_controls")[0][1] == (dataset, 110.0, 190.0)
        assert self.entries(linked, "set_deconvolution_available")[0][1] == (True, "ROI contains 9 points.")

    def test_a_small_roi_disables_deconvolution(self, linked):
        state = start(linked.window, make_dataset(), (100.0, 130.0))

        linked.window.apply_analysis_state(state)

        assert self.entries(linked, "set_deconvolution_available")[0][1] == (False, "ROI needs at least 8 points for deconvolution.")

    @pytest.mark.parametrize("has_fit", [True, False])
    def test_clear_fit_follows_the_stored_fit(self, linked, has_fit):
        state = OneDAnalysisState(dataset=make_dataset())
        state.fit_result = object() if has_fit else None

        linked.window.apply_analysis_state(state)

        assert linked.window.controls.clear_fit_button.isEnabled() is has_fit


class TestHistory:
    def test_pushing_without_a_session_does_nothing(self, window, monkeypatch):
        pushed = []
        monkeypatch.setattr(window, "history_manager", SimpleNamespace(push_state=lambda *args: pushed.append(args)))

        window.push_history_state("Anything")

        assert pushed == []

    def test_a_pushed_state_refreshes_the_panel(self, window, monkeypatch):
        pushed, refreshed = [], []
        monkeypatch.setattr(window, "history_manager", SimpleNamespace(push_state=lambda *args: pushed.append(args)))
        monkeypatch.setattr(window, "refresh_history_panel", lambda: refreshed.append(True))
        state = start(window)

        window.push_history_state("Selected ROI")

        assert pushed == [(state, "Selected ROI")] and refreshed == [True]

    def test_the_panel_shows_the_entries_and_undo_redo_state(self, window, monkeypatch):
        shown, states = [], []
        monkeypatch.setattr(window, "history_manager", SimpleNamespace(history_entries=lambda: ["a", "b"], can_undo=lambda: True, can_redo=lambda: False))
        monkeypatch.setattr(window.history_panel, "set_history_entries", shown.append)
        monkeypatch.setattr(window.history_panel, "set_undo_redo_state", lambda undo, redo: states.append((undo, redo)))

        window.refresh_history_panel()

        assert shown == [["a", "b"]] and states == [(True, False)]

    def test_expanding_the_history_shows_the_panel(self, window):
        window.toggle_history_panel(True)

        assert not window.history_panel.isHidden() and "\u25bc" in window.history_toggle_button.text()
        assert (window.history_container.minimumHeight(), window.history_container.maximumHeight()) == (160, 220)

    def test_collapsing_the_history_hides_it_again(self, window):
        window.toggle_history_panel(True)

        window.toggle_history_panel(False)

        assert window.history_panel.isHidden() and "\u25b6" in window.history_toggle_button.text()
        assert (window.history_container.minimumHeight(), window.history_container.maximumHeight()) == (36, 36)

    def test_the_toggle_button_drives_the_panel(self, window):
        window.history_toggle_button.click()

        assert not window.history_panel.isHidden()


class TestRoi:
    def test_without_a_session_nothing_happens(self, window, flow):
        window.set_roi(1.0, 2.0)
        window.clear_roi()

        assert flow.applied == [] and flow.messages == []

    def test_an_roi_is_stored_in_a_copy_of_the_state(self, window, flow):
        original = start(window)

        window.set_roi(150.0, 120.0)

        updated = window.analysis_state
        assert updated is not original and (updated.roi.start, updated.roi.end, updated.roi.active) == (120.0, 150.0, True)
        assert original.roi.active is False
        assert flow.pushed == ["Selected ROI: 120 to 150"] and flow.applied == [updated] and flow.messages == ["ROI selected: 120 to 150"]

    def test_the_roi_is_clamped_to_the_data_range(self, window, flow):
        start(window)

        window.set_roi(50.0, 500.0)

        assert (window.analysis_state.roi.start, window.analysis_state.roi.end) == (100.0, 200.0)
        assert flow.pushed == ["Selected ROI: 100 to 200"]

    def test_clearing_without_an_active_roi_only_says_so(self, window, flow):
        start(window)

        window.clear_roi()

        assert flow.messages == ["Full dataset is already active."] and flow.applied == [] and flow.pushed == []

    def test_clearing_an_active_roi_returns_to_the_full_dataset(self, window, flow):
        original = start(window, roi=(110.0, 190.0))

        window.clear_roi()

        updated = window.analysis_state
        assert updated is not original and updated.roi.normalized_bounds() is None and original.roi.normalized_bounds() == (110.0, 190.0)
        assert flow.pushed == ["Cleared ROI"] and flow.applied == [updated] and flow.messages == ["ROI cleared; full dataset is active."]

    def test_using_the_full_dataset_clears_the_roi(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "clear_roi", lambda: calls.append(True))

        window.use_full_dataset()

        assert calls == [True]


class TestBaselineInput:
    def test_a_dataset_is_required(self, window):
        with pytest.raises(ValueError, match="Import a dataset before baseline correction"):
            window._baseline_input_data("Full Dataset")

    def test_the_full_dataset_uses_every_point(self, window):
        start(window)

        x_values, y_values, mask = window._baseline_input_data("Full Dataset")

        assert x_values is window.current_dataset.x_values and mask.all() and mask.size == x_values.size

    def test_the_roi_scope_needs_an_roi(self, window):
        start(window)

        with pytest.raises(ValueError, match="Select an ROI before choosing 'Selected ROI'"):
            window._baseline_input_data("Selected ROI")

    def test_the_roi_scope_selects_its_points(self, window):
        start(window, roi=(110.0, 150.0))

        x_values, y_values, mask = window._baseline_input_data("  Selected ROI ")

        assert x_values.tolist() == [110.0, 120.0, 130.0, 140.0, 150.0] and mask.sum() == 5 and y_values.tolist() == [220.0, 240.0, 260.0, 280.0, 300.0]

    def test_a_tiny_roi_is_rejected(self, window):
        start(window, roi=(110.0, 120.0))

        with pytest.raises(ValueError, match="at least three data points"):
            window._baseline_input_data("Selected ROI")


class TestFullBaselineResult:
    @pytest.fixture
    def calculated(self, window, monkeypatch):
        calls = []

        def fake(x_values, y_values, method, options):
            calls.append((x_values.copy(), y_values.copy(), method, options))

            return SimpleNamespace(
                method=method, baseline_values=np.full(x_values.size, 5.0), corrected_values=y_values - 5.0, parameters={"lambda": 1e6},
            )

        monkeypatch.setattr(module, "calculate_baseline", fake)

        return calls

    def test_a_dataset_is_required(self, window):
        with pytest.raises(ValueError, match="Import a dataset before baseline correction"):
            window._calculate_full_baseline_result({})

    def test_the_full_dataset_result_covers_every_point(self, window, calculated):
        start(window)
        options = {"method": "ALS", "scope": "Full Dataset"}

        result = window._calculate_full_baseline_result(options)

        assert calculated[0][2] == "ALS" and calculated[0][3] is options
        assert result.baseline_values.tolist() == [5.0] * 11 and result.parameters == {"lambda": 1e6, "scope": "Full Dataset"}

    def test_missing_options_mean_no_method_on_the_full_dataset(self, window, calculated):
        start(window)

        result = window._calculate_full_baseline_result({})

        assert calculated[0][2] == "None" and result.parameters["scope"] == "Full Dataset"

    def test_an_roi_result_is_placed_back_into_the_full_length_arrays(self, window, calculated):
        dataset = start(window, roi=(110.0, 150.0)).dataset
        original_y = dataset.y_values.copy()

        result = window._calculate_full_baseline_result({"method": "Linear", "scope": "Selected ROI"})

        assert result.baseline_values.tolist() == [0.0] + [5.0] * 5 + [0.0] * 5
        assert result.corrected_values[1:6].tolist() == (original_y[1:6] - 5.0).tolist()
        assert np.array_equal(result.corrected_values[[0, 6, 7, 8, 9, 10]], original_y[[0, 6, 7, 8, 9, 10]])
        assert result.parameters["scope"] == "Selected ROI"
        assert np.array_equal(dataset.y_values, original_y)


class TestBaselineActions:
    @pytest.fixture
    def result(self, window, monkeypatch):
        fake = SimpleNamespace(method="ALS", parameters={"lambda": 1e6, "scope": "Full Dataset"})
        monkeypatch.setattr(window, "_calculate_full_baseline_result", lambda options: fake)

        return fake

    def test_previewing_without_a_session_does_nothing(self, window, flow, result):
        window.preview_baseline({})

        assert flow.messages == []

    def test_a_preview_is_shown_without_changing_the_session(self, window, flow, result, monkeypatch):
        shown = []
        monkeypatch.setattr(window.canvas, "set_analysis_state", lambda state, **kwargs: shown.append(state))
        monkeypatch.setattr(window.canvas, "set_plot_settings", lambda settings, **kwargs: None)
        original = start(window)

        window.preview_baseline({"method": "ALS"})

        assert shown[0] is not original and shown[0].baseline_result is result and original.baseline_result is None
        assert window.analysis_state is original and flow.pushed == []
        assert flow.messages == ["Baseline preview shown. Click Apply Baseline to save it."]

    def test_a_failed_preview_is_reported(self, window, flow, monkeypatch):
        def fail(options):
            raise ValueError("no ROI")

        monkeypatch.setattr(window, "_calculate_full_baseline_result", fail)
        start(window)

        window.preview_baseline({})

        assert flow.errors == [("Baseline Preview Failed", "no ROI")] and flow.messages == ["Baseline preview failed."]

    def test_applying_without_a_session_does_nothing(self, window, flow, result):
        window.apply_baseline({})

        assert flow.applied == []

    def test_an_applied_baseline_becomes_part_of_the_state(self, window, flow, result):
        original = start(window)

        window.apply_baseline({"method": "ALS"})

        updated = window.analysis_state
        assert updated is not original and updated.baseline_result is result and original.baseline_result is None
        assert flow.pushed == ["Applied ALS baseline"] and flow.applied == [updated] and flow.messages == ["ALS baseline applied."]

    def test_a_failed_application_is_reported(self, window, flow, monkeypatch):
        def fail(options):
            raise ValueError("bad options")

        monkeypatch.setattr(window, "_calculate_full_baseline_result", fail)
        original = start(window)

        window.apply_baseline({})

        assert flow.errors == [("Baseline Correction Failed", "bad options")] and flow.messages == ["Baseline correction failed."]
        assert window.analysis_state is original

    def test_resetting_without_a_session_does_nothing(self, window, flow):
        window.reset_baseline()

        assert flow.messages == []

    def test_resetting_without_a_baseline_only_says_so(self, window, flow):
        start(window)

        window.reset_baseline()

        assert flow.messages == ["No applied baseline is available to reset."] and flow.applied == []

    def test_resetting_removes_the_applied_baseline(self, window, flow, result):
        original = start(window)
        original.baseline_result = result

        window.reset_baseline()

        updated = window.analysis_state
        assert updated is not original and updated.baseline_result is None and original.baseline_result is result
        assert flow.pushed == ["Reset baseline correction"] and flow.applied == [updated] and flow.messages == ["Baseline correction reset."]


class TestFitData:
    def test_the_full_dataset_is_used_without_an_roi(self, window):
        start(window)

        data = window._roi_fit_data({})

        assert data["fit_scope"] == "Full Dataset" and data["bounds"] is None and data["mask"].all()
        assert data["fit_data_source"] == "Raw ROI data" and data["x_fit"].size == 11 and data["y_values"] is window.current_dataset.y_values

    def test_an_roi_limits_the_fit_range(self, window):
        start(window, roi=(110.0, 190.0))

        data = window._roi_fit_data({"fit_data_source": "Raw ROI data"})

        assert data["fit_scope"] == "ROI: 110 to 190" and data["bounds"] == (110.0, 190.0) and data["mask"].sum() == 9
        assert data["x_fit"].tolist() == data["x_values"][1:10].tolist()

    def test_too_few_points_are_rejected(self, window):
        start(window, roi=(110.0, 150.0))

        with pytest.raises(ValueError, match="at least eight data points"):
            window._roi_fit_data({})

    def test_baseline_corrected_data_needs_an_applied_baseline(self, window):
        start(window)

        with pytest.raises(ValueError, match="No applied baseline correction is available"):
            window._roi_fit_data({"fit_data_source": "Baseline-corrected ROI data"})

    def test_a_baseline_without_corrected_values_is_rejected_too(self, window):
        state = start(window)
        state.baseline_result = SimpleNamespace(corrected_values=None)

        with pytest.raises(ValueError, match="No applied baseline correction is available"):
            window._roi_fit_data({"fit_data_source": "Baseline-corrected ROI data"})

    def test_corrected_data_of_the_wrong_length_is_rejected(self, window):
        state = start(window)
        state.baseline_result = SimpleNamespace(corrected_values=np.zeros(5))

        with pytest.raises(ValueError, match="does not match the current dataset length"):
            window._roi_fit_data({"fit_data_source": "Baseline-corrected ROI data"})

    def test_corrected_data_replaces_the_raw_values(self, window):
        state = start(window)
        corrected = np.arange(11, dtype=float)
        state.baseline_result = SimpleNamespace(corrected_values=corrected)

        data = window._roi_fit_data({"fit_data_source": "Baseline-corrected ROI data"})

        assert data["y_values"] is corrected and data["y_fit"].tolist() == corrected.tolist()


class TestSeedsAndPicking:
    def test_without_a_session_no_seeds_are_filled(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window.controls, "set_fit_seed_rows", calls.append)

        window.fill_roi_fit_seeds({})

        assert calls == []

    def test_automatic_seeds_are_shown_in_the_table(self, window, monkeypatch):
        calls, rows = [], []
        monkeypatch.setattr(module, "automatic_seed_parameters", lambda x, y, count: calls.append((x.size, y.size, count)) or [{"center": 150.0}])
        monkeypatch.setattr(window.controls, "set_fit_seed_rows", rows.append)
        start(window)

        window.fill_roi_fit_seeds({"peak_count": 2})

        assert calls == [(11, 11, 2)] and rows == [[{"center": 150.0}]]

    def test_unusable_data_is_reported(self, window, flow, monkeypatch):
        start(window, roi=(110.0, 150.0))

        window.fill_roi_fit_seeds({})

        assert flow.errors[0][0] == "Seed Values Unavailable" and "at least eight data points" in flow.errors[0][1]

    @pytest.mark.parametrize("checked, mode", [(True, "pick"), (False, "normal")])
    def test_the_pick_button_sets_the_toolbar_mode(self, window, monkeypatch, checked, mode):
        modes = []
        monkeypatch.setattr(window.plot_toolbar, "set_mode", modes.append)

        window._on_fit_pick_toggled(checked)

        assert modes == [mode]

    @pytest.mark.parametrize("text, available", [("Manual", True), ("Auto", False)])
    def test_picking_is_only_available_for_manual_seeding(self, window, monkeypatch, text, available):
        calls = []
        monkeypatch.setattr(window.plot_toolbar, "set_pick_available", calls.append)

        window._update_fit_pick_availability(text)

        assert calls == [available]


class FakeFitWindow:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.events = []
        FakeFitWindow.instances.append(self)

    def show(self):
        self.events.append("show")

    def raise_(self):
        self.events.append("raise")

    def activateWindow(self):
        self.events.append("activate")

    def close(self):
        self.events.append("close")


def roi_result(n, status="success", residual=True, baseline=True, components=2, message=""):
    return SimpleNamespace(
        fit_status=status, error_message=message, total_fitted_curve=np.full(n, 1.0), residual=np.full(n, 0.1) if residual else None,
        component_curves=[np.full(n, 0.5 + i) for i in range(components)], baseline_curve=np.full(n, 0.2) if baseline else None,
        r_squared=0.99, aic=1.0, bic=2.0,
    )


class TestRoiFit:
    @pytest.fixture
    def fitting(self, window, flow, monkeypatch):
        FakeFitWindow.instances = []
        calls = []
        state = SimpleNamespace(result=None)

        def fake(x_values, y_values, **kwargs):
            calls.append((x_values.copy(), y_values.copy(), kwargs))

            return state.result or roi_result(x_values.size)

        monkeypatch.setattr(module, "fit_multiple_peaks", fake)
        monkeypatch.setattr(module, "OneDFitWindow", FakeFitWindow)

        return SimpleNamespace(window=window, flow=flow, calls=calls, state=state)

    def test_without_a_session_nothing_happens(self, fitting):
        fitting.window.run_roi_fit({})

        assert fitting.calls == [] and fitting.flow.messages == []

    def test_a_seed_error_from_the_panel_is_reported(self, fitting):
        start(fitting.window)

        fitting.window.run_roi_fit({"seed_error": "Peak 1 needs a height"})

        assert fitting.flow.errors == [("ROI Peak Fitting Failed", "Peak 1 needs a height")] and fitting.flow.messages == ["ROI peak fitting failed."]
        assert fitting.calls == []

    def test_seeds_outside_the_fit_range_are_rejected(self, fitting):
        start(fitting.window)

        fitting.window.run_roi_fit({"seed_parameters": [{"center": 150.0}, {"center": 5000.0}]})

        assert fitting.flow.errors[0][1] == "Peak 2: the center 5000 is outside the fitting range (100 to 200)." and fitting.calls == []

    def test_too_small_a_range_is_reported(self, fitting):
        start(fitting.window, roi=(110.0, 150.0))

        fitting.window.run_roi_fit({})

        assert "at least eight data points" in fitting.flow.errors[0][1]

    @pytest.mark.parametrize("message, shown", [("did not converge badly", "did not converge badly"), ("", "Fit did not converge.")])
    def test_a_failed_fit_is_reported(self, fitting, message, shown):
        start(fitting.window)
        fitting.state.result = roi_result(11, status="failed", message=message)

        fitting.window.run_roi_fit({})

        assert fitting.flow.errors == [("ROI Peak Fitting Failed", shown)] and fitting.flow.applied == []

    def test_the_fit_gets_the_chosen_options(self, fitting):
        start(fitting.window)
        seeds = [{"center": 150.0}]

        fitting.window.run_roi_fit({"model_name": "Lorentzian", "baseline_mode": "Linear", "peak_count": 3, "seed_parameters": seeds})

        _, _, kwargs = fitting.calls[0]
        assert kwargs == {"model_name": "Lorentzian", "baseline_mode": "Linear", "peak_count": 3, "seed_parameters": seeds}

    def test_missing_options_use_the_defaults(self, fitting):
        start(fitting.window)

        fitting.window.run_roi_fit({})

        assert fitting.calls[0][2] == {"model_name": "Gaussian", "baseline_mode": "None", "peak_count": 1, "seed_parameters": None}

    def test_roi_results_are_expanded_to_full_length_curves(self, fitting):
        start(fitting.window, roi=(110.0, 190.0))

        fitting.window.run_roi_fit({"peak_count": 2})

        result = fitting.window.analysis_state.fit_result
        assert result.total_fitted_curve.shape == (11,) and np.isnan(result.total_fitted_curve[0]) and result.total_fitted_curve[1] == 1.0
        assert np.isnan(result.residual[10]) and result.residual[5] == pytest.approx(0.1)
        assert len(result.component_curves) == 2 and all(np.isnan(c[0]) and np.isfinite(c[5]) for c in result.component_curves)
        assert np.isnan(result.baseline_curve[0]) and result.baseline_curve[5] == pytest.approx(0.2)

    def test_missing_residual_and_baseline_stay_empty(self, fitting):
        start(fitting.window)
        fitting.state.result = roi_result(11, residual=False, baseline=False)

        fitting.window.run_roi_fit({})

        result = fitting.window.analysis_state.fit_result
        assert np.all(np.isnan(result.residual)) and result.baseline_curve is None

    def test_a_successful_fit_is_recorded_and_announced(self, fitting):
        original = start(fitting.window)

        fitting.window.run_roi_fit({"peak_count": 2, "model_name": "Pseudo-Voigt", "fit_data_source": "Raw ROI data"})

        window = fitting.window
        assert window.analysis_state is not original and original.fit_result is None
        assert fitting.flow.pushed == ["Completed 2-peak Pseudo-Voigt fit using raw roi data."]
        assert fitting.flow.applied == [window.analysis_state] and window.controls.clear_fit_button.isEnabled()
        assert fitting.flow.messages == ["Completed 2-peak Pseudo-Voigt fit."]

    def test_the_fit_window_shows_the_roi_data_and_result(self, fitting):
        dataset = start(fitting.window, roi=(110.0, 190.0)).dataset

        fitting.window.run_roi_fit({"model_name": "Gaussian", "baseline_mode": "Linear"})

        shown = FakeFitWindow.instances[0]
        kwargs = shown.kwargs
        assert fitting.window.fit_results_window is shown and shown.events == ["show", "raise", "activate"]
        assert kwargs["title"] == "Gaussian Fit \u2014 ROI: 110 to 190" and kwargs["roi_bounds"] == (110.0, 190.0)
        assert kwargs["x_values"].tolist() == dataset.x_values[1:10].tolist() and kwargs["fit_result"].total_fitted_curve.shape == (9,)
        assert (kwargs["x_label"], kwargs["y_label"], kwargs["baseline_mode"], kwargs["parent"]) == ("Raman shift", "Intensity", "Linear", fitting.window)
        assert kwargs["x_unit"] == dataset.x_unit and kwargs["y_unit"] == dataset.y_unit

    def test_an_earlier_fit_window_is_closed(self, fitting):
        start(fitting.window)
        fitting.window.run_roi_fit({})
        first = fitting.window.fit_results_window

        fitting.window.run_roi_fit({})

        assert first.events[-1] == "close" and fitting.window.fit_results_window is not first and len(FakeFitWindow.instances) == 2


class TestDeconvolutionGuards:
    def test_without_a_session_nothing_happens(self, window, flow):
        window.open_deconvolution_workbench()

        assert flow.errors == []

    def test_an_roi_is_required(self, window, flow):
        start(window)

        window.open_deconvolution_workbench()

        assert flow.errors[0][0] == "ROI Required" and "Drag the ROI boundaries" in flow.errors[0][1] and window.deconvolution_window is None

    def test_a_tiny_roi_is_rejected(self, window, flow):
        start(window, roi=(100.0, 130.0))

        window.open_deconvolution_workbench()

        assert flow.errors[0][0] == "ROI Too Small" and "at least eight data points" in flow.errors[0][1] and window.deconvolution_window is None
