"""The 1D deconvolution window, fourth part: fit completion, seed sets, automatic selection, colours and appearance."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMessageBox

from spectramap.gui import one_d_deconvolution_window as module
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"


def build(qtbot):
    window = OneDDeconvolutionWindow(np.linspace(100.0, 200.0, 11), np.linspace(0.0, 10.0, 11), X_LABEL, Y_LABEL, "ROI: 100 to 200")
    qtbot.addWidget(window)

    return window


@pytest.fixture
def window(qtbot):
    return build(qtbot)


def spy(monkeypatch, target, name):
    calls = []
    monkeypatch.setattr(target, name, lambda *a, **k: calls.append((a, k)))

    return calls


class FakeProgress(QObject):
    canceled = Signal()
    instances = []

    def __init__(self, text, cancel_text, minimum, maximum, parent):
        super().__init__()
        self.events, self.range, self.value = [], None, None
        FakeProgress.instances.append(self)

    def setWindowTitle(self, value):
        pass

    def setWindowModality(self, value):
        pass

    def setMinimumDuration(self, value):
        pass

    def setAutoClose(self, value):
        pass

    def setAutoReset(self, value):
        pass

    def setLabelText(self, text):
        pass

    def setRange(self, low, high):
        self.range = (low, high)

    def setValue(self, value):
        self.value = value

    def show(self):
        self.events.append("show")

    def close(self):
        self.events.append("close")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeThread(QObject):
    started = Signal()
    finished = Signal()
    instances = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events = []
        FakeThread.instances.append(self)

    def start(self):
        self.events.append("start")

    def quit(self):
        self.events.append("quit")

    def wait(self):
        self.events.append("wait")

    def deleteLater(self):
        self.events.append("deleteLater")


class FakeWorker(QObject):
    status_changed = Signal(str)
    progress_changed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    instances = []

    def __init__(self, job):
        super().__init__()
        self.job, self.events = job, []
        FakeWorker.instances.append(self)

    def moveToThread(self, thread):
        pass

    def run(self):
        self.events.append("run")

    def request_cancel(self):
        self.events.append("cancel")

    def deleteLater(self):
        self.events.append("deleteLater")


@pytest.fixture
def boxes(monkeypatch):
    shown = []

    class FakeBox:
        StandardButton = QMessageBox.StandardButton

        @staticmethod
        def critical(*args):
            shown.append(("critical", args))

        @staticmethod
        def warning(*args):
            shown.append(("warning", args))

        @staticmethod
        def information(*args):
            shown.append(("information", args))

    monkeypatch.setattr(module, "QMessageBox", FakeBox)

    return shown


@pytest.fixture
def running(window, monkeypatch):
    for fake in (FakeProgress, FakeThread, FakeWorker):
        fake.instances = []

    monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(module, "QThread", FakeThread)
    monkeypatch.setattr(module, "CallableWorker", FakeWorker)
    window.run_deconvolution()

    return window


class TestRunTail:
    def test_the_progress_dialog_is_shown_and_the_thread_started(self, running):
        assert FakeProgress.instances[0].events == ["show"] and FakeThread.instances[0].events == ["start"]

    def test_progress_is_forwarded_to_the_dialog(self, running):
        running._on_fit_progress(3, 5.0)

        progress = FakeProgress.instances[0]
        assert progress.range == (0, 5) and progress.value == 3

    def test_progress_without_a_dialog_is_ignored(self, window):
        window._on_fit_progress(3, 5)

        assert not hasattr(window, "_fit_progress")

    def test_a_cancel_request_is_reported(self, window):
        window._on_cancel_requested()

        assert window.status_label.text() == "Cancelling after the current fit finishes..."

    def test_finishing_the_job_cleans_everything_up(self, running):
        progress, thread, worker = FakeProgress.instances[0], FakeThread.instances[0], FakeWorker.instances[0]

        running._finish_fit_job()

        assert progress.events == ["show", "close", "deleteLater"] and thread.events == ["start", "quit", "wait", "deleteLater"] and worker.events == ["deleteLater"]
        assert running._fit_progress is None and running._fit_thread is None and running._fit_worker is None and running.run_button.isEnabled()

    def test_finishing_without_a_job_only_restores_the_run_button(self, window):
        window.run_button.setEnabled(False)

        window._finish_fit_job()

        assert window.run_button.isEnabled() and window._fit_thread is None

    def test_a_new_run_can_start_after_finishing(self, running):
        running._finish_fit_job()

        running.run_deconvolution()

        assert len(FakeWorker.instances) == 2


def outcome(**changes):
    values = {"result": "fit result", "selection_note": "note", "auto_results": {2: "two"}, "auto_decisions": {2: "decision"}, "recommended_peak_count": 2}
    values.update(changes)

    return values


class TestFitOutcome:
    def test_the_outcome_is_stored(self, window):
        window._pending_fit_settings = {"mode": "Manual Peak Count"}

        window._apply_fit_outcome(outcome())

        assert window.current_fit_result == "fit result" and window.selection_note == "note" and window.auto_results == {2: "two"}
        assert window.auto_decisions == {2: "decision"} and window.recommended_peak_count == 2 and window.fit_settings_used == {"mode": "Manual Peak Count"}

    def test_the_settings_used_are_a_copy(self, window):
        window._pending_fit_settings = {"mode": "Manual Peak Count"}

        window._apply_fit_outcome(outcome())
        window._pending_fit_settings["mode"] = "changed"

        assert window.fit_settings_used == {"mode": "Manual Peak Count"}

    def test_without_pending_settings_they_are_empty(self, window):
        window._apply_fit_outcome(outcome())

        assert window.fit_settings_used == {}

    @pytest.fixture
    def completing(self, window, monkeypatch):
        window.finished = spy(monkeypatch, window, "_finish_fit_job")
        window.panels = spy(monkeypatch, window, "_update_result_panels")
        window.draws = spy(monkeypatch, window, "_draw_plot")

        return window

    def test_a_completed_fit_enables_accepting_and_clearing(self, completing):
        completing.appearance_group.setEnabled(False)

        completing._on_fit_completed(outcome())

        assert len(completing.finished) == 1 and len(completing.panels) == 1 and len(completing.draws) == 1
        assert completing.accept_button.isEnabled() and completing.clear_button.isEnabled() and completing.appearance_group.isEnabled()
        assert completing.current_fit_result == "fit result" and completing.status_label.text() == "Deconvolution completed successfully."

    def test_a_broken_outcome_is_reported_as_a_failure(self, completing, monkeypatch):
        failures = spy(monkeypatch, completing, "_on_fit_failed")

        completing._on_fit_completed({"result": "partial"})

        assert len(failures) == 1 and "selection_note" in failures[0][0][0]

    def test_a_failure_resets_the_result_and_reports_it(self, window, boxes, monkeypatch):
        finished = spy(monkeypatch, window, "_finish_fit_job")
        window.current_fit_result = "old"
        window.accept_button.setEnabled(True)
        window.clear_button.setEnabled(True)

        window._on_fit_failed("did not converge")

        assert len(finished) == 1 and window.current_fit_result is None and not window.accept_button.isEnabled() and not window.clear_button.isEnabled()
        assert not window.appearance_group.isEnabled() and window.status_label.text() == "Deconvolution failed: did not converge"
        assert boxes == [("critical", (window, "Deconvolution Failed", "did not converge"))]

    def test_a_cancelled_fit_keeps_the_previous_result(self, window, monkeypatch):
        finished = spy(monkeypatch, window, "_finish_fit_job")
        window.current_fit_result = "old"

        window._on_fit_cancelled()

        assert len(finished) == 1 and window.current_fit_result == "old" and window.status_label.text() == "Deconvolution cancelled. The previous result was kept."

    def test_closing_during_a_fit_cancels_it(self, window, monkeypatch):
        cancelled = []
        finished = spy(monkeypatch, window, "_finish_fit_job")
        window._fit_worker = SimpleNamespace(request_cancel=lambda: cancelled.append(True))

        window.close()
        window._fit_worker = None

        assert cancelled == [True] and len(finished) == 1

    def test_closing_without_a_fit_does_nothing_special(self, window, monkeypatch):
        finished = spy(monkeypatch, window, "_finish_fit_job")

        window.close()

        assert finished == []


class TestSeedSetLimits:
    @pytest.mark.parametrize("sets", [None, []])
    def test_no_sets_give_none(self, window, sets):
        assert window._limit_seed_center_sets(sets) is None

    def test_near_duplicate_sets_are_dropped(self, window):
        sets = [[130.0, 170.0], [131.0, 171.0], [90.0, 200.0]]

        assert window._limit_seed_center_sets(sets) == [[130.0, 170.0], [90.0, 200.0]]

    def test_each_set_is_sorted(self, window):
        assert window._limit_seed_center_sets([[170.0, 130.0]]) == [[130.0, 170.0]]

    def test_non_finite_sets_are_skipped(self, window):
        assert window._limit_seed_center_sets([[float("nan"), 130.0], [float("inf"), 130.0], [120.0, 150.0]]) == [[120.0, 150.0]]

    def test_at_most_six_sets_are_kept_by_default(self, window):
        sets = [[100.0 + 100.0 * index, 120.0 + 100.0 * index] for index in range(10)]

        assert len(window._limit_seed_center_sets(sets)) == 6

    def test_the_limit_can_be_changed(self, window):
        sets = [[100.0 + 100.0 * index] for index in range(5)]

        assert window._limit_seed_center_sets(sets, maximum_sets=2) == [[100.0], [200.0]]

    def test_sets_with_one_center_are_compared_too(self, window):
        assert window._limit_seed_center_sets([[130.0], [140.0], [400.0]]) == [[130.0], [400.0]]

    def test_identical_x_values_use_an_exact_tolerance(self, window):
        window.x_values = np.full(5, 100.0)

        limited = window._limit_seed_center_sets([[130.0], [130.0 + 1e-6], [130.0]])

        assert len(limited) == 2 and limited[0] == [130.0] and limited[1][0] == pytest.approx(130.000001)


class TestBicImprovement:
    def result(self, bic):
        return SimpleNamespace(bic=bic)

    def test_the_improvement_is_the_bic_drop(self, window):
        current = self.result(80.0)

        window._annotate_auto_candidate(current, self.result(100.0))

        assert current.bic_improvement == 20.0

    def test_a_worse_candidate_has_a_negative_improvement(self, window):
        current = self.result(120.0)

        window._annotate_auto_candidate(current, self.result(100.0))

        assert current.bic_improvement == -20.0

    @pytest.mark.parametrize("previous, current", [(None, 80.0), (SimpleNamespace(bic=None), 80.0), (SimpleNamespace(bic=100.0), None), (SimpleNamespace(bic=float("nan")), 80.0),
                                                   (SimpleNamespace(bic=100.0), float("inf"))])
    def test_a_missing_or_non_finite_bic_gives_no_improvement(self, window, previous, current):
        result = self.result(current)

        window._annotate_auto_candidate(result, previous)

        assert result.bic_improvement is None


def make_result(bic=100.0, status="success", residual=True, centers=(140.0,), selection="valid"):
    return SimpleNamespace(
        fit_status=status, bic=bic, residual=np.zeros(11) if residual else None, peak_results=[SimpleNamespace(center=c) for c in centers],
        selection_status=selection, error_message=None,
    )


class TestAutomaticSelection:
    @pytest.fixture
    def auto(self, window, monkeypatch):
        window.fit_results = {count: make_result(bic=100.0 - 10.0 * count) for count in range(1, 6)}
        window.fit_calls, window.residual_calls, window.derivative_calls, window.split_calls, window.select_calls = [], [], [], [], []
        window.residual_candidates, window.derivative_candidates, window.split_sets = [], [], None
        window.decisions = [
            SimpleNamespace(peak_count=2, accepted=True, reason=""), SimpleNamespace(peak_count=3, accepted=True, reason=""),
            SimpleNamespace(peak_count=4, accepted=False, reason="BIC did not improve"),
        ]
        window.selection = (3, window.decisions, 0.5)

        def fit(x_values, y_values, **kwargs):
            window.fit_calls.append(kwargs)

            return window.fit_results[kwargs["peak_count"]]

        monkeypatch.setattr(module, "fit_multiple_peaks", fit)
        monkeypatch.setattr(module, "residual_seed_centers", lambda *a, **k: (window.residual_calls.append((a, k)), list(window.residual_candidates))[1])
        monkeypatch.setattr(module, "derivative_seed_centers", lambda *a, **k: (window.derivative_calls.append((a, k)), list(window.derivative_candidates))[1])
        monkeypatch.setattr(module, "split_peak_center_sets", lambda *a: (window.split_calls.append(a), window.split_sets)[1])
        monkeypatch.setattr(module, "select_peak_count", lambda *a: (window.select_calls.append(a), window.selection)[1])

        return window

    def test_cancelling_at_the_start_fits_nothing(self, auto):
        assert auto._run_auto_selection("Gaussian", "Constant", "Positive only", None, lambda: True) is None and auto.fit_calls == []

    def test_one_through_five_peaks_are_fitted_and_the_best_recommended(self, auto):
        reports = []

        outcome = auto._run_auto_selection("Gaussian", "Linear", "Positive only", lambda *args: reports.append(args), lambda: False)

        assert [call["peak_count"] for call in auto.fit_calls] == [1, 2, 3, 4, 5]
        assert all(call["model_name"] == "Gaussian" and call["baseline_mode"] == "Linear" and call["peak_direction"] == "Positive only" for call in auto.fit_calls)
        assert outcome["result"] is auto.fit_results[3] and outcome["recommended_peak_count"] == 3 and outcome["auto_results"] == auto.fit_results
        assert list(outcome["auto_decisions"]) == [2, 3, 4] and outcome["auto_decisions"][4] is auto.decisions[2]
        assert reports == [(0, 5, "Fitting 1 peak(s)..."), (1, 5, "Fitting 2 peak(s)..."), (2, 5, "Fitting 3 peak(s)..."), (3, 5, "Fitting 4 peak(s)..."),
                           (4, 5, "Fitting 5 peak(s)..."), (5, 5, "Selecting the best model...")]
        assert list(auto.select_calls[0][2]) == [1, 2, 3, 4, 5]

    def test_the_first_fit_has_no_seeds(self, auto):
        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_calls[0]["seed_centers"] is None and auto.fit_calls[0]["seed_center_sets"] is None

    def test_each_candidate_is_compared_with_the_previous_one(self, auto):
        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_results[1].bic_improvement is None and auto.fit_results[2].bic_improvement == 10.0

    def test_the_note_explains_where_selection_stopped(self, auto):
        outcome = auto._run_auto_selection("Gaussian", "Constant")

        assert outcome["selection_note"] == "Selection stopped before 4 peaks: BIC did not improve. Estimated noise level: 0.5 (data units)."

    def test_the_note_reports_that_every_count_passed(self, auto):
        auto.decisions[2].accepted = True

        outcome = auto._run_auto_selection("Gaussian", "Constant")

        assert outcome["selection_note"] == "All tested peak counts passed the sequential tests. Estimated noise level: 0.5 (data units)."

    def test_the_note_warns_about_a_provisional_result(self, auto):
        auto.fit_results[3].selection_status = "provisional"

        outcome = auto._run_auto_selection("Gaussian", "Constant")

        assert outcome["selection_note"] == "No fully valid candidate was found. The simplest successful model is shown provisionally."

    def test_the_noise_level_is_formatted_compactly(self, auto):
        auto.selection = (3, auto.decisions, 0.123456)

        assert "Estimated noise level: 0.1235 (data units)." in auto._run_auto_selection("Gaussian", "Constant")["selection_note"]

    def test_without_a_converged_model_it_fails(self, auto):
        for result in auto.fit_results.values():
            result.fit_status = "failed"

        with pytest.raises(RuntimeError, match="No candidate peak model converged."):
            auto._run_auto_selection("Gaussian", "Constant")

        assert auto.select_calls == []

    @pytest.mark.parametrize("bic", [None, float("nan"), float("inf")])
    def test_models_without_a_finite_bic_do_not_count(self, auto, bic):
        for result in auto.fit_results.values():
            result.bic = bic

        with pytest.raises(RuntimeError, match="No candidate peak model converged."):
            auto._run_auto_selection("Gaussian", "Constant")

    def test_a_failed_count_is_kept_but_not_offered_for_selection(self, auto):
        auto.fit_results[2] = make_result(status="failed")

        outcome = auto._run_auto_selection("Gaussian", "Constant")

        assert list(auto.select_calls[0][2]) == [1, 3, 4, 5] and 2 in outcome["auto_results"]
        assert auto.residual_calls[1][0][1] is auto.fit_results[1].residual

    def test_cancelling_during_the_run_stops_early(self, auto):
        answers = iter([False, False, True])

        assert auto._run_auto_selection("Gaussian", "Constant", is_cancelled=lambda: next(answers)) is None
        assert len(auto.fit_calls) == 2

    def test_cancelling_after_the_last_fit_skips_the_selection(self, auto):
        answers = iter([False] * 5 + [True])

        assert auto._run_auto_selection("Gaussian", "Constant", is_cancelled=lambda: next(answers)) is None
        assert len(auto.fit_calls) == 5 and auto.select_calls == []

    def test_later_fits_are_seeded_from_the_previous_result(self, auto):
        auto.residual_candidates = [150.0]
        auto.derivative_candidates = [150.0, 190.0]
        auto.split_sets = [[120.0, 170.0]]

        auto._run_auto_selection("Gaussian", "Constant", "Positive only")

        call = auto.fit_calls[1]
        assert call["seed_center_sets"] == [[140.0, 150.0], [140.0, 190.0]] and call["seed_centers"] == [140.0, 150.0]
        assert auto.residual_calls[0][0][2] == [140.0] and auto.residual_calls[0][1] == {"maximum_candidates": 2, "direction": "Positive only"}
        assert auto.derivative_calls[0][1] == {"maximum_candidates": 2, "direction": "Positive only"} and auto.split_calls[0][2] == 2

    def test_identical_x_values_compare_candidates_exactly(self, auto):
        auto.x_values = np.full(11, 100.0)
        auto.residual_candidates = [150.0]
        auto.derivative_candidates = [150.0]

        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_center_sets"] == [[140.0, 150.0]]

    def test_split_sets_are_used_when_there_are_no_other_candidates(self, auto):
        auto.split_sets = [[120.0, 170.0]]

        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_center_sets"] == [[120.0, 170.0]] and auto.fit_calls[1]["seed_centers"] == [120.0, 170.0]

    def test_without_any_candidates_the_fit_is_unseeded(self, auto):
        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_centers"] is None and auto.fit_calls[1]["seed_center_sets"] is None

    def test_a_previous_result_without_a_residual_gives_no_seeds(self, auto):
        auto.fit_results[1] = make_result(bic=90.0, residual=False)
        auto.residual_candidates = [150.0]

        auto._run_auto_selection("Gaussian", "Constant")

        assert auto.fit_calls[1]["seed_centers"] is None and auto.fit_calls[1]["seed_center_sets"] is None and len(auto.residual_calls) == 3


class TestColourChoice:
    @pytest.fixture
    def chooser(self, window, monkeypatch):
        window.colour = SimpleNamespace(result=QColor("#123456"), calls=[])

        def get_color(*args):
            window.colour.calls.append(args)

            return window.colour.result

        monkeypatch.setattr(module.QColorDialog, "getColor", staticmethod(get_color))
        window.appearance_calls = spy(monkeypatch, window, "_apply_plot_appearance")

        return window

    def test_a_chosen_curve_colour_is_stored_and_shown(self, chooser):
        button = chooser.curve_controls["total_fit"]["color"]

        chooser._choose_color("total_fit", button)

        assert chooser.plot_style["total_fit"]["color"] == "#123456" and button.styleSheet() == "background-color: #123456;" and len(chooser.appearance_calls) == 1
        args = chooser.colour.calls[0]
        assert args[0].name() == "#d62728" and args[1] is chooser and args[2] == "Choose Plot Color"

    def test_a_chosen_title_colour_is_stored_and_shown(self, chooser):
        chooser._choose_color("title", chooser.title_color_button)

        assert chooser.plot_style["title"]["color"] == "#123456" and chooser.title_color_button.styleSheet() == "background-color: #123456;"
        assert chooser.colour.calls[0][0].name() == "#120601"

    def test_cancelling_changes_nothing(self, chooser):
        chooser.colour.result = QColor()

        chooser._choose_color("peaks", chooser.curve_controls["peaks"]["color"])

        assert chooser.plot_style["peaks"]["color"] == "#1F77B4" and chooser.appearance_calls == []

    def test_the_colour_button_is_wired_end_to_end(self, chooser):
        chooser.curve_controls["baseline"]["color"].click()

        assert chooser.plot_style["baseline"]["color"] == "#123456" and len(chooser.appearance_calls) == 1


class TestAppearanceRead:
    @pytest.fixture
    def styled(self, window, monkeypatch):
        window.draws = spy(monkeypatch, window, "_draw_plot")
        window.draws.clear()

        return window

    def test_the_text_controls_are_read(self, styled):
        styled.title_text_edit.setText("My title")
        styled.title_size_spin.setValue(20)
        styled.title_bold_check.setChecked(False)
        styled.x_label_edit.setCurrentText("  Time (s) ")
        styled.y_label_edit.setCurrentText("Signal")
        styled.axis_label_size_spin.setValue(14)
        styled.axis_label_bold_check.setChecked(True)
        styled.tick_size_spin.setValue(11)
        styled.tick_bold_check.setChecked(True)
        styled.frame_width_spin.setValue(2.5)

        styled._apply_plot_appearance()

        style = styled.plot_style
        assert style["title"]["text"] == "My title" and style["title"]["size"] == 20 and style["title"]["bold"] is False
        assert style["x_label"] == {"text": "Time (s)", "size": 14, "bold": True} and style["y_label"] == {"text": "Signal", "size": 14, "bold": True}
        assert style["ticks"] == {"size": 11, "bold": True} and style["frame"]["linewidth"] == 2.5

    def test_the_curve_controls_are_read(self, styled):
        controls = styled.curve_controls["total_fit"]
        controls["visible"].setChecked(False)
        controls["width"].setValue(3.5)
        controls["line"].setCurrentIndex(2)
        marker = styled.curve_controls["original_data"]["marker"]
        marker.setCurrentIndex(1)

        styled._apply_plot_appearance()

        assert styled.plot_style["total_fit"]["visible"] is False and styled.plot_style["total_fit"]["linewidth"] == 3.5 and styled.plot_style["total_fit"]["linestyle"] == ":"
        assert styled.plot_style["original_data"]["marker"] == "o" and "marker" not in styled.plot_style["total_fit"]

    def test_the_preview_is_redrawn(self, styled):
        styled._apply_plot_appearance()

        assert len(styled.draws) == 1

    def test_any_control_change_updates_the_style_and_redraws(self, styled):
        styled.tick_size_spin.setValue(15)

        assert styled.plot_style["ticks"]["size"] == 15 and len(styled.draws) >= 1

    def test_the_colours_are_left_alone(self, styled):
        before = {key: value["color"] for key, value in styled.plot_style.items() if "color" in value}

        styled._apply_plot_appearance()

        assert {key: value["color"] for key, value in styled.plot_style.items() if "color" in value} == before


class TestExportStart:
    @pytest.fixture
    def exporting(self, window, monkeypatch, boxes):
        window.dialog_calls = []
        window.dialog_result = ("", "")

        class FakeFileDialog:
            @staticmethod
            def getSaveFileName(*args):
                window.dialog_calls.append(args)

                return window.dialog_result

        monkeypatch.setattr(module, "QFileDialog", FakeFileDialog)
        window.boxes = boxes

        return window

    def test_exporting_needs_a_fit(self, exporting):
        exporting._export_preview_image()

        assert exporting.boxes == [("warning", (exporting, "No Fit Available", "Run deconvolution before exporting."))] and exporting.dialog_calls == []

    def test_the_dialog_proposes_a_png(self, exporting):
        exporting.current_fit_result = object()

        exporting._export_preview_image()

        assert exporting.dialog_calls == [(
            exporting, "Export Deconvolution Preview", "deconvolution_preview.png",
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;TIFF Image (*.tif *.tiff);;PDF Document (*.pdf);;SVG Vector Image (*.svg)",
        )]
