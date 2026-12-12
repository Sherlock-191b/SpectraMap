# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The 1D deconvolution window, final part: result panels, preview drawing, fill layers and the module helpers."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from spectramap.gui import one_d_deconvolution_window as module
from spectramap.gui.one_d_deconvolution_window import OneDDeconvolutionWindow

pytestmark = pytest.mark.gui

X_LABEL = "Raman shift (cm-1)"
Y_LABEL = "Intensity (a.u.)"
DASH = "\u2014"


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


class TestFormatValue:
    @pytest.mark.parametrize("value, text", [
        (None, DASH), (3.14159265, "3.14159"), (1234567.0, "1.23457e+06"), (5, "5"), (130.0, "130"), (np.float64(0.5), "0.5"), (1e-7, "1e-07"), ("12", "12"),
        ("abc", "abc"), (float("nan"), "nan"), (0.1, "0.1"),
    ])
    def test_values_are_formatted_compactly(self, value, text):
        assert module._format_value(value) == text


class TestCsvHelpers:
    @pytest.mark.parametrize("value, text", [
        ("plain", "plain"), (1.5, "1.5"), (None, "None"), ("a,b", '"a,b"'), ('say "hi"', '"say ""hi"""'), ("two\nlines", '"two\nlines"'),
    ])
    def test_values_are_quoted_only_when_needed(self, value, text):
        assert module._csv_value(value) == text

    def test_a_seed_is_written_as_key_value_pairs(self):
        assert module._seed_text({"center": 130.0, "fixed_center": True, "fwhm": 8.0}) == "center=130.0; fixed_center=True; fwhm=8.0"

    def test_an_empty_seed_is_blank(self):
        assert module._seed_text({}) == ""


class TestFitConfidence:
    def result(self, **changes):
        values = dict(fit_status="success", selection_status="valid", broad_peak_count=0, peak_results=[1, 2], warnings=[])
        values.update(changes)

        return SimpleNamespace(**values)

    @pytest.fixture
    def overlaps(self, monkeypatch):
        state = SimpleNamespace(ratios=[])
        monkeypatch.setattr(module, "peak_overlap_ratios", lambda peaks: [{"ratio": ratio} for ratio in state.ratios])

        return state

    def test_a_failed_fit_has_no_confidence(self, overlaps):
        assert module._fit_confidence_message(self.result(fit_status="failed")) == "Fit confidence: unavailable."

    def test_an_invalid_fit_with_broad_peaks(self, overlaps):
        message = module._fit_confidence_message(self.result(selection_status="invalid", broad_peak_count=1))

        assert message == "Fit confidence: low \u2014 one or more components are too broad relative to the selected ROI."

    def test_an_invalid_fit_without_broad_peaks(self, overlaps):
        message = module._fit_confidence_message(self.result(selection_status="invalid"))

        assert message == "Fit confidence: low \u2014 one or more components failed plausibility checks."

    def test_strong_overlap_lowers_the_confidence(self, overlaps):
        overlaps.ratios = [2.0, 0.5]

        assert module._fit_confidence_message(self.result()) == (
            "Fit confidence: moderate \u2014 strong peak overlap makes individual height and area estimates less certain."
        )

    def test_moderate_overlap_is_still_good(self, overlaps):
        overlaps.ratios = [1.0]

        assert module._fit_confidence_message(self.result()) == "Fit confidence: good \u2014 moderate peak overlap is present."

    @pytest.mark.parametrize("ratio, expected", [(0.74, "strong peak overlap"), (0.75, "moderate peak overlap"), (1.24, "moderate peak overlap"), (1.25, "well separated")])
    def test_the_overlap_boundaries(self, overlaps, ratio, expected):
        overlaps.ratios = [ratio]

        assert expected in module._fit_confidence_message(self.result())

    def test_warnings_lower_the_confidence(self, overlaps):
        assert module._fit_confidence_message(self.result(warnings=["w"])) == "Fit confidence: moderate \u2014 review diagnostic warnings."

    def test_a_single_peak_is_flagged(self, overlaps):
        assert module._fit_confidence_message(self.result(peak_results=[1])) == (
            "Fit confidence: moderate \u2014 this is the simplest valid model. Review residuals if a hidden shoulder is expected."
        )

    def test_separated_peaks_are_good(self, overlaps):
        assert module._fit_confidence_message(self.result()) == "Fit confidence: good \u2014 components are well separated with no major warnings."


def peak(number, **changes):
    values = dict(
        peak_number=number, center=130.0, center_error=0.1, height=5.0, height_error=0.2, fwhm=10.0, fwhm_error=0.3, area=50.0, area_error=1.0, mixing=None,
        mixing_error=None, polarity=1, fixed_center=False, fixed_height=False, fixed_fwhm=False, fixed_mixing=False,
    )
    values.update(changes)

    return SimpleNamespace(**values)


def panel_result(peaks=None, **changes):
    values = dict(
        peak_results=[peak(1)] if peaks is None else peaks, warnings=[], r_squared=0.99, rss=1.5, reduced_chi_squared=1.1, aic=10.0, bic=12.0,
    )
    values.update(changes)

    return SimpleNamespace(**values)


def candidate(count, bic=100.0, **changes):
    values = dict(
        fit_status="success", selection_status="valid", r_squared=0.99, adjusted_r_squared=0.98, rss=1.5, normalized_rss=0.1, reduced_chi_squared=1.1, aic=10.0,
        aicc=11.0, bic=bic, bic_improvement=None, valid_peak_count=count, warnings=["a", "b"], unresolved_overlap_count=0, weak_peak_count=0,
        boundary_peak_count=0, narrow_peak_count=0, broad_peak_count=0,
    )
    values.update(changes)

    return SimpleNamespace(**values)


@pytest.fixture
def panels(window, monkeypatch):
    window.f_test_calls = []
    window.next_best_calls = []
    window.next_best = None
    window.structure = None
    window.overlaps = []
    monkeypatch.setattr(module, "f_test_p_value", lambda *args: (window.f_test_calls.append(args), 0.25)[1])
    monkeypatch.setattr(module, "next_best_candidate", lambda *args: (window.next_best_calls.append(args), window.next_best)[1])
    monkeypatch.setattr(module, "_fit_confidence_message", lambda result: "CONF")
    monkeypatch.setattr(module, "residual_structure_message", lambda result: window.structure)
    monkeypatch.setattr(module, "peak_overlap_ratios", lambda peaks: window.overlaps)
    window.current_fit_result = panel_result()

    return window


class TestPeakText:
    def test_without_a_fit_nothing_changes(self, panels):
        panels.current_fit_result = None
        panels.peak_results_label.setPlainText("sentinel")

        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText() == "sentinel"

    def test_a_peak_line_lists_its_values_and_errors(self, panels):
        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText() == "P1: Center=130 \u00b1 0.1, Height=5 \u00b1 0.2, FWHM=10 \u00b1 0.3, Area=50 \u00b1 1"

    def test_mixing_is_listed_when_present(self, panels):
        panels.current_fit_result = panel_result([peak(1, mixing=0.5, mixing_error=0.05)])

        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText() == "P1: Center=130 \u00b1 0.1, Height=5 \u00b1 0.2, FWHM=10 \u00b1 0.3, Mixing=0.5 \u00b1 0.05, Area=50 \u00b1 1"

    def test_a_dip_is_marked(self, panels):
        panels.current_fit_result = panel_result([peak(2, polarity=-1)])

        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText().startswith("P2 (dip): Center=130")

    def test_held_values_are_marked(self, panels):
        panels.current_fit_result = panel_result([peak(1, fixed_center=True, fixed_height=True, fixed_fwhm=True, fixed_mixing=True)])

        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText().endswith("Area=50 \u00b1 1 [center fixed, height fixed, FWHM fixed, mixing fixed]")

    def test_missing_errors_show_a_dash(self, panels):
        panels.current_fit_result = panel_result([peak(1, center_error=None)])

        panels._update_result_panels()

        assert f"Center=130 \u00b1 {DASH}," in panels.peak_results_label.toPlainText()

    def test_several_peaks_are_listed_one_per_line(self, panels):
        panels.current_fit_result = panel_result([peak(1), peak(2, center=170.0)])

        panels._update_result_panels()

        lines = panels.peak_results_label.toPlainText().split("\n")
        assert len(lines) == 2 and lines[1].startswith("P2: Center=170")

    def test_no_peaks_are_explained(self, panels):
        panels.current_fit_result = panel_result([])

        panels._update_result_panels()

        assert panels.peak_results_label.toPlainText() == "No peak parameters available."


class TestManualSummary:
    def test_a_manual_fit_shows_its_statistics(self, panels):
        panels.comparison_table.setRowCount(3)

        panels._update_result_panels()

        assert panels.comparison_table.rowCount() == 0
        assert panels.recommendation_label.toPlainText() == "Manual fit\nR\u00b2 = 0.99\nRSS = 1.5\nReduced \u03c7\u00b2 = 1.1\nAIC = 10\nBIC = 12"


class TestDiagnostics:
    def test_the_confidence_comes_first(self, panels):
        panels._update_result_panels()

        assert panels.diagnostics_label.toPlainText() == "CONF"

    def test_warnings_and_structure_follow(self, panels):
        panels.current_fit_result = panel_result(warnings=["w1", "w2"])
        panels.structure = "Residual structure found."

        panels._update_result_panels()

        assert panels.diagnostics_label.toPlainText() == "CONF\nw1\nw2\nResidual structure found."

    def test_the_overlap_is_listed_last(self, panels):
        panels.overlaps = [{"left_peak": 1, "right_peak": 2, "ratio": 0.8, "level": "strong"}, {"left_peak": 2, "right_peak": 3, "ratio": 2.5, "level": "low"}]

        panels._update_result_panels()

        assert panels.diagnostics_label.toPlainText() == "CONF\n\nPeak overlap:\nP1\u2013P2: ratio=0.8 (strong)\nP2\u2013P3: ratio=2.5 (low)"


class TestAutomaticComparison:
    @pytest.fixture
    def auto(self, panels):
        panels.auto_results = {1: candidate(1, 100.0), 2: candidate(2, 90.0, bic_improvement=10.0, valid_peak_count=2)}
        panels.auto_decisions = {1: SimpleNamespace(accepted=True, reason="ok")}
        panels.recommended_peak_count = 2
        panels.selection_note = "Selection stopped before 3 peaks: x."

        return panels

    def row(self, window, row):
        return [window.comparison_table.item(row, column).text() for column in range(15)]

    def test_five_rows_are_listed(self, auto):
        auto._update_result_panels()

        assert auto.comparison_table.rowCount() == 5

    def test_a_candidate_row_lists_its_statistics(self, auto):
        auto._update_result_panels()

        assert self.row(auto, 0) == ["1", "Accepted: ok", "0.99", "0.98", "1.5", "0.1", "1.1", "10", "11", "100", DASH, "0.25", "1", "2", "0"]
        assert self.row(auto, 1)[9:12] == ["90", "10", "0.25"]

    def test_the_f_test_compares_with_the_simpler_model(self, auto):
        auto._update_result_panels()

        first, second = auto.f_test_calls[0], auto.f_test_calls[1]
        assert first[0] is None and first[1] is auto.auto_results[1] and first[2] == 11 and second[0] is auto.auto_results[1] and second[1] is auto.auto_results[2]

    def test_missing_and_failed_candidates_are_listed_as_failed(self, auto):
        auto.auto_results[3] = candidate(3, fit_status="failed")

        auto._update_result_panels()

        expected = ["3", "Failed", *[DASH] * 11, "Fit failed", DASH]
        assert self.row(auto, 2) == expected and self.row(auto, 3)[:2] == ["4", "Failed"] and self.row(auto, 4)[-2:] == ["Fit failed", DASH]

    def test_a_valid_candidate_without_a_decision_is_just_valid(self, auto):
        del auto.auto_decisions

        auto._update_result_panels()

        assert self.row(auto, 0)[1] == "Valid"

    def test_the_recommended_row_is_highlighted(self, auto):
        auto._update_result_panels()

        assert auto.comparison_table.item(1, 0).background().color().name() == "#ffff00" and auto.comparison_table.item(1, 14).background().color().name() == "#ffff00"
        assert auto.comparison_table.item(0, 0).background().style() == Qt.BrushStyle.NoBrush

    def test_the_recommendation_text(self, auto):
        auto.next_best = (3, 4.5, "weaker")

        auto._update_result_panels()

        assert auto.recommendation_label.toPlainText() == (
            "Recommendation (VALID): 2 peak(s)\nSelection stopped before 3 peaks: x.\nBIC = 90\nValid components = 2 of 2\n\u0394BIC from simpler model = 10\n"
            "Next best model: 3 peak(s), BIC +4.5 relative to the recommendation (weaker)\nNote: The Status column shows why each candidate was accepted or rejected."
        )
        assert auto.next_best_calls[0][0] is auto.auto_results and auto.next_best_calls[0][1] is auto.auto_decisions and auto.next_best_calls[0][2] == 2

    def test_the_next_best_model_may_have_no_reason(self, auto):
        auto.next_best = (1, -12.34, "")

        auto._update_result_panels()

        assert "Next best model: 1 peak(s), BIC -12.3 relative to the recommendation\n" in auto.recommendation_label.toPlainText()

    def test_the_next_best_model_may_not_exist(self, auto):
        auto._update_result_panels()

        assert "Next best model: none passes the validity checks." in auto.recommendation_label.toPlainText()

    def test_a_provisional_recommendation_is_labelled(self, auto):
        auto.selection_note = "No fully valid candidate was found. The simplest successful model is shown provisionally."

        auto._update_result_panels()

        assert auto.recommendation_label.toPlainText().startswith("Recommendation (PROVISIONAL): 2 peak(s)")

    def test_diagnostics_are_filled_too(self, auto):
        auto._update_result_panels()

        assert auto.diagnostics_label.toPlainText() == "CONF"

    def test_without_a_recommended_model_the_text_says_so(self, auto):
        auto.recommended_peak_count = 5

        auto._update_result_panels()

        assert auto.recommendation_label.toPlainText() == "No recommended model is available." and auto.comparison_table.rowCount() == 5

    def test_without_a_recommended_model_the_diagnostics_are_not_refreshed(self, auto):
        auto.recommended_peak_count = 5
        auto.diagnostics_label.setPlainText("sentinel")

        auto._update_result_panels()

        assert auto.diagnostics_label.toPlainText() == "sentinel"


class TestLegendLocation:
    @pytest.mark.parametrize("label, location", [
        ("Best", "best"), ("Upper right", "upper right"), ("Upper left", "upper left"), ("Lower right", "lower right"), ("Lower left", "lower left"),
        ("Center right", "center right"), ("Center left", "center left"), ("Upper center", "upper center"), ("Lower center", "lower center"),
    ])
    def test_each_label_maps_to_a_location(self, window, label, location):
        window.legend_position_combo.setCurrentText(label)

        assert window._legend_location() == location

    def test_an_unknown_label_means_best(self, window):
        window.legend_position_combo.addItem("Somewhere")
        window.legend_position_combo.setCurrentText("Somewhere")

        assert window._legend_location() == "best"


def curves():
    y = np.linspace(0.0, 10.0, 11)

    return SimpleNamespace(component_curves=[y * 0.4, y * 0.5], total_fitted_curve=y * 0.9, baseline_curve=np.full(11, 0.5), residual=y * 0.1)


class TestFillLayers:
    @pytest.fixture
    def filling(self, window, monkeypatch):
        window.fill_settings = SimpleNamespace(mode="Under peaks", view="all")
        monkeypatch.setattr(window.fill_controls, "settings", lambda: window.fill_settings)
        window.fill_calls = spy(monkeypatch, module, "draw_peak_fill")

        return window

    def test_nothing_is_filled_when_off(self, filling):
        filling.fill_settings.mode = "Off"

        filling._draw_fill_layers(curves())

        assert filling.fill_calls == []

    def test_the_peaks_and_total_are_filled(self, filling):
        result = curves()

        filling._draw_fill_layers(result)

        args, kwargs = filling.fill_calls[0]
        assert args[0] is filling.axes and args[1] is filling.x_values and args[2] is result.baseline_curve
        assert args[3][0] is result.component_curves[0] and args[3][1] is result.component_curves[1] and args[4] == ["#1F77B4", "#D62728"]
        assert kwargs["total_curve"] is result.total_fitted_curve and kwargs["total_color"] == "#D62728" and kwargs["settings"] is filling.fill_settings

    def test_the_colours_repeat_after_five_peaks(self, filling):
        result = curves()
        result.component_curves = [np.zeros(11)] * 6

        filling._draw_fill_layers(result)

        assert filling.fill_calls[0][0][4] == ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#1F77B4"]

    def test_hidden_peaks_are_not_filled(self, filling):
        filling.plot_style["peaks"]["visible"] = False

        filling._draw_fill_layers(curves())

        assert filling.fill_calls[0][0][3] == [] and filling.fill_calls[0][0][4] == []

    def test_a_hidden_total_is_not_filled(self, filling):
        filling.plot_style["total_fit"]["visible"] = False

        filling._draw_fill_layers(curves())

        assert filling.fill_calls[0][1]["total_curve"] is None

    def test_the_total_uses_its_own_colour(self, filling):
        filling.plot_style["total_fit"]["color"] = "#123456"

        filling._draw_fill_layers(curves())

        assert filling.fill_calls[0][1]["total_color"] == "#123456"


def line_map(window):
    return {line.get_label(): line for line in window.axes.get_lines() if not line.get_label().startswith("_")}


class TestPreview:
    @pytest.fixture
    def drawing(self, window, monkeypatch):
        window.fill_settings = SimpleNamespace(mode="Off", view="all")
        monkeypatch.setattr(window.fill_controls, "settings", lambda: window.fill_settings)
        window.show_fit = window.show_components = True
        monkeypatch.setattr(module, "shows_fit", lambda view: window.show_fit)
        monkeypatch.setattr(module, "shows_components", lambda view: window.show_components)
        window.fill_calls = spy(monkeypatch, module, "draw_peak_fill")
        window.marker_calls = spy(monkeypatch, window, "_draw_seed_markers")
        window.view_calls = spy(monkeypatch, window.plot_toolbar, "reapply_view")
        window.canvas_calls = spy(monkeypatch, window.canvas, "draw_idle")

        return window

    def test_the_original_data_is_drawn_first(self, drawing):
        drawing._draw_plot()

        line = line_map(drawing)["Original Data"]
        assert list(line_map(drawing)) == ["Original Data"] and line.get_xdata().tolist() == drawing.x_values.tolist() and line.get_ydata().tolist() == drawing.y_values.tolist()
        assert (line.get_color(), line.get_linewidth(), line.get_linestyle(), line.get_marker()) == ("#120601", 1.3, "-", "None")

    def test_points_can_be_shown(self, drawing):
        drawing.plot_style["original_data"]["marker"] = "o"

        drawing._draw_plot()

        line = line_map(drawing)["Original Data"]
        assert line.get_marker() == "o" and line.get_markersize() == pytest.approx(2.6)

    def test_hidden_data_leaves_an_empty_plot_without_a_legend(self, drawing):
        drawing.plot_style["original_data"]["visible"] = False

        drawing._draw_plot()

        assert drawing.axes.get_lines() == [] and drawing.axes.get_legend() is None

    def test_the_text_style_is_applied(self, drawing):
        drawing.plot_style["title"].update({"text": "My title", "size": 15, "bold": True, "color": "#336699"})
        drawing.plot_style["x_label"].update({"text": "Time", "size": 13, "bold": True})
        drawing.plot_style["y_label"].update({"text": "Signal", "size": 11, "bold": False})
        drawing.plot_style["ticks"].update({"size": 8, "bold": True})

        drawing._draw_plot()

        assert drawing.axes.get_title() == "My title" and drawing.axes.title.get_fontsize() == 15 and drawing.axes.title.get_fontweight() == "bold"
        assert drawing.axes.title.get_color() == "#336699"
        assert drawing.axes.get_xlabel() == "Time" and drawing.axes.xaxis.label.get_fontsize() == 13 and drawing.axes.xaxis.label.get_fontweight() == "bold"
        assert drawing.axes.get_ylabel() == "Signal" and drawing.axes.yaxis.label.get_fontsize() == 11 and drawing.axes.yaxis.label.get_fontweight() == "normal"
        labels = drawing.axes.get_xticklabels() + drawing.axes.get_yticklabels()
        assert labels and all(label.get_fontsize() == 8 and label.get_fontweight() == "bold" for label in labels)

    def test_a_plain_title_is_not_bold(self, drawing):
        drawing.plot_style["title"]["bold"] = False

        drawing._draw_plot()

        assert drawing.axes.title.get_fontweight() == "normal"

    def test_the_frame_thickness_is_applied(self, drawing):
        drawing.plot_style["frame"]["linewidth"] = 2.5

        drawing._draw_plot()

        assert all(spine.get_linewidth() == 2.5 for spine in drawing.axes.spines.values())

    def test_the_background_is_white_and_the_grid_off(self, drawing):
        drawing._draw_plot()

        assert drawing.figure.get_facecolor()[:3] == (1.0, 1.0, 1.0) and drawing.axes.get_facecolor()[:3] == (1.0, 1.0, 1.0)
        assert not any(line.get_visible() for line in drawing.axes.xaxis.get_gridlines())

    def test_a_fit_adds_its_curves_in_order(self, drawing):
        drawing.current_fit_result = curves()

        drawing._draw_plot()

        assert list(line_map(drawing)) == ["Original Data", "Total Fit", "Peak 1", "Peak 2", "Fit Baseline", "Residual"]
        lines = line_map(drawing)
        assert (lines["Total Fit"].get_color(), lines["Total Fit"].get_linewidth(), lines["Total Fit"].get_linestyle()) == ("#D62728", 2.2, "-")
        assert (lines["Peak 1"].get_color(), lines["Peak 2"].get_color(), lines["Peak 1"].get_linestyle(), lines["Peak 1"].get_linewidth()) == ("#1F77B4", "#D62728", "--", 1.4)
        assert (lines["Fit Baseline"].get_color(), lines["Fit Baseline"].get_linestyle()) == ("#E67E22", ":")
        assert (lines["Residual"].get_color(), lines["Residual"].get_linestyle()) == ("#777777", ":")

    def test_the_residual_gets_a_zero_line(self, drawing):
        drawing.current_fit_result = curves()

        drawing._draw_plot()

        zero = [line for line in drawing.axes.get_lines() if line.get_label().startswith("_") and list(line.get_ydata()) == [0.0, 0.0]]
        assert len(zero) == 1 and zero[0].get_alpha() == 0.45 and zero[0].get_color() == "#777777" and zero[0].get_linewidth() == pytest.approx(0.7)

    def test_the_legend_lists_only_named_curves(self, drawing):
        drawing.current_fit_result = curves()

        drawing._draw_plot()

        assert [text.get_text() for text in drawing.axes.get_legend().get_texts()] == ["Original Data", "Total Fit", "Peak 1", "Peak 2", "Fit Baseline", "Residual"]

    def test_the_legend_style_follows_the_controls(self, drawing):
        drawing.legend_font_size_spin.setValue(12)
        drawing.legend_bold_check.setChecked(True)

        drawing._draw_plot()

        legend = drawing.axes.get_legend()
        assert not legend.get_frame_on() and legend.get_texts()[0].get_fontsize() == 12 and legend.get_texts()[0].get_fontweight() in ("bold", 700)

    def test_the_legend_can_be_hidden(self, drawing):
        drawing.legend_visible_check.setChecked(False)

        drawing._draw_plot()

        assert drawing.axes.get_legend() is None

    @pytest.mark.parametrize("change, missing", [
        (lambda w: w.plot_style["total_fit"].update(visible=False), "Total Fit"),
        (lambda w: setattr(w, "show_fit", False), "Total Fit"),
        (lambda w: setattr(w.current_fit_result, "total_fitted_curve", None), "Total Fit"),
        (lambda w: w.plot_style["peaks"].update(visible=False), "Peak 1"),
        (lambda w: setattr(w, "show_components", False), "Peak 2"),
        (lambda w: w.plot_style["baseline"].update(visible=False), "Fit Baseline"),
        (lambda w: setattr(w.current_fit_result, "baseline_curve", None), "Fit Baseline"),
        (lambda w: w.plot_style["residual"].update(visible=False), "Residual"),
        (lambda w: setattr(w.current_fit_result, "residual", None), "Residual"),
    ])
    def test_curves_can_be_left_out(self, drawing, change, missing):
        drawing.current_fit_result = curves()
        change(drawing)

        drawing._draw_plot()

        assert missing not in line_map(drawing) and "Original Data" in line_map(drawing)

    def test_without_a_residual_there_is_no_zero_line(self, drawing):
        drawing.current_fit_result = curves()
        drawing.current_fit_result.residual = None

        drawing._draw_plot()

        assert [line for line in drawing.axes.get_lines() if line.get_label().startswith("_")] == []

    def test_the_fill_layers_are_requested_for_a_fit_only(self, drawing, monkeypatch):
        layers = spy(monkeypatch, drawing, "_draw_fill_layers")

        drawing._draw_plot()

        assert layers == []

        drawing.current_fit_result = curves()
        drawing._draw_plot()

        assert len(layers) == 1 and layers[0][0][0] is drawing.current_fit_result

    def test_the_seed_markers_view_and_canvas_are_refreshed(self, drawing):
        drawing._draw_plot()

        assert len(drawing.marker_calls) == 1 and len(drawing.view_calls) == 1 and len(drawing.canvas_calls) == 1

    def test_redrawing_replaces_the_previous_drawing(self, drawing):
        drawing.current_fit_result = curves()

        drawing._draw_plot()
        drawing._draw_plot()

        assert len(drawing.axes.get_lines()) == 7
