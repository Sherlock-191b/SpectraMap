# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The pixel window, last part: CSV export, information panels, refresh, snapshots and flagged-pixel navigation."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QMainWindow

from spectramap.analysis import batch_refit
from spectramap.analysis.two_d_deconvolution import DeconvolutionComponent, _component_curve
from spectramap.core.data_models import PixelSelection, SingleFitResult
from spectramap.gui import pixel_window as module
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, VIEW_ORIGINAL
from spectramap.gui.pixel_window import PixelWindow

pytestmark = pytest.mark.gui

AXIS = np.linspace(0.0, 10.0, 101)
RAW = np.exp(-(((AXIS - 5.0) / 1.0) ** 2))
COMP_A = DeconvolutionComponent(name="A", center=5.0, fwhm=1.0, amplitude=2.0)
COMP_B = DeconvolutionComponent(name="B", center=7.0, fwhm=1.5, amplitude=1.0)
SHAPE = (2, 3)
PLUS_MINUS, TIMES, SQUARED = "\u00b1", "\u00d7", "\u00b2"


def finite_labels(axes):
    return [line.get_label() for line in axes.lines if not line.get_label().startswith("_")]


def make_selection(raw=None, row=1, column=2, fitted=None, residual=None, **fit_values):
    values = dict(peak_position=5.0, fwhm=1.0, peak_amplitude=2.0)
    values.update(fit_values)

    return PixelSelection(
        row_index=row, column_index=column, x_position=2.5, y_position=0.5,
        raw_spectrum=RAW.copy() if raw is None else np.asarray(raw, dtype=float), fitted_spectrum=fitted, residual=residual,
        fit_result=SingleFitResult(**values),
    )


def make_dataset(**overrides):
    metadata = SimpleNamespace(
        size_x=3, size_y=2, size_graph=101, scan_width=30.0, scan_height=20.0, scan_unit="um", scan_origin_x=0.0,
        scan_origin_y=1.0, scan_origin_z=2.0, x_axis_unit="cm-1", data_unit="counts",
    )
    values = dict(
        fit_settings={}, fit_model_name="Gaussian", masked_pixels=None, peak_labels=[], peak_result_maps=[], is_calibrated=False,
        calibrated_dataset=None, source_files={"header": "h.txt", "x": "x.txt"},
        spectral_dataset=SimpleNamespace(metadata=metadata), fit_result_map=SimpleNamespace(components=None),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def full(value):
    return np.full(SHAPE, value, dtype=float)


def deconvolution_map(**extra):
    values = dict(
        components=[COMP_A, COMP_B], peak_position=full(5.0), fwhm=full(1.0), peak_amplitude=full(2.0),
        fit_status=np.full(SHAPE, "valid", dtype=object),
    )
    values.update(extra)

    return SimpleNamespace(**values)


def component_maps():
    return [
        SimpleNamespace(
            components=[COMP_A, COMP_B], peak_position=full(c.center), fwhm=full(c.fwhm), peak_amplitude=full(c.amplitude),
            fit_status=np.full(SHAPE, "valid", dtype=object),
        )
        for c in (COMP_A, COMP_B)
    ]


class FakeHeatmapParent(QMainWindow):
    def __init__(self, fit_map=None, selected=0, dataset=None, pixel_factory=None):
        super().__init__()
        self.renders = []
        self.application_dataset = dataset
        factory = pixel_factory or (lambda row, column: ("selection", row, column))
        self.canvas = SimpleNamespace(
            render=lambda: self.renders.append(True), get_selected_fit_result_map=lambda: fit_map,
            plot_settings=SimpleNamespace(selected_peak_index=selected), get_pixel_selection=factory,
        )


class FakeSaveDialog:
    path = ""
    calls = []

    @staticmethod
    def getSaveFileName(parent, title, name, file_filter):
        FakeSaveDialog.calls.append((parent, title, name, file_filter))

        return FakeSaveDialog.path, ""


@pytest.fixture
def save_dialog(monkeypatch):
    FakeSaveDialog.path, FakeSaveDialog.calls = "", []
    monkeypatch.setattr(module, "QFileDialog", FakeSaveDialog)

    return FakeSaveDialog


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
def real(qtbot):
    def make(selection=None, axis=AXIS, dataset=None, parent=None):
        window = PixelWindow(selection or make_selection(), axis, application_dataset=dataset, parent=parent)
        window._parent_keepalive = parent
        qtbot.addWidget(window)

        return window

    return make


@pytest.fixture
def parent_for(qtbot):
    def make(*args, **kwargs):
        parent = FakeHeatmapParent(*args, **kwargs)
        qtbot.addWidget(parent)

        return parent

    return make


def message(window):
    return window.statusBar().currentMessage()


def csv_selection(**fit_values):
    values = dict(
        peak_position=5.0, fwhm=1.0, peak_amplitude=2.0, peak_intensity=2.5, detected_peak_position=4.9, peak_area=3.0,
        fit_minimum=2.0, fit_maximum=8.0, fit_residual=0.1, r_squared=0.99, fit_status="valid", error_message=None,
    )
    values.update(fit_values)

    return make_selection(**values)


def csv_text(path):
    return path.read_text(encoding="utf-8-sig")


def csv_line(text, prefix):
    return next(line for line in text.split("\n") if line.startswith(prefix))


CSV_ARRAYS = (
    np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]), np.array([np.nan, 5.0, 6.0]), np.array([np.nan, 15.0, 24.0]),
)


class TestWriteSpectrumCsv:
    def write(self, window, path, title="test export", description="my range"):
        window._write_spectrum_csv(path, title, *CSV_ARRAYS, description)

        return csv_text(path)

    def test_without_a_dataset_nothing_can_be_written(self, build, tmp_path):
        window = build()

        with pytest.raises(RuntimeError, match="Application metadata is unavailable for spectrum export"):
            window._write_spectrum_csv(tmp_path / "x.csv", "t", *CSV_ARRAYS, "r")

    def test_the_file_starts_with_a_byte_order_mark_and_the_title(self, build, tmp_path):
        window = build(csv_selection(), dataset=make_dataset())
        path = tmp_path / "out.csv"

        text = self.write(window, path)

        assert path.read_bytes().startswith(b"\xef\xbb\xbf") and text.startswith("# 2D Spectral Map Plotter test export\n")

    def test_the_dataset_and_source_file_information_is_listed(self, build, tmp_path):
        text = self.write(build(csv_selection(), dataset=make_dataset()), tmp_path / "out.csv")

        assert csv_line(text, "# Scan size X") == "# Scan size X: 3" and csv_line(text, "# Scan size Y") == "# Scan size Y: 2"
        assert csv_line(text, "# Spectral points") == "# Spectral points per spectrum: 101"
        assert csv_line(text, "# Scan width") == "# Scan width: 30.0 um" and csv_line(text, "# Scan origin Z") == "# Scan origin Z: 2.0"
        assert csv_line(text, "# Spectral-axis unit") == "# Spectral-axis unit: cm-1"
        assert csv_line(text, "# Source header file") == "# Source header file: h.txt"
        assert csv_line(text, "# Source X-axis file") == "# Source X-axis file: x.txt"
        assert csv_line(text, "# Source Y-data file") == "# Source Y-data file: "

    def test_the_pixel_and_fit_information_is_listed(self, build, tmp_path):
        text = self.write(build(csv_selection(), dataset=make_dataset()), tmp_path / "out.csv")

        assert csv_line(text, "# Pixel row index") == "# Pixel row index: 1" and csv_line(text, "# Pixel X position") == "# Pixel X position: 2.5 um"
        assert csv_line(text, "# Selected peak:") == "# Selected peak: Peak 1" and csv_line(text, "# Export range") == "# Export range: my range"
        assert csv_line(text, "# Peak fitting model") == "# Peak fitting model: Gaussian"
        assert csv_line(text, "# Baseline type") == "# Baseline type: Unknown" and csv_line(text, "# Fit status") == "# Fit status: valid"
        assert csv_line(text, "# Calibration state") == "# Calibration state: raw" and csv_line(text, "# Mask state") == "# Mask state: not masked"
        assert csv_line(text, "# Review message") == "# Review message: "
        assert csv_line(text, "# Detected peak position") == "# Detected peak position: 4.9 cm-1"
        assert csv_line(text, "# Fitted peak position") == "# Fitted peak position: 5.0 cm-1"
        assert csv_line(text, "# Peak amplitude") == "# Peak amplitude: 2.0 counts" and csv_line(text, "# Fitted FWHM") == "# Fitted FWHM: 1.0 cm-1"
        assert csv_line(text, f"# R{SQUARED}:") == f"# R{SQUARED}: 0.99" and csv_line(text, "# RMSE") == "# RMSE: 0.1 counts"

    def test_calibration_mask_baseline_and_review_state_are_reported(self, build, tmp_path):
        mask = np.zeros(SHAPE, dtype=bool)
        mask[1, 2] = True
        dataset = make_dataset(is_calibrated=True, masked_pixels=mask, fit_settings={"baseline_type": "Linear"}, peak_labels=["Main"])
        window = build(csv_selection(error_message="low signal"), dataset=dataset)

        text = self.write(window, tmp_path / "out.csv")

        assert csv_line(text, "# Calibration state") == "# Calibration state: calibrated" and csv_line(text, "# Mask state") == "# Mask state: masked"
        assert csv_line(text, "# Baseline type") == "# Baseline type: Linear" and csv_line(text, "# Review message") == "# Review message: low signal"
        assert csv_line(text, "# Selected peak:") == "# Selected peak: Main"

    def test_three_blank_lines_then_the_column_header_and_the_data(self, build, tmp_path):
        text = self.write(build(csv_selection(), dataset=make_dataset()), tmp_path / "out.csv")

        head, body = text.split("spectral_x,raw_data,fitted_curve,residual\n")
        assert head.endswith("\n\n\n\n") and "# CSV columns:" in head
        assert body.splitlines() == ["1.0,10.0,,", "2.0,20.0,5.0,15.0", "3.0,30.0,6.0,24.0"]

    def test_a_file_that_cannot_be_written_gives_a_clear_error(self, build, tmp_path):
        window = build(csv_selection(), dataset=make_dataset())
        path = tmp_path / "missing_folder" / "out.csv"

        with pytest.raises(OSError, match="Could not export selected-pixel spectrum to"):
            window._write_spectrum_csv(path, "t", *CSV_ARRAYS, "r")


def spectrum_window(build, tmp_path, fitted_range=(20, 81), **fit_values):
    fitted = np.full(AXIS.size, np.nan)
    fitted[fitted_range[0]:fitted_range[1]] = (RAW * 0.9)[fitted_range[0]:fitted_range[1]]
    selection = csv_selection(**fit_values)
    selection.fitted_spectrum = fitted
    selection.residual = RAW - fitted

    return build(selection, dataset=make_dataset())


class TestZoomedExport:
    def test_without_a_dataset_it_is_refused(self, build):
        with pytest.raises(RuntimeError, match="Application metadata is unavailable"):
            build().export_zoomed_spectrum_csv()

    def test_without_a_fitted_curve_in_the_zoom_it_is_refused(self, build, tmp_path, save_dialog):
        window = build(csv_selection(), dataset=make_dataset())

        with pytest.raises(RuntimeError, match="No fitted curve is available for the selected peak at this pixel"):
            window.export_zoomed_spectrum_csv()

        assert save_dialog.calls == []

    def test_a_peak_without_a_valid_width_is_refused(self, build, tmp_path):
        window = spectrum_window(build, tmp_path, fwhm=None)

        with pytest.raises(RuntimeError, match="No valid fitted peak is available for the zoomed export"):
            window.export_zoomed_spectrum_csv()

    def test_the_dialog_proposes_a_name_for_the_pixel(self, build, tmp_path, save_dialog, monkeypatch):
        window = spectrum_window(build, tmp_path)
        monkeypatch.setattr(window, "_write_spectrum_csv", lambda *args: None)

        window.export_zoomed_spectrum_csv()

        assert save_dialog.calls == [(window, "Export zoomed spectrum CSV", "pixel_r1_c2_zoomed_spectrum.csv", "CSV files (*.csv)")]

    def test_cancelling_the_dialog_writes_nothing(self, build, tmp_path, save_dialog, monkeypatch):
        window = spectrum_window(build, tmp_path)
        written = []
        monkeypatch.setattr(window, "_write_spectrum_csv", lambda *args: written.append(args))

        window.export_zoomed_spectrum_csv()

        assert written == []

    @pytest.mark.parametrize("chosen, expected", [("out.txt", "out.csv"), ("out", "out.csv"), ("OUT.CSV", "OUT.CSV"), ("out.csv", "out.csv")])
    def test_the_file_always_gets_a_csv_extension(self, build, tmp_path, save_dialog, monkeypatch, chosen, expected):
        window = spectrum_window(build, tmp_path)
        written = []
        monkeypatch.setattr(window, "_write_spectrum_csv", lambda *args: written.append(args))
        save_dialog.path = str(tmp_path / chosen)

        window.export_zoomed_spectrum_csv()

        assert written[0][0].name == expected

    def test_only_the_zoom_window_is_exported_with_its_description(self, build, tmp_path, save_dialog, monkeypatch):
        window = spectrum_window(build, tmp_path)
        written = []
        monkeypatch.setattr(window, "_write_spectrum_csv", lambda *args: written.append(args))
        save_dialog.path = str(tmp_path / "zoom.csv")

        window.export_zoomed_spectrum_csv()

        path, title, x_values, raw_values, fitted_values, residual_values, description = written[0]
        assert title == "zoomed spectrum export" and x_values.min() >= 2.0 - 1e-9 and x_values.max() <= 8.0 + 1e-9
        assert x_values.size == raw_values.size == fitted_values.size == residual_values.size and abs(x_values.size - 61) <= 1
        assert description == f"Selected fitted peak position {PLUS_MINUS} 3 {TIMES} FWHM: 2 to 8"

    def test_the_whole_export_produces_a_file(self, build, tmp_path, save_dialog):
        window = spectrum_window(build, tmp_path)
        save_dialog.path = str(tmp_path / "zoom.csv")

        window.export_zoomed_spectrum_csv()

        text = csv_text(tmp_path / "zoom.csv")
        assert abs(len(text.split("spectral_x,raw_data,fitted_curve,residual\n")[1].splitlines()) - 61) <= 1
        assert csv_line(text, "# Export range").endswith("2 to 8")


class TestFullExport:
    def test_without_a_dataset_it_is_refused(self, build):
        with pytest.raises(RuntimeError, match="Application metadata is unavailable"):
            build().export_full_spectrum_csv()

    def test_a_range_with_too_few_points_is_refused(self, build, tmp_path, monkeypatch):
        window = spectrum_window(build, tmp_path)
        monkeypatch.setattr(window, "_roi_mask", lambda x, fitted: np.zeros(x.shape, dtype=bool))

        with pytest.raises(RuntimeError, match="The selected ROI contains too few spectral data points"):
            window.export_full_spectrum_csv()

    def test_the_dialog_proposes_a_name_for_the_pixel(self, build, tmp_path, save_dialog):
        window = spectrum_window(build, tmp_path)

        window.export_full_spectrum_csv()

        assert save_dialog.calls == [(window, "Export ROI fitted spectrum CSV", "pixel_r1_c2_roi_fitted_spectrum.csv", "CSV files (*.csv)")]

    def test_the_roi_is_exported_with_its_description(self, build, tmp_path, save_dialog):
        window = spectrum_window(build, tmp_path)
        save_dialog.path = str(tmp_path / "roi")

        window.export_full_spectrum_csv()

        text = csv_text(tmp_path / "roi.csv")
        assert abs(len(text.split("spectral_x,raw_data,fitted_curve,residual\n")[1].splitlines()) - 61) <= 1
        assert csv_line(text, "# 2D Spectral Map Plotter") == "# 2D Spectral Map Plotter ROI fitted spectrum export"
        assert csv_line(text, "# Export range") == "# Export range: Window 1 ROI: 2 to 8"


class TestInformationPanels:
    def test_the_pixel_information_lists_position_axis_and_mask(self, build):
        window = build(dataset=make_dataset())

        window.show_pixel_information(make_selection(fit_status="valid"))

        assert window.info_label.text() == "Row: 1<br>Column: 2<br>X: 2.5<br>Y: 0.5<br>Axis: raw<br>Mask: not masked"
        assert window.status_label.text() == "Fit status: valid" and window.review_label.text() == "Review: no rejection message."

    def test_calibration_mask_and_review_message_are_shown(self, build):
        mask = np.zeros(SHAPE, dtype=bool)
        mask[1, 2] = True
        window = build(dataset=make_dataset(is_calibrated=True, masked_pixels=mask))

        window.show_pixel_information(make_selection(fit_status="failed", error_message="did not converge"))

        assert "Axis: calibrated" in window.info_label.text() and "Mask: masked" in window.info_label.text()
        assert window.review_label.text() == "Review: did not converge"

    def test_without_a_dataset_the_axis_is_raw(self, build):
        build_window = build()

        build_window.show_pixel_information(make_selection())

        assert "Axis: raw" in build_window.info_label.text()


def parameter_rows(window):
    table = window.parameters_table

    return [(table.item(r, 0).text(), table.item(r, 1).text()) for r in range(table.rowCount())]


def fit_values(**changes):
    values = dict(
        peak_position=5.123456789, peak_amplitude=2.0, peak_intensity=2.5, fwhm=1.0, peak_area=3.0, fit_residual=0.1,
        r_squared=0.99,
    )
    values.update(changes)

    return SimpleNamespace(**values)


class TestFitParameters:
    def test_the_basic_parameters_are_listed(self, build):
        window = build()

        window.show_fit_parameters(fit_values())

        assert parameter_rows(window) == [
            ("Peak position", "5.1234568"), ("Peak amplitude", "2"), ("Peak intensity", "2.5"), ("FWHM", "1"),
            ("Peak area", "3"), ("Fit residual", "0.1"), (f"R{SQUARED}", "0.99"),
        ]

    def test_uncertainties_are_added_when_positive_and_finite(self, build):
        window = build()

        window.show_fit_parameters(fit_values(
            peak_position_error=0.0123, peak_amplitude_error=0.0, fwhm_error=np.nan, peak_area_error=-1.0,
        ))

        rows = dict(parameter_rows(window))
        assert rows["Peak position"] == f"5.1234568 {PLUS_MINUS} 0.012"
        assert rows["Peak amplitude"] == "2" and rows["FWHM"] == "1" and rows["Peak area"] == "3"

    def test_missing_values_are_marked_unavailable(self, build):
        window = build()

        window.show_fit_parameters(fit_values(peak_position=None, peak_area=None))

        rows = dict(parameter_rows(window))
        assert rows["Peak position"] == "Unavailable" and rows["Peak area"] == "Unavailable"

    def test_the_mixing_is_listed_for_pseudo_voigt_fits(self, build):
        window = build()

        window.show_fit_parameters(fit_values(mixing=0.25, mixing_error=0.05))

        assert dict(parameter_rows(window))["Mixing (Lorentzian fraction)"] == f"0.25 {PLUS_MINUS} 0.05"

    @pytest.mark.parametrize("mixing", [None, np.nan])
    def test_an_unusable_mixing_is_left_out(self, build, mixing):
        window = build()

        window.show_fit_parameters(fit_values(mixing=mixing))

        assert len(parameter_rows(window)) == 7

    @pytest.mark.parametrize("polarity, label", [(1.0, "Peak"), (-1.0, "Dip")])
    def test_the_peak_type_names_peaks_and_dips(self, build, polarity, label):
        window = build()

        window.show_fit_parameters(fit_values(peak_polarity=polarity))

        assert parameter_rows(window)[-1] == ("Peak type", label)

    def test_an_unusable_polarity_is_left_out(self, build):
        window = build()

        window.show_fit_parameters(fit_values(peak_polarity=np.nan))

        assert len(parameter_rows(window)) == 7

    def test_a_new_result_replaces_the_rows(self, build):
        window = build()
        window.show_fit_parameters(fit_values(mixing=0.5, peak_polarity=-1.0))

        window.show_fit_parameters(fit_values())

        assert len(parameter_rows(window)) == 7


class TestNoPeakMessage:
    @pytest.mark.parametrize("status, text", [
        ("calibration_unavailable", "Calibration was not accepted for this pixel"),
        ("skipped", "skipped during pre-screening"),
        ("no_peak", "No statistically significant peak"),
        ("failed", "did not converge"),
        ("low_r_squared", "below the configured minimum"),
        ("odd_status", "No valid target peak detected for this pixel (odd_status)."),
    ])
    def test_each_status_has_its_own_explanation(self, build, status, text):
        window = build()

        window.show_no_peak_message(status)

        assert text in window.status_label.text()


class TestRefresh:
    def test_a_single_peak_pixel_is_plotted_and_described(self, real):
        selection = make_selection(fit_status="valid", fitted=RAW * 0.9, residual=RAW * 0.1)

        window = real(selection)

        assert window.canvas.pixel_selection is selection and window.info_label.text().startswith("Row: 1<br>Column: 2")
        assert window.status_label.text() == "Fit status: valid" and window.parameters_table.rowCount() == 7
        assert window.fill_controls.settings().view == VIEW_FIT and window._view_default_applied is True
        assert all(w.isHidden() for w in (window.component_visibility_group, window.reset_automatic_button, window.refit_skipped_button, window.show_legend_check))

    def test_a_pixel_without_a_valid_fit_shows_the_explanation(self, real):
        window = real(make_selection(fit_status="no_peak"))

        assert "No statistically significant peak" in window.status_label.text()

    def test_the_default_view_is_only_applied_once(self, real):
        window = real()
        window.fill_controls.set_view(VIEW_ORIGINAL)

        window.refresh(window.pixel_selection)

        assert window.fill_controls.settings().view == VIEW_ORIGINAL

    def test_a_deconvolution_pixel_shows_its_components(self, real):
        dataset = make_dataset(fit_result_map=deconvolution_map(), peak_result_maps=component_maps())

        window = real(make_selection(fit_status="valid"), dataset=dataset)

        assert window.fill_controls.settings().view == VIEW_COMPONENTS
        assert not any(w.isHidden() for w in (window.component_visibility_group, window.reset_automatic_button, window.refit_skipped_button, window.show_legend_check))
        assert window.component_visibility_layout.count() == 2
        assert finite_labels(window.canvas.axes[0]) == ["Experimental", "Total fit", "A", "B"]

    def test_the_component_boxes_are_built_only_once(self, real):
        dataset = make_dataset(fit_result_map=deconvolution_map(), peak_result_maps=component_maps())
        window = real(make_selection(fit_status="valid"), dataset=dataset)
        boxes = dict(window._component_visibility)

        window.refresh(window.pixel_selection)

        assert window._component_visibility == boxes

    def test_the_legend_toggle_and_fill_changes_redraw(self, build):
        window = build()
        before = len(build.refreshes)

        window.show_legend_check.setChecked(False)
        window.fill_controls.changed.emit()

        assert window._legend_visible is False and build.refreshes[before:] == [window.pixel_selection, window.pixel_selection]


class TestFillContextAndExportRunner:
    def test_the_fill_context_combines_settings_and_baseline(self, build):
        window = build(dataset=make_dataset(fit_settings={"baseline_type": "Linear"}))

        settings, baseline = window._fill_context()

        assert baseline == "Linear" and settings.view == window.fill_controls.settings().view

    @pytest.mark.parametrize("dataset", [None, make_dataset()])
    def test_the_baseline_defaults_to_constant(self, build, dataset):
        assert build(dataset=dataset)._fill_context()[1] == "Constant"

    def test_an_export_that_works_is_run(self, build):
        window = build()
        ran = []

        window._run_export(lambda: ran.append(True))

        assert ran == [True] and message(window) == ""

    def test_an_export_failure_is_shown_in_the_status_bar(self, build):
        window = build()

        def fail():
            raise RuntimeError("no fitted curve")

        window._run_export(fail)

        assert message(window) == "Export failed: no fitted curve"


class TestDeconvolutionHelpers:
    def test_without_a_stored_range_everything_is_used(self, build):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map()))

        assert window._deconvolution_roi_mask(AXIS).all()

    @pytest.mark.parametrize("low, high", [(2.0, 4.0), (4.0, 2.0)])
    def test_a_stored_range_limits_the_mask_in_either_order(self, build, low, high):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map(roi_minimum=low, roi_maximum=high)))

        mask = window._deconvolution_roi_mask(AXIS)

        assert AXIS[mask].min() >= 2.0 - 1e-9 and AXIS[mask].max() <= 4.0 + 1e-9 and mask.sum() > 10

    def test_a_range_with_too_few_points_uses_everything(self, build):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map(roi_minimum=5.0, roi_maximum=5.01)))

        assert window._deconvolution_roi_mask(AXIS).all()

    def export(self, window):
        return window._deconvolution_export_arrays(window.pixel_selection, AXIS, RAW)

    def test_single_peak_maps_have_no_deconvolution_arrays(self, build):
        assert self.export(build(dataset=make_dataset())) is None

    def test_the_selected_component_is_computed_from_the_map(self, build):
        residual = np.ones(AXIS.size)
        window = build(make_selection(residual=residual), dataset=make_dataset(fit_result_map=deconvolution_map()))

        fitted, returned_residual = self.export(window)

        assert np.allclose(fitted, _component_curve(AXIS, COMP_A, 5.0, 1.0, 2.0)) and returned_residual is residual

    def test_a_stored_total_curve_gives_the_residual(self, build):
        total = np.full((2, 3, AXIS.size), 0.5)
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map(total_fitted_curves=total)))

        _, residual = self.export(window)

        assert np.allclose(residual, RAW - 0.5)

    def test_an_existing_fitted_curve_is_used_as_is(self, build):
        window = build(make_selection(fitted=list(RAW * 0.5)), dataset=make_dataset(fit_result_map=deconvolution_map(fwhm=full(np.nan))))

        fitted, _ = self.export(window)

        assert np.allclose(fitted, RAW * 0.5)

    def test_unusable_map_values_give_nothing(self, build):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map(fwhm=full(np.nan))))

        assert self.export(window) is None

    def test_a_trial_uses_the_trial_total(self, build):
        window = build(dataset=make_dataset(fit_result_map=deconvolution_map()))
        window._apply_trial_result(SingleFitResult())
        window._deconvolution_trial_result = SimpleNamespace(
            components=[DeconvolutionComponent(name="A", center=5.0, fwhm=1.0, amplitude=2.0)], x=AXIS[20:81], baseline=np.zeros(61),
        )

        _, residual = window._deconvolution_export_arrays(window.trial_pixel_selection, AXIS, RAW)

        assert np.isnan(residual[0]) and np.isfinite(residual[50])


class TestSnapshot:
    def prepare(self, build, parent_for, maps=None):
        maps = maps if maps is not None else [self.snapshot_map()]
        dataset = make_dataset(fit_result_map=maps[0] if maps else SimpleNamespace(components=None), peak_result_maps=maps)
        parent = parent_for(maps[0] if maps else None, 0, dataset)
        window = build(dataset=dataset, parent=parent)

        return window, parent, maps

    @staticmethod
    def snapshot_map():
        return SimpleNamespace(
            components=[COMP_A], peak_position=full(5.0), fwhm=full(1.0), peak_amplitude=full(2.0),
            fit_status=np.full(SHAPE, "valid", dtype=object), fitted_curves=np.zeros(SHAPE + (AXIS.size,)),
            total_fitted_curves=np.ones(SHAPE + (AXIS.size,)),
        )

    def test_without_a_heatmap_window_there_is_nothing_to_snapshot(self, build):
        window = build(dataset=make_dataset())
        window._automatic_deconvolution_snapshot = "stale"

        window._snapshot_automatic_deconvolution()

        assert window._automatic_deconvolution_snapshot is None and window._snapshot_pixel is None

    @pytest.mark.parametrize("maps", [[], [SimpleNamespace(components=None)]])
    def test_single_peak_maps_are_not_snapshotted(self, build, parent_for, maps):
        window, _, _ = self.prepare(build, parent_for, maps)

        window._snapshot_automatic_deconvolution()

        assert window._automatic_deconvolution_snapshot is None

    def test_the_values_of_the_pixel_are_kept(self, build, parent_for):
        window, _, maps = self.prepare(build, parent_for)

        window._snapshot_automatic_deconvolution()

        snapshot = window._automatic_deconvolution_snapshot
        values = snapshot["arrays"][0]
        assert (values["peak_position"], values["fwhm"], values["fit_status"], values["baseline"]) == (5.0, 1.0, "valid", None)
        assert values["fitted_curve"].shape == (AXIS.size,) and snapshot["total_curves"][0].sum() == AXIS.size
        assert window._snapshot_pixel == (1, 2)

        maps[0].fitted_curves[1, 2, :] = 7.0

        assert values["fitted_curve"].sum() == 0.0

    def test_the_same_pixel_keeps_its_first_snapshot(self, build, parent_for):
        window, _, maps = self.prepare(build, parent_for)
        window._snapshot_automatic_deconvolution()
        first = window._automatic_deconvolution_snapshot
        maps[0].peak_position[1, 2] = 9.0

        window._snapshot_automatic_deconvolution()

        assert window._automatic_deconvolution_snapshot is first and first["arrays"][0]["peak_position"] == 5.0

    def test_another_pixel_gets_a_new_snapshot(self, build, parent_for):
        window, _, _ = self.prepare(build, parent_for)
        window._snapshot_automatic_deconvolution()
        first = window._automatic_deconvolution_snapshot

        window.pixel_selection = make_selection(row=0, column=1)
        window._snapshot_automatic_deconvolution()

        assert window._automatic_deconvolution_snapshot is not first and window._snapshot_pixel == (0, 1)

    def test_resetting_without_a_snapshot_or_heatmap_does_nothing(self, build, parent_for):
        window, parent, _ = self.prepare(build, parent_for)

        window._reset_automatic_deconvolution()

        assert parent.renders == []

        bare = build(dataset=make_dataset())
        bare._automatic_deconvolution_snapshot = {"arrays": [], "total_curves": []}
        bare._reset_automatic_deconvolution()

    def test_resetting_restores_the_automatic_values_and_redraws(self, build, parent_for):
        window, parent, maps = self.prepare(build, parent_for)
        window._snapshot_automatic_deconvolution()
        maps[0].peak_position[1, 2] = 9.0
        maps[0].fitted_curves[1, 2, :] = 7.0
        maps[0].total_fitted_curves[1, 2, :] = 3.0
        before = len(build.refreshes)

        window._reset_automatic_deconvolution()

        assert maps[0].peak_position[1, 2] == 5.0 and maps[0].fitted_curves[1, 2, :].sum() == 0.0
        assert maps[0].total_fitted_curves[1, 2, :].sum() == AXIS.size and parent.renders == [True]
        fresh = ("selection", 1, 2)
        assert window.pixel_selection == fresh and window.original_pixel_selection == fresh and build.refreshes[before:] == [fresh]

    def test_maps_added_after_the_snapshot_are_left_alone(self, build, parent_for):
        window, parent, maps = self.prepare(build, parent_for)
        window._snapshot_automatic_deconvolution()
        extra = SimpleNamespace(peak_position=np.full(SHAPE, 4.0))
        maps.append(extra)

        window._reset_automatic_deconvolution()

        assert extra.peak_position[1, 2] == 4.0 and parent.renders == [True]

    def test_a_pixel_that_cannot_be_reloaded_is_refreshed_as_it_is(self, build, qtbot):
        def fail(row, column):
            raise RuntimeError("gone")

        maps = [self.snapshot_map()]
        dataset = make_dataset(fit_result_map=maps[0], peak_result_maps=maps)
        parent = FakeHeatmapParent(maps[0], 0, dataset, fail)
        qtbot.addWidget(parent)
        window = build(dataset=dataset, parent=parent)
        window._snapshot_automatic_deconvolution()
        current = window.pixel_selection

        window._reset_automatic_deconvolution()

        assert window.pixel_selection is current and build.refreshes[-1] is current


class TestFlaggedPixels:
    def test_the_flagged_pixels_come_from_the_batch_helper(self, build, monkeypatch):
        calls = []
        mask = np.zeros(SHAPE, dtype=bool)
        dataset = make_dataset(masked_pixels=mask)
        monkeypatch.setattr(batch_refit, "find_flagged_pixels", lambda fit_map, statuses, masked: calls.append((fit_map, statuses, masked)) or [(0, 1)])
        window = build(dataset=dataset)

        assert window._flagged_pixels() == [(0, 1)]
        assert calls == [(dataset.fit_result_map, batch_refit.REVIEW_STATUSES, mask)]

    def test_without_a_map_nothing_is_flagged(self, build, monkeypatch):
        monkeypatch.setattr(batch_refit, "find_flagged_pixels", lambda *args: pytest.fail("not expected"))

        assert build()._flagged_pixels() == []

    @pytest.fixture
    def navigation(self, build, parent_for, monkeypatch):
        parent = parent_for(None, 0, None)
        window = build(make_selection(row=1, column=2), dataset=make_dataset(), parent=parent)
        window.cancelled = []
        monkeypatch.setattr(window, "_cancel_trial_fit", lambda: window.cancelled.append(True))
        monkeypatch.setattr(window, "_flagged_pixels", lambda: [(0, 1), (1, 0), (1, 2)])

        return window

    def test_without_a_heatmap_window_navigation_does_nothing(self, build):
        window = build(dataset=make_dataset())

        window._go_to_flagged(1)

        assert message(window) == ""

    def test_with_no_flagged_pixels_the_user_is_told(self, navigation, monkeypatch):
        monkeypatch.setattr(navigation, "_flagged_pixels", lambda: [])

        navigation._go_to_flagged(1)

        assert message(navigation) == "No flagged pixels remain."

    def test_stepping_forward_wraps_to_the_first_flagged_pixel(self, navigation, build):
        navigation._go_to_flagged(1)

        selection = ("selection", 0, 1)
        assert navigation.original_pixel_selection == selection and build.refreshes[-1] == selection and navigation.cancelled == [True]
        assert message(navigation) == "Flagged pixel 1 of 3: row 0, column 1."

    def test_stepping_backward_goes_to_the_previous_flagged_pixel(self, navigation, build):
        navigation._go_to_flagged(-1)

        assert build.refreshes[-1] == ("selection", 1, 0) and message(navigation) == "Flagged pixel 2 of 3: row 1, column 0."

    def test_stepping_backward_from_the_first_wraps_to_the_last(self, navigation, build):
        navigation.pixel_selection = make_selection(row=0, column=0)

        navigation._go_to_flagged(-1)

        assert build.refreshes[-1] == ("selection", 1, 2) and message(navigation) == "Flagged pixel 3 of 3: row 1, column 2."

    def test_stepping_forward_moves_to_the_next_one_in_row_order(self, navigation, build):
        navigation.pixel_selection = make_selection(row=0, column=1)

        navigation._go_to_flagged(1)

        assert build.refreshes[-1] == ("selection", 1, 0)

    def test_a_calibrated_map_switches_to_the_pixels_own_axis(self, build, parent_for, monkeypatch):
        axes = np.arange(24, dtype=float).reshape(2, 3, 4)
        dataset = make_dataset(is_calibrated=True, calibrated_dataset=SimpleNamespace(calibrated_axes=axes))
        window = build(make_selection(row=1, column=2), dataset=dataset, parent=parent_for(None, 0, dataset))
        monkeypatch.setattr(window, "_cancel_trial_fit", lambda: None)
        monkeypatch.setattr(window, "_flagged_pixels", lambda: [(0, 1)])

        window._go_to_flagged(1)

        assert window.spectral_axis.tolist() == axes[0, 1, :].tolist() and window.canvas.spectral_axis.tolist() == axes[0, 1, :].tolist()



class TestComponentChosenByTheHeatmap:
    @pytest.mark.parametrize("selected", [1, 9, -3])
    def test_the_highlighted_peak_of_the_heatmap_picks_the_component(self, real, parent_for, monkeypatch, selected):
        seen = []
        monkeypatch.setattr(PixelWindow, "_plot_deconvolution_pixel", lambda self, selection, result, components, index: seen.append((index, len(components))))
        dataset = make_dataset(fit_result_map=deconvolution_map(), peak_result_maps=component_maps())
        parent = parent_for(dataset.fit_result_map, selected, dataset)

        real(make_selection(fit_status="valid"), dataset=dataset, parent=parent)

        index, count = seen[-1]
        assert index == max(0, min(selected, count - 1))
