# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Small tests that close the last uncovered lines of earlier GUI test files."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QPushButton, QWidget

from spectramap.core.data_models import PixelSelection, SingleFitResult
from spectramap.gui import fit_review_dialog as review_module
from spectramap.gui import heatmap_canvas as canvas_module
from spectramap.gui.fit_review_dialog import FitReviewDialog
from spectramap.gui.heatmap_canvas import HeatmapCanvas
from spectramap.gui.pixel_plot_canvas import PixelPlotCanvas
from spectramap.gui.workers import FittingWorker, MultiPeakFittingWorker

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("make", [
    lambda: FittingWorker("data", "Gaussian"),
    lambda: MultiPeakFittingWorker("data", "Gaussian", [1.0]),
])
def test_the_cancel_flag_is_what_the_fit_function_sees(make):
    worker = make()

    assert worker._is_cancelled() is False

    worker.request_cancel()

    assert worker._is_cancelled() is True


class FakeWindow(QWidget):
    def __init__(self, dataset):
        super().__init__()
        self.application_dataset = dataset
        self.canvas = SimpleNamespace(render=lambda: None)


class FakeProgress:
    instances = []

    def __init__(self, label, cancel, minimum, maximum, parent):
        self.values = []
        FakeProgress.instances.append(self)

    def setWindowTitle(self, title):
        pass

    def setWindowModality(self, modality):
        pass

    def setMinimumDuration(self, milliseconds):
        pass

    def setValue(self, value):
        self.values.append(value)

    def wasCanceled(self):
        return False

    def close(self):
        pass


def review_dialog(qtbot, monkeypatch):
    FakeProgress.instances = []
    monkeypatch.setattr(review_module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(review_module, "estimate_pixel_noise", lambda axis, spectrum, low, high: 0.5)
    fit_map = SimpleNamespace(
        fit_status=np.array([["valid", "no_peak"], ["failed", "valid"]], dtype=object), components=None,
    )
    spectra = np.zeros((2, 2, 20))
    spectra[0, 0, 0] = 10.0
    dataset = SimpleNamespace(
        peak_result_maps=[fit_map], fit_result_map=None, fit_settings=None,
        spectral_dataset=SimpleNamespace(spectra=spectra, spectral_axis=np.linspace(0.0, 10.0, 20)), masked_pixels=None,
    )
    window = FakeWindow(dataset)
    qtbot.addWidget(window)

    return FitReviewDialog(window), fit_map


class TestFitReviewGaps:
    def test_the_first_peak_map_is_the_one_reviewed_when_there_are_peak_maps(self, qtbot, monkeypatch):
        dialog, fit_map = review_dialog(qtbot, monkeypatch)

        assert dialog._primary_map() is fit_map and dialog.table.rowCount() >= 1

    def test_the_rescue_reports_its_progress(self, qtbot, monkeypatch):
        def rescue(dataset, pixels, progress_callback, **options):
            progress_callback(1, 2)

            return SimpleNamespace(attempted=1, recovered=1, cancelled=False, snapshot="s", result_maps=["m"])

        monkeypatch.setattr(review_module, "refit_weak_peaks", rescue)
        dialog, _ = review_dialog(qtbot, monkeypatch)

        next(b for b in dialog.findChildren(QPushButton) if b.text() == "Rescue weak peaks").click()

        assert FakeProgress.instances[0].values == [0, 1]


def test_a_drag_with_an_unknown_press_position_is_ignored(qtbot, monkeypatch):
    monkeypatch.setattr(canvas_module, "render_heatmap", lambda *args: None)
    monkeypatch.setattr(canvas_module, "remove_scalebar", lambda axes: None)
    metadata = SimpleNamespace(
        size_x=3, size_y=2, scan_width=3.0, scan_height=2.0, scan_origin_x=0.0, scan_origin_y=2.0,
        scan_unit="um", x_axis_unit="", data_unit="",
    )
    dataset = SimpleNamespace(spectral_dataset=SimpleNamespace(metadata=metadata))
    settings = SimpleNamespace(
        colorbar=SimpleNamespace(visible=False), scalebar=SimpleNamespace(visible=False),
        quantity="peak_position", selected_peak_index=0,
    )
    canvas = HeatmapCanvas(dataset, settings)
    qtbot.addWidget(canvas)
    canvas.axes.set_xlim(0.0, 3.0)
    canvas._press_event = SimpleNamespace(x=None, y=None, xdata=1.0, ydata=1.0)

    canvas.pan_map(SimpleNamespace(inaxes=canvas.axes, xdata=2.0, ydata=1.0, x=50, y=50))

    assert canvas.axes.get_xlim() == (0.0, 3.0) and canvas._drag_started is False


X = np.linspace(0.0, 10.0, 101)
RAW = 5.0 * np.exp(-(((X - 5.0) / 1.0) ** 2)) + 1.0


class TestPixelCanvasGaps:
    @pytest.fixture
    def canvas(self, qtbot):
        widget = PixelPlotCanvas(X)
        qtbot.addWidget(widget)

        return widget

    def test_a_region_with_fewer_than_two_points_falls_back_to_the_whole_spectrum(self, canvas):
        canvas._draw_roi_panel(X, RAW, None, np.zeros(X.size, dtype=bool))

        assert len(canvas.raw_artist.get_xdata()) == X.size

    def test_a_fit_that_does_not_reach_the_peak_window_has_no_zoom(self, canvas):
        fitted = np.full(X.size, np.nan)
        fitted[10:12] = 1.0
        selection = PixelSelection(
            row_index=0, column_index=0, x_position=0.0, y_position=0.0, raw_spectrum=RAW.copy(),
            fitted_spectrum=fitted, residual=None,
            fit_result=SingleFitResult(peak_position=5.0, fwhm=0.2, baseline=0.0),
        )

        canvas.plot_pixel(selection)

        assert "No valid fitted peak available" in [text.get_text() for text in canvas.axes[1].texts]
