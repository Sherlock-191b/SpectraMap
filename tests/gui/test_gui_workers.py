# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Background workers: every outcome is reported through exactly one signal."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.gui import workers
from spectramap.gui.workers import (
    CalibrationWorker,
    CallableWorker,
    DataLoadingWorker,
    FileDetectionWorker,
    FittingWorker,
    MultiPeakFittingWorker,
)


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))
    return received


def boom(*args, **kwargs):
    raise ValueError("boom")


class TestCalibrationWorker:
    def make_map(self, *states):
        return SimpleNamespace(status=np.array([list(states)], dtype=object))

    def test_a_successful_calibration_reports_the_map_and_the_calibrated_dataset(self, monkeypatch):
        calibration_map = self.make_map("valid", "failed")
        calls = {}

        def calibrate(dataset, method, **arguments):
            calls.update(dataset=dataset, method=method, arguments=arguments)
            return calibration_map

        monkeypatch.setattr(workers, "calibrate_dataset", calibrate)
        monkeypatch.setattr(workers, "create_calibrated_fitting_dataset", lambda dataset, cal: ("calibrated", dataset, cal))
        worker = CalibrationWorker("data", "Rayleigh zero-reference", {"maximum_absolute_offset": 5.0})
        completed, failed = record(worker.completed), record(worker.failed)

        worker.run()

        assert failed == []
        assert completed == [(calibration_map, ("calibrated", "data", calibration_map))]
        assert calls == {"dataset": "data", "method": "Rayleigh zero-reference", "arguments": {"maximum_absolute_offset": 5.0}}

    def test_a_calibration_without_valid_pixels_is_a_failure(self, monkeypatch):
        monkeypatch.setattr(workers, "calibrate_dataset", lambda *a, **k: self.make_map("failed", "failed"))
        monkeypatch.setattr(workers, "create_calibrated_fitting_dataset", boom)
        worker = CalibrationWorker("data", "method", {})
        completed, failed = record(worker.completed), record(worker.failed)

        worker.run()

        assert completed == [] and failed == [("Calibration did not produce any valid pixels.",)]

    def test_errors_are_reported_as_text(self, monkeypatch):
        monkeypatch.setattr(workers, "calibrate_dataset", boom)
        worker = CalibrationWorker("data", "method", {})
        failed = record(worker.failed)

        worker.run()

        assert failed == [("boom",)]

    def test_the_arguments_are_copied(self):
        arguments = {"a": 1}
        worker = CalibrationWorker("data", "method", arguments)

        arguments["a"] = 2

        assert worker.calibration_arguments == {"a": 1}


class TestSimpleWorkers:
    def test_file_detection_reports_the_result(self, monkeypatch):
        monkeypatch.setattr(workers, "detect_files", lambda folder: ("detected", folder))
        worker = FileDetectionWorker("C:/folder")
        completed, failed = record(worker.completed), record(worker.failed)

        worker.run()

        assert completed == [(("detected", "C:/folder"),)] and failed == []

    def test_file_detection_reports_errors(self, monkeypatch):
        monkeypatch.setattr(workers, "detect_files", boom)
        worker = FileDetectionWorker("C:/folder")
        completed, failed = record(worker.completed), record(worker.failed)

        worker.run()

        assert completed == [] and failed == [("boom",)]

    def test_data_loading_passes_the_files_and_the_ordering(self, monkeypatch):
        monkeypatch.setattr(workers, "load_complete_dataset", lambda *args: ("loaded", args))
        worker = DataLoadingWorker("h.txt", "x.txt", "y.txt")
        completed = record(worker.completed)

        worker.run()

        assert completed == [(("loaded", ("h.txt", "x.txt", "y.txt", "spectrum_per_pixel")),)]

    def test_data_loading_reports_errors(self, monkeypatch):
        monkeypatch.setattr(workers, "load_complete_dataset", boom)
        worker = DataLoadingWorker("h.txt", "x.txt", "y.txt", ordering="other")
        failed = record(worker.failed)

        worker.run()

        assert worker.ordering == "other" and failed == [("boom",)]


class TestFittingWorker:
    def test_progress_and_the_result_are_reported(self, monkeypatch):
        def fit(dataset, model, settings, progress_callback, cancel_callback):
            assert (dataset, model, settings) == ("data", "Gaussian", {})
            assert cancel_callback() is False
            progress_callback(3, 10)
            return "result"

        monkeypatch.setattr(workers, "fit_dataset", fit)
        worker = FittingWorker("data", "Gaussian")
        completed, progress, status = record(worker.completed), record(worker.progress_changed), record(worker.status_changed)

        worker.run()

        assert completed == [("result",)] and progress == [(3, 10)] and status == [("Fitting spectra: 3 / 10",)]

    def test_a_cancel_request_replaces_the_result(self, monkeypatch):
        holder = {}

        def fit(dataset, model, settings, progress_callback, cancel_callback):
            holder["worker"].request_cancel()
            assert cancel_callback() is True
            return "partial"

        monkeypatch.setattr(workers, "fit_dataset", fit)
        worker = holder["worker"] = FittingWorker("data", "Gaussian", {"fast_mode": True})
        completed, cancelled = record(worker.completed), record(worker.cancelled)

        worker.run()

        assert completed == [] and cancelled == [()]

    def test_errors_are_reported_as_text(self, monkeypatch):
        monkeypatch.setattr(workers, "fit_dataset", boom)
        worker = FittingWorker("data", "Gaussian")
        failed = record(worker.failed)

        worker.run()

        assert failed == [("boom",)]


class TestMultiPeakFittingWorker:
    def test_the_positions_are_copied_and_passed_on(self, monkeypatch):
        seen = {}

        def fit(dataset, model, positions, settings, progress_callback, cancel_callback):
            seen.update(positions=positions, settings=settings)
            return "maps"

        monkeypatch.setattr(workers, "fit_dataset_for_peaks", fit)
        positions = [100.0, 200.0]
        worker = MultiPeakFittingWorker("data", "Gaussian", positions, {"fast_mode": True})
        completed = record(worker.completed)

        positions.append(300.0)
        worker.run()

        assert seen == {"positions": [100.0, 200.0], "settings": {"fast_mode": True}} and completed == [("maps",)]

    def test_progress_is_throttled_for_large_grids_but_the_end_is_always_reported(self):
        worker = MultiPeakFittingWorker("data", "Gaussian", [1.0])
        progress, status = record(worker.progress_changed), record(worker.status_changed)

        for completed in (1, 3, 5, 999, 1000):
            worker._progress(completed, 1000)

        assert progress == [(5, 1000), (1000, 1000)]
        assert status[0] == ("Fitting target peaks: 5 / 1000",)

    def test_small_grids_report_every_step(self):
        worker = MultiPeakFittingWorker("data", "Gaussian", [1.0])
        progress = record(worker.progress_changed)

        for completed in range(1, 11):
            worker._progress(completed, 10)

        assert len(progress) == 10

    def test_cancel_and_failure(self, monkeypatch):
        holder = {}

        def fit(*args, **kwargs):
            holder["worker"].request_cancel()
            return "partial"

        monkeypatch.setattr(workers, "fit_dataset_for_peaks", fit)
        worker = holder["worker"] = MultiPeakFittingWorker("data", "Gaussian", [1.0])
        completed, cancelled = record(worker.completed), record(worker.cancelled)

        worker.run()

        assert completed == [] and cancelled == [()]

        monkeypatch.setattr(workers, "fit_dataset_for_peaks", boom)
        failing = MultiPeakFittingWorker("data", "Gaussian", [1.0])
        failed = record(failing.failed)

        failing.run()

        assert failed == [("boom",)]


class TestCallableWorker:
    def test_the_function_receives_the_report_and_cancel_hooks(self):
        def function(report, is_cancelled):
            report(1.0, 4.0, "quarter")
            report(2, 4)
            return ("done", is_cancelled())

        worker = CallableWorker(function)
        completed = record(worker.completed)
        progress, status = record(worker.progress_changed), record(worker.status_changed)

        worker.run()

        assert completed == [(("done", False),)]
        assert progress == [(1, 4), (2, 4)] and status == [("quarter",)]

    def test_a_cancel_request_replaces_the_result(self):
        holder = {}

        def function(report, is_cancelled):
            holder["worker"].request_cancel()
            return "partial"

        worker = holder["worker"] = CallableWorker(function)
        completed, cancelled = record(worker.completed), record(worker.cancelled)

        worker.run()

        assert completed == [] and cancelled == [()] and worker.is_cancelled() is True

    def test_errors_are_reported_as_text(self):
        worker = CallableWorker(boom)
        failed = record(worker.failed)

        worker.run()

        assert failed == [("boom",)]
