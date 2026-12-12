# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Reviewing flagged pixels, batch refits, weak-peak rescue and undo."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QWidget

from spectramap.analysis.batch_refit import (
    DEFAULT_REFIT_STATUSES,
    REVIEW_STATUSES,
    STATUS_DESCRIPTIONS,
    STRATEGIES,
)
from spectramap.gui import fit_review_dialog as module
from spectramap.gui.fit_review_dialog import FitReviewDialog

pytestmark = pytest.mark.gui

STATUS = [["valid", "low_r_squared"], ["no_peak", "failed"]]


class FakeWindow(QWidget):
    def __init__(self, dataset):
        super().__init__()
        self.application_dataset = dataset
        self.renders = []
        self.canvas = SimpleNamespace(render=lambda: self.renders.append(True))


class FakeProgress:
    instances = []

    def __init__(self, label, cancel, minimum, maximum, parent):
        self.label, self.maximum = label, maximum
        self.values, self.closed, self.cancelled = [], False, False
        FakeProgress.instances.append(self)

    def setWindowTitle(self, title):
        self.title = title

    def setWindowModality(self, modality):
        pass

    def setMinimumDuration(self, milliseconds):
        pass

    def setValue(self, value):
        self.values.append(value)

    def wasCanceled(self):
        return self.cancelled

    def close(self):
        self.closed = True


class FakeBox:
    calls = []

    @staticmethod
    def information(*args):
        FakeBox.calls.append(args)


def summary(attempted=2, recovered=1, cancelled=False):
    return SimpleNamespace(attempted=attempted, recovered=recovered, cancelled=cancelled, snapshot="snapshot", result_maps=["maps"])


@pytest.fixture
def setup(qtbot, monkeypatch):
    FakeProgress.instances = []
    FakeBox.calls = []
    monkeypatch.setattr(module, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(module, "QMessageBox", FakeBox)
    monkeypatch.setattr(module, "estimate_pixel_noise", lambda axis, spectrum, low, high: 0.5)

    def build(status=STATUS, components=None, settings=None, masked=None, spectra=None):
        if spectra is None:
            spectra = np.zeros((2, 2, 20))
            spectra[0, 0, 0] = 100.0

        dataset = SimpleNamespace(
            peak_result_maps=[],
            fit_result_map=SimpleNamespace(fit_status=np.array(status, dtype=object), components=components),
            fit_settings=settings,
            spectral_dataset=SimpleNamespace(spectra=spectra, spectral_axis=np.linspace(0.0, 10.0, 20)),
            masked_pixels=masked,
        )
        window = FakeWindow(dataset)
        qtbot.addWidget(window)
        dialog = FitReviewDialog(window)

        return dialog, window

    return build


def button(dialog, text):
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == text)


def checks(dialog):
    return {dialog.table.item(r, 1).text(): dialog.table.cellWidget(r, 0) for r in range(dialog.table.rowCount())}


class TestTable:
    def test_flagged_statuses_are_listed_in_review_order_with_counts_and_meaning(self, setup):
        dialog, _ = setup()

        expected = [s for s in REVIEW_STATUSES if s in {"low_r_squared", "no_peak", "failed"}]

        assert [dialog.table.item(r, 1).text() for r in range(dialog.table.rowCount())] == expected
        assert [dialog.table.item(r, 2).text() for r in range(dialog.table.rowCount())] == ["1"] * 3
        assert [dialog.table.item(r, 3).text() for r in range(dialog.table.rowCount())] == [STATUS_DESCRIPTIONS.get(s, "") for s in expected]

    def test_only_the_default_statuses_are_ticked(self, setup):
        dialog, _ = setup()

        for status, check in checks(dialog).items():
            assert isinstance(check, QCheckBox) and check.isChecked() is (status in DEFAULT_REFIT_STATUSES)

    def test_the_summary_counts_valid_and_flagged_pixels(self, setup):
        dialog, _ = setup()

        assert dialog.summary_label.text() == "1 of 4 pixels are valid. 3 are flagged."
        assert dialog.run_button.isEnabled() and not dialog.undo_button.isEnabled()

    def test_without_flagged_pixels_there_is_nothing_to_run(self, setup):
        dialog, _ = setup(status=[["valid", "valid"], ["valid", "valid"]])

        assert dialog.table.rowCount() == 0 and not dialog.run_button.isEnabled()
        assert dialog.summary_label.text() == "4 of 4 pixels are valid. 0 are flagged."

    def test_methods_and_options(self, setup):
        dialog, _ = setup()

        assert dialog.windowTitle() == "Review and refit flagged pixels"
        assert [dialog.strategy_combo.itemText(i) for i in range(dialog.strategy_combo.count())] == list(STRATEGIES.values())
        assert [dialog.strategy_combo.itemData(i) for i in range(dialog.strategy_combo.count())] == list(STRATEGIES)
        assert dialog.skip_masked_check.isChecked()


class TestWeakPeakControls:
    def test_the_height_range_is_the_spread_of_the_spectra(self, setup):
        dialog, _ = setup()

        spin = dialog.rescue_height_spin

        assert (spin.minimum(), spin.maximum()) == (0.0, 100.0) and spin.singleStep() == pytest.approx(0.5)
        assert any("Typical noise 0.5; 3 x noise = 1.5. Slider range: 0 to 100" in label.text() for label in dialog.findChildren(QLabel))

    def test_the_roi_limits_the_part_of_the_spectra_that_counts(self, setup):
        dialog, _ = setup(settings={"roi_minimum": 5.0, "roi_maximum": 10.0})

        assert dialog.rescue_height_spin.maximum() == 1.0

    def test_unknown_noise_is_reported(self, setup, monkeypatch):
        monkeypatch.setattr(module, "estimate_pixel_noise", lambda *args: np.nan)

        dialog, _ = setup()

        assert any(label.text() == "Typical noise could not be estimated." for label in dialog.findChildren(QLabel))

    def test_defaults(self, setup):
        dialog, _ = setup()

        assert dialog.rescue_snr_spin.value() == 3.0 and dialog.rescue_tolerance_spin.value() == 1.0
        assert dialog.rescue_group.isEnabled()

    def test_the_slider_and_the_spin_box_follow_each_other(self, setup):
        dialog, _ = setup()

        dialog.rescue_height_spin.setValue(25.0)
        assert dialog.rescue_height_slider.value() == 250

        dialog.rescue_height_slider.setValue(500)
        assert dialog.rescue_height_spin.value() == pytest.approx(50.0)

    def test_deconvolution_maps_cannot_use_the_rescue(self, setup):
        dialog, _ = setup(components=["A", "B"])

        assert not dialog.rescue_group.isEnabled()
        assert dialog.rescue_group.toolTip() == "Weak-peak rescue is available for single-peak maps."


class TestRefit:
    def test_nothing_ticked_asks_for_a_selection(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_flagged_pixels", lambda *a, **k: pytest.fail("must not run"))
        dialog, _ = setup()
        for check in checks(dialog).values():
            check.setChecked(False)

        button(dialog, "Refit selected pixels").click()

        assert FakeBox.calls == [(dialog, "Nothing selected", "Tick at least one status.")]

    def test_the_ticked_pixels_are_refitted_and_the_result_is_reported(self, setup, monkeypatch):
        calls = []

        def refit(dataset, pixels, strategy, progress_callback, cancel_check):
            calls.append((dataset, pixels, strategy, cancel_check))
            progress_callback(1, 2)
            return summary(attempted=2, recovered=1)

        monkeypatch.setattr(module, "refit_flagged_pixels", refit)
        dialog, window = setup()

        button(dialog, "Refit selected pixels").click()

        (dataset, pixels, strategy, cancel_check), = calls
        assert pixels == [(0, 1), (1, 1)] and strategy == next(iter(STRATEGIES))
        assert cancel_check == FakeProgress.instances[0].wasCanceled
        assert FakeProgress.instances[0].values == [0, 1] and FakeProgress.instances[0].closed
        assert dialog.summary_label.text().startswith("Recovered 1 of 2 flagged pixels. 1 of 4 pixels are valid.")
        assert dialog.undo_button.isEnabled() and window.renders == [True]

    def test_a_cancelled_batch_says_so(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_flagged_pixels", lambda *a, **k: summary(cancelled=True))
        dialog, _ = setup()

        button(dialog, "Refit selected pixels").click()

        assert dialog.summary_label.text().startswith("cancelled; Recovered 1 of 2 flagged pixels.")

    def test_masked_pixels_are_skipped_unless_the_option_is_off(self, setup, monkeypatch):
        seen = []
        monkeypatch.setattr(module, "refit_flagged_pixels", lambda dataset, pixels, **k: seen.append(pixels) or summary())
        masked = np.array([[False, True], [False, False]])
        dialog, _ = setup(masked=masked)

        button(dialog, "Refit selected pixels").click()
        dialog.skip_masked_check.setChecked(False)
        button(dialog, "Refit selected pixels").click()

        assert seen == [[(1, 1)], [(0, 1), (1, 1)]]

    def test_when_every_flagged_pixel_is_masked_nothing_is_refitted(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_flagged_pixels", lambda *a, **k: pytest.fail("must not run"))
        dialog, _ = setup(masked=np.ones((2, 2), dtype=bool))

        button(dialog, "Refit selected pixels").click()

        assert dialog.summary_label.text() == "No pixels match the selection."
        assert not dialog.undo_button.isEnabled()


class TestUndo:
    def test_the_last_batch_can_be_undone_once(self, setup, monkeypatch):
        restored = []
        monkeypatch.setattr(module, "refit_flagged_pixels", lambda *a, **k: summary())
        monkeypatch.setattr(module, "restore_snapshot", lambda maps, snapshot: restored.append((maps, snapshot)))
        dialog, window = setup()
        button(dialog, "Refit selected pixels").click()

        button(dialog, "Undo last batch").click()
        dialog._undo()

        assert restored == [(["maps"], "snapshot")]
        assert not dialog.undo_button.isEnabled() and window.renders == [True, True]

    def test_undo_without_a_batch_does_nothing(self, setup, monkeypatch):
        monkeypatch.setattr(module, "restore_snapshot", lambda *a: pytest.fail("must not run"))
        dialog, window = setup()

        dialog._undo()

        assert window.renders == []

    def test_the_close_button_closes_the_dialog(self, setup):
        dialog, _ = setup()
        dialog.show()

        button(dialog, "Close").click()

        assert not dialog.isVisible()


class TestRescue:
    def test_without_candidates_nothing_is_tried(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_weak_peaks", lambda *a, **k: pytest.fail("must not run"))
        dialog, _ = setup(status=[["valid", "failed"], ["valid", "valid"]])

        button(dialog, "Rescue weak peaks").click()

        assert dialog.summary_label.text() == "No no-peak or low-signal pixels to rescue."

    def test_candidates_are_rescued_with_the_chosen_limits(self, setup, monkeypatch):
        calls = []

        def rescue(dataset, pixels, **options):
            calls.append((pixels, options["minimum_height"], options["minimum_snr"], options["position_tolerance"]))
            return summary(attempted=1, recovered=1)

        monkeypatch.setattr(module, "refit_weak_peaks", rescue)
        dialog, window = setup()
        dialog.rescue_height_spin.setValue(12.5)
        dialog.rescue_snr_spin.setValue(4.0)
        dialog.rescue_tolerance_spin.setValue(2.0)

        button(dialog, "Rescue weak peaks").click()

        assert calls == [([(1, 0)], 12.5, 4.0, 2.0)]
        assert dialog.summary_label.text().startswith("Rescued 1 of 1 candidate pixels.")
        assert dialog.undo_button.isEnabled() and window.renders == [True]

    def test_when_nothing_could_be_attempted_the_user_is_told_why(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_weak_peaks", lambda *a, **k: summary(attempted=0, recovered=0))
        dialog, window = setup()

        button(dialog, "Rescue weak peaks").click()

        assert dialog.summary_label.text().startswith("Nothing was attempted.")
        assert not dialog.undo_button.isEnabled() and window.renders == []

    def test_a_cancelled_rescue_says_so(self, setup, monkeypatch):
        monkeypatch.setattr(module, "refit_weak_peaks", lambda *a, **k: summary(cancelled=True))
        dialog, _ = setup()

        button(dialog, "Rescue weak peaks").click()

        assert dialog.summary_label.text().startswith("cancelled; Rescued 1 of 2 candidate pixels.")
